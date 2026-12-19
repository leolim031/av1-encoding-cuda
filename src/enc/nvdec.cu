// NVDEC input (see nvdec.h). The NVDECODE API is loaded from the driver at
// run time; its headers are those of FFmpeg's nv-codec-headers.
//
// A thread reads the stream and feeds the parser of the API, which calls
// back for every picture: to decode it and later, in display order, to hand
// it out. There the picture is mapped, converted on the device from NV12 to
// the planes of a DeviceFrame, one of a ring of them, and unmapped. The
// thread waits while the ring is full, so the decoder runs a few pictures
// ahead of the encoder and no further.
#include <cuda.h>  // only the types the NVDECODE headers build on
#include <cuda_runtime.h>

#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "ffnvcodec/dynlink_cuviddec.h"
#include "ffnvcodec/dynlink_nvcuvid.h"

#include "nvdec.h"

namespace av1c {
namespace {

// One thread per sample of a plane of the frame, margin included: it takes
// the sample of the mapped picture at its place, or at the nearest place
// inside the picture. step is 2 for a chroma plane, whose samples alternate
// with those of the other one. Raises *differs when a sample inside the
// picture is not the one `last` has there.
__global__ void plane_kernel(const uint8_t* src, int pitch, int step, int w, int h, uint8_t* dst,
                             int stride, int rows, const uint8_t* last, int* differs) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= stride || y >= rows) return;
  const int sx = x < w ? x : w - 1, sy = y < h ? y : h - 1;
  const uint8_t v = src[(size_t)sy * pitch + sx * step];
  const size_t at = (size_t)y * stride + x;
  if (x < w && y < h && last[at] != v) *differs = 1;
  dst[at] = v;
}

// The luma at 1/8 size: what Encoder::scene_change() computes of a frame.
__global__ void thumb_kernel(const uint8_t* luma, int pitch, uint8_t* dst, int tw, int th) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= tw || y >= th) return;
  int s = 0;
  for (int i = 0; i < 8; i++) {
    const uint8_t* p = luma + (size_t)(y * 8 + i) * pitch + x * 8;
    for (int j = 0; j < 8; j++) s += p[j];
  }
  dst[(size_t)y * tw + x] = (uint8_t)((s + 32) >> 6);
}

// The functions of the NVDECODE API that are used here.
struct Api {
  tcuvidCreateVideoParser* create_parser = nullptr;
  tcuvidParseVideoData* parse = nullptr;
  tcuvidDestroyVideoParser* destroy_parser = nullptr;
  tcuvidGetDecoderCaps* caps = nullptr;
  tcuvidCreateDecoder* create_decoder = nullptr;
  tcuvidDestroyDecoder* destroy_decoder = nullptr;
  tcuvidDecodePicture* decode = nullptr;
  tcuvidMapVideoFrame64* map = nullptr;
  tcuvidUnmapVideoFrame64* unmap = nullptr;

  template <class F>
  static bool get(void* lib, const char* name, F*& f) {
#ifdef _WIN32
    f = (F*)(void*)GetProcAddress((HMODULE)lib, name);
#else
    f = (F*)dlsym(lib, name);
#endif
    return f != nullptr;
  }
  // The library stays loaded.
  bool load() {
#ifdef _WIN32
    void* lib = (void*)LoadLibraryExA("nvcuvid.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
    void* lib = dlopen("libnvcuvid.so.1", RTLD_LAZY);
#endif
    return lib && get(lib, "cuvidCreateVideoParser", create_parser) &&
           get(lib, "cuvidParseVideoData", parse) &&
           get(lib, "cuvidDestroyVideoParser", destroy_parser) &&
           get(lib, "cuvidGetDecoderCaps", caps) && get(lib, "cuvidCreateDecoder", create_decoder) &&
           get(lib, "cuvidDestroyDecoder", destroy_decoder) &&
           get(lib, "cuvidDecodePicture", decode) && get(lib, "cuvidMapVideoFrame64", map) &&
           get(lib, "cuvidUnmapVideoFrame64", unmap);
  }
};

class Decoder : public NvDecoder {
 public:
  Decoder(FILE* f, NvCodec codec, const Api& api, int hold)
      : f_(f), codec_(codec), api_(api), hold_(hold < 1 ? 1 : hold), ring_((size_t)(hold < 1 ? 1 : hold) + 5) {}

  ~Decoder() override {
    {
      std::lock_guard<std::mutex> lock(m_);
      quit_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    for (void* p : device_) cudaFree(p);
    for (void* p : host_) cudaFreeHost(p);
    if (stream_) cudaStreamDestroy(stream_);
    cudaGetLastError();
    if (f_ && f_ != stdin) fclose(f_);
  }

  // Returns once the size of the pictures is known.
  bool start(std::string* err) {
    thread_ = std::thread([this] { work(); });
    std::unique_lock<std::mutex> lock(m_);
    cv_.wait(lock, [this] { return ready_ || ended_; });
    if (!ready_) *err = error_.empty() ? "no video in the input" : error_;
    return ready_;
  }

  int width() const override { return width_; }
  int height() const override { return height_; }
  int fps_num() const override { return fps_num_; }
  int fps_den() const override { return fps_den_; }
  bool full_range() const override { return full_range_; }

  const DeviceFrame* next() override {
    std::unique_lock<std::mutex> lock(m_);
    // The pictures handed out last are still in use; those before them are not.
    if (taken_ >= (uint64_t)hold_) released_ = taken_ - hold_;
    cv_.notify_all();
    cv_.wait(lock, [this] { return produced_ > taken_ || ended_; });
    if (produced_ <= taken_) return nullptr;
    return &ring_[taken_++ % ring_.size()].frame;
  }

  std::string error() override {
    std::lock_guard<std::mutex> lock(m_);
    return error_;
  }

 private:
  enum { kDelay = 4 };  // pictures the parser holds back, so that decoding runs ahead of mapping

  struct Slot {
    DeviceFrame frame;
    uint8_t* plane[3] = {};
    // The thumbnail, then the flag plane_kernel raises: on the device and on the host.
    uint8_t* info = nullptr;
    uint8_t* info_host = nullptr;
  };

  static int CUDAAPI on_sequence(void* self, CUVIDEOFORMAT* f) { return ((Decoder*)self)->sequence(f); }
  static int CUDAAPI on_decode(void* self, CUVIDPICPARAMS* p) { return ((Decoder*)self)->decode(p); }
  static int CUDAAPI on_display(void* self, CUVIDPARSERDISPINFO* d) { return ((Decoder*)self)->display(d); }

  // Always returns 0, which makes the parser stop.
  int fail(const std::string& what, int code = 0) {
    std::lock_guard<std::mutex> lock(m_);
    if (error_.empty()) error_ = code ? what + " (error " + std::to_string(code) + ")" : what;
    quit_ = true;
    return 0;
  }
  bool quitting() {
    std::lock_guard<std::mutex> lock(m_);
    return quit_;
  }

  void work() {
    // The first call of the CUDA runtime on a thread makes the context of the
    // device current on it, which is what the NVDECODE API works in.
    if (cudaStreamCreate(&stream_) != cudaSuccess) {
      fail("no CUDA device");
    } else {
      CUVIDPARSERPARAMS pp;
      memset(&pp, 0, sizeof(pp));
      pp.CodecType = codec_ == NV_CODEC_HEVC ? cudaVideoCodec_HEVC : cudaVideoCodec_H264;
      pp.ulMaxNumDecodeSurfaces = 1;  // sequence() tells how many
      pp.ulMaxDisplayDelay = kDelay;
      pp.pUserData = this;
      pp.pfnSequenceCallback = on_sequence;
      pp.pfnDecodePicture = on_decode;
      pp.pfnDisplayPicture = on_display;
      const CUresult r = api_.create_parser(&parser_, &pp);
      if (r != CUDA_SUCCESS) {
        fail("NVDEC: cannot create the parser", (int)r);
      } else {
        std::vector<uint8_t> buf(1 << 16);
        for (;;) {
          const size_t n = fread(buf.data(), 1, buf.size(), f_);
          CUVIDSOURCEDATAPACKET pkt;
          memset(&pkt, 0, sizeof(pkt));
          pkt.payload = buf.data();
          pkt.payload_size = (tcu_ulong)n;
          if (n == 0) pkt.flags = CUVID_PKT_ENDOFSTREAM;  // the pictures held back come out
          const CUresult pr = api_.parse(parser_, &pkt);
          if (quitting()) break;
          if (pr != CUDA_SUCCESS) {
            fail("NVDEC: cannot decode the input", (int)pr);
            break;
          }
          if (n == 0) break;
        }
        api_.destroy_parser(parser_);
      }
      if (decoder_) api_.destroy_decoder(decoder_);
    }
    std::lock_guard<std::mutex> lock(m_);
    ended_ = true;
    cv_.notify_all();
  }

  // The parser has read the parameters of the stream.
  int sequence(CUVIDEOFORMAT* f) {
    const int w = f->display_area.right - f->display_area.left;
    const int h = f->display_area.bottom - f->display_area.top;
    if (decoder_) {
      if (w == width_ && h == height_ && (int)f->coded_width == coded_w_ &&
          (int)f->coded_height == coded_h_ && f->min_num_decode_surfaces + kDelay <= surfaces_)
        return surfaces_;
      return fail("NVDEC: the pictures change size inside the stream");
    }
    if (f->chroma_format != cudaVideoChromaFormat_420 || f->bit_depth_luma_minus8 ||
        f->bit_depth_chroma_minus8)
      return fail("NVDEC: only 8-bit 4:2:0 video is supported");
    if (w < 16 || h < 16) return fail("NVDEC: the stream has no usable picture size");
    CUVIDDECODECAPS caps;
    memset(&caps, 0, sizeof(caps));
    caps.eCodecType = f->codec;
    caps.eChromaFormat = f->chroma_format;
    CUresult r = api_.caps(&caps);
    if (r != CUDA_SUCCESS) return fail("NVDEC: no decoder on this GPU", (int)r);
    if (!caps.bIsSupported) return fail("NVDEC: this GPU does not decode the codec of the input");
    if (f->coded_width > caps.nMaxWidth || f->coded_height > caps.nMaxHeight ||
        f->coded_width * f->coded_height / 256 > caps.nMaxMBCount)
      return fail("NVDEC: the pictures are too large for the decoder of this GPU");

    surfaces_ = f->min_num_decode_surfaces + kDelay;
    CUVIDDECODECREATEINFO ci;
    memset(&ci, 0, sizeof(ci));
    ci.ulWidth = f->coded_width;
    ci.ulHeight = f->coded_height;
    ci.ulNumDecodeSurfaces = (tcu_ulong)surfaces_;
    ci.CodecType = f->codec;
    ci.ChromaFormat = f->chroma_format;
    ci.ulCreationFlags = cudaVideoCreate_PreferCUVID;
    ci.ulMaxWidth = f->coded_width;
    ci.ulMaxHeight = f->coded_height;
    ci.display_area.left = (short)f->display_area.left;
    ci.display_area.top = (short)f->display_area.top;
    ci.display_area.right = (short)f->display_area.right;
    ci.display_area.bottom = (short)f->display_area.bottom;
    ci.OutputFormat = cudaVideoSurfaceFormat_NV12;
    ci.DeinterlaceMode = cudaVideoDeinterlaceMode_Weave;  // fields stay as they are in the frame
    ci.ulTargetWidth = (tcu_ulong)w;
    ci.ulTargetHeight = (tcu_ulong)h;
    ci.ulNumOutputSurfaces = 2;
    r = api_.create_decoder(&decoder_, &ci);
    if (r != CUDA_SUCCESS) {
      decoder_ = nullptr;
      return fail("NVDEC: cannot create the decoder", (int)r);
    }

    layout_.alloc(w, h);
    tw_ = w / 8;
    th_ = h / 8;
    info_bytes_ = (((size_t)tw_ * th_ + 3) & ~(size_t)3) + sizeof(int);
    bool ok = true;
    for (Slot& s : ring_) {
      for (int pl = 0; pl < 3; pl++) {
        // Whole words, as the buffers of the encoder.
        const size_t bytes = ((size_t)layout_.p[pl].stride * layout_.p[pl].rows + 7) & ~(size_t)7;
        ok = ok && alloc(s.plane[pl], bytes);
        s.frame.plane[pl] = s.plane[pl];
      }
      ok = ok && alloc(s.info, info_bytes_);
      void* p = nullptr;
      ok = ok && cudaMallocHost(&p, info_bytes_) == cudaSuccess;
      if (!ok) break;
      host_.push_back(p);
      s.info_host = (uint8_t*)p;
      s.frame.thumb = s.info_host;
    }
    if (!ok) return fail("NVDEC: out of GPU memory");

    std::lock_guard<std::mutex> lock(m_);
    width_ = w;
    height_ = h;
    coded_w_ = (int)f->coded_width;
    coded_h_ = (int)f->coded_height;
    fps_num_ = (int)f->frame_rate.numerator;
    fps_den_ = (int)f->frame_rate.denominator;
    full_range_ = f->video_signal_description.video_full_range_flag != 0;
    ready_ = true;
    cv_.notify_all();
    return surfaces_;
  }

  int decode(CUVIDPICPARAMS* p) {
    if (quitting()) return 0;
    const CUresult r = api_.decode(decoder_, p);
    return r == CUDA_SUCCESS ? 1 : fail("NVDEC: cannot decode a picture", (int)r);
  }

  // A picture is due: it goes into the next frame of the ring.
  int display(CUVIDPARSERDISPINFO* d) {
    if (!d) return 1;
    uint64_t index;
    {
      std::unique_lock<std::mutex> lock(m_);
      cv_.wait(lock, [this] { return quit_ || produced_ - released_ < (uint64_t)ring_.size(); });
      if (quit_) return 0;
      index = produced_;
    }
    const size_t ring = ring_.size();
    Slot& s = ring_[index % ring];
    const Slot& last = ring_[(index + ring - 1) % ring];  // of the picture before; itself at first
    CUVIDPROCPARAMS vp;
    memset(&vp, 0, sizeof(vp));
    vp.progressive_frame = d->progressive_frame;
    vp.top_field_first = d->top_field_first;
    vp.unpaired_field = d->repeat_first_field < 0;
    vp.output_stream = stream_;
    unsigned long long mapped = 0;
    unsigned int pitch = 0;
    CUresult r = api_.map(decoder_, d->picture_index, &mapped, &pitch, &vp);
    if (r != CUDA_SUCCESS) return fail("NVDEC: cannot map a picture", (int)r);
    const uint8_t* nv12 = (const uint8_t*)(uintptr_t)mapped;
    const uint8_t* chroma = nv12 + (size_t)pitch * ((height_ + 1) & ~1);
    int* differs = (int*)(s.info + info_bytes_ - sizeof(int));
    cudaMemsetAsync(differs, 0, sizeof(int), stream_);
    for (int pl = 0; pl < 3; pl++) {
      const Plane& p = layout_.p[pl];
      const dim3 block(32, 8), grid((p.stride + 31) / 32, (p.rows + 7) / 8);
      plane_kernel<<<grid, block, 0, stream_>>>(pl ? chroma + (pl - 1) : nv12, (int)pitch, pl ? 2 : 1,
                                               p.width, p.height, s.plane[pl], p.stride, p.rows,
                                               last.plane[pl], differs);
    }
    if (tw_ > 0 && th_ > 0)
      thumb_kernel<<<dim3((tw_ + 31) / 32, (th_ + 7) / 8), dim3(32, 8), 0, stream_>>>(nv12, (int)pitch,
                                                                                    s.info, tw_, th_);
    cudaMemcpyAsync(s.info_host, s.info, info_bytes_, cudaMemcpyDeviceToHost, stream_);
    const cudaError_t e = cudaStreamSynchronize(stream_);
    r = api_.unmap(decoder_, mapped);
    if (e != cudaSuccess || cudaGetLastError() != cudaSuccess) return fail("NVDEC: a CUDA kernel failed");
    if (r != CUDA_SUCCESS) return fail("NVDEC: cannot unmap a picture", (int)r);
    int flag;
    memcpy(&flag, s.info_host + info_bytes_ - sizeof(int), sizeof(int));
    s.frame.same_as_last = index > 0 && flag == 0;
    std::lock_guard<std::mutex> lock(m_);
    produced_ = index + 1;
    cv_.notify_all();
    return 1;
  }

  bool alloc(uint8_t*& p, size_t bytes) {
    void* v = nullptr;
    if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
    device_.push_back(v);
    p = (uint8_t*)v;
    return true;
  }

  FILE* f_;
  NvCodec codec_;
  Api api_;
  std::thread thread_;
  // The decoding thread only.
  cudaStream_t stream_ = nullptr;
  CUvideoparser parser_ = nullptr;
  CUvideodecoder decoder_ = nullptr;
  int surfaces_ = 0, coded_w_ = 0, coded_h_ = 0;
  Frame layout_;  // sizes of the planes
  int tw_ = 0, th_ = 0;
  size_t info_bytes_ = 0;
  int hold_;  // pictures handed out that are in use, the latest included
  // Pictures on the device: those in use, the one being handed out next and
  // four ahead of it.
  std::vector<Slot> ring_;
  std::vector<void*> device_, host_;
  // Set before ready_ and constant after.
  int width_ = 0, height_ = 0, fps_num_ = 0, fps_den_ = 0;
  bool full_range_ = false;
  // Shared between the threads. Picture n is in ring_[n % ring_.size()].
  std::mutex m_;
  std::condition_variable cv_;
  uint64_t produced_ = 0;  // pictures converted
  uint64_t taken_ = 0;     // pictures next() has returned
  uint64_t released_ = 0;  // pictures whose frames may be written again
  bool ready_ = false, ended_ = false, quit_ = false;
  std::string error_;
};

}  // namespace

std::unique_ptr<NvDecoder> open_nvdec(const std::string& path, NvCodec codec, std::string* err, int hold) {
  Api api;
  if (!api.load()) {
    *err = "NVDEC: the NVIDIA driver has no decoding library (nvcuvid)";
    return nullptr;
  }
  FILE* f = path == "-" ? stdin : fopen(path.c_str(), "rb");
  if (!f) {
    *err = "cannot open " + path;
    return nullptr;
  }
#ifdef _WIN32
  if (f == stdin) _setmode(_fileno(f), _O_BINARY);
#endif
  std::unique_ptr<Decoder> d(new Decoder(f, codec, api, hold));
  if (!d->start(err)) return nullptr;
  return d;
}

}  // namespace av1c
