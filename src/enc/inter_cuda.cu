// CUDA driver of the pixel stages of an inter frame: every step of
// inter_kernels.h becomes one kernel launch with one thread per element.
//
// Uploads and kernels run on one stream, the downloads of the results on
// another, and the results have two sets of device buffers. So the device can
// work on a frame while the results of the frame before travel to the host.#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <typeinfo>
#include <unordered_map>

#include "inter_cpu.h"
#include "inter_kernels.h"

namespace av1c {
namespace {

template <class Step>
__global__ void grid_kernel(InterCtx c, Step op, int w, int h) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < w && y < h) op(c, x, y);
}

class InterGpu : public InterStage {
 public:
  InterGpu(int width, int height) : geo_(width, height) { layout_.alloc(width, height); }

  ~InterGpu() override {
    if (prof_ && frames_) {
      static const char* const names[PHASES] = {"pyramid", "search",    "merge", "refine",
                                                "share",   "predict",   "tx choice", "luma",
                                                "chroma",  "deblock",   "upload", "download"};
      double total = 0;
      for (double v : ms_) total += v;
      fprintf(stderr, "gpu profile, ms per frame over %d frames (total %.3f):\n", frames_,
              total / frames_);
      for (int i = 0; i < PHASES; i++) fprintf(stderr, "  %-9s %7.3f\n", names[i], ms_[i] / frames_);
      for (const auto& kv : step_ms_) fprintf(stderr, "  %-28s %7.3f\n", kv.first.c_str(), kv.second / frames_);
    }
    if (getenv("AV1C_GPU_WAIT") && frames_)
      fprintf(stderr, "gpu host time, ms per frame: queueing %.3f, waiting for the upload %.3f, for the results %.3f\n",
              wait_ms_[0] / frames_, wait_ms_[1] / frames_, wait_ms_[2] / frames_);
    cudaDeviceSynchronize();
    for (Out& o : outs_) {
      if (o.computed) cudaEventDestroy(o.computed);
      if (o.fetched) cudaEventDestroy(o.fetched);
    }
    if (uploaded_) cudaEventDestroy(uploaded_);
    if (work_) cudaStreamDestroy(work_);
    if (fetch_) cudaStreamDestroy(fetch_);
    for (void* p : allocs_) cudaFree(p);
    for (const auto& kv : pinned_) cudaHostUnregister((void*)kv.first);
    cudaGetLastError();
  }

  bool init(std::string* err) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
      *err = "no CUDA device";
      return false;
    }
    prof_ = getenv("AV1C_GPU_PROF") ? atoi(getenv("AV1C_GPU_PROF")) : 0;
    const size_t units = (size_t)geo_.nbx[0] * geo_.nby[0];
    for (int pl = 0; pl < 3; pl++) {
      const size_t n = (size_t)layout_.p[pl].stride * layout_.p[pl].rows;
      plane_bytes_[pl] = n;
      src_[pl] = alloc<uint8_t>(n);
      pic_[0][pl] = alloc<uint8_t>(n);
      pic_[1][pl] = alloc<uint8_t>(n);
      for (Out& o : outs_) {
        o.coef[pl] = alloc<int16_t>(n);
        o.eob[pl] = alloc<uint16_t>(units);
      }
    }
    for (int i = 0; i < 4; i++) {
      fw_[i] = alloc<int32_t>(plane_bytes_[0]);
      ftmp_[i] = alloc<int32_t>(plane_bytes_[0]);
    }
    for (int i = 0; i < 2; i++) {
      cw_[i] = alloc<int32_t>(plane_bytes_[1]);
      ctmp_[i] = alloc<int32_t>(plane_bytes_[1]);
    }
    const int top = geo_.nlev - 1, W = 2 * TOP_RANGE + 1;
    topcost_ = alloc<int32_t>((size_t)geo_.nbx[top] * geo_.nby[top] * W * W);
    if (geo_.nlev >= 3) {
      widecost_ = alloc<uint32_t>((size_t)geo_.nbx[top - 1] * geo_.nby[top - 1] * (2 * WIDE_RANGE_MAX + 1) * 5);
      qmv_ = alloc<int16_t>((size_t)geo_.nbx[top - 2] * geo_.nby[top - 2] * 2);
    }
    colsse_ = alloc<uint32_t>((size_t)layout_.p[0].stride * geo_.nby[0]);
    for (int k = 1; k < geo_.nlev; k++) {
      cur_[k] = alloc<uint8_t>((size_t)geo_.w[k] * geo_.h[k]);
      ref_[k] = alloc<uint8_t>((size_t)geo_.w[k] * geo_.h[k]);
    }
    for (int k = 0; k < geo_.nlev; k++) lvmv_[k] = alloc<int16_t>((size_t)geo_.nbx[k] * geo_.nby[k] * 2);
    for (int k = 0; k < 4; k++) nodes_[k] = alloc<IkNode>((size_t)geo_.mbx[k] * geo_.mby[k]);
    for (Out& o : outs_) {
      o.blk = alloc<uint8_t>(units);
      o.tx = alloc<uint8_t>(units);
      o.mv = alloc<int16_t>(units * 2);
      o.sad = alloc<uint32_t>(units);
      cudaEventCreateWithFlags(&o.computed, cudaEventDisableTiming);
      cudaEventCreateWithFlags(&o.fetched, cudaEventDisableTiming);
    }
    cudaEventCreateWithFlags(&uploaded_, cudaEventDisableTiming);
    cudaStreamCreate(&work_);
    cudaStreamCreate(&fetch_);
    for (auto& f : field_) f = alloc<int16_t>(units * 2);
    psad_ = alloc<uint32_t>(units * IK_CANDS);
    lft_ = alloc<uint8_t>(units);
    txcost_ = alloc<int64_t>(units * 4);
    scan_ = alloc<uint16_t>(ScanTables::INV_SIZE);
    if (failed_) {
      *err = "out of GPU memory";
      return false;
    }
    const ScanTables& st = scan_tables();
    cudaMemcpy(scan_, st.inv, sizeof(st.inv), cudaMemcpyHostToDevice);

    if (cudaGetLastError() != cudaSuccess) {
      *err = "CUDA setup failed";
      return false;
    }
    return true;
  }

  const char* name() const override { return "cuda"; }
  bool needs_recon() const override { return false; }

  void begin(const Frame& src, const Frame& ref, bool ref_is_last_output, const InterParams& p,
             InterData& d, Frame* recon) override {
    const auto tb = std::chrono::steady_clock::now();
    tick();
    set_ ^= 1;
    Out& o = outs_[set_];
    if (o.d) {
      fprintf(stderr, "error: more than two frames in the CUDA stage\n");
      exit(1);
    }
    InterCtx c;
    init_inter_ctx(c, p, geo_, layout_);
    ctx_ = &c;
    // Uploads queue behind the kernels of the frame before.
    if (!ref_is_last_output)
      for (int pl = 0; pl < 3; pl++) up(pic_[out_][pl], ref.p[pl].data.data(), plane_bytes_[pl]);
    const int in = out_;
    out_ ^= 1;
    for (int pl = 0; pl < 3; pl++) {
      up(src_[pl], src.p[pl].data.data(), plane_bytes_[pl]);
      c.src[pl] = src_[pl];
      c.ref[pl] = pic_[in][pl];
      c.rec[pl] = pic_[out_][pl];
      c.coef[pl] = o.coef[pl];
      c.eob[pl] = o.eob[pl];
    }
    for (int i = 0; i < 4; i++) {
      c.fw[i] = fw_[i];
      c.ftmp[i] = ftmp_[i];
    }
    for (int i = 0; i < 2; i++) {
      c.cw[i] = cw_[i];
      c.ctmp[i] = ctmp_[i];
    }
    c.topcost = topcost_;
    c.widecost = widecost_;
    c.qmv = qmv_;
    c.colsse = colsse_;
    for (int k = 0; k < geo_.nlev; k++) {
      c.lv[k].cur = k ? cur_[k] : c.src[0];
      c.lv[k].ref = k ? ref_[k] : c.ref[0];
      c.lv[k].mv = lvmv_[k];
    }
    for (int k = 0; k < 4; k++) c.nodes[k] = nodes_[k];
    c.blk = o.blk;
    c.tx = o.tx;
    c.mv = o.mv;
    for (int i = 0; i < 2; i++) c.field[i] = field_[i];
    c.sad = o.sad;
    c.psad = psad_;
    c.lft = lft_;
    c.txcost = txcost_;
    for (int n = 2; n < 7; n++) c.iscan[n] = scan_ + ScanTables::inv_offset(n);

    const size_t units = (size_t)c.w8 * c.h8;
    if (p.fuzz_seed) {
      fuzz_decisions(p, d);
      up(o.blk, d.blk.data(), units);
      up(o.mv, d.mv.data(), units * 2 * sizeof(int16_t));
      cudaMemsetAsync(o.sad, 0, units * sizeof(uint32_t), work_);
    }
    cudaEventRecord(uploaded_, work_);
    tock(PH_UPLOAD);
    ik_frame(c, p.share_passes, p.fuzz_seed == 0, *this);
    cudaEventRecord(o.computed, work_);

    // The results follow on the other stream once the kernels are done.
    cudaStreamWaitEvent(fetch_, o.computed, 0);
    if (!p.fuzz_seed) {
      down(d.blk.data(), o.blk, units);
      down(d.mv.data(), o.mv, units * 2 * sizeof(int16_t));
    }
    down(d.tx.data(), o.tx, units);
    down(d.sad.data(), o.sad, units * sizeof(uint32_t));
    for (int pl = 0; pl < 3; pl++) {
      down(d.coef[pl].data(), o.coef[pl], plane_bytes_[pl] * sizeof(int16_t));
      down(d.eob[pl].data(), o.eob[pl], units * sizeof(uint16_t));
      if (recon) down(recon->p[pl].data.data(), pic_[out_][pl], plane_bytes_[pl]);
    }
    cudaEventRecord(o.fetched, fetch_);
    o.d = &d;
    // The Windows driver queues work until something waits for it; asking for
    // the state of a stream makes it start now.
    cudaStreamQuery(fetch_);
    const auto t1 = std::chrono::steady_clock::now();
    // src and ref belong to the caller: stay until they are on the device.
    check(cudaEventSynchronize(uploaded_));
    const auto t2 = std::chrono::steady_clock::now();
    wait_ms_[0] += std::chrono::duration<double, std::milli>(t1 - tb).count();
    wait_ms_[1] += std::chrono::duration<double, std::milli>(t2 - t1).count();
  }

  void finish(InterData& d) override {
    Out* o = nullptr;
    for (Out& s : outs_)
      if (s.d == &d) o = &s;
    if (!o) return;
    o->d = nullptr;
    const auto tf = std::chrono::steady_clock::now();
    check(cudaEventSynchronize(o->fetched));
    wait_ms_[2] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf).count();
    uint64_t sad = 0;
    for (int uy = 0; uy < d.h8; uy++)
      for (int ux = 0; ux < d.w8; ux++) {
        const size_t u = (size_t)uy * d.w8 + ux;
        const int mask = (1 << (d.blk[u] - 3)) - 1;
        if (!(ux & mask) && !(uy & mask)) sad += d.sad[u];
      }
    d.luma_sad = sad;
    if (prof_) {
      const auto t1 = std::chrono::steady_clock::now();
      ms_[PH_DOWNLOAD] += std::chrono::duration<double, std::milli>(t1 - t0_).count();
    }
    frames_++;
  }
  // The interface ik_frame drives: one kernel launch per step.
  template <class Step>
  void operator()(Step step, int w, int h) {
    if (w <= 0 || h <= 0) return;
    const dim3 block(8, 8);
    const dim3 grid((w + 7) / 8, (h + 7) / 8);
    if (prof_ > 1) cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    grid_kernel<Step><<<grid, block, 0, work_>>>(*ctx_, step, w, h);
    if (prof_ > 1) {
      cudaDeviceSynchronize();
      step_ms_[typeid(Step).name()] +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
  }
  void copy(void* dst, const void* src, size_t bytes) {
    cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, work_);
  }
  void phase(int i) { tock(i); }

 private:
  enum { PH_UPLOAD = IK_PHASES, PH_DOWNLOAD, PHASES };
  template <class T>
  T* alloc(size_t n) {
    void* p = nullptr;
    const size_t bytes = (n * sizeof(T) + 7) & ~(size_t)7;  // whole words: see ik_run
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
      failed_ = true;
      return nullptr;
    }
    cudaMemset(p, 0, bytes);
    allocs_.push_back(p);
    return (T*)p;
  }
  // Page-locks a host buffer the first time it is seen, so that copies to and
  // from it go straight to the device and those queued by begin() do not wait.
  void pin(const void* p, size_t bytes) {
    if (bytes == 0) return;
    size_t& have = pinned_[p];
    if (have >= bytes) return;
    if (have) cudaHostUnregister((void*)p);
    if (pinned_.size() > 64 || cudaHostRegister((void*)p, bytes, cudaHostRegisterDefault) != cudaSuccess) {
      cudaGetLastError();
      pinned_.erase(p);
      return;
    }
    have = bytes;
  }
  void up(void* dst, const void* src, size_t bytes) {
    pin(src, bytes);
    cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, work_);
  }
  void down(void* dst, const void* src, size_t bytes) {
    pin(dst, bytes);
    cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, fetch_);
  }
  static void check(cudaError_t e) {
    if (e == cudaSuccess && cudaGetLastError() == cudaSuccess) return;
    fprintf(stderr, "error: a CUDA kernel failed\n");
    exit(1);
  }
  void tick() {
    if (prof_) t0_ = std::chrono::steady_clock::now();
  }
  void tock(int phase) {
    if (!prof_) return;
    cudaDeviceSynchronize();
    const auto t1 = std::chrono::steady_clock::now();
    ms_[phase] += std::chrono::duration<double, std::milli>(t1 - t0_).count();
    t0_ = t1;
  }

  InterGeometry geo_;
  Frame layout_;
  std::vector<void*> allocs_;
  std::unordered_map<const void*, size_t> pinned_;  // host buffers registered with CUDA
  bool failed_ = false;
  int prof_ = 0;  // AV1C_GPU_PROF: 1 times the phases, 2 also every kind of step
  std::map<std::string, double> step_ms_;
  int out_ = 0;  // index in pic_ of the last reconstruction
  size_t plane_bytes_[3] = {0, 0, 0};
  uint8_t* src_[3] = {};
  uint8_t* pic_[2][3] = {};
  uint8_t* cur_[5] = {};
  uint8_t* ref_[5] = {};
  int16_t* lvmv_[5] = {};
  IkNode* nodes_[4] = {};
  // The results of a frame on the device, and what tells when they are
  // computed and when they have reached the host.
  struct Out {
    uint8_t* blk = nullptr;
    uint8_t* tx = nullptr;
    int16_t* mv = nullptr;
    uint32_t* sad = nullptr;
    int16_t* coef[3] = {};
    uint16_t* eob[3] = {};
    cudaEvent_t computed = nullptr, fetched = nullptr;
    InterData* d = nullptr;  // where they go, until finish()
  };
  Out outs_[2];
  int set_ = 0;  // index in outs_ of the frame begun last
  cudaStream_t work_ = nullptr, fetch_ = nullptr;
  cudaEvent_t uploaded_ = nullptr;
  int16_t* field_[2] = {};
  uint32_t* psad_ = nullptr;
  uint8_t* lft_ = nullptr;
  int64_t* txcost_ = nullptr;
  int32_t* fw_[4] = {};
  int32_t* ftmp_[4] = {};
  int32_t* cw_[2] = {};
  int32_t* ctmp_[2] = {};
  int32_t* topcost_ = nullptr;
  uint32_t* widecost_ = nullptr;
  int16_t* qmv_ = nullptr;
  uint32_t* colsse_ = nullptr;
  const InterCtx* ctx_ = nullptr;
  uint16_t* scan_ = nullptr;
  std::chrono::steady_clock::time_point t0_;
  double ms_[PHASES] = {};
  double wait_ms_[3] = {};  // host time in begin() before and in its wait, and in finish()
  int frames_ = 0;
};

}  // namespace

std::unique_ptr<InterStage> make_inter_gpu(int width, int height, std::string* err) {
  std::unique_ptr<InterGpu> g(new InterGpu(width, height));
  if (!g->init(err)) return nullptr;
  return g;
}

}  // namespace av1c
