// av1cuda command line encoder: y4m in, IVF out; either may be a pipe.
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../common/frame.h"
#include "../enc/encoder.h"

using namespace av1c;

static void usage() {
  fprintf(stderr,
          "usage: av1cuda -i in.y4m -o out.ivf [options]\n"
          "  -i, -o             \"-\" reads the standard input, writes the standard output\n"
          "rate and quality\n"
          "  --q N              quantizer index 1..255 of inter frames (default 100)\n"
          "  --bitrate K        aim at K kbit/s on average instead of a fixed quantizer\n"
          "  --keyint N         key frame interval (default 250; 1: all key, 0: first only)\n"
          "  --scenecut 0|1     key frame where the scene changes (default 1)\n"
          "  --key-q-offset N   quantizer of key frames against inter frames (default -30)\n"
          "speed\n"
          "  --gpu              run the pixel stages of inter frames with CUDA\n"
          "  --no-psnr          do not fetch the reconstruction of inter frames (GPU); the\n"
          "                     encoder then works one frame ahead of its output\n"
          "  --threads N        threads for tiles (default: all cores)\n"
          "  --tile-cols-log2 N, --tile-rows-log2 N   (default: by picture size)\n"
          "tools\n"
          "  --deblock X        strength of the deblocking filter against its default; 0: off\n"
          "  --wide-range N     range of the wide motion search (default 16; 0: off)\n"
          "  --spread-passes N  passes spreading vectors between blocks (default 1)\n"
          "  --share-passes N   passes sharing vectors between neighbours (default 3)\n"
          "  --me-lambda X      weight of vector bits in the motion search (default 0.35)\n"
          "  --tx-select N      luma transform size: 0 largest, 1 by cost, 2 smallest\n"
          "  --tx-lambda X      weight of bits in that choice (default 0.06)\n"
          "  --inter-round N    quantizer rounding of inter frames in 1/256 (default 43)\n"
          "  --cdf-update 0|1   inter frames inherit symbol statistics (default 1)\n"
          "  --min-block N, --max-block N   block sizes: 8, 16, 32, 64 (default 8, 64)\n"
          "  --partition MODE   key frames: fixed | variance (default variance)\n"
          "  --intra-modes N    0: DC only, 1: non-directional + V/H, 2: all (default 2)\n"
          "  --adst 0|1         mode dependent luma transform type (default 1)\n"
          "testing\n"
          "  --frames N         encode at most N frames\n"
          "  --recon FILE       write the encoder's reconstruction as raw yuv420p\n"
          "  --gpu-check        --gpu, and compare every frame with the CPU\n"
          "  --fuzz SEED        random partitions and modes, for conformance tests\n"
          "  --stats, --timing  per-frame statistics, time per stage\n"
          "  --trace FILE       symbol trace\n");
}

// Tiles let the entropy coder use every core; one costs some bits, so small
// pictures get few: about one per 240 samples each way, at most 8 x 8.
static int auto_tile_log2(int samples) {
  int k = 0;
  while (k < 3 && (480 << k) <= samples) k++;
  return k;
}
static int log2_block(int n) { return n >= 64 ? 6 : (n >= 32 ? 5 : (n >= 16 ? 4 : 3)); }

// Reads the input one frame ahead of the encoder on a thread of its own.
class ReadAhead {
 public:
  // max_frames < 0: all of them.
  ReadAhead(Y4mReader& reader, int width, int height, int max_frames)
      : reader_(reader), left_(max_frames) {
    for (auto& f : buf_) f.alloc(width, height);
    thread_ = std::thread([this] { work(); });
  }
  ~ReadAhead() {
    {
      std::lock_guard<std::mutex> lock(m_);
      stop_ = true;
    }
    cv_.notify_all();
    thread_.join();
  }
  // The next frame, or null at the end of the input. It is valid until the
  // call after the next one.
  const Frame* next() {
    std::unique_lock<std::mutex> lock(m_);
    cv_.wait(lock, [this] { return state_ != FILLING; });
    if (state_ == END) return nullptr;
    const Frame* f = &buf_[fill_];
    fill_ ^= 1;
    state_ = FILLING;
    lock.unlock();
    cv_.notify_all();
    return f;
  }

 private:
  enum { FILLING, READY, END };
  void work() {
    for (;;) {
      const bool ok = left_ != 0 && reader_.read(buf_[fill_]);
      if (left_ > 0) left_--;
      std::unique_lock<std::mutex> lock(m_);
      state_ = ok ? READY : END;
      cv_.notify_all();
      if (!ok) return;
      cv_.wait(lock, [this] { return stop_ || state_ == FILLING; });
      if (stop_) return;
    }
  }

  Y4mReader& reader_;
  int left_;
  Frame buf_[2];
  int fill_ = 0;  // the buffer the thread fills; changes only while it waits
  int state_ = FILLING;
  bool stop_ = false;
  std::mutex m_;
  std::condition_variable cv_;
  std::thread thread_;
};
int main(int argc, char** argv) {
  std::string in, out, recon_path, trace_path;
  EncoderConfig cfg;
  cfg.threads = av1c_max((int)std::thread::hardware_concurrency(), 1);
  cfg.tile_cols_log2 = cfg.tile_rows_log2 = -1;  // by picture size
  int max_frames = -1;
  bool stats = false, timing = false;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) {
        usage();
        exit(2);
      }
      return argv[++i];
    };
    if (a == "-i") in = next();
    else if (a == "-o") out = next();
    else if (a == "--q") cfg.base_q_idx = atoi(next());
    else if (a == "--bitrate") cfg.bitrate_kbps = atoi(next());
    else if (a == "--scenecut") cfg.scenecut = atoi(next()) != 0;
    else if (a == "--keyint") cfg.keyint = atoi(next());
    else if (a == "--key-q-offset") cfg.key_q_offset = atoi(next());
    else if (a == "--cdf-update") cfg.cdf_update = atoi(next()) != 0;
    else if (a == "--frames") max_frames = atoi(next());
    else if (a == "--recon") recon_path = next();
    else if (a == "--min-block") cfg.min_block_log2 = log2_block(atoi(next()));
    else if (a == "--max-block") cfg.max_block_log2 = log2_block(atoi(next()));
    else if (a == "--partition") cfg.partition = strcmp(next(), "fixed") == 0 ? PARTITION_POLICY_FIXED : PARTITION_POLICY_VARIANCE;
    else if (a == "--intra-modes") cfg.intra_modes = atoi(next());
    else if (a == "--adst") cfg.adst = atoi(next()) != 0;
    else if (a == "--tile-cols-log2") cfg.tile_cols_log2 = atoi(next());
    else if (a == "--tile-rows-log2") cfg.tile_rows_log2 = atoi(next());
    else if (a == "--threads") cfg.threads = atoi(next());
    else if (a == "--fuzz") cfg.fuzz_seed = (uint32_t)strtoul(next(), nullptr, 10);
    else if (a == "--trace") trace_path = next();
    else if (a == "--stats") stats = true;
    else if (a == "--inter-round") cfg.inter_round = atoi(next());
    else if (a == "--deblock") cfg.deblock = (float)atof(next());
    else if (a == "--share-passes") cfg.share_passes = atoi(next());
    else if (a == "--spread-passes") cfg.spread_passes = atoi(next());
    else if (a == "--wide-range") cfg.wide_range = atoi(next());
    else if (a == "--tx-select") cfg.tx_select = atoi(next());
    else if (a == "--tx-lambda") cfg.tx_lambda = (float)atof(next());
    else if (a == "--me-lambda") cfg.me_lambda = (float)atof(next());
    else if (a == "--gpu") cfg.gpu = true;
    else if (a == "--gpu-check") cfg.gpu_check = true;
    else if (a == "--no-psnr") cfg.host_recon = false;
    else if (a == "--timing") timing = true;
    else {
      usage();
      return 2;
    }
  }
  if (in.empty() || out.empty()) {
    usage();
    return 2;
  }

  Y4mReader reader;
  std::string err;
  if (!reader.open(in, &err)) {
    fprintf(stderr, "error: %s\n", err.c_str());
    return 1;
  }
  cfg.width = reader.width();
  cfg.height = reader.height();
  cfg.fps_num = reader.fps_num();
  cfg.fps_den = reader.fps_den();
  cfg.full_range = reader.full_range();
  if (cfg.tile_cols_log2 < 0) cfg.tile_cols_log2 = auto_tile_log2(cfg.width);
  if (cfg.tile_rows_log2 < 0) cfg.tile_rows_log2 = auto_tile_log2(cfg.height);
  FILE* trace = nullptr;
  if (!trace_path.empty()) {
    trace = fopen(trace_path.c_str(), "w");
    cfg.trace = trace;
  }
  FILE* recon = nullptr;
  if (!recon_path.empty() && !(recon = fopen(recon_path.c_str(), "wb"))) {
    fprintf(stderr, "error: cannot write %s\n", recon_path.c_str());
    return 1;
  }
  IvfWriter ivf;
  if (!ivf.open(out, cfg.width, cfg.height, cfg.fps_num, cfg.fps_den)) {
    fprintf(stderr, "error: cannot write %s\n", out.c_str());
    return 1;
  }

  if (!recon_path.empty()) cfg.host_recon = true;
  // Declared before the encoder, which may page-lock the frame buffers.
  ReadAhead ahead(reader, cfg.width, cfg.height, max_frames);
  Encoder enc(cfg);
  if (!enc.error().empty()) {
    fprintf(stderr, "error: %s\n", enc.error().c_str());
    return 1;
  }
  const auto t_all = std::chrono::steady_clock::now();
  double ms_pixel = 0, ms_entropy = 0, ms_key = 0;
  int inter_frames = 0;
  std::vector<uint8_t> tu;
  size_t total_bytes = 0;
  double psnr[3] = {0, 0, 0};
  double enc_seconds = 0;
  int frames = 0;  // temporal units written
  // Writes a temporal unit; with a delayed encoder it belongs to an earlier
  // frame than the one just passed in.
  auto emit = [&](const FrameStats& st) {
    if (tu.empty()) return;
    ivf.write_frame(tu.data(), tu.size(), (uint64_t)frames);
    total_bytes += st.bytes;
    if (stats)
      fprintf(stderr,
              "%4d %c q %3d scene %.2f %7zu B  %.2f dB  mode %6zu mv %6zu coef %7zu bits  blk %d/%d/%d/%d skip %d  "
              "nearest %d near %d global %d new %d\n",
              frames, st.key ? 'K' : 'P', st.q, st.scene, st.bytes, st.psnr_y, st.bits_mode, st.bits_mv, st.bits_coef,
              st.blocks[0], st.blocks[1], st.blocks[2], st.blocks[3], st.skips, st.modes[0],
              st.modes[1], st.modes[2], st.modes[3]);
    if (stats && !st.key)
      fprintf(stderr,
              "       coef bits y/u/v %zu/%zu/%zu  nonzero %d/%d/%d  pred mad %.2f  "
              "tx %d/%d/%d/%d\n",
              st.bits_plane[0], st.bits_plane[1], st.bits_plane[2], st.nonzero[0], st.nonzero[1],
              st.nonzero[2], st.pred_mad, st.tx[0], st.tx[1], st.tx[2], st.tx[3]);
    if (st.key) {
      ms_key += st.ms_entropy;
    } else {
      ms_pixel += st.ms_pixel;
      ms_entropy += st.ms_entropy;
      inter_frames++;
    }
    psnr[0] += st.psnr_y;
    psnr[1] += st.psnr_u;
    psnr[2] += st.psnr_v;
    frames++;
  };
  while (const Frame* frame = ahead.next()) {
    tu.clear();
    const auto t0 = std::chrono::steady_clock::now();
    const FrameStats st = enc.encode(*frame, tu);
    enc_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!enc.error().empty()) {
      fprintf(stderr, "error: %s\n", enc.error().c_str());
      return 1;
    }
    if (recon) write_yuv(recon, enc.recon());
    emit(st);
  }
  {
    tu.clear();
    const auto t0 = std::chrono::steady_clock::now();
    const FrameStats st = enc.flush(tu);
    enc_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    emit(st);
  }
  ivf.close();
  if (recon) fclose(recon);
  if (trace) fclose(trace);
  if (frames == 0) {
    fprintf(stderr, "error: no frames read\n");
    return 1;
  }
  const double fps = (double)cfg.fps_num / cfg.fps_den;
  if (timing) {
    const double all = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
    fprintf(stderr, "timing: inter frames %d  pixel %.3f ms  entropy %.3f ms  | key frames %d  %.2f ms  | "
                    "wall %.3f s (%.1f fps with file io)\n",
            inter_frames, inter_frames ? ms_pixel / inter_frames : 0.0,
            inter_frames ? ms_entropy / inter_frames : 0.0, frames - inter_frames,
            frames > inter_frames ? ms_key / (frames - inter_frames) : 0.0, all, frames / all);
  }
  // The result goes where the stream does not.
  fprintf(out == "-" ? stderr : stdout,
          "frames %d  bytes %zu  kbps %.1f  psnr_y %.3f  psnr_u %.3f  psnr_v %.3f  enc_fps %.2f\n",
          frames, total_bytes, total_bytes * 8.0 * fps / frames / 1000.0, psnr[0] / frames,
         psnr[1] / frames, psnr[2] / frames, frames / enc_seconds);
  // Before the process winds down: the result has been seen to get lost there.
  fflush(stdout);
  return 0;
}
