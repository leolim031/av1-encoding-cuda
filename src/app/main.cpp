// av1cuda command line encoder: y4m in, or H.264 / HEVC decoded on the GPU;
// IVF out; either may be a pipe.
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../common/frame.h"
#include "../enc/encoder.h"
#include "../enc/nvdec.h"

using namespace av1c;

static void usage() {
  fprintf(stderr,
          "usage: av1cuda -i in.y4m -o out.ivf [options]\n"
          "  -i, -o             \"-\" reads the standard input, writes the standard output\n"
          "  --nvdec h264|hevc  the input is an H.264 or HEVC stream with start codes (Annex B):\n"
          "                     the GPU decodes it and the frames stay in its memory (needs --gpu)\n"
          "  --fps N[/D]        frame rate, instead of what the input tells\n"
          "rate and quality\n"
          "  --q N              quantizer index 1..255 of inter frames (default 100)\n"
          "  --bitrate K        aim at K kbit/s on average instead of a fixed quantizer\n"
          "  --keyint N         key frame interval (default 250; 1: all key, 0: first only)\n"
          "  --scenecut 0|1     key frame where the scene changes (default 1)\n"
          "  --key-q-offset N   quantizer of key frames against inter frames (default -30)\n"
          "speed\n"
          "  --preset NAME      fastest, fast, balanced (default), small or smallest: which\n"
          "                     tools are on, from the fastest encode to the smallest file.\n"
          "                     Up to balanced: CDEF, long-term reference, B frames, intra\n"
          "                     blocks in inter frames; small adds a pyramid of 3 B frames, a\n"
          "                     wider search, 1/8-sample vectors and decisions by cost;\n"
          "                     smallest adds more of those, transform types and quantizers\n"
          "                     per superblock from a lookahead;\n"
          "                     options after it change what it set\n"
          "  --gpu              run the pixel stages of inter frames with CUDA\n"
          "  --no-psnr          do not fetch the reconstruction of inter frames (GPU); the\n"
          "                     encoder then works one frame ahead of its output\n"
          "  --parallel N       encode N segments of the input at once; the input must be\n"
          "                     a y4m file, and every segment starts with a key frame\n"
          "  --segment N        frames per segment with --parallel (default: --keyint)\n"
          "  --threads N        threads for tiles (default: all cores)\n"
          "  --tile-cols-log2 N, --tile-rows-log2 N   (default -1: by picture size; -2: half\n"
          "                     as many each way, which smallest uses since tiles cost bits)\n"
          "  --key-tile-cols-log2 N, --key-tile-rows-log2 N   tiles of key frames (default -1:\n"
          "                     as the other frames; -2: a few, by picture size)\n"
          "tools\n"
          "  --deblock X        strength of the deblocking filter against its default; 0: off\n"
          "  --top-range N      range of the motion search at the smallest size of the frame,\n"
          "                     in its samples (default 8; small and smallest: 16; at most\n"
          "                     24)\n"
          "  --wide-range N     range of the wide motion search (default 16; 0: off)\n"
          "  --spread-passes N  passes spreading vectors between blocks (default 1)\n"
          "  --share-passes N   passes sharing vectors between neighbours (default 3)\n"
          "  --me-lambda X      weight of vector bits in the motion search (default 0.35)\n"
          "  --tx-select N      luma transform size: 0 largest, 1 by cost, 2 smallest\n"
          "  --tx-lambda X      weight of bits in that choice (default 0.06)\n"
          "  --tx-types N       inter blocks choose the type of each luma transform by cost from\n"
          "                     1: DCT/ADST, 2: also FLIPADST, 3: also IDTX, 4: all 16 types,\n"
          "                     5: all but IDTX (default 0: DCT only; smallest: 5)\n"
          "  --tx-type-fuzz N   testing: transform type N-1 wherever allowed (1..16), or\n"
          "                     random types (above 16)\n"
          "  --repeat 0|1       a frame identical to the one before it shows that one again (default 1)\n"
          "  --inter-round N    quantizer rounding of inter frames in 1/256 (default 70)\n"
          "  --inter-round-high N  the same between two levels that are not zero (default 96)\n"
          "  --rd-zero X        weight of bits when a transform block may become all zero;\n"
          "                     0: off (default 0.11)\n"
          "  --cdf-update 0|1   inter frames inherit symbol statistics (default 1)\n"
          "  --rd-decide N      inter frames decide by what a choice costs to code, not by\n"
          "                     SAD; sum of 1 block sizes, 2 vector sharing, 4 sub-sample\n"
          "                     vectors, 8 compound prediction (default 0; small: 9,\n"
          "                     smallest: 15)\n"
          "  --leaf-light 0|1   B frames that nothing refers to share vectors in one pass and\n"
          "                     refine them by SAD (default 0; small and smallest: 1)\n"
          "  --mode-lambda X    weight of bits in those decisions (default 0.08)\n"
          "  --mode-block-bits N  bits a block is taken to cost by itself (default 6)\n"
          "  --key-rd N         key frames decide block sizes and modes by rate and distortion,\n"
          "                     trying N luma modes of a block for real (default 0: off;\n"
          "                     small and smallest: 2)\n"
          "  --key-lambda X     weight of bits in that (default 0.08)\n"
          "  --intra-rd N       inter frames: the entropy coder decides with the bits it writes\n"
          "                     which squares become intra blocks, coded as in key frames.\n"
          "                     1: anchors, 2: and B frames that are referred to, 3: all\n"
          "                     (default 0: off)\n"
          "  --intra-rd-modes N, --intra-rd-lambda X   luma modes it codes on trial (3), weight\n"
          "                     of bits (0.08)\n"
          "  --intra-rd-prune X, --intra-rd-split X, --intra-rd-min N   it tries no smaller intra\n"
          "                     blocks where one costs X times the inter block (2.0), has fewer\n"
          "                     than X bits per 8x8 (0), or is of size N: 8, 16, 32, 64 (8)\n"
          "  --intra-rd-exit X, --intra-rd-near X   it gives an intra block up when its luma alone\n"
          "                     costs X times the inter block (1.0); codes on trial only the\n"
          "                     modes that predict within X times the best (default: all)\n"
          "  --intra-rdoq X     blocks coded on the CPU (key frames, --intra-rd): levels chosen\n"
          "                     by rate and distortion, bits weighing X times what they do in\n"
          "                     the mode decision (default 1; 0: fixed rounding)\n"
          "  --intra-rdoq-trials 0|1   the trials that choose modes quantize that way too (1)\n"
          "  --inter-rdoq X     with --intra-rd: the levels of inter blocks are chosen again\n"
          "                     the same way (default 0: off)\n"
          "  --inter-tx-rd N    with --inter-rdoq: 1: the luma transform types of inter blocks\n"
          "                     (the two-dimensional ones) are chosen by quantizing each for\n"
          "                     real, 2: and the transform sizes (default 0)\n"
          "  --inter-rd N       with --intra-rd: the entropy coder also decides the inter blocks\n"
          "                     by the bits it writes: it predicts on the CPU and codes on trial\n"
          "                     the vectors of the blocks around, merged and split blocks.\n"
          "                     1: anchors, 2: and B frames (default 0: off)\n"
          "  --inter-rd-search N, --inter-rd-gate X   those candidates are refined to 1/8 sample:\n"
          "                     0 no, 1 with one reference, 2 and pairs (2); a square is left\n"
          "                     alone when it already costs under X bits per 8x8 (1.1)\n"
          "  --obmc 0|1         with --inter-rd: blocks may blend their prediction with those of\n"
          "                     the vectors above and to the left (default 0)\n"
          "  --rect N           with --inter-rd: squares may be cut in two blocks, one above the\n"
          "                     other or side by side; each half codes N candidates on trial\n"
          "                     (default 0: off)\n"
          "  --masked-comp N    with --inter-rd: blocks with two references may blend them by a\n"
          "                     mask: 1 from how far the predictions are apart, 2 or along a\n"
          "                     wedge (default 0: off)\n"
          "  --p-compound 0|1   with --inter-rd: frames that are not B frames may have blocks\n"
          "                     with two references too (default 0)\n"
          "  --tx-1d N          with --inter-tx-rd: the one-dimensional transform types are\n"
          "                     tried too. 1: the DCT ones, 2: all (default 0)\n"
          "  --p-lambda X, --bref-lambda X, --b-lambda X   --intra-rd-lambda counts X times in\n"
          "                     anchors, B frames that are referred to, the other B frames (1)\n"
          "  --filter-intra 0|1, --intra-edge 0|1   those blocks: luma up to 32x32 may be\n"
          "                     predicted by a recursive filter; directional modes predict\n"
          "                     from filtered edges (with it the GPU makes no intra blocks)\n"
          "                     (default 0; small and smallest: the filter\n"
          "                     alone)\n"
          "  --lf-search 0|1    key frames and frames with --intra-rd: the deblocking levels\n"
          "                     that leave the least error, of a few around the default\n"
          "                     (default 0)\n"
          "  --intra-tx-search 0|1   those blocks, up to 16x16: the transform type of luma by\n"
          "                     trial (default 0)\n"
          "  --cfl 0|1          those blocks, up to 32x32: chroma from luma prediction (default\n"
          "                     0; small and smallest: 1)\n"
          "  --min-block N, --max-block N   block sizes: 8, 16, 32, 64 (default 8, 64)\n"
          "  --partition MODE   key frames: fixed | variance (default variance)\n"
          "  --intra-modes N    0: DC only, 1: non-directional + V/H, 2: all (default 2)\n"
          "  --adst 0|1         mode dependent luma transform type (default 1)\n"
          "  --cdef 0|1         directional enhancement filter after deblocking (default 1)\n"
          "  --cdef-strength X  its strengths against their default (default 1)\n"
          "  --cdef-bits N      inter frames: 2^N strength sets, one per superblock (default 1;\n"
          "                     small and smallest: 2)\n"
          "  --cdef-damping N   3..6 (default 0: by the quantizer)\n"
          "  --restoration N    loop restoration after CDEF, per unit the filter that pays:\n"
          "                     0 off, 1 Wiener or self-guided, 2 self-guided, 3 Wiener (default 0)\n"
          "  --lr-unit N        size of its units: 64, 128 or 256 luma samples (default 256)\n"
          "  --lr-uv-shift 0|1  chroma units half that size (default 0)\n"
          "  --lr-lambda X      weight of bits in its choices (default 0.1)\n"
          "  --sb-q N           1: key frames and anchors give every superblock a quantizer\n"
          "                     of its own, lower where the frames after it predict more\n"
          "                     from it (default 0; smallest: 1; uses --lookahead)\n"
          "  --sb-q-strength X  how far those go (default 1)\n"
          "  --sb-q-res N       they differ from the frame's by multiples of 2^N (default 2)\n"
          "  --sb-q-fuzz N      testing: random ones in every frame, at most N away\n"
          "  --sb-q-analysis N  what --sb-q looks at: 0 the frame before at 1/8 size; 1 a\n"
          "                     motion search at 1/2 size along the references the frames\n"
          "                     get; 2 that, and the middle B frame of a pyramid as well\n"
          "                     (default 0)\n"
          "  --tf N             temporal filter: key frames and anchors are coded from a\n"
          "                     motion-compensated mean of themselves and up to N frames\n"
          "                     on either side (default 0: off)\n"
          "  --tf-strength X    how strongly it averages; 1 is libaom's (default 0.35)\n"
          "  --lookahead N      frames read ahead of the one being coded (default 0;\n"
          "                     smallest: 16)\n"
          "  --cdef-fixed A,B,C,D   luma primary, secondary, chroma primary, secondary\n"
          "                     strength for every frame (-1: default)\n"
          "  --intra-in-inter 0|1  intra blocks in inter frames (default 1)\n"
          "  --intra-rounds N   rounds in which those blocks are tried (default 1)\n"
          "  --intra-waves N    waves of a superblock in a round, 1..15 (default 2)\n"
          "  --intra-max-block N  the largest block that is tried: 8, 16, 32 or 64 (default 64)\n"
          "  --intra-lambda X   weight of bits in that choice (default 0.06)\n"
          "  --intra-bias N     half bits an intra block is taken to cost extra (default 12)\n"
          "  --intra-gate X     try a block whose intra SAD is below X times its inter SAD (default 1)\n"
          "  --intra-min X      and whose inter SAD per sample is at least X quantizer steps (default 0)\n"
          "  --refs 1|2         references of an inter frame: the frame before, or also a\n"
          "                     long-term one (default 2)\n"
          "  --gold-interval N  the long-term reference is replaced every N frames\n"
          "                     (default 16; 0: it stays the key frame)\n"
          "  --gold-q-offset N  quantizer of the frames that replace it (default -30)\n"
          "  --ref2-bias X      bits the long-term reference must save in a block (default 2)\n"
          "  --ref2-search 0|1  the second reference gets a motion search of its own (default 0)\n"
          "  --bframes N        B frames in a row: frames coded after the frame that follows\n"
          "                     them, from that frame, the one before them or the mean of\n"
          "                     both; no frame refers to them (0 to 15, default 1; small\n"
          "                     and smallest: 3; 0 also means every frame leaves as soon as\n"
          "                     it has arrived)\n"
          "  --b-pyramid 0|1    of three or more B frames in a row the middle one is coded\n"
          "                     first and the others refer to it, each half in the same way\n"
          "                     (default 0; small and smallest: 1)\n"
          "  --order-hint 0|1   frames carry their place in display order (default 0)\n"
          "  --skip-mode 0|1    B frames: a block that takes both vectors from its neighbours\n"
          "                     and has no residual is one symbol; sets --order-hint (default 0)\n"
          "  --ref-mvs 0|1      the vectors of the references, carried along their motion to\n"
          "                     the frame, predict those of its blocks; sets --order-hint\n"
          "                     (default 0; small and smallest: 1)\n"
          "  --b-q-offset N     added to the quantizer of B frames (default 30)\n"
          "  --b-mid-q-offset N the same for that middle frame (default 12)\n"
          "  --b-share-passes N passes after the compound decision in which blocks of a B\n"
          "                     frame also take the vector pairs of neighbours (default 0)\n"
          "  --b-scene-max X    no B frames where a frame differs more than this from the\n"
          "                     one before it, as --stats prints it (default 0.29)\n"
          "  --b-compound 0|1   blocks of B frames may use the mean of both frames (default 1)\n"
          "  --b-comp-bias X    bits that must save in a block (default 2)\n"
          "  --b-ref2-bias X    bits the later frame must save in a block of a B frame (default 0)\n"
          "  --interp N         interpolation filter of inter frames: 0 regular, 1 smooth,\n"
          "                     2 sharp, 3 bilinear; -1 each frame chooses one; 4 each block\n"
          "                     chooses one; -2 each frame chooses between those (default 0)\n"
          "  --interp-bias X    bits a block is taken to pay for naming its filter (default 1)\n"
          "  --interp-search N  the filter of the motion decisions when filters are chosen\n"
          "                     (default 0)\n"
          "  --hp-mv N          1/8-sample motion vectors in inter frames whose quantizer is\n"
          "                     below N (default 0: none; small and smallest:\n"
          "                     128)\n"
          "  --hp-bias X        bits a vector must save to take the 1/8-sample step (default 0;\n"
          "                     small and smallest: 1)\n"
          "testing\n"
          "  --frames N         encode at most N frames\n"
          "  --start N          skip the first N frames (a y4m file)\n"
          "  --recon FILE       write the encoder's reconstruction as raw yuv420p\n"
          "  --gpu-check        --gpu, and compare every frame with the CPU\n"
          "  --fuzz SEED        random partitions and modes, for conformance tests\n"
          "  --simd 0|1         AVX2 in the CPU paths when the CPU has it; the output is the\n"
          "                     same either way (default 1)\n"
          "  --lr-fuzz SEED     random loop restoration types, unit sizes and parameters\n"
          "  --stats, --timing  per-frame statistics, time per stage\n"
          "  --trace FILE       symbol trace\n"
          "  --intra-force N    make about one block in N of the inter frames an intra block\n"
          "  --interp-fuzz 1    blocks of inter frames take interpolation filters at random\n");
}

// Tiles let the entropy coder use every core; one costs some bits, so small
// pictures get few: about one per 240 samples each way, at most 8 x 8.
static int auto_tile_log2(int samples) {
  int k = 0;
  while (k < 3 && (480 << k) <= samples) k++;
  return k;
}
// A setting of the tiles one way: -1 is by the picture size, -2 that with
// half as many where there are four or more.
static int tiles_by_setting(int setting, int samples) {
  if (setting >= 0) return setting;
  const int k = auto_tile_log2(samples);
  return setting == -2 && k > 1 ? k - 1 : k;
}
static int log2_block(int n) { return n >= 64 ? 6 : (n >= 32 ? 5 : (n >= 16 ? 4 : 3)); }

// Reads the input one frame ahead of the encoder on a thread of its own.
class ReadAhead {
 public:
  // Reads into the two frames at buf, which the caller has allocated.
  // max_frames < 0: all of them.
  ReadAhead(Y4mReader& reader, Frame* buf, long long max_frames)
      : reader_(reader), left_(max_frames), buf_(buf) {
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
  long long left_;
  Frame* buf_;
  int fill_ = 0;  // the buffer the thread fills; changes only while it waits
  int state_ = FILLING;
  bool stop_ = false;
  std::mutex m_;
  std::condition_variable cv_;
  std::thread thread_;
};

// What the frames written so far add up to.
struct Totals {
  int frames = 0, inter_frames = 0;
  size_t bytes = 0;
  double psnr[3] = {0, 0, 0};
  double ms_pixel = 0, ms_entropy = 0, ms_key = 0;
};

// Writes a temporal unit and adds its statistics.
static void emit(IvfWriter& ivf, Totals& t, const FrameStats& st, const std::vector<uint8_t>& tu,
                 bool stats) {
  if (tu.empty()) return;
  ivf.write_frame(tu.data(), tu.size(), (uint64_t)t.frames);
  t.bytes += st.bytes;
  if (stats)
    fprintf(stderr,
            "%4d %c q %3d scene %.2f %7zu B  %.2f dB  mode %6zu mv %6zu coef %7zu bits  blk %d/%d/%d/%d skip %d  "
            "nearest %d near %d global %d new %d\n",
            t.frames, st.key ? 'K' : st.type, st.q, st.scene, st.bytes, st.psnr_y, st.bits_mode, st.bits_mv, st.bits_coef,
            st.blocks[0], st.blocks[1], st.blocks[2], st.blocks[3], st.skips, st.modes[0],
            st.modes[1], st.modes[2], st.modes[3]);
  if (stats && !st.key)
    fprintf(stderr,
            "       coef bits y/u/v %zu/%zu/%zu  nonzero %d/%d/%d  pred mad %.2f  "
            "tx %d/%d/%d/%d\n",
            st.bits_plane[0], st.bits_plane[1], st.bits_plane[2], st.nonzero[0], st.nonzero[1],
            st.nonzero[2], st.pred_mad, st.tx[0], st.tx[1], st.tx[2], st.tx[3]);
  if (stats && st.intra)
    fprintf(stderr, "       intra blocks %d  %zu bits  %zu samples\n", st.intra, st.intra_bits, st.intra_area);
  if (stats && !st.key && (st.ref2 || st.comp || st.gold))
    fprintf(stderr, "       ref2 %d blocks  compound %d blocks%s\n", st.ref2, st.comp,
            st.gold ? "  becomes the long-term reference" : "");
  if (stats && st.skip_modes) fprintf(stderr, "       skip mode %d blocks\n", st.skip_modes);
  if (st.key) {
    t.ms_key += st.ms_entropy;
  } else {
    t.ms_pixel += st.ms_pixel;
    t.ms_entropy += st.ms_entropy;
    t.inter_frames++;
  }
  t.psnr[0] += st.psnr_y;
  t.psnr[1] += st.psnr_u;
  t.psnr[2] += st.psnr_v;
  t.frames++;
}

// Encodes `jobs` segments of a y4m file at once, each with an encoder of its
// own, and writes them in order. A segment is `segment` frames that start
// with a key frame and do not refer to the frames before them, so its bytes
// are those of encoding it alone. The pixel stages of the encoders share the
// GPU. *started is when all the encoders were ready.
static bool encode_parallel(const std::string& in, long long first, long long count, int segment,
                            int jobs, EncoderConfig cfg, IvfWriter& ivf, Totals& totals, bool stats,
                            std::chrono::steady_clock::time_point* started, std::string* err) {
  struct Segment {
    std::vector<std::vector<uint8_t>> units;
    std::vector<FrameStats> stats;
    bool done = false;
  };
  const long long nseg = (count + segment - 1) / segment;
  jobs = (int)std::min<long long>(jobs, nseg);
  cfg.threads = av1c_max(cfg.threads / jobs, 1);
  std::vector<Segment> segs((size_t)nseg);
  std::mutex m;
  std::condition_variable cv;
  long long next = 0, written = 0;
  int ready = 0;
  bool failed = false, go = false;
  auto fail = [&](const std::string& what) {
    std::lock_guard<std::mutex> lock(m);
    if (!failed) *err = what;
    failed = true;
    cv.notify_all();
  };
  auto worker = [&] {
    Y4mReader reader;
    std::string e;
    if (!reader.open(in, &e)) return fail(e);
    Frame buf[2];
    for (auto& f : buf) f.alloc(cfg.width, cfg.height);
    Encoder enc(cfg);
    if (!enc.error().empty()) return fail(enc.error());
    {
      std::lock_guard<std::mutex> lock(m);
      ready++;
      cv.notify_all();
    }
    std::vector<uint8_t> tu;
    for (bool again = false;; again = true) {
      long long seg;
      {
        // Not too far ahead of what is written: finished segments wait in memory.
        std::unique_lock<std::mutex> lock(m);
        cv.wait(lock, [&] { return failed || (go && (next >= nseg || next < written + 2 * jobs)); });
        if (failed || next >= nseg) return;
        seg = next++;
      }
      Segment& s = segs[(size_t)seg];
      const long long begin = first + seg * segment;
      const long long frames = std::min<long long>(segment, first + count - begin);
      if (!reader.seek_frame(begin)) return fail("cannot seek in " + in);
      if (again) enc.restart();
      {
        ReadAhead ahead(reader, buf, frames);
        auto keep = [&] {
          FrameStats st;
          for (tu.clear(); enc.next(tu, &st); tu.clear()) {
            s.units.push_back(tu);
            s.stats.push_back(st);
          }
        };
        while (const Frame* frame = ahead.next()) {
          enc.encode(*frame);
          if (!enc.error().empty()) return fail(enc.error());
          keep();
        }
        while (enc.flush()) keep();
        if (!enc.error().empty()) return fail(enc.error());
      }
      if ((long long)s.units.size() != frames) return fail("the input ended early");
      std::lock_guard<std::mutex> lock(m);
      s.done = true;
      cv.notify_all();
    }
  };
  std::vector<std::thread> threads;
  for (int i = 0; i < jobs; i++) threads.emplace_back(worker);
  {
    std::unique_lock<std::mutex> lock(m);
    cv.wait(lock, [&] { return failed || ready == jobs; });
    *started = std::chrono::steady_clock::now();
    go = true;
    cv.notify_all();
  }
  for (;;) {
    std::unique_lock<std::mutex> lock(m);
    cv.wait(lock, [&] { return failed || written >= nseg || segs[(size_t)written].done; });
    if (failed || written >= nseg) break;
    Segment& s = segs[(size_t)written];
    lock.unlock();
    for (size_t i = 0; i < s.units.size(); i++) emit(ivf, totals, s.stats[i], s.units[i], stats);
    std::vector<std::vector<uint8_t>>().swap(s.units);
    lock.lock();
    written++;
    cv.notify_all();
  }
  for (auto& t : threads) t.join();
  return !failed;
}

int main(int argc, char** argv) {
  std::string in, out, recon_path, trace_path, nvdec;
  int fps_num = 0, fps_den = 1;
  EncoderConfig cfg;
  cfg.threads = av1c_max((int)std::thread::hardware_concurrency(), 1);
  cfg.tile_cols_log2 = cfg.tile_rows_log2 = -1;  // by picture size
  long long max_frames = -1, start = 0;
  int parallel = 1, segment = 0;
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
    // (Two chains: the compiler limits how long one may be.)
    if (a == "--inter-rd") { cfg.inter_rd = atoi(next()); continue; }
    if (a == "--inter-rd-gate") { cfg.inter_rd_gate = (float)atof(next()); continue; }
    if (a == "--obmc") { cfg.obmc = atoi(next()) != 0; continue; }
    if (a == "--inter-rd-search") { cfg.inter_rd_search = atoi(next()); continue; }
    if (a == "--p-compound") { cfg.p_compound = atoi(next()) != 0; continue; }
    if (a == "--rect") { cfg.rect = atoi(next()); continue; }
    if (a == "--rect-bias") { cfg.rect_bias = (float)atof(next()); continue; }
    if (a == "--tx-1d") { cfg.tx_1d = atoi(next()); continue; }
    if (a == "--masked-comp") { cfg.masked_comp = atoi(next()); continue; }
    if (a == "--lf-search") { cfg.lf_search = atoi(next()); continue; }
    if (a == "--top-range") { cfg.top_range = atoi(next()); continue; }
    if (a == "--filter-intra") { cfg.filter_intra = atoi(next()); continue; }
    if (a == "--intra-edge") { cfg.intra_edge = atoi(next()); continue; }
    if (a == "--p-lambda") { cfg.p_lambda = (float)atof(next()); continue; }
    if (a == "--bref-lambda") { cfg.bref_lambda = (float)atof(next()); continue; }
    if (a == "--b-lambda") { cfg.b_lambda = (float)atof(next()); continue; }
    if (a == "-i") in = next();
    else if (a == "-o") out = next();
    else if (a == "--q") cfg.base_q_idx = atoi(next());
    else if (a == "--bitrate") cfg.bitrate_kbps = atoi(next());
    else if (a == "--scenecut") cfg.scenecut = atoi(next()) != 0;
    else if (a == "--keyint") cfg.keyint = atoi(next());
    else if (a == "--preset") {
      if (!apply_preset(cfg, next())) {
        fprintf(stderr, "--preset: fastest, fast, balanced, small or smallest\n");
        return 2;
      }
    }
    else if (a == "--key-q-offset") cfg.key_q_offset = atoi(next());
    else if (a == "--cdf-update") cfg.cdf_update = atoi(next()) != 0;
    else if (a == "--frames") max_frames = atoll(next());
    else if (a == "--start") start = atoll(next());
    else if (a == "--parallel") parallel = atoi(next());
    else if (a == "--segment") segment = atoi(next());
    else if (a == "--recon") recon_path = next();
    else if (a == "--min-block") cfg.min_block_log2 = log2_block(atoi(next()));
    else if (a == "--max-block") cfg.max_block_log2 = log2_block(atoi(next()));
    else if (a == "--partition") cfg.partition = strcmp(next(), "fixed") == 0 ? PARTITION_POLICY_FIXED : PARTITION_POLICY_VARIANCE;
    else if (a == "--intra-modes") cfg.intra_modes = atoi(next());
    else if (a == "--adst") cfg.adst = atoi(next()) != 0;
    else if (a == "--tile-cols-log2") cfg.tile_cols_log2 = atoi(next());
    else if (a == "--tile-rows-log2") cfg.tile_rows_log2 = atoi(next());
    else if (a == "--key-tile-cols-log2") cfg.key_tile_cols_log2 = atoi(next());
    else if (a == "--key-tile-rows-log2") cfg.key_tile_rows_log2 = atoi(next());
    else if (a == "--threads") cfg.threads = atoi(next());
    else if (a == "--fuzz") cfg.fuzz_seed = (uint32_t)strtoul(next(), nullptr, 10);
    else if (a == "--simd") cfg.simd = atoi(next()) != 0;
    else if (a == "--intra-rdoq") cfg.intra_rdoq = (float)atof(next());
    else if (a == "--inter-tx-rd") cfg.inter_tx_rd = atoi(next());
    else if (a == "--intra-rdoq-trials") cfg.intra_rdoq_trials = atoi(next());
    else if (a == "--cfl") cfg.cfl = atoi(next()) != 0;
    else if (a == "--intra-tx-search") cfg.intra_tx_search = atoi(next());
    else if (a == "--inter-rdoq") cfg.inter_rdoq = (float)atof(next());
    else if (a == "--trace") trace_path = next();
    else if (a == "--stats") stats = true;
    else if (a == "--inter-round") cfg.inter_round = atoi(next());
    else if (a == "--inter-round-high") cfg.inter_round_high = atoi(next());
    else if (a == "--rd-zero") cfg.rd_zero = (float)atof(next());
    else if (a == "--deblock") cfg.deblock = (float)atof(next());
    else if (a == "--share-passes") cfg.share_passes = atoi(next());
    else if (a == "--spread-passes") cfg.spread_passes = atoi(next());
    else if (a == "--wide-range") cfg.wide_range = atoi(next());
    else if (a == "--tx-select") cfg.tx_select = atoi(next());
    else if (a == "--tx-types") cfg.tx_types = atoi(next());
    else if (a == "--tx-type-fuzz") cfg.tx_type_fuzz = (uint32_t)strtoul(next(), nullptr, 10);
    else if (a == "--tx-lambda") cfg.tx_lambda = (float)atof(next());
    else if (a == "--rd-decide") cfg.rd_decide = atoi(next());
    else if (a == "--leaf-light") cfg.leaf_light = atoi(next()) != 0;
    else if (a == "--mode-lambda") cfg.mode_lambda = (float)atof(next());
    else if (a == "--mode-block-bits") cfg.mode_block_bits = atoi(next());
    else if (a == "--me-lambda") cfg.me_lambda = (float)atof(next());
    else if (a == "--cdef") cfg.cdef = atoi(next()) != 0;
    else if (a == "--cdef-strength") cfg.cdef_strength = (float)atof(next());
    else if (a == "--cdef-bits") cfg.cdef_bits = atoi(next());
    else if (a == "--sb-q") cfg.sb_q = atoi(next());
    else if (a == "--sb-q-res") cfg.sb_q_res_log2 = atoi(next());
    else if (a == "--sb-q-strength") cfg.sb_q_strength = (float)atof(next());
    else if (a == "--sb-q-fuzz") cfg.sb_q_fuzz = atoi(next());
    else if (a == "--sb-q-analysis") cfg.sb_q_analysis = atoi(next());
    else if (a == "--tf") cfg.tf = atoi(next());
    else if (a == "--tf-strength") cfg.tf_strength = (float)atof(next());
    else if (a == "--lookahead") cfg.lookahead = atoi(next());
    else if (a == "--cdef-damping") cfg.cdef_damping = atoi(next());
    else if (a == "--cdef-fixed") sscanf(next(), "%d,%d,%d,%d", &cfg.cdef_fixed[0], &cfg.cdef_fixed[1], &cfg.cdef_fixed[2], &cfg.cdef_fixed[3]);
    else if (a == "--restoration") cfg.restoration = atoi(next());
    else if (a == "--lr-unit") cfg.lr_unit = atoi(next());
    else if (a == "--lr-uv-shift") cfg.lr_uv_shift = atoi(next());
    else if (a == "--lr-lambda") cfg.lr_lambda = (float)atof(next());
    else if (a == "--lr-fuzz") cfg.lr_fuzz = (uint32_t)strtoul(next(), nullptr, 10);
    else if (a == "--gpu") cfg.gpu = true;
    else if (a == "--gpu-check") cfg.gpu_check = true;
    else if (a == "--no-psnr") cfg.host_recon = false;
    else if (a == "--repeat") cfg.repeat = atoi(next()) != 0;
    else if (a == "--timing") timing = true;
    else if (a == "--nvdec") nvdec = next();
    else if (a == "--fps") {
      const char* v = next();
      const char* den = strchr(v, '/');
      fps_num = atoi(v);
      fps_den = den ? atoi(den + 1) : 1;
    }
    // Intra blocks in inter frames.
    else if (a == "--intra-in-inter") cfg.intra_in_inter = atoi(next());
    else if (a == "--intra-rounds") cfg.intra_rounds = atoi(next());
    else if (a == "--intra-waves") cfg.intra_waves = atoi(next());
    else if (a == "--intra-max-block") cfg.intra_max_block = atoi(next());
    else if (a == "--intra-lambda") cfg.intra_lambda = (float)atof(next());
    else if (a == "--intra-bias") cfg.intra_bias = atoi(next());
    else if (a == "--intra-gate") cfg.intra_gate = (float)atof(next());
    else if (a == "--intra-min") cfg.intra_min = (float)atof(next());
    else if (a == "--intra-force") cfg.intra_force = atoi(next());
    // refs
    else if (a == "--refs") cfg.refs = atoi(next());
    else if (a == "--gold-interval") cfg.gold_interval = atoi(next());
    else if (a == "--gold-q-offset") cfg.gold_q_offset = atoi(next());
    else if (a == "--ref2-bias") cfg.ref2_bias = (float)atof(next());
    else if (a == "--bframes") cfg.bframes = atoi(next());
    else if (a == "--b-q-offset") cfg.b_q_offset = atoi(next());
    else if (a == "--b-ref2-bias") cfg.b_ref2_bias = (float)atof(next());
    else if (a == "--b-compound") cfg.b_compound = atoi(next()) != 0;
    else if (a == "--b-scene-max") cfg.b_scene_max = (float)atof(next());
    else if (a == "--b-comp-bias") cfg.b_comp_bias = (float)atof(next());
    else if (a == "--ref2-search") cfg.ref2_search = atoi(next()) != 0;
    else if (a == "--b-share-passes") cfg.b_share_passes = atoi(next());
    else if (a == "--b-pyramid") cfg.b_pyramid = atoi(next()) != 0;
    else if (a == "--b-mid-q-offset") cfg.b_mid_q_offset = atoi(next());
    else if (a == "--order-hint") cfg.order_hint = atoi(next()) != 0;
    else if (a == "--skip-mode") cfg.skip_mode = atoi(next()) != 0;
    else if (a == "--ref-mvs") cfg.ref_mvs = atoi(next()) != 0;
    else if (a == "--key-rd") cfg.key_rd = atoi(next());
    else if (a == "--intra-rd") cfg.intra_rd = atoi(next());
    else if (a == "--intra-rd-min") cfg.intra_rd_min = log2_block(atoi(next()));
    else if (a == "--intra-rd-split") cfg.intra_rd_split = (float)atof(next());
    else if (a == "--intra-rd-modes") cfg.intra_rd_modes = atoi(next());
    else if (a == "--intra-rd-lambda") cfg.intra_rd_lambda = (float)atof(next());
    else if (a == "--intra-rd-prune") cfg.intra_rd_prune = (float)atof(next());
    else if (a == "--intra-rd-near") cfg.intra_rd_near = (float)atof(next());
    else if (a == "--intra-rd-exit") cfg.intra_rd_exit = (float)atof(next());
    else if (a == "--key-lambda") cfg.key_lambda = (float)atof(next());
    else if (a == "--key-rd-prune") cfg.key_rd_prune = atoi(next()) != 0;
    else if (a == "--key-satd") cfg.key_satd = atoi(next()) != 0;
    else if (a == "--key-round") cfg.key_round = atoi(next());
    else if (a == "--interp") cfg.interp = atoi(next());
    else if (a == "--interp-fuzz") cfg.interp_fuzz = atoi(next());
    else if (a == "--interp-bias") cfg.interp_bias = (float)atof(next());
    else if (a == "--interp-search") cfg.interp_search = atoi(next());
    else if (a == "--hp-mv") cfg.hp_mv = atoi(next());
    else if (a == "--hp-bias") cfg.hp_bias = (float)atof(next());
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
  std::unique_ptr<NvDecoder> decoder;  // declared before the encoder, which reads its frames
  std::string err;
  if (!nvdec.empty()) {
    if (nvdec != "h264" && nvdec != "hevc") {
      usage();
      return 2;
    }
    if (!cfg.gpu && !cfg.gpu_check) err = "--nvdec needs --gpu";
    else if (parallel > 1 || start > 0) err = "--nvdec does not go with --parallel or --start";
    else {
#ifdef AV1C_CUDA
      decoder = open_nvdec(in, nvdec == "hevc" ? NV_CODEC_HEVC : NV_CODEC_H264, &err, frames_held(cfg));
#else
      err = "this build has no CUDA";
#endif
    }
    if (!decoder) {
      fprintf(stderr, "error: %s\n", err.c_str());
      return 1;
    }
    cfg.width = decoder->width();
    cfg.height = decoder->height();
    if (decoder->fps_num() > 0 && decoder->fps_den() > 0) {
      cfg.fps_num = decoder->fps_num();
      cfg.fps_den = decoder->fps_den();
    }
    cfg.full_range = decoder->full_range();
  } else {
    if (!reader.open(in, &err)) {
      fprintf(stderr, "error: %s\n", err.c_str());
      return 1;
    }
    cfg.width = reader.width();
    cfg.height = reader.height();
    cfg.fps_num = reader.fps_num();
    cfg.fps_den = reader.fps_den();
    cfg.full_range = reader.full_range();
  }
  if (fps_num > 0 && fps_den > 0) {
    cfg.fps_num = fps_num;
    cfg.fps_den = fps_den;
  }
  cfg.tile_cols_log2 = tiles_by_setting(cfg.tile_cols_log2, cfg.width);
  cfg.tile_rows_log2 = tiles_by_setting(cfg.tile_rows_log2, cfg.height);
  if (start > 0 && !reader.seek_frame(start)) {
    fprintf(stderr, "error: --start needs a y4m file with at least that many frames\n");
    return 1;
  }
  if (parallel > 1) {
    if (segment <= 0) segment = cfg.keyint;
    const char* why = reader.frame_count() < 0 ? "a y4m file as input"
                      : (segment <= 0 ? "--segment or a key frame interval"
                         : (!recon_path.empty() || !trace_path.empty() || cfg.fuzz_seed ? "no --recon, --trace or --fuzz" : nullptr));
    if (why) {
      fprintf(stderr, "error: --parallel needs %s\n", why);
      return 1;
    }
  }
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
  Totals totals;
  double enc_seconds = 0;
  auto t_all = std::chrono::steady_clock::now();  // from when the encoder is ready
  if (parallel > 1) {
    long long count = reader.frame_count() - start;
    if (max_frames >= 0) count = std::min(count, max_frames);
    if (count > 0 && !encode_parallel(in, start, count, segment, parallel, cfg, ivf, totals, stats, &t_all, &err)) {
      fprintf(stderr, "error: %s\n", err.c_str());
      return 1;
    }
    enc_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
  } else {
    // Declared before the encoder, which may page-lock the frame buffers.
    Frame buf[2];
    std::unique_ptr<ReadAhead> ahead;
    if (!decoder) {
      for (auto& f : buf) f.alloc(cfg.width, cfg.height);
      ahead.reset(new ReadAhead(reader, buf, max_frames));
    }
    Encoder enc(cfg);
    if (!enc.error().empty()) {
      fprintf(stderr, "error: %s\n", enc.error().c_str());
      return 1;
    }
    t_all = std::chrono::steady_clock::now();
    std::vector<uint8_t> tu;
    // Writes the temporal units that are complete: one for every frame, in
    // the order of the frames, but not always in the call that took the frame.
    auto drain = [&] {
      FrameStats st;
      for (tu.clear(); enc.next(tu, &st); tu.clear()) {
        if (recon) write_yuv(recon, enc.recon());
        emit(ivf, totals, st, tu, stats);
      }
    };
    // Encodes the frames next_frame() returns, on the host or in GPU memory.
    auto encode_all = [&](auto&& next_frame) {
      while (const auto* frame = next_frame()) {
        const auto t0 = std::chrono::steady_clock::now();
        enc.encode(*frame);
        enc_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!enc.error().empty()) {
          err = enc.error();
          return false;
        }
        drain();
      }
      return true;
    };
    bool ok;
    if (decoder) {
      long long left = max_frames;
      ok = encode_all([&]() -> const DeviceFrame* {
        if (left == 0) return nullptr;
        if (left > 0) left--;
        return decoder->next();
      });
      if (ok && !(err = decoder->error()).empty()) ok = false;
    } else {
      ok = encode_all([&] { return ahead->next(); });
    }
    if (!ok) {
      fprintf(stderr, "error: %s\n", err.c_str());
      return 1;
    }
    for (bool more = true; more;) {
      const auto t0 = std::chrono::steady_clock::now();
      more = enc.flush();
      enc_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      drain();
    }
    if (!enc.error().empty()) {
      fprintf(stderr, "error: %s\n", enc.error().c_str());
      return 1;
    }
  }
  ivf.close();
  if (recon) fclose(recon);
  if (trace) fclose(trace);
  const int frames = totals.frames, inter_frames = totals.inter_frames;
  if (frames == 0) {
    fprintf(stderr, "error: no frames read\n");
    return 1;
  }
  const double fps = (double)cfg.fps_num / cfg.fps_den;
  if (timing) {
    const double all = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
    fprintf(stderr, "timing: inter frames %d  pixel %.3f ms  entropy %.3f ms  | key frames %d  %.2f ms  | "
                    "wall %.3f s (%.1f fps with file io)\n",
            inter_frames, inter_frames ? totals.ms_pixel / inter_frames : 0.0,
            inter_frames ? totals.ms_entropy / inter_frames : 0.0, frames - inter_frames,
            frames > inter_frames ? totals.ms_key / (frames - inter_frames) : 0.0, all, frames / all);
  }
  // The result goes where the stream does not.
  fprintf(out == "-" ? stderr : stdout,
          "frames %d  bytes %zu  kbps %.1f  psnr_y %.3f  psnr_u %.3f  psnr_v %.3f  enc_fps %.2f\n",
          frames, totals.bytes, totals.bytes * 8.0 * fps / frames / 1000.0, totals.psnr[0] / frames,
          totals.psnr[1] / frames, totals.psnr[2] / frames, frames / enc_seconds);
  // Before the process winds down: the result has been seen to get lost there.
  fflush(stdout);
  return 0;
}
