// Data shared between the stages of the encoder.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include "av1c_spec_tables.h"
#include "../av1/restoration.h"

namespace av1c {

// Rounding offsets of the quantizer in 1/256 of a step.
enum : int { QUANT_ROUND_INTRA = 96, QUANT_ROUND_INTER = 70, QUANT_ROUND_INTER_HIGH = 96 };

// Default (zig-zag) scans of the square transform sizes as one integer type.
struct ScanTables {
  uint16_t s4[16], s8[64], s16[256], s32[1024];
  // The inverse: inv[offset(n) + position] is the scan index of a position.
  enum { INV_SIZE = 16 + 64 + 256 + 1024 };
  uint16_t inv[INV_SIZE];
  ScanTables() {
    for (int i = 0; i < 16; i++) s4[i] = spec::Default_Scan_4x4[i];
    for (int i = 0; i < 64; i++) s8[i] = spec::Default_Scan_8x8[i];
    for (int i = 0; i < 256; i++) s16[i] = spec::Default_Scan_16x16[i];
    for (int i = 0; i < 1024; i++) s32[i] = spec::Default_Scan_32x32[i];
    for (int n = 2; n <= 5; n++)
      for (int i = 0; i < 1 << (2 * n); i++) inv[inv_offset(n) + get(n)[i]] = (uint16_t)i;
  }
  // n = log2 of the transform side; 64x64 uses the 32x32 scan.
  const uint16_t* get(int n) const { return n == 2 ? s4 : (n == 3 ? s8 : (n == 4 ? s16 : s32)); }
  static int inv_offset(int n) { return n == 2 ? 0 : (n == 3 ? 16 : (n == 4 ? 80 : 336)); }
};
inline const ScanTables& scan_tables() {
  static const ScanTables t;
  return t;
}

// The decisions and quantized residual of an inter frame, produced by the
// pixel stages (CPU reference or CUDA) and consumed by the entropy coder.
struct InterData {
  int w8 = 0, h8 = 0;            // frame size in 8x8 units
  std::vector<uint8_t> blk;      // log2 size of the block covering each unit
  std::vector<int16_t> mv;       // per unit: row, col in 1/8 sample (even)
  std::vector<uint8_t> tx;       // per unit: log2 size of the luma transform blocks
  int coef_stride[3] = {0, 0, 0};
  std::vector<int16_t> coef[3];  // quantized levels in plane layout; a transform
                                 // block keeps its (at most 32x32) levels at
                                 // its own position
  std::vector<uint16_t> eob[3];  // per unit, valid at the origins of transform blocks
  std::vector<uint32_t> sad;     // per unit, valid at the origins of blocks: luma
                                 // SAD of the block's prediction
  uint64_t luma_sad = 0;         // the sum of sad over the blocks
  // CDEF
  int sbw = 0;                   // superblocks in a row of the frame
  std::vector<uint8_t> cdef_idx; // per superblock: its CDEF strength set, when the
                                 // frame has more than one
  std::vector<uint8_t> sb_q;     // per superblock: its quantizer index, for the frames
                                 // whose superblocks have quantizers of their own
  // Intra blocks in inter frames: per unit 0, or for the units of an intra
  // block 1 + its luma mode + 16 * its chroma mode (ik_intra_pack). Such a
  // block has one luma transform block of its own size, and no vector.
  std::vector<uint8_t> intra;
  // Frames with two references. Per unit, what its block predicts from:
  // reference 0, reference 1, or 2: the mean of both (a compound block), with
  // mv into reference 0 and mv2 into reference 1.
  std::vector<uint8_t> ref;
  std::vector<int16_t> mv2;      // per unit: row, col in 1/8 sample (even)
  // The motion field of the frame, when it has one (InterParams::mf): per
  // unit row and col of the projected vector into reference 0, then into
  // reference 1; row -32768: none.
  std::vector<int16_t> mf;
  // With transform types (InterParams::any_tx_types): per unit, the type of
  // the luma transform block that starts there.
  std::vector<uint8_t> txt;
  // What the encoder says of the frame; the entropy coder reads it.
  int refs = 1;                  // references a block chooses from
  bool comp = false;             // blocks may be compound blocks
  // Loop restoration: the encoder sets lr.p (enable, unit sizes) and the
  // grid, the pixel stage the types of the planes and the units.
  LrFrame lr;
  // Interpolation filters: per unit the filter of its block, and after the
  // units (filt[w8 * h8]) the interpolation_filter of the frame, 4 for
  // SWITCHABLE; the units only count then.
  std::vector<uint8_t> filt;

  void alloc(int mi_cols, int mi_rows, const int stride[3], const int rows[3]) {
    sbw = (mi_cols + 15) >> 4;
    cdef_idx.assign((size_t)sbw * ((mi_rows + 15) >> 4), 0);
    w8 = mi_cols >> 1;
    h8 = mi_rows >> 1;
    ref.assign((size_t)w8 * h8, 0);
    blk.assign((size_t)w8 * h8, 3);
    mv.assign((size_t)w8 * h8 * 2, 0);
    mv2.assign((size_t)w8 * h8 * 2, 0);
    tx.assign((size_t)w8 * h8, 3);
    sad.assign((size_t)w8 * h8, 0);
    intra.assign((size_t)w8 * h8, 0);
    mf.assign((size_t)w8 * h8 * 4, 0);
    txt.assign((size_t)w8 * h8, 0);
    filt.assign((size_t)w8 * h8 + 1, 0);
    for (int p = 0; p < 3; p++) {
      coef_stride[p] = stride[p];
      coef[p].assign((size_t)stride[p] * rows[p], 0);
      eob[p].assign((size_t)w8 * h8, 0);
    }
  }
};

inline void cpu_pause() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#else
  std::this_thread::yield();
#endif
}

// Worker threads that live as long as their owner (an encoder), so that the
// many short parallel loops of a frame do not each create threads. A frame
// takes a few milliseconds and has several such loops, so a worker first
// spins for the next one and only then sleeps: waking a sleeping thread
// takes longer than many of the loops do.
class ThreadPool {
 public:
  ThreadPool() {}
  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lock(m_);
      stop_.store(true);
    }
    wake_.notify_all();
    for (auto& w : workers_) w.join();
  }
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  // Calls job() on `helpers` workers and on the caller, and returns when all
  // of them are done. Calls from inside a job run on the caller alone.
  template <class F>
  void run(int helpers, F& job) {
    if (helpers <= 0 || inside()) {
      job();
      return;
    }
    if (helpers > kMaxHelpers) helpers = kMaxHelpers;
    std::lock_guard<std::mutex> one_at_a_time(run_mutex_);
    struct Call {
      static void invoke(void* p) { (*(F*)p)(); }
    };
    while ((int)workers_.size() < helpers) {
      const int id = (int)workers_.size();
      workers_.emplace_back([this, id] { work(id); });
    }
    fn_ = &Call::invoke;
    arg_ = &job;
    active_.store(helpers, std::memory_order_relaxed);
    {
      // The call number and how many workers it wants change together: a
      // worker that is not part of a call may only notice it after the next
      // one has started, and must not take that one's count for its own.
      std::lock_guard<std::mutex> lock(m_);
      call_.store(((call_.load(std::memory_order_relaxed) >> 16) + 1) << 16 | (uint64_t)helpers,
                  std::memory_order_release);
    }
    if (sleepers_.load(std::memory_order_acquire) > 0) wake_.notify_all();
    inside() = true;
    job();
    inside() = false;
    for (int spin = 0; active_.load(std::memory_order_acquire) != 0; spin++) {
      if (spin < 4000) cpu_pause();
      else std::this_thread::yield();
    }
  }

 private:
  static bool& inside() {
    static thread_local bool v = false;
    return v;
  }
  void work(int id) {
    inside() = true;
    uint64_t seen = 0;
    for (;;) {
      uint64_t g;
      for (int spin = 0; (g = call_.load(std::memory_order_acquire)) == seen;) {
        if (stop_.load(std::memory_order_relaxed)) return;
        if (++spin < kSpin) {
          cpu_pause();
          continue;
        }
        std::unique_lock<std::mutex> lock(m_);
        sleepers_.fetch_add(1, std::memory_order_release);
        wake_.wait(lock, [&] { return stop_.load() || call_.load() != seen; });
        sleepers_.fetch_sub(1, std::memory_order_release);
      }
      if (stop_.load(std::memory_order_relaxed)) return;
      seen = g;
      // fn_ and arg_ were set before the call started, and the next call
      // starts only after every worker of this one is done.
      if (id < (int)(g & 0xffff)) {
        fn_(arg_);
        active_.fetch_sub(1, std::memory_order_release);
      }
    }
  }

  enum { kSpin = 3000, kMaxHelpers = 0xffff };  // kSpin: about 0.1 ms
  std::mutex m_, run_mutex_;
  std::condition_variable wake_;
  std::vector<std::thread> workers_;
  void (*fn_)(void*) = nullptr;
  void* arg_ = nullptr;
  std::atomic<uint64_t> call_{0};  // number of the call << 16 | workers it wants
  std::atomic<int> active_{0}, sleepers_{0};
  std::atomic<bool> stop_{false};
};

// Runs fn(i) for i in [0, n) on up to `threads` threads of the pool; without
// a pool, on the caller.
template <class F>
void parallel_for(ThreadPool* pool, int n, int threads, F fn) {
  if (!pool || threads <= 1 || n <= 1) {
    for (int i = 0; i < n; i++) fn(i);
    return;
  }
  std::atomic<int> next{0};
  auto job = [&] {
    for (int i; (i = next.fetch_add(1)) < n;) fn(i);
  };
  pool->run((threads < n ? threads : n) - 1, job);
}

}  // namespace av1c