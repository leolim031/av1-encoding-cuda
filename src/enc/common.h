// Data shared between the stages of the encoder.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include "av1c_spec_tables.h"

namespace av1c {

// Rounding offsets of the quantizer in 1/256 of a step.
enum : int { QUANT_ROUND_INTRA = 96, QUANT_ROUND_INTER = 43 };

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

  void alloc(int mi_cols, int mi_rows, const int stride[3], const int rows[3]) {
    w8 = mi_cols >> 1;
    h8 = mi_rows >> 1;
    blk.assign((size_t)w8 * h8, 3);
    mv.assign((size_t)w8 * h8 * 2, 0);
    tx.assign((size_t)w8 * h8, 3);
    sad.assign((size_t)w8 * h8, 0);
    for (int p = 0; p < 3; p++) {
      coef_stride[p] = stride[p];
      coef[p].assign((size_t)stride[p] * rows[p], 0);
      eob[p].assign((size_t)w8 * h8, 0);
    }
  }
};

// Worker threads that live as long as the process, so that the many short
// parallel loops of a frame do not each create threads.
class ThreadPool {
 public:
  static ThreadPool& get() {
    static ThreadPool pool;
    return pool;
  }
  // Calls job() on `helpers` workers and on the caller, and returns when all
  // of them are done. Calls from inside a job run on the caller alone.
  template <class F>
  void run(int helpers, F& job) {
    if (helpers <= 0 || inside()) {
      job();
      return;
    }
    std::lock_guard<std::mutex> one_at_a_time(run_mutex_);
    struct Call {
      static void invoke(void* p) { (*(F*)p)(); }
    };
    {
      std::lock_guard<std::mutex> lock(m_);
      while ((int)workers_.size() < helpers) {
        const int id = (int)workers_.size();
        workers_.emplace_back([this, id] { work(id); });
      }
      fn_ = &Call::invoke;
      arg_ = &job;
      want_ = active_ = helpers;
      gen_++;
    }
    wake_.notify_all();
    inside() = true;
    job();
    inside() = false;
    std::unique_lock<std::mutex> lock(m_);
    done_.wait(lock, [this] { return active_ == 0; });
  }

 private:
  ThreadPool() {}
  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lock(m_);
      stop_ = true;
    }
    wake_.notify_all();
    for (auto& w : workers_) w.join();
  }
  static bool& inside() {
    static thread_local bool v = false;
    return v;
  }
  void work(int id) {
    inside() = true;
    uint64_t seen = 0;
    std::unique_lock<std::mutex> lock(m_);
    for (;;) {
      wake_.wait(lock, [&] { return stop_ || (gen_ != seen && id < want_); });
      if (stop_) return;
      seen = gen_;
      void (*fn)(void*) = fn_;
      void* arg = arg_;
      lock.unlock();
      fn(arg);
      lock.lock();
      if (--active_ == 0) done_.notify_all();
    }
  }

  std::mutex m_, run_mutex_;
  std::condition_variable wake_, done_;
  std::vector<std::thread> workers_;
  void (*fn_)(void*) = nullptr;
  void* arg_ = nullptr;
  uint64_t gen_ = 0;
  int want_ = 0, active_ = 0;
  bool stop_ = false;
};

// Runs fn(i) for i in [0, n) on up to `threads` threads.
template <class F>
void parallel_for(int n, int threads, F fn) {
  if (threads <= 1 || n <= 1) {
    for (int i = 0; i < n; i++) fn(i);
    return;
  }
  std::atomic<int> next{0};
  auto job = [&] {
    for (int i; (i = next.fetch_add(1)) < n;) fn(i);
  };
  ThreadPool::get().run((threads < n ? threads : n) - 1, job);
}

}  // namespace av1c