// The analysis of the lookahead behind the quantizers of superblocks
// (sb_q_analysis), and the temporal filter of key frames and anchors (tf).
// All of it runs on the CPU and in a fixed order where it adds up floats, so
// the result depends neither on the pixel stage (CPU or GPU) nor on the
// number of threads.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "../common/frame.h"

namespace av1c {

class ThreadPool;

// The luma of a frame at 1/2, 1/4 and 1/8 size, with margins that repeat the
// edge, and what each block of 16x16 samples (8x8 at 1/2 size) costs by
// itself: the SATD of the best of a few intra predictions at 1/2 size.
struct LowRes {
  enum { kLevels = 3, kPad = 64 };
  int w[kLevels] = {}, h[kLevels] = {}, stride[kLevels] = {};
  std::vector<uint8_t> buf[kLevels];
  int gw = 0, gh = 0;           // blocks: 4 per superblock in each direction
  std::vector<uint32_t> intra;  // per block
  const uint8_t* at(int l, int x, int y) const {
    return buf[l].data() + (size_t)(y + kPad) * stride[l] + x + kPad;
  }
};

// Where the blocks of a frame are best predicted from in a reference: vector
// in samples of the full picture, and the SATD of that prediction at 1/2 size.
struct LaMotion {
  std::vector<int16_t> mv;  // x, y per block
  std::vector<uint32_t> cost;
};

class Lookahead {
 public:
  Lookahead(int width, int height, int mi_cols, int mi_rows, ThreadPool* pool, int threads);

  std::shared_ptr<LowRes> lowres(const Plane& luma) const;

  // A frame of the window around a key frame or anchor that is planned.
  struct Pic {
    const LowRes* low = nullptr;
    uint64_t index = 0;
    double scene = 0;
  };
  struct Shape {
    int bframes = 0;
    bool pyramid = false;
    float b_scene_max = 0;
    bool gold = false;       // the root is the long-term reference: anchors refer to it as well,
    uint64_t gold_last = 0;  // up to the one of this index, which replaces it
  };
  // How much the frames after `root` predict from each of its superblocks,
  // as Encoder::sb_boost: log2 of (own + dependent) / own, less the mean over
  // the frame. `prev` is the anchor before it (may have no low), `group` the
  // B frames coded after it and shown before it, `after` the frames that
  // follow it up to a key frame. The frames are taken to refer to each other
  // as plan() will make them. With mid, the same for the middle B frame of a
  // pyramid in `group`.
  std::vector<float> boost(const Pic& prev, const std::vector<Pic>& group, const Pic& root,
                           const std::vector<Pic>& after, const Shape& shape, std::vector<float>* mid);

  // Temporal filter: out becomes src (frame cur) averaged with the frames
  // around it, each sample weighted by how well the motion-compensated
  // neighbour matches it there (as libaom's temporal filter). q is the
  // quantizer src will be coded with: the higher, the stronger the filter.
  struct Near {
    const av1c::Frame* frame;
    Pic pic;
  };
  void filter(const av1c::Frame& src, const Pic& cur, const std::vector<Near>& near, int q, float strength,
              av1c::Frame& out);

  // Results for frames before `index` are not needed any more.
  void forget_before(uint64_t index);
  void clear() {
    motion_.clear();
    comp_.clear();
  }

 private:
  int width_, height_, gw_, gh_, sbw_, sbh_;
  ThreadPool* pool_;
  int threads_;
  // Motion of frame first against frame second, and the cost of the mean of
  // two predictions (key: frame, ref0, ref1).
  std::map<std::pair<uint64_t, uint64_t>, LaMotion> motion_;
  std::map<std::pair<uint64_t, std::pair<uint64_t, uint64_t>>, std::vector<uint32_t>> comp_;
  const LaMotion& motion(const Pic& cur, const Pic& ref);
  const std::vector<uint32_t>& compound(const Pic& cur, const Pic& r0, const Pic& r1);
};

}  // namespace av1c
