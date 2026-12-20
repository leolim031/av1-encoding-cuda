#include "lookahead.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "../av1/defs.h"
#include "../av1/quant.h"
#include "common.h"

namespace av1c {

namespace {

// Rounds towards minus infinity.
inline int floor_div(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

// SAD of a w x h block; stops once it reaches `limit`.
inline uint32_t la_sad(const uint8_t* a, int as, const uint8_t* b, int bs, int w, int h, uint32_t limit) {
  uint32_t s = 0;
  for (int i = 0; i < h && s < limit; i++, a += as, b += bs)
    for (int j = 0; j < w; j++) s += (uint32_t)std::abs(a[j] - b[j]);
  return s;
}

inline void hadamard8(int* v, int s) {
  const int a0 = v[0] + v[s], a1 = v[0] - v[s], a2 = v[2 * s] + v[3 * s], a3 = v[2 * s] - v[3 * s];
  const int a4 = v[4 * s] + v[5 * s], a5 = v[4 * s] - v[5 * s], a6 = v[6 * s] + v[7 * s], a7 = v[6 * s] - v[7 * s];
  const int b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
  const int b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
  v[0] = b0 + b4;
  v[s] = b1 + b5;
  v[2 * s] = b2 + b6;
  v[3 * s] = b3 + b7;
  v[4 * s] = b0 - b4;
  v[5 * s] = b1 - b5;
  v[6 * s] = b2 - b6;
  v[7 * s] = b3 - b7;
}

// SATD of the 8x8 difference of src (stride ss) and pred (8 wide).
inline uint32_t satd8(const uint8_t* src, int ss, const uint8_t* pred) {
  int d[64];
  for (int i = 0; i < 8; i++)
    for (int j = 0; j < 8; j++) d[i * 8 + j] = src[i * ss + j] - pred[i * 8 + j];
  for (int i = 0; i < 8; i++) hadamard8(d + i * 8, 1);
  for (int j = 0; j < 8; j++) hadamard8(d + j, 8);
  uint32_t s = 0;
  for (int i = 0; i < 64; i++) s += (uint32_t)std::abs(d[i]);
  return (s + 2) >> 2;
}

// The 8x8 block at (x, y) of the 1/2-size luma of r, moved by v in half
// samples (samples of the full picture), interpolated bilinearly.
inline void pred8(const LowRes& r, int x, int y, int vx, int vy, uint8_t* out) {
  const int ix = x + floor_div(vx, 2), iy = y + floor_div(vy, 2), fx = vx & 1, fy = vy & 1;
  const int st = r.stride[0];
  const uint8_t* p = r.at(0, ix, iy);
  for (int i = 0; i < 8; i++, p += st)
    for (int j = 0; j < 8; j++) {
      const int a = p[j], b = p[j + 1], c = p[st + j], d = p[st + j + 1];
      out[i * 8 + j] = (uint8_t)(fx && fy ? (a + b + c + d + 2) >> 2 : fx ? (a + b + 1) >> 1 : fy ? (a + c + 1) >> 1 : a);
    }
}

// Whether a block of `size` at p, in a level of `w` samples, stays in the margins.
inline bool inside(int p, int size, int w) { return p >= 2 - LowRes::kPad && p + size + 2 <= w + LowRes::kPad; }

}  // namespace

Lookahead::Lookahead(int width, int height, int mi_cols, int mi_rows, ThreadPool* pool, int threads)
    : width_(width), height_(height), pool_(pool), threads_(threads) {
  sbw_ = (mi_cols + 15) >> 4;
  sbh_ = (mi_rows + 15) >> 4;
  gw_ = sbw_ * 4;
  gh_ = sbh_ * 4;
}

std::shared_ptr<LowRes> Lookahead::lowres(const Plane& luma) const {
  auto out = std::make_shared<LowRes>();
  LowRes& r = *out;
  r.w[0] = (luma.width + 1) >> 1;
  r.h[0] = (luma.height + 1) >> 1;
  for (int l = 1; l < LowRes::kLevels; l++) {
    r.w[l] = (r.w[l - 1] + 1) >> 1;
    r.h[l] = (r.h[l - 1] + 1) >> 1;
  }
  for (int l = 0; l < LowRes::kLevels; l++) {
    r.stride[l] = r.w[l] + 2 * LowRes::kPad;
    r.buf[l].assign((size_t)r.stride[l] * (r.h[l] + 2 * LowRes::kPad), 0);
  }
  // Each level the rounded mean of 2x2 of the one above; then the margins.
  for (int l = 0; l < LowRes::kLevels; l++) {
    const int sw = l ? r.w[l - 1] : luma.width, sh = l ? r.h[l - 1] : luma.height;
    parallel_for(pool_, r.h[l], threads_, [&](int y) {
      const int y0 = av1c_min(2 * y, sh - 1), y1 = av1c_min(2 * y + 1, sh - 1);
      const uint8_t* a = l ? r.at(l - 1, 0, y0) : luma.row(y0);
      const uint8_t* b = l ? r.at(l - 1, 0, y1) : luma.row(y1);
      uint8_t* d = const_cast<uint8_t*>(r.at(l, 0, y));
      for (int x = 0; x < r.w[l]; x++) {
        const int x0 = av1c_min(2 * x, sw - 1), x1 = av1c_min(2 * x + 1, sw - 1);
        d[x] = (uint8_t)((a[x0] + a[x1] + b[x0] + b[x1] + 2) >> 2);
      }
      for (int x = -LowRes::kPad; x < 0; x++) d[x] = d[0];
      for (int x = r.w[l]; x < r.w[l] + LowRes::kPad; x++) d[x] = d[r.w[l] - 1];
    });
    const size_t row = (size_t)r.stride[l];
    uint8_t* top = const_cast<uint8_t*>(r.at(l, -LowRes::kPad, 0));
    uint8_t* bottom = const_cast<uint8_t*>(r.at(l, -LowRes::kPad, r.h[l] - 1));
    for (int y = 1; y <= LowRes::kPad; y++) {
      memcpy(top - y * row, top, row);
      memcpy(bottom + y * row, bottom, row);
    }
  }
  // Intra costs: DC, vertical, horizontal and their mean, from the samples
  // above and to the left at 1/2 size.
  r.gw = gw_;
  r.gh = gh_;
  r.intra.assign((size_t)gw_ * gh_, 0);
  const int st = r.stride[0];
  parallel_for(pool_, gh_, threads_, [&](int by) {
    for (int bx = 0; bx < gw_; bx++) {
      const int x = bx * 8, y = by * 8;
      const uint8_t* s = r.at(0, x, y);
      const bool up = y > 0, left = x > 0;
      int sum = 0, n = 0;
      if (up)
        for (int j = 0; j < 8; j++, n++) sum += s[j - st];
      if (left)
        for (int i = 0; i < 8; i++, n++) sum += s[i * st - 1];
      const int dc = n ? (sum + n / 2) / n : 128;
      uint8_t p[64];
      memset(p, dc, sizeof(p));
      uint32_t best = satd8(s, st, p);
      if (up) {
        for (int i = 0; i < 8; i++)
          for (int j = 0; j < 8; j++) p[i * 8 + j] = s[j - st];
        best = std::min(best, satd8(s, st, p));
      }
      if (left) {
        for (int i = 0; i < 8; i++)
          for (int j = 0; j < 8; j++) p[i * 8 + j] = s[i * st - 1];
        best = std::min(best, satd8(s, st, p));
      }
      if (up && left) {
        for (int i = 0; i < 8; i++)
          for (int j = 0; j < 8; j++) p[i * 8 + j] = (uint8_t)((s[j - st] + s[i * st - 1] + 1) >> 1);
        best = std::min(best, satd8(s, st, p));
      }
      r.intra[(size_t)by * gw_ + bx] = best;
    }
  });
  return out;
}

// Hierarchical search: a window of 4x4 samples around the block at 1/8 size
// over a range that grows with the distance of the frames, then +-2 at 1/4
// and 1/2 size, then half samples at 1/2 size by SATD.
const LaMotion& Lookahead::motion(const Pic& cur, const Pic& ref) {
  const auto key = std::make_pair(cur.index, ref.index);
  auto it = motion_.find(key);
  if (it != motion_.end()) return it->second;
  LaMotion& m = motion_[key];
  const LowRes& c = *cur.low;
  const LowRes& r = *ref.low;
  const int dist = (int)(cur.index > ref.index ? cur.index - ref.index : ref.index - cur.index);
  const int range = av1c_min(3 + 3 * dist, 16);
  m.mv.assign((size_t)gw_ * gh_ * 2, 0);
  m.cost.assign((size_t)gw_ * gh_, 0);
  parallel_for(pool_, gh_, threads_, [&](int by) {
    for (int bx = 0; bx < gw_; bx++) {
      // 1/8 size.
      int vx = 0, vy = 0;
      {
        const int x = bx * 2 - 1, y = by * 2 - 1, s = c.stride[2];
        const uint8_t* a = c.at(2, x, y);
        uint32_t best = la_sad(a, s, r.at(2, x, y), s, 4, 4, ~0u);
        for (int dy = -range; dy <= range; dy++)
          for (int dx = -range; dx <= range; dx++) {
            if (!inside(x + dx, 4, r.w[2]) || !inside(y + dy, 4, r.h[2])) continue;
            const uint32_t v = la_sad(a, s, r.at(2, x + dx, y + dy), s, 4, 4, best);
            if (v < best) {
              best = v;
              vx = dx;
              vy = dy;
            }
          }
      }
      // 1/4 and 1/2 size: the better of that and zero, then +-2 around it.
      for (int l = 1; l >= 0; l--) {
        const int n = l ? 4 : 8, x = bx * n, y = by * n, s = c.stride[l];
        const uint8_t* a = c.at(l, x, y);
        int cx = 2 * vx, cy = 2 * vy;
        if (!inside(x + cx, n, r.w[l]) || !inside(y + cy, n, r.h[l])) cx = cy = 0;
        uint32_t best = la_sad(a, s, r.at(l, x + cx, y + cy), s, n, n, ~0u);
        if (cx || cy) {
          const uint32_t z = la_sad(a, s, r.at(l, x, y), s, n, n, best);
          if (z < best) {
            best = z;
            cx = cy = 0;
          }
        }
        vx = cx;
        vy = cy;
        for (int dy = -2; dy <= 2; dy++)
          for (int dx = -2; dx <= 2; dx++) {
            if ((!dx && !dy) || !inside(x + cx + dx, n, r.w[l]) || !inside(y + cy + dy, n, r.h[l])) continue;
            const uint32_t v = la_sad(a, s, r.at(l, x + cx + dx, y + cy + dy), s, n, n, best);
            if (v < best) {
              best = v;
              vx = cx + dx;
              vy = cy + dy;
            }
          }
      }
      // Half samples.
      const int x = bx * 8, y = by * 8;
      const uint8_t* a = c.at(0, x, y);
      uint8_t p[64];
      const int hx = 2 * vx, hy = 2 * vy;
      pred8(r, x, y, hx, hy, p);
      uint32_t best = satd8(a, c.stride[0], p);
      int bhx = hx, bhy = hy;
      for (int k = 0; k < 9; k++) {
        const int dx = k % 3 - 1, dy = k / 3 - 1;
        if (!dx && !dy) continue;
        pred8(r, x, y, hx + dx, hy + dy, p);
        const uint32_t v = satd8(a, c.stride[0], p);
        if (v < best) {
          best = v;
          bhx = hx + dx;
          bhy = hy + dy;
        }
      }
      const size_t b = (size_t)by * gw_ + bx;
      m.mv[b * 2] = (int16_t)bhx;
      m.mv[b * 2 + 1] = (int16_t)bhy;
      m.cost[b] = best;
    }
  });
  return m;
}

// SATD of the mean of the predictions from two references.
const std::vector<uint32_t>& Lookahead::compound(const Pic& cur, const Pic& r0, const Pic& r1) {
  const auto key = std::make_pair(cur.index, std::make_pair(r0.index, r1.index));
  auto it = comp_.find(key);
  if (it != comp_.end()) return it->second;
  const LaMotion& m0 = motion(cur, r0);
  const LaMotion& m1 = motion(cur, r1);
  std::vector<uint32_t>& out = comp_[key];
  out.assign((size_t)gw_ * gh_, 0);
  const LowRes& c = *cur.low;
  parallel_for(pool_, gh_, threads_, [&](int by) {
    for (int bx = 0; bx < gw_; bx++) {
      const size_t b = (size_t)by * gw_ + bx;
      uint8_t p0[64], p1[64];
      pred8(*r0.low, bx * 8, by * 8, m0.mv[b * 2], m0.mv[b * 2 + 1], p0);
      pred8(*r1.low, bx * 8, by * 8, m1.mv[b * 2], m1.mv[b * 2 + 1], p1);
      for (int i = 0; i < 64; i++) p0[i] = (uint8_t)((p0[i] + p1[i] + 1) >> 1);
      out[b] = satd8(c.at(0, bx * 8, by * 8), c.stride[0], p0);
    }
  });
  return out;
}

namespace {

// Noise of a plane as libaom estimates it: the mean absolute Laplacian over
// the samples where the gradient is small, scaled to a standard deviation.
double plane_noise(const Plane& p) {
  int64_t sum = 0, count = 0;
  for (int y = 1; y < p.height - 1; y++) {
    const uint8_t* a = p.row(y - 1);
    const uint8_t* b = p.row(y);
    const uint8_t* c = p.row(y + 1);
    for (int x = 1; x < p.width - 1; x++) {
      const int gx = (a[x - 1] - a[x + 1]) + (c[x - 1] - c[x + 1]) + 2 * (b[x - 1] - b[x + 1]);
      const int gy = (a[x - 1] - c[x - 1]) + (a[x + 1] - c[x + 1]) + 2 * (a[x] - c[x]);
      if (std::abs(gx) + std::abs(gy) >= 50) continue;
      const int v = 4 * b[x] - 2 * (b[x - 1] + b[x + 1] + a[x] + c[x]) + (a[x - 1] + a[x + 1] + c[x - 1] + c[x + 1]);
      sum += std::abs(v);
      count++;
    }
  }
  return count < 16 ? 0.0 : (double)sum / (6.0 * (double)count) * 1.2533141373155;
}

// A sample of a plane, the edge repeated outside it.
inline int sample(const Plane& p, int x, int y) {
  return p.row(av1c_clamp(y, 0, p.height - 1))[av1c_clamp(x, 0, p.width - 1)];
}

// The sample at (x + fx / den, y + fy / den), interpolated bilinearly.
inline int bilinear(const Plane& p, int x, int y, int fx, int fy, int den) {
  if (!fx && !fy) return sample(p, x, y);
  const int a = sample(p, x, y), b = sample(p, x + 1, y), c = sample(p, x, y + 1), d = sample(p, x + 1, y + 1);
  const int s = (den - fx) * (den - fy) * a + fx * (den - fy) * b + (den - fx) * fy * c + fx * fy * d;
  return (s + den * den / 2) / (den * den);
}

// Sum of |a - b| or (a - b)^2 over the luma block at (x0, y0) of w x h, b
// moved by h in half samples.
inline uint32_t block_diff(const Plane& a, const Plane& b, int x0, int y0, int w, int h, int hx, int hy, bool square,
                           uint32_t limit) {
  const int ix = floor_div(hx, 2), iy = floor_div(hy, 2), fx = hx & 1, fy = hy & 1;
  uint32_t s = 0;
  for (int i = 0; i < h && s < limit; i++)
    for (int j = 0; j < w; j++) {
      const int d = a.row(y0 + i)[x0 + j] - bilinear(b, x0 + j + ix, y0 + i + iy, fx, fy, 2);
      s += (uint32_t)(square ? d * d : std::abs(d));
    }
  return s;
}

}  // namespace

void Lookahead::filter(const av1c::Frame& src, const Pic& cur, const std::vector<Near>& near, int q, float strength,
                       av1c::Frame& out) {
  if (out.p[0].data.empty()) out.alloc(width_, height_);
  // How fast the weight of a sample falls with its error, per plane: libaom's
  // decay with its default strength, which strength multiplies.
  const double qf = ac_q(q) / 4.0;
  const double q_decay = qf >= 128 ? 0.5 * (qf / 64) * (qf / 64) : std::min(std::max((qf / 20) * (qf / 20), 1e-5), 1.0);
  const double s_decay = std::max((double)strength * strength, 1e-5);
  double decay[3];
  for (int pl = 0; pl < 3; pl++)
    decay[pl] = 1.0 / ((0.5 + std::log(2 * plane_noise(src.p[pl]) + 5.0)) * q_decay * s_decay);
  // The frame itself has the weight of a perfect match.
  const int kScale = 1000;
  std::vector<uint32_t> acc[3], cnt[3];
  for (int pl = 0; pl < 3; pl++) {
    const Plane& p = src.p[pl];
    acc[pl].resize((size_t)p.width * p.height);
    cnt[pl].assign((size_t)p.width * p.height, kScale);
    for (int y = 0; y < p.height; y++)
      for (int x = 0; x < p.width; x++) acc[pl][(size_t)y * p.width + x] = p.row(y)[x] * kScale;
  }
  const int W = width_, H = height_, cw = src.p[1].width, ch = src.p[1].height;
  const int bw = (W + 15) / 16, bh = (H + 15) / 16;
  const double far = std::max(0.1 * std::min(W, H), 1.0);  // vectors longer than this weigh less
  std::vector<int16_t> hmv((size_t)bw * bh * 2);
  std::vector<uint32_t> mse((size_t)bw * bh);
  std::vector<uint8_t> pred[3];
  std::vector<uint16_t> d2[3];
  for (int pl = 0; pl < 3; pl++) {
    pred[pl].resize((size_t)src.p[pl].width * src.p[pl].height);
    d2[pl].resize(pred[pl].size());
  }
  for (const Near& n : near) {
    const LaMotion& m = motion(cur, n.pic);
    const Plane& ry = n.frame->p[0];
    // The vector of every block of 16x16: +-2 samples around the one found
    // at 1/2 size, then half samples.
    parallel_for(pool_, bh, threads_, [&](int by) {
      for (int bx = 0; bx < bw; bx++) {
        const int x0 = bx * 16, y0 = by * 16, w = av1c_min(16, W - x0), h = av1c_min(16, H - y0);
        const size_t g = (size_t)by * gw_ + bx;
        const int cx = m.mv[g * 2], cy = m.mv[g * 2 + 1];
        int vx = cx, vy = cy;
        uint32_t best = block_diff(src.p[0], ry, x0, y0, w, h, 2 * cx, 2 * cy, false, ~0u);
        for (int dy = -2; dy <= 2; dy++)
          for (int dx = -2; dx <= 2; dx++) {
            if (!dx && !dy) continue;
            const uint32_t v = block_diff(src.p[0], ry, x0, y0, w, h, 2 * (cx + dx), 2 * (cy + dy), false, best);
            if (v < best) {
              best = v;
              vx = cx + dx;
              vy = cy + dy;
            }
          }
        int hx = 2 * vx, hy = 2 * vy;
        const int ix = hx, iy = hy;
        for (int k = 0; k < 9; k++) {
          const int dx = k % 3 - 1, dy = k / 3 - 1;
          if (!dx && !dy) continue;
          const uint32_t v = block_diff(src.p[0], ry, x0, y0, w, h, ix + dx, iy + dy, false, best);
          if (v < best) {
            best = v;
            hx = ix + dx;
            hy = iy + dy;
          }
        }
        const size_t b = (size_t)by * bw + bx;
        hmv[b * 2] = (int16_t)hx;
        hmv[b * 2 + 1] = (int16_t)hy;
        mse[b] = (block_diff(src.p[0], ry, x0, y0, w, h, hx, hy, true, ~0u) + (uint32_t)(w * h) / 2) / (uint32_t)(w * h);
      }
    });
    // The prediction and its squared error: luma in half samples, chroma in
    // quarter samples.
    parallel_for(pool_, H, threads_, [&](int y) {
      for (int x = 0; x < W; x++) {
        const size_t b = (size_t)(y >> 4) * bw + (x >> 4);
        const int hx = hmv[b * 2], hy = hmv[b * 2 + 1];
        const int v = bilinear(ry, x + floor_div(hx, 2), y + floor_div(hy, 2), hx & 1, hy & 1, 2);
        const size_t i = (size_t)y * W + x;
        pred[0][i] = (uint8_t)v;
        const int d = src.p[0].row(y)[x] - v;
        d2[0][i] = (uint16_t)(d * d);
      }
      if (y >= ch) return;
      for (int pl = 1; pl < 3; pl++)
        for (int x = 0; x < cw; x++) {
          const size_t b = (size_t)(y >> 3) * bw + (x >> 3);
          const int hx = hmv[b * 2], hy = hmv[b * 2 + 1];
          const int v = bilinear(n.frame->p[pl], x + floor_div(hx, 4), y + floor_div(hy, 4), hx & 3, hy & 3, 4);
          const size_t i = (size_t)y * cw + x;
          pred[pl][i] = (uint8_t)v;
          const int d = src.p[pl].row(y)[x] - v;
          d2[pl][i] = (uint16_t)(d * d);
        }
    });
    // Weights: the error in a window of 5x5 around the sample, with the
    // other planes at the same place, and the error of the block.
    auto weight = [&](double window, size_t b, int pl) {
      const int hx = hmv[b * 2], hy = hmv[b * 2 + 1];
      const double dist = std::sqrt((double)(hx * hx + hy * hy)) / 2;
      const double e = (5 * window + mse[b]) / 120 * std::max(dist / far, 1.0) * decay[pl];
      return (uint32_t)(std::exp(-std::min(e, 7.0)) * kScale);
    };
    parallel_for(pool_, H, threads_, [&](int y) {
      for (int x = 0; x < W; x++) {
        uint32_t s = 0;
        for (int i = -2; i <= 2; i++) {
          const uint16_t* r = d2[0].data() + (size_t)av1c_clamp(y + i, 0, H - 1) * W;
          for (int j = -2; j <= 2; j++) s += r[av1c_clamp(x + j, 0, W - 1)];
        }
        const size_t c = (size_t)(y >> 1) * cw + (x >> 1);
        s += d2[1][c] + d2[2][c];
        const size_t i = (size_t)y * W + x;
        const uint32_t w = weight(s / 27.0, (size_t)(y >> 4) * bw + (x >> 4), 0);
        acc[0][i] += w * pred[0][i];
        cnt[0][i] += w;
      }
      if (y >= ch) return;
      for (int pl = 1; pl < 3; pl++)
        for (int x = 0; x < cw; x++) {
          uint32_t s = 0;
          for (int i = -2; i <= 2; i++) {
            const uint16_t* r = d2[pl].data() + (size_t)av1c_clamp(y + i, 0, ch - 1) * cw;
            for (int j = -2; j <= 2; j++) s += r[av1c_clamp(x + j, 0, cw - 1)];
          }
          for (int k = 0; k < 4; k++)
            s += d2[0][(size_t)av1c_min(2 * y + (k >> 1), H - 1) * W + av1c_min(2 * x + (k & 1), W - 1)];
          const size_t i = (size_t)y * cw + x;
          const uint32_t w = weight(s / 29.0, (size_t)(y >> 3) * bw + (x >> 3), pl);
          acc[pl][i] += w * pred[pl][i];
          cnt[pl][i] += w;
        }
    });
  }
  for (int pl = 0; pl < 3; pl++) {
    const Plane& p = src.p[pl];
    parallel_for(pool_, p.height, threads_, [&](int y) {
      uint8_t* d = out.p[pl].row(y);
      for (int x = 0; x < p.width; x++) {
        const size_t i = (size_t)y * p.width + x;
        d[x] = (uint8_t)((acc[pl][i] + cnt[pl][i] / 2) / cnt[pl][i]);
      }
    });
  }
  out.extend_edges();
}

void Lookahead::forget_before(uint64_t index) {
  for (auto it = motion_.begin(); it != motion_.end();) it = it->first.first < index ? motion_.erase(it) : std::next(it);
  for (auto it = comp_.begin(); it != comp_.end();) it = it->first.first < index ? comp_.erase(it) : std::next(it);
}

std::vector<float> Lookahead::boost(const Pic& prev, const std::vector<Pic>& group, const Pic& root,
                                    const std::vector<Pic>& after, const Shape& shape, std::vector<float>* mid) {
  // The frames in coding order, each with the frames it refers to: the
  // root, the B frames before it, then the groups after it as plan() forms them.
  struct Node {
    const Pic* pic;
    int ref[2];
  };
  std::vector<Node> nodes;
  const int kPrev = -2;  // refers to prev, which takes nothing in
  const int p = prev.low ? kPrev : -1;
  nodes.push_back({&root, {p, -1}});
  int mid_node = -1;
  if (shape.pyramid && group.size() == 3) {
    mid_node = (int)nodes.size();
    nodes.push_back({&group[1], {p, 0}});
    nodes.push_back({&group[0], {p, mid_node}});
    nodes.push_back({&group[2], {mid_node, 0}});
  } else {
    for (const Pic& g : group) nodes.push_back({&g, {p, 0}});
  }
  int anchor = 0;
  for (size_t i = 0; i < after.size();) {
    const int m = (int)(after.size() - i);
    int k = av1c_min(m - 1, shape.bframes);
    for (int j = 0; j <= k; j++)
      if (after[i + j].scene > shape.b_scene_max) k = 0;
    const int a = (int)nodes.size();
    const bool gold = shape.gold && anchor != 0 && after[i + k].index <= shape.gold_last;
    nodes.push_back({&after[i + k], {anchor, gold ? 0 : -1}});
    if (shape.pyramid && k == 3) {
      const int md = (int)nodes.size();
      nodes.push_back({&after[i + 1], {anchor, a}});
      nodes.push_back({&after[i], {anchor, md}});
      nodes.push_back({&after[i + 2], {md, a}});
    } else {
      for (int j = 0; j < k; j++) nodes.push_back({&after[i + j], {anchor, a}});
    }
    anchor = a;
    i += k + 1;
  }

  // What a block is taken to cost at least: a flat block gains nothing from a prediction.
  const float floor_cost = 16.0f;
  const size_t n = (size_t)gw_ * gh_;
  std::vector<std::vector<float>> acc(nodes.size(), std::vector<float>(n, 0.0f));
  std::vector<uint8_t> valid(n);
  for (int by = 0; by < gh_; by++)
    for (int bx = 0; bx < gw_; bx++) valid[(size_t)by * gw_ + bx] = bx * 16 < width_ && by * 16 < height_;
  for (size_t t = nodes.size(); t-- > 1;) {
    const Node& nd = nodes[t];
    const Pic& cur = *nd.pic;
    const LaMotion* m[2] = {nullptr, nullptr};
    const Pic* rp[2] = {nullptr, nullptr};
    for (int i = 0; i < 2; i++)
      if (nd.ref[i] != -1) {
        rp[i] = nd.ref[i] == kPrev ? &prev : nodes[nd.ref[i]].pic;
        m[i] = &motion(cur, *rp[i]);
      }
    const std::vector<uint32_t>* comp = m[0] && m[1] ? &compound(cur, *rp[0], *rp[1]) : nullptr;
    const std::vector<float>& in = acc[t];
    for (int by = 0; by < gh_; by++)
      for (int bx = 0; bx < gw_; bx++) {
        const size_t b = (size_t)by * gw_ + bx;
        if (!valid[b]) continue;
        const float intra = cur.low->intra[b] + floor_cost;
        float best = intra;
        int which = -1;
        for (int i = 0; i < 2; i++)
          if (m[i] && m[i]->cost[b] + floor_cost < best) {
            best = m[i]->cost[b] + floor_cost;
            which = i;
          }
        if (comp && (*comp)[b] + floor_cost < best) {
          best = (*comp)[b] + floor_cost;
          which = 2;
        }
        if (which < 0) continue;
        const float amount = (intra + in[b]) * (1 - best / intra);
        for (int i = 0; i < 2; i++) {
          if (which != 2 && which != i) continue;
          if (nd.ref[i] < 0) continue;  // prev
          std::vector<float>& to = acc[nd.ref[i]];
          const float share = which == 2 ? amount * 0.5f : amount;
          // The prediction lies over up to four blocks.
          const int px = bx * 16 + m[i]->mv[b * 2], py = by * 16 + m[i]->mv[b * 2 + 1];
          const int x0 = floor_div(px, 16), y0 = floor_div(py, 16), fx = px - x0 * 16, fy = py - y0 * 16;
          for (int k = 0; k < 4; k++) {
            const int x = x0 + (k & 1), y = y0 + (k >> 1);
            const int w = (k & 1 ? fx : 16 - fx) * (k & 2 ? fy : 16 - fy);
            if (w > 0 && x >= 0 && y >= 0 && x < gw_ && y < gh_) to[(size_t)y * gw_ + x] += share * (float)w / 256.0f;
          }
        }
      }
  }

  auto per_sb = [&](const Pic& f, const std::vector<float>& dep, std::vector<float>& out) {
    out.assign((size_t)sbw_ * sbh_, 0.0f);
    double mean = 0;
    for (int sy = 0; sy < sbh_; sy++)
      for (int sx = 0; sx < sbw_; sx++) {
        float own = 0, d = 0;
        for (int i = 0; i < 16; i++) {
          const size_t b = (size_t)(sy * 4 + i / 4) * gw_ + sx * 4 + i % 4;
          if (!valid[b]) continue;
          own += f.low->intra[b] + floor_cost;
          d += dep[b];
        }
        const float v = std::log2((own + d) / own);
        out[(size_t)sy * sbw_ + sx] = v;
        mean += v;
      }
    for (float& v : out) v -= (float)(mean / (double)out.size());
  };
  std::vector<float> out;
  per_sb(root, acc[0], out);
  if (mid) {
    mid->clear();
    if (mid_node >= 0) per_sb(*nodes[mid_node].pic, acc[mid_node], *mid);
  }
  return out;
}

}  // namespace av1c
