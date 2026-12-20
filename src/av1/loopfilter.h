// The deblocking filter of the decoding process (loop filter process, section
// 7.14 of the specification), for frames of square blocks of at least 8x8 luma
// samples whose chroma is one transform block per block, with one filter
// level per plane and edge direction (no segment or reference deltas) and
// sharpness 0. The functions run unchanged on the CPU and in CUDA kernels.
#pragma once
#include <cstddef>

#include "defs.h"

namespace av1c {

// Strength of the filter for one kind of edge.
struct LfLimits {
  uint8_t level, limit, blimit, thresh;
};

// The adaptive filter strength process for sharpness 0.
AV1C_HD LfLimits lf_limits(int level) {
  LfLimits l;
  l.level = (uint8_t)level;
  l.limit = (uint8_t)av1c_max(1, level);
  l.blimit = (uint8_t)(2 * (level + 2) + l.limit);
  l.thresh = (uint8_t)(level >> 4);
  return l;
}

struct LoopFilter {
  uint8_t* plane[3];
  int stride[3];
  int width, height;   // FrameWidth, FrameHeight
  int w8, h8;          // the frame in units of 8x8 luma samples
  // Per unit, the transform blocks the filter sees there (LoopfilterTxSizes:
  // those of the block when it is an inter block without residual): log2 of
  // their width in the low four bits and of their height in the high four,
  // of luma (4 to 64 samples) and of chroma (4 to 32). See lf_sizes().
  const uint8_t* tx;
  const uint8_t* ctx;
  LfLimits lim[4];     // luma vertical edges, luma horizontal edges, U, V
};

// An entry of LoopFilter::tx or ctx for transform blocks of 1 << wl by 1 << hl samples.
AV1C_HD uint8_t lf_sizes(int wl, int hl) { return (uint8_t)(wl | (hl << 4)); }

AV1C_HD int lf_clamp8(int v) { return av1c_clamp(v, -128, 127); }

// The sample filtering process at one position of an edge. q points at the
// first sample after the edge and step is the distance between samples
// across it. size is the filter size (4, 8 or 16).
AV1C_HD void lf_filter_sample(uint8_t* q, ptrdiff_t step, bool chroma, int size, LfLimits lim) {
  const int q0 = q[0], q1 = q[step], p0 = q[-step], p1 = q[-2 * step];
  const int len = size == 4 ? 4 : (chroma ? 6 : (size == 8 ? 8 : 16));
  int p2 = 0, q2 = 0, p3 = 0, q3 = 0;
  // Filter mask.
  int mask = av1c_abs(p1 - p0) > lim.limit || av1c_abs(q1 - q0) > lim.limit ||
             av1c_abs(p0 - q0) * 2 + av1c_abs(p1 - q1) / 2 > lim.blimit;
  if (len >= 6) {
    p2 = q[-3 * step];
    q2 = q[2 * step];
    mask |= av1c_abs(p2 - p1) > lim.limit || av1c_abs(q2 - q1) > lim.limit;
  }
  if (len >= 8) {
    p3 = q[-4 * step];
    q3 = q[3 * step];
    mask |= av1c_abs(p3 - p2) > lim.limit || av1c_abs(q3 - q2) > lim.limit;
  }
  if (mask) return;
  int flat = 0;
  if (size >= 8) {
    flat = av1c_abs(p1 - p0) <= 1 && av1c_abs(q1 - q0) <= 1 && av1c_abs(p2 - p0) <= 1 &&
           av1c_abs(q2 - q0) <= 1;
    if (len >= 8) flat = flat && av1c_abs(p3 - p0) <= 1 && av1c_abs(q3 - q0) <= 1;
  }
  if (size == 4 || !flat) {
    // Narrow filter.
    const int hev = av1c_abs(p1 - p0) > lim.thresh || av1c_abs(q1 - q0) > lim.thresh;
    const int ps1 = p1 - 128, ps0 = p0 - 128, qs0 = q0 - 128, qs1 = q1 - 128;
    int f = hev ? lf_clamp8(ps1 - qs1) : 0;
    f = lf_clamp8(f + 3 * (qs0 - ps0));
    const int f1 = lf_clamp8(f + 4) >> 3, f2 = lf_clamp8(f + 3) >> 3;
    q[0] = (uint8_t)(lf_clamp8(qs0 - f1) + 128);
    q[-step] = (uint8_t)(lf_clamp8(ps0 + f2) + 128);
    if (!hev) {
      f = (f1 + 1) >> 1;
      q[step] = (uint8_t)(lf_clamp8(qs1 - f) + 128);
      q[-2 * step] = (uint8_t)(lf_clamp8(ps1 + f) + 128);
    }
    return;
  }
  int log2 = 3;
  if (size >= 16) {
    const int flat2 = av1c_abs(q[-7 * step] - p0) <= 1 && av1c_abs(q[6 * step] - q0) <= 1 &&
                      av1c_abs(q[-6 * step] - p0) <= 1 && av1c_abs(q[5 * step] - q0) <= 1 &&
                      av1c_abs(q[-5 * step] - p0) <= 1 && av1c_abs(q[4 * step] - q0) <= 1;
    if (flat2) log2 = 4;
  }
  // Wide filter: n samples on each side change.
  const int n = log2 == 4 ? 6 : (chroma ? 2 : 3);
  const int n2 = (log2 == 3 && !chroma) ? 0 : 1;
  int s[14], out[12];
  for (int k = -(n + 1); k <= n; k++) s[k + n + 1] = q[k * step];
  for (int i = -n; i < n; i++) {
    int t = 0;
    for (int j = -n; j <= n; j++) {
      const int p = av1c_clamp(i + j, -(n + 1), n);
      t += s[p + n + 1] * (av1c_abs(j) <= n2 ? 2 : 1);
    }
    out[i + n] = (t + (1 << (log2 - 1))) >> log2;
  }
  for (int i = -n; i < n; i++) q[i * step] = (uint8_t)out[i + n];
}

// The edge loop filter process for the edges on the left side (pass 0) or on
// the top side (pass 1) of the unit (ux, uy), in the three planes. Within a
// pass the units can be filtered in any order or in parallel: what one reads
// no other writes.
AV1C_HD void lf_unit(const LoopFilter& f, int pass, int ux, int uy) {
  const int px = ux - (pass == 0), py = uy - (pass == 1);
  if (px < 0 || py < 0 || ux * 8 >= f.width || uy * 8 >= f.height) return;
  const size_t u = (size_t)uy * f.w8 + ux, pu = (size_t)py * f.w8 + px;
  const int pos = pass ? uy : ux;
  // Luma: two edges of four samples; with transform blocks 4 samples wide
  // (high, in pass 1) two more, between them in the middle of the unit.
  const int sh = pass ? 4 : 0;
  const int t = (f.tx[u] >> sh) & 15, pt = (f.tx[pu] >> sh) & 15;
  if (f.lim[pass].level && (t < 3 || !(pos & ((1 << (t - 3)) - 1)))) {
    const int size = av1c_min(16, 1 << av1c_min(t, pt));
    const ptrdiff_t stride = f.stride[0];
    const ptrdiff_t across = pass ? stride : 1, along = pass ? 1 : stride;
    uint8_t* at = f.plane[0] + (size_t)uy * 8 * stride + ux * 8;
    for (int seg = 0; seg < 2; seg++) {
      if ((pass ? ux * 8 + seg * 4 >= f.width : uy * 8 + seg * 4 >= f.height)) break;
      for (int i = seg * 4; i < seg * 4 + 4; i++)
        lf_filter_sample(at + i * along, across, false, size, f.lim[pass]);
    }
    if (t < 3 && (pass ? uy * 8 + 4 < f.height : ux * 8 + 4 < f.width))
      for (int seg = 0; seg < 2; seg++) {
        if ((pass ? ux * 8 + seg * 4 >= f.width : uy * 8 + seg * 4 >= f.height)) break;
        for (int i = seg * 4; i < seg * 4 + 4; i++)
          lf_filter_sample(at + 4 * across + i * along, across, false, 4, f.lim[pass]);
      }
  }
  // Chroma: one edge of four samples in each plane.
  const int ct = (f.ctx[u] >> sh) & 15, pct = (f.ctx[pu] >> sh) & 15;
  if (!(pos & ((1 << (ct - 2)) - 1))) {
    const int size = av1c_min(8, 1 << av1c_min(ct, pct));
    for (int pl = 1; pl < 3; pl++) {
      if (!f.lim[pl + 1].level) continue;
      const ptrdiff_t stride = f.stride[pl];
      const ptrdiff_t across = pass ? stride : 1, along = pass ? 1 : stride;
      uint8_t* at = f.plane[pl] + (size_t)uy * 4 * stride + ux * 4;
      for (int i = 0; i < 4; i++) lf_filter_sample(at + i * along, across, true, size, f.lim[pl + 1]);
    }
  }
}

}  // namespace av1c
