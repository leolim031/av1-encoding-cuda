// The pixel stages of an inter frame as functions that run unchanged on the
// CPU and inside CUDA kernels. Each function handles one element (a pyramid
// sample, a search block, a merge node, an 8x8 unit, a transform block) and
// only writes data that belongs to that element, so the elements of one step
// can run in any order or in parallel. All costs are integers: both targets
// produce the same bits.
//
// ik_frame at the end of this file lists the steps of a frame and the grid of
// elements of each; the CPU and CUDA drivers both run it.
#pragma once
#include <cstring>
#ifdef _MSC_VER
#include <intrin.h>
#endif

#include "../av1/defs.h"
#include "../av1/inter_pred.h"
#include "../av1/loopfilter.h"
#include "../av1/quant.h"
#include "../av1/txfm.h"
#include "block_model.h"

namespace av1c {

// One node of the block size decision: the best single block covering a
// (8 << k)-sample square, and the best cost of the square coded in any way.
struct IkNode {
  int16_t mx, my;   // whole samples
  int32_t cost;     // luma SAD of the square coded in the best way
  int32_t merged;   // the square is one block
};

// One level of the luma pyramid; level 0 is the frame itself.
struct IkLevel {
  const uint8_t* cur;
  const uint8_t* ref;
  int stride, w, h;  // samples outside w x h repeat the edge
  int nbx, nby;      // 8x8 blocks
  int16_t* mv;       // per block: x, y in samples of this level
};

enum { IK_CANDS = 9 };  // candidate vectors of one refinement or sharing step

struct InterCtx {
  int width, height;  // visible luma size
  int mi_cols, mi_rows, w8, h8;
  int pw8, ph8;       // size of the padded luma plane in 8x8 units
  int dc_q, ac_q, round_q8;
  int lambda_q4;      // SAD-domain Lagrange multiplier, times 16
  int64_t rd_lambda;  // per half bit, in squared coefficient units
  int min_block_log2, max_block_log2, tx_select, top_range;
  int spread_passes;  // passes of ik_spread_search after the pyramid search
  int wide_range;     // range of the wide search of the level below the top; 0: none
  uint32_t fuzz_seed, frame_index;
  int nlev;
  IkLevel lv[5];
  IkNode* nodes[4];
  int nbx[4], nby[4];

  // Planes: source, reference and reconstruction. vis_w x vis_h is the
  // visible size of each plane; the buffers are padded to whole superblocks.
  const uint8_t* src[3];
  const uint8_t* ref[3];
  uint8_t* rec[3];
  int stride[3], vis_w[3], vis_h[3];

  // Decisions per 8x8 unit.
  uint8_t* blk;     // log2 size of the block covering the unit
  uint8_t* tx;      // log2 size of its luma transform blocks
  uint8_t* lft;     // the same for the deblocking filter: the size of the block
                    // when it has no residual
  LfLimits lf[4];   // strength of the deblocking filter: luma vertical edges,
                    // luma horizontal edges, U, V
  int16_t* mv;      // row, col in 1/8 sample
  int16_t* field[2];  // mv before a sharing pass; the passes alternate
  uint32_t* sad;    // luma SAD of the block, at its first unit
  uint32_t* psad;   // IK_CANDS per unit: SAD of its samples for candidate vectors
  int64_t* txcost;  // 4 per unit: cost of the transform block of side 8, 16,
                    // 32, 64 that starts there
  uint32_t* widecost; // wide search: per block and window row, the best of the
                      // row for the block and for its four quarters
  int16_t* qmv;     // per block of the level below the wide search: the vector
                    // the wide search found for that quarter, in its samples
  int32_t* topcost; // per block of the top pyramid level: cost of every vector
  uint32_t* colsse; // per luma column and unit row: squared prediction error
                    // of that column of the 64x64 transform block

  // Quantized levels in plane layout and end-of-block positions per unit.
  int16_t* coef[3];
  uint16_t* eob[3];

  // Work planes with the layout of the picture planes: coefficients and the
  // intermediate of the two transform passes. Luma has one pair per transform
  // size (8, 16, 32, 64) because a block tries several. Between the passes
  // the first entries of each row of the intermediate hold per-row results
  // (cost terms, end of block) for the step that sums them per block.
  int32_t* fw[4];
  int32_t* ftmp[4];
  int32_t* cw[2];
  int32_t* ctmp[2];

  const uint16_t* iscan[7];  // by log2 of the transform side: position of each
                             // coefficient in the default scan
};

AV1C_HD uint32_t ik_hash(uint32_t h, uint32_t v) {
  h ^= v + 0x9E3779B9u + (h << 6) + (h >> 2);
  h ^= h >> 16;
  h *= 0x7FEB352Du;
  h ^= h >> 15;
  h *= 0x846CA68Bu;
  h ^= h >> 16;
  return h;
}

// Number of bits of v: 0 for 0, 32 when the top bit is set.
AV1C_HD int ik_bit_length(uint32_t v) {
#if defined(__CUDA_ARCH__)
  return 32 - __clz((int)v);
#elif defined(_MSC_VER)
  unsigned long i;
  return _BitScanReverse(&i, v) ? (int)i + 1 : 0;
#else
  return v ? 32 - __builtin_clz(v) : 0;
#endif
}

// Approximate cost in bits of coding one motion vector component difference.
AV1C_HD int ik_mv_bits(int d) { return 1 + 2 * ik_bit_length((uint32_t)av1c_abs(d)); }

// ---- samples a word at a time ----------------------------------------------------

// On the device most of the time of a kernel goes to its loads from and
// stores to global memory, so runs of samples travel as 64-bit words. The
// device reads the aligned words that hold a run: a buffer of samples starts
// on a multiple of 8 bytes and its size is one, so that no such word lies
// partly outside it.

// Loops marked IK_UNROLL have a fixed count and index small arrays; unrolled,
// those stay in registers.
#ifdef __CUDA_ARCH__
#define IK_UNROLL _Pragma("unroll")
#else
#define IK_UNROLL
#endif

// Sixteen consecutive samples, sample q in byte q.
struct IkRun {
  uint64_t lo, hi;
};

// The first n (1 to 16) samples at p; the other bytes are undefined.
AV1C_HD IkRun ik_run(const uint8_t* p, int n) {
  IkRun r;
#ifdef __CUDA_ARCH__
  const int a = (int)((size_t)p & 7) * 8;
  const uint64_t* w = (const uint64_t*)(p - (a >> 3));
  const int words = (a + n * 8 + 63) >> 6;
  const uint64_t w0 = w[0], w1 = words > 1 ? w[1] : 0, w2 = words > 2 ? w[2] : 0;
  r.lo = a ? (w0 >> a) | (w1 << (64 - a)) : w0;
  r.hi = a ? (w1 >> a) | (w2 << (64 - a)) : w1;
#else
  r.lo = r.hi = 0;
  memcpy(&r.lo, p, n < 8 ? n : 8);
  if (n > 8) memcpy(&r.hi, p + 8, n - 8);
#endif
  return r;
}

AV1C_HD int ik_at(const IkRun& r, int q) {
  return (int)(((q < 8 ? r.lo : r.hi) >> ((q & 7) * 8)) & 255);
}

// Writes the first n (4 or 8) bytes of v at p, which on the device is a
// multiple of n.
AV1C_HD void ik_put(uint8_t* p, uint64_t v, int n) {
#ifdef __CUDA_ARCH__
  if (n == 8)
    *(uint64_t*)p = v;
  else
    *(uint32_t*)p = (uint32_t)v;
#else
  memcpy(p, &v, n);
#endif
}

// Sum of the absolute differences of the eight bytes of a and b. Works on
// the even and the odd bytes in turn, each in a 16-bit lane: 256 + x - y
// has bit 8 set when x >= y and then x - y in its low byte, else 256 - (y - x).
AV1C_HD uint32_t ik_sad8(uint64_t a, uint64_t b) {
  const uint64_t m = 0x00FF00FF00FF00FFull, one = 0x0001000100010001ull;
  uint32_t s = 0;
  for (int h = 0; h < 2; h++) {
    const uint64_t x = (a >> (8 * h)) & m, y = (b >> (8 * h)) & m;
    const uint64_t d = (x | (one << 8)) - y;
    const uint64_t lt = ((d >> 8) & one) ^ one;  // 1 where x < y
    const uint64_t ad = ((d & m) ^ (lt * 0xFF)) + lt;
    s += (uint32_t)((ad * one) >> 48);
  }
  return s;
}

// ---- pyramid and whole-sample search -----------------------------------------

AV1C_HD int ik_px(const uint8_t* p, int stride, int w, int h, int x, int y) {
  return p[(size_t)av1c_clamp(y, 0, h - 1) * stride + av1c_clamp(x, 0, w - 1)];
}

// Sample (x, y) of level k >= 1 of a pyramid plane: the mean of 2x2 samples
// of level k - 1.
AV1C_HD uint8_t ik_downsample(const uint8_t* p, int stride, int w, int h, int x, int y) {
  return (uint8_t)((ik_px(p, stride, w, h, 2 * x, 2 * y) + ik_px(p, stride, w, h, 2 * x + 1, 2 * y) +
                    ik_px(p, stride, w, h, 2 * x, 2 * y + 1) +
                    ik_px(p, stride, w, h, 2 * x + 1, 2 * y + 1) + 2) >> 2);
}

// The 8x8 block of cur at (x, y), a word per row; false, and nothing, when
// the block is not wholly inside the plane.
AV1C_HD bool ik_cur8(const IkLevel& L, int x, int y, uint64_t rows[8]) {
  if (x < 0 || y < 0 || x + 8 > L.w || y + 8 > L.h) return false;
  for (int i = 0; i < 8; i++) rows[i] = ik_run(L.cur + (size_t)(y + i) * L.stride + x, 8).lo;
  return true;
}

// SAD between the 8x8 block of cur at (x, y) and the block of ref displaced
// by (mvx, mvy) whole samples. rows is what ik_cur8 gave for the block and
// have what it returned.
AV1C_HD uint32_t ik_sad(const IkLevel& L, const uint64_t* rows, bool have, int x, int y, int mvx,
                        int mvy) {
  uint32_t s = 0;
  if (have && x + mvx >= 0 && y + mvy >= 0 && x + mvx + 8 <= L.w && y + mvy + 8 <= L.h) {
    for (int i = 0; i < 8; i++)
      s += ik_sad8(rows[i], ik_run(L.ref + (size_t)(y + i + mvy) * L.stride + x + mvx, 8).lo);
    return s;
  }
  for (int i = 0; i < 8; i++)
    for (int j = 0; j < 8; j++)
      s += (uint32_t)av1c_abs(ik_px(L.cur, L.stride, L.w, L.h, x + j, y + i) -
                              ik_px(L.ref, L.stride, L.w, L.h, x + j + mvx, y + i + mvy));
  return s;
}

AV1C_HD uint32_t ik_sad(const IkLevel& L, int x, int y, int mvx, int mvy) {
  uint64_t rows[8];
  const bool have = ik_cur8(L, x, y, rows);
  return ik_sad(L, rows, have, x, y, mvx, mvy);
}

// As ik_sad, but may stop early with a partial sum once that reaches bound.
AV1C_HD uint32_t ik_sad_below(const IkLevel& L, const uint64_t* rows, bool have, int x, int y,
                              int mvx, int mvy, uint32_t bound) {
  if (!have || x + mvx < 0 || y + mvy < 0 || x + mvx + 8 > L.w || y + mvy + 8 > L.h)
    return ik_sad(L, rows, have, x, y, mvx, mvy);
  const uint8_t* p = L.ref + (size_t)(y + mvy) * L.stride + x + mvx;
  uint32_t s = 0;
  for (int i = 0; i < 8 && s < bound; i += 2)
    s += ik_sad8(rows[i], ik_run(p + (size_t)i * L.stride, 8).lo) +
         ik_sad8(rows[i + 1], ik_run(p + (size_t)(i + 1) * L.stride, 8).lo);
  return s;
}
// The top pyramid level searches every vector within top_range of zero. This
// is the cost of one vector for one 8x8 block: element (ex, ey) is vector
// (ex % W - top_range, ey % W - top_range) of block (ex / W, ey / W), with
// W = 2 * top_range + 1.
AV1C_HD void ik_search_top_cand(const InterCtx& c, int ex, int ey) {
  const IkLevel& L = c.lv[c.nlev - 1];
  const int W = 2 * c.top_range + 1;
  const int bx = ex / W, by = ey / W, ix = ex - bx * W, iy = ey - by * W;
  const int mx = ix - c.top_range, my = iy - c.top_range;
  c.topcost[((size_t)by * L.nbx + bx) * W * W + iy * W + ix] =
      (int32_t)(ik_sad(L, bx * 8, by * 8, mx, my) << 4) +
      c.lambda_q4 * (ik_mv_bits(mx) + ik_mv_bits(my));
}

// Picks the cheapest vector of top level block (bx, by).
AV1C_HD void ik_search_top_pick(const InterCtx& c, int bx, int by) {
  const IkLevel& L = c.lv[c.nlev - 1];
  const int W = 2 * c.top_range + 1;
  const int32_t* cost = c.topcost + ((size_t)by * L.nbx + bx) * W * W;
  int best = 0;
  for (int i = 1; i < W * W; i++)
    if (cost[i] < cost[best]) best = i;
  L.mv[((size_t)by * L.nbx + bx) * 2] = (int16_t)(best % W - c.top_range);
  L.mv[((size_t)by * L.nbx + bx) * 2 + 1] = (int16_t)(best / W - c.top_range);
}

// ---- wide search ---------------------------------------------------------------

// The search of the levels below follows the blocks above, so something
// small that moves unlike its surroundings would never be found. The level
// below the top therefore tries every vector within wide_range of that of
// the block above, and keeps the best one for the 8x8 block and for each of
// its 4x4 quarters. A quarter is an 8x8 block of the next level, which gets
// that vector as one more candidate.

// SADs of the four 4x4 quarters of the 8x8 block of cur at (x, y), in raster
// order; otherwise as ik_sad.
AV1C_HD void ik_sad_quarters(const IkLevel& L, const uint64_t* rows, bool have, int x, int y,
                             int mvx, int mvy, uint32_t q[4]) {
  q[0] = q[1] = q[2] = q[3] = 0;
  if (have && x + mvx >= 0 && y + mvy >= 0 && x + mvx + 8 <= L.w && y + mvy + 8 <= L.h) {
    const uint64_t m = 0x00FF00FF00FF00FFull, one = 0x0001000100010001ull;
    for (int i = 0; i < 8; i++) {
      const uint64_t a = rows[i];
      const uint64_t b = ik_run(L.ref + (size_t)(y + i + mvy) * L.stride + x + mvx, 8).lo;
      uint64_t sum = 0;  // per 16-bit lane: the differences of two neighbouring samples
      for (int h = 0; h < 2; h++) {
        const uint64_t xs = (a >> (8 * h)) & m, ys = (b >> (8 * h)) & m;
        const uint64_t d = (xs | (one << 8)) - ys;
        const uint64_t lt = ((d >> 8) & one) ^ one;
        sum += ((d & m) ^ (lt * 0xFF)) + lt;
      }
      q[(i >> 2) * 2] += (uint32_t)((sum & 0xFFFF) + ((sum >> 16) & 0xFFFF));
      q[(i >> 2) * 2 + 1] += (uint32_t)(((sum >> 32) & 0xFFFF) + (sum >> 48));
    }
    return;
  }
  for (int i = 0; i < 8; i++)
    for (int j = 0; j < 8; j++)
      q[(i >> 2) * 2 + (j >> 2)] +=
          (uint32_t)av1c_abs(ik_px(L.cur, L.stride, L.w, L.h, x + j, y + i) -
                             ik_px(L.ref, L.stride, L.w, L.h, x + j + mvx, y + i + mvy));
}

// Centre of the window of block (bx, by) of the wide search: the vector of
// the block above.
AV1C_HD void ik_wide_centre(const InterCtx& c, int bx, int by, int* cx, int* cy) {
  const IkLevel& P = c.lv[c.nlev - 1];
  const size_t p = (size_t)av1c_min(by >> 1, P.nby - 1) * P.nbx + av1c_min(bx >> 1, P.nbx - 1);
  *cx = P.mv[p * 2] * 2;
  *cy = P.mv[p * 2 + 1] * 2;
}

// One row of the window of one block: element (ex, by) is row ex % W of block
// (ex / W, by), with W = 2 * wide_range + 1. Keeps the cheapest vector of the
// row for the block and for each quarter, as cost * 256 + column.
AV1C_HD void ik_wide_cand(const InterCtx& c, int ex, int by) {
  const IkLevel& L = c.lv[c.nlev - 2];
  const int W = 2 * c.wide_range + 1;
  const int bx = ex / W, iy = ex - bx * W;
  int cx, cy;
  ik_wide_centre(c, bx, by, &cx, &cy);
  const int x = bx * 8, y = by * 8, my = cy + iy - c.wide_range;
  uint64_t cur[8];
  const bool have = ik_cur8(L, x, y, cur);
  uint32_t best[5] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
  for (int ix = 0; ix < W; ix++) {
    const int mx = cx + ix - c.wide_range;
    uint32_t q[4];
    ik_sad_quarters(L, cur, have, x, y, mx, my, q);
    const uint32_t rate =
        (uint32_t)(c.lambda_q4 * (ik_mv_bits(mx - cx) + ik_mv_bits(my - cy)));
    const uint32_t whole = ((((q[0] + q[1] + q[2] + q[3]) << 4) + rate) << 8) | (uint32_t)ix;
    if (whole < best[0]) best[0] = whole;
    for (int j = 0; j < 4; j++) {
      const uint32_t v = (((q[j] << 6) + rate) << 8) | (uint32_t)ix;
      if (v < best[1 + j]) best[1 + j] = v;
    }
  }
  uint32_t* out = c.widecost + (((size_t)by * L.nbx + bx) * W + iy) * 5;
  for (int j = 0; j < 5; j++) out[j] = best[j];
}

// Picks the vector of block (bx, by) of the wide search and those of its quarters.
AV1C_HD void ik_wide_pick(const InterCtx& c, int bx, int by) {
  const IkLevel& L = c.lv[c.nlev - 2];
  const IkLevel& Q = c.lv[c.nlev - 3];
  const int W = 2 * c.wide_range + 1;
  int cx, cy;
  ik_wide_centre(c, bx, by, &cx, &cy);
  const uint32_t* cost = c.widecost + ((size_t)by * L.nbx + bx) * W * 5;
  for (int j = 0; j < 5; j++) {
    uint32_t best = 0xFFFFFFFFu;
    int biy = 0;
    for (int iy = 0; iy < W; iy++)
      if (cost[iy * 5 + j] < best) {
        best = cost[iy * 5 + j];
        biy = iy;
      }
    const int mx = cx + (int)(best & 255) - c.wide_range, my = cy + biy - c.wide_range;
    if (j == 0) {
      L.mv[((size_t)by * L.nbx + bx) * 2] = (int16_t)mx;
      L.mv[((size_t)by * L.nbx + bx) * 2 + 1] = (int16_t)my;
      continue;
    }
    const int qx = bx * 2 + ((j - 1) & 1), qy = by * 2 + ((j - 1) >> 1);
    if (qx >= Q.nbx || qy >= Q.nby) continue;
    c.qmv[((size_t)qy * Q.nbx + qx) * 2] = (int16_t)(mx * 2);
    c.qmv[((size_t)qy * Q.nbx + qx) * 2 + 1] = (int16_t)(my * 2);
  }
}

// Whole-sample search of 8x8 block (bx, by) of a level below the top: the
// best of the vector of the block above, those of its four neighbours, zero
// and what the wide search found for the block, then every vector within 2
// samples of it.
AV1C_HD void ik_search(const InterCtx& c, int k, int bx, int by) {
  const IkLevel& L = c.lv[k];
  const IkLevel& P = c.lv[k + 1];
  const int x = bx * 8, y = by * 8;
  const int px = av1c_min(bx >> 1, P.nbx - 1), py = av1c_min(by >> 1, P.nby - 1);
  int pmx = 0, pmy = 0, cx = 0, cy = 0;
  int32_t best = 0x7FFFFFFF;
  uint64_t cur[8];
  const bool have = ik_cur8(L, x, y, cur);
  const bool quarter =
      c.wide_range && k == c.nlev - 3 && (bx >> 1) < P.nbx && (by >> 1) < P.nby;
  for (int i = 0; i < (quarter ? 7 : 6); i++) {
    int mx = 0, my = 0;
    if (i < 5) {
      const int qx = av1c_clamp(px + (i == 1 ? -1 : (i == 2 ? 1 : 0)), 0, P.nbx - 1);
      const int qy = av1c_clamp(py + (i == 3 ? -1 : (i == 4 ? 1 : 0)), 0, P.nby - 1);
      mx = P.mv[((size_t)qy * P.nbx + qx) * 2] * 2;
      my = P.mv[((size_t)qy * P.nbx + qx) * 2 + 1] * 2;
    } else if (i == 6) {
      mx = c.qmv[((size_t)by * L.nbx + bx) * 2];
      my = c.qmv[((size_t)by * L.nbx + bx) * 2 + 1];
    }
    if (i == 0) {
      pmx = mx;
      pmy = my;
    }
    const int32_t cost = (int32_t)(ik_sad(L, cur, have, x, y, mx, my) << 4) +
                         c.lambda_q4 * (ik_mv_bits(mx - pmx) + ik_mv_bits(my - pmy));
    if (cost < best) {
      best = cost;
      cx = mx;
      cy = my;
    }
  }
  best = 0x7FFFFFFF;
  int bmx = cx, bmy = cy;
  for (int dy = -2; dy <= 2; dy++)
    for (int dx = -2; dx <= 2; dx++) {
      const int mx = cx + dx, my = cy + dy;
      const int32_t rate = c.lambda_q4 * (ik_mv_bits(mx - pmx) + ik_mv_bits(my - pmy));
      if (rate >= best) continue;
      const uint32_t bound = (uint32_t)((best - rate + 15) >> 4);  // a SAD from here on cannot win
      const int32_t cost = (int32_t)(ik_sad_below(L, cur, have, x, y, mx, my, bound) << 4) + rate;
      if (cost < best) {
        best = cost;
        bmx = mx;
        bmy = my;
      }
    }
  L.mv[((size_t)by * L.nbx + bx) * 2] = (int16_t)bmx;
  L.mv[((size_t)by * L.nbx + bx) * 2 + 1] = (int16_t)bmy;
}
// The pyramid search loses the motion of what is small against the blocks of
// the levels above, and near the outline of a moving object it tends to keep
// the vector of the other side. So the vectors found for the 8x8 blocks of
// the frame then spread: block (bx, by) takes the vector of a block nearby,
// or one a sample away from it, when that is cheaper. field[0] holds the
// vectors before the pass. A vector costs its SAD and the bits of its
// difference from the nearest vector of the four blocks next to this one.
AV1C_HD void ik_spread_search(const InterCtx& c, int bx, int by) {
  const IkLevel& L = c.lv[0];
  const int16_t* f = c.field[0];
  const int x = bx * 8, y = by * 8;
  uint64_t cur[8];
  const bool have = ik_cur8(L, x, y, cur);
  int nx[4], ny[4];
  for (int i = 0; i < 4; i++) {
    const int qx = av1c_clamp(bx + (i == 0 ? -1 : (i == 1 ? 1 : 0)), 0, L.nbx - 1);
    const int qy = av1c_clamp(by + (i == 2 ? -1 : (i == 3 ? 1 : 0)), 0, L.nby - 1);
    nx[i] = f[((size_t)qy * L.nbx + qx) * 2];
    ny[i] = f[((size_t)qy * L.nbx + qx) * 2 + 1];
  }
  int seen_x[21], seen_y[21], seen = 0;
  int bmx = 0, bmy = 0;
  int32_t best = 0x7FFFFFFF;
  // Tries a vector unless it was tried before.
  auto consider = [&](int mx, int my, bool remember) {
    for (int i = 0; i < seen; i++)
      if (seen_x[i] == mx && seen_y[i] == my) return;
    if (remember) {
      seen_x[seen] = mx;
      seen_y[seen] = my;
      seen++;
    }
    int bits = 0x7FFFFFFF;
    for (int i = 0; i < 4; i++)
      bits = av1c_min(bits, ik_mv_bits(mx - nx[i]) + ik_mv_bits(my - ny[i]));
    const int32_t rate = c.lambda_q4 * bits;
    if (rate >= best) return;
    const uint32_t bound = (uint32_t)((best - rate + 15) >> 4);  // a SAD from here on cannot win
    const int32_t cost = (int32_t)(ik_sad_below(L, cur, have, x, y, mx, my, bound) << 4) + rate;
    if (cost < best) {
      best = cost;
      bmx = mx;
      bmy = my;
    }
  };
  // This block, the eight around it, and those 2, 4 and 8 blocks away in the
  // four directions.
  static const int8_t off[21][2] = {{0, 0},  {-1, 0}, {1, 0},  {0, -1}, {0, 1},  {-1, -1}, {1, -1},
                                    {-1, 1}, {1, 1},  {-2, 0}, {2, 0},  {0, -2}, {0, 2},   {-4, 0},
                                    {4, 0},  {0, -4}, {0, 4},  {-8, 0}, {8, 0},  {0, -8},  {0, 8}};
  for (int i = 0; i < 21; i++) {
    const int qx = bx + off[i][0], qy = by + off[i][1];
    if (qx < 0 || qy < 0 || qx >= L.nbx || qy >= L.nby) continue;
    consider(f[((size_t)qy * L.nbx + qx) * 2], f[((size_t)qy * L.nbx + qx) * 2 + 1], true);
  }
  const int cx = bmx, cy = bmy;
  for (int i = 0; i < 9; i++)
    if (i != 4) consider(cx + i % 3 - 1, cy + i / 3 - 1, false);
  L.mv[((size_t)by * L.nbx + bx) * 2] = (int16_t)bmx;
  L.mv[((size_t)by * L.nbx + bx) * 2 + 1] = (int16_t)bmy;
}

// ---- block size decision -------------------------------------------------------

// The block size decision works bottom up with whole-sample vectors: the
// (8 << k)-sample square (bx, by) becomes one block when that costs no more
// than its quarters coded separately. The single block tries the vectors of
// the quarters and of the pyramid level whose blocks have this size, then the
// eight vectors around the best of them. SADs are computed per 8x8 unit of
// the frame and summed per square.

// Level 0: every unit is a block with the vector of the search.
AV1C_HD void ik_merge0(const InterCtx& c, int bx, int by) {
  const IkLevel& L0 = c.lv[0];
  IkNode& n = c.nodes[0][(size_t)by * c.nbx[0] + bx];
  n.mx = L0.mv[((size_t)by * L0.nbx + bx) * 2];
  n.my = L0.mv[((size_t)by * L0.nbx + bx) * 2 + 1];
  n.cost = (int32_t)ik_sad(L0, bx * 8, by * 8, n.mx, n.my);
  n.merged = 1;
}

// Samples of square (bx, by) of level k that are in units of the frame.
AV1C_HD int ik_node_samples(const InterCtx& c, int k, int bx, int by) {
  return (av1c_min((bx + 1) << k, c.w8) - (bx << k)) * (av1c_min((by + 1) << k, c.h8) - (by << k)) * 64;
}


// A square may only be one block if its centre is inside the frame.
AV1C_HD bool ik_merge_allowed(const InterCtx& c, int k, int bx, int by) {
  const int half = 1 << k;  // in MI units
  return (by << (k + 1)) + half < c.mi_rows && (bx << (k + 1)) + half < c.mi_cols &&
         3 + k <= c.max_block_log2;
}

// Candidate vectors of square (bx, by) of level k >= 1; the first is that of
// its first quarter. Also returns the cost of the quarters.
AV1C_HD int ik_merge_cands(const InterCtx& c, int k, int bx, int by, int cmx[5], int cmy[5],
                           int32_t* split_cost) {
  int ncand = 0;
  *split_cost = 0;
  for (int i = 0; i < 4; i++) {
    const int qx = bx * 2 + (i & 1), qy = by * 2 + (i >> 1);
    if (qx >= c.nbx[k - 1] || qy >= c.nby[k - 1]) continue;
    const IkNode& q = c.nodes[k - 1][(size_t)qy * c.nbx[k - 1] + qx];
    *split_cost += q.cost;
    cmx[ncand] = q.mx;
    cmy[ncand] = q.my;
    ncand++;
  }
  if (k < c.nlev && bx < c.lv[k].nbx && by < c.lv[k].nby) {
    cmx[ncand] = c.lv[k].mv[((size_t)by * c.lv[k].nbx + bx) * 2] << k;
    cmy[ncand] = c.lv[k].mv[((size_t)by * c.lv[k].nbx + bx) * 2 + 1] << k;
    ncand++;
  }
  return ncand;
}

AV1C_HD bool ik_merge_dup(const int cmx[5], const int cmy[5], int i) {
  for (int j = 0; j < i; j++)
    if (cmx[j] == cmx[i] && cmy[j] == cmy[i]) return true;
  return false;
}

// Sum of candidate i over the units of square (bx, by) of level k.
AV1C_HD uint32_t ik_node_psad(const InterCtx& c, int k, int bx, int by, int i) {
  uint32_t s = 0;
  for (int v = by << k; v < av1c_min((by + 1) << k, c.h8); v++)
    for (int u = bx << k; u < av1c_min((bx + 1) << k, c.w8); u++)
      s += c.psad[((size_t)v * c.w8 + u) * IK_CANDS + i];
  return s;
}

// Starts square (bx, by) of level k >= 1 as not merged.
AV1C_HD void ik_merge_begin(const InterCtx& c, int k, int bx, int by) {
  int cmx[5], cmy[5];
  int32_t split_cost;
  ik_merge_cands(c, k, bx, by, cmx, cmy, &split_cost);
  IkNode& n = c.nodes[k][(size_t)by * c.nbx[k] + bx];
  n.mx = (int16_t)cmx[0];
  n.my = (int16_t)cmy[0];
  n.cost = split_cost;
  n.merged = 0;
}

// SADs of unit (ux, uy) for the candidates of its square of level k.
AV1C_HD void ik_merge_piece1(const InterCtx& c, int k, int ux, int uy) {
  const int bx = ux >> k, by = uy >> k;
  if (!ik_merge_allowed(c, k, bx, by)) return;
  int cmx[5], cmy[5];
  int32_t split_cost;
  const int ncand = ik_merge_cands(c, k, bx, by, cmx, cmy, &split_cost);
  uint64_t cur[8];
  const bool have = ik_cur8(c.lv[0], ux * 8, uy * 8, cur);
  for (int i = 0; i < ncand; i++)
    if (!ik_merge_dup(cmx, cmy, i))
      c.psad[((size_t)uy * c.w8 + ux) * IK_CANDS + i] =
          ik_sad(c.lv[0], cur, have, ux * 8, uy * 8, cmx[i], cmy[i]);
}

// Keeps the best candidate of square (bx, by) in its node, with its SAD.
AV1C_HD void ik_merge_pick(const InterCtx& c, int k, int bx, int by) {
  if (!ik_merge_allowed(c, k, bx, by)) return;
  int cmx[5], cmy[5];
  int32_t split_cost;
  const int ncand = ik_merge_cands(c, k, bx, by, cmx, cmy, &split_cost);
  uint32_t best = 0xFFFFFFFFu;
  int bi = 0;
  for (int i = 0; i < ncand; i++) {
    if (ik_merge_dup(cmx, cmy, i)) continue;
    const uint32_t s = ik_node_psad(c, k, bx, by, i);
    if (s < best) {
      best = s;
      bi = i;
    }
  }
  IkNode& n = c.nodes[k][(size_t)by * c.nbx[k] + bx];
  n.mx = (int16_t)cmx[bi];
  n.my = (int16_t)cmy[bi];
  n.cost = (int32_t)best;
}

// SADs of unit (ux, uy) for the eight vectors around the one ik_merge_pick
// kept; candidate i is at row i / 3 - 1, column i % 3 - 1.
AV1C_HD void ik_merge_piece2(const InterCtx& c, int k, int ux, int uy) {
  const int bx = ux >> k, by = uy >> k;
  if (!ik_merge_allowed(c, k, bx, by)) return;
  const IkNode& n = c.nodes[k][(size_t)by * c.nbx[k] + bx];
  uint64_t cur[8];
  const bool have = ik_cur8(c.lv[0], ux * 8, uy * 8, cur);
  for (int i = 0; i < 9; i++)
    if (i != 4)
      c.psad[((size_t)uy * c.w8 + ux) * IK_CANDS + i] =
          ik_sad(c.lv[0], cur, have, ux * 8, uy * 8, n.mx + i % 3 - 1, n.my + i / 3 - 1);
}

// Decides square (bx, by) of level k >= 1.
AV1C_HD void ik_merge_reduce(const InterCtx& c, int k, int bx, int by) {
  if (!ik_merge_allowed(c, k, bx, by)) return;
  IkNode& n = c.nodes[k][(size_t)by * c.nbx[k] + bx];
  uint32_t best = (uint32_t)n.cost;
  int bmx = n.mx, bmy = n.my;
  for (int i = 0; i < 9; i++) {
    if (i == 4) continue;
    const uint32_t s = ik_node_psad(c, k, bx, by, i);
    if (s < best) {
      best = s;
      bmx = n.mx + i % 3 - 1;
      bmy = n.my + i / 3 - 1;
    }
  }
  int cmx[5], cmy[5];
  int32_t split;
  ik_merge_cands(c, k, bx, by, cmx, cmy, &split);
  n.mx = (int16_t)bmx;
  n.my = (int16_t)bmy;
  if (3 + k <= c.min_block_log2 ||
      ik_one_block_is_better(k, best, (uint32_t)split, ik_node_samples(c, k, bx, by), c.ac_q)) {
    n.cost = (int32_t)best;
    n.merged = 1;
  } else {
    n.cost = split;
  }
}
// Writes the block size and whole-sample vector of unit (ux, uy): those of
// the largest merged square that contains it.
AV1C_HD void ik_resolve(const InterCtx& c, int ux, int uy) {
  const size_t u = (size_t)uy * c.w8 + ux;
  for (int k = 3; k >= 0; k--) {
    const IkNode& n = c.nodes[k][(size_t)(uy >> k) * c.nbx[k] + (ux >> k)];
    if (!n.merged) continue;
    c.blk[u] = (uint8_t)(3 + k);
    c.mv[u * 2] = (int16_t)(n.my * 8);
    c.mv[u * 2 + 1] = (int16_t)(n.mx * 8);
    return;
  }
}

// Index of the first unit of the block that covers unit (ux, uy).
AV1C_HD size_t ik_origin(const InterCtx& c, int ux, int uy) {
  const int mask = (1 << (c.blk[(size_t)uy * c.w8 + ux] - 3)) - 1;
  return (size_t)(uy & ~mask) * c.w8 + (ux & ~mask);
}

AV1C_HD bool ik_is_origin(const InterCtx& c, int ux, int uy) {
  return ik_origin(c, ux, uy) == (size_t)uy * c.w8 + ux;
}

// Copies the vector of the block's first unit to unit (ux, uy).
AV1C_HD void ik_spread(const InterCtx& c, int ux, int uy) {
  const size_t u = (size_t)uy * c.w8 + ux, o = ik_origin(c, ux, uy);
  c.mv[u * 2] = c.mv[o * 2];
  c.mv[u * 2 + 1] = c.mv[o * 2 + 1];
}

// Sum of candidate i over the units of the block that starts at (ux, uy).
AV1C_HD uint32_t ik_block_psad(const InterCtx& c, int ux, int uy, int i) {
  const int n = 1 << (c.blk[(size_t)uy * c.w8 + ux] - 3);
  uint32_t s = 0;
  for (int v = uy; v < av1c_min(uy + n, c.h8); v++)
    for (int u = ux; u < av1c_min(ux + n, c.w8); u++)
      s += c.psad[((size_t)v * c.w8 + u) * IK_CANDS + i];
  return s;
}

// ---- prediction ----------------------------------------------------------------

// The first and the last tap of both filters the encoder uses (EIGHTTAP and
// its 4-tap form) are zero for every phase, so the filter passes below only
// use the six taps between them.

// One row of the horizontal filter pass of the inter prediction: w (at most
// 8) intermediate samples from the reference row `row`, starting at column
// ix. A zero phase needs no filter: round2(128 * p, 3) is 16 * p.
AV1C_HD void ik_filter_row(const uint8_t* row, int last_x, int ix, int w, int fx, const int16_t* fh,
                           int16_t* out) {
  if (fx == 0) {
    if (ix >= 0 && ix + w - 1 <= last_x) {
      const IkRun r = ik_run(row + ix, w);
      for (int c = 0; c < w; c++) out[c] = (int16_t)(ik_at(r, c) << 4);
    } else {
      for (int c = 0; c < w; c++) out[c] = (int16_t)(row[av1c_clamp(ix + c, 0, last_x)] << 4);
    }
    return;
  }
  int px[15];
  if (ix - 2 >= 0 && ix + w + 2 <= last_x) {
    const IkRun r = ik_run(row + ix - 2, w + 5);
    for (int q = 1; q < w + 6; q++) px[q] = ik_at(r, q - 1);
  } else {
    for (int q = 1; q < w + 6; q++) px[q] = row[av1c_clamp(ix + q - 3, 0, last_x)];
  }
  for (int c = 0; c < w; c++) {
    int s = 0;
    for (int t = 1; t < 7; t++) s += fh[t] * px[c + t];
    out[c] = (int16_t)av1c_round2(s, 3);
  }
}

// One sample of the vertical pass from the rows of the intermediate (stride
// 8); mid is where the row of tap 0 would be. A zero phase needs no filter:
// round2(128 * m, 11) is (m + 8) >> 4.
AV1C_HD int ik_filter_col(const int16_t* mid, int fy, const int16_t* fv) {
  if (fy == 0) return av1c_clamp((mid[3 * 8] + 8) >> 4, 0, 255);
  int s = 0;
  for (int t = 1; t < 7; t++) s += fv[t] * mid[t * 8];
  return av1c_clamp(av1c_round2(s, 11), 0, 255);
}

// Predicts a w x h piece (both at most 8) whose top left sample is at (x, y)
// of the reference plane, exactly as inter_predict_block does for the block
// the piece belongs to. four_tap says whether that block is at most 4 samples
// wide and high. rows[r] receives row r, sample c in byte c; bytes from w on
// are undefined.
AV1C_HD void ik_predict_piece(const uint8_t* ref, int stride, int last_x, int last_y, int x, int y,
                              int w, int h, int dx16, int dy16, int four_tap, uint64_t* rows) {
  const int fx = dx16 & 15, fy = dy16 & 15;
  const int ix = x + (dx16 >> 4), iy = y + (dy16 >> 4);
  if (fx == 0 && fy == 0) {
    for (int r = 0; r < h; r++) {
      const uint8_t* row = ref + (size_t)av1c_clamp(iy + r, 0, last_y) * stride;
      if (ix >= 0 && ix + w - 1 <= last_x) {
        rows[r] = ik_run(row + ix, w).lo;
      } else {
        uint64_t v = 0;
        for (int c = 0; c < w; c++) v |= (uint64_t)row[av1c_clamp(ix + c, 0, last_x)] << (8 * c);
        rows[r] = v;
      }
    }
    return;
  }
  const int16_t* fh = subpel_filter(four_tap, fx);
  const int16_t* fv = subpel_filter(four_tap, fy);
  int16_t mid[15 * 8];  // rows 0 and h + 6 are those of the zero taps
  for (int r = 1; r < h + 6; r++)
    ik_filter_row(ref + (size_t)av1c_clamp(iy + r - 3, 0, last_y) * stride, last_x, ix, w, fx, fh,
                  mid + r * 8);
  for (int r = 0; r < h; r++) {
    uint64_t v = 0;
    for (int c = 0; c < w; c++) v |= (uint64_t)ik_filter_col(mid + r * 8 + c, fy, fv) << (8 * c);
    rows[r] = v;
  }
}

// The 8x8 luma source samples of unit (ux, uy), a word per row.
AV1C_HD void ik_src8(const InterCtx& c, int ux, int uy, uint64_t rows[8]) {
  const uint8_t* p = c.src[0] + (size_t)uy * 8 * c.stride[0] + ux * 8;
  for (int r = 0; r < 8; r++) rows[r] = ik_run(p + (size_t)r * c.stride[0], 8).lo;
}

// The SADs of candidate vectors are computed a column of the unit at a time,
// from the rows of the reference held as words: the horizontally filtered
// samples of the column, then its eight predicted samples. Nothing goes
// through an array in memory, which on the device costs as much as the
// loads of the samples. A zero phase needs no case of its own: its filter
// is a single tap of 128.
// The horizontal filter pass at samples q to q + 5 of a run, with the six
// middle taps of a filter.
AV1C_HD int ik_filter_run(const IkRun& r, int q, const int16_t* f) {
  int s = 0;
  IK_UNROLL
  for (int t = 0; t < 6; t++) s += f[t + 1] * ik_at(r, q + t);
  return av1c_round2(s, 3);
}

// Luma SAD of unit (ux, uy), whose source samples are srow, predicted with a
// vector in 1/8 sample.
AV1C_HD uint32_t ik_unit_sad(const InterCtx& c, const uint64_t* srow, int ux, int uy, int mvr,
                             int mvc) {
  const int last_x = c.vis_w[0] - 1, last_y = c.vis_h[0] - 1, stride = c.stride[0];
  const int fx = (2 * mvc) & 15, fy = (2 * mvr) & 15;
  const int ix = ux * 8 + ((2 * mvc) >> 4), iy = uy * 8 + ((2 * mvr) >> 4);
  if (ix - 2 >= 0 && ix + 10 <= last_x) {
    uint32_t sad = 0;
    if ((fx | fy) == 0) {
      IK_UNROLL
      for (int r = 0; r < 8; r++)
        sad += ik_sad8(srow[r],
                       ik_run(c.ref[0] + (size_t)av1c_clamp(iy + r, 0, last_y) * stride + ix, 8).lo);
      return sad;
    }
    const int16_t* fh = subpel_filter(0, fx);
    const int16_t* fv = subpel_filter(0, fy);
    const int v1 = fv[1], v2 = fv[2], v3 = fv[3], v4 = fv[4], v5 = fv[5], v6 = fv[6];
    IkRun run[13];
    IK_UNROLL
    for (int r = 0; r < 13; r++)
      run[r] = ik_run(c.ref[0] + (size_t)av1c_clamp(iy + r - 2, 0, last_y) * stride + ix - 2, 13);
    IK_UNROLL
    for (int col = 0; col < 8; col++) {
      int h[13];
      IK_UNROLL
      for (int r = 0; r < 13; r++) h[r] = ik_filter_run(run[r], col, fh);
      IK_UNROLL
      for (int r = 0; r < 8; r++) {
        const int p = av1c_clamp(av1c_round2(v1 * h[r] + v2 * h[r + 1] + v3 * h[r + 2] +
                                                 v4 * h[r + 3] + v5 * h[r + 4] + v6 * h[r + 5],
                                             11),
                                 0, 255);
        sad += (uint32_t)av1c_abs((int)((srow[r] >> (col * 8)) & 255) - p);
      }
    }
    return sad;
  }
  uint64_t pred[8];
  ik_predict_piece(c.ref[0], c.stride[0], c.vis_w[0] - 1, c.vis_h[0] - 1, ux * 8, uy * 8, 8, 8,
                   2 * mvc, 2 * mvr, 0, pred);
  uint32_t s = 0;
  for (int r = 0; r < 8; r++) s += ik_sad8(srow[r], pred[r]);
  return s;
}

// ---- sub-sample refinement -------------------------------------------------------

// One refinement step tries the eight vectors at distance `step` (in 1/8
// sample) around the block's vector; candidate i is at row i / 3 - 1, column
// i % 3 - 1, so candidate 4 is the vector itself. This computes the SADs of
// unit (ux, uy), which are those of ik_unit_sad; the first step (step 4)
// includes the centre. The three candidates of a column share the horizontal
// filter pass: their rows are at most a sample apart, so 16 rows hold the 15
// of each, of which the first and the last belong to zero taps.
AV1C_HD void ik_refine_piece(const InterCtx& c, int ux, int uy, int step) {
  const size_t u = (size_t)uy * c.w8 + ux, o = ik_origin(c, ux, uy);
  const int cr = c.mv[o * 2], cc = c.mv[o * 2 + 1];
  const int x = ux * 8, y = uy * 8, stride = c.stride[0];
  const int last_x = c.vis_w[0] - 1, last_y = c.vis_h[0] - 1;
  uint64_t srow[8];
  ik_src8(c, ux, uy, srow);
  const int r0 = y + ((2 * (cr - step)) >> 4) - 3;  // first row of the lowest candidate
  for (int dxi = 0; dxi < 3; dxi++) {
    const int dx16 = 2 * (cc + (dxi - 1) * step), fx = dx16 & 15;
    const int16_t* fh = subpel_filter(0, fx);
    const int ix = x + (dx16 >> 4);
    if (ix - 2 >= 0 && ix + 10 <= last_x) {
      // Rows r0 + 1 to r0 + 14 of the reference; a candidate uses 13 of them,
      // from the first or the second on.
      IkRun run[14];
      IK_UNROLL
      for (int r = 0; r < 14; r++)
        run[r] = ik_run(c.ref[0] + (size_t)av1c_clamp(r0 + r + 1, 0, last_y) * stride + ix - 2, 13);
      int off[3], v[3][6];
      uint32_t sad[3] = {0, 0, 0};
      IK_UNROLL
      for (int dyi = 0; dyi < 3; dyi++) {
        const int dy16 = 2 * (cr + (dyi - 1) * step);
        const int16_t* fv = subpel_filter(0, dy16 & 15);
        off[dyi] = y + (dy16 >> 4) - 3 - r0;
        IK_UNROLL
        for (int t = 0; t < 6; t++) v[dyi][t] = fv[t + 1];
      }
      IK_UNROLL
      for (int col = 0; col < 8; col++) {
        int h[14];
        IK_UNROLL
        for (int r = 0; r < 14; r++) h[r] = ik_filter_run(run[r], col, fh);
        IK_UNROLL
        for (int dyi = 0; dyi < 3; dyi++) {
          if (dyi == 1 && dxi == 1 && step != 4) continue;
          IK_UNROLL
          for (int r = 0; r < 8; r++) {
            int s = 0;
            IK_UNROLL
            for (int t = 0; t < 6; t++) s += v[dyi][t] * (off[dyi] ? h[r + t + 1] : h[r + t]);
            const int p = av1c_clamp(av1c_round2(s, 11), 0, 255);
            sad[dyi] += (uint32_t)av1c_abs((int)((srow[r] >> (col * 8)) & 255) - p);
          }
        }
      }
      IK_UNROLL
      for (int dyi = 0; dyi < 3; dyi++)
        if (!(dyi == 1 && dxi == 1 && step != 4)) c.psad[u * IK_CANDS + dyi * 3 + dxi] = sad[dyi];
      continue;
    }
    int16_t mid[16 * 8];
    for (int r = 1; r < 15; r++)
      ik_filter_row(c.ref[0] + (size_t)av1c_clamp(r0 + r, 0, last_y) * stride, last_x,
                    x + (dx16 >> 4), 8, fx, fh, mid + r * 8);
    for (int dyi = 0; dyi < 3; dyi++) {
      const int i = dyi * 3 + dxi;
      if (i == 4 && step != 4) continue;
      const int dy16 = 2 * (cr + (dyi - 1) * step), fy = dy16 & 15;
      const int16_t* fv = subpel_filter(0, fy);
      const int16_t* m = mid + (y + (dy16 >> 4) - 3 - r0) * 8;
      uint32_t sad = 0;
      for (int r = 0; r < 8; r++) {
        uint64_t v = 0;
        for (int col = 0; col < 8; col++)
          v |= (uint64_t)ik_filter_col(m + r * 8 + col, fy, fv) << (8 * col);
        sad += ik_sad8(srow[r], v);
      }
      c.psad[u * IK_CANDS + i] = sad;
    }
  }
}
// Picks the best candidate of a refinement step for the block whose first
// unit is (ux, uy); other units are ignored.
AV1C_HD void ik_refine_reduce(const InterCtx& c, int ux, int uy, int step) {
  if (!ik_is_origin(c, ux, uy)) return;
  const size_t u = (size_t)uy * c.w8 + ux;
  const int cr = c.mv[u * 2], cc = c.mv[u * 2 + 1];
  uint32_t best = step == 4 ? ik_block_psad(c, ux, uy, 4) : c.sad[u];
  int br = cr, bc = cc;
  for (int i = 0; i < 9; i++) {
    if (i == 4) continue;
    const uint32_t s = ik_block_psad(c, ux, uy, i);
    if (s < best) {
      best = s;
      br = cr + (i / 3 - 1) * step;
      bc = cc + (i % 3 - 1) * step;
    }
  }
  c.mv[u * 2] = (int16_t)br;
  c.mv[u * 2 + 1] = (int16_t)bc;
  c.sad[u] = best;
}

// ---- vector sharing ----------------------------------------------------------------

// A block may take the vector of a neighbour when that costs less than coding
// its own: a vector that is already in the neighbourhood is cheap to signal.
// The candidates are the distinct vectors, before the pass, of six units
// along the top and left of the block, and zero. The passes alternate between
// the two copies of the vectors in c.field, so that a pass also has those
// from before the previous pass.

// Unit i of the six for the block of n x n units that starts at (ux, uy);
// false when it is outside the frame.
AV1C_HD bool ik_share_unit(const InterCtx& c, int ux, int uy, int n, int i, size_t* unit) {
  const int x = i == 1 ? ux : (i == 3 ? ux + n - 1 : (i == 4 ? ux + n : ux - 1));
  const int y = i == 0 ? uy : (i == 2 ? uy + n - 1 : uy - 1);
  if (x < 0 || y < 0 || x >= c.w8 || y >= c.h8) return false;
  *unit = (size_t)y * c.w8 + x;
  return true;
}

AV1C_HD int ik_share_cands(const InterCtx& c, const int16_t* field, int ux, int uy,
                           int cand[7][2]) {
  const int n = 1 << (c.blk[(size_t)uy * c.w8 + ux] - 3);
  int nc = 0;
  for (int i = 0; i < 7; i++) {
    int mr = 0, mc = 0;
    if (i < 6) {
      size_t q;
      if (!ik_share_unit(c, ux, uy, n, i, &q)) continue;
      mr = field[q * 2];
      mc = field[q * 2 + 1];
    }
    bool seen = false;
    for (int j = 0; j < nc; j++) seen |= cand[j][0] == mr && cand[j][1] == mc;
    if (seen) continue;
    cand[nc][0] = mr;
    cand[nc][1] = mc;
    nc++;
  }
  return nc;
}

// True when the previous pass left the vector of the block that starts at
// (ux, uy) and those of its six units as they were. That pass then decided
// from what this one would see and kept the block's vector, so this one has
// nothing to do for the block.
AV1C_HD bool ik_share_settled(const InterCtx& c, int pass, int ux, int uy) {
  if (pass == 0) return false;
  const int16_t* now = c.field[pass & 1];
  const int16_t* was = c.field[(pass - 1) & 1];
  const size_t u = (size_t)uy * c.w8 + ux;
  if (now[u * 2] != was[u * 2] || now[u * 2 + 1] != was[u * 2 + 1]) return false;
  const int n = 1 << (c.blk[u] - 3);
  for (int i = 0; i < 6; i++) {
    size_t q;
    if (!ik_share_unit(c, ux, uy, n, i, &q)) continue;
    if (now[q * 2] != was[q * 2] || now[q * 2 + 1] != was[q * 2 + 1]) return false;
  }
  return true;
}

// SADs of unit (ux, uy) for the candidates of its block.
AV1C_HD void ik_share_piece(const InterCtx& c, int ux, int uy, int pass) {
  const size_t u = (size_t)uy * c.w8 + ux, o = ik_origin(c, ux, uy);
  const int ox = (int)(o % c.w8), oy = (int)(o / c.w8);
  if (ik_share_settled(c, pass, ox, oy)) return;
  const int16_t* field = c.field[pass & 1];
  int cand[7][2];
  const int nc = ik_share_cands(c, field, ox, oy, cand);
  const int mvr = field[o * 2], mvc = field[o * 2 + 1];
  uint64_t srow[8];
  ik_src8(c, ux, uy, srow);
  for (int i = 0; i < nc; i++)
    if (cand[i][0] != mvr || cand[i][1] != mvc)
      c.psad[u * IK_CANDS + i] = ik_unit_sad(c, srow, ux, uy, cand[i][0], cand[i][1]);
}

// Decides for the block whose first unit is (ux, uy); other units are ignored.
AV1C_HD void ik_share_reduce(const InterCtx& c, int ux, int uy, int pass) {
  if (!ik_is_origin(c, ux, uy) || ik_share_settled(c, pass, ux, uy)) return;
  const size_t u = (size_t)uy * c.w8 + ux;
  const int16_t* field = c.field[pass & 1];
  int cand[7][2];
  const int nc = ik_share_cands(c, field, ux, uy, cand);
  const int mvr = field[u * 2], mvc = field[u * 2 + 1];
  // Bits of the block's own vector given the best predictor among them.
  int rate = 1 << 20;
  for (int i = 0; i < nc; i++)
    rate = av1c_min(rate, ik_mv_bits((mvr - cand[i][0]) >> 1) + ik_mv_bits((mvc - cand[i][1]) >> 1));
  int32_t best = (int32_t)(c.sad[u] << 4) + c.lambda_q4 * rate;
  int br = mvr, bc = mvc;
  uint32_t bsad = c.sad[u];
  for (int i = 0; i < nc; i++) {
    if (cand[i][0] == mvr && cand[i][1] == mvc) continue;
    const uint32_t s = ik_block_psad(c, ux, uy, i);
    const int32_t cost = (int32_t)(s << 4) + c.lambda_q4 * 2;
    if (cost < best) {
      best = cost;
      br = cand[i][0];
      bc = cand[i][1];
      bsad = s;
    }
  }
  c.mv[u * 2] = (int16_t)br;
  c.mv[u * 2 + 1] = (int16_t)bc;
  c.sad[u] = bsad;
}
// ---- prediction, transform, quantization, reconstruction --------------------------

// Predicts the samples of unit (ux, uy) of the padded planes into the
// reconstruction: 8x8 luma and 4x4 of each chroma plane. Units beyond the
// frame that belong to a block crossing its edge are predicted too, because
// the transform of that block covers them.
AV1C_HD void ik_predict_unit(const InterCtx& c, int ux, int uy) {
  const int qx = av1c_min(ux, c.w8 - 1), qy = av1c_min(uy, c.h8 - 1);
  const size_t q = (size_t)qy * c.w8 + qx;
  const int bl = c.blk[q], mask = (1 << (bl - 3)) - 1;
  if ((ux & ~mask) != (qx & ~mask) || (uy & ~mask) != (qy & ~mask)) return;
  const int mvr = c.mv[q * 2], mvc = c.mv[q * 2 + 1];
  uint64_t rows[8];
  ik_predict_piece(c.ref[0], c.stride[0], c.vis_w[0] - 1, c.vis_h[0] - 1, ux * 8, uy * 8, 8, 8,
                   2 * mvc, 2 * mvr, 0, rows);
  for (int r = 0; r < 8; r++)
    ik_put(c.rec[0] + (size_t)(uy * 8 + r) * c.stride[0] + ux * 8, rows[r], 8);
  for (int pl = 1; pl < 3; pl++) {
    ik_predict_piece(c.ref[pl], c.stride[pl], c.vis_w[pl] - 1, c.vis_h[pl] - 1, ux * 4, uy * 4, 4, 4,
                     mvc, mvr, bl == 3, rows);
    for (int r = 0; r < 4; r++)
      ik_put(c.rec[pl] + (size_t)(uy * 4 + r) * c.stride[pl] + ux * 4, rows[r], 4);
  }
}

AV1C_HD int ik_level(const InterCtx& c, int32_t coef, int k, int shift) {
  return av1c_clamp(av1c_quantize(coef, k ? c.ac_q : c.dc_q, shift, c.round_q8), -32767, 32767);
}

// The estimated cost of a transform block is its squared error plus rd_lambda
// times its bits, in squared coefficient units (coefficients are 8 times
// those of an orthonormal transform). This computes the terms of row i of a
// block of side 1 << n from its coefficients co: st[0..1] the energy of the
// row, st[2..3] the squared quantization error, st[4] the half bits of its
// non-zero levels.
AV1C_HD void ik_cost_row(const InterCtx& c, const int32_t* co, int n, int i, int32_t* st) {
  const int tw = av1c_min(1 << n, 32), shift = dq_shift_for(n);
  int64_t kept = 0, err = 0;
  int bits2 = 0;
  for (int j = 0; j < tw; j++) {
    const int k = i * tw + j;
    const int64_t v = (int64_t)co[j] << shift;
    kept += v * v;
    const int level = ik_level(c, co[j], k, shift);
    if (level) {
      const int64_t e = v - (int64_t)level * (k ? c.ac_q : c.dc_q);
      err += e * e;
      int a = av1c_abs(level), m = 0;
      while (a >>= 1) m++;
      bits2 += 11 + 4 * m;
    } else {
      err += v * v;
    }
  }
  st[0] = (int32_t)(uint32_t)kept;
  st[1] = (int32_t)(kept >> 32);
  st[2] = (int32_t)(uint32_t)err;
  st[3] = (int32_t)(err >> 32);
  st[4] = bits2;
}

// Sums the rows of a block of side 1 << n (st: terms of its first row, one
// row per `stride`). What a 64x64 transform drops beyond 32x32 is the energy
// of the residual (sse) that the kept coefficients do not hold.
AV1C_HD int64_t ik_cost_sum(const InterCtx& c, const int32_t* st, int stride, int n, uint64_t sse) {
  const int tw = av1c_min(1 << n, 32);
  int64_t kept = 0, err = 0, bits2 = 0;
  for (int i = 0; i < tw; i++) {
    const int32_t* r = st + (size_t)i * stride;
    kept += (int64_t)(((uint64_t)(uint32_t)r[1] << 32) | (uint32_t)r[0]);
    err += (int64_t)(((uint64_t)(uint32_t)r[3] << 32) | (uint32_t)r[2]);
    bits2 += r[4];
  }
  bits2 += bits2 ? 6 : 2;
  const int64_t total = (int64_t)sse * 64;
  return (n == 6 && total > kept ? total - kept : 0) + err + c.rd_lambda * bits2;
}

// Quantizes row i of a transform block of side 1 << n: writes its levels to
// out and leaves the dequantized coefficients in co. Returns the end of
// block position this row needs: one more than the largest scan position of
// its non-zero levels, or 0.
AV1C_HD int ik_quant_row(const InterCtx& c, int32_t* co, int16_t* out, int n, int i) {
  const int tw = av1c_min(1 << n, 32), shift = dq_shift_for(n);
  const uint16_t* iscan = c.iscan[n];
  int eob = 0;
  for (int j = 0; j < tw; j++) {
    const int k = i * tw + j;
    const int level = ik_level(c, co[j], k, shift);
    out[j] = (int16_t)level;
    co[j] = av1c_dequantize(level, k ? c.ac_q : c.dc_q, shift);
    if (level) eob = av1c_max(eob, iscan[k] + 1);
  }
  return eob;
}

// The largest of the values ik_quant_row returned for the rows of a block.
AV1C_HD int ik_eob_max(const int32_t* st, int stride, int n) {
  const int tw = av1c_min(1 << n, 32);
  int eob = 0;
  for (int i = 0; i < tw; i++) eob = av1c_max(eob, st[(size_t)i * stride]);
  return eob;
}
// ---- luma transform ---------------------------------------------------------------
//
// A block uses one size for all its luma transform blocks: its own, or one or
// two splits of it, but at least 8x8. Transform blocks that start outside the
// frame do not exist. The transforms run by lines: one element per column or
// row of the plane, which finds the transform block it belongs to.

// The luma transform size of the block whose first unit is (ox, oy) when it
// does not depend on costs, else 0.
AV1C_HD int ik_tx_fixed(const InterCtx& c, int ox, int oy) {
  const int bl = c.blk[(size_t)oy * c.w8 + ox], min_t = av1c_max(3, bl - 2);
  if (c.fuzz_seed) {
    uint32_t h = ik_hash(c.fuzz_seed, c.frame_index);
    h = ik_hash(h, (uint32_t)(oy * 4096 + ox) ^ 0x5A5Au);
    return bl - (int)(h % (uint32_t)(bl - min_t + 1));
  }
  if (c.tx_select == 2) return min_t;
  return c.tx_select == 1 && bl > 3 ? 0 : bl;
}

// 0: the block covering unit (ux, uy) does not consider the transform block
// of side 1 << t that starts there; 1: it uses it; 2: it is one of the sizes
// the block chooses from by cost. The unit must be aligned to the size.
AV1C_HD int ik_tx_use(const InterCtx& c, int t, int ux, int uy) {
  const int bl = c.blk[(size_t)uy * c.w8 + ux];
  if (t > bl || t < av1c_max(3, bl - 2)) return 0;
  const int mask = (1 << (bl - 3)) - 1;
  const int fixed = ik_tx_fixed(c, ux & ~mask, uy & ~mask);
  return fixed == 0 ? 2 : (fixed == t);
}

// Forward column pass. Elements: sample columns x of the padded plane by unit
// rows uy.
AV1C_HD void ik_luma_fwd_col(const InterCtx& c, int x, int uy) {
  const int stride = c.stride[0], qx = av1c_min(x >> 3, c.w8 - 1);
  for (int t = 3; t <= 6; t++) {
    const int s = 1 << (t - 3);
    if (uy & (s - 1)) continue;
    const int ox = qx & ~(s - 1), j = x - ox * 8;
    if (j >= (1 << t) || !ik_tx_use(c, t, ox, uy)) continue;
    const size_t at = (size_t)uy * 8 * stride + ox * 8;
    const uint32_t sse =
        av1c_fwd_dct_col(c.src[0] + at, c.rec[0] + at, stride, c.ftmp[t - 3] + at, stride, t, j);
    if (t == 6) c.colsse[(size_t)uy * stride + x] = sse;
  }
}

// Forward row pass, which also leaves the cost terms of the row for blocks
// that choose by cost. Elements: unit columns ux by sample rows y of the
// padded plane.
AV1C_HD void ik_luma_fwd_row(const InterCtx& c, int ux, int y) {
  const int stride = c.stride[0], qy = av1c_min(y >> 3, c.h8 - 1);
  for (int t = 3; t <= 6; t++) {
    const int s = 1 << (t - 3);
    if (ux & (s - 1)) continue;
    const int oy = qy & ~(s - 1), i = y - oy * 8;
    const int use = ik_tx_use(c, t, ux, oy);
    if (i >= av1c_min(1 << t, 32) || !use) continue;
    const size_t at = (size_t)oy * 8 * stride + ux * 8;
    av1c_fwd_dct_row(c.ftmp[t - 3] + at, stride, c.fw[t - 3] + at, stride, t, i);
    if (use == 2)
      ik_cost_row(c, c.fw[t - 3] + at + (size_t)i * stride, t, i,
                  c.ftmp[t - 3] + at + (size_t)i * stride);
  }
}

// Cost of the transform block of side 1 << t that starts at unit (ux, uy),
// for blocks that choose by cost.
AV1C_HD void ik_tx_cost(const InterCtx& c, int t, int ux, int uy) {
  const int s = 1 << (t - 3), stride = c.stride[0];
  if (((ux | uy) & (s - 1)) || ik_tx_use(c, t, ux, uy) != 2) return;
  uint64_t sse = 0;
  if (t == 6)
    for (int j = 0; j < 64; j++) sse += c.colsse[(size_t)uy * stride + ux * 8 + j];
  c.txcost[((size_t)uy * c.w8 + ux) * 4 + (t - 3)] =
      ik_cost_sum(c, c.ftmp[t - 3] + (size_t)uy * 8 * stride + ux * 8, stride, t, sse);
}

// Chooses the luma transform size of the block whose first unit is (ux, uy);
// other units are ignored.
AV1C_HD void ik_tx_decide(const InterCtx& c, int ux, int uy) {
  if (!ik_is_origin(c, ux, uy)) return;
  const int bl = c.blk[(size_t)uy * c.w8 + ux], n8 = 1 << (bl - 3);
  const int ex = av1c_min(ux + n8, c.w8), ey = av1c_min(uy + n8, c.h8);
  int t = ik_tx_fixed(c, ux, uy);
  if (t == 0) {
    int64_t best = 0;
    for (int cand = bl; cand >= bl - 2 && cand >= 3; cand--) {
      int64_t cost = c.rd_lambda * (cand == bl ? 2 : 10);  // split flags
      const int s = 1 << (cand - 3);
      for (int v = uy; v < ey; v += s)
        for (int u = ux; u < ex; u += s) cost += c.txcost[((size_t)v * c.w8 + u) * 4 + (cand - 3)];
      if (cand == bl || cost < best) {
        best = cost;
        t = cand;
      }
    }
  }
  for (int v = uy; v < ey; v++)
    for (int u = ux; u < ex; u++) c.tx[(size_t)v * c.w8 + u] = (uint8_t)t;
}

// Quantizes one row of a transform block. Elements as ik_luma_fwd_row.
AV1C_HD void ik_luma_quant_row(const InterCtx& c, int ux, int y) {
  const int stride = c.stride[0], qy = av1c_min(y >> 3, c.h8 - 1);
  const int t = c.tx[(size_t)qy * c.w8 + ux], s = 1 << (t - 3);
  if (ux & (s - 1)) return;
  const int oy = qy & ~(s - 1), i = y - oy * 8;
  if (i >= av1c_min(1 << t, 32)) return;
  const size_t at = (size_t)y * stride + ux * 8;
  c.ftmp[t - 3][at] = ik_quant_row(c, c.fw[t - 3] + at, c.coef[0] + at, t, i);
}

// End of block position of the transform block that starts at unit (ux, uy),
// if one does.
AV1C_HD void ik_luma_eob(const InterCtx& c, int ux, int uy) {
  const size_t u = (size_t)uy * c.w8 + ux;
  const int t = c.tx[u];
  if ((ux | uy) & ((1 << (t - 3)) - 1)) return;
  c.eob[0][u] = (uint16_t)ik_eob_max(c.ftmp[t - 3] + (size_t)uy * 8 * c.stride[0] + ux * 8,
                                     c.stride[0], t);
}
// Inverse row pass. Elements as ik_luma_fwd_row.
AV1C_HD void ik_luma_inv_row(const InterCtx& c, int ux, int y) {
  const int stride = c.stride[0], qy = av1c_min(y >> 3, c.h8 - 1);
  const int t = c.tx[(size_t)qy * c.w8 + ux], s = 1 << (t - 3);
  if (ux & (s - 1)) return;
  const int oy = qy & ~(s - 1), i = y - oy * 8;
  if (i >= (1 << t) || !c.eob[0][(size_t)oy * c.w8 + ux]) return;
  const size_t at = (size_t)oy * 8 * stride + ux * 8;
  av1c_inv_dct_row(c.fw[t - 3] + at, stride, c.ftmp[t - 3] + at, stride, t, i);
}

// Inverse column pass, which adds the residual to the prediction. Elements
// as ik_luma_fwd_col.
AV1C_HD void ik_luma_inv_col(const InterCtx& c, int x, int uy) {
  const int stride = c.stride[0], qx = av1c_min(x >> 3, c.w8 - 1);
  const int t = c.tx[(size_t)uy * c.w8 + qx], s = 1 << (t - 3);
  if (uy & (s - 1)) return;
  const int ox = qx & ~(s - 1), j = x - ox * 8;
  if (j >= (1 << t) || !c.eob[0][(size_t)uy * c.w8 + ox]) return;
  const size_t at = (size_t)uy * 8 * stride + ox * 8;
  av1c_inv_dct_col_add(c.ftmp[t - 3] + at, stride, t, j, c.rec[0] + at, stride);
}

// ---- chroma transform ---------------------------------------------------------------
//
// The chroma of a block is one transform block per plane, of half its side.
// A chroma unit is 4x4 samples.

// Elements: sample columns x of the padded chroma planes by unit rows uy.
AV1C_HD void ik_chroma_fwd_col(const InterCtx& c, int x, int uy) {
  const int qx = av1c_min(x >> 2, c.w8 - 1);
  const int bl = c.blk[(size_t)uy * c.w8 + qx], s = 1 << (bl - 3);
  if (uy & (s - 1)) return;
  const int ox = qx & ~(s - 1), j = x - ox * 4;
  if (j >= (1 << (bl - 1))) return;
  for (int pl = 1; pl < 3; pl++) {
    const size_t at = (size_t)uy * 4 * c.stride[pl] + ox * 4;
    av1c_fwd_dct_col(c.src[pl] + at, c.rec[pl] + at, c.stride[pl], c.ctmp[pl - 1] + at,
                     c.stride[pl], bl - 1, j);
  }
}

// Elements: unit columns ux by sample rows y of the padded chroma planes.
AV1C_HD void ik_chroma_fwd_row(const InterCtx& c, int ux, int y) {
  const int qy = av1c_min(y >> 2, c.h8 - 1);
  const int bl = c.blk[(size_t)qy * c.w8 + ux], s = 1 << (bl - 3);
  if (ux & (s - 1)) return;
  const int oy = qy & ~(s - 1), i = y - oy * 4;
  if (i >= (1 << (bl - 1))) return;
  for (int pl = 1; pl < 3; pl++) {
    const size_t at = (size_t)oy * 4 * c.stride[pl] + ux * 4;
    av1c_fwd_dct_row(c.ctmp[pl - 1] + at, c.stride[pl], c.cw[pl - 1] + at, c.stride[pl], bl - 1, i);
  }
}

// Quantizes one row of a transform block. Elements as ik_chroma_fwd_row.
AV1C_HD void ik_chroma_quant_row(const InterCtx& c, int ux, int y) {
  const int qy = av1c_min(y >> 2, c.h8 - 1);
  const int bl = c.blk[(size_t)qy * c.w8 + ux], s = 1 << (bl - 3);
  if (ux & (s - 1)) return;
  const int oy = qy & ~(s - 1), i = y - oy * 4;
  if (i >= (1 << (bl - 1))) return;
  for (int pl = 1; pl < 3; pl++) {
    const size_t at = (size_t)y * c.stride[pl] + ux * 4;
    c.ctmp[pl - 1][at] = ik_quant_row(c, c.cw[pl - 1] + at, c.coef[pl] + at, bl - 1, i);
  }
}

// End of block positions of the chroma of the block whose first unit is
// (ux, uy); other units are ignored.
AV1C_HD void ik_chroma_eob(const InterCtx& c, int ux, int uy) {
  if (!ik_is_origin(c, ux, uy)) return;
  const size_t u = (size_t)uy * c.w8 + ux;
  for (int pl = 1; pl < 3; pl++)
    c.eob[pl][u] = (uint16_t)ik_eob_max(c.ctmp[pl - 1] + (size_t)uy * 4 * c.stride[pl] + ux * 4,
                                        c.stride[pl], c.blk[u] - 1);
}
// Elements as ik_chroma_fwd_row.
AV1C_HD void ik_chroma_inv_row(const InterCtx& c, int ux, int y) {
  const int qy = av1c_min(y >> 2, c.h8 - 1);
  const int bl = c.blk[(size_t)qy * c.w8 + ux], s = 1 << (bl - 3);
  if (ux & (s - 1)) return;
  const int oy = qy & ~(s - 1), i = y - oy * 4;
  if (i >= (1 << (bl - 1))) return;
  for (int pl = 1; pl < 3; pl++) {
    if (!c.eob[pl][(size_t)oy * c.w8 + ux]) continue;
    const size_t at = (size_t)oy * 4 * c.stride[pl] + ux * 4;
    av1c_inv_dct_row(c.cw[pl - 1] + at, c.stride[pl], c.ctmp[pl - 1] + at, c.stride[pl], bl - 1, i);
  }
}

// Elements as ik_chroma_fwd_col.
AV1C_HD void ik_chroma_inv_col(const InterCtx& c, int x, int uy) {
  const int qx = av1c_min(x >> 2, c.w8 - 1);
  const int bl = c.blk[(size_t)uy * c.w8 + qx], s = 1 << (bl - 3);
  if (uy & (s - 1)) return;
  const int ox = qx & ~(s - 1), j = x - ox * 4;
  if (j >= (1 << (bl - 1))) return;
  for (int pl = 1; pl < 3; pl++) {
    if (!c.eob[pl][(size_t)uy * c.w8 + ox]) continue;
    const size_t at = (size_t)uy * 4 * c.stride[pl] + ox * 4;
    av1c_inv_dct_col_add(c.ctmp[pl - 1] + at, c.stride[pl], bl - 1, j, c.rec[pl] + at,
                         c.stride[pl]);
  }
}
// ---- deblocking ---------------------------------------------------------------------

// Transform size the deblocking filter sees in the block whose first unit is
// (ux, uy); other units are ignored. A block without residual is coded as
// skipped, and then only its outline is filtered.
AV1C_HD void ik_lf_map(const InterCtx& c, int ux, int uy) {
  if (!ik_is_origin(c, ux, uy)) return;
  const size_t u = (size_t)uy * c.w8 + ux;
  const int bl = c.blk[u], n8 = 1 << (bl - 3), t = c.tx[u], s = 1 << (t - 3);
  const int ex = av1c_min(ux + n8, c.w8), ey = av1c_min(uy + n8, c.h8);
  int any = c.eob[1][u] | c.eob[2][u];
  for (int v = uy; v < ey; v += s)
    for (int x = ux; x < ex; x += s) any |= c.eob[0][(size_t)v * c.w8 + x];
  for (int v = uy; v < ey; v++)
    for (int x = ux; x < ex; x++) c.lft[(size_t)v * c.w8 + x] = (uint8_t)(any ? t : bl);
}

// Filters the edges on the left (pass 0) or top (pass 1) side of a unit.
AV1C_HD void ik_lf_edge(const InterCtx& c, int pass, int ux, int uy) {
  LoopFilter f;
  for (int pl = 0; pl < 3; pl++) {
    f.plane[pl] = c.rec[pl];
    f.stride[pl] = c.stride[pl];
  }
  f.width = c.width;
  f.height = c.height;
  f.w8 = c.w8;
  f.h8 = c.h8;
  f.blk = c.blk;
  f.tx = c.lft;
  for (int i = 0; i < 4; i++) f.lim[i] = c.lf[i];
  lf_unit(f, pass, ux, uy);
}

// ---- the steps of a frame ---------------------------------------------------------

struct IkDownsample {
  int k;
  AV1C_HD void operator()(const InterCtx& c, int x, int y) const {
    const IkLevel& A = c.lv[k - 1];
    const IkLevel& B = c.lv[k];
    const size_t at = (size_t)y * B.stride + x;
    const_cast<uint8_t*>(B.cur)[at] = ik_downsample(A.cur, A.stride, A.w, A.h, x, y);
    const_cast<uint8_t*>(B.ref)[at] = ik_downsample(A.ref, A.stride, A.w, A.h, x, y);
  }
};
#define IK_STEP(name, call)                                               \
  struct name {                                                           \
    AV1C_HD void operator()(const InterCtx& c, int x, int y) const { call; } \
  }
#define IK_STEP1(name, arg, call)                                         \
  struct name {                                                           \
    int arg;                                                              \
    AV1C_HD void operator()(const InterCtx& c, int x, int y) const { call; } \
  }
IK_STEP(IkSearchTopCand, ik_search_top_cand(c, x, y));
IK_STEP(IkSearchTopPick, ik_search_top_pick(c, x, y));
IK_STEP(IkWideCand, ik_wide_cand(c, x, y));
IK_STEP(IkWidePick, ik_wide_pick(c, x, y));
IK_STEP1(IkSearch, k, ik_search(c, k, x, y));
IK_STEP(IkSpreadSearch, ik_spread_search(c, x, y));
IK_STEP(IkMerge0, ik_merge0(c, x, y));
IK_STEP1(IkMergeBegin, k, ik_merge_begin(c, k, x, y));
IK_STEP1(IkMergePiece1, k, ik_merge_piece1(c, k, x, y));
IK_STEP1(IkMergePick, k, ik_merge_pick(c, k, x, y));
IK_STEP1(IkMergePiece2, k, ik_merge_piece2(c, k, x, y));
IK_STEP1(IkMergeReduce, k, ik_merge_reduce(c, k, x, y));
IK_STEP(IkResolve, ik_resolve(c, x, y));
IK_STEP1(IkRefinePiece, step, ik_refine_piece(c, x, y, step));
IK_STEP1(IkRefineReduce, step, ik_refine_reduce(c, x, y, step));
IK_STEP(IkSpread, ik_spread(c, x, y));
IK_STEP1(IkSharePiece, pass, ik_share_piece(c, x, y, pass));
IK_STEP1(IkShareReduce, pass, ik_share_reduce(c, x, y, pass));
IK_STEP(IkPredict, ik_predict_unit(c, x, y));
IK_STEP(IkLumaFwdCol, ik_luma_fwd_col(c, x, y));
IK_STEP(IkLumaFwdRow, ik_luma_fwd_row(c, x, y));
IK_STEP(IkTxCost, ik_tx_cost(c, 3 + (x & 3), x >> 2, y));
IK_STEP(IkTxDecide, ik_tx_decide(c, x, y));
IK_STEP(IkLumaQuantRow, ik_luma_quant_row(c, x, y));
IK_STEP(IkLumaEob, ik_luma_eob(c, x, y));
IK_STEP(IkLumaInvRow, ik_luma_inv_row(c, x, y));
IK_STEP(IkLumaInvCol, ik_luma_inv_col(c, x, y));
IK_STEP(IkChromaFwdCol, ik_chroma_fwd_col(c, x, y));
IK_STEP(IkChromaFwdRow, ik_chroma_fwd_row(c, x, y));
IK_STEP(IkChromaQuantRow, ik_chroma_quant_row(c, x, y));
IK_STEP(IkChromaEob, ik_chroma_eob(c, x, y));
IK_STEP(IkChromaInvRow, ik_chroma_inv_row(c, x, y));
IK_STEP(IkChromaInvCol, ik_chroma_inv_col(c, x, y));
IK_STEP(IkLfMap, ik_lf_map(c, x, y));
IK_STEP1(IkLfEdge, pass, ik_lf_edge(c, pass, x, y));
#undef IK_STEP
#undef IK_STEP1

enum {
  IK_PHASE_PYRAMID, IK_PHASE_SEARCH, IK_PHASE_MERGE, IK_PHASE_REFINE, IK_PHASE_SHARE,
  IK_PHASE_PREDICT, IK_PHASE_TX_CHOICE, IK_PHASE_LUMA, IK_PHASE_CHROMA, IK_PHASE_DEBLOCK, IK_PHASES
};

// Runs the steps of a frame in order. run(step, w, h) must call
// step(c, x, y) for every x < w and y < h, in any order or in parallel;
// run.copy(dst, src, bytes) copies between buffers of c; run.phase(i) marks
// the end of a group of steps. Without `decide` the block sizes and vectors in c are kept.
template <class Run>
void ik_frame(const InterCtx& c, int share_passes, bool decide, Run& run) {
  const int lw = c.pw8 * 8, lh = c.ph8 * 8;  // padded luma plane; chroma is half
  const size_t field_bytes = (size_t)c.w8 * c.h8 * 2 * sizeof(int16_t);
  if (decide) {
    for (int k = 1; k < c.nlev; k++) run(IkDownsample{k}, c.lv[k].w, c.lv[k].h);
    run.phase(IK_PHASE_PYRAMID);
    const IkLevel& top = c.lv[c.nlev - 1];
    const int W = 2 * c.top_range + 1;
    run(IkSearchTopCand{}, top.nbx * W, top.nby * W);
    run(IkSearchTopPick{}, top.nbx, top.nby);
    for (int k = c.nlev - 2; k >= 0; k--) {
      if (c.wide_range && k == c.nlev - 2) {
        run(IkWideCand{}, c.lv[k].nbx * (2 * c.wide_range + 1), c.lv[k].nby);
        run(IkWidePick{}, c.lv[k].nbx, c.lv[k].nby);
      } else {
        run(IkSearch{k}, c.lv[k].nbx, c.lv[k].nby);
      }
    }
    for (int pass = 0; pass < c.spread_passes; pass++) {
      run.copy(c.field[0], c.lv[0].mv, field_bytes);
      run(IkSpreadSearch{}, c.lv[0].nbx, c.lv[0].nby);
    }
    run.phase(IK_PHASE_SEARCH);
    run(IkMerge0{}, c.nbx[0], c.nby[0]);
    for (int k = 1; k < 4; k++) {
      run(IkMergeBegin{k}, c.nbx[k], c.nby[k]);
      run(IkMergePiece1{k}, c.w8, c.h8);
      run(IkMergePick{k}, c.nbx[k], c.nby[k]);
      run(IkMergePiece2{k}, c.w8, c.h8);
      run(IkMergeReduce{k}, c.nbx[k], c.nby[k]);
    }
    run(IkResolve{}, c.w8, c.h8);
    run.phase(IK_PHASE_MERGE);
    for (int step = 4; step >= 2; step >>= 1) {
      run(IkRefinePiece{step}, c.w8, c.h8);
      run(IkRefineReduce{step}, c.w8, c.h8);
    }
    run(IkSpread{}, c.w8, c.h8);
    run.phase(IK_PHASE_REFINE);
    for (int pass = 0; pass < share_passes; pass++) {
      run.copy(c.field[pass & 1], c.mv, field_bytes);
      run(IkSharePiece{pass}, c.w8, c.h8);
      run(IkShareReduce{pass}, c.w8, c.h8);
      run(IkSpread{}, c.w8, c.h8);
    }
    run.phase(IK_PHASE_SHARE);
  }
  run(IkPredict{}, c.pw8, c.ph8);
  run.phase(IK_PHASE_PREDICT);
  run(IkLumaFwdCol{}, lw, c.h8);
  run(IkLumaFwdRow{}, c.w8, lh);
  run(IkTxCost{}, c.w8 * 4, c.h8);
  run(IkTxDecide{}, c.w8, c.h8);
  run.phase(IK_PHASE_TX_CHOICE);
  run(IkLumaQuantRow{}, c.w8, lh);
  run(IkLumaEob{}, c.w8, c.h8);
  run(IkLumaInvRow{}, c.w8, lh);
  run(IkLumaInvCol{}, lw, c.h8);
  run.phase(IK_PHASE_LUMA);
  run(IkChromaFwdCol{}, lw / 2, c.h8);
  run(IkChromaFwdRow{}, c.w8, lh / 2);
  run(IkChromaQuantRow{}, c.w8, lh / 2);
  run(IkChromaEob{}, c.w8, c.h8);
  run(IkChromaInvRow{}, c.w8, lh / 2);
  run(IkChromaInvCol{}, lw / 2, c.h8);
  run.phase(IK_PHASE_CHROMA);
  if (c.lf[0].level | c.lf[1].level) {
    // All vertical edges, then all horizontal ones.
    run(IkLfMap{}, c.w8, c.h8);
    run(IkLfEdge{0}, c.w8, c.h8);
    run(IkLfEdge{1}, c.w8, c.h8);
  }
  run.phase(IK_PHASE_DEBLOCK);
}

}  // namespace av1c