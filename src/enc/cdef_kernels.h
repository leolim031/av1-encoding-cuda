// The constrained directional enhancement filter (CDEF process, section 7.15
// of the AV1 specification) for 8-bit 4:2:0 frames, as steps of the pixel
// stage. inter_kernels.h includes this file after it has defined InterCtx and
// the word loads; key frames run the same functions on the CPU.
//
// The filter reads the deblocked frame (c.rec) and writes another one
// (c.cdef), so the units of a step do not depend on each other. A unit is the
// 8x8 luma block the process works on with its 4x4 block of each chroma plane.
#pragma once

namespace av1c {

// The tables of the specification as constants that device code can use (it
// cannot read an array of the host).
template <int I>
struct CdefDiv {
  enum : int { v = spec::Div_Table[I] };
};
template <int D, int K>  // tap K (0, 1) of direction D mod 8: row and column offset
struct CdefTap {
  enum : int { dy = spec::Cdef_Directions[D & 7][K][0], dx = spec::Cdef_Directions[D & 7][K][1] };
};
template <int S, int K>  // weight of tap K when bit 0 of the primary strength is S
struct CdefWeight {
  enum : int { pri = spec::Cdef_Pri_Taps[S][K], sec = spec::Cdef_Sec_Taps[S][K] };
};
// 4:2:0: chroma is filtered along the direction of luma.
static_assert(spec::Cdef_Uv_Dir[1][1][0] == 0 && spec::Cdef_Uv_Dir[1][1][1] == 1 &&
                  spec::Cdef_Uv_Dir[1][1][2] == 2 && spec::Cdef_Uv_Dir[1][1][3] == 3 &&
                  spec::Cdef_Uv_Dir[1][1][4] == 4 && spec::Cdef_Uv_Dir[1][1][5] == 5 &&
                  spec::Cdef_Uv_Dir[1][1][6] == 6 && spec::Cdef_Uv_Dir[1][1][7] == 7,
              "Cdef_Uv_Dir");

AV1C_HD int cdef_div(int i) {
  switch (i) {
    case 1: return CdefDiv<1>::v;
    case 2: return CdefDiv<2>::v;
    case 3: return CdefDiv<3>::v;
    case 4: return CdefDiv<4>::v;
    case 5: return CdefDiv<5>::v;
    case 6: return CdefDiv<6>::v;
    case 7: return CdefDiv<7>::v;
    case 8: return CdefDiv<8>::v;
    default: return CdefDiv<0>::v;
  }
}

// The samples the filter of an N x N block (8 luma, 4 chroma) may read: the
// block and two more samples on every side. A sample is available when it is
// inside the frame in units of 4x4 luma samples (is_inside_filter_region),
// which may be more than the visible picture.
template <int N>
struct CdefWin {
  IkRun row[N + 4];  // row r is sample row y0 - 2 + r; byte q is column x0 - 2 + q
  IkRun cols;        // 255 in the bytes of the columns that are available
  uint32_t rows;     // bit r: row r is available
  bool inside;       // every sample is available
};

// Loads the window of the block at (x0, y0) of a plane of W x H available
// samples.
template <int N>
AV1C_HD void cdef_load(const uint8_t* plane, int stride, int W, int H, int x0, int y0,
                       CdefWin<N>& w) {
  const int xs = av1c_max(x0 - 2, 0), xe = av1c_min(x0 + N + 2, W);
  const bool cut = xs != x0 - 2;  // the block is at the left edge
  w.rows = 0;
  IK_UNROLL
  for (int r = 0; r < N + 4; r++) {
    const int y = y0 - 2 + r;
    IkRun v;
    v.lo = v.hi = 0;
    if (y >= 0 && y < H) {
      v = ik_run(plane + (size_t)y * stride + xs, xe - xs);
      if (cut) {
        v.hi = (v.hi << 16) | (v.lo >> 48);
        v.lo <<= 16;
      }
      w.rows |= 1u << r;
    }
    w.row[r] = v;
  }
  w.cols.lo = w.cols.hi = 0;
  IK_UNROLL
  for (int q = 0; q < N + 4; q++) {
    const int x = x0 - 2 + q;
    if (x < 0 || x >= W) continue;
    if (q < 8) w.cols.lo |= (uint64_t)255 << (8 * q);
    else w.cols.hi |= (uint64_t)255 << (8 * (q - 8));
  }
  w.inside = x0 >= 2 && y0 >= 2 && x0 + N + 2 <= W && y0 + N + 2 <= H;
}

// Eight bytes of a run from byte q (0 to 4) on.
AV1C_HD uint64_t cdef_bytes(const IkRun& r, int q) {
  return q ? (r.lo >> (8 * q)) | (r.hi << (64 - 8 * q)) : r.lo;
}

// The samples of row r of the window from column q on: one tap of the block
// row whose samples are X. A sample that is not available takes no part in
// the filter, which is what a tap equal to the sample it filters comes to:
// no difference, and no effect on the range the result is clipped to.
template <int N>
AV1C_HD uint64_t cdef_tap(const CdefWin<N>& w, uint64_t X, int r, int q) {
  const uint64_t t = cdef_bytes(w.row[r], q);
  if (w.inside) return t;
  const uint64_t m = (w.rows >> r) & 1 ? cdef_bytes(w.cols, q) : 0;
  return (t & m) | (X & ~m);
}

// constrain() of the specification; shift is its dampingAdj. A threshold of 0
// gives 0 for any shift.
AV1C_HD int cdef_constrain(int diff, int threshold, int shift) {
  const int a = av1c_abs(diff);
  const int v = av1c_min(a, av1c_max(0, threshold - (a >> shift)));
  return diff < 0 ? -v : v;
}

// For tap K (0, 1) on side S (1, -1) of the sample: the samples it reads for
// the block row i whose samples are X, for each of the eight directions.
template <int N, int K, int S>
AV1C_HD void cdef_tap_words(const CdefWin<N>& w, uint64_t X, int i, uint64_t* P) {
  P[0] = cdef_tap(w, X, i + 2 + S * CdefTap<0, K>::dy, 2 + S * CdefTap<0, K>::dx);
  P[1] = cdef_tap(w, X, i + 2 + S * CdefTap<1, K>::dy, 2 + S * CdefTap<1, K>::dx);
  P[2] = cdef_tap(w, X, i + 2 + S * CdefTap<2, K>::dy, 2 + S * CdefTap<2, K>::dx);
  P[3] = cdef_tap(w, X, i + 2 + S * CdefTap<3, K>::dy, 2 + S * CdefTap<3, K>::dx);
  P[4] = cdef_tap(w, X, i + 2 + S * CdefTap<4, K>::dy, 2 + S * CdefTap<4, K>::dx);
  P[5] = cdef_tap(w, X, i + 2 + S * CdefTap<5, K>::dy, 2 + S * CdefTap<5, K>::dx);
  P[6] = cdef_tap(w, X, i + 2 + S * CdefTap<6, K>::dy, 2 + S * CdefTap<6, K>::dx);
  P[7] = cdef_tap(w, X, i + 2 + S * CdefTap<7, K>::dy, 2 + S * CdefTap<7, K>::dx);
}

// P[d] for d in 0 to 7. The direction differs from block to block: choosing
// by arithmetic keeps the threads of a device in step, which branching on the
// direction or indexing an array with it would not.
AV1C_HD uint64_t cdef_pick8(const uint64_t* P, int d) {
  const uint64_t a = d & 1 ? P[1] : P[0], b = d & 1 ? P[3] : P[2];
  const uint64_t c = d & 1 ? P[5] : P[4], e = d & 1 ? P[7] : P[6];
  const uint64_t f = d & 2 ? b : a, g = d & 2 ? e : c;
  return d & 4 ? g : f;
}

// One tap of the filter of the sample x at bit `at` of its row: adds its
// part to sum and widens the range [lo, hi] the result is clipped to.
AV1C_HD void cdef_add(uint64_t T, int at, int x, int weight, int strength, int shift, int& sum,
                      int& lo, int& hi) {
  const int p = (int)(T >> at) & 255;
  sum += weight * cdef_constrain(p - x, strength, shift);
  lo = av1c_min(lo, p);
  hi = av1c_max(hi, p);
}

// The CDEF filter process for one block along direction dir: out[i] receives
// row i, sample j in byte j.
template <int N>
AV1C_HD void cdef_filter(const CdefWin<N>& w, int dir, int pri, int sec, int damping, uint64_t* out) {
  const int odd = pri & 1;
  const int pw0 = odd ? (int)CdefWeight<1, 0>::pri : (int)CdefWeight<0, 0>::pri;
  const int pw1 = odd ? (int)CdefWeight<1, 1>::pri : (int)CdefWeight<0, 1>::pri;
  const int sw0 = odd ? (int)CdefWeight<1, 0>::sec : (int)CdefWeight<0, 0>::sec;
  const int sw1 = odd ? (int)CdefWeight<1, 1>::sec : (int)CdefWeight<0, 1>::sec;
  const int pshift = pri ? av1c_max(0, damping - (ik_bit_length((uint32_t)pri) - 1)) : 0;
  const int sshift = sec ? av1c_max(0, damping - (ik_bit_length((uint32_t)sec) - 1)) : 0;
  const int da = (dir + 2) & 7, db = (dir + 6) & 7;  // the directions of the secondary taps
  IK_UNROLL
  for (int i = 0; i < N; i++) {
    const uint64_t X = cdef_bytes(w.row[i + 2], 2);
    // The taps: 0-3 primary (tap 0 on both sides of the sample, then tap 1),
    // 4-11 secondary (tap 0 of the directions two steps away, then tap 1).
    uint64_t T[12], P[8];
    cdef_tap_words<N, 0, 1>(w, X, i, P);
    T[0] = cdef_pick8(P, dir), T[4] = cdef_pick8(P, da), T[6] = cdef_pick8(P, db);
    cdef_tap_words<N, 0, -1>(w, X, i, P);
    T[1] = cdef_pick8(P, dir), T[5] = cdef_pick8(P, da), T[7] = cdef_pick8(P, db);
    cdef_tap_words<N, 1, 1>(w, X, i, P);
    T[2] = cdef_pick8(P, dir), T[8] = cdef_pick8(P, da), T[10] = cdef_pick8(P, db);
    cdef_tap_words<N, 1, -1>(w, X, i, P);
    T[3] = cdef_pick8(P, dir), T[9] = cdef_pick8(P, da), T[11] = cdef_pick8(P, db);
    uint64_t o = 0;
    for (int j = 0; j < N; j++) {
      const int at = 8 * j;
      const int x = (int)(X >> at) & 255;
      int sum = 0, lo = x, hi = x;
      if (pri) {
        cdef_add(T[0], at, x, pw0, pri, pshift, sum, lo, hi);
        cdef_add(T[1], at, x, pw0, pri, pshift, sum, lo, hi);
        cdef_add(T[2], at, x, pw1, pri, pshift, sum, lo, hi);
        cdef_add(T[3], at, x, pw1, pri, pshift, sum, lo, hi);
      }
      if (sec) {
        cdef_add(T[4], at, x, sw0, sec, sshift, sum, lo, hi);
        cdef_add(T[5], at, x, sw0, sec, sshift, sum, lo, hi);
        cdef_add(T[6], at, x, sw0, sec, sshift, sum, lo, hi);
        cdef_add(T[7], at, x, sw0, sec, sshift, sum, lo, hi);
        cdef_add(T[8], at, x, sw1, sec, sshift, sum, lo, hi);
        cdef_add(T[9], at, x, sw1, sec, sshift, sum, lo, hi);
        cdef_add(T[10], at, x, sw1, sec, sshift, sum, lo, hi);
        cdef_add(T[11], at, x, sw1, sec, sshift, sum, lo, hi);
      }
      const int y = av1c_clamp(x + ((8 + sum - (sum < 0)) >> 4), lo, hi);
      o |= (uint64_t)y << at;
    }
    out[i] = o;
  }
}

// One of the odd directions of the CDEF direction process: p is its partial sums.
AV1C_HD int cdef_cost_odd(const int* p) {
  int cost = 0;
  IK_UNROLL
  for (int j = 0; j < 5; j++) cost += p[3 + j] * p[3 + j];
  cost *= cdef_div(8);
  IK_UNROLL
  for (int j = 0; j < 3; j++) cost += (p[j] * p[j] + p[10 - j] * p[10 - j]) * cdef_div(2 * j + 2);
  return cost;
}

// The CDEF direction process for an 8x8 luma block whose rows are px (sample
// j of a row in byte j). Returns the direction and sets *var to the variance.
AV1C_HD int cdef_direction(const uint64_t* px, int* var) {
  int partial[8][15];
  IK_UNROLL
  for (int i = 0; i < 8; i++) {
    IK_UNROLL
    for (int j = 0; j < 15; j++) partial[i][j] = 0;
  }
  IK_UNROLL
  for (int i = 0; i < 8; i++) {
    IK_UNROLL
    for (int j = 0; j < 8; j++) {
      const int x = ((int)(px[i] >> (8 * j)) & 255) - 128;
      partial[0][i + j] += x;
      partial[1][i + j / 2] += x;
      partial[2][i] += x;
      partial[3][3 + i - j / 2] += x;
      partial[4][7 + i - j] += x;
      partial[5][3 - i / 2 + j] += x;
      partial[6][j] += x;
      partial[7][i / 2 + j] += x;
    }
  }
  int cost[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  IK_UNROLL
  for (int i = 0; i < 8; i++) {
    cost[2] += partial[2][i] * partial[2][i];
    cost[6] += partial[6][i] * partial[6][i];
  }
  cost[2] *= cdef_div(8);
  cost[6] *= cdef_div(8);
  IK_UNROLL
  for (int i = 0; i < 7; i++) {
    cost[0] += (partial[0][i] * partial[0][i] + partial[0][14 - i] * partial[0][14 - i]) * cdef_div(i + 1);
    cost[4] += (partial[4][i] * partial[4][i] + partial[4][14 - i] * partial[4][14 - i]) * cdef_div(i + 1);
  }
  cost[0] += partial[0][7] * partial[0][7] * cdef_div(8);
  cost[4] += partial[4][7] * partial[4][7] * cdef_div(8);
  cost[1] = cdef_cost_odd(partial[1]);
  cost[3] = cdef_cost_odd(partial[3]);
  cost[5] = cdef_cost_odd(partial[5]);
  cost[7] = cdef_cost_odd(partial[7]);
  int best = 0, dir = 0;
  IK_UNROLL
  for (int i = 0; i < 8; i++)
    if (cost[i] > best) {
      best = cost[i];
      dir = i;
    }
  int across = 0;  // the cost of the direction at a right angle
  IK_UNROLL
  for (int i = 0; i < 8; i++)
    if (i == ((dir + 4) & 7)) across = cost[i];
  *var = (best - across) >> 10;
  return dir;
}

// The primary strength of luma for a block of variance var.
AV1C_HD int cdef_luma_pri(int y_pri, int var) {
  const int vs = (var >> 6) ? av1c_min(ik_bit_length((uint32_t)(var >> 6)) - 1, 12) : 0;
  return var ? (y_pri * (4 + vs) + 8) >> 4 : 0;
}

// The CDEF block process for unit (ux, uy) with the strengths s (primary and
// secondary of luma, then of chroma); a skipped unit is not filtered. y[i]
// receives row i of the luma block, u[i] and v[i] row i of the chroma blocks,
// sample j in byte j (the first 4 bytes for chroma).
AV1C_HD void ik_cdef_rows(const InterCtx& c, int ux, int uy, const uint8_t* s, bool skip,
                          uint64_t* y, uint64_t* u, uint64_t* v) {
  const int y_pri = skip ? 0 : s[0], y_sec = skip ? 0 : s[1];
  const int uv_pri = skip ? 0 : s[2], uv_sec = skip ? 0 : s[3];
  int dir = 0, var = 0;
  if (y_pri | y_sec | uv_pri) {
    CdefWin<8> w;
    cdef_load(c.rec[0], c.stride[0], c.w8 * 8, c.h8 * 8, ux * 8, uy * 8, w);
    IK_UNROLL
    for (int i = 0; i < 8; i++) y[i] = cdef_bytes(w.row[i + 2], 2);
    if (y_pri | uv_pri) dir = cdef_direction(y, &var);
    if (y_pri | y_sec)
      cdef_filter(w, y_pri ? dir : 0, cdef_luma_pri(y_pri, var), y_sec, c.cdef_damping, y);
  } else {
    IK_UNROLL
    for (int i = 0; i < 8; i++)
      y[i] = ik_run(c.rec[0] + (size_t)(uy * 8 + i) * c.stride[0] + ux * 8, 8).lo;
  }
  for (int pl = 1; pl < 3; pl++) {
    uint64_t* out = pl == 1 ? u : v;
    if (uv_pri | uv_sec) {
      CdefWin<4> w;
      cdef_load(c.rec[pl], c.stride[pl], c.w8 * 4, c.h8 * 4, ux * 4, uy * 4, w);
      cdef_filter(w, uv_pri ? dir : 0, uv_pri, uv_sec, c.cdef_damping - 1, out);
    } else {
      IK_UNROLL
      for (int i = 0; i < 4; i++)
        out[i] = ik_run(c.rec[pl] + (size_t)(uy * 4 + i) * c.stride[pl] + ux * 4, 4).lo;
    }
  }
}

// Whether the block whose first unit is (ux, uy) is coded as skipped (it has
// no residual), for each of its units; other units are ignored.
AV1C_HD void ik_cdef_map(const InterCtx& c, int ux, int uy) {
  if (!ik_is_origin(c, ux, uy)) return;
  const size_t u = (size_t)uy * c.w8 + ux;
  const int bl = c.blk[u], n8 = 1 << (bl - 3), t = c.tx[u], s = 1 << (t - 3);
  const int ex = av1c_min(ux + n8, c.w8), ey = av1c_min(uy + n8, c.h8);
  int any = c.eob[1][u] | c.eob[2][u];
  for (int v = uy; v < ey; v += s)
    for (int x = ux; x < ex; x += s) any |= c.eob[0][(size_t)v * c.w8 + x];
  for (int v = uy; v < ey; v++)
    for (int x = ux; x < ex; x++) c.cdef_skip[(size_t)v * c.w8 + x] = (uint8_t)(any == 0);
}

// The strength set of unit (ux, uy): that of its superblock.
AV1C_HD int ik_cdef_set(const InterCtx& c, int ux, int uy) {
  return c.cdef_bits ? c.cdef_idx[(size_t)(uy >> 3) * (c.pw8 >> 3) + (ux >> 3)] : 0;
}

// Filters unit (ux, uy) into c.cdef.
AV1C_HD void ik_cdef_apply(const InterCtx& c, int ux, int uy) {
  uint64_t y[8], u[4], v[4];
  ik_cdef_rows(c, ux, uy, c.cdef_str[ik_cdef_set(c, ux, uy)],
               c.cdef_skip[(size_t)uy * c.w8 + ux] != 0, y, u, v);
  IK_UNROLL
  for (int i = 0; i < 8; i++)
    ik_put(c.cdef[0] + (size_t)(uy * 8 + i) * c.stride[0] + ux * 8, y[i], 8);
  IK_UNROLL
  for (int i = 0; i < 4; i++) {
    ik_put(c.cdef[1] + (size_t)(uy * 4 + i) * c.stride[1] + ux * 4, u[i], 4);
    ik_put(c.cdef[2] + (size_t)(uy * 4 + i) * c.stride[2] + ux * 4, v[i], 4);
  }
}

// Squared difference of the first n bytes of a and b.
AV1C_HD uint32_t cdef_sse(uint64_t a, uint64_t b, int n) {
  uint32_t s = 0;
  for (int j = 0; j < n; j++) {
    const int d = ((int)(a >> (8 * j)) & 255) - ((int)(b >> (8 * j)) & 255);
    s += (uint32_t)(d * d);
  }
  return s;
}

// Set k of the strength sets when no set before it has the same two strengths
// from `at` on (luma: 0, chroma: 2), else the first set that has them: the
// sets often share strengths, and a filter is the costly part of measuring.
AV1C_HD int cdef_first_set(const InterCtx& c, int k, int at) {
  int first = k;
  for (int j = k - 1; j >= 0; j--)
    if (c.cdef_str[j][at] == c.cdef_str[k][at] && c.cdef_str[j][at + 1] == c.cdef_str[k][at + 1]) first = j;
  return first;
}

// Every other unit, in the pattern of a chessboard, stands for its superblock
// when the strength sets are compared: element (ex, uy) of the measuring step
// is unit (2 * ex + (uy & 1), uy). That halves the work and costs nothing
// measurable in the rate (tests/bdsuite.py).
//
// Filters that unit with every strength set and leaves the squared error of
// its visible samples against the source in c.cdef_sse, one number per set;
// 0 for a skipped unit, which no set changes. The window and the direction
// of the unit are found once.
AV1C_HD void ik_cdef_measure(const InterCtx& c, int ex, int uy) {
  const int ux = 2 * ex + (uy & 1);
  if (ux >= c.w8) return;
  const size_t unit = (size_t)uy * c.w8 + ux;
  const int sets = 1 << c.cdef_bits;
  uint32_t sse[CDEF_MAX_SETS], part[CDEF_MAX_SETS];
  for (int k = 0; k < CDEF_MAX_SETS; k++) sse[k] = 0;
  if (!c.cdef_skip[unit]) {
    int dir = 0, var = 0;
    {
      CdefWin<8> w;
      cdef_load(c.rec[0], c.stride[0], c.w8 * 8, c.h8 * 8, ux * 8, uy * 8, w);
      uint64_t x[8], src[8];
      IK_UNROLL
      for (int i = 0; i < 8; i++) {
        x[i] = cdef_bytes(w.row[i + 2], 2);
        src[i] = ik_run(c.src[0] + (size_t)(uy * 8 + i) * c.stride[0] + ux * 8, 8).lo;
      }
      dir = cdef_direction(x, &var);
      const int lw = av1c_min(8, c.vis_w[0] - ux * 8), lh = av1c_min(8, c.vis_h[0] - uy * 8);
      for (int k = 0; k < sets; k++) {
        const int first = cdef_first_set(c, k, 0);
        if (first == k) {
          const int pri = c.cdef_str[k][0], sec = c.cdef_str[k][1];
          uint64_t y[8];
          if (pri | sec) cdef_filter(w, pri ? dir : 0, cdef_luma_pri(pri, var), sec, c.cdef_damping, y);
          uint32_t e = 0;
          for (int i = 0; i < lh; i++) e += cdef_sse(pri | sec ? y[i] : x[i], src[i], lw);
          part[k] = e;
        }
        sse[k] = part[first];
      }
    }
    const int cw = av1c_min(4, c.vis_w[1] - ux * 4), ch = av1c_min(4, c.vis_h[1] - uy * 4);
    for (int pl = 1; pl < 3; pl++) {
      CdefWin<4> w;
      cdef_load(c.rec[pl], c.stride[pl], c.w8 * 4, c.h8 * 4, ux * 4, uy * 4, w);
      uint64_t x[4], src[4];
      IK_UNROLL
      for (int i = 0; i < 4; i++) {
        x[i] = cdef_bytes(w.row[i + 2], 2);
        src[i] = ik_run(c.src[pl] + (size_t)(uy * 4 + i) * c.stride[pl] + ux * 4, 4).lo;
      }
      for (int k = 0; k < sets; k++) {
        const int first = cdef_first_set(c, k, 2);
        if (first == k) {
          const int pri = c.cdef_str[k][2], sec = c.cdef_str[k][3];
          uint64_t y[4];
          if (pri | sec) cdef_filter(w, pri ? dir : 0, pri, sec, c.cdef_damping - 1, y);
          uint32_t e = 0;
          for (int i = 0; i < ch; i++) e += cdef_sse(pri | sec ? y[i] : x[i], src[i], cw);
          part[k] = e;
        }
        sse[k] += part[first];
      }
    }
  }
  for (int k = 0; k < sets; k++) c.cdef_sse[unit * CDEF_MAX_SETS + k] = sse[k];
}

// Picks the strength set of superblock (sx, sy): the one with the smallest
// error over the units of it that were measured.
AV1C_HD void ik_cdef_pick(const InterCtx& c, int sx, int sy) {
  uint64_t best = ~(uint64_t)0;
  int set = 0;
  for (int k = 0; k < (1 << c.cdef_bits); k++) {
    uint64_t s = 0;
    for (int v = sy * 8; v < av1c_min(sy * 8 + 8, c.h8); v++)
      for (int u = sx * 8 + (v & 1); u < av1c_min(sx * 8 + 8, c.w8); u += 2)
        s += c.cdef_sse[((size_t)v * c.w8 + u) * CDEF_MAX_SETS + k];
    if (s < best) {
      best = s;
      set = k;
    }
  }
  c.cdef_idx[(size_t)sy * (c.pw8 >> 3) + sx] = (uint8_t)set;
}

}  // namespace av1c
