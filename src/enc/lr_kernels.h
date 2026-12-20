// Loop restoration (section 7.17 of the AV1 specification) for 8-bit 4:2:0
// frames, as steps of the pixel stage: the Wiener filter and the self-guided
// filter, and the search for the parameters of every restoration unit.
// inter_kernels.h includes this file after InterCtx and the steps of CDEF;
// key frames run the same functions on the CPU.
//
// The filter reads the CDEF output (c.cdef, or c.rec when CDEF does not
// filter) and, for the rows beyond the 64-row stripe of a block, the deblocked
// frame (c.rec); it writes c.lr_dst. An element of a step is a unit of the
// pixel stage, an 8x8 luma block (ux, uy) or its 4x4 block of a chroma plane:
// stripes and restoration units both start on rows that are multiples of 8
// in luma and of 4 in chroma, so an element lies in one of each.
//
// The search, per plane: every element sums what a least-squares fit needs
// (for each set of the self-guided filter and for the horizontal Wiener
// filter), every unit adds those of its elements and fits; then the vertical
// Wiener filter given the horizontal one, and the horizontal one again given
// the vertical one; then every element measures the
// error of no filter and of the two fitted ones, and one element per plane
// goes through the units in the order the tiles code them and chooses by
// error plus lr_lambda times the bits, also the type of the plane. All in
// integers, except the fits, which use doubles rounded the same way on both
// targets (no fused multiply-add).
#pragma once
#include <cmath>

namespace av1c {

// Per element and plane: 5 sums for each set of the self-guided filter, then
// 9 for a Wiener fit (3x3 matrix, upper half, and right-hand side).
enum : int { LR_W = 5 * LR_SGR_SETS, LR_PART = LR_W + 9 };
// Per unit: LR_PART sums of the first pass, the 9 of the second Wiener fit,
// the squared error of no filter, of the Wiener filter and of the self-guided one.
enum : int { LR_SUM_W2 = LR_PART, LR_SUM_SSE = LR_SUM_W2 + 9, LR_SUM = LR_SUM_SSE + 3 };

// ---- doubles that round alike on the host and the device ---------------------------

#ifdef __CUDA_ARCH__
__device__ inline double lr_mul(double a, double b) { return __dmul_rn(a, b); }
__device__ inline double lr_add(double a, double b) { return __dadd_rn(a, b); }
__device__ inline double lr_sub(double a, double b) { return __dsub_rn(a, b); }
__device__ inline double lr_div(double a, double b) { return __ddiv_rn(a, b); }
#else
inline double lr_mul(double a, double b) { return a * b; }
inline double lr_add(double a, double b) { return a + b; }
inline double lr_sub(double a, double b) { return a - b; }
inline double lr_div(double a, double b) { return a / b; }
#endif
// The nearest integer, at most lim away from 0.
AV1C_HD int lr_round(double v, int lim) {
  if (!(v > -lim)) return -lim;  // also NaN
  if (v > lim) return lim;
  return (int)floor(lr_add(v, 0.5));
}

// ---- the window of an element -------------------------------------------------------

// The samples the filters of an N x N block at (x0, y0) of a plane read: rows
// y0 - 3 to y0 + N + 2 and the same columns, as get_source_sample() gives them.
template <int N>
struct LrWin {
  uint8_t s[N + 6][N + 6];
};

AV1C_HD const uint8_t* lr_cdef_plane(const InterCtx& c, int pl) { return c.cdef_on ? c.cdef[pl] : c.rec[pl]; }

template <int N>
AV1C_HD void lr_load(const InterCtx& c, int pl, int ux, int uy, LrWin<N>& w) {
  const int sub = pl > 0, x0 = ux * N, y0 = uy * N;
  const int stripe = (uy * 8 + 8) >> 6;
  const int start = (stripe * 64 - 8) >> sub, end = start + (64 >> sub) - 1;  // StripeStartY, StripeEndY
  const int ex = c.vis_w[pl] - 1, ey = c.vis_h[pl] - 1;                       // PlaneEndX, PlaneEndY
  const uint8_t* cdef = lr_cdef_plane(c, pl);
  for (int i = 0; i < N + 6; i++) {
    int y = av1c_max(av1c_min(y0 - 3 + i, ey), 0);
    const uint8_t* plane = cdef;
    if (y < start) {
      y = av1c_max(start - 2, y);
      plane = c.rec[pl];
    } else if (y > end) {
      y = av1c_min(end + 2, y);
      plane = c.rec[pl];
    }
    const uint8_t* row = plane + (size_t)y * c.stride[pl];
    for (int j = 0; j < N + 6; j++) w.s[i][j] = row[av1c_max(av1c_min(x0 - 3 + j, ex), 0)];
  }
}

// The unit of plane pl that element (ux, uy) belongs to.
AV1C_HD int lr_unit_at(const InterCtx& c, int pl, int ux, int uy) {
  const int sub = pl > 0, log2 = c.lr_log2[pl];
  const int row = av1c_min(c.lr_rows[pl] - 1, ((uy * 8 + 8) >> sub) >> log2);
  const int col = av1c_min(c.lr_cols[pl] - 1, ((ux * 8) >> sub) >> log2);
  return row * c.lr_cols[pl] + col;
}

// ---- the Wiener filter ----------------------------------------------------------------

// The 7 taps of the Wiener coefficient process for the 3 coded ones.
AV1C_HD void lr_wiener_taps(const int8_t* coef, int* f) {
  f[3] = 128;
  for (int i = 0; i < 3; i++) {
    f[i] = f[6 - i] = coef[i];
    f[3] -= 2 * coef[i];
  }
}

// intermediate[r][j] of the Wiener filter process: row r of the window
// filtered horizontally at column j.
template <int N>
AV1C_HD int lr_wiener_h(const LrWin<N>& w, const int* hf, int r, int j) {
  int s = 0;
  for (int t = 0; t < 7; t++) s += hf[t] * w.s[r][j + t];
  return av1c_clamp((s + 4) >> 3, -2048, 6143);  // Round2(s, InterRound0), then the clip
}

// The Wiener filter process for the block: out[i * N + j].
template <int N>
AV1C_HD void lr_wiener(const LrWin<N>& w, const LrUnit& u, uint8_t* out) {
  int vf[7], hf[7];
  lr_wiener_taps(u.wiener[0], vf);
  lr_wiener_taps(u.wiener[1], hf);
  for (int j = 0; j < N; j++) {
    int col[N + 6];
    for (int r = 0; r < N + 6; r++) col[r] = lr_wiener_h(w, hf, r, j);
    for (int i = 0; i < N; i++) {
      int s = 0;
      for (int t = 0; t < 7; t++) s += vf[t] * col[i + t];
      out[i * N + j] = (uint8_t)av1c_clamp((s + 1024) >> 11, 0, 255);  // Round2(s, InterRound1)
    }
  }
}

// ---- the self-guided filter ------------------------------------------------------------

// Box sums of the window around the positions -1 to N of the block (index
// + 1), for the radii 1 and 2: b the samples, a their squares.
template <int N>
struct LrBox {
  int32_t a[2][N + 2][N + 2], b[2][N + 2][N + 2];
};

template <int N>
AV1C_HD void lr_box_sums(const LrWin<N>& w, LrBox<N>& x) {
  for (int i = 0; i < N + 2; i++)
    for (int j = 0; j < N + 2; j++)
      for (int r = 1; r <= 2; r++) {
        int a = 0, b = 0;
        for (int dy = -r; dy <= r; dy++)
          for (int dx = -r; dx <= r; dx++) {
            const int v = w.s[i + 2 + dy][j + 2 + dx];
            a += v * v;
            b += v;
          }
        x.a[r - 1][i][j] = a;
        x.b[r - 1][i][j] = b;
      }
}

// The box filter process of pass `pass` with radius r and eps: F[i * N + j],
// with SGRPROJ_RST_BITS more bits than a sample. u is the block of the CDEF
// frame, u[i * N + j].
template <int N>
AV1C_HD void lr_box_filter(const LrBox<N>& x, const uint8_t* u, int pass, int r, int eps, int32_t* F) {
  const int n = (2 * r + 1) * (2 * r + 1), n2e = n * n * eps;
  const int s = ((1 << SGRPROJ_MTABLE_BITS) + n2e / 2) / n2e;
  const int one_over_n = ((1 << SGRPROJ_RECIP_BITS) + n / 2) / n;
  int32_t A[N + 2][N + 2], B[N + 2][N + 2];
  for (int i = 0; i < N + 2; i++) {
    if (pass == 0 && (i & 1)) continue;  // position i - 1 is an even row: not used
    for (int j = 0; j < N + 2; j++) {
      const int a = x.a[r - 1][i][j], b = x.b[r - 1][i][j];
      const int64_t p = av1c_max(0, a * n - b * b);
      const int z = (int)((p * s + (1 << (SGRPROJ_MTABLE_BITS - 1))) >> SGRPROJ_MTABLE_BITS);
      const int a2 = z >= 255 ? 256 : (z == 0 ? 1 : ((z << SGRPROJ_SGR_BITS) + z / 2) / (z + 1));
      const int b2 = ((1 << SGRPROJ_SGR_BITS) - a2) * b * one_over_n;
      A[i][j] = a2;
      B[i][j] = (b2 + (1 << (SGRPROJ_RECIP_BITS - 1))) >> SGRPROJ_RECIP_BITS;
    }
  }
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++) {
      int a, b, shift = 5;
      const int y = i + 1, k = j + 1;  // A and B are indexed from position -1
      if (pass == 0) {
        if (i & 1) {
          a = 6 * A[y][k] + 5 * (A[y][k - 1] + A[y][k + 1]);
          b = 6 * B[y][k] + 5 * (B[y][k - 1] + B[y][k + 1]);
          shift = 4;
        } else {
          a = 6 * (A[y - 1][k] + A[y + 1][k]) +
              5 * (A[y - 1][k - 1] + A[y - 1][k + 1] + A[y + 1][k - 1] + A[y + 1][k + 1]);
          b = 6 * (B[y - 1][k] + B[y + 1][k]) +
              5 * (B[y - 1][k - 1] + B[y - 1][k + 1] + B[y + 1][k - 1] + B[y + 1][k + 1]);
        }
      } else {
        a = 4 * (A[y][k] + A[y - 1][k] + A[y + 1][k] + A[y][k - 1] + A[y][k + 1]) +
            3 * (A[y - 1][k - 1] + A[y - 1][k + 1] + A[y + 1][k - 1] + A[y + 1][k + 1]);
        b = 4 * (B[y][k] + B[y - 1][k] + B[y + 1][k] + B[y][k - 1] + B[y][k + 1]) +
            3 * (B[y - 1][k - 1] + B[y - 1][k + 1] + B[y + 1][k - 1] + B[y + 1][k + 1]);
      }
      const int v = a * u[i * N + j] + b, sh = SGRPROJ_SGR_BITS + shift - SGRPROJ_RST_BITS;
      F[i * N + j] = (v + (1 << (sh - 1))) >> sh;
    }
}

// The two box filters of set `set` (F0, F1; one whose radius is 0 is the
// block itself, shifted like the others).
template <int N>
AV1C_HD void lr_sgr_flt(const InterCtx& c, const LrBox<N>& x, const uint8_t* u, int set, int32_t* F0, int32_t* F1) {
  const int8_t* p = c.lr_sgr[set];
  if (p[0]) lr_box_filter(x, u, 0, p[0], p[1], F0);
  else
    for (int i = 0; i < N * N; i++) F0[i] = u[i] << SGRPROJ_RST_BITS;
  if (p[2]) lr_box_filter(x, u, 1, p[2], p[3], F1);
  else
    for (int i = 0; i < N * N; i++) F1[i] = u[i] << SGRPROJ_RST_BITS;
}

// The output of the self-guided filter process for one sample.
AV1C_HD int lr_sgr_out(int u, int f0, int f1, const int8_t* xqd) {
  const int w0 = xqd[0], w1 = xqd[1], w2 = (1 << SGRPROJ_PRJ_BITS) - w0 - w1;
  const int v = w1 * (u << SGRPROJ_RST_BITS) + w0 * f0 + w2 * f1;
  const int sh = SGRPROJ_RST_BITS + SGRPROJ_PRJ_BITS;
  return av1c_clamp((v + (1 << (sh - 1))) >> sh, 0, 255);
}

// ---- the filter of an element ----------------------------------------------------------

// The restored samples of the N x N block of element (ux, uy) in plane pl
// with the parameters u: out[i * N + j]; the window is loaded.
template <int N>
AV1C_HD void lr_filter(const InterCtx& c, const LrWin<N>& w, const LrUnit& u, uint8_t* out) {
  if (u.type == RESTORE_WIENER) {
    lr_wiener(w, u, out);
    return;
  }
  uint8_t px[N * N];
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++) px[i * N + j] = w.s[i + 3][j + 3];
  if (u.type != RESTORE_SGRPROJ) {
    for (int k = 0; k < N * N; k++) out[k] = px[k];
    return;
  }
  LrBox<N> x;
  lr_box_sums(w, x);
  int32_t F0[N * N], F1[N * N];
  lr_sgr_flt(c, x, px, u.set, F0, F1);
  for (int k = 0; k < N * N; k++) out[k] = (uint8_t)lr_sgr_out(px[k], F0[k], F1[k], u.xqd);
}

// Restores element (ux, uy) of plane pl into c.lr_dst. Samples outside the
// picture keep their CDEF value.
template <int N>
AV1C_HD void lr_apply(const InterCtx& c, int pl, int ux, int uy) {
  const int x0 = ux * N, y0 = uy * N;
  const int vw = av1c_min(N, c.vis_w[pl] - x0), vh = av1c_min(N, c.vis_h[pl] - y0);
  const uint8_t* cdef = lr_cdef_plane(c, pl);
  const int stride = c.stride[pl];
  uint8_t out[N * N];
  const bool on = c.lr_ftype[pl] != RESTORE_NONE;
  if (on) {
    LrWin<N> w;
    lr_load(c, pl, ux, uy, w);
    lr_filter<N>(c, w, c.lr_unit[pl][lr_unit_at(c, pl, ux, uy)], out);
  }
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++) {
      const size_t at = (size_t)(y0 + i) * stride + x0 + j;
      c.lr_dst[pl][at] = on && i < vh && j < vw ? out[i * N + j] : cdef[at];
    }
}

// ---- the search ------------------------------------------------------------------------

AV1C_HD int64_t* lr_part(const InterCtx& c, int pl, int ux, int uy) {
  return c.lr_part + ((size_t)pl * c.w8 * c.h8 + (size_t)uy * c.w8 + ux) * LR_PART;
}
AV1C_HD int64_t* lr_sum(const InterCtx& c, int pl, int unit) {
  return c.lr_sum + ((size_t)pl * c.lr_units_max + unit) * LR_SUM;
}

// Adds a sample to a Wiener fit: features g (3) against target t.
AV1C_HD void lr_fit_add(int64_t* s, const int64_t* g, int64_t t) {
  s[0] += g[0] * g[0];
  s[1] += g[0] * g[1];
  s[2] += g[0] * g[2];
  s[3] += g[1] * g[1];
  s[4] += g[1] * g[2];
  s[5] += g[2] * g[2];
  s[6] += g[0] * t;
  s[7] += g[1] * t;
  s[8] += g[2] * t;
}

// What element (ux, uy) of plane pl adds to the sums of its unit:
// pass 0: the self-guided fits and the horizontal Wiener fit (with the
//   vertical filter left out: the output is the window row filtered),
// pass 1: the vertical Wiener fit, after the horizontal filter of the unit,
// pass 3: the horizontal Wiener fit again, after the vertical filter,
// pass 2: the squared error of no filter, of the Wiener filter and of the
//   self-guided filter of the unit.
// The fits leave out the rounding between the two filters.
template <int N>
AV1C_HD void lr_stats(const InterCtx& c, int pl, int ux, int uy, int pass) {
  int64_t* out = lr_part(c, pl, ux, uy);
  const int n = pass == 0 ? LR_PART : (pass == 2 ? 3 : 9);
  for (int k = 0; k < n; k++) out[k] = 0;
  const int x0 = ux * N, y0 = uy * N;
  const int vw = av1c_min(N, c.vis_w[pl] - x0), vh = av1c_min(N, c.vis_h[pl] - y0);
  if (vw <= 0 || vh <= 0) return;
  LrWin<N> w;
  lr_load(c, pl, ux, uy, w);
  uint8_t px[N * N], src[N * N];
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++) {
      px[i * N + j] = w.s[i + 3][j + 3];
      src[i * N + j] = c.src[pl][(size_t)(y0 + i) * c.stride[pl] + x0 + j];
    }
  const LrUnit& unit = c.lr_unit[pl][lr_unit_at(c, pl, ux, uy)];
  if (pass == 2) {
    uint8_t f[N * N];
    LrUnit u = unit;
    for (int t = 0; t < 3; t++) {
      u.type = (int8_t)t;
      lr_filter<N>(c, w, u, f);
      int64_t e = 0;
      for (int i = 0; i < vh; i++)
        for (int j = 0; j < vw; j++) {
          const int d = f[i * N + j] - src[i * N + j];
          e += d * d;
        }
      out[t] = e;
    }
    return;
  }
  if (pass == 3) {
    int vf[7];
    lr_wiener_taps(unit.wiener[0], vf);
    for (int i = 0; i < vh; i++) {
      int Z[N + 6];  // the window rows filtered vertically at row i
      for (int q = 0; q < N + 6; q++) {
        int s = 0;
        for (int t = 0; t < 7; t++) s += vf[t] * w.s[i + t][q];
        Z[q] = s;
      }
      for (int j = 0; j < vw; j++) {
        const int* z = Z + j;
        const int64_t g[3] = {z[0] + z[6] - 2 * z[3], z[1] + z[5] - 2 * z[3], z[2] + z[4] - 2 * z[3]};
        lr_fit_add(out, g, 16384 * src[i * N + j] - 128 * z[3]);
      }
    }
    return;
  }
  if (pass == 1) {
    int hf[7];
    lr_wiener_taps(unit.wiener[1], hf);
    for (int j = 0; j < vw; j++) {
      int col[N + 6];
      for (int r = 0; r < N + 6; r++) col[r] = lr_wiener_h(w, hf, r, j);
      for (int i = 0; i < vh; i++) {
        const int* I = col + i;
        const int64_t g[3] = {I[0] + I[6] - 2 * I[3], I[1] + I[5] - 2 * I[3], I[2] + I[4] - 2 * I[3]};
        lr_fit_add(out, g, 2048 * src[i * N + j] - 128 * I[3]);
      }
    }
    return;
  }
  for (int i = 0; i < vh; i++)
    for (int j = 0; j < vw; j++) {
      const uint8_t* x = w.s[i + 3] + j;
      const int64_t g[3] = {x[0] + x[6] - 2 * x[3], x[1] + x[5] - 2 * x[3], x[2] + x[4] - 2 * x[3]};
      lr_fit_add(out + LR_W, g, 128 * (src[i * N + j] - x[3]));
    }
  LrBox<N> x;
  lr_box_sums(w, x);
  for (int set = 0; set < LR_SGR_SETS; set++) {
    if (!(c.lr_sgr_mask >> set & 1)) continue;
    int32_t F0[N * N], F1[N * N];
    lr_sgr_flt(c, x, px, set, F0, F1);
    int64_t s[5] = {0, 0, 0, 0, 0};
    for (int i = 0; i < vh; i++)
      for (int j = 0; j < vw; j++) {
        const int k = i * N + j, u = px[k] << SGRPROJ_RST_BITS;
        const int f0 = F0[k] - u, f1 = F1[k] - u, t = (src[k] << SGRPROJ_RST_BITS) - u;
        s[0] += f0 * f0;
        s[1] += f0 * f1;
        s[2] += f1 * f1;
        s[3] += t * f0;
        s[4] += t * f1;
      }
    for (int k = 0; k < 5; k++) out[5 * set + k] = s[k];
  }
}

// The rows of elements of unit row `row` of plane pl: [*a, *b).
AV1C_HD void lr_unit_rows(const InterCtx& c, int pl, int row, int* a, int* b) {
  const int sub = pl > 0, size = 1 << c.lr_log2[pl];
  *a = row ? ((row * size << sub) - 8) >> 3 : 0;
  *b = row == c.lr_rows[pl] - 1 ? c.h8 : (((row + 1) * size << sub) - 8) >> 3;
}
AV1C_HD void lr_unit_cols(const InterCtx& c, int pl, int col, int* a, int* b) {
  const int sub = pl > 0, size = 1 << c.lr_log2[pl];
  *a = (col * size << sub) >> 3;
  *b = col == c.lr_cols[pl] - 1 ? c.w8 : ((col + 1) * size << sub) >> 3;
}

// Sum k of the element sums [from, from + n) of unit `unit` of plane pl goes
// to entry to + k of the unit.
AV1C_HD void lr_reduce(const InterCtx& c, int pl, int from, int to, int k, int unit) {
  int y0, y1, x0, x1;
  lr_unit_rows(c, pl, unit / c.lr_cols[pl], &y0, &y1);
  lr_unit_cols(c, pl, unit % c.lr_cols[pl], &x0, &x1);
  int64_t s = 0;
  for (int y = av1c_min(y0, c.h8); y < av1c_min(y1, c.h8); y++)
    for (int x = av1c_min(x0, c.w8); x < av1c_min(x1, c.w8); x++) s += lr_part(c, pl, x, y)[from + k];
  lr_sum(c, pl, unit)[to + k] = s;
}

// Solves the Wiener fit s (lr_fit_add) for the taps of index `first` to 2
// and rounds them into their ranges; the taps before first are 0.
AV1C_HD void lr_wiener_fit(const InterCtx& c, const int64_t* s, int first, int8_t* coef) {
  double m[3][4];
  const int sym[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
  const int n = 3 - first;
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) m[i][j] = (double)s[sym[first + i][first + j]];
    m[i][n] = (double)s[6 + first + i];
  }
  // Gaussian elimination; a pivot that is not well above zero means the
  // samples do not tell the taps apart: no filter.
  for (int k = 0; k < 3; k++) coef[k] = 0;
  for (int k = 0; k < n; k++) {
    if (!(m[k][k] > 1.0)) return;
    for (int i = k + 1; i < n; i++) {
      const double f = lr_div(m[i][k], m[k][k]);
      for (int j = k; j <= n; j++) m[i][j] = lr_sub(m[i][j], lr_mul(f, m[k][j]));
    }
  }
  double x[3];
  for (int i = n - 1; i >= 0; i--) {
    double v = m[i][n];
    for (int j = i + 1; j < n; j++) v = lr_sub(v, lr_mul(m[i][j], x[j]));
    x[i] = lr_div(v, m[i][i]);
  }
  for (int i = 0; i < n; i++) {
    const int k = first + i;
    coef[k] = (int8_t)av1c_clamp(lr_round(x[i], 1000), c.lr_wmin[k], c.lr_wmax[k]);
  }
}

// What weights (w0, w2) of the two filters cost against no filter, in the
// units of the sums of lr_stats: smaller is better, 0 is no gain.
AV1C_HD double lr_sgr_gain(const int64_t* s, double w0, double w2) {
  const double h00 = (double)s[0], h01 = (double)s[1], h11 = (double)s[2];
  const double c0 = (double)s[3], c1 = (double)s[4];
  double e = lr_add(lr_mul(lr_mul(w0, w0), h00), lr_mul(lr_mul(2.0 * w0, w2), h01));
  e = lr_add(e, lr_mul(lr_mul(w2, w2), h11));
  return lr_sub(e, lr_mul(256.0, lr_add(lr_mul(w0, c0), lr_mul(w2, c1))));
}

// Picks the set of the self-guided filter and its weights for a unit from
// the fits of every set, coded as LrSgrXqd.
AV1C_HD void lr_sgr_fit(const InterCtx& c, const int64_t* sums, LrUnit& u) {
  double best = 0;
  u.set = 0;
  u.xqd[0] = c.lr_xmid[0];
  u.xqd[1] = c.lr_xmid[1];
  bool found = false;
  for (int set = 0; set < LR_SGR_SETS; set++) {
    if (!(c.lr_sgr_mask >> set & 1)) continue;
    const int64_t* s = sums + 5 * set;
    const int r0 = c.lr_sgr[set][0], r2 = c.lr_sgr[set][2];
    const double h00 = (double)s[0], h01 = (double)s[1], h11 = (double)s[2];
    const double c0 = lr_mul(128.0, (double)s[3]), c1 = lr_mul(128.0, (double)s[4]);
    double w0 = 0, w2 = 0;
    if (r0 && r2) {
      const double det = lr_sub(lr_mul(h00, h11), lr_mul(h01, h01));
      if (!(det > 0)) continue;
      w0 = lr_div(lr_sub(lr_mul(c0, h11), lr_mul(c1, h01)), det);
      w2 = lr_div(lr_sub(lr_mul(c1, h00), lr_mul(c0, h01)), det);
    } else if (r0) {
      if (!(h00 > 0)) continue;
      w0 = lr_div(c0, h00);
    } else {
      if (!(h11 > 0)) continue;
      w2 = lr_div(c1, h11);
    }
    // LrSgrXqd, with what the syntax forces when a radius is 0.
    int x0 = r0 ? av1c_clamp(lr_round(w0, 1000), c.lr_xmin[0], c.lr_xmax[0]) : 0;
    int x1 = r2 ? av1c_clamp(lr_round(lr_sub(lr_sub(128.0, (double)x0), w2), 1000), c.lr_xmin[1], c.lr_xmax[1])
                : av1c_clamp(128 - x0, c.lr_xmin[1], c.lr_xmax[1]);
    const double e = lr_sgr_gain(s, (double)x0, (double)(128 - x0 - x1));
    if (!found || e < best) {
      found = true;
      best = e;
      u.set = (int8_t)set;
      u.xqd[0] = (int8_t)x0;
      u.xqd[1] = (int8_t)x1;
    }
  }
  // Without a fit (a flat unit) the unit keeps set 0 with the middle weights,
  // and the measured error decides whether it is worth anything.
}

// Fits of unit (x, y) of plane pl: pass 0 the self-guided filter and the
// horizontal Wiener filter, pass 1 the vertical one, pass 2 the horizontal
// one again.
AV1C_HD void lr_solve(const InterCtx& c, int pl, int pass, int ux, int uy) {
  const int unit = uy * c.lr_cols[pl] + ux;
  const int64_t* s = lr_sum(c, pl, unit);
  LrUnit& u = c.lr_unit[pl][unit];
  if (pass == 0) {
    u.type = RESTORE_NONE;
    lr_sgr_fit(c, s, u);
    lr_wiener_fit(c, s + LR_W, pl ? 1 : 0, u.wiener[1]);
    for (int k = 0; k < 3; k++) u.wiener[0][k] = 0;
  } else {
    lr_wiener_fit(c, s + LR_SUM_W2, pl ? 1 : 0, u.wiener[pass == 1 ? 0 : 1]);
  }
}

// Bits of the coefficients of a unit coded as `type` against the references
// of its plane, which it then updates.
AV1C_HD int lr_coef_bits(const InterCtx& c, int pl, const LrUnit& u, int type, int8_t (*wref)[3], int8_t* sref) {
  int bits = 0;
  if (type == RESTORE_WIENER) {
    for (int pass = 0; pass < 2; pass++)
      for (int j = pl ? 1 : 0; j < 3; j++) {
        const int lo = c.lr_wmin[j], hi = c.lr_wmax[j] + 1;
        bits += lr_subexp_bits(hi - lo, c.lr_wk[j], lr_subexp_v(lo, hi, wref[pass][j], u.wiener[pass][j]));
        wref[pass][j] = u.wiener[pass][j];
      }
  } else if (type == RESTORE_SGRPROJ) {
    bits += SGRPROJ_PARAMS_BITS;
    for (int i = 0; i < 2; i++) {
      const int lo = c.lr_xmin[i], hi = c.lr_xmax[i] + 1;
      if (c.lr_sgr[u.set][i * 2])
        bits += lr_subexp_bits(hi - lo, SGRPROJ_PRJ_SUBEXP_K, lr_subexp_v(lo, hi, sref[i], u.xqd[i]));
      sref[i] = u.xqd[i];
    }
  }
  return bits;
}

// What plane pl costs with FrameRestorationType t (error times 65536 plus
// lambda times bits), choosing every unit in the order the tiles code it;
// with `write` the choices go to the units.
AV1C_HD int64_t lr_plane_cost(const InterCtx& c, int pl, int t, bool write) {
  const int sub = pl > 0, sbw = (c.w8 + 7) >> 3, sbh = (c.h8 + 7) >> 3;
  const int tw = (c.tile_w8 + 7) >> 3, th = (c.tile_h8 + 7) >> 3;  // superblocks of a tile
  int64_t total = 0;
  for (int ty = 0; ty < sbh; ty += th)
    for (int tx = 0; tx < sbw; tx += tw) {
      int8_t wref[2][3], sref[2];
      for (int k = 0; k < 3; k++) wref[0][k] = wref[1][k] = c.lr_wmid[k];
      sref[0] = c.lr_xmid[0];
      sref[1] = c.lr_xmid[1];
      for (int sy = ty; sy < av1c_min(ty + th, sbh); sy++)
        for (int sx = tx; sx < av1c_min(tx + tw, sbw); sx++) {
          int r0, r1, c0, c1;
          lr_sb_units(sy * 16, sx * 16, sub, c.lr_log2[pl], c.lr_rows[pl], c.lr_cols[pl], &r0, &r1, &c0, &c1);
          for (int r = r0; r < r1; r++)
            for (int col = c0; col < c1; col++) {
              const int unit = r * c.lr_cols[pl] + col;
              LrUnit& u = c.lr_unit[pl][unit];
              const int64_t* sse = lr_sum(c, pl, unit) + LR_SUM_SSE;
              int best = RESTORE_NONE;
              int64_t cost = sse[0] * 65536 + (t == RESTORE_NONE ? 0 : c.lr_lambda * c.lr_sym_q8[t][0]);
              for (int type = RESTORE_WIENER; type <= RESTORE_SGRPROJ && t != RESTORE_NONE; type++) {
                if (t != RESTORE_SWITCHABLE && t != type) continue;
                int8_t w2[2][3], s2[2];
                for (int k = 0; k < 3; k++) {
                  w2[0][k] = wref[0][k];
                  w2[1][k] = wref[1][k];
                }
                s2[0] = sref[0];
                s2[1] = sref[1];
                const int bits = c.lr_sym_q8[t][type] + 256 * lr_coef_bits(c, pl, u, type, w2, s2);
                const int64_t e = sse[type] * 65536 + c.lr_lambda * bits;
                if (e < cost) {
                  cost = e;
                  best = type;
                }
              }
              lr_coef_bits(c, pl, u, best, wref, sref);
              total += cost;
              if (write) u.type = (int8_t)best;
            }
        }
    }
  return total;
}

// Chooses the type of plane pl and of its units.
AV1C_HD void lr_decide(const InterCtx& c, int pl) {
  int best = RESTORE_NONE;
  int64_t cost = lr_plane_cost(c, pl, RESTORE_NONE, false);
  for (int t = RESTORE_WIENER; t <= RESTORE_SWITCHABLE; t++) {
    if (t == RESTORE_SWITCHABLE ? c.lr_types != 3 : !(c.lr_types & t)) continue;
    const int64_t e = lr_plane_cost(c, pl, t, false);
    if (e < cost) {
      cost = e;
      best = t;
    }
  }
  lr_plane_cost(c, pl, best, true);
  c.lr_ftype[pl] = (uint8_t)best;
}

// Testing: random parameters for unit (ux, uy) of plane pl, of a type the
// type of the plane (c.lr_fuzz_type) allows.
AV1C_HD void lr_fuzz_unit(const InterCtx& c, int pl, int ux, int uy) {
  if (ux == 0 && uy == 0) c.lr_ftype[pl] = (uint8_t)c.lr_fuzz_type[pl];
  const int t = c.lr_fuzz_type[pl];
  uint32_t h = ik_hash(ik_hash(c.lr_fuzz, c.frame_index), (uint32_t)(pl * 65536 + uy * 256 + ux));
  LrUnit& u = c.lr_unit[pl][uy * c.lr_cols[pl] + ux];
  auto pick = [&](int lo, int hi) {
    h = ik_hash(h, 1);
    // A third of the values at the ends of the range.
    const uint32_t m = h % 6;
    return m == 0 ? lo : (m == 1 ? hi : lo + (int)((h >> 8) % (uint32_t)(hi - lo + 1)));
  };
  const int r = pick(0, 5) % 3;
  u.type = (int8_t)(t == RESTORE_SWITCHABLE ? r : (t == RESTORE_NONE || r == 0 ? RESTORE_NONE : t));
  for (int pass = 0; pass < 2; pass++)
    for (int j = 0; j < 3; j++) u.wiener[pass][j] = (int8_t)(pl && j == 0 ? 0 : pick(c.lr_wmin[j], c.lr_wmax[j]));
  u.set = (int8_t)pick(0, LR_SGR_SETS - 1);
  u.xqd[0] = (int8_t)(c.lr_sgr[u.set][0] ? pick(c.lr_xmin[0], c.lr_xmax[0]) : 0);
  u.xqd[1] = (int8_t)(c.lr_sgr[u.set][2] ? pick(c.lr_xmin[1], c.lr_xmax[1])
                                         : av1c_clamp(128 - u.xqd[0], c.lr_xmin[1], c.lr_xmax[1]));
}

struct IkLrStats {
  int pl, pass;
  AV1C_HD void operator()(const InterCtx& c, int x, int y) const {
    if (pl) lr_stats<4>(c, pl, x, y, pass);
    else lr_stats<8>(c, pl, x, y, pass);
  }
};
struct IkLrReduce {
  int pl, from, to;
  AV1C_HD void operator()(const InterCtx& c, int x, int y) const { lr_reduce(c, pl, from, to, x, y); }
};
struct IkLrSolve {
  int pl, pass;
  AV1C_HD void operator()(const InterCtx& c, int x, int y) const { lr_solve(c, pl, pass, x, y); }
};
struct IkLrDecide {
  AV1C_HD void operator()(const InterCtx& c, int x, int) const { lr_decide(c, x); }
};
struct IkLrFuzz {
  int pl;
  AV1C_HD void operator()(const InterCtx& c, int x, int y) const { lr_fuzz_unit(c, pl, x, y); }
};
struct IkLrApply {
  int pl;
  AV1C_HD void operator()(const InterCtx& c, int x, int y) const {
    if (pl) lr_apply<4>(c, pl, x, y);
    else lr_apply<8>(c, pl, x, y);
  }
};

// The steps of loop restoration of a frame (see the top of this file).
template <class Run>
void ik_lr_frame(const InterCtx& c, Run& run) {
  if (c.lr_fuzz) {
    for (int pl = 0; pl < 3; pl++) run(IkLrFuzz{pl}, c.lr_cols[pl], c.lr_rows[pl]);
  } else {
    for (int pl = 0; pl < 3; pl++) {
      const int units = c.lr_cols[pl] * c.lr_rows[pl];
      run(IkLrStats{pl, 0}, c.w8, c.h8);
      run(IkLrReduce{pl, 0, 0}, LR_PART, units);
      run(IkLrSolve{pl, 0}, c.lr_cols[pl], c.lr_rows[pl]);
      run(IkLrStats{pl, 1}, c.w8, c.h8);
      run(IkLrReduce{pl, 0, LR_SUM_W2}, 9, units);
      run(IkLrSolve{pl, 1}, c.lr_cols[pl], c.lr_rows[pl]);
      run(IkLrStats{pl, 3}, c.w8, c.h8);
      run(IkLrReduce{pl, 0, LR_SUM_W2}, 9, units);
      run(IkLrSolve{pl, 2}, c.lr_cols[pl], c.lr_rows[pl]);
      run(IkLrStats{pl, 2}, c.w8, c.h8);
      run(IkLrReduce{pl, 0, LR_SUM_SSE}, 3, units);
    }
    run(IkLrDecide{}, 3, 1);
  }
  for (int pl = 0; pl < 3; pl++) run(IkLrApply{pl}, c.w8, c.h8);
}

// ---- host ---------------------------------------------------------------------------

// Bits of symbol s with an inverse CDF, in 1/256.
inline int lr_symbol_q8(const uint16_t* icdf, int s) {
  const int p = (s > 0 ? icdf[s - 1] : 32768) - icdf[s];
  return (int)(-std::log2((p > 0 ? p : 1) / 32768.0) * 256 + 0.5);
}

// Sets the loop restoration fields of c but its buffers: the grid of the
// units for lr, the tables, the weight of a bit for the quantizer step ac_q.
inline void lr_init_ctx(InterCtx& c, const LrParams& lr, int types, uint32_t fuzz, float lambda, int ac_q) {
  c.lr_on = lr.enable;
  c.lr_types = types;
  c.lr_fuzz = fuzz;
  c.lr_sgr_mask = 0xFFFF;
  for (int pl = 0; pl < 3; pl++) {
    const int sub = pl > 0;
    c.lr_log2[pl] = lr_unit_log2(lr.unit_shift, lr.uv_shift, pl);
    c.lr_cols[pl] = lr_count_units(1 << c.lr_log2[pl], (c.width + sub) >> sub);
    c.lr_rows[pl] = lr_count_units(1 << c.lr_log2[pl], (c.height + sub) >> sub);
    c.lr_fuzz_type[pl] = lr.type[pl];
  }
  const double step = ac_q / 8.0;
  c.lr_lambda = (int64_t)(lambda * step * step * 256 + 0.5);
  for (int i = 0; i < LR_SGR_SETS; i++)
    for (int k = 0; k < 4; k++) c.lr_sgr[i][k] = (int8_t)spec::Sgr_Params[i][k];
  for (int k = 0; k < 3; k++) {
    c.lr_wmin[k] = (int8_t)spec::Wiener_Taps_Min[k];
    c.lr_wmax[k] = (int8_t)spec::Wiener_Taps_Max[k];
    c.lr_wk[k] = (int8_t)spec::Wiener_Taps_K[k];
    c.lr_wmid[k] = (int8_t)spec::Wiener_Taps_Mid[k];
  }
  for (int k = 0; k < 2; k++) {
    c.lr_xmin[k] = (int8_t)spec::Sgrproj_Xqd_Min[k];
    c.lr_xmax[k] = (int8_t)spec::Sgrproj_Xqd_Max[k];
    c.lr_xmid[k] = (int8_t)spec::Sgrproj_Xqd_Mid[k];
  }
  for (int k = 0; k < 3; k++) {
    c.lr_sym_q8[RESTORE_NONE][k] = 0;
    c.lr_sym_q8[RESTORE_WIENER][k] = lr_symbol_q8(spec::Default_Use_Wiener_Cdf, k == RESTORE_WIENER);
    c.lr_sym_q8[RESTORE_SGRPROJ][k] = lr_symbol_q8(spec::Default_Use_Sgrproj_Cdf, k == RESTORE_SGRPROJ);
    c.lr_sym_q8[RESTORE_SWITCHABLE][k] = lr_symbol_q8(spec::Default_Restoration_Type_Cdf, k);
  }
}

// Units of a plane the buffers of a frame of width x height need room for
// (the smallest units: 64 luma samples, 32 chroma samples).
inline int lr_units_max(int width, int height) {
  return (lr_count_units(32, (width + 1) >> 1) + 1) * (lr_count_units(32, (height + 1) >> 1) + 1);
}

}  // namespace av1c
