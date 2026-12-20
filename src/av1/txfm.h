// 2D transforms for square blocks. The inverse follows section 7.13.3 of the
// AV1 specification bit for bit. The forward transform is the encoder's own
// choice; it is built from the transposed 1D kernels with the scaling that
// makes it the counterpart of the inverse.
//
// Coefficients are row-major: coef[i * tw + j] is vertical frequency i,
// horizontal frequency j, with tw = min(width, 32). A 64x64 transform only
// carries its top-left 32x32 coefficients.
#pragma once
#include "defs.h"

namespace av1c {

// Counts 1D butterfly outputs that break the conformance range of the
// specification. Only compiled into the CPU reference when asked for.
#if defined(AV1C_CHECK_TXFM_RANGE) && !defined(__CUDACC__)
extern long long g_txfm_range_violations;
#define AV1C_TXFM_RANGE(v, lo, hi) \
  do { if ((v) < (lo) || (v) > (hi)) ++g_txfm_range_violations; } while (0)
#else
#define AV1C_TXFM_RANGE(v, lo, hi) ((void)0)
#endif

#include "av1c_txfm_gen.h"

// Inverse ADST4, section 7.13.2.6.
AV1C_HD void av1c_iadst4(int32_t* T, int r) {
  (void)r;
  const int32_t S1 = 1321, S2 = 2482, S3 = 3344, S4 = 3803;
  int32_t s0 = S1 * T[0], s1 = S2 * T[0], s2 = S3 * T[1], s3 = S4 * T[2];
  int32_t s4 = S1 * T[2], s5 = S2 * T[3], s6 = S4 * T[3];
  int32_t b7 = T[0] - T[2] + T[3];
  s0 = s0 + s3;
  s1 = s1 - s4;
  s3 = s2;
  s2 = S3 * b7;
  s0 = s0 + s5;
  s1 = s1 - s6;
  int32_t x0 = s0 + s3, x1 = s1 + s3, x2 = s2, x3 = s0 + s1 - s3;
  T[0] = av1c_round2(x0, 12);
  T[1] = av1c_round2(x1, 12);
  T[2] = av1c_round2(x2, 12);
  T[3] = av1c_round2(x3, 12);
}

// Transpose of the inverse ADST4.
AV1C_HD void av1c_fadst4(int32_t* T) {
  const int64_t S1 = 1321, S2 = 2482, S3 = 3344, S4 = 3803;
  int64_t x0 = T[0], x1 = T[1], x2 = T[2], x3 = T[3];
  T[0] = (int32_t)av1c_round2_64(S1 * x0 + S2 * x1 + S3 * x2 + S4 * x3, 12);
  T[1] = (int32_t)av1c_round2_64(S3 * (x0 + x1 - x3), 12);
  T[2] = (int32_t)av1c_round2_64(S4 * x0 - S1 * x1 - S3 * x2 + S2 * x3, 12);
  T[3] = (int32_t)av1c_round2_64(S2 * x0 - S4 * x1 + S3 * x2 - S1 * x3, 12);
}

// Identity transforms of length 1 << n (n = 2..5).
AV1C_HD void av1c_inv_identity(int32_t* T, int n) {
  switch (n) {
    case 2: av1c_iidentity4(T); break;
    case 3: av1c_iidentity8(T); break;
    case 4: av1c_iidentity16(T); break;
    default: av1c_iidentity32(T); break;
  }
}
AV1C_HD void av1c_fwd_identity(int32_t* T, int n) {
  switch (n) {
    case 2: av1c_fidentity4(T); break;
    case 3: av1c_fidentity8(T); break;
    case 4: av1c_fidentity16(T); break;
    default: av1c_fidentity32(T); break;
  }
}

// Inverse 1D transform of length 1 << n. kind is TX_1D_DCT, TX_1D_ADST or
// TX_1D_IDTX (FLIPADST uses the ADST kernel; the flip is applied by the caller).
AV1C_HD void av1c_inv_1d(int32_t* T, int n, int kind, int r) {
  if (kind == TX_1D_IDTX) {
    av1c_inv_identity(T, n);
  } else if (kind == TX_1D_DCT) {
    switch (n) {
      case 2: av1c_idct4(T, r); break;
      case 3: av1c_idct8(T, r); break;
      case 4: av1c_idct16(T, r); break;
      case 5: av1c_idct32(T, r); break;
      default: av1c_idct64(T, r); break;
    }
  } else {
    switch (n) {
      case 2: av1c_iadst4(T, r); break;
      case 3: av1c_iadst8(T, r); break;
      default: av1c_iadst16(T, r); break;
    }
  }
}

AV1C_HD void av1c_fwd_1d(int32_t* T, int n, int kind) {
  if (kind == TX_1D_IDTX) {
    av1c_fwd_identity(T, n);
  } else if (kind == TX_1D_DCT) {
    switch (n) {
      case 2: av1c_fdct4(T); break;
      case 3: av1c_fdct8(T); break;
      case 4: av1c_fdct16(T); break;
      case 5: av1c_fdct32(T); break;
      default: av1c_fdct64(T); break;
    }
  } else {
    switch (n) {
      case 2: av1c_fadst4(T); break;
      case 3: av1c_fadst8(T); break;
      default: av1c_fadst16(T); break;
    }
  }
}

// The 1D kernel of a 1D transform kind: FLIPADST runs the ADST.
AV1C_HD int av1c_kernel_kind(int kind) { return kind == TX_1D_FLIPADST ? TX_1D_ADST : kind; }

// Transform_Row_Shift for square sizes 4..64.
AV1C_HD int av1c_row_shift(int n) { return n == 2 ? 0 : (n == 3 ? 1 : 2); }

// Forward 2D transform of an N x N residual block (N = 1 << n).
// resid: N rows of N samples. coef: tw rows of tw coefficients, tw = min(N, 32).
// tmp: N rows of N int32 values. Each buffer has its own stride.
AV1C_HD void av1c_fwd_txfm2d(const int16_t* resid, int rs, int32_t* coef, int cs, int32_t* tmp,
                             int ts, int n, int tx_type) {
  const int N = 1 << n;
  const int tw = N > 32 ? 32 : N;
  // Total scaling relative to the transposed kernels: 4x4 +2, 8x8 +1, 16x16 0,
  // 32x32 -2, 64x64 -4 bits, split so that intermediates keep precision.
  const int pre = n == 6 ? 0 : 2;
  const int mid = n == 2 ? 0 : (n == 3 ? 1 : (n == 4 ? 2 : (n == 5 ? 4 : 2)));
  const int post = n == 6 ? 2 : 0;
  const int ckind = tx_type_col(tx_type), rkind = tx_type_row(tx_type);
  int32_t T[64];
  for (int j = 0; j < N; j++) {
    if (ckind == TX_1D_FLIPADST) {
      for (int i = 0; i < N; i++) T[i] = (int32_t)resid[(N - 1 - i) * rs + j] << pre;
    } else {
      for (int i = 0; i < N; i++) T[i] = (int32_t)resid[i * rs + j] << pre;
    }
    av1c_fwd_1d(T, n, av1c_kernel_kind(ckind));
    for (int i = 0; i < N; i++) tmp[i * ts + j] = av1c_round2(T[i], mid);
  }
  for (int i = 0; i < tw; i++) {
    if (rkind == TX_1D_FLIPADST) {
      for (int j = 0; j < N; j++) T[j] = tmp[i * ts + (N - 1 - j)];
    } else {
      for (int j = 0; j < N; j++) T[j] = tmp[i * ts + j];
    }
    av1c_fwd_1d(T, n, av1c_kernel_kind(rkind));
    for (int j = 0; j < tw; j++) coef[i * cs + j] = av1c_round2(T[j], post);
  }
}

// The same with contiguous buffers: resid N x N, coef tw x tw, tmp N x N.
AV1C_HD void av1c_fwd_txfm2d(const int16_t* resid, int32_t* coef, int32_t* tmp, int n,
                             int tx_type) {
  const int N = 1 << n;
  av1c_fwd_txfm2d(resid, N, coef, N > 32 ? 32 : N, tmp, N, n, tx_type);
}

// Inverse 2D transform (section 7.13.3) followed by the reconstruction step of
// section 7.12.3: the residual is added to dst with clipping to 8 bits.
// dq: dequantized coefficients, tw rows of tw with stride ds. tmp: N rows of
// N int32 values with stride ts.
AV1C_HD void av1c_inv_txfm2d_add(const int32_t* dq, int ds, int32_t* tmp, int ts, int n,
                                 int tx_type, uint8_t* dst, int stride) {
  const int N = 1 << n;
  const int tw = N > 32 ? 32 : N;
  const int row_shift = av1c_row_shift(n);
  const int row_clamp = 8 + 8;                // BitDepth + 8
  const int col_clamp = 16;                   // Max(BitDepth + 6, 16)
  const int ckind = tx_type_col(tx_type), rkind = tx_type_row(tx_type);
  const int32_t lo = -(1 << (col_clamp - 1)), hi = (1 << (col_clamp - 1)) - 1;
  int32_t T[64];
  for (int i = 0; i < N; i++) {
    if (i >= tw) {
      for (int j = 0; j < N; j++) tmp[i * ts + j] = 0;
      continue;
    }
    for (int j = 0; j < N; j++) T[j] = j < tw ? dq[i * ds + j] : 0;
    av1c_inv_1d(T, n, av1c_kernel_kind(rkind), row_clamp);
    for (int j = 0; j < N; j++) tmp[i * ts + j] = av1c_clamp(av1c_round2(T[j], row_shift), lo, hi);
  }
  const int flip_ud = ckind == TX_1D_FLIPADST, flip_lr = rkind == TX_1D_FLIPADST;
  for (int j = 0; j < N; j++) {
    for (int i = 0; i < N; i++) T[i] = tmp[i * ts + j];
    av1c_inv_1d(T, n, av1c_kernel_kind(ckind), col_clamp);
    const int xx = flip_lr ? N - 1 - j : j;
    for (int i = 0; i < N; i++) {
      const int yy = flip_ud ? N - 1 - i : i;
      uint8_t* p = dst + yy * stride + xx;
      *p = (uint8_t)av1c_clamp(*p + av1c_round2(T[i], 4), 0, 255);
    }
  }
}

// The same with contiguous buffers: dq tw x tw, tmp N x N.
AV1C_HD void av1c_inv_txfm2d_add(const int32_t* dq, int32_t* tmp, int n, int tx_type,
                                 uint8_t* dst, int stride) {
  const int N = 1 << n;
  av1c_inv_txfm2d_add(dq, N > 32 ? 32 : N, tmp, N, n, tx_type, dst, stride);
}

// ---- transforms twice as wide as high, or twice as high as wide -----------------
//
// 1 << wl samples wide and 1 << hl high, |wl - hl| = 1 (8x4 to 64x32 and 4x8 to
// 32x64). A side of 64 samples has 32 coefficients; coefficients are rows of
// min(width, 32).

// Transform_Row_Shift of these sizes.
AV1C_HD int av1c_row_shift_rect(int wl, int hl) { return wl + hl <= 5 ? 0 : 1; }

// Forward transform. resid: rows of 1 << wl samples (stride rs). coef: th rows
// of tw coefficients (stride cs). tmp: 1 << wl values a row (stride ts).
AV1C_HD void av1c_fwd_txfm2d_rect(const int16_t* resid, int rs, int32_t* coef, int cs, int32_t* tmp,
                                  int ts, int wl, int hl, int tx_type) {
  const int W = 1 << wl, H = 1 << hl;
  const int tw = W > 32 ? 32 : W, th = H > 32 ? 32 : H;
  // The scaling that goes with the inverse: 8x4 +2, 16x8 +1, 32x16 -1, 64x32
  // -3 bits and 1 / sqrt(2), relative to the transposed kernels.
  const int sum = wl + hl;
  const int mid = sum <= 5 ? 0 : (sum <= 7 ? 1 : (sum <= 9 ? 2 : 3));
  const int post = sum <= 7 ? 0 : (sum <= 9 ? 1 : 2);
  const int ckind = tx_type_col(tx_type), rkind = tx_type_row(tx_type);
  int32_t T[64];
  for (int j = 0; j < W; j++) {
    for (int i = 0; i < H; i++) T[i] = (int32_t)resid[(ckind == TX_1D_FLIPADST ? H - 1 - i : i) * rs + j] << 2;
    av1c_fwd_1d(T, hl, av1c_kernel_kind(ckind));
    for (int i = 0; i < th; i++) tmp[i * ts + j] = av1c_round2(T[i], mid);
  }
  for (int i = 0; i < th; i++) {
    for (int j = 0; j < W; j++) T[j] = tmp[i * ts + (rkind == TX_1D_FLIPADST ? W - 1 - j : j)];
    av1c_fwd_1d(T, wl, av1c_kernel_kind(rkind));
    for (int j = 0; j < tw; j++) coef[i * cs + j] = (int32_t)av1c_round2_64((int64_t)T[j] * 2896, 12 + post);
  }
}

// Inverse transform (section 7.13.3) and reconstruction (7.12.3): adds the
// residual to dst. dq: th rows of tw dequantized coefficients (stride ds).
AV1C_HD void av1c_inv_txfm2d_add_rect(const int32_t* dq, int ds, int32_t* tmp, int ts, int wl, int hl,
                                      int tx_type, uint8_t* dst, int stride) {
  const int W = 1 << wl, H = 1 << hl;
  const int tw = W > 32 ? 32 : W, th = H > 32 ? 32 : H;
  const int row_shift = av1c_row_shift_rect(wl, hl);
  const int ckind = tx_type_col(tx_type), rkind = tx_type_row(tx_type);
  const int32_t lo = -(1 << 15), hi = (1 << 15) - 1;
  int32_t T[64];
  for (int i = 0; i < H; i++) {
    if (i >= th) {
      for (int j = 0; j < W; j++) tmp[i * ts + j] = 0;
      continue;
    }
    for (int j = 0; j < W; j++) T[j] = j < tw ? av1c_round2(dq[i * ds + j] * 2896, 12) : 0;
    av1c_inv_1d(T, wl, av1c_kernel_kind(rkind), 16);
    for (int j = 0; j < W; j++) tmp[i * ts + j] = av1c_clamp(av1c_round2(T[j], row_shift), lo, hi);
  }
  const int flip_ud = ckind == TX_1D_FLIPADST, flip_lr = rkind == TX_1D_FLIPADST;
  for (int j = 0; j < W; j++) {
    for (int i = 0; i < H; i++) T[i] = tmp[i * ts + j];
    av1c_inv_1d(T, hl, av1c_kernel_kind(ckind), 16);
    const int xx = flip_lr ? W - 1 - j : j;
    for (int i = 0; i < H; i++) {
      uint8_t* p = dst + (flip_ud ? H - 1 - i : i) * stride + xx;
      *p = (uint8_t)av1c_clamp(*p + av1c_round2(T[i], 4), 0, 255);
    }
  }
}

// ---- DCT_DCT by lines ---------------------------------------------------------
//
// The 1D passes of the two transforms above, for callers that run the lines
// of a pass in parallel. The results are those of av1c_fwd_txfm2d and
// av1c_inv_txfm2d_add with DCT_DCT.

// Column j of the forward transform of src - pred (two pictures with stride
// ps). Run it for every j < N. Returns the squared error of the column.
AV1C_HD uint32_t av1c_fwd_dct_col(const uint8_t* src, const uint8_t* pred, int ps, int32_t* tmp,
                                  int ts, int n, int j) {
  const int N = 1 << n;
  const int pre = n == 6 ? 0 : 2;
  const int mid = n == 2 ? 0 : (n == 3 ? 1 : (n == 4 ? 2 : (n == 5 ? 4 : 2)));
  int32_t T[64];
  uint32_t sse = 0;
  for (int i = 0; i < N; i++) {
    const int e = src[i * ps + j] - pred[i * ps + j];
    sse += (uint32_t)(e * e);
    T[i] = (int32_t)e << pre;
  }
  av1c_fwd_1d(T, n, TX_1D_DCT);
  for (int i = 0; i < N; i++) tmp[i * ts + j] = av1c_round2(T[i], mid);
  return sse;
}

// Row i of the forward transform, after all columns. Run it for every
// i < min(N, 32).
AV1C_HD void av1c_fwd_dct_row(const int32_t* tmp, int ts, int32_t* coef, int cs, int n, int i) {
  const int N = 1 << n;
  const int tw = N > 32 ? 32 : N;
  const int post = n == 6 ? 2 : 0;
  int32_t T[64];
  for (int j = 0; j < N; j++) T[j] = tmp[i * ts + j];
  av1c_fwd_1d(T, n, TX_1D_DCT);
  for (int j = 0; j < tw; j++) coef[i * cs + j] = av1c_round2(T[j], post);
}

// Row i of the inverse transform. Run it for every i < N.
AV1C_HD void av1c_inv_dct_row(const int32_t* dq, int ds, int32_t* tmp, int ts, int n, int i) {
  const int N = 1 << n;
  const int tw = N > 32 ? 32 : N;
  if (i >= tw) {
    for (int j = 0; j < N; j++) tmp[i * ts + j] = 0;
    return;
  }
  const int32_t lo = -(1 << 15), hi = (1 << 15) - 1;
  int32_t T[64];
  for (int j = 0; j < N; j++) T[j] = j < tw ? dq[i * ds + j] : 0;
  av1c_inv_1d(T, n, TX_1D_DCT, 16);
  for (int j = 0; j < N; j++)
    tmp[i * ts + j] = av1c_clamp(av1c_round2(T[j], av1c_row_shift(n)), lo, hi);
}

// Column j of the inverse transform, after all rows: adds the residual to
// dst. Run it for every j < N.
AV1C_HD void av1c_inv_dct_col_add(const int32_t* tmp, int ts, int n, int j, uint8_t* dst,
                                  int stride) {
  const int N = 1 << n;
  int32_t T[64];
  for (int i = 0; i < N; i++) T[i] = tmp[i * ts + j];
  av1c_inv_1d(T, n, TX_1D_DCT, 16);
  for (int i = 0; i < N; i++) {
    uint8_t* p = dst + i * stride + j;
    *p = (uint8_t)av1c_clamp(*p + av1c_round2(T[i], 4), 0, 255);
  }
}

// ---- any transform type by lines ------------------------------------------------
//
// The same passes for every 1D kind (tx_type_col, tx_type_row): column kind
// `ck` of the forward column pass and the inverse column pass, row kind `rk`
// of the row passes. A FLIPADST column reads its samples bottom up and a
// FLIPADST row right to left; the inverse writes them back that way (section
// 7.12.3). With DCT these are the functions above.

// Column j of the forward transform of src - pred. Returns the squared error
// of the column.
AV1C_HD uint32_t av1c_fwd_col(const uint8_t* src, const uint8_t* pred, int ps, int32_t* tmp, int ts,
                              int n, int j, int ck) {
  if (ck == TX_1D_DCT) return av1c_fwd_dct_col(src, pred, ps, tmp, ts, n, j);
  const int N = 1 << n;
  const int pre = n == 6 ? 0 : 2;
  const int mid = n == 2 ? 0 : (n == 3 ? 1 : (n == 4 ? 2 : (n == 5 ? 4 : 2)));
  int32_t T[64];
  uint32_t sse = 0;
  for (int i = 0; i < N; i++) {
    const int r = ck == TX_1D_FLIPADST ? N - 1 - i : i;
    const int e = src[r * ps + j] - pred[r * ps + j];
    sse += (uint32_t)(e * e);
    T[i] = (int32_t)e << pre;
  }
  av1c_fwd_1d(T, n, av1c_kernel_kind(ck));
  for (int i = 0; i < N; i++) tmp[i * ts + j] = av1c_round2(T[i], mid);
  return sse;
}

// Row i of the forward transform, after all columns.
AV1C_HD void av1c_fwd_row(const int32_t* tmp, int ts, int32_t* coef, int cs, int n, int i, int rk) {
  if (rk == TX_1D_DCT) {
    av1c_fwd_dct_row(tmp, ts, coef, cs, n, i);
    return;
  }
  const int N = 1 << n;
  const int tw = N > 32 ? 32 : N;
  const int post = n == 6 ? 2 : 0;
  int32_t T[64];
  for (int j = 0; j < N; j++) T[j] = tmp[i * ts + (rk == TX_1D_FLIPADST ? N - 1 - j : j)];
  av1c_fwd_1d(T, n, av1c_kernel_kind(rk));
  for (int j = 0; j < tw; j++) coef[i * cs + j] = av1c_round2(T[j], post);
}

// Row i of the inverse transform.
AV1C_HD void av1c_inv_row(const int32_t* dq, int ds, int32_t* tmp, int ts, int n, int i, int rk) {
  if (rk == TX_1D_DCT) {
    av1c_inv_dct_row(dq, ds, tmp, ts, n, i);
    return;
  }
  const int N = 1 << n;
  const int tw = N > 32 ? 32 : N;
  if (i >= tw) {
    for (int j = 0; j < N; j++) tmp[i * ts + j] = 0;
    return;
  }
  const int32_t lo = -(1 << 15), hi = (1 << 15) - 1;
  int32_t T[64];
  for (int j = 0; j < N; j++) T[j] = j < tw ? dq[i * ds + j] : 0;
  av1c_inv_1d(T, n, av1c_kernel_kind(rk), 16);
  for (int j = 0; j < N; j++)
    tmp[i * ts + j] = av1c_clamp(av1c_round2(T[j], av1c_row_shift(n)), lo, hi);
}

// Sample column j of the inverse transform, after all rows: adds the residual
// to dst. With a FLIPADST row kind that is transform column N - 1 - j.
AV1C_HD void av1c_inv_col_add(const int32_t* tmp, int ts, int n, int j, uint8_t* dst, int stride, int ck,
                              int rk) {
  if (ck == TX_1D_DCT && rk != TX_1D_FLIPADST) {
    av1c_inv_dct_col_add(tmp, ts, n, j, dst, stride);
    return;
  }
  const int N = 1 << n;
  const int tj = rk == TX_1D_FLIPADST ? N - 1 - j : j;
  int32_t T[64];
  for (int i = 0; i < N; i++) T[i] = tmp[i * ts + tj];
  av1c_inv_1d(T, n, av1c_kernel_kind(ck), 16);
  for (int i = 0; i < N; i++) {
    uint8_t* p = dst + (ck == TX_1D_FLIPADST ? N - 1 - i : i) * stride + j;
    *p = (uint8_t)av1c_clamp(*p + av1c_round2(T[i], 4), 0, 255);
  }
}

}  // namespace av1c
