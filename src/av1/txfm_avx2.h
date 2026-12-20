// The 2D transforms of txfm.h on AVX2, eight lines of a pass at a time, for
// the CPU paths of the encoder. The results are those of av1c_fwd_txfm2d and
// av1c_inv_txfm2d_add bit for bit; a caller asks av1c_has_avx2() first and
// takes the scalar functions when one of these returns false (sizes and
// transform types it does not cover).
#pragma once
#include <cstring>
#include "txfm.h"

#if (defined(_M_X64) || defined(__x86_64__)) && !defined(__CUDACC__)
#define AV1C_AVX2 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#pragma GCC push_options
#pragma GCC target("avx2")
#endif

namespace av1c {

inline bool av1c_has_avx2() {
#if defined(_MSC_VER)
  static const bool has = [] {
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    // OSXSAVE and AVX, and the system saving the upper halves of the registers.
    if ((r[2] & 0x18000000) != 0x18000000) return false;
    if ((_xgetbv(0) & 6) != 6) return false;
    __cpuidex(r, 7, 0);
    return (r[1] & (1 << 5)) != 0;
  }();
  return has;
#else
  return __builtin_cpu_supports("avx2");
#endif
}

#include "av1c_txfm_avx2_gen.h"

// Rows become columns: m[k] lane l -> m[l] lane k.
static inline void av1c_transpose8_v(__m256i* m) {
  const __m256i a0 = _mm256_unpacklo_epi32(m[0], m[1]), a1 = _mm256_unpackhi_epi32(m[0], m[1]);
  const __m256i a2 = _mm256_unpacklo_epi32(m[2], m[3]), a3 = _mm256_unpackhi_epi32(m[2], m[3]);
  const __m256i a4 = _mm256_unpacklo_epi32(m[4], m[5]), a5 = _mm256_unpackhi_epi32(m[4], m[5]);
  const __m256i a6 = _mm256_unpacklo_epi32(m[6], m[7]), a7 = _mm256_unpackhi_epi32(m[6], m[7]);
  const __m256i b0 = _mm256_unpacklo_epi64(a0, a2), b1 = _mm256_unpackhi_epi64(a0, a2);
  const __m256i b2 = _mm256_unpacklo_epi64(a1, a3), b3 = _mm256_unpackhi_epi64(a1, a3);
  const __m256i b4 = _mm256_unpacklo_epi64(a4, a6), b5 = _mm256_unpackhi_epi64(a4, a6);
  const __m256i b6 = _mm256_unpacklo_epi64(a5, a7), b7 = _mm256_unpackhi_epi64(a5, a7);
  m[0] = _mm256_permute2x128_si256(b0, b4, 0x20);
  m[1] = _mm256_permute2x128_si256(b1, b5, 0x20);
  m[2] = _mm256_permute2x128_si256(b2, b6, 0x20);
  m[3] = _mm256_permute2x128_si256(b3, b7, 0x20);
  m[4] = _mm256_permute2x128_si256(b0, b4, 0x31);
  m[5] = _mm256_permute2x128_si256(b1, b5, 0x31);
  m[6] = _mm256_permute2x128_si256(b2, b6, 0x31);
  m[7] = _mm256_permute2x128_si256(b3, b7, 0x31);
}

static inline bool av1c_kind_v(int kind, int n) {
  return n >= 3 && (kind == TX_1D_DCT || ((kind == TX_1D_ADST || kind == TX_1D_FLIPADST) && n <= 4) ||
                    (kind == TX_1D_IDTX && n <= 5));
}

// The identity transforms (the forward ones are the same).
static inline void av1c_identity_v(__m256i* T, int n) {
  const int N = 1 << n;
  if (n == 4) {
    const __m256i mul = _mm256_set1_epi32(11586), rnd = _mm256_set1_epi32(2048);
    for (int i = 0; i < N; i++) T[i] = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(T[i], mul), rnd), 12);
  } else {
    for (int i = 0; i < N; i++) T[i] = _mm256_slli_epi32(T[i], n == 3 ? 1 : 2);
  }
}

static inline void av1c_reverse_v(__m256i* T, int N) {
  for (int i = 0; i < N / 2; i++) {
    const __m256i t = T[i];
    T[i] = T[N - 1 - i];
    T[N - 1 - i] = t;
  }
}

// (FLIPADST runs the ADST: the callers flip.)
static inline void av1c_fwd_1d_v(__m256i* T, int n, int kind) {
  if (kind == TX_1D_IDTX) {
    av1c_identity_v(T, n);
  } else if (kind == TX_1D_DCT) {
    switch (n) {
      case 3: av1c_fdct8_v(T); break;
      case 4: av1c_fdct16_v(T); break;
      case 5: av1c_fdct32_v(T); break;
      default: av1c_fdct64_v(T); break;
    }
  } else if (n == 3) {
    av1c_fadst8_v(T);
  } else {
    av1c_fadst16_v(T);
  }
}

static inline void av1c_inv_1d_v(__m256i* T, int n, int kind, int r) {
  if (kind == TX_1D_IDTX) {
    av1c_identity_v(T, n);
  } else if (kind == TX_1D_DCT) {
    switch (n) {
      case 3: av1c_idct8_v(T, r); break;
      case 4: av1c_idct16_v(T, r); break;
      case 5: av1c_idct32_v(T, r); break;
      default: av1c_idct64_v(T, r); break;
    }
  } else if (n == 3) {
    av1c_iadst8_v(T, r);
  } else {
    av1c_iadst16_v(T, r);
  }
}

static inline __m256i av1c_round2_v(__m256i v, int n) {
  return n ? _mm256_srai_epi32(_mm256_add_epi32(v, _mm256_set1_epi32(1 << (n - 1))), n) : v;
}

// av1c_fwd_txfm2d with contiguous buffers. The residual is at most 255 in
// size, so the values of the column pass stay under 1020 * 32 (the 64-point
// transform takes it unscaled: 255 * 64) and those of the row pass under
// 4080 * 64, which times the largest pair of factors (5793) fits in 32 bits.
inline bool av1c_fwd_txfm2d_avx2(const int16_t* resid, int32_t* coef, int32_t* tmp, int n, int tx_type) {
  const int ckind = tx_type_col(tx_type), rkind = tx_type_row(tx_type);
  if (!av1c_kind_v(ckind, n) || !av1c_kind_v(rkind, n)) return false;
  const int N = 1 << n;
  const int tw = N > 32 ? 32 : N;
  const int pre = n == 6 ? 0 : 2;
  const int mid = n == 2 ? 0 : (n == 3 ? 1 : (n == 4 ? 2 : (n == 5 ? 4 : 2)));
  const int post = n == 6 ? 2 : 0;
  __m256i T[64];
  for (int j = 0; j < N; j += 8) {
    for (int i = 0; i < N; i++)
      T[i] = _mm256_slli_epi32(
          _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(resid + (ckind == TX_1D_FLIPADST ? N - 1 - i : i) * N + j))), pre);
    av1c_fwd_1d_v(T, n, ckind);
    for (int i = 0; i < N; i++) _mm256_storeu_si256((__m256i*)(tmp + i * N + j), av1c_round2_v(T[i], mid));
  }
  for (int i = 0; i < tw; i += 8) {
    for (int j = 0; j < N; j += 8) {
      for (int k = 0; k < 8; k++) T[j + k] = _mm256_loadu_si256((const __m256i*)(tmp + (i + k) * N + j));
      av1c_transpose8_v(T + j);
    }
    if (rkind == TX_1D_FLIPADST) av1c_reverse_v(T, N);
    av1c_fwd_1d_v(T, n, rkind);
    for (int j = 0; j < tw; j += 8) {
      av1c_transpose8_v(T + j);
      for (int k = 0; k < 8; k++)
        _mm256_storeu_si256((__m256i*)(coef + (i + k) * tw + j), av1c_round2_v(T[j + k], post));
    }
  }
  return true;
}

// av1c_inv_txfm2d_add with contiguous buffers.
inline bool av1c_inv_txfm2d_add_avx2(const int32_t* dq, int32_t* tmp, int n, int tx_type, uint8_t* dst,
                                     int stride) {
  const int ckind = tx_type_col(tx_type), rkind = tx_type_row(tx_type);
  if (!av1c_kind_v(ckind, n) || !av1c_kind_v(rkind, n)) return false;
  const int N = 1 << n;
  const int tw = N > 32 ? 32 : N;
  const int row_shift = av1c_row_shift(n);
  const bool flip_lr = rkind == TX_1D_FLIPADST;
  const __m256i rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
  const __m256i lo = _mm256_set1_epi32(-(1 << 15)), hi = _mm256_set1_epi32((1 << 15) - 1);
  __m256i T[64];
  for (int i = 0; i < tw; i += 8) {
    for (int j = 0; j < tw; j += 8) {
      for (int k = 0; k < 8; k++) T[j + k] = _mm256_loadu_si256((const __m256i*)(dq + (i + k) * tw + j));
      av1c_transpose8_v(T + j);
    }
    for (int j = tw; j < N; j++) T[j] = _mm256_setzero_si256();
    av1c_inv_1d_v(T, n, rkind, 16);
    for (int j = 0; j < N; j += 8) {
      for (int k = 0; k < 8; k++)
        T[j + k] = _mm256_min_epi32(_mm256_max_epi32(av1c_round2_v(T[j + k], row_shift), lo), hi);
      av1c_transpose8_v(T + j);
      for (int k = 0; k < 8; k++) _mm256_storeu_si256((__m256i*)(tmp + (i + k) * N + j), T[j + k]);
    }
  }
  for (int j = 0; j < N; j += 8) {
    for (int i = 0; i < tw; i++) T[i] = _mm256_loadu_si256((const __m256i*)(tmp + i * N + j));
    for (int i = tw; i < N; i++) T[i] = _mm256_setzero_si256();
    av1c_inv_1d_v(T, n, ckind, 16);
    for (int i = 0; i < N; i++) {
      // Flipped: the lines from the bottom, the columns from the right.
      uint8_t* p = dst + (ckind == TX_1D_FLIPADST ? N - 1 - i : i) * stride + (flip_lr ? N - 8 - j : j);
      __m256i t = av1c_round2_v(T[i], 4);
      if (flip_lr) t = _mm256_permutevar8x32_epi32(t, rev);
      const __m256i v = _mm256_add_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)p)), t);
      const __m128i w = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
      _mm_storel_epi64((__m128i*)p, _mm_packus_epi16(w, w));
    }
  }
  return true;
}

// av1c_fwd_txfm2d_rect with contiguous buffers (coefficients in rows of
// min(width, 32), tmp in rows of the width), for sides of 8 samples and more.
// What the row pass holds times 2896 fits in 32 bits (see above).
inline bool av1c_fwd_txfm2d_rect_avx2(const int16_t* resid, int32_t* coef, int32_t* tmp, int wl, int hl,
                                      int tx_type) {
  const int ckind = tx_type_col(tx_type), rkind = tx_type_row(tx_type);
  if (!av1c_kind_v(ckind, hl) || !av1c_kind_v(rkind, wl)) return false;
  const int W = 1 << wl, H = 1 << hl;
  const int tw = W > 32 ? 32 : W, th = H > 32 ? 32 : H;
  const int sum = wl + hl;
  const int mid = sum <= 5 ? 0 : (sum <= 7 ? 1 : (sum <= 9 ? 2 : 3));
  const int post = sum <= 7 ? 0 : (sum <= 9 ? 1 : 2);
  const __m256i scale = _mm256_set1_epi32(2896), half = _mm256_set1_epi32(1 << (11 + post));
  __m256i T[64];
  for (int j = 0; j < W; j += 8) {
    for (int i = 0; i < H; i++)
      T[i] = _mm256_slli_epi32(
          _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(resid + (ckind == TX_1D_FLIPADST ? H - 1 - i : i) * W + j))), 2);
    av1c_fwd_1d_v(T, hl, ckind);
    for (int i = 0; i < th; i++) _mm256_storeu_si256((__m256i*)(tmp + i * W + j), av1c_round2_v(T[i], mid));
  }
  for (int i = 0; i < th; i += 8) {
    for (int j = 0; j < W; j += 8) {
      for (int k = 0; k < 8; k++) T[j + k] = _mm256_loadu_si256((const __m256i*)(tmp + (i + k) * W + j));
      av1c_transpose8_v(T + j);
    }
    if (rkind == TX_1D_FLIPADST) av1c_reverse_v(T, W);
    av1c_fwd_1d_v(T, wl, rkind);
    for (int j = 0; j < tw; j += 8) {
      av1c_transpose8_v(T + j);
      for (int k = 0; k < 8; k++)
        _mm256_storeu_si256((__m256i*)(coef + (i + k) * tw + j),
                            _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(T[j + k], scale), half), 12 + post));
    }
  }
  return true;
}

// av1c_inv_txfm2d_add_rect with contiguous buffers, for the same sizes.
inline bool av1c_inv_txfm2d_add_rect_avx2(const int32_t* dq, int32_t* tmp, int wl, int hl, int tx_type,
                                          uint8_t* dst, int stride) {
  const int ckind = tx_type_col(tx_type), rkind = tx_type_row(tx_type);
  if (!av1c_kind_v(ckind, hl) || !av1c_kind_v(rkind, wl)) return false;
  const int W = 1 << wl, H = 1 << hl;
  const int tw = W > 32 ? 32 : W, th = H > 32 ? 32 : H;
  const int row_shift = av1c_row_shift_rect(wl, hl);
  const bool flip_lr = rkind == TX_1D_FLIPADST;
  const __m256i rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
  const __m256i lo = _mm256_set1_epi32(-(1 << 15)), hi = _mm256_set1_epi32((1 << 15) - 1);
  const __m256i scale = _mm256_set1_epi32(2896), half = _mm256_set1_epi32(1 << 11);
  __m256i T[64];
  for (int i = 0; i < th; i += 8) {
    for (int j = 0; j < tw; j += 8) {
      for (int k = 0; k < 8; k++)
        T[j + k] = _mm256_srai_epi32(
            _mm256_add_epi32(_mm256_mullo_epi32(_mm256_loadu_si256((const __m256i*)(dq + (i + k) * tw + j)), scale), half), 12);
      av1c_transpose8_v(T + j);
    }
    for (int j = tw; j < W; j++) T[j] = _mm256_setzero_si256();
    av1c_inv_1d_v(T, wl, rkind, 16);
    for (int j = 0; j < W; j += 8) {
      for (int k = 0; k < 8; k++)
        T[j + k] = _mm256_min_epi32(_mm256_max_epi32(av1c_round2_v(T[j + k], row_shift), lo), hi);
      av1c_transpose8_v(T + j);
      for (int k = 0; k < 8; k++) _mm256_storeu_si256((__m256i*)(tmp + (i + k) * W + j), T[j + k]);
    }
  }
  for (int j = 0; j < W; j += 8) {
    for (int i = 0; i < th; i++) T[i] = _mm256_loadu_si256((const __m256i*)(tmp + i * W + j));
    for (int i = th; i < H; i++) T[i] = _mm256_setzero_si256();
    av1c_inv_1d_v(T, hl, ckind, 16);
    for (int i = 0; i < H; i++) {
      uint8_t* p = dst + (ckind == TX_1D_FLIPADST ? H - 1 - i : i) * stride + (flip_lr ? W - 8 - j : j);
      __m256i t = av1c_round2_v(T[i], 4);
      if (flip_lr) t = _mm256_permutevar8x32_epi32(t, rev);
      const __m256i v = _mm256_add_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)p)), t);
      const __m128i w = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
      _mm_storel_epi64((__m128i*)p, _mm_packus_epi16(w, w));
    }
  }
  return true;
}

// av1c_quantize of the `count` coefficients at coef with the quantizer q,
// then again with the rounding `round_one` for the levels that came out as
// one (the caller quantizes the DC coefficient itself). The division is done
// in doubles, which is exact for integers of this size.
inline void av1c_quantize_avx2(const int32_t* coef, int32_t* lv, int count, int q, int dq_shift, int round_q8,
                               int round_one) {
  const __m256d qd = _mm256_set1_pd((double)q);
  const __m128i ra = _mm_set1_epi32((int)(((uint32_t)q * (uint32_t)round_q8) >> 8));
  const __m128i rb = _mm_set1_epi32((int)(((uint32_t)q * (uint32_t)round_one) >> 8));
  const __m128i one = _mm_set1_epi32(1);
  for (int k = 0; k < count; k += 4) {
    const __m128i c = _mm_loadu_si128((const __m128i*)(coef + k));
    const __m128i a = _mm_slli_epi32(_mm_abs_epi32(c), dq_shift);
    __m128i l = _mm256_cvttpd_epi32(_mm256_div_pd(_mm256_cvtepi32_pd(_mm_add_epi32(a, ra)), qd));
    if (round_one != round_q8) {
      const __m128i l1 = _mm256_cvttpd_epi32(_mm256_div_pd(_mm256_cvtepi32_pd(_mm_add_epi32(a, rb)), qd));
      l = _mm_blendv_epi8(l, l1, _mm_cmpeq_epi32(l, one));
    }
    _mm_storeu_si128((__m128i*)(lv + k), _mm_sign_epi32(l, c));
  }
}

// av1c_dequantize of `count` levels.
inline void av1c_dequantize_avx2(const int32_t* lv, int32_t* dq, int count, int q, int dq_shift) {
  const __m256i qv = _mm256_set1_epi32(q), mask = _mm256_set1_epi32(0xFFFFFF);
  const __m256i lo = _mm256_set1_epi32(-32768), hi = _mm256_set1_epi32(32767);
  for (int k = 0; k < count; k += 8) {
    const __m256i d = _mm256_mullo_epi32(_mm256_loadu_si256((const __m256i*)(lv + k)), qv);
    const __m256i a = _mm256_srli_epi32(_mm256_and_si256(_mm256_abs_epi32(d), mask), dq_shift);
    _mm256_storeu_si256((__m256i*)(dq + k), _mm256_min_epi32(_mm256_max_epi32(_mm256_sign_epi32(a, d), lo), hi));
  }
}

// For rate-distortion optimized quantization: of `count` coefficients and
// their levels, mag[k] = min(|level|, 15) and low[k] = 1 where the level is
// not zero and the coefficient lies in the lowest quarter of its interval
// (4 * ((|coef| << dq_shift) - |level| * q) < -q).
inline void av1c_rdoq_scan_avx2(const int32_t* coef, const int32_t* lv, int count, int q, int dq_shift,
                                uint8_t* mag, uint8_t* low) {
  const __m256i qv = _mm256_set1_epi32(q), nq = _mm256_set1_epi32(-q), c15 = _mm256_set1_epi32(15);
  const __m256i zero = _mm256_setzero_si256();
  const __m256i pick = _mm256_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                                        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
  for (int k = 0; k < count; k += 8) {
    const __m256i l = _mm256_abs_epi32(_mm256_loadu_si256((const __m256i*)(lv + k)));
    const __m256i a = _mm256_slli_epi32(_mm256_abs_epi32(_mm256_loadu_si256((const __m256i*)(coef + k))), dq_shift);
    const __m256i d4 = _mm256_slli_epi32(_mm256_sub_epi32(a, _mm256_mullo_epi32(l, qv)), 2);
    const __m256i is_low = _mm256_and_si256(_mm256_cmpgt_epi32(nq, d4), _mm256_cmpgt_epi32(l, zero));
    const __m256i m = _mm256_shuffle_epi8(_mm256_min_epi32(l, c15), pick);
    const __m256i w = _mm256_shuffle_epi8(_mm256_srli_epi32(is_low, 31), pick);
    const int m0 = _mm_cvtsi128_si32(_mm256_castsi256_si128(m)), m1 = _mm_cvtsi128_si32(_mm256_extracti128_si256(m, 1));
    const int w0 = _mm_cvtsi128_si32(_mm256_castsi256_si128(w)), w1 = _mm_cvtsi128_si32(_mm256_extracti128_si256(w, 1));
    memcpy(mag + k, &m0, 4);
    memcpy(mag + k + 4, &m1, 4);
    memcpy(low + k, &w0, 4);
    memcpy(low + k + 4, &w1, 4);
  }
}

}  // namespace av1c

#if !defined(_MSC_VER)
#pragma GCC pop_options
#endif
#endif
