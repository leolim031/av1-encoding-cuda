// Inter prediction of whole blocks with AVX2, for the decisions the entropy
// coder makes on the CPU (inter_rd). The samples are those of
// ik_predict_piece / ik_predict_piece16 / ik_comp_mean of
// enc/inter_kernels.h, bit for bit: the same two filter passes, with all
// eight taps (the outer ones are zero where the kernels skip them).
#pragma once
#include <cstdint>
#include <cstring>

#include "txfm_avx2.h"

namespace av1c {

// The plain code of av1c_mc_avx2 below, for any w and h up to 64: the
// prediction of w x h samples at (x, y) of a plane from the reference plane
// `ref` for a vector of (dx16, dy16) sixteenths of a sample, with the taps
// fh and fv of the phases dx16 & 15 and dy16 & 15 (which may be of
// different filters: a region at most 4 samples wide or high takes the
// short ones in that direction only). Samples outside the plane repeat its
// edge.
static inline void av1c_mc_scalar(const uint8_t* ref, int stride, int last_x, int last_y, int x, int y, int w,
                                  int h, int dx16, int dy16, const int16_t* fh, const int16_t* fv, uint8_t* out,
                                  int ostride) {
  const int ix = x + (dx16 >> 4), iy = y + (dy16 >> 4);
  int16_t mid[71 * 64];
  for (int r = 0; r < h + 7; r++) {
    const int yy = iy - 3 + r;
    const uint8_t* row = ref + (size_t)(yy < 0 ? 0 : (yy > last_y ? last_y : yy)) * stride;
    for (int c = 0; c < w; c++) {
      int s = 0;
      for (int t = 0; t < 8; t++) {
        const int xx = ix - 3 + c + t;
        s += fh[t] * row[xx < 0 ? 0 : (xx > last_x ? last_x : xx)];
      }
      mid[r * 64 + c] = (int16_t)((s + 4) >> 3);
    }
  }
  for (int r = 0; r < h; r++)
    for (int c = 0; c < w; c++) {
      int s = 0;
      for (int t = 0; t < 8; t++) s += fv[t] * mid[(r + t) * 64 + c];
      s = (s + 1024) >> 11;
      out[(ptrdiff_t)r * ostride + c] = (uint8_t)(s < 0 ? 0 : (s > 255 ? 255 : s));
    }
}

// The same at the precision compound prediction keeps (16 times the samples,
// not clipped), to out with stride 64, and the mean of two such predictions
// as samples: the plain code of av1c_mc16_avx2 and av1c_mc_mean_avx2.
static inline void av1c_mc16_scalar(const uint8_t* ref, int stride, int last_x, int last_y, int x, int y, int w,
                                    int h, int dx16, int dy16, const int16_t* fh, const int16_t* fv, int16_t* out) {
  const int ix = x + (dx16 >> 4), iy = y + (dy16 >> 4);
  int16_t mid[71 * 64];
  for (int r = 0; r < h + 7; r++) {
    const int yy = iy - 3 + r;
    const uint8_t* row = ref + (size_t)(yy < 0 ? 0 : (yy > last_y ? last_y : yy)) * stride;
    for (int c = 0; c < w; c++) {
      int s = 0;
      for (int t = 0; t < 8; t++) {
        const int xx = ix - 3 + c + t;
        s += fh[t] * row[xx < 0 ? 0 : (xx > last_x ? last_x : xx)];
      }
      mid[r * 64 + c] = (int16_t)((s + 4) >> 3);
    }
  }
  for (int r = 0; r < h; r++)
    for (int c = 0; c < w; c++) {
      int s = 0;
      for (int t = 0; t < 8; t++) s += fv[t] * mid[(r + t) * 64 + c];
      out[r * 64 + c] = (int16_t)((s + 64) >> 7);
    }
}
static inline void av1c_mc_mean_scalar(const int16_t* a, const int16_t* b, int w, int h, uint8_t* out, int ostride) {
  for (int r = 0; r < h; r++)
    for (int c = 0; c < w; c++) {
      const int s = (a[r * 64 + c] + b[r * 64 + c] + 16) >> 5;
      out[(ptrdiff_t)r * ostride + c] = (uint8_t)(s < 0 ? 0 : (s > 255 ? 255 : s));
    }
}

}  // namespace av1c

#ifdef AV1C_AVX2
#if !defined(_MSC_VER)
#pragma GCC push_options
#pragma GCC target("avx2")
#endif

namespace av1c {

// The horizontal pass and what it reads: h + 7 rows of w (a multiple of 4,
// at most 64) intermediate samples to mid (stride 64), row 0 being row
// iy - 3 of the reference. fh and fv are the eight taps of the two phases.
// Returns nothing; samples outside the plane repeat its edge.
static inline void av1c_mc_mid(const uint8_t* ref, int stride, int last_x, int last_y, int ix, int iy, int w,
                               int h, const int16_t* fh, int16_t* mid) {
  const int w16 = (w + 15) & ~15, rows = h + 7;
  uint8_t tmp[71 * 96];
  const uint8_t* p = ref + (ptrdiff_t)(iy - 3) * stride + (ix - 3);
  int ps = stride;
  if (ix - 3 < 0 || iy - 3 < 0 || ix - 3 + w16 + 7 > last_x + 1 || iy + h + 3 > last_y) {
    for (int r = 0; r < rows; r++) {
      const int yy = iy - 3 + r;
      const uint8_t* row = ref + (size_t)(yy < 0 ? 0 : (yy > last_y ? last_y : yy)) * stride;
      for (int c = 0; c < w + 7; c++) {
        const int xx = ix - 3 + c;
        tmp[r * 96 + c] = row[xx < 0 ? 0 : (xx > last_x ? last_x : xx)];
      }
    }
    p = tmp;
    ps = 96;
  }
  if (fh[3] == 128) {  // a whole sample: round2(128 * p, 3)
    for (int r = 0; r < rows; r++)
      for (int c = 0; c < w16; c += 16)
        _mm256_storeu_si256((__m256i*)(mid + r * 64 + c),
                            _mm256_slli_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p + (ptrdiff_t)r * ps + c + 3))), 4));
    return;
  }
  __m256i k[4];
  for (int i = 0; i < 4; i++) k[i] = _mm256_set1_epi32((int)(uint16_t)fh[2 * i] | ((int)fh[2 * i + 1] << 16));
  const __m256i round = _mm256_set1_epi32(4);
  for (int r = 0; r < rows; r++) {
    const uint8_t* q = p + (ptrdiff_t)r * ps;
    for (int c = 0; c < w16; c += 16) {
      __m256i lo = round, hi = round;
      for (int i = 0; i < 4; i++) {
        const __m256i a = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(q + c + 2 * i)));
        const __m256i b = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(q + c + 2 * i + 1)));
        lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), k[i]));
        hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), k[i]));
      }
      _mm256_storeu_si256((__m256i*)(mid + r * 64 + c),
                          _mm256_packs_epi32(_mm256_srai_epi32(lo, 3), _mm256_srai_epi32(hi, 3)));
    }
  }
}

// 16 samples of the vertical pass at column c of row r, rounded by `shift`
// bits, as 16-bit values.
static inline __m256i av1c_mc_col16(const int16_t* mid, int r, int c, const __m256i* k, int shift) {
  const __m256i round = _mm256_set1_epi32(1 << (shift - 1));
  __m256i lo = round, hi = round;
  for (int i = 0; i < 4; i++) {
    const __m256i a = _mm256_loadu_si256((const __m256i*)(mid + (r + 2 * i) * 64 + c));
    const __m256i b = _mm256_loadu_si256((const __m256i*)(mid + (r + 2 * i + 1) * 64 + c));
    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), k[i]));
    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), k[i]));
  }
  const __m128i s = _mm_cvtsi32_si128(shift);
  return _mm256_packs_epi32(_mm256_sra_epi32(lo, s), _mm256_sra_epi32(hi, s));
}

static inline void av1c_mc_store(__m256i v16, uint8_t* out, int w, int c) {
  const __m128i b = _mm256_castsi256_si128(_mm256_permute4x64_epi64(_mm256_packus_epi16(v16, v16), 0xD8));
  if (w - c >= 16) {
    _mm_storeu_si128((__m128i*)(out + c), b);
  } else {
    uint8_t t[16];
    _mm_storeu_si128((__m128i*)t, b);
    memcpy(out + c, t, (size_t)(w - c));
  }
}

// The prediction of the w x h samples (multiples of 4, at most 64) at (x, y)
// of a plane from the reference plane `ref`, for a vector of (dx16, dy16)
// sixteenths of a sample; fh and fv are the taps of the phases dx16 & 15 and
// dy16 & 15 of the block's filter.
// (w and h may be any size up to 64 here.)
static inline void av1c_mc_avx2(const uint8_t* ref, int stride, int last_x, int last_y, int x, int y, int w,
                                int h, int dx16, int dy16, const int16_t* fh, const int16_t* fv, uint8_t* out,
                                int ostride) {
  const int ix = x + (dx16 >> 4), iy = y + (dy16 >> 4);
  if (!((dx16 | dy16) & 15) && ix >= 0 && iy >= 0 && ix + w - 1 <= last_x && iy + h - 1 <= last_y) {
    for (int r = 0; r < h; r++) memcpy(out + (ptrdiff_t)r * ostride, ref + (size_t)(iy + r) * stride + ix, (size_t)w);
    return;
  }
  alignas(32) int16_t mid[71 * 64];
  av1c_mc_mid(ref, stride, last_x, last_y, ix, iy, w, h, fh, mid);
  __m256i k[4];
  for (int i = 0; i < 4; i++) k[i] = _mm256_set1_epi32((int)(uint16_t)fv[2 * i] | ((int)fv[2 * i + 1] << 16));
  for (int r = 0; r < h; r++)
    for (int c = 0; c < w; c += 16) av1c_mc_store(av1c_mc_col16(mid, r, c, k, 11), out + (ptrdiff_t)r * ostride, w, c);
}

// The same at the precision compound prediction keeps (16 times the
// samples, not clipped), to out with stride 64; whole rows of 16 are written.
static inline void av1c_mc16_avx2(const uint8_t* ref, int stride, int last_x, int last_y, int x, int y, int w,
                                  int h, int dx16, int dy16, const int16_t* fh, const int16_t* fv, int16_t* out) {
  const int ix = x + (dx16 >> 4), iy = y + (dy16 >> 4);
  alignas(32) int16_t mid[71 * 64];
  av1c_mc_mid(ref, stride, last_x, last_y, ix, iy, w, h, fh, mid);
  __m256i k[4];
  for (int i = 0; i < 4; i++) k[i] = _mm256_set1_epi32((int)(uint16_t)fv[2 * i] | ((int)fv[2 * i + 1] << 16));
  for (int r = 0; r < h; r++)
    for (int c = 0; c < w; c += 16)
      _mm256_storeu_si256((__m256i*)(out + r * 64 + c), av1c_mc_col16(mid, r, c, k, 7));
}

// The mean of two such predictions as samples.
static inline void av1c_mc_mean_avx2(const int16_t* a, const int16_t* b, int w, int h, uint8_t* out, int ostride) {
  const __m256i round = _mm256_set1_epi16(16);
  for (int r = 0; r < h; r++)
    for (int c = 0; c < w; c += 16) {
      const __m256i s = _mm256_add_epi16(_mm256_loadu_si256((const __m256i*)(a + r * 64 + c)),
                                         _mm256_loadu_si256((const __m256i*)(b + r * 64 + c)));
      av1c_mc_store(_mm256_srai_epi16(_mm256_add_epi16(s, round), 5), out + (ptrdiff_t)r * ostride, w, c);
    }
}

}  // namespace av1c

#if !defined(_MSC_VER)
#pragma GCC pop_options
#endif
#endif  // AV1C_AVX2
