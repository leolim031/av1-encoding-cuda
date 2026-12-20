// intra_predict of intra.h for square blocks of 8 to 64 samples with SSE /
// AVX2, for the CPU paths of the encoder. The prediction is that of the
// scalar code bit for bit. `above` and `left` are the edges intra_edges()
// fills, in buffers with 16 bytes to spare on both sides (IntraEdges): the
// vector code reads up to 16 samples past the ones it uses.
#pragma once
#include <cstring>

#include "intra.h"
#include "txfm_avx2.h"

#ifdef AV1C_AVX2
#if !defined(_MSC_VER)
#pragma GCC push_options
#pragma GCC target("avx2")
#endif

namespace av1c {

// 16 samples between e[base] and e[base + 1], `shift` 32nds of the way.
static inline __m128i av1c_dr_blend16(const uint8_t* e, int shift) {
  const __m128i a = _mm_loadu_si128((const __m128i*)e), b = _mm_loadu_si128((const __m128i*)(e + 1));
  const __m128i w = _mm_set1_epi16((short)(((shift) << 8) | (32 - shift)));
  const __m128i r = _mm_set1_epi16(16);
  const __m128i lo = _mm_srli_epi16(_mm_add_epi16(_mm_maddubs_epi16(_mm_unpacklo_epi8(a, b), w), r), 5);
  const __m128i hi = _mm_srli_epi16(_mm_add_epi16(_mm_maddubs_epi16(_mm_unpackhi_epi8(a, b), w), r), 5);
  return _mm_packus_epi16(lo, hi);
}

// dst[i][j] = t[j][i] for an N x N block held with stride 64 in t.
static inline void av1c_transpose_bytes(const uint8_t* t, int N, uint8_t* dst, int stride) {
  for (int i = 0; i < N; i += 8)
    for (int j = 0; j < N; j += 8) {
      // Rows j..j+7 of t, columns i..i+7, become columns j..j+7 of rows i..i+7.
      __m128i r[8];
      for (int k = 0; k < 8; k++) r[k] = _mm_loadl_epi64((const __m128i*)(t + (j + k) * 64 + i));
      const __m128i a0 = _mm_unpacklo_epi8(r[0], r[1]), a1 = _mm_unpacklo_epi8(r[2], r[3]);
      const __m128i a2 = _mm_unpacklo_epi8(r[4], r[5]), a3 = _mm_unpacklo_epi8(r[6], r[7]);
      const __m128i b0 = _mm_unpacklo_epi16(a0, a1), b1 = _mm_unpackhi_epi16(a0, a1);
      const __m128i b2 = _mm_unpacklo_epi16(a2, a3), b3 = _mm_unpackhi_epi16(a2, a3);
      const __m128i c0 = _mm_unpacklo_epi32(b0, b2), c1 = _mm_unpackhi_epi32(b0, b2);
      const __m128i c2 = _mm_unpacklo_epi32(b1, b3), c3 = _mm_unpackhi_epi32(b1, b3);
      _mm_storel_epi64((__m128i*)(dst + (i + 0) * stride + j), c0);
      _mm_storel_epi64((__m128i*)(dst + (i + 1) * stride + j), _mm_srli_si128(c0, 8));
      _mm_storel_epi64((__m128i*)(dst + (i + 2) * stride + j), c1);
      _mm_storel_epi64((__m128i*)(dst + (i + 3) * stride + j), _mm_srli_si128(c1, 8));
      _mm_storel_epi64((__m128i*)(dst + (i + 4) * stride + j), c2);
      _mm_storel_epi64((__m128i*)(dst + (i + 5) * stride + j), _mm_srli_si128(c2, 8));
      _mm_storel_epi64((__m128i*)(dst + (i + 6) * stride + j), c3);
      _mm_storel_epi64((__m128i*)(dst + (i + 7) * stride + j), _mm_srli_si128(c3, 8));
    }
}

// The whole N x N prediction (N = 1 << n, n = 3..6); false when it is left
// to the scalar code.
inline bool intra_predict_avx2(int mode, int angle_delta, int n, int have_left, int have_above,
                               const uint8_t* above, const uint8_t* left, uint8_t* dst, int stride) {
  if (n < 3) return false;
  const int N = 1 << n;
  // A row of 16-sample pieces goes through `row` when the block is narrower.
  uint8_t row[80];
  if (mode == DC_PRED) {
    int v;
    if (have_left && have_above) {
      int sum = 0;
      for (int k = 0; k < N; k++) sum += left[k] + above[k];
      v = (sum + N) / (2 * N);
    } else if (have_left || have_above) {
      const uint8_t* e = have_left ? left : above;
      int sum = 0;
      for (int k = 0; k < N; k++) sum += e[k];
      v = av1c_clamp((sum + (N >> 1)) >> n, 0, 255);
    } else {
      v = 128;
    }
    for (int i = 0; i < N; i++) memset(dst + i * stride, v, N);
    return true;
  }
  if (mode == PAETH_PRED) {
    const __m256i tl = _mm256_set1_epi16(above[-1]);
    for (int j = 0; j < N; j += 16) {
      const __m256i a = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(above + j)));
      const __m256i p_left = _mm256_abs_epi16(_mm256_sub_epi16(a, tl));
      for (int i = 0; i < N; i++) {
        const __m256i l = _mm256_set1_epi16(left[i]);
        const __m256i p_top = _mm256_abs_epi16(_mm256_sub_epi16(l, tl));
        const __m256i p_tl = _mm256_abs_epi16(_mm256_sub_epi16(_mm256_add_epi16(a, l), _mm256_add_epi16(tl, tl)));
        // left if p_left <= p_top and p_left <= p_tl, else above if p_top <= p_tl, else the corner.
        const __m256i not_left = _mm256_or_si256(_mm256_cmpgt_epi16(p_left, p_top), _mm256_cmpgt_epi16(p_left, p_tl));
        const __m256i not_top = _mm256_cmpgt_epi16(p_top, p_tl);
        const __m256i v = _mm256_blendv_epi8(l, _mm256_blendv_epi8(a, tl, not_top), not_left);
        const __m128i out = _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        if (N >= 16) _mm_storeu_si128((__m128i*)(dst + i * stride + j), out);
        else _mm_storel_epi64((__m128i*)(dst + i * stride + j), out);
      }
    }
    return true;
  }
  if (mode == SMOOTH_PRED || mode == SMOOTH_V_PRED || mode == SMOOTH_H_PRED) {
    const uint8_t* w = sm_weights(n);
    uint8_t wpad[80] = {};
    memcpy(wpad, w, N);
    const __m256i c256 = _mm256_set1_epi16(256), r128 = _mm256_set1_epi16(128);
    const __m256i bl = _mm256_set1_epi16(left[N - 1]), ar = _mm256_set1_epi16(above[N - 1]);
    for (int j = 0; j < N; j += 16) {
      const __m256i a = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(above + j)));
      const __m256i wx = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(wpad + j)));
      // The part that does not change down the column.
      const __m256i hx = _mm256_mullo_epi16(_mm256_sub_epi16(c256, wx), ar);
      for (int i = 0; i < N; i++) {
        const __m256i wy = _mm256_set1_epi16(w[i]);
        // Each of the two is at most 255 * 256, as unsigned 16-bit values.
        const __m256i sv = _mm256_add_epi16(_mm256_mullo_epi16(wy, a), _mm256_mullo_epi16(_mm256_sub_epi16(c256, wy), bl));
        const __m256i sh = _mm256_add_epi16(_mm256_mullo_epi16(wx, _mm256_set1_epi16(left[i])), hx);
        __m256i v;
        if (mode == SMOOTH_V_PRED) {
          v = _mm256_srli_epi16(_mm256_add_epi16(sv, r128), 8);
        } else if (mode == SMOOTH_H_PRED) {
          v = _mm256_srli_epi16(_mm256_add_epi16(sh, r128), 8);
        } else {
          // Round2(sv + sh, 9) = (floor((sv + sh) / 2) + 128) >> 8, without the 17th bit.
          const __m256i half = _mm256_add_epi16(_mm256_and_si256(sv, sh), _mm256_srli_epi16(_mm256_xor_si256(sv, sh), 1));
          v = _mm256_srli_epi16(_mm256_add_epi16(half, r128), 8);
        }
        const __m128i out = _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        if (N >= 16) _mm_storeu_si128((__m128i*)(dst + i * stride + j), out);
        else _mm_storel_epi64((__m128i*)(dst + i * stride + j), out);
      }
    }
    return true;
  }

  static const uint8_t mode_to_angle[9] = {0, 90, 180, 45, 135, 113, 157, 203, 67};
  const int p_angle = mode_to_angle[mode] + angle_delta * ANGLE_STEP;
  if (p_angle == 90) {
    for (int i = 0; i < N; i++) memcpy(dst + i * stride, above, N);
    return true;
  }
  if (p_angle == 180) {
    for (int i = 0; i < N; i++) memset(dst + i * stride, left[i], N);
    return true;
  }
  if (p_angle < 90) {
    const int dx = spec::hd::Dr_Intra_Derivative()[p_angle];
    const int max_base_x = 2 * N - 1;
    for (int i = 0; i < N; i++) {
      const int idx = (i + 1) * dx, base = idx >> 6, shift = (idx >> 1) & 0x1F;
      // Samples from the edge, then the last edge sample repeated.
      const int count = av1c_clamp(max_base_x - base, 0, N);
      uint8_t* d = dst + i * stride;
      for (int j = 0; j < count; j += 16) {
        const __m128i v = av1c_dr_blend16(above + base + j, shift);
        if (N >= 16) {
          _mm_storeu_si128((__m128i*)(d + j), v);
        } else {
          _mm_storeu_si128((__m128i*)row, v);
          memcpy(d, row, 8);
        }
      }
      if (count < N) memset(d + count, above[max_base_x], N - count);
    }
    return true;
  }
  if (p_angle > 180) {
    // By columns into t (row j of t is column j), then turned.
    const int dy = spec::hd::Dr_Intra_Derivative()[270 - p_angle];
    uint8_t t[64 * 64 + 16];
    for (int j = 0; j < N; j++) {
      const int idx = (j + 1) * dy, base = idx >> 6, shift = (idx >> 1) & 0x1F;
      for (int i = 0; i < N; i += 16) _mm_storeu_si128((__m128i*)(t + j * 64 + i), av1c_dr_blend16(left + base + i, shift));
    }
    av1c_transpose_bytes(t, N, dst, stride);
    return true;
  }
  // Between 90 and 180: a sample comes from the edge above when its
  // position along it is -1 or more, else from the left edge.
  const int dx = spec::hd::Dr_Intra_Derivative()[180 - p_angle];
  const int dy = spec::hd::Dr_Intra_Derivative()[p_angle - 90];
  if (p_angle <= 135) {
    // By rows: the samples from above are the right part of every row.
    for (int i = 0; i < N; i++) {
      const int off = -(i + 1) * dx, b0 = off >> 6, shift = (off >> 1) & 0x1F;
      const int j0 = av1c_min(-1 - b0, N);
      uint8_t* d = dst + i * stride;
      for (int j = 0; j < j0; j++) {
        const int idx = (i << 6) - (j + 1) * dy, base = idx >> 6, sh = (idx >> 1) & 0x1F;
        d[j] = (uint8_t)av1c_round2(left[base] * (32 - sh) + left[base + 1] * sh, 5);
      }
      for (int j = j0; j < N; j += 16) {
        _mm_storeu_si128((__m128i*)row, av1c_dr_blend16(above + b0 + j, shift));
        memcpy(d + j, row, av1c_min(16, N - j));
      }
    }
    return true;
  }
  // By columns: the samples from the left are the lower part of every column.
  uint8_t t[64 * 64 + 16];
  for (int j = 0; j < N; j++) {
    const int off = -(j + 1) * dy, b0 = off >> 6, shift = (off >> 1) & 0x1F;
    // Rows where the position along the edge above is -1 or more.
    int i0 = 0;
    while (i0 < N && (((j << 6) - (i0 + 1) * dx) >> 6) >= -1) i0++;
    uint8_t* d = t + j * 64;
    for (int i = 0; i < i0; i++) {
      const int idx = (j << 6) - (i + 1) * dx, base = idx >> 6, sh = (idx >> 1) & 0x1F;
      d[i] = (uint8_t)av1c_round2(above[base] * (32 - sh) + above[base + 1] * sh, 5);
    }
    for (int i = i0; i < N; i += 16) {
      _mm_storeu_si128((__m128i*)row, av1c_dr_blend16(left + b0 + i, shift));
      memcpy(d + i, row, av1c_min(16, N - i));
    }
  }
  av1c_transpose_bytes(t, N, dst, stride);
  return true;
}

}  // namespace av1c

#if !defined(_MSC_VER)
#pragma GCC pop_options
#endif
#endif
