// Checks the AVX2 kernels of the CPU paths against the scalar code they
// stand for, on random input: the 2D transforms and the quantizer
// (src/av1/txfm_avx2.h) and intra prediction (src/av1/intra_avx2.h). Prints
// what differs; returns 0 when nothing does.
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "av1/intra.h"
#include "av1/intra_avx2.h"
#include "av1/quant.h"
#include "av1/txfm.h"
#include "av1/txfm_avx2.h"

using namespace av1c;

static uint32_t rng_state = 12345;
static uint32_t rnd() {
  rng_state = rng_state * 1664525u + 1013904223u;
  return rng_state >> 8;
}

int main() {
#ifndef AV1C_AVX2
  printf("simd_check: no AVX2 code in this build\n");
  return 0;
#else
  if (!av1c_has_avx2()) {
    printf("simd_check: this CPU has no AVX2\n");
    return 0;
  }
  static int16_t resid[64 * 64];
  static int32_t c0[32 * 32], c1[32 * 32], t0[64 * 64], t1[64 * 64], d[32 * 32], l0[32 * 32], l1[32 * 32];
  static uint8_t p0[64 * 64], p1[64 * 64];
  static const int types[4] = {DCT_DCT, ADST_DCT, DCT_ADST, ADST_ADST};
  int bad = 0, done = 0;
  for (int n = 3; n <= 6; n++) {
    const int N = 1 << n, tw = N > 32 ? 32 : N;
    for (int type : types) {
      if (type != DCT_DCT && n > 4) continue;
      for (int it = 0; it < 400; it++) {
        // Residuals of every size, the extremes included.
        const int kind = it % 5, amp = 1 + (int)(rnd() % 255);
        for (int i = 0; i < N * N; i++) {
          int v = kind == 0 ? 255 : (kind == 1 ? -255 : (kind == 2 ? ((i ^ (i >> n)) & 1 ? 255 : -255)
                                                                   : (int)(rnd() % (2 * amp + 1)) - amp));
          resid[i] = (int16_t)v;
        }
        av1c_fwd_txfm2d(resid, c0, t0, n, type);
        if (!av1c_fwd_txfm2d_avx2(resid, c1, t1, n, type)) {
          printf("forward %dx%d type %d: not covered\n", N, N, type);
          bad++;
          break;
        }
        if (memcmp(c0, c1, sizeof(int32_t) * tw * tw)) {
          printf("forward %dx%d type %d differs (input kind %d)\n", N, N, type, kind);
          bad++;
          break;
        }
        // The quantizer, with a quantizer step of every size.
        const int q = 4 + (int)(rnd() % 1333), shift = dq_shift_for(n), round_one = 40 + (int)(rnd() % 80);
        for (int k = 0; k < tw * tw; k++) {
          l0[k] = av1c_quantize(c0[k], q, shift, 96);
          if (av1c_abs(l0[k]) == 1) l0[k] = av1c_quantize(c0[k], q, shift, round_one);
        }
        av1c_quantize_avx2(c0, l1, tw * tw, q, shift, 96, round_one);
        if (memcmp(l0, l1, sizeof(int32_t) * tw * tw)) {
          printf("quantizer differs (q %d, shift %d)\n", q, shift);
          bad++;
          break;
        }
        for (int k = 0; k < tw * tw; k++) d[k] = av1c_dequantize(l0[k], q, shift);
        av1c_dequantize_avx2(l0, t1, tw * tw, q, shift);
        if (memcmp(d, t1, sizeof(int32_t) * tw * tw)) {
          printf("dequantizer differs (q %d, shift %d)\n", q, shift);
          bad++;
          break;
        }
        // What the rate-distortion optimized quantizer takes from the levels nearest to the coefficients.
        {
          static uint8_t m0[32 * 32], w0[32 * 32], m1[32 * 32], w1[32 * 32];
          for (int k = 0; k < tw * tw; k++) {
            l0[k] = av1c_quantize(c0[k], q, shift, 128);
            const int level = av1c_abs(l0[k]);
            m0[k] = (uint8_t)av1c_min(level, 15);
            w0[k] = level && 4 * ((av1c_abs(c0[k]) << shift) - level * q) < -q;
          }
          av1c_rdoq_scan_avx2(c0, l0, tw * tw, q, shift, m1, w1);
          if (memcmp(m0, m1, tw * tw) || memcmp(w0, w1, tw * tw)) {
            printf("rdoq scan differs (q %d, shift %d)\n", q, shift);
            bad++;
            break;
          }
          for (int k = 0; k < tw * tw; k++) l0[k] = av1c_quantize(c0[k], q, shift, 96);
        }
        // The inverse, of those coefficients and of arbitrary ones.
        if (it & 1)
          for (int k = 0; k < tw * tw; k++) d[k] = (int)(rnd() % 65536) - 32768;
        for (int i = 0; i < N * N; i++) p0[i] = p1[i] = (uint8_t)rnd();
        av1c_inv_txfm2d_add(d, t0, n, type, p0, N);
        if (!av1c_inv_txfm2d_add_avx2(d, t1, n, type, p1, N) || memcmp(p0, p1, N * N)) {
          printf("inverse %dx%d type %d differs\n", N, N, type);
          bad++;
          break;
        }
        done++;
      }
    }
  }
  // Intra prediction: every mode and angle, with the edges intra_edges() makes.
  {
    static uint8_t plane[160 * 160];
    static uint8_t ea[INTRA_EDGE_MAX + 32], el[INTRA_EDGE_MAX + 32];
    for (int n = 3; n <= 6; n++) {
      const int N = 1 << n;
      for (int it = 0; it < 60; it++) {
        const int kind = it % 3;
        for (int i = 0; i < 160 * 160; i++) plane[i] = kind == 0 ? (uint8_t)rnd() : (kind == 1 ? (uint8_t)(rnd() % 2 * 255) : (uint8_t)(100 + rnd() % 8));
        // Garbage where the edges do not reach, so that reading it shows.
        for (int i = 0; i < (int)sizeof(ea); i++) ea[i] = (uint8_t)rnd(), el[i] = (uint8_t)rnd();
        const int have_left = (it >> 1) & 1 || it > 8, have_above = it & 1 || it > 8;
        intra_edges(plane, 160, 20, 20, N, N, have_left, have_above, (it >> 2) & 1, (it >> 3) & 1, 159, 159,
                    ea + 16, el + 16);
        for (int mode = 0; mode < 13; mode++)
          for (int a = -3; a <= 3; a++) {
            if (a && !is_directional_mode(mode)) continue;
            for (int i = 0; i < N * N; i++) p0[i] = p1[i] = (uint8_t)rnd();
            intra_predict(mode, a, n, n, have_left, have_above, ea + 16, el + 16, p0, N);
            if (!intra_predict_avx2(mode, a, n, have_left, have_above, ea + 16, el + 16, p1, N) ||
                memcmp(p0, p1, N * N)) {
              printf("intra %dx%d mode %d angle %d differs\n", N, N, mode, a);
              bad++;
            }
            done++;
          }
      }
    }
  }
  printf("simd_check: %d cases, %d kernels differ\n", done, bad);
  return bad != 0;
#endif
}
