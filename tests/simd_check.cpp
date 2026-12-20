// Checks the AVX2 kernels of the CPU paths against the scalar code they
// stand for, on random input: the 2D transforms and the quantizer
// (src/av1/txfm_avx2.h), intra prediction (src/av1/intra_avx2.h) and inter
// prediction (src/av1/inter_avx2.h). Prints what differs; returns 0 when
// nothing does.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "av1/inter_avx2.h"
#include "av1/intra.h"
#include "av1/intra_avx2.h"
#include "av1/quant.h"
#include "av1/txfm.h"
#include "av1/txfm_avx2.h"
#include "enc/inter_kernels.h"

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
  int bad = 0, done = 0;
  for (int n = 3; n <= 6; n++) {
    const int N = 1 << n, tw = N > 32 ? 32 : N;
    // Every type of a size: all sixteen to 16x16, IDTX and DCT_DCT at 32x32.
    for (int type = 0; type < TX_TYPES; type++) {
      if (type != DCT_DCT && (n > 5 || (n > 4 && type != IDTX))) continue;
      for (int it = 0; it < (type < 4 ? 400 : 120); it++) {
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
  // Inter prediction: every filter, vectors of every phase, blocks inside the
  // reference and across its edges, single and compound.
  {
    enum { RW = 200, RH = 120 };
    static uint8_t ref[2][RW * RH], out0[64 * 64], out1[64 * 64];
    static int16_t a16[64 * 64], b16[64 * 64];
    static const int sizes[5] = {4, 8, 16, 32, 64};
    for (int it = 0; it < 6000; it++) {
      const int kind = it % 3, w = sizes[rnd() % 5], h = it % 7 ? w : sizes[rnd() % 5];
      if (it % 500 == 0)
        for (int i = 0; i < 2 * RW * RH; i++)
          ref[0][i] = kind == 0 ? (uint8_t)rnd() : (kind == 1 ? (uint8_t)(rnd() % 2 * 255) : (uint8_t)(100 + rnd() % 8));
      // The visible area ends before the buffer does, as that of a plane may.
      const int last_x = RW - 1 - (int)(rnd() % 9), last_y = RH - 1 - (int)(rnd() % 9);
      const int x = (int)(rnd() % (RW / 4)) * 4, y = (int)(rnd() % (RH / 4)) * 4;
      const int fidx = (int)(rnd() % 6);
      int v[4];
      for (int& s : v) s = it % 5 == 0 ? ((int)(rnd() % 9) - 4) * 16 : (int)(rnd() % 4096) - 2048;
      for (int i = 0; i < 64 * 64; i++) out0[i] = out1[i] = (uint8_t)rnd();
      const int step = (w | h) & 4 ? 4 : 8;
      uint64_t rows[8];
      int16_t pa[64], pb[64];
      const bool comp = it % 4 == 3;
      for (int py = 0; py < h; py += step)
        for (int px = 0; px < w; px += step) {
          if (comp) {
            ik_predict_piece16(ref[0], RW, last_x, last_y, x + px, y + py, step, step, v[0], v[1], fidx, pa);
            ik_predict_piece16(ref[1], RW, last_x, last_y, x + px, y + py, step, step, v[2], v[3], fidx, pb);
            ik_comp_mean(pa, pb, step, step, rows);
          } else {
            ik_predict_piece(ref[0], RW, last_x, last_y, x + px, y + py, step, step, v[0], v[1], fidx, rows);
          }
          for (int i = 0; i < step; i++) memcpy(out0 + (py + i) * 64 + px, &rows[i], step);
        }
      if (comp) {
        av1c_mc16_avx2(ref[0], RW, last_x, last_y, x, y, w, h, v[0], v[1], ik_subpel(fidx, v[0] & 15),
                       ik_subpel(fidx, v[1] & 15), a16);
        av1c_mc16_avx2(ref[1], RW, last_x, last_y, x, y, w, h, v[2], v[3], ik_subpel(fidx, v[2] & 15),
                       ik_subpel(fidx, v[3] & 15), b16);
        av1c_mc_mean_avx2(a16, b16, w, h, out1, 64);
      } else {
        av1c_mc_avx2(ref[0], RW, last_x, last_y, x, y, w, h, v[0], v[1], ik_subpel(fidx, v[0] & 15),
                     ik_subpel(fidx, v[1] & 15), out1, 64);
      }
      if (memcmp(out0, out1, sizeof(out0))) {
        printf("inter %dx%d at (%d, %d) vector (%d, %d) filter %d %s differs\n", w, h, x, y, v[0], v[1], fidx,
               comp ? "compound" : "single");
        bad++;
      }
      done++;
      if (comp) {
        // The plain code of compound prediction, against both.
        static int16_t c16[64 * 64], d16[64 * 64];
        av1c_mc16_scalar(ref[0], RW, last_x, last_y, x, y, w, h, v[0], v[1], ik_subpel(fidx, v[0] & 15),
                         ik_subpel(fidx, v[1] & 15), c16);
        av1c_mc16_scalar(ref[1], RW, last_x, last_y, x, y, w, h, v[2], v[3], ik_subpel(fidx, v[2] & 15),
                         ik_subpel(fidx, v[3] & 15), d16);
        av1c_mc_mean_scalar(c16, d16, w, h, out1, 64);
        bool same = memcmp(out0, out1, sizeof(out0)) == 0;
        for (int i = 0; i < h && same; i++)
          same = !memcmp(a16 + i * 64, c16 + i * 64, w * sizeof(int16_t)) && !memcmp(b16 + i * 64, d16 + i * 64, w * sizeof(int16_t));
        if (!same) {
          printf("inter %dx%d at (%d, %d) filter %d compound: the plain code differs\n", w, h, x, y, fidx);
          bad++;
        }
        done++;
        continue;
      }
      // The plain code for regions of any size, against both: with the size
      // above, and with one of those of overlapped prediction and a filter
      // of its own in each direction.
      av1c_mc_scalar(ref[0], RW, last_x, last_y, x, y, w, h, v[0], v[1], ik_subpel(fidx, v[0] & 15),
                     ik_subpel(fidx, v[1] & 15), out1, 64);
      if (memcmp(out0, out1, sizeof(out0))) {
        printf("inter %dx%d at (%d, %d) vector (%d, %d) filter %d: the plain code differs\n", w, h, x, y, v[0],
               v[1], fidx);
        bad++;
      }
      static const int odd[7] = {2, 4, 8, 16, 32, 64, 2};
      const int ow = odd[rnd() % 7], oh = odd[rnd() % 7], f2 = (int)(rnd() % 6);
      av1c_mc_scalar(ref[0], RW, last_x, last_y, x, y, ow, oh, v[0], v[1], ik_subpel(fidx, v[0] & 15),
                     ik_subpel(f2, v[1] & 15), out0, 64);
      av1c_mc_avx2(ref[0], RW, last_x, last_y, x, y, ow, oh, v[0], v[1], ik_subpel(fidx, v[0] & 15),
                   ik_subpel(f2, v[1] & 15), out1, 64);
      if (memcmp(out0, out1, sizeof(out0))) {
        printf("inter %dx%d at (%d, %d) vector (%d, %d) filters %d, %d differs\n", ow, oh, x, y, v[0], v[1], fidx, f2);
        bad++;
      }
      done++;
    }
  }
  // The transforms twice as wide as high or twice as high as wide have plain
  // code only: forward then inverse gives the residual back, to within the
  // rounding of the two (a side of 64 keeps half its coefficients, so its
  // input is of low frequencies).
  for (int wl = 2; wl <= 6; wl++)
    for (int hl = wl - 1; hl <= wl + 1; hl += 2) {
      if (hl < 2 || hl > 6) continue;
      const int W = 1 << wl, H = 1 << hl, tw = W > 32 ? 32 : W, big = wl > hl ? wl : hl;
      for (int type = 0; type < TX_TYPES; type++) {
        if (type != DCT_DCT && (big > 5 || (big > 4 && type != IDTX))) continue;
        for (int it = 0; it < 200; it++) {
          const int amp = 1 + (int)(rnd() % 100), fu = (int)(rnd() % 4), fv = (int)(rnd() % 4);
          for (int i = 0; i < H; i++)
            for (int j = 0; j < W; j++) {
              const double smooth = cos(3.14159265358979 * (2 * j + 1) * fu / (2.0 * W)) *
                                    cos(3.14159265358979 * (2 * i + 1) * fv / (2.0 * H));
              resid[i * W + j] = (int16_t)(big > 5 || it % 2 ? lrint(amp * smooth) : (int)(rnd() % (2 * amp + 1)) - amp);
            }
          av1c_fwd_txfm2d_rect(resid, W, c0, tw, t0, W, wl, hl, type);
          memset(p0, 128, sizeof(p0));
          av1c_inv_txfm2d_add_rect(c0, tw, t0, W, wl, hl, type, p0, 64);
          // The AVX2 versions, where they cover the size and the type, with
          // residuals and coefficients of any size.
          static int16_t resid2[64 * 64];
          static uint8_t p2[64 * 64];
          const int th = H > 32 ? 32 : H;
          for (int k = 0; k < W * H; k++) resid2[k] = it % 4 == 0 ? (int16_t)((int)(rnd() % 511) - 255) : resid[k];
          if (wl >= 3 && hl >= 3 && av1c_fwd_txfm2d_rect_avx2(resid2, c1, t1, wl, hl, type)) {
            av1c_fwd_txfm2d_rect(resid2, W, l0, tw, t0, W, wl, hl, type);
            if (memcmp(l0, c1, sizeof(int32_t) * tw * th)) {
              printf("forward %dx%d type %d differs\n", W, H, type);
              bad++;
              break;
            }
            for (int k = 0; k < tw * th; k++) d[k] = it % 3 == 0 ? (int)(rnd() % 4096) - 2048 : (l0[k] / 4) * 4;
            memset(p1, 128, sizeof(p1));
            memset(p2, 128, sizeof(p2));
            av1c_inv_txfm2d_add_rect(d, tw, t0, W, wl, hl, type, p1, 64);
            if (!av1c_inv_txfm2d_add_rect_avx2(d, t1, wl, hl, type, p2, 64) || memcmp(p1, p2, sizeof(p1))) {
              printf("inverse %dx%d type %d differs\n", W, H, type);
              bad++;
              break;
            }
            done++;
          }
          int worst = 0;
          for (int i = 0; i < H; i++)
            for (int j = 0; j < W; j++) {
              const int err = abs(p0[i * 64 + j] - 128 - resid[i * W + j]);
              if (err > worst) worst = err;
            }
          if (worst > 1) {
            printf("transform %dx%d type %d: forward and inverse are %d apart\n", W, H, type, worst);
            bad++;
            break;
          }
          done++;
        }
      }
    }
  printf("simd_check: %d cases, %d kernels differ\n", done, bad);
  return bad != 0;
#endif
}
