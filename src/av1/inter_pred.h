// Inter prediction (section 7.11.3.4 of the AV1 specification) for the case
// the encoder uses: single prediction from an unscaled reference with the
// EIGHTTAP filter in both directions.
#pragma once
#include "defs.h"

namespace av1c {

// Subpel_Filters[0] (EIGHTTAP) when four_tap is 0, Subpel_Filters[4] (its
// 4-tap version, used when the block is at most 4 samples wide / high).
AV1C_HD const int16_t* subpel_filter(int four_tap, int frac) {
  static const int16_t f[2][16][8] = {
      {{0, 0, 0, 128, 0, 0, 0, 0},      {0, 2, -6, 126, 8, -2, 0, 0},
       {0, 2, -10, 122, 18, -4, 0, 0},  {0, 2, -12, 116, 28, -8, 2, 0},
       {0, 2, -14, 110, 38, -10, 2, 0}, {0, 2, -14, 102, 48, -12, 2, 0},
       {0, 2, -16, 94, 58, -12, 2, 0},  {0, 2, -14, 84, 66, -12, 2, 0},
       {0, 2, -14, 76, 76, -14, 2, 0},  {0, 2, -12, 66, 84, -14, 2, 0},
       {0, 2, -12, 58, 94, -16, 2, 0},  {0, 2, -12, 48, 102, -14, 2, 0},
       {0, 2, -10, 38, 110, -14, 2, 0}, {0, 2, -8, 28, 116, -12, 2, 0},
       {0, 0, -4, 18, 122, -10, 2, 0},  {0, 0, -2, 8, 126, -6, 2, 0}},
      {{0, 0, 0, 128, 0, 0, 0, 0},      {0, 0, -4, 126, 8, -2, 0, 0},
       {0, 0, -8, 122, 18, -4, 0, 0},   {0, 0, -10, 116, 28, -6, 0, 0},
       {0, 0, -12, 110, 38, -8, 0, 0},  {0, 0, -12, 102, 48, -10, 0, 0},
       {0, 0, -14, 94, 58, -10, 0, 0},  {0, 0, -12, 84, 66, -10, 0, 0},
       {0, 0, -12, 76, 76, -12, 0, 0},  {0, 0, -10, 66, 84, -12, 0, 0},
       {0, 0, -10, 58, 94, -14, 0, 0},  {0, 0, -10, 48, 102, -12, 0, 0},
       {0, 0, -8, 38, 110, -12, 0, 0},  {0, 0, -6, 28, 116, -10, 0, 0},
       {0, 0, -4, 18, 122, -8, 0, 0},   {0, 0, -2, 8, 126, -4, 0, 0}}};
  return f[four_tap][frac];
}

// A reference plane. Samples outside [0, last_x] x [0, last_y] take the value
// of the nearest sample inside, as the specification requires.
struct RefPlane {
  const uint8_t* px;
  int stride;
  int last_x, last_y;
};

// Predicts a w x h block whose top left sample is at (x, y) of the plane.
// (dx16, dy16) is the displacement in 1/16 sample: 2 * mv for luma, mv for
// 4:2:0 chroma. tmp needs (h + 7) * w entries.
AV1C_HD void inter_predict_block(const RefPlane& ref, int x, int y, int w, int h, int dx16,
                                 int dy16, uint8_t* dst, int dst_stride, int16_t* tmp) {
  const int fx = dx16 & 15, fy = dy16 & 15;
  const int ix = x + (dx16 >> 4), iy = y + (dy16 >> 4);
  if (fx == 0 && fy == 0) {
    for (int r = 0; r < h; r++) {
      const uint8_t* row = ref.px + (size_t)av1c_clamp(iy + r, 0, ref.last_y) * ref.stride;
      for (int c = 0; c < w; c++) dst[r * dst_stride + c] = row[av1c_clamp(ix + c, 0, ref.last_x)];
    }
    return;
  }
  const int16_t* fh = subpel_filter(w <= 4, fx);
  const int16_t* fv = subpel_filter(h <= 4, fy);
  const bool inside = ix - 3 >= 0 && ix + w + 4 <= ref.last_x;
  for (int r = 0; r < h + 7; r++) {
    const uint8_t* row = ref.px + (size_t)av1c_clamp(iy + r - 3, 0, ref.last_y) * ref.stride;
    if (inside) {
      const uint8_t* p = row + ix - 3;
      for (int c = 0; c < w; c++) {
        int s = 0;
        for (int t = 0; t < 8; t++) s += fh[t] * p[c + t];
        tmp[r * w + c] = (int16_t)av1c_round2(s, 3);
      }
    } else {
      for (int c = 0; c < w; c++) {
        int s = 0;
        for (int t = 0; t < 8; t++) s += fh[t] * row[av1c_clamp(ix + c + t - 3, 0, ref.last_x)];
        tmp[r * w + c] = (int16_t)av1c_round2(s, 3);
      }
    }
  }
  for (int r = 0; r < h; r++) {
    for (int c = 0; c < w; c++) {
      int s = 0;
      for (int t = 0; t < 8; t++) s += fv[t] * tmp[(r + t) * w + c];
      dst[r * dst_stride + c] = (uint8_t)av1c_clamp(av1c_round2(s, 11), 0, 255);
    }
  }
}

}  // namespace av1c
