// Intra prediction, section 7.11.2 of the AV1 specification, for 8-bit video
// with enable_intra_edge_filter = 0 and without filter-intra, palette or CFL.
#pragma once
#include "av1c_spec_tables.h"
#include "defs.h"

namespace av1c {

// Longest edge: w + h samples plus the corner at index -1.
enum { INTRA_EDGE_MAX = 64 + 64 };

// Gathers the prediction edges of the block at (x, y) of size w x h from the
// reconstructed plane. above and left must each have room for
// INTRA_EDGE_MAX + 1 samples; they are filled so that index 0 of the returned
// arrays is edge sample 0 and index -1 is the corner (pass buffer + 1).
// max_x / max_y are the last valid coordinates of the plane (MiCols * 4 - 1 scaled).
AV1C_HD void intra_edges(const uint8_t* plane, int stride, int x, int y, int w, int h,
                         int have_left, int have_above, int have_above_right,
                         int have_below_left, int max_x, int max_y, uint8_t* above,
                         uint8_t* left) {
  const int n = w + h;
  if (!have_above) {
    const uint8_t v = have_left ? plane[y * stride + x - 1] : 127;
    for (int i = 0; i < n; i++) above[i] = v;
  } else {
    const int limit = av1c_min(max_x, x + (have_above_right ? 2 * w : w) - 1);
    const uint8_t* src = plane + (y - 1) * stride;
    for (int i = 0; i < n; i++) above[i] = src[av1c_min(limit, x + i)];
  }
  if (!have_left) {
    const uint8_t v = have_above ? plane[(y - 1) * stride + x] : 129;
    for (int i = 0; i < n; i++) left[i] = v;
  } else {
    const int limit = av1c_min(max_y, y + (have_below_left ? 2 * h : h) - 1);
    for (int i = 0; i < n; i++) left[i] = plane[av1c_min(limit, y + i) * stride + x - 1];
  }
  uint8_t corner;
  if (have_above && have_left) corner = plane[(y - 1) * stride + x - 1];
  else if (have_above) corner = plane[(y - 1) * stride + x];
  else if (have_left) corner = plane[y * stride + x - 1];
  else corner = 128;
  above[-1] = corner;
  left[-1] = corner;
}

AV1C_HD const uint8_t* sm_weights(int log2) {
  switch (log2) {
    case 2: return spec::hd::Sm_Weights_Tx_4x4();
    case 3: return spec::hd::Sm_Weights_Tx_8x8();
    case 4: return spec::hd::Sm_Weights_Tx_16x16();
    case 5: return spec::hd::Sm_Weights_Tx_32x32();
    default: return spec::hd::Sm_Weights_Tx_64x64();
  }
}

// Writes rows i0 to i1 - 1 and columns j0 to j1 - 1 of the w x h prediction
// for the given mode; dst is where sample (i0, j0) goes.
// angle_delta is AngleDeltaY / AngleDeltaUV (-3..3), used by directional modes.
AV1C_HD void intra_predict_rect(int mode, int angle_delta, int log2w, int log2h, int have_left,
                                int have_above, const uint8_t* above, const uint8_t* left, int i0,
                                int i1, int j0, int j1, uint8_t* dst, int dst_stride) {
  const int w = 1 << log2w, h = 1 << log2h;
  if (mode == DC_PRED) {
    int v;
    if (have_left && have_above) {
      int sum = 0;
      for (int k = 0; k < h; k++) sum += left[k];
      for (int k = 0; k < w; k++) sum += above[k];
      v = (sum + ((w + h) >> 1)) / (w + h);
    } else if (have_left) {
      int sum = 0;
      for (int k = 0; k < h; k++) sum += left[k];
      v = av1c_clamp((sum + (h >> 1)) >> log2h, 0, 255);
    } else if (have_above) {
      int sum = 0;
      for (int k = 0; k < w; k++) sum += above[k];
      v = av1c_clamp((sum + (w >> 1)) >> log2w, 0, 255);
    } else {
      v = 128;
    }
    for (int i = i0; i < i1; i++)
      for (int j = j0; j < j1; j++) dst[(i - i0) * dst_stride + j - j0] = (uint8_t)v;
    return;
  }
  if (mode == PAETH_PRED) {
    const int tl = above[-1];
    for (int i = i0; i < i1; i++) {
      for (int j = j0; j < j1; j++) {
        const int base = above[j] + left[i] - tl;
        const int p_left = av1c_abs(base - left[i]);
        const int p_top = av1c_abs(base - above[j]);
        const int p_tl = av1c_abs(base - tl);
        int v;
        if (p_left <= p_top && p_left <= p_tl) v = left[i];
        else if (p_top <= p_tl) v = above[j];
        else v = tl;
        dst[(i - i0) * dst_stride + j - j0] = (uint8_t)v;
      }
    }
    return;
  }
  if (mode == SMOOTH_PRED) {
    const uint8_t* wx = sm_weights(log2w);
    const uint8_t* wy = sm_weights(log2h);
    for (int i = i0; i < i1; i++) {
      for (int j = j0; j < j1; j++) {
        const int s = wy[i] * above[j] + (256 - wy[i]) * left[h - 1] + wx[j] * left[i] +
                      (256 - wx[j]) * above[w - 1];
        dst[(i - i0) * dst_stride + j - j0] = (uint8_t)av1c_round2(s, 9);
      }
    }
    return;
  }
  if (mode == SMOOTH_V_PRED) {
    const uint8_t* wy = sm_weights(log2h);
    for (int i = i0; i < i1; i++)
      for (int j = j0; j < j1; j++)
        dst[(i - i0) * dst_stride + j - j0] =
            (uint8_t)av1c_round2(wy[i] * above[j] + (256 - wy[i]) * left[h - 1], 8);
    return;
  }
  if (mode == SMOOTH_H_PRED) {
    const uint8_t* wx = sm_weights(log2w);
    for (int i = i0; i < i1; i++)
      for (int j = j0; j < j1; j++)
        dst[(i - i0) * dst_stride + j - j0] =
            (uint8_t)av1c_round2(wx[j] * left[i] + (256 - wx[j]) * above[w - 1], 8);
    return;
  }

  // Directional modes (no edge filter, no upsampling).
  static const uint8_t mode_to_angle[9] = {0, 90, 180, 45, 135, 113, 157, 203, 67};
  const int p_angle = mode_to_angle[mode] + angle_delta * ANGLE_STEP;
  if (p_angle == 90) {
    for (int i = i0; i < i1; i++)
      for (int j = j0; j < j1; j++) dst[(i - i0) * dst_stride + j - j0] = above[j];
  } else if (p_angle == 180) {
    for (int i = i0; i < i1; i++)
      for (int j = j0; j < j1; j++) dst[(i - i0) * dst_stride + j - j0] = left[i];
  } else if (p_angle < 90) {
    const int dx = spec::hd::Dr_Intra_Derivative()[p_angle];
    const int max_base_x = w + h - 1;
    for (int i = i0; i < i1; i++) {
      const int idx = (i + 1) * dx;
      const int shift = (idx >> 1) & 0x1F;
      for (int j = j0; j < j1; j++) {
        const int base = (idx >> 6) + j;
        dst[(i - i0) * dst_stride + j - j0] =
            base < max_base_x
                ? (uint8_t)av1c_round2(above[base] * (32 - shift) + above[base + 1] * shift, 5)
                : above[max_base_x];
      }
    }
  } else if (p_angle < 180) {
    const int dx = spec::hd::Dr_Intra_Derivative()[180 - p_angle];
    const int dy = spec::hd::Dr_Intra_Derivative()[p_angle - 90];
    for (int i = i0; i < i1; i++) {
      for (int j = j0; j < j1; j++) {
        int idx = (j << 6) - (i + 1) * dx;
        int base = idx >> 6;
        int v;
        if (base >= -1) {
          const int shift = (idx >> 1) & 0x1F;
          v = av1c_round2(above[base] * (32 - shift) + above[base + 1] * shift, 5);
        } else {
          idx = (i << 6) - (j + 1) * dy;
          base = idx >> 6;
          const int shift = (idx >> 1) & 0x1F;
          v = av1c_round2(left[base] * (32 - shift) + left[base + 1] * shift, 5);
        }
        dst[(i - i0) * dst_stride + j - j0] = (uint8_t)v;
      }
    }
  } else {
    const int dy = spec::hd::Dr_Intra_Derivative()[270 - p_angle];
    for (int j = j0; j < j1; j++) {
      const int idx = (j + 1) * dy;
      const int shift = (idx >> 1) & 0x1F;
      for (int i = i0; i < i1; i++) {
        const int base = (idx >> 6) + i;
        dst[(i - i0) * dst_stride + j - j0] =
            (uint8_t)av1c_round2(left[base] * (32 - shift) + left[base + 1] * shift, 5);
      }
    }
  }
}

// Writes the whole w x h prediction for the given mode into dst.
AV1C_HD void intra_predict(int mode, int angle_delta, int log2w, int log2h, int have_left,
                           int have_above, const uint8_t* above, const uint8_t* left,
                           uint8_t* dst, int dst_stride) {
  intra_predict_rect(mode, angle_delta, log2w, log2h, have_left, have_above, above, left, 0,
                     1 << log2h, 0, 1 << log2w, dst, dst_stride);
}

}  // namespace av1c
