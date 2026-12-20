// Quantization (encoder's choice) and dequantization (section 7.12.3 of the
// AV1 specification) of one coefficient, for 8-bit video without quantizer
// matrices.
#pragma once
#include "av1c_spec_tables.h"
#include "defs.h"

namespace av1c {

inline int dc_q(int qindex) { return spec::Dc_Qlookup[0][av1c_clamp(qindex, 0, 255)]; }
inline int ac_q(int qindex) { return spec::Ac_Qlookup[0][av1c_clamp(qindex, 0, 255)]; }

// log2 of dqDenom for a square transform of side 1 << n.
AV1C_HD int dq_shift_for(int n) { return n == 5 ? 1 : (n == 6 ? 2 : 0); }
// The same for a transform 1 << wl wide and 1 << hl high, a square or twice
// as long as it is wide.
AV1C_HD int dq_shift_for(int wl, int hl) { return wl + hl >= 11 ? 2 : (wl + hl >= 9 ? 1 : 0); }

// Returns the signed level. round_q8 is the rounding offset in 1/256 of a
// quantizer step (128 = round to nearest, smaller values widen the dead zone).
AV1C_HD int32_t av1c_quantize(int32_t coef, int q, int dq_shift, int round_q8) {
  const uint32_t a = (uint32_t)av1c_abs(coef) << dq_shift;
  const int32_t level = (int32_t)((a + (((uint32_t)q * round_q8) >> 8)) / (uint32_t)q);
  return coef < 0 ? -level : level;
}

AV1C_HD int32_t av1c_dequantize(int32_t level, int q, int dq_shift) {
  const int32_t dq = level * q;
  const int32_t a = (av1c_abs(dq) & 0xFFFFFF) >> dq_shift;
  return av1c_clamp(dq < 0 ? -a : a, -32768, 32767);
}

}  // namespace av1c
