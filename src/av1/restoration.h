// Loop restoration of a frame: lr_params() (section 5.9.20 of the AV1
// specification), the parameters of the restoration units that read_lr_unit()
// codes in the tiles (5.11.57, 5.11.58), and the unit grid. The filters are in
// enc/lr_kernels.h.
#pragma once
#include <cstdint>
#include <vector>

#include "defs.h"

namespace av1c {

enum : int {
  RESTORE_NONE = 0, RESTORE_WIENER = 1, RESTORE_SGRPROJ = 2, RESTORE_SWITCHABLE = 3,
  RESTORATION_TILESIZE_MAX = 256, SGRPROJ_PARAMS_BITS = 4, SGRPROJ_PRJ_SUBEXP_K = 4,
  SGRPROJ_PRJ_BITS = 7, SGRPROJ_RST_BITS = 4, SGRPROJ_MTABLE_BITS = 20, SGRPROJ_RECIP_BITS = 12,
  SGRPROJ_SGR_BITS = 8, LR_SGR_SETS = 1 << SGRPROJ_PARAMS_BITS,
};

// lr_params() of a frame. type is FrameRestorationType per plane (not
// lr_type); lr_unit_shift and lr_uv_shift are written when a plane is
// restored, lr_uv_shift only when a chroma plane is.
struct LrParams {
  int enable = 0;  // enable_restoration of the sequence: the frame header has lr_params()
  int type[3] = {RESTORE_NONE, RESTORE_NONE, RESTORE_NONE};
  int unit_shift = 0;  // LoopRestorationSize[0] = 64 << unit_shift
  int uv_shift = 0;    // LoopRestorationSize[1] = LoopRestorationSize[0] >> uv_shift

  bool uses() const { return enable && (type[0] | type[1] | type[2]) != RESTORE_NONE; }
};

// lr_type for FrameRestorationType t (the inverse of Remap_Lr_Type).
inline int lr_type_code(int t) {
  return t == RESTORE_SWITCHABLE ? 1 : (t == RESTORE_WIENER ? 2 : (t == RESTORE_SGRPROJ ? 3 : 0));
}

// One restoration unit of a plane: its type (RESTORE_NONE, RESTORE_WIENER or
// RESTORE_SGRPROJ) and the parameters of both filters, of which the type says
// which one counts.
struct LrUnit {
  int8_t type;
  int8_t set;           // LrSgrSet
  int8_t xqd[2];        // LrSgrXqd
  int8_t wiener[2][3];  // LrWiener: the vertical filter, then the horizontal one
};

// log2 of LoopRestorationSize of plane pl.
AV1C_HD int lr_unit_log2(int unit_shift, int uv_shift, int pl) { return 6 + unit_shift - (pl ? uv_shift : 0); }

// count_units_in_frame().
AV1C_HD int lr_count_units(int unit_size, int plane_size) {
  const int n = (plane_size + (unit_size >> 1)) / unit_size;
  return n > 1 ? n : 1;
}

// The units the superblock at MI position (r, c) codes in a plane of `rows` x
// `cols` units of 1 << log2 samples, subsampled by sub: rows [*r0, *r1) and
// columns [*c0, *c1) (read_lr()).
AV1C_HD void lr_sb_units(int r, int c, int sub, int log2, int rows, int cols, int* r0, int* r1, int* c0,
                         int* c1) {
  const int size = 1 << log2, n = 4 >> sub;
  *r0 = (r * n + size - 1) >> log2;
  *r1 = av1c_min(rows, ((r + 16) * n + size - 1) >> log2);
  *c0 = (c * n + size - 1) >> log2;
  *c1 = av1c_min(cols, ((c + 16) * n + size - 1) >> log2);
}

// The units of a frame and where they are.
struct LrFrame {
  LrParams p;
  int log2[3] = {6, 6, 6};  // log2 of LoopRestorationSize
  int cols[3] = {1, 1, 1}, rows[3] = {1, 1, 1};
  std::vector<LrUnit> unit[3];  // per plane, row by row

  // Sets the grid of a frame of width x height luma samples (4:2:0).
  void layout(int width, int height) {
    for (int pl = 0; pl < 3; pl++) {
      const int sub = pl > 0;
      log2[pl] = lr_unit_log2(p.unit_shift, p.uv_shift, pl);
      cols[pl] = lr_count_units(1 << log2[pl], (width + sub) >> sub);
      rows[pl] = lr_count_units(1 << log2[pl], (height + sub) >> sub);
      unit[pl].resize((size_t)cols[pl] * rows[pl]);
    }
  }
};

// ---- the subexponential codes of the coefficients ------------------------------------
//
// decode_signed_subexp_with_ref_bool() reads a value in [low, high) near the
// reference r as v = decode_subexp_bool(high - low, k); lr_subexp_v is the v
// that gives x.

// The inverse of inverse_recenter(r, v).
AV1C_HD int lr_recenter(int r, int x) {
  if (x > 2 * r) return x;
  return x >= r ? (x - r) << 1 : ((r - x) << 1) - 1;
}

AV1C_HD int lr_subexp_v(int low, int high, int r, int x) {
  const int mx = high - low;
  r -= low;
  x -= low;
  return (r << 1) <= mx ? lr_recenter(r, x) : lr_recenter(mx - 1 - r, mx - 1 - x);
}

// Number of bits of the NS(n) code of v: floor(log2(n)) + 1 = w.
AV1C_HD int lr_ns_bits(int n, int v) {
  int w = 0;
  while ((1 << w) <= n) w++;
  return v < (1 << w) - n ? w - 1 : w;
}

// Bits (all L() bits) of decode_subexp_bool(num, k) giving v.
AV1C_HD int lr_subexp_bits(int num, int k, int v) {
  int bits = 0;
  for (int i = 0, mk = 0;; ) {
    const int b2 = i ? k + i - 1 : k, a = 1 << b2;
    if (num <= mk + 3 * a) return bits + lr_ns_bits(num - mk, v - mk);
    bits++;
    if (v < mk + a) return bits + b2;
    i++;
    mk += a;
  }
}

// Writes decode_subexp_bool(num, k) giving v with bit(b) for every L(1).
template <class Bit>
void lr_write_subexp(int num, int k, int v, Bit bit) {
  for (int i = 0, mk = 0;; ) {
    const int b2 = i ? k + i - 1 : k, a = 1 << b2;
    if (num <= mk + 3 * a) {  // NS(num - mk)
      const int n = num - mk, x = v - mk;
      int w = 0;
      while ((1 << w) <= n) w++;
      const int m = (1 << w) - n;
      if (x < m) {
        for (int j = w - 2; j >= 0; j--) bit((x >> j) & 1);
      } else {
        const int t = (x + m) >> 1;
        for (int j = w - 2; j >= 0; j--) bit((t >> j) & 1);
        bit((x + m) & 1);
      }
      return;
    }
    const int more = v >= mk + a;
    bit(more);
    if (!more) {
      for (int j = b2 - 1; j >= 0; j--) bit(((v - mk) >> j) & 1);
      return;
    }
    i++;
    mk += a;
  }
}

}  // namespace av1c
