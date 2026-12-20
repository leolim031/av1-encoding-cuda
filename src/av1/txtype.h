// Transform types of square transform blocks: sets, classes, the type of a
// chroma block of an inter block, and (host only) the tables of the
// specification for them in the forms the encoder uses.
#pragma once
#include <cmath>

#include "av1c_spec_tables.h"
#include "defs.h"

namespace av1c {

enum : int { TX_CLASS_2D = 0, TX_CLASS_HORIZ = 1, TX_CLASS_VERT = 2 };
// Transform sets of inter blocks (get_tx_set): 0 is DCT only.
enum : int { TX_SET_DCTONLY = 0, TX_SET_INTER_1 = 1, TX_SET_INTER_2 = 2, TX_SET_INTER_3 = 3 };

// get_tx_class
AV1C_HD int av1c_tx_class(int tx_type) {
  if (tx_type == V_DCT || tx_type == V_ADST || tx_type == V_FLIPADST) return TX_CLASS_VERT;
  if (tx_type == H_DCT || tx_type == H_ADST || tx_type == H_FLIPADST) return TX_CLASS_HORIZ;
  return TX_CLASS_2D;
}

// get_tx_set of an inter block with a square transform.
AV1C_HD int av1c_inter_tx_set(int tx_size, int reduced_tx_set) {
  if (tx_size >= TX_64X64) return TX_SET_DCTONLY;
  if (reduced_tx_set || tx_size == TX_32X32) return TX_SET_INTER_3;
  return tx_size == TX_16X16 ? TX_SET_INTER_2 : TX_SET_INTER_1;
}

// The same for a transform 1 << wl samples wide and 1 << hl high.
AV1C_HD int av1c_inter_tx_set_wh(int wl, int hl, int reduced_tx_set) {
  const int up = (wl > hl ? wl : hl) - 2, sqr = (wl < hl ? wl : hl) - 2;
  if (up > TX_32X32) return TX_SET_DCTONLY;
  if (reduced_tx_set || up == TX_32X32) return TX_SET_INTER_3;
  return sqr == TX_16X16 ? TX_SET_INTER_2 : TX_SET_INTER_1;
}

// The number the specification gives the size of such a transform (TX_4X4 to
// TX_64X64, then TX_4X8, TX_8X4, ... TX_64X32): squares and 2:1 sizes.
AV1C_HD int av1c_tx_index(int wl, int hl) {
  if (wl == hl) return wl - 2;
  return 5 + ((wl < hl ? wl : hl) - 2) * 2 + (wl > hl);
}

// Whether a type is in an inter set: bit t of mask[set] (Tx_Type_In_Set_Inter,
// see TxTypeTables::inter_mask).
AV1C_HD bool av1c_inter_type_in_set(const uint16_t* mask, int set, int tx_type) {
  return (mask[set] >> tx_type) & 1;
}

// compute_tx_type for the chroma transform block of an inter block: the type
// of the luma transform block at the origin of the block (DCT_DCT when that
// one is all zero), or DCT_DCT when the chroma size has no such type.
AV1C_HD int av1c_uv_inter_tx_type(int luma_type, int luma_eob, int uv_tx_size, int reduced_tx_set,
                                  const uint16_t* mask) {
  if (!luma_eob) return DCT_DCT;
  const int set = av1c_inter_tx_set(uv_tx_size, reduced_tx_set);
  return av1c_inter_type_in_set(mask, set, luma_type) ? luma_type : DCT_DCT;
}

// The tables of the specification for transform types, built once.
struct TxTypeTables {
  uint16_t inter_mask[4];  // bit t: type t is in inter set s (Tx_Type_In_Set_Inter)
  int8_t inter_symbol[4][TX_TYPES];  // inter_tx_type of a type in each set, or -1
  // Half bits of inter_tx_type for each type, by transform size (4x4..32x32)
  // and set, as the default CDFs code it: what a decision charges for it.
  uint8_t inter_bits2[4][TX_TYPES];
  // The scans of the one-dimensional classes for the sizes 4, 8, 16 (n = 2..4):
  // Mrow (TX_CLASS_VERT) and Mcol (TX_CLASS_HORIZ), and their inverses (the
  // scan index of each position).
  enum { SCAN_SIZE = 16 + 64 + 256 };
  uint16_t mrow[SCAN_SIZE], mcol[SCAN_SIZE], inv_mrow[SCAN_SIZE], inv_mcol[SCAN_SIZE];
  static int scan_offset(int n) { return n == 2 ? 0 : (n == 3 ? 16 : 80); }

  TxTypeTables() {
    for (int s = 0; s < 4; s++) {
      inter_mask[s] = 0;
      for (int t = 0; t < TX_TYPES; t++)
        if (spec::Tx_Type_In_Set_Inter[s][t]) inter_mask[s] |= (uint16_t)(1 << t);
      for (int t = 0; t < TX_TYPES; t++) inter_symbol[s][t] = -1;
    }
    for (int i = 0; i < 16; i++) inter_symbol[TX_SET_INTER_1][spec::Tx_Type_Inter_Inv_Set1[i]] = (int8_t)i;
    for (int i = 0; i < 12; i++) inter_symbol[TX_SET_INTER_2][spec::Tx_Type_Inter_Inv_Set2[i]] = (int8_t)i;
    for (int i = 0; i < 2; i++) inter_symbol[TX_SET_INTER_3][spec::Tx_Type_Inter_Inv_Set3[i]] = (int8_t)i;
    // An inverted CDF row: icdf[i] = 32768 - P(symbol <= i).
    auto bits2 = [](const uint16_t* icdf, int sym) {
      const int lo = sym ? 32768 - icdf[sym - 1] : 0, hi = 32768 - icdf[sym];
      return (uint8_t)std::lround(2 * std::log2(32768.0 / (hi - lo > 0 ? hi - lo : 1)));
    };
    for (int sz = 0; sz < 4; sz++)
      for (int t = 0; t < TX_TYPES; t++) {
        const int set = av1c_inter_tx_set(sz, 0), sym = inter_symbol[set][t];
        inter_bits2[sz][t] = 0;
        if (sym < 0) continue;
        if (set == TX_SET_INTER_1) inter_bits2[sz][t] = bits2(spec::Default_Inter_Tx_Type_Set1_Cdf[sz], sym);
        else if (set == TX_SET_INTER_2) inter_bits2[sz][t] = bits2(spec::Default_Inter_Tx_Type_Set2_Cdf, sym);
        else inter_bits2[sz][t] = bits2(spec::Default_Inter_Tx_Type_Set3_Cdf[sz], sym);
      }
    for (int n = 2; n <= 4; n++) {
      const int o = scan_offset(n), size = 1 << (2 * n);
      for (int i = 0; i < size; i++) {
        mrow[o + i] = n == 2 ? spec::Mrow_Scan_4x4[i] : (n == 3 ? spec::Mrow_Scan_8x8[i] : spec::Mrow_Scan_16x16[i]);
        mcol[o + i] = n == 2 ? spec::Mcol_Scan_4x4[i] : (n == 3 ? spec::Mcol_Scan_8x8[i] : spec::Mcol_Scan_16x16[i]);
      }
      for (int i = 0; i < size; i++) {
        inv_mrow[o + mrow[o + i]] = (uint16_t)i;
        inv_mcol[o + mcol[o + i]] = (uint16_t)i;
      }
    }
  }
  // The scan of a transform block of side 1 << n with the given type (get_scan),
  // or null for the default scan.
  const uint16_t* class_scan(int n, int tx_type) const {
    const int cls = av1c_tx_class(tx_type);
    if (cls == TX_CLASS_2D || n > 4) return nullptr;
    return (cls == TX_CLASS_VERT ? mrow : mcol) + scan_offset(n);
  }
};
inline const TxTypeTables& tx_type_tables() {
  static const TxTypeTables t;
  return t;
}

}  // namespace av1c
