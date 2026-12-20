// Transform types of the transform blocks of inter blocks. This file is a
// part of inter_kernels.h, which includes it: the same rules hold (a function
// handles one element and only writes what belongs to it, all arithmetic is
// in integers, and the CPU and CUDA drivers run the same code).
//
// With c.txt set (tx_types or tx_type_fuzz), frames have reduced_tx_set 0 and
// every luma transform block of an inter block has a type of the set of its
// size (av1c_inter_tx_set): 16 types at 8x8, 12 at 16x16, IDTX or DCT_DCT at
// 32x32, DCT_DCT at 64x64. The chroma of a block follows the luma transform
// block at its origin (av1c_uv_inter_tx_type).
//
// The type is decided after the luma transform size, for the chosen size
// only. The candidates share their column passes: one forward column pass per
// column kind (tcol), then per candidate a row pass and its cost (tcost, one
// per row), the sum per transform block and the choice, and finally the row
// pass of the chosen type into fw, where the steps after it expect the
// coefficients. DCT_DCT needs no pass of its own: ik_luma_fwd_row left its
// coefficients in fw.
//
// The code here reads no tables of its own: the 1D kinds of the types come
// packed in the context (txt_kinds). A function-local table read in the
// column step made the CUDA compiler (12.8) produce wrong transforms there.
#pragma once
#include "../av1/txtype.h"

namespace av1c {

enum { IK_TXT_MAX = 16 };

// The column (vertical) and row (horizontal) 1D kinds of a type, as
// tx_type_col and tx_type_row give them.
AV1C_HD int ik_col_kind(const InterCtx& c, int type) { return (int)(c.txt_kinds >> (4 * type)) & 3; }
AV1C_HD int ik_row_kind(const InterCtx& c, int type) { return (int)(c.txt_kinds >> (4 * type + 2)) & 3; }

// Type of the luma transform block that starts at unit u.
AV1C_HD int ik_luma_type(const InterCtx& c, size_t u) { return c.txt ? c.txt[u] : DCT_DCT; }

// Type of the chroma transform blocks of side 1 << n of the block whose first
// unit is u, once the luma of the block is quantized.
AV1C_HD int ik_uv_type(const InterCtx& c, size_t u, int n) {
  if (!c.txt) return DCT_DCT;
  return av1c_uv_inter_tx_type(c.txt[u], c.eob[0][u], n - 2, 0, c.txt_mask);
}

// Inverse scan (position -> scan index) of a transform block of side 1 << n
// and type t (get_scan).
AV1C_HD const uint16_t* ik_type_iscan(const InterCtx& c, int n, int t) {
  const int cls = av1c_tx_class(t);
  if (cls == TX_CLASS_2D) return c.iscan[n];
  return cls == TX_CLASS_VERT ? c.iscan_mrow[n] : c.iscan_mcol[n];
}

// The candidate types of a luma transform block of side 1 << t (3..5), as a
// mask: those of the level that are in the set of the size. The numbering of
// the types orders them by kind: DCT and ADST (level 1), FLIPADST (2), IDTX
// (3), the one-dimensional classes (4: all 16); 5 is all but IDTX.
AV1C_HD uint32_t ik_txt_level_mask(int level) {
  return level <= 0 ? 0x0001u
                    : level == 1 ? 0x000Fu
                                 : level == 2 ? 0x01FFu : level == 3 ? 0x03FFu : level == 4 ? 0xFFFFu : 0xFDFFu;
}
AV1C_HD uint32_t ik_txt_cands(const InterCtx& c, int t) {
  return c.txt_mask[av1c_inter_tx_set(t - 2, 0)] & ik_txt_level_mask(c.tx_types);
}

// The luma transform block of the chosen size that holds sample column x of
// unit row uy (column pass elements) or sample row y of unit column ux (row
// pass elements): its side t (0 when none, or 64x64, which is DCT_DCT only),
// its first unit and the line of it.
struct IkTxtLine {
  int t, ox, oy, line;
};
AV1C_HD IkTxtLine ik_txt_col_line(const InterCtx& c, int x, int uy) {
  IkTxtLine L = {0, 0, uy, 0};
  const int qx = av1c_min(x >> 3, c.w8 - 1), t = c.tx[(size_t)uy * c.w8 + qx], s = 1 << (t - 3);
  if (t > 5 || (uy & (s - 1))) return L;
  L.ox = qx & ~(s - 1);
  L.line = x - L.ox * 8;
  if (L.line < (1 << t)) L.t = t;
  return L;
}
AV1C_HD IkTxtLine ik_txt_row_line(const InterCtx& c, int ux, int y) {
  IkTxtLine L = {0, ux, 0, 0};
  const int qy = av1c_min(y >> 3, c.h8 - 1), t = c.tx[(size_t)qy * c.w8 + ux], s = 1 << (t - 3);
  if (t > 5 || (ux & (s - 1))) return L;
  L.oy = qy & ~(s - 1);
  L.line = y - L.oy * 8;
  if (L.line < (1 << t)) L.t = t;
  return L;
}

// Gives the luma transform block that starts at unit (ux, uy) DCT_DCT, or
// with tx_type_fuzz its test type: type tx_type_fuzz - 1 where it is allowed
// (1..16), else a random one of the set.
AV1C_HD void ik_txt_pick(const InterCtx& c, int ux, int uy) {
  const size_t u = (size_t)uy * c.w8 + ux;
  const int t = c.tx[u];
  if ((ux | uy) & ((1 << (t - 3)) - 1)) return;
  int type = DCT_DCT;
  if (c.tx_type_fuzz && t <= 5) {
    const uint32_t set = c.txt_mask[av1c_inter_tx_set(t - 2, 0)];
    if (c.tx_type_fuzz <= (uint32_t)TX_TYPES) {
      if (set >> (c.tx_type_fuzz - 1) & 1) type = (int)c.tx_type_fuzz - 1;
    } else {
      uint32_t h = ik_hash(c.tx_type_fuzz, c.frame_index);
      h = ik_hash(h, (uint32_t)(uy * 4096 + ux) ^ 0x7A7Au);
      int count = 0;
      for (int k = 0; k < TX_TYPES; k++) count += set >> k & 1;
      int n = (int)(h % (uint32_t)count);
      for (int k = 0; k < TX_TYPES; k++)
        if ((set >> k & 1) && n-- == 0) type = k;
    }
  }
  c.txt[u] = (uint8_t)type;
}

// Column kinds (bits) the transform block of side 1 << t at unit u needs.
AV1C_HD int ik_txt_kinds(const InterCtx& c, int t, size_t u) {
  if (c.tx_type_fuzz) {
    const int type = c.txt[u];
    return type == DCT_DCT ? 0 : 1 << ik_col_kind(c, type);
  }
  const uint32_t cands = ik_txt_cands(c, t) & ~1u;  // DCT_DCT has its coefficients
  int kinds = 0;
  for (int k = 1; k < TX_TYPES; k++)
    if (cands >> k & 1) kinds |= 1 << ik_col_kind(c, k);
  return kinds;
}

// Forward column pass of kind k (tx_type_col), when the block needs it.
// Elements as ik_luma_fwd_col.
AV1C_HD void ik_txt_col(const InterCtx& c, int k, int x, int uy) {
  const IkTxtLine L = ik_txt_col_line(c, x, uy);
  if (!L.t || !(ik_txt_kinds(c, L.t, (size_t)uy * c.w8 + L.ox) >> k & 1)) return;
  const int stride = c.stride[0];
  const size_t at = (size_t)uy * 8 * stride + L.ox * 8;
  av1c_fwd_col(c.src[0] + at, c.rec[0] + at, stride, c.tcol[k] + at, stride, L.t, L.line, k);
}

// Cost of a row of the block for every candidate: squared error plus
// rd_lambda times the bits of its levels, as ik_cost_row estimates them.
// Elements as ik_luma_fwd_row.
AV1C_HD void ik_txt_row(const InterCtx& c, int ux, int y) {
  const IkTxtLine L = ik_txt_row_line(c, ux, y);
  if (!L.t) return;
  const int stride = c.stride[0], t = L.t;
  const IkQ q = ik_q(c, ux, L.oy);
  const int64_t lam = ik_lam(q, c.rd_lambda);
  const size_t at = ((size_t)L.oy * 8 + L.line) * stride + ux * 8;  // the row in the plane
  const uint32_t cands = ik_txt_cands(c, t);
  int64_t* out = c.tcost + ((size_t)y * c.w8 + ux) * IK_TXT_MAX;
  for (int type = 0; type < TX_TYPES; type++) {
    if (!(cands >> type & 1)) continue;
    int32_t co[32];
    int32_t st[5];
    if (type == DCT_DCT)
      for (int j = 0; j < (1 << t); j++) co[j] = c.fw[t - 3][at + j];
    else
      av1c_fwd_row(c.tcol[ik_col_kind(c, type)] + at, 0, co, 0, t, 0, ik_row_kind(c, type));
    ik_cost_row(c, q, co, t, L.line, st);
    out[type] = (int64_t)(((uint64_t)(uint32_t)st[3] << 32) | (uint32_t)st[2]) + lam * st[4];
  }
}

// Chooses the type of the luma transform block that starts at unit (ux, uy):
// the candidate whose rows cost least, with the bits of its type; DCT_DCT
// when that is as good.
AV1C_HD void ik_txt_decide(const InterCtx& c, int ux, int uy) {
  const size_t u = (size_t)uy * c.w8 + ux;
  const int t = c.tx[u];
  if (t > 5 || ((ux | uy) & ((1 << (t - 3)) - 1))) return;
  const uint32_t cands = ik_txt_cands(c, t);
  const int64_t lam = ik_lam(ik_q(c, ux, uy), c.rd_lambda);
  int64_t best = 0;
  int choice = DCT_DCT;
  for (int type = 0; type < TX_TYPES; type++) {
    if (!(cands >> type & 1)) continue;
    int64_t cost = lam * c.txt_bits2[t - 2][type];
    for (int i = 0; i < (1 << t); i++) cost += c.tcost[((size_t)(uy * 8 + i) * c.w8 + ux) * IK_TXT_MAX + type];
    if (type == DCT_DCT || cost < best) {
      best = cost;
      choice = type;
    }
  }
  c.txt[u] = (uint8_t)choice;
}

// The coefficients of the chosen type, when it is not DCT_DCT, replace those
// ik_luma_fwd_row left. Elements as ik_luma_fwd_row.
AV1C_HD void ik_txt_fwd(const InterCtx& c, int ux, int y) {
  const IkTxtLine L = ik_txt_row_line(c, ux, y);
  if (!L.t) return;
  const int type = c.txt[(size_t)L.oy * c.w8 + ux];
  if (type == DCT_DCT) return;
  const int stride = c.stride[0];
  const size_t at = (size_t)L.oy * 8 * stride + ux * 8;
  av1c_fwd_row(c.tcol[ik_col_kind(c, type)] + at, stride, c.fw[L.t - 3] + at, stride, L.t, L.line,
               ik_row_kind(c, type));
}

}  // namespace av1c
