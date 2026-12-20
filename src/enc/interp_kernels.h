// Interpolation filters chosen after the motion decisions. This file is a
// part of inter_kernels.h, which includes it: the same rules hold (a function
// handles one element and only writes what belongs to it, all arithmetic is
// in integers, and the CPU and CUDA drivers run the same code).
//
// The motion decisions predict with one filter (InterCtx::filt). When the
// frame or its blocks choose (filt_mode IK_FILT_FRAME, IK_SWITCHABLE or
// IK_FILT_EITHER), the steps below then cost the luma prediction of every
// unit, with the vectors of its block, under each filter, as ik_unit_cost
// does (squared error of the quantized 8x8 transform of the residual plus
// the estimated bits of its levels):
//  - every block takes the cheapest of EIGHTTAP, EIGHTTAP_SMOOTH and
//    EIGHTTAP_SHARP, the filters a block may name (ik_filt_block);
//  - every superblock sums the costs of its blocks under each filter, and
//    under the filters its blocks took plus filt_bias half bits a block for
//    naming them (ik_filt_sb);
//  - one element compares the sums of the frame and sets its
//    interpolation_filter: the cheapest single filter (BILINEAR too), or
//    SWITCHABLE (ik_filt_frame);
//  - with a single filter every unit takes it (ik_filt_apply).
// The prediction step then reads the filter of each block from ifilt.
#pragma once

namespace av1c {

// Sums per superblock: the costs of its blocks under the four filters, under
// the filters they chose with what naming them costs, and the cost of all of
// them taking their best filter without that.
enum { IK_FILT_SUMS = 6, IK_FILT_SWITCH = 4, IK_FILT_BEST = 5 };

// What unit (ux, uy) costs predicted with each filter: entry f of its psad.
AV1C_HD void ik_filt_piece(const InterCtx& c, int ux, int uy) {
  const size_t u = (size_t)uy * c.w8 + ux, o = ik_origin(c, ux, uy);
  const int mvr = c.mv[o * 2], mvc = c.mv[o * 2 + 1];
  const bool comp = c.comp && c.refi[o] == 2;
  const int pr = comp ? c.mv2[o * 2] : 0, pc = comp ? c.mv2[o * 2 + 1] : 0;
  const int n = c.filt_mode == IK_SWITCHABLE ? 3 : 4;
  const IkQ q = ik_q(c, ux, uy);
  uint64_t srow[8], pred[8];
  ik_src8(c, ux, uy, srow);
  for (int f = 0; f < n; f++) {
    if (comp)
      ik_predict_comp(c, 0, ux * 8, uy * 8, 8, 8, 2 * mvc, 2 * mvr, 2 * pc, 2 * pr, f, pred);
    else
      ik_predict_piece(ik_ref_plane(c, o, 0), c.stride[0], c.vis_w[0] - 1, c.vis_h[0] - 1, ux * 8, uy * 8, 8,
                       8, 2 * mvc, 2 * mvr, f, pred);
    c.psad[u * IK_CANDS + f] = ik_unit_cost(c, q, srow, pred);
  }
}

// The filter of the block whose first unit is (ux, uy), and at that unit
// its costs for the superblock's sums (entries IK_SADS + i); other units are
// ignored. A block whose vectors are whole samples in luma and chroma
// predicts the same with any filter and keeps EIGHTTAP.
AV1C_HD void ik_filt_block(const InterCtx& c, int ux, int uy) {
  if (!ik_is_origin(c, ux, uy)) return;
  const size_t u = (size_t)uy * c.w8 + ux;
  const int n = c.filt_mode == IK_SWITCHABLE ? 3 : 4;
  uint32_t cost[4] = {0, 0, 0, 0};
  for (int f = 0; f < n; f++) cost[f] = ik_block_psad(c, ux, uy, f);
  const bool comp = c.comp && c.refi[u] == 2;
  const int any = c.mv[u * 2] | c.mv[u * 2 + 1] | (comp ? c.mv2[u * 2] | c.mv2[u * 2 + 1] : 0);
  // Blocks lean to the filter of the motion decisions, which most of them
  // take: naming it is taken to cost half a bit, another filter filt_bias
  // half bits.
  const int d = c.filt < IK_BILINEAR ? c.filt : IK_EIGHTTAP;
  const int64_t bit = ik_lam(ik_q(c, ux, uy), c.mode_bit);
  auto total = [&](int f) { return (int64_t)cost[f] + (f == d ? bit >> 1 : (bit * c.filt_bias) >> 1); };
  int b = d, best = 0;
  if (c.filt_fuzz) {
    uint32_t h = ik_hash(c.fuzz_seed ^ 0x1F17u, c.frame_index);
    b = (int)(ik_hash(h, (uint32_t)u) % 3);
  } else if (any & 15) {
    for (int f = 0; f < 3; f++) {
      if (total(f) < total(b)) b = f;
      if (cost[f] < cost[best]) best = f;
    }
  }
  const int bl = c.blk[u], n8 = 1 << (bl - 3);
  for (int v = uy; v < av1c_min(uy + n8, c.h8); v++)
    for (int x = ux; x < av1c_min(ux + n8, c.w8); x++) c.ifilt[(size_t)v * c.w8 + x] = (uint8_t)b;
  uint32_t* s = c.psad + u * IK_CANDS + IK_SADS;
  for (int f = 0; f < 4; f++) s[f] = cost[f];
  s[IK_FILT_SWITCH] = (uint32_t)total(b);
  s[IK_FILT_BEST] = cost[best];
}

// The sums of superblock (sx, sy) of the units of the frame.
AV1C_HD void ik_filt_sb(const InterCtx& c, int sx, int sy) {
  int64_t sum[IK_FILT_SUMS] = {0, 0, 0, 0, 0, 0};
  for (int uy = sy * 8; uy < av1c_min(sy * 8 + 8, c.h8); uy++)
    for (int ux = sx * 8; ux < av1c_min(sx * 8 + 8, c.w8); ux++) {
      if (!ik_is_origin(c, ux, uy)) continue;
      const uint32_t* s = c.psad + ((size_t)uy * c.w8 + ux) * IK_CANDS + IK_SADS;
      for (int i = 0; i < IK_FILT_SUMS; i++) sum[i] += s[i];
    }
  int64_t* out = c.fcost + ((size_t)sy * ((c.w8 + 7) >> 3) + sx) * IK_FILT_SUMS;
  for (int i = 0; i < IK_FILT_SUMS; i++) out[i] = sum[i];
}

// The interpolation_filter of the frame, after the units of ifilt.
AV1C_HD void ik_filt_frame(const InterCtx& c) {
  const size_t sbs = (size_t)((c.w8 + 7) >> 3) * ((c.h8 + 7) >> 3);
  int64_t sum[IK_FILT_SUMS] = {0, 0, 0, 0, 0, 0};
  for (size_t i = 0; i < sbs; i++)
    for (int j = 0; j < IK_FILT_SUMS; j++) sum[j] += c.fcost[i * IK_FILT_SUMS + j];
  int f = IK_EIGHTTAP;
  for (int i = 1; i < 4; i++)
    if (sum[i] < sum[f]) f = i;
  if (c.filt_mode == IK_SWITCHABLE || (c.filt_mode == IK_FILT_EITHER && sum[IK_FILT_SWITCH] < sum[f]))
    f = IK_SWITCHABLE;
  c.ifilt[(size_t)c.w8 * c.h8] = (uint8_t)f;
  // The sums stay after those of the superblocks (AV1C_FILT_STATS).
  for (int j = 0; j < IK_FILT_SUMS; j++) c.fcost[sbs * IK_FILT_SUMS + j] = sum[j];
}

// With a single filter for the frame every unit takes it.
AV1C_HD void ik_filt_apply(const InterCtx& c, int ux, int uy) {
  const int f = c.ifilt[(size_t)c.w8 * c.h8];
  if (f != IK_SWITCHABLE) c.ifilt[(size_t)uy * c.w8 + ux] = (uint8_t)f;
}

struct IkFiltPiece {
  AV1C_HD void operator()(const InterCtx& c, int x, int y) const { ik_filt_piece(c, x, y); }
};
struct IkFiltBlock {
  AV1C_HD void operator()(const InterCtx& c, int x, int y) const { ik_filt_block(c, x, y); }
};
struct IkFiltSb {
  AV1C_HD void operator()(const InterCtx& c, int x, int y) const { ik_filt_sb(c, x, y); }
};
struct IkFiltFrame {
  AV1C_HD void operator()(const InterCtx& c, int, int) const { ik_filt_frame(c); }
};
struct IkFiltApply {
  AV1C_HD void operator()(const InterCtx& c, int x, int y) const { ik_filt_apply(c, x, y); }
};

// The steps, after the motion decisions and before the prediction.
template <class Run>
void ik_filt_frame_steps(const InterCtx& c, Run& run) {
  if (!c.ifilt) return;
  run(IkFiltPiece{}, c.w8, c.h8);
  run(IkFiltBlock{}, c.w8, c.h8);
  run(IkFiltSb{}, (c.w8 + 7) >> 3, (c.h8 + 7) >> 3);
  run(IkFiltFrame{}, 1, 1);
  if (c.filt_mode != IK_SWITCHABLE) run(IkFiltApply{}, c.w8, c.h8);
}

}  // namespace av1c
