// Intra blocks in inter frames. This file is a part of inter_kernels.h, which
// includes it: the same rules hold (a function handles one element and only
// writes what belongs to it, all arithmetic is in integers, and the CPU and
// CUDA drivers run the same code).
//
// A block of an inter frame may be coded as an intra block: predicted from
// the reconstructed samples above it and to its left, as they are before
// deblocking. It keeps the size the motion search gave it and has one luma
// transform block of that size.
//
// The residual steps first code every block as an inter block. Then:
//  - every block picks its best intra mode by SAD, predicting from the source
//    samples around it; a block whose intra SAD compares well with its inter
//    SAD becomes a candidate;
//  - a candidate is tried for real: predicted from the reconstruction,
//    transformed, and its cost (squared error plus lambda times estimated
//    bits) compared with the cost of the inter block that is already there.
//    When it wins, its prediction, levels and reconstruction replace those
//    of the inter block; otherwise nothing changes.
//
// A candidate can only be tried once the samples it predicts from are final,
// so the trials run in waves: a candidate is in wave 1 of its superblock when
// no other candidate is above it or to its left, else in the wave after the
// last of those. The waves of a superblock run one after the other inside
// one kernel (see the `waves` call of ik_intra_frame). What a candidate needs
// from another superblock must be final before that kernel starts, so the
// whole runs for a few rounds; a candidate that is still waiting after the
// last round stays an inter block.
#pragma once
#include "../av1/intra.h"

namespace av1c {

// Luma modes the blocks choose from: those that only read the row above, the
// column to the left and the corner, and need no edge filter.
enum { IK_INTRA_MODES = 7, IK_INTRA_WAVES = 15 };

AV1C_HD int ik_intra_mode(int i) {
  static const uint8_t m[IK_INTRA_MODES] = {DC_PRED,     V_PRED,        H_PRED,       PAETH_PRED,
                                            SMOOTH_PRED, SMOOTH_V_PRED, SMOOTH_H_PRED};
  return m[i];
}

// About the bits of signalling mode i.
AV1C_HD int ik_intra_mode_bits(int i) {
  static const uint8_t b[IK_INTRA_MODES] = {1, 4, 4, 3, 4, 5, 5};
  return b[i];
}

// The modes of an intra block as one non-zero byte.
AV1C_HD int ik_intra_pack(int ymode, int uvmode) { return (ymode + 1) | (uvmode << 4); }
AV1C_HD int ik_intra_ymode(int packed) { return (packed & 15) - 1; }
AV1C_HD int ik_intra_uvmode(int packed) { return packed >> 4; }

// Transform type of the transform block of plane pl of an intra block of side
// 1 << bl. That of chroma follows from the chroma mode (compute_tx_type).
AV1C_HD int ik_intra_tx_type(int pl, int bl, int packed) {
  if (pl == 0) return DCT_DCT;
  return bl - 1 >= 5 ? DCT_DCT : mode_to_txfm(ik_intra_uvmode(packed));
}

// The samples around a block that its intra prediction reads.
struct IkIntraEdges {
  uint8_t above[16 + INTRA_EDGE_MAX], left[16 + INTRA_EDGE_MAX];
  int have_left, have_above;
};

// Gathers them for plane pl of the block of side 1 << bl whose first unit is
// (ox, oy), from the plane `from` (source or reconstruction). Samples of
// another tile are not available.
AV1C_HD void ik_intra_edges(const InterCtx& c, const uint8_t* from, int pl, int ox, int oy, int bl,
                            IkIntraEdges& e) {
  const int ss = pl > 0, N = 1 << (bl - ss), unit = 8 >> ss;
  e.have_left = ox % c.tile_w8 != 0;
  e.have_above = oy % c.tile_h8 != 0;
  intra_edges(from, c.stride[pl], ox * unit, oy * unit, N, N, e.have_left, e.have_above, 0, 0,
              ((c.mi_cols * 4) >> ss) - 1, ((c.mi_rows * 4) >> ss) - 1, e.above + 16, e.left + 16);
}

// The size x size samples at row i0, column j0 of the prediction of a block
// of side 1 << n.
AV1C_HD void ik_intra_rect(const IkIntraEdges& e, int mode, int n, int i0, int j0, int size,
                           uint8_t* dst, int dst_stride) {
  intra_predict_rect(mode, 0, n, n, e.have_left, e.have_above, e.above + 16, e.left + 16, i0,
                     i0 + size, j0, j0 + size, dst, dst_stride);
}

// ---- candidates ------------------------------------------------------------------

// True when the inter prediction of the block whose first unit is o leaves
// enough residual for an intra block to be worth a look.
AV1C_HD bool ik_intra_wanted(const InterCtx& c, size_t o) {
  if (c.blk[o] > c.intra_max_bl) return false;
  const int ox = (int)(o % c.w8), oy = (int)(o / c.w8), n8 = 1 << (c.blk[o] - 3);
  const int units = (av1c_min(ox + n8, c.w8) - ox) * (av1c_min(oy + n8, c.h8) - oy);
  return (uint64_t)c.sad[o] >= (uint64_t)units * (uint32_t)c.intra_min_sad;
}

// SADs of the luma samples of unit (ux, uy) for the intra modes of its block,
// predicted from the source.
AV1C_HD void ik_intra_sads(const InterCtx& c, int ux, int uy) {
  const size_t u = (size_t)uy * c.w8 + ux, o = ik_origin(c, ux, uy);
  if (c.intra_force || !ik_intra_wanted(c, o)) return;
  const int ox = (int)(o % c.w8), oy = (int)(o / c.w8), bl = c.blk[o];
  IkIntraEdges e;
  ik_intra_edges(c, c.src[0], 0, ox, oy, bl, e);
  uint64_t srow[8];
  ik_src8(c, ux, uy, srow);
  for (int i = 0; i < IK_INTRA_MODES; i++) {
    uint8_t pred[64];
    ik_intra_rect(e, ik_intra_mode(i), bl, (uy - oy) * 8, (ux - ox) * 8, 8, pred, 8);
    uint32_t s = 0;
    for (int r = 0; r < 8; r++)
      for (int q = 0; q < 8; q++)
        s += (uint32_t)av1c_abs((int)((srow[r] >> (q * 8)) & 255) - pred[r * 8 + q]);
    c.isad[u * 8 + i] = (uint16_t)s;
  }
}

// Decides whether the block whose first unit is (ux, uy) is a candidate, and
// with which modes; other units are ignored. Also clears what the frame
// before left in imode.
AV1C_HD void ik_intra_pick(const InterCtx& c, int ux, int uy) {
  if (!ik_is_origin(c, ux, uy)) return;
  const size_t u = (size_t)uy * c.w8 + ux;
  const int n8 = 1 << (c.blk[u] - 3);
  const int ex = av1c_min(ux + n8, c.w8), ey = av1c_min(uy + n8, c.h8);
  int cand = 0;
  if (c.intra_force) {
    const uint32_t h = ik_hash(ik_hash(0x1D7A0000u + c.frame_index, (uint32_t)(uy * 4096 + ux)),
                               (uint32_t)c.intra_force);
    if (h % (uint32_t)c.intra_force == 0)
      cand = ik_intra_pack(ik_intra_mode((int)((h >> 8) % IK_INTRA_MODES)), DC_PRED);
  } else if (ik_intra_wanted(c, u)) {
    uint32_t best = 0xFFFFFFFFu;
    int bi = 0;
    for (int i = 0; i < IK_INTRA_MODES; i++) {
      uint32_t s = 0;
      for (int v = uy; v < ey; v++)
        for (int x = ux; x < ex; x++) s += c.isad[((size_t)v * c.w8 + x) * 8 + i];
      const uint32_t cost = (s << 4) + (uint32_t)(c.lambda_q4 * ik_intra_mode_bits(i));
      if (cost < best) {
        best = cost;
        bi = i;
      }
    }
    if ((uint64_t)best * 16 <= ((uint64_t)c.sad[u] << 4) * (uint32_t)c.intra_gate_q4)
      cand = ik_intra_pack(ik_intra_mode(bi), DC_PRED);
  }
  for (int v = uy; v < ey; v++)
    for (int x = ux; x < ex; x++) {
      c.icand[(size_t)v * c.w8 + x] = (uint8_t)cand;
      c.imode[(size_t)v * c.w8 + x] = 0;
    }
}

// When the caller chose the candidates (fuzzing), they arrive in imode.
AV1C_HD void ik_intra_seed(const InterCtx& c, int ux, int uy) {
  const size_t u = (size_t)uy * c.w8 + ux;
  c.icand[u] = c.imode[u];
  c.imode[u] = 0;
}

// Half bits of one quantized level, as ik_cost_row counts them.
AV1C_HD int ik_intra_level_bits(int level) {
  return level ? 11 + 4 * (ik_bit_length((uint32_t)av1c_abs(level)) - 1) : 0;
}

// What the samples of unit (ux, uy) cost as the inter block codes them:
// squared error of the reconstruction plus the bits of the levels kept at
// the unit's place. Only for units of candidates.
AV1C_HD void ik_intra_inter_cost(const InterCtx& c, int ux, int uy) {
  const size_t u = (size_t)uy * c.w8 + ux;
  if (!c.icand[u] || c.intra_force) return;
  uint64_t sse = 0;
  int bits2 = 0;
  {
    // A 64x64 transform keeps the levels of its top left 32x32 samples.
    const int stride = c.stride[0], t = c.tx[u], ts = 1 << (t - 3);
    const int tx0 = ux & ~(ts - 1), ty0 = uy & ~(ts - 1);
    const bool kept = t < 6 || (ux - tx0 < 4 && uy - ty0 < 4);
    const size_t at = (size_t)uy * 8 * stride + ux * 8;
    for (int r = 0; r < 8; r++) {
      const uint64_t a = ik_run(c.src[0] + at + (size_t)r * stride, 8).lo;
      const uint64_t b = ik_run(c.rec[0] + at + (size_t)r * stride, 8).lo;
      for (int q = 0; q < 8; q++) {
        const int d = (int)((a >> (q * 8)) & 255) - (int)((b >> (q * 8)) & 255);
        sse += (uint32_t)(d * d);
        if (kept) bits2 += ik_intra_level_bits(c.coef[0][at + (size_t)r * stride + q]);
      }
    }
    if (tx0 == ux && ty0 == uy) bits2 += c.eob[0][u] ? 6 : 2;
  }
  const bool origin = ik_is_origin(c, ux, uy);
  for (int pl = 1; pl < 3; pl++) {
    const int stride = c.stride[pl];
    const size_t at = (size_t)uy * 4 * stride + ux * 4;
    for (int r = 0; r < 4; r++) {
      const uint64_t a = ik_run(c.src[pl] + at + (size_t)r * stride, 4).lo;
      const uint64_t b = ik_run(c.rec[pl] + at + (size_t)r * stride, 4).lo;
      for (int q = 0; q < 4; q++) {
        const int d = (int)((a >> (q * 8)) & 255) - (int)((b >> (q * 8)) & 255);
        sse += (uint32_t)(d * d);
        bits2 += ik_intra_level_bits(c.coef[pl][at + (size_t)r * stride + q]);
      }
    }
    if (origin) bits2 += c.eob[pl][u] ? 6 : 2;
  }
  c.ucost[u] = (int64_t)sse * 64 + ik_lam(ik_q(c, ux, uy), c.intra_lambda) * bits2;
}

// ---- rounds and waves -------------------------------------------------------------

// Gives the candidates of superblock (sbx, sby) their wave of this round: 0
// for one that has to wait for another round. The blocks are visited in the
// order the bitstream codes them, so those above and to the left come first.
AV1C_HD void ik_intra_label(const InterCtx& c, int sbx, int sby) {
  int waves = 0;
  for (int i = 0; i < 64; i++) {
    int dx = 0, dy = 0;
    for (int b = 0; b < 3; b++) {
      dx |= ((i >> (2 * b)) & 1) << b;
      dy |= ((i >> (2 * b + 1)) & 1) << b;
    }
    const int ux = sbx * 8 + dx, uy = sby * 8 + dy;
    if (ux >= c.w8 || uy >= c.h8 || !ik_is_origin(c, ux, uy)) continue;
    const size_t u = (size_t)uy * c.w8 + ux;
    const int n8 = 1 << (c.blk[u] - 3);
    const int ex = av1c_min(ux + n8, c.w8), ey = av1c_min(uy + n8, c.h8);
    int wave = 0;
    if (c.icand[u]) {
      wave = 1;
      // The samples of unit (x, y) are final unless it is a candidate too.
      // Then they are when its wave of this round is over, if it has one
      // and is in this superblock.
      auto needs = [&](int x, int y) {
        const size_t q = (size_t)y * c.w8 + x;
        if (wave < 0 || !c.icand[q]) return;
        const int w = (x >> 3) == sbx && (y >> 3) == sby ? c.iwave[q] : 0;
        wave = w ? av1c_max(wave, w + 1) : -1;
      };
      const bool left = ux % c.tile_w8 != 0, above = uy % c.tile_h8 != 0;
      if (above)
        for (int x = ux; x < ex; x++) needs(x, uy - 1);
      if (left)
        for (int y = uy; y < ey; y++) needs(ux - 1, y);
      if (above && left) needs(ux - 1, uy - 1);
      if (wave < 0 || wave > c.intra_waves) wave = 0;
    }
    for (int v = uy; v < ey; v++)
      for (int x = ux; x < ex; x++) c.iwave[(size_t)v * c.w8 + x] = (uint8_t)wave;
    waves = av1c_max(waves, wave);
  }
  c.inw[(size_t)sby * (c.pw8 >> 3) + sbx] = (uint8_t)waves;
}

// The steps of a wave follow. They are those of the residual of an inter
// block, for the blocks of the wave only, with the prediction in ipred until
// the block is known to become an intra block.

// Predicts unit (ux, uy) of the padded planes when its block is in the wave.
AV1C_HD void ik_intra_predict(const InterCtx& c, int ux, int uy, int wave) {
  const int qx = av1c_min(ux, c.w8 - 1), qy = av1c_min(uy, c.h8 - 1);
  const size_t q = (size_t)qy * c.w8 + qx;
  if (c.iwave[q] != wave) return;
  const int bl = c.blk[q], mask = (1 << (bl - 3)) - 1;
  if ((ux & ~mask) != (qx & ~mask) || (uy & ~mask) != (qy & ~mask)) return;
  const int ox = ux & ~mask, oy = uy & ~mask, m = c.icand[q];
  for (int pl = 0; pl < 3; pl++) {
    const int unit = pl ? 4 : 8;
    IkIntraEdges e;
    ik_intra_edges(c, c.rec[pl], pl, ox, oy, bl, e);
    ik_intra_rect(e, pl ? ik_intra_uvmode(m) : ik_intra_ymode(m), bl - (pl > 0), (uy - oy) * unit,
                  (ux - ox) * unit, unit, c.ipred[pl] + (size_t)uy * unit * c.stride[pl] + ux * unit,
                  c.stride[pl]);
  }
}

// Elements as ik_luma_fwd_col.
AV1C_HD void ik_intra_luma_fwd_col(const InterCtx& c, int x, int uy, int wave) {
  const int stride = c.stride[0], qx = av1c_min(x >> 3, c.w8 - 1);
  const size_t q = (size_t)uy * c.w8 + qx;
  if (c.iwave[q] != wave) return;
  const int bl = c.blk[q], s = 1 << (bl - 3);
  if (uy & (s - 1)) return;
  const int ox = qx & ~(s - 1), j = x - ox * 8;
  if (j >= (1 << bl)) return;
  const size_t at = (size_t)uy * 8 * stride + ox * 8;
  const uint32_t sse =
      av1c_fwd_dct_col(c.src[0] + at, c.ipred[0] + at, stride, c.ftmp[bl - 3] + at, stride, bl, j);
  if (bl == 6) c.colsse[(size_t)uy * stride + x] = sse;
}

// Elements as ik_luma_fwd_row; leaves the cost terms of the row.
AV1C_HD void ik_intra_luma_fwd_row(const InterCtx& c, int ux, int y, int wave) {
  const int stride = c.stride[0], qy = av1c_min(y >> 3, c.h8 - 1);
  const size_t q = (size_t)qy * c.w8 + ux;
  if (c.iwave[q] != wave) return;
  const int bl = c.blk[q], s = 1 << (bl - 3);
  if (ux & (s - 1)) return;
  const int oy = qy & ~(s - 1), i = y - oy * 8;
  if (i >= av1c_min(1 << bl, 32)) return;
  const size_t at = (size_t)oy * 8 * stride + ux * 8;
  av1c_fwd_dct_row(c.ftmp[bl - 3] + at, stride, c.fw[bl - 3] + at, stride, bl, i);
  ik_cost_row(c, ik_q(c, ux, qy), c.fw[bl - 3] + at + (size_t)i * stride, bl, i,
              c.ftmp[bl - 3] + at + (size_t)i * stride);
}

// Elements as ik_chroma_fwd_col.
AV1C_HD void ik_intra_chroma_fwd_col(const InterCtx& c, int x, int uy, int wave) {
  const int qx = av1c_min(x >> 2, c.w8 - 1);
  const size_t q = (size_t)uy * c.w8 + qx;
  if (c.iwave[q] != wave) return;
  const int bl = c.blk[q], s = 1 << (bl - 3);
  if (uy & (s - 1)) return;
  const int ox = qx & ~(s - 1), j = x - ox * 4;
  if (j >= (1 << (bl - 1))) return;
  for (int pl = 1; pl < 3; pl++) {
    const size_t at = (size_t)uy * 4 * c.stride[pl] + ox * 4;
    av1c_fwd_dct_col(c.src[pl] + at, c.ipred[pl] + at, c.stride[pl], c.ctmp[pl - 1] + at,
                     c.stride[pl], bl - 1, j);
  }
}

// Elements as ik_chroma_fwd_row; leaves the cost terms of the row where a row
// has room for them.
AV1C_HD void ik_intra_chroma_fwd_row(const InterCtx& c, int ux, int y, int wave) {
  const int qy = av1c_min(y >> 2, c.h8 - 1);
  const size_t q = (size_t)qy * c.w8 + ux;
  if (c.iwave[q] != wave) return;
  const int bl = c.blk[q], s = 1 << (bl - 3);
  if (ux & (s - 1)) return;
  const int oy = qy & ~(s - 1), i = y - oy * 4;
  if (i >= (1 << (bl - 1))) return;
  for (int pl = 1; pl < 3; pl++) {
    const int stride = c.stride[pl];
    const size_t at = (size_t)oy * 4 * stride + ux * 4;
    av1c_fwd_dct_row(c.ctmp[pl - 1] + at, stride, c.cw[pl - 1] + at, stride, bl - 1, i);
    if (bl - 1 >= 3)
      ik_cost_row(c, ik_q(c, ux, qy), c.cw[pl - 1] + at + (size_t)i * stride, bl - 1, i,
                  c.ctmp[pl - 1] + at + (size_t)i * stride);
  }
}

// ik_cost_sum with the multiplier of the intra decision.
AV1C_HD int64_t ik_intra_cost(const InterCtx& c, const IkQ& q, const int32_t* st, int stride, int n,
                              uint64_t sse) {
  const int tw = av1c_min(1 << n, 32);
  int64_t kept = 0, err = 0, bits2 = 0;
  for (int i = 0; i < tw; i++) {
    const int32_t* r = st + (size_t)i * stride;
    kept += (int64_t)(((uint64_t)(uint32_t)r[1] << 32) | (uint32_t)r[0]);
    err += (int64_t)(((uint64_t)(uint32_t)r[3] << 32) | (uint32_t)r[2]);
    bits2 += r[4];
  }
  bits2 += bits2 ? 6 : 2;
  const int64_t total = (int64_t)sse * 64;
  return (n == 6 && total > kept ? total - kept : 0) + err + ik_lam(q, c.intra_lambda) * bits2;
}

// Cost of the transform block of chroma plane pl of the block of the wave
// whose first unit is (ux, uy); n is the log2 of its side.
AV1C_HD int64_t ik_intra_chroma_cost(const InterCtx& c, int pl, int ux, int uy, int n) {
  const int stride = c.stride[pl];
  const size_t at = (size_t)uy * 4 * stride + ux * 4;
  const IkQ q = ik_q(c, ux, uy);
  if (n >= 3) return ik_intra_cost(c, q, c.ctmp[pl - 1] + at, stride, n, 0);
  int32_t st[4 * 5];
  for (int i = 0; i < 4; i++)
    ik_cost_row(c, q, c.cw[pl - 1] + at + (size_t)i * stride, n, i, st + i * 5);
  return ik_intra_cost(c, q, st, 5, n, 0);
}

// Decides the block of the wave whose first unit is (ux, uy): it becomes an
// intra block when that costs less than the inter block. Either way it is no
// longer a candidate.
AV1C_HD void ik_intra_decide(const InterCtx& c, int ux, int uy, int wave) {
  const size_t u = (size_t)uy * c.w8 + ux;
  if (c.iwave[u] != wave || !ik_is_origin(c, ux, uy)) return;
  const int bl = c.blk[u], n8 = 1 << (bl - 3);
  const int ex = av1c_min(ux + n8, c.w8), ey = av1c_min(uy + n8, c.h8);
  bool commit = c.intra_force || c.fuzz_seed;
  if (!commit) {
    const int stride = c.stride[0];
    uint64_t sse = 0;
    if (bl == 6)
      for (int j = 0; j < 64; j++) sse += c.colsse[(size_t)uy * stride + ux * 8 + j];
    const IkQ q = ik_q(c, ux, uy);
    const int64_t lambda = ik_lam(q, c.intra_lambda);
    int64_t intra = ik_intra_cost(c, q, c.ftmp[bl - 3] + (size_t)uy * 8 * stride + ux * 8, stride, bl, sse) +
                    lambda * c.intra_bias;
    for (int pl = 1; pl < 3; pl++) intra += ik_intra_chroma_cost(c, pl, ux, uy, bl - 1);
    // The inter block: its units, and the bits of its vector as the sharing
    // passes count them.
    int cand[IK_SHARE_CANDS][5];
    const int nc = ik_share_cands(c, c.mv, c.refi, nullptr, ux, uy, cand);
    const int ri = c.refs > 1 ? c.refi[u] : 0;
    int rate = 1 << 20;
    for (int i = 0; i < nc; i++)
      if (cand[i][2] == ri || (cand[i][0] | cand[i][1]) == 0)
        rate = av1c_min(rate, ik_mv_bits((c.mv[u * 2] - cand[i][0]) >> 1) +
                                  ik_mv_bits((c.mv[u * 2 + 1] - cand[i][1]) >> 1));
    int64_t inter = lambda * (2 * rate);
    for (int v = uy; v < ey; v++)
      for (int x = ux; x < ex; x++) inter += c.ucost[(size_t)v * c.w8 + x];
    commit = intra < inter;
  }
  const int m = c.icand[u];
  for (int v = uy; v < ey; v++)
    for (int x = ux; x < ex; x++) {
      const size_t q = (size_t)v * c.w8 + x;
      c.icand[q] = 0;
      if (commit) {
        c.imode[q] = (uint8_t)m;
        c.tx[q] = (uint8_t)bl;
        c.lft[q] = lf_sizes(bl, bl);
        c.lfc[q] = lf_sizes(av1c_min(bl - 1, 5), av1c_min(bl - 1, 5));
      }
    }
}

// The rest of a wave only works on the blocks that became intra blocks.

// Elements as ik_luma_fwd_row.
AV1C_HD void ik_intra_luma_quant_row(const InterCtx& c, int ux, int y, int wave) {
  const int stride = c.stride[0], qy = av1c_min(y >> 3, c.h8 - 1);
  const size_t q = (size_t)qy * c.w8 + ux;
  if (c.iwave[q] != wave || !c.imode[q]) return;
  const int bl = c.blk[q], s = 1 << (bl - 3);
  if (ux & (s - 1)) return;
  const int oy = qy & ~(s - 1), i = y - oy * 8;
  if (i >= av1c_min(1 << bl, 32)) return;
  const size_t at = (size_t)y * stride + ux * 8;
  c.ftmp[bl - 3][at] = ik_quant_row(c, ik_q(c, ux, qy), c.fw[bl - 3] + at, c.coef[0] + at, bl, i);
}

// Elements as ik_chroma_fwd_row.
AV1C_HD void ik_intra_chroma_quant_row(const InterCtx& c, int ux, int y, int wave) {
  const int qy = av1c_min(y >> 2, c.h8 - 1);
  const size_t q = (size_t)qy * c.w8 + ux;
  if (c.iwave[q] != wave || !c.imode[q]) return;
  const int bl = c.blk[q], s = 1 << (bl - 3);
  if (ux & (s - 1)) return;
  const int oy = qy & ~(s - 1), i = y - oy * 4;
  if (i >= (1 << (bl - 1))) return;
  for (int pl = 1; pl < 3; pl++) {
    const size_t at = (size_t)y * c.stride[pl] + ux * 4;
    c.ctmp[pl - 1][at] = ik_quant_row(c, ik_q(c, ux, qy), c.cw[pl - 1] + at, c.coef[pl] + at, bl - 1, i);
  }
}

// End of block positions of the three transform blocks of the block whose
// first unit is (ux, uy).
AV1C_HD void ik_intra_eob(const InterCtx& c, int ux, int uy, int wave) {
  const size_t u = (size_t)uy * c.w8 + ux;
  if (c.iwave[u] != wave || !c.imode[u] || !ik_is_origin(c, ux, uy)) return;
  const int bl = c.blk[u];
  c.eob[0][u] = (uint16_t)ik_eob_max(c.ftmp[bl - 3] + (size_t)uy * 8 * c.stride[0] + ux * 8,
                                     c.stride[0], bl);
  for (int pl = 1; pl < 3; pl++)
    c.eob[pl][u] = (uint16_t)ik_eob_max(c.ctmp[pl - 1] + (size_t)uy * 4 * c.stride[pl] + ux * 4,
                                        c.stride[pl], bl - 1);
}

// Elements as ik_luma_fwd_row.
AV1C_HD void ik_intra_luma_inv_row(const InterCtx& c, int ux, int y, int wave) {
  const int stride = c.stride[0], qy = av1c_min(y >> 3, c.h8 - 1);
  const size_t q = (size_t)qy * c.w8 + ux;
  if (c.iwave[q] != wave || !c.imode[q]) return;
  const int bl = c.blk[q], s = 1 << (bl - 3);
  if (ux & (s - 1)) return;
  const int oy = qy & ~(s - 1), i = y - oy * 8;
  if (i >= (1 << bl) || !c.eob[0][(size_t)oy * c.w8 + ux]) return;
  const size_t at = (size_t)oy * 8 * stride + ux * 8;
  av1c_inv_dct_row(c.fw[bl - 3] + at, stride, c.ftmp[bl - 3] + at, stride, bl, i);
}

// Elements as ik_chroma_fwd_row.
AV1C_HD void ik_intra_chroma_inv_row(const InterCtx& c, int ux, int y, int wave) {
  const int qy = av1c_min(y >> 2, c.h8 - 1);
  const size_t q = (size_t)qy * c.w8 + ux;
  if (c.iwave[q] != wave || !c.imode[q]) return;
  const int bl = c.blk[q], s = 1 << (bl - 3);
  if (ux & (s - 1)) return;
  const int oy = qy & ~(s - 1), i = y - oy * 4;
  if (i >= (1 << (bl - 1))) return;
  for (int pl = 1; pl < 3; pl++) {
    if (!c.eob[pl][(size_t)oy * c.w8 + ux]) continue;
    const size_t at = (size_t)oy * 4 * c.stride[pl] + ux * 4;
    av1c_inv_dct_row(c.cw[pl - 1] + at, c.stride[pl], c.ctmp[pl - 1] + at, c.stride[pl], bl - 1, i);
  }
}

// Elements as ik_luma_fwd_col: the prediction of the column goes to the
// reconstruction, with its residual.
AV1C_HD void ik_intra_luma_inv_col(const InterCtx& c, int x, int uy, int wave) {
  const int stride = c.stride[0], qx = av1c_min(x >> 3, c.w8 - 1);
  const size_t q = (size_t)uy * c.w8 + qx;
  if (c.iwave[q] != wave || !c.imode[q]) return;
  const int bl = c.blk[q], s = 1 << (bl - 3);
  if (uy & (s - 1)) return;
  const int ox = qx & ~(s - 1), j = x - ox * 8;
  if (j >= (1 << bl)) return;
  const size_t at = (size_t)uy * 8 * stride + ox * 8;
  for (int i = 0; i < (1 << bl); i++)
    c.rec[0][at + (size_t)i * stride + j] = c.ipred[0][at + (size_t)i * stride + j];
  if (c.eob[0][(size_t)uy * c.w8 + ox])
    av1c_inv_dct_col_add(c.ftmp[bl - 3] + at, stride, bl, j, c.rec[0] + at, stride);
}

// Elements as ik_chroma_fwd_col.
AV1C_HD void ik_intra_chroma_inv_col(const InterCtx& c, int x, int uy, int wave) {
  const int qx = av1c_min(x >> 2, c.w8 - 1);
  const size_t q = (size_t)uy * c.w8 + qx;
  if (c.iwave[q] != wave || !c.imode[q]) return;
  const int bl = c.blk[q], s = 1 << (bl - 3);
  if (uy & (s - 1)) return;
  const int ox = qx & ~(s - 1), j = x - ox * 4;
  if (j >= (1 << (bl - 1))) return;
  for (int pl = 1; pl < 3; pl++) {
    const int stride = c.stride[pl];
    const size_t at = (size_t)uy * 4 * stride + ox * 4;
    for (int i = 0; i < (1 << (bl - 1)); i++)
      c.rec[pl][at + (size_t)i * stride + j] = c.ipred[pl][at + (size_t)i * stride + j];
    if (c.eob[pl][(size_t)uy * c.w8 + ox])
      av1c_inv_dct_col_add(c.ctmp[pl - 1] + at, stride, bl - 1, j, c.rec[pl] + at, stride);
  }
}

// ---- the steps ---------------------------------------------------------------------

#define IK_INTRA_STEP(name, call)                                         \
  struct name {                                                           \
    AV1C_HD void operator()(const InterCtx& c, int x, int y) const { call; } \
  }
// A step of a wave also gets the number of the wave, from 1.
#define IK_INTRA_WAVE_STEP(name, call)                                              \
  struct name {                                                                     \
    AV1C_HD void operator()(const InterCtx& c, int x, int y, int wave) const { call; } \
  }
IK_INTRA_STEP(IkIntraSads, ik_intra_sads(c, x, y));
IK_INTRA_STEP(IkIntraPick, ik_intra_pick(c, x, y));
IK_INTRA_STEP(IkIntraSeed, ik_intra_seed(c, x, y));
IK_INTRA_STEP(IkIntraInterCost, ik_intra_inter_cost(c, x, y));
IK_INTRA_STEP(IkIntraLabel, ik_intra_label(c, x, y));
IK_INTRA_WAVE_STEP(IkIntraPredict, ik_intra_predict(c, x, y, wave));
IK_INTRA_WAVE_STEP(IkIntraLumaFwdCol, ik_intra_luma_fwd_col(c, x, y, wave));
IK_INTRA_WAVE_STEP(IkIntraLumaFwdRow, ik_intra_luma_fwd_row(c, x, y, wave));
IK_INTRA_WAVE_STEP(IkIntraChromaFwdCol, ik_intra_chroma_fwd_col(c, x, y, wave));
IK_INTRA_WAVE_STEP(IkIntraChromaFwdRow, ik_intra_chroma_fwd_row(c, x, y, wave));
IK_INTRA_WAVE_STEP(IkIntraDecide, ik_intra_decide(c, x, y, wave));
IK_INTRA_WAVE_STEP(IkIntraLumaQuantRow, ik_intra_luma_quant_row(c, x, y, wave));
IK_INTRA_WAVE_STEP(IkIntraChromaQuantRow, ik_intra_chroma_quant_row(c, x, y, wave));
IK_INTRA_WAVE_STEP(IkIntraEob, ik_intra_eob(c, x, y, wave));
IK_INTRA_WAVE_STEP(IkIntraLumaInvRow, ik_intra_luma_inv_row(c, x, y, wave));
IK_INTRA_WAVE_STEP(IkIntraChromaInvRow, ik_intra_chroma_inv_row(c, x, y, wave));
IK_INTRA_WAVE_STEP(IkIntraLumaInvCol, ik_intra_luma_inv_col(c, x, y, wave));
IK_INTRA_WAVE_STEP(IkIntraChromaInvCol, ik_intra_chroma_inv_col(c, x, y, wave));
#undef IK_INTRA_STEP
#undef IK_INTRA_WAVE_STEP

// A step of a wave as a step of its own, for a driver that runs the waves of
// all cells one after the other.
template <class Step>
struct IkAtWave {
  Step step;
  int wave;
  AV1C_HD void operator()(const InterCtx& c, int x, int y) const { step(c, x, y, wave); }
};

// The intra steps of a frame, between the residual of the inter blocks and
// deblocking. Besides what ik_frame asks of `run`:
// run.enter(phase) says which phase the steps that follow belong to;
// run.waves(threads, cx, cy, count, max, parts...) is a group whose parts
// run in this order once for every wave w = 1 .. count[cell] of a cell
// (count has cx * cy entries, none above max), as step(c, x, y, w). A cell
// may finish all its waves before another starts: an element reads what
// earlier parts and waves wrote in its own cell, or what was there before
// the call.
// With `decide` the blocks choose; without, the caller's candidates in imode
// all become intra blocks when their turn comes within the rounds.
template <class Run>
void ik_intra_frame(const InterCtx& c, bool decide, Run& run) {
  const int lw = c.pw8 * 8, lh = c.ph8 * 8, sx = c.pw8 >> 3, sy = c.ph8 >> 3;
  const int w8 = c.w8, h8 = c.h8;
  run.enter(IK_PHASE_INTRA);
  if (decide)
    run.group(64, sx, sy, ik_part(IkIntraSads{}, 8, 8, w8, h8), ik_part(IkIntraPick{}, 8, 8, w8, h8),
              ik_part(IkIntraInterCost{}, 8, 8, w8, h8));
  else
    run(IkIntraSeed{}, w8, h8);
  for (int round = 0; round < c.intra_rounds; round++) {
    // A superblock reads which blocks of its neighbours are still candidates.
    run(IkIntraLabel{}, sx, sy);
    run.waves(256, sx, sy, c.inw, IK_INTRA_WAVES, ik_part(IkIntraPredict{}, 8, 8, c.pw8, c.ph8),
              ik_part(IkIntraLumaFwdCol{}, 64, 8, lw, h8), ik_part(IkIntraLumaFwdRow{}, 8, 64, w8, lh),
              ik_part(IkIntraChromaFwdCol{}, 32, 8, lw / 2, h8),
              ik_part(IkIntraChromaFwdRow{}, 8, 32, w8, lh / 2), ik_part(IkIntraDecide{}, 8, 8, w8, h8),
              ik_part(IkIntraLumaQuantRow{}, 8, 64, w8, lh),
              ik_part(IkIntraChromaQuantRow{}, 8, 32, w8, lh / 2), ik_part(IkIntraEob{}, 8, 8, w8, h8),
              ik_part(IkIntraLumaInvRow{}, 8, 64, w8, lh),
              ik_part(IkIntraChromaInvRow{}, 8, 32, w8, lh / 2),
              ik_part(IkIntraLumaInvCol{}, 64, 8, lw, h8),
              ik_part(IkIntraChromaInvCol{}, 32, 8, lw / 2, h8));
  }
  run.phase(IK_PHASE_INTRA);
}

}  // namespace av1c
