// The pixel stages of an inter frame as functions that run unchanged on the
// CPU and inside CUDA kernels. Each function handles one element (a pyramid
// sample, a search block, a merge node, an 8x8 unit, a transform block) and
// only writes data that belongs to that element, so the elements of one step
// can run in any order or in parallel. All costs are integers: both targets
// produce the same bits.
//
// ik_frame at the end of this file lists the steps of a frame and the grid of
// elements of each; the CPU and CUDA drivers both run it.
#pragma once
#include <cstring>
#ifdef _MSC_VER
#include <intrin.h>
#endif

#include "../av1/cdef.h"
#include "../av1/defs.h"
#include "../av1/inter_pred.h"
#include "../av1/loopfilter.h"
#include "../av1/quant.h"
#include "../av1/restoration.h"
#include "../av1/txfm.h"
#include "av1c_spec_tables.h"
#include "block_model.h"

namespace av1c {

// One node of the block size decision: the best single block covering a
// (8 << k)-sample square, and the best cost of the square coded in any way.
struct IkNode {
  int16_t mx, my;   // whole samples
  int32_t cost;     // luma SAD of the square coded in the best way
  int32_t merged;   // the square is one block
  int32_t ref;      // index of the reference (mx, my) points into
};

// One level of the luma pyramid; level 0 is the frame itself.
struct IkLevel {
  const uint8_t* cur;
  const uint8_t* ref;
  int stride, w, h;  // samples outside w x h repeat the edge
  int nbx, nby;      // 8x8 blocks
  int16_t* mv;       // per block: x, y in samples of this level
};

// Candidate vectors of one refinement or sharing step, and the values a unit
// keeps for them in psad: with rd_decide entry IK_SADS + i is the SAD of
// candidate i and entry i its cost.
enum { IK_SHARE_CANDS = 10 };  // most candidates of a sharing pass
enum { IK_SADS = IK_SHARE_CANDS + 1, IK_CANDS = 2 * IK_SADS };
enum { IK_MF_SOURCES = 3, IK_MF_NONE = -32768 };
enum { IK_RD_MERGE = 1, IK_RD_SHARE = 2, IK_RD_REFINE = 4, IK_RD_COMP = 8 };
// Interpolation filters: the values of interp_filter, which are also the
// first rows of Subpel_Filters, and how a frame chooses them (filt_mode).
enum { IK_EIGHTTAP = 0, IK_EIGHTTAP_SMOOTH = 1, IK_EIGHTTAP_SHARP = 2, IK_BILINEAR = 3, IK_SWITCHABLE = 4 };
enum { IK_FILT_FRAME = -1, IK_FILT_EITHER = -2 };

struct InterCtx {
  int width, height;  // visible luma size
  int mi_cols, mi_rows, w8, h8;
  int pw8, ph8;       // size of the padded luma plane in 8x8 units
  int dc_q, ac_q, round_q8;
  int round_hi_q8;    // the rounding offset between two levels that are not zero
  const int32_t* sbq; // when superblocks have quantizers of their own, 3 per superblock:
                      // dc_q, ac_q and 256 times what the Lagrange multipliers of the
                      // frame are scaled by there (IkQ); else null
  int64_t rdz_lambda; // rate-distortion zeroing of transform blocks: per half bit, in
                      // squared coefficient units; 0: off
  int lambda_q4;      // SAD-domain Lagrange multiplier, times 16
  int64_t rd_lambda;  // per half bit, in squared coefficient units
  int rd_decide;      // which decisions compare what a candidate costs to code
                      // (ik_unit_cost) instead of its SAD: IK_RD_ bits
  int64_t mode_lambda;  // of that cost: per half bit, in squared coefficient units
  int mode_bit;         // one bit in the unit of that cost
  int mode_block_bits;  // bits a block is taken to cost beyond its vector and its levels
  int comp_bias_bits_q4;  // with IK_RD_COMP: 16 times the bits compound prediction must save
  int min_block_log2, max_block_log2, tx_select, top_range;
  int spread_passes;  // passes of ik_spread_search after the pyramid search
  int wide_range;     // range of the wide search of the level below the top; 0: none
  uint32_t fuzz_seed, frame_index;
  int nlev;
  IkLevel lv[5];
  IkNode* nodes[4];
  int nbx[4], nby[4];

  // Planes: source, reference and reconstruction. vis_w x vis_h is the
  // visible size of each plane; the buffers are padded to whole superblocks.
  const uint8_t* src[3];
  const uint8_t* ref[3];
  uint8_t* rec[3];
  int stride[3], vis_w[3], vis_h[3];

  // Decisions per 8x8 unit.
  uint8_t* blk;     // log2 size of the block covering the unit
  uint8_t* tx;      // log2 size of its luma transform blocks
  // What the deblocking filter sees per unit (LoopFilter::tx and ctx): the
  // transform blocks of luma, those of the block when it has no residual,
  // and those of chroma.
  uint8_t* lft;
  uint8_t* lfc;
  LfLimits lf[4];   // strength of the deblocking filter: luma vertical edges,
                    // luma horizontal edges, U, V
  int16_t* mv;      // row, col in 1/8 sample
  int16_t* field2[3]; // mv2 as it was before a sharing pass after the compound decision
  int comp_share;     // sharing passes after the compound decision
  int16_t* field[3];  // vectors as they were before a pass that changes them:
                      // whole-sample vectors (x, y) of the 8x8 blocks for the
                      // spreading passes, mv for the sharing passes
  uint32_t* sad;    // luma SAD of the block, at its first unit
  uint32_t* psad;   // IK_CANDS per unit: SAD of its samples for candidate vectors
  int64_t* txcost;  // 4 per unit: cost of the transform block of side 8, 16,
                    // 32, 64 that starts there
  uint32_t* widecost; // wide search: per block and window row, the best of the
                      // row for the block and for its four quarters
  int16_t* qmv;     // per block of the level below the wide search: the vector
                    // the wide search found for that quarter, in its samples
  int32_t* topcost; // per block of the top pyramid level: cost of every vector
  uint32_t* colsse; // per luma column and unit row: squared prediction error
                    // of that column of the 64x64 transform block

  // Quantized levels in plane layout and end-of-block positions per unit.
  int16_t* coef[3];
  uint16_t* eob[3];

  // Work planes with the layout of the picture planes: coefficients and the
  // intermediate of the two transform passes. Luma has one pair per transform
  // size (8, 16, 32, 64) because a block tries several. Between the passes
  // the first entries of each row of the intermediate hold per-row results
  // (cost terms, end of block) for the step that sums them per block.
  int32_t* fw[4];
  int32_t* ftmp[4];
  int32_t* cw[2];
  int32_t* ctmp[2];

  const uint16_t* iscan[7];  // by log2 of the transform side: position of each
                             // coefficient in the default scan

  // CDEF (cdef_kernels.h). When cdef_on is set the steps up to the deblocking
  // filter leave the frame in rec as before and the filter writes cdef, which
  // is then the reconstruction.
  int cdef_on;
  int cdef_damping, cdef_bits;           // CdefDamping, cdef_bits
  uint8_t cdef_str[CDEF_MAX_SETS][4];    // strength sets (CdefParams::str)
  uint8_t* cdef[3];    // the filtered planes
  uint8_t* cdef_skip;  // per unit: its block is coded as skipped
  uint8_t* cdef_idx;   // per superblock: its strength set (cdef_bits > 0)
  uint32_t* cdef_sse;  // CDEF_MAX_SETS per unit: squared error after filtering
                       // with each set

  // Intra blocks in inter frames (intra_kernels.h).
  int intra;             // blocks of the frame may be intra blocks
  int intra_force;       // test: about one block in this many is made an intra block
  int intra_rounds;      // see ik_intra_frame
  int intra_waves;       // the most waves a superblock runs in a round
  int intra_max_bl;      // log2 of the side of the largest block that is tried
  int intra_bias;        // half bits an intra block is taken to cost beyond its coefficients
  int intra_gate_q4;     // a block is tried when its intra SAD is below this many 1/16 of its inter SAD
  int intra_min_sad;     // and its inter SAD is at least this per unit
  int64_t intra_lambda;  // per half bit, in squared coefficient units
  int tile_w8, tile_h8;  // size of a tile in units: tiles start at multiples of it
  uint8_t* imode;        // per unit: 0, or the modes of the intra block covering it (ik_intra_pack)
  uint8_t* icand;        // per unit: the same for a block that may still become one
  uint8_t* iwave;        // per unit: the wave of the current round that tries its block, or 0
  uint8_t* inw;          // per superblock: the number of waves of the current round
  uint16_t* isad;        // 8 per unit: SAD of its luma samples for each intra mode
  int64_t* ucost;        // per unit: cost of its samples as the inter block codes them
  uint8_t* ipred[3];     // intra prediction of the blocks being tried, in plane layout

  // The second reference. A block predicts from reference 0 (ref) or from
  // reference 1 (ref2); with refs == 1 nothing below is read.
  int refs;                // references a block chooses from: 1 or 2
  const uint8_t* ref2[3];  // planes of reference 1
  uint8_t* refi;           // per unit: index of the reference of its block (2: see comp)
  uint8_t* fref[3];        // refi as it was before a sharing pass (see field)
  int ref2_scale, ref2_den;  // reference 1 is ref2_scale / ref2_den times as far away in
                           // time as reference 0 (negative: on the other side);
                           // ref2_scale 0: do not try scaled vectors
  int ref2_bias_q4;        // what reference 1 must gain over reference 0, as a
                           // cost (SAD times 16)
  // Compound prediction (with refs == 2): the block of a unit with refi 2
  // predicts from the mean of both references, with the vector mv into
  // reference 0 and mv2 into reference 1.
  int comp;                // blocks may do so
  // With search2 reference 1 has a motion search of its own, like reference
  // 0: its pyramid is lv2ref (level 0 is ref2[0]) and its vectors are lv2mv.
  int search2;
  const uint8_t* lv2ref[5];
  int16_t* lv2mv[5];
  int comp_bias_q4;        // what that must gain over one reference, as a cost
  int16_t* mv2;            // per unit: row, col in 1/8 sample

  // The motion field (use_ref_frame_mvs, section 7.9 of the specification):
  // the vectors of frames coded before, carried along their motion to where
  // they are in this frame. The decoder offers them to the blocks as
  // predictors of their vectors, so the sharing passes offer them too.
  int mf_on;               // the frame has one, and keeps its vectors for later frames
  int mf_n;                // frames whose vectors are projected, in order: a later one
                           // replaces what an earlier one left at a unit
  const uint8_t* mf_src_ref[IK_MF_SOURCES];  // per unit of each: the reference name its
                                             // kept vector points into, 0: none
  const int16_t* mf_src_mv[IK_MF_SOURCES];   // and that vector
  int mf_sign[IK_MF_SOURCES];                // dstSign
  // By that reference name: whether such vectors are projected; clippedNumerator
  // * Div_Mult[clippedDenominator] of the projection to the position, and of
  // those to the vectors into reference 0 and reference 1.
  uint32_t mf_ok[IK_MF_SOURCES];
  int32_t mf_pos[IK_MF_SOURCES][8];
  int32_t mf_dst[IK_MF_SOURCES][8][2];
  uint32_t* mf_key;        // per unit: 0, or which vector lands there (ik_mf_project)
  int16_t* mf;             // per unit: row and col of the projected vector into reference
                           // 0, then into reference 1; row IK_MF_NONE: none
  // What the frame keeps: per unit, the name and the vector. mf_save_name is
  // the name of reference 0 and of reference 1 when it is shown before the
  // frame, else 0: vectors into later frames are not kept.
  uint8_t* mf_save_ref;
  int16_t* mf_save_mv;
  int mf_save_name[2];
  // Loop restoration (lr_kernels.h). When lr_on is set the steps up to the
  // deblocking filter leave the frame in rec, CDEF (cdef_on) writes cdef, and
  // the restoration writes lr_dst, which is then the reconstruction.
  int lr_on;
  uint8_t* lr_dst[3];
  int lr_log2[3];            // log2 of LoopRestorationSize
  int lr_cols[3], lr_rows[3];  // units of each plane
  int lr_types;              // what the search may use: 1 the Wiener filter, 2 the self-guided one
  uint32_t lr_sgr_mask;      // the sets of the self-guided filter it tries
  uint32_t lr_fuzz;          // testing: random units of the types lr_fuzz_type instead of a search
  int lr_fuzz_type[3];       // FrameRestorationType of each plane when fuzzing
  int64_t lr_lambda;         // 256 times the squared error a bit is worth
  int lr_sym_q8[4][3];       // bits of the type of a unit in 1/256, by FrameRestorationType
  int8_t lr_sgr[LR_SGR_SETS][4];  // Sgr_Params
  int8_t lr_wmin[3], lr_wmax[3], lr_wk[3], lr_wmid[3];  // Wiener_Taps_Min, _Max, _K, _Mid
  int8_t lr_xmin[2], lr_xmax[2], lr_xmid[2];            // Sgrproj_Xqd_Min, _Max, _Mid
  LrUnit* lr_unit[3];        // per unit of each plane: the parameters, row by row
  uint8_t* lr_ftype;         // 3: FrameRestorationType of each plane, which the search sets
  int64_t* lr_part;          // LR_PART per element of each plane: what it adds to its unit
  int64_t* lr_sum;           // LR_SUM per unit of each plane (lr_units_max a plane)
  int lr_units_max;
  // Transform types of inter blocks (txtype_kernels.h); all of it is only
  // read when txt is set.
  int tx_types;              // candidates of the decision by cost (ik_txt_level_mask)
  uint32_t tx_type_fuzz;     // test: types of ik_txt_pick instead of the decision
  uint16_t txt_mask[4];      // TxTypeTables::inter_mask
  uint64_t txt_kinds;        // bits 4t..4t+3: tx_type_col and (above it) tx_type_row of type t
  uint8_t txt_bits2[4][16];  // TxTypeTables::inter_bits2
  uint8_t* txt;              // per unit: type of the luma transform block that starts there
  int32_t* tcol[4];          // forward column pass of the chosen size, by column kind
  int64_t* tcost;            // per sample row and unit column: cost of the row for each candidate
  const uint16_t* iscan_mrow[5];  // by log2 of the transform side (2..4): inverse scans of
  const uint16_t* iscan_mcol[5];  // TX_CLASS_VERT and TX_CLASS_HORIZ
  // Interpolation filters (interp_kernels.h): IK_EIGHTTAP and the others.
  int filt;          // the filter the motion decisions predict with
  int filt_mode;     // 0 to 3: every block uses that filter, which is filt; IK_FILT_FRAME:
                     // the frame takes one filter, chosen after the motion decisions;
                     // IK_SWITCHABLE: every block chooses; IK_FILT_EITHER: the frame
                     // chooses between those two
  int filt_fuzz;     // testing: blocks take filters at random (with IK_SWITCHABLE)
  int filt_bias;     // half bits a block is taken to pay for a filter of its own
  uint8_t* ifilt;    // per unit: the filter of its block, and after the units the
                     // interpolation_filter of the frame; null: every block uses filt
  int64_t* fcost;    // per superblock: IK_FILT_SUMS sums of the frame's choice
  // 1/8-sample motion vectors (allow_high_precision_mv).
  int hp;
  int hp_bias_q4;    // 16 times the bits the 1/8-sample refinement step must save
};

AV1C_HD uint32_t ik_hash(uint32_t h, uint32_t v) {
  h ^= v + 0x9E3779B9u + (h << 6) + (h >> 2);
  h ^= h >> 16;
  h *= 0x7FEB352Du;
  h ^= h >> 15;
  h *= 0x846CA68Bu;
  h ^= h >> 16;
  return h;
}

// Number of bits of v: 0 for 0, 32 when the top bit is set.
AV1C_HD int ik_bit_length(uint32_t v) {
#if defined(__CUDA_ARCH__)
  return 32 - __clz((int)v);
#elif defined(_MSC_VER)
  unsigned long i;
  return _BitScanReverse(&i, v) ? (int)i + 1 : 0;
#else
  return v ? 32 - __builtin_clz(v) : 0;
#endif
}

// Approximate cost in bits of coding one motion vector component difference.
AV1C_HD int ik_mv_bits(int d) { return 1 + 2 * ik_bit_length((uint32_t)av1c_abs(d)); }

// The quantizer of a superblock. A block lies in one superblock, so all of
// it is quantized alike and its decisions weigh bits alike.
struct IkQ {
  int dc, ac;  // the steps of the DC and of the other coefficients
  int scale;   // 256 times the square of ac over that of the frame: the Lagrange
               // multipliers, which follow the squared step, are scaled by it
  float rdc, rac;  // 1 / dc and 1 / ac (ik_div)
};
AV1C_HD IkQ ik_q(const InterCtx& c, int ux, int uy) {
  IkQ q;
  q.dc = c.dc_q;
  q.ac = c.ac_q;
  q.scale = 256;
  if (c.sbq) {
    const int32_t* s = c.sbq + ((size_t)(uy >> 3) * ((c.w8 + 7) >> 3) + (ux >> 3)) * 3;
    q.dc = s[0];
    q.ac = s[1];
    q.scale = s[2];
  }
  q.rdc = 1.0f / (float)q.dc;
  q.rac = 1.0f / (float)q.ac;
  return q;
}
// A Lagrange multiplier of the frame as it is in that superblock.
AV1C_HD int64_t ik_lam(const IkQ& q, int64_t lambda) { return (lambda * q.scale) >> 8; }

// ---- samples a word at a time ----------------------------------------------------

// On the device most of the time of a kernel goes to its loads from and
// stores to global memory, so runs of samples travel as 64-bit words. The
// device reads the aligned words that hold a run: a buffer of samples starts
// on a multiple of 8 bytes and its size is one, so that no such word lies
// partly outside it.

// Loops marked IK_UNROLL have a fixed count and index small arrays; unrolled,
// those stay in registers.
#ifdef __CUDA_ARCH__
#define IK_UNROLL _Pragma("unroll")
#else
#define IK_UNROLL
#endif

// Sixteen consecutive samples, sample q in byte q.
struct IkRun {
  uint64_t lo, hi;
};

// The first n (1 to 16) samples at p; the other bytes are undefined.
AV1C_HD IkRun ik_run(const uint8_t* p, int n) {
  IkRun r;
#ifdef __CUDA_ARCH__
  const int a = (int)((size_t)p & 7) * 8;
  const uint64_t* w = (const uint64_t*)(p - (a >> 3));
  const int words = (a + n * 8 + 63) >> 6;
  const uint64_t w0 = w[0], w1 = words > 1 ? w[1] : 0, w2 = words > 2 ? w[2] : 0;
  r.lo = a ? (w0 >> a) | (w1 << (64 - a)) : w0;
  r.hi = a ? (w1 >> a) | (w2 << (64 - a)) : w1;
#else
  r.lo = r.hi = 0;
  memcpy(&r.lo, p, n < 8 ? n : 8);
  if (n > 8) memcpy(&r.hi, p + 8, n - 8);
#endif
  return r;
}

AV1C_HD int ik_at(const IkRun& r, int q) {
  return (int)(((q < 8 ? r.lo : r.hi) >> ((q & 7) * 8)) & 255);
}

// Writes the first n (4 or 8) bytes of v at p, which on the device is a
// multiple of n.
AV1C_HD void ik_put(uint8_t* p, uint64_t v, int n) {
#ifdef __CUDA_ARCH__
  if (n == 8)
    *(uint64_t*)p = v;
  else
    *(uint32_t*)p = (uint32_t)v;
#else
  memcpy(p, &v, n);
#endif
}

// Sum of the absolute differences of the eight bytes of a and b. Works on
// the even and the odd bytes in turn, each in a 16-bit lane: 256 + x - y
// has bit 8 set when x >= y and then x - y in its low byte, else 256 - (y - x).
AV1C_HD uint32_t ik_sad8(uint64_t a, uint64_t b) {
  const uint64_t m = 0x00FF00FF00FF00FFull, one = 0x0001000100010001ull;
  uint32_t s = 0;
  for (int h = 0; h < 2; h++) {
    const uint64_t x = (a >> (8 * h)) & m, y = (b >> (8 * h)) & m;
    const uint64_t d = (x | (one << 8)) - y;
    const uint64_t lt = ((d >> 8) & one) ^ one;  // 1 where x < y
    const uint64_t ad = ((d & m) ^ (lt * 0xFF)) + lt;
    s += (uint32_t)((ad * one) >> 48);
  }
  return s;
}

// ---- pyramid and whole-sample search -----------------------------------------

AV1C_HD int ik_px(const uint8_t* p, int stride, int w, int h, int x, int y) {
  return p[(size_t)av1c_clamp(y, 0, h - 1) * stride + av1c_clamp(x, 0, w - 1)];
}

// Level k of the pyramid as the search into reference r sees it.
AV1C_HD IkLevel ik_lv(const InterCtx& c, int k, int r) {
  IkLevel L = c.lv[k];
  if (r) {
    L.ref = c.lv2ref[k];
    L.mv = c.lv2mv[k];
  }
  return L;
}

// Sample (x, y) of level k >= 1 of a pyramid plane: the mean of 2x2 samples
// of level k - 1.
AV1C_HD uint8_t ik_downsample(const uint8_t* p, int stride, int w, int h, int x, int y) {
  return (uint8_t)((ik_px(p, stride, w, h, 2 * x, 2 * y) + ik_px(p, stride, w, h, 2 * x + 1, 2 * y) +
                    ik_px(p, stride, w, h, 2 * x, 2 * y + 1) +
                    ik_px(p, stride, w, h, 2 * x + 1, 2 * y + 1) + 2) >> 2);
}

// The 8x8 block of cur at (x, y), a word per row; false, and nothing, when
// the block is not wholly inside the plane.
AV1C_HD bool ik_cur8(const IkLevel& L, int x, int y, uint64_t rows[8]) {
  if (x < 0 || y < 0 || x + 8 > L.w || y + 8 > L.h) return false;
  for (int i = 0; i < 8; i++) rows[i] = ik_run(L.cur + (size_t)(y + i) * L.stride + x, 8).lo;
  return true;
}

// SAD between the 8x8 block of cur at (x, y) and the block of ref displaced
// by (mvx, mvy) whole samples. rows is what ik_cur8 gave for the block and
// have what it returned.
AV1C_HD uint32_t ik_sad(const IkLevel& L, const uint64_t* rows, bool have, int x, int y, int mvx,
                        int mvy) {
  uint32_t s = 0;
  if (have && x + mvx >= 0 && y + mvy >= 0 && x + mvx + 8 <= L.w && y + mvy + 8 <= L.h) {
    for (int i = 0; i < 8; i++)
      s += ik_sad8(rows[i], ik_run(L.ref + (size_t)(y + i + mvy) * L.stride + x + mvx, 8).lo);
    return s;
  }
  for (int i = 0; i < 8; i++)
    for (int j = 0; j < 8; j++)
      s += (uint32_t)av1c_abs(ik_px(L.cur, L.stride, L.w, L.h, x + j, y + i) -
                              ik_px(L.ref, L.stride, L.w, L.h, x + j + mvx, y + i + mvy));
  return s;
}

AV1C_HD uint32_t ik_sad(const IkLevel& L, int x, int y, int mvx, int mvy) {
  uint64_t rows[8];
  const bool have = ik_cur8(L, x, y, rows);
  return ik_sad(L, rows, have, x, y, mvx, mvy);
}

// As ik_sad, but may stop early with a partial sum once that reaches bound.
AV1C_HD uint32_t ik_sad_below(const IkLevel& L, const uint64_t* rows, bool have, int x, int y,
                              int mvx, int mvy, uint32_t bound) {
  if (!have || x + mvx < 0 || y + mvy < 0 || x + mvx + 8 > L.w || y + mvy + 8 > L.h)
    return ik_sad(L, rows, have, x, y, mvx, mvy);
  const uint8_t* p = L.ref + (size_t)(y + mvy) * L.stride + x + mvx;
  uint32_t s = 0;
  for (int i = 0; i < 8 && s < bound; i += 2)
    s += ik_sad8(rows[i], ik_run(p + (size_t)i * L.stride, 8).lo) +
         ik_sad8(rows[i + 1], ik_run(p + (size_t)(i + 1) * L.stride, 8).lo);
  return s;
}
// The top pyramid level searches every vector within top_range of zero. This
// is the cost of one vector for one 8x8 block: element (ex, ey) is vector
// (ex % W - top_range, ey % W - top_range) of block (ex / W, ey / W), with
// W = 2 * top_range + 1.
AV1C_HD void ik_search_top_cand(const InterCtx& c, int r, int ex, int ey) {
  const IkLevel L = ik_lv(c, c.nlev - 1, r);
  const int W = 2 * c.top_range + 1;
  const int bx = ex / W, by = ey / W, ix = ex - bx * W, iy = ey - by * W;
  const int mx = ix - c.top_range, my = iy - c.top_range;
  c.topcost[((size_t)by * L.nbx + bx) * W * W + iy * W + ix] =
      (int32_t)(ik_sad(L, bx * 8, by * 8, mx, my) << 4) +
      c.lambda_q4 * (ik_mv_bits(mx) + ik_mv_bits(my));
}

// Picks the cheapest vector of top level block (bx, by).
AV1C_HD void ik_search_top_pick(const InterCtx& c, int r, int bx, int by) {
  const IkLevel L = ik_lv(c, c.nlev - 1, r);
  const int W = 2 * c.top_range + 1;
  const int32_t* cost = c.topcost + ((size_t)by * L.nbx + bx) * W * W;
  int best = 0;
  for (int i = 1; i < W * W; i++)
    if (cost[i] < cost[best]) best = i;
  L.mv[((size_t)by * L.nbx + bx) * 2] = (int16_t)(best % W - c.top_range);
  L.mv[((size_t)by * L.nbx + bx) * 2 + 1] = (int16_t)(best / W - c.top_range);
}

// ---- wide search ---------------------------------------------------------------

// The search of the levels below follows the blocks above, so something
// small that moves unlike its surroundings would never be found. The level
// below the top therefore tries every vector within wide_range of that of
// the block above, and keeps the best one for the 8x8 block and for each of
// its 4x4 quarters. A quarter is an 8x8 block of the next level, which gets
// that vector as one more candidate.

// SADs of the four 4x4 quarters of the 8x8 block of cur at (x, y), in raster
// order; otherwise as ik_sad.
AV1C_HD void ik_sad_quarters(const IkLevel& L, const uint64_t* rows, bool have, int x, int y,
                             int mvx, int mvy, uint32_t q[4]) {
  q[0] = q[1] = q[2] = q[3] = 0;
  if (have && x + mvx >= 0 && y + mvy >= 0 && x + mvx + 8 <= L.w && y + mvy + 8 <= L.h) {
    const uint64_t m = 0x00FF00FF00FF00FFull, one = 0x0001000100010001ull;
    for (int i = 0; i < 8; i++) {
      const uint64_t a = rows[i];
      const uint64_t b = ik_run(L.ref + (size_t)(y + i + mvy) * L.stride + x + mvx, 8).lo;
      uint64_t sum = 0;  // per 16-bit lane: the differences of two neighbouring samples
      for (int h = 0; h < 2; h++) {
        const uint64_t xs = (a >> (8 * h)) & m, ys = (b >> (8 * h)) & m;
        const uint64_t d = (xs | (one << 8)) - ys;
        const uint64_t lt = ((d >> 8) & one) ^ one;
        sum += ((d & m) ^ (lt * 0xFF)) + lt;
      }
      q[(i >> 2) * 2] += (uint32_t)((sum & 0xFFFF) + ((sum >> 16) & 0xFFFF));
      q[(i >> 2) * 2 + 1] += (uint32_t)(((sum >> 32) & 0xFFFF) + (sum >> 48));
    }
    return;
  }
  for (int i = 0; i < 8; i++)
    for (int j = 0; j < 8; j++)
      q[(i >> 2) * 2 + (j >> 2)] +=
          (uint32_t)av1c_abs(ik_px(L.cur, L.stride, L.w, L.h, x + j, y + i) -
                             ik_px(L.ref, L.stride, L.w, L.h, x + j + mvx, y + i + mvy));
}

// Centre of the window of block (bx, by) of the wide search: the vector of
// the block above.
AV1C_HD void ik_wide_centre(const InterCtx& c, int r, int bx, int by, int* cx, int* cy) {
  const IkLevel P = ik_lv(c, c.nlev - 1, r);
  const size_t p = (size_t)av1c_min(by >> 1, P.nby - 1) * P.nbx + av1c_min(bx >> 1, P.nbx - 1);
  *cx = P.mv[p * 2] * 2;
  *cy = P.mv[p * 2 + 1] * 2;
}

// One row of the window of one block: element (ex, by) is row ex % W of block
// (ex / W, by), with W = 2 * wide_range + 1. Keeps the cheapest vector of the
// row for the block and for each quarter, as cost * 256 + column.
AV1C_HD void ik_wide_cand(const InterCtx& c, int r, int ex, int by) {
  const IkLevel L = ik_lv(c, c.nlev - 2, r);
  const int W = 2 * c.wide_range + 1;
  const int bx = ex / W, iy = ex - bx * W;
  int cx, cy;
  ik_wide_centre(c, r, bx, by, &cx, &cy);
  const int x = bx * 8, y = by * 8, my = cy + iy - c.wide_range;
  uint64_t cur[8];
  const bool have = ik_cur8(L, x, y, cur);
  uint32_t best[5] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
  for (int ix = 0; ix < W; ix++) {
    const int mx = cx + ix - c.wide_range;
    uint32_t q[4];
    ik_sad_quarters(L, cur, have, x, y, mx, my, q);
    const uint32_t rate =
        (uint32_t)(c.lambda_q4 * (ik_mv_bits(mx - cx) + ik_mv_bits(my - cy)));
    const uint32_t whole = ((((q[0] + q[1] + q[2] + q[3]) << 4) + rate) << 8) | (uint32_t)ix;
    if (whole < best[0]) best[0] = whole;
    for (int j = 0; j < 4; j++) {
      const uint32_t v = (((q[j] << 6) + rate) << 8) | (uint32_t)ix;
      if (v < best[1 + j]) best[1 + j] = v;
    }
  }
  uint32_t* out = c.widecost + (((size_t)by * L.nbx + bx) * W + iy) * 5;
  for (int j = 0; j < 5; j++) out[j] = best[j];
}

// Picks the vector of block (bx, by) of the wide search and those of its quarters.
AV1C_HD void ik_wide_pick(const InterCtx& c, int r, int bx, int by) {
  const IkLevel L = ik_lv(c, c.nlev - 2, r);
  const IkLevel& Q = c.lv[c.nlev - 3];
  const int W = 2 * c.wide_range + 1;
  int cx, cy;
  ik_wide_centre(c, r, bx, by, &cx, &cy);
  const uint32_t* cost = c.widecost + ((size_t)by * L.nbx + bx) * W * 5;
  for (int j = 0; j < 5; j++) {
    uint32_t best = 0xFFFFFFFFu;
    int biy = 0;
    for (int iy = 0; iy < W; iy++)
      if (cost[iy * 5 + j] < best) {
        best = cost[iy * 5 + j];
        biy = iy;
      }
    const int mx = cx + (int)(best & 255) - c.wide_range, my = cy + biy - c.wide_range;
    if (j == 0) {
      L.mv[((size_t)by * L.nbx + bx) * 2] = (int16_t)mx;
      L.mv[((size_t)by * L.nbx + bx) * 2 + 1] = (int16_t)my;
      continue;
    }
    const int qx = bx * 2 + ((j - 1) & 1), qy = by * 2 + ((j - 1) >> 1);
    if (qx >= Q.nbx || qy >= Q.nby) continue;
    c.qmv[((size_t)qy * Q.nbx + qx) * 2] = (int16_t)(mx * 2);
    c.qmv[((size_t)qy * Q.nbx + qx) * 2 + 1] = (int16_t)(my * 2);
  }
}

// Whole-sample search of 8x8 block (bx, by) of a level below the top: the
// best of the vector of the block above, those of its four neighbours, zero
// and what the wide search found for the block, then every vector within 2
// samples of it.
AV1C_HD void ik_search(const InterCtx& c, int r, int k, int bx, int by, int16_t* out) {
  const IkLevel L = ik_lv(c, k, r);
  const IkLevel P = ik_lv(c, k + 1, r);
  const int x = bx * 8, y = by * 8;
  const int px = av1c_min(bx >> 1, P.nbx - 1), py = av1c_min(by >> 1, P.nby - 1);
  int pmx = 0, pmy = 0, cx = 0, cy = 0;
  int32_t best = 0x7FFFFFFF;
  uint64_t cur[8];
  const bool have = ik_cur8(L, x, y, cur);
  const bool quarter =
      c.wide_range && k == c.nlev - 3 && (bx >> 1) < P.nbx && (by >> 1) < P.nby;
  for (int i = 0; i < (quarter ? 7 : 6); i++) {
    int mx = 0, my = 0;
    if (i < 5) {
      const int qx = av1c_clamp(px + (i == 1 ? -1 : (i == 2 ? 1 : 0)), 0, P.nbx - 1);
      const int qy = av1c_clamp(py + (i == 3 ? -1 : (i == 4 ? 1 : 0)), 0, P.nby - 1);
      mx = P.mv[((size_t)qy * P.nbx + qx) * 2] * 2;
      my = P.mv[((size_t)qy * P.nbx + qx) * 2 + 1] * 2;
    } else if (i == 6) {
      mx = c.qmv[((size_t)by * L.nbx + bx) * 2];
      my = c.qmv[((size_t)by * L.nbx + bx) * 2 + 1];
    }
    if (i == 0) {
      pmx = mx;
      pmy = my;
    }
    const int32_t cost = (int32_t)(ik_sad(L, cur, have, x, y, mx, my) << 4) +
                         c.lambda_q4 * (ik_mv_bits(mx - pmx) + ik_mv_bits(my - pmy));
    if (cost < best) {
      best = cost;
      cx = mx;
      cy = my;
    }
  }
  best = 0x7FFFFFFF;
  int bmx = cx, bmy = cy;
  for (int dy = -2; dy <= 2; dy++)
    for (int dx = -2; dx <= 2; dx++) {
      const int mx = cx + dx, my = cy + dy;
      const int32_t rate = c.lambda_q4 * (ik_mv_bits(mx - pmx) + ik_mv_bits(my - pmy));
      if (rate >= best) continue;
      const uint32_t bound = (uint32_t)((best - rate + 15) >> 4);  // a SAD from here on cannot win
      const int32_t cost = (int32_t)(ik_sad_below(L, cur, have, x, y, mx, my, bound) << 4) + rate;
      if (cost < best) {
        best = cost;
        bmx = mx;
        bmy = my;
      }
    }
  out[((size_t)by * L.nbx + bx) * 2] = (int16_t)bmx;
  out[((size_t)by * L.nbx + bx) * 2 + 1] = (int16_t)bmy;
}
// The pyramid search loses the motion of what is small against the blocks of
// the levels above, and near the outline of a moving object it tends to keep
// the vector of the other side. So the vectors found for the 8x8 blocks of
// the frame then spread: block (bx, by) takes the vector of a block nearby,
// or one a sample away from it, when that is cheaper. f holds the vectors
// before the pass and out receives those after it. A vector costs its SAD
// and the bits of its difference from the nearest vector of the four blocks
// next to this one.
AV1C_HD void ik_spread_search(const InterCtx& c, int r, int bx, int by, const int16_t* f,
                              int16_t* out) {
  const IkLevel L = ik_lv(c, 0, r);
  const int x = bx * 8, y = by * 8;
  uint64_t cur[8];
  const bool have = ik_cur8(L, x, y, cur);
  int nx[4], ny[4];
  for (int i = 0; i < 4; i++) {
    const int qx = av1c_clamp(bx + (i == 0 ? -1 : (i == 1 ? 1 : 0)), 0, L.nbx - 1);
    const int qy = av1c_clamp(by + (i == 2 ? -1 : (i == 3 ? 1 : 0)), 0, L.nby - 1);
    nx[i] = f[((size_t)qy * L.nbx + qx) * 2];
    ny[i] = f[((size_t)qy * L.nbx + qx) * 2 + 1];
  }
  int seen_x[21], seen_y[21], seen = 0;
  int bmx = 0, bmy = 0;
  int32_t best = 0x7FFFFFFF;
  // Tries a vector unless it was tried before.
  auto consider = [&](int mx, int my, bool remember) {
    for (int i = 0; i < seen; i++)
      if (seen_x[i] == mx && seen_y[i] == my) return;
    if (remember) {
      seen_x[seen] = mx;
      seen_y[seen] = my;
      seen++;
    }
    int bits = 0x7FFFFFFF;
    for (int i = 0; i < 4; i++)
      bits = av1c_min(bits, ik_mv_bits(mx - nx[i]) + ik_mv_bits(my - ny[i]));
    const int32_t rate = c.lambda_q4 * bits;
    if (rate >= best) return;
    const uint32_t bound = (uint32_t)((best - rate + 15) >> 4);  // a SAD from here on cannot win
    const int32_t cost = (int32_t)(ik_sad_below(L, cur, have, x, y, mx, my, bound) << 4) + rate;
    if (cost < best) {
      best = cost;
      bmx = mx;
      bmy = my;
    }
  };
  // This block, the eight around it, and those 2, 4 and 8 blocks away in the
  // four directions.
  static const int8_t off[21][2] = {{0, 0},  {-1, 0}, {1, 0},  {0, -1}, {0, 1},  {-1, -1}, {1, -1},
                                    {-1, 1}, {1, 1},  {-2, 0}, {2, 0},  {0, -2}, {0, 2},   {-4, 0},
                                    {4, 0},  {0, -4}, {0, 4},  {-8, 0}, {8, 0},  {0, -8},  {0, 8}};
  for (int i = 0; i < 21; i++) {
    const int qx = bx + off[i][0], qy = by + off[i][1];
    if (qx < 0 || qy < 0 || qx >= L.nbx || qy >= L.nby) continue;
    consider(f[((size_t)qy * L.nbx + qx) * 2], f[((size_t)qy * L.nbx + qx) * 2 + 1], true);
  }
  const int cx = bmx, cy = bmy;
  for (int i = 0; i < 9; i++)
    if (i != 4) consider(cx + i % 3 - 1, cy + i / 3 - 1, false);
  out[((size_t)by * L.nbx + bx) * 2] = (int16_t)bmx;
  out[((size_t)by * L.nbx + bx) * 2 + 1] = (int16_t)bmy;
}

// Cost (ik_unit_cost) of the luma of unit (ux, uy) predicted from reference ri
// with a whole-sample vector; defined with the prediction.
AV1C_HD uint32_t ik_whole_cost(const InterCtx& c, int ri, int ux, int uy, int mx, int my);
AV1C_HD int ik_level(const InterCtx& c, const IkQ& q, int32_t coef, int k, int shift);

// ---- block size decision -------------------------------------------------------

// The block size decision works bottom up with whole-sample vectors: the
// (8 << k)-sample square (bx, by) becomes one block when that costs no more
// than its quarters coded separately. The single block tries the vectors of
// the quarters and of the pyramid level whose blocks have this size, then the
// eight vectors around the best of them. SADs are computed per 8x8 unit of
// the frame and summed per square.

// Level 0 of the pyramid with reference ri in the place of its reference.
AV1C_HD IkLevel ik_level0(const InterCtx& c, int ri) {
  IkLevel L = c.lv[0];
  if (ri) L.ref = c.ref2[0];
  return L;
}

enum { IK_REF2_RANGE = 1000 };  // longest vector into reference 1, in samples

// v * num / den, rounded to the nearest whole number.
AV1C_HD int ik_scale(int v, int num, int den) {
  const int p = v * num, a = (av1c_abs(p) + (den >> 1)) / den;
  return p < 0 ? -a : a;
}

// Lets a unit predict from reference 1 where that is cheaper by more than
// the bias. Reference 1 has no search of its own: the unit tries the zero
// vector (what stands still) and the vector the search found in reference 0
// stretched to the distance of reference 1 (what moves steadily); that
// distance is negative when reference 1 is a later frame.
AV1C_HD void ik_merge0_ref2(const InterCtx& c, int bx, int by, IkNode& n) {
  const IkLevel L = ik_level0(c, 1);
  uint64_t cur[8];
  const bool have = ik_cur8(L, bx * 8, by * 8, cur);
  int gx = 0, gy = 0;
  uint32_t best = ik_sad(L, cur, have, bx * 8, by * 8, 0, 0);
  if (c.ref2_scale != 0 && c.ref2_scale != c.ref2_den && (n.mx | n.my)) {
    const int sx = av1c_clamp(ik_scale(n.mx, c.ref2_scale, c.ref2_den), -IK_REF2_RANGE, IK_REF2_RANGE);
    const int sy = av1c_clamp(ik_scale(n.my, c.ref2_scale, c.ref2_den), -IK_REF2_RANGE, IK_REF2_RANGE);
    const uint32_t s = ik_sad(L, cur, have, bx * 8, by * 8, sx, sy);
    if (s < best) {
      best = s;
      gx = sx;
      gy = sy;
    }
  }
  if (c.search2) {  // what its own search found
    const int16_t* v = c.lv2mv[0] + ((size_t)by * L.nbx + bx) * 2;
    const uint32_t s = ik_sad(L, cur, have, bx * 8, by * 8, v[0], v[1]);
    if (s < best) {
      best = s;
      gx = v[0];
      gy = v[1];
    }
  }
  if ((int32_t)(best << 4) + c.ref2_bias_q4 < (n.cost << 4)) {
    n.mx = (int16_t)gx;
    n.my = (int16_t)gy;
    n.cost = (int32_t)best;
    n.ref = 1;
  }
}

// Level 0: every unit is a block with the vector of the search.
AV1C_HD void ik_merge0(const InterCtx& c, int bx, int by) {
  const IkLevel& L0 = c.lv[0];
  IkNode& n = c.nodes[0][(size_t)by * c.nbx[0] + bx];
  n.mx = L0.mv[((size_t)by * L0.nbx + bx) * 2];
  n.my = L0.mv[((size_t)by * L0.nbx + bx) * 2 + 1];
  n.cost = (int32_t)ik_sad(L0, bx * 8, by * 8, n.mx, n.my);
  n.merged = 1;
  n.ref = 0;
  if (c.refs > 1) ik_merge0_ref2(c, bx, by, n);
  if (c.rd_decide & IK_RD_MERGE)
    n.cost = (int32_t)(ik_whole_cost(c, n.ref, bx, by, n.mx, n.my) +
                       ik_lam(ik_q(c, bx, by), c.mode_bit) * c.mode_block_bits);
}

// Samples of square (bx, by) of level k that are in units of the frame.
AV1C_HD int ik_node_samples(const InterCtx& c, int k, int bx, int by) {
  return (av1c_min((bx + 1) << k, c.w8) - (bx << k)) * (av1c_min((by + 1) << k, c.h8) - (by << k)) * 64;
}


// A square may only be one block if its centre is inside the frame.
AV1C_HD bool ik_merge_allowed(const InterCtx& c, int k, int bx, int by) {
  const int half = 1 << k;  // in MI units
  return (by << (k + 1)) + half < c.mi_rows && (bx << (k + 1)) + half < c.mi_cols &&
         3 + k <= c.max_block_log2;
}

enum { IK_MCANDS = 6 };  // most candidates of a square

// Candidate vectors of square (bx, by) of level k >= 1, each with the
// reference it points into (cref); the first is that of its first quarter.
// Also returns the cost of the quarters.
AV1C_HD int ik_merge_cands(const InterCtx& c, int k, int bx, int by, int cmx[IK_MCANDS],
                           int cmy[IK_MCANDS], int cref[IK_MCANDS], int32_t* split_cost) {
  int ncand = 0;
  *split_cost = 0;
  for (int i = 0; i < 4; i++) {
    const int qx = bx * 2 + (i & 1), qy = by * 2 + (i >> 1);
    if (qx >= c.nbx[k - 1] || qy >= c.nby[k - 1]) continue;
    const IkNode& q = c.nodes[k - 1][(size_t)qy * c.nbx[k - 1] + qx];
    *split_cost += q.cost;
    cmx[ncand] = q.mx;
    cmy[ncand] = q.my;
    cref[ncand] = q.ref;
    ncand++;
  }
  if (k < c.nlev && bx < c.lv[k].nbx && by < c.lv[k].nby) {
    cmx[ncand] = c.lv[k].mv[((size_t)by * c.lv[k].nbx + bx) * 2] << k;
    cmy[ncand] = c.lv[k].mv[((size_t)by * c.lv[k].nbx + bx) * 2 + 1] << k;
    cref[ncand] = 0;
    ncand++;
    if (c.search2) {
      cmx[ncand] = c.lv2mv[k][((size_t)by * c.lv[k].nbx + bx) * 2] << k;
      cmy[ncand] = c.lv2mv[k][((size_t)by * c.lv[k].nbx + bx) * 2 + 1] << k;
      cref[ncand] = 1;
      ncand++;
    }
  }
  return ncand;
}

AV1C_HD bool ik_merge_dup(const int cmx[IK_MCANDS], const int cmy[IK_MCANDS],
                          const int cref[IK_MCANDS], int i) {
  for (int j = 0; j < i; j++)
    if (cmx[j] == cmx[i] && cmy[j] == cmy[i] && cref[j] == cref[i]) return true;
  return false;
}

// Sum of candidate i over the units of square (bx, by) of level k.
AV1C_HD uint32_t ik_node_psad(const InterCtx& c, int k, int bx, int by, int i) {
  uint32_t s = 0;
  for (int v = by << k; v < av1c_min((by + 1) << k, c.h8); v++)
    for (int u = bx << k; u < av1c_min((bx + 1) << k, c.w8); u++)
      s += c.psad[((size_t)v * c.w8 + u) * IK_CANDS + i];
  return s;
}

// Starts square (bx, by) of level k >= 1 as not merged.
AV1C_HD void ik_merge_begin(const InterCtx& c, int k, int bx, int by) {
  int cmx[IK_MCANDS], cmy[IK_MCANDS], cref[IK_MCANDS];
  int32_t split_cost;
  ik_merge_cands(c, k, bx, by, cmx, cmy, cref, &split_cost);
  IkNode& n = c.nodes[k][(size_t)by * c.nbx[k] + bx];
  n.mx = (int16_t)cmx[0];
  n.my = (int16_t)cmy[0];
  n.cost = split_cost;
  n.merged = 0;
  n.ref = cref[0];
}

// SADs of unit (ux, uy) for the candidates of its square of level k.
AV1C_HD void ik_merge_piece1(const InterCtx& c, int k, int ux, int uy) {
  const int bx = ux >> k, by = uy >> k;
  if (!ik_merge_allowed(c, k, bx, by)) return;
  int cmx[IK_MCANDS], cmy[IK_MCANDS], cref[IK_MCANDS];
  int32_t split_cost;
  const int ncand = ik_merge_cands(c, k, bx, by, cmx, cmy, cref, &split_cost);
  uint64_t cur[8];
  const bool have = ik_cur8(c.lv[0], ux * 8, uy * 8, cur);
  const IkLevel L1 = ik_level0(c, c.refs > 1);
  for (int i = 0; i < ncand; i++)
    if (!ik_merge_dup(cmx, cmy, cref, i))
      c.psad[((size_t)uy * c.w8 + ux) * IK_CANDS + i] =
          ik_sad(cref[i] ? L1 : c.lv[0], cur, have, ux * 8, uy * 8, cmx[i], cmy[i]);
}

// Keeps the best candidate of square (bx, by) in its node, with its SAD.
AV1C_HD void ik_merge_pick(const InterCtx& c, int k, int bx, int by) {
  if (!ik_merge_allowed(c, k, bx, by)) return;
  int cmx[IK_MCANDS], cmy[IK_MCANDS], cref[IK_MCANDS];
  int32_t split_cost;
  const int ncand = ik_merge_cands(c, k, bx, by, cmx, cmy, cref, &split_cost);
  uint32_t best = 0xFFFFFFFFu;
  int bi = 0;
  for (int i = 0; i < ncand; i++) {
    if (ik_merge_dup(cmx, cmy, cref, i)) continue;
    const uint32_t s = ik_node_psad(c, k, bx, by, i);
    if (c.refs > 1) {  // reference 1 has to gain the bias
      const int64_t a = ((int64_t)s << 4) + (cref[i] ? c.ref2_bias_q4 : 0);
      const int64_t b = ((int64_t)best << 4) + (cref[bi] ? c.ref2_bias_q4 : 0);
      if (a < b) {
        best = s;
        bi = i;
      }
      continue;
    }
    if (s < best) {
      best = s;
      bi = i;
    }
  }
  IkNode& n = c.nodes[k][(size_t)by * c.nbx[k] + bx];
  n.mx = (int16_t)cmx[bi];
  n.my = (int16_t)cmy[bi];
  n.cost = (int32_t)best;
  n.ref = cref[bi];
}

// SADs of unit (ux, uy) for the eight vectors around the one ik_merge_pick
// kept; candidate i is at row i / 3 - 1, column i % 3 - 1.
AV1C_HD void ik_merge_piece2(const InterCtx& c, int k, int ux, int uy) {
  const int bx = ux >> k, by = uy >> k;
  if (!ik_merge_allowed(c, k, bx, by)) return;
  const IkNode& n = c.nodes[k][(size_t)by * c.nbx[k] + bx];
  uint64_t cur[8];
  const bool have = ik_cur8(c.lv[0], ux * 8, uy * 8, cur);
  const IkLevel L1 = ik_level0(c, n.ref);
  const IkLevel& L = n.ref ? L1 : c.lv[0];
  for (int i = 0; i < 9; i++)
    if (i != 4)
      c.psad[((size_t)uy * c.w8 + ux) * IK_CANDS + i] =
          ik_sad(L, cur, have, ux * 8, uy * 8, n.mx + i % 3 - 1, n.my + i / 3 - 1);
}

// Decides square (bx, by) of level k >= 1.
AV1C_HD void ik_merge_reduce(const InterCtx& c, int k, int bx, int by) {
  if (!ik_merge_allowed(c, k, bx, by)) return;
  IkNode& n = c.nodes[k][(size_t)by * c.nbx[k] + bx];
  uint32_t best = (uint32_t)n.cost;
  int bmx = n.mx, bmy = n.my;
  for (int i = 0; i < 9; i++) {
    if (i == 4) continue;
    const uint32_t s = ik_node_psad(c, k, bx, by, i);
    if (s < best) {
      best = s;
      bmx = n.mx + i % 3 - 1;
      bmy = n.my + i / 3 - 1;
    }
  }
  int cmx[IK_MCANDS], cmy[IK_MCANDS], cref[IK_MCANDS];
  int32_t split;
  ik_merge_cands(c, k, bx, by, cmx, cmy, cref, &split);
  n.mx = (int16_t)bmx;
  n.my = (int16_t)bmy;
  if (c.rd_decide & IK_RD_MERGE) return;  // ik_merge_decide decides
  if (3 + k <= c.min_block_log2 ||
      ik_one_block_is_better(k, best, (uint32_t)split, ik_node_samples(c, k, bx, by),
                             ik_q(c, bx << k, by << k).ac)) {
    n.cost = (int32_t)best;
    n.merged = 1;
  } else {
    n.cost = split;
  }
}

// With rd_decide the square is decided by cost: the nodes hold costs, not
// SADs. This is the cost of unit (ux, uy) for the vector ik_merge_reduce kept
// for its square of level k.
AV1C_HD void ik_merge_piece3(const InterCtx& c, int k, int ux, int uy) {
  const int bx = ux >> k, by = uy >> k;
  if (!ik_merge_allowed(c, k, bx, by)) return;
  const IkNode& n = c.nodes[k][(size_t)by * c.nbx[k] + bx];
  c.psad[((size_t)uy * c.w8 + ux) * IK_CANDS + 4] = ik_whole_cost(c, n.ref, ux, uy, n.mx, n.my);
}

// Decides square (bx, by) of level k >= 1 from those costs. A quarter pays
// for a vector of its own by how far it is from that of the single block:
// quarters that move together are cheap to code, quarters that each follow
// their own noise are not.
AV1C_HD void ik_merge_decide(const InterCtx& c, int k, int bx, int by) {
  if (!ik_merge_allowed(c, k, bx, by)) return;
  IkNode& n = c.nodes[k][(size_t)by * c.nbx[k] + bx];
  const int64_t bit = ik_lam(ik_q(c, bx << k, by << k), c.mode_bit);
  int64_t split = 0;
  for (int i = 0; i < 4; i++) {
    const int qx = bx * 2 + (i & 1), qy = by * 2 + (i >> 1);
    if (qx >= c.nbx[k - 1] || qy >= c.nby[k - 1]) continue;
    const IkNode& q = c.nodes[k - 1][(size_t)qy * c.nbx[k - 1] + qx];
    split += q.cost + bit * (ik_mv_bits(q.mx - n.mx) + ik_mv_bits(q.my - n.my) + (q.ref != n.ref ? 2 : 0));
  }
  const int64_t whole = (int64_t)ik_node_psad(c, k, bx, by, 4) + bit * c.mode_block_bits;
  if (3 + k <= c.min_block_log2 || whole <= split) {
    n.cost = (int32_t)av1c_min(whole, (int64_t)0x7FFFFFFF);
    n.merged = 1;
  } else {
    n.cost = (int32_t)av1c_min(split, (int64_t)0x7FFFFFFF);
  }
}

// Writes the block size and whole-sample vector of unit (ux, uy): those of
// the largest merged square that contains it.
AV1C_HD void ik_resolve(const InterCtx& c, int ux, int uy) {
  const size_t u = (size_t)uy * c.w8 + ux;
  for (int k = 3; k >= 0; k--) {
    const IkNode& n = c.nodes[k][(size_t)(uy >> k) * c.nbx[k] + (ux >> k)];
    if (!n.merged) continue;
    c.blk[u] = (uint8_t)(3 + k);
    c.mv[u * 2] = (int16_t)(n.my * 8);
    c.mv[u * 2 + 1] = (int16_t)(n.mx * 8);
    if (c.refs > 1) c.refi[u] = (uint8_t)n.ref;
    return;
  }
}

// Index of the first unit of the block that covers unit (ux, uy).
AV1C_HD size_t ik_origin(const InterCtx& c, int ux, int uy) {
  const int mask = (1 << (c.blk[(size_t)uy * c.w8 + ux] - 3)) - 1;
  return (size_t)(uy & ~mask) * c.w8 + (ux & ~mask);
}

AV1C_HD bool ik_is_origin(const InterCtx& c, int ux, int uy) {
  return ik_origin(c, ux, uy) == (size_t)uy * c.w8 + ux;
}

// Copies the vector of the block's first unit to unit (ux, uy).
AV1C_HD void ik_spread(const InterCtx& c, int ux, int uy) {
  const size_t u = (size_t)uy * c.w8 + ux, o = ik_origin(c, ux, uy);
  c.mv[u * 2] = c.mv[o * 2];
  c.mv[u * 2 + 1] = c.mv[o * 2 + 1];
  if (c.refs > 1) c.refi[u] = c.refi[o];
  if (c.comp) {
    c.mv2[u * 2] = c.mv2[o * 2];
    c.mv2[u * 2 + 1] = c.mv2[o * 2 + 1];
  }
}

// Plane pl of the reference of the block that covers unit u (of its vector
// mv: reference 0 for a compound block).
AV1C_HD const uint8_t* ik_ref_plane(const InterCtx& c, size_t u, int pl) {
  return c.refs > 1 && c.refi[u] == 1 ? c.ref2[pl] : c.ref[pl];
}

// Sum of candidate i over the units of the block that starts at (ux, uy).
AV1C_HD uint32_t ik_block_psad(const InterCtx& c, int ux, int uy, int i) {
  const int n = 1 << (c.blk[(size_t)uy * c.w8 + ux] - 3);
  uint32_t s = 0;
  for (int v = uy; v < av1c_min(uy + n, c.h8); v++)
    for (int u = ux; u < av1c_min(ux + n, c.w8); u++)
      s += c.psad[((size_t)v * c.w8 + u) * IK_CANDS + i];
  return s;
}

// ---- prediction ----------------------------------------------------------------

// The first and the last tap of the filters are zero for every phase, except
// those of EIGHTTAP_SHARP on blocks wider (higher) than 4 samples, so the
// filter passes below only use the six taps between them, and have a path
// of their own for that filter.

// The row of Subpel_Filters that interpolation filter filt uses in a
// direction in which the block is `small` (at most 4 samples).
AV1C_HD int ik_fidx(int filt, int small) {
  if (!small || filt == IK_BILINEAR) return filt;
  return filt == IK_EIGHTTAP_SMOOTH ? 5 : 4;
}
// The eight taps of row fidx of Subpel_Filters at phase frac.
AV1C_HD const int16_t* ik_subpel(int fidx, int frac) {
  return spec::hd::Subpel_Filters() + (fidx * 16 + frac) * 8;
}
// The filter a block that covers unit u predicts with.
AV1C_HD int ik_block_filt(const InterCtx& c, size_t u) { return c.ifilt ? c.ifilt[u] : c.filt; }

// One row of the horizontal filter pass of the inter prediction: w (at most
// 8) intermediate samples from the reference row `row`, starting at column
// ix. A zero phase needs no filter: round2(128 * p, 3) is 16 * p.
AV1C_HD void ik_filter_row(const uint8_t* row, int last_x, int ix, int w, int fx, const int16_t* fh,
                           int16_t* out) {
  if (fx == 0) {
    if (ix >= 0 && ix + w - 1 <= last_x) {
      const IkRun r = ik_run(row + ix, w);
      for (int c = 0; c < w; c++) out[c] = (int16_t)(ik_at(r, c) << 4);
    } else {
      for (int c = 0; c < w; c++) out[c] = (int16_t)(row[av1c_clamp(ix + c, 0, last_x)] << 4);
    }
    return;
  }
  if (fh[0] | fh[7]) {  // all eight taps
    int p8[15];
    if (ix - 3 >= 0 && ix + w + 3 <= last_x) {
      const IkRun r = ik_run(row + ix - 3, w + 7);
      for (int q = 0; q < w + 7; q++) p8[q] = ik_at(r, q);
    } else {
      for (int q = 0; q < w + 7; q++) p8[q] = row[av1c_clamp(ix + q - 3, 0, last_x)];
    }
    for (int c = 0; c < w; c++) {
      int s = 0;
      for (int t = 0; t < 8; t++) s += fh[t] * p8[c + t];
      out[c] = (int16_t)av1c_round2(s, 3);
    }
    return;
  }
  int px[15];
  if (ix - 2 >= 0 && ix + w + 2 <= last_x) {
    const IkRun r = ik_run(row + ix - 2, w + 5);
    for (int q = 1; q < w + 6; q++) px[q] = ik_at(r, q - 1);
  } else {
    for (int q = 1; q < w + 6; q++) px[q] = row[av1c_clamp(ix + q - 3, 0, last_x)];
  }
  for (int c = 0; c < w; c++) {
    int s = 0;
    for (int t = 1; t < 7; t++) s += fh[t] * px[c + t];
    out[c] = (int16_t)av1c_round2(s, 3);
  }
}

// One sample of the vertical pass from the rows of the intermediate (stride
// 8); mid is where the row of tap 0 would be. A zero phase needs no filter:
// round2(128 * m, 11) is (m + 8) >> 4.
AV1C_HD int ik_filter_col(const int16_t* mid, int fy, const int16_t* fv) {
  if (fy == 0) return av1c_clamp((mid[3 * 8] + 8) >> 4, 0, 255);
  int s = 0;
  if (fv[0] | fv[7]) {  // all eight taps
    for (int t = 0; t < 8; t++) s += fv[t] * mid[t * 8];
    return av1c_clamp(av1c_round2(s, 11), 0, 255);
  }
  for (int t = 1; t < 7; t++) s += fv[t] * mid[t * 8];
  return av1c_clamp(av1c_round2(s, 11), 0, 255);
}

// Predicts a w x h piece (both at most 8) whose top left sample is at (x, y)
// of the reference plane, exactly as the decoder does for the block the piece
// belongs to. fidx is the row of Subpel_Filters that block uses (ik_fidx).
// rows[r] receives row r, sample c in byte c; bytes from w on are undefined.
AV1C_HD void ik_predict_piece(const uint8_t* ref, int stride, int last_x, int last_y, int x, int y,
                              int w, int h, int dx16, int dy16, int fidx, uint64_t* rows) {
  const int fx = dx16 & 15, fy = dy16 & 15;
  const int ix = x + (dx16 >> 4), iy = y + (dy16 >> 4);
  if (fx == 0 && fy == 0) {
    for (int r = 0; r < h; r++) {
      const uint8_t* row = ref + (size_t)av1c_clamp(iy + r, 0, last_y) * stride;
      if (ix >= 0 && ix + w - 1 <= last_x) {
        rows[r] = ik_run(row + ix, w).lo;
      } else {
        uint64_t v = 0;
        for (int c = 0; c < w; c++) v |= (uint64_t)row[av1c_clamp(ix + c, 0, last_x)] << (8 * c);
        rows[r] = v;
      }
    }
    return;
  }
  const int16_t* fh = ik_subpel(fidx, fx);
  const int16_t* fv = ik_subpel(fidx, fy);
  const int lv = (fv[0] | fv[7]) != 0;  // the vertical pass uses all eight taps
  int16_t mid[15 * 8];  // rows 0 and h + 6 are those of the outer taps
  for (int r = 1 - lv; r < h + 6 + lv; r++)
    ik_filter_row(ref + (size_t)av1c_clamp(iy + r - 3, 0, last_y) * stride, last_x, ix, w, fx, fh,
                  mid + r * 8);
  for (int r = 0; r < h; r++) {
    uint64_t v = 0;
    for (int c = 0; c < w; c++) v |= (uint64_t)ik_filter_col(mid + r * 8 + c, fy, fv) << (8 * c);
    rows[r] = v;
  }
}

// The 8x8 luma source samples of unit (ux, uy), a word per row.
AV1C_HD void ik_src8(const InterCtx& c, int ux, int uy, uint64_t rows[8]) {
  const uint8_t* p = c.src[0] + (size_t)uy * 8 * c.stride[0] + ux * 8;
  for (int r = 0; r < 8; r++) rows[r] = ik_run(p + (size_t)r * c.stride[0], 8).lo;
}

// The SADs of candidate vectors are computed a column of the unit at a time,
// from the rows of the reference held as words: the horizontally filtered
// samples of the column, then its eight predicted samples. Nothing goes
// through an array in memory, which on the device costs as much as the
// loads of the samples. A zero phase needs no case of its own: its filter
// is a single tap of 128.
// The horizontal filter pass at samples q to q + 5 of a run, with the six
// middle taps of a filter.
AV1C_HD int ik_filter_run(const IkRun& r, int q, const int16_t* f) {
  int s = 0;
  IK_UNROLL
  for (int t = 0; t < 6; t++) s += f[t + 1] * ik_at(r, q + t);
  return av1c_round2(s, 3);
}

// Luma SAD of unit (ux, uy), whose source samples are srow, predicted from
// the luma plane ref0 of a reference with a vector in 1/8 sample.
AV1C_HD uint32_t ik_unit_sad(const InterCtx& c, const uint8_t* ref0, const uint64_t* srow, int ux,
                             int uy, int mvr, int mvc) {
  const int last_x = c.vis_w[0] - 1, last_y = c.vis_h[0] - 1, stride = c.stride[0];
  const int fx = (2 * mvc) & 15, fy = (2 * mvr) & 15;
  const int ix = ux * 8 + ((2 * mvc) >> 4), iy = uy * 8 + ((2 * mvr) >> 4);
  if (ix - 2 >= 0 && ix + 10 <= last_x && (c.filt != IK_EIGHTTAP_SHARP || (fx | fy) == 0)) {
    uint32_t sad = 0;
    if ((fx | fy) == 0) {
      IK_UNROLL
      for (int r = 0; r < 8; r++)
        sad += ik_sad8(srow[r],
                       ik_run(ref0 + (size_t)av1c_clamp(iy + r, 0, last_y) * stride + ix, 8).lo);
      return sad;
    }
    const int16_t* fh = ik_subpel(c.filt, fx);
    const int16_t* fv = ik_subpel(c.filt, fy);
    const int v1 = fv[1], v2 = fv[2], v3 = fv[3], v4 = fv[4], v5 = fv[5], v6 = fv[6];
    IkRun run[13];
    IK_UNROLL
    for (int r = 0; r < 13; r++)
      run[r] = ik_run(ref0 + (size_t)av1c_clamp(iy + r - 2, 0, last_y) * stride + ix - 2, 13);
    IK_UNROLL
    for (int col = 0; col < 8; col++) {
      int h[13];
      IK_UNROLL
      for (int r = 0; r < 13; r++) h[r] = ik_filter_run(run[r], col, fh);
      IK_UNROLL
      for (int r = 0; r < 8; r++) {
        const int p = av1c_clamp(av1c_round2(v1 * h[r] + v2 * h[r + 1] + v3 * h[r + 2] +
                                                 v4 * h[r + 3] + v5 * h[r + 4] + v6 * h[r + 5],
                                             11),
                                 0, 255);
        sad += (uint32_t)av1c_abs((int)((srow[r] >> (col * 8)) & 255) - p);
      }
    }
    return sad;
  }
  uint64_t pred[8];
  ik_predict_piece(ref0, c.stride[0], c.vis_w[0] - 1, c.vis_h[0] - 1, ux * 8, uy * 8, 8, 8,
                   2 * mvc, 2 * mvr, c.filt, pred);
  uint32_t s = 0;
  for (int r = 0; r < 8; r++) s += ik_sad8(srow[r], pred[r]);
  return s;
}

// The 8x8 luma prediction of unit (ux, uy) from the luma plane ref0 of a
// reference with a vector in 1/8 sample: row r in pred[r], sample c in byte c.
AV1C_HD void ik_unit_pred(const InterCtx& c, const uint8_t* ref0, int ux, int uy, int mvr, int mvc,
                          uint64_t* pred) {
  const int last_x = c.vis_w[0] - 1, last_y = c.vis_h[0] - 1, stride = c.stride[0];
  const int fx = (2 * mvc) & 15, fy = (2 * mvr) & 15;
  const int ix = ux * 8 + ((2 * mvc) >> 4), iy = uy * 8 + ((2 * mvr) >> 4);
  if (ix - 2 >= 0 && ix + 10 <= last_x && (c.filt != IK_EIGHTTAP_SHARP || (fx | fy) == 0)) {
    if ((fx | fy) == 0) {
      IK_UNROLL
      for (int r = 0; r < 8; r++)
        pred[r] = ik_run(ref0 + (size_t)av1c_clamp(iy + r, 0, last_y) * stride + ix, 8).lo;
      return;
    }
    const int16_t* fh = ik_subpel(c.filt, fx);
    const int16_t* fv = ik_subpel(c.filt, fy);
    const int v1 = fv[1], v2 = fv[2], v3 = fv[3], v4 = fv[4], v5 = fv[5], v6 = fv[6];
    IkRun run[13];
    IK_UNROLL
    for (int r = 0; r < 13; r++)
      run[r] = ik_run(ref0 + (size_t)av1c_clamp(iy + r - 2, 0, last_y) * stride + ix - 2, 13);
    IK_UNROLL
    for (int r = 0; r < 8; r++) pred[r] = 0;
    IK_UNROLL
    for (int col = 0; col < 8; col++) {
      int h[13];
      IK_UNROLL
      for (int r = 0; r < 13; r++) h[r] = ik_filter_run(run[r], col, fh);
      IK_UNROLL
      for (int r = 0; r < 8; r++) {
        const int p = av1c_clamp(av1c_round2(v1 * h[r] + v2 * h[r + 1] + v3 * h[r + 2] +
                                                 v4 * h[r + 3] + v5 * h[r + 4] + v6 * h[r + 5],
                                             11),
                                 0, 255);
        pred[r] |= (uint64_t)p << (col * 8);
      }
    }
    return;
  }
  ik_predict_piece(ref0, stride, last_x, last_y, ux * 8, uy * 8, 8, 8, 2 * mvc, 2 * mvr, c.filt, pred);
}

// ---- cost of a prediction -----------------------------------------------------------
//
// With rd_decide the block size decision and the vector sharing compare what
// the luma of a candidate costs to code instead of its SAD. Per 8x8 unit the
// residual goes through an 8x8 DCT and the quantizer; the cost is the squared
// error the levels leave plus mode_lambda times their bits, estimated as
// ik_cost_row does. Residual the quantizer drops either way then counts as
// distortion only, so a vector that merely follows the noise of a unit no
// longer looks worth its bits. The unit of the cost is half a squared sample;
// the cost of a 64x64 block fits in 31 bits.
AV1C_HD uint32_t ik_unit_cost(const InterCtx& c, const IkQ& q, const uint64_t* srow, const uint64_t* pred) {
  int32_t tmp[64];
  IK_UNROLL
  for (int j = 0; j < 8; j++) {
    int32_t T[8];
    IK_UNROLL
    for (int i = 0; i < 8; i++)
      T[i] = ((int)((srow[i] >> (8 * j)) & 255) - (int)((pred[i] >> (8 * j)) & 255)) * 4;
    av1c_fwd_1d(T, 3, TX_1D_DCT);
    IK_UNROLL
    for (int i = 0; i < 8; i++) tmp[i * 8 + j] = av1c_round2(T[i], 1);
  }
  int64_t err = 0;
  int bits2 = 0;
  IK_UNROLL
  for (int i = 0; i < 8; i++) {
    int32_t T[8];
    IK_UNROLL
    for (int j = 0; j < 8; j++) T[j] = tmp[i * 8 + j];
    av1c_fwd_1d(T, 3, TX_1D_DCT);
    IK_UNROLL
    for (int j = 0; j < 8; j++) {
      const int k = i * 8 + j;
      const int level = av1c_abs(ik_level(c, q, T[j], k, 0));
      const int64_t e = (int64_t)av1c_abs(T[j]) - (int64_t)level * (k ? q.ac : q.dc);
      err += e * e;
      if (level) bits2 += 11 + 4 * (ik_bit_length((uint32_t)level) - 1);
    }
  }
  bits2 += bits2 ? 6 : 2;
  return (uint32_t)((err + ik_lam(q, c.mode_lambda) * bits2) >> 5);
}

AV1C_HD uint32_t ik_rows_sad(const uint64_t* a, const uint64_t* b) {
  uint32_t s = 0;
  IK_UNROLL
  for (int r = 0; r < 8; r++) s += ik_sad8(a[r], b[r]);
  return s;
}

AV1C_HD uint32_t ik_whole_cost(const InterCtx& c, int ri, int ux, int uy, int mx, int my) {
  uint64_t srow[8], pred[8];
  ik_src8(c, ux, uy, srow);
  ik_unit_pred(c, ri ? c.ref2[0] : c.ref[0], ux, uy, my * 8, mx * 8, pred);
  return ik_unit_cost(c, ik_q(c, ux, uy), srow, pred);
}

// ---- compound prediction ------------------------------------------------------------

// ik_predict_piece at the precision compound prediction keeps before it
// takes the mean: 16 times the samples, not clipped. out has h rows of 8.
AV1C_HD void ik_predict_piece16(const uint8_t* ref, int stride, int last_x, int last_y, int x, int y,
                                int w, int h, int dx16, int dy16, int fidx, int16_t* out) {
  const int fx = dx16 & 15, fy = dy16 & 15;
  const int ix = x + (dx16 >> 4), iy = y + (dy16 >> 4);
  const int16_t* fh = ik_subpel(fidx, fx);
  const int16_t* fv = ik_subpel(fidx, fy);
  const int lv = (fv[0] | fv[7]) != 0;  // the vertical pass uses all eight taps
  int16_t mid[15 * 8];  // row r is row iy + r - 3 of the reference
  for (int r = fy ? 1 - lv : 3; r < (fy ? h + 6 + lv : h + 3); r++)
    ik_filter_row(ref + (size_t)av1c_clamp(iy + r - 3, 0, last_y) * stride, last_x, ix, w, fx, fh,
                  mid + r * 8);
  for (int r = 0; r < h; r++)
    for (int col = 0; col < w; col++) {
      if (fy == 0) {  // round2(128 * m, 7) is m
        out[r * 8 + col] = mid[(r + 3) * 8 + col];
        continue;
      }
      int s = 0;
      for (int t = 1 - lv; t < 7 + lv; t++) s += fv[t] * mid[(r + t) * 8 + col];
      out[r * 8 + col] = (int16_t)av1c_round2(s, 7);
    }
}

// The mean of two such predictions as samples: row r in rows[r], sample c
// in byte c.
AV1C_HD void ik_comp_mean(const int16_t* a, const int16_t* b, int w, int h, uint64_t* rows) {
  for (int r = 0; r < h; r++) {
    uint64_t v = 0;
    for (int col = 0; col < w; col++)
      v |= (uint64_t)av1c_clamp(av1c_round2(a[r * 8 + col] + b[r * 8 + col], 5), 0, 255) << (8 * col);
    rows[r] = v;
  }
}

// The compound prediction of a w x h piece at (x, y) of plane pl for the
// vectors (in 1/16 sample of the plane) into reference 0 and reference 1,
// with row fidx of Subpel_Filters.
AV1C_HD void ik_predict_comp(const InterCtx& c, int pl, int x, int y, int w, int h, int dx0, int dy0,
                             int dx1, int dy1, int fidx, uint64_t* rows) {
  int16_t a[64], b[64];
  ik_predict_piece16(c.ref[pl], c.stride[pl], c.vis_w[pl] - 1, c.vis_h[pl] - 1, x, y, w, h, dx0, dy0,
                     fidx, a);
  ik_predict_piece16(c.ref2[pl], c.stride[pl], c.vis_w[pl] - 1, c.vis_h[pl] - 1, x, y, w, h, dx1, dy1,
                     fidx, b);
  ik_comp_mean(a, b, w, h, rows);
}

// The vector into the other reference that goes with the vector (mvr, mvc)
// of a block into reference ri: that of what moves steadily.
AV1C_HD void ik_comp_partner(const InterCtx& c, int ri, int mvr, int mvc, int* pr, int* pc) {
  int num = ri ? c.ref2_den : c.ref2_scale, den = ri ? c.ref2_scale : c.ref2_den;
  if (den < 0) {
    num = -num;
    den = -den;
  }
  if (den == 0) num = 0, den = 1;
  *pr = 2 * av1c_clamp(ik_scale(mvr >> 1, num, den), -IK_REF2_RANGE * 4, IK_REF2_RANGE * 4);
  *pc = 2 * av1c_clamp(ik_scale(mvc >> 1, num, den), -IK_REF2_RANGE * 4, IK_REF2_RANGE * 4);
}

enum { IK_COMP_CANDS = 4 };

// The pairs of vectors the block that starts at unit o may use as a compound
// block: its own vector with, into the other reference, the vector of what
// moves steadily and, with search2, what the search into that reference found
// where the block is: at its first unit, at its centre and for the pyramid
// block of its size. cand[i] is row, col into reference 0, then into
// reference 1; returns how many there are.
AV1C_HD int ik_comp_cands(const InterCtx& c, size_t o, int cand[IK_COMP_CANDS][4]) {
  const int ri = c.refi[o], mvr = c.mv[o * 2], mvc = c.mv[o * 2 + 1];
  int n = 0;
  auto add = [&](int pr, int pc) {
    const int v[4] = {ri ? pr : mvr, ri ? pc : mvc, ri ? mvr : pr, ri ? mvc : pc};
    for (int j = 0; j < n; j++)
      if (cand[j][0] == v[0] && cand[j][1] == v[1] && cand[j][2] == v[2] && cand[j][3] == v[3]) return;
    for (int t = 0; t < 4; t++) cand[n][t] = v[t];
    n++;
  };
  int pr, pc;
  ik_comp_partner(c, ri, mvr, mvc, &pr, &pc);
  add(pr, pc);
  if (c.search2) {
    const int ux = (int)(o % c.w8), uy = (int)(o / c.w8), k = c.blk[o] - 3, half = (1 << k) >> 1;
    const IkLevel L = ik_lv(c, 0, !ri);
    const size_t first = (size_t)uy * L.nbx + ux;
    add(L.mv[first * 2 + 1] * 8, L.mv[first * 2] * 8);
    if (k > 0) {
      const size_t mid = (size_t)av1c_min(uy + half, L.nby - 1) * L.nbx + av1c_min(ux + half, L.nbx - 1);
      add(L.mv[mid * 2 + 1] * 8, L.mv[mid * 2] * 8);
      if (k < c.nlev) {
        const IkLevel P = ik_lv(c, k, !ri);
        const size_t at = (size_t)av1c_min(uy >> k, P.nby - 1) * P.nbx + av1c_min(ux >> k, P.nbx - 1);
        add((P.mv[at * 2 + 1] << k) * 8, (P.mv[at * 2] << k) * 8);
      }
    }
  }
  return n;
}

// What unit (ux, uy) costs with each of those pairs: the SAD in entry i, or
// with IK_RD_COMP the cost, the SAD in entry IK_SADS + i and the cost of
// the block as it is in entry IK_COMP_CANDS.
AV1C_HD void ik_comp_piece(const InterCtx& c, int ux, int uy) {
  const size_t u = (size_t)uy * c.w8 + ux, o = ik_origin(c, ux, uy);
  int cand[IK_COMP_CANDS][4];
  const int n = ik_comp_cands(c, o, cand);
  const int rd = c.rd_decide & IK_RD_COMP;
  const IkQ q = ik_q(c, ux, uy);
  uint64_t srow[8], pred[8];
  ik_src8(c, ux, uy, srow);
  for (int i = 0; i < n; i++) {
    ik_predict_comp(c, 0, ux * 8, uy * 8, 8, 8, 2 * cand[i][1], 2 * cand[i][0], 2 * cand[i][3],
                    2 * cand[i][2], c.filt, pred);
    const uint32_t s = ik_rows_sad(srow, pred);
    c.psad[u * IK_CANDS + i] = rd ? ik_unit_cost(c, q, srow, pred) : s;
    if (rd) c.psad[u * IK_CANDS + IK_SADS + i] = s;
  }
  if (rd) {
    ik_unit_pred(c, ik_ref_plane(c, o, 0), ux, uy, c.mv[o * 2], c.mv[o * 2 + 1], pred);
    c.psad[u * IK_CANDS + IK_COMP_CANDS] = ik_unit_cost(c, q, srow, pred);
  }
}

// Makes the block whose first unit is (ux, uy) a compound block when the
// best of the pairs costs less than the block as it is; other units are
// ignored.
AV1C_HD void ik_comp_reduce(const InterCtx& c, int ux, int uy) {
  if (!ik_is_origin(c, ux, uy)) return;
  const size_t u = (size_t)uy * c.w8 + ux;
  c.mv2[u * 2] = c.mv2[u * 2 + 1] = 0;
  int cand[IK_COMP_CANDS][4];
  const int n = ik_comp_cands(c, u, cand);
  uint32_t s = 0xFFFFFFFFu;
  int bi = 0;
  for (int i = 0; i < n; i++) {
    const uint32_t v = ik_block_psad(c, ux, uy, i);
    if (v < s) {
      s = v;
      bi = i;
    }
  }
  if (c.rd_decide & IK_RD_COMP) {
    if ((int64_t)s * 16 + ik_lam(ik_q(c, ux, uy), c.mode_bit) * c.comp_bias_bits_q4 >=
        (int64_t)ik_block_psad(c, ux, uy, IK_COMP_CANDS) * 16)
      return;
    s = ik_block_psad(c, ux, uy, IK_SADS + bi);
  } else if (((int64_t)s << 4) + c.comp_bias_q4 >= ((int64_t)c.sad[u] << 4)) {
    return;
  }
  c.mv[u * 2] = (int16_t)cand[bi][0];
  c.mv[u * 2 + 1] = (int16_t)cand[bi][1];
  c.mv2[u * 2] = (int16_t)cand[bi][2];
  c.mv2[u * 2 + 1] = (int16_t)cand[bi][3];
  c.refi[u] = 2;
  c.sad[u] = s;
}

// ---- sub-sample refinement -------------------------------------------------------

// One refinement step tries the eight vectors at distance `step` (in 1/8
// sample) around the block's vector; candidate i is at row i / 3 - 1, column
// i % 3 - 1, so candidate 4 is the vector itself. This computes the SADs of
// unit (ux, uy), which are those of ik_unit_sad; the first step (step 4)
// includes the centre. The three candidates of a column share the horizontal
// filter pass: their rows are at most a sample apart, so 16 rows hold the 15
// of each, of which the first and the last belong to zero taps.
AV1C_HD void ik_refine_piece(const InterCtx& c, int ux, int uy, int step) {
  const size_t u = (size_t)uy * c.w8 + ux, o = ik_origin(c, ux, uy);
  const int cr = c.mv[o * 2], cc = c.mv[o * 2 + 1];
  const int x = ux * 8, y = uy * 8, stride = c.stride[0];
  const int last_x = c.vis_w[0] - 1, last_y = c.vis_h[0] - 1;
  const uint8_t* ref0 = ik_ref_plane(c, o, 0);
  uint64_t srow[8];
  ik_src8(c, ux, uy, srow);
  if (c.rd_decide & IK_RD_REFINE) {  // every candidate, the centre included
    const IkQ q = ik_q(c, ux, uy);
    for (int i = 0; i < 9; i++) {
      uint64_t pred[8];
      ik_unit_pred(c, ref0, ux, uy, cr + (i / 3 - 1) * step, cc + (i % 3 - 1) * step, pred);
      c.psad[u * IK_CANDS + i] = ik_unit_cost(c, q, srow, pred);
      c.psad[u * IK_CANDS + IK_SADS + i] = ik_rows_sad(srow, pred);
    }
    return;
  }
  const int r0 = y + ((2 * (cr - step)) >> 4) - 3;  // first row of the lowest candidate
  const int lt = c.filt == IK_EIGHTTAP_SHARP;  // the filter uses all eight taps
  for (int dxi = 0; dxi < 3; dxi++) {
    const int dx16 = 2 * (cc + (dxi - 1) * step), fx = dx16 & 15;
    const int16_t* fh = ik_subpel(c.filt, fx);
    const int ix = x + (dx16 >> 4);
    if (ix - 2 >= 0 && ix + 10 <= last_x && !lt) {
      // Rows r0 + 1 to r0 + 14 of the reference; a candidate uses 13 of them,
      // from the first or the second on.
      IkRun run[14];
      IK_UNROLL
      for (int r = 0; r < 14; r++)
        run[r] = ik_run(ref0 + (size_t)av1c_clamp(r0 + r + 1, 0, last_y) * stride + ix - 2, 13);
      int off[3], v[3][6];
      uint32_t sad[3] = {0, 0, 0};
      IK_UNROLL
      for (int dyi = 0; dyi < 3; dyi++) {
        const int dy16 = 2 * (cr + (dyi - 1) * step);
        const int16_t* fv = ik_subpel(c.filt, dy16 & 15);
        off[dyi] = y + (dy16 >> 4) - 3 - r0;
        IK_UNROLL
        for (int t = 0; t < 6; t++) v[dyi][t] = fv[t + 1];
      }
      IK_UNROLL
      for (int col = 0; col < 8; col++) {
        int h[14];
        IK_UNROLL
        for (int r = 0; r < 14; r++) h[r] = ik_filter_run(run[r], col, fh);
        IK_UNROLL
        for (int dyi = 0; dyi < 3; dyi++) {
          if (dyi == 1 && dxi == 1 && step != 4) continue;
          IK_UNROLL
          for (int r = 0; r < 8; r++) {
            int s = 0;
            IK_UNROLL
            for (int t = 0; t < 6; t++) s += v[dyi][t] * (off[dyi] ? h[r + t + 1] : h[r + t]);
            const int p = av1c_clamp(av1c_round2(s, 11), 0, 255);
            sad[dyi] += (uint32_t)av1c_abs((int)((srow[r] >> (col * 8)) & 255) - p);
          }
        }
      }
      IK_UNROLL
      for (int dyi = 0; dyi < 3; dyi++)
        if (!(dyi == 1 && dxi == 1 && step != 4)) c.psad[u * IK_CANDS + dyi * 3 + dxi] = sad[dyi];
      continue;
    }
    int16_t mid[16 * 8];
    for (int r = 1 - lt; r < 15 + lt; r++)
      ik_filter_row(ref0 + (size_t)av1c_clamp(r0 + r, 0, last_y) * stride, last_x,
                    x + (dx16 >> 4), 8, fx, fh, mid + r * 8);
    for (int dyi = 0; dyi < 3; dyi++) {
      const int i = dyi * 3 + dxi;
      if (i == 4 && step != 4) continue;
      const int dy16 = 2 * (cr + (dyi - 1) * step), fy = dy16 & 15;
      const int16_t* fv = ik_subpel(c.filt, fy);
      const int16_t* m = mid + (y + (dy16 >> 4) - 3 - r0) * 8;
      uint32_t sad = 0;
      for (int r = 0; r < 8; r++) {
        uint64_t v = 0;
        for (int col = 0; col < 8; col++)
          v |= (uint64_t)ik_filter_col(m + r * 8 + col, fy, fv) << (8 * col);
        sad += ik_sad8(srow[r], v);
      }
      c.psad[u * IK_CANDS + i] = sad;
    }
  }
}
// Picks the best candidate of a refinement step for the block whose first
// unit is (ux, uy); other units are ignored.
AV1C_HD void ik_refine_reduce(const InterCtx& c, int ux, int uy, int step) {
  if (!ik_is_origin(c, ux, uy)) return;
  const size_t u = (size_t)uy * c.w8 + ux;
  const int cr = c.mv[u * 2], cc = c.mv[u * 2 + 1];
  const int rd = c.rd_decide & IK_RD_REFINE;
  uint32_t best = step == 4 || rd ? ik_block_psad(c, ux, uy, 4) : c.sad[u];
  // The 1/8-sample step: a vector that takes it pays for the bits it adds.
  const uint32_t pen = step != 1 ? 0
                       : (uint32_t)(rd ? (ik_lam(ik_q(c, ux, uy), c.mode_bit) * c.hp_bias_q4) >> 4
                                       : ((int64_t)c.lambda_q4 * c.hp_bias_q4) >> 8);
  int br = cr, bc = cc, bi = 4;
  for (int i = 0; i < 9; i++) {
    if (i == 4) continue;
    const uint32_t s = ik_block_psad(c, ux, uy, i) + pen;
    if (s < best) {
      best = s;
      bi = i;
      br = cr + (i / 3 - 1) * step;
      bc = cc + (i % 3 - 1) * step;
    }
  }
  c.mv[u * 2] = (int16_t)br;
  c.mv[u * 2 + 1] = (int16_t)bc;
  c.sad[u] = rd ? ik_block_psad(c, ux, uy, IK_SADS + bi) : best - (bi == 4 ? 0 : pen);
}

// ---- the motion field ---------------------------------------------------------------

// Raises *p to v when v is more. The one place where elements of a step write
// the same data: the largest value wins, in whatever order they run.
AV1C_HD void ik_raise(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__)
  atomicMax(p, v);
#elif defined(_MSC_VER)
  for (long old = (long)*p; (uint32_t)old < v;) {
    const long seen = _InterlockedCompareExchange((volatile long*)p, (long)v, old);
    if (seen == old) break;
    old = seen;
  }
#else
  for (uint32_t old = *p; old < v;) {
    const uint32_t seen = __sync_val_compare_and_swap(p, old, v);
    if (seen == old) break;
    old = seen;
  }
#endif
}

// get_mv_projection with mult = clippedNumerator * Div_Mult[clippedDenominator].
AV1C_HD int ik_mf_scale(int v, int mult) {
  const int64_t p = (int64_t)v * mult;
  const int s = (int)(p >= 0 ? (p + (1 << 13)) >> 14 : -((-p + (1 << 13)) >> 14));
  return av1c_clamp(s, -(1 << 14) + 1, (1 << 14) - 1);
}

// The project function of the get block position process: false when the
// position is outside the frame or too far away.
AV1C_HD bool ik_mf_shift(int* v8, int delta, int sign, int max8, int max_off8) {
  const int base8 = (*v8 >> 3) << 3;
  const int offset8 = delta >= 0 ? delta >> 6 : -((-delta) >> 6);
  *v8 += sign * offset8;
  return !(*v8 < 0 || *v8 >= max8 || *v8 < base8 - max_off8 || *v8 >= base8 + 8 + max_off8);
}

// Projection process, for the vector unit (ux, uy) of source s kept: marks
// the unit of this frame it lands in. Of the vectors that land in a unit the
// specification keeps the one written last: that of the latest source, and of
// one source that of the unit furthest down, then furthest right.
AV1C_HD void ik_mf_project(const InterCtx& c, int s, int ux, int uy) {
  const size_t u = (size_t)uy * c.w8 + ux;
  const int name = c.mf_src_ref[s][u];
  if (!name || !(c.mf_ok[s] >> name & 1)) return;
  int y = uy, x = ux;
  const bool oky = ik_mf_shift(&y, ik_mf_scale(c.mf_src_mv[s][u * 2], c.mf_pos[s][name]), c.mf_sign[s], c.h8, 0);
  const bool okx = ik_mf_shift(&x, ik_mf_scale(c.mf_src_mv[s][u * 2 + 1], c.mf_pos[s][name]), c.mf_sign[s], c.w8, 8);
  if (!oky || !okx) return;
  ik_raise(&c.mf_key[(size_t)y * c.w8 + x], (uint32_t)(s + 1) << 28 | (uint32_t)(u + 1));
}

// The vectors of the motion field at unit (ux, uy), from the mark it has.
AV1C_HD void ik_mf_resolve(const InterCtx& c, int ux, int uy) {
  const size_t u = (size_t)uy * c.w8 + ux;
  const uint32_t key = c.mf_key[u];
  int16_t* out = c.mf + u * 4;
  if (!key) {
    out[0] = out[1] = out[2] = out[3] = (int16_t)IK_MF_NONE;
    return;
  }
  const int s = (int)(key >> 28) - 1;
  const size_t q = (size_t)(key & 0x0FFFFFFFu) - 1;
  const int name = c.mf_src_ref[s][q];
  for (int d = 0; d < 2; d++) {
    out[d * 2] = (int16_t)ik_mf_scale(c.mf_src_mv[s][q * 2], c.mf_dst[s][name][d]);
    out[d * 2 + 1] = (int16_t)ik_mf_scale(c.mf_src_mv[s][q * 2 + 1], c.mf_dst[s][name][d]);
  }
}

// Motion field motion vector storage process for unit (ux, uy): the vector
// of its block into a frame shown before this one, that into reference 1
// first, when no component is beyond REFMVS_LIMIT.
AV1C_HD void ik_mf_save(const InterCtx& c, int ux, int uy) {
  const size_t u = (size_t)uy * c.w8 + ux;
  const int mask = (1 << (c.blk[u] - 3)) - 1;
  const size_t o = (size_t)(uy & ~mask) * c.w8 + (ux & ~mask);
  int name = 0, r = 0, col = 0;
  if (!c.imode[o]) {
    const int ri = c.refs > 1 ? c.refi[o] : 0;
    const bool pair = c.comp && ri == 2;
    for (int list = 0; list < (pair ? 2 : 1); list++) {
      const int idx = pair ? list : (ri == 1 ? 1 : 0);
      const int16_t* v = (list ? c.mv2 : c.mv) + o * 2;
      if (c.mf_save_name[idx] && av1c_abs(v[0]) <= 4095 && av1c_abs(v[1]) <= 4095) {
        name = c.mf_save_name[idx];
        r = v[0];
        col = v[1];
      }
    }
  }
  c.mf_save_ref[u] = (uint8_t)name;
  c.mf_save_mv[u * 2] = (int16_t)r;
  c.mf_save_mv[u * 2 + 1] = (int16_t)col;
}

// What the motion field has at unit (ux, uy) for a block there, as the
// decoder puts it on its list (lower precision process): row and col into
// reference 0, then into reference 1. False when it has nothing, or a vector
// longer than the search reaches.
AV1C_HD bool ik_mf_get(const InterCtx& c, int ux, int uy, int t[4]) {
  const int16_t* f = c.mf + ((size_t)uy * c.w8 + ux) * 4;
  if (f[0] == IK_MF_NONE) return false;
  for (int i = 0; i < 4; i++) {
    t[i] = (f[i] & 1) ? f[i] + (f[i] > 0 ? -1 : 1) : f[i];
    if (av1c_abs(t[i]) > 8000) return false;  // IK_REF2_RANGE
  }
  return true;
}

// ---- vector sharing ----------------------------------------------------------------

// A block may take the vector of a neighbour when that costs less than coding
// its own: a vector that is already in the neighbourhood is cheap to signal.
// The candidates are the distinct vectors, before the pass, of six units
// along the top and left of the block, and zero. Pass p reads the vectors as
// they were before it from c.field[p % 3] and those from before the previous
// pass from the copy before that one; the third copy receives the vectors
// for the next pass. With two references a vector comes with its reference
// (c.fref, the third entry of a candidate): a block may take both from a
// neighbour. The passes after the compound decision (`comp`) share the
// vector pairs of compound blocks as well: those come with the vector into
// reference 1 (c.field2, the last two entries).

// Unit i of the six for the block of n x n units that starts at (ux, uy);
// false when it is outside the frame.
AV1C_HD bool ik_share_unit(const InterCtx& c, int ux, int uy, int n, int i, size_t* unit) {
  const int x = i == 1 ? ux : (i == 3 ? ux + n - 1 : (i == 4 ? ux + n : ux - 1));
  const int y = i == 0 ? uy : (i == 2 ? uy + n - 1 : uy - 1);
  if (x < 0 || y < 0 || x >= c.w8 || y >= c.h8) return false;
  *unit = (size_t)y * c.w8 + x;
  return true;
}

// What unit q holds in a set of vectors (field), references (fref) and, when
// the vector pairs of compound blocks count, vectors into reference 1
// (field2, else null): row and column of its vector, its reference, and for
// a compound block (reference 2) its vector into reference 1.
AV1C_HD void ik_share_get(const InterCtx& c, const int16_t* field, const uint8_t* fref,
                          const int16_t* field2, size_t q, int v[5]) {
  v[0] = field[q * 2];
  v[1] = field[q * 2 + 1];
  v[2] = c.refs > 1 ? fref[q] : 0;
  const bool pair = field2 && v[2] == 2;
  v[3] = pair ? field2[q * 2] : 0;
  v[4] = pair ? field2[q * 2 + 1] : 0;
}

// The same from what the units held before sharing pass `pass`.
AV1C_HD void ik_share_get(const InterCtx& c, int pass, bool comp, size_t q, int v[5]) {
  ik_share_get(c, c.field[pass % 3], c.fref[pass % 3], comp ? c.field2[pass % 3] : nullptr, q, v);
}

AV1C_HD bool ik_share_same(const int* a, const int* b) {
  return a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3] && a[4] == b[4];
}

AV1C_HD int ik_share_cands(const InterCtx& c, const int16_t* field, const uint8_t* fref,
                           const int16_t* field2, int ux, int uy, int cand[IK_SHARE_CANDS][5]) {
  const int n = 1 << (c.blk[(size_t)uy * c.w8 + ux] - 3);
  int nc = 0;
  // With a motion field three more: what it has at the first unit of the
  // block, as a vector into each reference and as the pair of a compound block.
  for (int i = 0; i < (c.mf_on ? 10 : 7); i++) {
    int v[5] = {0, 0, 0, 0, 0};
    if (i < 6) {
      size_t q;
      if (!ik_share_unit(c, ux, uy, n, i, &q)) continue;
      ik_share_get(c, field, fref, field2, q, v);
    } else if (i > 6) {
      const int ri = i - 7;  // 0, 1, or 2: the pair
      if (ri > 0 && c.refs < 2) continue;
      if (ri == 2 && !field2) continue;
      int t[4];
      if (!ik_mf_get(c, ux, uy, t)) continue;
      v[0] = t[ri == 1 ? 2 : 0];
      v[1] = t[ri == 1 ? 3 : 1];
      v[2] = ri;
      if (ri == 2) v[3] = t[2], v[4] = t[3];
    }
    bool seen = false;
    for (int j = 0; j < nc; j++) seen |= ik_share_same(cand[j], v);
    if (seen) continue;
    for (int t = 0; t < 5; t++) cand[nc][t] = v[t];
    nc++;
  }
  return nc;
}

AV1C_HD int ik_share_cands(const InterCtx& c, int pass, bool comp, int ux, int uy,
                           int cand[IK_SHARE_CANDS][5]) {
  return ik_share_cands(c, c.field[pass % 3], c.fref[pass % 3], comp ? c.field2[pass % 3] : nullptr,
                        ux, uy, cand);
}

// True when the previous pass left the vector of the block that starts at
// (ux, uy) and those of its six units as they were. That pass then decided
// from what this one would see and kept the block's vector, so this one has
// nothing to do for the block. `first` is set for a pass that has none before it.
AV1C_HD bool ik_share_settled(const InterCtx& c, int pass, bool first, bool comp, int ux, int uy) {
  if (first) return false;
  const size_t u = (size_t)uy * c.w8 + ux;
  const int n = 1 << (c.blk[u] - 3);
  for (int i = -1; i < 6; i++) {
    size_t q = u;
    if (i >= 0 && !ik_share_unit(c, ux, uy, n, i, &q)) continue;
    int now[5], was[5];
    ik_share_get(c, pass, comp, q, now);
    ik_share_get(c, pass + 2, comp, q, was);
    if (!ik_share_same(now, was)) return false;
  }
  return true;
}

// What unit (ux, uy) costs with the candidates of its block: SADs, or with
// IK_RD_SHARE costs in entry i and SADs in entry IK_SADS + i, with the block
// as it is in entry IK_SHARE_CANDS.
AV1C_HD void ik_share_piece(const InterCtx& c, int ux, int uy, int pass, bool first, bool comp) {
  const size_t u = (size_t)uy * c.w8 + ux, o = ik_origin(c, ux, uy);
  const int ox = (int)(o % c.w8), oy = (int)(o / c.w8);
  if (ik_share_settled(c, pass, first, comp, ox, oy)) return;
  int cand[IK_SHARE_CANDS][5], own[5];
  const int nc = ik_share_cands(c, pass, comp, ox, oy, cand);
  ik_share_get(c, pass, comp, o, own);
  const int rd = c.rd_decide & IK_RD_SHARE;
  uint64_t srow[8];
  ik_src8(c, ux, uy, srow);
  for (int i = 0; i <= nc; i++) {
    const bool is_own = i == nc;
    if (is_own && !rd) break;  // c.sad has the SAD of the block as it is
    const int* v = is_own ? own : cand[i];
    if (!is_own && ik_share_same(v, own)) continue;
    const int slot = is_own ? IK_SHARE_CANDS : i;
    if (!rd && v[2] != 2) {
      c.psad[u * IK_CANDS + slot] = ik_unit_sad(c, v[2] ? c.ref2[0] : c.ref[0], srow, ux, uy, v[0], v[1]);
      continue;
    }
    uint64_t pred[8];
    if (v[2] == 2)
      ik_predict_comp(c, 0, ux * 8, uy * 8, 8, 8, 2 * v[1], 2 * v[0], 2 * v[4], 2 * v[3], c.filt, pred);
    else
      ik_unit_pred(c, v[2] ? c.ref2[0] : c.ref[0], ux, uy, v[0], v[1], pred);
    const uint32_t s = ik_rows_sad(srow, pred);
    c.psad[u * IK_CANDS + slot] = rd ? ik_unit_cost(c, ik_q(c, ux, uy), srow, pred) : s;
    if (rd) c.psad[u * IK_CANDS + IK_SADS + slot] = s;
  }
}

// Bits of the vector (r, col) given the best predictor for it among the
// candidates: a vector into reference ri, that of a compound block into it,
// or zero.
AV1C_HD int ik_share_rate(const int cand[IK_SHARE_CANDS][5], int nc, int ri, int r, int col) {
  int rate = 1 << 20;
  for (int i = 0; i < nc; i++) {
    const int* v = cand[i];
    if (v[2] == 2 && ri == 1)
      rate = av1c_min(rate, ik_mv_bits((r - v[3]) >> 1) + ik_mv_bits((col - v[4]) >> 1));
    else if (v[2] == ri || (v[2] == 2 && ri == 0) || (v[0] | v[1]) == 0)
      rate = av1c_min(rate, ik_mv_bits((r - v[0]) >> 1) + ik_mv_bits((col - v[1]) >> 1));
  }
  return rate;
}

// Decides for the block whose first unit is (ux, uy); other units are ignored.
AV1C_HD void ik_share_reduce(const InterCtx& c, int ux, int uy, int pass, bool first, bool comp) {
  if (!ik_is_origin(c, ux, uy) || ik_share_settled(c, pass, first, comp, ux, uy)) return;
  const size_t u = (size_t)uy * c.w8 + ux;
  int cand[IK_SHARE_CANDS][5], own[5];
  const int nc = ik_share_cands(c, pass, comp, ux, uy, cand);
  ik_share_get(c, pass, comp, u, own);
  // Bits of the block's own vectors.
  const int rate = own[2] == 2 ? ik_share_rate(cand, nc, 0, own[0], own[1]) +
                                     ik_share_rate(cand, nc, 1, own[3], own[4])
                               : ik_share_rate(cand, nc, own[2], own[0], own[1]);
  const int rd = c.rd_decide & IK_RD_SHARE;
  const int64_t bit = ik_lam(ik_q(c, ux, uy), c.mode_bit);
  int64_t best = rd ? (int64_t)ik_block_psad(c, ux, uy, IK_SHARE_CANDS) + bit * rate
                    : (int64_t)(c.sad[u] << 4) + c.lambda_q4 * rate;
  const int* b = own;
  uint32_t bsad = rd ? ik_block_psad(c, ux, uy, IK_SADS + IK_SHARE_CANDS) : c.sad[u];
  for (int i = 0; i < nc; i++) {
    if (ik_share_same(cand[i], own)) continue;
    const uint32_t s = ik_block_psad(c, ux, uy, i);
    const int64_t cost = rd ? (int64_t)s + bit * 2 : (int64_t)(s << 4) + c.lambda_q4 * 2;
    if (cost < best) {
      best = cost;
      b = cand[i];
      bsad = rd ? ik_block_psad(c, ux, uy, IK_SADS + i) : s;
    }
  }
  c.mv[u * 2] = (int16_t)b[0];
  c.mv[u * 2 + 1] = (int16_t)b[1];
  if (c.refs > 1) c.refi[u] = (uint8_t)b[2];
  if (comp) {
    c.mv2[u * 2] = (int16_t)b[3];
    c.mv2[u * 2 + 1] = (int16_t)b[4];
  }
  c.sad[u] = bsad;
}
// ---- prediction, transform, quantization, reconstruction --------------------------

// Predicts the samples of unit (ux, uy) of the padded planes into the
// reconstruction: 8x8 luma and 4x4 of each chroma plane. Units beyond the
// frame that belong to a block crossing its edge are predicted too, because
// the transform of that block covers them.
AV1C_HD void ik_predict_unit(const InterCtx& c, int ux, int uy) {
  const int qx = av1c_min(ux, c.w8 - 1), qy = av1c_min(uy, c.h8 - 1);
  const size_t q = (size_t)qy * c.w8 + qx;
  const int bl = c.blk[q], mask = (1 << (bl - 3)) - 1;
  if ((ux & ~mask) != (qx & ~mask) || (uy & ~mask) != (qy & ~mask)) return;
  const int mvr = c.mv[q * 2], mvc = c.mv[q * 2 + 1];
  const bool comp = c.comp && c.refi[q] == 2;
  const int pr = comp ? c.mv2[q * 2] : 0, pc = comp ? c.mv2[q * 2 + 1] : 0;
  const int filt = ik_block_filt(c, q);
  uint64_t rows[8];
  if (comp)
    ik_predict_comp(c, 0, ux * 8, uy * 8, 8, 8, 2 * mvc, 2 * mvr, 2 * pc, 2 * pr, filt, rows);
  else
    ik_predict_piece(ik_ref_plane(c, q, 0), c.stride[0], c.vis_w[0] - 1, c.vis_h[0] - 1, ux * 8,
                     uy * 8, 8, 8, 2 * mvc, 2 * mvr, filt, rows);
  for (int r = 0; r < 8; r++)
    ik_put(c.rec[0] + (size_t)(uy * 8 + r) * c.stride[0] + ux * 8, rows[r], 8);
  for (int pl = 1; pl < 3; pl++) {
    if (comp)
      ik_predict_comp(c, pl, ux * 4, uy * 4, 4, 4, mvc, mvr, pc, pr, ik_fidx(filt, bl == 3), rows);
    else
      ik_predict_piece(ik_ref_plane(c, q, pl), c.stride[pl], c.vis_w[pl] - 1, c.vis_h[pl] - 1, ux * 4,
                       uy * 4, 4, 4, mvc, mvr, ik_fidx(filt, bl == 3), rows);
    for (int r = 0; r < 4; r++)
      ik_put(c.rec[pl] + (size_t)(uy * 4 + r) * c.stride[pl] + ux * 4, rows[r], 4);
  }
}

// a / q from 1 / q as a float. The device has no instruction for the
// division, and a quantizer does one for every coefficient. The product is off
// by less than one while a is below 1 << 24 and q at least 4, which holds for
// every coefficient and step there is; the remainder puts it right.
AV1C_HD uint32_t ik_div(uint32_t a, uint32_t q, float rq) {
  const uint32_t l = (uint32_t)((float)a * rq);
  const int32_t r = (int32_t)(a - l * q);
  return l + (r >= (int32_t)q) - (r < 0);
}

// The level of a coefficient. Going from zero to one costs far more bits than
// going from one level to the next, so the two round differently: with
// round_q8 below one, with round_hi_q8 above.
AV1C_HD int ik_level(const InterCtx& c, const IkQ& sq, int32_t coef, int k, int shift) {
  const uint32_t q = (uint32_t)(k ? sq.ac : sq.dc);
  const uint32_t a = (uint32_t)av1c_abs(coef) << shift;
  uint32_t level = ik_div(a, q, k ? sq.rac : sq.rdc);
  const uint32_t rest = a - level * q;
  if (rest + ((q * (uint32_t)(level ? c.round_hi_q8 : c.round_q8)) >> 8) >= q) level++;
  level = level > 32767 ? 32767 : level;
  return coef < 0 ? -(int)level : (int)level;
}

// The estimated cost of a transform block is its squared error plus rd_lambda
// times its bits, in squared coefficient units (coefficients are 8 times
// those of an orthonormal transform). This computes the terms of row i of a
// block of side 1 << n from its coefficients co: st[0..1] the energy of the
// row, st[2..3] the squared quantization error, st[4] the half bits of its
// non-zero levels.
AV1C_HD void ik_cost_row(const InterCtx& c, const IkQ& q, const int32_t* co, int n, int i, int32_t* st) {
  const int tw = av1c_min(1 << n, 32), shift = dq_shift_for(n);
  int64_t kept = 0, err = 0;
  int bits2 = 0;
  for (int j = 0; j < tw; j++) {
    const int k = i * tw + j;
    const int64_t v = (int64_t)co[j] << shift;
    kept += v * v;
    const int level = ik_level(c, q, co[j], k, shift);
    if (level) {
      const int64_t e = v - (int64_t)level * (k ? q.ac : q.dc);
      err += e * e;
      int a = av1c_abs(level), m = 0;
      while (a >>= 1) m++;
      bits2 += 11 + 4 * m;
    } else {
      err += v * v;
    }
  }
  st[0] = (int32_t)(uint32_t)kept;
  st[1] = (int32_t)(kept >> 32);
  st[2] = (int32_t)(uint32_t)err;
  st[3] = (int32_t)(err >> 32);
  st[4] = bits2;
}

// Sums the rows of a block of side 1 << n (st: terms of its first row, one
// row per `stride`). What a 64x64 transform drops beyond 32x32 is the energy
// of the residual (sse) that the kept coefficients do not hold.
AV1C_HD int64_t ik_cost_sum(const InterCtx& c, const IkQ& q, const int32_t* st, int stride, int n,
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
  return (n == 6 && total > kept ? total - kept : 0) + err + ik_lam(q, c.rd_lambda) * bits2;
}

// Quantizes row i of a transform block of side 1 << n: writes its levels to
// out and leaves the dequantized coefficients in co. Returns the end of
// block position this row needs: one more than the largest scan position of
// its non-zero levels, or 0.
AV1C_HD int ik_quant_row(const InterCtx& c, const IkQ& q, int32_t* co, int16_t* out, int n, int i,
                        const uint16_t* scan_inv = nullptr) {
  const int tw = av1c_min(1 << n, 32), shift = dq_shift_for(n);
  const uint16_t* iscan = scan_inv ? scan_inv : c.iscan[n];
  int eob = 0;
  for (int j = 0; j < tw; j++) {
    const int k = i * tw + j;
    const int level = ik_level(c, q, co[j], k, shift);
    out[j] = (int16_t)level;
    co[j] = av1c_dequantize(level, k ? q.ac : q.dc, shift);
    if (level) eob = av1c_max(eob, iscan[k] + 1);
  }
  return eob;
}

// A quarter of v, or the largest value when that does not fit.
AV1C_HD int32_t ik_quarter32(int64_t v) {
  v >>= 2;
  return (int32_t)(uint32_t)(v > 0xFFFFFFFFll ? 0xFFFFFFFFll : v);
}

// ik_quant_row which also says what the row costs, for the decision of
// ik_rd_eob: st[0] gets the end of block position in its low 16 bits and
// the half bits of the levels above them, st[1] a quarter of the energy of
// the coefficients and st[2] a quarter of the squared quantization error.
AV1C_HD void ik_quant_row_rd(const InterCtx& c, const IkQ& sq, int32_t* co, int16_t* out, int n, int i,
                             int32_t* st, const uint16_t* scan_inv = nullptr) {
  const int tw = av1c_min(1 << n, 32), shift = dq_shift_for(n);
  const uint16_t* iscan = scan_inv ? scan_inv : c.iscan[n];
  int eob = 0, bits2 = 0;
  int64_t kept = 0, err = 0;
  for (int j = 0; j < tw; j++) {
    const int k = i * tw + j, q = k ? sq.ac : sq.dc;
    const int64_t v = (int64_t)co[j] << shift;
    const int level = ik_level(c, sq, co[j], k, shift);
    out[j] = (int16_t)level;
    co[j] = av1c_dequantize(level, q, shift);
    kept += v * v;
    if (level) {
      eob = av1c_max(eob, iscan[k] + 1);
      const int64_t e = v - (int64_t)level * q;
      err += e * e;
      bits2 += 11 + 4 * (ik_bit_length((uint32_t)av1c_abs(level)) - 1);
    } else {
      err += v * v;
    }
  }
  st[0] = eob | (bits2 << 16);
  st[1] = ik_quarter32(kept);
  st[2] = ik_quarter32(err);
}

// The largest of the end of block positions the rows of a block need (the
// low 16 bits of what the quantization left for each row).
AV1C_HD int ik_eob_max(const int32_t* st, int stride, int n) {
  const int tw = av1c_min(1 << n, 32);
  int eob = 0;
  for (int i = 0; i < tw; i++) eob = av1c_max(eob, st[(size_t)i * stride] & 0xFFFF);
  return eob;
}

// The end of block position of a transform block from what ik_quant_row_rd
// left for its rows, or 0 when its levels cost more than they gain: when the
// energy they carry is below the error they leave plus rdz_lambda times
// their bits. A block coded as all zero costs a few bits less still.
AV1C_HD int ik_rd_eob(const InterCtx& c, const IkQ& q, const int32_t* st, int stride, int n) {
  const int tw = av1c_min(1 << n, 32);
  int eob = 0;
  uint64_t kept = 0, err = 0, bits2 = 0;
  for (int i = 0; i < tw; i++) {
    const int32_t* r = st + (size_t)i * stride;
    eob = av1c_max(eob, r[0] & 0xFFFF);
    bits2 += (uint32_t)r[0] >> 16;
    kept += (uint32_t)r[1];
    err += (uint32_t)r[2];
  }
  if (eob && kept <= err + (((uint64_t)ik_lam(q, c.rdz_lambda) * (bits2 + 4)) >> 2)) eob = 0;
  return eob;
}

}  // namespace av1c
#include "txtype_kernels.h"
namespace av1c {

// ---- luma transform ---------------------------------------------------------------
//
// A block uses one size for all its luma transform blocks: its own, or one or
// two splits of it, but at least 8x8. Transform blocks that start outside the
// frame do not exist. The transforms run by lines: one element per column or
// row of the plane, which finds the transform block it belongs to.

// The luma transform size of the block whose first unit is (ox, oy) when it
// does not depend on costs, else 0.
AV1C_HD int ik_tx_fixed(const InterCtx& c, int ox, int oy) {
  const int bl = c.blk[(size_t)oy * c.w8 + ox], min_t = av1c_max(3, bl - 2);
  if (c.fuzz_seed) {
    uint32_t h = ik_hash(c.fuzz_seed, c.frame_index);
    h = ik_hash(h, (uint32_t)(oy * 4096 + ox) ^ 0x5A5Au);
    return bl - (int)(h % (uint32_t)(bl - min_t + 1));
  }
  if (c.tx_select == 2) return min_t;
  return c.tx_select == 1 && bl > 3 ? 0 : bl;
}

// 0: the block covering unit (ux, uy) does not consider the transform block
// of side 1 << t that starts there; 1: it uses it; 2: it is one of the sizes
// the block chooses from by cost. The unit must be aligned to the size.
AV1C_HD int ik_tx_use(const InterCtx& c, int t, int ux, int uy) {
  const int bl = c.blk[(size_t)uy * c.w8 + ux];
  if (t > bl || t < av1c_max(3, bl - 2)) return 0;
  const int mask = (1 << (bl - 3)) - 1;
  const int fixed = ik_tx_fixed(c, ux & ~mask, uy & ~mask);
  return fixed == 0 ? 2 : (fixed == t);
}

// Forward column pass. Elements: sample columns x of the padded plane by unit
// rows uy.
AV1C_HD void ik_luma_fwd_col(const InterCtx& c, int x, int uy) {
  const int stride = c.stride[0], qx = av1c_min(x >> 3, c.w8 - 1);
  for (int t = 3; t <= 6; t++) {
    const int s = 1 << (t - 3);
    if (uy & (s - 1)) continue;
    const int ox = qx & ~(s - 1), j = x - ox * 8;
    if (j >= (1 << t) || !ik_tx_use(c, t, ox, uy)) continue;
    const size_t at = (size_t)uy * 8 * stride + ox * 8;
    const uint32_t sse =
        av1c_fwd_dct_col(c.src[0] + at, c.rec[0] + at, stride, c.ftmp[t - 3] + at, stride, t, j);
    if (t == 6) c.colsse[(size_t)uy * stride + x] = sse;
  }
}

// Forward row pass, which also leaves the cost terms of the row for blocks
// that choose by cost. Elements: unit columns ux by sample rows y of the
// padded plane.
AV1C_HD void ik_luma_fwd_row(const InterCtx& c, int ux, int y) {
  const int stride = c.stride[0], qy = av1c_min(y >> 3, c.h8 - 1);
  const IkQ q = ik_q(c, ux, qy);
  for (int t = 3; t <= 6; t++) {
    const int s = 1 << (t - 3);
    if (ux & (s - 1)) continue;
    const int oy = qy & ~(s - 1), i = y - oy * 8;
    const int use = ik_tx_use(c, t, ux, oy);
    if (i >= av1c_min(1 << t, 32) || !use) continue;
    const size_t at = (size_t)oy * 8 * stride + ux * 8;
    av1c_fwd_dct_row(c.ftmp[t - 3] + at, stride, c.fw[t - 3] + at, stride, t, i);
    if (use == 2)
      ik_cost_row(c, q, c.fw[t - 3] + at + (size_t)i * stride, t, i,
                  c.ftmp[t - 3] + at + (size_t)i * stride);
  }
}

// Cost of the transform block of side 1 << t that starts at unit (ux, uy),
// for blocks that choose by cost.
AV1C_HD void ik_tx_cost(const InterCtx& c, int t, int ux, int uy) {
  const int s = 1 << (t - 3), stride = c.stride[0];
  if (((ux | uy) & (s - 1)) || ik_tx_use(c, t, ux, uy) != 2) return;
  uint64_t sse = 0;
  if (t == 6)
    for (int j = 0; j < 64; j++) sse += c.colsse[(size_t)uy * stride + ux * 8 + j];
  c.txcost[((size_t)uy * c.w8 + ux) * 4 + (t - 3)] =
      ik_cost_sum(c, ik_q(c, ux, uy), c.ftmp[t - 3] + (size_t)uy * 8 * stride + ux * 8, stride, t, sse);
}

// Chooses the luma transform size of the block whose first unit is (ux, uy);
// other units are ignored.
AV1C_HD void ik_tx_decide(const InterCtx& c, int ux, int uy) {
  if (!ik_is_origin(c, ux, uy)) return;
  const int bl = c.blk[(size_t)uy * c.w8 + ux], n8 = 1 << (bl - 3);
  const int ex = av1c_min(ux + n8, c.w8), ey = av1c_min(uy + n8, c.h8);
  int t = ik_tx_fixed(c, ux, uy);
  if (t == 0) {
    int64_t best = 0;
    for (int cand = bl; cand >= bl - 2 && cand >= 3; cand--) {
      int64_t cost = ik_lam(ik_q(c, ux, uy), c.rd_lambda) * (cand == bl ? 2 : 10);  // split flags
      const int s = 1 << (cand - 3);
      for (int v = uy; v < ey; v += s)
        for (int u = ux; u < ex; u += s) cost += c.txcost[((size_t)v * c.w8 + u) * 4 + (cand - 3)];
      if (cand == bl || cost < best) {
        best = cost;
        t = cand;
      }
    }
  }
  for (int v = uy; v < ey; v++)
    for (int u = ux; u < ex; u++) c.tx[(size_t)v * c.w8 + u] = (uint8_t)t;
}

// Quantizes one row of a transform block. Elements as ik_luma_fwd_row.
AV1C_HD void ik_luma_quant_row(const InterCtx& c, int ux, int y) {
  const int stride = c.stride[0], qy = av1c_min(y >> 3, c.h8 - 1);
  const int t = c.tx[(size_t)qy * c.w8 + ux], s = 1 << (t - 3);
  if (ux & (s - 1)) return;
  const int oy = qy & ~(s - 1), i = y - oy * 8;
  if (i >= av1c_min(1 << t, 32)) return;
  const size_t at = (size_t)y * stride + ux * 8;
  const IkQ q = ik_q(c, ux, qy);
  const uint16_t* iscan = ik_type_iscan(c, t, ik_luma_type(c, (size_t)oy * c.w8 + ux));
  if (c.rdz_lambda)
    ik_quant_row_rd(c, q, c.fw[t - 3] + at, c.coef[0] + at, t, i, c.ftmp[t - 3] + at, iscan);
  else
    c.ftmp[t - 3][at] = ik_quant_row(c, q, c.fw[t - 3] + at, c.coef[0] + at, t, i, iscan);
}

// End of block position of the transform block that starts at unit (ux, uy),
// if one does.
AV1C_HD void ik_luma_eob(const InterCtx& c, int ux, int uy) {
  const size_t u = (size_t)uy * c.w8 + ux;
  const int t = c.tx[u];
  if ((ux | uy) & ((1 << (t - 3)) - 1)) return;
  const int32_t* st = c.ftmp[t - 3] + (size_t)uy * 8 * c.stride[0] + ux * 8;
  c.eob[0][u] = (uint16_t)(c.rdz_lambda ? ik_rd_eob(c, ik_q(c, ux, uy), st, c.stride[0], t)
                                        : ik_eob_max(st, c.stride[0], t));
}
// Inverse row pass. Elements as ik_luma_fwd_row.
AV1C_HD void ik_luma_inv_row(const InterCtx& c, int ux, int y) {
  const int stride = c.stride[0], qy = av1c_min(y >> 3, c.h8 - 1);
  const int t = c.tx[(size_t)qy * c.w8 + ux], s = 1 << (t - 3);
  if (ux & (s - 1)) return;
  const int oy = qy & ~(s - 1), i = y - oy * 8;
  if (i >= (1 << t) || !c.eob[0][(size_t)oy * c.w8 + ux]) return;
  const size_t at = (size_t)oy * 8 * stride + ux * 8;
  av1c_inv_row(c.fw[t - 3] + at, stride, c.ftmp[t - 3] + at, stride, t, i,
               ik_row_kind(c, ik_luma_type(c, (size_t)oy * c.w8 + ux)));
}

// Inverse column pass, which adds the residual to the prediction. Elements
// as ik_luma_fwd_col.
AV1C_HD void ik_luma_inv_col(const InterCtx& c, int x, int uy) {
  const int stride = c.stride[0], qx = av1c_min(x >> 3, c.w8 - 1);
  const int t = c.tx[(size_t)uy * c.w8 + qx], s = 1 << (t - 3);
  if (uy & (s - 1)) return;
  const int ox = qx & ~(s - 1), j = x - ox * 8;
  if (j >= (1 << t) || !c.eob[0][(size_t)uy * c.w8 + ox]) return;
  const size_t at = (size_t)uy * 8 * stride + ox * 8;
  const int type = ik_luma_type(c, (size_t)uy * c.w8 + ox);
  av1c_inv_col_add(c.ftmp[t - 3] + at, stride, t, j, c.rec[0] + at, stride, ik_col_kind(c, type),
                   ik_row_kind(c, type));
}

// ---- chroma transform ---------------------------------------------------------------
//
// The chroma of a block is one transform block per plane, of half its side.
// A chroma unit is 4x4 samples.

// Elements: sample columns x of the padded chroma planes by unit rows uy.
AV1C_HD void ik_chroma_fwd_col(const InterCtx& c, int x, int uy) {
  const int qx = av1c_min(x >> 2, c.w8 - 1);
  const int bl = c.blk[(size_t)uy * c.w8 + qx], s = 1 << (bl - 3);
  if (uy & (s - 1)) return;
  const int ox = qx & ~(s - 1), j = x - ox * 4;
  if (j >= (1 << (bl - 1))) return;
  const int ck = ik_col_kind(c, ik_uv_type(c, (size_t)uy * c.w8 + ox, bl - 1));
  for (int pl = 1; pl < 3; pl++) {
    const size_t at = (size_t)uy * 4 * c.stride[pl] + ox * 4;
    av1c_fwd_col(c.src[pl] + at, c.rec[pl] + at, c.stride[pl], c.ctmp[pl - 1] + at, c.stride[pl],
                 bl - 1, j, ck);
  }
}

// Elements: unit columns ux by sample rows y of the padded chroma planes.
AV1C_HD void ik_chroma_fwd_row(const InterCtx& c, int ux, int y) {
  const int qy = av1c_min(y >> 2, c.h8 - 1);
  const int bl = c.blk[(size_t)qy * c.w8 + ux], s = 1 << (bl - 3);
  if (ux & (s - 1)) return;
  const int oy = qy & ~(s - 1), i = y - oy * 4;
  if (i >= (1 << (bl - 1))) return;
  const int rk = ik_row_kind(c, ik_uv_type(c, (size_t)oy * c.w8 + ux, bl - 1));
  for (int pl = 1; pl < 3; pl++) {
    const size_t at = (size_t)oy * 4 * c.stride[pl] + ux * 4;
    av1c_fwd_row(c.ctmp[pl - 1] + at, c.stride[pl], c.cw[pl - 1] + at, c.stride[pl], bl - 1, i, rk);
  }
}

// Quantizes one row of a transform block. Elements as ik_chroma_fwd_row.
AV1C_HD void ik_chroma_quant_row(const InterCtx& c, int ux, int y) {
  const int qy = av1c_min(y >> 2, c.h8 - 1);
  const int bl = c.blk[(size_t)qy * c.w8 + ux], s = 1 << (bl - 3);
  if (ux & (s - 1)) return;
  const int oy = qy & ~(s - 1), i = y - oy * 4;
  if (i >= (1 << (bl - 1))) return;
  const IkQ q = ik_q(c, ux, qy);
  const uint16_t* iscan = ik_type_iscan(c, bl - 1, ik_uv_type(c, (size_t)oy * c.w8 + ux, bl - 1));
  for (int pl = 1; pl < 3; pl++) {
    const size_t at = (size_t)y * c.stride[pl] + ux * 4;
    if (c.rdz_lambda)
      ik_quant_row_rd(c, q, c.cw[pl - 1] + at, c.coef[pl] + at, bl - 1, i, c.ctmp[pl - 1] + at, iscan);
    else
      c.ctmp[pl - 1][at] = ik_quant_row(c, q, c.cw[pl - 1] + at, c.coef[pl] + at, bl - 1, i, iscan);
  }
}

// End of block positions of the chroma of the block whose first unit is
// (ux, uy); other units are ignored.
AV1C_HD void ik_chroma_eob(const InterCtx& c, int ux, int uy) {
  if (!ik_is_origin(c, ux, uy)) return;
  const size_t u = (size_t)uy * c.w8 + ux;
  for (int pl = 1; pl < 3; pl++) {
    const int32_t* st = c.ctmp[pl - 1] + (size_t)uy * 4 * c.stride[pl] + ux * 4;
    c.eob[pl][u] = (uint16_t)(c.rdz_lambda ? ik_rd_eob(c, ik_q(c, ux, uy), st, c.stride[pl], c.blk[u] - 1)
                                           : ik_eob_max(st, c.stride[pl], c.blk[u] - 1));
  }
}
// Elements as ik_chroma_fwd_row.
AV1C_HD void ik_chroma_inv_row(const InterCtx& c, int ux, int y) {
  const int qy = av1c_min(y >> 2, c.h8 - 1);
  const int bl = c.blk[(size_t)qy * c.w8 + ux], s = 1 << (bl - 3);
  if (ux & (s - 1)) return;
  const int oy = qy & ~(s - 1), i = y - oy * 4;
  if (i >= (1 << (bl - 1))) return;
  const int rk = ik_row_kind(c, ik_uv_type(c, (size_t)oy * c.w8 + ux, bl - 1));
  for (int pl = 1; pl < 3; pl++) {
    if (!c.eob[pl][(size_t)oy * c.w8 + ux]) continue;
    const size_t at = (size_t)oy * 4 * c.stride[pl] + ux * 4;
    av1c_inv_row(c.cw[pl - 1] + at, c.stride[pl], c.ctmp[pl - 1] + at, c.stride[pl], bl - 1, i, rk);
  }
}

// Elements as ik_chroma_fwd_col.
AV1C_HD void ik_chroma_inv_col(const InterCtx& c, int x, int uy) {
  const int qx = av1c_min(x >> 2, c.w8 - 1);
  const int bl = c.blk[(size_t)uy * c.w8 + qx], s = 1 << (bl - 3);
  if (uy & (s - 1)) return;
  const int ox = qx & ~(s - 1), j = x - ox * 4;
  if (j >= (1 << (bl - 1))) return;
  const int type = ik_uv_type(c, (size_t)uy * c.w8 + ox, bl - 1);
  for (int pl = 1; pl < 3; pl++) {
    if (!c.eob[pl][(size_t)uy * c.w8 + ox]) continue;
    const size_t at = (size_t)uy * 4 * c.stride[pl] + ox * 4;
    av1c_inv_col_add(c.ctmp[pl - 1] + at, c.stride[pl], bl - 1, j, c.rec[pl] + at, c.stride[pl],
                     ik_col_kind(c, type), ik_row_kind(c, type));
  }
}
// ---- deblocking ---------------------------------------------------------------------

// Transform size the deblocking filter sees in the block whose first unit is
// (ux, uy); other units are ignored. A block without residual is coded as
// skipped, and then only its outline is filtered.
AV1C_HD void ik_lf_map(const InterCtx& c, int ux, int uy) {
  if (!ik_is_origin(c, ux, uy)) return;
  const size_t u = (size_t)uy * c.w8 + ux;
  const int bl = c.blk[u], n8 = 1 << (bl - 3), t = c.tx[u], s = 1 << (t - 3);
  const int ex = av1c_min(ux + n8, c.w8), ey = av1c_min(uy + n8, c.h8);
  int any = c.eob[1][u] | c.eob[2][u];
  for (int v = uy; v < ey; v += s)
    for (int x = ux; x < ex; x += s) any |= c.eob[0][(size_t)v * c.w8 + x];
  const uint8_t luma = lf_sizes(any ? t : bl, any ? t : bl), chroma = lf_sizes(av1c_min(bl - 1, 5), av1c_min(bl - 1, 5));
  for (int v = uy; v < ey; v++)
    for (int x = ux; x < ex; x++) {
      c.lft[(size_t)v * c.w8 + x] = luma;
      c.lfc[(size_t)v * c.w8 + x] = chroma;
    }
}

// Filters the edges on the left (pass 0) or top (pass 1) side of a unit.
AV1C_HD void ik_lf_edge(const InterCtx& c, int pass, int ux, int uy) {
  LoopFilter f;
  for (int pl = 0; pl < 3; pl++) {
    f.plane[pl] = c.rec[pl];
    f.stride[pl] = c.stride[pl];
  }
  f.width = c.width;
  f.height = c.height;
  f.w8 = c.w8;
  f.h8 = c.h8;
  f.tx = c.lft;
  f.ctx = c.lfc;
  for (int i = 0; i < 4; i++) f.lim[i] = c.lf[i];
  lf_unit(f, pass, ux, uy);
}

}  // namespace av1c
#include "cdef_kernels.h"
namespace av1c {

// ---- the steps of a frame ---------------------------------------------------------

struct IkDownsample {
  int k;
  AV1C_HD void operator()(const InterCtx& c, int x, int y) const {
    const IkLevel& A = c.lv[k - 1];
    const IkLevel& B = c.lv[k];
    const size_t at = (size_t)y * B.stride + x;
    const_cast<uint8_t*>(B.cur)[at] = ik_downsample(A.cur, A.stride, A.w, A.h, x, y);
    const_cast<uint8_t*>(B.ref)[at] = ik_downsample(A.ref, A.stride, A.w, A.h, x, y);
    if (c.search2)
      const_cast<uint8_t*>(c.lv2ref[k])[at] = ik_downsample(c.lv2ref[k - 1], A.stride, A.w, A.h, x, y);
  }
};
#define IK_STEP(name, call)                                               \
  struct name {                                                           \
    AV1C_HD void operator()(const InterCtx& c, int x, int y) const { call; } \
  }
#define IK_STEP1(name, arg, call)                                         \
  struct name {                                                           \
    int arg;                                                              \
    AV1C_HD void operator()(const InterCtx& c, int x, int y) const { call; } \
  }
IK_STEP1(IkSearchTopCand, r, ik_search_top_cand(c, r, x, y));
IK_STEP1(IkSearchTopPick, r, ik_search_top_pick(c, r, x, y));
IK_STEP1(IkWideCand, r, ik_wide_cand(c, r, x, y));
IK_STEP1(IkWidePick, r, ik_wide_pick(c, r, x, y));
// Vectors of the 8x8 blocks of the frame into reference r: copy i of c.field,
// or those of level 0.
AV1C_HD int16_t* ik_vectors(const InterCtx& c, int r, int i) {
  return i < 0 ? ik_lv(c, 0, r).mv : c.field[i];
}
struct IkSearch {
  int r, k, to;  // reference; level; where the vectors go when it is level 0 (see ik_vectors)
  AV1C_HD void operator()(const InterCtx& c, int x, int y) const {
    ik_search(c, r, k, x, y, k ? ik_lv(c, k, r).mv : ik_vectors(c, r, to));
  }
};
struct IkSpreadSearch {
  int r, from, to;  // see ik_vectors
  AV1C_HD void operator()(const InterCtx& c, int x, int y) const {
    ik_spread_search(c, r, x, y, ik_vectors(c, r, from), ik_vectors(c, r, to));
  }
};
// Keeps the vector of unit (x, y) in copy i of c.field.
struct IkSnapshot {
  int i;
  AV1C_HD void operator()(const InterCtx& c, int x, int y) const {
    const size_t u = (size_t)y * c.w8 + x;
    c.field[i][u * 2] = c.mv[u * 2];
    c.field[i][u * 2 + 1] = c.mv[u * 2 + 1];
    if (c.refs > 1) c.fref[i][u] = c.refi[u];
    if (c.comp) {
      c.field2[i][u * 2] = c.mv2[u * 2];
      c.field2[i][u * 2 + 1] = c.mv2[u * 2 + 1];
    }
  }
};
IK_STEP(IkMerge0, ik_merge0(c, x, y));
IK_STEP1(IkMergeBegin, k, ik_merge_begin(c, k, x, y));
IK_STEP1(IkMergePiece1, k, ik_merge_piece1(c, k, x, y));
IK_STEP1(IkMergePick, k, ik_merge_pick(c, k, x, y));
IK_STEP1(IkMergePiece2, k, ik_merge_piece2(c, k, x, y));
IK_STEP1(IkMergeReduce, k, ik_merge_reduce(c, k, x, y));
IK_STEP1(IkMergePiece3, k, ik_merge_piece3(c, k, x, y));
IK_STEP1(IkMergeDecide, k, ik_merge_decide(c, k, x, y));
IK_STEP(IkResolve, ik_resolve(c, x, y));
IK_STEP1(IkRefinePiece, step, ik_refine_piece(c, x, y, step));
IK_STEP1(IkRefineReduce, step, ik_refine_reduce(c, x, y, step));
IK_STEP(IkSpread, ik_spread(c, x, y));
IK_STEP(IkCompPiece, ik_comp_piece(c, x, y));
IK_STEP(IkCompReduce, ik_comp_reduce(c, x, y));
struct IkSharePiece {
  int pass, first, comp;
  AV1C_HD void operator()(const InterCtx& c, int x, int y) const {
    ik_share_piece(c, x, y, pass, first != 0, comp != 0);
  }
};
struct IkShareReduce {
  int pass, first, comp;
  AV1C_HD void operator()(const InterCtx& c, int x, int y) const {
    ik_share_reduce(c, x, y, pass, first != 0, comp != 0);
  }
};
IK_STEP(IkPredict, ik_predict_unit(c, x, y));
struct IkMfClear {
  AV1C_HD void operator()(const InterCtx& c, int x, int y) const { c.mf_key[(size_t)y * c.w8 + x] = 0; }
};
IK_STEP1(IkMfProject, s, ik_mf_project(c, s, x, y));
IK_STEP(IkMfResolve, ik_mf_resolve(c, x, y));
IK_STEP(IkMfSave, ik_mf_save(c, x, y));
IK_STEP(IkLumaFwdCol, ik_luma_fwd_col(c, x, y));
IK_STEP(IkLumaFwdRow, ik_luma_fwd_row(c, x, y));
IK_STEP(IkTxCost, ik_tx_cost(c, 3 + (x & 3), x >> 2, y));
IK_STEP(IkTxDecide, ik_tx_decide(c, x, y));
IK_STEP(IkLumaQuantRow, ik_luma_quant_row(c, x, y));
IK_STEP(IkLumaEob, ik_luma_eob(c, x, y));
IK_STEP(IkLumaInvRow, ik_luma_inv_row(c, x, y));
IK_STEP(IkLumaInvCol, ik_luma_inv_col(c, x, y));
IK_STEP(IkChromaFwdCol, ik_chroma_fwd_col(c, x, y));
IK_STEP(IkChromaFwdRow, ik_chroma_fwd_row(c, x, y));
IK_STEP(IkChromaQuantRow, ik_chroma_quant_row(c, x, y));
IK_STEP(IkChromaEob, ik_chroma_eob(c, x, y));
IK_STEP(IkChromaInvRow, ik_chroma_inv_row(c, x, y));
IK_STEP(IkChromaInvCol, ik_chroma_inv_col(c, x, y));
// Transform types
IK_STEP(IkTxtPick, ik_txt_pick(c, x, y));
IK_STEP1(IkTxtCol, k, ik_txt_col(c, k, x, y));
IK_STEP(IkTxtRow, ik_txt_row(c, x, y));
IK_STEP(IkTxtDecide, ik_txt_decide(c, x, y));
IK_STEP(IkTxtFwd, ik_txt_fwd(c, x, y));
IK_STEP(IkLfMap, ik_lf_map(c, x, y));
IK_STEP1(IkLfEdge, pass, ik_lf_edge(c, pass, x, y));
// CDEF
IK_STEP(IkCdefMap, ik_cdef_map(c, x, y));
IK_STEP(IkCdefMeasure, ik_cdef_measure(c, x, y));
IK_STEP(IkCdefPick, ik_cdef_pick(c, x, y));
IK_STEP(IkCdefApply, ik_cdef_apply(c, x, y));
#undef IK_STEP
#undef IK_STEP1

enum {
  IK_PHASE_PYRAMID, IK_PHASE_SEARCH, IK_PHASE_MERGE, IK_PHASE_REFINE, IK_PHASE_SHARE,
  IK_PHASE_RESIDUAL, IK_PHASE_DEBLOCK, IK_PHASE_CDEF,
  IK_PHASE_INTRA,  // intra blocks in inter frames; runs between the residual and deblocking
  IK_PHASE_LR,     // loop restoration, after CDEF
  IK_PHASES
};

// A step as part of a group of steps that the drivers may run cell by cell: the
// frame is cut into cells (superblocks, or the blocks of a pyramid level), a
// cell holds ew x eh elements of the step, and an element only reads what
// the steps of the group before it wrote in its own cell, or what was there
// before the group. So a driver may also finish a cell before it starts the
// next one, and the CUDA driver runs a group as one kernel with a block of
// threads per cell. w x h are the elements of the frame; a part with w = 0
// does nothing.
template <class Step>
struct IkPart {
  Step step;
  int ew, eh, w, h;
};
template <class Step>
AV1C_HD IkPart<Step> ik_part(Step step, int ew, int eh, int w, int h) {
  IkPart<Step> p;
  p.step = step;
  p.ew = ew;
  p.eh = eh;
  p.w = w;
  p.h = h;
  return p;
}

}  // namespace av1c
#include "intra_kernels.h"
#include "lr_kernels.h"
#include "interp_kernels.h"
namespace av1c {

// Runs the steps of a frame in order. run(step, w, h) must call
// step(c, x, y) for every x < w and y < h, in any order or in parallel;
// run.group(threads, cx, cy, parts...) does that for each part in turn, or
// cell by cell for the cx x cy cells (threads is how many elements of a cell
// are worth running at once); run.phase(i) marks the end of a set of steps.
// Without `decide` the block sizes and vectors in c are kept.
//
// The frame is in two halves. The first leaves the blocks, their levels and
// the reconstruction before the loop filters; ik_frame_filters is the rest.
// With `hold` ik_frame stops between them, so that the caller can change
// blocks (the encoder's decisions by rate and distortion) before it runs the
// filters itself, with `given` set: the blocks are then the caller's own, of
// kinds the steps before know nothing of, and all the filters get of them is
// what the caller has put in c.lft, c.lfc, c.cdef_skip, c.mf_save_ref and
// c.mf_save_mv.
template <class Run>
void ik_frame_filters(const InterCtx& c, Run& run, bool given) {
  const int sx = c.pw8 >> 3, sy = c.ph8 >> 3;  // superblocks
  const int w8 = c.w8, h8 = c.h8;
  if (c.mf_on && !given) run(IkMfSave{}, w8, h8);  // the blocks and their vectors are final
  if (c.lf[0].level | c.lf[1].level) {
    // All vertical edges, then all horizontal ones: an edge changes samples
    // of the units on both sides of it.
    run(IkLfEdge{0}, w8, h8);
    run(IkLfEdge{1}, w8, h8);
  }
  run.phase(IK_PHASE_DEBLOCK);
  if (c.cdef_on) {
    // The filter of a unit reads the deblocked samples around it and writes
    // another frame. With several strength sets every superblock first takes
    // the one that leaves the smallest error.
    if (!given) run(IkCdefMap{}, w8, h8);
    if (c.cdef_bits) {
      run(IkCdefMeasure{}, (w8 + 1) / 2, h8);
      run(IkCdefPick{}, sx, sy);
    }
    run(IkCdefApply{}, w8, h8);
  }
  run.phase(IK_PHASE_CDEF);
  if (c.lr_on) {
    ik_lr_frame(c, run);
    run.phase(IK_PHASE_LR);
  }
}

template <class Run>
void ik_frame(const InterCtx& c, int share_passes, bool decide, Run& run, bool hold = false) {
  const int lw = c.pw8 * 8, lh = c.ph8 * 8;    // padded luma plane; chroma is half
  const int sx = c.pw8 >> 3, sy = c.ph8 >> 3;  // superblocks
  const int w8 = c.w8, h8 = c.h8;
  if (c.mf_on) {
    // The motion field: every vector the references kept marks where it
    // lands, then every unit takes the vector whose mark it has.
    run(IkMfClear{}, w8, h8);
    for (int s = 0; s < c.mf_n; s++) run(IkMfProject{s}, w8, h8);
    run(IkMfResolve{}, w8, h8);
  }
  if (decide) {
    // A sample of a level is the mean of four of the level below it, which
    // are in the same superblock.
    auto level = [&](int k) {
      return ik_part(IkDownsample{k}, 64 >> k, 64 >> k, k < c.nlev ? c.lv[k].w : 0, k < c.nlev ? c.lv[k].h : 0);
    };
    run.group(256, sx, sy, level(1), level(2), level(3), level(4));
    run.phase(IK_PHASE_PYRAMID);
    // A block of the top level and the four blocks of the wide search under it.
    const IkLevel& top = c.lv[c.nlev - 1];
    const IkLevel& below = c.lv[c.nlev - 2];
    const int W = 2 * c.top_range + 1, V = 2 * c.wide_range + 1;
    const bool wide = c.wide_range > 0;
    for (int r = 0; r <= c.search2; r++) {  // the search into each reference in turn
      run.group(256, top.nbx, top.nby, ik_part(IkSearchTopCand{r}, W, W, top.nbx * W, top.nby * W),
                ik_part(IkSearchTopPick{r}, 1, 1, top.nbx, top.nby),
                ik_part(IkWideCand{r}, 2 * V, 2, wide ? below.nbx * V : 0, below.nby),
                ik_part(IkWidePick{r}, 2, 2, wide ? below.nbx : 0, below.nby));
      // The levels below read the vectors of the blocks around the one above,
      // and a spreading pass those of blocks further away: a step each.
      const int to = c.spread_passes > 0 ? 0 : -1;
      for (int k = c.nlev - (wide ? 3 : 2); k >= 0; k--)
        run(IkSearch{r, k, to}, c.lv[k].nbx, c.lv[k].nby);
      for (int pass = 0; pass < c.spread_passes; pass++)
        run(IkSpreadSearch{r, pass & 1, pass == c.spread_passes - 1 ? -1 : (pass + 1) & 1},
            c.lv[0].nbx, c.lv[0].nby);
    }
    run.phase(IK_PHASE_SEARCH);
    // The block size decision of a superblock.
#define IK_MERGE(k)                                                        \
  ik_part(IkMergeBegin{k}, 8 >> k, 8 >> k, c.nbx[k], c.nby[k]),            \
      ik_part(IkMergePiece1{k}, 8, 8, w8, h8),                             \
      ik_part(IkMergePick{k}, 8 >> k, 8 >> k, c.nbx[k], c.nby[k]),         \
      ik_part(IkMergePiece2{k}, 8, 8, w8, h8),                             \
      ik_part(IkMergeReduce{k}, 8 >> k, 8 >> k, c.nbx[k], c.nby[k]),       \
      ik_part(IkMergePiece3{k}, 8, 8, c.rd_decide & IK_RD_MERGE ? w8 : 0, h8), \
      ik_part(IkMergeDecide{k}, 8 >> k, 8 >> k, c.rd_decide & IK_RD_MERGE ? c.nbx[k] : 0, c.nby[k])
    run.group(64, sx, sy, ik_part(IkMerge0{}, 8, 8, c.nbx[0], c.nby[0]), IK_MERGE(1), IK_MERGE(2),
              IK_MERGE(3), ik_part(IkResolve{}, 8, 8, w8, h8));
#undef IK_MERGE
    run.phase(IK_PHASE_MERGE);
    run.group(64, sx, sy, ik_part(IkRefinePiece{4}, 8, 8, w8, h8),
              ik_part(IkRefineReduce{4}, 8, 8, w8, h8), ik_part(IkRefinePiece{2}, 8, 8, w8, h8),
              ik_part(IkRefineReduce{2}, 8, 8, w8, h8),
              ik_part(IkRefinePiece{1}, 8, 8, c.hp ? w8 : 0, h8),  // 1/8 sample
              ik_part(IkRefineReduce{1}, 8, 8, c.hp ? w8 : 0, h8), ik_part(IkSpread{}, 8, 8, w8, h8),
              ik_part(IkSnapshot{0}, 8, 8, share_passes > 0 ? w8 : 0, h8));
    run.phase(IK_PHASE_REFINE);
    // A sharing pass reads the vectors other superblocks had before it.
    for (int pass = 0; pass < share_passes; pass++)
      run.group(64, sx, sy, ik_part(IkSharePiece{pass, pass == 0, 0}, 8, 8, w8, h8),
                ik_part(IkShareReduce{pass, pass == 0, 0}, 8, 8, w8, h8),
                ik_part(IkSpread{}, 8, 8, w8, h8),
                ik_part(IkSnapshot{(pass + 1) % 3}, 8, 8, pass + 1 < share_passes ? w8 : 0, h8));
    // Compound blocks: a block reads the references and its own vector. Then
    // the blocks share again, now also the vector pairs of compound blocks.
    if (c.comp) {
      run.group(64, sx, sy, ik_part(IkCompPiece{}, 8, 8, w8, h8), ik_part(IkCompReduce{}, 8, 8, w8, h8),
                ik_part(IkSpread{}, 8, 8, w8, h8),
                ik_part(IkSnapshot{share_passes % 3}, 8, 8, c.comp_share > 0 ? w8 : 0, h8));
      for (int i = 0; i < c.comp_share; i++) {
        const int pass = share_passes + i;
        run.group(64, sx, sy, ik_part(IkSharePiece{pass, i == 0, 1}, 8, 8, w8, h8),
                  ik_part(IkShareReduce{pass, i == 0, 1}, 8, 8, w8, h8),
                  ik_part(IkSpread{}, 8, 8, w8, h8),
                  ik_part(IkSnapshot{(pass + 1) % 3}, 8, 8, i + 1 < c.comp_share ? w8 : 0, h8));
      }
    }
    run.phase(IK_PHASE_SHARE);
  }
  ik_filt_frame_steps(c, run);  // interpolation filters, when the frame chooses them
  // Prediction and residual of a superblock: a transform block is inside a
  // block, and a block inside a superblock. With transform types, the type of
  // each luma transform block follows its size (txtype_kernels.h).
  const int txt = c.txt ? 1 : 0, txt_search = c.txt && !c.tx_type_fuzz && c.tx_types > 0 ? 1 : 0;
  run.group(256, sx, sy, ik_part(IkPredict{}, 8, 8, c.pw8, c.ph8),
            ik_part(IkLumaFwdCol{}, 64, 8, lw, h8), ik_part(IkLumaFwdRow{}, 8, 64, w8, lh),
            ik_part(IkTxCost{}, 32, 8, w8 * 4, h8), ik_part(IkTxDecide{}, 8, 8, w8, h8),
            ik_part(IkTxtPick{}, 8, 8, txt * w8, h8), ik_part(IkTxtCol{TX_1D_DCT}, 64, 8, txt * lw, h8),
            ik_part(IkTxtCol{TX_1D_ADST}, 64, 8, txt * lw, h8), ik_part(IkTxtCol{TX_1D_FLIPADST}, 64, 8, txt * lw, h8),
            ik_part(IkTxtCol{TX_1D_IDTX}, 64, 8, txt * lw, h8),
            ik_part(IkTxtRow{}, 8, 64, txt_search * w8, lh), ik_part(IkTxtDecide{}, 8, 8, txt_search * w8, h8),
            ik_part(IkTxtFwd{}, 8, 64, txt * w8, lh),
            ik_part(IkLumaQuantRow{}, 8, 64, w8, lh), ik_part(IkLumaEob{}, 8, 8, w8, h8),
            ik_part(IkLumaInvRow{}, 8, 64, w8, lh), ik_part(IkLumaInvCol{}, 64, 8, lw, h8),
            ik_part(IkChromaFwdCol{}, 32, 8, lw / 2, h8), ik_part(IkChromaFwdRow{}, 8, 32, w8, lh / 2),
            ik_part(IkChromaQuantRow{}, 8, 32, w8, lh / 2), ik_part(IkChromaEob{}, 8, 8, w8, h8),
            ik_part(IkChromaInvRow{}, 8, 32, w8, lh / 2), ik_part(IkChromaInvCol{}, 32, 8, lw / 2, h8),
            ik_part(IkLfMap{}, 8, 8, c.lf[0].level | c.lf[1].level ? w8 : 0, h8));
  run.phase(IK_PHASE_RESIDUAL);
  if (c.intra) ik_intra_frame(c, decide, run);
  if (!hold) ik_frame_filters(c, run, false);
}

}  // namespace av1c