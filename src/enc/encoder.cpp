#include "encoder.h"

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>

#include "../av1/cdf.h"
#include "../av1/entropy.h"
#include "../av1/intra.h"
#include "../av1/inter_avx2.h"
#include "../av1/intra_avx2.h"
#include "../av1/quant.h"
#include "../av1/txfm.h"
#include "../av1/txfm_avx2.h"
#include "common.h"
#include "inter_cpu.h"
#include "inter_kernels.h"
#include "lookahead.h"

namespace av1c {

#if defined(AV1C_CHECK_TXFM_RANGE)
long long g_txfm_range_violations = 0;
#endif

namespace {

// Diagnostic (AV1C_ENTROPY=1): compares the bits spent with adaptive CDFs
// against the bits of the best static distribution per context.
struct EntropyProbe {
  struct Ctx {
    int count[16] = {0};
    double bits = 0;
  };
  std::unordered_map<const uint16_t*, Ctx> ctx;
  const uint16_t* coef_begin = nullptr;
  const uint16_t* coef_end = nullptr;
  static void hook(void* self, int s, const uint16_t* icdf, int n) {
    Ctx& c = ((EntropyProbe*)self)->ctx[icdf];
    c.count[s]++;
    const int p = (s > 0 ? icdf[s - 1] : 32768) - icdf[s];
    c.bits += 15.0 - std::log2((double)(p > 0 ? p : 1));
  }
  void report(int frame) const {
    double actual[2] = {0, 0}, ideal[2] = {0, 0};
    int contexts[2] = {0, 0}, symbols[2] = {0, 0};
    for (const auto& kv : ctx) {
      const int g = kv.first >= coef_begin && kv.first < coef_end;
      int total = 0;
      for (int c : kv.second.count) total += c;
      for (int c : kv.second.count)
        if (c) ideal[g] -= c * std::log2((double)c / total);
      actual[g] += kv.second.bits;
      contexts[g]++;
      symbols[g] += total;
    }
    fprintf(stderr, "entropy frame %d: mode actual %.0f ideal %.0f (%d ctx, %d sym) | coef actual %.0f ideal %.0f (%d ctx, %d sym)\n",
            frame, actual[0], ideal[0], contexts[0], symbols[0], actual[1], ideal[1], contexts[1], symbols[1]);
  }
};

// The motion vector candidate list of a block and the contexts derived with
// it (find_mv_stack, section 7.10.2).
struct MvStack {
  int num = 0;
  int16_t mv[MAX_REF_MV_STACK_SIZE + 1][2];
  int16_t mv2[MAX_REF_MV_STACK_SIZE + 1][2];  // compound blocks: into the second reference
  int weight[MAX_REF_MV_STACK_SIZE + 1];
  int new_ctx = 0, ref_ctx = 0, zero_ctx = 0;
  uint8_t drl_ctx[MAX_REF_MV_STACK_SIZE];
};

uint32_t mix32(uint32_t h, uint32_t v) {
  h ^= v + 0x9E3779B9u + (h << 6) + (h >> 2);
  h ^= h >> 16;
  h *= 0x7FEB352Du;
  h ^= h >> 15;
  h *= 0x846CA68Bu;
  h ^= h >> 16;
  return h;
}

int msb(unsigned v) {
  int n = 0;
  while (v >>= 1) n++;
  return n;
}

// Cost in bits of coding symbol s with the given inverse CDF.
float symbol_bits(const uint16_t* icdf, int s) {
  const int p = (s > 0 ? icdf[s - 1] : 32768) - icdf[s];
  return 15.0f - std::log2((float)(p > 0 ? p : 1));
}

struct IntraChoice {
  int mode;
  int angle;   // AngleDeltaY / AngleDeltaUV
  int fi = 0;  // luma with DC_PRED: 0, or filter_intra_mode + 1 (use_filter_intra)
};

// The mode that stands for a luma block where its transform type is concerned
// (Filter_Intra_Mode_To_Intra_Dir for a block with use_filter_intra).
static int intra_dir(const IntraChoice& m) {
  static const uint8_t dir[5] = {DC_PRED, V_PRED, H_PRED, D157_PRED, DC_PRED};
  return m.fi ? dir[m.fi - 1] : m.mode;
}

// The recursive intra prediction process (7.11.2.3) for a block of side
// 1 << n: 4x2 samples at a time, each from the seven around its corner.
static void filter_intra_predict(int fmode, int n, const uint8_t* above, const uint8_t* left, uint8_t* dst,
                                 int stride) {
  const int N = 1 << n;
  for (int y0 = 0; y0 < N; y0 += 2)
    for (int x0 = 0; x0 < N; x0 += 4) {
      int p[7];
      for (int i = 0; i < 5; i++) {
        if (y0 == 0) p[i] = above[x0 + i - 1];
        else if (x0 == 0 && i == 0) p[i] = left[y0 - 1];
        else p[i] = dst[(y0 - 1) * stride + x0 + i - 1];
      }
      for (int i = 5; i < 7; i++) p[i] = x0 == 0 ? left[y0 + i - 5] : dst[(y0 + i - 5) * stride + x0 - 1];
      for (int i1 = 0; i1 < 2; i1++)
        for (int j1 = 0; j1 < 4; j1++) {
          int pr = 0;
          for (int i = 0; i < 7; i++) pr += spec::Intra_Filter_Taps[fmode][(i1 << 2) + j1][i] * p[i];
          pr = pr >= 0 ? (pr + 8) >> 4 : -((-pr + 8) >> 4);
          dst[(y0 + i1) * stride + x0 + j1] = (uint8_t)av1c_clamp(pr, 0, 255);
        }
    }
}

#if defined(__SSE2__) || defined(_M_X64)
// The 8x8 case of satd_block.
uint32_t satd_8x8(const uint8_t* a, int as, const uint8_t* b, int bs) {
  __m128i r[8];
  const __m128i z = _mm_setzero_si128();
  for (int i = 0; i < 8; i++)
    r[i] = _mm_sub_epi16(_mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(a + i * as)), z),
                         _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(b + i * bs)), z));
  for (int pass = 0; pass < 2; pass++) {
    const __m128i a0 = _mm_add_epi16(r[0], r[1]), a1 = _mm_sub_epi16(r[0], r[1]);
    const __m128i a2 = _mm_add_epi16(r[2], r[3]), a3 = _mm_sub_epi16(r[2], r[3]);
    const __m128i a4 = _mm_add_epi16(r[4], r[5]), a5 = _mm_sub_epi16(r[4], r[5]);
    const __m128i a6 = _mm_add_epi16(r[6], r[7]), a7 = _mm_sub_epi16(r[6], r[7]);
    const __m128i b0 = _mm_add_epi16(a0, a2), b1 = _mm_add_epi16(a1, a3);
    const __m128i b2 = _mm_sub_epi16(a0, a2), b3 = _mm_sub_epi16(a1, a3);
    const __m128i b4 = _mm_add_epi16(a4, a6), b5 = _mm_add_epi16(a5, a7);
    const __m128i b6 = _mm_sub_epi16(a4, a6), b7 = _mm_sub_epi16(a5, a7);
    r[0] = _mm_add_epi16(b0, b4), r[1] = _mm_add_epi16(b1, b5);
    r[2] = _mm_add_epi16(b2, b6), r[3] = _mm_add_epi16(b3, b7);
    r[4] = _mm_sub_epi16(b0, b4), r[5] = _mm_sub_epi16(b1, b5);
    r[6] = _mm_sub_epi16(b2, b6), r[7] = _mm_sub_epi16(b3, b7);
    if (pass) break;
    // Transpose, so that the second pass works along the rows.
    const __m128i t0 = _mm_unpacklo_epi16(r[0], r[1]), t1 = _mm_unpackhi_epi16(r[0], r[1]);
    const __m128i t2 = _mm_unpacklo_epi16(r[2], r[3]), t3 = _mm_unpackhi_epi16(r[2], r[3]);
    const __m128i t4 = _mm_unpacklo_epi16(r[4], r[5]), t5 = _mm_unpackhi_epi16(r[4], r[5]);
    const __m128i t6 = _mm_unpacklo_epi16(r[6], r[7]), t7 = _mm_unpackhi_epi16(r[6], r[7]);
    const __m128i u0 = _mm_unpacklo_epi32(t0, t2), u1 = _mm_unpackhi_epi32(t0, t2);
    const __m128i u2 = _mm_unpacklo_epi32(t1, t3), u3 = _mm_unpackhi_epi32(t1, t3);
    const __m128i u4 = _mm_unpacklo_epi32(t4, t6), u5 = _mm_unpackhi_epi32(t4, t6);
    const __m128i u6 = _mm_unpacklo_epi32(t5, t7), u7 = _mm_unpackhi_epi32(t5, t7);
    r[0] = _mm_unpacklo_epi64(u0, u4), r[1] = _mm_unpackhi_epi64(u0, u4);
    r[2] = _mm_unpacklo_epi64(u1, u5), r[3] = _mm_unpackhi_epi64(u1, u5);
    r[4] = _mm_unpacklo_epi64(u2, u6), r[5] = _mm_unpackhi_epi64(u2, u6);
    r[6] = _mm_unpacklo_epi64(u3, u7), r[7] = _mm_unpackhi_epi64(u3, u7);
  }
  // The coefficients are at most 64 * 255 and fit 16 bits.
  __m128i sum = z;
  const __m128i one = _mm_set1_epi16(1);
  for (int i = 0; i < 8; i++)
    sum = _mm_add_epi32(sum, _mm_madd_epi16(_mm_max_epi16(r[i], _mm_sub_epi16(z, r[i])), one));
  sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
  sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
  return (uint32_t)_mm_cvtsi128_si32(sum) / 8;
}

// The 4x4 case.
uint32_t satd_4x4(const uint8_t* a, int as, const uint8_t* b, int bs) {
  __m128i r[4];
  const __m128i z = _mm_setzero_si128();
  for (int i = 0; i < 4; i++) {
    int32_t x, y;
    memcpy(&x, a + i * as, 4);
    memcpy(&y, b + i * bs, 4);
    r[i] = _mm_sub_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128(x), z), _mm_unpacklo_epi8(_mm_cvtsi32_si128(y), z));
  }
  for (int pass = 0; pass < 2; pass++) {
    const __m128i a0 = _mm_add_epi16(r[0], r[1]), a1 = _mm_sub_epi16(r[0], r[1]);
    const __m128i a2 = _mm_add_epi16(r[2], r[3]), a3 = _mm_sub_epi16(r[2], r[3]);
    r[0] = _mm_add_epi16(a0, a2), r[1] = _mm_add_epi16(a1, a3);
    r[2] = _mm_sub_epi16(a0, a2), r[3] = _mm_sub_epi16(a1, a3);
    if (pass) break;
    const __m128i t0 = _mm_unpacklo_epi16(r[0], r[1]), t1 = _mm_unpacklo_epi16(r[2], r[3]);
    const __m128i u0 = _mm_unpacklo_epi32(t0, t1), u1 = _mm_unpackhi_epi32(t0, t1);
    r[0] = u0, r[1] = _mm_srli_si128(u0, 8), r[2] = u1, r[3] = _mm_srli_si128(u1, 8);
  }
  const __m128i m0 = _mm_unpacklo_epi64(r[0], r[1]), m1 = _mm_unpacklo_epi64(r[2], r[3]);
  const __m128i one = _mm_set1_epi16(1);
  __m128i sum = _mm_add_epi32(_mm_madd_epi16(_mm_max_epi16(m0, _mm_sub_epi16(z, m0)), one),
                              _mm_madd_epi16(_mm_max_epi16(m1, _mm_sub_epi16(z, m1)), one));
  sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
  sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
  return (uint32_t)_mm_cvtsi128_si32(sum) / 4;
}
#endif

// Sum of the absolute Hadamard coefficients of the n x n (4 or 8) difference
// of two blocks, scaled like a SAD.
uint32_t satd_block(const uint8_t* a, int as, const uint8_t* b, int bs, int n) {
#if defined(__SSE2__) || defined(_M_X64)
  if (n == 8) return satd_8x8(a, as, b, bs);
  return satd_4x4(a, as, b, bs);
#else
  int32_t m[64];
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) m[i * n + j] = (int32_t)a[i * as + j] - (int32_t)b[i * bs + j];
  for (int pass = 0; pass < 2; pass++) {
    const int step = pass ? n : 1, line = pass ? 1 : n;
    for (int i = 0; i < n; i++) {
      int32_t* v = m + i * line;
      for (int len = 1; len < n; len <<= 1)
        for (int j = 0; j < n; j += len << 1)
          for (int k = j; k < j + len; k++) {
            const int32_t x = v[k * step], y = v[(k + len) * step];
            v[k * step] = x + y;
            v[(k + len) * step] = x - y;
          }
    }
  }
  uint32_t sum = 0;
  for (int i = 0; i < n * n; i++) sum += (uint32_t)av1c_abs(m[i]);
  return sum / (uint32_t)n;
#endif
}

// Edge samples of one plane; index 16 is edge sample 0, index 15 the corner.
struct IntraEdges {
  uint8_t above[INTRA_EDGE_MAX + 32];
  uint8_t left[INTRA_EDGE_MAX + 32];
};

}  // namespace

// Encodes one tile: makes the block decisions, reconstructs, and writes the
// tile's symbols.
struct TileEncoder {
  Encoder& e;
  const Frame& src;
  int mi_row_start, mi_row_end, mi_col_start, mi_col_end;
  bool inter = false;  // inter frame: decisions and residual come from e.inter_
  FrameStats stats;    // bit and block counts of this tile
  int dcq = 0, acq = 0;
  float lambda_sad = 0;
  TileCdfs cdf;
  SymbolEncoder ec;
  std::vector<uint8_t> above_level[3], above_dc[3], left_level[3], left_dc[3];

  uint8_t pred[64 * 64];
  int16_t resid[64 * 64];
  int32_t coef[32 * 32];
  int32_t tmp[64 * 64];
  int32_t dq[32 * 32];
  int32_t levels[3][32 * 32];
  IntraEdges edges[3];
  uint8_t block_decoded[3][18][18];
  // Levels already coded of the transform block write_coeffs is in, at most
  // 15 each, 64 to a row: the contexts read up to two positions beyond the
  // block, which are zero. All zero between two calls.
  uint8_t mag[34 * 64] = {};
  // Key frames by rate and distortion (see rd_partition).
  struct KeyChoice {
    IntraChoice y, uv;
    int ytx1;  // transform type of the luma block plus one; 0: the one that goes with its mode
    int cfl[2];  // with uv.mode UV_CFL_PRED: CflAlphaU and CflAlphaV
  };
  struct KeySnap {
    uint8_t y[64 * 64], u[32 * 32], v[32 * 32];
    uint8_t ctx[3][4][16];
    uint8_t mi[5][16 * 16];
    uint8_t decoded[3][18][18];
    bool cdef_pending, dq_pending;
    int cur_q;
    // Inter frames (ird): what else a block leaves for those after it.
    uint8_t mi8[7][16 * 16];
    int16_t mv[2][16 * 16 * 2];
    uint32_t stamp[16 * 16];
    // inter_rd: what the inter blocks of the square have in InterData, per
    // 8x8 unit (block and transform sizes, reference, filter, transform
    // type, OBMC; vectors; ends of blocks; SAD) and its levels, luma then chroma.
    uint8_t d8[8][64];
    int16_t dmv[2][128];
    uint16_t deob[3][64];
    uint32_t dsad[64];
    int16_t dcoef[64 * 64 + 2 * 32 * 32];
  };
  KeySnap snap_[2][4];          // before a block, and after it as one block; by block size
  KeySnap rsnap_[2][4];         // the same for half of a square (ird_rect), by the size of the square
  uint8_t requant_tmp_[2 * 64 * 64];      // tb_pred: the two halves of a residual
  uint8_t requant_pred_[3][64 * 64];      // requant_block: predictions, with stride 64
  int16_t cfl_ac_[32 * 32];    // cfl_luma: the luma of the block at the chroma positions, less its mean
  uint8_t requant_block_pred_[64 * 64];  // requant_sizes: the luma prediction of the block
  uint8_t rdoq_low_[2 * 32 * 32];  // tb_rdoq: the low levels, and the magnitudes in rows of the block
  bool plain_quant_ = false;   // code_tb quantizes with fixed rounding whatever intra_rdoq says (trials)
  int cfl_alpha_[2] = {0, 0};  // CflAlphaU and CflAlphaV of the chroma blocks code_tb predicts with UV_CFL_PRED
  int cfl_found_[2] = {0, 0};  // those search_mode found, when it returns UV_CFL_PRED
  uint8_t trial_rec_[64 * 64];  // the luma block of the best mode coded on trial, and its levels
  int32_t trial_lv_[32 * 32];
  // Inter frames whose intra blocks are decided here (EncoderConfig::intra_rd).
  bool ird = false;
  uint8_t sb_kind_[16 * 16];    // per 4x4 unit of the superblock: 1 an intra block decided here
  struct IrdMark {
    size_t at;   // symbols recorded before it
    int kind;    // 0: the restoration units of the superblock, 1: its CDEF strength set
    int r, c;
  };
  std::vector<IrdMark> ird_marks;
  // The decisions are made before the tile is coded, a superblock to a
  // thread (ird_decide_sb), by coders that only count; this is where they
  // leave them, per 4x4 unit of the tile.
  int ird_stride = 0;
  std::vector<uint8_t> ird_bl, ird_kind;
  std::vector<KeyChoice> ird_choice;
  // What a superblock leaves for the one below it and the one to its right:
  // the contexts of the coefficients along its bottom (per row of
  // superblocks, per plane, levels then DC signs, by column) and along its
  // right side, and the quantizer it leaves.
  struct IrdSide {
    uint8_t ctx[3][2][16];
    int cur_q;
  };
  int ird_sbw = 0;
  std::vector<uint8_t> ird_bottom;
  std::vector<IrdSide> ird_side;
  size_t ird_bottom_at(int row, int p, int k) const {
    return (((size_t)row * 3 + p) * 2 + k) * (size_t)(e.mi_cols_ + 32);
  }
  uint8_t sb_bl_[16 * 16];      // what was decided for the superblock: the block size and
  KeyChoice sb_choice_[16 * 16];  // the modes of the block every 4x4 unit is in
  bool replay_ = false;         // the superblock is coded as decided
  double key_lambda_ = 0;       // squared error that 1/256 bit is worth
  // CDEF
  int cdef_bits = 0;          // cdef_bits of the frame
  bool cdef_live = false;     // the frame is filtered, so the sets of superblocks matter
  bool cdef_pending = false;  // the superblock has not named its strength set yet
  // Quantizers of superblocks (read_delta_qindex).
  const uint8_t* sbq = nullptr;  // per superblock of the frame: its quantizer; null: that of the frame
  bool dq_pending = false;       // the superblock has not coded its quantizer yet
  int cur_q = 0;                 // CurrentQIndex
  int sb_q = 0;                  // the quantizer of the superblock
  // Loop restoration (read_lr): the units of the frame, or null when the
  // tiles code none, and the references of their coefficients.
  const LrFrame* lr = nullptr;
  int8_t lr_wref[3][2][3], lr_sref[3][2];  // RefLrWiener, RefSgrXqd
  // Key frames: the units are chosen after the frame is reconstructed, so
  // the tile first records its symbols and where each superblock starts,
  // then codes them with those of the units in between (lr_replay).
  bool lr_record = false;
  std::vector<SymbolEncoder::Rec> lr_log;
  std::vector<size_t> lr_marks;

  TileEncoder(Encoder& enc, const Frame& s, int r0, int r1, int c0, int c1)
      : e(enc), src(s), mi_row_start(r0), mi_row_end(r1), mi_col_start(c0), mi_col_end(c1) {}

  bool is_inside(int r, int c) const {
    return c >= mi_col_start && c < mi_col_end && r >= mi_row_start && r < mi_row_end;
  }
  uint8_t& mi(std::vector<uint8_t>& a, int r, int c) { return a[(size_t)r * e.mi_stride_ + c]; }

  uint32_t fuzz(int r, int c, int salt) const {
    uint32_t h = mix32(e.cfg_.fuzz_seed, (uint32_t)e.frame_index_);
    h = mix32(h, (uint32_t)r);
    h = mix32(h, (uint32_t)c);
    return mix32(h, (uint32_t)salt);
  }

  // The state a tile starts with.
  void start() {
    const int q = e.q_;
    const CdefParams cp = e.cdef_params(q, !inter);
    cdef_bits = cp.bits;
    cdef_live = cp.filters();
    set_q(q);
    sbq = e.sbq_;
    cur_q = q;
    if (inter && e.have_saved_cdfs_) {
      cdf = *e.saved_cdfs_;
      cdf.start_from_saved();
    } else {
      cdf.init(q);
    }
    ec.reset();
    lr_reset();
    for (int p = 0; p < 3; p++) {
      above_level[p].assign(e.mi_cols_ + 32, 0);
      above_dc[p].assign(e.mi_cols_ + 32, 0);
      left_level[p].assign(e.mi_rows_ + 32, 0);
      left_dc[p].assign(e.mi_rows_ + 32, 0);
    }
  }

  // Inter frames with intra_rd: decides the superblock at (r, c) for the
  // tile `out`, of which this coder is a copy that only counts. The
  // superblocks of a tile are decided by many coders at once, each after
  // the one to its left and the ones above it (Encoder::write_frame), from
  // which it takes its contexts. The CDFs are those the tile starts with.
  void ird_decide_start() {
    start();
    ec.set_dry(true);
    replay_ = false;
  }
  void ird_decide_sb(int r, int c, TileEncoder& out) {
    const int row = (r - mi_row_start) >> 4, col = (c - mi_col_start) >> 4;
    IrdSide& side = out.ird_side[(size_t)row * out.ird_sbw + col];
    for (int p = 0; p < 3; p++) {
      const int ss = p > 0, n = 16 >> ss;
      uint8_t* a[2] = {above_level[p].data() + (c >> ss), above_dc[p].data() + (c >> ss)};
      uint8_t* l[2] = {left_level[p].data() + (r >> ss), left_dc[p].data() + (r >> ss)};
      for (int k = 0; k < 2; k++) {
        if (row > 0) memcpy(a[k], out.ird_bottom.data() + out.ird_bottom_at(row - 1, p, k) + (c >> ss), n);
        else memset(a[k], 0, n);
        if (col > 0) memcpy(l[k], (&side)[-1].ctx[p][k], n);
        else memset(l[k], 0, n);
      }
    }
    // The quantizer of the superblock before it in its row; a row cannot
    // know where the row above it ends.
    cur_q = col > 0 ? (&side)[-1].cur_q : e.q_;
    clear_block_decoded(r, c);
    cdef_pending = true;
    if (sbq) {
      sb_q = sbq[(size_t)(r >> 4) * ((e.mi_cols_ + 15) >> 4) + (c >> 4)];
      set_q(sb_q);
      dq_pending = true;
    }
    if (e.cfg_.inter_rdoq > 0) requant_sb(r, c);
    ird_node(r, c, 6);
    for (int i = 0; i < 16; i++) {
      const size_t at = (size_t)(r - mi_row_start + i) * out.ird_stride + (c - mi_col_start);
      memcpy(&out.ird_bl[at], sb_bl_ + i * 16, 16);
      memcpy(&out.ird_kind[at], sb_kind_ + i * 16, 16);
      for (int j = 0; j < 16; j++) out.ird_choice[at + j] = sb_choice_[i * 16 + j];
    }
    for (int p = 0; p < 3; p++) {
      const int ss = p > 0, n = 16 >> ss;
      const uint8_t* a[2] = {above_level[p].data() + (c >> ss), above_dc[p].data() + (c >> ss)};
      const uint8_t* l[2] = {left_level[p].data() + (r >> ss), left_dc[p].data() + (r >> ss)};
      for (int k = 0; k < 2; k++) {
        memcpy(out.ird_bottom.data() + out.ird_bottom_at(row, p, k) + (c >> ss), a[k], n);
        memcpy(side.ctx[p][k], l[k], n);
      }
    }
    side.cur_q = cur_q;
  }

  void run() {
    const bool key_rd = !inter && e.cfg_.key_rd > 0 && !e.cfg_.fuzz_seed;
    start();
    if (lr_record || ird) ec.start_recording(&lr_log);
    for (int r = mi_row_start; r < mi_row_end; r += 16) {
      for (int p = 0; p < 3; p++) {
        std::fill(left_level[p].begin(), left_level[p].end(), (uint8_t)0);
        std::fill(left_dc[p].begin(), left_dc[p].end(), (uint8_t)0);
      }
      for (int c = mi_col_start; c < mi_col_end; c += 16) {
        clear_block_decoded(r, c);
        cdef_pending = true;  // clear_cdef
        if (sbq) {
          sb_q = sbq[(size_t)(r >> 4) * ((e.mi_cols_ + 15) >> 4) + (c >> 4)];
          set_q(sb_q);
          dq_pending = true;
        }
        if (key_rd) {
          // Decide the superblock by trying, then go back and code it.
          replay_ = false;
          ec.set_dry(true);
          rd_partition(r, c, 6);
          key_state(snap_[0][3], r, c, 6, false);
          ec.set_dry(false);
          replay_ = true;
        }
        if (ird) {
          // An inter frame: as it was decided before the tile (ird_decide_next).
          for (int i = 0; i < 16; i++) {
            const size_t at = (size_t)(r - mi_row_start + i) * ird_stride + (c - mi_col_start);
            memcpy(sb_bl_ + i * 16, &ird_bl[at], 16);
            memcpy(sb_kind_ + i * 16, &ird_kind[at], 16);
            for (int j = 0; j < 16; j++) sb_choice_[i * 16 + j] = ird_choice[at + j];
          }
          replay_ = true;
          ird_marks.push_back(IrdMark{lr_log.size(), 0, r, c});
        } else if (lr_record) {
          lr_marks.push_back(lr_log.size());
        } else {
          write_lr(r, c);
        }
        encode_partition(r, c, 6);
      }
    }
    ec.finish();
  }

  // What follows the quantizer the blocks are coded with.
  void set_q(int q) {
    dcq = dc_q(q);
    acq = ac_q(q);
    lambda_sad = acq * 0.0375f;
    key_lambda_ = (double)(ird ? e.cfg_.intra_rd_lambda * e.lambda_scale_ : e.cfg_.key_lambda) * acq * acq / 64.0 / 256.0;
  }

  // read_delta_qindex, which follows read_cdef: the first block of a
  // superblock says how far its quantizer is from the one before it in the
  // tile, unless it is the whole superblock and skipped.
  void write_delta_q(int bl, int skip) {
    if (!dq_pending) return;
    dq_pending = false;
    if (bl == 6 && skip) return;
    const int d = (sb_q - cur_q) / (1 << e.cfg_.sb_q_res_log2), a = av1c_abs(d);
    ec.symbol(av1c_min(a, 3), cdf.delta_q, 4);
    if (a >= 3) {  // DELTA_Q_SMALL
      int rem = 1;
      while ((2 << rem) <= a - 1) rem++;
      ec.literal(rem - 1, 3);                // delta_q_rem_bits
      ec.literal(a - 1 - (1 << rem), rem);   // delta_q_abs_bits
    }
    if (a) ec.literal(d < 0, 1);
    cur_q = sb_q;
  }

  // ---- CDEF ------------------------------------------------------------------

  // read_cdef, which follows the skip flag of every block: the first block
  // of a superblock that is not skipped names the strength set of the
  // superblock (of its 64x64 area, which is the same thing here).
  void write_cdef(int r, int c, int skip) {
    if (skip || !cdef_pending) return;
    cdef_pending = false;
    if (!cdef_bits) return;
    if (ird && cdef_live) {
      // The filters run after the frame is coded: the set goes in then.
      if (ec.dry()) ec.literal(0, cdef_bits);
      else ird_marks.push_back(IrdMark{lr_log.size(), 1, r, c});
      return;
    }
    ec.literal(cdef_live ? e.inter_->cdef_idx[(size_t)(r >> 4) * e.inter_->sbw + (c >> 4)] : 0,
               cdef_bits);
  }

  // ---- loop restoration --------------------------------------------------------

  // The references start in the middle at the start of a tile.
  void lr_reset() {
    for (int pl = 0; pl < 3; pl++) {
      for (int pass = 0; pass < 2; pass++)
        for (int i = 0; i < 3; i++) lr_wref[pl][pass][i] = (int8_t)spec::Wiener_Taps_Mid[i];
      for (int i = 0; i < 2; i++) lr_sref[pl][i] = (int8_t)spec::Sgrproj_Xqd_Mid[i];
    }
  }

  // read_lr: the units of every restored plane that start in the superblock
  // at (r, c), before its first block.
  void write_lr(int r, int c) {
    if (!lr || !lr->p.uses()) return;
    for (int pl = 0; pl < 3; pl++) {
      if (lr->p.type[pl] == RESTORE_NONE) continue;
      int r0, r1, c0, c1;
      lr_sb_units(r, c, pl > 0, lr->log2[pl], lr->rows[pl], lr->cols[pl], &r0, &r1, &c0, &c1);
      for (int row = r0; row < r1; row++)
        for (int col = c0; col < c1; col++) write_lr_unit(pl, lr->unit[pl][(size_t)row * lr->cols[pl] + col]);
    }
  }

  // read_lr_unit.
  void write_lr_unit(int pl, const LrUnit& u) {
    const int t = lr->p.type[pl];
    if (t == RESTORE_WIENER) ec.symbol(u.type == RESTORE_WIENER, cdf.use_wiener, 2);
    else if (t == RESTORE_SGRPROJ) ec.symbol(u.type == RESTORE_SGRPROJ, cdf.use_sgrproj, 2);
    else ec.symbol(u.type, cdf.restoration_type, 3);
    auto bit = [this](int b) { ec.bit(b); };
    if (u.type == RESTORE_WIENER) {
      for (int pass = 0; pass < 2; pass++)
        for (int j = pl ? 1 : 0; j < 3; j++) {
          const int lo = spec::Wiener_Taps_Min[j], hi = spec::Wiener_Taps_Max[j] + 1;
          int8_t& ref = lr_wref[pl][pass][j];
          lr_write_subexp(hi - lo, spec::Wiener_Taps_K[j], lr_subexp_v(lo, hi, ref, u.wiener[pass][j]), bit);
          ref = u.wiener[pass][j];
        }
    } else if (u.type == RESTORE_SGRPROJ) {
      ec.literal(u.set, SGRPROJ_PARAMS_BITS);
      for (int i = 0; i < 2; i++) {
        const int lo = spec::Sgrproj_Xqd_Min[i], hi = spec::Sgrproj_Xqd_Max[i] + 1;
        if (spec::Sgr_Params[u.set][i * 2])
          lr_write_subexp(hi - lo, SGRPROJ_PRJ_SUBEXP_K, lr_subexp_v(lo, hi, lr_sref[pl][i], u.xqd[i]), bit);
        lr_sref[pl][i] = u.xqd[i];
      }
    }
  }

  // Key frames: codes the recorded symbols with those of the units.
  void lr_replay() {
    ec.stop_recording();
    ec.reset();
    lr_reset();
    size_t at = 0, k = 0;
    for (int r = mi_row_start; r < mi_row_end; r += 16)
      for (int c = mi_col_start; c < mi_col_end; c += 16) {
        ec.replay(lr_log.data() + at, lr_marks[k] - at);
        at = lr_marks[k++];
        write_lr(r, c);
      }
    ec.replay(lr_log.data() + at, lr_log.size() - at);
    ec.finish();
  }

  // Inter frames with intra_rd: codes the recorded symbols with those the
  // loop filters decided.
  void ird_replay() {
    ec.stop_recording();
    ec.reset();
    lr_reset();
    size_t at = 0;
    for (const IrdMark& m : ird_marks) {
      ec.replay(lr_log.data() + at, m.at - at);
      at = m.at;
      if (m.kind == 0) write_lr(m.r, m.c);
      else ec.literal(e.inter_->cdef_idx[(size_t)(m.r >> 4) * e.inter_->sbw + (m.c >> 4)], cdef_bits);
    }
    ec.replay(lr_log.data() + at, lr_log.size() - at);
    ec.finish();
  }

  // ---- partition -----------------------------------------------------------

  bool decide_split(int r, int c, int bl) {
    const EncoderConfig& cfg = e.cfg_;
    if (ird && replay_) return sb_bl_[(r & 15) * 16 + (c & 15)] < bl;
    if (inter) return e.inter_->blk[(size_t)(r >> 1) * e.inter_->w8 + (c >> 1)] < bl;
    if (replay_) return sb_bl_[(r & 15) * 16 + (c & 15)] < bl;
    if (cfg.fuzz_seed) return fuzz(r, c, bl) % 3 != 0;
    if (bl > cfg.max_block_log2) return true;
    if (bl <= cfg.min_block_log2) return false;
    if (cfg.partition == PARTITION_POLICY_FIXED) return false;
    // Source variance of the block against a threshold that grows with the
    // quantizer step and shrinks with the block size.
    const Plane& y = src.p[0];
    const int n = 1 << bl;
    uint32_t sum = 0;
    uint64_t sq = 0;
    for (int i = 0; i < n; i++) {
      const uint8_t* s = y.row(r * 4 + i) + c * 4;
      for (int j = 0; j < n; j++) {
        sum += s[j];
        sq += s[j] * s[j];
      }
    }
    const double mean = (double)sum / (n * n);
    const double var = (double)sq / (n * n) - mean * mean;
    const double qstep = acq / 8.0;
    static const double k[7] = {0, 0, 0, 0, 4.0, 1.0, 0.25};
    return var > qstep * qstep * k[bl];
  }

  // The CDF of the partition symbol of the block at (r, c), and its size.
  uint16_t* partition_cdf(int r, int c, int bl, int* nsym) {
    const bool avail_u = is_inside(r - 1, c), avail_l = is_inside(r, c - 1);
    const int bsl = bl - 2;
    const int above = avail_u && (mi(e.mi_bl_, r - 1, c) - 2 < bsl);
    const int left = avail_l && (mi(e.mi_bh_, r, c - 1) - 2 < bsl);
    const int ctx = left * 2 + above;
    *nsym = bsl == 1 ? 4 : 10;
    switch (bsl) {
      case 1: return cdf.partition_w8[ctx];
      case 2: return cdf.partition_w16[ctx];
      case 3: return cdf.partition_w32[ctx];
      default: return cdf.partition_w64[ctx];
    }
  }

  void encode_partition(int r, int c, int bl) {
    if (r >= e.mi_rows_ || c >= e.mi_cols_) return;
    const int half = (1 << (bl - 2)) >> 1;
    const bool has_rows = (r + half) < e.mi_rows_;
    const bool has_cols = (c + half) < e.mi_cols_;
    int nsym;
    uint16_t* pc = partition_cdf(r, c, bl, &nsym);
    auto prob = [&](int x) { return (int)pc[x - 1] - (int)pc[x]; };
    bool split;
    int part = 0;  // the square is two inter blocks: 1 one above the other, 2 side by side
    if (bl == 3) {
      split = false;
      ec.symbol(PARTITION_NONE, pc, nsym);
    } else if (has_rows && has_cols) {
      split = decide_split(r, c, bl);
      if (!split && e.rect_ && inter && !(ird && sb_kind_[(r & 15) * 16 + (c & 15)]))
        part = e.inter_->part[(size_t)(r >> 1) * e.inter_->w8 + (c >> 1)];
      ec.symbol(split ? PARTITION_SPLIT : (part == 1 ? PARTITION_HORZ : (part == 2 ? PARTITION_VERT : PARTITION_NONE)),
                pc, nsym);
    } else if (has_cols) {
      // split_or_horz: the block must be split because it crosses the bottom edge.
      const int psum = prob(PARTITION_VERT) + prob(PARTITION_SPLIT) + prob(PARTITION_HORZ_A) +
                       prob(PARTITION_VERT_A) + prob(PARTITION_VERT_B) + prob(PARTITION_VERT_4);
      const uint16_t icdf[3] = {(uint16_t)psum, 0, 0};
      ec.symbol_static(1, icdf, 2);
      split = true;
    } else if (has_rows) {
      // split_or_vert
      const int psum = prob(PARTITION_HORZ) + prob(PARTITION_SPLIT) + prob(PARTITION_HORZ_A) +
                       prob(PARTITION_HORZ_B) + prob(PARTITION_VERT_A) + prob(PARTITION_HORZ_4);
      const uint16_t icdf[3] = {(uint16_t)psum, 0, 0};
      ec.symbol_static(1, icdf, 2);
      split = true;
    } else {
      split = true;
    }
    if (part == 1) {
      encode_inter_block(r, c, bl, bl - 1);
      encode_inter_block(r + half, c, bl, bl - 1);
    } else if (part == 2) {
      encode_inter_block(r, c, bl - 1, bl);
      encode_inter_block(r, c + half, bl - 1, bl);
    } else if (!split) {
      if (ird && sb_kind_[(r & 15) * 16 + (c & 15)]) encode_intra_cpu(r, c, bl, sb_choice_[(r & 15) * 16 + (c & 15)]);
      else if (inter) encode_inter_block(r, c, bl);
      else encode_block(r, c, bl, replay_ ? &sb_choice_[(r & 15) * 16 + (c & 15)] : nullptr);
    } else {
      const int h = 1 << (bl - 3);
      encode_partition(r, c, bl - 1);
      encode_partition(r, c + h, bl - 1);
      encode_partition(r + h, c, bl - 1);
      encode_partition(r + h, c + h, bl - 1);
    }
  }

  // ---- pixels --------------------------------------------------------------

  // BlockDecoded flags of the current superblock (clear_block_decoded_flags).
  uint8_t& decoded(int plane, int y4, int x4) { return block_decoded[plane][y4 + 1][x4 + 1]; }

  void clear_block_decoded(int r, int c) {
    for (int p = 0; p < 3; p++) {
      const int ss = p > 0;
      const int sb4 = 16 >> ss;
      const int w4 = (mi_col_end - c) >> ss, h4 = (mi_row_end - r) >> ss;
      for (int y = -1; y <= sb4; y++)
        for (int x = -1; x <= sb4; x++)
          decoded(p, y, x) = (y < 0 && x < w4) || (x < 0 && y < h4);
      decoded(p, sb4, -1) = 0;
    }
  }

  // Gathers the intra edges of the transform block at MI position (r, c).
  void build_edges(int plane, int r, int c, int n, bool have_left, bool have_above) {
    const Plane& rec = e.recon_.p[plane];
    const int ss = plane > 0;
    const int x = (c * 4) >> ss, y = (r * 4) >> ss;
    const int sub_r = (r & 15) >> ss, sub_c = (c & 15) >> ss, step = (1 << n) >> 2;
    const int max_x = ((e.mi_cols_ * 4) >> ss) - 1, max_y = ((e.mi_rows_ * 4) >> ss) - 1;
    intra_edges(rec.data.data(), rec.stride, x, y, 1 << n, 1 << n, have_left, have_above,
                decoded(plane, sub_r - 1, sub_c + step), decoded(plane, sub_r + step, sub_c - 1),
                max_x, max_y, edges[plane].above + 16, edges[plane].left + 16);
    if (!e.cfg_.intra_edge) return;
    // What the edge filter needs of the block: how far the frame goes, and
    // the intra filter type process (a smooth mode above or to the left).
    EdgeInfo& ei = einfo[plane];
    ei.room_x = max_x - x + 1;
    ei.room_y = max_y - y + 1;
    auto smooth = [&](int rr, int cc) {
      int mode = mi(e.mi_ymode_, rr, cc);
      if (plane) {
        if (inter && mi(e.mi_ref_, rr, cc) > INTRA_FRAME) return false;
        mode = mi(e.mi_uvmode_, rr, cc);
      }
      return mode == SMOOTH_PRED || mode == SMOOTH_V_PRED || mode == SMOOTH_H_PRED;
    };
    // (The blocks are 8x8 or larger: their MI position is even.)
    ei.smooth = (is_inside(r - 1, c) && smooth(r - 1, plane ? c + 1 : c)) ||
                (is_inside(r, c - 1) && smooth(plane ? r + 1 : r, c - 1));
  }

  struct EdgeInfo {
    int room_x, room_y;  // samples from the block's first to the last of the frame
    bool smooth;
  } einfo[3];

  // The directional intra prediction process with enable_intra_edge_filter,
  // for the block of side 1 << n of the plane whose edges build_edges
  // gathered last: the edges are smoothed, more so for larger blocks and
  // steeper angles, and for small blocks they get samples in between.
  void predict_filtered(int plane, int mode, int angle, int n, bool have_left, bool have_above, const uint8_t* above,
                        const uint8_t* left, uint8_t* dst, int stride) {
    static const uint8_t mode_to_angle[9] = {0, 90, 180, 45, 135, 113, 157, 203, 67};
    const int pa = mode_to_angle[mode] + angle * ANGLE_STEP, N = 1 << n;
    const EdgeInfo& ei = einfo[plane];
    uint8_t abuf[2 * INTRA_EDGE_MAX + 32], lbuf[2 * INTRA_EDGE_MAX + 32];
    uint8_t* A = abuf + 16;
    uint8_t* L = lbuf + 16;
    memcpy(A - 1, above - 1, 2 * N + 1);
    memcpy(L - 1, left - 1, 2 * N + 1);
    auto strength = [&](int delta) {
      const int d = av1c_abs(delta), wh = 2 * N;
      int s = 0;
      if (!ei.smooth) {
        if (wh <= 8) s = d >= 56;
        else if (wh <= 16) s = d >= 40;
        else if (wh <= 24) s = d >= 32 ? 3 : (d >= 16 ? 2 : (d >= 8 ? 1 : 0));
        else if (wh <= 32) s = d >= 32 ? 3 : (d >= 4 ? 2 : 1);
        else s = 3;
      } else {
        if (wh <= 8) s = d >= 64 ? 2 : (d >= 40 ? 1 : 0);
        else if (wh <= 16) s = d >= 48 ? 2 : (d >= 20 ? 1 : 0);
        else if (wh <= 24) s = d >= 4 ? 3 : 0;
        else s = 3;
      }
      return s;
    };
    auto filter = [](uint8_t* buf, int sz, int s) {
      static const uint8_t kernel[3][5] = {{0, 4, 8, 4, 0}, {0, 5, 6, 5, 0}, {2, 4, 4, 4, 2}};
      if (!s) return;
      uint8_t edge[2 * INTRA_EDGE_MAX + 2];
      memcpy(edge, buf - 1, sz);
      for (int i = 1; i < sz; i++) {
        int sum = 0;
        for (int j = 0; j < 5; j++) sum += kernel[s - 1][j] * edge[av1c_clamp(i - 2 + j, 0, sz - 1)];
        buf[i - 1] = (uint8_t)((sum + 8) >> 4);
      }
    };
    auto upsample = [](uint8_t* buf, int num) {
      uint8_t dup[2 * INTRA_EDGE_MAX + 4];
      dup[0] = buf[-1];
      memcpy(dup + 1, buf - 1, num + 1);
      dup[num + 2] = buf[num - 1];
      buf[-2] = dup[0];
      for (int i = 0; i < num; i++) {
        const int s = -dup[i] + 9 * dup[i + 1] + 9 * dup[i + 2] - dup[i + 3];
        buf[2 * i - 1] = (uint8_t)av1c_clamp((s + 8) >> 4, 0, 255);
        buf[2 * i] = dup[i + 2];
      }
    };
    auto use_upsample = [&](int delta) {
      const int d = av1c_abs(delta);
      return d > 0 && d < 40 && 2 * N <= (ei.smooth ? 8 : 16);
    };
    if (pa > 90 && pa < 180 && 2 * N >= 24) A[-1] = L[-1] = (uint8_t)((L[0] * 5 + A[-1] * 6 + A[0] * 5 + 8) >> 4);
    if (have_above) filter(A, av1c_min(N, ei.room_x) + (pa < 90 ? N : 0) + 1, strength(pa - 90));
    if (have_left) filter(L, av1c_min(N, ei.room_y) + (pa > 180 ? N : 0) + 1, strength(pa - 180));
    const int ua = use_upsample(pa - 90), ul = use_upsample(pa - 180);
    if (ua) upsample(A, N + (pa < 90 ? N : 0));
    if (ul) upsample(L, N + (pa > 180 ? N : 0));
    if (!ua && !ul) {
      // The edges as they are now, predicted from as without the filter.
      predict(mode, angle, n, have_left, have_above, A, L, dst, stride);
      return;
    }
    const auto* drv = spec::hd::Dr_Intra_Derivative();
    if (pa < 90) {
      const int dx = drv[pa], max_base = (2 * N - 1) << ua;
      for (int i = 0; i < N; i++) {
        const int idx = (i + 1) * dx, shift = ((idx << ua) >> 1) & 0x1F;
        for (int j = 0; j < N; j++) {
          const int base = (idx >> (6 - ua)) + (j << ua);
          dst[i * stride + j] = base < max_base ? (uint8_t)((A[base] * (32 - shift) + A[base + 1] * shift + 16) >> 5) : A[max_base];
        }
      }
    } else if (pa < 180) {
      const int dx = drv[180 - pa], dy = drv[pa - 90];
      for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
          int idx = (j << 6) - (i + 1) * dx, base = idx >> (6 - ua);
          if (base >= -(1 << ua)) {
            const int shift = ((idx << ua) >> 1) & 0x1F;
            dst[i * stride + j] = (uint8_t)((A[base] * (32 - shift) + A[base + 1] * shift + 16) >> 5);
          } else {
            idx = (i << 6) - (j + 1) * dy;
            base = idx >> (6 - ul);
            const int shift = ((idx << ul) >> 1) & 0x1F;
            dst[i * stride + j] = (uint8_t)((L[base] * (32 - shift) + L[base + 1] * shift + 16) >> 5);
          }
        }
    } else {
      const int dy = drv[270 - pa];
      for (int j = 0; j < N; j++) {
        const int idx = (j + 1) * dy, shift = ((idx << ul) >> 1) & 0x1F;
        for (int i = 0; i < N; i++) {
          const int base = (idx >> (6 - ul)) + (i << ul);
          dst[i * stride + j] = (uint8_t)((L[base] * (32 - shift) + L[base + 1] * shift + 16) >> 5);
        }
      }
    }
  }

  // The prediction of a block of the plane whose edges build_edges gathered last.
  void predict_plane(int plane, int mode, int angle, int n, bool have_left, bool have_above, uint8_t* dst, int stride) {
    const uint8_t* above = edges[plane].above + 16;
    const uint8_t* left = edges[plane].left + 16;
    if (e.cfg_.intra_edge && is_directional_mode(mode) && !(angle == 0 && (mode == V_PRED || mode == H_PRED)))
      predict_filtered(plane, mode, angle, n, have_left, have_above, above, left, dst, stride);
    else
      predict(mode, angle, n, have_left, have_above, above, left, dst, stride);
  }

  // The context of all_zero, as write_coeffs has it, of a transform block
  // 1 << wl samples wide and 1 << hl high; `whole`: it is all of its block in
  // the plane.
  int txb_skip_ctx_wh(int plane, int px, int py, int wl, int hl, bool whole) {
    const int w4 = (1 << wl) >> 2, h4 = (1 << hl) >> 2, x4 = px >> 2, y4 = py >> 2, ss = plane > 0;
    const int max_x4 = e.mi_cols_ >> ss, max_y4 = e.mi_rows_ >> ss;
    const uint8_t* al = above_level[plane].data();
    const uint8_t* ll = left_level[plane].data();
    if (plane == 0) {
      if (whole) return 0;
      int top = 0, left = 0;
      for (int k = 0; k < w4; k++)
        if (x4 + k < max_x4) top = av1c_max(top, al[x4 + k]);
      for (int k = 0; k < h4; k++)
        if (y4 + k < max_y4) left = av1c_max(left, ll[y4 + k]);
      if (top == 0 && left == 0) return 1;
      if (top == 0 || left == 0) return 2 + (av1c_max(top, left) > 3);
      if (av1c_max(top, left) <= 3) return 4;
      return av1c_min(top, left) <= 3 ? 5 : 6;
    }
    int above = 0, left = 0;
    for (int i = 0; i < w4; i++)
      if (x4 + i < max_x4) above |= al[x4 + i] | above_dc[plane][x4 + i];
    for (int i = 0; i < h4; i++)
      if (y4 + i < max_y4) left |= ll[y4 + i] | left_dc[plane][y4 + i];
    return 7 + (above != 0) + (left != 0) + (whole ? 0 : 3);
  }
  // Of a square one of side 1 << n in a block of side 1 << plane_bl.
  int txb_skip_ctx(int plane, int px, int py, int n, int plane_bl) {
    return txb_skip_ctx_wh(plane, px, py, n, n, plane_bl == n);
  }

  // Rate-distortion optimized quantization of the transform block code_tb
  // has in coef, with the levels nearest to it in lv: from the last
  // level to the first, a level becomes one less where the squared error
  // that adds is less than what the bits saved are worth (lambda), and
  // the block ends earlier where that pays. The bits are those of the
  // symbols write_coeffs would write, with the CDFs as they stand. For the
  // two-dimensional transform classes. Returns the end-of-block position.
  // With `rd`, every level is looked at and *rd is what the block then costs:
  // its squared error less that of no levels, plus lambda times its bits.
  int tb_rdoq(int plane, int px, int py, int n, int plane_bl, double lambda, int32_t* lv, int eob,
              double* rd = nullptr) {
    return tb_rdoq_wh(plane, px, py, n, n, plane_bl == n, lambda, lv, eob, rd);
  }
  // The same for a transform block 1 << wl samples wide and 1 << hl high
  // (`whole`: it is all of its block in the plane); its levels are rows of
  // min(width, 32).
  // tx_type: the levels of the one-dimensional transform classes have a
  // scan and contexts of their own (see write_coeffs_wh).
  int tb_rdoq_wh(int plane, int px, int py, int wl, int hl, bool whole, double lambda, int32_t* lv, int eob,
                 double* rd = nullptr, int tx_type = DCT_DCT) {
    const int cls = av1c_tx_class(tx_type), ectx1 = cls != TX_CLASS_2D;
    // txSzCtx: the mean of the two sides, rounded up.
    const int tx_size = av1c_max(wl, hl) - 2, ptype = plane > 0;
    if (eob == 0) {
      if (rd) *rd = lambda * SymbolEncoder::cost_q8(cdf.txb_skip[tx_size][txb_skip_ctx_wh(plane, px, py, wl, hl, whole)], 1);
      return 0;
    }
    const int bwl = av1c_min(wl, 5), tw = 1 << bwl, th = 1 << av1c_min(hl, 5);
    const int shift = dq_shift_for(wl, hl);
    const uint16_t* scan = scan_tables().get(wl, hl, tx_type);
    auto& base_cdf = cdf.coeff_base[tx_size][ptype];
    auto& last_cdf = cdf.coeff_base_eob[tx_size][ptype];
    auto& br_cdf = cdf.coeff_br[av1c_min(tx_size, 3)][ptype];
    const auto& ctx_offset = spec::Coeff_Base_Ctx_Offset[av1c_tx_index(wl, hl)];
    // Squared error of the samples for one of a coefficient.
    const double gain = (double)(1 << (2 * shift)) / 64.0;
    auto m3 = [&](int rr, int cc) { return av1c_min((int)mag[(rr << 6) + cc], 3); };
    auto m15 = [&](int rr, int cc) { return (int)mag[(rr << 6) + cc]; };
    auto cost = [](const uint16_t* icdf, int sym) { return (double)SymbolEncoder::cost_q8(icdf, sym); };
    // The bits that say where the block ends.
    auto eob_cost = [&](int eb) {
      const int eob_pt = eb <= 2 ? eb : msb((unsigned)(eb - 1)) + 2;
      double c;
      switch (bwl + av1c_min(hl, 5) - 4) {
        case 0: c = cost(cdf.eob_pt_16[ptype][ectx1], eob_pt - 1); break;
        case 1: c = cost(cdf.eob_pt_32[ptype][ectx1], eob_pt - 1); break;
        case 2: c = cost(cdf.eob_pt_64[ptype][ectx1], eob_pt - 1); break;
        case 3: c = cost(cdf.eob_pt_128[ptype][ectx1], eob_pt - 1); break;
        case 4: c = cost(cdf.eob_pt_256[ptype][ectx1], eob_pt - 1); break;
        case 5: c = cost(cdf.eob_pt_512[ptype], eob_pt - 1); break;
        default: c = cost(cdf.eob_pt_1024[ptype], eob_pt - 1); break;
      }
      if (eob_pt >= 3) {
        const int extra = eb - ((1 << (eob_pt - 2)) + 1);
        c += cost(cdf.eob_extra[tx_size][ptype][eob_pt - 3], (extra >> (eob_pt - 3)) & 1) + 256.0 * (eob_pt - 3);
      }
      return c;
    };
    // The sign of a level and what it has above NUM_BASE_LEVELS.
    auto high_cost = [&](int level, int pos, int row, int col) {
      double c = 256;
      if (level <= NUM_BASE_LEVELS) return c;
      int m = m15(row, col + 1) + m15(row + 1, col);
      if (cls == TX_CLASS_2D) m += m15(row + 1, col + 1);
      else m += cls == TX_CLASS_HORIZ ? m15(row, col + 2) : m15(row + 2, col);
      m = av1c_min((m + 1) >> 1, 6);
      int rctx = pos == 0 ? m : ((row < 2 && col < 2) ? m + 7 : m + 14);
      if (cls != TX_CLASS_2D && pos) rctx = (cls == TX_CLASS_HORIZ ? col : row) == 0 ? m + 7 : m + 14;
      const uint16_t* bc = br_cdf[rctx];
      int rem = level - 1 - NUM_BASE_LEVELS;
      for (int idx = 0; idx < COEFF_BASE_RANGE / (BR_CDF_SIZE - 1); idx++) {
        const int k = av1c_min(rem, BR_CDF_SIZE - 1);
        c += cost(bc, k);
        rem -= k;
        if (k < BR_CDF_SIZE - 1) break;
      }
      if (level > NUM_BASE_LEVELS + COEFF_BASE_RANGE)
        c += 256.0 * (2 * msb((unsigned)(level - NUM_BASE_LEVELS - COEFF_BASE_RANGE)) + 1);
      return c;
    };
    // The squared error of a level, less that of zero.
    auto dist = [&](int pos, int level) {
      const double a = (double)av1c_abs(coef[pos]);
      const double d = (double)(((level * (pos ? acq : dcq)) & 0xFFFFFF) >> shift);
      return ((a - d) * (a - d) - a * a) * gain;
    };
    auto last_ctx = [&](int ci) { return ci == 0 ? 0 : (ci <= tw * th / 8 ? 1 : (ci <= tw * th / 4 ? 2 : 3)); };

    // The magnitudes of all levels, as the contexts see them, and which
    // levels lie in the lowest quarter of their interval (`low`).
    uint8_t* low = rdoq_low_;
    {
      uint8_t* m8 = rdoq_low_ + 32 * 32;
#ifdef AV1C_AVX2
      if (e.avx2_ && tw >= 8) {
        av1c_rdoq_scan_avx2(coef, lv, tw * th, acq, shift, m8, low);
      } else
#endif
      {
        for (int k = 0; k < tw * th; k++) {
          const int level = av1c_abs(lv[k]);
          m8[k] = (uint8_t)av1c_min(level, 15);
          low[k] = level && 4 * ((av1c_abs(coef[k]) << shift) - level * acq) < -acq;
        }
      }
      const int l0 = av1c_abs(lv[0]);
      low[0] = l0 && 4 * ((av1c_abs(coef[0]) << shift) - l0 * dcq) < -dcq;
      for (int i = 0; i < th; i++) memcpy(mag + (i << 6), m8 + i * tw, tw);
    }
    auto clear_mag = [&]() {
      for (int i = 0; i < th; i++) memset(mag + (i << 6), 0, tw);
    };
    // First the end of the block, from the last level to the first. acc: of
    // the levels after the current one, the squared error less that of
    // zeros, plus lambda times their bits. Once the levels are worth far
    // more than they cost the block will not end before them, and of the
    // rest only the low levels are looked at: one less adds (2d + 1) q^2 of
    // squared error, d the distance of the coefficient from the level in
    // steps, and saves a few bits at most.
    double acc = 0;
    const double far = -lambda * 256.0 * 24;
    bool settled = false;
    int cur_eob = eob;
    // A level that is not the last: what it costs as it is or one less, whichever is less.
    auto inner = [&](int pos, int row, int col, int level, int bctx, double* rd, int* now) {
      *rd = 1e300;
      for (int cand = level; cand >= level - 1; cand--) {
        const double c = cand ? dist(pos, cand) + lambda * (cost(base_cdf[bctx], av1c_min(cand, 3)) + high_cost(cand, pos, row, col))
                              : lambda * cost(base_cdf[bctx], 0);
        if (c < *rd) *rd = c, *now = cand;
      }
    };
    auto base_ctx = [&](int ci, int row, int col) {
      if (cls != TX_CLASS_2D) {
        int m = 0;
        for (int k = 0; k < 5; k++)
          m += m3(row + spec::Sig_Ref_Diff_Offset[cls][k][0], col + spec::Sig_Ref_Diff_Offset[cls][k][1]);
        return av1c_min((m + 1) >> 1, 4) + (int)spec::Coeff_Base_Pos_Ctx_Offset[av1c_min(cls == TX_CLASS_VERT ? row : col, 2)];
      }
      if (!ci) return 0;
      const int m = m3(row, col + 1) + m3(row + 1, col) + m3(row + 1, col + 1) + m3(row, col + 2) + m3(row + 2, col);
      return av1c_min((m + 1) >> 1, 4) + ctx_offset[av1c_min(row, 4)][av1c_min(col, 4)];
    };
    int ci = eob - 1;
    for (; ci >= 0 && !settled; ci--) {
      const int pos = scan[ci];
      const int row = pos >> bwl, col = pos & (tw - 1);
      const int level = av1c_abs(lv[pos]);
      low[pos] = 0;
      const bool last = ci == cur_eob - 1;
      const int bctx = last ? 0 : base_ctx(ci, row, col);
      if (level == 0) {
        acc += lambda * cost(base_cdf[bctx], 0);
        continue;
      }
      // As the last level of the block, and as one before the last.
      double as_last = 1e300, as_inner = 1e300;
      int last_level = level, inner_level = level;
      const uint16_t* lc = last_cdf[last_ctx(ci)];
      for (int cand = level; cand >= level - 1; cand--) {
        const double high = cand ? high_cost(cand, pos, row, col) : 0;
        const double d = cand ? dist(pos, cand) : 0;
        if (cand) {
          const double rd = d + lambda * (cost(lc, av1c_min(cand, 3) - 1) + high);
          if (rd < as_last) as_last = rd, last_level = cand;
        }
        if (!last) {
          const double rd = d + lambda * (cost(base_cdf[bctx], av1c_min(cand, 3)) + high);
          if (rd < as_inner) as_inner = rd, inner_level = cand;
        }
      }
      int now;
      if (last) {
        acc = as_last, now = last_level;
      } else if (as_last + lambda * eob_cost(ci + 1) < as_inner + acc + lambda * eob_cost(cur_eob)) {
        for (int k = ci + 1; k < cur_eob; k++) {
          const int pk = scan[k];
          lv[pk] = 0;
          mag[((pk >> bwl) << 6) + (pk & (tw - 1))] = 0;
        }
        cur_eob = ci + 1;
        acc = as_last, now = last_level;
      } else {
        acc += as_inner, now = inner_level;
      }
      lv[pos] = lv[pos] < 0 ? -now : now;
      mag[(row << 6) + col] = (uint8_t)av1c_min(now, 15);
      if (acc < far && !rd) settled = true;
    }
    if (settled) {
      // The low levels of the rest, from the bottom right: what a level
      // sees of its neighbours is to its right and below.
      low[scan[ci + 1]] = 0;
      for (int base = tw * th - 8; base >= 0; base -= 8) {
        uint64_t any;
        memcpy(&any, low + base, 8);
        if (!any) continue;
        for (int pos = base + 7; pos >= base; pos--) {
          if (!low[pos]) continue;
          const int row = pos >> bwl, col = pos & (tw - 1);
          double rd;
          int now = 0;
          const int level = av1c_abs(lv[pos]);
          inner(pos, row, col, level, base_ctx(pos, row, col), &rd, &now);
          if (now == level) continue;
          lv[pos] = lv[pos] < 0 ? -now : now;
          mag[(row << 6) + col] = (uint8_t)av1c_min(now, 15);
        }
      }
      clear_mag();
      return cur_eob;
    }
    clear_mag();
    // And no level at all.
    const uint16_t* zc = cdf.txb_skip[tx_size][txb_skip_ctx_wh(plane, px, py, wl, hl, whole)];
    const double with = acc + lambda * (eob_cost(cur_eob) + cost(zc, 0));
    if (with >= lambda * cost(zc, 1)) {
      for (int ci = 0; ci < cur_eob; ci++) lv[scan[ci]] = 0;
      if (rd) *rd = lambda * cost(zc, 1);
      return 0;
    }
    if (rd) *rd = with;
    return cur_eob;
  }

  // ---- inter blocks quantized again -------------------------------------------
  //
  // The pixel stage quantizes with fixed rounding. With inter_rdoq the
  // transform blocks of the inter blocks of a held frame are quantized again
  // here, by rate and distortion with the CDFs of the tile (tb_rdoq). The
  // prediction of a block is its reconstruction less its residual, which
  // holds where no sample of the reconstruction is 0 or 255 (there the sum
  // may have been clipped): transform blocks with such samples keep the
  // levels they have. So do those of the one-dimensional transform classes
  // and those without levels.

  // The weight of bits when the levels of inter blocks are chosen (inter_rdoq).
  double requant_lambda() const {
    return key_lambda_ * (e.cfg_.inter_rdoq > 0 ? (double)e.cfg_.inter_rdoq : 1.0);
  }

  void inv_add(int n, int tx_type, uint8_t* dst, int stride) {
#ifdef AV1C_AVX2
    if (n >= 3 && e.avx2_ && av1c_inv_txfm2d_add_avx2(dq, tmp, n, tx_type, dst, stride)) return;
#endif
    av1c_inv_txfm2d_add(dq, tmp, n, tx_type, dst, stride);
  }

  void inv_add_rect(int wl, int hl, int tx_type, uint8_t* dst, int stride) {
#ifdef AV1C_AVX2
    if (wl >= 3 && hl >= 3 && e.avx2_ && av1c_inv_txfm2d_add_rect_avx2(dq, tmp, wl, hl, tx_type, dst, stride)) return;
#endif
    av1c_inv_txfm2d_add_rect(dq, av1c_min(1 << wl, 32), tmp, 1 << wl, wl, hl, tx_type, dst, stride);
  }

  // The prediction of a transform block, N x N samples with stride 64 to
  // `out`; false when it cannot be told.
  bool tb_pred(int plane, int px, int py, int n, int tx_type, int eob, uint8_t* out) {
    const InterData& d = *e.inter_;
    const Plane& rec = e.recon_.p[plane];
    const int N = 1 << n, tw = N > 32 ? 32 : N, shift = dq_shift_for(n);
    if (eob == 0) {
      for (int i = 0; i < N; i++) memcpy(out + i * 64, rec.row(py + i) + px, N);
      return true;
    }
    const int16_t* in = d.coef[plane].data() + (size_t)py * d.coef_stride[plane] + px;
    for (int i = 0; i < tw; i++)
      for (int j = 0; j < tw; j++)
        dq[i * tw + j] = av1c_dequantize(in[(size_t)i * d.coef_stride[plane] + j], (i | j) ? acq : dcq, shift);
    // The residual: its positive part from zeros, its negative part from 255s.
    uint8_t* up = requant_tmp_;
    uint8_t* down = requant_tmp_ + 64 * 64;
    for (int i = 0; i < N; i++) {
      memset(up + i * 64, 0, N);
      memset(down + i * 64, 255, N);
    }
    inv_add(n, tx_type, up, 64);
    inv_add(n, tx_type, down, 64);
    for (int i = 0; i < N; i++) {
      const uint8_t* rr = rec.row(py + i) + px;
      for (int j = 0; j < N; j++) {
        const int v = rr[j];
        if (v == 0 || v == 255) return false;
        const int res = up[i * 64 + j] ? up[i * 64 + j] : down[i * 64 + j] - 255;
        const int pv = v - res;
        if (pv < 0 || pv > 255) return false;
        out[i * 64 + j] = (uint8_t)pv;
      }
    }
    return true;
  }

  // Quantizes the transform block again from its prediction `pr`; its
  // levels go to the frame's and its reconstruction to the picture.
  // Returns the end-of-block position.
  int tb_requant(int plane, int px, int py, int n, int plane_bl, int tx_type, const uint8_t* pr,
                 double* rd = nullptr) {
    return tb_requant_wh(plane, px, py, n, n, plane_bl == n, tx_type, pr, rd);
  }
  // The same for a transform block 1 << wl samples wide and 1 << hl high.
  int tb_requant_wh(int plane, int px, int py, int wl, int hl, bool whole, int tx_type, const uint8_t* pr,
                    double* rd = nullptr) {
    InterData& d = *e.inter_;
    Plane& rec = e.recon_.p[plane];
    const Plane& sp = src.p[plane];
    const int W = 1 << wl, H = 1 << hl, tw = W > 32 ? 32 : W, th = H > 32 ? 32 : H, shift = dq_shift_for(wl, hl);
    for (int i = 0; i < H; i++) {
      const uint8_t* sr = sp.row(py + i) + px;
      for (int j = 0; j < W; j++) resid[i * W + j] = (int16_t)(sr[j] - pr[i * 64 + j]);
    }
    int32_t* lv = levels[0];
    bool simd = false;
#ifdef AV1C_AVX2
    if (wl >= 3 && hl >= 3 && e.avx2_ &&
        (wl == hl ? av1c_fwd_txfm2d_avx2(resid, coef, tmp, wl, tx_type)
                  : av1c_fwd_txfm2d_rect_avx2(resid, coef, tmp, wl, hl, tx_type))) {
      av1c_quantize_avx2(coef, lv, tw * th, acq, shift, 128, 128);
      lv[0] = av1c_quantize(coef[0], dcq, shift, 128);
      simd = true;
    }
#endif
    if (!simd) {
      if (wl == hl) av1c_fwd_txfm2d(resid, coef, tmp, wl, tx_type);
      else av1c_fwd_txfm2d_rect(resid, W, coef, tw, tmp, W, wl, hl, tx_type);
      lv[0] = av1c_quantize(coef[0], dcq, shift, 128);
      for (int k = 1; k < tw * th; k++) lv[k] = av1c_quantize(coef[k], acq, shift, 128);
    }
    const uint16_t* scan = scan_tables().get(wl, hl, tx_type);
    int eob = tw * th;
    while (eob > 0 && lv[scan[eob - 1]] == 0) eob--;
    eob = tb_rdoq_wh(plane, px, py, wl, hl, whole, requant_lambda(), lv, eob, rd, tx_type);
    if (rd) return eob;
    int16_t* out = d.coef[plane].data() + (size_t)py * d.coef_stride[plane] + px;
    for (int i = 0; i < th; i++)
      for (int j = 0; j < tw; j++)
        out[(size_t)i * d.coef_stride[plane] + j] = (int16_t)av1c_clamp(lv[i * tw + j], -32767, 32767);
    for (int i = 0; i < H; i++) memcpy(rec.row(py + i) + px, pr + i * 64, W);
    if (eob > 0) {
      for (int i = 0; i < th; i++)
        for (int j = 0; j < tw; j++)
          dq[i * tw + j] = av1c_dequantize(out[(size_t)i * d.coef_stride[plane] + j], (i | j) ? acq : dcq, shift);
      if (wl == hl) inv_add(wl, tx_type, rec.row(py) + px, rec.stride);
      else inv_add_rect(wl, hl, tx_type, rec.row(py) + px, rec.stride);
    }
    return eob;
  }

  // The two-dimensional type of the set of its size with which the luma
  // transform block of an inter block costs least, quantized for real; *rd
  // is that cost (as tb_rdoq gives it, with the bits of the type).
  int tb_best_type(int px, int py, int n, int bl, const uint8_t* pr, int keep, double* rd) {
    return tb_best_type_wh(px, py, n, n, bl == n, pr, keep, rd);
  }
  int tb_best_type_wh(int px, int py, int wl, int hl, bool whole, const uint8_t* pr, int keep, double* rd) {
    const double lambda = requant_lambda();
    if (av1c_max(wl, hl) > 4 || e.reduced_tx_set() || e.cfg_.inter_tx_rd < 1) {
      tb_requant_wh(0, px, py, wl, hl, whole, DCT_DCT, pr, rd);
      return DCT_DCT;
    }
    const int set = av1c_inter_tx_set_wh(wl, hl, 0);
    const uint16_t* tc = set == TX_SET_INTER_1 ? cdf.inter_tx_type_set1[av1c_min(wl, hl) - 2] : cdf.inter_tx_type_set2;
    int best_type = keep;
    *rd = 1e300;
    for (int t = 0; t < TX_TYPES; t++) {
      const int sym = tx_type_tables().inter_symbol[set][t];
      // The one-dimensional classes: with tx_1d (1: the DCTs alone).
      if (sym < 0) continue;
      if (av1c_tx_class(t) != TX_CLASS_2D && (e.cfg_.tx_1d < 1 || (e.cfg_.tx_1d < 2 && t != V_DCT && t != H_DCT)))
        continue;
      double v;
      const int eb = tb_requant_wh(0, px, py, wl, hl, whole, t, pr, &v);
      if (eb > 0) v += lambda * SymbolEncoder::cost_q8(tc, sym);
      if (v < *rd || (v == *rd && t == keep)) *rd = v, best_type = t;
    }
    return best_type;
  }

  // What txfm_split costs a block of side 1 << bl whose luma transform blocks
  // have side 1 << tx, with neighbours whose transforms are no smaller.
  double tx_flags_cost(int bl, int tx) {
    auto cost = [](const uint16_t* icdf, int sym) { return (double)SymbolEncoder::cost_q8(icdf, sym); };
    const uint16_t* top = cdf.txfm_split[(TX_64X64 - (bl - 2)) * 6];
    if (tx == bl) return cost(top, 0);
    const uint16_t* next = cdf.txfm_split[3 + (TX_64X64 - (bl - 2)) * 6];
    return cost(top, 1) + 4 * cost(next, tx == bl - 2);
  }

  // The luma of the inter block at MI position (r, c), whose transform
  // blocks have side 1 << tx: the transform size and the types that cost
  // least, of the sizes the pixel stage chooses from. False when the block
  // is left to requant_block's own loop (a prediction cannot be told, a
  // transform block has a one-dimensional type, the block crosses the edge
  // of the frame).
  bool requant_sizes(int r, int c, int bl, int tx) {
    InterData& d = *e.inter_;
    const int n8 = 1 << (bl - 3), ux0 = c >> 1, uy0 = r >> 1;
    if (ux0 + n8 > d.w8 || uy0 + n8 > d.h8 || r + n8 * 2 > e.mi_rows_ || c + n8 * 2 > e.mi_cols_) return false;
    // A block the pixel stage gave no levels stays as it is.
    bool any = false;
    for_each_tb(r, c, bl, tx, [&](int tr, int tc) { any |= d.eob[0][(size_t)(tr >> 1) * d.w8 + (tc >> 1)] != 0; });
    if (!any) return true;
    uint8_t* bp = requant_block_pred_;
    bool ok = true;
    for_each_tb(r, c, bl, tx, [&](int tr, int tc) {
      if (!ok) return;
      const size_t u = (size_t)(tr >> 1) * d.w8 + (tc >> 1);
      const int type = d.txt[u], N = 1 << tx;
      if ((d.eob[0][u] && av1c_tx_class(type) != TX_CLASS_2D) ||
          !tb_pred(0, tc * 4, tr * 4, tx, type, d.eob[0][u], requant_pred_[0])) {
        ok = false;
        return;
      }
      for (int i = 0; i < N; i++) memcpy(bp + ((tr - r) * 4 + i) * 64 + (tc - c) * 4, requant_pred_[0] + i * 64, N);
    });
    if (!ok) return false;
    const double lambda = requant_lambda();
    auto cost = [](const uint16_t* icdf, int sym) { return (double)SymbolEncoder::cost_q8(icdf, sym); };
    auto flags = [&](int cand) { return tx_flags_cost(bl, cand); };
    double best = 1e300;
    int best_tx = tx;
    uint8_t best_types[64], cand_types[64];
    for (int k = 0; k < 3; k++) {
      // The size it has first: it stays on a tie.
      const int cand = k == 0 ? tx : (bl - (k - 1) == tx ? bl - 2 : bl - (k - 1));
      if (cand < 3 || cand < bl - 2) continue;
      double rd = lambda * flags(cand);
      for_each_tb(r, c, bl, cand, [&](int tr, int tc) {
        const size_t u = (size_t)(tr >> 1) * d.w8 + (tc >> 1);
        const int at = ((tr - r) >> 1) * 8 + ((tc - c) >> 1);
        // A transform block of this size the pixel stage gave no levels stays so.
        if (cand == tx && d.eob[0][u] == 0) {
          cand_types[at] = d.txt[u];
          rd += lambda * cost(cdf.txb_skip[cand - 2][txb_skip_ctx(0, tc * 4, tr * 4, cand, bl)], 1);
          return;
        }
        double v;
        cand_types[at] = (uint8_t)tb_best_type(tc * 4, tr * 4, cand, bl, bp + (tr - r) * 4 * 64 + (tc - c) * 4,
                                               cand == tx ? d.txt[u] : DCT_DCT, &v);
        rd += v;
      });
      if (rd < best) {
        best = rd, best_tx = cand;
        memcpy(best_types, cand_types, sizeof(best_types));
      }
    }
    const bool resized = best_tx != tx;
    if (resized)
      for (int v = uy0; v < uy0 + n8; v++)
        for (int u = ux0; u < ux0 + n8; u++) {
          d.tx[(size_t)v * d.w8 + u] = (uint8_t)best_tx;
          d.eob[0][(size_t)v * d.w8 + u] = 0;
        }
    for_each_tb(r, c, bl, best_tx, [&](int tr, int tc) {
      const size_t u = (size_t)(tr >> 1) * d.w8 + (tc >> 1);
      if (!resized && d.eob[0][u] == 0) return;
      d.txt[u] = best_types[((tr - r) >> 1) * 8 + ((tc - c) >> 1)];
      d.eob[0][u] = (uint16_t)tb_requant(0, tc * 4, tr * 4, best_tx, bl, d.txt[u], bp + (tr - r) * 4 * 64 + (tc - c) * 4);
    });
    return true;
  }

  // The inter block of side 1 << bl at MI position (r, c).
  void requant_block(int r, int c, int bl) {
    InterData& d = *e.inter_;
    const size_t unit = (size_t)(r >> 1) * d.w8 + (c >> 1);
    if (d.intra[unit]) return;
    const int tx = d.tx[unit], cn = bl - 1;
    const bool types = !e.reduced_tx_set();
    const uint16_t* mask = tx_type_tables().inter_mask;
    auto two_d = [](int t) { return av1c_tx_class(t) == TX_CLASS_2D; };
    // The predictions of chroma first: its transform type follows the luma
    // transform block at the origin, which may lose its levels.
    const int uv_was = types ? av1c_uv_inter_tx_type(d.txt[unit], d.eob[0][unit], bl - 3, 0, mask) : DCT_DCT;
    bool uv_ok[2];
    for (int p = 1; p <= 2; p++)
      uv_ok[p - 1] = d.eob[p][unit] > 0 && two_d(uv_was) &&
                     tb_pred(p, c * 2, r * 2, cn, uv_was, d.eob[p][unit], requant_pred_[p]);
    const bool uv_fixed = (d.eob[1][unit] > 0 && !uv_ok[0]) || (d.eob[2][unit] > 0 && !uv_ok[1]);
    const bool sized = types && e.cfg_.inter_tx_rd >= 2 && bl >= 4 && !uv_fixed && requant_sizes(r, c, bl, tx);
    if (!sized) for_each_tb(r, c, bl, tx, [&](int tr, int tc) {
      const size_t u = (size_t)(tr >> 1) * d.w8 + (tc >> 1);
      const int type = types ? d.txt[u] : DCT_DCT;
      // Blocks without levels stay so: giving them some costs more than it gains (measured).
      if (d.eob[0][u] == 0 || !two_d(type)) return;
      // Chroma that stays as it is needs the type it has.
      if (u == unit && uv_fixed) return;
      if (!tb_pred(0, tc * 4, tr * 4, tx, type, d.eob[0][u], requant_pred_[0])) return;
      int best_type = type;
      if (types && e.cfg_.inter_tx_rd && tx <= 4) {
        double rd;
        best_type = tb_best_type(tc * 4, tr * 4, tx, bl, requant_pred_[0], type, &rd);
        d.txt[u] = (uint8_t)best_type;
      }
      d.eob[0][u] = (uint16_t)tb_requant(0, tc * 4, tr * 4, tx, bl, best_type, requant_pred_[0]);
    });
    const int uv_type = types ? av1c_uv_inter_tx_type(d.txt[unit], d.eob[0][unit], bl - 3, 0, mask) : DCT_DCT;
    for (int p = 1; p <= 2; p++)
      if (uv_ok[p - 1]) d.eob[p][unit] = (uint16_t)tb_requant(p, c * 2, r * 2, cn, cn, uv_type, requant_pred_[p]);
  }

  // Every inter block of the superblock at (r, c).
  void requant_sb(int r, int c) {
    const InterData& d = *e.inter_;
    for (int uy = r >> 1; uy < av1c_min((r >> 1) + 8, d.h8); uy++)
      for (int ux = c >> 1; ux < av1c_min((c >> 1) + 8, d.w8); ux++) {
        const int bl = d.blk[(size_t)uy * d.w8 + ux], m = (1 << (bl - 3)) - 1;
        if (!(ux & m) && !(uy & m)) requant_block(uy * 2, ux * 2, bl);
      }
  }

  // ---- inter blocks decided here (inter_rd) --------------------------------------
  //
  // The references of the frame are on the host (Encoder::mc_ref_), so a
  // square can be predicted here with any vector, exactly as the pixel stage
  // and the decoder do it (ik_predict_piece). ird_node uses that to offer a
  // square more inter blocks than the one the pixel stage made of it: the
  // vectors the decoder's list holds for it (which cost the fewest bits),
  // the zero vector, and those of the blocks inside it or around it. A
  // candidate is coded like the blocks of requant_block, into InterData and
  // the picture, where the coder that writes the tile reads it.

  struct InterCand {
    int16_t mv[2], mv2[2];  // row, col in 1/8 sample; mv2 into reference 1 of a compound block
    uint8_t ref;            // 0, 1, or 2: the mean of both
    uint8_t filt;           // its interpolation filter
    uint8_t obmc;           // blended with the predictions of the vectors above and to the left
    uint8_t mask;           // a compound block: InterData::mask
    bool same(const InterCand& o) const {
      return ref == o.ref && filt == o.filt && obmc == o.obmc && mask == o.mask && mv[0] == o.mv[0] && mv[1] == o.mv[1] &&
             (ref != 2 || (mv2[0] == o.mv2[0] && mv2[1] == o.mv2[1]));
    }
  };
  enum { IRD_CANDS = 6, IRD_LIST = 24 };

  // What the unit u of InterData predicts with.
  InterCand unit_cand(size_t u) const {
    const InterData& d = *e.inter_;
    const int frame_filt = d.filt[(size_t)d.w8 * d.h8];
    InterCand k{};
    k.ref = (uint8_t)(d.comp && d.ref[u] == 2 ? 2 : (d.refs > 1 && d.ref[u] == 1 ? 1 : 0));
    k.mv[0] = d.mv[u * 2], k.mv[1] = d.mv[u * 2 + 1];
    if (k.ref == 2) k.mv2[0] = d.mv2[u * 2], k.mv2[1] = d.mv2[u * 2 + 1];
    k.filt = (uint8_t)(frame_filt == 4 ? d.filt[u] : frame_filt);
    k.obmc = 0;
    k.mask = 0;  // (the pixel stage makes no such blocks)
    return k;
  }

  // ---- compound blocks that blend with a mask ----
  //
  // In place of the mean of its two predictions such a block takes, sample
  // by sample, m / 64 of the first and the rest of the second: m from a wedge
  // (a fixed pattern that cuts the block along a line, 16 per block shape and
  // either side first) or from how far the two predictions are apart
  // (COMPOUND_DIFFWTD). Chroma takes the mean of the luma weights.

  struct WedgeTables {
    uint8_t master[6][64][64];
    struct Wedge {
      uint8_t dir, xoff, yoff, flip;
    } w[3][3][16];  // by log2 width - 3, log2 height - 3
    WedgeTables() {
      enum { H = 0, V = 1, O27 = 2, O63 = 3, O117 = 4, O153 = 5 };
      // initialise_wedge_mask_table (7.11.3.11).
      for (int j = 0; j < 64; j++) {
        int shift = 16;
        for (int i = 0; i < 64; i += 2) {
          master[O63][i][j] = spec::Wedge_Master_Oblique_Even[av1c_clamp(j - shift, 0, 63)];
          shift -= 1;
          master[O63][i + 1][j] = spec::Wedge_Master_Oblique_Odd[av1c_clamp(j - shift, 0, 63)];
          master[V][i][j] = master[V][i + 1][j] = spec::Wedge_Master_Vertical[j];
        }
      }
      for (int i = 0; i < 64; i++)
        for (int j = 0; j < 64; j++) {
          const uint8_t msk = master[O63][i][j];
          master[O27][j][i] = msk;
          master[O117][i][63 - j] = (uint8_t)(64 - msk);
          master[O153][63 - j][i] = (uint8_t)(64 - msk);
          master[H][j][i] = master[V][i][j];
        }
      // Wedge_Codebook: blocks higher than wide, wider than high, square.
      static const uint8_t book[3][16][3] = {
          {{O27, 4, 4}, {O63, 4, 4}, {O117, 4, 4}, {O153, 4, 4}, {H, 4, 2}, {H, 4, 4}, {H, 4, 6}, {V, 4, 4},
           {O27, 4, 2}, {O27, 4, 6}, {O153, 4, 2}, {O153, 4, 6}, {O63, 2, 4}, {O63, 6, 4}, {O117, 2, 4}, {O117, 6, 4}},
          {{O27, 4, 4}, {O63, 4, 4}, {O117, 4, 4}, {O153, 4, 4}, {V, 2, 4}, {V, 4, 4}, {V, 6, 4}, {H, 4, 4},
           {O27, 4, 2}, {O27, 4, 6}, {O153, 4, 2}, {O153, 4, 6}, {O63, 2, 4}, {O63, 6, 4}, {O117, 2, 4}, {O117, 6, 4}},
          {{O27, 4, 4}, {O63, 4, 4}, {O117, 4, 4}, {O153, 4, 4}, {H, 4, 2}, {H, 4, 6}, {V, 2, 4}, {V, 6, 4},
           {O27, 4, 2}, {O27, 4, 6}, {O153, 4, 2}, {O153, 4, 6}, {O63, 2, 4}, {O63, 6, 4}, {O117, 2, 4}, {O117, 6, 4}}};
      for (int wl = 3; wl <= 5; wl++)
        for (int hl = 3; hl <= 5; hl++) {
          const int W = 1 << wl, Hh = 1 << hl, shape = hl > wl ? 0 : (hl < wl ? 1 : 2);
          for (int k = 0; k < 16; k++) {
            Wedge& x = w[wl - 3][hl - 3][k];
            x.dir = book[shape][k][0];
            x.xoff = (uint8_t)(32 - ((book[shape][k][1] * W) >> 3));
            x.yoff = (uint8_t)(32 - ((book[shape][k][2] * Hh) >> 3));
            int sum = 0;
            for (int i = 0; i < W; i++) sum += master[x.dir][x.yoff][x.xoff + i];
            for (int i = 1; i < Hh; i++) sum += master[x.dir][x.yoff + i][x.xoff];
            x.flip = (sum + (W + Hh - 1) / 2) / (W + Hh - 1) < 32;
          }
        }
    }
  };
  static const WedgeTables& wedges() {
    static const WedgeTables t;
    return t;
  }
  // Blocks of this size may blend along a wedge (Wedge_Bits).
  static bool has_wedge(int wl, int hl) { return wl <= 5 && hl <= 5; }

  alignas(32) int16_t pair_[2][64 * 64];  // the two predictions of a compound block before they are rounded
  uint8_t cmask_[64 * 64];                // the luma weights of the block being predicted

  // The predictions of the w x h samples at (x, y) of plane pl from the two
  // references of the compound candidate k, as the mean and the blends take
  // them (stride 64).
  void mc_pair(int pl, int x, int y, int w, int h, const InterCand& k, int16_t* qa, int16_t* qb) {
    const int m = pl ? 1 : 2;
    const int fx = ik_fidx(k.filt, w <= 4), fy = ik_fidx(k.filt, h <= 4);
    const Plane& a = e.mc_ref_[0]->p[pl];
    const Plane& b = e.mc_ref_[1]->p[pl];
    const int ax = k.mv[1] * m, ay = k.mv[0] * m, bx = k.mv2[1] * m, by = k.mv2[0] * m;
#ifdef AV1C_AVX2
    if (e.avx2_) {
      av1c_mc16_avx2(a.data.data(), a.stride, a.width - 1, a.height - 1, x, y, w, h, ax, ay, ik_subpel(fx, ax & 15),
                     ik_subpel(fy, ay & 15), qa);
      av1c_mc16_avx2(b.data.data(), b.stride, b.width - 1, b.height - 1, x, y, w, h, bx, by, ik_subpel(fx, bx & 15),
                     ik_subpel(fy, by & 15), qb);
      return;
    }
#endif
    av1c_mc16_scalar(a.data.data(), a.stride, a.width - 1, a.height - 1, x, y, w, h, ax, ay, ik_subpel(fx, ax & 15),
                     ik_subpel(fy, ay & 15), qa);
    av1c_mc16_scalar(b.data.data(), b.stride, b.width - 1, b.height - 1, x, y, w, h, bx, by, ik_subpel(fx, bx & 15),
                     ik_subpel(fy, by & 15), qb);
  }

  // cmask_ for a luma block w x h with the mask `mask` (the wedge mask and
  // difference weight mask processes); qa and qb are its two predictions.
  void mask_build(int w, int h, int mask, const int16_t* qa, const int16_t* qb) {
    const int flag = (mask >> 4) & 1;
    if (mask & 0x20) {
      const WedgeTables& t = wedges();
      const WedgeTables::Wedge& x = t.w[msb((unsigned)w) - 3][msb((unsigned)h) - 3][mask & 15];
      for (int i = 0; i < h; i++) {
        const uint8_t* mm = t.master[x.dir][x.yoff + i] + x.xoff;
        if (flag == x.flip) memcpy(cmask_ + i * 64, mm, w);
        else
          for (int j = 0; j < w; j++) cmask_[i * 64 + j] = (uint8_t)(64 - mm[j]);
      }
      return;
    }
    for (int i = 0; i < h; i++)
      for (int j = 0; j < w; j++) {
        const int diff = (av1c_abs(qa[i * 64 + j] - qb[i * 64 + j]) + 8) >> 4;
        const int m = av1c_min(38 + diff / 16, 64);
        cmask_[i * 64 + j] = (uint8_t)(flag ? 64 - m : m);
      }
  }

  // The mask blend process for the w x h samples of a plane, with cmask_.
  void mask_blend(int pl, int w, int h, const int16_t* qa, const int16_t* qb, uint8_t* out) const {
    for (int i = 0; i < h; i++)
      for (int j = 0; j < w; j++) {
        const uint8_t* mk = cmask_ + (pl ? 2 * i * 64 + 2 * j : i * 64 + j);
        const int m = pl ? (mk[0] + mk[1] + mk[64] + mk[65] + 2) >> 2 : mk[0];
        out[i * 64 + j] = (uint8_t)av1c_clamp((m * qa[i * 64 + j] + (64 - m) * qb[i * 64 + j] + 512) >> 10, 0, 255);
      }
  }

  // Predicts the w x h samples at (x, y) of plane pl (w and h multiples of 4)
  // with the candidate k, to out with stride 64. A direction in which the
  // region has at most 4 samples takes the short filters.
  void mc_rect(int pl, int x, int y, int w, int h, const InterCand& k, uint8_t* out) {
    const int m = pl ? 1 : 2;  // vectors in 1/16 sample of the plane
    const int fx = ik_fidx(k.filt, w <= 4), fy = ik_fidx(k.filt, h <= 4);
    const Plane& a = e.mc_ref_[k.ref == 1 ? 1 : 0]->p[pl];
    const Plane& b = e.mc_ref_[1]->p[pl];
    const int ax = k.mv[1] * m, ay = k.mv[0] * m;
    if (k.ref == 2 && k.mask) {
      // (Luma first: chroma takes its weights from those of luma.)
      mc_pair(pl, x, y, w, h, k, pair_[0], pair_[1]);
      if (pl == 0) mask_build(w, h, k.mask, pair_[0], pair_[1]);
      return mask_blend(pl, w, h, pair_[0], pair_[1], out);
    }
    if (k.ref == 2) {
      alignas(32) int16_t qa[64 * 64], qb[64 * 64];
      const int bx = k.mv2[1] * m, by = k.mv2[0] * m;
#ifdef AV1C_AVX2
      if (e.avx2_) {
        av1c_mc16_avx2(a.data.data(), a.stride, a.width - 1, a.height - 1, x, y, w, h, ax, ay,
                       ik_subpel(fx, ax & 15), ik_subpel(fy, ay & 15), qa);
        av1c_mc16_avx2(b.data.data(), b.stride, b.width - 1, b.height - 1, x, y, w, h, bx, by,
                       ik_subpel(fx, bx & 15), ik_subpel(fy, by & 15), qb);
        av1c_mc_mean_avx2(qa, qb, w, h, out, 64);
        return;
      }
#endif
      av1c_mc16_scalar(a.data.data(), a.stride, a.width - 1, a.height - 1, x, y, w, h, ax, ay,
                       ik_subpel(fx, ax & 15), ik_subpel(fy, ay & 15), qa);
      av1c_mc16_scalar(b.data.data(), b.stride, b.width - 1, b.height - 1, x, y, w, h, bx, by,
                       ik_subpel(fx, bx & 15), ik_subpel(fy, by & 15), qb);
      av1c_mc_mean_scalar(qa, qb, w, h, out, 64);
      return;
    }
#ifdef AV1C_AVX2
    if (e.avx2_)
      return av1c_mc_avx2(a.data.data(), a.stride, a.width - 1, a.height - 1, x, y, w, h, ax, ay,
                          ik_subpel(fx, ax & 15), ik_subpel(fy, ay & 15), out, 64);
#endif
    av1c_mc_scalar(a.data.data(), a.stride, a.width - 1, a.height - 1, x, y, w, h, ax, ay, ik_subpel(fx, ax & 15),
                   ik_subpel(fy, ay & 15), out, 64);
  }

  // ---- overlapped motion compensation ----
  //
  // An OBMC block blends its prediction, near its top and left edges, with
  // what the vectors of the blocks above and to the left predict there. Those
  // predictions do not depend on the block's own vector, so a block makes
  // them once (obmc_build) for all its candidates.

  // has_overlappable_candidates: a block above or to the left is an inter
  // block. The block is 1 << wl samples wide and 1 << hl high.
  bool obmc_possible(int r, int c, int wl, int hl) {
    const int w4 = 1 << (wl - 2), h4 = 1 << (hl - 2);
    if (is_inside(r - 1, c))
      for (int x4 = c; x4 < av1c_min(e.mi_cols_, c + w4); x4 += 2)
        if (mi(e.mi_ref_, r - 1, x4 | 1) > INTRA_FRAME) return true;
    if (is_inside(r, c - 1))
      for (int y4 = r; y4 < av1c_min(e.mi_rows_, r + h4); y4 += 2)
        if (mi(e.mi_ref_, y4 | 1, c - 1) > INTRA_FRAME) return true;
    return false;
  }

  struct ObmcLayers {
    // Per plane: what the blocks above predict for the top rows of the
    // block (ah of them; 0: nothing) and which columns have it; what the
    // blocks to the left predict for its left columns (lw) and which rows.
    uint8_t above[3][32 * 64], left[3][64 * 32 + 32];  // stride 64, stride 32
    uint64_t cols[3], rows[3];
    uint8_t ah[3], lw[3];
  };
  ObmcLayers obmc_[4];    // of the square being decided, by size
  ObmcLayers obmc_rect_;  // of the half of a square being decided

  // predict_overlap: the pw x ph samples at (x, y) of plane pl as the block
  // at MI position (nr, nc) predicts, with its first reference.
  void obmc_pred(int pl, int x, int y, int pw, int ph, int nr, int nc, uint8_t* out, int ostride) {
    const int m = pl ? 1 : 2, filt = mi(e.mi_filt_, nr, nc);
    const int dx = mi_mv(nr, nc)[1] * m, dy = mi_mv(nr, nc)[0] * m;
    const Plane& a = e.mc_ref_[mi(e.mi_ref_, nr, nc) == GOLDEN_FRAME ? 1 : 0]->p[pl];
    const int16_t* fh = ik_subpel(ik_fidx(filt, pw <= 4), dx & 15);
    const int16_t* fv = ik_subpel(ik_fidx(filt, ph <= 4), dy & 15);
#ifdef AV1C_AVX2
    if (e.avx2_) return av1c_mc_avx2(a.data.data(), a.stride, a.width - 1, a.height - 1, x, y, pw, ph, dx, dy, fh, fv, out, ostride);
#endif
    av1c_mc_scalar(a.data.data(), a.stride, a.width - 1, a.height - 1, x, y, pw, ph, dx, dy, fh, fv, out, ostride);
  }

  void obmc_build(int r, int c, int wl, int hl, ObmcLayers& L) {
    const int w4 = 1 << (wl - 2), h4 = 1 << (hl - 2);
    for (int pl = 0; pl < 3; pl++) {
      const int ss = pl > 0, w = (1 << wl) >> ss, h = (1 << hl) >> ss;
      L.cols[pl] = L.rows[pl] = 0;
      L.ah[pl] = L.lw[pl] = 0;
      // From above: not for a block of the plane smaller than 8x8.
      if (is_inside(r - 1, c) && w >= 8 && h >= 8) {
        const int ph = av1c_min(h >> 1, 32 >> ss), limit = av1c_min(4, wl - 2);
        int count = 0;
        for (int x4 = c; count < limit && x4 < av1c_min(e.mi_cols_, c + w4);) {
          const int cc = x4 | 1, step4 = av1c_clamp(1 << (mi(e.mi_bl_, r - 1, cc) - 2), 2, 16);
          if (mi(e.mi_ref_, r - 1, cc) > INTRA_FRAME) {
            count++;
            const int px = ((x4 - c) * 4) >> ss, pw = av1c_min(av1c_min(w, (step4 * 4) >> ss), w - px);
            obmc_pred(pl, (x4 * 4) >> ss, (r * 4) >> ss, pw, ph, r - 1, cc, L.above[pl] + px, 64);
            L.cols[pl] |= (pw >= 64 ? ~0ull : ((1ull << pw) - 1)) << px;
            L.ah[pl] = (uint8_t)ph;
          }
          x4 += step4;
        }
      }
      if (is_inside(r, c - 1)) {
        const int pw = av1c_min(w >> 1, 32 >> ss), limit = av1c_min(4, hl - 2);
        int count = 0;
        for (int y4 = r; count < limit && y4 < av1c_min(e.mi_rows_, r + h4);) {
          const int cr = y4 | 1, step4 = av1c_clamp(1 << (mi(e.mi_bh_, cr, c - 1) - 2), 2, 16);
          if (mi(e.mi_ref_, cr, c - 1) > INTRA_FRAME) {
            count++;
            const int py = ((y4 - r) * 4) >> ss, ph = av1c_min(av1c_min(h, (step4 * 4) >> ss), h - py);
            obmc_pred(pl, (c * 4) >> ss, (y4 * 4) >> ss, pw, ph, cr, c - 1, L.left[pl] + py * 32, 32);
            L.rows[pl] |= (ph >= 64 ? ~0ull : ((1ull << ph) - 1)) << py;
            L.lw[pl] = (uint8_t)pw;
          }
          y4 += step4;
        }
      }
    }
  }

  static const uint8_t* obmc_mask(int length) {
    return length == 2 ? spec::Obmc_Mask_2
                       : (length == 4 ? spec::Obmc_Mask_4
                                      : (length == 8 ? spec::Obmc_Mask_8 : (length == 16 ? spec::Obmc_Mask_16 : spec::Obmc_Mask_32)));
  }

  // The overlap blending of the predictions of a block (pr, stride 64;
  // planes that are null are left out): from above, then from the left.
  void obmc_apply(int wl, int hl, const ObmcLayers& L, uint8_t* const pr[3]) {
    for (int pl = 0; pl < 3; pl++) {
      if (!pr[pl]) continue;
      const int ss = pl > 0, w = (1 << wl) >> ss, h = (1 << hl) >> ss;
      uint8_t* p = pr[pl];
      if (L.ah[pl]) {
        const uint8_t* m = obmc_mask(L.ah[pl]);
        for (int i = 0; i < L.ah[pl]; i++)
          for (int j = 0; j < w; j++)
            if ((L.cols[pl] >> j) & 1)
              p[i * 64 + j] = (uint8_t)((m[i] * p[i * 64 + j] + (64 - m[i]) * L.above[pl][i * 64 + j] + 32) >> 6);
      }
      if (L.lw[pl]) {
        const uint8_t* m = obmc_mask(L.lw[pl]);
        for (int i = 0; i < h; i++)
          if ((L.rows[pl] >> i) & 1)
            for (int j = 0; j < L.lw[pl]; j++)
              p[i * 64 + j] = (uint8_t)((m[j] * p[i * 64 + j] + (64 - m[j]) * L.left[pl][i * 32 + j] + 32) >> 6);
      }
    }
  }

  // The prediction of the block 1 << wl samples wide and 1 << hl high at MI
  // position (r, c) as the block k: luma to out[0], chroma to out[1] and
  // out[2] (when given). L: the layers of the block, for an OBMC block.
  void mc_block(int r, int c, int wl, int hl, const InterCand& k, uint8_t* const out[3], const ObmcLayers* L) {
    mc_rect(0, c * 4, r * 4, 1 << wl, 1 << hl, k, out[0]);
    for (int pl = 1; pl < 3; pl++)
      if (out[pl]) mc_rect(pl, c * 2, r * 2, 1 << (wl - 1), 1 << (hl - 1), k, out[pl]);
    if (k.obmc) obmc_apply(wl, hl, *L, out);
  }

  // The transformed difference between the source and a luma prediction (in
  // `pr`, stride 64) over the units of the block that are in the frame.
  uint32_t inter_satd(int r, int c, int wl, int hl, const uint8_t* pr) const {
    const InterData& d = *e.inter_;
    const Plane& sp = src.p[0];
    const int ux0 = c >> 1, uy0 = r >> 1;
    uint32_t sum = 0;
    for (int v = 0; v < av1c_min(1 << (hl - 3), d.h8 - uy0); v++)
      for (int u = 0; u < av1c_min(1 << (wl - 3), d.w8 - ux0); u++)
        sum += satd_block(sp.row((uy0 + v) * 8) + (ux0 + u) * 8, sp.stride, pr + v * 8 * 64 + u * 8, 64, 8);
    return sum;
  }

  // InterData of the block, to s or back (see KeySnap).
  void inter_state(KeySnap& s, int r, int c, int wl, int hl, bool save) {
    InterData& d = *e.inter_;
    const int ux0 = c >> 1, uy0 = r >> 1;
    const int w = av1c_min(1 << (wl - 3), d.w8 - ux0), h = av1c_min(1 << (hl - 3), d.h8 - uy0);
    auto copy = [save](void* snap, void* live, size_t bytes) {
      if (save) memcpy(snap, live, bytes);
      else memcpy(live, snap, bytes);
    };
    std::vector<uint8_t>* b8[8] = {&d.blk, &d.tx, &d.ref, &d.filt, &d.txt, &d.obmc, &d.part, &d.mask};
    for (int i = 0; i < h; i++) {
      const size_t at = (size_t)(uy0 + i) * d.w8 + ux0;
      for (int k = 0; k < 8; k++) copy(s.d8[k] + i * 8, b8[k]->data() + at, w);
      copy(s.dmv[0] + i * 16, d.mv.data() + at * 2, (size_t)w * 2 * sizeof(int16_t));
      copy(s.dmv[1] + i * 16, d.mv2.data() + at * 2, (size_t)w * 2 * sizeof(int16_t));
      for (int p = 0; p < 3; p++) copy(s.deob[p] + i * 8, d.eob[p].data() + at, (size_t)w * sizeof(uint16_t));
      copy(s.dsad + i * 8, d.sad.data() + at, (size_t)w * sizeof(uint32_t));
    }
    for (int p = 0; p < 3; p++) {
      const int ss = p > 0, W = (1 << wl) >> ss, H = (1 << hl) >> ss, x = (c * 4) >> ss, y = (r * 4) >> ss;
      const int stride = d.coef_stride[p], rows = (int)(d.coef[p].size() / (size_t)stride);
      int16_t* buf = s.dcoef + (p == 0 ? 0 : 64 * 64 + (p - 1) * 32 * 32);
      const int cw = av1c_min(W, stride - x), ch = av1c_min(H, rows - y);
      for (int i = 0; i < ch; i++)
        copy(buf + i * W, d.coef[p].data() + (size_t)(y + i) * stride + x, (size_t)cw * sizeof(int16_t));
    }
  }

  // compute_tx_type of the chroma transform blocks of the inter block at
  // `unit`, which is 1 << wl luma samples wide and 1 << hl high.
  int uv_tx_type(size_t unit, int wl, int hl) const {
    const InterData& d = *e.inter_;
    if (e.reduced_tx_set() || !d.eob[0][unit]) return DCT_DCT;
    const int set = av1c_inter_tx_set_wh(wl - 1, hl - 1, 0);
    return av1c_inter_type_in_set(tx_type_tables().inter_mask, set, d.txt[unit]) ? d.txt[unit] : DCT_DCT;
  }

  // What txfm_split costs a block cut from a square of side 1 << bl (twice as
  // long as it is wide) with one transform block (two = false) or two square
  // ones, with neighbours whose transforms are no smaller.
  double rect_tx_flags_cost(int bl, bool two) {
    auto cost = [](const uint16_t* icdf, int sym) { return (double)SymbolEncoder::cost_q8(icdf, sym); };
    const uint16_t* top = cdf.txfm_split[(TX_64X64 - (bl - 2)) * 6];
    if (!two) return cost(top, 0);
    return cost(top, 1) + 2 * cost(cdf.txfm_split[3 + (TX_64X64 - (bl - 2)) * 6], 0);
  }

  // Calls f(row, col, wl, hl) for the luma transform blocks of the inter
  // block 1 << wl samples wide and 1 << hl high at (r, c) whose InterData
  // transform size is tx: those of a square as for_each_tb; of the other
  // blocks the one block (tx is the longer side) or two squares.
  template <class F>
  void for_each_luma_tb(int r, int c, int wl, int hl, int tx, F f) {
    if (wl == hl) return for_each_tb(r, c, wl, tx, [&](int tr, int tc) { f(tr, tc, tx, tx); });
    if (tx == av1c_max(wl, hl)) return f(r, c, wl, hl);
    const int s = av1c_min(wl, hl), s4 = 1 << (s - 2);
    f(r, c, s, s);
    f(r + (hl > wl ? s4 : 0), c + (wl > hl ? s4 : 0), s, s);
  }

  // Makes the block 1 << wl samples wide and 1 << hl high at MI position
  // (r, c) the inter block k (a square, or half of one): predicts it,
  // chooses its luma transform size and types and its levels by what they
  // cost, and leaves the block in InterData and the picture. `fast` (1 or
  // 2): the luma transforms are DCTs (2: and of the largest size only),
  // which is enough to compare candidates. L: see mc_block.
  void inter_make(int r, int c, int wl, int hl, const InterCand& k, const ObmcLayers* L, int fast = 0) {
    InterData& d = *e.inter_;
    const int bl = av1c_max(wl, hl), W = 1 << wl, H = 1 << hl, ux0 = c >> 1, uy0 = r >> 1;
    const int part = wl > hl ? 1 : (hl > wl ? 2 : 0);
    const int uw = av1c_min(1 << (wl - 3), d.w8 - ux0), uh = av1c_min(1 << (hl - 3), d.h8 - uy0);
    const size_t unit = (size_t)uy0 * d.w8 + ux0;
    uint8_t* pr[3] = {requant_block_pred_, requant_pred_[1], requant_pred_[2]};
    mc_block(r, c, wl, hl, k, pr, L);
    for (int v = 0; v < uh; v++)
      for (int u = 0; u < uw; u++) {
        const size_t q = (size_t)(uy0 + v) * d.w8 + ux0 + u;
        d.blk[q] = (uint8_t)bl;
        d.part[q] = (uint8_t)part;
        d.ref[q] = k.ref;
        d.filt[q] = k.filt;
        d.obmc[q] = k.obmc;
        d.mask[q] = k.ref == 2 ? k.mask : (uint8_t)0;
        d.txt[q] = DCT_DCT;
        d.mv[q * 2] = k.mv[0], d.mv[q * 2 + 1] = k.mv[1];
        d.mv2[q * 2] = k.ref == 2 ? k.mv2[0] : (int16_t)0, d.mv2[q * 2 + 1] = k.ref == 2 ? k.mv2[1] : (int16_t)0;
        for (int p = 0; p < 3; p++) d.eob[p][q] = 0;
        d.sad[q] = 0;
      }
    // The picture starts as the prediction: the transform blocks then add to it.
    uint32_t sad = 0;
    for (int p = 0; p < 3; p++) {
      Plane& rec = e.recon_.p[p];
      const int ss = p > 0, x = (c * 4) >> ss, y = (r * 4) >> ss;
      const int w = av1c_min(W >> ss, rec.stride - x), h = av1c_min(H >> ss, rec.rows - y);
      for (int i = 0; i < h; i++) memcpy(rec.row(y + i) + x, pr[p] + i * 64, w);
      if (p == 0)
        for (int i = 0; i < av1c_min(h, src.p[0].height - y); i++) {
          const uint8_t* sr = src.p[0].row(y + i) + x;
          for (int j = 0; j < av1c_min(w, src.p[0].width - x); j++) sad += (uint32_t)av1c_abs(sr[j] - pr[0][i * 64 + j]);
        }
    }
    d.sad[unit] = sad;
    // Luma: the transform size that costs least, each transform block with its best type.
    const double lambda = requant_lambda();
    double best = 1e300;
    int best_tx = bl;
    uint8_t best_types[64] = {}, cand_types[64] = {};
    const int smallest = part ? (e.cfg_.inter_tx_rd >= 2 && fast < 2 ? bl - 1 : bl)
                              : (e.cfg_.inter_tx_rd >= 2 && fast < 2 ? av1c_max(bl - 2, 3) : bl);
    for (int cand = bl; cand >= smallest; cand--) {
      double rd = lambda * (part ? rect_tx_flags_cost(bl, cand != bl) : tx_flags_cost(bl, cand));
      for_each_luma_tb(r, c, wl, hl, cand, [&](int tr, int tc, int twl, int thl) {
        double v;
        const uint8_t* tp = pr[0] + (tr - r) * 4 * 64 + (tc - c) * 4;
        const bool whole = twl == wl && thl == hl;
        int type = DCT_DCT;
        if (fast) tb_requant_wh(0, tc * 4, tr * 4, twl, thl, whole, DCT_DCT, tp, &v);
        else type = tb_best_type_wh(tc * 4, tr * 4, twl, thl, whole, tp, DCT_DCT, &v);
        cand_types[((tr - r) >> 1) * 8 + ((tc - c) >> 1)] = (uint8_t)type;
        rd += v;
      });
      if (rd < best) {
        best = rd, best_tx = cand;
        memcpy(best_types, cand_types, sizeof(best_types));
      }
    }
    for (int v = 0; v < uh; v++) memset(&d.tx[(size_t)(uy0 + v) * d.w8 + ux0], best_tx, uw);
    for_each_luma_tb(r, c, wl, hl, best_tx, [&](int tr, int tc, int twl, int thl) {
      const size_t u = (size_t)(tr >> 1) * d.w8 + (tc >> 1);
      d.txt[u] = best_types[((tr - r) >> 1) * 8 + ((tc - c) >> 1)];
      d.eob[0][u] = (uint16_t)tb_requant_wh(0, tc * 4, tr * 4, twl, thl, twl == wl && thl == hl, d.txt[u],
                                            pr[0] + (tr - r) * 4 * 64 + (tc - c) * 4);
    });
    const int uv_type = uv_tx_type(unit, wl, hl);
    for (int p = 1; p <= 2; p++)
      d.eob[p][unit] = (uint16_t)tb_requant_wh(p, c * 2, r * 2, wl - 1, hl - 1, true, uv_type, pr[p]);
  }

  // The inter blocks worth coding on trial for the square of side 1 << bl at
  // (r, c), where the pixel stage made blocks of side 1 << ibl: at most
  // inter_rd of them, the most promising first, to `out`. Their order comes
  // from the transformed difference of the luma prediction and a guess of
  // their bits; one must come within inter_rd_gate of what is there now.
  // When the square is part of a larger block (ibl > bl) that block's
  // prediction comes first, whatever the gate. Call with the state the
  // square is coded from: the vectors of the list depend on it.
  int inter_cands(int r, int c, int bl, int ibl, InterCand* out) {
    return inter_cands(r, c, bl, bl, ibl, out, obmc_[bl - 3], av1c_min(e.cfg_.inter_rd, (int)IRD_CANDS - 1));
  }
  // The same for a block 1 << wl samples wide and 1 << hl high, at most
  // `most` of them; L takes the layers of its OBMC candidates. Half of a
  // square has ibl 0: what is there now are the blocks the pixel stage made
  // of its units.
  int inter_cands(int r, int c, int wl, int hl, int ibl, InterCand* out, ObmcLayers& L, int most) {
    const EncoderConfig& cfg = e.cfg_;
    const InterData& d = *e.inter_;
    const int bl = av1c_max(wl, hl), nw8 = 1 << (wl - 3), nh8 = 1 << (hl - 3), ux0 = c >> 1, uy0 = r >> 1;
    const size_t unit = (size_t)uy0 * d.w8 + ux0;
    InterCand list[IRD_LIST];
    int n = 0;
    auto add = [&](const InterCand& k) {
      for (int i = 0; i < n; i++)
        if (list[i].same(k)) return;
      if (n < IRD_LIST) list[n++] = k;
    };
    // What is at the origin: the block itself, the block the square is part
    // of, or the first of the blocks inside it; then the other quarters.
    add(unit_cand(unit));
    int blocks = 1;
    if (ibl < bl) {
      for (int oy = 0; oy < nh8; oy += av1c_max(nh8 >> 1, 1))
        for (int ox = 0; ox < nw8; ox += av1c_max(nw8 >> 1, 1))
          if (ux0 + ox < d.w8 && uy0 + oy < d.h8) add(unit_cand((size_t)(uy0 + oy) * d.w8 + ux0 + ox));
      blocks = 0;
      for (int uy = uy0; uy < av1c_min(uy0 + nh8, d.h8); uy++)
        for (int ux = ux0; ux < av1c_min(ux0 + nw8, d.w8); ux++) {
          const int m = (1 << (d.blk[(size_t)uy * d.w8 + ux] - 3)) - 1;
          blocks += !(ux & m) && !(uy & m);
        }
    }
    // The lists of the decoder, per kind of reference, and the zero vector.
    MvStack st[3];
    const int kinds = d.comp ? 3 : (d.refs > 1 ? 2 : 1);
    for (int t = 0; t < kinds; t++) {
      stack_ref = t == 1 ? GOLDEN_FRAME : LAST_FRAME;
      stack_ref2 = t == 2 ? GOLDEN_FRAME : 0;
      find_mv_stack(r, c, wl, hl, st[t]);
      InterCand k{};
      k.ref = (uint8_t)t;
      k.filt = list[0].filt;
      for (int i = 0; i < 3 && (i < 2 || i < st[t].num); i++) {
        memcpy(k.mv, st[t].mv[i], sizeof(k.mv));
        if (t == 2) memcpy(k.mv2, st[t].mv2[i], sizeof(k.mv2));
        add(k);
      }
      k.mv[0] = k.mv[1] = k.mv2[0] = k.mv2[1] = 0;
      add(k);
    }
    // A guess of the bits of the mode and the vectors.
    auto bits = [&](const InterCand& k) {
      const MvStack& s = st[k.ref];
      const bool comp = k.ref == 2;
      auto same = [&](int i) {
        return s.mv[i][0] == k.mv[0] && s.mv[i][1] == k.mv[1] &&
               (!comp || (s.mv2[i][0] == k.mv2[0] && s.mv2[i][1] == k.mv2[1]));
      };
      const float base = k.ref ? 2.0f : 0.5f;
      if (same(0)) return base + 1;
      for (int i = 1; i < 4 && (i < 2 || i < s.num); i++)
        if (same(i)) return base + 2 + i;
      if (!(k.mv[0] | k.mv[1]) && (!comp || !(k.mv2[0] | k.mv2[1]))) return base + 2;
      int least = 1 << 30;
      for (int i = 0; i < av1c_min(av1c_max(s.num, 1), 3); i++) {
        int b = ik_mv_bits(k.mv[0] - s.mv[i][0]) + ik_mv_bits(k.mv[1] - s.mv[i][1]) + i;
        if (comp) b += ik_mv_bits(k.mv2[0] - s.mv2[i][0]) + ik_mv_bits(k.mv2[1] - s.mv2[i][1]);
        least = av1c_min(least, b);
      }
      return base + 3 + (float)least;
    };
    uint8_t* buf = requant_pred_[0];
    float est[IRD_LIST];
    auto measure = [&](const InterCand& k) {
      mc_rect(0, c * 4, r * 4, 1 << wl, 1 << hl, k, buf);
      return (float)inter_satd(r, c, wl, hl, buf) + lambda_sad * bits(k);
    };
    for (int i = 0; i < n; i++) est[i] = measure(list[i]);
    // The most promising vector into one reference, moved by fractions of a
    // sample for as long as that helps: the pixel stage chose it for other
    // squares, or the decoder's list holds it for other blocks.
    // The two best single vectors and the best pair, by steps from half a
    // sample down, at most twice each (more of either gains nothing: measured).
    const int xstep = 4, xrounds = 2, xtop = 2;
    const int xcomp = cfg.inter_rd_search >= 2 ? 1 : 0, xcross = xcomp;
    if (cfg.inter_rd_search >= 1) {
      bool tried[IRD_LIST] = {};
      for (int start = 0; start < xtop + xcomp && n < IRD_LIST; start++) {
        const bool comp = start >= xtop;
        // Before the compound vectors: the best vector into each reference, together.
        if (comp && xcross && kinds == 3) {
          int b0 = -1, b1 = -1;
          for (int i = 0; i < n; i++) {
            if (list[i].ref == 0 && (b0 < 0 || est[i] < est[b0])) b0 = i;
            if (list[i].ref == 1 && (b1 < 0 || est[i] < est[b1])) b1 = i;
          }
          if (b0 >= 0 && b1 >= 0) {
            InterCand k = list[b0];
            k.ref = 2;
            memcpy(k.mv2, list[b1].mv, sizeof(k.mv2));
            bool dup = false;
            for (int i = 0; i < n; i++) dup |= list[i].same(k);
            if (!dup) est[n] = measure(k), list[n++] = k;
          }
        }
        const int n0 = n;
        int from = -1;
        for (int i = 0; i < n0; i++)
          if (!tried[i] && (list[i].ref == 2) == comp && (from < 0 || est[i] < est[from])) from = i;
        if (from < 0) continue;
        tried[from] = true;
        InterCand k = list[from];
        float ke = est[from];
        for (int step = xstep; step >= (e.hp_ ? 1 : 2); step >>= 1)
          for (int round = 0; round < xrounds; round++) {
            InterCand bk = k;
            float be = ke;
            for (int dir = 0; dir < (comp ? 8 : 4); dir++) {
              InterCand t = k;
              int16_t& v = (dir & 4 ? t.mv2 : t.mv)[(dir >> 1) & 1];
              v = (int16_t)(v + (dir & 1 ? step : -step));
              if (av1c_abs(v) > 8000) continue;
              const float te = measure(t);
              if (te < be) be = te, bk = t;
            }
            if (be >= ke) break;
            k = bk, ke = be;
          }
        if (ke < est[from]) {
          bool dup = false;
          for (int i = 0; i < n; i++) dup |= list[i].same(k);
          if (!dup) est[n] = ke, list[n++] = k;
        }
      }
    }
    // The most promising pairs with a mask, where that predicts better than their mean.
    if (e.cfg_.masked_comp > 0 && kinds == 3) {
      bool tried[IRD_LIST] = {};
      const int W = 1 << wl, H = 1 << hl;
      for (int round = 0; round < 2; round++) {
        int from = -1;
        for (int i = 0; i < n; i++)
          if (!tried[i] && list[i].ref == 2 && !list[i].mask && (from < 0 || est[i] < est[from])) from = i;
        if (from < 0 || n >= IRD_LIST) break;
        tried[from] = true;
        InterCand k = list[from];
        mc_pair(0, c * 4, r * 4, W, H, k, pair_[0], pair_[1]);
        const float fixed = lambda_sad * bits(k);
        float be = est[from];
        int bm = 0;
        const int options = 2 + (e.cfg_.masked_comp > 1 && has_wedge(wl, hl) ? 32 : 0);
        for (int o = 0; o < options; o++) {
          const int mk = o < 2 ? 0x80 | (o << 4) : 0xA0 | (((o - 2) >> 4) << 4) | ((o - 2) & 15);
          mask_build(W, H, mk, pair_[0], pair_[1]);
          mask_blend(0, W, H, pair_[0], pair_[1], buf);
          const float me = (float)inter_satd(r, c, wl, hl, buf) + fixed + lambda_sad * (o < 2 ? 3.0f : 7.5f);
          if (me < be) be = me, bm = mk;
        }
        if (bm) {
          k.mask = (uint8_t)bm;
          tried[n] = true;
          est[n] = be, list[n++] = k;
        }
      }
    }
    // Each vector into one reference, as an OBMC block where that predicts better.
    if (e.obmc_ && obmc_possible(r, c, wl, hl)) {
      obmc_build(r, c, wl, hl, L);
      uint8_t* const planes[3] = {buf, nullptr, nullptr};
      const int n0 = n;
      for (int i = 0; i < n0; i++) {
        if (list[i].ref == 2) continue;
        InterCand k = list[i];
        k.obmc = 1;
        mc_block(r, c, wl, hl, k, planes, &L);
        const float oe = (float)inter_satd(r, c, wl, hl, buf) + lambda_sad * (bits(k) + 1.0f);
        if (oe >= est[i]) continue;
        if (i == 0 && ibl >= bl) {  // the pixel stage's block stays a candidate
          if (n < IRD_LIST) est[n] = oe, list[n++] = k;
        } else {
          est[i] = oe, list[i] = k;
        }
      }
    }
    // What is there now: the block, or the blocks inside the square.
    float now = est[0];
    if (ibl < bl) {
      for (int uy = uy0; uy < av1c_min(uy0 + nh8, d.h8); uy++)
        for (int ux = ux0; ux < av1c_min(ux0 + nw8, d.w8); ux++)
          mc_rect(0, ux * 8, uy * 8, 8, 8, unit_cand((size_t)uy * d.w8 + ux), buf + (uy - uy0) * 8 * 64 + (ux - ux0) * 8);
      now = (float)inter_satd(r, c, wl, hl, buf) + lambda_sad * 8.0f * (float)av1c_max(blocks, 1);
    }
    const float limit = now * cfg.inter_rd_gate + lambda_sad * 2.0f;
    int count = 0;
    bool used[IRD_LIST] = {};
    if (ibl >= bl) {
      used[0] = true;  // the block itself is there already; a larger block's part of it comes first
      if (ibl > bl) out[count++] = list[0];
    }
    for (int k = 0; k < most; k++) {
      int pick = -1;
      for (int i = 0; i < n; i++)
        if (!used[i] && est[i] <= limit && (pick < 0 || est[i] < est[pick])) pick = i;
      if (pick < 0) break;
      used[pick] = true;
      out[count++] = list[pick];
    }
    return count;
  }

  // intra_predict for a square block.
  void predict(int mode, int angle, int n, bool have_left, bool have_above, const uint8_t* above,
               const uint8_t* left, uint8_t* dst, int stride) {
#ifdef AV1C_AVX2
    if (e.avx2_ && intra_predict_avx2(mode, angle, n, have_left, have_above, above, left, dst, stride)) return;
#endif
    intra_predict(mode, angle, n, n, have_left, have_above, above, left, dst, stride);
  }

  // ---- chroma from luma ---------------------------------------------------------
  //
  // UV_CFL_PRED predicts a chroma block as its DC prediction plus alpha / 8
  // times what the reconstructed luma of the block has around its mean
  // (7.11.5). The luma block is one transform block, so all of it is there.

  // cfl_ac_ for the block at MI position (r, c) whose chroma blocks have side 1 << cn.
  void cfl_luma(int r, int c, int cn) {
    const Plane& rec = e.recon_.p[0];
    const int N = 1 << cn;
    int sum = 0;
    for (int i = 0; i < N; i++) {
      const uint8_t* a = rec.row(r * 4 + 2 * i) + c * 4;
      const uint8_t* b = a + rec.stride;
      for (int j = 0; j < N; j++) {
        const int v = (a[2 * j] + a[2 * j + 1] + b[2 * j] + b[2 * j + 1]) << 1;
        cfl_ac_[i * N + j] = (int16_t)v;
        sum += v;
      }
    }
    const int avg = av1c_round2(sum, 2 * cn);
    for (int k = 0; k < N * N; k++) cfl_ac_[k] = (int16_t)(cfl_ac_[k] - avg);
  }

  // Adds the luma part to a DC prediction.
  void cfl_add(int alpha, int n, uint8_t* dst, int stride) const {
    const int N = 1 << n;
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++) {
        const int v = alpha * cfl_ac_[i * N + j];
        const int scaled = v < 0 ? -((-v + 32) >> 6) : (v + 32) >> 6;
        dst[i * stride + j] = (uint8_t)av1c_clamp(dst[i * stride + j] + scaled, 0, 255);
      }
  }

  // read_cfl_alphas.
  static int cfl_joint_sign(const int* alpha) {
    auto sign = [](int a) { return a == 0 ? 0 : (a < 0 ? 1 : 2); };
    return sign(alpha[0]) * 3 + sign(alpha[1]) - 1;
  }
  void write_cfl(const int* alpha) {
    const int js = cfl_joint_sign(alpha), su = (js + 1) / 3, sv = (js + 1) % 3;
    ec.symbol(js, cdf.cfl_sign, 8);
    if (su) ec.symbol(av1c_abs(alpha[0]) - 1, cdf.cfl_alpha[(su - 1) * 3 + sv], 16);
    if (sv) ec.symbol(av1c_abs(alpha[1]) - 1, cdf.cfl_alpha[(sv - 1) * 3 + su], 16);
  }
  float cfl_bits(const int* alpha) {
    const int js = cfl_joint_sign(alpha), su = (js + 1) / 3, sv = (js + 1) % 3;
    float bits = symbol_bits(cdf.cfl_sign, js);
    if (su) bits += symbol_bits(cdf.cfl_alpha[(su - 1) * 3 + sv], av1c_abs(alpha[0]) - 1);
    if (sv) bits += symbol_bits(cdf.cfl_alpha[(sv - 1) * 3 + su], av1c_abs(alpha[1]) - 1);
    return bits;
  }
  // Whether the chroma of a block of side 1 << bl may use it; cfl_luma has
  // to follow the luma block then.
  bool cfl_allowed(int bl) const { return e.cfg_.cfl && bl <= 5; }

  // Predicts, transforms, quantizes and reconstructs the transform block of
  // side 1 << n at MI position (r, c) of the plane. Returns the end-of-block
  // position.
  int code_tb(int plane, int r, int c, int n, IntraChoice m, int tx_type, bool have_left,
              bool have_above, int32_t* lv) {
    Plane& rec = e.recon_.p[plane];
    const Plane& sp = src.p[plane];
    const int N = 1 << n;
    const int ss = plane > 0;
    const int x = (c * 4) >> ss, y = (r * 4) >> ss;
    build_edges(plane, r, c, n, have_left, have_above);
    uint8_t* dst = rec.row(y) + x;
    const bool cfl = plane > 0 && m.mode == UV_CFL_PRED;
    if (plane == 0 && m.fi)
      filter_intra_predict(m.fi - 1, n, edges[0].above + 16, edges[0].left + 16, dst, rec.stride);
    else
      predict_plane(plane, cfl ? DC_PRED : m.mode, m.angle, n, have_left, have_above, dst, rec.stride);
    if (cfl) cfl_add(cfl_alpha_[plane - 1], n, dst, rec.stride);
    {
      const int sub_r = (r & 15) >> ss, sub_c = (c & 15) >> ss, step = N >> 2;
      for (int i = 0; i < step; i++)
        for (int j = 0; j < step; j++) decoded(plane, sub_r + i, sub_c + j) = 1;
    }
    const uint8_t* s = sp.row(y) + x;
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++)
        resid[i * N + j] = (int16_t)(s[i * sp.stride + j] - dst[i * rec.stride + j]);
    const int tw = N > 32 ? 32 : N;
    const int shift = dq_shift_for(n);
    // With rdoq the levels start as the nearest ones and tb_rdoq lowers them.
    const bool rdoq = e.cfg_.intra_rdoq > 0 && !plain_quant_ && av1c_tx_class(tx_type) == TX_CLASS_2D;
    const int round_q8 = rdoq ? 128 : 96, round_one = rdoq ? 128 : e.cfg_.key_round;
    const uint16_t* scan = scan_tables().get(n);
    // A level of one gets a wider dead zone (round_one): it must be worth its bits.
#ifdef AV1C_AVX2
    if (n >= 3 && e.avx2_) {
      if (!av1c_fwd_txfm2d_avx2(resid, coef, tmp, n, tx_type)) av1c_fwd_txfm2d(resid, coef, tmp, n, tx_type);
      av1c_quantize_avx2(coef, lv, tw * tw, acq, shift, round_q8, round_one);
      lv[0] = av1c_quantize(coef[0], dcq, shift, round_q8);
      if (round_one != round_q8 && av1c_abs(lv[0]) == 1) lv[0] = av1c_quantize(coef[0], dcq, shift, round_one);
      int eob = tw * tw;
      while (eob > 0 && lv[scan[eob - 1]] == 0) eob--;
      if (rdoq) eob = tb_rdoq(plane, x, y, n, n, key_lambda_ * (double)e.cfg_.intra_rdoq, lv, eob);
      if (eob > 0) {
        av1c_dequantize_avx2(lv, dq, tw * tw, acq, shift);
        dq[0] = av1c_dequantize(lv[0], dcq, shift);
        if (!av1c_inv_txfm2d_add_avx2(dq, tmp, n, tx_type, dst, rec.stride))
          av1c_inv_txfm2d_add(dq, tmp, n, tx_type, dst, rec.stride);
      }
      return eob;
    }
#endif
    av1c_fwd_txfm2d(resid, coef, tmp, n, tx_type);
    lv[0] = av1c_quantize(coef[0], dcq, shift, round_q8);
    for (int k = 1; k < tw * tw; k++) lv[k] = av1c_quantize(coef[k], acq, shift, round_q8);
    if (round_one != round_q8)
      for (int k = 0; k < tw * tw; k++)
        if (av1c_abs(lv[k]) == 1) lv[k] = av1c_quantize(coef[k], k ? acq : dcq, shift, round_one);
    int eob = tw * tw;
    while (eob > 0 && lv[scan[eob - 1]] == 0) eob--;
    if (rdoq) eob = tb_rdoq(plane, x, y, n, n, key_lambda_ * (double)e.cfg_.intra_rdoq, lv, eob);
    if (eob > 0) {
      dq[0] = av1c_dequantize(lv[0], dcq, shift);
      for (int k = 1; k < tw * tw; k++) dq[k] = av1c_dequantize(lv[k], acq, shift);
      av1c_inv_txfm2d_add(dq, tmp, n, tx_type, dst, rec.stride);
    }
    return eob;
  }

  // Picks the intra mode of a luma block (chroma = false) or of the two
  // chroma blocks together, by prediction SAD plus the estimated mode cost.
  // n is the log2 side of the block in the plane(s).
  // With `top`, the ntop best choices also go there, best first; *found is
  // how many there are.
  IntraChoice search_mode(bool chroma, int r, int c, int n, bool have_left, bool have_above,
                          const uint16_t* mode_icdf, IntraChoice* top = nullptr, int ntop = 0,
                          int* found = nullptr, float* top_cost_out = nullptr, bool cfl = false) {
    const EncoderConfig& cfg = e.cfg_;
    float top_cost_own[8];
    float* top_cost = top_cost_out ? top_cost_out : top_cost_own;
    int nfound = 0;
    if (found) *found = 0;
    const bool satd = ird || (!inter && cfg.key_rd > 0 && cfg.key_satd);
    if (cfg.fuzz_seed) {
      const uint32_t h = fuzz(r, c, chroma ? 101 : 100);
      IntraChoice m{(int)(h % 13), 0};
      if (is_directional_mode(m.mode)) m.angle = (int)((h >> 8) % 7) - 3;
      if (!chroma && cfg.filter_intra && n <= 5 && (h >> 28) % 3 == 0) m = IntraChoice{DC_PRED, 0, 1 + (int)((h >> 24) % 5)};
      if (cfl && (h >> 12) % 4 == 0) {
        cfl_found_[0] = (int)((h >> 16) % 33) - 16;
        cfl_found_[1] = (int)((h >> 22) % 33) - 16;
        if (!(cfl_found_[0] | cfl_found_[1])) cfl_found_[1] = 3;
        return IntraChoice{UV_CFL_PRED, 0};
      }
      return m;
    }
    if (cfg.intra_modes == 0) return IntraChoice{DC_PRED, 0};
    const int p0 = chroma ? 1 : 0, p1 = chroma ? 2 : 0;
    const int N = 1 << n;
    const int ss = chroma ? 1 : 0;
    const int x = (c * 4) >> ss, y = (r * 4) >> ss;
    for (int p = p0; p <= p1; p++) build_edges(p, r, c, n, have_left, have_above);
    IntraChoice best{DC_PRED, 0};
    float best_cost = 1e30f;
    const bool with_fi = !chroma && cfg.filter_intra && n <= 5;
    const uint16_t* fi_icdf = cdf.filter_intra[3 * av1c_min(n, 5) - 6];
    auto eval = [&](int mode, int angle, int fi = 0) {
      uint32_t sad = 0;
      for (int p = p0; p <= p1; p++) {
        if (fi) filter_intra_predict(fi - 1, n, edges[p].above + 16, edges[p].left + 16, pred, 64);
        else predict_plane(p, mode, angle, n, have_left, have_above, pred, 64);
        const Plane& sp = src.p[p];
        if (satd) {
          const int h = N >= 8 ? 8 : 4;
          for (int i = 0; i < N; i += h)
            for (int j = 0; j < N; j += h)
              sad += satd_block(sp.row(y + i) + x + j, sp.stride, pred + i * 64 + j, 64, h);
          continue;
        }
        for (int i = 0; i < N; i++) {
          const uint8_t* s = sp.row(y + i) + x;
          const uint8_t* q = pred + i * 64;
          for (int j = 0; j < N; j++) sad += (uint32_t)av1c_abs(s[j] - q[j]);
        }
      }
      float bits = symbol_bits(mode_icdf, mode);
      if (is_directional_mode(mode)) bits += symbol_bits(cdf.angle_delta[mode - V_PRED], angle + MAX_ANGLE_DELTA);
      if (with_fi && mode == DC_PRED) {
        bits += symbol_bits(fi_icdf, fi != 0);
        if (fi) bits += symbol_bits(cdf.filter_intra_mode, fi - 1);
      }
      const float cost = sad + lambda_sad * bits;
      if (cost < best_cost) {
        best_cost = cost;
        best = IntraChoice{mode, angle, fi};
      }
      if (top) {
        int at = nfound;
        while (at > 0 && cost < top_cost[at - 1]) at--;
        if (at < ntop) {
          nfound = av1c_min(nfound + 1, ntop);
          for (int k = nfound - 1; k > at; k--) {
            top[k] = top[k - 1];
            top_cost[k] = top_cost[k - 1];
          }
          top[at] = IntraChoice{mode, angle, fi};
          top_cost[at] = cost;
          *found = nfound;
        }
      }
      return cost;
    };
    static const uint8_t nondir[] = {DC_PRED, PAETH_PRED, SMOOTH_PRED, SMOOTH_V_PRED, SMOOTH_H_PRED};
    for (int mode : nondir) eval(mode, 0);
    if (with_fi)
      for (int fi = 1; fi <= 5; fi++) eval(DC_PRED, 0, fi);
    // Chroma from luma: per plane the alpha that fits best, measured as the others.
    float cfl_cost = 1e30f;
    if (cfl) {
      uint32_t sad = 0;
      for (int p = 1; p <= 2; p++) {
        predict(DC_PRED, 0, n, have_left, have_above, edges[p].above + 16, edges[p].left + 16, pred, 64);
        const Plane& sp = src.p[p];
        int64_t num = 0, den = 0;
        for (int i = 0; i < N; i++) {
          const uint8_t* srow = sp.row(y + i) + x;
          for (int j = 0; j < N; j++) {
            const int ac = cfl_ac_[i * N + j];
            num += (int64_t)ac * (srow[j] - pred[i * 64 + j]);
            den += (int64_t)ac * ac;
          }
        }
        const int a = den ? av1c_clamp((int)std::lround(64.0 * (double)num / (double)den), -16, 16) : 0;
        cfl_found_[p - 1] = a;
        cfl_add(a, n, pred, 64);
        const int h = N >= 8 ? 8 : 4;
        for (int i = 0; i < N; i += h)
          for (int j = 0; j < N; j += h) {
            if (satd) {
              sad += satd_block(sp.row(y + i) + x + j, sp.stride, pred + i * 64 + j, 64, h);
            } else {
              for (int v = 0; v < h; v++)
                for (int u = 0; u < h; u++) sad += (uint32_t)av1c_abs(sp.row(y + i + v)[x + j + u] - pred[(i + v) * 64 + j + u]);
            }
          }
      }
      if (cfl_found_[0] | cfl_found_[1])
        cfl_cost = sad + lambda_sad * (symbol_bits(mode_icdf, UV_CFL_PRED) + cfl_bits(cfl_found_));
    }
    auto result = [&]() { return cfl_cost < best_cost ? IntraChoice{UV_CFL_PRED, 0} : best; };
    if (cfg.intra_modes == 1) {
      eval(V_PRED, 0);
      eval(H_PRED, 0);
      return result();
    }
    int best_dir = V_PRED;
    float best_dir_cost = 1e30f;
    for (int mode = V_PRED; mode <= D67_PRED; mode++) {
      const float cost = eval(mode, 0);
      if (cost < best_dir_cost) {
        best_dir_cost = cost;
        best_dir = mode;
      }
    }
    for (int a = -MAX_ANGLE_DELTA; a <= MAX_ANGLE_DELTA; a++)
      if (a) eval(best_dir, a);
    return result();
  }

  // ---- block ---------------------------------------------------------------

  // filter_intra_mode_info of a block of side 1 << bl whose luma is predicted as m says.
  void write_filter_intra(int bl, const IntraChoice& m) {
    if (!e.cfg_.filter_intra || m.mode != DC_PRED || bl > 5) return;
    ec.symbol(m.fi != 0, cdf.filter_intra[3 * bl - 6], 2);  // by MiSize
    if (m.fi) ec.symbol(m.fi - 1, cdf.filter_intra_mode, 5);
  }

  // The CDF of the luma mode of the block at (r, c) of a key frame.
  uint16_t* key_ymode_cdf(int r, int c) {
    const bool avail_u = is_inside(r - 1, c), avail_l = is_inside(r, c - 1);
    const int above_mode = intra_mode_ctx(avail_u ? mi(e.mi_ymode_, r - 1, c) : DC_PRED);
    const int left_mode = intra_mode_ctx(avail_l ? mi(e.mi_ymode_, r, c - 1) : DC_PRED);
    return cdf.intra_frame_y_mode[above_mode][left_mode];
  }

  // Transform type of the luma block of side 1 << bl with the given mode.
  int key_ytx(int r, int c, int bl, int ymode) {
    static const uint8_t types[4] = {DCT_DCT, ADST_DCT, DCT_ADST, ADST_ADST};
    if (bl > 4) return DCT_DCT;
    if (e.cfg_.fuzz_seed) return types[fuzz(r, c, 102) & 3];
    return e.cfg_.adst ? mode_to_txfm(ymode) : DCT_DCT;
  }

  int key_ytx(int r, int c, int bl, const KeyChoice& ch) {
    return ch.ytx1 ? ch.ytx1 - 1 : key_ytx(r, c, bl, intra_dir(ch.y));
  }
  // The types a luma block is coded with on trial besides the one of its
  // mode (intra_tx_search): those every set of intra types has.
  int ytx_trials(int r, int c, int bl, int ymode, int* types) {
    if (bl > 4 || !e.cfg_.intra_tx_search || !e.cfg_.adst || e.cfg_.fuzz_seed) return 0;
    static const uint8_t all[4] = {DCT_DCT, ADST_ADST, ADST_DCT, DCT_ADST};
    const int own = key_ytx(r, c, bl, ymode);
    int n = 0;
    for (int t : all)
      if (t != own) types[n++] = t;
    return n;
  }

  // Codes a block of a key frame, with the given modes or those it finds.
  void encode_block(int r, int c, int bl, const KeyChoice* forced = nullptr) {
    const int x = c * 4, y = r * 4, n4 = 1 << (bl - 2);
    const bool avail_u = is_inside(r - 1, c), avail_l = is_inside(r, c - 1);
    uint16_t* ymode_cdf = key_ymode_cdf(r, c);

    const IntraChoice ym = forced ? forced->y : search_mode(false, r, c, bl, avail_l, avail_u, ymode_cdf);
    const int ymode = ym.mode, ydir = intra_dir(ym);
    const int ytx = forced ? key_ytx(r, c, bl, *forced) : key_ytx(r, c, bl, intra_dir(ym));
    int eob[3];
    eob[0] = code_tb(0, r, c, bl, ym, ytx, avail_l, avail_u, levels[0]);

    const int cn = bl - 1;
    uint16_t* uv_cdf = bl <= 5 ? cdf.uv_mode_cfl_allowed[ymode] : cdf.uv_mode_cfl_not_allowed[ymode];
    const bool cfl = cfl_allowed(bl);
    if (cfl && (!forced || forced->uv.mode == UV_CFL_PRED)) cfl_luma(r, c, cn);
    const IntraChoice uvm = forced ? forced->uv
                                   : search_mode(true, r, c, cn, avail_l, avail_u, uv_cdf, nullptr, 0, nullptr, nullptr, cfl);
    const int uvmode = uvm.mode;
    if (uvmode == UV_CFL_PRED)
      for (int k = 0; k < 2; k++) cfl_alpha_[k] = forced ? forced->cfl[k] : cfl_found_[k];
    // The chroma transform type is implied by the chroma mode (compute_tx_type).
    const int uvtx = cn >= 5 ? DCT_DCT : mode_to_txfm(uvmode);
    eob[1] = code_tb(1, r, c, cn, uvm, uvtx, avail_l, avail_u, levels[1]);
    eob[2] = code_tb(2, r, c, cn, uvm, uvtx, avail_l, avail_u, levels[2]);
    const int skip = !(eob[0] | eob[1] | eob[2]);

    int skip_ctx = 0;
    if (avail_u) skip_ctx += mi(e.mi_skip_, r - 1, c);
    if (avail_l) skip_ctx += mi(e.mi_skip_, r, c - 1);
    ec.symbol(skip, cdf.skip[skip_ctx], 2);
    write_cdef(r, c, skip);
    write_delta_q(bl, skip);
    ec.symbol(ymode, ymode_cdf, 13);
    if (is_directional_mode(ymode))
      ec.symbol(ym.angle + MAX_ANGLE_DELTA, cdf.angle_delta[ymode - V_PRED], 7);
    ec.symbol(uvmode, uv_cdf, bl <= 5 ? 14 : 13);
    if (uvmode == UV_CFL_PRED) write_cfl(cfl_alpha_);
    if (is_directional_mode(uvmode))
      ec.symbol(uvm.angle + MAX_ANGLE_DELTA, cdf.angle_delta[uvmode - V_PRED], 7);
    write_filter_intra(bl, ym);

    if (skip) {
      reset_block_context(r, c, n4);
    } else {
      write_coeffs(0, x, y, bl, bl, ytx, ydir, false, levels[0], eob[0]);
      write_coeffs(1, x >> 1, y >> 1, cn, cn, uvtx, ymode, false, levels[1], eob[1]);
      write_coeffs(2, x >> 1, y >> 1, cn, cn, uvtx, ymode, false, levels[2], eob[2]);
    }

    for (int i = 0; i < n4; i++) {
      memset(&mi(e.mi_bl_, r + i, c), bl, n4);
      memset(&mi(e.mi_bh_, r + i, c), bl, n4);
      memset(&mi(e.mi_ymode_, r + i, c), ymode, n4);
      memset(&mi(e.mi_uvmode_, r + i, c), uvmode, n4);
      memset(&mi(e.mi_skip_, r + i, c), skip, n4);
    }
  }

  // ---- key frames by rate and distortion ------------------------------------
  //
  // With --key-rd a superblock is decided before it is coded: every square
  // is coded as one block, with the luma mode that costs least of the few
  // that predict best, and as four smaller squares, and stays what costs
  // less: squared error plus key_lambda_ times bits. The symbol coder counts
  // the bits meanwhile (set_dry), so the trials go through the code that
  // writes the blocks; key_state() takes what a block changes back.

  // Copies what coding the block of side 1 << bl at (r, c) changes to s
  // (save) or back from it: the reconstruction, the contexts of the
  // coefficients, the block sizes, modes and skip flags, the flags of what is
  // decoded and whether the superblock has named its CDEF strength.
  void key_state(KeySnap& s, int r, int c, int bl, bool save) { key_state(s, r, c, bl, bl, save); }
  // The same for a block 1 << wl samples wide and 1 << hl high.
  void key_state(KeySnap& s, int r, int c, int wl, int hl, bool save) {
    const int nw = 1 << (wl - 2), nh = 1 << (hl - 2);
    for (int p = 0; p < 3; p++) {
      const int ss = p > 0;
      Plane& rec = e.recon_.p[p];
      const int W = (4 * nw) >> ss, H = (4 * nh) >> ss, x = (c * 4) >> ss, y = (r * 4) >> ss;
      uint8_t* buf = p == 0 ? s.y : (p == 1 ? s.u : s.v);
      const int w = av1c_min(W, rec.stride - x), h = av1c_min(H, rec.rows - y);
      for (int i = 0; i < h; i++) {
        if (save) memcpy(buf + i * W, rec.row(y + i) + x, w);
        else memcpy(rec.row(y + i) + x, buf + i * W, w);
      }
      uint8_t* ctx[4] = {above_level[p].data() + (c >> ss), above_dc[p].data() + (c >> ss),
                         left_level[p].data() + (r >> ss), left_dc[p].data() + (r >> ss)};
      for (int k = 0; k < 4; k++) {
        const int n = (k < 2 ? nw : nh) >> ss;
        if (save) memcpy(s.ctx[p][k], ctx[k], n);
        else memcpy(ctx[k], s.ctx[p][k], n);
      }
    }
    std::vector<uint8_t>* mis[5] = {&e.mi_bl_, &e.mi_bh_, &e.mi_ymode_, &e.mi_skip_, &e.mi_uvmode_};
    const int h4 = av1c_min(nh, e.mi_rows_ - r), w4 = av1c_min(nw, e.mi_cols_ - c);
    for (int k = 0; k < 5; k++)
      for (int i = 0; i < h4; i++) {
        if (save) memcpy(s.mi[k] + i * 16, &mi(*mis[k], r + i, c), w4);
        else memcpy(&mi(*mis[k], r + i, c), s.mi[k] + i * 16, w4);
      }
    if (ird) {
      std::vector<uint8_t>* more[7] = {&e.mi_ref_, &e.mi_ref2_, &e.mi_skip_mode_, &e.mi_tx_, &e.mi_txh_, &e.mi_filt_, &e.mi_cgi_};
      std::vector<int16_t>* mvs[2] = {&e.mi_mv_, &e.mi_mv2_};
      for (int i = 0; i < h4; i++) {
        const size_t at = (size_t)(r + i) * e.mi_stride_ + c;
        for (int k = 0; k < 7; k++) {
          if (save) memcpy(s.mi8[k] + i * 16, more[k]->data() + at, w4);
          else memcpy(more[k]->data() + at, s.mi8[k] + i * 16, w4);
        }
        for (int k = 0; k < 2; k++) {
          if (save) memcpy(s.mv[k] + i * 32, mvs[k]->data() + at * 2, (size_t)w4 * 2 * sizeof(int16_t));
          else memcpy(mvs[k]->data() + at * 2, s.mv[k] + i * 32, (size_t)w4 * 2 * sizeof(int16_t));
        }
        if (save) memcpy(s.stamp + i * 16, e.mi_stamp_.data() + at, (size_t)w4 * sizeof(uint32_t));
        else memcpy(e.mi_stamp_.data() + at, s.stamp + i * 16, (size_t)w4 * sizeof(uint32_t));
      }
      if (e.mc_on_) inter_state(s, r, c, wl, hl, save);
    }
    if (save) {
      memcpy(s.decoded, block_decoded, sizeof(block_decoded));
      s.cdef_pending = cdef_pending;
      s.dq_pending = dq_pending;
      s.cur_q = cur_q;
    } else {
      memcpy(block_decoded, s.decoded, sizeof(block_decoded));
      cdef_pending = s.cdef_pending;
      dq_pending = s.dq_pending;
      cur_q = s.cur_q;
    }
  }

  // Squared error of the reconstruction of plane p in the square of side
  // 1 << n (in the plane) at MI position (r, c).
  uint64_t key_sse(int p, int r, int c, int n) {
    const int ss = p > 0, N = 1 << n, x = (c * 4) >> ss, y = (r * 4) >> ss;
    const Plane& rec = e.recon_.p[p];
    const Plane& sp = src.p[p];
    uint64_t sse = 0;
    for (int i = 0; i < N; i++) {
      const uint8_t* a = sp.row(y + i) + x;
      const uint8_t* b = rec.row(y + i) + x;
      uint32_t row = 0;
      for (int j = 0; j < N; j++) row += (uint32_t)((a[j] - b[j]) * (a[j] - b[j]));
      sse += row;
    }
    return sse;
  }

  // The same for 1 << wn by 1 << hn samples of the plane.
  uint64_t key_sse(int p, int r, int c, int wn, int hn) {
    const int ss = p > 0, x = (c * 4) >> ss, y = (r * 4) >> ss;
    const Plane& rec = e.recon_.p[p];
    const Plane& sp = src.p[p];
    uint64_t sse = 0;
    for (int i = 0; i < 1 << hn; i++) {
      const uint8_t* a = sp.row(y + i) + x;
      const uint8_t* b = rec.row(y + i) + x;
      uint32_t row = 0;
      for (int j = 0; j < 1 << wn; j++) row += (uint32_t)((a[j] - b[j]) * (a[j] - b[j]));
      sse += row;
    }
    return sse;
  }

  // Codes the block at (r, c) with the modes that cost least, counting, and
  // returns the cost; `out` are the modes.
  double rd_block(int r, int c, int bl, KeyChoice& out) {
    const int x = c * 4, y = r * 4, n4 = 1 << (bl - 2);
    const bool avail_u = is_inside(r - 1, c), avail_l = is_inside(r, c - 1);
    uint16_t* ymode_cdf = key_ymode_cdf(r, c);
    IntraChoice cand[8];
    int nc = 0;
    out.y = search_mode(false, r, c, bl, avail_l, avail_u, ymode_cdf, cand, av1c_clamp(e.cfg_.key_rd, 1, 8), &nc);
    out.ytx1 = 0;
    int types[4];
    const bool type_search = ytx_trials(r, c, bl, DC_PRED, types) > 0;
    if (nc > 1 || type_search) {
      uint8_t* ctx[4] = {above_level[0].data() + c, above_dc[0].data() + c, left_level[0].data() + r,
                         left_dc[0].data() + r};
      uint8_t keep[4][16];
      for (int k = 0; k < 4; k++) memcpy(keep[k], ctx[k], n4);
      double best = 1e300;
      auto trial = [&](IntraChoice m, int ytx, int ytx1) {
        const uint64_t b0 = ec.dry_bits();
        ec.symbol(m.mode, ymode_cdf, 13);
        if (is_directional_mode(m.mode)) ec.symbol(m.angle + MAX_ANGLE_DELTA, cdf.angle_delta[m.mode - V_PRED], 7);
        write_filter_intra(bl, m);
        const int eob = code_tb(0, r, c, bl, m, ytx, avail_l, avail_u, levels[0]);
        if (eob) {
          write_coeffs(0, x, y, bl, bl, ytx, intra_dir(m), false, levels[0], eob);
          for (int k = 0; k < 4; k++) memcpy(ctx[k], keep[k], n4);
        }
        const double cost = (double)key_sse(0, r, c, bl) + key_lambda_ * (double)(ec.dry_bits() - b0);
        if (cost < best) {
          best = cost;
          out.y = m;
          out.ytx1 = ytx1;
        }
      };
      plain_quant_ = e.cfg_.intra_rdoq_trials == 0;
      for (int i = 0; i < nc; i++) trial(cand[i], key_ytx(r, c, bl, intra_dir(cand[i])), 0);
      // The other transform types, with the mode that won.
      const IntraChoice won = out.y;
      const int nt = ytx_trials(r, c, bl, intra_dir(won), types);
      for (int i = 0; i < nt; i++) trial(won, types[i], types[i] + 1);
      plain_quant_ = false;
    }
    const int cn = bl - 1;
    uint16_t* uv_cdf = bl <= 5 ? cdf.uv_mode_cfl_allowed[out.y.mode] : cdf.uv_mode_cfl_not_allowed[out.y.mode];
    const bool cfl = cfl_allowed(bl);
    if (cfl) {
      // The luma block as it will be.
      code_tb(0, r, c, bl, out.y, key_ytx(r, c, bl, out), avail_l, avail_u, levels[0]);
      cfl_luma(r, c, cn);
    }
    out.uv = search_mode(true, r, c, cn, avail_l, avail_u, uv_cdf, nullptr, 0, nullptr, nullptr, cfl);
    out.cfl[0] = cfl_found_[0], out.cfl[1] = cfl_found_[1];
    const uint64_t b0 = ec.dry_bits();
    encode_block(r, c, bl, &out);
    return (double)(key_sse(0, r, c, bl) + key_sse(1, r, c, cn) + key_sse(2, r, c, cn)) +
           key_lambda_ * (double)(ec.dry_bits() - b0);
  }

  // Decides the square of side 1 << bl at (r, c), leaves it coded (counting)
  // and returns what it costs. The decisions go to sb_bl_ and sb_choice_.
  double rd_partition(int r, int c, int bl) {
    if (r >= e.mi_rows_ || c >= e.mi_cols_) return 0;
    const EncoderConfig& cfg = e.cfg_;
    const int n4 = 1 << (bl - 2), half = n4 >> 1;
    const bool fits = (r + half) < e.mi_rows_ && (c + half) < e.mi_cols_;
    const bool must_split = bl > 3 && (!fits || bl > cfg.max_block_log2);
    const bool may_split = bl > 3 && bl > cfg.min_block_log2;
    int nsym;
    uint16_t* pc = partition_cdf(r, c, bl, &nsym);
    KeySnap& before = snap_[0][bl - 3];
    KeySnap& whole = snap_[1][bl - 3];
    key_state(before, r, c, bl, true);
    double none = 1e300;
    KeyChoice choice{};
    if (!must_split) {
      none = key_lambda_ * SymbolEncoder::cost_q8(pc, PARTITION_NONE) + rd_block(r, c, bl, choice);
      // A block without a residual is not worth splitting.
      const bool done = !may_split || (cfg.key_rd_prune && mi(e.mi_skip_, r, c));
      if (!done) {
        key_state(whole, r, c, bl, true);
        key_state(before, r, c, bl, false);
      } else {
        for (int i = 0; i < n4; i++)
          for (int j = 0; j < n4; j++) {
            sb_bl_[((r + i) & 15) * 16 + ((c + j) & 15)] = (uint8_t)bl;
            sb_choice_[((r + i) & 15) * 16 + ((c + j) & 15)] = choice;
          }
        return none;
      }
    }
    double split = fits ? key_lambda_ * SymbolEncoder::cost_q8(pc, PARTITION_SPLIT) : 0;
    for (int k = 0; k < 4 && split < none; k++) split += rd_partition(r + (k >> 1) * half, c + (k & 1) * half, bl - 1);
    if (split < none) return split;
    key_state(whole, r, c, bl, false);
    for (int i = 0; i < n4; i++)
      for (int j = 0; j < n4; j++) {
        sb_bl_[((r + i) & 15) * 16 + ((c + j) & 15)] = (uint8_t)bl;
        sb_choice_[((r + i) & 15) * 16 + ((c + j) & 15)] = choice;
      }
    return none;
  }

  // ---- inter frames: intra blocks by rate and distortion ----------------------
  //
  // With intra_rd the pixel stage makes no intra blocks and stops before its
  // loop filters. The superblocks are then decided here as those of a key
  // frame are, with one more choice: a square stays the inter block (or the
  // inter blocks) the pixel stage made of it. What that costs is what coding
  // it writes, counted, and the error of the reconstruction the stage left.
  // The squares that become intra blocks are coded like those of key frames,
  // which changes the reconstruction, and say so in InterData for the filters.

  // The flags the edges of later intra blocks ask for.
  void mark_decoded(int r, int c, int bl) { mark_decoded(r, c, bl, bl); }
  void mark_decoded(int r, int c, int wl, int hl) {
    for (int p = 0; p < 3; p++) {
      const int ss = p > 0, nw = (1 << (wl - 2)) >> ss, nh = (1 << (hl - 2)) >> ss;
      const int sub_r = (r & 15) >> ss, sub_c = (c & 15) >> ss;
      for (int i = 0; i < nh; i++)
        for (int j = 0; j < nw; j++) decoded(p, sub_r + i, sub_c + j) = 1;
    }
  }

  // Codes the square at (r, c) as an intra block of an inter frame with the
  // given modes (intra_block_mode_info): predicts, transforms, quantizes and
  // reconstructs it as code_tb does for a key frame.
  void encode_intra_cpu(int r, int c, int bl, const KeyChoice& ch, int luma_eob = -1) {
    InterData& d = *e.inter_;
    const int x = c * 4, y = r * 4, n4 = 1 << (bl - 2), cn = bl - 1;
    const bool avail_u = is_inside(r - 1, c), avail_l = is_inside(r, c - 1);
    const bool above_intra = avail_u && mi(e.mi_ref_, r - 1, c) <= INTRA_FRAME;
    const bool left_intra = avail_l && mi(e.mi_ref_, r, c - 1) <= INTRA_FRAME;
    const int ymode = ch.y.mode, uvmode = ch.uv.mode, ydir = intra_dir(ch.y);
    const int ytx = key_ytx(r, c, bl, ch);
    const int uvtx = cn >= 5 ? DCT_DCT : mode_to_txfm(uvmode);
    int eob[3];
    // luma_eob: the luma block is coded already (ird_block), levels[0] and the reconstruction are its.
    eob[0] = luma_eob >= 0 ? luma_eob : code_tb(0, r, c, bl, ch.y, ytx, avail_l, avail_u, levels[0]);
    if (uvmode == UV_CFL_PRED) {
      cfl_luma(r, c, cn);
      cfl_alpha_[0] = ch.cfl[0], cfl_alpha_[1] = ch.cfl[1];
    }
    eob[1] = code_tb(1, r, c, cn, ch.uv, uvtx, avail_l, avail_u, levels[1]);
    eob[2] = code_tb(2, r, c, cn, ch.uv, uvtx, avail_l, avail_u, levels[2]);
    const int skip = !(eob[0] | eob[1] | eob[2]);

    const size_t bits0 = ec.bits_used();
    if (e.skip_mode_) {
      write_skip_mode(r, c, false);
      for (int i = 0; i < n4; i++) memset(&mi(e.mi_skip_mode_, r + i, c), 0, n4);
    }
    int skip_ctx = 0;
    if (avail_u) skip_ctx += mi(e.mi_skip_, r - 1, c);
    if (avail_l) skip_ctx += mi(e.mi_skip_, r, c - 1);
    ec.symbol(skip, cdf.skip[skip_ctx], 2);
    write_cdef(r, c, skip);
    write_delta_q(bl, skip);

    int inter_ctx = 0;
    if (avail_u && avail_l) inter_ctx = (left_intra && above_intra) ? 3 : (left_intra || above_intra);
    else if (avail_u || avail_l) inter_ctx = 2 * (avail_u ? above_intra : left_intra);
    ec.symbol(0, cdf.is_inter[inter_ctx], 2);

    const int mi_size = block_size_from_log2(bl);
    ec.symbol(ymode, cdf.y_mode[spec::Size_Group[mi_size]], 13);
    if (is_directional_mode(ymode))
      ec.symbol(ch.y.angle + MAX_ANGLE_DELTA, cdf.angle_delta[ymode - V_PRED], 7);
    ec.symbol(uvmode, bl <= 5 ? cdf.uv_mode_cfl_allowed[ymode] : cdf.uv_mode_cfl_not_allowed[ymode],
              bl <= 5 ? 14 : 13);
    if (uvmode == UV_CFL_PRED) write_cfl(ch.cfl);
    if (is_directional_mode(uvmode))
      ec.symbol(ch.uv.angle + MAX_ANGLE_DELTA, cdf.angle_delta[uvmode - V_PRED], 7);
    write_filter_intra(bl, ch.y);
    {
      // read_block_tx_size, as encode_intra_in_inter: the transform of the size of the block.
      const int max_depth = spec::Max_Tx_Depth[mi_size];
      int above_w = 0, left_h = 0;
      if (avail_u) above_w = 1 << (above_intra ? mi(e.mi_tx_, r - 1, c) : mi(e.mi_bl_, r - 1, c));
      if (avail_l) left_h = 1 << (left_intra ? mi(e.mi_txh_, r, c - 1) : mi(e.mi_bh_, r, c - 1));
      const int ctx = (above_w >= (1 << bl)) + (left_h >= (1 << bl));
      uint16_t* depth_cdf = max_depth == 4 ? cdf.tx_64x64[ctx]
                            : (max_depth == 3 ? cdf.tx_32x32[ctx]
                               : (max_depth == 2 ? cdf.tx_16x16[ctx] : cdf.tx_8x8[ctx]));
      ec.symbol(0, depth_cdf, max_depth > 1 ? 3 : 2);
    }
    const size_t bits1 = ec.bits_used();
    if (skip) {
      reset_block_context(r, c, n4);
    } else {
      write_coeffs(0, x, y, bl, bl, ytx, ydir, false, levels[0], eob[0]);
      write_coeffs(1, x >> 1, y >> 1, cn, cn, uvtx, ymode, false, levels[1], eob[1]);
      write_coeffs(2, x >> 1, y >> 1, cn, cn, uvtx, ymode, false, levels[2], eob[2]);
    }
    for (int i = 0; i < n4; i++) {
      memset(&mi(e.mi_bl_, r + i, c), bl, n4);
      memset(&mi(e.mi_bh_, r + i, c), bl, n4);
      memset(&mi(e.mi_ymode_, r + i, c), ymode, n4);
      memset(&mi(e.mi_uvmode_, r + i, c), uvmode, n4);
      memset(&mi(e.mi_skip_, r + i, c), skip, n4);
      memset(&mi(e.mi_ref_, r + i, c), INTRA_FRAME, n4);
      memset(&mi(e.mi_ref2_, r + i, c), 0, n4);
      memset(&mi(e.mi_tx_, r + i, c), bl, n4);
      memset(&mi(e.mi_txh_, r + i, c), bl, n4);
      for (int j = 0; j < n4; j++) {
        mi_mv(r + i, c + j)[0] = mi_mv(r + i, c + j)[1] = 0;
        e.mi_stamp_[(size_t)(r + i) * e.mi_stride_ + c + j] = e.stamp_;
      }
    }
    if (ec.dry()) return;
    // For the loop filters and the frames that follow: an intra block of this
    // size, with one transform block.
    const int n8 = 1 << (bl - 3);
    for (int v = r >> 1; v < av1c_min((r >> 1) + n8, d.h8); v++)
      for (int u = c >> 1; u < av1c_min((c >> 1) + n8, d.w8); u++) {
        const size_t q = (size_t)v * d.w8 + u;
        d.blk[q] = (uint8_t)bl;
        d.tx[q] = (uint8_t)bl;
        d.intra[q] = (uint8_t)ik_intra_pack(DC_PRED, DC_PRED);
        for (int p = 0; p < 3; p++) d.eob[p][q] = 0;
      }
    const size_t unit = (size_t)(r >> 1) * d.w8 + (c >> 1);
    for (int p = 0; p < 3; p++) d.eob[p][unit] = (uint16_t)eob[p];
    stats.bits_mode += bits1 - bits0;
    stats.bits_coef += ec.bits_used() - bits1;
    stats.intra_bits += ec.bits_used() - bits0;
    stats.intra_area += (size_t)1 << (2 * bl);
    stats.tx[bl - 3]++;
    stats.blocks[bl - 3]++;
    stats.skips += skip;
    stats.intra++;
  }

  // rd_block for an inter frame: codes the square as the intra block that
  // costs least, counting, and returns the cost.
  // `limit`: a cost the luma block alone must stay under for the rest to be
  // worth doing; past it the block is left half coded and 1e300 comes back,
  // with *luma the cost of the luma block.
  double ird_block(int r, int c, int bl, KeyChoice& out, uint64_t* bits, double limit = 1e300,
                   double* luma = nullptr) {
    const int x = c * 4, y = r * 4, n4 = 1 << (bl - 2), N = 4 * n4;
    const bool avail_u = is_inside(r - 1, c), avail_l = is_inside(r, c - 1);
    uint16_t* ymode_cdf = cdf.y_mode[spec::Size_Group[block_size_from_log2(bl)]];
    IntraChoice cand[8];
    float cand_cost[8];
    int nc = 0;
    out.y = search_mode(false, r, c, bl, avail_l, avail_u, ymode_cdf, cand,
                        av1c_clamp(e.cfg_.intra_rd_modes, 1, 8), &nc, cand_cost);
    // Only the modes that predict nearly as well as the best are tried.
    while (nc > 1 && cand_cost[nc - 1] > e.cfg_.intra_rd_near * cand_cost[0]) nc--;
    int luma_eob = -1;
    double best = 1e300;
    out.ytx1 = 0;
    int types[4];
    const bool type_search = ytx_trials(r, c, bl, DC_PRED, types) > 0;
    if (nc > 1 || limit < 1e300 || type_search) {
      uint8_t* ctx[4] = {above_level[0].data() + c, above_dc[0].data() + c, left_level[0].data() + r,
                         left_dc[0].data() + r};
      uint8_t keep[4][16];
      for (int k = 0; k < 4; k++) memcpy(keep[k], ctx[k], n4);
      Plane& rec = e.recon_.p[0];
      const int tw = N > 32 ? 32 : N;
      // The block as the last trial left it is the best one so far.
      bool in_place = false;
      auto trial = [&](IntraChoice m, int ytx, int ytx1) {
        if (in_place) {
          // Kept for when this one is worse.
          for (int v = 0; v < N; v++) memcpy(trial_rec_ + v * 64, rec.row(y + v) + x, N);
          if (luma_eob) memcpy(trial_lv_, levels[0], sizeof(int32_t) * tw * tw);
        }
        const uint64_t b0 = ec.dry_bits();
        ec.symbol(m.mode, ymode_cdf, 13);
        if (is_directional_mode(m.mode)) ec.symbol(m.angle + MAX_ANGLE_DELTA, cdf.angle_delta[m.mode - V_PRED], 7);
        write_filter_intra(bl, m);
        const int eob = code_tb(0, r, c, bl, m, ytx, avail_l, avail_u, levels[0]);
        if (eob) {
          write_coeffs(0, x, y, bl, bl, ytx, intra_dir(m), false, levels[0], eob);
          for (int k = 0; k < 4; k++) memcpy(ctx[k], keep[k], n4);
        }
        const double cost = (double)key_sse(0, r, c, bl) + key_lambda_ * (double)(ec.dry_bits() - b0);
        if (cost < best) {
          best = cost;
          out.y = m;
          out.ytx1 = ytx1;
          luma_eob = eob;
          in_place = true;
        } else if (in_place) {
          in_place = false;
        }
      };
      auto settle = [&]() {
        if (in_place || luma_eob < 0) return;
        for (int v = 0; v < N; v++) memcpy(rec.row(y + v) + x, trial_rec_ + v * 64, N);
        if (luma_eob) memcpy(levels[0], trial_lv_, sizeof(int32_t) * tw * tw);
        in_place = true;
      };
      const bool plain = e.cfg_.intra_rdoq > 0 && e.cfg_.intra_rdoq_trials == 0;
      plain_quant_ = plain;
      for (int i = 0; i < nc; i++) trial(cand[i], key_ytx(r, c, bl, intra_dir(cand[i])), 0);
      if (luma) *luma = best;
      if (best >= limit) {
        plain_quant_ = false;
        return 1e300;
      }
      // The other transform types, with the mode that won.
      const IntraChoice won = out.y;
      const int nt = ytx_trials(r, c, bl, intra_dir(won), types);
      for (int i = 0; i < nt; i++) trial(won, types[i], types[i] + 1);
      plain_quant_ = false;
      // The trials quantized the plain way: the block is coded again.
      if (plain) luma_eob = -1;
      else settle();
    }
    const int cn = bl - 1;
    uint16_t* uv_cdf = bl <= 5 ? cdf.uv_mode_cfl_allowed[out.y.mode] : cdf.uv_mode_cfl_not_allowed[out.y.mode];
    const bool cfl = cfl_allowed(bl);
    if (cfl) {
      if (luma_eob < 0) luma_eob = code_tb(0, r, c, bl, out.y, key_ytx(r, c, bl, out), avail_l, avail_u, levels[0]);
      cfl_luma(r, c, cn);
    }
    out.uv = search_mode(true, r, c, cn, avail_l, avail_u, uv_cdf, nullptr, 0, nullptr, nullptr, cfl);
    out.cfl[0] = cfl_found_[0], out.cfl[1] = cfl_found_[1];
    const uint64_t b0 = ec.dry_bits();
    encode_intra_cpu(r, c, bl, out, luma_eob);
    *bits = ec.dry_bits() - b0;
    return (double)(key_sse(0, r, c, bl) + key_sse(1, r, c, cn) + key_sse(2, r, c, cn)) +
           key_lambda_ * (double)*bits;
  }

  // Decides the inter block 1 << wl samples wide and 1 << hl high at (r, c),
  // half of a square: the candidate that costs least, which it leaves coded
  // (counting). Returns what that costs.
  double ird_rect(int r, int c, int wl, int hl) {
    const int lvl = av1c_max(wl, hl) - 3;
    KeySnap& before = rsnap_[0][lvl];
    InterCand cands[IRD_CANDS];
    ObmcLayers& L = obmc_rect_;
    const int nc = inter_cands(r, c, wl, hl, 0, cands, L, av1c_min(e.cfg_.rect, (int)IRD_CANDS - 1));
    if (nc == 0) return 1e300;
    auto coded = [&]() {
      const uint64_t b0 = ec.dry_bits();
      encode_inter_block(r, c, wl, hl);
      return key_lambda_ * (double)(ec.dry_bits() - b0) +
             (double)(key_sse(0, r, c, wl, hl) + key_sse(1, r, c, wl - 1, hl - 1) + key_sse(2, r, c, wl - 1, hl - 1));
    };
    int won = 0;
    if (nc > 1) {
      key_state(before, r, c, wl, hl, true);
      double best = 1e300;
      for (int i = 0; i < nc; i++) {
        if (i) key_state(before, r, c, wl, hl, false);
        inter_make(r, c, wl, hl, cands[i], &L, 1);
        const double v = coded();
        if (v < best) best = v, won = i;
      }
      key_state(before, r, c, wl, hl, false);
    }
    inter_make(r, c, wl, hl, cands[won], &L);
    return coded();
  }

  void ird_set(int r, int c, int bl, int kind, const KeyChoice& choice) {
    const int n4 = 1 << (bl - 2);
    for (int i = 0; i < n4; i++)
      for (int j = 0; j < n4; j++) {
        const int at = ((r + i) & 15) * 16 + ((c + j) & 15);
        sb_bl_[at] = (uint8_t)bl;
        sb_kind_[at] = (uint8_t)kind;
        sb_choice_[at] = choice;
      }
  }

  // Decides the square of side 1 << bl at (r, c) of an inter frame, leaves
  // it coded (counting) and returns what it costs. The decisions go to
  // sb_bl_, sb_kind_ and sb_choice_.
  double ird_node(int r, int c, int bl) {
    if (r >= e.mi_rows_ || c >= e.mi_cols_) return 0;
    const EncoderConfig& cfg = e.cfg_;
    const InterData& d = *e.inter_;
    const int n4 = 1 << (bl - 2), half = n4 >> 1;
    const bool fits = (r + half) < e.mi_rows_ && (c + half) < e.mi_cols_;
    const bool must_split = bl > 3 && (!fits || bl > cfg.max_block_log2);
    // The block the pixel stage made here: of this size, smaller (the square
    // is split), or larger (the square is part of it, and can only become
    // intra blocks).
    const int ibl = d.blk[(size_t)(r >> 1) * d.w8 + (c >> 1)];
    int nsym;
    uint16_t* pc = partition_cdf(r, c, bl, &nsym);
    KeySnap& before = snap_[0][bl - 3];
    KeySnap& kept = snap_[1][bl - 3];
    key_state(before, r, c, bl, true);
    double best = 1e300, inter_cost = 1e300;
    int kind = -1;
    // Smaller intra blocks are worth a try.
    bool smaller = bl > 3 && bl > cfg.min_block_log2 && bl > cfg.intra_rd_min;
    KeyChoice choice{};
    if (!must_split) {
      const double none = key_lambda_ * SymbolEncoder::cost_q8(pc, PARTITION_NONE);
      // The inter blocks coded on trial besides the one that is there (inter_rd).
      InterCand cands[IRD_CANDS];
      const int nc = e.mc_on_ ? inter_cands(r, c, bl, ibl, cands) : 0;
      bool dirty = false;      // the square is not as `before` has it
      bool no_residual = false;  // the best inter block has none
      auto coded = [&]() {
        const uint64_t b0 = ec.dry_bits();
        encode_inter_block(r, c, bl);
        const uint64_t bits = ec.dry_bits() - b0;
        const double cost = none + key_lambda_ * (double)bits +
                            (double)(key_sse(0, r, c, bl) + key_sse(1, r, c, bl - 1) + key_sse(2, r, c, bl - 1));
        dirty = true;
        if (cost < best) {
          best = inter_cost = cost;
          kind = 0;
          no_residual = mi(e.mi_skip_, r, c) != 0;
          key_state(kept, r, c, bl, true);
        }
      };
      if (ibl == bl) {
        coded();
        // A block without a residual is predicted well enough.
        if (no_residual && nc == 0) {
          ird_set(r, c, bl, 0, choice);
          return best;
        }
      }
      const int xfast = 1;  // candidates are compared with DCTs alone
      int won = -1;
      for (int i = 0; i < nc; i++) {
        if (dirty) key_state(before, r, c, bl, false);
        const double b0 = best;
        inter_make(r, c, bl, bl, cands[i], &obmc_[bl - 3], xfast);
        coded();
        if (best < b0) won = i;
      }
      // The winner again, with the transforms chosen as carefully as those of the other blocks.
      if (won >= 0) {
        key_state(before, r, c, bl, false);
        inter_make(r, c, bl, bl, cands[won], &obmc_[bl - 3]);
        coded();
      }
      // An inter block without a residual is predicted well enough: no intra
      // block, and nothing smaller unless the pixel stage made that.
      if (kind == 0 && no_residual) {
        smaller = false;
        if (ibl >= bl) {
          key_state(kept, r, c, bl, false);
          ird_set(r, c, bl, 0, choice);
          return best;
        }
      } else {
        if (dirty) key_state(before, r, c, bl, false);
        KeyChoice ch{};
        uint64_t ibits = 0;
        // The luma block alone tells when the intra block has lost: against
        // the inter block, and by more than smaller blocks could make up.
        double luma = 0;
        const double intra = none + ird_block(r, c, bl, ch, &ibits,
                                              kind == 0 ? (double)cfg.intra_rd_exit * inter_cost - none : 1e300, &luma);
        if (intra >= 1e300) {
          if (none + luma > (double)cfg.intra_rd_prune * inter_cost) smaller = false;
        } else {
          // Not where it has few bits for its size already.
          if ((double)ibits < (double)cfg.intra_rd_split * 256.0 * (double)(n4 * n4 / 4)) smaller = false;
          if (cfg.key_rd_prune && mi(e.mi_skip_, r, c)) smaller = false;
          if (intra > (double)cfg.intra_rd_prune * inter_cost) smaller = false;
        }
        if (intra < best) {
          best = intra;
          kind = 1;
          choice = ch;
          key_state(kept, r, c, bl, true);
        }
      }
      // The square as two inter blocks, one above the other or side by
      // side: each the candidate that costs least.
      const double xbias = (double)cfg.rect_bias;
      if (e.rect_ && bl >= 4 && r + n4 <= e.mi_rows_ && c + n4 <= e.mi_cols_ && !(kind == 0 && no_residual)) {
        for (int part = 1; part <= 2; part++) {
          key_state(before, r, c, bl, false);
          double cost = key_lambda_ * SymbolEncoder::cost_q8(pc, part == 1 ? PARTITION_HORZ : PARTITION_VERT);
          for (int k = 0; k < 2 && cost * xbias < best; k++)
            cost += ird_rect(r + (part == 1 ? k * half : 0), c + (part == 2 ? k * half : 0), part == 1 ? bl : bl - 1,
                             part == 1 ? bl - 1 : bl);
          if (cost * xbias < best) {
            best = cost * xbias;
            kind = 0;
            key_state(kept, r, c, bl, true);
          }
        }
      }
      key_state(before, r, c, bl, false);
    }
    if (bl > 3 && (must_split || ibl < bl || smaller)) {
      double split = fits ? key_lambda_ * SymbolEncoder::cost_q8(pc, PARTITION_SPLIT) : 0;
      for (int k = 0; k < 4 && split < best; k++) split += ird_node(r + (k >> 1) * half, c + (k & 1) * half, bl - 1);
      if (split < best) return split;
    }
    key_state(kept, r, c, bl, false);
    ird_set(r, c, bl, kind, choice);
    return best;
  }

  void reset_block_context(int r, int c, int n4) { reset_block_context(r, c, n4, n4); }
  void reset_block_context(int r, int c, int w4, int h4) {
    for (int p = 0; p < 3; p++) {
      const int ss = p > 0;
      for (int i = c >> ss; i < ((c + w4) >> ss); i++) above_level[p][i] = above_dc[p][i] = 0;
      for (int i = r >> ss; i < ((r + h4) >> ss); i++) left_level[p][i] = left_dc[p][i] = 0;
    }
  }

  // What a block w4 by h4 MI units leaves in InterTxSizes: transform blocks
  // 1 << wl samples wide and 1 << hl high.
  void set_mi_tx(int r, int c, int w4, int h4, int wl, int hl) {
    for (int i = 0; i < h4; i++) {
      memset(&mi(e.mi_tx_, r + i, c), wl, w4);
      memset(&mi(e.mi_txh_, r + i, c), hl, w4);
    }
  }

  // ---- inter blocks --------------------------------------------------------

  int16_t* mi_mv(int r, int c) { return &e.mi_mv_[((size_t)r * e.mi_stride_ + c) * 2]; }

  int16_t* mi_mv2(int r, int c) { return &e.mi_mv2_[((size_t)r * e.mi_stride_ + c) * 2]; }

  // The references of the block find_mv_stack works for; stack_ref2 is 0
  // unless it is a compound block.
  int stack_ref = LAST_FRAME, stack_ref2 = 0;

  static bool has_newmv(int mode) {
    return mode == NEWMV || mode == NEW_NEWMV || mode == NEAR_NEWMV || mode == NEW_NEARMV ||
           mode == NEAREST_NEWMV || mode == NEW_NEARESTMV;
  }
  // Lower precision process: quarter sample unless the frame has 1/8-sample vectors.
  void lower_precision(const int16_t* m, int out[2]) const {
    for (int i = 0; i < 2; i++) out[i] = (m[i] & 1) && !e.hp_ ? m[i] + (m[i] > 0 ? -1 : 1) : m[i];
  }

  // Add reference motion vector process with the search stack and compound
  // search stack processes.
  void add_ref_mv(int mr, int mc, int weight, MvStack& s, int& found, int& new_count) {
    const int ref[2] = {mi(e.mi_ref_, mr, mc), mi(e.mi_ref2_, mr, mc)};
    if (ref[0] <= INTRA_FRAME) return;
    const bool is_new = has_newmv(mi(e.mi_ymode_, mr, mc));
    if (stack_ref2) {
      if (ref[0] != stack_ref || ref[1] != stack_ref2) return;
      int a[2], b[2];
      lower_precision(mi_mv(mr, mc), a);
      lower_precision(mi_mv2(mr, mc), b);
      found = 1;
      new_count += is_new;
      for (int i = 0; i < s.num; i++)
        if (s.mv[i][0] == a[0] && s.mv[i][1] == a[1] && s.mv2[i][0] == b[0] && s.mv2[i][1] == b[1]) {
          s.weight[i] += weight;
          return;
        }
      if (s.num < MAX_REF_MV_STACK_SIZE) {
        s.mv[s.num][0] = (int16_t)a[0];
        s.mv[s.num][1] = (int16_t)a[1];
        s.mv2[s.num][0] = (int16_t)b[0];
        s.mv2[s.num][1] = (int16_t)b[1];
        s.weight[s.num] = weight;
        s.num++;
      }
      return;
    }
    for (int list = 0; list < 2; list++) {
      if (ref[list] != stack_ref) continue;
      int cand[2];
      lower_precision(list ? mi_mv2(mr, mc) : mi_mv(mr, mc), cand);
      new_count += is_new;
      found = 1;
      int i = 0;
      for (; i < s.num; i++)
        if (s.mv[i][0] == cand[0] && s.mv[i][1] == cand[1]) break;
      if (i < s.num) {
        s.weight[i] += weight;
      } else if (s.num < MAX_REF_MV_STACK_SIZE) {
        s.mv[s.num][0] = (int16_t)cand[0];
        s.mv[s.num][1] = (int16_t)cand[1];
        s.weight[s.num] = weight;
        s.num++;
      }
    }
  }

  void scan_row(int r, int c, int bw4, int delta_row, MvStack& s, int& found, int& new_count) {
    const int end4 = av1c_min(av1c_min(bw4, e.mi_cols_ - c), 16);
    const bool far = av1c_abs(delta_row) > 1;
    int delta_col = 0;
    if (far) {
      delta_row += r & 1;
      delta_col = 1 - (c & 1);
    }
    for (int i = 0; i < end4;) {
      const int mr = r + delta_row, mc = c + delta_col + i;
      if (!is_inside(mr, mc)) break;
      int len = av1c_min(bw4, 1 << (mi(e.mi_bl_, mr, mc) - 2));
      if (far) len = av1c_max(2, len);
      if (bw4 >= 16) len = av1c_max(4, len);
      add_ref_mv(mr, mc, len * 2, s, found, new_count);
      i += len;
    }
  }

  void scan_col(int r, int c, int bh4, int delta_col, MvStack& s, int& found, int& new_count) {
    const int end4 = av1c_min(av1c_min(bh4, e.mi_rows_ - r), 16);
    const bool far = av1c_abs(delta_col) > 1;
    int delta_row = 0;
    if (far) {
      delta_row = 1 - (r & 1);
      delta_col += c & 1;
    }
    for (int i = 0; i < end4;) {
      const int mr = r + delta_row + i, mc = c + delta_col;
      if (!is_inside(mr, mc)) break;
      int len = av1c_min(bh4, 1 << (mi(e.mi_bh_, mr, mc) - 2));
      if (far) len = av1c_max(2, len);
      if (bh4 >= 16) len = av1c_max(4, len);
      add_ref_mv(mr, mc, len * 2, s, found, new_count);
      i += len;
    }
  }

  void scan_point(int r, int c, int delta_row, int delta_col, MvStack& s, int& found,
                  int& new_count) {
    const int mr = r + delta_row, mc = c + delta_col;
    if (is_inside(mr, mc) && e.mi_stamp_[(size_t)mr * e.mi_stride_ + mc] == e.stamp_)
      add_ref_mv(mr, mc, 4, s, found, new_count);
  }

  // Temporal sample process: what the motion field has at an offset from
  // the block, for its references.
  void add_tpl_ref_mv(int r, int c, int delta_row, int delta_col, MvStack& s) {
    const int mr = (r + delta_row) | 1, mc = (c + delta_col) | 1;
    if (!is_inside(mr, mc)) return;
    const InterData& d = *e.inter_;
    const int16_t* f = d.mf.data() + ((size_t)(mr >> 1) * d.w8 + (mc >> 1)) * 4;
    const bool first = delta_row == 0 && delta_col == 0;
    if (first) s.zero_ctx = 1;
    if (f[0] == -32768) return;
    // Per list: the vector into LAST_FRAME or into GOLDEN_FRAME.
    int a[2], b[2] = {0, 0};
    lower_precision(f + (stack_ref == GOLDEN_FRAME ? 2 : 0), a);
    if (stack_ref2) lower_precision(f + (stack_ref2 == GOLDEN_FRAME ? 2 : 0), b);
    if (first)
      s.zero_ctx = av1c_abs(a[0]) >= 16 || av1c_abs(a[1]) >= 16 || av1c_abs(b[0]) >= 16 || av1c_abs(b[1]) >= 16;
    int i = 0;
    for (; i < s.num; i++)
      if (s.mv[i][0] == a[0] && s.mv[i][1] == a[1] && (!stack_ref2 || (s.mv2[i][0] == b[0] && s.mv2[i][1] == b[1])))
        break;
    if (i < s.num) {
      s.weight[i] += 2;
    } else if (s.num < MAX_REF_MV_STACK_SIZE) {
      s.mv[s.num][0] = (int16_t)a[0];
      s.mv[s.num][1] = (int16_t)a[1];
      s.mv2[s.num][0] = (int16_t)b[0];
      s.mv2[s.num][1] = (int16_t)b[1];
      s.weight[s.num] = 2;
      s.num++;
    }
  }

  static void sort_stack(MvStack& s, int start, int end) {
    while (end > start) {
      int new_end = start;
      for (int i = start + 1; i < end; i++)
        if (s.weight[i - 1] < s.weight[i]) {
          std::swap(s.weight[i - 1], s.weight[i]);
          std::swap(s.mv[i - 1][0], s.mv[i][0]);
          std::swap(s.mv[i - 1][1], s.mv[i][1]);
          std::swap(s.mv2[i - 1][0], s.mv2[i][0]);
          std::swap(s.mv2[i - 1][1], s.mv2[i][1]);
          new_end = i;
        }
      end = new_end;
    }
  }

  // Find MV stack process for a block with the references stack_ref and
  // stack_ref2, without global motion and without temporal candidates.
  void find_mv_stack(int r, int c, int bl, MvStack& s) { find_mv_stack(r, c, bl, bl, s); }
  // The same for a block 1 << wl samples wide and 1 << hl high.
  void find_mv_stack(int r, int c, int wl, int hl, MvStack& s) {
    const int bw4 = 1 << (wl - 2), bh4 = 1 << (hl - 2);
    memset(&s, 0, sizeof(s));
    int new_count = 0, found = 0;
    scan_row(r, c, bw4, -1, s, found, new_count);
    int found_above = found;
    found = 0;
    scan_col(r, c, bh4, -1, s, found, new_count);
    int found_left = found;
    found = 0;
    // (Whether the block has a top right is whether that is coded: see scan_point.)
    if (av1c_max(bw4, bh4) <= 16) scan_point(r, c, -1, bw4, s, found, new_count);
    if (found) found_above = 1;
    const int close_matches = found_above + found_left;
    const int num_nearest = s.num, num_new = new_count;
    for (int i = 0; i < num_nearest; i++) s.weight[i] += REF_CAT_LEVEL;
    s.zero_ctx = 0;
    if (e.use_mf_) {  // temporal scan process
      const int step_h = bh4 >= 16 ? 4 : 2, step_w = bw4 >= 16 ? 4 : 2;
      for (int dr = 0; dr < av1c_min(bh4, 16); dr += step_h)
        for (int dc = 0; dc < av1c_min(bw4, 16); dc += step_w) add_tpl_ref_mv(r, c, dr, dc, s);
      if (bh4 >= 2 && bh4 < 16 && bw4 >= 2 && bw4 < 16) {
        const int pos[3][2] = {{bh4, -2}, {bh4, bw4}, {bh4 - 2, bw4}};
        for (int i = 0; i < 3; i++) {
          const int row = (r & 15) + pos[i][0], col = (c & 15) + pos[i][1];
          if (row >= 0 && row < 16 && col >= 0 && col < 16) add_tpl_ref_mv(r, c, pos[i][0], pos[i][1], s);
        }
      }
    }
    scan_point(r, c, -1, -1, s, found, new_count);
    if (found) found_above = 1;
    found = 0;
    scan_row(r, c, bw4, -3, s, found, new_count);
    if (found) found_above = 1;
    found = 0;
    scan_col(r, c, bh4, -3, s, found, new_count);
    if (found) found_left = 1;
    found = 0;
    if (bh4 > 1) scan_row(r, c, bw4, -5, s, found, new_count);
    if (found) found_above = 1;
    found = 0;
    if (bw4 > 1) scan_col(r, c, bh4, -5, s, found, new_count);
    if (found) found_left = 1;
    const int total_matches = found_above + found_left;
    sort_stack(s, 0, num_nearest);
    sort_stack(s, num_nearest, s.num);

    if (s.num < 2) {  // extra search process
      const int w4 = av1c_min(av1c_min(16, bw4), e.mi_cols_ - c);
      const int h4 = av1c_min(av1c_min(16, bh4), e.mi_rows_ - r);
      const int num4 = av1c_min(w4, h4);
      // Compound blocks: vectors of neighbours into the same reference
      // (RefIdMvs) and into another one (RefDiffMvs), per list. A vector into
      // a reference on the other side in time is negated.
      int16_t id_mv[2][2][2], diff_mv[2][2][2];
      int id_n[2] = {0, 0}, diff_n[2] = {0, 0};
      for (int pass = 0; pass < 2; pass++) {
        int idx = 0;
        while (idx < num4 && s.num < 2) {
          const int mr = pass == 0 ? r - 1 : r + idx, mc = pass == 0 ? c + idx : c - 1;
          if (!is_inside(mr, mc)) break;
          const int ref[2] = {mi(e.mi_ref_, mr, mc), mi(e.mi_ref2_, mr, mc)};
          for (int cl = 0; cl < 2; cl++) {
            if (ref[cl] <= INTRA_FRAME) continue;
            const int16_t* m0 = cl ? mi_mv2(mr, mc) : mi_mv(mr, mc);
            if (stack_ref2) {
              for (int list = 0; list < 2; list++) {
                const int want = list ? stack_ref2 : stack_ref;
                if (ref[cl] == want && id_n[list] < 2) {
                  id_mv[list][id_n[list]][0] = m0[0];
                  id_mv[list][id_n[list]++][1] = m0[1];
                } else if (diff_n[list] < 2) {
                  const int sign = e.sign_bias_[ref[cl]] != e.sign_bias_[want] ? -1 : 1;
                  diff_mv[list][diff_n[list]][0] = (int16_t)(sign * m0[0]);
                  diff_mv[list][diff_n[list]++][1] = (int16_t)(sign * m0[1]);
                }
              }
              continue;
            }
            const int sign = e.sign_bias_[ref[cl]] != e.sign_bias_[stack_ref] ? -1 : 1;
            const int16_t m[2] = {(int16_t)(sign * m0[0]), (int16_t)(sign * m0[1])};
            int i = 0;
            for (; i < s.num; i++)
              if (s.mv[i][0] == m[0] && s.mv[i][1] == m[1]) break;
            if (i == s.num) {
              s.mv[i][0] = m[0];
              s.mv[i][1] = m[1];
              s.weight[i] = 2;
              s.num++;
            }
          }
          idx += 1 << (mi(pass == 0 ? e.mi_bl_ : e.mi_bh_, mr, mc) - 2);
        }
      }
      if (stack_ref2) {
        int16_t comb[2][2][2] = {};  // [position][list]; what stays zero is GlobalMvs
        for (int list = 0; list < 2; list++) {
          int n = 0;
          for (int i = 0; i < id_n[list]; i++, n++) memcpy(comb[n][list], id_mv[list][i], 4);
          for (int i = 0; i < diff_n[list] && n < 2; i++, n++) memcpy(comb[n][list], diff_mv[list][i], 4);
        }
        auto push = [&](int k) {
          memcpy(s.mv[s.num], comb[k][0], 4);
          memcpy(s.mv2[s.num], comb[k][1], 4);
          s.weight[s.num++] = 2;
        };
        if (s.num == 1) {
          push(memcmp(comb[0][0], s.mv[0], 4) == 0 && memcmp(comb[0][1], s.mv2[0], 4) == 0 ? 1 : 0);
        } else {
          push(0);
          push(1);
        }
      } else {
        for (int i = s.num; i < 2; i++) s.mv[i][0] = s.mv[i][1] = 0;  // GlobalMvs[0]
      }
    }

    // Context and clamping process.
    for (int i = 0; i < s.num; i++) {
      int z = 0;
      if (i + 1 < s.num) {
        if (s.weight[i] >= REF_CAT_LEVEL) z = s.weight[i + 1] < REF_CAT_LEVEL;
        else z = 2;
      }
      s.drl_ctx[i] = (uint8_t)z;
    }
    const int border_r = MV_BORDER + (4 * bh4) * 8, border_c = MV_BORDER + (4 * bw4) * 8;
    const int top = -(r * 4 * 8), bottom = (e.mi_rows_ - bh4 - r) * 4 * 8;
    const int left = -(c * 4 * 8), right = (e.mi_cols_ - bw4 - c) * 4 * 8;
    for (int i = 0; i < s.num; i++) {
      s.mv[i][0] = (int16_t)av1c_clamp(s.mv[i][0], top - border_r, bottom + border_r);
      s.mv[i][1] = (int16_t)av1c_clamp(s.mv[i][1], left - border_c, right + border_c);
      s.mv2[i][0] = (int16_t)av1c_clamp(s.mv2[i][0], top - border_r, bottom + border_r);
      s.mv2[i][1] = (int16_t)av1c_clamp(s.mv2[i][1], left - border_c, right + border_c);
    }
    if (close_matches == 0) {
      s.new_ctx = av1c_min(total_matches, 1);
      s.ref_ctx = total_matches;
    } else if (close_matches == 1) {
      s.new_ctx = 3 - av1c_min(num_new, 1);
      s.ref_ctx = 2 + total_matches;
    } else {
      s.new_ctx = 5 - av1c_min(num_new, 1);
      s.ref_ctx = 5;
    }
  }

  void write_mv_component(int comp, int d) {
    ec.symbol(d < 0, cdf.mv_sign[comp], 2);
    const int o = av1c_abs(d) - 1;
    const int cls = (o >> 3) < 2 ? 0 : msb((unsigned)(o >> 3));
    ec.symbol(cls, cdf.mv_class[comp], 11);
    if (cls == 0) {
      const int bit = o >> 3;
      ec.symbol(bit, cdf.mv_class0_bit[comp], 2);
      ec.symbol((o >> 1) & 3, cdf.mv_class0_fr[comp][bit], 4);
      if (e.hp_) ec.symbol(o & 1, cdf.mv_class0_hp[comp], 2);
    } else {
      const int rem = o - (2 << (cls + 2));
      for (int i = 0; i < cls; i++) ec.symbol((rem >> (3 + i)) & 1, cdf.mv_bit[comp][i], 2);
      ec.symbol((rem >> 1) & 3, cdf.mv_fr[comp], 4);
      if (e.hp_) ec.symbol(rem & 1, cdf.mv_hp[comp], 2);
    }
  }

  // Calls f(row, col) in MI units for the luma transform blocks of side
  // 1 << tx of the block of side 1 << n at (r, c), in the order of the
  // transform tree; blocks that start outside the frame do not exist.
  template <class F>
  void for_each_tb(int r, int c, int n, int tx, F f) {
    if (r >= e.mi_rows_ || c >= e.mi_cols_) return;
    if (n == tx) {
      f(r, c);
      return;
    }
    const int h = 1 << (n - 3);
    for_each_tb(r, c, n - 1, tx, f);
    for_each_tb(r, c + h, n - 1, tx, f);
    for_each_tb(r + h, c, n - 1, tx, f);
    for_each_tb(r + h, c + h, n - 1, tx, f);
  }

  // read_var_tx_size for a block whose luma transform blocks all have side
  // 1 << tx. n is the side of the current node, bl that of the block.
  void write_var_tx(int r, int c, int n, int depth, int tx, int bl, bool avail_u, bool avail_l) {
    if (r >= e.mi_rows_ || c >= e.mi_cols_) return;
    const int n4 = 1 << (n - 2);
    bool split = false;
    if (n > 2 && depth < 2) {
      split = tx < n;
      // Transform widths above and to the left; inside the block they are
      // those of the nodes already written.
      const bool top_edge = (r & ((1 << (bl - 2)) - 1)) == 0;
      const bool left_edge = (c & ((1 << (bl - 2)) - 1)) == 0;
      const int above_w = top_edge && !avail_u ? 64 : 1 << mi(e.mi_tx_, r - 1, c);
      const int left_h = left_edge && !avail_l ? 64 : 1 << mi(e.mi_txh_, r, c - 1);
      const int ctx = (n != bl) * 3 + (TX_64X64 - (bl - 2)) * 6 + (above_w < (1 << n)) +
                      (left_h < (1 << n));
      ec.symbol(split, cdf.txfm_split[ctx], 2);
    }
    if (split) {
      const int h = n4 >> 1;
      write_var_tx(r, c, n - 1, depth + 1, tx, bl, avail_u, avail_l);
      write_var_tx(r, c + h, n - 1, depth + 1, tx, bl, avail_u, avail_l);
      write_var_tx(r + h, c, n - 1, depth + 1, tx, bl, avail_u, avail_l);
      write_var_tx(r + h, c + h, n - 1, depth + 1, tx, bl, avail_u, avail_l);
    } else {
      set_mi_tx(r, c, n4, n4, n, n);
    }
  }

  // read_block_tx_size of an inter block twice as long as it is wide
  // (1 << wl by 1 << hl samples), with residual: one transform block, or
  // (two) two square ones, which are not split further.
  void write_rect_tx(int r, int c, int wl, int hl, bool two, bool avail_u, bool avail_l) {
    const int bl = av1c_max(wl, hl), s = av1c_min(wl, hl), w4 = 1 << (wl - 2), h4 = 1 << (hl - 2);
    const int base = (TX_64X64 - (bl - 2)) * 6;
    {
      const int above_w = !avail_u ? 64 : 1 << mi(e.mi_tx_, r - 1, c);
      const int left_h = !avail_l ? 64 : 1 << mi(e.mi_txh_, r, c - 1);
      ec.symbol(two, cdf.txfm_split[base + (above_w < (1 << wl)) + (left_h < (1 << hl))], 2);
    }
    if (!two) return set_mi_tx(r, c, w4, h4, wl, hl);
    const int s4 = 1 << (s - 2);
    for (int k = 0; k < 2; k++) {
      const int tr = r + (hl > wl ? k * s4 : 0), tc = c + (wl > hl ? k * s4 : 0);
      if (tr >= e.mi_rows_ || tc >= e.mi_cols_) continue;
      // Above and to the left: the block's neighbours, or its first square.
      const int above_w = tr == r && !avail_u ? 64 : 1 << mi(e.mi_tx_, tr - 1, tc);
      const int left_h = tc == c && !avail_l ? 64 : 1 << mi(e.mi_txh_, tr, tc - 1);
      ec.symbol(0, cdf.txfm_split[3 + base + (above_w < (1 << s)) + (left_h < (1 << s))], 2);
      set_mi_tx(tr, tc, s4, s4, s, s);
    }
  }

  // interp_filter of an inter block (with enable_dual_filter 0), when the
  // frame lets blocks name their filter; returns the block's filter. A block
  // whose vectors are whole samples in luma and chroma predicts the same with
  // any filter and names the one that costs the fewest bits.
  int write_interp_filter(int r, int c, size_t unit, int mode, int ref, bool comp, bool avail_u,
                          bool avail_l, const int16_t* mv, const int16_t* mv2) {
    const InterData& d = *e.inter_;
    const int frame = d.filt[(size_t)d.w8 * d.h8];
    if (frame != 4) return frame;
    if (mode == GLOBALMV || mode == GLOBAL_GLOBALMV) return 0;  // EIGHTTAP
    int ctx = comp * 4, left = 3, above = 3;
    if (avail_l && (mi(e.mi_ref_, r, c - 1) == ref || mi(e.mi_ref2_, r, c - 1) == ref))
      left = mi(e.mi_filt_, r, c - 1);
    if (avail_u && (mi(e.mi_ref_, r - 1, c) == ref || mi(e.mi_ref2_, r - 1, c) == ref))
      above = mi(e.mi_filt_, r - 1, c);
    ctx += left == above ? left : (left == 3 ? above : (above == 3 ? left : 3));
    int filt = d.filt[unit];
    if (!((mv[0] | mv[1] | (comp ? mv2[0] | mv2[1] : 0)) & 15)) {
      filt = 0;
      for (int f = 1; f < 3; f++)
        if (symbol_bits(cdf.interp_filter[ctx], f) < symbol_bits(cdf.interp_filter[ctx], filt)) filt = f;
    }
    ec.symbol(filt, cdf.interp_filter[ctx], 3);
    return filt;
  }

  // Writes the mode info and residual of an inter block whose motion vector
  // and quantized coefficients were produced by the pixel stages.
  void encode_inter_block(int r, int c, int bl) {
    if (e.inter_->intra[(size_t)(r >> 1) * e.inter_->w8 + (c >> 1)]) return encode_intra_in_inter(r, c, bl);
    encode_inter_block(r, c, bl, bl);
  }
  // The same for an inter block 1 << wl samples wide and 1 << hl high: a
  // square, or half of one (InterData::part).
  void encode_inter_block(int r, int c, int wl, int hl) {
    const InterData& d = *e.inter_;
    const size_t unit = (size_t)(r >> 1) * d.w8 + (c >> 1);
    if (ird) mark_decoded(r, c, wl, hl);
    const int bl = av1c_max(wl, hl), w4 = 1 << (wl - 2), h4 = 1 << (hl - 2);
    const bool rect = wl != hl;
    const int16_t mv[2] = {d.mv[unit * 2], d.mv[unit * 2 + 1]};
    const bool comp = d.comp && d.ref[unit] == 2;
    const int16_t mv2[2] = {comp ? d.mv2[unit * 2] : (int16_t)0, comp ? d.mv2[unit * 2 + 1] : (int16_t)0};
    const int tx = d.tx[unit];
    int any = d.eob[1][unit] | d.eob[2][unit];
    for_each_luma_tb(r, c, wl, hl, tx, [&](int tr, int tc, int, int) { any |= d.eob[0][(size_t)(tr >> 1) * d.w8 + (tc >> 1)]; });
    const int skip = !any;
    const bool avail_u = is_inside(r - 1, c), avail_l = is_inside(r, c - 1);
    const int above_ref = avail_u ? mi(e.mi_ref_, r - 1, c) : INTRA_FRAME;
    const int left_ref = avail_l ? mi(e.mi_ref_, r, c - 1) : INTRA_FRAME;
    const bool above_intra = above_ref <= INTRA_FRAME, left_intra = left_ref <= INTRA_FRAME;
    // The second reference of the neighbours: 0 unless one is a compound block.
    const int above_ref2 = avail_u ? mi(e.mi_ref2_, r - 1, c) : 0;
    const int left_ref2 = avail_l ? mi(e.mi_ref2_, r, c - 1) : 0;
    const bool above_single = above_ref2 <= INTRA_FRAME, left_single = left_ref2 <= INTRA_FRAME;

    const size_t bits0 = ec.bits_used();
    MvStack st;
    if (e.skip_mode_) {
      // A skip mode block is a compound block of the two references of
      // skip mode with the first vectors of the stack and no residual.
      bool is = false;
      const int frame_filt = d.filt[(size_t)d.w8 * d.h8];
      if (comp && skip) {
        stack_ref = LAST_FRAME;
        stack_ref2 = GOLDEN_FRAME;
        find_mv_stack(r, c, wl, hl, st);
        is = st.mv[0][0] == mv[0] && st.mv[0][1] == mv[1] && st.mv2[0][0] == mv2[0] && st.mv2[0][1] == mv2[1];
        // A skip mode block predicts with EIGHTTAP when blocks name their filters.
        if (frame_filt == 4 && d.filt[unit] != 0 && ((mv[0] | mv[1] | mv2[0] | mv2[1]) & 15)) is = false;
        // And with the mean of its two predictions.
        if (d.mask[unit]) is = false;
      }
      write_skip_mode(r, c, is);
      if (is) {
        write_cdef(r, c, 1);
        write_delta_q(rect ? 0 : bl, 1);
        set_mi_tx(r, c, w4, h4, wl, hl);
        reset_block_context(r, c, w4, h4);
        stats.bits_mode += ec.bits_used() - bits0;
        stats.tx[tx - 3]++;
        stats.blocks[bl - 3]++;
        stats.skips++;
        stats.modes[0]++;
        stats.comp++;
        stats.skip_modes++;
        set_inter_mi(r, c, wl, hl, NEAREST_NEARESTMV, 1, LAST_FRAME, GOLDEN_FRAME, mv, mv2, 1,
                     frame_filt == 4 ? 0 : frame_filt);
        return;
      }
    }
    int skip_ctx = 0;
    if (avail_u) skip_ctx += mi(e.mi_skip_, r - 1, c);
    if (avail_l) skip_ctx += mi(e.mi_skip_, r, c - 1);
    ec.symbol(skip, cdf.skip[skip_ctx], 2);
    write_cdef(r, c, skip);
    write_delta_q(rect ? 0 : bl, skip);

    int inter_ctx = 0;
    if (avail_u && avail_l) inter_ctx = (left_intra && above_intra) ? 3 : (left_intra || above_intra);
    else if (avail_u || avail_l) inter_ctx = 2 * (avail_u ? above_intra : left_intra);
    ec.symbol(1, cdf.is_inter[inter_ctx], 2);

    // read_ref_frames. count_refs counts both references of the neighbours;
    // a reference that is not there is 0.
    auto count = [&](int lo, int hi) {
      auto in = [&](int f) { return f >= lo && f <= hi; };
      return in(above_ref) + in(above_ref2) + in(left_ref) + in(left_ref2);
    };
    auto count_ctx = [](int a, int b) { return a < b ? 0 : (a == b ? 1 : 2); };
    const int fwd_ctx = count_ctx(count(LAST_FRAME, GOLDEN_FRAME), count(BWDREF_FRAME, ALTREF_FRAME));
    if (d.comp) {  // reference_select: comp_mode
      auto backward = [](int f) { return f >= BWDREF_FRAME && f <= ALTREF_FRAME; };
      int ctx = 1;
      if (avail_u && avail_l) {
        if (above_single && left_single) ctx = backward(above_ref) ^ backward(left_ref);
        else if (above_single) ctx = 2 + (backward(above_ref) || above_intra);
        else if (left_single) ctx = 2 + (backward(left_ref) || left_intra);
        else ctx = 4;
      } else if (avail_u) {
        ctx = above_single ? backward(above_ref) : 3;
      } else if (avail_l) {
        ctx = left_single ? backward(left_ref) : 3;
      }
      ec.symbol(comp, cdf.comp_mode[ctx], 2);
    }
    const int ref = comp || !(d.refs > 1 && d.ref[unit] == 1) ? LAST_FRAME : GOLDEN_FRAME;
    if (comp) {
      // LAST_FRAME with GOLDEN_FRAME: comp_ref_type = UNIDIR_COMP_REFERENCE,
      // uni_comp_ref = 0, uni_comp_ref_p1 = 1, uni_comp_ref_p2 = 1.
      auto samedir = [](int a, int b) { return (a >= BWDREF_FRAME) == (b >= BWDREF_FRAME); };
      const bool above_comp = avail_u && !above_intra && !above_single;
      const bool left_comp = avail_l && !left_intra && !left_single;
      const bool above_uni = above_comp && samedir(above_ref, above_ref2);
      const bool left_uni = left_comp && samedir(left_ref, left_ref2);
      int ctx = 2;
      if (avail_u && !above_intra && avail_l && !left_intra) {
        const int sd = samedir(above_ref, left_ref);
        if (!above_comp && !left_comp) ctx = 1 + 2 * sd;
        else if (!above_comp) ctx = !left_uni ? 1 : 3 + sd;
        else if (!left_comp) ctx = !above_uni ? 1 : 3 + sd;
        else if (!above_uni && !left_uni) ctx = 0;
        else if (!above_uni || !left_uni) ctx = 2;
        else ctx = 3 + ((above_ref == BWDREF_FRAME) == (left_ref == BWDREF_FRAME));
      } else if (avail_u && avail_l) {
        if (above_comp) ctx = 1 + 2 * above_uni;
        else if (left_comp) ctx = 1 + 2 * left_uni;
      } else if (above_comp) {
        ctx = 4 * above_uni;
      } else if (left_comp) {
        ctx = 4 * left_uni;
      }
      ec.symbol(0, cdf.comp_ref_type[ctx], 2);
      ec.symbol(0, cdf.uni_comp_ref[fwd_ctx][0], 2);
      ec.symbol(1, cdf.uni_comp_ref[count_ctx(count(LAST2_FRAME, LAST2_FRAME),
                                              count(LAST3_FRAME, GOLDEN_FRAME))][1], 2);
      ec.symbol(1, cdf.uni_comp_ref[count_ctx(count(LAST3_FRAME, LAST3_FRAME),
                                              count(GOLDEN_FRAME, GOLDEN_FRAME))][2], 2);
    } else {
      // LAST_FRAME is single_ref_p1 = 0, p3 = 0, p4 = 0; GOLDEN_FRAME is
      // single_ref_p1 = 0, p3 = 1, p5 = 1.
      ec.symbol(0, cdf.single_ref[fwd_ctx][0], 2);
      ec.symbol(ref == GOLDEN_FRAME, cdf.single_ref[count_ctx(count(LAST_FRAME, LAST2_FRAME),
                                                            count(LAST3_FRAME, GOLDEN_FRAME))][2], 2);
      if (ref == GOLDEN_FRAME)
        ec.symbol(1, cdf.single_ref[count_ctx(count(LAST3_FRAME, LAST3_FRAME),
                                              count(GOLDEN_FRAME, GOLDEN_FRAME))][4], 2);
      else
        ec.symbol(0, cdf.single_ref[count_ctx(count(LAST_FRAME, LAST_FRAME),
                                              count(LAST2_FRAME, LAST2_FRAME))][3], 2);
    }

    stack_ref = ref;
    stack_ref2 = comp ? GOLDEN_FRAME : 0;
    find_mv_stack(r, c, wl, hl, st);
    auto same = [&](int i) { return st.mv[i][0] == mv[0] && st.mv[i][1] == mv[1]; };
    auto same2 = [&](int i) { return st.mv2[i][0] == mv2[0] && st.mv2[i][1] == mv2[1]; };
    auto delta_bits = [&](int i) {
      return ik_mv_bits(mv[0] - st.mv[i][0]) + ik_mv_bits(mv[1] - st.mv[i][1]);
    };
    auto delta_bits2 = [&](int i) {
      return ik_mv_bits(mv2[0] - st.mv2[i][0]) + ik_mv_bits(mv2[1] - st.mv2[i][1]);
    };
    // Which vectors are coded as a difference (new0: into the first
    // reference), and from which position of the stack.
    int mode = NEWMV, ref_mv_idx = 0;
    bool new0 = false, new1 = false, near = false;
    const int near_end = av1c_min(st.num, 4), new_end = av1c_min(av1c_max(st.num, 1), 3);
    if (comp) {
      mode = -1;
      if (same(0) && same2(0)) mode = NEAREST_NEARESTMV;
      for (int i = 1; i < near_end && mode < 0; i++)
        if (same(i) && same2(i)) mode = NEAR_NEARMV, ref_mv_idx = i;
      if (mode < 0 && !(mv[0] | mv[1] | mv2[0] | mv2[1])) mode = GLOBAL_GLOBALMV;
      if (mode < 0 && same(0)) mode = NEAREST_NEWMV;
      if (mode < 0 && same2(0)) mode = NEW_NEARESTMV;
      for (int i = 1; i < near_end && mode < 0; i++)
        if (same(i)) mode = NEAR_NEWMV, ref_mv_idx = i;
      for (int i = 1; i < near_end && mode < 0; i++)
        if (same2(i)) mode = NEW_NEARMV, ref_mv_idx = i;
      if (mode < 0) {
        mode = NEW_NEWMV;
        int best = 1 << 30;
        for (int i = 0; i < new_end; i++) {
          const int bits = delta_bits(i) + delta_bits2(i) + i;
          if (bits < best) best = bits, ref_mv_idx = i;
        }
      }
      new0 = mode == NEW_NEWMV || mode == NEW_NEARESTMV || mode == NEW_NEARMV;
      new1 = mode == NEW_NEWMV || mode == NEAREST_NEWMV || mode == NEAR_NEWMV;
      near = mode == NEAR_NEARMV || mode == NEAR_NEWMV || mode == NEW_NEARMV;
      ec.symbol(mode - NEAREST_NEARESTMV,
                cdf.compound_mode[spec::Compound_Mode_Ctx_Map[st.ref_ctx >> 1][av1c_min(st.new_ctx, 4)]], 8);
    } else {
      if (same(0)) {
        mode = NEARESTMV;
      } else if (same(1) || (st.num > 2 && same(2)) || (st.num > 3 && same(3))) {
        mode = NEARMV;
        ref_mv_idx = same(1) ? 1 : ((st.num > 2 && same(2)) ? 2 : 3);
      } else if (mv[0] == 0 && mv[1] == 0) {
        mode = GLOBALMV;
      } else {
        int best = 1 << 30;
        for (int i = 0; i < new_end; i++) {
          const int bits = delta_bits(i) + i;
          if (bits < best) best = bits, ref_mv_idx = i;
        }
      }
      new0 = mode == NEWMV;
      near = mode == NEARMV;
      ec.symbol(mode != NEWMV, cdf.new_mv[st.new_ctx], 2);
      if (mode != NEWMV) {
        ec.symbol(mode != GLOBALMV, cdf.zero_mv[st.zero_ctx], 2);
        if (mode != GLOBALMV) ec.symbol(mode != NEARESTMV, cdf.ref_mv[st.ref_ctx], 2);
      }
    }
    if (mode == NEWMV || mode == NEW_NEWMV || near) {
      const int first = near ? 1 : 0;
      for (int idx = first; idx < first + 2; idx++) {
        if (st.num > idx + 1) {
          const int more = ref_mv_idx != idx;
          ec.symbol(more, cdf.drl_mode[st.drl_ctx[idx]], 2);
          if (!more) break;
        }
      }
    }
    const size_t bits1 = ec.bits_used();
    int dump_d0 = 0, dump_d1 = 0;
    // assign_mv: a new vector is a difference from the stack at RefMvIdx.
    const int pos = st.num <= 1 ? 0 : ref_mv_idx;
    auto write_mv = [&](const int16_t* v, const int16_t* pred) {
      const int d0 = v[0] - pred[0], d1 = v[1] - pred[1];
      dump_d0 = d0;
      dump_d1 = d1;
      ec.symbol((d1 != 0) | ((d0 != 0) << 1), cdf.mv_joint, 4);
      if (d0) write_mv_component(0, d0);
      if (d1) write_mv_component(1, d1);
    };
    if (new0) write_mv(mv, st.mv[pos]);
    if (new1) write_mv(mv2, st.mv2[pos]);
    // read_motion_mode: use_obmc, of a block with one reference that has an inter block next to it.
    if (e.obmc_ && !comp && obmc_possible(r, c, wl, hl))
      ec.symbol(d.obmc[unit] != 0, cdf.use_obmc[3 * bl - 6 - (wl > hl ? 1 : (hl > wl ? 2 : 0))], 2);  // by MiSize
    // read_compound_type: a compound block says whether it blends with a mask, and which.
    const int cmask = comp ? d.mask[unit] : 0;
    if (comp && e.cfg_.masked_comp > 0) {
      int ctx = 0;
      if (avail_u && mi(e.mi_ref2_, r - 1, c) > INTRA_FRAME) ctx += mi(e.mi_cgi_, r - 1, c);
      if (avail_l && mi(e.mi_ref2_, r, c - 1) > INTRA_FRAME) ctx += mi(e.mi_cgi_, r, c - 1);
      ec.symbol(cmask != 0, cdf.comp_group_idx[ctx], 2);
      if (cmask) {
        const int size = 3 * bl - 6 - (wl > hl ? 1 : (hl > wl ? 2 : 0));  // MiSize
        if (has_wedge(wl, hl)) ec.symbol(cmask & 0x20 ? 0 : 1, cdf.compound_type[size], 2);  // COMPOUND_WEDGE, COMPOUND_DIFFWTD
        if (cmask & 0x20) ec.symbol(cmask & 15, cdf.wedge_index[size], 16);
        ec.literal((cmask >> 4) & 1, 1);  // wedge_sign or mask_type
      }
    }
    const size_t bits2 = ec.bits_used();
    const int filt = write_interp_filter(r, c, unit, mode, ref, comp, avail_u, avail_l, mv, mv2);

    // read_block_tx_size: skipped blocks use the largest transform.
    if (skip) {
      set_mi_tx(r, c, w4, h4, wl, hl);
    } else if (rect) {
      write_rect_tx(r, c, wl, hl, tx != bl, avail_u, avail_l);
    } else {
      write_var_tx(r, c, bl, 0, tx, bl, avail_u, avail_l);
    }
    const size_t bits3 = ec.bits_used();

    if (skip) {
      reset_block_context(r, c, w4, h4);
    } else {
      // One transform block: its levels are in plane layout in d.coef.
      auto code = [&](int p, int px, int py, int twl, int thl, bool whole, int eob, int type) {
        const int16_t* in = d.coef[p].data() + (size_t)py * d.coef_stride[p] + px;
        const size_t before = ec.bits_used();
        stats.nonzero[p] += write_coeffs_wh(p, px, py, twl, thl, whole, type, DC_PRED, true, in,
                                            d.coef_stride[p], eob);
        stats.bits_plane[p] += ec.bits_used() - before;
      };
      // Transform types: of each luma transform block, and of chroma from the
      // one at the origin of the block (compute_tx_type).
      const bool types = !e.reduced_tx_set();
      for_each_luma_tb(r, c, wl, hl, tx, [&](int tr, int tc, int twl, int thl) {
        const size_t u = (size_t)(tr >> 1) * d.w8 + (tc >> 1);
        code(0, tc * 4, tr * 4, twl, thl, twl == wl && thl == hl, d.eob[0][u], types ? d.txt[u] : DCT_DCT);
      });
      const int uv_type = uv_tx_type(unit, wl, hl);
      code(1, c * 2, r * 2, wl - 1, hl - 1, true, d.eob[1][unit], uv_type);
      code(2, c * 2, r * 2, wl - 1, hl - 1, true, d.eob[2][unit], uv_type);
    }
    if (e.dump_ && !ec.dry()) {
      // Luma squared error of the block's visible samples (needs host_recon).
      uint64_t sse = 0;
      int px = 0;
      const Plane& sy = src.p[0];
      const Plane& ry = e.recon_.p[0];
      for (int y = r * 4; y < av1c_min(r * 4 + (1 << hl), sy.height); y++)
        for (int x = c * 4; x < av1c_min(c * 4 + (1 << wl), sy.width); x++, px++) {
          const int dd = sy.row(y)[x] - ry.row(y)[x];
          sse += (uint64_t)(dd * dd);
        }
      fprintf(e.dump_, "%d %d %d %d %d %d %d %d %zu %zu %zu %d %u %llu %d %d %d %d %d\n",
              (int)e.frame_index_, r, c, bl, skip, mode, mv[0], mv[1], bits1 - bits0 + bits3 - bits2,
              bits2 - bits1, ec.bits_used() - bits3, tx, d.sad[unit], (unsigned long long)sse, px, acq,
              dump_d0, dump_d1, st.num);
    }
    stats.bits_mode += bits1 - bits0 + bits3 - bits2;
    stats.bits_mv += bits2 - bits1;
    stats.bits_coef += ec.bits_used() - bits3;
    stats.tx[av1c_min(tx, bl - (rect ? 1 : 0)) - 3]++;
    stats.blocks[bl - 3]++;
    stats.skips += skip;
    stats.modes[!comp ? mode - NEARESTMV
                      : mode == NEAREST_NEARESTMV ? 0 : mode == NEAR_NEARMV ? 1 : mode == GLOBAL_GLOBALMV ? 2 : 3]++;
    stats.ref2 += ref != LAST_FRAME;
    stats.comp += comp;
    set_inter_mi(r, c, wl, hl, mode, skip, ref, comp ? GOLDEN_FRAME : 0, mv, mv2, 0, filt);
    if (e.cfg_.masked_comp > 0)
      for (int i = 0; i < h4; i++) memset(&mi(e.mi_cgi_, r + i, c), cmask != 0, w4);
  }

  // What an inter block 1 << wl samples wide and 1 << hl high leaves for the blocks after it.
  void set_inter_mi(int r, int c, int wl, int hl, int mode, int skip, int ref, int ref2,
                    const int16_t* mv, const int16_t* mv2, int skip_mode, int filt) {
    const int w4 = 1 << (wl - 2), h4 = 1 << (hl - 2);
    for (int i = 0; i < h4; i++) {
      memset(&mi(e.mi_bl_, r + i, c), wl, w4);
      memset(&mi(e.mi_bh_, r + i, c), hl, w4);
      memset(&mi(e.mi_ymode_, r + i, c), mode, w4);
      memset(&mi(e.mi_skip_, r + i, c), skip, w4);
      memset(&mi(e.mi_ref_, r + i, c), ref, w4);
      memset(&mi(e.mi_ref2_, r + i, c), ref2, w4);
      memset(&mi(e.mi_skip_mode_, r + i, c), skip_mode, w4);
      memset(&mi(e.mi_filt_, r + i, c), filt, w4);
      memset(&mi(e.mi_cgi_, r + i, c), 0, w4);
      for (int j = 0; j < w4; j++) {
        mi_mv(r + i, c + j)[0] = mv[0];
        mi_mv(r + i, c + j)[1] = mv[1];
        mi_mv2(r + i, c + j)[0] = mv2[0];
        mi_mv2(r + i, c + j)[1] = mv2[1];
        e.mi_stamp_[(size_t)(r + i) * e.mi_stride_ + c + j] = e.stamp_;
      }
    }
  }

  // read_skip_mode, in a frame whose blocks have it (every block is 8x8 or larger).
  void write_skip_mode(int r, int c, bool is) {
    int ctx = 0;
    if (is_inside(r - 1, c)) ctx += mi(e.mi_skip_mode_, r - 1, c);
    if (is_inside(r, c - 1)) ctx += mi(e.mi_skip_mode_, r, c - 1);
    ec.symbol(is, cdf.skip_mode[ctx], 2);
  }

  // ---- intra blocks in inter frames ------------------------------------------

  // Writes the mode info and residual of an intra block of an inter frame
  // (intra_block_mode_info). The pixel stages chose its modes and produced
  // its quantized coefficients; it has one luma transform block of its size.
  void encode_intra_in_inter(int r, int c, int bl) {
    const InterData& d = *e.inter_;
    const size_t unit = (size_t)(r >> 1) * d.w8 + (c >> 1);
    const int n4 = 1 << (bl - 2), cn = bl - 1, packed = d.intra[unit];
    const int ymode = ik_intra_ymode(packed), uvmode = ik_intra_uvmode(packed);
    const int eob[3] = {d.eob[0][unit], d.eob[1][unit], d.eob[2][unit]};
    const int skip = !(eob[0] | eob[1] | eob[2]);
    const bool avail_u = is_inside(r - 1, c), avail_l = is_inside(r, c - 1);
    const bool above_intra = avail_u && mi(e.mi_ref_, r - 1, c) <= INTRA_FRAME;
    const bool left_intra = avail_l && mi(e.mi_ref_, r, c - 1) <= INTRA_FRAME;

    const size_t bits0 = ec.bits_used();
    if (e.skip_mode_) {
      write_skip_mode(r, c, false);
      for (int i = 0; i < n4; i++) memset(&mi(e.mi_skip_mode_, r + i, c), 0, n4);
    }
    int skip_ctx = 0;
    if (avail_u) skip_ctx += mi(e.mi_skip_, r - 1, c);
    if (avail_l) skip_ctx += mi(e.mi_skip_, r, c - 1);
    ec.symbol(skip, cdf.skip[skip_ctx], 2);
    write_cdef(r, c, skip);
    write_delta_q(bl, skip);

    int inter_ctx = 0;
    if (avail_u && avail_l) inter_ctx = (left_intra && above_intra) ? 3 : (left_intra || above_intra);
    else if (avail_u || avail_l) inter_ctx = 2 * (avail_u ? above_intra : left_intra);
    ec.symbol(0, cdf.is_inter[inter_ctx], 2);

    const int mi_size = block_size_from_log2(bl);
    ec.symbol(ymode, cdf.y_mode[spec::Size_Group[mi_size]], 13);
    if (is_directional_mode(ymode))
      ec.symbol(MAX_ANGLE_DELTA, cdf.angle_delta[ymode - V_PRED], 7);  // AngleDeltaY = 0
    ec.symbol(uvmode, bl <= 5 ? cdf.uv_mode_cfl_allowed[ymode] : cdf.uv_mode_cfl_not_allowed[ymode],
              bl <= 5 ? 14 : 13);
    if (is_directional_mode(uvmode))
      ec.symbol(MAX_ANGLE_DELTA, cdf.angle_delta[uvmode - V_PRED], 7);
    write_filter_intra(bl, IntraChoice{ymode, 0});

    // read_block_tx_size: an intra block codes tx_depth whether it is skipped
    // or not; 0 is the transform of the size of the block. The context
    // compares that size with the width of what is above and the height of
    // what is to the left: of the block if it is an inter block, else of its
    // transform.
    {
      const int max_depth = spec::Max_Tx_Depth[mi_size];
      int above_w = 0, left_h = 0;
      if (avail_u) above_w = 1 << (above_intra ? mi(e.mi_tx_, r - 1, c) : mi(e.mi_bl_, r - 1, c));
      if (avail_l) left_h = 1 << (left_intra ? mi(e.mi_txh_, r, c - 1) : mi(e.mi_bh_, r, c - 1));
      const int ctx = (above_w >= (1 << bl)) + (left_h >= (1 << bl));
      uint16_t* depth_cdf = max_depth == 4 ? cdf.tx_64x64[ctx]
                            : (max_depth == 3 ? cdf.tx_32x32[ctx]
                               : (max_depth == 2 ? cdf.tx_16x16[ctx] : cdf.tx_8x8[ctx]));
      ec.symbol(0, depth_cdf, max_depth > 1 ? 3 : 2);
    }
    const size_t bits1 = ec.bits_used();

    if (skip) {
      reset_block_context(r, c, n4);
    } else {
      auto code = [&](int p, int n) {
        const int ss = p > 0 ? 1 : 0, px = (c * 4) >> ss, py = (r * 4) >> ss, tw = av1c_min(1 << n, 32);
        const int16_t* in = d.coef[p].data() + (size_t)py * d.coef_stride[p] + px;
        if (eob[p])
          for (int i = 0; i < tw; i++)
            for (int j = 0; j < tw; j++) levels[p][i * tw + j] = in[i * d.coef_stride[p] + j];
        const size_t before = ec.bits_used();
        write_coeffs(p, px, py, n, n, ik_intra_tx_type(p, bl, packed), ymode, false, levels[p], eob[p]);
        stats.bits_plane[p] += ec.bits_used() - before;
        if (eob[p])
          for (int k = 0; k < tw * tw; k++) stats.nonzero[p] += levels[p][k] != 0;
      };
      code(0, bl);
      code(1, cn);
      code(2, cn);
    }
    stats.bits_mode += bits1 - bits0;
    stats.bits_coef += ec.bits_used() - bits1;
    stats.intra_bits += ec.bits_used() - bits0;
    stats.intra_area += (size_t)1 << (2 * bl);
    stats.tx[bl - 3]++;
    stats.blocks[bl - 3]++;
    stats.skips += skip;
    stats.intra++;

    for (int i = 0; i < n4; i++) {
      memset(&mi(e.mi_bl_, r + i, c), bl, n4);
      memset(&mi(e.mi_bh_, r + i, c), bl, n4);
      memset(&mi(e.mi_ymode_, r + i, c), ymode, n4);
      memset(&mi(e.mi_uvmode_, r + i, c), uvmode, n4);
      memset(&mi(e.mi_skip_, r + i, c), skip, n4);
      memset(&mi(e.mi_ref_, r + i, c), INTRA_FRAME, n4);
      memset(&mi(e.mi_ref2_, r + i, c), 0, n4);
      memset(&mi(e.mi_tx_, r + i, c), bl, n4);
      memset(&mi(e.mi_txh_, r + i, c), bl, n4);
      for (int j = 0; j < n4; j++) {
        mi_mv(r + i, c + j)[0] = mi_mv(r + i, c + j)[1] = 0;
        e.mi_stamp_[(size_t)(r + i) * e.mi_stride_ + c + j] = e.stamp_;
      }
    }
  }

  // ---- coefficients --------------------------------------------------------

  // Writes the coeffs() syntax of one transform block. (px, py) is the block
  // position in the plane, n its log2 side, plane_bl the log2 side of the
  // prediction block in this plane. The levels of the block are rows of
  // `stride` values at lv. Returns how many of them are not zero. What it
  // does is in proportion to eob, not to the size of the block.
  void write_coeffs(int plane, int px, int py, int n, int plane_bl, int tx_type, int ymode,
                    bool is_inter, const int32_t* lv, int eob) {
    write_coeffs(plane, px, py, n, plane_bl, tx_type, ymode, is_inter, lv, av1c_min(1 << n, 32), eob);
  }
  template <class Level>
  int write_coeffs(int plane, int px, int py, int n, int plane_bl, int tx_type, int ymode,
                   bool is_inter, const Level* lv, int stride, int eob) {
    return write_coeffs_wh(plane, px, py, n, n, plane_bl == n, tx_type, ymode, is_inter, lv, stride, eob);
  }
  // The same for a transform block 1 << wl samples wide and 1 << hl high
  // (`whole`: it is all of its block in the plane): a square, or the block of
  // an inter block that is twice as long as it is wide.
  template <class Level>
  int write_coeffs_wh(int plane, int px, int py, int wl, int hl, bool whole, int tx_type, int ymode,
                      bool is_inter, const Level* lv, int stride, int eob) {
    const int w4 = (1 << wl) >> 2, h4 = (1 << hl) >> 2;
    const int x4 = px >> 2, y4 = py >> 2;
    const int tx_size = av1c_max(wl, hl) - 2;  // txSzCtx
    const int ptype = plane > 0;
    const int max_x4 = e.mi_cols_ >> ptype, max_y4 = e.mi_rows_ >> ptype;
    uint8_t* al = above_level[plane].data();
    uint8_t* ad = above_dc[plane].data();
    uint8_t* ll = left_level[plane].data();
    uint8_t* ld = left_dc[plane].data();

    int ctx;
    if (plane == 0) {
      int top = 0, left = 0;
      for (int k = 0; k < w4; k++)
        if (x4 + k < max_x4) top = av1c_max(top, al[x4 + k]);
      for (int k = 0; k < h4; k++)
        if (y4 + k < max_y4) left = av1c_max(left, ll[y4 + k]);
      if (whole) ctx = 0;
      else if (top == 0 && left == 0) ctx = 1;
      else if (top == 0 || left == 0) ctx = 2 + (av1c_max(top, left) > 3);
      else if (av1c_max(top, left) <= 3) ctx = 4;
      else if (av1c_min(top, left) <= 3) ctx = 5;
      else ctx = 6;
    } else {
      int above = 0, left = 0;
      for (int i = 0; i < w4; i++)
        if (x4 + i < max_x4) above |= al[x4 + i] | ad[x4 + i];
      for (int i = 0; i < h4; i++)
        if (y4 + i < max_y4) left |= ll[y4 + i] | ld[y4 + i];
      ctx = 7 + (above != 0) + (left != 0);
      if (!whole) ctx += 3;
    }
    ec.symbol(eob == 0, cdf.txb_skip[tx_size][ctx], 2);

    int cul_level = 0, dc_category = 0, nonzero = 0;
    if (eob > 0) {
      if (plane == 0 && is_inter) {
        // The sets of transform types (get_tx_set); with reduced_tx_set
        // TX_SET_INTER_3 = { IDTX, DCT_DCT }; 64x64 is DCT only.
        const int set = av1c_inter_tx_set_wh(wl, hl, e.reduced_tx_set()), sqr = av1c_min(wl, hl) - 2;
        const int sym = tx_type_tables().inter_symbol[set][tx_type];
        if (set == TX_SET_INTER_1) ec.symbol(sym, cdf.inter_tx_type_set1[sqr], 16);
        else if (set == TX_SET_INTER_2) ec.symbol(sym, cdf.inter_tx_type_set2, 12);
        else if (set == TX_SET_INTER_3) ec.symbol(sym, cdf.inter_tx_type_set3[sqr], 2);
      } else if (plane == 0) {
        const int set = intra_tx_set(tx_size, e.reduced_tx_set());
        if (set == 1) ec.symbol(intra_tx_type_symbol(1, tx_type), cdf.intra_tx_type_set1[tx_size][ymode], 7);
        else if (set == 2) ec.symbol(intra_tx_type_symbol(2, tx_type), cdf.intra_tx_type_set2[tx_size][ymode], 5);
      }
      // The one-dimensional transform classes have scans and contexts of their own.
      const int cls = av1c_tx_class(tx_type), ectx1 = cls != TX_CLASS_2D;

      const int eob_pt = eob <= 2 ? eob : msb((unsigned)(eob - 1)) + 2;
      switch (av1c_min(wl, 5) + av1c_min(hl, 5) - 4) {
        case 0: ec.symbol(eob_pt - 1, cdf.eob_pt_16[ptype][ectx1], 5); break;
        case 1: ec.symbol(eob_pt - 1, cdf.eob_pt_32[ptype][ectx1], 6); break;
        case 2: ec.symbol(eob_pt - 1, cdf.eob_pt_64[ptype][ectx1], 7); break;
        case 3: ec.symbol(eob_pt - 1, cdf.eob_pt_128[ptype][ectx1], 8); break;
        case 4: ec.symbol(eob_pt - 1, cdf.eob_pt_256[ptype][ectx1], 9); break;
        case 5: ec.symbol(eob_pt - 1, cdf.eob_pt_512[ptype], 10); break;
        default: ec.symbol(eob_pt - 1, cdf.eob_pt_1024[ptype], 11); break;
      }
      if (eob_pt >= 3) {
        const int extra = eob - ((1 << (eob_pt - 2)) + 1);
        ec.symbol((extra >> (eob_pt - 3)) & 1, cdf.eob_extra[tx_size][ptype][eob_pt - 3], 2);
        for (int i = 1; i < eob_pt - 2; i++) ec.bit((extra >> (eob_pt - 3 - i)) & 1);
      }

      const int bwl = av1c_min(wl, 5);
      const int tw = 1 << bwl, th = 1 << av1c_min(hl, 5);
      const uint16_t* scan = scan_tables().get(wl, hl, tx_type);
      auto m3 = [&](int rr, int cc) { return av1c_min((int)mag[(rr << 6) + cc], 3); };
      auto m15 = [&](int rr, int cc) { return (int)mag[(rr << 6) + cc]; };
      // The coder's state as a local for the symbols of the block (see
      // SymbolEncoder::State); nothing else may use ec until it is handed back.
      SymbolEncoder::State st = ec.state();
      auto& base_cdf = cdf.coeff_base[tx_size][ptype];
      auto& br_cdf = cdf.coeff_br[av1c_min(tx_size, 3)][ptype];
      const auto& ctx_offset = spec::Coeff_Base_Ctx_Offset[av1c_tx_index(wl, hl)];
      uint16_t nz[32 * 32];  // scan indices of the non-zero levels, last first
      // The symbols of a level above NUM_BASE_LEVELS.
      auto range = [&](int level, int pos, int row, int col) {
        int m = m15(row, col + 1) + m15(row + 1, col);
        if (cls == TX_CLASS_2D) m += m15(row + 1, col + 1);
        else m += cls == TX_CLASS_HORIZ ? m15(row, col + 2) : m15(row + 2, col);  // Mag_Ref_Offset_With_Tx_Class
        m = av1c_min((m + 1) >> 1, 6);
        int rctx = pos == 0 ? m : ((row < 2 && col < 2) ? m + 7 : m + 14);
        if (cls != TX_CLASS_2D && pos) rctx = (cls == TX_CLASS_HORIZ ? col : row) == 0 ? m + 7 : m + 14;
        uint16_t* bc = br_cdf[rctx];
        int rem = level - 1 - NUM_BASE_LEVELS;
        for (int idx = 0; idx < COEFF_BASE_RANGE / (BR_CDF_SIZE - 1); idx++) {
          const int k = av1c_min(rem, BR_CDF_SIZE - 1);
          ec.symbol(st, k, bc, BR_CDF_SIZE);
          rem -= k;
          if (k < BR_CDF_SIZE - 1) break;
        }
      };
      // Base levels from the last position to the first. The last one is not
      // zero and has contexts of its own; the first has none.
      for (int ci = eob - 1; ci >= 0; ci--) {
        const int pos = scan[ci];
        const int row = pos >> bwl, col = pos & (tw - 1);
        const int level = av1c_abs((int)lv[(size_t)row * stride + col]);
        if (ci == eob - 1) {
          const int ectx = ci == 0 ? 0 : (ci <= (th << bwl) / 8 ? 1 : (ci <= (th << bwl) / 4 ? 2 : 3));
          ec.symbol(st, av1c_min(level, 3) - 1, cdf.coeff_base_eob[tx_size][ptype][ectx], 3);
        } else if (cls != TX_CLASS_2D) {
          // get_coeff_base_ctx of the one-dimensional classes.
          int m = 0;
          for (int k = 0; k < 5; k++)
            m += m3(row + spec::Sig_Ref_Diff_Offset[cls][k][0], col + spec::Sig_Ref_Diff_Offset[cls][k][1]);
          const int bctx = av1c_min((m + 1) >> 1, 4) +
                           spec::Coeff_Base_Pos_Ctx_Offset[av1c_min(cls == TX_CLASS_VERT ? row : col, 2)];
          ec.symbol(st, av1c_min(level, 3), base_cdf[bctx], 4);
        } else if (ci == 0) {
          ec.symbol(st, av1c_min(level, 3), base_cdf[0], 4);
        } else {
          const int m = m3(row, col + 1) + m3(row + 1, col) + m3(row + 1, col + 1) +
                        m3(row, col + 2) + m3(row + 2, col);
          const int bctx = av1c_min((m + 1) >> 1, 4) + ctx_offset[av1c_min(row, 4)][av1c_min(col, 4)];
          ec.symbol(st, av1c_min(level, 3), base_cdf[bctx], 4);
        }
        if (level > NUM_BASE_LEVELS) range(level, pos, row, col);
        mag[(row << 6) + col] = (uint8_t)av1c_min(level, 15);
        nz[nonzero] = (uint16_t)ci;
        nonzero += level != 0;
      }

      // Signs and what is left of large levels, from the first position on.
      for (int k = nonzero - 1; k >= 0; k--) {
        const int ci = nz[k];
        const int pos = scan[ci];
        const int row = pos >> bwl, col = pos & (tw - 1);
        const int v = lv[(size_t)row * stride + col];
        const int level = av1c_abs(v);
        mag[(row << 6) + col] = 0;
        if (ci == 0) {
          int dc_sign = 0;
          for (int i = 0; i < w4; i++)
            if (x4 + i < max_x4) dc_sign += ad[x4 + i] == 1 ? -1 : (ad[x4 + i] == 2 ? 1 : 0);
          for (int i = 0; i < h4; i++)
            if (y4 + i < max_y4) dc_sign += ld[y4 + i] == 1 ? -1 : (ld[y4 + i] == 2 ? 1 : 0);
          const int sctx = dc_sign < 0 ? 1 : (dc_sign > 0 ? 2 : 0);
          ec.symbol(st, v < 0, cdf.dc_sign[ptype][sctx], 2);
        } else {
          ec.bit(st, v < 0);
        }
        if (level > NUM_BASE_LEVELS + COEFF_BASE_RANGE) {
          const unsigned g = (unsigned)(level - NUM_BASE_LEVELS - COEFF_BASE_RANGE);
          const int len = msb(g) + 1;
          for (int i = 0; i < len - 1; i++) ec.bit(st, 0);
          for (int i = len - 1; i >= 0; i--) ec.bit(st, (g >> i) & 1);
        }
        cul_level += level;
      }
      ec.set_state(st);
      cul_level = av1c_min(63, cul_level);
      dc_category = lv[0] > 0 ? 2 : (lv[0] < 0 ? 1 : 0);
    }
    for (int i = 0; i < w4; i++) {
      al[x4 + i] = (uint8_t)cul_level;
      ad[x4 + i] = (uint8_t)dc_category;
    }
    for (int i = 0; i < h4; i++) {
      ll[y4 + i] = (uint8_t)cul_level;
      ld[y4 + i] = (uint8_t)dc_category;
    }
    return nonzero;
  }
};

// ---- frame -------------------------------------------------------------------

// Rate model: see the rate control below.
static const double kRateExp = 1.2;
static double q_step(int q) { return ac_q(q) / 8.0; }
static int q_for_step(double step) {
  int q = 1;
  while (q < 255 && q_step(q + 1) <= step) q++;
  return q;
}

Encoder::Encoder(const EncoderConfig& cfg) : cfg_(cfg), pool_(new ThreadPool) {
  cfg_.base_q_idx = av1c_clamp(cfg_.base_q_idx, 1, 255);
#ifdef AV1C_AVX2
  avx2_ = cfg_.simd && av1c_has_avx2();
#endif
  cfg_.sb_q_res_log2 = av1c_clamp(cfg_.sb_q_res_log2, 0, 3);
  cfg_.min_block_log2 = av1c_clamp(cfg_.min_block_log2, 3, 6);
  cfg_.max_block_log2 = av1c_clamp(cfg_.max_block_log2, cfg_.min_block_log2, 6);
  mi_cols_ = 2 * ((cfg_.width + 7) >> 3);
  mi_rows_ = 2 * ((cfg_.height + 7) >> 3);
  mi_stride_ = mi_cols_ + 16;
  tiles_ = make_tile_layout(mi_cols_, mi_rows_, cfg_.tile_cols_log2, cfg_.tile_rows_log2);
  // Key frames: as the other frames, or (-2) a tile for about every 480
  // columns and 540 rows of a large picture, 4 x 2 at most.
  auto few = [](int samples, int unit, int most) {
    int k = 0;
    while (k < most && (2 * unit << k) <= samples) k++;
    return k;
  };
  const int kc = cfg_.key_tile_cols_log2 == -2 ? few(cfg_.width, 480, 2) : cfg_.key_tile_cols_log2;
  const int kr = cfg_.key_tile_rows_log2 == -2 ? few(cfg_.height, 540, 1) : cfg_.key_tile_rows_log2;
  key_tiles_ = kc < 0 || kr < 0 ? tiles_ : make_tile_layout(mi_cols_, mi_rows_, kc, kr);
  saved_cdfs_.reset(new TileCdfs);
  if (cfg_.bitrate_kbps > 0) {
    // Until a frame has been measured: the quantizer for content in the
    // middle of the range.
    rate_.target = cfg_.bitrate_kbps * 1000.0 * cfg_.fps_den / cfg_.fps_num;
    const double per_sample = rate_.target / ((double)cfg_.width * cfg_.height);
    rate_.q = av1c_clamp(q_for_step(std::pow(6.5 / per_sample, 1 / kRateExp)), 8, 255);
  }
  recon_.alloc(cfg_.width, cfg_.height);
  for (Frame& f : hpic_) f.alloc(cfg_.width, cfg_.height);
  if (cfg_.cdef) cdef_in_.alloc(cfg_.width, cfg_.height);
  cfg_.refs = av1c_clamp(cfg_.refs, 1, 2);
  cfg_.bframes = av1c_clamp(cfg_.bframes, 0, 15);
  const size_t mi_size = (size_t)mi_stride_ * (mi_rows_ + 16);
  mi_bl_.assign(mi_size, 0);
  mi_bh_.assign(mi_size, 0);
  mi_txh_.assign(mi_size, 0);
  mi_ymode_.assign(mi_size, 0);
  mi_uvmode_.assign(mi_size, 0);
  mi_skip_.assign(mi_size, 0);
  mi_ref_.assign(mi_size, 0);
  mi_tx_.assign(mi_size, 0);
  mi_mv_.assign(mi_size * 2, 0);
  mi_ref2_.assign(mi_size, 0);
  mi_skip_mode_.assign(mi_size, 0);
  mi_mv2_.assign(mi_size * 2, 0);
  cfg_.order_hint |= cfg_.skip_mode || cfg_.ref_mvs;
  mi_filt_.assign(mi_size, 0);
  mi_cgi_.assign(mi_size, 0);
  mi_stamp_.assign(mi_size, 0);
  const int stride[3] = {recon_.p[0].stride, recon_.p[1].stride, recon_.p[2].stride};
  const int rows[3] = {recon_.p[0].rows, recon_.p[1].rows, recon_.p[2].rows};
  for (auto& d : data_) {
    d.reset(new InterData);
    d->alloc(mi_cols_, mi_rows_, stride, rows);
  }
  inter_ = data_[0].get();
  if ((cfg_.sb_q && cfg_.sb_q_analysis > 0) || cfg_.tf > 0)
    la_.reset(new Lookahead(cfg_.width, cfg_.height, mi_cols_, mi_rows_, pool_.get(), cfg_.threads));
  if (const char* path = getenv("AV1C_DUMP")) dump_ = fopen(path, "w");  // per-block statistics
  if (cfg_.gpu_check) cfg_.gpu = cfg_.host_recon = true;
  if (cfg_.gpu) {
    stage_ = make_inter_gpu(cfg_.width, cfg_.height, &error_);
    if (!stage_) return;
  } else {
    stage_ = make_inter_cpu(cfg_.width, cfg_.height);
  }
  if (stage_->needs_recon()) cfg_.host_recon = true;
  pipelined_ = cfg_.gpu && !cfg_.host_recon && !cfg_.fuzz_seed && !cfg_.trace;
  if (cfg_.gpu_check) {
    check_stage_ = make_inter_cpu(cfg_.width, cfg_.height);
    check_data_.reset(new InterData);
    check_data_->alloc(mi_cols_, mi_rows_, stride, rows);
    check_recon_.alloc(cfg_.width, cfg_.height);
  }
}
// Compares the visible samples of two frames.
static bool same_picture(const Frame& a, const Frame& b) {
  for (int pl = 0; pl < 3; pl++)
    for (int y = 0; y < a.p[pl].height; y++)
      if (memcmp(a.p[pl].row(y), b.p[pl].row(y), (size_t)a.p[pl].width)) return false;
  return true;
}

// Compares what the entropy coder reads of the residual of two frames that
// have the same block and transform sizes: the end of block position and the
// levels of every transform block. What else the buffers hold is left over
// from earlier frames.
static bool same_residual(const InterData& a, const InterData& b) {
  for (int uy = 0; uy < a.h8; uy++)
    for (int ux = 0; ux < a.w8; ux++) {
      const size_t u = (size_t)uy * a.w8 + ux;
      for (int pl = 0; pl < 3; pl++) {
        const int n = pl ? a.blk[u] - 1 : a.tx[u];  // log2 of the transform side
        const int unit = pl ? 4 : 8;                // samples of a unit in the plane
        if ((ux | uy) & ((((1 << n) / unit)) - 1)) continue;
        if (a.eob[pl][u] != b.eob[pl][u]) return false;
        const int tw = av1c_min(1 << n, 32);
        for (int i = 0; i < tw; i++) {
          const size_t at = (size_t)(uy * unit + i) * a.coef_stride[pl] + ux * unit;
          if (memcmp(&a.coef[pl][at], &b.coef[pl][at], tw * sizeof(int16_t))) return false;
        }
      }
    }
  return true;
}

// Compares the loop restoration of two frames: the types of the planes and
// the parameters of every unit.
static bool same_lr(const LrFrame& a, const LrFrame& b) {
  for (int pl = 0; pl < 3; pl++)
    if (a.p.type[pl] != b.p.type[pl] || a.unit[pl].size() != b.unit[pl].size() ||
        memcmp(a.unit[pl].data(), b.unit[pl].data(), a.unit[pl].size() * sizeof(LrUnit)))
      return false;
  return true;
}

// Compares the transform types of the luma transform blocks of two frames
// that have the same block and transform sizes.
static bool same_tx_types(const InterData& a, const InterData& b) {
  for (int uy = 0; uy < a.h8; uy++)
    for (int ux = 0; ux < a.w8; ux++) {
      const size_t u = (size_t)uy * a.w8 + ux;
      if (!((ux | uy) & ((1 << (a.tx[u] - 3)) - 1)) && a.txt[u] != b.txt[u]) return false;
    }
  return true;
}

static double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

Encoder::~Encoder() {}

void Encoder::restart() {
  next_index_ = 0;
  since_key_ = 0;
  have_thumb_ = false;
  have_last_src_ = false;
  have_saved_cdfs_ = false;
  pending_.valid = false;
  look_.clear();
  jobs_.clear();
  ready_.clear();
  held_.clear();
  last_copy_.reset();
  last_is_key_ = false;
  anchor_index_ = 0;
  rate_.predicted.clear();
  rate_.sum = 0;
  rate_.count = 0;
  rate_.fresh = true;
  if (la_) la_->clear();
  la_prev_.reset();
  tf_past_.clear();
}

static double plane_psnr(const Plane& a, const Plane& b) {
  uint64_t sse = 0;
  for (int y = 0; y < a.height; y++) {
    const uint8_t* pa = a.row(y);
    const uint8_t* pb = b.row(y);
    for (int x = 0; x < a.width; x++) {
      const int d = pa[x] - pb[x];
      sse += (uint64_t)(d * d);
    }
  }
  if (sse == 0) return 99.0;
  return 10.0 * std::log10(255.0 * 255.0 * a.width * a.height / (double)sse);
}

static InterParams inter_params(const EncoderConfig& cfg, ThreadPool* pool, int mi_cols, int mi_rows,
                                uint64_t index, int q) {
  InterParams ip;
  ip.width = cfg.width;
  ip.height = cfg.height;
  ip.mi_cols = mi_cols;
  ip.mi_rows = mi_rows;
  ip.dc_q = dc_q(q);
  ip.ac_q = ac_q(q);
  ip.min_block_log2 = cfg.min_block_log2;
  ip.max_block_log2 = cfg.max_block_log2;
  ip.lambda = ac_q(q) / 8.0f * cfg.me_lambda;
  ip.round_q8 = cfg.inter_round;
  ip.round_hi_q8 = cfg.inter_round_high;
  ip.rd_zero = cfg.rd_zero;

  ip.spread_passes = cfg.spread_passes;
  ip.wide_range = cfg.wide_range;
  ip.top_range = cfg.top_range;
  ip.share_passes = cfg.share_passes;
  ip.tx_select = cfg.tx_select;
  ip.tx_lambda = cfg.tx_lambda;
  ip.rd_decide = cfg.rd_decide;
  ip.mode_lambda = cfg.mode_lambda;
  ip.mode_block_bits = cfg.mode_block_bits;
  ip.threads = av1c_max(cfg.threads, 1);
  ip.pool = pool;
  ip.fuzz_seed = cfg.fuzz_seed;
  ip.frame_index = index;
  // Intra blocks in inter frames.
  ip.intra = cfg.intra_in_inter;
  ip.intra_force = cfg.intra_force;
  ip.intra_rounds = cfg.intra_rounds;
  ip.intra_waves = cfg.intra_waves;
  ip.intra_max_bl = cfg.intra_max_block >= 64 ? 6 : cfg.intra_max_block >= 32 ? 5 : cfg.intra_max_block >= 16 ? 4 : 3;
  ip.intra_bias = cfg.intra_bias;
  ip.intra_lambda = cfg.intra_lambda;
  ip.intra_gate = cfg.intra_gate;
  ip.intra_min = cfg.intra_min;
  ip.tx_types = cfg.tx_types;  // transform types
  ip.tx_type_fuzz = cfg.tx_type_fuzz;
  ip.interp = cfg.interp;
  ip.interp_fuzz = cfg.interp_fuzz;
  ip.interp_search = cfg.interp_search;
  ip.interp_bias = cfg.interp_bias;
  ip.hp_bias = cfg.hp_bias;
  return ip;
}

// Quantizer of a frame when inter frames use `base`.
int Encoder::frame_q(bool key, int base) const {
  if (!key) return base;
  return av1c_clamp(base + av1c_max(cfg_.key_q_offset, -(base / 3)), 1, 255);
}

// ---- rate control -----------------------------------------------------------------

// The bits of an inter frame fall with the quantizer step as step^-1.2, with
// a factor that depends on the content (measured over the clips of
// tests/bdsuite.py: 3 to 15 bits per sample). The controller keeps that
// factor from the frames it has coded and picks the step that gives the
// bits it wants to spend: the target, less a share of what was overspent so
// far. Key frames follow the inter frames at their usual distance, and B
// frames the anchor they are coded after.
int Encoder::pick_q(bool key, int frames) {
  if (cfg_.bitrate_kbps <= 0) return frame_q(key, cfg_.base_q_idx);
  Rate& r = rate_;
  if (key) return frame_q(true, r.q);
  double ahead = 0;
  for (double p : r.predicted) ahead += p - r.target;
  // What was overspent is paid back over about two seconds.
  const double window = 2.0 * cfg_.fps_num / cfg_.fps_den;
  const double budget =
      std::min(std::max(r.target - (r.debt + ahead) / window, 0.25 * r.target), 4.0 * r.target);
  int q = r.q;
  if (r.cplx > 0) {
    const int lim = r.jump ? 64 : 8;
    q = av1c_clamp(q_for_step(std::pow(r.cplx / budget, 1 / kRateExp)), r.q - lim, r.q + lim);
  }
  r.jump = false;
  r.q = q = av1c_clamp(q, 8, 255);
  for (int i = 0; i < frames; i++)
    r.predicted.push_back(r.cplx > 0 ? r.cplx / std::pow(q_step(q), kRateExp) : r.target);
  return q;
}

// A frame is written. `frames` of pick_q are a group, an anchor and the B
// frames coded after it, which are measured together: q is the quantizer the
// rate control gave the group, and `last` says that this is its last frame.
void Encoder::rate_update(bool key, int q, size_t bytes, bool last) {
  if (cfg_.bitrate_kbps <= 0) return;
  Rate& r = rate_;
  const double bits = bytes * 8.0;
  r.debt += bits - r.target;
  if (key) {
    r.fresh = true;  // what follows may be another scene
    return;
  }
  if (!r.predicted.empty()) r.predicted.pop_front();
  r.sum += bits * std::pow(q_step(q), kRateExp);
  r.count++;
  if (!last) return;
  const double c = r.sum / r.count;
  r.sum = 0;
  r.count = 0;
  r.jump = r.fresh || r.cplx <= 0;
  r.cplx = r.jump ? c : 0.5 * r.cplx + 0.5 * c;
  r.fresh = false;
}

// ---- scene change detection --------------------------------------------------------

// Compares the frame with the one before at 1/8 size, in 8x8 blocks: the
// SAD of the best match within 3 samples against the SAD around the mean of
// the block. Returns the ratio of the sums; it is well below 1 inside a
// scene and above it where the picture is new. thumb is the frame at 1/8
// size when the caller has it (DeviceFrame), else it is made from src.
// With cost, that gets what sb_costs finds.
double Encoder::scene_change(const Frame* src, const uint8_t* thumb, SbCost* cost) {
  const int tw = cfg_.width / 8, th = cfg_.height / 8, bw = tw / 8, bh = th / 8;
  if (bw < 2 || bh < 2) return 0;
  std::vector<uint8_t>& cur = thumb_[thumb_fill_];
  const std::vector<uint8_t>& prev = thumb_[thumb_fill_ ^ 1];
  thumb_fill_ ^= 1;
  cur.resize((size_t)tw * th);
  if (thumb) {
    memcpy(cur.data(), thumb, cur.size());
  } else {
    const Plane& luma = src->p[0];
    parallel_for(pool_.get(), th, cfg_.threads, [&](int y) {
      for (int x = 0; x < tw; x++) {
        int s = 0;
        for (int i = 0; i < 8; i++) {
          const uint8_t* p = luma.row(y * 8 + i) + x * 8;
          for (int j = 0; j < 8; j++) s += p[j];
        }
        cur[(size_t)y * tw + x] = (uint8_t)((s + 32) >> 6);
      }
    });
  }
  if (cost) sb_costs(cur.data(), have_thumb_ ? prev.data() : nullptr, *cost);
  if (!have_thumb_) {
    have_thumb_ = true;
    return 0;
  }
  std::vector<uint32_t> inter(bh), intra(bh);
  parallel_for(pool_.get(), bh, cfg_.threads, [&](int by) {
    uint32_t sum_inter = 0, sum_intra = 0;
    for (int bx = 0; bx < bw; bx++) {
      const uint8_t* c0 = cur.data() + (size_t)by * 8 * tw + bx * 8;
      int mean = 0;
      for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++) mean += c0[(size_t)i * tw + j];
      mean = (mean + 32) >> 6;
      uint32_t flat = 0;
      for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++) flat += (uint32_t)av1c_abs(c0[(size_t)i * tw + j] - mean);
      uint32_t best = 0xFFFFFFFFu;
      for (int dy = -3; dy <= 3; dy++)
        for (int dx = -3; dx <= 3; dx++) {
          uint32_t s = 0;
          for (int i = 0; i < 8 && s < best; i++) {
            const uint8_t* pr = prev.data() + (size_t)av1c_clamp(by * 8 + i + dy, 0, th - 1) * tw;
            for (int j = 0; j < 8; j++)
              s += (uint32_t)av1c_abs(c0[(size_t)i * tw + j] - pr[av1c_clamp(bx * 8 + j + dx, 0, tw - 1)]);
          }
          if (s < best) best = s;
        }
      sum_inter += best;
      sum_intra += flat;
    }
    inter[by] = sum_inter;
    intra[by] = sum_intra;
  });
  uint64_t a = 0, b = 0;
  for (int i = 0; i < bh; i++) {
    a += inter[i];
    b += intra[i];
  }
  return (double)a / (double)(b + (uint64_t)bw * bh * 64);
}

// What a frame at 1/8 size costs by itself and predicted from the frame
// before it (prev; null: there is none), for the blocks of kCostBlock
// samples that its superblocks are made of. Superblocks the 1/8 picture does
// not cover whole repeat its edge.
void Encoder::sb_costs(const uint8_t* cur, const uint8_t* prev, SbCost& cost) {
  const int tw = cfg_.width / 8, th = cfg_.height / 8, n = kCostBlock;
  const int gw = ((mi_cols_ + 15) >> 4) * (8 / n), gh = ((mi_rows_ + 15) >> 4) * (8 / n);
  cost.intra.assign((size_t)gw * gh, 0);
  cost.inter.assign((size_t)gw * gh, 0);
  cost.mv.assign((size_t)gw * gh * 2, 0);
  parallel_for(pool_.get(), gh, cfg_.threads, [&](int by) {
    for (int bx = 0; bx < gw; bx++) {
      uint8_t c0[64];
      int mean = 0;
      for (int i = 0; i < n; i++) {
        const uint8_t* row = cur + (size_t)av1c_min(by * n + i, th - 1) * tw;
        for (int j = 0; j < n; j++) mean += c0[i * n + j] = row[av1c_min(bx * n + j, tw - 1)];
      }
      mean = (mean + n * n / 2) / (n * n);
      uint32_t flat = 0;
      for (int i = 0; i < n * n; i++) flat += (uint32_t)av1c_abs(c0[i] - mean);
      uint32_t best = prev ? 0xFFFFFFFFu : flat;
      int bdx = 0, bdy = 0;
      for (int k = 0; k < 49 && prev; k++) {
        // The same place first: it wins a tie.
        const int v = k == 0 ? 24 : (k <= 24 ? k - 1 : k), dy = v / 7 - 3, dx = v % 7 - 3;
        uint32_t s = 0;
        for (int i = 0; i < n && s < best; i++) {
          const uint8_t* pr = prev + (size_t)av1c_clamp(by * n + i + dy, 0, th - 1) * tw;
          for (int j = 0; j < n; j++)
            s += (uint32_t)av1c_abs(c0[i * n + j] - pr[av1c_clamp(bx * n + j + dx, 0, tw - 1)]);
        }
        if (s < best) {
          best = s;
          bdx = dx;
          bdy = dy;
        }
      }
      const size_t b = (size_t)by * gw + bx;
      cost.intra[b] = (uint16_t)flat;
      cost.inter[b] = (uint16_t)best;
      cost.mv[b * 2] = (int8_t)bdx;
      cost.mv[b * 2 + 1] = (int8_t)bdy;
    }
  });
}

// True when src is, sample for sample, the frame of the call before; keeps
// src for the next call.
bool Encoder::same_as_last(const Frame& src) {
  bool same = have_last_src_;
  for (int pl = 0; pl < 3 && same; pl++)
    for (int y = 0; y < src.p[pl].height && same; y++)
      same = memcmp(src.p[pl].row(y), last_src_.p[pl].row(y), (size_t)src.p[pl].width) == 0;
  if (same) return true;
  if (last_src_.p[0].data.empty()) last_src_.alloc(cfg_.width, cfg_.height);
  parallel_for(pool_.get(), (src.p[0].height + 63) / 64, cfg_.threads, [&](int i) {
    for (int pl = 0; pl < 3; pl++) {
      const int rows = pl ? 32 : 64;
      for (int y = i * rows; y < av1c_min((i + 1) * rows, src.p[pl].height); y++)
        memcpy(last_src_.p[pl].row(y), src.p[pl].row(y), (size_t)src.p[pl].width);
    }
  });
  have_last_src_ = true;
  return false;
}

// The level of the deblocking filter follows the quantizer step; the lines
// were fitted to the rate at equal PSNR over the clips of tests/bdsuite.py.
void Encoder::filter_levels(int q, bool key, int level[4]) const {
  const double step = ac_q(q) / 8.0;
  const double guess = key ? step * 1.5 - 4 : step * 0.72 + 10;
  const int lvl = cfg_.deblock > 0 ? av1c_clamp((int)(guess * cfg_.deblock + 0.5), 0, 63) : 0;
  for (int i = 0; i < 4; i++) level[i] = lvl;
}

// The levels that leave the least squared error against the source, of a few
// around those given: recon_ is the frame before the filter, tx and ctx its
// transform blocks (LoopFilter). Luma gets one level for both directions.
void Encoder::search_filter_levels(const Frame& src, const uint8_t* tx, const uint8_t* ctx, int level[4]) {
  static const float kTry[] = {0, 0.3f, 0.45f, 0.6f, 0.75f, 0.9f, 1.0f, 1.15f, 1.35f};
  enum { TRIES = sizeof(kTry) / sizeof(kTry[0]) };
  if (!level[0]) return;
  if (lf_try_.p[0].data.empty()) lf_try_.alloc(cfg_.width, cfg_.height);
  const int guess[3] = {level[0], level[2], level[3]}, chunks = (cfg_.height + 63) / 64;
  std::vector<uint64_t> part((size_t)chunks * 3);
  uint64_t err[TRIES][3];
  int lv[TRIES][3];
  for (int t = 0; t < TRIES; t++) {
    for (int pl = 0; pl < 3; pl++) lv[t][pl] = av1c_clamp((int)(guess[pl] * kTry[t] + 0.5f), 0, 63);
    if (t && lv[t][0] == lv[t - 1][0] && lv[t][1] == lv[t - 1][1] && lv[t][2] == lv[t - 1][2]) {
      for (int pl = 0; pl < 3; pl++) err[t][pl] = err[t - 1][pl];
      continue;
    }
    const Frame* got = &recon_;
    if (lv[t][0] | lv[t][1] | lv[t][2]) {
      LoopFilter f;
      for (int pl = 0; pl < 3; pl++) {
        f.plane[pl] = lf_try_.p[pl].data.data();
        f.stride[pl] = lf_try_.p[pl].stride;
      }
      f.lim[0] = f.lim[1] = lf_limits(lv[t][0]);
      f.lim[2] = lf_limits(lv[t][1]);
      f.lim[3] = lf_limits(lv[t][2]);
      f.width = cfg_.width;
      f.height = cfg_.height;
      f.w8 = mi_cols_ >> 1;
      f.h8 = mi_rows_ >> 1;
      f.tx = tx;
      f.ctx = ctx;
      parallel_for(pool_.get(), chunks, cfg_.threads, [&](int i) {
        for (int pl = 0; pl < 3; pl++) {
          const Plane& a = recon_.p[pl];
          const int y0 = i * (pl ? 32 : 64), y1 = av1c_min(y0 + (pl ? 32 : 64), a.height);
          if (y0 < y1) memcpy(lf_try_.p[pl].row(y0), a.row(y0), (size_t)(y1 - y0) * a.stride);
        }
      });
      for (int pass = 0; pass < 2; pass++)
        parallel_for(pool_.get(), f.h8, cfg_.threads, [&](int uy) {
          for (int ux = 0; ux < f.w8; ux++) lf_unit(f, pass, ux, uy);
        });
      got = &lf_try_;
    }
    parallel_for(pool_.get(), chunks, cfg_.threads, [&](int i) {
      for (int pl = 0; pl < 3; pl++) {
        const Plane& a = got->p[pl];
        const Plane& s = src.p[pl];
        uint64_t sum = 0;
        for (int y = i * (pl ? 32 : 64); y < av1c_min((i + 1) * (pl ? 32 : 64), a.height); y++) {
          const uint8_t* pa = a.row(y);
          const uint8_t* ps = s.row(y);
          uint32_t line = 0;
          for (int x = 0; x < a.width; x++) {
            const int d = pa[x] - ps[x];
            line += (uint32_t)(d * d);
          }
          sum += line;
        }
        part[(size_t)i * 3 + pl] = sum;
      }
    });
    for (int pl = 0; pl < 3; pl++) {
      err[t][pl] = 0;
      for (int i = 0; i < chunks; i++) err[t][pl] += part[(size_t)i * 3 + pl];
    }
  }
  int pick[3] = {0, 0, 0};
  for (int pl = 0; pl < 3; pl++)
    for (int t = 1; t < TRIES; t++)
      if (err[t][pl] < err[pick[pl]][pl]) pick[pl] = t;
  // Chroma is filtered only in a frame whose luma is: the lowest level for
  // luma then, where that is worth it.
  if (!lv[pick[0]][0] && (lv[pick[1]][1] | lv[pick[2]][2])) {
    int low = 1;
    while (low < TRIES - 1 && !lv[low][0]) low++;
    if (lv[low][0] && err[low][0] + err[pick[1]][1] + err[pick[2]][2] < err[0][0] + err[0][1] + err[0][2]) pick[0] = low;
    else pick[1] = pick[2] = 0;
  }
  level[0] = level[1] = lv[pick[0]][0];
  level[2] = lv[pick[1]][1];
  level[3] = lv[pick[2]][2];
}

// A key frame is all intra blocks with one luma transform each.
void Encoder::deblock_key_frame(const Frame& src) {
  int* level = lf_level_;
  if (!level[0]) return;
  LoopFilter f;
  f.width = cfg_.width;
  f.height = cfg_.height;
  f.w8 = mi_cols_ >> 1;
  f.h8 = mi_rows_ >> 1;
  std::vector<uint8_t> tx((size_t)f.w8 * f.h8), ctx(tx.size());
  for (int uy = 0; uy < f.h8; uy++)
    for (int ux = 0; ux < f.w8; ux++) {
      const int bl = mi_bl_[(size_t)(uy * 2) * mi_stride_ + ux * 2], cl = av1c_min(bl - 1, 5);
      tx[(size_t)uy * f.w8 + ux] = lf_sizes(bl, bl);
      ctx[(size_t)uy * f.w8 + ux] = lf_sizes(cl, cl);
    }
  f.tx = tx.data();
  f.ctx = ctx.data();
  if (cfg_.lf_search) search_filter_levels(src, f.tx, f.ctx, level);
  if (!level[0]) return;
  for (int pl = 0; pl < 3; pl++) {
    f.plane[pl] = recon_.p[pl].data.data();
    f.stride[pl] = recon_.p[pl].stride;
    f.lim[pl] = lf_limits(level[pl]);
  }
  f.lim[3] = lf_limits(level[3]);
  for (int pass = 0; pass < 2; pass++)
    parallel_for(pool_.get(), f.h8, cfg_.threads, [&](int uy) {
      for (int ux = 0; ux < f.w8; ux++) lf_unit(f, pass, ux, uy);
    });
}

// ---- CDEF ------------------------------------------------------------------------

// The parameters of the filter for a frame. The strengths follow the
// quantizer step; the factors were fitted to the rate at equal PSNR over the
// clips of tests/bdsuite.py. Key frames have one strength set. Inter frames
// have several, of which every superblock takes the one that leaves the
// smallest error: the second one does not filter, the others are the first
// one with a weaker or stronger luma filter.
CdefParams Encoder::cdef_params(int q, bool key) const {
  CdefParams p;
  if (!cfg_.cdef) return p;
  p.enable = 1;
  p.damping = cfg_.cdef_damping ? av1c_clamp(cfg_.cdef_damping, 3, 6) : 3 + (q >> 6);
  if (!key) p.bits = av1c_clamp(cfg_.cdef_bits, 0, CDEF_MAX_BITS);
  auto primary = [](double v) { return (uint8_t)av1c_clamp((int)(v + 0.5), 0, 15); };
  auto secondary = [](double v) {
    const int s = av1c_clamp((int)(v + 0.5), 0, 4);
    return (uint8_t)(s == 3 ? 4 : s);
  };
  const int* fixed = cfg_.cdef_fixed;
  const double step = ac_q(q) / 8.0 * cfg_.cdef_strength;
  // Luma primary and secondary of the first set: alone it has to suit the
  // whole frame, with others it is the middle one.
  const double y_pri = (p.bits ? 0.14 : 0.08) * step, y_sec = (p.bits ? 0.028 : 0.011) * step;
  static const double scale[CDEF_MAX_SETS] = {1, 0, 2, 0.5, 3, 1.5, 0.25, 4};
  for (int i = 0; i < (1 << p.bits); i++) {
    uint8_t* s = p.str[i];
    s[0] = fixed[0] >= 0 ? primary(fixed[0] * scale[i]) : primary(y_pri * scale[i]);
    s[1] = fixed[1] >= 0 ? secondary(fixed[1] * scale[i]) : secondary(y_sec * scale[i]);
    // Chroma: the same in every set that filters.
    s[2] = scale[i] == 0 ? 0 : (fixed[2] >= 0 ? primary(fixed[2]) : primary(0.028 * step));
    s[3] = scale[i] == 0 ? 0 : (fixed[3] >= 0 ? secondary(fixed[3]) : 0);
  }
  return p;
}

// Filters the deblocked key frame in recon_.
void Encoder::cdef_key_frame(const CdefParams& p) {
  if (!p.filters()) return;
  std::swap(recon_, cdef_in_);
  InterCtx c;
  memset(&c, 0, sizeof(c));
  c.w8 = mi_cols_ >> 1;
  c.h8 = mi_rows_ >> 1;
  c.pw8 = recon_.p[0].stride >> 3;
  c.ph8 = recon_.p[0].rows >> 3;
  for (int pl = 0; pl < 3; pl++) {
    c.stride[pl] = recon_.p[pl].stride;
    c.vis_w[pl] = recon_.p[pl].width;
    c.vis_h[pl] = recon_.p[pl].height;
    c.rec[pl] = cdef_in_.p[pl].data.data();
    c.cdef[pl] = recon_.p[pl].data.data();
  }
  c.cdef_on = 1;
  c.cdef_damping = p.damping;
  c.cdef_bits = 0;
  memcpy(c.cdef_str, p.str, sizeof(c.cdef_str));
  std::vector<uint8_t> skip((size_t)c.w8 * c.h8);
  for (int uy = 0; uy < c.h8; uy++)
    for (int ux = 0; ux < c.w8; ux++)
      skip[(size_t)uy * c.w8 + ux] = mi_skip_[(size_t)(uy * 2) * mi_stride_ + ux * 2];
  c.cdef_skip = skip.data();
  parallel_for(pool_.get(), c.h8, cfg_.threads, [&](int uy) {
    for (int ux = 0; ux < c.w8; ux++) ik_cdef_apply(c, ux, uy);
  });
}

// ---- loop restoration --------------------------------------------------------------

// lr_params() of frame `index` before the search sets the types: the unit
// sizes, or with lr_fuzz random sizes and the random types of the planes.
LrParams Encoder::lr_params(uint64_t index) const {
  LrParams p;
  if (!cfg_.restoration && !cfg_.lr_fuzz) return p;
  p.enable = 1;
  if (cfg_.lr_fuzz) {
    const uint32_t h = mix32(mix32(cfg_.lr_fuzz, (uint32_t)index), 77);
    p.unit_shift = (int)(h % 3);
    p.uv_shift = (int)(h >> 4) & 1;
    for (int pl = 0; pl < 3; pl++) p.type[pl] = (int)(mix32(h, (uint32_t)pl) % 4);
    return p;
  }
  p.unit_shift = cfg_.lr_unit >= 256 ? 2 : (cfg_.lr_unit >= 128 ? 1 : 0);
  p.uv_shift = cfg_.lr_uv_shift ? 1 : 0;
  return p;
}

// What a unit may use, as InterCtx::lr_types.
static int lr_types(const EncoderConfig& cfg) {
  return cfg.restoration == 2 ? RESTORE_SGRPROJ : (cfg.restoration == 3 ? RESTORE_WIENER : 3);
}

// Runs the steps of loop restoration on the CPU (see CpuRun in inter_cpu.cpp).
struct LrKeyRun {
  const InterCtx& c;
  ThreadPool* pool;
  int threads;
  template <class Step>
  void operator()(Step step, int w, int h) {
    parallel_for(pool, h, threads, [&](int y) {
      for (int x = 0; x < w; x++) step(c, x, y);
    });
  }
  void phase(int) {}
};

// Chooses the units of the key frame in recon_, which is filtered after CDEF
// when `cdef` (cdef_in_ holds the deblocked frame), and restores it.
void Encoder::lr_key_frame(const Frame& src, int q, uint64_t index, bool cdef) {
  key_lr_.p = lr_params(index);
  key_lr_.layout(cfg_.width, cfg_.height);
  if (lr_in_.p[0].data.empty()) lr_in_.alloc(cfg_.width, cfg_.height);
  std::swap(recon_, lr_in_);
  InterCtx c;
  memset(&c, 0, sizeof(c));
  c.width = cfg_.width;
  c.height = cfg_.height;
  c.w8 = mi_cols_ >> 1;
  c.h8 = mi_rows_ >> 1;
  c.pw8 = recon_.p[0].stride >> 3;
  c.ph8 = recon_.p[0].rows >> 3;
  c.frame_index = (uint32_t)index;
  c.tile_w8 = (key_tiles_.col_start[1] - key_tiles_.col_start[0]) >> 1;
  c.tile_h8 = (key_tiles_.row_start[1] - key_tiles_.row_start[0]) >> 1;
  for (int pl = 0; pl < 3; pl++) {
    c.stride[pl] = recon_.p[pl].stride;
    c.vis_w[pl] = recon_.p[pl].width;
    c.vis_h[pl] = recon_.p[pl].height;
    c.src[pl] = src.p[pl].data.data();
    c.rec[pl] = cdef ? cdef_in_.p[pl].data.data() : lr_in_.p[pl].data.data();
    c.cdef[pl] = lr_in_.p[pl].data.data();
    c.lr_dst[pl] = recon_.p[pl].data.data();
  }
  c.cdef_on = cdef;
  lr_init_ctx(c, key_lr_.p, lr_types(cfg_), cfg_.lr_fuzz, cfg_.lr_lambda, ac_q(q));
  c.lr_units_max = lr_units_max(c.width, c.height);
  lr_part_.resize((size_t)3 * c.w8 * c.h8 * LR_PART);
  lr_sum_.resize((size_t)3 * c.lr_units_max * LR_SUM);
  c.lr_part = lr_part_.data();
  c.lr_sum = lr_sum_.data();
  uint8_t ftype[4] = {};
  c.lr_ftype = ftype;
  for (int pl = 0; pl < 3; pl++) c.lr_unit[pl] = key_lr_.unit[pl].data();
  LrKeyRun run{c, pool_.get(), cfg_.threads};
  ik_lr_frame(c, run);
  for (int pl = 0; pl < 3; pl++) key_lr_.p.type[pl] = ftype[pl];
}

// ---- the references ----------------------------------------------------------------

// Whether frame `index`, a key frame or an anchor, becomes the long-term
// reference, and its quantizer when the rate control (or --q) gives q.
int Encoder::refs_q(bool key, uint64_t index, int q, bool* gold) const {
  *gold = !key && cfg_.refs > 1 && cfg_.gold_interval > 0 &&
          index - gold_index_ >= (uint64_t)cfg_.gold_interval;
  if (!*gold) return q;
  return av1c_clamp(q + av1c_max(cfg_.gold_q_offset, -(q / 3)), 1, 255);
}

// ---- frames in flight ----------------------------------------------------------------
//
// Frames come in in display order and are coded in another when B frames are
// on: a frame that others refer to (an anchor) first, without being shown,
// then the B frames in front of it, which choose between it and the anchor
// before; a show_existing_frame shows the anchor after them. accept() puts a
// frame in the queue, plan() turns the frames that can be coded into jobs,
// and a call runs one job, so that the GPU has one frame to work on while
// the CPU entropy-codes the one before (delayed mode). The temporal units
// come out in display order, one for every frame.
//
// The decoder keeps the anchors in slots 0 and 2 in turn (always 0 without B
// frames), the long-term reference in slot 1 and the latest B frame in slot
// 3, from where it is shown again when the frames after it are the same
// picture. A frame starts from the CDFs of the frame coded before it.
//
// With b_pyramid three or more B frames in a row form a pyramid: the middle
// one is coded right after the anchor, from the two anchors, hidden and kept
// in slot 4; the frames before it refer to the anchor before and to it, the
// frames after it to it and to the anchor after, and each of those halves is
// coded in the same way, with the frame in its middle in slot 5, and those of
// the quarters in slot 6. The references of a frame are as far away as the
// stretch it halves, not as the anchors.

// A frame starts a new scene when scene_change() gives more than kSceneCut,
// unless the frame before it is a key frame.
static const double kSceneCut = 1.0;
static const uint64_t kSceneGap = 2;

enum { SLOT_GOLD = 1, SLOT_B = 3, SLOT_MID = 4 };
// The two anchors, the long-term reference, three depths of a pyramid, the frame.
static_assert(INTER_PICS == 7, "Encoder::hpic_ has one picture per picture of a stage");

bool apply_preset(EncoderConfig& cfg, const char* name) {
  const EncoderConfig d;
  const std::string p = name;
  if (p != "fastest" && p != "fast" && p != "balanced" && p != "small" && p != "smallest") return false;
  const bool fastest = p == "fastest";
  // small and smallest spend the time of the GPU where it buys the most bits:
  // a pyramid of three B frames, a wider search, 1/8-sample vectors, vectors
  // predicted from the motion field, two sets of CDEF strengths, block sizes
  // and compound prediction decided by what they cost to code, and key frames
  // decided by rate and distortion. smallest adds: every vector decision by
  // that cost, transform types, quantizers per superblock from a lookahead,
  // and fewer tiles.
  const bool smallest = p == "smallest";
  const bool small = p == "small" || smallest;
  cfg.cdef = !fastest;
  cfg.cdef_bits = small ? 2 : d.cdef_bits;
  cfg.refs = fastest ? 1 : 2;
  cfg.bframes = fastest ? 0 : (small ? 3 : 1);
  cfg.intra_in_inter = p == "balanced" || small;
  cfg.intra_rounds = d.intra_rounds;
  cfg.intra_waves = d.intra_waves;
  cfg.rd_decide = smallest ? 15 : (small ? 9 : 0);
  cfg.leaf_light = small ? 1 : 0;
  cfg.b_pyramid = small;
  cfg.b_scene_max = small ? 1e9f : d.b_scene_max;
  cfg.key_rd = small ? 2 : 0;
  cfg.filter_intra = small ? 1 : 0;
  cfg.cfl = small;
  cfg.top_range = small ? 16 : d.top_range;
  cfg.order_hint = cfg.ref_mvs = small;
  cfg.hp_mv = small ? 128 : 0;
  cfg.hp_bias = small ? 1.0f : d.hp_bias;
  cfg.tx_types = smallest ? 5 : 0;
  cfg.sb_q = smallest;
  cfg.lookahead = smallest ? 16 : 0;
  // Tiles cost bits: smallest takes half as many each way as the cores could use.
  cfg.tile_cols_log2 = cfg.tile_rows_log2 = smallest ? -2 : -1;
  // What no preset turns on: the search in the second reference and the
  // decisions the entropy coder makes on the CPU by the bits it writes.
  cfg.ref2_search = false;
  cfg.share_passes = d.share_passes;
  cfg.b_share_passes = 0;
  cfg.intra_rd = 0;
  cfg.intra_rd_lambda = d.intra_rd_lambda;
  cfg.inter_rd = 0;
  cfg.obmc = false;
  cfg.rect = 0;
  cfg.masked_comp = 0;
  cfg.lf_search = 0;
  cfg.intra_rdoq = 1.0f;
  cfg.intra_tx_search = 0;
  cfg.inter_rdoq = 0;
  cfg.sb_q_analysis = 0;
  cfg.restoration = 0;
  cfg.inter_tx_rd = 0;
  cfg.tx_1d = 0;
  cfg.interp = 0;
  cfg.interp_search = 0;
  cfg.interp_bias = d.interp_bias;
  cfg.key_tile_cols_log2 = cfg.key_tile_rows_log2 = -1;
  return true;
}

int frames_held(const EncoderConfig& cfg) {
  // A frame waits for at most bframes + 3 calls, its job for bframes + 2
  // more, and the GPU reads it until the call after that.
  // With a lookahead it first waits for that many calls, as a copy.
  const int b = av1c_clamp(cfg.bframes, 0, 15), la = av1c_max(cfg.lookahead, 0);
  return (b ? 2 * b + 6 : 1) + (la ? la + 1 : 0);
}

void Encoder::encode(const Frame& src) {
  accept(&src, nullptr);
  step(false);
}

void Encoder::encode(const DeviceFrame& src) {
  accept(nullptr, &src);
  step(false);
}

bool Encoder::flush() { return step(true); }

bool Encoder::next(std::vector<uint8_t>& out, FrameStats* stats) {
  if (ready_.empty()) return false;
  const Unit& u = ready_.front();
  out.insert(out.end(), u.bytes.begin(), u.bytes.end());
  if (stats) *stats = u.stats;
  shown_pic_ = u.pic;
  ready_.pop_front();
  return true;
}

// Like same_as_last, for frames that have to wait: src is the frame of the
// call before (last_copy_ stays), or last_copy_ becomes a copy of it.
bool Encoder::keep_source(const Frame& src) {
  bool same = cfg_.repeat && last_copy_ != nullptr;
  for (int pl = 0; pl < 3 && same; pl++)
    for (int y = 0; y < src.p[pl].height && same; y++)
      same = memcmp(src.p[pl].row(y), last_copy_->p[pl].row(y), (size_t)src.p[pl].width) == 0;
  if (same) return true;
  last_copy_.reset();
  for (auto& f : copies_)
    if (f.use_count() == 1) last_copy_ = f;
  if (!last_copy_) {
    last_copy_ = std::make_shared<Frame>();
    last_copy_->alloc(cfg_.width, cfg_.height);
    copies_.push_back(last_copy_);
  }
  // With its margins: it is the source of the pixel stage.
  Frame& dst = *last_copy_;
  const int parts = av1c_max(av1c_min(cfg_.threads, 8), 1);
  parallel_for(pool_.get(), parts, cfg_.threads, [&](int i) {
    for (int pl = 0; pl < 3; pl++) {
      const size_t n = src.p[pl].data.size(), a = n * i / parts, b = n * (i + 1) / parts;
      memcpy(dst.p[pl].data.data() + a, src.p[pl].data.data() + a, b - a);
    }
  });
  return false;
}

// Takes the next frame of the input: on the host or in GPU memory.
void Encoder::accept(const Frame* host, const DeviceFrame* device) {
  const uint64_t index = next_index_++;
  const bool compare = cfg_.scenecut && cfg_.keyint != 1;
  std::shared_ptr<SbCost> cost;
  if (cfg_.sb_q) cost = std::make_shared<SbCost>();
  const double found =
      compare || cost ? scene_change(host, device ? device->thumb : nullptr, cost.get()) : 0;
  const double scene = compare ? found : 0;
  const bool cut = scene > kSceneCut && since_key_ >= kSceneGap;
  const bool key = index == 0 || cut || (cfg_.keyint > 0 && since_key_ >= (uint64_t)cfg_.keyint);
  // The analysis of the lookahead and the temporal filter read the frame on
  // the host: one in GPU memory comes over, and is taken as a frame of the host.
  if (device && la_) {
    if (la_src_.p[0].data.empty()) la_src_.alloc(cfg_.width, cfg_.height);
    if (stage_->fetch_device_source(device->plane, la_src_)) {
      host = &la_src_;
      device = nullptr;
    }
  }
  Waiting w;
  bool same;
  if (device) {
    same = cfg_.repeat && device->same_as_last;
    w.device = *device;
    w.on_device = true;
  } else if (cfg_.bframes > 0 || cfg_.lookahead > 0 || cfg_.tf > 0) {
    same = keep_source(*host);
    w.host = last_copy_;
  } else {
    same = cfg_.repeat && same_as_last(*host);
    w.direct = host;
  }
  // A frame identical to the one before it shows that one again, unless it
  // is due as a key frame or that one is a key frame, which cannot be shown twice.
  const bool repeat = same && !key && !last_is_key_;
  if (key) since_key_ = 0;
  since_key_++;
  if (repeat) {
    if (!ahead_.empty() || !look_.empty()) {
      (ahead_.empty() ? look_ : ahead_).back().repeats++;
      return;
    }
    // That one has its job already: it is the latest anchor.
    Job j;
    j.kind = JOB_REPEAT;
    j.f.index = index;
    j.f.scene = scene;
    jobs_.push_back(std::move(j));
    return;
  }
  last_is_key_ = key;
  w.index = index;
  w.key = key;
  w.scene = scene;
  w.cost = cost;
  if (la_ && host) w.low = la_->lowres(host->p[0]);
  ahead_.push_back(std::move(w));
}

// How much the frames after f predict from each of its superblocks: log2 of
// what the superblock costs by itself plus what depends on it, over what it
// costs by itself; less the mean of that over the frame. The frames after it
// are those of look_ from `after` on and those of the lookahead, up to a key
// frame. Each is taken to predict from the frame before it: what a block of
// it costs by itself, and what depends on that block, counts for the blocks
// it matched there by the share of its cost the prediction saves. Empty when
// nothing is known.
std::vector<float> Encoder::sb_boost(const Waiting& f, size_t after) const {
  std::vector<float> out;
  const int per = 8 / kCostBlock, sbw = (mi_cols_ + 15) >> 4, sbh = (mi_rows_ + 15) >> 4;
  const int gw = sbw * per, gh = sbh * per;
  const size_t n = (size_t)gw * gh;
  if (!f.cost || f.cost->intra.size() != n) return out;
  std::vector<const SbCost*> next;
  auto take = [&](const Waiting& w) {
    if (w.key || !w.cost || w.cost->intra.size() != n) return false;
    next.push_back(w.cost.get());
    return true;
  };
  bool more = true;
  for (size_t i = after; i < look_.size() && more; i++) more = take(look_[i]);
  for (size_t i = 0; i < ahead_.size() && more; i++) more = take(ahead_[i]);
  if (next.empty()) return out;
  const float floor_sad = kCostBlock * kCostBlock;  // a block this flat gains nothing from a prediction
  std::vector<float> in(n, 0.0f), to(n);
  for (size_t t = next.size(); t-- > 0;) {
    const SbCost& c = *next[t];
    std::fill(to.begin(), to.end(), 0.0f);
    for (int by = 0; by < gh; by++)
      for (int bx = 0; bx < gw; bx++) {
        const size_t b = (size_t)by * gw + bx;
        const float intra = c.intra[b] + floor_sad, inter = std::min(c.inter[b] + floor_sad, intra);
        const float amount = (intra + in[b]) * (1 - inter / intra);
        if (amount <= 0) continue;
        // The match lies over up to four blocks.
        const int px = bx * kCostBlock + c.mv[b * 2], py = by * kCostBlock + c.mv[b * 2 + 1];
        const int x0 = px >= 0 ? px / kCostBlock : -1, y0 = py >= 0 ? py / kCostBlock : -1;
        const float fx = (float)(px - x0 * kCostBlock) / kCostBlock, fy = (float)(py - y0 * kCostBlock) / kCostBlock;
        for (int k = 0; k < 4; k++) {
          const float w = (k & 1 ? fx : 1 - fx) * (k & 2 ? fy : 1 - fy);
          if (w > 0)
            to[(size_t)av1c_clamp(y0 + (k >> 1), 0, gh - 1) * gw + av1c_clamp(x0 + (k & 1), 0, gw - 1)] +=
                amount * w;
        }
      }
    in.swap(to);
  }
  out.resize((size_t)sbw * sbh);
  double mean = 0;
  for (int sy = 0; sy < sbh; sy++)
    for (int sx = 0; sx < sbw; sx++) {
      float own = 0, dep = 0;
      for (int i = 0; i < per * per; i++) {
        const size_t b = (size_t)(sy * per + i / per) * gw + sx * per + i % per;
        own += f.cost->intra[b] + floor_sad;
        dep += in[b];
      }
      const float v = std::log2((own + dep) / own);
      out[(size_t)sy * sbw + sx] = v;
      mean += v;
    }
  for (float& v : out) v -= (float)(mean / (double)out.size());
  return out;
}

// The motion field estimation process for a frame with the references of fp,
// as far as it does not depend on the vectors: which frames are projected, in
// which order, and the factors of the projections. slot_hint has the order
// hints of the slots before the frame.
void Encoder::plan_motion_field(const FrameParams& fp, const uint8_t* slot_hint, InterParams& ip) const {
  const int bits = fp.order_hint_bits, cur = fp.order_hint;
  int hint[NUM_REF_FRAMES] = {};
  for (int i = 0; i < REFS_PER_FRAME; i++) hint[LAST_FRAME + i] = slot_hint[frame_ref_slot(fp, i)];
  auto dist = [&](int a, int b) { return relative_dist(bits, a, b); };
  auto mult = [](int num, int den) {
    return av1c_clamp(num, -31, 31) * (int)spec::Div_Mult[av1c_min(den, 31)];
  };
  ip.mf = 1;
  ip.mf_n = 0;
  // Vectors are kept when they point into a frame shown before this one.
  ip.mf_save_name[0] = dist(hint[LAST_FRAME], cur) < 0 ? LAST_FRAME : 0;
  ip.mf_save_name[1] = dist(hint[GOLDEN_FRAME], cur) < 0 ? GOLDEN_FRAME : 0;
  auto project = [&](int name, int sign) {
    const int slot = frame_ref_slot(fp, name - LAST_FRAME);
    const SlotMotion& m = slot_motion_[slot];
    if (!m.inter) return false;
    // The same frame twice in a row leaves what it left the first time.
    if (ip.mf_n > 0 && ip.mf_src[ip.mf_n - 1].pic == m.pic) return true;
    if (ip.mf_n == InterParams::MF_SOURCES) return true;  // cannot be: at most three are projected
    InterParams::MfSource& s = ip.mf_src[ip.mf_n++];
    s = InterParams::MfSource();
    s.pic = m.pic;
    s.sign = sign;
    const int to_cur = dist(hint[name], cur);
    for (int r = LAST_FRAME; r <= ALTREF_FRAME; r++) {
      const int offset = dist(hint[name], m.hint[r]);
      if (av1c_abs(to_cur) > 31 || av1c_abs(offset) > 31 || offset <= 0) continue;
      s.ok |= 1u << r;
      s.pos[r] = mult(to_cur * sign, offset);
      s.dst[r][0] = mult(dist(cur, hint[LAST_FRAME]), offset);
      s.dst[r][1] = mult(dist(cur, hint[GOLDEN_FRAME]), offset);
    }
    return true;
  };
  const int last_slot = frame_ref_slot(fp, 0);
  if (slot_motion_[last_slot].hint[ALTREF_FRAME] != hint[GOLDEN_FRAME]) project(LAST_FRAME, -1);
  int stamp = 1;  // MFMV_STACK_SIZE - 2
  if (dist(hint[BWDREF_FRAME], cur) > 0 && project(BWDREF_FRAME, 1)) stamp--;
  if (dist(hint[ALTREF2_FRAME], cur) > 0 && project(ALTREF2_FRAME, 1)) stamp--;
  if (dist(hint[ALTREF_FRAME], cur) > 0 && stamp >= 0 && project(ALTREF_FRAME, 1)) stamp--;
  if (stamp >= 0) project(LAST2_FRAME, -1);
}

// sb_boost by the analysis of lookahead.h, for f = look_[k] before it is
// taken out: the frames look_[0, k) are its B frames, those after it up to a
// key frame are the window. Sets mid for the middle frame of a pyramid.
std::vector<float> Encoder::la_boost(const Waiting& f, int k, std::vector<float>* mid) {
  auto pic = [](const Waiting& w) {
    Lookahead::Pic p;
    p.low = w.low.get();
    p.index = w.index;
    p.scene = w.scene;
    return p;
  };
  Lookahead::Pic prev;
  if (!f.key && la_prev_) {
    prev.low = la_prev_.get();
    prev.index = la_prev_index_;
  }
  std::vector<Lookahead::Pic> group, after;
  for (int i = 0; i < k && look_[i].low; i++) group.push_back(pic(look_[i]));
  if ((int)group.size() < k) group.clear();
  bool more = true;
  auto take = [&](const Waiting& w) {
    if (w.key || !w.low) return false;
    after.push_back(pic(w));
    return true;
  };
  for (size_t i = (size_t)k + 1; i < look_.size() && more; i++) more = take(look_[i]);
  for (size_t i = 0; i < ahead_.size() && more; i++) more = take(ahead_[i]);
  Lookahead::Shape s;
  s.bframes = cfg_.bframes;
  s.pyramid = cfg_.b_pyramid;
  s.b_scene_max = cfg_.b_scene_max;
  // Which frame is the long-term reference, as refs_q() will decide.
  const bool gold = cfg_.refs > 1 && cfg_.gold_interval > 0;
  if (f.key || (gold && f.index - la_gold_index_ >= (uint64_t)cfg_.gold_interval)) la_gold_index_ = f.index;
  s.gold = cfg_.refs > 1 && la_gold_index_ == f.index;
  s.gold_last = gold ? f.index + (uint64_t)cfg_.gold_interval : ~(uint64_t)0;
  std::vector<float> out = la_->boost(prev, group, pic(f), after, s, mid);
  la_->forget_before(f.index);
  la_prev_ = f.low;
  la_prev_index_ = f.index;
  return out;
}

// The frames that f = look_[k], a key frame or an anchor, is filtered with
// (tf): up to tf of them on either side, none across a key frame. Those
// before it are its B frames and the frames of the groups before; those after
// it are those that have come in.
std::vector<Encoder::Waiting> Encoder::tf_near(const Waiting& f, int k) const {
  std::vector<Waiting> out;
  const uint64_t n = (uint64_t)cfg_.tf;
  auto usable = [&](const Waiting& w) { return w.host && w.low; };
  if (!f.key) {
    std::vector<const Waiting*> past;
    for (const Waiting& w : tf_past_) past.push_back(&w);
    for (int i = 0; i < k; i++) past.push_back(&look_[i]);
    for (size_t i = past.size(); i-- > 0;) {
      const Waiting& w = *past[i];
      if (!usable(w) || w.index + n < f.index) break;
      out.push_back(w);
      if (w.key) break;
    }
  }
  auto take = [&](const Waiting& w) {
    if (w.key || !usable(w) || w.index > f.index + n) return false;
    out.push_back(w);
    return true;
  };
  bool more = true;
  for (size_t i = (size_t)k + 1; i < look_.size() && more; i++) more = take(look_[i]);
  for (size_t i = 0; i < ahead_.size() && more; i++) more = take(ahead_[i]);
  return out;
}

// Turns the frames of the queue that can be coded into jobs. A group is an
// anchor and the B frames in front of it: at most bframes of them, none
// across a key frame, and none that would wait for more than a few calls
// (frames that repeat a picture come without a frame to code).
void Encoder::plan(bool flushing) {
  // A frame leaves the lookahead when that many frames have come after it,
  // or that many calls.
  const uint64_t la = (uint64_t)av1c_max(cfg_.lookahead, 0);
  while (!ahead_.empty() &&
         (flushing || ahead_.size() > la || next_index_ - ahead_.front().index > la)) {
    look_.push_back(std::move(ahead_.front()));
    ahead_.pop_front();
  }
  while (!look_.empty()) {
    const int m = (int)look_.size();
    // At the end the lookahead comes all at once: a group still takes no
    // more than bframes of them.
    const int most = av1c_max(cfg_.bframes, 0);
    int k = look_[0].key ? 0 : -1;  // the frame that is coded first
    for (int i = 1; i < m && i <= most + 1 && k < 0; i++)
      if (look_[i].key) k = i - 1;
    if (k < 0) {
      // A frame that differs much from the one before it is hard to predict
      // from further away, which is what B frames ask of the frame after them.
      const bool busy = look_[0].scene > cfg_.b_scene_max;
      if (!busy && m <= cfg_.bframes && !flushing &&
          next_index_ - look_[0].index <= (uint64_t)cfg_.bframes + 2 + la)
        return;
      k = av1c_min(m - 1, most);
      for (int i = 0; i <= k; i++)
        if (look_[i].scene > cfg_.b_scene_max) k = 0;
    }
    Job a;
    a.kind = look_[k].key ? JOB_KEY : JOB_ANCHOR;
    a.f = std::move(look_[k]);
    a.hidden = k > 0;
    a.group = k + 1;
    a.span = (int)std::min<uint64_t>(a.f.index - anchor_index_, 64);
    std::vector<float> mid_boost;
    if (cfg_.sb_q)
      a.boost = cfg_.sb_q_analysis > 0 && la_ && a.f.low ? la_boost(a.f, k, &mid_boost)
                                                         : sb_boost(a.f, (size_t)k + 1);
    if (cfg_.tf > 0 && la_ && a.f.host && a.f.low) a.tf = tf_near(a.f, k);
    if (cfg_.tf > 0) {
      // The frames of the group, in the order they are shown.
      if (a.kind == JOB_KEY) tf_past_.clear();
      for (int i = 0; i < k; i++) tf_past_.push_back(look_[i]);
      tf_past_.push_back(a.f);
      while ((int)tf_past_.size() > cfg_.tf) tf_past_.pop_front();
    }
    const uint64_t at = a.f.index;
    jobs_.push_back(std::move(a));
    // The B frames in coding order: as they come, or as a pyramid. That
    // halves the stretch between two frames (lo and hi, -1 and k for the
    // anchors): the frame in the middle refers to those two and is coded
    // first, then the half before it, then the half after it.
    struct Node {
      int pos, lo, hi, depth, past, future;
    };
    Node order[15];
    int count = 0, depths = 0;  // depths: of the frames that others refer to
    if (cfg_.b_pyramid && k >= 3) {
      struct Split {
        Node* order;
        int* count;
        int* depths;
        void operator()(int lo, int hi, int past, int future, int depth) {
          if (hi - lo < 2) return;
          const int mid = (lo + hi) / 2;
          order[(*count)++] = {mid, lo, hi, depth, past, future};
          if (hi - lo > 2) *depths = av1c_max(*depths, depth);
          (*this)(lo, mid, past, depth, depth + 1);
          (*this)(mid, hi, depth, future, depth + 1);
        }
      } split{order, &count, &depths};
      split(-1, k, 0, 0, 1);
    } else {
      for (int n = 0; n < k; n++) order[count++] = {n, -1, k, 0, 0, 0};
    }
    uint64_t index_at[17];  // by position + 1
    int hidden_depth[17] = {};
    index_at[0] = anchor_index_;
    index_at[k + 1] = at;
    for (int i = 0; i < k; i++) index_at[i + 1] = look_[i].index;
    for (int n = 0; n < k; n++)
      if (order[n].pos - order[n].lo > 1) hidden_depth[order[n].pos + 1] = order[n].depth;
    for (int n = 0; n < k; n++) {
      const Node& o = order[n];
      Job b;
      b.kind = JOB_B;
      b.f = std::move(look_[o.pos]);
      b.last_b = n == k - 1;
      b.depth = o.depth;
      b.past = o.past;
      b.future = o.future;
      b.kept = o.depth && o.hi - o.lo > 2;
      // A frame is hidden when frames that are shown before it come after it.
      b.hidden = hidden_depth[o.pos + 1] != 0;
      if (!b.hidden) b.shows = hidden_depth[o.pos + 2];
      b.q_offset = b.kept ? cfg_.b_mid_q_offset +
                                (cfg_.b_q_offset - cfg_.b_mid_q_offset) * (o.depth - 1) / depths
                          : cfg_.b_q_offset;
      b.back = (int)std::min<uint64_t>(index_at[o.pos + 1] - index_at[o.lo + 1], 64);
      b.ahead = (int)std::min<uint64_t>(index_at[o.hi + 1] - index_at[o.pos + 1], 64);
      if (b.kept && o.depth == 1 && k == 3 && cfg_.sb_q_analysis > 1) b.boost = mid_boost;
      jobs_.push_back(std::move(b));
    }
    anchor_index_ = at;
    look_.erase(look_.begin(), look_.begin() + k + 1);
  }
}

// One step: the next job, or at the end the frame that is still to be
// entropy-coded. False when there was nothing to do.
bool Encoder::step(bool flushing) {
  plan(flushing);
  if (!jobs_.empty()) {
    Job j = std::move(jobs_.front());
    jobs_.pop_front();
    run_job(j);
    return true;
  }
  if (flushing && pending_.valid) {
    settle();
    return true;
  }
  return false;
}

// Appends the temporal unit that shows the frame in a slot of the decoder:
// an anchor after its B frames, or a frame once more for a frame that
// repeats it.
void Encoder::show(const Shown& s, bool repeat, double scene, bool account) {
  Unit u;
  append_obu(u.bytes, OBU_TEMPORAL_DELIMITER, nullptr, 0);
  const std::vector<uint8_t> header = write_show_existing_frame(s.slot);
  append_obu(u.bytes, OBU_FRAME_HEADER, header.data(), header.size());
  if (repeat) {
    u.stats.q = s.stats.q;
    u.stats.psnr_y = s.stats.psnr_y;
    u.stats.psnr_u = s.stats.psnr_u;
    u.stats.psnr_v = s.stats.psnr_v;
    u.stats.repeat = true;
    u.stats.scene = scene;
  } else {
    u.stats = s.stats;  // what coding it took, but for the bytes
    u.stats.type = s.stats.type == 'B' ? 'M' : 'A';
  }
  u.stats.bytes = u.bytes.size();
  u.pic = s.pic;
  // Its bytes count, but they say nothing about how the content codes. A
  // frame that repeats another has a share of the bit rate of its own.
  if (account && cfg_.bitrate_kbps > 0)
    rate_.debt += u.stats.bytes * 8.0 - (repeat ? rate_.target : 0);
  ready_.push_back(std::move(u));
}

// Chooses the quantizers of the superblocks of a frame whose quantizer is q:
// values that differ from q by multiples of the resolution. Returns false
// when all of them use q.
bool Encoder::sb_quantizers(uint64_t index, int q, const std::vector<float>& boost,
                            std::vector<uint8_t>& out) {
  const int res = 1 << cfg_.sb_q_res_log2;
  const size_t n = (size_t)((mi_cols_ + 15) >> 4) * ((mi_rows_ + 15) >> 4);
  auto near = [&](int steps) {
    int v = q + steps * res;
    while (v < 1) v += res;
    while (v > 255) v -= res;
    return (uint8_t)v;
  };
  if (cfg_.sb_q_fuzz > 0) {
    const int m = av1c_max(cfg_.sb_q_fuzz / res, 1);
    out.resize(n);
    for (size_t i = 0; i < n; i++) {
      const uint32_t h = mix32(mix32(0x5b51u + (uint32_t)cfg_.sb_q_fuzz, (uint32_t)index), (uint32_t)i);
      out[i] = near((int)(h % (uint32_t)(2 * m + 1)) - m);
    }
    return true;
  }
  if (boost.size() != n || cfg_.sb_q_strength <= 0) return false;
  // As the macroblock tree of x264 at its default: the step follows what
  // depends on the superblock to the power of -1/3.
  bool any = false;
  out.resize(n);
  const int steps = 255 / res;
  for (size_t i = 0; i < n; i++) {
    const double want =
        ac_q(q) * std::pow(2.0, std::max(-1.0, std::min(1.0, -cfg_.sb_q_strength / 3.0 * boost[i])));
    int best = q;
    for (int s = -steps; s <= steps; s++) {
      const int v = q + s * res;
      if (v >= 1 && v <= 255 && std::fabs(ac_q(v) - want) < std::fabs(ac_q(best) - want)) best = v;
    }
    out[i] = (uint8_t)best;
    any |= best != q;
  }
  return any;
}

// Entropy-codes the frame that waits in pending_, if one does.
void Encoder::settle() {
  if (!pending_.valid) return;
  pending_.valid = false;
  const auto t0 = std::chrono::steady_clock::now();
  stage_->finish(*pending_.data);
  pending_.ms_pixel += ms_since(t0);
  // recon_ only stands in for its source, which write_frame does not read.
  finish_frame(pending_, recon_);
}

// Entropy-codes a frame whose pixel stage is done (a key frame: codes it)
// and hands out the units that are complete with it.
void Encoder::finish_frame(Coded& c, const Frame& src) {
  if (c.data) inter_ = c.data;
  std::vector<uint8_t> bytes;
  FrameStats st = write_frame(src, c, held_.empty(), bytes);
  st.ms_pixel = c.ms_pixel;
  st.scene = c.scene;
  if (c.kind == JOB_B) st.type = 'B';
  Shown s;
  s.stats = st;
  s.pic = c.pic;
  s.slot = c.slot;
  s.repeats = c.repeats;
  if (c.hidden) {
    // It goes out in the unit of the B frame that follows.
    held_.insert(held_.end(), bytes.begin(), bytes.end());
    (c.kind == JOB_B ? hidden_lvl_[c.depth] : hidden_) = s;
    return;
  }
  Unit u;
  u.bytes.swap(held_);
  held_.clear();
  st.carried = u.bytes.size();
  u.bytes.insert(u.bytes.end(), bytes.begin(), bytes.end());
  st.bytes = u.bytes.size();
  u.stats = st;
  u.pic = c.pic;
  ready_.push_back(std::move(u));
  for (int i = 0; i < s.repeats; i++) show(s, true, 0, true);
  if (c.kind != JOB_B) {
    last_shown_ = s;
    return;
  }
  if (c.shows) {
    const Shown& h = hidden_lvl_[c.shows];
    show(h, false, 0, true);
    for (int i = 0; i < h.repeats; i++) show(h, true, 0, true);
  }
  if (!c.last_b) return;
  show(hidden_, false, 0, true);
  for (int i = 0; i < hidden_.repeats; i++) show(hidden_, true, 0, true);
  last_shown_ = hidden_;
}

void Encoder::run_job(Job& j) {
  if (j.kind == JOB_REPEAT) {
    // The latest anchor once more. The rate control hears of it before it
    // hears of the frame that is still to be entropy-coded.
    Shown s;
    s.slot = slot_a_;
    const std::vector<uint8_t> header = write_show_existing_frame(s.slot);
    std::vector<uint8_t> tu;
    append_obu(tu, OBU_TEMPORAL_DELIMITER, nullptr, 0);
    append_obu(tu, OBU_FRAME_HEADER, header.data(), header.size());
    if (cfg_.bitrate_kbps > 0) rate_.debt += tu.size() * 8.0 - rate_.target;
    settle();
    show(last_shown_, true, j.f.scene, false);
    return;
  }
  const bool key = j.kind == JOB_KEY, bframe = j.kind == JOB_B;
  // The frame's intra blocks are decided while it is coded (intra_rd).
  const bool ird = !key && cfg_.intra_rd > 0 && !cfg_.fuzz_seed &&
                   (!bframe || cfg_.intra_rd >= 3 || (cfg_.intra_rd == 2 && j.kept));
  const uint64_t index = j.f.index;
  const DeviceFrame* device = j.f.on_device ? &j.f.device : nullptr;
  const Frame* host = j.f.direct ? j.f.direct : j.f.host.get();
  // A frame in GPU memory comes to the host only where the host reads it: as
  // a key frame, and for the PSNR. Elsewhere any frame stands in for it.
  if (device) {
    host = &recon_;
    if (key || cfg_.host_recon || ird) {
      if (device_src_.p[0].data.empty()) device_src_.alloc(cfg_.width, cfg_.height);
      if (!stage_->fetch_device_source(device->plane, device_src_) && error_.empty())
        error_ = "a frame in GPU memory needs the GPU encoder";
      host = &device_src_;
    }
  }
  bool gold = false;  // the frame becomes the long-term reference
  int q;
  if (bframe) {
    q = av1c_clamp(group_q_ + j.q_offset, 1, 255);
  } else {
    const int base = pick_q(key, j.group);
    if (!key) group_q_ = base;
    q = refs_q(key, index, base, &gold);
  }
  // The temporal filter: the frame is coded from the filtered one, and the
  // PSNR still compares with it.
  const Frame* orig = nullptr;
  if (!j.tf.empty()) {
    std::vector<Lookahead::Near> near;
    for (const Waiting& w : j.tf) {
      Lookahead::Near n;
      n.frame = w.host.get();
      n.pic.low = w.low.get();
      n.pic.index = w.index;
      near.push_back(n);
    }
    Lookahead::Pic cur;
    cur.low = j.f.low.get();
    cur.index = index;
    la_->filter(*host, cur, near, q, cfg_.tf_strength, tf_frame_);
    la_->forget_before(index);
    orig = host;
    host = &tf_frame_;
  }
  const Frame& src = *host;

  Coded c;
  c.kind = j.kind;
  c.index = index;
  c.q = q;
  if (key && sb_quantizers(index, q, j.boost, key_sb_q_)) c.sb_q = key_sb_q_.data();
  c.rate_q = bframe ? group_q_ : q;
  c.scene = j.f.scene;
  c.repeats = j.f.repeats;
  c.cdf_slot = slot_coded_;
  if (cfg_.order_hint) {
    c.fp.order_hint_bits = kOrderHintBits;
    // Counted from the key frame: the same in a segment coded on its own.
    if (key) hint_base_ = index;
    c.fp.order_hint = (int)((index - hint_base_) & ((1 << kOrderHintBits) - 1));
    memcpy(c.slot_hint, slot_hint_, sizeof(slot_hint_));
  }
  if (key) {
    memset(slot_hint_, c.fp.order_hint, sizeof(slot_hint_));
    for (SlotMotion& m : slot_motion_) m = SlotMotion();
    // Coded here and now, after the frames before it, which the rate control
    // and the CDFs follow.
    for (bool& v : stage_valid_) v = false;
    settle();
    std::swap(recon_, hpic_[0]);
    psnr_src_ = orig;
    finish_frame(c, src);
    psnr_src_ = nullptr;
    std::swap(recon_, hpic_[0]);
    pic_a_ = pic_p_ = pic_gold_ = 0;
    slot_a_ = slot_p_ = slot_coded_ = 0;  // the frame is in every slot
    gold_index_ = index;
    return;
  }

  // The pictures of the references and of the frame, and its slot.
  const int r0 = !bframe ? pic_a_ : (j.past ? pic_lvl_[j.past] : pic_p_);
  const int r1 = !bframe ? (cfg_.refs > 1 ? pic_gold_ : pic_a_) : (j.future ? pic_lvl_[j.future] : pic_a_);
  // A B frame leaves the anchors and the frames of its pyramid that are
  // still referred to or shown: those less deep than it is.
  auto in_use = [&](int p) {
    if (!bframe) return false;
    bool used = p == pic_gold_ || p == pic_a_ || p == pic_p_;
    for (int d = 1; d < j.depth; d++) used |= p == pic_lvl_[d];
    return used;
  };
  int out = 0;
  while (out == r0 || out == r1 || in_use(out)) out++;
  c.pic = out;
  c.hidden = j.hidden;
  c.last_b = j.last_b;
  c.depth = j.depth;
  c.shows = j.shows;
  c.gold = gold;
  c.group_last = bframe ? j.last_b : !j.hidden;
  c.fp.show_frame = !j.hidden;
  if (bframe) {
    c.slot = j.kept ? SLOT_MID + j.depth - 1 : SLOT_B;
    c.fp.ref_slot = j.past ? SLOT_MID + j.past - 1 : slot_p_;
    c.fp.gold_slot = j.future ? SLOT_MID + j.future - 1 : slot_a_;
    c.fp.refresh_frame_flags = 1 << c.slot;
  } else {
    c.slot = cfg_.bframes > 0 && slot_a_ == 0 ? 2 : 0;
    c.fp.ref_slot = slot_a_;
    c.fp.gold_slot = cfg_.refs > 1 ? SLOT_GOLD : -1;
    c.fp.refresh_frame_flags = (1 << c.slot) | (gold ? 1 << SLOT_GOLD : 0);
  }
  if (cfg_.ref_mvs) {
    c.fp.enable_ref_frame_mvs = c.fp.use_ref_frame_mvs = true;
    // The frame after a B frame is projected after the frame before it, and
    // under two names, after which no further frame is.
    if (bframe) c.fp.bwd_slot = c.fp.alt2_slot = c.fp.gold_slot;
    // As write_frame names the slot of the frame coded before.
    if (cfg_.cdf_update && c.cdf_slot != c.fp.ref_slot && c.cdf_slot != c.fp.gold_slot)
      c.fp.last2_slot = c.cdf_slot;
  }
  for (int i = 0; i < NUM_REF_FRAMES; i++)
    if (c.fp.refresh_frame_flags >> i & 1) slot_hint_[i] = (uint8_t)c.fp.order_hint;

  InterData* data = data_[fill_].get();
  c.data = data;
  c.ird = ird;
  const auto t0 = std::chrono::steady_clock::now();
  InterParams ip = inter_params(cfg_, pool_.get(), mi_cols_, mi_rows_, index, q);
  if (ird) {
    ip.intra = 0;
    ip.hold = 1;
  }
  // (The stage predicts its intra blocks from unfiltered edges.)
  if (cfg_.intra_edge) ip.intra = 0;
  if (sb_quantizers(index, q, j.boost, data->sb_q)) ip.sb_q = c.sb_q = data->sb_q.data();
  filter_levels(q, false, ip.lf_level);
  ip.cdef = cdef_params(q, false);
  ip.tile_w8 = (tiles_.col_start[1] - tiles_.col_start[0]) >> 1;  // intra blocks stop at tiles
  ip.tile_h8 = (tiles_.row_start[1] - tiles_.row_start[0]) >> 1;
  if (device && !stage_->set_device_source(device->plane) && error_.empty())
    error_ = "a frame in GPU memory needs the GPU encoder";
  ip.pic_ref = r0;
  ip.pic_ref2 = r1;
  ip.pic_out = out;
  // When the frame coded before an anchor is the long-term reference, both
  // references are that frame: the blocks have no choice.
  ip.refs = r0 == r1 ? 1 : 2;
  ip.ref2 = &hpic_[r1];
  ip.search2 = cfg_.ref2_search;
  if (bframe) {
    ip.ref2_scale = -j.ahead;
    ip.ref2_den = j.back;
    ip.ref2_bias = cfg_.b_ref2_bias;
    ip.comp = cfg_.b_compound;
    ip.comp_bias = cfg_.b_comp_bias;
    ip.comp_share = cfg_.b_share_passes;
  } else {
    ip.ref2_scale = (int)std::min<uint64_t>(index - gold_index_, 64);
    ip.ref2_den = j.span;
    ip.ref2_bias = cfg_.ref2_bias;
  }
  // A B frame that nothing refers to: what it decides stays in it.
  if (bframe && !j.kept && cfg_.leaf_light) {
    ip.share_passes = av1c_min(ip.share_passes, 1);
    ip.rd_decide &= ~4;  // IK_RD_REFINE
  }
  if (cfg_.ref_mvs) {
    plan_motion_field(c.fp, c.slot_hint, ip);
    data->mf_save_name[0] = ip.mf_save_name[0];
    data->mf_save_name[1] = ip.mf_save_name[1];
    SlotMotion m;
    m.inter = true;
    m.pic = out;
    for (int i = 0; i < REFS_PER_FRAME; i++) m.hint[LAST_FRAME + i] = c.slot_hint[frame_ref_slot(c.fp, i)];
    for (int i = 0; i < NUM_REF_FRAMES; i++)
      if (c.fp.refresh_frame_flags >> i & 1) slot_motion_[i] = m;
  }
  data->refs = ip.refs;
  // With inter_rd the entropy coder makes compound blocks of its own, also
  // in frames whose pixel stage makes none (both references are in the past).
  data->comp = ip.refs > 1 && (ip.comp || (ird && cfg_.inter_rd > 0 && cfg_.p_compound));
  ip.lr = lr_params(index);
  if (ip.lr.enable) {
    ip.lr_types = lr_types(cfg_);
    ip.lr_lambda = cfg_.lr_lambda;
    ip.lr_fuzz = cfg_.lr_fuzz;
  }
  data->lr.p = ip.lr;
  data->lr.layout(cfg_.width, cfg_.height);
  if (check_data_) {
    check_data_->lr.p = ip.lr;
    check_data_->lr.layout(cfg_.width, cfg_.height);
  }
  ip.hp_mv = c.fp.high_precision_mv = cfg_.hp_mv > 0 && q < cfg_.hp_mv;
  std::swap(recon_, hpic_[out]);
  if (ird && recon_.p[0].data.empty()) recon_.alloc(cfg_.width, cfg_.height);
  // inter_rd: the references as the host has them (every frame an ird frame
  // refers to is a key frame or an ird frame, whose picture came back).
  mc_ref_[0] = &hpic_[r0];
  mc_ref_[1] = &hpic_[r1];
  mc_on_ = ird && cfg_.inter_rd > 0 && !hpic_[r0].p[0].data.empty() && !hpic_[r1].p[0].data.empty();
  c.fp.motion_switchable = mc_on_ && cfg_.obmc;
  // (A stage that makes no intra blocks leaves what the frame before had there.)
  if (!ip.intra) std::fill(data->intra.begin(), data->intra.end(), (uint8_t)0);
  stage_->begin(src, hpic_[r0], stage_valid_[r0], ip, *data, cfg_.host_recon || ird ? &recon_ : nullptr);
  // A frame that is decided while it is coded is coded now, after the one before it.
  if (ird && pipelined_) settle();
  if (!pipelined_ || ird) stage_->finish(*data);
  stage_valid_[r0] = stage_valid_[out] = true;
  if (check_stage_) {
    InterData& a = *data;
    InterData& b = *check_data_;
    if (!ip.intra) std::fill(b.intra.begin(), b.intra.end(), (uint8_t)0);
    check_stage_->run(src, hpic_[r0], false, ip, b, &check_recon_);
    const char* what = nullptr;
    if (a.blk != b.blk) what = "block sizes";
    else if (a.mv != b.mv) what = "motion vectors";
    else if (a.intra != b.intra) what = "intra blocks";
    else if (ip.mf && a.mf != b.mf) what = "motion fields";
    else if (ip.refs > 1 && a.ref != b.ref) what = "references";
    else if (ip.refs > 1 && ip.comp && a.mv2 != b.mv2) what = "vectors of compound blocks";  // (the stage's)
    else if (a.filt[a.filt.size() - 1] != b.filt[b.filt.size() - 1] ||
             (inter_filt_chosen(ip) && a.filt != b.filt))
      what = "interpolation filters";
    else if (a.tx != b.tx) what = "transform sizes";
    else if (ip.any_tx_types() && !same_tx_types(a, b)) what = "transform types";
    else if (!same_residual(a, b)) what = "coefficients";
    else if (!same_picture(recon_, check_recon_)) what = "reconstruction";
    else if (a.luma_sad != b.luma_sad) what = "luma sad";
    else if (!ird && ip.cdef.bits && ip.cdef.filters() && a.cdef_idx != b.cdef_idx) what = "cdef strength sets";
    else if (!ird && ip.lr.enable && !same_lr(a.lr, b.lr)) what = "loop restoration units";
    if (what && error_.empty())
      error_ = "gpu check: " + std::string(what) + " differ from the CPU at frame " +
               std::to_string(index);
  }
  c.ms_pixel = ms_since(t0);

  if (bframe) {
    slot_coded_ = c.slot;
    if (j.kept) pic_lvl_[j.depth] = out;
  } else {
    pic_p_ = pic_a_;
    pic_a_ = out;
    slot_p_ = slot_a_;
    slot_a_ = slot_coded_ = c.slot;
    if (gold) gold_index_ = index;
    if (gold || cfg_.refs < 2) pic_gold_ = out;
  }
  if (!pipelined_ || ird) {
    psnr_src_ = orig;
    finish_frame(c, src);
    psnr_src_ = nullptr;
    std::swap(recon_, hpic_[out]);
    return;
  }
  std::swap(recon_, hpic_[out]);
  // Delayed: the frame before is entropy-coded while the GPU works on this one.
  settle();
  pending_ = c;
  pending_.valid = true;
  fill_ ^= 1;
}

// Entropy-codes a frame (and, for a key frame, decides and reconstructs it)
// and appends it to out, after a temporal delimiter when it begins a unit.
// An inter frame takes everything from inter_ and does not read src.
FrameStats Encoder::write_frame(const Frame& src, const Coded& c, bool delimiter,
                                std::vector<uint8_t>& out) {
  const bool key = c.kind == JOB_KEY;
  const uint64_t index = c.index;
  const int q = c.q;
  filter_levels(q, key, lf_level_);
  const size_t start = out.size();
  const auto t_entropy = std::chrono::steady_clock::now();
  frame_index_ = index;
  stamp_++;
  q_ = q;
  sbq_ = c.sb_q;
  hp_ = !key && c.fp.high_precision_mv;
  obmc_ = !key && c.fp.motion_switchable;
  rect_ = !key && mc_on_ && cfg_.rect > 0;
  lambda_scale_ = c.kind != JOB_B ? cfg_.p_lambda : (c.slot != SLOT_B ? cfg_.bref_lambda : cfg_.b_lambda);
  // (Whatever the host made of the frame that had this InterData before.)
  if (!key) std::fill(inter_->part.begin(), inter_->part.end(), (uint8_t)0);
  if (!key) std::fill(inter_->mask.begin(), inter_->mask.end(), (uint8_t)0);
  if (obmc_) std::fill(inter_->obmc.begin(), inter_->obmc.end(), (uint8_t)0);
  if (key) have_saved_cdfs_ = false;
  FrameParams fp = c.fp;
  fp.key = key;
  fp.reference_select = !key && inter_->comp;
  if (cfg_.cdf_update && have_saved_cdfs_) {
    // The name of a reference that is in the slot of the frame coded before.
    if (c.cdf_slot == fp.ref_slot) {
      fp.primary_ref_frame = 0;  // LAST_FRAME
    } else if (c.cdf_slot == fp.gold_slot) {
      fp.primary_ref_frame = GOLDEN_FRAME - LAST_FRAME;
    } else {
      fp.last2_slot = c.cdf_slot;
      fp.primary_ref_frame = LAST2_FRAME - LAST_FRAME;
    }
  }
  memset(sign_bias_, 0, sizeof(sign_bias_));
  skip_mode_ = false;
  use_mf_ = !key && fp.use_ref_frame_mvs;
  if (!key && fp.order_hint_bits > 0) {
    for (int i = 0; i < REFS_PER_FRAME; i++) {
      fp.hints[i] = c.slot_hint[frame_ref_slot(fp, i)];
      sign_bias_[LAST_FRAME + i] = relative_dist(fp.order_hint_bits, fp.hints[i], fp.order_hint) > 0;
    }
    // Skip mode blocks are those of the two references the blocks choose from.
    int frames[2];
    fp.skip_mode_present = skip_mode_ = cfg_.skip_mode && skip_mode_frames(fp, frames) &&
                                        frames[0] == LAST_FRAME && frames[1] == GOLDEN_FRAME;
  }
  const TileLayout& tl = key ? key_tiles_ : tiles_;
  const int num_tiles = tl.cols * tl.rows;
  std::vector<std::unique_ptr<TileEncoder>> tiles;
  for (int tr = 0; tr < tl.rows; tr++)
    for (int tc = 0; tc < tl.cols; tc++) {
      tiles.emplace_back(new TileEncoder(*this, src, tl.row_start[tr], tl.row_start[tr + 1],
                                         tl.col_start[tc], tl.col_start[tc + 1]));
      tiles.back()->inter = !key;
    }
  // Loop restoration: a key frame chooses its units once it is reconstructed.
  const bool lr_on = cfg_.restoration || cfg_.lr_fuzz;
  for (auto& t : tiles) {
    t->lr = lr_on ? (key ? &key_lr_ : &inter_->lr) : nullptr;
    t->lr_record = lr_on && key;
    t->ird = c.ird;
  }
  if (cfg_.trace)
    for (auto& t : tiles) t->ec.set_trace(cfg_.trace);
  EntropyProbe probe;
  if (getenv("AV1C_ENTROPY") && num_tiles == 1) {
    probe.coef_begin = (const uint16_t*)&tiles[0]->cdf.txb_skip;
    probe.coef_end = (const uint16_t*)(&tiles[0]->cdf + 1);
    tiles[0]->ec.set_probe(EntropyProbe::hook, &probe);
  }
  if (c.ird) {
    // The decisions first: a superblock goes to a thread once the one to
    // its left and the one above it and to its right are decided, so the
    // result is that of deciding them in order, whatever the number of
    // threads. (Deciding a superblock before those it predicts from, with
    // what the pixel stage made of them, costs about 1% of the bitrate.)
    struct Sb {
      TileEncoder* tile;
      int tile_index, r, c, need;
    };
    std::vector<Sb> sbs;
    std::vector<int> first(num_tiles + 1, 0);
    const int lag = 1;  // superblocks to the right, of the row above
    for (int ti = 0; ti < num_tiles; ti++) {
      TileEncoder* t = tiles[ti].get();
      t->ird_stride = ((t->mi_col_end - t->mi_col_start) + 15) & ~15;
      t->ird_sbw = t->ird_stride >> 4;
      const int sbh = ((t->mi_row_end - t->mi_row_start) + 15) >> 4;
      const size_t units = (size_t)t->ird_stride * sbh * 16;
      t->ird_bl.assign(units, 0);
      t->ird_kind.assign(units, 0);
      t->ird_choice.assign(units, TileEncoder::KeyChoice{});
      t->ird_bottom.assign(t->ird_bottom_at(sbh, 0, 0), 0);
      t->ird_side.assign((size_t)t->ird_sbw * sbh, TileEncoder::IrdSide{});
      first[ti] = (int)sbs.size();
      for (int row = 0; row < sbh; row++)
        for (int col = 0; col < t->ird_sbw; col++)
          sbs.push_back(Sb{t, ti, t->mi_row_start + row * 16, t->mi_col_start + col * 16, (col > 0) + (row > 0)});
    }
    first[num_tiles] = (int)sbs.size();
    std::mutex m;
    std::condition_variable cv;
    std::vector<int> ready;
    std::vector<std::vector<std::unique_ptr<TileEncoder>>> idle(num_tiles);
    int left = (int)sbs.size();
    for (int i = (int)sbs.size() - 1; i >= 0; i--)
      if (!sbs[i].need) ready.push_back(i);
    parallel_for(pool_.get(), av1c_min((int)sbs.size(), av1c_max(cfg_.threads, 1)), cfg_.threads, [&](int) {
      std::unique_lock<std::mutex> lock(m);
      while (left > 0) {
        if (ready.empty()) {
          cv.wait(lock);
          continue;
        }
        const int i = ready.back();
        ready.pop_back();
        const Sb b = sbs[i];
        std::unique_ptr<TileEncoder> coder;
        if (!idle[b.tile_index].empty()) {
          coder = std::move(idle[b.tile_index].back());
          idle[b.tile_index].pop_back();
        }
        lock.unlock();
        if (!coder) {
          coder.reset(new TileEncoder(*this, src, b.tile->mi_row_start, b.tile->mi_row_end, b.tile->mi_col_start,
                                      b.tile->mi_col_end));
          coder->inter = true;
          coder->ird = true;
          coder->lr = b.tile->lr;
          coder->ird_decide_start();
        }
        coder->ird_decide_sb(b.r, b.c, *b.tile);
        lock.lock();
        idle[b.tile_index].push_back(std::move(coder));
        left--;
        // Those it was the last thing in the way of: the one to its right,
        // and in the row below the one `lag` to its left (the last
        // superblock of a row stands for those beyond it).
        const int w = b.tile->ird_sbw, at = i - first[b.tile_index], row = at / w, col = at % w;
        const int rows = (first[b.tile_index + 1] - first[b.tile_index]) / w;
        int woke = 0;
        auto done = [&](int rr, int cc) {
          if (--sbs[first[b.tile_index] + rr * w + cc].need == 0) {
            ready.push_back(first[b.tile_index] + rr * w + cc);
            woke++;
          }
        };
        if (col + 1 < w) done(row, col + 1);
        if (row + 1 < rows) {
          if (col - lag >= 0) done(row + 1, col - lag);
          if (col == w - 1)
            for (int cc = av1c_max(w - lag, 0); cc < w; cc++) done(row + 1, cc);
        }
        if (woke > 1 || left == 0) cv.notify_all();
        else if (woke == 1 && !ready.empty()) cv.notify_one();
      }
    });
    // What the rows left in the block info is not what the tiles have coded.
    stamp_++;
  }
  parallel_for(pool_.get(), num_tiles, cfg_.trace ? 1 : cfg_.threads, [&](int i) { tiles[i]->run(); });
  if (probe.coef_begin) probe.report((int)index);
  if (c.ird) {
    // The blocks are final: the loop filters, then the tiles with what those
    // decided. The filters get the blocks as the tiles have coded them.
    {
      InterData& d = *inter_;
      parallel_for(pool_.get(), d.h8, cfg_.threads, [&](int uy) {
        for (int ux = 0; ux < d.w8; ux++) {
          const size_t u = (size_t)uy * d.w8 + ux, m = (size_t)(uy * 2) * mi_stride_ + ux * 2;
          d.lf_tx[u] = lf_sizes(mi_tx_[m], mi_txh_[m]);
          d.lf_ctx[u] = lf_sizes(av1c_min(mi_bl_[m] - 1, 5), av1c_min(mi_bh_[m] - 1, 5));
          d.cdef_skip[u] = mi_skip_[m] != 0;
          // Motion field motion vector storage process: the vector into a
          // frame shown before this one, that into the second reference
          // first, when no component is beyond REFMVS_LIMIT.
          int name = 0, row = 0, col = 0;
          if (mi_ref_[m] > INTRA_FRAME) {
            const bool pair = mi_ref2_[m] > INTRA_FRAME;
            for (int list = 0; list < (pair ? 2 : 1); list++) {
              const int idx = pair ? list : (mi_ref_[m] == GOLDEN_FRAME ? 1 : 0);
              const int16_t* v = (list ? mi_mv2_.data() : mi_mv_.data()) + m * 2;
              if (d.mf_save_name[idx] && av1c_abs(v[0]) <= 4095 && av1c_abs(v[1]) <= 4095)
                name = d.mf_save_name[idx], row = v[0], col = v[1];
            }
          }
          d.mf_ref[u] = (uint8_t)name;
          d.mf_mv[u * 2] = (int16_t)row;
          d.mf_mv[u * 2 + 1] = (int16_t)col;
        }
      });
    }
    if (cfg_.lf_search) {
      search_filter_levels(src, inter_->lf_tx.data(), inter_->lf_ctx.data(), lf_level_);
      stage_->set_lf_levels(lf_level_);
      if (check_stage_) check_stage_->set_lf_levels(lf_level_);
    }
    if (check_stage_) check_recon_ = recon_;
    stage_->resume(*inter_, &recon_, cfg_.host_recon || cfg_.inter_rd > 0);
    if (check_stage_) {
      InterData& a = *inter_;
      InterData& b = *check_data_;
      b.lf_tx = a.lf_tx;
      b.lf_ctx = a.lf_ctx;
      b.cdef_skip = a.cdef_skip;
      b.mf_ref = a.mf_ref;
      b.mf_mv = a.mf_mv;
      check_stage_->resume(b, &check_recon_, true);
      const CdefParams cp = cdef_params(q, false);
      const char* what = nullptr;
      if (cp.bits && cp.filters() && a.cdef_idx != b.cdef_idx) what = "cdef strength sets";
      else if (lr_on && !same_lr(a.lr, b.lr)) what = "loop restoration units";
      else if (!same_picture(recon_, check_recon_)) what = "reconstruction";
      if (what && error_.empty())
        error_ = "gpu check: " + std::string(what) + " differ from the CPU at frame " + std::to_string(index);
    }
    parallel_for(pool_.get(), num_tiles, cfg_.trace ? 1 : cfg_.threads, [&](int i) { tiles[i]->ird_replay(); });
  }
  if (key) deblock_key_frame(src);
  if (key) cdef_key_frame(cdef_params(q, true));
  if (key && lr_on) {
    lr_key_frame(src, q, index, cdef_params(q, true).filters());
    parallel_for(pool_.get(), num_tiles, cfg_.trace ? 1 : cfg_.threads, [&](int i) { tiles[i]->lr_replay(); });
  }

  // Temporal unit: temporal delimiter, sequence header (key frames), frame.
  if (delimiter) append_obu(out, OBU_TEMPORAL_DELIMITER, nullptr, 0);
  if (key) {
    SequenceParams sp;
    sp.width = cfg_.width;
    sp.height = cfg_.height;
    sp.level_idx = seq_level_for(cfg_.width, cfg_.height, (double)cfg_.fps_num / cfg_.fps_den);
    sp.full_range = cfg_.full_range;
    sp.enable_cdef = cfg_.cdef;
    sp.order_hint_bits = cfg_.order_hint ? kOrderHintBits : 0;
    sp.enable_ref_frame_mvs = cfg_.ref_mvs;
    sp.enable_restoration = lr_on;
    sp.enable_masked_compound = cfg_.masked_comp > 0;
    sp.enable_filter_intra = cfg_.filter_intra > 0;
    sp.enable_intra_edge_filter = cfg_.intra_edge > 0;
    const std::vector<uint8_t> seq = write_sequence_header(sp);
    append_obu(out, OBU_SEQUENCE_HEADER, seq.data(), seq.size());
  }

  BitWriter bw;
  fp.tx_mode_select = !key;
  if (!key) fp.interp_filter = inter_->filt[inter_->filt.size() - 1];
  fp.base_q_idx = q;
  fp.reduced_tx_set = reduced_tx_set();
  fp.delta_q_res_log2 = c.sb_q ? cfg_.sb_q_res_log2 : -1;
  for (int i = 0; i < 4; i++) fp.lf_level[i] = lf_level_[i];
  fp.cdef = cdef_params(q, key);
  if (lr_on) fp.lr = key ? key_lr_.p : inter_->lr.p;
  if (cfg_.cdf_update) {
    // The frame after this one starts from the CDFs of the largest tile.
    int largest = 0;
    for (int i = 1; i < num_tiles; i++)
      if (tiles[i]->ec.bytes().size() > tiles[largest]->ec.bytes().size()) largest = i;
    fp.context_update_tile_id = largest;
    *saved_cdfs_ = tiles[largest]->cdf;
    have_saved_cdfs_ = true;
  }
  write_frame_header(bw, fp, tl, mi_cols_, mi_rows_);
  bw.byte_align();
  if (num_tiles > 1) {
    bw.put(0, 1);  // tile_start_and_end_present_flag
    bw.byte_align();
  }
  std::vector<uint8_t> payload = bw.bytes();
  for (int i = 0; i < num_tiles; i++) {
    const std::vector<uint8_t>& data = tiles[i]->ec.bytes();
    if (i != num_tiles - 1) {
      const uint32_t sz = (uint32_t)data.size() - 1;
      for (int b = 0; b < tl.size_bytes; b++) payload.push_back((uint8_t)(sz >> (8 * b)));
    }
    payload.insert(payload.end(), data.begin(), data.end());
  }
  append_obu(out, OBU_FRAME, payload.data(), payload.size());

  FrameStats st;
  for (auto& t : tiles) {
    st.bits_mode += t->stats.bits_mode;
    st.bits_mv += t->stats.bits_mv;
    st.bits_coef += t->stats.bits_coef;
    st.skips += t->stats.skips;
    st.intra += t->stats.intra;
    st.intra_bits += t->stats.intra_bits;
    st.intra_area += t->stats.intra_area;
    st.ref2 += t->stats.ref2;
    st.comp += t->stats.comp;
    st.skip_modes += t->stats.skip_modes;
    for (int i = 0; i < 3; i++) {
      st.bits_plane[i] += t->stats.bits_plane[i];
      st.nonzero[i] += t->stats.nonzero[i];
    }
    for (int i = 0; i < 4; i++) {
      st.blocks[i] += t->stats.blocks[i];
      st.tx[i] += t->stats.tx[i];
      st.modes[i] += t->stats.modes[i];
    }
  }
  if (!key) st.pred_mad = (double)inter_->luma_sad / ((double)cfg_.width * cfg_.height);
  st.bytes = out.size() - start;
  st.ms_entropy = ms_since(t_entropy);
  st.key = key;
  st.q = q;
  st.gold = c.gold;
  rate_update(key, c.rate_q, st.bytes, c.group_last);
  if (key || cfg_.host_recon) {
    const Frame& shown = psnr_src_ ? *psnr_src_ : src;  // tf: the frame before filtering
    st.psnr_y = plane_psnr(shown.p[0], recon_.p[0]);
    st.psnr_u = plane_psnr(shown.p[1], recon_.p[1]);
    st.psnr_v = plane_psnr(shown.p[2], recon_.p[2]);
    // Samples outside the picture repeat its edge when the frame is used as a
    // reference.
    recon_.extend_edges();
  }
  return st;
}

}  // namespace av1c