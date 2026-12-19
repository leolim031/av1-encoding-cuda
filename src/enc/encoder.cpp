#include "encoder.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <thread>
#include <unordered_map>

#include "../av1/cdf.h"
#include "../av1/entropy.h"
#include "../av1/intra.h"
#include "../av1/quant.h"
#include "../av1/txfm.h"
#include "common.h"
#include "inter_cpu.h"
#include "inter_kernels.h"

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
  int angle;  // AngleDeltaY / AngleDeltaUV
};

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
  uint8_t mag[32 * 32];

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

  void run() {
    const int q = e.q_;
    dcq = dc_q(q);
    acq = ac_q(q);
    lambda_sad = acq * 0.0375f;
    if (inter && e.have_saved_cdfs_) {
      cdf = *e.saved_cdfs_;
      cdf.start_from_saved();
    } else {
      cdf.init(q);
    }
    ec.reset();
    for (int p = 0; p < 3; p++) {
      above_level[p].assign(e.mi_cols_ + 32, 0);
      above_dc[p].assign(e.mi_cols_ + 32, 0);
      left_level[p].assign(e.mi_rows_ + 32, 0);
      left_dc[p].assign(e.mi_rows_ + 32, 0);
    }
    for (int r = mi_row_start; r < mi_row_end; r += 16) {
      for (int p = 0; p < 3; p++) {
        std::fill(left_level[p].begin(), left_level[p].end(), (uint8_t)0);
        std::fill(left_dc[p].begin(), left_dc[p].end(), (uint8_t)0);
      }
      for (int c = mi_col_start; c < mi_col_end; c += 16) {
        clear_block_decoded(r, c);
        encode_partition(r, c, 6);
      }
    }
    ec.finish();
  }

  // ---- partition -----------------------------------------------------------

  bool decide_split(int r, int c, int bl) {
    const EncoderConfig& cfg = e.cfg_;
    if (inter) return e.inter_->blk[(size_t)(r >> 1) * e.inter_->w8 + (c >> 1)] < bl;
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

  void encode_partition(int r, int c, int bl) {
    if (r >= e.mi_rows_ || c >= e.mi_cols_) return;
    const int half = (1 << (bl - 2)) >> 1;
    const bool has_rows = (r + half) < e.mi_rows_;
    const bool has_cols = (c + half) < e.mi_cols_;
    const bool avail_u = is_inside(r - 1, c), avail_l = is_inside(r, c - 1);
    const int bsl = bl - 2;
    const int above = avail_u && (mi(e.mi_bl_, r - 1, c) - 2 < bsl);
    const int left = avail_l && (mi(e.mi_bl_, r, c - 1) - 2 < bsl);
    const int ctx = left * 2 + above;
    uint16_t* pc;
    int nsym = 10;
    switch (bsl) {
      case 1: pc = cdf.partition_w8[ctx]; nsym = 4; break;
      case 2: pc = cdf.partition_w16[ctx]; break;
      case 3: pc = cdf.partition_w32[ctx]; break;
      default: pc = cdf.partition_w64[ctx]; break;
    }
    auto prob = [&](int x) { return (int)pc[x - 1] - (int)pc[x]; };
    bool split;
    if (bl == 3) {
      split = false;
      ec.symbol(PARTITION_NONE, pc, nsym);
    } else if (has_rows && has_cols) {
      split = decide_split(r, c, bl);
      ec.symbol(split ? PARTITION_SPLIT : PARTITION_NONE, pc, nsym);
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
    if (!split) {
      if (inter) encode_inter_block(r, c, bl);
      else encode_block(r, c, bl);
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
  }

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
    intra_predict(m.mode, m.angle, n, n, have_left, have_above, edges[plane].above + 16,
                  edges[plane].left + 16, dst, rec.stride);
    {
      const int sub_r = (r & 15) >> ss, sub_c = (c & 15) >> ss, step = N >> 2;
      for (int i = 0; i < step; i++)
        for (int j = 0; j < step; j++) decoded(plane, sub_r + i, sub_c + j) = 1;
    }
    const uint8_t* s = sp.row(y) + x;
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++)
        resid[i * N + j] = (int16_t)(s[i * sp.stride + j] - dst[i * rec.stride + j]);
    av1c_fwd_txfm2d(resid, coef, tmp, n, tx_type);
    const int tw = N > 32 ? 32 : N;
    const int shift = dq_shift_for(n);
    const int round_q8 = 96;
    lv[0] = av1c_quantize(coef[0], dcq, shift, round_q8);
    for (int k = 1; k < tw * tw; k++) lv[k] = av1c_quantize(coef[k], acq, shift, round_q8);
    const uint16_t* scan = scan_tables().get(n);
    int eob = tw * tw;
    while (eob > 0 && lv[scan[eob - 1]] == 0) eob--;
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
  IntraChoice search_mode(bool chroma, int r, int c, int n, bool have_left, bool have_above,
                          const uint16_t* mode_icdf) {
    const EncoderConfig& cfg = e.cfg_;
    if (cfg.fuzz_seed) {
      const uint32_t h = fuzz(r, c, chroma ? 101 : 100);
      IntraChoice m{(int)(h % 13), 0};
      if (is_directional_mode(m.mode)) m.angle = (int)((h >> 8) % 7) - 3;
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
    auto eval = [&](int mode, int angle) {
      uint32_t sad = 0;
      for (int p = p0; p <= p1; p++) {
        intra_predict(mode, angle, n, n, have_left, have_above, edges[p].above + 16,
                      edges[p].left + 16, pred, 64);
        const Plane& sp = src.p[p];
        for (int i = 0; i < N; i++) {
          const uint8_t* s = sp.row(y + i) + x;
          const uint8_t* q = pred + i * 64;
          for (int j = 0; j < N; j++) sad += (uint32_t)av1c_abs(s[j] - q[j]);
        }
      }
      float bits = symbol_bits(mode_icdf, mode);
      if (is_directional_mode(mode)) bits += symbol_bits(cdf.angle_delta[mode - V_PRED], angle + MAX_ANGLE_DELTA);
      const float cost = sad + lambda_sad * bits;
      if (cost < best_cost) {
        best_cost = cost;
        best = IntraChoice{mode, angle};
      }
      return cost;
    };
    static const uint8_t nondir[] = {DC_PRED, PAETH_PRED, SMOOTH_PRED, SMOOTH_V_PRED, SMOOTH_H_PRED};
    for (int mode : nondir) eval(mode, 0);
    if (cfg.intra_modes == 1) {
      eval(V_PRED, 0);
      eval(H_PRED, 0);
      return best;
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
    return best;
  }

  // ---- block ---------------------------------------------------------------

  void encode_block(int r, int c, int bl) {
    const int x = c * 4, y = r * 4, n4 = 1 << (bl - 2);
    const bool avail_u = is_inside(r - 1, c), avail_l = is_inside(r, c - 1);
    const int above_mode = intra_mode_ctx(avail_u ? mi(e.mi_ymode_, r - 1, c) : DC_PRED);
    const int left_mode = intra_mode_ctx(avail_l ? mi(e.mi_ymode_, r, c - 1) : DC_PRED);
    uint16_t* ymode_cdf = cdf.intra_frame_y_mode[above_mode][left_mode];

    const IntraChoice ym = search_mode(false, r, c, bl, avail_l, avail_u, ymode_cdf);
    const int ymode = ym.mode;
    int ytx = DCT_DCT;
    if (bl <= 4) {
      static const uint8_t types[4] = {DCT_DCT, ADST_DCT, DCT_ADST, ADST_ADST};
      if (e.cfg_.fuzz_seed) ytx = types[fuzz(r, c, 102) & 3];
      else if (e.cfg_.adst) ytx = mode_to_txfm(ymode);
    }
    int eob[3];
    eob[0] = code_tb(0, r, c, bl, ym, ytx, avail_l, avail_u, levels[0]);

    const int cn = bl - 1;
    uint16_t* uv_cdf = bl <= 5 ? cdf.uv_mode_cfl_allowed[ymode] : cdf.uv_mode_cfl_not_allowed[ymode];
    const IntraChoice uvm = search_mode(true, r, c, cn, avail_l, avail_u, uv_cdf);
    const int uvmode = uvm.mode;
    // The chroma transform type is implied by the chroma mode (compute_tx_type).
    const int uvtx = cn >= 5 ? DCT_DCT : mode_to_txfm(uvmode);
    eob[1] = code_tb(1, r, c, cn, uvm, uvtx, avail_l, avail_u, levels[1]);
    eob[2] = code_tb(2, r, c, cn, uvm, uvtx, avail_l, avail_u, levels[2]);
    const int skip = !(eob[0] | eob[1] | eob[2]);

    int skip_ctx = 0;
    if (avail_u) skip_ctx += mi(e.mi_skip_, r - 1, c);
    if (avail_l) skip_ctx += mi(e.mi_skip_, r, c - 1);
    ec.symbol(skip, cdf.skip[skip_ctx], 2);
    ec.symbol(ymode, ymode_cdf, 13);
    if (is_directional_mode(ymode))
      ec.symbol(ym.angle + MAX_ANGLE_DELTA, cdf.angle_delta[ymode - V_PRED], 7);
    ec.symbol(uvmode, uv_cdf, bl <= 5 ? 14 : 13);
    if (is_directional_mode(uvmode))
      ec.symbol(uvm.angle + MAX_ANGLE_DELTA, cdf.angle_delta[uvmode - V_PRED], 7);

    if (skip) {
      reset_block_context(r, c, n4);
    } else {
      write_coeffs(0, x, y, bl, bl, ytx, ymode, false, levels[0], eob[0]);
      write_coeffs(1, x >> 1, y >> 1, cn, cn, uvtx, ymode, false, levels[1], eob[1]);
      write_coeffs(2, x >> 1, y >> 1, cn, cn, uvtx, ymode, false, levels[2], eob[2]);
    }

    for (int i = 0; i < n4; i++) {
      memset(&mi(e.mi_bl_, r + i, c), bl, n4);
      memset(&mi(e.mi_ymode_, r + i, c), ymode, n4);
      memset(&mi(e.mi_skip_, r + i, c), skip, n4);
    }
  }

  void reset_block_context(int r, int c, int n4) {
    for (int p = 0; p < 3; p++) {
      const int ss = p > 0;
      for (int i = c >> ss; i < ((c + n4) >> ss); i++) above_level[p][i] = above_dc[p][i] = 0;
      for (int i = r >> ss; i < ((r + n4) >> ss); i++) left_level[p][i] = left_dc[p][i] = 0;
    }
  }

  // ---- inter blocks --------------------------------------------------------

  int16_t* mi_mv(int r, int c) { return &e.mi_mv_[((size_t)r * e.mi_stride_ + c) * 2]; }

  // Add reference motion vector process for a block that uses LAST_FRAME only.
  void add_ref_mv(int mr, int mc, int weight, MvStack& s, int& found, int& new_count) {
    if (mi(e.mi_ref_, mr, mc) != LAST_FRAME) return;
    int cand[2] = {mi_mv(mr, mc)[0], mi_mv(mr, mc)[1]};
    for (int i = 0; i < 2; i++)  // lower precision process, quarter sample
      if (cand[i] & 1) cand[i] += cand[i] > 0 ? -1 : 1;
    if (mi(e.mi_ymode_, mr, mc) == NEWMV) new_count++;
    found = 1;
    for (int i = 0; i < s.num; i++)
      if (s.mv[i][0] == cand[0] && s.mv[i][1] == cand[1]) {
        s.weight[i] += weight;
        return;
      }
    if (s.num < MAX_REF_MV_STACK_SIZE) {
      s.mv[s.num][0] = (int16_t)cand[0];
      s.mv[s.num][1] = (int16_t)cand[1];
      s.weight[s.num] = weight;
      s.num++;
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
      int len = av1c_min(bh4, 1 << (mi(e.mi_bl_, mr, mc) - 2));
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

  static void sort_stack(MvStack& s, int start, int end) {
    while (end > start) {
      int new_end = start;
      for (int i = start + 1; i < end; i++)
        if (s.weight[i - 1] < s.weight[i]) {
          std::swap(s.weight[i - 1], s.weight[i]);
          std::swap(s.mv[i - 1][0], s.mv[i][0]);
          std::swap(s.mv[i - 1][1], s.mv[i][1]);
          new_end = i;
        }
      end = new_end;
    }
  }

  // Find MV stack process for a single-reference LAST_FRAME block without
  // global motion and without temporal candidates.
  void find_mv_stack(int r, int c, int bl, MvStack& s) {
    const int b4 = 1 << (bl - 2);
    s.num = 0;
    int new_count = 0, found = 0;
    scan_row(r, c, b4, -1, s, found, new_count);
    int found_above = found;
    found = 0;
    scan_col(r, c, b4, -1, s, found, new_count);
    int found_left = found;
    found = 0;
    if (b4 <= 16) scan_point(r, c, -1, b4, s, found, new_count);
    if (found) found_above = 1;
    const int close_matches = found_above + found_left;
    const int num_nearest = s.num, num_new = new_count;
    for (int i = 0; i < num_nearest; i++) s.weight[i] += REF_CAT_LEVEL;
    s.zero_ctx = 0;
    scan_point(r, c, -1, -1, s, found, new_count);
    if (found) found_above = 1;
    found = 0;
    scan_row(r, c, b4, -3, s, found, new_count);
    if (found) found_above = 1;
    found = 0;
    scan_col(r, c, b4, -3, s, found, new_count);
    if (found) found_left = 1;
    found = 0;
    if (b4 > 1) scan_row(r, c, b4, -5, s, found, new_count);
    if (found) found_above = 1;
    found = 0;
    if (b4 > 1) scan_col(r, c, b4, -5, s, found, new_count);
    if (found) found_left = 1;
    const int total_matches = found_above + found_left;
    sort_stack(s, 0, num_nearest);
    sort_stack(s, num_nearest, s.num);

    if (s.num < 2) {  // extra search process
      const int w4 = av1c_min(av1c_min(16, b4), e.mi_cols_ - c);
      const int h4 = av1c_min(av1c_min(16, b4), e.mi_rows_ - r);
      const int num4 = av1c_min(w4, h4);
      for (int pass = 0; pass < 2; pass++) {
        int idx = 0;
        while (idx < num4 && s.num < 2) {
          const int mr = pass == 0 ? r - 1 : r + idx, mc = pass == 0 ? c + idx : c - 1;
          if (!is_inside(mr, mc)) break;
          if (mi(e.mi_ref_, mr, mc) > INTRA_FRAME) {
            const int16_t* m = mi_mv(mr, mc);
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
          idx += 1 << (mi(e.mi_bl_, mr, mc) - 2);
        }
      }
      for (int i = s.num; i < 2; i++) s.mv[i][0] = s.mv[i][1] = 0;  // GlobalMvs[0]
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
    const int border = MV_BORDER + (4 * b4) * 8;
    const int top = -(r * 4 * 8), bottom = (e.mi_rows_ - b4 - r) * 4 * 8;
    const int left = -(c * 4 * 8), right = (e.mi_cols_ - b4 - c) * 4 * 8;
    for (int i = 0; i < s.num; i++) {
      s.mv[i][0] = (int16_t)av1c_clamp(s.mv[i][0], top - border, bottom + border);
      s.mv[i][1] = (int16_t)av1c_clamp(s.mv[i][1], left - border, right + border);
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
    } else {
      const int rem = o - (2 << (cls + 2));
      for (int i = 0; i < cls; i++) ec.symbol((rem >> (3 + i)) & 1, cdf.mv_bit[comp][i], 2);
      ec.symbol((rem >> 1) & 3, cdf.mv_fr[comp], 4);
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
      const int left_h = left_edge && !avail_l ? 64 : 1 << mi(e.mi_tx_, r, c - 1);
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
      for (int i = 0; i < n4; i++) memset(&mi(e.mi_tx_, r + i, c), n, n4);
    }
  }

  // Writes the mode info and residual of an inter block whose motion vector
  // and quantized coefficients were produced by the pixel stages.
  void encode_inter_block(int r, int c, int bl) {
    const InterData& d = *e.inter_;
    const size_t unit = (size_t)(r >> 1) * d.w8 + (c >> 1);
    const int n4 = 1 << (bl - 2);
    const int16_t mv[2] = {d.mv[unit * 2], d.mv[unit * 2 + 1]};
    const int tx = d.tx[unit];
    int any = d.eob[1][unit] | d.eob[2][unit];
    for_each_tb(r, c, bl, tx, [&](int tr, int tc) { any |= d.eob[0][(size_t)(tr >> 1) * d.w8 + (tc >> 1)]; });
    const int skip = !any;
    const bool avail_u = is_inside(r - 1, c), avail_l = is_inside(r, c - 1);
    const int above_ref = avail_u ? mi(e.mi_ref_, r - 1, c) : INTRA_FRAME;
    const int left_ref = avail_l ? mi(e.mi_ref_, r, c - 1) : INTRA_FRAME;
    const bool above_intra = above_ref <= INTRA_FRAME, left_intra = left_ref <= INTRA_FRAME;

    const size_t bits0 = ec.bits_used();
    int skip_ctx = 0;
    if (avail_u) skip_ctx += mi(e.mi_skip_, r - 1, c);
    if (avail_l) skip_ctx += mi(e.mi_skip_, r, c - 1);
    ec.symbol(skip, cdf.skip[skip_ctx], 2);

    int inter_ctx = 0;
    if (avail_u && avail_l) inter_ctx = (left_intra && above_intra) ? 3 : (left_intra || above_intra);
    else if (avail_u || avail_l) inter_ctx = 2 * (avail_u ? above_intra : left_intra);
    ec.symbol(1, cdf.is_inter[inter_ctx], 2);

    // read_ref_frames: LAST_FRAME is single_ref_p1 = 0, p3 = 0, p4 = 0.
    auto count = [&](int lo, int hi) {
      return (avail_u && above_ref >= lo && above_ref <= hi) +
             (avail_l && left_ref >= lo && left_ref <= hi);
    };
    auto count_ctx = [](int a, int b) { return a < b ? 0 : (a == b ? 1 : 2); };
    ec.symbol(0, cdf.single_ref[count_ctx(count(LAST_FRAME, GOLDEN_FRAME),
                                          count(BWDREF_FRAME, ALTREF_FRAME))][0], 2);
    ec.symbol(0, cdf.single_ref[count_ctx(count(LAST_FRAME, LAST2_FRAME),
                                          count(LAST3_FRAME, GOLDEN_FRAME))][2], 2);
    ec.symbol(0, cdf.single_ref[count_ctx(count(LAST_FRAME, LAST_FRAME),
                                          count(LAST2_FRAME, LAST2_FRAME))][3], 2);

    MvStack st;
    find_mv_stack(r, c, bl, st);
    auto same = [&](int i) { return st.mv[i][0] == mv[0] && st.mv[i][1] == mv[1]; };
    int mode = NEWMV, ref_mv_idx = 0;
    if (same(0)) {
      mode = NEARESTMV;
    } else if (same(1) || (st.num > 2 && same(2)) || (st.num > 3 && same(3))) {
      mode = NEARMV;
      ref_mv_idx = same(1) ? 1 : ((st.num > 2 && same(2)) ? 2 : 3);
    } else if (mv[0] == 0 && mv[1] == 0) {
      mode = GLOBALMV;
    } else {
      int best = 1 << 30;
      for (int i = 0; i < av1c_min(av1c_max(st.num, 1), 3); i++) {
        const int bits = ik_mv_bits(mv[0] - st.mv[i][0]) + ik_mv_bits(mv[1] - st.mv[i][1]) + i;
        if (bits < best) {
          best = bits;
          ref_mv_idx = i;
        }
      }
    }
    ec.symbol(mode != NEWMV, cdf.new_mv[st.new_ctx], 2);
    if (mode != NEWMV) {
      ec.symbol(mode != GLOBALMV, cdf.zero_mv[st.zero_ctx], 2);
      if (mode != GLOBALMV) ec.symbol(mode != NEARESTMV, cdf.ref_mv[st.ref_ctx], 2);
    }
    if (mode == NEWMV || mode == NEARMV) {
      const int first = mode == NEWMV ? 0 : 1;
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
    if (mode == NEWMV) {
      const int16_t* pred = st.mv[st.num <= 1 ? 0 : ref_mv_idx];
      const int d0 = mv[0] - pred[0], d1 = mv[1] - pred[1];
      dump_d0 = d0;
      dump_d1 = d1;
      ec.symbol((d1 != 0) | ((d0 != 0) << 1), cdf.mv_joint, 4);
      if (d0) write_mv_component(0, d0);
      if (d1) write_mv_component(1, d1);
    }
    const size_t bits2 = ec.bits_used();

    // read_block_tx_size: skipped blocks use the largest transform.
    if (skip) {
      for (int i = 0; i < n4; i++) memset(&mi(e.mi_tx_, r + i, c), bl, n4);
    } else {
      write_var_tx(r, c, bl, 0, tx, bl, avail_u, avail_l);
    }
    const size_t bits3 = ec.bits_used();

    if (skip) {
      reset_block_context(r, c, n4);
    } else {
      // One transform block: its levels are in plane layout in d.coef.
      auto code = [&](int p, int px, int py, int n, int plane_bl, int eob) {
        const int tw = av1c_min(1 << n, 32);
        const int16_t* in = d.coef[p].data() + (size_t)py * d.coef_stride[p] + px;
        if (eob)
          for (int i = 0; i < tw; i++)
            for (int j = 0; j < tw; j++) levels[p][i * tw + j] = in[i * d.coef_stride[p] + j];
        const size_t before = ec.bits_used();
        write_coeffs(p, px, py, n, plane_bl, DCT_DCT, DC_PRED, true, levels[p], eob);
        stats.bits_plane[p] += ec.bits_used() - before;
        if (eob)
          for (int k = 0; k < tw * tw; k++) stats.nonzero[p] += levels[p][k] != 0;
      };
      for_each_tb(r, c, bl, tx, [&](int tr, int tc) {
        code(0, tc * 4, tr * 4, tx, bl, d.eob[0][(size_t)(tr >> 1) * d.w8 + (tc >> 1)]);
      });
      code(1, c * 2, r * 2, bl - 1, bl - 1, d.eob[1][unit]);
      code(2, c * 2, r * 2, bl - 1, bl - 1, d.eob[2][unit]);
    }
    if (e.dump_) {
      // Luma squared error of the block's visible samples (needs host_recon).
      uint64_t sse = 0;
      int px = 0;
      const Plane& sy = src.p[0];
      const Plane& ry = e.recon_.p[0];
      for (int y = r * 4; y < av1c_min(r * 4 + (1 << bl), sy.height); y++)
        for (int x = c * 4; x < av1c_min(c * 4 + (1 << bl), sy.width); x++, px++) {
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
    stats.tx[tx - 3]++;
    stats.blocks[bl - 3]++;
    stats.skips += skip;
    stats.modes[mode - NEARESTMV]++;

    for (int i = 0; i < n4; i++) {
      memset(&mi(e.mi_bl_, r + i, c), bl, n4);
      memset(&mi(e.mi_ymode_, r + i, c), mode, n4);
      memset(&mi(e.mi_skip_, r + i, c), skip, n4);
      memset(&mi(e.mi_ref_, r + i, c), LAST_FRAME, n4);
      for (int j = 0; j < n4; j++) {
        mi_mv(r + i, c + j)[0] = mv[0];
        mi_mv(r + i, c + j)[1] = mv[1];
        e.mi_stamp_[(size_t)(r + i) * e.mi_stride_ + c + j] = e.stamp_;
      }
    }
  }

  // ---- coefficients --------------------------------------------------------

  // Writes the coeffs() syntax of one transform block. (px, py) is the block
  // position in the plane, n its log2 side, plane_bl the log2 side of the
  // prediction block in this plane.
  void write_coeffs(int plane, int px, int py, int n, int plane_bl, int tx_type, int ymode,
                    bool is_inter, const int32_t* lv, int eob) {
    const int w4 = (1 << n) >> 2, h4 = w4;
    const int x4 = px >> 2, y4 = py >> 2;
    const int tx_size = n - 2;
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
      if (plane_bl == n) ctx = 0;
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
      if (plane_bl > n) ctx += 3;
    }
    ec.symbol(eob == 0, cdf.txb_skip[tx_size][ctx], 2);

    int cul_level = 0, dc_category = 0;
    if (eob > 0) {
      if (plane == 0 && is_inter) {
        // TX_SET_INTER_3 = { IDTX, DCT_DCT }; 64x64 is DCT only.
        if (tx_size < TX_64X64) ec.symbol(1, cdf.inter_tx_type_set3[tx_size], 2);
      } else if (plane == 0) {
        const int set = intra_tx_set(tx_size, 1);
        if (set == 1) ec.symbol(intra_tx_type_symbol(1, tx_type), cdf.intra_tx_type_set1[tx_size][ymode], 7);
        else if (set == 2) ec.symbol(intra_tx_type_symbol(2, tx_type), cdf.intra_tx_type_set2[tx_size][ymode], 5);
      }

      const int eob_pt = eob <= 2 ? eob : msb((unsigned)(eob - 1)) + 2;
      switch (av1c_min(n, 5) * 2 - 4) {
        case 0: ec.symbol(eob_pt - 1, cdf.eob_pt_16[ptype][0], 5); break;
        case 1: ec.symbol(eob_pt - 1, cdf.eob_pt_32[ptype][0], 6); break;
        case 2: ec.symbol(eob_pt - 1, cdf.eob_pt_64[ptype][0], 7); break;
        case 3: ec.symbol(eob_pt - 1, cdf.eob_pt_128[ptype][0], 8); break;
        case 4: ec.symbol(eob_pt - 1, cdf.eob_pt_256[ptype][0], 9); break;
        case 5: ec.symbol(eob_pt - 1, cdf.eob_pt_512[ptype], 10); break;
        default: ec.symbol(eob_pt - 1, cdf.eob_pt_1024[ptype], 11); break;
      }
      if (eob_pt >= 3) {
        const int extra = eob - ((1 << (eob_pt - 2)) + 1);
        ec.symbol((extra >> (eob_pt - 3)) & 1, cdf.eob_extra[tx_size][ptype][eob_pt - 3], 2);
        for (int i = 1; i < eob_pt - 2; i++) ec.bit((extra >> (eob_pt - 3 - i)) & 1);
      }

      const int bwl = av1c_min(n, 5);
      const int tw = 1 << bwl, th = tw;
      memset(mag, 0, (size_t)tw * th);
      const uint16_t* scan = scan_tables().get(n);
      auto m3 =[&](int rr, int cc) { return (rr < th && cc < tw) ? av1c_min(mag[(rr << bwl) + cc], 3) : 0; };
      auto m15 = [&](int rr, int cc) { return (rr < th && cc < tw) ? (int)mag[(rr << bwl) + cc] : 0; };
      for (int ci = eob - 1; ci >= 0; ci--) {
        const int pos = scan[ci];
        const int level = av1c_abs(lv[pos]);
        const int row = pos >> bwl, col = pos - (row << bwl);
        if (ci == eob - 1) {
          const int ectx = ci == 0 ? 0 : (ci <= (th << bwl) / 8 ? 1 : (ci <= (th << bwl) / 4 ? 2 : 3));
          ec.symbol(av1c_min(level, 3) - 1, cdf.coeff_base_eob[tx_size][ptype][ectx], 3);
        } else {
          int bctx = 0;
          if (row || col) {
            const int m = m3(row, col + 1) + m3(row + 1, col) + m3(row + 1, col + 1) +
                          m3(row, col + 2) + m3(row + 2, col);
            bctx = av1c_min((m + 1) >> 1, 4) +
                   spec::Coeff_Base_Ctx_Offset[tx_size][av1c_min(row, 4)][av1c_min(col, 4)];
          }
          ec.symbol(av1c_min(level, 3), cdf.coeff_base[tx_size][ptype][bctx], 4);
        }
        if (level > NUM_BASE_LEVELS) {
          int m = m15(row, col + 1) + m15(row + 1, col) + m15(row + 1, col + 1);
          m = av1c_min((m + 1) >> 1, 6);
          const int rctx = pos == 0 ? m : ((row < 2 && col < 2) ? m + 7 : m + 14);
          uint16_t* bc = cdf.coeff_br[av1c_min(tx_size, 3)][ptype][rctx];
          int rem = level - 1 - NUM_BASE_LEVELS;
          for (int idx = 0; idx < COEFF_BASE_RANGE / (BR_CDF_SIZE - 1); idx++) {
            const int k = av1c_min(rem, BR_CDF_SIZE - 1);
            ec.symbol(k, bc, BR_CDF_SIZE);
            rem -= k;
            if (k < BR_CDF_SIZE - 1) break;
          }
        }
        mag[pos] = (uint8_t)av1c_min(level, 15);
      }

      for (int ci = 0; ci < eob; ci++) {
        const int pos = scan[ci];
        const int v = lv[pos];
        const int level = av1c_abs(v);
        if (level) {
          if (ci == 0) {
            int dc_sign = 0;
            for (int k = 0; k < w4; k++)
              if (x4 + k < max_x4) dc_sign += ad[x4 + k] == 1 ? -1 : (ad[x4 + k] == 2 ? 1 : 0);
            for (int k = 0; k < h4; k++)
              if (y4 + k < max_y4) dc_sign += ld[y4 + k] == 1 ? -1 : (ld[y4 + k] == 2 ? 1 : 0);
            const int sctx = dc_sign < 0 ? 1 : (dc_sign > 0 ? 2 : 0);
            ec.symbol(v < 0, cdf.dc_sign[ptype][sctx], 2);
          } else {
            ec.bit(v < 0);
          }
        }
        if (level > NUM_BASE_LEVELS + COEFF_BASE_RANGE) {
          const unsigned g = (unsigned)(level - NUM_BASE_LEVELS - COEFF_BASE_RANGE);
          const int len = msb(g) + 1;
          for (int i = 0; i < len - 1; i++) ec.bit(0);
          for (int i = len - 1; i >= 0; i--) ec.bit((g >> i) & 1);
        }
        cul_level += level;
      }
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

Encoder::Encoder(const EncoderConfig& cfg) : cfg_(cfg) {
  cfg_.base_q_idx = av1c_clamp(cfg_.base_q_idx, 1, 255);
  cfg_.min_block_log2 = av1c_clamp(cfg_.min_block_log2, 3, 6);
  cfg_.max_block_log2 = av1c_clamp(cfg_.max_block_log2, cfg_.min_block_log2, 6);
  mi_cols_ = 2 * ((cfg_.width + 7) >> 3);
  mi_rows_ = 2 * ((cfg_.height + 7) >> 3);
  mi_stride_ = mi_cols_ + 16;
  tiles_ = make_tile_layout(mi_cols_, mi_rows_, cfg_.tile_cols_log2, cfg_.tile_rows_log2);
  saved_cdfs_.reset(new TileCdfs);
  if (cfg_.bitrate_kbps > 0) {
    // Until a frame has been measured: the quantizer for content in the
    // middle of the range.
    rate_.target = cfg_.bitrate_kbps * 1000.0 * cfg_.fps_den / cfg_.fps_num;
    const double per_sample = rate_.target / ((double)cfg_.width * cfg_.height);
    rate_.q = av1c_clamp(q_for_step(std::pow(6.5 / per_sample, 1 / kRateExp)), 8, 255);
  }
  recon_.alloc(cfg_.width, cfg_.height);
  ref_.alloc(cfg_.width, cfg_.height);
  const size_t mi_size = (size_t)mi_stride_ * (mi_rows_ + 16);
  mi_bl_.assign(mi_size, 0);
  mi_ymode_.assign(mi_size, 0);
  mi_skip_.assign(mi_size, 0);
  mi_ref_.assign(mi_size, 0);
  mi_tx_.assign(mi_size, 0);
  mi_mv_.assign(mi_size * 2, 0);
  mi_stamp_.assign(mi_size, 0);
  const int stride[3] = {recon_.p[0].stride, recon_.p[1].stride, recon_.p[2].stride};
  const int rows[3] = {recon_.p[0].rows, recon_.p[1].rows, recon_.p[2].rows};
  for (auto& d : data_) {
    d.reset(new InterData);
    d->alloc(mi_cols_, mi_rows_, stride, rows);
  }
  inter_ = data_[0].get();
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

static double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

Encoder::~Encoder() {}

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

static InterParams inter_params(const EncoderConfig& cfg, int mi_cols, int mi_rows, uint64_t index,
                                int q) {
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

  ip.spread_passes = cfg.spread_passes;
  ip.wide_range = cfg.wide_range;
  ip.share_passes = cfg.share_passes;
  ip.tx_select = cfg.tx_select;
  ip.tx_lambda = cfg.tx_lambda;
  ip.threads = av1c_max(cfg.threads, 1);
  ip.fuzz_seed = cfg.fuzz_seed;
  ip.frame_index = index;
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
// far. Key frames follow the inter frames at their usual distance.
int Encoder::pick_q(bool key) {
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
  r.predicted.push_back(r.cplx > 0 ? r.cplx / std::pow(q_step(q), kRateExp) : r.target);
  return q;
}

void Encoder::rate_update(bool key, int q, size_t bytes) {
  if (cfg_.bitrate_kbps <= 0) return;
  Rate& r = rate_;
  const double bits = bytes * 8.0;
  r.debt += bits - r.target;
  if (key) {
    r.fresh = true;  // what follows may be another scene
    return;
  }
  if (!r.predicted.empty()) r.predicted.pop_front();
  const double c = bits * std::pow(q_step(q), kRateExp);
  r.jump = r.fresh || r.cplx <= 0;
  r.cplx = r.jump ? c : 0.5 * r.cplx + 0.5 * c;
  r.fresh = false;
}

// ---- scene change detection --------------------------------------------------------

// Compares the frame with the one before at 1/8 size, in 8x8 blocks: the
// SAD of the best match within 3 samples against the SAD around the mean of
// the block. Returns the ratio of the sums; it is well below 1 inside a
// scene and above it where the picture is new.
double Encoder::scene_change(const Frame& src) {
  const int tw = cfg_.width / 8, th = cfg_.height / 8, bw = tw / 8, bh = th / 8;
  if (bw < 2 || bh < 2) return 0;
  std::vector<uint8_t>& cur = thumb_[thumb_fill_];
  const std::vector<uint8_t>& prev = thumb_[thumb_fill_ ^ 1];
  thumb_fill_ ^= 1;
  cur.resize((size_t)tw * th);
  const Plane& luma = src.p[0];
  parallel_for(th, cfg_.threads, [&](int y) {
    for (int x = 0; x < tw; x++) {
      int s = 0;
      for (int i = 0; i < 8; i++) {
        const uint8_t* p = luma.row(y * 8 + i) + x * 8;
        for (int j = 0; j < 8; j++) s += p[j];
      }
      cur[(size_t)y * tw + x] = (uint8_t)((s + 32) >> 6);
    }
  });
  if (!have_thumb_) {
    have_thumb_ = true;
    return 0;
  }
  std::vector<uint32_t> inter(bh), intra(bh);
  parallel_for(bh, cfg_.threads, [&](int by) {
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

// The level of the deblocking filter follows the quantizer step; the lines
// were fitted to the rate at equal PSNR over the clips of tests/bdsuite.py.
void Encoder::filter_levels(int q, bool key, int level[4]) const {
  const double step = ac_q(q) / 8.0;
  const double guess = key ? step * 1.5 - 4 : step * 0.72 + 10;
  const int lvl = cfg_.deblock > 0 ? av1c_clamp((int)(guess * cfg_.deblock + 0.5), 0, 63) : 0;
  for (int i = 0; i < 4; i++) level[i] = lvl;
}

// A key frame is all intra blocks with one luma transform each.
void Encoder::deblock_key_frame(int q) {
  int level[4];
  filter_levels(q, true, level);
  if (!level[0]) return;
  LoopFilter f;
  for (int pl = 0; pl < 3; pl++) {
    f.plane[pl] = recon_.p[pl].data.data();
    f.stride[pl] = recon_.p[pl].stride;
    f.lim[pl] = lf_limits(level[pl]);
  }
  f.lim[3] = lf_limits(level[3]);
  f.width = cfg_.width;
  f.height = cfg_.height;
  f.w8 = mi_cols_ >> 1;
  f.h8 = mi_rows_ >> 1;
  std::vector<uint8_t> blk((size_t)f.w8 * f.h8);
  for (int uy = 0; uy < f.h8; uy++)
    for (int ux = 0; ux < f.w8; ux++)
      blk[(size_t)uy * f.w8 + ux] = mi_bl_[(size_t)(uy * 2) * mi_stride_ + ux * 2];
  f.blk = f.tx = blk.data();
  for (int pass = 0; pass < 2; pass++)
    parallel_for(f.h8, cfg_.threads, [&](int uy) {
      for (int ux = 0; ux < f.w8; ux++) lf_unit(f, pass, ux, uy);
    });
}

// A frame starts a new scene when scene_change() gives more than kSceneCut,
// unless the frame before it is a key frame.
static const double kSceneCut = 1.0;
static const uint64_t kSceneGap = 2;

FrameStats Encoder::encode(const Frame& src, std::vector<uint8_t>& out) {
  const uint64_t index = next_index_++;
  scene_ = cfg_.scenecut && cfg_.keyint != 1 ? scene_change(src) : 0;
  const bool cut = scene_ > kSceneCut && since_key_ >= kSceneGap;
  const bool key = index == 0 || cut || (cfg_.keyint > 0 && since_key_ >= (uint64_t)cfg_.keyint);
  const int q = pick_q(key);
  if (key) since_key_ = 0;
  since_key_++;
  // The previous reconstruction becomes the reference; its buffer is reused.
  if (index > 0) std::swap(recon_, ref_);
  InterData* data = data_[fill_].get();
  double ms_pixel = 0;
  if (!key) {
    const auto t0 = std::chrono::steady_clock::now();
    InterParams ip = inter_params(cfg_, mi_cols_, mi_rows_, index, q);
    filter_levels(q, false, ip.lf_level);
    Frame* recon = cfg_.host_recon ? &recon_ : nullptr;
    stage_->begin(src, ref_, stage_has_ref_, ip, *data, recon);
    if (!pipelined_) stage_->finish(*data);
    stage_has_ref_ = true;
    if (check_stage_) {
      InterData& a = *data;
      InterData& b = *check_data_;
      check_stage_->run(src, ref_, false, ip, b, &check_recon_);
      const char* what = nullptr;
      if (a.blk != b.blk) what = "block sizes";
      else if (a.mv != b.mv) what = "motion vectors";
      else if (a.tx != b.tx) what = "transform sizes";
      else if (!same_residual(a, b)) what = "coefficients";
      else if (!same_picture(recon_, check_recon_)) what = "reconstruction";
      else if (a.luma_sad != b.luma_sad) what = "luma sad";
      if (what && error_.empty())
        error_ = "gpu check: " + std::string(what) + " differ from the CPU at frame " +
                 std::to_string(index);
    }
    ms_pixel = ms_since(t0);
  } else {
    stage_has_ref_ = false;
  }

  FrameStats st;
  if (!pipelined_) {
    inter_ = data;
    st = write_frame(src, key, index, q, out);
    st.ms_pixel = ms_pixel;
    st.scene = scene_;
    return st;
  }
  // Delayed: hand out the previous frame, entropy-coding it while the GPU
  // works on this one. A key frame is coded here and now, and handed out by
  // the next call like any other frame.
  if (pending_.valid) {
    if (pending_.key) {
      out.insert(out.end(), pending_.bytes.begin(), pending_.bytes.end());
      st = pending_.stats;
    } else {
      const auto t0 = std::chrono::steady_clock::now();
      stage_->finish(*pending_.data);
      const double waited = ms_since(t0);
      inter_ = pending_.data;
      st = write_frame(src, false, pending_.index, pending_.q, out);
      st.ms_pixel = pending_.ms_pixel + waited;
    }
  }
  pending_.valid = true;
  pending_.key = key;
  pending_.index = index;
  pending_.q = q;
  pending_.data = data;
  pending_.ms_pixel = ms_pixel;
  if (key) {
    pending_.bytes.clear();
    pending_.stats = write_frame(src, true, index, q, pending_.bytes);
  } else {
    fill_ ^= 1;
  }
  return st;
}

FrameStats Encoder::flush(std::vector<uint8_t>& out) {
  FrameStats st;
  if (!pending_.valid) return st;
  pending_.valid = false;
  if (pending_.key) {
    out.insert(out.end(), pending_.bytes.begin(), pending_.bytes.end());
    return pending_.stats;
  }
  const auto t0 = std::chrono::steady_clock::now();
  stage_->finish(*pending_.data);
  inter_ = pending_.data;
  const double ms_pixel = pending_.ms_pixel + ms_since(t0);
  st = write_frame(recon_, false, pending_.index, pending_.q, out);
  st.ms_pixel = ms_pixel;
  return st;
}

// Entropy-codes a frame (and, for a key frame, decides and reconstructs it)
// and appends its temporal unit to out. An inter frame takes everything from
// inter_ and does not read src.
FrameStats Encoder::write_frame(const Frame& src, bool key, uint64_t index, int q,
                                std::vector<uint8_t>& out) {
  const size_t start = out.size();
  const auto t_entropy = std::chrono::steady_clock::now();
  frame_index_ = index;
  stamp_ = (uint32_t)(index + 1);
  q_ = q;
  if (key) have_saved_cdfs_ = false;
  const int num_tiles = tiles_.cols * tiles_.rows;
  std::vector<std::unique_ptr<TileEncoder>> tiles;
  for (int tr = 0; tr < tiles_.rows; tr++)
    for (int tc = 0; tc < tiles_.cols; tc++) {
      tiles.emplace_back(new TileEncoder(*this, src, tiles_.row_start[tr], tiles_.row_start[tr + 1],
                                         tiles_.col_start[tc], tiles_.col_start[tc + 1]));
      tiles.back()->inter = !key;
    }
  if (cfg_.trace)
    for (auto& t : tiles) t->ec.set_trace(cfg_.trace);
  EntropyProbe probe;
  if (getenv("AV1C_ENTROPY") && num_tiles == 1) {
    probe.coef_begin = (const uint16_t*)&tiles[0]->cdf.txb_skip;
    probe.coef_end = (const uint16_t*)(&tiles[0]->cdf + 1);
    tiles[0]->ec.set_probe(EntropyProbe::hook, &probe);
  }
  parallel_for(num_tiles, cfg_.trace ? 1 : cfg_.threads, [&](int i) { tiles[i]->run(); });
  if (probe.coef_begin) probe.report((int)index);
  if (key) deblock_key_frame(q);

  // Temporal unit: temporal delimiter, sequence header (key frames), frame.
  append_obu(out, OBU_TEMPORAL_DELIMITER, nullptr, 0);
  if (key) {
    SequenceParams sp;
    sp.width = cfg_.width;
    sp.height = cfg_.height;
    sp.level_idx = seq_level_for(cfg_.width, cfg_.height, (double)cfg_.fps_num / cfg_.fps_den);
    sp.full_range = cfg_.full_range;
    const std::vector<uint8_t> seq = write_sequence_header(sp);
    append_obu(out, OBU_SEQUENCE_HEADER, seq.data(), seq.size());
  }

  BitWriter bw;
  FrameParams fp;
  fp.key = key;
  fp.tx_mode_select = !key;
  fp.base_q_idx = q;
  filter_levels(q, key, fp.lf_level);
  if (cfg_.cdf_update) {
    // The frame after this one starts from the CDFs of the largest tile.
    int largest = 0;
    for (int i = 1; i < num_tiles; i++)
      if (tiles[i]->ec.bytes().size() > tiles[largest]->ec.bytes().size()) largest = i;
    fp.context_update_tile_id = largest;
    if (have_saved_cdfs_) fp.primary_ref_frame = 0;  // LAST_FRAME
    *saved_cdfs_ = tiles[largest]->cdf;
    have_saved_cdfs_ = true;
  }
  write_frame_header(bw, fp, tiles_, mi_cols_, mi_rows_);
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
      for (int b = 0; b < tiles_.size_bytes; b++) payload.push_back((uint8_t)(sz >> (8 * b)));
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
  rate_update(key, q, st.bytes);
  if (key || cfg_.host_recon) {
    st.psnr_y = plane_psnr(src.p[0], recon_.p[0]);
    st.psnr_u = plane_psnr(src.p[1], recon_.p[1]);
    st.psnr_v = plane_psnr(src.p[2], recon_.p[2]);
    // Samples outside the picture repeat its edge when the frame is used as a
    // reference.
    recon_.extend_edges();
  }
  return st;
}

}  // namespace av1c