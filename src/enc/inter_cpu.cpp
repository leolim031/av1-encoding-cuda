#include "inter_cpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "inter_kernels.h"

namespace av1c {

InterGeometry::InterGeometry(int width, int height) {
  nlev = width <= 640 ? 3 : (width <= 1920 ? 4 : 5);
  for (int k = 0; k < 5; k++) {
    w[k] = k ? (w[k - 1] + 1) >> 1 : width;
    h[k] = k ? (h[k - 1] + 1) >> 1 : height;
    nbx[k] = (w[k] + 7) >> 3;
    nby[k] = (h[k] + 7) >> 3;
  }
  for (int k = 0; k < 4; k++) {
    mbx[k] = (nbx[0] + (1 << k) - 1) >> k;
    mby[k] = (nby[0] + (1 << k) - 1) >> k;
  }
}

void init_inter_ctx(InterCtx& c, const InterParams& p, const InterGeometry& g, const Frame& layout) {
  memset(&c, 0, sizeof(c));
  c.width = p.width;
  c.height = p.height;
  c.mi_cols = p.mi_cols;
  c.mi_rows = p.mi_rows;
  c.w8 = p.mi_cols >> 1;
  c.h8 = p.mi_rows >> 1;
  c.pw8 = layout.p[0].stride >> 3;
  c.ph8 = layout.p[0].rows >> 3;
  c.dc_q = p.dc_q;
  c.ac_q = p.ac_q;
  c.round_q8 = p.round_q8;
  c.round_hi_q8 = p.round_hi_q8;
  c.rdz_lambda = (int64_t)((double)p.rd_zero * p.ac_q * p.ac_q / 2 + 0.5);
  c.lambda_q4 = (int)(p.lambda * 16 + 0.5f);
  c.rd_lambda = (int64_t)((double)p.tx_lambda * p.ac_q * p.ac_q / 2 + 0.5);
  c.rd_decide = p.rd_decide;
  c.mode_lambda = (int64_t)((double)p.mode_lambda * p.ac_q * p.ac_q / 2 + 0.5);
  c.mode_bit = (int)(c.mode_lambda >> 4);  // two half bits, in units of 32 squared coefficient units
  c.mode_block_bits = p.mode_block_bits;
  c.comp_bias_bits_q4 = (int)(p.comp_bias * 16 + 0.5f);
  c.min_block_log2 = p.min_block_log2;
  c.max_block_log2 = p.max_block_log2;
  c.tx_select = p.tx_select;
  c.top_range = av1c_clamp(p.top_range, 1, TOP_RANGE_MAX);
  c.spread_passes = p.spread_passes;
  c.wide_range = g.nlev >= 3 ? av1c_clamp(p.wide_range, 0, WIDE_RANGE_MAX) : 0;
  for (int i = 0; i < 4; i++) c.lf[i] = lf_limits(p.lf_level[i]);
  c.fuzz_seed = p.fuzz_seed;
  c.frame_index = (uint32_t)p.frame_index;
  c.nlev = g.nlev;
  for (int k = 0; k < g.nlev; k++) {
    c.lv[k].w = g.w[k];
    c.lv[k].h = g.h[k];
    c.lv[k].stride = k ? g.w[k] : layout.p[0].stride;
    c.lv[k].nbx = g.nbx[k];
    c.lv[k].nby = g.nby[k];
  }
  for (int k = 0; k < 4; k++) {
    c.nbx[k] = g.mbx[k];
    c.nby[k] = g.mby[k];
  }
  for (int pl = 0; pl < 3; pl++) {
    c.stride[pl] = layout.p[pl].stride;
    c.vis_w[pl] = layout.p[pl].width;
    c.vis_h[pl] = layout.p[pl].height;
  }
  // CDEF
  c.cdef_on = p.cdef.filters();
  c.cdef_damping = p.cdef.damping;
  c.cdef_bits = p.cdef.bits;
  memcpy(c.cdef_str, p.cdef.str, sizeof(c.cdef_str));
  c.intra = p.intra;
  c.intra_force = p.intra_force;
  c.intra_rounds = p.intra_rounds;
  c.intra_waves = av1c_clamp(p.intra_waves, 1, (int)IK_INTRA_WAVES);
  c.intra_max_bl = p.intra_max_bl;
  c.intra_bias = p.intra_bias;
  c.intra_gate_q4 = (int)(p.intra_gate * 16 + 0.5f);
  c.intra_min_sad = (int)(p.intra_min * p.ac_q * 8 + 0.5f);
  c.intra_lambda = (int64_t)((double)p.intra_lambda * p.ac_q * p.ac_q / 2 + 0.5);
  c.tile_w8 = p.tile_w8 > 0 ? p.tile_w8 : 1 << 20;
  c.tile_h8 = p.tile_h8 > 0 ? p.tile_h8 : 1 << 20;
  // refs
  c.refs = p.refs;
  c.ref2_scale = p.ref2_scale;
  c.ref2_den = av1c_max(p.ref2_den, 1);
  c.comp = p.refs > 1 && p.comp;
  c.search2 = p.refs > 1 && p.search2 && !p.fuzz_seed;
  c.comp_share = av1c_max(p.comp_share, 0);
  c.comp_bias_q4 = (int)(p.comp_bias * p.lambda * 16 + 0.5f);
  c.ref2_bias_q4 = (int)(p.ref2_bias * p.lambda * 16 + 0.5f);
  // The motion field.
  c.mf_on = p.mf && p.pic_out >= 0;
  c.mf_n = c.mf_on ? av1c_min(p.mf_n, (int)IK_MF_SOURCES) : 0;
  for (int s = 0; s < c.mf_n; s++) {
    c.mf_sign[s] = p.mf_src[s].sign;
    c.mf_ok[s] = p.mf_src[s].ok;
    memcpy(c.mf_pos[s], p.mf_src[s].pos, sizeof(c.mf_pos[s]));
    memcpy(c.mf_dst[s], p.mf_src[s].dst, sizeof(c.mf_dst[s]));
  }
  c.mf_save_name[0] = p.mf_save_name[0];
  c.mf_save_name[1] = p.mf_save_name[1];
  if (p.lr.enable) lr_init_ctx(c, p.lr, p.lr_types, p.lr_fuzz, p.lr_lambda, p.ac_q);
  // Transform types; the drivers set txt and the buffers.
  c.tx_types = av1c_clamp(p.tx_types, 0, 5);
  c.tx_type_fuzz = p.tx_type_fuzz;
  const TxTypeTables& tt = tx_type_tables();
  memcpy(c.txt_mask, tt.inter_mask, sizeof(c.txt_mask));
  memcpy(c.txt_bits2, tt.inter_bits2, sizeof(c.txt_bits2));
  for (int t = 0; t < TX_TYPES; t++)
    c.txt_kinds |= (uint64_t)(tx_type_col(t) | tx_type_row(t) << 2) << (4 * t);
  // Interpolation filters; the driver sets ifilt and fcost when the frame chooses them.
  c.filt_fuzz = p.interp_fuzz;
  c.filt_mode = p.interp_fuzz ? IK_SWITCHABLE : av1c_clamp(p.interp, IK_FILT_EITHER, IK_SWITCHABLE);
  c.filt = c.filt_mode >= 0 && c.filt_mode < IK_SWITCHABLE ? c.filt_mode : av1c_clamp(p.interp_search, 0, 3);
  c.filt_bias = (int)(p.interp_bias * 2 + 0.5f);
  c.hp = p.hp_mv != 0;
  c.hp_bias_q4 = (int)(p.hp_bias * 16 + 0.5f);
}

bool inter_filt_chosen(const InterParams& p) {
  return p.interp_fuzz || p.interp < 0 || p.interp >= IK_SWITCHABLE;
}

void fill_sbq(const InterParams& p, std::vector<int32_t>& table) {
  const size_t n = (size_t)((p.mi_cols + 15) >> 4) * ((p.mi_rows + 15) >> 4);
  table.resize(n * 3);
  const int64_t frame = (int64_t)p.ac_q * p.ac_q;
  for (size_t i = 0; i < n; i++) {
    const int64_t ac = ac_q(p.sb_q[i]);
    table[i * 3] = dc_q(p.sb_q[i]);
    table[i * 3 + 1] = (int32_t)ac;
    table[i * 3 + 2] = (int32_t)((256 * ac * ac + frame / 2) / frame);
  }
}

namespace {

void fuzz_block(const InterParams& p, InterData& d, int ux, int uy, int k) {
  if (ux >= d.w8 || uy >= d.h8) return;
  uint32_t h = ik_hash(p.fuzz_seed, (uint32_t)p.frame_index);
  h = ik_hash(h, (uint32_t)(uy * 4096 + ux));
  h = ik_hash(h, (uint32_t)k);
  const int half = 1 << k;
  const bool allowed = uy * 2 + half < p.mi_rows && ux * 2 + half < p.mi_cols;
  if (k > 0 && (!allowed || h % 3 != 0)) {
    for (int i = 0; i < 4; i++)
      fuzz_block(p, d, ux + ((i & 1) << (k - 1)), uy + ((i >> 1) << (k - 1)), k - 1);
    return;
  }
  int mvr = 0, mvc = 0;
  const uint32_t a = ik_hash(h, 1), b = ik_hash(h, 2);
  // Quarter samples, or with 1/8-sample vectors (hp_mv) eighths.
  const int odd = p.hp_mv != 0;
  auto pick = [odd](uint32_t v, int range) { return ((int)(v % (2 * range + 1)) - range) * 2 + (int)(v >> 31) * odd; };
  switch ((h >> 8) % 8) {
    case 0:
    case 1:
      break;
    case 2:
      if (ux > 0) {
        mvr = d.mv[((size_t)uy * d.w8 + ux - 1) * 2];
        mvc = d.mv[((size_t)uy * d.w8 + ux - 1) * 2 + 1];
      }
      break;
    case 3:
      if (uy > 0) {
        mvr = d.mv[((size_t)(uy - 1) * d.w8 + ux) * 2];
        mvc = d.mv[((size_t)(uy - 1) * d.w8 + ux) * 2 + 1];
      }
      break;
    case 4:
    case 5:
      mvr = pick(a, 32);
      mvc = pick(b, 32);
      break;
    case 6:
      mvr = pick(a, 256);
      mvc = pick(b, 256);
      break;
    default:
      mvr = pick(a, 2000);
      mvc = pick(b, 2000);
      break;
  }
  // Intra blocks in inter frames: about a quarter of the blocks ask to be one.
  int intra = 0;
  if (p.intra && ik_hash(h, 3) % 4 == 0)
    intra = ik_intra_pack(ik_intra_mode((int)(ik_hash(h, 4) % IK_INTRA_MODES)), DC_PRED);
  const int n = 1 << k;
  // Which reference: the first, the second, or with compound blocks the
  // mean of both, whose second vector is chosen like the first.
  const bool comp = p.refs > 1 && p.comp;
  const int ri = comp ? (int)(ik_hash(h, 5) % 3) : (int)(ik_hash(h, 3) & 1);
  int mv2r = 0, mv2c = 0;
  if (ri == 2) {
    const uint32_t a2 = ik_hash(h, 6), b2 = ik_hash(h, 7);
    switch ((h >> 12) % 8) {
      case 0:
        break;
      case 1:
      case 2:
        if (ux > 0) {
          mv2r = d.mv2[((size_t)uy * d.w8 + ux - 1) * 2];
          mv2c = d.mv2[((size_t)uy * d.w8 + ux - 1) * 2 + 1];
        }
        break;
      case 3:
        if (uy > 0) {
          mv2r = d.mv2[((size_t)(uy - 1) * d.w8 + ux) * 2];
          mv2c = d.mv2[((size_t)(uy - 1) * d.w8 + ux) * 2 + 1];
        }
        break;
      case 4:
      case 5:
        mv2r = pick(a2, 32);
        mv2c = pick(b2, 32);
        break;
      case 6:
        mv2r = pick(a2, 256);
        mv2c = pick(b2, 256);
        break;
      default:
        mv2r = pick(a2, 2000);
        mv2c = pick(b2, 2000);
        break;
    }
  }
  for (int y = uy; y < av1c_min(uy + n, d.h8); y++)
    for (int x = ux; x < av1c_min(ux + n, d.w8); x++) {
      const size_t u = (size_t)y * d.w8 + x;
      d.blk[u] = (uint8_t)(3 + k);
      d.mv[u * 2] = (int16_t)mvr;
      d.mv[u * 2 + 1] = (int16_t)mvc;
      d.intra[u] = (uint8_t)intra;
      if (p.refs > 1) d.ref[u] = (uint8_t)ri;
      d.mv2[u * 2] = (int16_t)mv2r;
      d.mv2[u * 2 + 1] = (int16_t)mv2c;
    }
}

// Runs the elements of a step on CPU threads, one row of the grid at a time.
struct CpuRun {
  const InterCtx& c;
  ThreadPool* pool;
  int threads;
  template <class Step>
  void operator()(Step step, int w, int h) {
    parallel_for(pool, h, threads, [&](int y) {
      for (int x = 0; x < w; x++) step(c, x, y);
    });
  }
  // The reference: a part after the other, each over the whole frame.
  template <class... Part>
  void group(int, int, int, const Part&... part) {
    ((*this)(part.step, part.w, part.h), ...);
  }
  void phase(int) {}
  // Intra blocks in inter frames: see ik_intra_frame. The waves run cell by
  // cell, so that a cell without any costs nothing.
  void enter(int) {}
  template <class Part>
  void cell(const Part& p, int cx, int cy, int wave) {
    for (int y = cy * p.eh; y < av1c_min((cy + 1) * p.eh, p.h); y++)
      for (int x = cx * p.ew; x < av1c_min((cx + 1) * p.ew, p.w); x++) p.step(c, x, y, wave);
  }
  template <class... Part>
  void waves(int, int cx, int cy, const uint8_t* count, int, const Part&... part) {
    parallel_for(pool, cy, threads, [&](int y) {
      for (int x = 0; x < cx; x++)
        for (int wave = 1; wave <= count[(size_t)y * cx + x]; wave++) (cell(part, x, y, wave), ...);
    });
  }
};

class InterCpu : public InterStage { public:
  InterCpu(int width, int height) : geo_(width, height) {
    layout_.alloc(width, height);
    for (int k = 1; k < geo_.nlev; k++) {
      cur_[k].resize((size_t)geo_.w[k] * geo_.h[k]);
      ref_[k].resize((size_t)geo_.w[k] * geo_.h[k]);
      ref2_[k].resize((size_t)geo_.w[k] * geo_.h[k]);
    }
    for (int k = 0; k < geo_.nlev; k++) {
      lvmv_[k].resize((size_t)geo_.nbx[k] * geo_.nby[k] * 2);
      lvmv2_[k].resize((size_t)geo_.nbx[k] * geo_.nby[k] * 2);
    }
    for (int k = 0; k < 4; k++) nodes_[k].resize((size_t)geo_.mbx[k] * geo_.mby[k]);
    const size_t units = (size_t)geo_.nbx[0] * geo_.nby[0];
    for (auto& f : field_) f.resize(units * 2);
    for (auto& f : field2_) f.resize(units * 2);
    for (auto& f : fref_) f.resize(units);
    psad_.resize(units * IK_CANDS);
    lft_.resize(units);
    lfc_.resize(units);
    txcost_.resize(units * 4);
    const size_t luma = (size_t)layout_.p[0].stride * layout_.p[0].rows;
    const size_t chroma = (size_t)layout_.p[1].stride * layout_.p[1].rows;
    for (int i = 0; i < 4; i++) {
      fw_[i].resize(luma);
      ftmp_[i].resize(luma);
    }
    for (int i = 0; i < 2; i++) {
      cw_[i].resize(chroma);
      ctmp_[i].resize(chroma);
    }
    const int top = geo_.nlev - 1, W = 2 * TOP_RANGE_MAX + 1;
    topcost_.resize((size_t)geo_.nbx[top] * geo_.nby[top] * W * W);
    if (geo_.nlev >= 3) {
      widecost_.resize((size_t)geo_.nbx[top - 1] * geo_.nby[top - 1] * (2 * WIDE_RANGE_MAX + 1) * 5);
      qmv_.resize((size_t)geo_.nbx[top - 2] * geo_.nby[top - 2] * 2);
    }
    colsse_.resize((size_t)layout_.p[0].stride * geo_.nby[0]);
    // CDEF
    deblocked_.alloc(width, height);
    cdef_skip_.resize(units);
    cdef_sse_.resize(units * CDEF_MAX_SETS);
    // Intra blocks in inter frames.
    icand_.resize(units);
    iwave_.resize(units);
    inw_.resize((size_t)(layout_.p[0].stride >> 6) * (layout_.p[0].rows >> 6));
    isad_.resize(units * 8);
    ucost_.resize(units);
    for (int pl = 0; pl < 3; pl++) ipred_[pl].resize((size_t)layout_.p[pl].stride * layout_.p[pl].rows);
    // The motion field.
    for (auto& v : mfs_ref_) v.resize(units);
    for (auto& v : mfs_mv_) v.resize(units * 2);
    mf_key_.resize(units);
  }

  const char* name() const override { return "cpu"; }
  bool needs_recon() const override { return true; }

  void finish(InterData&) override {}
  void set_lf_levels(const int level[4]) override {
    for (int i = 0; i < 4; i++) held_.lf[i] = lf_limits(level[i]);
  }
  void resume(InterData& d, Frame* recon, bool) override {
    const InterCtx& c = held_;
    for (int pl = 0; pl < 3; pl++)
      if (c.rec[pl] != recon->p[pl].data.data())
        memcpy(c.rec[pl], recon->p[pl].data.data(), recon->p[pl].data.size());
    const size_t units = (size_t)c.w8 * c.h8;
    memcpy(c.lft, d.lf_tx.data(), units);
    memcpy(c.lfc, d.lf_ctx.data(), units);
    memcpy(c.cdef_skip, d.cdef_skip.data(), units);
    if (c.mf_on) {
      memcpy(c.mf_save_ref, d.mf_ref.data(), units);
      memcpy(c.mf_save_mv, d.mf_mv.data(), units * 2 * sizeof(int16_t));
    }
    CpuRun run{c, held_pool_, held_threads_};
    ik_frame_filters(c, run, true);
    if (c.lr_on)
      for (int pl = 0; pl < 3; pl++) d.lr.p.type[pl] = lr_ftype_[pl];
  }
  void begin(const Frame& src, const Frame& ref, bool, const InterParams& p, InterData& d,
             Frame* recon) override {
    InterCtx c;
    init_inter_ctx(c, p, geo_, layout_);
    if (p.sb_q) {
      fill_sbq(p, sbq_);
      c.sbq = sbq_.data();
    }
    c.lv[0].cur = src.p[0].data.data();
    c.lv[0].ref = ref.p[0].data.data();
    for (int k = 0; k < geo_.nlev; k++) {
      if (k) {
        c.lv[k].cur = cur_[k].data();
        c.lv[k].ref = ref_[k].data();
      }
      c.lv[k].mv = lvmv_[k].data();
    }
    for (int k = 0; k < 4; k++) c.nodes[k] = nodes_[k].data();
    for (int pl = 0; pl < 3; pl++) {
      c.src[pl] = src.p[pl].data.data();
      c.ref[pl] = ref.p[pl].data.data();
      c.rec[pl] = recon->p[pl].data.data();
      c.coef[pl] = d.coef[pl].data();
      c.eob[pl] = d.eob[pl].data();
    }
    for (int i = 0; i < 4; i++) {
      c.fw[i] = fw_[i].data();
      c.ftmp[i] = ftmp_[i].data();
    }
    for (int i = 0; i < 2; i++) {
      c.cw[i] = cw_[i].data();
      c.ctmp[i] = ctmp_[i].data();
    }
    c.topcost = topcost_.data();
    c.widecost = widecost_.data();
    c.qmv = qmv_.data();
    c.colsse = colsse_.data();
    c.blk = d.blk.data();
    c.tx = d.tx.data();
    c.mv = d.mv.data();
    for (int i = 0; i < 3; i++) c.field[i] = field_[i].data();
    c.sad = d.sad.data();
    c.psad = psad_.data();
    c.lft = lft_.data();
    c.lfc = lfc_.data();
    c.txcost = txcost_.data();
    for (int n = 2; n < 7; n++) c.iscan[n] = scan_tables().inv + ScanTables::inv_offset(n);
    // CDEF: the frame is built in a buffer of this stage and filtered into recon.
    if (c.cdef_on)
      for (int pl = 0; pl < 3; pl++) {
        c.cdef[pl] = c.rec[pl];
        c.rec[pl] = deblocked_.p[pl].data.data();
      }
    // Loop restoration: the frame is built in deblocked_, CDEF writes lr_in_,
    // and the filter recon.
    if (c.lr_on) {
      if (lr_part_.empty()) {
        lr_in_.alloc(geo_.w[0], geo_.h[0]);
        lr_part_.resize((size_t)3 * c.w8 * c.h8 * LR_PART);
        lr_sum_.resize((size_t)3 * lr_units_max(c.width, c.height) * LR_SUM);
      }
      for (int pl = 0; pl < 3; pl++) {
        if (c.cdef_on) {
          c.lr_dst[pl] = c.cdef[pl];
          c.cdef[pl] = lr_in_.p[pl].data.data();
        } else {
          c.lr_dst[pl] = c.rec[pl];
          c.rec[pl] = deblocked_.p[pl].data.data();
        }
        c.lr_unit[pl] = d.lr.unit[pl].data();
      }
      c.lr_ftype = lr_ftype_;
      c.lr_part = lr_part_.data();
      c.lr_sum = lr_sum_.data();
      c.lr_units_max = lr_units_max(c.width, c.height);
    }
    c.cdef_skip = cdef_skip_.data();
    c.cdef_sse = cdef_sse_.data();
    c.cdef_idx = d.cdef_idx.data();
    c.imode = d.intra.data();
    c.icand = icand_.data();
    c.iwave = iwave_.data();
    c.inw = inw_.data();
    c.isad = isad_.data();
    c.ucost = ucost_.data();
    for (int pl = 0; pl < 3; pl++) c.ipred[pl] = ipred_[pl].data();
    if (p.refs > 1) {  // refs
      for (int pl = 0; pl < 3; pl++) c.ref2[pl] = p.ref2->p[pl].data.data();
      c.refi = d.ref.data();
      c.mv2 = d.mv2.data();
      for (int i = 0; i < 3; i++) c.fref[i] = fref_[i].data();
      for (int i = 0; i < 3; i++) c.field2[i] = field2_[i].data();
      for (int k = 0; k < geo_.nlev; k++) {
        c.lv2ref[k] = k ? ref2_[k].data() : c.ref2[0];
        c.lv2mv[k] = lvmv2_[k].data();
      }
    }

    if (c.mf_on) {  // the motion field
      for (int s = 0; s < c.mf_n; s++) {
        c.mf_src_ref[s] = mfs_ref_[p.mf_src[s].pic].data();
        c.mf_src_mv[s] = mfs_mv_[p.mf_src[s].pic].data();
      }
      c.mf_key = mf_key_.data();
      c.mf = d.mf.data();
      c.mf_save_ref = mfs_ref_[p.pic_out].data();
      c.mf_save_mv = mfs_mv_[p.pic_out].data();
    }

    if (p.any_tx_types()) {  // transform types
      if (tcost_.empty()) {
        for (auto& t : tcol_) t.resize(fw_[0].size());
        tcost_.resize((size_t)layout_.p[0].rows * c.w8 * IK_TXT_MAX);
      }
      c.txt = d.txt.data();
      for (int k = 0; k < 4; k++) c.tcol[k] = tcol_[k].data();
      c.tcost = tcost_.data();
      const TxTypeTables& tt = tx_type_tables();
      for (int n = 2; n <= 4; n++) {
        c.iscan_mrow[n] = tt.inv_mrow + TxTypeTables::scan_offset(n);
        c.iscan_mcol[n] = tt.inv_mcol + TxTypeTables::scan_offset(n);
      }
    }
    // Interpolation filters: the frame's, unless it chooses them.
    const size_t units = (size_t)c.w8 * c.h8;
    d.filt[units] = (uint8_t)c.filt;
    if (inter_filt_chosen(p)) {
      fcost_.resize((((size_t)(c.w8 + 7) >> 3) * ((c.h8 + 7) >> 3) + 1) * IK_FILT_SUMS);
      c.ifilt = d.filt.data();
      c.fcost = fcost_.data();
    }
    if (p.fuzz_seed) {
      fuzz_decisions(p, d);
      memset(d.sad.data(), 0, d.sad.size() * sizeof(uint32_t));
    }
    CpuRun run{c, p.pool, p.threads};
    ik_frame(c, p.share_passes, p.fuzz_seed == 0, run, p.hold != 0);
    if (p.hold) {
      // The caller works on the frame before the filters, in recon.
      held_ = c;
      held_pool_ = p.pool;
      held_threads_ = p.threads;
      for (int pl = 0; pl < 3; pl++)
        if (c.rec[pl] != recon->p[pl].data.data())
          memcpy(recon->p[pl].data.data(), c.rec[pl], recon->p[pl].data.size());
    } else if (c.lr_on) {
      for (int pl = 0; pl < 3; pl++) d.lr.p.type[pl] = lr_ftype_[pl];
    }
    if (c.ifilt && getenv("AV1C_FILT_STATS")) {  // the sums of the frame's choice
      const int64_t* t = c.fcost + (fcost_.size() - IK_FILT_SUMS);
      fprintf(stderr, "filters frame %u: regular %lld smooth %+.2f%% sharp %+.2f%% bilinear %+.2f%% "
                      "switchable %+.2f%% best %+.2f%% -> %d\n",
              c.frame_index, (long long)t[0], 100.0 * (t[1] - t[0]) / t[0], 100.0 * (t[2] - t[0]) / t[0],
              100.0 * (t[3] - t[0]) / t[0], 100.0 * (t[4] - t[0]) / t[0], 100.0 * (t[5] - t[0]) / t[0],
              d.filt[units]);
    }
    uint64_t sad = 0;
    for (int uy = 0; uy < c.h8; uy++)
      for (int ux = 0; ux < c.w8; ux++)
        if (ik_is_origin(c, ux, uy)) sad += d.sad[(size_t)uy * c.w8 + ux];
    d.luma_sad = sad;
  }

 private:
  InterGeometry geo_;
  Frame layout_;
  InterCtx held_;  // the frame that waits for resume()
  ThreadPool* held_pool_ = nullptr;
  int held_threads_ = 1;
  std::vector<uint8_t> cur_[5], ref_[5], ref2_[5];
  std::vector<int16_t> lvmv_[5], lvmv2_[5];
  std::vector<IkNode> nodes_[4];
  std::vector<int16_t> field_[3], field2_[3], qmv_;
  std::vector<uint8_t> fref_[3];  // refs
  std::vector<uint32_t> widecost_;
  std::vector<uint32_t> psad_;
  std::vector<uint8_t> lft_, lfc_;
  std::vector<int64_t> txcost_;
  std::vector<int32_t> fw_[4], ftmp_[4], cw_[2], ctmp_[2], topcost_;
  std::vector<uint32_t> colsse_;
  std::vector<int32_t> sbq_;
  std::vector<int64_t> fcost_;  // InterCtx::fcost
  // CDEF
  Frame deblocked_;  // the frame before the filter
  std::vector<uint8_t> cdef_skip_;
  std::vector<uint32_t> cdef_sse_;
  // Intra blocks in inter frames.
  std::vector<uint8_t> icand_, iwave_, inw_, ipred_[3];
  std::vector<uint16_t> isad_;
  std::vector<int64_t> ucost_;
  // The motion field: what the frame of each picture saved.
  std::vector<uint8_t> mfs_ref_[INTER_PICS];
  std::vector<int16_t> mfs_mv_[INTER_PICS];
  std::vector<uint32_t> mf_key_;
  // Loop restoration.
  Frame lr_in_;  // the frame after CDEF
  std::vector<int64_t> lr_part_, lr_sum_;
  uint8_t lr_ftype_[4] = {};
  // Transform types, allocated when first used.
  std::vector<int32_t> tcol_[4];
  std::vector<int64_t> tcost_;
};

}  // namespace

void fuzz_decisions(const InterParams& p, InterData& d) {
  for (int uy = 0; uy < d.h8; uy += 8)
    for (int ux = 0; ux < d.w8; ux += 8) fuzz_block(p, d, ux, uy, 3);
}

std::unique_ptr<InterStage> make_inter_cpu(int width, int height) {
  return std::unique_ptr<InterStage>(new InterCpu(width, height));
}

#ifndef AV1C_CUDA
std::unique_ptr<InterStage> make_inter_gpu(int, int, std::string* err) {
  *err = "this build has no CUDA support";
  return nullptr;
}
#endif

}  // namespace av1c
