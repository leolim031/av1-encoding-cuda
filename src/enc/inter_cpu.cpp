#include "inter_cpu.h"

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
  c.lambda_q4 = (int)(p.lambda * 16 + 0.5f);
  c.rd_lambda = (int64_t)((double)p.tx_lambda * p.ac_q * p.ac_q / 2 + 0.5);
  c.min_block_log2 = p.min_block_log2;
  c.max_block_log2 = p.max_block_log2;
  c.tx_select = p.tx_select;
  c.top_range = TOP_RANGE;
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
  auto pick = [](uint32_t v, int range) { return ((int)(v % (2 * range + 1)) - range) * 2; };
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
  const int n = 1 << k;
  for (int y = uy; y < av1c_min(uy + n, d.h8); y++)
    for (int x = ux; x < av1c_min(ux + n, d.w8); x++) {
      const size_t u = (size_t)y * d.w8 + x;
      d.blk[u] = (uint8_t)(3 + k);
      d.mv[u * 2] = (int16_t)mvr;
      d.mv[u * 2 + 1] = (int16_t)mvc;
    }
}

// Runs the elements of a step on CPU threads, one row of the grid at a time.
struct CpuRun {
  const InterCtx& c;
  int threads;
  template <class Step>
  void operator()(Step step, int w, int h) {
    parallel_for(h, threads, [&](int y) {
      for (int x = 0; x < w; x++) step(c, x, y);
    });
  }
  void copy(void* dst, const void* src, size_t bytes) { memcpy(dst, src, bytes); }
  void phase(int) {}
};

class InterCpu : public InterStage { public:
  InterCpu(int width, int height) : geo_(width, height) {
    layout_.alloc(width, height);
    for (int k = 1; k < geo_.nlev; k++) {
      cur_[k].resize((size_t)geo_.w[k] * geo_.h[k]);
      ref_[k].resize((size_t)geo_.w[k] * geo_.h[k]);
    }
    for (int k = 0; k < geo_.nlev; k++) lvmv_[k].resize((size_t)geo_.nbx[k] * geo_.nby[k] * 2);
    for (int k = 0; k < 4; k++) nodes_[k].resize((size_t)geo_.mbx[k] * geo_.mby[k]);
    const size_t units = (size_t)geo_.nbx[0] * geo_.nby[0];
    for (auto& f : field_) f.resize(units * 2);
    psad_.resize(units * IK_CANDS);
    lft_.resize(units);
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
    const int top = geo_.nlev - 1, W = 2 * TOP_RANGE + 1;
    topcost_.resize((size_t)geo_.nbx[top] * geo_.nby[top] * W * W);
    if (geo_.nlev >= 3) {
      widecost_.resize((size_t)geo_.nbx[top - 1] * geo_.nby[top - 1] * (2 * WIDE_RANGE_MAX + 1) * 5);
      qmv_.resize((size_t)geo_.nbx[top - 2] * geo_.nby[top - 2] * 2);
    }
    colsse_.resize((size_t)layout_.p[0].stride * geo_.nby[0]);
  }

  const char* name() const override { return "cpu"; }
  bool needs_recon() const override { return true; }

  void finish(InterData&) override {}
  void begin(const Frame& src, const Frame& ref, bool, const InterParams& p, InterData& d,
             Frame* recon) override {
    InterCtx c;
    init_inter_ctx(c, p, geo_, layout_);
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
    for (int i = 0; i < 2; i++) c.field[i] = field_[i].data();
    c.sad = d.sad.data();
    c.psad = psad_.data();
    c.lft = lft_.data();
    c.txcost = txcost_.data();
    for (int n = 2; n < 7; n++) c.iscan[n] = scan_tables().inv + ScanTables::inv_offset(n);

    if (p.fuzz_seed) {
      fuzz_decisions(p, d);
      memset(d.sad.data(), 0, d.sad.size() * sizeof(uint32_t));
    }
    CpuRun run{c, p.threads};
    ik_frame(c, p.share_passes, p.fuzz_seed == 0, run);
    uint64_t sad = 0;
    for (int uy = 0; uy < c.h8; uy++)
      for (int ux = 0; ux < c.w8; ux++)
        if (ik_is_origin(c, ux, uy)) sad += d.sad[(size_t)uy * c.w8 + ux];
    d.luma_sad = sad;
  }

 private:
  InterGeometry geo_;
  Frame layout_;
  std::vector<uint8_t> cur_[5], ref_[5];
  std::vector<int16_t> lvmv_[5];
  std::vector<IkNode> nodes_[4];
  std::vector<int16_t> field_[2], qmv_;
  std::vector<uint32_t> widecost_;
  std::vector<uint32_t> psad_;
  std::vector<uint8_t> lft_;
  std::vector<int64_t> txcost_;
  std::vector<int32_t> fw_[4], ftmp_[4], cw_[2], ctmp_[2], topcost_;
  std::vector<uint32_t> colsse_;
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
