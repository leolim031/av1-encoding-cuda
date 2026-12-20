// CUDA driver of the pixel stages of an inter frame: every step of
// inter_kernels.h becomes one kernel launch with one thread per element.
//
// Uploads and kernels run on one stream, the downloads of the results on
// another, and the results have two sets of device buffers. So the device can
// work on a frame while the results of the frame before travel to the host.#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <typeinfo>
#include <unordered_map>

#include "inter_cpu.h"
#include "inter_kernels.h"

namespace av1c {
namespace {

template <class Step>
__global__ void grid_kernel(InterCtx c, Step op, int w, int h) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < w && y < h) op(c, x, y);
}

// The elements of one part of a group that belong to the cell of this block
// of threads, then a barrier: the next part reads what this one wrote.
template <class Step>
__device__ __forceinline__ void cell_part(const InterCtx& c, const IkPart<Step>& p) {
  const int n = p.ew * p.eh;
  for (int e = threadIdx.x; e < n && p.w > 0; e += blockDim.x) {
    const int x = blockIdx.x * p.ew + e % p.ew, y = blockIdx.y * p.eh + e / p.ew;
    if (x < p.w && y < p.h) p.step(c, x, y);
  }
  __syncthreads();
}

template <class... Step>
__global__ void group_kernel(InterCtx c, IkPart<Step>... part) {
  (cell_part(c, part), ...);
}

// Intra blocks in inter frames: the parts of a wave, for as many waves as the
// cell of this block of threads has (see ik_intra_frame).
template <class Step>
__device__ __forceinline__ void cell_wave_part(const InterCtx& c, const IkPart<Step>& p, int wave) {
  const int n = p.ew * p.eh;
  for (int e = threadIdx.x; e < n && p.w > 0; e += blockDim.x) {
    const int x = blockIdx.x * p.ew + e % p.ew, y = blockIdx.y * p.eh + e / p.ew;
    if (x < p.w && y < p.h) p.step(c, x, y, wave);
  }
  __syncthreads();
}

template <class... Step>
__global__ void wave_kernel(InterCtx c, const uint8_t* count, int cx, IkPart<Step>... part) {
  const int waves = count[blockIdx.y * cx + blockIdx.x];
  for (int wave = 1; wave <= waves; wave++) (cell_wave_part(c, part, wave), ...);
}

class InterGpu : public InterStage {
 public:
  InterGpu(int width, int height) : geo_(width, height) { layout_.alloc(width, height); }

  ~InterGpu() override {
    if (prof_ && frames_) {
      static const char* const names[PHASES] = {"pyramid", "search",  "merge",  "refine",  "share",
                                                "residual", "deblock", "cdef",   "intra",
                                                "lr",       "upload",  "download"};
      double total = 0;
      for (double v : ms_) total += v;
      fprintf(stderr, "gpu profile, ms per frame over %d frames (total %.3f):\n", frames_,
              total / frames_);
      for (int i = 0; i < PHASES; i++) fprintf(stderr, "  %-9s %7.3f\n", names[i], ms_[i] / frames_);
      for (const auto& kv : step_ms_) fprintf(stderr, "  %-28s %7.3f\n", kv.first.c_str(), kv.second / frames_);
    }
    if (getenv("AV1C_GPU_WAIT") && frames_)
      fprintf(stderr, "gpu host time, ms per frame: queueing %.3f, waiting for the upload %.3f, for the results %.3f\n",
              wait_ms_[0] / frames_, wait_ms_[1] / frames_, wait_ms_[2] / frames_);
    cudaDeviceSynchronize();
    for (Out& o : outs_) {
      if (o.computed) cudaEventDestroy(o.computed);
      if (o.fetched) cudaEventDestroy(o.fetched);
      if (o.lr_ftype_host) cudaFreeHost(o.lr_ftype_host);
    }
    if (uploaded_) cudaEventDestroy(uploaded_);
    if (work_) cudaStreamDestroy(work_);
    if (fetch_) cudaStreamDestroy(fetch_);
    for (void* p : allocs_) cudaFree(p);
    for (const auto& kv : pinned_) cudaHostUnregister((void*)kv.first);
    cudaGetLastError();
  }

  bool init(std::string* err) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
      *err = "no CUDA device";
      return false;
    }
    prof_ = getenv("AV1C_GPU_PROF") ? atoi(getenv("AV1C_GPU_PROF")) : 0;
    if (prof_ > 1) split_ = ~0u;
    else if (getenv("AV1C_GPU_SPLIT")) split_ = (unsigned)atoi(getenv("AV1C_GPU_SPLIT"));
    const size_t units = (size_t)geo_.nbx[0] * geo_.nby[0];
    for (int pl = 0; pl < 3; pl++) {
      const size_t n = (size_t)layout_.p[pl].stride * layout_.p[pl].rows;
      plane_bytes_[pl] = n;
      src_[pl] = alloc<uint8_t>(n);
      for (auto& pic : pic_) pic[pl] = alloc<uint8_t>(n);
      for (Out& o : outs_) {
        o.coef[pl] = alloc<int16_t>(n);
        o.eob[pl] = alloc<uint16_t>(units);
      }
    }
    for (int i = 0; i < 4; i++) {
      fw_[i] = alloc<int32_t>(plane_bytes_[0]);
      ftmp_[i] = alloc<int32_t>(plane_bytes_[0]);
    }
    for (int i = 0; i < 2; i++) {
      cw_[i] = alloc<int32_t>(plane_bytes_[1]);
      ctmp_[i] = alloc<int32_t>(plane_bytes_[1]);
    }
    const int top = geo_.nlev - 1, W = 2 * TOP_RANGE_MAX + 1;
    topcost_ = alloc<int32_t>((size_t)geo_.nbx[top] * geo_.nby[top] * W * W);
    if (geo_.nlev >= 3) {
      widecost_ = alloc<uint32_t>((size_t)geo_.nbx[top - 1] * geo_.nby[top - 1] * (2 * WIDE_RANGE_MAX + 1) * 5);
      qmv_ = alloc<int16_t>((size_t)geo_.nbx[top - 2] * geo_.nby[top - 2] * 2);
    }
    colsse_ = alloc<uint32_t>((size_t)layout_.p[0].stride * geo_.nby[0]);
    for (int k = 1; k < geo_.nlev; k++) {
      cur_[k] = alloc<uint8_t>((size_t)geo_.w[k] * geo_.h[k]);
      ref_[k] = alloc<uint8_t>((size_t)geo_.w[k] * geo_.h[k]);
      ref2_[k] = alloc<uint8_t>((size_t)geo_.w[k] * geo_.h[k]);
    }
    for (int k = 0; k < geo_.nlev; k++) {
      lvmv_[k] = alloc<int16_t>((size_t)geo_.nbx[k] * geo_.nby[k] * 2);
      lvmv2_[k] = alloc<int16_t>((size_t)geo_.nbx[k] * geo_.nby[k] * 2);
    }
    for (int k = 0; k < 4; k++) nodes_[k] = alloc<IkNode>((size_t)geo_.mbx[k] * geo_.mby[k]);
    for (Out& o : outs_) {
      o.blk = alloc<uint8_t>(units);
      o.tx = alloc<uint8_t>(units);
      o.mv = alloc<int16_t>(units * 2);
      o.sad = alloc<uint32_t>(units);
      o.refi = alloc<uint8_t>(units);
      o.mv2 = alloc<int16_t>(units * 2);
      cudaEventCreateWithFlags(&o.computed, cudaEventDisableTiming);
      cudaEventCreateWithFlags(&o.fetched, cudaEventDisableTiming);
    }
    cudaEventCreateWithFlags(&uploaded_, cudaEventDisableTiming);
    cudaStreamCreate(&work_);
    cudaStreamCreate(&fetch_);
    for (auto& f : field_) f = alloc<int16_t>(units * 2);
    for (auto& f : field2_) f = alloc<int16_t>(units * 2);
    for (auto& f : fref_) f = alloc<uint8_t>(units);
    psad_ = alloc<uint32_t>(units * IK_CANDS);
    lft_ = alloc<uint8_t>(units);
    lfc_ = alloc<uint8_t>(units);
    txcost_ = alloc<int64_t>(units * 4);
    scan_ = alloc<uint16_t>(ScanTables::INV_SIZE);
    // CDEF
    for (int pl = 0; pl < 3; pl++) deblocked_[pl] = alloc<uint8_t>(plane_bytes_[pl]);
    cdef_skip_ = alloc<uint8_t>(units);
    cdef_sse_ = alloc<uint32_t>(units * CDEF_MAX_SETS);
    sbs_ = (size_t)((geo_.nbx[0] + 7) >> 3) * ((geo_.nby[0] + 7) >> 3);
    for (Out& o : outs_) o.cdef_idx = alloc<uint8_t>(sbs_);
    sbq_ = alloc<int32_t>(sbs_ * 3);
    sbq_host_.resize(sbs_ * 3);
    // Intra blocks in inter frames.
    for (Out& o : outs_) o.intra = alloc<uint8_t>(units);
    // Interpolation filters.
    for (Out& o : outs_) o.filt = alloc<uint8_t>(units + 1);
    fcost_ = alloc<int64_t>((sbs_ + 1) * IK_FILT_SUMS);
    icand_ = alloc<uint8_t>(units);
    iwave_ = alloc<uint8_t>(units);
    inw_ = alloc<uint8_t>((size_t)(layout_.p[0].stride >> 6) * (layout_.p[0].rows >> 6));
    isad_ = alloc<uint16_t>(units * 8);
    ucost_ = alloc<int64_t>(units);
    for (int pl = 0; pl < 3; pl++) ipred_[pl] = alloc<uint8_t>(plane_bytes_[pl]);
    // The motion field.
    for (auto& v : mfs_ref_) v = alloc<uint8_t>(units);
    for (auto& v : mfs_mv_) v = alloc<int16_t>(units * 2);
    mf_key_ = alloc<uint32_t>(units);
    for (Out& o : outs_) o.mf = alloc<int16_t>(units * 4);
    if (failed_) {
      *err = "out of GPU memory";
      return false;
    }
    const ScanTables& st = scan_tables();
    cudaMemcpy(scan_, st.inv, sizeof(st.inv), cudaMemcpyHostToDevice);

    if (cudaGetLastError() != cudaSuccess) {
      *err = "CUDA setup failed";
      return false;
    }
    return true;
  }

  const char* name() const override { return "cuda"; }
  bool needs_recon() const override { return false; }

  void begin(const Frame& src, const Frame& ref, bool ref_is_last_output, const InterParams& p,
             InterData& d, Frame* recon) override {
    const auto tb = std::chrono::steady_clock::now();
    tick();
    set_ ^= 1;
    Out& o = outs_[set_];
    if (o.d) {
      fprintf(stderr, "error: more than two frames in the CUDA stage\n");
      exit(1);
    }
    InterCtx c;
    init_inter_ctx(c, p, geo_, layout_);
    ctx_ = &c;
    if (p.sb_q) {
      fill_sbq(p, sbq_host_);
      up(sbq_, sbq_host_.data(), sbq_host_.size() * sizeof(int32_t));
      c.sbq = sbq_;
    }
    // Uploads queue behind the kernels of the frame before.
    // With pic_out >= 0 the encoder names the pictures of the frame.
    if (p.pic_out >= 0) out_ = p.pic_ref;
    if (!ref_is_last_output)
      for (int pl = 0; pl < 3; pl++) up(pic_[out_][pl], ref.p[pl].data.data(), plane_bytes_[pl]);
    const int in = out_;
    out_ = p.pic_out >= 0 ? p.pic_out : out_ ^ 1;
    for (int pl = 0; pl < 3; pl++) {
      if (device_src_[pl]) {
        c.src[pl] = device_src_[pl];
        device_src_[pl] = nullptr;
      } else {
        up(src_[pl], src.p[pl].data.data(), plane_bytes_[pl]);
        c.src[pl] = src_[pl];
      }
      c.ref[pl] = pic_[in][pl];
      c.rec[pl] = pic_[out_][pl];
      c.coef[pl] = o.coef[pl];
      c.eob[pl] = o.eob[pl];
    }
    for (int i = 0; i < 4; i++) {
      c.fw[i] = fw_[i];
      c.ftmp[i] = ftmp_[i];
    }
    for (int i = 0; i < 2; i++) {
      c.cw[i] = cw_[i];
      c.ctmp[i] = ctmp_[i];
    }
    c.topcost = topcost_;
    c.widecost = widecost_;
    c.qmv = qmv_;
    c.colsse = colsse_;
    for (int k = 0; k < geo_.nlev; k++) {
      c.lv[k].cur = k ? cur_[k] : c.src[0];
      c.lv[k].ref = k ? ref_[k] : c.ref[0];
      c.lv[k].mv = lvmv_[k];
    }
    for (int k = 0; k < 4; k++) c.nodes[k] = nodes_[k];
    c.blk = o.blk;
    c.tx = o.tx;
    c.mv = o.mv;
    for (int i = 0; i < 3; i++) c.field[i] = field_[i];
    c.sad = o.sad;
    c.psad = psad_;
    c.lft = lft_;
    c.lfc = lfc_;
    c.txcost = txcost_;
    for (int n = 2; n < 7; n++) c.iscan[n] = scan_ + ScanTables::inv_offset(n);
    // CDEF: the frame is built in a buffer of its own and filtered into the
    // one that becomes the reference.
    if (c.cdef_on)
      for (int pl = 0; pl < 3; pl++) {
        c.cdef[pl] = c.rec[pl];
        c.rec[pl] = deblocked_[pl];
      }
    // Loop restoration: CDEF writes a buffer of its own, and the filter the
    // picture.
    if (c.lr_on) {
      if (!lr_part_) {
        const size_t units = (size_t)lr_units_max(c.width, c.height);
        for (int pl = 0; pl < 3; pl++) lr_in_[pl] = alloc<uint8_t>(plane_bytes_[pl]);
        lr_part_ = alloc<int64_t>((size_t)3 * c.w8 * c.h8 * LR_PART);
        lr_sum_ = alloc<int64_t>(3 * units * LR_SUM);
        for (Out& s : outs_) {
          for (int pl = 0; pl < 3; pl++) s.lr_unit[pl] = alloc<LrUnit>(units);
          s.lr_ftype = alloc<uint8_t>(4);
          if (cudaMallocHost((void**)&s.lr_ftype_host, 8) != cudaSuccess) failed_ = true;
        }
        if (failed_) {
          fprintf(stderr, "error: out of GPU memory\n");
          exit(1);
        }
      }
      for (int pl = 0; pl < 3; pl++) {
        if (c.cdef_on) {
          c.lr_dst[pl] = c.cdef[pl];
          c.cdef[pl] = lr_in_[pl];
        } else {
          c.lr_dst[pl] = c.rec[pl];
          c.rec[pl] = deblocked_[pl];
        }
        c.lr_unit[pl] = o.lr_unit[pl];
      }
      c.lr_ftype = o.lr_ftype;
      c.lr_part = lr_part_;
      c.lr_sum = lr_sum_;
      c.lr_units_max = lr_units_max(c.width, c.height);
    }
    c.cdef_skip = cdef_skip_;
    c.cdef_sse = cdef_sse_;
    c.cdef_idx = o.cdef_idx;
    c.imode = o.intra;
    c.icand = icand_;
    c.iwave = iwave_;
    c.inw = inw_;
    c.isad = isad_;
    c.ucost = ucost_;
    for (int pl = 0; pl < 3; pl++) c.ipred[pl] = ipred_[pl];
    if (p.refs > 1) {  // refs
      for (int pl = 0; pl < 3; pl++) c.ref2[pl] = pic_[p.pic_ref2][pl];
      c.refi = o.refi;
      c.mv2 = o.mv2;
      for (int i = 0; i < 3; i++) c.fref[i] = fref_[i];
      for (int i = 0; i < 3; i++) c.field2[i] = field2_[i];
      for (int k = 0; k < geo_.nlev; k++) {
        c.lv2ref[k] = k ? ref2_[k] : c.ref2[0];
        c.lv2mv[k] = lvmv2_[k];
      }
    }

    if (c.mf_on) {  // the motion field
      for (int s = 0; s < c.mf_n; s++) {
        c.mf_src_ref[s] = mfs_ref_[p.mf_src[s].pic];
        c.mf_src_mv[s] = mfs_mv_[p.mf_src[s].pic];
      }
      c.mf_key = mf_key_;
      c.mf = o.mf;
      c.mf_save_ref = mfs_ref_[out_];
      c.mf_save_mv = mfs_mv_[out_];
    }

    const size_t units = (size_t)c.w8 * c.h8;
    if (p.any_tx_types()) {  // transform types; the buffers are made when first used
      if (!tcost_) {
        for (auto& t : tcol_) t = alloc<int32_t>(plane_bytes_[0]);
        tcost_ = alloc<int64_t>((size_t)layout_.p[0].rows * c.w8 * IK_TXT_MAX);
        for (Out& s : outs_) s.txt = alloc<uint8_t>(units);
        txt_scan_ = alloc<uint16_t>(2 * TxTypeTables::SCAN_SIZE);
        if (failed_) {
          fprintf(stderr, "error: out of GPU memory\n");
          exit(1);
        }
        const TxTypeTables& tt = tx_type_tables();
        cudaMemcpy(txt_scan_, tt.inv_mrow, sizeof(tt.inv_mrow), cudaMemcpyHostToDevice);
        cudaMemcpy(txt_scan_ + TxTypeTables::SCAN_SIZE, tt.inv_mcol, sizeof(tt.inv_mcol), cudaMemcpyHostToDevice);
      }
      c.txt = o.txt;
      for (int k = 0; k < 4; k++) c.tcol[k] = tcol_[k];
      c.tcost = tcost_;
      for (int n = 2; n <= 4; n++) {
        c.iscan_mrow[n] = txt_scan_ + TxTypeTables::scan_offset(n);
        c.iscan_mcol[n] = txt_scan_ + TxTypeTables::SCAN_SIZE + TxTypeTables::scan_offset(n);
      }
    }
    // Interpolation filters: the frame's, unless it chooses them.
    d.filt[units] = (uint8_t)c.filt;
    if (inter_filt_chosen(p)) {
      c.ifilt = o.filt;
      c.fcost = fcost_;
    }
    if (p.fuzz_seed) {
      fuzz_decisions(p, d);
      up(o.blk, d.blk.data(), units);
      if (p.refs > 1) up(o.refi, d.ref.data(), units);
      up(o.mv, d.mv.data(), units * 2 * sizeof(int16_t));
      if (c.comp) up(o.mv2, d.mv2.data(), units * 2 * sizeof(int16_t));
      if (p.intra) up(o.intra, d.intra.data(), units);
      cudaMemsetAsync(o.sad, 0, units * sizeof(uint32_t), work_);
    }
    cudaEventRecord(uploaded_, work_);
    tock(PH_UPLOAD);
    group_phase_ = p.fuzz_seed == 0 ? 0 : IK_PHASE_RESIDUAL;
    ik_frame(c, p.share_passes, p.fuzz_seed == 0, *this, p.hold != 0);
    cudaEventRecord(o.computed, work_);
    if (p.hold) {
      held_ = c;
      held_out_ = &o;
    }

    // The results follow on the other stream once the kernels are done.
    cudaStreamWaitEvent(fetch_, o.computed, 0);
    if (!p.fuzz_seed) {
      down(d.blk.data(), o.blk, units);
      down(d.mv.data(), o.mv, units * 2 * sizeof(int16_t));
      if (p.refs > 1) down(d.ref.data(), o.refi, units);
      if (c.comp) down(d.mv2.data(), o.mv2, units * 2 * sizeof(int16_t));
    }
    down(d.tx.data(), o.tx, units);
    down(d.sad.data(), o.sad, units * sizeof(uint32_t));
    if (!p.hold) down_filters(c, o, d);
    o.lr_on = c.lr_on && !p.hold;
    if (p.intra) down(d.intra.data(), o.intra, units);
    if (c.mf_on) down(d.mf.data(), o.mf, units * 4 * sizeof(int16_t));
    if (c.txt) down(d.txt.data(), o.txt, units);
    if (c.ifilt) down(d.filt.data(), o.filt, units + 1);
    for (int pl = 0; pl < 3; pl++) {
      down(d.coef[pl].data(), o.coef[pl], plane_bytes_[pl] * sizeof(int16_t));
      down(d.eob[pl].data(), o.eob[pl], units * sizeof(uint16_t));
      // A held frame: the one before the filters.
      if (recon) down(recon->p[pl].data.data(), p.hold ? c.rec[pl] : pic_[out_][pl], plane_bytes_[pl]);
    }
    cudaEventRecord(o.fetched, fetch_);
    o.d = &d;
    // The Windows driver queues work until something waits for it; asking for
    // the state of a stream makes it start now.
    cudaStreamQuery(fetch_);
    const auto t1 = std::chrono::steady_clock::now();
    // src and ref belong to the caller: stay until they are on the device.
    check(cudaEventSynchronize(uploaded_));
    const auto t2 = std::chrono::steady_clock::now();
    wait_ms_[0] += std::chrono::duration<double, std::milli>(t1 - tb).count();
    wait_ms_[1] += std::chrono::duration<double, std::milli>(t2 - t1).count();
  }

  void finish(InterData& d) override {
    Out* o = nullptr;
    for (Out& s : outs_)
      if (s.d == &d) o = &s;
    if (!o) return;
    o->d = nullptr;
    const auto tf = std::chrono::steady_clock::now();
    check(cudaEventSynchronize(o->fetched));
    wait_ms_[2] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf).count();
    if (o->lr_on)
      for (int pl = 0; pl < 3; pl++) d.lr.p.type[pl] = o->lr_ftype_host[pl];
    uint64_t sad = 0;
    for (int uy = 0; uy < d.h8; uy++)
      for (int ux = 0; ux < d.w8; ux++) {
        const size_t u = (size_t)uy * d.w8 + ux;
        const int mask = (1 << (d.blk[u] - 3)) - 1;
        if (!(ux & mask) && !(uy & mask)) sad += d.sad[u];
      }
    d.luma_sad = sad;
    if (prof_) {
      const auto t1 = std::chrono::steady_clock::now();
      ms_[PH_DOWNLOAD] += std::chrono::duration<double, std::milli>(t1 - t0_).count();
    }
    frames_++;
  }

  // What the loop filters leave for the host.
  template <class O>  // Out, which is declared further down
  void down_filters(const InterCtx& c, O& o, InterData& d) {
    if (c.cdef_on && c.cdef_bits) down(d.cdef_idx.data(), o.cdef_idx, sbs_);
    if (c.lr_on) {
      for (int pl = 0; pl < 3; pl++)
        down(d.lr.unit[pl].data(), o.lr_unit[pl], (size_t)c.lr_cols[pl] * c.lr_rows[pl] * sizeof(LrUnit));
      cudaMemcpyAsync(o.lr_ftype_host, o.lr_ftype, 4, cudaMemcpyDeviceToHost, fetch_);
    }
  }

  void set_lf_levels(const int level[4]) override {
    for (int i = 0; i < 4; i++) held_.lf[i] = lf_limits(level[i]);
  }
  void resume(InterData& d, Frame* recon, bool keep) override {
    const InterCtx& c = held_;
    Out& o = *held_out_;
    const size_t units = (size_t)c.w8 * c.h8;
    // The picture as the caller left it, and what the filters need of its blocks.
    up(c.lft, d.lf_tx.data(), units);
    up(c.lfc, d.lf_ctx.data(), units);
    up(c.cdef_skip, d.cdef_skip.data(), units);
    if (c.mf_on) {
      up(c.mf_save_ref, d.mf_ref.data(), units);
      up(c.mf_save_mv, d.mf_mv.data(), units * 2 * sizeof(int16_t));
    }
    for (int pl = 0; pl < 3; pl++) up(c.rec[pl], recon->p[pl].data.data(), plane_bytes_[pl]);
    ctx_ = &c;
    group_phase_ = IK_PHASE_RESIDUAL + 1;
    ik_frame_filters(c, *this, true);
    cudaEventRecord(o.computed, work_);
    cudaStreamWaitEvent(fetch_, o.computed, 0);
    down_filters(c, o, d);
    if (keep)
      for (int pl = 0; pl < 3; pl++) down(recon->p[pl].data.data(), pic_[out_][pl], plane_bytes_[pl]);
    cudaEventRecord(o.fetched, fetch_);
    cudaStreamQuery(fetch_);
    check(cudaEventSynchronize(o.fetched));
    if (c.lr_on)
      for (int pl = 0; pl < 3; pl++) d.lr.p.type[pl] = o.lr_ftype_host[pl];
  }

  bool set_device_source(const uint8_t* const plane[3]) override {
    for (int pl = 0; pl < 3; pl++) device_src_[pl] = plane[pl];
    return true;
  }
  bool fetch_device_source(const uint8_t* const plane[3], Frame& host) override {
    for (int pl = 0; pl < 3; pl++)
      if (cudaMemcpy(host.p[pl].data.data(), plane[pl], plane_bytes_[pl], cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    return true;
  }

  // The interface ik_frame drives: one kernel launch per step.
  template <class Step>
  void operator()(Step step, int w, int h) {
    if (w <= 0 || h <= 0) return;
    const dim3 block(8, 8);
    const dim3 grid((w + 7) / 8, (h + 7) / 8);
    if (prof_ > 1) cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    grid_kernel<Step><<<grid, block, 0, work_>>>(*ctx_, step, w, h);
    if (prof_ > 1) {
      cudaDeviceSynchronize();
      step_ms_[typeid(Step).name()] +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
  }
  // A group is one kernel launch with a block of `threads` threads per cell.
  template <class... Step>
  void group(int threads, int cx, int cy, const IkPart<Step>&... part) {
    if (cx <= 0 || cy <= 0) return;
    if (split_ >> group_phase_ & 1) {
      ((*this)(part.step, part.w, part.h), ...);
      return;
    }
    group_kernel<Step...><<<dim3(cx, cy), dim3(threads), 0, work_>>>(*ctx_, part...);
  }
  void phase(int i) {
    group_phase_ = i + 1;
    tock(i);
  }
  // Intra blocks in inter frames: see ik_intra_frame. One kernel runs all the
  // waves of a round; split, every part of every wave is a kernel.
  void enter(int i) { group_phase_ = i; }
  template <class... Step>
  void waves(int threads, int cx, int cy, const uint8_t* count, int max_waves,
             const IkPart<Step>&... part) {
    if (cx <= 0 || cy <= 0) return;
    if (split_ >> group_phase_ & 1) {
      for (int wave = 1; wave <= max_waves; wave++)
        ((*this)(IkAtWave<Step>{part.step, wave}, part.w, part.h), ...);
      return;
    }
    wave_kernel<Step...><<<dim3(cx, cy), dim3(threads), 0, work_>>>(*ctx_, count, cx, part...);
  }

 private:
  enum { PH_UPLOAD = IK_PHASES, PH_DOWNLOAD, PHASES };
  template <class T>
  T* alloc(size_t n) {
    void* p = nullptr;
    const size_t bytes = (n * sizeof(T) + 7) & ~(size_t)7;  // whole words: see ik_run
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
      failed_ = true;
      return nullptr;
    }
    cudaMemset(p, 0, bytes);
    allocs_.push_back(p);
    return (T*)p;
  }
  // Page-locks a host buffer the first time it is seen, so that copies to and
  // from it go straight to the device and those queued by begin() do not wait.
  void pin(const void* p, size_t bytes) {
    if (bytes == 0) return;
    size_t& have = pinned_[p];
    if (have >= bytes) return;
    if (have) cudaHostUnregister((void*)p);
    if (pinned_.size() > 64 || cudaHostRegister((void*)p, bytes, cudaHostRegisterDefault) != cudaSuccess) {
      cudaGetLastError();
      pinned_.erase(p);
      return;
    }
    have = bytes;
  }
  void up(void* dst, const void* src, size_t bytes) {
    pin(src, bytes);
    cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, work_);
  }
  void down(void* dst, const void* src, size_t bytes) {
    pin(dst, bytes);
    cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, fetch_);
  }
  static void check(cudaError_t e) {
    if (e == cudaSuccess && cudaGetLastError() == cudaSuccess) return;
    fprintf(stderr, "error: a CUDA kernel failed\n");
    exit(1);
  }
  void tick() {
    if (prof_) t0_ = std::chrono::steady_clock::now();
  }
  void tock(int phase) {
    if (!prof_) return;
    cudaDeviceSynchronize();
    const auto t1 = std::chrono::steady_clock::now();
    ms_[phase] += std::chrono::duration<double, std::milli>(t1 - t0_).count();
    t0_ = t1;
  }

  InterGeometry geo_;
  Frame layout_;
  std::vector<void*> allocs_;
  std::unordered_map<const void*, size_t> pinned_;  // host buffers registered with CUDA
  bool failed_ = false;
  int prof_ = 0;  // AV1C_GPU_PROF: 1 times the phases, 2 also every kind of step
  // Bit i: the parts of the groups of phase i run as kernels of their own
  // instead of as one kernel per group. One kernel saves the launches, but
  // its blocks of threads are sized for the heaviest part. Measured at 1080p
  // on an RTX 3090 Ti, one kernel is faster for the block size decision and
  // the sharing passes (2-4% of the frame rate together) and slower for the
  // residual (-4%); for the rest it makes no difference. AV1C_GPU_SPLIT
  // overrides the choice.
  unsigned split_ = 1u << IK_PHASE_PYRAMID | 1u << IK_PHASE_SEARCH | 1u << IK_PHASE_REFINE |
                    1u << IK_PHASE_RESIDUAL;
  int group_phase_ = 0;
  std::map<std::string, double> step_ms_;
  int out_ = 0;  // index in pic_ of the last reconstruction
  size_t plane_bytes_[3] = {0, 0, 0};
  uint8_t* src_[3] = {};
  const uint8_t* device_src_[3] = {};  // set_device_source: the source of the next frame
  uint8_t* pic_[INTER_PICS][3] = {};
  uint8_t* cur_[5] = {};
  uint8_t* ref_[5] = {};
  uint8_t* ref2_[5] = {};  // pyramid of reference 1 (search2)
  int16_t* lvmv_[5] = {};
  int16_t* lvmv2_[5] = {};
  IkNode* nodes_[4] = {};
  // The results of a frame on the device, and what tells when they are
  // computed and when they have reached the host.
  struct Out {
    uint8_t* blk = nullptr;
    uint8_t* tx = nullptr;
    int16_t* mv = nullptr;
    uint32_t* sad = nullptr;
    uint8_t* intra = nullptr;  // intra blocks in inter frames: InterData::intra
    uint8_t* refi = nullptr;  // InterData::ref
    int16_t* mv2 = nullptr;   // InterData::mv2
    int16_t* coef[3] = {};
    uint16_t* eob[3] = {};
    cudaEvent_t computed = nullptr, fetched = nullptr;
    InterData* d = nullptr;  // where they go, until finish()
    uint8_t* cdef_idx = nullptr;  // CDEF: strength set per superblock
    int16_t* mf = nullptr;        // InterData::mf
    // Loop restoration: the units, the types of the planes and where those go.
    LrUnit* lr_unit[3] = {};
    uint8_t* lr_ftype = nullptr;
    uint8_t* lr_ftype_host = nullptr;  // page-locked
    int lr_on = 0;
    uint8_t* txt = nullptr;       // transform types: InterData::txt
    uint8_t* filt = nullptr;      // InterData::filt
  };
  Out outs_[2];
  int set_ = 0;  // index in outs_ of the frame begun last
  cudaStream_t work_ = nullptr, fetch_ = nullptr;
  cudaEvent_t uploaded_ = nullptr;
  int16_t* field_[3] = {};
  int16_t* field2_[3] = {};
  uint8_t* fref_[3] = {};  // refs
  uint32_t* psad_ = nullptr;
  uint8_t* lft_ = nullptr;
  uint8_t* lfc_ = nullptr;
  int64_t* txcost_ = nullptr;
  int32_t* fw_[4] = {};
  int32_t* ftmp_[4] = {};
  int32_t* cw_[2] = {};
  int32_t* ctmp_[2] = {};
  int32_t* topcost_ = nullptr;
  uint32_t* widecost_ = nullptr;
  int16_t* qmv_ = nullptr;
  uint32_t* colsse_ = nullptr;
  const InterCtx* ctx_ = nullptr;
  InterCtx held_;            // the frame that waits for resume()
  Out* held_out_ = nullptr;  // and its results
  uint16_t* scan_ = nullptr;
  // CDEF
  uint8_t* deblocked_[3] = {};  // the frame before the filter
  uint8_t* cdef_skip_ = nullptr;
  uint32_t* cdef_sse_ = nullptr;
  size_t sbs_ = 0;  // superblocks of a frame
  int32_t* sbq_ = nullptr;         // InterCtx::sbq
  std::vector<int32_t> sbq_host_;  // what is uploaded to it
  // Intra blocks in inter frames.
  uint8_t* icand_ = nullptr;
  uint8_t* iwave_ = nullptr;
  uint8_t* inw_ = nullptr;
  uint16_t* isad_ = nullptr;
  int64_t* ucost_ = nullptr;
  uint8_t* ipred_[3] = {};
  // The motion field: what the frame of each picture saved.
  uint8_t* mfs_ref_[INTER_PICS] = {};
  int16_t* mfs_mv_[INTER_PICS] = {};
  uint32_t* mf_key_ = nullptr;
  // Loop restoration.
  uint8_t* lr_in_[3] = {};  // the frame after CDEF
  int64_t* lr_part_ = nullptr;
  int64_t* lr_sum_ = nullptr;
  // Transform types, allocated when first used.
  int32_t* tcol_[4] = {};
  int64_t* tcost_ = nullptr;
  uint16_t* txt_scan_ = nullptr;  // TxTypeTables::inv_mrow, then inv_mcol
  int64_t* fcost_ = nullptr;  // InterCtx::fcost
  std::chrono::steady_clock::time_point t0_;
  double ms_[PHASES] = {};
  double wait_ms_[3] = {};  // host time in begin() before and in its wait, and in finish()
  int frames_ = 0;
};

}  // namespace

std::unique_ptr<InterStage> make_inter_gpu(int width, int height, std::string* err) {
  std::unique_ptr<InterGpu> g(new InterGpu(width, height));
  if (!g->init(err)) return nullptr;
  return g;
}

}  // namespace av1c
