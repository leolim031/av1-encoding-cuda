// The pixel stages of an inter frame: motion search with block size decision,
// then prediction, transform, quantization and reconstruction. The work
// itself is in inter_kernels.h; this is the interface of the two drivers,
// one that runs it on CPU threads and one that runs it in CUDA kernels.
#pragma once
#include <memory>
#include <string>

#include "../common/frame.h"
#include "common.h"

namespace av1c {

struct InterCtx;

struct InterParams {
  int width = 0, height = 0;  // visible luma size
  int mi_cols = 0, mi_rows = 0;
  int dc_q = 0, ac_q = 0;
  int min_block_log2 = 3, max_block_log2 = 6;
  float lambda = 0;           // SAD-domain Lagrange multiplier
  int round_q8 = QUANT_ROUND_INTER;  // quantizer rounding offset in 1/256 of a step
  int lf_level[4] = {0, 0, 0, 0};    // deblocking: luma vertical and horizontal edges, U, V

  int spread_passes = 1;      // passes that spread whole-sample vectors after the pyramid search
  int wide_range = 16;        // range of the wide search, in samples of its level (at most
                              // WIDE_RANGE_MAX); 0: none
  int share_passes = 3;       // passes of motion vector sharing between neighbours
  int tx_select = 1;          // luma transform size: 0 largest, 1 by estimated cost, 2 smallest
  float tx_lambda = 0.06f;    // Lagrange multiplier of that estimate, in squared quantizer steps
  int threads = 1;
  uint32_t fuzz_seed = 0;     // random block sizes and motion vectors when non-zero
  uint64_t frame_index = 0;
};

class InterStage {
 public:
  virtual ~InterStage() {}
  virtual const char* name() const = 0;

  // Fills d for the frame src predicted from ref. ref_is_last_output says that
  // ref is the reconstruction this object produced for its previous frame.
  // recon receives the reconstruction; it may be null when the caller does
  // not need it and the driver can work without (see needs_recon).
  // begin() may return before the work is done; d and recon are complete, and
  // may be read, after finish(d). src and ref are only used during begin().
  // A frame may be begun before the one before it is finished, but not before
  // the one before that is.
  virtual void begin(const Frame& src, const Frame& ref, bool ref_is_last_output,
                     const InterParams& p, InterData& d, Frame* recon) = 0;
  virtual void finish(InterData& d) = 0;
  void run(const Frame& src, const Frame& ref, bool ref_is_last_output, const InterParams& p,
           InterData& d, Frame* recon) {
    begin(src, ref, ref_is_last_output, p, d, recon);
    finish(d);
  }
  virtual bool needs_recon() const = 0;
};

std::unique_ptr<InterStage> make_inter_cpu(int width, int height);
// Returns null and sets err when CUDA cannot be used.
std::unique_ptr<InterStage> make_inter_gpu(int width, int height, std::string* err);

// ---- shared by the drivers -------------------------------------------------------

enum { TOP_RANGE = 8 };  // search range of the top pyramid level, in its samples
enum { WIDE_RANGE_MAX = 24 };

// Sizes of the pyramid levels and merge levels of a frame.
struct InterGeometry {
  int nlev = 0;
  int w[5], h[5], nbx[5], nby[5];  // pyramid levels
  int mbx[4], mby[4];              // merge nodes per level
  InterGeometry(int width, int height);
};

// Sets the parameters and sizes of c; the caller sets the buffer pointers.
void init_inter_ctx(InterCtx& c, const InterParams& p, const InterGeometry& g, const Frame& layout);

// Random block sizes and motion vectors, for bitstream conformance tests.
void fuzz_decisions(const InterParams& p, InterData& d);

}  // namespace av1c
