// The pixel stages of an inter frame: motion search with block size decision,
// then prediction, transform, quantization and reconstruction. The work
// itself is in inter_kernels.h; this is the interface of the two drivers,
// one that runs it on CPU threads and one that runs it in CUDA kernels.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "../av1/cdef.h"
#include "../common/frame.h"
#include "common.h"

namespace av1c {

struct InterCtx;

struct InterParams {
  int width = 0, height = 0;  // visible luma size
  int mi_cols = 0, mi_rows = 0;
  int dc_q = 0, ac_q = 0;
  const uint8_t* sb_q = nullptr;  // per superblock: its quantizer index, when superblocks
                                  // have quantizers of their own; dc_q and ac_q are then
                                  // those the multipliers below relate to
  int min_block_log2 = 3, max_block_log2 = 6;
  float lambda = 0;           // SAD-domain Lagrange multiplier
  int round_q8 = QUANT_ROUND_INTER;  // quantizer rounding offset in 1/256 of a step
  int round_hi_q8 = QUANT_ROUND_INTER_HIGH;  // the same between two levels that are not zero
  float rd_zero = 0.11f;      // a transform block whose levels cost more than they gain is
                              // coded as all zero: Lagrange multiplier of that choice, in
                              // squared quantizer steps; 0: off
  int lf_level[4] = {0, 0, 0, 0};    // deblocking: luma vertical and horizontal edges, U, V

  int spread_passes = 1;      // passes that spread whole-sample vectors after the pyramid search
  int wide_range = 16;        // range of the wide search, in samples of its level (at most
                              // WIDE_RANGE_MAX); 0: none
  int share_passes = 3;       // passes of motion vector sharing between neighbours
  int tx_select = 1;          // luma transform size: 0 largest, 1 by estimated cost, 2 smallest
  float tx_lambda = 0.06f;    // Lagrange multiplier of that estimate, in squared quantizer steps
  int rd_decide = 0;          // block sizes and shared vectors are chosen by what they cost to
                              // code (ik_unit_cost), not by SAD
  float mode_lambda = 0.08f;  // Lagrange multiplier of that cost, in squared quantizer steps
  int mode_block_bits = 6;    // bits a block is taken to cost beyond its vector and its levels
  int threads = 1;
  ThreadPool* pool = nullptr; // runs the steps of the CPU driver; null: one thread
  uint32_t fuzz_seed = 0;     // random block sizes and motion vectors when non-zero
  uint64_t frame_index = 0;
  // CDEF
  CdefParams cdef;            // the filter after deblocking; with several strength sets
                              // the stage picks one per superblock (InterData::cdef_idx)

  // Intra blocks in inter frames (intra_kernels.h).
  int intra = 0;              // blocks may be intra blocks
  int intra_force = 0;        // test: about one block in this many is made an intra block
  int intra_rounds = 2;       // rounds of trials; a candidate waits for those it predicts from
  int intra_waves = 15;       // the most waves of a superblock in a round
  int intra_max_bl = 6;       // log2 of the side of the largest block that is tried
  int intra_bias = 12;        // half bits an intra block is taken to cost beyond its coefficients
  float intra_lambda = 0.06f; // Lagrange multiplier of the trials, in squared quantizer steps
  float intra_gate = 1.0f;    // a block is tried when its intra SAD is below this times its inter SAD
  float intra_min = 0;        // and its inter SAD per sample is at least this many quantizer steps
  int tile_w8 = 0, tile_h8 = 0;  // size of a tile in 8x8 units (0: the frame is one tile)

  // The second reference of the frame.
  int refs = 1;                // references a block chooses from: 1 or 2
  const Frame* ref2 = nullptr; // host copy of reference 1, for a driver that
                               // needs_recon()
  int ref2_scale = 0;          // it is ref2_scale / ref2_den times as far away in time as
  int ref2_den = 1;            // the first reference, negative when the frame lies between
                               // the two; ref2_scale 0: do not try scaled vectors
  float ref2_bias = 0;         // bits it must save to be chosen
  int comp = 0;                // with two references: a block may predict from the mean of both
  float comp_bias = 0;         // bits that must save
  int search2 = 0;             // reference 1 gets a motion search of its own
  int comp_share = 0;          // sharing passes after the compound decision, in which
                               // blocks also take the vector pairs of compound neighbours
  // A stage that keeps its pictures (the CUDA driver) has INTER_PICS of them
  // and the encoder names those of the frame: reference 0 is in pic_ref
  // (begin() uploads it there unless ref_is_last_output, which then means
  // "the stage has it"), reference 1 is in pic_ref2 and the reconstruction
  // goes to pic_out. With pic_out < 0 the stage alternates between two
  // pictures.
  int pic_ref = 0, pic_ref2 = 0, pic_out = -1;
};
enum { INTER_PICS = 5 };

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

  // The source of the next begin() is in device memory already: planes in
  // the layout of Frame with their margins filled (DeviceFrame). The driver
  // reads them there, and until finish(), instead of taking the frame it is
  // given. False when the driver cannot: only the CUDA driver can.
  virtual bool set_device_source(const uint8_t* const plane[3]) { return false; }
  // Copies such planes into a frame on the host.
  virtual bool fetch_device_source(const uint8_t* const plane[3], Frame& host) { return false; }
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

// The table InterCtx::sbq points to, for the quantizers p.sb_q.
void fill_sbq(const InterParams& p, std::vector<int32_t>& table);

// Random block sizes and motion vectors, for bitstream conformance tests.
void fuzz_decisions(const InterParams& p, InterData& d);

}  // namespace av1c
