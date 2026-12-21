// Frame-level AV1 encoder: turns pictures into temporal units and keeps the
// reconstruction that a conforming decoder will produce.
#pragma once
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include "../av1/obu.h"
#include "../common/frame.h"

namespace av1c {

enum PartitionPolicy {
  PARTITION_POLICY_FIXED = 0,     // every block is max_block_log2 where it fits
  PARTITION_POLICY_VARIANCE = 1,  // split blocks whose source variance is high
};

struct EncoderConfig {
  int width = 0, height = 0;
  int fps_num = 30, fps_den = 1;
  bool full_range = false;
  int base_q_idx = 100;
  int bitrate_kbps = 0;    // target average bit rate; 0: constant quantizer (base_q_idx)
  int keyint = 250;        // key frame interval; 1: all key frames, 0: only the first
  bool scenecut = true;    // also start with a key frame where the picture changes completely
  int key_q_offset = -30;  // added to base_q_idx for key frames (at most a third of it is taken off)
  bool cdf_update = true;  // inter frames start from the CDFs the frame before ended with
  int lf_search = 0;       // 1: frames whose blocks the entropy coder decides (key frames, intra_rd) get the
                           // deblocking levels that leave the least error, of a few around the default
  float deblock = 1.0f;    // strength of the deblocking filter against its default; 0: off
  int min_block_log2 = 3;  // 8x8
  int max_block_log2 = 6;  // 64x64
  PartitionPolicy partition = PARTITION_POLICY_VARIANCE;
  int intra_modes = 2;     // 0: DC only, 1: non-directional + V/H, 2: all with angle deltas
  bool adst = true;        // pick the luma transform type from the intra mode
  int tile_cols_log2 = 0, tile_rows_log2 = 0;
  // Tiles of key frames: -1 as the other frames, -2 a few by the picture size
  // (4 x 2 at most). A key frame is coded on the CPU, one thread per tile.
  int key_tile_cols_log2 = -1, key_tile_rows_log2 = -1;
  int threads = 1;
  uint32_t fuzz_seed = 0;  // non-zero: random partitions and modes (conformance testing)
  bool simd = true;        // the CPU paths use AVX2 where the CPU has it (same output either way)
  FILE* trace = nullptr;   // symbol trace of the first tile of each frame
  bool gpu = false;        // run the pixel stages of inter frames on the GPU
  bool gpu_check = false;  // also run them on the CPU and compare every frame
  bool host_recon = true;  // keep the reconstruction on the host (recon(), PSNR)
  // Tuning of inter frames.
  int inter_round = 70;      // quantizer rounding offset in 1/256 of a step
  int inter_round_high = 96; // the same between two levels that are not zero
  float rd_zero = 0.11f;     // transform blocks whose levels cost more than they gain become
                             // all zero: Lagrange multiplier, in squared quantizer steps; 0: off

  float me_lambda = 0.35f;   // SAD-domain Lagrange multiplier, in quantizer steps
  int spread_passes = 1;     // passes that spread whole-sample vectors after the pyramid search
  int top_range = 8;         // range of the search of the top pyramid level, in its samples (1/8 of the
                             // frame's up to 1080p, 1/16 above); at most 24
  int wide_range = 16;       // range of the wide search of the level below the top; 0: none
  int share_passes = 3;      // passes of motion vector sharing between neighbours
  int tx_select = 1;         // luma transform size: 0 largest, 1 by estimated cost, 2 smallest
  float tx_lambda = 0.06f;   // Lagrange multiplier of that estimate, in squared quantizer steps
  int leaf_light = 0;        // 1: B frames that nothing refers to (half the frames of a pyramid) share
                             // vectors in one pass and refine them by SAD
  int rd_decide = 0;         // which decisions of the motion stage compare what a candidate
                             // costs to code after an 8x8 transform instead of its SAD:
                             // 1 block size, 2 vector sharing, 4 sub-sample refinement,
                             // 8 compound prediction (sum of those)
  float mode_lambda = 0.08f; // Lagrange multiplier of that cost, in squared quantizer steps
  int mode_block_bits = 6;   // bits a block is taken to cost beyond its vector and its levels
  bool repeat = true;        // a frame identical to the one before it shows that one again
  // Quantizers of superblocks.
  int sb_q = 0;              // 1: key frames and anchors give every superblock a quantizer
                             // of its own, by how much the frames after it predict from it
  int sb_q_res_log2 = 2;     // those differ from the frame's by multiples of 1 << this (0..3)
  float sb_q_strength = 1.0f;  // how far they go
  int lookahead = 0;         // frames that are read before a frame is coded, beyond those
                             // its group needs: what they predict from it decides sb_q
  int sb_q_fuzz = 0;         // testing: every frame, at random, at most this far
  int sb_q_analysis = 0;     // what sb_q is decided from: 0 the 1/8-size comparison with the
                             // frame before (sb_costs); 1 a motion search at 1/2 size along
                             // the references plan() will give the frames (lookahead.h);
                             // 2 that, and the middle B frame of a pyramid gets them too
  // Temporal filter: key frames and anchors are coded from a motion-compensated
  // weighted mean of themselves and the frames around them (frames on the host only).
  int tf = 0;                // frames on either side that it takes; 0: off
  float tf_strength = 0.35f; // how strongly it averages: 1 is the strength of libaom's filter
  // CDEF
  bool cdef = true;            // the constrained directional enhancement filter, after deblocking
  float cdef_strength = 1.0f;  // its strengths against their default, which follows the quantizer
  int cdef_bits = 1;           // inter frames have 1 << cdef_bits strength sets and every
                               // superblock takes the one that leaves the smallest error
  int cdef_damping = 0;        // 3 to 6; 0: by the quantizer
  // Testing: primary (0-15) and secondary (0, 1, 2, 4) strength of luma, then
  // of chroma, for every frame; -1: the default.
  int cdef_fixed[4] = {-1, -1, -1, -1};
  // Intra blocks in inter frames.
  int intra_in_inter = 1;      // 0: every block of an inter frame is an inter block
  int intra_rounds = 1;        // rounds of trials: a candidate waits for those it predicts from
  int intra_waves = 2;         // the most waves of a superblock in a round (1 to 15): a
                               // candidate with more of them above and to its left waits too
  int intra_bias = 12;         // half bits an intra block is taken to cost beyond its coefficients
  float intra_lambda = 0.06f;  // Lagrange multiplier of the trials, in squared quantizer steps
  float intra_gate = 1.0f;     // a block is tried when its intra SAD is below this times its inter SAD
  float intra_min = 0;         // and its inter SAD per sample is at least this many quantizer steps
  int intra_max_block = 64;    // the largest block that is tried
  int intra_force = 0;         // testing: about one block in this many is made an intra block
  // The second reference of inter frames.
  int refs = 2;              // references a block chooses from: 1 (the frame before), or 2:
                             // also a long-term one, the last key frame or a later frame
  int gold_interval = 16;    // every this many frames the latest frame becomes the long-term
                             // reference; 0: it stays the key frame
  int gold_q_offset = -30;   // added to the quantizer of the frames that become it
  float ref2_bias = 2.0f;    // bits the long-term reference must save in a block to be chosen
  // B frames: frames no other frame refers to, coded after the frame that
  // follows them. Their blocks choose between the frame before and that one.
  int bframes = 1;           // the most of them in a row (0 to 15)
  int b_q_offset = 30;       // added to their quantizer
  float b_ref2_bias = 0;     // bits the later frame must save in a block to be chosen
  float b_scene_max = 0.29f; // frames that differ more than this from the frame before them
                             // (what scene change detection measures) get no B frames
  bool b_compound = true;    // their blocks may predict from the mean of both frames
  float b_comp_bias = 2.0f;  // bits that must save in a block
  int key_rd = 0;            // key frames: decide block sizes and modes by rate and distortion,
                             // trying this many luma modes of a block for real (0: off)
  float key_lambda = 0.08f;  // weight of bits in that
  bool key_satd = true;      // rank the modes by transformed difference, not by SAD
  int key_round = 96;        // key frames: rounding between level 0 and 1, in 1/256
  float intra_rdoq = 1.0f;   // blocks coded on the CPU (key frames, intra_rd): levels chosen by rate and
                             // distortion, with this many times the weight of bits of the mode decision (0: off)
  int intra_rdoq_trials = 1; // 0: the trials that choose modes and transform types quantize the plain way (faster)
  int intra_edge = 0;        // intra blocks the entropy coder makes filter the edges that directional modes
                             // predict from (enable_intra_edge_filter); the pixel stage then makes no intra
                             // blocks
  int filter_intra = 0;      // those blocks, up to 32x32: luma may be predicted by one of the five recursive
                             // filters (the stream then says so for every such DC_PRED block)
  int intra_tx_search = 0;   // those blocks, up to 16x16: the transform type of luma by trial, not by the mode
  bool cfl = false;          // those blocks, up to 32x32: chroma may be predicted from luma
  int inter_tx_rd = 0;       // 1: and their luma transform types (the two-dimensional ones) by the same
                             // measure; 2: and their transform sizes
  float inter_rdoq = 0;      // with intra_rd: the levels of inter blocks chosen again the same way (0: off)
  // With intra_rd: the entropy coder may replace the inter blocks of the pixel
  // stage by others, which it predicts itself from the references and codes
  // on trial: a square as one block with a vector of the decoder's list, the
  // zero vector or one of the blocks inside it, in place of what the stage
  // made there. The number is how many such blocks a square codes on trial.
  int inter_rd = 0;
  bool obmc = false;           // with inter_rd: those blocks may be OBMC blocks
  int rect = 0;                // with inter_rd: squares cut into two inter blocks, one above the
                               // other or side by side (16x8 to 64x32)
  float rect_bias = 1.0f;      // testing: what such a pair costs counts this many times
  bool p_compound = false;     // with inter_rd: frames that are not B-frames have compound blocks too
  // With intra_rd: the weight of bits (intra_rd_lambda) times this in the anchors,
  // in the B frames other frames refer to, and in the other B frames.
  float p_lambda = 1.0f, bref_lambda = 1.0f, b_lambda = 1.0f;
  int masked_comp = 0;         // with inter_rd: compound blocks may blend by the difference of their two
                               // predictions (1), or also along a wedge (2); the stream then says so for
                               // every compound block
  int tx_1d = 0;               // with inter_tx_rd: the transform types of the one-dimensional classes too (1: V_DCT and H_DCT, 2: all)
  int inter_rd_search = 2;     // with inter_rd: the most promising vectors are moved by fractions of a sample
                               // for as long as that predicts better: 1: those into one reference, 2: and
                               // the pairs of compound blocks, one of them the best vector into each reference
  float inter_rd_gate = 1.1f;  // a candidate is coded on trial when its transformed difference
                               // is within this of what is there
  bool key_rd_prune = true;  // do not try to split a block that has no residual
  // Inter frames: the entropy coder decides, with the bits it really writes,
  // which squares become intra blocks, coded as those of key frames are
  // (every mode, block sizes of their own). 1: anchors, 2: and the B frames
  // other frames refer to, 3: every inter frame. These frames are coded
  // between their pixel stage and their loop filters, and their pixel stage
  // makes no intra blocks.
  int intra_rd = 0;
  int intra_rd_modes = 3;        // luma modes it codes on trial
  float intra_rd_lambda = 0.08f; // weight of bits, in squared quantizer steps
  float intra_rd_prune = 2.0f;   // no smaller intra blocks where one costs this many times the inter block
  int intra_rd_min = 3;          // log2 of the smallest intra block it makes
  float intra_rd_split = 0;      // an intra block with fewer bits than this per 8x8 is not split
  float intra_rd_near = 1e9f;    // luma modes are coded on trial while they predict within this of the best
  float intra_rd_exit = 1.0f;    // an intra block whose luma alone costs this many times the inter block is given up
  bool b_pyramid = false;    // three or more B frames in a row: the middle one is coded
                             // first, from the frames around them, and the frames of each
                             // half refer to it, halved in the same way
  int b_mid_q_offset = 12;   // added to the quantizer of that middle frame; the frames
                             // in between get offsets between this and b_q_offset
  int b_share_passes = 0;    // sharing passes of a B frame after the compound decision, in
                             // which blocks also take the vector pairs of compound neighbours
  bool ref2_search = false;  // the second reference of a frame gets a motion search of its
                             // own; without it a block only tries the zero vector and its
                             // vector into the first reference, stretched to the distance
  // Order hints: frames carry their place in the order they are shown in,
  // which the two tools below need.
  bool order_hint = false;
  bool skip_mode = false;    // B frames: a compound block that takes both vectors from its
                             // neighbours and has no residual is a single symbol
  bool ref_mvs = false;      // the vectors of the references, carried along their motion
                             // to the frame, predict the vectors of its blocks
  // Loop restoration, after CDEF.
  int restoration = 0;       // 0 off; filters the units may use: 1 Wiener and self-guided,
                             // 2 self-guided only, 3 Wiener only
  int lr_unit = 256;         // size of a restoration unit in luma samples: 64, 128 or 256
  int lr_uv_shift = 0;       // 1: chroma units are half that size
  float lr_lambda = 0.1f;    // weight of bits when the units are chosen, in squared
                             // quantizer steps
  uint32_t lr_fuzz = 0;      // testing: random types, unit sizes and parameters (implies
                             // restoration)
  // Transform types of inter blocks. With either set, frames have
  // reduced_tx_set 0 (which also changes how intra blocks code their type).
  int tx_types = 0;          // the luma transform blocks of inter blocks choose their type by
                             // cost from 1: DCT/ADST (4), 2: also FLIPADST (9), 3: also IDTX
                             // (10), 4: all 16, 5: all but IDTX; 0: DCT_DCT only
  uint32_t tx_type_fuzz = 0; // testing: type N - 1 wherever it is allowed (1..16), or random
                             // types (above 16, the seed)
  // Interpolation filters of inter frames: 0 EIGHTTAP, 1 EIGHTTAP_SMOOTH,
  // 2 EIGHTTAP_SHARP, 3 BILINEAR for every block; -1 every frame chooses one
  // after its motion decisions; 4 every block chooses one; -2 every frame
  // chooses between one filter and its blocks choosing.
  int interp = 0;
  int interp_fuzz = 0;       // testing: blocks take filters at random (with interp 4)
  int interp_search = 0;     // when the filters are chosen: the one the motion decisions use
  float interp_bias = 1.0f;  // bits a block is taken to pay for naming its filter
  int hp_mv = 0;             // inter frames whose quantizer is below this use 1/8-sample
                             // motion vectors; 0: none
  float hp_bias = 0;         // bits a vector must save to take the 1/8-sample step
};

// For how many calls of encode() after the one that takes it a frame in GPU
// memory has to stay as it is.
int frames_held(const EncoderConfig& cfg);

// Sets the tools of a preset: "fastest", "fast", "balanced" (what an
// EncoderConfig starts with), "small" or "smallest". False when there is none
// of that name.
bool apply_preset(EncoderConfig& cfg, const char* name);

struct FrameStats {
  size_t bytes = 0;
  double psnr_y = 0, psnr_u = 0, psnr_v = 0;
  bool key = false;
  int q = 0;               // quantizer index of the frame
  double scene = 0;        // what the scene change detection measured
  bool repeat = false;     // shows the frame before it again; nothing was coded
  char type = 'P';         // of an inter frame: P, B, or A: coded before the B frames in
                           // front of it and shown here (its bytes are in `carried`)
  size_t carried = 0;      // bytes of a frame that is shown later, which `bytes` includes
  // Inter frames: bits of mode info, motion vectors and coefficients; block
  // counts by size (8..64) and by mode (NEAREST, NEAR, GLOBAL, NEW).
  size_t bits_mode = 0, bits_mv = 0, bits_coef = 0;
  int blocks[4] = {0, 0, 0, 0}, modes[4] = {0, 0, 0, 0}, skips = 0;
  int tx[4] = {0, 0, 0, 0};          // blocks by luma transform size (8..64)
  size_t bits_plane[3] = {0, 0, 0};  // coefficient bits by plane
  int nonzero[3] = {0, 0, 0};        // non-zero coefficients by plane
  double pred_mad = 0;               // mean luma |source - prediction| of the motion search
  double ms_pixel = 0, ms_entropy = 0;  // time of the pixel stages and of entropy coding
  int intra = 0;                        // intra blocks of an inter frame
  size_t intra_bits = 0, intra_area = 0;  // their bits; the luma samples they cover
  int ref2 = 0;                      // blocks that use the second reference
  int comp = 0;                      // blocks that use the mean of both
  int skip_modes = 0;                // of those, skip mode blocks
  bool gold = false;                 // the frame became the long-term reference
};

struct InterData;
struct InterParams;
class InterStage;
class ThreadPool;
class Lookahead;
struct LowRes;

class Encoder {
 public:
  explicit Encoder(const EncoderConfig& cfg);
  ~Encoder();

  // Takes src as the next frame. The temporal units that are complete come
  // out of next(), one for every frame and in the order of the frames; a
  // unit may come several calls after its frame.
  void encode(const Frame& src);
  // The same for a frame that is in GPU memory (needs the GPU). Its planes
  // must stay as they are for hold() further calls of encode().
  void encode(const DeviceFrame& src);
  int hold() const { return frames_held(cfg_); }
  // After the last frame: does a step of what is left and returns false when
  // nothing was. Take the units from next() after every call.
  bool flush();
  // Appends the next complete temporal unit to out; false when there is none.
  bool next(std::vector<uint8_t>& out, FrameStats* stats);

  // Starts a new sequence that does not depend on the frames coded so far:
  // the next frame is a key frame. Call it after flush(). The rate control
  // keeps what it has learnt.
  void restart();

  // Reconstruction of the frame of the unit next() returned last (needs
  // host_recon), until the next call of encode() or flush().
  const Frame& recon() const { return hpic_[shown_pic_]; }

  // Empty unless the encoder could not be set up or a GPU check failed.
  const std::string& error() const { return error_; }

 private:
  friend struct TileEncoder;

  EncoderConfig cfg_;
  std::unique_ptr<ThreadPool> pool_;  // the threads of this encoder
  int mi_cols_ = 0, mi_rows_ = 0, mi_stride_ = 0;
  TileLayout tiles_, key_tiles_;  // of inter frames, of key frames
  // The reconstructions the references are taken from, by the number of
  // the picture (InterParams::pic_ref), and the frame being coded, whose
  // buffer is swapped with that of its picture when it is done.
  Frame hpic_[7], recon_;  // as many as a stage keeps (INTER_PICS)
  // inter_rd: the references of the frame being coded, on the host, and
  // whether its blocks may be predicted from them there.
  const Frame* mc_ref_[2] = {nullptr, nullptr};
  bool mc_on_ = false;
  int shown_pic_ = 0;
  // Per 4x4 unit: log2 of the block side, luma mode, skip flag, reference frame.
  std::vector<uint8_t> mi_bl_, mi_ymode_, mi_skip_, mi_ref_;
  std::vector<uint8_t> mi_ref2_;    // per 4x4 unit: second reference of a compound block, else 0
  std::vector<uint8_t> mi_skip_mode_;  // per 4x4 unit: the block is a skip mode block
  std::vector<int16_t> mi_mv2_;     // and its vector into it
  std::vector<uint8_t> mi_tx_;      // per 4x4 unit: log2 of the luma transform side (InterTxSizes)
  // Blocks and transform blocks that are not square: mi_bl_ and mi_tx_ are
  // the log2 of their width, these that of their height.
  std::vector<uint8_t> mi_bh_, mi_txh_;
  std::vector<int16_t> mi_mv_;      // per 4x4 unit: row, col in 1/8 sample
  std::vector<uint8_t> mi_uvmode_;  // per 4x4 unit of an intra block: its chroma mode (intra_edge)
  std::vector<uint8_t> mi_cgi_;     // per 4x4 unit: comp_group_idx (a compound block that blends with a mask)
  std::vector<uint8_t> mi_filt_;    // per 4x4 unit: interpolation filter (InterpFilters)
  float lambda_scale_ = 1.0f;       // of the frame being coded: p_lambda, bref_lambda or b_lambda
  bool rect_ = false;               // its squares may be two inter blocks (InterData::part)
  bool obmc_ = false;               // its blocks say whether they are OBMC blocks
  bool hp_ = false;                 // the frame being entropy-coded has 1/8-sample vectors
  std::vector<uint32_t> mi_stamp_;  // per 4x4 unit: stamp_ of the frame that wrote it
  bool avx2_ = false;               // the CPU has AVX2 and may use it (EncoderConfig::simd)
  uint32_t stamp_ = 0;              // counts the frames written
  // reduced_tx_set of every frame: 0 when inter blocks have transform types.
  int reduced_tx_set() const { return cfg_.tx_types > 0 || cfg_.tx_type_fuzz ? 0 : 1; }
  int frame_q(bool key, int base) const;
  int pick_q(bool key, int frames);
  void rate_update(bool key, int q, size_t bytes, bool last);
  // What the comparison with the frame before it found for the superblocks of
  // a frame, at 1/8 size (scene_change).
  struct SbCost {
    std::vector<uint16_t> intra, inter;  // SAD around the mean; of the best match
    std::vector<int8_t> mv;              // where that match is: x, y in samples of 1/8 size
  };
  enum { kCostBlock = 4 };  // side of the blocks they are found for: 8, 4 or 2
  double scene_change(const Frame* src, const uint8_t* thumb, SbCost* cost);
  void sb_costs(const uint8_t* cur, const uint8_t* prev, SbCost& cost);
  bool same_as_last(const Frame& src);
  bool keep_source(const Frame& src);

  // A frame that has come in and waits for its turn.
  struct Waiting {
    std::shared_ptr<Frame> host;    // a copy of its samples, or
    const Frame* direct = nullptr;  // the caller's frame, when it is coded in the call that
                                    // brought it, or
    DeviceFrame device;             // where it is in GPU memory
    bool on_device = false;
    uint64_t index = 0;
    bool key = false;
    double scene = 0;
    int repeats = 0;  // frames after it that are the same picture
    std::shared_ptr<SbCost> cost;  // with sb_q
    std::shared_ptr<LowRes> low;   // with la_, for a frame on the host
  };
  // What is done with it. Jobs run in coding order, one in a call.
  enum JobKind { JOB_KEY, JOB_ANCHOR, JOB_B, JOB_REPEAT };
  struct Job {
    JobKind kind = JOB_ANCHOR;
    Waiting f;
    bool hidden = false;      // an anchor that is coded before the B frames in front of it
    bool last_b = false;      // a B frame after which that anchor is shown
    int group = 1;            // an anchor: frames coded with it, itself included
    int span = 1;             // an anchor: frames from the anchor before it
    int back = 1, ahead = 1;  // a B frame: frames from the frame before it that it refers to
                              // and to the one after
    // A B frame of a pyramid (see plan()): how many times its group was
    // halved to get to it, from 1; the frames it refers to, 0 for the anchors
    // around the group, else the depth of a frame of the group; whether frames
    // of the group refer to it; the depth of the hidden frame of the group
    // that is shown after it, 0 when none is.
    int depth = 0, past = 0, future = 0, shows = 0;
    bool kept = false;
    int q_offset = 0;         // a B frame: added to the quantizer of its group
    std::vector<float> boost;  // a key frame or anchor, with sb_q: see sb_boost
    std::vector<Waiting> tf;   // a key frame or anchor, with tf: the frames it is filtered with
  };
  // A frame whose pixel stage has been started: what entropy coding needs.
  struct Coded {
    bool valid = false;
    JobKind kind = JOB_ANCHOR;
    bool hidden = false, last_b = false, gold = false;
    int depth = 0;           // a B frame of a pyramid: Job::depth
    int shows = 0;           // and Job::shows
    bool group_last = true;  // the rate control has seen all of its group with it
    uint64_t index = 0;
    int q = 0, rate_q = 0;   // quantizer; the one the rate control relates its bits to
    int pic = 0, slot = 0;   // where its reconstruction is: picture here, slot of the decoder
    int cdf_slot = 0;        // slot of the frame coded before it, whose CDFs it starts from
    FrameParams fp;          // reference slots, refresh_frame_flags, show_frame
    uint8_t slot_hint[NUM_REF_FRAMES] = {};  // order hints of the slots before the frame
    InterData* data = nullptr;
    bool ird = false;        // its intra blocks are decided while it is coded (intra_rd)
    const uint8_t* sb_q = nullptr;  // per superblock: its quantizer; null: q for all
    double ms_pixel = 0, scene = 0;
    int repeats = 0;
  };
  struct Unit {
    std::vector<uint8_t> bytes;
    FrameStats stats;
    int pic = 0;
  };
  // A frame that is in a slot of the decoder and can be shown (again).
  struct Shown {
    FrameStats stats;
    int pic = 0, slot = 0, repeats = 0;
  };
  std::deque<Waiting> ahead_; // the lookahead: frames that have come in and are not planned yet
  std::deque<Waiting> look_;  // frames that wait for the frame that is coded before them
  std::vector<float> sb_boost(const Waiting& f, size_t after) const;
  // sb_q_analysis > 0 or tf: the lookahead analysis, and the latest key frame
  // or anchor it was run for.
  std::unique_ptr<Lookahead> la_;
  std::shared_ptr<LowRes> la_prev_;
  uint64_t la_prev_index_ = 0;
  uint64_t la_gold_index_ = 0;  // of the latest long-term reference
  Frame la_src_;  // a frame that came in GPU memory, on the host
  std::vector<float> la_boost(const Waiting& f, int k, std::vector<float>* mid);
  // tf: the latest frames that were planned, from the latest key frame on;
  // the filtered frame; the frame before filtering, which the PSNR compares with.
  std::deque<Waiting> tf_past_;
  std::vector<Waiting> tf_near(const Waiting& f, int k) const;
  Frame tf_frame_;
  const Frame* psnr_src_ = nullptr;
  std::deque<Job> jobs_;
  std::deque<Unit> ready_;
  std::vector<std::shared_ptr<Frame>> copies_;  // of frames on the host; those in use are shared
  std::shared_ptr<Frame> last_copy_;            // the latest
  bool last_is_key_ = false;      // the latest frame that is not a repeat is a key frame
  uint64_t anchor_index_ = 0;     // index of the latest frame that is a key frame or an anchor
  std::vector<uint8_t> held_;     // the coded hidden anchor, which goes out with the next frame
  Shown hidden_, last_shown_;     // that anchor; the latest key frame or anchor that is written
  Shown hidden_lvl_[4];           // the latest hidden frame of each depth of a pyramid
  int group_q_ = 0;               // quantizer the rate control gave the latest anchor
  // Where the reconstructions are: pictures of the latest anchor (or key
  // frame), of the one before and of the long-term reference; slots of the
  // decoder of the first two and of the frame coded last.
  int pic_a_ = 0, pic_p_ = 0, pic_gold_ = 0;
  int pic_lvl_[4] = {};  // pictures of the frames of a pyramid that others refer to, by depth
  int slot_a_ = 0, slot_p_ = 0, slot_coded_ = 0;
  // With order hints: the hint of the frame in each slot of the decoder; of
  // the frame being entropy-coded, which reference names are of frames shown
  // after it, and whether its blocks say if they are skip mode blocks.
  enum { kOrderHintBits = 8 };
  uint8_t slot_hint_[NUM_REF_FRAMES] = {};
  uint64_t hint_base_ = 0;  // index of the latest key frame
  uint8_t sign_bias_[NUM_REF_FRAMES] = {};
  bool skip_mode_ = false;
  bool use_mf_ = false;  // its blocks take predictors from the motion field (InterData::mf)
  // With ref_mvs: what the frame in each slot saved for the motion field of
  // later frames: its picture in the stage, and the hints its reference names
  // had (by name); none for a key frame.
  struct SlotMotion {
    bool inter = false;
    int pic = 0;
    uint8_t hint[NUM_REF_FRAMES] = {};
  };
  SlotMotion slot_motion_[NUM_REF_FRAMES];
  void plan_motion_field(const FrameParams& fp, const uint8_t* slot_hint, InterParams& ip) const;
  bool stage_valid_[7] = {};  // the stage has the picture
  void accept(const Frame* host, const DeviceFrame* device);
  void plan(bool flushing);
  bool step(bool flushing);
  void run_job(Job& j);
  void finish_frame(Coded& c, const Frame& src);
  void settle();
  void show(const Shown& s, bool repeat, double scene, bool account);
  FrameStats write_frame(const Frame& src, const Coded& c, bool delimiter, std::vector<uint8_t>& out);
  // Rate control (bitrate_kbps > 0).
  struct Rate {
    double target = 0;  // bits per frame
    double cplx = 0;    // bits * step^1.2 of the latest inter frames; 0: not known yet
    double debt = 0;    // bits the frames coded so far took beyond the target
    double sum = 0;     // of bits * step^1.2 over the frames of a group that are written
    int count = 0;      // those frames
    std::deque<double> predicted;  // bits expected of the inter frames still in flight
    int q = 0;          // quantizer of the latest inter frame
    bool fresh = true;  // the next inter frame measured replaces cplx
    bool jump = false;  // cplx was replaced: the quantizer may move far
  } rate_;
  // Luma of the latest two frames at 1/8 size, for the scene change detection.
  std::vector<uint8_t> thumb_[2];
  int thumb_fill_ = 0;
  bool have_thumb_ = false;
  Frame last_src_;             // the frame before, for same_as_last
  Frame device_src_;           // a frame that came in GPU memory, where the host reads it
  bool have_last_src_ = false;
  void filter_levels(int q, bool key, int level[4]) const;
  void search_filter_levels(const Frame& src, const uint8_t* tx, const uint8_t* ctx, int level[4]);
  void deblock_key_frame(const Frame& src);
  int lf_level_[4] = {0, 0, 0, 0};  // of the frame being written
  Frame lf_try_;                    // search_filter_levels: the frame filtered on trial
  int q_ = 0;  // quantizer index of the frame being entropy-coded
  const uint8_t* sbq_ = nullptr;   // and those of its superblocks, when they have their own
  std::vector<uint8_t> key_sb_q_;  // those of a key frame
  bool sb_quantizers(uint64_t index, int q, const std::vector<float>& boost, std::vector<uint8_t>& out);
  // CDEF
  CdefParams cdef_params(int q, bool key) const;
  void cdef_key_frame(const CdefParams& p);
  Frame cdef_in_;  // key frames: the deblocked frame, which the filter reads
  // Loop restoration
  LrParams lr_params(uint64_t index) const;
  void lr_key_frame(const Frame& src, int q, uint64_t index, bool cdef);
  Frame lr_in_;                   // key frames: the frame after CDEF, which the filter reads
  LrFrame key_lr_;                // key frames: the units
  std::vector<int64_t> lr_part_, lr_sum_;  // key frames: what the search sums
  // The CDFs the frame coded last ended with (those of its largest tile).
  std::unique_ptr<struct TileCdfs> saved_cdfs_;
  bool have_saved_cdfs_ = false;

  // Two sets of inter frame data: with a delay, one is being filled by the
  // GPU while the other is entropy-coded. inter_ is the one being coded.
  std::unique_ptr<InterData> data_[2], check_data_;
  InterData* inter_ = nullptr;
  int fill_ = 0;  // index in data_ of the set the next inter frame fills
  bool pipelined_ = false;
  // The inter frame the GPU works on, which the next step entropy-codes
  // (delayed mode).
  Coded pending_;
  uint64_t next_index_ = 0;  // index of the next frame to accept
  uint64_t since_key_ = 0;
  uint64_t frame_index_ = 0;  // index of the frame being entropy-coded
  // Declared after the data they may have page-locked.
  std::unique_ptr<InterStage> stage_, check_stage_;
  Frame check_recon_;
  std::string error_;
  FILE* dump_ = nullptr;  // AV1C_DUMP: one line per inter block

  // The long-term reference is the frame in slot 1 (GOLDEN_FRAME): the last
  // key frame, or the anchor that replaced it.
  uint64_t gold_index_ = 0;  // index of that frame
  int refs_q(bool key, uint64_t index, int q, bool* gold) const;
};

}  // namespace av1c
