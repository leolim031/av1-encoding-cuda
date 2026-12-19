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
  float deblock = 1.0f;    // strength of the deblocking filter against its default; 0: off
  int min_block_log2 = 3;  // 8x8
  int max_block_log2 = 6;  // 64x64
  PartitionPolicy partition = PARTITION_POLICY_VARIANCE;
  int intra_modes = 2;     // 0: DC only, 1: non-directional + V/H, 2: all with angle deltas
  bool adst = true;        // pick the luma transform type from the intra mode
  int tile_cols_log2 = 0, tile_rows_log2 = 0;
  int threads = 1;
  uint32_t fuzz_seed = 0;  // non-zero: random partitions and modes (conformance testing)
  FILE* trace = nullptr;   // symbol trace of the first tile of each frame
  bool gpu = false;        // run the pixel stages of inter frames on the GPU
  bool gpu_check = false;  // also run them on the CPU and compare every frame
  bool host_recon = true;  // keep the reconstruction on the host (recon(), PSNR)
  // Tuning of inter frames.
  int inter_round = 43;      // quantizer rounding offset in 1/256 of a step

  float me_lambda = 0.35f;   // SAD-domain Lagrange multiplier, in quantizer steps
  int spread_passes = 1;     // passes that spread whole-sample vectors after the pyramid search
  int wide_range = 16;       // range of the wide search of the level below the top; 0: none
  int share_passes = 3;      // passes of motion vector sharing between neighbours
  int tx_select = 1;         // luma transform size: 0 largest, 1 by estimated cost, 2 smallest
  float tx_lambda = 0.06f;   // Lagrange multiplier of that estimate, in squared quantizer steps
};

struct FrameStats {
  size_t bytes = 0;
  double psnr_y = 0, psnr_u = 0, psnr_v = 0;
  bool key = false;
  int q = 0;               // quantizer index of the frame
  double scene = 0;        // what the scene change detection measured
  // Inter frames: bits of mode info, motion vectors and coefficients; block
  // counts by size (8..64) and by mode (NEAREST, NEAR, GLOBAL, NEW).
  size_t bits_mode = 0, bits_mv = 0, bits_coef = 0;
  int blocks[4] = {0, 0, 0, 0}, modes[4] = {0, 0, 0, 0}, skips = 0;
  int tx[4] = {0, 0, 0, 0};          // blocks by luma transform size (8..64)
  size_t bits_plane[3] = {0, 0, 0};  // coefficient bits by plane
  int nonzero[3] = {0, 0, 0};        // non-zero coefficients by plane
  double pred_mad = 0;               // mean luma |source - prediction| of the motion search
  double ms_pixel = 0, ms_entropy = 0;  // time of the pixel stages and of entropy coding
};

struct InterData;
class InterStage;

class Encoder {
 public:
  explicit Encoder(const EncoderConfig& cfg);
  ~Encoder();

  // Encodes src as the next frame and appends a temporal unit to out. When
  // delayed() is true that is the unit of the previous frame (nothing on the
  // first call, stats.bytes == 0), and flush() returns the last one.
  FrameStats encode(const Frame& src, std::vector<uint8_t>& out);
  FrameStats flush(std::vector<uint8_t>& out);

  // True when the GPU works on a frame while the CPU entropy-codes the one
  // before: GPU without host_recon, fuzzing or tracing.
  bool delayed() const { return pipelined_; }

  // Reconstruction of the last encoded frame (needs host_recon).
  const Frame& recon() const { return recon_; }

  // Empty unless the encoder could not be set up or a GPU check failed.
  const std::string& error() const { return error_; }

 private:
  friend struct TileEncoder;

  EncoderConfig cfg_;
  int mi_cols_ = 0, mi_rows_ = 0, mi_stride_ = 0;
  TileLayout tiles_;
  Frame recon_, ref_;  // current reconstruction, previous frame
  // Per 4x4 unit: log2 of the block side, luma mode, skip flag, reference frame.
  std::vector<uint8_t> mi_bl_, mi_ymode_, mi_skip_, mi_ref_;
  std::vector<uint8_t> mi_tx_;      // per 4x4 unit: log2 of the luma transform side (InterTxSizes)
  std::vector<int16_t> mi_mv_;      // per 4x4 unit: row, col in 1/8 sample
  std::vector<uint32_t> mi_stamp_;  // per 4x4 unit: stamp_ of the frame that wrote it
  uint32_t stamp_ = 0;
  FrameStats write_frame(const Frame& src, bool key, uint64_t index, int q, std::vector<uint8_t>& out);
  int frame_q(bool key, int base) const;
  int pick_q(bool key);
  void rate_update(bool key, int q, size_t bytes);
  double scene_change(const Frame& src);
  // Rate control (bitrate_kbps > 0).
  struct Rate {
    double target = 0;  // bits per frame
    double cplx = 0;    // bits * step^1.2 of the latest inter frames; 0: not known yet
    double debt = 0;    // bits the frames coded so far took beyond the target
    std::deque<double> predicted;  // bits expected of the inter frames still in flight
    int q = 0;          // quantizer of the latest inter frame
    bool fresh = true;  // the next inter frame measured replaces cplx
    bool jump = false;  // cplx was replaced: the quantizer may move far
  } rate_;
  // Luma of the latest two frames at 1/8 size, for the scene change detection.
  std::vector<uint8_t> thumb_[2];
  int thumb_fill_ = 0;
  bool have_thumb_ = false;
  double scene_ = 0;
  void filter_levels(int q, bool key, int level[4]) const;
  void deblock_key_frame(int q);
  int q_ = 0;  // quantizer index of the frame being entropy-coded
  // The CDFs the frame coded last ended with (those of its largest tile).
  std::unique_ptr<struct TileCdfs> saved_cdfs_;
  bool have_saved_cdfs_ = false;

  // Two sets of inter frame data: with a delay, one is being filled by the
  // GPU while the other is entropy-coded. inter_ is the one being coded.
  std::unique_ptr<InterData> data_[2], check_data_;
  InterData* inter_ = nullptr;
  int fill_ = 0;  // index in data_ of the set the next inter frame fills
  bool pipelined_ = false;
  // The frame whose temporal unit the next call returns (delayed mode).
  struct Pending {
    bool valid = false, key = false;
    uint64_t index = 0;
    int q = 0;
    InterData* data = nullptr;
    double ms_pixel = 0;
    std::vector<uint8_t> bytes;  // key frames are coded at once and kept here
    FrameStats stats;
  } pending_;
  uint64_t next_index_ = 0;  // index of the next frame to accept
  uint64_t since_key_ = 0;
  uint64_t frame_index_ = 0;  // index of the frame being entropy-coded
  // Declared after the data they may have page-locked.
  std::unique_ptr<InterStage> stage_, check_stage_;
  Frame check_recon_;
  bool stage_has_ref_ = false;  // the stage's last output is the current reference
  std::string error_;
  FILE* dump_ = nullptr;  // AV1C_DUMP: one line per inter block
};

}  // namespace av1c
