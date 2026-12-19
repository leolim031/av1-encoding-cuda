// OBU, sequence header and frame header writers (sections 5.3 - 5.9 of the
// AV1 specification) for the subset of features the encoder uses.
#pragma once
#include <cstdint>
#include <vector>

#include "defs.h"

namespace av1c {

// MSB-first bit writer, the f(n) descriptor of the specification.
class BitWriter {
 public:
  void put(uint32_t value, int bits) {
    for (int i = bits - 1; i >= 0; i--) {
      if (bit_pos_ == 0) bytes_.push_back(0);
      bytes_.back() |= (uint8_t)(((value >> i) & 1) << (7 - bit_pos_));
      bit_pos_ = (bit_pos_ + 1) & 7;
    }
  }
  void byte_align() { bit_pos_ = 0; }
  void trailing_bits() {
    put(1, 1);
    byte_align();
  }
  const std::vector<uint8_t>& bytes() const { return bytes_; }

 private:
  std::vector<uint8_t> bytes_;
  int bit_pos_ = 0;
};

inline void append_leb128(std::vector<uint8_t>& out, uint64_t v) {
  do {
    uint8_t b = v & 0x7F;
    v >>= 7;
    if (v) b |= 0x80;
    out.push_back(b);
  } while (v);
}

// Appends one OBU (header with obu_has_size_field = 1, size, payload).
inline void append_obu(std::vector<uint8_t>& out, int obu_type, const uint8_t* payload,
                       size_t size) {
  out.push_back((uint8_t)((obu_type << 3) | 0x02));
  append_leb128(out, size);
  out.insert(out.end(), payload, payload + size);
}

struct SequenceParams {
  int width = 0, height = 0;
  int level_idx = 8;   // seq_level_idx[0]
  int full_range = 0;  // color_range
};

struct TileLayout {
  int cols_log2 = 0, rows_log2 = 0;
  int cols = 1, rows = 1;
  int col_start[65] = {0};  // in MI units, cols + 1 entries
  int row_start[65] = {0};
  int size_bytes = 4;       // TileSizeBytes
};

struct FrameParams {
  bool key = true;             // shown key frame, otherwise a shown inter frame
  int base_q_idx = 100;
  int reduced_tx_set = 1;
  int refresh_frame_flags = 1; // inter frames only
  int ref_slot = 0;            // slot every reference name points to
  bool tx_mode_select = false; // TX_MODE_SELECT instead of TX_MODE_LARGEST
  // loop_filter_level: luma vertical edges, luma horizontal edges, U, V.
  // Sharpness is 0 and there are no deltas.
  int lf_level[4] = {0, 0, 0, 0};
  // Inter frames: the reference name whose saved CDFs the frame starts from,
  // or PRIMARY_REF_NONE for the default CDFs.
  int primary_ref_frame = PRIMARY_REF_NONE;
  // The tile whose final CDFs are saved with the frame, or -1 to save the
  // CDFs the frame started from (disable_frame_end_update_cdf).
  int context_update_tile_id = -1;
};

inline int tile_log2(int blk_size, int target) {
  int k = 0;
  while ((blk_size << k) < target) k++;
  return k;
}

inline int seq_level_for(int width, int height, double fps) {
  const long long pic = (long long)width * height;
  const double rate = pic * fps;
  struct L { int idx; long long max_pic; double max_rate; };
  static const L levels[] = {
      {0, 147456, 4423680.0},     {1, 278784, 8363520.0},    {4, 665856, 19975680.0},
      {5, 1065024, 31950720.0},   {8, 2359296, 70778880.0},  {9, 2359296, 141557760.0},
      {12, 8912896, 267386880.0}, {13, 8912896, 534773760.0}, {14, 8912896, 1069547520.0},
      {16, 35651584, 1069547520.0}, {17, 35651584, 2139095040.0}, {18, 35651584, 4278190080.0},
  };
  for (const L& l : levels)
    if (pic <= l.max_pic && rate <= l.max_rate) return l.idx;
  return 31;
}

inline std::vector<uint8_t> write_sequence_header(const SequenceParams& sp) {
  BitWriter bw;
  bw.put(0, 3);  // seq_profile
  bw.put(0, 1);  // still_picture
  bw.put(0, 1);  // reduced_still_picture_header
  bw.put(0, 1);  // timing_info_present_flag
  bw.put(0, 1);  // initial_display_delay_present_flag
  bw.put(0, 5);  // operating_points_cnt_minus_1
  bw.put(0, 12); // operating_point_idc[0]
  bw.put(sp.level_idx, 5);
  if (sp.level_idx > 7) bw.put(0, 1);  // seq_tier[0]
  int wbits = 1, hbits = 1;
  while ((1 << wbits) < sp.width) wbits++;
  while ((1 << hbits) < sp.height) hbits++;
  bw.put(wbits - 1, 4);
  bw.put(hbits - 1, 4);
  bw.put(sp.width - 1, wbits);
  bw.put(sp.height - 1, hbits);
  bw.put(0, 1);  // frame_id_numbers_present_flag
  bw.put(0, 1);  // use_128x128_superblock
  bw.put(0, 1);  // enable_filter_intra
  bw.put(0, 1);  // enable_intra_edge_filter
  bw.put(0, 1);  // enable_interintra_compound
  bw.put(0, 1);  // enable_masked_compound
  bw.put(0, 1);  // enable_warped_motion
  bw.put(0, 1);  // enable_dual_filter
  bw.put(0, 1);  // enable_order_hint
  bw.put(0, 1);  // seq_choose_screen_content_tools
  bw.put(0, 1);  // seq_force_screen_content_tools
  bw.put(0, 1);  // enable_superres
  bw.put(0, 1);  // enable_cdef
  bw.put(0, 1);  // enable_restoration
  // color_config()
  bw.put(0, 1);  // high_bitdepth
  bw.put(0, 1);  // mono_chrome
  bw.put(0, 1);  // color_description_present_flag
  bw.put(sp.full_range, 1);
  bw.put(0, 2);  // chroma_sample_position
  bw.put(0, 1);  // separate_uv_delta_q
  bw.put(0, 1);  // film_grain_params_present
  bw.trailing_bits();
  return bw.bytes();
}

// Computes the uniform tile layout for the requested log2 counts, clamped to
// what the frame size allows (tile_info() with uniform_tile_spacing_flag = 1).
inline TileLayout make_tile_layout(int mi_cols, int mi_rows, int want_cols_log2,
                                   int want_rows_log2) {
  TileLayout t;
  const int sb_cols = (mi_cols + 15) >> 4, sb_rows = (mi_rows + 15) >> 4;
  const int max_tile_width_sb = 4096 >> 6;
  const int max_tile_area_sb = (4096 * 2304) >> 12;
  const int min_log2_cols = tile_log2(max_tile_width_sb, sb_cols);
  const int max_log2_cols = tile_log2(1, av1c_min(sb_cols, 64));
  const int max_log2_rows = tile_log2(1, av1c_min(sb_rows, 64));
  const int min_log2_tiles = av1c_max(min_log2_cols, tile_log2(max_tile_area_sb, sb_rows * sb_cols));
  t.cols_log2 = av1c_clamp(want_cols_log2, min_log2_cols, max_log2_cols);
  const int min_log2_rows = av1c_max(min_log2_tiles - t.cols_log2, 0);
  t.rows_log2 = av1c_clamp(want_rows_log2, min_log2_rows, max_log2_rows);
  const int tw = (sb_cols + (1 << t.cols_log2) - 1) >> t.cols_log2;
  const int th = (sb_rows + (1 << t.rows_log2) - 1) >> t.rows_log2;
  int i = 0;
  for (int s = 0; s < sb_cols; s += tw) t.col_start[i++] = s << 4;
  t.col_start[i] = mi_cols;
  t.cols = i;
  i = 0;
  for (int s = 0; s < sb_rows; s += th) t.row_start[i++] = s << 4;
  t.row_start[i] = mi_rows;
  t.rows = i;
  return t;
}

// Frame header (uncompressed_header) of a shown key frame or a shown inter
// frame, without the trailing byte alignment. Inter frames use quarter sample
// motion vectors, the EIGHTTAP filter, single references and no global motion.
inline void write_frame_header(BitWriter& bw, const FrameParams& fp, const TileLayout& tl,
                               int mi_cols, int mi_rows) {
  bw.put(0, 1);  // show_existing_frame
  bw.put(fp.key ? KEY_FRAME : INTER_FRAME, 2);
  bw.put(1, 1);  // show_frame
  if (!fp.key) bw.put(0, 1);  // error_resilient_mode
  bw.put(0, 1);  // disable_cdf_update
  bw.put(0, 1);  // frame_size_override_flag
  if (!fp.key) {
    bw.put(fp.primary_ref_frame, 3);
    bw.put(fp.refresh_frame_flags, 8);
    for (int i = 0; i < REFS_PER_FRAME; i++) bw.put(fp.ref_slot, 3);  // ref_frame_idx[i]
  }
  bw.put(0, 1);  // render_and_frame_size_different
  if (!fp.key) {
    bw.put(0, 1);  // allow_high_precision_mv
    bw.put(0, 1);  // is_filter_switchable
    bw.put(0, 2);  // interpolation_filter = EIGHTTAP
    bw.put(0, 1);  // is_motion_mode_switchable
  }
  bw.put(fp.context_update_tile_id < 0, 1);  // disable_frame_end_update_cdf
  // tile_info()
  {
    const int sb_cols = (mi_cols + 15) >> 4, sb_rows = (mi_rows + 15) >> 4;
    const int min_log2_cols = tile_log2(4096 >> 6, sb_cols);
    const int max_log2_cols = tile_log2(1, av1c_min(sb_cols, 64));
    const int max_log2_rows = tile_log2(1, av1c_min(sb_rows, 64));
    const int min_log2_tiles =
        av1c_max(min_log2_cols, tile_log2((4096 * 2304) >> 12, sb_rows * sb_cols));
    bw.put(1, 1);  // uniform_tile_spacing_flag
    for (int k = min_log2_cols; k < max_log2_cols; k++) {
      const int inc = k < tl.cols_log2;
      bw.put(inc, 1);
      if (!inc) break;
    }
    const int min_log2_rows = av1c_max(min_log2_tiles - tl.cols_log2, 0);
    for (int k = min_log2_rows; k < max_log2_rows; k++) {
      const int inc = k < tl.rows_log2;
      bw.put(inc, 1);
      if (!inc) break;
    }
    if (tl.cols_log2 > 0 || tl.rows_log2 > 0) {
      bw.put(av1c_max(fp.context_update_tile_id, 0), tl.cols_log2 + tl.rows_log2);
      bw.put(tl.size_bytes - 1, 2);            // tile_size_bytes_minus_1
    }
  }
  // quantization_params()
  bw.put(fp.base_q_idx, 8);
  bw.put(0, 1);  // DeltaQYDc delta_coded
  bw.put(0, 1);  // DeltaQUDc delta_coded
  bw.put(0, 1);  // DeltaQUAc delta_coded
  bw.put(0, 1);  // using_qmatrix
  bw.put(0, 1);  // segmentation_enabled
  bw.put(0, 1);  // delta_q_present (base_q_idx > 0 always)
  // loop_filter_params()
  bw.put(fp.lf_level[0], 6);
  bw.put(fp.lf_level[1], 6);
  if (fp.lf_level[0] || fp.lf_level[1]) {
    bw.put(fp.lf_level[2], 6);
    bw.put(fp.lf_level[3], 6);
  }
  bw.put(0, 3);  // loop_filter_sharpness
  bw.put(0, 1);  // loop_filter_delta_enabled
  bw.put(fp.tx_mode_select, 1);  // tx_mode_select
  if (!fp.key) bw.put(0, 1);  // reference_select
  bw.put(fp.reduced_tx_set, 1);
  if (!fp.key)
    for (int i = 0; i < REFS_PER_FRAME; i++) bw.put(0, 1);  // is_global
}

}  // namespace av1c
