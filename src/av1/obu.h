// OBU, sequence header and frame header writers (sections 5.3 - 5.9 of the
// AV1 specification) for the subset of features the encoder uses.
#pragma once
#include <cstdint>
#include <vector>

#include "cdef.h"
#include "defs.h"
#include "restoration.h"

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
  int enable_cdef = 0; // frame headers carry cdef_params()
  // > 0: frames carry an order hint of this many bits (enable_order_hint).
  int order_hint_bits = 0;
  int enable_ref_frame_mvs = 0;  // with order hints: frames may use the motion field
  int enable_restoration = 0;  // frame headers carry lr_params()
  int enable_intra_edge_filter = 0;  // directional prediction filters the edges it predicts from
  int enable_filter_intra = 0;     // luma blocks with DC_PRED say whether a recursive filter predicts them
  int enable_masked_compound = 0;  // compound blocks say whether they blend with a mask
};

struct TileLayout {
  int cols_log2 = 0, rows_log2 = 0;
  int cols = 1, rows = 1;
  int col_start[65] = {0};  // in MI units, cols + 1 entries
  int row_start[65] = {0};
  int size_bytes = 4;       // TileSizeBytes
};

struct FrameParams {
  bool key = true;             // shown key frame, otherwise an inter frame
  bool show_frame = true;      // false: an inter frame that a later show_existing_frame shows
  int base_q_idx = 100;
  int delta_q_res_log2 = -1;   // >= 0: superblocks code quantizers of their own, which
                               // differ from base_q_idx by multiples of 1 << this (0..3)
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
  // CDEF: written when cdef.enable is set, which must be enable_cdef of the
  // sequence header.
  CdefParams cdef;
  // Slots GOLDEN_FRAME and LAST2_FRAME point to; -1: ref_slot like the other
  // names. No block refers to LAST2_FRAME: it only names the slot whose CDFs
  // the frame starts from.
  int gold_slot = -1, last2_slot = -1;
  bool reference_select = false;  // inter frames: blocks say whether they are compound blocks
  // Order hints (order_hint_bits and enable_ref_frame_mvs are those of the
  // sequence header). hints[i] is RefOrderHint of the slot LAST_FRAME + i
  // points to; the frame header itself does not carry them.
  int order_hint_bits = 0, order_hint = 0;
  bool enable_ref_frame_mvs = false, use_ref_frame_mvs = false;
  uint8_t hints[REFS_PER_FRAME] = {0, 0, 0, 0, 0, 0, 0};
  bool skip_mode_present = false;  // needs skip_mode_frames() to allow it
  // Slots BWDREF_FRAME, ALTREF2_FRAME and ALTREF_FRAME point to; -1: ref_slot.
  int bwd_slot = -1, alt2_slot = -1, alt_slot = -1;
  // Loop restoration: written when lr.enable is set, which must be
  // enable_restoration of the sequence header.
  LrParams lr;
  // Inter frames: interpolation_filter (EIGHTTAP 0 to BILINEAR 3, or 4:
  // blocks name theirs, is_filter_switchable), allow_high_precision_mv.
  int interp_filter = 0;
  bool high_precision_mv = false;
  bool motion_switchable = false;  // blocks say whether they are OBMC blocks (is_motion_mode_switchable)
};

// The slot reference name LAST_FRAME + i points to.
inline int frame_ref_slot(const FrameParams& fp, int i) {
  if (i == GOLDEN_FRAME - LAST_FRAME && fp.gold_slot >= 0) return fp.gold_slot;
  if (i == LAST2_FRAME - LAST_FRAME && fp.last2_slot >= 0) return fp.last2_slot;
  if (i == BWDREF_FRAME - LAST_FRAME && fp.bwd_slot >= 0) return fp.bwd_slot;
  if (i == ALTREF2_FRAME - LAST_FRAME && fp.alt2_slot >= 0) return fp.alt2_slot;
  if (i == ALTREF_FRAME - LAST_FRAME && fp.alt_slot >= 0) return fp.alt_slot;
  return fp.ref_slot;
}

// get_relative_dist: how far order hint a is after order hint b.
inline int relative_dist(int bits, int a, int b) {
  if (bits <= 0) return 0;
  const int m = 1 << (bits - 1);
  const int diff = a - b;
  return (diff & (m - 1)) - (diff & m);
}

// skip_mode_params: the two references of skip mode blocks, as reference
// names, when the frame allows skip mode (false otherwise).
inline bool skip_mode_frames(const FrameParams& fp, int frames[2]) {
  if (fp.key || !fp.reference_select || fp.order_hint_bits <= 0) return false;
  const int bits = fp.order_hint_bits;
  int forward = -1, backward = -1, forward_hint = 0, backward_hint = 0;
  for (int i = 0; i < REFS_PER_FRAME; i++) {
    const int hint = fp.hints[i];
    if (relative_dist(bits, hint, fp.order_hint) < 0) {
      if (forward < 0 || relative_dist(bits, hint, forward_hint) > 0) forward = i, forward_hint = hint;
    } else if (relative_dist(bits, hint, fp.order_hint) > 0) {
      if (backward < 0 || relative_dist(bits, hint, backward_hint) < 0) backward = i, backward_hint = hint;
    }
  }
  if (forward < 0) return false;
  int second = backward;
  if (second < 0) {
    int second_hint = 0;
    for (int i = 0; i < REFS_PER_FRAME; i++) {
      const int hint = fp.hints[i];
      if (relative_dist(bits, hint, forward_hint) < 0 &&
          (second < 0 || relative_dist(bits, hint, second_hint) > 0))
        second = i, second_hint = hint;
    }
    if (second < 0) return false;
  }
  frames[0] = LAST_FRAME + av1c_min(forward, second);
  frames[1] = LAST_FRAME + av1c_max(forward, second);
  return true;
}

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
  bw.put(sp.enable_filter_intra, 1);
  bw.put(sp.enable_intra_edge_filter, 1);
  bw.put(0, 1);  // enable_interintra_compound
  bw.put(sp.enable_masked_compound, 1);
  bw.put(0, 1);  // enable_warped_motion
  bw.put(0, 1);  // enable_dual_filter
  bw.put(sp.order_hint_bits > 0, 1);  // enable_order_hint
  if (sp.order_hint_bits > 0) {
    bw.put(0, 1);  // enable_jnt_comp
    bw.put(sp.enable_ref_frame_mvs, 1);
  }
  bw.put(0, 1);  // seq_choose_screen_content_tools
  bw.put(0, 1);  // seq_force_screen_content_tools
  if (sp.order_hint_bits > 0) bw.put(sp.order_hint_bits - 1, 3);  // order_hint_bits_minus_1
  bw.put(0, 1);  // enable_superres
  bw.put(sp.enable_cdef, 1);
  bw.put(sp.enable_restoration, 1);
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

// Frame header (uncompressed_header) of a shown key frame or an inter frame,
// without the trailing byte alignment. Inter frames use the motion vector
// precision and interpolation filter of fp, and no global motion.
inline void write_frame_header(BitWriter& bw, const FrameParams& fp, const TileLayout& tl,
                               int mi_cols, int mi_rows) {
  bw.put(0, 1);  // show_existing_frame
  bw.put(fp.key ? KEY_FRAME : INTER_FRAME, 2);
  bw.put(fp.key || fp.show_frame, 1);  // show_frame
  if (!fp.key && !fp.show_frame) bw.put(1, 1);  // showable_frame
  if (!fp.key) bw.put(0, 1);  // error_resilient_mode
  bw.put(0, 1);  // disable_cdf_update
  bw.put(0, 1);  // frame_size_override_flag
  if (fp.order_hint_bits > 0) bw.put(fp.order_hint, fp.order_hint_bits);
  if (!fp.key) {
    bw.put(fp.primary_ref_frame, 3);
    bw.put(fp.refresh_frame_flags, 8);
    if (fp.order_hint_bits > 0) bw.put(0, 1);  // frame_refs_short_signaling
    for (int i = 0; i < REFS_PER_FRAME; i++) bw.put(frame_ref_slot(fp, i), 3);  // ref_frame_idx[i]
  }
  bw.put(0, 1);  // render_and_frame_size_different
  if (!fp.key) {
    bw.put(fp.high_precision_mv, 1);  // allow_high_precision_mv
    bw.put(fp.interp_filter == 4, 1);  // is_filter_switchable
    if (fp.interp_filter != 4) bw.put(fp.interp_filter, 2);  // interpolation_filter
    bw.put(fp.motion_switchable, 1);  // is_motion_mode_switchable
    if (fp.enable_ref_frame_mvs) bw.put(fp.use_ref_frame_mvs, 1);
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
  // delta_q_params() (base_q_idx > 0 always) and delta_lf_params()
  bw.put(fp.delta_q_res_log2 >= 0, 1);  // delta_q_present
  if (fp.delta_q_res_log2 >= 0) {
    bw.put(fp.delta_q_res_log2, 2);     // delta_q_res
    bw.put(0, 1);                       // delta_lf_present (allow_intrabc is 0)
  }
  // loop_filter_params()
  bw.put(fp.lf_level[0], 6);
  bw.put(fp.lf_level[1], 6);
  if (fp.lf_level[0] || fp.lf_level[1]) {
    bw.put(fp.lf_level[2], 6);
    bw.put(fp.lf_level[3], 6);
  }
  bw.put(0, 3);  // loop_filter_sharpness
  bw.put(0, 1);  // loop_filter_delta_enabled
  if (fp.cdef.enable) {  // cdef_params()
    bw.put(fp.cdef.damping - 3, 2);  // cdef_damping_minus_3
    bw.put(fp.cdef.bits, 2);         // cdef_bits
    for (int i = 0; i < (1 << fp.cdef.bits); i++)
      for (int j = 0; j < 4; j += 2) {  // luma, then chroma
        bw.put(fp.cdef.str[i][j], 4);   // cdef_y_pri_strength, cdef_uv_pri_strength
        // cdef_y_sec_strength, cdef_uv_sec_strength: 3 stands for 4
        bw.put(fp.cdef.str[i][j + 1] == 4 ? 3 : fp.cdef.str[i][j + 1], 2);
      }
  }
  if (fp.lr.enable) {  // lr_params()
    for (int i = 0; i < 3; i++) bw.put(lr_type_code(fp.lr.type[i]), 2);  // lr_type
    if (fp.lr.uses()) {
      bw.put(fp.lr.unit_shift > 0, 1);  // lr_unit_shift
      if (fp.lr.unit_shift > 0) bw.put(fp.lr.unit_shift > 1, 1);  // lr_unit_extra_shift
      if (fp.lr.type[1] != RESTORE_NONE || fp.lr.type[2] != RESTORE_NONE) bw.put(fp.lr.uv_shift, 1);
    }
  }
  bw.put(fp.tx_mode_select, 1);  // tx_mode_select
  if (!fp.key) bw.put(fp.reference_select, 1);
  {  // skip_mode_params()
    int frames[2];
    if (skip_mode_frames(fp, frames)) bw.put(fp.skip_mode_present, 1);
  }
  bw.put(fp.reduced_tx_set, 1);
  if (!fp.key)
    for (int i = 0; i < REFS_PER_FRAME; i++) bw.put(0, 1);  // is_global
}

// The frame header OBU of a frame that shows the frame in reference slot
// `slot` (show_existing_frame). That frame must be an inter frame: a shown
// key frame is not showable a second time.
inline std::vector<uint8_t> write_show_existing_frame(int slot) {
  BitWriter bw;
  bw.put(1, 1);     // show_existing_frame
  bw.put(slot, 3);  // frame_to_show_map_idx
  bw.trailing_bits();
  return bw.bytes();
}

}  // namespace av1c
