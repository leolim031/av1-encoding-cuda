// The adaptive CDF set of one tile, initialised from the default tables of the
// specification.
#pragma once
#include <cstring>

#include "av1c_spec_tables.h"

namespace av1c {

struct TileCdfs {
  uint16_t skip[3][3];
  uint16_t delta_q[5];
  uint16_t intra_frame_y_mode[5][5][14];
  uint16_t uv_mode_cfl_not_allowed[13][14];
  uint16_t uv_mode_cfl_allowed[13][15];
  uint16_t cfl_sign[9];
  uint16_t cfl_alpha[6][17];
  uint16_t angle_delta[8][8];
  uint16_t partition_w8[4][5];
  uint16_t partition_w16[4][11];
  uint16_t partition_w32[4][11];
  uint16_t partition_w64[4][11];
  uint16_t intra_tx_type_set1[2][13][8];
  uint16_t intra_tx_type_set2[3][13][6];

  // Inter frames. The motion vector tables are those of MvCtx 0.
  uint16_t y_mode[4][14];
  uint16_t is_inter[4][3];
  uint16_t single_ref[3][6][3];
  uint16_t comp_mode[5][3];
  uint16_t comp_ref_type[5][3];
  uint16_t uni_comp_ref[3][3][3];
  uint16_t compound_mode[8][9];
  uint16_t skip_mode[3][3];
  uint16_t new_mv[6][3];
  uint16_t zero_mv[2][3];
  uint16_t ref_mv[6][3];
  uint16_t drl_mode[3][3];
  uint16_t inter_tx_type_set3[4][3];
  uint16_t inter_tx_type_set1[2][17];  // with reduced_tx_set 0
  uint16_t inter_tx_type_set2[13];
  uint16_t txfm_split[21][3];
  uint16_t mv_joint[5];
  uint16_t mv_sign[2][3];
  uint16_t mv_class[2][12];
  uint16_t mv_class0_bit[2][3];
  uint16_t mv_class0_fr[2][2][5];
  uint16_t mv_fr[2][5];
  uint16_t mv_bit[2][10][3];
  // Interpolation filters chosen by blocks; 1/8-sample motion vectors.
  uint16_t interp_filter[16][4];
  uint16_t mv_class0_hp[2][3];
  uint16_t mv_hp[2][3];
  uint16_t use_obmc[22][3];  // by block size
  // Compound blocks that blend with a mask.
  uint16_t comp_group_idx[6][3];
  uint16_t compound_type[22][3];  // by block size
  uint16_t wedge_index[22][17];
  // Luma blocks predicted by a recursive filter (filter-intra).
  uint16_t filter_intra[22][3];  // by block size
  uint16_t filter_intra_mode[6];

  uint16_t txb_skip[5][13][3];
  uint16_t eob_pt_16[2][2][6];
  uint16_t eob_pt_32[2][2][7];
  uint16_t eob_pt_64[2][2][8];
  uint16_t eob_pt_128[2][2][9];
  uint16_t eob_pt_256[2][2][10];
  uint16_t eob_pt_512[2][11];
  uint16_t eob_pt_1024[2][12];
  uint16_t eob_extra[5][2][9][3];
  uint16_t dc_sign[2][3][3];
  uint16_t coeff_base_eob[5][2][4][4];
  uint16_t coeff_base[5][2][42][5];
  uint16_t coeff_br[5][2][21][5];

  // Intra blocks in inter frames: tx_depth by the largest transform size of
  // the block (8x8, 16x16, 32x32, 64x64).
  uint16_t tx_8x8[3][3];
  uint16_t tx_16x16[3][4];
  uint16_t tx_32x32[3][4];
  uint16_t tx_64x64[3][4];

  // Loop restoration.
  uint16_t use_wiener[3];
  uint16_t use_sgrproj[3];
  uint16_t restoration_type[4];

  // Index of the coefficient CDF set for a quantizer index (init_coeff_cdfs).
  static int coeff_q_ctx(int base_q_idx) {
    return base_q_idx <= 20 ? 0 : (base_q_idx <= 60 ? 1 : (base_q_idx <= 120 ? 2 : 3));
  }

  void init(int base_q_idx) {
#define AV1C_COPY(dst, src)                                   \
  static_assert(sizeof(dst) == sizeof(src), "cdf table size"); \
  memcpy(dst, src, sizeof(dst))
    AV1C_COPY(skip, spec::Default_Skip_Cdf);
    AV1C_COPY(delta_q, spec::Default_Delta_Q_Cdf);
    AV1C_COPY(intra_frame_y_mode, spec::Default_Intra_Frame_Y_Mode_Cdf);
    AV1C_COPY(uv_mode_cfl_not_allowed, spec::Default_Uv_Mode_Cfl_Not_Allowed_Cdf);
    AV1C_COPY(uv_mode_cfl_allowed, spec::Default_Uv_Mode_Cfl_Allowed_Cdf);
    AV1C_COPY(cfl_sign, spec::Default_Cfl_Sign_Cdf);
    AV1C_COPY(cfl_alpha, spec::Default_Cfl_Alpha_Cdf);
    AV1C_COPY(angle_delta, spec::Default_Angle_Delta_Cdf);
    AV1C_COPY(partition_w8, spec::Default_Partition_W8_Cdf);
    AV1C_COPY(partition_w16, spec::Default_Partition_W16_Cdf);
    AV1C_COPY(partition_w32, spec::Default_Partition_W32_Cdf);
    AV1C_COPY(partition_w64, spec::Default_Partition_W64_Cdf);
    AV1C_COPY(intra_tx_type_set1, spec::Default_Intra_Tx_Type_Set1_Cdf);
    AV1C_COPY(intra_tx_type_set2, spec::Default_Intra_Tx_Type_Set2_Cdf);
    AV1C_COPY(y_mode, spec::Default_Y_Mode_Cdf);
    AV1C_COPY(is_inter, spec::Default_Is_Inter_Cdf);
    AV1C_COPY(single_ref, spec::Default_Single_Ref_Cdf);
    AV1C_COPY(comp_mode, spec::Default_Comp_Mode_Cdf);
    AV1C_COPY(comp_ref_type, spec::Default_Comp_Ref_Type_Cdf);
    AV1C_COPY(uni_comp_ref, spec::Default_Uni_Comp_Ref_Cdf);
    AV1C_COPY(compound_mode, spec::Default_Compound_Mode_Cdf);
    AV1C_COPY(skip_mode, spec::Default_Skip_Mode_Cdf);
    AV1C_COPY(new_mv, spec::Default_New_Mv_Cdf);
    AV1C_COPY(zero_mv, spec::Default_Zero_Mv_Cdf);
    AV1C_COPY(ref_mv, spec::Default_Ref_Mv_Cdf);
    AV1C_COPY(drl_mode, spec::Default_Drl_Mode_Cdf);
    AV1C_COPY(inter_tx_type_set3, spec::Default_Inter_Tx_Type_Set3_Cdf);
    AV1C_COPY(inter_tx_type_set1, spec::Default_Inter_Tx_Type_Set1_Cdf);
    AV1C_COPY(inter_tx_type_set2, spec::Default_Inter_Tx_Type_Set2_Cdf);
    AV1C_COPY(txfm_split, spec::Default_Txfm_Split_Cdf);
    AV1C_COPY(mv_joint, spec::Default_Mv_Joint_Cdf);
    AV1C_COPY(mv_class, spec::Default_Mv_Class_Cdf);
    AV1C_COPY(mv_class0_fr, spec::Default_Mv_Class0_Fr_Cdf);
    AV1C_COPY(mv_fr, spec::Default_Mv_Fr_Cdf);
    for (int comp = 0; comp < 2; comp++) {
      AV1C_COPY(mv_sign[comp], spec::Default_Mv_Sign_Cdf);
      AV1C_COPY(mv_class0_bit[comp], spec::Default_Mv_Class0_Bit_Cdf);
      AV1C_COPY(mv_bit[comp], spec::Default_Mv_Bit_Cdf);
      AV1C_COPY(mv_class0_hp[comp], spec::Default_Mv_Class0_Hp_Cdf);
      AV1C_COPY(mv_hp[comp], spec::Default_Mv_Hp_Cdf);
    }
    AV1C_COPY(interp_filter, spec::Default_Interp_Filter_Cdf);
    AV1C_COPY(use_obmc, spec::Default_Use_Obmc_Cdf);
    AV1C_COPY(comp_group_idx, spec::Default_Comp_Group_Idx_Cdf);
    AV1C_COPY(compound_type, spec::Default_Compound_Type_Cdf);
    AV1C_COPY(wedge_index, spec::Default_Wedge_Index_Cdf);
    AV1C_COPY(filter_intra, spec::Default_Filter_Intra_Cdf);
    AV1C_COPY(filter_intra_mode, spec::Default_Filter_Intra_Mode_Cdf);
    const int q = coeff_q_ctx(base_q_idx);
    AV1C_COPY(txb_skip, spec::Default_Txb_Skip_Cdf[q]);
    AV1C_COPY(eob_pt_16, spec::Default_Eob_Pt_16_Cdf[q]);
    AV1C_COPY(eob_pt_32, spec::Default_Eob_Pt_32_Cdf[q]);
    AV1C_COPY(eob_pt_64, spec::Default_Eob_Pt_64_Cdf[q]);
    AV1C_COPY(eob_pt_128, spec::Default_Eob_Pt_128_Cdf[q]);
    AV1C_COPY(eob_pt_256, spec::Default_Eob_Pt_256_Cdf[q]);
    AV1C_COPY(eob_pt_512, spec::Default_Eob_Pt_512_Cdf[q]);
    AV1C_COPY(eob_pt_1024, spec::Default_Eob_Pt_1024_Cdf[q]);
    AV1C_COPY(eob_extra, spec::Default_Eob_Extra_Cdf[q]);
    AV1C_COPY(dc_sign, spec::Default_Dc_Sign_Cdf[q]);
    AV1C_COPY(coeff_base_eob, spec::Default_Coeff_Base_Eob_Cdf[q]);
    AV1C_COPY(coeff_base, spec::Default_Coeff_Base_Cdf[q]);
    AV1C_COPY(coeff_br, spec::Default_Coeff_Br_Cdf[q]);
    AV1C_COPY(tx_8x8, spec::Default_Tx_8x8_Cdf);
    AV1C_COPY(tx_16x16, spec::Default_Tx_16x16_Cdf);
    AV1C_COPY(tx_32x32, spec::Default_Tx_32x32_Cdf);
    AV1C_COPY(tx_64x64, spec::Default_Tx_64x64_Cdf);
    AV1C_COPY(use_wiener, spec::Default_Use_Wiener_Cdf);
    AV1C_COPY(use_sgrproj, spec::Default_Use_Sgrproj_Cdf);
    AV1C_COPY(restoration_type, spec::Default_Restoration_Type_Cdf);
#undef AV1C_COPY
  }

  // What load_cdfs does to a saved set: the symbol counters start at zero.
  // The key frame mode CDF is not part of a saved set.
  void start_from_saved() {
    zero_counters(*this);
    memcpy(intra_frame_y_mode, spec::Default_Intra_Frame_Y_Mode_Cdf, sizeof(intra_frame_y_mode));
  }

 private:
  // Every CDF array ends with its counter.
  template <size_t N>
  static void zero_array(uint16_t (&a)[N]) { a[N - 1] = 0; }
  template <class T, size_t N>
  static void zero_array(T (&a)[N]) {
    for (T& x : a) zero_array(x);
  }
  static void zero_counters(TileCdfs& c) {
#define AV1C_Z(name) zero_array(c.name)
    AV1C_Z(skip); AV1C_Z(delta_q); AV1C_Z(uv_mode_cfl_not_allowed); AV1C_Z(uv_mode_cfl_allowed); AV1C_Z(angle_delta);
    AV1C_Z(partition_w8); AV1C_Z(partition_w16); AV1C_Z(partition_w32); AV1C_Z(partition_w64);
    AV1C_Z(intra_tx_type_set1); AV1C_Z(intra_tx_type_set2); AV1C_Z(y_mode); AV1C_Z(is_inter);
    AV1C_Z(comp_mode); AV1C_Z(comp_ref_type); AV1C_Z(uni_comp_ref); AV1C_Z(compound_mode); AV1C_Z(skip_mode);
    AV1C_Z(single_ref); AV1C_Z(new_mv); AV1C_Z(zero_mv); AV1C_Z(ref_mv); AV1C_Z(drl_mode);
    AV1C_Z(inter_tx_type_set3); AV1C_Z(txfm_split); AV1C_Z(mv_joint); AV1C_Z(mv_sign);
    AV1C_Z(mv_class); AV1C_Z(mv_class0_bit); AV1C_Z(mv_class0_fr); AV1C_Z(mv_fr); AV1C_Z(mv_bit);
    AV1C_Z(interp_filter); AV1C_Z(mv_class0_hp); AV1C_Z(mv_hp); AV1C_Z(use_obmc);
    AV1C_Z(comp_group_idx); AV1C_Z(compound_type); AV1C_Z(wedge_index);
    AV1C_Z(filter_intra); AV1C_Z(filter_intra_mode);
    AV1C_Z(txb_skip); AV1C_Z(eob_pt_16); AV1C_Z(eob_pt_32); AV1C_Z(eob_pt_64); AV1C_Z(eob_pt_128);
    AV1C_Z(eob_pt_256); AV1C_Z(eob_pt_512); AV1C_Z(eob_pt_1024); AV1C_Z(eob_extra); AV1C_Z(dc_sign);
    AV1C_Z(coeff_base_eob); AV1C_Z(coeff_base); AV1C_Z(coeff_br);
    AV1C_Z(tx_8x8); AV1C_Z(tx_16x16); AV1C_Z(tx_32x32); AV1C_Z(tx_64x64);
    AV1C_Z(use_wiener); AV1C_Z(use_sgrproj); AV1C_Z(restoration_type);
    AV1C_Z(inter_tx_type_set1); AV1C_Z(inter_tx_type_set2); AV1C_Z(cfl_sign); AV1C_Z(cfl_alpha);
#undef AV1C_Z
  }
};

}  // namespace av1c
