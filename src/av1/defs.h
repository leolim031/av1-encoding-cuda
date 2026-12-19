// Constants and small lookup tables of the AV1 specification, plus the
// host/device function qualifier shared by the CPU reference and CUDA kernels.
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define AV1C_HD __host__ __device__ inline
#else
#define AV1C_HD inline
#endif

namespace av1c {

enum : int {
  BLOCK_4X4 = 0, BLOCK_8X8 = 3, BLOCK_16X16 = 6, BLOCK_32X32 = 9, BLOCK_64X64 = 12,
};

enum : int {
  TX_4X4 = 0, TX_8X8 = 1, TX_16X16 = 2, TX_32X32 = 3, TX_64X64 = 4,
};

enum : int {
  PARTITION_NONE = 0, PARTITION_HORZ = 1, PARTITION_VERT = 2, PARTITION_SPLIT = 3,
  PARTITION_HORZ_A = 4, PARTITION_HORZ_B = 5, PARTITION_VERT_A = 6, PARTITION_VERT_B = 7,
  PARTITION_HORZ_4 = 8, PARTITION_VERT_4 = 9,
};

enum : int {
  DC_PRED = 0, V_PRED = 1, H_PRED = 2, D45_PRED = 3, D135_PRED = 4, D113_PRED = 5,
  D157_PRED = 6, D203_PRED = 7, D67_PRED = 8, SMOOTH_PRED = 9, SMOOTH_V_PRED = 10,
  SMOOTH_H_PRED = 11, PAETH_PRED = 12, UV_CFL_PRED = 13, INTRA_MODES = 13,
};

// X_Y: columns (vertical) use X, rows (horizontal) use Y.
enum : int {
  DCT_DCT = 0, ADST_DCT = 1, DCT_ADST = 2, ADST_ADST = 3, FLIPADST_DCT = 4,
  DCT_FLIPADST = 5, FLIPADST_FLIPADST = 6, ADST_FLIPADST = 7, FLIPADST_ADST = 8,
  IDTX = 9, V_DCT = 10, H_DCT = 11, V_ADST = 12, H_ADST = 13, V_FLIPADST = 14,
  H_FLIPADST = 15, TX_TYPES = 16,
};

enum : int { TX_1D_DCT = 0, TX_1D_ADST = 1, TX_1D_FLIPADST = 2, TX_1D_IDTX = 3 };

enum : int {
  OBU_SEQUENCE_HEADER = 1, OBU_TEMPORAL_DELIMITER = 2, OBU_FRAME_HEADER = 3,
  OBU_TILE_GROUP = 4, OBU_FRAME = 6,
};

enum : int { KEY_FRAME = 0, INTER_FRAME = 1, INTRA_ONLY_FRAME = 2 };

enum : int {
  INTRA_FRAME = 0, LAST_FRAME = 1, LAST2_FRAME = 2, LAST3_FRAME = 3, GOLDEN_FRAME = 4,
  BWDREF_FRAME = 5, ALTREF2_FRAME = 6, ALTREF_FRAME = 7,
  REFS_PER_FRAME = 7, NUM_REF_FRAMES = 8, PRIMARY_REF_NONE = 7,
};

// Inter prediction modes continue the YMode numbering after the intra modes.
enum : int { NEARESTMV = 13, NEARMV = 14, GLOBALMV = 15, NEWMV = 16 };
// The modes of a compound block, in the order of compound_mode: how the
// vector into its first reference is coded, then that into its second.
enum : int {
  NEAREST_NEARESTMV = 17, NEAR_NEARMV = 18, NEAREST_NEWMV = 19, NEW_NEARESTMV = 20,
  NEAR_NEWMV = 21, NEW_NEARMV = 22, GLOBAL_GLOBALMV = 23, NEW_NEWMV = 24,
};

enum : int {
  MV_JOINT_ZERO = 0, MV_JOINT_HNZVZ = 1, MV_JOINT_HZVNZ = 2, MV_JOINT_HNZVNZ = 3,
  MV_BORDER = 128, REF_CAT_LEVEL = 640, MAX_REF_MV_STACK_SIZE = 8,
};

enum : int {
  NUM_BASE_LEVELS = 2, COEFF_BASE_RANGE = 12, BR_CDF_SIZE = 4,
  SIG_COEF_CONTEXTS = 42, SIG_COEF_CONTEXTS_2D = 26, SIG_COEF_CONTEXTS_EOB = 4,
  MAX_ANGLE_DELTA = 3, ANGLE_STEP = 3,
};

AV1C_HD int av1c_clamp(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
AV1C_HD int av1c_min(int a, int b) { return a < b ? a : b; }
AV1C_HD int av1c_max(int a, int b) { return a > b ? a : b; }
AV1C_HD int av1c_abs(int a) { return a < 0 ? -a : a; }
// Round2 of the specification; the shift is arithmetic for negative values.
AV1C_HD int32_t av1c_round2(int32_t x, int n) { return n == 0 ? x : (x + (1 << (n - 1))) >> n; }
AV1C_HD int64_t av1c_round2_64(int64_t x, int n) {
  return n == 0 ? x : (x + ((int64_t)1 << (n - 1))) >> n;
}

// Square blocks only: a block is described by log2 of its side in luma samples (3..6).
AV1C_HD int block_size_from_log2(int bl) { return 3 * (bl - 2); }  // 8x8 -> BLOCK_8X8 ...
AV1C_HD int tx_size_from_log2(int tl) { return tl - 2; }           // 4 -> TX_4X4 ...

// Intra_Mode_Context
AV1C_HD int intra_mode_ctx(int mode) {
  static const uint8_t t[INTRA_MODES] = {0, 1, 2, 3, 4, 4, 4, 4, 3, 0, 1, 2, 0};
  return t[mode];
}

// Mode_To_Txfm
AV1C_HD int mode_to_txfm(int uv_mode) {
  static const uint8_t t[14] = {DCT_DCT,  ADST_DCT, DCT_ADST,  DCT_DCT,  ADST_ADST,
                                ADST_DCT, DCT_ADST, DCT_ADST,  ADST_DCT, ADST_ADST,
                                ADST_DCT, DCT_ADST, ADST_ADST, DCT_DCT};
  return t[uv_mode];
}

AV1C_HD int is_directional_mode(int mode) { return mode >= V_PRED && mode <= D67_PRED; }

// Vertical (column) and horizontal (row) 1D transform of a 2D transform type.
AV1C_HD int tx_type_col(int t) {
  static const uint8_t v[TX_TYPES] = {TX_1D_DCT,      TX_1D_ADST,     TX_1D_DCT,
                                      TX_1D_ADST,     TX_1D_FLIPADST, TX_1D_DCT,
                                      TX_1D_FLIPADST, TX_1D_ADST,     TX_1D_FLIPADST,
                                      TX_1D_IDTX,     TX_1D_DCT,      TX_1D_IDTX,
                                      TX_1D_ADST,     TX_1D_IDTX,     TX_1D_FLIPADST,
                                      TX_1D_IDTX};
  return v[t];
}
AV1C_HD int tx_type_row(int t) {
  static const uint8_t h[TX_TYPES] = {TX_1D_DCT,      TX_1D_DCT,      TX_1D_ADST,
                                      TX_1D_ADST,     TX_1D_DCT,      TX_1D_FLIPADST,
                                      TX_1D_FLIPADST, TX_1D_FLIPADST, TX_1D_ADST,
                                      TX_1D_IDTX,     TX_1D_IDTX,     TX_1D_DCT,
                                      TX_1D_IDTX,     TX_1D_ADST,     TX_1D_IDTX,
                                      TX_1D_FLIPADST};
  return h[t];
}

// Transform set for intra blocks with square transforms (get_tx_set):
// 0 = DCT only, 1 = TX_SET_INTRA_1, 2 = TX_SET_INTRA_2.
AV1C_HD int intra_tx_set(int tx_size, int reduced_tx_set) {
  if (tx_size >= TX_32X32) return 0;
  if (reduced_tx_set || tx_size == TX_16X16) return 2;
  return 1;
}

// Symbol value of a transform type inside TX_SET_INTRA_1 / TX_SET_INTRA_2, or -1.
AV1C_HD int intra_tx_type_symbol(int set, int tx_type) {
  // Tx_Type_Intra_Inv_Set1 = { IDTX, DCT_DCT, V_DCT, H_DCT, ADST_ADST, ADST_DCT, DCT_ADST }
  // Tx_Type_Intra_Inv_Set2 = { IDTX, DCT_DCT, ADST_ADST, ADST_DCT, DCT_ADST }
  static const int8_t s1[TX_TYPES] = {1, 5, 6, 4, -1, -1, -1, -1, -1, 0, 2, 3, -1, -1, -1, -1};
  static const int8_t s2[TX_TYPES] = {1, 3, 4, 2, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, -1};
  return set == 1 ? s1[tx_type] : (set == 2 ? s2[tx_type] : (tx_type == DCT_DCT ? 0 : -1));
}

}  // namespace av1c
