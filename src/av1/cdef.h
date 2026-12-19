// Parameters of the constrained directional enhancement filter of a frame
// (cdef_params(), section 5.9.19 of the AV1 specification). The filter itself
// is in enc/cdef_kernels.h.
#pragma once
#include <cstdint>

namespace av1c {

enum : int { CDEF_MAX_BITS = 3, CDEF_MAX_SETS = 1 << CDEF_MAX_BITS };

struct CdefParams {
  int enable = 0;   // enable_cdef of the sequence: the frame header has the parameters
  int damping = 3;  // CdefDamping, 3 to 6
  int bits = 0;     // cdef_bits: every 64x64 area with a block that is not skipped
                    // names one of 1 << bits strength sets
  // Per set: primary and secondary strength of luma, then of chroma. A
  // primary strength is 0 to 15; a secondary one is 0, 1, 2 or 4.
  uint8_t str[CDEF_MAX_SETS][4] = {};

  // Whether any set changes a sample.
  bool filters() const {
    if (!enable) return false;
    for (int i = 0; i < (1 << bits); i++)
      if (str[i][0] | str[i][1] | str[i][2] | str[i][3]) return true;
    return false;
  }
};

}  // namespace av1c
