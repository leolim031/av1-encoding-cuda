# Third-party notices

av1cuda is released under the MIT License (see `LICENSE`). Parts of it derive
from other projects, which keep their own terms.

## libaom

The arithmetic of the range coder in `src/av1/entropy.h` is a port of the
daala entropy encoder in libaom (`aom_dsp/entenc.c`, `entenc.h`, `prob.h`),
and `tools/libaom_trace.patch` is a patch against libaom. The temporal filter
in `src/enc/lookahead.cpp` (`Lookahead::filter`, `plane_noise`) follows the
noise estimate and the sample weights of libaom's (`av1/encoder/temporal_filter.c`).
libaom is subject
to the BSD 2-Clause License below and to the Alliance for Open Media Patent
License 1.0 (https://aomedia.org/license/patent-license/).

```
Copyright (c) 2016, Alliance for Open Media. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in
   the documentation and/or other materials provided with the
   distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

## AV1 specification

The tables and transform kernels are generated at build time from the AV1
Bitstream & Decoding Process Specification
(https://github.com/AOMediaCodec/av1-spec), which is referenced as a git
submodule and not copied into this repository. See its `LICENSE` and
`PATENTS.md`.

## NVDECODE API headers

`third_party/nv-codec-headers/include/ffnvcodec/dynlink_cuviddec.h` and
`dynlink_nvcuvid.h` are copied unchanged from FFmpeg's nv-codec-headers
(https://github.com/FFmpeg/nv-codec-headers, commit f2053071). They declare
the hardware decoding interface of the NVIDIA driver, which `src/enc/nvdec.cu`
loads at run time. Each file carries its terms: Copyright (c) 2010-2026 NVIDIA
Corporation, MIT License.
