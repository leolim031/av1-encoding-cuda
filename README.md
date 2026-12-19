<p align="center">
  <img src="docs/images/banner.png" alt="av1cuda: GPU-native AV1 encoder in CUDA" width="100%">
</p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img alt="codec AV1" src="https://img.shields.io/badge/codec-AV1-2ea44f">
  <img alt="runs on any CUDA GPU" src="https://img.shields.io/badge/runs%20on-any%20CUDA%20GPU-76b900?logo=nvidia&logoColor=white">
  <img alt="C++17" src="https://img.shields.io/badge/C%2B%2B-17-00599c?logo=cplusplus&logoColor=white">
  <img alt="conformance 557/557" src="https://img.shields.io/badge/conformance-557%2F557-2ea44f">
  <img alt="1080p 267 to 295 fps" src="https://img.shields.io/badge/1080p-267%E2%80%93295%20fps-1f6feb">
  <img alt="4K 93 to 111 fps" src="https://img.shields.io/badge/4K-93%E2%80%93111%20fps-1f6feb">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-97ca00"></a>
</p>

# av1cuda

**An AV1 video encoder written from scratch in CUDA. It runs on any NVIDIA GPU that runs CUDA, with or without an AV1 hardware encoder.**

Hardware AV1 encoding only exists on RTX 40 and 50 cards; on everything older, `av1_nvenc` answers *Codec not supported* and software encoders keep every CPU core busy. `av1cuda` does not use the hardware encoder at all. Motion search, prediction, transforms, quantisation, reconstruction and the loop filters are ordinary CUDA kernels, so a card that runs CUDA can encode AV1 with it: RTX 30 and 20, GTX 16 and 10 series, and the rest. The CPU only writes the bitstream, one thread per tile.

- **Any CUDA card.** Nothing depends on NVENC or on one GPU generation. The kernels compile for every GPU generation CUDA 12.8 supports, from compute capability 5.0 (the GTX 900 generation) to 12.0 (RTX 50 series), and the build picks the one in your machine.
- **Fast.** 267–295 fps at 1080p and 93–111 fps at 4K with the default preset on an RTX 3090 Ti, the card it was developed on; 322–348 and 106–112 fps with `--preset fastest`.
- **Correct.** Every stream of the 557 conformance cases decodes with both `libdav1d` and `libaom` to exactly the pixels the encoder reconstructed. The CPU and GPU paths produce identical bits.
- **Usable.** Constant quality or average bitrate, scene-cut key frames, pipes in and out, H.264 and HEVC input decoded on the GPU, and one command that turns any video into AV1 with its audio.
- **Not finished.** At the same PSNR the default preset needs 16–24% more bits than the HEVC hardware encoder of the same card and about as many as SVT-AV1 preset 10. `--preset max`, which puts compression first, needs 20% fewer than preset 10 but still 8% more than preset 8, and is much slower. Measured with VMAF the gap to SVT-AV1 is wider. The [numbers](#results) and the [roadmap](#status-and-roadmap) are below.

## Results

Measured on an RTX 3090 Ti with a Ryzen 9 5950X. The other encoders are the ffmpeg builds of `hevc_nvenc` and SVT-AV1 on the same machine.

### Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
  <img src="docs/images/speed-light.svg" alt="Bar chart of encoding speed at 1080p and 4K" width="860">
</picture>

| Clip | av1cuda | av1cuda `--preset fastest` | SVT-AV1 preset 12 | hevc_nvenc p5 | hevc_nvenc p1 |
|---|---|---|---|---|---|
| pedestrian_area 1080p, 2.4 Mbit/s | 271 (240) fps | 328 (285) fps | 263 | 273 | 644 |
| crowd_run 1080p, 34 Mbit/s | 267 (243) fps | 322 (289) fps | 191 | 268 | 546 |
| mandelbrot with noise 1080p, 23 Mbit/s | 295 (250) fps | 348 (290) fps | 260 | 277 | 578 |
| mandelbrot with noise 4K, 45 Mbit/s | 111 (94) fps | 112 (94) fps | 47 | 71 | 176 |
| crowd_run upscaled to 4K, 54 Mbit/s | 93 (80) fps | 106 (90) fps | 30 | 65 | 148 |

The first av1cuda number is the steady state, the one in brackets counts the whole process from start to exit, as the other columns do. All of them include reading the y4m file and writing the stream. The bitrates are those of the default preset; `fastest` switches the newer tools off and needs more bits for the same picture (see below).

When the input is H.264 or HEVC, the GPU decodes it (`--nvdec`) and the frames never pass through host memory: 312–315 fps at 1080p with the default preset, 388–396 fps with `fastest`.

### Compression

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/rd-dark.svg">
  <img src="docs/images/rd-light.svg" alt="Rate-distortion curves on crowd_run and pedestrian_area" width="860">
</picture>

Extra bitrate av1cuda needs for the same PSNR (BD-rate, 60 frames per clip, lower is better):

| Clip | against hevc_nvenc p5, no B-frames | against hevc_nvenc p5, 3 B-frames | against SVT-AV1 preset 10 |
|---|---|---|---|
| crowd_run 720p | +4.5% | +7.4% | **−17.3%** |
| crowd_run 1080p50 | +5.0% | +5.7% | **−13.3%** |
| bus CIF | +5.9% | +14.5% | **−11.0%** |
| foreman CIF | +21.4% | +34.7% | +2.4% |
| pedestrian_area 720p | +30.4% | +46.7% | +14.1% |
| pedestrian_area 1080p25 | +30.9% | +33.9% | +16.9% |
| mean | +16.3% | +23.8% | **−1.4%** |

`hevc_nvenc` stands in for the AV1 hardware encoder of newer cards, which this machine cannot run. The result depends on the content: on detailed, high-motion footage av1cuda needs 11–17% fewer bits than SVT-AV1 preset 10, on large smooth objects in fast motion 14–17% more. PSNR flatters it: measured with VMAF on the four HD clips, av1cuda needs 21% more bits than SVT-AV1 preset 10 and 13% more than `hevc_nvenc` with B-frames. [docs/comparison.md](docs/comparison.md) (in Chinese) has twelve reference encoders, longer clips and an estimate of the distance to the AV1 hardware encoder of RTX 40 and 50 cards.

`--preset` trades speed for bits:

| Preset | Tools on top of the one before | 1080p, steady state | against hevc_nvenc p5, no B-frames | against SVT-AV1 preset 10 |
|---|---|---|---|---|
| `fastest` | deblocking, rate-distortion quantisation | 322–348 fps | +37.1% | +17.8% |
| `fast` | CDEF, a long-term second reference, B-frames | 292–313 fps | +17.9% | −0.1% |
| `balanced` (default) | intra blocks in inter frames | 267–295 fps | +16.3% | −1.4% |
| `quality` | more rounds of intra blocks | 226–290 fps | +13.9% | −3.5% |
| `max` | motion decisions by cost, 3 B-frames in a pyramid, rate-distortion decisions in key frames, a quantiser per superblock | 64–113 fps | −5.1% | −19.9% |

The first four are ordered by speed. `max` puts compression first: 18% fewer bits than the default preset, 20% fewer than SVT-AV1 preset 10 (level with it by VMAF), 8% more than preset 8. Its inter frames have a single tile and the bitstream is written by one thread, so it slows down as the bitrate goes up.

### What it looks like

<p align="center">
  <img src="docs/images/compare_crowd_run.png" alt="Crop of crowd_run: source, av1cuda and hevc_nvenc at 20 Mbit/s" width="100%">
</p>

Frame 120 of crowd_run at 20 Mbit/s, a clip built to be hard to compress. Click the picture for the 1:1 crop.

## Quick start

You need Windows, any NVIDIA GPU that your CUDA Toolkit supports, the CUDA Toolkit 12.x, Visual Studio 2022 with C++, Python 3 and, for the tests and the transcode script, `ffmpeg` on the PATH.

```powershell
git clone --recursive https://github.com/leolim031/av1-encoding-cuda.git
cd av1-encoding-cuda
python -m venv .venv
.venv\Scripts\pip install cmake ninja
. .\scripts\env.ps1
cmake -S . -B build\av1cuda -G Ninja -DCMAKE_BUILD_TYPE=Release "-DPython3_EXECUTABLE=$PWD\.venv\Scripts\python.exe"
cmake --build build\av1cuda
```

`scripts\env.ps1` looks for Visual Studio 2022 Community and CUDA 12.8 in their default folders. Set `AV1C_VCVARS` or `AV1C_CUDA` first if yours are somewhere else.

The kernels are compiled for the GPU in the machine. To build for another card, or one binary for several generations, add for example `"-DCMAKE_CUDA_ARCHITECTURES=61;75;86"` to the first `cmake` line.

Turn any video into AV1 and keep its audio:

```powershell
scripts\transcode.ps1 -In movie.mp4 -Out movie_av1.mkv -Bitrate 6000
```

H.264 and HEVC sources are decoded by the GPU and stay in its memory; any other video goes through ffmpeg.

Or encode a y4m file directly:

```powershell
build\av1cuda\av1cuda.exe -i in.y4m -o out.ivf --bitrate 6000 --gpu --no-psnr --timing
```

Its last line, here for pedestrian_area 1080p at 3 Mbit/s:

```text
timing: inter frames 373  pixel 2.481 ms  entropy 0.688 ms  | key frames 2  14.82 ms  | wall 1.391 s (269.6 fps with file io)
```

| Option | Meaning |
|---|---|
| `--q N` | constant quantizer, 1 to 255, lower is better and larger (default 100) |
| `--bitrate K` | aim at K kbit/s on average instead |
| `--keyint N` | longest distance between key frames (default 250) |
| `--scenecut 0\|1` | key frame where the scene changes (default 1) |
| `--gpu --no-psnr` | pixel stages on the GPU, working one frame ahead of the output: the fastest mode |
| `--preset NAME` | `fastest`, `fast`, `balanced` (default), `quality` or `max`: which tools are on |
| `--bframes N` | B-frames in a row, 0 to 3 (default 1) |
| `--nvdec h264\|hevc` | the input is an H.264 or HEVC elementary stream (Annex B), decoded on the GPU |
| `-i -`, `-o -` | read y4m from the standard input, write IVF to the standard output |

Run `av1cuda` without arguments for the full list. Threads and tiles are chosen automatically.

## How it works

```mermaid
flowchart TB
    IN["Frame in: y4m file, pipe, or<br/>H.264 / HEVC decoded on the GPU"] --> KQ{"Scene cut or<br/>key interval?"}
    KQ -- no --> GPU
    KQ -- yes --> KEY["Key frame<br/>CPU, one thread per tile"]
    subgraph GPU["GPU: one CUDA kernel launch per step"]
        direction LR
        ME["Motion search<br/>pyramid + wide window"] --> BS["Block sizes 64 to 8,<br/>reference choice"]
        BS --> SP["Quarter-pel<br/>refinement"]
        SP --> TX["Prediction, transform,<br/>quantisation"]
        TX --> IB["Intra blocks<br/>where they cost less"]
        IB --> RC["Deblocking<br/>+ CDEF"]
        RC -. "reference for later frames, never leaves the GPU" .-> ME
    end
    GPU --> EC["Entropy coding<br/>CPU, one thread per tile"]
    EC --> OUT["AV1 stream: IVF file or pipe"]
    KEY --> OUT
```

- **One source for CPU and GPU.** Every pixel stage is a small function in [`src/enc/inter_kernels.h`](src/enc/inter_kernels.h) that handles one element (a block, a row of a transform, an edge) and writes only what belongs to it. The same code compiles as host C++ and as a CUDA kernel, all in integers, so both give the same bits and `--gpu-check` can compare them frame by frame.
- **Latency, not throughput, is the enemy.** A step that does a lot of work in one thread is split into one thread per element plus a small step that gathers the results.
- **A one-frame pipeline.** While the GPU works on frame *n+1*, the CPU writes the bitstream of frame *n* and the results of frame *n* travel back on a second stream. The reference frame stays in GPU memory.
- **B-frames are the same pixel stage with two references.** Each block takes the frame before, the frame after or the mean of both. The frame after is coded first and stays hidden until its turn.
- **What depends on neighbours runs in waves.** An intra block needs the reconstruction above it and to its left, so candidates are tried in waves inside each superblock, and a block only becomes intra when that really costs less.
- **Register-only inner loops.** Samples are read eight at a time as 64-bit words, and the sub-pel SAD kernels keep a whole filtered column in registers. That made the slowest kernels up to twice as fast.
- **Nothing copied by hand.** The tables and transforms of the bitstream are generated from the AV1 specification at build time.

Design notes, in Chinese: [architecture](docs/architecture.md), [GPU performance](docs/gpu-performance.md), [compression efficiency](docs/quality.md), [comparison with other encoders](docs/comparison.md).

## Testing

```powershell
scripts\fetch_testdata.ps1                         # Xiph test clips, 2.7 GB
.venv\Scripts\python.exe tests\conformance.py      # 544 cases on the CPU path
.venv\Scripts\python.exe tests\conformance.py --gpu  # 557: GPU against CPU, GPU-decoded input, parallel segments
python tests\bdsuite.py --refs hevc_nvenc_p,svt10  # BD-rate over six clips (needs numpy)
```

A conformance case passes when `libdav1d` and `libaom-av1`, both through ffmpeg, decode the stream to the same bytes as the encoder's own reconstruction.

## Status and roadmap

- [x] All-intra and inter bitstream: square blocks 64 to 8, quarter-pel motion, transform size selection
- [x] Pixel stages on the GPU, bit-identical to the CPU path
- [x] Deblocking filter, CDF inheritance across frames, modelled block-size decision, wide motion search
- [x] Average-bitrate rate control and scene-cut detection
- [x] Pipe input and output, one-step transcode with audio
- [x] CDEF, a long-term second reference, intra blocks inside inter frames, rate-distortion quantisation
- [x] B-frames with compound prediction
- [x] H.264 and HEVC input decoded on the GPU, speed presets
- [x] A preset that puts compression first: motion decisions by cost, three layers of B-frames, rate-distortion decisions in key frames, a quantiser per superblock from a lookahead
- [ ] Temporal motion vector prediction and skip mode, which B-frames need to pay off on HD content
- [ ] Loop restoration, temporal filtering and a finer lookahead analysis, which is what `max` still lacks against SVT-AV1 preset 8
- [ ] 1080p at 400 fps (now 267–348; 388–396 with GPU-decoded input and `--preset fastest`)
- [ ] ffmpeg encoder plugin, OBS
- [ ] 10-bit and other chroma formats (now 8-bit 4:2:0 only)

All numbers on this page come from one machine: Windows 11, RTX 3090 Ti, CUDA 12.8, MSVC 14.44. Other cards will be faster or slower with their compute power; reports from them are welcome. Linux is untested.

## Repository

| Path | Contents |
|---|---|
| `src/av1/` | bitstream layer: constants, transforms, quantiser, CDFs, OBUs, range coder, prediction, loop filter |
| `src/enc/` | the encoder: frame scheduling, rate control, key frames, entropy coding, pixel stages and their CPU and CUDA drivers, GPU-decoded input |
| `src/app/` | the `av1cuda` command line |
| `scripts/` | build environment, transcode, benchmarks of other encoders, test data |
| `tools/` | generators that turn the specification into tables and transforms, block-size model fitting, README charts |
| `tests/` | conformance and BD-rate suites |
| `third_party/av1-spec` | the AV1 specification sources (git submodule), read at build time |
| `third_party/nv-codec-headers` | the two headers of the NVDEC interface, from FFmpeg's nv-codec-headers |

## Credits

- The arithmetic of the range coder is a port of the daala entropy coder in [libaom](https://aomedia.googlesource.com/aom) (BSD 2-Clause, Alliance for Open Media Patent License 1.0). libaom is also the reference decoder behind the symbol trace in `scripts\build_libaom_trace.ps1`.
- Tables and transforms come from the [AV1 Bitstream & Decoding Process Specification](https://github.com/AOMediaCodec/av1-spec).
- GPU decoding uses the NVDECODE interface headers from FFmpeg's [nv-codec-headers](https://github.com/FFmpeg/nv-codec-headers) (MIT).
- Test clips are from the [Xiph.org Video Test Media](https://media.xiph.org/video/derf/) collection.

## License

[MIT](LICENSE). The range coder arithmetic ported from libaom keeps its BSD 2-Clause terms and the NVDEC headers their own MIT notice, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
