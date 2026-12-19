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
  <img alt="conformance 89/89" src="https://img.shields.io/badge/conformance-89%2F89-2ea44f">
  <img alt="1080p 287 to 339 fps" src="https://img.shields.io/badge/1080p-287%E2%80%93339%20fps-1f6feb">
  <img alt="4K 109 to 120 fps" src="https://img.shields.io/badge/4K-109%E2%80%93120%20fps-1f6feb">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-97ca00"></a>
</p>

# av1cuda

**An AV1 video encoder written from scratch in CUDA. It runs on any NVIDIA GPU that runs CUDA, with or without an AV1 hardware encoder.**

Hardware AV1 encoding only exists on RTX 40 and 50 cards; on everything older, `av1_nvenc` answers *Codec not supported* and software encoders keep every CPU core busy. `av1cuda` does not use the hardware encoder at all. Motion search, prediction, transforms, quantisation, reconstruction and deblocking are ordinary CUDA kernels, so a card that runs CUDA can encode AV1 with it: RTX 30 and 20, GTX 16 and 10 series, and the rest. The CPU only writes the bitstream, one thread per tile.

- **Any CUDA card.** Nothing depends on NVENC or on one GPU generation. The kernels compile for every GPU generation CUDA 12.8 supports, from compute capability 5.0 (the GTX 900 generation) to 12.0 (RTX 50 series), and the build picks the one in your machine.
- **Fast.** 287–339 fps at 1080p and 109–120 fps at 4K on an RTX 3090 Ti, the card it was developed on.
- **Correct.** Every stream of the 89 conformance cases decodes with both `libdav1d` and `libaom` to exactly the pixels the encoder reconstructed. The CPU and GPU paths produce identical bits.
- **Usable.** Constant quality or average bitrate, scene-cut key frames, pipes in and out, and one command that turns any video into AV1 with its audio.
- **Not finished.** At the same quality it still needs about 40% more bits than the HEVC hardware encoder of the same card. The [numbers](#results) and the [roadmap](#status-and-roadmap) are below.

## Results

Measured on an RTX 3090 Ti with a Ryzen 9 5950X. The other encoders are the ffmpeg builds of `hevc_nvenc` and SVT-AV1 on the same machine.

### Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
  <img src="docs/images/speed-light.svg" alt="Bar chart of encoding speed at 1080p and 4K" width="860">
</picture>

| Clip | av1cuda | SVT-AV1 preset 12 | hevc_nvenc p5 | hevc_nvenc p1 |
|---|---|---|---|---|
| pedestrian_area 1080p, 2.5 Mbit/s | 328 (295) fps | 263 | 273 | 644 |
| crowd_run 1080p, 35 Mbit/s | 287 (269) fps | 191 | 268 | 546 |
| mandelbrot with noise 1080p, 27 Mbit/s | 339 (298) fps | 260 | 277 | 578 |
| mandelbrot with noise 4K, 53 Mbit/s | 120 (105) fps | 47 | 71 | 176 |
| crowd_run upscaled to 4K, 54 Mbit/s | 109 (94) fps | 30 | 65 | 148 |

The first av1cuda number is the steady state, the one in brackets counts the whole process from start to exit, as the other columns do. All of them include reading the y4m file and writing the stream.

### Compression

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/rd-dark.svg">
  <img src="docs/images/rd-light.svg" alt="Rate-distortion curves on crowd_run and pedestrian_area" width="860">
</picture>

Extra bitrate av1cuda needs for the same PSNR (BD-rate, 60 frames per clip, lower is better):

| Clip | against hevc_nvenc p5, no B-frames | against SVT-AV1 preset 10 |
|---|---|---|
| crowd_run 1080p50 | +14.7% | **−4.2%** |
| crowd_run 720p | +17.1% | **−6.3%** |
| bus CIF | +19.3% | +0.3% |
| foreman CIF | +47.0% | +24.5% |
| pedestrian_area 720p | +64.6% | +43.9% |
| pedestrian_area 1080p25 | +76.9% | +60.7% |
| mean | +40.0% | +19.8% |

`hevc_nvenc` without B-frames stands in for the AV1 hardware encoder of newer cards, which this machine cannot run. The result depends on the content: on detailed, high-motion footage av1cuda already matches SVT-AV1 preset 10, on large smooth objects in fast motion it is far behind. The missing tools that explain the gap are listed in the [roadmap](#status-and-roadmap).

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

Or encode a y4m file directly:

```powershell
build\av1cuda\av1cuda.exe -i in.y4m -o out.ivf --bitrate 6000 --gpu --no-psnr --timing
```

Its last line, here for pedestrian_area 1080p at 3 Mbit/s:

```text
timing: inter frames 373  pixel 1.700 ms  entropy 0.950 ms  | key frames 2  11.76 ms  | wall 1.147 s (326.9 fps with file io)
```

| Option | Meaning |
|---|---|
| `--q N` | constant quantizer, 1 to 255, lower is better and larger (default 100) |
| `--bitrate K` | aim at K kbit/s on average instead |
| `--keyint N` | longest distance between key frames (default 250) |
| `--scenecut 0\|1` | key frame where the scene changes (default 1) |
| `--gpu --no-psnr` | pixel stages on the GPU, working one frame ahead of the output: the fastest mode |
| `-i -`, `-o -` | read y4m from the standard input, write IVF to the standard output |

Run `av1cuda` without arguments for the full list. Threads and tiles are chosen automatically.

## How it works

```mermaid
flowchart TB
    IN["Frame in: y4m file or pipe"] --> KQ{"Scene cut or<br/>key interval?"}
    KQ -- no --> GPU
    KQ -- yes --> KEY["Key frame<br/>CPU, one thread per tile"]
    subgraph GPU["GPU: one CUDA kernel launch per step"]
        direction LR
        ME["Motion search<br/>pyramid + wide window"] --> BS["Block sizes<br/>64 down to 8"]
        BS --> SP["Quarter-pel<br/>refinement"]
        SP --> TX["Prediction, transform,<br/>quantisation"]
        TX --> RC["Reconstruction<br/>+ deblocking"]
        RC -. "reference for the next frame, never leaves the GPU" .-> ME
    end
    GPU --> EC["Entropy coding<br/>CPU, one thread per tile"]
    EC --> OUT["AV1 stream: IVF file or pipe"]
    KEY --> OUT
```

- **One source for CPU and GPU.** Every pixel stage is a small function in [`src/enc/inter_kernels.h`](src/enc/inter_kernels.h) that handles one element (a block, a row of a transform, an edge) and writes only what belongs to it. The same code compiles as host C++ and as a CUDA kernel, all in integers, so both give the same bits and `--gpu-check` can compare them frame by frame.
- **Latency, not throughput, is the enemy.** A step that does a lot of work in one thread is split into one thread per element plus a small step that gathers the results.
- **A one-frame pipeline.** While the GPU works on frame *n+1*, the CPU writes the bitstream of frame *n* and the results of frame *n* travel back on a second stream. The reference frame stays in GPU memory.
- **Register-only inner loops.** Samples are read eight at a time as 64-bit words, and the sub-pel SAD kernels keep a whole filtered column in registers. That made the slowest kernels up to twice as fast.
- **Nothing copied by hand.** The tables and transforms of the bitstream are generated from the AV1 specification at build time.

Design notes, in Chinese: [architecture](docs/architecture.md), [GPU performance](docs/gpu-performance.md), [compression efficiency](docs/quality.md).

## Testing

```powershell
scripts\fetch_testdata.ps1                         # Xiph test clips, 2.7 GB
.venv\Scripts\python.exe tests\conformance.py      # 89 cases on the CPU path
.venv\Scripts\python.exe tests\conformance.py --gpu  # the same, and GPU against CPU
python tests\bdsuite.py --refs hevc_nvenc_p,svt10  # BD-rate over six clips (needs numpy)
```

A conformance case passes when `libdav1d` and `libaom-av1`, both through ffmpeg, decode the stream to the same bytes as the encoder's own reconstruction.

## Status and roadmap

- [x] All-intra and inter bitstream: square blocks 64 to 8, quarter-pel motion, transform size selection
- [x] Pixel stages on the GPU, bit-identical to the CPU path
- [x] Deblocking filter, CDF inheritance across frames, modelled block-size decision, wide motion search
- [x] Average-bitrate rate control and scene-cut detection
- [x] Pipe input and output, one-step transcode with audio
- [ ] Intra blocks inside inter frames
- [ ] A second reference frame
- [ ] CDEF
- [ ] 1080p at 400 fps (now 287–339)
- [ ] ffmpeg encoder plugin, OBS
- [ ] 10-bit and other chroma formats (now 8-bit 4:2:0 only)

All numbers on this page come from one machine: Windows 11, RTX 3090 Ti, CUDA 12.8, MSVC 14.44. Other cards will be faster or slower with their compute power; reports from them are welcome. Linux is untested.

## Repository

| Path | Contents |
|---|---|
| `src/av1/` | bitstream layer: constants, transforms, quantiser, CDFs, OBUs, range coder, prediction, loop filter |
| `src/enc/` | the encoder: frame flow, rate control, key frames, entropy coding, pixel stages and their CPU and CUDA drivers |
| `src/app/` | the `av1cuda` command line |
| `scripts/` | build environment, transcode, benchmarks of other encoders, test data |
| `tools/` | generators that turn the specification into tables and transforms, block-size model fitting, README charts |
| `tests/` | conformance and BD-rate suites |
| `third_party/av1-spec` | the AV1 specification sources (git submodule), read at build time |

## Credits

- The arithmetic of the range coder is a port of the daala entropy coder in [libaom](https://aomedia.googlesource.com/aom) (BSD 2-Clause, Alliance for Open Media Patent License 1.0). libaom is also the reference decoder behind the symbol trace in `scripts\build_libaom_trace.ps1`.
- Tables and transforms come from the [AV1 Bitstream & Decoding Process Specification](https://github.com/AOMediaCodec/av1-spec).
- Test clips are from the [Xiph.org Video Test Media](https://media.xiph.org/video/derf/) collection.

## License

[MIT](LICENSE). The range coder arithmetic ported from libaom keeps its BSD 2-Clause terms, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
