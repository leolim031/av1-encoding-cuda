<p align="center">
  <img src="docs/images/banner.png" alt="av1cuda: GPU-native AV1 encoder in CUDA" width="100%">
</p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img alt="codec AV1" src="https://img.shields.io/badge/codec-AV1-2ea44f">
  <img alt="runs on any CUDA GPU" src="https://img.shields.io/badge/runs%20on-any%20CUDA%20GPU-76b900?logo=nvidia&logoColor=white">
  <img alt="conformance 1156/1156" src="https://img.shields.io/badge/conformance-1156%2F1156-2ea44f">
  <img alt="1080p 267 to 295 fps" src="https://img.shields.io/badge/1080p-267%E2%80%93295%20fps-1f6feb">
  <img alt="4K 93 to 111 fps" src="https://img.shields.io/badge/4K-93%E2%80%93111%20fps-1f6feb">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-97ca00"></a>
</p>

# av1cuda

**No AV1 encoder on your graphics card, so AV1 has to run on the CPU? av1cuda lets any generation of NVIDIA card that runs CUDA encode AV1 on the GPU itself.**

<p align="center">
  <img src="docs/images/card.jpg" alt="Problem: the card has no AV1 encoder, so AV1 falls back to the CPU. Solution: av1cuda encodes AV1 on the GPU, on any NVIDIA generation that runs CUDA; one minute of 1080p in 7 seconds; 1156 test streams decode pixel-exact" width="100%">
</p>

## The problem it solves

<p align="center">
  <img src="docs/images/what-it-does.jpg" alt="A stack of video frames passes through the thousands of cores of a graphics card and comes out as a much smaller AV1 file" width="100%">
</p>

Video encoding makes video files small. AV1 is the newest widely used video format; YouTube and Netflix stream it, and a good AV1 encoder makes files a third to half smaller than H.264 (the format of most MP4 files) at the same picture quality.

Encoding takes a lot of computing, which usually goes either to a dedicated chip on the graphics card (the hardware encoder) or to the CPU. Among NVIDIA cards, only the dedicated chip of the RTX 40 and 50 series can encode AV1:

<p align="center">
  <img src="docs/images/gpus.jpg" alt="Six generations of cards from GTX 10 to RTX 50: only RTX 40 and 50 have a built-in AV1 encoder, av1cuda makes AV1 on all six" width="100%">
</p>

On older cards (RTX 30 and 20, GTX 16 and 10, and the rest) AV1 has been a job for the CPU. **av1cuda does it differently: it leaves the dedicated chip alone and encodes on the thousands of general-purpose cores of the card (CUDA)**, so it works on any generation of NVIDIA card that runs CUDA (precisely, those CUDA 12.8 supports: compute capability 5.0 and up, the GTX 900 generation to RTX 50).

## How it differs from SVT-AV1

<p align="center">
  <img src="docs/images/cpu-gpu.jpg" alt="Left: SVT-AV1 runs only on the dozen or so cores of the CPU; right: av1cuda runs on the thousands of cores of the graphics card" width="100%">
</p>

SVT-AV1, libaom and rav1e, the usual AV1 encoders, are software encoders that **run only on the CPU**, as fast as its cores allow. **av1cuda runs on the graphics card**: the heavy work goes to its thousands of CUDA cores, and the CPU only does the last step of writing the results into the file.

| Way to make AV1 | Where the work runs | Which computers | One minute of video (1080p / 4K) |
|---|---|---|---|
| The card's own AV1 encoder (`av1_nvenc`) | a dedicated chip on the card | RTX 40/50 only | very fast (not on this machine, not measured) |
| SVT-AV1 and other software encoders | **the CPU only** | any, faster with more cores | 9 s / 62 s (16-core CPU, preset 10) |
| **av1cuda** | **the CUDA cores of the card** | any NVIDIA card that runs CUDA | **7 s / 22 s** (RTX 3090 Ti) |

## Speed and file size

- **How fast** (measured on an RTX 3090 Ti): over 240 frames per second at 1080p (267–295 once it is running), so one minute of video takes about 7 seconds, about as fast as the card's own HEVC hardware encoder. At 4K it is about 2.7 times as fast as SVT-AV1 preset 10, which runs only on the CPU, though its files are larger.
- **How small**: the default preset makes files about as large as H.264 (x264 medium). `--preset max` makes them about 43% smaller, about 34% smaller than those of the HEVC encoder x265 medium, at less than a hundredth of the speed (20–40 minutes for one minute of 1080p, which is why the speed chart below leaves it out).
- **Where it falls short**: at the same quality, files are larger than those of the AV1 hardware encoder of RTX 40/50 with the default preset (about 35–65% larger, estimated from public data); with `max` they are estimated to be smaller (18–25% by VMAF). With `max` they are 14% smaller than those of SVT-AV1 preset 6 on the CPU by PSNR and 7% smaller by VMAF, and level with preset 4 (3% smaller by PSNR, 5% larger by VMAF), but preset 4 is twenty to thirty times faster. The HEVC hardware encoder of the same card is as fast as the default preset and makes somewhat smaller files, so av1cuda is for when the output has to be AV1. 8-bit only; tested only on Windows and an RTX 3090 Ti, and older or smaller cards will be slower.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/time-en-dark.svg">
  <img src="docs/images/time-en-light.svg" alt="How long one minute of video takes to encode at 1080p and 4K: av1cuda against hevc_nvenc, SVT-AV1 and x265" width="860">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/size-en-dark.svg">
  <img src="docs/images/size-en-light.svg" alt="File size at the same picture quality for each encoder, x264 medium = 100" width="860">
</picture>

Every measurement comes from one machine: an RTX 3090 Ti with a 16-core Ryzen 9 5950X. CPU encoders get faster or slower with the number of cores, GPU encoders with the compute power of the card.

## Is it for you

**Good fit**

- ✅ An RTX 30, 20, GTX 16, 10 or similar card, and recordings or footage to turn into AV1
- ✅ 4K video to AV1 when CPU encoding is too slow
- ✅ Curiosity about how a video encoder is written for the GPU from scratch

**Not a good fit**

- ❌ An RTX 40/50: the card's own `av1_nvenc` is faster and makes smaller files
- ❌ Small files without the wait: SVT-AV1 preset 4 gets about as small as `max` twenty to thirty times faster
- ❌ 10-bit or HDR: not supported yet
- ❌ Live streaming, OBS: not integrated yet
- ❌ Linux: untested; macOS has no CUDA

## What it looks like

<p align="center">
  <img src="docs/images/compare_crowd_run.png" alt="Crop of crowd_run: source, av1cuda and hevc_nvenc at about 20 Mbit/s" width="100%">
</p>

A crowd running across a field (crowd_run, frame 120, 1:1 crop) at about 20 Mbit/s: the default preset of av1cuda and the HEVC hardware encoder of the same card look alike, with a slightly higher PSNR for the latter. The clip was made to be hard to compress.

## How to use it

There is no installer yet: [build it from source](#building-from-source) first. Then one command turns any video into AV1 and keeps its audio:

```powershell
scripts\transcode.ps1 -In movie.mp4 -Out movie_av1.mkv -Bitrate 6000
```

`-Bitrate 6000` asks for 6000 kbit per second on average; a larger number gives a better picture and a larger file. `-Q 120` asks for a constant quality instead. For smaller files at a much longer wait (`max` takes 20–40 minutes per minute of 1080p), add `-EncoderArgs '--preset max'`. H.264 and HEVC sources are decoded on the graphics card.

## Progress

- [x] Complete AV1 encoding: key frames, inter frames, B-frames, loop filters, rate control, scene cuts
- [x] The encoding work on the graphics card, H.264 / HEVC input decoded there too
- [x] One-command transcode with audio, pipes in and out
- [x] `max`, a preset that puts compression first
- [x] More compression tools (temporal motion vector prediction, transform types, switchable interpolation filters, 1/8-sample vectors, loop restoration): `max` is level with SVT-AV1 preset 8 by PSNR
- [x] Intra blocks of inter frames decided by their real bit cost: `max` passes SVT-AV1 preset 8 by PSNR and is within 3% by VMAF
- [x] Rate-distortion optimised quantisation on the CPU, transform types and sizes of inter blocks chosen by their real cost, chroma predicted from luma: `max` passes SVT-AV1 preset 8 by VMAF as well, and its decisions run about twice as fast (AVX2, parallel by superblock)
- [x] Motion compensation on the CPU side, so the entropy coder decides the inter blocks too by their real cost (other vectors and references, merged, split, 2:1 rectangles, OBMC, masked compound), 7 B-frames in a pyramid, deblocking levels by trial: `max` passes SVT-AV1 preset 6 and is level with preset 4 by PSNR
- [ ] Make `max` faster (its decisions run on the CPU and hold it at about one frame per second)
- [ ] More block shapes, references and motion models: pass preset 4 by VMAF and on long clips
- [ ] 1080p at 400 frames per second (now 267–348; 388–396 with GPU-decoded input and `fastest`)
- [ ] ffmpeg plugin, OBS
- [ ] 10-bit and other chroma formats

---

# Technical details

## How it works

<p align="center">
  <img src="docs/images/gpu-cpu.jpg" alt="The graphics card splits each frame into many small blocks and works on them at once; the CPU writes the results into an AV1 stream" width="100%">
</p>

Motion search, prediction, transforms, quantisation, reconstruction and the loop filters are ordinary CUDA kernels on the GPU. The CPU only does the entropy coding (writing the results into the bitstream), one thread per tile. `--preset max` is the exception: there the CPU also goes over each superblock again with the real bit costs at hand (trying other inter blocks by coding them, quantising again, choosing transform types and sizes, deciding which blocks become intra), with AVX2 and in parallel by superblock, and that is where its time goes.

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
- **Decisions by real cost go to the CPU, and must not change a bit.** In `max` the entropy coder knows what every symbol costs, so it revisits the superblocks as soon as their left and above-right neighbours are done; the result is the same as doing them one by one. The AVX2 transforms, quantiser, intra and inter predictors give the same bits as the plain C++ ones, which `simd_check` verifies.
- **Register-only inner loops.** Samples are read eight at a time as 64-bit words, and the sub-pel SAD kernels keep a whole filtered column in registers. That made the slowest kernels up to twice as fast.
- **Nothing copied by hand.** The tables and transforms of the bitstream are generated from the AV1 specification at build time.

Design notes, in Chinese: [architecture](docs/architecture.md), [GPU performance](docs/gpu-performance.md), [compression efficiency](docs/quality.md), [comparison with other encoders](docs/comparison.md).

## Detailed results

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

The first av1cuda number is the steady state, the one in brackets counts the whole process from start to exit, as the other columns do. All of them include reading the y4m file and writing the stream. The bitrates are those of the default preset; `fastest` switches the newer tools off and needs more bits for the same picture.

When the input is H.264 or HEVC, the GPU decodes it (`--nvdec`) and the frames never pass through host memory: 312–315 fps at 1080p with the default preset, 388–396 fps with `fastest`.

### Compression

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/rd-dark.svg">
  <img src="docs/images/rd-light.svg" alt="Rate-distortion curves on crowd_run and pedestrian_area" width="860">
</picture>

Extra bitrate av1cuda needs for the same PSNR (BD-rate, 60 frames per clip, lower is better):

| Clip | against hevc_nvenc p5, no B-frames | against hevc_nvenc p5, 3 B-frames | against SVT-AV1 preset 10 |
|---|---|---|---|
| crowd_run 720p | +4.1% | +7.0% | **−17.7%** |
| crowd_run 1080p50 | +4.5% | +5.2% | **−13.7%** |
| bus CIF | +5.5% | +14.0% | **−11.3%** |
| foreman CIF | +20.4% | +33.4% | +1.6% |
| pedestrian_area 720p | +29.8% | +46.1% | +13.7% |
| pedestrian_area 1080p25 | +30.2% | +33.3% | +16.6% |
| mean | +15.8% | +23.2% | **−1.8%** |

`hevc_nvenc` stands in for the AV1 hardware encoder of newer cards, which this machine cannot run. The result depends on the content: on detailed, high-motion footage av1cuda needs 11–18% fewer bits than SVT-AV1 preset 10, on large smooth objects in fast motion 14–17% more. PSNR flatters it: measured with VMAF on the four HD clips, av1cuda needs 20% more bits than SVT-AV1 preset 10 and 11% more than `hevc_nvenc` with B-frames. [docs/comparison.md](docs/comparison.md) (in Chinese) has twelve reference encoders, longer clips and an estimate of the distance to the AV1 hardware encoder of RTX 40 and 50 cards.

### Presets

`--preset` trades speed for bits:

| Preset | Tools on top of the one before | 1080p, steady state | against hevc_nvenc p5, no B-frames | against SVT-AV1 preset 10 |
|---|---|---|---|---|
| `fastest` | deblocking, rate-distortion quantisation | 322–348 fps | +36.0% | +16.9% |
| `fast` | CDEF, a long-term second reference, B-frames | 292–313 fps | +17.2% | −0.6% |
| `balanced` (default) | intra blocks in inter frames | 267–295 fps | +15.8% | −1.8% |
| `quality` | more rounds of intra blocks | 226–290 fps | +13.3% | −3.9% |
| `max` | motion decisions by cost, 7 B-frames in a pyramid, rate-distortion decisions in key frames, a quantiser per superblock, temporal motion vector prediction, transform types, switchable interpolation filters, loop restoration, intra and inter blocks decided by their real bit cost on the CPU (other vectors and references, merged, split, 2:1 rectangles, OBMC, masked compound), inter blocks quantised again with their transform types and sizes chosen by real cost, chroma from luma, filter-intra, deblocking levels by trial | 0.8–1.6 fps | −33.0% | −43.4% |

The first four are ordered by speed. `max` puts compression first: 41% fewer bits than the default preset, 43% fewer than SVT-AV1 preset 10 (33% fewer by VMAF), 14% fewer than preset 6 (7% fewer by VMAF), 3% fewer than preset 4 (5% more by VMAF). Its time goes to decisions made by trial coding on the CPU.

## Building from source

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

The kernels are compiled for the GPU in the machine; CUDA 12.8 covers compute capability 5.0 (the GTX 900 generation) to 12.0 (RTX 50 series). To build for another card, or one binary for several generations, add for example `"-DCMAKE_CUDA_ARCHITECTURES=61;75;86"` to the first `cmake` line.

## Command line

Encode a y4m file directly:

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
| `--bframes N` | B-frames in a row, 0 to 15 (default 1; 7 in `max`) |
| `--nvdec h264\|hevc` | the input is an H.264 or HEVC elementary stream (Annex B), decoded on the GPU |
| `-i -`, `-o -` | read y4m from the standard input, write IVF to the standard output |

Run `av1cuda` without arguments for the full list. Threads and tiles are chosen automatically.

## Testing

```powershell
scripts\fetch_testdata.ps1                         # Xiph test clips, 2.7 GB
.venv\Scripts\python.exe tests\conformance.py      # 1139 cases on the CPU path
.venv\Scripts\python.exe tests\conformance.py --gpu  # 1156: GPU against CPU, GPU-decoded input, parallel segments
python tests\bdsuite.py --refs hevc_nvenc_p,svt10  # BD-rate over six clips (needs numpy)
```

A conformance case passes when `libdav1d` and `libaom-av1`, both through ffmpeg, decode the stream to the same bytes as the encoder's own reconstruction. The CPU and GPU paths produce identical bits.

## Repository

| Path | Contents |
|---|---|
| `src/av1/` | bitstream layer: constants, transforms, quantiser, CDFs, OBUs, range coder, prediction, loop filter |
| `src/enc/` | the encoder: frame scheduling, rate control, key frames, entropy coding, pixel stages and their CPU and CUDA drivers, GPU-decoded input |
| `src/app/` | the `av1cuda` command line |
| `scripts/` | build environment, transcode, benchmarks of other encoders, test data |
| `tools/` | generators that turn the specification into tables and transforms, block-size model fitting, README charts |
| `tests/` | conformance and BD-rate suites, the self-check of the AVX2 code |
| `third_party/av1-spec` | the AV1 specification sources (git submodule), read at build time |
| `third_party/nv-codec-headers` | the two headers of the NVDEC interface, from FFmpeg's nv-codec-headers |

All numbers on this page come from one machine: Windows 11, RTX 3090 Ti, CUDA 12.8, MSVC 14.44. Other cards will be faster or slower with their compute power; reports from them are welcome.

## Credits

- The arithmetic of the range coder is a port of the daala entropy coder in [libaom](https://aomedia.googlesource.com/aom) (BSD 2-Clause, Alliance for Open Media Patent License 1.0). libaom is also the reference decoder behind the symbol trace in `scripts\build_libaom_trace.ps1`.
- Tables and transforms come from the [AV1 Bitstream & Decoding Process Specification](https://github.com/AOMediaCodec/av1-spec).
- GPU decoding uses the NVDECODE interface headers from FFmpeg's [nv-codec-headers](https://github.com/FFmpeg/nv-codec-headers) (MIT).
- Test clips are from the [Xiph.org Video Test Media](https://media.xiph.org/video/derf/) collection.
- The illustrations of this README are AI-generated; the charts are drawn from measurements by `tools/readme_charts.py`.

## License

[MIT](LICENSE). The range coder arithmetic ported from libaom keeps its BSD 2-Clause terms and the NVDEC headers their own MIT notice, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
