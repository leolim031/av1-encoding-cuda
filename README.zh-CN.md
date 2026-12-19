<p align="center">
  <img src="docs/images/banner.png" alt="av1cuda：用 CUDA 写的 GPU 原生 AV1 编码器" width="100%">
</p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>

<p align="center">
  <img alt="codec AV1" src="https://img.shields.io/badge/codec-AV1-2ea44f">
  <img alt="能跑 CUDA 的显卡都能用" src="https://img.shields.io/badge/runs%20on-any%20CUDA%20GPU-76b900?logo=nvidia&logoColor=white">
  <img alt="C++17" src="https://img.shields.io/badge/C%2B%2B-17-00599c?logo=cplusplus&logoColor=white">
  <img alt="一致性 557/557" src="https://img.shields.io/badge/conformance-557%2F557-2ea44f">
  <img alt="1080p 267 到 295 fps" src="https://img.shields.io/badge/1080p-267%E2%80%93295%20fps-1f6feb">
  <img alt="4K 93 到 111 fps" src="https://img.shields.io/badge/4K-93%E2%80%93111%20fps-1f6feb">
  <a href="LICENSE"><img alt="MIT 许可证" src="https://img.shields.io/badge/license-MIT-97ca00"></a>
</p>

# av1cuda

**用 CUDA 从头写的 AV1 视频编码器。只要是能跑 CUDA 的 NVIDIA 显卡就能用，有没有 AV1 硬件编码都行。**

AV1 硬件编码只有 RTX 40、50 系显卡才有；更早的显卡上 `av1_nvenc` 直接报 *Codec not supported*，软件编码器又会把所有 CPU 核心占满。`av1cuda` 完全不用硬件编码器：运动搜索、预测、变换、量化、重建和环路滤波都是普通的 CUDA 内核，所以能跑 CUDA 的显卡都能用它编码 AV1，RTX 30、20 系，GTX 16、10 系等等都可以。CPU 只负责写码流，每个 tile 一个线程。

- **能跑 CUDA 就能用。** 不依赖 NVENC，也不绑定某一代显卡。内核能为 CUDA 12.8 支持的每一代显卡编译，从计算能力 5.0（GTX 900 那一代）到 12.0（RTX 50 系），构建时自动选本机显卡的那一种。
- **快。** 在开发用的 RTX 3090 Ti 上，默认预设 1080p 267–295 fps，4K 93–111 fps；`--preset fastest` 是 322–348 fps 和 106–112 fps。
- **对。** 557 组一致性测试的每条码流，用 `libdav1d` 和 `libaom` 解码都与编码器自己的重建逐像素相同。CPU 路径和 GPU 路径输出的码流逐位一致。
- **能用。** 固定质量或平均码率，场景切换自动插关键帧，支持管道输入输出，H.264 和 HEVC 输入由 GPU 直接解码，一条命令把任意视频连同音频转成 AV1。
- **还没做完。** 同 PSNR 下默认预设的码率比同一张卡的 HEVC 硬件编码多 16–24%，和 SVT-AV1 preset 10 持平。压缩优先的 `--preset max` 比 preset 10 省 20%，但比 preset 8 还多 8%，速度也慢得多。按 VMAF 量，对 SVT-AV1 的差距更大。[数据](#结果)和[路线图](#现状与路线图)在下面。

## 结果

测试机器：RTX 3090 Ti + Ryzen 9 5950X。对照的 `hevc_nvenc` 和 SVT-AV1 是同一台机器上 ffmpeg 自带的版本。

### 速度

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
  <img src="docs/images/speed-light.svg" alt="1080p 和 4K 编码速度的条形图" width="860">
</picture>

| 片源 | av1cuda | av1cuda `--preset fastest` | SVT-AV1 preset 12 | hevc_nvenc p5 | hevc_nvenc p1 |
|---|---|---|---|---|---|
| pedestrian_area 1080p，2.4 Mbit/s | 271（240）fps | 328（285）fps | 263 | 273 | 644 |
| crowd_run 1080p，34 Mbit/s | 267（243）fps | 322（289）fps | 191 | 268 | 546 |
| mandelbrot 加噪点 1080p，23 Mbit/s | 295（250）fps | 348（290）fps | 260 | 277 | 578 |
| mandelbrot 加噪点 4K，45 Mbit/s | 111（94）fps | 112（94）fps | 47 | 71 | 176 |
| crowd_run 放大到 4K，54 Mbit/s | 93（80）fps | 106（90）fps | 30 | 65 | 148 |

av1cuda 的第一个数是稳态速度，括号里是从进程启动到退出的整体速度，其他几列也是整体速度。所有数字都包含读 y4m 文件和写码流的时间。码率是默认预设的；`fastest` 关掉了较新的几个工具，同样的画面要用更多码率（见下文）。

输入是 H.264 或 HEVC 时由 GPU 解码（`--nvdec`），帧不经过主机内存：1080p 默认预设 312–315 fps，`fastest` 388–396 fps。

### 压缩效率

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/rd-dark.svg">
  <img src="docs/images/rd-light.svg" alt="crowd_run 和 pedestrian_area 的码率与画质曲线" width="860">
</picture>

同样 PSNR 下 av1cuda 多用的码率（BD-rate，每个片段 60 帧，越低越好）：

| 片源 | 对 hevc_nvenc p5（无 B 帧） | 对 hevc_nvenc p5（3 个 B 帧） | 对 SVT-AV1 preset 10 |
|---|---|---|---|
| crowd_run 720p | +4.5% | +7.4% | **−17.3%** |
| crowd_run 1080p50 | +5.0% | +5.7% | **−13.3%** |
| bus CIF | +5.9% | +14.5% | **−11.0%** |
| foreman CIF | +21.4% | +34.7% | +2.4% |
| pedestrian_area 720p | +30.4% | +46.7% | +14.1% |
| pedestrian_area 1080p25 | +30.9% | +33.9% | +16.9% |
| 平均 | +16.3% | +23.8% | **−1.4%** |

这台机器跑不了新显卡的 AV1 硬件编码，所以用 `hevc_nvenc` 当替身。结果和内容关系很大：细节多、运动剧烈的画面上，av1cuda 比 SVT-AV1 preset 10 省 11–17% 码率；大块平滑物体快速运动的画面上多用 14–17%。PSNR 这个口径对它有利：在 4 个高清片段上按 VMAF 量，av1cuda 比 SVT-AV1 preset 10 多用 21%，比带 B 帧的 `hevc_nvenc` 多用 13%。[docs/comparison.md](docs/comparison.md) 里有 12 个参考编码器、更长的片段，以及到 RTX 40、50 系 AV1 硬件编码的差距估算。

`--preset` 在速度和码率之间选：

| 预设 | 比上一档多开的工具 | 1080p 稳态 | 对 hevc_nvenc p5（无 B 帧） | 对 SVT-AV1 preset 10 |
|---|---|---|---|---|
| `fastest` | 去块滤波、按率失真量化 | 322–348 fps | +37.1% | +17.8% |
| `fast` | CDEF、长期的第二参考帧、B 帧 | 292–313 fps | +17.9% | −0.1% |
| `balanced`（默认） | 帧间帧里的帧内块 | 267–295 fps | +16.3% | −1.4% |
| `quality` | 帧内块多试几轮 | 226–290 fps | +13.9% | −3.5% |
| `max` | 运动决策按代价、3 个 B 帧排成金字塔、关键帧按率失真决策、按超级块定量化 | 64–113 fps | −5.1% | −19.9% |

前四档按速度排。`max` 是压缩优先的一档：比默认预设少用 18% 码率，比 SVT-AV1 preset 10 少 20%（按 VMAF 持平），比 preset 8 多 8%。它的帧间帧只有一个 tile，写码流是单线程的，所以码率越高越慢。

### 画面对比

<p align="center">
  <img src="docs/images/compare_crowd_run.png" alt="crowd_run 的局部：原片、av1cuda 和 hevc_nvenc，20 Mbit/s" width="100%">
</p>

crowd_run 第 120 帧，20 Mbit/s。这个片段是专门用来为难编码器的。点开图片看 1:1 的局部。

## 快速上手

需要 Windows、任意一张 CUDA Toolkit 支持的 NVIDIA 显卡、CUDA Toolkit 12.x、带 C++ 的 Visual Studio 2022、Python 3；跑测试和转码脚本还要 PATH 里有 `ffmpeg`。

```powershell
git clone --recursive https://github.com/leolim031/av1-encoding-cuda.git
cd av1-encoding-cuda
python -m venv .venv
.venv\Scripts\pip install cmake ninja
. .\scripts\env.ps1
cmake -S . -B build\av1cuda -G Ninja -DCMAKE_BUILD_TYPE=Release "-DPython3_EXECUTABLE=$PWD\.venv\Scripts\python.exe"
cmake --build build\av1cuda
```

`scripts\env.ps1` 按默认安装目录找 Visual Studio 2022 Community 和 CUDA 12.8。装在别处时先设置 `AV1C_VCVARS` 或 `AV1C_CUDA`。

内核按本机显卡的架构编译。要给别的显卡编译，或者编一个几代显卡通用的程序，在第一条 `cmake` 命令后面加上例如 `"-DCMAKE_CUDA_ARCHITECTURES=61;75;86"`。

把任意视频转成 AV1 并保留音频：

```powershell
scripts\transcode.ps1 -In movie.mp4 -Out movie_av1.mkv -Bitrate 6000
```

H.264 和 HEVC 的源由 GPU 解码，帧一直留在显存里；其他视频经 ffmpeg 解码。

或者直接编码 y4m 文件：

```powershell
build\av1cuda\av1cuda.exe -i in.y4m -o out.ivf --bitrate 6000 --gpu --no-psnr --timing
```

输出的最后一行，以 pedestrian_area 1080p、3 Mbit/s 为例：

```text
timing: inter frames 373  pixel 2.481 ms  entropy 0.688 ms  | key frames 2  14.82 ms  | wall 1.391 s (269.6 fps with file io)
```

| 选项 | 含义 |
|---|---|
| `--q N` | 固定量化参数，1 到 255，越小画质越好、文件越大（默认 100） |
| `--bitrate K` | 改为平均码率模式，目标 K kbit/s |
| `--keyint N` | 关键帧的最大间隔（默认 250） |
| `--scenecut 0\|1` | 场景切换处插关键帧（默认 1） |
| `--gpu --no-psnr` | 像素阶段跑在 GPU 上，并且比输出提前一帧工作：最快的模式 |
| `--preset NAME` | `fastest`、`fast`、`balanced`（默认）、`quality` 或 `max`：开哪些工具 |
| `--bframes N` | 连续的 B 帧数，0 到 3（默认 1） |
| `--nvdec h264\|hevc` | 输入是 H.264 或 HEVC 的基本流（Annex B），由 GPU 解码 |
| `-i -`、`-o -` | 从标准输入读 y4m，向标准输出写 IVF |

不带参数运行 `av1cuda` 会列出全部选项。线程数和 tile 数自动选择。

## 工作原理

```mermaid
flowchart TB
    IN["输入帧：y4m 文件、管道，或<br/>GPU 解码的 H.264 / HEVC"] --> KQ{"场景切换或<br/>到关键帧间隔？"}
    KQ -- 否 --> GPU
    KQ -- 是 --> KEY["关键帧<br/>CPU，每个 tile 一个线程"]
    subgraph GPU["GPU：每一步是一次 CUDA 内核启动"]
        direction LR
        ME["运动搜索<br/>金字塔 + 宽范围窗口"] --> BS["块大小 64 到 8、<br/>选参考帧"]
        BS --> SP["1/4 像素<br/>细化"]
        SP --> TX["预测、变换、<br/>量化"]
        TX --> IB["帧内块<br/>更省的地方才用"]
        IB --> RC["去块<br/>+ CDEF"]
        RC -. "作为后面帧的参考，一直留在 GPU 上" .-> ME
    end
    GPU --> EC["熵编码<br/>CPU，每个 tile 一个线程"]
    EC --> OUT["AV1 码流：IVF 文件或管道"]
    KEY --> OUT
```

- **CPU 和 GPU 共用一份源码。** 每个像素阶段都是 [`src/enc/inter_kernels.h`](src/enc/inter_kernels.h) 里的一个小函数，只处理一个元素（一个块、变换的一行、一条边），只写属于这个元素的数据。同一份代码既编译成主机 C++，也编译成 CUDA 内核，全部用整数计算，所以两边结果逐位相同，`--gpu-check` 可以逐帧比对。
- **瓶颈是延迟，不是吞吐。** 一个线程里串行干很多活的步骤，拆成每个元素一个线程，再加一小步汇总结果。
- **提前一帧的流水线。** GPU 处理第 *n+1* 帧时，CPU 在写第 *n* 帧的码流，第 *n* 帧的结果走另一条流传回主机。参考帧一直留在显存里。
- **B 帧就是带两个参考的同一套像素阶段。** 每个块用前一帧、后一帧或两者的平均。后一帧先编码，轮到它之前不显示。
- **依赖邻居的步骤分波次跑。** 帧内块要读它上边和左边的重建，所以候选块在每个超级块里按波次试，真的更省才换成帧内块。
- **内层循环只用寄存器。** 样本按 64 位整字一次读 8 个，亚像素 SAD 内核把一整列滤波结果放在寄存器里。最慢的几个内核因此最多快了一倍。
- **不手抄常量。** 码流用到的表和变换在构建时从 AV1 规范生成。

设计文档：[架构](docs/architecture.md)、[GPU 性能](docs/gpu-performance.md)、[压缩效率](docs/quality.md)、[和其他编码器的对比](docs/comparison.md)。

## 测试

```powershell
scripts\fetch_testdata.ps1                         # Xiph 测试片源，2.7 GB
.venv\Scripts\python.exe tests\conformance.py      # CPU 路径的 544 组
.venv\Scripts\python.exe tests\conformance.py --gpu  # 557 组：GPU 与 CPU 对比、GPU 解码输入、分段并行
python tests\bdsuite.py --refs hevc_nvenc_p,svt10  # 6 个片段的 BD-rate（需要 numpy）
```

一组一致性测试通过的条件：ffmpeg 里的 `libdav1d` 和 `libaom-av1` 解码出的字节，都与编码器自己的重建完全相同。

## 现状与路线图

- [x] 全帧内和帧间码流：方形块 64 到 8，1/4 像素运动向量，变换尺寸选择
- [x] 像素阶段跑在 GPU 上，与 CPU 路径逐位一致
- [x] 去块滤波、CDF 跨帧继承、按模型定块大小、宽范围运动搜索
- [x] 平均码率控制和场景切换检测
- [x] 管道输入输出，一步转码并保留音频
- [x] CDEF、长期的第二参考帧、帧间帧里的帧内块、按率失真量化
- [x] B 帧和 compound 预测
- [x] H.264 和 HEVC 输入由 GPU 解码，速度预设
- [x] 压缩优先的预设：运动决策按代价、三层 B 帧、关键帧按率失真决策、带前瞻的按超级块定量化
- [ ] 时域向量预测和 skip mode（B 帧要在高清内容上划算，还缺这两项）
- [ ] 环路恢复滤波、时域滤波、更细的前瞻分析（`max` 离 SVT-AV1 preset 8 还差这些）
- [ ] 1080p 达到 400 fps（现在 267–348；GPU 解码输入加 `--preset fastest` 时 388–396）
- [ ] ffmpeg 编码器插件、OBS
- [ ] 10-bit 和其他色度格式（现在只支持 8-bit 4:2:0）

本页的数据都来自同一台机器：Windows 11、RTX 3090 Ti、CUDA 12.8、MSVC 14.44。其他显卡的速度随算力高低而变，欢迎反馈实测结果。Linux 没有测试过。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `src/av1/` | 码流层：常量、变换、量化、CDF、OBU、熵编码器、预测、环路滤波 |
| `src/enc/` | 编码器：帧调度、码控、关键帧、熵编码、像素阶段及其 CPU 和 CUDA 驱动、GPU 解码输入 |
| `src/app/` | 命令行 `av1cuda` |
| `scripts/` | 编译环境、转码、其他编码器的基准、测试片源 |
| `tools/` | 从规范生成表和变换的脚本、块大小模型拟合、README 图表 |
| `tests/` | 一致性测试和 BD-rate 测试 |
| `third_party/av1-spec` | AV1 规范源文件（git 子模块），构建时读取 |
| `third_party/nv-codec-headers` | NVDEC 接口的两个头文件，来自 FFmpeg 的 nv-codec-headers |

## 致谢

- 熵编码器的算术部分移植自 [libaom](https://aomedia.googlesource.com/aom) 里的 daala 熵编码器（BSD 2-Clause，Alliance for Open Media Patent License 1.0）。`scripts\build_libaom_trace.ps1` 的符号跟踪用的参考解码器也是 libaom。
- 表和变换来自 [AV1 Bitstream & Decoding Process Specification](https://github.com/AOMediaCodec/av1-spec)。
- GPU 解码用的 NVDECODE 接口头文件来自 FFmpeg 的 [nv-codec-headers](https://github.com/FFmpeg/nv-codec-headers)（MIT）。
- 测试片源来自 [Xiph.org Video Test Media](https://media.xiph.org/video/derf/)。

## 许可证

[MIT](LICENSE)。从 libaom 移植的熵编码算术部分沿用它的 BSD 2-Clause 条款，NVDEC 头文件保留它自己的 MIT 声明，见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
