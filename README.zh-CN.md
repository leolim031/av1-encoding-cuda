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
  <img alt="一致性 89/89" src="https://img.shields.io/badge/conformance-89%2F89-2ea44f">
  <img alt="1080p 287 到 339 fps" src="https://img.shields.io/badge/1080p-287%E2%80%93339%20fps-1f6feb">
  <img alt="4K 109 到 120 fps" src="https://img.shields.io/badge/4K-109%E2%80%93120%20fps-1f6feb">
  <a href="LICENSE"><img alt="MIT 许可证" src="https://img.shields.io/badge/license-MIT-97ca00"></a>
</p>

# av1cuda

**用 CUDA 从头写的 AV1 视频编码器。只要是能跑 CUDA 的 NVIDIA 显卡就能用，有没有 AV1 硬件编码都行。**

AV1 硬件编码只有 RTX 40、50 系显卡才有；更早的显卡上 `av1_nvenc` 直接报 *Codec not supported*，软件编码器又会把所有 CPU 核心占满。`av1cuda` 完全不用硬件编码器：运动搜索、预测、变换、量化、重建和去块滤波都是普通的 CUDA 内核，所以能跑 CUDA 的显卡都能用它编码 AV1，RTX 30、20 系，GTX 16、10 系等等都可以。CPU 只负责写码流，每个 tile 一个线程。

- **能跑 CUDA 就能用。** 不依赖 NVENC，也不绑定某一代显卡。内核能为 CUDA 12.8 支持的每一代显卡编译，从计算能力 5.0（GTX 900 那一代）到 12.0（RTX 50 系），构建时自动选本机显卡的那一种。
- **快。** 在开发用的 RTX 3090 Ti 上，1080p 287–339 fps，4K 109–120 fps。
- **对。** 89 组一致性测试的每条码流，用 `libdav1d` 和 `libaom` 解码都与编码器自己的重建逐像素相同。CPU 路径和 GPU 路径输出的码流逐位一致。
- **能用。** 固定质量或平均码率，场景切换自动插关键帧，支持管道输入输出，一条命令把任意视频连同音频转成 AV1。
- **还没做完。** 同画质下码率比同一张卡的 HEVC 硬件编码多约 40%。[数据](#结果)和[路线图](#现状与路线图)在下面。

## 结果

测试机器：RTX 3090 Ti + Ryzen 9 5950X。对照的 `hevc_nvenc` 和 SVT-AV1 是同一台机器上 ffmpeg 自带的版本。

### 速度

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
  <img src="docs/images/speed-light.svg" alt="1080p 和 4K 编码速度的条形图" width="860">
</picture>

| 片源 | av1cuda | SVT-AV1 preset 12 | hevc_nvenc p5 | hevc_nvenc p1 |
|---|---|---|---|---|
| pedestrian_area 1080p，2.5 Mbit/s | 328（295）fps | 263 | 273 | 644 |
| crowd_run 1080p，35 Mbit/s | 287（269）fps | 191 | 268 | 546 |
| mandelbrot 加噪点 1080p，27 Mbit/s | 339（298）fps | 260 | 277 | 578 |
| mandelbrot 加噪点 4K，53 Mbit/s | 120（105）fps | 47 | 71 | 176 |
| crowd_run 放大到 4K，54 Mbit/s | 109（94）fps | 30 | 65 | 148 |

av1cuda 的第一个数是稳态速度，括号里是从进程启动到退出的整体速度，其他几列也是整体速度。所有数字都包含读 y4m 文件和写码流的时间。

### 压缩效率

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/rd-dark.svg">
  <img src="docs/images/rd-light.svg" alt="crowd_run 和 pedestrian_area 的码率与画质曲线" width="860">
</picture>

同样 PSNR 下 av1cuda 多用的码率（BD-rate，每个片段 60 帧，越低越好）：

| 片源 | 对 hevc_nvenc p5（无 B 帧） | 对 SVT-AV1 preset 10 |
|---|---|---|
| crowd_run 1080p50 | +14.7% | **−4.2%** |
| crowd_run 720p | +17.1% | **−6.3%** |
| bus CIF | +19.3% | +0.3% |
| foreman CIF | +47.0% | +24.5% |
| pedestrian_area 720p | +64.6% | +43.9% |
| pedestrian_area 1080p25 | +76.9% | +60.7% |
| 平均 | +40.0% | +19.8% |

这台机器跑不了新显卡的 AV1 硬件编码，所以用不带 B 帧的 `hevc_nvenc` 当替身。结果和内容关系很大：细节多、运动剧烈的画面上，av1cuda 已经和 SVT-AV1 preset 10 持平；大块平滑物体快速运动的画面上还差得远。造成差距的几项缺失功能列在[路线图](#现状与路线图)里。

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

或者直接编码 y4m 文件：

```powershell
build\av1cuda\av1cuda.exe -i in.y4m -o out.ivf --bitrate 6000 --gpu --no-psnr --timing
```

输出的最后一行，以 pedestrian_area 1080p、3 Mbit/s 为例：

```text
timing: inter frames 373  pixel 1.700 ms  entropy 0.950 ms  | key frames 2  11.76 ms  | wall 1.147 s (326.9 fps with file io)
```

| 选项 | 含义 |
|---|---|
| `--q N` | 固定量化参数，1 到 255，越小画质越好、文件越大（默认 100） |
| `--bitrate K` | 改为平均码率模式，目标 K kbit/s |
| `--keyint N` | 关键帧的最大间隔（默认 250） |
| `--scenecut 0\|1` | 场景切换处插关键帧（默认 1） |
| `--gpu --no-psnr` | 像素阶段跑在 GPU 上，并且比输出提前一帧工作：最快的模式 |
| `-i -`、`-o -` | 从标准输入读 y4m，向标准输出写 IVF |

不带参数运行 `av1cuda` 会列出全部选项。线程数和 tile 数自动选择。

## 工作原理

```mermaid
flowchart TB
    IN["输入帧：y4m 文件或管道"] --> KQ{"场景切换或<br/>到关键帧间隔？"}
    KQ -- 否 --> GPU
    KQ -- 是 --> KEY["关键帧<br/>CPU，每个 tile 一个线程"]
    subgraph GPU["GPU：每一步是一次 CUDA 内核启动"]
        direction LR
        ME["运动搜索<br/>金字塔 + 宽范围窗口"] --> BS["块大小<br/>64 到 8"]
        BS --> SP["1/4 像素<br/>细化"]
        SP --> TX["预测、变换、<br/>量化"]
        TX --> RC["重建<br/>+ 去块滤波"]
        RC -. "作为下一帧的参考，一直留在 GPU 上" .-> ME
    end
    GPU --> EC["熵编码<br/>CPU，每个 tile 一个线程"]
    EC --> OUT["AV1 码流：IVF 文件或管道"]
    KEY --> OUT
```

- **CPU 和 GPU 共用一份源码。** 每个像素阶段都是 [`src/enc/inter_kernels.h`](src/enc/inter_kernels.h) 里的一个小函数，只处理一个元素（一个块、变换的一行、一条边），只写属于这个元素的数据。同一份代码既编译成主机 C++，也编译成 CUDA 内核，全部用整数计算，所以两边结果逐位相同，`--gpu-check` 可以逐帧比对。
- **瓶颈是延迟，不是吞吐。** 一个线程里串行干很多活的步骤，拆成每个元素一个线程，再加一小步汇总结果。
- **提前一帧的流水线。** GPU 处理第 *n+1* 帧时，CPU 在写第 *n* 帧的码流，第 *n* 帧的结果走另一条流传回主机。参考帧一直留在显存里。
- **内层循环只用寄存器。** 样本按 64 位整字一次读 8 个，亚像素 SAD 内核把一整列滤波结果放在寄存器里。最慢的几个内核因此最多快了一倍。
- **不手抄常量。** 码流用到的表和变换在构建时从 AV1 规范生成。

设计文档：[架构](docs/architecture.md)、[GPU 性能](docs/gpu-performance.md)、[压缩效率](docs/quality.md)。

## 测试

```powershell
scripts\fetch_testdata.ps1                         # Xiph 测试片源，2.7 GB
.venv\Scripts\python.exe tests\conformance.py      # CPU 路径的 89 组
.venv\Scripts\python.exe tests\conformance.py --gpu  # 同样 89 组，外加 GPU 与 CPU 对比
python tests\bdsuite.py --refs hevc_nvenc_p,svt10  # 6 个片段的 BD-rate（需要 numpy）
```

一组一致性测试通过的条件：ffmpeg 里的 `libdav1d` 和 `libaom-av1` 解码出的字节，都与编码器自己的重建完全相同。

## 现状与路线图

- [x] 全帧内和帧间码流：方形块 64 到 8，1/4 像素运动向量，变换尺寸选择
- [x] 像素阶段跑在 GPU 上，与 CPU 路径逐位一致
- [x] 去块滤波、CDF 跨帧继承、按模型定块大小、宽范围运动搜索
- [x] 平均码率控制和场景切换检测
- [x] 管道输入输出，一步转码并保留音频
- [ ] 帧间帧里的帧内块
- [ ] 第二个参考帧
- [ ] CDEF
- [ ] 1080p 达到 400 fps（现在 287–339）
- [ ] ffmpeg 编码器插件、OBS
- [ ] 10-bit 和其他色度格式（现在只支持 8-bit 4:2:0）

本页的数据都来自同一台机器：Windows 11、RTX 3090 Ti、CUDA 12.8、MSVC 14.44。其他显卡的速度随算力高低而变，欢迎反馈实测结果。Linux 没有测试过。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `src/av1/` | 码流层：常量、变换、量化、CDF、OBU、熵编码器、预测、环路滤波 |
| `src/enc/` | 编码器：帧流程、码控、关键帧、熵编码、像素阶段及其 CPU 和 CUDA 驱动 |
| `src/app/` | 命令行 `av1cuda` |
| `scripts/` | 编译环境、转码、其他编码器的基准、测试片源 |
| `tools/` | 从规范生成表和变换的脚本、块大小模型拟合、README 图表 |
| `tests/` | 一致性测试和 BD-rate 测试 |
| `third_party/av1-spec` | AV1 规范源文件（git 子模块），构建时读取 |

## 致谢

- 熵编码器的算术部分移植自 [libaom](https://aomedia.googlesource.com/aom) 里的 daala 熵编码器（BSD 2-Clause，Alliance for Open Media Patent License 1.0）。`scripts\build_libaom_trace.ps1` 的符号跟踪用的参考解码器也是 libaom。
- 表和变换来自 [AV1 Bitstream & Decoding Process Specification](https://github.com/AOMediaCodec/av1-spec)。
- 测试片源来自 [Xiph.org Video Test Media](https://media.xiph.org/video/derf/)。

## 许可证

[MIT](LICENSE)。从 libaom 移植的熵编码算术部分沿用它的 BSD 2-Clause 条款，见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
