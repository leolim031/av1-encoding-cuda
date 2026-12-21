<p align="center">
  <img src="docs/images/banner_zh.png" alt="av1cuda：用 CUDA 写的 GPU 原生 AV1 编码器" width="100%">
</p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>

<p align="center">
  <img alt="codec AV1" src="https://img.shields.io/badge/codec-AV1-2ea44f">
  <img alt="能跑 CUDA 的显卡都能用" src="https://img.shields.io/badge/runs%20on-any%20CUDA%20GPU-76b900?logo=nvidia&logoColor=white">
  <img alt="一致性 1189/1189" src="https://img.shields.io/badge/conformance-1189%2F1189-2ea44f">
  <img alt="1080p 267 到 295 fps" src="https://img.shields.io/badge/1080p-267%E2%80%93295%20fps-1f6feb">
  <img alt="4K 93 到 111 fps" src="https://img.shields.io/badge/4K-93%E2%80%93111%20fps-1f6feb">
  <a href="LICENSE"><img alt="MIT 许可证" src="https://img.shields.io/badge/license-MIT-97ca00"></a>
</p>

# av1cuda

**显卡不支持 AV1 编码，就只能用 CPU 编？av1cuda 让任何一代支持 CUDA 的 NVIDIA 显卡，都能直接用显卡编 AV1。**

<p align="center">
  <img src="docs/images/card_zh.jpg" alt="问题：显卡不支持 AV1 编码，只能交给 CPU 编；解决：av1cuda 用显卡编 AV1，任何一代支持 CUDA 的 NVIDIA 显卡都行，1 分钟 1080p 视频 7 秒编完，1189 组测试解码逐像素一致" width="100%">
</p>

<p align="center">
  <a href="https://youtu.be/4h9LeKzUVRs"><img src="docs/images/video_zh.jpg" alt="在 YouTube 看 97 秒的解说视频：没有 RTX 40，老显卡照样能编 AV1" width="70%"></a><br>
  <a href="https://youtu.be/4h9LeKzUVRs">▶ 在 YouTube 看 97 秒的解说视频（英文旁白，中英字幕）</a>
</p>

## 解决什么问题

<p align="center">
  <img src="docs/images/what-it-does.jpg" alt="一叠视频画面经过显卡的成千上万个计算核心，变成一个小得多的 AV1 文件" width="100%">
</p>

视频编码就是把视频压小。AV1 是新一代的视频格式，YouTube、Netflix 都在用；做得好的 AV1 编码器，同样画质下文件能比常见的 H.264（大多数 MP4 用的格式）小三到五成。

压视频要做大量计算，一般交给显卡里的专用芯片（硬件编码器）或者 CPU。问题是，NVIDIA 只有 RTX 40、50 系显卡的专用芯片会编 AV1：

<p align="center">
  <img src="docs/images/gpus_zh.jpg" alt="GTX 10 到 RTX 50 六代显卡：只有 RTX 40、50 自带 AV1 编码器，av1cuda 在全部六代上都能出 AV1" width="100%">
</p>

更早的显卡（RTX 30、20，GTX 16、10 等）想出 AV1，只能交给 CPU。**av1cuda 换了个办法：不用专用芯片，而是用显卡里成千上万个通用计算核心（CUDA）来编码**，所以任何一代 NVIDIA 显卡，只要支持 CUDA 就能用（准确地说是 CUDA 12.8 支持的：计算能力 5.0 起，也就是 GTX 900 那一代到 RTX 50）。

## 和 SVT-AV1 有什么不同

<p align="center">
  <img src="docs/images/cpu-gpu_zh.jpg" alt="左边：SVT-AV1 只能用 CPU 的十几个核；右边：av1cuda 用显卡上成千上万个核" width="100%">
</p>

SVT-AV1、libaom、rav1e 这些常用的 AV1 编码器都是软件编码器，**只能在 CPU 上跑**，速度取决于 CPU 有多少核。**av1cuda 是跑在显卡上的**：编码的重活交给显卡上成千上万个 CUDA 核心，CPU 只做最后把结果写成文件的一步。

| 出 AV1 的方式 | 在哪算 | 哪些电脑能用 | 编 1 分钟视频（1080p / 4K） |
|---|---|---|---|
| 显卡自带的 AV1 编码器（`av1_nvenc`） | 显卡里的专用芯片 | 只有 RTX 40/50 | 很快（这台机器没有，未实测） |
| SVT-AV1 等软件编码器 | **只能用 CPU** | 任何电脑，越多核越快 | 9 秒 / 62 秒（16 核 CPU，preset 10） |
| **av1cuda** | **显卡的 CUDA 核心** | 能跑 CUDA 的 NVIDIA 显卡 | **7 秒 / 22 秒**（RTX 3090 Ti） |

## 速度和文件大小

- **多快**（RTX 3090 Ti 上实测）：1080p 每秒 240 帧以上（编码稳定后 267–295 帧），1 分钟的视频约 7 秒编完，和显卡自带的 HEVC 硬件编码差不多快；4K 比只能用 CPU 的 SVT-AV1 preset 10 快约 2.7 倍，但文件比它大。
- **文件多大**：默认档和 H.264（x264 medium）差不多大；`--preset smallest` 档小约 15%，和 HEVC（x265 medium、显卡自带的硬件编码）差不多大，速度是默认档的六成。
- **还差在哪**：同样画质，默认档的文件比 RTX 40/50 自带的 AV1 硬件编码大（约大 35–65%，按公开数据推算），`smallest` 档推算下来仍比它大 20–30%。和 CPU 上的 SVT-AV1 比：`smallest` 档比 preset 10 小 17%、比 preset 8 大 12%（按 VMAF 大 26%），1080p 的速度在 preset 8 的 0.9–1.6 倍之间，4K 快 1.9 倍。同一张卡自带的 HEVC 硬件编码和默认档一样快、文件还小一些，所以 av1cuda 是给一定要 AV1 的场合用的。只支持 8-bit；只在 Windows 和 RTX 3090 Ti 上测过，更老、更弱的显卡会慢一些。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/time-zh-dark.svg">
  <img src="docs/images/time-zh-light.svg" alt="编 1 分钟视频要多久：1080p 和 4K 下 av1cuda 与 hevc_nvenc、SVT-AV1、x265 的对比" width="860">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/size-zh-dark.svg">
  <img src="docs/images/size-zh-light.svg" alt="同样画质下各编码器的文件大小，x264 medium 为 100" width="860">
</picture>

所有实测数据来自同一台机器：RTX 3090 Ti + Ryzen 9 5950X（16 核）。CPU 编码器的速度随核数变化，显卡的速度随算力变化。

## 适合谁

**适合**

- ✅ 用 RTX 30、20，GTX 16、10 等显卡，想把录像、素材转成 AV1
- ✅ 4K 视频转 AV1，嫌 CPU 编码慢
- ✅ 想看 GPU 上怎么从头写一个视频编码器

**不适合**

- ❌ 有 RTX 40/50：直接用显卡自带的 `av1_nvenc`，更快、文件更小
- ❌ 只要文件最小：SVT-AV1 的慢档（preset 6 以下）文件更小；CPU 核心多、只编 1080p 时，preset 8 的文件也比 `smallest` 档小一成，速度差不多
- ❌ 10-bit、HDR：还不支持
- ❌ 直播推流、OBS：还没接入
- ❌ Linux：没测过；macOS 没有 CUDA

## 画面对比

<p align="center">
  <img src="docs/images/compare_crowd_run_zh.png" alt="crowd_run 的局部：原片、av1cuda 和 hevc_nvenc，约 20 Mbit/s" width="100%">
</p>

一群人跑过草地的镜头（crowd_run 第 120 帧，1:1 局部），码率约 20 Mbit/s：av1cuda 默认档和本卡的 HEVC 硬件编码看起来接近，按 PSNR 后者略高。这个片段是专门用来为难编码器的。

## 怎么用

目前没有现成的安装包，要先[从源码构建](#从源码构建)。之后，一条命令把任意视频连同音频转成 AV1：

```powershell
scripts\transcode.ps1 -In movie.mp4 -Out movie_av1.mkv -Bitrate 6000
```

`-Bitrate 6000` 是平均每秒 6000 kbit，数字越大画质越好、文件越大；也可以改用 `-Q 120` 固定画质。要文件更小，加 `-EncoderArgs '--preset smallest'`（小约 15%，速度是默认的六成）。H.264 和 HEVC 的源由显卡直接解码。

## 进度

- [x] 完整的 AV1 编码：关键帧、帧间帧、B 帧、环路滤波、码率控制、场景切换
- [x] 编码的计算都在显卡上，H.264 / HEVC 输入由显卡解码
- [x] 一条命令转码并保留音频，支持管道输入输出
- [x] 更多压缩工具：三层 B 帧金字塔、时域向量预测、变换类型、1/8 像素向量、按代价决策、关键帧按率失真决策、按超级块定量化
- [x] `small` 和 `smallest` 档：`smallest` 比默认档小 15%、比 SVT-AV1 preset 10 小 17%，速度是默认档的六成
- [x] CPU 上按真实比特做决策的一组实验选项（`--intra-rd`、`--inter-rd` 等）：全部打开时文件比 SVT-AV1 preset 6 还小，但只有约 1 fps，不在任何预设里
- [ ] 把这组决策做快到能放进预设
- [ ] 更多的块形状、参考帧和运动模型
- [ ] 1080p 每秒 400 帧（现在 267–348，显卡解码输入加 `fastest` 档时 388–396）
- [ ] ffmpeg 插件、OBS
- [ ] 10-bit 和其他色度格式

---

# 技术细节

## 工作原理

<p align="center">
  <img src="docs/images/gpu-cpu.jpg" alt="显卡把每一帧分成许多小块同时处理，CPU 把结果写成 AV1 码流" width="100%">
</p>

运动搜索、预测、变换、量化、重建和环路滤波都是普通的 CUDA 内核，跑在显卡上；CPU 只做熵编码（把结果写成码流），每个 tile 一个线程。另有一组不在预设里的实验选项（`--intra-rd`、`--inter-rd` 等）：打开后 CPU 还要拿着真实的比特代价把每个超级块再过一遍（试编别的帧间块、重新量化、选变换类型和尺寸、定哪些块改成帧内块），用 AVX2 并按超级块并行；文件能再小三成，但速度只有约 1 fps。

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
- **按真实代价的决策放在 CPU 上，而且一个比特都不能变。** 上面那组实验选项里，熵编码器知道每个符号要花多少比特，所以由它回头改超级块：一个超级块的左边和右上做完就可以开始，结果和一个一个顺序做完全相同。AVX2 版的变换、量化、帧内和帧间预测与普通 C++ 版输出逐位相同，由 `simd_check` 核对。
- **内层循环只用寄存器。** 样本按 64 位整字一次读 8 个，亚像素 SAD 内核把一整列滤波结果放在寄存器里。最慢的几个内核因此最多快了一倍。
- **不手抄常量。** 码流用到的表和变换在构建时从 AV1 规范生成。

设计文档：[架构](docs/architecture.md)、[GPU 性能](docs/gpu-performance.md)、[压缩效率](docs/quality.md)、[和其他编码器的对比](docs/comparison.md)。

## 详细数据

测试机器：RTX 3090 Ti + Ryzen 9 5950X。对照的 `hevc_nvenc` 和 SVT-AV1 是同一台机器上 ffmpeg 自带的版本。

### 速度

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-zh-dark.svg">
  <img src="docs/images/speed-zh-light.svg" alt="1080p 和 4K 编码速度的条形图" width="860">
</picture>

| 片源 | av1cuda | av1cuda `--preset fastest` | SVT-AV1 preset 12 | hevc_nvenc p5 | hevc_nvenc p1 |
|---|---|---|---|---|---|
| pedestrian_area 1080p，2.4 Mbit/s | 271（240）fps | 328（285）fps | 263 | 273 | 644 |
| crowd_run 1080p，34 Mbit/s | 267（243）fps | 322（289）fps | 191 | 268 | 546 |
| mandelbrot 加噪点 1080p，23 Mbit/s | 295（250）fps | 348（290）fps | 260 | 277 | 578 |
| mandelbrot 加噪点 4K，45 Mbit/s | 111（94）fps | 112（94）fps | 47 | 71 | 176 |
| crowd_run 放大到 4K，54 Mbit/s | 93（80）fps | 106（90）fps | 30 | 65 | 148 |

av1cuda 的第一个数是稳态速度，括号里是从进程启动到退出的整体速度，其他几列也是整体速度。所有数字都包含读 y4m 文件和写码流的时间。码率是默认预设的；`fastest` 关掉了较新的几个工具，同样的画面要用更多码率。

输入是 H.264 或 HEVC 时由 GPU 解码（`--nvdec`），帧不经过主机内存：1080p 默认预设 312–315 fps，`fastest` 388–396 fps。

### 压缩效率

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/rd-zh-dark.svg">
  <img src="docs/images/rd-zh-light.svg" alt="crowd_run 和 pedestrian_area 的码率与画质曲线" width="860">
</picture>

同样 PSNR 下 av1cuda 多用的码率（BD-rate，每个片段 60 帧，越低越好）：

| 片源 | 对 hevc_nvenc p5（无 B 帧） | 对 hevc_nvenc p5（3 个 B 帧） | 对 SVT-AV1 preset 10 |
|---|---|---|---|
| crowd_run 720p | +4.1% | +7.0% | **−17.7%** |
| crowd_run 1080p50 | +4.5% | +5.2% | **−13.7%** |
| bus CIF | +5.5% | +14.0% | **−11.3%** |
| foreman CIF | +20.4% | +33.4% | +1.6% |
| pedestrian_area 720p | +29.8% | +46.1% | +13.7% |
| pedestrian_area 1080p25 | +30.2% | +33.3% | +16.6% |
| 平均 | +15.8% | +23.2% | **−1.8%** |

这台机器跑不了新显卡的 AV1 硬件编码，所以用 `hevc_nvenc` 当替身。结果和内容关系很大：细节多、运动剧烈的画面上，av1cuda 比 SVT-AV1 preset 10 省 11–18% 码率；大块平滑物体快速运动的画面上多用 14–17%。PSNR 这个口径对它有利：在 4 个高清片段上按 VMAF 量，av1cuda 比 SVT-AV1 preset 10 多用 20%，比带 B 帧的 `hevc_nvenc` 多用 11%。[docs/comparison.md](docs/comparison.md) 里有 12 个参考编码器、更长的片段，以及到 RTX 40、50 系 AV1 硬件编码的差距估算。

### 预设

`--preset` 在速度和码率之间选：

| 预设 | 比上一档多开的工具 | 1080p 稳态 | 对 hevc_nvenc p5（无 B 帧） | 对 SVT-AV1 preset 10 |
|---|---|---|---|---|
| `fastest` | 去块滤波、按率失真量化 | 322–348 fps | +36.0% | +16.9% |
| `fast` | CDEF、长期的第二参考帧、B 帧 | 292–313 fps | +17.2% | −0.6% |
| `balanced`（默认） | 帧间帧里的帧内块 | 267–295 fps | +15.8% | −1.8% |
| `small` | 3 个 B 帧排成金字塔、块大小和双向预测按代价决策、1/8 像素向量、时域向量预测、两组 CDEF 强度、关键帧按率失真决策（含色度由亮度预测、filter-intra） | 203–223 fps | +7.7% | −8.7% |
| `smallest` | 向量的决策都按代价、变换类型、按超级块定量化（带前瞻）、tile 数减半 | 138–167 fps | −1.4% | −16.7% |

五档的计算都在显卡上，从最快排到文件最小（`small` 和 `smallest` 的速度是在默认预设 238–265 fps 的那一轮里量的）。`smallest` 比默认预设少用 15% 码率，比 SVT-AV1 preset 10 少 17%（按 VMAF 多 5%），比 preset 8 多 12%（按 VMAF 多 26%）；差距主要在纹理少、大物体运动的画面上。

## 从源码构建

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

内核按本机显卡的架构编译，CUDA 12.8 支持的从计算能力 5.0（GTX 900 那一代）到 12.0（RTX 50 系）都可以。要给别的显卡编译，或者编一个几代显卡通用的程序，在第一条 `cmake` 命令后面加上例如 `"-DCMAKE_CUDA_ARCHITECTURES=61;75;86"`。

## 命令行

直接编码 y4m 文件：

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
| `--preset NAME` | `fastest`、`fast`、`balanced`（默认）、`small` 或 `smallest`：开哪些工具，从最快到文件最小 |
| `--bframes N` | 连续的 B 帧数，0 到 15（默认 1，`small` 和 `smallest` 是 3） |
| `--nvdec h264\|hevc` | 输入是 H.264 或 HEVC 的基本流（Annex B），由 GPU 解码 |
| `-i -`、`-o -` | 从标准输入读 y4m，向标准输出写 IVF |

不带参数运行 `av1cuda` 会列出全部选项。线程数和 tile 数自动选择。

## 测试

```powershell
scripts\fetch_testdata.ps1                         # Xiph 测试片源，2.7 GB
.venv\Scripts\python.exe tests\conformance.py      # CPU 路径的 1172 组
.venv\Scripts\python.exe tests\conformance.py --gpu  # 1189 组：GPU 与 CPU 对比、GPU 解码输入、分段并行
python tests\bdsuite.py --refs hevc_nvenc_p,svt10  # 6 个片段的 BD-rate（需要 numpy）
```

一组一致性测试通过的条件：ffmpeg 里的 `libdav1d` 和 `libaom-av1` 解码出的字节，都与编码器自己的重建完全相同。CPU 路径和 GPU 路径输出的码流逐位一致。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `src/av1/` | 码流层：常量、变换、量化、CDF、OBU、熵编码器、预测、环路滤波 |
| `src/enc/` | 编码器：帧调度、码控、关键帧、熵编码、像素阶段及其 CPU 和 CUDA 驱动、GPU 解码输入 |
| `src/app/` | 命令行 `av1cuda` |
| `scripts/` | 编译环境、转码、其他编码器的基准、测试片源 |
| `tools/` | 从规范生成表和变换的脚本、块大小模型拟合、README 图表 |
| `tests/` | 一致性测试、BD-rate 测试、AVX2 代码的自检 |
| `third_party/av1-spec` | AV1 规范源文件（git 子模块），构建时读取 |
| `third_party/nv-codec-headers` | NVDEC 接口的两个头文件，来自 FFmpeg 的 nv-codec-headers |

本页的数据都来自同一台机器：Windows 11、RTX 3090 Ti、CUDA 12.8、MSVC 14.44。其他显卡的速度随算力高低而变，欢迎反馈实测结果。

## 致谢

- 熵编码器的算术部分移植自 [libaom](https://aomedia.googlesource.com/aom) 里的 daala 熵编码器（BSD 2-Clause，Alliance for Open Media Patent License 1.0）。`scripts\build_libaom_trace.ps1` 的符号跟踪用的参考解码器也是 libaom。
- 表和变换来自 [AV1 Bitstream & Decoding Process Specification](https://github.com/AOMediaCodec/av1-spec)。
- GPU 解码用的 NVDECODE 接口头文件来自 FFmpeg 的 [nv-codec-headers](https://github.com/FFmpeg/nv-codec-headers)（MIT）。
- 测试片源来自 [Xiph.org Video Test Media](https://media.xiph.org/video/derf/)。
- README 的插图由 AI 生成；数据图由 `tools/readme_charts.py` 按实测数据画出。

## 许可证

[MIT](LICENSE)。从 libaom 移植的熵编码算术部分沿用它的 BSD 2-Clause 条款，NVDEC 头文件保留它自己的 MIT 声明，见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
