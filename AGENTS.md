# av1_encoder_cuda

用 CUDA 做 AV1 编码，面向所有能跑 CUDA 的 NVIDIA 显卡（不依赖 NVENC），速度和压缩效率向 RTX 40/50 的硬件 AV1 编码看齐。做法是从头写一个 GPU 原生编码器 `av1cuda`：运动搜索、预测、变换、量化、重建、环路滤波在 GPU 上，熵编码在 CPU 上按 tile 并行。开发机是没有 AV1 硬件编码的 RTX 3090 Ti。

## 本机环境

| 项 | 现状 |
|---|---|
| GPU | RTX 3090 Ti，24 GB，SM 8.6；NVENC 只有 H.264/HEVC，`av1_nvenc` 报 Codec not supported |
| CPU / 内存 | Ryzen 9 5950X（16 核 32 线程），64 GB |
| CUDA | 只有 `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8` 带 nvcc；v12.2、v13.0、v13.1 目录不完整，不用 |
| 编译器 | VS 2022 Community，MSVC 14.44，Windows SDK 10.0.22621；`cl` 不在 PATH |
| CMake / Ninja | 装在项目的 `.venv` 里（pip 包）；`.venv` 没有 numpy |
| ffmpeg | `F:\ffmpeg\bin`，带 libsvtav1、libaom、librav1e、libdav1d、libvmaf、nvenc |
| Python | 系统 Python 3.12，带 numpy、torch 2.10+cu128、av、opencv |

`. .\scripts\env.ps1` 把 MSVC、CUDA 12.8 和 `.venv` 放进当前 shell，编译前先执行（Visual Studio 或 CUDA 不在默认目录时先设 `AV1C_VCVARS`、`AV1C_CUDA`）。

远程仓库：`https://github.com/leolim031/av1-encoding-cuda`，分支 `main`。

## 目录

| 路径 | 内容 |
|---|---|
| `src/av1/` | 码流层：规范常量、变换、量化、CDF、OBU、熵编码器、帧内和帧间预测、去块滤波、CDEF 的帧级参数 |
| `src/enc/` | 编码器：`encoder.cpp`（帧调度和 B 帧分组、前瞻和按超级块定 q、码控、场景切换、关键帧、熵编码、预设），`inter_kernels.h`（帧间帧的像素阶段，CPU 与 GPU 共用）和它包含的 `cdef_kernels.h`（CDEF）、`intra_kernels.h`（帧间帧里的帧内块）、`txtype_kernels.h`（变换类型）、`interp_kernels.h`（插值滤波的选择）、`lr_kernels.h`（环路恢复），`lookahead.cpp`（前瞻的 1/2 分辨率分析和时域滤波，在 CPU 上），`inter_cpu.cpp`、`inter_cuda.cu`（两个驱动），`nvdec.cu`（GPU 硬件解码的输入），`block_model.h`（块大小规则的表，由脚本生成） |
| `src/app/main.cpp` | 命令行 `av1cuda` |
| `scripts/` | `env.ps1`（编译环境），`transcode.ps1`（任意视频一步转成 AV1），`bench_baseline.ps1`（其他编码器的速度），`fetch_testdata.ps1`（下载测试片源），`build_libaom_trace.ps1`（克隆 libaom、打补丁、编出带符号跟踪的解码器） |
| `tools/` | `gen_spec_tables.py`、`gen_txfm.py`（从规范生成表和变换，构建时自动跑），`fit_block_model.py`（拟合块大小规则），`readme_charts.py`（生成 README 的图表），`libaom_trace.patch`（解码器符号跟踪），`me_bench`（早期的运动搜索基准） |
| `tests/` | `conformance.py`（码流一致性），`bdsuite.py`（6 个片段的同画质码率差），`bdrate.py`（单个片段的） |
| `third_party/` | `av1-spec`（规范的 markdown 源，git 子模块）、`nv-codec-headers`（NVDEC 接口的两个头文件，来自 FFmpeg 的同名仓库，原样拷贝）、`libaom`（参考解码器，不进仓库，由 `build_libaom_trace.ps1` 克隆；`build/libaom/aomdec.exe` 带符号跟踪） |
| `testdata/` | Xiph 片源：foreman_cif、bus_cif、pedestrian_area_1080p25、crowd_run_1080p50；不进仓库，由 `fetch_testdata.ps1` 下载 |
| `README.md`、`README.zh-CN.md`、`docs/images/` | 英文和中文的项目介绍，以及它们用的图：前半给普通读者（定位、重点、适合谁），技术细节在后半；`*.svg` 数据图由 `tools/readme_charts.py` 生成，`*.jpg` 插图和横幅由 Codex 生图（不带数字），`compare_crowd_run.png` 是真实编码的截取；图上有文字的都有中文版（文件名带 `zh`），中文 README 只用中文版 |
| `build/`、`work/` | 构建输出；临时文件（都不进仓库） |

## 约定

- CUDA 目标按本机显卡的架构编译（`CMAKE_CUDA_ARCHITECTURES` 默认 `native`，本机是 8.6）；要支持别的显卡时在配置时指定，不在源码里写死架构。
- 对外的说法是「能跑 CUDA 的 NVIDIA 显卡都能用」；实测数据只来自 RTX 3090 Ti，写数据时注明。
- 许可证是 MIT（`LICENSE`）；移植自 libaom 的部分的声明在 `THIRD_PARTY_NOTICES.md`。
- 码流正确性以 ffmpeg 里的 `libdav1d` 和 `libaom-av1` 两个解码器为准，两者输出都要与编码器自己的重建逐像素一致。
- 码流常量和变换由 `tools/` 的脚本从 `third_party/av1-spec` 生成，不手写；libaom 只当参考解码器用（熵编码器的算术部分是它的移植，出处写在 `src/av1/entropy.h`）。
- 帧间帧的像素阶段只写在 `src/enc/inter_kernels.h` 和它包含的头文件里，CPU 和 GPU 必须逐位一致。改了它：先用 `--gpu-check` 跑一段 1080p，再跑两套一致性测试。
- 影响压缩效率的改动用 `tests\bdsuite.py` 在 6 个片段上量，不凭单个片段下结论；动滤波、量化或 B 帧的 q 时加 `--vmaf`，PSNR 和 VMAF 的结论可能相反。
- 两份 README 内容对应，改一份要同步另一份。速度或码率数据变了：改 `tools\readme_charts.py` 里的数字并重跑它（生成 `docs/images/*.svg`），再改两份 README 的表格和徽章。
- 临时片源、编码输出、日志放 `work/`，用完删除。
- 其他编码器的速度用 `ffmpeg -benchmark` 的 `rtime` 算，不用进度行里的 fps（短片会读成 0）。`av1cuda` 的速度看 `--timing` 那行的 wall fps。

## 命令

| 做什么 | 命令 |
|---|---|
| 配置（一次） | `cmake -S . -B build\av1cuda -G Ninja -DCMAKE_BUILD_TYPE=Release "-DPython3_EXECUTABLE=$PWD\.venv\Scripts\python.exe"` |
| 构建 | `cmake --build build\av1cuda` |
| GPU 编码 | `build\av1cuda\av1cuda.exe -i in.y4m -o out.ivf --q 120 --gpu --no-psnr --timing`（`--bitrate 6000` 代替 `--q` 是平均码率模式；`--preset fastest\|fast\|balanced\|quality\|max` 选速度和压缩效率的档位，默认 `balanced`，`max` 是压缩优先；`--nvdec h264\|hevc` 时输入是 Annex B 流，由 GPU 解码；线程数和 tile 数自动取；`-i -`、`-o -` 走管道；不带参数运行会列出全部选项） |
| 任意视频转 AV1（带音频） | `scripts\transcode.ps1 -In a.mp4 -Out b.mkv -Bitrate 6000`（或 `-Q 120`；H.264 / HEVC 源自动由 GPU 解码；`-EncoderArgs` 把选项传给 `av1cuda`） |
| GPU 与 CPU 逐帧对比 | 同上，把 `--gpu --no-psnr` 换成 `--gpu-check` |
| 一致性测试 | `.venv\Scripts\python.exe tests\conformance.py`，加 `--gpu` 时每组同时做 GPU/CPU 对比，`--quick` 只跑一部分 |
| 同画质码率差 | `python tests\bdsuite.py --refs hevc_nvenc_p,svt10`（用系统 Python，在没执行过 `env.ps1` 的 shell 里跑；选项见 docs/quality.md） |
| 本机其他编码器的速度 | `scripts\bench_baseline.ps1 -Clips <a.y4m>,<b.y4m> -OutDir work\base` |
| 合成测试片源 | `ffmpeg -f lavfi -i "mandelbrot=size=1920x1080:rate=60:maxiter=600,noise=alls=3:allf=t" -frames:v 300 -pix_fmt yuv420p work\synth_1080p60.y4m` |
| 运动搜索基准 | `scripts\build_me_bench.ps1`，再运行 `build\me_bench.exe [宽 高] [块] [范围] [次数]` |

## 现状

| 里程碑 | 状态 |
|---|---|
| M1 全帧内码流 | 完成 |
| M2 帧间帧 + GPU 像素阶段 | 完成 |
| M3 压缩效率 | 去块滤波、CDF 继承、块大小规则、宽范围搜索、码控、场景切换、CDEF、长期参考帧、帧间帧里的帧内块、按率失真量化、B 帧（含 compound 预测）已完成；只在 `max` 预设里开的：运动决策按代价、第二参考的完整搜索、B 帧金字塔、关键帧按率失真决策、按超级块定 q（带前瞻和 1/2 分辨率的分析）、时域向量预测（order hint）、帧间变换类型、可选插值滤波、1/8 像素向量、环路恢复滤波、熵编码器按真实比特定帧间帧里的帧内块（`--intra-rd`）；做了但量到没有收益、默认关的：skip mode、3 层以上的金字塔（`--bframes` 到 15）、时域滤波（`--tf`）；帧间块的大小和向量按真实比特决策、4x4 和矩形块、帧内方向模式未做 |
| M4 接入 ffmpeg / OBS | 管道输入输出、转码脚本、GPU 解码输入（NVDEC）已完成；ffmpeg 编码器插件、OBS 未做 |

- 一致性：CPU 948/948，GPU 965/965（多出的是 NVDEC 输入和分段并行）。
- 速度：默认预设 1080p 267–295 fps，4K 93–111 fps；`--preset fastest` 是 322–348 fps 和 106–112 fps；NVDEC 输入时 1080p 默认 312–315 fps，`fastest` 388–396 fps；`--preset max` 是 1080p 4–6 fps、4K 2 fps（瓶颈是 CPU 上按真实比特定帧内块）。目标是 1080p ≥ 400 fps、4K ≥ 120 fps。
- 压缩效率（默认预设，6 个片段各 60 帧的平均，同 PSNR 的码率）：比本卡 hevc_nvenc p5 无 B 帧多 16%、带 B 帧多 24%，和 SVT-AV1 preset 10、x264 medium 持平（各少 1%），比 preset 12 少 10%。强烈依赖内容和片段长度：crowd_run 比 SVT-AV1 p10 少 13%，pedestrian_area 多 17%（240 帧时多 28%）。按 VMAF（4 个高清片段）差距更大：比 SVT-AV1 p10 多 21%，比带 B 帧的 hevc_nvenc 多 13%。
- `--preset max`（同样的口径）：比默认预设少 26.5%；比 SVT-AV1 p10 少 29%、p12 少 35%、p8 少 5%，比 p6 多 8%、p4 多 23%，比带 B 帧的 hevc_nvenc p5 少 10%、x265 medium 少 14%。按 VMAF 比 SVT-AV1 p10 少 14%，比 p8 多 3%。速度是 SVT-AV1 p8 的二十分之一左右。
- 对 RTX 40/50 原生 AV1 的差距是用公开数据推算的：默认预设同 VMAF 多用约 35–60% 码率，同 PSNR 多用约 35–65%；`max` 和它大致持平（同 VMAF −4% 到 +5%，同 PSNR −6% 到 +10%）。
- 只支持 8-bit 4:2:0。

## 专题文档

- [docs/architecture.md](docs/architecture.md)：改编码器结构、加像素阶段的步骤、动 GPU 驱动或帧流水时读。
- [docs/gpu-performance.md](docs/gpu-performance.md)：做提速、看剖析数据、和其他编码器比速度时读。
- [docs/quality.md](docs/quality.md)：调压缩效率、选预设、动码控、场景切换或帧结构（长期参考、B 帧）、做 M3 剩下的功能、测同画质码率差时读。
- [docs/comparison.md](docs/comparison.md)：要回答「和 SVT-AV1、NVENC、原生 AV1 硬件编码比怎么样」，或对外写对比数字时读。
