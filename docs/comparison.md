# 和其他编码器的对比

回答两个问题：和 SVT-AV1 比谁好；离 RTX 40/50 的原生 AV1 硬件编码有多远。本机数据在 RTX 3090 Ti + Ryzen 9 5950X 上测，ffmpeg 里是 SVT-AV1 4.1.0、x265 4.1、hevc_nvenc / h264_nvenc（驱动 621.40）。原生 AV1 硬件编码这台机器跑不了，那部分是用公开数据推算的。

## 结论

av1cuda 有两头的预设：默认预设求快，`--preset max` 求压缩效率。

- **对 SVT-AV1，默认预设**：按 PSNR 和 preset 10 持平（−1%），比 preset 12 省 10%，比 preset 8 多 33%；按 VMAF 比 preset 12 多 8%，比 preset 10 多 21%。速度：1080p 和 preset 10–12 相当到快 40%，4K 快 2.7 倍。
- **对 SVT-AV1，`--preset max`**：按 PSNR 比 preset 10 省 29%、比 preset 12 省 35%、比 preset 8 省 5%，比 preset 6 多 8%、比 preset 4 多 23%；按 VMAF 比 preset 10 省 14%、比 preset 12 省 23%，比 preset 8 多 3%。速度（1080p 4–6 fps，4K 2 fps）只有 preset 8（81–142 fps）的二十分之一左右，也比 preset 4（25–37 fps）慢五六倍：压缩效率过了 preset 8，是拿速度换的。
- **对本卡带 B 帧的 HEVC 硬件编码**：默认预设同 PSNR 多用 19–28% 码率，同 VMAF 多用 9–20%（60 帧片段）；240 帧的 1080p 片段上是 29–37% 和 21–29%。`max` 同 PSNR 省 8–14%，同 VMAF 省 15–24%（240 帧时 10–13% 和 15–20%）。
- **对 RTX 40/50 的原生 AV1（推算）**：默认预设同 VMAF 多用约 35–60% 码率，同 PSNR 多用约 35–65%，片段越长、纹理越少越靠上限；`max` 和它大致持平（同 VMAF 在 −4% 到 +5% 之间，同 PSNR 在 −6% 到 +10% 之间）。速度：公开数据里 RTX 4080 的默认档在 1080p 是 280 fps 左右，av1cuda 的默认预设慢一成多（240–250 fps），`--preset fastest` 相当（285–290 fps）但压缩效率差一截，`max` 是它的五十分之一左右。
- **强烈依赖内容**：默认预设在高纹理、噪声多的画面（crowd_run、bus）上比 SVT-AV1 preset 10 省 11–17%，和 HEVC 硬件编码接近（多 5–15%）；纹理少、大物体运动的画面（pedestrian_area）对 HEVC 硬件编码多 31–47%，而且片段越长差得越多。公开评测用的电影、动画、风景更接近后一种。`max` 把这个差别基本抹平了：对 SVT-AV1 preset 8，crowd_run 省 9%，pedestrian_area 省 5%（240 帧时多 3%）。

## 本机实测

### 压缩效率

6 个片段各 60 帧，每个编码器 6 个质量点，数字是同画质下 av1cuda（默认预设）多用的码率（负数是 av1cuda 更省）。PSNR 一列是 6 个片段的平均；VMAF 一列是 4 个高清片段的平均（CIF 片段的 VMAF 大半个码率范围都在 99 以上，不算）。后两列是 PSNR 下两类内容各自的数字。

| 参考编码器 | 参数 | PSNR | VMAF | crowd_run 1080p | pedestrian_area 1080p |
|---|---|---|---|---|---|
| SVT-AV1 preset 12 | `-crf` | −9.7% | +8.3% | −17.1% | +4.0% |
| SVT-AV1 preset 10 | | −1.4% | +21.4% | −13.3% | +16.9% |
| SVT-AV1 preset 8 | | +32.7% | +45.2% | +9.8% | +61.5% |
| SVT-AV1 preset 6 | | +52.5% | +69.0% | +20.2% | +94.9% |
| SVT-AV1 preset 4 | | +72.6% | +90.9% | +36.5% | +123.2% |
| x264 medium | `-crf` | −1.4% | −0.6% | −0.6% | −13.8% |
| x265 medium | `-crf` | +18.6% | +19.7% | +8.8% | +34.0% |
| h264_nvenc p7，3 个 B 帧 | `-tune hq -rc constqp` | +4.0% | −7.8% | +0.6% | −11.1% |
| hevc_nvenc p5，无 B 帧 | `-rc constqp -bf 0` | +16.3% | +15.9% | +5.0% | +30.9% |
| hevc_nvenc p5，3 个 B 帧（预设默认） | `-rc constqp` | +23.8% | +13.1% | +5.7% | +33.9% |
| hevc_nvenc p7，5 个 B 帧都当参考 | `-tune hq -rc constqp -bf 5 -b_ref_mode each` | +18.9% | +8.5% | −1.4% | +30.8% |
| hevc_nvenc p7，最高画质 | `-tune uhq -rc vbr -cq -multipass fullres -rc-lookahead 32 -b_ref_mode each` | +27.8% | +19.8% | +7.9% | +47.2% |

- 对带 B 帧的 H.264：按 PSNR 和 x264 medium 持平，比 h264_nvenc p7 多 4%；按 VMAF 和 x264 medium 持平，比 h264_nvenc p7 省 8%。
- PSNR 和 VMAF 两个口径下的名次不同：对 SVT-AV1，按 VMAF 比按 PSNR 差约 20 个百分点；对 hevc_nvenc 则相反，按 VMAF 更接近。
- 本卡最高画质的 hevc_nvenc 和 x265 medium 基本相同（PSNR −6%，VMAF −4%），和公开数据一致，可以拿它当桥。

`--preset max`（压缩优先），同样的口径：

| 参考编码器 | PSNR | VMAF | crowd_run 1080p | pedestrian_area 1080p |
|---|---|---|---|---|
| SVT-AV1 preset 12 | −34.6% | −23.4% | −31.9% | −37.8% |
| SVT-AV1 preset 10 | −28.9% | −14.1% | −28.7% | −30.2% |
| SVT-AV1 preset 8 | −4.6% | +2.7% | −9.2% | −4.8% |
| SVT-AV1 preset 6 | +8.2% | +18.9% | −0.6% | +14.2% |
| SVT-AV1 preset 4 | +22.7% | +34.5% | +13.0% | +30.7% |
| x264 medium | −26.2% | −26.2% | −17.9% | −47.8% |
| x265 medium | −13.8% | −15.3% | −11.0% | −19.7% |
| h264_nvenc p7，3 个 B 帧 | −22.5% | −33.2% | −16.5% | −46.1% |
| hevc_nvenc p5，无 B 帧 | −15.3% | −17.7% | −12.7% | −22.1% |
| hevc_nvenc p5，3 个 B 帧（预设默认） | −10.0% | −20.3% | −12.8% | −19.8% |
| hevc_nvenc p7，5 个 B 帧都当参考 | −13.5% | −24.1% | −18.4% | −21.5% |
| hevc_nvenc p7，最高画质 | −8.2% | −15.0% | −12.9% | −12.3% |

- `max` 比默认预设少用 26.5% 码率。按 PSNR 它比 SVT-AV1 preset 8 省 5%，比 x265 medium 和本卡各档 hevc_nvenc 省 8–15%。
- 按 VMAF 它接近 SVT-AV1 preset 8（多 3%），比 x265 medium、最高画质的 hevc_nvenc 省 15%，比带 B 帧的默认档 hevc_nvenc 省 20%。
- pedestrian_area 不再是弱项：按 PSNR 比 SVT-AV1 preset 8 省 5%，按 VMAF 比 preset 10 省 10%；对 preset 6 它差得最多（PSNR +14%），crowd_run 上和 preset 6 持平。

### 片段长度的影响

两个 1080p 片段编 240 帧（仍是一个关键帧），和同样两个片段 60 帧时的平均比：

| 参考编码器 | PSNR：60 帧 → 240 帧 | VMAF：60 帧 → 240 帧 | 240 帧时 crowd_run / pedestrian_area（PSNR） |
|---|---|---|---|
| SVT-AV1 preset 12 | −6.6% → −3.9% | +12.3% → +17.4% | −19.4% / +11.6% |
| SVT-AV1 preset 10 | +1.8% → +6.6% | +25.7% → +32.0% | −14.8% / +28.1% |
| SVT-AV1 preset 8 | +35.7% → +48.0% | +48.4% → +61.2% | +9.3% / +86.7% |
| x265 medium | +21.4% → +25.7% | +19.4% → +23.0% | +8.6% / +42.8% |
| hevc_nvenc p5，3 个 B 帧 | +19.8% → +28.6% | +12.2% → +21.3% | +8.3% / +48.9% |
| hevc_nvenc p7，最高画质 | +27.6% → +36.7% | +21.3% → +28.7% | +8.8% / +64.6% |

crowd_run 几乎不随长度变；pedestrian_area 的差距随长度变大（对 SVT-AV1 preset 10 从 +17% 到 +28%，对带 B 帧的 hevc_nvenc 从 +34% 到 +49%）：参考编码器的多层 B 帧结构在长片段上更占便宜。

`--preset max` 在长片段上基本不掉（两个 1080p 片段的平均）：

| 参考编码器 | PSNR：60 帧 → 240 帧 | VMAF：60 帧 → 240 帧 | 240 帧时 crowd_run / pedestrian_area（PSNR） |
|---|---|---|---|
| SVT-AV1 preset 12 | −34.9% → −35.8% | −21.2% → −22.3% | −34.1% / −37.4% |
| SVT-AV1 preset 10 | −29.5% → −29.3% | −11.7% → −12.5% | −30.3% / −28.4% |
| SVT-AV1 preset 8 | −7.0% → −3.5% | +4.4% → +6.5% | −10.0% / +3.0% |
| SVT-AV1 preset 6 | +6.8% → +14.9% | +20.6% → +26.7% | −1.6% / +31.3% |
| x265 medium | −15.4% → −15.2% | −15.9% → −17.8% | −11.4% / −19.0% |
| hevc_nvenc p5，3 个 B 帧 | −16.3% → −13.2% | −21.5% → −19.7% | −11.0% / −15.5% |
| hevc_nvenc p7，最高画质 | −12.6% → −10.0% | −14.6% → −14.6% | −12.5% / −7.5% |

### 速度

整个进程的帧率（含读 y4m、写文件），1080p 是 pedestrian_area / crowd_run，4K 是 crowd_run 放大到 2160p 的 120 帧：

| 编码器 | 1080p | 4K |
|---|---|---|
| av1cuda `--gpu --no-psnr`（默认预设） | 240 / 243 | 80 |
| av1cuda `--preset fastest` | 285 / 289 | 90 |
| av1cuda `--preset max`（机器不空闲时测的，同一轮里默认预设是 219 / 212 和 81） | 6 / 4 | 2 |
| SVT-AV1 preset 12 | 239 / 179 | 30 |
| SVT-AV1 preset 10 | 239 / 170 | 29 |
| SVT-AV1 preset 8 | 142 / 81 | 23 |
| SVT-AV1 preset 6 | 86 / 55 | 12 |
| SVT-AV1 preset 4 | 37 / 25 | 7 |
| x264 medium | 168 / 146 | 38 |
| x265 medium | 64 / 48 | 14 |
| hevc_nvenc p5，3 个 B 帧 | 264 / 269 | 67 |
| hevc_nvenc p7，5 个 B 帧 | 151 / 152 | 39 |
| hevc_nvenc p7，最高画质 | 70 / 71 | 18 |
| h264_nvenc p7，3 个 B 帧 | 158 / 182 | 43 |

## 公开数据

| 来源 | 条件 | 结果 |
|---|---|---|
| [rigaya 画质比较 2025.12](https://rigaya.github.io/vq_results/) | RTX 4080 / RTX 2070，NVEncC 9.07，带 B 帧，1080p 动画和风景各一段（3194、4550 帧），VMAF 和 SSIM；软件是 x265 4.1、SVT-AV1 3.1 | 见下表（由页面公布的数据点算出，页面本身只有曲线） |
| [Vibhoothi 等，NAB 2024](https://arxiv.org/abs/2404.05321) | RTX 40 的 av1_nvenc p7，VBR；62 段 4K 电影镜头；VMAF 的 BD-rate，两种汇总方式 | av1_nvenc 对 x265 medium 两遍：+13% / −5.5%；对 SVT-AV1 1.8 preset 10：+8.6% / −13%；对 preset 6：+47% / +66%；对 x264 medium：−33% / −50% |
| [Arunruangsirilert、Katto，SFE 评测](https://arxiv.org/html/2511.18687v1) | RTX 4070 Ti SUPER，4K 60p，CBR 10–50 Mbps，带 B 帧的 HQ / UHQ 档 | 同码率下 av1_nvenc 比 hevc_nvenc 高 0.26–0.34 dB、1.2–1.5 分 VMAF |
| [Tom's Hardware 编码评测](https://www.tomshardware.com/news/amd-intel-nvidia-video-encoding-performance-quality-tested) | RTX 4090 / 3090，ffmpeg 默认参数，游戏画面，固定码率比 VMAF | Turing、Ampere、Ada 的 HEVC 画质基本相同；Ada 的 AV1 比 HEVC 高约 2 分 VMAF |
| [ffmpeg-cookbook 实测](https://ffmpeg-cookbook.com/en/articles/nvenc-vs-cpu-encoding/) | RTX 4090，1080p 实拍和动画各 10 秒，同 VMAF 的文件大小 | hevc_nvenc p7 对 x265 medium：实拍 −2% 到 +1%；av1_nvenc p7 对 SVT-AV1 preset 8：实拍 +7% 到 +22%，动画 +40% 到 +69% |

rigaya 的数据点算出的同画质码率差（以 RTX 4080 的 AV1 最高画质档为基准，动画 / 风景）：

| 编码器 | VMAF | SSIM |
|---|---|---|
| RTX 4080 AV1 默认档 | +1.6% / +4.0% | +3.3% / +1.6% |
| RTX 4080 HEVC 最高画质 | +13.3% / +22.6% | +7.9% / +21.3% |
| RTX 2070 HEVC 最高画质 | +13.6% / +22.5% | +8.2% / +21.6% |
| RTX 2070 HEVC 默认档 | +25.3% / +28.9% | +19.1% / +29.2% |
| RTX 4080 H.264 最高画质 | +53.3% / +41.7% | +50.0% / +73.8% |
| x265 medium | +19.9% / +34.8% | +0.1% / +9.4% |
| SVT-AV1 3.1 preset 10 | +61.4% / +85.7% | +65.6% / +31.7% |
| SVT-AV1 3.1 preset 7 | −2.3% / +10.0% | −4.5% / −17.0% |
| SVT-AV1 3.1 preset 5 | −22.6% / −16.6% | −26.6% / −36.9% |

同一份数据里 1080p 的速度：RTX 4080 的 AV1 默认档 278–288 fps，最高画质档 124–130 fps。

读这些数据要注意：

- 「最高画质」指 `--preset quality --tune uhq --multipass 2pass-full --lookahead 32 --bref-mode each`，「默认档」只指定 B 帧数。
- SVT-AV1 的 preset 编号随版本变：2.3 和 3.0 两次重排，同一个编号在新版本里更慢、压缩更好。上面三份数据分别是 1.8、3.1 和本机的 4.1，编号不能直接对。
- 画质相同这一点有两个独立来源：rigaya 的 RTX 2070 和 RTX 4080 的 HEVC 曲线相差不到 0.3%，Tom's Hardware 也得到同样结论。所以本机 3090 Ti 的 hevc_nvenc 可以代表 RTX 40 的 HEVC。

## 原生 AV1 的差距怎么推出来的

1. 本机：av1cuda 对本卡带 B 帧的 hevc_nvenc，VMAF 多用 13%（默认档）到 20%（最高画质），PSNR 多用 24% 到 28%。
2. 公开数据：同一张 RTX 40 卡上，HEVC 比 AV1 多用 13–23%（最高画质对最高画质）或 23–27%（默认对默认）的码率（VMAF）；按 PSNR 是 0.3 dB 左右，折合约 8–20%。
3. 两者相乘：VMAF 口径 1.13 × 1.23–1.27 到 1.20 × 1.13–1.23，即多用 35–47%；PSNR 口径 1.24–1.28 × 1.08–1.20，即多用 34–53%。
4. 用 240 帧的两个 1080p 片段重算第 1 步（VMAF +21% 到 +29%，PSNR +29% 到 +37%），得到 VMAF 多用 45–58%，PSNR 多用约 39–64%。结论里的范围取这两组的并集。
5. 换一条路核对（60 帧的数据）：经 H.264 硬件编码（本机 −8%，公开数据 AV1 比 H.264 省 29–35%）得到 VMAF 多用 30–42%；经 x265 medium（本机 +20%，公开数据原生 AV1 对 x265 medium 在 −26% 到 +13% 之间）得到 +6% 到 +62%，范围更宽但不矛盾。
6. `--preset max` 同样算：第 1 步是 VMAF −20% 到 −15%、PSNR −10% 到 −8%（240 帧：VMAF −20% 到 −15%，PSNR −13% 到 −10%），乘第 2 步得到同 VMAF −4% 到 +5%，同 PSNR −6% 到 +10%：和原生 AV1 大致持平。

## 局限

- 原生 AV1 的数字是两段数据相乘，片源不同，只能当量级看；没有在 RTX 40/50 上实测过。
- 本机只有 6 个片段、一个关键帧；4 个高清片段来自两个源；240 帧的数据只有两个片段。
- x264 medium 对 x265 medium 在本机只差 18–24%，公开数据里差 57–100%：本机的片源（尤其 crowd_run、bus）让各编码器挤在一起，在电影、动画类内容上 av1cuda 的差距会更接近 pedestrian_area 那一列。
- VMAF 用默认模型（按 1080p 观看条件训练），CIF 片段不计入。

## 复现

```
python tests\bdsuite.py --vmaf --refs svt12,svt10,svt8,svt6,svt4,x264_medium,x265_medium,h264_nvenc_p7,hevc_nvenc_p,hevc_nvenc,hevc_nvenc_p7b5,hevc_nvenc_uhq
```

加 `--anchor x265_medium,hevc_nvenc_uhq` 改成所有编码器（含 av1cuda）对指定参考的表，用来和公开数据对齐；加 `--frames 240 --clips ped,crowd` 跑长片段。60 帧完整跑一遍约 20 分钟，SVT-AV1 preset 4 最慢。速度用 `ffmpeg -benchmark` 的 `rtime` 算，av1cuda 用整个进程的耗时。
