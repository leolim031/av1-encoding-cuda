# 压缩效率

## 测法

`python tests\bdsuite.py --refs hevc_nvenc_p,svt10`

- 6 个片段各 60 帧：`ped`（pedestrian_area 1080p25）、`crowd`（crowd_run 1080p50）、`foreman`、`bus`（CIF）、`ped720`、`crowd720`（前两个缩到 720p）。每个编码器 6 个质量点，解码后算亮度 PSNR，输出 BD-rate：同样 PSNR 下 av1cuda 比参考多用多少码率，越低越好。
- 用系统 Python（`.venv` 没有 numpy），在没执行过 `scripts\env.ps1` 的 shell 里跑。
- 调参用的参考：`hevc_nvenc_p`（本卡 hevc_nvenc p5 constqp，`-bf 0`，只有 P 帧）、`hevc_nvenc`（同上，预设默认的 3 个 B 帧）、`svt10`（SVT-AV1 preset 10，随机访问结构）。其余参考（`svt4`–`svt12`、`x264_medium`、`x265_medium`、`hevc_nvenc_p7b5`、`hevc_nvenc_uhq`、`h264_nvenc_p7` 等）见脚本里的 `REFS`，用来做 [comparison.md](comparison.md) 的横向对比。
- 调参：`"--ours=--wide-range 24"` 传额外选项，`--label NAME` 把结果存下来，`--base NAME` 和存下的结果比，`--clips ped,foreman` 只跑一部分，`--points` 打印各质量点的码率和 PSNR。参考编码器的曲线缓存在 `work/bdsuite/curves.json`，删掉会重跑。
- `--vmaf` 再量一遍 VMAF（默认模型）并多打一张表；VMAF 在 99 以上的点不参与，CIF 片段大多落在这个区间，看 VMAF 时用 `--clips ped,crowd,ped720,crowd720`。`--anchor REF[,REF]` 把表改成所有编码器对指定参考。
- 60 帧的结果偏乐观：pedestrian_area 编 240 帧（`--frames 240`）时对 SVT-AV1 p10 从 +17% 变成 +28%，crowd_run 不变。改帧间工具时两种长度都看。
- PSNR 和 VMAF 的结论可能相反（见「PSNR 和 VMAF」一节）。动滤波、量化和 B 帧的 q 时两个都量。
- 并行跑编码时偶尔有一个点没有结果行（原因未查明），脚本会报错，重跑即可。
- 单个片段、更多参考（`svt12`、`svt8`、`aom6`，`--intra` 全关键帧）用 `tests\bdrate.py <clip.y4m> --frames 60 --refs svt10 "--ours=--gpu --no-psnr"`。

## 当前结果

默认预设，60 帧，亮度 PSNR，正数表示 av1cuda 多用的码率：

| 片源 | 对 hevc_nvenc p5 无 B 帧 | 对 hevc_nvenc p5 带 B 帧 | 对 SVT-AV1 p10 | 对 SVT-AV1 p12 |
|---|---|---|---|---|
| pedestrian_area 1080p25 | +30.2% | +33.3% | +16.6% | +3.7% |
| crowd_run 1080p50 | +4.5% | +5.2% | −13.7% | −17.6% |
| foreman CIF | +20.4% | +33.4% | +1.6% | −7.9% |
| bus CIF | +5.5% | +14.0% | −11.3% | −17.8% |
| pedestrian_area 720p | +29.8% | +46.1% | +13.7% | +0.7% |
| crowd_run 720p | +4.1% | +7.0% | −17.7% | −21.9% |
| 平均 | +15.8% | +23.2% | −1.8% | −10.1% |

240 帧（两个 1080p 片段）：pedestrian_area 对三者是 +26.6% / +48.7% / +28.0%，crowd_run 是 +3.5% / +8.2% / −15.0%。

全关键帧（foreman CIF，30 帧）：对 SVT-AV1 p10 +1.1%，p8 +14.1%，libaom cpu-used 6 +45.3%。用 `max` 的关键帧工具（两个 1080p 片段各 8 帧）和 SVT-AV1 p4 持平（±1%），libaom cpu-used 4 还少 7–11%。

`--preset max`（压缩优先），同样的口径；后两列是 VMAF（CIF 片段的 VMAF 大多在 99 以上，bus 对 p8 能比的区间太窄，不列）：

| 片源 | 对 hevc_nvenc p5 无 B 帧 | 带 B 帧 | 对 SVT-AV1 p10 | 对 SVT-AV1 p8 | VMAF：对 p10 | VMAF：对 p8 |
|---|---|---|---|---|---|---|
| pedestrian_area 1080p25 | −25.9% | −23.3% | −33.1% | −9.1% | −16.6% | −3.9% |
| crowd_run 1080p50 | −16.2% | −16.4% | −31.5% | −12.9% | −20.5% | −4.1% |
| foreman CIF | −15.0% | −5.2% | −28.9% | −2.9% | −23.2% | 0.0% |
| bus CIF | −15.2% | −9.1% | −29.4% | +1.3% | −20.5% | — |
| pedestrian_area 720p | −22.0% | −11.2% | −31.2% | −7.8% | −23.2% | −8.2% |
| crowd_run 720p | −16.1% | −14.6% | −34.3% | −17.5% | −24.1% | −7.3% |
| 平均 | −18.4% | −13.3% | −31.4% | −8.1% | — | — |

`max` 比默认预设少用 28.7% 码率（PSNR）。对 SVT-AV1 p12 是 −36.9%，对 p6 是 +4.2%，对 p4 是 +18.1%，对 x265 medium 是 −17.0%，对 x264 medium 是 −28.9%。只算 4 个高清片段时 VMAF 对 p10 是 −21.1%，对 p8 是 −5.9%，对 p6 是 +8.9%，对 p4 是 +23.2%，对带 B 帧的 hevc_nvenc 是 −26.8%，对 x265 medium 是 −22.2%。240 帧的两个 1080p 片段：对 p8 是 PSNR −6.9%、VMAF −2.2%（pedestrian_area 两个口径都持平），对 p6 是 +10.6% 和 +16.0%。

默认预设下，高纹理、码率主要花在残差上的内容（crowd_run、bus）比 SVT-AV1 p10 省 11–18%；大物体快速运动、纹理少的内容（pedestrian_area）差得最多，而且片段越长差得越多。更多参考编码器和 VMAF 口径的数字在 [comparison.md](comparison.md)。

## 预设

`--preset NAME`（`apply_preset`，`encoder.cpp`）设下面这些开关，它后面的选项可以再改。码率差是 6 片段 60 帧的平均（PSNR），速度是 RTX 3090 Ti 上 1080p 的稳态帧率：

| 预设 | 设置 | 对 hevc_nvenc p5 无 B / 带 B | 对 SVT-AV1 p10 / p12 | 1080p |
|---|---|---|---|---|
| `fastest` | `--cdef 0 --refs 1 --bframes 0 --intra-in-inter 0` | +36.0% / +46.3% | +16.9% / +7.0% | 322–348 fps |
| `fast` | `--intra-in-inter 0` | +17.2% / +24.6% | −0.6% / −9.0% | 292–313 fps |
| `balanced`（默认） | 帧内块 1 轮 2 波 | +15.8% / +23.2% | −1.8% / −10.1% | 267–295 fps |
| `quality` | `--intra-rounds 2 --intra-waves 15` | +13.3% / +20.6% | −3.9% / −12.0% | 226–290 fps |
| `max` | 见下面一节 | −18.4% / −13.3% | −31.4% / −36.9% | 5–9 fps |

前四档按速度排，`max` 是压缩优先的一档：比默认预设少用 28.7% 码率，速度是它的三十到五十分之一。

`quality` 在 240 帧的 pedestrian_area 上对 SVT-AV1 p10 是 +20.7%（默认 +28.0%）。像素阶段的按率失真量化在所有预设里都开着（没有速度代价）；CPU 上编的关键帧的按率失真量化（`intra_rdoq`）也是：6 片段 60 帧省 0.5%（VMAF 1.8%），全关键帧时省约 6%，速度不变。

### `max` 预设里各工具值多少

`max` = `quality` 加上 `--intra-rd 3 --cdef-bits 2 --bframes 3 --b-pyramid 1 --intra-rounds 3 --rd-decide 15 --ref2-search 1 --share-passes 4 --b-share-passes 2 --b-scene-max 1e9 --key-rd 8 --intra-tx-search 1 --cfl 1 --inter-rdoq 1 --inter-tx-rd 2 --sb-q 1 --sb-q-analysis 1 --lookahead 16 --ref-mvs 1 --restoration 1 --tx-types 5 --interp 4 --interp-search 2 --interp-bias 8 --hp-mv 128 --hp-bias 1`，帧间帧不分 tile，关键帧分少量 tile。

CPU 上的量化和变换工具（做法见 [architecture.md](architecture.md)），加到有 `intra_rd` 和其余全部工具的 `max` 上省的码率：

| 工具 | 选项 | 省 | 备注 |
|---|---|---|---|
| CPU 编的块按率失真量化 | `--intra-rdoq 1` | 0.9% | 关键帧和 `intra_rd` 的帧内块；权重 0.5 / 0.75 / 1.4 / 2 是 0.2% / 0.7% / 0.8% / −0.3% |
| 帧间块重新量化 | `--inter-rdoq 1` | 1.1% | 权重 0.5 / 0.75 / 2 / 3 是 0.5% / 1.1% / −2.6% / −7.9% |
| 以上两项，6 片段 | | 2.0% / 5.1% | PSNR / VMAF；VMAF 在 4 个高清片段上省 5.7–6.3% |
| 帧内块的变换类型试编、CfL、试编 8 个模式 | `--intra-tx-search 1 --cfl 1 --key-rd 8` | 0.6% | 全关键帧时分别省 1.5–3.5%、0.4%、0.4–1.4% |
| 帧间块的变换类型按真实代价选 | `--inter-tx-rd 1` | 0.5% | 9 个二维类型都真量化一遍 |
| 加上变换尺寸 | `--inter-tx-rd 2` | 0.3% | 块尺寸、它的 1/2、1/4 各算一遍；像素阶段没给系数的块不动（动了反而亏 0.1%，还慢四分之一） |
| 以上全部，6 片段 | | 3.6% / 7.4% | 各片段 PSNR：ped 4.5%，crowd 4.1%，ped720 3.9%，crowd720 3.5%，bus 2.9%，foreman 2.9%；VMAF 在高清片段上省 6.8–8.7% |

单项的数字是 4 个片段（ped、crowd、foreman、bus）60 帧的 PSNR，按表里的顺序逐项加上去量的。VMAF 的收益是 PSNR 的两倍多：按率失真量化去掉的主要是高频里孤立的小系数，留下的比特花在 VMAF 看重的结构上。

- 量过、不采用的：像素阶段置零的变换块在 CPU 上重新给系数（亏）；把整块置零交给 CPU（`--rd-zero 0` / 0.05，亏 1.2%）；像素阶段的舍入改回 96（亏 1%）；整块置零时额外奖励 4 / 10 比特、不被参考的 B 帧用 0.6 / 1.5 / 2.5 倍的权重、换变换尺寸时加偏置（都没有收益）；DCT 剩不到 2 / 4 个系数就不试别的类型（亏 0.17%）；别的变换尺寸先只用 DCT 试（少赚 0.1%）；`key_lambda` 0.06 / 0.10。
- `--intra-rdoq-trials 0`（选模式的试编用固定舍入，只在定稿时按率失真量化）快不到一成，亏 0.15%。

熵编码器按真实比特定帧内块（`--intra-rd`），加到有其余全部工具、没有上面这些 CPU 工具的 `max` 上省的码率（6 片段 60 帧）：

| | PSNR | VMAF | 各片段（PSNR） |
|---|---|---|---|
| `--intra-rd 3`（全部帧间帧） | 4.6% | 5.0% | ped 14.4%，ped720 7.6%，foreman 1.6%，crowd 1.1%，bus 1.4%，crowd720 1.4% |

- 收益集中在纹理少、大物体运动的内容：新露出来的区域没有好的参考，帧内块的质量决定码率。ped 1080p 在 36.93 dB 的码率（60 帧）：不开 1039 kbps，只开 anchor（1）902，加上被参考的 B 帧（2）880，全部帧（3）866；同样工具集、同样 4 帧一组的 libaom（cpu-used 4）是 827。
- 像素阶段自己的帧内块（7 种模式、沿用帧间块的尺寸、用源图猜模式、跨超级块的候选要等下一轮）只拿到其中一小部分：把它的轮数加到 40、门槛放到 2（`--intra-rounds 40 --intra-gate 2`）是 954 kbps。
- 量过、不值得动的：试编的模式数 5（861）、λ 0.06 / 0.12（868 / 865）、帧间块比特少就不试帧内（每 8x8 少于 1 / 2 比特：869 / 877）、最小帧内块 16（868）、帧内块每 8x8 少于 4 比特就不再四分（870，决策时间少四分之一）。这些帧分 tile 来并行是亏的：8 个 tile 897，32 个 951，所以改成按超级块并行决策、一个 tile 编码。决策必须按真实的依赖顺序：让超级块先于右上邻居决策亏 0.7%，四色棋盘并行亏 1.5%（再加一到四轮重新决策仍亏 0.6–1%）。
- 有了它深金字塔仍然不赚（没有 CPU 量化工具时量的）：`--bframes 7` 对 SVT-AV1 p8 的 PSNR 平均是 −4.9%（3 个 B 帧 −4.6%），VMAF 差 1 个点；`--bframes 15` 是 −4.7%，VMAF 差 2 个点。ped 上深金字塔省 2–3%，bus 和 crowd 上亏。

决策类的工具，关掉一项后多用的码率（6 片段 60 帧，PSNR；在没有 `intra_rd` 和下一张表那些工具的 `max` 上量的）：

| 工具 | 选项 | 值 |
|---|---|---|
| 运动决策按代价而不是 SAD | `--rd-decide 0` | 10.7%（ped 23.4%，crowd 5.2%） |
| 第二个参考自己搜一遍 | `--ref2-search 0` | 5.4%（foreman 9.9%） |
| 3 个 B 帧排成金字塔 | `--b-pyramid 0`（3 个平铺的 B 帧） | 4.2% |
| 同上，对 1 个 B 帧 | `--bframes 1` | 1.4%（bus 4.7%，ped −0.9%） |
| compound 之后的成对向量复用 | `--b-share-passes 0` | 2.9% |
| 关键帧按率失真决策 | `--key-rd 0` | 2.5%（ped720 5.1%） |
| 帧间帧不分 tile | `--tile-cols-log2 -1 --tile-rows-log2 -1` | 1.7%（1080p 2.3–4.4%） |
| 按超级块定 q（粗分析） | `--sb-q 0` | 0.8%（ped 2.2%，ped720 2.6%，bus −1.6%）；VMAF 0.9% |

码流工具，各自单独加到上面那个 `max` 上省的码率（PSNR / VMAF，6 片段 60 帧）：

| 工具 | 选项 | 省 | 备注 |
|---|---|---|---|
| 变换类型 | `--tx-types 5` | 2.4% / 1.3% | 除 IDTX 外的全部类型；带 IDTX（4）PSNR 更好但 VMAF 更差；只把 `reduced_tx_set` 改成 0 不变 |
| 环路恢复 | `--restoration 1 --lr-unit 256` | 1.5% / 2.8% | 只用 Wiener 是 0.4% / 0.6%；单元 64 是 1.0%（单元越小参数的比特越多） |
| 时域向量预测 | `--ref-mvs 1` | 1.3% / 1.6% | |
| 细前瞻分析 | `--sb-q-analysis 1` | 0.8% / 0.7% | 相对 `--sb-q 0`，按超级块定 q 的总收益从 0.8% 变成 1.6% |
| 插值滤波 + 1/8 像素 | `--interp 4 --interp-search 2 --interp-bias 8 --hp-mv 128 --hp-bias 1` | 0.7% / 3.3% | SHARP 滤波同 VMAF 省约 4%，同 PSNR 亏 0.8%；1/8 像素只在 q < 128 的帧有收益（省 0.3%），全开亏 1.4% |
| 以上全部 | | 6.7% / 8.9% | 每个片段都省：ped 4.0% / 5.2%，bus 9.0% / 9.5% |

在全部工具之上再加，量过不值得放进 `max` 的（ped、crowd、ped720，PSNR / VMAF）：

| 加上 | 结果 |
|---|---|
| `--bframes 7`（三层金字塔） | 多 0.5% / 1.6% |
| `--bframes 15` | 更差（没有其他工具时多 1.6% / 4.3%） |
| `--skip-mode 1` | 0.0% / 0.1% |
| `--tf 2`（关键帧和 anchor 的时域滤波，强度 0.35） | 省 0.7% / 0.3%，速度减半；强度 1（libaom 的默认）多用 2.3% |

`max` 的速度（1080p 5–9 fps）主要花在 CPU 上的决策（帧间块的重新量化和变换重选、按真实比特定帧内块，每帧 90–170 ms）：`--intra-rd 0`（这些都不做）是 31–40 fps，这时主要花在环路恢复的搜索上，再关掉它是 44–59 fps。中间的档位（pedestrian_area / crowd_run，fps）：`--inter-tx-rd 1` 是 11.0 / 5.2（码率多 0.3%），`--inter-tx-rd 0` 是 11.8 / 6.1（多 0.8%），再关掉按率失真量化、变换类型试编和 CfL 是 14.6 / 7.8（多 3.6%）。只在 anchor 上做（`--intra-rd 1`）码率多 4%。各工具的速度代价见 [gpu-performance.md](gpu-performance.md)。

### 按超级块定 q

`sb_q` 给关键帧和 anchor 的每个超级块定自己的 q：后面的帧从它预测得越多，q 越低。

- 分析用场景切换检测的 1/8 图：每帧按 4x4 采样（32x32 像素）的块存「对块内均值的 SAD」（帧内代价）、「前一帧里 ±3 采样内最好匹配的 SAD」（帧间代价）和位移（`Encoder::sb_costs`）。
- 定一个关键帧或 anchor 时，从前瞻队列的最后一帧往回传（`sb_boost`）：每帧当作从它前一帧预测，一个块把「自己的帧内代价 + 别的帧依赖它的量」乘以「预测省掉的比例」（1 − 帧间 / 帧内）交给它匹配到的位置。传到这一帧时，每个超级块得到 log2((自身 + 被依赖) / 自身)，减去全帧平均。
- 量化步长乘 2^(−`sb_q_strength` / 3 × 上面的值)，最多变一倍，再取最近的 q（`sb_quantizers`）。指数 1/3 和 x264 的 mbtree 默认值相同。
- 量到的：强度 0.5、1.5、2 都不如 1；前瞻 8、16、32 帧结果相同；分析块用 8x8 采样时 ped 的收益从 2.7% 降到 2.4%。CIF 片段上只有 30 个超级块，bus 反而多用 1.6%。
- `sb_q_analysis 1`（`Lookahead`，`lookahead.h`）换一套分析：1/2 分辨率，每个 16x16 块的帧内代价是 DC、V、H 和两者平均里最小的 SATD；运动是 1/8、1/4、1/2 三层搜索加半像素，代价也是 SATD；帧按 `plan()` 将要给的真实参考结构传播（B 帧、金字塔、长期参考），compound 的代价是两个预测平均后的 SATD。结果与 CPU / GPU、线程数无关。2 是再给金字塔的中间帧也定超级块 q（量到没有收益）。
- 量到的（`sb_q_analysis 1`）：强度 1.5、2 不如 1；让帧的 q 跟着整帧被依赖的程度走总是亏（0.6–5.6%）。
- SVT-AV1 p8 关掉同类功能（`aq-mode=0`）多用 6–7% 码率，这里拿到约 1.6%：anchor 每 4 帧一个，只有四分之一的帧有超级块 q，B 帧用固定的 q 偏移。

## 各工具值多少

在默认预设上关掉或改掉这一项后多用的码率（6 片段 60 帧的平均，PSNR；负数表示关掉反而省）：

| 工具 | 选项 | 值 |
|---|---|---|
| CDEF | `--cdef 0` 关 | 9.0%（ped 20%） |
| 其中每个超级块选强度组 | `--cdef-bits 0` | 1.7% |
| 去块滤波 | `--deblock 0` 关 | 5.6%（ped 16%） |
| 按率失真量化 | `--inter-round 43 --inter-round-high 43 --rd-zero 0` | 3.8% |
| 其中整块置零 | `--rd-zero 0` | 1.4% |
| CDF 跨帧继承 | `--cdf-update 0` 关 | 3.4% |
| 块大小规则（见下） | — | 3.4%（对固定阈值） |
| B 帧 | `--bframes 0` | 2.5%（foreman 8.5%，bus 5.9%，crowd720 4.1%；ped −3.2%） |
| B 帧的 compound 预测 | `--b-compound 0` | 2.7% |
| B 帧门控 | `--b-scene-max 9` 关 | 0.4%（ped 4.8%，bus −2.6%） |
| 长期参考 | `--refs 1` | 1.3%（ped 4.2%） |
| 其中定期更新 | `--gold-interval 0` | 0.6% |
| 帧间帧里的帧内块 | `--intra-in-inter 0` | 1.2%（ped 2.7%） |
| 帧内块 2 轮 15 波 | `--preset quality` | −2.1%（ped −5.5%） |
| 宽范围搜索 | `--wide-range 0` 关 | 0.8%（ped 3.7%） |
| 亮度变换尺寸选择 | `--tx-select 0` 固定最大 | 5.5% |
| B 帧用更高的 q | `--b-q-offset 0` | 5.4% |
| 关键帧用更低的 q | `--key-q-offset 0` | 1.5%（ped720 5.5%） |
| 向量扩散 | `--spread-passes 0` 关 | 0.7% |
| 向量复用 3 轮 | `--share-passes 2` | 0.6% |
| 替换长期参考的帧用更低的 q | `--gold-q-offset 0` | 0.5% |
| 不分 tile | `--tile-cols-log2 0 --tile-rows-log2 0` | −1.5%：1080p 分 32 个 tile 多用 2–4% |
| 2 个 B 帧 | `--bframes 2` | 4.1% |

### PSNR 和 VMAF

上表是 PSNR 口径。在 4 个高清片段上同时量 VMAF（同画质多用的码率）：

| 改动 | PSNR | VMAF |
|---|---|---|
| `--cdef 0` | +10.6% | −1.4% |
| `--inter-round 43 --inter-round-high 43 --rd-zero 0` | +4.2% | +4.8% |
| `--rd-zero 0` | +1.0% | −0.6% |
| `--refs 1` | +1.7% | +0.7% |
| `--intra-in-inter 0` | +1.5% | +1.0% |
| `--bframes 0` | +0.1% | −0.8% |
| `--b-q-offset 12` | +1.2% | +0.4% |
| `--preset quality` | −2.6% | −2.2% |
| `--preset fastest` | +19.6% | −0.2% |
| `--cdef-bits 0` | +2.2% | −0.9% |
| `--cdef-strength 0.75` | +1.5% | −0.7% |
| `--cdef-strength 0.5` | +3.4% | −1.2% |

- CDEF 的强度是按 PSNR 拟合的：PSNR 上它是最值钱的工具，VMAF 上略亏，而且强度越低 VMAF 越好（没有一个两头都赚的强度）。VMAF 奖励锐度，对去掉的振铃不敏感。
- 所以按 VMAF，默认预设在高清片段上和 `fastest` 持平；VMAF 口径的收益来自按率失真量化（约 5%）、帧内块和长期参考（各约 1%）。
- B 帧在高清片段上不赚（PSNR 持平，VMAF 略亏），收益在 CIF 片段上。

## 默认参数

都在 `EncoderConfig`（`encoder.h`）里，命令行选项同名：

| 参数 | 默认 | 作用 |
|---|---|---|
| `key_q_offset` | −30 | 关键帧的 q 相对帧间帧的偏移，最多减去 q 的 1/3 |
| `deblock` | 1.0 | 去块滤波强度的倍数；强度本身由 q 算（`Encoder::filter_levels`） |
| `wide_range` | 16 | 宽范围搜索的半径（该层的采样），最大 24 |
| `spread_passes` | 1 | 向量扩散的轮数 |
| `share_passes` | 3 | 邻块向量复用的轮数 |
| `me_lambda` | 0.35 | 运动决策里向量比特的权重（乘 `ac_q / 8`） |
| `inter_round` | 70 | 帧间量化的舍入偏置（1/256 步长），用在 0 和 1 之间 |
| `inter_round_high` | 96 | 同上，用在两个非零级别之间 |
| `rd_zero` | 0.11 | 一个变换块「全部置零的误差」对「保留的误差 + λ·比特」的 λ（乘步长的平方）；0 关 |
| `tx_select` | 1 | 亮度变换尺寸按代价选；0 固定用最大的，2 固定用最小的 |
| `tx_lambda` | 0.06 | 变换尺寸选择里比特的权重（乘 `ac_q² / 2`） |
| `cdef`、`cdef_bits` | 开，1 | CDEF；帧间帧有 2^`cdef_bits` 组强度，每个超级块选误差最小的一组（第二组是不滤波） |
| `cdef_strength` | 1.0 | CDEF 强度的倍数；强度本身由 q 算（`Encoder::cdef_params`） |
| `refs` | 2 | P 帧的参考数：前一个 anchor，或再加长期参考 |
| `gold_interval`、`gold_q_offset` | 16，−30 | 每隔这么多帧，把一个 P 帧用更低的 q 编出来换掉长期参考；0 表示长期参考一直是关键帧 |
| `ref2_bias` | 2.0 | 一个块换用长期参考至少要省这么多比特 |
| `intra_in_inter` | 1 | 帧间帧里的帧内块 |
| `intra_rounds`、`intra_waves` | 1，2 | 帧内块试几轮、一个超级块一轮里最多几波（见 [architecture.md](architecture.md)） |
| `intra_lambda`、`intra_bias` | 0.06，12 | 帧内块代价里比特的权重，和它的模式信息按多少个半比特算 |
| `intra_gate` | 1.0 | 帧内 SAD（用源图当邻居估的）低于帧间 SAD 的这个倍数才成为候选 |
| `intra_rd` | 0（`max`：3） | 熵编码器按真实比特定帧内块：1 anchor，2 加上被参考的 B 帧，3 全部帧间帧；这些帧像素阶段不做帧内块 |
| `intra_rd_modes`、`intra_rd_lambda` | 3，0.08 | 它试编几个亮度模式，比特的权重（乘量化步长的平方） |
| `intra_rd_prune`、`intra_rd_split`、`intra_rd_min` | 2.0，0，8 | 不再试更小的帧内块：整块帧内的代价超过帧间块的这个倍数、帧内块每 8x8 的比特少于这个数、或已经是这个尺寸 |
| `bframes` | 1 | 连续的 B 帧数，0–3 |
| `b_q_offset` | 30 | B 帧的 q 相对它所在组的偏移 |
| `b_scene_max` | 0.29 | 与前一帧的差别（场景切换检测的那个量）超过它的帧不带 B 帧 |
| `b_compound`、`b_comp_bias` | 开，2.0 | B 帧的块可以用两个参考的平均，至少要省这么多比特 |
| `rd_decide` | 0 | 哪些运动决策比「量化误差 + λ·比特」而不是 SAD：1 块大小，2 向量复用，4 亚像素细化，8 compound（相加）；`max` 是 15 |
| `mode_lambda`、`mode_block_bits` | 0.08，6 | 那个代价里比特的权重（乘 `ac_q² / 2`），和一个块除向量、系数之外按多少比特算 |
| `ref2_search` | 关 | 第二个参考也做一遍完整的运动搜索（否则只试零向量和缩放的向量） |
| `b_share_passes` | 0 | compound 决策之后再做几轮向量复用，候选含邻块的一对向量 |
| `b_pyramid`、`b_mid_q_offset` | 关，12 | 3 个 B 帧时排成金字塔（见「帧结构」）；中间帧的 q 相对组的偏移 |
| `key_rd`、`key_lambda` | 0，0.08 | 关键帧每个块比较 SATD 最好的这么多个亮度模式、每个方块比较整块和四分的「误差 + λ·比特」；0 是只看 SAD |
| `key_tile_cols_log2`、`key_tile_rows_log2` | −1 | 关键帧的 tile 划分：−1 同帧间帧，−2 按画面大小取少量（1080p 是 4x2） |
| `sb_q`、`sb_q_strength`、`sb_q_res_log2` | 关，1.0，2 | 关键帧和 anchor 的每个超级块用自己的 q（见「按超级块定 q」） |
| `lookahead` | 0 | 一帧编码前先多读这么多帧，给 `sb_q` 的分析用 |
| `sb_q_analysis` | 0 | `sb_q` 用哪套分析：0 是 1/8 图和前一帧比，1 是 1/2 分辨率按真实参考结构（见「按超级块定 q」），2 是再给金字塔中间帧定超级块 q；`max` 是 1 |
| `tf`、`tf_strength` | 0，0.35 | 关键帧和 anchor 编码前和前后各 `tf` 帧做运动补偿的时域滤波；强度 1 是 libaom 的滤波强度 |
| `order_hint`、`ref_mvs`、`skip_mode` | 关 | order hint，时域向量预测，skip mode；后两个会打开第一个；`max` 开 `ref_mvs` |
| `tx_types` | 0 | 帧间块亮度变换类型的候选：1 DCT/ADST（4 种），2 加 FLIPADST（9），3 加 IDTX（10），4 全部 16 种，5 除 IDTX 外全部；`max` 是 5 |
| `interp`、`interp_search`、`interp_bias` | 0，0，1.0 | 插值滤波：0–3 固定，−1 每帧选，4 每块选，−2 每帧在两者里选；运动决策用的滤波；块换滤波算多少比特；`max` 是 4、2（SHARP）、8 |
| `hp_mv`、`hp_bias` | 0，0 | q 低于 `hp_mv` 的帧用 1/8 像素向量；1/8 那一步要多省的比特；`max` 是 128、1 |
| `restoration`、`lr_unit`、`lr_uv_shift`、`lr_lambda` | 0，256，0，0.1 | 环路恢复：1 Wiener 和自导都可用，2 只自导，3 只 Wiener；单元边长；色度单元减半；选单元类型时比特的权重；`max` 是 1 |

`inter_round`、`inter_round_high`、`rd_zero`、`me_lambda`、`tx_lambda`、去块和 CDEF 强度公式的系数、`gold_q_offset`、`b_q_offset` 都在 6 片段上按 PSNR 扫过，默认值在最优附近（±1% 以内）。

### 块大小规则

一个方块整块编码还是四分，看两种方式的 SAD 之比：比值高于阈值就整块。阈值按方块尺寸和 ρ = 整块 SAD /（样本数 × 量化步长）查表（`src/enc/block_model.h`，`ik_one_block_is_better`）。表由 `tools/fit_block_model.py` 生成：

1. 对若干片段、若干 q，分别强制 `--min-block N --max-block N`（N = 8、16、32、64），带 `AV1C_DUMP` 编码，得到同一方块两种编法的真实比特和失真。
2. `python tools\fit_block_model.py <dump 目录> --rd 0.4 --out src\enc\block_model.h`（导出文件的命名见脚本开头的说明）。

## 帧结构

- anchor 是关键帧和 P 帧，每个 P 帧参考前一个 anchor 和长期参考。长期参考起初是关键帧，之后每 `gold_interval` 帧由一个低 q 的 P 帧替换：静止的背景从它预测，不再逐帧变差。
- B 帧夹在两个 anchor 之间，不被任何帧参考。它的块在前一个 anchor、后一个 anchor 和两者的平均里选；后一个 anchor 的向量不单独搜索，取前一个的向量按时间距离缩放取反的那个（`ref2_search` 时也单独搜）。
- 金字塔（`b_pyramid`，一组正好 3 个 B 帧）：中间的 B 帧先编，参考两个 anchor，q 是组的 q 加 `b_mid_q_offset`；另外两个 B 帧各参考它和离自己近的那个 anchor，q 加 `b_q_offset`。这样每个 B 帧的参考都只隔 1–2 帧。
- 分组在 `Encoder::plan`：与前一帧差别大（`scene > b_scene_max`）的帧不带 B 帧，因为那里 anchor 间距翻倍的代价超过 B 帧省下的。

调 B 帧时量到的：

- 只让 B 帧的块在两个参考里选一个，比不开 B 帧还差 0.5%；加上 compound 才赚。
- 2 个 B 帧比 1 个多用 4.1% 码率；`b_q_offset` 在 24–36 之间结果持平，0 时多用 5.4%。
- 1080p 上 B 帧的比特 60–70% 花在模式和向量上，系数只占三成；间距 2 的 anchor 比间距 1 的 P 帧贵约 40%。AV1 里压 B 帧模式和向量的工具（时域向量预测、skip mode）要 order hint，都没有做，所以 B 帧在高清内容上只是不亏。

## 码控和关键帧

- `--bitrate K`：平均码率模式。帧间帧的比特数随量化步长按 step^−1.2 变化，系数由内容决定（6 片段上每像素 3–15 比特）；控制器从已编码的帧估计这个系数，按「目标 − 已超支部分 / 两秒」的预算反算步长，每次 q 最多变 8（关键帧之后的第一次估计最多 64）。一组（一个 anchor 和它的 B 帧）定一次 q、合在一起估计系数；B 帧的 q 是组的 q 加 `b_q_offset`，关键帧的 q 跟随帧间帧加 `key_q_offset`，替换长期参考的帧加 `gold_q_offset`。流水模式下定一组的 q 时，前一帧的大小还不知道，用预测值代替。
- 实测（整段平均码率 / 目标）：pedestrian_area 375 帧 3028/3000、810/800；crowd_run 500 帧 8188/8000、30463/30000；foreman 300 帧 321/300。
- 场景切换：每帧缩到 1/8，按 8x8 块比较「前一帧里 ±3 采样内最好匹配的 SAD」与「块内对均值的 SAD」，两者之和的比值超过 1.0 就编成关键帧（`Encoder::scene_change`）。测试片段在场景内最高 0.42，切换处 1.3–3.8。同一个量也用来决定带不带 B 帧。`--scenecut 0` 关闭；`--keyint N` 是关键帧的最大间隔。
- 与前一帧完全相同的帧不编码，直接重复显示前一帧（`--repeat 0` 关）。

## 逐块统计

`AV1C_DUMP=文件` 让编码器把每个帧间块写成一行（要 `--threads 1 --tile-cols-log2 0 --tile-rows-log2 0`，并保留主机重建，即不带 `--no-psnr`），19 列：

`frame r c bl skip mode mv0 mv1 bits_side bits_mv bits_coef tx sad sse px acq d0 d1 stack`

`r c` 是 4x4 单位的位置，`bl` 是块边长的 log2，`mode` 是 13–16（NEAREST、NEAR、GLOBAL、NEW）或 17–24（compound 的 8 种），向量单位 1/8 像素，`sse` 是重建误差，`d0 d1` 是 NEWMV 的向量差，`stack` 是预测向量栈的大小。`--stats` 每帧打印用长期参考、compound 和帧内块的块数，以及模式、向量、系数各占多少比特。

## 差距在哪

`max` 对 SVT-AV1 preset 8 按 PSNR 少用 8.1%，按 VMAF 少用 5.9%（4 个高清片段）；对 preset 6 是 +4.2% 和 +8.9%，对 preset 4 是 +18.1% 和 +23.2%。

- 各片段对 p8（PSNR）：crowd_run 领先最多（1080p −12.9%，720p −17.5%），pedestrian_area 也领先（−9.1%、−7.8%），两个 CIF 片段持平（foreman −2.9%，bus +1.3%）。对 p6：crowd_run 领先（−4.7%、−10.4%），其余落后 8–12%。
- VMAF 的差距比 PSNR 大 2–4 个点（没有 CPU 上的按率失真量化时是 7–10 个点）。SHARP 滤波、恢复滤波各拉回约 3%，按率失真量化拉回约 5%。
- 追 p6、p4 剩下的差距在码流工具上：这里没有矩形块和 4x4 块、OBMC、全局和仿射运动、compound 的其他形式（加权、楔形、帧内帧间混合）、两个以上的参考、双向不同的插值滤波、帧内的边缘滤波和 filter-intra、帧内块的变换再分。
- 帧内部分：用 `max` 的工具全关键帧时和 SVT-AV1 p4 持平，libaom cpu-used 4 还少 7–11%。
- 帧间向量的决策已经接近最优：对 ped 的两个 anchor 离线核对，把每个 NEW 块的向量换成预测向量或在预测向量周围重搜，按真实比特算的代价只能再降 1.2%。按真实比特重做向量决策没有空间。
- 帧间块只能整块保留或整块换成帧内块：帧间块自己的尺寸、参考、是否 compound 仍由像素阶段按估计的比特定。同样工具集、同样 4 帧一组的 libaom（cpu-used 4）在 ped 上比这里少 4–5%（827 对 866 kbps）。
- 帧结构不是差距：SVT-AV1 p8 把组长从 16 改成 4（`hierarchical-levels=2`）码率几乎不变；这里加深金字塔也不赚（见上）。libaom 从 4 帧一组加到 16 帧一组省 13%，这里省 3%：隔 16 帧的 anchor 即使有 `intra_rd` 也比 libaom 的贵（改之前 21.3 kB 对 14.0 kB，同画质全帧内是 17 kB）。
- 默认预设的运动决策看 SAD 加固定的比特偏置（`rd_decide` 0），这一项在 `max` 里值 10.7%，代价是速度。

量过、没有收益、不用再试的：`me_lambda` 0.7 / 1.4，`share_passes` 和 `spread_passes` 加大，`wide_range` 加大，`tx_lambda`，`rd_zero` 加大，块内再做局部搜索，`b_comp_bias` 4，`b_q_offset` 15 / 20 / 45 / 50 / 70，`gold_interval` 8 / 32，长期参考帧和关键帧的 q 偏移，`key_rd` 6，金字塔各层的 q 偏移，2 个 B 帧，B 帧的 λ 乘 2 / 4，anchor 里的 compound（LAST + 长期参考），叶子 B 帧关去块或 CDEF，7 / 15 个 B 帧的深金字塔，skip mode，像素阶段帧内块的 `intra_bias` 0 / −12 / 40、`intra_lambda` 0.03、色度模式跟亮度，按真实比特重选帧间向量。

## 改进清单

按预期收益排序，括号里是依据：

1. 主机上的运动补偿：CPU 能按任意块和向量从参考帧生成预测（要把参考帧连同边框留在主机、亮度 8 抽头和小块色度 4 抽头的滤波、compound 的平均）。它是下面几项的前提：帧间块在 `ird_node` 里合并成更大的块、换成 NEAREST / 跳过、换参考（现在帧间块只能整块保留，同样工具集的 libaom 在 ped 上少 4–5%）；矩形块（分析过：合并两个方块时色度的滤波抽头数会变，预测必须重算；还要矩形的色度变换、向量预测栈按矩形块推广、去块滤波认矩形的边）；4x4 块；OBMC。
2. `max` 的速度：瓶颈是 CPU 上的决策（按超级块并行，受依赖的关键路径限制，约 4 倍封顶），其中帧间块的变换类型和尺寸重选（`inter_tx_rd 2`，每个变换块真量化 9 种类型乘 3 种尺寸）和按率失真量化最重；可以先用便宜的代价筛掉候选。其次是环路恢复的搜索（16 组自导参数全试，`InterCtx::lr_sgr_mask` 可以减）、SHARP 的 8 抽头快路径。
3. 一维类变换类型的按率失真量化：`tb_rdoq` 只做二维类，一维类型的变换块保持像素阶段的系数，`inter_tx_rd` 也只在二维类型里选。
4. 帧内工具：帧内块的变换再分（现在一个块一个变换；8x8 块用 4x4 变换要去块滤波认 4 像素的亮度边）、边缘滤波和上采样（`enable_intra_edge_filter`，像素阶段的帧内块要一起改）、filter-intra。全关键帧时 libaom cpu-used 4 少 7–11%，这几项在帧间内容上的份额小。
5. 环路恢复的参数比特：单元越大越好说明参数太贵，缺「沿用前一个单元的参数」的选择和系数的细调。
6. 同 PSNR 时 VMAF 仍偏低 2–4 个点：候选是量化矩阵、按感知调的 λ 和 q 分配、去块和 CDEF 的强度选择按 VMAF 口径重调。
7. 双向不同的插值滤波；两个以上的参考；compound 的其他形式。
8. 深金字塔：现在不赚，要等远距离 anchor 的成本降下来（第 1 项）。
