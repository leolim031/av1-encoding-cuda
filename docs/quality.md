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
| pedestrian_area 1080p25 | +30.9% | +33.9% | +16.9% | +4.0% |
| crowd_run 1080p50 | +5.0% | +5.7% | −13.3% | −17.1% |
| foreman CIF | +21.4% | +34.7% | +2.4% | −7.1% |
| bus CIF | +5.9% | +14.5% | −11.0% | −17.4% |
| pedestrian_area 720p | +30.4% | +46.7% | +14.1% | +1.1% |
| crowd_run 720p | +4.5% | +7.4% | −17.3% | −21.5% |
| 平均 | +16.3% | +23.8% | −1.4% | −9.7% |

240 帧（两个 1080p 片段）：pedestrian_area 对三者是 +26.8% / +48.9% / +28.1%，crowd_run 是 +3.7% / +8.3% / −14.8%。

全关键帧（foreman CIF，30 帧）：对 SVT-AV1 p10 +8.0%，p8 +22.4%，libaom cpu-used 6 +56.3%。

`--preset max`（压缩优先），同样的口径；后两列是 VMAF：

| 片源 | 对 hevc_nvenc p5 无 B 帧 | 带 B 帧 | 对 SVT-AV1 p10 | 对 SVT-AV1 p8 | VMAF：对 p10 | VMAF：对 p8 |
|---|---|---|---|---|---|---|
| pedestrian_area 1080p25 | −6.3% | −2.2% | −15.0% | +15.3% | +13.1% | +30.9% |
| crowd_run 1080p50 | −5.3% | −5.5% | −22.5% | −1.1% | −2.7% | +18.2% |
| foreman CIF | −4.3% | +6.2% | −19.7% | +10.6% | −4.9% | +24.8% |
| bus CIF | −3.0% | +4.5% | −18.8% | +16.3% | −4.2% | +39.6% |
| pedestrian_area 720p | −6.6% | +5.7% | −18.2% | +10.5% | +0.8% | +21.7% |
| crowd_run 720p | −5.1% | −3.1% | −25.5% | −6.0% | −5.8% | +15.9% |
| 平均 | −5.1% | +0.9% | −19.9% | +7.6% | −0.6% | +25.2% |

`max` 比默认预设少用 18% 码率（PSNR）。对 SVT-AV1 p12 是 −26.5%（VMAF −10.8%），对 p6 是 +22.7%，对 x265 medium 是 −3.4%（VMAF −2.9%）。只算 4 个高清片段时 VMAF 对 p10 是 +1.4%，对 p8 是 +21.7%。

高纹理、码率主要花在残差上的内容（crowd_run、bus）比 SVT-AV1 p10 省 11–17%；大物体快速运动、纹理少的内容（pedestrian_area）差得最多，而且片段越长差得越多。更多参考编码器和 VMAF 口径的数字在 [comparison.md](comparison.md)。

## 预设

`--preset NAME`（`apply_preset`，`encoder.cpp`）设下面这些开关，它后面的选项可以再改。码率差是 6 片段 60 帧的平均（PSNR），速度是 RTX 3090 Ti 上 1080p 的稳态帧率：

| 预设 | 设置 | 对 hevc_nvenc p5 无 B / 带 B | 对 SVT-AV1 p10 / p12 | 1080p |
|---|---|---|---|---|
| `fastest` | `--cdef 0 --refs 1 --bframes 0 --intra-in-inter 0` | +37.1% / +47.4% | +17.8% / +7.8% | 322–348 fps |
| `fast` | `--intra-in-inter 0` | +17.9% / +25.4% | −0.1% / −8.5% | 292–313 fps |
| `balanced`（默认） | 帧内块 1 轮 2 波 | +16.3% / +23.8% | −1.4% / −9.7% | 267–295 fps |
| `quality` | `--intra-rounds 2 --intra-waves 15` | +13.9% / +21.3% | −3.5% / −11.6% | 226–290 fps |
| `max` | 见下面一节 | −5.1% / +0.9% | −19.9% / −26.5% | 64–113 fps |

前四档按速度排，`max` 是压缩优先的一档：比默认预设少用 18% 码率，速度是它的四分之一到一半（码率越高越慢）。

`quality` 在 240 帧的 pedestrian_area 上对 SVT-AV1 p10 是 +20.9%（默认 +28.1%）。按率失真量化在所有预设里都开着（没有速度代价）。

### `max` 预设里各工具值多少

`max` = `quality` 加上 `--cdef-bits 2 --bframes 3 --b-pyramid 1 --intra-rounds 3 --rd-decide 15 --ref2-search 1 --share-passes 4 --b-share-passes 2 --b-scene-max 1e9 --key-rd 3 --sb-q 1 --lookahead 16`，帧间帧不分 tile，关键帧分少量 tile。在它上面关掉一项后多用的码率（6 片段 60 帧，PSNR）：

| 工具 | 选项 | 值 |
|---|---|---|
| 运动决策按代价而不是 SAD | `--rd-decide 0` | 10.7%（ped 23.4%，crowd 5.2%） |
| 第二个参考自己搜一遍 | `--ref2-search 0` | 5.4%（foreman 9.9%） |
| 3 个 B 帧排成金字塔 | `--b-pyramid 0`（3 个平铺的 B 帧） | 4.2% |
| 同上，对 1 个 B 帧 | `--bframes 1` | 1.4%（bus 4.7%，ped −0.9%） |
| compound 之后的成对向量复用 | `--b-share-passes 0` | 2.9% |
| 关键帧按率失真决策 | `--key-rd 0` | 2.5%（ped720 5.1%） |
| 帧间帧不分 tile | `--tile-cols-log2 -1 --tile-rows-log2 -1` | 1.7%（1080p 2.3–4.4%） |
| 按超级块定 q | `--sb-q 0` | 0.8%（ped 2.2%，ped720 2.6%，bus −1.6%）；VMAF 0.9% |
| 以上全部 | `--preset quality` | 20.1% |

不分 tile 是 `max` 在高码率下慢的原因：熵编码只有一个线程。`--preset max --tile-cols-log2 1 --tile-rows-log2 1`（4 个 tile）在 1080p 多用 0.6–0.9% 码率，crowd_run 从 64 fps 到 94 fps；速度数据见 [gpu-performance.md](gpu-performance.md)。

### 按超级块定 q

`sb_q` 给关键帧和 anchor 的每个超级块定自己的 q：后面的帧从它预测得越多，q 越低。

- 分析用场景切换检测的 1/8 图：每帧按 4x4 采样（32x32 像素）的块存「对块内均值的 SAD」（帧内代价）、「前一帧里 ±3 采样内最好匹配的 SAD」（帧间代价）和位移（`Encoder::sb_costs`）。
- 定一个关键帧或 anchor 时，从前瞻队列的最后一帧往回传（`sb_boost`）：每帧当作从它前一帧预测，一个块把「自己的帧内代价 + 别的帧依赖它的量」乘以「预测省掉的比例」（1 − 帧间 / 帧内）交给它匹配到的位置。传到这一帧时，每个超级块得到 log2((自身 + 被依赖) / 自身)，减去全帧平均。
- 量化步长乘 2^(−`sb_q_strength` / 3 × 上面的值)，最多变一倍，再取最近的 q（`sb_quantizers`）。指数 1/3 和 x264 的 mbtree 默认值相同。
- 量到的：强度 0.5、1.5、2 都不如 1；前瞻 8、16、32 帧结果相同；分析块用 8x8 采样时 ped 的收益从 2.7% 降到 2.4%。CIF 片段上只有 30 个超级块，bus 反而多用 1.6%。
- SVT-AV1 p8 关掉同类功能（`aq-mode=0`）多用 6–7% 码率，这里只拿到约 1%：分析太粗（1/8 分辨率、整像素的 SAD、按显示顺序的链而不是真实的参考结构）。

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

`max` 对 SVT-AV1 preset 8 还多用 7.6% 码率（PSNR），按 VMAF 多用 25%；对 preset 6 是 22.7%。

- 集中在 pedestrian_area 这类内容（大物体运动、纹理少）和低码率段：ped 上高码率一端多用 13%，低码率一端多用 36%。crowd_run 上已经持平（1080p −1.1%，720p −6.0%）。
- 低码率时侧信息太多：ped 在 q190 的叶子 B 帧 2.25 kB 里，模式和向量占 1.57 kB（SVT-AV1 同档整帧 1.55 kB），跳过残差的块平均 11 bit。调权重没有用：`mode_lambda`、`me_lambda`、`share_passes`、`mode_block_bits`、`intra_bias`、`b_comp_bias` 在 6 个片段上都是平的。缺的是码流工具（时域向量预测、skip mode、更大的跳过区域）。
- SVT-AV1 p8 上关掉一项后它多用的码率（ped / crowd，PSNR）：按超级块定 q 7.5% / 5.9%，CDEF 5.2% / 3.3%，时域滤波 2.7% / 0.8%，环路恢复滤波 1.1% / 0.8%，多层 B 帧换成低延迟 31% / 32%。这里按超级块定 q 只拿到约 1%，时域滤波和恢复滤波没有。
- VMAF 特有的差距约 6–7%（同 PSNR 时 VMAF 低 1.2 左右）；其余来自低码率段，VMAF 的码率差更看重那一段。crowd_run 上 SVT-AV1 的恢复滤波值 6% 的 VMAF 码率。
- 默认预设的运动决策看 SAD 加固定的比特偏置（`rd_decide` 0），这一项在 `max` 里值 10.7%，代价是速度。
- 向量在源图上的预测误差（MSE 17.6）比同样块划分的全搜索（11.8）大：物体轮廓和快速运动的小区域仍有找错的。NEWMV 的向量差多在 2–8 像素，来自大物体的缩放运动，不是噪声，加大 `me_lambda` 只会更差。

量过、没有收益、不用再试的：`me_lambda` 0.7 / 1.4，`share_passes` 和 `spread_passes` 加大，`wide_range` 加大，`tx_lambda`，`rd_zero` 加大，块内再做局部搜索，`b_comp_bias` 4，`b_q_offset` 15 / 20 / 45，`gold_interval` 8 / 32，长期参考帧和关键帧的 q 偏移，`key_rd` 6，金字塔各层的 q 偏移，2 个 B 帧。libaom 砍到同样的工具集后仍比 SVT-AV1 p8 强得多，不能拿来估 p8 的差距。

## 改进清单

按预期收益排序，括号里是依据：

1. 时域向量预测和 skip mode（要先在码流里启用 order hint；低码率时叶子 B 帧 70% 的比特是模式和向量）。
2. 把按超级块定 q 的分析做细：1/2 分辨率、按真实的参考结构传播、放到 GPU 上（SVT-AV1 上值 6–7%，现在约 1%）。
3. 环路恢复滤波（PSNR 约 1%，crowd_run 的 VMAF 6%）和关键帧、anchor 的时域滤波（1–3%）。
4. 4 层以上的 B 帧金字塔，组长 8 或 16（SVT-AV1 的多层结构对低延迟值 31%；这里 3 层对 1 个 B 帧只值 1.4%，要先有第 1 项）。
5. 帧内块的方向模式和独立的色度模式（现在只有 7 种不需要边缘滤波的亮度模式）；SHARP / SMOOTH 插值滤波按帧选；1/8 像素向量；4x4 块和矩形块。
6. `max` 的速度：帧间帧只有一个 tile，熵编码是单线程的瓶颈。按率失真的决策搬到 GPU 后，tile 可以分回去而不丢太多（分 tile 多用 1.7%）。
