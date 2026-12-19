# 压缩效率

## 测法

`python tests\bdsuite.py --refs hevc_nvenc_p,svt10`

- 6 个片段各 60 帧：`ped`（pedestrian_area 1080p25）、`crowd`（crowd_run 1080p50）、`foreman`、`bus`（CIF）、`ped720`、`crowd720`（前两个缩到 720p）。每个编码器 6 个质量点，解码后算亮度 PSNR，输出 BD-rate：同样 PSNR 下 av1cuda 比参考多用多少码率，越低越好。
- 用系统 Python（`.venv` 没有 numpy），在没执行过 `scripts\env.ps1` 的 shell 里跑。
- 参考：`hevc_nvenc_p`（本卡 hevc_nvenc p5 constqp，`-bf 0`，和我们一样只有 P 帧，当作 RTX 40 硬件 AV1 的替身）、`hevc_nvenc`（同上，默认带 B 帧）、`svt10`（SVT-AV1 preset 10，随机访问结构）。
- 调参：`"--ours=--wide-range 24"` 传额外选项，`--label NAME` 把结果存下来，`--base NAME` 和存下的结果比，`--clips ped,foreman` 只跑一部分，`--points` 打印各质量点的码率和 PSNR。参考编码器的曲线缓存在 `work/bdsuite/curves.json`，删掉会重跑。
- 并行跑编码时偶尔有一个点没有结果行（原因未查明），脚本会报错，重跑即可。
- 单个片段、更多参考（`svt12`、`svt8`、`aom6`，`--intra` 全关键帧）用 `tests\bdrate.py <clip.y4m> --frames 60 --refs svt10 "--ours=--gpu --no-psnr"`。

## 当前结果

60 帧，亮度 PSNR，正数表示 av1cuda 多用的码率：

| 片源 | 对 hevc_nvenc p5 无 B 帧 | 对 hevc_nvenc p5 带 B 帧 | 对 SVT-AV1 p10 |
|---|---|---|---|
| pedestrian_area 1080p25 | +76.9% | +82.1% | +60.7% |
| crowd_run 1080p50 | +14.7% | +17.4% | −4.2% |
| foreman CIF | +47.0% | +63.4% | +24.5% |
| bus CIF | +19.3% | +29.0% | +0.3% |
| pedestrian_area 720p | +64.6% | +84.3% | +43.9% |
| crowd_run 720p | +17.1% | +22.2% | −6.3% |
| 平均 | +40.0% | +49.7% | +19.8% |

全关键帧（foreman CIF，30 帧）：对 SVT-AV1 p10 +11.3%，p8 +27.8%，libaom cpu-used 6 +63.4%。

高纹理、码率主要花在残差上的内容（crowd_run、bus）已经和 SVT-AV1 p10 持平或略好；大物体快速运动、纹理少的内容（pedestrian_area）差得最多。

## 各工具值多少

在 6 片段上测的平均码率变化（关掉或减弱这一项后多用的码率）：

| 工具 | 选项 | 值 |
|---|---|---|
| 去块滤波 | `--deblock 0` 关 | 约 16% |
| 块大小规则（见下） | — | 3.4% |
| CDF 跨帧继承 | `--cdf-update 0` 关 | 约 3% |
| 关键帧用更低的 q | `--key-q-offset 0` | 2.1% |
| 宽范围搜索 | `--wide-range 0` 关 | 1.4%（ped 5%） |
| 向量扩散 | `--spread-passes 0` 关 | 0.9% |
| 向量复用 3 轮 | `--share-passes 2` | 0.6% |
| 不分 tile | `--tile-cols-log2 0 --tile-rows-log2 0` | 1080p 分 32 个 tile 多用约 1.4%（ped 4%） |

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
| `inter_round` | 43 | 帧间量化的舍入偏置（1/256 步长） |
| `tx_select` | 1 | 亮度变换尺寸按代价选；0 固定用最大的，2 固定用最小的 |
| `tx_lambda` | 0.06 | 变换尺寸选择里比特的权重（乘 `ac_q² / 2`） |

`inter_round`、`me_lambda`、`tx_lambda` 和去块强度公式的系数在 6 片段上扫过，默认值在最优附近（±1% 以内），不用再扫。

### 块大小规则

一个方块整块编码还是四分，看两种方式的 SAD 之比：比值高于阈值就整块。阈值按方块尺寸和 ρ = 整块 SAD /（样本数 × 量化步长）查表（`src/enc/block_model.h`，`ik_one_block_is_better`）。表由 `tools/fit_block_model.py` 生成：

1. 对若干片段、若干 q，分别强制 `--min-block N --max-block N`（N = 8、16、32、64），带 `AV1C_DUMP` 编码，得到同一方块两种编法的真实比特和失真。
2. `python tools\fit_block_model.py <dump 目录> --rd 0.4 --out src\enc\block_model.h`（导出文件的命名见脚本开头的说明）。

## 码控和关键帧

- `--bitrate K`：平均码率模式。帧间帧的比特数随量化步长按 step^−1.2 变化，系数由内容决定（6 片段上每像素 3–15 比特）；控制器从已编码的帧估计这个系数，按「目标 − 已超支部分 / 两秒」的预算反算步长，每帧 q 最多变 8（关键帧之后的第一次估计最多 64）。关键帧的 q 跟随帧间帧加 `key_q_offset`。流水模式下定一帧的 q 时，前一帧的大小还不知道，用预测值代替。
- 实测（整段平均码率 / 目标）：pedestrian_area 375 帧 3007/3000、802/800；crowd_run 500 帧 8027/8000、30086/30000；foreman 300 帧 309/300；120 帧里有两次切换的片段 4158/4000。
- 场景切换：每帧缩到 1/8，按 8x8 块比较「前一帧里 ±3 采样内最好匹配的 SAD」与「块内对均值的 SAD」，两者之和的比值超过 1.0 就编成关键帧（`Encoder::scene_change`）。测试片段在场景内最高 0.42，切换处 1.3–3.8。`--scenecut 0` 关闭；`--keyint N` 是关键帧的最大间隔。

## 逐块统计

`AV1C_DUMP=文件` 让编码器把每个帧间块写成一行（要 `--threads 1 --tile-cols-log2 0 --tile-rows-log2 0`，并保留主机重建，即不带 `--no-psnr`），19 列：

`frame r c bl skip mode mv0 mv1 bits_side bits_mv bits_coef tx sad sse px acq d0 d1 stack`

`r c` 是 4x4 单位的位置，`bl` 是块边长的 log2，`mode` 是 13–16（NEAREST、NEAR、GLOBAL、NEW），向量单位 1/8 像素，`sse` 是重建误差，`d0 d1` 是 NEWMV 的向量差，`stack` 是预测向量栈的大小。

## 差距在哪

在 pedestrian_area 上对照 libaom（低延迟、工具集限制到和我们接近）和 x264 的逐项开关得到的结论：

- 量化步长大时系数几乎都落在死区，帧的质量等于运动补偿的质量。同 q、同码率下 libaom 的 P 帧高约 2.5 dB：它有 3 个参考帧（其中一个是高质量的关键帧）、帧间帧里的帧内块、按率失真做的模式决策。x264 上关掉率失真模式决策多用 20% 码率。
- 我们的向量在源图上的预测误差（MSE 17.6）比同样块划分的全搜索（11.8）大：物体轮廓和快速运动的小区域仍有找错的；全搜索在这些块上也留下很大的误差，说明还需要帧内块。
- 运动向量和模式的比特占一帧的 30–46%。NEWMV 的向量差多在 2–8 像素，来自大物体的缩放运动，不是噪声，加大 `me_lambda` 只会更差。
- libaom 开 CDEF 多 0.27 dB（约 7% 码率）；关 trellis 只差 1.6%。

## 改进清单

按预期收益排序，括号里是依据：

1. 帧间帧里的帧内块（遮挡和新出现的内容；像素阶段要分两趟，去块要等帧内块重建完）。
2. 第二个参考帧：高质量的关键帧当长期参考（静止背景不再逐帧变差；向量预测要处理多参考）。
3. CDEF（libaom 上约 7%；帧级固定强度不需要每块的语法）。
4. 按率失真决定跳过残差、NEWMV 还是邻块向量（x264 上约 20%，含帧内块和块划分的部分）。
5. SHARP / SMOOTH 插值滤波按帧选；1/8 像素向量。
6. 4x4 块和矩形块、B 帧。
