# 架构

## 码流范围

- 8-bit 4:2:0，方形块 64/32/16/8（`rect` 时帧间块还有 2:1 和 1:2 的：64x32 到 16x8），IVF 容器。`reduced_tx_set` 默认 1，开了变换类型（`tx_types`）的流是 0。
- 关键帧：全部帧内块，方向和非方向预测模式，按模式选 DCT/ADST。`intra_tx_search` 时 16x16 及以下的亮度变换块在 DCT/ADST 的四种组合里试编后选；`cfl` 时 32x32 及以下的块的色度可以由亮度的重建预测（`UV_CFL_PRED`，色度变换是 DCT）。
- 帧间帧的块：
  - 帧间块：1/4 像素向量（`hp_mv` 时 q 低于它的帧用 1/8 像素，`allow_high_precision_mv`），`TX_MODE_SELECT`（亮度变换尺寸每块统一，从块尺寸、它的 1/2、1/4 里选，最小 8x8），色度变换 = 块的一半。
  - 插值滤波（`interp`）：默认全用 EIGHTTAP；0–3 是整流固定一种（EIGHTTAP、SMOOTH、SHARP、BILINEAR），−1 每帧选一种，4 每块自己选（`is_filter_switchable`，`enable_dual_filter` 仍是 0），−2 每帧在这两者里选。
  - 变换类型（`tx_types`）：默认只用 DCT_DCT；打开后帧间块的每个亮度变换块按代价选类型（8x8 是 16 种的集合，16x16 是 12 种，32x32 只有 DCT 和 IDTX），色度跟块原点那个亮度变换块；一维类型（V_*、H_*）用自己的扫描顺序和上下文。
  - 帧内块：尺寸沿用运动搜索给的块，一个与块同大的亮度变换块；亮度模式 7 种（DC、V、H、PAETH、三种 SMOOTH），都只读上一行、左一列和角上的样本。
  - 只有 CPU 上重决策的帧（`inter_rd`，见下）才有的：2:1 / 1:2 的矩形帧间块（`PARTITION_HORZ`、`PARTITION_VERT`；亮度一个矩形变换或两个方的，色度一个矩形变换）、OBMC（`motion_mode`，`is_motion_mode_switchable`）、带遮罩的 compound（`enable_masked_compound`：按两个预测之差定权重的 `COMPOUND_DIFFWTD` 和 16 种形状的楔形 `COMPOUND_WEDGE`）。
  - CPU 编的帧内块（关键帧和 `intra_rd` 的帧）还可以用 filter-intra（`filter_intra`，`enable_filter_intra`：32x32 及以下的亮度块用 5 种递归滤波之一预测）和边缘滤波（`intra_edge`，`enable_intra_edge_filter`：方向模式读的上边和左边先滤波，小块再上采样；开它时像素阶段不出帧内块）。
- 参考帧：两个名字，LAST_FRAME 和 GOLDEN_FRAME。P 帧里 LAST 是前一个 anchor，GOLDEN 是长期参考（关键帧，之后每 `gold_interval` 帧换成一个低 q 的 P 帧）。B 帧里 LAST 是它前面的 anchor，GOLDEN 是它后面的 anchor，块可以用其中一个或两者的平均（compound，`reference_select=1`，参考对是 LAST+GOLDEN 的单向组合，`COMPOUND_AVERAGE`）。
- B 帧金字塔（`b_pyramid`，一组 3 个以上 B 帧时，`bframes` 最多 15）：两个 anchor 之间的一段递归对半，中间那帧先编、隐藏，参考这一段两头的帧；再编它前面的一半、后面的一半。3 个 B 帧是两层，7 个是三层，15 个是四层。
- 帧类型：关键帧、P 帧（anchor）、B 帧（只有金字塔里不在最底层的帧被别的帧参考）。有 B 帧时它后面的 anchor 先编成隐藏帧（`show_frame=0`），B 帧显示完再用 `show_existing_frame` 显示。与前一帧完全相同的输入帧也用 `show_existing_frame`，不编码。
- 解码器槽位：anchor 在 0 和 2 之间轮换（不开 B 帧时固定用 0），1 是长期参考，3 是最近的 B 帧，4、5、6 是金字塔第 1、2、3 层的中间帧。
- 帧间帧从「上一个编码的帧」结束时的 CDF 开始（`primary_ref_frame` 指向它所在槽位的名字：LAST、GOLDEN，或专门指过去的 LAST2），每帧结束时取最大的那个 tile 的 CDF；关键帧用默认 CDF。
- 量化：每帧一个 q。`sb_q` 打开时关键帧和 anchor 的每个超级块有自己的 q（`delta_q_present`，与帧的 q 相差 2^`sb_q_res` 的整数倍；每个超级块的第一个块在 skip 标志和 CDEF 组之后写与前一个超级块的差，整个超级块是一个跳过块时不写）；去块和 CDEF 的强度仍按帧的 q。
- 环路滤波：去块（每帧四个强度，sharpness 0，不用 delta；强度由 q 算，`lf_search` 时 CPU 决策的帧在主机上把默认强度的 9 个倍率各滤一遍，取与源图误差最小的：亮度两个方向共用一个，U、V 各一个）、CDEF（关键帧一组强度，帧间帧 2^`cdef_bits` 组，每个超级块选一组）和环路恢复（`restoration`，在 CDEF 之后：每个平面的每个单元选不滤、Wiener 或自导滤波，单元 64/128/256，参数对每个 tile 里的前一个单元做差分编码）。
- order hint（`order_hint`）：8 位，从最近的关键帧数起。它是下面两项的前提，打开其中一项就会打开它。
  - 时域向量预测（`ref_mvs`，`use_ref_frame_mvs`）：参考帧保存的向量沿运动投影到当前帧（规范 7.9 的 motion field），作为块的向量预测候选。B 帧里 BWDREF、ALTREF2 指向后面的 anchor（和 GOLDEN 同一个槽），LAST2 指向上一个编码的帧。
  - skip mode（`skip_mode`）：B 帧里两个参考的向量都等于预测栈的第一项、又没有残差的 compound 块只写一个符号；逐块选滤波的帧里这种块必须是 EIGHTTAP。
- 没有用的：全局运动和仿射运动、双向不同的插值滤波、4x4 块和 4:1 的块、帧内帧间混合、按距离加权的 compound、两个以上的参考、调色板、分段、帧内块的变换再分。
- 输入输出：y4m 进、IVF 出，`-i -`、`-o -` 走标准输入输出；`--nvdec` 时输入是 H.264 / HEVC 的 Annex B 流。

## 帧流程

`Encoder`（`encoder.h`）的接口：`encode(frame)` 交一帧，`next(tu, &stats)` 循环取已经完成的 temporal unit（按显示顺序），结束时循环调 `flush()` 直到它返回 false。一次 `encode` 可能交不出任何东西（B 帧在等后面的 anchor，或流水模式落后一帧），也可能交出几个。`recon()` 是最近一次 `next` 那一帧的重建。

内部是一个小调度器（`encoder.cpp` 的 `// ---- the references` 一节）：

| 步骤 | 函数 | 做什么 |
|---|---|---|
| 入队 | `accept` | 场景切换检测、定关键帧、识别重复帧；帧的样本拷进自己的缓冲（`keep_source`），因为它可能晚几帧才编；帧进前瞻队列 `ahead_`。`sb_q` 时同一次 1/8 图比较还留下每个 32x32 区域的帧内、帧间代价和位移（`sb_costs`）；`sb_q_analysis` 或 `tf` 打开时改由 `Lookahead`（`lookahead.h`）留下 1/2、1/4、1/8 的亮度图和每个 16x16 块的帧内代价，NVDEC 的帧这时要拷回主机 |
| 分组 | `plan` | 一帧在前瞻队列里等到后面来了 `lookahead` 帧（或这么多次调用）才进 `look_`。一组 = 一个 anchor + 它前面最多 `bframes` 个 B 帧。遇到关键帧、冲刷，或组里有帧与前一帧差得太多（`scene > b_scene_max`）时提前收组。`sb_q` 时给关键帧和 anchor 算每个超级块被后面的帧依赖多少（`sb_boost`，或 `sb_q_analysis` 时的 `la_boost`）；`tf` 时给它们配好要一起做时域滤波的邻帧（`tf_near`） |
| 编码 | `run_job` | 每次调用跑一个 job，按编码顺序：anchor（有 B 帧时隐藏）→ 各 B 帧（金字塔时中间帧在前）。定 q 和各超级块的 q（`sb_quantizers`）、给参考和输出图片编号、调像素阶段 |
| 收尾 | `finish_frame`、`settle` | 熵编码，把 OBU 拼成 temporal unit 放进 `ready_`；隐藏 anchor 的字节并进第一个 B 帧的 temporal unit，最后一个 B 帧之后加 `show_existing_frame` |

关键帧在 CPU 上按 tile 多线程编码：`TileEncoder`（`encoder.cpp`）一遍做完预测、变换、量化、重建和熵编码，所有 tile 完成后再对整帧做去块和 CDEF。`key_rd > 0` 时每个超级块编两遍：第一遍符号编码器只计比特不输出（`SymbolEncoder::set_dry`），对每个方块比较「整块」和「四分」、对每个块比较 SATD 最好的 `key_rd` 个亮度模式的「误差 + λ·比特」（`rd_partition`、`rd_block`，试完用 `key_state` 恢复现场）；第二遍照决定的结果正式编。关键帧可以用自己的 tile 划分（`key_tile_cols_log2`、`key_tile_rows_log2`）。

CPU 上编的变换块（关键帧，和下面 `intra_rd` 的帧内块）量化时按率失真选每个系数的值（`intra_rdoq`，`TileEncoder::tb_rdoq`，所有预设都开）：先取离系数最近的值，再从最后一个系数往前，对每个系数比较「原值」「减 1」和「块在这里结束」的「误差 + λ·比特」，比特用 tile 当前 CDF 的真实代价；最后比较整块没有系数。一维类的变换类型（V_*、H_*）用自己的扫描和上下文，同样处理。后面的系数收益远大于代价之后，块不会再提前结束，剩下的只看落在量化区间最低四分之一的系数（其余的减 1 一定亏）。

CPU 路径里的变换（全部 16 种类型，方形和 2:1 矩形）、量化、反量化、帧内预测、4x4 SATD、整块的帧间预测有 AVX2 / SSE2 版本（`src/av1/txfm_avx2.h`、`src/av1/intra_avx2.h`、`src/av1/inter_avx2.h`；一维变换核由 `tools/gen_txfm.py` 和标量版从同一份描述生成），运行时检测 CPU 支持，输出与标量版逐位相同，`--simd 0` 关掉。

帧间帧分三段：

| 段 | 做什么 | 在哪 |
|---|---|---|
| A 运动决策 | 金字塔整像素搜索（含宽范围搜索、向量扩散）→ 块大小决策（同时决定用哪个参考）→ 亚像素细化 → 邻块向量复用 →（B 帧）compound 决策 →（`comp_share`）成对向量复用 | 像素阶段 |
| B 残差和滤波 | （选滤波的帧）插值滤波选择 → 预测 → 亮度变换尺寸选择 →（`tx_types`）变换类型选择 → 变换、量化、反变换、重建 → 帧内块 → 去块 → CDEF →（`restoration`）环路恢复的搜索和滤波 | 像素阶段 |
| C 熵编码 | 读 `InterData`，按 tile 并行写码流 | CPU，`TileEncoder` |

A、B 合称像素阶段，接口是 `InterStage`（`inter_cpu.h`）：`make_inter_cpu` 是 CPU 实现，`make_inter_gpu` 是 CUDA 实现，两者输出逐位相同。图片由编码器点名：`InterParams` 的 `pic_ref`、`pic_ref2`、`pic_out` 是 0–6 的编号（`INTER_PICS` 张），像素阶段在自己的内存里按编号保存重建。输出是 `InterData`（`common.h`）：每个 8x8 单元的块尺寸 `blk`、向量 `mv`、参考 `ref`（0、1，或 2 = 两者平均，这时 `mv2` 是指向参考 1 的向量）、亮度变换尺寸 `tx`、帧内模式 `intra`，按平面布局存放的量化系数 `coef`，每个变换块的 `eob`，每个块的亮度 SAD `sad`，每个超级块的 CDEF 组 `cdef_idx` 和（`sb_q` 时）量化索引 `sb_q`。主机重决策后才有内容的：`part`（方块切成上下或左右两个块）、`obmc`、`mask`（compound 的遮罩种类和楔形号）、`filt`（块的插值滤波），和交回像素阶段给环路滤波用的图 `lf_tx`、`lf_ctx`（每个单元的变换宽高和块宽高）、`cdef_skip`、`mf_ref`、`mf_mv`。系数缓冲里变换块以外的位置是旧帧残留，没有意义。

## 像素阶段的写法（`inter_kernels.h`）

- 每个函数都是 `AV1C_HD`（主机和设备共用），处理一个元素：一个金字塔采样点、一个搜索块、一个合并节点、一个 8x8 单元、变换的一行或一列。它只写属于这个元素的数据，所以一步里的元素可以任意顺序、任意并行地执行。
- 代价全部用整数算，CPU 和 GPU 因此逐位一致。
- 需要跨元素汇总的量拆成两步：先每个 8x8 单元算自己的一份（放 `psad`），再每个块或节点把它覆盖的单元加起来做决定。变换同理：列一遍、行一遍，每行的代价项和 eob 先存在中间平面的行首，再由每块一个元素汇总。
- 一帧的步骤表只有一份：文件末尾的 `ik_frame(c, share_passes, decide, run)`。驱动提供 `run(step, w, h)`（对 w×h 个元素执行一步）、`run.group(threads, cx, cy, parts...)`（几步合成一次启动：一个线程块负责一个超级块或一个搜索块，依次做完各步里属于它的元素，前提是这些步骤不读别的超级块在同一组里写的东西）、`run.copy`、`run.phase(i)`。加一步 = 写函数、用 `IK_STEP` 包成结构体、在 `ik_frame` 里加一行或并进一组。
- 两个子文件由 `inter_kernels.h` 包含，规则相同：`cdef_kernels.h`（CDEF）、`intra_kernels.h`（帧间帧里的帧内块）。
- 样本按 8 字节整字读写（`ik_run`、`ik_put`），SAD 用整字算（`ik_sad8`）。设备上 `ik_run` 读的是对齐的字，所以设备缓冲区的大小要向上取整到 8 字节（`InterGpu::alloc` 已经这样做）。
- 预测滤波只算中间 6 个抽头：编码器用到的两组滤波器（EIGHTTAP 和它的 4 抽头版本）首尾抽头全是 0。
- 亚像素候选的 SAD（`ik_unit_sad`、`ik_refine_piece`）按列算：参考行按整字读进寄存器，一列的水平滤波结果和 8 个预测样本都不经过内存里的数组。循环次数固定的循环标 `IK_UNROLL`，展开后小数组才留在寄存器里；下标不能依赖运行时的值。
- 去块滤波写在 `src/av1/loopfilter.h`（`lf_unit`：一个 8x8 单元左边或上边的边，三个平面），关键帧（CPU）和帧间帧（像素阶段）共用。CDEF 同样共用 `cdef_kernels.h` 的函数。

### 步骤

0. 运动场（`ref_mvs`，`ik_mf_*`）：清空 → 每个来源帧（最多 3 个）把它保存的向量投影到当前帧（`ik_mf_project`，多个向量落到同一个单元时用原子取最大定胜负，键里带来源的序号和单元号，结果与执行顺序无关）→ `ik_mf_resolve` 换算成指向参考 0 和参考 1 的向量，写进 `InterData::mf`。帧的最后 `ik_mf_save` 保存自己的向量给后面的帧。哪些帧投影、顺序和各个比例因子由 `Encoder::plan_motion_field` 在 CPU 上算好。
1. 金字塔：每层是下一层 2x2 平均。宽度 ≤ 640 用 3 层，≤ 1920 用 4 层，更大用 5 层。
2. 整像素搜索（参考 0；`search2` 时参考 1 也照样搜一遍，结果在 `lv2mv`）：
   - 顶层对 ±`top_range`（默认 8，最大 24）内的每个向量算代价再取最小。
   - 顶层的下一层做宽范围搜索：以上层同位块的向量为中心，试 ±`wide_range` 内的每个向量，为 8x8 块和它的四个 4x4 象限各留一个最好的。元素是「块 × 窗口的一行」，结果先存 `widecost`，再由每块一个元素取最小。
   - 再往下每层的每个 8x8 块先在上层同位块、它的四个邻块的向量和零向量里取最好的（宽范围搜索的下一层多一个候选：自己对应的那个象限的向量 `qmv`），再搜它周围 ±2。
   - 向量扩散（`spread_passes` 轮，最底层）：每块试自己和周围 20 个块（距离 1、2、4、8）的向量，再试最好那个周围 8 个；代价 = SAD + 与四邻块里最接近的向量之差的比特。
3. 块大小决策：自底向上，每个 16/32/64 方块试四个子块的向量和对应金字塔层的向量，再试最好那个周围 8 个；整块还是四分由两者 SAD 之比查表决定（`block_model.h`，见 [quality.md](quality.md)）。有两个参考时，最底层先让每个单元试参考 1（`ik_merge0_ref2`）：零向量、「参考 0 的向量按时间距离缩放」（`ref2_scale / ref2_den`，B 帧里参考 1 在后面，比值为负）和（`search2` 时）它自己搜到的向量，比参考 0 省出 `ref2_bias` 才换。
   - 按代价决策（`rd_decide` 的各位：1 块大小，2 向量复用，4 亚像素细化，8 compound）：对应的步骤不比 SAD，比 `ik_unit_cost`：每个 8x8 单元的预测残差做 8x8 DCT、照正式量化的舍入取级别，代价 = 量化误差 + `mode_lambda`·估计比特；块大小决策里整块再加 `mode_block_bits`，四分的每个象限加它的向量与整块向量之差的比特。
4. 亚像素细化：1/2 像素一步、1/4 像素一步，每步试周围 8 个向量，按 SAD 取最好。帧用 1/8 像素向量时（`c.hp`）再多一步，1/8 的候选要多省 `hp_bias` 比特才采用。
5. 向量复用：`share_passes` 轮，每个块试它上边和左边 6 个单元的向量、零向量和（有运动场时）运动场在块内 3 个位置的向量，采用邻块向量更省就换。第 2 轮起，上一轮里自己和邻居的向量都没变的块直接跳过。compound 决策之后还可以再跑 `comp_share` 轮，这时候选是邻块的整套预测（参考、向量，compound 邻块的一对向量）。
   - `leaf_light` 时，没有帧引用的 B 帧（金字塔里一半的帧）只做 1 轮，亚像素细化也改回按 SAD：这些帧的决策不影响别的帧。
6. compound 决策（只在 B 帧，`c.comp`）：每个块把自己的向量当作指向所选参考的，另一个参考的向量取它按时间距离缩放取反的那个（`ik_comp_partner`），算两个预测平均后的 SAD（`ik_predict_piece16` 保留 16 倍精度，`ik_comp_mean` 按规范舍入）；比单参考省出 `comp_bias` 就变成 compound 块。
7. 插值滤波选择（`interp_kernels.h`，只在帧自己选滤波时）：每个单元算四种滤波下预测的代价（`ik_unit_cost`）→ 每个块在 EIGHTTAP / SMOOTH / SHARP 里选（用搜索时的那种算半个比特，换一种算 `interp_bias` 比特；向量是整像素的块不选）→ 按超级块求和 → 一个元素定帧的滤波（某一种，或逐块）。运动决策全程用 `c.filt` 这一种滤波（`interp_search`）；SHARP 的首尾抽头不为 0，走通用的 8 抽头路径，没有按列的快路径。
8. 预测，写进重建平面。
9. 亮度变换尺寸选择：每个候选尺寸做正变换，按「量化误差 + λ·估计比特」取最小。
   - 变换类型选择（`txtype_kernels.h`，`tx_types` 时）：选定的尺寸上，候选用到的每种列变换（DCT、ADST、FLIPADST、IDTX）各做一遍列变换 → 每行对每个候选做行变换并算代价 → 每个变换块取「各行之和 + λ·类型符号的比特」最小的（平手取 DCT_DCT）→ 用选中的类型重做行变换。类型写在 `InterData::txt`。量化找 eob 时用该类型的扫描顺序。内核代码不读函数内的 static 表（CUDA 12.8 会把这种读法和运行时的变换尺寸一起编错），一维类型打包在 `InterCtx::txt_kinds` 里。
10. 亮度、色度：量化、反变换、加回预测。超级块有自己的 q 时（`InterCtx::sbq`，每个超级块的 DC 步长、AC 步长和 λ 的倍数），量化步长和所有按步长平方定的 λ 都按单元所在的超级块取（`ik_q`、`ik_lam`）；运动搜索的 λ、去块和 CDEF 仍按帧的 q。量化的舍入分两档（0 和 1 之间用 `inter_round`，更高的级别之间用 `inter_round_high`）；`rd_zero > 0` 时每个变换块再比较「全部置零的误差」和「保留的误差 + λ·比特」，置零更省就清空。 量化里的除法（`ik_div`）是乘步长的浮点倒数再修正一步，结果和整数除法相同（被除数小于 2^24）：显卡上整数除法比它慢得多。
11. 帧间帧里的帧内块（`ik_intra_frame`，见下）。
12. 去块滤波：先定每个单元在滤波器眼里的变换尺寸（没有残差的块只滤外轮廓），再全部竖边、全部横边各一步。同一步里各单元互不影响。
13. CDEF：从去块后的帧读，写到另一组平面。每个超级块对每组强度各滤一遍、算与源的误差，取最小的那组；帧的输出是每个超级块选中那组的结果。
14. 环路恢复（`lr_kernels.h`，`restoration` 时）：元素还是一个 8x8 亮度单元加它的色度；条带边界和单元边界不会切开元素。搜索：每个元素为 16 组自导滤波参数和 Wiener 的水平抽头累加最小二乘统计 → 按恢复单元求和、求解（Wiener 再交替解竖直、水平各一遍）→ 每个元素量出不滤、Wiener、自导三种的真实误差 → 每个平面一个元素按编码顺序走一遍单元，用「误差 + λ·比特」定每个单元的类型和平面的类型。拟合用双精度，但只通过 `lr_mul/add/sub/div`（设备上是不带 FMA 的 `__dmul_rn` 等），所以 CPU 和 GPU 结果相同。然后滤波写进最终的重建。关键帧在 CPU 上：tile 先把符号录下来（`SymbolEncoder::start_recording`），去块和 CDEF 之后跑同一套搜索，再把单元的符号插进去重放（`TileEncoder::lr_replay`）。

各步的参数和默认值见 [quality.md](quality.md)。

### 帧间帧里的帧内块

帧内块要读它上边和左边已经重建好的样本，所以不能像帧间块那样全帧一步做完：

- 先把所有块按帧间块编完（步骤 7–9）。
- 每个块用源图当邻居估一遍各帧内模式的 SAD；比帧间 SAD 好到一定程度（`intra_gate`）才成为候选。
- 候选按波次试：一个候选上边和左边没有别的候选时是第 1 波，否则排在它们之后。一个超级块的各波在同一次内核启动里依次跑（`run.waves`）。真的预测（从重建读）、变换、量化，代价（误差 + λ·比特）比原来的帧间块低才替换。
- 候选要读别的超级块的样本时，得等那个超级块定下来，所以整个过程跑 `intra_rounds` 轮；最后一轮还在等的候选保持帧间块。
- `intra_rounds` × `intra_waves` 决定花多少时间：默认 1 轮 2 波，全开配置是 3 轮 15 波。

### 熵编码器按真实比特定帧内块（`intra_rd`）

`intra_rd` 打开的帧（1：anchor，2：加上被别的帧参考的 B 帧，3：全部帧间帧）不走上面那套，帧内块由 CPU 上的 `TileEncoder` 决定，编法和关键帧一样（全部帧内模式、自己的块尺寸、SATD 排序后试编）：

1. 像素阶段不做帧内块（`InterParams::intra = 0`），并在环路滤波之前停下（`InterParams::hold`，`ik_frame` 的 `hold`）：`finish()` 之后主机拿到 `InterData` 和滤波前的重建。
2. 决策（`write_frame`）：超级块是调度单位（`ird_decide_start`、`ird_decide_sb`）。一个超级块在它左边和右上的超级块做完后进就绪队列（它要读上边和右上的重建、块信息和系数上下文），线程从互斥锁保护的队列里领，每个线程用自己的只计比特的 `TileEncoder` 副本；左边的上下文由同一行的前一个超级块留下（`IrdSide`），上边的在 `ird_bottom` 里。结果和线程数无关，和按顺序决策逐位相同。各超级块的 CDF 都是 tile 起始时的那份。依赖不能放宽：让超级块先于右上邻居决策、或者分色并行，码率多 0.7–1.5%。
3. `inter_rdoq` 时，超级块决策前先把它里面的帧间块重新量化（`requant_sb`）。像素阶段不用改：块的预测 = 重建 − 残差，残差由像素阶段给的系数反变换得到（分别加到全 0 和全 255 的底上，取没被截断的那个）；重建里有 0 或 255 的变换块、没有系数的变换块保持原样（主机自己造的块没有这个限制，见下一节）。然后从源图减预测、正变换、`tb_rdoq`，系数和重建写回 `InterData` 和主机的图。`inter_tx_rd` 1 时每个亮度变换块把集合里的 9 个二维类型都真量化一遍，取「误差 + λ·比特」最小的（`tx_1d` 时一维类的类型也试：1 只有 V_DCT、H_DCT，2 是集合里的全部）；2 时再对块尺寸、它的 1/2、1/4 三种变换尺寸各算一遍（`requant_sizes`，整块的预测都能还原时才做），取最小的。色度的类型跟块原点的亮度变换块，所以先还原色度的预测，色度不能重做时原点那个亮度变换块不动。
4. 每个超级块由 `ird_node` 递归决定：一个方块保持像素阶段给的帧间块（干跑 `encode_inter_block` 数真实比特，误差取像素阶段的重建）、变成一个帧内块（`ird_block`：试编 `intra_rd_modes` 个亮度模式）、或四分；比较「误差 + λ·比特」。帧间块没有残差时不再试；帧内块的亮度代价已经不低于帧间块的 `intra_rd_exit` 倍时放弃。帧内块和关键帧的块用同一套工具（`intra_rdoq`、`intra_tx_search`、`cfl`、`filter_intra`、`intra_edge`）。不开 `inter_rd` 时帧间块只能整块保留或整块换掉：它内部的小方块只能是帧内块。
5. 决定存进 tile 的 `ird_bl`、`ird_kind`、`ird_choice`，`stamp_` 加一（决策时写进块信息数组的内容不算已编码），然后各 tile 照决定正式编码（`encode_intra_cpu` 写帧间帧的帧内块语法，同时把块尺寸、变换尺寸、帧内标记和 eob 写回 `InterData`，把重建写进主机的图）。符号先录下来。
6. 主机从块信息数组生成环路滤波要读的图（`lf_tx`、`lf_ctx`、`cdef_skip`、要保存的运动场 `mf_ref`、`mf_mv`），`lf_search` 时在这里选去块强度（`search_filter_levels`，`InterStage::set_lf_levels`）。`InterStage::resume` 把改过的重建和这些图交回像素阶段，跑剩下的环路滤波（`ik_frame_filters`，给了图就不再自己推变换尺寸）；之后 `ird_replay` 把录下的符号连同滤波才定下来的 CDEF 组和环路恢复单元（`ird_marks` 记着位置）编成码流。

这些帧同步编码（先 `settle` 上一帧，不走一帧延迟的流水），NVDEC 输入时源帧要拷回主机。`--gpu-check` 时两个驱动在 `hold` 处比一次，用同一份决定各自 `resume`，再比滤波结果。

### 帧间块按真实代价重决策（`inter_rd`）

`inter_rd` 打开时（要 `intra_rd`），`ird_node` 不只是保留像素阶段的帧间块：主机自己能做运动补偿，方块里的帧间块可以换成别的。新的块种类都只在主机上，像素阶段和 GPU 不用改。

- 主机上的运动补偿：参考帧的重建留在主机（`hpic_`，和像素阶段的图片同编号）。`mc_rect` 生成任意矩形的预测，样本与像素阶段的 `ik_predict_piece` 逐位相同（`inter_avx2.h` 的 `av1c_mc_avx2` 和标量版；compound 先留 16 倍精度再平均）。`mc_block` 加上色度和 OBMC。
- 候选（`inter_cands`）：现在的块、所在大块的预测、方块里各子块的向量、解码器的向量预测栈（各种参考）和零向量；最有希望的单参考向量和一对向量再做亚像素细搜（`inter_rd_search`：1 单参考，2 加上成对的和「两个参考各自最好的向量凑成一对」）。候选按「亮度预测残差的 SATD + 估计的比特」排序，最多 `inter_rd` 个进入试编，且要在现有块的 `inter_rd_gate` 倍以内。
- 试编（`inter_make` + `encode_inter_block` 干跑）：预测 → 残差 → 变换 → `tb_rdoq`，比特是熵编码器当时的真实代价；比较时只用 DCT，赢家再用完整的变换类型和尺寸选择（`inter_tx_rd`）重做一遍。
- OBMC（`obmc`）：单参考的候选再试「与上边、左边邻块的预测重叠」的版本（`ObmcLayers` 存邻块的预测层），预测更好才进候选。
- 带遮罩的 compound（`masked_comp`：1 只 DIFFWTD，2 加楔形）：最好的两个 compound 候选各试 2 种 DIFFWTD 和 32 种楔形（16 个形状 × 2 个符号），按 SATD 取，比平均好才进候选。楔形表按规范从三张母表生成（`WedgeTables`）。用了遮罩的块不能写成 skip mode。
- 矩形块（`rect`）：16x16 以上的方块再试上下两半、左右两半（`ird_rect`），每一半试编 `rect` 个候选；变换是整块的矩形变换或两个方的（`write_rect_tx`，`txfm.h` 的 `av1c_fwd_txfm2d_rect`）。块信息数组分宽和高存（`mi_bl_` / `mi_bh_`、`mi_tx_` / `mi_txh_`），向量预测栈、系数上下文、量化、扫描表都按宽高取（`*_wh` 一组函数）。
- `p_compound`：P 帧也允许主机造 LAST + GOLDEN 的 compound 块（量到几乎没有收益，默认关）。
- λ：`intra_rd_lambda` 乘 `p_lambda` / `bref_lambda` / `b_lambda`（anchor、被参考的 B 帧、叶子 B 帧，默认都是 1）。

## GPU 驱动（`inter_cuda.cu`）

- 一步是一次 `grid_kernel<Step>` 启动，8x8 的线程块，每个元素一个线程；一组（`run.group`）是一次 `group_kernel<Steps...>` 启动，线程块之间不通信。`AV1C_GPU_SPLIT` 的各位把对应阶段的组拆回单步（用来排查）。
- 两条流：`work_` 跑上传和内核，`fetch_` 跑回传。结果有两套设备缓冲（`Out`），所以设备算第 n+1 帧时，第 n 帧的结果在往主机传。
- 重建留在设备上：5 张图片（`pic_`），编码器用编号指定哪张是参考、哪张是输出；只有关键帧之后才从主机上传参考。
- 源帧可以直接来自设备内存（`set_device_source`，NVDEC 输入时用），不经过主机。
- 主机缓冲第一次用到时用 `cudaHostRegister` 锁页，否则异步拷贝会阻塞。
- 接口约定：`begin()` 把一帧排进队列，等上传完成就返回（之后调用方可以改 `src`）；`finish(d)` 等这一帧的结果到达主机。可以在上一帧 `finish` 之前 `begin` 下一帧，但同时最多两帧在途。带 `hold` 的帧在 `finish` 之后还要 `resume(d, recon, keep)`：上传调用方改过的 `blk`、`tx`、`intra`、`eob` 和重建，跑环路滤波，取回 CDEF 组和环路恢复单元（`keep` 时也取回滤波后的重建）；它 `resume` 之前不能 `begin` 下一帧。
- Windows（WDDM）下排队的工作要有人询问流状态才开工，所以 `begin()` 末尾调 `cudaStreamQuery`。

## 一帧延迟的流水

用 `--gpu --no-psnr`（且没有 `--fuzz`、`--trace`）时编码器走流水模式：`run_job` 把当前帧交给 GPU 后，才去熵编码上一帧（`settle`），所以输出比输入晚一个 job。两套 `InterData` 轮换。关键帧和 `intra_rd` 的帧在 CPU 上同步编码。固定 q 时流水模式和同步模式的码流逐字节相同；码控模式下流水模式定 q 时少知道一帧的大小，两者的 q 不同。

帧级决策也在 `Encoder`：`pick_q`、`rate_update`（码控，按组累计）、`scene_change`（场景切换 → 关键帧）、`filter_levels`（去块强度）、`cdef_params`（CDEF 强度）、`refs_q`（长期参考的替换和它的 q）、帧间帧的 CDF 继承（`saved_cdfs_`）。说明见 [quality.md](quality.md)。

## NVDEC 输入（`nvdec.h`、`nvdec.cu`）

`--nvdec h264|hevc`：输入是 Annex B 流，GPU 的硬件解码器解出的图片留在显存里，转成编码器的平面布局后直接当源帧（`DeviceFrame`），不过主机内存。解码在自己的线程里跑，图片放在一个环里；`open_nvdec` 的 `hold`（= `frames_held(cfg)`）是一张图片交出后还要保持不变多少次 `next()`，因为有 B 帧或前瞻时编码器晚几帧才用到它。场景切换检测用的 1/8 亮度由解码线程顺手取回主机。接口头文件是 `third_party/nv-codec-headers`（只有头文件，运行时加载驱动里的 `nvcuvid.dll`）。

## 命令行和转码脚本

- `main.cpp`：不指定时线程数取全部核心，tile 按画面大小定（宽或高达到 480、960、1920 时该方向分 2、4、8 个）。`-o -` 时结果行改写到标准错误。
- `--preset fastest|fast|balanced|small|smallest` 设一组工具开关（`apply_preset`，`encoder.cpp`），各档的数字见 [quality.md](quality.md)。
- `--parallel N --segment S`：把 y4m 文件切成每段 S 帧，N 个编码器各编一段（每段从关键帧开始），按顺序拼起来；结果和单个编码器用 `--keyint S --scenecut 0` 逐字节相同。
- `scripts\transcode.ps1 -In a.mp4 -Out b.mkv -Bitrate 6000`（或 `-Q 120`）：`-Decode auto`（默认）在源是 8-bit 4:2:0、逐行、恒定帧率的 H.264 / HEVC 时让 ffmpeg 只拆出 Annex B 流、由 `--nvdec` 解码，否则 ffmpeg 解码成 y4m 管道（`-Decode ffmpeg` 强制走后者）；编码后 ffmpeg 封装并拷贝音频。视频变成 8-bit 4:2:0、恒定帧率、limited range；色彩标签从源文件带到容器。

其他并行：`main.cpp` 的 `ReadAhead` 在单独的线程里预读下一帧；`parallel_for` 用常驻线程池（`ThreadPool`，`common.h`）。

## 校验手段

- `--gpu-check`：每帧同时跑 CPU 和 GPU，比较块尺寸、向量、参考、变换尺寸和类型、帧内模式、每个变换块的 eob 和系数、CDEF 组、插值滤波、运动场、环路恢复的单元、可见区域的重建，不一致就报错退出。
- `tests/conformance.py`：编码器自己的重建要与 `libdav1d` 和 `libaom-av1` 的解码输出逐字节一致。用例覆盖帧内、帧间、码控、场景切换、重复帧、各工具开关（CDEF、帧内块、双参考、量化、B 帧和金字塔、按代价决策、关键帧的率失真决策、CPU 上的按率失真量化、变换类型搜索和 CfL、帧间块的重新量化和变换类型 / 尺寸重选、帧间块按真实代价重决策（矩形块、OBMC、带遮罩的 compound、一维类的量化）、filter-intra 和帧内边缘滤波、去块强度搜索、超级块的 q、前瞻和它的分析、时域滤波、深金字塔、order hint、skip mode、运动场、变换类型、插值滤波、1/8 像素向量、环路恢复、`leaf_light`，`small`、`smallest` 两个预设和全部工具一起开的 `ALL_TOOLS`），帧间类用例开和不开 B 帧各跑一遍；带 `--gpu` 时还检查 NVDEC 输入和 `--parallel` 写出的字节与单个编码器相同。`--fuzz SEED` 用随机的块划分、向量、参考（含 compound）和帧内模式覆盖平时走不到的语法，`--sb-q-fuzz N` 给每个超级块随机的 q。`--only 文本` 只跑名字里含这段文本的用例。
- `build\av1cuda\simd_check.exe`（`tests/simd_check.cpp`）：AVX2 的变换（含矩形）、量化、反量化、帧内预测、帧间预测对标量版，帧间预测的标量版再对像素阶段的内核，随机输入逐个比较。改了 `txfm_avx2.h`、`intra_avx2.h`、`inter_avx2.h` 或 `gen_txfm.py` 后跑；编码器层面用 `--simd 0` 和默认各编一遍比 MD5。
- 只改速度、不该改结果的优化：改前改后各编几段，比较 IVF 的 MD5。
- 码流与解码器对不上时：`--trace FILE` 写出编码器的符号序列，`build/libaom/aomdec.exe`（打了 `tools/libaom_trace.patch`）写出解码器的，逐符号对比找第一个分歧。
