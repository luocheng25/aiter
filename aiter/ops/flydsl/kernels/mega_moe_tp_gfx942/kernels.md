# mega_moe_tp_gfx942：kernel 设计（从前往后）

<!-- 维护约定：只写当前实现；展开层不写开关名、指令名、函数名（last_path 标签除外）；被链接的标题不放下划线、反引号与 ①–⑤；占用取自编译产物，改代码后重导；流程图改过就跑 mf doc gen。 -->

> 读法：每节先给主线；「为什么这样排 · 实测 · 试过不行的」折叠在节末，需要时展开。各形状的 M 区间、路径表、用法、性能与测试见 [README.md](README.md)。
> 两种卡：本文的档界、grid 例子、占用与实测都是 MI300X（304 CU、8 个 XCD）的；MI308X（80 CU）的发射设置与 kernel 变体见 [kernels_MI308X.md](kernels_MI308X.md)。
> 数字：「1.06×」= 速度比 = 对比方案的耗时 ÷ 本方案的耗时（> 1 = 本方案快，< 1 = 慢）；「快 / 慢 x%」= 耗时少 / 多 x%；「同窗」= 同一时段交替计时的 A/B；「单卡测量」= 移植前单卡 op 任务的测量，本仓库 bench 不复现；「推断」= 由文中机制推出、没有单独实测；「依据未记录」= 没有记录；其余是实测，记录在本文或提交信息里。
> 形状简写：Flash = DeepSeek-V4.1-Flash TP4（`W` 4、`H` 5120、`E` 384、`TOPK` 6、本卡 `I` 576）；MTP = 它的 MTP 层（`E` 128、`TOPK` 3，其余同 Flash）；Pro = DeepSeek-V4-Pro TP8（`W` 8、`H` 7168、`E` 384、`TOPK` 6、`I` 384）；三种层都有一个 FP8 shared expert。

## 1. 整体

### 1.1 一次调用：五步 × 三档

`W` 张卡各存全部 expert，Gate/Up 各算中间维的 1/`W`（本卡 `I` 切片）。一次调用分五步，按批大小分三档；三种层的 AR 与 DP 都走同一套 kernel，Down 按 `H` 切：
先把各卡的 `mid` 送到每张卡，Down 读 w2h 算本卡 `H`/`W` 列的整个 `K`（`W·I`），跨卡只送本卡列的 token 和（H 切）。

格子是这一步的 kernel（标签省略前缀 `a8w4_`，链到第 3 节的卡片）；各形状的档界见 [1.4](#14-分档边界与确定性)，路径表见 [README 3.1](README.md#31-分档与跨卡求和)：

| 档（谁用、M 区间） | ① 前端 | ② Gate/Up | ③ 行量化 | ④ Down | ⑤ 跨卡求和 |
|---|---|---|---|---|---|
| decode（AR：Flash 1–16、MTP 1–12、Pro 1–12；DP `M_r`：Flash 与 MTP 1–4、Pro 1–2） | 不排序；DP 的入口并进 ② | ②④⑤ 是一个 kernel：[`decode_ar` / `_rs`](#a-整层单-kernel)；Gate/Up 任务把本卡 `I` 片的 f32 `mid` 写进各卡 | 并进 ④ | 同一 kernel 的 Down WG：一个 token 的本卡 32 / 64 列 × 一张卡的 `I` 片 | 同一 kernel 的出口：各片按片序加齐、拼列（DP 只送 home 卡） |
| stream（AR：Flash 17 起、MTP 13 起、Pro 13 起，过子批界均分；DP：Flash 5–1120、MTP 5–960、Pro 3–576） | AR：`stream_prep`；DP：入口并进确定性排序 [`quant_ag_stream[_head]_sort_det`](#a-dp-入口) | [`gateup_stream_h_{ar,rs}_bmB_sh…`](#b-stream)：收尾量化 `mid` 并送出（AR 写进各卡落地区；DP 由 SDMA 全收集，发包在本 kernel 里） | 并进 ② | [`down_stream_h_{ar,rs}_bmB_sh…`](#a-stream-down-h)：本卡 `H`/`W` 列、整个 `K` | AR：[`hsplit_cat_lamport`](#c-stream-档-ar-的落地与拼列)；DP：[`route_sum_h_s` → `sum_push` → `hsplit_y_s`](#b-stream-档-dp-的全收集与推送) |
| prefill（只有 DP：Flash ≥ 1121、MTP ≥ 961、Pro ≥ 577） | 本卡行 `row_quant_fp8` → `xag_order` → `xag_sdma`（x 的 SDMA 全收集）→ 入口 `quant_ag_pq_head` → 确定性排序 | `midag_sdma`（`mid` 全收集的发包）→ [`gateup_lm128_rs_g128`](#c-prefill-大行-tile-版) | 并进 ② | `lm_tiles` → 每个列组一次 [`down_lm{128,256}_rs_bn*_c*`](#b-prefill-大行-tile) | 每个列组 [`route_sum_h_wt_rs_c*` → `sum_push[_g1]`](#a-prefill-的全收集与推送)，最后 `hsplit_y` |

- AR 没有 prefill 档：过 stream 档末行（Flash 与 Pro 2816、MTP 4096）的批均分成至多这么多行的子批，每个子批跑一次完整的 stream 档（为什么不做 AR 的 prefill 档、子批的代价：[3.5 C](#c-stream-档-ar-的落地与拼列) 折叠）。
- shared expert 在各档的形态（混合、并进、本地）见 [3.6](#36-shared-expert)；DP 的入口（各卡只量化本卡行、推给各卡）见 [3.1 A](#a-dp-入口)。

各档的瓶颈与离峰值多远（MI300X；峰值 = FP8 稠密 2614.9 TFLOPS、HBM 5.3 TB/s；Flash、MTP 取自 M3 的 mf 复核 V10，Pro DP 取它在 bench 里时的测量，Pro AR 取 M4 的 mf 复核）：

- **decode**：读权重的延迟与指令数、kernel 与 WG 的固定开销。Flash AR M8 2.72 TB/s（51.3%）、DP `M_r` 2 2.57 TB/s（48.5%），Pro DP `M_r` 2 2.62 TB/s（49.3%），Pro AR M8 2.59 TB/s（48.8%）；MTP 路由少，`M_r` 4 1.97 TB/s（37.2%）。
- **stream**：读一遍权重的带宽（大批加功耗墙）。Flash AR M128 3.75 TB/s（70.7%）、DP `M_r` 32 3.70 TB/s（69.8%），Pro DP `M_r` 32 3.51 TB/s（66.3%），Pro AR M128 3.65 TB/s（68.9%），MTP AR M64 2.98 TB/s（56.2%）。
- **prefill**：MFMA 与功耗墙（稳态顶着约 750 W，时间 ≈ 每次调用的能量 ÷ 墙功率，[1.5](#15-功耗墙与两种口径)）。Flash DP `M_r` 8192 698 TFLOPS（26.7%），Pro DP 4096 656 TFLOPS（25.1%），MTP DP 4096 564 TFLOPS（21.6%）；AR 的大批走子批，Flash AR M16384 264 TFLOPS（10.1%）。

<details><summary>算的是什么 · 为什么分三档 · 为什么按 H 切 · 软件分层 · 两种口径的峰值</summary>

**算的是什么**（每卡在自己的 `I` 切片上）：

```text
Gate/Up  对每条路由 (t, k)，e 是它的 expert：  g, u = W1[e] · x[t]          本卡 I 个 gate 通道、I 个 up 通道
                                             mid[t, k] = SiLU(g) · u       Flash / MTP / Pro 先把 g 限到 ≤ L、u 限到 [−L, L]（L = 10）
Down     对每个 token t：                     out[t] = Σ_k w[t, k] · ( W2[e_k] · mid[t, k] )   H 个输出通道
跨卡                                          y[t] = 各卡算的本卡 H/W 列拼起来（H 切：每卡收齐各卡的 mid，算自己那段列的整个 K）
```

- 量化之后矩阵乘实际算「解码后的 FP8 权重 × FP8 激活」，收尾补乘三项：权重每通道的**通道因子**、激活每行（或每 1×128 组）的 **scale**，Down 再乘**路由权重** `w[t, k]`。
- 三种层、AR / DP 的输入输出约定见 [README 第 1 节](README.md#1-是什么与支持范围)；档表与调参按 Flash、MTP（4×MI300X）与 Pro（8×MI300X）各自实测调过。

**为什么分三档**：`M` 越大，每个 expert 分到的行越多。

- decode：路由没几条，排序与按块计算不划算（64 行排序块在 M128 时约 95% 是填充，单卡测量），所以不排序：Gate/Up 一个任务管一条路由的 16 个通道，Down 一个 WG 管一个 token 的一段本卡列，整层一个 kernel。
- stream：每个 expert 几到几十行，一份权重基本只用一次：用小排序块，权重直读寄存器、只读一遍，激活全 WG 共享。
- prefill：一份权重被 128 / 256 行的大行 tile 共用：用 LDS 双缓冲把读、搬、解码、收尾都藏在 MFMA 下面（只有 DP 有这一档）。

**为什么按 H 切**：按 `I` 切（M3 及以前 Pro AR 还在用的「TP 排法」：Down 在本卡 `I` 上算整层 `H` 列的 partial，⑤ 把 `W` 份 partial 相加）每条路由要写回、再读回整 `H` 的 partial，⑤ 送的是整 `H` 的 partial；
H 切先送 `mid`（每条路由 `I` 字节），Down 的 `K` 变成 `W·I`、可配大行 tile，跨卡只送本卡列的 token 和。功耗墙下 H 切省的是能量（读 W 与写回、读回 partial），
同窗对 TP 排法：Flash DP prefill `M_r` 8192 1.074×、stream `M_r` 512 1.032×，Pro DP stream `M_r` 256 1.182×、prefill 4096 1.353×（对冻结基线的 TP 排法，自测）。
M4 把最后一个按 `I` 切的模式（Pro AR）也换过来（拼列出口的单元宽由本卡列数推出，Pro 的 896 列用 128 列单元，[3.5 C](#c-stream-档-ar-的落地与拼列)），删掉整套 TP 排法的 kernel：
代码 15598 → 10717 行，只剩一套 kernel、一种 w2 布局（w2h），Pro 的 ar 实例因此能借 ag_rs 实例的权重（[1.6](#16-接新模型)）。
代价：Pro AR 部署范围外的大批（M ≥ 1024：到 2816 是块 64 的 stream 档，过 2816 分子批）比 TP 排法慢：对 README 第 4 节的基线（本任务起点），M 1K–16K 为 0.88 → 0.57×（只报实测）。

**软件分层**（代码入口见 [README 第 7 节](README.md#7-代码与文档索引)）：

```text
TP 层（mega_moe_tp_gfx942.py）
  · 建层：查模型档案 MODELS；权重反 shuffle 后转成私有布局（weights.py；2.1；w2 只转成 w2h，各卡交换）；按「通信器 + H + 批上限」共享
    hipIpc 对称工作区（host.py：收件箱、落地区、旗、epoch、奇偶字）；拥有档表、钩子、等待超时的错误位与集体重置
  · 每次调用：校验参数 → planner（plan.py）按档表定档、给出本批依次发的步 → 执行器（层模块末尾的 Executor，每层一个）经层的发射函数依次发 kernel；
    shared 的侧流链也是步；无 host 同步，可被 CUDA graph 捕获（DP 的 SDMA 缓冲除外，2.3）
kernel：每个生成器收形状 Spec（common.py），常量由它推出；按档分文件：decode.py（整层单 kernel）、entry.py（DP 入口、排序）、
        stream.py（stream 档的 Gate/Up 与 Down H）、prefill.py（大行 tile 的 Gate/Up、切行 tile、Down）、
        xfer.py（x 定序、SDMA 发包与推送、路由和、Y、AR 拼列出口）、sdma.py（SDMA 队列）；共用原语、row_quant_fp8 与 shared 的 mid 在 common.py
```

- 编译出的 launcher 按（生成器, 参数, 设备号）缓存：一份编译句柄只在一张卡上跑；本层生成器的参数只随层的形状、档与卡变，不随批量变，同一档里没见过的 `M` 不再编译（侧流 shared GEMM 的 tile 另按 `M_r` 是否到 1024 各一份）；张量参数按 dtype 定指针类型（沿用 gfx9_fp8 launcher 的约定，uint8 与 FP8 都按 `Uint8` 传）。
- planner 是纯函数（不碰张量、不看层状态）；计划按（`M`, graph）缓存，graph = AR 在 CUDA graph 捕获里或 `prepare()` 跑捕获档的预热；只在档表的 graph 窗口（捕获界 < `M` ≤ decode 末行）里才查当前流是否在捕获。

**峰值与分母**：2614.9 TFLOPS = MI300X 的 FP8 稠密 spec 峰值、5.3 TB/s = HBM 峰值（「占峰值」）；1135 TFLOPS / 4.55 TB/s 是本机实测的 FP8 GEMM 与 HBM 读可达（折叠里「占可达」用它）；TB/s、TFLOPS = bench 给出的每次调用数据量 / 运算量 ÷ 中位耗时，字节与 FLOPs 按本卡 `I` 算。

</details>

### 1.2 符号与术语

| 术语 | 含义 |
|---|---|
| `W`、`M`、`M_r` | 卡数；参与计算的 token 数（DP 为 `W·M_r`）；DP 每卡自己的 token 数 |
| `H`、`I`、`E`、`TOPK`、`K`、通道 | hidden；本卡中间维（64 的倍数，是 kernel 前提，权重不补零）；routed expert 数；每 token 的 routed 路由数；矩阵乘的约减维（Gate/Up 为 `H`，Down 为 `W·I`）；权重一行算出一个输出**通道** |
| 路由、槽、槽列 | token `t` 的第 `k` 条路由 `(t, k)` 叫槽 `k`；路由张量 `[M, 槽列数]` 的第 `k` 列叫**槽列** `k`：槽列数 = `TOPK` + 1，末槽列是 FP8 shared（id = `E`）；id −1 = 屏蔽，按 0 算 |
| `R` | `M·TOPK/E`：每个 expert 平均分到的路由数（不含 shared），stream / prefill 分档的主要依据；档表的 R 界 = `M·TOPK ≤ R·E` 的最大批 |
| 档、档表、配方 | 档 = 本卡怎么算的三种做法：decode（不排序）、stream（小排序块，权重只读一遍）、prefill（大行 tile，只有 DP）；档表 = 每个模型层每种模式一张，一行 = 上界 + 配方（这一档依次发的 kernel 与随批变的选项，[1.4](#14-分档边界与确定性)） |
| w2h、TP 排法 | w2h = 层唯一的 w2 布局：每个 expert 本卡 `H`/`W` 行 × 全部 `W·I` 个 K，K 按 128 组重排（[2.1](#21-权重布局)）；TP 排法 = 每个 expert 全部 `H` 行 × 本卡 `I` 切片、Down 按 `I` 切的旧做法（M3 及以前的 Pro AR，M4 删掉；文中「对 TP 排法」的数字都是删之前的同窗实测）；`Down_tp` = TP 排法大批的 Down（每条路由写整 `H` 的 partial，跨卡求和藏进 Down 的列块）、`moesum_lamport` = TP 排法 stream 档把路由求和与跨卡求和合一的出口，都只作对比 |
| Spec | 每个 kernel 生成器收的形状：`W`、`H`、本卡 `I`、`E`、`TOPK`、激活与限幅、设备的 CU 数与 XCD 数；组数与尾组、K128 步数、落地行宽与行距、段与 x 段行数、decode 的 Down WG 列数、出口单元宽等常量由它推出；prefill 的列组（列块宽、块数）、stream Down H 的分工、P 与各界是档表字段，换形状要手选、重测（[1.6](#16-接新模型)） |
| H 切、片 | H 切 = Down 的切法：每卡读 w2h 算本卡 `H`/`W` 列的整个 `K`；片 `q` = 第 `q` 张卡的 `I` 切片在整个 `K` 里那一段（Flash / MTP 4 个 128 组 + 尾组，Pro 3 个 128 组），H 切的 Down 按片读 `mid`、按片累加 |
| 128 组、尾组 | 每卡 `I` 切片按 128 个通道分的组（Flash / MTP 576 = 4 个 128 组 + 1 个 64 通道的尾组；Pro 384 = 3 个，没有尾组）：`mid` 按 1×128 组量化的单位、w2h 的 K 排列单位 |
| 主流、侧流 | 主流 = 调用方当前的 torch 流，层的主链 kernel 按序发在它上面；侧流 = 层另取的一条流，只跑 DP prefill 的本地 shared（3.6）与 Pro DP prefill 非末列组的路由和与推送；靠事件分叉、汇合 |
| 排序块、`BM`、排序行、M16 块 | 路由按 expert 分组、每个 expert 补齐到 `BM`（16 / 32 / 64）行的整块，同块同属一个 expert，有效行在前、填充行在后；块里一行叫排序行，每 16 行一个 M16 块（有效的 M16 块数记 `S`） |
| 确定性排序 | 每个 expert 内按路由号（token × 槽列数 + 槽）排、只由路由决定：各卡的排序行号相同（DP 的 stream 与 prefill 档用它：各卡按同一排序行收发 `mid`），AR 的排序块内同一 expert 各行的先后不定 |
| 紧凑行、`cs` | 紧凑行 = 只数有效行的行号；`cs[b]` = 排序块 `b` 的第一条有效行的紧凑行号（确定性排序写）；stream 档 DP 的落地槽按紧凑行放 |
| 行 tile、`lm_tiles` | prefill 大行 tile 的一项的行数：Gate/Up 128 行（同 expert 相邻至多 2 个 64 行排序块）；Down 128 或 256 行（标签 `lm128` / `lm256`，至多 2 / 4 块）；`lm_tiles` = 由确定性排序的块表切出 Down 行 tile 表的单 WG kernel |
| `x` → `xq`、`xs`；`mid` → `mq`、`ms` | 输入 bf16 `[M, H]`；Gate/Up 的输出，每条路由一行 → 按行（或每 1×128 组）量化成的 FP8 与 scale |
| `routes`、`loc`、`out` | Down 按排序行写的 bf16 行（本卡列）；`loc[t, k]` = 路由 `(t, k)` 在 `routes` 里的行号（< 0：没有）；本卡输出 bf16 |
| 片 partial、home | 片 partial = 整层单 kernel 的一个 Down WG 在一片 `K` 上算出的本卡列（各卡收齐 `W` 片再相加）；home = DP 中 token 所属的卡（`home = t // M_r`） |
| 列、列块、列组 | Down 的输出通道沿 `H`，也叫列；列块 = Down 一项按 `H` 分的一段列（整层单 kernel 的 Down WG 32 或 64 列，prefill 的大行 tile 128 或 256 列）；列组 = prefill 一次 Down launch 管的一组列块（Flash / MTP：256 列块 0–3、4；Pro：256 列块 0–2、128 列块 6） |
| 权重块、K128 步、K32 组 | 权重块 = 16 行 × 128 个 K（1 KiB，16 B 布局）；K128 步 = 沿 `K` 走一个权重块的 128 个 K；K32 组 = 一个 K128 步里的第 `g` 个 32-K 段（一个指数组）；K64 步 = stream 档 Gate/Up 的循环单位（K128 步的前半或后半） |
| lane `16g + i` | 一条 FP8 MFMA 16×16×32 的 64 个 lane：`i`（0–15）是 `A` 的行、`B` 的列，`g`（0–3）给这条 MFMA 的 32 个 K 里的第 `8g..8g+7` 个（2.1） |
| MFMA 的行与列、wave 排布 a×b | `D[16×16] += A[16×32]·B[32×16]`：行指 `A`、`D` 的行，列指 `B`、`D` 的列；decode 档 `A` = 激活（一个 token 广播到 16 行）、`B` = 权重，stream / prefill 档 `A` = 权重、`B` = 激活。wave 排布 a×b = 一个 WG 的输出块沿行（M 维：排序行或 token）分 a 份、沿列（N 维：通道或输出列）分 b 份，各 wave 一份 |
| M64 块、N64 块、M16 块、N16 块 | 按 GEMM 的 M（排序行 / token）、N（通道 / 输出列）分的块，大小写进名字；本文的「行」= M 维，「列」或「通道」= N 维 |
| 阶段、内存部分、计算部分 | 大行 tile 的 Gate/Up 与 Down 的流水步：一个 K128 步 × 一个 64 行包；每个阶段分内存部分与计算部分，两组 wave 错开一个 barrier（3.2 C、3.4 B） |
| 包、环（大行 tile） | 包 = 一个阶段要的激活：64 行 × 一个 K128 步的 FP8（M64 包，8 KiB）；Gate/Up 的是 `x` 包，Down 的是全收集来的 `mid` 包（与输入 `x` 无关）；环 = LDS 里两槽轮换放包的缓冲（`x` 环、`mid` 环） |
| 段、段计数、段旗 | 段 = SDMA 全收集的拷贝单位：一次 POLL（等段计数凑齐）+ COPY + FENCE（写段旗）；`mid` 的段：prefill 64 个排序块、stream 档 32 个；`x` 的段：按 `H` 取（Flash / MTP 768 行、Pro 576 行） |
| 路由段 | 排序的分工单位：256 条路由，每线程一条 |
| 行段 | `x` 一行 FP8 的 1 KiB（`H` 5120 有 5 个，7168 有 7 个）：DP stream 档块 64 的批由入口发首个行段，其余由 Gate/Up 的推送 WG 推 |
| 子批 | AR 的批过 stream 档末行时均分出的一批（Flash 与 Pro 至多 2816 行、MTP 4096），每个子批跑一次完整的 stream 档 |
| 落地槽、落地区 | 落地槽 = SDMA 全收集 `mid` 的目的缓冲（每卡 `W` 个槽，槽 `q` 放卡 `q` 的 `mid`）；落地区 = CU 远端写 `mid` 的目的缓冲（数据即旗，两套按奇偶轮换）：整层单 kernel 的 f32 `mid`、AR stream 档的 FP8 `mid` |
| C、X、Y | H 切出口的三步（3.5 A、B）：C = Down、X = 路由和（对端 token 在本卡列上的和）、Y = 拼列写 `out` |
| stage、推送、推送落地块 | stage = X 的本卡暂存（按 home 卡分块，在工作区的 IPC 堆里）；推送 = SDMA 把 stage 里各 home 卡的块拷进它的推送落地块、写推送旗 |
| 推的 WG、推送 WG、发包 WG、推送者 | 推的 WG = DP 入口里量化并推本卡行与路由的 WG（3.1 A）；推送 WG = stream Gate/Up 块 64 的批里推本卡行其余行段的 WG；发包 WG = stream Gate/Up 里提交 `mid` 全收集 SDMA 包的 WG；推送者 = 整层单 kernel DP 版里先推本卡 `x` 行的 Gate/Up 任务 |
| 路由旗、epoch、奇偶字、调用计数 | 路由旗 = DP 入口推完本卡路由后在各卡置的旗；epoch = 本次调用的旗值（存的 + 1）；奇偶字 = 本卡一字存 0 / 1、选两套接收缓冲的哪一套，用完翻转；调用计数 = 本卡一字记做过几次（2.3） |
| 单元、项 | 按所在的节取义：单元 = stream Down H 里片的一个 128 组或尾组（3.4 A），或 AR 出口里一个 wave 管的一个 token 的 256 列（Pro 128 列，3.5 C）；项 = 大行 tile 的一份活（Gate/Up：行 tile × 一个 128 组；Down：行 tile × 一个列块） |
| 改动包 Ⓐ–Ⓩ、◀ | 每个 kernel 小节的流水线下面以 Ⓐ、Ⓑ… 标的变体差异（diff），字母只在本小节内有意义；完整流程行尾的 ◀Ⓑ 标出这一行由哪个包改过 |
| PTPC、ATOM 约定、MALL | PTPC = per-token / per-channel scale（aiter 的单卡 A8W4 MoE `a8w4_ptpc` 这样量化，层的权重转换函数沿用这个名字）；ATOM 约定 = 上层框架的路由格式：shared 放在末槽列、id = `E`；MALL = 各 XCD 共用、在 HBM 前面的末级缓存（256 MB） |
| 错误位 | 跨卡等待超时时置的本卡粘滞位：2 = decode 档（整层单 kernel）；4 = AR stream 档的出口（拼列）；8 = 其余等待（DP 入口、排序并进、Gate/Up 收尾、H 切的落地与各种旗、SDMA 队列空闲；2.3）；1 不再用 |

### 1.3 相对标准 2-stage MoE 的改动

标准 2-stage MoE = 排序 → Gate/Up GEMM → Down GEMM（→ 单独 all-reduce）。层级的决策与备选见 [README 3.2](README.md#32-为什么这样设计)；kernel 级的改动：

| 改动 | 在哪一步 | 解决什么 | 一个数字 | 详见 |
|---|---|---|---|---|
| MXFP4 权重按 MFMA 取数顺序预排（16 B 布局：一个 lane 一次读一个 K32 组）、寄存器里查小表解成 FP8 | ②④ | 权重字节减半；decode / stream 受读指令数限 | Flash stream Gate/Up 块 16 比旧的 8 B 布局快 2.5–3.6% | [2.1](#21-权重布局) |
| decode 档不排序、②④⑤ 合成一个 kernel：Gate/Up 任务管一条路由的 16 个通道、把 f32 `mid` 写进各卡，Down WG 管一个 token 的一段本卡列、先发 w2h 的读再等 `mid`；DP 的入口也并进来 | 入口、②④⑤ | 小 M 的排序块几乎全是填充；两个 kernel 之间的边界与 launch；Down 的权重读压在 `mid` 交换下面 | 不排序：M1 快 2.6–5.8 倍（单卡测量）；Pro DP `M_r` 1 / 2 快 5.6 / 1.3%（对 TP 排法的两个 kernel） | [3.2 A](#a-整层单-kernel) |
| 8 卡 AR 的 decode：Gate/Up 任务先发 `x` 的读，再发奇偶字、对端地址与路由 id 的标量读，一次等齐 | ② | Gate/Up 任务开头两轮等待（约 2.2k 周期） | Pro AR M2–12 快约 1%、graph M1 约 2.5%（同窗） | [3.2 A](#a-整层单-kernel) |
| 自写前端：排序、量化 `x` 一次 launch，排序 WG 互不通信 | ① | 省掉全局前缀和与单独的量化 launch | 快 1.6–2.5 倍（M4096，单卡测量） | [3.1 B](#b-排序与量化) |
| stream 档：小排序块，权重直读寄存器、只读一遍 | ②④ | 中 M 一份权重基本只用一次 | Flash 形状 R24 对 prefill 1.03×（TP 排法上测） | [3.2 B](#b-stream)、[3.4 A](#a-stream-down-h) |
| DP 入口：各卡只量化自己的行，FP8 直写各卡的消费者布局 | 入口 | 汇集字节减半、不重复量化 | DP 约快 6% | [3.1 A](#a-dp-入口) |
| DP stream 档：确定性排序并进入口（先推路由，排序 WG 等齐就排） | 入口、① | 排序串在入口之后 | Flash `M_r` 5–15 bench 1.019–1.042× | [3.1 A](#a-dp-入口) |
| stream 档的 H 切：Gate/Up 收尾量化 `mid` 并送到各卡（DP 按 1×128 组、SDMA 按紧凑行全收集；AR 按行、CU 写进各卡落地区），Down 读 w2h 算整个 `K` | ②③④⑤ | 每条路由写回、读回整 `H` 的 partial（功耗墙下的能量大头）；行量化单独一次 launch | Flash DP `M_r` 512 1.032×（对 TP 排法）；Pro DP `M_r` 256 1.182× | [3.2 B](#b-stream)、[3.4 A](#a-stream-down-h)、[3.5 B](#b-stream-档-dp-的全收集与推送)、[3.5 C](#c-stream-档-ar-的落地与拼列) |
| AR 出口的单元宽由本卡列数推出：256 整除本卡列用 256 列（每 lane 4 个 bf16），否则 128 列（2 个） | ⑤ | 本卡 896 列的 Pro AR 也能走 H 切、借 ag_rs 实例的权重 | Pro AR 部署范围内 14 例几何 1.019×（对 M3 的 TP 排法） | [3.5 C](#c-stream-档-ar-的落地与拼列) |
| `mid` 全收集的 SDMA 发包并进 stream Gate/Up（一个发包 WG 提交 `W` − 1 条队列） | ②⑤ | 单独的发包 kernel 与它的 launch | Flash DP `M_r` 8–256 整层 1.025–1.042×（mf 复核，对原冻结基线 `31745ad754`：发包单独一次 launch 的旧版） | [3.2 B](#b-stream) |
| prefill 档的 H 切：x 由 SDMA 按 token 最小 routed expert 号的顺序全收集、Gate/Up 每项只等它要的 x 行；大行 tile 的 Gate/Up 与 Down；`mid` 按 1×128 组量化、SDMA 全收集；跨卡只推本卡列 | 入口、②④⑤ | TP 排法的 `Down_tp` 每列块重取激活、M64 小 tile；跨卡送整 `H` 的 partial | Flash DP `M_r` 8192 1.074×（对 `Down_tp`）；Pro DP 4096 1.353× | [3.2 C](#c-prefill-大行-tile-版)、[3.4 B](#b-prefill-大行-tile)、[3.5 A](#a-prefill-的全收集与推送) |
| DP prefill 档的 shared 每卡只算本卡行、在侧流上与入口并行 | 入口、shared | 折叠的 shared 串在入口之后 | `M_r` 1024–4096 1.08–1.14× | [3.6 A](#a-本地) |
| shared：decode 档作末槽列并进整层单 kernel（混合） | ②④ | 不为 shared 另做求和 | 混合对折叠 1.10×（Flash 形状 M4，TP 排法上测） | [3.6](#36-shared-expert) |
| shared：当 expert `E` 的块并进流式 Gate/Up 与 Down（整个 stream 档），权重预排成解码后的样子 | ①②④ | 侧流折叠要在求和前等汇合 | Pro AR M1024 1.026×（TP 排法上测） | [3.6 B](#b-并进-routed) |

### 1.4 分档边界与确定性

**档表**：每个模型层每种模式（AR 按 `M`、DP 按 `M_r`）一张，一行 = 上界 + 配方；批取第一条装得下的行，planner 由它定出依次发的 kernel 步。
行有三种：decode、stream、prefill 行（plan.py 的档表类 `Decode` / `Stream` / `Prefill`）；同一张表里依次排、上界递增，末行不设上界（设子批的 AR 表除外：过末行的批均分成至多末行上界的子批、每个子批再查表）。
import 时（建 `MODELS`）先查各表的行序与配方，再查表里用到的 kernel 对形状的前提，不满足的一次列全：只拒不放，出路是新写 kernel 变体或不开那条路径（[1.6](#16-接新模型)）。

现行 6 张表（上界 配方；R 界后括号里是解析出的批；`·` 分行；stream 行的三元组是 Down H 的（wave 数，每 wave 的 N16 块数，在途读））：

| 模型层 | AR（按 `M`） | DP（按 `M_r`） |
|---|---|---|
| Flash | 1 decode 先解码 · 16 decode · R1（64）stream 块 16 (4, 2, 4) · 136 块 32 (4, 4, 4) · 256 块 32 (4, 2, 4) · R13（832）块 32 XCD 分组 4 · R44（2816）块 64 (8, 2, 8) XCD 分组 4；CUDA graph 捕获里 decode 只到 9；子批 | 4 decode · R1（16）stream 块 16 (4, 2, 4) · 64 块 32 · R25（400）块 32 XCD 分组 4 · R70（1120）块 64 (8, 2, 8) XCD 分组 4、入口只发首块 · 4096 prefill P 2 列组 256 × 4 + 256 × 1 · 不设 同上 P 4 |
| MTP | 1 decode 先解码 · 12 decode · R1（42）stream 块 16 (4, 2, 4) · R2（85）块 32 · R13（554）块 32 XCD 分组 4 · R96（4096）块 64 (8, 2, 8) XCD 分组 4；子批 | 4 decode · R4（42）stream 块 16 (4, 2, 4) · 64 块 32 · R20（213）块 32 XCD 分组 4 · R90（960）块 64 (8, 2, 8) XCD 分组 4、入口只发首块 · 1536 prefill P 2 列组 256 × 4 + 256 × 1 · 不设 同上 P 4 |
| Pro | 2 decode 先解码 · 12 decode · 136 stream 块 16 (4, 2, 4) XCD 分组 4 · R13（832）块 32 (4, 2, 4) XCD 分组 2 · R44（2816）块 64 (4, 2, 4) XCD 分组 4；CUDA graph 捕获里 decode 只到 9；子批 | 2 decode · 32 stream 块 16 (4, 2, 4) · R25（200）块 32 XCD 分组 4 · 576 块 64 (4, 2, 4) XCD 分组 4、入口只发首块 · 1152 prefill P 2 列组 256 × 3 + 128 × 1 · 不设 同上 P 4 |

- 入口 WG 数（只 DP）：stream 档都是 64，prefill 档 Flash 与 MTP 64、Pro 16；shared 在 decode 档作末槽列、stream 档恒并进、prefill 档恒本地（[3.6](#36-shared-expert)）。
- XCD 分组 n = routed 排序块 n 块一组发到同一个 XCD（同 expert 的相邻块共用一个 L2）；Flash、MTP 与 Pro DP 从总行数 `M` > 256 起（DP 按 `W·M_r`；MTP AR 例外从 86 起），Pro AR 全程分组（块 16 与 64 4 块一组、块 32 2 块一组）。
- 入口只发首块 = DP 入口只发每行首个 1 KiB 行段，其余由 Gate/Up 的推送 WG 边算边推（[3.1 A](#a-dp-入口)、[3.2 B](#b-stream)）。

**边界怎么定**：没有可移植的成本模型；按实测（同窗 A/B）或规则定，逐条依据在折叠里的表，换形状要重测（清单也在折叠里）。各界按依据分五种：

- 同窗实测的交叉点：Flash AR 捕获里 decode 9 / 10；MTP AR decode 12 / 13、子批上限 4096、XCD 分组起点 86；MTP DP 的 4、213、960、1536（P 2 → P 4 的 1536：1536 / 2048 / 2560 用 P 4 快 0.8 / 0.4 / 0.6%，3072 / 4096 又是 P 2 快 2.2 / 0.8%，由余数决定、不单调；没有按余数再分行，依据未记录）；Pro AR 的 decode 12 / 13、捕获里 9 / 10、先解码到 2、块 16 / 32 在 136 / 137 与块 32 的 XCD 分组 2；Pro DP 的 2、32、576、1152。
- 噪声内留初值：MTP DP 块 16 / 32 的 R4（42）：12–64 两种块互有 ±2%，留设计初值。
- 两种路由的最坏损失相近处：Flash DP 的 stream → prefill 1120 / 1121（交叉点均匀路由约 1056、Zipf 0.7 约 1250）。
- 仍快的最大测点：Flash DP decode 4（`M = 4·M_r ≤ 16`，同 AR）、块 16 到 16；Flash DP 的 P 4 从 4097（4096 用 P 4 慢 2.2%）。
- 规则或沿用（都没在现行 kernel 上重测；出处见折叠的表，「旧测」= 31745ad754 之前在 TP 排法或旧 H 切族上的实测，原表在提交 f2cf539e37 的本文 1.4 折叠）：Flash AR eager 的 decode 16（TP 排法上定）、块界 R1 / R13（TP 排法上测、旧 H 切族沿用）与子批 R44（TP 排法 stream 档在 `I` ≥ 512 时的上限常量，不是交叉点）；Flash DP 与 Pro DP 的块 32 / 64 界 R25（Flash 400、Pro 200：Pro DP 在 TP 排法上测的交叉点）；Pro AR 的块 64 起点 R13（833）与子批 R44（2816）：部署范围外，按用户定的缺省、同 Flash；XCD 分组按 `M` > 256。

**确定性**：

| 性质 | 成立范围 | 例外与说明 |
|---|---|---|
| 各卡逐位一致 | 全部路径 | 跨卡按卡号序（H 切按片序）在 f32 里相加、只舍入一次，谁来加都一样；H 切每列只由一张卡算 |
| 两次调用逐位一致 | 全部路径 | 每个和都按固定次序在 f32 里加（舍入次数表在折叠），与排序块内的行序无关 |
| DP 与 AR 逐位相同 | 三种层的 decode 档（Flash 与 MTP `M_r` 1–4、Pro 1–2；用例核 Flash 与 MTP 的 `M_r` 3、Pro 的 `M_r` 1；其余 `M_r` 没核，推断：同一计算体、同一求和次序） | stream 与 prefill 档只在判据内一致：DP 的 `mid` 按每卡 `I` 切片的 1×128 组量化（AR 按行），prefill 另由大行 tile 的 Down 合并组 scale、shared 在 home 卡整个算；`x` 全为 ±inf 的行两种模式各出一组有限值、不逐位（原因未查） |
| CUDA graph 重放与 eager 逐位相同 | 除 Flash AR M 10–16、Pro AR M 10–12 外全部 | 这两段在捕获里走 stream 档、eager 走 decode 档：两档的量化与求和次序不同、输出 bf16 舍入 2 次对 1 次，只在判据内一致（stream 档对 FP32 参考 calc_diff 2.8e-6–3.0e-6）；同一档的重放与 eager 逐位相同 |
| 对上一里程碑（M3）逐位 | Flash、MTP、Pro DP | Pro AR 在 M4 换了做法（求和次序、`mid` 的量化与舍入点都不同）：只过 FP32 判据，各卡与两次调用仍逐位 |
| 前提 | 没有等待超时 | 超时那次输出作废、置错误位，集体重置前之后的调用也可能错（[2.3](#23-跨卡同步)） |

<details><summary>配方的字段 · 建表校验 · 边界的实测 · 换形状重测清单 · kernel 前提 · 舍入次数 · DP 与 AR 的其余差别</summary>

**配方的字段**（plan.py；`MODELS` 每行另有形状、模式与 2 个钩子：`xcds`（按几个 XCD 分活，默认 4，Flash 与 Pro 8）、`act`（激活表的键，三种层都是 SwiGLU））：

| 行（档表类） | 字段 | 现行取值 |
|---|---|---|
| decode（`Decode`） | 先解码（AR 的首批：Down 等 `mid` 之前先把 w2h 解成 FP8 操作数，3.2 A） | Flash、MTP 的 AR M1，Pro AR M 1–2 |
| stream（`Stream`） | 块 16 / 32 / 64；Down H 的分工（wave 数，每 wave 的 N16 块数，在途读）；XCD 分组块数；入口只发的首块数（只 DP；入口 WG 数不是字段，恒 64） | 见上表 |
| prefill（`Prefill`，只 DP） | P（Down 行 tile 64·P 行，2 / 4）；列组（依次（列块宽 128 / 256，块数），末两组列块宽相同时按整轮分项）；入口 WG 数 | 见上表 |
| 表的属性 | 捕获界（AR：CUDA graph 捕获里与 `prepare` 的预热中 decode 行止于此）；子批（AR：过末行的批均分） | Flash 与 Pro 的 AR 捕获界 9；三种层的 AR 都设子批 |

**建表校验**（import 时，违反即 ValueError）：每种模式一张表；行按上界严格递增，decode、stream、prefill 行依次排；decode 行 AR 的 `M`、DP 的 `W·M_r` ≤ 32（整层单 kernel 的状态缓冲）；先解码只在 AR；stream 行：块 16 / 32 / 64，Down H 4 / 8 个 wave、每 wave 偶数个 N16 块、一个 WG 的列宽整除本卡 `H`/`W`，入口只发的首块数少于一行的 1 KiB 行段数且只在 DP，一块的落地行放得进 Down H 的 LDS；prefill 行：只在 DP，P 2 / 4，列组按 128 / 256 列块、各组起点对齐本组列块宽、合计本卡 `H`/`W`、2–8 组、末组 1 块；捕获界只在 AR 表、小于 decode 末行的上界；子批只给末行是 stream 行的 AR 表；不分子批的表末行不设上界，只有它可以不设。
建表不查、到规划、设权重或编译时才断言：shared 的形状（只收一个与 routed 同 `H`、`I` 的 FP8）、各 kernel 生成器对 Spec 的断言（与前提同一个常量）。由这些规则，「有本地 shared（Prefill 行）」⟺ ag_rs：ag_rs 表以上界不设的 Prefill 行收尾，ar 表不许 Prefill 行、以子批收尾；所有表都有 stream 行，所以 stream 预排的 shared w1 恒要转。所有模型层都有 shared expert，建层或 `set_weights` 不给就报错。

**边界的实测**（比值是速度比，见文首读法；同窗 = 同一时段交替计时）：

| 边界 | 规则 | 依据（实测） |
|---|---|---|
| Flash AR decode → stream | eager 16 / 17；CUDA graph 捕获里 9 / 10 | 捕获里（stream 对 decode，graph 三种口径 K 一图四次背靠背 / B 重放前对齐 / F 重放前冲缓存）：M9 1.047 / 1.028 / 0.968、M10 1.124 / 1.110 / 1.034、M12 1.153 / 1.060 / 1.017，冷缓存 M9 慢，取 9；sglang 的 decode 一步一张图、MoE 夹在 attention 与它的 all-reduce 之间，按层间上下文再测（一图 8 层）M10–12 界 9 快 7–12%。eager 的 16 是两 kernel 版上定的界，没在现行 kernel 上重扫；背靠背受主机下发限（stream 档每次调用下发约 130–320 µs、decode 档约 100 µs）。旧测（TP 排法，stream 对 decode）：eager bench 协议 M10 1.01–1.02、M13 1.06–1.09、M16 1.19，背靠背 M9–12 0.42–0.67、M13 0.77–0.83、M14–16 0.79–1.06，两种 eager 口径不一致，eager 留 16 |
| Flash AR 块 16 / 32 / 64 与子批 | R1（64）、R13（832）；子批至多 2816 行（R44） | 块界是旧测（TP 排法，同窗）：由 12 / 28 改 0.75 / 13 时 M1280 1.040×，AR 第一个界取 1（M64 仍走块 16）、配 `moesum_lamport` 到 M512 后 M64 0.998×、M1024 1.050×；旧 H 切族的 AR stream 沿用这组界，换到现行 kernel 时参数与界不变（kernel 与旧 H 切族 ISA 逐字同）。R44 是 TP 排法 stream 档在 `I` ≥ 512 时的上限常量（旧测里 R48 / 56 的 stream 仍比 prefill 快：1.135 / 1.066×），旧 H 切族的 AR 拿它当子批长度；现行 kernel 上没有重扫（MTP 扫过，取 R96，见下） |
| Flash AR M1 先解码 | 只首行 | 对冻结基线（旧版整层单 kernel，每 WG 512 线程）：不先解码 M1 慢 7.5%，先解码后 3%，再加「先轮询 `mid` 行首字、先量化全部行」到 1–2%（3.2 A 折叠） |
| Flash DP decode → stream | `M_r` 4 / 5（`M = 4·M_r ≤ 16`） | 整层单 kernel 的 decode `M_r` 1 / 2 / 4 对冻结基线快 2.9 / 3.8 / 5.4%；5–8 没测 |
| Flash DP 块 16 / 32 / 64 | `M_r` 16 / 17、R25（400 / 401） | 16 用块 16 对块 32 1.011×；R25 沿用 Pro 在 TP 排法上测的交叉点（旧测：Pro DP 块 64 对块 32 R24 0.966×、R26 1.015×、R28 1.047×），Flash 上没测 |
| Flash DP stream → prefill | R70（1120 / 1121） | 两种路由下最坏多花的相近处：交叉点均匀约 1056、Zipf 0.7 约 1250 |
| Flash DP prefill P 2 → P 4 | 4096 / 4097 | 4096 用 P 4 慢 2.2% |
| MTP AR decode → stream | 12 / 13 | 同窗中位 µs（decode / 块 16）：M11 72.6 / 75.5、M12 77.3 / 77.4、M13 82.1 / 81.3、M14 87.9 / 84.4、M16 98.2 / 89.1；≤ 12 decode 不慢、13 起 stream 快 1–15%；M1 先解码快 3% |
| MTP AR 块与 XCD 分组 | 块 16 到 R1（42）、块 32 到 R13（554），XCD 分组从 86 起 | XCD 分组从 R2（85）起比从 R4 起在 M 96–170 快 1.8–2.2%；块 16 到 R2 或只到 16、块 64 提前到 R6 / R8、块 32 的分组延到 R20 都 ±1% |
| MTP AR 子批上限 | R96（4096） | 比 R44 在 M2048 / 4096 快 20% / 17%；R192 在 M8192 再快 6%，但 AR 的落地区与收件箱从每卡 161 MiB 翻到 323 MiB，不取 |
| MTP DP decode → stream | `M_r` 4 / 5 | `M_r` 3 / 4 走 decode 比块 16 快 13% / 5%，5 起块 16 快 11–27% |
| MTP DP 块 16 / 32 / 64 | R4（42）、R20（213） | 块 16 对块 32 在 12–64 互有 ±2%；块 32 对块 64：170 / 192 块 32 快 2.4 / 0.7%，214 / 240 / 256 / 266 块 64 快 0.8 / 1.0 / 2.9 / 3.2%；XCD 分组起点 64 / 128 / 不开 ±1% |
| MTP DP stream → prefill | R90（960 / 961） | 896 块 64 快 2.6%、960 持平、992 走 prefill 快 1.2% |
| MTP DP prefill P 2 → P 4 | 1536 / 1537 | 1366 P 2 快 1.7%，1536 / 2048 / 2560 P 4 快 0.8 / 0.4 / 0.6%，3072 / 4096 P 2 又快 2.2 / 0.8%：每 expert 行数对 128 / 256 行 tile 的余数决定，不单调 |
| MTP 的 XCD 数 | 4（MI300X 实有 8） | 按 8 分活时 stream ±1%、prefill 896 / 1024 慢 6% |
| Pro AR decode → stream | eager 12 / 13；CUDA graph 捕获里 9 / 10 | 同窗中位 µs（decode / stream 块 16）：eager M10 101.0 / 108.4、M12 116.6 / 116.2、M16 149.9 / 133.5、M22 202.3 / 160.6；捕获里 M9 94.5 / 98.8、M10 105.6 / 101.2、M12 122.8 / 113.2、M16 158.6 / 132.9：eager 到 12 两档相等、14 起 stream 快，捕获里 9 decode 快、10 起 stream 快 |
| Pro AR 先解码 | M 1–2 | 对 M3 的 TP 排法（TP 耗时 ÷ 本实现，同窗）：不先解码 M2 0.95–0.99、graph M2 0.94–0.95；先解码用到 M2 后 1.000 / 0.985 |
| Pro AR 块 16 / 32 与 XCD 分组 | 块 16 到 136（XCD 分组 4）、块 32 到 R13（832，XCD 分组 2） | eager M96–256：块 32 带 XCD 分组比不分组快 2–3%，分组 2 比 4 快（M192 0.999 对 0.976，TP 耗时 ÷ 本实现）；捕获里 M136：块 16 0.96–0.99、块 32 0.915–0.95，块 16 用到 136（sglang 的 graph 上限） |
| Pro AR 的 Down H | 三种块都是 (4, 2, 4) | 896 列 = 7 × 128，只能每 WG 128 列；在途 8 全面慢（M128 0.948、M192 0.944，TP 耗时 ÷ 本实现） |
| Pro AR 块 64 与子批 | R13（833）起块 64；过 R44（2816）分子批 | 部署范围外（eager ≤ 256、graph ≤ 136），没扫：用户定的缺省，同 Flash；范围外实测见 README 第 4 节 |
| Pro DP decode → stream | `M_r` 2 / 3 | `M_r` 3 / 4 走 decode 214 / 280 µs、走 stream 档 190 / 231 µs（decode 慢 13% / 21%） |
| Pro DP 块 16 / 32 | `M_r` 32 / 33 | 块 16 到 32 都比块 32 快；块 32 / 64 的 R25 沿用 TP 排法上测的交叉点 |
| Pro DP stream → prefill | 576 / 577 | 块 64 对 TP 排法的 prefill 384 / 448 / 512 / 576 快 9.3 / 7.5 / 4.2 / 1.9%；对现行 prefill 640 / 704 慢 5 / 9% |
| Pro DP prefill P 2 → P 4 | 1152 / 1153 | 1280–2048 用 P 4 快 1.0–1.9%，1024 用 P 4 慢 3.3%，4096 持平 |

**Pro AR 换到 H 切的去留**（M4，对 M3 的 TP 排法 = 冻结基线 52a4f1a14e；比值 = 冻结基线耗时 ÷ 本实现耗时，> 1 为快）：部署范围内（eager M ≤ 256、CUDA graph M ≤ 136）要几何 ≥ 1.0、单例最多慢 5%。

| 例（档） | 自测（未配对） | mf 复核（同卡、与冻结基线交替 4 轮） |
|---|---|---|
| eager M1 / M2（decode 先解码） | 0.993 / 0.969 | 0.952 / 0.994 |
| eager M4 / M8（decode） | 1.043 / 1.011 | 1.075 / 1.043 |
| eager M16 / M32 / M64 / M128（stream 块 16） | 1.082 / 0.996 / 0.974 / 0.974 | 1.102 / 1.051 / 0.981 / 0.989 |
| eager M256（stream 块 32） | 0.988 | 0.997 |
| graph M1（decode 先解码）/ M8（decode） | 1.070 / 0.973 | 1.054 / 0.975 |
| graph M16 / M64 / M136（stream 块 16） | 1.097 / 0.995 / 0.959 | 1.095 / 0.995 / 0.973 |
| 14 例几何（eager 9 / graph 5） | 1.008（1.003 / 1.017），最慢 graph M136 0.959 | 1.019（1.019 / 1.017；对 M4a 1.014），最慢 eager M1 0.952（用户接受 ≤ 8%） |

- 慢点（mf 复核，比值同上表，< 1 为慢）：eager M1 0.952（decode 档；Down WG 等最慢的远端片约 8k 周期，本卡先加 8 片再发的出口变体缩不短这条链，没做，见 3.2 A 折叠「Pro AR 的 M1 慢在哪」）、M2 0.994（先解码用到 M2 后持平）、graph M8 / M136 0.975 / 0.973；不在 bench 里的 graph M96 约 0.94（stream 档：块 16 / 32、各种 XCD 分组都在 0.93–0.945，原因没单独查，用户接受）；M1 / M2 跨进程波动约 ±3%（同一 kernel M1 20.1–22.8 µs，TP 排法 19.5–20.8 µs，波动原因未查）。

实测用的路由：bench 与用例相同，每个 token 均匀随机取不重复的 routed expert；路由偏斜时每个 expert 按自己的行数补整块，`R` 只是平均值，这些边界会不会移动大多没有评估（例外：Flash DP 的 stream → prefill 界按均匀与 Zipf 0.7 两种路由定）。

**换新形状要重测什么**：写成具体批的界（decode 上限、先解码的行、捕获界、子批上限）与各阈值本身；排序块的界、XCD 分组起点与每组块数；stream 行的 Down H 分工（看寄存器）与入口只发的首块数；prefill 的 P 与列组的分法；XCD 数（Flash 与 MTP 同在 MI300X 上，前者 8、后者 4 才最快）。写成规则、直接套的：R 界按新层的 `E`、`TOPK` 解析；列组合计本卡 `H`/`W`、末组 1 块；AR 出口的单元宽按本卡列数（256 整除用 256 列，否则 128 列）。

**kernel 前提**（报错「<层名> <形状>: the kernels of its tables need <规则>」，每条的文字带 kernel 模块里的常量名与值，kernel 里的断言引同一个常量）：

| 前提 | 哪些 kernel、为什么 | 出路 |
|---|---|---|
| 全层：激活在激活表里；`W` ∈ {2, 4, 8}；`H` 是 512 的倍数 | 激活表一项 = 限幅段 + 激活段 + kernel 名后缀；跨卡 kernel 按（卡号 + k）&（`W` − 1）找对端；排序 kernel 一个 wave 一次量化一行的 512 列 | 激活表加一项；`H` 3584 这类要按 512 B 段发行的入口 |
| 有 DP 表：路由宽（`TOPK` + 1）≤ 15、`H` 是 1024 的倍数 | DP 入口收件箱每行的 128 B 行尾放 scale 与每列的 id、权重；入口按 1 KiB 行段发行 | 放宽行尾、按 512 B 段发行；或不收 DP |
| 全层：`W` 是 4 或 8；`I` 是 64 的倍数（有尾组时 `W` 是偶数）；`H`/`W` 是 128 的倍数 | 发包与推送一个 wave 管一条对端队列、WG 至多 8 个 wave；尾组两张卡并进一个 K128 步；Down 的列块与 AR 出口的单元至少 128 列 | 新写变体 |
| 有 stream 行：`I` ≤ 1024 | stream Gate/Up 一块至多 16 个 64 通道的 WG（一代到达 16 次） | 加大一代 |
| 有 decode 行：`I`/16 ≥ `W`；它的 LDS ≤ 64 KiB | 编号最小的 `W` 个 Gate/Up 任务各给一张卡推本卡行；Down WG 把各路由列与 shared 的 `mid` 行量化进 LDS | 推送者另排；或不设 decode 行 |
| 有 prefill 行：`H` 是 512 的倍数；`E` ≤ 510；64 行 `x` ≤ 4 MiB | 大行 tile Gate/Up 一个指数差字管 4 个 K128 块；x 定序按 token 最小 routed expert 号计数（512 个计数器）；x 段至少 64 行、一段是一个 SDMA 包 | 加计数器；或不开 prefill 行 |
| 设备：XCD 数是 ≤ 8 的 2 的幂、整除 CU 数（构造时查） | 大行 tile Gate/Up 的取票队列按 XCD 排，Down 按 XCD 分块 | — |

**舍入次数**：

| 路径 | 输出 bf16 舍入次数 | 求和次序 |
|---|---|---|
| decode | 1 | 本卡路由 f32 累加；各卡收本卡列的 `W` 片未舍入的 f32 partial，按片序（= 卡号序）相加后舍入一次 |
| stream AR | 2（路由行、token 和） | Down H 按片在 f32 里加（acc = fma(片点积, 行 scale, acc)），乘通道因子与路由权重后舍入；出口按槽号序 f32 加 token 的各路由行（含 shared）；各卡的列原样拼进 `out` |
| stream DP | 2 | Down 按片、片内按 1×128 组在 f32 里加（acc = fma(组点积, 组 scale, acc)），乘通道因子与路由权重后舍入；按槽号序 f32 加；推来的列原样写进 `out` |
| prefill（DP） | 3（路由行、token 和、加 shared） | 路由行已乘组 scale、舍入（平局远离 0）；按槽号序 f32 加（乘路由权重）后舍入，home 再与 shared 做 f32 加、舍入（同 torch.add） |

- 中间量化点：`x` 按行量化成 FP8（[2.2](#22-量化与舍入点)）；`mid` 在 decode 档按片的行（两种模式相同）、stream 档 AR 按行、DP 的 stream 与 prefill 档按每卡 `I` 切片的 1×128 组；prefill 档的 Gate/Up 先把 `mid` 舍入成 bf16 再量化（多一次舍入；误差 ≤ 按行量化 f32 的 1.05 倍，M4 及以前的精度守护用例核过，现在的用例不再单核）；decode、stream 档的 `mid` 是 f32。
- shared：decode 档在 f32 里与 routed 一起加；stream 档并进时与 routed 同路（H 切里是末条路由）；DP 的 prefill 档由 home 卡本地算 shared，最后与路由和相加。
- bf16 舍入的方式：stream Down H 写 routes、X、Y（f32 和）、拼列出口都用加偏置的 RNE（只对有限值成立）；只有 prefill 的 Down 写 routes 用 RTA（+0x8000，平局远离 0）；拼列出口的结果里 bf16 半字恰为 0xFFFF 时改发 0x7FFF。

**DP 与 AR 的其余差别**：入口之后各卡都有全量 `M` 行的 `xq` / `xs` 与路由（3.1 A），①–④ 在 `M` 行上算；出口只送 token 的 home 卡：H 切每卡算全部 token 的本卡列、把对端 token 的和推给 home 卡，末步 Y 拼列。入口缓冲要在 32 位偏移内（`W`·`max_local_tokens`·(`H` + 128) B < 2³¹），每卡 `max_local_tokens` 因此有上限（超了建层报错：MTP 102300、Pro 36792）；每个 DP 层建层时另查 H 切的路由和（route_sum / Y 按排序行读 Down 输出，3.4 B）也在 32 位偏移内：取 min(`max_local_tokens`, forward 放行的 `M_r`) 的排序行数 × `H`/`W` × 2 B < 2³¹，Flash 的上限是 33946；MTP 与 Pro 要到 `M_r` 69237、24462 才越界，高于 forward 的 2³¹ 检查放行的 52428、18724，一个不拒（落地槽每槽 64 位基址，不受限；README 第 6 节）。前提：每卡每次调用至少有 1 个 home token（`M_r` ≥ 1），跨调用复用的论证依赖它（2.3）。

</details>

### 1.5 功耗墙与两种口径

两种计时口径的结论可能相反：减能量的改动两种口径都兑现，只省周期的改动多半只在 bench 口径里显出来；两口径不一致时按背靠背取舍。

- **bench 口径**（README 第 4 节的冻结 bench）：每次调用前写 512 MiB 冲掉 L2 / MALL、空等 max(200 µs, 2 × 各卡主机下发的最大值)、对齐各卡，30 次取中位与最慢卡。CUDA graph 例（Flash 与 Pro 的 AR M 1–136，sglang 的 decode 口径）一图 4 次调用、连续重放，取最慢卡的中位 ÷ 4。**背靠背**：连续调用，不冲缓存、不空等。
- **功耗墙**：Flash DP `M_r` 1024–8192 本实现与 hybrid-eval 的平均功率都在 749–757 W（墙 750 W），背靠背时间 ≈ 每次调用的能量 ÷ 功率。**动态能量** = 实测能量 − 248 W × 时长（248 W = 单 wave 自旋的空转功率），背靠背时间 ≈ 动态能量 ÷ 约 500 W。
- **机理**：空等超过一个门槛（约 0.8–1 ms）后，功耗固件在下一次调用开头压时钟：调用内平均功率先冲过 750 W 再被压（`M_r` 1024 的 Gate/Up 段 bench 605–656 MHz、背靠背 790–839 MHz）；空等短于门槛时，调用吃到空等后的高时钟。单卡 FP8 GEMM 空等 400 µs 不慢，800 / 1000 / ≥ 1300 µs 对背靠背 0.86 / 0.82 / 0.80×；拷贝不受影响。
- **后果**：bench 口径下 `M_r` 1024 起的批都落在门槛之上，对 hybrid-eval 的比值随机器的门槛变；README 第 6 节记了这一已知差距。

### 1.6 接新模型

加一个模型层 = `MODELS` 加一行（形状、模式、钩子）+ AR / DP 两张档表 + 用例；表外的形状不受理，没有通用回退。
只有一套 kernel：形状满足它们的前提（下面的规则名）就只需写表与调参——只存 w2h、DP 的入口并进各档、各 kernel 的常量由 Spec 推出（MTP 就是这样接进来的：与 Flash 共用全部 kernel，只差档表）；不满足的只能新写 kernel 变体或不开那条路径，没有别的做法可退（M4 删了 TP 排法）。
Pro AR 曾经卡在前提「本卡列 `H`/`W` 是 256 的倍数」上（AR stream 档的出口一个单元固定 256 列，Pro 本卡 896 列不过，M3 及以前读 TP 排法）；M4 把出口单元宽改成由本卡列数推出（256 整除本卡列用 256，否则 128；前提「`H`/`W` 按 128 列块」保证整除），这条前提随之删掉，Pro AR 只换了档表，ar 实例也就能借 ag_rs 实例的权重（2.1 折叠「两个实例只存一份」）。
import 时先逐行查各表的契约（一次报一条），再查表里 kernel 对形状的前提（一次列全）；档界与调参没有可移植的成本模型，写成规则的直接套、其余在新形状上同窗重测（[1.4](#14-分档边界与确定性) 折叠的清单）。

| 步骤 | 做什么 | 要点 |
|---|---|---|
| ① 加一行 | 名字；形状（`W`、`H`、`E`、`TOPK`、本卡 `I`、一个 FP8 shared）；模式；钩子 `xcds`、`act` | 钩子管各档共用、不随批变的东西（1.4 折叠「配方的字段」） |
| ② 写两张档表 | AR 表按 `M`、DP 表按 `M_r`；decode、stream、prefill 行依次排、上界递增，界写整数或 R 界 | 从最接近的现有层抄起：R 界按新层的 `E`、`TOPK` 重新解析，抄来的行可能不再递增 |
| ③ import 校验 | 表契约 → kernel 前提 | 前提只拒不放：出路是新写 kernel 变体，或不开那条路径 |
| ④ 激活 | 不是 SwiGLU：激活表加一项，层的受理表加对应，用例的参考加这种激活 | 一项 = 限幅段 + 激活段 + kernel 名后缀 + 手排收尾的 VALU 权重 |
| ⑤ 调参与重测 | 2 的幂扫 M 定区间，界两侧逐点同窗 A/B；Down H 分工与提前量按编译产物的寄存器挑候选 | XCD 分组的起点与每组块数没有规则可套（Flash 按 `M` > 256、Pro AR 全程），要扫 |
| ⑥ 用例与文档 | 每个 kernel 组（eager 与捕获里）至少一行 `ROWS`，`BOUNDS` 写全部变化点，CPU 核对规划、覆盖与变化点；README 1 / 3.1 / 4 / 5、本文 1.4 的表与依据 | bench 受保护，新形状在形状字典 `SHAPES` 里另加一项 |

换形状时分两类：下表是 Spec 推出的常量（规则即代码里的推法，不用调；其中 stream Down H 的两行还随表行的三元组与块大小变）；再下一张是档表字段与钩子，要手选、换形状要重测。三列是现行的值：

| 常量 | 规则 | Flash | MTP | Pro |
|---|---|---|---|---|
| 本卡列 | `H`/`W`，要是 128 的倍数 | 1280 | 1280 | 896 |
| 整 128 组 · 尾组宽 · 组数 | `I` // 128 · `I` % 128（0 或 64）· 整组数 +（有尾组时 1） | 4 · 64 · 5 | 4 · 64 · 5 | 3 · 0 · 3 |
| Down 的 K128 步 | `W` × 整组数 +（有尾组时 `W`/2：两张卡的尾组并成一步） | 18 | 18 | 24 |
| prefill 落地行（B） | `I` 个 FP8 + 组数个 f32 组 scale | 596 | 596 | 396 |
| stream DP 落地行距（B） | 16 × ⌈落地行 / 16⌉，取到奇数个 16 B：16 行同时读 16 B 落在不同的 LDS bank | 624 | 624 | 400 |
| stream AR 落地行（B） | `I` + 16（FP8 + 16 B 的行 scale） | 592 | 592 | 400 |
| AR 出口的单元宽（列） | 256 整除本卡列用 256（每 lane 4 个 bf16），否则 128（每 lane 2 个；本卡列按 128 列块，必整除） | 256 | 256 | 128 |
| 段 | stream 32 个排序块、prefill 64 个：Gate/Up 计数、SDMA 拷贝、Down 等旗的单位 | 32 · 64 | 32 · 64 | 32 · 64 |
| stream Gate/Up 每块的 WG | 有尾组：`I`/64 个 4 wave 的 WG（两两合一组）；无尾组：块 16 / 32 同上，块 64 每个 1×128 组一个 8 wave 的 WG | 9 | 9 | 6；块 64 为 3 |
| stream Down H 每块的 WG | 本卡列 ÷（16 × 每 wave 的 N16 块数 × wave 数） | 10 / 5 | 10 / 5 | 7 |
| 发包 WG 的队列 | 4 个 wave 轮流管 `W` − 1 条：wave w 管队列 w、w + 4、… | 每 wave 至多 1 条 | 同左 | wave 0–2 各 2 条、wave 3 1 条 |
| x 段行数 | min(768, 4 MiB ÷ `H` 向下取到 64 的倍数) | 768 | 768 | 576 |
| prefill 的发包与推送 WG | 64 × `W` 个线程：wave k（k < `W` − 1）给到 rank + 1 + k 号卡的队列写包 | 256 | 256 | 512 |
| prefill 常驻 WG · XCD 块 | Gate/Up 与 Down 都是 CU 数个 WG；Gate/Up 每块 40 项，Down 每块 CU 数 ÷ XCD 数项 | 304 · 40、38 | 304 · 40、76 | 304 · 40、38 |
| decode 的 Down WG 列数 | 4 个 N16 块（64 列），条件：本卡列是 64 的倍数，且一个路由 wave 的权重寄存器 ⌈`TOPK`/3⌉ 列 × 4 块 × 每块 ≤ 128（每块 = 4·整组数（每组一条 16 B）+ 指数差字数（整组数是 4 的倍数时整组数/4，否则 ⌈整组数/4⌉ + 1）+ 1 个通道因子 + 有尾组时 3（尾组半块 8 B 与它的指数差字））；否则 2 个（32 列） | 2 列 × 4 × 21 = 168 > 128 → 32 | 1 列 × 4 × 21 = 84 → 64 | 2 列 × 4 × 15 = 120 → 64 |
| decode 的 LDS（≤ 64 KiB） | max(Gate/Up 区, Down 区)，各段按 16 B 取整：Gate/Up 区 = `H`（`x` 的 FP8 行）+ 512 + 16 + 96（部分和、行最大、小表）；Down 区 = (3·⌈`TOPK`/3⌉ + 1)·`I`（各路由 wave 与 shared 的 `mid` 行）+ 路由宽 × 16 × Down WG 的 N16 块数 × 4（partial）+ 4 × 96（每 wave 一套小表） | max(5744, 5312) = 5.6 KiB | max(5744, 3712) = 5.6 KiB | max(7792, 4864) = 7.6 KiB |
| stream Down H 的 LDS（「一块的落地行放得进 LDS」，≤ 64 KiB） | 128（小表）+ `BM` × 落地行距 + 16；行距 DP 取上面的 stream DP 落地行距，AR 取 stream AR 落地行 | DP 块 16 / 32 / 64：9.9 / 19.6 / 39.1 KiB；AR：9.4 / 18.6 / 37.1 KiB | 同 Flash | DP 与 AR 都是 6.4 / 12.6 / 25.1 KiB（两种行距都是 400 B） |
| DP 每卡 `M_r` 的 32 位偏移上限 | 排序行上界 rows = 64·⌊(`W`·`M_r`·`TOPK` + min(`E`, `W`·`M_r`·`TOPK`)·63) / 64⌋，route_sum / Y 按排序行读 Down 输出的偏移要 rows ·（`H`/`W`）· 2 ≤ 0x7FFFFE00 B；其余 H 切缓冲每槽 / 每块用 64 位基址。每个 DP 层建层时按本式查 min(`max_local_tokens`, forward 放行的 `M_r`)，超了报错；另两道检查：建层的入口收件箱 `W`·`max_local_tokens`·(`H` + 128) < 2³¹，forward 的 max(`M`·`TOPK`·`I`·4, `M`·`H`·2) < 2³¹ | 33946（建层报错拦住；forward 放行到 38836） | 69237（高于 forward 放行的 52428，不会报） | 24462（高于 forward 放行的 18724，不会报） |
| decode 每 token 的 Gate/Up 任务 · Down WG | （路由宽 + 1）× `I`/16（shared 拆成两半）· 本卡列 ÷ Down WG 列数 × `W` | 288 · 160 | 180 · 80 | 192 · 112 |

档表字段与钩子（plan.py 的 `Decode` / `Stream` / `Prefill` / `Table` 与 `MODELS` 的钩子；建表校验只拒不放，取值靠实测）：

| 字段 | 现行（Flash · MTP · Pro） | 建表校验的约束 | 怎么定的 |
|---|---|---|---|
| 各档的上界（整数或 R 界） | 1.4 的表 | 行按上界递增；decode 行 AR 的 `M`、DP 的 `W·M_r` ≤ 32 | 1.4 折叠「边界的实测」 |
| 块 16 / 32 / 64 的界（`Stream.block`） | 同上 | 块 ∈ {16, 32, 64} | 同上 |
| Down H 分工（`Stream.down_h` =（wave 数, 每 wave 的 N16 块数, 在途读）） | (4, 2, 4)、Flash AR 到 M136 (4, 4, 4)、块 64 (8, 2, 8) · 同 Flash · 都是 (4, 2, 4) | 4 / 8 个 wave、每 wave 偶数个 N16 块、列宽整除本卡列；一块的落地行放得进 LDS | 按编译产物的寄存器挑候选再测（3.4 A 折叠） |
| XCD 分组（`Stream.rxcd`）与起点 | 4（Pro AR 块 32 为 2）；`M` > 256 起（MTP AR 86 起，Pro AR 全程） | ≥ 0 | 1.4 |
| 入口只发的首块数（`Stream.head`，只 DP） | 块 64 的行 1 | 少于一行的 1 KiB 行段数 | 3.1 A 折叠 |
| 入口 WG 数（prefill 档 `Prefill.wgs`，只 DP；stream 档恒 64、不是字段） | prefill 64 · 64 · 16 | > 0 | 见下面「几个常量的来由」 |
| P（`Prefill.P`） | 2 / 4，界见 1.4 | 2 或 4 | 3.4 B 折叠「P 按批」 |
| 列组（`Prefill.groups`） | (256, 4)(256, 1) · 同 · (256, 3)(128, 1) | 列块宽 128 / 256、各组起点对齐本组列块宽、合计本卡列、2–8 组、末组 1 块 | 3.4 B 折叠「列组」 |
| 先解码（`Decode.pre`，只 AR） | Flash、MTP 的 M1；Pro 的 M 1–2 | 只在 AR | 3.2 A 折叠 |
| 捕获界、子批（`Table`，只 AR） | Flash 与 Pro 捕获界 9；子批 2816 · 4096 · 2816 | 捕获界小于 decode 末行；子批只给末行是 stream 行的 AR 表 | 1.4 折叠、3.5 C 折叠 |
| 钩子 `xcds` | 8 · 4 · 8 | ≤ 8 的 2 的幂、整除 CU 数（构造时） | 见下 |

几个常量的来由（固定在代码里或沿用的取值）：
- 入口 WG 数：stream 档 64：以前对 16 个同窗测过（入口受本卡行量化限、不受 XGMI 限；`M_r` 512 的入口 30.2 → 22.6 µs，整层 `M_r` 128–704 bench 1.003–1.009×）；prefill 档 Pro 16 的理由见 3.1 A 折叠；Flash 的 64 是 x 改走 SDMA 时定的，依据未记录；MTP 在本任务扫过 16 对 64（±1%），留 64。
- 入口到达计数一代 +128：要大于排序 WG 数（每代由第 0 个排序 WG 补齐到 128），128 这个值任取、未调。
- 段：stream 32 个排序块、prefill 64 个：依据都未记录（每段一个 FENCE，会让本条队列串行）。
- XCD 数（钩子 `xcds`）：取设备的 XCD 数（MI300X 8、MI308X 4，默认 4）；Flash、Pro 设 8；MTP 留 4（以前在 MI308X 上调过；本任务在 MI300X 上测 8：stream ±1%、prefill `M_r` 896 / 1024 慢 6%）。MI308X 的表 `MODELS_MI308X`（建层时按 CU 数从 `DEVICES` 取）三种层都是 4。

**前提的规则名**（报错的文字以它开头；理由见 1.4 折叠「kernel 前提」）：`act one of common.ACTS (…)`、`world one of common.WORLDS (2, 4, 8)`、`H a multiple of entry.PREP_CHUNK (512)`、`ag_rs: at most entry.AG_WIDTH_MAX (15) routing columns`、`ag_rs: H a multiple of entry.AG_CHUNK (1024)`、`world one of (4, 8)`、`I a multiple of 64`、`H / world in 128-column blocks`、`stream: I at most 1024 (at most 8 workgroups of a 1 x 128 group a block)`、`decode: I / 16 >= world (a pusher a peer)`、`decode: its LDS within common.LDS_BYTES (65536)`、`prefill: H a multiple of 512`、`prefill: at most xfer.E_MAX (510) experts`、`prefill: 64 rows of H bytes within SDMA_CHUNK`、`XCDs a power of two <= 8 dividing the CUs`（构造时）；档表契约另报 `Decode …`、`Stream …`、`Prefill …` 各条。

**三个例子**（import 时会报什么、要新写什么）：

| 例子 | 会报的前提 | 要新写的，或不开的路径 | 只需写表与调参 |
|---|---|---|---|
| MTP 层（现行）：Flash 的形状只换 `E` 128、`TOPK` 3 | 前提全过 | 无：首次走到的组合（decode 的 64 列 Down WG 带尾组、3 个路由 wave 各 1 列、`E` 128 与 4 个 XCD 的大行 tile）都由 Spec 推出 | 两张表的界全部重测（1.4 折叠的表）；XCD 数留 4 |
| 假想形状：4 卡、`H` 7168、`E` 256、`TOPK` 8、`I` 576、1 个 FP8 shared | 前提全过：本卡 1792 列是 128 的倍数（也是 256 的倍数：AR 出口用 256 列单元），路由宽 9 ≤ 15，64 行 `x` = 448 KiB | 无 | decode 的 Down WG 列数由 Spec 推出（每 wave 3 列放不下 4 块，取 32 列）；要手选、要测的：列组（1792 = 7 个 256 列块，如 6 / 1）、Down H 分工（例：每 WG 128 列时每块 14 个 WG，按寄存器挑候选再测）、P 与各界 |
| Kimi K3.1 Pro TP8：`H` 3584、`E` 896、`TOPK` 16、`I` 384、8 卡、SiTU v2、2 个 BF16 shared；AR + DP | 报 `H / world in 128-column blocks`（448 列）；DP 入口报路由宽 17 > 15 与 `H` 不是 1024 的倍数；激活不在表里 | 激活表加 SiTU v2；64 列块的 Down、64 列单元的 AR 出口（推断：每 lane 1 个 bf16）；DP 另要放宽入口行尾、按 512 B 段发行；2 个 BF16 shared 要新写（层只收一个与 routed 同形状的 FP8） | R 界按 `E` 896 / `TOPK` 16 解析（R1 = M 56）；其余同上一行 |

<details><summary>部署的批 · 激活表一项 · 32 位偏移的界 · AR 落地行</summary>

- **部署的批**（`MODELS` 的行不再记，记在这里）：DeepSeek-V4.1-Flash 在 8×MI325X 上分两个 4 卡实例（luocheng25/sglang 的 `deepseek_v4.1_mi325` 分支，方案 C，两层都只读 w2h）：prefill（attention CP4）用 ag_rs 层（`max_local_tokens` 8192、最大 `M_r` 4096），decode（attention TP4）用借 ag_rs 权重的 ar 层（`max_local_tokens` 256、最大 M 256、CUDA graph 到 136）；Pro 的 decode 也是借 ag_rs 权重的 ar 层（256 / 256 / 136）；MTP 层与 Pro 其余部分的部署未知。
- **激活表一项**：限幅段 + 激活段 + kernel 名后缀 + VALU 权重；VALU 权重只用到大行 tile Gate/Up 收尾一个 `mid` 值的 VALU 数（13：scale 乘、限幅、激活），手排收尾按它把 VALU 摊到 MFMA 之间。LIMIT ≤ 0 表示不限幅，kernel 名后缀只在 LIMIT > 0 时加。
- **32 位偏移的界**：常量表里 route_sum / Y 的「≤ 0x7FFFFE00 B」是「不限长」视图的 num_records（2.3 折叠「buffer 视图与屏蔽」）：比屏蔽偏移 0x7FFFFF00 小，屏蔽的读写仍越界。
- **AR 落地行**：`I` + 16 也是 16 B 的奇数倍（`I` 是 64 的倍数，`I`/16 为偶数），直接当 Down H 的 LDS 行距，16 行的 16 B 读同样落在不同 bank。

</details>

## 2. 公共机制

### 2.1 权重布局

加载时把 MXFP4 权重转成私有的 **16 B 布局**（w1 与 w2h 都是它）：权重块 = 16 行 × 128 个 K（1 KiB），lane `16g + i` 一次读 16 B = 第 `i` 行在这个 K128 步里的第 `g` 个 K32 组（一个指数组），4 个字依次喂这个块的 4 条 MFMA（一条 MFMA 取间隔 32 的 4 段 8 个 K，激活按同一 K 序读）。
每个 K32 组的指数存成相对本行最大指数的差 `d`（上限 11，一个字装 4 个 K128 步的 `d`）；每行一个通道因子，留到收尾统一乘。解码查小表：`d` = 0–11 各一张、每张 8 项「幅值 → FP8 字节」，在寄存器里把 fp4 解成 FP8、直接当 MFMA 操作数；比本行最大组小 2^11 倍以上的组被存成 0，是全布局唯一的误差来源。

**w2h** 是 Down 读的 w2（层唯一的 w2 布局）：每个 expert 本卡 `H`/`W` 行 × 全部 `W·I` 个 K，K 按 128 组重排成 K128 步：卡 `q` 的整组 `j` 在步（整组数）·`q` + `j`；`I` 带 64 尾组时（Flash、MTP）各卡的尾组两两并进最后 `W`/2 步（卡 2t、2t+1 的尾组占步 `W`·整组数 + t 的前、后 64 个 K）。Pro 没有尾组，24 步就是自然序。

| K128 步（Flash / MTP，共 18 步） | 这一步的 128 个 K |
|---|---|
| 0–3、4–7、8–11、12–15 | 卡 0、1、2、3 的 128 组 0–3（它 `I` 切片的第 0–511 个 K） |
| 16 | 前 64 个：卡 0 的尾组（它切片的第 512–575 个 K）；后 64 个：卡 1 的尾组 |
| 17 | 前 64 个：卡 2 的尾组；后 64 个：卡 3 的尾组 |

- 片 `q` = 步 4`q`–4`q`+3 加它尾组那半步：整层单 kernel 的 Down 一个 WG 只读一片；stream 档的 Down H 按片读、片内按组合并 scale；prefill 的 Down 按步读、解码后写进 LDS。
- 尾组半块（decode 与 stream 档的 Down 直读寄存器时）：片 `z` 的尾组是 K128 步 `W`·整组数 + ⌊`z`/2⌋ 的第 `h` = `z` mod 2 半（64 个 K），这一步的另一半是另一片的尾组，本 WG 不读。lane `16g + i` 读这一步里另一个 lane 那条 16 B 的一半（8 B），喂 2 条 MFMA，激活按同样的 K 读（本片 `mid` 行的第 512 + 16`g` 起 16 个 K，一次 16 B），不补零、不多读：

  | lane 组 `g` | 读块里哪个 lane 的 16 B（16 B 布局） | 哪 8 B | 尾组里的 K（本片 64 个） | 第 1 条 MFMA | 第 2 条 MFMA | 指数差 |
  |---|---|---|---|---|---|---|
  | 0 | lane 16·2`h` + `i`（K32 组 2`h`） | 前 8 B | 0–15 | 0–7 | 8–15 | 那个 lane 的指数差字（第 ⌊步/4⌋ 字）的第 步 mod 4 字节 |
  | 1 | 同上 | 后 8 B | 16–31 | 16–23 | 24–31 | 同上 |
  | 2 | lane 16·(2`h`+1) + `i`（K32 组 2`h`+1） | 前 8 B | 32–47 | 32–39 | 40–47 | lane 16·(2`h`+1) + `i` 的那个字 |
  | 3 | 同上 | 后 8 B | 48–63 | 48–55 | 56–63 | 同上 |

  所以尾组的两条 MFMA 各收间隔 16 的 4 段 8-K（整组是间隔 32）；prefill 的 Down 经 LDS、每个 K128 步按两半各两条 MFMA（3.4 B），不用这张表。
- 显存（每层每卡）：w2h 与按 `I` 切的 TP 排法 w2 差不多大（Flash 形状 579.4 对 592.5 MiB）；层只存 w2h（`set_weights` 是集体：按 expert 分块，各卡 all-to-all 交换本卡列的行、重排 K 后转换）。

**shared expert 的 FP8**：checkpoint 的 E4M3FN 按位当 E4M3FNUZ 用（scale × 2），scale 是每行 f32，或 32×32 / 128×128 块的 E8M0（折成每行一个 2 的幂的 scale）；按读它的 kernel 预排成几种布局：

| 布局 | 谁读 |
|---|---|
| 16 行 × 64-K 的块（`shuffle_weight` 的 (16, 16) 布局） | decode 整层单 kernel 的 Gate/Up；侧流上本地的 shared GEMM（3.6 A） |
| stream 预排（16 B 布局的次序）：每个 lane 的 16 B 就是 routed 16 B 布局解码后的操作数（gate、up 两条链） | 并进 routed 的 stream Gate/Up（3.6 B），不解码、直接当 MFMA 操作数 |
| stream 预排（两链交错的次序）：一对 16 行块的两条链交错，链 x 的第 r 行是通道 32P + 8⌊r/4⌋ + 2(r mod 4) + x，每个 lane 读一个 64-K 步里连续的 16 个 K | stream 档 Down H 的 shared 块（它有自己的一份计算体，3.6 B） |
| 本卡 `H`/`W` 行 × 各卡的 `I` 片（`W` 份，各带行 scale） | 整层单 kernel 的 Down（片 z = 卡 z 的 shared w2 在本卡列上的行） |

<details><summary>三份数组 · 解码的算术 · 小表从哪来 · shared 的 FP8 · 8 B 布局与换布局后的逐位 · 显存账 · 建层时怎么转 · 两个实例只存一份</summary>

每个 expert 三份数组：

- **fp4 码**：`[N/16][K/128][4 组 g][16 行 i][16 B]`：lane `16g + i` 的一条 16 B = 第 `i` 行在这个 128-K 块里的第 `g` 个 32-K 组（K `32g..32g+31`），第 `c'` 个字（`c'` = 0–3）是 K `32g+8c'..+7`，字节 `j` 的低、高半字节是这个字 8 个 K 里的第 `j`、`j+4` 个。它就是层输入（(16, 16) shuffle）的字节位置，只差字内半字节序。
- **指数差 `d`**：`[N/16][⌈K/512⌉][4 组 g][16 行 i][4 B]`：第 `kd` 个字的字节 `b` = 第 `i` 行第 `4kd+b` 个 128-K 块第 `g` 组的 `8·d`；每个 lane 只读自己那一组，不冗余、不跨 lane 交换。
- **通道因子**：每行一个 f32，`s = 2^(cmax − 132)`（`cmax` = 本行最大指数码）。

**寄存器内解码**：fp4 = 1 位符号 + 3 位幅值 `m ∈ {0, 0.5, 1, 1.5, 2, 3, 4, 6}`，解成 FP8 值 `m · 2^(5−d)`；乘通道因子正好还原 `m · 2^(code−127)`。8 项小表「幅值 → FP8 字节」，`d` 每加 1 每项的指数域减 1；用字节置换指令查表（一条查 4 个字节）再拼符号位；两个字的半字节移位合成一次 64 位移位（每 16 B 32 条 VALU，每字单独解是 36 条）。
为什么 `d` 上限 11：0.5 在 `d = 0` 时指数域是 12，减 11 次到 1（最小正规数 `2^−7`）；再减就进非正规编码，「指数域减 1 = 值减半」不再成立。routed fp4 的 −0（半字节 8）转换时存成 +0（理由是推断：解码把符号位拼进 FP8 字节，−0 会成 0x80，即 FNUZ 的 NaN）。

**小表从哪来**：decode 与 stream 的序言把一套小表（12 张、每张 8 B）写进 LDS（decode Gate/Up 由 WG 的前 12 个线程各写一张、全 WG 共用；decode 的 Down 每个 wave 写自己的一套、只读自己写的：这套表与本 wave 量化进 LDS 的 `mid` 行由同 wave 的别的 lane 写，读之前只放一个 wave 级的 acq_rel fence（不出指令，只挡编译器把读排到写前面），不用 barrier；stream 的 Gate/Up 与 Down 只有一块 128 B 的表（16 × 8 B），每个 wave 都把整张表写一遍再读：wave 内 LDS 访问按序、别的 wave 只会写入相同的值，也不用 barrier），用时一条 VALU + 一次 8 B 的 LDS 读；stream 块 64 的 Gate/Up 为把 LDS 压到 16 KiB 改成现算；prefill 每个 lane 每个 K128 步现算一张。
代价（单卡测量）：解码 VALU 占 stream Gate/Up 时间的 15–26%；试过成对的小表索引（每行省 0.5 条，块 16 的 Gate/Up 快 0.8–1.1%），要改布局、与 dense GEMM 分叉，没用。

**w2h 与 TP 排法 w2 的数值**：w2h 的指数差按整行 `W·I` 个 K 的最大码取，解码值与 TP 排法只差 2 的幂（差 ≤ 11 的组不清零），乘通道因子后相同；前提是没有 32-K 组的码比 w2h 那一行的最大码低 11 以上、却比本片的最大码低不到 11（随机权重不会，真实权重没有核对过）。

**shared 的 FP8 怎么折、怎么排**：
- checkpoint 的 E4M3FN 按位当 E4M3FNUZ（值减半、scale × 2）时，−0（0x80，FNUZ 里是 NaN）改成 +0；输入已是 `float8_e4m3fnuz`、配按行 f32 scale 时原样用（scale 视为已乘过 2）。
- 折成每行一个 2 的幂的 scale：s = 2^⌈log2(max|v| / 448)⌉（全零行 1），元素 RNE(v/s) 成 E4M3FN 再按位转 FNUZ、scale × 2；log2 的舍入用 float64 修正成「a ≤ 448·2^k 的最小 k」；E8M0 块 scale 先把 2^(码 − 127) 乘进元素（128×128 的码铺到所属的 32×32 块）再折；按行 f32 的切片不折。
- shared w2（切片与整份）做 (16, 16) shuffle 时把 K 补到 128 的倍数，w1 不补。
- stream 预排的 shared w1：uint8 `[I/16, H/64, 2, 64, 16]`，下标 = 16 行块 rb、64-K 步 kb、链 p（0 gate / 1 up）、lane 16g + r；这 16 B 是 gate / up 块的第 r 个通道，K = 128⌊kb/2⌋ + 32g + 16(kb mod 2) + (0..15)。
- stream 预排的 shared w2：uint8 `[H/32, K/64, 2, 64, 16]`（K = `I` 补齐）：32 行对 P、load kb、链 x、lane 16g + r 的行 r 是通道 32P + 8⌊r/4⌋ + 2(r mod 4) + x，K = 64kb + 16g + (0..15)。
- stream 档 Down H 的 shared w2 行按模式来源不同：AR 层取与整层单 kernel 那份同一次 all-to-all 换来的本卡 `H`/`W` 行，反 shuffle 后按 stream Down 的 shared 布局重排；ag_rs 层从汇集的各卡切片（各带行 scale）里取本卡 `H`/`W` 行。AR 层不存整份 shared。

**8 B 布局（已删）与换布局后的逐位**：
- 8 B 布局：权重块 = 16 行 × 64 个 K；一个 lane 一次读 8 B = 第 `i` 行在这个 64-K 步里第 `g` 个 16-K 组，2 个字喂这一步的 2 条 MFMA（每条取间隔 16 的 4 段 8-K；16 B 布局每条取间隔 32 的 4 段 8-K）。以前 MTP 的 w1 与 TP 排法的 w2 用它，本任务 M3 删掉，只剩 16 B。
- 换布局不改解码出的 FP8 值（同一行的最大码、同一张小表），改的是每条 MFMA 一次合进 f32 累加器的是哪 32 个乘积，舍入点跟着变，所以一般不保证逐位，要实测。
- 每条 MFMA 收哪些 K（照代码核；`g` = lane 组，每条 MFMA 从每个 lane 组收 8 个 K）：

  | 路径 | 每条 MFMA 收的 K | 一个输出的累加链 |
  |---|---|---|
  | 旧 8 B 布局的 TP 排法 decode Down（提交 f2cf539e37 的 decode.py） | 每个 64-K 步两条：64`i` + 16`g` + 8`c` … +7（`c` = 0, 1，间隔 16） | 按 64-K 步、再按 `c` 接一条链 |
  | w2h 整层单 kernel 的 Down、stream Down H | 整组每个 K128 步四条：128`k` + 32`g` + 8`c` … +7（`c` = 0–3，间隔 32）；尾组两条，间隔 16（上一条的表） | 按 K128 步、再按 `c`（stream DP 每单元先进部分和，再乘组 scale） |
  | prefill Down（大行 tile） | 每个 K128 步四条：128`k` + 64`h` + 16`g` + 8`w` … +7（两半各两条，间隔 16：与旧 8 B 布局的 64-K 步同一分法） | 按 K128 步、半、`w`；每组先进部分和 |
  | MTP w1 的 Gate/Up（decode 档为例） | 8 B：lane `l` 读第 ⌊`l`/32⌋ 个 64-K 步里第 ⌊(`l` mod 32)/8⌋ 个 16-K 组（旧 decode.py:709）；16 B：128`k` + 32`g` + 8`c`（间隔 32） | 各 wave 管 K 的四分之一、链内按 K 步 |

- 逐位的充分条件：同一个输出的 f32 累加链里，每条 MFMA 收的 K 集合与各条的先后都相同，这与数据无关。上表两次换布局（Flash 换 w2、MTP 换 w1）都不满足，所以逐位只能靠数据：FP8 × 解码后 FP8 的乘积在 f32 里精确，若一条链上每次相加都不舍入（部分和与乘积都落在 24 位有效位里），换分组也得同一结果；有一次舍入就可能差末位。MFMA 内部 32 个乘积怎么相加、在哪里舍入，仓库里没有资料，没核。
- 两次实测，结论相反：① Flash 形状 decode 档的 Down（换 w2，旧测）：读 w2h 16 B 的整层单 kernel 对读 8 B TP 排法 w2 的两 kernel decode，M 1–16 × 4 组随机输入 × 普通 / 带屏蔽与补齐行，约 560 万个输出（136 个 token × 5120 列 × 8）0 个不同；为什么这里 0 个不同没有分析（未查：没有统计这批数据的乘积与部分和跨了几位）。② MTP 的 w1（换 Gate/Up 的 K 分组，本任务 M1，跨树逐位核对 L2a4）：Down 不变时 MTP AR 的 M6 4 组输入里 1 组、M513 3 组、M1025 / 1195 4 组都有位不同；同一次核对里 MTP DP `M_r` 1（w1 16 B，且换成整层单 kernel）对冻结基线仍逐位。两次结论不同的原因没查；可能有关的差别（推断，未验证）：MTP 换的是 Gate/Up（`K` = 5120，结果再过 SwiGLU 与按行求 amax 的量化，行 scale 差一个 ulp 会带动整行），Flash 换的是 decode 的 Down（每片 `K` = 576，加齐后只舍入成 bf16 一次）。
- 所以换形状或换布局都不能指望逐位，要跨树逐位核对；对冻结基线有保证的只有 K 分组没变的 kernel（例如 Flash AR stream 档的 kernel 与冻结基线 ISA 逐字同）。
- MTP 对冻结基线不逐位，分两份：w1 改 16 B（上一条 ②；decode 档的差别只来自它：换到 H 切后 MTP AR M6 与读同一份 16 B w1 的 TP 排法两 kernel 逐位相同）；stream / prefill 档另换了做法（从 TP 排法换到 H 切）：求和次序（Down 一次加完 `W·I` 个 K，输出的舍入次数也不同，见 1.4 折叠「舍入次数」）与 `mid` 的量化粒度（DP 按 1×128 组，冻结基线按行；AR stream 的 `mid` 仍按行、与 `row_quant_fp8` 逐位相同，只差求和次序）。Flash 换到现行 kernel 对冻结基线逐位：它在冻结基线里已经是读 w2h 的 H 切、w1 也是 16 B，现行 kernel 照搬了 `mid` 的量化与求和次序。

**显存账**（每层每卡，MiB；`memory_allocated` 实测；工作区是对称堆，见 2.3）：

| 层 | 权重 | 组成 |
|---|---|---|
| Flash：sglang 的两实例（ar 256 借 ag_rs 8192 的权重） | 共 1782 | routed w1 1149.2 + w2h 579.4 + shared 各份（ag_rs 另有整份 shared 33.8，home 卡本地算本卡行用） |
| MTP DP（独占工作区，rank 0） | 627.2 | w2h 193.1、整份 shared 33.8、stream 预排的 shared w1 5.6 / w2 2.8、整层单 kernel 的 shared 行 3.1；不存 TP 排法的 w2 |
| Pro DP | 比存 TP 排法 w2 时少 0.55 GiB | M3 起不存路由 w2 504 + 指数差 42 + 通道因子 10.5 MiB 与 shared 的 TP 排法 w2 三份；工作区不建只有 TP 排法读的缓冲（每卡另省 1.6–1.8 GiB） |
| Pro：ar 实例借 ag_rs 实例的权重（M4 起） | 两个实例只存一份 | M3 及以前 ar 实例读 TP 排法的 w2、各存一份；整个模型每卡省一份 routed 权重（设计估算约 105 GB，没实测），单节点可同时部署 ag_rs（prefill）与 ar（decode） |

**建层时怎么转**：routed 权重按 expert 分块转换，每块约 16 MiB 的 fp4 码：先反 shuffle，再转成上面的布局，写进事先按全部 expert 分配好的数组；块内的临时量（约块大小的 8 倍）放在一个私有的分配器池里，一次转换用完就整池还给设备，缓存分配器里不留会被之后的长期张量切开的空闲块。w2h 也逐块交换：每块各卡先 all-to-all 本卡列的行，再按 K 组重排、转换；16 行的权重块不跨 expert，分块的结果与一次转全部逐位相同。交换按块：每块的 fp4 字节与 E8M0 码各做一次 all-to-all，块大小由形状算出、各卡相同，各卡必须走同样的块序列（集体）；E8M0 码 255（NaN）一律拒收，routed 的码也按块查。`set_weights` 先释放旧权重（转换后的 routed、整份 shared、w2h、各 shared 行）再转新的；本卡 `I` 切片的 shared w2 交换出本卡 `H`/`W` 行后就丢掉。层输入的 E8M0 scale 是 `e8m0_shuffle` 后的 `[⌈E·N/256⌉·256, ⌈(K/32)/8⌉·8]`，N 要是 32 的倍数。私有池是 torch 的 MemPool，一次转换的各块共用一个池，没有 MemPool 时退回默认分配器。

**两个实例只存一份**：同层、同组、同卡的第二个实例（sglang：ar 实例借 ag_rs 实例）用 `weights_from` 直接读对方已转好的数组；只借本层的批会读的那些，出借方没有就在建层时报错（例：出借方 `max_local_tokens` ≤ 2 时不建 stream 的 shared w2 行，借它的 ar 层报缺这一份）。三种层的 ar 实例都借得了 ag_rs 实例（M4 起 Pro 也是：两种模式都只读 w2h；用例核过借来的层对自持层逐位）。不转换、不复制、没有集合通信，工作区各建各的。

</details>

### 2.2 量化与舍入点

`x` 按行量化：`scale` = 这一行 |x| 的最大值 / 240（E4M3FNUZ 的最大值），`q = RNE(x / scale)`，与 torch 的 IEEE 除法逐位一致；每行只求一次倒数，再用 FMA 修正（`x` 1 次、`mid` 2 次），所有量化点（前端、行量化 kernel、decode 核内、DP 入口、shared 中间步）产出完全相同的字节。
`mid` 的量化单位：decode 档按片的行（Down WG 把收到的每片 f32 `mid` 行按行量化，两种模式相同）；stream 档 AR 按行（stream Gate/Up 收尾算的与 `row_quant_fp8` 逐位相同）；DP 的 stream、prefill 档按每卡 `I` 切片的 1×128 组（Flash / MTP 5 组、末组 64 宽；Pro 3 组），组 scale = 组 amax / 240（0 取 1），Down 按片序、片内组序合并组 scale（首组乘、其后 fma）。
舍入点：prefill 档的 Gate/Up 先把 `mid` 舍入成 bf16 再量化；decode、stream 档的 `mid` 是 f32；各路径的输出舍入次数见 [1.4](#14-分档边界与确定性) 折叠。

<details><summary>修正为什么够 · 退回逐值除法 · 组 scale 怎么合</summary>

- 全零行的 scale 取 1；`|x| ≤ amax` 保证商不超过 240，不用另外限幅；`−0` 存成 `+0`。E4M3FNUZ 没有 −0、0x80 是 NaN：打包后凡是 0x80 字节（−0，或 NaN 商转出的 0x80）一律改 0x00，4 个字节一次改：mag = 每字节低 7 位，keep = (mag + 0x7F7F7F7F) & 0x80808080，结果 = mag | (packed & keep)；低 7 位非 0 才进位到第 7 位、最大 0xFE，不进位到相邻字节。
- 为什么不逐值除法：decode kernel 受 VALU 限制，逐值除法约占一个 wave 三分之一的 VALU。所以每行只求一次倒数，再用 FMA 修正（Markstein）：

```text
inv = RN(1 / scale)                 每行一次 IEEE 除法
q   = RN(v · inv)
q   = q + (v − q · scale) · inv     修正 1 次：输入是 bf16 时已与除法逐位相同（全部 bf16 值 × 全部 bf16 行最大值穷举核过）；x 的量化点用它
                                    修正 2 次：得到正确舍入的商；mid 的量化点都用 2 次（含 prefill 的 bf16 mid）
```

- **退回逐值除法**：行最大值太小、太大或含 NaN / Inf（残差可能下溢）的行：多数按行最大值（非零且 < 2^-60、≥ 2^127 或 NaN）；DP 入口按行 scale（< 2^-60、> 3e38 或 NaN）；`a8w4_row_quant_fp8` 只看 scale < 2^-64（输入约定是有限值）。「太小」的界：从它起，修正里还能决定非零 FP8 字节的中间量都是正规数，结果与 denormal 模式无关。
- 试过另一种判定、不用：乘近似倒数，把商乘 (1 ∓ 2^-20) 后两端各舍入到 FP8，相同就精确，否则整个 wave 退回逐值除法：遇到舍入平局时一行慢几 µs。
- **组 scale**：stream Gate/Up 一个 WG 管 64 个通道，组 k 的行最大由同块的两个 WG（Flash / MTP）原子合取，或由一个 8 wave 的 WG 在 WG 内合（Pro 块 64）；尾组的 WG 只用本 WG 的行最大；prefill 的大行 tile Gate/Up 一项就是一个 128 组，8 个 wave 经 LDS 合。
- **行最大的 NaN 规则**有两种：stream_prep 的量化 WG 与 DP 入口（含 decode DP 的推送者）把 |v| 的位模式按无符号数比（NaN 压过 Inf，NaN 进了行 scale，这一行随后走逐值除法）；decode AR 核内量化 `x`、`row_quant_fp8` 与各处 `mid` 用 maxnum（NaN 输给任何数）。所以「各量化点产出相同的字节」只对不含 NaN 的行成立。
- wave 内取最大：先在 16 lane 一行内用 DPP（quad_perm 异或 1、异或 2，row_ror 4、row_ror 8）取 max，再 readlane 0 / 16 / 32 / 48 合 4 行。
- bf16 舍入：gfx942 没有 f32 → bf16 指令，`mid` 舍入成 bf16 用加偏置的 RNE（bits + 0x7FFF + 第 16 位），NaN 单独出 0x7FC0，与 torch 的 `.to(bfloat16)` 逐位相同。

</details>

### 2.3 跨卡同步

各卡用 hipIpc 互相映射一组布局相同的对称缓冲（收件箱、落地区、落地槽、旗、epoch；都不缓存，只有 stream 档 DP 的落地槽在细粒度内存，3.5 B），kernel 直接读写别的卡的内存；跨卡的和一律按片序（= 卡号序）在 f32 里相加、只舍入一次。跨卡状态全在设备上、只由 kernel 推进，各卡同序调用即自动对齐，所以能被 CUDA graph 重放。对方的数据到没到，靠三种机制判断：

- **数据即旗**（整层单 kernel 的 `mid` 与出口、AR stream 档的落地区与拼列）：接收缓冲平时存哨兵（kernel 写不出的 NaN），逐字轮询到不是哨兵就是到了；收完写回哨兵，缓冲两套、按每个交换单位的奇偶字轮换。
- **epoch 旗**（DP 入口）：先写数据 → 等写落地 + barrier → 再写一个 4 B 的旗 = 本次 epoch（设备上的计数，每次调用 +1）；收方轮询到旗再读数据。旗只留最近的值，不用清。
- **SDMA 队列**（DP 的 x / `mid` 全收集与推送）：每对（本卡，对端）一条用户态队列，包由 kernel 写、写写指针、敲门铃，不经主机：POLL 在内存里轮询某个字到期望值、COPY 拷贝、FENCE 写旗；`mid` 按段边算边拷：Gate/Up 写完自己那份就给段计数加一，POLL 等段计数凑齐才 COPY、再 FENCE 对端的段旗 = epoch。

- **有界等待**：每次等待最多 10 s（某批首次 300 s），超时就放弃、置本卡粘滞错误位，这次输出作废但不挂死；错误位已置时再等只查一次；上层查到错误位后集体 `reset()`（清旗、epoch、计数与奇偶字，重填哨兵；不动 SDMA 队列，`close()` 才销毁）。
- **不会死锁**：下面的编号都指**发射号** = WG 在 grid 里的线性号（x 维变化最快），硬件按它派发；kernel 由发射号算出这个 WG 管哪块活（XCD 分组时把同一组排序块换到同一 XCD 上相邻的发射号）。① 先发后等（每个等待者在等之前已把自己要发的发出去）；② 只等发射号比自己小的 WG（哪张卡的都行）、各卡同号的 WG，或同一组的 WG（各卡上同一组号）：一组 = 发射号相邻、同时驻留得下的几个 WG，有三处：整层单 kernel 的推送者（编号最小的 `W` 个任务）与出口同一 (t, j) 的 `W` 片（3.2 A），stream Gate/Up 同一排序块的 WG（DP 为组对，3.2 B 的同步区），入口并进排序时一次 launch 的全部 WG（推的 WG 等编号更大的排序 WG 到达，至多 64 + 127 个，3.1 A）；③ WG `i` 落在 XCD `i mod n`、每个 XCD 内按发射号派发，发射号最小的未完成 WG 总在 CU 上跑：一组之前的 WG 都完成后，组里的 WG（分在不同 XCD 上，或同一 XCD 上相邻）都已上 CU，靠 ① 一起做完。③ 是硬件的派发行为，与别的进程共用 GPU 或设了 CU 掩码时没有验证，由有界等待兜底。

<details><summary>共享缓冲多大 · 同步字总表与下标 · 每种状态按（路由宽, I）一套 · 可见性 · SDMA 队列 · buffer 视图与屏蔽 · 为什么两套够 · 跨调用不覆盖 · 有界等待的计时与重置 · 一次调用的时间线</summary>

**为什么先写进对方的缓冲**：`out` 和入口的输出是每次调用传入的普通张量，不在共享映射里，别的卡寻址不到；DP 入口反过来把输出放在本卡收件箱里，消费者直接读（3.1 A 直写）。

**共享缓冲多大**（每卡；`m_max` = 建层时给的批上限，DP 为 `W` × 每卡 token 上限）：

| 缓冲 | 谁用 | 字节 | 例 |
|---|---|---|---|
| 整层单 kernel 的 `mid` 落地区与出口槽（两个奇偶；每个（路由宽, `I`）与模式一套；建层时建） | 3.2 A | 落地区 `2·W·32·槽列·I·4`（DP 的另带路由字）+ 出口槽 `2·W·32·H·4` | Flash 一套 4.1 + 5.2 MB；Pro 5.5 + 14.7 MB |
| DP 入口的收件箱 | 3.1 A | `m_max·(H + 128)`（≥ 2^31 时不建） | — |
| prefill 的 `mid` 落地槽与段计数（第一次走 prefill 档的批次才建） | 3.5 A | `W` 个槽 × 排序块上界 × 64 行 × 落地行（Flash 596 B） | Flash `max_local_tokens` 8192：526 MB |
| stream 档 DP 的落地槽（第一次走这一档的批次才建；同（`W`, `H`）各层按最大的建） | 3.5 B | `W` 个槽 × `W`·min(`max_local_tokens`, stream 上界)·槽列 × 行距 | Flash ≥ 1120：78 MB；Pro ≥ 576：103 MB |
| AR stream 档的落地区与出口收件箱（两套；每个（路由宽, `I`）一套；建层时建） | 3.5 C | 落地区 `2·W·T·槽列·(I + 16)` + 收件箱 `2·W·T·本卡列·2`（`T` = min(`W`·`max_local_tokens`, 子批上限)；收件箱按单元排，单元宽不影响总量） | Flash ≥ 704：89 + 55 MiB；MTP ≥ 1024：74 + 80 MiB；Pro 256：87.5 + 56 MiB（≥ 352：120 + 77 MiB） |
| 推送落地块、x 定序区（第一次用到时建） | 3.5 A、B | `max_local_tokens`·`H`·2；约 `max_local_tokens`·`H` | Flash 8192：84 MB、42 MB |
| 旗、epoch、计数、奇偶字 | 各 kernel | 按 tile / 单元数，KB–MB 级 | — |

- M4 删掉了只有 TP 排法读的三块（decode 交换的收件箱、`moesum_lamport` 的收件箱与 landing、`Down_tp` 的缓冲）：Pro AR 改建上表的 AR 状态，`max_local_tokens` 256 时每卡省约 0.29 GB、4096 时约 1.17 GB，换来 AR 状态约 0.17 / 0.23 GB（含 decode 档的 0.02 GB；设计估算，没实测）。
- 建层后才第一次用到的缓冲（落地槽、推送落地块、x 定序区，连同 SDMA 队列与旗区）是各卡一起的集体分配，不能放进 CUDA graph 捕获：第一次用到它们的批次在捕获里时，层在任何集合操作之前抛 RuntimeError（先在捕获外跑一次，或 `prepare`）。AR 的状态都在建层时建，所以 AR 不跑 `prepare` 也能捕获。
- 建与发布：对称堆的缓冲先填初值（哨兵 / 0）并同步，再发布 IPC 句柄（句柄一发布对端就可能写进来；例：入口旗发布前清零，各旗第一次等的是 epoch 1）。
- 共享：通信器与工作区按键引用计数，通信器键 =（组的 id, gloo 组的 id, 设备号），工作区键 =（通信器键, `H`, `W`·`max_local_tokens`）；第一个实例 acquire 时建（集体），最后一个 release 时才关（集体）。
- SDMA 读写的缓冲都在工作区的 hipIpc 堆上、不用 VMM 内存，所以推送源 stage（bf16，按 home 卡分块）常驻堆上，不是每次调用的临时张量。地址表 gtab / gptab 的第 0 行（各卡落地槽的地址）在 prefill 的落地槽建好之前是 0，建好时原地写入：之前录下的 launch（x 发包、推送，含 CUDA graph 里录的）持有的是表的地址。

**同步字总表**（照 host.py 的工作区与各 kernel 读出；「共享」= 在对称堆里、各卡可写，「本卡」= 只有本卡读写）：

| 同步字 | 在哪 | 谁写 | 谁读 / 等 | 每次调用怎么推进 | `reset()` |
|---|---|---|---|---|---|
| 整层单 kernel 的落地区、出口槽 + 奇偶字 | 落地区 [奇偶, 源卡, 32·槽列 行, `I`] f32、出口槽 [奇偶, 源卡, 32, 本卡列/16, 片, 16] f32（共享，平时哨兵）；奇偶字每个 Gate/Up 任务、每个 Down WG 一字（本卡） | Gate/Up 任务先把本卡落地区另一套、各源卡的同一字写回哨兵，再把 `mid` 写穿进各卡落地区的 [奇偶, 本卡, …]；Down WG 把本片 partial 写穿进出口槽（DP 只写 home 卡的） | Down WG 逐行轮询落地区 [奇偶, 片 z]，读完不写回；出口逐字轮询出口槽里各片，收完写回哨兵（decode 错误位） | 每个任务 / WG 末尾线程 0 把自己的奇偶字异或 1；同一 token 的写方与读方每次调用都翻，各卡同一 token 的调用次数相同，所以跨卡一致 | 重填哨兵，奇偶字清零 |
| 整层单 kernel DP 版的入口旗 + 调用计数、路由字 | 入口旗每来源行一字（共享，0 起）；调用计数每个 Gate/Up 任务与每个推送者一字（本卡）；路由字在落地区之后 [奇偶, 32, 2·槽列]（平时哨兵） | 推送者写穿 x 行后发旗 = 这一行的计数 + 1；token 的首个任务把路由写进本卡路由字的第「奇偶字」套 | 各任务等自己来源行的旗（入口错误位）；Down WG 轮询路由字（decode 错误位） | 每个任务 / 推送者做完自己那一行就把计数加 1（核内不能改共用的计数：后派发的 WG 会读到加过的值） | 清零，路由字重填哨兵 |
| AR stream 档的落地区、出口收件箱 + 奇偶字 | 落地区两套 [奇偶, 源卡, T·槽列 行, `I` + 16 B]（Flash / MTP 592 B、Pro 400 B；平时哨兵）、收件箱两套 [奇偶, 源卡, T·每 token 单元数, 2·单元宽 B]（Flash / MTP 5 个 256 列单元、512 B，Pro 7 个 128 列单元、256 B；平时全 1）；落地区的奇偶字与到达计数、每单元一个奇偶字（本卡） | Gate/Up 把 FP8 `mid` 与行 scale 按路由行写穿进各卡落地区；出口把本卡列的路由和写穿进其余各卡的收件箱 | Down H 按片读落地区，查到哨兵整片重读（入口错误位）；出口逐字轮询收件箱（求和错误位），收完写回全 1 | 出口把本 token 在本卡落地区的行写回哨兵、翻单元奇偶；每个 WG 到达计数 + 1，最后到的翻落地奇偶 | 重填，奇偶字与计数清零 |
| DP 入口的旗 + epoch | 入口旗区（共享：数据旗 [推的 WG][来源卡]、路由旗 [推的 WG][来源卡]、行段旗 [行段][来源卡][推送 WG]）；epoch 每个推的 WG 一字 + 排序到达计数一字（本卡） | 推的 WG 写穿数据后发旗 = 本次 epoch；推送 WG 发行段旗（值 = 入口存回的 epoch） | 各卡 wave 0 等齐；排序 WG 等路由旗；Gate/Up 等行段旗 | 推的 WG 收尾存回（先等本代到达计数凑满 128） | 清零 |
| stream Gate/Up 收尾量化的同步区 | 层私有：每个排序块 160 字（到达计数 + 行最大的两个半区） | 同块各 WG 原子 max 行（组）最大，wave 0 到达 | 等计数到本代起点 + 16 | 每代固定 +16（首个 WG 补齐）；首个 WG 清另一个半区给下一代 | 不清：计数自定界，超时后照常前进 |
| H 切的段旗、推送旗、x 旗 + epoch | 旗区（共享，按 `W` 排：段旗 [来源卡][段]、推送旗 [列组][来源卡]、x 旗 [来源卡]）；epoch 一字（本卡，与 DP 入口的 epoch 是两个字） | 对端 SDMA 的 FENCE 包写：段旗、推送旗 = 本次的 e；x 旗 = (e, 已到行数) | Down 等段旗，Y 等推送旗，Gate/Up 按项等 x 旗 | 每次调用 +1，由 `mid` 的发包者存回；各 kernel 读写哪个值见下表 | 清零 |
| 段计数 | 本卡 | Gate/Up 写完自己那份就给所在段的计数加 | SDMA 的 POLL 包（不设重试上限：段计数由本卡 Gate/Up 写，它的等待超时后仍照常计数） | prefill：`mid` 发包 kernel 开头清零；stream：入口的排序 WG 0 在各卡路由到齐后清零（那时各卡都已过上一次的 Y） | 清零 |
| SDMA 队列的写指针与完成栅栏 | 设备上的指针页（本卡） | 发包者写包、写写指针、敲门铃 | 下一次发包前先等本队列空闲（有上限，超时置入口错误位、这次不发包） | 每批推进一次 | 不动 |
| gateup_lm 的取票计数 | 层私有：每个 XCD 队列一字 + 取完票的 WG 数 | WG 原子取票（空了去偷别的队列） | — | 每次 launch 末由最后一个取完的 WG 清零 | 不清 |

**旗区与地址表的下标**（int32 字）：
- DP 入口旗区：数据旗 F[w][s] 在 w·`W` + s（w < 256），其后 `W` 字空着；行段旗从 257`W` 起，[(c·`W` + s)·NP + j]（行段 c、来源卡 s、推送 WG j，至多 512 字）；路由旗 R[w][s] 从 257`W` + 512 起，w·`W` + s；共 513`W` + 512 字。epoch 缓冲 288 字：epoch[w] 在 w < 256，排序到达计数在字 256、独占一条 128 B 行。
- 整层单 kernel DP 版的入口旗：每个（路由宽, `I`）一块 32 字的对称堆，来源卡 p 的第 i 行（i < 32/`W`）在字 p·(32/`W`) + i（p = t // `M_r`，i = t − p·`M_r`），值 = 这一行的调用计数 + 1，再 & (2^30 − 1)。
- H 切旗区（每卡 `W`·1024 + 10`W` 字）：段旗 [s·1024 + c]（每张来源卡一次调用至多 1024 段，执行器断言）；done 旗在 `W`·1024 + s（现在没有 kernel 等它）；推送旗在 `W`·1024 + `W`·(1 + g) + s（g < 8）；x 旗在 `W`·1024 + 9`W` + s。
- 段计数 int32 [1024 + 落地槽行数 / 64]：前 1024 个是段计数，其后每个 64 行排序块一个（prefill H 切的块计数）；独立的堆，建时清零、只建一次（stream 与 prefill 要的大小相同）。
- 大行 tile Gate/Up 的取票计数 int32 [16 × 9]：队列 x 的计数在字 16x（相隔 64 B），取完票的 WG 数在字 16·XCD 数；末个取完的 WG（旧值 = CU 数 − 1）用原子交换把这 XCD 数 + 1 个字清零；取到的（队列, 项）由线程 0 写进 tile map 前缀和用过、已空闲的 wave 合计字，再给各 wave 读。
- 地址表都是 int64 `[行, W]`、按 int32 视图传：qtab = [收件箱, 旗]；etab = [各卡入口收件箱, decode 入口旗]；gtab = [落地槽, 旗区]；gptab = [落地槽, 推送落地块, 旗区]（推送读第 1、2 行）；htab = [stream 落地槽, 旗区]；xtab = [行表, 需求表]；整层单 kernel 的 ltab / xtab 是 `[W]`；AR 的 ptab 见 3.2 B 折叠。

**本调用的 H 切 epoch**（DP 的 stream 与 prefill 档；本卡一字，记作 E；本次的值 e = 调用开始时存的 E + 1；比较都按回绕差，旗值落后于期望才算没到）：

| kernel（按流上的先后） | 读 E | 写进包或等的值 | 何时存回 E |
|---|---|---|---|
| prefill：x 发包 `xag_sdma` | E（还是上次的） | 每段 FENCE 对端 x 旗 = (e, 本卡已发行数)（e 在高位、行数在低 20 位） | 不存 |
| prefill：`mid` 发包 `midag_sdma` | E（还是上次的） | 清零段计数；每段 POLL 段计数 → COPY → FENCE 对端段旗 = e | 包写完、各 wave 读过 E 之后由线程 0 存 e |
| stream：Gate/Up 里的发包 WG | E（还是上次的） | 同上（段计数由入口的排序 WG 0 清零） | 同上（同一 kernel 的计算 WG 不读 E） |
| prefill Gate/Up `gateup_lm128_rs_g128` | e（发包已存回） | 等各来源卡的 x 旗 −（e, 0）≥ 本项 expert 的需求行数 | — |
| Down（prefill `down_lm*`、stream `down_stream_h_*_g128`） | e | 等各对端的段旗 = e | — |
| 推送 `sum_push`、`sum_push_g1` | e | FENCE 对端推送旗（列组 0 / 1）= e | — |
| Y `hsplit_y`、`hsplit_y_s` | e | 等各对端的推送旗 = e | — |

x 发包排在 `mid` 发包之前、自己不存，所以两者给同一次调用用同一个 e；之后的 kernel 在同一条流上排在发包之后，读到的已是 e。DP 入口（路由旗、数据旗、行段旗）用入口自己的 epoch（同步字总表「DP 入口的旗 + epoch」一行），与这一字无关。

**每种状态按（路由宽, `I`）一套**：Flash 与 MTP 的层同（`W`, `H`）时共用工作区，整层单 kernel 的状态（DP 与 AR 各一套）与 AR stream 档的落地区都按（路由宽, `I`）分开建：调用计数按（行·槽数 + 槽）编号、槽数随路由宽变，混用会串号（等不到的旗值 → 超时）；落地区尺寸按路由宽，混用会越界。H 切的 DP 缓冲（落地槽、x 定序区）则按同（`W`, `H`）各层里最大的建，各层的槽步长仍按自己的。

**可见性**：写穿 = 系统级缓存策略（写直达目标内存、读绕过 cache）；gfx942 有 8 个 XCD、L2 各自独立，所以跨卡、以及同一次 launch 里跨 XCD 传的数据都用写穿。发布 = 数据写出 → 等本 wave 访存计数归零 → WG barrier → 系统级写旗；获取 = wave 0 系统级轮询旗 → barrier → 系统级读数据。数据即旗没有旗也没有 fence：一个 16 B 的包可能分几次落地，所以每个字（或半字）都单独查是不是哨兵；算出的值恰好是哨兵时改发另一个 NaN。哨兵：整层单 kernel 用 0xFFFFFFFF（f32 NaN），算出的值恰好是它时改发 0x7FFFFFFF；DP 的路由字存 id + 1（屏蔽的 −1 存成 0，避开哨兵），权重位恰好等于哨兵时同样改发 0x7FFFFFFF。落地槽是 SDMA 的拷贝源、SDMA 从内存读，所以 Gate/Up 写落地槽用系统级写；每个 WG 先等写完 + b，再由 wave 0 给段计数原子 +1（每 WG 一次，不让各 wave 争同一个计数字）；X 写 stage 也用系统级写（推送的源）。

**SDMA 队列**：每个对端一条 KFD 用户态队列（SDMA 4.4.2 包），各用一个不同的 xGMI 引擎（引擎号 2 … 1 + 引擎数）：优先取 KFD 拓扑 io_links 推荐给这条链路的，没有就取第一个空闲的；MI308X（80 CU，`DEVICES` 的 `sdma_engines`）只用 2 / 4 / 6 号（实测奇数号引擎从不执行 kernel 写门铃提交的包，队列落后一次就让旧提交的 POLL 对上新一代段计数、永远错位），对端多于 3 个时几条队列共用一个引擎（同引擎的队列互不阻塞：一条卡在 POLL 时另一条照常执行），仍优先取推荐的；环与指针页从设备的 coarse-grained 全局池按不缓存分配。门铃页由 ROCr 在本设备建第一个队列时映射，所以建队列前这张卡必须已经跑过一个 kernel（构造时先 fill 一次并同步）。环 64 KiB，每个包占 32 B 的槽（COPY_LINEAR 7 字 + 1 个 NOP、FENCE 4 + 4、POLL 6 + 2），一次提交补到 64 B 的倍数，放不下时先用 NOP 填满到环尾再从 0 起；指针页 4 KiB：写指针在 0、读指针在 64、DONE 在 128；每次提交的最后一个 FENCE 把新写指针写进 DONE，「DONE == 当前写指针」就是队列空闲。提交的发布次序：包系统级写进环 → 等写完 → lane 0 系统级写指针页里的写指针 → 等写完 → 写门铃 → 等写完。

**buffer 视图与屏蔽**：buffer 描述符由 64 位地址直接拼：stride 0、num_records = 字节数、第 4 字 flags 0x27000（与 FlyDSL 在 CDNA 上的取值相同）。屏蔽的 lane 统一用偏移 0x7FFFFF00：它越过所有视图的 num_records，读回 0、写被丢弃，条件读写与 SDMA 包的条件写都靠它、不用分支；要「不限长」的视图（prefill Down 的落地槽、route_sum 与拼列出口读 routes）把 num_records 设成 0x7FFFFE00，屏蔽偏移仍越界。条件读写把屏蔽条件参数放在偏移之前：调用处先算条件、后算偏移，保持追踪出的 op 次序（等价重构时不要调换）。按 expert 取字节的视图（屏蔽路由的 0 字节视图）先把 expert id 当无符号数零扩展成 64 位再乘：id < 0 时 num_records 取 0、读回 0；符号扩展会让 LLVM 先等 id 读回来，才发本应在这个视图之前发出的读。缓存策略位：系统级 = 17（sc0 | sc1）；decode、stream Gate/Up、Down H 的 routed 权重读用 2（非临时）；shared 权重读用哪些位由表行的 AUX 字段给。

**数据即旗为什么两套缓冲就够**：本卡第 `n` 次调用写对方的缓冲 `b`，同一交换单位下次写同一套 `b` 是第 `n+2` 次；中间第 `n+1` 次本卡收到了对方的数据，而对方发它时自己第 `n` 次的 kernel（含写回哨兵）已经结束。前提：每次调用每张卡都从每个对方收到数据（AR 天然满足；DP 要 `M_r ≥ 1`）。整层单 kernel 的落地区复位为什么不抢先：本卡落地区 [另一奇偶, q, 行] 是卡 q 上一次写的，本卡的 Down 上一次已经读完；卡 q 下一次再写它之前要先跑完自己的上一次，而那一次的出口要等本卡这一片的 partial，这一片读的是本卡这次写的值，复位写在值之前发出。

**跨调用不覆盖：epoch 协议与 H 切的缓冲**：
- DP 入口：下次写对方收件箱之前，本次出口（Y 等齐各对端的推送，或 decode 的出口）必已收齐对方的数据，而对方是在读完本次入口输出之后才发的（读它的排序、Gate/Up 与侧流 shared 都在发送的 kernel 之前结束）。
- 排序并进入口：路由旗按（推的 WG，来源卡）各一字、每次调用都写；推的 WG 改 epoch（存回）之前要先等本卡的排序 WG 都到达：到达计数每次调用正好加 128（第 0 个排序 WG 补齐），推的 WG 在发路由旗之前读到的计数就是本代起点，所以不需要清零，graph 重放与超时后照常对齐。推的 WG 必须等排序 WG 都到达才存回 epoch：排序 WG 拿「各推的 WG 存的 epoch + 1」作要等的路由旗值，早存回的话后读的排序 WG 会算成 e + 1、永远等不到。
- 落地槽的本卡槽（本卡 Gate/Up 写、本卡 SDMA 拷给对端）：prefill 下一次的 Gate/Up 排在发包 kernel 之后，而发包 kernel 先等本卡每条队列空闲；stream 档发包并进 Gate/Up，计算 WG 不等发包 WG，靠的是本卡上一次的 Y 已等齐各对端的推送旗：对端的推送排在它的 Down 之后，那次 Down 等过本卡每一段的段旗（FENCE 在同一队列的 COPY 之后）（推断，没有记录）。
- 落地槽的对端槽、推送落地块：对端下一次写之前，它上一次的 Y 已等到本卡的推送旗，而本卡的推送排在本卡读它的 Down 之后（同一条流）。
- stage（X 写，本卡的推送从它拷走）：调用返回时本卡的推送可能还在读它；下一次的 X 排在 Down 之后，Down 等对端下一次的段旗，下一次的发包者也先等本队列空闲。
- x 定序区：本卡按序排好的 x 行在下一次调用里先于发包 kernel 被重写；那时本卡上一次的 x 包已执行完（同一条队列里 x 包排在 `mid` 包之前，对端上一次的 Down 等到了本卡的段旗）。
- prefill 的 `mid` 发包不等队列空闲、直接追加在 x 发包之后：它开头清零段计数是安全的（本次 x 发包已等过队列空闲，上一次的 POLL 都已执行完），清零后先等写完 + b 再写包，POLL 不会读到旧计数；推送同样只追加、不等空闲。

**有界等待的计时、预热与重置**：
- 计时用 gfx942 的 100 MHz 计时器：kernel 的等待上限以 1024 个 tick（约 10.24 µs）为单位，层把秒数换成 max(1, ⌈秒 × 1e8 / 1024⌉)；每轮比较（现在 − 起点）>> 10 与上限，轮询之间休眠 2（整层单 kernel 等 `mid` 行首字时 4，其余 1）；错误位已置时上限取 0（只查一次）。
- `prepare` 先跑 eager 的批、再以捕获档跑 graph 窗口内的批，然后同步、在 gloo 组上 all_gather 各卡错误位；有卡超时就 `reset()` 后整轮重跑一次，第二次仍超时抛 RuntimeError。预热批：`x` 全 0；token i 的槽 j 路由到 expert (i·`TOPK` + j) mod `E`、权重 1/`TOPK`，shared 列 id = `E`、权重 1；DP 各卡取全局批的第 [rank·t, rank·t + t) 行（各卡 token 号不同，expert 均匀铺开）。
- `reset()`：同步 + gloo barrier → 重填哨兵、清旗 / epoch / 计数 / 奇偶字 → 同步 + barrier，两道 barrier 保证重置期间任何卡都没有 kernel 在跑。`close()`：SDMA 队列在同步 + barrier 之后才销毁；构造时自建的 gloo 组先在组上 barrier 再销毁。
- `weights_from` 的检查（同层、同组、同卡）在任何集合通信之前做，各卡判断相同，出错时各卡一起报错；`comm_dtype` 只校验取值（fp8 / bf16）、不起作用：跨卡送什么由档定（2.2）。

**一次调用里的跨卡同步：时间线**（stream 档 DP 的块 64，环节最全的一种；「→ 对端」= 写进对端卡，「等」= 有界等待，超时置入口错误位）：

```text
入口 + 确定性排序（一次 launch，3.1 A）
  推的 WG    路由写穿各卡（含本卡）→ 路由旗 → 各卡
             本卡行量化，首 1 KiB 写穿对端 → 数据旗 → 对端；等各卡同号 WG 的数据旗
             等本卡排序 WG 到齐（到达计数满一代 128）→ 存回 epoch
  排序 WG    等各卡全部推的 WG 的路由旗 → 到达一次 →（WG 0）清零段计数 → 确定性排序、写紧凑起点
Gate/Up（块 64，入口只发首块）
  推送 WG    本卡行的其余各行段写穿对端 → 行段旗 → 对端
  发包 WG    等本卡各队列空闲 → e = epoch + 1 → 每条队列每段 [POLL 段计数 → COPY → FENCE 段旗 = e → 对端] → 存回 e
  计算 WG    每个行段首次读激活前等行段旗 → 主循环 → 合行（组）最大 → 量化写进本卡落地槽 → 段计数 + 1
Down H       等对端卡下一块所在段的段旗 → 本卡列 → routes
X            对端卡 token 的路由和 → stage
推送（1 个 WG）  每条队列追加 [COPY stage 的块 → 对端推送落地块，FENCE 推送旗 = e → 对端]
Y            本卡 token 的本卡列；等对端卡的推送旗 → 推来的列写进 out
```

</details>

## 3. 从前往后：各步的 kernel

按一次调用的先后：3.1 ① 前端 → 3.2 ② Gate/Up → 3.3 ③ 行量化 → 3.4 ④ Down → 3.5 ⑤ 跨卡求和 → 3.6 shared。每张卡片：用在哪 → 输入 → 输出 → 任务划分（变体表、grid、例子；每个变体行下面折叠着它的完整流程）→ 数据放置 → 流水线 → 关键设计，理由与实测在末尾折叠里；占用取自编译产物（寄存器 → 每 SIMD 最多几个 wave：每 SIMD 512 个寄存器、按 8 个一档分配，至多 8 个 wave；LDS 每 CU 64 KiB），全表见[第 4 节](#4-资源与占用一览)；grid 例里「一轮」= 全部 WG 能同时驻留（MI300X 304 个 CU）。

图例（第 3 节各图通用）：首行「常量：」写这张图那个形状的取值；`for x = a … b` 是循环（带起止），循环体缩进；`→` 必要先后；`|` 穿插、不定精确顺序；「等 X」= 用之前等异步读 X 到达（编译器按数据依赖插入的等待也写出来）。
`[条件]` = 只在条件成立时做：写在行首（缩进与开头的 `→`、`|` 之后）时管这一行余下的步骤和它缩进更深的续行，写在行中时只管紧跟的一步。
`b` = WG barrier：各 wave 先等自己的 LDS 读写完成再会合，不等全局读。
「等写落地」= 等本 wave 发出的全局读写全部完成（跨卡 / 跨 WG 发布前用）；写穿 / 系统级读 = 绕过 cache 直达内存；「有界等待」= 轮询间短暂休眠，超时放弃并置错误位，错误位已置时只查一次（2.3）。
越过最后一个迭代的预取 / 解码 / 写入跳过；多角色 kernel 每个角色一段；缓冲生命周期（为什么一个 b 够）放在用到它的那节折叠里。

### 3.1 前端

#### A. DP 入口

- **用在哪**：DP 的 ① 之前（三种层的 DP 都是）：stream 档的入口并进确定性排序，标签 `a8w4_quant_ag_stream_sort_det`，块 64 的批（DP 表末个 stream 行，入口只发首块）为 `a8w4_quant_ag_stream_head_sort_det`；prefill 档的入口 `a8w4_quant_ag_pq_head`（本卡行已由主流先量化，`x` 走 SDMA，它只推 scale 与路由）。decode 档的入口并进整层单 kernel（[3.2 A](#a-整层单-kernel)）。
- **输入 → 输出**：本卡 `x` bf16 `[M_r, H]` 与路由 `[M_r, 槽列]` → 每卡收件箱里都有全部 `M` 行的 `xq` FP8 `[M, H]`、`xs` f32 `[M]` 与路由（消费者的布局：四个区相接，第 `r` 卡的行在各区的 `[r·M_r, (r+1)·M_r)`）；stream 档另出确定性排序的结果与每块的紧凑起点（[3.1 B](#b-排序与量化)）。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>stream 档，4 卡</td><td>Flash <code>M_r</code> 5–400、MTP 5–213（块 16 / 32）</td><td>4（寄存器，Flash 也受 LDS）</td><td>Flash 107 → 4 / MTP 104 → 4</td><td>15.8 / 8.8 KiB</td><td>推的 WG：4 行 × <code>H</code> 列，各 WG 轮流取组；排序 WG、shared 行 WG 同 3.1 B 的确定性排序</td><td>4</td><td>1 → 4</td><td>推的 WG 4×1；排序 WG 不按输出切</td><td>推的 WG：这一组的一行；排序 WG：每线程一条路由</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP（stream 档，块 16 / 32） · 主路径</summary><pre>常量：W = 4，M_r = 256：64 个推的 WG（每 WG 一组 4 行，wave i 管第 i 行；一行 5 个 1 KiB 行段），28 个排序 WG（每个管 1 段 256 条路由），4 个 shared 行 WG
推的 WG
  读本 WG 的 epoch（本次 e = 存的 + 1）与各卡收件箱、旗的地址 | 读排序到达计数（本次一代的起点）→ 等
  发读这一行的路由 id、路由权重 → 等 → 写穿本卡与其余 3 张卡收件箱的路由两个区
  → 等写落地 → b → 线程 0 在每张卡（含本卡）置 RF[w][本卡] = e
  发读 x 行 → 等 → 行最大值 → scale、倒数（[极端行] 这一行逐值除法）
  for 行段 c = 0 … 4
    量化 → 写本卡收件箱的 xq 区 | 写穿其余 3 张卡收件箱的 xq 区（同一行号；从本卡 +1 号卡起）
  → 写本卡收件箱的 xs | 写穿其余 3 张卡的 xs
  等写落地 → b → 线程 0 在其余 3 张卡置 F[w][本卡] = e
  → wave 0 有界等待本卡上 3 张来源卡的 F[w][s] 到 e → b
  → wave 0 有界等待排序到达计数到起点 + 128 → b → 线程 0 存回 e
排序 WG 与 shared 行 WG（排在推的 WG 之后）
  wave 0 读各推的 WG 的 epoch（本次值 = 存的 + 1）→ 有界等待本卡的 RF[w][s] 到本次值（lane 一次读一张来源卡的字）→ b
  → 线程 0 到达一次（第 0 个加 129 − n、其余加 1：一代共 128）
  → [排序 WG 0] 清零 mid 全收集的段计数（各卡都已过上一次调用的 Y）
  → [排序 WG] 照 3.1 B 的确定性排序排序（路由用系统级读），另写各块的紧凑起点 | [shared 行 WG] 写 shared 块的排序行</pre></details></td></tr>
<tr><td>stream 档块 64，4 卡</td><td>Flash <code>M_r</code> 401–1120、MTP 214–960</td><td>同上</td><td>同上</td><td>同上</td><td>同上</td><td>4</td><td>1 → 4</td><td>同上</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP（stream 档，块 64） · 主路径 + Ⓐ 只发首块</summary><pre>常量：W = 4，M_r = 256：64 个推的 WG（每 WG 一组 4 行，wave i 管第 i 行；一行 5 个 1 KiB 行段），28 个排序 WG（每个管 1 段 256 条路由），4 个 shared 行 WG
推的 WG
  读本 WG 的 epoch（本次 e = 存的 + 1）与各卡收件箱、旗的地址 | 读排序到达计数（本次一代的起点）→ 等
  发读这一行的路由 id、路由权重 → 等 → 写穿本卡与其余 3 张卡收件箱的路由两个区
  → 等写落地 → b → 线程 0 在每张卡（含本卡）置 RF[w][本卡] = e
  发读 x 行 → 等 → 行最大值 → scale、倒数（[极端行] 这一行逐值除法）
  for 行段 c = 0 … 4
    量化 → 写本卡收件箱的 xq 区 | [c = 0] 写穿其余 3 张卡收件箱的 xq 区（同一行号；从本卡 +1 号卡起） ◀Ⓐ
  → 写本卡收件箱的 xs | 写穿其余 3 张卡的 xs
  等写落地 → b → 线程 0 在其余 3 张卡置 F[w][本卡] = e
  → wave 0 有界等待本卡上 3 张来源卡的 F[w][s] 到 e → b
  → wave 0 有界等待排序到达计数到起点 + 128 → b → 线程 0 存回 e
排序 WG 与 shared 行 WG（排在推的 WG 之后）
  wave 0 读各推的 WG 的 epoch（本次值 = 存的 + 1）→ 有界等待本卡的 RF[w][s] 到本次值（lane 一次读一张来源卡的字）→ b
  → 线程 0 到达一次（第 0 个加 129 − n、其余加 1：一代共 128）
  → [排序 WG 0] 清零 mid 全收集的段计数（各卡都已过上一次调用的 Y）
  → [排序 WG] 照 3.1 B 的确定性排序排序（路由用系统级读），另写各块的紧凑起点 | [shared 行 WG] 写 shared 块的排序行</pre></details></td></tr>
<tr><td>stream 档，8 卡</td><td>Pro <code>M_r</code> 3–200（块 16 / 32）</td><td>3（寄存器）</td><td>133 → 3</td><td>15.8 KiB</td><td>同上</td><td>4</td><td>1 → 3</td><td>同上</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro DP（stream 档，块 16 / 32） · 主路径 + Ⓑ 8 卡</summary><pre>常量：W = 8，M_r = 128：32 个推的 WG（每 WG 一组 4 行，wave i 管第 i 行；一行 7 个 1 KiB 行段），28 个排序 WG（每个管 1 段 256 条路由），4 个 shared 行 WG ◀Ⓑ
推的 WG
  读本 WG 的 epoch（本次 e = 存的 + 1）与各卡收件箱、旗的地址 | 读排序到达计数（本次一代的起点）→ 等
  发读这一行的路由 id、路由权重 → 等 → 写穿本卡与其余 7 张卡收件箱的路由两个区 ◀Ⓑ
  → 等写落地 → b → 线程 0 在每张卡（含本卡）置 RF[w][本卡] = e
  发读 x 行 → 等 → 行最大值 → scale、倒数（[极端行] 这一行逐值除法）
  for 行段 c = 0 … 6 ◀Ⓑ
    量化 → 写本卡收件箱的 xq 区 | 写穿其余 7 张卡收件箱的 xq 区（同一行号；从本卡 +1 号卡起） ◀Ⓑ
  → 写本卡收件箱的 xs | 写穿其余 7 张卡的 xs ◀Ⓑ
  等写落地 → b → 线程 0 在其余 7 张卡置 F[w][本卡] = e ◀Ⓑ
  → wave 0 有界等待本卡上 7 张来源卡的 F[w][s] 到 e → b ◀Ⓑ
  → wave 0 有界等待排序到达计数到起点 + 128 → b → 线程 0 存回 e
排序 WG 与 shared 行 WG（排在推的 WG 之后）
  wave 0 读各推的 WG 的 epoch（本次值 = 存的 + 1）→ 有界等待本卡的 RF[w][s] 到本次值（每次至多读 4 个来源卡的字，读两次）→ b ◀Ⓑ
  → 线程 0 到达一次（第 0 个加 129 − n、其余加 1：一代共 128）
  → [排序 WG 0] 清零 mid 全收集的段计数（各卡都已过上一次调用的 Y）
  → [排序 WG] 照 3.1 B 的确定性排序排序（路由用系统级读），另写各块的紧凑起点 | [shared 行 WG] 写 shared 块的排序行</pre></details></td></tr>
<tr><td>stream 档块 64，8 卡</td><td>Pro <code>M_r</code> 201–576</td><td>同上</td><td>同上</td><td>同上</td><td>同上</td><td>4</td><td>1 → 3</td><td>同上</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro DP（stream 档，块 64） · 主路径 + Ⓐ 只发首块 + Ⓑ 8 卡</summary><pre>常量：W = 8，M_r = 128：32 个推的 WG（每 WG 一组 4 行，wave i 管第 i 行；一行 7 个 1 KiB 行段），28 个排序 WG（每个管 1 段 256 条路由），4 个 shared 行 WG ◀Ⓑ
推的 WG
  读本 WG 的 epoch（本次 e = 存的 + 1）与各卡收件箱、旗的地址 | 读排序到达计数（本次一代的起点）→ 等
  发读这一行的路由 id、路由权重 → 等 → 写穿本卡与其余 7 张卡收件箱的路由两个区 ◀Ⓑ
  → 等写落地 → b → 线程 0 在每张卡（含本卡）置 RF[w][本卡] = e
  发读 x 行 → 等 → 行最大值 → scale、倒数（[极端行] 这一行逐值除法）
  for 行段 c = 0 … 6 ◀Ⓑ
    量化 → 写本卡收件箱的 xq 区 | [c = 0] 写穿其余 7 张卡收件箱的 xq 区（同一行号；从本卡 +1 号卡起） ◀ⒶⒷ
  → 写本卡收件箱的 xs | 写穿其余 7 张卡的 xs ◀Ⓑ
  等写落地 → b → 线程 0 在其余 7 张卡置 F[w][本卡] = e ◀Ⓑ
  → wave 0 有界等待本卡上 7 张来源卡的 F[w][s] 到 e → b ◀Ⓑ
  → wave 0 有界等待排序到达计数到起点 + 128 → b → 线程 0 存回 e
排序 WG 与 shared 行 WG（排在推的 WG 之后）
  wave 0 读各推的 WG 的 epoch（本次值 = 存的 + 1）→ 有界等待本卡的 RF[w][s] 到本次值（每次至多读 4 个来源卡的字，读两次）→ b ◀Ⓑ
  → 线程 0 到达一次（第 0 个加 129 − n、其余加 1：一代共 128）
  → [排序 WG 0] 清零 mid 全收集的段计数（各卡都已过上一次调用的 Y）
  → [排序 WG] 照 3.1 B 的确定性排序排序（路由用系统级读），另写各块的紧凑起点 | [shared 行 WG] 写 shared 块的排序行</pre></details></td></tr>
<tr><td>prefill 档（只推 scale 与路由）</td><td>Flash <code>M_r</code> ≥ 1121、MTP ≥ 961（64 个 WG）；Pro ≥ 577（16 个 WG）</td><td>8（wave 上限）</td><td>18 → 8（Pro 37 → 8）</td><td>0</td><td>4 行的 scale 与路由，各 WG 轮流取组</td><td>4</td><td>1 → 8</td><td>4×1</td><td>这一组的一行</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP / Pro DP（prefill 档） · 主路径 + Ⓒ prefill 档</summary><pre>常量：W = 4，M_r = 4096：64 个推的 WG（Pro 16 个；每 WG 轮流取 4 行一组，wave i 管第 i 行） ◀Ⓒ
推的 WG
  读本 WG 的 epoch（本次 e = 存的 + 1）与各卡收件箱、旗的地址 → 等 ◀Ⓒ
  发读这一行的 xs（主流的行量化写的）、路由 id、路由权重 → 等 ◀Ⓒ
  → 写本卡收件箱的 xs、路由两个区 | 写穿其余 3 张卡收件箱的这三个区 ◀Ⓒ
  等写落地 → b → 线程 0 在其余 3 张卡置 F[w][本卡] = e
  → wave 0 有界等待本卡上 3 张来源卡的 F[w][s] 到 e → b
  → 线程 0 存回 e ◀Ⓒ</pre></details></td></tr>
</tbody>
</table>

  - grid = 推的 WG min(`wgs`, ⌈`M_r`/4⌉)（`wgs` = 入口 WG 数：stream 档恒 64，prefill 档取表行的 `Prefill.wgs`：Flash 与 MTP 64、Pro 16）+ stream 档另加 3.1 B 的排序 WG 与 shared 行 WG：推的 WG 编号最小、最先上 CU。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Flash `M_r` 16 / 256（stream 档） | 4 + 2 + 1 / 64 + 28 + 4 | 7 / 96 | 1 | 一轮 |
  | Pro `M_r` 128（stream 档） | 32 + 28 + 4 | 64 | 1 | 一轮 |
  | Pro `M_r` 4096（prefill 档） | 16 | 16 | 1 | 一轮，只占 16 个 CU |

  - 同一份代码按 `W`（4 / 8）编译；排序 WG 与 shared 行 WG 合计少于一代 128（代码断言），推的 WG 至多 64 个。
- **数据放置**：推的 WG 不用 LDS，整行在寄存器里；排序 WG 的 LDS 放每个 expert 的计数与游标（3.1 B）；收件箱就是消费者读的布局，本卡的输出不拷；每个推的 WG 对每张来源卡一面数据旗、一面路由旗。
- **流水线**（epoch 旗：先写数据 → 等写落地 + b → 写旗；`F[w][s]` / `RF[w][s]` = 第 `w` 个推的 WG 收来源卡 `s` 的数据旗 / 路由旗；下图是 Flash `M_r` 256 的 stream 档）：

```text
常量：W = 4，M_r = 256：64 个推的 WG（每 WG 一组 4 行，wave i 管第 i 行；一行 5 个 1 KiB 行段），28 个排序 WG（每个管 1 段 256 条路由），4 个 shared 行 WG
推的 WG
  读本 WG 的 epoch（本次 e = 存的 + 1）与各卡收件箱、旗的地址 | 读排序到达计数（本次一代的起点）→ 等
  发读这一行的路由 id、路由权重 → 等 → 写穿本卡与其余 3 张卡收件箱的路由两个区
  → 等写落地 → b → 线程 0 在每张卡（含本卡）置 RF[w][本卡] = e
  发读 x 行 → 等 → 行最大值 → scale、倒数（[极端行] 这一行逐值除法）
  for 行段 c = 0 … 4
    量化 → 写本卡收件箱的 xq 区 | 写穿其余 3 张卡收件箱的 xq 区（同一行号；从本卡 +1 号卡起）
  → 写本卡收件箱的 xs | 写穿其余 3 张卡的 xs
  等写落地 → b → 线程 0 在其余 3 张卡置 F[w][本卡] = e
  → wave 0 有界等待本卡上 3 张来源卡的 F[w][s] 到 e → b
  → wave 0 有界等待排序到达计数到起点 + 128 → b → 线程 0 存回 e
排序 WG 与 shared 行 WG（排在推的 WG 之后）
  wave 0 读各推的 WG 的 epoch（本次值 = 存的 + 1）→ 有界等待本卡的 RF[w][s] 到本次值（lane 一次读一张来源卡的字）→ b
  → 线程 0 到达一次（第 0 个加 129 − n、其余加 1：一代共 128）
  → [排序 WG 0] 清零 mid 全收集的段计数（各卡都已过上一次调用的 Y）
  → [排序 WG] 照 3.1 B 的确定性排序排序（路由用系统级读），另写各块的紧凑起点 | [shared 行 WG] 写 shared 块的排序行
```

记号：`→` 必要先后；`|` 穿插；「等 X」= 用前等 X 到达；`b` = WG barrier；`e` = 本次 epoch；`F` / `RF` = 数据旗 / 路由旗；`[条件]` = 只在条件成立时做。

<details><summary>Ⓐ 只发首块 · Flash / MTP / Pro 的 stream 档块 64 的批（标签加 _head）：本卡行照常量化、整行写进本卡收件箱，其余各卡只收每行的第 0 个行段与 scale、路由；第 1 个行段起由 Gate/Up 前置的推送 WG 边算边推（3.2 B Ⓐ）</summary>

```diff
-     量化 → 写本卡收件箱的 xq 区 | 写穿其余 3 张卡收件箱的 xq 区（同一行号；从本卡 +1 号卡起）
+     量化 → 写本卡收件箱的 xq 区 | [c = 0] 写穿其余 3 张卡收件箱的 xq 区（同一行号；从本卡 +1 号卡起）
```

</details>

<details><summary>Ⓑ 8 卡 · Pro DP 的 stream 档：7 张对端卡，一行 7 个行段；排序 WG 等路由旗时每次至多读 4 个来源卡的字（8 卡读两次）</summary>

```diff
~ 「W = 4，M_r = 256：64 个推的 WG」→「W = 8，M_r = 128：32 个推的 WG」
~ 「一行 5 个 1 KiB 行段」→「一行 7 个 1 KiB 行段」
~ 「for 行段 c = 0 … 4」→「for 行段 c = 0 … 6」
~ 「其余 3 张卡」→「其余 7 张卡」
~ 「3 张来源卡」→「7 张来源卡」
~ 「（lane 一次读一张来源卡的字）」→「（每次至多读 4 个来源卡的字，读两次）」
```

</details>

<details><summary>Ⓒ prefill 档 · 三种层的 DP prefill 档（标签 a8w4_quant_ag_pq_head）：本卡行已由主流的行量化写进收件箱（主流再用一次 torch 的索引拷贝把本卡行按 x 定序排进暂存区，SDMA 从那里按序发，3.5 A），推只读 xs 与路由发给各卡，不读 x、不量化、不推行段；没有排序 WG（排序单独两次 launch，3.1 B）</summary>

```diff
~ 「M_r = 256：64 个推的 WG（每 WG 一组 4 行，wave i 管第 i 行；一行 5 个 1 KiB 行段），28 个排序 WG（每个管 1 段 256 条路由），4 个 shared 行 WG」→「M_r = 4096：64 个推的 WG（Pro 16 个；每 WG 轮流取 4 行一组，wave i 管第 i 行）」
- 推的 WG
-   读本 WG 的 epoch（本次 e = 存的 + 1）与各卡收件箱、旗的地址 | 读排序到达计数（本次一代的起点）→ 等
-   发读这一行的路由 id、路由权重 → 等 → 写穿本卡与其余 3 张卡收件箱的路由两个区
-   → 等写落地 → b → 线程 0 在每张卡（含本卡）置 RF[w][本卡] = e
-   发读 x 行 → 等 → 行最大值 → scale、倒数（[极端行] 这一行逐值除法）
-   for 行段 c = 0 … 4
-     量化 → 写本卡收件箱的 xq 区 | 写穿其余 3 张卡收件箱的 xq 区（同一行号；从本卡 +1 号卡起）
-   → 写本卡收件箱的 xs | 写穿其余 3 张卡的 xs
+ 推的 WG
+   读本 WG 的 epoch（本次 e = 存的 + 1）与各卡收件箱、旗的地址 → 等
+   发读这一行的 xs（主流的行量化写的）、路由 id、路由权重 → 等
+   → 写本卡收件箱的 xs、路由两个区 | 写穿其余 3 张卡收件箱的这三个区
    等写落地 → b → 线程 0 在其余 3 张卡置 F[w][本卡] = e
    → wave 0 有界等待本卡上 3 张来源卡的 F[w][s] 到 e → b
-   → wave 0 有界等待排序到达计数到起点 + 128 → b → 线程 0 存回 e
- 排序 WG 与 shared 行 WG（排在推的 WG 之后）
-   wave 0 读各推的 WG 的 epoch（本次值 = 存的 + 1）→ 有界等待本卡的 RF[w][s] 到本次值（lane 一次读一张来源卡的字）→ b
-   → 线程 0 到达一次（第 0 个加 129 − n、其余加 1：一代共 128）
-   → [排序 WG 0] 清零 mid 全收集的段计数（各卡都已过上一次调用的 Y）
-   → [排序 WG] 照 3.1 B 的确定性排序排序（路由用系统级读），另写各块的紧凑起点 | [shared 行 WG] 写 shared 块的排序行
+   → 线程 0 存回 e
```

</details>

- **关键设计**：各卡只量化自己的行、传 FP8，替代「all-gather bf16 + 各卡再量化全部 `M` 行」：字节减半、不重复量化，DP 约快 6%；直写成消费者的布局，省掉拷这一步。stream 档把确定性排序并进同一次 launch：排序 WG 只等路由（每行 56 B，先推），与 x 的量化和推送重叠，Flash `M_r` 5–15 bench 1.019–1.042×（对单独 launch 的排序）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 不会死锁：推先于等（推完自己的组才等），WG `w` 只等各卡的 WG `w`（各卡 WG 数相同）；推的 WG 最后还要等本卡的排序 WG 到达，排序 WG 只等各卡推的 WG 的路由旗、不等推的 WG 结束，推的 WG 编号在前、先上 CU，一次 launch 至多 64 + 127 个 WG，少于 CU 数（2.3「不会死锁」② 的「同一组」）。
- 一代 = 128：到达计数每次调用正好加 128（第 0 个排序 WG 加 129 − n、其余各加 1），所以排序 WG 与 shared 行 WG 合计 n < 128，推的 WG 在发路由旗之前读到的计数就是本代起点；为什么取 128 依据未记录。
- 8 卡另写一份等路由旗的读：旧入口的排序 WG 一次读 `W` 个字，8 卡是一次 32 B 的 buffer 读，编译器选不出指令，所以每次至多读 4 个字（4 卡上与一次读全部逐字相同）；排序 WG 0 清零段计数：那时各卡都已过上一次调用的 Y，上一次的 POLL 都已完成（发包并进 Gate/Up 之后，没有单独的发包 kernel 来清）。
- 推送按卡号从本卡 +1、+2 … 依次推（模 `W`）：各卡同时从不同的链路开始。
- 量化用正确舍入的倒数 + 1 次修正（2.2）；epoch 按 WG 存在设备上，旗只留最近一次的低 30 位。
- 入口缓冲 `W·max_local_tokens·(H + 128)` 字节要在 32 位偏移内：每卡 token 至多 102300（`H` 5120 的 4 卡）、36792（Pro），超了建层报错。
- stream 档 64 个 WG：这一档没有侧流 shared，首块变体与块 32 的批的整行入口也不全受 XGMI 限，限它的是本卡行的量化。同窗对 16 个 WG（Flash，3 份）：入口 `M_r` 401 / 512 / 704 为 26.8 → 19.8 / 30.2 → 22.6 / 38.9 → 28.2 µs，整层 bench 1.003–1.009×；128 个 WG 与 64 个相同。
- prefill 档 Pro 只发 16 个 WG：入口由 CU 推整行时带宽受 XGMI 限（16 个与 256 个相同：`M_r` 4096 每链路 36.8 GB/s，占可达 89%），其余 CU 让给侧流上的本地 shared（256 个 WG 时入口的远端写占满各 CU，侧流 kernel 爬，本地 shared 只换来 3%）；x 改由 SDMA 发后入口只推 scale 与路由，仍取 16 个。Flash 的 64 个是 x 改走 SDMA 时定的，依据未记录；MTP 在本任务扫过 16 对 64（±1%），留 64。stream 档 64 个：对 16 个同窗，`M_r` 512 的入口 30.2 → 22.6 µs，整层 `M_r` 128–704 bench 1.003–1.009×（stream 档没有侧流，入口受本卡行量化限、不受 XGMI 限）。
- x 走 SDMA（prefill 档）：同窗对 CU 远端写 `M_r` 768–992 bench 1.036–1.042×、背靠背 1.037–1.053×，动态能量少约 2%（SDMA 不占 CU，每 GB 约省 0.1 J）。
- 只发首块（Ⓐ）：入口只比完全不发行多 0.4–1.5 µs（Flash `M_r` 512 / 704：整行 72 / 96 µs、首块 33 / 43 µs、不发行 32 / 42 µs）：首个行段在等各卡路由的那段时间里传完；首 2、3 个行段整层反而慢（3.2 B 折叠）。
- 排序并进：单独一次 launch 时排序串在入口之后（`M_r` 8 / 32 / 128 / 512 为 6.8 / 7.1 / 7.0 / 10.4 µs）；并进后排序结果与单独 launch 的逐位相同。同窗对单独 launch：Flash `M_r` 5 / 8 / 12 / 15 bench 均匀 1.033 / 1.025 / 1.019 / 1.022×、Zipf 0.7 1.042 / 1.033 / 1.029 / 1.025×，背靠背 5 / 8 为 1.04–1.05×、12 / 15 在噪声内；257–704 bench 1.003–1.014×。
- 评估过没做：Gate/Up 先算只含本卡 token 的排序块、把入口藏到计算下面（DP 约 +0.3%，要多读一遍权重）。

</details>

#### B. 排序与量化

- **用在哪**：stream 与 prefill 档的 ①。`a8w4_stream_prep`（排序 + 按行量化 `x`，一次 launch）：三种层的 AR stream 档（含每个子批）；shared 并进 routed 时（3.6 B）多几个 shared 行 WG，把 shared 列写成排在最前的 ⌈M/BM⌉ 个 expert `E` 的块。
  - 确定性排序（每个 expert 内按（token, 槽）排，各卡排序行号相同）：DP 的 stream 档并进入口（[3.1 A](#a-dp-入口)，带 shared 行与每块的紧凑起点）；prefill 档拆两次 launch：`a8w4_stream_sort_det_count` 先由各排序 WG 数自己那几段路由的每 expert 计数，`a8w4_stream_sort_det`（标签；编译出的 kernel 符号、profiler 里的名字是 `a8w4_stream_sort_det_split`）再取这些计数求总数与前缀后落位（`x` 已量化，只发排序 WG；`loc` 的末槽列留给侧流）。
- **输入 → 输出**：路由 `[M, 槽列]`、`x` bf16 `[M, H]` → 排序表（排序行的 token、槽号与路由权重，每块的 expert id，总行数）、`loc` `[M, 槽列]`、`xq` FP8 `[M, H]`、`xs` f32 `[M]`；路由按 16 B 一块读，可越过末尾至多 12 B（越读会跨进下一个 4 KiB 页时 AR 层先复制路由，折叠）。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>排序 + 量化，Pro</td><td>Pro AR 的 stream 档（13 起，含每个子批）</td><td>3（寄存器）</td><td>158 → 3</td><td>6.8 KiB</td><td>排序 WG：一段或连续几段路由（每段 256 条）；量化 WG：4 行 × <code>H</code> 列</td><td>4</td><td>1 → 3</td><td>排序 WG 不按输出切；量化 WG 4×1</td><td>排序 WG：每线程一条路由；量化 WG：一行 <code>x</code></td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（stream 档） · 主路径</summary><pre>常量：M = 2816（Flash 与 Pro AR 一个子批的上限），7 个槽列 = 19712 条路由 = 77 段（每段 256 条，每线程一条）；39 个排序 WG 各管 2 段（末个 1 段）；704 个量化 WG 各管 4 行
排序 WG
  发读本 WG 第一段的路由 id、路由权重（落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id
  for 轮 r = 0 … 4（每轮 4096 条，扫全部路由）
    [r ≤ 3] 发读第 r+1 轮的 id
    | 等第 r 轮 → 逐条 LDS 原子加 cnt[e]；[这一轮有排在本 WG 之前的路由] 同时加 bef[e]
  b → 每线程取自己几个 expert 的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
  for 段 s = 0 … 1（本 WG 的两段）
    [s = 0] 发读第 1 段的 id、权重
    | 等第 s 段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽为 −1）
  第 e % 39 个排序 WG 写 expert e 的块号与填充行（token = M、权重 0）；WG 0 写总行数与 M
量化 WG（每个 wave 一行）
  发读整行 x → 等 → 行最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq
  → lane 0 写 xs</pre></details></td></tr>
<tr><td>排序 + 量化，4 卡</td><td>Flash AR 17 起、MTP AR 13 起（shared 并进）</td><td>4（寄存器）</td><td>Flash 117 → 4 / MTP 118 → 4</td><td>6.8 / 3.8 KiB</td><td>同上</td><td>4</td><td>1 → 4</td><td>同上</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP AR（stream 档） · 主路径</summary><pre>常量：M = 2816（Flash 与 Pro AR 一个子批的上限），7 个槽列 = 19712 条路由 = 77 段（每段 256 条，每线程一条）；39 个排序 WG 各管 2 段（末个 1 段）；704 个量化 WG 各管 4 行
排序 WG
  发读本 WG 第一段的路由 id、路由权重（落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id
  for 轮 r = 0 … 4（每轮 4096 条，扫全部路由）
    [r ≤ 3] 发读第 r+1 轮的 id
    | 等第 r 轮 → 逐条 LDS 原子加 cnt[e]；[这一轮有排在本 WG 之前的路由] 同时加 bef[e]
  b → 每线程取自己几个 expert 的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
  for 段 s = 0 … 1（本 WG 的两段）
    [s = 0] 发读第 1 段的 id、权重
    | 等第 s 段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽为 −1）
  第 e % 39 个排序 WG 写 expert e 的块号与填充行（token = M、权重 0）；WG 0 写总行数与 M
量化 WG（每个 wave 一行）
  发读整行 x → 等 → 行最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq
  → lane 0 写 xs</pre></details></td></tr>
<tr><td>确定性排序，两次 launch</td><td>DP 的 prefill 档</td><td>计数 4（LDS）/ 排序 3（寄存器，MTP 4）</td><td>计数 13 → 8 / 排序 Flash 133 → 3、MTP 120 → 4、Pro 161 → 3</td><td>15.8 KiB（MTP 8.8）</td><td>排序 WG 同上</td><td>4</td><td>1 → 4 / 1 → 3</td><td>不按输出切</td><td>每线程一条路由</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP / Pro DP（prefill 档） · 主路径 + Ⓐ 只排序 + Ⓑ 末槽列留给侧流 + Ⓒ 确定性落位 + Ⓓ 计数单独一次 launch</summary><pre>常量：Flash 的 M_r = 4096（M = 16384），7 个槽列 = 114688 条路由 = 448 段；64 个排序 WG 各管 7 段；不发量化 WG ◀Ⓐ
排序 WG
  发读本 WG 第一段的路由 id、路由权重（落位时用）| cnt、bef 两张表清零（LDS）
  → b → 读计数 launch 写下的各排序 WG 的每 expert 计数 → cnt[e] = 全部之和、bef[e] = 编号更小的 WG 之和，写 LDS ◀Ⓓ
  b → 每线程取自己几个 expert 的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
  for 段 s = 0 … 6（本 WG 的 7 段；段内按路由号 = token × 槽列数 + 槽的顺序，每线程一条） ◀ⒶⒸ
    [s ≤ 5] 发读第 s+1 段的 id、权重 ◀Ⓐ
    | 等第 s 段 → 各 wave 把本 wave 的路由按 expert 计数进 LDS → b → pos = cur[e] + 前面各 wave 的同 expert 条数 + 本 wave 里 lane 号更小的同 expert 条数（逐 lane 比 64 次）→ 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽为 −1；末槽列不写） ◀ⒷⒸ
    → b → 本段里每个 expert 的最后一条把 cur[e] 推到 pos + 1，各 wave 的计数清零 → b ◀Ⓒ
  第 e % 64 个排序 WG 写 expert e 的块号与填充行（token = M、权重 0）；WG 0 写总行数与 M ◀Ⓐ</pre></details></td></tr>
</tbody>
</table>

  - grid = n + ⌈`M`/4⌉（只排序时只有 n）：前 n 个 WG 排序，其余量化；段数按路由张量的全部列算（含 shared 的末列），≤ 64 段时每段一个 WG，更多时每个 WG 管 ⌈段数/64⌉ 段、n = ⌈段数 / 每 WG 段数⌉；shared 并进时再加 shared 行 WG。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Pro AR M2816（一个子批：7 列共 77 段，每 WG 2 段） | 39 + 704 | 743 | 3 | 一轮 |
  | Flash DP `M_r` 4096 的确定性排序（M 16384，7 列共 448 段，每 WG 7 段） | 64 | 64 | 1 | 一轮 |

  - LDS 里是每个 expert 三张表（`cnt` / `bef` / `cur`）与前缀和用的各 wave 合计，大小随 `E`（MTP 的 `E` 128 所以小）。
- **数据放置**：排序 WG 在 LDS 放每个 expert 的计数与游标；量化 WG 整行在寄存器里；WG 之间零通信。
- **流水线**（下图是 Pro AR 的 M2816，一个子批）：

```text
常量：M = 2816（Flash 与 Pro AR 一个子批的上限），7 个槽列 = 19712 条路由 = 77 段（每段 256 条，每线程一条）；39 个排序 WG 各管 2 段（末个 1 段）；704 个量化 WG 各管 4 行
排序 WG
  发读本 WG 第一段的路由 id、路由权重（落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id
  for 轮 r = 0 … 4（每轮 4096 条，扫全部路由）
    [r ≤ 3] 发读第 r+1 轮的 id
    | 等第 r 轮 → 逐条 LDS 原子加 cnt[e]；[这一轮有排在本 WG 之前的路由] 同时加 bef[e]
  b → 每线程取自己几个 expert 的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
  for 段 s = 0 … 1（本 WG 的两段）
    [s = 0] 发读第 1 段的 id、权重
    | 等第 s 段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽为 −1）
  第 e % 39 个排序 WG 写 expert e 的块号与填充行（token = M、权重 0）；WG 0 写总行数与 M
量化 WG（每个 wave 一行）
  发读整行 x → 等 → 行最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq
  → lane 0 写 xs
```

记号：`→` 必要先后；`|` 穿插、不定精确顺序；「等 X」= 用之前等 X 到达；`b` = WG barrier；`[条件]` = 只在条件成立时做。

<details><summary>Ⓐ 只排序 · DP 的 prefill 档（x 已由主流的行量化写进收件箱；常量换成 Flash 的 M_r 4096）：不发量化 WG，删掉末段</summary>

```diff
- 常量：M = 2816…
+ 常量：Flash 的 M_r = 4096（M = 16384），7 个槽列 = 114688 条路由 = 448 段；64 个排序 WG 各管 7 段；不发量化 WG
~ 「for 轮 r = 0 … 4」→「for 轮 r = 0 … 27」
~ 「[r ≤ 3]」→「[r ≤ 26]」
~ 「for 段 s = 0 … 1（本 WG 的两段）」→「for 段 s = 0 … 6（本 WG 的 7 段）」
~ 「[s = 0] 发读第 1 段的 id、权重」→「[s ≤ 5] 发读第 s+1 段的 id、权重」
~ 「第 e % 39 个排序 WG」→「第 e % 64 个排序 WG」
  …
- 量化 WG（每个 wave 一行）
-   发读整行 x → 等 → 行最大值 → scale
-   → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq
-   → lane 0 写 xs
```

</details>

<details><summary>Ⓑ 末槽列留给侧流 · DP 的 prefill 档（shared 本地，3.6 A）：落位时 loc 的末槽列不写，由侧流写</summary>

```diff
~ 「写 loc（屏蔽为 −1）」→「写 loc（屏蔽为 −1；末槽列不写）」
```

</details>

<details><summary>Ⓒ 确定性落位 · DP 的 prefill 档（stream 档的在入口的同一次 launch 里，3.1 A）：不用原子抢游标，pos = 本 expert 的首行 + 编号更小的排序 WG、本 WG 前面各段、本段前面各 wave、本 wave 里 lane 号更小的同 expert 路由数，只由路由决定，所以各卡的排序行号相同、每个 expert 内按（token, 槽）排</summary>

```diff
      | 等第 s 段 → cur[e] 原子加得 pos → …
+     → b → 本段里每个 expert 的最后一条把 cur[e] 推到 pos + 1，各 wave 的计数清零 → b
~ 「（本 WG 的 7 段）」→「（本 WG 的 7 段；段内按路由号 = token × 槽列数 + 槽的顺序，每线程一条）」
~ 「| 等第 s 段 → cur[e] 原子加得 pos → 」→「| 等第 s 段 → 各 wave 把本 wave 的路由按 expert 计数进 LDS → b → pos = cur[e] + 前面各 wave 的同 expert 条数 + 本 wave 里 lane 号更小的同 expert 条数（逐 lane 比 64 次）→ 」
```

</details>

<details><summary>Ⓓ 计数单独一次 launch · DP 的 prefill 档：先发 a8w4_stream_sort_det_count（各排序 WG 只数自己那几段路由，写出每 expert 计数），排序 kernel 读这些计数求总数与「编号更小的 WG 之和」，不再各自扫全部路由</summary>

```diff
-   → b → 发读第 0 轮 4096 条路由 id
-   for 轮 r = 0 … 27（每轮 4096 条，扫全部路由）
-     [r ≤ 26] 发读第 r+1 轮的 id
-     | 等第 r 轮 → 逐条 LDS 原子加 cnt[e]；[这一轮有排在本 WG 之前的路由] 同时加 bef[e]
+   → b → 读计数 launch 写下的各排序 WG 的每 expert 计数 → cnt[e] = 全部之和、bef[e] = 编号更小的 WG 之和，写 LDS
```

</details>

- **关键设计**：每个排序 WG 自己把全部路由数一遍，就知道各 expert 从第几行开始、自己从第几行写起，省掉全局前缀和与 WG 间等待：比 aiter 排序 + 单独行量化快 1.6–2.5 倍（M4096，单卡测量）。确定性排序的计数拆出去（Ⓓ）后不再每个 WG 扫全部路由：Flash `M_r` 4096 / 8192 的排序 55 / 219 → 27 / 153 µs。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

**排序 WG 的算法**：① 计数：每条路由给 `cnt[e]` 加 1，排在本 WG 这段之前的再给 `bef[e]` 加 1；② 前缀和：`cnt[e]` 向上取整到 `BM` 求前缀和，得 expert `e` 的首行 `first[e]`，游标 `cur[e] = first[e] + bef[e]`；③ 落位：`pos = cur[e]++`（LDS 原子加），写排序行 `pos`（token 号 | 槽号 << 24、路由权重）与 `loc`；④ 收尾：expert `e` 的填充行与块号由第 `e % n` 个排序 WG 写。每张表后各留每 lane 一个哑槽：屏蔽的路由靠选地址计进哑槽，不用分支。

- 不用全局前缀和：全局前缀和要么多一次 launch，要么 WG 之间互等；自己数一遍全部路由只多读 id（每条 4 B）。代价：总读量 = 排序 WG 数 × `M·TOPK`，所以排序 WG 封顶 64 个，排序随路由数线性增长。
- 每段 256 条 = 每个线程放一条；每轮 4096 条 = 每个线程 4 次 16 B 读、每次 4 个 id。封顶降到 16 / 32 / 48 更慢或持平；每轮改成 8192 / 16384 时含量化的前端慢 8–60%（寄存器涨了，拖慢同一 launch 里的量化 WG；原型上测）。
- 单卡测量：只排序约 5–8 µs + 每条路由 0.25 ns，整体约等于 max(排序, 量化) 再加部分交叠；前端只占整次调用的 ≤ 2%。
- 同一 expert 内的行序不确定（原子加抢游标；确定性排序除外），不影响结果（1.4）。

**给后续 kernel 的约定**：排序行记路由的 token 号、槽号与路由权重，排序块记 expert id，另记总行数；填充行的 token 号是越界的 `M`、权重为 0；`loc` 记每条路由的排序行号（屏蔽为 −1）；`mid` / `mq` 始终按（token, 槽）存，与排序无关。全是填充行的部分整个跳过（stream 与 prefill 的 Gate/Up 按 M16 块，prefill Down 按半个排序块）；其余填充行照算，越界的读返回 0、越界的写被丢弃。本地 shared 时 `loc` 末槽列由侧流写（本卡 token 指向它、其余 −1），排序不碰这一列。shared 块是排在最前的 ⌈M/`BM`⌉ 块：排序行 p 就是 token p，sorted id = p | (槽列数 − 1) << 24，p ≥ M 的填充行 token 取 M；权重在 shared 存活时取 topk_weight[p, −1]、否则 0，`loc[p, −1]` = p 或 −1；不存活的 token 照样占一行、照算，只是权重为 0、`loc` 不指向它。

**路由按 16 B 一块读**：排序 WG 与 shared 行 WG 从张量起点起按 16 B 一块读路由 id 与权重，读到末尾时最多多读 12 B。起点不对齐的视图（调用方的行切片，或 AR 分出的各子批）最后一块可能跨进下一个没映射的页，所以 AR 层把路由交给排序之前先查：跨页时把路由复制进多留余量的新缓冲（逐位相同），否则原样用；CUDA graph 捕获时按捕获的地址判一次。DP 层不查：排序读的路由是层自己的缓冲（入口收件箱里的各区，后面还有余量）。

</details>

### 3.2 Gate/Up

#### A. 整层单 kernel

- **用在哪**：decode 档，②④⑤ 在一次 launch 里；Down 读 w2h。AR：Flash M 1–16（CUDA graph 捕获里 1–9）、MTP M 1–12、Pro M 1–12（捕获里 1–9），标签 `a8w4_decode_ar`，Flash 与 MTP 的 M1、Pro 的 M 1–2 是先解码的版本（同标签）；DP：Flash 与 MTP `M_r` 1–4、Pro 1–2，标签 `a8w4_decode_rs`，入口并进（编号最小的 `W` 个 Gate/Up 任务先推本卡行）。
- **输入 → 输出**：`x` bf16 与路由（AR：全部 `M` 行，各卡相同；DP：本卡 `M_r` 行）→ `out` bf16（AR：各卡都写全部 `M` 行；DP：本卡行）；中间的 f32 `mid` 写进各卡的落地区，各片 partial 写进出口槽（2.3）。
- **任务划分**（一维 grid、每 WG 256 线程；编号在前的是 Gate/Up 任务，在后的是 Down WG）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>Flash AR</td><td>M 2–16（捕获里 2–9）</td><td>4（寄存器）</td><td>124 → 4</td><td>5.6 KiB（两种 WG 共用一块）</td><td>Gate/Up 任务：1 条路由 × 16 个通道（gate、up 各 16），走完整个 K；shared 每 16 个通道拆给 2 个任务；Down WG：1 个 token × 本卡 1280 列里的 32 列（2 个 N16 块）× K 的一片（卡 z 的 <code>I</code>）</td><td>4</td><td>1 → 4</td><td>都不按输出切：Gate/Up 的 4 个 wave 各管 K 的四分之一、收尾经 LDS 相加；Down 按路由列分给 wave、收尾经 LDS 相加</td><td>Gate/Up：16 个通道在 K 四分之一上的 gate 与 up（两条累加链；shared 8 个通道）；Down：wave 0–2 轮流管 6 个路由列（各 2 列），wave 3 管 shared</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash AR（M 2–16） · 主路径</summary><pre>常量：W = 4，M = 8；每 token 288 个 Gate/Up 任务 + 160 个 Down WG（40 个列块 × 4 片）；本卡 1280 列、Down WG 32 列；片 = 4 个整 K128 步 + 尾组半块；6 个路由列 + shared
Gate/Up 任务（token t 的一条路由 × 16 个 gate + 16 个 up 通道；4 个 wave 各管 K = H 的四分之一 = 10 个 K128 步，wave w 管步 10w … 10w+9）
  WG 的前 12 个线程各写一张小表进 LDS（d = 0–11 一套，全 WG 共用）
  读本任务的奇偶字 p 与各卡落地区的地址（标量读）→ 等
  发读 x 行（bf16）| 读这条路由的 expert id
  → 等 id → 发读本 wave 头两个指数差字（gate、up 各一）→ 发读步 0、1 的 gate、up（共 4 条 16 B）
  → [路由没被屏蔽] 发读这 16 个通道的 gate、up 通道因子
  等 x → 本 wave 的 |x| 最大值写 LDS → b → 读各 wave 的最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b → 补发步 2 的 gate、up
  for i = 0 … 9（本 wave 的第 i 个 K128 步）
    [i + 3 ≤ 本 wave 的末步] 补发步 i+3 的 gate、up（[i+3 是 4 的倍数] 先发它的两个指数差字）
    → [i 是 4 的倍数] 两个指数差字各用一条字节置换拼成从本 wave 第一步对齐的字
    → 从 LDS 读激活两次 16 B（K 段 g 取这一步的 32g..32g+31，广播）→ 等 W(i)
    → gate、up 各查一次小表、各解 4 个字 → 8 条 MFMA（gate、up 两条链交替）
  各 wave 把 gate、up 两条链的第 0 行写进 LDS → b
  → 线程 &lt; 16：4 个四分之一相加 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up
  → 先把本卡落地区 [1 − p, 4 个源卡] 的同一字写回哨兵 → 系统级写进 4 张卡落地区的 [p, 本卡, 行, 通道] → 线程 0 翻转奇偶字
Down WG（token t、列块 j、片 z；读本 WG 的奇偶字 p）
  每个 wave 写自己的一套小表
  路由 wave w（w = 0 … 2，管路由列 w、w + 3）：读调用方的路由 id、权重 → 发读两列 × 2 个 N16 块的 w2h：每块指数差字 + 4 条 16 B + 尾组半块 8 B，再加通道因子
  shared wave：发读 shared w2 在本卡列上卡 z 那片的 FP8 行（不等路由）
  for 列 c = 本 wave 的两列（shared wave 只有 shared 一列）
    有界等待落地区 [p, z] 里 (t, c) 那一行的首字不是哨兵（轮询间休眠）→ 读整行 576 个 f32，查到哨兵整行重读
    → 行最大值 → scale → 量化写进 LDS 本列的一段
    → for 块 b = 0 … 1：for k = 0 … 4（[k ≤ 3] 整 K128 步：读 LDS 激活 → 等 W → 解码 → 4 条 MFMA；[k = 4] 尾组半块：2 条 MFMA）
    → × 通道因子 × scale × 路由权重（屏蔽的选成 0）→ lane &lt; 16 写进 LDS 的 partial 区
  b → 出口（每个 N16 块一个 wave）：按固定的树形次序加 7 列的 partial
  → lane 组 g 把本片 partial 写穿进卡 g 出口槽的 [p, 本卡, t, j, z, 列]（收方与片都是本卡时不写，直接用）
  → lane 组 g 有界等待本卡出口槽 [p, 卡 z, t, j] 里片 g 的这些列都不是哨兵 → 写回哨兵
  → 按片序 0 … 3 f32 相加 → lane 组 0 写 bf16 out[t, z·1280 + 32j + 列]
  → 线程 0 翻转奇偶字</pre></details></td></tr>
<tr><td>Flash AR 先解码</td><td>M1</td><td>2（寄存器）</td><td>194 → 2</td><td>同上</td><td>同上</td><td>4</td><td>1 → 2</td><td>同上</td><td>同上；路由 wave 等 <code>mid</code> 前先把两列 w2h 解成 FP8 操作数</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash AR（M1） · 主路径 + Ⓐ 先解码</summary><pre>常量：W = 4，M = 1；每 token 288 个 Gate/Up 任务 + 160 个 Down WG（40 个列块 × 4 片）；本卡 1280 列、Down WG 32 列；片 = 4 个整 K128 步 + 尾组半块；6 个路由列 + shared ◀Ⓐ
Gate/Up 任务（token t 的一条路由 × 16 个 gate + 16 个 up 通道；4 个 wave 各管 K = H 的四分之一 = 10 个 K128 步，wave w 管步 10w … 10w+9）
  WG 的前 12 个线程各写一张小表进 LDS（d = 0–11 一套，全 WG 共用）
  读本任务的奇偶字 p 与各卡落地区的地址（标量读）→ 等
  发读 x 行（bf16）| 读这条路由的 expert id
  → 等 id → 发读本 wave 头两个指数差字（gate、up 各一）→ 发读步 0、1 的 gate、up（共 4 条 16 B）
  → [路由没被屏蔽] 发读这 16 个通道的 gate、up 通道因子
  等 x → 本 wave 的 |x| 最大值写 LDS → b → 读各 wave 的最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b → 补发步 2 的 gate、up
  for i = 0 … 9（本 wave 的第 i 个 K128 步）
    [i + 3 ≤ 本 wave 的末步] 补发步 i+3 的 gate、up（[i+3 是 4 的倍数] 先发它的两个指数差字）
    → [i 是 4 的倍数] 两个指数差字各用一条字节置换拼成从本 wave 第一步对齐的字
    → 从 LDS 读激活两次 16 B（K 段 g 取这一步的 32g..32g+31，广播）→ 等 W(i)
    → gate、up 各查一次小表、各解 4 个字 → 8 条 MFMA（gate、up 两条链交替）
  各 wave 把 gate、up 两条链的第 0 行写进 LDS → b
  → 线程 &lt; 16：4 个四分之一相加 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up
  → 先把本卡落地区 [1 − p, 4 个源卡] 的同一字写回哨兵 → 系统级写进 4 张卡落地区的 [p, 本卡, 行, 通道] → 线程 0 翻转奇偶字
Down WG（token t、列块 j、片 z；读本 WG 的奇偶字 p）
  每个 wave 写自己的一套小表
  路由 wave w（w = 0 … 2，管路由列 w、w + 3）：读调用方的路由 id、权重 → 发读两列 × 2 个 N16 块的 w2h：每块指数差字 + 4 条 16 B + 尾组半块 8 B，再加通道因子
  shared wave：发读 shared w2 在本卡列上卡 z 那片的 FP8 行（不等路由）
  [路由 wave] 等全部 w2h 读 → 查小表把本 wave 各列、各块本片的权重全部解成 FP8 操作数（钉在寄存器里） ◀Ⓐ
  for 列 c = 本 wave 的两列（shared wave 只有 shared 一列）
    有界等待落地区 [p, z] 里 (t, c) 那一行的首字不是哨兵（轮询间休眠）→ 读整行 576 个 f32，查到哨兵整行重读
    → 行最大值 → scale → 量化写进 LDS 本列的一段
  [路由 wave] for 列 c = 本 wave 的两列（各列都量化完才做 MFMA） ◀Ⓐ
    → for 块 b = 0 … 1：for k = 0 … 4（[k ≤ 3] 整 K128 步：读 LDS 激活 → 用解好的操作数 → 4 条 MFMA；[k = 4] 尾组半块：2 条 MFMA） ◀Ⓐ
    → × 通道因子 × scale × 路由权重（屏蔽的选成 0）→ lane &lt; 16 写进 LDS 的 partial 区
  b → 出口（每个 N16 块一个 wave）：按固定的树形次序加 7 列的 partial
  → lane 组 g 把本片 partial 写穿进卡 g 出口槽的 [p, 本卡, t, j, z, 列]（收方与片都是本卡时不写，直接用）
  → lane 组 g 有界等待本卡出口槽 [p, 卡 z, t, j] 里片 g 的这些列都不是哨兵 → 写回哨兵
  → 按片序 0 … 3 f32 相加 → lane 组 0 写 bf16 out[t, z·1280 + 32j + 列]
  → 线程 0 翻转奇偶字</pre></details></td></tr>
<tr><td>Flash DP</td><td><code>M_r</code> 1–4</td><td>3（寄存器）</td><td>130 → 3</td><td>5.6 KiB</td><td>同 Flash AR</td><td>4</td><td>1 → 3</td><td>同上</td><td>同上；编号最小的 4 个 Gate/Up 任务先各给一张卡推本卡行</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash DP（M_r 1–4） · 主路径 + Ⓑ DP 入口并进</summary><pre>常量：W = 4，M_r = 2；每 token 288 个 Gate/Up 任务 + 160 个 Down WG（40 个列块 × 4 片）；本卡 1280 列、Down WG 32 列；片 = 4 个整 K128 步 + 尾组半块；6 个路由列 + shared ◀Ⓑ
Gate/Up 任务（token t 的一条路由 × 16 个 gate + 16 个 up 通道；4 个 wave 各管 K = H 的四分之一 = 10 个 K128 步，wave w 管步 10w … 10w+9）
  WG 的前 12 个线程各写一张小表进 LDS（d = 0–11 一套，全 WG 共用）
  读本任务的奇偶字 p、各卡落地区的地址与它来源行的调用计数 n（标量读）→ 等 ◀Ⓑ
  [编号 &lt; W 的任务（推送者 x）] 先把本卡各行按入口的字节量化、写穿进卡 (rank + x) 的入口收件箱 → 等写落地 → 置旗 = 各行计数 + 1 ◀Ⓑ
  有界等待自己 token 那行的入口旗 = n + 1 → 从本卡收件箱系统级读这一行的 FP8、xs 与行尾的路由（不读 x、不量化） ◀Ⓑ
  [token 的首个任务] 把行尾的路由（id + 1 与权重）写进本卡落地区之后的路由字 [p]、另一套写回哨兵 ◀Ⓑ
  → 发读本 wave 全部 K128 步的 gate、up 与它们的指数差字（不留到循环里补发） ◀Ⓑ
  → [路由没被屏蔽] 发读这 16 个通道的 gate、up 通道因子
  → 收件箱的 FP8 行写进 LDS → b ◀Ⓑ
  for i = 0 … 9（本 wave 的第 i 个 K128 步）
    [i 是 4 的倍数] 两个指数差字各用一条字节置换拼成从本 wave 第一步对齐的字 ◀Ⓑ
    → 从 LDS 读激活两次 16 B（K 段 g 取这一步的 32g..32g+31，广播）→ 等 W(i)
    → gate、up 各查一次小表、各解 4 个字 → 8 条 MFMA（gate、up 两条链交替）
  各 wave 把 gate、up 两条链的第 0 行写进 LDS → b
  → 线程 &lt; 16：4 个四分之一相加 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up
  → 先把本卡落地区 [1 − p, 4 个源卡] 的同一字写回哨兵 → 系统级写进 4 张卡落地区的 [p, 本卡, 行, 通道] → 线程 0 翻转奇偶字
  → 本任务的调用计数 + 1 ◀Ⓑ
Down WG（token t、列块 j、片 z；读本 WG 的奇偶字 p）
  每个 wave 写自己的一套小表
  路由 wave w（w = 0 … 2，管路由列 w、w + 3）：本 wave 各列 mid 行的首轮读与本卡路由字的轮询一起发 → 有界等待路由字不是哨兵 → 发读两列 × 2 个 N16 块的 w2h：每块指数差字 + 4 条 16 B + 尾组半块 8 B，再加通道因子 ◀Ⓑ
  shared wave：发读 shared w2 在本卡列上卡 z 那片的 FP8 行（不等路由）
  for 列 c = 本 wave 的两列（shared wave 只有 shared 一列）
    等这一列的首轮读（与路由字一起发的整行 576 个 f32；本 wave 的各列一起等）→ 查到哨兵整行重读（有界） ◀Ⓑ
    → 行最大值 → scale → 量化写进 LDS 本列的一段
    → for 块 b = 0 … 1：for k = 0 … 4（[k ≤ 3] 整 K128 步：读 LDS 激活 → 等 W → 解码 → 4 条 MFMA；[k = 4] 尾组半块：2 条 MFMA）
    → × 通道因子 × scale × 路由权重（屏蔽的选成 0）→ lane &lt; 16 写进 LDS 的 partial 区
  b → 出口（每个 N16 块一个 wave）：按固定的树形次序加 7 列的 partial
  → lane 组 home % 4 把本片 partial 写穿进 home 卡出口槽的 [p, 本卡, t, j, z, 列]（home 是本卡、片是本卡的不写） ◀Ⓑ
  → [本卡是 home] lane 组 g 有界等待本卡出口槽 [p, 卡 z, t, j] 里片 g 的这些列都不是哨兵 → 写回哨兵 → 按片序 0 … 3 f32 相加 → lane 组 0 写 bf16 out[t − 本卡·M_r, z·1280 + 32j + 列] ◀Ⓑ
  → 线程 0 翻转奇偶字</pre></details></td></tr>
<tr><td>MTP AR</td><td>M 1–12（M1 先解码）</td><td>2（寄存器）</td><td>186 → 2</td><td>5.6 KiB</td><td>Down WG：1 个 token × 64 列（4 个 N16 块）× 一片</td><td>4</td><td>1 → 2</td><td>同上</td><td>Down：wave 0–2 各管 1 个路由列，wave 3 管 shared</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · MTP AR（M 2–12） · 主路径 + Ⓒ 常量</summary><pre>常量：W = 4，M = 8；每 token 180 个 Gate/Up 任务 + 80 个 Down WG（20 个列块 × 4 片）；本卡 1280 列、Down WG 64 列；片 = 4 个整 K128 步 + 尾组半块；3 个路由列 + shared ◀Ⓒ
Gate/Up 任务（token t 的一条路由 × 16 个 gate + 16 个 up 通道；4 个 wave 各管 K = H 的四分之一 = 10 个 K128 步，wave w 管步 10w … 10w+9）
  WG 的前 12 个线程各写一张小表进 LDS（d = 0–11 一套，全 WG 共用）
  读本任务的奇偶字 p 与各卡落地区的地址（标量读）→ 等
  发读 x 行（bf16）| 读这条路由的 expert id
  → 等 id → 发读本 wave 头两个指数差字（gate、up 各一）→ 发读步 0、1 的 gate、up（共 4 条 16 B）
  → [路由没被屏蔽] 发读这 16 个通道的 gate、up 通道因子
  等 x → 本 wave 的 |x| 最大值写 LDS → b → 读各 wave 的最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b → 补发步 2 的 gate、up
  for i = 0 … 9（本 wave 的第 i 个 K128 步）
    [i + 3 ≤ 本 wave 的末步] 补发步 i+3 的 gate、up（[i+3 是 4 的倍数] 先发它的两个指数差字）
    → [i 是 4 的倍数] 两个指数差字各用一条字节置换拼成从本 wave 第一步对齐的字
    → 从 LDS 读激活两次 16 B（K 段 g 取这一步的 32g..32g+31，广播）→ 等 W(i)
    → gate、up 各查一次小表、各解 4 个字 → 8 条 MFMA（gate、up 两条链交替）
  各 wave 把 gate、up 两条链的第 0 行写进 LDS → b
  → 线程 &lt; 16：4 个四分之一相加 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up
  → 先把本卡落地区 [1 − p, 4 个源卡] 的同一字写回哨兵 → 系统级写进 4 张卡落地区的 [p, 本卡, 行, 通道] → 线程 0 翻转奇偶字
Down WG（token t、列块 j、片 z；读本 WG 的奇偶字 p）
  每个 wave 写自己的一套小表
  路由 wave w（w = 0 … 2，管路由列 w）：读调用方的路由 id、权重 → 发读一列 × 4 个 N16 块的 w2h：每块指数差字 + 4 条 16 B + 尾组半块 8 B，再加通道因子 ◀Ⓒ
  shared wave：发读 shared w2 在本卡列上卡 z 那片的 FP8 行（不等路由）
  for 列 c = 本 wave 的一列（shared wave 只有 shared 一列） ◀Ⓒ
    有界等待落地区 [p, z] 里 (t, c) 那一行的首字不是哨兵（轮询间休眠）→ 读整行 576 个 f32，查到哨兵整行重读
    → 行最大值 → scale → 量化写进 LDS 本列的一段
    → for 块 b = 0 … 3：for k = 0 … 4（[k ≤ 3] 整 K128 步：读 LDS 激活 → 等 W → 解码 → 4 条 MFMA；[k = 4] 尾组半块：2 条 MFMA） ◀Ⓒ
    → × 通道因子 × scale × 路由权重（屏蔽的选成 0）→ lane &lt; 16 写进 LDS 的 partial 区
  b → 出口（每个 N16 块一个 wave）：按固定的树形次序加 4 列的 partial ◀Ⓒ
  → lane 组 g 把本片 partial 写穿进卡 g 出口槽的 [p, 本卡, t, j, z, 列]（收方与片都是本卡时不写，直接用）
  → lane 组 g 有界等待本卡出口槽 [p, 卡 z, t, j] 里片 g 的这些列都不是哨兵 → 写回哨兵
  → 按片序 0 … 3 f32 相加 → lane 组 0 写 bf16 out[t, z·1280 + 64j + 列] ◀Ⓒ
  → 线程 0 翻转奇偶字</pre></details><details><summary>完整流程 · MTP AR（M1） · 主路径 + Ⓐ 先解码 + Ⓒ 常量</summary><pre>常量：W = 4，M = 1；每 token 180 个 Gate/Up 任务 + 80 个 Down WG（20 个列块 × 4 片）；本卡 1280 列、Down WG 64 列；片 = 4 个整 K128 步 + 尾组半块；3 个路由列 + shared ◀ⒶⒸ
Gate/Up 任务（token t 的一条路由 × 16 个 gate + 16 个 up 通道；4 个 wave 各管 K = H 的四分之一 = 10 个 K128 步，wave w 管步 10w … 10w+9）
  WG 的前 12 个线程各写一张小表进 LDS（d = 0–11 一套，全 WG 共用）
  读本任务的奇偶字 p 与各卡落地区的地址（标量读）→ 等
  发读 x 行（bf16）| 读这条路由的 expert id
  → 等 id → 发读本 wave 头两个指数差字（gate、up 各一）→ 发读步 0、1 的 gate、up（共 4 条 16 B）
  → [路由没被屏蔽] 发读这 16 个通道的 gate、up 通道因子
  等 x → 本 wave 的 |x| 最大值写 LDS → b → 读各 wave 的最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b → 补发步 2 的 gate、up
  for i = 0 … 9（本 wave 的第 i 个 K128 步）
    [i + 3 ≤ 本 wave 的末步] 补发步 i+3 的 gate、up（[i+3 是 4 的倍数] 先发它的两个指数差字）
    → [i 是 4 的倍数] 两个指数差字各用一条字节置换拼成从本 wave 第一步对齐的字
    → 从 LDS 读激活两次 16 B（K 段 g 取这一步的 32g..32g+31，广播）→ 等 W(i)
    → gate、up 各查一次小表、各解 4 个字 → 8 条 MFMA（gate、up 两条链交替）
  各 wave 把 gate、up 两条链的第 0 行写进 LDS → b
  → 线程 &lt; 16：4 个四分之一相加 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up
  → 先把本卡落地区 [1 − p, 4 个源卡] 的同一字写回哨兵 → 系统级写进 4 张卡落地区的 [p, 本卡, 行, 通道] → 线程 0 翻转奇偶字
Down WG（token t、列块 j、片 z；读本 WG 的奇偶字 p）
  每个 wave 写自己的一套小表
  路由 wave w（w = 0 … 2，管路由列 w）：读调用方的路由 id、权重 → 发读一列 × 4 个 N16 块的 w2h：每块指数差字 + 4 条 16 B + 尾组半块 8 B，再加通道因子 ◀Ⓒ
  shared wave：发读 shared w2 在本卡列上卡 z 那片的 FP8 行（不等路由）
  [路由 wave] 等全部 w2h 读 → 查小表把本 wave 各列、各块本片的权重全部解成 FP8 操作数（钉在寄存器里） ◀Ⓐ
  for 列 c = 本 wave 的一列（shared wave 只有 shared 一列） ◀Ⓒ
    有界等待落地区 [p, z] 里 (t, c) 那一行的首字不是哨兵（轮询间休眠）→ 读整行 576 个 f32，查到哨兵整行重读
    → 行最大值 → scale → 量化写进 LDS 本列的一段
  [路由 wave] for 列 c = 本 wave 的一列（各列都量化完才做 MFMA） ◀ⒶⒸ
    → for 块 b = 0 … 3：for k = 0 … 4（[k ≤ 3] 整 K128 步：读 LDS 激活 → 用解好的操作数 → 4 条 MFMA；[k = 4] 尾组半块：2 条 MFMA） ◀ⒶⒸ
    → × 通道因子 × scale × 路由权重（屏蔽的选成 0）→ lane &lt; 16 写进 LDS 的 partial 区
  b → 出口（每个 N16 块一个 wave）：按固定的树形次序加 4 列的 partial ◀Ⓒ
  → lane 组 g 把本片 partial 写穿进卡 g 出口槽的 [p, 本卡, t, j, z, 列]（收方与片都是本卡时不写，直接用）
  → lane 组 g 有界等待本卡出口槽 [p, 卡 z, t, j] 里片 g 的这些列都不是哨兵 → 写回哨兵
  → 按片序 0 … 3 f32 相加 → lane 组 0 写 bf16 out[t, z·1280 + 64j + 列] ◀Ⓒ
  → 线程 0 翻转奇偶字</pre></details></td></tr>
<tr><td>MTP DP</td><td><code>M_r</code> 1–4</td><td>2（寄存器）</td><td>178 → 2</td><td>5.6 KiB</td><td>同 MTP AR</td><td>4</td><td>1 → 2</td><td>同上</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · MTP DP（M_r 1–4） · 主路径 + Ⓑ DP 入口并进 + Ⓒ 常量</summary><pre>常量：W = 4，M_r = 2；每 token 180 个 Gate/Up 任务 + 80 个 Down WG（20 个列块 × 4 片）；本卡 1280 列、Down WG 64 列；片 = 4 个整 K128 步 + 尾组半块；3 个路由列 + shared ◀ⒷⒸ
Gate/Up 任务（token t 的一条路由 × 16 个 gate + 16 个 up 通道；4 个 wave 各管 K = H 的四分之一 = 10 个 K128 步，wave w 管步 10w … 10w+9）
  WG 的前 12 个线程各写一张小表进 LDS（d = 0–11 一套，全 WG 共用）
  读本任务的奇偶字 p、各卡落地区的地址与它来源行的调用计数 n（标量读）→ 等 ◀Ⓑ
  [编号 &lt; W 的任务（推送者 x）] 先把本卡各行按入口的字节量化、写穿进卡 (rank + x) 的入口收件箱 → 等写落地 → 置旗 = 各行计数 + 1 ◀Ⓑ
  有界等待自己 token 那行的入口旗 = n + 1 → 从本卡收件箱系统级读这一行的 FP8、xs 与行尾的路由（不读 x、不量化） ◀Ⓑ
  [token 的首个任务] 把行尾的路由（id + 1 与权重）写进本卡落地区之后的路由字 [p]、另一套写回哨兵 ◀Ⓑ
  → 发读本 wave 全部 K128 步的 gate、up 与它们的指数差字（不留到循环里补发） ◀Ⓑ
  → [路由没被屏蔽] 发读这 16 个通道的 gate、up 通道因子
  → 收件箱的 FP8 行写进 LDS → b ◀Ⓑ
  for i = 0 … 9（本 wave 的第 i 个 K128 步）
    [i 是 4 的倍数] 两个指数差字各用一条字节置换拼成从本 wave 第一步对齐的字 ◀Ⓑ
    → 从 LDS 读激活两次 16 B（K 段 g 取这一步的 32g..32g+31，广播）→ 等 W(i)
    → gate、up 各查一次小表、各解 4 个字 → 8 条 MFMA（gate、up 两条链交替）
  各 wave 把 gate、up 两条链的第 0 行写进 LDS → b
  → 线程 &lt; 16：4 个四分之一相加 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up
  → 先把本卡落地区 [1 − p, 4 个源卡] 的同一字写回哨兵 → 系统级写进 4 张卡落地区的 [p, 本卡, 行, 通道] → 线程 0 翻转奇偶字
  → 本任务的调用计数 + 1 ◀Ⓑ
Down WG（token t、列块 j、片 z；读本 WG 的奇偶字 p）
  每个 wave 写自己的一套小表
  路由 wave w（w = 0 … 2，管路由列 w）：本 wave 各列 mid 行的首轮读与本卡路由字的轮询一起发 → 有界等待路由字不是哨兵 → 发读一列 × 4 个 N16 块的 w2h：每块指数差字 + 4 条 16 B + 尾组半块 8 B，再加通道因子 ◀ⒷⒸ
  shared wave：发读 shared w2 在本卡列上卡 z 那片的 FP8 行（不等路由）
  for 列 c = 本 wave 的一列（shared wave 只有 shared 一列） ◀Ⓒ
    等这一列的首轮读（与路由字一起发的整行 576 个 f32；本 wave 的各列一起等）→ 查到哨兵整行重读（有界） ◀Ⓑ
    → 行最大值 → scale → 量化写进 LDS 本列的一段
    → for 块 b = 0 … 3：for k = 0 … 4（[k ≤ 3] 整 K128 步：读 LDS 激活 → 等 W → 解码 → 4 条 MFMA；[k = 4] 尾组半块：2 条 MFMA） ◀Ⓒ
    → × 通道因子 × scale × 路由权重（屏蔽的选成 0）→ lane &lt; 16 写进 LDS 的 partial 区
  b → 出口（每个 N16 块一个 wave）：按固定的树形次序加 4 列的 partial ◀Ⓒ
  → lane 组 home % 4 把本片 partial 写穿进 home 卡出口槽的 [p, 本卡, t, j, z, 列]（home 是本卡、片是本卡的不写） ◀Ⓑ
  → [本卡是 home] lane 组 g 有界等待本卡出口槽 [p, 卡 z, t, j] 里片 g 的这些列都不是哨兵 → 写回哨兵 → 按片序 0 … 3 f32 相加 → lane 组 0 写 bf16 out[t − 本卡·M_r, z·1280 + 64j + 列] ◀ⒷⒸ
  → 线程 0 翻转奇偶字</pre></details></td></tr>
<tr><td>Pro DP</td><td><code>M_r</code> 1–2</td><td>3（寄存器）</td><td>160 → 3</td><td>7.6 KiB</td><td>Down WG：1 个 token × 本卡 896 列里的 64 列 × 一片（卡 z 的 384）</td><td>4</td><td>1 → 3</td><td>同上</td><td>Down：wave 0–2 轮流管 6 个路由列（各 2 列），wave 3 管 shared</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro DP（M_r 1–2） · 主路径 + Ⓑ DP 入口并进 + Ⓓ 常量</summary><pre>常量：W = 8，M_r = 2；每 token 192 个 Gate/Up 任务 + 112 个 Down WG（14 个列块 × 8 片）；本卡 896 列、Down WG 64 列；片 = 3 个整 K128 步；6 个路由列 + shared ◀ⒷⒹ
Gate/Up 任务（token t 的一条路由 × 16 个 gate + 16 个 up 通道；4 个 wave 各管 K = H 的四分之一 = 14 个 K128 步，wave w 管步 14w … 14w+13） ◀Ⓓ
  WG 的前 12 个线程各写一张小表进 LDS（d = 0–11 一套，全 WG 共用）
  读本任务的奇偶字 p、各卡落地区的地址与它来源行的调用计数 n（标量读）→ 等 ◀Ⓑ
  [编号 &lt; W 的任务（推送者 x）] 先把本卡各行按入口的字节量化、写穿进卡 (rank + x) 的入口收件箱 → 等写落地 → 置旗 = 各行计数 + 1 ◀Ⓑ
  有界等待自己 token 那行的入口旗 = n + 1 → 从本卡收件箱系统级读这一行的 FP8、xs 与行尾的路由（不读 x、不量化） ◀Ⓑ
  [token 的首个任务] 把行尾的路由（id + 1 与权重）写进本卡落地区之后的路由字 [p]、另一套写回哨兵 ◀Ⓑ
  → 发读本 wave 全部 K128 步的 gate、up 与它们的指数差字（不留到循环里补发） ◀Ⓑ
  → [路由没被屏蔽] 发读这 16 个通道的 gate、up 通道因子
  → 收件箱的 FP8 行写进 LDS → b ◀Ⓑ
  for i = 0 … 13（本 wave 的第 i 个 K128 步） ◀Ⓓ
    [i 是 4 的倍数] 两个指数差字各用一条字节置换拼成从本 wave 第一步对齐的字 ◀Ⓑ
    → 从 LDS 读激活两次 16 B（K 段 g 取这一步的 32g..32g+31，广播）→ 等 W(i)
    → gate、up 各查一次小表、各解 4 个字 → 8 条 MFMA（gate、up 两条链交替）
  各 wave 把 gate、up 两条链的第 0 行写进 LDS → b
  → 线程 &lt; 16：4 个四分之一相加 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up
  → 先把本卡落地区 [1 − p, 8 个源卡] 的同一字写回哨兵 → 系统级写进 8 张卡落地区的 [p, 本卡, 行, 通道] → 线程 0 翻转奇偶字 ◀Ⓓ
  → 本任务的调用计数 + 1 ◀Ⓑ
Down WG（token t、列块 j、片 z；读本 WG 的奇偶字 p）
  每个 wave 写自己的一套小表
  路由 wave w（w = 0 … 2，管路由列 w、w + 3）：本 wave 各列 mid 行的首轮读与本卡路由字的轮询一起发 → 有界等待路由字不是哨兵 → 发读两列 × 4 个 N16 块的 w2h：每块两个指数差字 + 3 条 16 B，再加通道因子 ◀ⒷⒹ
  shared wave：发读 shared w2 在本卡列上卡 z 那片的 FP8 行（不等路由）
  for 列 c = 本 wave 的两列（shared wave 只有 shared 一列）
    等这一列的首轮读（与路由字一起发的整行 384 个 f32；本 wave 的各列一起等）→ 查到哨兵整行重读（有界） ◀ⒷⒹ
    → 行最大值 → scale → 量化写进 LDS 本列的一段
    → for 块 b = 0 … 3：for k = 0 … 2（整 K128 步：读 LDS 激活 → 等 W → 解码 → 4 条 MFMA） ◀Ⓓ
    → × 通道因子 × scale × 路由权重（屏蔽的选成 0）→ lane &lt; 16 写进 LDS 的 partial 区
  b → 出口（每个 N16 块一个 wave）：按固定的树形次序加 7 列的 partial
  → lane 组 home % 4 把本片 partial 写穿进 home 卡出口槽的 [p, 本卡, t, j, z, 列]（home 是本卡、片是本卡的不写） ◀Ⓑ
  → [本卡是 home] lane 组 g 有界等待本卡出口槽 [p, 卡 z, t, j] 里片 g、g + 4 的这些列都不是哨兵 → 写回哨兵 → 按片序 0 … 7 f32 相加 → lane 组 0 写 bf16 out[t − 本卡·M_r, z·896 + 64j + 列] ◀ⒷⒹ
  → 线程 0 翻转奇偶字</pre></details></td></tr>
<tr><td>Pro AR</td><td>M 3–12（捕获里 3–9）</td><td>3（寄存器）</td><td>153 → 3</td><td>7.6 KiB</td><td>同 Pro DP</td><td>4</td><td>1 → 3</td><td>同上</td><td>同 Pro DP；Gate/Up 任务先发 <code>x</code> 的读（Ⓔ）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（M 3–12） · 主路径 + Ⓓ 常量 + Ⓔ 8 卡 AR</summary><pre>常量：W = 8，M = 8；每 token 192 个 Gate/Up 任务 + 112 个 Down WG（14 个列块 × 8 片）；本卡 896 列、Down WG 64 列；片 = 3 个整 K128 步；6 个路由列 + shared ◀Ⓓ
Gate/Up 任务（token t 的一条路由 × 16 个 gate + 16 个 up 通道；4 个 wave 各管 K = H 的四分之一 = 14 个 K128 步，wave w 管步 14w … 14w+13） ◀Ⓓ
  WG 的前 12 个线程各写一张小表进 LDS（d = 0–11 一套，全 WG 共用）
  发读 x 行（bf16）→ 再发标量读：本任务的奇偶字 p、各卡落地区的地址、这条路由的 expert id（shared 另读首条路由的） ◀Ⓔ
  → 一次等齐这些标量读（x 仍在途）→ 发读本 wave 头两个指数差字（gate、up 各一）→ 发读步 0、1 的 gate、up（共 4 条 16 B） ◀Ⓔ
  → [路由没被屏蔽] 发读这 16 个通道的 gate、up 通道因子
  等 x → 本 wave 的 |x| 最大值写 LDS → b → 读各 wave 的最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b → 补发步 2 的 gate、up
  for i = 0 … 13（本 wave 的第 i 个 K128 步） ◀Ⓓ
    [i + 3 ≤ 本 wave 的末步] 补发步 i+3 的 gate、up（[i+3 是 4 的倍数] 先发它的两个指数差字）
    → [i 是 4 的倍数] 两个指数差字各用一条字节置换拼成从本 wave 第一步对齐的字
    → 从 LDS 读激活两次 16 B（K 段 g 取这一步的 32g..32g+31，广播）→ 等 W(i)
    → gate、up 各查一次小表、各解 4 个字 → 8 条 MFMA（gate、up 两条链交替）
  各 wave 把 gate、up 两条链的第 0 行写进 LDS → b
  → 线程 &lt; 16：4 个四分之一相加 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up
  → 先把本卡落地区 [1 − p, 8 个源卡] 的同一字写回哨兵 → 系统级写进 8 张卡落地区的 [p, 本卡, 行, 通道] → 线程 0 翻转奇偶字 ◀Ⓓ
Down WG（token t、列块 j、片 z；读本 WG 的奇偶字 p）
  每个 wave 写自己的一套小表
  路由 wave w（w = 0 … 2，管路由列 w、w + 3）：读调用方的路由 id、权重 → 发读两列 × 4 个 N16 块的 w2h：每块两个指数差字 + 3 条 16 B，再加通道因子 ◀Ⓓ
  shared wave：发读 shared w2 在本卡列上卡 z 那片的 FP8 行（不等路由）
  for 列 c = 本 wave 的两列（shared wave 只有 shared 一列）
    有界等待落地区 [p, z] 里 (t, c) 那一行的首字不是哨兵（轮询间休眠）→ 读整行 384 个 f32，查到哨兵整行重读 ◀Ⓓ
    → 行最大值 → scale → 量化写进 LDS 本列的一段
    → for 块 b = 0 … 3：for k = 0 … 2（整 K128 步：读 LDS 激活 → 等 W → 解码 → 4 条 MFMA） ◀Ⓓ
    → × 通道因子 × scale × 路由权重（屏蔽的选成 0）→ lane &lt; 16 写进 LDS 的 partial 区
  b → 出口（每个 N16 块一个 wave）：按固定的树形次序加 7 列的 partial
  → lane 组 g 把本片 partial 写穿进卡 g、g + 4 出口槽的 [p, 本卡, t, j, z, 列]（收方与片都是本卡时不写，直接用） ◀Ⓔ
  → lane 组 g 有界等待本卡出口槽 [p, 卡 z, t, j] 里片 g、g + 4 的这些列都不是哨兵 → 写回哨兵 ◀Ⓓ
  → 按片序 0 … 7 f32 相加 → lane 组 0 写 bf16 out[t, z·896 + 64j + 列] ◀Ⓓ
  → 线程 0 翻转奇偶字</pre></details></td></tr>
<tr><td>Pro AR 先解码</td><td>M 1–2</td><td>2（寄存器）</td><td>233 → 2</td><td>7.6 KiB</td><td>同上</td><td>4</td><td>1 → 2</td><td>同上</td><td>同上；路由 wave 等 <code>mid</code> 前先把两列 w2h 解成 FP8 操作数</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（M 1–2） · 主路径 + Ⓐ 先解码 + Ⓓ 常量 + Ⓔ 8 卡 AR</summary><pre>常量：W = 8，M = 1；每 token 192 个 Gate/Up 任务 + 112 个 Down WG（14 个列块 × 8 片）；本卡 896 列、Down WG 64 列；片 = 3 个整 K128 步；6 个路由列 + shared ◀ⒶⒹ
Gate/Up 任务（token t 的一条路由 × 16 个 gate + 16 个 up 通道；4 个 wave 各管 K = H 的四分之一 = 14 个 K128 步，wave w 管步 14w … 14w+13） ◀Ⓓ
  WG 的前 12 个线程各写一张小表进 LDS（d = 0–11 一套，全 WG 共用）
  发读 x 行（bf16）→ 再发标量读：本任务的奇偶字 p、各卡落地区的地址、这条路由的 expert id（shared 另读首条路由的） ◀Ⓔ
  → 一次等齐这些标量读（x 仍在途）→ 发读本 wave 头两个指数差字（gate、up 各一）→ 发读步 0、1 的 gate、up（共 4 条 16 B） ◀Ⓔ
  → [路由没被屏蔽] 发读这 16 个通道的 gate、up 通道因子
  等 x → 本 wave 的 |x| 最大值写 LDS → b → 读各 wave 的最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b → 补发步 2 的 gate、up
  for i = 0 … 13（本 wave 的第 i 个 K128 步） ◀Ⓓ
    [i + 3 ≤ 本 wave 的末步] 补发步 i+3 的 gate、up（[i+3 是 4 的倍数] 先发它的两个指数差字）
    → [i 是 4 的倍数] 两个指数差字各用一条字节置换拼成从本 wave 第一步对齐的字
    → 从 LDS 读激活两次 16 B（K 段 g 取这一步的 32g..32g+31，广播）→ 等 W(i)
    → gate、up 各查一次小表、各解 4 个字 → 8 条 MFMA（gate、up 两条链交替）
  各 wave 把 gate、up 两条链的第 0 行写进 LDS → b
  → 线程 &lt; 16：4 个四分之一相加 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up
  → 先把本卡落地区 [1 − p, 8 个源卡] 的同一字写回哨兵 → 系统级写进 8 张卡落地区的 [p, 本卡, 行, 通道] → 线程 0 翻转奇偶字 ◀Ⓓ
Down WG（token t、列块 j、片 z；读本 WG 的奇偶字 p）
  每个 wave 写自己的一套小表
  路由 wave w（w = 0 … 2，管路由列 w、w + 3）：读调用方的路由 id、权重 → 发读两列 × 4 个 N16 块的 w2h：每块两个指数差字 + 3 条 16 B，再加通道因子 ◀Ⓓ
  shared wave：发读 shared w2 在本卡列上卡 z 那片的 FP8 行（不等路由）
  [路由 wave] 等全部 w2h 读 → 查小表把本 wave 各列、各块本片的权重全部解成 FP8 操作数（钉在寄存器里） ◀Ⓐ
  for 列 c = 本 wave 的两列（shared wave 只有 shared 一列）
    有界等待落地区 [p, z] 里 (t, c) 那一行的首字不是哨兵（轮询间休眠）→ 读整行 384 个 f32，查到哨兵整行重读 ◀Ⓓ
    → 行最大值 → scale → 量化写进 LDS 本列的一段
  [路由 wave] for 列 c = 本 wave 的两列（各列都量化完才做 MFMA） ◀Ⓐ
    → for 块 b = 0 … 3：for k = 0 … 2（整 K128 步：读 LDS 激活 → 用解好的操作数 → 4 条 MFMA） ◀ⒶⒹ
    → × 通道因子 × scale × 路由权重（屏蔽的选成 0）→ lane &lt; 16 写进 LDS 的 partial 区
  b → 出口（每个 N16 块一个 wave）：按固定的树形次序加 7 列的 partial
  → lane 组 g 把本片 partial 写穿进卡 g、g + 4 出口槽的 [p, 本卡, t, j, z, 列]（收方与片都是本卡时不写，直接用） ◀Ⓔ
  → lane 组 g 有界等待本卡出口槽 [p, 卡 z, t, j] 里片 g、g + 4 的这些列都不是哨兵 → 写回哨兵 ◀Ⓓ
  → 按片序 0 … 7 f32 相加 → lane 组 0 写 bf16 out[t, z·896 + 64j + 列] ◀Ⓓ
  → 线程 0 翻转奇偶字</pre></details></td></tr>
</tbody>
</table>

  - grid = `M`·（每 token 的 Gate/Up 任务 + 每 token 的 Down WG）：Gate/Up 任务按（token，槽列，N16 块）编号，shared 的槽列多一行（拆成两半）；Down WG 编号 = 任务总数 + (t·（本卡列 ÷ Down WG 列数）+ j)·`W` + z，片号最快、同一 (t, j) 的 `W` 片编号相邻。每 token 的数（1.6 的常量表）：Flash 288 + 160、MTP 180 + 80、Pro 192 + 112。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Flash AR M1 / M8 | 448 / 3584 | 448 / 3584 | 1.5 / 11.8 | 一轮 / 约 2.9 轮 |
  | Flash DP `M_r` 4（M 16） | 7168 | 7168 | 23.6 | 约 7.9 轮 |
  | Pro AR M1 / M8 | 304 / 2432 | 304 / 2432 | 1.0 / 8.0 | 一轮 / 约 2.7 轮 |
  | Pro DP `M_r` 2（M 16） | 4864 | 4864 | 16.0 | 约 5.3 轮 |

  - 两种 WG 不同时用 LDS，共用一块：Gate/Up 放 `x` 行、各 wave 的部分和与小表；Down 放各路由列与 shared 的 `mid` 行（量化后的 FP8）与 partial。
  - shared 作末槽列一起算（混合）：只在 token 的首个 routed id ≥ 0 且末槽列是 `E` 时算，否则不读权重、那行为 0；屏蔽的路由用 0 字节的缓冲视图去读（越界检查直接返回 0、不访存，没有分支）。
- **数据放置**：Gate/Up 任务：`x` 行量化后放 LDS 给各 wave 共用（广播读）；routed 权重（16 B 布局）直读寄存器、不经 LDS（每份只服务一条路由），每个 K128 步一个 lane 两条 16 B（同通道块的 gate 行、up 行），AR 在途 6 条（量化 `x` 之前先发 4 条、之后补 2 条），DP 的 `x` 已是 FP8、全部先发；指数差字每 4 个 K128 步一个，在它覆盖的第一块的权重之前发；shared 的 FP8 权重直接当 MFMA 操作数；权重按非临时策略读；收尾把 16 个通道的 f32 `mid` 系统级写进各卡落地区的 [奇偶, 本卡, 行, 通道]（数据即旗）。Down 的路由 wave 先把它全部列 × 块的 w2h 读一次发出（每列：本片的整 K128 步 + 尾组半块，每个 N16 块一份），再系统级轮询落地区里卡 z 推来的 `mid` 行；shared wave 的 FP8 权重读不等路由；Down 每列的 `mid` 行按行量化进 LDS，partial 写进 LDS。
- **流水线**（下图是 Flash AR M8；两种 WG 各一段）：

```text
常量：W = 4，M = 8；每 token 288 个 Gate/Up 任务 + 160 个 Down WG（40 个列块 × 4 片）；本卡 1280 列、Down WG 32 列；片 = 4 个整 K128 步 + 尾组半块；6 个路由列 + shared
Gate/Up 任务（token t 的一条路由 × 16 个 gate + 16 个 up 通道；4 个 wave 各管 K = H 的四分之一 = 10 个 K128 步，wave w 管步 10w … 10w+9）
  WG 的前 12 个线程各写一张小表进 LDS（d = 0–11 一套，全 WG 共用）
  读本任务的奇偶字 p 与各卡落地区的地址（标量读）→ 等
  发读 x 行（bf16）| 读这条路由的 expert id
  → 等 id → 发读本 wave 头两个指数差字（gate、up 各一）→ 发读步 0、1 的 gate、up（共 4 条 16 B）
  → [路由没被屏蔽] 发读这 16 个通道的 gate、up 通道因子
  等 x → 本 wave 的 |x| 最大值写 LDS → b → 读各 wave 的最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b → 补发步 2 的 gate、up
  for i = 0 … 9（本 wave 的第 i 个 K128 步）
    [i + 3 ≤ 本 wave 的末步] 补发步 i+3 的 gate、up（[i+3 是 4 的倍数] 先发它的两个指数差字）
    → [i 是 4 的倍数] 两个指数差字各用一条字节置换拼成从本 wave 第一步对齐的字
    → 从 LDS 读激活两次 16 B（K 段 g 取这一步的 32g..32g+31，广播）→ 等 W(i)
    → gate、up 各查一次小表、各解 4 个字 → 8 条 MFMA（gate、up 两条链交替）
  各 wave 把 gate、up 两条链的第 0 行写进 LDS → b
  → 线程 < 16：4 个四分之一相加 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up
  → 先把本卡落地区 [1 − p, 4 个源卡] 的同一字写回哨兵 → 系统级写进 4 张卡落地区的 [p, 本卡, 行, 通道] → 线程 0 翻转奇偶字
Down WG（token t、列块 j、片 z；读本 WG 的奇偶字 p）
  每个 wave 写自己的一套小表
  路由 wave w（w = 0 … 2，管路由列 w、w + 3）：读调用方的路由 id、权重 → 发读两列 × 2 个 N16 块的 w2h：每块指数差字 + 4 条 16 B + 尾组半块 8 B，再加通道因子
  shared wave：发读 shared w2 在本卡列上卡 z 那片的 FP8 行（不等路由）
  for 列 c = 本 wave 的两列（shared wave 只有 shared 一列）
    有界等待落地区 [p, z] 里 (t, c) 那一行的首字不是哨兵（轮询间休眠）→ 读整行 576 个 f32，查到哨兵整行重读
    → 行最大值 → scale → 量化写进 LDS 本列的一段
    → for 块 b = 0 … 1：for k = 0 … 4（[k ≤ 3] 整 K128 步：读 LDS 激活 → 等 W → 解码 → 4 条 MFMA；[k = 4] 尾组半块：2 条 MFMA）
    → × 通道因子 × scale × 路由权重（屏蔽的选成 0）→ lane < 16 写进 LDS 的 partial 区
  b → 出口（每个 N16 块一个 wave）：按固定的树形次序加 7 列的 partial
  → lane 组 g 把本片 partial 写穿进卡 g 出口槽的 [p, 本卡, t, j, z, 列]（收方与片都是本卡时不写，直接用）
  → lane 组 g 有界等待本卡出口槽 [p, 卡 z, t, j] 里片 g 的这些列都不是哨兵 → 写回哨兵
  → 按片序 0 … 3 f32 相加 → lane 组 0 写 bf16 out[t, z·1280 + 32j + 列]
  → 线程 0 翻转奇偶字
```

记号：`→` 必要先后；`|` 穿插；「等 X」= 用前等 X 到达；`b` = WG barrier；`p` = 本 WG 的奇偶字；`W(i)` = 第 `i` 个 K128 步的 gate、up 权重读；片 z = 卡 z 的 `I` 切片在 w2h 的 K 里那段；`[条件]` = 只在条件成立时做。Gate/Up 图中「第 0 行」指 MFMA 的行：A 是广播到 16 行的激活，第 0 行的列 `n` 就是通道 `n`。

出口的收发（同一 token t、同一列块 j；列块 j = 本卡列的第 32j … 32j + 31 列，MTP 与 Pro 是 64 列）：

| 卡 r 上的 Down WG (t, j, z) | 算并发出 | 收、加、写 |
|---|---|---|
| AR | 卡 r 的列块 j 在片 z 上的 partial：lane 组 g 写穿进卡 g 出口槽 [p, 源卡 r, t, j, 片 z]（8 卡时 lane 组 g 管卡 g、g + 4；收方与片都是本卡时不写，直接用） | 本卡出口槽 [p, 源卡 z, t, j, 片 0 … `W`−1] = 卡 z 的列块 j 的 `W` 片（卡 z 上的 WG (t, j, 0 … `W`−1) 发来；lane 组 g 收片 g，8 卡时收 g、g + 4）→ 按片序 f32 加 → out[t, z·本卡列 + 32j + 列] |
| DP | 同上，只写 home 卡的出口槽（lane 组 home % 4 写） | 只在 home 卡上收、加 → out[t − home·`M_r`, z·本卡列 + 32j + 列] |

同一 (t, j) 的 `W` 张卡 × `W` 片构成一个 `W` × `W` 矩阵：元 (r, z) 由卡 r 的 WG (t, j, z) 算、发给每张卡（DP 只发 home）；收方卡上的 WG (t, j, z) 收矩阵的第 z 行、加齐后写卡 z 那段列。所以每张卡的 `W` 个 WG (t, j, ·) 合起来写满 token t 在 `W` 张卡列块 j 上的列（拼列）。

<details><summary>Ⓐ 先解码 · AR 的先解码行（Flash 与 MTP 的 M1、Pro 的 M 1–2；表行的先解码选项）：路由 wave 在等 mid 之前先把它两列 w2h 解成 FP8 操作数、钉在寄存器里；mid 到后先量化全部列，再做两条 MFMA 链（数值不变，寄存器 Flash 124 → 194、Pro 153 → 233）</summary>

```diff
+   [路由 wave] 等全部 w2h 读 → 查小表把本 wave 各列、各块本片的权重全部解成 FP8 操作数（钉在寄存器里）
    for 列 c = 本 wave 的两列（shared wave 只有 shared 一列）
      有界等待落地区 [p, z] 里 (t, c) 那一行的首字不是哨兵（轮询间休眠）→ 读整行 576 个 f32，查到哨兵整行重读
      → 行最大值 → scale → 量化写进 LDS 本列的一段
+   [路由 wave] for 列 c = 本 wave 的两列（各列都量化完才做 MFMA）
~ 「（[k ≤ 3] 整 K128 步：读 LDS 激活 → 等 W → 解码 → 4 条 MFMA；」→「（[k ≤ 3] 整 K128 步：读 LDS 激活 → 用解好的操作数 → 4 条 MFMA；」
~ 「M = 8；」→「M = 1；」
```

</details>

<details><summary>Ⓑ DP 入口并进 · 三种层的 DP decode 档（标签 a8w4_decode_rs）：编号最小的 W 个任务先把本卡行量化、推进各卡入口收件箱并置旗；各任务等自己 token 那行的旗再读 FP8 行、权重全部先发；token 的首个任务把路由写进本卡路由字，Down 轮询它；出口只送 home 卡、只有 home 收</summary>

```diff
-   读本任务的奇偶字 p 与各卡落地区的地址（标量读）→ 等
-   发读 x 行（bf16）| 读这条路由的 expert id
-   → 等 id → 发读本 wave 头两个指数差字（gate、up 各一）→ 发读步 0、1 的 gate、up（共 4 条 16 B）
+   读本任务的奇偶字 p、各卡落地区的地址与它来源行的调用计数 n（标量读）→ 等
+   [编号 < W 的任务（推送者 x）] 先把本卡各行按入口的字节量化、写穿进卡 (rank + x) 的入口收件箱 → 等写落地 → 置旗 = 各行计数 + 1
+   有界等待自己 token 那行的入口旗 = n + 1 → 从本卡收件箱系统级读这一行的 FP8、xs 与行尾的路由（不读 x、不量化）
+   [token 的首个任务] 把行尾的路由（id + 1 与权重）写进本卡落地区之后的路由字 [p]、另一套写回哨兵
+   → 发读本 wave 全部 K128 步的 gate、up 与它们的指数差字（不留到循环里补发）
    → [路由没被屏蔽] 发读这 16 个通道的 gate、up 通道因子
-   等 x → 本 wave 的 |x| 最大值写 LDS → b → 读各 wave 的最大值 → scale
-   → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b → 补发步 2 的 gate、up
+   → 收件箱的 FP8 行写进 LDS → b
  …
-     [i + 3 ≤ 本 wave 的末步] 补发步 i+3 的 gate、up（[i+3 是 4 的倍数] 先发它的两个指数差字）
-     → [i 是 4 的倍数] 两个指数差字各用一条字节置换拼成从本 wave 第一步对齐的字
+     [i 是 4 的倍数] 两个指数差字各用一条字节置换拼成从本 wave 第一步对齐的字
  …
    → 先把本卡落地区 [1 − p, 4 个源卡] 的同一字写回哨兵 → 系统级写进 4 张卡落地区的 [p, 本卡, 行, 通道] → 线程 0 翻转奇偶字
+   → 本任务的调用计数 + 1
  …
-   路由 wave w（w = 0 … 2，管路由列 w、w + 3）：读调用方的路由 id、权重 → 发读两列 × 2 个 N16 块的 w2h：每块指数差字 + 4 条 16 B + 尾组半块 8 B，再加通道因子
+   路由 wave w（w = 0 … 2，管路由列 w、w + 3）：本 wave 各列 mid 行的首轮读与本卡路由字的轮询一起发 → 有界等待路由字不是哨兵 → 发读两列 × 2 个 N16 块的 w2h：每块指数差字 + 4 条 16 B + 尾组半块 8 B，再加通道因子
  …
-     有界等待落地区 [p, z] 里 (t, c) 那一行的首字不是哨兵（轮询间休眠）→ 读整行 576 个 f32，查到哨兵整行重读
+     等这一列的首轮读（与路由字一起发的整行 576 个 f32；本 wave 的各列一起等）→ 查到哨兵整行重读（有界）
  …
-   → lane 组 g 把本片 partial 写穿进卡 g 出口槽的 [p, 本卡, t, j, z, 列]（收方与片都是本卡时不写，直接用）
-   → lane 组 g 有界等待本卡出口槽 [p, 卡 z, t, j] 里片 g 的这些列都不是哨兵 → 写回哨兵
-   → 按片序 0 … 3 f32 相加 → lane 组 0 写 bf16 out[t, z·1280 + 32j + 列]
+   → lane 组 home % 4 把本片 partial 写穿进 home 卡出口槽的 [p, 本卡, t, j, z, 列]（home 是本卡、片是本卡的不写）
+   → [本卡是 home] lane 组 g 有界等待本卡出口槽 [p, 卡 z, t, j] 里片 g 的这些列都不是哨兵 → 写回哨兵 → 按片序 0 … 3 f32 相加 → lane 组 0 写 bf16 out[t − 本卡·M_r, z·1280 + 32j + 列]
~ 「M = 8；」→「M_r = 2；」
```

</details>

<details><summary>Ⓒ 常量 · MTP（E 128、TOPK 3）：Down WG 管 64 列（4 个 N16 块），3 个路由 wave 各管 1 个路由列；每 token 180 个 Gate/Up 任务、80 个 Down WG</summary>

```diff
~ 「每 token 288 个 Gate/Up 任务 + 160 个 Down WG（40 个列块 × 4 片）」→「每 token 180 个 Gate/Up 任务 + 80 个 Down WG（20 个列块 × 4 片）」
~ 「Down WG 32 列」→「Down WG 64 列」
~ 「6 个路由列 + shared」→「3 个路由列 + shared」
~ 「路由 wave w（w = 0 … 2，管路由列 w、w + 3）」→「路由 wave w（w = 0 … 2，管路由列 w）」
~ 「两列 × 2 个 N16 块的 w2h」→「一列 × 4 个 N16 块的 w2h」
~ 「for 列 c = 本 wave 的两列（」→「for 列 c = 本 wave 的一列（」
~ 「for 块 b = 0 … 1」→「for 块 b = 0 … 3」
~ 「加 7 列的 partial」→「加 4 列的 partial」
~ 「32j」→「64j」
```

</details>

<details><summary>Ⓓ 常量 · Pro（8 卡、H 7168、I 384 没有尾组）：Gate/Up 每 wave 14 个 K128 步；本卡 896 列、Down WG 64 列；片 = 3 个整 K128 步（片起点不整 4 步时先读两个指数差字、按字节对齐到本片首步），没有尾组半块；出口每组 lane 收两片、按片序 0 … 7 加</summary>

```diff
~ 「W = 4，」→「W = 8，」
~ 「每 token 288 个 Gate/Up 任务 + 160 个 Down WG（40 个列块 × 4 片）；本卡 1280 列、Down WG 32 列；片 = 4 个整 K128 步 + 尾组半块」→「每 token 192 个 Gate/Up 任务 + 112 个 Down WG（14 个列块 × 8 片）；本卡 896 列、Down WG 64 列；片 = 3 个整 K128 步」
~ 「K = H 的四分之一 = 10 个 K128 步，wave w 管步 10w … 10w+9」→「K = H 的四分之一 = 14 个 K128 步，wave w 管步 14w … 14w+13」
~ 「for i = 0 … 9（」→「for i = 0 … 13（」
~ 「4 张卡落地区」→「8 张卡落地区」
~ 「[1 − p, 4 个源卡]」→「[1 − p, 8 个源卡]」
~ 「两列 × 2 个 N16 块的 w2h：每块指数差字 + 4 条 16 B + 尾组半块 8 B」→「两列 × 4 个 N16 块的 w2h：每块两个指数差字 + 3 条 16 B」
~ 「整行 576 个 f32」→「整行 384 个 f32」
~ 「for 块 b = 0 … 1」→「for 块 b = 0 … 3」
~ 「for k = 0 … 4（[k ≤ 3] 整 K128 步」→「for k = 0 … 2（整 K128 步」
~ 「；[k = 4] 尾组半块：2 条 MFMA）」→「）」
~ 「片 g 的这些列」→「片 g、g + 4 的这些列」
~ 「按片序 0 … 3 f32 相加」→「按片序 0 … 7 f32 相加」
~ 「z·1280 + 32j + 列」→「z·896 + 64j + 列」
```

</details>

<details><summary>Ⓔ 8 卡 AR · Pro AR（8 卡、没有入口）：Gate/Up 任务先发 x 行的读，再发奇偶字、对端地址与路由 id 的标量读，一次等齐就发权重读（原来是等一轮标量读、再等一轮 x 与 id）；出口每组 lane 发两张卡</summary>

```diff
-   读本任务的奇偶字 p 与各卡落地区的地址（标量读）→ 等
-   发读 x 行（bf16）| 读这条路由的 expert id
-   → 等 id → 发读本 wave 头两个指数差字（gate、up 各一）→ 发读步 0、1 的 gate、up（共 4 条 16 B）
+   发读 x 行（bf16）→ 再发标量读：本任务的奇偶字 p、各卡落地区的地址、这条路由的 expert id（shared 另读首条路由的）
+   → 一次等齐这些标量读（x 仍在途）→ 发读本 wave 头两个指数差字（gate、up 各一）→ 发读步 0、1 的 gate、up（共 4 条 16 B）
~ 「写穿进卡 g 出口槽」→「写穿进卡 g、g + 4 出口槽」
```

</details>

- **关键设计**：一次 launch 省掉 Gate/Up 与 Down 之间的边界：Down 的权重读（与先解码）压在各卡 Gate/Up 与 `mid` 交换下面；出口每卡收本卡列的 `W` 片、按片序（= 卡号序）f32 加。Gate/Up 任务少先发、边用边补：在途读少、寄存器少，每 SIMD 能多驻 wave 掩盖读延迟；权重非临时读（每个权重字节每次调用只读一次）。Pro DP `M_r` 1 / 2 对 TP 排法的两 kernel 快 5.6 / 1.3%，MTP DP `M_r` 1 / 2 对冻结基线（入口 + 两 kernel）1.45 / 1.52×；Pro AR 换到它后对 TP 排法两 kernel 的快慢见 1.4 折叠「Pro AR 换到 H 切的去留」。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **为什么一次 launch 能省**：Down 的权重读与 Gate/Up 的计算重叠（M 小时 Down WG 与 Gate/Up 同轮驻留，开头就把这片权重全部发出去）；Gate/Up 的收尾不必等整个 kernel 结束。代价：`mid` 走不缓存的落地区（写穿 + 系统级读）、多一次复位写，比 TP 排法的两 kernel 多一跳卡间同步（卡 r 的 Down 要等卡 z 的 Gate/Up，出口再等各卡的片），各卡在 GPU 上对齐时这一跳露出来（约 0.5 µs，结构性）。
- **Gate/Up 任务的分工**（推断，由任务划分推出）：一个任务只管 16 个 gate + 16 个 up 通道，极小的 M 也有足够多的任务铺满 CU；4 个 wave 都要有活，只剩沿 K 切四份，在收尾经 LDS 相加；gate 与 up 两条链共用同一份激活。shared 槽列每 16 个通道拆给 2 个任务：FP8 权重字节是 fp4 的两倍，拆开后每个任务读的字节与 routed 相同。
- **Gate/Up 在途几条**（AR；在 TP 排法的同一计算体上测）：量化前先发 6 条时 101 个寄存器（每 SIMD 4 个 wave），峰值在量化的逐值除法路径（极端行才走）；量化前先发 4 条、量化后补 2 条是 96 个、5 个 wave。也试过先发 6 条、逐值除法每 4 个值打包写完再算下 4 个（同样 96 个）：同窗 4 轮 M4 慢 5%、其余 ±1%，取 4 + 2。DP 的 `x` 已是 FP8、不量化，权重全部先发（Pro 28 条 16 B → 160 个寄存器、每 CU 3 个 WG）。
- **指数差字**：K 的四分之一不一定从字的开头起（Flash 10 步、Pro 14 步，wave 1、3 从字的中间开始）；每 4 步用一条字节置换把字 `q`、`q+1` 拼成从本 wave 第一步对齐的字；每个字的读紧挨它覆盖的块（否则调度器把它排到全部权重读之后）。
- **非临时读**（ATT，单卡 M1，TP 排法的同一 Gate/Up）：常规读时主循环等全局读占 34%，限在经 cache 的读吞吐（约 1.9 TB/s）；改后 Gate/Up 14.75 → 9.5 µs、1.57 → 2.43 TB/s，整层 M1–5 对常规读 1.45–1.54×。16 B 对 8 B 布局（同窗 4 轮，kernel 耗时）：M1 / 2 / 4 / 8 / 16 为 1.05 / 1.02 / 1.08 / 1.04 / 1.00×；M16 两种布局都卡在约 3.3 TB/s，线程跟踪里发不出 VMEM 占 62–77%：仍受读权重限。SiLU 用硬件的近似 exp / 倒数，精度在容差内。
- **WG 256 线程、每 WG 一个任务**（Pro DP，对冻结基线即 TP 排法的两个 kernel，自测）：512 线程、每 WG 两个任务时寄存器 160 → 每 CU 1 个 WG，`M_r` 1 / 2 0.841 / 0.763×；压到 128 个寄存器溢出 172 B，0.703 / 0.687×；改成 256 线程、一个任务回到每 CU 3 个 WG（1.002 / 0.943×），加轮询合并（路由字与 `mid` 行的首轮读一起发）1.020 / 0.975×，Down WG 由 32 列改 64 列（每 token 每片的 Down WG 减半）1.062 / 1.014×。Flash 的 Down WG 仍 32 列：每 wave 两列 × 4 块的权重寄存器放不下（规则在 1.6 的常量表）。
- **AR 的结构调整**（Flash AR，同窗对冻结基线，每 WG 512 线程的旧版）：不先解码 M1 慢 7.5%、graph M1 慢 4%；先解码后 M1 慢 3%；`mid` 先轮询首字（休眠 4）再取整行：M2 快 2%（少与 Gate/Up 任务的权重读抢带宽）；先解码时先量化全部列再做 MFMA：M1 再快 1%；不先解码时两列分开等、到一列做一列：M8 快 2.6%、M16 快 3%（先解码的行用它反慢，所以只用于非首行）。两组独占卡的同窗：M1 +1.0 / +2.3%、M4 +2.5 / −0.5%、M8 −1.9 / −2.9%、M16 −3.9 / −4.0%、graph M1 −0.3 / −5.2%、M4 +2.1–2.6%（+ = 慢）。试过 Down 每 wave 管一列（近似：每 wave 活减半）无益，没做 512 线程的 Down。
- **先解码为什么只开前一两批**：M 稍大时 Down 轮询的 `mid` 多半已到，先解码只把等权重与解码串起来、不再与 MFMA 交错；寄存器 194 / 233 → 每 SIMD 2 个 wave，Flash M1 的 448 个、Pro M1–2 的 304 / 608 个 WG 全驻留或近乎全驻留，不碍事。Pro AR 先解码用到 M2：不先解码时 M2 对 TP 排法 0.95–0.99、graph M2 0.94–0.95，先解码后 1.000 / 0.985（同窗，1.4 折叠）。
- **8 卡 AR 的 Gate/Up 先发 x（Ⓔ）**：ATT 看到 Pro AR Gate/Up 任务开头两轮等待约 2.2k 周期（先等奇偶字与对端地址的标量读，再等 x 与 id 的向量读，才发权重读）；改成 x 先发、标量读一次等齐后同窗 M2–12 稳定快约 1%、graph M1 约 2.5%。只在 8 卡、没有入口时开（由 Spec 推出，不是开关）：Flash、MTP 与全部 DP 的 decode ISA 逐字不变。
- **Pro AR 的 M1 慢在哪**（ATT，Pro AR M1）：Down WG 一生约 30k 周期里，出口等远端片约 8k（等最慢那个源 WG 的片，不是带宽）、权重读约 7k、先解码约 6k。试过让 Down 等本卡 Gate/Up 做完再读权重（假设它抢 HBM）：更慢（M1 23.6 对 21.2 µs），Down 早发权重读是有益的。所以「本卡先把 8 片加成一份再发」的出口变体（只省出口流量、反多一次本卡汇合）缩不短 M1 等最慢远端片的链，没做。试过先解码的 Down WG 改 32 列（寄存器 233 → 132）：8 卡上挂住（GPU 自旋），没查，放弃。
- **逐位**：`mid` 仍按每卡 576 片一行一个 scale 量化（同 TP 排法的 Down，不用 1×128 组），每片 partial 读 w2h 的 16 B 布局；w2h 的指数差按整行的最大码取，解码值与 TP 排法只差 2 的幂，乘通道因子后相同（前提见 2.1 折叠）；Flash 与 MTP 换到它时对读 8 B TP 排法 w2 的两 kernel decode 实测逐位相同（Flash M 1–16 × 4 组 × 普通 / 带屏蔽与补齐行，约 560 万个输出，0 个不同；冻结基线之前的旧测；换 K 分组本身不保证逐位，见 2.1 折叠「8 B 布局与换布局后的逐位」）。Pro AR 换过来不逐位（TP 排法的 decode 交换按卡号序加整 `H` 的 partial，这里按片序加本卡列的片，舍入点不同），过 FP32 判据，各卡与两次调用逐位。
- **钉住**：用空 asm 以寄存器约束读一遍，把算它们的指令钉在原处（不钉 LLVM 会把它们下沉到首次使用处，读延迟串起来）：Gate/Up 开头的奇偶字、调用计数、各卡落地区地址、路由 id；出口的错误位与出口槽地址；先解码 Down 的操作数（钉在 `mid` 轮询之前）；拼列出口的单元奇偶、错误位、地址表也这样钉。
- **Down 在途权重 ≤ 128 个寄存器**：整层单 kernel 的寄存器数由 Gate/Up 任务定，Down 路由 wave 在途的权重寄存器压在 128 以下（低于 Gate/Up 任务的用量），就不会抬高整个 kernel 的寄存器；1.6 常量表 decode Down WG 列数的「每块 ≤ 128」就是它。
- **不会死锁**：Gate/Up 任务不等任何东西（AR）或只等各卡的推送者（DP：各卡编号最小的 WG，先推后等）；Down WG 等编号在前的 Gate/Up（各卡的）与同 (j, t) 的 `W` 片（编号相邻）。每个 XCD 都先派发完自己的 Gate/Up 才派发 Down，所以 Down 等的 `mid` 总会到；出口的 `W` 片发射号相邻、分在 `W` 个 XCD 上（2.3 ② 的「同一组」）：发射号在它们之前的 WG 都完成后，各卡的这 `W` 个 WG 都已上 CU，先发后等，一起做完；DP 的推送者是编号最小的 `W` 个任务，开头就都在 CU 上。片号若不在最快的一维，WG 不能全驻留时出口会互等成环（探针在 M16 实测超时）。
- **每种状态一套**：DP 与 AR 各一套、每个（路由宽, `I`）一套落地区 / 出口槽 / 奇偶字（2.3 折叠）：若 DP 与 AR 共用一套，两次 DP 调用之间夹奇数次 AR 调用时，DP 的奇偶落回上一次写过的那一套，Down 可能先读到上一次的旧路由（不超时、静默算错）。AR 的状态在建层时建、没有 SDMA 与首批集体分配，不跑 `prepare` 也能捕获。
- **没做的**：`mid` 推 bf16 或 1×128 组 FP8（Down 要按 576 片的 f32 行求 amax 才与 TP 排法逐位相同；1×128 组的探针版慢 1–5%）；出口改成「片在本卡加好、再拼列交换」（多一次卡内同步，更慢）；两 kernel 的 H 切（Gate/Up 推 `mid` → Down，慢 2–7%）；decode 档不排序的收益（对排序后按块算）：M1 快 2.6–5.8 倍（单卡测量）。
- **11 条核对**：带宽与延迟受限（MFMA 占比 < 1%），针对 compute bound 大 tile 的各条不适用；Gate/Up 段受任务体约束（DP 的 Pro 28 条 16 B 读全部先发 → 160 个寄存器、每 CU 3 个 WG），要更快得另写 Gate/Up 体。

</details>

#### B. stream

- **用在哪**：stream 档的 ②，收尾自己量化 `mid` 并送出（③ 并进 ②）：
  - DP（Flash `M_r` 5–1120、MTP 5–960、Pro 3–576）：按每卡 `I` 切片的 1×128 组量化，FP8 与组 scale 按紧凑行写穿进本卡的落地槽，每个 WG 写完给本块所在段计数加 1；`mid` 全收集的 SDMA 发包由本 kernel 的一个发包 WG 提交。标签 `a8w4_gateup_stream_h_rs_bm16_sh_q` / `_bm32_sh_q`；块 64 的批另带入口并进（推送 WG 推本卡行的其余行段）：`a8w4_gateup_stream_h_rs_bm64_sh_ag_q`。
  - AR（Flash 17 起、MTP 13 起、Pro 13 起，含每个子批）：按行量化（与 `row_quant_fp8` 逐位相同），FP8 与行 scale 按路由行写穿进各卡的落地区（数据即旗，不计段），标签 `a8w4_gateup_stream_h_ar_bmB_sh_q`。
- **输入 → 输出**：`xq`（DP：本卡收件箱；块 64 时其余各卡的行开始只有首 1 KiB）、`xs`、排序表 → 落地槽 `[紧凑行, 行距]` 的 FP8 与组 scale（DP）或各卡落地区 `[路由行, I + 16]` 的 FP8 与行 scale（AR）；shared 恒并进（expert `E` 的块）。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>DP 块 32</td><td>Flash <code>M_r</code> 17–400、MTP 43–213、Pro 33–200</td><td>5（寄存器）</td><td>86 → 5</td><td>8.1 KiB</td><td>计算 WG：32 行 × 64 个通道（gate、up 各 64），走完整个 K；发包 WG：<code>W</code> − 1 条 SDMA 队列 × 全部段</td><td>4</td><td>1 → 5</td><td>计算 WG 1×4；发包 WG 不按输出切</td><td>计算 WG：一个 16 通道的 gate 块与同通道的 up 块（两条累加链）；发包 WG：wave w 管队列 w、w + 4、…</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash DP（M_r 17–400） · 主路径</summary><pre>常量：Flash DP 块 32（S ≤ 2），K = 5120 = 80 个 K64 步；激活环 2 组 × 每组 2 个 K64 步；权重提前 5 个 K64 步；一块 = 9 个计算 WG（通道组 n = 0 … 8，每个 64 通道；组对 k = 通道组 2k、2k+1，通道组 8 是尾组）；落地行距 624 B；段 = 32 个排序块；3 条 SDMA 队列
发包 WG（前置行里的一个 WG）
  e = epoch + 1；wave w（w = 0 … 2）管到卡 rank + 1 + w 的队列：有界等待队列空闲
  → for 段 c = 0 … 段数 − 1：写 [POLL 段计数 = 9 × 段内块数（非末段每 256 × 16 个引擎周期轮询一次）→ COPY 本卡槽里这段的紧凑行 → 对端槽 → FENCE 对端段旗 = e]
  → 提交 → b → 线程 0 存回 e；退出
计算 WG（排序块 b、通道组 n）
  系统级发读组对 ⌊n/2⌋ 的到达计数（本代起点）
  每个 wave 把整套小表写进 LDS
  读块头：总行数、本块 expert、各 M16 块的排序行号（每 lane 一个）→ 等 → 有效 M16 块数 S（S = 0 退出；每种 S 一份代码）
  → [本块 expert = E] 换 shared 的计算体：同一循环，权重读预排的 FP8（几个 shared 块时同 routed 非临时读，否则经 cache），不读指数差、不查表、不解码
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  发读第 0、1 组激活 | 发读 W(0 … 4)（gate、up 交替；每 4 个 K128 步多一个指数差字）→ 等第 0 组 → 写进环的前一半 → b
  for k = 0 … 79（K64 步；全展开，每步一个调度区）
    [k 偶] 发读第 k/2 + 2 组激活 | [k + 5 ≤ 末步] 发读 W(k+5)
    → 从环读 A(k)：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B
    → [k 偶] 等这个 K128 步的 gate、up → 两个 key 各取一次小表
    → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这个 K128 步的第 2(k%2)、2(k%2)+1 条，两条链）
    → [k 奇] 等第 k/2 + 1 组 → 写进环的另一半（上一组读过的那半）→ b
  发读 xs（每个 M16 块一个 token）与本 wave 16 个通道的 gate / up 通道因子 → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up（不写 f32）
  → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → [n ≤ 7] wave s 对 M16 块 s 的 16 行原子 max 进组对 ⌊n/2⌋ 的本代半区 → 等写完 → b
     → wave 0 到达一次（2k 加 15、2k+1 加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读组最大
  → 组 scale = 组 amax / 240（0 取 1）、商同 row_quant_fp8 → FP8 与组 scale（行内字节 I + 4·⌊n/2⌋）按紧凑行写穿进本卡落地槽
  → [n 偶] 清下一代的半区 → 等写落地 → b → 本块所在段的计数 + 1</pre></details><details><summary>完整流程 · MTP DP（M_r 43–213） · 主路径</summary><pre>常量：Flash DP 块 32（S ≤ 2），K = 5120 = 80 个 K64 步；激活环 2 组 × 每组 2 个 K64 步；权重提前 5 个 K64 步；一块 = 9 个计算 WG（通道组 n = 0 … 8，每个 64 通道；组对 k = 通道组 2k、2k+1，通道组 8 是尾组）；落地行距 624 B；段 = 32 个排序块；3 条 SDMA 队列
发包 WG（前置行里的一个 WG）
  e = epoch + 1；wave w（w = 0 … 2）管到卡 rank + 1 + w 的队列：有界等待队列空闲
  → for 段 c = 0 … 段数 − 1：写 [POLL 段计数 = 9 × 段内块数（非末段每 256 × 16 个引擎周期轮询一次）→ COPY 本卡槽里这段的紧凑行 → 对端槽 → FENCE 对端段旗 = e]
  → 提交 → b → 线程 0 存回 e；退出
计算 WG（排序块 b、通道组 n）
  系统级发读组对 ⌊n/2⌋ 的到达计数（本代起点）
  每个 wave 把整套小表写进 LDS
  读块头：总行数、本块 expert、各 M16 块的排序行号（每 lane 一个）→ 等 → 有效 M16 块数 S（S = 0 退出；每种 S 一份代码）
  → [本块 expert = E] 换 shared 的计算体：同一循环，权重读预排的 FP8（几个 shared 块时同 routed 非临时读，否则经 cache），不读指数差、不查表、不解码
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  发读第 0、1 组激活 | 发读 W(0 … 4)（gate、up 交替；每 4 个 K128 步多一个指数差字）→ 等第 0 组 → 写进环的前一半 → b
  for k = 0 … 79（K64 步；全展开，每步一个调度区）
    [k 偶] 发读第 k/2 + 2 组激活 | [k + 5 ≤ 末步] 发读 W(k+5)
    → 从环读 A(k)：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B
    → [k 偶] 等这个 K128 步的 gate、up → 两个 key 各取一次小表
    → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这个 K128 步的第 2(k%2)、2(k%2)+1 条，两条链）
    → [k 奇] 等第 k/2 + 1 组 → 写进环的另一半（上一组读过的那半）→ b
  发读 xs（每个 M16 块一个 token）与本 wave 16 个通道的 gate / up 通道因子 → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up（不写 f32）
  → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → [n ≤ 7] wave s 对 M16 块 s 的 16 行原子 max 进组对 ⌊n/2⌋ 的本代半区 → 等写完 → b
     → wave 0 到达一次（2k 加 15、2k+1 加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读组最大
  → 组 scale = 组 amax / 240（0 取 1）、商同 row_quant_fp8 → FP8 与组 scale（行内字节 I + 4·⌊n/2⌋）按紧凑行写穿进本卡落地槽
  → [n 偶] 清下一代的半区 → 等写落地 → b → 本块所在段的计数 + 1</pre></details><details><summary>完整流程 · Pro DP（M_r 33–200） · 主路径 + Ⓔ 常量 + Ⓕ Pro 的块 16 / 32</summary><pre>常量：Pro DP 块 32（S ≤ 2），K = 7168 = 112 个 K64 步；激活环 2 组 × 每组 2 个 K64 步；权重提前 5 个 K64 步；一块 = 6 个计算 WG（通道组 n = 0 … 5，每个 64 通道；组对 k = 通道组 2k、2k+1，没有尾组）；落地行距 400 B；段 = 32 个排序块；7 条 SDMA 队列 ◀ⒺⒻ
发包 WG（前置行里的一个 WG）
  e = epoch + 1；wave w（w = 0 … 3）管到卡 rank + 1 + w、rank + 5 + w 的队列（wave 3 只管 1 条）：有界等待队列空闲 ◀Ⓔ
  → for 段 c = 0 … 段数 − 1：写 [POLL 段计数 = 6 × 段内块数（非末段每 256 × 16 个引擎周期轮询一次）→ COPY 本卡槽里这段的紧凑行 → 对端槽 → FENCE 对端段旗 = e] ◀Ⓕ
  → 提交 → b → 线程 0 存回 e；退出
计算 WG（排序块 b、通道组 n）
  系统级发读组对 ⌊n/2⌋ 的到达计数（本代起点）
  每个 wave 把整套小表写进 LDS
  读块头：总行数、本块 expert、各 M16 块的排序行号（每 lane 一个）→ 等 → 有效 M16 块数 S（S = 0 退出；每种 S 一份代码）
  → [本块 expert = E] 换 shared 的计算体：同一循环，权重读预排的 FP8（几个 shared 块时同 routed 非临时读，否则经 cache），不读指数差、不查表、不解码
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  发读第 0、1 组激活 | 发读 W(0 … 4)（gate、up 交替；每 4 个 K128 步多一个指数差字）→ 等第 0 组 → 写进环的前一半 → b
  for k = 0 … 111（K64 步；全展开，每步一个调度区） ◀Ⓔ
    [k 偶] 发读第 k/2 + 2 组激活 | [k + 5 ≤ 末步] 发读 W(k+5)
    → 从环读 A(k)：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B
    → [k 偶] 等这个 K128 步的 gate、up → 两个 key 各取一次小表
    → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这个 K128 步的第 2(k%2)、2(k%2)+1 条，两条链）
    → [k 奇] 等第 k/2 + 1 组 → 写进环的另一半（上一组读过的那半）→ b
  发读 xs（每个 M16 块一个 token）与本 wave 16 个通道的 gate / up 通道因子 → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up（不写 f32）
  → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → wave s 对 M16 块 s 的 16 行原子 max 进组对 ⌊n/2⌋ 的本代半区 → 等写完 → b ◀Ⓕ
     → wave 0 到达一次（2k 加 15、2k+1 加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读组最大
  → 组 scale = 组 amax / 240（0 取 1）、商同 row_quant_fp8 → FP8 与组 scale（行内字节 I + 4·⌊n/2⌋）按紧凑行写穿进本卡落地槽
  → [n 偶] 清下一代的半区 → 等写落地 → b → 本块所在段的计数 + 1</pre></details></td></tr>
<tr><td>DP 块 16</td><td>Flash <code>M_r</code> 5–16、MTP 5–42、Pro 3–32</td><td>6（寄存器）</td><td>76 → 6</td><td>8.1 KiB</td><td>计算 WG：16 行 × 64 个通道</td><td>4</td><td>1 → 6</td><td>同上</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP（块 16） · 主路径 + Ⓐ 块 16</summary><pre>常量：Flash DP 块 16（S ≤ 1），K = 5120 = 80 个 K64 步；激活环 2 组 × 每组 4 个 K64 步；权重提前 5 个 K64 步；一块 = 9 个计算 WG（通道组 n = 0 … 8，每个 64 通道；组对 k = 通道组 2k、2k+1，通道组 8 是尾组）；落地行距 624 B；段 = 32 个排序块；3 条 SDMA 队列 ◀Ⓐ
发包 WG（前置行里的一个 WG）
  e = epoch + 1；wave w（w = 0 … 2）管到卡 rank + 1 + w 的队列：有界等待队列空闲
  → for 段 c = 0 … 段数 − 1：写 [POLL 段计数 = 9 × 段内块数（非末段每 256 × 16 个引擎周期轮询一次）→ COPY 本卡槽里这段的紧凑行 → 对端槽 → FENCE 对端段旗 = e]
  → 提交 → b → 线程 0 存回 e；退出
计算 WG（排序块 b、通道组 n）
  系统级发读组对 ⌊n/2⌋ 的到达计数（本代起点）
  每个 wave 把整套小表写进 LDS
  读块头：总行数、本块 expert、各 M16 块的排序行号（每 lane 一个）→ 等 → 有效 M16 块数 S（S = 0 退出；每种 S 一份代码）
  → [本块 expert = E] 换 shared 的计算体：同一循环，权重读预排的 FP8（几个 shared 块时同 routed 非临时读，否则经 cache），不读指数差、不查表、不解码
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  发读第 0、1 组激活 | 发读 W(0 … 4)（gate、up 交替；每 4 个 K128 步多一个指数差字）→ 等第 0 组 → 写进环的前一半 → b
  for k = 0 … 79（K64 步；全展开，每步一个调度区）
    [k % 4 = 0] 发读第 k/4 + 2 组激活 | [k + 5 ≤ 末步] 发读 W(k+5) ◀Ⓐ
    → 从环读 A(k)：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B（每组 4 步、一次读覆盖 4 步） ◀Ⓐ
    → [k 偶] 等这个 K128 步的 gate、up → 两个 key 各取一次小表
    → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这个 K128 步的第 2(k%2)、2(k%2)+1 条，两条链）
    → [k % 4 = 3] 等第 k/4 + 1 组 → 写进环的另一半（上一组读过的那半）→ b ◀Ⓐ
  发读 xs（每个 M16 块一个 token）与本 wave 16 个通道的 gate / up 通道因子 → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up（不写 f32）
  → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → [n ≤ 7] wave s 对 M16 块 s 的 16 行原子 max 进组对 ⌊n/2⌋ 的本代半区 → 等写完 → b
     → wave 0 到达一次（2k 加 15、2k+1 加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读组最大
  → 组 scale = 组 amax / 240（0 取 1）、商同 row_quant_fp8 → FP8 与组 scale（行内字节 I + 4·⌊n/2⌋）按紧凑行写穿进本卡落地槽
  → [n 偶] 清下一代的半区 → 等写落地 → b → 本块所在段的计数 + 1</pre></details><details><summary>完整流程 · Pro DP（M_r 3–32） · 主路径 + Ⓐ 块 16 + Ⓔ 常量 + Ⓕ Pro 的块 16 / 32</summary><pre>常量：Pro DP 块 16（S ≤ 1），K = 7168 = 112 个 K64 步；激活环 2 组 × 每组 4 个 K64 步；权重提前 5 个 K64 步；一块 = 6 个计算 WG（通道组 n = 0 … 5，每个 64 通道；组对 k = 通道组 2k、2k+1，没有尾组）；落地行距 400 B；段 = 32 个排序块；7 条 SDMA 队列 ◀ⒶⒺⒻ
发包 WG（前置行里的一个 WG）
  e = epoch + 1；wave w（w = 0 … 3）管到卡 rank + 1 + w、rank + 5 + w 的队列（wave 3 只管 1 条）：有界等待队列空闲 ◀Ⓔ
  → for 段 c = 0 … 段数 − 1：写 [POLL 段计数 = 6 × 段内块数（非末段每 256 × 16 个引擎周期轮询一次）→ COPY 本卡槽里这段的紧凑行 → 对端槽 → FENCE 对端段旗 = e] ◀Ⓕ
  → 提交 → b → 线程 0 存回 e；退出
计算 WG（排序块 b、通道组 n）
  系统级发读组对 ⌊n/2⌋ 的到达计数（本代起点）
  每个 wave 把整套小表写进 LDS
  读块头：总行数、本块 expert、各 M16 块的排序行号（每 lane 一个）→ 等 → 有效 M16 块数 S（S = 0 退出；每种 S 一份代码）
  → [本块 expert = E] 换 shared 的计算体：同一循环，权重读预排的 FP8（几个 shared 块时同 routed 非临时读，否则经 cache），不读指数差、不查表、不解码
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  发读第 0、1 组激活 | 发读 W(0 … 4)（gate、up 交替；每 4 个 K128 步多一个指数差字）→ 等第 0 组 → 写进环的前一半 → b
  for k = 0 … 111（K64 步；全展开，每步一个调度区） ◀Ⓔ
    [k % 4 = 0] 发读第 k/4 + 2 组激活 | [k + 5 ≤ 末步] 发读 W(k+5) ◀Ⓐ
    → 从环读 A(k)：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B（每组 4 步、一次读覆盖 4 步） ◀Ⓐ
    → [k 偶] 等这个 K128 步的 gate、up → 两个 key 各取一次小表
    → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这个 K128 步的第 2(k%2)、2(k%2)+1 条，两条链）
    → [k % 4 = 3] 等第 k/4 + 1 组 → 写进环的另一半（上一组读过的那半）→ b ◀Ⓐ
  发读 xs（每个 M16 块一个 token）与本 wave 16 个通道的 gate / up 通道因子 → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up（不写 f32）
  → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → wave s 对 M16 块 s 的 16 行原子 max 进组对 ⌊n/2⌋ 的本代半区 → 等写完 → b ◀Ⓕ
     → wave 0 到达一次（2k 加 15、2k+1 加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读组最大
  → 组 scale = 组 amax / 240（0 取 1）、商同 row_quant_fp8 → FP8 与组 scale（行内字节 I + 4·⌊n/2⌋）按紧凑行写穿进本卡落地槽
  → [n 偶] 清下一代的半区 → 等写落地 → b → 本块所在段的计数 + 1</pre></details></td></tr>
<tr><td>DP 块 64 + 入口并进，4 wave</td><td>Flash <code>M_r</code> 401–1120、MTP 214–960（<code>I</code> 带尾组）</td><td>4（寄存器，也受 LDS）</td><td>128 → 4（scratch 24 B）</td><td>16 KiB</td><td>计算 WG：64 行 × 64 个通道；推送 WG：本卡 <code>M_r</code> 行的 1/8</td><td>4</td><td>1 → 4</td><td>同上</td><td>计算 WG 同上；推送 WG 的 wave i 管本 WG 那些行里的第 i、i+4、… 行</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP（块 64） · 主路径 + Ⓑ 块 64 + Ⓒ 入口并进</summary><pre>常量：Flash DP 块 64（S ≤ 4），K = 5120 = 80 个 K64 步；激活环 2 组 × 每组 2 个 K64 步；权重提前 5 个 K64 步；一块 = 9 个计算 WG（通道组 n = 0 … 8，每个 64 通道；组对 k = 通道组 2k、2k+1，通道组 8 是尾组）；落地行距 624 B；段 = 32 个排序块；3 条 SDMA 队列 ◀Ⓑ
推送 WG（前置行里编号最小的 8 个） ◀Ⓒ
  读本次 epoch（入口存回的）与各卡收件箱、旗的地址 ◀Ⓒ
  → for 行段 c = 1 … 4：本 WG 管的本卡行（每 wave 每轮 2 行）读本卡收件箱的第 c 个行段 → 等 → 写穿其余 3 张卡收件箱的同一位置 ◀Ⓒ
    → 等写落地 → b → 线程 0 在其余 3 张卡置行段旗 S[c][本卡][本 WG] = epoch；推完退出 ◀Ⓒ
发包 WG（前置行里的一个 WG）
  e = epoch + 1；wave w（w = 0 … 2）管到卡 rank + 1 + w 的队列：有界等待队列空闲
  → for 段 c = 0 … 段数 − 1：写 [POLL 段计数 = 9 × 段内块数（非末段每 256 × 16 个引擎周期轮询一次）→ COPY 本卡槽里这段的紧凑行 → 对端槽 → FENCE 对端段旗 = e]
  → 提交 → b → 线程 0 存回 e；退出
计算 WG（排序块 b、通道组 n）
  系统级发读组对 ⌊n/2⌋ 的到达计数（本代起点）
  不建小表（每个 K128 步现算） ◀Ⓑ
  读块头：总行数、本块 expert、各 M16 块的排序行号（每 lane 一个）→ 等 → 有效 M16 块数 S（S = 0 退出；每种 S 一份代码）
  → 系统级读第 1 个行段的旗（lane = 来源卡 × 8 + 推送 WG） ◀Ⓒ
  → [本块 expert = E] 换 shared 的计算体：同一循环，权重读预排的 FP8（几个 shared 块时同 routed 非临时读，否则经 cache），不读指数差、不查表、不解码
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  发读第 0、1 组激活 | 发读 W(0 … 4)（gate、up 交替；每 4 个 K128 步多一个指数差字）→ 等第 0 组 → 写进环的前一半 → b
  for k = 0 … 79（K64 步；全展开，每步一个调度区；激活都用系统级读） ◀Ⓒ
    [k 是行段 c ≥ 1 的首步] 预读的第 c 个行段旗没齐就有界等待 → [c ≤ 3] 预读第 c+1 个行段旗 ◀Ⓒ
    [k 偶] 发读第 k/2 + 2 组激活 | [k + 5 ≤ 末步] 发读 W(k+5)
    → 从环读 A(k)：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B
    → [k 偶] 等这个 K128 步的 gate、up → 两个 key 各现算一张小表 ◀Ⓑ
    → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这个 K128 步的第 2(k%2)、2(k%2)+1 条，两条链）
    [S = 4] 解码提前一步：第 k 步的 16 条 MFMA 用上一步解好的 W(k)，每条 MFMA 后插 3 条 VALU 解 W(k+1)；MFMA 按 M16 块在外排（每块的 A 用完即可释放） ◀Ⓑ
    → [k 奇] 等第 k/2 + 1 组 → 写进环的另一半（上一组读过的那半）→ b
  发读 xs（每个 M16 块一个 token）与本 wave 16 个通道的 gate / up 通道因子 → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up（不写 f32）
  → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → [n ≤ 7] wave s 对 M16 块 s 的 16 行原子 max 进组对 ⌊n/2⌋ 的本代半区 → 等写完 → b
     → wave 0 到达一次（2k 加 15、2k+1 加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读组最大
  → 组 scale = 组 amax / 240（0 取 1）、商同 row_quant_fp8 → FP8 与组 scale（行内字节 I + 4·⌊n/2⌋）按紧凑行写穿进本卡落地槽
  → [n 偶] 清下一代的半区 → 等写落地 → b → 本块所在段的计数 + 1</pre></details></td></tr>
<tr><td>DP 块 64 + 入口并进，8 wave</td><td>Pro <code>M_r</code> 201–576（<code>I</code> 无尾组）</td><td>2（寄存器）</td><td>123 → 4（scratch 20 B）</td><td>16 KiB</td><td>计算 WG：64 行 × 一个 1×128 组（gate、up 各 128）</td><td>8</td><td>2 → 4</td><td>1×8</td><td>计算 WG：一个 16 通道的 gate 块与 up 块</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro DP（M_r 201–576） · 主路径 + Ⓑ 块 64 + Ⓒ 入口并进 + Ⓓ 8 wave 块 64 + Ⓔ 常量</summary><pre>常量：Pro DP 块 64（S ≤ 4），K = 7168 = 112 个 K64 步；激活环 2 组 × 每组 2 个 K64 步；权重提前 5 个 K64 步；一块 = 3 个计算 WG（组 n = 0 … 2，每个一个 1×128 组 = 128 个通道，8 个 wave）；落地行距 400 B；段 = 32 个排序块；7 条 SDMA 队列 ◀ⒷⒹⒺ
推送 WG（前置行里编号最小的 8 个） ◀Ⓒ
  读本次 epoch（入口存回的）与各卡收件箱、旗的地址 ◀Ⓒ
  → for 行段 c = 1 … 6：本 WG 管的本卡行（每 wave 每轮 2 行）读本卡收件箱的第 c 个行段 → 等 → 写穿其余 7 张卡收件箱的同一位置 ◀ⒸⒹ
    → 等写落地 → b → 线程 0 在其余 7 张卡置行段旗 S[c][本卡][本 WG] = epoch；推完退出 ◀ⒸⒹ
发包 WG（前置行里的一个 WG）
  e = epoch + 1；wave w（w = 0 … 3）管到卡 rank + 1 + w、rank + 5 + w 的队列（wave 3 只管 1 条）：有界等待队列空闲 ◀Ⓔ
  → for 段 c = 0 … 段数 − 1：写 [POLL 段计数 = 3 × 段内块数（非末段每 256 × 16 个引擎周期轮询一次）→ COPY 本卡槽里这段的紧凑行 → 对端槽 → FENCE 对端段旗 = e] ◀Ⓓ
  → 提交 → b → 线程 0 存回 e；退出
计算 WG（排序块 b、通道组 n）
  不建小表（每个 K128 步现算） ◀Ⓑ
  读块头：总行数、本块 expert、各 M16 块的排序行号（每 lane 一个）→ 等 → 有效 M16 块数 S（S = 0 退出；每种 S 一份代码）
  → 系统级读第 1 个行段的旗（lane = 来源卡 × 8 + 推送 WG） ◀Ⓒ
  → [本块 expert = E] 换 shared 的计算体：同一循环，权重读预排的 FP8（几个 shared 块时同 routed 非临时读，否则经 cache），不读指数差、不查表、不解码
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  发读第 0、1 组激活 | 发读 W(0 … 4)（gate、up 交替；每 4 个 K128 步多一个指数差字）→ 等第 0 组 → 写进环的前一半 → b
  for k = 0 … 111（K64 步；全展开，每步一个调度区；激活都用系统级读） ◀ⒸⒺ
    [k 是行段 c ≥ 1 的首步] 预读的第 c 个行段旗没齐就有界等待 → [c ≤ 5] 预读第 c+1 个行段旗 ◀ⒸⒹ
    [k 偶] 发读第 k/2 + 2 组激活 | [k + 5 ≤ 末步] 发读 W(k+5)
    → 从环读 A(k)：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B
    → [k 偶] 等这个 K128 步的 gate、up → 两个 key 各现算一张小表 ◀Ⓑ
    → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这个 K128 步的第 2(k%2)、2(k%2)+1 条，两条链）
    [S = 4] 解码提前一步：第 k 步的 16 条 MFMA 用上一步解好的 W(k)，每条 MFMA 后插 3 条 VALU 解 W(k+1)；MFMA 按 M16 块在外排（每块的 A 用完即可释放） ◀Ⓑ
    → [k 奇] 等第 k/2 + 1 组 → 写进环的另一半（上一组读过的那半）→ b
  发读 xs（每个 M16 块一个 token）与本 wave 16 个通道的 gate / up 通道因子 → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up（不写 f32）
  → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 128 个通道的组最大 → b ◀Ⓓ
  → 组 scale = 组 amax / 240（0 取 1）、商同 row_quant_fp8 → FP8 与组 scale（行内字节 I + 4·n）按紧凑行写穿进本卡落地槽 ◀Ⓓ
  → 等写落地 → b → 本块所在段的计数 + 1 ◀Ⓓ</pre></details></td></tr>
<tr><td>AR 块 16 / 32 / 64</td><td>Flash 17–64 / 65–832 / 833–2816；MTP 13–42 / 43–554 / 555–4096；Pro 13–136 / 137–832 / 833–2816</td><td>6 / 5 / 4（寄存器；块 64 也受 LDS）</td><td>76 → 6 / 88 → 5 / 128 → 4（块 64 scratch 12 B）</td><td>8.1 / 8.1 / 16 KiB</td><td>16 / 32 / 64 行 × 64 个通道</td><td>4</td><td>1 → 6 / 5 / 4</td><td>1×4</td><td>一个 16 通道的 gate 块与同通道的 up 块（两条累加链）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP AR（块 32） · 主路径 + Ⓖ AR</summary><pre>常量：Flash AR 块 32（S ≤ 2），K = 5120 = 80 个 K64 步；激活环 2 组 × 每组 2 个 K64 步；权重提前 5 个 K64 步；一块 = 9 个计算 WG（通道组 n = 0 … 8，每个 64 通道）；落地行 592 B（576 B FP8 + 16 B 行 scale）；4 张卡的落地区 ◀Ⓖ
计算 WG（排序块 b、通道组 n）
  系统级发读本块的到达计数（本代起点） ◀Ⓖ
  每个 wave 把整套小表写进 LDS
  读块头：总行数、本块 expert、各 M16 块的排序行号（每 lane 一个）→ 等 → 有效 M16 块数 S（S = 0 退出；每种 S 一份代码）
  → [本块 expert = E] 换 shared 的计算体：同一循环，权重读预排的 FP8（几个 shared 块时同 routed 非临时读，否则经 cache），不读指数差、不查表、不解码
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  发读第 0、1 组激活 | 发读 W(0 … 4)（gate、up 交替；每 4 个 K128 步多一个指数差字）→ 等第 0 组 → 写进环的前一半 → b
  for k = 0 … 79（K64 步；全展开，每步一个调度区）
    [k 偶] 发读第 k/2 + 2 组激活 | [k + 5 ≤ 末步] 发读 W(k+5)
    → 从环读 A(k)：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B
    → [k 偶] 等这个 K128 步的 gate、up → 两个 key 各取一次小表
    → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这个 K128 步的第 2(k%2)、2(k%2)+1 条，两条链）
    → [k 奇] 等第 k/2 + 1 组 → 写进环的另一半（上一组读过的那半）→ b
  发读 xs（每个 M16 块一个 token）与本 wave 16 个通道的 gate / up 通道因子 → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up（不写 f32）
  → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → wave s 对 M16 块 s 的 16 行原子 max 进本块的本代半区 → 等写完 → b ◀Ⓖ
     → wave 0 到达一次（通道组 0 加 8、其余加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读整行最大 ◀Ⓖ
  → 行 scale = amax / 240（0 取 1）、商同 row_quant_fp8 → [n = 0] wave 0 每行一个 lane 把行 scale 写成 16 B ◀Ⓖ
  → FP8 经 LDS 拼成每行 64 B（本 WG 的 64 个通道）→ 写穿进本卡与其余 3 张卡落地区的 [奇偶, 本卡片, 路由行] ◀Ⓖ
  → [n = 0] 清下一代的半区 ◀Ⓖ</pre></details><details><summary>完整流程 · Flash / MTP AR（块 16） · 主路径 + Ⓐ 块 16 + Ⓖ AR</summary><pre>常量：Flash AR 块 16（S ≤ 1），K = 5120 = 80 个 K64 步；激活环 2 组 × 每组 4 个 K64 步；权重提前 5 个 K64 步；一块 = 9 个计算 WG（通道组 n = 0 … 8，每个 64 通道）；落地行 592 B（576 B FP8 + 16 B 行 scale）；4 张卡的落地区 ◀ⒶⒼ
计算 WG（排序块 b、通道组 n）
  系统级发读本块的到达计数（本代起点） ◀Ⓖ
  每个 wave 把整套小表写进 LDS
  读块头：总行数、本块 expert、各 M16 块的排序行号（每 lane 一个）→ 等 → 有效 M16 块数 S（S = 0 退出；每种 S 一份代码）
  → [本块 expert = E] 换 shared 的计算体：同一循环，权重读预排的 FP8（几个 shared 块时同 routed 非临时读，否则经 cache），不读指数差、不查表、不解码
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  发读第 0、1 组激活 | 发读 W(0 … 4)（gate、up 交替；每 4 个 K128 步多一个指数差字）→ 等第 0 组 → 写进环的前一半 → b
  for k = 0 … 79（K64 步；全展开，每步一个调度区）
    [k % 4 = 0] 发读第 k/4 + 2 组激活 | [k + 5 ≤ 末步] 发读 W(k+5) ◀Ⓐ
    → 从环读 A(k)：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B（每组 4 步、一次读覆盖 4 步） ◀Ⓐ
    → [k 偶] 等这个 K128 步的 gate、up → 两个 key 各取一次小表
    → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这个 K128 步的第 2(k%2)、2(k%2)+1 条，两条链）
    → [k % 4 = 3] 等第 k/4 + 1 组 → 写进环的另一半（上一组读过的那半）→ b ◀Ⓐ
  发读 xs（每个 M16 块一个 token）与本 wave 16 个通道的 gate / up 通道因子 → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up（不写 f32）
  → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → wave s 对 M16 块 s 的 16 行原子 max 进本块的本代半区 → 等写完 → b ◀Ⓖ
     → wave 0 到达一次（通道组 0 加 8、其余加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读整行最大 ◀Ⓖ
  → 行 scale = amax / 240（0 取 1）、商同 row_quant_fp8 → [n = 0] wave 0 每行一个 lane 把行 scale 写成 16 B ◀Ⓖ
  → FP8 经 LDS 拼成每行 64 B（本 WG 的 64 个通道）→ 写穿进本卡与其余 3 张卡落地区的 [奇偶, 本卡片, 路由行] ◀Ⓖ
  → [n = 0] 清下一代的半区 ◀Ⓖ</pre></details><details><summary>完整流程 · Flash / MTP AR（块 64） · 主路径 + Ⓑ 块 64 + Ⓖ AR</summary><pre>常量：Flash AR 块 64（S ≤ 4），K = 5120 = 80 个 K64 步；激活环 2 组 × 每组 2 个 K64 步；权重提前 5 个 K64 步；一块 = 9 个计算 WG（通道组 n = 0 … 8，每个 64 通道）；落地行 592 B（576 B FP8 + 16 B 行 scale）；4 张卡的落地区 ◀ⒷⒼ
计算 WG（排序块 b、通道组 n）
  系统级发读本块的到达计数（本代起点） ◀Ⓖ
  不建小表（每个 K128 步现算） ◀Ⓑ
  读块头：总行数、本块 expert、各 M16 块的排序行号（每 lane 一个）→ 等 → 有效 M16 块数 S（S = 0 退出；每种 S 一份代码）
  → [本块 expert = E] 换 shared 的计算体：同一循环，权重读预排的 FP8（几个 shared 块时同 routed 非临时读，否则经 cache），不读指数差、不查表、不解码
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  发读第 0、1 组激活 | 发读 W(0 … 4)（gate、up 交替；每 4 个 K128 步多一个指数差字）→ 等第 0 组 → 写进环的前一半 → b
  for k = 0 … 79（K64 步；全展开，每步一个调度区）
    [k 偶] 发读第 k/2 + 2 组激活 | [k + 5 ≤ 末步] 发读 W(k+5)
    → 从环读 A(k)：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B
    → [k 偶] 等这个 K128 步的 gate、up → 两个 key 各现算一张小表 ◀Ⓑ
    → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这个 K128 步的第 2(k%2)、2(k%2)+1 条，两条链）
    [S = 4] 解码提前一步：第 k 步的 16 条 MFMA 用上一步解好的 W(k)，每条 MFMA 后插 3 条 VALU 解 W(k+1)；MFMA 按 M16 块在外排（每块的 A 用完即可释放） ◀Ⓑ
    → [k 奇] 等第 k/2 + 1 组 → 写进环的另一半（上一组读过的那半）→ b
  发读 xs（每个 M16 块一个 token）与本 wave 16 个通道的 gate / up 通道因子 → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up（不写 f32）
  → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → wave s 对 M16 块 s 的 16 行原子 max 进本块的本代半区 → 等写完 → b ◀Ⓖ
     → wave 0 到达一次（通道组 0 加 8、其余加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读整行最大 ◀Ⓖ
  → 行 scale = amax / 240（0 取 1）、商同 row_quant_fp8 → [n = 0] wave 0 每行一个 lane 把行 scale 写成 16 B ◀Ⓖ
  → FP8 经 LDS 拼成每行 64 B（本 WG 的 64 个通道）→ 写穿进本卡与其余 3 张卡落地区的 [奇偶, 本卡片, 路由行] ◀Ⓖ
  → [n = 0] 清下一代的半区 ◀Ⓖ</pre></details><details><summary>完整流程 · Pro AR（块 32） · 主路径 + Ⓖ AR + Ⓗ 常量（Pro AR）</summary><pre>常量：Pro AR 块 32（S ≤ 2），K = 7168 = 112 个 K64 步；激活环 2 组 × 每组 2 个 K64 步；权重提前 5 个 K64 步；一块 = 6 个计算 WG（通道组 n = 0 … 5，每个 64 通道）；落地行 400 B（384 B FP8 + 16 B 行 scale）；8 张卡的落地区 ◀ⒼⒽ
计算 WG（排序块 b、通道组 n）
  系统级发读本块的到达计数（本代起点） ◀Ⓖ
  每个 wave 把整套小表写进 LDS
  读块头：总行数、本块 expert、各 M16 块的排序行号（每 lane 一个）→ 等 → 有效 M16 块数 S（S = 0 退出；每种 S 一份代码）
  → [本块 expert = E] 换 shared 的计算体：同一循环，权重读预排的 FP8（几个 shared 块时同 routed 非临时读，否则经 cache），不读指数差、不查表、不解码
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  发读第 0、1 组激活 | 发读 W(0 … 4)（gate、up 交替；每 4 个 K128 步多一个指数差字）→ 等第 0 组 → 写进环的前一半 → b
  for k = 0 … 111（K64 步；全展开，每步一个调度区） ◀Ⓗ
    [k 偶] 发读第 k/2 + 2 组激活 | [k + 5 ≤ 末步] 发读 W(k+5)
    → 从环读 A(k)：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B
    → [k 偶] 等这个 K128 步的 gate、up → 两个 key 各取一次小表
    → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这个 K128 步的第 2(k%2)、2(k%2)+1 条，两条链）
    → [k 奇] 等第 k/2 + 1 组 → 写进环的另一半（上一组读过的那半）→ b
  发读 xs（每个 M16 块一个 token）与本 wave 16 个通道的 gate / up 通道因子 → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up（不写 f32）
  → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → wave s 对 M16 块 s 的 16 行原子 max 进本块的本代半区 → 等写完 → b ◀Ⓖ
     → wave 0 到达一次（通道组 0 加 11、其余加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读整行最大 ◀ⒼⒽ
  → 行 scale = amax / 240（0 取 1）、商同 row_quant_fp8 → [n = 0] wave 0 每行一个 lane 把行 scale 写成 16 B ◀Ⓖ
  → FP8 经 LDS 拼成每行 64 B（本 WG 的 64 个通道）→ 写穿进本卡与其余 7 张卡落地区的 [奇偶, 本卡片, 路由行] ◀ⒼⒽ
  → [n = 0] 清下一代的半区 ◀Ⓖ</pre></details><details><summary>完整流程 · Pro AR（块 16） · 主路径 + Ⓐ 块 16 + Ⓖ AR + Ⓗ 常量（Pro AR）</summary><pre>常量：Pro AR 块 16（S ≤ 1），K = 7168 = 112 个 K64 步；激活环 2 组 × 每组 4 个 K64 步；权重提前 5 个 K64 步；一块 = 6 个计算 WG（通道组 n = 0 … 5，每个 64 通道）；落地行 400 B（384 B FP8 + 16 B 行 scale）；8 张卡的落地区 ◀ⒶⒼⒽ
计算 WG（排序块 b、通道组 n）
  系统级发读本块的到达计数（本代起点） ◀Ⓖ
  每个 wave 把整套小表写进 LDS
  读块头：总行数、本块 expert、各 M16 块的排序行号（每 lane 一个）→ 等 → 有效 M16 块数 S（S = 0 退出；每种 S 一份代码）
  → [本块 expert = E] 换 shared 的计算体：同一循环，权重读预排的 FP8（几个 shared 块时同 routed 非临时读，否则经 cache），不读指数差、不查表、不解码
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  发读第 0、1 组激活 | 发读 W(0 … 4)（gate、up 交替；每 4 个 K128 步多一个指数差字）→ 等第 0 组 → 写进环的前一半 → b
  for k = 0 … 111（K64 步；全展开，每步一个调度区） ◀Ⓗ
    [k % 4 = 0] 发读第 k/4 + 2 组激活 | [k + 5 ≤ 末步] 发读 W(k+5) ◀Ⓐ
    → 从环读 A(k)：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B（每组 4 步、一次读覆盖 4 步） ◀Ⓐ
    → [k 偶] 等这个 K128 步的 gate、up → 两个 key 各取一次小表
    → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这个 K128 步的第 2(k%2)、2(k%2)+1 条，两条链）
    → [k % 4 = 3] 等第 k/4 + 1 组 → 写进环的另一半（上一组读过的那半）→ b ◀Ⓐ
  发读 xs（每个 M16 块一个 token）与本 wave 16 个通道的 gate / up 通道因子 → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up（不写 f32）
  → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → wave s 对 M16 块 s 的 16 行原子 max 进本块的本代半区 → 等写完 → b ◀Ⓖ
     → wave 0 到达一次（通道组 0 加 11、其余加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读整行最大 ◀ⒼⒽ
  → 行 scale = amax / 240（0 取 1）、商同 row_quant_fp8 → [n = 0] wave 0 每行一个 lane 把行 scale 写成 16 B ◀Ⓖ
  → FP8 经 LDS 拼成每行 64 B（本 WG 的 64 个通道）→ 写穿进本卡与其余 7 张卡落地区的 [奇偶, 本卡片, 路由行] ◀ⒼⒽ
  → [n = 0] 清下一代的半区 ◀Ⓖ</pre></details><details><summary>完整流程 · Pro AR（块 64） · 主路径 + Ⓑ 块 64 + Ⓖ AR + Ⓗ 常量（Pro AR）</summary><pre>常量：Pro AR 块 64（S ≤ 4），K = 7168 = 112 个 K64 步；激活环 2 组 × 每组 2 个 K64 步；权重提前 5 个 K64 步；一块 = 6 个计算 WG（通道组 n = 0 … 5，每个 64 通道）；落地行 400 B（384 B FP8 + 16 B 行 scale）；8 张卡的落地区 ◀ⒷⒼⒽ
计算 WG（排序块 b、通道组 n）
  系统级发读本块的到达计数（本代起点） ◀Ⓖ
  不建小表（每个 K128 步现算） ◀Ⓑ
  读块头：总行数、本块 expert、各 M16 块的排序行号（每 lane 一个）→ 等 → 有效 M16 块数 S（S = 0 退出；每种 S 一份代码）
  → [本块 expert = E] 换 shared 的计算体：同一循环，权重读预排的 FP8（几个 shared 块时同 routed 非临时读，否则经 cache），不读指数差、不查表、不解码
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  发读第 0、1 组激活 | 发读 W(0 … 4)（gate、up 交替；每 4 个 K128 步多一个指数差字）→ 等第 0 组 → 写进环的前一半 → b
  for k = 0 … 111（K64 步；全展开，每步一个调度区） ◀Ⓗ
    [k 偶] 发读第 k/2 + 2 组激活 | [k + 5 ≤ 末步] 发读 W(k+5)
    → 从环读 A(k)：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B
    → [k 偶] 等这个 K128 步的 gate、up → 两个 key 各现算一张小表 ◀Ⓑ
    → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这个 K128 步的第 2(k%2)、2(k%2)+1 条，两条链）
    [S = 4] 解码提前一步：第 k 步的 16 条 MFMA 用上一步解好的 W(k)，每条 MFMA 后插 3 条 VALU 解 W(k+1)；MFMA 按 M16 块在外排（每块的 A 用完即可释放） ◀Ⓑ
    → [k 奇] 等第 k/2 + 1 组 → 写进环的另一半（上一组读过的那半）→ b
  发读 xs（每个 M16 块一个 token）与本 wave 16 个通道的 gate / up 通道因子 → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up（不写 f32）
  → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → wave s 对 M16 块 s 的 16 行原子 max 进本块的本代半区 → 等写完 → b ◀Ⓖ
     → wave 0 到达一次（通道组 0 加 11、其余加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读整行最大 ◀ⒼⒽ
  → 行 scale = amax / 240（0 取 1）、商同 row_quant_fp8 → [n = 0] wave 0 每行一个 lane 把行 scale 写成 16 B ◀Ⓖ
  → FP8 经 LDS 拼成每行 64 B（本 WG 的 64 个通道）→ 写穿进本卡与其余 7 张卡落地区的 [奇偶, 本卡片, 路由行] ◀ⒼⒽ
  → [n = 0] 清下一代的半区 ◀Ⓖ</pre></details></td></tr>
</tbody>
</table>

  - grid = (`I`/64, 排序块上界 + 前置行)：x 维 = 64 个通道一组（Pro DP 块 64：(`I`/128, …)，每个 WG 一个 1×128 组），y 维 = 排序块（按上界发、空块一进来就退出）；DP 的前置行里按行数 WG 号，小于推送 WG 数（块 64 时 8 个，否则 0）的是推送 WG，等于它的是发包 WG，其余直接退出；AR 没有前置行。routed 块按 XCD 分组发射（1.4：Flash、MTP 与 Pro DP 从 `M` > 256 起 4 块一组，MTP AR 86 起；Pro AR 全程，块 16 / 64 4 块一组、块 32 2 块一组），grid 的 routed 块补到 8 × 组块数的整轮（补的块是空块）。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Flash DP `M_r` 256（块 32，M 1024；XCD 分组） | (9, 608 + 1) | 5481 | 18.0 | 约 3.6 轮 |
  | Pro DP `M_r` 8（块 16，M 64） | (6, 388 + 1) | 2334 | 7.7 | 约 1.3 轮 |
  | Pro DP `M_r` 256（块 64 + 入口并进，M 2048） | (3, 608 + 3) | 1833 | 6.0 | 约 3.0 轮 |

  - 每块的 WG：`I` 带尾组（Flash、MTP）时 `I`/64 = 9 个 4 wave 的 WG，WG 2k、2k+1 合 1×128 组 k，WG 8 是 64 宽的尾组、只用本 WG 的行最大；没有尾组（Pro）时块 16 / 32 同样两两成对（6 个），DP 的块 64 每个 1×128 组一个 8 wave 的 WG（3 个），组最大在 WG 内合；AR 按行量化，同块全部 WG（Flash / MTP 9 个、Pro 6 个）合一行的最大。
- **数据放置**：权重直读寄存器、不经 LDS，提前 5 个 K64 步（偶数步发一个 K128 步的 gate 行、奇数步发同块的 up 行）；激活放 LDS 环（两组，每组 2 个 K64 步，块 16 为 4 个），全 WG 读一次经 LDS 共享；指数差字每 4 个 K128 步一个（gate、up 各一）；权重非临时读；收尾量化时激活环已空，借它经 LDS 合本 WG 的行（组）最大、AR 另拼每行 64 B 的 FP8；同块各 WG 的行（组）最大经层私有的同步区原子合并（每块 160 字：到达计数 + 两个半区）；落地槽与段计数、落地区在工作区（2.3）。
- **流水线**（下图是 Flash DP `M_r` 256 的一个块 32）：

```text
常量：Flash DP 块 32（S ≤ 2），K = 5120 = 80 个 K64 步；激活环 2 组 × 每组 2 个 K64 步；权重提前 5 个 K64 步；一块 = 9 个计算 WG（通道组 n = 0 … 8，每个 64 通道；组对 k = 通道组 2k、2k+1，通道组 8 是尾组）；落地行距 624 B；段 = 32 个排序块；3 条 SDMA 队列
发包 WG（前置行里的一个 WG）
  e = epoch + 1；wave w（w = 0 … 2）管到卡 rank + 1 + w 的队列：有界等待队列空闲
  → for 段 c = 0 … 段数 − 1：写 [POLL 段计数 = 9 × 段内块数（非末段每 256 × 16 个引擎周期轮询一次）→ COPY 本卡槽里这段的紧凑行 → 对端槽 → FENCE 对端段旗 = e]
  → 提交 → b → 线程 0 存回 e；退出
计算 WG（排序块 b、通道组 n）
  系统级发读组对 ⌊n/2⌋ 的到达计数（本代起点）
  每个 wave 把整套小表写进 LDS
  读块头：总行数、本块 expert、各 M16 块的排序行号（每 lane 一个）→ 等 → 有效 M16 块数 S（S = 0 退出；每种 S 一份代码）
  → [本块 expert = E] 换 shared 的计算体：同一循环，权重读预排的 FP8（几个 shared 块时同 routed 非临时读，否则经 cache），不读指数差、不查表、不解码
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  发读第 0、1 组激活 | 发读 W(0 … 4)（gate、up 交替；每 4 个 K128 步多一个指数差字）→ 等第 0 组 → 写进环的前一半 → b
  for k = 0 … 79（K64 步；全展开，每步一个调度区）
    [k 偶] 发读第 k/2 + 2 组激活 | [k + 5 ≤ 末步] 发读 W(k+5)
    → 从环读 A(k)：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B
    → [k 偶] 等这个 K128 步的 gate、up → 两个 key 各取一次小表
    → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这个 K128 步的第 2(k%2)、2(k%2)+1 条，两条链）
    → [k 奇] 等第 k/2 + 1 组 → 写进环的另一半（上一组读过的那半）→ b
  发读 xs（每个 M16 块一个 token）与本 wave 16 个通道的 gate / up 通道因子 → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up（不写 f32）
  → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → [n ≤ 7] wave s 对 M16 块 s 的 16 行原子 max 进组对 ⌊n/2⌋ 的本代半区 → 等写完 → b
     → wave 0 到达一次（2k 加 15、2k+1 加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读组最大
  → 组 scale = 组 amax / 240（0 取 1）、商同 row_quant_fp8 → FP8 与组 scale（行内字节 I + 4·⌊n/2⌋）按紧凑行写穿进本卡落地槽
  → [n 偶] 清下一代的半区 → 等写落地 → b → 本块所在段的计数 + 1
```

记号：`→` 必要先后；`|` 穿插；「等 X」= 用前等 X 到达；`b` = WG barrier；`A(k)` / `W(k)` = 第 `k` 个 K64 步的激活 / 权重读；`S` = 本块的有效 M16 块数；`e` = 本次 epoch；POLL / COPY / FENCE = SDMA 包：轮询到期望值 / 拷贝 / 写旗；`[条件]` = 只在条件成立时做。lane `16q + t` 的两条链就是第 4q..4q+3 个通道的 gate、up（排序行 t），收尾不跨 lane 交换。

<details><summary>Ⓐ 块 16 · 每块一个 M16 块（S ≤ 1）：激活环每组 4 个 K64 步、每 lane 一次 16 B 读覆盖 4 步；每块的 WG 与段计数不变</summary>

```diff
~ 「块 32（S ≤ 2）」→「块 16（S ≤ 1）」
~ 「激活环 2 组 × 每组 2 个 K64 步」→「激活环 2 组 × 每组 4 个 K64 步」
~ 「[k 偶] 发读第 k/2 + 2 组激活」→「[k % 4 = 0] 发读第 k/4 + 2 组激活」
~ 「[k 奇] 等第 k/2 + 1 组」→「[k % 4 = 3] 等第 k/4 + 1 组」
~ 「读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B」→「读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B（每组 4 步、一次读覆盖 4 步）」
```

</details>

<details><summary>Ⓑ 块 64 · 每块至多 4 个 M16 块（S ≤ 4）：小表改现算（LDS 压到 16 KiB）；S = 4 时解码提前一步，MFMA 按 M16 块在外排</summary>

```diff
~ 「块 32（S ≤ 2）」→「块 64（S ≤ 4）」
~ 「每个 wave 把整套小表写进 LDS」→「不建小表（每个 K128 步现算）」
~ 「两个 key 各取一次小表」→「两个 key 各现算一张小表」
  …
      → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这个 K128 步的第 2(k%2)、2(k%2)+1 条，两条链）
+     [S = 4] 解码提前一步：第 k 步的 16 条 MFMA 用上一步解好的 W(k)，每条 MFMA 后插 3 条 VALU 解 W(k+1)；MFMA 按 M16 块在外排（每块的 A 用完即可释放）
```

</details>

<details><summary>Ⓒ 入口并进 · DP 块 64 的批（入口只发每行首 1 KiB，3.1 A Ⓐ）：前置行多 8 个推送 WG（编号最小），把本卡行其余行段推进各卡收件箱、置行段旗；计算 WG 每个行段第一次读激活前等它的旗，激活都用系统级读</summary>

```diff
+ 推送 WG（前置行里编号最小的 8 个）
+   读本次 epoch（入口存回的）与各卡收件箱、旗的地址
+   → for 行段 c = 1 … 4：本 WG 管的本卡行（每 wave 每轮 2 行）读本卡收件箱的第 c 个行段 → 等 → 写穿其余 3 张卡收件箱的同一位置
+     → 等写落地 → b → 线程 0 在其余 3 张卡置行段旗 S[c][本卡][本 WG] = epoch；推完退出
  发包 WG（前置行里的一个 WG）
  …
    读块头：总行数、本块 expert、各 M16 块的排序行号（每 lane 一个）→ 等 → 有效 M16 块数 S（S = 0 退出；每种 S 一份代码）
+   → 系统级读第 1 个行段的旗（lane = 来源卡 × 8 + 推送 WG）
  …
    for k = 0 … 79（K64 步；全展开，每步一个调度区）
+     [k 是行段 c ≥ 1 的首步] 预读的第 c 个行段旗没齐就有界等待 → [c ≤ 3] 预读第 c+1 个行段旗
~ 「（K64 步；全展开，每步一个调度区）」→「（K64 步；全展开，每步一个调度区；激活都用系统级读）」
```

</details>

<details><summary>Ⓓ 8 wave 块 64 · Pro DP 的块 64（I 无尾组）：一个 WG 管一个 1×128 组（8 个 wave 各管 16 个 gate + 16 个 up 通道），组最大在 WG 内经 LDS 合，不跨 WG 同步；每块 3 个 WG，段计数按它数；推送 WG 推 6 个行段给 7 张卡</summary>

```diff
~ 「一块 = 9 个计算 WG（通道组 n = 0 … 8，每个 64 通道；组对 k = 通道组 2k、2k+1，通道组 8 是尾组）」→「一块 = 3 个计算 WG（组 n = 0 … 2，每个一个 1×128 组 = 128 个通道，8 个 wave）」
~ 「POLL 段计数 = 9 × 段内块数」→「POLL 段计数 = 3 × 段内块数」
~ 「其余 3 张卡」→「其余 7 张卡」
~ 「for 行段 c = 1 … 4」→「for 行段 c = 1 … 6」
~ 「[c ≤ 3] 预读」→「[c ≤ 5] 预读」
  …
-   系统级发读组对 ⌊n/2⌋ 的到达计数（本代起点）
  …
-   → b → 经 LDS 合成本 WG 64 个通道的
-   → [n ≤ 7] wave s 对 M16 块 s 的 16 行原子 max 进组对 ⌊n/2⌋ 的本代半区 → 等写完 → b
-      → wave 0 到达一次（2k 加 15、2k+1 加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读组最大
+   → b → 经 LDS 合成本 WG 128 个通道的组最大 → b
~ 「（行内字节 I + 4·⌊n/2⌋）」→「（行内字节 I + 4·n）」
  …
-   → [n 偶] 清下一代的半区 → 等写落地 → b → 本块所在段的计数 + 1
+   → 等写落地 → b → 本块所在段的计数 + 1
```

</details>

<details><summary>Ⓔ 常量 · Pro DP（8 卡）：K = 7168 = 112 个 K64 步；7 条 SDMA 队列（发包 WG 的 wave 0–2 各 2 条、wave 3 1 条）；落地行距 400 B</summary>

```diff
~ 「Flash DP」→「Pro DP」
~ 「K = 5120 = 80 个 K64 步」→「K = 7168 = 112 个 K64 步」
~ 「for k = 0 … 79」→「for k = 0 … 111」
~ 「落地行距 624 B」→「落地行距 400 B」
~ 「3 条 SDMA 队列」→「7 条 SDMA 队列」
~ 「wave w（w = 0 … 2）管到卡 rank + 1 + w 的队列」→「wave w（w = 0 … 3）管到卡 rank + 1 + w、rank + 5 + w 的队列（wave 3 只管 1 条）」
```

</details>

<details><summary>Ⓕ Pro 的块 16 / 32 · I 384 = 3 个整组：每块 6 个 WG、都成对（没有尾组 WG），段计数按 6 个数</summary>

```diff
~ 「9 个计算 WG（通道组 n = 0 … 8，每个 64 通道；组对 k = 通道组 2k、2k+1，通道组 8 是尾组）」→「6 个计算 WG（通道组 n = 0 … 5，每个 64 通道；组对 k = 通道组 2k、2k+1，没有尾组）」
~ 「POLL 段计数 = 9 × 段内块数」→「POLL 段计数 = 6 × 段内块数」
~ 「[n ≤ 7] 」→「」
```

</details>

<details><summary>Ⓖ AR · 三种层的 AR stream 档（标签 a8w4_gateup_stream_h_ar_…）：没有前置行、不发包、不计段；按行量化（同块全部 WG 经同步区合每行的最大），行 scale 由 WG 0 写成 16 B，FP8 经 LDS 拼成每行 64 B，写穿进本卡与其余各卡落地区的 [本次奇偶, 本卡片, 路由行]</summary>

```diff
~ 「Flash DP」→「Flash AR」
~ 「；组对 k = 通道组 2k、2k+1，通道组 8 是尾组」→「」
~ 「落地行距 624 B；段 = 32 个排序块；3 条 SDMA 队列」→「落地行 592 B（576 B FP8 + 16 B 行 scale）；4 张卡的落地区」
- 发包 WG（前置行里的一个 WG）
-   e = epoch + 1；wave w（w = 0 … 2）管到卡 rank + 1 + w 的队列：有界等待队列空闲
-   → for 段 c = 0 … 段数 − 1：写 [POLL 段计数 = 9 × 段内块数（非末段每 256 × 16 个引擎周期轮询一次）→ COPY 本卡槽里这段的紧凑行 → 对端槽 → FENCE 对端段旗 = e]
-   → 提交 → b → 线程 0 存回 e；退出
  计算 WG（排序块 b、通道组 n）
-   系统级发读组对 ⌊n/2⌋ 的到达计数（本代起点）
+   系统级发读本块的到达计数（本代起点）
  …
-   → [n ≤ 7] wave s 对 M16 块 s 的 16 行原子 max 进组对 ⌊n/2⌋ 的本代半区 → 等写完 → b
-      → wave 0 到达一次（2k 加 15、2k+1 加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读组最大
-   → 组 scale = 组 amax / 240（0 取 1）、商同 row_quant_fp8 → FP8 与组 scale（行内字节 I + 4·⌊n/2⌋）按紧凑行写穿进本卡落地槽
-   → [n 偶] 清下一代的半区 → 等写落地 → b → 本块所在段的计数 + 1
+   → wave s 对 M16 块 s 的 16 行原子 max 进本块的本代半区 → 等写完 → b
+      → wave 0 到达一次（通道组 0 加 8、其余加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读整行最大
+   → 行 scale = amax / 240（0 取 1）、商同 row_quant_fp8 → [n = 0] wave 0 每行一个 lane 把行 scale 写成 16 B
+   → FP8 经 LDS 拼成每行 64 B（本 WG 的 64 个通道）→ 写穿进本卡与其余 3 张卡落地区的 [奇偶, 本卡片, 路由行]
+   → [n = 0] 清下一代的半区
```

</details>

<details><summary>Ⓗ 常量（Pro AR） · Pro 的 AR stream 档（叠在 Ⓖ 上）：K = 7168 = 112 个 K64 步；每块 6 个 WG（I 384，没有尾组），首个 WG 到达补 11；落地行 400 B，写本卡与其余 7 张卡</summary>

```diff
~ 「Flash AR」→「Pro AR」
~ 「K = 5120 = 80 个 K64 步」→「K = 7168 = 112 个 K64 步」
~ 「for k = 0 … 79」→「for k = 0 … 111」
~ 「一块 = 9 个计算 WG（通道组 n = 0 … 8，每个 64 通道）」→「一块 = 6 个计算 WG（通道组 n = 0 … 5，每个 64 通道）」
~ 「落地行 592 B（576 B FP8 + 16 B 行 scale）；4 张卡的落地区」→「落地行 400 B（384 B FP8 + 16 B 行 scale）；8 张卡的落地区」
~ 「通道组 0 加 8、其余加 1」→「通道组 0 加 11、其余加 1」
~ 「其余 3 张卡」→「其余 7 张卡」
```

</details>

- **关键设计**：权重不经 LDS、每个 wave 直读且只读一遍，激活全 WG 读一次经 LDS 共享：stream 档在 Flash 形状 R24 时对 prefill 1.03×（TP 排法上测）；权重非临时读（读一次就不再用）：Gate/Up 快 10–24%。收尾自己量化，`mid` 不写 f32、不发 ③：省掉每 token 7 行 f32 的写出与读回（功耗墙下的能量），能量 `M_r` 128 / 256 / 512 少 1.4 / 2.8 / 2.0%；把发包并进来省掉一次 launch：Flash DP `M_r` 8–256 整层 1.025–1.042×（mf 复核，对原冻结基线 `31745ad754`：发包单独一次 launch 的旧版）；块 64 的批把入口的行汇集挑进来（Ⓒ）：行边算边到，入口里整行传输的时间只剩首个行段，整层快 2.3–3.9%。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

主循环（序言、K64 步循环、收尾的通道因子与激活）与 TP 排法 stream 档的 Gate/Up 是同一份，下面前 7 条是在那上面测的：

- **提前 5 步**：在编译产物上轮流跑 3–6 步（2 轮，7 个 stream case），5 是唯一没有一处慢 ≥ 1% 的取值；6 步多 0–6 个寄存器、掉一档占用的形状慢 1.9–4.6%；块 16 每次搬 4 步激活，提前量不能小于 4。up 行比 gate 晚一步发，up 的实际提前量只有 4 步：试过提前 6 步，同窗 30 例没有差别，块 32 多 6 个寄存器，保留 5 步。
- 激活读排在权重读前：读计数按发出顺序数，等激活时不必连带等后面的权重。
- **每组一次 b**（组末），同时保护两件事：组末写进环另一半的激活在下一组读之前落地；本组对环这一半的读在这一半被重写之前完成。每个 K64 步自成一个调度区：读、写环与 b 都留在本步，编译器不能跨步挪动（单独的收益依据未记录）。
- 块 64 的激活每次搬两个 K64 步：一行 128 B 正好一条 cache line；只搬半条时请求堵在访存队列里、挡住后面的权重读。块 64 的小表改现算：LDS 恰好 16 KiB，每 CU 4 个 WG 而不是 3 个：1.03–1.14×；MFMA 按 M16 块在外排：按原顺序 130 个寄存器（每 SIMD 3 个 wave），改后 4 个 wave。
- **提前解码**（S = 4）：每步 16 条 MFMA 盖得住两行 36 条解码 VALU，VALU 与 MFMA 同发的比例 46% → 70%；S 少时解码 VALU 是瓶颈，各步自己解（提前解码多占 8 个寄存器）。
- 16 B 布局对 8 B 布局（同窗 3 轮，kernel 耗时）：15 例 0.99–1.01×；块 16 / 32 在 3.7–4.35 TB/s（峰值 70–82%），块 64 在 3.45 TB/s（65%）：读已接近可达，解码与取表省下的指令换不来时间。LDS：激活环每槽是一个 K64 步，按 [M16 块][16 行][64 B] 排，行 t 的第 c 个 16 B 块放在 c ^ ((t >> 1) & 3)，读写两侧同一个换位（换位理由依据未记录）；一个 K128 步占槽 2kc 与 2kc + 1，两槽必须落在同一个 barrier 区间，所以 SYNC 取偶数。
- shared 块（expert `E`）的权重是预排好的 FP8（每个 lane 的 16 B 就是解码后的操作数，3.6 B），同一循环里换一份计算体，不读指数差、不解码。
- **一行分在几个 WG 里**：一行的 576 列（Flash）分在同块 9 个 WG 里：各 WG 先把本组的行（组）最大原子 max 进同步区，等同块的成员都到再量化自己的列；没有选「最后到的 WG 读回整块再量化」：那要写 f32，省不掉写。也试过一个 WG 覆盖全部 `I`、经 LDS 汇总整行最大值（TP 排法上的原型）：寄存器 218–236 个、每 SIMD 2 个 wave，`H ≥ 4096` 时普通版 + 单独行量化反而快（1.25×）。DP 按组只要组对两个 WG 同步、尾组 WG 不同步：逐 kernel 对按行的版本 1.000–1.018×。
- **行最大的语义**同 `row_quant_fp8` 的 maxnum 链（NaN 输给任何数，全 NaN 才是 NaN）：每 lane 先对自己的 4 个值做 maxnum，再编码成无符号字（全 NaN 为 0，否则 |x| 的位模式 + 1），lane 间、wave 间与原子都按无符号 max 合并（与顺序无关）。直接比 |x| 位模式（NaN 压过 inf）在含 NaN 的行上与 ③ 不同，用例的 3e38 行就是这样抓到的。
- **同步区**：每块 160 字，跨调用沿用（层里第一次用时清零、按倍数增长且旧的保留：捕获的 graph 记住的是地址）；到达计数独占一个 128 B 行，之后是两个 64 字的行最大半区。每代 G 个 WG 各到达一次、一代正好加 16（首个 WG 补 17 − G），主循环前读到的计数 & ~15 就是本代起点，第 4 位是本代用的半区，首个 WG 在收尾最后清下一代的半区。所以不需要离开计数，也不需要最后一个 WG 清零。试过每个 wave 各到达、各离开（每块 9·S + 36 次系统级原子，计数字按块连续存放）：Gate/Up 慢到 0.62–0.76×（同一行上的原子与轮询排队）；现在的做法只多 3–7 µs。原子用设备级 max（实测越过 L2、在内存侧执行）；系统级 max 会被展开成 CAS 循环，不用。
- 同步区两套分开存：DP 按（排序块数 × 组数）各一份 160 字（组对合并用，块 64 也传），AR 按排序块各一份。
- **排序块上界**（grid 的 y 维）：M·槽列 ≤ `E` 时只发 M·槽列 个排序块（每条路由至多落在一个非空块里），否则发排序缓冲的块容量；开 XCD 分组时再补到整轮。Down H 同。
- **发读的顺序与提前量**：每个 K64 步先发激活读、再发权重读（读计数按发出顺序归还，等激活时不连带等后发的权重）；入口并进时序言反过来先发权重（权重不等旗，激活要先等行段旗）；shared 块每步读的字节是 routed 的两倍，权重只提前 2 个 K64 步（routed 5 步），在途字节相当。
- **AR 的对端表 ptab**：每个对端一个 int64（按 int32 传），第 k 项是卡 rank + 1 + k 上本卡那一槽的地址；字数 = 4·⌈2(`W` − 1)/4⌉，补到整条标量读；本次的奇偶位置再加 qpar × ppar[0] 字节。
- **前进性**：WG 只等同块的其它 WG，它们发射号相邻（XCD 分组时同一 XCD 上相邻），按发射号派发，最早未完成的块的成员都已上 CU，不会互等。shared 块按组号先排（`_xcd_shared`）时同块成员散在整段 shared 区，要整段同时驻留（Flash AR 子批 2816 行：44 块 × 9 = 396 个 WG，304 CU 装得下）；MI308X（80 CU，块 64 约 320 个）装不下，Flash 子批 2731 行死锁到超时，所以那里不重排 shared 块（`SXCD=False`）。
- **块 64 带尾组用 4 wave、组对合并**（Flash、MTP）：8 wave 一个 1×128 组的版本在有尾组时尾组 WG 要算两份（每块 40 对 36 wave，+11%），Flash Gate/Up 慢 4%（`M_r` 401 440 对 423 µs）；4 wave 版 `M_r` 401 / 512 / 864 / 1024 / 1120 整层快 0.7 / 0.6 / 1.2 / 0.9 / 1.2%。Pro DP 无尾组用 8 wave 版：组最大在 WG 内合，Gate/Up 774 → 720 µs（`M_r` 512：组对自旋 9–10% + x 段自旋 17.6% → 1%），整层 `M_r` 256 / 512 快约 3%。Pro AR 按行量化，同块 6 个 WG 都要合一行，仍用 4 wave 版。
- **发包并进与轮询间隔**：发包 WG 的 SDMA POLL 会拖慢同时在跑的计算 WG 的权重流，非末段的轮询间隔因此放到 256 × 16 个引擎周期（3.5 B 折叠）；Pro 对单独一次 launch 的发包，`M_r` 4 / 8 / 16 快 3.3 / 2 / 1.5%。
- **入口并进（Ⓒ）**：入口里本卡行的远端写独占一截时间（Flash `M_r` 704：整行 96 µs，不传行 42），挑进 Gate/Up 就与 GEMM 重叠。推得越猛越慢（`M_r` 704）：16 个推送 WG、每 wave 12 / 8 / 4 行在途 1.003 / 1.011 / 1.020–1.027×，8 个、每 wave 2 行 1.035–1.041×；4 个 WG 追不上计算（0.987×）：远端写挤占同 CU 上计算 WG 的访存。入口先发几个行段：0 个比 1 个慢约 0.6%，2 / 3 个更慢。激活用系统级读（远端写进来的行不能在 L2 里留旧值），与普通读同窗无差别。块 32 不开：`M_r` 256 1.024–1.027×、128 1.009–1.014×，小批慢 0.8–1.4%。
- **AR 的落地**：行 scale 由 WG 0 的 wave 0 每行一个 lane 写成 16 B（后 12 B 为 0），FP8 经 LDS 拼成每行 64 B 再写：一次写本卡与其余各卡（Flash / MTP 3 张、Pro 7 张），不发旗、不计段；Pro AR 每行 400 B × 8 张卡，M256 每卡远端写约 5 MB，压在 Gate/Up 下（设计估算）。按 Spec 推广到 8 卡不改 Flash 配置上编出的 ISA。
- 编译：块 64 + 入口并进 Flash / MTP 128 个 VGPR（scratch 24 B），Pro 8 wave 版 123 个（scratch 20 B）；AR 块 16 / 32 / 64 三种层都是 76 / 88 / 128 个（块 64 scratch 12 B）；全表见第 4 节。

</details>

#### C. prefill 大行 tile 版

- **用在哪**：DP prefill 档的 ②（Flash `M_r` ≥ 1121、MTP ≥ 961、Pro ≥ 577，[3.5 A](#a-prefill-的全收集与推送)），标签 `a8w4_gateup_lm128_rs_g128`；收尾按 1×128 组量化（③ 并进 ②）。
- **输入 → 输出**：收件箱里各卡的 `xq`（按项等它要的行）、确定性排序 → 本卡 `I` 切片的 1×128 组量化 `mid` 写进本卡落地槽（64 行一块：64 × `I` B FP8，再接 [组数][64] f32 组 scale，组内行 R 的 scale 在第 2·(R mod 32) + ⌊R/32⌋ 个：R 与 R + 32 相邻，Down 一次 8 B 读到一个 lane 的两行）；每项给它覆盖的每块所在段计数 +1（每块共加组数次）。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>Flash</td><td><code>M_r</code> ≥ 1121</td><td>1，常驻 304 个 WG（寄存器）</td><td>253 → 2</td><td>40.1 KiB</td><td>一项 = 一个 tile（同 expert 相邻 ≤ 2 个排序块，128 行）× 一个 128 组（128 gate + 128 up 通道），K 每步 128</td><td>8（两组各 4）</td><td>2 → 2</td><td>1×8</td><td>本项 128 行 × (16 gate + 16 up)；尾组（组 4）只有 64 个通道，wave 4–7 不算</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash DP（M_r ≥ 1121） · 主路径</summary><pre>常量：K = 5120 → 40 个 K 块；每 K 块 2 个阶段（包 p = 0, 1）= 每项 80 个阶段；头 8 个 K 块、尾 6 个 K 块展开，中间 26 个是一个循环（一轮 2 个 K 块）；8 个 XCD 队列
序言（每个 WG，512 线程）
  读排序行数 → 每线程 8 个排序块：与前后块比 expert → 各 expert 的首 / 末块进 LDS → b
  → 各 expert 的 tile 数 ⌈块数/2⌉：wave 内前缀和 + 各 wave 总数（LDS）→ 各 expert 之前的 tile 数 → b
  → 需求表读进 LDS（读进时转置成 [e][来源卡]）、已见计数置 −1 → b
  → 线程 0：取本 XCD 队列的第一张票（空了去别的队列）→ LDS → b → 查 expert（两次 ballot）→ 按项等 x → b → tile 的首块、块数
  → 第一项：expert、各行 token → x 前 3 包、W 第 0、1 块 → 解码 W 第 0 块
for 每一项，直到取不到票（两组错开一个 b：一组的内存部分对着另一组的计算部分）
  第一包写进 LDS 环 → b → [组 1] b
  for 阶段 s = 0 … 79（K 块 k = ⌊s/2⌋，包 p = s % 2）
    内存部分（优先级 0，不做 VALU 计算）
      x 包 s+1 写环 → 读本阶段的包 → 发 x 包 s+3（先于 W：读按序完成）
      → [p = 0] 发 W 第 k+2 块（过了末块：下一项的）
      → [s = 1 … 8] 上一项 16 行块 s−1 的 |最大|：跨 lane 交换 → LDS；[s = 2 … 9] 读块 s−2 的 8 个 wave 部分最大
      → [s = 14] 线程 0–1：上一项的每块给所在段计数 +1
      → [s = 68] 线程 0：本队列取下一张票；[s = 71] 票过了队尾：按 XCD 序去别的队列偷
      → [s = 72] 各 wave 读票、查 expert → 按项等 x：wave 0 比各来源卡的已见计数与这个 expert 的需求，不够才系统级有界等待那几张卡的 x 旗到够、记回已见计数
      → [s = 73] expert、各行 token；[s = 74] 行表（token → 收件箱的行）、W 描述符；[s = 75] x 偏移
      → [s ≥ 76] 本项收尾表：各行 token → xs，通道因子 → LDS
      → 等 LDS → b
    计算部分（优先级 3）：32 条 MFMA（4 个 M16 块 × gate / up × 4 个 K 子步），VALU 按条数摊在 MFMA 之间：
      解码 W 第 k+1 块（p = 0 gate 半、p = 1 up 半）
      [s = 0 … 7] 上一项 16 行块 s：acc × 通道因子 × xs →（限幅）→ SiLU·up → bf16 → 本 wave 16 列的 |最大|
      [s = 2 … 9] 上一项 16 行块 s−2：amax → scale、min(1/scale, 2^126) → FP8 写落地槽；wave 0 写组 scale
      → b
  [组 0] b（两组对齐）
收尾（最后一项）：每包相位 1（SwiGLU、|最大|）→ b → 相位 2（amax、FP8、scale）；等写落地 → b → 计数
→ 线程 0：取完票的 WG 数 +1；最后一个把各队列计数与该数清零</pre></details></td></tr>
<tr><td>MTP</td><td><code>M_r</code> ≥ 961</td><td>同上</td><td>253 → 2</td><td>36.1 KiB</td><td>同上</td><td>8</td><td>2 → 2</td><td>1×8</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · MTP DP（M_r ≥ 961） · 主路径 + Ⓑ 常量</summary><pre>常量：K = 5120 → 40 个 K 块；每 K 块 2 个阶段（包 p = 0, 1）= 每项 80 个阶段；头 8 个 K 块、尾 6 个 K 块展开，中间 26 个是一个循环（一轮 2 个 K 块）；4 个 XCD 队列 ◀Ⓑ
序言（每个 WG，512 线程）
  读排序行数 → 每线程 8 个排序块：与前后块比 expert → 各 expert 的首 / 末块进 LDS → b
  → 各 expert 的 tile 数 ⌈块数/2⌉：wave 内前缀和 + 各 wave 总数（LDS）→ 各 expert 之前的 tile 数 → b
  → 需求表读进 LDS（读进时转置成 [e][来源卡]）、已见计数置 −1 → b
  → 线程 0：取本 XCD 队列的第一张票（空了去别的队列）→ LDS → b → 查 expert（两次 ballot）→ 按项等 x → b → tile 的首块、块数
  → 第一项：expert、各行 token → x 前 3 包、W 第 0、1 块 → 解码 W 第 0 块
for 每一项，直到取不到票（两组错开一个 b：一组的内存部分对着另一组的计算部分）
  第一包写进 LDS 环 → b → [组 1] b
  for 阶段 s = 0 … 79（K 块 k = ⌊s/2⌋，包 p = s % 2）
    内存部分（优先级 0，不做 VALU 计算）
      x 包 s+1 写环 → 读本阶段的包 → 发 x 包 s+3（先于 W：读按序完成）
      → [p = 0] 发 W 第 k+2 块（过了末块：下一项的）
      → [s = 1 … 8] 上一项 16 行块 s−1 的 |最大|：跨 lane 交换 → LDS；[s = 2 … 9] 读块 s−2 的 8 个 wave 部分最大
      → [s = 14] 线程 0–1：上一项的每块给所在段计数 +1
      → [s = 68] 线程 0：本队列取下一张票；[s = 71] 票过了队尾：按 XCD 序去别的队列偷
      → [s = 72] 各 wave 读票、查 expert → 按项等 x：wave 0 比各来源卡的已见计数与这个 expert 的需求，不够才系统级有界等待那几张卡的 x 旗到够、记回已见计数
      → [s = 73] expert、各行 token；[s = 74] 行表（token → 收件箱的行）、W 描述符；[s = 75] x 偏移
      → [s ≥ 76] 本项收尾表：各行 token → xs，通道因子 → LDS
      → 等 LDS → b
    计算部分（优先级 3）：32 条 MFMA（4 个 M16 块 × gate / up × 4 个 K 子步），VALU 按条数摊在 MFMA 之间：
      解码 W 第 k+1 块（p = 0 gate 半、p = 1 up 半）
      [s = 0 … 7] 上一项 16 行块 s：acc × 通道因子 × xs →（限幅）→ SiLU·up → bf16 → 本 wave 16 列的 |最大|
      [s = 2 … 9] 上一项 16 行块 s−2：amax → scale、min(1/scale, 2^126) → FP8 写落地槽；wave 0 写组 scale
      → b
  [组 0] b（两组对齐）
收尾（最后一项）：每包相位 1（SwiGLU、|最大|）→ b → 相位 2（amax、FP8、scale）；等写落地 → b → 计数
→ 线程 0：取完票的 WG 数 +1；最后一个把各队列计数与该数清零</pre></details></td></tr>
<tr><td>Pro</td><td><code>M_r</code> ≥ 577</td><td>同上</td><td>253 → 2</td><td>46.1 KiB</td><td>同上；3 个整组，没有尾组</td><td>8</td><td>2 → 2</td><td>1×8</td><td>本项 128 行 × (16 gate + 16 up)</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro DP（M_r ≥ 577） · 主路径 + Ⓐ 常量</summary><pre>常量：K = 7168 → 56 个 K 块；每 K 块 2 个阶段（包 p = 0, 1）= 每项 112 个阶段；头 8 个 K 块、尾 6 个 K 块展开，中间 42 个是一个循环（一轮 2 个 K 块）；8 个 XCD 队列 ◀Ⓐ
序言（每个 WG，512 线程）
  读排序行数 → 每线程 8 个排序块：与前后块比 expert → 各 expert 的首 / 末块进 LDS → b
  → 各 expert 的 tile 数 ⌈块数/2⌉：wave 内前缀和 + 各 wave 总数（LDS）→ 各 expert 之前的 tile 数 → b
  → 需求表读进 LDS（读进时转置成 [e][来源卡]）、已见计数置 −1 → b
  → 线程 0：取本 XCD 队列的第一张票（空了去别的队列）→ LDS → b → 查 expert（两次 ballot）→ 按项等 x → b → tile 的首块、块数
  → 第一项：expert、各行 token → x 前 3 包、W 第 0、1 块 → 解码 W 第 0 块
for 每一项，直到取不到票（两组错开一个 b：一组的内存部分对着另一组的计算部分）
  第一包写进 LDS 环 → b → [组 1] b
  for 阶段 s = 0 … 111（K 块 k = ⌊s/2⌋，包 p = s % 2） ◀Ⓐ
    内存部分（优先级 0，不做 VALU 计算）
      x 包 s+1 写环 → 读本阶段的包 → 发 x 包 s+3（先于 W：读按序完成）
      → [p = 0] 发 W 第 k+2 块（过了末块：下一项的）
      → [s = 1 … 8] 上一项 16 行块 s−1 的 |最大|：跨 lane 交换 → LDS；[s = 2 … 9] 读块 s−2 的 8 个 wave 部分最大
      → [s = 14] 线程 0–1：上一项的每块给所在段计数 +1
      → [s = 100] 线程 0：本队列取下一张票；[s = 103] 票过了队尾：按 XCD 序去别的队列偷 ◀Ⓐ
      → [s = 104] 各 wave 读票、查 expert → 按项等 x：wave 0 比各来源卡的已见计数与这个 expert 的需求，不够才系统级有界等待那几张卡的 x 旗到够、记回已见计数 ◀Ⓐ
      → [s = 105] expert、各行 token；[s = 106] 行表（token → 收件箱的行）、W 描述符；[s = 107] x 偏移 ◀Ⓐ
      → [s ≥ 108] 本项收尾表：各行 token → xs，通道因子 → LDS ◀Ⓐ
      → 等 LDS → b
    计算部分（优先级 3）：32 条 MFMA（4 个 M16 块 × gate / up × 4 个 K 子步），VALU 按条数摊在 MFMA 之间：
      解码 W 第 k+1 块（p = 0 gate 半、p = 1 up 半）
      [s = 0 … 7] 上一项 16 行块 s：acc × 通道因子 × xs →（限幅）→ SiLU·up → bf16 → 本 wave 16 列的 |最大|
      [s = 2 … 9] 上一项 16 行块 s−2：amax → scale、min(1/scale, 2^126) → FP8 写落地槽；wave 0 写组 scale
      → b
  [组 0] b（两组对齐）
收尾（最后一项）：每包相位 1（SwiGLU、|最大|）→ b → 相位 2（amax、FP8、scale）；等写落地 → b → 计数
→ 线程 0：取完票的 WG 数 +1；最后一个把各队列计数与该数清零</pre></details></td></tr>
</tbody>
</table>

  - grid = 304（每 CU 一个常驻 WG，与 `M` 无关）；项数 = tile 数 × 组数（Flash / MTP 5、Pro 3），tile 数 = 各 expert 的 ⌈排序块数 / 2⌉ 之和；项号 = tile 号 × 组数 + 组号。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Flash `M_r` 8192（约 3250 个排序块、1720 个 tile、8600 项） | 304 | 304 | 1 | 常驻；每个 WG 约 28 项 |
  | Flash `M_r` 4096（约 1720 个排序块、950 个 tile、4750 项） | 304 | 304 | 1 | 常驻；每个 WG 约 16 项 |
  | Pro `M_r` 4096（按均匀路由推算：约 3260 个排序块、1730 个 tile、5190 项） | 304 | 304 | 1 | 常驻；每个 WG 约 17 项 |

  - 项的分配（动态取项）：40 个连续项一块，块 c 进 XCD c % XCD 数的队列（Flash 与 Pro 8 个、MTP 4 个）；WG 先按序取本 XCD 队列的票（原子加），取空了按 XCD 序去别的队列偷；全部 WG 取完后最后一个把计数清零。项仍按排序顺序发出，与全收集的段同序。
- **数据放置**：每个 wave 自读、自解码自己的 16 通道 gate 块与 up 块（16 B 布局），留在寄存器里给 tile 的 2 个 64 行包用；x 按排序行 gather 成 64 行包（每行 128 B），经 16 KiB LDS 环（两包）由 8 个 wave 共用；每项的行 `xs` 与通道因子先进 LDS 收尾表（两套，按项奇偶）；tile 表与按项等 x 的需求表由每个 WG 在序言里自己建（LDS）。
- **流水线**（下图是 Flash；阶段 = 一个 K 块的一个 64 行包）：

```text
常量：K = 5120 → 40 个 K 块；每 K 块 2 个阶段（包 p = 0, 1）= 每项 80 个阶段；头 8 个 K 块、尾 6 个 K 块展开，中间 26 个是一个循环（一轮 2 个 K 块）；8 个 XCD 队列
序言（每个 WG，512 线程）
  读排序行数 → 每线程 8 个排序块：与前后块比 expert → 各 expert 的首 / 末块进 LDS → b
  → 各 expert 的 tile 数 ⌈块数/2⌉：wave 内前缀和 + 各 wave 总数（LDS）→ 各 expert 之前的 tile 数 → b
  → 需求表读进 LDS（读进时转置成 [e][来源卡]）、已见计数置 −1 → b
  → 线程 0：取本 XCD 队列的第一张票（空了去别的队列）→ LDS → b → 查 expert（两次 ballot）→ 按项等 x → b → tile 的首块、块数
  → 第一项：expert、各行 token → x 前 3 包、W 第 0、1 块 → 解码 W 第 0 块
for 每一项，直到取不到票（两组错开一个 b：一组的内存部分对着另一组的计算部分）
  第一包写进 LDS 环 → b → [组 1] b
  for 阶段 s = 0 … 79（K 块 k = ⌊s/2⌋，包 p = s % 2）
    内存部分（优先级 0，不做 VALU 计算）
      x 包 s+1 写环 → 读本阶段的包 → 发 x 包 s+3（先于 W：读按序完成）
      → [p = 0] 发 W 第 k+2 块（过了末块：下一项的）
      → [s = 1 … 8] 上一项 16 行块 s−1 的 |最大|：跨 lane 交换 → LDS；[s = 2 … 9] 读块 s−2 的 8 个 wave 部分最大
      → [s = 14] 线程 0–1：上一项的每块给所在段计数 +1
      → [s = 68] 线程 0：本队列取下一张票；[s = 71] 票过了队尾：按 XCD 序去别的队列偷
      → [s = 72] 各 wave 读票、查 expert → 按项等 x：wave 0 比各来源卡的已见计数与这个 expert 的需求，不够才系统级有界等待那几张卡的 x 旗到够、记回已见计数
      → [s = 73] expert、各行 token；[s = 74] 行表（token → 收件箱的行）、W 描述符；[s = 75] x 偏移
      → [s ≥ 76] 本项收尾表：各行 token → xs，通道因子 → LDS
      → 等 LDS → b
    计算部分（优先级 3）：32 条 MFMA（4 个 M16 块 × gate / up × 4 个 K 子步），VALU 按条数摊在 MFMA 之间：
      解码 W 第 k+1 块（p = 0 gate 半、p = 1 up 半）
      [s = 0 … 7] 上一项 16 行块 s：acc × 通道因子 × xs →（限幅）→ SiLU·up → bf16 → 本 wave 16 列的 |最大|
      [s = 2 … 9] 上一项 16 行块 s−2：amax → scale、min(1/scale, 2^126) → FP8 写落地槽；wave 0 写组 scale
      → b
  [组 0] b（两组对齐）
收尾（最后一项）：每包相位 1（SwiGLU、|最大|）→ b → 相位 2（amax、FP8、scale）；等写落地 → b → 计数
→ 线程 0：取完票的 WG 数 +1；最后一个把各队列计数与该数清零
```

记号：`→` 同一 wave 的先后；`b` = WG barrier；阶段 = 一个 K 块的一个 64 行包（内存部分 + 计算部分）；`s` = 项内的阶段号；包 = 64 个排序行的 x；项 = tile × 一个 128 组；`[s = …]` = 只在这些阶段做。尾组的 wave 4–7（Flash、MTP 的组 4）走不发 MFMA、不解码 W 的同一循环。

<details><summary>Ⓐ 常量 · Pro（H 7168、3 个整组）：K 由 40 个 K 块变 56 个（每项 112 个阶段），取票、查 expert 等几步的阶段号随之后移（离项尾的距离不变）；没有尾组</summary>

```diff
~ 「K = 5120 → 40 个 K 块」→「K = 7168 → 56 个 K 块」
~ 「= 每项 80 个阶段」→「= 每项 112 个阶段」
~ 「中间 26 个是一个循环」→「中间 42 个是一个循环」
~ 「for 阶段 s = 0 … 79」→「for 阶段 s = 0 … 111」
~ 「[s = 68] 线程 0：本队列取下一张票；[s = 71]」→「[s = 100] 线程 0：本队列取下一张票；[s = 103]」
~ 「[s = 72] 各 wave 读票」→「[s = 104] 各 wave 读票」
~ 「[s = 73] expert、各行 token；[s = 74] 行表（token → 收件箱的行）、W 描述符；[s = 75] x 偏移」→「[s = 105] expert、各行 token；[s = 106] 行表（token → 收件箱的行）、W 描述符；[s = 107] x 偏移」
~ 「[s ≥ 76] 本项收尾表」→「[s ≥ 108] 本项收尾表」
```

</details>

<details><summary>Ⓑ 常量 · MTP（E 128、4 个 XCD）：取票队列 4 个；需求表按 4 卡 × 128 个 expert，LDS 少 4 KiB；其余同 Flash</summary>

```diff
~ 「8 个 XCD 队列」→「4 个 XCD 队列」
```

</details>

- **关键设计**：
  - 单相、按排序顺序发项：段（64 个排序块）在 Gate/Up 进行中逐段计齐，全收集边算边发；试过的两相版（先全部完整 4 块、再全部余数）单卡更快，层内却慢到 0.78–0.80×（每段都有余数块，要等余数相做完）。
  - 行 tile 128：每 K 块的 W 读与解码给 2 个 64 行包用，W 的字节与解码 VALU 按 FLOP 是 64 行 tile 的 1/2；一项正好是一个 128 组，组 amax 经 LDS 在 8 个 wave 间取，收尾不另起一遍。
  - 动态取项 + 按项等 x：Gate/Up 从排序后就起步，与链路受限的 x 全收集重叠；x 改走 SDMA 连同按项等 x，同窗对「CU 远端写、等全部到齐」bench 2048 / 4096 / 8192 1.048 / 1.068 / 1.043×。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **为什么每个阶段一个 b 够**（照 gateup_lm 的代码读出，只核了 `x` 环）：与 3.4 B 同一套错拍——每个内存部分末尾等本 wave 的 LDS 读写完成再 b、计算部分末尾也 b，项开头组 1 多一个 b（「[组 1] b」），项末组 0 补一个 b。`x` 环（16 KiB，两槽，每槽一个 64 行 × 128 K 的 `x` 包）：包 s+1 写进槽 (s+1) mod 2，每个 wave 写 8 行（组 0 写第 0–31 行、组 1 写 32–63 行），各在自己的内存部分 s 写；包 s 在内存部分 s 读，与 Down 不同，每个 wave 读整包 64 行（它管 128 行 × 自己的 16 个 gate 与 16 个 up 通道）。槽 (s+1) mod 2 上次装的包 s−1 由组 1 在它的内存 s−1 读完，那个时段末的 b 就在组 0 写这个槽之前；组 1 写的一半在它内存 s 末的 b 之后才被组 0 在内存 s+1 读，所以一个 b 够。W 不经 LDS（每个 wave 自读自解，留在寄存器）。收尾表与量化区各两套、按项 / 按包轮换（代码常量），它们的读写时刻没有逐个核，依据未记录。
- **按项等 x**：x 行由 SDMA 按 token 最小 routed expert 号的顺序边算边到，项按排序顺序（expert 升序）发，所以 expert `e` 的项只要各来源卡的前「需求表[来源卡][`e`]」行（路由到 `e` 的 token，最小号都 ≤ `e`，都排在这些行里）。需求表由 x 定序写进各卡、随入口的旗发布；x 旗每来源卡一字 = (epoch, 已到行数)，SDMA 每拷完一段由 FENCE 写一次。wave 0 先比已见计数，都够就不轮询；阶段末的 b 让其余 wave 等它。
- **动态取项**：静态分项时末端散布 160–300 µs（偶数 XCD 各卡都稳定慢约 3%），取票 + 偷之后 80–100 µs；均匀路由下层内收益小（4096 持平、8192 −0.5%：功耗墙下末端空闲的 CU 本来就把功率让给了忙的 CU）；偏斜路由（Zipf 0.7）才是主要收益：静态分项时同 (expert, 组) 的 W 列块起始间隔超过 L2 的保留时间，单卡读字节 3.32 → 6.82 GB，取票按序发项后 3.82 GB；层内 Zipf 0.7 的 8192 bench / 背靠背 1.062 / 1.082×、能量少 7.8%。取票放在每项展开的尾部阶段：原子加往返约 1 µs，隔 3 个阶段再用；查 expert 用两次 ballot，不用 9 次相依的 LDS 读。
- **交织**：计算部分在 MFMA 之间按条数插 W 第 k+1 块的解码与上一项按 16 行块摊开的收尾（第 0–7 阶段 SwiGLU、1–8 交换 |最大|、2–9 算 scale 写 FP8）：每 WG 周期 −7%，时钟随之 −4%（功耗墙），墙钟约 −3%。
- **每值乘倒数**：FP8 = RN(x × min(1/scale, 2^126))，每个值一次乘；按值精确除法每项头部多约 280 条 VALU、慢约 40 µs（8192）；不要求与按行量化的 `mid` 逐位，用例参考按组做 x / scale（容差内）。
- 2^126 封顶：amax 极小时 1/scale 会溢出成 Inf、乘出 NaN；封顶后这种组的码是 0。组 scale 与它的倒数用两个快速除法：a / 240 = RN(1/240) 乘、一次 FMA 修正、再过 div_fixup（处理 NaN / Inf / 0），对所有 BF16 精度的 a 逐位等于 IEEE 除法，4 条 VALU（IEEE 序列 10 条）；1/s = 近似倒数 + 一步牛顿 + div_fixup，对 s = BF16 a / 240 或 1、结果在 2^126 以下时逐位等于 IEEE 的 1.0/s（穷举核对的脚本不在仓库里）。
- 阶段 14 给段计数加 1 时不另等写完成：上一项收尾的落地写都在阶段 ≤ 9 发出，阶段 12 的内存部分要等一个在这些写之后才发的 x 包，读写计数按序，等到它就说明这些写已完成；改流水阶段号时这条要一起重核。
- LDS：64 行 × 128 B 的包里行 r 起于 r·128，16 B 列 c 放在 ((r ^ c) & 7)·16，16 B 读写没有 bank 冲突（这里 lane 的 K 组 g4 读列 2g4、2g4 + 1；3.4 B 读列 g4、g4 + 4）；tile map 之后有 1024 字不用，只为让后面的偏移与 LDS 总量不变。
- 查项所属 expert 只用两次 ballot：各 expert 之前的 tile 数随 e 不减，满足条件的 lane 构成前缀，「popcount − 1」就是最后一个满足条件的 lane。
- 越过末项的预取与首项的「上一项收尾」不跳过、做成无害（第 3 节图例写的「跳过」对这里与 3.4 B 不准）：取不到票时下一项就设成本项，越过末项的预取重读本项的有效地址，结果不用，循环随之结束；首项的上一项收尾以 0 块跑，写与段计数都越界丢弃。
- 收尾的 |最大| 与 bf16 值用有副作用的空 asm 钉住：生产者留在这一点之前、读者在之后，否则 LLVM 会把 MFMA 链 / 解码下沉过 barrier。
- 需求表 [来源卡][e] 只写进对端卡；行表 xrow[rank·m + t] 在对端卡上是 token rank·m + t 在定序里的行号，在本卡上就是 rank·m + t（本卡收件箱保持 token 序）。
- bench 比背靠背慢 12–13%：每 WG、每项周期相同，全是时钟（bench 1.05–1.18 GHz，背靠背 1.22–1.33 GHz；起因是 bench 协议调用前的空等，1.5）。
- 试过不行：1 块 tile 的 K 主循环不发第 1 包 MFMA（每 WG 周期 −4%，时钟却 −7%，层内能量多 1.4%：补齐包的 MFMA 操作数是 0，几乎不耗能）；收尾按 16 行块摊到头 8 个阶段（层内能量 +0.5–2%）；行 tile 256（补齐包约 15%，更慢）；每 40 项一块改 200（热 expert 跨 XCD 少，层内背靠背 +0.3–2.8%）。
- Pro 上 502 / 604 / 710 TFLOPS（`M_r` 1024 / 2048 / 4096）；ATT（`M_r` 4096）：稳态 MFMA 忙约 85%，项的首尾（展开的头 8、尾 6 个 K 块）占 31.6%。
- 编译：253 VGPR、0 溢出（需求表若按 [来源卡][e] 放、每 lane 的地址跨项常驻，会溢出 5 个 VGPR）。

</details>

### 3.3 行量化

- **用在哪**：③ 已并进 Gate/Up 的收尾（stream 档 3.2 B：AR 按行，FP8 与行 scale 与这里逐位相同；prefill 档 3.2 C：按 1×128 组），`mid` 不再单独量化。`a8w4_row_quant_fp8` 只剩一个用处：DP 的 prefill 档先在主流上量化本卡 `x` 行（3.5 A 的第一步，标签 `a8w4_row_quant_fp8`）；M3 及以前它还给 TP 排法量化 `mid`。
- **输入 → 输出**：本卡 `M_r` 行 bf16 `x` → FP8 行 + 每行 f32 scale，写进本卡入口收件箱的位置；规则同 2.2，字节与 DP 入口的量化相同。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>一行一个 wave</td><td>DP prefill 的本卡 <code>x</code> 行（Flash / MTP <code>H</code> 5120，Pro 7168）</td><td>5 / 3（寄存器）</td><td>96 → 5 / 136 → 3</td><td>0</td><td>4 行 × 整行（一行由一个 wave 的 64 个 lane 分摊）</td><td>4</td><td>1 → 5 / 3</td><td>4×1</td><td>1 行</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · 全部 · 主路径</summary><pre>常量：一行 5120 个 bf16 = 640 个 16 B 块，L = 64 个 lane 分摊（每 lane 10 块）；一个 WG 4 行
for 本 WG 的 4 行（每个 wave 一行，同时）
  发读本行的 16 B 块（lane l 取第 l、l+64、… 块）→ 等 → |值| 最大
  → 64 个 lane 间逐步取最大 → scale（全零行取 1）→ 每行第 0 个 lane 写 scale
  → 商：[scale ≥ 2^-64] 倒数 + 2 次修正，否则逐值除法 → 打包 FP8 → 写回</pre></details></td></tr>
</tbody>
</table>

  - grid = ⌈行数 / 4⌉：一行由 L 个相邻 lane 分摊，L 取能整除行的 16 B 块数、且每 lane 至少 4 块的最大的 2 的幂（4–64）；`x` 行 640 / 896 块，L = 64。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Flash DP `M_r` 4096 的本卡 `x`（4096 行） | 1024 | 1024 | 3.4 | 一轮 |

- **数据放置**：整行在寄存器里，不用 LDS、没有 barrier。
- **流水线**（只有「读 → 等 → 归约 → 写」；下图是 Flash 的一行 `x`）：

```text
常量：一行 5120 个 bf16 = 640 个 16 B 块，L = 64 个 lane 分摊（每 lane 10 块）；一个 WG 4 行
for 本 WG 的 4 行（每个 wave 一行，同时）
  发读本行的 16 B 块（lane l 取第 l、l+64、… 块）→ 等 → |值| 最大
  → 64 个 lane 间逐步取最大 → scale（全零行取 1）→ 每行第 0 个 lane 写 scale
  → 商：[scale ≥ 2^-64] 倒数 + 2 次修正，否则逐值除法 → 打包 FP8 → 写回
```

记号：`→` 必要先后；「等」= 用前等读到达；L = 一行由几个相邻 lane 分摊；`[条件]` = 只在条件成立时做；倒数 + 2 次修正 = 与除法逐位相同的商（2.2）。

- **关键设计**：每条读写指令覆盖一段连续内存；放在主流的第一步、早于 x 的 SDMA 全收集，让侧流的本地 shared 与入口都能直接用本卡行的 FP8（3.6 A）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 分摊：lane `l` 取第 `l`、`l+L`、… 个 16 B 块，所以 L 个 lane 的同一条读写指令覆盖一段连续内存；「每 lane 至少 4 块」这条下限的理由依据未记录。
- 量化规则见 2.2；这个 kernel 修正 2 次（以前也给 `mid` 用），bf16 输入修正 1 次已与除法逐位相同，所以与入口的 `x` 字节相同。
- 以前给 TP 排法的 prefill `mid` 用时，`mid` 写 bf16、读的字节减半：对写 f32 `mid` 1.25–1.52×（M4 随 TP 排法删掉）。

</details>

### 3.4 Down

#### A. stream Down H

- **用在哪**：stream 档的 ④：每卡读 w2h 算本卡 `H`/`W` 列、整个 `K`（`W` 片）。DP：标签 `a8w4_down_stream_h_rs_bmB_sh_g128`，按片从落地槽搬进 LDS、片内按 1×128 组合并组 scale；AR：标签 `a8w4_down_stream_h_ar_bmB_sh`，按片从各卡写来的落地区搬进 LDS、按片合并行 scale；shared 是末条路由（读 shared w2 的本卡列、每片一份）。
- **输入 → 输出**：落地槽 / 落地区里各卡的 FP8 `mid` 与组（行）scale、排序表、本卡的 w2h → 按排序行写 bf16 `routes` `[行, 本卡列]`。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>DP 块 16 / 32，4 卡</td><td>Flash <code>M_r</code> 5–400、MTP 5–213</td><td>4 / 3（寄存器）</td><td>102 → 4 / 166 → 3</td><td>9.9 / 19.6 KiB</td><td>16 / 32 行 × 128 列，整个 K（4 片 × 5 个单元：4 个 128 组 + 64 尾）</td><td>4</td><td>1 → 4 / 3</td><td>1×4</td><td>32 列（2 个 N16 块）× 块里有效的 M16 块</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash DP（块 32） · 主路径</summary><pre>常量：Flash DP 块 32（S ≤ 2）；本卡 1280 列，一个 WG = 32 行 × 128 列（4 个 wave 各管 2 个 N16 块）；K = 4 片 × 5 个单元（片 q = 卡 q 的 I 切片 = 4 个 128 组 + 64 尾）；权重在途 2 个单元（每 wave 4 个 64-K 步的读）
序言
  wave 0 有界等待各对端卡「下一块所在段」的段旗（末块等本块的段）→ b
  → 发读片 0 的有效行、片 0 的指数差、前 2 个权重单元
for 片 q = 0 … 3
  [q ≥ 1] b（各 wave 都读完了片 q−1）
  → 等片 q 的行 → 写进 LDS → b → [q ≤ 2] 发读片 q+1 的行与指数差；[q = 3] 发读本 wave 各行的通道因子
  for 单元 j = 0 … 4（j ≤ 3：组 j，每 lane 读 16 B；j = 4：片的 64-K 尾，每 lane 读 8 B）
    等 W(q,j) → 解码 → MFMA 进部分和（2 个 N16 块 × 有效的 M16 块 × 组 4 条 / 尾 2 条）| 发读后面第 2 个单元（跨片不断）
    → 从 LDS 读行的组 j scale → acc = fma(部分和, 组 scale, acc)（f32）
→ × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 1280]</pre></details><details><summary>完整流程 · MTP DP（块 32） · 主路径</summary><pre>常量：Flash DP 块 32（S ≤ 2）；本卡 1280 列，一个 WG = 32 行 × 128 列（4 个 wave 各管 2 个 N16 块）；K = 4 片 × 5 个单元（片 q = 卡 q 的 I 切片 = 4 个 128 组 + 64 尾）；权重在途 2 个单元（每 wave 4 个 64-K 步的读）
序言
  wave 0 有界等待各对端卡「下一块所在段」的段旗（末块等本块的段）→ b
  → 发读片 0 的有效行、片 0 的指数差、前 2 个权重单元
for 片 q = 0 … 3
  [q ≥ 1] b（各 wave 都读完了片 q−1）
  → 等片 q 的行 → 写进 LDS → b → [q ≤ 2] 发读片 q+1 的行与指数差；[q = 3] 发读本 wave 各行的通道因子
  for 单元 j = 0 … 4（j ≤ 3：组 j，每 lane 读 16 B；j = 4：片的 64-K 尾，每 lane 读 8 B）
    等 W(q,j) → 解码 → MFMA 进部分和（2 个 N16 块 × 有效的 M16 块 × 组 4 条 / 尾 2 条）| 发读后面第 2 个单元（跨片不断）
    → 从 LDS 读行的组 j scale → acc = fma(部分和, 组 scale, acc)（f32）
→ × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 1280]</pre></details><details><summary>完整流程 · Flash / MTP DP（块 16） · 主路径 + Ⓐ 块 16</summary><pre>常量：Flash DP 块 16（S ≤ 1）；本卡 1280 列，一个 WG = 16 行 × 128 列（4 个 wave 各管 2 个 N16 块）；K = 4 片 × 5 个单元（片 q = 卡 q 的 I 切片 = 4 个 128 组 + 64 尾）；权重在途 2 个单元（每 wave 4 个 64-K 步的读） ◀Ⓐ
序言
  wave 0 有界等待各对端卡「下一块所在段」的段旗（末块等本块的段）→ b
  → 发读片 0 的有效行、片 0 的指数差、前 2 个权重单元
for 片 q = 0 … 3
  [q ≥ 1] b（各 wave 都读完了片 q−1）
  → 等片 q 的行 → 写进 LDS → b → [q ≤ 2] 发读片 q+1 的行与指数差；[q = 3] 发读本 wave 各行的通道因子
  for 单元 j = 0 … 4（j ≤ 3：组 j，每 lane 读 16 B；j = 4：片的 64-K 尾，每 lane 读 8 B）
    等 W(q,j) → 解码 → MFMA 进部分和（2 个 N16 块 × 有效的 M16 块 × 组 4 条 / 尾 2 条）| 发读后面第 2 个单元（跨片不断）
    → 从 LDS 读行的组 j scale → acc = fma(部分和, 组 scale, acc)（f32）
→ × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 1280]</pre></details></td></tr>
<tr><td>DP 块 64，4 卡</td><td>Flash <code>M_r</code> 401–1120、MTP 214–960</td><td>1（寄存器，也受 LDS）</td><td>230 → 2</td><td>39.1 KiB</td><td>64 行 × 256 列</td><td>8</td><td>2 → 2</td><td>1×8</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP（块 64） · 主路径 + Ⓑ 块 64</summary><pre>常量：Flash DP 块 64（S ≤ 4）；本卡 1280 列，一个 WG = 64 行 × 256 列（8 个 wave 各管 2 个 N16 块）；K = 4 片 × 5 个单元（片 q = 卡 q 的 I 切片 = 4 个 128 组 + 64 尾）；权重在途 4 个单元（每 wave 8 个 64-K 步的读） ◀Ⓑ
序言
  wave 0 有界等待各对端卡「下一块所在段」的段旗（末块等本块的段）→ b
  → 发读片 0 的有效行、片 0 的指数差、前 4 个权重单元 ◀Ⓑ
for 片 q = 0 … 3
  [q ≥ 1] b（各 wave 都读完了片 q−1）
  → 等片 q 的行 → 写进 LDS → b → [q ≤ 2] 发读片 q+1 的行与指数差；[q = 3] 发读本 wave 各行的通道因子
  for 单元 j = 0 … 4（j ≤ 3：组 j，每 lane 读 16 B；j = 4：片的 64-K 尾，每 lane 读 8 B）
    等 W(q,j) → 解码 → MFMA 进部分和（2 个 N16 块 × 有效的 M16 块 × 组 4 条 / 尾 2 条）| 发读后面第 4 个单元（跨片不断） ◀Ⓑ
    → 从 LDS 读行的组 j scale → acc = fma(部分和, 组 scale, acc)（f32）
→ × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 1280]</pre></details></td></tr>
<tr><td>DP，8 卡</td><td>Pro <code>M_r</code> 3–32 / 33–200 / 201–576</td><td>4 / 3 / 2（寄存器）</td><td>98 → 4 / 154 → 3 / 250 → 2</td><td>6.4 / 12.6 / 25.1 KiB</td><td>16 / 32 / 64 行 × 128 列，整个 K（8 片 × 3 个单元）</td><td>4</td><td>1 → 4 / 3 / 2</td><td>1×4</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro DP（块 32） · 主路径 + Ⓓ 常量</summary><pre>常量：Pro DP 块 32（S ≤ 2）；本卡 896 列，一个 WG = 32 行 × 128 列（4 个 wave 各管 2 个 N16 块）；K = 8 片 × 3 个单元（片 q = 卡 q 的 I 切片 = 3 个 128 组）；权重在途 2 个单元（每 wave 4 个 64-K 步的读） ◀Ⓓ
序言
  wave 0 有界等待各对端卡「下一块所在段」的段旗（末块等本块的段）→ b
  → 发读片 0 的有效行、片 0 的指数差、前 2 个权重单元
for 片 q = 0 … 7 ◀Ⓓ
  [q ≥ 1] b（各 wave 都读完了片 q−1）
  → 等片 q 的行 → 写进 LDS → b → [q ≤ 6] 发读片 q+1 的行与指数差；[q = 7] 发读本 wave 各行的通道因子 ◀Ⓓ
  for 单元 j = 0 … 2（组 j，每 lane 读 16 B） ◀Ⓓ
    等 W(q,j) → 解码 → MFMA 进部分和（2 个 N16 块 × 有效的 M16 块 × 组 4 条）| 发读后面第 2 个单元（跨片不断） ◀Ⓓ
    → 从 LDS 读行的组 j scale → acc = fma(部分和, 组 scale, acc)（f32）
→ × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 896] ◀Ⓓ</pre></details><details><summary>完整流程 · Pro DP（块 16） · 主路径 + Ⓐ 块 16 + Ⓓ 常量</summary><pre>常量：Pro DP 块 16（S ≤ 1）；本卡 896 列，一个 WG = 16 行 × 128 列（4 个 wave 各管 2 个 N16 块）；K = 8 片 × 3 个单元（片 q = 卡 q 的 I 切片 = 3 个 128 组）；权重在途 2 个单元（每 wave 4 个 64-K 步的读） ◀ⒶⒹ
序言
  wave 0 有界等待各对端卡「下一块所在段」的段旗（末块等本块的段）→ b
  → 发读片 0 的有效行、片 0 的指数差、前 2 个权重单元
for 片 q = 0 … 7 ◀Ⓓ
  [q ≥ 1] b（各 wave 都读完了片 q−1）
  → 等片 q 的行 → 写进 LDS → b → [q ≤ 6] 发读片 q+1 的行与指数差；[q = 7] 发读本 wave 各行的通道因子 ◀Ⓓ
  for 单元 j = 0 … 2（组 j，每 lane 读 16 B） ◀Ⓓ
    等 W(q,j) → 解码 → MFMA 进部分和（2 个 N16 块 × 有效的 M16 块 × 组 4 条）| 发读后面第 2 个单元（跨片不断） ◀Ⓓ
    → 从 LDS 读行的组 j scale → acc = fma(部分和, 组 scale, acc)（f32）
→ × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 896] ◀Ⓓ</pre></details><details><summary>完整流程 · Pro DP（块 64） · 主路径 + Ⓓ 常量 + Ⓔ 块 64（Pro）</summary><pre>常量：Pro DP 块 64（S ≤ 4）；本卡 896 列，一个 WG = 64 行 × 128 列（4 个 wave 各管 2 个 N16 块）；K = 8 片 × 3 个单元（片 q = 卡 q 的 I 切片 = 3 个 128 组）；权重在途 2 个单元（每 wave 4 个 64-K 步的读） ◀ⒹⒺ
序言
  wave 0 有界等待各对端卡「下一块所在段」的段旗（末块等本块的段）→ b
  → 发读片 0 的有效行、片 0 的指数差、前 2 个权重单元
for 片 q = 0 … 7 ◀Ⓓ
  [q ≥ 1] b（各 wave 都读完了片 q−1）
  → 等片 q 的行 → 写进 LDS → b → [q ≤ 6] 发读片 q+1 的行与指数差；[q = 7] 发读本 wave 各行的通道因子 ◀Ⓓ
  for 单元 j = 0 … 2（组 j，每 lane 读 16 B） ◀Ⓓ
    等 W(q,j) → 解码 → MFMA 进部分和（2 个 N16 块 × 有效的 M16 块 × 组 4 条）| 发读后面第 2 个单元（跨片不断） ◀Ⓓ
    → 从 LDS 读行的组 j scale → acc = fma(部分和, 组 scale, acc)（f32）
→ × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 896] ◀Ⓓ</pre></details></td></tr>
<tr><td>AR 块 16 / 32 / 64，4 卡</td><td>Flash 17–64 / 137–832 / 833–2816；MTP 13–42 / 43–554 / 555–4096</td><td>4 / 3 / 1（寄存器；块 64 也受 LDS）</td><td>126 → 4 / 161 → 3 / 256 → 2（块 64 scratch 16 B）</td><td>9.4 / 18.6 / 37.1 KiB</td><td>16 / 32 行 × 128 列、64 行 × 256 列，整个 K</td><td>4 / 4 / 8</td><td>1 → 4 / 3、2 → 2</td><td>1×4 / 1×4 / 1×8</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP AR（块 32） · 主路径 + Ⓒ AR</summary><pre>常量：Flash AR 块 32（S ≤ 2）；本卡 1280 列，一个 WG = 32 行 × 128 列（4 个 wave 各管 2 个 N16 块）；K = 4 片 × 5 个单元（片 q = 卡 q 的 I 切片 = 4 个 128 组 + 64 尾）；权重在途 2 个单元（每 wave 4 个 64-K 步的读） ◀Ⓒ
序言
  按路由算本块各行在片里的偏移（跨 lane 置换取行的 token、槽；补齐行不读） ◀Ⓒ
  → 发读片 0 的行（系统级）、片 0 的指数差与最前的几个权重单元 ◀Ⓒ
for 片 q = 0 … 3
  [q ≥ 1] b（各 wave 都读完了片 q−1）
  → 等片 q 的行 → 写进 LDS → 有字还是哨兵：本 wave 重读这片的行、写进 LDS，直到没有（有界，超时置入口错误位）→ b ◀Ⓒ
  → [q ≤ 2] 发读片 q+1 的行与指数差；[q = 3] 发读本 wave 各行的通道因子 ◀Ⓒ
  for 单元 j = 0 … 4（j ≤ 3：组 j，每 lane 读 16 B；j = 4：片的 64-K 尾，每 lane 读 8 B）
    等 W(q,j) → 解码 → MFMA 接着本片的累加链（2 个 N16 块 × 有效的 M16 块 × 组 4 条 / 尾 2 条）| 发读后面在途数之外的下一个单元（跨片不断） ◀Ⓒ
  → 从 LDS 读行 scale → acc = fma(本片的点积, 行 scale, acc)（f32） ◀Ⓒ
→ × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 1280]</pre></details><details><summary>完整流程 · Flash / MTP AR（块 16） · 主路径 + Ⓐ 块 16 + Ⓒ AR</summary><pre>常量：Flash AR 块 16（S ≤ 1）；本卡 1280 列，一个 WG = 16 行 × 128 列（4 个 wave 各管 2 个 N16 块）；K = 4 片 × 5 个单元（片 q = 卡 q 的 I 切片 = 4 个 128 组 + 64 尾）；权重在途 2 个单元（每 wave 4 个 64-K 步的读） ◀ⒶⒸ
序言
  按路由算本块各行在片里的偏移（跨 lane 置换取行的 token、槽；补齐行不读） ◀Ⓒ
  → 发读片 0 的行（系统级）、片 0 的指数差与最前的几个权重单元 ◀Ⓒ
for 片 q = 0 … 3
  [q ≥ 1] b（各 wave 都读完了片 q−1）
  → 等片 q 的行 → 写进 LDS → 有字还是哨兵：本 wave 重读这片的行、写进 LDS，直到没有（有界，超时置入口错误位）→ b ◀Ⓒ
  → [q ≤ 2] 发读片 q+1 的行与指数差；[q = 3] 发读本 wave 各行的通道因子 ◀Ⓒ
  for 单元 j = 0 … 4（j ≤ 3：组 j，每 lane 读 16 B；j = 4：片的 64-K 尾，每 lane 读 8 B）
    等 W(q,j) → 解码 → MFMA 接着本片的累加链（2 个 N16 块 × 有效的 M16 块 × 组 4 条 / 尾 2 条）| 发读后面在途数之外的下一个单元（跨片不断） ◀Ⓒ
  → 从 LDS 读行 scale → acc = fma(本片的点积, 行 scale, acc)（f32） ◀Ⓒ
→ × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 1280]</pre></details><details><summary>完整流程 · Flash / MTP AR（块 64） · 主路径 + Ⓑ 块 64 + Ⓒ AR</summary><pre>常量：Flash AR 块 64（S ≤ 4）；本卡 1280 列，一个 WG = 64 行 × 256 列（8 个 wave 各管 2 个 N16 块）；K = 4 片 × 5 个单元（片 q = 卡 q 的 I 切片 = 4 个 128 组 + 64 尾）；权重在途 4 个单元（每 wave 8 个 64-K 步的读） ◀ⒷⒸ
序言
  按路由算本块各行在片里的偏移（跨 lane 置换取行的 token、槽；补齐行不读） ◀Ⓒ
  → 发读片 0 的行（系统级）、片 0 的指数差与最前的几个权重单元 ◀Ⓒ
for 片 q = 0 … 3
  [q ≥ 1] b（各 wave 都读完了片 q−1）
  → 等片 q 的行 → 写进 LDS → 有字还是哨兵：本 wave 重读这片的行、写进 LDS，直到没有（有界，超时置入口错误位）→ b ◀Ⓒ
  → [q ≤ 2] 发读片 q+1 的行与指数差；[q = 3] 发读本 wave 各行的通道因子 ◀Ⓒ
  for 单元 j = 0 … 4（j ≤ 3：组 j，每 lane 读 16 B；j = 4：片的 64-K 尾，每 lane 读 8 B）
    等 W(q,j) → 解码 → MFMA 接着本片的累加链（2 个 N16 块 × 有效的 M16 块 × 组 4 条 / 尾 2 条）| 发读后面在途数之外的下一个单元（跨片不断） ◀Ⓒ
  → 从 LDS 读行 scale → acc = fma(本片的点积, 行 scale, acc)（f32） ◀Ⓒ
→ × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 1280]</pre></details></td></tr>
<tr><td>AR 块 16 / 32 / 64，8 卡</td><td>Pro 13–136 / 137–832 / 833–2816</td><td>3 / 3 / 1（寄存器）</td><td>130 → 3 / 148 → 3 / 272 → 1</td><td>6.4 / 12.6 / 25.1 KiB</td><td>16 / 32 / 64 行 × 128 列，整个 K（8 片 × 3 个单元）</td><td>4</td><td>1 → 3 / 3 / 1</td><td>1×4</td><td>32 列（2 个 N16 块）× 块里有效的 M16 块</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（块 32） · 主路径 + Ⓒ AR + Ⓓ 常量</summary><pre>常量：Pro AR 块 32（S ≤ 2）；本卡 896 列，一个 WG = 32 行 × 128 列（4 个 wave 各管 2 个 N16 块）；K = 8 片 × 3 个单元（片 q = 卡 q 的 I 切片 = 3 个 128 组）；权重在途 2 个单元（每 wave 4 个 64-K 步的读） ◀ⒸⒹ
序言
  按路由算本块各行在片里的偏移（跨 lane 置换取行的 token、槽；补齐行不读） ◀Ⓒ
  → 发读片 0 的行（系统级）、片 0 的指数差与最前的几个权重单元 ◀Ⓒ
for 片 q = 0 … 7 ◀Ⓓ
  [q ≥ 1] b（各 wave 都读完了片 q−1）
  → 等片 q 的行 → 写进 LDS → 有字还是哨兵：本 wave 重读这片的行、写进 LDS，直到没有（有界，超时置入口错误位）→ b ◀Ⓒ
  → [q ≤ 6] 发读片 q+1 的行与指数差；[q = 7] 发读本 wave 各行的通道因子 ◀ⒸⒹ
  for 单元 j = 0 … 2（组 j，每 lane 读 16 B） ◀Ⓓ
    等 W(q,j) → 解码 → MFMA 接着本片的累加链（2 个 N16 块 × 有效的 M16 块 × 组 4 条）| 发读后面在途数之外的下一个单元（跨片不断） ◀ⒸⒹ
  → 从 LDS 读行 scale → acc = fma(本片的点积, 行 scale, acc)（f32） ◀Ⓒ
→ × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 896] ◀Ⓓ</pre></details><details><summary>完整流程 · Pro AR（块 16） · 主路径 + Ⓐ 块 16 + Ⓒ AR + Ⓓ 常量</summary><pre>常量：Pro AR 块 16（S ≤ 1）；本卡 896 列，一个 WG = 16 行 × 128 列（4 个 wave 各管 2 个 N16 块）；K = 8 片 × 3 个单元（片 q = 卡 q 的 I 切片 = 3 个 128 组）；权重在途 2 个单元（每 wave 4 个 64-K 步的读） ◀ⒶⒸⒹ
序言
  按路由算本块各行在片里的偏移（跨 lane 置换取行的 token、槽；补齐行不读） ◀Ⓒ
  → 发读片 0 的行（系统级）、片 0 的指数差与最前的几个权重单元 ◀Ⓒ
for 片 q = 0 … 7 ◀Ⓓ
  [q ≥ 1] b（各 wave 都读完了片 q−1）
  → 等片 q 的行 → 写进 LDS → 有字还是哨兵：本 wave 重读这片的行、写进 LDS，直到没有（有界，超时置入口错误位）→ b ◀Ⓒ
  → [q ≤ 6] 发读片 q+1 的行与指数差；[q = 7] 发读本 wave 各行的通道因子 ◀ⒸⒹ
  for 单元 j = 0 … 2（组 j，每 lane 读 16 B） ◀Ⓓ
    等 W(q,j) → 解码 → MFMA 接着本片的累加链（2 个 N16 块 × 有效的 M16 块 × 组 4 条）| 发读后面在途数之外的下一个单元（跨片不断） ◀ⒸⒹ
  → 从 LDS 读行 scale → acc = fma(本片的点积, 行 scale, acc)（f32） ◀Ⓒ
→ × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 896] ◀Ⓓ</pre></details><details><summary>完整流程 · Pro AR（块 64） · 主路径 + Ⓒ AR + Ⓓ 常量 + Ⓔ 块 64（Pro）</summary><pre>常量：Pro AR 块 64（S ≤ 4）；本卡 896 列，一个 WG = 64 行 × 128 列（4 个 wave 各管 2 个 N16 块）；K = 8 片 × 3 个单元（片 q = 卡 q 的 I 切片 = 3 个 128 组）；权重在途 2 个单元（每 wave 4 个 64-K 步的读） ◀ⒸⒹⒺ
序言
  按路由算本块各行在片里的偏移（跨 lane 置换取行的 token、槽；补齐行不读） ◀Ⓒ
  → 发读片 0 的行（系统级）、片 0 的指数差与最前的几个权重单元 ◀Ⓒ
for 片 q = 0 … 7 ◀Ⓓ
  [q ≥ 1] b（各 wave 都读完了片 q−1）
  → 等片 q 的行 → 写进 LDS → 有字还是哨兵：本 wave 重读这片的行、写进 LDS，直到没有（有界，超时置入口错误位）→ b ◀Ⓒ
  → [q ≤ 6] 发读片 q+1 的行与指数差；[q = 7] 发读本 wave 各行的通道因子 ◀ⒸⒹ
  for 单元 j = 0 … 2（组 j，每 lane 读 16 B） ◀Ⓓ
    等 W(q,j) → 解码 → MFMA 接着本片的累加链（2 个 N16 块 × 有效的 M16 块 × 组 4 条）| 发读后面在途数之外的下一个单元（跨片不断） ◀ⒸⒹ
  → 从 LDS 读行 scale → acc = fma(本片的点积, 行 scale, acc)（f32） ◀Ⓒ
→ × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 896] ◀Ⓓ</pre></details></td></tr>
<tr><td>AR 块 32，每 WG 256 列</td><td>Flash 65–136</td><td>2（寄存器）</td><td>247 → 2</td><td>18.6 KiB</td><td>32 行 × 256 列</td><td>4</td><td>1 → 2</td><td>1×4</td><td>64 列（4 个 N16 块）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash AR（M 65–136） · 主路径 + Ⓒ AR + Ⓕ 每 wave 4 个 N16</summary><pre>常量：Flash AR 块 32（S ≤ 2）；本卡 1280 列，一个 WG = 32 行 × 256 列（4 个 wave 各管 4 个 N16 块 = 2 对）；K = 4 片 × 5 个单元（片 q = 卡 q 的 I 切片 = 4 个 128 组 + 64 尾）；权重在途 2 个（对, 单元）（每 wave 4 个 64-K 步的读） ◀ⒸⒻ
序言
  按路由算本块各行在片里的偏移（跨 lane 置换取行的 token、槽；补齐行不读） ◀Ⓒ
  → 发读片 0 的行（系统级）、片 0 的指数差与最前的几个权重单元 ◀Ⓒ
for 片 q = 0 … 3
  [q ≥ 1] b（各 wave 都读完了片 q−1）
  → 等片 q 的行 → 写进 LDS → 有字还是哨兵：本 wave 重读这片的行、写进 LDS，直到没有（有界，超时置入口错误位）→ b ◀Ⓒ
  → [q ≤ 2] 发读片 q+1 的行与指数差；[q = 3] 发读本 wave 各行的通道因子 ◀Ⓒ
  for 对 u = 0 … 1（N16 块 2u、2u+1） ◀Ⓕ
    for 单元 j = 0 … 4（j ≤ 3：组 j，每 lane 读 16 B；j = 4：片的 64-K 尾，每 lane 读 8 B） ◀Ⓕ
      等 W(q,u,j) → 解码 → MFMA 接着本对在本片的累加链（2 个 N16 块 × 有效的 M16 块 × 组 4 条 / 尾 2 条）| 发读后面在途数之外的下一个（对, 单元）（跨对、跨片不断） ◀Ⓕ
    → 从 LDS 读行 scale → 本对的 acc = fma(本片的点积, 行 scale, acc)（f32） ◀Ⓕ
→ × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 1280]</pre></details></td></tr>
</tbody>
</table>

  - grid = (本卡列 ÷ 每 WG 列数, 排序块上界)：Flash / MTP 1280 列 ÷ 128 = 10（块 64 与 Flash AR 65–136 为 5），Pro 896 ÷ 128 = 7；routed 块按 XCD 分组（同 3.2 B：Flash、MTP 与 Pro DP 从 `M` > 256 起 4 块一组，Pro AR 全程，块 16 / 64 4 块一组、块 32 2 块一组）补到整轮；空块一进来就退出。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Flash DP `M_r` 256（块 32） | (10, 608) | 6080，非空块的约 4160 | 13.7（非空） | 约 4.6 |
  | Flash DP `M_r` 512（块 64） | (5, 608) | 3040，非空块的约 2080 | 6.8（非空） | 约 6.8 |
  | Flash AR M1024（块 64） | (5, 496) | 2480，非空块的约 2000 | 6.6（非空） | 约 6.6 |
  | Pro DP `M_r` 128（块 32） | (7, 608) | 4256，非空块的约 2912 | 9.6（非空） | 约 3.2 |

- **数据放置**：按片搬：片 `q` 的本块有效行（DP 从落地槽按紧凑行、AR 从落地区按路由行，系统级读）整片写进 LDS，各 wave 共用；w2h 直读寄存器，每个单元（片里的一个 128 组或尾组）每 lane 一条 16 B（尾组 8 B），在途读数取表行三元组的第三项，单位是 64-K 步（Flash 块 16 / 32 为 4 = 2 个单元，块 64 为 8 = 4 个单元）；每单元的组 scale（DP）或每片的行 scale（AR）从 LDS 读。
- **流水线**（下图是 Flash DP `M_r` 256 的一个块 32 × 128 列）：

```text
常量：Flash DP 块 32（S ≤ 2）；本卡 1280 列，一个 WG = 32 行 × 128 列（4 个 wave 各管 2 个 N16 块）；K = 4 片 × 5 个单元（片 q = 卡 q 的 I 切片 = 4 个 128 组 + 64 尾）；权重在途 2 个单元（每 wave 4 个 64-K 步的读）
序言
  wave 0 有界等待各对端卡「下一块所在段」的段旗（末块等本块的段）→ b
  → 发读片 0 的有效行、片 0 的指数差、前 2 个权重单元
for 片 q = 0 … 3
  [q ≥ 1] b（各 wave 都读完了片 q−1）
  → 等片 q 的行 → 写进 LDS → b → [q ≤ 2] 发读片 q+1 的行与指数差；[q = 3] 发读本 wave 各行的通道因子
  for 单元 j = 0 … 4（j ≤ 3：组 j，每 lane 读 16 B；j = 4：片的 64-K 尾，每 lane 读 8 B）
    等 W(q,j) → 解码 → MFMA 进部分和（2 个 N16 块 × 有效的 M16 块 × 组 4 条 / 尾 2 条）| 发读后面第 2 个单元（跨片不断）
    → 从 LDS 读行的组 j scale → acc = fma(部分和, 组 scale, acc)（f32）
→ × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 1280]
```

记号：`→` 必要先后；`|` 穿插；「等 X」= 用前等 X 到达；`b` = WG barrier；片 `q` = 卡 `q` 的 `I` 切片；单元 = 片里的一个 128 组或 64 尾（一个组 scale）；`W(q,j)` = 片 `q` 单元 `j` 的权重读；`[条件]` = 只在条件成立时做。

<details><summary>Ⓐ 块 16 · 每块一个 M16 块：MFMA 只算 1 个 M16 块</summary>

```diff
~ 「块 32（S ≤ 2）」→「块 16（S ≤ 1）」
~ 「一个 WG = 32 行 × 128 列」→「一个 WG = 16 行 × 128 列」
```

</details>

<details><summary>Ⓑ 块 64 · Flash / MTP 的块 64：一个 WG 8 个 wave、256 列（同块 5 个 WG），权重在途 4 个单元（8 个 64-K 步的读）</summary>

```diff
~ 「块 32（S ≤ 2）」→「块 64（S ≤ 4）」
~ 「一个 WG = 32 行 × 128 列（4 个 wave 各管 2 个 N16 块）」→「一个 WG = 64 行 × 256 列（8 个 wave 各管 2 个 N16 块）」
~ 「前 2 个权重单元」→「前 4 个权重单元」
~ 「发读后面第 2 个单元」→「发读后面第 4 个单元」
~ 「权重在途 2 个单元（每 wave 4 个 64-K 步的读）」→「权重在途 4 个单元（每 wave 8 个 64-K 步的读）」
```

</details>

<details><summary>Ⓒ AR · 三种层的 AR stream 档：不等段旗；按路由算本块各行在片里的偏移，从各卡写来的落地区系统级读，查到哨兵整片重读（有界）；片内各组接着一条累加链，片末乘行 scale</summary>

```diff
~ 「Flash DP」→「Flash AR」
-   wave 0 有界等待各对端卡「下一块所在段」的段旗（末块等本块的段）→ b
-   → 发读片 0 的有效行、片 0 的指数差、前…
+   按路由算本块各行在片里的偏移（跨 lane 置换取行的 token、槽；补齐行不读）
+   → 发读片 0 的行（系统级）、片 0 的指数差与最前的几个权重单元
  …
-   → 等片 q 的行 → 写进 LDS → b → [q ≤ 2] 发读片 q+1 的行与指数差；[q = 3] 发读本 wave 各行的通道因子
+   → 等片 q 的行 → 写进 LDS → 有字还是哨兵：本 wave 重读这片的行、写进 LDS，直到没有（有界，超时置入口错误位）→ b
+   → [q ≤ 2] 发读片 q+1 的行与指数差；[q = 3] 发读本 wave 各行的通道因子
  …
-     等 W(q,j) → 解码 → MFMA 进部分和…
-     → 从 LDS 读行的组 j scale → acc = fma(部分和, 组 scale, acc)（f32）
+     等 W(q,j) → 解码 → MFMA 接着本片的累加链（2 个 N16 块 × 有效的 M16 块 × 组 4 条 / 尾 2 条）| 发读后面在途数之外的下一个单元（跨片不断）
+   → 从 LDS 读行 scale → acc = fma(本片的点积, 行 scale, acc)（f32）
```

</details>

<details><summary>Ⓓ 常量 · Pro（8 卡、I 384 = 3 个整组、没有尾组）：本卡 896 列，每块 7 个 WG；K = 8 片 × 3 个单元；行距 400 B</summary>

```diff
~ 「常量：Flash 」→「常量：Pro 」
~ 「本卡 1280 列」→「本卡 896 列」
~ 「K = 4 片 × 5 个单元（片 q = 卡 q 的 I 切片 = 4 个 128 组 + 64 尾）」→「K = 8 片 × 3 个单元（片 q = 卡 q 的 I 切片 = 3 个 128 组）」
~ 「for 片 q = 0 … 3」→「for 片 q = 0 … 7」
~ 「[q ≤ 2]」→「[q ≤ 6]」
~ 「[q = 3]」→「[q = 7]」
~ 「for 单元 j = 0 … 4（j ≤ 3：组 j，每 lane 读 16 B；j = 4：片的 64-K 尾，每 lane 读 8 B）」→「for 单元 j = 0 … 2（组 j，每 lane 读 16 B）」
~ 「组 4 条 / 尾 2 条」→「组 4 条」
~ 「routes [行, 1280]」→「routes [行, 896]」
```

</details>

<details><summary>Ⓔ 块 64（Pro） · Pro 的块 64：仍是每 WG 4 个 wave、128 列，每块 7 个 WG</summary>

```diff
~ 「块 32（S ≤ 2）」→「块 64（S ≤ 4）」
~ 「一个 WG = 32 行 × 128 列」→「一个 WG = 64 行 × 128 列」
```

</details>

<details><summary>Ⓕ 每 wave 4 个 N16 · Flash AR 的块 32 到 M136（表行 (4, 4, 4)，叠在 Ⓒ 上）：一个 WG 32 行 × 256 列、每 wave 4 个 N16 块 = 2 对，同块 5 个 WG；每对一条累加链，片内先走完第 0 对的 5 个单元再走第 1 对</summary>

```diff
~ 「一个 WG = 32 行 × 128 列（4 个 wave 各管 2 个 N16 块）」→「一个 WG = 32 行 × 256 列（4 个 wave 各管 4 个 N16 块 = 2 对）」
~ 「权重在途 2 个单元（每 wave 4 个 64-K 步的读）」→「权重在途 2 个（对, 单元）（每 wave 4 个 64-K 步的读）」
  …
-   for 单元 j = 0 … 4（j ≤ 3：组 j，每 lane 读 16 B；j = 4：片的 64-K 尾，每 lane 读 8 B）
-     等 W(q,j) → 解码 → MFMA 接着本片的累加链（2 个 N16 块 × 有效的 M16 块 × 组 4 条 / 尾 2 条）| 发读后面在途数之外的下一个单元（跨片不断）
-   → 从 LDS 读行 scale → acc = fma(本片的点积, 行 scale, acc)（f32）
+   for 对 u = 0 … 1（N16 块 2u、2u+1）
+     for 单元 j = 0 … 4（j ≤ 3：组 j，每 lane 读 16 B；j = 4：片的 64-K 尾，每 lane 读 8 B）
+       等 W(q,u,j) → 解码 → MFMA 接着本对在本片的累加链（2 个 N16 块 × 有效的 M16 块 × 组 4 条 / 尾 2 条）| 发读后面在途数之外的下一个（对, 单元）（跨对、跨片不断）
+     → 从 LDS 读行 scale → 本对的 acc = fma(本片的点积, 行 scale, acc)（f32）
```

</details>

- **关键设计**：H 切只写本卡 `H`/`W` 列的路由行，跨卡改成 `mid` 全收集（每行 `I` 字节量级）加本卡列的 token 和：Down 的 `K` 从 `I` 变 `W·I`，每条路由不再写回、读回整 `H` 的 partial（功耗墙下的能量大头），Flash DP `M_r` 512 bench 1.032×（对 TP 排法）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **等「下一块所在段」**：本块末行所在的 128 B 缓存线可能跨进下一块（落地按紧凑行，块界不对齐缓存线），要整条线落地才读得对；先到的段先算、与后面段的拷贝重叠。依据：同一条 SDMA 队列的段按序落地（每段 COPY 后紧跟 FENCE），下一块所在段的旗到了，本块所在段必然已到。
- **DP 按组、AR 按行**：DP 的 `mid` 按 1×128 组量化（与 prefill 同一种量化，Down 在 K 循环里逐单元乘组 scale，w2h 的整 `K` 通道因子最后乘一次）；AR 在同一份 w2h 上按片乘行 scale（与 `row_quant_fp8` 逐位相同的行量化，AR 不经 SDMA、不计段）。
- **每片整片搬进 LDS**：一片的行被块里的 4 个 wave 共用；一块的落地行要放得进 LDS（档表契约「a block's landing rows in LDS」）。
- **Down H 分工**（表行的三元组）：Flash 块 16 / 32 为 (4, 2, 4)（每 WG 128 列），块 32 到 M136 为 (4, 4, 4)（每 WG 256 列，寄存器 247 → 2，M 65–136 每块的 WG 少一半），块 64 为 (8, 2, 8)（每 WG 256 列、8 个 wave）；MTP 块 64 的 (4, 2, 4) 慢 3–5%；Pro 的 DP 与 AR 三种块都是 (4, 2, 4)（896 列 = 7 × 128，每 WG 只能 128 列）；Pro AR 试过在途 8：全面慢（M128 0.948、M192 0.944，TP 耗时 ÷ 本实现）。
- **AR 的落地区**：查到哨兵就整片重读（有界）；Pro AR 一块要等 8 张卡写来的 `mid`，块 64 寄存器 272 个、每 SIMD 1 个 wave；按 Spec 推广到 8 卡不改 Flash 配置上编出的 ISA。
- 逐 kernel（Pro DP `M_r` 8）：Down 98.8 µs（对冻结时的 TP 排法）→ 102.5 µs；按 Spec 推广到 8 卡不改 Flash 的 Down H 块 16 / 32 / 64 的 ISA。

</details>

#### B. prefill 大行 tile

- **用在哪**：DP prefill 档的 ④（[3.5 A](#a-prefill-的全收集与推送)）：每个列组一次 launch，标签 `a8w4_down_lm{128,256}_rs_bn{256,128}_cXY`（`lm128` / `lm256` = 每项 128 / 256 行，`bn` 后是列块宽，`_cXY` = 从第 X 个列块起的 Y 个列块）。Flash 与 MTP：`down_lm*_rs_bn256_c04` → `_c41`（256 列块 0–3、4）；Pro：`down_lm*_rs_bn256_c03` → `_bn128_c61`（256 列块 0–2、128 列块 6）。
- **输入 → 输出**：全收集的落地槽（槽 q = 卡 q 的 `I` 切片，按排序行，64 行一块：FP8 后接 [组][64] 的组 scale，组内按行交错，3.2 C）、本卡的 w2h → `routes` bf16 `[行数, 本卡列]`（按排序行，已乘组 scale）。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>行 tile 256，256 列块</td><td>Flash <code>M_r</code> ≥ 4097、MTP ≥ 1537</td><td>1，常驻（LDS）</td><td>256 → 2</td><td>48 KiB</td><td>一项 = 同一 expert 至多 4 个排序块（256 行）× 256 列，K 每步 128</td><td>8（两组各 4 个）</td><td>2 → 2</td><td>2×4（两组各管每个 M64 包的一半行；组内每 wave 64 列）</td><td>128 行 × 64 列</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP（P 4） · 主路径</summary><pre>常量：K = 2304 = 18 个 K128 步，按 1×128 组重排（每卡 4 个整 128 组各占一个 K128 步，4 个 64 尾组两两并进最后 2 步；w2 同序）；一项 = 256 行（4 个 M64 包 p）× 256 列；
     阶段 s = 4·kb + p，共 72 个；8 个 wave：组 g 管每个 M64 包的第 16g..16g+15、32+16g..47+16g 行（两个 M16 行组），wave w 管 64 列（4 个 N16）
序言（每个 WG，常驻到本 XCD 的项取完）
  读第一项的 tile、expert → 发读它 K128 步 0 的 权重块 → 等 → 解码写进 LDS
  → 等第一项各行所在段的旗（各对端 SDMA 已落地；有上限，超时置入口错误位）→ 发读第一项阶段 0–1 的 mid 包与阶段 0 的组 scale
for 每一项
  mid 包 0 写进 LDS 环 → b → [组 1] 再 b（从此比组 0 晚一个 b）
  for s = 0 … 71（kb = s / 4，p = s % 4）
    内存部分（优先级 0）
      [s ≤ 70] mid 包 s+1 写进 LDS 环的另一槽
      | [p = 0] 从 LDS 读 K128 步 kb 的 W 进寄存器（整块持有到 p = 3）
      | [p = 2、3] K128 步 kb+1 的 权重块（p = 0、1 发的读）解码后写进 LDS
      | 从 LDS 读 mid 包 s（2 个 K64 × 2 个 M16 行组）
      | [s = 0、1、2] 下一项的 tile、expert、权重描述符、段旗
      | [s = 68] 等下一项各行所在段的旗（有上限）
      | 读阶段 s+1 本包两个行组的组 scale（每组一次 8 B：第 r、r+32 行相邻；过了本项是下一项的）
      | 发读 mid 包 s+2（过了本项就是下一项的）
      | [p = 0、1] 发读 K128 步 kb+1 的权重块（每 wave 1 块：16 个 W 行 × 128 K，每 lane 16 B）
      | [s = 71] 发读本项 256 列的通道因子
    → 等 LDS → b
    计算部分（优先级 0）
      [p = 0，kb &gt; 0] tile 不足 P 块时，上一 K128 步末包的待并单元按块数选位并进累加器
      → 32 条 MFMA 分 4 个单元（1 个 M16 行组 × 2 个 N16 × 本组的 K；尾组的两步 8 个单元、各一个 K64）：单元先进部分累加器，
        每条 MFMA 后把上一单元的 1–2 个元素并进累加器（acc = fma(部分, 组 scale, acc)，项的 K128 步 0 用乘；栅栏 + 空 asm 钉住）
    → b
  [组 0] 补一次 b（两组重新对齐）
  本项最后一个待并单元并进累加器（不足 P 块的先按块数选位）
  → 本项的收尾（两组同时，没有 MFMA）：× 通道因子 → bf16 → 写进 mid 环里本 wave 的 2 KiB → 同一 wave 读回整行 → 写 routes
  → 等 LDS → b（下一项的 mid 包 0–1、K128 步 0 的 W 与阶段 0 的组 scale 这时已在途）</pre></details></td></tr>
<tr><td>行 tile 128，256 列块</td><td>Flash <code>M_r</code> 1121–4096、MTP 961–1536</td><td>同上</td><td>196 / 195 → 2</td><td>64 KiB</td><td>同一 expert 至多 2 个排序块（128 行）× 256 列</td><td>8</td><td>2 → 2</td><td>同上</td><td>64 行 × 64 列</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP（P 2） · 主路径 + Ⓐ 行 tile 128</summary><pre>常量：K = 2304 = 18 个 K128 步，按 1×128 组重排（每卡 4 个整 128 组各占一个 K128 步，4 个 64 尾组两两并进最后 2 步；w2 同序）；一项 = 128 行（2 个 M64 包 p）× 256 列； ◀Ⓐ
     阶段 s = 2·kb + p，共 36 个；8 个 wave：组 g 管每个 M64 包的第 16g..16g+15、32+16g..47+16g 行（两个 M16 行组），wave w 管 64 列（4 个 N16） ◀Ⓐ
序言（每个 WG，常驻到本 XCD 的项取完）
  读第一项的 tile、expert → 发读它 K128 步 0 的 权重块 → 等 → 解码写进 LDS
  → 等第一项各行所在段的旗（各对端 SDMA 已落地；有上限，超时置入口错误位）→ 发读第一项阶段 0–2 的 mid 包与阶段 0 的组 scale ◀Ⓐ
for 每一项（上一项的收尾在本项的 K128 步 0 里） ◀Ⓐ
  mid 包 0 写进 LDS 环 → b → [组 1] 再 b（从此比组 0 晚一个 b）
  for s = 0 … 35（kb = s / 2，p = s % 2） ◀Ⓐ
    内存部分（优先级 0）
      [s ≤ 34] mid 包 s+1 写进 LDS 环的另一槽 ◀Ⓐ
      | [p = 0] 从 LDS 读 K128 步 kb 的 W 进寄存器（整块持有到 p = 1） ◀Ⓐ
      | [p = 1] K128 步 kb+1 的 权重块（p = 0 发的读）解码后写进 LDS ◀Ⓐ
      | 从 LDS 读 mid 包 s（2 个 K64 × 2 个 M16 行组）
      | [s = 0、1、2] 下一项的 tile、expert、权重描述符、段旗
      | [s = 31] 等下一项各行所在段的旗（有上限） ◀Ⓐ
      | 读阶段 s+1 本包两个行组的组 scale（每组一次 8 B：第 r、r+32 行相邻；过了本项是下一项的）
      | 发读 mid 包 s+3（过了本项就是下一项的） ◀Ⓐ
      | [p = 0] 发读 K128 步 kb+1 的权重块（每 wave 2 块：16 个 W 行 × 128 K，每 lane 16 B） ◀Ⓐ
      | [s = 35] 发读本项 256 列的通道因子 ◀Ⓐ
      | [kb = 0] 上一项 M64 包 p 的收尾：× 通道因子 → bf16 → 经 LDS 转成整行 → 写 routes ◀Ⓐ
    → 等 LDS → b
    计算部分（优先级 0）
      [p = 0，kb &gt; 0] tile 不足 P 块时，上一 K128 步末包的待并单元按块数选位并进累加器
      → 32 条 MFMA 分 4 个单元（1 个 M16 行组 × 2 个 N16 × 本组的 K；尾组的两步 8 个单元、各一个 K64）：单元先进部分累加器，
        每条 MFMA 后把上一单元的 1–2 个元素并进累加器（acc = fma(部分, 组 scale, acc)，项的 K128 步 0 用乘；栅栏 + 空 asm 钉住）
    → b
  [组 0] 补一次 b（两组重新对齐）
  本项最后一个待并单元并进累加器（不足 P 块的先按块数选位）
  → 等 LDS → b ◀Ⓐ
收尾 ◀Ⓐ
  最后一项的收尾：× 通道因子 → bf16 → 经 LDS 转成整行 → 写 routes ◀Ⓐ</pre></details></td></tr>
<tr><td>Pro 行 tile 128</td><td>Pro <code>M_r</code> 577–1152（列组 0 / 1）</td><td>同上</td><td>190 / 130 → 2 / 3</td><td>64 / 40 KiB</td><td>128 行 × 256 / 128 列</td><td>8</td><td>2 → 2</td><td>同上</td><td>64 行 × 64 / 32 列</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro DP（P 2，列组 0） · 主路径 + Ⓐ 行 tile 128 + Ⓓ 常量</summary><pre>常量：K = 3072 = 24 个 K128 步（每卡 3 个整 128 组各占一个 K128 步，没有尾组：自然序；w2 同序；落地槽每槽一个 64 位基址）；一项 = 128 行（2 个 M64 包 p）× 256 列； ◀ⒶⒹ
     阶段 s = 2·kb + p，共 48 个；8 个 wave：组 g 管每个 M64 包的第 16g..16g+15、32+16g..47+16g 行（两个 M16 行组），wave w 管 64 列（4 个 N16） ◀ⒶⒹ
序言（每个 WG，常驻到本 XCD 的项取完）
  读第一项的 tile、expert → 发读它 K128 步 0 的 权重块 → 等 → 解码写进 LDS
  → 等第一项各行所在段的旗（各对端 SDMA 已落地；有上限，超时置入口错误位）→ 发读第一项阶段 0–2 的 mid 包与阶段 0 的组 scale ◀Ⓐ
for 每一项（上一项的收尾在本项的 K128 步 0 里） ◀Ⓐ
  mid 包 0 写进 LDS 环 → b → [组 1] 再 b（从此比组 0 晚一个 b）
  for s = 0 … 47（kb = s / 2，p = s % 2） ◀ⒶⒹ
    内存部分（优先级 0）
      [s ≤ 46] mid 包 s+1 写进 LDS 环的另一槽 ◀ⒶⒹ
      | [p = 0] 从 LDS 读 K128 步 kb 的 W 进寄存器（整块持有到 p = 1） ◀Ⓐ
      | [p = 1] K128 步 kb+1 的 权重块（p = 0 发的读）解码后写进 LDS ◀Ⓐ
      | 从 LDS 读 mid 包 s（2 个 K64 × 2 个 M16 行组）
      | [s = 0、1、2] 下一项的 tile、expert、权重描述符、段旗
      | [s = 43] 等下一项各行所在段的旗（有上限） ◀ⒶⒹ
      | 读阶段 s+1 本包两个行组的组 scale（每组一次 8 B：第 r、r+32 行相邻；过了本项是下一项的）
      | 发读 mid 包 s+3（过了本项就是下一项的） ◀Ⓐ
      | [p = 0] 发读 K128 步 kb+1 的权重块（每 wave 2 块：16 个 W 行 × 128 K，每 lane 16 B） ◀Ⓐ
      | [s = 47] 发读本项 256 列的通道因子 ◀ⒶⒹ
      | [kb = 0] 上一项 M64 包 p 的收尾：× 通道因子 → bf16 → 经 LDS 转成整行 → 写 routes ◀Ⓐ
    → 等 LDS → b
    计算部分（优先级 0）
      [p = 0，kb &gt; 0] tile 不足 P 块时，上一 K128 步末包的待并单元按块数选位并进累加器
      → 32 条 MFMA 分 4 个单元（1 个 M16 行组 × 2 个 N16 × 本组的 K；没有尾组）：单元先进部分累加器， ◀Ⓓ
        每条 MFMA 后把上一单元的 1 个元素并进累加器（acc = fma(部分, 组 scale, acc)，项的 K128 步 0 用乘；栅栏 + 空 asm 钉住） ◀Ⓓ
    → b
  [组 0] 补一次 b（两组重新对齐）
  本项最后一个待并单元并进累加器（不足 P 块的先按块数选位）
  → 等 LDS → b ◀Ⓐ
收尾 ◀Ⓐ
  最后一项的收尾：× 通道因子 → bf16 → 经 LDS 转成整行 → 写 routes ◀Ⓐ</pre></details><details><summary>完整流程 · Pro DP（P 2，列组 1） · 主路径 + Ⓐ 行 tile 128 + Ⓑ 128 列块 + Ⓓ 常量</summary><pre>常量：K = 3072 = 24 个 K128 步（每卡 3 个整 128 组各占一个 K128 步，没有尾组：自然序；w2 同序；落地槽每槽一个 64 位基址）；一项 = 128 行（2 个 M64 包 p）× 128 列； ◀ⒶⒷⒹ
     阶段 s = 2·kb + p，共 48 个；8 个 wave：组 g 管每个 M64 包的第 16g..16g+15、32+16g..47+16g 行（两个 M16 行组），wave w 管 32 列（2 个 N16），每 K128 步合计发读 1 个权重块（256 列块是 2 个） ◀ⒶⒷⒹ
序言（每个 WG，常驻到本 XCD 的项取完）
  读第一项的 tile、expert → 发读它 K128 步 0 的 权重块 → 等 → 解码写进 LDS
  → 等第一项各行所在段的旗（各对端 SDMA 已落地；有上限，超时置入口错误位）→ 发读第一项阶段 0–2 的 mid 包与阶段 0 的组 scale ◀Ⓐ
for 每一项（上一项的收尾在本项的 K128 步 0 里） ◀Ⓐ
  mid 包 0 写进 LDS 环 → b → [组 1] 再 b（从此比组 0 晚一个 b）
  for s = 0 … 47（kb = s / 2，p = s % 2） ◀ⒶⒹ
    内存部分（优先级 0）
      [s ≤ 46] mid 包 s+1 写进 LDS 环的另一槽 ◀ⒶⒹ
      | [p = 0] 从 LDS 读 K128 步 kb 的 W 进寄存器（整块持有到 p = 1） ◀Ⓐ
      | [p = 1] K128 步 kb+1 的 权重块（p = 0 发的读）解码后写进 LDS ◀Ⓐ
      | 从 LDS 读 mid 包 s（2 个 K64 × 2 个 M16 行组）
      | [s = 0、1、2] 下一项的 tile、expert、权重描述符、段旗
      | [s = 43] 等下一项各行所在段的旗（有上限） ◀ⒶⒹ
      | 读阶段 s+1 本包两个行组的组 scale（每组一次 8 B：第 r、r+32 行相邻；过了本项是下一项的）
      | 发读 mid 包 s+3（过了本项就是下一项的） ◀Ⓐ
      | [p = 0] 发读 K128 步 kb+1 的权重块（每 wave 2 块：16 个 W 行 × 128 K，每 lane 16 B） ◀Ⓐ
      | [s = 47] 发读本项 128 列的通道因子 ◀ⒶⒷⒹ
      | [kb = 0] 上一项 M64 包 p 的收尾：× 通道因子 → bf16 → 经 LDS 转成整行 → 写 routes ◀Ⓐ
    → 等 LDS → b
    计算部分（优先级 0）
      [p = 0，kb &gt; 0] tile 不足 P 块时，上一 K128 步末包的待并单元按块数选位并进累加器
      → 16 条 MFMA 分 2 个单元（1 个 M16 行组 × 2 个 N16 × 本组的 K；没有尾组）：单元先进部分累加器， ◀ⒷⒹ
        每条 MFMA 后把上一单元的 1 个元素并进累加器（acc = fma(部分, 组 scale, acc)，项的 K128 步 0 用乘；栅栏 + 空 asm 钉住） ◀Ⓓ
    → b
  [组 0] 补一次 b（两组重新对齐）
  本项最后一个待并单元并进累加器（不足 P 块的先按块数选位）
  → 等 LDS → b ◀Ⓐ
收尾 ◀Ⓐ
  最后一项的收尾：× 通道因子 → bf16 → 经 LDS 转成整行 → 写 routes ◀Ⓐ</pre></details></td></tr>
<tr><td>Pro 行 tile 256</td><td>Pro <code>M_r</code> ≥ 1153（列组 0 / 1）</td><td>同上</td><td>256 / 160 → 2 / 3</td><td>48 / 32 KiB</td><td>256 行 × 256 / 128 列</td><td>8</td><td>2 → 2</td><td>同上</td><td>128 行 × 64 / 32 列</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro DP（P 4，列组 0） · 主路径 + Ⓒ 常量</summary><pre>常量：K = 3072 = 24 个 K128 步（每卡 3 个整 128 组各占一个 K128 步，没有尾组：自然序；w2 同序；落地槽每槽一个 64 位基址）；一项 = 256 行（4 个 M64 包 p）× 256 列； ◀Ⓒ
     阶段 s = 4·kb + p，共 96 个；8 个 wave：组 g 管每个 M64 包的第 16g..16g+15、32+16g..47+16g 行（两个 M16 行组），wave w 管 64 列（4 个 N16） ◀Ⓒ
序言（每个 WG，常驻到本 XCD 的项取完）
  读第一项的 tile、expert → 发读它 K128 步 0 的 权重块 → 等 → 解码写进 LDS
  → 等第一项各行所在段的旗（各对端 SDMA 已落地；有上限，超时置入口错误位）→ 发读第一项阶段 0–1 的 mid 包与阶段 0 的组 scale
for 每一项
  mid 包 0 写进 LDS 环 → b → [组 1] 再 b（从此比组 0 晚一个 b）
  for s = 0 … 95（kb = s / 4，p = s % 4） ◀Ⓒ
    内存部分（优先级 0）
      [s ≤ 94] mid 包 s+1 写进 LDS 环的另一槽 ◀Ⓒ
      | [p = 0] 从 LDS 读 K128 步 kb 的 W 进寄存器（整块持有到 p = 3）
      | [p = 2、3] K128 步 kb+1 的 权重块（p = 0、1 发的读）解码后写进 LDS
      | 从 LDS 读 mid 包 s（2 个 K64 × 2 个 M16 行组）
      | [s = 0、1、2] 下一项的 tile、expert、权重描述符、段旗
      | [s = 92] 等下一项各行所在段的旗（有上限） ◀Ⓒ
      | 读阶段 s+1 本包两个行组的组 scale（每组一次 8 B：第 r、r+32 行相邻；过了本项是下一项的）
      | 发读 mid 包 s+2（过了本项就是下一项的）
      | [p = 0、1] 发读 K128 步 kb+1 的权重块（每 wave 1 块：16 个 W 行 × 128 K，每 lane 16 B）
      | [s = 95] 发读本项 256 列的通道因子 ◀Ⓒ
    → 等 LDS → b
    计算部分（优先级 0）
      [p = 0，kb &gt; 0] tile 不足 P 块时，上一 K128 步末包的待并单元按块数选位并进累加器
      → 32 条 MFMA 分 4 个单元（1 个 M16 行组 × 2 个 N16 × 本组的 K；没有尾组）：单元先进部分累加器， ◀Ⓒ
        每条 MFMA 后把上一单元的 1 个元素并进累加器（acc = fma(部分, 组 scale, acc)，项的 K128 步 0 用乘；栅栏 + 空 asm 钉住） ◀Ⓒ
    → b
  [组 0] 补一次 b（两组重新对齐）
  本项最后一个待并单元并进累加器（不足 P 块的先按块数选位）
  → 本项的收尾（两组同时，没有 MFMA）：× 通道因子 → bf16 → 写进 mid 环里本 wave 的 2 KiB → 同一 wave 读回整行 → 写 routes
  → 等 LDS → b（下一项的 mid 包 0–1、K128 步 0 的 W 与阶段 0 的组 scale 这时已在途）</pre></details><details><summary>完整流程 · Pro DP（P 4，列组 1） · 主路径 + Ⓑ 128 列块 + Ⓒ 常量</summary><pre>常量：K = 3072 = 24 个 K128 步（每卡 3 个整 128 组各占一个 K128 步，没有尾组：自然序；w2 同序；落地槽每槽一个 64 位基址）；一项 = 256 行（4 个 M64 包 p）× 128 列； ◀ⒷⒸ
     阶段 s = 4·kb + p，共 96 个；8 个 wave：组 g 管每个 M64 包的第 16g..16g+15、32+16g..47+16g 行（两个 M16 行组），wave w 管 32 列（2 个 N16），每 K128 步合计发读 1 个权重块（256 列块是 2 个） ◀ⒷⒸ
序言（每个 WG，常驻到本 XCD 的项取完）
  读第一项的 tile、expert → 发读它 K128 步 0 的 权重块 → 等 → 解码写进 LDS
  → 等第一项各行所在段的旗（各对端 SDMA 已落地；有上限，超时置入口错误位）→ 发读第一项阶段 0–1 的 mid 包与阶段 0 的组 scale
for 每一项
  mid 包 0 写进 LDS 环 → b → [组 1] 再 b（从此比组 0 晚一个 b）
  for s = 0 … 95（kb = s / 4，p = s % 4） ◀Ⓒ
    内存部分（优先级 0）
      [s ≤ 94] mid 包 s+1 写进 LDS 环的另一槽 ◀Ⓒ
      | [p = 0] 从 LDS 读 K128 步 kb 的 W 进寄存器（整块持有到 p = 3）
      | [p = 2、3] K128 步 kb+1 的 权重块（p = 0、1 发的读）解码后写进 LDS
      | 从 LDS 读 mid 包 s（2 个 K64 × 2 个 M16 行组）
      | [s = 0、1、2] 下一项的 tile、expert、权重描述符、段旗
      | [s = 92] 等下一项各行所在段的旗（有上限） ◀Ⓒ
      | 读阶段 s+1 本包两个行组的组 scale（每组一次 8 B：第 r、r+32 行相邻；过了本项是下一项的）
      | 发读 mid 包 s+2（过了本项就是下一项的）
      | [p = 0、1] 发读 K128 步 kb+1 的权重块（每 wave 1 块：16 个 W 行 × 128 K，每 lane 16 B）
      | [s = 95] 发读本项 128 列的通道因子 ◀ⒷⒸ
    → 等 LDS → b
    计算部分（优先级 0）
      [p = 0，kb &gt; 0] tile 不足 P 块时，上一 K128 步末包的待并单元按块数选位并进累加器
      → 16 条 MFMA 分 2 个单元（1 个 M16 行组 × 2 个 N16 × 本组的 K；没有尾组）：单元先进部分累加器， ◀ⒷⒸ
        每条 MFMA 后把上一单元的 1 个元素并进累加器（acc = fma(部分, 组 scale, acc)，项的 K128 步 0 用乘；栅栏 + 空 asm 钉住） ◀Ⓒ
    → b
  [组 0] 补一次 b（两组重新对齐）
  本项最后一个待并单元并进累加器（不足 P 块的先按块数选位）
  → 本项的收尾（两组同时，没有 MFMA）：× 通道因子 → bf16 → 写进 mid 环里本 wave 的 2 KiB → 同一 wave 读回整行 → 写 routes
  → 等 LDS → b（下一项的 mid 包 0–1、K128 步 0 的 W 与阶段 0 的组 scale 这时已在途）</pre></details></td></tr>
</tbody>
</table>

  - grid = CU 数（304），常驻一轮；项 = 行 tile × 本列组的一个列块，同一行 tile 的列块相邻，每 CU 数 ÷ XCD 数项一块轮流分给各 XCD（mid 在 XCD 的 L2 里复用），XCD 内的 WG 每隔那么多项取一项。末两组列块宽相同时（Flash、MTP）末组只算整轮：行 tile 数除以 304 的余数那几个 tile 的末组列块挪到前一组的项尾；行 tile 由 `lm_tiles` 在设备上从排序结果切。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Flash `M_r` 8192（行 tile 256，947 个行 tile；列组 4 / 1 个列块） | 304 | 304 | 1 | 一轮常驻：每 WG 约 12.6 / 3 项 |
  | Flash `M_r` 4096（行 tile 128，951 个行 tile） | 304 | 304 | 1 | 一轮常驻：每 WG 约 12.6 / 3 项 |
  | Pro `M_r` 4096（行 tile 256） | 304 | 304 | 1 | 一轮常驻 |

- **数据放置**：mid 按排序行连续（全收集按排序行落地）：一个 M64 包 = 64 行 × 128 K 的 FP8（8 KiB），提前 2 个阶段（行 tile 128 为 3 个）发读进寄存器，再写进 LDS 两槽环；W 每个 K128 步一块（256 行 × 128 K），8 个 wave 各发 2 个权重块的读、解码成 FP8 写进 LDS，下一步的第一个阶段每个 wave 把自己 64 列的整块读进寄存器、各包共用；每阶段提前读下一阶段的组 scale（每组一次 8 B，第 r、r+32 行），单元先进部分累加器再并进累加器；收尾：行 tile 256 在项末借 mid 环，行 tile 128 摊进下一项的 K128 步 0（第三块 LDS）。
- **流水线**（一个 WG；两组 wave 每个阶段分内存、计算两部分，组 1 晚一个 b，一组算时另一组搬；下图是 Flash 的行 tile 256）：

```text
常量：K = 2304 = 18 个 K128 步，按 1×128 组重排（每卡 4 个整 128 组各占一个 K128 步，4 个 64 尾组两两并进最后 2 步；w2 同序）；一项 = 256 行（4 个 M64 包 p）× 256 列；
     阶段 s = 4·kb + p，共 72 个；8 个 wave：组 g 管每个 M64 包的第 16g..16g+15、32+16g..47+16g 行（两个 M16 行组），wave w 管 64 列（4 个 N16）
序言（每个 WG，常驻到本 XCD 的项取完）
  读第一项的 tile、expert → 发读它 K128 步 0 的 权重块 → 等 → 解码写进 LDS
  → 等第一项各行所在段的旗（各对端 SDMA 已落地；有上限，超时置入口错误位）→ 发读第一项阶段 0–1 的 mid 包与阶段 0 的组 scale
for 每一项
  mid 包 0 写进 LDS 环 → b → [组 1] 再 b（从此比组 0 晚一个 b）
  for s = 0 … 71（kb = s / 4，p = s % 4）
    内存部分（优先级 0）
      [s ≤ 70] mid 包 s+1 写进 LDS 环的另一槽
      | [p = 0] 从 LDS 读 K128 步 kb 的 W 进寄存器（整块持有到 p = 3）
      | [p = 2、3] K128 步 kb+1 的 权重块（p = 0、1 发的读）解码后写进 LDS
      | 从 LDS 读 mid 包 s（2 个 K64 × 2 个 M16 行组）
      | [s = 0、1、2] 下一项的 tile、expert、权重描述符、段旗
      | [s = 68] 等下一项各行所在段的旗（有上限）
      | 读阶段 s+1 本包两个行组的组 scale（每组一次 8 B：第 r、r+32 行相邻；过了本项是下一项的）
      | 发读 mid 包 s+2（过了本项就是下一项的）
      | [p = 0、1] 发读 K128 步 kb+1 的权重块（每 wave 1 块：16 个 W 行 × 128 K，每 lane 16 B）
      | [s = 71] 发读本项 256 列的通道因子
    → 等 LDS → b
    计算部分（优先级 0）
      [p = 0，kb > 0] tile 不足 P 块时，上一 K128 步末包的待并单元按块数选位并进累加器
      → 32 条 MFMA 分 4 个单元（1 个 M16 行组 × 2 个 N16 × 本组的 K；尾组的两步 8 个单元、各一个 K64）：单元先进部分累加器，
        每条 MFMA 后把上一单元的 1–2 个元素并进累加器（acc = fma(部分, 组 scale, acc)，项的 K128 步 0 用乘；栅栏 + 空 asm 钉住）
    → b
  [组 0] 补一次 b（两组重新对齐）
  本项最后一个待并单元并进累加器（不足 P 块的先按块数选位）
  → 本项的收尾（两组同时，没有 MFMA）：× 通道因子 → bf16 → 写进 mid 环里本 wave 的 2 KiB → 同一 wave 读回整行 → 写 routes
  → 等 LDS → b（下一项的 mid 包 0–1、K128 步 0 的 W 与阶段 0 的组 scale 这时已在途）
```

记号：`→` 必要先后；`|` 穿插、不定精确顺序；`b` = WG barrier；内存 / 计算部分 = 一个阶段的两半，两组 wave 错开一个 b，都在优先级 0（3.2 C 的计算部分是 3；Down 取 0 的理由在折叠「1×128 组 scale 的合并」）；单元 = 1 个 M16 行组 × 2 个 N16 × 一组的 K（先进部分累加器，再乘组 scale 并进累加器）；mid 包 = 一个阶段的 64 行 × 128 K 的 `mid`（1.2「包、环」）；`[条件]` = 只在条件成立时做。

<details><summary>Ⓐ 行 tile 128 · Flash 的 M_r 1121–4096、MTP 的 961–1536、Pro 的 577–1152（P 2）：一项 128 行（2 个 M64 包），每个 K128 步 2 个阶段，每 wave 的 2 个权重块都在 p = 0 发读、p = 1 解码写进 LDS；mid 提前 3 个阶段；上一项的收尾摊进本项 K128 步 0 的内存部分（暂存在第三块 LDS），项末只并进末单元</summary>

```diff
~ 「256 行（4 个 M64 包 p）」→「128 行（2 个 M64 包 p）」
~ 「阶段 s = 4·kb + p，共 72 个」→「阶段 s = 2·kb + p，共 36 个」
~ 「阶段 0–1 的 mid 包」→「阶段 0–2 的 mid 包」
~ 「for 每一项」→「for 每一项（上一项的收尾在本项的 K128 步 0 里）」
~ 「for s = 0 … 71（kb = s / 4，p = s % 4）」→「for s = 0 … 35（kb = s / 2，p = s % 2）」
~ 「[s ≤ 70]」→「[s ≤ 34]」
~ 「（整块持有到 p = 3）」→「（整块持有到 p = 1）」
~ 「[p = 2、3] K128 步 kb+1 的 权重块（p = 0、1 发的读）」→「[p = 1] K128 步 kb+1 的 权重块（p = 0 发的读）」
~ 「[s = 68]」→「[s = 31]」
~ 「发读 mid 包 s+2」→「发读 mid 包 s+3」
~ 「[p = 0、1] 发读 K128 步 kb+1 的权重块（每 wave 1 块」→「[p = 0] 发读 K128 步 kb+1 的权重块（每 wave 2 块」
~ 「[s = 71]」→「[s = 35]」
  …
        | [s = 71] 发读本项 256 列的通道因子
+       | [kb = 0] 上一项 M64 包 p 的收尾：× 通道因子 → bf16 → 经 LDS 转成整行 → 写 routes
  …
    本项最后一个待并单元并进累加器（不足 P 块的先按块数选位）
-   → 本项的收尾（两组同时，没有 MFMA）：× 通道因子 → bf16 → 写进 mid 环里本 wave 的 2 KiB → 同一 wave 读回整行 → 写 routes
-   → 等 LDS → b（下一项的 mid 包 0–1、K128 步 0 的 W 与阶段 0 的组 scale 这时已在途）
+   → 等 LDS → b
+ 收尾
+   最后一项的收尾：× 通道因子 → bf16 → 经 LDS 转成整行 → 写 routes
```

</details>

<details><summary>Ⓑ 128 列块 · Pro 的末个列组（c61）：一项 × 128 列，每 wave 管 32 列（2 个 N16）、每 K128 步合计发读 1 个权重块，每阶段 16 条 MFMA 分 2 个单元</summary>

```diff
~ 「× 256 列；」→「× 128 列；」
~ 「wave w 管 64 列（4 个 N16）」→「wave w 管 32 列（2 个 N16），每 K128 步合计发读 1 个权重块（256 列块是 2 个）」
~ 「本项 256 列的通道因子」→「本项 128 列的通道因子」
~ 「32 条 MFMA 分 4 个单元」→「16 条 MFMA 分 2 个单元」
```

</details>

<details><summary>Ⓒ 常量 · Pro 的行 tile 256（M_r ≥ 1153）：K 是 8 卡 × 3 个整 128 组 = 24 个 K128 步、没有尾组（自然序），每项 96 个阶段，每条 MFMA 后只并进 1 个元素；落地槽每槽一个 64 位基址</summary>

```diff
~ 「K = 2304 = 18 个 K128 步，按 1×128 组重排（每卡 4 个整 128 组各占一个 K128 步，4 个 64 尾组两两并进最后 2 步；w2 同序）」→「K = 3072 = 24 个 K128 步（每卡 3 个整 128 组各占一个 K128 步，没有尾组：自然序；w2 同序；落地槽每槽一个 64 位基址）」
~ 「共 72 个」→「共 96 个」
~ 「for s = 0 … 71」→「for s = 0 … 95」
~ 「[s ≤ 70]」→「[s ≤ 94]」
~ 「[s = 68]」→「[s = 92]」
~ 「[s = 71]」→「[s = 95]」
~ 「（1 个 M16 行组 × 2 个 N16 × 本组的 K；尾组的两步 8 个单元、各一个 K64）」→「（1 个 M16 行组 × 2 个 N16 × 本组的 K；没有尾组）」
~ 「每条 MFMA 后把上一单元的 1–2 个元素并进累加器」→「每条 MFMA 后把上一单元的 1 个元素并进累加器」
```

</details>

<details><summary>Ⓓ 常量 · Pro 的行 tile 128（M_r 577–1152，叠在 Ⓐ 上）：K 24 个 K128 步、没有尾组，每项 48 个阶段，每条 MFMA 后只并进 1 个元素</summary>

```diff
~ 「K = 2304 = 18 个 K128 步，按 1×128 组重排（每卡 4 个整 128 组各占一个 K128 步，4 个 64 尾组两两并进最后 2 步；w2 同序）」→「K = 3072 = 24 个 K128 步（每卡 3 个整 128 组各占一个 K128 步，没有尾组：自然序；w2 同序；落地槽每槽一个 64 位基址）」
~ 「共 36 个」→「共 48 个」
~ 「for s = 0 … 35」→「for s = 0 … 47」
~ 「[s ≤ 34]」→「[s ≤ 46]」
~ 「[s = 31]」→「[s = 43]」
~ 「[s = 35]」→「[s = 47]」
~ 「（1 个 M16 行组 × 2 个 N16 × 本组的 K；尾组的两步 8 个单元、各一个 K64）」→「（1 个 M16 行组 × 2 个 N16 × 本组的 K；没有尾组）」
~ 「每条 MFMA 后把上一单元的 1–2 个元素并进累加器」→「每条 MFMA 后把上一单元的 1 个元素并进累加器」
```

</details>

- **关键设计**：一项 256 行 × 256 列、算完整个 `K`：每条 W 读喂的 MFMA 是 `Down_tp`（M64 块）的 4 倍，跨卡只剩 token 和：单卡对 `Down_tp` 的计算体快 1.28–1.32×（`M_r` 8192，稳态，单卡原型）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **来源**：hybrid-eval large_M 的 K 循环（两组 wave 乒乓、W 整块持有、mid 两槽环）。mid 按排序行连续是前提：按路由取行时 K 循环被访存等待卡住（vmcnt 8.1% 对 0.9%），只快 1.11–1.15×。
- **为什么每个阶段一个 b 够**（三块 LDS 的生命周期，照 down_lm 的代码读出；每个内存部分末尾先等本 wave 的 LDS 读写完成再 b，计算部分末尾也 b）：项开头组 1 多一个 b（图里「[组 1] 再 b」），从此比组 0 晚一个 b；组 0 的内存部分 s 对着组 1 的计算部分 s−1，组 0 的计算部分 s 对着组 1 的内存部分 s。项末组 0 补一个 b（「[组 0] 补一次 b」）让两组对齐，再做收尾、取下一项：

  ```text
  b 之间      │ 时段 1      │ 时段 2      │ 时段 3        │ 时段 4
  组 0        │ 内存 s      │ 计算 s      │ 内存 s+1      │ 计算 s+1
  组 1        │ 计算 s−1    │ 内存 s      │ 计算 s        │ 内存 s+1
  ```

  | 缓冲（大小） | 谁写、何时 | 谁读、何时 | 为什么一个 b 够 |
  |---|---|---|---|
  | mid 环（16 KiB：两槽，每槽一个 mid 包 = 64 行 × 128 K 的 FP8） | 包 s+1 写进槽 (s+1) mod 2：每个 wave 写 8 行（每线程 16 B；组 0 写第 0–31 行、组 1 写 32–63 行），各在自己的内存部分 s 写 | 包 s 在内存部分 s 读进寄存器：组 0 读第 0–15、32–47 行，组 1 读 16–31、48–63 行 | 槽 (s+1) mod 2 上次装的是包 s−1：组 1 在它的内存 s−1 读完，那个时段末的 b 正是组 0 内存 s（写这个槽）开始前的 b；组 1 在内存 s 写它那一半时，组 0 早在内存 s−1 读完。写好的包 s+1：组 1 写的一半在它内存 s 末的 b 之后才轮到组 0 的内存 s+1 读，组 0 写的一半隔三个 b 才被组 1 读 |
  | W 块（256 列块 32 KiB：K128 步 kb 解码后的 256 行 × 128 K；128 列块 16 KiB） | K128 步 kb+1 的权重块：每个 wave 解码、写自己的 1–2 块（16 行 × 128 K），行 tile 256 在 p = 2、3（读在 p = 0、1 发），行 tile 128 在 p = 1（读在 p = 0 发） | p = 0 每个 wave 把自己 64 列的整块读进寄存器（32 个），整个 K128 步持有；两组同号的 wave 读同一段列 | 组 1 在它的内存部分 4kb（行 tile 128：2kb）读完旧块，那个时段末的 b 之后组 0 才进入写新块的内存部分（行 tile 128 正好隔一个 b，行 tile 256 隔三个）；组 1 写完新块到组 0 下一步 p = 0 再读之间隔一个 b |
  | 收尾暂存（行 tile 128：第三块 LDS，每 wave 2 KiB 共 16 KiB；行 tile 256 借 mid 环） | 本 wave 把上一项（或本项）的 bf16 结果按 16 行写进自己那块 | 同一个 wave 按整行读回、写 `routes` | 同一个 wave 写了再读，不要 b；借 mid 环时在项末：组 0 先补一个 b 让两组对齐（此时两组都读完了最后一包），暂存后等 LDS 再 b，下一项才往槽 0 写包 0 |

  累加器只有一份（寄存器）：行 tile 128 上一项包 p 的收尾放在下一项 K128 步 0 的内存部分 p，赶在同一阶段的计算部分重新初始化这两个 M16 行组的累加器之前。下一项各行的段旗在 s = 68（行 tile 128 为 31）等，比第一次发读下一项的 mid 包早两个阶段；为什么早两个阶段依据未记录。
- **1×128 组 scale 的合并**：K 重排（每卡整组各占一个 K128 步，尾组两两并进最后 `W`/2 步；w2 同序重排，建层时做），单元 = 1 个 M16 行组 × 2 个 N16 × 一组 K，部分累加器 2 槽，下一单元每条 MFMA 后并进 1–2 个元素（项的 K128 步 0 用乘），调度屏障 + 空 asm 钉住次序。试过按片一个 scale（行 scale 版：片界重标定占 4–6%）与按 K 步链式重标定的分块 scale（慢 16–53%），都不用。计算部分的优先级取 0：3 → 0 在行 tile 128 快 5%、256 快 1–2%（并进的 FMA 与另一组内存部分的 W 解码争 VALU 发射口）。
- **P 按批**：每个 expert 的排序块少时行 tile 256 一半是空包，用行 tile 128（Flash 4096 换 256 层内慢 2.2%；MTP、Pro 的界见 1.4 折叠的表）；空包跳过 MFMA。
- **列组**：Down 按列组分 2 次 launch，前一组的推送拷贝压在后一组的 C 与 X 下（3.5 A）；末组 1 个列块，露出的尾巴短；再多分一组就多一次 launch 的收尾（4 / 1 对 3 / 2、3 / 1 / 1 同窗 bench 1.009 / 1.017×）。Pro 的 256 × 3 + 128 × 1 对 128 × 6 + 128 × 1 快 1–6%（256 列块每 K128 步的 LDS 读写与 MFMA 之比更好）。
- **整轮**：每 40 项一块时一个 XCD 两三块，38 个 WG 要多跑一轮；38 项一块、末组的余数 tile 挪进前组，末组正好 3 轮：Flash 末组 8192 445 → 352 µs，同窗 bench 1.009×。
- 整轮的规则：n_extra = tile 数 mod CU 数；「extra」组把下一个列块的最后 n_extra 个 tile 追加成自己的项（追加的第 j 项是 tile n_tiles − n_extra + j），「trim」的末组（只 1 个列块）去掉这些 tile，剩下的项数正好是 CU 数的整数倍。
- 一项的行至多跨 2 段（tile ≤ 4 块、一段 64 块）：lane 0 … 2(`W` − 1) − 1 各读一个（对端卡, 段）的段旗，要 2(`W` − 1) ≤ 64。
- 越界不跳过、做成无害（同 3.2 C）：末项预取自己，tile 块数之外的包重读第一包的行。
- 切行 tile 的 kernel 输出 tiles int32[i] = 首排序块 | 块数 << 24（1 … P 个同 expert 的相邻块，按块序），tile 数 int32[1] 留在设备上给 Down 读，不经主机同步。
- **行 tile 256 去溢出**：mid 的行偏移改成标量、scale 的地址拆成不变的 lane 偏移 + 标量，再靠 mid 提前 2 个阶段、收尾放在项末压到 256 个、0 溢出。
- **消融**（Pro，2048，256 列块）：W 不经 LDS −45%、MFMA 减半 −18%、不做并进 −5%、不解码 −3%：瓶颈是 W 的 LDS 往返；三种去掉 / 减少 W LDS 往返的写法都更慢（每 wave 自读自解 +12%、LDS 存 FP4 原样由读者解码 +9%、一半解码挪进计算部分 +9%）；约束：K 到 MFMA 的划分不能改（Flash 逐位）。
- **32 位偏移**：落地槽每槽一个寻址描述符（64 位基址，槽内 rows × 落地行）；按排序行的 Down 输出 `[rows, 本卡列]` bf16 受 32 位偏移限，所以 DP 的 `max_local_tokens` 有上限（Flash 33946）。
- ATT（Pro `M_r` 4096）：256 列块稳态 MFMA 忙约 69%（包 0 的内存部分 12 条 LDS 读受 LDS 带宽限、包 1 有 64 条 W 解码 VALU），128 列块 42%；Down 两个列组合计 549 / 565 TFLOPS（2048 / 4096）。

</details>

### 3.5 跨卡求和

⑤ 的做法按档与模式分（选法见 [1.4](#14-分档边界与确定性) 的表）：decode 档在整层单 kernel 的出口里（[3.2 A](#a-整层单-kernel)）；DP 的 prefill 与 stream 档是全收集与推送（A、B）；AR 的 stream 档是落地与拼列（C）。

#### A. prefill 的全收集与推送

- **用在哪**：DP 的 prefill 档（Flash `M_r` ≥ 1121、MTP ≥ 961、Pro ≥ 577）的整条流程：x 与 `mid` 由 SDMA 全收集，Down 按列组算本卡列，每个列组的对端 token 和推给 home 卡，Y 拼列、加 shared。标签见 [README 3.1](README.md#31-分档与跨卡求和) 的路径表。
- **输入 → 输出**：本卡 `x` 行与路由 → 每卡收齐 `W` 张卡的 `mid`（落地槽，按排序行；排序是确定性的，各卡排序行号相同）→ 本卡列的全部路由（3.4 B）→ 按 token 加 → 推给 home 卡 → home 写 `out` `[M_r, H]`：卡 q 推来的块就是 home 卡 token 在卡 q 那 `H`/`W` 列的最终和（拼列，不是跨卡相加），每列再 f32 加本地 shared、舍入一次。
- **任务划分**（按 kernel，一行一个）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>x 定序 <code>xag_order</code></td><td>本卡行量化之后</td><td>全卡 1 个 WG</td><td>47 → 8（MTP 32）</td><td>2.1 KiB</td><td>本卡全部 token</td><td>16</td><td>4</td><td>不按输出切</td><td>每线程每轮 4 个 token</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP · 主路径</summary><pre>常量：W = 4，M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）；本卡 1280 列 = 5 个 256 列块，分 2 个列组（列块 0–3、4）；3 条 SDMA 队列
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号排序（同号内次序不定） → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存）
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；3 条队列各写：每段 [POLL 段计数 = 5 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e
  → Gate/Up（3.2 C）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 A）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down（3.4 B）：每项读行之前等它各行所在段在各对端的段旗
    → X：对端卡每个 token 的 6 条路由行 × 路由权重（Down 已乘组 scale），按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块
    → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = e]
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 3 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared
SDMA（3 条队列，各到一张对端卡；队列内按序）
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details><details><summary>完整流程 · Pro DP · 主路径 + Ⓐ Pro</summary><pre>常量：W = 8，M_r = 4096（全部 32768 个 token）；本卡 896 列 = 3 个 256 列块 + 1 个 128 列块，分 2 个列组；7 条 SDMA 队列 ◀Ⓐ
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号排序（同号内次序不定） → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：7 条队列各写 [COPY 576 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存） ◀Ⓐ
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；7 条队列各写：每段 [POLL 段计数 = 3 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e ◀Ⓐ
  → Gate/Up（3.2 C）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 A）
  for 列组 g = 0 … 1（256 列块 0–2 / 128 列块 6） ◀Ⓐ
    Down（3.4 B）：每项读行之前等它各行所在段在各对端的段旗
    → [g = 0] 侧流等本组 Down 的事件 → 侧流上 X 与推送 0（排在 shared Down GEMM 之后），与列组 1 的 Down 并行 ◀Ⓐ
    → [g = 1] 主流等侧流 → X → 推送 1 ◀Ⓐ
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 7 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared ◀Ⓐ
SDMA（7 条队列，各到一张对端卡；队列内按序） ◀Ⓐ
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details></td></tr>
<tr><td>x 全收集发包 <code>xag_sdma</code></td><td>定序、按序排好之后</td><td>全卡 1 个 WG</td><td>30 → 8</td><td>0</td><td><code>W</code> − 1 条 SDMA 队列 × 本卡行的各段</td><td><code>W</code></td><td>1 / 2</td><td>不按输出切</td><td>wave k（k &lt; <code>W</code> − 1）给到 rank + 1 + k 号卡的队列写包</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP · 主路径</summary><pre>常量：W = 4，M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）；本卡 1280 列 = 5 个 256 列块，分 2 个列组（列块 0–3、4）；3 条 SDMA 队列
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号排序（同号内次序不定） → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存）
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；3 条队列各写：每段 [POLL 段计数 = 5 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e
  → Gate/Up（3.2 C）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 A）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down（3.4 B）：每项读行之前等它各行所在段在各对端的段旗
    → X：对端卡每个 token 的 6 条路由行 × 路由权重（Down 已乘组 scale），按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块
    → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = e]
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 3 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared
SDMA（3 条队列，各到一张对端卡；队列内按序）
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details><details><summary>完整流程 · Pro DP · 主路径 + Ⓐ Pro</summary><pre>常量：W = 8，M_r = 4096（全部 32768 个 token）；本卡 896 列 = 3 个 256 列块 + 1 个 128 列块，分 2 个列组；7 条 SDMA 队列 ◀Ⓐ
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号排序（同号内次序不定） → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：7 条队列各写 [COPY 576 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存） ◀Ⓐ
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；7 条队列各写：每段 [POLL 段计数 = 3 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e ◀Ⓐ
  → Gate/Up（3.2 C）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 A）
  for 列组 g = 0 … 1（256 列块 0–2 / 128 列块 6） ◀Ⓐ
    Down（3.4 B）：每项读行之前等它各行所在段在各对端的段旗
    → [g = 0] 侧流等本组 Down 的事件 → 侧流上 X 与推送 0（排在 shared Down GEMM 之后），与列组 1 的 Down 并行 ◀Ⓐ
    → [g = 1] 主流等侧流 → X → 推送 1 ◀Ⓐ
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 7 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared ◀Ⓐ
SDMA（7 条队列，各到一张对端卡；队列内按序） ◀Ⓐ
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details></td></tr>
<tr><td><code>mid</code> 全收集发包 <code>midag_sdma</code></td><td>Gate/Up 之前</td><td>全卡 1 个 WG</td><td>44 → 8</td><td>0</td><td><code>W</code> − 1 条队列 × 全部段</td><td><code>W</code></td><td>1 / 2</td><td>不按输出切</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP · 主路径</summary><pre>常量：W = 4，M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）；本卡 1280 列 = 5 个 256 列块，分 2 个列组（列块 0–3、4）；3 条 SDMA 队列
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号排序（同号内次序不定） → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存）
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；3 条队列各写：每段 [POLL 段计数 = 5 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e
  → Gate/Up（3.2 C）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 A）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down（3.4 B）：每项读行之前等它各行所在段在各对端的段旗
    → X：对端卡每个 token 的 6 条路由行 × 路由权重（Down 已乘组 scale），按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块
    → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = e]
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 3 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared
SDMA（3 条队列，各到一张对端卡；队列内按序）
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details><details><summary>完整流程 · Pro DP · 主路径 + Ⓐ Pro</summary><pre>常量：W = 8，M_r = 4096（全部 32768 个 token）；本卡 896 列 = 3 个 256 列块 + 1 个 128 列块，分 2 个列组；7 条 SDMA 队列 ◀Ⓐ
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号排序（同号内次序不定） → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：7 条队列各写 [COPY 576 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存） ◀Ⓐ
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；7 条队列各写：每段 [POLL 段计数 = 3 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e ◀Ⓐ
  → Gate/Up（3.2 C）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 A）
  for 列组 g = 0 … 1（256 列块 0–2 / 128 列块 6） ◀Ⓐ
    Down（3.4 B）：每项读行之前等它各行所在段在各对端的段旗
    → [g = 0] 侧流等本组 Down 的事件 → 侧流上 X 与推送 0（排在 shared Down GEMM 之后），与列组 1 的 Down 并行 ◀Ⓐ
    → [g = 1] 主流等侧流 → X → 推送 1 ◀Ⓐ
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 7 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared ◀Ⓐ
SDMA（7 条队列，各到一张对端卡；队列内按序） ◀Ⓐ
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details></td></tr>
<tr><td>切行 tile <code>lm_tiles</code></td><td>Gate/Up 之后</td><td>全卡 1 个 WG</td><td>15 → 8</td><td>6.0 KiB（MTP 3.0）</td><td>全部排序块</td><td>4</td><td>1</td><td>不按输出切</td><td>每线程几个排序块</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP · 主路径</summary><pre>常量：W = 4，M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）；本卡 1280 列 = 5 个 256 列块，分 2 个列组（列块 0–3、4）；3 条 SDMA 队列
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号排序（同号内次序不定） → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存）
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；3 条队列各写：每段 [POLL 段计数 = 5 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e
  → Gate/Up（3.2 C）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 A）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down（3.4 B）：每项读行之前等它各行所在段在各对端的段旗
    → X：对端卡每个 token 的 6 条路由行 × 路由权重（Down 已乘组 scale），按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块
    → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = e]
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 3 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared
SDMA（3 条队列，各到一张对端卡；队列内按序）
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details><details><summary>完整流程 · Pro DP · 主路径 + Ⓐ Pro</summary><pre>常量：W = 8，M_r = 4096（全部 32768 个 token）；本卡 896 列 = 3 个 256 列块 + 1 个 128 列块，分 2 个列组；7 条 SDMA 队列 ◀Ⓐ
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号排序（同号内次序不定） → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：7 条队列各写 [COPY 576 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存） ◀Ⓐ
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；7 条队列各写：每段 [POLL 段计数 = 3 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e ◀Ⓐ
  → Gate/Up（3.2 C）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 A）
  for 列组 g = 0 … 1（256 列块 0–2 / 128 列块 6） ◀Ⓐ
    Down（3.4 B）：每项读行之前等它各行所在段在各对端的段旗
    → [g = 0] 侧流等本组 Down 的事件 → 侧流上 X 与推送 0（排在 shared Down GEMM 之后），与列组 1 的 Down 并行 ◀Ⓐ
    → [g = 1] 主流等侧流 → X → 推送 1 ◀Ⓐ
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 7 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared ◀Ⓐ
SDMA（7 条队列，各到一张对端卡；队列内按序） ◀Ⓐ
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details></td></tr>
<tr><td>求和 X <code>route_sum_h_wt_rs_c*</code></td><td>每个列组一个，紧跟它的 Down；只算对端卡的 token</td><td>8（wave 上限）</td><td>63 → 8（MTP 45）</td><td>0</td><td>每线程一个 token 的 8 列，一轮 256 个线程、跨步取</td><td>4</td><td>1 → 8</td><td>不按输出切</td><td>每 lane 8 列，跨步循环</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP · 主路径</summary><pre>常量：W = 4，M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）；本卡 1280 列 = 5 个 256 列块，分 2 个列组（列块 0–3、4）；3 条 SDMA 队列
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号排序（同号内次序不定） → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存）
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；3 条队列各写：每段 [POLL 段计数 = 5 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e
  → Gate/Up（3.2 C）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 A）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down（3.4 B）：每项读行之前等它各行所在段在各对端的段旗
    → X：对端卡每个 token 的 6 条路由行 × 路由权重（Down 已乘组 scale），按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块
    → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = e]
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 3 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared
SDMA（3 条队列，各到一张对端卡；队列内按序）
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details><details><summary>完整流程 · Pro DP · 主路径 + Ⓐ Pro</summary><pre>常量：W = 8，M_r = 4096（全部 32768 个 token）；本卡 896 列 = 3 个 256 列块 + 1 个 128 列块，分 2 个列组；7 条 SDMA 队列 ◀Ⓐ
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号排序（同号内次序不定） → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：7 条队列各写 [COPY 576 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存） ◀Ⓐ
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；7 条队列各写：每段 [POLL 段计数 = 3 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e ◀Ⓐ
  → Gate/Up（3.2 C）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 A）
  for 列组 g = 0 … 1（256 列块 0–2 / 128 列块 6） ◀Ⓐ
    Down（3.4 B）：每项读行之前等它各行所在段在各对端的段旗
    → [g = 0] 侧流等本组 Down 的事件 → 侧流上 X 与推送 0（排在 shared Down GEMM 之后），与列组 1 的 Down 并行 ◀Ⓐ
    → [g = 1] 主流等侧流 → X → 推送 1 ◀Ⓐ
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 7 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared ◀Ⓐ
SDMA（7 条队列，各到一张对端卡；队列内按序） ◀Ⓐ
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details></td></tr>
<tr><td>推送 <code>sum_push[_g1]</code></td><td>每个列组一个，紧跟它的 X</td><td>全卡 1 个 WG</td><td>16 → 8</td><td>0</td><td><code>W</code> − 1 条队列 × 本组列的 <code>W</code> − 1 个 home 块（每块按 4 MiB 分包）</td><td><code>W</code></td><td>1 / 2</td><td>不按输出切</td><td>wave k 给第 k 条队列写包</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP · 主路径</summary><pre>常量：W = 4，M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）；本卡 1280 列 = 5 个 256 列块，分 2 个列组（列块 0–3、4）；3 条 SDMA 队列
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号排序（同号内次序不定） → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存）
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；3 条队列各写：每段 [POLL 段计数 = 5 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e
  → Gate/Up（3.2 C）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 A）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down（3.4 B）：每项读行之前等它各行所在段在各对端的段旗
    → X：对端卡每个 token 的 6 条路由行 × 路由权重（Down 已乘组 scale），按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块
    → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = e]
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 3 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared
SDMA（3 条队列，各到一张对端卡；队列内按序）
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details><details><summary>完整流程 · Pro DP · 主路径 + Ⓐ Pro</summary><pre>常量：W = 8，M_r = 4096（全部 32768 个 token）；本卡 896 列 = 3 个 256 列块 + 1 个 128 列块，分 2 个列组；7 条 SDMA 队列 ◀Ⓐ
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号排序（同号内次序不定） → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：7 条队列各写 [COPY 576 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存） ◀Ⓐ
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；7 条队列各写：每段 [POLL 段计数 = 3 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e ◀Ⓐ
  → Gate/Up（3.2 C）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 A）
  for 列组 g = 0 … 1（256 列块 0–2 / 128 列块 6） ◀Ⓐ
    Down（3.4 B）：每项读行之前等它各行所在段在各对端的段旗
    → [g = 0] 侧流等本组 Down 的事件 → 侧流上 X 与推送 0（排在 shared Down GEMM 之后），与列组 1 的 Down 并行 ◀Ⓐ
    → [g = 1] 主流等侧流 → X → 推送 1 ◀Ⓐ
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 7 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared ◀Ⓐ
SDMA（7 条队列，各到一张对端卡；队列内按序） ◀Ⓐ
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details></td></tr>
<tr><td>相加 Y <code>hsplit_y</code></td><td>最后一次推送之后</td><td>7（寄存器）</td><td>72 → 7（MTP 55 → 8）</td><td>0</td><td>先本卡 token 的本卡列（同 X 的路由和 + shared），再逐列组：本卡 token 的 8 列 × <code>W</code> − 1 个对端</td><td>4</td><td>1 → 7</td><td>不按输出切</td><td>每 lane 8 列，跨步循环；每组前 wave 0 等旗</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP · 主路径</summary><pre>常量：W = 4，M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）；本卡 1280 列 = 5 个 256 列块，分 2 个列组（列块 0–3、4）；3 条 SDMA 队列
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号排序（同号内次序不定） → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存）
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；3 条队列各写：每段 [POLL 段计数 = 5 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e
  → Gate/Up（3.2 C）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 A）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down（3.4 B）：每项读行之前等它各行所在段在各对端的段旗
    → X：对端卡每个 token 的 6 条路由行 × 路由权重（Down 已乘组 scale），按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块
    → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = e]
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 3 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared
SDMA（3 条队列，各到一张对端卡；队列内按序）
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details><details><summary>完整流程 · Pro DP · 主路径 + Ⓐ Pro</summary><pre>常量：W = 8，M_r = 4096（全部 32768 个 token）；本卡 896 列 = 3 个 256 列块 + 1 个 128 列块，分 2 个列组；7 条 SDMA 队列 ◀Ⓐ
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号排序（同号内次序不定） → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：7 条队列各写 [COPY 576 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存） ◀Ⓐ
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；7 条队列各写：每段 [POLL 段计数 = 3 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e ◀Ⓐ
  → Gate/Up（3.2 C）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 A）
  for 列组 g = 0 … 1（256 列块 0–2 / 128 列块 6） ◀Ⓐ
    Down（3.4 B）：每项读行之前等它各行所在段在各对端的段旗
    → [g = 0] 侧流等本组 Down 的事件 → 侧流上 X 与推送 0（排在 shared Down GEMM 之后），与列组 1 的 Down 并行 ◀Ⓐ
    → [g = 1] 主流等侧流 → X → 推送 1 ◀Ⓐ
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 7 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared ◀Ⓐ
SDMA（7 条队列，各到一张对端卡；队列内按序） ◀Ⓐ
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details></td></tr>
</tbody>
</table>

  - grid = 发包、推送、定序、切行 tile 各 1 个 WG；X、Y 各 4 × CU 数个 WG（MI300X 1216，与 `M` 无关）；Gate/Up 与 Down 见 3.2 C、3.4 B。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Flash `M_r` 8192 的 X，列组 0（1024 列） | 1216 | 1216 | 4 | 一轮；每个线程约 10 次（3 张对端卡的 24576 个 token × 128 个 8 列） |
  | Flash `M_r` 8192 的 Y | 1216 | 1216 | 4 | 一轮 |

- **数据放置**：落地槽、段计数与旗、推送落地块都在对称工作区（不缓存）；落地槽每卡 `W` 个槽，按 64 个排序行一块（块内 64 行 FP8 后接 [组][64] 的 f32 组 scale，组内按行交错，3.2 C），一段是连续字节、一次 SDMA 拷贝；X 的结果先写进本卡常驻的 stage（写穿），推送从它拷走；shared 与 C 共用一块 `routes`（侧流的 shared Down GEMM 写它后面的 `M_r` 行，Y 当 shared 读）。
- **流水线**（主流按序发 kernel；SDMA 与主流并行；下图是 Flash `M_r` 8192）：

```text
常量：W = 4，M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）；本卡 1280 列 = 5 个 256 列块，分 2 个列组（列块 0–3、4）；3 条 SDMA 队列
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号排序（同号内次序不定） → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存）
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；3 条队列各写：每段 [POLL 段计数 = 5 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e
  → Gate/Up（3.2 C）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 A）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down（3.4 B）：每项读行之前等它各行所在段在各对端的段旗
    → X：对端卡每个 token 的 6 条路由行 × 路由权重（Down 已乘组 scale），按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块
    → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = e]
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 3 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared
SDMA（3 条队列，各到一张对端卡；队列内按序）
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1
```

记号：`→` 同一条流（或队列）上的先后；POLL / COPY / FENCE = SDMA 包：轮询到期望值 / 拷贝 / 写旗；段 = 64 个排序块；列组 = 一次 Down launch 管的列块；home = token 所在的卡；e = 本次调用的旗值（存的 epoch + 1，2.3 折叠「本调用的 H 切 epoch」）。

<details><summary>Ⓐ Pro · Pro DP 的 prefill 档（8 卡）：7 条 SDMA 队列，x 段 576 行，每段 POLL 3 组的计数；本卡 896 列分成 3 个 256 列块与 1 个 128 列块两组；末组列块比前一组窄、自成一轮，非末组的 X 与推送挪到侧流上、与下一组 Down 并行（末组的 X 之前主流等侧流：推送共用一组 SDMA 队列，一次只能一个提交者）</summary>

```diff
~ 「W = 4，M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）；本卡 1280 列 = 5 个 256 列块，分 2 个列组（列块 0–3、4）；3 条 SDMA 队列」→「W = 8，M_r = 4096（全部 32768 个 token）；本卡 896 列 = 3 个 256 列块 + 1 个 128 列块，分 2 个列组；7 条 SDMA 队列」
~ 「3 条队列」→「7 条队列」
~ 「COPY 768 行」→「COPY 576 行」
~ 「POLL 段计数 = 5 × 段内块数」→「POLL 段计数 = 3 × 段内块数」
~ 「3 张对端卡」→「7 张对端卡」
~ 「（列块 0–3 / 4）」→「（256 列块 0–2 / 128 列块 6）」
-     → X：对端卡每个 token 的 6 条路由行 × 路由权重（Down 已乘组 scale），按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块
-     → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = e]
+     → [g = 0] 侧流等本组 Down 的事件 → 侧流上 X 与推送 0（排在 shared Down GEMM 之后），与列组 1 的 Down 并行
+     → [g = 1] 主流等侧流 → X → 推送 1
```

</details>

- **等待与重叠**：x 全收集与入口、排序同时进行；Gate/Up 每项只等它的 expert 要的 x 行（3.2 C），所以排序后就起步、与链路受限的拷贝重叠；`mid` 全收集按段压在 Gate/Up 下；Down 每项读行前等这些行所在段的段旗，先到的段先算；推送 0 的拷贝压在列组 1 的 Down + X 下；Y 先算本卡 token 的本卡列，再逐列组等推送旗。
- **关键设计**：跨卡只推本卡列的 token 和（Flash `M_r` 8192 每链 21 MB），全收集藏在 Gate/Up 下：Flash `M_r` 8192 整层 1.074×、背靠背 1.072×、能量少 7.3%（同窗对 `Down_tp` 版）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **列组的 X 与推送放哪**：Pro 的末组列块（128）比前一组（256）窄、自成一轮，非末组的 X 与推送挪到侧流、与下一组 Down 并行：`M_r` 2048 快约 2%；Flash 与 MTP 两组列块同宽，末组 Down 只是截短的一轮，盖不住 X0（单跑 175 µs、并行时 386 µs）与推送 0 的拷贝，Y 等推送：挪到侧流时 Flash `M_r` 8192 慢 6.5%、2048 慢 3.8%，所以留在主流、紧跟本组 Down。
- **整层时间线**（Flash `M_r` 8192 背靠背，卡 1 的中位「起 → 止」，µs）：入口与排序 1 → 459；Gate/Up 460 → 3234（侧流的 shared 中间步被常驻的 Gate/Up 饿到它结束）；切行 tile 3229 → 3246；列组 0 的 Down 3257 → 4603（侧流 shared Down GEMM 3263 → 4886）；X0 4594 → 4773；推送 0 约 8 µs；列组 1 的 Down 4782 → 5155；X1 5158 → 5194；Y 5207 → 5494。Y 的时长四卡不等（118–307 µs），差的主要是等对端推送落地。
- **跨卡关键链**（推断：按队列与等待关系推出，没有测每张卡的起止）：各卡跑同样的活，整次时间由最慢的卡定。

```text
最慢卡 r  Gate/Up 末几项写完 → 末几段的段计数凑齐 → 队列 r→q 拷完这几段 → 卡 q 的段旗
各卡 q    列组 0 的 Down 末几项等卡 r 的末几段段旗 → X0 → 推送 0 → 列组 1 的 Down → X1 → 推送 1 → 等侧流 → Y
最慢卡 r  … → X1 → 推送 1 进队列 r→q（队列内按序：x 各段 → mid 各段 → 推送 0 → 推送 1）→ 卡 q 的推送旗 1 → 卡 q 的 Y 收尾
```

  整次 ≈ 最慢卡走到推送 1 + 推送 1 的拷贝 + 收方 Y 剩下的部分；最慢卡自己的 Y 几乎不用等（对端的推送早已落地）。记录里的佐证（旧测，同一条流程的以前版本）：Flash `M_r` 8192 背靠背四卡 Y 的时长 118 / 287 / 307 / 263 µs（bench 235 / 259 / 112 / 144，`M_r` 2048 背靠背 114 / 189 / 156 / 132），各卡 Y 的工作量相同；SDMA 的拷贝不在 profiler 里，只能从 Y 的等待推，哪张卡最慢、各卡推送 1 何时落地都没有测。Pro `M_r` 2048（8 卡，逐 kernel 取最慢卡）：卡 2、3 的 Gate/Up 恒慢约 8%（x 已到齐时也慢，判为硬件差），Y 加等最慢卡 30–300 µs。
- **段 = 64 个排序块**（约 2.4 MB）：SDMA 的拷贝单位，也是 Gate/Up 计数、Down 等旗的单位；为什么取 64 依据未记录。x 段 768 行（Pro 576）：一段是一个 COPY 包（≤ 4 MiB）。
- **组 scale 对行 scale**（同窗 3 份，层内）：`M_r` 8192 bench 1.010×、背靠背 1.028×、能量少 2.1%；现行整体（1×128、排序两次 launch、Down 整轮、列组 4 / 1）对行 scale 版配一次 launch 的排序、列组 3 / 1 / 1：8192 bench 1.049×、背靠背 1.067×。
- **前端是瓶颈**（Pro `M_r` 4096）：前端约 0.6–0.9 ms 受 x 全收集限（每个对端约 29 MB）；把入口与 shared 链挪前、挪后的三种排法都更慢。
- x 定序按 token 的最小 routed expert 分组（全屏蔽的 token 键为 `E`），同一键内的次序由 LDS 原子取位、不确定；结果正确不依赖它。排列 xperm（int64 [`m_max`/`W`]，给主流的索引拷贝用）常驻工作区：若每次调用自己分配，它会在 gather 执行之前被释放，块可能分给侧流随后写的张量。
- 落地槽建时清零一次：Gate/Up 不写的字节（填充行、行里组 scale 之后的字节）保持 0，不是旧内存。

</details>

#### B. stream 档 DP 的全收集与推送

- **用在哪**：DP 的 stream 档（Flash `M_r` 5–1120、MTP 5–960、Pro 3–576）的整条流程：入口并排序（3.1 A）→ Gate/Up 收尾量化、SDMA 边算边全收集 `mid`（3.2 B）→ Down H（3.4 A）→ 路由和 X `a8w4_route_sum_h_s` → 推送 `a8w4_sum_push` → 相加 Y `a8w4_hsplit_y_s`；小批同样走 X → 推送 → Y。
- **输入 → 输出**：同 3.5 A，按紧凑行落地、只一次推送（stream 档一次推本卡全部列），shared 是末条路由（不在侧流）。
- **任务划分**（按 kernel；入口、Gate/Up 与 Down H 见各自的卡片）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>求和 X <code>route_sum_h_s</code></td><td>Down H 之后；只算对端卡的 token</td><td>8（wave 上限）</td><td>63 → 8（MTP 40）</td><td>0</td><td>每线程一个 token 的 8 列，跨步取</td><td>4</td><td>1 → 8</td><td>不按输出切</td><td>每 lane 8 列，跨步循环</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP · 主路径</summary><pre>常量：W = 4，M_r = 256（全部 1024 个 token × 7 条路由）；块 32，约 416 个非空排序块 = 13 段（每段 32 块）；本卡 1280 列；3 条 SDMA 队列
主流
  入口并确定性排序（3.1 A）：推的 WG 先写穿本卡路由、置路由旗，再量化本卡 x 行、整行写穿各卡收件箱；排序 WG 等齐路由旗 → 确定性排序 → 写每块的紧凑起点；排序 WG 0 清零段计数
  → Gate/Up（3.2 B）：发包 WG 取 e = 存的 epoch + 1，写 3 条队列的包：每段 [POLL 段计数 = 9 × 段内块数 → COPY 本卡槽里这段的紧凑行 → FENCE 对端段旗 = e]，写完存回 e；
     计算 WG 收尾按 1×128 组量化，FP8 与组 scale 按紧凑行写穿进本卡落地槽 → 段计数 + 1
  → Down H（3.4 A）：每块等 3 张对端「下一块所在段」的段旗 → 本卡列 → routes [行, 1280]
  → X：对端卡每个 token 的 7 条路由行按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块（本卡 token 留给 Y）
  → 推送：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 = e]
  → Y：本卡 token 的本卡列 = 7 条路由行之和 → out；wave 0 有界等待 3 张对端卡的推送旗 → b → 推来的列写进 out
SDMA（3 条队列，各到一张对端卡；队列内按序）
  全收集的各段（POLL 到齐才拷）→ 推送</pre></details><details><summary>完整流程 · Pro DP · 主路径 + Ⓐ Pro</summary><pre>常量：W = 8，M_r = 128（全部 1024 个 token × 7 条路由）；块 32；本卡 896 列；7 条 SDMA 队列 ◀Ⓐ
主流
  入口并确定性排序（3.1 A）：推的 WG 先写穿本卡路由、置路由旗，再量化本卡 x 行、整行写穿各卡收件箱；排序 WG 等齐路由旗 → 确定性排序 → 写每块的紧凑起点；排序 WG 0 清零段计数
  → Gate/Up（3.2 B）：发包 WG 取 e = 存的 epoch + 1，写 7 条队列的包：每段 [POLL 段计数 = 6 × 段内块数 → COPY 本卡槽里这段的紧凑行 → FENCE 对端段旗 = e]，写完存回 e； ◀Ⓐ
     计算 WG 收尾按 1×128 组量化，FP8 与组 scale 按紧凑行写穿进本卡落地槽 → 段计数 + 1
  → Down H（3.4 A）：每块等 7 张对端「下一块所在段」的段旗 → 本卡列 → routes [行, 896] ◀Ⓐ
  → X：对端卡每个 token 的 7 条路由行按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块（本卡 token 留给 Y）
  → 推送：7 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 = e] ◀Ⓐ
  → Y：本卡 token 的本卡列 = 7 条路由行之和 → out；wave 0 有界等待 7 张对端卡的推送旗 → b → 推来的列写进 out ◀Ⓐ
SDMA（7 条队列，各到一张对端卡；队列内按序） ◀Ⓐ
  全收集的各段（POLL 到齐才拷）→ 推送</pre></details></td></tr>
<tr><td>推送 <code>sum_push</code></td><td>X 之后</td><td>全卡 1 个 WG</td><td>16 → 8</td><td>0</td><td><code>W</code> − 1 条队列 × 本卡列的 <code>W</code> − 1 个 home 块</td><td><code>W</code></td><td>1 / 2</td><td>不按输出切</td><td>wave k 给第 k 条队列写包</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP · 主路径</summary><pre>常量：W = 4，M_r = 256（全部 1024 个 token × 7 条路由）；块 32，约 416 个非空排序块 = 13 段（每段 32 块）；本卡 1280 列；3 条 SDMA 队列
主流
  入口并确定性排序（3.1 A）：推的 WG 先写穿本卡路由、置路由旗，再量化本卡 x 行、整行写穿各卡收件箱；排序 WG 等齐路由旗 → 确定性排序 → 写每块的紧凑起点；排序 WG 0 清零段计数
  → Gate/Up（3.2 B）：发包 WG 取 e = 存的 epoch + 1，写 3 条队列的包：每段 [POLL 段计数 = 9 × 段内块数 → COPY 本卡槽里这段的紧凑行 → FENCE 对端段旗 = e]，写完存回 e；
     计算 WG 收尾按 1×128 组量化，FP8 与组 scale 按紧凑行写穿进本卡落地槽 → 段计数 + 1
  → Down H（3.4 A）：每块等 3 张对端「下一块所在段」的段旗 → 本卡列 → routes [行, 1280]
  → X：对端卡每个 token 的 7 条路由行按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块（本卡 token 留给 Y）
  → 推送：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 = e]
  → Y：本卡 token 的本卡列 = 7 条路由行之和 → out；wave 0 有界等待 3 张对端卡的推送旗 → b → 推来的列写进 out
SDMA（3 条队列，各到一张对端卡；队列内按序）
  全收集的各段（POLL 到齐才拷）→ 推送</pre></details><details><summary>完整流程 · Pro DP · 主路径 + Ⓐ Pro</summary><pre>常量：W = 8，M_r = 128（全部 1024 个 token × 7 条路由）；块 32；本卡 896 列；7 条 SDMA 队列 ◀Ⓐ
主流
  入口并确定性排序（3.1 A）：推的 WG 先写穿本卡路由、置路由旗，再量化本卡 x 行、整行写穿各卡收件箱；排序 WG 等齐路由旗 → 确定性排序 → 写每块的紧凑起点；排序 WG 0 清零段计数
  → Gate/Up（3.2 B）：发包 WG 取 e = 存的 epoch + 1，写 7 条队列的包：每段 [POLL 段计数 = 6 × 段内块数 → COPY 本卡槽里这段的紧凑行 → FENCE 对端段旗 = e]，写完存回 e； ◀Ⓐ
     计算 WG 收尾按 1×128 组量化，FP8 与组 scale 按紧凑行写穿进本卡落地槽 → 段计数 + 1
  → Down H（3.4 A）：每块等 7 张对端「下一块所在段」的段旗 → 本卡列 → routes [行, 896] ◀Ⓐ
  → X：对端卡每个 token 的 7 条路由行按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块（本卡 token 留给 Y）
  → 推送：7 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 = e] ◀Ⓐ
  → Y：本卡 token 的本卡列 = 7 条路由行之和 → out；wave 0 有界等待 7 张对端卡的推送旗 → b → 推来的列写进 out ◀Ⓐ
SDMA（7 条队列，各到一张对端卡；队列内按序） ◀Ⓐ
  全收集的各段（POLL 到齐才拷）→ 推送</pre></details></td></tr>
<tr><td>相加 Y <code>hsplit_y_s</code></td><td>推送之后</td><td>8（wave 上限）</td><td>52 → 8（MTP 40）</td><td>0</td><td>先本卡 token 的本卡列，再推来的列</td><td>4</td><td>1 → 8</td><td>不按输出切</td><td>每 lane 8 列，跨步循环</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP · 主路径</summary><pre>常量：W = 4，M_r = 256（全部 1024 个 token × 7 条路由）；块 32，约 416 个非空排序块 = 13 段（每段 32 块）；本卡 1280 列；3 条 SDMA 队列
主流
  入口并确定性排序（3.1 A）：推的 WG 先写穿本卡路由、置路由旗，再量化本卡 x 行、整行写穿各卡收件箱；排序 WG 等齐路由旗 → 确定性排序 → 写每块的紧凑起点；排序 WG 0 清零段计数
  → Gate/Up（3.2 B）：发包 WG 取 e = 存的 epoch + 1，写 3 条队列的包：每段 [POLL 段计数 = 9 × 段内块数 → COPY 本卡槽里这段的紧凑行 → FENCE 对端段旗 = e]，写完存回 e；
     计算 WG 收尾按 1×128 组量化，FP8 与组 scale 按紧凑行写穿进本卡落地槽 → 段计数 + 1
  → Down H（3.4 A）：每块等 3 张对端「下一块所在段」的段旗 → 本卡列 → routes [行, 1280]
  → X：对端卡每个 token 的 7 条路由行按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块（本卡 token 留给 Y）
  → 推送：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 = e]
  → Y：本卡 token 的本卡列 = 7 条路由行之和 → out；wave 0 有界等待 3 张对端卡的推送旗 → b → 推来的列写进 out
SDMA（3 条队列，各到一张对端卡；队列内按序）
  全收集的各段（POLL 到齐才拷）→ 推送</pre></details><details><summary>完整流程 · Pro DP · 主路径 + Ⓐ Pro</summary><pre>常量：W = 8，M_r = 128（全部 1024 个 token × 7 条路由）；块 32；本卡 896 列；7 条 SDMA 队列 ◀Ⓐ
主流
  入口并确定性排序（3.1 A）：推的 WG 先写穿本卡路由、置路由旗，再量化本卡 x 行、整行写穿各卡收件箱；排序 WG 等齐路由旗 → 确定性排序 → 写每块的紧凑起点；排序 WG 0 清零段计数
  → Gate/Up（3.2 B）：发包 WG 取 e = 存的 epoch + 1，写 7 条队列的包：每段 [POLL 段计数 = 6 × 段内块数 → COPY 本卡槽里这段的紧凑行 → FENCE 对端段旗 = e]，写完存回 e； ◀Ⓐ
     计算 WG 收尾按 1×128 组量化，FP8 与组 scale 按紧凑行写穿进本卡落地槽 → 段计数 + 1
  → Down H（3.4 A）：每块等 7 张对端「下一块所在段」的段旗 → 本卡列 → routes [行, 896] ◀Ⓐ
  → X：对端卡每个 token 的 7 条路由行按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块（本卡 token 留给 Y）
  → 推送：7 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 = e] ◀Ⓐ
  → Y：本卡 token 的本卡列 = 7 条路由行之和 → out；wave 0 有界等待 7 张对端卡的推送旗 → b → 推来的列写进 out ◀Ⓐ
SDMA（7 条队列，各到一张对端卡；队列内按序） ◀Ⓐ
  全收集的各段（POLL 到齐才拷）→ 推送</pre></details></td></tr>
</tbody>
</table>

  - grid = X、Y 各 4 × CU 数个 WG（1216）；推送 1 个 WG。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Flash `M_r` 256 的 X | 1216 | 1216 | 4 | 一轮 |

- **数据放置**：落地槽每卡 `W` 槽、按紧凑行放（只放有效行）、行距取 16 B 的奇数倍（Flash / MTP 624 B、Pro 400 B）；段 = 32 个排序块；落地槽建在细粒度内存（不用其余对称缓冲的不缓存内存：Down 对落地行的重读留在 L2）；其余同 3.5 A。
- **流水线**（主流按序发 kernel；SDMA 与主流并行；下图是 Flash `M_r` 256、块 32）：

```text
常量：W = 4，M_r = 256（全部 1024 个 token × 7 条路由）；块 32，约 416 个非空排序块 = 13 段（每段 32 块）；本卡 1280 列；3 条 SDMA 队列
主流
  入口并确定性排序（3.1 A）：推的 WG 先写穿本卡路由、置路由旗，再量化本卡 x 行、整行写穿各卡收件箱；排序 WG 等齐路由旗 → 确定性排序 → 写每块的紧凑起点；排序 WG 0 清零段计数
  → Gate/Up（3.2 B）：发包 WG 取 e = 存的 epoch + 1，写 3 条队列的包：每段 [POLL 段计数 = 9 × 段内块数 → COPY 本卡槽里这段的紧凑行 → FENCE 对端段旗 = e]，写完存回 e；
     计算 WG 收尾按 1×128 组量化，FP8 与组 scale 按紧凑行写穿进本卡落地槽 → 段计数 + 1
  → Down H（3.4 A）：每块等 3 张对端「下一块所在段」的段旗 → 本卡列 → routes [行, 1280]
  → X：对端卡每个 token 的 7 条路由行按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块（本卡 token 留给 Y）
  → 推送：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 = e]
  → Y：本卡 token 的本卡列 = 7 条路由行之和 → out；wave 0 有界等待 3 张对端卡的推送旗 → b → 推来的列写进 out
SDMA（3 条队列，各到一张对端卡；队列内按序）
  全收集的各段（POLL 到齐才拷）→ 推送
```

记号：`→` 同一条流（或队列）上的先后；`b` = WG barrier；POLL / COPY / FENCE = SDMA 包；段 = 32 个排序块；紧凑行 = 只数有效行的行号；home = token 所在的卡；e = 本次调用的旗值（存的 epoch + 1，2.3 折叠「本调用的 H 切 epoch」）。

<details><summary>Ⓐ Pro · Pro DP 的 stream 档（8 卡）：7 条 SDMA 队列，每段 POLL 6 个（块 64 为 3 个）WG 的计数，本卡 896 列，行距 400 B</summary>

```diff
~ 「W = 4，M_r = 256（全部 1024 个 token × 7 条路由）；块 32，约 416 个非空排序块 = 13 段（每段 32 块）；本卡 1280 列；3 条 SDMA 队列」→「W = 8，M_r = 128（全部 1024 个 token × 7 条路由）；块 32；本卡 896 列；7 条 SDMA 队列」
~ 「3 条队列」→「7 条队列」
~ 「3 张对端」→「7 张对端」
~ 「POLL 段计数 = 9 × 段内块数」→「POLL 段计数 = 6 × 段内块数」
~ 「routes [行, 1280]」→「routes [行, 896]」
```

</details>

- **关键设计**：mid 走 SDMA、发包并进 Gate/Up：SDMA 不占 CU、比 CU 远端写省能量；跨卡只推本卡列的 token 和；Pro DP `M_r` 64 / 128 / 256 整层 1.058 / 1.106 / 1.182×（对 TP 排法的 stream 档）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **POLL 的轮询间隔**：发包 WG 的 SDMA POLL 会拖慢同时在跑的计算 WG 的权重流：小批 Gate/Up 仍慢约 4%（Pro `M_r` 8：186 对 178 µs），非末段的轮询间隔因此放到 256 × 16 个引擎周期（末段 4 × 16）。
- **按紧凑行落地**：落地槽只放有效行，拷贝字节最少；行距取 16 B 的奇数倍：16 行同时读 16 B 落在不同的 LDS bank。
- **小批的备选都没用上**：推送并进路由和、CU 直写的第 2 条 stream 路径都没做（各例已在 5% 内）。
- 逐 kernel（Pro `M_r` 8，对冻结时的 TP 排法，µs）：入口 13.75 + 排序 7.5 → 入口并排序 16.0；Gate/Up 178.1 → 186.3；Down 98.8 → 102.5；行量化 5.0 + `moesum_rs_lamport` 18.6 → 路由和 4.9 + 推送 5.8 + Y 15.1。
- 为什么用组 scale、不用 AR 那样的按片行 scale：与 prefill 同一种量化，Down H 合并组 scale 同 down_lm；按片行 scale 要等整片的行最大，Gate/Up 的同步跨 9 个 WG。

</details>

#### C. stream 档 AR 的落地与拼列

- **用在哪**：AR 的 stream 档（Flash M 17–2816、捕获里 10 起；MTP 13–4096；Pro 13–2816、捕获里 10 起；过子批界均分、每个子批一次）的整条流程：`stream_prep`（3.1 B）→ Gate/Up 收尾按行量化、写进各卡落地区（3.2 B Ⓖ）→ Down H（3.4 A Ⓒ）→ 出口 `a8w4_hsplit_cat_lamport`。
- **输入 → 输出**：各卡同样排序全部 M 行 → 各卡算本卡列的全部路由 → 出口按 token 加各路由行、推给各卡、拼列 → 各卡同一个 `out` `[M, H]`。与 TP 排法相比只是求和次序不同：Down 一次加完整个 `K`，路由行与 token 和各舍入一次。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>出口 <code>hsplit_cat_lamport</code>，256 列单元</td><td>Flash、MTP（本卡 1280 列）</td><td>8（wave 上限）</td><td>26 → 8（MTP 22）</td><td>0</td><td>4 个单元（一个单元 = 一个 token 的 256 列）</td><td>4</td><td>1 → 8</td><td>不按输出切（单元号 = WG 号 × 4 + wave）</td><td>一个单元：每 lane 4 个 bf16</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash AR · 主路径</summary><pre>常量：W = 4；本卡 1280 列 = 每 token 5 个单元（每个 256 列，每 lane 4 个 bf16）；7 个槽列（6 条路由 + shared）；读本 WG 的落地奇偶 p 与各单元的奇偶字
for 本 wave 的单元（token t、单元 u）
  按 loc 取 t 的 7 条路由行（本卡列里这个单元的列）→ 按槽号序 f32 加 → bf16 → 写 out 的本卡列
  → 写穿进 3 张对端卡收件箱的 [单元奇偶, 本卡, 单元]
  → 与本 token 的其余单元分着，把本卡落地区 [p] 各片里本 token 的 7 行写回哨兵（本卡的 Down H 已读完）
  → 有界等待（逐字轮询）3 张卡写来的片 → 写进 out 的那些列 → 写回全 1 → 翻单元奇偶
→ b → 每个 WG 到达计数 + 1，最后到的翻落地区的奇偶、计数清零</pre></details><details><summary>完整流程 · MTP AR · 主路径 + Ⓐ MTP</summary><pre>常量：W = 4；本卡 1280 列 = 每 token 5 个单元（每个 256 列，每 lane 4 个 bf16）；4 个槽列（3 条路由 + shared）；读本 WG 的落地奇偶 p 与各单元的奇偶字 ◀Ⓐ
for 本 wave 的单元（token t、单元 u）
  按 loc 取 t 的 4 条路由行（本卡列里这个单元的列）→ 按槽号序 f32 加 → bf16 → 写 out 的本卡列 ◀Ⓐ
  → 写穿进 3 张对端卡收件箱的 [单元奇偶, 本卡, 单元]
  → 与本 token 的其余单元分着，把本卡落地区 [p] 各片里本 token 的 4 行写回哨兵（本卡的 Down H 已读完） ◀Ⓐ
  → 有界等待（逐字轮询）3 张卡写来的片 → 写进 out 的那些列 → 写回全 1 → 翻单元奇偶
→ b → 每个 WG 到达计数 + 1，最后到的翻落地区的奇偶、计数清零</pre></details></td></tr>
<tr><td>出口 <code>hsplit_cat_lamport</code>，128 列单元</td><td>Pro（本卡 896 列）</td><td>8（wave 上限）</td><td>20 → 8</td><td>0</td><td>4 个单元（一个单元 = 一个 token 的 128 列）</td><td>4</td><td>1 → 8</td><td>同上</td><td>一个单元：每 lane 2 个 bf16</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR · 主路径 + Ⓑ Pro</summary><pre>常量：W = 8；本卡 896 列 = 每 token 7 个单元（每个 128 列，每 lane 2 个 bf16）；7 个槽列（6 条路由 + shared）；读本 WG 的落地奇偶 p 与各单元的奇偶字 ◀Ⓑ
for 本 wave 的单元（token t、单元 u）
  按 loc 取 t 的 7 条路由行（本卡列里这个单元的列）→ 按槽号序 f32 加 → bf16 → 写 out 的本卡列
  → 写穿进 7 张对端卡收件箱的 [单元奇偶, 本卡, 单元] ◀Ⓑ
  → 与本 token 的其余单元分着，把本卡落地区 [p] 各片里本 token 的 7 行写回哨兵（本卡的 Down H 已读完）
  → 有界等待（逐字轮询）7 张卡写来的片 → 写进 out 的那些列 → 写回全 1 → 翻单元奇偶 ◀Ⓑ
→ b → 每个 WG 到达计数 + 1，最后到的翻落地区的奇偶、计数清零</pre></details></td></tr>
</tbody>
</table>

  - 单元宽由本卡列数推出（同一个生成器、同一个标签）：256 整除本卡列用 256 列（每 lane 4 个 bf16 = 2 字），否则 128 列（每 lane 2 个 = 1 字；本卡列按 128 列块，必整除）。
  - grid = ⌈每 token 单元数 × `M` / 4⌉（Flash / MTP 每 token 1280 ÷ 256 = 5 个单元，Pro 896 ÷ 128 = 7 个）。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Flash AR M1024 | 1280 | 1280 | 4.2 | 不到一轮 |
  | Pro AR M256 | 448 | 448 | 1.5 | 不到一轮 |

- **数据放置**：落地区与出口收件箱在工作区一个对称堆里（建层时建，不缓存；每个（路由宽, `I`）一套）：落地区 [2 个奇偶, `W` 个源卡片, `T`·槽列 行, `I` + 16 B]（平时哨兵 0x80）、收件箱 [2 个奇偶, `W` 个源卡, `T`·每 token 单元数, 2·单元宽 B]（平时全 1；共 2·`W`·`T`·本卡列·2 B，与单元宽无关），`T` = min(`W`·`max_local_tokens`, 子批上限)；落地区的奇偶字与到达计数、出口每单元一个奇偶字（本卡）。
- **流水线**（下图是 Flash AR 的出口；每个 wave 一个单元 = 一个 token 的 256 列，lane 管 4 列）：

```text
常量：W = 4；本卡 1280 列 = 每 token 5 个单元（每个 256 列，每 lane 4 个 bf16）；7 个槽列（6 条路由 + shared）；读本 WG 的落地奇偶 p 与各单元的奇偶字
for 本 wave 的单元（token t、单元 u）
  按 loc 取 t 的 7 条路由行（本卡列里这个单元的列）→ 按槽号序 f32 加 → bf16 → 写 out 的本卡列
  → 写穿进 3 张对端卡收件箱的 [单元奇偶, 本卡, 单元]
  → 与本 token 的其余单元分着，把本卡落地区 [p] 各片里本 token 的 7 行写回哨兵（本卡的 Down H 已读完）
  → 有界等待（逐字轮询）3 张卡写来的片 → 写进 out 的那些列 → 写回全 1 → 翻单元奇偶
→ b → 每个 WG 到达计数 + 1，最后到的翻落地区的奇偶、计数清零
```

记号：`→` 必要先后；`b` = WG barrier；`p` = 落地区本次的奇偶；单元 = 一个 token 的 256 列（Pro 128 列）；哨兵 = 还没写到的字（落地区 0x80808080，收件箱全 1）；`[条件]` = 只在条件成立时做。

<details><summary>Ⓐ MTP · MTP AR（E 128、TOPK 3）：4 个槽列（3 条路由 + shared）；子批上限 4096</summary>

```diff
~ 「7 个槽列（6 条路由 + shared）」→「4 个槽列（3 条路由 + shared）」
~ 「7 条路由行」→「4 条路由行」
~ 「本 token 的 7 行」→「本 token 的 4 行」
```

</details>

<details><summary>Ⓑ Pro · Pro AR（8 卡、本卡 896 列）：每 token 7 个 128 列单元、每 lane 2 个 bf16；写穿与轮询的对端是 7 张卡</summary>

```diff
~ 「W = 4；本卡 1280 列 = 每 token 5 个单元（每个 256 列，每 lane 4 个 bf16）」→「W = 8；本卡 896 列 = 每 token 7 个单元（每个 128 列，每 lane 2 个 bf16）」
~ 「3 张对端卡」→「7 张对端卡」
~ 「3 张卡写来的片」→「7 张卡写来的片」
```

</details>

- **关键设计**：Gate/Up 收尾把 FP8 `mid` 按路由行直接写进各卡落地区（数据即旗：不计段、不发旗），出口一个 kernel 加路由、推给各卡、拼列；对 SDMA 版（多一个发包 kernel，关键路径上 5.5–8.3 µs）快 0–9%。单元宽由本卡列数推出：本卡 896 列的 Pro AR 也走这条路（M4），Flash 与 MTP 的出口 ISA 不变。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **复位为什么不抢先**：出口把本 token 在本卡落地区 [本次奇偶] 的行写回哨兵时，本卡的 Down H 已读完（同一条流）；对端下一次写这一套要隔一次调用（奇偶轮换），而它的下一次要先收到本卡这次的列。
- **子批**：每个子批是一次完整的调用（自己的排序、奇偶），依次跑；各子批读整批路由的行视图，越读会跨页的子批先复制路由（3.1 B 折叠）。MTP 的子批上限 4096（R96）比 2816（R44）在 M2048 / 4096 快 20% / 17%；8192 用 R192 再快 6%，AR 状态翻倍到每卡 323 MB，不取（1.4 折叠）。Flash 的 2816（R44）没有在现行 kernel 上扫过：它沿用旧 H 切族 AR 的子批长度，而那是 TP 排法 stream 档在 `I` ≥ 512 时的上限常量（不是交叉点，1.4 折叠「Flash AR 块 16 / 32 / 64 与子批」）；Pro AR 也取 R44（2816），用户定的缺省、部署范围外没扫。子批上限同时定 AR 状态的大小（落地区与收件箱按 min(`W`·`max_local_tokens`, 子批上限) 行开）。
- **为什么没有 AR 的 prefill 档**：没有评估过。部署到不了大批：sglang 的 Flash 与 Pro ar 实例 `max_local_tokens` 256（部署里 eager 到 M 256、CUDA graph 到 136），MTP 的 AR 部署只跑 decode 小批（用户 12-16，大批不考核）。旧 H 切族给 AR 接大批时就按「最简单的正确做法、正确性优先」选了均分子批、不另写 prefill 版（当时 sglang 的 ar 实例只到 M 136），现行 kernel 照搬，M4 的 Pro AR 也一样（用户 12-17：范围外大批只报实测）。AR 要 prefill 档得新写（推断，没有估过收益）：AR 版的大行 tile Down（现有的只服务 DP：读 SDMA 落地槽、等段旗）、全卡拼列的出口（DP 只推给 home 卡，AR 每卡都要收齐各卡的列）、大 M 的 `mid` 收集（AR 落地区按子批上限的路由行开，不分子批就要按整批开，或改走 SDMA 段）。子批的代价（Flash 形状，同窗对当时两种 w2 都存、走 TP 排法的层，graph K / B / F、eager bench 与背靠背）：M2048 / 2816（一批）0.80–0.91×，4096（两个子批，对方是 TP 排法 prefill）0.69–0.71×、8192（三个）0.62–0.65×；MTP M4096（R96 下还是一批）对冻结基线的 TP 排法 prefill 0.935×（mf 复核）。
- **对 TP 排法**（Flash 形状，同窗，graph K / B / F 与 eager）：M 17–512 持平（0.97–1.03×）；M ≥ 2048 为 0.62–0.91×（子批多，每卡收的跨卡字节是 TP 排法的 1.31 倍、没藏进计算）。Pro AR（同窗一轮，TP 耗时 ÷ 本实现）：M512 1.029、1024 0.881、1280 0.862、2048 0.796、2816 0.778、2817（两个子批）0.618、4096 0.633、8192 0.634、16384 0.590、32768 0.534：833–2816 的块 64 比 TP 排法的流式 `Down_tp` 慢 12–22%（块 64 起点与 XCD 分组在范围外没扫），过 2816 分子批、每段重读全部权重。部署的 AR 只跑小批（Flash 与 Pro ≤ 256），大批（M ≥ 1024）只报实测。
- **出口的单元**：一个 wave 管一个单元；256 整除本卡列时每 lane 4 个 bf16（2 字）= 256 列，否则每 lane 2 个（1 字）= 128 列。单元宽只换每 lane 的字数（读路由行、发包、收件槽、哨兵、写 `out` 都按它），Flash / MTP（1280 列）的出口在 Python 层常量折叠后 IR 逐字不变、ISA 不变。M3 及以前单元固定 256 列，Pro 的 896 列不过（前提「本卡列是 256 的倍数」），Pro AR 因此读 TP 排法；M4 改成由本卡列推出、删掉这条前提（1.6）。Pro 的出口：每 token 7 个单元，每个 wave 读 7 条路由行（每 lane 4 B）、写穿 7 张卡、轮询 7 张卡各 1 字；落地复位每 token 每片 175 段（7 行 × 400 B ÷ 16 B），本 token 前 3 个单元的 wave 一轮做完；20 个寄存器（Flash 26）。
- **哨兵 0x80808080**：4 个 E4M3FNUZ 的 NaN 字节，不会和真实数据撞：量化出的 `mid` 字不会是它（打包把 0x80 改成 0），行 scale 是正 f32、也不会是，scale 后面 12 B 写 0；Gate/Up 写满一行的每个字节，所以 Down H 读到的 16 B 块里任一字是哨兵就说明还没落地，整片重读。
- 落地奇偶：每个 WG 先用标量读读本次落地奇偶，过 barrier 后线程 0 才到达；最后到达的 WG 用一次 8 B 系统级写翻转奇偶并把到达计数清零，所以读奇偶不能挪到到达之后。
- 输出对齐：AR 的 kernel（拼列出口与整层单 kernel 的出口）按 4 B 字写输出；`out` 起点不在 4 B 边界时层先写进新张量再拷回（多一次拷贝，`last_path` 末尾加 `output_copy`）；DP 没有这一步。

</details>

#### D. 未采用的做法

两种跨卡做法测过、没有采用（结论在这里，实测在折叠）：Down 按 I×H 二维切（2×2）只快 2.5–2.9%、要多存 0.57 GB 权重；跨层把 MoE 的尾巴藏进下一层 GEMM，稳态只约快 2%、要改框架。

<details><summary>Down 2×2（I×H 二维切）· 跨层隐藏尾巴（替身测量）</summary>

- **Down 2×2**（Flash 形状的 DP prefill 档上试过，当时对照是 `Down_tp`）：每卡只算 `H` 的一半，约减维换成本卡与一个搭档的两份 `I` 切片（K 1152）；`mid` 由 SDMA 交换给搭档（藏进 Gate/Up），Down 是新写的 8 wave 常驻乒乓体，求和量减半。原型正确（`M_r` 8192 calc_diff 5.6e-4），但同窗只快 1.025–1.029×（bench）、背靠背稳态 1.008–1.012×，没到预定的 1.03×，还要每层每卡多存 0.57 GB（10^9 B）权重：不合入。现行的 1×`W` H 切（3.5 A）取代了它。
- **跨层**（替身测量）：MoE 出口的跨卡求和能否藏到下一层 attention 首段的 GEMM 下面：用替身（RMSNorm + 量化 + 两个 GEMM）量上界：现状只藏住尾巴的 6–19%，本层与下一层的 kernel 都改后 32–46%，稳态约快 2%，不为此改框架。

</details>

### 3.6 shared expert

三种层都有一个 FP8 shared expert，每个 token 都算、输出乘一个路由权重（末槽列）；只在一行的首个 routed id ≥ 0 且末槽列 id = `E` 时计入，否则那行 shared 为 0（各档相同）。按档三种形态：

| 形态 | 适用 | 做法 |
|---|---|---|
| 混合 | decode 档 | 作末槽列并进整层单 kernel 的 Gate/Up 任务与 Down WG（3.2 A） |
| 并进 routed | 整个 stream 档（AR 与 DP） | 作 expert `E` 的 ⌈M/BM⌉ 个块并进流式 Gate/Up 与 Down，没有侧流（[3.6 B](#b-并进-routed)） |
| 本地 | DP 的 prefill 档 | 每卡用完整的 shared 权重只算本卡 `M_r` 行，在侧流上与入口并行，只进 home 卡的求和（[3.6 A](#a-本地)） |

下文「对折叠」的数字是 M4 删掉的第四种形态「折叠」的同窗实测：三个 kernel 按 `I` 切片算全部 `M` 行、当一条路由并进跨卡求和，在侧流上跑、求和前汇合；它只服务 TP 排法（M3 的 Pro AR stream 档 257–832 与 prefill 档）。

#### A. 本地

- **用在哪**：DP 的 prefill 档（Flash `M_r` ≥ 1121、MTP ≥ 961、Pro ≥ 577）：每卡用完整的 shared 权重（各卡 `I` 切片拼成的整份）只算本卡 `M_r` 行，标签 `shared_local_fork` → `shared_local_gemm_gateup` → `shared_local_mid`，切完行 tile 后 `shared_local_after` → `shared_local_gemm_down`，Y 前 `shared_join`。
- **输入 → 输出**：本卡 `x` 的 FP8 行（主流先量化的）与整份 shared → `routes` 末尾的 `M_r` 行 bf16（整 `H` 宽、按本卡 token），Y 当 shared 读；`loc` 的末槽列由侧流写（本卡 token 指向它、其余 −1）。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>Gate/Up / Down GEMM</td><td>侧流的两个 GEMM（aiter 的 preshuffle FP8 GEMM）</td><td>按 GEMM 的 tile（Flash / MTP (4608, 5120)、(5120, 2304)；Pro (6144, 7168)、(7168, 3072)）</td><td>92–194 → 2–5</td><td>16–32 KiB</td><td>GEMM 的 tile</td><td>4</td><td>1 → 2–5</td><td>GEMM 的排布</td><td>—</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP / Pro DP（prefill 档） · 主路径</summary><pre>常量：Flash DP M_r 8192：shared 整份 I_s = 4 × 576 = 2304；Gate/Up GEMM [8192, 4608]、Down GEMM [8192, 5120]
主流  本卡行量化 → 记事件 fork → x 定序 → … → Gate/Up（3.2 C）→ 切行 tile → 记事件 after → 列组 0 的 Down …
侧流  等 fork → loc 末列置 −1、本卡 token 指向 shared 行 → shared Gate/Up GEMM → 中间步：SwiGLU（限幅）→ 按行量化
      → 等 after → shared Down GEMM → 写 routes 末尾的 M_r 行 → 记事件 join
主流  … → 末列组的推送 → 等 join → Y（3.5 A：每列 f32 加 shared）</pre></details></td></tr>
<tr><td>中间步 <code>shared_mid</code></td><td>两个 GEMM 之间</td><td>8（Pro 3，寄存器）</td><td>63–65 → 8（Pro 131 → 3）</td><td>0</td><td>每 wave 一行</td><td>4</td><td>1 → 8</td><td>4×1</td><td>一行</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · 中间步 shared_mid · 主路径</summary><pre>常量：Flash DP M_r 8192：shared 整份 I_s = 4 × 576 = 2304；Gate/Up GEMM [8192, 4608]、Down GEMM [8192, 5120]
主流  本卡行量化 → 记事件 fork → x 定序 → … → Gate/Up（3.2 C）→ 切行 tile → 记事件 after → 列组 0 的 Down …
侧流  等 fork → loc 末列置 −1、本卡 token 指向 shared 行 → shared Gate/Up GEMM → 中间步：SwiGLU（限幅）→ 按行量化
      → 等 after → shared Down GEMM → 写 routes 末尾的 M_r 行 → 记事件 join
主流  … → 末列组的推送 → 等 join → Y（3.5 A：每列 f32 加 shared）</pre></details></td></tr>
</tbody>
</table>

  - grid = 各 GEMM 按 tile 铺（只有本卡 `M_r` 行）。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Flash `M_r` 8192 | 按 GEMM 的 tile | — | — | Gate/Up 与入口、排序并行；Down 与列组 0 的 Down 并行 |

- **数据放置**：整份 shared（`_shared_full`，建层时 all-gather 各卡切片拼成，Flash 33.8 MiB / 层 / 卡）；中间量在侧流的私有缓冲里。
- **流水线**（侧流从入口之前就开始）：

```text
常量：Flash DP M_r 8192：shared 整份 I_s = 4 × 576 = 2304；Gate/Up GEMM [8192, 4608]、Down GEMM [8192, 5120]
主流  本卡行量化 → 记事件 fork → x 定序 → … → Gate/Up（3.2 C）→ 切行 tile → 记事件 after → 列组 0 的 Down …
侧流  等 fork → loc 末列置 −1、本卡 token 指向 shared 行 → shared Gate/Up GEMM → 中间步：SwiGLU（限幅）→ 按行量化
      → 等 after → shared Down GEMM → 写 routes 末尾的 M_r 行 → 记事件 join
主流  … → 末列组的推送 → 等 join → Y（3.5 A：每列 f32 加 shared）
```

记号：`→` 同一条流上的先后；fork / after / join = 侧流与主流的分叉、放行、汇合事件。

- **关键设计**：每卡只算本卡行、在侧流上与入口并行：折叠的 shared 串在入口之后、要按 `I` 切片跨卡求和；本地版对它 `M_r` 1024–4096 1.08–1.14×（本卡行先量化后再 1.01–1.02×）。shared Down GEMM 等切完行 tile 才发：发早了与常驻的 Gate/Up 抢 CU。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **本卡行先量化**：入口与侧流的 shared 链共用一份 FP8 行，入口只推 scale 与路由（3.1 A Ⓒ）；若侧流链自己先量化本卡 `x` 行，它与入口争 CU / 带宽，单跑几微秒的活拉长到 26–66 µs。
- **分叉点：发出顺序与事件依赖**：fork 事件记在主流的本卡行量化之后，侧流只等它；侧流的 kernel 却是主机在入口 kernel 发出之后才发的（所以 `last_path` 里 `shared_local_fork` 排在 `quant_ag_pq_head` 之后，README 路径 #5 写的是这个顺序）。在 GPU 上侧流从本卡行量化完就能跑，与 x 定序、x 发包、入口、排序并行。
- **shared Down 等行 tile**：常驻 Gate/Up 一开始就占满全部 CU，中间步被饿到 Gate/Up 结束；若 Down GEMM 紧跟中间步，整段夹在 Gate/Up 与列组 0 的 Down 之间（Flash `M_r` 2048 / 4096 / 8192 空隙 104 / 150 / 260 µs）；与列组 0 的 Down 一起在切行 tile 之后放行、汇合放在 Y 前，空隙是 12 / 15 / 22 µs，整次调用 −2.8 / −2.6 / −2.1%。试过等列组 0 的 Down 完、等 X0 完、等列组 1 完都不更好（0.976–1.01×）。
- **为什么只在 prefill 档**：stream 档的 routed kernel 受读权重的带宽限，本地化每次多读整份 shared 权重、侧流还与它们争带宽：对折叠慢 2–7%；stream 档改并进（3.6 B）。
- **整份 shared**：各卡切片在 `I` 上拼成一份（w1 的 gate 行、up 行各自拼；w2 的列拼起后重新折成每行一个 2 的幂 scale：除了落进 E4M3FN 非正规数的元素外是精确的）。
- 数值：shared 在 home 卡整个算，DP 的 prefill 档与 AR 只在判据内一致（1.4 的确定性表）。
- **shared 的中间步**（标签 `shared_local_mid`）：shared 路由权重 topk_weight[t, −1] 乘进行 scale（输出 scale = 行 scale × 权重），FP8 字节里不含权重；token 没有 shared（首个 id < 0 或末槽列 ≠ `E`）时值全取 0，q = 0、scale = 0；q 行宽 = `I` 补到 128 的倍数（shuffle 的 K 补齐），列 [`I`, 补齐) 写 0；`loc` 末列写行号或 −1。
- **两个 GEMM 的 tile**：按 (N, K) 查调好的表。K 是 512 倍数的三种（Flash / MTP Gate/Up (4608, 5120)，Pro (6144, 7168)、(7168, 3072)）共用一张：层发到的是 577–1023 行 (64, 128, 256)、1024 行起 (128, 192, 128)；表里更小的 M（≤ 64 / 256 / 512 行取 (16, 64, 512) / (32, 64, 512) / (64, 128, 512)）层发不到，是给 hybrid-eval 对比按每卡行数拼本实现的 shared 链用的。Down (5120, 2304) 0 行起 (64, 128, 128)、1024 行起 (128, 128, 128)（K 2304 不是 512 的倍数）。只在 prefill 档发（`M_r` ≥ Pro 577 / MTP 961 / Flash 1121，K ≥ 2048）；表里各 tile 都满足 A tile 每线程一次 16 B 的读不越过 tile_m 行（tile_m·tile_k ≥ T × 16，T = 128 当 tile_n = 32，否则 256）。
- GEMM 按行分块发，每块至多 65536 行；Gate/Up 另把 `M_r` 行均分成每块至多 40960·5120 B ÷ `H` 行（MTP 的 `max_local_tokens` > 40960 时 2 块）。
- 侧流的 routes 与 `loc` 从主流的分配池分配：主流读它们之前会等侧流汇合，所以不对它们做 record_stream（记到侧流只会让大块的 routes 晚还池，下一次调用时两块同时占着）；侧流读的 `x`、路由 id 与权重则记到侧流。
- Y 之前汇合侧流也是正确性允许的最早点：侧流写 routes 末尾的 shared 行与 `loc` 末列，Y 之前主流的 kernel 两者都不读（route_sum 只读 `loc` 的 routed 列）。

</details>

#### B. 并进 routed

- **用在哪**：整个 stream 档（AR 与 DP，三种层）：shared 作 expert `E` 的 ⌈M/BM⌉ 个块并进流式 Gate/Up 与 Down（标签里的 `_sh`），排序时由 shared 行 WG 写成排在最前的块（3.1 B）。
- **输入 → 输出**：shared 的 FP8 权重按读它的计算体预排（2.1 的 stream 预排：Gate/Up 是 16 B 布局解码后的操作数，Down H 是两链交错的次序）→ 与 routed 同一条路：`mid` 同样量化，Down 写一行 `routes`（H 切里是末条路由）。
- **任务划分**（就是 3.2 B 与 3.4 A 的 WG；shared 块换一份计算体）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>shared 块</td><td>同 routed 的 stream kernel</td><td>同 3.2 B、3.4 A</td><td>同左</td><td>同左</td><td>一个 shared 排序块 × 同 routed 的列</td><td>同左</td><td>同左</td><td>同左</td><td>同 routed，权重读预排的 FP8、不解码</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · 全部 · 主路径</summary><pre>常量：同 routed 的 stream kernel（3.2 B、3.4 A）
读块头 → [本块 expert = E] 换 shared 的计算体：同一循环，权重读预排的 FP8（不读指数差、不查表、不解码）→ 收尾同 routed（行或组量化、写 routes）</pre></details></td></tr>
</tbody>
</table>

  - grid = routed 的 grid 多 ⌈M/BM⌉ 个排序块（排在最前，按 XCD 取发射号）。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Flash DP `M_r` 256 的 Gate/Up（块 32） | routed 的 (9, 576) + shared 的 (9, 32) | 5481 | 18.0 | 约 3.6 轮 |

- **数据放置**：shared 的 Gate/Up 读预排的 shared w1（5.6 MiB），Down 读预排的 shared w2（本卡列、每片一份，2.8 MiB）；几个 shared 块时同 routed 非临时读，否则经 cache。
- **流水线**：

```text
常量：同 routed 的 stream kernel（3.2 B、3.4 A）
读块头 → [本块 expert = E] 换 shared 的计算体：同一循环，权重读预排的 FP8（不读指数差、不查表、不解码）→ 收尾同 routed（行或组量化、写 routes）
```

记号：`→` 必要先后；`[条件]` = 只在条件成立时做；`E` = shared 的 expert 号。

- **关键设计**：没有侧流、不用在求和前等汇合：Pro AR M1024 1.026×、Flash 形状 1.042×（对折叠，同窗；TP 排法上测）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 为什么预排成解码后的样子：shared 是 FP8、没有指数差，routed 的计算体只要换掉「读 fp4 + 解码」这一段，其余（激活、MFMA、收尾）原样复用。Down H 例外：shared 块用自己的一份计算体（一对 16 行块、两条链交错，按 128-K 组出 partial、乘 `mid` 的 scale 与该片的通道因子），预排按它的次序。
- 代价：每个 shared 块都要读一遍整份 shared 权重（Pro M512 约 88 MB）；逐 kernel Gate/Up 多 8–26 µs、Down 多 0.6–13 µs，收益来自折叠的汇合等待（`Down_tp` 前与小 M）。
- 怎么读 shared 权重：块少时非临时读好（Pro M32–256 1.005–1.020×），块多时可缓存读好（M1024–2048 1.016–1.036×），按 8 块分界。shared 块按 XCD 取发射号：Pro 15 例几何 1.0098 → 1.0116×。
- TP 排法时 Pro AR 257–832 用折叠：M512 并进慢约 2%（侧流把 shared GEMM 藏住了）；现行 kernel 的 stream 档只有并进一种（本卡行本地化在 stream 档对折叠慢 2–7%，3.6 A 折叠）。
- 试过不行的：shared 块在发射序里均匀插入（每例慢 1–4%）、放最后（`Down_tp` 子档丢掉收益）。
- 精度：shared 的 gate、up 在 f32 里做 SiLU（折叠先舍入成 bf16 GEMM 输出），对 FP32 参考的 diff 约 4e-6（折叠约 8e-5）。

</details>

## 4. 资源与占用一览

寄存器、LDS、WG tile、wave 数与排布写在各节的变体表里；这里一行一个 kernel（标签省略前缀 `a8w4_`），便于横向比较。占用取自编译产物：寄存器按 8 个一档分配、每 SIMD 512 个，至多 8 个 wave；LDS 每 CU 64 KiB；MI300X 304 个 CU。

| kernel | 详见 | 每 CU 几个 WG（受什么限） | wave / SIMD（满载） | 提前量 / 在途 |
|---|---|---|---|---|
| `quant_ag_stream[_head]_sort_det` | [3.1 A](#a-dp-入口) | Flash 4（寄存器，也受 LDS）、MTP 4、Pro 3（寄存器） | 4 / 4 / 3 | 推的 WG 每 wave 一行整行在途 |
| `quant_ag_pq_head` | [3.1 A](#a-dp-入口) | 8（wave 上限） | 8 | 只推 scale 与路由 |
| `stream_prep` | [3.1 B](#b-排序与量化) | Flash / MTP 4、Pro 3（寄存器） | 4 / 3 | 排序 WG 每轮 4096 条 id，提前一轮 |
| `stream_sort_det_count` → `stream_sort_det` | [3.1 B](#b-排序与量化) | 4（LDS）→ 3（寄存器；MTP 4） | 4 → 3（MTP 4） | 提前一段 |
| `decode_ar` / `_rs` | [3.2 A](#a-整层单-kernel) | Flash AR 4（M1 先解码 2）、Flash DP 3、MTP 2、Pro DP 3、Pro AR 3（M 1–2 先解码 2）（寄存器） | 4 / 2 / 3 / 2 / 3 / 3 / 2 | Gate/Up 在途 6 条 16 B（DP 全部先发）；Down 的路由 wave 全部 w2h 读一次发出 |
| `gateup_stream_h_{rs,ar}_bmB_sh…` | [3.2 B](#b-stream) | 块 16 6、块 32 5、块 64 4（Pro DP 8 wave 版 2） | 6 / 5 / 4 | 权重提前 5 个 K64 步 |
| `gateup_lm128_rs_g128` | [3.2 C](#c-prefill-大行-tile-版) | 1，常驻 | 2 | x 包 3 个阶段、W 2 个 K 块 |
| `row_quant_fp8`（DP prefill 的本卡 `x` 行） | [3.3](#33-行量化) | Flash / MTP 5、Pro 3（寄存器） | 5 / 3 | 整行一次读完 |
| `down_stream_h_rs_bmB_sh_g128`、`down_stream_h_ar_bmB_sh` | [3.4 A](#a-stream-down-h) | DP 块 16 / 32 / 64：4 / 3 / 1（Pro 4 / 3 / 2）；AR 4 / 3 / 1（Flash 65–136 为 2；Pro 3 / 3 / 1） | 4 / 3 / 2（Pro AR 3 / 3 / 1） | 在途 4（块 64 为 8）个单元 |
| `down_lm{128,256}_rs_bn*` | [3.4 B](#b-prefill-大行-tile) | 1，常驻（LDS） | 2 | mid 包 2–3 个阶段、W 1 个 K128 步 |
| `xag_order`、`xag_sdma`、`midag_sdma`、`sum_push[_g1]`、`lm_tiles` | [3.5 A](#a-prefill-的全收集与推送)、[3.5 B](#b-stream-档-dp-的全收集与推送) | 全卡 1 个 WG | 1–4（`xag_order` 16 个 wave，发包与推送 `W` 个） | SDMA 包按段，POLL 段计数 |
| `route_sum_h_wt_rs_c*`、`route_sum_h_s` | 3.5 A、B | 8（wave 上限） | 8 | 每线程 8 列、跨步 |
| `hsplit_y`、`hsplit_y_s` | 3.5 A、B | `hsplit_y` 7（寄存器；MTP 8）、`hsplit_y_s` 8 | 7–8 | 同上 |
| `hsplit_cat_lamport` | [3.5 C](#c-stream-档-ar-的落地与拼列) | 8（wave 上限） | 8 | 各路由行全部在途 |
| shared GEMM（`kernel_gemm`）、`shared_mid` | [3.6 A](#a-本地) | 按 GEMM 的 tile；中间步 8（Pro 3） | 2–5 / 3–8 | — |

<details><summary>编译产物全表（VGPR / SGPR / LDS 字节，scratch 不为 0 时写第 4 项）</summary>

| 标签（省略 `a8w4_`） | Flash | MTP | Pro |
|---|---|---|---|
| `quant_ag_stream[_head]_sort_det` | 107 / 106 / 16160 | 104 / 106 / 8992 | 133 / 106 / 16160 |
| `quant_ag_pq_head` | 18 / 90 / 0 | 18 / 86 / 0 | 37 / 106 / 0 |
| `stream_prep` | 117 / 97 / 6928 | 118 / 87 / 3856 | 157–158 / 97 / 6928 |
| `stream_sort_det_count` · `stream_sort_det` | 13 / 27 / 16144 · 133 / 106 / 16144 | 11 / 28 / 8976 · 120 / 106 / 8976 | 13 / 27 / 16144 · 161 / 106 / 16144 |
| `decode_ar`（非先解码 · 先解码） | 124 / 102 / 5744 · 194 / 102 / 5744 | 186 / 103 / 5744 | 153 / 106 / 7792 · 233 / 106 / 7792 |
| `decode_rs` | 130 / 102 / 5744 | 178 / 105 / 5744 | 160 / 106 / 7792 |
| `gateup_stream_h_rs_bm16_sh_q` · `bm32_sh_q` · `bm64_sh_ag_q` | 76 / 88 / 8320 · 86 / 88 / 8320 · 128 / 98 / 16384 / 24 | 同 Flash | 76 / 96 / 8320 · 86 / 96 / 8320 · 123 / 104 / 16384 / 20 |
| `gateup_stream_h_ar_bm{16,32,64}_sh_q` | 76 / 66 / 8320 · 88 / 80 / 8320 · 128 / 88 / 16384 / 12 | 块 32、64 同 Flash | 76 / 82 / 8320 · 88 / 96 / 8320 · 128 / 101 / 16384 / 12 |
| `gateup_lm128_rs_g128` | 253 / 106 / 41040 | 253 / 106 / 36944 | 253 / 106 / 47200 |
| `down_stream_h_rs_bm{16,32,64}_sh_g128` | 102 / 69 / 10128 · 166 / 84 / 20112 · 230 / 89 / 40080 | 同 Flash | 98 / 61 / 6544 · 154 / 80 / 12944 · 250 / 87 / 25744 |
| `down_stream_h_ar_bm{16,32,64}_sh` | 126 / 84 / 9616 · 161 或 247 / 106 / 19088 · 256 / 104 / 38032 / 16 | 块 32、64：161 / 106 / 19088 · 256 / 104 / 38032 / 16 | 130 / 74 / 6544 · 148 / 102 / 12944 · 272 / 104 / 25744 |
| `down_lm128_rs_bn256_c04` · `_c41` · `down_lm256_rs_bn256_*` | 196 / 106 / 65536 · 195 / 106 / 65536 · 256 / 106 / 49152 | 同 Flash | — |
| `down_lm128_rs_bn256_c03` · `_bn128_c61` · `down_lm256_rs_bn256_c03` · `_bn128_c61` | — | — | 190 / 106 / 65536 · 130 / 106 / 40960 · 256 / 106 / 49152 · 160 / 106 / 32768 |
| `xag_order` · `xag_sdma` · `midag_sdma` | 47 / 54 / 2176 · 30 / 43 / 0 · 44 / 52 / 0 | 32 / 54 / 2176 · 30 / 43 / 0 · 44 / 52 / 0 | 47 / 78 / 2176 · 30 / 43 / 0 · 43 / 52 / 0 |
| `sum_push[_g1]` · `lm_tiles` | 16 / 43 / 0 · 15 / 30 / 6176 | 16 / 43 / 0 · 15 / 30 / 3104 | 16 / 43 / 0 · 15 / 30 / 6176 |
| `route_sum_h_wt_rs_c*` · `route_sum_h_s` | 63 / 40–41 / 0 · 63 / 40 / 0 | 45 / 34–35 / 0 · 40 / 34 / 0 | 63 / 41–43 / 0 · 63 / 40 / 0 |
| `hsplit_y` · `hsplit_y_s` | 72 / 65 / 0 · 52 / 48 / 0 | 55 / 60 / 0 · 40 / 52 / 0 | 72 / 67 / 0 · 52 / 48 / 0 |
| `hsplit_cat_lamport` | 26 / 59 / 0 | 22 / 66 / 0 | 20 / 73 / 0（128 列单元） |
| `row_quant_fp8`（`x` 行） | 96 / 22 / 0 | 96 / 22 / 0 | 136 / 22 / 0 |
| `shared_mid_swiglu`（本地） | 63 / 26 / 0 | 65 / 24 / 0 | 131 / 26 / 0 |
| shared GEMM（`kernel_gemm`，不在本目录） | 152–192 / 34 / 32768 | 92–192 / 31–34 / 16384–32768 | 88–216 / 31–82 / 16384–65536 |

- 大行 tile 的 Gate/Up、Down 与 stream Down H 编译时禁用 packed FP32 的 VALU（v_pk_*：不能与 MFMA 同发），同时设 target 属性与编译提示。
- stream Gate/Up 以 waves_per_eu = 6 / 5 / 4（块 16 / 32 / 64）编译，这是寄存器分配必须满足的占用。

</details>
