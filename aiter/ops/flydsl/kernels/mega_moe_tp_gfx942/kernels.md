# mega_moe_tp_gfx942：kernel 设计（从前往后）

<!-- 维护约定：只写当前实现；展开层不写开关名、指令名、函数名（last_path 标签除外）；被链接的标题不放下划线、反引号与 ①–⑤；占用取自编译产物，改代码后重导；流程图改过就跑 mf doc gen。 -->

> 读法：每节先给主线；「为什么这样排 · 实测 · 试过不行的」折叠在节末，需要时展开。各形状的 M 区间、路径表、用法、性能与测试见 [README.md](README.md)。
> 数字：「0.94×」= 耗时是对比方案的 0.94 倍；「同窗」= 同一时段交替计时的 A/B；「单卡测量」= 移植前单卡 op 任务的测量，本仓库 bench 不复现；「推断」= 由文中机制推出、没有单独实测；「依据未记录」= 没有记录；其余是实测，记录在本文或提交信息里。
> 形状简写：Flash = DeepSeek-V4.1-Flash TP4（`W` 4、`H` 5120、`E` 384、`TOPK` 6、本卡 `I` 576）；MTP = 它的 MTP 层（`E` 128、`TOPK` 3，其余同 Flash）；Pro = DeepSeek-V4-Pro TP8（`W` 8、`H` 7168、`E` 384、`TOPK` 6、`I` 384）；三种层都有一个 FP8 shared expert。

## 1. 整体

### 1.1 一次调用：五步 × 三档 × 两族

`W` 张卡各存全部 expert，Gate/Up 各算中间维的 1/`W`（本卡 `I` 切片）。一次调用分五步，按批大小分三档，按 Down 怎么切分两族：

- **TP 排法族**（只剩 Pro AR）：Down 在本卡 `I` 上算整层 `H` 列的 partial（`K` = `I`），⑤ 把 `W` 份 partial 相加。
- **w2h 族**（Flash 的 AR 与 DP、MTP 的 AR 与 DP、Pro DP）：先把各卡的 `mid` 送到每张卡，Down 读 w2h 算本卡 `H`/`W` 列的整个 `K`（`W·I`），跨卡只送本卡列的 token 和（H 切）。

格子是这一步的 kernel（标签省略前缀 `a8w4_`，链到第 3 节的卡片）；各形状的档界见 [1.4](#14-分档边界与确定性)，路径表见 [README 3.1](README.md#31-分档与跨卡求和)：

| 档（族：谁用、M 区间） | ① 前端 | ② Gate/Up | ③ 行量化 | ④ Down | ⑤ 跨卡求和 |
|---|---|---|---|---|---|
| decode（TP 排法：Pro AR M 1–22） | 不排序 | [`gateup_decode`](#a-decode)，核内量化 `x` | 并进 ④ | [`down_decode_mixed_ar`](#a-decode-混合) | 融在 ④ 的末步：[decode 交换](#a-decode-交换) |
| decode（w2h：Flash AR 1–16、MTP AR 1–12；DP `M_r` Flash 与 MTP 1–4、Pro 1–2） | 不排序；DP 的入口并进 ② | ②④⑤ 是一个 kernel：[`w2h_decode_ar` / `_ag_rs`](#b-整层单-kernel)；Gate/Up 任务把本卡 `I` 片的 f32 `mid` 写进各卡 | 并进 ④ | 同一 kernel 的 Down WG：一个 token 的本卡 32 / 64 列 × 一张卡的 `I` 片 | 同一 kernel 的出口：各片按片序加齐、拼列（DP 只送 home 卡） |
| stream（TP 排法：Pro AR M 23–3584） | [`stream_prep`](#b-排序与量化) | [`gateup_stream_bmB[_sh]`](#c-streamtp-排法) | [`row_quant_fp8`](#33-行量化) | [`down_stream_bmB[_sh]`](#b-streamtp-排法)；833 起流式 `Down_tp` | [`moesum_ar_lamport`](#b-路由求和与跨卡求和合一)；833 起融进 ④：[`down_stream_bm64_ar_sh` → `down_ar_gather`](#c-求和藏进-down-的列块) |
| stream（w2h：AR Flash 17 起、MTP 13 起，过子批界均分；DP Flash 5–1120、MTP 5–960、Pro 3–576） | AR：`stream_prep`；DP：入口并进确定性排序 [`w2h_quant_ag[_head]_sort_det`](#a-dp-入口) | [`w2h_gateup_bmB_sh…`](#d-streamw2h-族)：收尾量化 `mid` 并送出（AR 写进各卡落地区；DP 由 SDMA 全收集，发包在本 kernel 里） | 并进 ② | [`down_stream_h_w2h_bmB_sh_{ar,g128}`](#c-stream-down-h)：本卡 `H`/`W` 列、整个 `K` | AR：[`hsplit_cat_lamport`](#f-stream-档-ar-的落地与拼列)；DP：[`route_sum_h_s` → `w2h_push` → `hsplit_y_s`](#e-stream-档-dp-的全收集与推送) |
| prefill（TP 排法：Pro AR M ≥ 3585） | `stream_prep` | [`gateup_prefill_bm64_bn128_tk128`](#e-prefill-4-wave-版)；路由多时换[持久化版](#f-prefill-持久化乒乓版) | `row_quant_fp8` | [`down_prefill_bm64_ar[_sc]`](#d-prefilltp-排法) | 融进 ④：`Down_tp` → `down_ar_gather` |
| prefill（w2h：只有 DP，Flash ≥ 1121、MTP ≥ 961、Pro ≥ 577） | 本卡行 `row_quant_fp8` → `xag_order` → `w2h_xsend`（x 的 SDMA 全收集）→ 入口 `quant_ag_pq_head` → 确定性排序 | `w2h_send`（`mid` 全收集的发包）→ [`w2h_gateup_lm128_g128`](#g-prefill-大行-tile-版) | 并进 ② | `lm_tiles` → 每个列组一次 [`down_lm{128,256}_w2h_bn*_c*`](#e-prefill-大行-tile) | 每个列组 [`route_sum_h_wt_rs_c*` → `w2h_push[_g1]`](#d-prefill-的全收集与推送)，最后 `hsplit_y` |

- w2h 族的 AR 没有 prefill 档：过 stream 档末行（Flash 2816、MTP 4096）的批均分成至多这么多行的子批，每个子批跑一次完整的 stream 档（为什么不做 AR 的 prefill 档、子批的代价：[3.5 F](#f-stream-档-ar-的落地与拼列) 折叠）。
- shared expert 在各档的形态（并进、折叠、本地）见 [3.6](#36-shared-expert)；DP 的入口（各卡只量化本卡行、推给各卡）见 [3.1 A](#a-dp-入口)。

各档的瓶颈与离峰值多远（MI300X；峰值 = FP8 稠密 2614.9 TFLOPS、HBM 5.3 TB/s；Flash、MTP 取自 M3 的 mf 复核 V10，Pro 不在现行 bench 里、取它在 bench 里时的测量）：

- **decode**：读权重的延迟与指令数、kernel 与 WG 的固定开销。w2h 族最好 Flash AR M8 2.72 TB/s（51.3%）、DP `M_r` 2 2.57 TB/s（48.5%），Pro DP `M_r` 2 2.62 TB/s（49.3%）；MTP 路由少，`M_r` 4 1.97 TB/s（37.2%）；Pro AR（TP 排法）2.92 TB/s（55%）。
- **stream**：读一遍权重的带宽（大批加功耗墙）。Flash AR M128 3.75 TB/s（70.7%）、DP `M_r` 32 3.70 TB/s（69.8%），Pro DP `M_r` 32 3.51 TB/s（66.3%），MTP AR M64 2.98 TB/s（56.2%）；Pro AR（TP 排法）3.87 TB/s（73%）。
- **prefill**：MFMA 与功耗墙（稳态顶着约 750 W，时间 ≈ 每次调用的能量 ÷ 墙功率，[1.5](#15-功耗墙与两种口径)）。Flash DP `M_r` 8192 698 TFLOPS（26.7%），Pro DP 4096 656 TFLOPS（25.1%），MTP DP 4096 564 TFLOPS（21.6%）；Pro AR 的 `Down_tp` 506 TFLOPS（19%）；Flash AR 的子批 M16384 264 TFLOPS（10.1%）。

<details><summary>算的是什么 · 为什么分三档 · 软件分层 · 两种口径的峰值</summary>

**算的是什么**（每卡在自己的 `I` 切片上）：

```text
Gate/Up  对每条路由 (t, k)，e 是它的 expert：  g, u = W1[e] · x[t]          本卡 I 个 gate 通道、I 个 up 通道
                                             mid[t, k] = SiLU(g) · u       Flash / MTP / Pro 先把 g 限到 ≤ L、u 限到 [−L, L]（L = 10）
Down     对每个 token t：                     out[t] = Σ_k w[t, k] · ( W2[e_k] · mid[t, k] )   H 个输出通道
跨卡                                          y[t] = 各卡 out[t] 之和（H 切：各卡算自己的 H/W 列，拼起来）
```

- 量化之后矩阵乘实际算「解码后的 FP8 权重 × FP8 激活」，收尾补乘三项：权重每通道的**通道因子**、激活每行（或每 1×128 组）的 **scale**，Down 再乘**路由权重** `w[t, k]`。
- 三种层、AR / DP 的输入输出约定见 [README 第 1 节](README.md#1-是什么与支持范围)；档表与调参按 Flash、MTP（4×MI300X）与 Pro（8×MI300X）各自实测调过。

**为什么分三档**：`M` 越大，每个 expert 分到的行越多。

- decode：路由没几条，排序与按块计算不划算（64 行排序块在 M128 时约 95% 是填充，单卡测量），所以不排序：Gate/Up 一个 WG 管一条路由的 16 个通道，Down 一个 WG 管一个 token 的一段 `H`。
- stream：每个 expert 几到几十行，一份权重基本只用一次：用小排序块，权重直读寄存器、只读一遍，激活全 WG 共享。
- prefill：一份权重被整块 64 行（或 128 / 256 行的大行 tile）共用：用 LDS 双缓冲把读、搬、解码、收尾都藏在 MFMA 下面。

**为什么分两族**：TP 排法每条路由要写回、再读回整 `H` 的 partial，⑤ 送的是整 `H` 的 partial；H 切先送 `mid`（每条路由 `I` 字节），Down 的 `K` 变成 `W·I`、可配大行 tile，跨卡只送本卡列的 token 和。
功耗墙下 H 切省的是能量（读 W 与写回、读回 partial），同窗对 TP 排法：Flash DP prefill `M_r` 8192 0.931×、stream `M_r` 512 0.969×，Pro DP stream `M_r` 256 0.846×、prefill 4096 0.739×（对冻结基线的 TP 排法，自测）。
Pro AR 不切：w2h 族 AR stream 档的出口按 256 列一单元（一个 wave = 64 lane × 4 个 bf16），Pro 本卡 896 列不是 256 的倍数；要切得新写 128 列（或 896 列）单元的出口，本任务用户定不切（12-16）。代价：Pro 的 ar 实例读 TP 排法的 w2，借不了 ag_rs 实例的 w2h，两实例各存一份（[1.6](#16-接新模型)）。

**软件分层**（代码入口见 [README 第 7 节](README.md#7-代码与文档索引)）：

```text
TP 层（mega_moe_tp_gfx942.py）
  · 建层：查模型档案 MODELS；权重反 shuffle 后转成私有布局（2.1；w2h 族的 w2 只转成 w2h，各卡交换）；按「通信器 + H + 批上限」共享
    hipIpc 对称工作区（收件箱、落地区、旗、epoch、奇偶字）；拥有档表、钩子、等待超时的错误位与集体重置
  · 每次调用：校验参数 → planner（plan.py）按档表定档、给出本批依次发的步 → TP 排法的步由层发，w2h 族的整批交给它的执行器（w2h/exec.py，
    每层一个，经层的发射函数发 kernel）；shared 的侧流链也是步；无 host 同步，可被 CUDA graph 捕获（w2h 族 DP 的 SDMA 缓冲除外，2.3）
kernel：TP 排法各档一个文件（decode.py / stream.py / prefill.py）+ 跨卡求和（down_tp.py、cross_rank.py）+ 共用原语（common.py）；
        w2h 族在 w2h/（每个生成器收形状 Spec，常量由它推出）
```

**峰值与分母**：2614.9 TFLOPS = MI300X 的 FP8 稠密 spec 峰值、5.3 TB/s = HBM 峰值（「占峰值」）；1135 TFLOPS / 4.55 TB/s 是本机实测的 FP8 GEMM 与 HBM 读可达（折叠里「占可达」用它）；TB/s、TFLOPS = bench 给出的每次调用数据量 / 运算量 ÷ 中位耗时，字节与 FLOPs 按本卡 `I` 算。

</details>

### 1.2 符号与术语

| 术语 | 含义 |
|---|---|
| `W`、`M`、`M_r` | 卡数；参与计算的 token 数（DP 为 `W·M_r`）；DP 每卡自己的 token 数 |
| `H`、`I`、`E`、`TOPK`、`K`、通道 | hidden；本卡中间维（权重补零到 64 的倍数）；routed expert 数；每 token 的 routed 路由数；矩阵乘的约减维（Gate/Up 为 `H`，TP 排法的 Down 为 `I`，w2h 的 Down 为 `W·I`）；权重一行算出一个输出**通道** |
| 路由、槽、槽列 | token `t` 的第 `k` 条路由 `(t, k)` 叫槽 `k`；路由张量 `[M, 槽列数]` 的第 `k` 列叫**槽列** `k`：槽列数 = `TOPK` + 1，末槽列是 FP8 shared（id = `E`）；id −1 = 屏蔽，按 0 算 |
| `R` | `M·TOPK/E`：每个 expert 平均分到的路由数（不含 shared），stream / prefill 分档的主要依据；档表的 R 界 = `M·TOPK ≤ R·E` 的最大批 |
| 档、档表、配方 | 档 = 本卡怎么算的三种做法：decode（不排序）、stream（小排序块，权重只读一遍）、prefill（64 行排序块或大行 tile）；档表 = 每个模型层每种模式一张，一行 = 上界 + 配方（这一档依次发的 kernel 与随批变的选项，[1.4](#14-分档边界与确定性)） |
| 族、TP 排法族、w2h 族 | 族 = Down 的切法与它的一整套 kernel：TP 排法族按 `I` 切、读 TP 排法的 w2（只剩 Pro AR）；w2h 族按 `H` 切、读 w2h（`w2h/` 下的 kernel 与执行器；Flash 与 MTP 的两种模式、Pro DP） |
| TP 排法的 w2、w2h | TP 排法的 w2 = 每个 expert 全部 `H` 行 × 本卡 `I` 切片；w2h = 每个 expert 本卡 `H`/`W` 行 × 全部 `W·I` 个 K，K 按 128 组重排（[2.1](#21-权重布局)） |
| Spec | w2h 族每个 kernel 生成器收的形状：`W`、`H`、本卡 `I`、`E`、`TOPK`、激活与限幅、设备的 CU 数与 XCD 数；组数与尾组、K128 步数、落地行宽与行距、段与 x 段行数、decode 的 Down WG 列数等常量由它推出；prefill 的列组（列块宽、块数）、stream Down H 的分工、P 与各界是档表字段，换形状要手选、重测（[1.6](#16-接新模型)） |
| H 切、片 | H 切 = w2h 族的 Down：每卡读 w2h 算本卡 `H`/`W` 列的整个 `K`；片 `q` = 第 `q` 张卡的 `I` 切片在整个 `K` 里那一段（Flash / MTP 4 个 128 组 + 尾组，Pro 3 个 128 组），H 切的 Down 按片读 `mid`、按片累加 |
| 128 组、尾组 | 每卡 `I` 切片按 128 个通道分的组（Flash / MTP 576 = 4 个 128 组 + 1 个 64 通道的尾组；Pro 384 = 3 个，没有尾组）：`mid` 按 1×128 组量化的单位、w2h 的 K 排列单位 |
| 主流、侧流 | 主流 = 调用方当前的 torch 流，层的主链 kernel 按序发在它上面；侧流 = 层另取的一条流，只跑 shared 的链（Pro AR 的折叠、w2h 族 DP prefill 的本地 shared，3.6）与 Pro DP prefill 非末列组的路由和与推送；靠事件分叉、汇合 |
| 排序块、`BM`、排序行、M16 块 | 路由按 expert 分组、每个 expert 补齐到 `BM`（16 / 32 / 64）行的整块，同块同属一个 expert，有效行在前、填充行在后；块里一行叫排序行，每 16 行一个 M16 块（有效的 M16 块数记 `S`） |
| 确定性排序 | 每个 expert 内按路由号（token × 槽列数 + 槽）排、只由路由决定：各卡的排序行号相同（w2h 族 DP 的 stream 与 prefill 档用它：各卡按同一排序行收发 `mid`），其余排序块内同一 expert 各行的先后不定 |
| 紧凑行、`cs` | 紧凑行 = 只数有效行的行号；`cs[b]` = 排序块 `b` 的第一条有效行的紧凑行号（确定性排序写）；stream 档 DP 的落地槽按紧凑行放 |
| 行 tile、`lm_tiles` | prefill 大行 tile 的一项的行数：Gate/Up 128 行（同 expert 相邻至多 2 个 64 行排序块）；Down 128 或 256 行（标签 `lm128` / `lm256`，至多 2 / 4 块）；`lm_tiles` = 由确定性排序的块表切出 Down 行 tile 表的单 WG kernel |
| `x` → `xq`、`xs`；`mid` → `mq`、`ms` | 输入 bf16 `[M, H]`；Gate/Up 的输出，每条路由一行 → 按行（或每 1×128 组）量化成的 FP8 与 scale |
| `routes`、`loc`、`out` | Down 按排序行写的 bf16 行；`loc[t, k]` = 路由 `(t, k)` 在 `routes` 里的行号（< 0：没有）；本卡输出 bf16 |
| partial、owner、home | 一张卡在本卡 `I` 切片上算出的整层输出（TP 排法）；负责把 `W` 份 partial 相加的卡；DP 中 token 所属的卡（`home = t // M_r`） |
| 列、列块、列组 | Down 的输出通道沿 `H`，也叫列；列块 = 跨卡求和或 Down 一项按 `H` 分的一段列（`Down_tp` 按档表，prefill H 切 128 或 256 列）；列组 = prefill H 切一次 Down launch 管的一组列块（Flash / MTP：256 列块 0–3、4；Pro：256 列块 0–2、128 列块 6） |
| 权重块、K128 步、K32 组 | 权重块 = 16 行 × 128 个 K（1 KiB，16 B 布局）；K128 步 = 沿 `K` 走一个权重块的 128 个 K；K32 组 = 一个 K128 步里的第 `g` 个 32-K 段（一个指数组）；K64 步 = stream 档 Gate/Up 的循环单位（K128 步的前半或后半） |
| lane `16g + i` | 一条 FP8 MFMA 16×16×32 的 64 个 lane：`i`（0–15）是 `A` 的行、`B` 的列，`g`（0–3）给这条 MFMA 的 32 个 K 里的第 `8g..8g+7` 个（2.1） |
| MFMA 的行与列、wave 排布 a×b | `D[16×16] += A[16×32]·B[32×16]`：行指 `A`、`D` 的行，列指 `B`、`D` 的列；decode 档 `A` = 激活（一个 token 广播到 16 行）、`B` = 权重，stream / prefill 档 `A` = 权重、`B` = 激活。wave 排布 a×b = 一个 WG 的输出块沿行（M 维：排序行或 token）分 a 份、沿列（N 维：通道或输出列）分 b 份，各 wave 一份 |
| M64 块、N64 块、M16 块、N16 块 | 按 GEMM 的 M（排序行 / token）、N（通道 / 输出列）分的块，大小写进名字；本文的「行」= M 维，「列」或「通道」= N 维 |
| 阶段、内存部分、计算部分 | 大行 tile 的 Gate/Up 与 Down 的流水步：一个 K128 步 × 一个 64 行包；每个阶段分内存部分与计算部分，两组 wave 错开一个 barrier（3.2 G、3.4 E） |
| 包、环（大行 tile） | 包 = 一个阶段要的激活：64 行 × 一个 K128 步的 FP8（M64 包，8 KiB）；Gate/Up 的是 `x` 包，Down 的是全收集来的 `mid` 包（与输入 `x` 无关）；环 = LDS 里两槽轮换放包的缓冲（`x` 环、`mid` 环） |
| 段、段计数、段旗 | 段 = SDMA 全收集的拷贝单位：一次 POLL（等段计数凑齐）+ COPY + FENCE（写段旗）；`mid` 的段：prefill 64 个排序块、stream 档 32 个；`x` 的段：按 `H` 取（Flash / MTP 768 行、Pro 576 行） |
| 路由段 | 排序的分工单位：256 条路由，每线程一条 |
| 行段 | `x` 一行 FP8 的 1 KiB（`H` 5120 有 5 个，7168 有 7 个）：DP stream 档块 64 的批由入口发首个行段，其余由 Gate/Up 的推送 WG 推 |
| 子批 | w2h 族 AR 的批过 stream 档末行时均分出的一批（Flash 至多 2816 行、MTP 4096），每个子批跑一次完整的 stream 档 |
| 落地槽、落地区 | 落地槽 = SDMA 全收集 `mid` 的目的缓冲（每卡 `W` 个槽，槽 `q` 放卡 `q` 的 `mid`）；落地区 = CU 远端写 `mid` 的目的缓冲（数据即旗，两套按奇偶轮换）：整层单 kernel 的 f32 `mid`、AR stream 档的 FP8 `mid` |
| C、X、Y | 按所在的节取义：3.5 C（`Down_tp`）里是同一个 grid 的三种 WG：C 算 Down、X 把列块的 partial 送给 owner、Y 在 owner 上相加；3.5 D、E 里是 H 切出口的三步：C = Down、X = 路由和（对端 token 在本卡列上的和）、Y = 拼列写 `out` |
| stage、推送、推送落地块 | stage = X 的本卡暂存（按 home 卡分块）；推送 = SDMA 把 stage 里各 home 卡的块拷进它的推送落地块、写推送旗 |
| 推的 WG、推送 WG、发包 WG、推送者 | 推的 WG = DP 入口里量化并推本卡行与路由的 WG（3.1 A）；推送 WG = stream Gate/Up 块 64 的批里推本卡行其余行段的 WG；发包 WG = stream Gate/Up 里提交 `mid` 全收集 SDMA 包的 WG；推送者 = 整层单 kernel DP 版里先推本卡 `x` 行的 Gate/Up 任务 |
| 路由旗、epoch、奇偶字、调用计数 | 路由旗 = DP 入口推完本卡路由后在各卡置的旗；epoch = 本次调用的旗值（存的 + 1）；奇偶字 = 本卡一字存 0 / 1、选两套接收缓冲的哪一套，用完翻转；调用计数 = 本卡一字记做过几次（2.3） |
| 单元、项 | 按所在的节取义：单元 = 跨卡求和里一个 wave 一次管的量（3.5 B、C），或 stream Down H 里片的一个 128 组或尾组（3.4 C）；项 = 大行 tile 的一份活（Gate/Up：行 tile × 一个 128 组；Down：行 tile × 一个列块），或持久化 Gate/Up 一个组一次做的活（3.2 F） |
| 改动包 Ⓐ–Ⓩ、◀ | 每个 kernel 小节的流水线下面以 Ⓐ、Ⓑ… 标的变体差异（diff），字母只在本小节内有意义；完整流程行尾的 ◀Ⓑ 标出这一行由哪个包改过 |
| one-shot、two-shot | 跨卡求和走几趟：one-shot = 每卡把整份 partial 发给其余各卡、各自全部相加（decode 交换）；two-shot = 先送到 owner 相加、再把和广播回各卡（TP 排法 AR 的其余做法） |
| PTPC、ATOM 约定、MALL | PTPC = per-token / per-channel scale（对照实现 `a8w4_ptpc` 是这样量化的单卡 A8W4 MoE）；ATOM 约定 = 上层框架的路由格式：shared 放在末槽列、id = `E`；MALL = 各 XCD 共用、在 HBM 前面的末级缓存（256 MB） |
| 错误位 | 跨卡等待超时时置的本卡粘滞位：1 = `Down_tp`；2 = decode（decode 交换、整层单 kernel）；4 = 求和（`moesum_lamport`、AR stream 档的出口）；8 = 入口（入口、排序并进、Gate/Up 收尾、H 切的各种旗、SDMA 队列空闲；2.3） |

### 1.3 相对标准 2-stage MoE 的改动

标准 2-stage MoE = 排序 → Gate/Up GEMM → Down GEMM（→ 单独 all-reduce）。层级的决策与备选见 [README 3.2](README.md#32-为什么这样设计)；kernel 级的改动：

| 改动 | 在哪一步 | 解决什么 | 一个数字 | 详见 |
|---|---|---|---|---|
| MXFP4 权重按 MFMA 取数顺序预排（16 B 布局：一个 lane 一次读一个 K32 组）、寄存器里查小表解成 FP8 | ②④ | 权重字节减半；decode / stream 受读指令数限 | Flash stream Gate/Up 块 16 比旧的 8 B 布局快 2.5–3.6% | [2.1](#21-权重布局) |
| decode 档不排序：Gate/Up 一个 WG 管一条路由的 16 个通道，Down 一个 WG 管一个 token 的一段 `H` | ②④ | 小 M 的排序块几乎全是填充 | M1 快 2.6–5.8 倍（单卡测量） | [3.2 A](#a-decode)、[3.4 A](#a-decode-混合) |
| w2h 族的 decode 档：②④⑤ 合成一个 kernel，Gate/Up 任务把 f32 `mid` 写进各卡，Down WG 先发 w2h 的读、再等 `mid`；DP 的入口也并进来 | 入口、②④⑤ | 两个 kernel 之间的边界与 launch；Down 的权重读压在 `mid` 交换下面 | Pro DP `M_r` 1 / 2 快 5.6 / 1.3%（对 TP 排法的两个 kernel） | [3.2 B](#b-整层单-kernel) |
| 自写前端：排序、量化 `x` 一次 launch，排序 WG 互不通信 | ① | 省掉全局前缀和与单独的量化 launch | 快 1.6–2.5 倍（M4096，单卡测量） | [3.1 B](#b-排序与量化) |
| stream 档：小排序块，权重直读寄存器、只读一遍 | ②④ | 中 M 一份权重基本只用一次 | Flash 形状 R24 是 prefill 的 0.97×（TP 排法） | [3.2 C](#c-streamtp-排法)、[3.4 B](#b-streamtp-排法) |
| 持久化乒乓 Gate/Up：每 CU 一个常驻 WG，两组 wave 一组算一组搬 | ② | 序言与收尾期间 MFMA 空着 | Gate/Up 耗时 Flash 形状 M16384 0.94× | [3.2 F](#f-prefill-持久化乒乓版) |
| prefill 的 `mid` 写 bf16 | ②③ | 行量化读的字节减半 | 行量化是写 f32 `mid` 时的 0.66–0.80× | [3.2 E](#e-prefill-4-wave-版)、[3.3](#33-行量化) |
| decode 交换：Down 末步直接交换未舍入的 f32 partial | ④⑤ | 省掉 Down 后的 all-reduce，少舍入一次 | 0.92–0.995×（对 decode + all-reduce） | [3.5 A](#a-decode-交换) |
| `moesum_lamport`：按 token 加 `routes` 与 all-reduce 合成一个 kernel | ⑤ | 两趟通信变一趟往返 | 0.97–0.99×（对 all-reduce） | [3.5 B](#b-路由求和与跨卡求和合一) |
| `Down_tp`：求和 WG 插在后续列块的计算 WG 之间 | ④⑤ | 单独求和时通信露出 12–21% | M ≥ 4096 藏住其中 28–61% | [3.5 C](#c-求和藏进-down-的列块) |
| DP 入口：各卡只量化自己的行，FP8 直写各卡的消费者布局 | 入口 | 汇集字节减半、不重复量化 | DP 约快 6% | [3.1 A](#a-dp-入口) |
| DP stream 档：确定性排序并进入口（先推路由，排序 WG 等齐就排） | 入口、① | 排序串在入口之后 | Flash `M_r` 5–15 bench 0.960–0.981× | [3.1 A](#a-dp-入口) |
| stream 档的 H 切：Gate/Up 收尾量化 `mid` 并送到各卡（DP 按 1×128 组、SDMA 按紧凑行全收集；AR 按行、CU 写进各卡落地区），Down 读 w2h 算整个 `K` | ②③④⑤ | 每条路由写回、读回整 `H` 的 partial（功耗墙下的能量大头）；行量化单独一次 launch | Flash DP `M_r` 512 0.969×（对 TP 排法）；Pro DP `M_r` 256 0.846× | [3.2 D](#d-streamw2h-族)、[3.4 C](#c-stream-down-h)、[3.5 E](#e-stream-档-dp-的全收集与推送)、[3.5 F](#f-stream-档-ar-的落地与拼列) |
| `mid` 全收集的 SDMA 发包并进 stream Gate/Up（一个发包 WG 提交 `W` − 1 条队列） | ②⑤ | 单独的发包 kernel 与它的 launch | Flash DP `M_r` 8–256 快 1.4–5.6% | [3.2 D](#d-streamw2h-族) |
| prefill 档的 H 切：x 由 SDMA 按 token 最小 routed expert 号的顺序全收集、Gate/Up 每项只等它要的 x 行；大行 tile 的 Gate/Up 与 Down；`mid` 按 1×128 组量化、SDMA 全收集；跨卡只推本卡列 | 入口、②④⑤ | `Down_tp` 每列块重取激活、M64 小 tile；跨卡送整 `H` 的 partial | Flash DP `M_r` 8192 0.931×（对 `Down_tp`）；Pro DP 4096 0.739× | [3.2 G](#g-prefill-大行-tile-版)、[3.4 E](#e-prefill-大行-tile)、[3.5 D](#d-prefill-的全收集与推送) |
| DP prefill 档的 shared 每卡只算本卡行、在侧流上与入口并行 | 入口、shared | 折叠的 shared 串在入口之后 | `M_r` 1024–4096 0.88–0.93× | [3.6 B](#b-本地) |
| shared：decode 并进 routed 的 kernel（混合） | ②④ | 不为 shared 另做求和 | 混合是折叠的 0.91×（Flash 形状 M4） | [3.6](#36-shared-expert) |
| shared：当 expert `E` 的块并进流式 Gate/Up 与 Down（w2h 族的整个 stream 档、Pro AR 按 M），权重预排成解码后的样子 | ①②④ | 侧流折叠要在求和前等汇合 | Pro AR M1024 0.975× | [3.6 C](#c-并进-routed) |
| prefill 的 shared Down 不单独发 GEMM，作 `Down_tp` 每列块的 C_s 任务（Pro AR M ≥ 8192） | ④ | shared Down GEMM 串在关键路径上 | Pro AR M32768 0.937× | [3.4 D](#d-prefilltp-排法)、[3.6 A](#a-折叠) |

### 1.4 分档边界与确定性

**档表**：每个模型层每种模式（AR 按 `M`、DP 按 `M_r`）一张，一行 = 上界 + 配方；批取第一条装得下的行，planner 由它定出依次发的 kernel 步。
行有六种：TP 排法族的 decode / stream / prefill 行，w2h 族的 decode / stream / prefill 行；同一张表里 decode、stream、prefill 行依次排、上界递增，末行不设上界（设子批的 AR 表除外：过末行的批均分成至多末行上界的子批、每个子批再查表）。
import 时（建 `MODELS`）先查各表的行序与配方，再查表里用到的 kernel 对形状的前提，不满足的一次列全：只拒不放，出路是新写 kernel 变体或不开那条路径（[1.6](#16-接新模型)）。

现行 6 张表（上界 配方；R 界后括号里是解析出的批；`·` 分行；w2h 族 stream 行的三元组是 Down H 的（wave 数，每 wave 的 N16 块数，在途读））：

| 模型层 | AR（按 `M`） | DP（按 `M_r`） |
|---|---|---|
| Flash | 1 w2h decode 先解码 · 16 w2h decode · R1（64）w2h stream 块 16 (4, 2, 4) · 136 块 32 (4, 4, 4) · 256 块 32 (4, 2, 4) · R13（832）块 32 XCD 分组 4 · R44（2816）块 64 (8, 2, 8) XCD 分组 4；CUDA graph 捕获里 decode 只到 9；子批 | 4 w2h decode · R1（16）w2h stream 块 16 (4, 2, 4) · 64 块 32 · R25（400）块 32 XCD 分组 4 · R70（1120）块 64 (8, 2, 8) XCD 分组 4、入口只发首块 · 4096 w2h prefill P 2 列组 256 × 4 + 256 × 1 · 不设 同上 P 4 |
| MTP | 1 w2h decode 先解码 · 12 w2h decode · R1（42）w2h stream 块 16 (4, 2, 4) · R2（85）块 32 · R13（554）块 32 XCD 分组 4 · R96（4096）块 64 (8, 2, 8) XCD 分组 4；子批 | 4 w2h decode · R4（42）w2h stream 块 16 (4, 2, 4) · 64 块 32 · R20（213）块 32 XCD 分组 4 · R90（960）块 64 (8, 2, 8) XCD 分组 4、入口只发首块 · 1536 w2h prefill P 2 列组 256 × 4 + 256 × 1 · 不设 同上 P 4 |
| Pro | 22 TP decode · R0.75（48）TP stream 块 16 · 256 块 32 · R13（832）块 32 shared 折叠 · R56（3584）块 64 流式 `Down_tp`（7 × 1024 列，X / Y 32 / 16）· 8191 TP prefill `Down_tp`（14 × 512 列）shared 折叠 · 8192 shared Down 作 C_s · 不设 同上、X / Y 48 / 24 | 2 w2h decode · 32 w2h stream 块 16 (4, 2, 4) · R25（200）块 32 XCD 分组 4 · 576 块 64 (4, 2, 4) XCD 分组 4、入口只发首块 · 1152 w2h prefill P 2 列组 256 × 3 + 128 × 1 · 不设 同上 P 4 |

- w2h 族 stream 与 prefill 行的入口 WG 数：stream 档都是 64，prefill 档 Flash 与 MTP 64、Pro 16；w2h 族的 shared 在 stream 档恒并进、prefill 档恒本地；TP 排法 stream 行不写 shared 的是并进。
- XCD 分组 4 = routed 排序块 4 块一组发到同一个 XCD（同 expert 的相邻块共用一个 L2）；规则是总行数 `M` > 256（DP 按 `W·M_r`），MTP AR 例外从 86 起。
- 入口只发首块 = DP 入口只发每行首个 1 KiB 行段，其余由 Gate/Up 的推送 WG 边算边推（[3.1 A](#a-dp-入口)、[3.2 D](#d-streamw2h-族)）。

**边界怎么定**：没有可移植的成本模型；按实测（同窗 A/B）或规则定，逐条依据在折叠里的表，换形状要重测（清单也在折叠里）。各界按依据分五种：

- 同窗实测的交叉点：Flash AR 捕获里 decode 9 / 10；MTP AR decode 12 / 13、子批上限 4096、XCD 分组起点 86；MTP DP 的 4、213、960、1536（P 2 → P 4 的 1536：1536 / 2048 / 2560 用 P 4 快 0.8 / 0.4 / 0.6%，3072 / 4096 又是 P 2 快 2.2 / 0.8%，由余数决定、不单调；没有按余数再分行，依据未记录）；Pro AR decode 22、`moesum_lamport` 到 832、stream 上限 R56、C_s 从 8192；Pro DP 的 2、32、576、1152。
- 噪声内留初值：MTP DP 块 16 / 32 的 R4（42）：12–64 两种块互有 ±2%，留设计初值。
- 两种路由的最坏损失相近处：Flash DP 的 stream → prefill 1120 / 1121（交叉点均匀路由约 1056、Zipf 0.7 约 1250）。
- 仍快的最大测点：Flash DP decode 4（`M = 4·M_r ≤ 16`，同 AR）、块 16 到 16；Flash DP 的 P 4 从 4097（4096 用 P 4 慢 2.2%）。
- 规则或沿用（都没在 w2h 族上重测；出处见折叠的表，「旧测」= 冻结基线之前在 TP 排法或旧 H 切族上的实测，原表在提交 f2cf539e37 的本文 1.4 折叠）：Flash AR eager 的 decode 16（TP 排法上定）、块界 R1 / R13（TP 排法上测、旧 H 切族沿用）与子批 R44（TP 排法 stream 档在 `I` ≥ 512 时的上限常量，不是交叉点）；Flash DP 与 Pro DP 的块 32 / 64 界 R25（Flash 400、Pro 200：Pro DP 在 TP 排法上测的交叉点）；XCD 分组按 `M` > 256。

**确定性**：

| 性质 | 成立范围 | 例外与说明 |
|---|---|---|
| 各卡逐位一致 | 全部路径 | 跨卡按卡号序（H 切按片序）在 f32 里相加、只舍入一次，谁来加都一样；H 切每列只由一张卡算 |
| 两次调用逐位一致 | 全部路径 | 每个和都按固定次序在 f32 里加（舍入次数表在折叠），与排序块内的行序无关 |
| DP 与 AR 逐位相同 | 三种层的 decode 档（Flash 与 MTP `M_r` 1–4、Pro 1–2；用例只核 `M_r` 1；其余 `M_r` 没核，推断：与 `M_r` 1 同一计算体、同一求和次序） | stream 与 prefill 档只在判据内一致：DP 的 `mid` 按每卡 `I` 切片的 1×128 组量化（AR 按行），prefill 另由大行 tile 的 Down 合并组 scale、shared 在 home 卡整个算；`x` 全为 ±inf 的行两种模式各出一组有限值、不逐位（原因未查） |
| CUDA graph 重放与 eager 逐位相同 | 除 Flash AR M 10–16 外全部 | Flash AR M 10–16 在捕获里走 stream 档、eager 走 decode 档：两档的量化与求和次序不同、输出 bf16 舍入 2 次对 1 次，只在判据内一致（stream 档对 FP32 参考 calc_diff 2.8e-6–3.0e-6）；同一档的重放与 eager 逐位相同 |
| 前提 | 没有等待超时 | 超时那次输出作废、置错误位，集体重置前之后的调用也可能错（[2.3](#23-跨卡同步)） |

<details><summary>配方的字段 · 建表校验 · 边界的实测 · 换形状重测清单 · kernel 前提 · 舍入次数 · DP 与 AR 的其余差别</summary>

**配方的字段**（plan.py；`MODELS` 每行另有形状、模式、部署的批与 4 个钩子：`w2h_modes`（哪些模式走 w2h 族）、`xcds`（按几个 XCD 分活，默认 4，Flash 与 Pro 8）、`decode_w_aux`（TP 排法 decode 读权重的缓存策略）、`act`（激活表的键，三种层都是 SwiGLU）；另有层性质 `w2h`（只有 Flash 设：w2 只作 w2h，表里不许 TP 排法行，ag_rs 层的 `max_local_tokens` 另查 H 切的 32 位偏移））：

| 行 | 字段 | 现行取值 |
|---|---|---|
| TP decode | 无：Gate/Up 与混合 Down 两个 kernel（3.2 A、3.4 A） | Pro AR |
| TP stream | 块 16 / 32 / 64；shared 并进或折叠；Down 与出口：`moesum_lamport` 或流式 `Down_tp`（列块数、X / Y、tile） | Pro AR：M ≤ 256 与 ≥ 833 并进、257–832 折叠；≤ 832 `moesum_lamport`，其后流式 `Down_tp` |
| TP prefill | `Down_tp` 的字段；shared 折叠或 C_s（shared Down 作 `Down_tp` 每列块的 C_s 任务） | Pro AR：M ≤ 8191 折叠、≥ 8192 C_s |
| w2h decode | 先解码（AR 首行：Down 等 `mid` 之前先把 w2h 解成 FP8 操作数，3.2 B） | Flash、MTP 的 AR M1 |
| w2h stream | 块 16 / 32 / 64；Down H 的分工（wave 数，每 wave 的 N16 块数，在途读）；XCD 分组块数；入口只发的首块数（只 DP）；入口 WG 数（只 DP） | 见上表 |
| w2h prefill | P（Down 行 tile 64·P 行，2 / 4）；列组（依次（列块宽 128 / 256，块数），末两组列块宽相同时按整轮分项）；入口 WG 数 | 见上表 |
| 表的属性 | 捕获界（AR：CUDA graph 捕获里与 `prepare` 的预热中 decode 行止于此）；子批（AR：过末行的批均分） | Flash AR 捕获界 9；Flash、MTP 的 AR 设子批 |

**建表校验**（import 时，违反即 ValueError）：每种模式一张表；行按上界严格递增，decode、stream、prefill 行依次排；decode 行 AR 的 `M`、DP 的 `W·M_r` ≤ 32（decode 交换与整层单 kernel 的缓冲）；w2h 族的行只在 `w2h_modes` 列出的模式的表里（`check` 先查 `w2h_modes` 是本层模式的子集）；TP 排法的三种行只在 AR 表、且层没设 `w2h`；先解码只在 AR；w2h stream 行：块 16 / 32 / 64，Down H 4 / 8 个 wave、每 wave 偶数个 N16 块、一个 WG 的列宽整除本卡 `H`/`W`，入口只发的首块数少于一行的 1 KiB 行段数且只在 DP，一块的落地行放得进 Down H 的 LDS；w2h prefill 行：只在 DP，P 2 / 4，列组按 128 / 256 列块、各组起点对齐本组列块宽、合计本卡 `H`/`W`、2–8 组、末组 1 块；TP stream 行：块 16 / 32 / 64、shared 并进或折叠、出口 `moesum_lamport` 或流式 `Down_tp`，`Down_tp` 字段只随流式 `Down_tp`；TP prefill 行：要 `Down_tp` 字段、shared 折叠或 C_s；捕获界只在 AR 表、小于 decode 末行的上界；子批只给末行是 w2h stream 行的 AR 表；不分子批的表末行不设上界，只有它可以不设。
建表不查、到规划、设权重或编译时才断言：`Down_tp` 的列块字段、shared 的形状（只收一个与 routed 同 `H`、`I` 的 FP8）、混合 decode 的 LDS、TP 排法的 w2 要补零后的本卡 `I` 是 128 的倍数（16 B 布局）、TP 排法 prefill 的 Down 要 `K`（本卡 `I`）≤ 512（一个排序块 64 行的 `mq` 一次进 LDS）。

**边界的实测**（「0.93×」= 左侧方案耗时 ÷ 右侧；同窗 = 同一时段交替计时）：

| 边界 | 规则 | 依据（实测） |
|---|---|---|
| Flash AR decode → stream | eager 16 / 17；CUDA graph 捕获里 9 / 10 | 捕获里（stream ÷ decode，graph 三种口径 K 一图四次背靠背 / B 重放前对齐 / F 重放前冲缓存）：M9 0.955 / 0.973 / 1.033、M10 0.890 / 0.901 / 0.967、M12 0.867 / 0.943 / 0.983，冷缓存 M9 慢，取 9；sglang 的 decode 一步一张图、MoE 夹在 attention 与它的 all-reduce 之间，按层间上下文再测（一图 8 层）M10–12 界 9 快 7–12%。eager 的 16 是两 kernel 版上定的界，没在 w2h 族上重扫；背靠背受主机下发限（stream 档每次调用下发约 130–320 µs、decode 档约 100 µs）。旧测（TP 排法，stream ÷ decode）：eager bench 协议 M10 0.98–0.99、M13 0.92–0.94、M16 0.84，背靠背 M9–12 1.5–2.4×、M13 1.2–1.3×、M14–16 0.94–1.27，两种 eager 口径不一致，eager 留 16 |
| Flash AR 块 16 / 32 / 64 与子批 | R1（64）、R13（832）；子批至多 2816 行（R44） | 块界是旧测（TP 排法，同窗）：由 12 / 28 改 0.75 / 13 时 M1280 0.962×，AR 第一个界取 1（M64 仍走块 16）、配 `moesum_lamport` 到 M512 后 M64 1.002×、M1024 0.952×；旧 H 切族的 AR stream 沿用这组界，换到 w2h 族时参数与界不变（kernel 与旧 H 切族 ISA 逐字同）。R44 是 TP 排法 stream 档在 `I` ≥ 512 时的上限常量（旧测里 R48 / 56 的 stream 仍比 prefill 快：0.881 / 0.938×），旧 H 切族的 AR 拿它当子批长度；w2h 族上没有重扫（MTP 扫过，取 R96，见下） |
| Flash AR M1 先解码 | 只首行 | 对冻结基线（旧版整层单 kernel，每 WG 512 线程）：不先解码 M1 慢 7.5%，先解码后 3%，再加「先轮询 `mid` 行首字、先量化全部行」到 1–2%（3.2 B 折叠） |
| Flash DP decode → stream | `M_r` 4 / 5（`M = 4·M_r ≤ 16`） | w2h 族 decode `M_r` 1 / 2 / 4 对冻结基线快 2.9 / 3.8 / 5.4%；5–8 没测 |
| Flash DP 块 16 / 32 / 64 | `M_r` 16 / 17、R25（400 / 401） | 16 用块 16 是块 32 的 0.989×；R25 沿用 Pro 在 TP 排法上测的交叉点（旧测：Pro DP 块 64 是块 32 的 R24 1.035×、R26 0.985×、R28 0.955×），Flash 上没测 |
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
| Pro AR decode → stream | 22 / 23 | decode 是 stream 的 M8 0.76×、M16 0.90×、M20 0.95×、M24 1.02×（decode 权重非临时读之后） |
| Pro AR 块 16 / 32 / 64 | R0.75（48）、R13（832） | 块 32 是块 16 的 R0.5 1.019×、R1–12 0.92–0.99×；块 64 只配流式 `Down_tp`，所以块 32 / 64 的界就是下一行的 832 |
| Pro AR `moesum_lamport` → 流式 `Down_tp` | 832 / 833 | 流式 `Down_tp`（块 64）是 `moesum_lamport`（块 32）的 M768 1.019×、M832 1.001×、M896 0.993×、M1024 0.973×；块 32 的 `Down_tp` 1.06–1.16× |
| Pro AR stream → prefill | R56（3584） | stream 是 prefill 的 R32 / 40 / 48 / 56 / 64 = 0.84 / 0.90 / 0.96 / 0.98 / 1.09× |
| Pro AR 的 C_s | 8192 起 | 整层 M8192 / 16384 / 32768 0.988 / 0.967 / 0.937×，M4096 不快 |
| Pro DP decode → stream | `M_r` 2 / 3 | `M_r` 3 / 4 走 w2h 族 decode 214 / 280 µs、走 stream 档 190 / 231 µs（decode 慢 13% / 21%） |
| Pro DP 块 16 / 32 | `M_r` 32 / 33 | 块 16 到 32 都比块 32 快；块 32 / 64 的 R25 沿用 TP 排法上测的交叉点 |
| Pro DP stream → prefill | 576 / 577 | 块 64 对 TP 排法的 prefill 384 / 448 / 512 / 576 快 9.3 / 7.5 / 4.2 / 1.9%；对 w2h 族 prefill 640 / 704 慢 5 / 9% |
| Pro DP prefill P 2 → P 4 | 1152 / 1153 | 1280–2048 用 P 4 快 1.0–1.9%，1024 用 P 4 慢 3.3%，4096 持平 |
| 持久化 Gate/Up（TP prefill） | `H` ≥ 5120、`E` ≥ 256、路由 ≥ 98304（Pro M ≥ 16384）；规划时算，不写进表 | Gate/Up 耗时对 4 wave 版（Flash 形状）：路由 49152 1.02×、98304 0.94×；门槛取在输、赢两点之间 |
| XCD 分块（TP prefill 的 Gate/Up 与 `Down_tp`） | `H` ≥ 5120、路由 ≥ 16384 | 同一排序块的各通道格与同 expert 的相邻块共用一个 XCD 的 L2：Flash 形状 M32768 0.96×；Pro 按 4 个 XCD 分时 M4096 慢 1.3% |

实测用的路由：bench 与用例相同，每个 token 均匀随机取不重复的 routed expert；路由偏斜时每个 expert 按自己的行数补整块，`R` 只是平均值，这些边界会不会移动大多没有评估（例外：Flash DP 的 stream → prefill 界按均匀与 Zipf 0.7 两种路由定）。

**换新形状要重测什么**：写成具体批的界（decode 上限、`moesum_lamport` 的行数、捕获界、子批上限）与各阈值本身；排序块的界与 XCD 分组起点；w2h 族 stream 行的 Down H 分工（看寄存器）与入口只发的首块数；prefill 的 P 与列组的分法；XCD 数（Flash 与 MTP 同在 MI300X 上，前者 8、后者 4 才最快）。写成规则、直接套的：R 界按新层的 `E`、`TOPK` 解析；持久化与 XCD 分块按路由数且 `H` ≥ 5120；列组合计本卡 `H`/`W`、末组 1 块。

**kernel 前提**（报错「<层名> <形状>: the kernels of its tables need <规则>」，每条的文字带 kernel 模块里的常量名与值，kernel 里的断言引同一个常量）：

| 前提 | 哪些 kernel、为什么 | 出路 |
|---|---|---|
| 全层：激活在激活表里；`W` ∈ {2, 4, 8}；`H` 是 512 的倍数 | 激活表一项 = 限幅段 + 激活段 + kernel 名后缀；跨卡 kernel 按（卡号 + k）&（`W` − 1）找对端；排序 kernel 一个 wave 一次量化一行的 512 列 | 激活表加一项；`H` 3584 这类要按 512 B 段发行的入口 |
| 有 DP 表：路由宽（`TOPK` + 1）≤ 15、`H` 是 1024 的倍数 | DP 入口收件箱每行的 128 B 行尾放 scale 与每列的 id、权重；入口按 1 KiB 行段发行 | 放宽行尾、按 512 B 段发行；或不收 DP |
| TP decode 行：路由宽 ≤ 16 | 混合 decode Down 一列一个 wave（WG ≤ 1024 线程） | 一个 wave 管多列；或表里不设 decode 行 |
| 流式 / prefill `Down_tp`：`W` ∈ {4, 8} | `Down_tp` 的列块与 owner 按 4 / 8 卡写 | 2 卡版要新写 |
| w2h 族：`W` 是 4 或 8；`I` 是 64 的倍数（有尾组时 `W` 是偶数）；`H`/`W` 是 128 的倍数 | 发包与推送一个 wave 管一条对端队列、WG 至多 8 个 wave；尾组两张卡并进一个 K128 步；Down 的列块至少 128 列 | 新写变体 |
| w2h stream：`I` ≤ 1024 | stream Gate/Up 一块至多 16 个 64 通道的 WG（一代到达 16 次） | 加大一代 |
| w2h AR stream：`H`/`W` 是 256 的倍数 | AR 出口一个单元 = 64 lane × 4 个 bf16（Pro 896 不过，所以 Pro AR 不能直接换族） | 128 列单元的出口 |
| w2h decode：`I`/16 ≥ `W`；它的 LDS ≤ 64 KiB | 编号最小的 `W` 个 Gate/Up 任务各给一张卡推本卡行；Down WG 把各路由列与 shared 的 `mid` 行量化进 LDS | 推送者另排；或不设 decode 行 |
| w2h prefill：`H` 是 512 的倍数；`E` ≤ 510；64 行 `x` ≤ 4 MiB | 大行 tile Gate/Up 一个指数差字管 4 个 K128 块；x 定序按 token 最小 routed expert 号计数（512 个计数器）；x 段至少 64 行、一段是一个 SDMA 包 | 加计数器；或不开 prefill 行 |
| 设备：XCD 数是 ≤ 8 的 2 的幂、整除 CU 数（构造时查） | 大行 tile Gate/Up 的取票队列按 XCD 排，Down 按 XCD 分块 | — |

**舍入次数**：

| 路径 | 输出 bf16 舍入次数 | 求和次序 |
|---|---|---|
| decode（两族） | 1 | 本卡路由 f32 累加；跨卡交换未舍入的 f32 partial（w2h 族：各卡收本卡列的 `W` 片），按卡号序（片序）相加后舍入一次 |
| TP stream：`moesum_lamport`、流式 `Down_tp`（Pro AR） | 3（路由行、本卡 partial、跨卡和） | 本卡按槽号序 f32 加，跨卡按卡号序 f32 加 |
| TP prefill（Pro AR） | 3 | 路由行舍入平局远离 0；跨卡按卡号序 |
| w2h stream AR | 2（路由行、token 和） | Down H 按片在 f32 里加（acc = fma(片点积, 行 scale, acc)），乘通道因子与路由权重后舍入；出口按槽号序 f32 加 token 的各路由行（含 shared）；各卡的列原样拼进 `out` |
| w2h stream DP | 2 | Down 按片、片内按 1×128 组在 f32 里加（acc = fma(组点积, 组 scale, acc)），乘通道因子与路由权重后舍入；按槽号序 f32 加；推来的列原样写进 `out` |
| w2h prefill（DP） | 3（路由行、token 和、加 shared） | 路由行已乘组 scale、舍入（平局远离 0）；按槽号序 f32 加（乘路由权重）后舍入，home 再与 shared 做 f32 加、舍入（同 torch.add） |

- 中间量化点：`x` 按行量化成 FP8（[2.2](#22-量化与舍入点)）；`mid` 在 TP 排法与 w2h 族 AR 按行、w2h 族 DP 按每卡 `I` 切片的 1×128 组；prefill 档的 Gate/Up 先把 `mid` 舍入成 bf16 再量化（多一次舍入，精度守护用例核过误差 ≤ 按行量化 f32 的 1.05 倍）；decode、stream 档的 `mid` 是 f32。
- shared：decode 档在 f32 里与 routed 一起加；折叠时 shared 的输出先存成一行 bf16，再当一条路由加；stream 档并进时与 routed 同路（H 切里是末条路由）；w2h 族 DP 的 prefill 档由 home 卡本地算 shared，最后与路由和相加。

**DP 与 AR 的其余差别**：入口之后各卡都有全量 `M` 行的 `xq` / `xs` 与路由（3.1 A），①–④ 在 `M` 行上算；出口的 owner 固定是 token 的 home 卡：H 切每卡算全部 token 的本卡列、把对端 token 的和推给 home 卡，末步 Y 拼列。入口缓冲要在 32 位偏移内（`W`·`max_local_tokens`·(`H` + 128) B < 2³¹），每卡 `max_local_tokens` 因此有上限（超了建层报错：MTP 102300、Pro 36792）；设了 `w2h` 的层（Flash）另查 H 切的落地槽与路由和（按排序行）也在 32 位偏移内：33946。MTP 与 Pro 建层不查后一项，也走不到：w2h 族的落地槽每槽 64 位基址，只有按排序行读 Down 输出受 32 位偏移限（3.4 E），它们要到 `M_r` 69237、24462，高于 forward 的 2³¹ 检查放行的 52428、18724（README 第 6 节）。前提：每卡每次调用至少有 1 个 home token（`M_r` ≥ 1），跨调用复用的论证依赖它（2.3）。

</details>

### 1.5 功耗墙与两种口径

两种计时口径的结论可能相反：减能量的改动两种口径都兑现，只省周期的改动多半只在 bench 口径里显出来；两口径不一致时按背靠背取舍。

- **bench 口径**（README 第 4 节的冻结 bench）：每次调用前写 512 MiB 冲掉 L2 / MALL、空等 max(200 µs, 2 × 各卡主机下发的最大值)、对齐各卡，30 次取中位与最慢卡。CUDA graph 例（Flash AR M 1–136，sglang 的 decode 口径）一图 4 次调用、连续重放，取最慢卡的中位 ÷ 4。**背靠背**：连续调用，不冲缓存、不空等。
- **功耗墙**：Flash DP `M_r` 1024–8192 本实现与 hybrid-eval 的平均功率都在 749–757 W（墙 750 W），背靠背时间 ≈ 每次调用的能量 ÷ 功率。**动态能量** = 实测能量 − 248 W × 时长（248 W = 单 wave 自旋的空转功率），背靠背时间 ≈ 动态能量 ÷ 约 500 W。
- **机理**：空等超过一个门槛（约 0.8–1 ms）后，功耗固件在下一次调用开头压时钟：调用内平均功率先冲过 750 W 再被压（`M_r` 1024 的 Gate/Up 段 bench 605–656 MHz、背靠背 790–839 MHz）；空等短于门槛时，调用吃到空等后的高时钟。单卡 FP8 GEMM 空等 400 µs 不慢，800 / 1000 / ≥ 1300 µs 是背靠背的 1.16 / 1.22 / 1.25 倍；拷贝不受影响。
- **后果**：bench 口径下 `M_r` 1024 起的批都落在门槛之上，对 hybrid-eval 的比值随机器的门槛变；README 第 6 节记了这一已知差距。

### 1.6 接新模型

加一个模型层 = `MODELS` 加一行（形状、模式、部署的批、钩子）+ AR / DP 两张档表 + 用例；表外的形状不受理，没有通用回退。
先选族：w2h 族的前提（下面的规则名）都满足就用它——只存 w2h、DP 的入口并进各档、各 kernel 的常量由 Spec 推出，只需写表与调参（MTP 就是这样接进来的：与 Flash 共用全部 kernel，只差档表）；不满足、又不值得新写变体的模式才读 TP 排法（现在只有 Pro AR；TP 排法族只剩 AR 的 kernel，DP 必须走 w2h 族：TP 排法的行放进 DP 表报 `TP-layout rows (Decode, Stream, Prefill) on ar tables, not ModelLayer.w2h`）。
Pro AR 就是卡在前提上的例子：`w2h ar: H / world a multiple of hsplit.CAT_UNIT_COLS (256)`——AR stream 档的出口一个单元 = 64 lane × 4 个 bf16 = 256 列，Pro 本卡 896 列不过；出路是新写 128 列（或 896 列）单元的出口，本任务用户定不切（12-16），代价是 Pro 的 ar 实例借不了 ag_rs 实例的权重（2.1 折叠「两个实例只存一份」）。
import 时先逐行查各表的契约（一次报一条），再查表里 kernel 对形状的前提（一次列全）；档界与调参没有可移植的成本模型，写成规则的直接套、其余在新形状上同窗重测（[1.4](#14-分档边界与确定性) 折叠的清单）。

| 步骤 | 做什么 | 要点 |
|---|---|---|
| ① 加一行 | 名字；形状（`W`、`H`、`E`、`TOPK`、本卡 `I`、一个 FP8 shared）；模式；`w2h_modes`；部署的批（只作记录）；`xcds` 等钩子 | 钩子管各档共用、不随批变的东西（1.4 折叠「配方的字段」） |
| ② 写两张档表 | AR 表按 `M`、DP 表按 `M_r`；decode、stream、prefill 行依次排、上界递增，界写整数或 R 界 | 从最接近的现有层抄起：R 界按新层的 `E`、`TOPK` 重新解析，抄来的行可能不再递增 |
| ③ import 校验 | 表契约 → kernel 前提 | 前提只拒不放：出路是新写 kernel 变体，或不开那条路径 |
| ④ 激活 | 不是 SwiGLU：激活表加一项，层的受理表加对应，用例的参考加这种激活 | 一项 = 限幅段 + 激活段 + kernel 名后缀 + 手排收尾的 VALU 权重 |
| ⑤ 调参与重测 | 2 的幂扫 M 定区间，界两侧逐点同窗 A/B；Down H 分工与提前量按编译产物的寄存器挑候选 | 按 `H` ≥ 5120 写的 TP prefill 规则（XCD 分块、持久化 Gate/Up）在更小的 `H` 上全关 |
| ⑥ 用例与文档 | 每个表行至少一行路径表，CPU 核对规划与覆盖；README 1 / 3.1 / 4 / 5、本文 1.4 的表与依据 | bench 区冻结，新形状的用例另起形状字典 |

换形状时分两类：下表是 Spec 推出的常量（规则即代码里的推法，不用调；其中 stream Down H 的两行还随表行的三元组与块大小变）；再下一张是档表字段与钩子，要手选、换形状要重测。三列是现行的值：

| 常量 | 规则 | Flash | MTP | Pro |
|---|---|---|---|---|
| 本卡列 | `H`/`W`，要是 128 的倍数 | 1280 | 1280 | 896 |
| 整 128 组 · 尾组宽 · 组数 | `I` // 128 · `I` % 128（0 或 64）· 整组数 +（有尾组时 1） | 4 · 64 · 5 | 4 · 64 · 5 | 3 · 0 · 3 |
| Down 的 K128 步 | `W` × 整组数 +（有尾组时 `W`/2：两张卡的尾组并成一步） | 18 | 18 | 24 |
| prefill 落地行（B） | `I` 个 FP8 + 组数个 f32 组 scale | 596 | 596 | 396 |
| stream DP 落地行距（B） | 16 × ⌈落地行 / 16⌉，取到奇数个 16 B：16 行同时读 16 B 落在不同的 LDS bank | 624 | 624 | 400 |
| stream AR 落地行（B） | `I` + 16（FP8 + 16 B 的行 scale） | 592 | 592 | —（Pro AR 不走 w2h 族） |
| 段 | stream 32 个排序块、prefill 64 个：Gate/Up 计数、SDMA 拷贝、Down 等旗的单位 | 32 · 64 | 32 · 64 | 32 · 64 |
| stream Gate/Up 每块的 WG | 有尾组：`I`/64 个 4 wave 的 WG（两两合一组）；无尾组：块 16 / 32 同上，块 64 每个 1×128 组一个 8 wave 的 WG | 9 | 9 | 6；块 64 为 3 |
| stream Down H 每块的 WG | 本卡列 ÷（16 × 每 wave 的 N16 块数 × wave 数） | 10 / 5 | 10 / 5 | 7 |
| 发包 WG 的队列 | 4 个 wave 轮流管 `W` − 1 条：wave w 管队列 w、w + 4、… | 每 wave 至多 1 条 | 同左 | wave 0–2 各 2 条、wave 3 1 条 |
| x 段行数 | min(768, 4 MiB ÷ `H` 向下取到 64 的倍数) | 768 | 768 | 576 |
| prefill 的发包与推送 WG | 64 × `W` 个线程：wave k（k < `W` − 1）给到 rank + 1 + k 号卡的队列写包 | 256 | 256 | 512 |
| prefill 常驻 WG · XCD 块 | Gate/Up 与 Down 都是 CU 数个 WG；Gate/Up 每块 40 项，Down 每块 CU 数 ÷ XCD 数项 | 304 · 40、38 | 304 · 40、76 | 304 · 40、38 |
| decode 的 Down WG 列数 | 4 个 N16 块（64 列），条件：本卡列是 64 的倍数，且一个路由 wave 的权重寄存器 ⌈`TOPK`/3⌉ 列 × 4 块 × 每块 ≤ 128（每块 = 4·整组数（每组一条 16 B）+ 指数差字数（整组数是 4 的倍数时整组数/4，否则 ⌈整组数/4⌉ + 1）+ 1 个通道因子 + 有尾组时 3（尾组半块 8 B 与它的指数差字））；否则 2 个（32 列） | 2 列 × 4 × 21 = 168 > 128 → 32 | 1 列 × 4 × 21 = 84 → 64 | 2 列 × 4 × 15 = 120 → 64 |
| decode 的 LDS（≤ 64 KiB） | max(Gate/Up 区, Down 区)，各段按 16 B 取整：Gate/Up 区 = `H`（`x` 的 FP8 行）+ 512 + 16 + 96（部分和、行最大、小表）；Down 区 = (3·⌈`TOPK`/3⌉ + 1)·`I`（各路由 wave 与 shared 的 `mid` 行）+ 路由宽 × 16 × Down WG 的 N16 块数 × 4（partial）+ 4 × 96（每 wave 一套小表） | max(5744, 5312) = 5.6 KiB | max(5744, 3712) = 5.6 KiB | max(7792, 4864) = 7.6 KiB |
| stream Down H 的 LDS（「一块的落地行放得进 LDS」，≤ 64 KiB） | 128（小表）+ `BM` × 落地行距 + 16；行距 DP 取上面的 stream DP 落地行距，AR 取 stream AR 落地行 | DP 块 16 / 32 / 64：9.9 / 19.6 / 39.1 KiB；AR：9.4 / 18.6 / 37.1 KiB | 同 Flash | DP 6.4 / 12.6 / 25.1 KiB |
| DP 每卡 `M_r` 的 32 位偏移上限 | 排序行上界 rows = 64·⌊(`W`·`M_r`·`TOPK` + min(`E`, `W`·`M_r`·`TOPK`)·63) / 64⌋，route_sum / Y 按排序行读 Down 输出的偏移要 rows ·（`H`/`W`）· 2 ≤ 0x7FFFFE00 B；其余 H 切缓冲每槽 / 每块用 64 位基址。另两道检查：建层的入口收件箱 `W`·`max_local_tokens`·(`H` + 128) < 2³¹，forward 的 max(`M`·`TOPK`·`I`·4, `M`·`H`·2) < 2³¹。检查范围：只有设了层性质 `w2h`（现只有 Flash）的 DP 层建层时查（式子是 rows · max(`W`·落地行, `H`/`W`·2)，`W`·落地行一项在 w2h 族里并不成立，会多拒：Pro 若设会只到 13618）；MTP、Pro 不查，靠上限高于 forward 放行的值。新形状不设 `w2h` 时不会自动拦：接新层要按本行的式子核，上限低于 forward 放行值就设 `w2h` 或加检查；建层对所有 w2h 族 DP 层统一按本行查是后续（代码没改） | 33946（建层报错拦住；forward 放行到 38836） | 69237（高于 forward 放行的 52428，走不到） | 24462（高于 forward 放行的 18724，走不到） |
| decode 每 token 的 Gate/Up 任务 · Down WG | （路由宽 + 1）× `I`/16（shared 拆成两半）· 本卡列 ÷ Down WG 列数 × `W` | 288 · 160 | 180 · 80 | 192 · 112 |

档表字段与钩子（plan.py 的 `HDecode` / `HStream` / `HPrefill` / `Table` 与 `MODELS` 的钩子；建表校验只拒不放，取值靠实测）：

| 字段 | 现行（Flash · MTP · Pro） | 建表校验的约束 | 怎么定的 |
|---|---|---|---|
| 各档的上界（整数或 R 界） | 1.4 的表 | 行按上界递增；decode 行 AR 的 `M`、DP 的 `W·M_r` ≤ 32 | 1.4 折叠「边界的实测」 |
| 块 16 / 32 / 64 的界（`HStream.block`） | 同上 | 块 ∈ {16, 32, 64} | 同上 |
| Down H 分工（`HStream.down_h` =（wave 数, 每 wave 的 N16 块数, 在途读）） | (4, 2, 4)、Flash AR 到 M136 (4, 4, 4)、块 64 (8, 2, 8) · 同 Flash · 都是 (4, 2, 4) | 4 / 8 个 wave、每 wave 偶数个 N16 块、列宽整除本卡列；一块的落地行放得进 LDS | 按编译产物的寄存器挑候选再测（3.4 C 折叠） |
| XCD 分组（`HStream.rxcd`）与起点 | 4；`M` > 256 起（MTP AR 86 起） | ≥ 0 | 1.4 |
| 入口只发的首块数（`HStream.head`，只 DP） | 块 64 的行 1 | 少于一行的 1 KiB 行段数 | 3.1 A 折叠 |
| 入口 WG 数（`HStream.wgs` / `HPrefill.wgs`，只 DP） | stream 64；prefill 64 · 64 · 16 | > 0 | 见下面「几个常量的来由」 |
| P（`HPrefill.P`） | 2 / 4，界见 1.4 | 2 或 4 | 3.4 E 折叠「P 按批」 |
| 列组（`HPrefill.groups`） | (256, 4)(256, 1) · 同 · (256, 3)(128, 1) | 列块宽 128 / 256、各组起点对齐本组列块宽、合计本卡列、2–8 组、末组 1 块 | 3.4 E 折叠「列组」 |
| 先解码（`HDecode.pre`，只 AR） | Flash、MTP 的 M1 | 只在 AR | 3.2 B 折叠 |
| 捕获界、子批（`Table`，只 AR） | Flash 捕获界 9；子批 2816 · 4096 | 捕获界小于 decode 末行；子批只给末行是 w2h stream 行的 AR 表 | 1.4 折叠、3.5 F 折叠 |
| 钩子 `xcds` | 8 · 4 · 8 | ≤ 8 的 2 的幂、整除 CU 数（构造时） | 见下 |

几个常量的来由（固定在代码里或沿用的取值）：
- 入口 WG 数：stream 档 64：以前对 16 个同窗测过（入口受本卡行量化限、不受 XGMI 限；`M_r` 512 的入口 30.2 → 22.6 µs，整层 `M_r` 128–704 bench 0.991–0.997×）；prefill 档 Pro 16 的理由见 3.1 A 折叠；Flash 的 64 是 x 改走 SDMA 时定的，依据未记录；MTP 在本任务扫过 16 对 64（±1%），留 64。
- 入口到达计数一代 +128：要大于排序 WG 数（每代由第 0 个排序 WG 补齐到 128），128 这个值任取、未调。
- 段：stream 32 个排序块、prefill 64 个：依据都未记录（每段一个 FENCE，会让本条队列串行）。
- XCD 数（钩子 `xcds`）：取设备的 XCD 数（MI300X 8、MI308X 4，默认 4）；Flash、Pro 设 8；MTP 留 4（以前在 MI308X 上调过；本任务在 MI300X 上测 8：stream ±1%、prefill `M_r` 896 / 1024 慢 6%）。

**前提的规则名**（报错的文字以它开头；理由见 1.4 折叠「kernel 前提」）：`w2h: world one of (4, 8)`、`w2h: I a multiple of 64`、`w2h: H / world in 128-column blocks`、`w2h stream: I at most 1024 (at most 8 workgroups of a 1 x 128 group a block)`、`w2h ar: H / world a multiple of hsplit.CAT_UNIT_COLS (256)`、`w2h decode: I / 16 >= world (a pusher a peer)`、`w2h decode: its LDS within common.LDS_BYTES (65536)`、`w2h prefill: H a multiple of 512`、`w2h prefill: at most xfer.E_MAX (510) experts`、`w2h prefill: 64 rows of H bytes within sdma.CHUNK`、`w2h: XCDs a power of two <= 8 dividing the CUs`（构造时）；档表契约另报 `HDecode …`、`HStream …`、`HPrefill …` 各条。

**三个例子**（import 时会报什么、要新写什么）：

| 例子 | 选族与会报的前提 | 要新写的，或不开的路径 | 只需写表与调参 |
|---|---|---|---|
| MTP 层（现行）：Flash 的形状只换 `E` 128、`TOPK` 3 | w2h 族全过 | 无：首次走到的组合（decode 的 64 列 Down WG 带尾组、3 个路由 wave 各 1 列、`E` 128 与 4 个 XCD 的大行 tile）都由 Spec 推出 | 两张表的界全部重测（1.4 折叠的表）；XCD 数留 4 |
| 假想形状：4 卡、`H` 7168、`E` 256、`TOPK` 8、`I` 576、1 个 FP8 shared | w2h 族全过：本卡 1792 列是 128 与 256 的倍数，路由宽 9 ≤ 15，64 行 `x` = 448 KiB | 无 | decode 的 Down WG 列数由 Spec 推出（每 wave 3 列放不下 4 块，取 32 列）；要手选、要测的：列组（1792 = 7 个 256 列块，如 6 / 1）、Down H 分工（例：每 WG 128 列时每块 14 个 WG，按寄存器挑候选再测）、P 与各界 |
| Kimi K3.1 Pro TP8：`H` 3584、`E` 896、`TOPK` 16、`I` 384、8 卡、SiTU v2、2 个 BF16 shared；AR + DP | w2h 族报 `H / world in 128-column blocks`（448 列）；DP 入口报路由宽 17 > 15 与 `H` 不是 1024 的倍数；激活不在表里；TP 排法族报两 kernel decode 的 17 > 16 列 | 激活表加 SiTU v2；DP 要 w2h 族：64 列块的 Down 与出口、放宽入口行尾、按 512 B 段发行；AR 可走 TP 排法：混合 decode Down 一个 wave 管多列，或表里不设 decode 行（推断：M 1 起走 stream 档，要实测）；2 个 BF16 shared 要新写（层只收一个与 routed 同形状的 FP8） | R 界按 `E` 896 / `TOPK` 16 解析（R1 = M 56）；流式 `Down_tp` 只能等宽、每块 ⌈TT × 宽 / 4⌉ × 17 ≤ 64：3584 = 7 × 512 只能切 7 块；`H` < 5120 时 TP prefill 的 XCD 分块与持久化全关 |

## 2. 公共机制

### 2.1 权重布局

加载时把 MXFP4 权重转成私有的 **16 B 布局**（两族共用，w1、TP 排法的 w2 与 w2h 都是它）：权重块 = 16 行 × 128 个 K（1 KiB），lane `16g + i` 一次读 16 B = 第 `i` 行在这个 K128 步里的第 `g` 个 K32 组（一个指数组），4 个字依次喂这个块的 4 条 MFMA（一条 MFMA 取间隔 32 的 4 段 8 个 K，激活按同一 K 序读）。
每个 K32 组的指数存成相对本行最大指数的差 `d`（上限 11，一个字装 4 个 K128 步的 `d`）；每行一个通道因子，留到收尾统一乘。解码查小表：`d` = 0–11 各一张、每张 8 项「幅值 → FP8 字节」，在寄存器里把 fp4 解成 FP8、直接当 MFMA 操作数；比本行最大组小 2^11 倍以上的组被存成 0，是全布局唯一的误差来源。

**w2h** 是 w2h 族的 Down 权重：每个 expert 本卡 `H`/`W` 行 × 全部 `W·I` 个 K，K 按 128 组重排成 K128 步：卡 `q` 的整组 `j` 在步（整组数）·`q` + `j`；`I` 带 64 尾组时（Flash、MTP）各卡的尾组两两并进最后 `W`/2 步（卡 2t、2t+1 的尾组占步 `W`·整组数 + t 的前、后 64 个 K）。Pro 没有尾组，24 步就是自然序。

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

  所以尾组的两条 MFMA 各收间隔 16 的 4 段 8-K（整组是间隔 32）；prefill 的 Down 经 LDS、每个 K128 步按两半各两条 MFMA（3.4 E），不用这张表。
- 显存（每层每卡）：w2h 与 TP 排法的 w2 差不多大（Flash 形状 579.4 对 592.5 MiB）；w2h 族的层只存 w2h（`set_weights` 是集体：按 expert 分块，各卡 all-to-all 交换本卡列的行、重排 K 后转换）。

**shared expert 的 FP8**：checkpoint 的 E4M3FN 按位当 E4M3FNUZ 用（scale × 2），scale 是每行 f32，或 32×32 / 128×128 块的 E8M0（折成每行一个 2 的幂的 scale）；按读它的 kernel 预排成几种布局：

| 布局 | 谁读 |
|---|---|
| 16 行 × 64-K 的块（`shuffle_weight` 的 (16, 16) 布局） | 两族 decode 的 Gate/Up；TP 排法 decode 的混合 Down；侧流的 shared GEMM（折叠与本地） |
| stream 预排（16 B 布局的次序）：每个 lane 的 16 B 就是 routed 16 B 布局解码后的操作数（Gate/Up：gate、up 两条链；Down：一对 16 行块、每次读 64 个 K） | 并进 routed 的 stream Gate/Up（两族）与 Pro AR 的 stream Down（3.6 C），不解码、直接当 MFMA 操作数 |
| stream 预排（两链交错的次序）：一对 16 行块的两条链交错，链 x 的第 r 行是通道 32P + 8⌊r/4⌋ + 2(r mod 4) + x，每个 lane 读一个 64-K 步里连续的 16 个 K | w2h 族 stream 档 Down H 的 shared 块（它有自己的一份计算体，3.6 C） |
| 本卡 `H`/`W` 行 × 各卡的 `I` 片（`W` 份，各带行 scale） | 整层单 kernel 的 Down（片 z = 卡 z 的 shared w2 在本卡列上的行） |
| C_s：shared w2 按 Down 的 16 B 布局排、接在 routed w2 scale 后面 | Pro AR prefill 的 `Down_tp` 的 C_s 任务（3.4 D） |

<details><summary>三份数组 · 解码的算术 · 小表从哪来 · 8 B 布局与换布局后的逐位 · 显存账 · 建层时怎么转 · 两个实例只存一份</summary>

每个 expert 三份数组：

- **fp4 码**：`[N/16][K/128][4 组 g][16 行 i][16 B]`：lane `16g + i` 的一条 16 B = 第 `i` 行在这个 128-K 块里的第 `g` 个 32-K 组（K `32g..32g+31`），第 `c'` 个字（`c'` = 0–3）是 K `32g+8c'..+7`，字节 `j` 的低、高半字节是这个字 8 个 K 里的第 `j`、`j+4` 个。它就是层输入（(16, 16) shuffle）的字节位置，只差字内半字节序。
- **指数差 `d`**：`[N/16][⌈K/512⌉][4 组 g][16 行 i][4 B]`：第 `kd` 个字的字节 `b` = 第 `i` 行第 `4kd+b` 个 128-K 块第 `g` 组的 `8·d`；每个 lane 只读自己那一组，不冗余、不跨 lane 交换（Pro 的 TP 排法 w2 整个 `K` 384 只有 1 个字）。
- **通道因子**：每行一个 f32，`s = 2^(cmax − 132)`（`cmax` = 本行最大指数码）。

**寄存器内解码**：fp4 = 1 位符号 + 3 位幅值 `m ∈ {0, 0.5, 1, 1.5, 2, 3, 4, 6}`，解成 FP8 值 `m · 2^(5−d)`；乘通道因子正好还原 `m · 2^(code−127)`。8 项小表「幅值 → FP8 字节」，`d` 每加 1 每项的指数域减 1；用字节置换指令查表（一条查 4 个字节）再拼符号位；两个字的半字节移位合成一次 64 位移位（每 16 B 32 条 VALU，每字单独解是 36 条）。
为什么 `d` 上限 11：0.5 在 `d = 0` 时指数域是 12，减 11 次到 1（最小正规数 `2^−7`）；再减就进非正规编码，「指数域减 1 = 值减半」不再成立。

**小表从哪来**：decode 与 stream 的序言把一套小表（12 张、每张 8 B）写进 LDS（decode Gate/Up 由 WG 的前 12 个线程各写一张、全 WG 共用；stream 的 Gate/Up 与 Down、decode 的 Down 每个 wave 写自己的一套，只读自己写的，不用 barrier），用时一条 VALU + 一次 8 B 的 LDS 读；stream 块 64 的 Gate/Up 为把 LDS 压到 16 KiB 改成现算；prefill 每个 lane 每个 K128 步现算一张。
代价（单卡测量）：解码 VALU 占 stream Gate/Up 时间的 15–26%；试过成对的小表索引（每行省 0.5 条，块 16 的 Gate/Up 快 0.8–1.1%），要改布局、与 dense GEMM 分叉，没用。

**w2h 与 TP 排法 w2 的数值**：w2h 的指数差按整行 `W·I` 个 K 的最大码取，解码值与 TP 排法只差 2 的幂（差 ≤ 11 的组不清零），乘通道因子后相同；前提是没有 32-K 组的码比 w2h 那一行的最大码低 11 以上、却比本片的最大码低不到 11（随机权重不会，真实权重没有核对过）。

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
- 两次实测，结论相反：① Flash 形状 decode 档的 Down（换 w2，旧测）：读 w2h 16 B 的整层单 kernel 对读 8 B TP 排法 w2 的两 kernel decode，M 1–16 × 4 组随机输入 × 普通 / 带屏蔽与补齐行，约 560 万个输出（136 个 token × 5120 列 × 8）0 个不同；为什么这里 0 个不同没有分析（未查：没有统计这批数据的乘积与部分和跨了几位）。② MTP 的 w1（换 Gate/Up 的 K 分组，本任务 M1，跨树逐位核对 L2a4）：Down 不变时 MTP AR 的 M6 4 组输入里 1 组、M513 3 组、M1025 / 1195 4 组都有位不同；同一次核对里 MTP DP `M_r` 1（w1 16 B，且换成 w2h 族的整层单 kernel）对冻结基线仍逐位。两次结论不同的原因没查；可能有关的差别（推断，未验证）：MTP 换的是 Gate/Up（`K` = 5120，结果再过 SwiGLU 与按行求 amax 的量化，行 scale 差一个 ulp 会带动整行），Flash 换的是 decode 的 Down（每片 `K` = 576，加齐后只舍入成 bf16 一次）。
- 所以换形状或换布局都不能指望逐位，要跨树逐位核对；对冻结基线有保证的只有 K 分组没变的 kernel（例如 Flash AR stream 档的 kernel 与冻结基线 ISA 逐字同）。
- MTP 对冻结基线不逐位，分两份：w1 改 16 B（上一条 ②；decode 档的差别只来自它：换族后 MTP AR M6 与读同一份 16 B w1 的 TP 排法两 kernel 逐位相同）；stream / prefill 档另有换族：求和次序（Down 一次加完 `W·I` 个 K，输出的舍入次数也不同，见 1.4 折叠「舍入次数」）与 `mid` 的量化粒度（DP 按 1×128 组，冻结基线按行；AR stream 的 `mid` 仍按行、与 `row_quant_fp8` 逐位相同，只差求和次序）。Flash 换族对冻结基线逐位：它在冻结基线里已经是读 w2h 的 H 切、w1 也是 16 B，w2h 族照搬了 `mid` 的量化与求和次序。

**显存账**（每层每卡，MiB；`memory_allocated` 实测；工作区是对称堆，见 2.3）：

| 层 | 权重 | 组成 |
|---|---|---|
| Flash：sglang 的两实例（ar 256 借 ag_rs 8192 的权重） | 共 1782 | routed w1 1149.2 + w2h 579.4 + shared 各份（ag_rs 另有整份 shared 33.8，home 卡本地算本卡行用） |
| MTP DP（独占工作区，rank 0） | 627.2 | w2h 193.1、整份 shared 33.8、stream 预排的 shared w1 5.6 / w2 2.8、整层单 kernel 的 shared 行 3.1；不存 TP 排法的 w2 |
| Pro DP | 比存 TP 排法 w2 时少 0.55 GiB | 不存路由 w2 504 + 指数差 42 + 通道因子 10.5 MiB 与 shared 的 TP 排法 w2 三份；工作区不建只有 TP 排法读的缓冲（每卡另省 1.6–1.8 GiB） |

**建层时怎么转**：routed 权重按 expert 分块转换，每块约 16 MiB 的 fp4 码：先反 shuffle，再转成上面的布局，写进事先按全部 expert 分配好的数组；块内的临时量（约块大小的 8 倍）放在一个私有的分配器池里，一次转换用完就整池还给设备，缓存分配器里不留会被之后的长期张量切开的空闲块。w2h 也逐块交换：每块各卡先 all-to-all 本卡列的行，再按 K 组重排、转换；16 行的权重块不跨 expert，分块的结果与一次转全部逐位相同。

**两个实例只存一份**：同层、同组、同卡的第二个实例（sglang：ar 实例借 ag_rs 实例）用 `weights_from` 直接读对方已转好的数组；只借本层的批会读的那些，出借方没有就在建层时报错（Pro 的 ar 实例借不了 ag_rs 实例：后者没有 TP 排法的 w2）。不转换、不复制、没有集合通信，工作区各建各的。

</details>

### 2.2 量化与舍入点

`x` 按行量化：`scale` = 这一行 |x| 的最大值 / 240（E4M3FNUZ 的最大值），`q = RNE(x / scale)`，与 torch 的 IEEE 除法逐位一致；每行只求一次倒数，再用 FMA 修正（`x` 1 次、`mid` 2 次），所有量化点（前端、行量化 kernel、decode 核内、DP 入口、shared 中间步）产出完全相同的字节。
`mid` 的量化单位按族与模式分：TP 排法与 w2h 族 AR 按行（stream Gate/Up 收尾算的与 `row_quant_fp8` 逐位相同）；w2h 族 DP 按每卡 `I` 切片的 1×128 组（Flash / MTP 5 组、末组 64 宽；Pro 3 组），组 scale = 组 amax / 240（0 取 1），Down 按片序、片内组序合并组 scale（首组乘、其后 fma）。
舍入点：prefill 档的 Gate/Up 先把 `mid` 舍入成 bf16 再量化；decode、stream 档的 `mid` 是 f32；各路径的输出舍入次数见 [1.4](#14-分档边界与确定性) 折叠。

<details><summary>修正为什么够 · 退回逐值除法 · 组 scale 怎么合</summary>

- 全零行的 scale 取 1；`|x| ≤ amax` 保证商不超过 240，不用另外限幅；`−0` 存成 `+0`。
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

</details>

### 2.3 跨卡同步

各卡用 hipIpc 互相映射一组布局相同、不缓存的对称缓冲（收件箱、落地区、落地槽、旗、epoch），kernel 直接读写别的卡的内存；`W` 份 partial 一律按卡号序（H 切按片序）在 f32 里相加、只舍入一次。跨卡状态全在设备上、只由 kernel 推进，各卡同序调用即自动对齐，所以能被 CUDA graph 重放。对方的数据到没到，靠三种机制判断：

- **数据即旗**（decode 交换、整层单 kernel 的 `mid` 与出口、`moesum_lamport`、AR stream 档的落地区与拼列）：接收缓冲平时存哨兵（kernel 写不出的 NaN），逐字轮询到不是哨兵就是到了；收完写回哨兵，缓冲两套、按每个交换单位的奇偶字轮换。
- **epoch 旗**（DP 入口、`Down_tp`）：先写数据 → 等写落地 + barrier → 再写一个 4 B 的旗 = 本次 epoch（设备上的计数，每次调用 +1）；收方轮询到旗再读数据。旗只留最近的值，不用清。
- **SDMA 队列**（w2h 族 DP 的 x / `mid` 全收集与推送）：每对（本卡，对端）一条用户态队列，包由 kernel 写、写写指针、敲门铃，不经主机：POLL 在内存里轮询某个字到期望值、COPY 拷贝、FENCE 写旗；`mid` 按段边算边拷：Gate/Up 写完自己那份就给段计数加一，POLL 等段计数凑齐才 COPY、再 FENCE 对端的段旗 = epoch。

- **有界等待**：每次等待最多 10 s（某批首次 300 s），超时就放弃、置本卡粘滞错误位，这次输出作废但不挂死；错误位已置时再等只查一次；上层查到错误位后集体 `reset()`（清旗、epoch、计数与奇偶字，重填哨兵；不动 SDMA 队列，`close()` 才销毁）。
- **不会死锁**：① 先发后等（每个等待者在等之前已把自己要发的发出去）；② 只等各卡同号或本卡编号更小的 WG（例外：入口并进排序时推的 WG 等同一 launch 里编号更大的排序 WG 到达，见折叠）；③ WG `i` 落在 XCD `i mod n`、每个 XCD 内按编号派发，编号最小的未完成 WG 总在 CU 上跑。③ 是硬件的派发行为，与别的进程共用 GPU 或设了 CU 掩码时没有验证，由有界等待兜底。

<details><summary>共享缓冲多大 · 同步字总表 · 每种状态按（路由宽, I）一套 · SDMA 队列 · 可见性 · 为什么两套够 · 跨调用不覆盖 · 一次调用的时间线</summary>

**为什么先写进对方的缓冲**：`out` 和入口的输出是每次调用传入的普通张量，不在共享映射里，别的卡寻址不到；DP 入口反过来把输出放在本卡收件箱里，消费者直接读（3.1 A 直写）。

**共享缓冲多大**（每卡；`m_max` = 建层时给的批上限，DP 为 `W` × 每卡 token 上限）：

| 缓冲 | 谁用 | 字节 | 例 |
|---|---|---|---|
| decode 交换的 f32 收件箱（两套；Pro AR 建） | 3.5 A | `2·W·32·H·4`（最多 32 行） | Pro 14.7 MB |
| 整层单 kernel 的 `mid` 落地区与出口槽（两个奇偶；每个（路由宽, `I`）与模式一套；建层时建） | 3.2 B | 落地区 `2·W·32·槽列·I·4`（DP 的另带路由字）+ 出口槽 `2·W·32·H·4` | Flash 一套 4.1 + 5.2 MB；Pro 5.5 + 14.7 MB |
| `moesum_lamport` 的收件箱 + landing（两套；Pro AR 建） | 3.5 B | `2·(W+1)·mid_m·H·2`（`mid_m` = `moesum_lamport` 的行上限） | Pro 264 MB |
| `Down_tp` 的收件箱、landing（epoch 旗；Pro AR 建） | 3.5 C | 各约 `m_max·H·2` | — |
| DP 入口的收件箱 | 3.1 A | `m_max·(H + 128)`（≥ 2^31 时不建） | — |
| prefill 的 `mid` 落地槽与段计数（第一次走 prefill 档的批次才建） | 3.5 D | `W` 个槽 × 排序块上界 × 64 行 × 落地行（Flash 596 B） | Flash `max_local_tokens` 8192：526 MB |
| stream 档 DP 的落地槽（第一次走这一档的批次才建；同（`W`, `H`）各层按最大的建） | 3.5 E | `W` 个槽 × `W`·min(`max_local_tokens`, stream 上界)·槽列 × 行距 | Flash ≥ 1120：78 MB；Pro ≥ 576：103 MB |
| AR stream 档的落地区与出口收件箱（两套；每个（路由宽, `I`）一套；建层时建） | 3.5 F | 落地区 `2·W·T·槽列·(I + 16)` + 收件箱 `2·W·T·(本卡列/256)·512`（`T` = min(`W`·`max_local_tokens`, 子批上限)） | Flash ≥ 704：89 + 55 MiB；MTP ≥ 1024：74 + 80 MiB |
| 推送落地块、x 定序区（第一次用到时建） | 3.5 D、E | `max_local_tokens`·`H`·2；约 `max_local_tokens`·`H` | Flash 8192：84 MB、42 MB |
| 旗、epoch、计数、奇偶字 | 各 kernel | 按 tile / 单元数，KB–MB 级 | — |

- 只有 TP 排法的档读的三块（decode 交换、`moesum_lamport`、`Down_tp`）由表里有 TP 排法行的层（Pro AR）建层时补建；w2h 族的层不建。
- 建层后才第一次用到的缓冲（落地槽、推送落地块、x 定序区，连同 SDMA 队列与旗区）是各卡一起的集体分配，不能放进 CUDA graph 捕获：第一次用到它们的批次在捕获里时，层在任何集合操作之前抛 RuntimeError（先在捕获外跑一次，或 `prepare`）。AR 的状态都在建层时建，所以 w2h 族 AR 不跑 `prepare` 也能捕获。

**同步字总表**（照 host.py 的工作区与各 kernel 读出；「共享」= 在对称堆里、各卡可写，「本卡」= 只有本卡读写）：

| 同步字 | 在哪 | 谁写 | 谁读 / 等 | 每次调用怎么推进 | `reset()` |
|---|---|---|---|---|---|
| decode 交换的收件箱 + 奇偶位 | f32 收件箱两套（共享，平时哨兵）；奇偶位每个交换单位一字（本卡） | 发方把未舍入的 f32 partial 写穿进对方收件箱的第「奇偶位」套 | 收方逐字轮询到不是哨兵，收完写回哨兵 | 收完后 lane 0 把本单位的奇偶位异或 1 | 重填哨兵，奇偶位清零 |
| 整层单 kernel 的落地区、出口槽 + 奇偶字 | 落地区 [奇偶, 源卡, 32·槽列 行, `I`] f32、出口槽 [奇偶, 源卡, 32, 本卡列/16, 片, 16] f32（共享，平时哨兵）；奇偶字每个 Gate/Up 任务、每个 Down WG 一字（本卡） | Gate/Up 任务先把本卡落地区另一套、各源卡的同一字写回哨兵，再把 `mid` 写穿进各卡落地区的 [奇偶, 本卡, …]；Down WG 把本片 partial 写穿进出口槽（DP 只写 home 卡的） | Down WG 逐行轮询落地区 [奇偶, 片 z]，读完不写回；出口逐字轮询出口槽里各片，收完写回哨兵（decode 错误位） | 每个任务 / WG 末尾线程 0 把自己的奇偶字异或 1；同一 token 的写方与读方每次调用都翻，各卡同一 token 的调用次数相同，所以跨卡一致 | 重填哨兵，奇偶字清零 |
| 整层单 kernel DP 版的入口旗 + 调用计数、路由字 | 入口旗每来源行一字（共享，0 起）；调用计数每个 Gate/Up 任务与每个推送者一字（本卡）；路由字在落地区之后 [奇偶, 32, 2·槽列]（平时哨兵） | 推送者写穿 x 行后发旗 = 这一行的计数 + 1；token 的首个任务把路由写进本卡路由字的第「奇偶字」套 | 各任务等自己来源行的旗（入口错误位）；Down WG 轮询路由字（decode 错误位） | 每个任务 / 推送者做完自己那一行就把计数加 1（核内不能改共用的计数：后派发的 WG 会读到加过的值） | 清零，路由字重填哨兵 |
| AR stream 档的落地区、出口收件箱 + 奇偶字 | 落地区两套 [奇偶, 源卡, T·槽列 行, 592 B]（平时哨兵）、收件箱两套 [奇偶, 源卡, T·5 单元, 512 B]（平时全 1）；落地区的奇偶字与到达计数、每单元一个奇偶字（本卡） | Gate/Up 把 FP8 `mid` 与行 scale 按路由行写穿进各卡落地区；出口把本卡列的路由和写穿进其余各卡的收件箱 | Down H 按片读落地区，查到哨兵整片重读（入口错误位）；出口逐字轮询收件箱（求和错误位），收完写回全 1 | 出口把本 token 在本卡落地区的行写回哨兵、翻单元奇偶；每个 WG 到达计数 + 1，最后到的翻落地奇偶 | 重填，奇偶字与计数清零 |
| `moesum_lamport` 的收件箱、landing + 奇偶位 | 两套（共享，哨兵）；奇偶位每单元一字 | 发方写穿；owner 把和写进各卡 landing | 收方逐半字轮询，收完写回哨兵 | 每个单元末尾 lane 0 把奇偶位异或 1 | 重填哨兵，奇偶位清零 |
| `Down_tp` 的旗 + epoch + 列块计数 | 旗区（共享）；epoch 每（列块，tile）一字、计数每个列块一字（本卡） | 计算 WG 做完一块给本列块计数 + 1（设备级原子）；求和 WG 发旗 = 本次 epoch | 求和 WG 先等计数到齐，再等对方的旗 | epoch 本次 = 存的 + 1；计数由 gather 开头清零 | 清零 |
| DP 入口的旗 + epoch | 入口旗区（共享：数据旗 [推的 WG][来源卡]、路由旗 [推的 WG][来源卡]、行段旗 [行段][来源卡][推送 WG]）；epoch 每个推的 WG 一字 + 排序到达计数一字（本卡） | 推的 WG 写穿数据后发旗 = 本次 epoch；推送 WG 发行段旗（值 = 入口存回的 epoch） | 各卡 wave 0 等齐；排序 WG 等路由旗；Gate/Up 等行段旗 | 推的 WG 收尾存回（先等本代到达计数凑满 128） | 清零 |
| stream Gate/Up 收尾量化的同步区 | 层私有：每个排序块 160 字（到达计数 + 行最大的两个半区） | 同块各 WG 原子 max 行（组）最大，wave 0 到达 | 等计数到本代起点 + 16 | 每代固定 +16（首个 WG 补齐）；首个 WG 清另一个半区给下一代 | 不清：计数自定界，超时后照常前进 |
| H 切的段旗、推送旗、x 旗 + epoch | 旗区（共享，按 `W` 排：段旗 [来源卡][段]、推送旗 [列组][来源卡]、x 旗 [来源卡]）；epoch 一字（本卡，与 DP 入口的 epoch 是两个字） | 对端 SDMA 的 FENCE 包写：段旗、推送旗 = 本次的 e；x 旗 = (e, 已到行数) | Down 等段旗，Y 等推送旗，Gate/Up 按项等 x 旗 | 每次调用 +1，由 `mid` 的发包者存回；各 kernel 读写哪个值见下表 | 清零 |
| 段计数 | 本卡 | Gate/Up 写完自己那份就给所在段的计数加 | SDMA 的 POLL 包（不设重试上限：段计数由本卡 Gate/Up 写，它的等待超时后仍照常计数） | prefill：`mid` 发包 kernel 开头清零；stream：入口的排序 WG 0 在各卡路由到齐后清零（那时各卡都已过上一次的 Y） | 清零 |
| SDMA 队列的写指针与完成栅栏 | 设备上的指针页（本卡） | 发包者写包、写写指针、敲门铃 | 下一次发包前先等本队列空闲（有上限，超时置入口错误位、这次不发包） | 每批推进一次 | 不动 |
| gateup_lm 的取票计数 | 层私有：每个 XCD 队列一字 + 取完票的 WG 数 | WG 原子取票（空了去偷别的队列） | — | 每次 launch 末由最后一个取完的 WG 清零 | 不清 |

**本调用的 H 切 epoch**（DP 的 stream 与 prefill 档；本卡一字，记作 E；本次的值 e = 调用开始时存的 E + 1；比较都按回绕差，旗值落后于期望才算没到）：

| kernel（按流上的先后） | 读 E | 写进包或等的值 | 何时存回 E |
|---|---|---|---|
| prefill：x 发包 `w2h_xsend` | E（还是上次的） | 每段 FENCE 对端 x 旗 = (e, 本卡已发行数)（e 在高位、行数在低 20 位） | 不存 |
| prefill：`mid` 发包 `w2h_send` | E（还是上次的） | 清零段计数；每段 POLL 段计数 → COPY → FENCE 对端段旗 = e | 包写完、各 wave 读过 E 之后由线程 0 存 e |
| stream：Gate/Up 里的发包 WG | E（还是上次的） | 同上（段计数由入口的排序 WG 0 清零） | 同上（同一 kernel 的计算 WG 不读 E） |
| prefill Gate/Up `w2h_gateup_lm128_g128` | e（发包已存回） | 等各来源卡的 x 旗 −（e, 0）≥ 本项 expert 的需求行数 | — |
| Down（prefill `down_lm*`、stream `down_stream_h_*_g128`） | e | 等各对端的段旗 = e | — |
| 推送 `w2h_push`、`w2h_push_g1` | e | FENCE 对端推送旗（列组 0 / 1）= e | — |
| Y `hsplit_y`、`hsplit_y_s` | e | 等各对端的推送旗 = e | — |

x 发包排在 `mid` 发包之前、自己不存，所以两者给同一次调用用同一个 e；之后的 kernel 在同一条流上排在发包之后，读到的已是 e。DP 入口（路由旗、数据旗、行段旗）用入口自己的 epoch（同步字总表「DP 入口的旗 + epoch」一行），与这一字无关。

**每种状态按（路由宽, `I`）一套**：Flash 与 MTP 的层同（`W`, `H`）时共用工作区，整层单 kernel 的状态（DP 与 AR 各一套）与 AR stream 档的落地区都按（路由宽, `I`）分开建：调用计数按（行·槽数 + 槽）编号、槽数随路由宽变，混用会串号（等不到的旗值 → 超时）；落地区尺寸按路由宽，混用会越界。H 切的 DP 缓冲（落地槽、x 定序区）则按同（`W`, `H`）各层里最大的建，各层的槽步长仍按自己的。

**可见性**：写穿 = 系统级缓存策略（写直达目标内存、读绕过 cache）；gfx942 有 8 个 XCD、L2 各自独立，所以跨卡、以及同一次 launch 里跨 XCD 传的数据都用写穿。发布 = 数据写出 → 等本 wave 访存计数归零 → WG barrier → 系统级写旗；获取 = wave 0 系统级轮询旗 → barrier → 系统级读数据。数据即旗没有旗也没有 fence：一个 16 B 的包可能分几次落地，所以每个字（或半字）都单独查是不是哨兵；算出的值恰好是哨兵时改发另一个 NaN。

**数据即旗为什么两套缓冲就够**：本卡第 `n` 次调用写对方的缓冲 `b`，同一交换单位下次写同一套 `b` 是第 `n+2` 次；中间第 `n+1` 次本卡收到了对方的数据，而对方发它时自己第 `n` 次的 kernel（含写回哨兵）已经结束。前提：每次调用每张卡都从每个对方收到数据（AR 天然满足；`moesum_lamport` 要单元数 `M·H/512 ≥ W`；DP 要 `M_r ≥ 1`）。整层单 kernel 的落地区复位为什么不抢先：本卡落地区 [另一奇偶, q, 行] 是卡 q 上一次写的，本卡的 Down 上一次已经读完；卡 q 下一次再写它之前要先跑完自己的上一次，而那一次的出口要等本卡这一片的 partial，这一片读的是本卡这次写的值，复位写在值之前发出。

**跨调用不覆盖：epoch 协议与 H 切的缓冲**：
- DP 入口：下次写对方收件箱之前，本次出口（Y 等齐各对端的推送，或 decode 的出口）必已收齐对方的数据，而对方是在读完本次入口输出之后才发的（读它的排序、Gate/Up 与侧流 shared 都在发送的 kernel 之前结束）。
- 排序并进入口：路由旗按（推的 WG，来源卡）各一字、每次调用都写；推的 WG 改 epoch（存回）之前要先等本卡的排序 WG 都到达：到达计数每次调用正好加 128（第 0 个排序 WG 补齐），推的 WG 在发路由旗之前读到的计数就是本代起点，所以不需要清零，graph 重放与超时后照常对齐。
- 落地槽的本卡槽（本卡 Gate/Up 写、本卡 SDMA 拷给对端）：prefill 下一次的 Gate/Up 排在发包 kernel 之后，而发包 kernel 先等本卡每条队列空闲；stream 档发包并进 Gate/Up，计算 WG 不等发包 WG，靠的是本卡上一次的 Y 已等齐各对端的推送旗：对端的推送排在它的 Down 之后，那次 Down 等过本卡每一段的段旗（FENCE 在同一队列的 COPY 之后）（推断，代码注释没写）。
- 落地槽的对端槽、推送落地块：对端下一次写之前，它上一次的 Y 已等到本卡的推送旗，而本卡的推送排在本卡读它的 Down 之后（同一条流）。
- stage（X 写，本卡的推送从它拷走）：调用返回时本卡的推送可能还在读它；下一次的 X 排在 Down 之后，Down 等对端下一次的段旗，下一次的发包者也先等本队列空闲。
- x 定序区：本卡按序排好的 x 行在下一次调用里先于发包 kernel 被重写；那时本卡上一次的 x 包已执行完（同一条队列里 x 包排在 `mid` 包之前，对端上一次的 Down 等到了本卡的段旗）。

**一次调用里的跨卡同步：时间线**（w2h 族 stream 档 DP 的块 64，环节最全的一种；「→ 对端」= 写进对端卡，「等」= 有界等待，超时置入口错误位）：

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
`b` = WG barrier：各 wave 先等自己的 LDS 读写完成再会合，不等全局读；`b（不等 LDS 写）` = 会合前不等本 wave 的 LDS 写，只用在持久化版的内存阶段末（3.2 F），这次写由同组下一个计算阶段的末尾显式等。
「等写落地」= 等本 wave 发出的全局读写全部完成（跨卡 / 跨 WG 发布前用）；写穿 / 系统级读 = 绕过 cache 直达内存；「有界等待」= 轮询间短暂休眠，超时放弃并置错误位，错误位已置时只查一次（2.3）。
越过最后一个迭代的预取 / 解码 / 写入跳过；多角色 kernel 每个角色一段；缓冲生命周期（为什么一个 b 够）放在用到它的那节折叠里。

### 3.1 前端

#### A. DP 入口

- **用在哪**：w2h 族 DP 的 ① 之前（三种层的 DP 都是）：stream 档的入口并进确定性排序，标签 `a8w4_w2h_quant_ag_sort_det`，块 64 的批（DP 表末个 stream 行，入口只发首块）为 `a8w4_w2h_quant_ag_head_sort_det`；prefill 档的入口 `a8w4_quant_ag_pq_head`（本卡行已由主流先量化，`x` 走 SDMA，它只推 scale 与路由）。decode 档的入口并进整层单 kernel（[3.2 B](#b-整层单-kernel)）。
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

  - grid = 推的 WG min(`wgs`, ⌈`M_r`/4⌉)（`wgs` = 表行的入口 WG 数：stream 档 64，prefill 档 Flash 与 MTP 64、Pro 16）+ stream 档另加 3.1 B 的排序 WG 与 shared 行 WG：推的 WG 编号最小、最先上 CU。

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

<details><summary>Ⓐ 只发首块 · Flash / MTP / Pro 的 stream 档块 64 的批（标签加 _head）：本卡行照常量化、整行写进本卡收件箱，其余各卡只收每行的第 0 个行段与 scale、路由；第 1 个行段起由 Gate/Up 前置的推送 WG 边算边推（3.2 D Ⓐ）</summary>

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

<details><summary>Ⓒ prefill 档 · 三种层的 DP prefill 档（标签 a8w4_quant_ag_pq_head）：本卡行已由主流的行量化写进收件箱（主流再用一次 torch 的索引拷贝把本卡行按 x 定序排进暂存区，SDMA 从那里按序发，3.5 D），推只读 xs 与路由发给各卡，不读 x、不量化、不推行段；没有排序 WG（排序单独两次 launch，3.1 B）</summary>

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

- **关键设计**：各卡只量化自己的行、传 FP8，替代「all-gather bf16 + 各卡再量化全部 `M` 行」：字节减半、不重复量化，DP 约快 6%；直写成消费者的布局，省掉拷这一步。stream 档把确定性排序并进同一次 launch：排序 WG 只等路由（每行 56 B，先推），与 x 的量化和推送重叠，Flash `M_r` 5–15 bench 0.960–0.981×（对单独 launch 的排序）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 不会死锁：推先于等（推完自己的组才等），WG `w` 只等各卡的 WG `w`（各卡 WG 数相同）；推的 WG 最后还要等本卡的排序 WG 到达，排序 WG 只等各卡推的 WG 的路由旗、不等推的 WG 结束，推的 WG 编号在前、先上 CU，一次 launch 至多 64 + 127 个 WG，少于 CU 数（2.3「不会死锁」② 的例外）。
- 一代 = 128：到达计数每次调用正好加 128（第 0 个排序 WG 加 129 − n、其余各加 1），所以排序 WG 与 shared 行 WG 合计 n < 128，推的 WG 在发路由旗之前读到的计数就是本代起点；为什么取 128 依据未记录。
- 8 卡另写一份等路由旗的读：旧入口的排序 WG 一次读 `W` 个字，8 卡是一次 32 B 的 buffer 读，编译器选不出指令，所以每次至多读 4 个字（4 卡上与一次读全部逐字相同）；排序 WG 0 清零段计数：那时各卡都已过上一次调用的 Y，上一次的 POLL 都已完成（发包并进 Gate/Up 之后，没有单独的发包 kernel 来清）。
- 推送按卡号从本卡 +1、+2 … 依次推（模 `W`）：各卡同时从不同的链路开始。
- 量化用正确舍入的倒数 + 1 次修正（2.2）；epoch 按 WG 存在设备上，旗只留最近一次的低 30 位。
- 入口缓冲 `W·max_local_tokens·(H + 128)` 字节要在 32 位偏移内：每卡 token 至多 102300（`H` 5120 的 4 卡）、36792（Pro），超了建层报错。
- stream 档 64 个 WG：这一档没有侧流 shared，首块变体与块 32 的批的整行入口也不全受 XGMI 限，限它的是本卡行的量化。同窗对 16 个 WG（Flash，3 份）：入口 `M_r` 401 / 512 / 704 为 26.8 → 19.8 / 30.2 → 22.6 / 38.9 → 28.2 µs，整层 bench 0.991–0.997×；128 个 WG 与 64 个相同。
- prefill 档 Pro 只发 16 个 WG：入口由 CU 推整行时带宽受 XGMI 限（16 个与 256 个相同：`M_r` 4096 每链路 36.8 GB/s，占可达 89%），其余 CU 让给侧流上的本地 shared（256 个 WG 时入口的远端写占满各 CU，侧流 kernel 爬，本地 shared 只换来 3%）；x 改由 SDMA 发后入口只推 scale 与路由，仍取 16 个。Flash 的 64 个是 x 改走 SDMA 时定的，依据未记录；MTP 在本任务扫过 16 对 64（±1%），留 64。stream 档 64 个：对 16 个同窗，`M_r` 512 的入口 30.2 → 22.6 µs，整层 `M_r` 128–704 bench 0.991–0.997×（stream 档没有侧流，入口受本卡行量化限、不受 XGMI 限）。
- x 走 SDMA（prefill 档）：同窗对 CU 远端写 `M_r` 768–992 bench 0.960–0.965、背靠背 0.950–0.964、动态能量约 0.98（SDMA 不占 CU，每 GB 约省 0.1 J）。
- 只发首块（Ⓐ）：入口只比完全不发行多 0.4–1.5 µs（Flash `M_r` 512 / 704：整行 72 / 96 µs、首块 33 / 43 µs、不发行 32 / 42 µs）：首个行段在等各卡路由的那段时间里传完；首 2、3 个行段整层反而慢（3.2 D 折叠）。
- 排序并进：单独一次 launch 时排序串在入口之后（`M_r` 8 / 32 / 128 / 512 为 6.8 / 7.1 / 7.0 / 10.4 µs）；并进后排序结果与单独 launch 的逐位相同。同窗对单独 launch：Flash `M_r` 5 / 8 / 12 / 15 bench 均匀 0.968 / 0.976 / 0.981 / 0.978、Zipf 0.7 0.960 / 0.968 / 0.972 / 0.976，背靠背 5 / 8 为 0.95–0.96、12 / 15 在噪声内；257–704 bench 0.986–0.997。
- 评估过没做：Gate/Up 先算只含本卡 token 的排序块、把入口藏到计算下面（DP 约 +0.3%，要多读一遍权重）。

</details>

#### B. 排序与量化

- **用在哪**：stream 与 prefill 档的 ①。`a8w4_stream_prep`（排序 + 按行量化 `x`，一次 launch）：Pro AR 的 stream 与 prefill 档、Flash 与 MTP 的 AR stream 档（含每个子批）；shared 并进 routed 时（3.6 C）多几个 shared 行 WG，把 shared 列写成排在最前的 ⌈M/BM⌉ 个 expert `E` 的块。
  - 确定性排序（每个 expert 内按（token, 槽）排，各卡排序行号相同）：w2h 族 DP 的 stream 档并进入口（[3.1 A](#a-dp-入口)，带 shared 行与每块的紧凑起点）；prefill 档拆两次 launch：`a8w4_stream_sort_det_count` 先由各排序 WG 数自己那几段路由的每 expert 计数，`a8w4_stream_sort_det`（标签；编译出的 kernel 符号、profiler 里的名字是 `a8w4_stream_sort_det_split`）再取这些计数求总数与前缀后落位（`x` 已量化，只发排序 WG；`loc` 的末槽列留给侧流）。
- **输入 → 输出**：路由 `[M, 槽列]`、`x` bf16 `[M, H]` → 排序表（排序行的 token、槽号与路由权重，每块的 expert id，总行数）、`loc` `[M, 槽列]`、`xq` FP8 `[M, H]`、`xs` f32 `[M]`；路由按 16 B 一块读，可越过末尾至多 12 B（越读会跨进下一个 4 KiB 页时 AR 层先复制路由，折叠）。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>排序 + 量化，Pro</td><td>Pro AR 的 stream 与 prefill 档</td><td>3（寄存器）</td><td>158 → 3</td><td>6.8 KiB</td><td>排序 WG：一段或连续几段路由（每段 256 条）；量化 WG：4 行 × <code>H</code> 列</td><td>4</td><td>1 → 3</td><td>排序 WG 不按输出切；量化 WG 4×1</td><td>排序 WG：每线程一条路由；量化 WG：一行 <code>x</code></td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（stream 与 prefill 档） · 主路径</summary><pre>常量：M = 4096，7 个槽列 = 28672 条路由 = 112 段（每段 256 条，每线程一条）；56 个排序 WG 各管 2 段；1024 个量化 WG 各管 4 行
排序 WG
  发读本 WG 第一段的路由 id、路由权重（落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id
  for 轮 r = 0 … 6（每轮 4096 条，扫全部路由）
    [r ≤ 5] 发读第 r+1 轮的 id
    | 等第 r 轮 → 逐条 LDS 原子加 cnt[e]；[这一轮有排在本 WG 之前的路由] 同时加 bef[e]
  b → 每线程取自己几个 expert 的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
  for 段 s = 0 … 1（本 WG 的两段）
    [s = 0] 发读第 1 段的 id、权重
    | 等第 s 段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽为 −1）
  第 e % 56 个排序 WG 写 expert e 的块号与填充行（token = M、权重 0）；WG 0 写总行数与 M
量化 WG（每个 wave 一行）
  发读整行 x → 等 → 行最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq
  → lane 0 写 xs</pre></details></td></tr>
<tr><td>排序 + 量化，4 卡</td><td>Flash AR 17 起、MTP AR 13 起（shared 并进）</td><td>4（寄存器）</td><td>Flash 117 → 4 / MTP 118 → 4</td><td>6.8 / 3.8 KiB</td><td>同上</td><td>4</td><td>1 → 4</td><td>同上</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP AR（stream 档） · 主路径</summary><pre>常量：M = 4096，7 个槽列 = 28672 条路由 = 112 段（每段 256 条，每线程一条）；56 个排序 WG 各管 2 段；1024 个量化 WG 各管 4 行
排序 WG
  发读本 WG 第一段的路由 id、路由权重（落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id
  for 轮 r = 0 … 6（每轮 4096 条，扫全部路由）
    [r ≤ 5] 发读第 r+1 轮的 id
    | 等第 r 轮 → 逐条 LDS 原子加 cnt[e]；[这一轮有排在本 WG 之前的路由] 同时加 bef[e]
  b → 每线程取自己几个 expert 的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
  for 段 s = 0 … 1（本 WG 的两段）
    [s = 0] 发读第 1 段的 id、权重
    | 等第 s 段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽为 −1）
  第 e % 56 个排序 WG 写 expert e 的块号与填充行（token = M、权重 0）；WG 0 写总行数与 M
量化 WG（每个 wave 一行）
  发读整行 x → 等 → 行最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq
  → lane 0 写 xs</pre></details></td></tr>
<tr><td>确定性排序，两次 launch</td><td>w2h 族 DP 的 prefill 档</td><td>计数 4（LDS）/ 排序 3（寄存器，MTP 4）</td><td>计数 13 → 8 / 排序 Flash 133 → 3、MTP 120 → 4、Pro 161 → 3</td><td>15.8 KiB（MTP 8.8）</td><td>排序 WG 同上</td><td>4</td><td>1 → 4 / 1 → 3</td><td>不按输出切</td><td>每线程一条路由</td></tr>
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
  | Pro AR M4096（7 列共 112 段，每 WG 2 段） | 56 + 1024 | 1080 | 3 | 约 1.2 轮 |
  | Flash DP `M_r` 4096 的确定性排序（M 16384，7 列共 448 段，每 WG 7 段） | 64 | 64 | 1 | 一轮 |

  - LDS 里是每个 expert 三张表（`cnt` / `bef` / `cur`）与前缀和用的各 wave 合计，大小随 `E`（MTP 的 `E` 128 所以小）。
- **数据放置**：排序 WG 在 LDS 放每个 expert 的计数与游标；量化 WG 整行在寄存器里；WG 之间零通信。
- **流水线**（下图是 Pro AR M4096）：

```text
常量：M = 4096，7 个槽列 = 28672 条路由 = 112 段（每段 256 条，每线程一条）；56 个排序 WG 各管 2 段；1024 个量化 WG 各管 4 行
排序 WG
  发读本 WG 第一段的路由 id、路由权重（落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id
  for 轮 r = 0 … 6（每轮 4096 条，扫全部路由）
    [r ≤ 5] 发读第 r+1 轮的 id
    | 等第 r 轮 → 逐条 LDS 原子加 cnt[e]；[这一轮有排在本 WG 之前的路由] 同时加 bef[e]
  b → 每线程取自己几个 expert 的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
  for 段 s = 0 … 1（本 WG 的两段）
    [s = 0] 发读第 1 段的 id、权重
    | 等第 s 段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽为 −1）
  第 e % 56 个排序 WG 写 expert e 的块号与填充行（token = M、权重 0）；WG 0 写总行数与 M
量化 WG（每个 wave 一行）
  发读整行 x → 等 → 行最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq
  → lane 0 写 xs
```

记号：`→` 必要先后；`|` 穿插、不定精确顺序；「等 X」= 用之前等 X 到达；`b` = WG barrier；`[条件]` = 只在条件成立时做。

<details><summary>Ⓐ 只排序 · w2h 族 DP 的 prefill 档（x 已由主流的行量化写进收件箱；常量换成 Flash 的 M_r 4096）：不发量化 WG，删掉末段</summary>

```diff
- 常量：M = 4096…
+ 常量：Flash 的 M_r = 4096（M = 16384），7 个槽列 = 114688 条路由 = 448 段；64 个排序 WG 各管 7 段；不发量化 WG
~ 「for 轮 r = 0 … 6」→「for 轮 r = 0 … 27」
~ 「[r ≤ 5]」→「[r ≤ 26]」
~ 「for 段 s = 0 … 1（本 WG 的两段）」→「for 段 s = 0 … 6（本 WG 的 7 段）」
~ 「[s = 0] 发读第 1 段的 id、权重」→「[s ≤ 5] 发读第 s+1 段的 id、权重」
~ 「第 e % 56 个排序 WG」→「第 e % 64 个排序 WG」
  …
- 量化 WG（每个 wave 一行）
-   发读整行 x → 等 → 行最大值 → scale
-   → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq
-   → lane 0 写 xs
```

</details>

<details><summary>Ⓑ 末槽列留给侧流 · w2h 族 DP 的 prefill 档（shared 本地，3.6 B）：落位时 loc 的末槽列不写，由侧流写</summary>

```diff
~ 「写 loc（屏蔽为 −1）」→「写 loc（屏蔽为 −1；末槽列不写）」
```

</details>

<details><summary>Ⓒ 确定性落位 · w2h 族 DP 的 prefill 档（stream 档的在入口的同一次 launch 里，3.1 A）：不用原子抢游标，pos = 本 expert 的首行 + 编号更小的排序 WG、本 WG 前面各段、本段前面各 wave、本 wave 里 lane 号更小的同 expert 路由数，只由路由决定，所以各卡的排序行号相同、每个 expert 内按（token, 槽）排</summary>

```diff
      | 等第 s 段 → cur[e] 原子加得 pos → …
+     → b → 本段里每个 expert 的最后一条把 cur[e] 推到 pos + 1，各 wave 的计数清零 → b
~ 「（本 WG 的 7 段）」→「（本 WG 的 7 段；段内按路由号 = token × 槽列数 + 槽的顺序，每线程一条）」
~ 「| 等第 s 段 → cur[e] 原子加得 pos → 」→「| 等第 s 段 → 各 wave 把本 wave 的路由按 expert 计数进 LDS → b → pos = cur[e] + 前面各 wave 的同 expert 条数 + 本 wave 里 lane 号更小的同 expert 条数（逐 lane 比 64 次）→ 」
```

</details>

<details><summary>Ⓓ 计数单独一次 launch · w2h 族 DP 的 prefill 档：先发 a8w4_stream_sort_det_count（各排序 WG 只数自己那几段路由，写出每 expert 计数），排序 kernel 读这些计数求总数与「编号更小的 WG 之和」，不再各自扫全部路由</summary>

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

**给后续 kernel 的约定**：排序行记路由的 token 号、槽号与路由权重，排序块记 expert id，另记总行数；填充行的 token 号是越界的 `M`、权重为 0；`loc` 记每条路由的排序行号（屏蔽为 −1）；`mid` / `mq` 始终按（token, 槽）存，与排序无关。全是填充行的部分整个跳过（stream 与 prefill 的 Gate/Up 按 M16 块，prefill Down 按半个排序块）；其余填充行照算，越界的读返回 0、越界的写被丢弃。折叠 shared 的输出放在 `routes` 末尾的 `M` 行，`loc` 的末槽列指向它（3.6 A）；本地 shared 时 `loc` 末槽列由侧流写（本卡 token 指向它、其余 −1），排序不碰这一列。

**路由按 16 B 一块读**：排序 WG 与 shared 行 WG 从张量起点起按 16 B 一块读路由 id 与权重，读到末尾时最多多读 12 B。起点不对齐的视图（调用方的行切片，或 AR 分出的各子批）最后一块可能跨进下一个没映射的页，所以 AR 层把路由交给排序之前先查：跨页时把路由复制进多留余量的新缓冲（逐位相同），否则原样用；CUDA graph 捕获时按捕获的地址判一次。DP 层不查：排序读的路由是层自己的缓冲（入口收件箱里的各区，后面还有余量）。

</details>

### 3.2 Gate/Up

#### A. decode

- **用在哪**：TP 排法族 decode 档的 ②：Pro AR M 1–22，标签 `a8w4_gateup_decode`；同一计算体也是整层单 kernel 的 Gate/Up 任务（[3.2 B](#b-整层单-kernel)）。
- **输入 → 输出**：`x` bf16 `[M, H]` 与路由 → f32 `mid` `[M, 槽列, I]`，屏蔽的路由那一行为 0。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>混合版</td><td>Pro AR M 1–22</td><td>5（寄存器）</td><td>96 → 5</td><td>7.6 KiB</td><td>1 条路由 × 16 个通道（gate、up 各 16），走完整个 K；shared 每 16 个通道拆给 2 个 WG</td><td>4</td><td>1 → 5</td><td>1×1（不按输出切：4 个 wave 各管 K 的四分之一，收尾经 LDS 相加）</td><td>routed：16 个通道在 K 四分之一上的 gate 与 up（两条累加链）；shared：8 个通道在 K 四分之一上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（M 1–22） · 主路径</summary><pre>常量：K = H = 7168 = 56 个 K128 步；4 个 wave 各管 K 的四分之一 = 14 个 K128 步（wave w 管步 14w … 14w+13）；N 方向 16 个 gate + 16 个 up 通道
序言
  WG 的前 12 个线程各写一张小表进 LDS（d = 0–11 一套，全 WG 共用）
  发读 x 行（bf16）| 读这条路由的 expert id
  → 等 id → 发读本 wave 头两个指数差字（gate、up 各一）→ 发读步 0、1 的 gate、up（共 4 条 16 B）
  → [路由没被屏蔽] 发读这 16 个通道的 gate、up 通道因子
  等 x → 本 wave 的 |x| 最大值写 LDS → b → 读各 wave 的最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b → 补发步 2 的 gate、up
for i = 0 … 13（本 wave 的第 i 个 K128 步）
  [i ≤ 10] 补发步 i+3 的 gate、up（[i+3 是 4 的倍数] 先发它的两个指数差字）
  → [i 是 4 的倍数] 两个指数差字各用一条字节置换拼成从本 wave 第一步对齐的字
  → 从 LDS 读激活两次 16 B（K 段 g 取这一步的 32g..32g+31，广播）→ 等 W(i)
  → gate、up 各查一次小表、各解 4 个字 → 8 条 MFMA（gate、up 两条链交替）
收尾
  各 wave 把 gate、up 两条链的第 0 行写进 LDS → b
  → 线程 &lt; 16：4 个四分之一相加 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid</pre></details></td></tr>
</tbody>
</table>

  - grid = (`I`/16, `M`·(槽列数 + 1))：x 维 = N16 块，y 维 = 每个 token 的各槽列，再加 1 行（shared 拆成两半）。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Pro AR M1 / M22 | (24, 8) / (24, 176) | 192 / 4224 | 0.6 / 13.9 | 一轮 / 约 2.8 轮 |

  - shared 作末槽列一起算（混合）；shared 只在 token 的首个 routed id ≥ 0 且末槽列是 `E` 时算，否则不读权重、那行为 0。
- **数据放置**：`x` 行量化后放 LDS 给各 wave 共用（广播读）；routed 权重直读寄存器、不经 LDS（每份权重只服务一条路由），每个 K128 步一个 lane 两条 16 B（同通道块的 gate 行、up 行），在途 6 条：量化 `x` 之前先发 4 条、之后补 2 条；指数差字每 4 个 K128 步一个，在它覆盖的第一块的权重之前发；shared 的 FP8 权重直接当 MFMA 操作数；权重按非临时策略读。
- **流水线**（各 wave 同步走；下图是 Pro AR M1 的一个 routed WG）：

```text
常量：K = H = 7168 = 56 个 K128 步；4 个 wave 各管 K 的四分之一 = 14 个 K128 步（wave w 管步 14w … 14w+13）；N 方向 16 个 gate + 16 个 up 通道
序言
  WG 的前 12 个线程各写一张小表进 LDS（d = 0–11 一套，全 WG 共用）
  发读 x 行（bf16）| 读这条路由的 expert id
  → 等 id → 发读本 wave 头两个指数差字（gate、up 各一）→ 发读步 0、1 的 gate、up（共 4 条 16 B）
  → [路由没被屏蔽] 发读这 16 个通道的 gate、up 通道因子
  等 x → 本 wave 的 |x| 最大值写 LDS → b → 读各 wave 的最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b → 补发步 2 的 gate、up
for i = 0 … 13（本 wave 的第 i 个 K128 步）
  [i ≤ 10] 补发步 i+3 的 gate、up（[i+3 是 4 的倍数] 先发它的两个指数差字）
  → [i 是 4 的倍数] 两个指数差字各用一条字节置换拼成从本 wave 第一步对齐的字
  → 从 LDS 读激活两次 16 B（K 段 g 取这一步的 32g..32g+31，广播）→ 等 W(i)
  → gate、up 各查一次小表、各解 4 个字 → 8 条 MFMA（gate、up 两条链交替）
收尾
  各 wave 把 gate、up 两条链的第 0 行写进 LDS → b
  → 线程 < 16：4 个四分之一相加 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid
```

记号：`→` 必要先后；`|` 穿插；「等 X」= 用前等读到达；`b` = WG barrier；`W(i)` = 第 `i` 个 K128 步的 gate、up 权重读；`[条件]` = 只在条件成立时做。图中「第 0 行」指 MFMA 的行：A 是广播到 16 行的激活，第 0 行的列 `n` 就是通道 `n`。

- **关键设计**：少先发、边用边补：在途读少、寄存器少（96 → 每 SIMD 5 个 wave），每 SIMD 能多驻 wave 掩盖读延迟；权重非临时读：单卡 Gate/Up M1 / 2 / 4 是常规读的 0.65 / 0.62 / 0.58×。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- wave 分工（推断，由任务划分推出）：一个 WG 只管 16 个 gate + 16 个 up 通道，极小的 M 也有足够多的 WG 铺满 CU；4 个 wave 都要有活，只剩沿 K 切四份，在收尾经 LDS 相加；16 B 不成对，一条读只含一行，gate 与 up 两条链共用同一份激活。
- 在途几条：量化前先发 6 条时 101 个寄存器（每 SIMD 4 个 wave），峰值在量化的逐值除法路径（极端行才走）；量化前先发 4 条、量化后补 2 条是 96 个、5 个 wave。也试过先发 6 条、逐值除法每 4 个值打包写完再算下 4 个（同样 96 个）：同窗 4 轮 M4 慢 5%、其余 ±1%，取 4 + 2。
- 指数差字：K 的四分之一是 14 个 K128 步，wave 1、3 从字的中间开始；每 4 步用一条字节置换把字 `q`、`q+1` 拼成从本 wave 第一步对齐的字，每个 wave 读 gate、up 各 4 个字；每个字的读紧挨它覆盖的块（否则调度器把它排到全部权重读之后）。
- 非临时读（ATT，单卡 M1）：常规读时主循环等全局读占 34%，限在经 cache 的读吞吐（约 1.9 TB/s）；改后 M1 的 Gate/Up 14.75 → 9.5 µs、1.57 → 2.43 TB/s，整层 M1–5 为常规读时的 0.65–0.69×。
- 16 B 布局对 8 B 布局（同窗 4 轮，kernel 耗时）：M1 / 2 / 4 / 8 / 16 为 0.95 / 0.98 / 0.93 / 0.96 / 1.00×（2.55–3.39 TB/s）；M16 两种布局都卡在约 3.3 TB/s；线程跟踪里发不出 VMEM 占 62–77%：仍受读权重限。
- shared 槽列每 16 个通道拆给 2 个 WG：FP8 权重字节是 fp4 的两倍，拆开后每个 WG 读的字节与 routed 相同。
- 屏蔽的路由用 0 字节的缓冲视图去读，硬件越界检查直接返回 0、不访存，没有分支；SiLU 用硬件的近似 exp / 倒数，精度在容差内。
- decode 档不排序的收益：M1 快 2.6–5.8 倍（单卡测量）；代价是多一套 kernel，求和次序与排序档不同。

</details>

#### B. 整层单 kernel

- **用在哪**：w2h 族的 decode 档，②④⑤ 在一次 launch 里；Down 读 w2h。AR：Flash M 1–16（CUDA graph 捕获里 1–9）、MTP M 1–12，标签 `a8w4_w2h_decode_ar`，首行 M1 是先解码的版本（同标签）；DP：Flash 与 MTP `M_r` 1–4、Pro 1–2，标签 `a8w4_w2h_decode_ag_rs`，入口并进（编号最小的 `W` 个 Gate/Up 任务先推本卡行）。
- **输入 → 输出**：`x` bf16 与路由（AR：全部 `M` 行，各卡相同；DP：本卡 `M_r` 行）→ `out` bf16（AR：各卡都写全部 `M` 行；DP：本卡行）；中间的 f32 `mid` 写进各卡的落地区，各片 partial 写进出口槽（2.3）。
- **任务划分**（一维 grid、每 WG 256 线程；编号在前的是 Gate/Up 任务，在后的是 Down WG）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>Flash AR</td><td>M 2–16（捕获里 2–9）</td><td>4（寄存器）</td><td>124 → 4</td><td>5.6 KiB（两种 WG 共用一块）</td><td>Gate/Up 任务：1 条路由 × 16 个通道（同 3.2 A）；Down WG：1 个 token × 本卡 1280 列里的 32 列（2 个 N16 块）× K 的一片（卡 z 的 <code>I</code>）</td><td>4</td><td>1 → 4</td><td>Gate/Up 同 3.2 A；Down 不按输出切（按路由列分给 wave，收尾经 LDS 相加）</td><td>Gate/Up 同 3.2 A；Down：wave 0–2 轮流管 6 个路由列（各 2 列），wave 3 管 shared</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash AR（M 2–16） · 主路径</summary><pre>常量：W = 4，M = 8；每 token 288 个 Gate/Up 任务 + 160 个 Down WG（40 个列块 × 4 片）；本卡 1280 列、Down WG 32 列；片 = 4 个整 K128 步 + 尾组半块；6 个路由列 + shared
Gate/Up 任务（3.2 A 的序言 → for i = 0 … 9 → 收尾，K 四分之一 = 10 个 K128 步）
  序言多读本任务的奇偶字 p
  收尾的 f32 mid 改为：先把本卡落地区 [1 − p, 4 个源卡] 的同一字写回哨兵 → 系统级写进 4 张卡落地区的 [p, 本卡, 行, 通道] → 线程 0 翻转奇偶字
Down WG（token t、列块 j、片 z；读本 WG 的奇偶字 p）
  每个 wave 写自己的一套小表
  路由 wave w（w = 0 … 2，管路由列 w、w + 3）：读调用方的路由 id、权重 → 发读两列 × 2 个 N16 块的 w2h：每块指数差字 + 4 条 16 B + 尾组半块 8 B，再加通道因子
  shared wave：发读 shared w2 在本卡列上卡 z 那片的 FP8 行（不等路由）
  for 列 c = 本 wave 的两列（shared wave 只有 shared 一列）
    有界等待落地区 [p, z] 里 (t, c) 那一行的首字不是哨兵（轮询间休眠）→ 读整行 576 个 f32，查到哨兵整行重读
    → 行最大值 → scale → 量化写进 LDS 本列的一段
    → for 块 b = 0 … 1：for k = 0 … 4（[k ≤ 3] 整 K128 步：读 LDS 激活 → 等 W → 解码 → 4 条 MFMA；[k = 4] 尾组半块：2 条 MFMA）
    → × 通道因子 × scale × 路由权重（屏蔽的选成 0）→ lane &lt; 16 写进 LDS 的 partial 区
  b → 出口（每个 N16 块一个 wave）：按 decode 交换的次序加 7 列的 partial（树形和）
  → lane 组 g 把本片 partial 写穿进卡 g 出口槽的 [p, 本卡, t, j, z, 列]（本卡本片不写，直接用）
  → 有界等待本卡出口槽里卡 z 这些列的 4 片 [p, z, t, j, g, 列] 都不是哨兵 → 写回哨兵
  → 按片序 0 … 3 f32 相加 → lane 组 0 写 bf16 out[t, z·1280 + 32j + 列]
  → 线程 0 翻转奇偶字</pre></details></td></tr>
<tr><td>Flash AR 先解码</td><td>M1</td><td>2（寄存器）</td><td>194 → 2</td><td>同上</td><td>同上</td><td>4</td><td>1 → 2</td><td>同上</td><td>同上；路由 wave 等 <code>mid</code> 前先把两列 w2h 解成 FP8 操作数</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash AR（M1） · 主路径 + Ⓐ 先解码</summary><pre>常量：W = 4，M = 1；每 token 288 个 Gate/Up 任务 + 160 个 Down WG（40 个列块 × 4 片）；本卡 1280 列、Down WG 32 列；片 = 4 个整 K128 步 + 尾组半块；6 个路由列 + shared ◀Ⓐ
Gate/Up 任务（3.2 A 的序言 → for i = 0 … 9 → 收尾，K 四分之一 = 10 个 K128 步）
  序言多读本任务的奇偶字 p
  收尾的 f32 mid 改为：先把本卡落地区 [1 − p, 4 个源卡] 的同一字写回哨兵 → 系统级写进 4 张卡落地区的 [p, 本卡, 行, 通道] → 线程 0 翻转奇偶字
Down WG（token t、列块 j、片 z；读本 WG 的奇偶字 p）
  每个 wave 写自己的一套小表
  路由 wave w（w = 0 … 2，管路由列 w、w + 3）：读调用方的路由 id、权重 → 发读两列 × 2 个 N16 块的 w2h：每块指数差字 + 4 条 16 B + 尾组半块 8 B，再加通道因子
  shared wave：发读 shared w2 在本卡列上卡 z 那片的 FP8 行（不等路由）
  [路由 wave] 等全部 w2h 读 → 查小表把本 wave 各列、各块的 5 个 K128 步（含尾组半块）解成 FP8 操作数（钉在寄存器里） ◀Ⓐ
  for 列 c = 本 wave 的两列（shared wave 只有 shared 一列）
    有界等待落地区 [p, z] 里 (t, c) 那一行的首字不是哨兵（轮询间休眠）→ 读整行 576 个 f32，查到哨兵整行重读
    → 行最大值 → scale → 量化写进 LDS 本列的一段
  [路由 wave] for 列 c = 本 wave 的两列（各列都量化完才做 MFMA） ◀Ⓐ
    → for 块 b = 0 … 1：for k = 0 … 4（[k ≤ 3] 整 K128 步：读 LDS 激活 → 用解好的操作数 → 4 条 MFMA；[k = 4] 尾组半块：2 条 MFMA） ◀Ⓐ
    → × 通道因子 × scale × 路由权重（屏蔽的选成 0）→ lane &lt; 16 写进 LDS 的 partial 区
  b → 出口（每个 N16 块一个 wave）：按 decode 交换的次序加 7 列的 partial（树形和）
  → lane 组 g 把本片 partial 写穿进卡 g 出口槽的 [p, 本卡, t, j, z, 列]（本卡本片不写，直接用）
  → 有界等待本卡出口槽里卡 z 这些列的 4 片 [p, z, t, j, g, 列] 都不是哨兵 → 写回哨兵
  → 按片序 0 … 3 f32 相加 → lane 组 0 写 bf16 out[t, z·1280 + 32j + 列]
  → 线程 0 翻转奇偶字</pre></details></td></tr>
<tr><td>Flash DP</td><td><code>M_r</code> 1–4</td><td>3（寄存器）</td><td>130 → 3</td><td>5.6 KiB</td><td>同 Flash AR</td><td>4</td><td>1 → 3</td><td>同上</td><td>同上；编号最小的 4 个 Gate/Up 任务先各给一张卡推本卡行</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash DP（M_r 1–4） · 主路径 + Ⓑ DP 入口并进</summary><pre>常量：W = 4，M_r = 4（M = 16）；每 token 288 个 Gate/Up 任务 + 160 个 Down WG（40 个列块 × 4 片）；本卡 1280 列、Down WG 32 列；片 = 4 个整 K128 步 + 尾组半块；6 个路由列 + shared ◀Ⓑ
Gate/Up 任务（3.2 A 的序言 → for i = 0 … 9 → 收尾，K 四分之一 = 10 个 K128 步）
  序言多读本任务的奇偶字 p 与它来源行的调用计数 n ◀Ⓑ
  [编号 &lt; W 的任务（推送者 x）] 先把本卡各行按入口的字节量化、写穿进卡 (rank + x) 的入口收件箱 → 等写落地 → 置旗 = 各行计数 + 1 ◀Ⓑ
  有界等待自己 token 那行的入口旗 = n + 1 → 从本卡收件箱系统级读这一行的 FP8 与 xs（不再读 x、不量化） ◀Ⓑ
  [token 的首个任务] 把收件箱行尾的路由（id + 1 与权重）写进本卡落地区之后的路由字 [p]、另一套写回哨兵 ◀Ⓑ
  收尾的 f32 mid 改为：先把本卡落地区 [1 − p, 4 个源卡] 的同一字写回哨兵 → 系统级写进 4 张卡落地区的 [p, 本卡, 行, 通道] → 线程 0 翻转奇偶字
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
  b → 出口（每个 N16 块一个 wave）：按 decode 交换的次序加 7 列的 partial（树形和）
  → lane 组 home 把本片 partial 写穿进 home 卡出口槽的 [p, 本卡, t, j, z, 列]（home 是本卡、片是本卡的不写） ◀Ⓑ
  → [本卡是 home] 有界等待本卡出口槽里卡 z 这些列的 4 片都不是哨兵 → 写回哨兵 → 按片序 0 … 3 f32 相加 → lane 组 0 写 bf16 out[t − 本卡·M_r, z·1280 + 32j + 列] ◀Ⓑ
  → 线程 0 翻转奇偶字</pre></details></td></tr>
<tr><td>MTP AR</td><td>M 1–12（M1 先解码）</td><td>2（寄存器）</td><td>186 → 2</td><td>5.6 KiB</td><td>Down WG：1 个 token × 64 列（4 个 N16 块）× 一片</td><td>4</td><td>1 → 2</td><td>同上</td><td>Down：wave 0–2 各管 1 个路由列，wave 3 管 shared</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · MTP AR（M 2–12） · 主路径 + Ⓒ 常量</summary><pre>常量：W = 4，M = 8；每 token 180 个 Gate/Up 任务 + 80 个 Down WG（20 个列块 × 4 片）；本卡 1280 列、Down WG 64 列；片 = 4 个整 K128 步 + 尾组半块；3 个路由列 + shared ◀Ⓒ
Gate/Up 任务（3.2 A 的序言 → for i = 0 … 9 → 收尾，K 四分之一 = 10 个 K128 步）
  序言多读本任务的奇偶字 p
  收尾的 f32 mid 改为：先把本卡落地区 [1 − p, 4 个源卡] 的同一字写回哨兵 → 系统级写进 4 张卡落地区的 [p, 本卡, 行, 通道] → 线程 0 翻转奇偶字
Down WG（token t、列块 j、片 z；读本 WG 的奇偶字 p）
  每个 wave 写自己的一套小表
  路由 wave w（w = 0 … 2，管路由列 w）：读调用方的路由 id、权重 → 发读一列 × 4 个 N16 块的 w2h：每块指数差字 + 4 条 16 B + 尾组半块 8 B，再加通道因子 ◀Ⓒ
  shared wave：发读 shared w2 在本卡列上卡 z 那片的 FP8 行（不等路由）
  for 列 c = 本 wave 的一列（shared wave 只有 shared 一列） ◀Ⓒ
    有界等待落地区 [p, z] 里 (t, c) 那一行的首字不是哨兵（轮询间休眠）→ 读整行 576 个 f32，查到哨兵整行重读
    → 行最大值 → scale → 量化写进 LDS 本列的一段
    → for 块 b = 0 … 3：for k = 0 … 4（[k ≤ 3] 整 K128 步：读 LDS 激活 → 等 W → 解码 → 4 条 MFMA；[k = 4] 尾组半块：2 条 MFMA） ◀Ⓒ
    → × 通道因子 × scale × 路由权重（屏蔽的选成 0）→ lane &lt; 16 写进 LDS 的 partial 区
  b → 出口（每个 N16 块一个 wave）：按 decode 交换的次序加 4 列的 partial（树形和） ◀Ⓒ
  → lane 组 g 把本片 partial 写穿进卡 g 出口槽的 [p, 本卡, t, j, z, 列]（本卡本片不写，直接用）
  → 有界等待本卡出口槽里卡 z 这些列的 4 片 [p, z, t, j, g, 列] 都不是哨兵 → 写回哨兵
  → 按片序 0 … 3 f32 相加 → lane 组 0 写 bf16 out[t, z·1280 + 64j + 列] ◀Ⓒ
  → 线程 0 翻转奇偶字</pre></details><details><summary>完整流程 · MTP AR（M1） · 主路径 + Ⓐ 先解码 + Ⓒ 常量</summary><pre>常量：W = 4，M = 1；每 token 180 个 Gate/Up 任务 + 80 个 Down WG（20 个列块 × 4 片）；本卡 1280 列、Down WG 64 列；片 = 4 个整 K128 步 + 尾组半块；3 个路由列 + shared ◀ⒶⒸ
Gate/Up 任务（3.2 A 的序言 → for i = 0 … 9 → 收尾，K 四分之一 = 10 个 K128 步）
  序言多读本任务的奇偶字 p
  收尾的 f32 mid 改为：先把本卡落地区 [1 − p, 4 个源卡] 的同一字写回哨兵 → 系统级写进 4 张卡落地区的 [p, 本卡, 行, 通道] → 线程 0 翻转奇偶字
Down WG（token t、列块 j、片 z；读本 WG 的奇偶字 p）
  每个 wave 写自己的一套小表
  路由 wave w（w = 0 … 2，管路由列 w）：读调用方的路由 id、权重 → 发读一列 × 4 个 N16 块的 w2h：每块指数差字 + 4 条 16 B + 尾组半块 8 B，再加通道因子 ◀Ⓒ
  shared wave：发读 shared w2 在本卡列上卡 z 那片的 FP8 行（不等路由）
  [路由 wave] 等全部 w2h 读 → 查小表把本 wave 各列、各块的 5 个 K128 步（含尾组半块）解成 FP8 操作数（钉在寄存器里） ◀Ⓐ
  for 列 c = 本 wave 的一列（shared wave 只有 shared 一列） ◀Ⓒ
    有界等待落地区 [p, z] 里 (t, c) 那一行的首字不是哨兵（轮询间休眠）→ 读整行 576 个 f32，查到哨兵整行重读
    → 行最大值 → scale → 量化写进 LDS 本列的一段
  [路由 wave] for 列 c = 本 wave 的一列（各列都量化完才做 MFMA） ◀ⒶⒸ
    → for 块 b = 0 … 3：for k = 0 … 4（[k ≤ 3] 整 K128 步：读 LDS 激活 → 用解好的操作数 → 4 条 MFMA；[k = 4] 尾组半块：2 条 MFMA） ◀ⒶⒸ
    → × 通道因子 × scale × 路由权重（屏蔽的选成 0）→ lane &lt; 16 写进 LDS 的 partial 区
  b → 出口（每个 N16 块一个 wave）：按 decode 交换的次序加 4 列的 partial（树形和） ◀Ⓒ
  → lane 组 g 把本片 partial 写穿进卡 g 出口槽的 [p, 本卡, t, j, z, 列]（本卡本片不写，直接用）
  → 有界等待本卡出口槽里卡 z 这些列的 4 片 [p, z, t, j, g, 列] 都不是哨兵 → 写回哨兵
  → 按片序 0 … 3 f32 相加 → lane 组 0 写 bf16 out[t, z·1280 + 64j + 列] ◀Ⓒ
  → 线程 0 翻转奇偶字</pre></details></td></tr>
<tr><td>MTP DP</td><td><code>M_r</code> 1–4</td><td>2（寄存器）</td><td>178 → 2</td><td>5.6 KiB</td><td>同 MTP AR</td><td>4</td><td>1 → 2</td><td>同上</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · MTP DP（M_r 1–4） · 主路径 + Ⓑ DP 入口并进 + Ⓒ 常量</summary><pre>常量：W = 4，M_r = 4（M = 16）；每 token 180 个 Gate/Up 任务 + 80 个 Down WG（20 个列块 × 4 片）；本卡 1280 列、Down WG 64 列；片 = 4 个整 K128 步 + 尾组半块；3 个路由列 + shared ◀ⒷⒸ
Gate/Up 任务（3.2 A 的序言 → for i = 0 … 9 → 收尾，K 四分之一 = 10 个 K128 步）
  序言多读本任务的奇偶字 p 与它来源行的调用计数 n ◀Ⓑ
  [编号 &lt; W 的任务（推送者 x）] 先把本卡各行按入口的字节量化、写穿进卡 (rank + x) 的入口收件箱 → 等写落地 → 置旗 = 各行计数 + 1 ◀Ⓑ
  有界等待自己 token 那行的入口旗 = n + 1 → 从本卡收件箱系统级读这一行的 FP8 与 xs（不再读 x、不量化） ◀Ⓑ
  [token 的首个任务] 把收件箱行尾的路由（id + 1 与权重）写进本卡落地区之后的路由字 [p]、另一套写回哨兵 ◀Ⓑ
  收尾的 f32 mid 改为：先把本卡落地区 [1 − p, 4 个源卡] 的同一字写回哨兵 → 系统级写进 4 张卡落地区的 [p, 本卡, 行, 通道] → 线程 0 翻转奇偶字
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
  b → 出口（每个 N16 块一个 wave）：按 decode 交换的次序加 4 列的 partial（树形和） ◀Ⓒ
  → lane 组 home 把本片 partial 写穿进 home 卡出口槽的 [p, 本卡, t, j, z, 列]（home 是本卡、片是本卡的不写） ◀Ⓑ
  → [本卡是 home] 有界等待本卡出口槽里卡 z 这些列的 4 片都不是哨兵 → 写回哨兵 → 按片序 0 … 3 f32 相加 → lane 组 0 写 bf16 out[t − 本卡·M_r, z·1280 + 64j + 列] ◀ⒷⒸ
  → 线程 0 翻转奇偶字</pre></details></td></tr>
<tr><td>Pro DP</td><td><code>M_r</code> 1–2</td><td>3（寄存器）</td><td>160 → 3</td><td>7.6 KiB</td><td>Down WG：1 个 token × 本卡 896 列里的 64 列 × 一片（卡 z 的 384）</td><td>4</td><td>1 → 3</td><td>同上</td><td>Down：wave 0–2 轮流管 6 个路由列（各 2 列），wave 3 管 shared</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro DP（M_r 1–2） · 主路径 + Ⓑ DP 入口并进 + Ⓓ 常量</summary><pre>常量：W = 8，M_r = 2（M = 16）；每 token 192 个 Gate/Up 任务 + 112 个 Down WG（14 个列块 × 8 片）；本卡 896 列、Down WG 64 列；片 = 3 个整 K128 步；6 个路由列 + shared ◀ⒷⒹ
Gate/Up 任务（3.2 A 的序言 → for i = 0 … 13 → 收尾，K 四分之一 = 14 个 K128 步） ◀Ⓓ
  序言多读本任务的奇偶字 p 与它来源行的调用计数 n ◀Ⓑ
  [编号 &lt; W 的任务（推送者 x）] 先把本卡各行按入口的字节量化、写穿进卡 (rank + x) 的入口收件箱 → 等写落地 → 置旗 = 各行计数 + 1 ◀Ⓑ
  有界等待自己 token 那行的入口旗 = n + 1 → 从本卡收件箱系统级读这一行的 FP8 与 xs（不再读 x、不量化） ◀Ⓑ
  [token 的首个任务] 把收件箱行尾的路由（id + 1 与权重）写进本卡落地区之后的路由字 [p]、另一套写回哨兵 ◀Ⓑ
  收尾的 f32 mid 改为：先把本卡落地区 [1 − p, 8 个源卡] 的同一字写回哨兵 → 系统级写进 8 张卡落地区的 [p, 本卡, 行, 通道] → 线程 0 翻转奇偶字 ◀Ⓓ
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
  b → 出口（每个 N16 块一个 wave）：按 decode 交换的次序加 7 列的 partial（树形和）
  → lane 组 home 把本片 partial 写穿进 home 卡出口槽的 [p, 本卡, t, j, z, 列]（home 是本卡、片是本卡的不写） ◀Ⓑ
  → [本卡是 home] 有界等待本卡出口槽里卡 z 这些列的 8 片都不是哨兵（每组 lane 收两张卡的片） → 写回哨兵 → 按片序 0 … 7 f32 相加 → lane 组 0 写 bf16 out[t − 本卡·M_r, z·896 + 64j + 列] ◀ⒷⒹ
  → 线程 0 翻转奇偶字</pre></details></td></tr>
</tbody>
</table>

  - grid = `M`·（每 token 的 Gate/Up 任务 + 每 token 的 Down WG）：Gate/Up 任务 t·任务数 + … 按（token，槽，N16 块）编号；Down WG 编号 = 任务总数 + (t·（本卡列 ÷ Down WG 列数）+ j)·`W` + z，片号最快、同一 (t, j) 的 `W` 片编号相邻。每 token 的数（1.6 的常量表）：Flash 288 + 160、MTP 180 + 80、Pro 192 + 112。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Flash AR M1 / M8 | 448 / 3584 | 448 / 3584 | 1.5 / 11.8 | 一轮 / 约 2.9 轮 |
  | Flash DP `M_r` 4（M 16） | 7168 | 7168 | 23.6 | 约 7.9 轮 |
  | Pro DP `M_r` 2（M 16） | 4864 | 4864 | 16.0 | 约 5.3 轮 |

  - 两种 WG 不同时用 LDS，共用一块：Gate/Up 放 `x` 行、各 wave 的部分和与小表；Down 放各路由列与 shared 的 `mid` 行（量化后的 FP8）与 partial。
- **数据放置**：Gate/Up 任务同 3.2 A（16 B 布局、核内量化 `x`），收尾把 16 个通道的 f32 `mid` 系统级写进各卡落地区的 [奇偶, 本卡, 行, 通道]（数据即旗）；Down 的路由 wave 先把它全部列 × 块的 w2h 读一次发出（每列：本片的 4 个整 K128 步 + 尾组半块，每个 N16 块一份），再系统级轮询落地区里卡 z 推来的 `mid` 行；shared wave 的 FP8 权重读不等路由；Down 每列的 `mid` 行按行量化进 LDS，partial 写进 LDS。
- **流水线**（下图是 Flash AR M8；Gate/Up 任务即 3.2 A 的流程，换下面一处收尾）：

```text
常量：W = 4，M = 8；每 token 288 个 Gate/Up 任务 + 160 个 Down WG（40 个列块 × 4 片）；本卡 1280 列、Down WG 32 列；片 = 4 个整 K128 步 + 尾组半块；6 个路由列 + shared
Gate/Up 任务（3.2 A 的序言 → for i = 0 … 9 → 收尾，K 四分之一 = 10 个 K128 步）
  序言多读本任务的奇偶字 p
  收尾的 f32 mid 改为：先把本卡落地区 [1 − p, 4 个源卡] 的同一字写回哨兵 → 系统级写进 4 张卡落地区的 [p, 本卡, 行, 通道] → 线程 0 翻转奇偶字
Down WG（token t、列块 j、片 z；读本 WG 的奇偶字 p）
  每个 wave 写自己的一套小表
  路由 wave w（w = 0 … 2，管路由列 w、w + 3）：读调用方的路由 id、权重 → 发读两列 × 2 个 N16 块的 w2h：每块指数差字 + 4 条 16 B + 尾组半块 8 B，再加通道因子
  shared wave：发读 shared w2 在本卡列上卡 z 那片的 FP8 行（不等路由）
  for 列 c = 本 wave 的两列（shared wave 只有 shared 一列）
    有界等待落地区 [p, z] 里 (t, c) 那一行的首字不是哨兵（轮询间休眠）→ 读整行 576 个 f32，查到哨兵整行重读
    → 行最大值 → scale → 量化写进 LDS 本列的一段
    → for 块 b = 0 … 1：for k = 0 … 4（[k ≤ 3] 整 K128 步：读 LDS 激活 → 等 W → 解码 → 4 条 MFMA；[k = 4] 尾组半块：2 条 MFMA）
    → × 通道因子 × scale × 路由权重（屏蔽的选成 0）→ lane < 16 写进 LDS 的 partial 区
  b → 出口（每个 N16 块一个 wave）：按 decode 交换的次序加 7 列的 partial（树形和）
  → lane 组 g 把本片 partial 写穿进卡 g 出口槽的 [p, 本卡, t, j, z, 列]（本卡本片不写，直接用）
  → 有界等待本卡出口槽里卡 z 这些列的 4 片 [p, z, t, j, g, 列] 都不是哨兵 → 写回哨兵
  → 按片序 0 … 3 f32 相加 → lane 组 0 写 bf16 out[t, z·1280 + 32j + 列]
  → 线程 0 翻转奇偶字
```

记号：`→` 必要先后；`|` 穿插；「等 X」= 用前等 X 到达；`b` = WG barrier；`p` = 本 WG 的奇偶字；片 z = 卡 z 的 `I` 切片在 w2h 的 K 里那段；`[条件]` = 只在条件成立时做。

出口的收发（同一 token t、同一列块 j；列块 j = 本卡列的第 32j … 32j + 31 列，MTP 与 Pro 是 64 列）：

| 卡 r 上的 Down WG (t, j, z) | 算并发出 | 收、加、写 |
|---|---|---|
| AR | 卡 r 的列块 j 在片 z 上的 partial：lane 组 g 写穿进卡 g 出口槽 [p, 源卡 r, t, j, 片 z]（8 卡时 lane 组 g 管卡 g、g + 4；收方与片都是本卡时不写，直接用） | 本卡出口槽 [p, 源卡 z, t, j, 片 0 … `W`−1] = 卡 z 的列块 j 的 `W` 片（卡 z 上的 WG (t, j, 0 … `W`−1) 发来）→ 按片序 f32 加 → out[t, z·本卡列 + 32j + 列] |
| DP | 同上，只写 home 卡的出口槽 | 只在 home 卡上收、加 → out[t − home·`M_r`, z·本卡列 + 32j + 列] |

同一 (t, j) 的 `W` 张卡 × `W` 片构成一个 `W` × `W` 矩阵：元 (r, z) 由卡 r 的 WG (t, j, z) 算、发给每张卡（DP 只发 home）；收方卡上的 WG (t, j, z) 收矩阵的第 z 行、加齐后写卡 z 那段列。所以每张卡的 `W` 个 WG (t, j, ·) 合起来写满 token t 在 `W` 张卡列块 j 上的列（拼列）。

<details><summary>Ⓐ 先解码 · Flash 与 MTP 的 AR 首行（M1，表行的先解码选项）：路由 wave 在等 mid 之前先把它两列 w2h 解成 FP8 操作数、钉在寄存器里；mid 到后先量化全部列，再做两条 MFMA 链（数值不变，寄存器 124 → 194）</summary>

```diff
+   [路由 wave] 等全部 w2h 读 → 查小表把本 wave 各列、各块的 5 个 K128 步（含尾组半块）解成 FP8 操作数（钉在寄存器里）
    for 列 c = 本 wave 的两列（shared wave 只有 shared 一列）
      有界等待落地区 [p, z] 里 (t, c) 那一行的首字不是哨兵（轮询间休眠）→ 读整行 576 个 f32，查到哨兵整行重读
      → 行最大值 → scale → 量化写进 LDS 本列的一段
+   [路由 wave] for 列 c = 本 wave 的两列（各列都量化完才做 MFMA）
~ 「（[k ≤ 3] 整 K128 步：读 LDS 激活 → 等 W → 解码 → 4 条 MFMA；」→「（[k ≤ 3] 整 K128 步：读 LDS 激活 → 用解好的操作数 → 4 条 MFMA；」
~ 「M = 8；」→「M = 1；」
```

</details>

<details><summary>Ⓑ DP 入口并进 · 三种层的 DP decode 档（标签 a8w4_w2h_decode_ag_rs）：编号最小的 W 个任务先把本卡行量化、推进各卡入口收件箱并置旗；各任务等自己 token 那行的旗再读 FP8 行；token 的首个任务把路由写进本卡路由字，Down 轮询它；出口只送 home 卡、只有 home 收</summary>

```diff
-   序言多读本任务的奇偶字 p
+   序言多读本任务的奇偶字 p 与它来源行的调用计数 n
+   [编号 < W 的任务（推送者 x）] 先把本卡各行按入口的字节量化、写穿进卡 (rank + x) 的入口收件箱 → 等写落地 → 置旗 = 各行计数 + 1
+   有界等待自己 token 那行的入口旗 = n + 1 → 从本卡收件箱系统级读这一行的 FP8 与 xs（不再读 x、不量化）
+   [token 的首个任务] 把收件箱行尾的路由（id + 1 与权重）写进本卡落地区之后的路由字 [p]、另一套写回哨兵
    收尾的 f32 mid 改为：先把本卡落地区 [1 − p, 4 个源卡] 的同一字写回哨兵 → 系统级写进 4 张卡落地区的 [p, 本卡, 行, 通道] → 线程 0 翻转奇偶字
+   → 本任务的调用计数 + 1
  …
-   路由 wave w（w = 0 … 2，管路由列 w、w + 3）：读调用方的路由 id、权重 → 发读两列 × 2 个 N16 块的 w2h：每块指数差字 + 4 条 16 B + 尾组半块 8 B，再加通道因子
+   路由 wave w（w = 0 … 2，管路由列 w、w + 3）：本 wave 各列 mid 行的首轮读与本卡路由字的轮询一起发 → 有界等待路由字不是哨兵 → 发读两列 × 2 个 N16 块的 w2h：每块指数差字 + 4 条 16 B + 尾组半块 8 B，再加通道因子
  …
-     有界等待落地区 [p, z] 里 (t, c) 那一行的首字不是哨兵（轮询间休眠）→ 读整行 576 个 f32，查到哨兵整行重读
+     等这一列的首轮读（与路由字一起发的整行 576 个 f32；本 wave 的各列一起等）→ 查到哨兵整行重读（有界）
  …
-   → lane 组 g 把本片 partial 写穿进卡 g 出口槽的 [p, 本卡, t, j, z, 列]（本卡本片不写，直接用）
-   → 有界等待本卡出口槽里卡 z 这些列的 4 片 [p, z, t, j, g, 列] 都不是哨兵 → 写回哨兵
-   → 按片序 0 … 3 f32 相加 → lane 组 0 写 bf16 out[t, z·1280 + 32j + 列]
+   → lane 组 home 把本片 partial 写穿进 home 卡出口槽的 [p, 本卡, t, j, z, 列]（home 是本卡、片是本卡的不写）
+   → [本卡是 home] 有界等待本卡出口槽里卡 z 这些列的 4 片都不是哨兵 → 写回哨兵 → 按片序 0 … 3 f32 相加 → lane 组 0 写 bf16 out[t − 本卡·M_r, z·1280 + 32j + 列]
~ 「M = 8；」→「M_r = 4（M = 16）；」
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

<details><summary>Ⓓ 常量 · Pro（8 卡、I 384 没有尾组）：本卡 896 列、Down WG 64 列；片 = 3 个整 K128 步（片起点不整 4 步时先读两个指数差字、按字节对齐到本片首步），没有尾组半块；出口每组 lane 管两张卡、按片序 0 … 7 加</summary>

```diff
~ 「W = 4，M_r = 4（M = 16）；每 token 288 个 Gate/Up 任务 + 160 个 Down WG（40 个列块 × 4 片）；本卡 1280 列、Down WG 32 列；片 = 4 个整 K128 步 + 尾组半块」→「W = 8，M_r = 2（M = 16）；每 token 192 个 Gate/Up 任务 + 112 个 Down WG（14 个列块 × 8 片）；本卡 896 列、Down WG 64 列；片 = 3 个整 K128 步」
~ 「3.2 A 的序言 → for i = 0 … 9 → 收尾，K 四分之一 = 10 个 K128 步」→「3.2 A 的序言 → for i = 0 … 13 → 收尾，K 四分之一 = 14 个 K128 步」
~ 「4 张卡落地区」→「8 张卡落地区」
~ 「[1 − p, 4 个源卡]」→「[1 − p, 8 个源卡]」
~ 「两列 × 2 个 N16 块的 w2h：每块指数差字 + 4 条 16 B + 尾组半块 8 B」→「两列 × 4 个 N16 块的 w2h：每块两个指数差字 + 3 条 16 B」
~ 「整行 576 个 f32」→「整行 384 个 f32」
~ 「for 块 b = 0 … 1：for k = 0 … 4（[k ≤ 3] 整 K128 步：读 LDS 激活 → 等 W → 解码 → 4 条 MFMA；[k = 4] 尾组半块：2 条 MFMA）」→「for 块 b = 0 … 3：for k = 0 … 2（整 K128 步：读 LDS 激活 → 等 W → 解码 → 4 条 MFMA）」
~ 「这些列的 4 片都不是哨兵」→「这些列的 8 片都不是哨兵（每组 lane 收两张卡的片）」
~ 「按片序 0 … 3 f32 相加」→「按片序 0 … 7 f32 相加」
~ 「out[t − 本卡·M_r, z·1280 + 32j + 列]」→「out[t − 本卡·M_r, z·896 + 64j + 列]」
```

</details>

- **关键设计**：一次 launch 省掉 Gate/Up 与 Down 之间的边界：Down 的权重读（与先解码）压在各卡 Gate/Up 与 `mid` 交换下面；出口每卡收本卡列的 `W` 片、按片序（= 卡号序）f32 加，与两 kernel 的 TP 排法逐位相同。Pro DP `M_r` 1 / 2 对 TP 排法的两 kernel 快 5.6 / 1.3%，MTP DP `M_r` 1 / 2 对冻结基线（入口 + 两 kernel）1.45 / 1.52×。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **为什么一次 launch 能省**：Down 的权重读与 Gate/Up 的计算重叠（M 小时 Down WG 与 Gate/Up 同轮驻留，开头就把这片权重全部发出去）；Gate/Up 的收尾不必等整个 kernel 结束。代价：`mid` 走不缓存的落地区（写穿 + 系统级读）、多一次复位写，比 TP 路径多一跳卡间同步（卡 r 的 Down 要等卡 z 的 Gate/Up，出口再等各卡的片），各卡在 GPU 上对齐时这一跳露出来（约 0.5 µs，结构性）。
- **WG 256 线程、每 WG 一个任务**（Pro DP，对冻结基线即 TP 排法的两个 kernel，自测）：512 线程、每 WG 两个任务时寄存器 160 → 每 CU 1 个 WG，`M_r` 1 / 2 0.841 / 0.763×；压到 128 个寄存器溢出 172 B，0.703 / 0.687×；改成 256 线程、一个任务回到每 CU 3 个 WG（1.002 / 0.943×），加轮询合并（路由字与 `mid` 行的首轮读一起发）1.020 / 0.975×，Down WG 由 32 列改 64 列（每 token 每片的 Down WG 减半）1.062 / 1.014×。Flash 的 Down WG 仍 32 列：每 wave 两列 × 4 块的权重寄存器放不下（规则在 1.6 的常量表）。
- **AR 的结构调整**（Flash AR，同窗对冻结基线，每 WG 512 线程的旧版）：不先解码 M1 慢 7.5%、graph M1 慢 4%；先解码后 M1 慢 3%；`mid` 先轮询首字（休眠 4）再取整行：M2 快 2%（少与 Gate/Up 任务的权重读抢带宽）；先解码时先量化全部列再做 MFMA：M1 再快 1%；不先解码时两列分开等、到一列做一列：M8 快 2.6%、M16 快 3%（先解码的行用它反慢，所以只用于非首行）。两组独占卡的同窗：M1 +1.0 / +2.3%、M4 +2.5 / −0.5%、M8 −1.9 / −2.9%、M16 −3.9 / −4.0%、graph M1 −0.3 / −5.2%、M4 +2.1–2.6%（+ = 慢）。试过 Down 每 wave 管一列（近似：每 wave 活减半）无益，没做 512 线程的 Down。
- **先解码为什么只开 M1**：M 2–8 Down 轮询时 `mid` 多半已到，先解码只把等权重与解码串起来、不再与 MFMA 交错；寄存器 194 → 每 SIMD 2 个 wave，M1 的 448 个 WG 全驻留，不碍事。
- **逐位**：`mid` 仍按每卡 576 片一行一个 scale 量化（同 TP 路径的 Down，不用 1×128 组），每片 partial 读 w2h 的 16 B 布局；w2h 的指数差按整行的最大码取，解码值与 TP 路径只差 2 的幂，乘通道因子后相同（前提见 2.1 折叠）；MFMA 的 K 分组与 TP 路径的旧 8 B 布局不同，实测仍逐位相同（Flash M 1–16 × 4 组 × 普通 / 带屏蔽与补齐行，约 560 万个输出，0 个不同；对的是读 8 B TP 排法 w2 的两 kernel decode，冻结基线之前的旧测；换 K 分组本身不保证逐位，MTP 的 w1 改 16 B 就有位不同，见 2.1 折叠「8 B 布局与换布局后的逐位」）；MTP AR M6 与读同一份 16 B 权重的 TP 排法两 kernel decode 也逐位相同。
- **不会死锁**：Gate/Up 任务不等任何东西（AR）或只等各卡的推送者（DP：各卡编号最小的 WG，先推后等）；Down WG 等编号在前的 Gate/Up（各卡的）与同 (j, t) 的 `W` 片（编号相邻）。每个 XCD 都先派发完自己的 Gate/Up 才派发 Down，所以 Down 等的 `mid` 总会到；出口的 `W` 片落在相邻编号、同一组 XCD 上，最慢的 XCD 上下一个要派发的 WG，它等的同组 WG 编号不比它大、已经派发。片号若不在最快的一维，WG 不能全驻留时出口会互等成环（探针在 M16 实测超时）。
- **每种状态一套**：DP 与 AR 各一套、每个（路由宽, `I`）一套落地区 / 出口槽 / 奇偶字（2.3 折叠）：若 DP 与 AR 共用一套，两次 DP 调用之间夹奇数次 AR 调用时，DP 的奇偶落回上一次写过的那一套，Down 可能先读到上一次的旧路由（不超时、静默算错）。AR 的状态在建层时建、没有 SDMA 与首批集体分配，不跑 `prepare` 也能捕获。
- **没做的**：`mid` 推 bf16 或 1×128 组 FP8（Down 要按 576 片的 f32 行求 amax 才与 TP 排法逐位相同；1×128 组的探针版慢 1–5%）；出口改成「片在本卡加好、再拼列交换」（多一次卡内同步，更慢）；两 kernel 的 H 切（Gate/Up 推 `mid` → Down，慢 2–7%）。
- **11 条核对**：带宽与延迟受限（MFMA 占比 < 1%），针对 compute bound 大 tile 的各条不适用；Gate/Up 段受 3.2 A 的计算体约束（Pro 28 条 16 B 读全部先发 → 160 个寄存器、每 CU 3 个 WG），要更快得另写 Gate/Up 体。

</details>

#### C. stream（TP 排法）

- **用在哪**：TP 排法族 stream 档的 ②：Pro AR M 23–3584，标签 `a8w4_gateup_stream_bmB`，shared 并进时加 `_sh`（M ≤ 256 与 ≥ 833；257–832 折叠，3.6）；输出 f32 `mid`，再由 [3.3](#33-行量化) 量化。
- **输入 → 输出**：`xq` FP8 `[M, H]`、`xs`、排序表 → f32 `mid` `[M, TOPK, I]`（按排序行记的（token, 槽）写回）。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>块 32</td><td>Pro AR M 49–832（49–256 shared 并进，257–832 折叠）</td><td>5（寄存器）</td><td>86 → 5</td><td>8.1 KiB</td><td>32 行 × 64 个通道（gate、up 各 64），走完整个 K</td><td>4</td><td>1 → 5</td><td>1×4</td><td>一个 16 通道的 gate 块与同通道的 up 块（两条累加链）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（M 257–832，块 32 折叠） · 主路径</summary><pre>常量：块 32（有效 M16 块数 S ≤ 2），K = H = 7168 = 112 个 K64 步（56 个 K128 步）；激活环 2 组 × 每组 2 个 K64 步；权重提前 5 个 K64 步；一个 WG = 32 行 × 64 个通道
序言
  每个 wave 把整套小表写进 LDS
  读块头：总行数、本块 expert、各 M16 块的排序行号（每 lane 一个）→ 等 → 有效 M16 块数 S（S = 0 退出；每种 S 一份代码）
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  发读第 0、1 组激活 | 发读 W(0 … 4)（gate、up 交替；每 4 个 K128 步多一个指数差字）→ 等第 0 组 → 写进环的前一半 → b
for k = 0 … 111（K64 步；全展开，每步一个调度区）
  [k 偶] 发读第 k/2 + 2 组激活 | [k ≤ 106] 发读 W(k+5)
  → 从环读 A(k)：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B
  → [k 偶] 等这个 K128 步的 gate、up → 两个 key 各取一次小表
  → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这个 K128 步的第 2(k%2)、2(k%2)+1 条，两条链）
  → [k 奇] 等第 k/2 + 1 组 → 写进环的另一半（上一组读过的那半）→ b
收尾
  发读 xs（每个 M16 块一个 token）与本 wave 16 个通道的 gate / up 通道因子
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid（填充行写到缓冲外，丢弃）</pre></details><details><summary>完整流程 · Pro AR（M 49–256，块 32 并进 shared） · 主路径 + Ⓒ shared 并进</summary><pre>常量：块 32（有效 M16 块数 S ≤ 2），K = H = 7168 = 112 个 K64 步（56 个 K128 步）；激活环 2 组 × 每组 2 个 K64 步；权重提前 5 个 K64 步；一个 WG = 32 行 × 64 个通道
序言
  每个 wave 把整套小表写进 LDS
  读块头：总行数、本块 expert、各 M16 块的排序行号（每 lane 一个）→ 等 → 有效 M16 块数 S（S = 0 退出；每种 S 一份代码）
  → [本块 expert = E] 换 shared 的计算体：同一循环，权重读预排的 FP8（几个 shared 块时同 routed 非临时读，否则经 cache），不读指数差、不查表、不解码 ◀Ⓒ
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  发读第 0、1 组激活 | 发读 W(0 … 4)（gate、up 交替；每 4 个 K128 步多一个指数差字）→ 等第 0 组 → 写进环的前一半 → b
for k = 0 … 111（K64 步；全展开，每步一个调度区）
  [k 偶] 发读第 k/2 + 2 组激活 | [k ≤ 106] 发读 W(k+5)
  → 从环读 A(k)：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B
  → [k 偶] 等这个 K128 步的 gate、up → 两个 key 各取一次小表
  → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这个 K128 步的第 2(k%2)、2(k%2)+1 条，两条链）
  → [k 奇] 等第 k/2 + 1 组 → 写进环的另一半（上一组读过的那半）→ b
收尾
  发读 xs（每个 M16 块一个 token）与本 wave 16 个通道的 gate / up 通道因子
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid（填充行写到缓冲外，丢弃）</pre></details></td></tr>
<tr><td>块 16</td><td>Pro AR M 23–48（shared 并进）</td><td>7（寄存器，也受 LDS）</td><td>72 → 7（scratch 20 B）</td><td>8.1 KiB</td><td>16 行 × 64 个通道</td><td>4</td><td>1 → 7</td><td>1×4</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（M 23–48） · 主路径 + Ⓐ 块 16 + Ⓒ shared 并进</summary><pre>常量：块 16（有效 M16 块数 S ≤ 1），K = H = 7168 = 112 个 K64 步（56 个 K128 步）；激活环 2 组 × 每组 4 个 K64 步；权重提前 5 个 K64 步；一个 WG = 16 行 × 64 个通道 ◀Ⓐ
序言
  每个 wave 把整套小表写进 LDS
  读块头：总行数、本块 expert、各 M16 块的排序行号（每 lane 一个）→ 等 → 有效 M16 块数 S（S = 0 退出；每种 S 一份代码）
  → [本块 expert = E] 换 shared 的计算体：同一循环，权重读预排的 FP8（几个 shared 块时同 routed 非临时读，否则经 cache），不读指数差、不查表、不解码 ◀Ⓒ
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  发读第 0、1 组激活 | 发读 W(0 … 4)（gate、up 交替；每 4 个 K128 步多一个指数差字）→ 等第 0 组 → 写进环的前一半 → b
for k = 0 … 111（K64 步；全展开，每步一个调度区）
  [k % 4 = 0] 发读第 k/4 + 2 组激活 | [k ≤ 106] 发读 W(k+5) ◀Ⓐ
  → 从环读 A(k)：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B（每组 4 步、一次读覆盖 4 步） ◀Ⓐ
  → [k 偶] 等这个 K128 步的 gate、up → 两个 key 各取一次小表
  → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这个 K128 步的第 2(k%2)、2(k%2)+1 条，两条链）
  → [k % 4 = 3] 等第 k/4 + 1 组 → 写进环的另一半（上一组读过的那半）→ b ◀Ⓐ
收尾
  发读 xs（每个 M16 块一个 token）与本 wave 16 个通道的 gate / up 通道因子
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid（填充行写到缓冲外，丢弃）</pre></details></td></tr>
<tr><td>块 64</td><td>Pro AR M 833–3584（shared 并进）</td><td>4（寄存器，也受 LDS）</td><td>128 → 4（scratch 8 B）</td><td>16 KiB</td><td>64 行 × 64 个通道</td><td>4</td><td>1 → 4</td><td>1×4</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（M 833–3584） · 主路径 + Ⓑ 块 64 + Ⓒ shared 并进</summary><pre>常量：块 64（有效 M16 块数 S ≤ 4），K = H = 7168 = 112 个 K64 步（56 个 K128 步）；激活环 2 组 × 每组 2 个 K64 步；权重提前 5 个 K64 步；一个 WG = 64 行 × 64 个通道 ◀Ⓑ
序言
  不建小表（每个 K128 步现算） ◀Ⓑ
  读块头：总行数、本块 expert、各 M16 块的排序行号（每 lane 一个）→ 等 → 有效 M16 块数 S（S = 0 退出；每种 S 一份代码）
  → [本块 expert = E] 换 shared 的计算体：同一循环，权重读预排的 FP8（几个 shared 块时同 routed 非临时读，否则经 cache），不读指数差、不查表、不解码 ◀Ⓒ
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  发读第 0、1 组激活 | 发读 W(0 … 4)（gate、up 交替；每 4 个 K128 步多一个指数差字）→ 等第 0 组 → 写进环的前一半 → b
for k = 0 … 111（K64 步；全展开，每步一个调度区）
  [k 偶] 发读第 k/2 + 2 组激活 | [k ≤ 106] 发读 W(k+5)
  → 从环读 A(k)：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B
  → [k 偶] 等这个 K128 步的 gate、up → 两个 key 各现算一张小表 ◀Ⓑ
  → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这个 K128 步的第 2(k%2)、2(k%2)+1 条，两条链）
  [S = 4] 解码提前一步：第 k 步的 16 条 MFMA 用上一步解好的 W(k)，每条 MFMA 后插 3 条 VALU 解 W(k+1)；MFMA 按 M16 块在外排（每块的 A 用完即可释放） ◀Ⓑ
  → [k 奇] 等第 k/2 + 1 组 → 写进环的另一半（上一组读过的那半）→ b
收尾
  发读 xs（每个 M16 块一个 token）与本 wave 16 个通道的 gate / up 通道因子
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid（填充行写到缓冲外，丢弃）</pre></details></td></tr>
</tbody>
</table>

  - grid = (`I`/64, 排序块上界)：x 维 = 64 通道一组，y 维 = 排序块（按上界发、空块一进来就退出）。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Pro AR M23 / M48（块 16） | (6, 138) / (6, 288) | 828 / 1728 | 2.7 / 5.7 | 一轮 |
  | Pro AR M128（块 32） | (6, 396) | 2376 | 7.8 | 约 1.6 轮 |

- **数据放置**：权重直读寄存器、不经 LDS，提前 5 个 K64 步（偶数步发一个 K128 步的 gate 行、奇数步发同块的 up 行）；激活放 LDS 环（两组，每组 g 个 K64 步），全 WG 读一次经 LDS 共享；指数差字每 4 个 K128 步一个（gate、up 各一）；权重非临时读。
- **流水线**（下图是 Pro AR M512 的一个块 32）：

```text
常量：块 32（有效 M16 块数 S ≤ 2），K = H = 7168 = 112 个 K64 步（56 个 K128 步）；激活环 2 组 × 每组 2 个 K64 步；权重提前 5 个 K64 步；一个 WG = 32 行 × 64 个通道
序言
  每个 wave 把整套小表写进 LDS
  读块头：总行数、本块 expert、各 M16 块的排序行号（每 lane 一个）→ 等 → 有效 M16 块数 S（S = 0 退出；每种 S 一份代码）
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  发读第 0、1 组激活 | 发读 W(0 … 4)（gate、up 交替；每 4 个 K128 步多一个指数差字）→ 等第 0 组 → 写进环的前一半 → b
for k = 0 … 111（K64 步；全展开，每步一个调度区）
  [k 偶] 发读第 k/2 + 2 组激活 | [k ≤ 106] 发读 W(k+5)
  → 从环读 A(k)：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B
  → [k 偶] 等这个 K128 步的 gate、up → 两个 key 各取一次小表
  → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这个 K128 步的第 2(k%2)、2(k%2)+1 条，两条链）
  → [k 奇] 等第 k/2 + 1 组 → 写进环的另一半（上一组读过的那半）→ b
收尾
  发读 xs（每个 M16 块一个 token）与本 wave 16 个通道的 gate / up 通道因子
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid（填充行写到缓冲外，丢弃）
```

记号：`→` 必要先后；`|` 穿插；「等 X」= 用前等读到达；`b` = WG barrier；`A(k)` / `W(k)` = 第 `k` 个 K64 步的激活 / 权重读；`S` = 本块的有效 M16 块数；`[条件]` = 只在条件成立时做。lane `16q + t` 的两条链就是第 4q..4q+3 个通道的 gate、up（排序行 t），收尾不跨 lane 交换。

<details><summary>Ⓐ 块 16 · Pro AR M 23–48：每块一个 M16 块（S ≤ 1），激活环每组 4 个 K64 步、每 lane 一次 16 B 读覆盖 4 步</summary>

```diff
~ 「常量：块 32（有效 M16 块数 S ≤ 2）」→「常量：块 16（有效 M16 块数 S ≤ 1）」
~ 「激活环 2 组 × 每组 2 个 K64 步」→「激活环 2 组 × 每组 4 个 K64 步」
~ 「一个 WG = 32 行 × 64 个通道」→「一个 WG = 16 行 × 64 个通道」
~ 「[k 偶] 发读第 k/2 + 2 组激活」→「[k % 4 = 0] 发读第 k/4 + 2 组激活」
~ 「[k 奇] 等第 k/2 + 1 组」→「[k % 4 = 3] 等第 k/4 + 1 组」
~ 「读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B」→「读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B（每组 4 步、一次读覆盖 4 步）」
```

</details>

<details><summary>Ⓑ 块 64 · Pro AR M 833–3584：S ≤ 4；小表改现算（LDS 压到 16 KiB）；S = 4 时解码提前一步，MFMA 按 M16 块在外排</summary>

```diff
~ 「常量：块 32（有效 M16 块数 S ≤ 2）」→「常量：块 64（有效 M16 块数 S ≤ 4）」
~ 「一个 WG = 32 行 × 64 个通道」→「一个 WG = 64 行 × 64 个通道」
~ 「每个 wave 把整套小表写进 LDS」→「不建小表（每个 K128 步现算）」
~ 「两个 key 各取一次小表」→「两个 key 各现算一张小表」
  …
    → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这个 K128 步的第 2(k%2)、2(k%2)+1 条，两条链）
+   [S = 4] 解码提前一步：第 k 步的 16 条 MFMA 用上一步解好的 W(k)，每条 MFMA 后插 3 条 VALU 解 W(k+1)；MFMA 按 M16 块在外排（每块的 A 用完即可释放）
```

</details>

<details><summary>Ⓒ shared 并进 · Pro AR 的 M ≤ 256 与 ≥ 833（标签加 _sh，3.6 C）：块头读到 expert E 时换一份计算体，读预排好的 shared FP8 权重（每个 lane 的 16 B 就是解码后的操作数），不读指数差、不解码；shared 块按 XCD 取发射号</summary>

```diff
    读块头：总行数、本块 expert、各 M16 块的排序行号（每 lane 一个）→ 等 → 有效 M16 块数 S（S = 0 退出；每种 S 一份代码）
+   → [本块 expert = E] 换 shared 的计算体：同一循环，权重读预排的 FP8（几个 shared 块时同 routed 非临时读，否则经 cache），不读指数差、不查表、不解码
```

</details>

- **关键设计**：权重不经 LDS、每个 wave 直读且只读一遍，激活全 WG 读一次经 LDS 共享：这一档在 Flash 形状 R24 时是 prefill 的 0.97×；权重非临时读（读一次就不再用）：Gate/Up 快 10–24%。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **提前 5 步**：在编译产物上轮流跑 3–6 步（2 轮，7 个 stream case），5 是唯一没有一处慢 ≥ 1% 的取值；6 步多 0–6 个寄存器、掉一档占用的形状慢 1.9–4.6%；块 16 每次搬 4 步激活，提前量不能小于 4。up 行比 gate 晚一步发，up 的实际提前量只有 4 步：试过提前 6 步，同窗 30 例没有差别，块 32 多 6 个寄存器，保留 5 步。
- 激活读排在权重读前：读计数按发出顺序数，等激活时不必连带等后面的权重。
- **每组一次 b**（组末），同时保护两件事：组末写进环另一半的激活在下一组读之前落地；本组对环这一半的读在这一半被重写之前完成。
- 每个 K64 步自成一个调度区：读、写环与 b 都留在本步，编译器不能跨步挪动（单独的收益依据未记录）。
- 块 64 的激活每次搬两个 K64 步：一行 128 B 正好一条 cache line；只搬半条时请求堵在访存队列里、挡住后面的权重读。块 64 的小表改现算：LDS 恰好 16 KiB，每 CU 4 个 WG 而不是 3 个：0.88–0.97×；MFMA 按 M16 块在外排：按原顺序 130 个寄存器（每 SIMD 3 个 wave），改后 4 个 wave。
- **提前解码**（S = 4）：每步 16 条 MFMA 盖得住两行 36 条解码 VALU，VALU 与 MFMA 同发的比例 46% → 70%；S 少时解码 VALU 是瓶颈，各步自己解（提前解码多占 8 个寄存器）。
- 16 B 布局对 8 B 布局（同窗 3 轮，kernel 耗时）：15 例 0.99–1.01×；块 16 / 32 在 3.7–4.35 TB/s（峰值 70–82%），块 64 在 3.45 TB/s（65%）：读已接近可达，解码与取表省下的指令换不来时间。
- LDS：激活环按 [M16 块][行][64 B] 排，行内 16 B 块按行号异或换位（换位理由依据未记录）。
- 试过 Gate/Up 收尾直接量化（经 LDS 汇总整行最大值、直接写 FP8，省掉 ③），为凑齐整行一个 WG 要覆盖全部 `I`，寄存器 218–236 个、每 SIMD 2 个 wave，`H ≥ 4096` 时普通版 + 行量化快（0.8×），不用；w2h 族改用多 WG 合行最大的做法（3.2 D）。

</details>

#### D. stream（w2h 族）

- **用在哪**：w2h 族 stream 档的 ②，主循环同 3.2 C，收尾自己量化 `mid` 并送出（③ 并进 ②）：
  - DP（Flash `M_r` 5–1120、MTP 5–960、Pro 3–576）：按每卡 `I` 切片的 1×128 组量化，FP8 与组 scale 按紧凑行写穿进本卡的落地槽，每个 WG 写完给本块所在段计数加 1；`mid` 全收集的 SDMA 发包由本 kernel 的一个发包 WG 提交。标签 `a8w4_w2h_gateup_bm16_sh_q` / `_bm32_sh_q`；块 64 的批另带入口并进（推送 WG 推本卡行的其余行段）：`a8w4_w2h_gateup_bm64_sh_ag_q`。
  - AR（Flash 17 起、MTP 13 起，含每个子批）：按行量化（与 `row_quant_fp8` 逐位相同），FP8 与行 scale 按路由行写穿进各卡的落地区（数据即旗，不计段），标签 `a8w4_w2h_gateup_bmB_sh_q_ar`。
- **输入 → 输出**：`xq`（DP：本卡收件箱；块 64 时其余各卡的行开始只有首 1 KiB）、`xs`、排序表 → 落地槽 `[紧凑行, 行距]` 的 FP8 与组 scale（DP）或各卡落地区 `[路由行, I + 16]` 的 FP8 与行 scale（AR）；shared 恒并进（expert `E` 的块）。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>DP 块 32</td><td>Flash <code>M_r</code> 17–400、MTP 43–213、Pro 33–200</td><td>5（寄存器）</td><td>86 → 5</td><td>8.1 KiB</td><td>计算 WG：32 行 × 64 个通道，走完整个 K；发包 WG：<code>W</code> − 1 条 SDMA 队列 × 全部段</td><td>4</td><td>1 → 5</td><td>计算 WG 1×4；发包 WG 不按输出切</td><td>计算 WG：一个 16 通道的 gate 块与 up 块；发包 WG：wave w 管队列 w、w + 4、…</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash DP（M_r 17–400） · 主路径</summary><pre>常量：Flash DP 块 32（S ≤ 2），K = 5120 = 80 个 K64 步；一块 = 9 个计算 WG（通道组 n = 0 … 8，每个 64 通道；组对 k = 通道组 2k、2k+1，通道组 8 是尾组）；落地行距 624 B；段 = 32 个排序块；3 条 SDMA 队列
发包 WG（前置行里的一个 WG）
  e = epoch + 1；wave w（w = 0 … 2）管到卡 rank + 1 + w 的队列：有界等待队列空闲
  → for 段 c = 0 … 段数 − 1：写 [POLL 段计数 = 9 × 段内块数（非末段每 256 × 16 个引擎周期轮询一次）→ COPY 本卡槽里这段的紧凑行 → 对端槽 → FENCE 对端段旗 = e]
  → 提交 → b → 线程 0 存回 e；退出
计算 WG（排序块 b、通道组 n）
  系统级发读组对 ⌊n/2⌋ 的到达计数（本代起点）
  序言同 3.2 C → for k = 0 … 79（K64 步，循环体同 3.2 C）
  收尾：不写 f32 → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → [n ≤ 7] wave s 对 M16 块 s 的 16 行原子 max 进组对 ⌊n/2⌋ 的本代半区 → 等写完 → b
     → wave 0 到达一次（2k 加 15、2k+1 加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读组最大
  → 组 scale = 组 amax / 240（0 取 1）、商同 row_quant_fp8 → FP8 与组 scale（行内字节 I + 4·⌊n/2⌋）按紧凑行写穿进本卡落地槽
  → [n 偶] 清下一代的半区 → 等写落地 → b → 本块所在段的计数 + 1</pre></details><details><summary>完整流程 · MTP DP（M_r 43–213） · 主路径</summary><pre>常量：Flash DP 块 32（S ≤ 2），K = 5120 = 80 个 K64 步；一块 = 9 个计算 WG（通道组 n = 0 … 8，每个 64 通道；组对 k = 通道组 2k、2k+1，通道组 8 是尾组）；落地行距 624 B；段 = 32 个排序块；3 条 SDMA 队列
发包 WG（前置行里的一个 WG）
  e = epoch + 1；wave w（w = 0 … 2）管到卡 rank + 1 + w 的队列：有界等待队列空闲
  → for 段 c = 0 … 段数 − 1：写 [POLL 段计数 = 9 × 段内块数（非末段每 256 × 16 个引擎周期轮询一次）→ COPY 本卡槽里这段的紧凑行 → 对端槽 → FENCE 对端段旗 = e]
  → 提交 → b → 线程 0 存回 e；退出
计算 WG（排序块 b、通道组 n）
  系统级发读组对 ⌊n/2⌋ 的到达计数（本代起点）
  序言同 3.2 C → for k = 0 … 79（K64 步，循环体同 3.2 C）
  收尾：不写 f32 → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → [n ≤ 7] wave s 对 M16 块 s 的 16 行原子 max 进组对 ⌊n/2⌋ 的本代半区 → 等写完 → b
     → wave 0 到达一次（2k 加 15、2k+1 加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读组最大
  → 组 scale = 组 amax / 240（0 取 1）、商同 row_quant_fp8 → FP8 与组 scale（行内字节 I + 4·⌊n/2⌋）按紧凑行写穿进本卡落地槽
  → [n 偶] 清下一代的半区 → 等写落地 → b → 本块所在段的计数 + 1</pre></details><details><summary>完整流程 · Pro DP（M_r 33–200） · 主路径 + Ⓔ 常量 + Ⓕ Pro 的块 16 / 32</summary><pre>常量：Pro DP 块 32（S ≤ 2），K = 7168 = 112 个 K64 步；一块 = 6 个计算 WG（通道组 n = 0 … 5，每个 64 通道；组对 k = 通道组 2k、2k+1，没有尾组）；落地行距 400 B；段 = 32 个排序块；7 条 SDMA 队列 ◀ⒺⒻ
发包 WG（前置行里的一个 WG）
  e = epoch + 1；wave w（w = 0 … 3）管到卡 rank + 1 + w、rank + 5 + w 的队列（wave 3 只管 1 条）：有界等待队列空闲 ◀Ⓔ
  → for 段 c = 0 … 段数 − 1：写 [POLL 段计数 = 6 × 段内块数（非末段每 256 × 16 个引擎周期轮询一次）→ COPY 本卡槽里这段的紧凑行 → 对端槽 → FENCE 对端段旗 = e] ◀Ⓕ
  → 提交 → b → 线程 0 存回 e；退出
计算 WG（排序块 b、通道组 n）
  系统级发读组对 ⌊n/2⌋ 的到达计数（本代起点）
  序言同 3.2 C → for k = 0 … 111（K64 步，循环体同 3.2 C） ◀Ⓔ
  收尾：不写 f32 → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → wave s 对 M16 块 s 的 16 行原子 max 进组对 ⌊n/2⌋ 的本代半区 → 等写完 → b ◀Ⓕ
     → wave 0 到达一次（2k 加 15、2k+1 加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读组最大
  → 组 scale = 组 amax / 240（0 取 1）、商同 row_quant_fp8 → FP8 与组 scale（行内字节 I + 4·⌊n/2⌋）按紧凑行写穿进本卡落地槽
  → [n 偶] 清下一代的半区 → 等写落地 → b → 本块所在段的计数 + 1</pre></details></td></tr>
<tr><td>DP 块 16</td><td>Flash <code>M_r</code> 5–16、MTP 5–42、Pro 3–32</td><td>6（寄存器）</td><td>76 → 6</td><td>8.1 KiB</td><td>计算 WG：16 行 × 64 个通道</td><td>4</td><td>1 → 6</td><td>同上</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP（块 16） · 主路径 + Ⓐ 块 16</summary><pre>常量：Flash DP 块 16（S ≤ 1），K = 5120 = 80 个 K64 步；一块 = 9 个计算 WG（通道组 n = 0 … 8，每个 64 通道；组对 k = 通道组 2k、2k+1，通道组 8 是尾组）；落地行距 624 B；段 = 32 个排序块；3 条 SDMA 队列 ◀Ⓐ
发包 WG（前置行里的一个 WG）
  e = epoch + 1；wave w（w = 0 … 2）管到卡 rank + 1 + w 的队列：有界等待队列空闲
  → for 段 c = 0 … 段数 − 1：写 [POLL 段计数 = 9 × 段内块数（非末段每 256 × 16 个引擎周期轮询一次）→ COPY 本卡槽里这段的紧凑行 → 对端槽 → FENCE 对端段旗 = e]
  → 提交 → b → 线程 0 存回 e；退出
计算 WG（排序块 b、通道组 n）
  系统级发读组对 ⌊n/2⌋ 的到达计数（本代起点）
  序言同 3.2 C → for k = 0 … 79（K64 步，循环体同 3.2 C）
  收尾：不写 f32 → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → [n ≤ 7] wave s 对 M16 块 s 的 16 行原子 max 进组对 ⌊n/2⌋ 的本代半区 → 等写完 → b
     → wave 0 到达一次（2k 加 15、2k+1 加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读组最大
  → 组 scale = 组 amax / 240（0 取 1）、商同 row_quant_fp8 → FP8 与组 scale（行内字节 I + 4·⌊n/2⌋）按紧凑行写穿进本卡落地槽
  → [n 偶] 清下一代的半区 → 等写落地 → b → 本块所在段的计数 + 1</pre></details><details><summary>完整流程 · Pro DP（M_r 3–32） · 主路径 + Ⓐ 块 16 + Ⓔ 常量 + Ⓕ Pro 的块 16 / 32</summary><pre>常量：Pro DP 块 16（S ≤ 1），K = 7168 = 112 个 K64 步；一块 = 6 个计算 WG（通道组 n = 0 … 5，每个 64 通道；组对 k = 通道组 2k、2k+1，没有尾组）；落地行距 400 B；段 = 32 个排序块；7 条 SDMA 队列 ◀ⒶⒺⒻ
发包 WG（前置行里的一个 WG）
  e = epoch + 1；wave w（w = 0 … 3）管到卡 rank + 1 + w、rank + 5 + w 的队列（wave 3 只管 1 条）：有界等待队列空闲 ◀Ⓔ
  → for 段 c = 0 … 段数 − 1：写 [POLL 段计数 = 6 × 段内块数（非末段每 256 × 16 个引擎周期轮询一次）→ COPY 本卡槽里这段的紧凑行 → 对端槽 → FENCE 对端段旗 = e] ◀Ⓕ
  → 提交 → b → 线程 0 存回 e；退出
计算 WG（排序块 b、通道组 n）
  系统级发读组对 ⌊n/2⌋ 的到达计数（本代起点）
  序言同 3.2 C → for k = 0 … 111（K64 步，循环体同 3.2 C） ◀Ⓔ
  收尾：不写 f32 → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → wave s 对 M16 块 s 的 16 行原子 max 进组对 ⌊n/2⌋ 的本代半区 → 等写完 → b ◀Ⓕ
     → wave 0 到达一次（2k 加 15、2k+1 加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读组最大
  → 组 scale = 组 amax / 240（0 取 1）、商同 row_quant_fp8 → FP8 与组 scale（行内字节 I + 4·⌊n/2⌋）按紧凑行写穿进本卡落地槽
  → [n 偶] 清下一代的半区 → 等写落地 → b → 本块所在段的计数 + 1</pre></details></td></tr>
<tr><td>DP 块 64 + 入口并进，4 wave</td><td>Flash <code>M_r</code> 401–1120、MTP 214–960（<code>I</code> 带尾组）</td><td>4（寄存器，也受 LDS）</td><td>128 → 4（scratch 24 B）</td><td>16 KiB</td><td>计算 WG：64 行 × 64 个通道；推送 WG：本卡 <code>M_r</code> 行的 1/8</td><td>4</td><td>1 → 4</td><td>同上</td><td>计算 WG 同上；推送 WG 的 wave i 管本 WG 那些行里的第 i、i+4、… 行</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP（块 64） · 主路径 + Ⓑ 块 64 + Ⓒ 入口并进</summary><pre>常量：Flash DP 块 64（S ≤ 4），K = 5120 = 80 个 K64 步；一块 = 9 个计算 WG（通道组 n = 0 … 8，每个 64 通道；组对 k = 通道组 2k、2k+1，通道组 8 是尾组）；落地行距 624 B；段 = 32 个排序块；3 条 SDMA 队列 ◀Ⓑ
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
  序言同 3.2 C，另系统级读第 1 个行段的旗（lane = 来源卡 × 8 + 推送 WG） ◀Ⓒ
  → for k = 0 … 79（K64 步，循环体同 3.2 C 叠 Ⓑ：小表现算，S = 4 时解码提前一步；激活都用系统级读） ◀Ⓒ
    [k 是行段 c ≥ 1 的首步] 预读的第 c 个行段旗没齐就有界等待 → [c ≤ 3] 预读第 c+1 个行段旗 ◀Ⓒ
  收尾：不写 f32 → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → [n ≤ 7] wave s 对 M16 块 s 的 16 行原子 max 进组对 ⌊n/2⌋ 的本代半区 → 等写完 → b
     → wave 0 到达一次（2k 加 15、2k+1 加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读组最大
  → 组 scale = 组 amax / 240（0 取 1）、商同 row_quant_fp8 → FP8 与组 scale（行内字节 I + 4·⌊n/2⌋）按紧凑行写穿进本卡落地槽
  → [n 偶] 清下一代的半区 → 等写落地 → b → 本块所在段的计数 + 1</pre></details></td></tr>
<tr><td>DP 块 64 + 入口并进，8 wave</td><td>Pro <code>M_r</code> 201–576（<code>I</code> 无尾组）</td><td>2（寄存器）</td><td>123 → 4（scratch 20 B）</td><td>16 KiB</td><td>计算 WG：64 行 × 一个 1×128 组（gate、up 各 128）</td><td>8</td><td>2 → 4</td><td>1×8</td><td>计算 WG：一个 16 通道的 gate 块与 up 块</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro DP（M_r 201–576） · 主路径 + Ⓑ 块 64 + Ⓒ 入口并进 + Ⓓ 8 wave 块 64 + Ⓔ 常量</summary><pre>常量：Pro DP 块 64（S ≤ 4），K = 7168 = 112 个 K64 步；一块 = 3 个计算 WG（组 n = 0 … 2，每个一个 1×128 组 = 128 个通道，8 个 wave）；落地行距 400 B；段 = 32 个排序块；7 条 SDMA 队列 ◀ⒷⒹⒺ
推送 WG（前置行里编号最小的 8 个） ◀Ⓒ
  读本次 epoch（入口存回的）与各卡收件箱、旗的地址 ◀Ⓒ
  → for 行段 c = 1 … 6：本 WG 管的本卡行（每 wave 每轮 2 行）读本卡收件箱的第 c 个行段 → 等 → 写穿其余 7 张卡收件箱的同一位置 ◀ⒸⒹ
    → 等写落地 → b → 线程 0 在其余 7 张卡置行段旗 S[c][本卡][本 WG] = epoch；推完退出 ◀ⒸⒹ
发包 WG（前置行里的一个 WG）
  e = epoch + 1；wave w（w = 0 … 3）管到卡 rank + 1 + w、rank + 5 + w 的队列（wave 3 只管 1 条）：有界等待队列空闲 ◀Ⓔ
  → for 段 c = 0 … 段数 − 1：写 [POLL 段计数 = 3 × 段内块数（非末段每 256 × 16 个引擎周期轮询一次）→ COPY 本卡槽里这段的紧凑行 → 对端槽 → FENCE 对端段旗 = e] ◀Ⓓ
  → 提交 → b → 线程 0 存回 e；退出
计算 WG（排序块 b、通道组 n）
  序言同 3.2 C，另系统级读第 1 个行段的旗（lane = 来源卡 × 8 + 推送 WG） ◀Ⓒ
  → for k = 0 … 111（K64 步，循环体同 3.2 C 叠 Ⓑ：小表现算，S = 4 时解码提前一步；激活都用系统级读） ◀ⒸⒺ
    [k 是行段 c ≥ 1 的首步] 预读的第 c 个行段旗没齐就有界等待 → [c ≤ 5] 预读第 c+1 个行段旗 ◀ⒸⒹ
  收尾：不写 f32 → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 128 个通道的组最大 → b ◀Ⓓ
  → 组 scale = 组 amax / 240（0 取 1）、商同 row_quant_fp8 → FP8 与组 scale（行内字节 I + 4·n）按紧凑行写穿进本卡落地槽 ◀Ⓓ
  → 等写落地 → b → 本块所在段的计数 + 1 ◀Ⓓ</pre></details></td></tr>
<tr><td>AR 块 16 / 32 / 64</td><td>Flash 17–64 / 65–832 / 833–2816；MTP 13–42 / 43–554 / 555–4096</td><td>6 / 5 / 4（寄存器；块 64 也受 LDS）</td><td>76 → 6 / 88 → 5 / 128 → 4（块 64 scratch 12 B）</td><td>8.1 / 8.1 / 16 KiB</td><td>16 / 32 / 64 行 × 64 个通道</td><td>4</td><td>1 → 6 / 5 / 4</td><td>1×4</td><td>同 3.2 C</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP AR（块 32） · 主路径 + Ⓖ AR</summary><pre>常量：Flash AR 块 32（S ≤ 2），K = 5120 = 80 个 K64 步；一块 = 9 个计算 WG（通道组 n = 0 … 8，每个 64 通道）；落地行 592 B（576 B FP8 + 16 B 行 scale）；4 张卡的落地区 ◀Ⓖ
计算 WG（排序块 b、通道组 n）
  系统级发读本块的到达计数（本代起点） ◀Ⓖ
  序言同 3.2 C → for k = 0 … 79（K64 步，循环体同 3.2 C）
  收尾：不写 f32 → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → wave s 对 M16 块 s 的 16 行原子 max 进本块的本代半区 → 等写完 → b ◀Ⓖ
     → wave 0 到达一次（通道组 0 加 8、其余加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读整行最大 ◀Ⓖ
  → 行 scale = amax / 240（0 取 1）、商同 row_quant_fp8 → [n = 0] wave 0 每行一个 lane 把行 scale 写成 16 B ◀Ⓖ
  → FP8 经 LDS 拼成每行 64 B（本 WG 的 64 个通道）→ 写穿进本卡与其余 3 张卡落地区的 [奇偶, 本卡片, 路由行] ◀Ⓖ
  → [n = 0] 清下一代的半区 ◀Ⓖ</pre></details><details><summary>完整流程 · Flash / MTP AR（块 16） · 主路径 + Ⓐ 块 16 + Ⓖ AR</summary><pre>常量：Flash AR 块 16（S ≤ 1），K = 5120 = 80 个 K64 步；一块 = 9 个计算 WG（通道组 n = 0 … 8，每个 64 通道）；落地行 592 B（576 B FP8 + 16 B 行 scale）；4 张卡的落地区 ◀ⒶⒼ
计算 WG（排序块 b、通道组 n）
  系统级发读本块的到达计数（本代起点） ◀Ⓖ
  序言同 3.2 C → for k = 0 … 79（K64 步，循环体同 3.2 C）
  收尾：不写 f32 → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → wave s 对 M16 块 s 的 16 行原子 max 进本块的本代半区 → 等写完 → b ◀Ⓖ
     → wave 0 到达一次（通道组 0 加 8、其余加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读整行最大 ◀Ⓖ
  → 行 scale = amax / 240（0 取 1）、商同 row_quant_fp8 → [n = 0] wave 0 每行一个 lane 把行 scale 写成 16 B ◀Ⓖ
  → FP8 经 LDS 拼成每行 64 B（本 WG 的 64 个通道）→ 写穿进本卡与其余 3 张卡落地区的 [奇偶, 本卡片, 路由行] ◀Ⓖ
  → [n = 0] 清下一代的半区 ◀Ⓖ</pre></details><details><summary>完整流程 · Flash / MTP AR（块 64） · 主路径 + Ⓑ 块 64 + Ⓖ AR</summary><pre>常量：Flash AR 块 64（S ≤ 4），K = 5120 = 80 个 K64 步；一块 = 9 个计算 WG（通道组 n = 0 … 8，每个 64 通道）；落地行 592 B（576 B FP8 + 16 B 行 scale）；4 张卡的落地区 ◀ⒷⒼ
计算 WG（排序块 b、通道组 n）
  系统级发读本块的到达计数（本代起点） ◀Ⓖ
  序言同 3.2 C → for k = 0 … 79（K64 步，循环体同 3.2 C 叠 Ⓑ：小表现算，S = 4 时解码提前一步） ◀Ⓑ
  收尾：不写 f32 → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → wave s 对 M16 块 s 的 16 行原子 max 进本块的本代半区 → 等写完 → b ◀Ⓖ
     → wave 0 到达一次（通道组 0 加 8、其余加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读整行最大 ◀Ⓖ
  → 行 scale = amax / 240（0 取 1）、商同 row_quant_fp8 → [n = 0] wave 0 每行一个 lane 把行 scale 写成 16 B ◀Ⓖ
  → FP8 经 LDS 拼成每行 64 B（本 WG 的 64 个通道）→ 写穿进本卡与其余 3 张卡落地区的 [奇偶, 本卡片, 路由行] ◀Ⓖ
  → [n = 0] 清下一代的半区 ◀Ⓖ</pre></details></td></tr>
</tbody>
</table>

  - grid = (`I`/64, 排序块上界 + 前置行)：计算 WG 同 3.2 C（Pro 块 64：(`I`/128, …)，每个 WG 一个 1×128 组）；DP 的前置行里按行数 WG 号，小于推送 WG 数（块 64 时 8 个，否则 0）的是推送 WG，等于它的是发包 WG，其余直接退出；AR 没有前置行。块 32 / 64 的 routed 块在 `M` > 256 时（MTP AR 86 起）按 XCD 4 块一组发射，grid 的 routed 块补到 8 × 4 块的整轮（补的块是空块）。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Flash DP `M_r` 256（块 32，M 1024；XCD 分组） | (9, 608 + 1) | 5481 | 18.0 | 约 3.6 轮 |
  | Pro DP `M_r` 8（块 16，M 64） | (6, 388 + 1) | 2334 | 7.7 | 约 1.3 轮 |
  | Pro DP `M_r` 256（块 64 + 入口并进，M 2048） | (3, 608 + 3) | 1833 | 6.0 | 约 3.0 轮 |

  - 每块的 WG：`I` 带尾组（Flash、MTP）时 `I`/64 = 9 个 4 wave 的 WG，WG 2k、2k+1 合 1×128 组 k，WG 8 是 64 宽的尾组、只用本 WG 的行最大；没有尾组（Pro）时块 16 / 32 同样两两成对（6 个），块 64 每个 1×128 组一个 8 wave 的 WG（3 个），组最大在 WG 内合。
- **数据放置**：同 3.2 C；收尾量化时激活环已空，借它经 LDS 合本 WG 的行（组）最大、AR 另拼每行 64 B 的 FP8；同块各 WG 的行（组）最大经层私有的同步区原子合并（每块 160 字：到达计数 + 两个半区）；落地槽与段计数、落地区在工作区（2.3）。
- **流水线**（下图是 Flash DP `M_r` 256 的一个块 32）：

```text
常量：Flash DP 块 32（S ≤ 2），K = 5120 = 80 个 K64 步；一块 = 9 个计算 WG（通道组 n = 0 … 8，每个 64 通道；组对 k = 通道组 2k、2k+1，通道组 8 是尾组）；落地行距 624 B；段 = 32 个排序块；3 条 SDMA 队列
发包 WG（前置行里的一个 WG）
  e = epoch + 1；wave w（w = 0 … 2）管到卡 rank + 1 + w 的队列：有界等待队列空闲
  → for 段 c = 0 … 段数 − 1：写 [POLL 段计数 = 9 × 段内块数（非末段每 256 × 16 个引擎周期轮询一次）→ COPY 本卡槽里这段的紧凑行 → 对端槽 → FENCE 对端段旗 = e]
  → 提交 → b → 线程 0 存回 e；退出
计算 WG（排序块 b、通道组 n）
  系统级发读组对 ⌊n/2⌋ 的到达计数（本代起点）
  序言同 3.2 C → for k = 0 … 79（K64 步，循环体同 3.2 C）
  收尾：不写 f32 → 每行在本 wave 16 个通道上的行最大（maxnum 编码，lane t、t^16、t^32、t^48 交换）
  → b → 经 LDS 合成本 WG 64 个通道的
  → [n ≤ 7] wave s 对 M16 块 s 的 16 行原子 max 进组对 ⌊n/2⌋ 的本代半区 → 等写完 → b
     → wave 0 到达一次（2k 加 15、2k+1 加 1，一代 16）→ wave 0 有界等待计数到本代起点 + 16 → b → 读组最大
  → 组 scale = 组 amax / 240（0 取 1）、商同 row_quant_fp8 → FP8 与组 scale（行内字节 I + 4·⌊n/2⌋）按紧凑行写穿进本卡落地槽
  → [n 偶] 清下一代的半区 → 等写落地 → b → 本块所在段的计数 + 1
```

记号：`→` 必要先后；`|` 穿插；「等 X」= 用前等 X 到达；`b` = WG barrier；`e` = 本次 epoch；POLL / COPY / FENCE = SDMA 包：轮询到期望值 / 拷贝 / 写旗；`[条件]` = 只在条件成立时做。

<details><summary>Ⓐ 块 16 · 每块一个 M16 块：激活环每组 4 个 K64 步（同 3.2 C Ⓐ）；每块的 WG 与段计数不变</summary>

```diff
~ 「块 32（S ≤ 2）」→「块 16（S ≤ 1）」
```

</details>

<details><summary>Ⓑ 块 64 · 每块至多 4 个 M16 块：小表现算、S = 4 时解码提前一步（同 3.2 C Ⓑ）</summary>

```diff
~ 「块 32（S ≤ 2）」→「块 64（S ≤ 4）」
~ 「（K64 步，循环体同 3.2 C）」→「（K64 步，循环体同 3.2 C 叠 Ⓑ：小表现算，S = 4 时解码提前一步）」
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
-   序言同 3.2 C → for k = 0 … 79（K64 步，循环体同 3.2 C 叠 Ⓑ：小表现算，S = 4 时解码提前一步）
+   序言同 3.2 C，另系统级读第 1 个行段的旗（lane = 来源卡 × 8 + 推送 WG）
+   → for k = 0 … 79（K64 步，循环体同 3.2 C 叠 Ⓑ：小表现算，S = 4 时解码提前一步；激活都用系统级读）
+     [k 是行段 c ≥ 1 的首步] 预读的第 c 个行段旗没齐就有界等待 → [c ≤ 3] 预读第 c+1 个行段旗
```

</details>

<details><summary>Ⓓ 8 wave 块 64 · Pro 的块 64（I 无尾组）：一个 WG 管一个 1×128 组（8 个 wave 各管 16 个 gate + 16 个 up 通道），组最大在 WG 内经 LDS 合，不跨 WG 同步；每块 3 个 WG，段计数按它数；推送 WG 推 6 个行段给 7 张卡</summary>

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

<details><summary>Ⓔ 常量 · Pro（8 卡）：K = 7168 = 112 个 K64 步；7 条 SDMA 队列（发包 WG 的 wave 0–2 各 2 条、wave 3 1 条）；落地行距 400 B</summary>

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

<details><summary>Ⓖ AR · Flash 与 MTP 的 AR stream 档（标签加 _ar）：没有前置行、不发包、不计段；按行量化（同块全部 9 个 WG 经同步区合每行的最大），行 scale 由 WG 0 写成 16 B，FP8 经 LDS 拼成每行 64 B，写穿进本卡与其余 3 张卡落地区的 [本次奇偶, 本卡片, 路由行]（数据即旗）</summary>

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

- **关键设计**：收尾自己量化，`mid` 不写 f32、不发 ③：省掉每 token 7 行 f32 的写出与读回（功耗墙下的能量），能量 `M_r` 128 / 256 / 512 0.986 / 0.972 / 0.980×；把发包并进来省掉一次 launch：Flash DP `M_r` 8–256 快 1.4–5.6%；块 64 的批把入口的行汇集挑进来（Ⓒ）：行边算边到，入口里整行传输的时间只剩首个行段，整层快 2.3–3.9%。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **一行分在几个 WG 里**：一行的 576 列（Flash）分在同块 9 个 WG 里：各 WG 先把本组的行（组）最大原子 max 进同步区，等同块的成员都到再量化自己的列；没有选「最后到的 WG 读回整块再量化」：那要写 f32，省不掉写。DP 按组只要组对两个 WG 同步、尾组 WG 不同步：逐 kernel 对按行的版本 0.982–1.000×。
- **行最大的语义**同 `row_quant_fp8` 的 maxnum 链（NaN 输给任何数，全 NaN 才是 NaN）：每 lane 先对自己的 4 个值做 maxnum，再编码成无符号字（全 NaN 为 0，否则 |x| 的位模式 + 1），lane 间、wave 间与原子都按无符号 max 合并（与顺序无关）。直接比 |x| 位模式（NaN 压过 inf）在含 NaN 的行上与 ③ 不同，用例的 3e38 行就是这样抓到的。
- **同步区**：每块 160 字，跨调用沿用（层里第一次用时清零、按倍数增长且旧的保留：捕获的 graph 记住的是地址）；到达计数独占一个 128 B 行，之后是两个 64 字的行最大半区。每代 G 个 WG 各到达一次、一代正好加 16，主循环前读到的计数 & ~15 就是本代起点，第 4 位是本代用的半区，首个 WG 在收尾最后清下一代的半区。所以不需要离开计数，也不需要最后一个 WG 清零。试过每个 wave 各到达、各离开（每块 9·S + 36 次系统级原子，计数字按块连续存放）：Gate/Up 慢 1.32–1.62×（同一行上的原子与轮询排队）；现在的做法只多 3–7 µs。原子用设备级 max（实测越过 L2、在内存侧执行）；系统级 max 会被展开成 CAS 循环，不用。
- **前进性**：WG 只等同块的其它 WG，它们发射号相邻（XCD 分组时同一 XCD 上相邻），按发射号派发，最早未完成的块的成员都已上 CU，不会互等。
- **块 64 带尾组用 4 wave、组对合并**（Flash、MTP）：8 wave 一个 1×128 组的版本在有尾组时尾组 WG 要算两份（每块 40 对 36 wave，+11%），Flash Gate/Up 慢 4%（`M_r` 401 440 对 423 µs）；4 wave 版 `M_r` 401 / 512 / 864 / 1024 / 1120 整层快 0.7 / 0.6 / 1.2 / 0.9 / 1.2%。Pro 无尾组用 8 wave 版：组最大在 WG 内合，Gate/Up 774 → 720 µs（`M_r` 512：组对自旋 9–10% + x 段自旋 17.6% → 1%），整层 `M_r` 256 / 512 快约 3%。
- **发包并进与轮询间隔**：发包 WG 的 SDMA POLL 会拖慢同时在跑的计算 WG 的权重流，非末段的轮询间隔因此放到 256 × 16 个引擎周期（3.5 E 折叠）；Pro 对单独一次 launch 的发包，`M_r` 4 / 8 / 16 快 3.3 / 2 / 1.5%。
- **入口并进（Ⓒ）**：入口里本卡行的远端写独占一截时间（Flash `M_r` 704：整行 96 µs，不传行 42），挑进 Gate/Up 就与 GEMM 重叠。推得越猛越慢（`M_r` 704）：16 个推送 WG、每 wave 12 / 8 / 4 行在途 0.997 / 0.989 / 0.974–0.980×，8 个、每 wave 2 行 0.961–0.966×；4 个 WG 追不上计算（1.013×）：远端写挤占同 CU 上计算 WG 的访存。入口先发几个行段：0 个比 1 个慢约 0.6%，2 / 3 个更慢。激活用系统级读（远端写进来的行不能在 L2 里留旧值），与普通读同窗无差别。块 32 不开：`M_r` 256 0.974–0.977×、128 0.986–0.991×，小批慢 0.8–1.4%。
- **AR 的落地**：行 scale 由 WG 0 的 wave 0 每行一个 lane 写成 16 B（后 12 B 为 0），FP8 经 LDS 拼成每行 64 B 再写：一次写本卡与 3 张对端卡，不发旗、不计段；按 Spec 推广到 8 卡不改 Flash 配置上编出的 ISA。
- 编译：块 64 + 入口并进 Flash / MTP 128 个 VGPR（scratch 24 B），Pro 8 wave 版 123 个（scratch 20 B）；AR 块 64 128 个（scratch 12 B）；全表见第 4 节。

</details>

#### E. prefill 4 wave 版

- **用在哪**：TP 排法族 prefill 档的 ②：Pro AR M 3585–16383（路由数 `M·TOPK` 低于持久化门槛 98304；之上换 [F](#f-prefill-持久化乒乓版)），标签 `a8w4_gateup_prefill_bm64_bn128_tk128`。
- **输入 → 输出**：`xq` FP8 `[M, H]`、`xs`、64 行一块的排序行 → bf16 `mid` `[M, TOPK, I]`。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>4 wave 版</td><td>Pro AR M 3585–16383</td><td>4（寄存器，也受 LDS）</td><td>128（钉住）→ 4</td><td>16 KiB</td><td>64 行 × 128 个通道（64 gate + 64 up），K 每步 128，只算有效行</td><td>4</td><td>1 → 4</td><td>1×4</td><td>64 行 × (16 gate + 16 up)，gate、up 各一条累加链</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（M 3585–16383） · 主路径</summary><pre>常量：K = H = 7168 = 56 个 K-tile（每个 128 个 K）；一个 K-tile 32 条 MFMA（前半第 1–16 条、后半第 17–32 条）；一个 WG = 64 行 × 64 个通道
序言
  读总行数（本块越界就整块退出）| 读本块 expert id
  本块 64 个排序行号 → LDS → b
  各线程取输出行号（收尾用）与激活行号；按第 16 / 32 / 48 行是否填充定有效行数 16 / 32 / 48 / 64
    → b（这块 LDS 让给激活缓冲）
  发读 A(0)、W(0) → 等齐
  → 发读 W(1)（W 槽 1）→ A(0) 写入 LDS 缓冲 0
  → 解码 W(0) 前半 → b
for k = 0 … 55（W 槽、LDS 缓冲按 k % 2 轮换）
  发读 A(k+1)（发在阶段最前、用调度栅栏隔开）
  前半：从 LDS 读 A(k,0) → 交错：MFMA(k,0) | 解码 W(k,1) | 从 LDS 读 A(k,1)（第 2 / 4 / 6 / 8 条 MFMA 后各读一条）
  后半：交错：MFMA(k,1)
        | 第 17、18 条后发读 W(k+2) 进 W(k) 的槽，[k 偶] 接着发它的两个指数差字
        | 等 W(k+1) → 解码 W(k+1,0)（小表取指数差字的第 k % 4 个字节）
        | 等 A(k+1) → 写入另一块 LDS（最后两条 MFMA 旁）
  → b
收尾
  发读通道因子（gate、up）与各输出行的 xs
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 舍入 bf16 → 按输出行号写 mid</pre></details></td></tr>
</tbody>
</table>

  - grid = (`I`/64, 排序块上界)：x 维 = 64 个通道一组，y 维 = 排序块；按 XCD 分块时（`H ≥ 5120` 且路由 ≥ 16384）改成一维、个数取整到「XCD 数 × 通道组数」的倍数。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Pro AR M4096（一维，按 XCD 分块） | (4608) | 4608 | 约 15 | 约 3.8 |

- **数据放置**：激活按 token 号从 `xq` 取进寄存器，再写进 LDS 双缓冲（每次一个 K-tile = 128 个 K），提前 1 个 K-tile；权重 gate、up 各一条 16 B 直读寄存器，两槽轮换、提前 2 个 K-tile；指数差字每 4 个 K-tile 一个（gate、up 各一），偶数 K-tile 读。
- **流水线**（下图是 Pro AR 的一个满块，有效行数 64；`A(k)`、`W(k)` = 第 `k` 个 K-tile 的激活、权重，`A(k,i)`、`W(k,i)` = 它的第 `i` 个 64-K 半步）：

```text
常量：K = H = 7168 = 56 个 K-tile（每个 128 个 K）；一个 K-tile 32 条 MFMA（前半第 1–16 条、后半第 17–32 条）；一个 WG = 64 行 × 64 个通道
序言
  读总行数（本块越界就整块退出）| 读本块 expert id
  本块 64 个排序行号 → LDS → b
  各线程取输出行号（收尾用）与激活行号；按第 16 / 32 / 48 行是否填充定有效行数 16 / 32 / 48 / 64
    → b（这块 LDS 让给激活缓冲）
  发读 A(0)、W(0) → 等齐
  → 发读 W(1)（W 槽 1）→ A(0) 写入 LDS 缓冲 0
  → 解码 W(0) 前半 → b
for k = 0 … 55（W 槽、LDS 缓冲按 k % 2 轮换）
  发读 A(k+1)（发在阶段最前、用调度栅栏隔开）
  前半：从 LDS 读 A(k,0) → 交错：MFMA(k,0) | 解码 W(k,1) | 从 LDS 读 A(k,1)（第 2 / 4 / 6 / 8 条 MFMA 后各读一条）
  后半：交错：MFMA(k,1)
        | 第 17、18 条后发读 W(k+2) 进 W(k) 的槽，[k 偶] 接着发它的两个指数差字
        | 等 W(k+1) → 解码 W(k+1,0)（小表取指数差字的第 k % 4 个字节）
        | 等 A(k+1) → 写入另一块 LDS（最后两条 MFMA 旁）
  → b
收尾
  发读通道因子（gate、up）与各输出行的 xs
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 舍入 bf16 → 按输出行号写 mid
```

记号：`→` 必要先后；`|` 穿插、不定精确顺序；「等 X」= 用前等 X 到达；`b` = WG barrier；`A(k)` / `W(k)` = 第 `k` 个 K-tile 的激活 / 权重；`[条件]` = 只在条件成立时做。有效行数 16 / 32 / 48 时一个 K-tile 8 / 16 / 24 条 MFMA，全局读的位置同上。

- **关键设计**：两块 LDS 缓冲每阶段只读当前块、只写另一块，每个 K-tile 一次 b 同时保护读与写；`mid` 写 bf16，行量化读的字节减半（是写 f32 `mid` 时的 0.66–0.80×）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- tile 为什么是 64 行 × 128 通道 × 128 K：64 行 = 一个排序块；128 通道 = 4 个 wave × (16 gate + 16 up)；K-tile 128 = 两个 64-K 半步，LDS 双缓冲 2 × 64 行 × 128 B = 16 KiB，与钉住的 128 个寄存器一起把每 CU 定在 4 个 WG。更大的 tile 评估过、放不下：256 通道约要 330 个寄存器；128 行约要 300 个寄存器、LDS 64 KiB。
- 为什么每个 K-tile 只要一次 b（LDS 两块缓冲的生命周期）：

```text
时刻            | 阶段 k−1 末 | 阶段 k 前半 | 阶段 k 末   | 阶段 k+1 前半 | 阶段 k+1 末 |
缓冲 k % 2      | 写入 A(k)   | 读 A(k)     |             |               | 写入 A(k+2) |
缓冲 1 − k % 2  |             |             | 写入 A(k+1) | 读 A(k+1)     |             |
barrier         | b           |             | b           |               | b           |
```

- 权重提前 2：两个寄存器槽轮换，`W(k+2)` 复用 `W(k)` 的槽，只能在后半、`W(k)` 解码完以后发；激活只提前 1：提前 2 要第二个寄存器槽，在 128 个寄存器下会溢出、慢 2–5%；占用钉在 4 wave：放开时编译器用 132 个、每 SIMD 3 个 wave，更慢（幅度依据未记录）。
- `A(k+1)` 的读要用调度栅栏排在阶段最前：否则调度器把它排到阶段末尾、紧挨着写进 LDS，整段读延迟露出（不加栅栏 1.04×）。
- 实测：Pro AR M4096 / 8192 在 550–580 TFLOPS（峰值 21–22%）。
- 按 XCD 分块：同一排序块的各通道格与同 expert 的相邻块排在同一个 XCD、共用 L2（Flash 形状 M32768 0.96×）；4 块一组时 W 只读一遍，层内同窗 0.984–1.001×，重读多半命中 MALL。
- `mid` 写 bf16 的代价：多一次舍入（精度守护用例核过误差 ≤ 按行量化 f32 的 1.05 倍）；试过在 `Down_tp` 序言里量化：列块各量化一遍，`Down_tp` 慢 2–15%。

</details>

#### F. prefill 持久化乒乓版

- **用在哪**：Pro AR prefill 档的 ②，路由数 `M·TOPK` ≥ 98304（M ≥ 16384）时替换 E，标签同 E。
- **输入 → 输出**：同 E，输出与 E 逐位相同。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>持久化版</td><td>Pro AR M ≥ 16384</td><td>1，常驻（寄存器）</td><td>195 → 2</td><td>32 KiB（每组一套双缓冲）</td><td>两组各做各的项：一项 = 一个排序块的 64 行 × 128 个通道（64 gate + 64 up），K 每步 128</td><td>8</td><td>2 → 2</td><td>1×4（组内，同 E；每个 SIMD 上两组各一个 wave）</td><td>本组当前项的 64 行 × (16 gate + 16 up)，gate、up 各一条累加链</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（M ≥ 16384） · 主路径</summary><pre>常量：K = H = 7168 = 56 个 K-tile；每组（4 个 wave）自己一套 LDS 双缓冲（按 K-tile 奇偶轮换）、A 两个寄存器槽、W 四个寄存器槽（按 K-tile % 4 轮换）、累加器两套
序言（每组）
  读总行数 → 本组的项数（为 0 的组直接结束）
  → 定本组前两项 → 读这两项的 expert id | 读第一项的排序行号 → 各线程的激活行偏移
  → 发读 A(0)、W(0) → 等齐 → A(0) 写入 LDS 缓冲 0
  → 发读第一项的通道因子（给「上一项」的收尾占位）→ 发读 A(1)（A 槽 1）、W(1)（W 槽 1）
  → 解码 W(0) 前半 → 等 LDS 写 → b
  [组 1] 再过一次 b：从此比组 0 晚一个阶段
for 本组的每一项（上一项的收尾摊进本项的头 16 个 K-tile）
  for k = 0 … 55（头 16 个展开、中间每 4 个一轮循环、尾 4 个展开）
    内存阶段（优先级 0，不发 VALU）
      [尾部头两个 K-tile] 跨 lane 广播本项的行号（第一个）、xs（第二个）
      从 LDS 缓冲 k%2 读 A(k)
      → 等 A(k+1)、W(k+1)（按发出顺序算好的计数：之后发的元数据读、写出不等）
      → A(k+1) 写入 LDS 缓冲 (k+1)%2
        | [k = 55] 发读本项的通道因子（下一项收尾用）
        | 发读 A(k+2) 进 A 槽 k%2、W(k+2) 进 W 槽 (k+2)%4（gate、up 各一条，(k+2) % 4 = 0 时再发两个指数差字；本项最后两个 K-tile 改发下一项的 A(0) / A(1)、W(0) / W(1)）
        | [k = 2、3、6、9 与尾部第一个 K-tile] 元数据（排在 tile 读之后）：下一项的行号与缓冲、再下一项的 expert、本项的行号与 xs
        | [k = 3n+5，n = 0 … 3] 写出上一项第 n 块
      → b（不等 LDS 写）
    计算阶段（优先级 3）
      等 LDS 读 A(k) 到达（A(k+1) 的 LDS 写不等）
      → 32 条 MFMA：前半 C += W(k,0)·A(k,0)（上一阶段解好的）、后半 C += W(k,1)·A(k,1)
        其间按 VALU 条数均匀插入：解码 W(k,1)（排在后半之前）→ 解码 W(k+1,0)
          → [k ≤ 12] 上一项收尾的小段
          → [k = 8、12 与尾部头两个 K-tile] 元数据计算
      → 钉住累加器与 W(k+1,0) → 等 A(k+1) 的 LDS 写落地 → 优先级 0 → b
收尾
  [组 0] 补一次 b（配组 1 序言多的那次）
  → 等全部读写 → 最后一项的收尾不再摊：逐块 × 通道因子 × xs →（限幅）→ SiLU·up → bf16 → 写出</pre></details></td></tr>
</tbody>
</table>

  - grid = CU 数取 XCD 数的倍数，常驻一轮；项（排序块 × 通道组）每 4 个排序块一批轮流分给各 XCD，每个 XCD 上 76 个组按固定间隔取项（组 `q` 取第 `q`、`q+G`、… 项）。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Pro AR M16384 / M32768 | (304) | 304 | 1 | 一轮：每组约 19 / 34 项 |

- **数据放置**：累加器两套（当前项一套，上一项那套留着收尾）；激活与权重都提前 2 个 K-tile，而且跨项提前；指数差字每 4 个 K-tile 一个（gate、up 各一），随 K-tile 号 % 4 = 0 的 W 读发进「新」字，这一块建小表时转成「在用」字。
- **流水线**（每个 K-tile 两个阶段，各以一次 WG 级 b 结束；下图是一个组的视角；上一项的收尾分 4 个 16 行块（块 `n` = 0..3），乘、SiLU、写出在头 16 个 K-tile 里的位置见折叠的排布表）：

```text
常量：K = H = 7168 = 56 个 K-tile；每组（4 个 wave）自己一套 LDS 双缓冲（按 K-tile 奇偶轮换）、A 两个寄存器槽、W 四个寄存器槽（按 K-tile % 4 轮换）、累加器两套
序言（每组）
  读总行数 → 本组的项数（为 0 的组直接结束）
  → 定本组前两项 → 读这两项的 expert id | 读第一项的排序行号 → 各线程的激活行偏移
  → 发读 A(0)、W(0) → 等齐 → A(0) 写入 LDS 缓冲 0
  → 发读第一项的通道因子（给「上一项」的收尾占位）→ 发读 A(1)（A 槽 1）、W(1)（W 槽 1）
  → 解码 W(0) 前半 → 等 LDS 写 → b
  [组 1] 再过一次 b：从此比组 0 晚一个阶段
for 本组的每一项（上一项的收尾摊进本项的头 16 个 K-tile）
  for k = 0 … 55（头 16 个展开、中间每 4 个一轮循环、尾 4 个展开）
    内存阶段（优先级 0，不发 VALU）
      [尾部头两个 K-tile] 跨 lane 广播本项的行号（第一个）、xs（第二个）
      从 LDS 缓冲 k%2 读 A(k)
      → 等 A(k+1)、W(k+1)（按发出顺序算好的计数：之后发的元数据读、写出不等）
      → A(k+1) 写入 LDS 缓冲 (k+1)%2
        | [k = 55] 发读本项的通道因子（下一项收尾用）
        | 发读 A(k+2) 进 A 槽 k%2、W(k+2) 进 W 槽 (k+2)%4（gate、up 各一条，(k+2) % 4 = 0 时再发两个指数差字；本项最后两个 K-tile 改发下一项的 A(0) / A(1)、W(0) / W(1)）
        | [k = 2、3、6、9 与尾部第一个 K-tile] 元数据（排在 tile 读之后）：下一项的行号与缓冲、再下一项的 expert、本项的行号与 xs
        | [k = 3n+5，n = 0 … 3] 写出上一项第 n 块
      → b（不等 LDS 写）
    计算阶段（优先级 3）
      等 LDS 读 A(k) 到达（A(k+1) 的 LDS 写不等）
      → 32 条 MFMA：前半 C += W(k,0)·A(k,0)（上一阶段解好的）、后半 C += W(k,1)·A(k,1)
        其间按 VALU 条数均匀插入：解码 W(k,1)（排在后半之前）→ 解码 W(k+1,0)
          → [k ≤ 12] 上一项收尾的小段
          → [k = 8、12 与尾部头两个 K-tile] 元数据计算
      → 钉住累加器与 W(k+1,0) → 等 A(k+1) 的 LDS 写落地 → 优先级 0 → b
收尾
  [组 0] 补一次 b（配组 1 序言多的那次）
  → 等全部读写 → 最后一项的收尾不再摊：逐块 × 通道因子 × xs →（限幅）→ SiLU·up → bf16 → 写出
```

记号：`→` 必要先后；`|` 穿插；「等 X」= 用前等 X 到达；`b` = WG barrier；`b（不等 LDS 写）` = 会合前不等本 wave 的 LDS 写（图例）；`A(k)` / `W(k)` = 第 `k` 个 K-tile 的激活 / 权重；`[k = …]` = 只在这些 K-tile 做；内存 / 计算阶段 = 两组 wave 交替的两种阶段（下面的阶段时间线）。

阶段时间线（每个 b 把组 0 的一个阶段与组 1 的一个阶段配成一对）：

```text
barrier          b          b          b          b          b
组 0       | 内存 k     | 计算 k     | 内存 k+1   | 计算 k+1   |
组 1       | 计算 k−1   | 内存 k     | 计算 k     | 内存 k+1   |
```

- **关键设计**：两组错开一个阶段，一组在算、一组在搬，项与项之间流水线不断：MFMA 忙的比例 Flash 形状 M32768 73.2% → 81.6%；Gate/Up 耗时 Flash 形状 M16384 0.94×（对 4 wave 版）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **为什么常驻**：E 每个 WG 只做一项，序言与收尾期间 MFMA 空着；乒乓若仍是每项一个 WG，收益会被序言和收尾吃掉。
- **门槛**：代价在小批：持久化版每项都按整 64 行算，4 wave 版只算到第一个填充行；Flash 形状路由 49152 1.02×、98304 0.94×，门槛取在输、赢两点之间（中间没有测点）。`H` 要是 512 的倍数且 ≥ 2560：一项 `H`/128 个 K-tile = 头 16 个 + 每轮 4 个的循环体 + 尾 4 个。
- **为什么每个阶段一个 b 够**（本组两块 LDS 缓冲的生命周期；内存阶段末的 b 不等 LDS 写）：

```text
本组的阶段      | 内存 k−1   | 计算 k−1           | 内存 k     | 计算 k             | 内存 k+1
缓冲 k % 2      | 写 A(k)    | 末尾等写落地 · b   | 读 A(k)    | 开头等读到达 … b   | 写 A(k+2)
缓冲 (k+1) % 2  | 读 A(k−1)  | 开头等读到达 … b   | 写 A(k+1)  | 末尾等写落地 · b   | 读 A(k+1)
```

- **收尾怎么摊**：上一项的 4 个 16 行块各占头里 5 个 K-tile、相邻块错开 3 个（P：前 2 个通道 × 通道因子 × xs；Q：后 2 个同样乘、前 2 个算 SiLU·up、舍入；R：后 2 个算 SiLU·up；W：每 lane 8 B 写出）：

```text
K-tile     0    1    2    3    4    5    6    7    8    9    10   11   12   13   14   15
内存阶段   ·    ·    ·    ·    ·    W0   ·    ·    W1   ·    ·    W2   ·    ·    W3   ·
计算阶段   ·    P0   Q0   R0   P1   Q1   R1   P2   Q2   R2   P3   Q3   R3   ·    ·    ·
```

  为什么是 3、写出为什么放 `3n+5`：依据未记录（推断：各计算阶段分到的收尾 VALU 大致相当，便于均匀插进 MFMA 之间）。
- **优先级**：两组在每个 SIMD 上各一个 wave，计算组优先（3 对 0），MFMA 不断流；内存组的读写只填空隙。取值单独的收益依据未记录；流式 kernel 加优先级实测无效（同一 SIMD 上的 wave 做同样的事）。
- **内存阶段不发 VALU**：它和另一组的计算阶段同时跑，VALU 会和对方的 MFMA、解码抢发射：把收尾 VALU 放进内存阶段是 1.02–1.03×；为此内存阶段要的地址都预先算好放寄存器，按项变的块号、expert 号放标量偏移与缓冲描述符。
- **提前 2 个 K-tile**：每 CU 约 32 条读在途；提前 3 个时在途数与读延迟都翻倍，慢 0.5%。
- 实测：Pro AR M16384 / 32768 在 700–780 TFLOPS（峰值 27–30%）；寄存器 195 个、每 SIMD 2 个 wave，不溢出。
- 编排规则：每阶段末把累加器与下阶段要用的解码结果钉住（否则编译器把 MFMA 链和解码挪过 barrier，耗时 6 倍）；VALU 按条数均匀插在 MFMA 之间（每条 MFMA 后 2–3 条）；MFMA 原地累加（让输入累加器活过本条 MFMA 慢 4–5%）；元数据每个内存阶段最多 2 条额外的读、排在 tile 的读之后。

</details>

#### G. prefill 大行 tile 版

- **用在哪**：w2h 族 DP prefill 档的 ②（Flash `M_r` ≥ 1121、MTP ≥ 961、Pro ≥ 577，[3.5 D](#d-prefill-的全收集与推送)），标签 `a8w4_w2h_gateup_lm128_g128`；收尾按 1×128 组量化（③ 并进 ②）。
- **输入 → 输出**：收件箱里各卡的 `xq`（按项等它要的行）、确定性排序 → 本卡 `I` 切片的 1×128 组量化 `mid` 写进本卡落地槽（64 行一块：64 × `I` B FP8，再接 [组数][64 行] f32 组 scale）；每项给它覆盖的每块所在段计数 +1（每块共加组数次）。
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
  - 单相、按排序顺序发项：段（64 个排序块）在 Gate/Up 进行中逐段计齐，全收集边算边发；试过的两相版（先全部完整 4 块、再全部余数）单卡更快，层内却慢 1.25–1.28×（每段都有余数块，要等余数相做完）。
  - 行 tile 128：每 K 块的 W 读与解码给 2 个 64 行包用，W 的字节与解码 VALU 按 FLOP 是 64 行 tile 的 1/2；一项正好是一个 128 组，组 amax 经 LDS 在 8 个 wave 间取，收尾不另起一遍。
  - 动态取项 + 按项等 x：Gate/Up 从排序后就起步，与链路受限的 x 全收集重叠；x 改走 SDMA 连同按项等 x，同窗对「CU 远端写、等全部到齐」bench 2048 / 4096 / 8192 0.954 / 0.936 / 0.959×。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **为什么每个阶段一个 b 够**（照 gateup_lm 的代码读出，只核了 `x` 环）：与 3.4 E 同一套错拍——每个内存部分末尾等本 wave 的 LDS 读写完成再 b、计算部分末尾也 b，项开头组 1 多一个 b（「[组 1] b」），项末组 0 补一个 b。`x` 环（16 KiB，两槽，每槽一个 64 行 × 128 K 的 `x` 包）：包 s+1 写进槽 (s+1) mod 2，每个 wave 写 8 行（组 0 写第 0–31 行、组 1 写 32–63 行），各在自己的内存部分 s 写；包 s 在内存部分 s 读，与 Down 不同，每个 wave 读整包 64 行（它管 128 行 × 自己的 16 个 gate 与 16 个 up 通道）。槽 (s+1) mod 2 上次装的包 s−1 由组 1 在它的内存 s−1 读完，那个时段末的 b 就在组 0 写这个槽之前；组 1 写的一半在它内存 s 末的 b 之后才被组 0 在内存 s+1 读，所以一个 b 够。W 不经 LDS（每个 wave 自读自解，留在寄存器）。收尾表与量化区各两套、按项 / 按包轮换（代码常量），它们的读写时刻没有逐个核，依据未记录。
- **按项等 x**：x 行由 SDMA 按 token 最小 routed expert 号的顺序边算边到，项按排序顺序（expert 升序）发，所以 expert `e` 的项只要各来源卡的前「需求表[来源卡][`e`]」行（路由到 `e` 的 token，最小号都 ≤ `e`，都排在这些行里）。需求表由 x 定序写进各卡、随入口的旗发布；x 旗每来源卡一字 = (epoch, 已到行数)，SDMA 每拷完一段由 FENCE 写一次。wave 0 先比已见计数，都够就不轮询；阶段末的 b 让其余 wave 等它。
- **动态取项**：静态分项时末端散布 160–300 µs（偶数 XCD 各卡都稳定慢约 3%），取票 + 偷之后 80–100 µs；均匀路由下层内收益小（4096 持平、8192 −0.5%：功耗墙下末端空闲的 CU 本来就把功率让给了忙的 CU）；偏斜路由（Zipf 0.7）才是主要收益：静态分项时同 (expert, 组) 的 W 列块起始间隔超过 L2 的保留时间，单卡读字节 3.32 → 6.82 GB，取票按序发项后 3.82 GB；层内 Zipf 0.7 的 8192 bench / 背靠背 / 能量 0.942 / 0.924 / 0.922。取票放在每项展开的尾部阶段：原子加往返约 1 µs，隔 3 个阶段再用；查 expert 用两次 ballot，不用 9 次相依的 LDS 读。
- **交织**：计算部分在 MFMA 之间按条数插 W 第 k+1 块的解码与上一项按 16 行块摊开的收尾（第 0–7 阶段 SwiGLU、1–8 交换 |最大|、2–9 算 scale 写 FP8）：每 WG 周期 −7%，时钟随之 −4%（功耗墙），墙钟约 −3%。
- **每值乘倒数**：FP8 = RN(x × min(1/scale, 2^126))，每个值一次乘；按值精确除法每项头部多约 280 条 VALU、慢约 40 µs（8192）；不要求与按行量化的 `mid` 逐位，用例参考按组做 x / scale（容差内）。
- bench 比背靠背慢 12–13%：每 WG、每项周期相同，全是时钟（bench 1.05–1.18 GHz，背靠背 1.22–1.33 GHz；起因是 bench 协议调用前的空等，1.5）。
- 试过不行：1 块 tile 的 K 主循环不发第 1 包 MFMA（每 WG 周期 −4%，时钟却 −7%，层内能量 1.014：补齐包的 MFMA 操作数是 0，几乎不耗能）；收尾按 16 行块摊到头 8 个阶段（层内能量 +0.5–2%）；行 tile 256（补齐包约 15%，更慢）；每 40 项一块改 200（热 expert 跨 XCD 少，层内背靠背 +0.3–2.8%）。
- Pro 上 502 / 604 / 710 TFLOPS（`M_r` 1024 / 2048 / 4096）；ATT（`M_r` 4096）：稳态 MFMA 忙约 85%，项的首尾（展开的头 8、尾 6 个 K 块）占 31.6%。
- 编译：253 VGPR、0 溢出（需求表若按 [来源卡][e] 放、每 lane 的地址跨项常驻，会溢出 5 个 VGPR）。

</details>

### 3.3 行量化

- **用在哪**：③：Pro AR 的 stream 与 prefill 档用 `a8w4_row_quant_fp8` 量化 `mid`；w2h 族 DP 的 prefill 档用它先量化本卡 `x` 行（3.5 D）。w2h 族的 `mid` 不发它：stream 档由 Gate/Up 收尾量化（3.2 D；AR 按行，FP8 与行 scale 与这里逐位相同），prefill 档的大行 tile Gate/Up 收尾按 1×128 组量化（3.2 G）。
- **输入 → 输出**：f32 `mid`（stream）、bf16 `mid`（prefill）或 bf16 `x` 行 → FP8 行 + 每行 f32 scale；规则同 2.2。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>一行由 L 个 lane 分摊</td><td>Pro AR 的 f32 / bf16 <code>mid</code>（L 16 / 8）；w2h 族 DP prefill 的本卡 <code>x</code> 行</td><td>8（wave 上限）；<code>x</code> 行（Pro 136）3、（Flash / MTP 96）5</td><td>33–60 → 8；<code>x</code> 行 96 → 5、136 → 3</td><td>0</td><td>256/L 行 × 整行（一行由相邻 L 个 lane 分摊）</td><td>4</td><td>1 → 8</td><td>4×1</td><td>64/L 行</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · 全部 · 主路径</summary><pre>常量：一行 384 个 bf16 = 48 个 16 B 块，L = 8 个 lane 分摊（每 lane 6 块）；一个 WG 32 行
for 本 WG 的 32 行（每 8 个 lane 一行，同时）
  发读本行的 16 B 块（lane l 取第 l、l+8、… 块）→ 等 → |值| 最大
  → 8 个 lane 间逐步取最大 → scale（全零行取 1）→ 每行第 0 个 lane 写 scale
  → 商：[scale ≥ 2^-64] 倒数 + 2 次修正，否则逐值除法 → 打包 FP8 → 写回</pre></details></td></tr>
</tbody>
</table>

  - grid = ⌈行数 / (256/L)⌉：L 按行宽取，每 lane 至少 4 个 16 B 块（bf16 `mid` 8，f32 `mid` 16）。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Pro AR M4096 的 bf16 `mid`（24576 行，L 8） | 768 | 768 | 2.5 | 一轮 |

- **数据放置**：整行在寄存器里，不用 LDS、没有 barrier。
- **流水线**（只有「读 → 等 → 归约 → 写」；下图是 Pro AR M4096 的 bf16 `mid`）：

```text
常量：一行 384 个 bf16 = 48 个 16 B 块，L = 8 个 lane 分摊（每 lane 6 块）；一个 WG 32 行
for 本 WG 的 32 行（每 8 个 lane 一行，同时）
  发读本行的 16 B 块（lane l 取第 l、l+8、… 块）→ 等 → |值| 最大
  → 8 个 lane 间逐步取最大 → scale（全零行取 1）→ 每行第 0 个 lane 写 scale
  → 商：[scale ≥ 2^-64] 倒数 + 2 次修正，否则逐值除法 → 打包 FP8 → 写回
```

记号：`→` 必要先后；「等」= 用前等读到达；L = 一行由几个相邻 lane 分摊；`[条件]` = 只在条件成立时做；倒数 + 2 次修正 = 与除法逐位相同的商（2.2）。

- **关键设计**：每条读写指令覆盖一段连续内存；prefill 的 `mid` 已是 bf16，读的字节减半：是写 f32 `mid` 时的 0.66–0.80×。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 分摊：lane `l` 取第 `l`、`l+L`、… 个 16 B 块，所以 L 个 lane 的同一条读写指令覆盖一段连续内存；L 取能整除块数、且每 lane 至少 4 块的最大的 2 的幂（4–64），「至少 4 块」这条下限的理由依据未记录。
- 量化规则见 2.2；`mid` 修正 2 次，bf16 的 prefill `mid` 也是（修正 1 次只用在 `x` 的量化点，`x` 行的量化与入口的字节相同）。

</details>

### 3.4 Down

#### A. decode 混合

- **用在哪**：TP 排法族 decode 档的 ④：Pro AR M 1–22，标签 `a8w4_down_decode_mixed_ar`；末步就是 [decode 交换](#a-decode-交换)。w2h 族的 decode Down 在整层单 kernel 里（[3.2 B](#b-整层单-kernel)）。
- **输入 → 输出**：f32 `mid` `[M, 槽列, I]`、路由、TP 排法的 w2 与 shared 的 FP8 权重 → 本卡 f32 partial，收尾经 decode 交换写 bf16 `out`。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>混合版</td><td>Pro AR M 1–22</td><td>3（寄存器）</td><td>68 → 7</td><td>4.6 KiB</td><td>1 个 token × 32 列（两个 N16 块），走完整个 K</td><td>8</td><td>2 → 6</td><td>1×1（不按输出切：按槽列分给 wave，收尾经 LDS 相加）</td><td>6 个 routed 槽列各一个 wave；shared 拆给两个 wave、各管一个 N16 块</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（M 1–22） · 主路径</summary><pre>常量：K = I = 384 = 3 个 K128 步；一个 WG = 1 个 token × 32 列（N16 块 0、1）；wave 0–5 = 6 个 routed 槽列，wave 6、7 = shared 的两个 N16 块
序言（每个 wave）
  lane 0–11 各写一张，把本 wave 自己的一套小表写进 LDS
  读本槽列的 expert id、路由权重与首个 routed id | 发读本路由的 f32 mid 行
  → 等 id → [routed wave] 发读全部权重：两块各 1 个指数差字，再每个 K128 步一条 16 B（两块交替）
     [shared wave] FP8 权重全部先发，没有指数差字
  → 发读这两个 N16 块的通道因子
  → 等 mid 行 → wave 内 |值| 最大 → scale → 量化（倒数 + 2 次修正；[极端行] 逐值除法）写进本 wave 的 LDS 段（每个 wave 只读自己写的，不要 b）
for kc = 0 … 2（K128 步）
  [routed wave] 从 LDS 读激活两次 16 B（K 段 g 取这一步的 32g..32g+31）→ 等 W(kc)
     → 两块各查一次 LDS 小表、各解 4 个字 → 8 条 MFMA（2 块 × 4 条，两块交替）
  [shared wave] 不解码，每个 K64 一块 2 条 MFMA
收尾
  × 通道因子 × scale × 路由权重（屏蔽的槽选成 0）→ lane i &lt; 16 写两块各自的第 i 列进 LDS 的 partial 区
  → b（全程唯一一次）→ decode 交换（3.5 A：wave 0、1 各换一个 N16 块）</pre></details></td></tr>
</tbody>
</table>

  - grid = (`H`/32, `M`)：x 维 = 32 列一组，y 维 = token。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Pro AR M1 / M22 | (224, 1) / (224, 22) | 224 / 4928 | 0.7 / 16.2 | 一轮 / 约 5.4 轮 |

  - 核内量化 `mid`，不另起行量化 kernel。
- **数据放置**：每个 wave 把自己那条路由的 `mid` 行量化后放进 LDS 自己的一段；权重直读寄存器、全部先发（每个 N16 块每个 K128 步一条 16 B、整个 `K` 384 一个指数差字，两块各一条累加链）；权重按非临时策略读。
- **流水线**（每个 wave 独立走，到最后才汇合；下图是 Pro AR 的一个 WG）：

```text
常量：K = I = 384 = 3 个 K128 步；一个 WG = 1 个 token × 32 列（N16 块 0、1）；wave 0–5 = 6 个 routed 槽列，wave 6、7 = shared 的两个 N16 块
序言（每个 wave）
  lane 0–11 各写一张，把本 wave 自己的一套小表写进 LDS
  读本槽列的 expert id、路由权重与首个 routed id | 发读本路由的 f32 mid 行
  → 等 id → [routed wave] 发读全部权重：两块各 1 个指数差字，再每个 K128 步一条 16 B（两块交替）
     [shared wave] FP8 权重全部先发，没有指数差字
  → 发读这两个 N16 块的通道因子
  → 等 mid 行 → wave 内 |值| 最大 → scale → 量化（倒数 + 2 次修正；[极端行] 逐值除法）写进本 wave 的 LDS 段（每个 wave 只读自己写的，不要 b）
for kc = 0 … 2（K128 步）
  [routed wave] 从 LDS 读激活两次 16 B（K 段 g 取这一步的 32g..32g+31）→ 等 W(kc)
     → 两块各查一次 LDS 小表、各解 4 个字 → 8 条 MFMA（2 块 × 4 条，两块交替）
  [shared wave] 不解码，每个 K64 一块 2 条 MFMA
收尾
  × 通道因子 × scale × 路由权重（屏蔽的槽选成 0）→ lane i < 16 写两块各自的第 i 列进 LDS 的 partial 区
  → b（全程唯一一次）→ decode 交换（3.5 A：wave 0、1 各换一个 N16 块）
```

记号：`→` 必要先后；`|` 穿插；「等 X」= 用前等 X 到达；`b` = WG barrier（全程一次）；`W(kc)` = 第 `kc` 个 K128 步的权重；`[条件]` = 只在条件成立时做。

- **关键设计**：WG 只在求和前汇合一次，每个 wave 在量化之前就把全部权重读发出去，`out` 也不用预清零：只先发 3 块是全部先发的 1.00–1.03×。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 一个 WG 把 token 的全部路由加完，`out` 不用预清零、也不要另外的求和 kernel；每个 wave 自带一套小表（只读自己写的），MFMA 前不用 WG barrier。
- 试过不行的：槽对 + shared wave（`mid` 先由单独的行量化 kernel 量化，Down 每个 wave 一次读两个槽列，另加一个 wave 算 shared）：Pro 的混合在 M1–7 都不慢于它（M5 0.974×），所以 decode 档全用混合版。
- shared 拆给两个 wave：它的 FP8 权重字节是 routed 的两倍，一个 wave 会拖住整个 WG 的求和；拆后 wave 数是 4 的倍数（8 个），每个 SIMD 一样多。
- 屏蔽的槽用 select 丢掉（不管权重与 `mid` 是什么），全屏蔽的 token 得 +0。
- 16 B 布局对 8 B 布局（同窗，kernel 耗时，含 decode 交换的等待）：M1 / 2 / 4 / 8 / 16 为 0.973 / 0.979 / 0.996 / 0.986 / 0.983×；M1 9.06 µs（1.32 TB/s），M16 55.2 µs（2.39 TB/s）。

</details>

#### B. stream（TP 排法）

- **用在哪**：TP 排法族 stream 档的 ④：Pro AR M 23–832，标签 `a8w4_down_stream_bmB`（shared 并进时加 `_sh`），之后由 `moesum_ar_lamport` 求和（3.5 B）；833–3584 的流式 `Down_tp` 用同一个计算体（3.5 C）。
- **输入 → 输出**：FP8 `mq` `[M·TOPK, I]`、`ms`、排序行、TP 排法的 w2 → 按排序行写 bf16 `routes`。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>块 32</td><td>Pro AR M 49–832（257–832 shared 折叠，49–256 并进）</td><td>4（LDS）</td><td>88 → 5（并进 92 → 5）</td><td>14.6 KiB</td><td>32 行 × 512 列，每对 N16 块走完整个 K</td><td>4</td><td>1 → 4</td><td>1×4</td><td>8 个 N16 块（4 对），一对一对地算</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（M 257–832，块 32 折叠） · 主路径</summary><pre>常量：块 32（S ≤ 2），K = I = 384 = 3 个 K128 步；一个 WG = 32 行 × 512 列（4 个 wave 各管 8 个 N16 块 = 4 对）；权重提前 1 对
序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各 M16 块排序行号）→ 等 → 有效 M16 块数 S（S = 0 跳过计算）
  → 跨 lane 置换取每行的路由号 → 全 WG 分工发读 mq 行（排在权重读之前）
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等）
  → 发读本 wave 的通道因子 → 发读对 0 两块的指数差字与全部权重
  → 等通道因子 → 写进本 wave 的 LDS 区
  → 等 mq → 写进 LDS → b
for u = 0 … 3（本 wave 的第 u 对 N16 块）
  [u ≤ 2] 发读对 u+1 两块的指数差字
  → for kc = 0 … 2（K128 步）：[u ≤ 2] 发读对 u+1 两块的第 kc 步 | 从 LDS 读 A(kc)（两次 16 B）| 等 W(u,kc) → 两块各查一次小表、各解 4 个字 → 8·S 条 MFMA（两块各一条链）
  → 从 LDS 读两块的通道因子 → × 通道因子 × 行 scale → bf16 → 每块按排序行写 8 B 到 routes（lane 16q + t：第 4q..4q+3 个通道）
  → 调度屏障：下一对的指令不挪到这之前（写出在后台完成，下一对的权重读已在本对发出）</pre></details><details><summary>完整流程 · Pro AR（M 49–256） · 主路径 + Ⓑ shared 并进</summary><pre>常量：块 32（S ≤ 2），K = I = 384 = 3 个 K128 步；一个 WG = 32 行 × 512 列（4 个 wave 各管 8 个 N16 块 = 4 对）；权重提前 1 对
序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各 M16 块排序行号）→ 等 → 有效 M16 块数 S（S = 0 跳过计算）
  → [本块 expert = E] 换 shared 的计算体：权重读预排的 FP8、不读指数差、不解码，其余同 ◀Ⓑ
  → 跨 lane 置换取每行的路由号 → 全 WG 分工发读 mq 行（排在权重读之前）
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等）
  → 发读本 wave 的通道因子 → 发读对 0 两块的指数差字与全部权重
  → 等通道因子 → 写进本 wave 的 LDS 区
  → 等 mq → 写进 LDS → b
for u = 0 … 3（本 wave 的第 u 对 N16 块）
  [u ≤ 2] 发读对 u+1 两块的指数差字
  → for kc = 0 … 2（K128 步）：[u ≤ 2] 发读对 u+1 两块的第 kc 步 | 从 LDS 读 A(kc)（两次 16 B）| 等 W(u,kc) → 两块各查一次小表、各解 4 个字 → 8·S 条 MFMA（两块各一条链）
  → 从 LDS 读两块的通道因子 → × 通道因子 × 行 scale → bf16 → 每块按排序行写 8 B 到 routes（lane 16q + t：第 4q..4q+3 个通道）
  → 调度屏障：下一对的指令不挪到这之前（写出在后台完成，下一对的权重读已在本对发出）</pre></details></td></tr>
<tr><td>块 16，单 wave</td><td>Pro AR M 23–48（shared 并进）</td><td>20（寄存器）</td><td>96 → 5</td><td>1.1 KiB</td><td>16 行 × 256 列</td><td>1</td><td>1 → 5</td><td>1×1</td><td>16 个 N16 块（8 对）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（M 23–48） · 主路径 + Ⓐ 块 16 单 wave + Ⓑ shared 并进</summary><pre>常量：块 16（S ≤ 1），K = I = 384 = 3 个 K128 步；一个 WG = 16 行 × 256 列（一个 wave 管 16 个 N16 块 = 8 对）；权重提前 1 对 ◀Ⓐ
序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各 M16 块排序行号）→ 等 → 有效 M16 块数 S（S = 0 跳过计算）
  → [本块 expert = E] 换 shared 的计算体：权重读预排的 FP8、不读指数差、不解码，其余同 ◀Ⓑ
  → 跨 lane 置换取每行的路由号 → 本 wave 发读本块 mq 行进寄存器（排在权重读之前） ◀Ⓐ
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等）
  → 发读本 wave 的通道因子 → 发读对 0 两块的指数差字与全部权重
  → 等通道因子 → 写进本 wave 的 LDS 区
  → 等 mq（常驻寄存器） ◀Ⓐ
for u = 0 … 7（本 wave 的第 u 对 N16 块） ◀Ⓐ
  [u ≤ 6] 发读对 u+1 两块的指数差字 ◀Ⓐ
  → for kc = 0 … 2（K128 步）：[u ≤ 6] 发读对 u+1 两块的第 kc 步 | 用寄存器里的 A(kc)| 等 W(u,kc) → 两块各查一次小表、各解 4 个字 → 8·S 条 MFMA（两块各一条链） ◀Ⓐ
  → 从 LDS 读两块的通道因子 → × 通道因子 × 行 scale → bf16 → 每块按排序行写 8 B 到 routes（lane 16q + t：第 4q..4q+3 个通道）
  → 调度屏障：下一对的指令不挪到这之前（写出在后台完成，下一对的权重读已在本对发出）</pre></details></td></tr>
</tbody>
</table>

  - grid = (`H`/512（块 16 的单 wave 版为 `H`/256）, 排序块上界)：x 维每个 WG 管 512（256）列。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Pro AR M23 / M48（块 16） | (28, 138) / (28, 288) | 3864 / 8064 | 12.7 / 26.5 | 一轮 / 约 1.3 轮 |
  | Pro AR M128（块 32） | (14, 396) | 5544 | 18.2 | 约 4.6 轮 |

  - 一对 = 相邻两个 N16 块，各读各的 16 B、各一条累加链；`_sh` 变体：expert `E` 的块读预排好的 shared FP8 权重（每步两条 16 B、不解码），shared 块按 XCD 取发射号。
- **数据放置**：权重按对直读寄存器，提前 1 对（每对先发两块各 1 个指数差字：整个 `K` 一个），再每个 K128 步两块各一条 16 B；激活：块 32 全 WG 读一次进 LDS、每步现读，块 16 单 wave 自己读进寄存器、常驻。
- **流水线**（下图是 Pro AR M512 的一个块 32）：

```text
常量：块 32（S ≤ 2），K = I = 384 = 3 个 K128 步；一个 WG = 32 行 × 512 列（4 个 wave 各管 8 个 N16 块 = 4 对）；权重提前 1 对
序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各 M16 块排序行号）→ 等 → 有效 M16 块数 S（S = 0 跳过计算）
  → 跨 lane 置换取每行的路由号 → 全 WG 分工发读 mq 行（排在权重读之前）
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等）
  → 发读本 wave 的通道因子 → 发读对 0 两块的指数差字与全部权重
  → 等通道因子 → 写进本 wave 的 LDS 区
  → 等 mq → 写进 LDS → b
for u = 0 … 3（本 wave 的第 u 对 N16 块）
  [u ≤ 2] 发读对 u+1 两块的指数差字
  → for kc = 0 … 2（K128 步）：[u ≤ 2] 发读对 u+1 两块的第 kc 步 | 从 LDS 读 A(kc)（两次 16 B）| 等 W(u,kc) → 两块各查一次小表、各解 4 个字 → 8·S 条 MFMA（两块各一条链）
  → 从 LDS 读两块的通道因子 → × 通道因子 × 行 scale → bf16 → 每块按排序行写 8 B 到 routes（lane 16q + t：第 4q..4q+3 个通道）
  → 调度屏障：下一对的指令不挪到这之前（写出在后台完成，下一对的权重读已在本对发出）
```

记号：`→` 必要先后；`|` 穿插；「等 X」= 用前等 X 到达；`b` = WG barrier；对 `u` = 第 `u` 对 N16 块，`W(u,kc)` = 它第 `kc` 个 K128 步的权重；`S` = 本块的有效 M16 块数；`[条件]` = 只在条件成立时做。

<details><summary>Ⓐ 块 16 单 wave · Pro AR M 23–48：一个 WG 一个 wave、16 行 × 256 列（8 对）；激活自己读进寄存器、常驻，不经 LDS、没有 b</summary>

```diff
~ 「块 32（S ≤ 2）」→「块 16（S ≤ 1）」
~ 「一个 WG = 32 行 × 512 列（4 个 wave 各管 8 个 N16 块 = 4 对）」→「一个 WG = 16 行 × 256 列（一个 wave 管 16 个 N16 块 = 8 对）」
~ 「全 WG 分工发读 mq 行（排在权重读之前）」→「本 wave 发读本块 mq 行进寄存器（排在权重读之前）」
~ 「→ 等 mq → 写进 LDS → b」→「→ 等 mq（常驻寄存器）」
~ 「for u = 0 … 3」→「for u = 0 … 7」
~ 「[u ≤ 2]」→「[u ≤ 6]」
~ 「从 LDS 读 A(kc)（两次 16 B）」→「用寄存器里的 A(kc)」
```

</details>

<details><summary>Ⓑ shared 并进 · Pro AR 的 M ≤ 256（标签加 _sh）：expert E 的块换一份计算体，读预排好的 shared FP8 权重（每步两条 16 B、不解码），shared 块按 XCD 取发射号</summary>

```diff
    每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各 M16 块排序行号）→ 等 → 有效 M16 块数 S（S = 0 跳过计算）
+   → [本块 expert = E] 换 shared 的计算体：权重读预排的 FP8、不读指数差、不解码，其余同
```

</details>

- **关键设计**：按排序行写 `routes` 换逐位可复现；备选的原子加进 `out` 省掉 `routes` 的写读与求和，但两次调用末位可能不同，含求和两者互有快慢：0.94–1.04×（单卡测量）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 激活按块大小放：块 16 每个 WG 只有一个 wave，自己读进寄存器、常驻（一份激活只服务本 wave）；块 32 多个 wave 共用一份激活，全 WG 读一次进 LDS、每步现读。
- 权重提前的对数不超过每 wave 的对数 − 1；块 64 只配流式 `Down_tp`（3.5 C），激活读进寄存器、常驻。
- 每对的收尾在后台写出，调度屏障让下一对的指令不挪到收尾之前：下一对的权重读已在本对发出，写出与下一对的计算重叠。
- 16 B 布局对 8 B 布局：Pro 的 Down 每对整个 `K` 只读一个指数差字、不跨 lane 交换（8 B 布局一个字被 4 个 lane 读、还要跨 16 个 lane 交换）。

</details>

#### C. stream Down H

- **用在哪**：w2h 族 stream 档的 ④：每卡读 w2h 算本卡 `H`/`W` 列、整个 `K`（`W` 片）。DP：标签 `a8w4_down_stream_h_w2h_bmB_sh_g128`，按片从落地槽搬进 LDS、片内按 1×128 组合并组 scale；AR：标签 `a8w4_down_stream_h_w2h_bmB_sh_ar`，按片从各卡写来的落地区搬进 LDS、按片合并行 scale；shared 是末条路由（读 shared w2 的本卡列、每片一份）。
- **输入 → 输出**：落地槽 / 落地区里各卡的 FP8 `mid` 与组（行）scale、排序表、本卡的 w2h → 按排序行写 bf16 `routes` `[行, 本卡列]`。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>DP 块 16 / 32，4 卡</td><td>Flash <code>M_r</code> 5–400、MTP 5–213</td><td>4 / 3（寄存器）</td><td>102 → 4 / 166 → 3</td><td>9.9 / 19.6 KiB</td><td>16 / 32 行 × 128 列，整个 K（4 片 × 5 个单元：4 个 128 组 + 64 尾）</td><td>4</td><td>1 → 4 / 3</td><td>1×4</td><td>32 列（2 个 N16 块）× 块里有效的 M16 块</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash DP（块 32） · 主路径</summary><pre>常量：Flash DP 块 32（S ≤ 2）；本卡 1280 列，一个 WG = 32 行 × 128 列（4 个 wave 各管 2 个 N16 块）；K = 4 片 × 5 个单元（片 q = 卡 q 的 I 切片 = 4 个 128 组 + 64 尾）；权重在途 2 个单元（每 wave 4 个 64-K 步的读）
序言
  wave 0 有界等待 3 张对端卡「下一块所在段」的段旗（末块等本块的段）→ b
  → 发读片 0 的有效行、片 0 的指数差、前 2 个权重单元
for 片 q = 0 … 3
  [q ≥ 1] b（各 wave 都读完了片 q−1）
  → 等片 q 的行 → 写进 LDS → b → [q ≤ 2] 发读片 q+1 的行与指数差；[q = 3] 发读本 wave 各行的通道因子
  for 单元 j = 0 … 4（j ≤ 3：组 j，每 lane 读 16 B；j = 4：片的 64-K 尾，每 lane 读 8 B）
    等 W(q,j) → 解码 → MFMA 进部分和（2 个 N16 块 × 有效的 M16 块 × 组 4 条 / 尾 2 条）| 发读后面第 2 个单元（跨片不断）
    → 从 LDS 读行的组 j scale → acc = fma(部分和, 组 scale, acc)（f32）
→ × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 1280]</pre></details><details><summary>完整流程 · MTP DP（块 32） · 主路径</summary><pre>常量：Flash DP 块 32（S ≤ 2）；本卡 1280 列，一个 WG = 32 行 × 128 列（4 个 wave 各管 2 个 N16 块）；K = 4 片 × 5 个单元（片 q = 卡 q 的 I 切片 = 4 个 128 组 + 64 尾）；权重在途 2 个单元（每 wave 4 个 64-K 步的读）
序言
  wave 0 有界等待 3 张对端卡「下一块所在段」的段旗（末块等本块的段）→ b
  → 发读片 0 的有效行、片 0 的指数差、前 2 个权重单元
for 片 q = 0 … 3
  [q ≥ 1] b（各 wave 都读完了片 q−1）
  → 等片 q 的行 → 写进 LDS → b → [q ≤ 2] 发读片 q+1 的行与指数差；[q = 3] 发读本 wave 各行的通道因子
  for 单元 j = 0 … 4（j ≤ 3：组 j，每 lane 读 16 B；j = 4：片的 64-K 尾，每 lane 读 8 B）
    等 W(q,j) → 解码 → MFMA 进部分和（2 个 N16 块 × 有效的 M16 块 × 组 4 条 / 尾 2 条）| 发读后面第 2 个单元（跨片不断）
    → 从 LDS 读行的组 j scale → acc = fma(部分和, 组 scale, acc)（f32）
→ × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 1280]</pre></details><details><summary>完整流程 · Flash / MTP DP（块 16） · 主路径 + Ⓐ 块 16</summary><pre>常量：Flash DP 块 16（S ≤ 1）；本卡 1280 列，一个 WG = 16 行 × 128 列（4 个 wave 各管 2 个 N16 块）；K = 4 片 × 5 个单元（片 q = 卡 q 的 I 切片 = 4 个 128 组 + 64 尾）；权重在途 2 个单元（每 wave 4 个 64-K 步的读） ◀Ⓐ
序言
  wave 0 有界等待 3 张对端卡「下一块所在段」的段旗（末块等本块的段）→ b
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
  wave 0 有界等待 3 张对端卡「下一块所在段」的段旗（末块等本块的段）→ b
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
  wave 0 有界等待 7 张对端卡「下一块所在段」的段旗（末块等本块的段）→ b ◀Ⓓ
  → 发读片 0 的有效行、片 0 的指数差、前 2 个权重单元
for 片 q = 0 … 7 ◀Ⓓ
  [q ≥ 1] b（各 wave 都读完了片 q−1）
  → 等片 q 的行 → 写进 LDS → b → [q ≤ 6] 发读片 q+1 的行与指数差；[q = 7] 发读本 wave 各行的通道因子 ◀Ⓓ
  for 单元 j = 0 … 2（组 j，每 lane 读 16 B） ◀Ⓓ
    等 W(q,j) → 解码 → MFMA 进部分和（2 个 N16 块 × 有效的 M16 块 × 组 4 条）| 发读后面第 2 个单元（跨片不断） ◀Ⓓ
    → 从 LDS 读行的组 j scale → acc = fma(部分和, 组 scale, acc)（f32）
→ × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 896] ◀Ⓓ</pre></details><details><summary>完整流程 · Pro DP（块 16） · 主路径 + Ⓐ 块 16 + Ⓓ 常量</summary><pre>常量：Pro DP 块 16（S ≤ 1）；本卡 896 列，一个 WG = 16 行 × 128 列（4 个 wave 各管 2 个 N16 块）；K = 8 片 × 3 个单元（片 q = 卡 q 的 I 切片 = 3 个 128 组）；权重在途 2 个单元（每 wave 4 个 64-K 步的读） ◀ⒶⒹ
序言
  wave 0 有界等待 7 张对端卡「下一块所在段」的段旗（末块等本块的段）→ b ◀Ⓓ
  → 发读片 0 的有效行、片 0 的指数差、前 2 个权重单元
for 片 q = 0 … 7 ◀Ⓓ
  [q ≥ 1] b（各 wave 都读完了片 q−1）
  → 等片 q 的行 → 写进 LDS → b → [q ≤ 6] 发读片 q+1 的行与指数差；[q = 7] 发读本 wave 各行的通道因子 ◀Ⓓ
  for 单元 j = 0 … 2（组 j，每 lane 读 16 B） ◀Ⓓ
    等 W(q,j) → 解码 → MFMA 进部分和（2 个 N16 块 × 有效的 M16 块 × 组 4 条）| 发读后面第 2 个单元（跨片不断） ◀Ⓓ
    → 从 LDS 读行的组 j scale → acc = fma(部分和, 组 scale, acc)（f32）
→ × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 896] ◀Ⓓ</pre></details><details><summary>完整流程 · Pro DP（块 64） · 主路径 + Ⓓ 常量 + Ⓔ 块 64（Pro）</summary><pre>常量：Pro DP 块 64（S ≤ 4）；本卡 896 列，一个 WG = 64 行 × 128 列（4 个 wave 各管 2 个 N16 块）；K = 8 片 × 3 个单元（片 q = 卡 q 的 I 切片 = 3 个 128 组）；权重在途 2 个单元（每 wave 4 个 64-K 步的读） ◀ⒹⒺ
序言
  wave 0 有界等待 7 张对端卡「下一块所在段」的段旗（末块等本块的段）→ b ◀Ⓓ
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

  - grid = (本卡列 ÷ 每 WG 列数, 排序块上界)：Flash / MTP 1280 列 ÷ 128 = 10（块 64 与 Flash AR 65–136 为 5），Pro 896 ÷ 128 = 7；`M` > 256 时 routed 块按 XCD 4 块一组补到整轮；空块一进来就退出。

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
  wave 0 有界等待 3 张对端卡「下一块所在段」的段旗（末块等本块的段）→ b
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

<details><summary>Ⓒ AR · Flash 与 MTP 的 AR stream 档：不等段旗；按路由算本块各行在片里的偏移，从各卡写来的落地区系统级读，查到哨兵整片重读（有界）；片内各组接着一条累加链，片末乘行 scale</summary>

```diff
~ 「Flash DP」→「Flash AR」
-   wave 0 有界等待 3 张对端卡「下一块所在段」的段旗（末块等本块的段）→ b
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
~ 「Flash DP」→「Pro DP」
~ 「本卡 1280 列」→「本卡 896 列」
~ 「K = 4 片 × 5 个单元（片 q = 卡 q 的 I 切片 = 4 个 128 组 + 64 尾）」→「K = 8 片 × 3 个单元（片 q = 卡 q 的 I 切片 = 3 个 128 组）」
~ 「3 张对端卡」→「7 张对端卡」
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

- **关键设计**：H 切只写本卡 `H`/`W` 列的路由行，跨卡改成 `mid` 全收集（每行 `I` 字节量级）加本卡列的 token 和：Down 的 `K` 从 `I` 变 `W·I`，每条路由不再写回、读回整 `H` 的 partial（功耗墙下的能量大头），Flash DP `M_r` 512 bench 0.969×（对 TP 排法）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **等「下一块所在段」**：本块末行所在的 128 B 缓存线可能跨进下一块（落地按紧凑行，块界不对齐缓存线），要整条线落地才读得对；先到的段先算、与后面段的拷贝重叠。
- **DP 按组、AR 按行**：DP 的 `mid` 按 1×128 组量化（与 prefill 同一种量化，Down 在 K 循环里逐单元乘组 scale，w2h 的整 `K` 通道因子最后乘一次）；AR 在同一份 w2h 上按片乘行 scale（与 `row_quant_fp8` 逐位相同的行量化，AR 不经 SDMA、不计段）。
- **每片整片搬进 LDS**：一片的行被块里的 4 个 wave 共用；一块的落地行要放得进 LDS（档表契约「a block's landing rows in LDS」）。
- **Down H 分工**（表行的三元组）：Flash 块 16 / 32 为 (4, 2, 4)（每 WG 128 列），块 32 到 M136 为 (4, 4, 4)（每 WG 256 列，寄存器 247 → 2，M 65–136 每块的 WG 少一半），块 64 为 (8, 2, 8)（每 WG 256 列、8 个 wave）；MTP 块 64 的 (4, 2, 4) 慢 3–5%；Pro 三种块都是 (4, 2, 4)（896 列 = 7 × 128）。
- **AR 的落地区**：查到哨兵就整片重读（有界）；按 Spec 推广到 8 卡不改 Flash 配置上编出的 ISA。
- 逐 kernel（Pro DP `M_r` 8）：Down 98.8 µs（对冻结时的 TP 排法）→ 102.5 µs；按 Spec 推广到 8 卡不改 Flash 的 Down H 块 16 / 32 / 64 的 ISA。

</details>

#### D. prefill（TP 排法）

- **用在哪**：TP 排法族 prefill 档的 ④：Pro AR M ≥ 3585，标签 `a8w4_down_prefill_bm64_ar`（M ≥ 8192 为 `_ar_sc`：每列块再算 shared Down，下文 Ⓐ）；即 [`Down_tp`](#c-求和藏进-down-的列块) 的计算角色。
- **输入 → 输出**：FP8 `mq` `[M·TOPK, I]`、`ms`、排序行、TP 排法的 w2 → 按排序行写 bf16 `routes`（写穿）与 `loc`；`_ar_sc` 的 `mq` / `ms` 末尾多 M 行 shared 中间量，另写 `routes` 的 shared 行。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>routed</td><td>Pro AR M 3585–8191</td><td>2（LDS）</td><td>162 → 3</td><td>24 KiB</td><td>64 行（一个排序块）× 一个列块（512 列），逐 N64 块算，每个 N64 块里 K 每步 128</td><td>4</td><td>1 → 2</td><td>1×4</td><td>每个 N64 块的 64 行 × 16 列</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（M 3585–8191） · 主路径</summary><pre>常量：K = I = 384 = 3 个 K128 步；一个列块 512 列 = 8 个 N64 块；一个 WG = 64 行 × 512 列；4 个 wave 各管每个 N64 块的 16 列
序言
  解出角色（3.5 C）；读总行数 → [本块越界] 直接到收尾的完成计数；[不是计算角色] 转去做 X / Y（3.5 C）
  读本块 expert id → 读排序行号 → 发读整行 mq → 等 → 写进 LDS → b
  读第 32 行的排序行号：后一半全是填充就只算前 32 行
  → 从 LDS 读进寄存器常驻 → b（LDS 改作 bf16 输出的双缓冲）
  发读各行 ms 与排序权重 → 行 scale
  发读 N64 块 0 的全部读：指数差字、每个 K128 步一条 16 B，通道因子最后 → 算 N64 块 0（同时均摊发 N64 块 1 的读）→ 收尾(0) → LDS 缓冲 0 → b
for n = 1 … 7（N64 块，输出缓冲 n % 2）
  从 LDS 读 N64 块 n−1 → 写穿 routes
  → 算 N64 块 n：优先级 3 → 等 W(n,0) → 解码 → for k = 0 … 2（K128 步）：交错 MFMA(n,k) | 等 W(n,k+1) → 解码 | [n ≤ 6] 发读 N64 块 n+1 的一份读
  → 等通道因子 → × 通道因子 → 优先级 0 → 收尾(n)：× 行 scale → bf16（平局远离 0）→ 写进 LDS 缓冲 n%2 → b
收尾
  从 LDS 读 N64 块 7 → 写穿 routes
  → [列块 0] 本块每条有效路由的排序行号写进 loc
  → 等写落地 → b → 线程 0 给本列块的完成计数原子加 1（3.5 C 的 C）</pre></details></td></tr>
<tr><td>routed + C_s</td><td>Pro AR M ≥ 8192</td><td>2（LDS）</td><td>172 → 2</td><td>24 KiB（routed 与 shared 块共用一份）</td><td>同上；shared 块 = 64 个 token × 一个列块</td><td>4</td><td>1 → 2</td><td>1×4</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（M ≥ 8192，shared 块） · 主路径 + Ⓐ C_s 的 shared 块</summary><pre>常量：K = I = 384 = 3 个 K128 步；一个列块 512 列 = 8 个 N64 块；一个 WG = 64 行 × 512 列；4 个 wave 各管每个 N64 块的 16 列
序言
  解出角色（3.5 C）；读总行数 → [本块越界] 直接到收尾的完成计数；[不是计算角色] 转去做 X / Y（3.5 C）
  [shared 块 j] A = mq 第 M·TOPK + 64j 起的 64 行（不看排序行）→ 发读整行 → 等 → 写进 LDS → b ◀Ⓐ
  读第 32 行的排序行号：后一半全是填充就只算前 32 行
  → 从 LDS 读进寄存器常驻 → b（LDS 改作 bf16 输出的双缓冲）
  发读各行 ms → 行 scale（没有路由权重） ◀Ⓐ
  发读 N64 块 0 的全部读：shared 的 FP8 w2 每个 K128 步两条 16 B（不解码），通道因子最后 → 算 N64 块 0（同时均摊发 N64 块 1 的读）→ 收尾(0) → LDS 缓冲 0 → b ◀Ⓐ
for n = 1 … 7（N64 块，输出缓冲 n % 2）
  从 LDS 读 N64 块 n−1 → 写穿 routes
  → 算 N64 块 n：优先级 3 → 等 W(n,0) → for k = 0 … 2（K128 步）：交错 MFMA(n,k) | 等 W(n,k+1) | [n ≤ 6] 发读 N64 块 n+1 的一份读 ◀Ⓐ
  → 等通道因子 → × 通道因子 → 优先级 0 → 收尾(n)：× 行 scale → bf16（平局远离 0）→ 写进 LDS 缓冲 n%2 → b
收尾
  从 LDS 读 N64 块 7 → 写穿 routes
  → 等写落地 → b → 线程 0 给本列块的完成计数原子加 1（3.5 C 的 C）</pre></details></td></tr>
</tbody>
</table>

  - grid = 列块数 × 每列块的计算 WG + 求和 WG（3.5 C）：`H` 切成 14 个 512 列的列块，每列块的计算 WG = 排序块数上界取整到 XCD 的倍数。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Pro AR M4096 | 14 × 768 + 13 × 48 + 384 | 11760 | 2 | 约 19 轮 |

- **数据放置**：`mq` 一次取进 LDS，读进寄存器常驻，之后 LDS 改当 bf16 输出双缓冲；权重两槽轮换，提前 1 个 N64 块，读均摊在当前 N64 块的各 K 步里发（每个 N64 块每 lane 3 条 16 B + 1 个指数差字，每步一张小表、解 4 个字）。
- **流水线**（下图是 Pro AR 的一个 routed 块 × 一个列块；`I` 384 < 512，收尾不夹进下一 N64 块）：

```text
常量：K = I = 384 = 3 个 K128 步；一个列块 512 列 = 8 个 N64 块；一个 WG = 64 行 × 512 列；4 个 wave 各管每个 N64 块的 16 列
序言
  解出角色（3.5 C）；读总行数 → [本块越界] 直接到收尾的完成计数；[不是计算角色] 转去做 X / Y（3.5 C）
  读本块 expert id → 读排序行号 → 发读整行 mq → 等 → 写进 LDS → b
  读第 32 行的排序行号：后一半全是填充就只算前 32 行
  → 从 LDS 读进寄存器常驻 → b（LDS 改作 bf16 输出的双缓冲）
  发读各行 ms 与排序权重 → 行 scale
  发读 N64 块 0 的全部读：指数差字、每个 K128 步一条 16 B，通道因子最后 → 算 N64 块 0（同时均摊发 N64 块 1 的读）→ 收尾(0) → LDS 缓冲 0 → b
for n = 1 … 7（N64 块，输出缓冲 n % 2）
  从 LDS 读 N64 块 n−1 → 写穿 routes
  → 算 N64 块 n：优先级 3 → 等 W(n,0) → 解码 → for k = 0 … 2（K128 步）：交错 MFMA(n,k) | 等 W(n,k+1) → 解码 | [n ≤ 6] 发读 N64 块 n+1 的一份读
  → 等通道因子 → × 通道因子 → 优先级 0 → 收尾(n)：× 行 scale → bf16（平局远离 0）→ 写进 LDS 缓冲 n%2 → b
收尾
  从 LDS 读 N64 块 7 → 写穿 routes
  → [列块 0] 本块每条有效路由的排序行号写进 loc
  → 等写落地 → b → 线程 0 给本列块的完成计数原子加 1（3.5 C 的 C）
```

记号：`→` 先后；`|` 穿插；「等 X」= 用前等读到达；`b` = WG barrier；N64 块 `n` = 本列块第 `n` 个 64 列；`W(n,k)` = N64 块 `n` 第 `k` 个 K128 步的权重读；`[条件]` = 只在条件成立时做。

<details><summary>Ⓐ C_s 的 shared 块 · Pro AR M ≥ 8192（标签加 _sc）：块号越过补齐后的排序块时算 shared：A = mq 第 M·TOPK + 64j 起的 64 行（shared 中间量），B = w2 scale 之后接的 FP8 shared w2（直读、不解码），行 scale 只有 ms，不看排序行、不写 loc</summary>

```diff
-   读本块 expert id → 读排序行号 → 发读整行 mq → 等 → 写进 LDS → b
+   [shared 块 j] A = mq 第 M·TOPK + 64j 起的 64 行（不看排序行）→ 发读整行 → 等 → 写进 LDS → b
  …
-   发读各行 ms 与排序权重 → 行 scale
+   发读各行 ms → 行 scale（没有路由权重）
~ 「指数差字、每个 K128 步一条 16 B」→「shared 的 FP8 w2 每个 K128 步两条 16 B（不解码）」
~ 「→ 解码 → for k」→「→ for k」
~ 「| 等 W(n,k+1) → 解码 |」→「| 等 W(n,k+1) |」
  …
-   → [列块 0] 本块每条有效路由的排序行号写进 loc
```

</details>

- **关键设计**：读均摊让数据用到时已过了 0.7–1 个 N64 块的 MFMA：访存停顿 12.8% → 2.4%（`I` 576 的旧形状上测）；C_s 省掉单独的 shared Down GEMM：Pro AR M8192 / 16384 / 32768 整层 0.988 / 0.967 / 0.937×。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- `mq` 常驻寄存器：一个排序块的激活被这个列块的全部 N64 块共用，读一次；LDS 随后改当输出双缓冲，写穿 `routes` 前先在 LDS 里转成整行。
- 线程跟踪（单卡 M4096）：计算体等读仍占 47–62%，是读延迟没藏住、不是发射受限（所以离 MFMA 峰值还远）。
- `loc` 由前端在排序时写，列块 0 再写一遍同样的值，现在是多余的（放在最后，免得之后每次等读都连带等它）。
- C_s：shared Down 作每列块在 routed 之后的任务，读 shared 中间量与 FP8 w2（接在 routed w2 scale 后面的那份，2.1），M4096 不快、不开。

</details>

#### E. prefill 大行 tile

- **用在哪**：w2h 族 DP prefill 档的 ④（[3.5 D](#d-prefill-的全收集与推送)）：每个列组一次 launch，标签 `a8w4_down_lm{128,256}_w2h_bn{256,128}_cXY`（`lm128` / `lm256` = 每项 128 / 256 行，`bn` 后是列块宽，`_cXY` = 从第 X 个列块起的 Y 个列块）。Flash 与 MTP：`down_lm*_w2h_bn256_c04` → `_c41`（256 列块 0–3、4）；Pro：`down_lm*_w2h_bn256_c03` → `_bn128_c61`（256 列块 0–2、128 列块 6）。
- **输入 → 输出**：全收集的落地槽（槽 q = 卡 q 的 `I` 切片，按排序行，64 行一块：FP8 后接 [组][64 行] 的组 scale）、本卡的 w2h → `routes` bf16 `[行数, 本卡列]`（按排序行，已乘组 scale）。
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

记号：`→` 必要先后；`|` 穿插、不定精确顺序；`b` = WG barrier；内存 / 计算部分 = 一个阶段的两半，两组 wave 错开一个 b，都在优先级 0（3.2 G 的计算部分是 3；Down 取 0 的理由在折叠「1×128 组 scale 的合并」）；单元 = 1 个 M16 行组 × 2 个 N16 × 一组的 K（先进部分累加器，再乘组 scale 并进累加器）；mid 包 = 一个阶段的 64 行 × 128 K 的 `mid`（1.2「包、环」）；`[条件]` = 只在条件成立时做。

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
- **列组**：Down 按列组分 2 次 launch，前一组的推送拷贝压在后一组的 C 与 X 下（3.5 D）；末组 1 个列块，露出的尾巴短；再多分一组就多一次 launch 的收尾（4 / 1 对 3 / 2、3 / 1 / 1 同窗 bench 0.991 / 0.983×）。Pro 的 256 × 3 + 128 × 1 对 128 × 6 + 128 × 1 快 1–6%（256 列块每 K128 步的 LDS 读写与 MFMA 之比更好）。
- **整轮**：每 40 项一块时一个 XCD 两三块，38 个 WG 要多跑一轮；38 项一块、末组的余数 tile 挪进前组，末组正好 3 轮：Flash 末组 8192 445 → 352 µs，同窗 bench 0.991×。
- **行 tile 256 去溢出**：mid 的行偏移改成标量、scale 的地址拆成不变的 lane 偏移 + 标量，再靠 mid 提前 2 个阶段、收尾放在项末压到 256 个、0 溢出。
- **消融**（Pro，2048，256 列块）：W 不经 LDS −45%、MFMA 减半 −18%、不做并进 −5%、不解码 −3%：瓶颈是 W 的 LDS 往返；三种去掉 / 减少 W LDS 往返的写法都更慢（每 wave 自读自解 +12%、LDS 存 FP4 原样由读者解码 +9%、一半解码挪进计算部分 +9%）；约束：K 到 MFMA 的划分不能改（Flash 逐位）。
- **32 位偏移**：落地槽每槽一个寻址描述符（64 位基址，槽内 rows × 落地行）；按排序行的 Down 输出 `[rows, 本卡列]` bf16 受 32 位偏移限，所以 DP 的 `max_local_tokens` 有上限（Flash 33946）。
- ATT（Pro `M_r` 4096）：256 列块稳态 MFMA 忙约 69%（包 0 的内存部分 12 条 LDS 读受 LDS 带宽限、包 1 有 64 条 W 解码 VALU），128 列块 42%；Down 两个列组合计 549 / 565 TFLOPS（2048 / 4096）。

</details>

### 3.5 跨卡求和

⑤ 的做法按族与档分（选法见 [1.4](#14-分档边界与确定性) 的表）：TP 排法族的 decode 交换、`moesum_lamport`、`Down_tp`；w2h 族的整层单 kernel 出口（[3.2 B](#b-整层单-kernel)）、prefill 与 stream 档 DP 的全收集与推送、stream 档 AR 的落地与拼列。

#### A. decode 交换

- **用在哪**：Pro AR decode 档的 ④ + ⑤，即 3.4 A 混合 Down 的最后一步（标签同 `a8w4_down_decode_mixed_ar`）；w2h 族 decode 档的出口是整层单 kernel 里的按片交换（3.2 B：各卡收本卡列的 `W` 片、按片序相加，每卡每个 token 收发的同样是 `H` 个 f32）。
- **输入 → 输出**：各 wave 写进 LDS 的本卡 f32 partial → bf16 `out` `[M, H]`（各卡都写全部行）。
- **任务划分**（就是 3.4 A 的 WG；交换单位是一个 N16 块）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>混合版的末步</td><td>Pro AR M 1–22</td><td>3（同 3.4 A）</td><td>68 → 7</td><td>4.6 KiB</td><td>1 个 token × 32 列（两个 N16 块）</td><td>WG 的 8 个里，做交换的 2 个</td><td>2 → 6</td><td>1×2（每个 wave 换一块）</td><td>wave 0、1 各一块：lane <code>16g + c</code> 管第 <code>c</code> 列、来源卡 <code>g</code> 与 <code>g + 4</code></td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（M 1–22） · 主路径</summary><pre>常量：W = 8；一个 N16 块 = 16 列；lane 16g + c 管第 c 列、来源卡 g 与 g + 4
b（各 wave 的 partial 已写进 LDS）
→ 交换的 wave（wave 0、1 各一个 N16 块）
   读本块的奇偶位 p、错误位与各卡收件箱地址 | 读 LDS 里各 wave 的 partial，按固定顺序（shared 最后）加成本卡这一块的 f32 partial
→ [值恰好是哨兵] 换成另一个 NaN
→ lane 16g + c 把第 c 列写穿到卡 g 与卡 g + 4 收件箱 [p] 里「本卡」的格（本卡不发）
→ 有界等待本卡收件箱 [p] 里卡 g 与卡 g + 4 发来的格（系统级读），到整个 wave 都不是哨兵 → 收到的格写回哨兵
→ 卡号 0 … 7 依次 f32 相加（本卡那份在寄存器；卡 s 的取自 lane 16·(s mod 4) + c 收到的第 ⌊s/4⌋ 格）→ 舍入 bf16 → lane &lt; 16 写 out
→ lane 0 翻转本块的奇偶位 → [超时] lane 0 置 decode 错误位</pre></details></td></tr>
</tbody>
</table>

  - grid = (`H`/32, `M`)，同 3.4 A。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Pro AR M1 | (224, 1) | 224 | 0.7 | 一轮 |

- **数据放置**：每卡一个 f32 收件箱（发送的卡 × 块 × 16 列，两套，每块一个奇偶位，数据即旗），按最多 32 行开。
- **流水线**（每张卡收齐各卡的 partial 自己加）：

```text
常量：W = 8；一个 N16 块 = 16 列；lane 16g + c 管第 c 列、来源卡 g 与 g + 4
b（各 wave 的 partial 已写进 LDS）
→ 交换的 wave（wave 0、1 各一个 N16 块）
   读本块的奇偶位 p、错误位与各卡收件箱地址 | 读 LDS 里各 wave 的 partial，按固定顺序（shared 最后）加成本卡这一块的 f32 partial
→ [值恰好是哨兵] 换成另一个 NaN
→ lane 16g + c 把第 c 列写穿到卡 g 与卡 g + 4 收件箱 [p] 里「本卡」的格（本卡不发）
→ 有界等待本卡收件箱 [p] 里卡 g 与卡 g + 4 发来的格（系统级读），到整个 wave 都不是哨兵 → 收到的格写回哨兵
→ 卡号 0 … 7 依次 f32 相加（本卡那份在寄存器；卡 s 的取自 lane 16·(s mod 4) + c 收到的第 ⌊s/4⌋ 格）→ 舍入 bf16 → lane < 16 写 out
→ lane 0 翻转本块的奇偶位 → [超时] lane 0 置 decode 错误位
```

记号：`→` 必要先后；`|` 穿插；`b` = WG barrier；`p` = 本块的奇偶位；写穿 / 系统级读 = 跨卡可见的写与读；哨兵 = 收件箱空格的值；`[条件]` = 只在条件成立时做。

- **关键设计**：一个 kernel 替代 Down + all-reduce，交换没舍入的 f32、只舍入一次：混合版 0.92–0.995×（Flash 形状 M1–2、MTP 形状 M1–4，对单卡 decode + custom all-reduce）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- one-shot：decode 的 partial 每卡只有 M ≤ 22 行 × `H` 个 f32，送给全部对端、各自相加，比先送 owner 再广播少一趟往返；8 卡时同一个 lane 管两张源卡（多发一次、多轮询一个格），仍按卡号 0 … 7 的顺序在 f32 里相加，所以各卡逐位相同；寄存器不涨。
- 两套收件箱、每块一个奇偶位：本卡第 `n` 次写对方的一套、第 `n+2` 次才再写同一套，中间对方已收完并写回哨兵（2.3 折叠）。

</details>

#### B. 路由求和与跨卡求和合一

- **用在哪**：Pro AR stream 档 M 23–832 的 ⑤，标签 `a8w4_moesum_ar_lamport`。
- **输入 → 输出**：bf16 `routes`、`loc` `[M, 槽列]` → 各卡 bf16 `out` `[M, H]`。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>8 卡 AR</td><td>Pro AR M 23–832</td><td>7（SGPR）</td><td>63 → 8（SGPR 106 限到 7）</td><td>0</td><td>4 个相邻单元（单元 = 1 个 token × 512 列，按 token、列序编号）</td><td>4</td><td>1 → 7</td><td>1×4</td><td>一个单元</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（M 23–832） · 主路径</summary><pre>常量：W = 8；单元 = 1 个 token × 512 列（每 lane 8 列）；7 个槽列（6 条路由 + shared）
读本单元的奇偶位、错误位、各卡收件箱 / landing 地址
| 读 loc 这一行（lane k 读槽 k）→ 等 → 逐槽取行号、发读各槽的 routes 行（全部在途）
→ 等 → 按槽号序 f32 相加 → 舍入 bf16 → 恰为哨兵的半字换成另一个 NaN
[本卡是 owner]
  有界等待本卡收件箱里各卡的格（系统级读）到没有哨兵半字 → 写回哨兵 → [超时] lane 0 置求和错误位
  → 8 份按卡号序 f32 相加（本卡那份在寄存器）→ 舍入 bf16（再换掉哨兵半字）→ 写本卡 out → 写穿其余各卡的 landing
[本卡不是 owner]
  写穿 owner 收件箱里「本卡」的格
  → 有界等待本卡 landing 到没有哨兵 → 写回哨兵 → 写本卡 out → [超时] 置错误位
→ lane 0 翻转本单元的奇偶位</pre></details></td></tr>
</tbody>
</table>

  - grid = ⌈`M·H`/512/4⌉：单元按编号轮流分给各卡当 owner（owner = 单元号 % `W`）。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Pro AR M832 | 2912 | 2912 | 9.6 | 约 1.4 轮 |

- **数据放置**：bf16 的收件箱与 landing，都是两套、数据即旗，每个单元一个奇偶位；不用 LDS、没有 barrier。
- **流水线**（一个 wave 管一个单元：一个 token 的 512 列，每 lane 8 列）：

```text
常量：W = 8；单元 = 1 个 token × 512 列（每 lane 8 列）；7 个槽列（6 条路由 + shared）
读本单元的奇偶位、错误位、各卡收件箱 / landing 地址
| 读 loc 这一行（lane k 读槽 k）→ 等 → 逐槽取行号、发读各槽的 routes 行（全部在途）
→ 等 → 按槽号序 f32 相加 → 舍入 bf16 → 恰为哨兵的半字换成另一个 NaN
[本卡是 owner]
  有界等待本卡收件箱里各卡的格（系统级读）到没有哨兵半字 → 写回哨兵 → [超时] lane 0 置求和错误位
  → 8 份按卡号序 f32 相加（本卡那份在寄存器）→ 舍入 bf16（再换掉哨兵半字）→ 写本卡 out → 写穿其余各卡的 landing
[本卡不是 owner]
  写穿 owner 收件箱里「本卡」的格
  → 有界等待本卡 landing 到没有哨兵 → 写回哨兵 → 写本卡 out → [超时] 置错误位
→ lane 0 翻转本单元的奇偶位
```

记号：`→` 必要先后；`|` 穿插；owner = 负责相加的卡；写穿 / 系统级读 = 跨卡可见的写与读；哨兵 = 空格的值；`[条件]` = 只在条件成立时做。

- **关键设计**：一个 kernel 替代「按 token 加 `routes`」+ all-reduce，用数据即旗一趟往返：0.97–0.99×（对 all-reduce）；到 M832 也快过融进 Down 的流式 `Down_tp`（1.4 折叠的表）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 单元按编号轮流分给各卡当 owner：同时在途的单元用上所有卡间链路。
- 数据即旗：每个半字单独查是不是哨兵（一个 16 B 的包可能分几次落地）；两套缓冲够的前提是单元数 `M·H/512 ≥ W`（2.3 折叠）。
- 收件箱 + landing 两套按 `moesum_lamport` 的行上限开（Pro 264 MB），只由表里有 TP 排法行的层（Pro AR）建。

</details>

#### C. 求和藏进 Down 的列块

- **用在哪**：Pro AR 的流式 `Down_tp`（stream 档 M 833–3584，标签 `a8w4_down_stream_bm64_ar_sh`）与 prefill `Down_tp`（M ≥ 3585，`a8w4_down_prefill_bm64_ar[_sc]`）的 ④ + ⑤，后接 `a8w4_down_ar_gather`。
- **输入 → 输出**：同 3.4 B / D 的 Down，加 `loc` → 各卡 bf16 `out`；中间产物 `routes`、收件箱 / landing。
- **任务划分**（同一个 grid 里三种 WG：C 计算、X 送出、Y 相加；第二个 kernel gather）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>流式（块 64）</td><td>Pro AR M 833–3584：7 个 1024 列的列块，X / Y 每列块 32 / 16、末块 256 / 128</td><td>1（寄存器，也受 LDS）</td><td>257 → 1</td><td>32.5 KiB</td><td>C：一个排序块 × 512 列（每列块 2 个 C）；X / Y：一次一个单元（1 个 token × 512 列）</td><td>4</td><td>1 → 1</td><td>1×4</td><td>C：同 3.4 B 的块 64（激活常驻寄存器）；X / Y：一个单元</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（流式 Down_tp） · 主路径 + Ⓐ 流式</summary><pre>常量：W = 8；H 7168 = 7 个列块（每个 1024 列）；M1024：每列块 952 个 C（每个排序块 2 个，各 512 列）、X / Y 32 / 16 个（末块 256 / 128）；tile = 8 个 token；G_X / G_Y = 4 / 2 ◀Ⓐ
C（计算，列块 q）
  3.4 B 块 64 的计算体（一个排序块 × 512 列）（空的排序块不计算，也照样往下走）→ 等写落地 → b → 线程 0 给列块 q 的完成计数原子加 1（设备级） ◀Ⓐ
X（送出：列块 q 的第 j 个，取 tile j、j + 32、…；4 个 wave 轮流取单元）
  wave 0 有界等待完成计数：列块 0 与列块 q 都达到 952（系统级读）→ b ◀Ⓐ
  → 读 tile 0 的 loc（系统级）→ 等 → 逐槽取行号、发读 tile 0 的 routes 行（系统级）| 读 tile 1 的 loc
  for 本 WG 的每个 tile i
    等本 tile 的行 → 按槽号序 f32 相加 → 舍入 bf16 → 发读下一 tile 的行 | 再下一 tile 的 loc → 写穿 owner 的收件箱
    → [每 4 个 tile，及最后一个] 读这批 tile 的 epoch → 等写落地 → b → 线程 t &lt; 4 在第 t 个 tile 的 owner 置 RS = epoch ◀Ⓐ
Y（相加：列块 q 的第 j 个；只管归本卡的 tile，每 2 个一组） ◀Ⓐ
  读这组的 epoch → wave 0 有界等待本卡旗里这组 8·2 个 RS 到本次 epoch（超时记中毒）→ b ◀Ⓐ
  → 发读第一个 tile 的 8 份 partial（本卡收件箱，系统级）
  → for 组里的每个 tile：等 → 按卡号序 f32 相加 → 舍入 bf16 → [还有下一个] 发读它的 8 份 → 写本卡 out → 写穿其余各卡 landing
  → 读 epoch → 等写落地 → b → 线程 t &lt; 2 在其余各卡置 AG = epoch（中毒时带中毒位）→ 存回 epoch ◀Ⓐ
gather（第二个 kernel）
  WG 0 先把各列块的完成计数清零（系统级写）
  for 每 4 个 item（列块, tile），跳过归本卡的
    读 epoch → wave 0 有界等待本卡旗里的 AG 到本次 epoch（读到中毒位就置错误位）→ b
    → 先发读 landing 的全部行（系统级）→ 再全部写进 out → 存回 epoch</pre></details></td></tr>
<tr><td>prefill</td><td>Pro AR M ≥ 3585：14 个 512 列的列块，X / Y 每列块 32 / 16（M &gt; 8192 为 48 / 24）</td><td>2（LDS）</td><td>162 → 3（C_s 172 → 2）</td><td>24 KiB</td><td>C：同 3.4 D；X / Y：同上</td><td>4</td><td>1 → 2</td><td>1×4</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（prefill Down_tp） · 主路径</summary><pre>常量：W = 8；H 7168 = 14 个列块（每个 512 列）；每列块 768 个 C、X / Y 32 / 16 个（末块 256 / 128）；tile = 4 个 token；G_X / G_Y = 8 / 4
C（计算，列块 q）
  3.4 D 的计算体（空的排序块不计算，也照样往下走）→ 等写落地 → b → 线程 0 给列块 q 的完成计数原子加 1（设备级）
X（送出：列块 q 的第 j 个，取 tile j、j + 32、…；4 个 wave 轮流取单元）
  wave 0 有界等待完成计数：列块 0 与列块 q 都达到 768（系统级读）→ b
  → 读 tile 0 的 loc（系统级）→ 等 → 逐槽取行号、发读 tile 0 的 routes 行（系统级）| 读 tile 1 的 loc
  for 本 WG 的每个 tile i
    等本 tile 的行 → 按槽号序 f32 相加 → 舍入 bf16 → 发读下一 tile 的行 | 再下一 tile 的 loc → 写穿 owner 的收件箱
    → [每 8 个 tile，及最后一个] 读这批 tile 的 epoch → 等写落地 → b → 线程 t &lt; 8 在第 t 个 tile 的 owner 置 RS = epoch
Y（相加：列块 q 的第 j 个；只管归本卡的 tile，每 4 个一组）
  读这组的 epoch → wave 0 有界等待本卡旗里这组 8·4 个 RS 到本次 epoch（超时记中毒）→ b
  → 发读第一个 tile 的 8 份 partial（本卡收件箱，系统级）
  → for 组里的每个 tile：等 → 按卡号序 f32 相加 → 舍入 bf16 → [还有下一个] 发读它的 8 份 → 写本卡 out → 写穿其余各卡 landing
  → 读 epoch → 等写落地 → b → 线程 t &lt; 4 在其余各卡置 AG = epoch（中毒时带中毒位）→ 存回 epoch
gather（第二个 kernel）
  WG 0 先把各列块的完成计数清零（系统级写）
  for 每 4 个 item（列块, tile），跳过归本卡的
    读 epoch → wave 0 有界等待本卡旗里的 AG 到本次 epoch（读到中毒位就置错误位）→ b
    → 先发读 landing 的全部行（系统级）→ 再全部写进 out → 存回 epoch</pre></details></td></tr>
<tr><td>gather</td><td>两者的末步</td><td>8（wave 上限）</td><td>26–88 → 5–8</td><td>0</td><td>1 个 item（列块, tile），item 共 ≥ 2048 个时 4 个</td><td>4</td><td>1 → 8</td><td>1×4</td><td>轮流取 item 里的单元，把 landing 拷进 out</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（gather） · 主路径</summary><pre>常量：W = 8；H 7168 = 14 个列块（每个 512 列）；每列块 768 个 C、X / Y 32 / 16 个（末块 256 / 128）；tile = 4 个 token；G_X / G_Y = 8 / 4
C（计算，列块 q）
  3.4 D 的计算体（空的排序块不计算，也照样往下走）→ 等写落地 → b → 线程 0 给列块 q 的完成计数原子加 1（设备级）
X（送出：列块 q 的第 j 个，取 tile j、j + 32、…；4 个 wave 轮流取单元）
  wave 0 有界等待完成计数：列块 0 与列块 q 都达到 768（系统级读）→ b
  → 读 tile 0 的 loc（系统级）→ 等 → 逐槽取行号、发读 tile 0 的 routes 行（系统级）| 读 tile 1 的 loc
  for 本 WG 的每个 tile i
    等本 tile 的行 → 按槽号序 f32 相加 → 舍入 bf16 → 发读下一 tile 的行 | 再下一 tile 的 loc → 写穿 owner 的收件箱
    → [每 8 个 tile，及最后一个] 读这批 tile 的 epoch → 等写落地 → b → 线程 t &lt; 8 在第 t 个 tile 的 owner 置 RS = epoch
Y（相加：列块 q 的第 j 个；只管归本卡的 tile，每 4 个一组）
  读这组的 epoch → wave 0 有界等待本卡旗里这组 8·4 个 RS 到本次 epoch（超时记中毒）→ b
  → 发读第一个 tile 的 8 份 partial（本卡收件箱，系统级）
  → for 组里的每个 tile：等 → 按卡号序 f32 相加 → 舍入 bf16 → [还有下一个] 发读它的 8 份 → 写本卡 out → 写穿其余各卡 landing
  → 读 epoch → 等写落地 → b → 线程 t &lt; 4 在其余各卡置 AG = epoch（中毒时带中毒位）→ 存回 epoch
gather（第二个 kernel）
  WG 0 先把各列块的完成计数清零（系统级写）
  for 每 4 个 item（列块, tile），跳过归本卡的
    读 epoch → wave 0 有界等待本卡旗里的 AG 到本次 epoch（读到中毒位就置错误位）→ b
    → 先发读 landing 的全部行（系统级）→ 再全部写进 out → 存回 epoch</pre></details></td></tr>
</tbody>
</table>

  - grid = 列块数 × C 数 + (列块数 − 1)·(`n_X` + `n_Y`) + 末块的 (`n_X` + `n_Y`)；每个列块的 C 数 = 排序块数的上界，取整到 8 个 XCD 的倍数；gather 的 grid = ⌈item 数 / 每 WG 的 item 数⌉。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Pro AR M1024（流式块 64） | 7 × 952 + 6 × (32 + 16) + (256 + 128) | 7336 | 1 | 约 24 轮 |
  | Pro AR M4096（prefill） | 14 × 768 + 13 × (32 + 16) + (256 + 128) | 11760 | 2 | 约 19 轮 |
  | 同上的 gather（14336 个 item，每 WG 4 个） | 3584 | 3584 | 8 | 约 1.5 轮 |

  - WG 按编号启动：列块 `q` 的 X、Y 插在列块 `q+1` 的 C 中间（2/8、6/8 处；prefill M ≤ 8192 在 4/8 处与末尾），求和就与下一列块的计算同时进行，只有末块的求和与 gather 露在外面；tile 每 8 个 token（prefill 4 个）一个，轮流分给各卡当 owner；X 每做完 `G_X` 个 tile 置一次 RS，Y 每次等 `G_Y` 个 tile 的 RS（prefill 8 / 4，流式 4 / 2）。
- **数据放置**：`routes`、`loc` 在本卡，但 C 与 X 可能在不同 XCD 上，所以也写穿；各卡的 partial 写进 owner 的收件箱；X、Y、gather 不用 LDS。
- **流水线**（四种角色各一段；epoch 旗分 RS / AG 两面；下图是 Pro AR M4096 的 prefill）：

```text
常量：W = 8；H 7168 = 14 个列块（每个 512 列）；每列块 768 个 C、X / Y 32 / 16 个（末块 256 / 128）；tile = 4 个 token；G_X / G_Y = 8 / 4
C（计算，列块 q）
  3.4 D 的计算体（空的排序块不计算，也照样往下走）→ 等写落地 → b → 线程 0 给列块 q 的完成计数原子加 1（设备级）
X（送出：列块 q 的第 j 个，取 tile j、j + 32、…；4 个 wave 轮流取单元）
  wave 0 有界等待完成计数：列块 0 与列块 q 都达到 768（系统级读）→ b
  → 读 tile 0 的 loc（系统级）→ 等 → 逐槽取行号、发读 tile 0 的 routes 行（系统级）| 读 tile 1 的 loc
  for 本 WG 的每个 tile i
    等本 tile 的行 → 按槽号序 f32 相加 → 舍入 bf16 → 发读下一 tile 的行 | 再下一 tile 的 loc → 写穿 owner 的收件箱
    → [每 8 个 tile，及最后一个] 读这批 tile 的 epoch → 等写落地 → b → 线程 t < 8 在第 t 个 tile 的 owner 置 RS = epoch
Y（相加：列块 q 的第 j 个；只管归本卡的 tile，每 4 个一组）
  读这组的 epoch → wave 0 有界等待本卡旗里这组 8·4 个 RS 到本次 epoch（超时记中毒）→ b
  → 发读第一个 tile 的 8 份 partial（本卡收件箱，系统级）
  → for 组里的每个 tile：等 → 按卡号序 f32 相加 → 舍入 bf16 → [还有下一个] 发读它的 8 份 → 写本卡 out → 写穿其余各卡 landing
  → 读 epoch → 等写落地 → b → 线程 t < 4 在其余各卡置 AG = epoch（中毒时带中毒位）→ 存回 epoch
gather（第二个 kernel）
  WG 0 先把各列块的完成计数清零（系统级写）
  for 每 4 个 item（列块, tile），跳过归本卡的
    读 epoch → wave 0 有界等待本卡旗里的 AG 到本次 epoch（读到中毒位就置错误位）→ b
    → 先发读 landing 的全部行（系统级）→ 再全部写进 out → 存回 epoch
```

记号：C / X / Y = 计算 / 送出 / 相加三种 WG；`→` 必要先后；`|` 穿插；`b` = WG barrier；RS / AG = 两种旗（partial 已送到 owner / 和已写回）；「等写落地」= 等本 wave 的读写全部完成；`[条件]` = 只在条件成立时做。流式 `Down_tp` 的差别见 Ⓐ。

阶段时间线：

```text
计算 WG | C(0) ………… | C(1) ………………… | C(2) ………………… | … | C(S−1) ……… |
求和 WG |              | X(0) ……  Y(0) …… | X(1) ……  Y(1) …… | … | X(S−2) Y(S−2) | X(S−1) Y(S−1)（露在外面）|
第二个 kernel                                                                        | gather：等 AG，拷 landing → out |
```

<details><summary>Ⓐ 流式 · Pro AR 的流式 Down_tp（stream 档 M 833–3584）：7 个 1024 列的列块，C 用 3.4 B 块 64 的计算体（每个排序块 2 个 C，各 512 列），tile 8 个 token，X 每 4 个 tile 置一次 RS、Y 每次等 2 个 tile；下图常量取 M1024</summary>

```diff
~ 「H 7168 = 14 个列块（每个 512 列）；每列块 768 个 C、X / Y 32 / 16 个（末块 256 / 128）；tile = 4 个 token；G_X / G_Y = 8 / 4」→「H 7168 = 7 个列块（每个 1024 列）；M1024：每列块 952 个 C（每个排序块 2 个，各 512 列）、X / Y 32 / 16 个（末块 256 / 128）；tile = 8 个 token；G_X / G_Y = 4 / 2」
~ 「3.4 D 的计算体」→「3.4 B 块 64 的计算体（一个排序块 × 512 列）」
~ 「都达到 768」→「都达到 952」
~ 「[每 8 个 tile，及最后一个]」→「[每 4 个 tile，及最后一个]」
~ 「线程 t < 8 在第 t 个 tile 的 owner 置 RS」→「线程 t < 4 在第 t 个 tile 的 owner 置 RS」
~ 「每 4 个一组」→「每 2 个一组」
~ 「这组 8·4 个 RS」→「这组 8·2 个 RS」
~ 「线程 t < 4 在其余各卡置 AG」→「线程 t < 2 在其余各卡置 AG」
```

</details>

- **关键设计**：Down 后单独求和时通信露出 12–21%，藏进 Down 的列块后 M ≥ 4096 藏住其中的 28–61%。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **不会死锁**：被等方在 grid 里排在前面：X 等的 C 编号更小，Y 等的 X 是各卡同号；gather 是第二个 kernel。
- **X 为什么还等列块 0**：prefill 版列块 0 的 C 收尾时把本块各路由的排序行号再写进 `loc`（3.4 D），X 读 `loc`，所以等列块 0 算完；`loc` 现在由前端排序时写好，这次重写与这一等都已多余。流式版的 C 不写 `loc`，等列块 0 纯属多余，只因 X 的代码两版共用。去掉它要改 kernel 并实测，没做（以前的文档记过同一结论）。
- **X / Y 插在哪**：prefill M ≤ 8192 是计算受限，求和往后放（4/8 与末尾）；更大 M X / Y 增到 48 / 24。流式 `Down_tp` 对 `moesum_lamport` 的交叉点见 1.4 折叠。
- **跨调用不覆盖**：非 owner 下次写 owner 的收件箱之前，本次 kernel 必已等到 owner 的 AG 旗（owner 读完收件箱才发）；owner 下次写某卡的 landing 之前，必已收到那张卡下次的 RS（那张卡拷完本次 landing 才发）；旗槽按（列块，tile）固定。
- Pro 的流式 `Down_tp` 块 64：激活读进寄存器、常驻，257 个寄存器（含累加寄存器）→ 每 SIMD 1 个 wave，LDS 32.5 KiB。
- 实测（Pro AR，逐 kernel）：流式 `Down_tp` M1024 288.9 µs（对照的 Down + 拷贝 + all-reduce 共 297.3 µs）；prefill M4096 641.2 µs（对照 Down 338.2 + 路由求和 124.6 + RCCL all-reduce 392.5 µs）。

</details>

#### D. prefill 的全收集与推送

- **用在哪**：w2h 族 DP 的 prefill 档（Flash `M_r` ≥ 1121、MTP ≥ 961、Pro ≥ 577）的整条流程：x 与 `mid` 由 SDMA 全收集，Down 按列组算本卡列，每个列组的对端 token 和推给 home 卡，Y 拼列、加 shared。标签见 [README 3.1](README.md#31-分档与跨卡求和) 的路径表。
- **输入 → 输出**：本卡 `x` 行与路由 → 每卡收齐 `W` 张卡的 `mid`（落地槽，按排序行；排序是确定性的，各卡排序行号相同）→ 本卡列的全部路由（3.4 E）→ 按 token 加 → 推给 home 卡 → home 写 `out` `[M_r, H]`：卡 q 推来的块就是 home 卡 token 在卡 q 那 `H`/`W` 列的最终和（拼列，不是跨卡相加），每列再 f32 加本地 shared、舍入一次。
- **任务划分**（按 kernel，一行一个）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>x 定序 <code>xag_order</code></td><td>本卡行量化之后</td><td>全卡 1 个 WG</td><td>47 → 8（MTP 32）</td><td>2.1 KiB</td><td>本卡全部 token</td><td>16</td><td>4</td><td>不按输出切</td><td>每线程每轮 4 个 token</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP · 主路径</summary><pre>常量：W = 4，M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）；本卡 1280 列 = 5 个 256 列块，分 2 个列组（列块 0–3、4）；3 条 SDMA 队列
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号（稳定）排序 → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存）
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；3 条队列各写：每段 [POLL 段计数 = 5 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e
  → Gate/Up（3.2 G）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 B）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down（3.4 E）：每项读行之前等它各行所在段在各对端的段旗
    → X：对端卡每个 token 的 6 条路由行 × 路由权重（Down 已乘组 scale），按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块
    → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = e]
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 3 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared
SDMA（3 条队列，各到一张对端卡；队列内按序）
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details><details><summary>完整流程 · Pro DP · 主路径 + Ⓐ Pro</summary><pre>常量：W = 8，M_r = 4096（全部 32768 个 token）；本卡 896 列 = 3 个 256 列块 + 1 个 128 列块，分 2 个列组；7 条 SDMA 队列 ◀Ⓐ
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号（稳定）排序 → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：7 条队列各写 [COPY 576 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存） ◀Ⓐ
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；7 条队列各写：每段 [POLL 段计数 = 3 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e ◀Ⓐ
  → Gate/Up（3.2 G）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 B）
  for 列组 g = 0 … 1（256 列块 0–2 / 128 列块 6） ◀Ⓐ
    Down（3.4 E）：每项读行之前等它各行所在段在各对端的段旗
    → [g = 0] 侧流等本组 Down 的事件 → 侧流上 X 与推送 0（排在 shared Down GEMM 之后），与列组 1 的 Down 并行 ◀Ⓐ
    → [g = 1] 主流等侧流 → X → 推送 1 ◀Ⓐ
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 7 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared ◀Ⓐ
SDMA（7 条队列，各到一张对端卡；队列内按序） ◀Ⓐ
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details></td></tr>
<tr><td>x 全收集发包 <code>w2h_xsend</code></td><td>定序、按序排好之后</td><td>全卡 1 个 WG</td><td>30 → 8</td><td>0</td><td><code>W</code> − 1 条 SDMA 队列 × 本卡行的各段</td><td><code>W</code></td><td>1 / 2</td><td>不按输出切</td><td>wave k（k &lt; <code>W</code> − 1）给到 rank + 1 + k 号卡的队列写包</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP · 主路径</summary><pre>常量：W = 4，M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）；本卡 1280 列 = 5 个 256 列块，分 2 个列组（列块 0–3、4）；3 条 SDMA 队列
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号（稳定）排序 → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存）
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；3 条队列各写：每段 [POLL 段计数 = 5 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e
  → Gate/Up（3.2 G）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 B）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down（3.4 E）：每项读行之前等它各行所在段在各对端的段旗
    → X：对端卡每个 token 的 6 条路由行 × 路由权重（Down 已乘组 scale），按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块
    → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = e]
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 3 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared
SDMA（3 条队列，各到一张对端卡；队列内按序）
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details><details><summary>完整流程 · Pro DP · 主路径 + Ⓐ Pro</summary><pre>常量：W = 8，M_r = 4096（全部 32768 个 token）；本卡 896 列 = 3 个 256 列块 + 1 个 128 列块，分 2 个列组；7 条 SDMA 队列 ◀Ⓐ
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号（稳定）排序 → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：7 条队列各写 [COPY 576 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存） ◀Ⓐ
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；7 条队列各写：每段 [POLL 段计数 = 3 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e ◀Ⓐ
  → Gate/Up（3.2 G）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 B）
  for 列组 g = 0 … 1（256 列块 0–2 / 128 列块 6） ◀Ⓐ
    Down（3.4 E）：每项读行之前等它各行所在段在各对端的段旗
    → [g = 0] 侧流等本组 Down 的事件 → 侧流上 X 与推送 0（排在 shared Down GEMM 之后），与列组 1 的 Down 并行 ◀Ⓐ
    → [g = 1] 主流等侧流 → X → 推送 1 ◀Ⓐ
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 7 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared ◀Ⓐ
SDMA（7 条队列，各到一张对端卡；队列内按序） ◀Ⓐ
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details></td></tr>
<tr><td><code>mid</code> 全收集发包 <code>w2h_send</code></td><td>Gate/Up 之前</td><td>全卡 1 个 WG</td><td>44 → 8</td><td>0</td><td><code>W</code> − 1 条队列 × 全部段</td><td><code>W</code></td><td>1 / 2</td><td>不按输出切</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP · 主路径</summary><pre>常量：W = 4，M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）；本卡 1280 列 = 5 个 256 列块，分 2 个列组（列块 0–3、4）；3 条 SDMA 队列
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号（稳定）排序 → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存）
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；3 条队列各写：每段 [POLL 段计数 = 5 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e
  → Gate/Up（3.2 G）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 B）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down（3.4 E）：每项读行之前等它各行所在段在各对端的段旗
    → X：对端卡每个 token 的 6 条路由行 × 路由权重（Down 已乘组 scale），按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块
    → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = e]
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 3 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared
SDMA（3 条队列，各到一张对端卡；队列内按序）
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details><details><summary>完整流程 · Pro DP · 主路径 + Ⓐ Pro</summary><pre>常量：W = 8，M_r = 4096（全部 32768 个 token）；本卡 896 列 = 3 个 256 列块 + 1 个 128 列块，分 2 个列组；7 条 SDMA 队列 ◀Ⓐ
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号（稳定）排序 → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：7 条队列各写 [COPY 576 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存） ◀Ⓐ
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；7 条队列各写：每段 [POLL 段计数 = 3 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e ◀Ⓐ
  → Gate/Up（3.2 G）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 B）
  for 列组 g = 0 … 1（256 列块 0–2 / 128 列块 6） ◀Ⓐ
    Down（3.4 E）：每项读行之前等它各行所在段在各对端的段旗
    → [g = 0] 侧流等本组 Down 的事件 → 侧流上 X 与推送 0（排在 shared Down GEMM 之后），与列组 1 的 Down 并行 ◀Ⓐ
    → [g = 1] 主流等侧流 → X → 推送 1 ◀Ⓐ
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 7 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared ◀Ⓐ
SDMA（7 条队列，各到一张对端卡；队列内按序） ◀Ⓐ
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details></td></tr>
<tr><td>切行 tile <code>lm_tiles</code></td><td>Gate/Up 之后</td><td>全卡 1 个 WG</td><td>15 → 8</td><td>6.0 KiB（MTP 3.0）</td><td>全部排序块</td><td>4</td><td>1</td><td>不按输出切</td><td>每线程几个排序块</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP · 主路径</summary><pre>常量：W = 4，M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）；本卡 1280 列 = 5 个 256 列块，分 2 个列组（列块 0–3、4）；3 条 SDMA 队列
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号（稳定）排序 → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存）
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；3 条队列各写：每段 [POLL 段计数 = 5 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e
  → Gate/Up（3.2 G）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 B）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down（3.4 E）：每项读行之前等它各行所在段在各对端的段旗
    → X：对端卡每个 token 的 6 条路由行 × 路由权重（Down 已乘组 scale），按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块
    → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = e]
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 3 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared
SDMA（3 条队列，各到一张对端卡；队列内按序）
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details><details><summary>完整流程 · Pro DP · 主路径 + Ⓐ Pro</summary><pre>常量：W = 8，M_r = 4096（全部 32768 个 token）；本卡 896 列 = 3 个 256 列块 + 1 个 128 列块，分 2 个列组；7 条 SDMA 队列 ◀Ⓐ
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号（稳定）排序 → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：7 条队列各写 [COPY 576 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存） ◀Ⓐ
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；7 条队列各写：每段 [POLL 段计数 = 3 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e ◀Ⓐ
  → Gate/Up（3.2 G）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 B）
  for 列组 g = 0 … 1（256 列块 0–2 / 128 列块 6） ◀Ⓐ
    Down（3.4 E）：每项读行之前等它各行所在段在各对端的段旗
    → [g = 0] 侧流等本组 Down 的事件 → 侧流上 X 与推送 0（排在 shared Down GEMM 之后），与列组 1 的 Down 并行 ◀Ⓐ
    → [g = 1] 主流等侧流 → X → 推送 1 ◀Ⓐ
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 7 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared ◀Ⓐ
SDMA（7 条队列，各到一张对端卡；队列内按序） ◀Ⓐ
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details></td></tr>
<tr><td>求和 X <code>route_sum_h_wt_rs_c*</code></td><td>每个列组一个，紧跟它的 Down；只算对端卡的 token</td><td>8（wave 上限）</td><td>63 → 8（MTP 45）</td><td>0</td><td>每线程一个 token 的 8 列，一轮 256 个线程、跨步取</td><td>4</td><td>1 → 8</td><td>不按输出切</td><td>每 lane 8 列，跨步循环</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP · 主路径</summary><pre>常量：W = 4，M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）；本卡 1280 列 = 5 个 256 列块，分 2 个列组（列块 0–3、4）；3 条 SDMA 队列
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号（稳定）排序 → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存）
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；3 条队列各写：每段 [POLL 段计数 = 5 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e
  → Gate/Up（3.2 G）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 B）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down（3.4 E）：每项读行之前等它各行所在段在各对端的段旗
    → X：对端卡每个 token 的 6 条路由行 × 路由权重（Down 已乘组 scale），按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块
    → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = e]
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 3 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared
SDMA（3 条队列，各到一张对端卡；队列内按序）
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details><details><summary>完整流程 · Pro DP · 主路径 + Ⓐ Pro</summary><pre>常量：W = 8，M_r = 4096（全部 32768 个 token）；本卡 896 列 = 3 个 256 列块 + 1 个 128 列块，分 2 个列组；7 条 SDMA 队列 ◀Ⓐ
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号（稳定）排序 → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：7 条队列各写 [COPY 576 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存） ◀Ⓐ
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；7 条队列各写：每段 [POLL 段计数 = 3 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e ◀Ⓐ
  → Gate/Up（3.2 G）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 B）
  for 列组 g = 0 … 1（256 列块 0–2 / 128 列块 6） ◀Ⓐ
    Down（3.4 E）：每项读行之前等它各行所在段在各对端的段旗
    → [g = 0] 侧流等本组 Down 的事件 → 侧流上 X 与推送 0（排在 shared Down GEMM 之后），与列组 1 的 Down 并行 ◀Ⓐ
    → [g = 1] 主流等侧流 → X → 推送 1 ◀Ⓐ
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 7 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared ◀Ⓐ
SDMA（7 条队列，各到一张对端卡；队列内按序） ◀Ⓐ
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details></td></tr>
<tr><td>推送 <code>w2h_push[_g1]</code></td><td>每个列组一个，紧跟它的 X</td><td>全卡 1 个 WG</td><td>16 → 8</td><td>0</td><td><code>W</code> − 1 条队列 × 本组列的 <code>W</code> − 1 个 home 块（每块按 4 MiB 分包）</td><td><code>W</code></td><td>1 / 2</td><td>不按输出切</td><td>wave k 给第 k 条队列写包</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP · 主路径</summary><pre>常量：W = 4，M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）；本卡 1280 列 = 5 个 256 列块，分 2 个列组（列块 0–3、4）；3 条 SDMA 队列
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号（稳定）排序 → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存）
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；3 条队列各写：每段 [POLL 段计数 = 5 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e
  → Gate/Up（3.2 G）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 B）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down（3.4 E）：每项读行之前等它各行所在段在各对端的段旗
    → X：对端卡每个 token 的 6 条路由行 × 路由权重（Down 已乘组 scale），按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块
    → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = e]
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 3 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared
SDMA（3 条队列，各到一张对端卡；队列内按序）
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details><details><summary>完整流程 · Pro DP · 主路径 + Ⓐ Pro</summary><pre>常量：W = 8，M_r = 4096（全部 32768 个 token）；本卡 896 列 = 3 个 256 列块 + 1 个 128 列块，分 2 个列组；7 条 SDMA 队列 ◀Ⓐ
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号（稳定）排序 → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：7 条队列各写 [COPY 576 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存） ◀Ⓐ
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；7 条队列各写：每段 [POLL 段计数 = 3 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e ◀Ⓐ
  → Gate/Up（3.2 G）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 B）
  for 列组 g = 0 … 1（256 列块 0–2 / 128 列块 6） ◀Ⓐ
    Down（3.4 E）：每项读行之前等它各行所在段在各对端的段旗
    → [g = 0] 侧流等本组 Down 的事件 → 侧流上 X 与推送 0（排在 shared Down GEMM 之后），与列组 1 的 Down 并行 ◀Ⓐ
    → [g = 1] 主流等侧流 → X → 推送 1 ◀Ⓐ
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 7 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared ◀Ⓐ
SDMA（7 条队列，各到一张对端卡；队列内按序） ◀Ⓐ
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details></td></tr>
<tr><td>相加 Y <code>hsplit_y</code></td><td>最后一次推送之后</td><td>7（寄存器）</td><td>72 → 7（MTP 55 → 8）</td><td>0</td><td>先本卡 token 的本卡列（同 X 的路由和 + shared），再逐列组：本卡 token 的 8 列 × <code>W</code> − 1 个对端</td><td>4</td><td>1 → 7</td><td>不按输出切</td><td>每 lane 8 列，跨步循环；每组前 wave 0 等旗</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP · 主路径</summary><pre>常量：W = 4，M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）；本卡 1280 列 = 5 个 256 列块，分 2 个列组（列块 0–3、4）；3 条 SDMA 队列
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号（稳定）排序 → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存）
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；3 条队列各写：每段 [POLL 段计数 = 5 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e
  → Gate/Up（3.2 G）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 B）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down（3.4 E）：每项读行之前等它各行所在段在各对端的段旗
    → X：对端卡每个 token 的 6 条路由行 × 路由权重（Down 已乘组 scale），按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块
    → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = e]
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 3 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared
SDMA（3 条队列，各到一张对端卡；队列内按序）
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details><details><summary>完整流程 · Pro DP · 主路径 + Ⓐ Pro</summary><pre>常量：W = 8，M_r = 4096（全部 32768 个 token）；本卡 896 列 = 3 个 256 列块 + 1 个 128 列块，分 2 个列组；7 条 SDMA 队列 ◀Ⓐ
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号（稳定）排序 → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：7 条队列各写 [COPY 576 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存） ◀Ⓐ
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；7 条队列各写：每段 [POLL 段计数 = 3 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e ◀Ⓐ
  → Gate/Up（3.2 G）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 B）
  for 列组 g = 0 … 1（256 列块 0–2 / 128 列块 6） ◀Ⓐ
    Down（3.4 E）：每项读行之前等它各行所在段在各对端的段旗
    → [g = 0] 侧流等本组 Down 的事件 → 侧流上 X 与推送 0（排在 shared Down GEMM 之后），与列组 1 的 Down 并行 ◀Ⓐ
    → [g = 1] 主流等侧流 → X → 推送 1 ◀Ⓐ
  → 等侧流（本地 shared）→ Y：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再 for 列组 g = 0 … 1：wave 0 有界等待 7 张对端卡的推送旗 g → out[本卡 token, 本组列] = 推来的和 + shared ◀Ⓐ
SDMA（7 条队列，各到一张对端卡；队列内按序） ◀Ⓐ
  x 的各段 → mid 的各段（POLL 到齐才拷）→ 推送 0 → 推送 1</pre></details></td></tr>
</tbody>
</table>

  - grid = 发包、推送、定序、切行 tile 各 1 个 WG；X、Y 各 4 × CU 数个 WG（MI300X 1216，与 `M` 无关）；Gate/Up 与 Down 见 3.2 G、3.4 E。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Flash `M_r` 8192 的 X，列组 0（1024 列） | 1216 | 1216 | 4 | 一轮；每个线程约 10 次（3 张对端卡的 24576 个 token × 128 个 8 列） |
  | Flash `M_r` 8192 的 Y | 1216 | 1216 | 4 | 一轮 |

- **数据放置**：落地槽、段计数与旗、推送落地块都在对称工作区（不缓存）；落地槽每卡 `W` 个槽，按 64 个排序行一块（块内 64 行 FP8 后接 [组][64 行] 的 f32 组 scale），一段是连续字节、一次 SDMA 拷贝；X 的结果先写进本卡常驻的 stage（写穿），推送从它拷走；shared 与 C 共用一块 `routes`（侧流的 shared Down GEMM 写它后面的 `M_r` 行，Y 当 shared 读）。
- **流水线**（主流按序发 kernel；SDMA 与主流并行；下图是 Flash `M_r` 8192）：

```text
常量：W = 4，M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）；本卡 1280 列 = 5 个 256 列块，分 2 个列组（列块 0–3、4）；3 条 SDMA 队列
主流
  本卡行量化（3.3）→ x 定序：本卡 token 按最小 routed expert 号（稳定）排序 → 各卡的行表与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行（一次 torch 的索引拷贝，把本卡 FP8 行按定序拷进发包的暂存区；不是本目录的 kernel，没有标签）
  → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端收件箱本卡的槽，FENCE 对端 x 旗 = (e, 已到行数)]…（e = 存的 epoch + 1，此时还不存）
  → 入口（3.1 A Ⓒ，只推 scale 与路由）→ 确定性排序（两次 launch，3.1 B）
  → mid 全收集发包：e = 存的 epoch + 1、清零段计数；3 条队列各写：每段 [POLL 段计数 = 5 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = e]，写完存回 e
  → Gate/Up（3.2 G）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗）；收尾按 1×128 组量化写进本卡槽，项写完给它覆盖的每块所在段计数加 1
  → 切行 tile → 记事件（放行侧流的 shared Down GEMM，3.6 B）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down（3.4 E）：每项读行之前等它各行所在段在各对端的段旗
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

- **等待与重叠**：x 全收集与入口、排序同时进行；Gate/Up 每项只等它的 expert 要的 x 行（3.2 G），所以排序后就起步、与链路受限的拷贝重叠；`mid` 全收集按段压在 Gate/Up 下；Down 每项读行前等这些行所在段的段旗，先到的段先算；推送 0 的拷贝压在列组 1 的 Down + X 下；Y 先算本卡 token 的本卡列，再逐列组等推送旗。
- **关键设计**：跨卡只推本卡列的 token 和（Flash `M_r` 8192 每链 21 MB），全收集藏在 Gate/Up 下：Flash `M_r` 8192 整层 0.931×、背靠背 0.933×、能量 0.927×（同窗对 `Down_tp` 版）。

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
- **组 scale 对行 scale**（同窗 3 份，层内）：`M_r` 8192 bench 0.990×、背靠背 0.973×、能量 0.979×；现行整体（1×128、排序两次 launch、Down 整轮、列组 4 / 1）对行 scale 版配一次 launch 的排序、列组 3 / 1 / 1：8192 bench 0.953×、背靠背 0.937×。
- **前端是瓶颈**（Pro `M_r` 4096）：前端约 0.6–0.9 ms 受 x 全收集限（每个对端约 29 MB）；把入口与 shared 链挪前、挪后的三种排法都更慢。

</details>

#### E. stream 档 DP 的全收集与推送

- **用在哪**：w2h 族 DP 的 stream 档（Flash `M_r` 5–1120、MTP 5–960、Pro 3–576）的整条流程：入口并排序（3.1 A）→ Gate/Up 收尾量化、SDMA 边算边全收集 `mid`（3.2 D）→ Down H（3.4 C）→ 路由和 X `a8w4_route_sum_h_s` → 推送 `a8w4_w2h_push` → 相加 Y `a8w4_hsplit_y_s`；小批同样走 X → 推送 → Y。
- **输入 → 输出**：同 3.5 D，按紧凑行落地、只一次推送（stream 档一次推本卡全部列），shared 是末条路由（不在侧流）。
- **任务划分**（按 kernel；入口、Gate/Up 与 Down H 见各自的卡片）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>求和 X <code>route_sum_h_s</code></td><td>Down H 之后；只算对端卡的 token</td><td>8（wave 上限）</td><td>63 → 8（MTP 40）</td><td>0</td><td>每线程一个 token 的 8 列，跨步取</td><td>4</td><td>1 → 8</td><td>不按输出切</td><td>每 lane 8 列，跨步循环</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP · 主路径</summary><pre>常量：W = 4，M_r = 256（全部 1024 个 token × 7 条路由）；块 32，约 416 个非空排序块 = 13 段（每段 32 块）；本卡 1280 列；3 条 SDMA 队列
主流
  入口并确定性排序（3.1 A）：推的 WG 先写穿本卡路由、置路由旗，再量化本卡 x 行、整行写穿各卡收件箱；排序 WG 等齐路由旗 → 确定性排序 → 写每块的紧凑起点；排序 WG 0 清零段计数
  → Gate/Up（3.2 D）：发包 WG 取 e = 存的 epoch + 1，写 3 条队列的包：每段 [POLL 段计数 = 9 × 段内块数 → COPY 本卡槽里这段的紧凑行 → FENCE 对端段旗 = e]，写完存回 e；
     计算 WG 收尾按 1×128 组量化，FP8 与组 scale 按紧凑行写穿进本卡落地槽 → 段计数 + 1
  → Down H（3.4 C）：每块等 3 张对端「下一块所在段」的段旗 → 本卡列 → routes [行, 1280]
  → X：对端卡每个 token 的 7 条路由行按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块（本卡 token 留给 Y）
  → 推送：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 = e]
  → Y：本卡 token 的本卡列 = 7 条路由行之和 → out；wave 0 有界等待 3 张对端卡的推送旗 → b → 推来的列写进 out
SDMA（3 条队列，各到一张对端卡；队列内按序）
  全收集的各段（POLL 到齐才拷）→ 推送</pre></details><details><summary>完整流程 · Pro DP · 主路径 + Ⓐ Pro</summary><pre>常量：W = 8，M_r = 128（全部 1024 个 token × 7 条路由）；块 32；本卡 896 列；7 条 SDMA 队列 ◀Ⓐ
主流
  入口并确定性排序（3.1 A）：推的 WG 先写穿本卡路由、置路由旗，再量化本卡 x 行、整行写穿各卡收件箱；排序 WG 等齐路由旗 → 确定性排序 → 写每块的紧凑起点；排序 WG 0 清零段计数
  → Gate/Up（3.2 D）：发包 WG 取 e = 存的 epoch + 1，写 7 条队列的包：每段 [POLL 段计数 = 6 × 段内块数 → COPY 本卡槽里这段的紧凑行 → FENCE 对端段旗 = e]，写完存回 e； ◀Ⓐ
     计算 WG 收尾按 1×128 组量化，FP8 与组 scale 按紧凑行写穿进本卡落地槽 → 段计数 + 1
  → Down H（3.4 C）：每块等 7 张对端「下一块所在段」的段旗 → 本卡列 → routes [行, 896] ◀Ⓐ
  → X：对端卡每个 token 的 7 条路由行按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块（本卡 token 留给 Y）
  → 推送：7 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 = e] ◀Ⓐ
  → Y：本卡 token 的本卡列 = 7 条路由行之和 → out；wave 0 有界等待 7 张对端卡的推送旗 → b → 推来的列写进 out ◀Ⓐ
SDMA（7 条队列，各到一张对端卡；队列内按序） ◀Ⓐ
  全收集的各段（POLL 到齐才拷）→ 推送</pre></details></td></tr>
<tr><td>推送 <code>w2h_push</code></td><td>X 之后</td><td>全卡 1 个 WG</td><td>16 → 8</td><td>0</td><td><code>W</code> − 1 条队列 × 本卡列的 <code>W</code> − 1 个 home 块</td><td><code>W</code></td><td>1 / 2</td><td>不按输出切</td><td>wave k 给第 k 条队列写包</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP · 主路径</summary><pre>常量：W = 4，M_r = 256（全部 1024 个 token × 7 条路由）；块 32，约 416 个非空排序块 = 13 段（每段 32 块）；本卡 1280 列；3 条 SDMA 队列
主流
  入口并确定性排序（3.1 A）：推的 WG 先写穿本卡路由、置路由旗，再量化本卡 x 行、整行写穿各卡收件箱；排序 WG 等齐路由旗 → 确定性排序 → 写每块的紧凑起点；排序 WG 0 清零段计数
  → Gate/Up（3.2 D）：发包 WG 取 e = 存的 epoch + 1，写 3 条队列的包：每段 [POLL 段计数 = 9 × 段内块数 → COPY 本卡槽里这段的紧凑行 → FENCE 对端段旗 = e]，写完存回 e；
     计算 WG 收尾按 1×128 组量化，FP8 与组 scale 按紧凑行写穿进本卡落地槽 → 段计数 + 1
  → Down H（3.4 C）：每块等 3 张对端「下一块所在段」的段旗 → 本卡列 → routes [行, 1280]
  → X：对端卡每个 token 的 7 条路由行按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块（本卡 token 留给 Y）
  → 推送：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 = e]
  → Y：本卡 token 的本卡列 = 7 条路由行之和 → out；wave 0 有界等待 3 张对端卡的推送旗 → b → 推来的列写进 out
SDMA（3 条队列，各到一张对端卡；队列内按序）
  全收集的各段（POLL 到齐才拷）→ 推送</pre></details><details><summary>完整流程 · Pro DP · 主路径 + Ⓐ Pro</summary><pre>常量：W = 8，M_r = 128（全部 1024 个 token × 7 条路由）；块 32；本卡 896 列；7 条 SDMA 队列 ◀Ⓐ
主流
  入口并确定性排序（3.1 A）：推的 WG 先写穿本卡路由、置路由旗，再量化本卡 x 行、整行写穿各卡收件箱；排序 WG 等齐路由旗 → 确定性排序 → 写每块的紧凑起点；排序 WG 0 清零段计数
  → Gate/Up（3.2 D）：发包 WG 取 e = 存的 epoch + 1，写 7 条队列的包：每段 [POLL 段计数 = 6 × 段内块数 → COPY 本卡槽里这段的紧凑行 → FENCE 对端段旗 = e]，写完存回 e； ◀Ⓐ
     计算 WG 收尾按 1×128 组量化，FP8 与组 scale 按紧凑行写穿进本卡落地槽 → 段计数 + 1
  → Down H（3.4 C）：每块等 7 张对端「下一块所在段」的段旗 → 本卡列 → routes [行, 896] ◀Ⓐ
  → X：对端卡每个 token 的 7 条路由行按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块（本卡 token 留给 Y）
  → 推送：7 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 = e] ◀Ⓐ
  → Y：本卡 token 的本卡列 = 7 条路由行之和 → out；wave 0 有界等待 7 张对端卡的推送旗 → b → 推来的列写进 out ◀Ⓐ
SDMA（7 条队列，各到一张对端卡；队列内按序） ◀Ⓐ
  全收集的各段（POLL 到齐才拷）→ 推送</pre></details></td></tr>
<tr><td>相加 Y <code>hsplit_y_s</code></td><td>推送之后</td><td>8（wave 上限）</td><td>52 → 8（MTP 40）</td><td>0</td><td>先本卡 token 的本卡列，再推来的列</td><td>4</td><td>1 → 8</td><td>不按输出切</td><td>每 lane 8 列，跨步循环</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP DP · 主路径</summary><pre>常量：W = 4，M_r = 256（全部 1024 个 token × 7 条路由）；块 32，约 416 个非空排序块 = 13 段（每段 32 块）；本卡 1280 列；3 条 SDMA 队列
主流
  入口并确定性排序（3.1 A）：推的 WG 先写穿本卡路由、置路由旗，再量化本卡 x 行、整行写穿各卡收件箱；排序 WG 等齐路由旗 → 确定性排序 → 写每块的紧凑起点；排序 WG 0 清零段计数
  → Gate/Up（3.2 D）：发包 WG 取 e = 存的 epoch + 1，写 3 条队列的包：每段 [POLL 段计数 = 9 × 段内块数 → COPY 本卡槽里这段的紧凑行 → FENCE 对端段旗 = e]，写完存回 e；
     计算 WG 收尾按 1×128 组量化，FP8 与组 scale 按紧凑行写穿进本卡落地槽 → 段计数 + 1
  → Down H（3.4 C）：每块等 3 张对端「下一块所在段」的段旗 → 本卡列 → routes [行, 1280]
  → X：对端卡每个 token 的 7 条路由行按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块（本卡 token 留给 Y）
  → 推送：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 = e]
  → Y：本卡 token 的本卡列 = 7 条路由行之和 → out；wave 0 有界等待 3 张对端卡的推送旗 → b → 推来的列写进 out
SDMA（3 条队列，各到一张对端卡；队列内按序）
  全收集的各段（POLL 到齐才拷）→ 推送</pre></details><details><summary>完整流程 · Pro DP · 主路径 + Ⓐ Pro</summary><pre>常量：W = 8，M_r = 128（全部 1024 个 token × 7 条路由）；块 32；本卡 896 列；7 条 SDMA 队列 ◀Ⓐ
主流
  入口并确定性排序（3.1 A）：推的 WG 先写穿本卡路由、置路由旗，再量化本卡 x 行、整行写穿各卡收件箱；排序 WG 等齐路由旗 → 确定性排序 → 写每块的紧凑起点；排序 WG 0 清零段计数
  → Gate/Up（3.2 D）：发包 WG 取 e = 存的 epoch + 1，写 7 条队列的包：每段 [POLL 段计数 = 6 × 段内块数 → COPY 本卡槽里这段的紧凑行 → FENCE 对端段旗 = e]，写完存回 e； ◀Ⓐ
     计算 WG 收尾按 1×128 组量化，FP8 与组 scale 按紧凑行写穿进本卡落地槽 → 段计数 + 1
  → Down H（3.4 C）：每块等 7 张对端「下一块所在段」的段旗 → 本卡列 → routes [行, 896] ◀Ⓐ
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

- **数据放置**：落地槽每卡 `W` 槽、按紧凑行放（只放有效行）、行距取 16 B 的奇数倍（Flash / MTP 624 B、Pro 400 B）；段 = 32 个排序块；其余同 3.5 D。
- **流水线**（主流按序发 kernel；SDMA 与主流并行；下图是 Flash `M_r` 256、块 32）：

```text
常量：W = 4，M_r = 256（全部 1024 个 token × 7 条路由）；块 32，约 416 个非空排序块 = 13 段（每段 32 块）；本卡 1280 列；3 条 SDMA 队列
主流
  入口并确定性排序（3.1 A）：推的 WG 先写穿本卡路由、置路由旗，再量化本卡 x 行、整行写穿各卡收件箱；排序 WG 等齐路由旗 → 确定性排序 → 写每块的紧凑起点；排序 WG 0 清零段计数
  → Gate/Up（3.2 D）：发包 WG 取 e = 存的 epoch + 1，写 3 条队列的包：每段 [POLL 段计数 = 9 × 段内块数 → COPY 本卡槽里这段的紧凑行 → FENCE 对端段旗 = e]，写完存回 e；
     计算 WG 收尾按 1×128 组量化，FP8 与组 scale 按紧凑行写穿进本卡落地槽 → 段计数 + 1
  → Down H（3.4 C）：每块等 3 张对端「下一块所在段」的段旗 → 本卡列 → routes [行, 1280]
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

- **关键设计**：mid 走 SDMA、发包并进 Gate/Up：SDMA 不占 CU、比 CU 远端写省能量；跨卡只推本卡列的 token 和；Pro DP `M_r` 64 / 128 / 256 整层 0.945 / 0.904 / 0.846×（对 TP 排法的 stream 档）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **POLL 的轮询间隔**：发包 WG 的 SDMA POLL 会拖慢同时在跑的计算 WG 的权重流：小批 Gate/Up 仍慢约 4%（Pro `M_r` 8：186 对 178 µs），非末段的轮询间隔因此放到 256 × 16 个引擎周期（末段 4 × 16）。
- **按紧凑行落地**：落地槽只放有效行，拷贝字节最少；行距取 16 B 的奇数倍：16 行同时读 16 B 落在不同的 LDS bank。
- **小批的备选都没用上**：推送并进路由和、CU 直写的第 2 条 stream 路径都没做（各例已在 5% 内）。
- 逐 kernel（Pro `M_r` 8，对冻结时的 TP 排法，µs）：入口 13.75 + 排序 7.5 → 入口并排序 16.0；Gate/Up 178.1 → 186.3；Down 98.8 → 102.5；行量化 5.0 + `moesum_rs_lamport` 18.6 → 路由和 4.9 + 推送 5.8 + Y 15.1。
- 为什么用组 scale、不用 AR 那样的按片行 scale：与 prefill 同一种量化，Down H 合并组 scale 同 down_lm；按片行 scale 要等整片的行最大，Gate/Up 的同步跨 9 个 WG。

</details>

#### F. stream 档 AR 的落地与拼列

- **用在哪**：w2h 族 AR 的 stream 档（Flash M 17–2816、捕获里 10 起；MTP 13–4096；过子批界均分、每个子批一次）的整条流程：`stream_prep`（3.1 B）→ Gate/Up 收尾按行量化、写进各卡落地区（3.2 D Ⓖ）→ Down H（3.4 C Ⓒ）→ 出口 `a8w4_hsplit_cat_lamport`。
- **输入 → 输出**：各卡同样排序全部 M 行 → 各卡算本卡列的全部路由 → 出口按 token 加各路由行、推给各卡、拼列 → 各卡同一个 `out` `[M, H]`。与 TP 排法只差求和次序：Down 一次加完整个 `K`，路由行与 token 和各舍入一次。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>出口 <code>hsplit_cat_lamport</code></td><td>Down H 之后</td><td>8（wave 上限）</td><td>26 → 8（MTP 22）</td><td>0</td><td>4 个单元（一个单元 = 一个 token 的 256 列）</td><td>4</td><td>1 → 8</td><td>不按输出切（单元号 = WG 号 × 4 + wave）</td><td>一个单元</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash AR · 主路径</summary><pre>常量：W = 4；本卡 1280 列 = 每 token 5 个单元（每个 256 列）；7 个槽列（6 条路由 + shared）；读本 WG 的落地奇偶 p 与各单元的奇偶字
for 本 wave 的单元（token t、单元 u）
  按 loc 取 t 的 7 条路由行（本卡列的 256 列）→ 按槽号序 f32 加 → bf16 → 写 out 的本卡列
  → 写穿进 3 张对端卡收件箱的 [单元奇偶, 本卡, 单元]
  → 本 token 在本卡落地区 [p] 各片的 7 行写回哨兵（本卡的 Down H 已读完）
  → 有界等待（逐字轮询）3 张卡写来的片 → 写进 out 的那些列 → 写回全 1 → 翻单元奇偶
→ b → 每个 WG 到达计数 + 1，最后到的翻落地区的奇偶、计数清零</pre></details><details><summary>完整流程 · MTP AR · 主路径 + Ⓐ MTP</summary><pre>常量：W = 4；本卡 1280 列 = 每 token 5 个单元（每个 256 列）；4 个槽列（3 条路由 + shared）；读本 WG 的落地奇偶 p 与各单元的奇偶字 ◀Ⓐ
for 本 wave 的单元（token t、单元 u）
  按 loc 取 t 的 4 条路由行（本卡列的 256 列）→ 按槽号序 f32 加 → bf16 → 写 out 的本卡列 ◀Ⓐ
  → 写穿进 3 张对端卡收件箱的 [单元奇偶, 本卡, 单元]
  → 本 token 在本卡落地区 [p] 各片的 4 行写回哨兵（本卡的 Down H 已读完） ◀Ⓐ
  → 有界等待（逐字轮询）3 张卡写来的片 → 写进 out 的那些列 → 写回全 1 → 翻单元奇偶
→ b → 每个 WG 到达计数 + 1，最后到的翻落地区的奇偶、计数清零</pre></details></td></tr>
</tbody>
</table>

  - grid = ⌈本卡单元数 × `M` / 4⌉（每 token 本卡列 ÷ 256 = 5 个单元）。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Flash AR M1024 | 1280 | 1280 | 4.2 | 不到一轮 |

- **数据放置**：落地区与出口收件箱在工作区一个对称堆里（建层时建，不缓存；每个（路由宽, `I`）一套）：落地区 [2 个奇偶, `W` 个源卡片, `T`·槽列 行, `I` + 16 B]（平时哨兵 0x80）、收件箱 [2 个奇偶, `W` 个源卡, `T`·单元, 512 B]（平时全 1），`T` = min(`W`·`max_local_tokens`, 子批上限)；落地区的奇偶字与到达计数、出口每单元一个奇偶字（本卡）。
- **流水线**（下图是 Flash AR 的出口；每个 wave 一个单元 = 一个 token 的 256 列，lane 管 4 列）：

```text
常量：W = 4；本卡 1280 列 = 每 token 5 个单元（每个 256 列）；7 个槽列（6 条路由 + shared）；读本 WG 的落地奇偶 p 与各单元的奇偶字
for 本 wave 的单元（token t、单元 u）
  按 loc 取 t 的 7 条路由行（本卡列的 256 列）→ 按槽号序 f32 加 → bf16 → 写 out 的本卡列
  → 写穿进 3 张对端卡收件箱的 [单元奇偶, 本卡, 单元]
  → 本 token 在本卡落地区 [p] 各片的 7 行写回哨兵（本卡的 Down H 已读完）
  → 有界等待（逐字轮询）3 张卡写来的片 → 写进 out 的那些列 → 写回全 1 → 翻单元奇偶
→ b → 每个 WG 到达计数 + 1，最后到的翻落地区的奇偶、计数清零
```

记号：`→` 必要先后；`b` = WG barrier；`p` = 落地区本次的奇偶；单元 = 一个 token 的 256 列；哨兵 = 还没写到的字（落地区 0x80808080，收件箱全 1）；`[条件]` = 只在条件成立时做。

<details><summary>Ⓐ MTP · MTP AR（E 128、TOPK 3）：4 个槽列（3 条路由 + shared）；子批上限 4096</summary>

```diff
~ 「7 个槽列（6 条路由 + shared）」→「4 个槽列（3 条路由 + shared）」
~ 「7 条路由行」→「4 条路由行」
~ 「各片的 7 行」→「各片的 4 行」
```

</details>

- **关键设计**：Gate/Up 收尾把 FP8 `mid` 按路由行直接写进各卡落地区（数据即旗：不计段、不发旗），出口一个 kernel 加路由、推给各卡、拼列；对 SDMA 版（多一个发包 kernel，关键路径上 5.5–8.3 µs）快 0–9%。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **复位为什么不抢先**：出口把本 token 在本卡落地区 [本次奇偶] 的行写回哨兵时，本卡的 Down H 已读完（同一条流）；对端下一次写这一套要隔一次调用（奇偶轮换），而它的下一次要先收到本卡这次的列。
- **子批**：每个子批是一次完整的调用（自己的排序、奇偶），依次跑；各子批读整批路由的行视图，越读会跨页的子批先复制路由（3.1 B 折叠）。MTP 的子批上限 4096（R96）比 2816（R44）在 M2048 / 4096 快 20% / 17%；8192 用 R192 再快 6%，AR 状态翻倍到每卡 323 MB，不取（1.4 折叠）。Flash 的 2816（R44）没有在 w2h 族上扫过：它沿用旧 H 切族 AR 的子批长度，而那是 TP 排法 stream 档在 `I` ≥ 512 时的上限常量（不是交叉点，1.4 折叠「Flash AR 块 16 / 32 / 64 与子批」）；子批上限同时定 AR 状态的大小（落地区与收件箱按 min(`W`·`max_local_tokens`, 子批上限) 行开）。
- **为什么没有 AR 的 prefill 档**：没有评估过。部署到不了大批：sglang 的 Flash ar 实例 `max_local_tokens` 256（M ≤ 1024，部署里 eager 到 M 256、CUDA graph 到 136），MTP 的 AR 部署只跑 decode 小批（用户 12-16，大批不考核）。旧 H 切族给 AR 接大批时就按「最简单的正确做法、正确性优先」选了均分子批、不另写 prefill 版（当时 sglang 的 ar 实例只到 M 136），w2h 族照搬。AR 要 prefill 档得新写（推断，没有估过收益）：AR 版的大行 tile Down（现有的只服务 DP：读 SDMA 落地槽、等段旗）、全卡拼列的出口（DP 只推给 home 卡，AR 每卡都要收齐各卡的列）、大 M 的 `mid` 收集（AR 落地区按子批上限的路由行开，不分子批就要按整批开，或改走 SDMA 段）。子批的代价（Flash 形状，同窗对当时两种 w2 都存、走 TP 排法的层，graph K / B / F、eager bench 与背靠背）：M2048 / 2816（一批）1.10–1.25×，4096（两个子批，对方是 TP 排法 prefill）1.41–1.45×、8192（三个）1.53–1.62×；MTP M4096（R96 下还是一批）比冻结基线的 TP 排法 prefill 慢 6.5%（README 第 4 节）。
- **对 TP 排法**（Flash 形状，同窗，graph K / B / F 与 eager）：M 17–512 持平（0.97–1.03×）；M ≥ 2048 慢 10–60%（子批多，每卡收的跨卡字节是 TP 排法的 1.31 倍、没藏进计算）；Flash 部署的 AR 只跑 decode 小批（≤ 256），MTP AR 大批（M ≥ 1024）只报实测。
- **出口的单元**：64 lane × 4 个 bf16 = 256 列，所以要 `H`/`W` 是 256 的倍数（Pro 896 不满足，1.4 折叠「kernel 前提」）：这就是 Pro AR 留在 TP 排法族的原因（1.6）。

</details>

#### G. 未采用的做法

两种跨卡做法测过、没有采用（结论在这里，实测在折叠）：Down 按 I×H 二维切（2×2）只快 2.5–2.9%、要多存 0.57 GB 权重；跨层把 MoE 的尾巴藏进下一层 GEMM，稳态只约快 2%、要改框架。

<details><summary>Down 2×2（I×H 二维切）· 跨层隐藏尾巴（替身测量）</summary>

- **Down 2×2**（Flash 形状的 DP prefill 档上试过，当时对照是 `Down_tp`）：每卡只算 `H` 的一半，约减维换成本卡与一个搭档的两份 `I` 切片（K 1152）；`mid` 由 SDMA 交换给搭档（藏进 Gate/Up），Down 是新写的 8 wave 常驻乒乓体，求和量减半。原型正确（`M_r` 8192 calc_diff 5.6e-4），但同窗只快 1.025–1.029×（bench）、背靠背稳态 1.008–1.012×，没到预定的 1.03×，还要每层每卡多存 0.57 GB（10^9 B）权重：不合入。现行的 1×`W` H 切（3.5 D）取代了它。
- **跨层**（替身测量）：MoE 出口的跨卡求和能否藏到下一层 attention 首段的 GEMM 下面：用替身（RMSNorm + 量化 + 两个 GEMM）量上界：现状只藏住尾巴的 6–19%，本层与下一层的 kernel 都改后 32–46%，稳态约快 2%，不为此改框架。

</details>

### 3.6 shared expert

三种层都有一个 FP8 shared expert，每个 token 都算、输出乘一个路由权重（末槽列）。按档四种形态：

| 形态 | 适用 | 做法 |
|---|---|---|
| 混合 | 两族的 decode 档 | 作末槽列并进 decode Gate/Up 与 Down（3.2 A、3.4 A；w2h 族在整层单 kernel 里，同样作末槽列） |
| 并进 routed | w2h 族的整个 stream 档（AR 与 DP）；Pro AR 的 stream 档 M ≤ 256 与 ≥ 833 | 作 expert `E` 的 ⌈M/BM⌉ 个块并进流式 Gate/Up 与 Down，没有侧流（[3.6 C](#c-并进-routed)） |
| 折叠 | Pro AR 的 stream 档 M 257–832 与 prefill 档（M ≥ 8192 的 shared Down 作 `Down_tp` 的 C_s 任务） | 三个 kernel 按 `I` 切片算全部 `M` 行，当一条路由并进求和（[3.6 A](#a-折叠)） |
| 本地 | w2h 族 DP 的 prefill 档 | 每卡用完整的 shared 权重只算本卡 `M_r` 行，在侧流上与入口并行，只进 home 卡的求和（[3.6 B](#b-本地)） |

#### A. 折叠

- **用在哪**：Pro AR 的 stream 档 M 257–832（侧流，标签 `shared_fold_gemm_gateup` → `shared_fold_mid` → `shared_fold_gemm_down`，求和前 `shared_join`）与 prefill 档（主流，排在 `stream_prep` 之后；M ≥ 8192 不发 Down GEMM，shared Down 作 `Down_tp` 每列块的 C_s 任务，3.4 D Ⓐ）。
- **输入 → 输出**：`xq`、`xs` 与 shared 的 FP8 权重（本卡 `I` 切片）→ `routes` 末尾的 `M` 行 bf16（`loc` 的末槽列指向它），按一条路由参加求和。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>Gate/Up / Down GEMM</td><td>两个 GEMM（aiter 的 FlyDSL preshuffle FP8 GEMM，不在本目录）</td><td>按 GEMM 的 tile（<code>SHARED_GEMM</code> 表：Pro (6144, 7168)、(7168, 3072) 1024 行起换大 tile）</td><td>88–216 → 2–5（GEMM 的编译产物）</td><td>16–64 KiB</td><td>GEMM 的 tile</td><td>4</td><td>1 → 2–5</td><td>GEMM 的排布</td><td>—</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（stream 与 prefill 档） · 主路径</summary><pre>常量：Pro AR M512；shared 本卡 I 384：Gate/Up GEMM [M, 2·384] = x · W1ᵀ，Down GEMM [M, 7168]
主流  …→ routed Gate/Up（3.2 C）→ 记事件 fork
侧流  等 fork → shared Gate/Up GEMM → 中间步：SwiGLU（限幅）→ 按行量化（同 2.2）→ Down GEMM → 写 routes 末尾的 M 行 → 记事件 join
主流  … → 行量化 → routed Down（3.4 B）→ 等 join → 求和（3.5 B：loc 的末槽列指向 shared 行）</pre></details></td></tr>
<tr><td>中间步 <code>shared_mid</code></td><td>两个 GEMM 之间</td><td>8（wave 上限）</td><td>26 / 46 → 8</td><td>0</td><td>每 wave 一行（或几行）</td><td>4</td><td>1 → 8</td><td>4×1</td><td>一行</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · 中间步 shared_mid · 主路径</summary><pre>常量：Pro AR M512；shared 本卡 I 384：Gate/Up GEMM [M, 2·384] = x · W1ᵀ，Down GEMM [M, 7168]
主流  …→ routed Gate/Up（3.2 C）→ 记事件 fork
侧流  等 fork → shared Gate/Up GEMM → 中间步：SwiGLU（限幅）→ 按行量化（同 2.2）→ Down GEMM → 写 routes 末尾的 M 行 → 记事件 join
主流  … → 行量化 → routed Down（3.4 B）→ 等 join → 求和（3.5 B：loc 的末槽列指向 shared 行）</pre></details></td></tr>
</tbody>
</table>

  - grid = 各 GEMM 按 tile 铺；中间步 ⌈`M`/4⌉ 个 WG。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Pro AR M512（stream 档，侧流） | 按 GEMM 的 tile | — | — | 与 routed 的 Gate/Up 并行 |

- **数据放置**：Gate/Up GEMM 的 f32 / bf16 输出经中间步做 SwiGLU（限幅）、按行量化成 FP8，再进 Down GEMM；输出写 `routes` 末尾的 `M` 行。
- **流水线**（侧流：routed 的 Gate/Up 发出之后分叉）：

```text
常量：Pro AR M512；shared 本卡 I 384：Gate/Up GEMM [M, 2·384] = x · W1ᵀ，Down GEMM [M, 7168]
主流  …→ routed Gate/Up（3.2 C）→ 记事件 fork
侧流  等 fork → shared Gate/Up GEMM → 中间步：SwiGLU（限幅）→ 按行量化（同 2.2）→ Down GEMM → 写 routes 末尾的 M 行 → 记事件 join
主流  … → 行量化 → routed Down（3.4 B）→ 等 join → 求和（3.5 B：loc 的末槽列指向 shared 行）
```

记号：`→` 同一条流上的先后；fork / join = 侧流与主流的分叉、汇合事件。

- **关键设计**：shared 按 `I` 切片算、当一条路由并进已有的求和，不另做跨卡求和；在侧流上与 routed 的 Gate/Up 并行。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- Pro AR 257–832 折叠、其余并进（3.6 C）：M512（块 32、16 个 shared 块）并进的两种读法都慢约 2%（按 XCD 发射后 1.018×）：侧流把 shared GEMM 藏在 routed Gate/Up 下面了。
- HIP 在一条流第一次 launch 时把它绑到用得最少的硬件队列（默认 4 条），与主流同队列就串行，层不控制这一点。
- C_s（M ≥ 8192）：shared Down GEMM 串在关键路径上，改作 `Down_tp` 每列块的任务：整层 M32768 0.937×。

</details>

#### B. 本地

- **用在哪**：w2h 族 DP 的 prefill 档（Flash `M_r` ≥ 1121、MTP ≥ 961、Pro ≥ 577）：每卡用完整的 shared 权重（各卡 `I` 切片拼成的整份）只算本卡 `M_r` 行，标签 `shared_local_fork` → `shared_local_gemm_gateup` → `shared_local_mid`，切完行 tile 后 `shared_local_after` → `shared_local_gemm_down`，Y 前 `shared_join`。
- **输入 → 输出**：本卡 `x` 的 FP8 行（主流先量化的）与整份 shared → `routes` 末尾的 `M_r` 行 bf16（整 `H` 宽、按本卡 token），Y 当 shared 读；`loc` 的末槽列由侧流写（本卡 token 指向它、其余 −1）。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>Gate/Up / Down GEMM</td><td>侧流的两个 GEMM（aiter 的 preshuffle FP8 GEMM）</td><td>按 GEMM 的 tile（Flash / MTP (4608, 5120)、(5120, 2304)；Pro (6144, 7168)、(7168, 3072)）</td><td>92–194 → 2–5</td><td>16–32 KiB</td><td>GEMM 的 tile</td><td>4</td><td>1 → 2–5</td><td>GEMM 的排布</td><td>—</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Flash / MTP / Pro DP（prefill 档） · 主路径</summary><pre>常量：Flash DP M_r 8192：shared 整份 I_s = 4 × 576 = 2304；Gate/Up GEMM [8192, 4608]、Down GEMM [8192, 5120]
主流  本卡行量化 → 记事件 fork → x 定序 → … → Gate/Up（3.2 G）→ 切行 tile → 记事件 after → 列组 0 的 Down …
侧流  等 fork → loc 末列置 −1、本卡 token 指向 shared 行 → shared Gate/Up GEMM → 中间步：SwiGLU（限幅）→ 按行量化
      → 等 after → shared Down GEMM → 写 routes 末尾的 M_r 行 → 记事件 join
主流  … → 末列组的推送 → 等 join → Y（3.5 D：每列 f32 加 shared）</pre></details></td></tr>
<tr><td>中间步 <code>shared_mid</code></td><td>两个 GEMM 之间</td><td>8（Pro 3，寄存器）</td><td>63–65 → 8（Pro 131 → 3）</td><td>0</td><td>每 wave 一行</td><td>4</td><td>1 → 8</td><td>4×1</td><td>一行</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · 中间步 shared_mid · 主路径</summary><pre>常量：Flash DP M_r 8192：shared 整份 I_s = 4 × 576 = 2304；Gate/Up GEMM [8192, 4608]、Down GEMM [8192, 5120]
主流  本卡行量化 → 记事件 fork → x 定序 → … → Gate/Up（3.2 G）→ 切行 tile → 记事件 after → 列组 0 的 Down …
侧流  等 fork → loc 末列置 −1、本卡 token 指向 shared 行 → shared Gate/Up GEMM → 中间步：SwiGLU（限幅）→ 按行量化
      → 等 after → shared Down GEMM → 写 routes 末尾的 M_r 行 → 记事件 join
主流  … → 末列组的推送 → 等 join → Y（3.5 D：每列 f32 加 shared）</pre></details></td></tr>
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
主流  本卡行量化 → 记事件 fork → x 定序 → … → Gate/Up（3.2 G）→ 切行 tile → 记事件 after → 列组 0 的 Down …
侧流  等 fork → loc 末列置 −1、本卡 token 指向 shared 行 → shared Gate/Up GEMM → 中间步：SwiGLU（限幅）→ 按行量化
      → 等 after → shared Down GEMM → 写 routes 末尾的 M_r 行 → 记事件 join
主流  … → 末列组的推送 → 等 join → Y（3.5 D：每列 f32 加 shared）
```

记号：`→` 同一条流上的先后；fork / after / join = 侧流与主流的分叉、放行、汇合事件。

- **关键设计**：每卡只算本卡行、在侧流上与入口并行：折叠的 shared 串在入口之后、要按 `I` 切片跨卡求和；本地版对它 `M_r` 1024–4096 0.88–0.93×（本卡行先量化后再 0.98–0.99×）。shared Down GEMM 等切完行 tile 才发：发早了与常驻的 Gate/Up 抢 CU。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **本卡行先量化**：入口与侧流的 shared 链共用一份 FP8 行，入口只推 scale 与路由（3.1 A Ⓒ）；若侧流链自己先量化本卡 `x` 行，它与入口争 CU / 带宽，单跑几微秒的活拉长到 26–66 µs。
- **分叉点：发出顺序与事件依赖**：fork 事件记在主流的本卡行量化之后，侧流只等它；侧流的 kernel 却是主机在入口 kernel 发出之后才发的（所以 `last_path` 里 `shared_local_fork` 排在 `quant_ag_pq_head` 之后，README 路径 #7 写的是这个顺序）。在 GPU 上侧流从本卡行量化完就能跑，与 x 定序、x 发包、入口、排序并行。
- **shared Down 等行 tile**：常驻 Gate/Up 一开始就占满全部 CU，中间步被饿到 Gate/Up 结束；若 Down GEMM 紧跟中间步，整段夹在 Gate/Up 与列组 0 的 Down 之间（Flash `M_r` 2048 / 4096 / 8192 空隙 104 / 150 / 260 µs）；与列组 0 的 Down 一起在切行 tile 之后放行、汇合放在 Y 前，空隙是 12 / 15 / 22 µs，整次调用 −2.8 / −2.6 / −2.1%。试过等列组 0 的 Down 完、等 X0 完、等列组 1 完都不更好（0.99–1.025×）。
- **为什么只在 prefill 档**：stream 档的 routed kernel 受读权重的带宽限，本地化每次多读整份 shared 权重、侧流还与它们争带宽：对折叠慢 2–7%；stream 档改并进（3.6 C）。
- **整份 shared**：各卡切片在 `I` 上拼成一份（w1 的 gate 行、up 行各自拼；w2 的列拼起后重新折成每行一个 2 的幂 scale：除了落进 E4M3FN 非正规数的元素外是精确的）。
- 数值：shared 在 home 卡整个算，DP 的 prefill 档与 AR 只在判据内一致（1.4 的确定性表）。

</details>

#### C. 并进 routed

- **用在哪**：w2h 族的整个 stream 档（AR 与 DP）、Pro AR stream 档的 M ≤ 256 与 ≥ 833：shared 作 expert `E` 的 ⌈M/BM⌉ 个块并进流式 Gate/Up 与 Down（标签加 `_sh`），排序时由 shared 行 WG 写成排在最前的块（3.1 B）。
- **输入 → 输出**：shared 的 FP8 权重按读它的计算体预排（2.1 的 stream 预排：Gate/Up 与 Pro AR 的 Down 是 16 B 布局解码后的操作数，w2h 族的 Down H 是两链交错的次序）→ 与 routed 同一条路：`mid` 同样量化，Down 写一行 `routes`（H 切里是末条路由）。
- **任务划分**（就是 3.2 C / D 与 3.4 B / C 的 WG；shared 块换一份计算体）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>shared 块</td><td>同 routed 的 stream kernel</td><td>同 3.2 C / D、3.4 B / C</td><td>同左</td><td>同左</td><td>一个 shared 排序块 × 同 routed 的列</td><td>同左</td><td>同左</td><td>同左</td><td>同 routed，权重读预排的 FP8、不解码</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · 全部 · 主路径</summary><pre>常量：同 routed 的 stream kernel（3.2 C / D、3.4 B / C）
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
常量：同 routed 的 stream kernel（3.2 C / D、3.4 B / C）
读块头 → [本块 expert = E] 换 shared 的计算体：同一循环，权重读预排的 FP8（不读指数差、不查表、不解码）→ 收尾同 routed（行或组量化、写 routes）
```

记号：`→` 必要先后；`[条件]` = 只在条件成立时做；`E` = shared 的 expert 号。

- **关键设计**：没有侧流、不用在求和前等汇合：Pro AR M1024 0.975×、Flash 形状 0.960×（对折叠，同窗）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 为什么预排成解码后的样子：shared 是 FP8、没有指数差，routed 的计算体只要换掉「读 fp4 + 解码」这一段，其余（激活、MFMA、收尾）原样复用。w2h 族的 Down H 例外：shared 块用自己的一份计算体（一对 16 行块、两条链交错，按 128-K 组出 partial、乘 `mid` 的 scale 与该片的通道因子），预排按它的次序。
- 代价：每个 shared 块都要读一遍整份 shared 权重（Pro M512 约 88 MB）；逐 kernel Gate/Up 多 8–26 µs、Down 多 0.6–13 µs，收益来自折叠的汇合等待（`Down_tp` 前与小 M）。
- 怎么读 shared 权重：块少时非临时读好（Pro M32–256 0.980–0.995×），块多时可缓存读好（M1024–2048 0.965–0.984×），按 8 块分界。shared 块按 XCD 取发射号：Pro 15 例几何 0.9903 → 0.9885×。
- Pro AR 257–832 折叠：M512 并进慢约 2%（侧流把 shared GEMM 藏住了）。
- 试过不行的：shared 块在发射序里均匀插入（每例慢 1–4%）、放最后（`Down_tp` 子档丢掉收益）。
- 精度：shared 的 gate、up 在 f32 里做 SiLU（折叠先舍入成 bf16 GEMM 输出），对 FP32 参考的 diff 约 4e-6（折叠约 8e-5）。

</details>

## 4. 资源与占用一览

寄存器、LDS、WG tile、wave 数与排布写在各节的变体表里；这里一行一个 kernel（标签省略前缀 `a8w4_`），便于横向比较。占用取自编译产物：寄存器按 8 个一档分配、每 SIMD 512 个，至多 8 个 wave；LDS 每 CU 64 KiB；MI300X 304 个 CU。

| kernel | 详见 | 每 CU 几个 WG（受什么限） | wave / SIMD（满载） | 提前量 / 在途 |
|---|---|---|---|---|
| `w2h_quant_ag[_head]_sort_det` | [3.1 A](#a-dp-入口) | Flash 4（寄存器，也受 LDS）、MTP 4、Pro 3（寄存器） | 4 / 4 / 3 | 推的 WG 每 wave 一行整行在途 |
| `quant_ag_pq_head` | [3.1 A](#a-dp-入口) | 8（wave 上限） | 8 | 只推 scale 与路由 |
| `stream_prep` | [3.1 B](#b-排序与量化) | Flash / MTP 4、Pro 3（寄存器） | 4 / 3 | 排序 WG 每轮 4096 条 id，提前一轮 |
| `stream_sort_det_count` → `stream_sort_det` | [3.1 B](#b-排序与量化) | 4（LDS）→ 3（寄存器；MTP 4） | 4 → 3（MTP 4） | 提前一段 |
| `gateup_decode` | [3.2 A](#a-decode) | 5（寄存器） | 5 | 6 条 16 B（量化前 4 条） |
| `w2h_decode_ar` / `_ag_rs` | [3.2 B](#b-整层单-kernel) | Flash AR 4（M1 先解码 2）、Flash DP 3、MTP 2、Pro DP 3（寄存器） | 4 / 2 / 3 / 2 / 3 | Down 的路由 wave 全部 w2h 读一次发出 |
| `gateup_stream_bmB[_sh]` | [3.2 C](#c-streamtp-排法) | 块 16 7（也受 LDS）、块 32 5、块 64 4（也受 LDS） | 7 / 5 / 4 | 权重提前 5 个 K64 步 |
| `w2h_gateup_bmB_sh…` | [3.2 D](#d-streamw2h-族) | 块 16 6、块 32 5、块 64 4（Pro 8 wave 版 2） | 6 / 5 / 4 | 同上 |
| `gateup_prefill_bm64_bn128_tk128`（4 wave） | [3.2 E](#e-prefill-4-wave-版) | 4（寄存器，也受 LDS） | 4 | 激活 1 个、权重 2 个 K-tile |
| 同上（持久化） | [3.2 F](#f-prefill-持久化乒乓版) | 1，常驻 | 2 | 激活与权重 2 个 K-tile，跨项 |
| `w2h_gateup_lm128_g128` | [3.2 G](#g-prefill-大行-tile-版) | 1，常驻 | 2 | x 包 3 个阶段、W 2 个 K 块 |
| `row_quant_fp8` | [3.3](#33-行量化) | 8（`x` 行：Flash / MTP 5、Pro 3） | 8 | 整行一次读完 |
| `down_decode_mixed_ar` | [3.4 A](#a-decode-混合) | 3（寄存器） | 6 | 全部权重先发 |
| `down_stream_bmB[_sh]` | [3.4 B](#b-streamtp-排法) | 块 16 20（单 wave）、块 32 4（LDS） | 5 / 4 | 权重提前 1 对 |
| `down_stream_h_w2h_bmB_sh_{g128,ar}` | [3.4 C](#c-stream-down-h) | DP 块 16 / 32 / 64：4 / 3 / 1（Pro 4 / 3 / 2）；AR 4 / 3 / 1（Flash 65–136 为 2） | 4 / 3 / 2 | 在途 4（块 64 为 8）个单元 |
| `down_prefill_bm64_ar[_sc]` | [3.4 D](#d-prefilltp-排法) | 2（LDS） | 2 | 提前 1 个 N64 块，读均摊 |
| `down_lm{128,256}_w2h_bn*` | [3.4 E](#e-prefill-大行-tile) | 1，常驻（LDS） | 2 | mid 包 2–3 个阶段、W 1 个 K128 步 |
| `moesum_ar_lamport` | [3.5 B](#b-路由求和与跨卡求和合一) | 7（SGPR） | 7 | 一个单元的各槽 routes 行全部在途 |
| `down_stream_bm64_ar_sh`（流式 `Down_tp`） | [3.5 C](#c-求和藏进-down-的列块) | 1（寄存器，也受 LDS） | 1 | 同 3.4 B |
| `down_ar_gather` | [3.5 C](#c-求和藏进-down-的列块) | 8 | 5–8 | landing 的行全部先发 |
| `xag_order`、`w2h_xsend`、`w2h_send`、`w2h_push[_g1]`、`lm_tiles` | [3.5 D](#d-prefill-的全收集与推送)、[3.5 E](#e-stream-档-dp-的全收集与推送) | 全卡 1 个 WG | 1–4（`xag_order` 16 个 wave，发包与推送 `W` 个） | SDMA 包按段，POLL 段计数 |
| `route_sum_h_wt_rs_c*`、`route_sum_h_s` | 3.5 D、E | 8（wave 上限） | 8 | 每线程 8 列、跨步 |
| `hsplit_y`、`hsplit_y_s` | 3.5 D、E | `hsplit_y` 7（寄存器；MTP 8）、`hsplit_y_s` 8 | 7–8 | 同上 |
| `hsplit_cat_lamport` | [3.5 F](#f-stream-档-ar-的落地与拼列) | 8（wave 上限） | 8 | 各路由行全部在途 |
| shared GEMM（`kernel_gemm`）、`shared_mid` | [3.6 A](#a-折叠)、[3.6 B](#b-本地) | 按 GEMM 的 tile；中间步 8（Pro 本地 3） | 2–5 / 3–8 | — |

<details><summary>编译产物全表（VGPR / SGPR / LDS 字节，scratch 不为 0 时写第 4 项）</summary>

| 标签（省略 `a8w4_`） | Flash | MTP | Pro |
|---|---|---|---|
| `w2h_quant_ag[_head]_sort_det` | 107 / 106 / 16160 | 104 / 106 / 8992 | 133 / 106 / 16160 |
| `quant_ag_pq_head` | 18 / 90 / 0 | 18 / 86 / 0 | 37 / 106 / 0 |
| `stream_prep` | 117 / 97 / 6928 | 118 / 87 / 3856 | 157–158 / 97 / 6928 |
| `stream_sort_det_count` · `stream_sort_det` | 13 / 27 / 16144 · 133 / 106 / 16144 | 11 / 28 / 8976 · 120 / 106 / 8976 | 13 / 27 / 16144 · 161 / 106 / 16144 |
| `gateup_decode_swiglu` | — | — | 96 / 40 / 7792 |
| `w2h_decode_ar`（非先解码 · 先解码） | 124 / 102 / 5744 · 194 / 102 / 5744 | 186 / 103 / 5744 | — |
| `w2h_decode_ag_rs` | 130 / 102 / 5744 | 178 / 105 / 5744 | 160 / 106 / 7792 |
| `gateup_stream[_sh]_swiglu`（块 16 sh · 32 sh · 32 · 64 sh） | — | — | 72 / 50 / 8320 / 20 · 86 / 64 / 8320 · 86 / 51 / 8320 · 128 / 70 / 16384 / 8 |
| `w2h_gateup_bm16_sh_q` · `bm32_sh_q` · `bm64_sh_ag_q` | 76 / 88 / 8320 · 86 / 88 / 8320 · 128 / 98 / 16384 / 24 | 同 Flash | 76 / 96 / 8320 · 86 / 96 / 8320 · 123 / 104 / 16384 / 20 |
| `w2h_gateup_bm{16,32,64}_sh_q_ar` | 76 / 66 / 8320 · 88 / 80 / 8320 · 128 / 88 / 16384 / 12 | 块 32、64 同 Flash | — |
| `gateup_prefill[_pt]_swiglu`（4 wave · 持久化） | — | — | 128 / 49 / 16384 · 195 / 106 / 32768 |
| `w2h_gateup_lm128_g128` | 253 / 106 / 41040 | 253 / 106 / 36944 | 253 / 106 / 47200 |
| `down_decode_mixed_ar` | — | — | 68 / 51 / 4736 |
| `down_stream[_sh]`（块 16 sh · 32 sh · 32） | — | — | 96 / 58 / 1152 · 92 / 81 / 14976 · 88 / 66 / 14976 |
| `down_stream_h_w2h_bm{16,32,64}_sh_g128` | 102 / 69 / 10128 · 166 / 84 / 20112 · 230 / 89 / 40080 | 同 Flash | 98 / 61 / 6544 · 154 / 80 / 12944 · 250 / 87 / 25744 |
| `down_stream_h_w2h_bm{16,32,64}_sh_ar` | 126 / 84 / 9616 · 161 或 247 / 106 / 19088 · 256 / 104 / 38032 / 16 | 块 32、64：161 / 106 / 19088 · 256 / 104 / 38032 / 16 | — |
| `down_prefill_bm64_ar` · `_ar_sc` | — | — | 162 / 106 / 24576 · 172 / 106 / 24576 |
| `down_stream_bm64_ar_sh` | — | — | 257 / 106 / 33280 |
| `down_lm128_w2h_bn256_c04` · `_c41` · `down_lm256_w2h_bn256_*` | 196 / 106 / 65536 · 195 / 106 / 65536 · 256 / 106 / 49152 | 同 Flash | — |
| `down_lm128_w2h_bn256_c03` · `_bn128_c61` · `down_lm256_w2h_bn256_c03` · `_bn128_c61` | — | — | 190 / 106 / 65536 · 130 / 106 / 40960 · 256 / 106 / 49152 · 160 / 106 / 32768 |
| `moesum_ar_lamport` · `down_ar_gather` | — | — | 63 / 106 / 0 · 26–88 / 58–78 / 0 |
| `xag_order` · `w2h_xsend` · `w2h_send` | 47 / 54 / 2176 · 30 / 43 / 0 · 44 / 52 / 0 | 32 / 54 / 2176 · 30 / 43 / 0 · 44 / 52 / 0 | 47 / 78 / 2176 · 30 / 43 / 0 · 43 / 52 / 0 |
| `w2h_push[_g1]` · `lm_tiles` | 16 / 43 / 0 · 15 / 30 / 6176 | 16 / 43 / 0 · 15 / 30 / 3104 | 16 / 43 / 0 · 15 / 30 / 6176 |
| `route_sum_h_wt_rs_c*` · `route_sum_h_s` | 63 / 40–41 / 0 · 63 / 40 / 0 | 45 / 34–35 / 0 · 40 / 34 / 0 | 63 / 41–43 / 0 · 63 / 40 / 0 |
| `hsplit_y` · `hsplit_y_s` | 72 / 65 / 0 · 52 / 48 / 0 | 55 / 60 / 0 · 40 / 52 / 0 | 72 / 67 / 0 · 52 / 48 / 0 |
| `hsplit_cat_lamport` | 26 / 59 / 0 | 22 / 66 / 0 | — |
| `row_quant_fp8`（`mid` · `x` 行） | — · 96 / 22 / 0 | — · 96 / 22 / 0 | 33–60 / 22 / 0 · 136 / 22 / 0 |
| `shared_mid_swiglu` | 63 / 26 / 0 | 65 / 24 / 0 | 26 · 46 / 24–28 / 0（折叠）· 131 / 26 / 0（本地） |
| shared GEMM（`kernel_gemm`，不在本目录） | 152–192 / 34 / 32768 | 92–192 / 31–34 / 16384–32768 | 88–216 / 31–82 / 16384–65536 |

</details>
