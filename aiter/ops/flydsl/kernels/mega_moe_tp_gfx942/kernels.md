# mega_moe_tp_gfx942：kernel 设计（从前往后）

<!-- 维护约定：只写当前实现；展开层不写开关名、指令名、函数名；被链接的标题不放下划线、反引号与 ①–⑤；占用取自编译产物，改代码后重导。 -->

> 读法：每节先给主线；「为什么这样排 · 实测 · 试过不行的」折叠在节末，需要时展开。路径编号 #1–#12、各形状的 M 区间、性能与测试见 [README.md](README.md)。
> 数字：「0.94×」= 耗时是对比方案的 0.94 倍；「单卡测量」= 移植前单卡 op 任务的测量，本仓库 bench 不复现；「M29 实测」= 里程碑 M29 在本层上的同窗测量（两种取值同进程交替计时，2 轮一致，只测、不改代码）；「M30 复核」= 里程碑 M30 改界后整套 bench 与改前同卡交替 4 轮的复核；「推断」= 由文中机制推出、没有单独实测；「依据未记录」= 没有记录；其余是实测，记录在本文或提交信息里。

## 1. 整体

### 1.1 一次调用：五步 × 三档

`W` 张卡各算中间维的 1/`W`（本卡 `I` 切片），得出整层输出的一份 partial，`W` 份相加即结果。一次调用分五步，按批大小分三档：档决定本卡怎么算，输出字节 `M·H·2` 决定 ⑤ 怎么做（各形状的档界见 [README 3.1](README.md#31-分档与跨卡求和)）。格子是这一步的 kernel（省略前缀 `a8w4_`，链到第 3 节）：

| 档 | ① 前端 | ② Gate/Up | ③ 行量化 | ④ Down | ⑤ 跨卡求和 |
|---|---|---|---|---|---|
| decode（#1–#3） | 不排序；DP 先过 [`quant_ag`](#a-dp-入口) | [`gateup_decode`](#a-decode)，核内量化 `x` | 单槽 / 混合并进 ④；槽对用 [`row_quant_decode`](#33-行量化) | [`down_decode[_mixed]_{ar,rs}`](#a-decode-单槽--混合)、[`down_decode_pq[_mixed]_{ar,rs}`](#b-decode-槽对) | 融在 ④ 末步：[decode 交换](#a-decode-交换) |
| stream（#4–#10） | [`stream_prep`](#b-排序与量化)（DP：`stream_sort`） | [`gateup_stream_bmB`](#b-stream) | [`row_quant_fp8`](#33-行量化) | [`down_stream_bmB`](#c-stream) | #4 `custom_all_reduce`；#6、#7 [`moesum_{ar,rs}_lamport`](#b-路由求和与跨卡求和合一)；#5、#8 [`ar_flag` / `moesum_rs_flag`](#c-down-之后单独规约)；#9、#10 [流式 `Down_tp`](#d-求和藏进-down-的-n-段)，与 ④ 同一 kernel |
| prefill（#11、#12） | `stream_prep`（DP：`stream_sort`） | [`gateup_prefill_bm64_bn128_tk128`](#c-prefill-4-wave-版)；路由多时换[持久化版](#d-prefill-持久化乒乓版) | `row_quant_fp8` | [`down_prefill_bm64_{ar,rs}`](#d-prefill) | 与 ④ 同一 kernel：[`Down_tp` + gather](#d-求和藏进-down-的-n-段) |

- **decode**：瓶颈是读权重的延迟与指令数、kernel 与 WG 的固定开销；最好 1.40 TB/s（占峰值 26%）。
- **stream**：上限是读一遍权重的带宽，实际卡在发射：读权重的指令、解码 VALU 与激活搬运争发射（所以 2.2 把读指令减半）；最好 2.71 TB/s（51%）。
- **prefill**：瓶颈是 MFMA 吞吐；最好 298 TFLOPS（49%）；大 M 离峰值的差距里，Qwen、MTP 最大的一块是 `Down_tp` 没藏住的求和（占整层约 28%），DS 是 Gate/Up 自身（16%），逐项分解在折叠里。
- **峰值**：带宽 5.3 TB/s、FP8 606 TFLOPS；TB/s、TFLOPS = bench 给出的每次调用数据量 / 运算量 ÷ 中位耗时，字节与 FLOPs 按本卡 `I` 算。
- **M 块大小 `BM`**（M 块 = 路由按 expert 排好、补齐成整块的一组排序行，1.2；标签里 `bmB` 的 B）：stream 档按 `R` 取，`R < 12` 取 16、`≤ 28` 取 32、否则 64；prefill 固定 64。
- **末步带求和**：层在各档末步（decode / prefill 的 Down，stream 的 Down 或末次求和）直接发带跨卡求和的 kernel，所以 ④⑤ 常是同一个 kernel；只有 #4 在 Down 后另做 all-reduce；shared 见 [3.6](#36-shared-expert)。
- **`Down_tp`**：指跨卡求和融进 Down 的那一族 kernel（`a8w4_down_stream_bmB_ar`、`a8w4_down_prefill_bm64_{ar,rs}` 加 `a8w4_down_ar_gather` / `a8w4_down_rs_wait`；流式的只有 AR 版，DP 的 stream 档在 Down 之后单独求和），模块 down_tp.py。

<details><summary>算的是什么 · 为什么分三档 · 离峰值多远 · 软件分层</summary>

**算的是什么**（每卡在自己的 `I` 切片上）：

```text
Gate/Up  对每条路由 (t, k)，e 是它的 expert：  g, u = W1[e] · x[t]          本卡 I 个 gate 通道、I 个 up 通道
                                             mid[t, k] = SiLU(g) · u       DS / MTP 先把 g 限到 ≤ L、u 限到 [−L, L]（L = 10）
Down     对每个 token t：                     out[t] = Σ_k w[t, k] · ( W2[e_k] · mid[t, k] )   H 个输出通道
跨卡                                          y[t] = 各卡 out[t] 之和
```

- 量化之后矩阵乘实际算「解码后的 FP8 权重 × FP8 激活」，收尾补乘三项：权重每通道的**通道因子**、激活每行的 **scale**，Down 再乘**路由权重** `w[t, k]`。
- 支持的 4 种层、AR / DP 的输入输出约定见 [README 第 1 节](README.md#1-是什么与支持范围)；分档常量只按这 4 种层调过。

**为什么分三档**：`M` 越大，每个 expert 分到的行越多。

- decode：路由没几条，排序与按块计算不划算（M64 块在 M128 时约 95% 是填充，单卡测量），所以不排序：Gate/Up 一个 WG 管一条路由的 16（或 32）个通道，Down 一个 WG 管一个 token 的 32（槽对版 16）个输出通道。
- stream：每个 expert 几到几十行，一份权重基本只用一次：用小 M 块，权重直读寄存器、只读一遍，激活全 WG 共享。
- prefill：一份权重被整个 M64 块的 64 行共用：用 LDS 双缓冲把读、搬、解码、收尾都藏在 MFMA 下面。

**离峰值多远**（[README 第 4 节](README.md#4-性能与精度) mf 数据里本实现的最好点；峰值见上）：

| 档 | 瓶颈 | 最好（占峰值） | 差距主要在哪 |
|---|---|---|---|
| decode #1–#3 | 读权重的延迟与指令数、kernel / WG 固定开销 | 1.40 TB/s（26%，Qwen TP4 M8）；DS / MTP 1.35 | 单卡测量：每个 kernel 约 2.3–2.5 µs、每个 WG 序言 1.5–2.7 µs 的固定开销与 FP4 解码 VALU 各占差距的三到四成 |
| stream #4–#10 | 读一遍权重的带宽（上限）；实际卡在发射 | 2.71 TB/s（51%，DS M128，`moesum_lamport`）；`Down_tp` 的 #9、#10 1.95（37%） | 解码 VALU、激活搬运与读权重的指令争发射（成对读取已把读指令减半，2.2）；单卡测量：BM 16 的 Gate/Up 差距约六成是解码 VALU |
| prefill #11、#12 | MFMA 吞吐 | 298 TFLOPS（49%，DS DP `M_r` 8192）；Qwen TP2 231（38%）、TP4 178（29%） | 单卡测量：功耗限频下 FP8 MFMA 持续只有约 450 TF。逐项分解见下表（M29 实测）：Qwen、MTP 最大的是没藏住的求和（27–28%），DS 是 Gate/Up 自身（16%）；Down 计算自身 10–22%，含每个 N 段重取激活（M32768 计算多 28–37%，3.5 D）；Qwen TP4 的 `I` 只有 192，Down 每个 N64 块 MFMA 少、访存发射跟不上（K192 访存停顿 17%） |

**大 M 的差距逐项分解**（M29 实测：各 kernel 的耗时取自整层的 trace，`Down_tp` 另用两棵只测量的树拆开：只算计算 WG、去掉末 N 段的求和；占整层耗时的比例，「峰值时间」= 本层 FLOPs 按 606 TF 算的时间，「自身」= kernel 耗时减去它的 FLOPs 按峰值算的时间；MFMA 忙 = 计数器测得的 MFMA 忙周期折回平时的耗时与时钟）：

| case（整层 TFLOPS，占峰值） | 峰值时间 | Gate/Up 自身（kernel TFLOPS，MFMA 忙） | Down 计算自身（kernel TFLOPS，MFMA 忙） | 没藏住的求和（中间 N 段 + 末 N 段） | shared GEMM 自身 | 其余 kernel |
|---|---|---|---|---|---|---|
| DS AR M32768（295，49%） | 49% | 16%（387，68%） | 14%（304，53%） | 14%（12 + 3） | 3% | 4% |
| DS DP `M_r` 8192（300，49%） | 49% | 16%（68%） | 12%（56%） | 10%（9 + 1） | 3% | 9%（入口 7%） |
| MTP M16384（256，42%） | 42% | 10%（4 wave 版，70%） | 10%（56%） | 28%（24 + 4） | 5% | 6% |
| Qwen TP2 M16384（229，38%） | 38% | 13%（402，72%） | 18%（252，44%） | 27%（19 + 9） | — | 5% |
| Qwen TP4 M16384（171，28%） | 28% | 16%（72%） | 22%（38%） | 28%（20 + 8） | — | 6% |

- Qwen TP2 M32768 各 kernel 的占比与 M16384 相差约 1 个百分点；gather 占 0.2–2.1%，算在「其余 kernel」里。
- MFMA 忙：Gate/Up 平时约 68–72%，比单卡线程跟踪记的 80–82%（3.2 D）低，口径不同（这里是全卡计数器的平均）；Down 计算只有 38–56%。

**软件分层**（代码入口见 [README 第 7 节](README.md#7-代码与文档索引)）：

```text
TP 层（mega_moe_tp_gfx942.py）
  · 建层：查 SUPPORTED；权重反 shuffle 后由 weights.py 转成私有布局（2.1）；按「通信器 + H + 批上限」共享
    hipIpc 对称工作区（inbox / landing / 旗 / epoch / 奇偶位）；拥有分档表 TUNE、等待超时的错误位与集体重置
  · 每次调用：校验参数（两种模式同一份）→ DP 先发入口 kernel（3.1 A）→ 按 M 与 R 选档、依次发本档的 kernel
    （无 host 同步，可被 CUDA graph 捕获）；折叠的 shared 在 stream 档放侧流（3.6）
  · 各档末步直接发带跨卡求和的 kernel（3.5）
kernel：各档一个文件（decode.py / stream.py / prefill.py）+ 跨卡求和（down_tp.py、cross_rank.py）+ 共用原语（common.py）
  · 各档共用的计算原语（MXFP4 解码、MFMA、16 B 权重读、FP8 量化）只在 common.py 写一份
  · 带求和的 Down 复用本卡 Down 的计算体；跨卡状态全在设备上，各卡同序调用即自动对齐
```

</details>

### 1.2 符号与术语

| 术语 | 含义 |
|---|---|
| `W`、`M`、`M_r` | 卡数；参与计算的 token 数（DP 为 `W·M_r`）；DP 每卡自己的 token 数 |
| `H`、`I`、`E`、`TOPK`、`K`、通道 | hidden；本卡中间维（权重补零到 64 的倍数）；routed expert 数；每 token 的 routed 路由数；矩阵乘的约减维（Gate/Up 为 `H`，Down 为 `I`）；权重一行算出一个输出**通道**（GEMM 的输出维 N） |
| 路由、槽、槽列 | token `t` 的第 `k` 条路由 `(t, k)` 叫槽 `k`；路由张量 `[M, 槽列数]` 的第 `k` 列叫**槽列** `k`：槽列数 = `TOPK`，DS / MTP 另加末槽列 FP8 shared（id = `E`）；id −1 = 屏蔽，按 0 算 |
| `R` | `M·TOPK/E`：每个 expert 平均分到的路由数（不含 FP8 shared），分档的主要依据 |
| M 块、`BM`、排序行 | 路由按 expert 分组、每个 expert 补齐到 `BM`（16 / 32 / 64）行的整块叫 M 块（stream 档按 `BM` 分 BM 16 / 32 / 64 三种），同块同属一个 expert，有效行在前、填充行在后；块里一行叫排序行，每 16 行一个 M16 块 |
| M64 块、N64 块、K64 步、K16 组、N 段 | 按 GEMM 的 M / N / K 分块，大小写进名字：**M64 块** = 64 个排序行（M16、M32 同理）；**N64 块** = 64 个输出通道（Gate/Up 的 N64 块是 64 个 gate 通道 + 同号的 64 个 up 通道；N16 等同理）；**K64 步** = 沿 K 走一步、64 个值（两条 MFMA；K128、K32 同理）；**K16 组** = 一个 K64 步里连续 16 个 K；**N 段** = `Down_tp` 跨卡求和时把 `H` 切成的 4–5 份（3.5 D） |
| `x` → `xq`、`xs`；`mid` → `mq`、`ms` | 输入 bf16 `[M, H]`；Gate/Up 的输出，每条路由一行、按 `(token, 槽)` 存 → 按行量化成的 FP8 与每行 scale |
| `routes`、`loc`、`out` | Down 按排序行写的 bf16 行；`loc[t, k]` = 路由 `(t, k)` 在 `routes` 里的行号（< 0：没有）；本卡输出 bf16 `[M, H]` |
| partial、owner、home | 一张卡在本卡 `I` 切片上算出的整层输出；负责把 `W` 份 partial 相加的卡；DP 中 token 所属的卡（`home = t // M_r`） |
| stream 的 N 块 | Gate/Up：一个 wave 管一个 N16 块（16 个 gate 通道 + 同号的 16 个 up 通道），一个 WG 一般 4 个 wave（一个 N64 块）；grid 的 x 维 = (`I`/16) ÷ 每 WG 的 wave 数：Qwen TP2 为 5、DS / MTP 为 9；Qwen TP4 BM 16 / 32 只数真实的 10 个 N16 块、每 WG 5 个 wave，为 2（BM 64 照算补零的 12 个，为 3）。Down：一个 WG 管一个 N 块（BM 16 的单 wave 版 N256 块，多 wave 版 N512 块），grid 的 x 维 = `H` / 块宽（`Down_tp` 里每个 N 段有 N 段宽 / 512 个） |
| 权重块 | 16 行 × K64 的权重（512 B）：64 个 lane 各读 8 B 正好一块（2.1）；prefill Gate/Up 一个阶段走一个 K128 步 |
| 对、槽对 | 对 = 一条 16 B 读同时拿到、一起算的两块权重（2.2）：decode Gate/Up 是同一组 16 行相邻的两个 K64 步，stream Down 是相邻两个 N16 块的同一个 K64 步（decode 单槽 / 混合 Down 也成对读两个 N16 块，图里按 K64 步计）；槽对 = 一个 token 相邻的两个槽（3.4 B）；prefill Down 一次算一个 N64 块（3.4 D） |
| MFMA 的行与列 | FP8 MFMA 16×16×32 算 `D[16×16] += A[16×32]·B[32×16]`；**行**指 `A`、`D` 的行，**列**指 `B`、`D` 的列。decode 档（Gate/Up、Down）`A` = 激活（一个 token 广播到 16 行）、`B` = 权重，输出的列是通道；stream / prefill 档的 Gate/Up 与 Down `A` = 权重、`B` = 激活，输出的行是通道、列是排序行。例外：Qwen 原子加的 stream Down（#4、#5、#9）`A` = 激活、`B` = 权重，输出的行是排序行、列是通道，一个 lane 拿着相邻两个通道、一条 bf16x2 原子加写两个；shared 的 preshuffle GEMM（3.6）也是 `A` = 激活（行 = token） |
| WG tile、wave 排布 a×b | WG tile = 一个 WG 从开始到结束算的全部输出（行 × 通道）；WG 内按更小的块循环的写成「总量（每次的块 × 次数）」，如 prefill Down 的「64 行 × 1536 通道（24 个 N64 块，逐块算）」；按 grid 步进取多份活的写份数公式与例子；沿 K 分步的写每步多少 K（「K 全长」= 激活的全部 K 先放进 LDS，整块一起算完；「K 走完」= 括号里的每一块（对）依次各走一遍 K）。wave 排布 a×b = 这个输出块沿行分 a 份、沿列分 b 份，各 wave 一份（1×4 = 行不分、列分 4 份）；「每个 wave 管什么」也按整个 WG tile 写（循环的照样写总量）。行、列按输出张量算，不按 MFMA：行 = token 或路由（decode、逐行量化与跨卡求和的 kernel）、排序行（stream / prefill 的矩阵乘）；列 = 通道（GEMM 的 N 维：Gate/Up 的 gate / up 通道、Down 的输出通道，沿 `H`），各表写成「行 × 通道」。不按输出切的照实写切法（gate / up × K 前后半、按槽列分、轮流取单元），多组 wave 写组数 |
| token tile、单元、项、item | token tile = 跨卡求和时相邻几个 token 一组；单元 = 跨卡求和 kernel 里一个 wave 一次管的量：一个 token 的 512 个通道（每 lane 8 个，3.5 B–D）；项 = 持久化 Gate/Up 一个组一次做的活：一个 M64 块 × 一个 N64 块（64 gate + 64 up 通道，3.2 D）；item = gather 的一份活：一个（N 段，tile）（3.5 D）；送出 WG X（3.5 D）的「一步」= 一个 wave 一次读进、相加的一批单元：DS / MTP 是 tile 里归它的全部单元，Qwen 一次一个 |
| one-shot、two-shot | 跨卡求和走几趟：one-shot = 每卡把整份 partial 发给其余各卡、各自全部相加（decode 交换）；two-shot = 先送到 owner 相加、再把和广播回各卡（AR 的其余做法；DP 只走第一趟，送到 home 卡） |
| RS、AG、中毒位 | `reduce_flag`（3.5 C）与 `Down_tp`（3.5 D）每个 tile 的两面 epoch 旗（2.4）：RS = 某卡的 partial 已进 owner 的 `inbox`（该卡在 owner 上置的旗）；AG = owner 的和已进各卡 `landing`（owner 在各卡上置的旗；DP 不广播，只表示 owner 已加完）；中毒位 = owner 等 RS 超时仍发 AG 时旗里带的错误标记，收到的卡跟着置错误位 |
| XCD | gfx942 上的计算芯粒：共 4 个，各 20 个 CU、各有独立的 L2；一次 launch 里 WG `i` 落在 XCD `i mod 4`，每个 XCD 内按编号从小到大派发（2.4） |
| PTPC、ATOM 约定、MALL | PTPC = per-token / per-channel scale（激活每行一个、权重每个输出通道一个）：对照实现 `a8w4_ptpc` 是这样量化的单卡 A8W4 MoE，3.6 的 FP4PTPC 指按这种 scale 出的 checkpoint；ATOM 约定 = 上层推理框架 ROCm ATOM 的路由格式：shared 放在末槽列、id = `E`，token 的首个 routed id ≥ 0 才算；MALL = 各 XCD 共用、在 HBM 前面的末级缓存（Infinity Cache，256 MB） |

### 1.3 相对标准 2-stage MoE 的改动

标准 2-stage MoE = 排序 → Gate/Up GEMM → Down GEMM（→ 单独 all-reduce）。层级的决策与备选见 [README 3.3](README.md#33-为什么这样设计)；kernel 级的改动：

| 改动 | 在哪一步 | 解决什么 | 一个数字 | 详见 |
|---|---|---|---|---|
| MXFP4 权重按 MFMA 取数顺序预排、寄存器里解码；每 lane 一次读两个权重块 | ②④ | 权重字节减半；decode / stream 的读指令减半（stream 卡在发射，1.1） | 流式读指令 226 → 126（单卡测量） | [2.1](#21-权重格式与解码)、[2.2](#22-成对读取) |
| decode 档不排序：Gate/Up 一个 WG 管一条路由的 16 个通道，Down 一个 WG 管一个 token 的 32（槽对版 16）个输出通道 | ②④ | 小 M 的 M 块几乎全是填充 | M1 快 2.6–5.8 倍（单卡测量） | [3.2 A](#a-decode)、[3.4 A](#a-decode-单槽--混合) |
| 自写前端：排序、量化 `x`、清零一次 launch，排序 WG 互不通信 | ① | 省掉全局前缀和与单独的量化 launch | 快 1.6–2.5 倍（M4096，单卡测量） | [3.1 B](#b-排序与量化) |
| stream 档：小 M 块，权重直读寄存器、只读一遍 | ②④ | 中 M 一份权重基本只用一次 | 比 prefill 快 2–7%（Qwen TP2 R44 0.93×、DS R24 0.97×） | [3.2 B](#b-stream)、[3.4 C](#c-stream) |
| 持久化乒乓 Gate/Up：每 CU 一个常驻 WG，两组 wave 一组算一组搬 | ② | 序言与收尾期间 MFMA 空着 | Gate/Up DS M16384 0.89×、Qwen TP2 M16384 0.97–0.98×（M29 实测） | [3.2 D](#d-prefill-持久化乒乓版) |
| prefill 的 `mid` 写 bf16 | ②③ | 行量化读的字节减半 | 行量化是写 f32 `mid` 时的 0.66–0.80× | [3.2 C](#c-prefill-4-wave-版)、[3.3](#33-行量化) |
| decode 交换：Down 末步直接交换未舍入的 f32 partial | ④⑤ | 省掉 Down 后的 all-reduce，少舍入一次 | 0.89–0.94×（Qwen TP2 M1–4） | [3.5 A](#a-decode-交换) |
| `moesum_lamport`：按 token 加 `routes` 与 all-reduce 合成一个 kernel | ⑤ | 两趟通信变一趟往返 | 0.97–0.99×（对 all-reduce） | [3.5 B](#b-路由求和与跨卡求和合一) |
| `Down_tp`：求和 WG 插在后续 N 段的计算 WG 之间 | ④⑤ | 单独求和时通信露出 12–33% | M ≥ 4096 藏住其中 28–61% | [3.5 D](#d-求和藏进-down-的-n-段) |
| DP 入口：各卡只量化自己的行，FP8 推给各卡 | 入口 | 汇集字节减半、不重复量化 | DP 约快 6% | [3.1 A](#a-dp-入口) |
| shared：decode 并进 routed 的 kernel，其余折叠成一条路由 | ②④ | 不为 shared 另做求和 | DS AR M4 混合是折叠的 0.91× | [3.6](#36-shared-expert) |

### 1.4 分档边界与确定性

分档规则与各形状落到的 M 区间见 [README 3.1](README.md#31-分档与跨卡求和)，常量在 `TUNE`。边界都按这 4 种形状上的实测定，没有可移植的成本模型：有的就在交叉点上，有的取在实测里新做法开始赢的第一个点（M 块界 12、DS 的持久化门槛），有的落在两个测点之间、偏早或偏晚几个百分点（改了要么有一例变慢、要么收益在噪声内或两轮不一致），各条的实测见折叠里的表。换形状要重测（清单也在折叠里）。

| 性质 | 成立范围 | 例外与说明 |
|---|---|---|
| 各卡逐位一致 | 全部路径 | 按卡号序在 f32 里相加、只舍入一次，谁来加都一样（DP 指 home 卡这样加） |
| 两次调用逐位一致 | 除 Qwen 流式外全部 | Qwen 流式（#4、#5、#9）的 Down 用 bf16 原子加，落地顺序不定，按容差判 |
| DP 与 AR 逐位相同 | decode 与流式档（#3、#7、#8） | prefill 的 #12 把行 scale 移到求和时乘，与 #11 只在容差内一致 |
| 前提 | 没有等待超时 | 超时那次输出作废、置错误位，集体重置前之后的调用也可能错（[2.4](#24-跨卡同步)） |

<details><summary>边界的实测 · 换形状重测清单 · 舍入次数 · DP 与 AR 的其余差别</summary>

**边界的实测**（规则按 `M`（DP 按 `M = W·M_r`）、`R`、`H`、`I` 与输出字节判定；常量都在 TP 层（`TUNE` 与模块常量）；「0.93×」= 左侧方案耗时 ÷ 右侧；「M29 实测」除注明 Gate/Up、Down 的是整层耗时）：

| 边界 | 规则 | 依据（实测） |
|---|---|---|
| decode → stream | `M ≤ decode_max_m`（`TUNE` 按形状：Qwen TP2 6、TP4 10、DS / MTP 6）；decode 交换缓冲最多 32 行 | 切 `I` 后 stream 更早反超 decode：Qwen TP2 M8 stream 0.94×；TP4（`I` 160）M16 0.90×、M32 0.83×；带 shared 的 DS 层 M7–10 走 stream + `moesum_lamport` 比 decode 快 6–10%（提交信息） |
| decode：单槽 → 槽对 | Qwen `M ≥ 3`：先行量化 `mid`，Down 用槽对版（3.4 B） | Qwen TP2 M3 槽对 0.98×、M2 1.11×（对单槽） |
| decode：混合 → 槽对 + shared wave | 带 shared 时 `M·TOPK·I ≤ 10368` 用混合（DS M ≤ 3；MTP 整个 decode 档） | 混合 Down 每 token 的 wave 数随槽列数与 `I` 增长，看工作量不看 M：DS M4（13824）混合是槽对的 1.02× |
| stream → prefill | `R ≤ 44`（`TUNE` 按形状，只有 Qwen TP4 取 56）；`H ≥ 5120` 且路由 ≥ 4096 时 `≤ 24` | Qwen TP2 R44（M2048）stream 0.93×、R88 1.00×；TP4 的 56 是实测交叉点：R45–56 stream 是 prefill 的 0.94–1.00×（同窗 A/B）；DS R24 / 26 0.97 / 1.00×。TP2 的交叉点在 R55–66 之间（M29 实测：R55 stream 0.98–0.99×、R66 1.04–1.06×），44 偏早：R44–55 走 stream 快约 1–2%（两轮不一致，bench 无 case）。44 是单卡 op 只把 bench 上 stream 已更快的 TP2 M2048 划进 stream；TP 重调时估约 60 行更好，因对指标为 0 没改（提交信息） |
| 同上，`I ≥ 512` | BM 64 的 stream Down 要能把整块激活放进 LDS（`I ≤ 960`），否则上限 28 | MTP（M29 实测）：M1365（R32）stream 是 prefill 的 0.98×、M1366 1.01×：M1366 起路由满 4096，上限降到 24，转 prefill；24 行的规则按 DS 定（本意是路由少的 MTP 保留 44），界正好落在交叉点上 |
| M 块大小 `BM` | `R < 12` 用 16、`≤ 28` 用 32、否则 64 | 约每 expert 一行时 BM 32 要为一两行算整个 32 行 tile：Qwen M48 BM 16 是 BM 32 的 0.82–0.88×。界 12（BM 16 ÷ BM 32）：DS / MTP 的交叉点在 R8–12 之间，`R` 恰为 12 时 BM 32 快约 4%（M29 实测：DS M768 1.04–1.05×、MTP M512 1.04–1.05×；M30 复核：MTP M512 1.039×、MTP DP `M_r` 128 1.040×），所以 12 归 BM 32；Qwen 的在 R11–16.5 之间（M29 实测：TP2 0.97× / 1.14–1.18×，TP4 0.95× / 1.07–1.09×），整数 M 落不到 R12。界 28（BM 64 ÷ BM 32）：Qwen TP2 在 R22–28 之间（R28 0.94–0.96×，偏晚），MTP 在 R30 之后（R30 即 M1280 1.05×，偏早）；一个 28 是折中，往哪边改都有一例慢 ≥ 4%。另一单卡任务在 MiMo 形状上记过界附近：BM 16 的界放宽到 17 行时 M512 慢 12–24%，M1024 改用 BM 32 慢 2–5% |
| ⑤ Qwen：all-reduce → 融合 | 输出 ≥ 2 MiB（TP2）/ 1 MiB（TP4）才融合；TP4 `M ≤ 384` 用 `reduce_flag`（#5），更大融进 Down | TP2 融合从 2.6 MB 起更快、all-reduce 到 1.3 MB 都更快（一趟通信比两趟快）；TP4 M256 融进 Down 是 1.05× |
| ⑤ DS / MTP：`moesum_lamport` → 融合 | AR `M ≤ 1024` 用 `moesum_lamport`；DP 输出 < 1 MiB（`M_r ≤ 25`）用 `moesum_lamport`；更大：AR 融进 Down，DP 的 stream 档用 `reduce_flag`、prefill 融进 Down | `moesum_lamport` 是 all-reduce 的 0.97–0.99×，AR 1024 行内也快过融进 Down（0.98–0.99×，M1536 1.014×）；DP stream 档融进 Down 是对照的 1.014–1.059×，`Down → reduce_flag` 0.979–0.996×：每卡只有 `M_r` 行，X / Y 的开销摊不开（提交信息） |
| ② 持久化版 | `2560 ≤ H < 4096` 且路由 ≥ 65536；`H ≥ 5120`、`E ≥ 256` 且路由 ≥ 73728；都要 `H` 是 512 的倍数 | Gate/Up 耗时对 4 wave 版（M29 实测）：Qwen 的交叉点在路由 90112–135168 之间（TP2 1.01× / 0.99×），65536 偏早，但 M5958–8192 整层差 ≤ 0.3%；DS 的在 49152–73728 之间（1.03× / 0.95×，98304 即 M16384 0.89×），门槛取 73728（M12288）：整层 M8192 1.01×、M12288 快 1.6–2.6%（M29 实测，bench 无这两点）；MTP（`E` 128）0.99–1.02×（单卡测量），不用（各点见 3.2 D） |
| ②④ 按 XCD 分块（prefill） | `H ≥ 5120` 且路由 ≥ 16384：Down 每个 XCD 一次拿 4 个 M 块；Gate/Up 一次 1 个，走持久化版时不分（即 DS 路由 16384–73727、MTP 路由 ≥ 16384） | Gate/Up 同一 M 块的各 N64 块、Down 同 expert 的相邻 4 个 M 块共用一个 XCD 的 L2。开 ÷ 关（DS，M29 实测）：Gate/Up 0.99×（M2048–8192）、Down M8192 0.98–0.99×，整层 M4096–8192 0.99×、M32768 1.00×（Gate/Up 走持久化版、不分块）；收益约 1%、没有一例变慢，所以保留；界下的 M2048 开也不亏（整层 0.997–1.000×）。旧记的「DS M32768 0.96×」出处未记录，复现不了 |
| ④ 激活分两次取 | `I > 512` | LDS 20 KiB（不分 36），每 CU 2 个 WG（3.4 D） |

**实测用的路由**：bench 与用例相同，每个 token 均匀随机取不重复的 routed expert（Qwen 末槽固定是融合 shared，DS / MTP 末槽列是 FP8 shared）。路由偏斜时每个 expert 按自己的行数补成整 M 块，`R` 只是平均值；这些边界会不会移动没有评估，列为风险（[README 第 6 节](README.md#6-风险与待定)）。

**换新形状要重测什么**（上表右栏的实测都只在这 4 种形状上做过）：
- 先过形状约束：`H` 是 512 的倍数（DP 入口要 1024 的倍数），`I` 补零到 64 的倍数，混合 decode 的 wave 数与 LDS 放得下；再加进 `SUPPORTED`、`TUNE` 与用例。
- 写成 `H`、`I`、`R`、字节的规则可以直接套，阈值本身要在新形状上复测。
- 写成具体 M 或形状的只能重测：
  - decode：上限、单槽 / 槽对交点、混合的工作量上限、各 kernel 先发多少（看寄存器与占用，第 3 节各卡的变体表）；
  - stream：上限 `R`、M 块界、Down 的激活放法与提前量；
  - prefill 与跨卡：持久化与按 XCD 分块的门槛、`moesum_lamport` 行数、`Down_tp` 的 N 段与 X / Y 个数（3.5 D）。
- 资源要在编译产物上重看：
  - prefill 4 wave Gate/Up 在 `H` 5120 已溢出到 scratch（DS / MTP 每 lane 12 B，3.2 C），`H` 更大时看溢出与占用；
  - 混合 decode Down 每个槽列一个 wave（DS 的 shared 拆成两个），wave 数随槽列数增长（下例 9 个），LDS 与占用要重看（3.4 A）。
- 例：`H` 7168、`TOPK` 8、`E` 256（其余同 DS）。
  - 按规则直接得出：
    - `R = M/32`：`BM` 32 从 M384 起、64 从 M897 起；stream 上限 `R` 24（M768）。
    - decode：混合只到 M2（`2·8·576 = 9216`），M3 起槽对（4 对：3 个 wave 两轮 + 1 个 shared wave）；混合 Down 9 个槽列 9 个 wave（加 1 凑不成 4 的倍数，shared 不拆）。
    - prefill：激活提前 1 个 K128 步、Down 收尾延后（`I ≥ 512`）、按 XCD 分块从 M2048、持久化从 M9216。
    - 跨卡：⑤ 的 1 MiB 门槛在 M74（DP `M_r ≤ 18` 用 `moesum_lamport`）；stream `Down_tp` 只能等宽切（7 段 × 1024 通道，或 2 / 14 段），prefill 可不等宽。
    - shared 折叠：Gate/Up 按字节分批，每批输入 ≤ 200 MiB，即最多 29257 行（3.6）；Down 每批仍是 65536 行。
    - 推论：stream 档到 M768 就结束，BM 64（`R > 28`）用不到；AR 的 `moesum_lamport` 若仍到 M1024，stream 档全程走 `moesum_lamport`，流式 `Down_tp`（#10）也用不到，上一条的等宽切法只在调低 `moesum_lamport` 行数后才相关。
  - 定不了、要重测的：decode 上限、上述阈值本身、AR 的 `moesum_lamport` 行数、`Down_tp` N 段宽度与 X / Y 个数、各提前量（寄存器随形状变）。
  - 重调的做法：以最接近的现有形状（这里是 DS）的 `TUNE` 为起点；先用 bench 按 2 的幂扫 M，定出每条边界落在哪两点之间；再在边界两侧逐点同窗 A/B 两种做法（同进程交替计时），耗时比跨过 1.00× 处就是新边界；先发与提前量按编译产物的寄存器档位（每 SIMD 能驻几个 wave）挑候选，以 bench 的中位耗时定。

**舍入次数**：

| 路径 | 各卡逐位一致 | 两次调用逐位一致 | 输出 bf16 舍入次数 | 说明 |
|---|---|---|---|---|
| #1–#3 decode | 是 | 是 | 1 | 本卡路由 f32 累加；各卡交换未舍入的 f32 partial，按卡号序相加后舍入一次 |
| #4、#5、#9 Qwen 流式 | 是 | **否** | 每条路由 1 次 + 跨卡 1 次 | Down 用 bf16 原子加，落地顺序不定；跨卡和由 owner / all-reduce 算，各卡同 bit |
| #6–#8 `moesum_lamport`、`reduce_flag` | 是 | 是 | 3（路由行、本卡 partial、跨卡和） | 本卡按槽号序 f32 加，跨卡按卡号序 f32 加 |
| #10 DS / MTP 流式 `Down_tp` | 是 | 是 | 3 | 与「Down → `reduce_flag`」逐位相同 |
| #11、#12 prefill | 是 | 是 | 3 | 路由行舍入平局远离 0；Qwen 与 DP 的行 scale 移到求和时乘：bit 与「Down → `reduce_flag`」不同，#12 与 #11 也不同 |

- **中间量化点**：`x` 与 `mid` 按行量化成 FP8（2.3）；prefill 档 Gate/Up 先把 `mid` 舍入成 bf16 再量化（多一次舍入，精度守护用例核过误差 ≤ 按行量化 f32 的 1.05 倍）；decode、stream 档的 `mid` 是 f32。
- **shared**：decode 档在 f32 里与 routed 一起加；折叠时 shared 的输出先存成一行 bf16，再当一条路由加。
- M 块内同一 expert 各行的先后不定（3.1 B），不影响结果：每条路由单独算，求和按 `loc` 与槽号。
- 单独 all-reduce（#4）用 aiter 的 custom all-reduce；它不可用、不接受这个张量，或每卡输出到 RCCL 门槛时退回 RCCL，RCCL 下的逐位性质没有用例（依据未记录）。
- RCCL 门槛取两者实测等耗时的点：TP2 6 MiB（6.25 MiB 时都是 173 µs）、TP4 13 MiB；白名单里 #4 的输出不到 2 MiB（更大的融合求和），用不到。
- 超时之后：缓冲里可能留下晚到的包，之后的调用也会错，直到集体重置（2.4）。

**DP 与 AR 的其余差别**（入口见 [3.1 A](#a-dp-入口)，出口见 [3.5](#35-跨卡求和)，逐位规则见上表）：

- 入口之后各卡都有全量 `M` 行的 `xq` / `xs` 与路由，①–④ 与 AR 一样在 `M` 行上算：前端只排序不量化（`a8w4_stream_sort`），Gate/Up 直接吃 `xq`。入口缓冲放不下时退回 bf16 all-gather（3.1 A）。
- 出口：owner 固定是 token 的 home 卡，只写本卡 `out [M_r, H]`，无需广播、`landing` 或最后的拷贝；prefill 末步只等不拷（`a8w4_down_rs_wait`）。stream 档的 Down 不融合求和，最后一步是 `moesum_lamport` 或 `reduce_flag`（理由见上表 ⑤ DS / MTP 一行）。
- 标签规则：跨卡 kernel 叫 `a8w4_<前段>_<ar|rs|ag>[_lamport|_flag]`，前段是融在集合操作之前的计算（没有前段 = 输入已是本卡 partial），`Down_tp` 的第二个 kernel 再接 `_gather` / `_wait`。协议词只在同一前段有两种协议时写：lamport = 数据即旗（同 aiter custom_all_reduce 的 Lamport），flag = 数据与 epoch 旗分开写（2.4）。shot 数不进名字：AR 下除 decode 交换（one-shot）外都是 two-shot，rs 只做一跳（reduce-scatter 到 home 卡）。
- 逐位关系：decode 与 stream 档的入口量化字节与 AR 前端相同，home 卡按卡号序 f32 相加、只舍入一次，与 AR 的 owner 相同（用例 `test_dp_entry_and_sum_order` 核了 `M_r` 1 / 4 / 32，分别落在 #3、#7、#8）。prefill 的 DP（#12）把行 scale 移到求和时乘（3.5 D），DS / MTP 的 AR（#11）没有移；#12 另由同一用例核「home 卡收到的各卡 partial 按卡号序相加、只舍入一次」。
- AR 为什么不移行 scale：换成现在的计算体后试过，kernel 只快 0.5–1%，66 例合计不到 0.05%，还要改用例期望的 bit，没做（提交信息）。
- 前提：每卡每次调用至少有 1 个 home token（`M_r ≥ 1`），跨调用复用的论证依赖它（2.4）。

</details>

## 2. 公共机制

### 2.1 权重格式与解码

加载时把 MXFP4 权重转成私有布局：fp4 码按 MFMA 取数顺序排成权重块（64 个 lane 各读 8 B 正好读完一块）；每 32 个 K 的指数存成相对本行最大指数的差 `d`（上限 11）；每行一个通道因子，留到收尾统一乘。解码查小表：`d` = 0–11 各一张、每张 8 项「幅值 → FP8 字节」（下文「一套小表」指这 12 张），kernel 按每组的 `d` 取那一张，在寄存器里把 fp4 解成 FP8，直接当 MFMA 操作数；比本行最大组小 2^11 倍以上的组被存成 0，是全布局唯一的误差来源；代价是解码要额外的 VALU。

<details><summary>三份数组 · 解码的算术 · 小表从哪来 · 试过不行的</summary>

私有布局与 dense A8W4 GEMM 共用；权重块 = 16 行 × K64，512 B。

合并时的约定：它就是 gemm-a8w4 分支上 dense A8W4 GEMM 的 fd2 布局（每个 expert 一份），从布局常量到 fp4 → FP8 解码的辅助代码与那边逐字一致，谁后合入谁就直接引用对方的。

每个 expert 三份数组：

- **fp4 码**：按权重块存，块内字节顺序就是 MFMA 取数顺序：lane `16g + i` 读第 `i` 行的 K16 组 `g`，解码后直接是两条 MFMA 的操作数（2.2）。
- **指数差 `d`**：MXFP4 每 32 个 K 共用一个 E8M0 指数码 `code`；存 `d = min(cmax − code, 11)`（`cmax` 为本行最大指数码）。一个 32 位字装同一行连续 4 个 K64 步里同一半（前或后 32 个 K）的 `d`，一个 lane 每 4 步读一个字。
- **通道因子**：每行一个 f32，`s = 2^(cmax − 132)`。

**寄存器内解码（fp4 → FP8）**：

- fp4 = 1 位符号 + 3 位幅值 `m ∈ {0, 0.5, 1, 1.5, 2, 3, 4, 6}`，解成 FP8 值 `m · 2^(5−d)`；乘通道因子正好还原：`m · 2^(5−d) · 2^(cmax−132) = m · 2^(code−127)`。
- 8 项小表「幅值 → FP8 字节」，`d` 每加 1 每项的指数域减 1；用字节置换指令查表（一条查 4 个字节）再拼符号位。
- **为什么 `d` 上限是 11**：0.5 在 `d = 0` 时指数域是 12，减 11 次到 1（最小正规数 `2^−7`）；再减就进非正规编码，「指数域减 1 = 值减半」不再成立。所以比本行最大组小 `2^11` 倍以上的组整组存 0。

**小表从哪来**：

- decode、stream：序言把一套小表（`d` = 0–11 共 12 张、每张 8 B）写进 LDS，用时一条 VALU + 一次 8 B 的 LDS 读，代替现算的 4 条 VALU。谁写：
  - decode Gate/Up：WG 的前 12 个线程各写一张，全 WG 共用这一套，各 wave 靠序言里的 barrier 读到；
  - stream 的 Gate/Up 与 Down、decode 槽对 Down：每个 wave 都把整套写到同一处（字节相同），只读自己写的，不用 barrier；stream 按 lane 0–15 写 16 张，`d` = 12–15 的 4 张用不到；
  - decode 单槽 / 混合 Down：每个 wave 写自己的一套。
- stream BM 64 的 Gate/Up 为把 LDS 压到 16 KiB 改成现算（3.2 B）。
- prefill：每个 lane 每个 K128 步现算一张（2.2 的 K 重排保证一步只用一张）。

**代价**（单卡测量）：每行 16 个值 15 条 VALU，其中 14 条是「4 位存储 + 字节置换查表」的下限；解码 VALU 占 stream Gate/Up 时间的 15–26%。
一行两个字的半字节移位合成一次 64 位移位（越过字边界的位被掩掉），比两个字分开移位每行少 2 条 VALU。

**试过不行的**：成对的小表索引：每行省 0.5 条、BM 16 的 Gate/Up 快 0.8–1.1%（单卡测量），但要改布局、与 dense GEMM 分叉，没用。

</details>

### 2.2 成对读取

decode 与 stream 的读权重指令多：decode 受读延迟与指令数限制，stream 的读指令与解码 VALU、激活搬运争发射、离带宽上限还远（1.1）。所以每个 lane 一次读 16 B、覆盖两个权重块：读指令减半、MFMA 条数不变。两种成对：

- **行成对**：两块是同一 K64 步里相邻的两组 16 行（stream / prefill 的 Gate/Up 是 gate 块与同通道的 up 块）；每个通道的乘积与累加顺序不变，与每 lane 8 B 的读法逐位相同。
- **块成对**（只在 decode）：两块是同一组 16 行的相邻两个 K64 步（Gate/Up），或两个槽的同一步（槽对 Down）；分组与 8 B 读法不同，但顺序固定，可复现、各卡一致。

<details><summary>lane 映射 · 三种读法 · 块成对怎么取结果 · 激活操作数</summary>

实测：流式读指令 226 → 126（单卡测量）。prefill Down 读不是瓶颈，不成对（下表第一行）。

这是实现必须遵守的接口契约：权重布局（2.1）、激活怎么取、收尾从哪个 lane 取回结果，都由它决定。下文 lane 号 `16g + i` 里的 `g` 指它在一个 K64 步里管第 `g` 个 K16 组，MFMA 的行号写 `m`、列号写 `n`（不与平均行数 `R` 混用）。

```text
一条 FP8 MFMA 16×16×32：64 个 lane，lane l = 16·g + i（g = 0..3：第 g 个 K16 组；i = 0..15）
  lane l 给 A 的第 i 行、B 的第 i 列各 8 个值（第 g 个 K16 组里的 8 个 K）；结果 D 的第 i 列、第 4g..4g+3 行留在 lane l
  一个 K64 步 = 两条 MFMA（c = 0、1）：lane 读到的 K16 组前 8 个 K 进 c = 0，后 8 个进 c = 1
```

三种权重读法（lane `16g + i` 读哪一或两行、哪个 K16 组）：

| 读法 | lane `16g + i` 读 | 用在 | 结果 bit |
|---|---|---|---|
| 不成对（8 B） | 第 `i` 行，K16 组 `g` | prefill Down（读不是瓶颈） | 基准 |
| 行成对（16 B） | 块 `⌊i/8⌋` 的第 `2(i%8)`、`2(i%8)+1` 行，K16 组 `g`；累加链 `h`（0、1）取第 `h` 行 | stream / prefill Gate/Up、stream Down、decode 单槽 / 混合 Down | 与不成对逐位相同 |
| 块成对（16 B） | 块 `⌊g/2⌋` 的第 `2(i%8)`、`2(i%8)+1` 行，K16 组 `2(g%2)+⌊i/8⌋`；链 `h` 同上 | decode Gate/Up（两块 = 相邻两个 K64 步）、decode 槽对 Down（两块 = 两个槽的同一步） | 分组与不成对不同，可复现 |

**行成对**：
- 链 `h` 的第 `m` 行（decode 与 Qwen 原子加的 stream Down 是第 `m` 列，1.2）是块 `⌊m/8⌋` 的第 `2(m%8)+h` 行。
- 为什么逐位不变：每个通道仍是激活的第 `g` 个 K16 组乘权重的第 `g` 个 K16 组、两条 MFMA 先后不变，乘积与累加顺序同不成对。
- stream / prefill 的 Gate/Up（块 0 = 16 个 gate 通道，块 1 = 同通道的 16 个 up）：
  - gate 行（`m < 8`）落在 `g < 2` 的 lane，up 行落在 `g ≥ 2` 的 lane，即同一批通道的 gate 在 lane `l`、up 在 lane `l ^ 32`。
  - `SiLU(gate)·up` 要两者在同一 lane，所以收尾时 `l` 与 `l ^ 32` 交换一半累加器，各得 4 个通道的 gate 与 up。
- 交换用跨 lane 置换指令：数据经 LDS 硬件走，不占 LDS 空间、不发 VALU（3.2 D 因此能把它排进不发 VALU 的阶段）。
- stream Down 写 `routes` 时（DS / MTP；块 0、1 = 一个 wave 相邻的两个 N16 块）：lane `16q + t` 正好拿着这一对的第 `8q..8q+7` 个通道（排序行 `t`），一次 16 B 写出，不用交换；Qwen 原子加版 `A`、`B` 对调，lane `16g + i` 拿着排序行 `4g..4g+3` 上相邻的两个通道（两条链各一个），一条 bf16x2 原子加写两个。decode Down（激活广播）：输出第 0 行就是全部 32 个通道。

**块成对**（decode），分三步看：

① lane 映射：权重（`B` 第 `i` 列）与激活（`A` 第 `i` 行）按同一张表取「块、K16 组」。

```text
lane 16g+i 读的（块, K16 组）    i = 0–7              i = 8–15
  g = 0（lane 0–15）             块 0，K16 组 0       块 0，K16 组 1
  g = 1（lane 16–31）            块 0，K16 组 2       块 0，K16 组 3
  g = 2（lane 32–47）            块 1，K16 组 0       块 1，K16 组 1
  g = 3（lane 48–63）            块 1，K16 组 2       块 1，K16 组 3
B 第 i 列 = 权重第 2(i%8)+h 行在这个（块, K16 组）的第 c 半；A 第 i 行 = 激活在同一（块, K16 组）的第 c 半
```

② MFMA 算出什么：`D[m][n] = Σ_g A[m]·B[n]`，只有 `⌊m/8⌋ = ⌊n/8⌋` 时 `A` 第 `m` 行与 `B` 第 `n` 列取的是同一 K16 组，乘积才有意义。
- 第 0 行的列 `n`（`n < 8`）= 通道 `2n+h` 在两块 K16 组 {0, 2} 上的和；第 8 行的列 `n+8` = 同一通道在 K16 组 {1, 3} 上的和。
- 收尾不跨 lane 交换：各 wave 把有意义的元素写进 LDS，一次 barrier 后把列 `n` 与 `n+8` 相加得全 K。
- 代价：收尾多一次相加。

③ 两种用法：

| 用法 | 块 0 / 块 1 | `A` 的各行放什么 | 取哪几个输出 |
|---|---|---|---|
| Gate/Up（3.2 A） | 同一 16 行权重块的相邻两个 K64 步 | 每行都是这个 token（第 0–7 行相同、第 8–15 行相同） | 第 0 行列 0–7、第 8 行列 8–15 |
| 槽对 Down（3.4 B） | 低槽 `2p` 的 expert / 高槽 `2p+1` 的 expert 的同一 K64 步（各 lane 按槽取 expert 偏移） | 第 `i` 行只在 `⌊g/2⌋ = i%2` 的 K16 组（lane 号里的 `g`）放「该槽 `mq` 行的同一 K16 组」，其余放 0（读 LDS 的全 0 行）：偶数行只含低槽，奇数行只含高槽 | 低槽取第 0 / 8 行，高槽取第 1 / 9 行，各乘自己的通道因子、`ms`、路由权重 |

**激活操作数**：
- 激活在内存里是自然 K 序：lane `16g + j` 取第 `j` 行 K64 步里的第 `16g..16g+15` 个字节（FP8 一值一字节），正好是权重 K16 组 `g` 的那 16 个 K。decode 的激活只有一个 token，从 LDS 按 K16 组广播读。
- prefill Gate/Up 在每个 K128 步内重排 K：第 `g` 个 K16 组的 lane 在两个 K64 半步里读同一个 K32 组（一个 MXFP4 指数组），每个 lane 每步只建一张小表；从 LDS 读激活时按同样的重排取。

**shared 的 FP8 权重**（decode 混合 Gate/Up）：按 16 行 × K64 的块存、不解码，直接当操作数；一个 WG 算 8 个通道：lane `16g + n` 读 K16 组 `g` 的 gate 行（`n < 8`）或同通道的 up 行（`n ≥ 8`），一条 MFMA 的 16 列 = 8 个 gate + 8 个 up，4 个 wave 各管 K 的四分之一。

</details>

### 2.3 按行量化

`x` 与 `mid` 都按行量化：`scale` = 这一行 |x| 的最大值 / 240（E4M3FNUZ 的最大值），`q = RNE(x / scale)`，与 torch 的 IEEE 除法逐位一致。为省 VALU，每行只求一次倒数，再用 FMA 修正（`x` 的量化点 1 次；`mid` 的量化点 2 次，prefill 的 bf16 `mid` 也是）。所有量化点（前端、两个行量化 kernel、decode 核内、DP 入口、shared 中间步）产出完全相同的字节。

<details><summary>修正为什么够 · 退回逐值除法</summary>

- 全零行的 scale 取 1；极端行退回逐值除法（见下）。
- `|x| ≤ amax` 保证商不超过 240，不用另外限幅；`−0` 存成 `+0`。
- 为什么不逐值除法：两个 decode kernel 受 VALU 限制，逐值除法约占一个 wave 三分之一的 VALU。所以每行只求一次倒数，再用 FMA 修正（Markstein）：

```text
inv = RN(1 / scale)                 每行一次 IEEE 除法
q   = RN(v · inv)
q   = q + (v − q · scale) · inv     修正 1 次：输入是 bf16 时已与除法逐位相同（全部 bf16 值 × 全部 bf16 行最大值穷举核过）；x 的量化点用它
                                    修正 2 次：得到正确舍入的商；mid 的量化点都用 2 次（含 prefill 的 bf16 mid）
```

- **退回逐值除法**：行最大值太小、太大或含 NaN / Inf（残差可能下溢）的行；各量化点的判据：
  - 多数按行最大值（非零且 < 2^-60、≥ 2^127 或 NaN）；DP 入口按行 scale（< 2^-60、> 3e38 或 NaN）；`a8w4_row_quant_fp8` 只看 scale < 2^-64（输入约定是有限值）。
  - 「太小」的界：从它起，修正里还能决定非零 FP8 字节的中间量都是正规数，结果与 denormal 模式无关。
- 试过另一种判定、不用：乘近似倒数（与真商相对误差 < 2^-21），把商乘 (1 ∓ 2^-20) 后两端各舍入到 FP8，相同就精确，否则整个 wave 退回逐值除法（为什么不用见 3.1 A）。

</details>

### 2.4 跨卡同步

各卡用 hipIpc 互相映射一组布局相同、不缓存的缓冲——`inbox`（owner 收各卡 partial）、`landing`（其余卡收 owner 广播的和）与旗——kernel 直接读写别的卡的内存。`W` 份 partial 一律按卡号序在 f32 里相加、只舍入一次。跨卡状态全在设备上，各卡同序调用即自动对齐，所以能被 CUDA graph 重放。对方的数据到没到，靠两种协议判断：

- **数据即旗**（decode 交换、`moesum_lamport`）：接收缓冲平时存哨兵（kernel 写不出的 NaN），逐字轮询到不是哨兵就是到了。
- **epoch 旗**（DP 入口、`reduce_flag`、`Down_tp`）：先写数据 → 等写落地 + barrier → 再写一个 4 B 的旗 = 本次 epoch（设备上的计数，每次调用 +1）；收方轮询到旗再读数据。
- **有界等待**：每次等待最多 10 s，超时就放弃、置粘滞错误位，这次输出作废但不挂死；上层查到错误位后集体重置。

<details><summary>缓冲与 owner · 两种协议的取舍 · 可见性 · 跨调用不覆盖 · 不会死锁</summary>

- decode 交换的是未舍入的 f32，其余送的是已舍入成 bf16 的 partial。
- 同一实例第一次跑某个 M 时等待上限放宽到 300 s（对方可能还在编译）。

**为什么先写进对方的 `inbox` / `landing` 再由对方拷**：`out` 和入口的输出是每次调用传入的普通张量，不在共享映射里，别的卡寻址不到。

**共享缓冲多大**（每卡；`m_max` = 建层时给的批上限，DP 为 `W` × 每卡 token 上限）：

| 缓冲 | 谁用 | 字节 | 例 |
|---|---|---|---|
| decode 交换的 f32 `inbox`（两套） | 3.5 A | `2·W·32·H·4`（最多 32 行） | DS 5.2 MB |
| `moesum_lamport` 的 `inbox` + `landing`（两套） | 3.5 B | `2·(W+1)·mid_m·H·2`（`mid_m` = `moesum_lamport` 的行上限，DS AR 1024） | DS 105 MB |
| `reduce_flag` / `Down_tp` 的 `inbox`、`landing`（各一套，epoch 旗） | 3.5 C、D | 各约 `m_max·H·2` | DS `m_max` 32768：各 335 MB |
| DP 入口的 `inbox` | 3.1 A | `m_max·(H + 128)`（≥ 2^31 时不建，3.1 A） | — |
| 旗、epoch、完成计数、奇偶位 | 各 kernel | 按 tile / 单元数，KB–MB 级 | — |

- 本卡的中间量不在共享缓冲里：`routes` 按排序行开（含填充行），`M·TOPK·H·2` 字节量级（3.4 C）。
- **owner**：
  - AR 把 token tile（`moesum_lamport` 里是更小的单元）按编号轮流分给各卡（`owner = 编号 % W`），同时在途的 tile 用上所有卡间链路；owner 收齐、相加、写本卡 `out`，再写进其余卡的 `landing`，其余卡拷进自己的 `out`。
  - decode 档不设 owner，每张卡收齐各卡 partial 自己加。
  - DP 的 owner 就是 home 卡，只写本卡 `out`，不广播。

**两种协议的取舍**：

| | 数据即旗 | epoch 旗 |
|---|---|---|
| 谁用 | decode 交换（3.5 A）、`moesum_lamport`（3.5 B） | DP 入口（3.1 A）、`reduce_flag`（3.5 C）、`Down_tp`（3.5 D） |
| 发 | 直接把数据写穿到对方的接收缓冲 | 先写穿数据 → 等写落地 + barrier → 再写穿旗 = 本次 epoch |
| 收 | 接收缓冲平时存哨兵；逐字轮询到不是哨兵就是到了 | wave 0 系统级轮询旗到本次 epoch → barrier → 再系统级读数据 |
| 跨调用复用 | 收完写回哨兵；缓冲两套，每个交换单位一个奇偶位轮换 | epoch 存在设备上、每次调用 +1；旗只留最近的值，不用清 |
| 为什么用它 | 省掉单独旗的一趟跨卡往返：这个大小上 aiter 的 custom all-reduce（数据即旗）快过 `reduce_flag` / `Down_tp` | 只写一个 4 B 旗，不用逐字查、不用复位哨兵；大输出改用它的对比实测依据未记录 |
| 代价 | 每个字都要查、收完都要写回哨兵，缓冲按数据量开两套（`moesum_lamport` 到 M1024 每卡约 105 MB） | 多一趟旗的往返；先写后旗要等写落地 |

**有界等待的细节**：错误位已置时再等只轮询一次（一张卡掉线只花一次超时）；epoch 协议里 owner 等不齐时仍发旗、带「中毒」位，晚到的卡读到也置错误位；集体重置把旗、epoch、计数清零，把哨兵缓冲重新填满。

**可见性：写穿与「等写落地」**：
- 写穿 = 系统级缓存策略：写直达目标内存、读绕过 cache。gfx942 有 4 个 XCD，L2 各自独立，所以跨卡、以及同一次 launch 里跨 XCD 传的数据（`Down_tp` 的 `routes`、`loc`、partial）都用写穿：同一张卡上不同 WG 之间传数据也要这样做。
- 发布 = 数据写出 → 等本 wave 访存计数归零 → WG barrier → 系统级写旗；获取 = wave 0 系统级轮询旗 → barrier → 系统级读数据；同卡的完成计数用设备级原子加、系统级轮询。
- 数据即旗没有旗也没有 fence：一个 16 B 的包可能分几次落地，所以每个半字（`moesum_lamport`）或字（decode 交换）都单独查是不是哨兵。
- **哨兵**：kernel 写不出的 NaN（算出的值恰好是它时改发另一个 NaN）。超时可能在缓冲里留下晚到的包，之后的调用会错，直到集体重置把缓冲恢复成哨兵、奇偶位清零。

**数据即旗为什么两套缓冲就够**：
- 本卡第 `n` 次调用写对方的缓冲 `b`，同一交换单位下次写同一套 `b` 是第 `n+2` 次。中间第 `n+1` 次本卡收到了对方的数据，而对方发它时自己第 `n` 次的 kernel（含写回哨兵）已经结束——同一条 stream 上的 kernel 按顺序执行。
- 只有一套时，第 `n+1` 次的数据可能赶在对方复位第 `n` 次之前到达、被复位抹掉。
- 前提：每次调用每张卡都从每个对方收到数据——decode 交换的 AR 天然满足；`moesum_lamport` 的 AR 要单元数 `M·H/512 ≥ W`；DP 要 `M_r ≥ 1`。

**epoch 协议为什么不会提前覆盖**：
- `reduce_flag` / `Down_tp`：
  - 非 owner 下次写 owner 的 `inbox` 之前，本次 kernel 必已等到 owner 的 AG 旗（owner 读完 `inbox` 才发；DP 不拷也要等）。
  - owner 下次写某卡的 `landing` 之前，必已收到那张卡下次的 RS（那张卡拷完本次 `landing` 才发）。
  - `Down_tp` 的旗槽按（N 段，tile）固定，换 N 段数的调用也落在同一个槽。
- DP 入口：下次写对方 `inbox` 之前，本次出口的 reduce-scatter 必已收齐各卡数据，而对方是在自己入口拷贝结束之后才发的。

**为什么不会死锁**（各跨卡 kernel 共用的三条；对方根本不来时由有界等待兜底）：
- ① 先发后等：每个等待者在等之前已把自己要发的数据发出（decode 交换、`moesum_lamport`、DP 入口的推、`reduce_flag` 的非 owner）。
- ② 只等「同号」或「编号更小」的 WG：各卡同号 WG 按同序处理相同的单位，`Down_tp` 里被等方在 grid 里排在前面。
- ③ 按 XCD 编号派发：WG `i` 落在 XCD `i mod 4`，每个 XCD 内按编号从小到大派发上 CU，编号最小的未完成 WG 总在 CU 上跑，等待链必然走到头。这是硬件的派发行为：decode 交换、`moesum_lamport`、`reduce_flag`、`Down_tp`、DP 入口不会死锁的论证都依赖它；万一不成立由有界等待兜底。
  - 设了 CU 掩码、或别的进程在同卡跑 matmul 时仍成立（实测）：一个探测 kernel 记下每个 WG 落在哪个 XCD / CU 与开始时刻，grid 1–16384 下 WG `i` 都在 XCD `i mod 4`，没有例外；XCD 内按编号开始（各 WG 自旋 20–260 µs 不等时，比低编号早开始的最多早 0.48 µs，在时间戳抖动内）。
  - CU 掩码（`HSA_CU_MASK`）的位 `b` 管 XCD `b mod 4` 的一个 CU；某个 XCD 的位全为 0 时驱动不报错、也不关掉它，照用它的全部 20 个 CU，所以「某个 XCD 一个 CU 都不剩」造不出来。
  - 用例 `test_cu_mask_and_shared_gpu`：每个 XCD 只留 1 个 CU、或每张卡另起进程连发 matmul 时，5 种跨卡协议各调 3 次（DP 入口 + decode 交换、`moesum_lamport`、`reduce_flag`、流式与 prefill `Down_tp` 各一个 M），等待上限调到 2 s；每次要么算对，要么干净超时、`reset()` 后恢复，不挂住。
  - 只留 1 个 CU 时都算对、没有错误位，每次调用（最慢的卡，含 host）1.2–33 ms，独占全部 CU 时 0.6–2.3 ms。
  - 同卡另有 matmul 进程时，压测共约 2.6 万次调用（各轮中位 2.1–25 ms）只有 1 次等待超时：DP `M_r` 1 的 decode 交换，3 张卡等满 2 s、置错误位、`check_errors()` 抛错，`reset()` 后照常，第 4 张卡输出正确。之后约 2.57 万次（其中 2.1 万次用默认的 10 s 上限）没再出现；是某张卡晚到 2 s 以上、还是互等到上限，分不出，原因未定位。
  - 两个都在 GPU 内自旋等卡的多卡作业同占一组 GPU 时，两边的 WG 会占满对方要用的 CU、互等到上限，所以 GPU 仍建议独占（[README 第 2 节](README.md#2-用法)）。

</details>

## 3. 从前往后：各步的 kernel

按一次调用的先后：3.1 ① 前端 → 3.2 ② Gate/Up → 3.3 ③ 行量化 → 3.4 ④ Down → 3.5 ⑤ 跨卡求和 → 3.6 shared。卡片统一为用在哪 → 输入 → 输出 → 任务划分（变体表 → grid 公式 → 例子表 → 其余）→ 数据放置 → 流水线 → 关键设计，理由与实测在末尾折叠里；流水线是一张「序言 → 循环 → 收尾」流程图，照代码的发出顺序、调度与数据依赖画：首行「常量：」写这张图对应的形状，循环写成带起止的 `for`，只在部分迭代做的事行首写 `[条件]`，常量（K64 步数、N64 块数、每步发哪几个读……）直接代进图里；图例在 [3.1 A](#a-dp-入口) 写全。变体表一行一个变体，寄存器取自编译产物；「WG tile」写一个 WG 从开始到结束算的全部输出，WG 内循环的写总量与次数（[1.2](#12-符号与术语)），「每个 wave 管什么」也按这个总量写；每 SIMD 最多 8 个 wave，「wave / SIMD」写一个 WG 在每个 SIMD 上占几个 wave → CU 放满时每个 SIMD 共几个，每 CU 几个 WG 再受 LDS（每 CU 64 KiB）与 SGPR 限。例子表的「每 CU」= WG 数 ÷ 80，「几轮」= WG 数 ÷（80 × 每 CU 几个）向上取整，1 轮 = 全部 WG 能同时驻留；各 kernel 的总览见[第 4 节](#4-资源与占用一览)，三档各自的思路见 1.1 的折叠。

### 3.1 前端

#### A. DP 入口

- **用在哪**：DP（#3、#7、#8、#12）在 ① 之前的入口，标签 `a8w4_quant_ag`。
- **输入 → 输出**：本卡 `x` bf16 `[M_r, H]` 与路由 `[M_r, 槽列]` → 每卡都有全部 `M` 行的 `xq` FP8 `[M, H]`、`xs` f32 `[M]` 与路由，字节与 AR 的前端量化相同。
- **任务划分**（每个变体行下面是它各模型的完整流程，点开看：流水线主路径叠上它的改动包，行尾 ◀Ⓑ = 与主路径不同、由包 Ⓑ 改的；这里只有一种流程，就是主路径）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td><code>quant_ag</code></td><td>DP 的入口（#3、#7、#8、#12）</td><td>4（寄存器）</td><td>104 → 4</td><td>0</td><td>本卡 c 组 × 4 行 × <code>H</code>，逐组量化并推给其余 3 张卡，再逐组拷入它们推来的同号组；WG <code>w</code> 管第 <code>w</code>、<code>w</code> + grid、… 组，c = ⌈(⌈<code>M_r</code>/4⌉ − <code>w</code>) / grid⌉：<code>M_r</code> ≤ 1024 时 1 组，<code>M_r</code> 2048 时 2 组，8192 时 8 组（32 行）</td><td>4</td><td>1 → 4</td><td>4×1</td><td>每组的第 <code>i</code> 行（整行 <code>H</code> 个值；c 组共 c 行，拷入时同样取各卡同号组的第 <code>i</code> 行）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS / MTP（DP，#3、#7、#8、#12） · 主路径</summary><pre>常量：H = 5120 = 5 段 × 1024 个值（每 lane 每段 16 个）；W = 4 张卡（本卡外 3 张）；一组 = 4 行，wave i 管第 i 行
      grid = min(256, ⌈M_r/4⌉) 个 WG；共 ⌈M_r/4⌉ 组，WG w 管第 w、w + grid、… 组
序言
  读本 WG 的 epoch（本次值 = 存的 + 1）与各卡 inbox、旗的地址 → 等
for q = w, w + grid, … &lt; ⌈M_r/4⌉（推第 q 组；运行时循环，越界行的读写都作废）
  发读 x 行（5 段 × 每 lane 2 个 16 B）| 发读这一行的路由 id、路由权重
  → 等 x 行 → 行最大值 → scale、倒数（[极端行] 这一行逐值除法）
  → for c = 0 … 4（第 c 段 = 值 1024c … 1024c+1023；编译期展开）
      量化 → 写本卡 xq | 依次写穿本卡 +1、+2、+3 号卡的 inbox
  → 等路由 → 写本卡 xs、路由 id、路由权重 | 写穿其余 3 张卡 inbox 的行尾
发布与等待
  等写落地 → b → 线程 0 在其余 3 张卡置旗 F[w][本卡] = epoch
  → wave 0 轮询本卡上其余 3 张卡 s 的 F[w][s] 到 epoch（有界等待，超时置入口错误位）→ b
for q = w, w + grid, … &lt; ⌈M_r/4⌉（拷第 q 组；运行时循环）
  发读本卡 inbox 里其余 3 张卡推来的这一组行（各 5 段 FP8 + 行尾，系统级读）→ 等 → 写本卡 xq、xs、路由 id、路由权重
收尾
  线程 0 存回 epoch</pre></details></td></tr>
</tbody>
</table>

  - grid = min(256, ⌈`M_r`/4⌉)：每 4 行一组，WG `w` 依次取第 `w`、`w` + grid、… 组（`M_r` ≤ 1024 时每个 WG 只 1 组）。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | `M_r` 8192 | (256, 1, 1) | 256 | 3.2 | 1 |
  | `M_r` 1 | (1, 1, 1) | 1 | 约 0.01 | 1 |

- **数据放置**：不用 LDS；`inbox` 每行 = FP8 行 + scale + 路由 id + 路由权重；每个 WG 对每张来源卡一面 epoch 旗。
- **流水线**（epoch 旗；一个 WG 先推完自己的各组，再统一等、拷；`F[w][s]` = 第 `w` 个 WG（WG 号，不是卡号）收来源卡 `s` 的那面旗）：

```text
常量：H = 5120 = 5 段 × 1024 个值（每 lane 每段 16 个）；W = 4 张卡（本卡外 3 张）；一组 = 4 行，wave i 管第 i 行
      grid = min(256, ⌈M_r/4⌉) 个 WG；共 ⌈M_r/4⌉ 组，WG w 管第 w、w + grid、… 组
序言
  读本 WG 的 epoch（本次值 = 存的 + 1）与各卡 inbox、旗的地址 → 等
for q = w, w + grid, … < ⌈M_r/4⌉（推第 q 组；运行时循环，越界行的读写都作废）
  发读 x 行（5 段 × 每 lane 2 个 16 B）| 发读这一行的路由 id、路由权重
  → 等 x 行 → 行最大值 → scale、倒数（[极端行] 这一行逐值除法）
  → for c = 0 … 4（第 c 段 = 值 1024c … 1024c+1023；编译期展开）
      量化 → 写本卡 xq | 依次写穿本卡 +1、+2、+3 号卡的 inbox
  → 等路由 → 写本卡 xs、路由 id、路由权重 | 写穿其余 3 张卡 inbox 的行尾
发布与等待
  等写落地 → b → 线程 0 在其余 3 张卡置旗 F[w][本卡] = epoch
  → wave 0 轮询本卡上其余 3 张卡 s 的 F[w][s] 到 epoch（有界等待，超时置入口错误位）→ b
for q = w, w + grid, … < ⌈M_r/4⌉（拷第 q 组；运行时循环）
  发读本卡 inbox 里其余 3 张卡推来的这一组行（各 5 段 FP8 + 行尾，系统级读）→ 等 → 写本卡 xq、xs、路由 id、路由权重
收尾
  线程 0 存回 epoch
```

图例（第 3 节各图通用）：首行「常量：」= 这张图对应的形状取值，图里的数都按它代好；`for x = a … b`（一次迭代做什么）= 循环，x 依次取 a 到 b（含两端），循环体缩进一级；`for x = a, a + s, … < n` = 步长 s、到 n 之前为止；编译期展开的循环注明「编译期展开」，运行时循环写明次数怎么来。
`→` 必要先后；`|` 穿插、不定精确顺序；「等 X」= 用之前等异步读 X 到达（编译器按数据依赖插入的等待也写出来）。
`[条件]` = 只在条件成立时做：写在行首（缩进与开头的 `→`、`|` 之后）时管这一行余下的步骤和它缩进更深的续行，写在行中时只管紧跟的一步。
`b` = WG barrier：各 wave 先等自己的 LDS 读写完成再会合，不等全局读；`b（不等 LDS 写）` = 会合前不等本 wave 的 LDS 写，只用在持久化版的内存阶段末（3.2 D），这次写由同组下一个计算阶段的末尾显式等。
「等写落地」= 等本 wave 发出的全局读写全部完成（跨卡 / 跨 WG 发布前用；访存计数读写共用、按发出顺序完成，所以连带等掉已发出的预取读）；写穿 / 系统级读 = 绕过 cache 直达内存；「有界等待」= 轮询间短暂休眠，超时放弃并置错误位，错误位已置时只查一次（2.4）。
调度屏障 = 编译器不把指令挪过它（只管编译时的排序，硬件照常执行，不是 b）；调度区 = 两个调度屏障之间的一段，编译器只在区内重排，可按给定的 MFMA / VALU 比例交错。
优先级 0 / 3 = wave 的发射优先级（0 最低、3 最高），同一 SIMD 上几个 wave 都有指令可发时先发高的：持久化 Gate/Up 计算阶段 3、内存阶段 0；prefill Down 算 N64 块时 3、其余 0。
钉住 = 插一条空的内联汇编：算出这个值的指令留在它之前、用它的留在它之后，防编译器把 MFMA 链与解码挪过 b。
跨 16 lane 交换（指数差字）：lane `l` 与 `l^16` 管同样的行、同一半 K，本该读同样的字；改成各读相邻两组（每组管 4 个 K64 步）中的一组（每 lane 8 B）再互换，一次读供两组用。
交换一半累加器（lane `l` 与 `l^32`）：行成对后 gate 块的行在 lane 0–31、同通道 up 块的行在 lane 32–63；两 lane 互换一半累加器，各自凑齐同 4 个通道的 gate 与 up，再算 SiLU(gate)·up（2.2）。
越过最后一个迭代的预取 / 解码 / 写入跳过（多数图已用 `[k ≤ …]` 这类条件写明界）；乒乓 kernel 另配阶段时间线，多角色 kernel 每个角色一张图；缓冲生命周期表（为什么一个 b 够）放在用到它的那节折叠里。
有几个变体的 kernel 只画一张主路径图（图头写明是哪个变体），其他变体的差别写成改动包（图下的折叠，按字母顺序叠加）；别的模型只是取值不同的，做成「常量」包、排在最前（少数常量包改的是某个变体包加进来的行，只能排在它后面），完整流程里就都是代好数的具体流程；每个变体的完整流程折叠在任务划分表里它那一行下面，行尾 ◀Ⓑ = 与主路径不同、由包 Ⓑ 改的（几个包都改过就写几个字母）。完整流程是主路径按标题里的包依次叠出来的（生成的：改流程只改主路径与改动包，再重新生成）。<!-- 重新生成：mf doc gen kernels.md -->

- **关键设计**：各卡只量化自己的行、传 FP8，替代「all-gather bf16 + 各卡再量化全部 `M` 行」：字节减半、不重复量化，DP 约快 6%。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 任务细节：wave `i` 管一组的第 `i` 行；一行沿 `H` 每 1024 个值一段、每 lane 16 个；第 `r` 卡的行落在各卡的 `[r·M_r, (r+1)·M_r)`。
- 先写对方 `inbox` 再由对方拷：输出是普通张量、别的卡寻址不到（2.4）。
- 量化用正确舍入的倒数 + 1 次修正（穷举核过），不用「判不准就整个 wave 退回除法」的判定（2.3）：遇到舍入平局时一行慢几 µs。
- 不会死锁：推从不等，WG `w` 只等各卡的 WG `w`（各卡 WG 数相同）。
- 推送按卡号从本卡 +1、+2 … 依次推（模 `W`）：各卡同时从不同的链路开始。
- 入口缓冲 `W·max_local_tokens·(H + 128)` 字节超过 32 位偏移时（`H` 5120：每卡 token 上限 > 102300）不建，退回 bf16 all-gather 再像 AR 一样由前端量化，字节与融合入口相同。
- 退回时每卡 `x` 到 6 MiB 起改走 RCCL、路由仍走 aiter 的 custom 汇集：两者在 `H` 5120、`M_r` 614 实测等耗时（184 / 183 µs）。
- 入口之后前端只排序（`a8w4_stream_sort`，3.1 B）；decode 档的混合 Gate/Up 直接读 `xq`、全部先发（3.2 A）。
- epoch 按 WG 存在设备上；旗只留最近一次的低 30 位。
- 评估过没做：Gate/Up 先算只含本卡 token 的 M 块、把入口藏到计算下面（DP 约 +0.3%，要多读一遍权重）；把入口并进 decode 的第一个 kernel（估计 ≤ 1%）。

</details>

#### B. 排序与量化

- **用在哪**：stream 与 prefill 档（#4–#12）的 ①，标签 `a8w4_stream_prep`；DP 的 `x` 已在入口量化，同一个 kernel 只发排序 WG，标签 `a8w4_stream_sort`。
- **输入 → 输出**：路由 `[M, 槽列]`、`x` bf16 `[M, H]` → 排序表、`loc` `[M, 槽列]`、`xq` FP8 `[M, H]`、`xs` f32 `[M]`；Qwen 流式（#4、#5、#9）另把 `out` 清零。
- **任务划分**（每个变体行下面是它各模型的完整流程，点开看；标题写在流水线主路径上叠了哪些改动包）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td><code>stream_prep</code>：Qwen</td><td>#4、#5、#9、#11</td><td>6（寄存器与 LDS）</td><td>75–76 → 6</td><td>9.8 KiB</td><td>量化 WG 4 行 × <code>H</code>；排序 WG S 段 × 256 条路由，逐段落位（段数 P = ⌈R/256⌉，S = ⌈P/64⌉：P ≤ 64 时 1 段；Qwen TP2 M4096 3 段 = 768 条，M32768 22 段），另写 expert e（e % n = 本 WG 号）的 M 块号与填充行；计数时每个排序 WG 都扫全部 R 条（一轮读 4096 条）</td><td>4</td><td>1 → 6</td><td>4×1</td><td>量化 WG：一行 <code>x</code>（流式顺带把 <code>out</code> 这一行写 0）；排序 WG：每段的第 64<code>i</code> … 64<code>i</code>+63 条路由（S 段共 64S 条），每线程每段一条</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen 流式（#4、#5、#9，TP2 M7–2052、TP4 M11–2611） · 主路径 + Ⓒ 清零 out</summary><pre>常量：R = 11·M 条路由（10 个 routed 槽 + 融合 shared 的末槽，E = 513）；BM 16 / 32 / 64（按 R）；H = 2560 = 5 段 × 512 个值（每 lane 每段 8 个） ◀Ⓒ
      每段 256 条路由、每轮 4096 条；段数 P = ⌈R/256⌉，每个排序 WG 管 S = ⌈P/64⌉ 段，排序 WG n = ⌈P/S⌉ 个（≤ 64）；其余 ⌈M/4⌉ 个是量化 WG
排序 WG（第 g 个管第 gS … gS + S − 1 段）
序言
  发读本 WG 第一段的路由 id、路由权重（每线程一条，落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id（每线程 4 个 16 B）
for r = 0 … ⌈R/4096⌉ − 1（计数第 r 轮；运行时循环，每个排序 WG 都扫全部路由）
  发读第 r+1 轮的 id
  | 等第 r 轮 → 逐条 LDS 原子加 cnt[e]；[第 r 轮有排在本 WG 之前的路由] 同时加 bef[e]
前缀和
  b → 每线程取 3 个 expert（256 线程 × 3 ≥ 513）的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS ◀Ⓒ
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
for u = 0 … S − 1（落位本 WG 的第 u 段；运行时循环）
  发读第 u+1 段的 id、权重
  | 等第 u 段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽为 −1）
收尾
  第 e % n 个排序 WG 写 expert e 的 M 块号与填充行（token = M、权重 0）；WG 0 写总行数与 M
量化 WG（第 q 个管第 4q … 4q+3 行，wave i 管第 4q+i 行）
  发读整行 x（5 段 × 每 lane 16 B）→ 等 → 行最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq（每段每 lane 8 B）| 这一行的 out 写 0（每段每 lane 16 B） ◀Ⓒ
  → lane 0 写 xs</pre></details><details><summary>完整流程 · Qwen prefill（#11，TP2 M2053 起、TP4 M2612 起） · 主路径</summary><pre>常量：R = 11·M 条路由（10 个 routed 槽 + 融合 shared 的末槽，E = 513）；BM 64；H = 2560 = 5 段 × 512 个值（每 lane 每段 8 个）
      每段 256 条路由、每轮 4096 条；段数 P = ⌈R/256⌉，每个排序 WG 管 S = ⌈P/64⌉ 段，排序 WG n = ⌈P/S⌉ 个（≤ 64）；其余 ⌈M/4⌉ 个是量化 WG
排序 WG（第 g 个管第 gS … gS + S − 1 段）
序言
  发读本 WG 第一段的路由 id、路由权重（每线程一条，落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id（每线程 4 个 16 B）
for r = 0 … ⌈R/4096⌉ − 1（计数第 r 轮；运行时循环，每个排序 WG 都扫全部路由）
  发读第 r+1 轮的 id
  | 等第 r 轮 → 逐条 LDS 原子加 cnt[e]；[第 r 轮有排在本 WG 之前的路由] 同时加 bef[e]
前缀和
  b → 每线程取 3 个 expert（256 线程 × 3 ≥ 513）的 cnt、补齐到 BM 64 → wave 内前缀和 → 各 wave 的合计写 LDS
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
for u = 0 … S − 1（落位本 WG 的第 u 段；运行时循环）
  发读第 u+1 段的 id、权重
  | 等第 u 段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽为 −1）
收尾
  第 e % n 个排序 WG 写 expert e 的 M 块号与填充行（token = M、权重 0）；WG 0 写总行数与 M
量化 WG（第 q 个管第 4q … 4q+3 行，wave i 管第 4q+i 行）
  发读整行 x（5 段 × 每 lane 16 B）→ 等 → 行最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq（每段每 lane 8 B）
  → lane 0 写 xs</pre></details></td></tr>
<tr><td><code>stream_prep</code>：DS / MTP</td><td>#6、#10、#11</td><td>4（寄存器）</td><td>118 → 4</td><td>6.8 / 3.8 KiB</td><td>同上</td><td>4</td><td>1 → 4</td><td>4×1</td><td>量化 WG：一行 <code>x</code>；排序 WG：同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS（#6、#10、#11） · 主路径 + Ⓐ DS 常量 + Ⓓ 末槽列不排序</summary><pre>常量：R = 7·M 条路由（6 个 routed 槽 + FP8 shared 的末槽，E = 384）；BM 16 / 32 / 64（流式按 R，prefill 64）；H = 5120 = 10 段 × 512 个值（每 lane 每段 8 个） ◀Ⓐ
      每段 256 条路由、每轮 4096 条；段数 P = ⌈R/256⌉，每个排序 WG 管 S = ⌈P/64⌉ 段，排序 WG n = ⌈P/S⌉ 个（≤ 64）；其余 ⌈M/4⌉ 个是量化 WG
排序 WG（第 g 个管第 gS … gS + S − 1 段）
序言
  发读本 WG 第一段的路由 id、路由权重（每线程一条，落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id（每线程 4 个 16 B）
for r = 0 … ⌈R/4096⌉ − 1（计数第 r 轮；运行时循环，每个排序 WG 都扫全部路由）
  发读第 r+1 轮的 id
  | 等第 r 轮 → 逐条 LDS 原子加 cnt[e]（末槽列不计）；[第 r 轮有排在本 WG 之前的路由] 同时加 bef[e] ◀Ⓓ
前缀和
  b → 每线程取 2 个 expert（256 线程 × 2 ≥ 384）的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS ◀Ⓐ
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
for u = 0 … S − 1（落位本 WG 的第 u 段；运行时循环）
  发读第 u+1 段的 id、权重
  | 等第 u 段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽与末槽列为 −1） ◀Ⓓ
收尾
  第 e % n 个排序 WG 写 expert e 的 M 块号与填充行（token = M、权重 0）；WG 0 写总行数与 M
量化 WG（第 q 个管第 4q … 4q+3 行，wave i 管第 4q+i 行）
  发读整行 x（10 段 × 每 lane 16 B）→ 等 → 行最大值 → scale ◀Ⓐ
  → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq（每段每 lane 8 B）
  → lane 0 写 xs</pre></details><details><summary>完整流程 · MTP（#6、#10、#11） · 主路径 + Ⓑ MTP 常量 + Ⓓ 末槽列不排序</summary><pre>常量：R = 4·M 条路由（3 个 routed 槽 + FP8 shared 的末槽，E = 128）；BM 16 / 32 / 64（流式按 R，prefill 64）；H = 5120 = 10 段 × 512 个值（每 lane 每段 8 个） ◀Ⓑ
      每段 256 条路由、每轮 4096 条；段数 P = ⌈R/256⌉，每个排序 WG 管 S = ⌈P/64⌉ 段，排序 WG n = ⌈P/S⌉ 个（≤ 64）；其余 ⌈M/4⌉ 个是量化 WG
排序 WG（第 g 个管第 gS … gS + S − 1 段）
序言
  发读本 WG 第一段的路由 id、路由权重（每线程一条，落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id（每线程 4 个 16 B）
for r = 0 … ⌈R/4096⌉ − 1（计数第 r 轮；运行时循环，每个排序 WG 都扫全部路由）
  发读第 r+1 轮的 id
  | 等第 r 轮 → 逐条 LDS 原子加 cnt[e]（末槽列不计）；[第 r 轮有排在本 WG 之前的路由] 同时加 bef[e] ◀Ⓓ
前缀和
  b → 每线程取 1 个 expert（256 线程 ≥ 128）的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS ◀Ⓑ
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
for u = 0 … S − 1（落位本 WG 的第 u 段；运行时循环）
  发读第 u+1 段的 id、权重
  | 等第 u 段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽与末槽列为 −1） ◀Ⓓ
收尾
  第 e % n 个排序 WG 写 expert e 的 M 块号与填充行（token = M、权重 0）；WG 0 写总行数与 M
量化 WG（第 q 个管第 4q … 4q+3 行，wave i 管第 4q+i 行）
  发读整行 x（10 段 × 每 lane 16 B）→ 等 → 行最大值 → scale ◀Ⓑ
  → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq（每段每 lane 8 B）
  → lane 0 写 xs</pre></details></td></tr>
<tr><td><code>stream_sort</code>：DS / MTP</td><td>DP（#7、#8、#12），同一个 kernel 只发排序 WG</td><td>同上</td><td>同上</td><td>同上</td><td>排序 WG 同上（S 段 × 256 条路由，逐段落位；R = 7·M 或 4·M，M = 4·<code>M_r</code>：DS <code>M_r</code> 8192 为 14 段、MTP 8 段）</td><td>4</td><td>1 → 4</td><td>4×1</td><td>每段的第 64<code>i</code> … 64<code>i</code>+63 条路由（S 段共 64S 条），每线程每段一条</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS（DP，#7、#8、#12） · 主路径 + Ⓐ DS 常量 + Ⓓ 末槽列不排序 + Ⓔ 只发排序 WG</summary><pre>常量：R = 7·M 条路由（M = 4·M_r；6 个 routed 槽 + FP8 shared 的末槽，E = 384）；BM 16 / 32 / 64（流式按 R，prefill 64） ◀ⒶⒺ
      每段 256 条路由、每轮 4096 条；段数 P = ⌈R/256⌉，每个排序 WG 管 S = ⌈P/64⌉ 段，排序 WG n = ⌈P/S⌉ 个（≤ 64）；没有量化 WG ◀Ⓔ
排序 WG（第 g 个管第 gS … gS + S − 1 段）
序言
  发读本 WG 第一段的路由 id、路由权重（每线程一条，落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id（每线程 4 个 16 B）
for r = 0 … ⌈R/4096⌉ − 1（计数第 r 轮；运行时循环，每个排序 WG 都扫全部路由）
  发读第 r+1 轮的 id
  | 等第 r 轮 → 逐条 LDS 原子加 cnt[e]（末槽列不计）；[第 r 轮有排在本 WG 之前的路由] 同时加 bef[e] ◀Ⓓ
前缀和
  b → 每线程取 2 个 expert（256 线程 × 2 ≥ 384）的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS ◀Ⓐ
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
for u = 0 … S − 1（落位本 WG 的第 u 段；运行时循环）
  发读第 u+1 段的 id、权重
  | 等第 u 段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽与末槽列为 −1） ◀Ⓓ
收尾
  第 e % n 个排序 WG 写 expert e 的 M 块号与填充行（token = M、权重 0）；WG 0 写总行数与 M</pre></details><details><summary>完整流程 · MTP（DP，#7、#8、#12） · 主路径 + Ⓑ MTP 常量 + Ⓓ 末槽列不排序 + Ⓔ 只发排序 WG</summary><pre>常量：R = 4·M 条路由（M = 4·M_r；3 个 routed 槽 + FP8 shared 的末槽，E = 128）；BM 16 / 32 / 64（流式按 R，prefill 64） ◀ⒷⒺ
      每段 256 条路由、每轮 4096 条；段数 P = ⌈R/256⌉，每个排序 WG 管 S = ⌈P/64⌉ 段，排序 WG n = ⌈P/S⌉ 个（≤ 64）；没有量化 WG ◀Ⓔ
排序 WG（第 g 个管第 gS … gS + S − 1 段）
序言
  发读本 WG 第一段的路由 id、路由权重（每线程一条，落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id（每线程 4 个 16 B）
for r = 0 … ⌈R/4096⌉ − 1（计数第 r 轮；运行时循环，每个排序 WG 都扫全部路由）
  发读第 r+1 轮的 id
  | 等第 r 轮 → 逐条 LDS 原子加 cnt[e]（末槽列不计）；[第 r 轮有排在本 WG 之前的路由] 同时加 bef[e] ◀Ⓓ
前缀和
  b → 每线程取 1 个 expert（256 线程 ≥ 128）的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS ◀Ⓑ
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
for u = 0 … S − 1（落位本 WG 的第 u 段；运行时循环）
  发读第 u+1 段的 id、权重
  | 等第 u 段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽与末槽列为 −1） ◀Ⓓ
收尾
  第 e % n 个排序 WG 写 expert e 的 M 块号与填充行（token = M、权重 0）；WG 0 写总行数与 M</pre></details></td></tr>
</tbody>
</table>

  - grid = n + ⌈`M`/4⌉（DP 只有 n）：前 n 个 WG 排序、其余量化，排序、量化 `x`、清零合在一次 launch 里；路由每 256 条一段，段数 ≤ 64 时每段一个排序 WG，更多时每个 WG 管 ⌈段数/64⌉ 段、n = ⌈段数 / 每 WG 段数⌉。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M512（22 段） | (150, 1, 1) | 150 = 22 个排序 + 128 个量化 | 约 1.9 | 1 |
  | Qwen TP2 M4096（176 段，每 WG 3 段） | (1083, 1, 1) | 1083 = 59 + 1024 | 约 13.5 | 约 3 |

  - 排序 WG 落位时 wave `i` 管每段里第 `64i` 到 `64i + 63` 条；量化 WG 只管 4 行，wave `i` 管第 `i` 行。
- **数据放置**：排序 WG 在 LDS 放每个 expert 的计数与游标；量化 WG 整行在寄存器里。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；WG 之间零通信；排序 WG 各管连续几段，每段 256 条路由、每线程一条。下图是主路径：Qwen 的 prefill（#11），排序 + 量化 `x`，不清零 `out`、没有 shared 槽列；其他变体 = 主路径 + 改动包（图下的折叠，按字母顺序叠加），各变体的完整流程嵌在任务划分表里它那一行下面）：

```text
常量：R = 11·M 条路由（10 个 routed 槽 + 融合 shared 的末槽，E = 513）；BM 64；H = 2560 = 5 段 × 512 个值（每 lane 每段 8 个）
      每段 256 条路由、每轮 4096 条；段数 P = ⌈R/256⌉，每个排序 WG 管 S = ⌈P/64⌉ 段，排序 WG n = ⌈P/S⌉ 个（≤ 64）；其余 ⌈M/4⌉ 个是量化 WG
排序 WG（第 g 个管第 gS … gS + S − 1 段）
序言
  发读本 WG 第一段的路由 id、路由权重（每线程一条，落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id（每线程 4 个 16 B）
for r = 0 … ⌈R/4096⌉ − 1（计数第 r 轮；运行时循环，每个排序 WG 都扫全部路由）
  发读第 r+1 轮的 id
  | 等第 r 轮 → 逐条 LDS 原子加 cnt[e]；[第 r 轮有排在本 WG 之前的路由] 同时加 bef[e]
前缀和
  b → 每线程取 3 个 expert（256 线程 × 3 ≥ 513）的 cnt、补齐到 BM 64 → wave 内前缀和 → 各 wave 的合计写 LDS
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
for u = 0 … S − 1（落位本 WG 的第 u 段；运行时循环）
  发读第 u+1 段的 id、权重
  | 等第 u 段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽为 −1）
收尾
  第 e % n 个排序 WG 写 expert e 的 M 块号与填充行（token = M、权重 0）；WG 0 写总行数与 M
量化 WG（第 q 个管第 4q … 4q+3 行，wave i 管第 4q+i 行）
  发读整行 x（5 段 × 每 lane 16 B）→ 等 → 行最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq（每段每 lane 8 B）
  → lane 0 写 xs
```

记号：`for x = a … b` 循环、循环体缩进；`→` 必要先后；`|` 穿插、不定顺序；「等 X」用前等读 X 到达；`b` WG barrier（不等全局读）；`[条件]` 成立才做。

改动包（点开看；`-` 是叠加前的行，`+` 是换成的行，空格开头的是上下文，`…` 是中间略去的行，`~ 「a」→「b」` 把各行里的 a 换成 b）：

<details><summary>Ⓐ DS 常量 · DS（AR 的 #6、#10、#11，DP 的 #7、#8、#12）：R = 7·M（6 个 routed 槽 + FP8 shared 的末槽），E 384 每线程 2 个 expert，H 5120 = 10 段，BM 按 R 取 16 / 32 / 64（prefill 64）</summary>

```diff
~ 「R = 11·M 条路由（10 个 routed 槽 + 融合 shared 的末槽，E = 513）；BM 64；H = 2560 = 5 段」→「R = 7·M 条路由（6 个 routed 槽 + FP8 shared 的末槽，E = 384）；BM 16 / 32 / 64（流式按 R，prefill 64）；H = 5120 = 10 段」
~ 「每线程取 3 个 expert（256 线程 × 3 ≥ 513）的 cnt、补齐到 BM 64」→「每线程取 2 个 expert（256 线程 × 2 ≥ 384）的 cnt、补齐到 BM」
~ 「发读整行 x（5 段」→「发读整行 x（10 段」
```

</details>

<details><summary>Ⓑ MTP 常量 · MTP（AR 的 #6、#10、#11，DP 的 #7、#8、#12）：R = 4·M（3 个 routed 槽 + FP8 shared 的末槽），E 128 每线程 1 个 expert，H 5120 = 10 段，BM 按 R 取 16 / 32 / 64（prefill 64）</summary>

```diff
~ 「R = 11·M 条路由（10 个 routed 槽 + 融合 shared 的末槽，E = 513）；BM 64；H = 2560 = 5 段」→「R = 4·M 条路由（3 个 routed 槽 + FP8 shared 的末槽，E = 128）；BM 16 / 32 / 64（流式按 R，prefill 64）；H = 5120 = 10 段」
~ 「每线程取 3 个 expert（256 线程 × 3 ≥ 513）的 cnt、补齐到 BM 64」→「每线程取 1 个 expert（256 线程 ≥ 128）的 cnt、补齐到 BM」
~ 「发读整行 x（5 段」→「发读整行 x（10 段」
```

</details>

<details><summary>Ⓒ 清零 out · Qwen 流式（#4、#5、#9）：M 块按 R 取 BM 16 / 32 / 64；Down 用原子加把各路由加进 out，所以量化 WG 顺带把这一行写 0（prefill 的 Down 写 routes，不清零）</summary>

```diff
~ 「BM 64；」→「BM 16 / 32 / 64（按 R）；」
~ 「补齐到 BM 64」→「补齐到 BM」
-   → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq（每段每 lane 8 B）
+   → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq（每段每 lane 8 B）| 这一行的 out 写 0（每段每 lane 16 B）
```

</details>

<details><summary>Ⓓ 末槽列不排序 · DS / MTP：FP8 shared 的末槽列（id = E）像屏蔽的路由一样不计数、不落位，loc 记 −1（shared 折叠时另写，3.6）</summary>

```diff
~ 「逐条 LDS 原子加 cnt[e]」→「逐条 LDS 原子加 cnt[e]（末槽列不计）」
~ 「写 loc（屏蔽为 −1）」→「写 loc（屏蔽与末槽列为 −1）」
```

</details>

<details><summary>Ⓔ 只发排序 WG · DS / MTP 的 DP（#7、#8、#12，标签 stream_sort）：x 已在入口量化（3.1 A），grid 只有排序 WG，去掉量化 WG 那一段</summary>

```diff
~ 「·M 条路由（」→「·M 条路由（M = 4·M_r；」
~ 「；H = 5120 = 10 段 × 512 个值（每 lane 每段 8 个）」→「」
~ 「；其余 ⌈M/4⌉ 个是量化 WG」→「；没有量化 WG」
- 量化 WG…
-   发读整行 x…
-   → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq…
-   → lane 0 写 xs
```

</details>

- **关键设计**：每个排序 WG 自己把全部路由数一遍，就知道各 expert 从第几行开始、自己从第几行写起，省掉全局前缀和与 WG 间等待：比 aiter 排序 + 单独行量化快 1.6–2.5 倍（M4096，单卡测量）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

**排序 WG 的算法**（每个 WG 管一段或连续几段路由）：

1. 计数：每条路由给 `cnt[e]` 加 1，排在本 WG 这段之前的再给 `bef[e]` 加 1。
2. 前缀和：`cnt[e]` 向上取整到 `BM` 求前缀和，得 expert `e` 的首行 `first[e]`；游标 `cur[e] = first[e] + bef[e]`。
3. 落位：`pos = cur[e]++`（LDS 原子加），写排序行 `pos`（token 号 | 槽号 << 24、路由权重）与 `loc`。
4. 收尾：expert `e` 的填充行与 M 块号由第 `e % n` 个排序 WG 写；第一个 WG 写总行数。

LDS 里是每个 expert 三张表 `cnt` / `bef` / `cur` 与前缀和用的各 wave 合计，大小随 `E`。
每张表后各留每 lane 一个哑槽：屏蔽的路由靠选地址计进哑槽，不用分支。

**为什么这样排**：
- 不用全局前缀和：全局前缀和要么多一次 launch，要么 WG 之间互等；自己数一遍全部路由只多读 id（每条 4 B）。
- 代价：总读量 = 排序 WG 数 × `M·TOPK`。排序 WG 不封顶时 WG 数随路由数增长、排序随路由数平方增长，大 M 只能另走 aiter 排序 + 行量化；封顶后排序随路由数线性增长，prefill 也用它（单卡任务的提交信息）。
- 收益（单卡任务的提交信息）：比 aiter 排序 + 单独行量化快 1.6–2.5 倍（M4096：Qwen TP2 36 → 21.8 µs、DS 47.5 → 22.4 µs）；路由 36 万时排序段约 100 µs。「省前缀和」与「合并量化 launch」两部分没有分开测。
- 每段 256 条 = 每个线程放一条；每轮 4096 条 = 每个线程 4 次 16 B 读、每次 4 个 id。
- 取值的实测（Qwen TP2 M8192–32768，在前端的一个原型上测，mf 实验记录）：封顶降到 16 / 32 / 48 更慢或持平；每轮改成 8192 / 16384 时含量化的前端慢 8–60%（寄存器涨了，拖慢同一 launch 里的量化 WG）。封顶往上（如 128）没有记录。
- 单卡测量：只排序约 5–8 µs + 每条路由 0.25 ns，整体约等于 max(排序, 量化) 再加部分交叠；大 M 时前端仍比只量化 `x` 慢 15–20%（排序 WG 运行时的干扰，不是占用；前端只占整次调用的 ≤ 2%）。

**给后续 kernel 的约定**：排序行记路由的 token 号、槽号与路由权重，M 块记 expert id，另记总行数；填充行的 token 号是越界的 `M`、权重为 0；`loc` 记每条路由的排序行号（屏蔽为 −1）；`mid` / `mq` 始终按 `(token, 槽)` 存，与排序无关。细节：
- 填充行：全是填充行的部分整个跳过（stream 与 prefill 的 Gate/Up 按 M16 块，prefill Down 按半个 M 块）；其余填充行照算，但越界的读返回 0、越界的写被丢弃，不产生任何结果。
- `mid` / `mq`：Gate/Up 按排序行记的 `(token, 槽)` 写回，行量化逐行做，Down 再按排序行取回。
- Down 的结果两种去向：按排序行写进 `routes`（之后按 token 求和时靠 `loc` 找行），或直接原子加进 `out`（3.4 C）。
- `loc` 由前端在排序时写；prefill Down 再写一遍同样的值，现在是多余的（3.4 D）。折叠 shared 的输出放在 `routes` 末尾的 `M` 行，`loc` 的末槽列指向它（3.6）；折叠时末槽列不参与排序。

**要点**：同一 expert 内的行序不确定（原子加抢游标），不影响结果（1.4）。

</details>

### 3.2 Gate/Up

#### A. decode

- **用在哪**：decode 档（#1–#3）的 ②，标签 `a8w4_gateup_decode`。
- **输入 → 输出**：`x` bf16（DP：已量化的 `xq`、`xs`）与路由 → f32 `mid` `[M, 槽列, I]`，屏蔽的路由那一行为 0。
- **任务划分**（每个变体行下面是它各模型的完整流程，点开看；标题写在流水线主路径上叠了哪些改动包）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>Qwen 1 个 N16 块</td><td>#1，<code>B</code> = 1</td><td>6（寄存器）</td><td>76–78 → 6</td><td>3.1 KiB</td><td>1 条路由 × 16 个通道（gate、up 各 16），K 全长</td><td>4</td><td>1 → 6</td><td>2×2：gate / up × K 前后半</td><td>wave 0 / 1：16 个通道的 gate / up 在 K 前半；wave 2 / 3：K 后半</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen TP2（#1，M1、M3、M4、M6） · 主路径</summary><pre>常量：K = H = 2560 = 40 个 K64 步 = 20 对；先发 6 对
      一个 WG = 1 条路由 × 1 个 N16 块（gate、up 各 16 个通道），4 个 wave：
      wave 0 / 1 = gate / up 的 K 0–1279，wave 2 / 3 = gate / up 的 K 1280–2559，每个 wave 10 对、5 个指数差字
序言
  WG 的前 12 个线程各写一张小表进 LDS（指数差 0–11 各一张，全 WG 共用）
  发读 x 行（bf16）| 读这条路由的 expert id
  → 等 id → 发读前 6 对权重（块成对）：d0 W0 W1 · d1 W2 W3 · d2 W4 W5
  → [路由没被屏蔽] 发读本 N16 块 gate、up 的通道因子
  → 等 x → 本 wave 的 |x| 最大值写 LDS → b → 读各 wave 的最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b
for p = 0 … 9（第 p 对 = 本 wave 那半 K 的 K64 步 2p、2p+1；编译期展开）
  [1 ≤ p ≤ 4] 补发第 p+5 对：p1 d3 W6 · p2 W7 · p3 d4 W8 · p4 W9
  → 从 LDS 读这对的激活（按 K16 组广播）→ 等 W(p) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条，见 2.2）
收尾
  各 wave 把第 0 行列 0–7、第 8 行列 8–15（见 2.2）写进 LDS → b
  → 线程 &lt; 16：列 n 与 n+8 相加（见 2.2）；gate = wave 0 + wave 2、up = wave 1 + wave 3
     → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid</pre></details><details><summary>完整流程 · Qwen TP4（#1，M2、M3、M5、M6、M8、M9） · 主路径 + Ⓒ 补零通道写 0</summary><pre>常量：K = H = 2560 = 40 个 K64 步 = 20 对；先发 6 对
      一个 WG = 1 条路由 × 1 个 N16 块（gate、up 各 16 个通道），4 个 wave：
      wave 0 / 1 = gate / up 的 K 0–1279，wave 2 / 3 = gate / up 的 K 1280–2559，每个 wave 10 对、5 个指数差字
序言
  WG 的前 12 个线程各写一张小表进 LDS（指数差 0–11 各一张，全 WG 共用）
  发读 x 行（bf16）| 读这条路由的 expert id
  → 等 id → 发读前 6 对权重（块成对）：d0 W0 W1 · d1 W2 W3 · d2 W4 W5
  → [路由没被屏蔽] 发读本 N16 块 gate、up 的通道因子
  → 等 x → 本 wave 的 |x| 最大值写 LDS → b → 读各 wave 的最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b
for p = 0 … 9（第 p 对 = 本 wave 那半 K 的 K64 步 2p、2p+1；编译期展开）
  [1 ≤ p ≤ 4] 补发第 p+5 对：p1 d3 W6 · p2 W7 · p3 d4 W8 · p4 W9
  → 从 LDS 读这对的激活（按 K16 组广播）→ 等 W(p) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条，见 2.2）
收尾
  各 wave 把第 0 行列 0–7、第 8 行列 8–15（见 2.2）写进 LDS → b
  → 线程 &lt; 16：列 n 与 n+8 相加（见 2.2）；gate = wave 0 + wave 2、up = wave 1 + wave 3
     → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid
       | [最后一个真实 N16 块的 WG] 另 32 个线程把这条路由的补零通道（160–191）写 0 ◀Ⓒ</pre></details></td></tr>
<tr><td>Qwen 2 个 N16 块</td><td>#1，⌈N16 块数 / 80⌉ 为偶数时 <code>B</code> = 2</td><td>3（寄存器）</td><td>同上</td><td>3.6 KiB</td><td>1 条路由 × 32 个通道（gate、up 各 32），K 全长</td><td>8</td><td>2 → 6</td><td>2 组，每组 2×2</td><td>每组一个 N16 块，组内同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen TP2（#1，M2、M5） · 主路径 + Ⓑ 一个 WG 两个 N16 块（B = 2）</summary><pre>常量：K = H = 2560 = 40 个 K64 步 = 20 对；先发 6 对
      一个 WG = 1 条路由 × 2 个 N16 块（gate、up 各 32 个通道），8 个 wave 分两组、各算一个 N16 块，组内： ◀Ⓑ
      wave 0 / 1 = gate / up 的 K 0–1279，wave 2 / 3 = gate / up 的 K 1280–2559，每个 wave 10 对、5 个指数差字
序言
  WG 的前 12 个线程各写一张小表进 LDS（指数差 0–11 各一张，全 WG 共用）
  发读 x 行（bf16）| 读这条路由的 expert id
  → 等 id → 发读前 6 对权重（块成对）：d0 W0 W1 · d1 W2 W3 · d2 W4 W5
  → [路由没被屏蔽] 发读两个 N16 块（32 个通道）的 gate、up 通道因子 ◀Ⓑ
  → 等 x → 本 wave 的 |x| 最大值写 LDS → b → 读 8 个 wave 的最大值 → scale（两组共用） ◀Ⓑ
  → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b
for p = 0 … 9（第 p 对 = 本 wave 那半 K 的 K64 步 2p、2p+1；编译期展开）
  [1 ≤ p ≤ 4] 补发第 p+5 对：p1 d3 W6 · p2 W7 · p3 d4 W8 · p4 W9
  → 从 LDS 读这对的激活（按 K16 组广播）→ 等 W(p) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条，见 2.2）
收尾
  各 wave 把第 0 行列 0–7、第 8 行列 8–15（见 2.2）写进 LDS → b
  → 线程 &lt; 32（每组 16 个）：列 n 与 n+8 相加（见 2.2）；gate = 组内 wave 0 + wave 2、up = 组内 wave 1 + wave 3 ◀Ⓑ
     → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid</pre></details><details><summary>完整流程 · Qwen TP4（#1，M1、M4、M7、M10） · 主路径 + Ⓑ 一个 WG 两个 N16 块（B = 2） + Ⓒ 补零通道写 0</summary><pre>常量：K = H = 2560 = 40 个 K64 步 = 20 对；先发 6 对
      一个 WG = 1 条路由 × 2 个 N16 块（gate、up 各 32 个通道），8 个 wave 分两组、各算一个 N16 块，组内： ◀Ⓑ
      wave 0 / 1 = gate / up 的 K 0–1279，wave 2 / 3 = gate / up 的 K 1280–2559，每个 wave 10 对、5 个指数差字
序言
  WG 的前 12 个线程各写一张小表进 LDS（指数差 0–11 各一张，全 WG 共用）
  发读 x 行（bf16）| 读这条路由的 expert id
  → 等 id → 发读前 6 对权重（块成对）：d0 W0 W1 · d1 W2 W3 · d2 W4 W5
  → [路由没被屏蔽] 发读两个 N16 块（32 个通道）的 gate、up 通道因子 ◀Ⓑ
  → 等 x → 本 wave 的 |x| 最大值写 LDS → b → 读 8 个 wave 的最大值 → scale（两组共用） ◀Ⓑ
  → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b
for p = 0 … 9（第 p 对 = 本 wave 那半 K 的 K64 步 2p、2p+1；编译期展开）
  [1 ≤ p ≤ 4] 补发第 p+5 对：p1 d3 W6 · p2 W7 · p3 d4 W8 · p4 W9
  → 从 LDS 读这对的激活（按 K16 组广播）→ 等 W(p) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条，见 2.2）
收尾
  各 wave 把第 0 行列 0–7、第 8 行列 8–15（见 2.2）写进 LDS → b
  → 线程 &lt; 32（每组 16 个）：列 n 与 n+8 相加（见 2.2）；gate = 组内 wave 0 + wave 2、up = 组内 wave 1 + wave 3 ◀Ⓑ
     → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid
       | [最后一个真实 N16 块的 WG] 另 32 个线程把这条路由的补零通道（160–191）写 0 ◀Ⓒ</pre></details></td></tr>
<tr><td>DS / MTP 混合</td><td>#2</td><td>4（寄存器）</td><td>102 → 4</td><td>5.6 KiB</td><td>routed 槽列同 Qwen 1 个 N16 块；shared 槽列 1 条路由 × 8 个通道（gate、up 各 8），K 全长</td><td>4</td><td>1 → 4</td><td>routed 2×2；shared 槽列 1×1、K 分 4 份</td><td>routed 同 Qwen 1 个 N16 块；shared 槽列：8 个通道在 K 的四分之一上的部分和</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS / MTP（#2，M1–6） · 主路径 + Ⓐ 常量 + Ⓓ shared 槽列的 WG</summary><pre>常量：K = H = 5120 = 80 个 K64 步 = 40 对；先发 6 对 ◀Ⓐ
      一个 WG = 1 条路由 × 1 个 N16 块（gate、up 各 16 个通道），4 个 wave：
      wave 0 / 1 = gate / up 的 K 0–2559，wave 2 / 3 = gate / up 的 K 2560–5119，每个 wave 20 对、10 个指数差字 ◀Ⓐ
序言
  WG 的前 12 个线程各写一张小表进 LDS（指数差 0–11 各一张，全 WG 共用）
  发读 x 行（bf16）| 读这条路由的 expert id
  → 等 id → 发读前 6 对权重（块成对）：d0 W0 W1 · d1 W2 W3 · d2 W4 W5
  → [路由没被屏蔽] 发读本 N16 块 gate、up 的通道因子
  → 等 x → 本 wave 的 |x| 最大值写 LDS → b → 读各 wave 的最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b
for p = 0 … 19（第 p 对 = 本 wave 那半 K 的 K64 步 2p、2p+1；编译期展开） ◀Ⓐ
  [1 ≤ p ≤ 14] 补发第 p+5 对：p1 d3 W6 · p2 W7 · p3 d4 W8 · p4 W9 · … · p13 d9 W18 · p14 W19（p 为奇数时先发指数差字） ◀Ⓐ
  → 从 LDS 读这对的激活（按 K16 组广播）→ 等 W(p) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条，见 2.2）
收尾
  各 wave 把第 0 行列 0–7、第 8 行列 8–15（见 2.2）写进 LDS → b
  → 线程 &lt; 16：列 n 与 n+8 相加（见 2.2）；gate = wave 0 + wave 2、up = wave 1 + wave 3
     → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid
shared 槽列的 WG（各管 8 个通道，4 个 wave 各管 K 的四分之一：wave w = K 1280w … 1280w+1279）：小表、x 的读与量化同上，其余换成 ◀Ⓓ
  读末槽列 id 与首个 routed id（不算 shared 时权重读 0 字节、这一行写 0） ◀Ⓓ
  → 等 id → 发读前 6 个 K64 步的 FP8 权重 W0–W5（每 lane 16 B）→ [shared 要算] 发读这 8 个通道的 gate、up 因子 ◀Ⓓ
  for p = 0 … 19（本 wave 的第 p 个 K64 步；编译期展开） ◀Ⓓ
    [1 ≤ p ≤ 14] 补发 W(p+5) ◀Ⓓ
    → 从 LDS 读激活 → 等 W(p) → 2 条 MFMA（FP8 权重不解码） ◀Ⓓ
  收尾：各 wave 把第 0 行（列 0–7 gate、8–15 up）写进 LDS → b ◀Ⓓ
    → 线程 &lt; 8：4 个 wave 的四分之一相加 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid ◀Ⓓ</pre></details></td></tr>
<tr><td>DS / MTP 混合的 DP 版</td><td>#3（<code>x</code> 已在入口量化）</td><td>3（寄存器）</td><td>142 → 3</td><td>5.6 KiB</td><td>同上</td><td>4</td><td>1 → 3</td><td>同上</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS / MTP（#3，M_r 1） · 主路径 + Ⓐ 常量 + Ⓓ shared 槽列的 WG + Ⓔ x 已在入口量化</summary><pre>常量：K = H = 5120 = 80 个 K64 步 = 40 对；全部先发（20 对） ◀ⒶⒺ
      一个 WG = 1 条路由 × 1 个 N16 块（gate、up 各 16 个通道），4 个 wave：
      wave 0 / 1 = gate / up 的 K 0–2559，wave 2 / 3 = gate / up 的 K 2560–5119，每个 wave 20 对、10 个指数差字 ◀Ⓐ
序言
  WG 的前 12 个线程各写一张小表进 LDS（指数差 0–11 各一张，全 WG 共用）
  发读 xq 行（FP8，入口已量化，3.1 A）与 xs | 读这条路由的 expert id ◀Ⓔ
  → 等 id → 发读全部 20 对权重（块成对）：d0 W0 W1 · d1 W2 W3 · … · d9 W18 W19 ◀Ⓔ
  → [路由没被屏蔽] 发读本 N16 块 gate、up 的通道因子
  → 等 xq → 写进 LDS → b ◀Ⓔ
for p = 0 … 19（第 p 对 = 本 wave 那半 K 的 K64 步 2p、2p+1；编译期展开） ◀Ⓐ
  从 LDS 读这对的激活（按 K16 组广播）→ 等 W(p) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条，见 2.2） ◀Ⓔ
收尾
  各 wave 把第 0 行列 0–7、第 8 行列 8–15（见 2.2）写进 LDS → b
  → 线程 &lt; 16：列 n 与 n+8 相加（见 2.2）；gate = wave 0 + wave 2、up = wave 1 + wave 3
     → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid
shared 槽列的 WG（各管 8 个通道，4 个 wave 各管 K 的四分之一：wave w = K 1280w … 1280w+1279）：小表、xq 的读与写进 LDS 同上，其余换成 ◀ⒹⒺ
  读末槽列 id 与首个 routed id（不算 shared 时权重读 0 字节、这一行写 0） ◀Ⓓ
  → 等 id → 发读全部 20 个 K64 步的 FP8 权重 W0–W19（每 lane 16 B）→ [shared 要算] 发读这 8 个通道的 gate、up 因子 ◀ⒹⒺ
  for p = 0 … 19（本 wave 的第 p 个 K64 步；编译期展开） ◀Ⓓ
    从 LDS 读激活 → 等 W(p) → 2 条 MFMA（FP8 权重不解码） ◀Ⓔ
  收尾：各 wave 把第 0 行（列 0–7 gate、8–15 up）写进 LDS → b ◀Ⓓ
    → 线程 &lt; 8：4 个 wave 的四分之一相加 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid ◀Ⓓ</pre></details></td></tr>
</tbody>
</table>

  - grid = (`I`/16 ÷ `B`, `M` × 每 token 的行数)：x 维 = N16 块数 ÷ `B`（Qwen TP4 只数真实的 10 个），y 维 = 每个槽列一行，DS / MTP 的 shared 槽列拆成两行（各 8 个通道）。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M1 | (20, 11) | 220 | 2.75 | 1 |
  | Qwen TP2 M2（成对） | (10, 22) | 220 | 2.75 | 1 |
  | Qwen TP4 M1（成对） | (5, 11) | 55 | 约 0.7 | 1 |
  | DS M1 | (36, 8) | 288（shared 每 16 通道拆给 2 个 WG） | 3.6 | 1 |

  - 混合版（DS / MTP）把 shared 当末槽列一起算；收尾经 LDS 把 K 的两半（shared 是四份）相加、配对 gate 与 up。
  - `B` 一般为 1。decode 没有前端，每个 WG 都要自己读整行 `x` 并量化；`B = 2`（8 个 wave、32 个通道）时这份量化与 WG 开销减半。代价是负载可能不均：总 N16 块数 `T = M·TOPK·(I/16)` 摊到 80 个 CU，最忙的 CU 分到 ⌈`T`/80⌉ 个，偶数时成对不变、奇数时多 1 个，所以只在偶数时成对（Qwen TP2 M2 的 `T` = 440 成对，M1 的 `T` = 220 不成对）；DS / MTP 的混合版保持 `B = 1`。
- **数据放置**：`x` 行量化后放 LDS 给各 wave 共用（DP 直接搬 `xq`）；routed 权重块成对直读寄存器、不经 LDS（每份权重只服务一条路由，没有复用，经 LDS 只多一次搬运），每 wave 先发 6 对、用掉一对补发一对（DP 版 `x` 已量化，全部先发）；shared 的 FP8 权重直接当 MFMA 操作数。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；各 wave 同步走；一对 = 相邻两个 K64 步，Wp / W(p) = 本 wave 第 p 对的权重，dq = 第 2q、2q+1 对共用的指数差字。下图是主路径：Qwen TP2、每个 WG 1 个 N16 块（一条路由 × 16 个通道）、`x` 在核内量化；其他变体 = 主路径 + 改动包（图下的折叠，按字母顺序叠加），各变体的完整流程嵌在任务划分表里它那一行下面）：

```text
常量：K = H = 2560 = 40 个 K64 步 = 20 对；先发 6 对
      一个 WG = 1 条路由 × 1 个 N16 块（gate、up 各 16 个通道），4 个 wave：
      wave 0 / 1 = gate / up 的 K 0–1279，wave 2 / 3 = gate / up 的 K 1280–2559，每个 wave 10 对、5 个指数差字
序言
  WG 的前 12 个线程各写一张小表进 LDS（指数差 0–11 各一张，全 WG 共用）
  发读 x 行（bf16）| 读这条路由的 expert id
  → 等 id → 发读前 6 对权重（块成对）：d0 W0 W1 · d1 W2 W3 · d2 W4 W5
  → [路由没被屏蔽] 发读本 N16 块 gate、up 的通道因子
  → 等 x → 本 wave 的 |x| 最大值写 LDS → b → 读各 wave 的最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b
for p = 0 … 9（第 p 对 = 本 wave 那半 K 的 K64 步 2p、2p+1；编译期展开）
  [1 ≤ p ≤ 4] 补发第 p+5 对：p1 d3 W6 · p2 W7 · p3 d4 W8 · p4 W9
  → 从 LDS 读这对的激活（按 K16 组广播）→ 等 W(p) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条，见 2.2）
收尾
  各 wave 把第 0 行列 0–7、第 8 行列 8–15（见 2.2）写进 LDS → b
  → 线程 < 16：列 n 与 n+8 相加（见 2.2）；gate = wave 0 + wave 2、up = wave 1 + wave 3
     → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid
```

记号：`for p = 0 … 9` 循环、循环体缩进一级；`→` 必要先后；`|` 穿插、不定顺序；「等 X」用前等读 X 到达；`b` WG barrier（不等全局读）；`[条件]` 成立才做（`[1 ≤ p ≤ 4]` 只在这几次迭代做）。

图中「第 0 行」「列 n」指 MFMA 的行、列（1.2）：A 是广播到 16 行的激活，有用的只有第 0 / 8 行（各管 K16 组 {0, 2} / {1, 3}），列是通道，列 `n` 与 `n+8` 是同一通道在两组 K 上的部分和。「2 行 × 2 条」的「行」是权重行：每个 lane 读两行权重（两条累加链），各 2 条 MFMA。

改动包（点开看；`-` 是叠加前的行，`+` 是换成的行，空格开头的是上下文，`…` 是中间略去的行，`~ 「a」→「b」` 把各行里的 a 换成 b）：

<details><summary>Ⓐ 常量 · DS / MTP（#2、#3）：K = H = 5120 = 80 个 K64 步 = 40 对，每个 wave 20 对（p = 0 … 19）、10 个指数差字，p = 1 … 14 补发</summary>

```diff
~ 「K = H = 2560 = 40 个 K64 步 = 20 对」→「K = H = 5120 = 80 个 K64 步 = 40 对」
~ 「K 0–1279，wave 2 / 3 = gate / up 的 K 1280–2559，每个 wave 10 对、5 个指数差字」→「K 0–2559，wave 2 / 3 = gate / up 的 K 2560–5119，每个 wave 20 对、10 个指数差字」
~ 「for p = 0 … 9（」→「for p = 0 … 19（」
-   [1 ≤ p ≤ 4] 补发第 p+5 对：p1 d3 W6 · p2 W7 · p3 d4 W8 · p4 W9
+   [1 ≤ p ≤ 14] 补发第 p+5 对：p1 d3 W6 · p2 W7 · p3 d4 W8 · p4 W9 · … · p13 d9 W18 · p14 W19（p 为奇数时先发指数差字）
```

</details>

<details><summary>Ⓑ 一个 WG 两个 N16 块（B = 2）· Qwen：8 个 wave 分两组，各算一个 N16 块，x 的读与量化 8 个 wave 分摊、两组共用</summary>

```diff
~ 「1 条路由 × 1 个 N16 块（gate、up 各 16 个通道），4 个 wave：」→「1 条路由 × 2 个 N16 块（gate、up 各 32 个通道），8 个 wave 分两组、各算一个 N16 块，组内：」
~ 「发读本 N16 块 gate、up 的通道因子」→「发读两个 N16 块（32 个通道）的 gate、up 通道因子」
~ 「读各 wave 的最大值 → scale」→「读 8 个 wave 的最大值 → scale（两组共用）」
~ 「→ 线程 < 16：」→「→ 线程 < 32（每组 16 个）：」
~ 「gate = wave 0 + wave 2、up = wave 1 + wave 3」→「gate = 组内 wave 0 + wave 2、up = 组内 wave 1 + wave 3」
```

</details>

<details><summary>Ⓒ 补零通道写 0 · Qwen TP4：I 160 补零到 192，grid 只发真实的 10 个 N16 块，补零的通道由最后一个真实 N16 块的 WG 写 0（Down 读到的是 0）</summary>

```diff
       → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid
+        | [最后一个真实 N16 块的 WG] 另 32 个线程把这条路由的补零通道（160–191）写 0
```

</details>

<details><summary>Ⓓ shared 槽列的 WG · DS / MTP：shared 当末槽列一起算，在 grid 里占每个 token 的末 2 行；这种 WG 各管 8 个通道、4 个 wave 各管 K 的四分之一（20 个 K64 步），序言先发前 6 个 K64 步的 FP8 权重，for 循环每步 2 条 MFMA（不解码）、第 1–14 步各补发 1 个，收尾 4 个 wave 经 LDS 相加 → SiLU(gate)·up 写 mid（routed 槽列的 WG 照主路径）</summary>

它的权重是 FP8，直接当 MFMA 操作数、不解码；什么时候算 shared 见本节折叠。下面的 W(p) 指本 wave 第 p 个 K64 步的 FP8 权重。

```diff
       → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid
+ shared 槽列的 WG（各管 8 个通道，4 个 wave 各管 K 的四分之一：wave w = K 1280w … 1280w+1279）：小表、x 的读与量化同上，其余换成
+   读末槽列 id 与首个 routed id（不算 shared 时权重读 0 字节、这一行写 0）
+   → 等 id → 发读前 6 个 K64 步的 FP8 权重 W0–W5（每 lane 16 B）→ [shared 要算] 发读这 8 个通道的 gate、up 因子
+   for p = 0 … 19（本 wave 的第 p 个 K64 步；编译期展开）
+     [1 ≤ p ≤ 14] 补发 W(p+5)
+     → 从 LDS 读激活 → 等 W(p) → 2 条 MFMA（FP8 权重不解码）
+   收尾：各 wave 把第 0 行（列 0–7 gate、8–15 up）写进 LDS → b
+     → 线程 < 8：4 个 wave 的四分之一相加 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid
```

</details>

<details><summary>Ⓔ x 已在入口量化 · DS / MTP 的 DP 版（#3）：读入口量化好的 xq、xs，权重全部先发（不用等量化，少先发没有收益），循环里不补发；和 Ⓓ 一起用，shared 槽列的 WG 也全部先发（后一段与后两条 ~ 改的是 Ⓓ 加的行）</summary>

```diff
-   发读 x 行（bf16）| 读这条路由的 expert id
+   发读 xq 行（FP8，入口已量化，3.1 A）与 xs | 读这条路由的 expert id
  …
-   → 等 id → 发读前 6 对权重（块成对）：d0 W0 W1 · d1 W2 W3 · d2 W4 W5
+   → 等 id → 发读全部 20 对权重（块成对）：d0 W0 W1 · d1 W2 W3 · … · d9 W18 W19
  …
-   → 等 x → 本 wave 的 |x| 最大值写 LDS → b → 读各 wave 的最大值 → scale
-   → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b
+   → 等 xq → 写进 LDS → b
  …
-   [1 ≤ p ≤ 14] 补发第 p+5 对：…
-   → 从 LDS 读这对的激活（按 K16 组广播）→ 等 W(p) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条，见 2.2）
+   从 LDS 读这对的激活（按 K16 组广播）→ 等 W(p) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条，见 2.2）
  …
-     [1 ≤ p ≤ 14] 补发 W(p+5)
-     → 从 LDS 读激活 → 等 W(p) → 2 条 MFMA（FP8 权重不解码）
+     从 LDS 读激活 → 等 W(p) → 2 条 MFMA（FP8 权重不解码）
~ 「；先发 6 对」→「；全部先发（20 对）」
~ 「小表、x 的读与量化同上」→「小表、xq 的读与写进 LDS 同上」
~ 「发读前 6 个 K64 步的 FP8 权重 W0–W5」→「发读全部 20 个 K64 步的 FP8 权重 W0–W19」
```

</details>

- **关键设计**：少先发、边用边补，在途读少、寄存器少，每 SIMD 能多驻 wave 掩盖读延迟：DS M1 0.93×（对全部先发，kernel 耗时；取自 probe6 = 在里程碑 M19 的代码上重扫三个提前量的一次测量，只测不合入）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- wave 分工的由来（由任务划分推出，没有对比实测，推断）：一个 WG 只管 16 个 gate + 16 个 up 通道（两个 16 行 MFMA 块），极小的 M 也有足够多的 WG 铺满 80 个 CU（Qwen TP2 M1 为 220 个）；4 个 wave 都要有活，只剩沿 K 切两半（wave 0 / 1 管 K 前半的 gate / up，wave 2 / 3 管后半），两半在收尾经 LDS 相加。
- 每个 wave 的块：两条累加链各一个 16×16 MFMA 块，各 8 个通道（激活广播，有用的只有第 0 / 8 行，2.2 块成对）；shared 槽列的 WG 每个 wave 一个块（列 0–7 是这 8 个通道的 gate，8–15 是同号的 up）。
- 成对的实测：奇数时成对让最忙的 CU 多 1 个 N16 块，慢 3–9%；偶数时成对，单卡测量 Qwen TP4 M1 5.97 → 5.65 µs；DS / MTP 的混合版成对是 0.94–1.16×，所以不成对。
- **只先发 6 对**：在现在的编译产物上轮流跑 2 / 3 / 4 / 6 / 8 / 全部、比 kernel 耗时（2 轮；13 个核内量化的 decode case，8 对与全部测了其中 6 个；probe6 = 探测 6：在里程碑 M19 的代码上重扫三个提前量（本节先发几对、3.2 B 提前几步、3.4 C BM 64 提前几对）的一次测量，只测不合入，里程碑 M20 写回），6 是折中：别的取值都至少有一个 case 慢 ≥ 3%。
  - 全部先发慢 0.6–9%（寄存器 DS / MTP 155 个、每 SIMD 3 个 wave，Qwen 84 / 82 个、5 个）；8 对慢 0.4–7%。
  - 4 对寄存器最少：Qwen 1 个 / 2 个 N16 块 68 / 66 个、DS / MTP 84 个，每 SIMD 分别 7、5 个 wave（6 对是 78 / 76、102 个，6、4 个 wave）。
  - 4 对在 WG 多的 Qwen TP2 M1 / M4、TP4 M2、DS M2、MTP M2 快 1.9–2.4%（其余 WG 多的在 ±1.2% 内）；grid 稀的慢：Qwen TP4 M1（55 个 8 wave 的 WG）慢 5.9%、MTP M1（180 个 WG）慢 3.4%。
  - 每 CU 只有一两个 WG 时，读延迟要靠每个 wave 自己先发得深来盖；WG 多时少先发换来的占用才划算。按形状细调可再快 1.9–2.4%，要加派发规则，没做（probe6）。
  - 2 / 3 对：寄存器反而比 4 对多（80–96 个），最多慢 27%。
- DP（`x` 已量化，不用等量化）全部先发：少先发没有收益（寄存器 142 个、每 SIMD 3 个 wave）。
- 每个指数差字的读紧挨它覆盖的两对：否则调度器把它排到全部权重读之后，最前面的权重要等所有读回来。
- `x` 的量化不逐值除法（2.3，修正 1 次）；SiLU 用硬件的近似 exp / 倒数，精度在容差内，每个值省几条 VALU。
- 成对（`B = 2`）只给核内量化、不带 shared 的版本；host 按 ⌈N16 块数 / CU 数⌉ 的奇偶决定（`_gateup_block_pairs`）。Qwen TP4 只算真实通道：`T = M·11·10`，M1 的 `T` = 110 成对。
- shared 槽列每 16 个通道拆给 2 个 WG（各 8 个通道），4 个 wave 各管 K 的四分之一：FP8 权重字节是 fp4 的两倍，拆开后每个 WG 读的字节与 routed 相同（lane 映射见 2.2 末）。grid 的行数因此是 `M·(槽列数 + 1)`：DS 每个 token 6 个 routed 槽列 + shared 的两半。
- shared 只在 token 的第一个 routed id ≥ 0 且末槽列是 `E` 时算（ATOM 约定），否则不读权重、那行为 0。
- 屏蔽的路由用 0 字节的缓冲视图去读，硬件越界检查直接返回 0、不访存，没有分支。
- 补零的通道（Qwen TP4，`I` 160 → 192）不发 WG，最后一个真实 N16 块的 WG 把补零通道写 0。跳过补零的收益：decode M1 / 2 / 4 / 8 0.97 / 0.90 / 0.95 / 0.92×（stream 见 3.2 B；prefill 照算补零）。
- decode 档不排序的收益：M1 快 2.6–5.8 倍（单卡测量）；代价是多一套 kernel，求和次序与排序档不同。
- LDS：`x` 行（自然顺序；读同一个 K16 组的 lane（routed 每 8 个、shared 槽列每 16 个）读同一地址，是广播读、不冲突）、各 wave 输出的第 0 / 8 行、求最大值的小区、小表。

</details>

#### B. stream

- **用在哪**：stream 档（#4–#10）的 ②，标签 `a8w4_gateup_stream_bmB`。
- **输入 → 输出**：`xq` FP8 `[M, H]`、`xs`、排序行 → f32 `mid` `[M, TOPK, I]`。
- **任务划分**（每个变体行下面是它各模型的完整流程，点开看；标题写在流水线主路径上叠了哪些改动包）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>BM 16</td><td><code>R</code> &lt; 12：#4、#5、#7，#6、#8、#9 的小 M</td><td>7（寄存器；DS / MTP 也受 LDS 限）</td><td>65–70 → 7</td><td>Qwen 4.1 KiB / DS、MTP 8.1 KiB</td><td>16 行 × 128 通道（64 gate + 64 up），K 每步 64</td><td>4</td><td>1 → 7</td><td>1×4</td><td>16 行 × (16 gate + 同号 16 up)</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen TP2（#4、#9，M7–559） · 主路径</summary><pre>常量：K = H = 2560 = 40 个 K64 步；一个 WG = 1 个 M 块（BM 16 / 32 = 1 / 2 个 M16 块）× 4 个 N16 块（64 gate + 同号 64 up 通道）
      4 个 wave 各管 1 个 N16 块；提前 5 个 K64 步；激活环 4 槽、每槽 1 个 K64 步，每 2 步一次 b
      每 lane 每步读激活 4 / 8 B（BM 16 / 32）、权重 16 B，每 4 步再读 8 B 指数差字
序言
  每个 wave 把整套小表写进 LDS
  读块头：总行数、本 M 块的 expert、各 M16 块的排序行号（每 lane 一个）→ 等
  → 有效 M16 块数 S（尾部全是填充的 M16 块不算；S = 0 退出；每种 S 一份代码）
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  → 发读 A0–A4，再发 W0 d0 W1 W2 W3 W4 d1 → 等 A0、A1 → 写进环槽 0、1 → b
for k = 0 … 39（K64 步 k = K 64k … 64k+63；编译期展开，每步一个调度区）
  [k ≤ 34] 发读 A(k+5)，再发 W(k+5)、[k = 3、7、…、31] d((k+5)/4)（激活在前：等激活不连带等后面的权重）
  → [k ≤ 37] 等 A(k+2) → 写进环槽 (k+2) % 4（k−2 用过的槽）
  → 从环读 A(k) | 等 W(k) → 查小表解码 W(k) → 4·S 条 MFMA（2 条累加链 × S 个 M16 块 × 2 个 K32）
  → [k = 1、3、…、37] b
收尾
  发读 xs（每个 M16 块一个 token）与本 wave 16 个 gate / 16 个 up 通道的通道因子 | 交换一半累加器（lane l 与 l^32）
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid（填充行写到缓冲外，丢弃）</pre></details><details><summary>完整流程 · DS / MTP（#6–#8 的 BM 16） · 主路径 + Ⓐ 常量 + Ⓑ 分组环 + Ⓒ 每组 4 步</summary><pre>常量：K = H = 5120 = 80 个 K64 步；一个 WG = 1 个 M 块（BM 16 = 1 个 M16 块）× 4 个 N16 块（64 gate + 同号 64 up 通道） ◀ⒶⒸ
      4 个 wave 各管 1 个 N16 块；权重提前 5 个 K64 步；激活环两组、每组 4 个 K64 步，提前两组发读，每组一次 b ◀ⒷⒸ
      每 lane 每组读激活 16 B、每步读权重 16 B，每 4 步再读 8 B 指数差字 ◀Ⓑ
序言
  每个 wave 把整套小表写进 LDS
  读块头：总行数、本 M 块的 expert、各 M16 块的排序行号（每 lane 一个）→ 等
  → 有效 M16 块数 S（尾部全是填充的 M16 块不算；S = 0 退出；每种 S 一份代码）
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  → 发读第 0、1 组激活（A0–A7），再发 W0 d0 W1 W2 W3 W4 d1 → 等第 0 组 → 写进环的前一半 → b ◀ⒷⒸ
for k = 0 … 79（K64 步 k = K 64k … 64k+63；编译期展开，每步一个调度区） ◀Ⓐ
  [k ≤ 74] 发读 [k = 0、4、…、68] 第 k/4 + 2 组激活（A(k+8) … A(k+11)），再发 W(k+5)、[k = 3、7、…、71] d((k+5)/4)（激活在前：等激活不连带等后面的权重） ◀ⒶⒷⒸ
  → 从环读 A(k) | 等 W(k) → 查小表解码 W(k) → 4·S 条 MFMA（2 条累加链 × S 个 M16 块 × 2 个 K32）
  → [k = 3、7、…、75] 等第 (k+1)/4 组 → 写进环的另一半（上一组读过的那半）→ b ◀ⒶⒷⒸ
收尾
  发读 xs（每个 M16 块一个 token）与本 wave 16 个 gate / 16 个 up 通道的通道因子 | 交换一半累加器（lane l 与 l^32）
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid（填充行写到缓冲外，丢弃）</pre></details></td></tr>
<tr><td>BM 16，5 个 wave</td><td>Qwen TP4 的 BM 16（#4、#5、#9）</td><td>5（寄存器）</td><td>69 → 7</td><td>4.4 KiB</td><td>16 行 × 160 通道（80 gate + 80 up），K 每步 64</td><td>5</td><td>2 / 1 / 1 / 1 → 7 / 6 / 6 / 6</td><td>1×5</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen TP4（#4、#5、#9，M11–559） · 主路径 + Ⓔ 5 个 wave、跳过补零</summary><pre>常量：K = H = 2560 = 40 个 K64 步；一个 WG = 1 个 M 块（BM 16 / 32 = 1 / 2 个 M16 块）× 5 个 N16 块（80 gate + 同号 80 up 通道） ◀Ⓔ
      5 个 wave 各管 1 个 N16 块；提前 5 个 K64 步；激活环 4 槽、每槽 1 个 K64 步，每 2 步一次 b ◀Ⓔ
      每 lane 每步读激活 4 / 8 B（BM 16 / 32）、权重 16 B，每 4 步再读 8 B 指数差字
序言
  每个 wave 把整套小表写进 LDS
  读块头：总行数、本 M 块的 expert、各 M16 块的排序行号（每 lane 一个）→ 等
  → 有效 M16 块数 S（尾部全是填充的 M16 块不算；S = 0 退出；每种 S 一份代码）
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号（只有前 4 个 wave 搬：第 5 个的读作废、写进 LDS 末尾的哑区） ◀Ⓔ
  → 发读 A0–A4，再发 W0 d0 W1 W2 W3 W4 d1 → 等 A0、A1 → 写进环槽 0、1 → b
for k = 0 … 39（K64 步 k = K 64k … 64k+63；编译期展开，每步一个调度区）
  [k ≤ 34] 发读 A(k+5)，再发 W(k+5)、[k = 3、7、…、31] d((k+5)/4)（激活在前：等激活不连带等后面的权重）
  → [k ≤ 37] 等 A(k+2) → 写进环槽 (k+2) % 4（k−2 用过的槽）
  → 从环读 A(k) | 等 W(k) → 查小表解码 W(k) → 4·S 条 MFMA（2 条累加链 × S 个 M16 块 × 2 个 K32）
  → [k = 1、3、…、37] b
收尾
  发读 xs（每个 M16 块一个 token）与本 wave 16 个 gate / 16 个 up 通道的通道因子 | 交换一半累加器（lane l 与 l^32）
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid（填充行写到缓冲外，丢弃）
    | [N 方向第 2 个 WG 的 wave 3、4（管真实 N16 块 8、9）] 顺带把补零的 N16 块 10、11（通道 160–191）写 0 ◀Ⓔ</pre></details></td></tr>
<tr><td>BM 32</td><td>12 ≤ <code>R</code> ≤ 28：DS、MTP（#6、#8、#10）/ Qwen TP2（#9）</td><td>5 / 6（寄存器）</td><td>82 → 5 / 78 → 6</td><td>8.1 KiB</td><td>32 行 × 128 通道（64 gate + 64 up），K 每步 64</td><td>4</td><td>1 → 5 / 6</td><td>1×4</td><td>32 行 × (16 gate + 同号 16 up)</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS / MTP（#6、#8、#10 的 BM 32） · 主路径 + Ⓐ 常量 + Ⓑ 分组环</summary><pre>常量：K = H = 5120 = 80 个 K64 步；一个 WG = 1 个 M 块（BM 16 / 32 = 1 / 2 个 M16 块）× 4 个 N16 块（64 gate + 同号 64 up 通道） ◀Ⓐ
      4 个 wave 各管 1 个 N16 块；权重提前 5 个 K64 步；激活环两组、每组 2 个 K64 步，提前两组发读，每组一次 b ◀Ⓑ
      每 lane 每组读激活 16 B、每步读权重 16 B，每 4 步再读 8 B 指数差字 ◀Ⓑ
序言
  每个 wave 把整套小表写进 LDS
  读块头：总行数、本 M 块的 expert、各 M16 块的排序行号（每 lane 一个）→ 等
  → 有效 M16 块数 S（尾部全是填充的 M16 块不算；S = 0 退出；每种 S 一份代码）
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  → 发读第 0、1 组激活（A0–A3），再发 W0 d0 W1 W2 W3 W4 d1 → 等第 0 组 → 写进环的前一半 → b ◀Ⓑ
for k = 0 … 79（K64 步 k = K 64k … 64k+63；编译期展开，每步一个调度区） ◀Ⓐ
  [k ≤ 74] 发读 [k = 0、2、4、…] 第 k/2 + 2 组激活（A(k+4)、A(k+5)），再发 W(k+5)、[k = 3、7、…、71] d((k+5)/4)（激活在前：等激活不连带等后面的权重） ◀ⒶⒷ
  → 从环读 A(k) | 等 W(k) → 查小表解码 W(k) → 4·S 条 MFMA（2 条累加链 × S 个 M16 块 × 2 个 K32）
  → [k = 1、3、…、77] 等第 (k+1)/2 组 → 写进环的另一半（上一组读过的那半）→ b ◀ⒶⒷ
收尾
  发读 xs（每个 M16 块一个 token）与本 wave 16 个 gate / 16 个 up 通道的通道因子 | 交换一半累加器（lane l 与 l^32）
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid（填充行写到缓冲外，丢弃）</pre></details><details><summary>完整流程 · Qwen TP2（#9，M560–1305） · 主路径</summary><pre>常量：K = H = 2560 = 40 个 K64 步；一个 WG = 1 个 M 块（BM 16 / 32 = 1 / 2 个 M16 块）× 4 个 N16 块（64 gate + 同号 64 up 通道）
      4 个 wave 各管 1 个 N16 块；提前 5 个 K64 步；激活环 4 槽、每槽 1 个 K64 步，每 2 步一次 b
      每 lane 每步读激活 4 / 8 B（BM 16 / 32）、权重 16 B，每 4 步再读 8 B 指数差字
序言
  每个 wave 把整套小表写进 LDS
  读块头：总行数、本 M 块的 expert、各 M16 块的排序行号（每 lane 一个）→ 等
  → 有效 M16 块数 S（尾部全是填充的 M16 块不算；S = 0 退出；每种 S 一份代码）
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  → 发读 A0–A4，再发 W0 d0 W1 W2 W3 W4 d1 → 等 A0、A1 → 写进环槽 0、1 → b
for k = 0 … 39（K64 步 k = K 64k … 64k+63；编译期展开，每步一个调度区）
  [k ≤ 34] 发读 A(k+5)，再发 W(k+5)、[k = 3、7、…、31] d((k+5)/4)（激活在前：等激活不连带等后面的权重）
  → [k ≤ 37] 等 A(k+2) → 写进环槽 (k+2) % 4（k−2 用过的槽）
  → 从环读 A(k) | 等 W(k) → 查小表解码 W(k) → 4·S 条 MFMA（2 条累加链 × S 个 M16 块 × 2 个 K32）
  → [k = 1、3、…、37] b
收尾
  发读 xs（每个 M16 块一个 token）与本 wave 16 个 gate / 16 个 up 通道的通道因子 | 交换一半累加器（lane l 与 l^32）
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid（填充行写到缓冲外，丢弃）</pre></details></td></tr>
<tr><td>BM 32，5 个 wave</td><td>Qwen TP4 的 BM 32（#9）</td><td>4（寄存器）</td><td>82 → 5</td><td>8.6 KiB</td><td>32 行 × 160 通道（80 gate + 80 up），K 每步 64</td><td>5</td><td>2 / 1 / 1 / 1 → 5 / 5 / 5 / 5</td><td>1×5</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen TP4（#9，M560–1305） · 主路径 + Ⓔ 5 个 wave、跳过补零</summary><pre>常量：K = H = 2560 = 40 个 K64 步；一个 WG = 1 个 M 块（BM 16 / 32 = 1 / 2 个 M16 块）× 5 个 N16 块（80 gate + 同号 80 up 通道） ◀Ⓔ
      5 个 wave 各管 1 个 N16 块；提前 5 个 K64 步；激活环 4 槽、每槽 1 个 K64 步，每 2 步一次 b ◀Ⓔ
      每 lane 每步读激活 4 / 8 B（BM 16 / 32）、权重 16 B，每 4 步再读 8 B 指数差字
序言
  每个 wave 把整套小表写进 LDS
  读块头：总行数、本 M 块的 expert、各 M16 块的排序行号（每 lane 一个）→ 等
  → 有效 M16 块数 S（尾部全是填充的 M16 块不算；S = 0 退出；每种 S 一份代码）
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号（只有前 4 个 wave 搬：第 5 个的读作废、写进 LDS 末尾的哑区） ◀Ⓔ
  → 发读 A0–A4，再发 W0 d0 W1 W2 W3 W4 d1 → 等 A0、A1 → 写进环槽 0、1 → b
for k = 0 … 39（K64 步 k = K 64k … 64k+63；编译期展开，每步一个调度区）
  [k ≤ 34] 发读 A(k+5)，再发 W(k+5)、[k = 3、7、…、31] d((k+5)/4)（激活在前：等激活不连带等后面的权重）
  → [k ≤ 37] 等 A(k+2) → 写进环槽 (k+2) % 4（k−2 用过的槽）
  → 从环读 A(k) | 等 W(k) → 查小表解码 W(k) → 4·S 条 MFMA（2 条累加链 × S 个 M16 块 × 2 个 K32）
  → [k = 1、3、…、37] b
收尾
  发读 xs（每个 M16 块一个 token）与本 wave 16 个 gate / 16 个 up 通道的通道因子 | 交换一半累加器（lane l 与 l^32）
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid（填充行写到缓冲外，丢弃）
    | [N 方向第 2 个 WG 的 wave 3、4（管真实 N16 块 8、9）] 顺带把补零的 N16 块 10、11（通道 160–191）写 0 ◀Ⓔ</pre></details></td></tr>
<tr><td>BM 64</td><td><code>R</code> &gt; 28：MTP（#8、#10）、Qwen（#9）</td><td>4（寄存器与 LDS）</td><td>126–128 → 4</td><td>16 KiB</td><td>64 行 × 128 通道（64 gate + 64 up），K 每步 64</td><td>4</td><td>1 → 4</td><td>1×4</td><td>64 行 × (16 gate + 同号 16 up)</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · MTP（#8 的 M_r 299–341、#10 的 M1195–1365） · 主路径 + Ⓐ 常量 + Ⓑ 分组环 + Ⓓ BM 64、小表现算</summary><pre>常量：K = H = 5120 = 80 个 K64 步；一个 WG = 1 个 M 块（BM 64 = 4 个 M16 块）× 4 个 N16 块（64 gate + 同号 64 up 通道） ◀ⒶⒹ
      4 个 wave 各管 1 个 N16 块；权重提前 5 个 K64 步；激活环两组、每组 2 个 K64 步，提前两组发读，每组一次 b ◀Ⓑ
      每 lane 每组读激活 2 × 16 B、每步读权重 16 B，每 4 步再读 8 B 指数差字 ◀ⒷⒹ
序言
  读块头：总行数、本 M 块的 expert、各 M16 块的排序行号（每 lane 一个）→ 等
  → 有效 M16 块数 S（尾部全是填充的 M16 块不算；S = 0 退出；每种 S 一份代码）
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  → 发读第 0、1 组激活（A0–A3），再发 W0 d0 W1 W2 W3 W4 d1 → 等第 0 组 → 写进环的前一半 → b ◀Ⓑ
for k = 0 … 79（K64 步 k = K 64k … 64k+63；编译期展开，每步一个调度区） ◀Ⓐ
  [k ≤ 74] 发读 [k = 0、2、4、…] 第 k/2 + 2 组激活（A(k+4)、A(k+5)），再发 W(k+5)、[k = 3、7、…、71] d((k+5)/4)（激活在前：等激活不连带等后面的权重） ◀ⒶⒷ
  → 从环读 A(k) | 等 W(k) → 现算小表、解码 W(k) → 4·S 条 MFMA（2 条累加链 × S 个 M16 块 × 2 个 K32） ◀Ⓓ
    [S = 4] 解码提前一步：本步 16 条 MFMA 用上一步解好的 W(k)（k = 0 当步解），每条 MFMA 后插 3 条 VALU：等 W(k+1) → 解码 W(k+1)（最后一步不解） ◀Ⓓ
  → [k = 1、3、…、77] 等第 (k+1)/2 组 → 写进环的另一半（上一组读过的那半）→ b ◀ⒶⒷ
收尾
  发读 xs（每个 M16 块一个 token）与本 wave 16 个 gate / 16 个 up 通道的通道因子 | 交换一半累加器（lane l 与 l^32）
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid（填充行写到缓冲外，丢弃）</pre></details><details><summary>完整流程 · Qwen（#9，TP2 M1306–2052、TP4 M1306–2611） · 主路径 + Ⓑ 分组环 + Ⓓ BM 64、小表现算</summary><pre>常量：K = H = 2560 = 40 个 K64 步；一个 WG = 1 个 M 块（BM 64 = 4 个 M16 块）× 4 个 N16 块（64 gate + 同号 64 up 通道） ◀Ⓓ
      4 个 wave 各管 1 个 N16 块；权重提前 5 个 K64 步；激活环两组、每组 2 个 K64 步，提前两组发读，每组一次 b ◀Ⓑ
      每 lane 每组读激活 2 × 16 B、每步读权重 16 B，每 4 步再读 8 B 指数差字 ◀ⒷⒹ
序言
  读块头：总行数、本 M 块的 expert、各 M16 块的排序行号（每 lane 一个）→ 等
  → 有效 M16 块数 S（尾部全是填充的 M16 块不算；S = 0 退出；每种 S 一份代码）
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  → 发读第 0、1 组激活（A0–A3），再发 W0 d0 W1 W2 W3 W4 d1 → 等第 0 组 → 写进环的前一半 → b ◀Ⓑ
for k = 0 … 39（K64 步 k = K 64k … 64k+63；编译期展开，每步一个调度区）
  [k ≤ 34] 发读 [k = 0、2、4、…] 第 k/2 + 2 组激活（A(k+4)、A(k+5)），再发 W(k+5)、[k = 3、7、…、31] d((k+5)/4)（激活在前：等激活不连带等后面的权重） ◀Ⓑ
  → 从环读 A(k) | 等 W(k) → 现算小表、解码 W(k) → 4·S 条 MFMA（2 条累加链 × S 个 M16 块 × 2 个 K32） ◀Ⓓ
    [S = 4] 解码提前一步：本步 16 条 MFMA 用上一步解好的 W(k)（k = 0 当步解），每条 MFMA 后插 3 条 VALU：等 W(k+1) → 解码 W(k+1)（最后一步不解） ◀Ⓓ
  → [k = 1、3、…、37] 等第 (k+1)/2 组 → 写进环的另一半（上一组读过的那半）→ b ◀Ⓑ
收尾
  发读 xs（每个 M16 块一个 token）与本 wave 16 个 gate / 16 个 up 通道的通道因子 | 交换一半累加器（lane l 与 l^32）
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid（填充行写到缓冲外，丢弃）</pre></details></td></tr>
</tbody>
</table>

  - grid = (N 块数, M 块数上界)：x 维 = (`I`/16) ÷ 每 WG 的 wave 数（每个 wave 一个 N16 块，1.2），y 维 = M 块数上界，按上界发、空的 M 块一进来就退出。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M8（BM 16） | (5, 88) | 440 | 5.5 | 1 |
  | DS M1024（BM 32） | (9, 564) | 5076 | 约 63 | 约 13 |

  - 每个 wave 走完整个 K；Qwen TP4 BM 16 / 32 只覆盖真实的 10 个 N16 块（2 个 WG × 5 个 wave），BM 64 照算补零的 12 个（3 个 WG × 4 个 wave）。
- **数据放置**：权重直读寄存器，提前 5 个 K64 步；激活放 LDS 环：DS / MTP BM 16 为两组、每组 4 个 K64 步，DS / MTP BM 32、MTP 与 Qwen 的 BM 64 为两组、每组 2 个，Qwen BM 16 / 32 为 4 槽、每槽 1 个（逐步搬）。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；A(k)、W(k) = 第 k 个 K64 步的激活、权重，d(j) = K64 步 4j … 4j+3 共用的指数差字。下图是主路径：Qwen TP2 的 BM 16 / 32，4 个 wave、4 槽激活环、小表在 LDS；其他变体 = 主路径 + 改动包（图下的折叠，按字母顺序叠加），各变体的完整流程嵌在任务划分表里它那一行下面）：

```text
常量：K = H = 2560 = 40 个 K64 步；一个 WG = 1 个 M 块（BM 16 / 32 = 1 / 2 个 M16 块）× 4 个 N16 块（64 gate + 同号 64 up 通道）
      4 个 wave 各管 1 个 N16 块；提前 5 个 K64 步；激活环 4 槽、每槽 1 个 K64 步，每 2 步一次 b
      每 lane 每步读激活 4 / 8 B（BM 16 / 32）、权重 16 B，每 4 步再读 8 B 指数差字
序言
  每个 wave 把整套小表写进 LDS
  读块头：总行数、本 M 块的 expert、各 M16 块的排序行号（每 lane 一个）→ 等
  → 有效 M16 块数 S（尾部全是填充的 M16 块不算；S = 0 退出；每种 S 一份代码）
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  → 发读 A0–A4，再发 W0 d0 W1 W2 W3 W4 d1 → 等 A0、A1 → 写进环槽 0、1 → b
for k = 0 … 39（K64 步 k = K 64k … 64k+63；编译期展开，每步一个调度区）
  [k ≤ 34] 发读 A(k+5)，再发 W(k+5)、[k = 3、7、…、31] d((k+5)/4)（激活在前：等激活不连带等后面的权重）
  → [k ≤ 37] 等 A(k+2) → 写进环槽 (k+2) % 4（k−2 用过的槽）
  → 从环读 A(k) | 等 W(k) → 查小表解码 W(k) → 4·S 条 MFMA（2 条累加链 × S 个 M16 块 × 2 个 K32）
  → [k = 1、3、…、37] b
收尾
  发读 xs（每个 M16 块一个 token）与本 wave 16 个 gate / 16 个 up 通道的通道因子 | 交换一半累加器（lane l 与 l^32）
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid（填充行写到缓冲外，丢弃）
```

记号：`for k = a … b` 循环、循环体缩进一级；`[k ≤ 34]`、`[k = 1、3、…]` 只在这些步做（行首管整行，行中只管紧跟的一步）；`→` 必要先后；`|` 穿插、不定顺序；「等 X」用前等读 X 到达；`b` WG barrier（不等全局读）。

改动包（点开看；`-` 是叠加前的行，`+` 是换成的行，空格开头的是上下文，`…` 是中间略去的行，`~ 「a」→「b」` 把各行里的 a 换成 b）：

<details><summary>Ⓐ 常量 · DS / MTP（#6–#8、#10 的 BM 16 / 32 / 64）：K = H = 5120 = 80 个 K64 步，循环 k = 0 … 79，各步号的界加 40</summary>

```diff
~ 「K = H = 2560 = 40 个 K64 步」→「K = H = 5120 = 80 个 K64 步」
~ 「for k = 0 … 39」→「for k = 0 … 79」
~ 「[k ≤ 34]」→「[k ≤ 74]」
~ 「[k = 3、7、…、31]」→「[k = 3、7、…、71]」
~ 「[k ≤ 37]」→「[k ≤ 77]」
~ 「[k = 1、3、…、37]」→「[k = 1、3、…、77]」
```

</details>

<details><summary>Ⓑ 分组环 · DS / MTP 的各种 BM 与 Qwen BM 64：激活按组搬，环 = 两组、每组 2 个 K64 步；组首发读后面第 2 组，组末等下一组、写进另一半再 b</summary>

`H` 5120 时每 lane 一次读 16 B 激活、覆盖一组（BM 16 为 4 步、BM 32 为 2 步）；BM 64 每次搬两步（每 lane 2 × 16 B），一行 128 B 正好一条 cache line。
组首、组末随 K 走：Qwen BM 64 组首 k = 0、2、…、34，组末 k = 1、3、…、37；DS / MTP 的 BM 32 / 64（叠 Ⓐ 后）组首 0、2、…、74，组末 1、3、…、77（BM 16 见 Ⓒ）。

```diff
~ 「提前 5 个 K64 步；激活环 4 槽、每槽 1 个 K64 步，每 2 步一次 b」→「权重提前 5 个 K64 步；激活环两组、每组 2 个 K64 步，提前两组发读，每组一次 b」
~ 「每 lane 每步读激活 4 / 8 B（BM 16 / 32）、权重 16 B」→「每 lane 每组读激活 16 B、每步读权重 16 B」
  …
-   → 发读 A0–A4，再发 W0 d0 W1 W2 W3 W4 d1 → 等 A0、A1 → 写进环槽 0、1 → b
+   → 发读第 0、1 组激活（A0–A3），再发 W0 d0 W1 W2 W3 W4 d1 → 等第 0 组 → 写进环的前一半 → b
  …
-   → [k ≤ …
~ 「发读 A(k+5)，再发」→「发读 [k = 0、2、4、…] 第 k/2 + 2 组激活（A(k+4)、A(k+5)），再发」
~ 「] b」→「] 等第 (k+1)/2 组 → 写进环的另一半（上一组读过的那半）→ b」
```

</details>

<details><summary>Ⓒ 每组 4 步 · DS / MTP 的 BM 16：激活环每组从 2 个 K64 步改成 4 个（组首 k = 0、4、…、68 发读，组末 k = 3、7、…、75 搬入与 b）</summary>

```diff
~ 「BM 16 / 32 = 1 / 2 个 M16 块」→「BM 16 = 1 个 M16 块」
~ 「每组 2 个 K64 步」→「每组 4 个 K64 步」
~ 「（A0–A3）」→「（A0–A7）」
~ 「[k = 0、2、4、…] 第 k/2 + 2 组激活（A(k+4)、A(k+5)）」→「[k = 0、4、…、68] 第 k/4 + 2 组激活（A(k+8) … A(k+11)）」
~ 「[k = 1、3、…、77] 等第 (k+1)/2 组」→「[k = 3、7、…、75] 等第 (k+1)/4 组」
```

</details>

<details><summary>Ⓓ BM 64、小表现算 · MTP 与 Qwen 的 BM 64：4 个 M16 块、每组每 lane 读 2 × 16 B 激活；不在 LDS 放小表（LDS 恰好 16 KiB，每 CU 4 个 WG），4 个 M16 块都有效时解码提前一步</summary>

```diff
~ 「1 个 M 块（BM 16 / 32 = 1 / 2 个 M16 块）」→「1 个 M 块（BM 64 = 4 个 M16 块）」
~ 「每组读激活 16 B」→「每组读激活 2 × 16 B」
  序言
-   每个 wave 把整套小表写进 LDS
  …
    → 从环读 A(k) | …
+     [S = 4] 解码提前一步：本步 16 条 MFMA 用上一步解好的 W(k)（k = 0 当步解），每条 MFMA 后插 3 条 VALU：等 W(k+1) → 解码 W(k+1)（最后一步不解）
~ 「查小表解码 W(k)」→「现算小表、解码 W(k)」
```

</details>

<details><summary>Ⓔ 5 个 wave、跳过补零 · Qwen TP4 的 BM 16 / 32：I 160 补零到 192，grid 只发真实的 10 个 N16 块（2 个 WG × 5 个 wave），补零的 2 个由管最后 2 个真实 N16 块的 wave 写 0</summary>

```diff
~ 「× 4 个 N16 块（64 gate + 同号 64 up 通道）」→「× 5 个 N16 块（80 gate + 同号 80 up 通道）」
~ 「4 个 wave 各管 1 个 N16 块」→「5 个 wave 各管 1 个 N16 块」
~ 「→ 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号」→「→ 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号（只有前 4 个 wave 搬：第 5 个的读作废、写进 LDS 末尾的哑区）」
    → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid（填充行写到缓冲外，丢弃）
+     | [N 方向第 2 个 WG 的 wave 3、4（管真实 N16 块 8、9）] 顺带把补零的 N16 块 10、11（通道 160–191）写 0
```

</details>

- **关键设计**：权重不经 LDS、每个 wave 直读且只读一遍，激活全 WG 读一次经 LDS 共享：这一档在 R44 时是 prefill 的 0.93×（Qwen TP2）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 小表在 LDS（BM 64 现算）；5 wave 的 WG 每 CU 放几个见变体表。
- 每个 wave 的块：2 × 有效 M16 块数个 16×16 MFMA 块（两条累加链 × M16 块，BM 16 / 32 / 64 最多 2 / 4 / 8 个）；每个 MFMA 块的 16 行 = 8 个 gate 通道 + 同号的 8 个 up 通道，16 列 = 一个 M16 块的 16 个排序行（2.2 行成对）。
- **提前 5 步**：在现在的编译产物上轮流跑 3–6 步、比 kernel 耗时（2 轮，7 个 stream case，probe6），5 是唯一没有一处慢 ≥ 1% 的取值。
  - 6 步多 0–6 个寄存器：Qwen TP2 BM 64（M2048）128 → 132、每 SIMD 4 → 3 个 wave，慢 4.6%；Qwen TP4 BM 16（M256，5 wave 的 WG）每 CU 5 → 4 个 WG，慢 1.9%；其余在 ±0.8% 内。
  - 4 步少 4–8 个：Qwen TP4 BM 16 每 CU 5 → 6 个 WG，快 1.6%；Qwen TP2 BM 32（M1024）每 SIMD 6 → 7 个 wave，却慢 1.2%（BM 32 上提前量比占用要紧）。按形状细调可再快 1.6%，要加派发规则，没做（probe6）。
  - 3 步：Qwen TP2 BM 32 慢 2.1%；DS / MTP BM 16 每次搬 4 步激活，提前量不能小于 4。
  - 7 步：除 DS / MTP BM 32（仍 5 个 wave）外其余变体都掉一档，没测。
- 激活读排在权重读前：读计数按发出顺序数，等激活时不必连带等后面的权重。
- 每 2 步一次 barrier（比每步一次快约 1%），它同时保护两件事：这 2 步写进环的激活在下 2 步读之前落地；上 2 步对环的读在槽被重写之前完成。4 槽环里每个槽的生命周期（b 只在奇数步末）：

  ```text
  环槽 k % 4   | 步 k−2           | 步 k−1  | 步 k             | 步 k+1  | 步 k+2
  k 为偶数     | 写 A(k)          | 步末 b  | 读 A(k)          | 步末 b  | 写 A(k+4)
  k 为奇数     | 写 A(k) · 步末 b |         | 读 A(k) · 步末 b |         | 写 A(k+4)
  ```

  写与读之间、读与下次写之间各隔一个 b；分组环同理、以组为单位：组内读环的一半，组末写另一半再 b。
- 每个 K64 步（stream Down 是每一对）自成一个调度区：读、写环与 barrier 都留在本步，编译器不能跨步挪动（单独的收益依据未记录）。
- BM 64 的激活每次搬两个 K64 步：一行 128 B 正好一条 cache line；只搬半条时，半条的请求堵在访存队列里、挡住后面的权重读。
- BM 64 的小表改现算：LDS 恰好 16 KiB，每 CU 4 个 WG 而不是 3 个：0.88–0.97×。
- `H ≥ 5120`：每 lane 一次读 16 B 激活、覆盖几步（BM 16 每 4 步、BM 32 每 2 步一次），而不是每步读 4 / 8 B。
- **提前解码**：4 个 M16 块时，每步 16 条 MFMA 盖得住两行 36 条解码 VALU，就在第 `k` 步的 MFMA 之间解第 `k+1` 步，每条 MFMA 后插 3 条 VALU（VALU 与 MFMA 同发的比例 46% → 70%）。M16 块少时解码 VALU 是瓶颈，各步自己解（提前解码多占 8 个寄存器）。
- 权重非临时读（读一次就不再用）：Gate/Up 快 10–24%。
- 跳过补零（Qwen TP4 BM 16 / 32 只覆盖 10 个真实 N16 块：从 4 个 wave 起取最少能整除 N16 块数的个数，即 5 个）：stream M16–512 0.90–0.96×。BM 64 照算补零的 12 个 N16 块（3 个 WG × 4 个 wave）：一次搬两个 K64 步的激活（8 KiB）分不匀给 5 个 wave。
- **试过 Gate/Up 收尾直接量化，不用**：收尾经 LDS 汇总整行最大值、直接写 FP8，省掉 ③；为凑齐整行，一个 WG 的 4 个 wave 覆盖全部 `I`，累加器多（寄存器 218–236 个、每 SIMD 2 个 wave）。
  - 适用条件（`BM` > 16、`H < 4096`、累加器 `8·(I/64)·(BM/16)` ≤ 96 个寄存器、补零的 `I` 只从 BM 64 起）只剩 Qwen TP2 BM 32、TP4 BM 64：`H ≥ 4096` 时普通版 + 行量化快（0.8×）；Qwen TP4 BM 32 跳过补零的普通版 + 行量化是它的 0.97–0.99×。
  - 这两处普通版 + 行量化也快 1.6% / 1.9%（M1024 / M2048，提交信息）：省下的行量化抵不过占用的损失（推断）。
- LDS：激活环两组 × 每组 2 或 4 个 K64 步，按 [M16 块][行][64 B] 排，行内 16 B 块按行号异或换位（换位理由与是否无冲突依据未记录）；小表（BM 64 现算）。

</details>

#### C. prefill 4 wave 版

- **用在哪**：prefill 档（#11、#12）的 ②，路由不到持久化门槛时用（否则换 D），标签 `a8w4_gateup_prefill_bm64_bn128_tk128`。
- **输入 → 输出**：`xq` FP8 `[M, H]`、`xs`、按 M64 块排好的排序行 → bf16 `mid` `[M, TOPK, I]`。
- **任务划分**（每个变体行下面是它各模型的完整流程，点开看；标题写在流水线主路径上叠了哪些改动包）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>Qwen</td><td>#11，路由数低于持久化门槛（M &lt; 5958）</td><td>4（寄存器与 LDS）</td><td>128（编译时限定每 SIMD 4 个 wave）→ 4</td><td>16 KiB</td><td>64 行 × 128 通道（64 gate + 64 up），K 每步 128（一个 K128 步）</td><td>4</td><td>1 → 4</td><td>1×4</td><td>64 行 × (16 gate + 16 up)</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen（#11，TP2 M2053–5957、TP4 M2612–5957） · 主路径</summary><pre>常量：K = H = 2560 = 20 个 K128 步（每步两个 K64 半步）；一个 WG = 1 个 M64 块 × 1 个 N64 块（64 gate + 64 up 通道）
      4 个 wave，各管 64 行 × (16 gate + 16 up)；A 两个寄存器槽（激活提前 2 个 K128 步）、W 两个寄存器槽（提前 2 个 K128 步）
      有效行数 64：每个 K128 步 32 条 MFMA = 2 个 K64 半步 × 4 个 M16 块 × 2 个 K32 × 2 条累加链
序言
  读总行数（本 M 块越界就整块退出）| 读本 M 块的 expert id
  本 M 块的 64 个排序行号 → LDS → b
  各线程取输出行号（收尾用）与激活行号；按第 16 / 32 / 48 行是否填充定有效行数 16 / 32 / 48 / 64
    → b（这块 LDS 让给激活缓冲）
  发读 A(0)、W(0) → 等齐
  → 发读 W(1)（W 槽 1）→ A(0) 写入 LDS 缓冲 0 → 发读 A(1)（A 槽 1）
  → 解码 W(0,0) → b
for k = 0 … 19（K128 步 k = K 128k … 128k+127；每步一个调度区；W 槽、A 槽、LDS 缓冲按 k%2 轮换；
               运行时循环 9 次、每次 2 个 K128 步，k = 18、19 展开在循环后）
  前半（K64 半步 0，MFMA 第 1–16 条；不发全局读）
    从 LDS 缓冲 k%2 读 A(k,0)（4 条）
    → 交错：16 条 MFMA(k,0)
            | 解码 W(k,1)
            | 从 LDS 读 A(k,1)（第 2 / 4 / 6 / 8 条后各 1 条）
  后半（K64 半步 1，MFMA 第 17–32 条）
    交错：16 条 MFMA(k,1)
        | [k ≤ 17] 第 17、18 条后发读 W(k+2) 进 W 槽 k%2（W(k,1) 已在前半解码完）
        | [k ≤ 18] 等 W(k+1) → 解码 W(k+1,0)
        | [k ≤ 17] 第 25、26 条后发读 A(k+2) 进 A 槽 k%2（[k 偶数] 第 25 条后先发 W(k+2) 的指数差字）
        | [k ≤ 18] 等 A(k+1) → 写入 LDS 缓冲 (k+1)%2（第 31、32 条旁）
    → b
  [有效行数 16 / 32 / 48]（每步 8 / 16 / 24 条 MFMA，每半 4 / 8 / 12 条）全局读改在：
    前半第 1 条后发读 A(k+2)（48 行两条：第 1、2 条后）；后半第 1、2 条后发 W(k+2)、[k 偶数] 第 3 条后发指数差字
收尾
  发读通道因子（gate、up）与各输出行的 xs | 交换一半累加器
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 舍入 bf16 → 按输出行号写 mid</pre></details></td></tr>
<tr><td>DS / MTP</td><td>#11、#12（DS 低于持久化门槛：M &lt; 12288、<code>M_r</code> &lt; 3072；MTP 全部）</td><td>同上</td><td>128（编译时限定每 SIMD 4 个 wave，溢出 12 B / lane）→ 4</td><td>同上</td><td>同上</td><td>4</td><td>同上</td><td>同上</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS / MTP（#11、#12，DS 低于持久化门槛） · 主路径 + Ⓐ 常量 + Ⓑ 一个 A 槽</summary><pre>常量：K = H = 5120 = 40 个 K128 步（每步两个 K64 半步）；一个 WG = 1 个 M64 块 × 1 个 N64 块（64 gate + 64 up 通道） ◀Ⓐ
      4 个 wave，各管 64 行 × (16 gate + 16 up)；A 一个寄存器槽（激活提前 1 个 K128 步）、W 两个寄存器槽（提前 2 个 K128 步） ◀Ⓑ
      有效行数 64：每个 K128 步 32 条 MFMA = 2 个 K64 半步 × 4 个 M16 块 × 2 个 K32 × 2 条累加链
序言
  读总行数（本 M 块越界就整块退出）| 读本 M 块的 expert id
  本 M 块的 64 个排序行号 → LDS → b
  各线程取输出行号（收尾用）与激活行号；按第 16 / 32 / 48 行是否填充定有效行数 16 / 32 / 48 / 64
    → b（这块 LDS 让给激活缓冲）
  发读 A(0)、W(0) → 等齐
  → 发读 W(1)（W 槽 1）→ A(0) 写入 LDS 缓冲 0 ◀Ⓑ
  → 解码 W(0,0) → b
for k = 0 … 39（K128 步 k = K 128k … 128k+127；每步一个调度区；W 槽、LDS 缓冲按 k%2 轮换； ◀ⒶⒷ
               运行时循环 19 次、每次 2 个 K128 步，k = 38、39 展开在循环后） ◀Ⓐ
  前半（K64 半步 0，MFMA 第 1–16 条） ◀Ⓑ
    从 LDS 缓冲 k%2 读 A(k,0)（4 条）
    → 交错：16 条 MFMA(k,0)
            | [k ≤ 38] 第 1、2 条后发读 A(k+1)（进唯一的 A 槽） ◀Ⓑ
            | 解码 W(k,1)
            | 从 LDS 读 A(k,1)（第 2 / 4 / 6 / 8 条后各 1 条）
  后半（K64 半步 1，MFMA 第 17–32 条）
    交错：16 条 MFMA(k,1)
        | [k ≤ 37] 第 17、18 条后发读 W(k+2) 进 W 槽 k%2，[k 偶数] 第 19 条后发它的指数差字（W(k,1) 已在前半解码完） ◀Ⓑ
        | [k ≤ 38] 等 W(k+1) → 解码 W(k+1,0) ◀Ⓐ
        | [k ≤ 38] 等 A(k+1) → 写入 LDS 缓冲 (k+1)%2（第 31、32 条旁） ◀Ⓐ
    → b
  [有效行数 16 / 32 / 48]（每步 8 / 16 / 24 条 MFMA，每半 4 / 8 / 12 条）全局读同样排，条号按每半的条数算： ◀Ⓑ
    前半第 1 条后发读 A(k+1)（48 行两条：第 1、2 条后）；后半第 1、2 条后发 W(k+2)、[k 偶数] 第 3 条后发指数差字 ◀Ⓑ
收尾
  发读通道因子（gate、up）与各输出行的 xs | 交换一半累加器
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 舍入 bf16 → 按输出行号写 mid</pre></details></td></tr>
</tbody>
</table>

  - grid = (`I`/64, M 块数上界)：x 维 = N64 块数（一个 N64 块 = 64 个 gate 通道与同号的 up），y 维 = M 块数上界。`H` ≥ 5120 且路由 ≥ 16384 时按 XCD 分块、改成一维：grid = ⌈M 块数上界 / 4⌉ × 4 × (`I`/64)；记 n = `I`/64、s = ⌊`w`/4⌋，WG `w` 在 XCD `w` mod 4 上，算 M 块 4·⌊s/n⌋ + (`w` mod 4) 的第 s mod n 个 N64 块，即每个 XCD 一次拿 1 个 M 块、接连算完它的 n 个 N64 块。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M4096 | (5, 1208) | 6040 | 约 75 | 约 19 |
  | DS M2048 | (9, 570) | 5130 | 约 64 | 约 17 |

  - 一个 WG 算一个 M64 块 × 一个 N64 块（64 个 gate 通道与同号的 64 个 up），只算有效行。
- **数据放置**：激活按 token 号从 `xq` 取进寄存器，再写进 LDS 双缓冲（每次一个 K128 步），提前 2 个 K128 步（`H ≤ 2560`；有效行数 64 时在阶段后半才发）或 1 个；权重 gate 行与同通道 up 行成对直读寄存器，两槽轮换、提前 2 个 K128 步。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；`A(k)`、`W(k)` = 第 `k` 个 K128 步的激活、权重，`A(k,i)`、`W(k,i)` = 它的第 `i` 个 K64 半步；一个 K128 步 = 一个阶段（以一次 b 结束，折叠里的「阶段 k」）。下图是主路径：Qwen（`H` 2560，两个 A 槽、激活提前 2 个 K128 步）；其他变体 = 主路径 + 改动包（图下的折叠，按字母顺序叠加），各变体的完整流程嵌在任务划分表里它那一行下面）：

```text
常量：K = H = 2560 = 20 个 K128 步（每步两个 K64 半步）；一个 WG = 1 个 M64 块 × 1 个 N64 块（64 gate + 64 up 通道）
      4 个 wave，各管 64 行 × (16 gate + 16 up)；A 两个寄存器槽（激活提前 2 个 K128 步）、W 两个寄存器槽（提前 2 个 K128 步）
      有效行数 64：每个 K128 步 32 条 MFMA = 2 个 K64 半步 × 4 个 M16 块 × 2 个 K32 × 2 条累加链
序言
  读总行数（本 M 块越界就整块退出）| 读本 M 块的 expert id
  本 M 块的 64 个排序行号 → LDS → b
  各线程取输出行号（收尾用）与激活行号；按第 16 / 32 / 48 行是否填充定有效行数 16 / 32 / 48 / 64
    → b（这块 LDS 让给激活缓冲）
  发读 A(0)、W(0) → 等齐
  → 发读 W(1)（W 槽 1）→ A(0) 写入 LDS 缓冲 0 → 发读 A(1)（A 槽 1）
  → 解码 W(0,0) → b
for k = 0 … 19（K128 步 k = K 128k … 128k+127；每步一个调度区；W 槽、A 槽、LDS 缓冲按 k%2 轮换；
               运行时循环 9 次、每次 2 个 K128 步，k = 18、19 展开在循环后）
  前半（K64 半步 0，MFMA 第 1–16 条；不发全局读）
    从 LDS 缓冲 k%2 读 A(k,0)（4 条）
    → 交错：16 条 MFMA(k,0)
            | 解码 W(k,1)
            | 从 LDS 读 A(k,1)（第 2 / 4 / 6 / 8 条后各 1 条）
  后半（K64 半步 1，MFMA 第 17–32 条）
    交错：16 条 MFMA(k,1)
        | [k ≤ 17] 第 17、18 条后发读 W(k+2) 进 W 槽 k%2（W(k,1) 已在前半解码完）
        | [k ≤ 18] 等 W(k+1) → 解码 W(k+1,0)
        | [k ≤ 17] 第 25、26 条后发读 A(k+2) 进 A 槽 k%2（[k 偶数] 第 25 条后先发 W(k+2) 的指数差字）
        | [k ≤ 18] 等 A(k+1) → 写入 LDS 缓冲 (k+1)%2（第 31、32 条旁）
    → b
  [有效行数 16 / 32 / 48]（每步 8 / 16 / 24 条 MFMA，每半 4 / 8 / 12 条）全局读改在：
    前半第 1 条后发读 A(k+2)（48 行两条：第 1、2 条后）；后半第 1、2 条后发 W(k+2)、[k 偶数] 第 3 条后发指数差字
收尾
  发读通道因子（gate、up）与各输出行的 xs | 交换一半累加器
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 舍入 bf16 → 按输出行号写 mid
```

记号：`for k = a … b` 循环、循环体缩进；`→` 必要先后；`|` 穿插、不定顺序；「等 X」用前等读 X 到达；`b` WG barrier（不等全局读）；`[k ≤ 17]` 只在这些 k 做。

改动包（点开看；`-` 是叠加前的行，`+` 是换成的行，空格开头的是上下文，`…` 是中间略去的行，`~ 「a」→「b」` 把各行里的 a 换成 b）：

<details><summary>Ⓐ 常量 · DS / MTP（H 5120）：K = 5120 = 40 个 K128 步，循环到 k = 39（运行时 19 次、每次 2 个 K128 步，k = 38、39 展开在循环后），发读与解码的条件跟着改成 k ≤ 37 / 38</summary>

```diff
~ 「K = H = 2560 = 20 个 K128 步」→「K = H = 5120 = 40 个 K128 步」
~ 「for k = 0 … 19」→「for k = 0 … 39」
~ 「运行时循环 9 次、每次 2 个 K128 步，k = 18、19 展开在循环后」→「运行时循环 19 次、每次 2 个 K128 步，k = 38、39 展开在循环后」
~ 「[k ≤ 17]」→「[k ≤ 37]」
~ 「[k ≤ 18]」→「[k ≤ 38]」
```

</details>

<details><summary>Ⓑ 一个 A 槽 · DS / MTP（H 5120）：激活只提前 1 个 K128 步（两个 A 槽在 H 5120 会溢出寄存器）：A(k+1) 在本步前半第 1、2 条 MFMA 后发、本步末写进 LDS，W(k+2) 与指数差字改在后半开头连着发；任何有效行数都这样排</summary>

```diff
~ 「A 两个寄存器槽（激活提前 2 个 K128 步）」→「A 一个寄存器槽（激活提前 1 个 K128 步）」
-   → 发读 W(1)（W 槽 1）→ A(0) 写入 LDS 缓冲 0 → 发读 A(1)（A 槽 1）
+   → 发读 W(1)（W 槽 1）→ A(0) 写入 LDS 缓冲 0
  …
~ 「W 槽、A 槽、LDS 缓冲按 k%2 轮换」→「W 槽、LDS 缓冲按 k%2 轮换」
-   前半（K64 半步 0，MFMA 第 1–16 条；不发全局读）
+   前半（K64 半步 0，MFMA 第 1–16 条）
      从 LDS 缓冲 k%2 读 A(k,0)（4 条）
      → 交错：16 条 MFMA(k,0)
+             | [k ≤ 38] 第 1、2 条后发读 A(k+1)（进唯一的 A 槽）
  …
-         | [k ≤ 37] 第 17、18 条后发读 W(k+2) 进 W 槽 k%2（W(k,1) 已在前半解码完）
+         | [k ≤ 37] 第 17、18 条后发读 W(k+2) 进 W 槽 k%2，[k 偶数] 第 19 条后发它的指数差字（W(k,1) 已在前半解码完）
  …
-         | [k ≤ 37] 第 25、26 条后发读 A(k+2) 进 A 槽 k%2（[k 偶数] 第 25 条后先发 W(k+2) 的指数差字）
  …
-   [有效行数 16 / 32 / 48]（每步 8 / 16 / 24 条 MFMA，每半 4 / 8 / 12 条）全局读改在：
-     前半第 1 条后发读 A(k+2)（48 行两条：第 1、2 条后）；后半第 1、2 条后发 W(k+2)、[k 偶数] 第 3 条后发指数差字
+   [有效行数 16 / 32 / 48]（每步 8 / 16 / 24 条 MFMA，每半 4 / 8 / 12 条）全局读同样排，条号按每半的条数算：
+     前半第 1 条后发读 A(k+1)（48 行两条：第 1、2 条后）；后半第 1、2 条后发 W(k+2)、[k 偶数] 第 3 条后发指数差字
```

</details>

- **关键设计**：两块 LDS 缓冲每阶段只读当前块、只写另一块，每个 K128 步一次 barrier 同时保护读与写；`mid` 写 bf16，行量化读的字节减半（是写 f32 `mid` 时的 0.66–0.80×）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>


**tile 为什么是 64 行 × 128 通道 × 128 K**（沿用单卡 op 在路由多时的选择）：
- 64 行 = 一个 M64 块；128 通道 = 4 个 wave × (16 gate + 16 up)，同号的 gate / up 在 lane `l` 与 `l ^ 32` 之间收尾交换（2.2）。每个 wave 2 × 4 = 8 个 16×16 MFMA 块（两条累加链 × 4 个 M16 块，块内行列同 3.2 B；有效行 16 / 32 / 48 时 2 / 4 / 6 个）。
- K128 步 = 两个 K64 半步：LDS 双缓冲 2 × 64 行 × 128 B = 16 KiB，与限定的 128 个寄存器一起把每 CU 定在 4 个 WG。
- 单卡 op 在路由少时用 K256 步（LDS 32 KiB）；TP 进 prefill 档时路由一定多，那个分支走不到，已删。
- 更大的 tile 评估过、放不下（提交信息）：256 通道约要 330 个寄存器，`I` 320 / 192 / 576 还要补零 20% / 33% / 11%；128 行约要 300 个寄存器、LDS 64 KiB，且一项要同一 expert 的两个 M 块。
- 其余组合在 TP 的形状上没有实测。

**为什么每个 K128 步只要一次 barrier**（LDS 两块缓冲的生命周期）：

```text
时刻            | 阶段 k−1 末 | 阶段 k 前半 | 阶段 k 末   | 阶段 k+1 前半 | 阶段 k+1 末 |
缓冲 k % 2      | 写入 A(k)   | 读 A(k)     |             |               | 写入 A(k+2) |
缓冲 1 − k % 2  |             |             | 写入 A(k+1) | 读 A(k+1)     |             |
barrier         | b           |             | b           |               | b           |
```

每个阶段只读当前块、只写另一块；阶段末的一次 barrier 同时保证「刚写的 `A(k+1)` 在下一阶段读之前落地」和「本阶段对 `A(k)` 的读在它被 `A(k+2)` 重写之前完成」。访存计数只等本阶段要用的读，比它晚发的读继续在途。

**为什么这样排**：
- 权重提前 2：两个寄存器槽轮换，`W(k+2)` 复用 `W(k)` 的槽，只能在后半、`W(k)` 解码完以后发；这样 `W(k+1)` 前半的解码等的是一整个阶段之前发的读。
- 激活提前 2（`H ≤ 2560`）：`A(k+2)` 在阶段 `k` 里发进寄存器槽 `k % 2`（`A(k)` 上阶段末已写进 LDS，槽已空），阶段 `k+1` 末写进 LDS；`H` 更大时这第二个槽在每 SIMD 4 个 wave（128 个寄存器）下会溢出、慢 2–5%，所以只提前 1（`A(k+1)` 阶段开头发、同阶段末写进 LDS）。
- 有效行数 64、`H ≤ 2560` 时前半不发全局读，Gate/Up 是前半发读的 0.980×（Qwen TP2 M4096）：
  - 前半发 `A(k+2)`：两条读多占 8 个寄存器、活到阶段末；奇数 K128 步阶段的前半本来就比偶数阶段多占约 3 个，按图穿插要 129 个、超过 128。
  - 超过时编译器把这一阶段退回源码顺序：读与解码成块排在 MFMA 之后，还溢出 5 个寄存器；读挪到后半，两个阶段都按图穿插、不溢出。
  - 代价：`A(k+2)` 从发出到必须到齐约 1.2 个阶段，前半发读约 1.5 个（访存计数按发出顺序，下一阶段后半等 `W(k+2)` 时连带等它）。
  - 程序里先写 `W(k+2)` 的读、后写 `A(k+2)` 的读：调度提示按程序顺序把读分到各个位置。试过只挪奇数阶段的读：不再退回，但溢出 8–17 个寄存器。
  - 有效行数 16 / 32 / 48 与 `H > 2560` 在前半发读没有被退回、按图穿插，所以不挪，激活提前得更多。
- 占用限定在每 SIMD 4 个 wave（编译时，每 wave 最多 128 个寄存器）：放开时编译器用 132 个寄存器、每 SIMD 3 个 wave，更慢（幅度依据未记录）。限定后 DS / MTP（`H` 5120）仍溢出：编译产物里每 lane 12 B 写到 scratch，是全部 kernel 里唯一真正写 scratch 的；Qwen 不溢出。
- 只算有效行（向上取整到 16），激活仍按 32 行一趟搬进 LDS；收尾每 lane 写 8 B，填充行的写落在缓冲外、被丢弃。
- 两个 K128 步共用一个指数差字（只在偶数 K128 步读）；每个 K128 步内重排 K，每步只建一张小表（2.2）。
- 按 XCD 分块（`H ≥ 5120` 且路由 ≥ 16384，且不走持久化版：DS 路由 16384–73727、MTP 路由 ≥ 16384）：grid 改一维，同一 M 块的各 N64 块排在同一个 XCD、共用 L2。Gate/Up 每个 XCD 一次只拿 1 个 M 块，相邻 M 块分在不同 XCD；同 expert 的相邻 M 块同 XCD 的是 Down（一次 4 个，3.4 D）。开 ÷ 关（DS，M29 实测）：Gate/Up 0.99×（M2048–8192），整层 M4096–8192 0.99×；收益约 1%、没有一例变慢，所以保留。旧记的「DS M32768 0.96×」出处未记录，复现不了：M32768 的 Gate/Up 走持久化版、不分块，整层 1.00×（1.4）。
- `mid` 写 bf16 的代价：多一次舍入（精度守护用例核过误差 ≤ 按行量化 f32 的 1.05 倍）；舍入用 RNE，与 torch 的转换逐位相同；试过在 `Down_tp` 序言里量化：4–5 个 N 段各量化一遍，`Down_tp` 慢 2–15%。
- LDS：激活双缓冲，一行 = 一个 K128 步的 128 B，16 B 块按行号异或换位（同 aiter 单卡 FP8 MoE 的 Gate/Up；依据未记录），共 16 KiB。

</details>

#### D. prefill 持久化乒乓版

- **用在哪**：prefill 档（#11、#12）的 ②，路由数 `M·TOPK` 很多时（Qwen ≥ 65536、DS ≥ 73728；MTP 不用）替换 C，标签同 C。
- **输入 → 输出**：同 C，输出与 C 逐位相同。
- **任务划分**（每个变体行下面是它各模型的完整流程，点开看；标题写在流水线主路径上叠了哪些改动包）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>Qwen</td><td>#11，路由 ≥ 65536（M ≥ 5958）</td><td>1，常驻（寄存器）</td><td>195–201 → 2</td><td>32 KiB（每组 16）</td><td>两组的全部项，逐项算：组 q 做本 XCD 的第 q、q + 40、… 项，共 ⌈(本 XCD 的项数 − q) / 40⌉ 项（本 XCD 的项数 = 它的 M 块数 × <code>I</code>/64，随 M；Qwen TP2 M16384 每组约 96 项、一个 WG 约 192 项）；一项 = 64 行 × 128 通道（64 gate + 64 up），K 每步 128（<code>H</code> 2560 共 20 步）</td><td>8</td><td>2 → 2（两组各 1 个）</td><td>2 组，每组 1×4</td><td>本组每一项的 64 行 × (16 gate + 16 up)（逐项算，两组各做各的项）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen（#11，M5958 起） · 主路径 + Ⓐ 常量</summary><pre>常量：K = H = 2560 = 20 个 K128 步（每步两个 K64 半步）；一项 = 1 个 M64 块 × 1 个 N64 块（64 gate + 64 up 通道），每个 M64 块 5 项（TP2：I 320）或 3 项（TP4：I 192） ◀Ⓐ
      80 个 WG（每 CU 一个）× 2 组（wave 0–3、4–7），每组 4 个 wave 在每项里各管 64 行 × (16 gate + 16 up)；组 q = 2 ×（WG 号 ÷ 4 取整）+ 组号，每个 XCD 40 个组
      每组：LDS 双缓冲（按 k%2）、A 两个寄存器槽（按 k%2）、W 四个寄存器槽（按 k%4）、累加器两套（本项、上一项留着收尾）；读提前 2 个 K128 步
序言（每组）
  读总行数 → 本组的项数 = ⌈(本 XCD 的项数 − q) / 40⌉（本 XCD 的项数 = 它的 M 块数 × 5（TP2）/ 3（TP4）；为 0 的组直接结束） ◀Ⓐ
  → 定本组前两项 → 读这两项的 expert id | 读第一项的排序行号 → 各线程的激活行偏移
  → 发读 A(0)、W(0) → 等齐 → A(0) 写入 LDS 缓冲 0
  → 发读第一项的通道因子（给「上一项」的收尾占位）→ 发读 A(1)（A 槽 1）、W(1)（W 槽 1）
  → 解码 W(0,0) → 等 LDS 写 → b
  [组 1] 再过一次 b：从此比组 0 晚一个阶段
for j = 0 … 本组项数 − 1（项 j = 本 XCD 的第 q + 40j 项；运行时循环；j = 0 时「上一项」的写出落进 0 字节视图、被丢掉）
  for k = 0 … 19（K128 步 k = 两个阶段、各一个调度区；k 0–19 全部编译期展开（头 16 个 + 尾 4 个），没有中间的循环） ◀Ⓐ
    内存阶段（优先级 0，不发 VALU）
      [k = 1、4、7、10] 交换上一项 M16 块 (k−1)/3 的半个累加器
      [k = 16、17] 跨 lane 广播本项的行号（k16）、xs（k17） ◀Ⓐ
      从 LDS 缓冲 k%2 读 A(k)
      → 等 A(k+1)、W(k+1)（k19：下一项的 A(0)、W(0)；按发出顺序算好的计数：之后发的元数据读、写出不等） ◀Ⓐ
      → A(k+1) 写入 LDS 缓冲 (k+1)%2
        | [k = 19] 发读本项的通道因子（下一项收尾用） ◀Ⓐ
        | [k ≤ 17] 发读 A(k+2) 进 A 槽 k%2、W(k+2) 进 W 槽 (k+2)%4 ◀Ⓐ
        | [k = 18、19] 改发下一项的 A(0) / A(1)、W(0) / W(1)，槽同上（没有下一项时读 0 字节视图） ◀Ⓐ
        | [k = 2、3、6、9、16] 元数据（排在 tile 读之后）：k2 下一项的行号 · k3 再下一项的 expert · k6 本项的行号 · k9 本项的 xs · k16 下一项的缓冲 ◀Ⓐ
        | [k = 5、8、11、14] 写出上一项 M16 块 (k−5)/3（每 lane 8 B）
      → b（不等 LDS 写）
    计算阶段（优先级 3）
      等 LDS 读 A(k)（与交换）到达（A(k+1) 的 LDS 写不等）
      → 32 条 MFMA：前半 C += W(k,0)·A(k,0)（上一阶段解好的）、后半 C += W(k,1)·A(k,1)；每半 16 条先按 K32 分两半、每个 K32 内按 M16 块排 ◀Ⓐ
        其间按 VALU 条数均匀插入：解码 W(k,1)（排在后半之前）→ 解码 W(k+1,0)
          → [k ≤ 12] 上一项收尾的小段：k0 S0 · k1 P0 · k2 Q0 · k3 R0 S1 · k4 P1 · k5 Q1 · k6 R1 S2 · k7 P2 · k8 Q2 · k9 R2 S3 · k10 P3 · k11 Q3 · k12 R3
          → [k = 8、12、16、17] 元数据计算：k8 xs 的地址 · k12 下一项的激活行偏移 · k16 M16 块 0、1 的输出行 · k17 M16 块 2、3 的输出行 ◀Ⓐ
      → 钉住累加器与 W(k+1,0) → 等 A(k+1) 的 LDS 写落地 → 优先级 0 → b
收尾
  [组 0] 补一次 b（配组 1 序言多的那次）
  → 等全部读写 → 最后一项的收尾不再摊，逐个 M16 块：选数 → 交换 → 拼 gate / up → × 通道因子 × xs →（限幅）→ SiLU·up → bf16 → 写出</pre></details></td></tr>
<tr><td>DS</td><td>#11 M ≥ 12288、#12 <code>M_r</code> ≥ 3072</td><td>同上</td><td>同上</td><td>同上</td><td>同上，<code>H</code> 5120 共 40 步（DS M32768 每组约 183 项、一个 WG 约 367 项）</td><td>8</td><td>同上</td><td>同上</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS（#11 的 M12288 起、#12 的 M_r 3072 起） · 主路径</summary><pre>常量：K = H = 5120 = 40 个 K128 步（每步两个 K64 半步）；一项 = 1 个 M64 块 × 1 个 N64 块（64 gate + 64 up 通道），每个 M64 块 9 项（I 576 = 9 个 N64 块）
      80 个 WG（每 CU 一个）× 2 组（wave 0–3、4–7），每组 4 个 wave 在每项里各管 64 行 × (16 gate + 16 up)；组 q = 2 ×（WG 号 ÷ 4 取整）+ 组号，每个 XCD 40 个组
      每组：LDS 双缓冲（按 k%2）、A 两个寄存器槽（按 k%2）、W 四个寄存器槽（按 k%4）、累加器两套（本项、上一项留着收尾）；读提前 2 个 K128 步
序言（每组）
  读总行数 → 本组的项数 = ⌈(本 XCD 的项数 − q) / 40⌉（本 XCD 的项数 = 它的 M 块数 × 9；为 0 的组直接结束）
  → 定本组前两项 → 读这两项的 expert id | 读第一项的排序行号 → 各线程的激活行偏移
  → 发读 A(0)、W(0) → 等齐 → A(0) 写入 LDS 缓冲 0
  → 发读第一项的通道因子（给「上一项」的收尾占位）→ 发读 A(1)（A 槽 1）、W(1)（W 槽 1）
  → 解码 W(0,0) → 等 LDS 写 → b
  [组 1] 再过一次 b：从此比组 0 晚一个阶段
for j = 0 … 本组项数 − 1（项 j = 本 XCD 的第 q + 40j 项；运行时循环；j = 0 时「上一项」的写出落进 0 字节视图、被丢掉）
  for k = 0 … 39（K128 步 k = 两个阶段、各一个调度区；k 0–15 编译期展开，16–35 运行时循环 5 次、每次 4 个 K128 步，36–39 编译期展开）
    内存阶段（优先级 0，不发 VALU）
      [k = 1、4、7、10] 交换上一项 M16 块 (k−1)/3 的半个累加器
      [k = 36、37] 跨 lane 广播本项的行号（k36）、xs（k37）
      从 LDS 缓冲 k%2 读 A(k)
      → 等 A(k+1)、W(k+1)（k39：下一项的 A(0)、W(0)；按发出顺序算好的计数：之后发的元数据读、写出不等）
      → A(k+1) 写入 LDS 缓冲 (k+1)%2
        | [k = 39] 发读本项的通道因子（下一项收尾用）
        | [k ≤ 37] 发读 A(k+2) 进 A 槽 k%2、W(k+2) 进 W 槽 (k+2)%4
        | [k = 38、39] 改发下一项的 A(0) / A(1)、W(0) / W(1)，槽同上（没有下一项时读 0 字节视图）
        | [k = 2、3、6、9、36] 元数据（排在 tile 读之后）：k2 下一项的行号 · k3 再下一项的 expert · k6 本项的行号 · k9 本项的 xs · k36 下一项的缓冲
        | [k = 5、8、11、14] 写出上一项 M16 块 (k−5)/3（每 lane 8 B）
      → b（不等 LDS 写）
    计算阶段（优先级 3）
      等 LDS 读 A(k)（与交换）到达（A(k+1) 的 LDS 写不等）
      → 32 条 MFMA：前半 C += W(k,0)·A(k,0)（上一阶段解好的）、后半 C += W(k,1)·A(k,1)；每半 16 条按 M16 块排（一个 M16 块的两个 K32 连着发）
        其间按 VALU 条数均匀插入：解码 W(k,1)（排在后半之前）→ 解码 W(k+1,0)
          → [k ≤ 12] 上一项收尾的小段：k0 S0 · k1 P0 · k2 Q0 · k3 R0 S1 · k4 P1 · k5 Q1 · k6 R1 S2 · k7 P2 · k8 Q2 · k9 R2 S3 · k10 P3 · k11 Q3 · k12 R3
          → [k = 8、12、36、37] 元数据计算：k8 xs 的地址 · k12 下一项的激活行偏移 · k36 M16 块 0、1 的输出行 · k37 M16 块 2、3 的输出行
      → 钉住累加器与 W(k+1,0) → 等 A(k+1) 的 LDS 写落地 → 优先级 0 → b
收尾
  [组 0] 补一次 b（配组 1 序言多的那次）
  → 等全部读写 → 最后一项的收尾不再摊，逐个 M16 块：选数 → 交换 → 拼 gate / up → × 通道因子 × xs →（限幅）→ SiLU·up → bf16 → 写出</pre></details></td></tr>
</tbody>
</table>

  - grid = (80, 1, 1)：每 CU 一个 WG；一「项」= 一个 M64 块 × 一个 N64 块（64 个 gate 通道与同号 up），项按 XCD 静态分给各组：组号 q = 2 ×（WG 号 ÷ 4 取整）+ 组号，取本 XCD 的第 q、q + 40、… 项。项的编号：M 块每 4 个一批轮流分给 4 个 XCD，每个 XCD 把自己的 M 块 × `I`/64 个 N64 块排成一列（M 块在外、N64 块在内）。下表按均匀随机路由估算。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M16384（约 3,070 个 M 块、约 15,400 项） | (80, 1, 1) | 80 | 1 | 1（每组约 96 项） |
  | DS M32768（约 3,260 个 M 块、约 29,400 项） | (80, 1, 1) | 80 | 1 | 1（每组约 183 项） |

  - wave 0–3 = 组 0、4–7 = 组 1，8 个 wave 不切同一项；两组错开一个阶段，一组在算、一组在搬。
- **数据放置**：累加器两套（当前项一套，上一项那套留着收尾）；激活与权重都提前 2 个 K128 步，而且跨项提前。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；每个 K128 步两个阶段，各以一次 WG 级 b 结束；下图是一个组的视角；上一项的收尾按 4 个 M16 块分（M16 块 `n` = 0..3），每块分 S 选数 → 交换 → P / Q / R（拼 gate / up、乘、SiLU、舍入）→ 写出几段，图里按 K128 步列出（S0 = M16 块 0 的 S；各段的内容与排布表见折叠）。下图是主路径：DS（`H` 5120，一项 40 个 K128 步）；其他变体 = 主路径 + 改动包（阶段时间线下的折叠，按字母顺序叠加），各变体的完整流程嵌在任务划分表里它那一行下面）：

```text
常量：K = H = 5120 = 40 个 K128 步（每步两个 K64 半步）；一项 = 1 个 M64 块 × 1 个 N64 块（64 gate + 64 up 通道），每个 M64 块 9 项（I 576 = 9 个 N64 块）
      80 个 WG（每 CU 一个）× 2 组（wave 0–3、4–7），每组 4 个 wave 在每项里各管 64 行 × (16 gate + 16 up)；组 q = 2 ×（WG 号 ÷ 4 取整）+ 组号，每个 XCD 40 个组
      每组：LDS 双缓冲（按 k%2）、A 两个寄存器槽（按 k%2）、W 四个寄存器槽（按 k%4）、累加器两套（本项、上一项留着收尾）；读提前 2 个 K128 步
序言（每组）
  读总行数 → 本组的项数 = ⌈(本 XCD 的项数 − q) / 40⌉（本 XCD 的项数 = 它的 M 块数 × 9；为 0 的组直接结束）
  → 定本组前两项 → 读这两项的 expert id | 读第一项的排序行号 → 各线程的激活行偏移
  → 发读 A(0)、W(0) → 等齐 → A(0) 写入 LDS 缓冲 0
  → 发读第一项的通道因子（给「上一项」的收尾占位）→ 发读 A(1)（A 槽 1）、W(1)（W 槽 1）
  → 解码 W(0,0) → 等 LDS 写 → b
  [组 1] 再过一次 b：从此比组 0 晚一个阶段
for j = 0 … 本组项数 − 1（项 j = 本 XCD 的第 q + 40j 项；运行时循环；j = 0 时「上一项」的写出落进 0 字节视图、被丢掉）
  for k = 0 … 39（K128 步 k = 两个阶段、各一个调度区；k 0–15 编译期展开，16–35 运行时循环 5 次、每次 4 个 K128 步，36–39 编译期展开）
    内存阶段（优先级 0，不发 VALU）
      [k = 1、4、7、10] 交换上一项 M16 块 (k−1)/3 的半个累加器
      [k = 36、37] 跨 lane 广播本项的行号（k36）、xs（k37）
      从 LDS 缓冲 k%2 读 A(k)
      → 等 A(k+1)、W(k+1)（k39：下一项的 A(0)、W(0)；按发出顺序算好的计数：之后发的元数据读、写出不等）
      → A(k+1) 写入 LDS 缓冲 (k+1)%2
        | [k = 39] 发读本项的通道因子（下一项收尾用）
        | [k ≤ 37] 发读 A(k+2) 进 A 槽 k%2、W(k+2) 进 W 槽 (k+2)%4
        | [k = 38、39] 改发下一项的 A(0) / A(1)、W(0) / W(1)，槽同上（没有下一项时读 0 字节视图）
        | [k = 2、3、6、9、36] 元数据（排在 tile 读之后）：k2 下一项的行号 · k3 再下一项的 expert · k6 本项的行号 · k9 本项的 xs · k36 下一项的缓冲
        | [k = 5、8、11、14] 写出上一项 M16 块 (k−5)/3（每 lane 8 B）
      → b（不等 LDS 写）
    计算阶段（优先级 3）
      等 LDS 读 A(k)（与交换）到达（A(k+1) 的 LDS 写不等）
      → 32 条 MFMA：前半 C += W(k,0)·A(k,0)（上一阶段解好的）、后半 C += W(k,1)·A(k,1)；每半 16 条按 M16 块排（一个 M16 块的两个 K32 连着发）
        其间按 VALU 条数均匀插入：解码 W(k,1)（排在后半之前）→ 解码 W(k+1,0)
          → [k ≤ 12] 上一项收尾的小段：k0 S0 · k1 P0 · k2 Q0 · k3 R0 S1 · k4 P1 · k5 Q1 · k6 R1 S2 · k7 P2 · k8 Q2 · k9 R2 S3 · k10 P3 · k11 Q3 · k12 R3
          → [k = 8、12、36、37] 元数据计算：k8 xs 的地址 · k12 下一项的激活行偏移 · k36 M16 块 0、1 的输出行 · k37 M16 块 2、3 的输出行
      → 钉住累加器与 W(k+1,0) → 等 A(k+1) 的 LDS 写落地 → 优先级 0 → b
收尾
  [组 0] 补一次 b（配组 1 序言多的那次）
  → 等全部读写 → 最后一项的收尾不再摊，逐个 M16 块：选数 → 交换 → 拼 gate / up → × 通道因子 × xs →（限幅）→ SiLU·up → bf16 → 写出
```

记号：`for k = a … b` 循环、循环体缩进；`→` 必要先后；`|` 穿插、不定顺序；`[k = 1、4、7、10]` 只在这些 k 做；`b` WG barrier，`b（不等 LDS 写）` 会合前不等 LDS 写；优先级 0 / 3 = 发射优先级（3 最高）。

阶段时间线（每个 b 把组 0 的一个阶段与组 1 的一个阶段配成一对）：

```text
barrier          b          b          b          b          b
组 0       | 内存 k     | 计算 k     | 内存 k+1   | 计算 k+1   |
组 1       | 计算 k−1   | 内存 k     | 计算 k     | 内存 k+1   |
内存 k（优先级 0，无 VALU）：[部分 K128 步] 交换 / 广播 · 读 LDS 的 A(k) · 等 A(k+1)、W(k+1) · A(k+1) 写进 LDS
                            · 发 A(k+2)、W(k+2) · [部分 K128 步] 元数据读、上一项写出 · b（不等 LDS 写）
计算 k（优先级 3）：等 A(k) 读到 · 32 条 MFMA，其间均匀插入解码 W(k) 后半、W(k+1) 前半、[部分 K128 步] 上一项收尾小段与元数据计算
                    · 等 A(k+1) 写落地 · b
```

改动包（点开看；`-` 是叠加前的行，`+` 是换成的行，空格开头的是上下文，`…` 是中间略去的行，`~ 「a」→「b」` 把各行里的 a 换成 b）：

<details><summary>Ⓐ 常量 · Qwen（H 2560）：一项 20 个 K128 步 = 头 16 个 + 尾 4 个，没有中间的循环；每个 M64 块 5 项（TP2）/ 3 项（TP4）；尾部的条件跟着改成 k = 16–19；MFMA 在每半里先按 K32 分两半（快约 1%）</summary>

```diff
~ 「K = H = 5120 = 40 个 K128 步」→「K = H = 2560 = 20 个 K128 步」
~ 「每个 M64 块 9 项（I 576 = 9 个 N64 块）」→「每个 M64 块 5 项（TP2：I 320）或 3 项（TP4：I 192）」
~ 「它的 M 块数 × 9」→「它的 M 块数 × 5（TP2）/ 3（TP4）」
-   for k = 0 … 39（K128 步 k = 两个阶段、各一个调度区；k 0–15 编译期展开，16–35 运行时循环 5 次、每次 4 个 K128 步，36–39 编译期展开）
+   for k = 0 … 19（K128 步 k = 两个阶段、各一个调度区；k 0–19 全部编译期展开（头 16 个 + 尾 4 个），没有中间的循环）
~ 「36、37」→「16、17」
~ 「k36」→「k16」
~ 「k37」→「k17」
~ 「k39」→「k19」
~ 「[k = 39]」→「[k = 19]」
~ 「[k ≤ 37]」→「[k ≤ 17]」
~ 「[k = 38、39]」→「[k = 18、19]」
~ 「9、36]」→「9、16]」
~ 「每半 16 条按 M16 块排（一个 M16 块的两个 K32 连着发）」→「每半 16 条先按 K32 分两半、每个 K32 内按 M16 块排」
```

</details>

- **关键设计**：两组错开一个阶段，一组在算、一组在搬，项与项之间流水线不断：MFMA 忙的比例 DS M32768 73.2% → 81.6%（单卡线程跟踪）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

**为什么常驻**：C 每个 WG 只做一项，序言与收尾期间 MFMA 空着；乒乓若仍是每项一个 WG，收益会被序言和收尾吃掉，所以做成常驻。MFMA 忙的比例：DS M32768 73.2% → 81.6%、Qwen TP2 69.1% → 80.2%（线程跟踪，单卡任务的提交信息）；本层全卡计数器口径约 68%（DS）–72%（Qwen）（M29 实测，1.1）。

**门槛**（Gate/Up 耗时对 4 wave 版，M29 实测，kernel 级）：
- 代价在小批：持久化版每项都按整 64 行算，4 wave 版只算到第一个填充行（取整到 16）；`R` 越小，不满的 M 块占比越高。
- Qwen TP2 路由 45056 1.08×、65538 1.00×、90112 1.01×、135168 0.99×、180224（M16384）0.97–0.98×（TP4 1.08–1.09× / 1.00× / 1.01–1.02× / 0.99× / 1.00×）；DS 49152 1.03×、73728 0.95×、98304（M16384）0.89×。
- Qwen 的交叉点在 90112–135168 之间，65536 偏早，但整层 M5958–8192 差 ≤ 0.3%：4 wave 版的读挪到阶段后半后快了约 2%（3.2 C），交叉点右移；此前单卡测量 M8192 是 0.95×。
- DS 的交叉点在 49152–73728 之间，门槛取 73728（M12288，实测里持久化版开始赢的第一个点）：整层 M8192 1.01×、M12288 快 1.6–2.6%（bench 无 case）、M16384 0.95×。
- MTP（`E` 128）M16384 / 32768 是 1.01–1.02× / 0.99–1.00×（单卡测量），不用。
- `H` 要是 512 的倍数且 ≥ 2560：一项 `H`/128 个 K128 步 = 头 16 个 + 每轮 4 个的循环体 + 尾 4 个，所以 K128 步数是 4 的倍数且 ≥ 20（提交信息：只建 BM64 / BN128 / TK128、`K` 是 512 的倍数且 ≥ 2560）。

**项的分配**：wave 0–3 是组 0、4–7 是组 1，组内每个 wave 每项 8 个 16×16 MFMA 块（同 C）；一项的 64 行里填充行也算。
- M 块每 4 个一批轮流分给 4 个 XCD（同 expert 的相邻 M 块共用 L2；对每批 1 个：DS M32768 0.99×）。
- 项编号：每个 XCD 把自己的 M 块 × NT 个 N64 块排成一列，M 块在外、N64 块在内（NT = `I`/64，一个 N64 块 = 64 个 gate 通道与同号 up）。
- WG `w` 在 XCD `w` mod 4 上，它的两组记作 q = 2 ×（`w` ÷ 4 取整）+ 组号；每个 XCD 20 个 WG × 2 组 = 40 个组，组 `q` 取本 XCD 的第 `q`、`q+40`、… 项，做完就退出。
- 例 Qwen TP2（NT = 5）40 个 M 块：XCD 0 / 1 各 12 个 M 块 60 项（q < 20 的组 2 项，其余 1 项），XCD 2 / 3 各 8 个 M 块 40 项（每组 1 项）；40 是 5 的倍数，所以一个组只换 M 块不换 N64 块。DS 的 NT = 9：每轮 M 块号 +4、N64 块号 +4（模 9，绕回时 M 块号再 +1）。

**跨项提前**：一项的最后 4 个 K128 步已发下一项的描述和前两个 K128 步；内存阶段在 `A(k+1)` 写进 LDS 之后发 `A(k+2)`、`W(k+2)`（地址只改标量偏移），再发元数据的读与上一项的写出。

**为什么每个阶段一个 b 够**（本组两块 LDS 缓冲的生命周期；内存阶段末的 b 不等 LDS 写）：

```text
本组的阶段      | 内存 k−1   | 计算 k−1           | 内存 k     | 计算 k             | 内存 k+1
缓冲 k % 2      | 写 A(k)    | 末尾等写落地 · b   | 读 A(k)    | 开头等读到达 … b   | 写 A(k+2)
缓冲 (k+1) % 2  | 读 A(k−1)  | 开头等读到达 … b   | 写 A(k+1)  | 末尾等写落地 · b   | 读 A(k+1)
```

写由同组下一个计算阶段的末尾等、读由下一个计算阶段的开头等，之后都还隔一个 b 才轮到另一侧。

**收尾怎么摊**：上一项的 4 个 M16 块（M16 块 `n = 0..3`，运算同 C 的收尾）各占头里 6 个 K128 步，相邻两个错开 3 个。一个组的头 16 个 K128 步如下（每个 K128 步先走内存阶段、再走计算阶段；元数据的读与计算也排在这里，图中未画）：

```text
K128 步    0    1    2    3    4    5    6    7    8    9    10   11   12   13   14   15
内存阶段   ·    X0   ·    ·    X1   W0   ·    X2   W1   ·    X3   W2   ·    ·    W3   ·
计算阶段   S0   P0   Q0   R0   P1   Q1   R1   P2   Q2   R2   P3   Q3   R3   ·    ·    ·
                          S1             S2             S3    （与上一个 M16 块的 R 同在一个计算阶段）
```

- S 选数（第 `3n` 个计算阶段）：lane `l` 与 `l ^ 32` 拿着同一批 8 个通道，一个是 gate、一个是 up（2.2）；每个 lane 用 select 把这个 M16 块的 8 个累加器分成两半，自己收尾的 4 个通道留下，对方收尾的 4 个放进待发寄存器。
- X 交换（第 `3n+1` 个内存阶段）：经 LDS 硬件的跨 lane 置换，不发 VALU，所以能放进内存阶段。
- P（第 `3n+1` 个计算阶段）：留下的与收到的拼成 4 个通道的 gate / up；前 2 个通道 × 通道因子 × `xs`，（DS / MTP）限幅。
- Q（第 `3n+2` 个计算阶段）：后 2 个通道同样乘、限幅；前 2 个通道算 `SiLU(gate)·up`、舍入成 bf16。
- R（第 `3n+3` 个计算阶段）：后 2 个通道算 `SiLU(gate)·up`、舍入。
- W 写出（第 `3n+5` 个内存阶段）：每 lane 8 B，排在该阶段的 tile 读之后；4 个 M16 块到第 14 个 K128 步写完。
- 依据：提交信息只说收尾拆成小段、铺进头部的计算阶段与内存阶段，没有记间隔与位置的理由。隔 3 个 K128 步让相邻两个 M16 块只在一个计算阶段重叠（R 与下一个的 S），各计算阶段分到的收尾 VALU 大致相当，便于按条数均匀插进 MFMA 之间（推断）。为什么是 3、写出为什么放 `3n+5` 而不是 `3n+4`：依据未记录。

**为什么这样排**：
- 两组错开一个阶段：任何时刻一组在算、一组在搬，同一 CU 上 MFMA 与访存重叠。
- barrier 是 WG 级的：每次都把组 0 的一个阶段与组 1 的一个阶段配成一对、同时结束（一对的长度取较长者）；两组的项数可能差一项，那时 barrier 配上的是别的阶段，已退出的组不再计入。
- **优先级**：wave 的发射优先级 0–3，同一 SIMD 上几个 wave 都有指令可发时先发高的。两组在每个 SIMD 上各一个 wave，计算组优先，MFMA 不断流；内存组的读写只填空隙（发出后在后台跑）。
  - 取值 3 / 0：全设 0（只改立即数，寄存器不变）kernel 0.996–1.004×、整层 0.997–1.005×（Qwen TP2 M16384 / M32768、DS M32768，M29 实测），单独看不出收益（在噪声内）。
  - 试过不行：流式 kernel 与自写 shared Down（3.6，同一 SIMD 上的 wave 做同样的事）加优先级，实测无效（提交信息）；这里两组角色不同，也测不出收益（上一条）。
- **内存阶段不发 VALU**：它和另一组的计算阶段同时跑，VALU 会和对方的 MFMA、解码抢发射：把收尾 VALU 放进内存阶段是 1.02–1.03×。为此内存阶段要的地址都预先算好放寄存器，按项变的 M 块号、expert 号放标量偏移与缓冲描述符（标量指令不占 VALU），项坐标推进也不用除法。
- **收尾摊进头 16 个 K128 步**：上面的排布到第 14 个 K128 步才写完，16 又是循环展开 4 的倍数（`H` 2560 一项正好 20 个 K128 步 = 16 个头 + 4 个尾，没有循环体）；更短的头没有实测记录。
- **收益怎么分**：摊销单独的贡献（M29 实测）：上一项的收尾改在本项开始前一次做完（寄存器 195–201 → 161–163 个），Gate/Up 1.17×（Qwen TP2 M16384 / M32768）、1.04×（DS M32768），整层 1.06× / 1.01×，即不摊销时 Qwen 的持久化版比 4 wave 版还慢（0.98 × 1.17 ≈ 1.15）；DS 一项 40 个 K128 步，收尾的占比只有 Qwen 的一半。禁 VALU 的贡献见上一条（1.02–1.03×）。整体：Gate/Up 耗时见上面的门槛；单卡任务受影响的 13 例 Gate/Up 0.88–0.95×、整次调用 0.93–0.98×（提交信息）。同结构的自写 shared Down 乒乓版（3.6）记过：每 tile 一个 WG 时序言露出 10–12%、收尾露出 2–7%。
- **提前 2 个 K128 步**：每 CU 约 32 条读在途；提前 3 个时在途数与读延迟都翻倍，慢 0.5%。
- **编排细节**（改代码时要守的规则，讲设计时不必展开）：
  - 每阶段末把累加器与下阶段要用的解码结果「钉住」，否则编译器把 MFMA 链和解码挪过 barrier（TP2 耗时 6 倍、寄存器溢出）。
  - VALU 按条数均匀插在 MFMA 之间（每条 MFMA 后 2–3 条）；权重 lane 排布同 C（不用交换的排布慢 5%）。
  - 插 VALU 的分组提示按「VALU 或超越函数指令」计数，指数与倒数也算在内，否则 SiLU 那几段扎堆。
  - MFMA 原地累加，结果写回输入累加器的寄存器；让输入累加器活过本条 MFMA，每条都要写新寄存器，慢 4–5%。
  - 各累加器之间的 MFMA 顺序（每个 K64 半步内）：`H` 2560（一项 20 个 K128 步，没有循环体）时 K32 在外、M16 块在内，否则 M16 块在外，各快约 1%。
  - 元数据：每个内存阶段最多 2 条额外的读、排在 tile 的读之后；每项一条 token 号、一条 `xs` 的读，经跨 lane 置换广播到收尾的行。
  - 额外的读只改后两个阶段的等待计数，所以循环体每 4 个 K128 步重复一次（有断言核对）。
- 寄存器 195–201 个、每 SIMD 2 个 wave，不溢出到内存。

</details>

### 3.3 行量化

- **用在哪**：③：#4–#12 用 `a8w4_row_quant_fp8`；decode 槽对（Qwen M ≥ 3、DS M ≥ 4）用 `a8w4_row_quant_decode`。
- **输入 → 输出**：f32 `mid`（stream、decode 槽对）或 bf16 `mid`（prefill）→ FP8 行 + 每行 f32 scale；规则同 2.3，两者输出逐位相同。
- **任务划分**（每个变体行下面是它各模型的完整流程，点开看；标题写在流水线主路径上叠了哪些改动包）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td><code>row_quant_fp8</code>：f32 <code>mid</code></td><td>stream（#4–#10）</td><td>8（wave 上限）</td><td>29–45 → 8</td><td>0</td><td>256/L 行 × <code>I</code>：<code>I</code> 192 为 32 行，320 / 576 为 16 行</td><td>4</td><td>1 → 8</td><td>4×1</td><td>64/L 行，相邻 L 个 lane 一行</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen TP2（#4、#9） · 主路径</summary><pre>常量：I = 320 = 每 lane 5 块 × 16 个 lane × 4 个 f32（一块 16 B）
      一个 WG 4 个 wave × 每 wave 4 行 = 16 行；一行占 16 个相邻 lane，l = 行内序号 0–15
for c = 0 … 4（lane l 的第 c 块 = 本行第 l + 16c 块；编译期展开）
  发读这一块（越界的行读得 0，后面的写也作废）
→ 等 → 本 lane 各值的 |值| 最大
→ 16 个 lane 间 4 轮交换取最大（lane 号异或 8、4、2、1）→ scale = 最大值 / 240（全零行取 1）→ l = 0 的 lane 写 scale
→ 商：[scale ≥ 2^-64] 倒数 + 2 次修正，否则逐值除法
for c = 0 … 4（编译期展开）
  第 c 块：4 个商 → 打包 FP8 → 写回 4 B</pre></details><details><summary>完整流程 · Qwen TP4（#4、#5、#9） · 主路径 + Ⓐ Qwen TP4 常量</summary><pre>常量：I = 192（160 补零）= 每 lane 6 块 × 8 个 lane × 4 个 f32（一块 16 B） ◀Ⓐ
      一个 WG 4 个 wave × 每 wave 8 行 = 32 行；一行占 8 个相邻 lane，l = 行内序号 0–7 ◀Ⓐ
for c = 0 … 5（lane l 的第 c 块 = 本行第 l + 8c 块；编译期展开） ◀Ⓐ
  发读这一块（越界的行读得 0，后面的写也作废）
→ 等 → 本 lane 各值的 |值| 最大
→ 8 个 lane 间 3 轮交换取最大（lane 号异或 4、2、1）→ scale = 最大值 / 240（全零行取 1）→ l = 0 的 lane 写 scale ◀Ⓐ
→ 商：[scale ≥ 2^-64] 倒数 + 2 次修正，否则逐值除法
for c = 0 … 5（编译期展开） ◀Ⓐ
  第 c 块：4 个商 → 打包 FP8 → 写回 4 B</pre></details><details><summary>完整流程 · DS / MTP（#6–#8、#10） · 主路径 + Ⓑ DS / MTP 常量</summary><pre>常量：I = 576 = 每 lane 9 块 × 16 个 lane × 4 个 f32（一块 16 B） ◀Ⓑ
      一个 WG 4 个 wave × 每 wave 4 行 = 16 行；一行占 16 个相邻 lane，l = 行内序号 0–15
for c = 0 … 8（lane l 的第 c 块 = 本行第 l + 16c 块；编译期展开） ◀Ⓑ
  发读这一块（越界的行读得 0，后面的写也作废）
→ 等 → 本 lane 各值的 |值| 最大
→ 16 个 lane 间 4 轮交换取最大（lane 号异或 8、4、2、1）→ scale = 最大值 / 240（全零行取 1）→ l = 0 的 lane 写 scale
→ 商：[scale ≥ 2^-64] 倒数 + 2 次修正，否则逐值除法
for c = 0 … 8（编译期展开） ◀Ⓑ
  第 c 块：4 个商 → 打包 FP8 → 写回 4 B</pre></details></td></tr>
<tr><td><code>row_quant_fp8</code>：bf16 <code>mid</code></td><td>prefill（#11、#12）</td><td>Qwen 8（wave 上限）/ DS、MTP 5（寄存器）</td><td>52–61 → 8 / 88 → 5</td><td>0</td><td>256/L 行 × <code>I</code>：<code>I</code> 192 为 64 行，320 / 576 为 32 行</td><td>4</td><td>1 → 8 / 5</td><td>4×1</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen TP2（#11） · 主路径 + Ⓒ bf16 输入</summary><pre>常量：I = 320 = 每 lane 5 块 × 8 个 lane × 8 个 bf16（一块 16 B） ◀Ⓒ
      一个 WG 4 个 wave × 每 wave 8 行 = 32 行；一行占 8 个相邻 lane，l = 行内序号 0–7 ◀Ⓒ
for c = 0 … 4（lane l 的第 c 块 = 本行第 l + 8c 块；编译期展开） ◀Ⓒ
  发读这一块（越界的行读得 0，后面的写也作废）
→ 等 → 展开成 f32 → 本 lane 各值的 |值| 最大 ◀Ⓒ
→ 8 个 lane 间 3 轮交换取最大（lane 号异或 4、2、1）→ scale = 最大值 / 240（全零行取 1）→ l = 0 的 lane 写 scale ◀Ⓒ
→ 商：[scale ≥ 2^-64] 倒数 + 2 次修正，否则逐值除法
for c = 0 … 4（编译期展开）
  第 c 块：8 个商 → 打包 FP8 → 写回 8 B ◀Ⓒ</pre></details><details><summary>完整流程 · Qwen TP4（#11） · 主路径 + Ⓐ Qwen TP4 常量 + Ⓓ Qwen TP4 bf16 输入</summary><pre>常量：I = 192（160 补零）= 每 lane 6 块 × 4 个 lane × 8 个 bf16（一块 16 B） ◀ⒶⒹ
      一个 WG 4 个 wave × 每 wave 16 行 = 64 行；一行占 4 个相邻 lane，l = 行内序号 0–3 ◀ⒶⒹ
for c = 0 … 5（lane l 的第 c 块 = 本行第 l + 4c 块；编译期展开） ◀ⒶⒹ
  发读这一块（越界的行读得 0，后面的写也作废）
→ 等 → 展开成 f32 → 本 lane 各值的 |值| 最大 ◀Ⓓ
→ 4 个 lane 间 2 轮交换取最大（lane 号异或 2、1）→ scale = 最大值 / 240（全零行取 1）→ l = 0 的 lane 写 scale ◀ⒶⒹ
→ 商：[scale ≥ 2^-64] 倒数 + 2 次修正，否则逐值除法
for c = 0 … 5（编译期展开） ◀Ⓐ
  第 c 块：8 个商 → 打包 FP8 → 写回 8 B ◀Ⓓ</pre></details><details><summary>完整流程 · DS / MTP（#11、#12） · 主路径 + Ⓑ DS / MTP 常量 + Ⓒ bf16 输入</summary><pre>常量：I = 576 = 每 lane 9 块 × 8 个 lane × 8 个 bf16（一块 16 B） ◀ⒷⒸ
      一个 WG 4 个 wave × 每 wave 8 行 = 32 行；一行占 8 个相邻 lane，l = 行内序号 0–7 ◀Ⓒ
for c = 0 … 8（lane l 的第 c 块 = 本行第 l + 8c 块；编译期展开） ◀ⒷⒸ
  发读这一块（越界的行读得 0，后面的写也作废）
→ 等 → 展开成 f32 → 本 lane 各值的 |值| 最大 ◀Ⓒ
→ 8 个 lane 间 3 轮交换取最大（lane 号异或 4、2、1）→ scale = 最大值 / 240（全零行取 1）→ l = 0 的 lane 写 scale ◀Ⓒ
→ 商：[scale ≥ 2^-64] 倒数 + 2 次修正，否则逐值除法
for c = 0 … 8（编译期展开） ◀Ⓑ
  第 c 块：8 个商 → 打包 FP8 → 写回 8 B ◀Ⓒ</pre></details></td></tr>
<tr><td><code>row_quant_decode</code></td><td>decode 槽对（Qwen M ≥ 3、DS M4–6）</td><td>8（wave 上限）</td><td>16–25 → 8</td><td>0</td><td>4 行 × <code>I</code></td><td>4</td><td>1 → 8</td><td>4×1</td><td>一行</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen TP2（#1，M3–6） · 主路径 + Ⓔ 一个 wave 一行</summary><pre>常量：I = 320 = 80 块 × 4 个 f32（一块 16 B） ◀Ⓔ
      一个 WG 4 个 wave = 4 行；一个 wave 一行，l = lane 号 0–63 ◀Ⓔ
[本行越界] 整个 wave 跳过下面全部 ◀Ⓔ
for c = 0 … 1（lane l 的第 c 块 = 本行第 l + 64c 块，c = 1 只有 l &lt; 16 的有；编译期展开） ◀Ⓔ
  发读这一块（没有块的 lane 重读第 79 块，不改最大值） ◀Ⓔ
→ 等 → 本 lane 各值的 |值| 最大
→ wave 内取最大 → scale = 最大值 / 240（全零行取 1） ◀Ⓔ
→ 商：[行最大值 = 0 或 2^-60 ≤ 行最大值 &lt; 2^127] 倒数 + 2 次修正，否则逐值除法 ◀Ⓔ
for c = 0 … 1（编译期展开） ◀Ⓔ
  [l + 64c ≤ 79] 第 c 块：4 个商 → 打包 FP8 → 写回 4 B ◀Ⓔ
→ lane 0 写 scale ◀Ⓔ</pre></details><details><summary>完整流程 · Qwen TP4（#1，M3–10） · 主路径 + Ⓔ 一个 wave 一行 + Ⓕ Qwen TP4 decode 常量</summary><pre>常量：I = 192（160 补零）= 48 块 × 4 个 f32（一块 16 B） ◀ⒺⒻ
      一个 WG 4 个 wave = 4 行；一个 wave 一行，l = lane 号 0–63 ◀Ⓔ
[本行越界] 整个 wave 跳过下面全部 ◀Ⓔ
发读本行第 l 块（只有 l &lt; 48 的有；没有块的 lane 重读第 47 块，不改最大值） ◀Ⓕ
→ 等 → 本 lane 各值的 |值| 最大
→ wave 内取最大 → scale = 最大值 / 240（全零行取 1） ◀Ⓔ
→ 商：[行最大值 = 0 或 2^-60 ≤ 行最大值 &lt; 2^127] 倒数 + 2 次修正，否则逐值除法 ◀Ⓔ
[l ≤ 47] 4 个商 → 打包 FP8 → 写回 4 B ◀Ⓕ
→ lane 0 写 scale ◀Ⓔ</pre></details><details><summary>完整流程 · DS（#2 M4–6、#3 M_r 1） · 主路径 + Ⓔ 一个 wave 一行 + Ⓖ DS decode 常量</summary><pre>常量：I = 576 = 144 块 × 4 个 f32（一块 16 B） ◀ⒺⒼ
      一个 WG 4 个 wave = 4 行；一个 wave 一行，l = lane 号 0–63 ◀Ⓔ
[本行越界] 整个 wave 跳过下面全部 ◀Ⓔ
for c = 0 … 2（lane l 的第 c 块 = 本行第 l + 64c 块，c = 2 只有 l &lt; 16 的有；编译期展开） ◀ⒺⒼ
  发读这一块（没有块的 lane 重读第 143 块，不改最大值） ◀ⒺⒼ
→ 等 → 本 lane 各值的 |值| 最大
→ wave 内取最大 → scale = 最大值 / 240（全零行取 1） ◀Ⓔ
→ 商：[行最大值 = 0 或 2^-60 ≤ 行最大值 &lt; 2^127] 倒数 + 2 次修正，否则逐值除法 ◀Ⓔ
for c = 0 … 2（编译期展开） ◀ⒺⒼ
  [l + 64c ≤ 143] 第 c 块：4 个商 → 打包 FP8 → 写回 4 B ◀ⒺⒼ
→ lane 0 写 scale ◀Ⓔ</pre></details></td></tr>
</tbody>
</table>

  - grid = ⌈`mid` 行数 ÷ 每 WG 行数⌉：行数 = `M`·`TOPK`（decode 槽对为 `M`·槽列）。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M4096 的 bf16 `mid`（45056 行，L = 8） | (1408, 1, 1) | 1408 | 17.6 | 约 3 |
  | decode Qwen TP2 M3（33 行 = 3 × 11 个槽列） | (9, 1, 1) | 9 | 约 0.1 | 1 |

  - `row_quant_fp8` 一行由相邻 L 个 lane 分摊；L 按行宽取，每 lane 至少 4 个 16 B 块：bf16 `mid`（`I` 192）为 4，bf16 `mid`（`I` 320 / 576）与 f32 `mid`（`I` 192）为 8，f32 `mid`（`I` 320 / 576）为 16。`row_quant_decode` 一个 wave 一行。
- **数据放置**：整行在寄存器里，不用 LDS、没有 barrier。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；只有「读 → 等 → 归约 → 写」。下图是主路径：`row_quant_fp8` 读 f32 `mid`、Qwen TP2（stream #4、#9，`I` 320；一行的 lane 数、每 WG 行数与 DS / MTP 相同，只差每 lane 读几块）；其他模型、变体 = 主路径 + 改动包（图下的折叠，按字母顺序叠加），各自的完整流程嵌在任务划分表里它那一行下面）：

```text
常量：I = 320 = 每 lane 5 块 × 16 个 lane × 4 个 f32（一块 16 B）
      一个 WG 4 个 wave × 每 wave 4 行 = 16 行；一行占 16 个相邻 lane，l = 行内序号 0–15
for c = 0 … 4（lane l 的第 c 块 = 本行第 l + 16c 块；编译期展开）
  发读这一块（越界的行读得 0，后面的写也作废）
→ 等 → 本 lane 各值的 |值| 最大
→ 16 个 lane 间 4 轮交换取最大（lane 号异或 8、4、2、1）→ scale = 最大值 / 240（全零行取 1）→ l = 0 的 lane 写 scale
→ 商：[scale ≥ 2^-64] 倒数 + 2 次修正，否则逐值除法
for c = 0 … 4（编译期展开）
  第 c 块：4 个商 → 打包 FP8 → 写回 4 B
```

记号：`for c = 0 … 4` 循环、循环体缩进；`→` 必要先后；「等 X」用前等读 X 到达；`[条件]` 成立才做；块 = 一行里连续的 16 B。

改动包（点开看；`-` 是叠加前的行，`+` 是换成的行，空格开头的是上下文，`…` 是中间略去的行，`~ 「a」→「b」` 把各行里的 a 换成 b）：

<details><summary>Ⓐ Qwen TP4 常量 · stream（#4、#5、#9）与 prefill（#11）的 Qwen TP4：I = 192（160 补零）= 每 lane 6 块 × 8 个 lane，一个 WG 32 行，3 轮取最大</summary>

```diff
~ 「I = 320 = 每 lane 5 块 × 16 个 lane」→「I = 192（160 补零）= 每 lane 6 块 × 8 个 lane」
~ 「每 wave 4 行 = 16 行；一行占 16 个相邻 lane，l = 行内序号 0–15」→「每 wave 8 行 = 32 行；一行占 8 个相邻 lane，l = 行内序号 0–7」
~ 「for c = 0 … 4」→「for c = 0 … 5」
~ 「l + 16c」→「l + 8c」
~ 「16 个 lane 间 4 轮交换取最大（lane 号异或 8、4、2、1）」→「8 个 lane 间 3 轮交换取最大（lane 号异或 4、2、1）」
```

</details>

<details><summary>Ⓑ DS / MTP 常量 · stream（#6–#8、#10）与 prefill（#11、#12）的 DS / MTP：I = 576 = 每 lane 9 块（一行的 lane 数、每 WG 行数同主路径）</summary>

```diff
~ 「I = 320 = 每 lane 5 块」→「I = 576 = 每 lane 9 块」
~ 「for c = 0 … 4」→「for c = 0 … 8」
```

</details>

<details><summary>Ⓒ bf16 输入 · prefill（#11、#12）的 Qwen TP2、DS / MTP：同一个 kernel 读 bf16 mid，每块 8 个值：一行 8 个 lane、一个 WG 32 行，每块写回 8 B</summary>

```diff
~ 「16 个 lane × 4 个 f32」→「8 个 lane × 8 个 bf16」
~ 「每 wave 4 行 = 16 行；一行占 16 个相邻 lane，l = 行内序号 0–15」→「每 wave 8 行 = 32 行；一行占 8 个相邻 lane，l = 行内序号 0–7」
~ 「l + 16c」→「l + 8c」
~ 「→ 等 → 本 lane 各值」→「→ 等 → 展开成 f32 → 本 lane 各值」
~ 「16 个 lane 间 4 轮交换取最大（lane 号异或 8、4、2、1）」→「8 个 lane 间 3 轮交换取最大（lane 号异或 4、2、1）」
~ 「4 个商 → 打包 FP8 → 写回 4 B」→「8 个商 → 打包 FP8 → 写回 8 B」
```

</details>

<details><summary>Ⓓ Qwen TP4 bf16 输入 · prefill（#11）的 Qwen TP4（叠在 Ⓐ 上）：同 Ⓒ，但一行 4 个 lane、一个 WG 64 行，2 轮取最大</summary>

```diff
~ 「8 个 lane × 4 个 f32」→「4 个 lane × 8 个 bf16」
~ 「每 wave 8 行 = 32 行；一行占 8 个相邻 lane，l = 行内序号 0–7」→「每 wave 16 行 = 64 行；一行占 4 个相邻 lane，l = 行内序号 0–3」
~ 「l + 8c」→「l + 4c」
~ 「→ 等 → 本 lane 各值」→「→ 等 → 展开成 f32 → 本 lane 各值」
~ 「8 个 lane 间 3 轮交换取最大（lane 号异或 4、2、1）」→「4 个 lane 间 2 轮交换取最大（lane 号异或 2、1）」
~ 「4 个商 → 打包 FP8 → 写回 4 B」→「8 个商 → 打包 FP8 → 写回 8 B」
```

</details>

<details><summary>Ⓔ 一个 wave 一行 · decode 槽对（标签 row_quant_decode；数是 Qwen TP2 的）：另一个 kernel，一个 wave 一行、一个 WG 4 行，每 lane 2 块（第 2 块只有 l < 16 的有）；快路径按行最大值判，scale 在写完 FP8 后写，字节与 row_quant_fp8 相同</summary>

```diff
- 常量：I = 320 = 每 lane 5 块 × 16 个 lane × 4 个 f32（一块 16 B）
-       一个 WG 4 个 wave × 每 wave 4 行 = 16 行；一行占 16 个相邻 lane，l = 行内序号 0–15
- for c = 0 … 4（lane l 的第 c 块 = 本行第 l + 16c 块；编译期展开）
-   发读这一块（越界的行读得 0，后面的写也作废）
+ 常量：I = 320 = 80 块 × 4 个 f32（一块 16 B）
+       一个 WG 4 个 wave = 4 行；一个 wave 一行，l = lane 号 0–63
+ [本行越界] 整个 wave 跳过下面全部
+ for c = 0 … 1（lane l 的第 c 块 = 本行第 l + 64c 块，c = 1 只有 l < 16 的有；编译期展开）
+   发读这一块（没有块的 lane 重读第 79 块，不改最大值）
  …
- → 16 个 lane 间 4 轮交换取最大（lane 号异或 8、4、2、1）→ scale = 最大值 / 240（全零行取 1）→ l = 0 的 lane 写 scale
- → 商：[scale ≥ 2^-64] 倒数 + 2 次修正，否则逐值除法
- for c = 0 … 4（编译期展开）
-   第 c 块：4 个商 → 打包 FP8 → 写回 4 B
+ → wave 内取最大 → scale = 最大值 / 240（全零行取 1）
+ → 商：[行最大值 = 0 或 2^-60 ≤ 行最大值 < 2^127] 倒数 + 2 次修正，否则逐值除法
+ for c = 0 … 1（编译期展开）
+   [l + 64c ≤ 79] 第 c 块：4 个商 → 打包 FP8 → 写回 4 B
+ → lane 0 写 scale
```

</details>

<details><summary>Ⓕ Qwen TP4 decode 常量 · decode 槽对的 Qwen TP4（叠在 Ⓔ 上）：I = 192（160 补零）= 48 块，每 lane 1 块（l ≥ 48 的 lane 没有块），不循环</summary>

```diff
~ 「I = 320 = 80 块」→「I = 192（160 补零）= 48 块」
- for c = 0 … 1（lane l 的第 c 块 = 本行第 l + 64c 块，c = 1 只有 l < 16 的有；编译期展开）
-   发读这一块（没有块的 lane 重读第 79 块，不改最大值）
+ 发读本行第 l 块（只有 l < 48 的有；没有块的 lane 重读第 47 块，不改最大值）
  …
- for c = 0 … 1（编译期展开）
-   [l + 64c ≤ 79] 第 c 块：4 个商 → 打包 FP8 → 写回 4 B
+ [l ≤ 47] 4 个商 → 打包 FP8 → 写回 4 B
```

</details>

<details><summary>Ⓖ DS decode 常量 · decode 槽对的 DS（叠在 Ⓔ 上）：I = 576 = 144 块，每 lane 3 块（第 3 块只有 l < 16 的有）</summary>

```diff
~ 「I = 320 = 80 块」→「I = 576 = 144 块」
~ 「for c = 0 … 1」→「for c = 0 … 2」
~ 「c = 1 只有 l < 16 的有」→「c = 2 只有 l < 16 的有」
~ 「重读第 79 块」→「重读第 143 块」
~ 「l + 64c ≤ 79」→「l + 64c ≤ 143」
```

</details>

- **关键设计**：每条读写指令覆盖一段连续内存；prefill 的 `mid` 已是 bf16，读的字节减半：是写 f32 `mid` 时的 0.66–0.80×。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- `row_quant_fp8` 的分摊：lane `l` 取第 `l`、`l+L`、… 个 16 B 块，所以 L 个 lane 的同一条读写指令覆盖一段连续内存；L 取能整除块数、且每 lane 至少 4 块的最大的 2 的幂（4–64），「至少 4 块」这条下限的理由依据未记录。
- `row_quant_decode` 只搬 0.04–0.17 MB、耗时 2.4–4.1 µs，几乎全是 kernel 的固定开销（单卡测量），所以槽对 Down 从 M3 起才划算（1.4）；一个 WG 4 个 wave、4 行。
- 量化规则见 2.3；两个 kernel 都修正 2 次，bf16 的 prefill `mid` 也是（修正 1 次只用在 `x` 的量化点）。

</details>

### 3.4 Down

#### A. decode 单槽 / 混合

- **用在哪**：#1–#3 的 ④：Qwen `M ≤ 2`（单槽版）、DS M ≤ 3 与 MTP（混合版），标签 `a8w4_down_decode[_mixed]_{ar,rs}`。
- **输入 → 输出**：f32 `mid` `[M, 槽列, I]`、路由、Down 权重（混合版另有 shared 的 FP8 权重）→ 本卡 f32 partial，收尾经 [decode 交换](#a-decode-交换) 写 bf16 `out`。
- **任务划分**（每个变体行下面是它各模型的完整流程，点开看；标题写在流水线主路径上叠了哪些改动包）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>Qwen 单槽 <code>down_decode_ar</code></td><td>#1，M ≤ 2</td><td>2（wave 上限）</td><td>50–60 → 8</td><td>4.5–5.8 KiB</td><td>1 个 token × 32 通道，K 全长</td><td>11</td><td>3 / 3 / 3 / 2 → 6 / 6 / 6 / 4</td><td>1×1，按槽列分</td><td>一个槽列（10 routed + 融合 shared）× 32 通道</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen TP2（#1，M1–2） · 主路径</summary><pre>常量：K = I = 320 = 5 个 K64 步；先发 3 个 K64 步；指数差字 d0 管步 0–3，d1 管步 4
      一个 WG = 1 个 token × 32 个通道（两个 N16 块），K 全长
      11 个 wave：wave s 管槽列 s（槽列 0–9 routed，槽列 10 是融合进来的 shared、按 routed 算）
序言（每个 wave）
  lane 0–11 各写一张，把本 wave 自己的一套小表写进 LDS
  读本槽列的 expert id、路由权重 | 发读本路由的 f32 mid 行（K 0–319，每 lane 5 个）
  → 等 id → 发读前 3 个 K64 步的权重：d0 W0 W1 W2
  → 发读这两个 N16 块的通道因子
  → 等 mid 行 → wave 内 |值| 最大 → scale → 量化（倒数 + 2 次修正；[极端行] 逐值除法）写进本 wave 的 LDS 段
    （每个 wave 只读自己写的，不要 b）
for i = 0 … 4（K64 步 i = K 64i … 64i+63；编译期展开）
  [1 ≤ i ≤ 2] 补发 W(i+2)：i1 W3 · i2 d1 W4
  → 从 LDS 读激活 → 等 W(i) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条）
收尾
  × 通道因子 × scale × 路由权重（屏蔽的槽选成 0）→ lane &lt; 16 写进 LDS 的 partial 区
  → b（全程唯一一次）→ decode 交换（3.5 A：wave 0、1 各换一个 N16 块）</pre></details><details><summary>完整流程 · Qwen TP4（#1，M1–2） · 主路径 + Ⓐ Qwen TP4 常量 + Ⓓ 补零的最后一步</summary><pre>常量：K = I = 192（160 补零到 192）= 3 个 K64 步；先发 3 个 = 全部；指数差字只有 d0（管步 0–2） ◀Ⓐ
      一个 WG = 1 个 token × 32 个通道（两个 N16 块），K 全长
      11 个 wave：wave s 管槽列 s（槽列 0–9 routed，槽列 10 是融合进来的 shared、按 routed 算）
序言（每个 wave）
  lane 0–11 各写一张，把本 wave 自己的一套小表写进 LDS
  读本槽列的 expert id、路由权重 | 发读本路由的 f32 mid 行（K 0–191，每 lane 3 个；160–191 是 Gate/Up 写的 0） ◀Ⓐ
  → 等 id → 发读全部 3 个 K64 步的权重：d0 W0 W1 W2 ◀Ⓐ
  → 发读这两个 N16 块的通道因子
  → 等 mid 行 → wave 内 |值| 最大 → scale → 量化（倒数 + 2 次修正；[极端行] 逐值除法）写进本 wave 的 LDS 段
    （每个 wave 只读自己写的，不要 b）
for i = 0 … 2（K64 步 i = K 64i … 64i+63；编译期展开） ◀Ⓐ
  [i ≤ 1] 从 LDS 读激活 → 等 W(i) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条） ◀Ⓓ
  [i = 2] 从 LDS 只读前 32 个 K 的激活 → 等 W(2) → 每行只解、只算前一半（高 32 个 lane 用低 32 个 lane 的指数差字）→ 2 条 MFMA ◀Ⓓ
收尾
  × 通道因子 × scale × 路由权重（屏蔽的槽选成 0）→ lane &lt; 16 写进 LDS 的 partial 区
  → b（全程唯一一次）→ decode 交换（3.5 A：wave 0、1 各换一个 N16 块）</pre></details></td></tr>
<tr><td>DS 混合 <code>down_decode_mixed_ar</code></td><td>#2，M ≤ 3</td><td>2（寄存器）</td><td>86 → 5</td><td>6.1 KiB</td><td>同上</td><td>8</td><td>2 → 4</td><td>1×1，按槽列分</td><td>wave 0–5：一个 routed 槽列 × 32 通道；wave 6 / 7：shared 的通道 0–15 / 16–31</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS（#2，M1–3） · 主路径 + Ⓑ DS 常量 + Ⓔ 全部先发 + Ⓕ shared wave + Ⓖ shared 拆给两个 wave</summary><pre>常量：K = I = 576 = 9 个 K64 步；9 个 K64 步全部先发；指数差字 d0 管步 0–3，d1 管步 4–7，d2 管步 8 ◀ⒷⒺ
      一个 WG = 1 个 token × 32 个通道（两个 N16 块），K 全长
      8 个 wave：wave s 管 routed 槽列 s（s = 0–5），wave 6 / 7 管 FP8 shared 的末槽列 6（各 16 个通道） ◀Ⓑ
序言（每个 wave）
  lane 0–11 各写一张，把本 wave 自己的一套小表写进 LDS
  读本槽列的 expert id、路由权重 | 发读本路由的 f32 mid 行（K 0–575，每 lane 9 个） ◀Ⓑ
  → 等 id → 发读全部 9 个 K64 步的权重：d0 W0 W1 W2 W3 · d1 W4 W5 W6 W7 · d2 W8 ◀Ⓔ
  → 发读这两个 N16 块的通道因子
  → 等 mid 行 → wave 内 |值| 最大 → scale → 量化（倒数 + 2 次修正；[极端行] 逐值除法）写进本 wave 的 LDS 段
    （每个 wave 只读自己写的，不要 b）
for i = 0 … 8（K64 步 i = K 64i … 64i+63；编译期展开） ◀Ⓑ
  从 LDS 读激活 → 等 W(i) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条） ◀Ⓔ
shared wave（末槽列；拆给两个 wave，各管一个 N16 块）：小表、mid 行的读与量化同上（读 shared 那一行），其余换成 ◀ⒻⒼ
  读末槽列的 expert id、路由权重与首个 routed id（不算 shared 时权重读 0 字节、partial 选 0） ◀Ⓕ
  → 等 id → 发读本 wave 那个 N16 块全部 9 个 K64 步的 FP8 权重（没有指数差字）→ 发读它的通道因子 ◀ⒻⒼ
  for i = 0 … 8（K64 步 i；编译期展开） ◀Ⓕ
    从 LDS 读激活 → 等 W(i) → 2 条 MFMA（FP8 权重不解码） ◀ⒻⒼ
收尾
  × 通道因子 × scale × 路由权重（屏蔽的槽选成 0）→ lane &lt; 16 写进 LDS 的 partial 区
  → b（全程唯一一次）→ decode 交换（3.5 A：wave 0、1 各换一个 N16 块）</pre></details></td></tr>
<tr><td>MTP 混合 <code>down_decode_mixed_{ar,rs}</code></td><td>#2、#3</td><td>4（寄存器）</td><td>104 → 4</td><td>3.1 KiB</td><td>同上</td><td>4</td><td>1 → 4</td><td>1×1，按槽列分</td><td>wave 0–2：一个 routed 槽列 × 32 通道；wave 3：shared × 32 通道</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · MTP（#2 的 M1–6、#3 的 M_r 1） · 主路径 + Ⓒ MTP 常量 + Ⓔ 全部先发 + Ⓕ shared wave</summary><pre>常量：K = I = 576 = 9 个 K64 步；9 个 K64 步全部先发；指数差字 d0 管步 0–3，d1 管步 4–7，d2 管步 8 ◀ⒸⒺ
      一个 WG = 1 个 token × 32 个通道（两个 N16 块），K 全长
      4 个 wave：wave s 管 routed 槽列 s（s = 0–2），wave 3 管 FP8 shared 的末槽列 3（32 个通道） ◀Ⓒ
序言（每个 wave）
  lane 0–11 各写一张，把本 wave 自己的一套小表写进 LDS
  读本槽列的 expert id、路由权重 | 发读本路由的 f32 mid 行（K 0–575，每 lane 9 个） ◀Ⓒ
  → 等 id → 发读全部 9 个 K64 步的权重：d0 W0 W1 W2 W3 · d1 W4 W5 W6 W7 · d2 W8 ◀Ⓔ
  → 发读这两个 N16 块的通道因子
  → 等 mid 行 → wave 内 |值| 最大 → scale → 量化（倒数 + 2 次修正；[极端行] 逐值除法）写进本 wave 的 LDS 段
    （每个 wave 只读自己写的，不要 b）
for i = 0 … 8（K64 步 i = K 64i … 64i+63；编译期展开） ◀Ⓒ
  从 LDS 读激活 → 等 W(i) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条） ◀Ⓔ
shared wave（末槽列；一个 wave 管两个 N16 块）：小表、mid 行的读与量化同上（读 shared 那一行），其余换成 ◀Ⓕ
  读末槽列的 expert id、路由权重与首个 routed id（不算 shared 时权重读 0 字节、partial 选 0） ◀Ⓕ
  → 等 id → 发读两个 N16 块全部 9 个 K64 步的 FP8 权重（每步两块各一个读，没有指数差字）→ 发读两个 N16 块的通道因子 ◀Ⓕ
  for i = 0 … 8（K64 步 i；编译期展开） ◀Ⓕ
    从 LDS 读激活 → 等 W(i) → 两个 N16 块各 2 条 MFMA（FP8 权重不解码） ◀Ⓕ
收尾
  × 通道因子 × scale × 路由权重（屏蔽的槽选成 0）→ lane &lt; 16 写进 LDS 的 partial 区
  → b（全程唯一一次）→ decode 交换（3.5 A：wave 0、1 各换一个 N16 块）</pre></details></td></tr>
</tbody>
</table>

  - grid = (`H`/32, `M`)：x 维 = N32 块数（一个 WG 管一个 token 的 32 个输出通道），y 维 = token。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M1 | (80, 1) | 80 | 1 | 1 |
  | DS M1 | (160, 1) | 160 | 2 | 1 |
  | DS M2 | (160, 2) | 320 | 4 | 2 |
  | MTP M2 | (160, 2) | 320 | 4 | 1 |

  - 每个 wave 读本路由的 f32 `mid` 行、自己量化成 FP8（不另起行量化 kernel）→ 读这条路由 expert 的 32 行 Down 权重（两个 N16 块成对读）→ 每 K64 步 4 条 MFMA → × 通道因子 × 行 scale × 路由权重，32 个 f32 写进 LDS；b 之后 wave 0、1 各管 16 个通道，按固定二叉树把各槽列相加，再跨卡交换（3.5 A）。
- **数据放置**：每个 wave 把自己那条路由的 `mid` 行量化后放进 LDS 自己的一段；权重直读寄存器，单槽版先发 3 个 K64 步的权重，混合版全部先发。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；每个 wave 独立走，到最后才汇合；Wi / W(i) = 第 i 个 K64 步的权重，dq = 指数差字（每 4 个 K64 步一个）。下图是主路径：Qwen TP2 的单槽版，每个 wave 一个 routed 槽列；其他变体 = 主路径 + 改动包（图下的折叠，按字母顺序叠加），各变体的完整流程嵌在任务划分表里它那一行下面）：

```text
常量：K = I = 320 = 5 个 K64 步；先发 3 个 K64 步；指数差字 d0 管步 0–3，d1 管步 4
      一个 WG = 1 个 token × 32 个通道（两个 N16 块），K 全长
      11 个 wave：wave s 管槽列 s（槽列 0–9 routed，槽列 10 是融合进来的 shared、按 routed 算）
序言（每个 wave）
  lane 0–11 各写一张，把本 wave 自己的一套小表写进 LDS
  读本槽列的 expert id、路由权重 | 发读本路由的 f32 mid 行（K 0–319，每 lane 5 个）
  → 等 id → 发读前 3 个 K64 步的权重：d0 W0 W1 W2
  → 发读这两个 N16 块的通道因子
  → 等 mid 行 → wave 内 |值| 最大 → scale → 量化（倒数 + 2 次修正；[极端行] 逐值除法）写进本 wave 的 LDS 段
    （每个 wave 只读自己写的，不要 b）
for i = 0 … 4（K64 步 i = K 64i … 64i+63；编译期展开）
  [1 ≤ i ≤ 2] 补发 W(i+2)：i1 W3 · i2 d1 W4
  → 从 LDS 读激活 → 等 W(i) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条）
收尾
  × 通道因子 × scale × 路由权重（屏蔽的槽选成 0）→ lane < 16 写进 LDS 的 partial 区
  → b（全程唯一一次）→ decode 交换（3.5 A：wave 0、1 各换一个 N16 块）
```

记号：`for i = 0 … 4` 循环、循环体缩进一级；`→` 必要先后；`|` 穿插、不定顺序；「等 X」用前等读 X 到达；`b` WG barrier（不等全局读）；`[条件]` 成立才做（`[1 ≤ i ≤ 2]` 只在这几次迭代做）。

改动包（点开看；`-` 是叠加前的行，`+` 是换成的行，空格开头的是上下文，`…` 是中间略去的行，`~ 「a」→「b」` 把各行里的 a 换成 b）：

<details><summary>Ⓐ Qwen TP4 常量 · Qwen TP4（#1，M1–2）：K = I = 192（160 补零到 192）= 3 个 K64 步，只有 d0；先发的 3 个就是全部、不补发；mid 行每 lane 3 个</summary>

```diff
~ 「K = I = 320 = 5 个 K64 步；先发 3 个 K64 步；指数差字 d0 管步 0–3，d1 管步 4」→「K = I = 192（160 补零到 192）= 3 个 K64 步；先发 3 个 = 全部；指数差字只有 d0（管步 0–2）」
~ 「（K 0–319，每 lane 5 个）」→「（K 0–191，每 lane 3 个；160–191 是 Gate/Up 写的 0）」
~ 「发读前 3 个 K64 步的权重：d0 W0 W1 W2」→「发读全部 3 个 K64 步的权重：d0 W0 W1 W2」
~ 「for i = 0 … 4（」→「for i = 0 … 2（」
-   [1 ≤ i ≤ 2] 补发 W(i+2)：i1 W3 · i2 d1 W4
-   → 从 LDS 读激活 → 等 W(i) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条）
+   从 LDS 读激活 → 等 W(i) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条）
```

</details>

<details><summary>Ⓑ DS 常量 · DS（#2，M1–3）：K = I = 576 = 9 个 K64 步（d0–d2），8 个 wave：wave 0–5 各管一个 routed 槽列，wave 6 / 7 管 shared 的末槽列；mid 行每 lane 9 个</summary>

```diff
~ 「K = I = 320 = 5 个 K64 步；」→「K = I = 576 = 9 个 K64 步；」
~ 「d0 管步 0–3，d1 管步 4」→「d0 管步 0–3，d1 管步 4–7，d2 管步 8」
-       11 个 wave：wave s 管槽列 s（槽列 0–9 routed，槽列 10 是融合进来的 shared、按 routed 算）
+       8 个 wave：wave s 管 routed 槽列 s（s = 0–5），wave 6 / 7 管 FP8 shared 的末槽列 6（各 16 个通道）
~ 「（K 0–319，每 lane 5 个）」→「（K 0–575，每 lane 9 个）」
~ 「for i = 0 … 4（」→「for i = 0 … 8（」
~ 「[1 ≤ i ≤ 2] 补发 W(i+2)：i1 W3 · i2 d1 W4」→「[1 ≤ i ≤ 6] 补发 W(i+2)：i1 W3 · i2 d1 W4 · i3 W5 · i4 W6 · i5 W7 · i6 d2 W8」
```

</details>

<details><summary>Ⓒ MTP 常量 · MTP（#2 的 M1–6、#3 的 M_r 1）：K = I = 576 = 9 个 K64 步（d0–d2），4 个 wave：wave 0–2 各管一个 routed 槽列，wave 3 管 shared 的末槽列；mid 行每 lane 9 个</summary>

```diff
~ 「K = I = 320 = 5 个 K64 步；」→「K = I = 576 = 9 个 K64 步；」
~ 「d0 管步 0–3，d1 管步 4」→「d0 管步 0–3，d1 管步 4–7，d2 管步 8」
-       11 个 wave：wave s 管槽列 s（槽列 0–9 routed，槽列 10 是融合进来的 shared、按 routed 算）
+       4 个 wave：wave s 管 routed 槽列 s（s = 0–2），wave 3 管 FP8 shared 的末槽列 3（32 个通道）
~ 「（K 0–319，每 lane 5 个）」→「（K 0–575，每 lane 9 个）」
~ 「for i = 0 … 4（」→「for i = 0 … 8（」
~ 「[1 ≤ i ≤ 2] 补发 W(i+2)：i1 W3 · i2 d1 W4」→「[1 ≤ i ≤ 6] 补发 W(i+2)：i1 W3 · i2 d1 W4 · i3 W5 · i4 W6 · i5 W7 · i6 d2 W8」
```

</details>

<details><summary>Ⓓ 补零的最后一步 · Qwen TP4：最后一个 K64 步（i = 2，K 128–191）的后 32 个 K 全是补零，只读、只算前 32 个 K（2 条 MFMA）</summary>

```diff
-   从 LDS 读激活 → 等 W(i) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条）
+   [i ≤ 1] 从 LDS 读激活 → 等 W(i) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条）
+   [i = 2] 从 LDS 只读前 32 个 K 的激活 → 等 W(2) → 每行只解、只算前一半（高 32 个 lane 用低 32 个 lane 的指数差字）→ 2 条 MFMA
```

</details>

<details><summary>Ⓔ 全部先发 · DS / MTP 的混合版：每个 wave 的 9 个 K64 步全部先发，循环里不补发（只先发 3 个 K64 步是它的 1.00–1.03×，单卡 op 的测量）</summary>

```diff
~ 「先发 3 个 K64 步；」→「9 个 K64 步全部先发；」
-   → 等 id → 发读前 3 个 K64 步的权重：d0 W0 W1 W2
+   → 等 id → 发读全部 9 个 K64 步的权重：d0 W0 W1 W2 W3 · d1 W4 W5 W6 W7 · d2 W8
  …
-   [1 ≤ i ≤ 6] 补发 W(i+2)：…
-   → 从 LDS 读激活 → 等 W(i) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条）
+   从 LDS 读激活 → 等 W(i) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条）
```

</details>

<details><summary>Ⓕ shared wave · DS / MTP：shared 当末槽列，由最后的 wave 算；序言全部先发 9 个 K64 步的 FP8 权重（没有指数差字），for 循环每个 K64 步每个 N16 块 2 条 MFMA、不解码，收尾同 routed wave</summary>

shared 只在 token 的末槽列是 `E` 且首个 routed id ≥ 0 时算；它的权重是 FP8，直接当 MFMA 操作数、不解码，全部先发。

```diff
+ shared wave（末槽列；一个 wave 管两个 N16 块）：小表、mid 行的读与量化同上（读 shared 那一行），其余换成
+   读末槽列的 expert id、路由权重与首个 routed id（不算 shared 时权重读 0 字节、partial 选 0）
+   → 等 id → 发读两个 N16 块全部 9 个 K64 步的 FP8 权重（每步两块各一个读，没有指数差字）→ 发读两个 N16 块的通道因子
+   for i = 0 … 8（K64 步 i；编译期展开）
+     从 LDS 读激活 → 等 W(i) → 两个 N16 块各 2 条 MFMA（FP8 权重不解码）
  收尾
```

</details>

<details><summary>Ⓖ shared 拆给两个 wave · DS：FP8 权重字节是 routed 的两倍，一个 wave 会拖住整个 WG 的求和，拆后共 8 个 wave、每个 SIMD 一样多；改的是 Ⓕ 加的行</summary>

```diff
~ 「一个 wave 管两个 N16 块」→「拆给两个 wave，各管一个 N16 块」
~ 「发读两个 N16 块全部 9 个 K64 步的 FP8 权重（每步两块各一个读，没有指数差字）→ 发读两个 N16 块的通道因子」→「发读本 wave 那个 N16 块全部 9 个 K64 步的 FP8 权重（没有指数差字）→ 发读它的通道因子」
~ 「两个 N16 块各 2 条 MFMA」→「2 条 MFMA」
```

</details>

- **关键设计**：WG 只在求和前汇合一次，每个 wave 在量化之前就把权重读发出去，`out` 也不用预清零：单槽版先发 3 个 K64 步是全部先发的 0.83–0.92×（DS M1–3，单卡 op 的测量；本层沿用这个取值，本层形状没有单独 A/B）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 一个 WG 把 token 的全部路由加完，`out` 不用预清零、也不要另外的求和 kernel；每个 wave 自带一套小表（只读自己写的）。
- 每个 wave 的块：routed wave 两条累加链各一个 16×16 MFMA 块、各 16 个通道（激活广播到 16 行，只用第 0 行，2.2）；DS 的两个 shared wave 各一个块（16 个通道），MTP 的 shared wave 两个。
- 先发多少（单卡 op 的测量，本层沿用取值，本层形状没有单独 A/B：本层 DS M1–3 走混合版、单槽版只有 Qwen）：单槽版先发 3 个 K64 步，DS M1–3 0.83–0.92×（对 9 个全部先发）；混合版全部先发（只先发 3 个是 1.00–1.03×）。
- 每个 wave 序言里最先发 `mid` 行的读，再读 expert id、发前几个 K64 步的权重与通道因子；量化是 f32 输入，修正 2 次（2.3）。
- DS 的 shared 拆给两个 wave：它的 FP8 权重字节是 routed 的两倍，一个 wave 会拖住整个 WG 的求和；拆后 wave 数是 4 的倍数，每个 SIMD 一样多。只在再加一个 wave 正好凑成 4 的倍数、且 LDS 放得下（最多 16 个 wave）时拆；MTP 不拆：拆了是 5 个 wave，慢 4–7%。
- 补零的 `I`（Qwen TP4）：最后一个 K64 步的后 32 个 K 全是补零，只算前一半（一条 MFMA 而不是两条）。
- 屏蔽的槽用 select 丢掉（不管权重与 `mid` 是什么），全屏蔽的 token 得 +0。
- LDS：每个 wave 自己的 `mid` 行、各 wave 的 partial、每 wave 一套小表；各 wave 只读自己写的，MFMA 前不用 WG barrier。

</details>

#### B. decode 槽对

- **用在哪**：#1–#3 的 ④：Qwen `M ≥ 3`、DS M4–6（含 #3；多一个 shared wave），标签 `a8w4_down_decode_pq[_mixed]_{ar,rs}`。
- **输入 → 输出**：`a8w4_row_quant_decode` 量化好的 FP8 `mq` `[M·槽列, I]` 与 `ms`、路由、Down 权重 → 本卡 f32 partial，收尾经 decode 交换写 bf16 `out`。
- **任务划分**（每个变体行下面是它各模型的完整流程，点开看；标题写在流水线主路径上叠了哪些改动包）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>Qwen TP2</td><td>#1，M ≥ 3</td><td>9（寄存器）</td><td>70 → 7</td><td>4.5 KiB</td><td>1 个 token × 16 通道，K 全长</td><td>3</td><td>1 / 1 / 1 / 0 → 7 / 7 / 7 / 6</td><td>1×1，按槽对分</td><td>一个槽对（槽 <code>2p</code>、<code>2p+1</code>）× 16 通道，6 对分两轮</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen TP2（#1，M3–6） · 主路径</summary><pre>常量：K = I = 320 = 5 个 K64 步；11 个槽 = 6 个槽对（槽对 5 = 槽 10、11，槽 11 不存在）
      一个 WG = 1 个 token × 16 个通道（一个 N16 块），K 全长；3 个 wave，wave w 第 r 轮算槽对 w + 3r，共 2 轮
      每个 wave 2 × 5 = 10 步，连续编号 t = 5r + i；先发 6 步；每轮两个指数差字（管步 0–3、步 4）
序言（每个 wave）
  把一套小表（lane 0–11 各写一张）和一行全 0 写进 LDS（各 wave 把同样的字节写到同一处，只读自己写的）
  读 2 轮 × 2 个槽的 expert id、路由权重（越界的槽改指最后一个真实槽，结果之后丢掉）
  | 发读 2 轮的 mq 行（lane &lt; 32 低槽、≥ 32 高槽）与两个槽的 ms
  → 等 id → 按轮次顺序发读前 6 步的权重（块成对：一条 16 B 读取两个槽的同一步）：d0 W0 W1 W2 W3 d1 W4 · d2 W5
  → 发读 2 轮 × 2 个槽的通道因子
  → 等 mq 行 → 写进本 wave 的 LDS 段（不要 b）
for r = 0 … 1（第 r 轮：槽对 w + 3r；编译期展开）
  for i = 0 … 4（K64 步 i，t = 5r + i；编译期展开）
    [1 ≤ t ≤ 4] 补发 W(t+5)：t1 W6 · t2 W7 · t3 W8 · t4 d3 W9
    → 从 LDS 读激活（第 m 行只在本槽对应的 K16 组放 mq，其余读全 0 行）→ 等 W(t) → 解码 → 4 条 MFMA
  → 低槽取第 0 / 8 行、高槽取第 1 / 9 行，× 各自的通道因子 × ms × 路由权重（屏蔽的选 0）→ 加进本 wave 的和
收尾
  lane 0–7 与 40–47 把第 0 / 8 行写进 LDS → b
  → wave 0：每个 wave 的列 n 与 n+8 相加 → 各 wave 相加 → decode 交换（3.5 A）</pre></details></td></tr>
<tr><td>Qwen TP4</td><td>同上</td><td>10（wave 上限）</td><td>62 → 8</td><td>2.9 KiB</td><td>同上</td><td>3</td><td>1 / 1 / 1 / 0 → 8 / 8 / 7 / 7</td><td>同上</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen TP4（#1，M3–10） · 主路径 + Ⓐ Qwen TP4 常量 + Ⓒ 补零的最后一步</summary><pre>常量：K = I = 192（160 补零到 192）= 3 个 K64 步；11 个槽 = 6 个槽对（槽对 5 = 槽 10、11，槽 11 不存在） ◀Ⓐ
      一个 WG = 1 个 token × 16 个通道（一个 N16 块），K 全长；3 个 wave，wave w 第 r 轮算槽对 w + 3r，共 2 轮
      每个 wave 2 × 3 = 6 步，连续编号 t = 3r + i；先发 6 步 = 全部；每轮一个指数差字 ◀Ⓐ
序言（每个 wave）
  把一套小表（lane 0–11 各写一张）和一行全 0 写进 LDS（各 wave 把同样的字节写到同一处，只读自己写的）
  读 2 轮 × 2 个槽的 expert id、路由权重（越界的槽改指最后一个真实槽，结果之后丢掉）
  | 发读 2 轮的 mq 行（lane &lt; 32 低槽、≥ 32 高槽）与两个槽的 ms
  → 等 id → 按轮次顺序发读全部 6 步的权重（块成对：一条 16 B 读取两个槽的同一步）：d0 W0 W1 W2 · d1 W3 W4 W5 ◀Ⓐ
  → 发读 2 轮 × 2 个槽的通道因子
  → 等 mq 行 → 写进本 wave 的 LDS 段（不要 b）
for r = 0 … 1（第 r 轮：槽对 w + 3r；编译期展开）
  for i = 0 … 2（K64 步 i，t = 3r + i；编译期展开） ◀Ⓐ
    [i ≤ 1] 从 LDS 读激活（第 m 行只在本槽对应的 K16 组放 mq，其余读全 0 行）→ 等 W(t) → 解码 → 4 条 MFMA ◀Ⓒ
    [i = 2] 从 LDS 只读前 32 个 K 的激活 → 等 W(t) → 每行只解、只算前 32 个 K（K16 组号 g 为奇数的 lane 用 lane ^ 16 的指数差字）→ 2 条 MFMA ◀Ⓒ
  → 低槽取第 0 / 8 行、高槽取第 1 / 9 行，× 各自的通道因子 × ms × 路由权重（屏蔽的选 0）→ 加进本 wave 的和
收尾
  lane 0–7 与 40–47 把第 0 / 8 行写进 LDS → b
  → wave 0：每个 wave 的列 n 与 n+8 相加 → 各 wave 相加 → decode 交换（3.5 A）</pre></details></td></tr>
<tr><td>DS 槽对 + shared wave</td><td>#2 M4–6、#3</td><td>8（wave 上限）</td><td>62 → 8</td><td>5.1 KiB</td><td>同上</td><td>4</td><td>1 → 8</td><td>同上</td><td>wave 0–2：一个槽对 × 16 通道（3 对一轮）；wave 3：shared × 16 通道</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS（#2 的 M4–6、#3 的 M_r 1） · 主路径 + Ⓑ DS 常量 + Ⓓ shared wave</summary><pre>常量：K = I = 576 = 9 个 K64 步；6 个 routed 槽 = 3 个槽对（末槽列 6 是 shared） ◀Ⓑ
      一个 WG = 1 个 token × 16 个通道（一个 N16 块），K 全长；4 个 wave：wave w（0–2）算槽对 w，wave 3 算 shared 的末槽列，只有 1 轮 ◀ⒷⒹ
      每个 wave 1 × 9 = 9 步，t = i；先发 6 步；三个指数差字（管步 0–3、4–7、8） ◀Ⓑ
序言（每个 wave）
  把一套小表（lane 0–11 各写一张）和一行全 0 写进 LDS（各 wave 把同样的字节写到同一处，只读自己写的）
  读 2 个槽的 expert id、路由权重（越界的槽改指最后一个真实槽，结果之后丢掉） ◀Ⓑ
  | 发读两个槽的 mq 行（lane &lt; 32 低槽、≥ 32 高槽）与两个槽的 ms ◀Ⓑ
  → 等 id → 发读前 6 步的权重（块成对：一条 16 B 读取两个槽的同一步）：d0 W0 W1 W2 W3 d1 W4 W5 ◀Ⓑ
  → 发读 2 个槽的通道因子 ◀Ⓑ
  → 等 mq 行 → 写进本 wave 的 LDS 段（不要 b）
for r = 0 … 0（只有 1 轮：槽对 w；编译期展开） ◀Ⓑ
  for i = 0 … 8（K64 步 i，t = i；编译期展开） ◀Ⓑ
    [1 ≤ t ≤ 3] 补发 W(t+5)：t1 W6 · t2 W7 · t3 d2 W8 ◀Ⓑ
    → 从 LDS 读激活（第 m 行只在本槽对应的 K16 组放 mq，其余读全 0 行）→ 等 W(t) → 解码 → 4 条 MFMA
  → 低槽取第 0 / 8 行、高槽取第 1 / 9 行，× 各自的通道因子 × ms × 路由权重（屏蔽的选 0）→ 加进本 wave 的和
shared wave（wave 3，末槽列 6）：小表与全 0 行同上，其余换成 ◀Ⓓ
  发读 shared 的 mq 行 → 发读全部 9 个 K64 步的 FP8 权重（本 WG 的 16 个通道）→ 发读通道因子 ◀Ⓓ
  | 读末槽列的 expert id、首个 routed id、路由权重与 ms ◀Ⓓ
  → 等 mq 行 → 写进 LDS（全 0 行之后） ◀Ⓓ
  for i = 0 … 8（K64 步 i；编译期展开） ◀Ⓓ
    从 LDS 读激活 → 等 W(i) → 2 条 MFMA（FP8 权重不解码） ◀Ⓓ
  → × 通道因子 × ms × 路由权重（不算 shared 的 token 选 0）→ lane &lt; 16 把第 0 行写进 LDS 的 partial 区 ◀Ⓓ
收尾
  lane 0–7 与 40–47 把第 0 / 8 行写进 LDS → b
  → wave 0：每个 wave 的列 n 与 n+8 相加 → 各个算槽对的 wave 相加 → 再加 shared → decode 交换（3.5 A） ◀Ⓓ</pre></details></td></tr>
</tbody>
</table>

  - grid = (`H`/16, `M`)：x 维 = N16 块数（一个 WG 管一个 token 的 16 个输出通道），y 维 = token。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M3 | (160, 3) | 480 | 6 | 1 |
  | DS M4 | (320, 4) | 1280 | 16 | 2 |

  - 算槽对的 wave 数 = min(槽对数, 3)，DS 再加一个 shared wave；槽对多时分轮；收尾 wave 0 把各 wave 的和相加。
- **数据放置**：每个 wave 把各轮的 `mq` 行与一行全 0 放进 LDS（只读自己写的）；先发 6 个 K64 步的权重，用掉一个补发一个。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；每个 wave 独立走，到最后才汇合；Wt / W(t) = 本 wave 第 t 步（两个槽的同一个 K64 步）的权重，dq = 按发出顺序编号的指数差字（每轮每 4 个 K64 步一个）。下图是主路径：Qwen TP2，3 个 wave 各管一个槽对、6 对分两轮，没有 shared；其他变体 = 主路径 + 改动包（图下的折叠，按字母顺序叠加），各变体的完整流程嵌在任务划分表里它那一行下面）：

```text
常量：K = I = 320 = 5 个 K64 步；11 个槽 = 6 个槽对（槽对 5 = 槽 10、11，槽 11 不存在）
      一个 WG = 1 个 token × 16 个通道（一个 N16 块），K 全长；3 个 wave，wave w 第 r 轮算槽对 w + 3r，共 2 轮
      每个 wave 2 × 5 = 10 步，连续编号 t = 5r + i；先发 6 步；每轮两个指数差字（管步 0–3、步 4）
序言（每个 wave）
  把一套小表（lane 0–11 各写一张）和一行全 0 写进 LDS（各 wave 把同样的字节写到同一处，只读自己写的）
  读 2 轮 × 2 个槽的 expert id、路由权重（越界的槽改指最后一个真实槽，结果之后丢掉）
  | 发读 2 轮的 mq 行（lane < 32 低槽、≥ 32 高槽）与两个槽的 ms
  → 等 id → 按轮次顺序发读前 6 步的权重（块成对：一条 16 B 读取两个槽的同一步）：d0 W0 W1 W2 W3 d1 W4 · d2 W5
  → 发读 2 轮 × 2 个槽的通道因子
  → 等 mq 行 → 写进本 wave 的 LDS 段（不要 b）
for r = 0 … 1（第 r 轮：槽对 w + 3r；编译期展开）
  for i = 0 … 4（K64 步 i，t = 5r + i；编译期展开）
    [1 ≤ t ≤ 4] 补发 W(t+5)：t1 W6 · t2 W7 · t3 W8 · t4 d3 W9
    → 从 LDS 读激活（第 m 行只在本槽对应的 K16 组放 mq，其余读全 0 行）→ 等 W(t) → 解码 → 4 条 MFMA
  → 低槽取第 0 / 8 行、高槽取第 1 / 9 行，× 各自的通道因子 × ms × 路由权重（屏蔽的选 0）→ 加进本 wave 的和
收尾
  lane 0–7 与 40–47 把第 0 / 8 行写进 LDS → b
  → wave 0：每个 wave 的列 n 与 n+8 相加 → 各 wave 相加 → decode 交换（3.5 A）
```

记号：`for r = 0 … 1` 循环、循环体缩进一级；`→` 必要先后；`|` 穿插、不定顺序；「等 X」用前等读 X 到达；`b` WG barrier（不等全局读）；`[条件]` 成立才做（`[1 ≤ t ≤ 4]` 只在这几步做）。

改动包（点开看；`-` 是叠加前的行，`+` 是换成的行，空格开头的是上下文，`…` 是中间略去的行，`~ 「a」→「b」` 把各行里的 a 换成 b）：

<details><summary>Ⓐ Qwen TP4 常量 · Qwen TP4（#1，M3–10）：K = I = 192（160 补零到 192）= 3 个 K64 步，每轮 3 步、两轮共 6 步，先发的 6 步就是全部、不补发；每轮一个指数差字</summary>

```diff
~ 「K = I = 320 = 5 个 K64 步；」→「K = I = 192（160 补零到 192）= 3 个 K64 步；」
~ 「每个 wave 2 × 5 = 10 步，连续编号 t = 5r + i；先发 6 步；每轮两个指数差字（管步 0–3、步 4）」→「每个 wave 2 × 3 = 6 步，连续编号 t = 3r + i；先发 6 步 = 全部；每轮一个指数差字」
~ 「按轮次顺序发读前 6 步的权重」→「按轮次顺序发读全部 6 步的权重」
~ 「d0 W0 W1 W2 W3 d1 W4 · d2 W5」→「d0 W0 W1 W2 · d1 W3 W4 W5」
~ 「for i = 0 … 4（K64 步 i，t = 5r + i；」→「for i = 0 … 2（K64 步 i，t = 3r + i；」
-     [1 ≤ t ≤ 4] 补发 W(t+5)：t1 W6 · t2 W7 · t3 W8 · t4 d3 W9
-     → 从 LDS 读激活（第 m 行只在本槽对应的 K16 组放 mq，其余读全 0 行）→ 等 W(t) → 解码 → 4 条 MFMA
+     从 LDS 读激活（第 m 行只在本槽对应的 K16 组放 mq，其余读全 0 行）→ 等 W(t) → 解码 → 4 条 MFMA
```

</details>

<details><summary>Ⓑ DS 常量 · DS（#2 的 M4–6、#3 的 M_r 1）：K = I = 576 = 9 个 K64 步；6 个 routed 槽 = 3 个槽对，3 个 wave 各一对、只有 1 轮（9 步）；先发 6 步，t = 1 … 3 补发</summary>

```diff
~ 「K = I = 320 = 5 个 K64 步；11 个槽 = 6 个槽对（槽对 5 = 槽 10、11，槽 11 不存在）」→「K = I = 576 = 9 个 K64 步；6 个 routed 槽 = 3 个槽对（末槽列 6 是 shared）」
~ 「3 个 wave，wave w 第 r 轮算槽对 w + 3r，共 2 轮」→「3 个 wave，wave w 算槽对 w，只有 1 轮」
~ 「每个 wave 2 × 5 = 10 步，连续编号 t = 5r + i；先发 6 步；每轮两个指数差字（管步 0–3、步 4）」→「每个 wave 1 × 9 = 9 步，t = i；先发 6 步；三个指数差字（管步 0–3、4–7、8）」
~ 「读 2 轮 × 2 个槽的」→「读 2 个槽的」
~ 「发读 2 轮的 mq 行」→「发读两个槽的 mq 行」
~ 「按轮次顺序发读前 6 步的权重」→「发读前 6 步的权重」
~ 「d0 W0 W1 W2 W3 d1 W4 · d2 W5」→「d0 W0 W1 W2 W3 d1 W4 W5」
~ 「for r = 0 … 1（第 r 轮：槽对 w + 3r；」→「for r = 0 … 0（只有 1 轮：槽对 w；」
~ 「for i = 0 … 4（K64 步 i，t = 5r + i；」→「for i = 0 … 8（K64 步 i，t = i；」
-     [1 ≤ t ≤ 4] 补发 W(t+5)：t1 W6 · t2 W7 · t3 W8 · t4 d3 W9
+     [1 ≤ t ≤ 3] 补发 W(t+5)：t1 W6 · t2 W7 · t3 d2 W8
```

</details>

<details><summary>Ⓒ 补零的最后一步 · Qwen TP4：每轮最后一个 K64 步（i = 2，K 128–191）的后 32 个 K 全是补零，只读、只算前 32 个 K（2 条 MFMA）</summary>

```diff
-     从 LDS 读激活（第 m 行只在本槽对应的 K16 组放 mq，其余读全 0 行）→ 等 W(t) → 解码 → 4 条 MFMA
+     [i ≤ 1] 从 LDS 读激活（第 m 行只在本槽对应的 K16 组放 mq，其余读全 0 行）→ 等 W(t) → 解码 → 4 条 MFMA
+     [i = 2] 从 LDS 只读前 32 个 K 的激活 → 等 W(t) → 每行只解、只算前 32 个 K（K16 组号 g 为奇数的 lane 用 lane ^ 16 的指数差字）→ 2 条 MFMA
```

</details>

<details><summary>Ⓓ shared wave · DS（#2 的 M4–6、#3）：第 4 个 wave（wave 3）算末槽列的 shared；序言发读 shared 的 mq 行与全部 9 个 K64 步的 FP8 权重、mq 写进 LDS，for 循环每步 2 条 MFMA（FP8 直接当操作数、不解码），× 通道因子 × ms × 路由权重写进 LDS 的 partial 区，收尾各槽对 wave 相加后再加 shared</summary>

下面的 W(i) 指 shared 第 i 个 K64 步的 FP8 权重。

```diff
+ shared wave（wave 3，末槽列 6）：小表与全 0 行同上，其余换成
+   发读 shared 的 mq 行 → 发读全部 9 个 K64 步的 FP8 权重（本 WG 的 16 个通道）→ 发读通道因子
+   | 读末槽列的 expert id、首个 routed id、路由权重与 ms
+   → 等 mq 行 → 写进 LDS（全 0 行之后）
+   for i = 0 … 8（K64 步 i；编译期展开）
+     从 LDS 读激活 → 等 W(i) → 2 条 MFMA（FP8 权重不解码）
+   → × 通道因子 × ms × 路由权重（不算 shared 的 token 选 0）→ lane < 16 把第 0 行写进 LDS 的 partial 区
  收尾
~ 「3 个 wave，wave w 算槽对 w」→「4 个 wave：wave w（0–2）算槽对 w，wave 3 算 shared 的末槽列」
~ 「→ 各 wave 相加 →」→「→ 各个算槽对的 wave 相加 → 再加 shared →」
```

</details>

- **关键设计**：一条 16 B 读同时取两个槽同一步的权重；先行量化多一个小 kernel，M ≥ 3 才摊得开：Qwen TP2 M3 槽对是单槽的 0.98×。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- LDS 里还有小表（各 wave 把同样的字节写到同一处）和一行全 0：屏蔽位置的激活读那一行。
- 每个 wave 的块：两条累加链各一个 16×16 MFMA 块、各 8 个通道，低槽取第 0 / 8 行、高槽取第 1 / 9 行（2.2 块成对）；shared wave 一个块（16 个通道）。
- 算槽对的 3 个 wave：2 个或 4 个都会慢到 1.07×。
- 先发 6 个 K64 步：DS M16 0.94×（对全部先发；单卡 op 的测量，本层沿用取值，本层形状没有单独 A/B：本层 DS decode 只到 M6）；按轮次顺序发，用掉一个补发一个；序言里各轮 `mq` 行的读最先发，写进 LDS 不要 barrier。
- 除不尽多出来的位置、`TOPK` 为奇数时空着的高槽，都改指最后一个真实的槽、结果用 select 丢掉：空闲的 wave 白算一遍，换所有 wave 控制流相同。
- 分轮：每个 wave 走 ⌈槽对数 / n⌉ 轮，第 `r` 轮 wave `w` 算第 `w + r·n` 对。
- 槽对怎么从一条 MFMA 里取出两个槽的结果见 2.2「块成对」。
- 先行量化的 kernel 几乎全是固定开销（3.3），所以单槽 → 槽对的交点在 M3（1.4）。

</details>

#### C. stream

- **用在哪**：stream 档 #4–#8 的 ④，标签 `a8w4_down_stream_bmB`；#9、#10 的流式 `Down_tp` 用同一个计算体（[3.5 D](#d-求和藏进-down-的-n-段)）。
- **输入 → 输出**：FP8 `mq` `[M·TOPK, I]`、`ms`、排序行、Down 权重 → Qwen：原子加进 bf16 `out` `[M, H]`（前端已清零）；DS / MTP：按排序行写 bf16 `routes`。
- **任务划分**（每个变体行下面是它各模型的完整流程，点开看；标题写在流水线主路径上叠了哪些改动包）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>BM 16，单 wave</td><td>#4–#8 的 BM 16</td><td>Qwen 20 / DS、MTP 16（寄存器）</td><td>88 → 5 / 116 → 4</td><td>1.1 KiB</td><td>16 行 × 256 通道（8 对 N16 块，逐对算），K 走完</td><td>1</td><td>1 → Qwen 5 / DS、MTP 4</td><td>1×1</td><td>整个 WG tile：16 行 × 256 通道（8 对，逐对算）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen TP2（#4，M7–409） · 主路径 + Ⓐ Qwen TP2 常量 + Ⓓ 不共享（BM 16） + Ⓔ 原子加 + Ⓛ 每个 wave 8 对</summary><pre>常量：K = I = 320 = 5 个 K64 步；每对的指数差字 2 个（d0 管 K64 步 0–3、d1 管 4），1 个读：d0 d1 一读 ◀Ⓐ
      一个 WG = 1 个 M 块（BM 16 = 1 个 M16 块）× 256 通道；1 个 wave 管 256 通道 = 16 个 N16 块 = 8 对；权重提前 1 对 ◀ⒹⓁ
序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各 M16 块排序行号）→ 等 → 有效 M16 块数 S（S = 0 跳过计算）
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等）
  → 发读本 wave 的通道因子 → 发读第 0 对的权重 W(0, 0) … W(0, 4)，再发第 0 对的指数差字 ◀Ⓐ
  → 等通道因子 → 写进本 wave 的 LDS 区
  → 各 wave 自己发读本 M 块 16 行的 mq（每 lane 每个 K64 步 16 B；不经 LDS，没有 b）进寄存器、常驻 ◀Ⓓ
  → 跨 lane 置换算出每行在 out 里的偏移与行 scale；记下每个 M16 块是否全有效 ◀Ⓔ
  → 等第 0 对的指数差字 → 跨 16 lane 交换
for u = 0 … 7（第 u 对 = 本 wave 的 N16 块 2u、2u+1；编译期展开，每对一个调度区） ◀Ⓛ
  [u ≤ 6] 发读第 u+1 对的指数差字 ◀Ⓛ
  → [u ≤ 6] 等第 u+1 对的指数差字 → 跨 16 lane 交换（提前一对） ◀Ⓛ
  for k = 0 … 4（K64 步 k = K 64k … 64k+63；编译期展开） ◀Ⓐ
    用寄存器里的 A(k) | 等 W(u, k) → 查小表解码 → 4·S 条 MFMA（2 × S 个 16×16 输出块 × 2 个 K32） ◀Ⓓ
    | [u ≤ 6] 发读 W(u+1, k) ◀Ⓛ
  → 收尾第 u 对：从 LDS 读本 lane 两个相邻通道的通道因子 → × 通道因子 × 行 scale → 拼成 bf16×2 → 原子加进 out（M16 块全有效时直接加，否则逐行判断） ◀Ⓔ
  → 调度屏障：下一对的指令不挪到这之前；写出在后台完成</pre></details><details><summary>完整流程 · Qwen TP4（#4、#5，M11–384） · 主路径 + Ⓑ Qwen TP4 常量 + Ⓓ 不共享（BM 16） + Ⓔ 原子加 + Ⓗ 补零的最后一步 + Ⓛ 每个 wave 8 对</summary><pre>常量：K = I = 192 = 3 个 K64 步（I 160 补零到 192）；每对的指数差字 1 个（d0 管 K64 步 0–2），1 个读 ◀Ⓑ
      一个 WG = 1 个 M 块（BM 16 = 1 个 M16 块）× 256 通道；1 个 wave 管 256 通道 = 16 个 N16 块 = 8 对；权重提前 1 对 ◀ⒹⓁ
序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各 M16 块排序行号）→ 等 → 有效 M16 块数 S（S = 0 跳过计算）
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等）
  → 发读本 wave 的通道因子 → 发读第 0 对的权重 W(0, 0) … W(0, 2)，再发第 0 对的指数差字 ◀Ⓑ
  → 等通道因子 → 写进本 wave 的 LDS 区
  → 各 wave 自己发读本 M 块 16 行的 mq（每 lane 每个 K64 步 16 B；不经 LDS，没有 b）进寄存器、常驻（最后一个 K64 步只取前 32 个 K：每 lane 8 B） ◀ⒹⒽ
  → 跨 lane 置换算出每行在 out 里的偏移与行 scale；记下每个 M16 块是否全有效 ◀Ⓔ
  → 等第 0 对的指数差字 → 跨 32 lane 换出最后一步用的那份（一个字就装下一行半边的全部 K，不用 16 lane 交换） ◀Ⓗ
for u = 0 … 7（第 u 对 = 本 wave 的 N16 块 2u、2u+1；编译期展开，每对一个调度区） ◀Ⓛ
  [u ≤ 6] 发读第 u+1 对的指数差字 ◀Ⓛ
  → [u ≤ 6] 等第 u+1 对的指数差字 → 跨 32 lane 换出最后一步用的那份（提前一对） ◀ⒽⓁ
  for k = 0 … 2（K64 步 k = K 64k … 64k+63；编译期展开） ◀Ⓑ
    [k ≤ 1] 用寄存器里的 A(k) | 等 W(u, k) → 查小表解码 → 4·S 条 MFMA（2 × S 个 16×16 输出块 × 2 个 K32） ◀ⒹⒽ
    [k = 2] 用寄存器里 A(2) 的前 32 个 K | 等 W(u, 2) → 只解前 32 个 K → 2·S 条 MFMA（2 × S 个 16×16 输出块 × 1 个 K32） ◀Ⓗ
    | [u ≤ 6] 发读 W(u+1, k) ◀Ⓛ
  → 收尾第 u 对：从 LDS 读本 lane 两个相邻通道的通道因子 → × 通道因子 × 行 scale → 拼成 bf16×2 → 原子加进 out（M16 块全有效时直接加，否则逐行判断） ◀Ⓔ
  → 调度屏障：下一对的指令不挪到这之前；写出在后台完成</pre></details><details><summary>完整流程 · DS / MTP（#6–#8 的 BM 16） · 主路径 + Ⓓ 不共享（BM 16） + Ⓖ 交换推到本对 MFMA 之后 + Ⓛ 每个 wave 8 对</summary><pre>常量：K = I = 576 = 9 个 K64 步；每对的指数差字 3 个（d0 管 K64 步 0–3、d1 管 4–7、d2 管 8），分 2 个读：d0 d1 一读、d2 一读
      一个 WG = 1 个 M 块（BM 16 = 1 个 M16 块）× 256 通道；1 个 wave 管 256 通道 = 16 个 N16 块 = 8 对；权重提前 1 对 ◀ⒹⓁ
序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各 M16 块排序行号）→ 等 → 有效 M16 块数 S（S = 0 跳过计算）
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等）
  → 发读本 wave 的通道因子 → 发读第 0 对的权重 W(0, 0) … W(0, 8)，再发第 0 对的指数差字
  → 等通道因子 → 写进本 wave 的 LDS 区
  → 各 wave 自己发读本 M 块 16 行的 mq（每 lane 每个 K64 步 16 B；不经 LDS，没有 b）进寄存器、常驻 ◀Ⓓ
  → 等第 0 对的指数差字 → 跨 16 lane 交换
for u = 0 … 7（第 u 对 = 本 wave 的 N16 块 2u、2u+1；编译期展开，每对一个调度区） ◀Ⓛ
  [u ≤ 6] 发读第 u+1 对的指数差字 ◀Ⓛ
  for k = 0 … 8（K64 步 k = K 64k … 64k+63；编译期展开）
    用寄存器里的 A(k) | 等 W(u, k) → 查小表解码 → 4·S 条 MFMA（2 × S 个 16×16 输出块 × 2 个 K32） ◀Ⓓ
    | [u ≤ 6] 发读 W(u+1, k) ◀Ⓛ
  → [u ≤ 6] 等第 u+1 对的指数差字 → 跨 16 lane 交换（推到本对 MFMA 之后：K 576 换来的 6 个字不跨 MFMA 占寄存器） ◀ⒼⓁ
  → 收尾第 u 对：从 LDS 读这两个 N16 块的通道因子 → × 通道因子 × 行 scale → bf16 → 按排序行写 routes（填充行不写）
  → 调度屏障：下一对的指令不挪到这之前；写出在后台完成</pre></details></td></tr>
<tr><td>BM 32</td><td>#6、#8 的 DS / MTP BM 32</td><td>3（LDS）</td><td>118 → 4</td><td>20.6 KiB</td><td>32 行 × 512 通道（每个 wave 4 对 N16 块，逐对算），K 走完</td><td>4</td><td>1 → 3</td><td>1×4</td><td>32 行 × 128 通道（4 对，逐对算）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS / MTP（#6、#8） · 主路径</summary><pre>常量：K = I = 576 = 9 个 K64 步；每对的指数差字 3 个（d0 管 K64 步 0–3、d1 管 4–7、d2 管 8），分 2 个读：d0 d1 一读、d2 一读
      一个 WG = 1 个 M 块（BM 32 = 2 个 M16 块）× 512 通道；4 个 wave 各管 128 通道 = 8 个 N16 块 = 4 对；权重提前 1 对
序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各 M16 块排序行号）→ 等 → 有效 M16 块数 S（S = 0 跳过计算）
  → 跨 lane 置换取每行的路由号 → 全 WG 分工发读 S·16 行 mq（每行 576 B = 36 个 16 B 读；排在权重读之前）
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等）
  → 发读本 wave 的通道因子 → 发读第 0 对的权重 W(0, 0) … W(0, 8)，再发第 0 对的指数差字
  → 等通道因子 → 写进本 wave 的 LDS 区
  → 等 mq → 写进 LDS → b（激活留在 LDS，每步现读）
  → 等第 0 对的指数差字 → 跨 16 lane 交换
for u = 0 … 3（第 u 对 = 本 wave 的 N16 块 2u、2u+1；编译期展开，每对一个调度区）
  [u ≤ 2] 发读第 u+1 对的指数差字
  → [u ≤ 2] 等第 u+1 对的指数差字 → 跨 16 lane 交换（提前一对）
  for k = 0 … 8（K64 步 k = K 64k … 64k+63；编译期展开）
    从 LDS 读 A(k) | 等 W(u, k) → 查小表解码 → 4·S 条 MFMA（2 × S 个 16×16 输出块 × 2 个 K32）
    | [u ≤ 2] 发读 W(u+1, k)
  → 收尾第 u 对：从 LDS 读这两个 N16 块的通道因子 → × 通道因子 × 行 scale → bf16 → 按排序行写 routes（填充行不写）
  → 调度屏障：下一对的指令不挪到这之前；写出在后台完成</pre></details></td></tr>
<tr><td>BM 64，<code>I</code> ≥ 512</td><td>#8 的 MTP</td><td>1（寄存器与 LDS）</td><td>184 → 2</td><td>39.1 KiB</td><td>64 行 × 512 通道（每个 wave 2 对 N16 块，逐对算），K 走完</td><td>8</td><td>2 → 2</td><td>1×8</td><td>64 行 × 64 通道（2 对，逐对算）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · MTP（#8，M_r 299–341） · 主路径 + Ⓜ 每个 wave 2 对</summary><pre>常量：K = I = 576 = 9 个 K64 步；每对的指数差字 3 个（d0 管 K64 步 0–3、d1 管 4–7、d2 管 8），分 2 个读：d0 d1 一读、d2 一读
      一个 WG = 1 个 M 块（BM 64 = 4 个 M16 块）× 512 通道；8 个 wave 各管 64 通道 = 4 个 N16 块 = 2 对；权重提前 1 对 ◀Ⓜ
序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各 M16 块排序行号）→ 等 → 有效 M16 块数 S（S = 0 跳过计算）
  → 跨 lane 置换取每行的路由号 → 全 WG 分工发读 S·16 行 mq（每行 576 B = 36 个 16 B 读；排在权重读之前）
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等）
  → 发读本 wave 的通道因子 → 发读第 0 对的权重 W(0, 0) … W(0, 8)，再发第 0 对的指数差字
  → 等通道因子 → 写进本 wave 的 LDS 区
  → 等 mq → 写进 LDS → b（激活留在 LDS，每步现读）
  → 等第 0 对的指数差字 → 跨 16 lane 交换
for u = 0 … 1（第 u 对 = 本 wave 的 N16 块 2u、2u+1；编译期展开，每对一个调度区） ◀Ⓜ
  [u = 0] 发读第 u+1 对的指数差字 ◀Ⓜ
  → [u = 0] 等第 u+1 对的指数差字 → 跨 16 lane 交换（提前一对） ◀Ⓜ
  for k = 0 … 8（K64 步 k = K 64k … 64k+63；编译期展开）
    从 LDS 读 A(k) | 等 W(u, k) → 查小表解码 → 4·S 条 MFMA（2 × S 个 16×16 输出块 × 2 个 K32）
    | [u = 0] 发读 W(u+1, k) ◀Ⓜ
  → 收尾第 u 对：从 LDS 读这两个 N16 块的通道因子 → × 通道因子 × 行 scale → bf16 → 按排序行写 routes（填充行不写）
  → 调度屏障：下一对的指令不挪到这之前；写出在后台完成</pre></details></td></tr>
<tr><td><code>Down_tp</code> BM 16</td><td>#9 Qwen</td><td>5（寄存器）</td><td>87–91 → 5</td><td>4.1 KiB</td><td>16 行 × 512 通道（每个 wave 4 对 N16 块，逐对算），K 走完</td><td>4</td><td>1 → 5</td><td>1×4</td><td>16 行 × 128 通道（4 对，逐对算；各 wave 自己读激活）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen TP2（M410–559） · 主路径 + Ⓐ Qwen TP2 常量 + Ⓓ 不共享（BM 16） + Ⓔ 原子加 + Ⓙ Down_tp 的计算 WG</summary><pre>常量：K = I = 320 = 5 个 K64 步；每对的指数差字 2 个（d0 管 K64 步 0–3、d1 管 4），1 个读：d0 d1 一读 ◀Ⓐ
      一个 WG = 1 个 M 块（BM 16 = 1 个 M16 块）× 512 通道；4 个 wave 各管 128 通道 = 8 个 N16 块 = 4 对；权重提前 1 对 ◀Ⓓ
序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各 M16 块排序行号）→ 等 → 有效 M16 块数 S（S = 0 跳过计算；非计算 WG 的 S 也记 0） ◀Ⓙ
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等）
  → 发读本 wave 的通道因子 → 发读第 0 对的权重 W(0, 0) … W(0, 4)，再发第 0 对的指数差字 ◀Ⓐ
  → 等通道因子 → 写进本 wave 的 LDS 区
  → 各 wave 自己发读本 M 块 16 行的 mq（每 lane 每个 K64 步 16 B；不经 LDS，没有 b）进寄存器、常驻 ◀Ⓓ
  → 跨 lane 置换算出每行在 out 里的偏移与行 scale；记下每个 M16 块是否全有效 ◀Ⓔ
  → 等第 0 对的指数差字 → 跨 16 lane 交换
for u = 0 … 3（第 u 对 = 本 wave 的 N16 块 2u、2u+1；编译期展开，每对一个调度区）
  [u ≤ 2] 发读第 u+1 对的指数差字
  → [u ≤ 2] 等第 u+1 对的指数差字 → 跨 16 lane 交换（提前一对）
  for k = 0 … 4（K64 步 k = K 64k … 64k+63；编译期展开） ◀Ⓐ
    用寄存器里的 A(k) | 等 W(u, k) → 查小表解码 → 4·S 条 MFMA（2 × S 个 16×16 输出块 × 2 个 K32） ◀Ⓓ
    | [u ≤ 2] 发读 W(u+1, k)
  → 收尾第 u 对：从 LDS 读本 lane 两个相邻通道的通道因子 → × 通道因子 × 行 scale → 拼成 bf16×2 → 原子加进 out（M16 块全有效时直接加，否则逐行判断） ◀Ⓔ
  → 调度屏障：下一对的指令不挪到这之前；写出在后台完成
收尾 ◀Ⓙ
  等写落地 → b → 线程 0 给本 N 段的完成计数 +1（求和 WG 等它，见 3.5 D） ◀Ⓙ</pre></details><details><summary>完整流程 · Qwen TP4（M385–559） · 主路径 + Ⓑ Qwen TP4 常量 + Ⓓ 不共享（BM 16） + Ⓔ 原子加 + Ⓗ 补零的最后一步 + Ⓙ Down_tp 的计算 WG</summary><pre>常量：K = I = 192 = 3 个 K64 步（I 160 补零到 192）；每对的指数差字 1 个（d0 管 K64 步 0–2），1 个读 ◀Ⓑ
      一个 WG = 1 个 M 块（BM 16 = 1 个 M16 块）× 512 通道；4 个 wave 各管 128 通道 = 8 个 N16 块 = 4 对；权重提前 1 对 ◀Ⓓ
序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各 M16 块排序行号）→ 等 → 有效 M16 块数 S（S = 0 跳过计算；非计算 WG 的 S 也记 0） ◀Ⓙ
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等）
  → 发读本 wave 的通道因子 → 发读第 0 对的权重 W(0, 0) … W(0, 2)，再发第 0 对的指数差字 ◀Ⓑ
  → 等通道因子 → 写进本 wave 的 LDS 区
  → 各 wave 自己发读本 M 块 16 行的 mq（每 lane 每个 K64 步 16 B；不经 LDS，没有 b）进寄存器、常驻（最后一个 K64 步只取前 32 个 K：每 lane 8 B） ◀ⒹⒽ
  → 跨 lane 置换算出每行在 out 里的偏移与行 scale；记下每个 M16 块是否全有效 ◀Ⓔ
  → 等第 0 对的指数差字 → 跨 32 lane 换出最后一步用的那份（一个字就装下一行半边的全部 K，不用 16 lane 交换） ◀Ⓗ
for u = 0 … 3（第 u 对 = 本 wave 的 N16 块 2u、2u+1；编译期展开，每对一个调度区）
  [u ≤ 2] 发读第 u+1 对的指数差字
  → [u ≤ 2] 等第 u+1 对的指数差字 → 跨 32 lane 换出最后一步用的那份（提前一对） ◀Ⓗ
  for k = 0 … 2（K64 步 k = K 64k … 64k+63；编译期展开） ◀Ⓑ
    [k ≤ 1] 用寄存器里的 A(k) | 等 W(u, k) → 查小表解码 → 4·S 条 MFMA（2 × S 个 16×16 输出块 × 2 个 K32） ◀ⒹⒽ
    [k = 2] 用寄存器里 A(2) 的前 32 个 K | 等 W(u, 2) → 只解前 32 个 K → 2·S 条 MFMA（2 × S 个 16×16 输出块 × 1 个 K32） ◀Ⓗ
    | [u ≤ 2] 发读 W(u+1, k)
  → 收尾第 u 对：从 LDS 读本 lane 两个相邻通道的通道因子 → × 通道因子 × 行 scale → 拼成 bf16×2 → 原子加进 out（M16 块全有效时直接加，否则逐行判断） ◀Ⓔ
  → 调度屏障：下一对的指令不挪到这之前；写出在后台完成
收尾 ◀Ⓙ
  等写落地 → b → 线程 0 给本 N 段的完成计数 +1（求和 WG 等它，见 3.5 D） ◀Ⓙ</pre></details></td></tr>
<tr><td><code>Down_tp</code> BM 32</td><td>#9 Qwen TP4 / TP2；#10 DS / MTP</td><td>4（寄存器）/ 4（寄存器与 LDS）/ 3（寄存器与 LDS）/ 3（LDS）</td><td>104 / 112 / 161 / 119 → 4 / 4 / 3 / 4</td><td>8.6 / 12.6 / 20.6 / 20.6 KiB</td><td>32 行 × 512 通道（每个 wave 4 对 N16 块，逐对算），K 走完</td><td>4</td><td>1 → 4 / 4 / 3 / 3</td><td>1×4</td><td>32 行 × 128 通道（4 对，逐对算）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen TP2（M560–1305） · 主路径 + Ⓐ Qwen TP2 常量 + Ⓔ 原子加 + Ⓙ Down_tp 的计算 WG</summary><pre>常量：K = I = 320 = 5 个 K64 步；每对的指数差字 2 个（d0 管 K64 步 0–3、d1 管 4），1 个读：d0 d1 一读 ◀Ⓐ
      一个 WG = 1 个 M 块（BM 32 = 2 个 M16 块）× 512 通道；4 个 wave 各管 128 通道 = 8 个 N16 块 = 4 对；权重提前 1 对
序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各 M16 块排序行号）→ 等 → 有效 M16 块数 S（S = 0 跳过计算；非计算 WG 的 S 也记 0） ◀Ⓙ
  → 跨 lane 置换取每行的路由号 → 全 WG 分工发读 S·16 行 mq（每行 320 B = 20 个 16 B 读；排在权重读之前） ◀Ⓐ
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等）
  → 发读本 wave 的通道因子 → 发读第 0 对的权重 W(0, 0) … W(0, 4)，再发第 0 对的指数差字 ◀Ⓐ
  → 等通道因子 → 写进本 wave 的 LDS 区
  → 等 mq → 写进 LDS → b（激活留在 LDS，每步现读）
  → 跨 lane 置换算出每行在 out 里的偏移与行 scale；记下每个 M16 块是否全有效 ◀Ⓔ
  → 等第 0 对的指数差字 → 跨 16 lane 交换
for u = 0 … 3（第 u 对 = 本 wave 的 N16 块 2u、2u+1；编译期展开，每对一个调度区）
  [u ≤ 2] 发读第 u+1 对的指数差字
  → [u ≤ 2] 等第 u+1 对的指数差字 → 跨 16 lane 交换（提前一对）
  for k = 0 … 4（K64 步 k = K 64k … 64k+63；编译期展开） ◀Ⓐ
    从 LDS 读 A(k) | 等 W(u, k) → 查小表解码 → 4·S 条 MFMA（2 × S 个 16×16 输出块 × 2 个 K32）
    | [u ≤ 2] 发读 W(u+1, k)
  → 收尾第 u 对：从 LDS 读本 lane 两个相邻通道的通道因子 → × 通道因子 × 行 scale → 拼成 bf16×2 → 原子加进 out（M16 块全有效时直接加，否则逐行判断） ◀Ⓔ
  → 调度屏障：下一对的指令不挪到这之前；写出在后台完成
收尾 ◀Ⓙ
  等写落地 → b → 线程 0 给本 N 段的完成计数 +1（求和 WG 等它，见 3.5 D） ◀Ⓙ</pre></details><details><summary>完整流程 · Qwen TP4（M560–1305） · 主路径 + Ⓑ Qwen TP4 常量 + Ⓒ 激活常驻寄存器 + Ⓔ 原子加 + Ⓗ 补零的最后一步 + Ⓙ Down_tp 的计算 WG</summary><pre>常量：K = I = 192 = 3 个 K64 步（I 160 补零到 192）；每对的指数差字 1 个（d0 管 K64 步 0–2），1 个读 ◀Ⓑ
      一个 WG = 1 个 M 块（BM 32 = 2 个 M16 块）× 512 通道；4 个 wave 各管 128 通道 = 8 个 N16 块 = 4 对；权重提前 1 对
序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各 M16 块排序行号）→ 等 → 有效 M16 块数 S（S = 0 跳过计算；非计算 WG 的 S 也记 0） ◀Ⓙ
  → 跨 lane 置换取每行的路由号 → 全 WG 分工发读 S·16 行 mq（每行只读前 160 B = 10 个 16 B 读；排在权重读之前） ◀Ⓑ
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等）
  → 发读本 wave 的通道因子 → 发读第 0 对的权重 W(0, 0) … W(0, 2)，再发第 0 对的指数差字 ◀Ⓑ
  → 等通道因子 → 写进本 wave 的 LDS 区
  → 等 mq → 写进 LDS → b → 各 wave 把本 M 块的激活全部从 LDS 读进寄存器、常驻（最后一个 K64 步只取前 32 个 K：每 lane 8 B） ◀ⒸⒽ
  → 跨 lane 置换算出每行在 out 里的偏移与行 scale；记下每个 M16 块是否全有效 ◀Ⓔ
  → 等第 0 对的指数差字 → 跨 32 lane 换出最后一步用的那份（一个字就装下一行半边的全部 K，不用 16 lane 交换） ◀Ⓗ
for u = 0 … 3（第 u 对 = 本 wave 的 N16 块 2u、2u+1；编译期展开，每对一个调度区）
  [u ≤ 2] 发读第 u+1 对的指数差字
  → [u ≤ 2] 等第 u+1 对的指数差字 → 跨 32 lane 换出最后一步用的那份（提前一对） ◀Ⓗ
  for k = 0 … 2（K64 步 k = K 64k … 64k+63；编译期展开） ◀Ⓑ
    [k ≤ 1] 用寄存器里的 A(k) | 等 W(u, k) → 查小表解码 → 4·S 条 MFMA（2 × S 个 16×16 输出块 × 2 个 K32） ◀ⒸⒽ
    [k = 2] 用寄存器里 A(2) 的前 32 个 K | 等 W(u, 2) → 只解前 32 个 K → 2·S 条 MFMA（2 × S 个 16×16 输出块 × 1 个 K32） ◀Ⓗ
    | [u ≤ 2] 发读 W(u+1, k)
  → 收尾第 u 对：从 LDS 读本 lane 两个相邻通道的通道因子 → × 通道因子 × 行 scale → 拼成 bf16×2 → 原子加进 out（M16 块全有效时直接加，否则逐行判断） ◀Ⓔ
  → 调度屏障：下一对的指令不挪到这之前；写出在后台完成
收尾 ◀Ⓙ
  等写落地 → b → 线程 0 给本 N 段的完成计数 +1（求和 WG 等它，见 3.5 D） ◀Ⓙ</pre></details><details><summary>完整流程 · DS / MTP（#10，DS M1025–1536、MTP M1025–1194） · 主路径 + Ⓙ Down_tp 的计算 WG + Ⓚ 写 routes 时写穿</summary><pre>常量：K = I = 576 = 9 个 K64 步；每对的指数差字 3 个（d0 管 K64 步 0–3、d1 管 4–7、d2 管 8），分 2 个读：d0 d1 一读、d2 一读
      一个 WG = 1 个 M 块（BM 32 = 2 个 M16 块）× 512 通道；4 个 wave 各管 128 通道 = 8 个 N16 块 = 4 对；权重提前 1 对
序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各 M16 块排序行号）→ 等 → 有效 M16 块数 S（S = 0 跳过计算；非计算 WG 的 S 也记 0） ◀Ⓙ
  → 跨 lane 置换取每行的路由号 → 全 WG 分工发读 S·16 行 mq（每行 576 B = 36 个 16 B 读；排在权重读之前）
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等）
  → 发读本 wave 的通道因子 → 发读第 0 对的权重 W(0, 0) … W(0, 8)，再发第 0 对的指数差字
  → 等通道因子 → 写进本 wave 的 LDS 区
  → 等 mq → 写进 LDS → b（激活留在 LDS，每步现读）
  → 等第 0 对的指数差字 → 跨 16 lane 交换
for u = 0 … 3（第 u 对 = 本 wave 的 N16 块 2u、2u+1；编译期展开，每对一个调度区）
  [u ≤ 2] 发读第 u+1 对的指数差字
  → [u ≤ 2] 等第 u+1 对的指数差字 → 跨 16 lane 交换（提前一对）
  for k = 0 … 8（K64 步 k = K 64k … 64k+63；编译期展开）
    从 LDS 读 A(k) | 等 W(u, k) → 查小表解码 → 4·S 条 MFMA（2 × S 个 16×16 输出块 × 2 个 K32）
    | [u ≤ 2] 发读 W(u+1, k)
  → 收尾第 u 对：从 LDS 读这两个 N16 块的通道因子 → × 通道因子 × 行 scale → bf16 → 按排序行写 routes，写穿（填充行不写） ◀Ⓚ
  → 调度屏障：下一对的指令不挪到这之前；写出在后台完成
收尾 ◀Ⓙ
  等写落地 → b → 线程 0 给本 N 段的完成计数 +1（求和 WG 等它，见 3.5 D） ◀Ⓙ</pre></details></td></tr>
<tr><td><code>Down_tp</code> BM 64</td><td>#9 Qwen TP2 / TP4；#10 MTP</td><td>3（寄存器与 LDS）/ 2（寄存器）/ 1（寄存器与 LDS）</td><td>156 / 187 / 341 → 3 / 2 / 1</td><td>18.4 / 15.1 / 39.1 KiB</td><td>64 行 × 512 通道（每个 wave 4 对 N16 块，逐对算），K 走完</td><td>4</td><td>1 → 3 / 2 / 1</td><td>1×4</td><td>64 行 × 128 通道（4 对，逐对算）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen TP2（M1306–2052） · 主路径 + Ⓐ Qwen TP2 常量 + Ⓔ 原子加 + Ⓕ 拆分布局 + Ⓘ 权重提前 2 对 + Ⓙ Down_tp 的计算 WG</summary><pre>常量：K = I = 320 = 5 个 K64 步；每对的指数差字 2 个（d0 管 K64 步 0–3、d1 管 4），1 个读：d0 d1 一读 ◀Ⓐ
      一个 WG = 1 个 M 块（BM 64 = 4 个 M16 块）× 512 通道；4 个 wave 各管 128 通道 = 8 个 N16 块 = 4 对；权重提前 2 对 ◀Ⓘ
序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各 M16 块排序行号）→ 等 → 有效 M16 块数 S（S = 0 跳过计算；非计算 WG 的 S 也记 0） ◀Ⓙ
  → 跨 lane 置换取每行的路由号 → 全 WG 分工发读前 3 个 M16 块（S &lt; 4 时前 S 个）的 mq（每行 320 B = 20 个 16 B 读；排在权重读之前） ◀Ⓕ
  → [S = 4] 第 4 个 M16 块：各 lane 直接发读自己那行的 mq 进寄存器、常驻（每 lane 每个 K64 步 16 B） ◀Ⓕ
  → 发读每行的 ms、排序权重 → 等 → 每行在 out 里的偏移与行 scale 写进 LDS 表 ◀Ⓕ
  → 发读本 wave 的通道因子 → 发读第 0、1 对的权重 W(0, 0) … W(1, 4)，再发第 0、1 对的指数差字 ◀ⒶⒾ
  → 等通道因子 → 写进本 wave 的 LDS 区
  → 等 mq → 写进 LDS → b（前 3 个 M16 块留在 LDS，每步现读） ◀Ⓕ
  → 记下每个 M16 块是否全有效 ◀Ⓕ
  → 等第 0 对的指数差字 → 跨 16 lane 交换
for u = 0 … 3（第 u 对 = 本 wave 的 N16 块 2u、2u+1；编译期展开，每对一个调度区）
  [u ≤ 1] 发读第 u+2 对的指数差字 ◀Ⓘ
  → [u ≤ 2] 等第 u+1 对的指数差字 → 跨 16 lane 交换（提前一对）
  for k = 0 … 4（K64 步 k = K 64k … 64k+63；编译期展开） ◀Ⓐ
    前 3 个 M16 块从 LDS 读 A(k)、第 4 个用寄存器里的 | 等 W(u, k) → 查小表解码 → 4·S 条 MFMA（2 × S 个 16×16 输出块 × 2 个 K32） ◀Ⓕ
    | [u ≤ 1] 发读 W(u+2, k) ◀Ⓘ
  → 收尾第 u 对：从 LDS 表读每行的偏移与行 scale，从 LDS 读本 lane 两个相邻通道的通道因子 → × 通道因子 × 行 scale → 拼成 bf16×2 → 原子加进 out（M16 块全有效时直接加，否则逐行判断） ◀ⒺⒻ
  → 调度屏障：下一对的指令不挪到这之前；写出在后台完成
收尾 ◀Ⓙ
  等写落地 → b → 线程 0 给本 N 段的完成计数 +1（求和 WG 等它，见 3.5 D） ◀Ⓙ</pre></details><details><summary>完整流程 · Qwen TP4（M1306–2611） · 主路径 + Ⓑ Qwen TP4 常量 + Ⓒ 激活常驻寄存器 + Ⓔ 原子加 + Ⓗ 补零的最后一步 + Ⓘ 权重提前 2 对 + Ⓙ Down_tp 的计算 WG</summary><pre>常量：K = I = 192 = 3 个 K64 步（I 160 补零到 192）；每对的指数差字 1 个（d0 管 K64 步 0–2），1 个读 ◀Ⓑ
      一个 WG = 1 个 M 块（BM 64 = 4 个 M16 块）× 512 通道；4 个 wave 各管 128 通道 = 8 个 N16 块 = 4 对；权重提前 2 对 ◀Ⓘ
序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各 M16 块排序行号）→ 等 → 有效 M16 块数 S（S = 0 跳过计算；非计算 WG 的 S 也记 0） ◀Ⓙ
  → 跨 lane 置换取每行的路由号 → 全 WG 分工发读 S·16 行 mq（每行只读前 160 B = 10 个 16 B 读；排在权重读之前） ◀Ⓑ
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等）
  → 发读本 wave 的通道因子 → 发读第 0、1 对的权重 W(0, 0) … W(1, 2)，再发第 0、1 对的指数差字 ◀ⒷⒾ
  → 等通道因子 → 写进本 wave 的 LDS 区
  → 等 mq → 写进 LDS → b → 各 wave 把本 M 块的激活全部从 LDS 读进寄存器、常驻（最后一个 K64 步只取前 32 个 K：每 lane 8 B） ◀ⒸⒽ
  → 跨 lane 置换算出每行在 out 里的偏移与行 scale；记下每个 M16 块是否全有效 ◀Ⓔ
  → 等第 0 对的指数差字 → 跨 32 lane 换出最后一步用的那份（一个字就装下一行半边的全部 K，不用 16 lane 交换） ◀Ⓗ
for u = 0 … 3（第 u 对 = 本 wave 的 N16 块 2u、2u+1；编译期展开，每对一个调度区）
  [u ≤ 1] 发读第 u+2 对的指数差字 ◀Ⓘ
  → [u ≤ 2] 等第 u+1 对的指数差字 → 跨 32 lane 换出最后一步用的那份（提前一对） ◀Ⓗ
  for k = 0 … 2（K64 步 k = K 64k … 64k+63；编译期展开） ◀Ⓑ
    [k ≤ 1] 用寄存器里的 A(k) | 等 W(u, k) → 查小表解码 → 4·S 条 MFMA（2 × S 个 16×16 输出块 × 2 个 K32） ◀ⒸⒽ
    [k = 2] 用寄存器里 A(2) 的前 32 个 K | 等 W(u, 2) → 只解前 32 个 K → 2·S 条 MFMA（2 × S 个 16×16 输出块 × 1 个 K32） ◀Ⓗ
    | [u ≤ 1] 发读 W(u+2, k) ◀Ⓘ
  → 收尾第 u 对：从 LDS 读本 lane 两个相邻通道的通道因子 → × 通道因子 × 行 scale → 拼成 bf16×2 → 原子加进 out（M16 块全有效时直接加，否则逐行判断） ◀Ⓔ
  → 调度屏障：下一对的指令不挪到这之前；写出在后台完成
收尾 ◀Ⓙ
  等写落地 → b → 线程 0 给本 N 段的完成计数 +1（求和 WG 等它，见 3.5 D） ◀Ⓙ</pre></details><details><summary>完整流程 · MTP（#10，M1195–1365） · 主路径 + Ⓒ 激活常驻寄存器 + Ⓘ 权重提前 2 对 + Ⓙ Down_tp 的计算 WG + Ⓚ 写 routes 时写穿</summary><pre>常量：K = I = 576 = 9 个 K64 步；每对的指数差字 3 个（d0 管 K64 步 0–3、d1 管 4–7、d2 管 8），分 2 个读：d0 d1 一读、d2 一读
      一个 WG = 1 个 M 块（BM 64 = 4 个 M16 块）× 512 通道；4 个 wave 各管 128 通道 = 8 个 N16 块 = 4 对；权重提前 2 对 ◀Ⓘ
序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各 M16 块排序行号）→ 等 → 有效 M16 块数 S（S = 0 跳过计算；非计算 WG 的 S 也记 0） ◀Ⓙ
  → 跨 lane 置换取每行的路由号 → 全 WG 分工发读 S·16 行 mq（每行 576 B = 36 个 16 B 读；排在权重读之前）
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等）
  → 发读本 wave 的通道因子 → 发读第 0、1 对的权重 W(0, 0) … W(1, 8)，再发第 0、1 对的指数差字 ◀Ⓘ
  → 等通道因子 → 写进本 wave 的 LDS 区
  → 等 mq → 写进 LDS → b → 各 wave 把本 M 块的激活全部从 LDS 读进寄存器、常驻 ◀Ⓒ
  → 等第 0 对的指数差字 → 跨 16 lane 交换
for u = 0 … 3（第 u 对 = 本 wave 的 N16 块 2u、2u+1；编译期展开，每对一个调度区）
  [u ≤ 1] 发读第 u+2 对的指数差字 ◀Ⓘ
  → [u ≤ 2] 等第 u+1 对的指数差字 → 跨 16 lane 交换（提前一对）
  for k = 0 … 8（K64 步 k = K 64k … 64k+63；编译期展开）
    用寄存器里的 A(k) | 等 W(u, k) → 查小表解码 → 4·S 条 MFMA（2 × S 个 16×16 输出块 × 2 个 K32） ◀Ⓒ
    | [u ≤ 1] 发读 W(u+2, k) ◀Ⓘ
  → 收尾第 u 对：从 LDS 读这两个 N16 块的通道因子 → × 通道因子 × 行 scale → bf16 → 按排序行写 routes，写穿（填充行不写） ◀Ⓚ
  → 调度屏障：下一对的指令不挪到这之前；写出在后台完成
收尾 ◀Ⓙ
  等写落地 → b → 线程 0 给本 N 段的完成计数 +1（求和 WG 等它，见 3.5 D） ◀Ⓙ</pre></details></td></tr>
</tbody>
</table>

  - grid = (`H` / WG 的通道数, M 块数上界)（不带求和的 Down）：BM 16 为 `H`/256（Qwen 10、DS / MTP 20），BM 32 / 64 为 `H`/512（10）；`Down_tp` 的计算 WG 与求和 WG 同在一维 grid 里，组成式见 3.5 D。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M8（BM 16） | (10, 88) | 880 | 11 | 1 |
  | DS M1024（BM 32） | (10, 564) | 5640 | 约 70 | 约 24 |
  | `Down_tp`：Qwen TP2 M512（BM 16，含求和 WG） | (4448, 1, 1) | 4448 | 约 56 | 约 12 |

  - `BM` 行不分，WG 的通道按 N16 块分给各 wave；每个 wave 的 N16 块两两成对（行成对），一对一对地算、每对走完整个 K。BM 32 / 64 的激活全 WG 读一次进 LDS，BM 16 的 `Down_tp` 各 wave 自己读、不共享。
- **数据放置**：权重按对直读寄存器，BM 64 提前 2 对、更小 1 对，且不超过每 wave 的对数 − 1（MTP 8 wave 版每 wave 只有 2 对，所以也是 1 对）。激活按 `BM` 放（理由与实测见折叠里的表）：
  - BM 16：各 wave 自己读进寄存器、常驻（不带求和的 Down 一个 WG 一个 wave；`Down_tp` 的 4 个 wave 不共享）；
  - BM 32：全 WG 读进 LDS，Qwen TP2 与 DS / MTP 每步现读，Qwen TP4 再读进各 wave 的寄存器、常驻；
  - BM 64：只有 #8 的 MTP（8 wave 版）留在 LDS 每步现读；Qwen TP2（`I` 320）拆分布局，最后一个 M16 块常驻寄存器、其余每步从 LDS 读；Qwen TP4 与 #10 的 MTP 读进寄存器、常驻。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；一对 = 相邻两个 N16 块；W(u, k) = 第 u 对第 k 个 K64 步的权重（一条 16 B 读同时拿到两块）；A(k) = 第 k 个 K64 步的激活；S = 有效 M16 块数。下图是主路径：DS / MTP 的 BM 32；其他变体 = 主路径 + 改动包（图下的折叠，按字母顺序叠加），各变体的完整流程嵌在任务划分表里它那一行下面）：

```text
常量：K = I = 576 = 9 个 K64 步；每对的指数差字 3 个（d0 管 K64 步 0–3、d1 管 4–7、d2 管 8），分 2 个读：d0 d1 一读、d2 一读
      一个 WG = 1 个 M 块（BM 32 = 2 个 M16 块）× 512 通道；4 个 wave 各管 128 通道 = 8 个 N16 块 = 4 对；权重提前 1 对
序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各 M16 块排序行号）→ 等 → 有效 M16 块数 S（S = 0 跳过计算）
  → 跨 lane 置换取每行的路由号 → 全 WG 分工发读 S·16 行 mq（每行 576 B = 36 个 16 B 读；排在权重读之前）
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等）
  → 发读本 wave 的通道因子 → 发读第 0 对的权重 W(0, 0) … W(0, 8)，再发第 0 对的指数差字
  → 等通道因子 → 写进本 wave 的 LDS 区
  → 等 mq → 写进 LDS → b（激活留在 LDS，每步现读）
  → 等第 0 对的指数差字 → 跨 16 lane 交换
for u = 0 … 3（第 u 对 = 本 wave 的 N16 块 2u、2u+1；编译期展开，每对一个调度区）
  [u ≤ 2] 发读第 u+1 对的指数差字
  → [u ≤ 2] 等第 u+1 对的指数差字 → 跨 16 lane 交换（提前一对）
  for k = 0 … 8（K64 步 k = K 64k … 64k+63；编译期展开）
    从 LDS 读 A(k) | 等 W(u, k) → 查小表解码 → 4·S 条 MFMA（2 × S 个 16×16 输出块 × 2 个 K32）
    | [u ≤ 2] 发读 W(u+1, k)
  → 收尾第 u 对：从 LDS 读这两个 N16 块的通道因子 → × 通道因子 × 行 scale → bf16 → 按排序行写 routes（填充行不写）
  → 调度屏障：下一对的指令不挪到这之前；写出在后台完成
```

记号：`for u = a … b` 循环、循环体缩进一级；`[u ≤ 2]` 只在这些对做（行首管整行，行中只管紧跟的一步）；`→` 必要先后；`|` 穿插、不定顺序；「等 X」用前等读 X 到达；`b` WG barrier（不等全局读）。

改动包（点开看；`-` 是叠加前的行，`+` 是换成的行，空格开头的是上下文，`…` 是中间略去的行，`~ 「a」→「b」` 把各行里的 a 换成 b）：

<details><summary>Ⓐ Qwen TP2 常量 · Qwen TP2（#4、#9）：K = I = 320 = 5 个 K64 步，每对 2 个指数差字（一个读），mq 每行 320 B</summary>

```diff
~ 「K = I = 576 = 9 个 K64 步；每对的指数差字 3 个（d0 管 K64 步 0–3、d1 管 4–7、d2 管 8），分 2 个读：d0 d1 一读、d2 一读」→「K = I = 320 = 5 个 K64 步；每对的指数差字 2 个（d0 管 K64 步 0–3、d1 管 4），1 个读：d0 d1 一读」
~ 「每行 576 B = 36 个 16 B 读」→「每行 320 B = 20 个 16 B 读」
~ 「W(0, 0) … W(0, 8)」→「W(0, 0) … W(0, 4)」
~ 「for k = 0 … 8」→「for k = 0 … 4」
```

</details>

<details><summary>Ⓑ Qwen TP4 常量 · Qwen TP4（#4、#5、#9）：K = I = 192 = 3 个 K64 步（I 160 补零到 192），每对 1 个指数差字，mq 每行只读前 160 B</summary>

```diff
~ 「K = I = 576 = 9 个 K64 步；每对的指数差字 3 个（d0 管 K64 步 0–3、d1 管 4–7、d2 管 8），分 2 个读：d0 d1 一读、d2 一读」→「K = I = 192 = 3 个 K64 步（I 160 补零到 192）；每对的指数差字 1 个（d0 管 K64 步 0–2），1 个读」
~ 「每行 576 B = 36 个 16 B 读」→「每行只读前 160 B = 10 个 16 B 读」
~ 「W(0, 0) … W(0, 8)」→「W(0, 0) … W(0, 2)」
~ 「for k = 0 … 8」→「for k = 0 … 2」
```

</details>

<details><summary>Ⓒ 激活常驻寄存器 · Qwen TP4 的 Down_tp BM 32 / 64、#10 MTP BM 64：序言各 wave 把本 M 块的激活从 LDS 全部读进寄存器，循环里不再读 LDS</summary>

```diff
-   → 等 mq → 写进 LDS → b（激活留在 LDS，每步现读）
+   → 等 mq → 写进 LDS → b → 各 wave 把本 M 块的激活全部从 LDS 读进寄存器、常驻
~ 「从 LDS 读 A(k) |」→「用寄存器里的 A(k) |」
```

</details>

<details><summary>Ⓓ 不共享（BM 16）· #4–#8 的 BM 16（一个 WG 一个 wave）、#9 Qwen Down_tp BM 16（4 个 wave 各读一遍）：序言各 wave 自己把 16 行 mq 读进寄存器（不经 LDS、没有 b），循环里不读 LDS</summary>

```diff
~ 「1 个 M 块（BM 32 = 2 个 M16 块）」→「1 个 M 块（BM 16 = 1 个 M16 块）」
-   → 跨 lane 置换取每行的路由号 → 全 WG 分工发读 …
  …
-   → 等 mq → 写进 LDS → b（激活留在 LDS，每步现读）
+   → 各 wave 自己发读本 M 块 16 行的 mq（每 lane 每个 K64 步 16 B；不经 LDS，没有 b）进寄存器、常驻
~ 「从 LDS 读 A(k) |」→「用寄存器里的 A(k) |」
```

</details>

<details><summary>Ⓔ 原子加 · 全部 Qwen：序言多算每行在 out 里的偏移与行 scale，每对的收尾不写 routes，相邻两通道拼成 bf16×2 原子加进 out</summary>

```diff
+   → 跨 lane 置换算出每行在 out 里的偏移与行 scale；记下每个 M16 块是否全有效
    → 等第 0 对的指数差字 → …
  …
-   → 收尾第 u 对：从 LDS 读这两个 N16 块的通道因子 → × 通道因子 × 行 scale → bf16 → 按排序行写 routes（填充行不写）
+   → 收尾第 u 对：从 LDS 读本 lane 两个相邻通道的通道因子 → × 通道因子 × 行 scale → 拼成 bf16×2 → 原子加进 out（M16 块全有效时直接加，否则逐行判断）
```

</details>

<details><summary>Ⓕ 拆分布局 · Qwen TP2 Down_tp BM 64：第 4 个 M16 块的激活各 lane 直接读进寄存器常驻（前 3 个留 LDS），每行的 out 偏移与行 scale 先写进 LDS 表；和 Ⓔ 一起用，第二段与最后一条改的是 Ⓔ 加 / 改的行</summary>

```diff
-   → 跨 lane 置换取每行的路由号 → 全 WG 分工发读 S·16 行 mq（每行 320 B = 20 个 16 B 读；排在权重读之前）
+   → 跨 lane 置换取每行的路由号 → 全 WG 分工发读前 3 个 M16 块（S < 4 时前 S 个）的 mq（每行 320 B = 20 个 16 B 读；排在权重读之前）
+   → [S = 4] 第 4 个 M16 块：各 lane 直接发读自己那行的 mq 进寄存器、常驻（每 lane 每个 K64 步 16 B）
-   → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等）
+   → 发读每行的 ms、排序权重 → 等 → 每行在 out 里的偏移与行 scale 写进 LDS 表
  …
-   → 等 mq → 写进 LDS → b（激活留在 LDS，每步现读）
+   → 等 mq → 写进 LDS → b（前 3 个 M16 块留在 LDS，每步现读）
-   → 跨 lane 置换算出每行在 out 里的偏移与行 scale；记下每个 M16 块是否全有效
+   → 记下每个 M16 块是否全有效
~ 「从 LDS 读 A(k) |」→「前 3 个 M16 块从 LDS 读 A(k)、第 4 个用寄存器里的 |」
~ 「收尾第 u 对：从 LDS 读本 lane」→「收尾第 u 对：从 LDS 表读每行的偏移与行 scale，从 LDS 读本 lane」
```

</details>

<details><summary>Ⓖ 交换推到本对 MFMA 之后 · BM 16 的 DS / MTP：K 576 换来的 6 个字不跨 MFMA 占寄存器</summary>

```diff
-   → [u ≤ 2] 等第 u+1 对的指数差字 → 跨 16 lane 交换（提前一对）
    for k = 0 … …
  …
+   → [u ≤ 2] 等第 u+1 对的指数差字 → 跨 16 lane 交换（推到本对 MFMA 之后：K 576 换来的 6 个字不跨 MFMA 占寄存器）
    → 收尾第 u 对：…
```

</details>

<details><summary>Ⓗ 补零的最后一步 · Qwen TP4：I 160 补零到 192，K 走 3 个 K64 步，最后一步（k = 2）只有前 32 个 K 是真数据</summary>

激活也只取前 32 个 K：共享时每行 mq 只读前 160 B（Ⓑ），最后一步每 lane 只读 8 B（BM 16 从 mq 读，BM 32 / 64 从 LDS 读）。

```diff
~ 「→ 等第 0 对的指数差字 → 跨 16 lane 交换」→「→ 等第 0 对的指数差字 → 跨 32 lane 换出最后一步用的那份（一个字就装下一行半边的全部 K，不用 16 lane 交换）」
~ 「跨 16 lane 交换（提前一对）」→「跨 32 lane 换出最后一步用的那份（提前一对）」
~ 「进寄存器、常驻」→「进寄存器、常驻（最后一个 K64 步只取前 32 个 K：每 lane 8 B）」
      用寄存器里的 A(k) | …
+     [k = 2] 用寄存器里 A(2) 的前 32 个 K | 等 W(u, 2) → 只解前 32 个 K → 2·S 条 MFMA（2 × S 个 16×16 输出块 × 1 个 K32）
~ 「用寄存器里的 A(k) |」→「[k ≤ 1] 用寄存器里的 A(k) |」
```

</details>

<details><summary>Ⓘ 权重提前 2 对 · Down_tp BM 64（4 个 M16 块）：序言先发第 0、1 对的权重与指数差字，循环里发第 u+2 对（主路径提前 1 对）</summary>

```diff
~ 「1 个 M 块（BM 32 = 2 个 M16 块）」→「1 个 M 块（BM 64 = 4 个 M16 块）」
~ 「权重提前 1 对」→「权重提前 2 对」
~ 「发读第 0 对的权重 W(0, 0) … W(0, 」→「发读第 0、1 对的权重 W(0, 0) … W(1, 」
~ 「再发第 0 对的指数差字」→「再发第 0、1 对的指数差字」
~ 「[u ≤ 2] 发读第 u+1 对的指数差字」→「[u ≤ 1] 发读第 u+2 对的指数差字」
~ 「[u ≤ 2] 发读 W(u+1, k)」→「[u ≤ 1] 发读 W(u+2, k)」
```

</details>

<details><summary>Ⓙ Down_tp 的计算 WG · #9、#10：计算 WG 与求和 WG 在同一个 grid 里（3.5 D）；收尾等写落地 → b → 本 N 段的完成计数 +1</summary>

```diff
~ 「有效 M16 块数 S（S = 0 跳过计算）」→「有效 M16 块数 S（S = 0 跳过计算；非计算 WG 的 S 也记 0）」
    → 调度屏障：…
+ 收尾
+   等写落地 → b → 线程 0 给本 N 段的完成计数 +1（求和 WG 等它，见 3.5 D）
```

</details>

<details><summary>Ⓚ 写 routes 时写穿 · #10 的 DS / MTP：收尾写 routes 用写穿（求和 WG 可能在别的 XCD 上读，2.4）</summary>

```diff
~ 「按排序行写 routes（」→「按排序行写 routes，写穿（」
```

</details>

<details><summary>Ⓛ 每个 wave 8 对 · BM 16 单 wave：一个 WG 一个 wave，管 256 通道 = 16 个 N16 块 = 8 对</summary>

```diff
~ 「× 512 通道；4 个 wave 各管 128 通道 = 8 个 N16 块 = 4 对」→「× 256 通道；1 个 wave 管 256 通道 = 16 个 N16 块 = 8 对」
~ 「for u = 0 … 3」→「for u = 0 … 7」
~ 「[u ≤ 2]」→「[u ≤ 6]」
```

</details>

<details><summary>Ⓜ 每个 wave 2 对 · #8 的 MTP 8 wave 版：BM 64（4 个 M16 块），8 个 wave 各管 64 通道 = 4 个 N16 块 = 2 对</summary>

```diff
~ 「1 个 M 块（BM 32 = 2 个 M16 块）× 512 通道；4 个 wave 各管 128 通道 = 8 个 N16 块 = 4 对」→「1 个 M 块（BM 64 = 4 个 M16 块）× 512 通道；8 个 wave 各管 64 通道 = 4 个 N16 块 = 2 对」
~ 「for u = 0 … 3」→「for u = 0 … 1」
~ 「[u ≤ 2]」→「[u = 0]」
```

</details>

- **关键设计**：Qwen 原子加省掉 `routes` 的写读与求和，DS / MTP 写 `routes` 换逐位可复现：两者含求和互有快慢，0.94–1.04×（单卡测量）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

**激活放哪**（slim = `TUNE` 给 Qwen TP2、DS / MTP 打开的选项：BM 32 共享的激活每步从 LDS 现读；表里只列白名单形状实际用到的组合，寄存器与 LDS 见本节任务划分的变体表）：

| 用在 | `BM` | 激活放法 | 理由（实测） |
|---|---|---|---|
| 不带求和的 Down（#4–#8）：全部形状 | 16 | 一个 WG 一个 wave，自己读进寄存器、常驻 | 没有可共享的 wave |
| 不带求和：DS / MTP（`I` 576） | 32 | 全 WG 读进 LDS，每步现读 | 能多驻 WG：`I` 576 每 CU 2 → 3 个，0.89–0.91×；slim 引入时连同「通道因子只放本 WG 用到的」一起测：DS 寄存器 181 → 120、LDS 27 → 21 KiB，DS M1024 0.964×（提交信息） |
| 不带求和：只 #8 的 MTP（`M_r` 299–341） | 64 | 8 wave × 4 个 N16 块，留 LDS 每步现读 | 激活 36–40 KiB → 每 CU 1 个 WG；4 wave 版放寄存器要 313 / 338 个 → 每 SIMD 1 个 wave；8 wave 0.84–0.91×（在单卡 op 的 DS 形状上测） |
| `Down_tp`（#9、#10）：Qwen | 16 | 4 wave × 8 个 N16 块，各 wave 自己读进寄存器、常驻，不共享 | 依据未记录 |
| `Down_tp`：Qwen TP2、DS / MTP（slim） | 32 | 全 WG 读进 LDS，每步现读 | slim 引入时实测（提交信息）：Qwen TP2 M1024 0.971×、DS 0.96×（DS 每 CU 2 → 3 个 WG，TP2 的占用变化没记录）；同一改动还把通道因子减到本 WG 用到的、越界的搬运 lane 写到行尾填充区 |
| `Down_tp`：Qwen TP4（不开 slim） | 32 | 全 WG 读进 LDS，再读进各 wave 的寄存器、常驻 | 每个 wave 走 4 对、每对都要整行激活，常驻只读一次 LDS；TP4 不开 slim 的依据未记录 |
| `Down_tp`：Qwen TP2（`I` 320，原子加） | 64 | 拆分布局：最后一个 M16 块留寄存器，其余每步从 LDS 读 | 单形状特例：寄存器 239 → 156、LDS 23680 → 18816 B，每 CU 2 → 3 个 WG；Qwen TP2 M2048 Down 0.90× |
| `Down_tp`：Qwen TP4、#10 的 MTP | 64 | 全 WG 读进 LDS，再读进各 wave 的寄存器、常驻 | TP4 187 个寄存器 → 每 SIMD 2 个 wave；MTP 341 个（含 85 个 AGPR）→ 1 个，没有 8 wave 版 |

- 不带求和的 Down 还有两条白名单用不到的规则：BM 32 且 `I ≤ 256`、BM 64 且 `I ≤ 256` 时留 LDS 每步现读（BM 64 每 SIMD 2 → 3 个 wave）；`Down_tp` 不走这两条。
- 两个 `I` 320 的数测的不是同一件事：不带求和的 Down 在 BM 32、`I` 320 只改成每步现读时占用不变、多读 LDS，慢 3–4%，所以它的规则跳过 256 < `I` < 512；0.971× 是 `Down_tp` 引入 slim 时连同上表那两项瘦身一起测的（Qwen TP2 M1024）。本层不带求和的 Down 在 `I` 320 只用 BM 16，碰不到前一条。

**为什么这样排**：
- 序言里全 WG 分工发 `mq` 行的读（每 lane 16 B），再发前几对的权重、指数差与通道因子。
- 激活默认常驻寄存器，只在能多驻 WG / wave 时改每步现读（上表）；代价是多读 LDS。
- 提前量受寄存器限：BM 16 提前 1 对，是提前 2 对的 0.81×（Qwen TP2 M48）；BM 64 提前 2 对（轮流跑 1–3 对、比 kernel 耗时，2 轮，probe6）：
  - 1 对：占用不变，慢 3.6–7.9%（Qwen TP2 / TP4 M2048、#10 的 MTP M1280）。
  - 3 对：Qwen TP2 寄存器分配 160 → 184、每 SIMD 3 → 2 个 wave，慢 10.5%；#10 的 MTP 慢 2.1%；只有 Qwen TP4（仍 2 个 wave）快 2.0%。按形状细调可再快 2.0%，要加派发规则，没做（probe6）。
- 一个 wave 只有两对时，第二对的权重在第一对的计算中逐步发、不在开头一起发：开头一起发时每个 wave 有 16–18 条权重读排在激活读后面；改后每 CU 在途读 71–74 → 44–45 条，0.91–0.93×。
- 下一对的指数差字要跨 16 个 lane 交换，默认提前一对交换，藏住它的延迟。
  - 例外：不共享激活且 `I > 512`（≥ 3 个 K256 组）时，换来的 6 个以上的字跨本对 MFMA 常驻会掉一档占用，改在本对 MFMA 之后交换（读仍提前一对）。
  - 实测（`I` 576、BM 16 单 wave）：124 个寄存器、每 SIMD 4 个 wave，对提前交换的 130 个、3 个。
- 收尾的乘法不用打包 FP32 指令：普通 f32 乘法能和别的 wave 的 MFMA 同发，打包的不能。
- 权重非临时读只在 `H ≥ 5120` 有用（快 2–4%）。
- 写出：原子加版的 MFMA `A` = 激活、`B` = 权重（1.2 的例外），一个 lane 正好拿着同一排序行相邻的两个通道，一条原子加指令加相邻两个 bf16，一次覆盖 4 行各 64 B；写 `routes` 时 `A` = 权重，lane `16q + t` 拿着这一对第 `8q..8q+7` 个通道，按排序行一次写 16 B（2.2）。
- 每个 wave 的块：一对 = 32 通道 × 有效行 = 2 × S 个 16×16 MFMA 输出块，每个 wave 共（N16 块数 × S）个；M 块全有效时 BM 16 单 wave 16 个，4 wave 版 BM 32 / 64 为 16 / 32 个，MTP 8 wave 版 16 个。
- Qwen TP4 最后一个 K64 步跳过后 32 个补零的 K。
- LDS：小表、各 wave 的通道因子、（共享时）激活行；激活行距 `K + 16` B：16 行同时各读 16 B 落在不同 bank（源码注释）。

**原子加还是写 `routes`**：

| | 原子加（Qwen） | 写 `routes`（DS / MTP） |
|---|---|---|
| 额外字节与缓冲 | 没有中间结果；`out` 先清零（`M·H·2` B，前端顺带） | `routes` 多写、多读一遍 `M·TOPK·H·2` B（DS M1024 约 63 MB），缓冲按排序行开（含填充行） |
| 额外 kernel | 不要按 token 求和 | 要求和步（`moesum_lamport` / `reduce_flag` / `Down_tp` 的 X 顺带做） |
| 结果 | 每条路由舍入一次、落地先后不定：两次调用末位可能不同 | 逐位可复现、能核对求和顺序 |
| 耗时 | 单卡测量：两种做法含求和后互有快慢，0.94–1.04× | 同左 |

- Qwen 沿用单卡 op 的原子加，接受两次调用不逐位（README 第 1 节的验收里 Qwen 流式按容差判）。
- DS / MTP 的 AR / DP 要逐位可复现、可核对求和顺序，所以写 `routes`（[README 3.3](README.md#33-为什么这样设计)）。
- prefill 也试过原子累加：理想的整行原子 + X 只读一行仍慢 9–23%，正确的 128 位原子慢 32–66%（gfx942 没有 128 位 bf16 原子），没用。

</details>

#### D. prefill

- **用在哪**：prefill 档（#11、#12）的 ④，标签 `a8w4_down_prefill_bm64_{ar,rs}`；即 [`Down_tp`](#d-求和藏进-down-的-n-段) 的计算角色，只有跨卡版。
- **输入 → 输出**：FP8 `mq` `[M·TOPK, I]`、`ms`、排序行、Down 权重 → 按排序行写 bf16 `routes`（写穿）与 `loc`。
- **任务划分**（每个变体行下面是它各模型的完整流程，点开看；标题写在流水线主路径上叠了哪些改动包）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>Qwen TP4</td><td>#11</td><td>4（寄存器与 LDS）</td><td>98–102 → 4</td><td>16 KiB</td><td>64 行 × N 段宽（本段 NB = N 段宽 / 64 个 N64 块，逐块算），K 每步 64：M ≤ 8192 每段 512 通道（8 块）；M &gt; 8192 为 1024 / 512 / 512 / 512 通道（16 / 8 / 8 / 8 块）</td><td>4</td><td>1 → 4</td><td>1×4</td><td>每个 N64 块里 64 行 × 16 通道（wave <code>w</code> 管第 16<code>w</code> … 16<code>w</code>+15 个通道），整个 tile 共 64 行 × N 段宽/4 通道（后一半全是填充时 32 行）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen TP4（#11，M2612–8192） · 主路径 + Ⓐ Qwen TP4 常量</summary><pre>常量：K = I = 192（160 补零到 64 的倍数）= 3 个 K64 步；H 2560 分 5 个 N 段 × 512 通道 = 每段 8 个 N64 块 ◀Ⓐ
      一个 WG = 1 个 M64 块（64 个排序行）× 本段 8 个 N64 块（逐块算）；4 个 wave，每个 N64 块里各管 64 行 × 16 通道
      W 两个寄存器槽（N64 块 n 用槽 n%2），读提前 1 个 N64 块
序言
  解出角色（不是计算 WG 的转去做 X / Y，3.5 D）；读总行数 → [本 M64 块越界] 跳到最后的完成计数
  读本块 expert id；读排序行号 → 发读 mq 整行（K 0–191）→ 等 → 写 LDS → b ◀Ⓐ
  读第 32 行的排序行号：后 32 行全是填充就只算前 32 行（下面 4 个 M16 块变 2 个）
  → 从 LDS 读进寄存器常驻 → b（LDS 改作 bf16 输出双缓冲：2 × 64 行 × 64 通道）
  发读 N64 块 0 的 5 个读：d0 W0 W1 W2 通道因子 ◀Ⓐ
for n = 0 … 7（N64 块 n = 本段通道 64n … 64n+63；n = 1 … 6 是运行时循环 3 次、每次两个 N64 块，n = 0、7 展开在循环外）
  [n ≥ 1] 读 LDS 缓冲 (n−1)%2 → 写穿 routes（N64 块 n−1）
  优先级 3 → 等 W(n,0) → 解码 W(n,0)
  for k = 0 … 2（K64 步 k = K 64k … 64k+63；编译期展开，每步一个调度区） ◀Ⓐ
    8 条 MFMA(n,k)（4 个 M16 块 × 2 个 K32）
    | [k ≤ 1] 等 W(n,k+1) → 解码 W(n,k+1) ◀Ⓐ
    | [n ≤ 6] 发读 N64 块 n+1 的第 k 份：k0 d0 · k1 W0 W1 · k2 W2 通道因子 ◀Ⓐ
  → 等通道因子 → × 通道因子 → 优先级 0
  → 收尾 N64 块 n：4 个 M16 块舍入成 bf16（平局远离 0；行 scale 留给 X）→ 写 LDS 缓冲 n%2 → b
收尾
  读 LDS 缓冲 1 → 写穿 routes（N64 块 7）
  → [N 段 0] 本块每条有效路由的排序行号写进 loc → 等写落地 → b → 本段完成计数 +1</pre></details><details><summary>完整流程 · Qwen TP4（#11，M8193 起） · 主路径 + Ⓐ Qwen TP4 常量 + Ⓖ 大批 N 段与非临时位</summary><pre>常量：K = I = 192（160 补零到 64 的倍数）= 3 个 K64 步；H 2560 分 4 个 N 段 1024 / 512 / 512 / 512 通道 = 本段 NB 个 N64 块（16 / 8 / 8 / 8） ◀ⒶⒼ
      一个 WG = 1 个 M64 块（64 个排序行）× 本段 NB 个 N64 块（逐块算）；4 个 wave，每个 N64 块里各管 64 行 × 16 通道 ◀Ⓖ
      W 两个寄存器槽（N64 块 n 用槽 n%2），读提前 1 个 N64 块
序言
  解出角色（不是计算 WG 的转去做 X / Y，3.5 D）；读总行数 → [本 M64 块越界] 跳到最后的完成计数
  读本块 expert id；读排序行号 → 发读 mq 整行（K 0–191）→ 等 → 写 LDS → b ◀Ⓐ
  读第 32 行的排序行号：后 32 行全是填充就只算前 32 行（下面 4 个 M16 块变 2 个）
  → 从 LDS 读进寄存器常驻 → b（LDS 改作 bf16 输出双缓冲：2 × 64 行 × 64 通道）
  发读 N64 块 0 的 5 个读：d0 W0 W1 W2 通道因子 ◀Ⓐ
for n = 0 … NB−1（N64 块 n = 本段通道 64n … 64n+63；n = 1 … NB−2 是运行时循环 (NB−2)/2 次、每次两个 N64 块，n = 0、NB−1 展开在循环外） ◀Ⓖ
  [n ≥ 1] 读 LDS 缓冲 (n−1)%2 → 写穿 routes（加非临时位；N64 块 n−1） ◀Ⓖ
  优先级 3 → 等 W(n,0) → 解码 W(n,0)
  for k = 0 … 2（K64 步 k = K 64k … 64k+63；编译期展开，每步一个调度区） ◀Ⓐ
    8 条 MFMA(n,k)（4 个 M16 块 × 2 个 K32）
    | [k ≤ 1] 等 W(n,k+1) → 解码 W(n,k+1) ◀Ⓐ
    | [n ≤ NB−2] 发读 N64 块 n+1 的第 k 份：k0 d0 · k1 W0 W1 · k2 W2 通道因子 ◀ⒶⒼ
  → 等通道因子 → × 通道因子 → 优先级 0
  → 收尾 N64 块 n：4 个 M16 块舍入成 bf16（平局远离 0；行 scale 留给 X）→ 写 LDS 缓冲 n%2 → b
收尾
  读 LDS 缓冲 1 → 写穿 routes（加非临时位；N64 块 NB−1） ◀Ⓖ
  → [N 段 0] 本块每条有效路由的排序行号写进 loc（加非临时位） → 等写落地 → b → 本段完成计数 +1 ◀Ⓖ</pre></details></td></tr>
<tr><td>Qwen TP2</td><td>#11</td><td>3（寄存器与 LDS）</td><td>133 → 3</td><td>20 KiB</td><td>64 行 × 512 通道（8 个 N64 块，逐块算；5 个 N 段等宽），K 每步 64</td><td>4</td><td>1 → 3</td><td>同上</td><td>同上（整个 tile 共 64 行 × 128 通道）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen TP2（#11，M2053 起） · 主路径</summary><pre>常量：K = I = 320 = 5 个 K64 步；H 2560 分 5 个 N 段 × 512 通道 = 每段 8 个 N64 块
      一个 WG = 1 个 M64 块（64 个排序行）× 本段 8 个 N64 块（逐块算）；4 个 wave，每个 N64 块里各管 64 行 × 16 通道
      W 两个寄存器槽（N64 块 n 用槽 n%2），读提前 1 个 N64 块
序言
  解出角色（不是计算 WG 的转去做 X / Y，3.5 D）；读总行数 → [本 M64 块越界] 跳到最后的完成计数
  读本块 expert id；读排序行号 → 发读 mq 整行（K 0–319）→ 等 → 写 LDS → b
  读第 32 行的排序行号：后 32 行全是填充就只算前 32 行（下面 4 个 M16 块变 2 个）
  → 从 LDS 读进寄存器常驻 → b（LDS 改作 bf16 输出双缓冲：2 × 64 行 × 64 通道）
  发读 N64 块 0 的 8 个读：d0 W0 W1 W2 W3 d1 W4 通道因子
for n = 0 … 7（N64 块 n = 本段通道 64n … 64n+63；n = 1 … 6 是运行时循环 3 次、每次两个 N64 块，n = 0、7 展开在循环外）
  [n ≥ 1] 读 LDS 缓冲 (n−1)%2 → 写穿 routes（N64 块 n−1）
  优先级 3 → 等 W(n,0) → 解码 W(n,0)
  for k = 0 … 4（K64 步 k = K 64k … 64k+63；编译期展开，每步一个调度区）
    8 条 MFMA(n,k)（4 个 M16 块 × 2 个 K32）
    | [k ≤ 3] 等 W(n,k+1) → 解码 W(n,k+1)
    | [n ≤ 6] 发读 N64 块 n+1 的第 k 份：k0 d0 · k1 W0 W1 · k2 W2 · k3 W3 d1 · k4 W4 通道因子
  → 等通道因子 → × 通道因子 → 优先级 0
  → 收尾 N64 块 n：4 个 M16 块舍入成 bf16（平局远离 0；行 scale 留给 X）→ 写 LDS 缓冲 n%2 → b
收尾
  读 LDS 缓冲 1 → 写穿 routes（N64 块 7）
  → [N 段 0] 本块每条有效路由的排序行号写进 loc → 等写落地 → b → 本段完成计数 +1</pre></details></td></tr>
<tr><td>DS / MTP</td><td>#11、#12</td><td>2（寄存器）</td><td>225–229 → 2</td><td>20 KiB</td><td>64 行 × N 段宽（本段 NB 个 N64 块，逐块算），K 每步 64：AR 1536 / 1536 / 1024 / 512 / 512 通道（24 / 24 / 16 / 8 / 8 块）；DP 2048 / 1536 / 1024 / 512 通道（32 / 24 / 16 / 8 块）</td><td>4</td><td>1 → 2</td><td>同上</td><td>同上（1536 通道的段共 64 行 × 384 通道）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS / MTP AR（#11，DS M1537 起、MTP M1366 起） · 主路径 + Ⓑ DS / MTP 常量 + Ⓓ 激活分两次取 + Ⓔ 收尾延后 + Ⓕ 行 scale 在这里乘</summary><pre>常量：K = I = 576 = 9 个 K64 步；H 5120 分 5 个 N 段 1536 / 1536 / 1024 / 512 / 512 通道 = 本段 NB 个 N64 块（24 / 24 / 16 / 8 / 8） ◀Ⓑ
      一个 WG = 1 个 M64 块（64 个排序行）× 本段 NB 个 N64 块（逐块算）；4 个 wave，每个 N64 块里各管 64 行 × 16 通道 ◀Ⓑ
      W 两个寄存器槽（N64 块 n 用槽 n%2），读提前 1 个 N64 块
序言
  解出角色（不是计算 WG 的转去做 X / Y，3.5 D）；读总行数 → [本 M64 块越界] 跳到最后的完成计数
  读本块 expert id；读排序行号 → 发读 mq 的 K 0–319（前 5 个 K64 步）→ 等 → 写 LDS → b ◀Ⓓ
  读第 32 行的排序行号：后 32 行全是填充就只算前 32 行（下面 4 个 M16 块变 2 个）
  → 从 LDS 读进寄存器常驻 → b → 读排序行号 → 发读 mq 的 K 320–575（后 4 个 K64 步）→ 等 → 写 LDS → b → 读进寄存器 ◀Ⓓ
  → b（LDS 改作 bf16 输出双缓冲：2 × 64 行 × 64 通道） ◀Ⓓ
  发读各行 ms 与排序权重 → 行 scale（每个 M16 块一个寄存器） ◀Ⓕ
  发读 N64 块 0 的 13 个读：d0 W0 W1 W2 W3 d1 W4 W5 W6 W7 d2 W8 通道因子 ◀Ⓑ
for n = 0 … NB−1（N64 块 n = 本段通道 64n … 64n+63；n = 1 … NB−2 是运行时循环 (NB−2)/2 次、每次两个 N64 块，n = 0、NB−1 展开在循环外） ◀Ⓑ
  优先级 3 → 等 W(n,0) → 解码 W(n,0)
  for k = 0 … 8（K64 步 k = K 64k … 64k+63；编译期展开，每步一个调度区） ◀Ⓑ
    8 条 MFMA(n,k)（4 个 M16 块 × 2 个 K32）
    | [k ≤ 7] 等 W(n,k+1) → 解码 W(n,k+1) ◀Ⓑ
    | [n ≤ NB−2] 发读 N64 块 n+1 的第 k 份：k0 d0 · k1 W0 · k2 W1 W2 · k3 W3 · k4 d1 W4 · k5 W5 · k6 W6 W7 · k7 d2 · k8 W8 通道因子 ◀Ⓑ
    | [n ≥ 1，k = 0、2、4、6] 收尾 N64 块 n−1 的第 k/2 个 M16 块（只算 32 行时 2 个：k = 0、4）：乘行 scale、舍入成 bf16（平局远离 0） ◀ⒺⒻ
    | [n ≥ 1，k = 7] N64 块 n−1 的 bf16 写进 LDS 缓冲 (n−1)%2（只算 32 行时 k = 5） ◀Ⓔ
  → 等通道因子 → × 通道因子 → 优先级 0
  → [n ≥ 1] b → 读 LDS 缓冲 (n−1)%2 → 写穿 routes（N64 块 n−1） ◀Ⓔ
收尾
  收尾 N64 块 NB−1：4 个 M16 块乘行 scale、舍入成 bf16（平局远离 0）→ 写 LDS 缓冲 1 → b ◀ⒺⒻ
  → 读 LDS 缓冲 1 → 写穿 routes（N64 块 NB−1） ◀Ⓔ
  → [N 段 0] 本块每条有效路由的排序行号写进 loc → 等写落地 → b → 本段完成计数 +1</pre></details><details><summary>完整流程 · DS / MTP DP（#12，DS M_r 385 起、MTP M_r 342 起） · 主路径 + Ⓑ DS / MTP 常量 + Ⓒ DP 的 N 段 + Ⓓ 激活分两次取 + Ⓔ 收尾延后</summary><pre>常量：K = I = 576 = 9 个 K64 步；H 5120 分 4 个 N 段 2048 / 1536 / 1024 / 512 通道 = 本段 NB 个 N64 块（32 / 24 / 16 / 8） ◀ⒷⒸ
      一个 WG = 1 个 M64 块（64 个排序行）× 本段 NB 个 N64 块（逐块算）；4 个 wave，每个 N64 块里各管 64 行 × 16 通道 ◀Ⓑ
      W 两个寄存器槽（N64 块 n 用槽 n%2），读提前 1 个 N64 块
序言
  解出角色（不是计算 WG 的转去做 X / Y，3.5 D）；读总行数 → [本 M64 块越界] 跳到最后的完成计数
  读本块 expert id；读排序行号 → 发读 mq 的 K 0–319（前 5 个 K64 步）→ 等 → 写 LDS → b ◀Ⓓ
  读第 32 行的排序行号：后 32 行全是填充就只算前 32 行（下面 4 个 M16 块变 2 个）
  → 从 LDS 读进寄存器常驻 → b → 读排序行号 → 发读 mq 的 K 320–575（后 4 个 K64 步）→ 等 → 写 LDS → b → 读进寄存器 ◀Ⓓ
  → b（LDS 改作 bf16 输出双缓冲：2 × 64 行 × 64 通道） ◀Ⓓ
  发读 N64 块 0 的 13 个读：d0 W0 W1 W2 W3 d1 W4 W5 W6 W7 d2 W8 通道因子 ◀Ⓑ
for n = 0 … NB−1（N64 块 n = 本段通道 64n … 64n+63；n = 1 … NB−2 是运行时循环 (NB−2)/2 次、每次两个 N64 块，n = 0、NB−1 展开在循环外） ◀Ⓑ
  优先级 3 → 等 W(n,0) → 解码 W(n,0)
  for k = 0 … 8（K64 步 k = K 64k … 64k+63；编译期展开，每步一个调度区） ◀Ⓑ
    8 条 MFMA(n,k)（4 个 M16 块 × 2 个 K32）
    | [k ≤ 7] 等 W(n,k+1) → 解码 W(n,k+1) ◀Ⓑ
    | [n ≤ NB−2] 发读 N64 块 n+1 的第 k 份：k0 d0 · k1 W0 · k2 W1 W2 · k3 W3 · k4 d1 W4 · k5 W5 · k6 W6 W7 · k7 d2 · k8 W8 通道因子 ◀Ⓑ
    | [n ≥ 1，k = 0、2、4、6] 收尾 N64 块 n−1 的第 k/2 个 M16 块（只算 32 行时 2 个：k = 0、4）：舍入成 bf16（平局远离 0；行 scale 留给 X） ◀Ⓔ
    | [n ≥ 1，k = 7] N64 块 n−1 的 bf16 写进 LDS 缓冲 (n−1)%2（只算 32 行时 k = 5） ◀Ⓔ
  → 等通道因子 → × 通道因子 → 优先级 0
  → [n ≥ 1] b → 读 LDS 缓冲 (n−1)%2 → 写穿 routes（N64 块 n−1） ◀Ⓔ
收尾
  收尾 N64 块 NB−1：4 个 M16 块舍入成 bf16（平局远离 0；行 scale 留给 X）→ 写 LDS 缓冲 1 → b ◀Ⓔ
  → 读 LDS 缓冲 1 → 写穿 routes（N64 块 NB−1） ◀Ⓔ
  → [N 段 0] 本块每条有效路由的排序行号写进 loc → 等写落地 → b → 本段完成计数 +1</pre></details></td></tr>
</tbody>
</table>

  - grid = N 段数 × 每个 N 段的计算 WG + 求和 WG（组成式见 3.5 D）：`H` 切成 4–5 个 N 段，一个计算 WG 算一个 M64 块在一个 N 段上的结果，逐个 N64 块依次算（N 段宽 / 64 个）；跨卡求和由同一次 launch 的其他 WG 做。`H` ≥ 5120 且路由 ≥ 16384 时按 XCD 分块：N 段里第 `c` 个计算 WG 在 XCD `c` mod 4 上，每个 XCD 一次拿 4 个相邻 M 块（每个 N 段的计算 WG 数取整到 16 的倍数）。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M4096 | (6616, 1, 1) | 6616 = 5 × 1208 个计算 + 576 个求和 | 约 83 | 约 28 |
  | DS M2048 | (3436, 1, 1) | 3436 = 5 × 572 个计算 + 576 个求和 | 约 43 | 约 22 |

- **数据放置**：`mq` 一次取进 LDS，读进寄存器常驻，之后 LDS 改当 bf16 输出双缓冲；权重不成对、两槽轮换，提前 1 个 N64 块，读均摊在当前 N64 块的各 K64 步里发。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；N64 块 `n` = 本 N 段的通道 64n … 64n+63；W(n,k) = N64 块 n 第 k 个 K64 步的权重；发读清单里 `dj` = 第 j 个指数差字（管 K64 步 4j … 4j+3），`Wk` = 第 k 个 K64 步的权重（不成对，每 lane 8 B），通道因子每 lane 16 B。下图是主路径：Qwen TP2（`I` 320：激活一次取完、收尾不延后、行 scale 留给求和的 X 乘）；其他变体 = 主路径 + 改动包（图下的折叠，按字母顺序叠加），各变体的完整流程嵌在任务划分表里它那一行下面）：

```text
常量：K = I = 320 = 5 个 K64 步；H 2560 分 5 个 N 段 × 512 通道 = 每段 8 个 N64 块
      一个 WG = 1 个 M64 块（64 个排序行）× 本段 8 个 N64 块（逐块算）；4 个 wave，每个 N64 块里各管 64 行 × 16 通道
      W 两个寄存器槽（N64 块 n 用槽 n%2），读提前 1 个 N64 块
序言
  解出角色（不是计算 WG 的转去做 X / Y，3.5 D）；读总行数 → [本 M64 块越界] 跳到最后的完成计数
  读本块 expert id；读排序行号 → 发读 mq 整行（K 0–319）→ 等 → 写 LDS → b
  读第 32 行的排序行号：后 32 行全是填充就只算前 32 行（下面 4 个 M16 块变 2 个）
  → 从 LDS 读进寄存器常驻 → b（LDS 改作 bf16 输出双缓冲：2 × 64 行 × 64 通道）
  发读 N64 块 0 的 8 个读：d0 W0 W1 W2 W3 d1 W4 通道因子
for n = 0 … 7（N64 块 n = 本段通道 64n … 64n+63；n = 1 … 6 是运行时循环 3 次、每次两个 N64 块，n = 0、7 展开在循环外）
  [n ≥ 1] 读 LDS 缓冲 (n−1)%2 → 写穿 routes（N64 块 n−1）
  优先级 3 → 等 W(n,0) → 解码 W(n,0)
  for k = 0 … 4（K64 步 k = K 64k … 64k+63；编译期展开，每步一个调度区）
    8 条 MFMA(n,k)（4 个 M16 块 × 2 个 K32）
    | [k ≤ 3] 等 W(n,k+1) → 解码 W(n,k+1)
    | [n ≤ 6] 发读 N64 块 n+1 的第 k 份：k0 d0 · k1 W0 W1 · k2 W2 · k3 W3 d1 · k4 W4 通道因子
  → 等通道因子 → × 通道因子 → 优先级 0
  → 收尾 N64 块 n：4 个 M16 块舍入成 bf16（平局远离 0；行 scale 留给 X）→ 写 LDS 缓冲 n%2 → b
收尾
  读 LDS 缓冲 1 → 写穿 routes（N64 块 7）
  → [N 段 0] 本块每条有效路由的排序行号写进 loc → 等写落地 → b → 本段完成计数 +1
```

记号：`for n = a … b` 循环、循环体缩进；`→` 必要先后；`|` 穿插、不定顺序；`[n ≥ 1]`、`[k ≤ 3]` 只在这些迭代做；`b` WG barrier（不等全局读）；写穿 = 绕过 cache 直达内存。

改动包（点开看；`-` 是叠加前的行，`+` 是换成的行，空格开头的是上下文，`…` 是中间略去的行，`~ 「a」→「b」` 把各行里的 a 换成 b）：

<details><summary>Ⓐ Qwen TP4 常量 · Qwen TP4（#11）：K = I = 192（160 补零到 64 的倍数）= 3 个 K64 步，每个 N64 块 5 个读：k0 d0 · k1 W0 W1 · k2 W2 通道因子</summary>

```diff
~ 「K = I = 320 = 5 个 K64 步」→「K = I = 192（160 补零到 64 的倍数）= 3 个 K64 步」
~ 「发读 mq 整行（K 0–319）」→「发读 mq 整行（K 0–191）」
~ 「发读 N64 块 0 的 8 个读：d0 W0 W1 W2 W3 d1 W4 通道因子」→「发读 N64 块 0 的 5 个读：d0 W0 W1 W2 通道因子」
~ 「for k = 0 … 4（」→「for k = 0 … 2（」
~ 「[k ≤ 3]」→「[k ≤ 1]」
~ 「k0 d0 · k1 W0 W1 · k2 W2 · k3 W3 d1 · k4 W4 通道因子」→「k0 d0 · k1 W0 W1 · k2 W2 通道因子」
```

</details>

<details><summary>Ⓑ DS / MTP 常量 · DS / MTP（#11、#12）：K = I = 576 = 9 个 K64 步，每个 N64 块 13 个读；H 5120 分 5 个 N 段 1536 / 1536 / 1024 / 512 / 512 通道（本段 NB = 24 / 24 / 16 / 8 / 8 个 N64 块），循环到 NB−1</summary>

```diff
- 常量：K = I = 320 = 5 个 K64 步；H 2560 分 5 个 N 段 × 512 通道 = 每段 8 个 N64 块
+ 常量：K = I = 576 = 9 个 K64 步；H 5120 分 5 个 N 段 1536 / 1536 / 1024 / 512 / 512 通道 = 本段 NB 个 N64 块（24 / 24 / 16 / 8 / 8）
~ 「× 本段 8 个 N64 块」→「× 本段 NB 个 N64 块」
~ 「发读 mq 整行（K 0–319）」→「发读 mq 整行（K 0–575）」
~ 「发读 N64 块 0 的 8 个读：d0 W0 W1 W2 W3 d1 W4 通道因子」→「发读 N64 块 0 的 13 个读：d0 W0 W1 W2 W3 d1 W4 W5 W6 W7 d2 W8 通道因子」
~ 「for n = 0 … 7（」→「for n = 0 … NB−1（」
~ 「n = 1 … 6 是运行时循环 3 次」→「n = 1 … NB−2 是运行时循环 (NB−2)/2 次」
~ 「n = 0、7 展开在循环外」→「n = 0、NB−1 展开在循环外」
~ 「for k = 0 … 4（」→「for k = 0 … 8（」
~ 「[k ≤ 3]」→「[k ≤ 7]」
~ 「[n ≤ 6]」→「[n ≤ NB−2]」
~ 「k0 d0 · k1 W0 W1 · k2 W2 · k3 W3 d1 · k4 W4 通道因子」→「k0 d0 · k1 W0 · k2 W1 W2 · k3 W3 · k4 d1 W4 · k5 W5 · k6 W6 W7 · k7 d2 · k8 W8 通道因子」
~ 「（N64 块 7）」→「（N64 块 NB−1）」
```

</details>

<details><summary>Ⓒ DP 的 N 段 · DS / MTP 的 DP（#12）：H 5120 只分 4 个 N 段 2048 / 1536 / 1024 / 512 通道（本段 NB = 32 / 24 / 16 / 8 个 N64 块）</summary>

```diff
~ 「分 5 个 N 段 1536 / 1536 / 1024 / 512 / 512 通道 = 本段 NB 个 N64 块（24 / 24 / 16 / 8 / 8）」→「分 4 个 N 段 2048 / 1536 / 1024 / 512 通道 = 本段 NB 个 N64 块（32 / 24 / 16 / 8）」
```

</details>

<details><summary>Ⓓ 激活分两次取 · DS / MTP（I 576）：整行要 36 KiB LDS，分两次取（K 0–319、K 320–575，即前 5 个、后 4 个 K64 步）只要 20 KiB：第一次取完读进寄存器后，b、再取第二次</summary>

```diff
-   读本块 expert id；读排序行号 → 发读 mq 整行（K 0–575）→ 等 → 写 LDS → b
+   读本块 expert id；读排序行号 → 发读 mq 的 K 0–319（前 5 个 K64 步）→ 等 → 写 LDS → b
  …
-   → 从 LDS 读进寄存器常驻 → b（LDS 改作 bf16 输出双缓冲：2 × 64 行 × 64 通道）
+   → 从 LDS 读进寄存器常驻 → b → 读排序行号 → 发读 mq 的 K 320–575（后 4 个 K64 步）→ 等 → 写 LDS → b → 读进寄存器
+   → b（LDS 改作 bf16 输出双缓冲：2 × 64 行 × 64 通道）
```

</details>

<details><summary>Ⓔ 收尾延后 · DS / MTP（I ≥ 512）：上一个 N64 块的收尾按 M16 块拆开，夹进本 N64 块的 k = 0、2、4、6，k = 7 把 bf16 写进 LDS；写穿 routes 挪到本 N64 块的 b 之后，最后一个 N64 块的收尾留到循环后（快 10–12%，多占 15–21 个寄存器）</summary>

```diff
  for n = 0 … NB−1（…
-   [n ≥ 1] 读 LDS 缓冲 (n−1)%2 → 写穿 routes（N64 块 n−1）
    优先级 3 → 等 W(n,0) → 解码 W(n,0)
  …
      | [n ≤ NB−2] 发读 N64 块 n+1 的第 k 份：…
+     | [n ≥ 1，k = 0、2、4、6] 收尾 N64 块 n−1 的第 k/2 个 M16 块（只算 32 行时 2 个：k = 0、4）：舍入成 bf16（平局远离 0；行 scale 留给 X）
+     | [n ≥ 1，k = 7] N64 块 n−1 的 bf16 写进 LDS 缓冲 (n−1)%2（只算 32 行时 k = 5）
    → 等通道因子 → × 通道因子 → 优先级 0
-   → 收尾 N64 块 n：4 个 M16 块舍入成 bf16（平局远离 0；行 scale 留给 X）→ 写 LDS 缓冲 n%2 → b
+   → [n ≥ 1] b → 读 LDS 缓冲 (n−1)%2 → 写穿 routes（N64 块 n−1）
  收尾
-   读 LDS 缓冲 1 → 写穿 routes（N64 块 NB−1）
+   收尾 N64 块 NB−1：4 个 M16 块舍入成 bf16（平局远离 0；行 scale 留给 X）→ 写 LDS 缓冲 1 → b
+   → 读 LDS 缓冲 1 → 写穿 routes（N64 块 NB−1）
```

</details>

<details><summary>Ⓕ 行 scale 在这里乘 · DS / MTP 的 AR（#11）：激活进寄存器后发读各行 ms 与排序权重算行 scale，收尾先乘行 scale 再舍入（Qwen 与 DP 留给求和的 X 乘，3.5 D）</summary>

```diff
    → b（LDS 改作 bf16 输出双缓冲：2 × 64 行 × 64 通道）
+   发读各行 ms 与排序权重 → 行 scale（每个 M16 块一个寄存器）
  …
~ 「舍入成 bf16（平局远离 0；行 scale 留给 X）」→「乘行 scale、舍入成 bf16（平局远离 0）」
```

</details>

<details><summary>Ⓖ 大批 N 段与非临时位 · Qwen TP4 M > 8192：Down_tp 改成 4 个 N 段 1024 / 512 / 512 / 512 通道（本段 NB = 16 / 8 / 8 / 8 个 N64 块，循环到 NB−1）；routes 与 loc 的写再加非临时位，单个 Down 快 5.6%（X 读时 miss 更多，只在大批上划算，3.5 D）</summary>

```diff
~ 「H 2560 分 5 个 N 段 × 512 通道 = 每段 8 个 N64 块」→「H 2560 分 4 个 N 段 1024 / 512 / 512 / 512 通道 = 本段 NB 个 N64 块（16 / 8 / 8 / 8）」
~ 「× 本段 8 个 N64 块」→「× 本段 NB 个 N64 块」
~ 「for n = 0 … 7（」→「for n = 0 … NB−1（」
~ 「n = 1 … 6 是运行时循环 3 次」→「n = 1 … NB−2 是运行时循环 (NB−2)/2 次」
~ 「n = 0、7 展开在循环外」→「n = 0、NB−1 展开在循环外」
~ 「[n ≤ 6]」→「[n ≤ NB−2]」
~ 「（N64 块 7）」→「（N64 块 NB−1）」
~ 「写穿 routes（N64 块」→「写穿 routes（加非临时位；N64 块」
~ 「写进 loc」→「写进 loc（加非临时位）」
```

</details>

- **关键设计**：读均摊让数据用到时已过了 0.7–1 个 N64 块的 MFMA：访存停顿 12.8% → 2.4%（`I` 576）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

几个顺序各保护什么（细节见下面各条）：

| 顺序 | 保护什么 | 依据 |
|---|---|---|
| N64 块 n+1 的读均摊进 N64 块 n 的各 K64 步，每步一个调度屏障 | 读的提前量：数据用到时已过 0.7–1 个 N64 块 | 访存停顿 12.8% → 2.4%（`I` 576）；不加屏障 8.9% |
| `routes` 的写：`I ≥ 512` 在本 N64 块计算之后（收尾延后），`I < 512` 排在最前 | 等 N64 块 n+1 的读不被写穿拖住（`I < 512` 要连带等，但写已有整个 N64 块 n 的时间落地） | 读计数按发出顺序数、读写一起数 |
| `loc` 最后写 | 之后每次等读不连带等 `loc` 落地 | 写在开头整个 kernel 慢约 30%（Qwen TP2）；机理是推断 |
| 写 → 等写落地 → b → 完成计数 +1 | X 看到计数满时 `routes`、`loc` 已落地（正确性） | 2.4 的发布顺序 |

- 每个 wave 的块：一个 N64 块里每个 wave 管 16 通道 × 64 行 = 4 个 16×16 MFMA 块（只算前 32 行时 2 个）。
- **为什么每个 N64 块一个 b 够**（`I ≥ 512` 时输出双缓冲的生命周期）：

  ```text
  N64 块 n     | 算 N64 块 n（中途写 bf16(n−1) 进缓冲 (n−1)%2）→ b → 读出 (n−1)、写穿 routes
  N64 块 n+1   | 算 N64 块 n+1（中途写 bf16(n) 进缓冲 n%2，不碰 (n−1)%2）→ b → …
  N64 块 n+2   | 算 N64 块 n+2（中途写 bf16(n+1) 进缓冲 (n−1)%2）…
  ```

  缓冲 (n−1)%2 的写与读之间隔 N64 块 n 的 b，读与下次写之间隔 N64 块 n+1 的 b；`I < 512` 时每个 N64 块是「读出 n−1 → 算 n → 写 bf16(n) → b」，同样一写一读、一读一写之间各隔一个 b。
- 每个 N 段的计算 WG 数 = M 块数上界，取整到 4 的倍数（按 XCD 分块时取整到 16 的倍数：一批 = 4 个 XCD × 每个 XCD 4 个 M 块），空的 M 块也算一个（3.5 D 的完成计数靠它）。
- **读均摊**：改成在每个 N64 块开头一次发完（各 wave 同时），访存停顿从 wave 时间的 2.4% 回到 12.8%（`I` 576，线程跟踪）。
- 权重不成对：每个 N64 块每 lane 13 条读对 72 条 MFMA（`I` 576），读不是瓶颈（单卡分析）。
- 每个 K64 步一个调度屏障：不加时编译器把下一步的解码与 MFMA 提前、把读压到 N64 块末尾（访存停顿 8.9%）。
- **收尾延后只在 `I ≥ 512`**：延后快 10–12%，代价是上一个 N64 块的累加器多活一个 N64 块、多占 15–21 个寄存器。
  - 大 `I` 的计算体本来就在每 SIMD 2 个 wave 那一档（≤ 256 个寄存器；DS AR 229 个），延后后仍在这一档。
  - 小 `I` 在 4 wave 档（≤ 128）：延后让 `I` 256 掉一档（4 → 3）、`I` 320 慢 1–1.5%、`I` 192 持平（提交信息），所以 `I < 512` 不延后。
  - 512 这个界在 320 与 576 之间没有数据点。
- 延后时 bf16 结果的 LDS 写放在「最后一个 M16 块收尾的下一步」，在剩下的 MFMA 下面完成，而不是挤在 barrier 前的等待里：快 2%。
- N64 块开头的解码 `W(n,0)` 不挪进上一个 N64 块的最后一步：挪了以后它等的读少一步提前量，慢 0.6–2.1%（`I` 192 最差）。
- **`routes` 的写放在哪**：位置由 bf16(n−1) 何时进 LDS 决定（读计数按发出顺序数、读和写一起数，`routes` 写穿、落地慢）。
  - `I ≥ 512`：收尾(n−1) 延后进算 N64 块 n，它的 LDS 写在本 N64 块末尾附近才落地，要过本 N64 块末的 b 才能读出，所以写必然在计算之后；顺带的好处是等 N64 块 n+1 的读（算 N64 块 n 时已发出）不连带等这些写。
  - `I < 512`：bf16(n−1) 在上一个 N64 块末尾（收尾 + b）就已在 LDS，写排在最前、与算 N64 块 n 的 MFMA 重叠；代价是等 N64 块 n+1 的读要连带等它，好在它已有整个 N64 块 n 的时间落地。
  - `I < 512` 原先还可以把写挪到计算之后；它与另几种序言排法（权重先发、搬运合发、占用提示）一起删掉时，prefill 无例变慢超过 3%（最差 Qwen TP4 M16384 慢 1.2%，提交信息），单独的 A/B 没有记录。现在只有上面这一种排法。
- **`loc` 最后写**：写在开头整个 kernel 慢约 30%（Qwen TP2），机理没有单独记录。按同一条计数规则推断：开头的写穿 `loc` 排在全部读之前，之后每次等读都要连带等它落地；提交信息记过同类现象：WG 开头一条写穿的写让每个 WG 多 3–15 µs。
- `loc` 由 Down 再写一遍是多余的：前端已写同样的值，这一写只为不产出 `loc` 的 aiter 保序排序（试过的分段 + SDMA 用它，3.5 D）；去掉它要改 #11、#12 的 kernel，连带去掉 X 对 N 段 0 的等待还要改流式 `Down_tp`，要单独实测。
- 关掉打包 FP32（线程跟踪 `I` 192：16.9 万条打包指令没有一条与 MFMA 同发；开着慢 4%）；行 scale 每 16 行一个寄存器。Qwen 与 DP 的行 scale 不在这里乘，由求和 WG 乘（3.5 D）。
- 出处：计算体出自 aiter 单卡 FP8 MoE 默认的 prefill Down，权重换成 MXFP4。
  - 计算时高优先级、收尾与写出时低优先级，以及 MFMA / VALU / 访存的交织，都沿用它的 8×1 版（单独的收益依据未记录）。
- 调度只改指令顺序，不改每个累加器的 MFMA 链与收尾运算顺序：收尾延后与否、读写怎么排，输出都逐位相同。
- Qwen TP4 的 `I` 只有 192：每个 N64 块 MFMA 少、访存发射跟不上（K192 访存停顿 17%，单卡测量）。
- 激活分两次取：`I > 512` 时 LDS 20 KiB（不分是 36 KiB），每 CU 2 个 WG（1.4）。
- LDS：先放本 M 块的 `mq`（`I` 576 时分两次取：前 5 个、后 4 个 K64 步），读进寄存器后改当 bf16 输出双缓冲（2 × 64 行 × 64 通道），16 B 块按行号异或换位（依据未记录）。

</details>

### 3.5 跨卡求和

⑤ 各档用哪种做法见 1.1 的表（选法见 [README 3.1](README.md#31-分档与跨卡求和)，协议见 [2.4](#24-跨卡同步)）；#4 用 aiter 的 custom all-reduce：aiter 的现成 kernel，不是本文的，本文不展开它的任务划分与占用（第 4 节也不列）；不可用时退回 RCCL。

#### A. decode 交换

- **用在哪**：decode 档（#1–#3）的 ④ + ⑤，即 decode Down（[3.4 A](#a-decode-单槽--混合)、[B](#b-decode-槽对)）的最后一步，标签 `a8w4_down_decode[_pq][_mixed]_ar`，DP 换成 `_rs`。
- **输入 → 输出**：各 wave 写进 LDS 的本卡 f32 partial → bf16 `out` `[M, H]`（DP 只写本卡 token 的行）。
- **任务划分**（每个变体行下面是它各模型的完整流程，点开看；标题写在流水线主路径上叠了哪些改动包）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>单槽 / 混合版的交换</td><td>#1 Qwen M ≤ 2；#2 DS M ≤ 3、MTP；#3 MTP</td><td>同 3.4 A：Qwen 2 / DS 2 / MTP 4</td><td>同 3.4 A</td><td>同 3.4 A</td><td>1 个 token × 32 通道（按 N16 块交换）</td><td>Qwen 11 / DS 8 / MTP 4（交换只用 wave 0、1）</td><td>同 3.4 A</td><td>1×2</td><td>wave 0、1 各换一个 N16 块，lane <code>16s + c</code> 管第 <code>s</code> 张卡的通道 <code>c</code></td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen TP2 的 AR（#1 的 M1–2） · 主路径</summary><pre>常量：W = 2 张卡；一个 WG = 1 个 token × 32 个通道（2 个 N16 块），wave 0、1 各交换一个
      lane 16s + c（s = 0、1，c = 0–15）管第 s 号卡的通道 c；lane 32–63 不收不发
b（各 wave 的 partial 已写进 LDS）
→ 交换的 wave：wave 0、1 各一个 N16 块
   读本 N16 块的奇偶位、错误位与 2 张卡的 inbox 地址
   | 读 LDS 里各 wave 的 partial，按固定顺序（有 shared 时它最后）加成本卡这个 N16 块的 f32 partial
→ [值恰好是哨兵] 换成另一个 NaN
→ [s ≠ 本卡] lane 16s + c 把通道 c 写穿到第 s 号卡 inbox 里「本卡」的格（只发给另一张卡）
→ 轮询本卡 inbox 里另一张卡发来的 16 格（系统级读）到都不是哨兵（有界等待）
→ 收到的格写回哨兵
→ 2 份按卡号序 f32 相加（本卡那份在寄存器，另一份从 lane 16s + c 取）→ 舍入 bf16 → lane &lt; 16 写 out
→ lane 0 翻转本 N16 块的奇偶位 → [超时] lane 0 置 decode 错误位</pre></details><details><summary>完整流程 · 4 张卡的 AR（#1 的 Qwen TP4 M1–2、#2 的 DS M1–3 与 MTP M1–6） · 主路径 + Ⓐ 常量</summary><pre>常量：W = 4 张卡；一个 WG = 1 个 token × 32 个通道（2 个 N16 块），wave 0、1 各交换一个 ◀Ⓐ
      lane 16s + c（s = 0–3，c = 0–15）管第 s 号卡的通道 c，64 个 lane 都用上 ◀Ⓐ
b（各 wave 的 partial 已写进 LDS）
→ 交换的 wave：wave 0、1 各一个 N16 块
   读本 N16 块的奇偶位、错误位与 4 张卡的 inbox 地址 ◀Ⓐ
   | 读 LDS 里各 wave 的 partial，按固定顺序（有 shared 时它最后）加成本卡这个 N16 块的 f32 partial
→ [值恰好是哨兵] 换成另一个 NaN
→ [s ≠ 本卡] lane 16s + c 把通道 c 写穿到第 s 号卡 inbox 里「本卡」的格（发给另 3 张卡） ◀Ⓐ
→ 轮询本卡 inbox 里另 3 张卡发来的 48 格（系统级读）到都不是哨兵（有界等待） ◀Ⓐ
→ 收到的格写回哨兵
→ 4 份按卡号序 f32 相加（本卡那份在寄存器，另 3 份从 lane 16s + c 取）→ 舍入 bf16 → lane &lt; 16 写 out ◀Ⓐ
→ lane 0 翻转本 N16 块的奇偶位 → [超时] lane 0 置 decode 错误位</pre></details><details><summary>完整流程 · DP（#3 的 MTP） · 主路径 + Ⓐ 常量 + Ⓒ 只送到 home 卡</summary><pre>常量：W = 4 张卡；一个 WG = 1 个 token × 32 个通道（2 个 N16 块），wave 0、1 各交换一个 ◀Ⓐ
      lane 16s + c（s = 0–3，c = 0–15）管第 s 号卡的通道 c，64 个 lane 都用上 ◀Ⓐ
b（各 wave 的 partial 已写进 LDS）
→ 交换的 wave：wave 0、1 各一个 N16 块
   读本 N16 块的奇偶位、错误位与 4 张卡的 inbox 地址 ◀Ⓐ
   | 读 LDS 里各 wave 的 partial，按固定顺序（有 shared 时它最后）加成本卡这个 N16 块的 f32 partial
→ [值恰好是哨兵] 换成另一个 NaN
→ [s 是 token 的 home 卡、本卡不是] lane 16s + c 把通道 c 写穿到 home 卡 inbox 里「本卡」的格（home 卡自己不发） ◀Ⓒ
→ [本卡是 home] 轮询本卡 inbox 里另 3 张卡发来的 48 格（系统级读）到都不是哨兵（有界等待） ◀ⒶⒸ
→ [本卡是 home] 收到的格写回哨兵 ◀Ⓒ
→ 4 份按卡号序 f32 相加（本卡那份在寄存器，另 3 份从 lane 16s + c 取）→ 舍入 bf16 → [本卡是 home] lane &lt; 16 写 out ◀ⒶⒸ
→ lane 0 翻转本 N16 块的奇偶位 → [超时] lane 0 置 decode 错误位</pre></details></td></tr>
<tr><td>槽对版的交换</td><td>#1 Qwen M ≥ 3；#2 DS M4–6；#3 DS</td><td>同 3.4 B：Qwen TP2 9 / TP4 10 / DS 8</td><td>同 3.4 B</td><td>同 3.4 B</td><td>1 个 token × 16 通道</td><td>Qwen 3 / DS 4（交换只用 wave 0）</td><td>同 3.4 B</td><td>1×1</td><td>wave 0 换这个 N16 块，lane 分工同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen TP2 的 AR（#1 的 M3–6） · 主路径 + Ⓑ 槽对版</summary><pre>常量：W = 2 张卡；一个 WG = 1 个 token × 16 个通道（1 个 N16 块），wave 0 交换 ◀Ⓑ
      lane 16s + c（s = 0、1，c = 0–15）管第 s 号卡的通道 c；lane 32–63 不收不发
b（各 wave 的 partial 已写进 LDS）
→ 交换的 wave：wave 0（本 WG 只有一个 N16 块） ◀Ⓑ
   读本 N16 块的奇偶位、错误位与 2 张卡的 inbox 地址
   | 读 LDS 里各 wave 的 partial，每个 wave 先把列 n 与 n+8 相加，再按固定顺序（有 shared 时它最后）加成本卡这个 N16 块的 f32 partial ◀Ⓑ
→ [值恰好是哨兵] 换成另一个 NaN
→ [s ≠ 本卡] lane 16s + c 把通道 c 写穿到第 s 号卡 inbox 里「本卡」的格（只发给另一张卡）
→ 轮询本卡 inbox 里另一张卡发来的 16 格（系统级读）到都不是哨兵（有界等待）
→ 收到的格写回哨兵
→ 2 份按卡号序 f32 相加（本卡那份在寄存器，另一份从 lane 16s + c 取）→ 舍入 bf16 → lane &lt; 16 写 out
→ lane 0 翻转本 N16 块的奇偶位 → [超时] lane 0 置 decode 错误位</pre></details><details><summary>完整流程 · 4 张卡的 AR（#1 的 Qwen TP4 M3–10、#2 的 DS M4–6） · 主路径 + Ⓐ 常量 + Ⓑ 槽对版</summary><pre>常量：W = 4 张卡；一个 WG = 1 个 token × 16 个通道（1 个 N16 块），wave 0 交换 ◀ⒶⒷ
      lane 16s + c（s = 0–3，c = 0–15）管第 s 号卡的通道 c，64 个 lane 都用上 ◀Ⓐ
b（各 wave 的 partial 已写进 LDS）
→ 交换的 wave：wave 0（本 WG 只有一个 N16 块） ◀Ⓑ
   读本 N16 块的奇偶位、错误位与 4 张卡的 inbox 地址 ◀Ⓐ
   | 读 LDS 里各 wave 的 partial，每个 wave 先把列 n 与 n+8 相加，再按固定顺序（有 shared 时它最后）加成本卡这个 N16 块的 f32 partial ◀Ⓑ
→ [值恰好是哨兵] 换成另一个 NaN
→ [s ≠ 本卡] lane 16s + c 把通道 c 写穿到第 s 号卡 inbox 里「本卡」的格（发给另 3 张卡） ◀Ⓐ
→ 轮询本卡 inbox 里另 3 张卡发来的 48 格（系统级读）到都不是哨兵（有界等待） ◀Ⓐ
→ 收到的格写回哨兵
→ 4 份按卡号序 f32 相加（本卡那份在寄存器，另 3 份从 lane 16s + c 取）→ 舍入 bf16 → lane &lt; 16 写 out ◀Ⓐ
→ lane 0 翻转本 N16 块的奇偶位 → [超时] lane 0 置 decode 错误位</pre></details><details><summary>完整流程 · DP（#3 的 DS） · 主路径 + Ⓐ 常量 + Ⓑ 槽对版 + Ⓒ 只送到 home 卡</summary><pre>常量：W = 4 张卡；一个 WG = 1 个 token × 16 个通道（1 个 N16 块），wave 0 交换 ◀ⒶⒷ
      lane 16s + c（s = 0–3，c = 0–15）管第 s 号卡的通道 c，64 个 lane 都用上 ◀Ⓐ
b（各 wave 的 partial 已写进 LDS）
→ 交换的 wave：wave 0（本 WG 只有一个 N16 块） ◀Ⓑ
   读本 N16 块的奇偶位、错误位与 4 张卡的 inbox 地址 ◀Ⓐ
   | 读 LDS 里各 wave 的 partial，每个 wave 先把列 n 与 n+8 相加，再按固定顺序（有 shared 时它最后）加成本卡这个 N16 块的 f32 partial ◀Ⓑ
→ [值恰好是哨兵] 换成另一个 NaN
→ [s 是 token 的 home 卡、本卡不是] lane 16s + c 把通道 c 写穿到 home 卡 inbox 里「本卡」的格（home 卡自己不发） ◀Ⓒ
→ [本卡是 home] 轮询本卡 inbox 里另 3 张卡发来的 48 格（系统级读）到都不是哨兵（有界等待） ◀ⒶⒸ
→ [本卡是 home] 收到的格写回哨兵 ◀Ⓒ
→ 4 份按卡号序 f32 相加（本卡那份在寄存器，另 3 份从 lane 16s + c 取）→ 舍入 bf16 → [本卡是 home] lane &lt; 16 写 out ◀ⒶⒸ
→ lane 0 翻转本 N16 块的奇偶位 → [超时] lane 0 置 decode 错误位</pre></details></td></tr>
</tbody>
</table>

  - grid = 本卡 Down 的 grid：单槽 / 混合 (`H`/32, `M`)，槽对 (`H`/16, `M`)。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M1（单槽） | (80, 1) | 80 | 1 | 1 |
  | Qwen TP2 M3（槽对） | (160, 3) | 480 | 6 | 1 |

  - 交换单位是一个 token 的一个 N16 块（16 个通道）；其余 wave 只在交换前算 partial。
- **数据放置**：每卡一个 f32 `inbox`（发送的卡 × N16 块 × 16 个 f32，两套，每个 N16 块一个奇偶位，数据即旗），按最多 32 行开。
- **流水线**（图例见 [3.1 A](#a-dp-入口)。下图是主路径：Qwen TP2 单槽版的 AR（2 张卡），每张卡收齐各卡的 partial 自己加；其他变体 = 主路径 + 改动包（图下的折叠，按字母顺序叠加），各变体的完整流程嵌在任务划分表里它那一行下面）：

```text
常量：W = 2 张卡；一个 WG = 1 个 token × 32 个通道（2 个 N16 块），wave 0、1 各交换一个
      lane 16s + c（s = 0、1，c = 0–15）管第 s 号卡的通道 c；lane 32–63 不收不发
b（各 wave 的 partial 已写进 LDS）
→ 交换的 wave：wave 0、1 各一个 N16 块
   读本 N16 块的奇偶位、错误位与 2 张卡的 inbox 地址
   | 读 LDS 里各 wave 的 partial，按固定顺序（有 shared 时它最后）加成本卡这个 N16 块的 f32 partial
→ [值恰好是哨兵] 换成另一个 NaN
→ [s ≠ 本卡] lane 16s + c 把通道 c 写穿到第 s 号卡 inbox 里「本卡」的格（只发给另一张卡）
→ 轮询本卡 inbox 里另一张卡发来的 16 格（系统级读）到都不是哨兵（有界等待）
→ 收到的格写回哨兵
→ 2 份按卡号序 f32 相加（本卡那份在寄存器，另一份从 lane 16s + c 取）→ 舍入 bf16 → lane < 16 写 out
→ lane 0 翻转本 N16 块的奇偶位 → [超时] lane 0 置 decode 错误位
```

记号：`→` 必要先后；`|` 穿插、不定顺序；`b` WG barrier（不等全局读）；`[条件]` 成立才做；写穿 / 系统级读 = 绕过 cache 直达内存；「有界等待」超时放弃并置错误位。

改动包（点开看；`-` 是叠加前的行，`+` 是换成的行，空格开头的是上下文，`…` 是中间略去的行，`~ 「a」→「b」` 把各行里的 a 换成 b）：

<details><summary>Ⓐ 常量 · 4 张卡（Qwen TP4、DS、MTP，含 DP）：W = 4，lane 16s + c 的 s = 0–3、64 个 lane 都用上；发给另 3 张卡、轮询另 3 张卡的 48 格、4 份相加</summary>

```diff
~ 「W = 2 张卡；」→「W = 4 张卡；」
~ 「（s = 0、1，c = 0–15）管第 s 号卡的通道 c；lane 32–63 不收不发」→「（s = 0–3，c = 0–15）管第 s 号卡的通道 c，64 个 lane 都用上」
~ 「与 2 张卡的 inbox 地址」→「与 4 张卡的 inbox 地址」
~ 「（只发给另一张卡）」→「（发给另 3 张卡）」
~ 「另一张卡发来的 16 格」→「另 3 张卡发来的 48 格」
~ 「2 份按卡号序 f32 相加（本卡那份在寄存器，另一份从 lane 16s + c 取）」→「4 份按卡号序 f32 相加（本卡那份在寄存器，另 3 份从 lane 16s + c 取）」
```

</details>

<details><summary>Ⓑ 槽对版 · 槽对 Down（3.4 B）的末步：一个 WG 只有一个 N16 块（16 个通道），由 wave 0 交换；每个 wave 的 partial 先把列 n 与 n+8 相加</summary>

```diff
~ 「一个 WG = 1 个 token × 32 个通道（2 个 N16 块），wave 0、1 各交换一个」→「一个 WG = 1 个 token × 16 个通道（1 个 N16 块），wave 0 交换」
~ 「→ 交换的 wave：wave 0、1 各一个 N16 块」→「→ 交换的 wave：wave 0（本 WG 只有一个 N16 块）」
~ 「读 LDS 里各 wave 的 partial，」→「读 LDS 里各 wave 的 partial，每个 wave 先把列 n 与 n+8 相加，再」
```

</details>

<details><summary>Ⓒ 只送到 home 卡 · DP（#3，4 张卡）：非 home 卡只把 partial 写穿到 token 的 home 卡，不收、不写；home 卡收齐另 3 张卡的后相加、写 out</summary>

```diff
- → [s ≠ 本卡] lane 16s + c 把通道 c 写穿到第 s 号卡 inbox 里「本卡」的格（发给另 3 张卡）
+ → [s 是 token 的 home 卡、本卡不是] lane 16s + c 把通道 c 写穿到 home 卡 inbox 里「本卡」的格（home 卡自己不发）
~ 「→ 轮询本卡 inbox」→「→ [本卡是 home] 轮询本卡 inbox」
~ 「→ 收到的格写回哨兵」→「→ [本卡是 home] 收到的格写回哨兵」
~ 「→ 舍入 bf16 → lane < 16 写 out」→「→ 舍入 bf16 → [本卡是 home] lane < 16 写 out」
```

</details>

- **关键设计**：一个 kernel 替代 Down + all-reduce（DP：reduce-scatter），交换没舍入的 f32、只舍入一次：0.89–0.94×（Qwen TP2 M1–4，对单卡 decode + custom all-reduce）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 交换不用 LDS；一个 wave 里每 16 个 lane 管一张卡。
- 对照（单卡 op 的 decode kernel + 单独 custom all-reduce，README 第 4 节 bench）：Qwen TP2 M1–4 0.89–0.94×，混合版（DS M1–2、MTP M1–4）0.92–0.994×；提交信息另记 TP2 32 行 0.97×（32 行在现在的 decode 上限之外）。
- lane `16s + c` 管第 `s` 张卡的通道 `c`；`inbox` 按最多 32 行开（DS 5.2 MB，两套），decode 上限由 1.4 定。
- 读奇偶位、错误位与地址的标量读夹在读 LDS 里各 wave partial 的那批读下面，不放在 kernel 开头：放开头会让槽对版的寄存器在部分形状上跨过一个占用档。
- 不会死锁：每个 WG 先发后等、只等各卡同号的 WG（同一 token、同一组通道），加上按 XCD 编号派发（2.4）。

</details>

#### B. 路由求和与跨卡求和合一

- **用在哪**：#6（DS / MTP 的 AR，`M ≤ 1024`）、#7（DP，`M_r` 2–25）的 ⑤，标签 `a8w4_moesum_{ar,rs}_lamport`。
- **输入 → 输出**：bf16 `routes`、`loc` `[M, 槽列]` → bf16 `out`（AR 各卡全部 `[M, H]`；DP home 卡自己的 `[M_r, H]`）。
- **任务划分**（每个变体行下面是它各模型的完整流程，点开看；标题写在流水线主路径上叠了哪些改动包）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td><code>moesum_{ar,rs}_lamport</code></td><td>#6（DS / MTP 的 AR，M ≤ 1024）、#7（DP，<code>M_r</code> 2–25）</td><td>8（wave 上限）</td><td>40–41 → 8</td><td>0</td><td>编号连续的 4 个单元，多为 1 个 token × 2048 通道</td><td>4</td><td>1 → 8</td><td>1×4</td><td>一个单元 = 一个 token 的 512 个通道（wave <code>i</code> 管第 <code>i</code> 个），每 lane 8 个</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS AR（#6，M7–1024） · 主路径</summary><pre>常量：H = 5120 = 每个 token 10 个单元 × 512 通道（lane l 管单元里的通道 8l … 8l+7，16 B）；W = 4；槽列 7（6 个 routed + shared）
      一个 WG 4 个 wave 管单元 4w … 4w+3（w = WG 号）：wave i 管单元 u = 4w + i，即 token t = ⌊u/10⌋ 的第 u − 10t 段；grid = ⌈10M/4⌉，不循环
      inbox、landing 各两套，parity[u] 选本次用哪套
[u ≥ 10M] 整个 wave 跳过下面全部
读 parity[u]、错误位、4 张卡的 inbox 与 landing 地址 | 读 loc 第 t 行（lane k 读槽 k）→ 等 loc
for k = 0 … 6（槽 k；编译期展开）
  取槽 k 的 routes 行号 → [行号 ≥ 0] 发读这一行本单元的 16 B / lane（7 个读一起在途）
→ 等 → 7 个槽按槽号序 f32 相加 → 舍入 bf16 → 恰为哨兵的半字换成另一个 NaN（发出去的和自己用的是同一份）
owner（u % 4 号卡）
  轮询本卡 inbox 里其余 3 张卡的格（系统级读）到没有哨兵半字（有界等待）
  → 写回哨兵 → [超时] lane 0 置求和错误位
  → 4 份按卡号序 f32 相加（本卡那份在寄存器）→ 舍入 bf16 → 再换掉哨兵半字 → 写本卡 out
  → 写穿其余 3 张卡的 landing
非 owner
  写穿 owner 的 inbox 里「本卡」的格
  → 轮询本卡 landing 到没有哨兵（有界等待）→ 写回哨兵 → 写本卡 out → [超时] 置错误位
→ lane 0 翻转 parity[u]</pre></details><details><summary>完整流程 · MTP AR（#6，M7–1024） · 主路径 + Ⓐ MTP 常量</summary><pre>常量：H = 5120 = 每个 token 10 个单元 × 512 通道（lane l 管单元里的通道 8l … 8l+7，16 B）；W = 4；槽列 4（3 个 routed + shared） ◀Ⓐ
      一个 WG 4 个 wave 管单元 4w … 4w+3（w = WG 号）：wave i 管单元 u = 4w + i，即 token t = ⌊u/10⌋ 的第 u − 10t 段；grid = ⌈10M/4⌉，不循环
      inbox、landing 各两套，parity[u] 选本次用哪套
[u ≥ 10M] 整个 wave 跳过下面全部
读 parity[u]、错误位、4 张卡的 inbox 与 landing 地址 | 读 loc 第 t 行（lane k 读槽 k）→ 等 loc
for k = 0 … 3（槽 k；编译期展开） ◀Ⓐ
  取槽 k 的 routes 行号 → [行号 ≥ 0] 发读这一行本单元的 16 B / lane（4 个读一起在途） ◀Ⓐ
→ 等 → 4 个槽按槽号序 f32 相加 → 舍入 bf16 → 恰为哨兵的半字换成另一个 NaN（发出去的和自己用的是同一份） ◀Ⓐ
owner（u % 4 号卡）
  轮询本卡 inbox 里其余 3 张卡的格（系统级读）到没有哨兵半字（有界等待）
  → 写回哨兵 → [超时] lane 0 置求和错误位
  → 4 份按卡号序 f32 相加（本卡那份在寄存器）→ 舍入 bf16 → 再换掉哨兵半字 → 写本卡 out
  → 写穿其余 3 张卡的 landing
非 owner
  写穿 owner 的 inbox 里「本卡」的格
  → 轮询本卡 landing 到没有哨兵（有界等待）→ 写回哨兵 → 写本卡 out → [超时] 置错误位
→ lane 0 翻转 parity[u]</pre></details><details><summary>完整流程 · DS DP（#7，M_r 2–25） · 主路径 + Ⓑ 只送到 home 卡</summary><pre>常量：H = 5120 = 每个 token 10 个单元 × 512 通道（lane l 管单元里的通道 8l … 8l+7，16 B）；W = 4；槽列 7（6 个 routed + shared）
      一个 WG 4 个 wave 管单元 4w … 4w+3（w = WG 号）：wave i 管单元 u = 4w + i，即 token t = ⌊u/10⌋ 的第 u − 10t 段；grid = ⌈10M/4⌉ = 10·M_r（M = 4·M_r），不循环 ◀Ⓑ
      inbox 两套（不用 landing），parity[u] 选本次用哪套 ◀Ⓑ
[u ≥ 10M] 整个 wave 跳过下面全部
读 parity[u]、错误位、4 张卡的 inbox 地址 | 读 loc 第 t 行（lane k 读槽 k）→ 等 loc ◀Ⓑ
for k = 0 … 6（槽 k；编译期展开）
  取槽 k 的 routes 行号 → [行号 ≥ 0] 发读这一行本单元的 16 B / lane（7 个读一起在途）
→ 等 → 7 个槽按槽号序 f32 相加 → 舍入 bf16 → 恰为哨兵的半字换成另一个 NaN（发出去的和自己用的是同一份）
owner（token 的 home 卡，即 ⌊t / M_r⌋ 号卡） ◀Ⓑ
  轮询本卡 inbox 里其余 3 张卡的格（系统级读）到没有哨兵半字（有界等待）
  → 写回哨兵 → [超时] lane 0 置求和错误位
  → 4 份按卡号序 f32 相加（本卡那份在寄存器）→ 舍入 bf16 → 写本卡 out 里这个 token 的行（第 t − 卡号·M_r 行） ◀Ⓑ
非 owner
  写穿 owner 的 inbox 里「本卡」的格
→ lane 0 翻转 parity[u]</pre></details><details><summary>完整流程 · MTP DP（#7，M_r 2–25） · 主路径 + Ⓐ MTP 常量 + Ⓑ 只送到 home 卡</summary><pre>常量：H = 5120 = 每个 token 10 个单元 × 512 通道（lane l 管单元里的通道 8l … 8l+7，16 B）；W = 4；槽列 4（3 个 routed + shared） ◀Ⓐ
      一个 WG 4 个 wave 管单元 4w … 4w+3（w = WG 号）：wave i 管单元 u = 4w + i，即 token t = ⌊u/10⌋ 的第 u − 10t 段；grid = ⌈10M/4⌉ = 10·M_r（M = 4·M_r），不循环 ◀Ⓑ
      inbox 两套（不用 landing），parity[u] 选本次用哪套 ◀Ⓑ
[u ≥ 10M] 整个 wave 跳过下面全部
读 parity[u]、错误位、4 张卡的 inbox 地址 | 读 loc 第 t 行（lane k 读槽 k）→ 等 loc ◀Ⓑ
for k = 0 … 3（槽 k；编译期展开） ◀Ⓐ
  取槽 k 的 routes 行号 → [行号 ≥ 0] 发读这一行本单元的 16 B / lane（4 个读一起在途） ◀Ⓐ
→ 等 → 4 个槽按槽号序 f32 相加 → 舍入 bf16 → 恰为哨兵的半字换成另一个 NaN（发出去的和自己用的是同一份） ◀Ⓐ
owner（token 的 home 卡，即 ⌊t / M_r⌋ 号卡） ◀Ⓑ
  轮询本卡 inbox 里其余 3 张卡的格（系统级读）到没有哨兵半字（有界等待）
  → 写回哨兵 → [超时] lane 0 置求和错误位
  → 4 份按卡号序 f32 相加（本卡那份在寄存器）→ 舍入 bf16 → 写本卡 out 里这个 token 的行（第 t − 卡号·M_r 行） ◀Ⓑ
非 owner
  写穿 owner 的 inbox 里「本卡」的格
→ lane 0 翻转 parity[u]</pre></details></td></tr>
</tbody>
</table>

  - grid = ⌈`M·H`/512/4⌉：单元总数 ÷ 4。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | DS M1024 | (2560, 1, 1) | 2560 | 32 | 4 |
  | DS M8 | (20, 1, 1) | 20 | 0.25 | 1 |

  - 单元按 token 主序编号（每个 token `H`/512 个），跨过 token 边界时一个 WG 的后几个单元属于下一个 token；单元按编号轮流分给各卡当 owner（DP 为 home 卡）。
- **数据放置**：bf16 的 `inbox` 与 `landing`，都是两套、数据即旗，每个单元一个奇偶位；不用 LDS、没有 barrier。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；一个 wave 管一个单元：一个 token 的 512 个通道，每 lane 8 个。下图是主路径：DS 的 AR（#6，槽列 7），各卡的和由 owner 加好再广播；其他模型、变体 = 主路径 + 改动包（图下的折叠，按字母顺序叠加），各自的完整流程嵌在任务划分表里它那一行下面）：

```text
常量：H = 5120 = 每个 token 10 个单元 × 512 通道（lane l 管单元里的通道 8l … 8l+7，16 B）；W = 4；槽列 7（6 个 routed + shared）
      一个 WG 4 个 wave 管单元 4w … 4w+3（w = WG 号）：wave i 管单元 u = 4w + i，即 token t = ⌊u/10⌋ 的第 u − 10t 段；grid = ⌈10M/4⌉，不循环
      inbox、landing 各两套，parity[u] 选本次用哪套
[u ≥ 10M] 整个 wave 跳过下面全部
读 parity[u]、错误位、4 张卡的 inbox 与 landing 地址 | 读 loc 第 t 行（lane k 读槽 k）→ 等 loc
for k = 0 … 6（槽 k；编译期展开）
  取槽 k 的 routes 行号 → [行号 ≥ 0] 发读这一行本单元的 16 B / lane（7 个读一起在途）
→ 等 → 7 个槽按槽号序 f32 相加 → 舍入 bf16 → 恰为哨兵的半字换成另一个 NaN（发出去的和自己用的是同一份）
owner（u % 4 号卡）
  轮询本卡 inbox 里其余 3 张卡的格（系统级读）到没有哨兵半字（有界等待）
  → 写回哨兵 → [超时] lane 0 置求和错误位
  → 4 份按卡号序 f32 相加（本卡那份在寄存器）→ 舍入 bf16 → 再换掉哨兵半字 → 写本卡 out
  → 写穿其余 3 张卡的 landing
非 owner
  写穿 owner 的 inbox 里「本卡」的格
  → 轮询本卡 landing 到没有哨兵（有界等待）→ 写回哨兵 → 写本卡 out → [超时] 置错误位
→ lane 0 翻转 parity[u]
```

记号：`for k = 0 … 6` 循环、循环体缩进；`→` 必要先后；`|` 穿插、不定顺序；「等 X」用前等读 X 到达；`[条件]` 成立才做；写穿 / 系统级读 = 绕过 cache 直达内存；「有界等待」超时放弃并置错误位。

改动包（点开看；`-` 是叠加前的行，`+` 是换成的行，空格开头的是上下文，`…` 是中间略去的行，`~ 「a」→「b」` 把各行里的 a 换成 b）：

<details><summary>Ⓐ MTP 常量 · MTP（#6、#7）：槽列 4（3 个 routed + shared），每个单元 4 个 routes 读</summary>

```diff
~ 「槽列 7（6 个 routed + shared）」→「槽列 4（3 个 routed + shared）」
~ 「for k = 0 … 6」→「for k = 0 … 3」
~ 「7 个读一起在途」→「4 个读一起在途」
~ 「→ 等 → 7 个槽」→「→ 等 → 4 个槽」
```

</details>

<details><summary>Ⓑ 只送到 home 卡 · DP（#7）：owner 是 token 的 home 卡，只写自己的 out、不广播；非 owner 只发、不收</summary>

```diff
~ 「grid = ⌈10M/4⌉」→「grid = ⌈10M/4⌉ = 10·M_r（M = 4·M_r）」
~ 「inbox、landing 各两套」→「inbox 两套（不用 landing）」
~ 「4 张卡的 inbox 与 landing 地址」→「4 张卡的 inbox 地址」
~ 「owner（u % 4 号卡）」→「owner（token 的 home 卡，即 ⌊t / M_r⌋ 号卡）」
~ 「→ 舍入 bf16 → 再换掉哨兵半字 → 写本卡 out」→「→ 舍入 bf16 → 写本卡 out 里这个 token 的行（第 t − 卡号·M_r 行）」
-   → 写穿其余 3 张卡的 landing
  …
-   → 轮询本卡 landing 到没有哨兵（有界等待）→ 写回哨兵 → 写本卡 out → [超时] 置错误位
```

</details>

- **关键设计**：一个 kernel 替代「按 token 加 `routes`」+ all-reduce（DP：reduce-scatter），用数据即旗一趟往返：0.97–0.99×（对 all-reduce）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 沿用 aiter custom all-reduce 的做法：只推数据，没有旗、fence、barrier；比「路由求和 + 单独 all-reduce」快 1–5%。
- 这个大小上 aiter 的 custom all-reduce（数据即旗）快过 `reduce_flag` / `Down_tp`：它们单独的旗多一趟跨卡往返。AR 1024 行内也快过融进 Down（0.98–0.99×，M1536 1.014×，1.4）。
- owner 每次轮询看全部期望的包。
- 不会死锁：一个 wave 只等各卡同一单元的 wave，它们都先发后等。
- 代价：缓冲按数据量开两套，每卡 `2 × (W+1) × M·H·2` 字节（`inbox` 每个来源卡一份、`landing` 一份）：DS AR M1024 约 105 MB。
- 超时后晚到的卡读 owner 已发的和、不等也不置位，该次结果不保证（集体重置后恢复）。
- 两套缓冲够用的前提：AR 要单元数 `M·H/512 ≥ W`；DP 要 `M_r ≥ 1`（2.4）。

</details>

#### C. Down 之后单独规约

- **用在哪**：#5（Qwen TP4 M205–384）的 ⑤ 用 `a8w4_ar_flag`；#8（DP stream 档、输出 ≥ 1 MiB）的 ⑤ 用 `a8w4_moesum_rs_flag`。
- **输入 → 输出**：#5：Down 已原子加好的本卡 bf16 `out`；#8：bf16 `routes`、`loc` → bf16 `out`（#5 各卡全部行；#8 home 卡自己的 `[M_r, H]`）。
- **任务划分**（每个变体行下面是它各模型的完整流程，点开看；标题写在流水线主路径上叠了哪些改动包；两个 kernel 共用一行，各模型一个完整流程）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td><code>ar_flag</code> / <code>moesum_rs_flag</code></td><td>#5（Qwen TP4 M205–384）/ #8（DP stream 档，输出 ≥ 1 MiB）</td><td>7（SGPR）</td><td>54–56 → 8（SGPR 106 → 7）</td><td>0</td><td>一个 tile = 1 个 token × <code>H</code>（白名单的 tile 都是 1 个 token）</td><td>4</td><td>1 → 7</td><td>1×4</td><td>轮流取 tile 里的单元（wave <code>i</code> 取第 <code>i</code>、<code>i + 4</code>、… 个；单元 = 一个 token 的 512 个通道）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen TP4 的 ar_flag（#5，M205–384） · 主路径</summary><pre>常量：H = 2560 = 每个 token 5 个单元 × 512 通道（lane l 管单元里的通道 8l … 8l+7，16 B）；W = 4
      tile = 1 个 token（M &lt; 1024）= 5 个单元；tile 数 = M，tile 的 owner = tile % 4 号卡；grid = tile 数，w = WG 号
      4 个 wave 分一个 tile 的 5 个单元：wave i 管单元 i、i + 4（单元 4 只在 wave 0）
for tile = w … M − 1，每次加 grid（运行时循环；grid = M，所以每个 WG 只做 tile w）
  读本 tile 的 epoch（本次值 = 存的 + 1）
  for j = 0 … 1（单元 i + 4j；编译期展开，之间有调度屏障）
    [i + 4j ≤ 4] 发读本卡 out 里这一单元（Down 已原子加好的本卡 partial；读都在途，用到时才等）
  owner（tile % 4 = 本卡）
    wave 0 轮询本卡旗里其余 3 张卡的 RS 到本次 epoch（有界等待；超时记中毒）→ b
    for j = 0 … 1
      [i + 4j ≤ 4] 系统级读本卡 inbox 里其余 3 张卡送来的这一单元（本卡那份在寄存器）→ 按卡号序 f32 相加 → 舍入 bf16
        → 写本卡 out → 写穿其余 3 张卡的 landing
    → 等写落地 → b → 线程 0 在其余 3 张卡置 AG = epoch（中毒时带中毒位）→ 线程 0 存回 epoch
  非 owner
    for j = 0 … 1
      [i + 4j ≤ 4] 写穿 owner 的 inbox 里「本卡」的格
    → 等写落地 → b → 线程 0 在 owner 置 RS = epoch（epoch 第二遍才存回）
for tile = w … M − 1，每次加 grid（第二遍，同样只做 tile w）
  [owner 不是本卡] 读 epoch → wave 0 轮询本卡旗里的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
    for j = 0 … 1
      [i + 4j ≤ 4] 发读 landing 的这一单元（系统级）
    → 再全部写进 out → 线程 0 存回 epoch</pre></details><details><summary>完整流程 · DS 的 moesum_rs_flag（#8，M_r 26–384） · 主路径 + Ⓐ DS / MTP 常量 + Ⓑ 先按 loc 加 routes + Ⓒ home 卡求和</summary><pre>常量：H = 5120 = 每个 token 10 个单元 × 512 通道（lane l 管单元里的通道 8l … 8l+7，16 B）；W = 4；槽列 7（6 个 routed + shared） ◀ⒶⒷ
      tile = 1 个 token（H 5120 时总是 1 个）= 10 个单元；tile 数 = M = 4·M_r，tile 管 token (tile % 4)·M_r + ⌊tile/4⌋，owner = tile % 4 号卡 = 它的 home 卡；grid = tile 数，w = WG 号 ◀ⒶⒸ
      4 个 wave 分一个 tile 的 10 个单元：wave i 管单元 i、i + 4、i + 8（单元 8、9 只在 wave 0、1） ◀Ⓐ
for tile = w … M − 1，每次加 grid（运行时循环；grid = M，所以每个 WG 只做 tile w）
  读本 tile 的 epoch（本次值 = 存的 + 1）
  for j = 0 … 2（单元 i + 4j；编译期展开，之间有调度屏障） ◀Ⓐ
    [i + 4j ≤ 9] 读 loc 里这个 token 的一行（lane k 读槽 k）→ 等 ◀Ⓑ
      for k = 0 … 6（槽 k；编译期展开） ◀Ⓑ
        [行号 ≥ 0] 发读槽 k 的 routes 行的这一单元（7 个一起在途） ◀Ⓑ
      → 等 → 按槽号序 f32 相加 → 舍入 bf16 ◀Ⓑ
  owner（tile % 4 = 本卡）
    wave 0 轮询本卡旗里其余 3 张卡的 RS 到本次 epoch（有界等待；超时记中毒）→ b
    for j = 0 … 2 ◀Ⓐ
      [i + 4j ≤ 9] 系统级读本卡 inbox 里其余 3 张卡送来的这一单元（本卡那份在寄存器）→ 按卡号序 f32 相加 → 舍入 bf16 ◀Ⓐ
        → 写本卡 out 的第 token − 卡号·M_r 行（home 卡自己的 [M_r, H]） ◀Ⓒ
    → 等写落地 → b → 线程 0 在其余 3 张卡置 AG = epoch（中毒时带中毒位）→ 线程 0 存回 epoch
  非 owner
    for j = 0 … 2 ◀Ⓐ
      [i + 4j ≤ 9] 写穿 owner 的 inbox 里「本卡」的格 ◀Ⓐ
    → 等写落地 → b → 线程 0 在 owner 置 RS = epoch（epoch 第二遍才存回）
for tile = w … M − 1，每次加 grid（第二遍，同样只做 tile w；只等、不拷） ◀Ⓒ
  [owner 不是本卡] 读 epoch → wave 0 轮询本卡旗里的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
    → 线程 0 存回 epoch ◀Ⓒ</pre></details><details><summary>完整流程 · MTP 的 moesum_rs_flag（#8，M_r 26–341） · 主路径 + Ⓐ DS / MTP 常量 + Ⓑ 先按 loc 加 routes + Ⓒ home 卡求和 + Ⓓ MTP 常量</summary><pre>常量：H = 5120 = 每个 token 10 个单元 × 512 通道（lane l 管单元里的通道 8l … 8l+7，16 B）；W = 4；槽列 4（3 个 routed + shared） ◀ⒶⒷⒹ
      tile = 1 个 token（H 5120 时总是 1 个）= 10 个单元；tile 数 = M = 4·M_r，tile 管 token (tile % 4)·M_r + ⌊tile/4⌋，owner = tile % 4 号卡 = 它的 home 卡；grid = tile 数，w = WG 号 ◀ⒶⒸ
      4 个 wave 分一个 tile 的 10 个单元：wave i 管单元 i、i + 4、i + 8（单元 8、9 只在 wave 0、1） ◀Ⓐ
for tile = w … M − 1，每次加 grid（运行时循环；grid = M，所以每个 WG 只做 tile w）
  读本 tile 的 epoch（本次值 = 存的 + 1）
  for j = 0 … 2（单元 i + 4j；编译期展开，之间有调度屏障） ◀Ⓐ
    [i + 4j ≤ 9] 读 loc 里这个 token 的一行（lane k 读槽 k）→ 等 ◀Ⓑ
      for k = 0 … 3（槽 k；编译期展开） ◀ⒷⒹ
        [行号 ≥ 0] 发读槽 k 的 routes 行的这一单元（4 个一起在途） ◀ⒷⒹ
      → 等 → 按槽号序 f32 相加 → 舍入 bf16 ◀Ⓑ
  owner（tile % 4 = 本卡）
    wave 0 轮询本卡旗里其余 3 张卡的 RS 到本次 epoch（有界等待；超时记中毒）→ b
    for j = 0 … 2 ◀Ⓐ
      [i + 4j ≤ 9] 系统级读本卡 inbox 里其余 3 张卡送来的这一单元（本卡那份在寄存器）→ 按卡号序 f32 相加 → 舍入 bf16 ◀Ⓐ
        → 写本卡 out 的第 token − 卡号·M_r 行（home 卡自己的 [M_r, H]） ◀Ⓒ
    → 等写落地 → b → 线程 0 在其余 3 张卡置 AG = epoch（中毒时带中毒位）→ 线程 0 存回 epoch
  非 owner
    for j = 0 … 2 ◀Ⓐ
      [i + 4j ≤ 9] 写穿 owner 的 inbox 里「本卡」的格 ◀Ⓐ
    → 等写落地 → b → 线程 0 在 owner 置 RS = epoch（epoch 第二遍才存回）
for tile = w … M − 1，每次加 grid（第二遍，同样只做 tile w；只等、不拷） ◀Ⓒ
  [owner 不是本卡] 读 epoch → wave 0 轮询本卡旗里的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
    → 线程 0 存回 epoch ◀Ⓒ</pre></details></td></tr>
</tbody>
</table>

  - grid = tile 数：一个 WG 一个 tile。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP4 M256 | (256, 1, 1) | 256 | 3.2 | 1 |
  | DS DP `M_r` 32 | (128, 1, 1) | 128 = 4 × 32 | 1.6 | 1 |

  - 各卡把 partial（#8 先按 `loc` 加 `routes`）送到 owner → owner 相加 → 广播（DP 不广播）；tile 按编号轮流分给各卡当 owner（DP 归 home）；`H` 2560 的 tile 有 5 个单元，wave 0 取两个。
- **数据放置**：不用 LDS；每个 tile 两面 epoch 旗：RS = 某卡的 partial 已进 owner 的 `inbox`，AG = owner 的和已进各卡 `landing`。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；一个 WG 一次一个 tile，4 个 wave 分摊 tile 里「token × 512 通道」的单元。下图是主路径：#5 的 `ar_flag`（Qwen TP4 AR，Down 已原子加进本卡 `out`）；#8 的 `moesum_rs_flag` = 主路径 + 改动包（图下的折叠，按字母顺序叠加），各自的完整流程嵌在任务划分表里那一行下面）：

```text
常量：H = 2560 = 每个 token 5 个单元 × 512 通道（lane l 管单元里的通道 8l … 8l+7，16 B）；W = 4
      tile = 1 个 token（M < 1024）= 5 个单元；tile 数 = M，tile 的 owner = tile % 4 号卡；grid = tile 数，w = WG 号
      4 个 wave 分一个 tile 的 5 个单元：wave i 管单元 i、i + 4（单元 4 只在 wave 0）
for tile = w … M − 1，每次加 grid（运行时循环；grid = M，所以每个 WG 只做 tile w）
  读本 tile 的 epoch（本次值 = 存的 + 1）
  for j = 0 … 1（单元 i + 4j；编译期展开，之间有调度屏障）
    [i + 4j ≤ 4] 发读本卡 out 里这一单元（Down 已原子加好的本卡 partial；读都在途，用到时才等）
  owner（tile % 4 = 本卡）
    wave 0 轮询本卡旗里其余 3 张卡的 RS 到本次 epoch（有界等待；超时记中毒）→ b
    for j = 0 … 1
      [i + 4j ≤ 4] 系统级读本卡 inbox 里其余 3 张卡送来的这一单元（本卡那份在寄存器）→ 按卡号序 f32 相加 → 舍入 bf16
        → 写本卡 out → 写穿其余 3 张卡的 landing
    → 等写落地 → b → 线程 0 在其余 3 张卡置 AG = epoch（中毒时带中毒位）→ 线程 0 存回 epoch
  非 owner
    for j = 0 … 1
      [i + 4j ≤ 4] 写穿 owner 的 inbox 里「本卡」的格
    → 等写落地 → b → 线程 0 在 owner 置 RS = epoch（epoch 第二遍才存回）
for tile = w … M − 1，每次加 grid（第二遍，同样只做 tile w）
  [owner 不是本卡] 读 epoch → wave 0 轮询本卡旗里的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
    for j = 0 … 1
      [i + 4j ≤ 4] 发读 landing 的这一单元（系统级）
    → 再全部写进 out → 线程 0 存回 epoch
```

记号：`for j = 0 … 1` 循环、循环体缩进；`→` 必要先后；`[条件]` 成立才做；`b` WG barrier（不等全局读）；「等写落地」等本 wave 的全局读写全部完成；写穿 / 系统级读 = 绕过 cache 直达内存；「有界等待」超时放弃并置错误位。

改动包（点开看；`-` 是叠加前的行，`+` 是换成的行，空格开头的是上下文，`…` 是中间略去的行，`~ 「a」→「b」` 把各行里的 a 换成 b）：

<details><summary>Ⓐ DS / MTP 常量 · #8 的 DS / MTP：H = 5120 = 每个 token 10 个单元，tile 仍是 1 个 token；wave i 管单元 i、i + 4、i + 8（单元 8、9 只在 wave 0、1）</summary>

```diff
~ 「H = 2560 = 每个 token 5 个单元」→「H = 5120 = 每个 token 10 个单元」
~ 「tile = 1 个 token（M < 1024）= 5 个单元」→「tile = 1 个 token（H 5120 时总是 1 个）= 10 个单元」
~ 「4 个 wave 分一个 tile 的 5 个单元：wave i 管单元 i、i + 4（单元 4 只在 wave 0）」→「4 个 wave 分一个 tile 的 10 个单元：wave i 管单元 i、i + 4、i + 8（单元 8、9 只在 wave 0、1）」
~ 「for j = 0 … 1」→「for j = 0 … 2」
~ 「[i + 4j ≤ 4]」→「[i + 4j ≤ 9]」
```

</details>

<details><summary>Ⓑ 先按 loc 加 routes · #8 的 moesum_rs_flag（数是 DS 的）：Down 按排序行写 routes，本卡的 partial 要先把 token 各槽（7 个）的 routes 行加起来；各单元之间有调度屏障，不交叠</summary>

```diff
~ 「16 B）；W = 4」→「16 B）；W = 4；槽列 7（6 个 routed + shared）」
-     [i + 4j ≤ 9] 发读本卡 out 里这一单元（Down 已原子加好的本卡 partial；读都在途，用到时才等）
+     [i + 4j ≤ 9] 读 loc 里这个 token 的一行（lane k 读槽 k）→ 等
+       for k = 0 … 6（槽 k；编译期展开）
+         [行号 ≥ 0] 发读槽 k 的 routes 行的这一单元（7 个一起在途）
+       → 等 → 按槽号序 f32 相加 → 舍入 bf16
```

</details>

<details><summary>Ⓒ home 卡求和 · DP（#8）：tile 的 owner 是 token 的 home 卡，只写 home 卡自己的行、不写 landing；AG 照发（告诉送出方 partial 已读完，下次调用才能覆盖），第二遍只等、不拷</summary>

```diff
~ 「tile 数 = M，tile 的 owner = tile % 4 号卡」→「tile 数 = M = 4·M_r，tile 管 token (tile % 4)·M_r + ⌊tile/4⌋，owner = tile % 4 号卡 = 它的 home 卡」
-         → 写本卡 out → 写穿其余 3 张卡的 landing
+         → 写本卡 out 的第 token − 卡号·M_r 行（home 卡自己的 [M_r, H]）
  …
~ 「（第二遍，同样只做 tile w）」→「（第二遍，同样只做 tile w；只等、不拷）」
-     for j = 0 … 2
-       [i + 4j ≤ 9] 发读 landing 的这一单元（系统级）
-     → 再全部写进 out → 线程 0 存回 epoch
+     → 线程 0 存回 epoch
```

</details>

<details><summary>Ⓓ MTP 常量 · #8 的 MTP（叠在 Ⓑ 上）：槽列 4（3 个 routed + shared），每个单元 4 个 routes 读</summary>

```diff
~ 「槽列 7（6 个 routed + shared）」→「槽列 4（3 个 routed + shared）」
~ 「for k = 0 … 6」→「for k = 0 … 3」
~ 「7 个一起在途」→「4 个一起在途」
```

</details>

- **关键设计**：Down 后只多一个 kernel，用在 `Down_tp` 摊不开的中等批：Qwen TP4 M256 融进 Down 是 1.05×。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- #8 覆盖 DP stream 档 `M_r` 26–384（MTP 到 341）。寄存器只要 54–56 个，是 SGPR（106 个）把每 SIMD 限在 7 个 wave。
- tile 大小：`M < 1024` 时 1 个 token 一个，否则约 10 KB bf16 一个（`H` 2560 两个 token、5120 一个）。tile 大则寄存器多、在途的 WG 少；约 10 KB 的 tile 在 DS TP4 比 4 个 token 的快 1.5–1.9%。
- DP 不写 `landing`，AG 照发：告诉送出方「你的 partial 我读完了」，下次调用才能覆盖（2.4）。
- 不会死锁：各卡同号 WG 以相同顺序处理相同的 tile，加上按 XCD 编号派发。
- 为什么 DP 的 stream 档不融进 Down：每卡只有 `M_r` 行，X / Y 的开销摊不开（融进 Down 是对照的 1.014–1.059×，`Down → reduce_flag` 是 0.979–0.996×，1.4）。

</details>

#### D. 求和藏进 Down 的 N 段

- **用在哪**：#9–#12（输出大）的 ④ + ⑤，标签 `a8w4_down_stream_bmB_ar`（流式只有 AR）、`a8w4_down_prefill_bm64_{ar,rs}`，后接 `a8w4_down_ar_gather`（DP：`a8w4_down_rs_wait`）。
- **输入 → 输出**：同 3.4 C / D 的 Down，加 `loc` → bf16 `out`（AR 各卡全部行；DP home 卡自己的 `[M_r, H]`）；中间产物 `routes`（Qwen 流式没有：C 原子加进 `out`）、`inbox` / `landing`。
- **任务划分**：

  | 变体 | 用在哪 | 每 CU 几个 WG（受什么限） | 寄存器 → 每 SIMD 最多几个 wave | LDS / WG | WG tile | wave 数 | wave / SIMD（每个 WG → 满载） | 排布 | 每个 wave 管什么 |
  |---|---|---|---|---|---|---|---|---|---|
  | C（计算） | #9、#10 的流式 Down；#11、#12 的 prefill Down | 同 3.4 C / D：stream 1–5、prefill 2–4 | 同 3.4 C / D | 同 3.4 C / D | stream `BM` 行 × 512 通道（每个 wave 4 对 N16 块，逐对算），K 走完；prefill 64 行 × N 段宽（本段 NB 个 N64 块，逐块算；各形状的 NB 见 3.4 D），K 每步 64 | 4 | 1 → 同 3.4 C / D | 1×4 | stream `BM` 行 × 128 通道（4 对，逐对算）；prefill 每个 N64 块里 64 行 × 16 通道（整个 tile 共 64 行 × N 段宽/4 通道） |
  | X（送出） | 同上，插在下一个 N 段的 C 中间 | 同 C（同一个 kernel） | 同 C | 同 C | N 段 q 的第 j 个 X 取 tile j、j + `n_X`、…，共 ⌈(tiles − j) / `n_X`⌉ 个，逐个送出；一个 tile = `TT` 个 token × N 段宽（`TT` × N 段宽/512 个单元），tiles = ⌈M/`TT`⌉（DP 为 4·⌈`M_r`/`TT`⌉）。例 Qwen TP2 M4096 prefill：前 4 个 N 段每个 X 16 个 tile（128 个 token × 512 通道），末 N 段 2 个；DS M2048：16 个 tile（64 个 token × 本段宽），末 N 段 2 个 | 4 | 1 → 同 C | 随 N 段宽：512 通道 4×1、1024 通道 2×2、2048 通道 1×4、1536 通道不成 a×b | 它的每个 tile 里轮流取单元（单元 = 一个 token 的 512 个通道） |
  | Y（相加） | 同上 | 同上 | 同上 | 同上 | 本卡的 tile 每 `G_Y` 个一组，第 j 个 Y 取第 j、j + `n_Y`、… 组，共 ⌈(本卡 tile 数 − `G_Y`·j) / (`G_Y`·`n_Y`)⌉ 组：逐组先等这 `G_Y` 个 tile 的旗，再逐个 tile 相加；本卡 tile 数 = ⌈(tiles − 卡号) / `W`⌉（DP 为 ⌈`M_r`/`TT`⌉）。例 Qwen TP2 M4096 prefill：8 组 = 16 个 tile（128 个 token），末 N 段 1 组；DS M2048：2 组 = 8 个 tile（32 个 token），末 N 段至多 1 组 | 4 | 同上 | 同上 | 同上 |
  | gather | 第二个 kernel：`down_ar_gather` / `down_rs_wait` | 5–8（寄存器） | 7–88 → 5–8 | 0 | 一组 item：item 共 ≥ 2048 个时 4 个相邻的，否则 1 个；item =（N 段，tile）= `TT` 个 token × N 段宽，只拷别卡 owner 加好的（`rs_wait` 只等不拷）；多数 WG 只一组（例 Qwen TP2 M4096 的 4 个 item），少数多一组（见下） | 4 | 1 → 5–8 | 同上 | 同上 |

  - grid = `S` × C 数 + (`S` − 1) × (`n_X` + `n_Y`) + 末 N 段的 X、Y 数：Down 沿 `H` 分 `S` 个 N 段逐段算；WG 按编号启动，把 N 段 `q` 的求和 WG（X 送出、Y 相加）插在 N 段 `q+1` 的计算 WG（C）中间，求和就与下一个 N 段的计算同时进行，只有末 N 段的求和与 gather 露在外面；gather 是第二个 kernel，grid = ⌈item 数 ÷ 每 WG 的 item 数⌉。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M4096（prefill） | (6616, 1, 1) | 6616 = 5 × 1208 个 C + 4 × (32 + 16) + (256 + 128) | 约 83 | 约 28 |
  | 同上的 gather | (640, 1, 1) | 640（2560 个 item，每 WG 4 个） | 8 | 1 |
  | Qwen TP2 M512（流式，`BM` 16） | (4448, 1, 1) | 4448 = 5 × 832 + 4 × (16 + 8) + (128 + 64) | 约 56 | 约 12 |

  - N 段（宽度以 512 通道为单位，取值在 `TUNE`；最多 16 段）：stream 档一律 5 段等宽（Qwen 每段 1、DS / MTP 每段 2）；prefill 的 Qwen TP2 5 段等宽（各 1），Qwen TP4 `M` ≤ 8192 5 段等宽、`M` > 8192 为 2 / 1 / 1 / 1，DS / MTP AR 3 / 3 / 2 / 1 / 1，DS / MTP DP 4 / 3 / 2 / 1。
  - C：同 3.4 C / D。每个 N 段的 C 数 = M 块数的上界 ⌊(M·TOPK + min(E, M·TOPK)·(BM − 1)) / BM⌋（每个 expert 最多多出 BM − 1 行填充；`TOPK` 同 1.2，不含 DS / MTP 的 FP8 shared），取整到 4 的倍数（prefill 按 XCD 分块时取整到 16 的倍数：一批 = 4 个 XCD × 每个 XCD 4 个 M 块）；stream 档一个 C 管 512 个通道，DS / MTP 的 N 段是 1024 通道，每个 M 块 2 个 C（C 数按上式的 2 倍再取整）。
  - X、Y：单元按 token 主序编号，wave `i` 取第 `i`、`i + 4`、… 个，所以 512 通道的 N 段是 tile 的 token 轮流分（4×1），1024 通道是 token 奇偶 × 前后两个 512 通道（2×2），2048 通道是每个 token 的 4 个 512 通道各给一个 wave（1×4），1536 通道（DS / MTP prefill 的 3 × 512）斜着分、不成整齐的排布。每个 N 段的个数 `n_X` / `n_Y`：stream 16 / 8；prefill 的 Qwen TP2 与 DS / MTP 32 / 16，Qwen TP4 64 / 32。末 N 段多得多：stream 128 / 64，prefill 256 / 128。
  - tile：每 `TT` 个 token 一个（DS / MTP 的 prefill 4，其余 8），轮流分给各卡当 owner（DP 归 home）；X 每做完 `G_X` 个 tile 置一次 RS，Y 每次等 `G_Y` 个 tile 的 RS（DS / MTP 的 prefill 8 / 4，其余 4 / 2）。
  - gather：item 共 ≥ 2048 个时一个 WG 管一组 4 个相邻 item，否则 1 个。4 个一组时组按 WG 号步进 grid 分：N 段不等宽时一组不跨 N 段，组数 = N 段数 × ⌈tiles/4⌉，tile 数不是 4 的倍数时比 WG 多 1–3 组，由前几个 WG 再做一组。
- **数据放置**：`routes`、`loc` 在本卡，但 C 与 X 可能在不同 XCD 上，所以也写穿；各卡的 partial 都写进 owner 的 `inbox`；X、Y、gather 不用 LDS。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；图里依次是四种角色，epoch 旗分 RS / AG 两面；`n_C`、`n_X`、`n_Y` = 本 N 段的 C、X、Y 个数，`U` = 本 N 段每个 wave 在一个 tile 里管几个单元，取值在图头「常量：」那几行。下图是主路径：DS 的 AR prefill（#11）；MTP、#10 流式、Qwen、DP = 主路径 + 改动包（变体表下的折叠，按字母顺序叠加，常量包在前），各变体的完整流程嵌在下面变体表里它那一行下面）：

```text
常量：4 张卡；H 5120 分 5 个 N 段：1536 / 1536 / 1024 / 512 / 512 通道
      tile = 4 个 token（tiles = ⌈M / 4⌉ 个，tile t 归卡 t % 4）；每个 token 7 个槽（6 条路由 + shared）
      单元 = 一个 token 的 512 通道（每 lane 8 个）：一个 tile 12 / 12 / 8 / 4 / 4 个，4 个 wave 轮流取，每个 wave U = 3 / 3 / 2 / 1 / 1 个
      每个 N 段 n_C 个 C = M64 块数上界 ⌊(6M + 384 × 63) / 64⌋，取整到 4 的倍数（路由数 6M ≥ 16384 时按 XCD 分块，取整到 16）
      每个 N 段 n_X = 32 个 X、n_Y = 16 个 Y（末 N 段 256 / 128）
C（计算：N 段 q 的第 c 个 C，共 n_C 个）
  3.4 D 的计算体：一个 M64 块 × 本 N 段 24 / 24 / 16 / 8 / 8 个 N64 块（空的 M 块不计算，也照样往下走）
  → 等写落地 → b → 线程 0 给 N 段 q 的完成计数原子加 1（设备级）
X（送出：N 段 q 的第 j 个 X，共 n_X 个）
  wave 0 轮询完成计数：N 段 0 与 N 段 q 都到 n_C（系统级读；有界等待）→ b
    （等 N 段 0：prefill 的 N 段 0 的 C 收尾时写 loc，3.4 D）
  → 读第 0 个 tile 的 loc（系统级；每个（单元, 槽）一个 lane）→ 等 → 逐槽取行号、发读它的 routes 行（系统级；每个单元 7 行）
     | 读第 1 个 tile 的 loc
  → 等全部读（进循环时不留在途）
  for i = 0 … n − 1（n = ⌈(tiles − j) / n_X⌉；第 i 个 tile = tile j + n_X·i，一步走完）
    等本 tile 的行 → 每个单元：7 行按槽号序 f32 相加 → 舍入 bf16
    → 等第 i+1 个 tile 的 loc → 逐槽取行号、发读它的 routes 行 | 读第 i+2 个 tile 的 loc
    → 写穿 owner 的 inbox（每个 wave U 个单元）
    → [i % 8 = 7 或 i = n − 1] 读这批 tile 的 epoch → 等写落地（连带等掉已发的预取读）→ b
       → 线程 t 在这批第 t 个 tile 的 owner 置 RS = epoch
Y（相加：N 段 q 的第 j 个 Y，共 n_Y 个；只管归本卡的 tile，每 4 个一组）
  for g = 0 … n − 1（n = ⌈(本卡 tile 数 − 4j) / (4 n_Y)⌉；第 j + n_Y·g 组）
    读这组的 epoch（每 lane 一个（tile, 来源卡））
    → wave 0 轮询本卡旗里这组每个 tile 的 4 个 RS 到本次 epoch（有界等待；超时记中毒）→ b
    → 发读组里第 0 个 tile 的 4 份 partial（本卡 inbox，系统级；每个 wave U × 4 个读）
    for k = 0 … 3（组里第 k 个 tile；编译期展开）
      等第 k 个 tile 的 4 份 → 每个单元按卡号序 f32 相加 → 舍入 bf16 → [k ≤ 2] 发读第 k+1 个 tile 的 4 份
      → 写本卡 out → 写穿其余 3 张卡的 landing
    → 读 epoch → 等写落地 → b → 线程 t 给组里第 t 个 tile 在其余 3 张卡置 AG = epoch（中毒时带中毒位）→ 存回 epoch
gather（第二个 kernel：item =（N 段, tile），共 5 × tiles 个；一个 WG 管 4 个相邻 item，不到 2048 个（M ≤ 1636）时 1 个）
  WG 0 先把 5 个 N 段的完成计数清零（系统级写）
  for 本 WG 的每组 item（组号 = WG 号、WG 号 + grid、…；多数 WG 只一组）
    读 epoch（跳过归本卡的 tile）→ wave 0 轮询本卡旗里它们的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
    → 先发读 landing 里它们的全部行（系统级；每个 tile 每个 wave U 个单元）→ 再全部写进 out
    → 存回 epoch
```

记号：`for x = a … b` 循环、循环体缩进；`[条件]` 只在条件成立时做（如 `[i % 8 = 7 或 i = n − 1]`）；`b` WG barrier（不等全局读）；「等写落地」等本 wave 的全局读写全部完成；写穿 / 系统级读 = 绕过 cache 直达内存；「有界等待」超时放弃并置错误位。

grid 排列与阶段时间线（`S` 个 N 段，主路径 5 个；`X(q)`、`Y(q)` 插在 `C(q+1)` 的 2/8、6/8 处，即它的前 ⌊n_C / 16⌋ × 4 个、前 ⌊3 n_C / 16⌋ × 4 个 C 之后）：

```text
grid：C(0) | C(1)前 X(0) C(1)中 Y(0) C(1)后 | … | C(S−1)前 X(S−2) C(S−1)中 Y(S−2) C(S−1)后 | X(S−1) Y(S−1)

计算 WG | C(0) ………… | C(1) ………………… | C(2) ………………… | … | C(S−1) ……… |
求和 WG |              | X(0) ……  Y(0) …… | X(1) ……  Y(1) …… | … | X(S−2) Y(S−2) | X(S−1) Y(S−1)（露在外面）|
第二个 kernel                                                                        | gather：等 AG，拷 landing → out |
```

变体表（每个变体行下面是它各模型的完整流程，点开看；标题写在流水线主路径上叠了哪些改动包）：

<table>
<thead><tr><th>变体</th><th>用在哪</th></tr></thead>
<tbody>
<tr><td>DS / MTP，AR</td><td>#10 流式、#11 prefill</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS，AR prefill（#11，M1537 起） · 主路径</summary><pre>常量：4 张卡；H 5120 分 5 个 N 段：1536 / 1536 / 1024 / 512 / 512 通道
      tile = 4 个 token（tiles = ⌈M / 4⌉ 个，tile t 归卡 t % 4）；每个 token 7 个槽（6 条路由 + shared）
      单元 = 一个 token 的 512 通道（每 lane 8 个）：一个 tile 12 / 12 / 8 / 4 / 4 个，4 个 wave 轮流取，每个 wave U = 3 / 3 / 2 / 1 / 1 个
      每个 N 段 n_C 个 C = M64 块数上界 ⌊(6M + 384 × 63) / 64⌋，取整到 4 的倍数（路由数 6M ≥ 16384 时按 XCD 分块，取整到 16）
      每个 N 段 n_X = 32 个 X、n_Y = 16 个 Y（末 N 段 256 / 128）
C（计算：N 段 q 的第 c 个 C，共 n_C 个）
  3.4 D 的计算体：一个 M64 块 × 本 N 段 24 / 24 / 16 / 8 / 8 个 N64 块（空的 M 块不计算，也照样往下走）
  → 等写落地 → b → 线程 0 给 N 段 q 的完成计数原子加 1（设备级）
X（送出：N 段 q 的第 j 个 X，共 n_X 个）
  wave 0 轮询完成计数：N 段 0 与 N 段 q 都到 n_C（系统级读；有界等待）→ b
    （等 N 段 0：prefill 的 N 段 0 的 C 收尾时写 loc，3.4 D）
  → 读第 0 个 tile 的 loc（系统级；每个（单元, 槽）一个 lane）→ 等 → 逐槽取行号、发读它的 routes 行（系统级；每个单元 7 行）
     | 读第 1 个 tile 的 loc
  → 等全部读（进循环时不留在途）
  for i = 0 … n − 1（n = ⌈(tiles − j) / n_X⌉；第 i 个 tile = tile j + n_X·i，一步走完）
    等本 tile 的行 → 每个单元：7 行按槽号序 f32 相加 → 舍入 bf16
    → 等第 i+1 个 tile 的 loc → 逐槽取行号、发读它的 routes 行 | 读第 i+2 个 tile 的 loc
    → 写穿 owner 的 inbox（每个 wave U 个单元）
    → [i % 8 = 7 或 i = n − 1] 读这批 tile 的 epoch → 等写落地（连带等掉已发的预取读）→ b
       → 线程 t 在这批第 t 个 tile 的 owner 置 RS = epoch
Y（相加：N 段 q 的第 j 个 Y，共 n_Y 个；只管归本卡的 tile，每 4 个一组）
  for g = 0 … n − 1（n = ⌈(本卡 tile 数 − 4j) / (4 n_Y)⌉；第 j + n_Y·g 组）
    读这组的 epoch（每 lane 一个（tile, 来源卡））
    → wave 0 轮询本卡旗里这组每个 tile 的 4 个 RS 到本次 epoch（有界等待；超时记中毒）→ b
    → 发读组里第 0 个 tile 的 4 份 partial（本卡 inbox，系统级；每个 wave U × 4 个读）
    for k = 0 … 3（组里第 k 个 tile；编译期展开）
      等第 k 个 tile 的 4 份 → 每个单元按卡号序 f32 相加 → 舍入 bf16 → [k ≤ 2] 发读第 k+1 个 tile 的 4 份
      → 写本卡 out → 写穿其余 3 张卡的 landing
    → 读 epoch → 等写落地 → b → 线程 t 给组里第 t 个 tile 在其余 3 张卡置 AG = epoch（中毒时带中毒位）→ 存回 epoch
gather（第二个 kernel：item =（N 段, tile），共 5 × tiles 个；一个 WG 管 4 个相邻 item，不到 2048 个（M ≤ 1636）时 1 个）
  WG 0 先把 5 个 N 段的完成计数清零（系统级写）
  for 本 WG 的每组 item（组号 = WG 号、WG 号 + grid、…；多数 WG 只一组）
    读 epoch（跳过归本卡的 tile）→ wave 0 轮询本卡旗里它们的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
    → 先发读 landing 里它们的全部行（系统级；每个 tile 每个 wave U 个单元）→ 再全部写进 out
    → 存回 epoch</pre></details><details><summary>完整流程 · MTP，AR prefill（#11，M1366 起） · 主路径 + Ⓒ MTP 常量</summary><pre>常量：4 张卡；H 5120 分 5 个 N 段：1536 / 1536 / 1024 / 512 / 512 通道
      tile = 4 个 token（tiles = ⌈M / 4⌉ 个，tile t 归卡 t % 4）；每个 token 4 个槽（3 条路由 + shared） ◀Ⓒ
      单元 = 一个 token 的 512 通道（每 lane 8 个）：一个 tile 12 / 12 / 8 / 4 / 4 个，4 个 wave 轮流取，每个 wave U = 3 / 3 / 2 / 1 / 1 个
      每个 N 段 n_C 个 C = M64 块数上界 ⌊(3M + 128 × 63) / 64⌋，取整到 4 的倍数（路由数 3M ≥ 16384 时按 XCD 分块，取整到 16） ◀Ⓒ
      每个 N 段 n_X = 32 个 X、n_Y = 16 个 Y（末 N 段 256 / 128）
C（计算：N 段 q 的第 c 个 C，共 n_C 个）
  3.4 D 的计算体：一个 M64 块 × 本 N 段 24 / 24 / 16 / 8 / 8 个 N64 块（空的 M 块不计算，也照样往下走）
  → 等写落地 → b → 线程 0 给 N 段 q 的完成计数原子加 1（设备级）
X（送出：N 段 q 的第 j 个 X，共 n_X 个）
  wave 0 轮询完成计数：N 段 0 与 N 段 q 都到 n_C（系统级读；有界等待）→ b
    （等 N 段 0：prefill 的 N 段 0 的 C 收尾时写 loc，3.4 D）
  → 读第 0 个 tile 的 loc（系统级；每个（单元, 槽）一个 lane）→ 等 → 逐槽取行号、发读它的 routes 行（系统级；每个单元 4 行） ◀Ⓒ
     | 读第 1 个 tile 的 loc
  → 等全部读（进循环时不留在途）
  for i = 0 … n − 1（n = ⌈(tiles − j) / n_X⌉；第 i 个 tile = tile j + n_X·i，一步走完）
    等本 tile 的行 → 每个单元：4 行按槽号序 f32 相加 → 舍入 bf16 ◀Ⓒ
    → 等第 i+1 个 tile 的 loc → 逐槽取行号、发读它的 routes 行 | 读第 i+2 个 tile 的 loc
    → 写穿 owner 的 inbox（每个 wave U 个单元）
    → [i % 8 = 7 或 i = n − 1] 读这批 tile 的 epoch → 等写落地（连带等掉已发的预取读）→ b
       → 线程 t 在这批第 t 个 tile 的 owner 置 RS = epoch
Y（相加：N 段 q 的第 j 个 Y，共 n_Y 个；只管归本卡的 tile，每 4 个一组）
  for g = 0 … n − 1（n = ⌈(本卡 tile 数 − 4j) / (4 n_Y)⌉；第 j + n_Y·g 组）
    读这组的 epoch（每 lane 一个（tile, 来源卡））
    → wave 0 轮询本卡旗里这组每个 tile 的 4 个 RS 到本次 epoch（有界等待；超时记中毒）→ b
    → 发读组里第 0 个 tile 的 4 份 partial（本卡 inbox，系统级；每个 wave U × 4 个读）
    for k = 0 … 3（组里第 k 个 tile；编译期展开）
      等第 k 个 tile 的 4 份 → 每个单元按卡号序 f32 相加 → 舍入 bf16 → [k ≤ 2] 发读第 k+1 个 tile 的 4 份
      → 写本卡 out → 写穿其余 3 张卡的 landing
    → 读 epoch → 等写落地 → b → 线程 t 给组里第 t 个 tile 在其余 3 张卡置 AG = epoch（中毒时带中毒位）→ 存回 epoch
gather（第二个 kernel：item =（N 段, tile），共 5 × tiles 个；一个 WG 管 4 个相邻 item，不到 2048 个（M ≤ 1636）时 1 个）
  WG 0 先把 5 个 N 段的完成计数清零（系统级写）
  for 本 WG 的每组 item（组号 = WG 号、WG 号 + grid、…；多数 WG 只一组）
    读 epoch（跳过归本卡的 tile）→ wave 0 轮询本卡旗里它们的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
    → 先发读 landing 里它们的全部行（系统级；每个 tile 每个 wave U 个单元）→ 再全部写进 out
    → 存回 epoch</pre></details><details><summary>完整流程 · DS，AR 流式（#10，M1025–1536） · 主路径 + Ⓐ DS / MTP 流式常量</summary><pre>常量：4 张卡；H 5120 分 5 个 N 段 × 1024 通道 ◀Ⓐ
      tile = 8 个 token（tiles = ⌈M / 8⌉ 个，tile t 归卡 t % 4）；每个 token 7 个槽（6 条路由 + shared） ◀Ⓐ
      单元 = 一个 token 的 512 通道（每 lane 8 个）：一个 tile 16 个，4 个 wave 轮流取，每个 wave U = 4 个 ◀Ⓐ
      每个 N 段 n_C 个 C = 每个 M 块 2 个：2 × ⌊(6M + 384 × (BM − 1)) / BM⌋，取整到 4 的倍数 ◀Ⓐ
      每个 N 段 n_X = 16 个 X、n_Y = 8 个 Y（末 N 段 128 / 64） ◀Ⓐ
C（计算：N 段 q 的第 c 个 C，共 n_C 个）
  3.4 C 的计算体：M 块 ⌊c / 2⌋（BM 行）× 本 N 段第 c % 2 个 512 通道（空的 M 块不计算，也照样往下走） ◀Ⓐ
  → 等写落地 → b → 线程 0 给 N 段 q 的完成计数原子加 1（设备级）
X（送出：N 段 q 的第 j 个 X，共 n_X 个）
  wave 0 轮询完成计数：N 段 0 与 N 段 q 都到 n_C（系统级读；有界等待）→ b
    （等 N 段 0 是 prefill 要的：那里 N 段 0 的 C 写 loc；流式也等） ◀Ⓐ
  → 读第 0 个 tile 的 loc（系统级；每个（单元, 槽）一个 lane）→ 等 → 逐槽取行号、发读它的 routes 行（系统级；每个单元 7 行）
     | 读第 1 个 tile 的 loc
  → 等全部读（进循环时不留在途）
  for i = 0 … n − 1（n = ⌈(tiles − j) / n_X⌉；第 i 个 tile = tile j + n_X·i，一步走完）
    等本 tile 的行 → 每个单元：7 行按槽号序 f32 相加 → 舍入 bf16
    → 等第 i+1 个 tile 的 loc → 逐槽取行号、发读它的 routes 行 | 读第 i+2 个 tile 的 loc
    → 写穿 owner 的 inbox（每个 wave U 个单元）
    → [i % 4 = 3 或 i = n − 1] 读这批 tile 的 epoch → 等写落地（连带等掉已发的预取读）→ b ◀Ⓐ
       → 线程 t 在这批第 t 个 tile 的 owner 置 RS = epoch
Y（相加：N 段 q 的第 j 个 Y，共 n_Y 个；只管归本卡的 tile，每 2 个一组） ◀Ⓐ
  for g = 0 … n − 1（n = ⌈(本卡 tile 数 − 2j) / (2 n_Y)⌉；第 j + n_Y·g 组） ◀Ⓐ
    读这组的 epoch（每 lane 一个（tile, 来源卡））
    → wave 0 轮询本卡旗里这组每个 tile 的 4 个 RS 到本次 epoch（有界等待；超时记中毒）→ b
    → 发读组里第 0 个 tile 的 4 份 partial（本卡 inbox，系统级；每个 wave U × 4 个读）
    for k = 0 … 1（组里第 k 个 tile；编译期展开） ◀Ⓐ
      等第 k 个 tile 的 4 份 → 每个单元按卡号序 f32 相加 → 舍入 bf16 → [k = 0] 发读第 k+1 个 tile 的 4 份 ◀Ⓐ
      → 写本卡 out → 写穿其余 3 张卡的 landing
    → 读 epoch → 等写落地 → b → 线程 t 给组里第 t 个 tile 在其余 3 张卡置 AG = epoch（中毒时带中毒位）→ 存回 epoch
gather（第二个 kernel：item =（N 段, tile），共 5 × tiles 个，不到 2048 个；一个 WG 管 1 个 item） ◀Ⓐ
  WG 0 先把 5 个 N 段的完成计数清零（系统级写）
  for 本 WG 的每组 item（组号 = WG 号、WG 号 + grid、…；多数 WG 只一组）
    读 epoch（跳过归本卡的 tile）→ wave 0 轮询本卡旗里它们的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
    → 先发读 landing 里它们的全部行（系统级；每个 tile 每个 wave U 个单元）→ 再全部写进 out
    → 存回 epoch</pre></details><details><summary>完整流程 · MTP，AR 流式（#10，M1025–1365） · 主路径 + Ⓐ DS / MTP 流式常量 + Ⓒ MTP 常量</summary><pre>常量：4 张卡；H 5120 分 5 个 N 段 × 1024 通道 ◀Ⓐ
      tile = 8 个 token（tiles = ⌈M / 8⌉ 个，tile t 归卡 t % 4）；每个 token 4 个槽（3 条路由 + shared） ◀ⒶⒸ
      单元 = 一个 token 的 512 通道（每 lane 8 个）：一个 tile 16 个，4 个 wave 轮流取，每个 wave U = 4 个 ◀Ⓐ
      每个 N 段 n_C 个 C = 每个 M 块 2 个：2 × ⌊(3M + 128 × (BM − 1)) / BM⌋，取整到 4 的倍数 ◀ⒶⒸ
      每个 N 段 n_X = 16 个 X、n_Y = 8 个 Y（末 N 段 128 / 64） ◀Ⓐ
C（计算：N 段 q 的第 c 个 C，共 n_C 个）
  3.4 C 的计算体：M 块 ⌊c / 2⌋（BM 行）× 本 N 段第 c % 2 个 512 通道（空的 M 块不计算，也照样往下走） ◀Ⓐ
  → 等写落地 → b → 线程 0 给 N 段 q 的完成计数原子加 1（设备级）
X（送出：N 段 q 的第 j 个 X，共 n_X 个）
  wave 0 轮询完成计数：N 段 0 与 N 段 q 都到 n_C（系统级读；有界等待）→ b
    （等 N 段 0 是 prefill 要的：那里 N 段 0 的 C 写 loc；流式也等） ◀Ⓐ
  → 读第 0 个 tile 的 loc（系统级；每个（单元, 槽）一个 lane）→ 等 → 逐槽取行号、发读它的 routes 行（系统级；每个单元 4 行） ◀Ⓒ
     | 读第 1 个 tile 的 loc
  → 等全部读（进循环时不留在途）
  for i = 0 … n − 1（n = ⌈(tiles − j) / n_X⌉；第 i 个 tile = tile j + n_X·i，一步走完）
    等本 tile 的行 → 每个单元：4 行按槽号序 f32 相加 → 舍入 bf16 ◀Ⓒ
    → 等第 i+1 个 tile 的 loc → 逐槽取行号、发读它的 routes 行 | 读第 i+2 个 tile 的 loc
    → 写穿 owner 的 inbox（每个 wave U 个单元）
    → [i % 4 = 3 或 i = n − 1] 读这批 tile 的 epoch → 等写落地（连带等掉已发的预取读）→ b ◀Ⓐ
       → 线程 t 在这批第 t 个 tile 的 owner 置 RS = epoch
Y（相加：N 段 q 的第 j 个 Y，共 n_Y 个；只管归本卡的 tile，每 2 个一组） ◀Ⓐ
  for g = 0 … n − 1（n = ⌈(本卡 tile 数 − 2j) / (2 n_Y)⌉；第 j + n_Y·g 组） ◀Ⓐ
    读这组的 epoch（每 lane 一个（tile, 来源卡））
    → wave 0 轮询本卡旗里这组每个 tile 的 4 个 RS 到本次 epoch（有界等待；超时记中毒）→ b
    → 发读组里第 0 个 tile 的 4 份 partial（本卡 inbox，系统级；每个 wave U × 4 个读）
    for k = 0 … 1（组里第 k 个 tile；编译期展开） ◀Ⓐ
      等第 k 个 tile 的 4 份 → 每个单元按卡号序 f32 相加 → 舍入 bf16 → [k = 0] 发读第 k+1 个 tile 的 4 份 ◀Ⓐ
      → 写本卡 out → 写穿其余 3 张卡的 landing
    → 读 epoch → 等写落地 → b → 线程 t 给组里第 t 个 tile 在其余 3 张卡置 AG = epoch（中毒时带中毒位）→ 存回 epoch
gather（第二个 kernel：item =（N 段, tile），共 5 × tiles 个，不到 2048 个；一个 WG 管 1 个 item） ◀Ⓐ
  WG 0 先把 5 个 N 段的完成计数清零（系统级写）
  for 本 WG 的每组 item（组号 = WG 号、WG 号 + grid、…；多数 WG 只一组）
    读 epoch（跳过归本卡的 tile）→ wave 0 轮询本卡旗里它们的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
    → 先发读 landing 里它们的全部行（系统级；每个 tile 每个 wave U 个单元）→ 再全部写进 out
    → 存回 epoch</pre></details></td></tr>
<tr><td>Qwen 流式</td><td>#9</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · Qwen TP2 流式（#9，M410–2052） · 主路径 + Ⓓ Qwen 流式常量 + Ⓕ TP2 常量 + Ⓘ 每个 wave 一个单元 + Ⓚ 读本卡 out</summary><pre>常量：2 张卡；H 2560 分 5 个 N 段 × 512 通道 ◀ⒹⒻ
      tile = 8 个 token（tiles = ⌈M / 8⌉ 个，tile t 归卡 t % 2）；C 已把每个 token 的 11 条路由原子加进本卡 out ◀ⒹⒻⓀ
      单元 = 一个 token 的 512 通道（每 lane 8 个）：一个 tile 8 个，4 个 wave 轮流取，每个 wave U = 2 个 ◀Ⓓ
      每个 N 段 n_C 个 C = M 块数上界 ⌊(11M + 513 × (BM − 1)) / BM⌋，取整到 4 的倍数 ◀Ⓓ
      每个 N 段 n_X = 16 个 X、n_Y = 8 个 Y（末 N 段 128 / 64） ◀Ⓓ
C（计算：N 段 q 的第 c 个 C，共 n_C 个）
  3.4 C 的计算体：M 块 c（BM 行）× 本 N 段 512 通道（原子加进本卡 out；空的 M 块不计算，也照样往下走） ◀ⒹⓀ
  → 等写落地 → b → 线程 0 给 N 段 q 的完成计数原子加 1（设备级）
X（送出：N 段 q 的第 j 个 X，共 n_X 个）
  wave 0 轮询完成计数：N 段 0 与 N 段 q 都到 n_C（系统级读；有界等待）→ b
    （等 N 段 0 是 prefill 要的：那里 N 段 0 的 C 写 loc；流式也等） ◀Ⓓ
  → 发读第 0 个 tile 第 0 步在本卡 out 里的行（系统级；没有 loc） ◀Ⓚ
  → 等全部读（进循环时不留在途）
  for i = 0 … n − 1（n = ⌈(tiles − j) / n_X⌉；第 i 个 tile = tile j + n_X·i，分 U 步） ◀Ⓘ
    for s = 0 … U − 1（第 s 步 = 每个 wave 的第 s 个单元；编译期展开） ◀Ⓘ
      等本步的行（本卡 out 里的行就是本卡的 partial，不用加） ◀Ⓚ
      → [s &lt; U − 1] 发读本 tile 第 s+1 步在本卡 out 里的行 ◀ⒾⓀ
      → [s = U − 1] 发读第 i+1 个 tile 第 0 步在本卡 out 里的行 ◀Ⓚ
      → 写穿 owner 的 inbox（本步的单元） ◀Ⓘ
    → [i % 4 = 3 或 i = n − 1] 读这批 tile 的 epoch → 等写落地（连带等掉已发的预取读）→ b ◀Ⓓ
       → 线程 t 在这批第 t 个 tile 的 owner 置 RS = epoch
Y（相加：N 段 q 的第 j 个 Y，共 n_Y 个；只管归本卡的 tile，每 2 个一组） ◀Ⓓ
  for g = 0 … n − 1（n = ⌈(本卡 tile 数 − 2j) / (2 n_Y)⌉；第 j + n_Y·g 组） ◀Ⓓ
    读这组的 epoch（每 lane 一个（tile, 来源卡））
    → wave 0 轮询本卡旗里这组每个 tile 的 2 个 RS 到本次 epoch（有界等待；超时记中毒）→ b ◀Ⓕ
    → 发读组里第 0 个 tile 的 2 份 partial（本卡 inbox，系统级；每个 wave U × 2 个读） ◀Ⓕ
    for k = 0 … 1（组里第 k 个 tile；编译期展开） ◀Ⓓ
      等第 k 个 tile 的 2 份 → 每个单元按卡号序 f32 相加 → 舍入 bf16 → [k = 0] 发读第 k+1 个 tile 的 2 份 ◀ⒹⒻ
      → 写本卡 out → 写穿其余 1 张卡的 landing ◀Ⓕ
    → 读 epoch → 等写落地 → b → 线程 t 给组里第 t 个 tile 在其余 1 张卡置 AG = epoch（中毒时带中毒位）→ 存回 epoch ◀Ⓕ
gather（第二个 kernel：item =（N 段, tile），共 5 × tiles 个，不到 2048 个；一个 WG 管 1 个 item） ◀Ⓓ
  WG 0 先把 5 个 N 段的完成计数清零（系统级写）
  for 本 WG 的每组 item（组号 = WG 号、WG 号 + grid、…；多数 WG 只一组）
    读 epoch（跳过归本卡的 tile）→ wave 0 轮询本卡旗里它们的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
    → 先发读 landing 里它们的全部行（系统级；每个 tile 每个 wave U 个单元）→ 再全部写进 out
    → 存回 epoch</pre></details><details><summary>完整流程 · Qwen TP4 流式（#9，M385–2611） · 主路径 + Ⓓ Qwen 流式常量 + Ⓘ 每个 wave 一个单元 + Ⓚ 读本卡 out</summary><pre>常量：4 张卡；H 2560 分 5 个 N 段 × 512 通道 ◀Ⓓ
      tile = 8 个 token（tiles = ⌈M / 8⌉ 个，tile t 归卡 t % 4）；C 已把每个 token 的 11 条路由原子加进本卡 out ◀ⒹⓀ
      单元 = 一个 token 的 512 通道（每 lane 8 个）：一个 tile 8 个，4 个 wave 轮流取，每个 wave U = 2 个 ◀Ⓓ
      每个 N 段 n_C 个 C = M 块数上界 ⌊(11M + 513 × (BM − 1)) / BM⌋，取整到 4 的倍数 ◀Ⓓ
      每个 N 段 n_X = 16 个 X、n_Y = 8 个 Y（末 N 段 128 / 64） ◀Ⓓ
C（计算：N 段 q 的第 c 个 C，共 n_C 个）
  3.4 C 的计算体：M 块 c（BM 行）× 本 N 段 512 通道（原子加进本卡 out；空的 M 块不计算，也照样往下走） ◀ⒹⓀ
  → 等写落地 → b → 线程 0 给 N 段 q 的完成计数原子加 1（设备级）
X（送出：N 段 q 的第 j 个 X，共 n_X 个）
  wave 0 轮询完成计数：N 段 0 与 N 段 q 都到 n_C（系统级读；有界等待）→ b
    （等 N 段 0 是 prefill 要的：那里 N 段 0 的 C 写 loc；流式也等） ◀Ⓓ
  → 发读第 0 个 tile 第 0 步在本卡 out 里的行（系统级；没有 loc） ◀Ⓚ
  → 等全部读（进循环时不留在途）
  for i = 0 … n − 1（n = ⌈(tiles − j) / n_X⌉；第 i 个 tile = tile j + n_X·i，分 U 步） ◀Ⓘ
    for s = 0 … U − 1（第 s 步 = 每个 wave 的第 s 个单元；编译期展开） ◀Ⓘ
      等本步的行（本卡 out 里的行就是本卡的 partial，不用加） ◀Ⓚ
      → [s &lt; U − 1] 发读本 tile 第 s+1 步在本卡 out 里的行 ◀ⒾⓀ
      → [s = U − 1] 发读第 i+1 个 tile 第 0 步在本卡 out 里的行 ◀Ⓚ
      → 写穿 owner 的 inbox（本步的单元） ◀Ⓘ
    → [i % 4 = 3 或 i = n − 1] 读这批 tile 的 epoch → 等写落地（连带等掉已发的预取读）→ b ◀Ⓓ
       → 线程 t 在这批第 t 个 tile 的 owner 置 RS = epoch
Y（相加：N 段 q 的第 j 个 Y，共 n_Y 个；只管归本卡的 tile，每 2 个一组） ◀Ⓓ
  for g = 0 … n − 1（n = ⌈(本卡 tile 数 − 2j) / (2 n_Y)⌉；第 j + n_Y·g 组） ◀Ⓓ
    读这组的 epoch（每 lane 一个（tile, 来源卡））
    → wave 0 轮询本卡旗里这组每个 tile 的 4 个 RS 到本次 epoch（有界等待；超时记中毒）→ b
    → 发读组里第 0 个 tile 的 4 份 partial（本卡 inbox，系统级；每个 wave U × 4 个读）
    for k = 0 … 1（组里第 k 个 tile；编译期展开） ◀Ⓓ
      等第 k 个 tile 的 4 份 → 每个单元按卡号序 f32 相加 → 舍入 bf16 → [k = 0] 发读第 k+1 个 tile 的 4 份 ◀Ⓓ
      → 写本卡 out → 写穿其余 3 张卡的 landing
    → 读 epoch → 等写落地 → b → 线程 t 给组里第 t 个 tile 在其余 3 张卡置 AG = epoch（中毒时带中毒位）→ 存回 epoch
gather（第二个 kernel：item =（N 段, tile），共 5 × tiles 个，不到 2048 个；一个 WG 管 1 个 item） ◀Ⓓ
  WG 0 先把 5 个 N 段的完成计数清零（系统级写）
  for 本 WG 的每组 item（组号 = WG 号、WG 号 + grid、…；多数 WG 只一组）
    读 epoch（跳过归本卡的 tile）→ wave 0 轮询本卡旗里它们的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
    → 先发读 landing 里它们的全部行（系统级；每个 tile 每个 wave U 个单元）→ 再全部写进 out
    → 存回 epoch</pre></details></td></tr>
<tr><td>Qwen prefill</td><td>#11</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · Qwen TP2 prefill（#11，M2053 起） · 主路径 + Ⓔ Qwen prefill 常量 + Ⓕ TP2 常量 + Ⓘ 每个 wave 一个单元 + Ⓙ X 乘行 scale</summary><pre>常量：2 张卡；H 2560 分 5 个 N 段 × 512 通道 ◀ⒺⒻ
      tile = 8 个 token（tiles = ⌈M / 8⌉ 个，tile t 归卡 t % 2）；每个 token 11 个槽（11 条路由） ◀ⒺⒻ
      单元 = 一个 token 的 512 通道（每 lane 8 个）：一个 tile 8 个，4 个 wave 轮流取，每个 wave U = 2 个 ◀Ⓔ
      每个 N 段 n_C 个 C = M64 块数上界 ⌊(11M + 513 × 63) / 64⌋，取整到 4 的倍数 ◀Ⓔ
      每个 N 段 n_X = 32 个 X、n_Y = 16 个 Y（末 N 段 256 / 128）
C（计算：N 段 q 的第 c 个 C，共 n_C 个）
  3.4 D 的计算体：一个 M64 块 × 本 N 段 8 个 N64 块（route 行不乘行 scale，留给 X 乘；空的 M 块不计算，也照样往下走） ◀ⒺⒿ
  → 等写落地 → b → 线程 0 给 N 段 q 的完成计数原子加 1（设备级）
X（送出：N 段 q 的第 j 个 X，共 n_X 个）
  wave 0 轮询完成计数：N 段 0 与 N 段 q 都到 n_C（系统级读；有界等待）→ b
    （等 N 段 0：prefill 的 N 段 0 的 C 收尾时写 loc，3.4 D）
  → 读第 0 个 tile 的 loc（系统级；每个（单元, 槽）一个 lane）→ 等 → 逐槽取行号、发读它第 0 步的 routes 行（系统级；每个单元 11 行） ◀ⒺⒾ
     | 读第 1 个 tile 的 loc | 读第 0 个 tile 各（单元, 槽）的 ms、排序权重 ◀Ⓙ
  → 等全部读（进循环时不留在途）
  for i = 0 … n − 1（n = ⌈(tiles − j) / n_X⌉；第 i 个 tile = tile j + n_X·i，分 U 步） ◀Ⓘ
    等本 tile 的 ms、排序权重 → 行 scale = ms × 排序权重（DS / MTP 的 shared 槽为 1；没有路由的槽为 0） ◀Ⓙ
    for s = 0 … U − 1（第 s 步 = 每个 wave 的第 s 个单元；编译期展开） ◀Ⓘ
      等本步的行 → 11 行各乘行 scale、按槽号序 f32 累加 → 舍入 bf16 ◀ⒺⒾⒿ
      → [s &lt; U − 1] 发读本 tile 第 s+1 步的 routes 行 ◀Ⓘ
      → [s = U − 1] 等第 i+1 个 tile 的 loc → 逐槽取行号、发读它第 0 步的 routes 行 | 读第 i+1 个 tile 的 ms、排序权重 | 读第 i+2 个 tile 的 loc ◀ⒾⒿ
      → 写穿 owner 的 inbox（本步的单元） ◀Ⓘ
    → [i % 4 = 3 或 i = n − 1] 读这批 tile 的 epoch → 等写落地（连带等掉已发的预取读）→ b ◀Ⓔ
       → 线程 t 在这批第 t 个 tile 的 owner 置 RS = epoch
Y（相加：N 段 q 的第 j 个 Y，共 n_Y 个；只管归本卡的 tile，每 2 个一组） ◀Ⓔ
  for g = 0 … n − 1（n = ⌈(本卡 tile 数 − 2j) / (2 n_Y)⌉；第 j + n_Y·g 组） ◀Ⓔ
    读这组的 epoch（每 lane 一个（tile, 来源卡））
    → wave 0 轮询本卡旗里这组每个 tile 的 2 个 RS 到本次 epoch（有界等待；超时记中毒）→ b ◀Ⓕ
    → 发读组里第 0 个 tile 的 2 份 partial（本卡 inbox，系统级；每个 wave U × 2 个读） ◀Ⓕ
    for k = 0 … 1（组里第 k 个 tile；编译期展开） ◀Ⓔ
      等第 k 个 tile 的 2 份 → 每个单元按卡号序 f32 相加 → 舍入 bf16 → [k = 0] 发读第 k+1 个 tile 的 2 份 ◀ⒺⒻ
      → 写本卡 out → 写穿其余 1 张卡的 landing ◀Ⓕ
    → 读 epoch → 等写落地 → b → 线程 t 给组里第 t 个 tile 在其余 1 张卡置 AG = epoch（中毒时带中毒位）→ 存回 epoch ◀Ⓕ
gather（第二个 kernel：item =（N 段, tile），共 5 × tiles 个；一个 WG 管 4 个相邻 item，不到 2048 个（M ≤ 3272）时 1 个） ◀Ⓔ
  WG 0 先把 5 个 N 段的完成计数清零（系统级写）
  for 本 WG 的每组 item（组号 = WG 号、WG 号 + grid、…；多数 WG 只一组）
    读 epoch（跳过归本卡的 tile）→ wave 0 轮询本卡旗里它们的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
    → 先发读 landing 里它们的全部行（系统级；每个 tile 每个 wave U 个单元）→ 再全部写进 out
    → 存回 epoch</pre></details><details><summary>完整流程 · Qwen TP4 prefill（#11，M2612–8192） · 主路径 + Ⓔ Qwen prefill 常量 + Ⓖ Qwen TP4 prefill 常量 + Ⓘ 每个 wave 一个单元 + Ⓙ X 乘行 scale</summary><pre>常量：4 张卡；H 2560 分 5 个 N 段 × 512 通道 ◀Ⓔ
      tile = 8 个 token（tiles = ⌈M / 8⌉ 个，tile t 归卡 t % 4）；每个 token 11 个槽（11 条路由） ◀Ⓔ
      单元 = 一个 token 的 512 通道（每 lane 8 个）：一个 tile 8 个，4 个 wave 轮流取，每个 wave U = 2 个 ◀Ⓔ
      每个 N 段 n_C 个 C = M64 块数上界 ⌊(11M + 513 × 63) / 64⌋，取整到 4 的倍数 ◀Ⓔ
      每个 N 段 n_X = 64 个 X、n_Y = 32 个 Y（末 N 段 256 / 128） ◀Ⓖ
C（计算：N 段 q 的第 c 个 C，共 n_C 个）
  3.4 D 的计算体：一个 M64 块 × 本 N 段 8 个 N64 块（route 行不乘行 scale，留给 X 乘；空的 M 块不计算，也照样往下走） ◀ⒺⒿ
  → 等写落地 → b → 线程 0 给 N 段 q 的完成计数原子加 1（设备级）
X（送出：N 段 q 的第 j 个 X，共 n_X 个）
  wave 0 轮询完成计数：N 段 0 与 N 段 q 都到 n_C（系统级读；有界等待）→ b
    （等 N 段 0：prefill 的 N 段 0 的 C 收尾时写 loc，3.4 D）
  → 读第 0 个 tile 的 loc（系统级；每个（单元, 槽）一个 lane）→ 等 → 逐槽取行号、发读它第 0 步的 routes 行（系统级；每个单元 11 行） ◀ⒺⒾ
     | 读第 1 个 tile 的 loc | 读第 0 个 tile 各（单元, 槽）的 ms、排序权重 ◀Ⓙ
  → 等全部读（进循环时不留在途）
  for i = 0 … n − 1（n = ⌈(tiles − j) / n_X⌉；第 i 个 tile = tile j + n_X·i，分 U 步） ◀Ⓘ
    等本 tile 的 ms、排序权重 → 行 scale = ms × 排序权重（DS / MTP 的 shared 槽为 1；没有路由的槽为 0） ◀Ⓙ
    for s = 0 … U − 1（第 s 步 = 每个 wave 的第 s 个单元；编译期展开） ◀Ⓘ
      等本步的行 → 11 行各乘行 scale、按槽号序 f32 累加 → 舍入 bf16 ◀ⒺⒾⒿ
      → [s &lt; U − 1] 发读本 tile 第 s+1 步的 routes 行 ◀Ⓘ
      → [s = U − 1] 等第 i+1 个 tile 的 loc → 逐槽取行号、发读它第 0 步的 routes 行 | 读第 i+1 个 tile 的 ms、排序权重 | 读第 i+2 个 tile 的 loc ◀ⒾⒿ
      → 写穿 owner 的 inbox（本步的单元） ◀Ⓘ
    → [i % 4 = 3 或 i = n − 1] 读这批 tile 的 epoch → 等写落地（连带等掉已发的预取读）→ b ◀Ⓔ
       → 线程 t 在这批第 t 个 tile 的 owner 置 RS = epoch
Y（相加：N 段 q 的第 j 个 Y，共 n_Y 个；只管归本卡的 tile，每 2 个一组） ◀Ⓔ
  for g = 0 … n − 1（n = ⌈(本卡 tile 数 − 2j) / (2 n_Y)⌉；第 j + n_Y·g 组） ◀Ⓔ
    读这组的 epoch（每 lane 一个（tile, 来源卡））
    → wave 0 轮询本卡旗里这组每个 tile 的 4 个 RS 到本次 epoch（有界等待；超时记中毒）→ b
    → 发读组里第 0 个 tile 的 4 份 partial（本卡 inbox，系统级；每个 wave U × 4 个读）
    for k = 0 … 1（组里第 k 个 tile；编译期展开） ◀Ⓔ
      等第 k 个 tile 的 4 份 → 每个单元按卡号序 f32 相加 → 舍入 bf16 → [k = 0] 发读第 k+1 个 tile 的 4 份 ◀Ⓔ
      → 写本卡 out → 写穿其余 3 张卡的 landing
    → 读 epoch → 等写落地 → b → 线程 t 给组里第 t 个 tile 在其余 3 张卡置 AG = epoch（中毒时带中毒位）→ 存回 epoch
gather（第二个 kernel：item =（N 段, tile），共 5 × tiles 个；一个 WG 管 4 个相邻 item，不到 2048 个（M ≤ 3272）时 1 个） ◀Ⓔ
  WG 0 先把 5 个 N 段的完成计数清零（系统级写）
  for 本 WG 的每组 item（组号 = WG 号、WG 号 + grid、…；多数 WG 只一组）
    读 epoch（跳过归本卡的 tile）→ wave 0 轮询本卡旗里它们的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
    → 先发读 landing 里它们的全部行（系统级；每个 tile 每个 wave U 个单元）→ 再全部写进 out
    → 存回 epoch</pre></details><details><summary>完整流程 · Qwen TP4 prefill（#11，M8193 起） · 主路径 + Ⓔ Qwen prefill 常量 + Ⓖ Qwen TP4 prefill 常量 + Ⓗ Qwen TP4 大 M 常量 + Ⓘ 每个 wave 一个单元 + Ⓙ X 乘行 scale</summary><pre>常量：4 张卡；H 2560 分 4 个 N 段：1024 / 512 / 512 / 512 通道 ◀Ⓗ
      tile = 8 个 token（tiles = ⌈M / 8⌉ 个，tile t 归卡 t % 4）；每个 token 11 个槽（11 条路由） ◀Ⓔ
      单元 = 一个 token 的 512 通道（每 lane 8 个）：一个 tile 16 / 8 / 8 / 8 个，4 个 wave 轮流取，每个 wave U = 4 / 2 / 2 / 2 个 ◀Ⓗ
      每个 N 段 n_C 个 C = M64 块数上界 ⌊(11M + 513 × 63) / 64⌋，取整到 4 的倍数 ◀Ⓔ
      每个 N 段 n_X = 64 个 X、n_Y = 32 个 Y（末 N 段 256 / 128） ◀Ⓖ
C（计算：N 段 q 的第 c 个 C，共 n_C 个）
  3.4 D 的计算体：一个 M64 块 × 本 N 段 16 / 8 / 8 / 8 个 N64 块（route 行不乘行 scale，留给 X 乘；空的 M 块不计算，也照样往下走；写 routes 加非临时位） ◀ⒺⒽⒿ
  → 等写落地 → b → 线程 0 给 N 段 q 的完成计数原子加 1（设备级）
X（送出：N 段 q 的第 j 个 X，共 n_X 个）
  wave 0 轮询完成计数：N 段 0 与 N 段 q 都到 n_C（系统级读；有界等待）→ b
    （等 N 段 0：prefill 的 N 段 0 的 C 收尾时写 loc，3.4 D）
  → 读第 0 个 tile 的 loc（系统级；每个（单元, 槽）一个 lane）→ 等 → 逐槽取行号、发读它第 0 步的 routes 行（系统级；每个单元 11 行） ◀ⒺⒾ
     | 读第 1 个 tile 的 loc | 读第 0 个 tile 各（单元, 槽）的 ms、排序权重 ◀Ⓙ
  → 等全部读（进循环时不留在途）
  for i = 0 … n − 1（n = ⌈(tiles − j) / n_X⌉；第 i 个 tile = tile j + n_X·i，分 U 步） ◀Ⓘ
    等本 tile 的 ms、排序权重 → 行 scale = ms × 排序权重（DS / MTP 的 shared 槽为 1；没有路由的槽为 0） ◀Ⓙ
    for s = 0 … U − 1（第 s 步 = 每个 wave 的第 s 个单元；编译期展开） ◀Ⓘ
      等本步的行 → 11 行各乘行 scale、按槽号序 f32 累加 → 舍入 bf16 ◀ⒺⒾⒿ
      → [s &lt; U − 1] 发读本 tile 第 s+1 步的 routes 行 ◀Ⓘ
      → [s = U − 1] 等第 i+1 个 tile 的 loc → 逐槽取行号、发读它第 0 步的 routes 行 | 读第 i+1 个 tile 的 ms、排序权重 | 读第 i+2 个 tile 的 loc ◀ⒾⒿ
      → 写穿 owner 的 inbox（本步的单元） ◀Ⓘ
    → [i % 4 = 3 或 i = n − 1] 读这批 tile 的 epoch → 等写落地（连带等掉已发的预取读）→ b ◀Ⓔ
       → 线程 t 在这批第 t 个 tile 的 owner 置 RS = epoch
Y（相加：N 段 q 的第 j 个 Y，共 n_Y 个；只管归本卡的 tile，每 2 个一组） ◀Ⓔ
  for g = 0 … n − 1（n = ⌈(本卡 tile 数 − 2j) / (2 n_Y)⌉；第 j + n_Y·g 组） ◀Ⓔ
    读这组的 epoch（每 lane 一个（tile, 来源卡））
    → wave 0 轮询本卡旗里这组每个 tile 的 4 个 RS 到本次 epoch（有界等待；超时记中毒）→ b
    → 发读组里第 0 个 tile 的 4 份 partial（本卡 inbox，系统级；每个 wave U × 4 个读）
    for k = 0 … 1（组里第 k 个 tile；编译期展开） ◀Ⓔ
      等第 k 个 tile 的 4 份 → 每个单元按卡号序 f32 相加 → 舍入 bf16 → [k = 0] 发读第 k+1 个 tile 的 4 份 ◀Ⓔ
      → 写本卡 out → 写穿其余 3 张卡的 landing
    → 读 epoch → 等写落地 → b → 线程 t 给组里第 t 个 tile 在其余 3 张卡置 AG = epoch（中毒时带中毒位）→ 存回 epoch
gather（第二个 kernel：item =（N 段, tile），共 4 × tiles 个；一个 WG 管 4 个相邻 item（M &gt; 8192 时总 ≥ 2048 个）） ◀ⒺⒽ
  WG 0 先把 4 个 N 段的完成计数清零（系统级写） ◀Ⓗ
  for 本 WG 的每组 item（组号 = WG 号、WG 号 + grid、…；多数 WG 只一组）
    读 epoch（跳过归本卡的 tile）→ wave 0 轮询本卡旗里它们的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
    → 先发读 landing 里它们的全部行（系统级；每个 tile 每个 wave U 个单元）→ 再全部写进 out
    → 存回 epoch</pre></details></td></tr>
<tr><td>DS / MTP，DP</td><td>#12 prefill</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS，DP（#12，M_r 385 起） · 主路径 + Ⓑ DP 常量 + Ⓙ X 乘行 scale + Ⓛ home 卡求和</summary><pre>常量：4 张卡；H 5120 分 4 个 N 段：2048 / 1536 / 1024 / 512 通道 ◀Ⓑ
      tile = 4 个 token（各卡的 M_r 个 token 各切 ⌈M_r / 4⌉ 个，共 tiles = 4 × ⌈M_r / 4⌉ 个，tile t 归卡 t % 4 = 它的 token 的 home 卡）；每个 token 7 个槽（6 条路由 + shared） ◀Ⓛ
      单元 = 一个 token 的 512 通道（每 lane 8 个）：一个 tile 16 / 12 / 8 / 4 个，4 个 wave 轮流取，每个 wave U = 4 / 3 / 2 / 1 个 ◀Ⓑ
      每个 N 段 n_C 个 C = M64 块数上界 ⌊(6M + 384 × 63) / 64⌋，取整到 4 的倍数（路由数 6M ≥ 16384 时按 XCD 分块，取整到 16）
      每个 N 段 n_X = 32 个 X、n_Y = 16 个 Y（末 N 段 256 / 128）
C（计算：N 段 q 的第 c 个 C，共 n_C 个）
  3.4 D 的计算体：一个 M64 块 × 本 N 段 32 / 24 / 16 / 8 个 N64 块（route 行不乘行 scale，留给 X 乘；空的 M 块不计算，也照样往下走） ◀ⒷⒿ
  → 等写落地 → b → 线程 0 给 N 段 q 的完成计数原子加 1（设备级）
X（送出：N 段 q 的第 j 个 X，共 n_X 个）
  wave 0 轮询完成计数：N 段 0 与 N 段 q 都到 n_C（系统级读；有界等待）→ b
    （等 N 段 0：prefill 的 N 段 0 的 C 收尾时写 loc，3.4 D）
  → 读第 0 个 tile 的 loc（系统级；每个（单元, 槽）一个 lane）→ 等 → 逐槽取行号、发读它的 routes 行（系统级；每个单元 7 行）
     | 读第 1 个 tile 的 loc | 读第 0 个 tile 各（单元, 槽）的 ms、排序权重 ◀Ⓙ
  → 等全部读（进循环时不留在途）
  for i = 0 … n − 1（n = ⌈(tiles − j) / n_X⌉；第 i 个 tile = tile j + n_X·i，一步走完）
    等本 tile 的 ms、排序权重 → 行 scale = ms × 排序权重（DS / MTP 的 shared 槽为 1；没有路由的槽为 0） ◀Ⓙ
    等本 tile 的行 → 每个单元：7 行各乘行 scale、按槽号序 f32 累加 → 舍入 bf16 ◀Ⓙ
    → 等第 i+1 个 tile 的 loc → 逐槽取行号、发读它的 routes 行 | 读第 i+1 个 tile 的 ms、排序权重 | 读第 i+2 个 tile 的 loc ◀Ⓙ
    → 写穿 owner（token 的 home 卡）的 inbox（每个 wave U 个单元） ◀Ⓛ
    → [i % 8 = 7 或 i = n − 1] 读这批 tile 的 epoch → 等写落地（连带等掉已发的预取读）→ b
       → 线程 t 在这批第 t 个 tile 的 owner 置 RS = epoch
Y（相加：N 段 q 的第 j 个 Y，共 n_Y 个；只管归本卡的 tile，每 4 个一组）
  for g = 0 … n − 1（n = ⌈(本卡 tile 数 − 4j) / (4 n_Y)⌉；第 j + n_Y·g 组）
    读这组的 epoch（每 lane 一个（tile, 来源卡））
    → wave 0 轮询本卡旗里这组每个 tile 的 4 个 RS 到本次 epoch（有界等待；超时记中毒）→ b
    → 发读组里第 0 个 tile 的 4 份 partial（本卡 inbox，系统级；每个 wave U × 4 个读）
    for k = 0 … 3（组里第 k 个 tile；编译期展开）
      等第 k 个 tile 的 4 份 → 每个单元按卡号序 f32 相加 → 舍入 bf16 → [k ≤ 2] 发读第 k+1 个 tile 的 4 份
      → 写本卡 out（只有本卡 token 的 [M_r, H] 行，不写 landing） ◀Ⓛ
    → 读 epoch → 等写落地 → b → 线程 t 给组里第 t 个 tile 在其余 3 张卡置 AG = epoch（中毒时带中毒位）→ 存回 epoch
gather（第二个 kernel，只等、不拷：item =（N 段, tile），共 4 × tiles 个；一个 WG 管 4 个相邻 item，不到 2048 个（M_r ≤ 508）时 1 个） ◀ⒷⓁ
  WG 0 先把 4 个 N 段的完成计数清零（系统级写） ◀Ⓑ
  for 本 WG 的每组 item（组号 = WG 号、WG 号 + grid、…；多数 WG 只一组）
    读 epoch（跳过归本卡的 tile）→ wave 0 轮询本卡旗里它们的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
    → 存回 epoch</pre></details><details><summary>完整流程 · MTP，DP（#12，M_r 342 起） · 主路径 + Ⓑ DP 常量 + Ⓒ MTP 常量 + Ⓙ X 乘行 scale + Ⓛ home 卡求和</summary><pre>常量：4 张卡；H 5120 分 4 个 N 段：2048 / 1536 / 1024 / 512 通道 ◀Ⓑ
      tile = 4 个 token（各卡的 M_r 个 token 各切 ⌈M_r / 4⌉ 个，共 tiles = 4 × ⌈M_r / 4⌉ 个，tile t 归卡 t % 4 = 它的 token 的 home 卡）；每个 token 4 个槽（3 条路由 + shared） ◀ⒸⓁ
      单元 = 一个 token 的 512 通道（每 lane 8 个）：一个 tile 16 / 12 / 8 / 4 个，4 个 wave 轮流取，每个 wave U = 4 / 3 / 2 / 1 个 ◀Ⓑ
      每个 N 段 n_C 个 C = M64 块数上界 ⌊(3M + 128 × 63) / 64⌋，取整到 4 的倍数（路由数 3M ≥ 16384 时按 XCD 分块，取整到 16） ◀Ⓒ
      每个 N 段 n_X = 32 个 X、n_Y = 16 个 Y（末 N 段 256 / 128）
C（计算：N 段 q 的第 c 个 C，共 n_C 个）
  3.4 D 的计算体：一个 M64 块 × 本 N 段 32 / 24 / 16 / 8 个 N64 块（route 行不乘行 scale，留给 X 乘；空的 M 块不计算，也照样往下走） ◀ⒷⒿ
  → 等写落地 → b → 线程 0 给 N 段 q 的完成计数原子加 1（设备级）
X（送出：N 段 q 的第 j 个 X，共 n_X 个）
  wave 0 轮询完成计数：N 段 0 与 N 段 q 都到 n_C（系统级读；有界等待）→ b
    （等 N 段 0：prefill 的 N 段 0 的 C 收尾时写 loc，3.4 D）
  → 读第 0 个 tile 的 loc（系统级；每个（单元, 槽）一个 lane）→ 等 → 逐槽取行号、发读它的 routes 行（系统级；每个单元 4 行） ◀Ⓒ
     | 读第 1 个 tile 的 loc | 读第 0 个 tile 各（单元, 槽）的 ms、排序权重 ◀Ⓙ
  → 等全部读（进循环时不留在途）
  for i = 0 … n − 1（n = ⌈(tiles − j) / n_X⌉；第 i 个 tile = tile j + n_X·i，一步走完）
    等本 tile 的 ms、排序权重 → 行 scale = ms × 排序权重（DS / MTP 的 shared 槽为 1；没有路由的槽为 0） ◀Ⓙ
    等本 tile 的行 → 每个单元：4 行各乘行 scale、按槽号序 f32 累加 → 舍入 bf16 ◀ⒸⒿ
    → 等第 i+1 个 tile 的 loc → 逐槽取行号、发读它的 routes 行 | 读第 i+1 个 tile 的 ms、排序权重 | 读第 i+2 个 tile 的 loc ◀Ⓙ
    → 写穿 owner（token 的 home 卡）的 inbox（每个 wave U 个单元） ◀Ⓛ
    → [i % 8 = 7 或 i = n − 1] 读这批 tile 的 epoch → 等写落地（连带等掉已发的预取读）→ b
       → 线程 t 在这批第 t 个 tile 的 owner 置 RS = epoch
Y（相加：N 段 q 的第 j 个 Y，共 n_Y 个；只管归本卡的 tile，每 4 个一组）
  for g = 0 … n − 1（n = ⌈(本卡 tile 数 − 4j) / (4 n_Y)⌉；第 j + n_Y·g 组）
    读这组的 epoch（每 lane 一个（tile, 来源卡））
    → wave 0 轮询本卡旗里这组每个 tile 的 4 个 RS 到本次 epoch（有界等待；超时记中毒）→ b
    → 发读组里第 0 个 tile 的 4 份 partial（本卡 inbox，系统级；每个 wave U × 4 个读）
    for k = 0 … 3（组里第 k 个 tile；编译期展开）
      等第 k 个 tile 的 4 份 → 每个单元按卡号序 f32 相加 → 舍入 bf16 → [k ≤ 2] 发读第 k+1 个 tile 的 4 份
      → 写本卡 out（只有本卡 token 的 [M_r, H] 行，不写 landing） ◀Ⓛ
    → 读 epoch → 等写落地 → b → 线程 t 给组里第 t 个 tile 在其余 3 张卡置 AG = epoch（中毒时带中毒位）→ 存回 epoch
gather（第二个 kernel，只等、不拷：item =（N 段, tile），共 4 × tiles 个；一个 WG 管 4 个相邻 item，不到 2048 个（M_r ≤ 508）时 1 个） ◀ⒷⓁ
  WG 0 先把 4 个 N 段的完成计数清零（系统级写） ◀Ⓑ
  for 本 WG 的每组 item（组号 = WG 号、WG 号 + grid、…；多数 WG 只一组）
    读 epoch（跳过归本卡的 tile）→ wave 0 轮询本卡旗里它们的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
    → 存回 epoch</pre></details></td></tr>
</tbody>
</table>

改动包（点开看；Ⓐ–Ⓗ 是常量包，把主路径的数换成各模型的；`-` 是叠加前的行，`+` 是换成的行，空格开头的是所在角色与上下文，`…` 是中间略去的行，以 … 结尾的行按开头匹配，`~ 「a」→「b」` 把各行里的 a 换成 b）：

<details><summary>Ⓐ DS / MTP 流式常量 · DS / MTP 流式（#10）：5 个 N 段各 1024 通道，每个 M 块（BM 行）2 个 C、各 512 通道；tile 8 个 token、每个 wave 4 个单元；每个 N 段 16 个 X、8 个 Y（末 N 段 128 / 64）；X 每 4 个 tile 置 RS，Y 每组 2 个 tile；gather 每个 WG 1 个 item</summary>

```diff
- 常量：…
+ 常量：4 张卡；H 5120 分 5 个 N 段 × 1024 通道
-       tile = …
+       tile = 8 个 token（tiles = ⌈M / 8⌉ 个，tile t 归卡 t % 4）；每个 token 7 个槽（6 条路由 + shared）
-       单元 = …
+       单元 = 一个 token 的 512 通道（每 lane 8 个）：一个 tile 16 个，4 个 wave 轮流取，每个 wave U = 4 个
-       每个 N 段 n_C 个 C…
+       每个 N 段 n_C 个 C = 每个 M 块 2 个：2 × ⌊(6M + 384 × (BM − 1)) / BM⌋，取整到 4 的倍数
-       每个 N 段 n_X = …
+       每个 N 段 n_X = 16 个 X、n_Y = 8 个 Y（末 N 段 128 / 64）
  C（计算…
-   3.4 D 的计算体…
+   3.4 C 的计算体：M 块 ⌊c / 2⌋（BM 行）× 本 N 段第 c % 2 个 512 通道（空的 M 块不计算，也照样往下走）
~ 「（等 N 段 0：prefill 的 N 段 0 的 C 收尾时写 loc，3.4 D）」→「（等 N 段 0 是 prefill 要的：那里 N 段 0 的 C 写 loc；流式也等）」
~ 「i % 8 = 7」→「i % 4 = 3」
~ 「每 4 个一组」→「每 2 个一组」
~ 「(本卡 tile 数 − 4j) / (4 n_Y)」→「(本卡 tile 数 − 2j) / (2 n_Y)」
~ 「for k = 0 … 3」→「for k = 0 … 1」
~ 「[k ≤ 2]」→「[k = 0]」
~ 「；一个 WG 管 4 个相邻 item，不到 2048 个（M ≤ 1636）时 1 个」→「，不到 2048 个；一个 WG 管 1 个 item」
```

</details>

<details><summary>Ⓑ DP 常量 · DS / MTP DP（#12）：4 个 N 段 2048 / 1536 / 1024 / 512 通道（32 / 24 / 16 / 8 个 N64 块），每个 wave 4 / 3 / 2 / 1 个单元；gather 的 item 共 4 × tiles 个，M_r ≤ 508 时不到 2048 个</summary>

```diff
- 常量：…
+ 常量：4 张卡；H 5120 分 4 个 N 段：2048 / 1536 / 1024 / 512 通道
  …
-       单元 = …
+       单元 = 一个 token 的 512 通道（每 lane 8 个）：一个 tile 16 / 12 / 8 / 4 个，4 个 wave 轮流取，每个 wave U = 4 / 3 / 2 / 1 个
~ 「24 / 24 / 16 / 8 / 8 个 N64 块」→「32 / 24 / 16 / 8 个 N64 块」
~ 「5 × tiles」→「4 × tiles」
~ 「5 个 N 段的完成计数」→「4 个 N 段的完成计数」
~ 「（M ≤ 1636）」→「（M_r ≤ 508）」
```

</details>

<details><summary>Ⓒ MTP 常量 · MTP（#10、#11、#12）：E 128、每个 token 4 个槽（3 条路由 + shared）：X 每个单元加 4 行，C 数的上界按 3M + 128 × …，路由数 3M ≥ 16384 才按 XCD 分块</summary>

```diff
~ 「7 个槽（6 条路由 + shared）」→「4 个槽（3 条路由 + shared）」
~ 「7 行」→「4 行」
~ 「6M」→「3M」
~ 「384 × 」→「128 × 」
```

</details>

<details><summary>Ⓓ Qwen 流式常量 · Qwen 流式（#9）：H 2560 分 5 个 N 段 × 512 通道，每个 M 块（BM 行）1 个 C；tile 8 个 token、每个 wave 2 个单元；每个 token 11 个槽；每个 N 段 16 个 X、8 个 Y（末 N 段 128 / 64）；X 每 4 个 tile 置 RS，Y 每组 2 个 tile；gather 每个 WG 1 个 item</summary>

```diff
- 常量：…
+ 常量：4 张卡；H 2560 分 5 个 N 段 × 512 通道
-       tile = …
+       tile = 8 个 token（tiles = ⌈M / 8⌉ 个，tile t 归卡 t % 4）；每个 token 11 个槽（11 条路由）
-       单元 = …
+       单元 = 一个 token 的 512 通道（每 lane 8 个）：一个 tile 8 个，4 个 wave 轮流取，每个 wave U = 2 个
-       每个 N 段 n_C 个 C…
+       每个 N 段 n_C 个 C = M 块数上界 ⌊(11M + 513 × (BM − 1)) / BM⌋，取整到 4 的倍数
-       每个 N 段 n_X = …
+       每个 N 段 n_X = 16 个 X、n_Y = 8 个 Y（末 N 段 128 / 64）
  C（计算…
-   3.4 D 的计算体…
+   3.4 C 的计算体：M 块 c（BM 行）× 本 N 段 512 通道（空的 M 块不计算，也照样往下走）
~ 「（等 N 段 0：prefill 的 N 段 0 的 C 收尾时写 loc，3.4 D）」→「（等 N 段 0 是 prefill 要的：那里 N 段 0 的 C 写 loc；流式也等）」
~ 「7 行」→「11 行」
~ 「i % 8 = 7」→「i % 4 = 3」
~ 「每 4 个一组」→「每 2 个一组」
~ 「(本卡 tile 数 − 4j) / (4 n_Y)」→「(本卡 tile 数 − 2j) / (2 n_Y)」
~ 「for k = 0 … 3」→「for k = 0 … 1」
~ 「[k ≤ 2]」→「[k = 0]」
~ 「；一个 WG 管 4 个相邻 item，不到 2048 个（M ≤ 1636）时 1 个」→「，不到 2048 个；一个 WG 管 1 个 item」
```

</details>

<details><summary>Ⓔ Qwen prefill 常量 · Qwen prefill（#11）：H 2560 分 5 个 N 段 × 512 通道（各 8 个 N64 块）；tile 8 个 token、每个 wave 2 个单元；每个 token 11 个槽；X 每 4 个 tile 置 RS，Y 每组 2 个 tile；gather 的 item M ≤ 3272 时不到 2048 个</summary>

```diff
- 常量：…
+ 常量：4 张卡；H 2560 分 5 个 N 段 × 512 通道
-       tile = …
+       tile = 8 个 token（tiles = ⌈M / 8⌉ 个，tile t 归卡 t % 4）；每个 token 11 个槽（11 条路由）
-       单元 = …
+       单元 = 一个 token 的 512 通道（每 lane 8 个）：一个 tile 8 个，4 个 wave 轮流取，每个 wave U = 2 个
-       每个 N 段 n_C 个 C…
+       每个 N 段 n_C 个 C = M64 块数上界 ⌊(11M + 513 × 63) / 64⌋，取整到 4 的倍数
~ 「24 / 24 / 16 / 8 / 8 个 N64 块」→「8 个 N64 块」
~ 「7 行」→「11 行」
~ 「i % 8 = 7」→「i % 4 = 3」
~ 「每 4 个一组」→「每 2 个一组」
~ 「(本卡 tile 数 − 4j) / (4 n_Y)」→「(本卡 tile 数 − 2j) / (2 n_Y)」
~ 「for k = 0 … 3」→「for k = 0 … 1」
~ 「[k ≤ 2]」→「[k = 0]」
~ 「（M ≤ 1636）」→「（M ≤ 3272）」
```

</details>

<details><summary>Ⓕ TP2 常量 · Qwen TP2（#9、#11）：2 张卡，tile t 归卡 t % 2；Y 等每个 tile 的 2 个 RS、加 2 份 partial，写另 1 张卡的 landing 与 AG</summary>

```diff
~ 「4 张卡」→「2 张卡」
~ 「t % 4」→「t % 2」
~ 「4 个 RS」→「2 个 RS」
~ 「4 份」→「2 份」
~ 「U × 4 个读」→「U × 2 个读」
~ 「其余 3 张卡」→「其余 1 张卡」
```

</details>

<details><summary>Ⓖ Qwen TP4 prefill 常量 · Qwen TP4 prefill（#11）：每个 N 段 64 个 X、32 个 Y</summary>

```diff
~ 「n_X = 32 个 X、n_Y = 16 个 Y」→「n_X = 64 个 X、n_Y = 32 个 Y」
```

</details>

<details><summary>Ⓗ Qwen TP4 大 M 常量 · Qwen TP4 prefill 的 M8193 起：4 个 N 段 1024 / 512 / 512 / 512 通道（16 / 8 / 8 / 8 个 N64 块），每个 wave 4 / 2 / 2 / 2 个单元；C 写 routes 加非临时位；gather 的 item 共 4 × tiles 个、总 ≥ 2048，每个 WG 4 个</summary>

```diff
- 常量：…
+ 常量：4 张卡；H 2560 分 4 个 N 段：1024 / 512 / 512 / 512 通道
  …
-       单元 = …
+       单元 = 一个 token 的 512 通道（每 lane 8 个）：一个 tile 16 / 8 / 8 / 8 个，4 个 wave 轮流取，每个 wave U = 4 / 2 / 2 / 2 个
~ 「本 N 段 8 个 N64 块（」→「本 N 段 16 / 8 / 8 / 8 个 N64 块（」
~ 「也照样往下走）」→「也照样往下走；写 routes 加非临时位）」
~ 「5 × tiles」→「4 × tiles」
~ 「5 个 N 段的完成计数」→「4 个 N 段的完成计数」
~ 「，不到 2048 个（M ≤ 3272）时 1 个」→「（M > 8192 时总 ≥ 2048 个）」
```

</details>

<details><summary>Ⓘ 每个 wave 一个单元 · Qwen（#9 流式、#11 prefill）：X 的一步只算每个 wave 的一个单元，一个 tile 分 U 步（for s = 0 … U − 1，编译期展开）；前几步发读本 tile 下一步的行，最后一步才发读下一 tile 的</summary>

```diff
    for i = 0 … n − 1…
+     for s = 0 … U − 1（第 s 步 = 每个 wave 的第 s 个单元；编译期展开）
      等本 tile 的行 → …
-     → 等第 i+1 个 tile 的 loc → 逐槽取行号、发读它的 routes 行 | 读第 i+2 个 tile 的 loc
-     → 写穿 owner 的 inbox（每个 wave U 个单元）
+       → [s < U − 1] 发读本 tile 第 s+1 步的 routes 行
+       → [s = U − 1] 等第 i+1 个 tile 的 loc → 逐槽取行号、发读它第 0 步的 routes 行 | 读第 i+2 个 tile 的 loc
+       → 写穿 owner 的 inbox（本步的单元）
~ 「    等本 tile 的行 → 每个单元：」→「      等本步的行 → 」
~ 「，一步走完）」→「，分 U 步）」
~ 「发读它的 routes 行（系统级；每个单元」→「发读它第 0 步的 routes 行（系统级；每个单元」
```

</details>

<details><summary>Ⓙ X 乘行 scale · Qwen 与 DP 的 prefill（#11 的 Qwen、#12）：C 写 route 行时不乘行 scale；X 读 loc 时也读各（单元, 槽）的 ms 与排序权重，每个 tile 先算行 scale，相加时每行先乘</summary>

```diff
    for i = 0 … n − 1…
+     等本 tile 的 ms、排序权重 → 行 scale = ms × 排序权重（DS / MTP 的 shared 槽为 1；没有路由的槽为 0）
~ 「（空的 M 块不计算」→「（route 行不乘行 scale，留给 X 乘；空的 M 块不计算」
~ 「| 读第 1 个 tile 的 loc」→「| 读第 1 个 tile 的 loc | 读第 0 个 tile 各（单元, 槽）的 ms、排序权重」
~ 「行按槽号序 f32 相加」→「行各乘行 scale、按槽号序 f32 累加」
~ 「| 读第 i+2 个 tile 的 loc」→「| 读第 i+1 个 tile 的 ms、排序权重 | 读第 i+2 个 tile 的 loc」
```

</details>

<details><summary>Ⓚ 读本卡 out · Qwen 流式（#9；和 Ⓘ 一起用）：C 已把各路由原子加进本卡 out，X 直接读它的行当本卡的 partial：没有 loc、不用加</summary>

```diff
-   → 读第 0 个 tile 的 loc…
-      | 读第 1 个 tile 的 loc
+   → 发读第 0 个 tile 第 0 步在本卡 out 里的行（系统级；没有 loc）
  …
-       等本步的行 → …
+       等本步的行（本卡 out 里的行就是本卡的 partial，不用加）
  …
-       → [s = U − 1] 等第 i+1 个 tile 的 loc…
+       → [s = U − 1] 发读第 i+1 个 tile 第 0 步在本卡 out 里的行
~ 「（空的 M 块不计算」→「（原子加进本卡 out；空的 M 块不计算」
~ 「；每个 token 11 个槽（11 条路由）」→「；C 已把每个 token 的 11 条路由原子加进本卡 out」
~ 「发读本 tile 第 s+1 步的 routes 行」→「发读本 tile 第 s+1 步在本卡 out 里的行」
```

</details>

<details><summary>Ⓛ home 卡求和 · DP（#12）：各卡的 token 各自切 tile，tile 的 owner 是 token 的 home 卡；Y 只写 home 卡自己的行、不写 landing；gather 只等、不拷</summary>

```diff
  gather（第二个 kernel…
  …
-     → 先发读 landing 里它们的全部行…
~ 「gather（第二个 kernel：」→「gather（第二个 kernel，只等、不拷：」
~ 「tiles = ⌈M / 4⌉ 个，tile t 归卡 t % 4」→「各卡的 M_r 个 token 各切 ⌈M_r / 4⌉ 个，共 tiles = 4 × ⌈M_r / 4⌉ 个，tile t 归卡 t % 4 = 它的 token 的 home 卡」
~ 「→ 写穿 owner 的 inbox」→「→ 写穿 owner（token 的 home 卡）的 inbox」
~ 「→ 写本卡 out → 写穿其余 3 张卡的 landing」→「→ 写本卡 out（只有本卡 token 的 [M_r, H] 行，不写 landing）」
```

</details>

- **关键设计**：Down 后单独求和时通信露出 12–33%，藏进 Down 后 M ≥ 4096 藏住其中的 28–61%。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **藏通信的收益**：Down 后单独求和时露出的通信占 DS 12–21%、Qwen TP4 22–24%、TP2 23–33%（提交信息）；Qwen TP2 整体是「单卡 Down + `reduce_flag`」的 0.87–0.90×。
- 角色细节：每个 N 段的 C 数量固定（空的 M 块也算一个），所以完成计数满了就是这个 N 段算完了；prefill N 段 0 的 C 还写 `loc`（多余，3.4 D），所以 X 要等 N 段 0；Qwen stream 的 C 原子加进 `out`、X 直读 `out`，没有 `routes`；Qwen 与 DP 的 prefill 由 X 边加边乘行 scale；Y 等不齐时 AG 带中毒位（2.4）。DS DP 与 Qwen TP4 M > 8192 切 4 段（下表）。
- grid 排列：`C(q)` = N 段 `q` 的全部计算 WG，按先后切成前 2/8、中 4/8、后 2/8，取整到 4 的倍数；`X(q)` 插在 `C(q+1)` 的 2/8 处、`Y(q)` 插在 6/8 处。时间线里时间向右，`X(q)`、`Y(q)` 与 `C(q+1)` 在同一批 CU 上交错跑。完成计数用设备级原子加、系统级轮询；gather 寄存器 `down_ar_gather` 16–88 个、`down_rs_wait` 7–14 个（变体表的 7–88 是两者合写）。

**X / Y / gather 怎么分活**（源码；C 的个数见本节的任务划分）：
- X：N 段 `q` 的第 `j` 个 X（共 `n_X` 个，末 N 段 `n_XT` 个；`n_X`、`n_Y`、`G_X`、`G_Y` 即下表的「每个 N 段 X / Y」「每组 tile X / Y」）取 tile `j`、`j + n_X`、…；一个 tile 有 `TT` × N 段宽 / 512 个单元，4 个 wave 轮流取，一个单元 = 一个 token 的 512 个通道（每 lane 8 个）；每做完 `G_X` 个 tile，给这批 tile 的 owner 置一次 RS。
- 旗：RS 按（N 段，tile，来源卡）各一格，值 = 本次 epoch；AG 按（N 段，tile）写到其余各卡，等不齐时带中毒位。
- Y：只管归本卡的 tile（编号 % `W` = 本卡；DP 的 tile 按 home 卡编号），每 `G_Y` 个一组，第 `j` 个 Y 取第 `j`、`j + n_Y`、… 组；一组等这些 tile 的 `W` 份 RS 都到，按卡号序相加，写本卡 `out` 与其余卡 `landing`（DP 不写），再置 AG。
- gather：item =（N 段，tile），归本卡的跳过；item 数 ≥ 2048 时每个 WG 管 4 个，否则 1 个；每个 item 等它的 AG，再把 `landing` 的这几行拷进 `out`（DP 只等）。

**各形状的取值**（`TUNE`；「每组 tile」= X 每做完几个 tile 置一次 RS / Y 每次等几个 tile 的 RS）：

| 形状 / 档 | N 段宽度（× 512 通道） | 每个 N 段 X / Y | 末 N 段 X / Y | `TT` | 每组 tile X / Y |
|---|---|---|---|---|---|
| Qwen TP2 prefill（#11） | 1 / 1 / 1 / 1 / 1 | 32 / 16 | 256 / 128 | 8 | 4 / 2 |
| Qwen TP4 prefill `M ≤ 8192` | 1 / 1 / 1 / 1 / 1 | 64 / 32 | 256 / 128 | 8 | 4 / 2 |
| Qwen TP4 prefill `M > 8192` | 2 / 1 / 1 / 1 | 64 / 32 | 256 / 128 | 8 | 4 / 2 |
| DS / MTP AR prefill（#11） | 3 / 3 / 2 / 1 / 1 | 32 / 16 | 256 / 128 | 4 | 8 / 4 |
| DS / MTP DP prefill（#12） | 4 / 3 / 2 / 1 | 32 / 16 | 256 / 128 | 4 | 8 / 4 |
| stream（Qwen #9；DS / MTP #10） | 5 等宽：Qwen 1、DS / MTP 2 | 16 / 8 | 128 / 64 | 8 | 4 / 2 |

**N 段**：
- 宽度是 512 的整数倍：X / Y 的一个 wave 一次管一个 token 的 512 个通道；prefill 前宽后窄、末 N 段 512 通道：只有末 N 段的求和露在外面，窄的末 N 段把这条尾巴缩短。
- stream 档只能等宽（`H / S` 是 512 的倍数），这是实现约束：stream Down 的计算 WG 按「每个 N 段固定几个 N512 块」编号（`H / S` / 512 个，各段相同），编译时断言不带段宽表；prefill 的计算 WG 按段宽表取各段的起点与宽度。stream 档不等宽没实现、没测。
- 段数不能多：每多一段，每个 C 多一次序言、每个 M 块的激活多取一遍。DS 早先用 10 段，调完调度后首尾开销成了主项，改成 5 段；`H` 2560 等宽只能切 1 或 5 段（提交信息）；DS 只切 2 段慢 16–20%（实现报告）。
- DP 没有 AG、一段的求和更快：用更少更宽的段，4 段比 5 × 1024 快 1%。
- Qwen TP4 `M > 8192` 也用 4 段：每个 M 块的激活取 4 遍而不是 5 遍，M32768 0.987×。

**X / Y 个数怎么来的**（prefill 档：mf 实验记录；换现在的 C 计算体后重测过，取值不变，提交信息）：
- Qwen TP2：每个 N 段 32 / 16 比 64 / 32 快 1–3%；只把 X 加到 48 或 64，`M ≤ 4096` 慢 0–2%；X 减半普遍更慢。
- Qwen TP4：64 / 32；X 加到 96 或 128 在噪声内或更慢（M4096 慢 1%）。
- DS：64 / 32 慢 1.5–3%；末 N 段改 128 / 64 或 384 / 192 都在噪声内或更慢。
- DS 的 tile 4 个 token、每组 8 / 4 个 tile（每次置旗的 token 数与 8 个 token × 4 相同）：11 点 0.989–0.997×（提交信息）；16 个 token 一个 tile 慢 17–19%。
- stream 档的 16 / 8、128 / 64（M29 实测，9 个 case：Qwen TP2 / TP4 M512–2048、DS M1280、MTP M1152 / 1280）：每个 N 段 X 8 / 32 与 Y 4 在部分 case 两轮都慢 1–4%（Y 4 最差，Qwen TP4 M2048 1.04×）；Y 16 持平（只有 M2048 的一轮快约 2%）；末 N 段 64 / 32、256 / 128 在 ±1% 内。没有取值两轮都快 ≥ 1%，保持。

**插入位置**：
- 硬约束（不死锁）是 `X(q)` 排在它要等的 `C(0)`、`C(q)` 之后，`Y(q)` 在每张卡的 grid 里都排在 `X(q)` 之后（X 的插入点不晚于 Y 的）；WG 按编号启动，被等的 WG 编号更小、已经启动，它们自己也只等编号更小的，所以每个等待都会结束。
- X 若排到它要等的 C 之前：先上 CU 空转占位，这样的 X 占满所有位置时，那些 C 再也上不来，只能等到有界等待超时（输出作废、置错误位）。
- 约束之内是取舍：插得越早，X / Y 越可能在数据到之前就上 CU 空转、占着计算 WG 的位置；插得越晚，求和开始得越晚，与下一个 N 段计算重叠的时间越短。早期配置的线程跟踪：`X(q)` 要等派发走到 `C(q+1)` 的插入点才上 CU，`C(q)` 结束后 110–170 µs 才开始；`Y(q)` 在 `X(q)` 结束后约 170 µs 才开始，链路约 45% 的时间空着（mf 实验记录）。
- 扫过的位置（prefill 档，mf 实验记录）：Y 放在 `C(q+1)` 末尾（8/8）比 6/8 慢 0.5–2%（Qwen TP4 M8192–32768）；X 放到最前（0/8）没有稳定收益；X、Y 都往后挪（4/8、8/8）DS 慢 0.5–1.4%；另一轮重调：X、Y 提前或推后都在噪声内。
- 结论：参数空间基本平，2/8、6/8 是扫过后留下的默认值；早期提交里的「1/4、3/4」就是这同一组值。
- stream 档扫过 X 1/8–3/8、Y 5/8–7/8（M29 实测，同上 9 个 case）：都在 ±1.6% 内；X 1/8、Y 7/8 在 MTP M1280 两轮慢约 1.5%，Y 5/8 在 Qwen 快 0.2–1.6% 但没有两轮都 ≥ 1%，保持 2/8、6/8。

**藏通信的代价**：每个 N 段重新取一遍激活（M32768 计算多 28–37%），本卡的路由求和与 Down 抢带宽（提交信息）。

**RS 写进 owner 的 `inbox` 再由 Y 加**，不用远端原子加：远端原子让计算慢 13–43%（提交信息）。

**prefill 版改两处算术**，缩短 C 的收尾：
- 路由行舍入用平局远离 0（一次加法，最近偶数要两次）。
- Qwen 与 DP 的行 scale 改由 X 在求和时乘（按槽号序 `acc = fma(scale, row, acc)`，舍入一次）。
- 收益：C 收尾每 16 行的 VALU 10 → 6 条（源码）。换现在的计算体之前测过：主循环一次迭代每 wave 的 VALU DS DP 511 → 447 条（寄存器 248 → 235）、Qwen TP4 241 → 190（128 → 117），受影响的 19 个 prefill case 快 0.2–1.7%（提交信息）。
- DS AR 不移行 scale：换计算体后重测，kernel 只快 0.5–1%、66 例合计 < 0.05%，还要改用例期望的 bit，没做；换之前移了会让寄存器 250 → 276、每 SIMD 只剩 1 个 wave、慢 27–48%（都是提交信息）。
- bit 变（各卡一致、可复现）；stream 版不改算术，与「Down → `reduce_flag`」逐位相同。

**其余**：
- gather 每个 WG 管 `G` 个 item（≥ 2048 个 item 时 4 个，否则 1 个）：M8192–32768 快 0.5–1%。
- Qwen TP4 M > 8192 的 `routes` 另加非临时位：单个 Down 快 5.6%，但 X 读时 miss 更多，只在大批上划算。
- Qwen stream 档（原子加）：C 把结果原子加进本卡 `out`，X 直接读 `out` 的行当 partial，不需要 `routes` 与 `loc`。
- DP：owner 是 home 卡，Y 只写自己的 `out`；第二个 kernel 只等 AG、不拷（AG 告诉送出方它的 partial 已读完）。
- 不会死锁：C 从不等；X、Y 只等排在自己前面的 WG；gather 是下一个 kernel，只等 Y。

**分段 + SDMA（不用）**：Qwen TP2 `M ≥ 8192` 可把 token 分成前后两批，由拷贝引擎（SDMA）把前一批的 partial 推给对卡、藏在后一批的计算下，耗时是不分段的 0.90–0.96×（M8192–32768，逐位相同；其余形状与更小的 M 每批重读一遍权重，得不偿失）。它要自建用户态 SDMA 队列、保序排序与分批 kernel，约 1,300 行，为省代码不用。

**试过不行的**（实现报告与 mf 实验记录）：
- X、Y 合并（X 送完接着做 owner 求和与 AG，只等同号 WG、不死锁）：逐位正确，但慢 3–6%。
- X 置 RS 前不等预取读：「等写落地」连带等掉已发的预取读是有意的。访存计数读写共用、按发出顺序完成，要不等预取只能让 partial 写先于预取发出；预取本来在置旗后立刻被用，改序后每个 tile 等预取反而要连带等上一 tile 的远端 partial 写。实测整体慢 0.46%（37 个走 `Down_tp` 的 case 没有一例变快）。
- 求和放在旁路流上常驻：本机普通优先级的旁路流与主流串行执行，消费者先提交会一直等到超时。
- gather 并进 Down、输出放进对称堆、更细的统一 N 段、末 N 段再对半、小 M 强制走 prefill、按 token 分批排序：都没有收益（只记了结论）；XCD 重映射 ≤ 1%。
- 没做：C 常驻 + 跨 M 块预取（换现在的计算体之前的估算：Qwen TP4 已用满 128 个寄存器与 16 KiB LDS、每 CU 4 个 WG，预取要多 12 个寄存器或 12 KiB LDS，会掉到每 CU 3 个 WG；提交信息）。

</details>

### 3.6 shared expert

DS / MTP 的 FP8 shared expert 每个 token 都算、输出乘一个路由权重。按档三种形态（何时不算、理由与实测见本节折叠）：

| 形态 | 适用路径 | 做法 |
|---|---|---|
| 混合 | #2（DS M1–3、MTP M1–6）、#3（MTP） | 作末槽列并进 decode Gate/Up 与 Down（[3.2 A](#a-decode)、[3.4 A](#a-decode-单槽--混合)） |
| 槽对 + shared wave | #2（DS M4–6）、#3（DS） | Gate/Up 同上；槽对 Down 多 1 个 wave 算 shared（[3.4 B](#b-decode-槽对)） |
| 折叠 | #6–#8、#10–#12 | 下面三步，当一条路由并进求和 |

折叠形态：

- **用在哪**：#6–#8、#10–#12 中 DS / MTP 的 shared 分支，标签 `shared_fold_gemm_gateup` → `shared_fold_mid` → `shared_fold_gemm_down`。
- **输入 → 输出**：`xq` FP8 `[M, H]`、`xs`、shared 的 FP8 权重与路由权重 → `routes` 末 `M` 行的 bf16 shared 结果，`loc` 末槽列指向它。
- **任务划分**：

  | 变体 | 用在哪 | 每 CU 几个 WG（受什么限） | 寄存器 → 每 SIMD 最多几个 wave | LDS / WG | WG tile | wave 数 | wave / SIMD（每个 WG → 满载） | 排布 | 每个 wave 管什么 |
  |---|---|---|---|---|---|---|---|---|---|
  | `shared_fold_gemm_gateup`（aiter preshuffle GEMM） | #6–#8、#10–#12 中 DS / MTP 的 shared | 1–4（LDS） | 96–216 → 2–5 | 16–64 KiB | 按行数选 16–64 行 × 64–192 通道，K 每步 256 / 512；例 64 行 × 128 通道、K 每步 256 | 4 | 1 → 1–4 | 1×4 | tile 的全部行 × 第 `w`、`w + 4`、… 个 N16 块 |
  | `shared_fold_mid` | 同上 | 8（wave 上限） | 41–60 → 8 | 0 | ≤ 512 行时 4 行 × 640 通道（`I` 576 补零后的行宽），更多时 16 行 × 640 通道 | 4 | 1 → 8 | 4×1 | ≤ 512 行一个 wave 一行；更多时 4 行，16 个 lane 一行 |
  | `shared_fold_gemm_down`（同一个 GEMM） | 同上 | 4–16（LDS，小 tile 寄存器也同时到顶） | 40–96 → 5–8 | 4–16 KiB | 按行数选 16–64 行 × 32–128 通道，K 每步 128 | 4（≤ 48 行的 32 通道 tile 为 2） | 1 → 4–8 | 1×4（32 通道 tile 为 1×2） | 同 Gate/Up |

  - grid = (⌈行数 / tile 行数⌉, `N` / tile 通道数)（GEMM；`N` = 2·`I` = 1152 或 `H` = 5120，行很多时分批发），中间步 grid = ⌈行数 / 每 WG 行数⌉。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Gate/Up M1152（48 × 192 的 tile） | (24, 6) | 144 | 1.8 | 1 |
  | 中间步 M256（4 行一个 WG） | (64, 1, 1) | 64 | 0.8 | 1 |
  | 中间步 M1000（16 行一个 WG） | (63, 1, 1) | 63 | 约 0.8 | 1 |

  - Gate/Up 与 Down 都是 aiter 的 FlyDSL preshuffle FP8 GEMM，32 通道宽的 tile 在 Down ≤ 48 行时用；中间步做 `SiLU(gate)·up`、量化、乘路由权重，多 lane 一行时 `I` ≤ 320 用 8 个 lane、更大用 16 个。
- **数据放置**：中间步不用 LDS；它写的 FP8 `mid` 行宽补零到 128 的倍数（`I` 576 为 640，补的通道写 0），Down 的 K 取这个宽度，与加载时同样补零的 shared Down 权重对齐。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；kernel 之间的发射顺序；同一条流上按序执行。下图是主路径：stream 档的 #6–#8，shared 的三步在侧流上，求和 kernel 之前汇合；其他变体 = 主路径 + 改动包（变体表下的折叠，按字母顺序叠加），各变体的完整流程嵌在下面变体表里它那一行下面）：

```text
常量：shared 的 H = 5120、I = 576：Gate/Up GEMM 出 2I = 1152 通道（K 5120）；mid 行宽补零到 640 = Down GEMM 的 K，Down 出 5120 通道
      行数 = M（每个 token 一行；DP 为 4·M_r）；#6–#8 的 M ≤ 1536：两个 GEMM 都只发 1 次（Gate/Up 过 40960 行、Down 过 65536 行才分批）
主流：前端 → 记事件 → routed Gate/Up → 行量化 → Down → 等侧流 → 求和 kernel（moesum_lamport 或 reduce_flag）
侧流：（主流发出 routed Gate/Up 之后才发）等事件 → shared Gate/Up GEMM
      → 中间步（[M ≤ 512] 一个 wave 一行、一个 WG 4 行，否则 16 个 lane 一行、一个 WG 16 行；写 loc 末槽列）
      → shared Down GEMM（写 routes 末 M 行）
```

记号：`→` 同一条流上的先后（按序执行）；`[条件]` 成立才做；`for` 循环（这里是层在 host 上分批发 GEMM）、循环体缩进；「等事件」= 侧流等主流「记事件」之前的 kernel 做完；「等侧流」= 主流等侧流已发的 kernel 做完。

变体表（每个变体行下面是它各模型的完整流程，点开看；标题写在流水线主路径上叠了哪些改动包）：

<table>
<thead><tr><th>变体</th><th>用在哪</th></tr></thead>
<tbody>
<tr><td>stream 档，求和前汇合</td><td>#6（AR，M ≤ 1024）、#7、#8（DP）</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS / MTP（#6–#8） · 主路径</summary><pre>常量：shared 的 H = 5120、I = 576：Gate/Up GEMM 出 2I = 1152 通道（K 5120）；mid 行宽补零到 640 = Down GEMM 的 K，Down 出 5120 通道
      行数 = M（每个 token 一行；DP 为 4·M_r）；#6–#8 的 M ≤ 1536：两个 GEMM 都只发 1 次（Gate/Up 过 40960 行、Down 过 65536 行才分批）
主流：前端 → 记事件 → routed Gate/Up → 行量化 → Down → 等侧流 → 求和 kernel（moesum_lamport 或 reduce_flag）
侧流：（主流发出 routed Gate/Up 之后才发）等事件 → shared Gate/Up GEMM
      → 中间步（[M ≤ 512] 一个 wave 一行、一个 WG 4 行，否则 16 个 lane 一行、一个 WG 16 行；写 loc 末槽列）
      → shared Down GEMM（写 routes 末 M 行）</pre></details></td></tr>
<tr><td>stream 档，<code>Down_tp</code> 前汇合</td><td>#10（DS M1025–1536、MTP M1025–1365）</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS / MTP（#10） · 主路径 + Ⓐ 在 Down_tp 之前汇合</summary><pre>常量：shared 的 H = 5120、I = 576：Gate/Up GEMM 出 2I = 1152 通道（K 5120）；mid 行宽补零到 640 = Down GEMM 的 K，Down 出 5120 通道
      行数 = M（每个 token 一行；DP 为 4·M_r）；#10 的 M 1025–1536（MTP 到 1365）：两个 GEMM 都只发 1 次（Gate/Up 过 40960 行、Down 过 65536 行才分批） ◀Ⓐ
主流：前端 → 记事件 → routed Gate/Up → 行量化 → 等侧流 → Down_tp → gather ◀Ⓐ
侧流：（主流发出 routed Gate/Up 之后才发）等事件 → shared Gate/Up GEMM
      → 中间步（16 个 lane 一行、一个 WG 16 行；写 loc 末槽列） ◀Ⓐ
      → shared Down GEMM（写 routes 末 M 行）</pre></details></td></tr>
<tr><td>prefill 档，不开侧流</td><td>#11、#12</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS / MTP（#11、#12） · 主路径 + Ⓑ 不开侧流</summary><pre>常量：shared 的 H = 5120、I = 576：Gate/Up GEMM 出 2I = 1152 通道（K 5120）；mid 行宽补零到 640 = Down GEMM 的 K，Down 出 5120 通道
      行数 = M（每个 token 一行；DP 为 4·M_r）；#11 的 M ≥ 1537（MTP ≥ 1366）、#12 的 M_r ≥ 385（MTP ≥ 342），按行数分批发两个 GEMM ◀Ⓑ
主流（不开侧流）：前端 ◀Ⓑ
  for 批 = 0 … ⌈M/40960⌉ − 1（层在 host 上循环；各批约等分，每批 ≤ 40960 行，放得进 MALL） ◀Ⓑ
    shared Gate/Up GEMM（这一批的行） ◀Ⓑ
  → 中间步（全部 M 行一次发：16 个 lane 一行、一个 WG 16 行；写 loc 末槽列） ◀Ⓑ
  for 批 = 0 … ⌈M/65536⌉ − 1（层在 host 上循环；每批 65536 行，最后一批是余下的） ◀Ⓑ
    shared Down GEMM（这一批的行，写进 routes 末 M 行） ◀Ⓑ
  → routed Gate/Up → 行量化 → Down_tp → gather（#12 为只等、不拷的 rs_wait） ◀Ⓑ</pre></details></td></tr>
</tbody>
</table>

改动包（点开看；`-` 是叠加前的行，`+` 是换成的行，空格开头的是上下文，`…` 是中间略去的行，`~ 「a」→「b」` 把各行里的 a 换成 b）：

<details><summary>Ⓐ 在 Down_tp 之前汇合 · #10（M 1025–1536）：Down_tp 的求和 WG 要读 shared 行，侧流只与 Gate/Up、行量化并行；M > 512，中间步 16 个 lane 一行</summary>

```diff
~ 「#6–#8 的 M ≤ 1536」→「#10 的 M 1025–1536（MTP 到 1365）」
~ 「→ 行量化 → Down → 等侧流 → 求和 kernel（moesum_lamport 或 reduce_flag）」→「→ 行量化 → 等侧流 → Down_tp → gather」
~ 「[M ≤ 512] 一个 wave 一行、一个 WG 4 行，否则 16 个 lane 一行、一个 WG 16 行」→「16 个 lane 一行、一个 WG 16 行」
```

</details>

<details><summary>Ⓑ 不开侧流 · prefill 档（#11、#12）：shared 的三步排在前端之后、routed Gate/Up 之前，都在主流上；两个 GEMM 按行分批发（Gate/Up 每批 ≤ 40960 行、Down 每批 65536 行）</summary>

```diff
~ 「#6–#8 的 M ≤ 1536：两个 GEMM 都只发 1 次（Gate/Up 过 40960 行、Down 过 65536 行才分批）」→「#11 的 M ≥ 1537（MTP ≥ 1366）、#12 的 M_r ≥ 385（MTP ≥ 342），按行数分批发两个 GEMM」
- 主流：前端 → 记事件 → routed Gate/Up → 行量化 → Down → 等侧流 → 求和 kernel（moesum_lamport 或 reduce_flag）
- 侧流：（主流发出 routed Gate/Up 之后才发）等事件 → shared Gate/Up GEMM
-       → 中间步（[M ≤ 512] 一个 wave 一行、一个 WG 4 行，否则 16 个 lane 一行、一个 WG 16 行；写 loc 末槽列）
-       → shared Down GEMM（写 routes 末 M 行）
+ 主流（不开侧流）：前端
+   for 批 = 0 … ⌈M/40960⌉ − 1（层在 host 上循环；各批约等分，每批 ≤ 40960 行，放得进 MALL）
+     shared Gate/Up GEMM（这一批的行）
+   → 中间步（全部 M 行一次发：16 个 lane 一行、一个 WG 16 行；写 loc 末槽列）
+   for 批 = 0 … ⌈M/65536⌉ − 1（层在 host 上循环；每批 65536 行，最后一批是余下的）
+     shared Down GEMM（这一批的行，写进 routes 末 M 行）
+   → routed Gate/Up → 行量化 → Down_tp → gather（#12 为只等、不拷的 rs_wait）
```

</details>

- **关键设计**：shared 当作多一条路由写进 `routes`，由 routed 的求和一并加，不另做跨卡求和；矩阵乘都用现成 GEMM，本目录只写中间步（自写 Down 整层大 M 只快 1–3%，见折叠）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

**什么时候不算**：只有 token 的第一个 routed id ≥ 0 且末槽列是 `E` 时才算（ATOM 约定）；padding 行连 shared 一起丢掉，丢掉的不读权重，折叠时那一行写 +0。槽对 + shared wave 形态里，shared 的 `mid` 与 routed 一起行量化。

**权重的 scale**：shared 的 FP8 权重给的是 32 × 32 块的 E8M0 scale 时，加载时折成每行一个 2 的幂 scale（能把本行最大值放进 E4M3FN 的最小 2 的幂），元素按它重新舍入。
- 比本行最大块小的块指数下移、落进次正规数时多舍入一次：真实 shared expert 的相对 L2 误差约 1e-7。
- 与 FP4PTPC@97cc9b32 对主干层 shared 的折法逐字节相同。

**三种形态为什么这样分**（实测，提交信息）：
- 混合：不为 shared 另起 kernel：DS AR M4 混合是折叠的 0.91×（DP `M_r` 1 0.95×）。
- 槽对 + shared wave：混合的 wave 数随工作量涨：DS M4 混合是槽对的 1.02×（1.4）；M5–7 是折叠的 0.96–1.00×。
- 折叠：stream / prefill 的 routed kernel 不认 shared；把 shared 并进 stream 档 routed kernel 评估过：DS M16 只快约 1.5%、多约 700 行，没做。

**折叠什么时候算**：
- stream 档在侧流上：前端（DP 是排序）发完后侧流等主流（记一个事件），三个 kernel 在主流发出 Gate/Up 之后才发到侧流——主流的 Gate/Up 不会排到侧流后面（0.89–1.00×，对先发 shared）。
- #6–#8 里它与 Gate/Up、行量化、Down 并行，在求和 kernel 前汇合；#10 在 `Down_tp` 前汇合（X 要读 shared 行），只与 Gate/Up、行量化并行。
- graph 重放下一次分叉 + 汇合约 8 µs：stream 档用侧流是串行的 0.96–1.03×。
- prefill 档不开侧流（1.00–1.02×）。

**三步的细节**：
1. `shared_fold_gemm_gateup`：gfx942 上没有为这些形状调过的 CK 配置，preshuffle GEMM 更快；输入直接复用 routed 的 `xq`、`xs`，出 bf16 的 gate、up；行很多时分批，让每批输入放得进 MALL。
   - tile 按行数自选，多数快过 CK 的默认 kernel：N1152 M256 13.0 对 22.2 µs。
   - 刚过一轮 64 × 128 的 tile 时（N1152 M1152：162 个 tile 对 160 个位置）换 48 行的 tile（N 是 192 的倍数时再加宽到 192 通道）：整层 0.98–0.99×。
   - Gate/Up 从 4096 行起另配更宽的 tile（DS 与 MTP 的 shared 形状相同，都用它）：GEMM 本身 0.91–0.97×，逐位相同。
   - 约束：这个 GEMM 每个线程用一次 16 B 的读把 A tile 搬进 LDS（128 或 256 个线程）；A tile 不足「线程数 × 16」字节时会多搬 tile 以外的行，写进另一级 LDS 缓冲，而别的 wave 可能还在读它。
   - 实测：4 wave、16 行 × K128 的 tile 与别的 kernel 共用 CU 时偶发 8 × 16 的输出块出错；所以只选够大的 tile：选 tile 处断言 A tile（tile 行数 × K 步）≥ 线程数 × 16 字节，不满足就报错、不发 kernel。
   - 用例 `test_shared_gemm_tiles`（只用 CPU）对两个 GEMM 一次 launch 可能的全部行数 1–65536（含下面分批后的每批）逐个选 tile，核对都满足这条断言、K 步整除 K；Down 的两个小 tile（16 × 32 × 128、32 × 64 × 128）正好等于下限。
   - 每个 wave 的块：wave `w` 管 tile 的第 `w`、`w + 4`、… 个 N16 块（2 个 wave 的 32 通道 tile 隔 2），全部行，即 tile 行数/16 × 自己的 N16 块数个 16×16 MFMA 块：64 × 128 的 tile 每个 wave 4 × 2 = 8 个。
   - 分批按字节：每批输入 ≤ 200 MiB（放得进 256 MB 的 MALL），行数 = 200 MiB ÷ `H`（`H` 5120 为 40960 行，7168 为 29257 行），各批等分：`H` 5120 时到 40960 行每 1000 行 26.3 µs，57344 行起 32.2 µs。Down 每批 65536 行（再分小不更快）。
2. `shared_fold_mid`：≤ 512 行一个 wave 一行（延迟最短），更多时 8 或 16 个 lane 一行（字节相同）；不用 LDS。

   ```text
   读 token 的首个 routed id、末槽列 id 与路由权重 → 这行算不算 shared
   | 发读这一行的 gate、up（bf16）
   → 等 → 逐值（限幅）SiLU(gate)·up，不算的行置 0 → 行最大值 → scale
   → 量化（一个 wave 一行：逐值除法；多 lane 一行：倒数 + 2 次修正，有一行不在快路径范围就整个 wave 逐值除法）
   → 写 FP8 行（补零的通道写 0）→ 每行第 0 个 lane：写 scale × 路由权重、loc 末槽列（不算的行写 −1）
   ```

   - 每 lane 最多 5 组、每组 8 个值：`I ≤ 320` 用 8 个 lane，到 640 用 16 个（`I` 576 在 80 个槽里空 8 个）。
   - 一个 wave 一行时逐值做除法，多 lane 一行时经倒数（字节相同）：`I` 576 M256 3.6 对 4.8 µs、M1000 6.6 对 5.0 µs（一个 wave 一行对 16 个 lane 一行）。
3. `shared_fold_gemm_down`：同一个 preshuffle GEMM，K 取 `mid` 补零后的行宽（`I` 576 为 640）；tile 按行数自选，没有另调。
   - 试过自写 Down（只读真实的 `I`；每 lane 写 16 B 且与后面通道的 MFMA 交叠；大 M 另有常驻乒乓版）：Down 本身是 preshuffle 的 0.84–0.86×（`I` 576 M1024–4096），输出逐位相同。
   - 但折到整层只快 1–3%：≥ 4096 行时用它的整层耗时（里程碑 M5 去掉它时，对前一提交 M4a 的同卡 ABBA 计时）是现在的 0.968–0.990×（MTP，最低是 DP `M_r` 8192）、0.981–0.994×（DS）；为省约 700 行不用。

**两个 GEMM 的资源**（各 tile 编译产物；DS 与 MTP 的 shared 形状相同，`H` 5120、`I` 576）：
- LDS 只放 A tile 的两级缓冲（`tile 行数 × K 步 × 2` 字节），B 在寄存器里两份轮换，A、B 都提前 1 个 K 步；都没有溢出。
- 每 CU 几个 WG 几乎都受 LDS 限：Gate/Up 的 tile 都大，每 CU 只放 1–4 个 WG，满载每 SIMD 1–4 个 wave；Down 的 K 只有 640、tile 小，每 CU 4–16 个。

| GEMM（N × K） | tile（行 × 通道 × K 步） | 一次 launch 的行数 | 寄存器（VGPR / AGPR → 分配） | SGPR | LDS / WG | 每 WG 几个 wave | 每 SIMD 最多几个 wave（寄存器） | 每 CU 几个 WG（受什么限） | 满载每 SIMD 几个 wave |
|---|---|---|---|---|---|---|---|---|---|
| Gate/Up（1152 × 5120） | 16 × 64 × 512 | 1–64 | 92 / 0 → 96 | 34 | 16 KiB | 4 | 5 | 4（LDS） | 4 |
| Gate/Up | 32 × 64 × 512 | 65–256 | 108 / 0 → 112 | 34 | 32 KiB | 4 | 4 | 2（LDS） | 2 |
| Gate/Up | 64 × 128 × 512 | 257–512 | 216 / 0 → 216 | 34 | 64 KiB | 4 | 2 | 1（LDS） | 1 |
| Gate/Up | 64 × 128 × 256 | 513–1024、1153–4095 | 128 / 0 → 128 | 31 | 32 KiB | 4 | 4 | 2（LDS） | 2 |
| Gate/Up | 48 × 192 × 256 | 1025–1152 | 132 / 0 → 136 | 31 | 24 KiB | 4 | 3 | 2（LDS） | 2 |
| Gate/Up | 64 × 192 × 256 | 4096–40960（分批后每批最多 40960 行） | 156 / 0 → 160 | 31 | 32 KiB | 4 | 3 | 2（LDS） | 2 |
| Down（5120 × 640） | 16 × 32 × 128 | 1–48 | 34 / 0 → 40 | 34 | 4 KiB | 2 | 8 | 16（寄存器、LDS 与 WG 上限） | 8 |
| Down | 32 × 64 × 128 | 49–192 | 40 / 0 → 40 | 34 | 8 KiB | 4 | 8 | 8（寄存器与 LDS） | 8 |
| Down | 64 × 128 × 128 | 193–65536 | 90 / 0 → 96 | 31 | 16 KiB | 4 | 5 | 4（LDS） | 4 |

</details>

## 4. 资源与占用一览

总览：每个 kernel 每 CU 能同时放几个 WG、CU 放满时每个 SIMD 几个 wave、提前量；寄存器、LDS、WG tile、wave 数与排布只写在第 3 节各卡的变体表里（「详见」链过去）。数字取自当前代码的编译产物（kernel 名省略前缀 `a8w4_`）；#4 的 custom all-reduce 是 aiter 的现成 kernel，不列。gfx942：每 SIMD 512 个寄存器（VGPR + AGPR），8 个一档、最多 8 个 wave；SGPR 每 SIMD 800 个；LDS 每 CU 64 KiB（512 B 一档）。每 CU 几个 WG = ⌊4 × 每 SIMD 上限 ÷ 每个 WG 的 wave 数⌋（最多 16 个，单 wave 的 WG 32 个），再受 LDS、SGPR 限；括号写哪个限，「wave 上限」= 已到每 SIMD 8 个 wave。`Down_tp` 的求和 WG 资源同计算体。

| kernel | 详见 | 每 CU 几个 WG（受什么限） | wave / SIMD（满载） | 提前量 / 在途 |
|---|---|---|---|---|
| ① `quant_ag` | [3.1 A](#a-dp-入口) | 4（寄存器） | 4 | — |
| ① `stream_prep` / `stream_sort` | [3.1 B](#b-排序与量化) | Qwen 6（寄存器与 LDS）；DS、MTP 4（寄存器） | 6；4 | 下一轮 4096 条路由的读在途 |
| ② `gateup_decode` | [3.2 A](#a-decode) | Qwen 6（成对的 8 wave WG 3）；DS、MTP 混合 4；混合的 DP 版 3（寄存器） | 6；4；3 | 每 wave 先发 6 对（DP 版全部先发） |
| ② `gateup_stream_bmB` | [3.2 B](#b-stream) | BM 16 / 32 / 64：7 / 5（Qwen TP2 6）/ 4（寄存器；BM 64 也受 LDS）；5 wave 的 WG 5 / 4 | 7 / 5–6 / 4；5 wave 的 WG 6–7 / 5 | 权重提前 5 个 K64 步；激活：Qwen BM 16 / 32 为 4 槽环（逐步搬），其余两组环 |
| ② `gateup_prefill` 4 wave 版 | [3.2 C](#c-prefill-4-wave-版) | 4（寄存器与 LDS） | 4 | 权重 2 个 K128 步，激活 2（`H ≤ 2560`；有效行数 64 时在阶段后半发）或 1 |
| ② `gateup_prefill` 持久化版 | [3.2 D](#d-prefill-持久化乒乓版) | 1，常驻（寄存器） | 2（两组各 1） | 跨项提前 2 个 K128 步，每 CU 约 32 条读在途 |
| ③ `row_quant_fp8` / `row_quant_decode` | [3.3](#33-行量化) | 8（wave 上限）；DS、MTP prefill 的 bf16 `mid` 5（寄存器） | 8；5 | — |
| ④⑤ `down_decode[_mixed]_{ar,rs}` | [3.4 A](#a-decode-单槽--混合) | Qwen 2（wave 上限）；DS 2、MTP 4（寄存器） | 6 / 6 / 6 / 4；4；4 | 单槽先发 3 个 K64 步，混合全部先发 |
| ④⑤ `down_decode_pq[_mixed]_{ar,rs}` | [3.4 B](#b-decode-槽对) | Qwen TP2 9（寄存器）；TP4 10、DS 8（wave 上限） | 7 / 7 / 7 / 6；8 / 8 / 7 / 7；8 | 先发 6 个 K64 步 |
| ④ `down_stream_bmB` | [3.4 C](#c-stream) | BM 16 单 wave：Qwen 20、DS / MTP 16（寄存器）；DS / MTP BM 32 3（LDS）；MTP BM 64 1（寄存器与 LDS） | 5；4；3；2 | 提前 1 对（MTP 8 wave 版每 wave 只有 2 对，也是 1 对） |
| ④⑤ `down_stream_bmB_ar`（流式 `Down_tp`） | [3.4 C](#c-stream) | BM 16 5；BM 32 4 / 4 / 3 / 3（Qwen TP4 / TP2 / DS / MTP）；BM 64 3 / 2 / 1（Qwen TP2 / TP4 / MTP） | 5；4 / 4 / 3 / 3；3 / 2 / 1 | BM 16 / 32 提前 1 对，BM 64 提前 2 对 |
| ④⑤ `down_prefill_bm64_{ar,rs}` | [3.4 D](#d-prefill) | Qwen TP4 4、TP2 3（寄存器与 LDS）；DS、MTP 2（寄存器） | 4；3；2 | 1 个 N64 块，均摊在各 K64 步；收尾延后多 15–21 个寄存器 |
| ⑤ `moesum_{ar,rs}_lamport` | [3.5 B](#b-路由求和与跨卡求和合一) | 8（wave 上限） | 8 | — |
| ⑤ `ar_flag` / `moesum_rs_flag` | [3.5 C](#c-down-之后单独规约) | 7（SGPR） | 7 | — |
| ⑤ `down_ar_gather` / `down_rs_wait` | [3.5 D](#d-求和藏进-down-的-n-段) | 5–8（寄存器） | 5–8 | — |
| shared `shared_fold_gemm_gateup` / `shared_fold_gemm_down`（aiter preshuffle GEMM） | [3.6](#36-shared-expert) | Gate/Up 1–4、Down 4–16（LDS） | Gate/Up 1–4；Down 4–8 | A、B 各提前 1 个 K 步（A 两级 LDS 缓冲，B 两份寄存器） |
| shared `shared_fold_mid` | [3.6](#36-shared-expert) | 8（wave 上限） | 8 | — |

<details><summary>溢出与数据来源</summary>

- 真正把寄存器溢出到 scratch 的只有 DS / MTP 的 4 wave prefill Gate/Up（每 lane 12 B）；其余 kernel 的溢出是 SGPR 借用 VGPR 的 lane，不写内存。
- DP 的 `a8w4_stream_sort` 与 `a8w4_stream_prep` 是同一个编译好的 kernel（参数相同），DP 运行时只发排序 WG，所以占用就是 `stream_prep` 的。
- MTP AR 的混合 Down（`a8w4_down_decode_mixed_ar`，4 个槽列）与 DP 版相同：每 WG 4 个 wave、104 个寄存器、LDS 3200 B；MTP 的混合 decode Gate/Up 102 个寄存器。

</details>
