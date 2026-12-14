# mega_moe_tp_gfx942：kernel 设计（从前往后）

<!-- 维护约定：只写当前实现；展开层不写开关名、指令名、函数名；被链接的标题不放下划线、反引号与 ①–⑤；占用取自编译产物，改代码后重导。 -->

> 读法：每节先给主线；「为什么这样排 · 实测 · 试过不行的」折叠在节末，需要时展开。路径编号 #1–#12、各形状的 M 区间、性能与测试见 [README.md](README.md)。
> 数字：「0.94×」= 耗时是对比方案的 0.94 倍；「单卡测量」= 移植前单卡 op 任务的测量，本仓库 bench 不复现；「推断」= 由文中机制推出、没有单独实测；「依据未记录」= 没有记录；其余是实测，记录在本文或提交信息里。

## 1. 整体

### 1.1 一次调用：五步 × 三档

`W` 张卡各算中间维的 1/`W`（本卡 `I` 切片），得出整层输出的一份 partial，`W` 份相加即结果。一次调用分五步，按批大小分三档：档决定本卡怎么算，输出字节 `M·H·2` 决定 ⑤ 怎么做（各形状的档界见 [README 3.1](README.md#31-分档与跨卡求和)）。格子是这一步的 kernel（省略前缀 `a8w4_`，链到第 3 节）：

| 档 | ① 前端 | ② Gate/Up | ③ 行量化 | ④ Down | ⑤ 跨卡求和 |
|---|---|---|---|---|---|
| decode（#1–#3） | 不排序；DP 先过 [`quant_ag`](#a-dp-入口)（Pro、DS 的 DP 并进 ②：[`gateup_decode_ag`](#a-decode)） | [`gateup_decode`](#a-decode)，核内量化 `x`（DS AR M 2–6：②④⑤ 在一个 kernel，[`decode_fused_ar`](#整层单-kernel)） | 单槽 / 混合并进 ④；槽对用 [`row_quant_decode`](#33-行量化) | [`down_decode[_mixed]_{ar,rs}`](#a-decode-单槽--混合)、[`down_decode_pq[_mixed]_{ar,rs}`](#b-decode-槽对) | 融在 ④ 末步：[decode 交换](#a-decode-交换) |
| stream（#4–#10） | [`stream_prep`](#b-排序与量化)（DP：`stream_sort`；DS DP4 `M_r` 16–864 的排序并进入口：[`quant_ag[_head]_sort[_det]`](#a-dp-入口)，256–864 是 H 切的确定性排序，另发全收集；`w2h_only` 的 DP 层 5–1120 全是后者） | [`gateup_stream_bmB`](#b-stream)（DS DP4 `M_r` 401–864：`_ag` 版，入口的行汇集并进来；256–864 收尾写进 H 切落地槽：`_h`） | [`row_quant_fp8`](#33-行量化)（DS DP4 并进 ②：`_q` 版） | [`down_stream_bmB`](#c-stream)（DS DP4 `M_r` 256–864：H 切的 `down_stream_h_bmB_sh_g128`） | #4 `custom_all_reduce`；#6、#7 [`moesum_{ar,rs}_lamport`](#b-路由求和与跨卡求和合一)；#5、#8 [`ar_flag` / `moesum_rs_flag`](#c-down-之后单独规约)；#9、#10 [流式 `Down_tp`](#d-求和藏进-down-的列块)，与 ④ 同一 kernel；DS DP4 `M_r` 256–864 走 [H 切](#e2-stream-档的-h-切)：`route_sum_h_s` → `hsplit_push` → `hsplit_y_s`（层不建 H 切时 401–704 的 #8 用 `down_stream_bm64_rs_sh` → `down_rs_wait`） |
| prefill（#11、#12） | `stream_prep`（DP：`stream_sort`） | [`gateup_prefill_bm64_bn128_tk128`](#c-prefill-4-wave-版)；路由多时换[持久化版](#d-prefill-持久化乒乓版) | `row_quant_fp8` | [`down_prefill_bm64_{ar,rs}`](#d-prefill) | 与 ④ 同一 kernel：[`Down_tp` + gather](#d-求和藏进-down-的列块) |

- **decode**：瓶颈是读权重的延迟与指令数、kernel 与 WG 的固定开销；最好 MI300X 2.62 TB/s（DS TP4 M16，占峰值 49% / 占可达 58%；DS DP4 `M_r` 4 为 2.60），MI308X 1.37 TB/s（26%，旧测量）；MI300X 的数都取自 README 第 4 节的生成块（现行代码），下同。
- **stream**：瓶颈是读一遍权重的带宽；最好 MI300X 3.76 TB/s（DS TP4 M128，71% / 83%），MI308X 2.70 TB/s（51%，旧代码的 DS M128）。
- **prefill**：瓶颈是 MFMA 吞吐；`Down_tp` 最好 MI300X 446 TFLOPS（DS TP4 M32768，占峰值 17.0%），MI308X 297 TFLOPS（占 606 的 49%，旧代码的 DS DP `M_r` 8192）；H 切见下一条。
- **H 切**（#12 的 DS DP4 `M_r` ≥ 1409）：② 换[大行 tile 版](#e-prefill-大行-tile-版h-切)（同 expert 两块一 tile × 一个 128 列组，按排序顺序；收尾按 1×128 组量化，③ 并进 ②；层的 `HSPLIT_GU_LM` 关时为持久化版的 [Ⓖ 1×128 收尾量化](#d-prefill-持久化乒乓版)，`HSPLIT_G128` 关时为 Ⓠ），④⑤ 换 [H 切 Down](#e-prefill-h-切) 与 [全收集与推送](#e-h-切的全收集与推送)：每卡用 128 / 256 行大 tile（`M_r` ≤ 4096 / 更大）算 `H` 的四分之一列、整个 `K`，跨卡只推本卡列的 token 和。瓶颈是 MFMA 与功耗墙：稳态顶着约 750 W，时间 ≈ 每次调用的能量 ÷ 墙功率（[1.5](#15-功耗墙与两种口径)），H 切省的是读 W 与写回、读回整 `H` partial 的能量；`M_r` 8192 701 TFLOPS（占峰值 27% / 占本机可达 62%，MI300X）。
- **stream 档的 H 切**（#8 的 DS DP4 `M_r` 256–864）：② 收尾把 `mid` 按每卡 `I` 切片的 1×128 组量化进落地槽（[Ⓠ](#b-stream)），④⑤ 换 [stream 版 H 切](#e2-stream-档的-h-切)：每卡读与 prefill H 切同一份的 w2h，算 `H` 的四分之一列、整个 `K`，跨卡改成 `mid` 全收集加 token 和推送；排序并进入口（[Ⓓ](#a-dp-入口)）。瓶颈是读一遍权重的带宽加功耗墙（小批每次调用的能量）；`M_r` 512 2.22 TB/s（42% / 49%，MI300X）。
- **峰值与分母**（四个 TFLOPS 分母各属一台机器、一种精度）：606 = MI308X 的 FP8 峰值（MI308X 的旧数用它，带宽 5.3 TB/s）；2614.9 = MI300X 的 FP8 稠密 spec 峰值（MI300X「占峰值」，带宽 5.3 TB/s）；1135 = MI300X 本机实测的 FP8 GEMM 可达（「占本机可达」，HBM 读 4.55 TB/s；上面 MI300X 的数与 H 切两行，括号里是「占峰值 / 占可达」）；1307.4 = MI300X 的 BF16 稠密峰值，只有 README 第 4 节旧 100 例的生成块用它算占比（同一 TFLOPS 的占比是 2614.9 口径的两倍），跨块比较先换成同一分母；TB/s、TFLOPS = bench 给出的每次调用数据量 / 运算量 ÷ 中位耗时，字节与 FLOPs 按本卡 `I` 算。
- **排序块 `BM`**（标签里 `bmB` 的 B）：stream 档按 `R` 取，`R ≤ 12` 取 16、`≤ 28` 取 32、否则 64（Pro AR 的两个界是 0.75 / 13、DP 0.75 / 25）；prefill 固定 64。
- **末步带求和**：层在各档末步（decode / prefill 的 Down，stream 的 Down 或末次求和）直接发带跨卡求和的 kernel，所以 ④⑤ 常是同一个 kernel；只有 #4 在 Down 后另做 all-reduce；shared 见 [3.6](#36-shared-expert)。
- **`Down_tp`**：指跨卡求和融进 Down 的那一族 kernel（`a8w4_down_stream_bmB_ar`、`a8w4_down_prefill_bm64_{ar,rs}`（Pro AR M ≥ 8192、DS AR M ≥ 8192 为多算 shared Down 的 `_ar_sc`）加 `a8w4_down_ar_gather` / `a8w4_down_rs_wait`；流式的有 AR 版与 DS DP4 `M_r` 401–704 的 `_rs` 版（只在层不建 H 切时），其余 DP stream 档在 Down 之后单独求和或走 H 切），模块 down_tp.py。

<details><summary>算的是什么 · 为什么分三档 · 离峰值多远 · 软件分层</summary>

**算的是什么**（每卡在自己的 `I` 切片上）：

```text
Gate/Up  对每条路由 (t, k)，e 是它的 expert：  g, u = W1[e] · x[t]          本卡 I 个 gate 通道、I 个 up 通道
                                             mid[t, k] = SiLU(g) · u       DS / MTP 先把 g 限到 ≤ L、u 限到 [−L, L]（L = 10）
Down     对每个 token t：                     out[t] = Σ_k w[t, k] · ( W2[e_k] · mid[t, k] )   H 个输出通道
跨卡                                          y[t] = 各卡 out[t] 之和
```

- 量化之后矩阵乘实际算「解码后的 FP8 权重 × FP8 激活」，收尾补乘三项：权重每通道的**通道因子**、激活每行的 **scale**，Down 再乘**路由权重** `w[t, k]`。
- 支持的 5 种层、AR / DP 的输入输出约定见 [README 第 1 节](README.md#1-是什么与支持范围)；分档常量按 Qwen / DS / MTP 的 4 种层（MI308X）与 Pro（8×MI300X）各自实测调过。

**为什么分三档**：`M` 越大，每个 expert 分到的行越多。

- decode：路由没几条，排序与按块计算不划算（64 行排序块在 M128 时约 95% 是填充，单卡测量），所以不排序：Gate/Up 一个 WG 管一条路由的 16（或 32）个通道，Down 一个 WG 管一个 token 的一段 `H`。
- stream：每个 expert 几到几十行，一份权重基本只用一次：用小排序块，权重直读寄存器、只读一遍，激活全 WG 共享。
- prefill：一份权重被整块 64 行共用：用 LDS 双缓冲把读、搬、解码、收尾都藏在 MFMA 下面。

**离峰值多远**（MI308X 的旧测量：[README 第 4 节](README.md#4-性能与精度) MI308X 列里本实现的最好点，DS 是旧代码；那一列的 MTP 各行含旧 `TUNE` 下的 DS，所以下表 DS 的两个数在 README 里记在 moesum_lamport 行与 MTP prefill 行；峰值见上）：

| 档 | 瓶颈 | 最好（占峰值） | 差距主要在哪 |
|---|---|---|---|
| decode #1–#3 | 读权重的延迟与指令数、kernel / WG 固定开销 | 1.37 TB/s（26%，Qwen TP4 M8）；DS / MTP 1.35 | 单卡测量：每个 kernel 约 2.3–2.5 µs、每个 WG 序言 1.5–2.7 µs 的固定开销与 FP4 解码 VALU 各占差距的三到四成 |
| stream #4–#10 | 读权重的带宽 | 2.70 TB/s（51%，DS M128，`moesum_lamport`）；`Down_tp` 的 #9、#10 1.90（36%） | 解码 VALU、激活搬运与读权重争发射；单卡测量：块 16 的 Gate/Up 差距约六成是解码 VALU |
| prefill #11、#12 | MFMA 吞吐 | 297 TFLOPS（49%，DS DP `M_r` 8192）；Qwen TP2 231（38%）、TP4 176（29%） | 单卡测量：功耗限频下 FP8 MFMA 持续只有约 450 TF；离它的差距散在各步，没有逐项分解的实测：Gate/Up 持久化版 MFMA 忙 81.6%（3.2 D），`Down_tp` 每列块重取激活、M32768 计算多 28–37%，末块求和与 gather 露在外面（3.5 D）；Qwen TP4 的 `I` 只有 192，Down 每列步 MFMA 少、访存发射跟不上（K192 访存停顿 17%） |

**MI300X 上 Pro 各档最耗时的 kernel**（bench 的逐 kernel 模式 `--kernels` 跑一次 8 例，未冻结；怎么测、怎么算见 [README 第 4 节](README.md#4-性能与精度)）：
耗时取各卡中位里最慢的，括号是占这次调用 kernel 时间和；TFLOPS、TB/s 后的括号是「占峰值 / 占可达」，XGMI 每链路 GB/s 后的是占可达。
峰值是 MI300X spec（FP8 稠密 2614.9 TFLOPS、HBM 5.3 TB/s），可达是本机实测（FP8 GEMM 1135 TFLOPS、HBM 读 4.55 TB/s、XGMI 每链路 41.6 GB/s，测法见 bench 注释）。
「等待」= kernel 里含跨卡等待；「重叠」= 与副流上的 kernel 同时跑，耗时被挤长、单看它的 TFLOPS 偏低。

| 档（case，同次运行的整层 ÷ 对照） | 本实现最耗时的 kernel | µs（占比） | TFLOPS（占峰值 / 占可达） | TB/s（占峰值 / 占可达） | XGMI 每链路 GB/s（占可达） | 对照同一步 |
|---|---|---|---|---|---|---|
| decode：TP8 M1（0.61） | `gateup_decode` | 9.0（51%） | 8.56（0.3% / 0.8%） | 2.57（48% / 56%） | — | 同一 kernel 14.9 µs、1.18 TB/s（22% / 26%） |
| decode：TP8 M8（0.74） | `gateup_decode` | 41.2（54%） | 14.9（0.6% / 1.3%） | 3.37（64% / 74%） | — | 对照走 stream：Gate/Up 43.2 µs、3.08 TB/s（58% / 68%） |
| decode：DP8 `M_r` 1（0.73） | `gateup_decode` | 42.6（47%） | 14.5（0.6% / 1.3%） | 3.27（62% / 72%） | — | 同上：Gate/Up 44.8 µs、3.00 TB/s（57% / 66%） |
| stream 块 32：TP8 M128（0.96） | `gateup_stream_bm32`，重叠 | 221.6（36%） | 38.1（1.5% / 3.4%） | 4.33（82% / 95%） | — | 同一 kernel 224.4 µs |
| 流式 Down_tp 块 64：TP8 M1024（1.03） | `down_stream_bm64_ar`，等待 | 288.9（31%） | 117（4.5% / 10%） | 2.78（53% / 61%） | 12.7（31%） | Down 165.9 + 拷贝 9.5 + all-reduce 121.9 µs（XGMI 30.1 GB/s，72%）共 297.3 µs；差在 Gate/Up：本实现块 64 290.0 µs、对照块 32 280.2 µs |
| 流式 Down_tp 块 64：TP8 M1280（1.02） | `down_stream_bm64_ar`，等待 | 318.6（32%） | 133（5.1% / 12%） | 2.70（51% / 59%） | 14.4（35%） | Down 176.6 + 拷贝 10.9 + all-reduce 147.5 µs 共 335.0 µs；Gate/Up 307.1 对 295.8 µs |
| prefill：TP8 M4096（0.85） | `down_prefill_bm64_ar`，等待 | 641.2（49%） | 211（8.1% / 19%） | 2.29（43% / 50%） | 22.9（55%） | Down 338.2 + 路由求和 124.6 + RCCL all-reduce 392.5 µs（XGMI 37.4 GB/s，90%） |
| prefill：DP8 `M_r` 512（0.76） | `down_prefill_bm64_rs`，等待 | 522.9（28%） | 259（9.9% / 23%） | 2.71（51% / 59%） | 14.0（34%） | Down 338.6 + 路由求和 125.4 + RCCL reduce-scatter 229.1 µs（XGMI 32.0 GB/s，77%）；Gate/Up 本实现 511.0（与侧流的本地 shared 重叠）、对照 494.6 µs |

**软件分层**（代码入口见 [README 第 7 节](README.md#7-代码与文档索引)）：

```text
TP 层（mega_moe_tp_gfx942.py）
  · 建层：查 SUPPORTED；权重反 shuffle 后由 weights.py 转成私有布局（2.1）；按「通信器 + H + 批上限」共享
    hipIpc 对称工作区（inbox / landing / 旗 / epoch / 奇偶位）；拥有分档表 TUNE、等待超时的错误位与集体重置
  · 每次调用：校验参数（两种模式同一份）→ DP 先发入口 kernel（3.1 A）→ 按 M 与 R 选档、依次发本档的 kernel
    （无 host 同步，可被 CUDA graph 捕获）；DS、Pro 的 stream 档按 M 把 shared 并进 routed（3.6 C），
    其余 stream 档的折叠 shared 放侧流（3.6 A），
    Pro DP8 prefill 档的本地 shared 从入口之前就在侧流上（3.6 B）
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
| `H`、`I`、`E`、`TOPK`、`K`、通道 | hidden；本卡中间维（权重补零到 64 的倍数）；routed expert 数；每 token 的 routed 路由数；矩阵乘的约减维（Gate/Up 为 `H`，Down 为 `I`）；权重一行算出一个输出**通道** |
| 路由、槽、槽列 | token `t` 的第 `k` 条路由 `(t, k)` 叫槽 `k`；路由张量 `[M, 槽列数]` 的第 `k` 列叫**槽列** `k`：槽列数 = `TOPK`，带 shared 的层（DS / MTP / Pro）另加末槽列 FP8 shared（id = `E`）；id −1 = 屏蔽，按 0 算 |
| `R` | `M·TOPK/E`：每个 expert 平均分到的路由数（不含 FP8 shared），分档的主要依据 |
| 排序块、`BM`、排序行、子块 | 路由按 expert 分组、每个 expert 补齐到 `BM`（16 / 32 / 64）行的整块，同块同属一个 expert，有效行在前、填充行在后；块里一行叫排序行，每 16 行一个子块 |
| `x` → `xq`、`xs`；`mid` → `mq`、`ms` | 输入 bf16 `[M, H]`；Gate/Up 的输出，每条路由一行、按 `(token, 槽)` 存 → 按行量化成的 FP8 与每行 scale |
| `routes`、`loc`、`out` | Down 按排序行写的 bf16 行；`loc[t, k]` = 路由 `(t, k)` 在 `routes` 里的行号（< 0：没有）；本卡输出 bf16 `[M, H]` |
| partial、owner、home | 一张卡在本卡 `I` 切片上算出的整层输出；负责把 `W` 份 partial 相加的卡；DP 中 token 所属的卡（`home = t // M_r`） |
| 列、列块、列组、token tile | Down 的输出通道沿 `H`，也叫列；列块 = 跨卡求和时把 `H` 切成的一段列（H 切的 Down 每块 256 列）；**列组**按上下文有三种：① stream Down 一个 WG 管的列（3.4 C、3.5 E2）② H 切一次 Down launch 管的一组列块（3.4 E、3.5 E：列块 0–3 / 4）③ Gate/Up 的 128 通道组（3.2 E：项 = tile × 一个 128 列组），各节第一次出现处写全称；token tile = 跨卡求和时相邻几个 token 一组 |
| 段 | 按上下文有五种：① SDMA 段：全收集一次拷贝的单位，prefill H 切 64 个排序块、stream 档 H 切 32 个（Gate/Up 给它计数，Down 等它的旗）② gateup_lm 的流水段：一个 K 块的一个 64 行包（内存段 + 计算段，3.2 E）③ X / Y 的 8 列段：一个 token 的 8 列（每 lane 一段，3.5 E）④ 排序的 256 路由段：每线程一条路由（3.1 B）⑤ x 行的 1 KiB 段：入口与 stream Gate/Up 推送 x 的单位（3.1 A Ⓒ、3.2 B Ⓐ） |
| 权重块、64-K 步、K 组、K-tile | 权重块 = 16 行 × 64-K（512 B）；64-K 步 = 沿 K 走 64 个值（两条 MFMA）；K 组 = 一个 64-K 步里连续 16 个 K；K-tile = prefill Gate/Up 一阶段的 128 个 K |
| MFMA 的行与列 | FP8 MFMA 16×16×32 算 `D[16×16] += A[16×32]·B[32×16]`；**行**指 `A`、`D` 的行，**列**指 `B`、`D` 的列。decode 档 `A` = 激活（一个 token 广播到 16 行）、`B` = 权重，输出的列是通道；stream / prefill 档 `A` = 权重、`B` = 激活，输出的行是通道、列是排序行 |
| 单元、项、item | 单元 = 跨卡求和 kernel 里一个 wave 一次管的量：一个 token 的 512 列（每 lane 8 列，3.5 B–D）；项 = 持久化 Gate/Up 一个组一次做的活：一个排序块的 64 行 × 64 gate + 64 up 通道（3.2 D）；item = gather 的一份活：一个（列块，tile）（3.5 D） |
| one-shot、two-shot | 跨卡求和走几趟：one-shot = 每卡把整份 partial 发给其余各卡、各自全部相加（decode 交换）；two-shot = 先送到 owner 相加、再把和广播回各卡（AR 的其余做法；DP 只走第一趟，送到 home 卡） |
| PTPC、ATOM 约定、MALL | PTPC = per-token / per-channel scale（激活每行一个、权重每个输出通道一个）：对照实现 `a8w4_ptpc` 是这样量化的单卡 A8W4 MoE，3.6 的 FP4PTPC 指按这种 scale 出的 checkpoint；ATOM 约定 = 上层推理框架 ROCm ATOM 的路由格式：shared 放在末槽列、id = `E`，token 的首个 routed id ≥ 0 才算；MALL = 各 XCD 共用、在 HBM 前面的末级缓存（Infinity Cache，256 MB） |
| 错误位、ERR_ENTRY | 跨卡等待超时时置的本卡粘滞位：1 = `reduce_flag` / `Down_tp`，2 = decode 交换，4 = `moesum_lamport`，8 = DP 入口及其后（流程图里写作 ERR_ENTRY：入口、排序并进、Gate/Up 收尾量化与推行段、H 切的各种旗、SDMA 队列空闲；2.4） |

<details><summary>编译开关与编号：文中出现的开关（含义、层用的取值）与 A / L / P / M 编号</summary>

| 开关（kernel） | 含义 | 层用的取值 |
|---|---|---|
| `IL`（gateup_lm） | 交织：1 = 计算段在 MFMA 之间按条数插进两类 VALU——W 第 k+1 块的解码（包 0 解 gate 半、包 1 解 up 半）与上一项按 16 行块摊开的收尾（第 b 段 SwiGLU，b+1 段的内存部分交换 \|最大\|，b+2 段读 8 个 wave 的部分最大、算 scale、写 FP8）；0 = W 在内存段解码，上一项的收尾分两相、一包一相放进下一项开头几段 | 1（要 `P` 2、`SKIP` 2、`WPF` 2） |
| `XRDY`（gateup_lm） | 按项等 x：x 行由 SDMA 按 `xag_order` 的顺序边算边到，每张来源卡一个计数旗 = (epoch, 已到行数)；取到下一项、查到 expert e 后，wave 0 等各卡的计数 ≥ 需求表 [来源卡][e]（该卡最小 routed expert 号 ≤ e 的行数）才取它（有上限，超时置入口错误位） | H 切档开（层的 `HSPLIT_XAG` 2） |
| `DYN`（gateup_lm） | 取项：1 = 每 40 个连续项一块进 XCD 队列，WG 取票、空了偷别的队列；0 = XCD 内按固定间隔分项 | 1 |
| `PF` / `WPF` | 提前量：x 包在第 s 段（down_lm 叫阶段）发读、给第 s + `PF` + 1 段用（`PF` 2 即提前 3 段）；W 块提前 `WPF` 个 K 块 | gateup_lm `PF` 2、`WPF` 2；down_lm `PF` 2，BM 256 的 1×128 为 1 |
| `SKIP`（gateup_lm） | 2 = 本 wave 的通道全在 `I` 外时不发 MFMA；3 = 另跳过超出 tile 块数的包（每段一次分支） | 2 |
| `PK`（gateup_lm） | 允许打包的 FP32 VALU | 0（不许） |
| `TKS`（gateup_lm） | 取下一张票、解析票、查 expert、取 tile、算上下文各在第几段 | 每项 80 段里的第 68 / 71 / 72 / 73 / 74 段 |
| `XCD_CH`（gateup_lm、down_lm） | 每块多少个连续项轮流发给各 XCD | gateup_lm 40；down_lm 38（= 每 XCD 的 WG 数，整轮用） |
| `EXTRA` / `TRIM`（down_lm） | 整轮：行 tile 数除以 CU 数的余数那几个 tile，末组的列块挪进前一组（`EXTRA` = 挪进来的列块号，`TRIM` = 末组不算它们） | H 切两个列组开 |
| `EPI_NEXT`（down_lm） | 1 = 上一项的收尾摊进下一项的 K128 步 0（第三块 LDS 暂存）；0 = 收尾在项末、借 x 环暂存 | 1；BM 256 的 1×128 为 0 |
| `G128` / `GBLOCK`（down_lm） | 1×128 组 scale 在 K 循环里合并；落地槽按 64 行一块（块内 FP8 行后接组 scale） | 开 |
| `SX2`（down_lm） | 第 r、r+32 行的组 scale 一次 8 B 读 | 开 |
| `CPRIO`（down_lm） | 计算部分的优先级 | 1×128 为 0（行 scale 版 3） |
| `ORD` | 只在一次探查里用过的块内按列分组，不在现行代码里 | — |
| `RXCD`（stream Gate/Up 与 Down） | routed 排序块按 XCD 分组发射：每 RXCD 个连续排序块一组，组内各通道组（Down：各列组）都落在同一个 XCD，同 expert 的相邻块共用一个 L2 | DS DP4 `M_r` 65–864 为 4（`TUNE` 的 `dp_stream_xcd_chunk`），其余 0 |

编号：A<n> = mf 记录的一次尝试（实验提交）；L<n> / P<n> = 实现 / 探查 lane；M<n> = 里程碑（README 第 7 节路线图）；
「冻结 M20」= 上一阶段的冻结基线（tag `mega-tp-v4pro-M20`）。正文里能换成描述的已换掉，折叠里的实测记录保留编号以便查提交信息。

| A 编号（本文当对照或测量所在的树） | 是什么：哪条 lane 的哪一版 → 进了哪个里程碑 |
|---|---|
| A1 | 不是 mf 的尝试编号：L14 / L16 的探针臂「1 块 tile 的 K 主循环不发第 1 包 MFMA」，更差，没进里程碑 |
| A26 | L7 的两相 gateup_lm 探针（先全部完整 4 块 BM256、再全部余数 BM128），默认关、随后撤回，没进里程碑 |
| A32 | L7 的最佳版：DS w1 16 B、`M_r` 2048 持久化 16 B Gate/Up、H 切 `mid` 按 1×128 组量化（Ⓖ）+ Down G128 → 经 A34 进 M6 |
| A34 | L11 的 M6 集成：A32 + L8 的 A33（列组 4 / 1、确定性排序拆两次 launch、Down 整轮）→ 即 M6 |
| A36 | L12：A34 + L10 的单相大行 tile gateup_lm（IL 0）→ M7 |
| A40 | L14：A36 上 gateup_lm 默认 IL 1 → M7 |
| A49 | L23：A48（L22 的 M7 第二版集成）+ L16 的 gateup_lm 动态取项（`DYN` 1）→ M7 |
| A52 | L26：DS DP4 stream 档的 routed 块与块 64 段流式 `Down_tp` 都按 XCD 4 块一组 → M7 |
| A59 | L29：VALU 精简（gateup_lm 解码改 64 位移位、route_sum 去 rscale 等）→ M7 |
| A80 | L45 的终版，即 M15 的代码与分档（stream 档上限 `R` 44、x 从 `M_r` 1024 起走 SDMA、1025 起持久化 Gate/Up、1536 起 H 切）：M16 定界的臂在它的树上测，验收的两臂在 M16 的树上把 `TUNE` 还原成它的分档 |

</details>

### 1.3 相对标准 2-stage MoE 的改动

标准 2-stage MoE = 排序 → Gate/Up GEMM → Down GEMM（→ 单独 all-reduce）。层级的决策与备选见 [README 3.2](README.md#32-为什么这样设计)；kernel 级的改动：

| 改动 | 在哪一步 | 解决什么 | 一个数字 | 详见 |
|---|---|---|---|---|
| MXFP4 权重按 MFMA 取数顺序预排、寄存器里解码；每 lane 一次读两个权重块 | ②④ | 权重字节减半；decode / stream 受读指令数限制 | 流式读指令 226 → 126（单卡测量） | [2.1](#21-权重格式与解码)、[2.2](#22-成对读取) |
| decode 档不排序：Gate/Up 一个 WG 管一条路由的 16 个通道，Down 一个 WG 管一个 token 的一段 `H` | ②④ | 小 M 的排序块几乎全是填充 | M1 快 2.6–5.8 倍（单卡测量） | [3.2 A](#a-decode)、[3.4 A](#a-decode-单槽--混合) |
| 自写前端：排序、量化 `x`、清零一次 launch，排序 WG 互不通信 | ① | 省掉全局前缀和与单独的量化 launch | 快 1.6–2.5 倍（M4096，单卡测量） | [3.1 B](#b-排序与量化) |
| stream 档：小排序块，权重直读寄存器、只读一遍 | ②④ | 中 M 一份权重基本只用一次 | 比 prefill 快 2–7%（Qwen TP2 R44 0.93×、DS R24 0.97×） | [3.2 B](#b-stream)、[3.4 C](#c-stream) |
| 持久化乒乓 Gate/Up：每 CU 一个常驻 WG，两组 wave 一组算一组搬 | ② | 序言与收尾期间 MFMA 空着 | TP2 M16384 0.91×、DS 0.94× | [3.2 D](#d-prefill-持久化乒乓版) |
| prefill 的 `mid` 写 bf16 | ②③ | 行量化读的字节减半 | 行量化是写 f32 `mid` 时的 0.66–0.80× | [3.2 C](#c-prefill-4-wave-版)、[3.3](#33-行量化) |
| decode 交换：Down 末步直接交换未舍入的 f32 partial | ④⑤ | 省掉 Down 后的 all-reduce，少舍入一次 | 0.90–0.94×（Qwen TP2 M1–4） | [3.5 A](#a-decode-交换) |
| `moesum_lamport`：按 token 加 `routes` 与 all-reduce 合成一个 kernel | ⑤ | 两趟通信变一趟往返 | 0.97–0.99×（对 all-reduce） | [3.5 B](#b-路由求和与跨卡求和合一) |
| `Down_tp`：求和 WG 插在后续列块的计算 WG 之间 | ④⑤ | 单独求和时通信露出 12–33% | M ≥ 4096 藏住其中 28–61% | [3.5 D](#d-求和藏进-down-的列块) |
| DP 入口：各卡只量化自己的行，FP8 推给各卡 | 入口 | 汇集字节减半、不重复量化 | DP 约快 6% | [3.1 A](#a-dp-入口) |
| DP decode 档：入口并进 Gate/Up（序言里推本卡行、等旗） | 入口、② | 多一个 kernel 与它和 Gate/Up 之间的边界、拷贝 | Pro DP8 `M_r` 1 / 2 0.922 / 0.956×（同窗） | [3.2 A](#a-decode) |
| prefill 的 shared Down 不单独发 GEMM，作 `Down_tp` 每列块的 C_s 任务（Pro 16 B、DS 8 B 布局） | ④ | shared Down GEMM 串在关键路径上 | 整层 Pro M32768 0.937×、DS M16384 0.960×（同窗） | [3.4 D](#d-prefill)、[3.6 A](#a-折叠) |
| shared：decode 并进 routed 的 kernel，其余折叠成一条路由 | ②④ | 不为 shared 另做求和 | DS AR M4 混合是折叠的 0.91× | [3.6](#36-shared-expert) |
| shared：DS、Pro 的 stream 档按 `M` 当 expert `E` 的块并进流式 Gate/Up 与 Down，权重预排成解码后的样子 | ①②④ | 侧流折叠要在求和或 `Down_tp` 前等汇合 | Pro TP M1024 0.975×、DS 0.960×（同窗） | [3.6 C](#c-并进-routedstream-档) |
| DS DP4 prefill 的 Down 按 `H` 切（1×4）：Gate/Up 收尾按 1×128 组量化（大行 tile 版）、SDMA 在 Gate/Up 期间全收集 FP8 `mid` 与组 scale，每卡用 128 / 256 行大 tile 算整个 `K` 的 `H`/4 列，按 token 加后只推本卡列 | ②④⑤ | `Down_tp` 每列块重取激活、M64 小 tile；跨卡送的是整 `H` 的 partial | `M_r` 8192 整层 0.931×（背靠背 0.933×、能量 0.927×），4096 0.963×（同窗） | [3.4 E](#e-prefill-h-切)、[3.5 E](#e-h-切的全收集与推送) |
| DS DP4 stream 档：Gate/Up 收尾自己量化 `mid`（同块各通道组 WG 原子合并行最大，与 `row_quant_fp8` 逐位相同） | ②③ | 每 token 7 行 f32 `mid` 写出再读回 | 能量 `M_r` 128 / 256 / 512 0.986 / 0.972 / 0.980×（同窗） | [3.2 B](#b-stream) |
| DS DP4 stream 档 `M_r` 256–864 的 Down 按 `H` 切：`mid` 按紧凑行由 SDMA 全收集，每卡算整个 `K` 的 `H`/4 列 | ②④⑤ | 每条路由写整 `H` 的 partial 再读回（功耗墙下的能量大头） | `M_r` 512 bench 0.969×、背靠背 0.968×（同窗） | [3.5 E2](#e2-stream-档的-h-切) |
| DS DP4 stream 档：排序并进入口（先推路由，排序 WG 等齐就排），入口至多 64 个 WG（每 WG 至少 4 行） | 入口、① | 排序串在入口之后；入口受本卡行的量化限 | `M_r` 16–512 bench 0.977–0.994×（同窗） | [3.1 A](#a-dp-入口) |
| Pro DP8 与 DS DP：prefill 档的 shared 每卡只算本卡 `M_r` 行、在侧流上与入口并行（本卡行由主流先量化、入口只推送）；Pro DP8 过了 decode 档入口直写消费者布局、只用 16 个 WG（DS DP4 的 prefill 档 x 行走 SDMA，入口 64 个 WG 只推 scale 与路由） | 入口、shared | 折叠的 shared 串在入口之后；入口拷一遍 | `M_r` 1024–4096 0.88–0.93×；先量化再 0.98–0.99× | [3.1 A](#a-dp-入口)、[3.6 B](#b-本地) |

### 1.4 分档边界与确定性

分档规则与各形状落到的 M 区间见 [README 3.1](README.md#31-分档与跨卡求和)，常量在 `TUNE`。边界按实测或规则定（Qwen 两种形状与 MTP 在 MI308X，DS 在 4×MI300X、Pro 在 8×MI300X），没有可移植的成本模型；有的只知道落在哪两个测点之间（如 Qwen TP2 的 R44、持久化门槛），排序块的界 12 / 28 依据未记录（Pro 的是实测交叉点，DS 的见下一段），实测逐条见折叠里的表；换形状要重测（清单也在折叠里）。`TUNE` 按（卡数，`H`）一行；两层共用这两项时（DS 主干与它的 MTP 层）另一层按（卡数，`H`，`E`）单独一行。

DS DP4 各界（`M_r`）按依据分五种，不都是交叉点：

- 实测交叉点：864 / 865（均匀路由，两侧逐点同窗；864 两种口径都快，880 起背靠背慢，按背靠背取舍）。
- 两种路由最坏损失相近处：1408 / 1409（均匀与 Zipf 0.7 两种路由下两条路径互有输赢，取两边最坏多花的相近处）、`w2h_only` 层的 1120 / 1121（同法）。
- 采用门槛（背靠背 ≤ 0.99 才开）：255 / 256（256 并进确定性排序后 0.978；192 只测过排序单独发的，0.994；129–255 没复测，界可能偏高）。
- 仍快的最大测点，再往上没测：decode 4 / 5（与 AR 同一条规则 `M = 4·M_r ≤ 16`，界上 `M_r` 4 仍快，5–8 没测）；入口并进 Gate/Up 2 / 3（4 慢，3 没测）；排序并进入口 15 / 16（测点取 2 的幂，8 没过背靠背门槛，9–15 没测）；排序块 16 / 32 的 16 / 17（16 用块 16 是 0.989×）。
- 规则或沿用：25 / 26（输出 1 MiB 的规则）；排序块 32 / 64 的 400 / 401（`R` 25，沿用 Pro DP 的交叉点，DS 上没测）。DS AR 的 CUDA graph 界 9 按层间上下文测量取（下表「decode → stream」一行）。

Pro（8 卡）的 `TUNE` 一行按 8×MI300X 实测拟合（同进程轮换计时的 A/B）：

- decode 到 M22（DP `M_r` ≤ 2），全程混合 Down，DP8 的入口并进 Gate/Up（3.2 A Ⓐ）；Gate/Up 与混合 Down 的权重按非临时策略读（3.2 A）。
- stream 上限 AR `R` 56、DP 44；排序块 AR `R ≤ 0.75` 用 16、`≤ 13` 用 32、其后 64，DP 的界 0.75 / 25。
- AR 的 `moesum_lamport` 到 M832，之后流式 `Down_tp`（块 64，7 × 1024 列，X / Y 32 / 16）；prefill `Down_tp` AR 14 × 512、DP 7 × 1024 列。
- prefill `Down_tp` 的 X / Y（3.5 D）：AR `M ≤ 8192` 每列块 32 / 16、排在下一列块计算 WG 的 4/8 与末尾（计算受限，求和往后放），更大 M 48 / 24；DP 64 / 32（受求和限，`M ≤ 8192` 也往后放）。
- prefill 与流式 `Down_tp` 的 XCD 分组按 8 个 XCD（MI300X），Qwen 与 MTP 按 4 个（MI308X）。
- Down 与 Gate/Up 的权重都用 16 B 布局（2.1），decode 混合、stream、prefill 的 Down 与 Gate/Up 都按它读（3.2、3.4 A、C、D）。
- stream 档的 shared：`M` ≤ 256 与 ≥ 833 并进 routed 的流式 kernel（3.6 C），257–832 折叠在侧流；DP 按汇集后的行数用同一个界。
- prefill 档的 shared：AR M ≥ 8192 的 shared Down 作 `Down_tp` 的 C_s 任务（3.6 A Ⓓ）；DP8 本地 shared 的本卡行在 `M_r` ≤ 2048 由主流先量化（3.6 B）。

DS（Flash 主干，4 卡）的 `TUNE` 一行按 4×MI300X 实测拟合（同进程轮换计时的 A/B；MTP 层另起一行，保持 MI308X 的值）：

- decode 到 M16（DP `M_r` ≤ 4），全程混合 Down，DP4 `M_r` ≤ 2 的入口并进 Gate/Up（3.2 A Ⓐ）；权重非临时读（同 Pro）。AR 在 CUDA graph 捕获里 decode 只到 M9（`TUNE` 的 `decode_max_m_graph`，层按 `torch.cuda.is_current_stream_capturing()` 选），10–16 走 stream 档；eager 仍到 16（依据见下表「decode → stream」一行）；`w2h_only` 的 AR 层（3.5 E3）捕获里同样 decode 到 M9（`decode_w2h_max_m_graph`），10–16 走它的 stream 档 H 切，eager 同样到 16；它的 decode 档在 M1 让 Down 等 mid 之前先解码 w2h（`decode_w2h_pre`，3.2 A 读 w2h 的整层单 kernel）。AR M 2–6 走整层单 kernel（3.2 A 末的整层单 kernel，`TUNE` 的 `decode_fused`：2–3 每 WG 一个 Gate/Up 任务、4–6 两个）：同窗对两 kernel，CUDA graph 三种口径与 bench 协议都不慢（M4 graph 0.942–0.954×、bench 0.933–0.940×）；M1 冷缓存慢 1.1–1.5%、M7 bench 慢 0.3–0.5%、M8 起对齐口径慢，不开；DP 测过不开（整层单 kernel 的折叠层）。
- stream 上限 AR / DP 都是 `R` 44（M2816）；DP 的 stream 档 H 切批次放到 `R` 54（`M_r` 864，`TUNE` 的 `dp_stream_hsplit_max_rows`：它的 Down 是 H 切的，不受 `I` ≥ 512 的 44 封顶；不建 H 切的层仍是 44）；排序块 AR `R ≤ 1` 用 16、`≤ 13` 用 32、其后 64，DP 的界 1 / 25。
- AR 的 `moesum_lamport` 到 M512，之后流式 `Down_tp`（10 × 512 列，X / Y 16 / 8）；prefill `Down_tp` AR 与 DP 都是 10 × 512 列：`M ≤ 8192`（DP `M_r` ≤ 2048）X / Y 32 / 16、排在下一列块计算 WG 的 4/8 与末尾（同 Pro），更大 M AR 32 / 16、DP 64 / 32；末列块 X / Y 都是 256 / 128，只有 DP `M_r` ≤ 2048 用 64 / 32（3.5 D）。
- XCD 分组按 8 个；DP 的 prefill 档 shared 在本卡整块算（3.6 B；两个 GEMM 从 `M_r` 1024 起换 128 行的 tile），同 Pro；prefill 档的 x 行由 SDMA 全收集，入口只推 scale 与路由（3.1 A，64 个 WG）。
- Gate/Up 的权重 w1 用 16 B 布局（2.1，`K` = `H` 5120），decode、stream、prefill 的 Gate/Up 都按它读；Down 的 w2 仍是 8 B 布局（`I` 576 不是 16 B 布局要的 128 的倍数）。stream 档块 16 的 Gate/Up（并进 shared）按每 EU 6 个 wave 编（`TUNE` 的 `stream_gateup_waves`，3.2 B）：7 个 wave 时 72 个寄存器装不下，溢出 4 个，kernel 慢 6–10%；6 个 wave 时 76 个、不溢出，比 8 B 布局快 2.5–3.6%。
- stream 档的 shared：全部并进 routed（3.6 C）；DP 同 Pro 按行数同界。
- DP4 stream 档的块 64 段（`M_r` 401–864）入口的行汇集并进 Gate/Up（3.2 B Ⓐ）：入口只发每行首 1 KiB 与 scale、路由（3.1 A Ⓒ），其余由 Gate/Up 边算边推。
- DP4 stream 档（`M_r` 5–864）：入口直写至多 64 个 WG（min(64, ⌈`M_r`/4⌉)，每 WG 至少 4 行）；`mid` 在 Gate/Up 收尾量化（3.2 B Ⓠ）；`M_r` 16–864 的排序并进入口（3.1 A Ⓓ）；256–864 走 H 切（3.5 E2），`max_local_tokens` > 33946 的层不建 H 切、留 TP 路径（stream 档到 704）。
- `w2h_only` 的 DP4 层（不建 TP 排法的 w2，全档读 w2h）：decode 档（`M_r` 1–4）走读 w2h 的整层单 kernel 的 DP 版，入口并进（`TUNE` 的 `dp_decode_w2h_ag`，3.2 A 读 w2h 的整层单 kernel）；stream 档全走 H 切（`M_r` 5–16 块 16、17–400 块 32、其后块 64，块界同 DP 的 1 / 25；不看输出是否过 1 MiB），上限放到 `R` 70（`M_r` 1120，`dp_w2h_stream_max_rows`；864 之后入口按 864 的设置：64 个 WG）；确定性排序全并进入口（5–15 也是，`dp_w2h_entry_sort`：同窗对单独 launch，`M_r` 5 / 8 / 12 / 15 bench 均匀 0.968 / 0.976 / 0.981 / 0.978×、Zipf 0.7 0.960 / 0.968 / 0.972 / 0.976×，背靠背 5 / 8 为 0.95–0.96×、12 / 15 在噪声内）；其上走 prefill 档 H 切（不看 `dp_hsplit`）。界的实测见下表「`w2h_only` DP：stream H 切 → prefill H 切」一行。
- prefill 档的 shared：AR M ≥ 8192 作 `Down_tp` 的 C_s 任务（8 B 布局，3.4 D Ⓣ）；DP 本地 shared 的本卡行在 `M_r` ≤ 2048 与 > 4096 由主流先量化（3.6 B），x 走 SDMA 全收集的（全部 `Down_tp` 档与 H 切档）也先量化，所以 DS 的 prefill 档全部先量化（3.1 A）。

| 性质 | 成立范围 | 例外与说明 |
|---|---|---|
| 各卡逐位一致 | 全部路径 | 按卡号序在 f32 里相加、只舍入一次，谁来加都一样（DP 指 home 卡这样加） |
| 两次调用逐位一致 | 除 Qwen 流式外全部 | Qwen 流式（#4、#5、#9）的 Down 用 bf16 原子加，落地顺序不定，按容差判 |
| DP 与 AR 逐位相同 | decode 与流式档（#3、#7、#8），DS DP4 `M_r` 256–864 除外 | DS DP4 stream 档 `M_r` 256–864 的 H 切每卡算整个 `K` 的 `H`/4 列，求和次序与 AR 不同；DS AR 在 CUDA graph 捕获里 M 10–16 走 stream 档，与 DP 的 decode 档（`M_r` 3–4）只在判据内一致；prefill 的 #12 与 #11 只在容差内一致：`Down_tp` 路径把行 scale 移到求和时乘；DS DP4 H 切按每卡切片 1×128 组量化 `mid`、组 scale 在 Down 的 K 循环里合并；Pro DP8 与 DS DP 的 #12 另把 shared 放在 home 卡整个算（3.6 B）；decode 档 x 全为 ±inf 的行两层各出一组有限值、不逐位（原因未查） |
| CUDA graph 重放与 eager 逐位相同 | 除 Qwen 流式与 DS AR M 10–16 外全部 | Qwen 流式同「两次调用」一行（原子加）；DS AR M 10–16 在捕获里走 stream 档（`decode_max_m_graph`；`w2h_only` 层同界），eager 走 decode 档：两档的求和次序与 bf16 舍入次数不同（decode 1 次；stream 3 次：路由行、本卡 partial、跨卡和），只在判据内一致（M13 / 16 重放对 eager：calc_diff 5.2e-6、误差 ≤ 0.72%·max\|ref\|；对 FP32 参考 stream 档 4.2–4.3e-6 / ≤ 0.54%，decode 档 1.4–1.5e-6 / ≤ 0.32%，M 10–13）；同一档的重放与 eager 逐位相同 |
| 前提 | 没有等待超时 | 超时那次输出作废、置错误位，集体重置前之后的调用也可能错（[2.4](#24-跨卡同步)） |

<details><summary>边界的实测 · 换形状重测清单 · 舍入次数 · DP 与 AR 的其余差别</summary>

**边界的实测**（规则按 `M`（DP 按 `M = W·M_r`）、`R`、`H`、`I` 与输出字节判定；常量都在 TP 层（`TUNE` 与模块常量）；「0.93×」= 左侧方案耗时 ÷ 右侧）：

| 边界 | 规则 | 依据（实测） |
|---|---|---|
| decode → stream | `M ≤ decode_max_m`（`TUNE` 按形状：Qwen TP2 6、TP4 10、DS 16、MTP 6、Pro 22）；DS AR 在 CUDA graph 捕获里 `M ≤ decode_max_m_graph`（9；`w2h_only` 层的 `decode_w2h_max_m_graph` 也是 9；`prepare` 把界后到 16 的批两档都跑一遍）；decode 交换缓冲最多 32 行 | 切 `I` 后 stream 更早反超 decode：Qwen TP2 M8 stream 0.94×；TP4（`I` 160）M16 0.90×、M32 0.83×；带 shared 的 DS 层 M7–10 走 stream + `moesum_lamport` 比 decode 快 6–10%（提交信息）；Pro（decode 权重非临时读之后）decode 是 stream 的 M8 0.76×、M16 0.90×、M20 0.95×、M24 1.02×，DP8 `M_r` 1 / 2 / 3 为 0.80 / 0.90 / 1.01×；DS（MI300X，权重非临时读）decode 是 stream 的 M8 0.907×，到 M16（DP `M_r` 4）是 1.087×，界先取 M12；decode 上限与混合 Down 的工作量上限一起放到 M16 再测（同窗 ×3）：TP4 M16 0.963×、DP4 `M_r` 4 0.955×，界改 M16（MI300X 同窗 A/B）；DS AR 按 CUDA graph 重测（M18 之后，同窗 stream ÷ decode，graph 4 次调用一图背靠背 / 重放前对齐 / 重放前冲缓存，3–6 个进程）：M9 0.99 / 1.01 / 1.05、M10 0.91 / 0.93 / 0.99、M11 0.93 / 0.96 / 0.99、M12 0.91 / 0.99 / 1.011（冷缓存 6 个进程都 > 1.004，同进程的空臂 1.003）、M13 0.903 / 0.930 / 0.963、M14 0.877 / 0.886 / 0.921、M15 0.853 / 0.883 / 0.906、M16 0.820 / 0.846 / 0.883，孤立口径三种都不慢的只有 13 起；sglang 一步 decode 里 MoE 夹在 attention 与它的 all-reduce 之间，按层间上下文再测（一图 8 层：attention 替身 + custom all-reduce + MoE，MoE 部分 = 减去无 MoE 臂的同轮差；界 9 ÷ 界 12，3 进程）：M10 / 11 / 12 0.933 / 0.890 / 0.878（每层各一组权重的全冷 0.936 / 0.888 / 0.876），K 0.93 / 0.93 / 0.91、B 0.92 / 0.94 / 0.96，只有冷缓存的单次调用（F）M12 慢 0.8–1.1%（两个窗口；M10 / 11 快 1.0 / 1.4%），M9、13、16 两界同路、差 ≤ 0.4%；界 8 的 M9 上下文快 3% 而 F 慢 6%，不取：孤立口径三种都不慢的规则只到 13，sglang 的 decode 一步一张图、MoE 夹在 attention 与它的 all-reduce 之间，改按层间上下文取，捕获里取 9（同 `w2h_only` 层）；eager 同窗 bench 协议 M10 0.98–0.99、M13 0.92–0.94、M16 0.84，背靠背却受主机下发限（stream 档每次调用下发约 130–320 µs、decode 档约 100 µs）：M9–12 1.5–2.4×、M13 1.2–1.3×、M14 1.03、M15 0.96–1.87、M16 0.94，两种 eager 口径不一致，eager 的界留 16；`w2h_only` 层（M21，同窗：它的 stream 档 H 切 ÷ 它读 w2h 的 decode 档，graph 三种口径，3 个进程）：M9 0.955 / 0.973 / 1.033、M10 0.890 / 0.901 / 0.967、M11 0.903 / 0.919 / 0.976、M12 0.867 / 0.943 / 0.983，冷缓存 M9 慢，界取 9（对默认构造：M10–12 默认在捕获里也走 stream 档，K / B / F 为 0.989–0.999 / 0.975–0.982 / 0.966–0.995，3.5 E3） |
| decode：单槽 → 槽对 | Qwen `M ≥ 3`：先行量化 `mid`，Down 用槽对版（3.4 B） | Qwen TP2 M3 槽对 0.98×、M2 1.11×（对单槽） |
| decode：混合 → 槽对 + shared wave | 带 shared 时 `M·TOPK·I ≤ decode_mixed_max_work` 用混合：默认 10368（MTP 整个 decode 档），DS `16·6·576`、Pro `22·6·384`（整个 decode 档）；白名单形状上槽对 + shared wave 已不用 | 混合 Down 每 token 的 wave 数随槽列数与 `I` 增长，看工作量不看 M：DS M4（13824）混合是槽对的 1.02×（MI308X）；MI300X 上 DS 混合是槽对的 M4 / 8 / 12 0.812 / 0.874 / 0.887×、DP `M_r` 1 / 2 0.834 / 0.881×（MI300X 同窗 A/B）；Pro 的混合在 M1–7 都不慢于槽对（M5 0.974×） |
| stream → prefill | `R ≤ 44`（`TUNE` 按形状：Qwen TP4 与 Pro AR 56，MTP 32）；DS DP 的 stream 档 H 切批次 `R ≤ 54`（`dp_stream_hsplit_max_rows`，不受下一行的封顶；不建 H 切的层仍是 44） | Qwen TP2 R44（M2048）stream 0.93×、R88 1.00×；TP4 的 56 是实测交叉点：R45–56 stream 是 prefill 的 0.94–1.00×（同窗 A/B）；DS R24 / 26 0.97 / 1.00×。TP2 的交叉点在 R44–88 之间、没有实测点：44 是单卡 op 只把 bench 上 stream 已更快的 TP2 M2048 划进 stream；TP 重调时估 TP2 约 60 行更好，因 bench 无 case、对指标为 0 没改（提交信息）；Pro（`I` 384，24 行的规则按 DS 定、不套）stream 是 prefill 的 TP8 R32 / 40 / 48 / 56 / 64 = 0.84 / 0.90 / 0.96 / 0.98 / 1.09×，DP8 R32 / 40 / 48 = 0.89 / 0.94 / 1.03×；DS 在 MI300X 上 R32（M2048）stream 是 prefill 的 0.808×、DP R32（`M_r` 512）0.873×，原来「路由 ≥ 4096 时 `R ≤ 24`」的规则（MI308X）去掉；R48 / 56 仍快（0.881 / 0.938×），但 `I ≥ 512` 时上限另由模块常量封顶在 44（下一行），没放宽（MI300X 同窗 A/B）；DS DP 的 H 切批次（M16，同窗 ÷ A80，bench / 背靠背）：stream 档 H 切对 `Down_tp`（x 走 SDMA）768 0.910 / 0.901 对 0.965 / 0.964×、864 0.946 / 0.943 对 0.962 / 0.956×、872 0.951 / 0.957 对 0.960 / 0.957×、880 0.955 / 0.963 对 0.961 / 0.955×、896 0.961 / 0.965 对 0.963 / 0.953×、960 0.982 / 0.997 对 0.963 / 0.954×：864 两口径都快，880 起背靠背慢（按背靠背取舍）→ `R` 54。越界变慢是因为 stream Gate/Up 随排序块数涨：`R` 60 时 28% 的 expert 溢出到第 2 块、`R` 64 时 47%（P24） |
| 同上，`I ≥ 512` | 块 64 的 stream Down 要能把整块激活放进 LDS（`I ≤ 960`），否则上限 28（模块常量 `STREAM_MAX_ROWS` / `STREAM_BM32_ROWS`，按 TP stream Down 定；DS DP 的 stream 档 H 切批次换 H 切的 Down，不套） | MTP R32（M1365）stream 是 prefill 的 0.96×；MTP 的上限 32 行（M1366 起 prefill）是原来「`H ≥ 5120`、`I ≥ 512` 且路由 ≥ 4096 时 24 行」规则在 MTP 上的分界（拆行时换成这一行的上限，分界不变）：24 行的规则按 DS 定，M1365 仍快 4%，边界可能偏早 |
| 排序块 `BM` | `R ≤ 12` 用 16、`≤ 28` 用 32、否则 64；DS AR 的界 1 / 13，Pro AR 0.75 / 13，DS DP 1 / 25，Pro DP 0.75 / 25 | 约每 expert 一行时块 32 要为一两行算整个 32 行 tile：Qwen M48 块 16 是块 32 的 0.82–0.88×；12、28 两个界在白名单形状上依据未记录；另一单卡任务在 MiMo 形状上记过界附近：块 16 的界放宽到 17 行时 M512 慢 12–24%，M1024 改用块 32 慢 2–5%；Pro 块 32 是块 16 的 R0.5 1.019×、R1–12 0.92–0.99×，DP 块 64 是块 32 的 R24 1.035×、R26 0.985×、R28 0.955×；DS（MI300X）由 12 / 28 改 0.75 / 13 时 M1280 0.962×，AR 第一个界取 1（M64 仍走块 16）、配 `moesum_lamport` 到 M512 后 M64 1.002×、M1024 0.952×（MI300X 同窗 A/B）；DS DP 的第一个界由 0.75 改 1（`M_r` 13–16 回块 16）：`M_r` 16 0.989×（同窗 ×3）；AR 的块 64 只配流式 `Down_tp`（见 ⑤ DS / MTP / Pro 一行） |
| ⑤ Qwen：all-reduce → 融合 | 输出 ≥ 2 MiB（TP2）/ 1 MiB（TP4）才融合；TP4 `M ≤ 384` 用 `reduce_flag`（#5），更大融进 Down | TP2 融合从 2.6 MB 起更快、all-reduce 到 1.3 MB 都更快（一趟通信比两趟快）；TP4 M256 融进 Down 是 1.05× |
| ⑤ DS / MTP / Pro：`moesum_lamport` → 融合 | AR `M ≤ 1024`（DS 512、Pro 832）用 `moesum_lamport`；DP 输出 < 1 MiB（`M_r ≤ 25`，Pro `≤ 9`）用 `moesum_lamport`；更大：AR 融进 Down，DP 的 stream 档用 `reduce_flag`（DS DP4 `M_r` 256–864 走 H 切，见下面「DP stream：H 切」；层不建 H 切时 401–704 的块 64 融进 Down：流式 `Down_tp`，5 个列块、每 tile 4 个 token，owner 是 home 卡）、prefill 融进 Down | `moesum_lamport` 是 all-reduce 的 0.97–0.99×，AR 1024 行内也快过融进 Down（0.98–0.99×，M1536 1.014×）；DP stream 档融进 Down 是对照的 1.014–1.059×，`Down → reduce_flag` 0.979–0.996×：每卡只有 `M_r` 行，X / Y 的开销摊不开（提交信息）；L21 重测 DS DP4（同窗对 `Down → reduce_flag`）：块 64 融进 `M_r` 448 / 512 / 640 bench 0.953 / 0.926 / 0.917、背靠背 0.982 / 0.981 / 0.976、能量 0.984 / 0.975 / 0.974，块 32 仍不快（`M_r` 256 1.017 / 1.031，384 0.975 / 0.998；10 个列块、每 tile 8 个 token 在 `M_r` 64–256 慢 1.20–1.35×）；Pro 的流式 `Down_tp`（块 64）是 `moesum_lamport`（块 32）的 M768 1.019×、M832 1.001×、M896 0.993×、M1024 0.973×，块 32 的 `Down_tp` 是 1.06–1.16×；DS（MI300X）`moesum_lamport` 只到 M512 时 M1024 0.941×（MI300X 同窗 A/B） |
| ② 持久化版 | `2560 ≤ H < 4096` 且路由 ≥ 65536；`H ≥ 5120`、`E ≥ 256` 且路由 ≥ 98304；都要 `H` 是 512 的倍数；DS DP4 的 `Down_tp` 档另从 `M_r` 1696 起用（`TUNE` 的 `dp_gateup_persist`：`W·M_r` > 6780；只有不建 H 切的层走得到，建了 H 切的层 `Down_tp` 只到 1408；16 B 布局，M7 时测点 `M_r` 2048：层内 bench 1.00×、背靠背 0.97×、能量 0.97×；AR M8192 bench 1.01× 不用）；1025–1695 用 4 wave 版（M16 起到 1535，M23 延到 1695）：同窗 ÷ 持久化 1040 / 1088 / 1152 / 1216 / 1280 bench 0.967 / 0.959 / 0.953 / 0.951 / 0.953×、背靠背 0.983 / 0.971 / 0.966 / 0.963 / 0.961×，1535 0.976–0.981 / 0.995–1.003×（P24）；M23 在 1249–2048（均匀与 Zipf 0.7 三个排列，每点 2–4 对）bench 0.953–0.999×、背靠背 0.973–1.015×：持久化处处不比 4 wave 快，1696 不是交叉点（2048 也是 bench 0.985–0.989×），2048 以上没测 | Gate/Up 耗时对 4 wave 版：Qwen TP2 M4096（路由 45056）1.06×、M8192（90112）0.95×、M16384 0.91×；DS M8192（49152）1.02×、M16384（98304）0.94×（不满的块也算整 64 行）；MTP（`E` 128）0.99–1.02×，不用。门槛取在输、赢两点之间，中间没测（3.2 D） |
| ②④ 按 XCD 分块 | `H ≥ 5120` 且路由 ≥ 16384；XCD 数 DS 与 Pro 8（MI300X）、Qwen 与 MTP 4（MI308X） | 同一排序块的各通道格与同 expert 的相邻块共用一个 XCD 的 L2：DS M32768 0.96×；Pro 按 4 个 XCD 分时，同一块被拆到两个 XCD：DP8 `M_r` 512–4096 慢 0.7–3.8%、TP8 M4096 慢 1.3%；DS 改按 8 个：TP4 M16384 0.966–0.972×、DP4 `M_r` 8192 0.976–0.977×（Down_tp −4.5%、Gate/Up −5.8%，MI300X 同窗 A/B） |
| ④ 激活分两段取 | `I > 512` | LDS 20 KiB（不分 36），每 CU 2 个 WG（3.4 D） |
| stream 档 shared：折叠 → 并进 routed | 按批的总行数（DP 为 `W·M_r`，与 AR 同界）：DS 全部、Pro `M ≤ 256` 与 ≥ 833 并进；MTP 不并进 | 实测与理由见 3.6 C 折叠里的「分档」：Pro TP M512 并进慢约 2%（DP `M_r` 64 同界折叠）；Pro TP M32 0.988×、DS TP M512 0.998×（同窗） |
| DP decode 入口：`quant_ag` → 并进 Gate/Up | `dp_decode_ag` 按批的总行数：Pro DP8 整个 decode 档，DS DP4 `M_r` ≤ 2；MTP 不并进 | 同窗 ×3（整层）：Pro `M_r` 1 / 2 0.922 / 0.956×；DS 0.916–0.922 / 0.958–0.968×，`M_r` 4 1.007–1.011×（等旗的 WG 占槽，3.2 A 折叠） |
| DP stream 入口：行汇集并进 Gate/Up | `dp_stream_ag` 按批的总行数：DS DP4 `M` > 1600（`M_r` 401–864，即块 64 段），入口先发每行首 1 KiB；Pro、MTP 不并进 | 同窗 ×3（整层，5 个窗口的中位）：DS `M_r` 512 / 704 0.963–0.965 / 0.961–0.977×（704 随窗口漂移）；DS 块 32 的 `M_r` 256 0.974–0.977×、Pro `M_r` 256 / 352 0.973–0.977 / 0.976–0.978×，不到 3%，不开（3.2 B 折叠） |
| DP stream：routed 块按 XCD 分块 | `dp_stream_xcd_chunk` 按批的总行数：DS DP4 `M` > 256（`M_r` 65–864；测点 64 不分、128 分）4 块一组，Gate/Up、不带求和的 Down 与块 64 段的流式 `Down_tp`（每个列块的 compute WG，层常量 `STREAM_TP_XCD`）都分；AR、Pro、MTP 不分 | 偏斜路由下同一 expert 的多块原来按发射号落在相邻 XCD、各读一遍 W：Zipf 0.7 时块数 +16%，层内 PMC 读字节 Gate/Up +14.7%、Down +14.0%（`M_r` 256）。同窗（整层，两份配对）：Zipf 0.7 `M_r` 256 / 512 bench 0.979 / 0.981×、背靠背 0.975 / 0.973×、能量 0.974 / 0.968×，Zipf 1.0 同幅；均匀 `M_r` 128–512 bench 0.996–1.001×、背靠背 0.987–0.993×；`M_r` 64 均匀背靠背 1.007×，不分；8 块一组 Zipf 0.7 `M_r` 128 慢 2%。流式 `Down_tp` 再分组（同窗 ÷ 只分 Gate/Up）：Zipf 0.7 `M_r` 448 / 512 / 640 背靠背 1.000 / 1.000 / 0.985×、能量 0.991×，Zipf 1.0 背靠背 0.998 / 0.984 / 0.983×，均匀 bench 0.994–0.999×、背靠背 0.995–1.004× |
| DP stream：`mid` 在 Gate/Up 收尾量化 | `dp_stream_qout`：DS DP4 整个 stream 档（`M_r` 5–864）；Pro、MTP 不用 | 同窗对单独发 `row_quant_fp8`（3 轮）：`M_r` 8–512 bench 0.998–1.004×，能量 128 / 256 / 512 0.986 / 0.972 / 0.980×；Gate/Up 多 3–7 µs，省掉的行量化 5–12 µs（3.2 B 折叠） |
| DP stream：H 切 | `dp_stream_hsplit` 按 `W·M_r`：DS DP4 `M_r` 256–864（要 `dp_stream_qout`、shared 并进，且层建了 H 切、层的 `HSPLIT_G128` 开着；上界见「stream → prefill」一行） | 同窗对 TP 路径：`M_r` 400 / 512 / 704 bench 0.962 / 0.969 / 0.977×、背靠背 0.966 / 0.968 / 0.952×；256 配并进入口的确定性排序 bench 0.957×、背靠背 0.978×（排序单独 launch 时背靠背 1.003×）；128 开 H 切 bench 1.02–1.04×、背靠背 1.02–1.03×（L39；L41 在另一窗口测得 1.001 / 1.021），192 背靠背 0.994×（L41），不开（3.5 E2 折叠） |
| DP stream 入口：排序并进、64 个 WG | `dp_entry_sort`：DS DP4 `M_r` 16–864（256–864 并进的是 H 切的确定性排序；`w2h_only` 的 DP 层按 `dp_w2h_entry_sort`，5–1120 全并进，实测见表上「`w2h_only` 的 DP4 层」一条）；`dp_entry_wgs`：DS DP4 stream 档（`M` ≤ 3456）64 个 WG，其余 16 个（x 走 SDMA 的批次入口用 `HSPLIT_XAG_WGS` 64 个） | 排序并进同窗 4 轮：`M_r` 16–512 bench 0.977–0.994×、背靠背 0.976–0.990×；`M_r` 8 bench 0.983–0.985×，背靠背两次 1.036 / 1.066×：GPU 时间约 210 µs、与主机下发约 230 µs 相当，持续窗时而落进主机受限的慢模式（双峰），同一模式内快约 1.3%，没过事先定的背靠背 ≤ 1.005，不开（9–15 没测）；`w2h_only` 层 5–15 也并进：它的 stream 档多 3 个 kernel，背靠背一直受主机下发限（推断），省一次 launch 稳定兑现（上面「`w2h_only` 的 DP4 层」一条）。64 个 WG 对 16 个：整层 `M_r` 128–704 bench 0.991–0.997×（3.1 A 折叠） |
| `w2h_only` DP：stream H 切 → prefill H 切 | `dp_w2h_stream_max_rows`：`R ≤ 70`（`M_r` 1120）走 stream 档 H 切，其上 prefill 档 H 切（只在 `w2h_only` 的 DP 层；入口过了 `R` 54 按 54 的设置） | 同窗 ÷ 默认构造（`Down_tp`，2 进程 × 2 份，bench / 背靠背），stream H 切 对 prefill H 切：均匀 865 0.974 / 0.955 对 1.198 / 1.208、992 1.028 / 1.045 对 1.111 / 1.130、1024 1.038 / 1.066 对 1.073 / 1.102、1056 1.044 / 1.093 对 1.046 / 1.082、1088 1.055 / 1.093 对 1.026 / 1.071、1152 1.068 / 1.118 对 0.995 / 1.035、1248 1.082 / 1.142 对 0.968 / 1.011；Zipf 0.7（排列 161）865 1.013 / 1.018 对 1.229 / 1.227、1024 1.041 / 1.067 对 1.155 / 1.184、1088 1.048 / 1.077 对 1.123 / 1.165、1152 1.058 / 1.095 对 1.109 / 1.151、1248 1.071 / 1.102 对 1.070 / 1.116。交叉点均匀约 1056、Zipf 0.7 约 1250，取两种路由最坏多花的相近处 `R` 70（1120：均匀多花至多约 5 点、Zipf 0.7 约 6–7 点）；sglang 的补齐点 1024 / 1280 落在两侧，界取 1024–1279 之间任一处都一样。入口按 `R` 54 的设置（64 个 WG、排序并进）比按批大小（16 个 WG、单独排序）快：865 bench 0.974 对 0.998×、992 1.032 对 1.060× |
| prefill shared Down：GEMM → `Down_tp` 的 C_s | AR `M ≥ 8192`（`shared_in_downtp_min_m`，Pro 与 DS） | Pro M8192 0.988×、M16384 0.967×；DS M4096 1.029×、M8192 0.965×（同窗，3.6 A 折叠） |
| DP 本地 shared：侧流量化 → 主流先量化 | `dp_shared_preq` 按 `W·M_r`：Pro `M_r` ≤ 2048，DS ≤ 2048 与 > 4096（DS 的 x 走 SDMA 全收集的批次也先量化：M16 起 prefill 档全部） | Pro `M_r` 512–2048 0.981–0.986×、4096 1.016×；DS 1024 / 2048 1.001 / 0.991×、4096 1.020×、8192 0.979×（同窗，3.6 B 折叠） |
| DP prefill 入口：x 走 SDMA 全收集 | `dp_xag_min_m`：DS DP4 全部 `Down_tp` 档（M16 起；原先 `M_r` ≥ 1024），x 行由 SDMA 按行号全收集，入口只推 scale 与路由（3.1 A） | 同窗对 `quant_ag_pq`（16 个 WG 的 CU 远端写）：`M_r` 768 / 864 / 896 / 960 / 992 bench 0.965 / 0.962 / 0.963 / 0.963 / 0.962×、背靠背 0.964 / 0.956 / 0.953 / 0.954 / 0.960×、动态能量约 0.98×；原先只测了 1024（bench 0.973×） |
| DP prefill Down：`Down_tp` → H 切 | `dp_hsplit` 按 `W·M_r`：DS DP4 `M_r` ≥ 1409（M23 起：取均匀与 Zipf 0.7 两种路由的最坏损失相近处，不是交叉点；M16–M19 ≥ 1249，原先 ≥ 1536）；sglang 的 prefill ≥ 1024 行按 256 补齐：1280 走 `Down_tp`、1536 起 H 切；`max_local_tokens` > 33946 的层整层留 `Down_tp`（按它的排序行容量，Down C 按排序行写的 [行, `H`/4] BF16（route_sum 的输入）先超 32 位偏移；落地槽 [4, 行, 592] 一并检查（1×128 平均每行 596 B，也比前者小），建层时判定） | 同窗（整层 bench / 背靠背 / 能量；两口径不一致时按背靠背取舍）：M7 的 kernel 下 `M_r` 1024 1.148 / 1.098 / 1.083×（留 `Down_tp`）、1536 0.972 / 0.954 / 0.953×、1792 0.985 / 0.947 / 0.929×、2048 0.989 / 0.961 / 0.938×（`Down_tp` 档用持久化 16 B Gate/Up；M6 时 2048 是 1.017 / 1.010 / 1.009×）、4096 0.963 / 0.957 / 0.960×、8192 0.931 / 0.933 / 0.927×（这两点的 H 切是行 scale 版；3.5 E 折叠）。M16 往下延伸（同窗 ÷ A80，bench / 背靠背；对照是 `Down_tp` 改 4 wave Gate/Up 后）：H 切 1152 0.959 / 1.001 对 0.953 / 0.966×、1216 0.944 / 0.984 对 0.951 / 0.963×、1248 0.914–0.930 / 0.962–0.970 对 0.951–0.955 / 0.958–0.963×、1280 0.916–0.928 / 0.962–0.965 对 0.953–0.954 / 0.961–0.962×、1312 0.913 / 0.961 对 0.957 / 0.967×、1408 0.913 / 0.959 对 0.968 / 0.994×：1248 背靠背 `Down_tp` 好约 0.5 点，1280 持平、bench H 切好 2.5–3.7 点 → 界取 1249（只测了均匀路由）。M23 按两种路由重测（同进程同窗，`Down_tp` 4 wave Gate/Up ÷ H 切，bench / 背靠背，每点 2–10 对；Zipf 0.7：expert 热度 ∝ 名次^−0.7，名次随机排到 expert，取 3 个排列（种子 161 / 32 / 115），它们按 EP4 分卡时最忙卡的路由数 ÷ 均值为 1.20 / 1.18 / 1.32，即 200 个排列的 p50 附近与 p90）：均匀 1249 1.041 / 1.003、1280 1.050 / 1.006、1408 1.075 / 1.033、1409 1.072 / 1.017、1535 1.081 / 1.042、1792 1.134 / 1.106、2048 1.071 / 1.056×；Zipf 0.7（三个排列）1249 0.926–0.936 / 0.896–0.909、1280 0.935–0.945 / 0.901–0.905、1408 0.959–0.970 / 0.926–0.938、1409 0.961–0.970 / 0.915–0.929、1440 0.958–0.967 / 0.930–0.948、1535 0.974–0.984 / 0.949–0.961、1600 1.003–1.012 / 0.966–0.977、1696 1.011–1.024 / 0.987–0.997、2048 1.041–1.066 / 1.033–1.051×；Zipf 1.0（参考）1249 0.895 / 0.880、1408 0.914 / 0.886、1792 0.986 / 0.974、2048 1.006 / 0.997×。两种路由下两条路径互有输赢（Zipf 0.7 下 H 切到约 1690 才两口径都在 2% 内，均匀下 1249 起 bench 就是 H 切快），界取两边的最坏损失相近处（按首轮的数：均匀 1408 `Down_tp` 慢 7.0% / 4.6%，Zipf 0.7 的 1408 一侧 H 切慢 4.3% / 7.4%）→ 1409；界两侧加测后（每点 4–6 对）：均匀的 `Down_tp` 段（1249–1408）最坏在 1408，慢 bench 7.5%、背靠背 3.3%；Zipf 0.7 的 H 切段（≥ 1409）最坏在 1409–1440，慢 bench 4.4%（1440）、背靠背 9.3%（1409，排列 161） |

**实测用的路由**：bench 与用例相同，每个 token 均匀随机取不重复的 routed expert（Qwen 末槽固定是融合 shared，DS / MTP 末槽列是 FP8 shared）。路由偏斜时每个 expert 按自己的行数补整块，`R` 只是平均值；这些边界会不会移动大多没有评估，列为风险（[README 第 6 节](README.md#6-风险与待定)）。例外：大 M H 切的下沿（`dp_hsplit`）按均匀与 Zipf 0.7 两种路由定（上表「`Down_tp` → H 切」一行）；stream 档按 XCD 分块按 Zipf 0.7 测过（上表）。

**换新形状要重测什么**（上表右栏的实测都只在这 4 种形状上做过）：
- 先过形状约束：`H` 是 512 的倍数（DP 入口要 1024 的倍数），`I` 补零到 64 的倍数，混合 decode 的 wave 数与 LDS 放得下；再加进 `SUPPORTED`、`TUNE` 与用例。
- 写成 `H`、`I`、`R`、字节的规则可以直接套，阈值本身要在新形状上复测。
- 写成具体 M 或形状的只能重测：
  - decode：上限、单槽 / 槽对交点、混合的工作量上限、各 kernel 先发多少（看寄存器与占用，第 4 节）；
  - stream：上限 `R`、排序块界、Down 的激活放法与提前量；
  - prefill 与跨卡：持久化与按 XCD 分块的门槛、`moesum_lamport` 行数、`Down_tp` 的列块与 X / Y 个数（3.5 D）。
- 资源要在编译产物上重看：
  - prefill 4 wave Gate/Up 在 `H` 5120 已溢出到 scratch（8 B 布局的 MTP 每 lane 12 B；DS 的 16 B 布局依据未记录，3.2 C），`H` 更大时看溢出与占用；
  - 混合 decode Down 每个槽列一个 wave（DS 的 shared 拆成两个），wave 数随槽列数增长（下例 9 个），LDS 与占用要重看（3.4 A）。
- DS DP4 的两种 H 切另有一组常量（规则 · 依据 · 换形状怎么做）：
  - 档界 `M_r` 256 / 864 / 1409（`TUNE` 的 `dp_stream_hsplit` 下界、`dp_stream_hsplit_max_rows` 的 `R` 54、`dp_hsplit` 下界，按 `W·M_r`）：256 是对 TP 路径的采用门槛（背靠背 ≤ 0.99：256 并进确定性排序后 0.978，192 只测过排序单独发的 0.994，129–255 没复测）；864（均匀路由）与 1409（均匀与 Zipf 0.7 两种路由的最坏损失相近处，不是交叉点）是在两侧逐点同窗对 `Down_tp`（x 走 SDMA、4 wave Gate/Up）定的（上表「stream → prefill」与「`Down_tp` → H 切」两行；两者之间 865–1408 走 `Down_tp`：均匀下 865–1248 两种 H 切都不比它快，1249–1408 大行 H 切在 Zipf 0.7 下背靠背慢 7–12%）；换形状照这几组臂按 2 的幂扫、再在界两侧逐点测，偏斜取 Zipf 0.7 下 EP4 最忙卡路由数 ÷ 均值在 p50 与 p90 附近的排列。864 只按均匀路由定：偏斜路由（M17 的代码，Zipf 0.7 / 1.0、perm-seed 161，同进程臂 2 份，bench / 背靠背）下 `Down_tp` 一侧仍成立（865 改走 stream 档 H 切慢 2.5 / 3.6%、5.1 / 8.8%，此臂的排序未并进入口），H 切一侧不成立：864 改走 `Down_tp` 快 0.9 / 1.2%、2.9 / 5.4%（偏斜只作参考，没按它改界）。
  - SDMA 段长：prefill 档 64 个排序块（层常量 `HSPLIT_CHB`）、stream 档 32 个（`STREAM_HSPLIT_CHB`）：段数决定全收集的串行步数（每段一次 FENCE，单程约 3.5 µs；stream 档段 8 块时 `M_r` 512 的 Down 等全收集到 530 µs，32 块 264 µs）；prefill 的 64 依据未记录；硬约束：段字节（段块数 × 64 行 × 行字节）≤ 一个 COPY 包的 4 MiB（代码断言）。
  - 列组 4 / 1（`HSPLIT_GROUPS`）：末组 1 个列块让尾巴最短，对 3 / 2、3 / 1 / 1 同窗 bench 0.991 / 0.983×（3.4 E 折叠）；换形状：本卡列数 `H`/`W` 要是 256 的倍数、组数 ≤ 8（代码断言），末组仍取 1 个列块再测两种分法。
  - stream 档 Down H 的列宽：块 32 每 WG 4 个 wave × 2 个 N16 = 128 列、块 64 8 个 wave × 256 列（`STREAM_HSPLIT_DOWN`）：按寄存器档位定（150 → 3、244 → 2；每 wave 4 个 N16 是 218 → 2，`M_r` 128 背靠背 1.018×）；换形状：`H`/`W` 要是 16 × 每 wave N16 数 × wave 数的倍数（代码断言），再看编译产物。
  - 入口 WG 上限 64（`dp_entry_wgs`）：对 16 个同窗 bench 0.991–0.997×、128 个与 64 个相同（3.1 A 折叠）；排序并进时推的 WG ≤ 64（代码断言）。
  - gateup_lm 的前提：`E` ≤ 512（查 expert 用 64 个 lane × 8 个）、`P` ∈ {2, 4}（现用 2）、w1 用 16 B 布局且 `mid` 按 1×128 组量化（层的 `_hsplit_lm`），`I` 是 64 的倍数、`K` 是 512 的倍数；不满足时层改用持久化 Gate/Up（3.2 D Ⓖ）。
  - K 方向的步数由编译参数算出，换形状只要过断言：Gate/Up 的 `K` = `H` 5120 是 40 个 K 块（头 8、尾 6 个展开，中间 26 个循环）；Down 的 `K` = `W·I` 2304 是 18 个 K128 步，要求每卡 `I` = 128k + 64（4 个整 128 组 + 4 个 64 尾组两两并进最后 2 步）、`W` 为偶数（down_lm 的断言）；`I` 是 128 的倍数的形状未实现，改法要点：没有 64 尾组，w2h 与落地槽的 K 只按整 128 组排（不再把尾组两两并进最后几步），down_lm 的 K128 步数 = `W·I`/128、去掉尾组单元与这条断言；stream 档 Gate/Up 收尾的组对没有落单的尾组 WG，stream 档 Down H 与读 w2h 的 decode 整层单 kernel 每片不再有半块尾（前者断言每片 `I` = 128k + 64，后者断言 `I` = 512k + 64、`W` = 4）。
  - 卡数：写死 4 卡的地方——x 与 `mid` 的全收集发包断言 `W` = 4、推送断言 `W` ≤ 4，SDMA 旗区按 4 张来源卡排（段旗、done 旗、推送旗、x 旗），每卡建 `W` − 1 条 SDMA 队列（每张对端一条）；down_lm 另要 `W` 是 2 的幂（1×128 要偶数）。`W` ≠ 4 未实现，改法要点：旗区的段旗、done 旗、推送旗、x 旗改按 `W` 张来源卡排（现在的偏移按 4 张写死）；读 w2h 的 decode 整层单 kernel 也写死 4 卡（每个 Down WG 管 4 片里的一片、出口收齐 4 片），要按 `W` 片推广；发包与推送 kernel 一个 WG 4 个 wave、一个 wave 管一条对端队列，`W` − 1 > 4 时加 wave 或让一个 wave 管几条；本卡列 `H`/`W` 不是 256 的倍数时（如 `H` 5120 / 8 = 640、Pro 7168 / 8 = 896）列块改 128 列或按 `H`/`W` 取宽；`W` 为 2 的幂的要求 8 卡满足。
  - 跟 CU / XCD 数挂钩的常量（括号里是 MI300X 的值：304 个 CU、8 个 XCD）：gateup_lm 与 down_lm 的常驻 WG = CU 数（304）；down_lm 两个列组整轮时每段项数 = 每个 XCD 的 CU 数（38）；Y 的 WG = 4 × CU 数（1216，层按设备算）；X 的 WG 是代码里写死的 1216（= MI300X 的 4 × CU 数，换设备不会跟着变）；改法：层发 X 的两处照 Y 传 4 × CU 数（X 按 8 列一段跨步循环，WG 数任意都对）。
  - 与 CU 数无关的：gateup_lm 每块 40 个连续项（20 / 80 对 40 背靠背 0.997–1.006×、能量 ±0.3% 内，持平）；入口 WG = min(64, ⌈`M_r`/4⌉)（stream 档；上限 64 的实测见上面「入口 WG 上限 64」一条）；排序并进入口时到达计数一代 128（代码只断言排序 WG 与 shared 行 WG 的个数 < 128；128 没有出处：任取、未调）。
- 已知可能偏早的一条：MTP 在 M1366 转 prefill（`TUNE` 上限 32 行，沿用原来按 DS 定的规则的分界），M1365 的 stream 仍快 4%（上表）。
- 例：`H` 7168、`TOPK` 8、`E` 256（其余同 DS）。
  - 按规则直接得出：
    - `R = M/32`，`BM` 的界（DS AR 1 / 13）在 M32 / 416；stream 上限 `R` 44（M1408）。
    - decode（DS 的 M16）：混合到 M12（`12·8·576 = 55296`，DS 的上限），M13–16 槽对（4 对：3 个 wave 两轮 + 1 个 shared wave）；混合 Down 9 个槽列 9 个 wave（加 1 凑不成 4 的倍数，shared 不拆）。
    - prefill：激活提前 1 个 K-tile、Down 收尾延后（`I ≥ 512`）、按 XCD 分块从 M2048、持久化从 M12288。
    - 跨卡：⑤ 的 1 MiB 门槛在 M74（DP `M_r ≤ 18` 用 `moesum_lamport`）；stream `Down_tp` 只能等宽切（7 × 1024 或 2 / 14 块），prefill 可不等宽。
    - shared 折叠：Gate/Up 按字节分段，每段输入 ≤ 200 MiB，即最多 29257 行（3.6）；Down 每段仍是 65536 行。
    - 推论：AR 的 `moesum_lamport` 取 DS 的 M512 时，M513–1408 走流式 `Down_tp`（#10，块 64 从 M417 起），上一条的等宽切法用得到。
  - 定不了、要重测的：decode 上限、上述阈值本身、AR 的 `moesum_lamport` 行数、`Down_tp` 列块宽度与 X / Y 个数、各提前量（寄存器随形状变）。
  - 重调的做法：以最接近的现有形状（这里是 DS）的 `TUNE` 为起点；先用 bench 按 2 的幂扫 M，定出每条边界落在哪两点之间；再在边界两侧逐点同窗 A/B 两种做法（同进程交替计时），耗时比跨过 1.00× 处就是新边界；先发与提前量按编译产物的寄存器档位（每 SIMD 能驻几个 wave）挑候选，以 bench 的中位耗时定。

**舍入次数**：

| 路径 | 各卡逐位一致 | 两次调用逐位一致 | 输出 bf16 舍入次数 | 说明 |
|---|---|---|---|---|
| #1–#3 decode | 是 | 是 | 1 | 本卡路由 f32 累加；各卡交换未舍入的 f32 partial，按卡号序相加后舍入一次 |
| #4、#5、#9 Qwen 流式 | 是 | **否** | 每条路由 1 次 + 跨卡 1 次 | Down 用 bf16 原子加，落地顺序不定；跨卡和由 owner / all-reduce 算，各卡同 bit |
| #6–#8 `moesum_lamport`、`reduce_flag` | 是 | 是 | 3（路由行、本卡 partial、跨卡和） | 本卡按槽号序 f32 加，跨卡按卡号序 f32 加 |
| #10 DS / MTP 流式 `Down_tp`（含层不建 H 切时 DS DP4 #8 的块 64） | 是 | 是 | 3 | 与「Down → `reduce_flag`」逐位相同 |
| #8 DS DP4 stream H 切（`M_r` 256–864） | 是（每列只由一张卡算） | 是 | 2（路由行、token 和） | Down 按片、片内按 1×128 组在 f32 里加（acc = fma(组点积, 组 scale, acc)），乘通道因子与路由权重后舍入；7 条路由行（含 shared）按槽号序 f32 加后舍入；推来的列原样写进 `out` |
| #11、#12 prefill | 是 | 是 | 3 | 路由行舍入平局远离 0；Qwen 与 DP 的行 scale 移到求和时乘：bit 与「Down → `reduce_flag`」不同，#12 与 #11 也不同 |
| #12 DS DP4 H 切（`M_r` ≥ 1409） | 是（每列只由一张卡算） | 是 | 3（路由行、token 和、加 shared） | 路由行已乘 1×128 组 scale、舍入（平局远离 0）；按槽号序 f32 加（乘路由权重）后舍入，home 再与 shared 做 f32 加、舍入（同 torch.add）；行 scale 版（`HSPLIT_G128` 关）的路由行在末片 scale 上舍入，求和时再乘行末片 scale |

- **中间量化点**：`x` 与 `mid` 按行量化成 FP8（2.3）；prefill 档 Gate/Up 先把 `mid` 舍入成 bf16 再量化（多一次舍入，精度守护用例核过误差 ≤ 按行量化 f32 的 1.05 倍）；decode、stream 档的 `mid` 是 f32。
- **shared**：decode 档在 f32 里与 routed 一起加；折叠时 shared 的输出先存成一行 bf16，再当一条路由加；stream 档并进时与 routed 同路（`mid` 按行量化，Down 写一行 `routes`）。
- 排序块内同一 expert 各行的先后不定（3.1 B；H 切档的确定性排序除外），不影响结果：每条路由单独算，求和按 `loc` 与槽号。
- 单独 all-reduce（#4）用 aiter 的 custom all-reduce；它不可用、不接受这个张量，或每卡输出到 RCCL 门槛时退回 RCCL，RCCL 下的逐位性质没有用例（依据未记录）。
- RCCL 门槛取两者实测等耗时的点：TP2 6 MiB（6.25 MiB 时都是 173 µs）、TP4 13 MiB；白名单里 #4 的输出不到 2 MiB（更大的融合求和），用不到；8 卡没有 #4，层不设门槛。
- bench 里对照的三种集合通信也取等耗时点（读数在 bench 注释）：8 卡在 Pro 的张量上是 all-reduce 52、all-gather 3、reduce-scatter 33 MiB。
- 8 卡的测法：与 bench 同协议计时，两者逐次交替；all-reduce 与 reduce-scatter 的输入以「刚写好」为准（用真实算子在计时窗内写输入复核）。
- 输入的缓存状态会挪交界：输入是冷的时，交界降到 all-reduce 约 48、reduce-scatter 约 28 MiB；all-gather 的 `x` 在 bench 里本来就冷，两种测法一致。
- all-reduce 在 42–54 MiB 两者只差 ≤ 0.5%，门槛取这段里哪一点，bench 的 case 都走同一边（M2048 的 28 MiB 走 custom、M4096 的 56 MiB 走 RCCL）。
- 超时之后：缓冲里可能留下晚到的包，之后的调用也会错，直到集体重置（2.4）。

**DP 与 AR 的其余差别**（入口见 [3.1 A](#a-dp-入口)，出口见 [3.5](#35-跨卡求和)，逐位规则见上表）：

- 入口之后各卡都有全量 `M` 行的 `xq` / `xs` 与路由，①–④ 与 AR 一样在 `M` 行上算：前端只排序不量化（`a8w4_stream_sort`），Gate/Up 直接吃 `xq`。入口缓冲放不下时退回 bf16 all-gather（3.1 A）。
- 出口：owner 固定是 token 的 home 卡，只写本卡 `out [M_r, H]`，无需广播、`landing` 或最后的拷贝；prefill 末步只等不拷（`a8w4_down_rs_wait`）。stream 档的 Down 一般不融合求和，最后一步是 `moesum_lamport` 或 `reduce_flag`；DS DP4 `M_r` 256–864 走 H 切：每卡算全部 token 的本卡列、把对端 token 的和推给 home 卡，末步 Y 算本卡列、收推来的列（3.5 E2）；层不建 H 切时 401–704（块 64）融进 Down（流式 `Down_tp`），末步同 prefill 只等不拷（理由与实测见上表 ⑤ DS / MTP 一行）。
- 标签规则：跨卡 kernel 叫 `a8w4_<前段>_<ar|rs|ag>[_lamport|_flag]`，前段是融在集合操作之前的计算（没有前段 = 输入已是本卡 partial），`Down_tp` 的第二个 kernel 再接 `_gather` / `_wait`。协议词只在同一前段有两种协议时写：lamport = 数据即旗（同 aiter custom_all_reduce 的 Lamport），flag = 数据与 epoch 旗分开写（2.4）。shot 数不进名字：AR 下除 decode 交换（one-shot）外都是 two-shot，rs 只做一跳（reduce-scatter 到 home 卡）。
- 逐位关系：decode 与 stream 档的入口量化字节与 AR 前端相同，home 卡按卡号序 f32 相加、只舍入一次，与 AR 的 owner 相同（用例 `test_dp_entry_and_sum_order` 核了 DS DP `M_r` 1 / 5 / 32 / 128，分别落在 #3、#7、#8、#8（128：块 32、按 XCD 分组、入口 32 个 WG（上限 64）并进排序）；Pro DP8 与 DS DP4 `M_r` ≤ 2 的入口并进 Gate/Up，推的字节与 `quant_ag` 相同，用例只核了 `M_r` 1；DS DP4 `M_r` 256–864 走 H 切，求和次序与 AR 不同，同一用例按 FP32 参考核输出与各卡 partial 之和（401 / 704）；层不建 H 切时 401–704 的行段由 stream Gate/Up 推（3.2 B Ⓐ），推的是 `quant_ag` 写进本卡 inbox 的字节）。prefill 的 DP（#12）把行 scale 移到求和时乘（3.5 D），DS / MTP 的 AR（#11）没有移；#12 另由同一用例在 MTP DP（`M_r` 342，shared 折叠）上核「home 卡收到的各卡 partial 按卡号序相加、只舍入一次」；Pro DP8 与 DS DP 的 #12 shared 只由 home 卡算、不在各卡 partial 里（3.6 B），这两行改按 FP32 参考核输出与各卡 partial 之和。
- AR 为什么不移行 scale：换成现在的计算体后试过，kernel 只快 0.5–1%，66 例合计不到 0.05%，还要改用例期望的 bit，没做（提交信息）。
- 前提：每卡每次调用至少有 1 个 home token（`M_r ≥ 1`），跨调用复用的论证依赖它（2.4）。

</details>

### 1.5 功耗墙与两种口径

两种计时口径的结论可能相反：减能量的改动两种口径都兑现，只省周期的改动多半只在 bench 口径里显出来；两口径不一致时按背靠背取舍。

- **bench 口径**（README 第 4 节的官方 bench）：每次调用前写 512 MiB 冲掉 L2 / MALL、空等 max(200 µs, 2 × 各卡各实现主机下发的最大值)、对齐各卡，30 次取中位与最慢卡。**背靠背**：连续调用，不冲缓存、不空等。官方 bench 另有 CUDA graph 例（DS TP4 M 1–136，默认构造与 `w2h_only` 层，sglang 的 decode 口径），属背靠背：一图 4 次调用、连续重放 120 次，取最慢卡的中位 ÷ 4，即 1.4「decode → stream」一行的 graph K 口径；每次重放有 8–10 µs 的 GPU 空隙（HIP 运行时，不是本层），摊到每次调用约 2.5 µs，小 M 占比大（sglang 一步一张图，按层摊开可忽略）。
- **功耗墙**：DS DP4 `M_r` 1024–8192 本实现与 hybrid-eval 的平均功率都在 749–757 W（墙 750 W），背靠背时间 ≈ 每次调用的能量 ÷ 功率。**动态能量** = 实测能量 − 248 W × 时长（248 W = 单 wave 自旋的空转功率），背靠背时间 ≈ 动态能量 ÷ 约 500 W（3.2 B 的 500 W 即此）。
- **机器**：旧机器 = 12-12 迁移前的 8× MI300X（amdgpu 6.12.12）；新机器 = 12-12 起的 8× MI300X（amdgpu 6.16.13，能量读数为 gpu_metrics v1.9）。没标机器的测量按编号分：尝试 A1–A65、lane L1–L33 与 P1–P20 在旧机器上，A66 起（A66–A68 没有测量）、L34 起、P21 起在新机器上；不带编号的，DS DP4 stream 档的入口 64 个 WG 与排序并进、Gate/Up 收尾量化、stream 档 H 切与 H 切档 shared Down 等切行 tile（分别在 3.1 A、3.2 B Ⓠ、3.5 E2、3.6 B Ⓗ）在新机器上，其余未逐条核实。3.2 E、3.5 F 的 bench 实测在旧机器上，README 第 4 节的任务目标判定在新机器上；bench 结论与机器有关时正文单独标（如本节的门槛与后果）。
- **机理**：空等超过一个门槛后，功耗固件（PMFW）在下一次调用开头压时钟：调用内平均功率先冲过 750 W 再被压，`M_r` 1024 的 Gate/Up 段 bench 605–656 MHz、背靠背 790–839 MHz；空等短于门槛时，调用吃到空等后的高时钟。
- **门槛**：旧机器在 1.06–1.65 ms 之间（`M_r` 4096 空等 413 µs 无惩罚、1653 µs 时钟低 10–14%）；新机器 0.8–1 ms 且更深（单卡 FP8 GEMM 空等 400 µs 不慢，800 / 1000 / ≥ 1300 µs 是背靠背的 1.16 / 1.22 / 1.25 倍；拷贝不受影响）。
- **后果**：`M_r` 1024 的空等（旧机器 1.0–1.06 ms、新机器 1.26–1.98 ms）落在两个门槛之间，所以 1024 bench 对 hybrid-eval 从旧机器的 1.003 变成新机器的 1.067；2048–8192 的空等在两台机器上都过门槛。新机器上 1024 的两种口径与 4096 的 bench 由用户定为已知差距（README 第 6 节），依据是没有不改数值、两种口径都成立的杠杆。

## 2. 公共机制

### 2.1 权重格式与解码

加载时把 MXFP4 权重转成私有布局：fp4 码按 MFMA 取数顺序排成权重块（64 个 lane 各读 8 B 正好读完一块）；每 32 个 K 的指数存成相对本行最大指数的差 `d`（上限 11）；每行一个通道因子，留到收尾统一乘。解码查小表：`d` = 0–11 各一张、每张 8 项「幅值 → FP8 字节」（下文「一套小表」指这 12 张），kernel 按每组的 `d` 取那一张，在寄存器里把 fp4 解成 FP8，直接当 MFMA 操作数；比本行最大组小 2^11 倍以上的组被存成 0，是全布局唯一的误差来源；代价是解码要额外的 VALU。

Pro 的 Down 权重另用 **16 B 布局**（要求 `K` 是 128 的倍数，Pro 的 `I` 384 满足）：一个 lane 一次读 16 B，正好是一行在一个 128-K 块里的一个 32-K 组（一个指数组、一张小表），4 个字依次喂这个块的 4 条 MFMA，不再成对读（2.2）；指数差按 128-K 块存，每个 lane 每 4 个 128-K 块读一个字（Pro 的 Down 整个 `K` 只读一个，Gate/Up 读 14 个）；解码的算术与小表同上。Pro 与 DS 的 Gate/Up 权重（`K` = `H` 7168 / 5120）也用它：gate 块与同通道的 up 块作同一个 wave 的两条累加链。其余形状仍是 8 B 布局。

DS DP4 的 Down 权重有两份（w2h 只给 H 切用，下文按表里的叫法）；TP 路径的 w2 与 w2h 的 fp4 码一样大（566 MB），差在指数差与通道因子的格式，显存按布局算（2.4 的显存数同此）。M17 之前 stream 档 H 切另读一份按片转换的 8 B w2（w2s，M15 起只存 3 张对端卡的片，每层每卡 469 MB）；M17 起 stream 档的 Down H 也读 w2h，w2s 不再建（3.5 E2）：

| 叫法 | 形状与 K 序 | 布局与一个 lane 读什么 | 显存（每层每卡） | 哪些层建 | 何时交换 / 转换 |
|---|---|---|---|---|---|
| TP 路径的 w2 | 每个 expert 全部 `H` 5120 行 × 本卡 `I` 576；K 是本卡切片的自然序 | 8 B 布局；decode 混合、stream 的 Down 行成对读（2.2）：lane 16g + i 读第 ⌊i/8⌋ 个 16 行块的第 2(i%8)、2(i%8)+1 行、K 组 g；prefill Down 不成对（第 i 行、K 组 g） | 约 621 MB（指数差 47、通道因子 8） | 全部层（DS 不用 16 B 的 w2：576 不是 128 的倍数） | 构造与 `set_weights` 时由本卡切片直接转换，不交换 |
| **w2h**（H 切 w2：prefill H 切的 down_lm 与 stream 档 H 切的 Down H 都读它） | 本卡 `H`/4 = 1280 行 × 全部 `W·I` = 2304 个 K；K 按 1×128 组重排（每卡 4 个整 128 组各占一个 K128 步，4 个 64 尾组两两并进最后 2 步；层的 `HSPLIT_G128` 关时按自然序，只给 prefill H 切） | 16 B 布局（上一段）：down_lm 的 lane 16g + i 读第 i 行在本 K128 步里的第 g 个 32-K 组（16 B），解码后写进 LDS（3.4 E）；Down H 直读寄存器，每片 4 个整组同此，片的 64-K 尾（与另一片同在一个 K128 步）lane 16g + i 只读 lane 16(2h + ⌊g/2⌋) + i 那 16 B 里的 8 B（h = 片号 % 2，3.5 E2） | 608 MB（指数差 39、通道因子 2） | `max_local_tokens` ≥ 256（到得了 stream 档 H 切；`HSPLIT_G128` 关时 stream 档不走 H 切，≥ 1409 才建）且 ≤ 33946 | `set_weights`（集体）：按 expert 分块，各卡 all-to-all 交换本卡列的行，重排 K 后转换（下文「建层时怎么转」） |
| `w2h_only` 层（DS AR 与 DP4，README 2）的 w2h | 同 w2h（G128 序） | 同 w2h；decode 的 Down 每个 WG 只读一片（卡 z 的 4 个整 128-K 块 + 尾块里本片那半块，3.4 A Ⓦ），AR 层 stream 档的 Down H 读整个 K（3.5 E3）；DP4 层的两种 H 切同上一行 | 608 MB；另有 shared w2 的本卡 1280 行 × 各卡切片 3.3 MB（FP8 [4, 1280, 640] + 行 scale）与它的 stream Down shared 布局 2.9 MB（3.5 E3）、shared w1 的 stream 布局 5.9 MB（stream H 切读），不建 TP 路径的 w2（与它的 shared Down 尾、stream 档 shared w2 的预排）：每层每卡 AR 1747 对默认的 1762 MB，DP4（`max_local_tokens` 8192）1782 对 2378 MB（实测，下面与 3.5 E3） | 构造时打开 `w2h_only` 的 DS AR 层（不论 `max_local_tokens`）与 DP4 层（`max_local_tokens` ≤ 33946） | `set_weights`（集体）：同 w2h 的 all-to-all 与转换，另 all-to-all 一次各卡 shared w2 的行（`shuffle_weight` 布局按 16 行块存，行切片是连续字节） |

stream 档 H 切的 shared 块另读 shared w2 的本卡 1280 行（每片一份、各带行 scale，`_sw2s`，3 MB），取自 all-gather 拼好的完整 shared。

**建层时怎么转**：routed 权重按 expert 分块转换，每块约 16 MiB 的 fp4 码（DS 的 w1 每块 5 个 expert，w2 与 w2h 各 11 个）：先把这几个 expert 反 shuffle，再转成上面的布局，写进事先按全部 expert 分配好的数组。块内的临时量（约块大小的 8 倍，约 120 MB）放在一个私有的分配器池里，一次转换（设权重一次、w2h 一次）用完就把整池还给设备，缓存分配器里不留会被之后的长期张量切开的空闲块。w2h 也逐块交换：每块各卡先 all-to-all 本卡列的行，再按 K 组重排、转换，各卡的分块相同。16 行的权重块不跨 expert，所以分块的结果与一次转全部逐位相同。shared Down 的尾只接在批到得了 `shared_in_downtp_min_m`（DS 8192 行）的 AR 层的 w2 scale 后面：sglang 的 ar 实例最多 1024 行，不接，它的 w2 scale 就与 ag_rs 层的相同。

**两个实例只存一份**：同层、同组、同卡、同 `w2h_only` 的第二个实例（sglang：ar 实例借 ag_rs 实例）用 `weights_from` 直接读对方已转好的数组：routed w1 / w2 与它们的指数差、通道因子，shared 各份，H 切的 w2h 与 shared 行。只借本层的批会读的那些，出借方没有就在建层时报错（例如 ag_rs 层借 ar 层：没有完整 shared 与 w2h）；不转换、不复制、没有集合通信，工作区各建各的。之后哪个实例再设权重，就换成它自己转的那份。

<details><summary>三份数组 · 解码的算术 · 小表从哪来 · 试过不行的</summary>

私有布局与 dense A8W4 GEMM 共用；权重块 = 16 行 × 64-K，512 B。

合并时的约定：它就是 gemm-a8w4 分支上 dense A8W4 GEMM 的 fd2 布局（每个 expert 一份），从布局常量到 fp4 → FP8 解码的辅助代码与那边逐字一致，谁后合入谁就直接引用对方的。

每个 expert 三份数组：

- **fp4 码**：按权重块存，块内字节顺序就是 MFMA 取数顺序：lane `16g + i` 读第 `i` 行的 K 组 `g`，解码后直接是两条 MFMA 的操作数（2.2）。
- **指数差 `d`**：MXFP4 每 32 个 K 共用一个 E8M0 指数码 `code`；存 `d = min(cmax − code, 11)`（`cmax` 为本行最大指数码）。一个 32 位字装同一行连续 4 个 64-K 步里同一半（前或后 32 个 K）的 `d`，一个 lane 每 4 步读一个字。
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
- stream 块 64 的 Gate/Up 为把 LDS 压到 16 KiB 改成现算（3.2 B）。
- prefill：每个 lane 每个 128-K 步现算一张（2.2 的 K 重排保证一步只用一张）。

**代价**（单卡测量）：每行 16 个值 15 条 VALU，其中 14 条是「4 位存储 + 字节置换查表」的下限；解码 VALU 占 stream Gate/Up 时间的 15–26%。
一行两个字的半字节移位合成一次 64 位移位（越过字边界的位被掩掉），比两个字分开移位每行少 2 条 VALU。

**试过不行的**：成对的小表索引：每行省 0.5 条、块 16 的 Gate/Up 快 0.8–1.1%（单卡测量），但要改布局、与 dense GEMM 分叉，没用。

**分块转换与借权重的实测**（MI300X 4 卡，DS TP4，同一进程按 sglang 的顺序逐层建 ag_rs 8192 与 ar 256 两个实例，取第 2 层起的每层每卡；reserved 为 `empty_cache` 之后，峰值为构造中 `max_memory_allocated` 减建前；分块前 = 整份反 shuffle、整份交换与转换的上一版代码）：

| 每层每卡 MB | allocated | reserved | 构造峰值 | 每实例构造耗时 |
|---|---|---|---|---|
| ag_rs 8192（TP w2 + w2h + 完整 shared）分块前 → 分块后 | 2376 → 2378 | 3240 → 2378 | 4688 → 2496 | 0.05 → 0.3–0.5 s |
| ar 256 自建：分块前 → 分块后（不接 shared Down 尾，少 3 MB） | 1762 → 1761 | 1800–1868 → 1734 | 4123 → 1880 | 0.03 → 0.1–0.3 s |
| ar 256 借 ag_rs（`weights_from`） | 0 | 0 | 0 | 0 |
| `w2h_only` ar 256：分块前 → 分块后（M21 起另有 shared w1 的 stream 布局与 3.5 E3 的 shared w2 布局：1747 / 1865） | 1738 → 1739 | 2520 → 1746 | 4051 → 1858 | 0.04 → 0.3–0.4 s |
| `w2h_only` ag_rs 8192（w2h + 完整 shared + stream H 切的 shared w1） | 1782 | 1826 | 1900 | 0.4–0.5 s |
| `w2h_only` ar 256 借 `w2h_only` ag_rs | 0 | 0 | 0 | 0 |

- 3 层两实例连着建、中间不清缓存，最后 `empty_cache`：reserved − allocated 分块前 1178 MB，分块后 14 MB；ar 借权重时两实例每层每卡共 2378 MB（自建 2378 + 1761 = 4139 MB）；两个都 `w2h_only` 时共 1782 MB（ar 自建 1781 + 1747 = 3528 MB），3 层的 reserved − allocated 55 MB。
- 分块前的碎片来源：w2h 转换时 all-to-all 的发送、接收、拼接、按 K 组重排各一份 540 MB 的临时量，转换结果再拼接一次；随后分配的长期张量落进这些临时段，整段放不掉（每层约 0.6–0.8 GB）。设权重时的反 shuffle 与按 32 个 expert 一块转换、最后拼接，峰值多出约 2.3 GB。
- 块大小（不改输出）：4 / 16 / 64 MiB 的构造峰值比建完多 23 / 118 / 484 MB，耗时相近（单卡设权重 40 ms，分块前 30 ms；4 卡上 0.1–0.5 s 受同机其他作业的 CPU 占用影响）。不用私有池时 16 MiB 碎片也小（3 层 6 MB），64 MiB 时 126 MB：私有池让碎片与块大小无关、建完不占缓存；每个分块循环各开一个池时偶尔慢约 0.1 s，改成一次转换共用一个池后消失。
- 逐位：分块前后同一权重的全部转换结果（w1、TP w2、w2h、shared 各份、完整 shared、stream 档的 shared 行）sha1 相同（只有 ar 256 的 w2 scale 少了不可达的尾，前 384 行相同）；借来的 ar 实例与自建的在 M 1–1024、出借的 ag_rs 实例与另建的在 `M_r` 1–2048 交替调用逐位相同，`w2h_only` 借 `w2h_only` 在 M 1–16 同。
- `w2h_only` 两实例（ar 256 借 ag_rs 8192）：比默认构造 + 借权重每层每卡省 596 MB（TP 排法的 w2 与只给 TP 档用的 shared 数组）；ag_rs 实例 `empty_cache` 后 reserved 比 allocated 多 44 MB。借来的 ar 实例与自建的 `w2h_only` ar 256 在 M 1–16、与默认构造的 ar 256 也在 M 1–16 交替调用逐位相同；出借的 ag_rs 实例与另建的在 `M_r` 1–2048（含各档界）逐位相同，与默认构造在 decode 与同走 H 切的批逐位相同；两次调用逐位、错误位 0；两个 `w2h_only` 实例的全部转换结果 sha1 相同，ar 实例自建的那几份也与 ag_rs 实例的相同。

**16 B 布局（Pro 的 Down、Pro 与 DS 的 Gate/Up、DS DP4 两种 H 切的 Down（prefill 的 down_lm、stream 档的 Down H，3.5 E2）读的 w2h，`TUNE` 的 `w2_w16` / `w1_w16`；down_lm 与 Down H 只用这一种）**：每个 expert 同样三份数组，权重块 = 16 行 × 128-K，1 KiB。

- **fp4 码**：`[N/16][K/128][4 组 g][16 行 i][16 B]`：lane `16g + i` 的一条 16 B = 第 `i` 行在这个 128-K 块里的第 `g` 个 32-K 组（K `32g..32g+31`），第 `c'` 个字（`c'` = 0–3）是 K `32g+8c'..+7`，字内半字节序同 8 B 布局（字节 `j` 的低、高半字节是这个字 8 个 K 里的第 `j`、`j+4` 个）。它就是层输入（(16, 16) shuffle）的字节位置，只差字内半字节序。
- **指数差**：`[N/16][⌈K/512⌉][4 组 g][16 行 i][4 B]`：第 `kd` 个字的字节 `b` = 第 `i` 行第 `4kd+b` 个 128-K 块第 `g` 组的 `8·d`；Pro 的 `K` 384 只有 1 个字（第 4 字节补 0），每个 lane 只读自己那一组，不冗余、不跨 lane 交换（8 B 布局里一个字被 4 个 lane 读、stream Down 还要跨 16 个 lane 交换）。
- **通道因子**：同 8 B 布局。
- 每个 lane 每个 128-K 块只建一张小表（8 B 布局每 64-K 步一张）；解码同上，两个字合一次 64 位移位（decode、stream、H 切的 `gateup_lm` / `down_lm`：每 16 B 32 条 VALU，每字单独解是 36 条），其余 prefill 每字单独解。
- 为什么只换 Pro 的 Down：Qwen（`I` 192 / 320）与 DS / MTP（576）的 Down `K` 都是 128k + 64，要另写半块的尾巴；只换 Pro 时其余形状编译出的 ISA 不变（ISA 守卫逐 kernel 比对）。Gate/Up 的 `K` = `H` 各形状都是 512 的倍数，先只换 Pro（其余形状的 ISA 同样不变）。读法参考 hybrid-eval 分支（每 lane 原生 16 B、激活按同一 K 置换读），没搬它的解码（每 16 个 fp4 18 条 VALU，这里 14.5）与指数差布局（要求 `K` 是 256 的倍数）。

</details>

### 2.2 成对读取

decode 与 stream 受读指令数限制，所以每个 lane 一次读 16 B、覆盖两个权重块：读指令减半、MFMA 条数不变。两种成对，加上 Pro 的 Down 与 Gate/Up 用的不成对 16 B：

- **行成对**：两块是同一 64-K 步里相邻的两组 16 行（stream / prefill 的 Gate/Up 是 gate 块与同通道的 up 块）；每个通道的乘积与累加顺序不变，与每 lane 8 B 的读法逐位相同。
- **块成对**（只在 decode）：两块是同一组 16 行的相邻两个 64-K 步（Gate/Up），或两个槽的同一步（槽对 Down）；分组与 8 B 读法不同，但顺序固定，可复现、各卡一致。
- **16 B 不成对**（Pro 的 Down、Pro 与 DS 的 Gate/Up，2.1 的 16 B 布局）：一条 16 B 就是一行的一个 32-K 组，4 个字进一个 128-K 块的 4 条 MFMA；激活按同一 K 置换读，量化点仍是自然序；相邻两个 16 列块（Gate/Up：gate 块与同通道的 up 块）作两条累加链。分组与 8 B 读法不同，可复现、各卡一致。

<details><summary>lane 映射 · 四种读法 · 块成对怎么取结果 · 激活操作数</summary>

实测：流式读指令 226 → 126（单卡测量）。prefill Down 读不是瓶颈，不成对（下表第一行；Pro 的是最后一行）。

这是实现必须遵守的接口契约：权重布局（2.1）、激活怎么取、收尾从哪个 lane 取回结果，都由它决定。下文 `g` 叫 **K 段**（不与路由的「槽」混用），MFMA 的行号写 `m`、列号写 `n`（不与平均行数 `R` 混用）。

```text
一条 FP8 MFMA 16×16×32：64 个 lane，lane l = 16·g + i（g = 0..3：K 段；i = 0..15）
  lane l 给 A 的第 i 行、B 的第 i 列各 8 个值（K 段 g 的 8 个 K）；结果 D 的第 i 列、第 4g..4g+3 行留在 lane l
  一个 64-K 步 = 两条 MFMA（c = 0、1）：lane 读到的 K 组（16 个 K）前 8 个进 c = 0，后 8 个进 c = 1
```

四种权重读法（lane `16g + i` 读哪一或两行、哪个 K 组）：

| 读法 | lane `16g + i` 读 | 用在 | 结果 bit |
|---|---|---|---|
| 不成对（8 B） | 第 `i` 行，K 组 `g` | prefill Down（读不是瓶颈） | 基准 |
| 行成对（16 B） | 块 `⌊i/8⌋` 的第 `2(i%8)`、`2(i%8)+1` 行，K 组 `g`；累加链 `h`（0、1）取第 `h` 行 | stream / prefill Gate/Up、stream Down、decode 单槽 / 混合 Down | 与不成对逐位相同 |
| 块成对（16 B） | 块 `⌊g/2⌋` 的第 `2(i%8)`、`2(i%8)+1` 行，K 组 `2(g%2)+⌊i/8⌋`；链 `h` 同上 | decode Gate/Up（两块 = 相邻两个 64-K 步）、decode 槽对 Down（两块 = 两个槽的同一步） | 分组与不成对不同，可复现 |
| 16 B 不成对（16 B 布局） | 第 `i` 行，128-K 块里的第 `g` 个 32-K 组；第 `c'` 个字进这个块的第 `c'` 条 MFMA，物理 K = `128·kc + 32g + 8c' + t` | Pro 的 decode 混合、stream、prefill Down；Pro 与 DS 的 decode、stream、prefill（4 wave / 持久化）Gate/Up | 分组与 8 B 读法不同，可复现 |

**行成对**：
- 链 `h` 的第 `m` 行（decode 是第 `m` 列）是块 `⌊m/8⌋` 的第 `2(m%8)+h` 行。
- 为什么逐位不变：每个通道仍是 K 段 `g` 乘 K 组 `g`、两条 MFMA 先后不变，乘积与累加顺序同不成对。
- stream / prefill 的 Gate/Up（块 0 = 16 个 gate 通道，块 1 = 同通道的 16 个 up）：
  - gate 行（`m < 8`）落在 `g < 2` 的 lane，up 行落在 `g ≥ 2` 的 lane，即同一批通道的 gate 在 lane `l`、up 在 lane `l ^ 32`。
  - `SiLU(gate)·up` 要两者在同一 lane，所以收尾时 `l` 与 `l ^ 32` 交换一半累加器，各得 4 个通道的 gate 与 up。
- 交换用跨 lane 置换指令：数据经 LDS 硬件走，不占 LDS 空间、不发 VALU（3.2 D 因此能把它排进不发 VALU 的阶段）。
- stream Down（块 0、1 = 一个 wave 相邻的两个 16 列块）：lane `16q + t` 正好拿着这一对的第 `8q..8q+7` 个通道（排序行 `t`），一次 16 B 写出，不用交换。decode Down（激活广播）：输出第 0 行就是全部 32 个通道。

**块成对**（decode），分三步看：

① lane 映射：权重（`B` 第 `i` 列）与激活（`A` 第 `i` 行）按同一张表取「块、K 组」。

```text
lane 16g+i 读的（块, K 组）    i = 0–7           i = 8–15
  g = 0（lane 0–15）           块 0，K 组 0       块 0，K 组 1
  g = 1（lane 16–31）          块 0，K 组 2       块 0，K 组 3
  g = 2（lane 32–47）          块 1，K 组 0       块 1，K 组 1
  g = 3（lane 48–63）          块 1，K 组 2       块 1，K 组 3
B 第 i 列 = 权重第 2(i%8)+h 行在这个（块, K 组）的第 c 半；A 第 i 行 = 激活在同一（块, K 组）的第 c 半
```

② MFMA 算出什么：`D[m][n] = Σ_g A[m]·B[n]`，只有 `⌊m/8⌋ = ⌊n/8⌋` 时 `A` 第 `m` 行与 `B` 第 `n` 列取的是同一 K 组，乘积才有意义。
- 第 0 行的列 `n`（`n < 8`）= 通道 `2n+h` 在两块 K 组 {0, 2} 上的和；第 8 行的列 `n+8` = 同一通道在 K 组 {1, 3} 上的和。
- 收尾不跨 lane 交换：各 wave 把有意义的元素写进 LDS，一次 barrier 后把列 `n` 与 `n+8` 相加得全 K。
- 代价：收尾多一次相加。

③ 两种用法：

| 用法 | 块 0 / 块 1 | `A` 的各行放什么 | 取哪几个输出 |
|---|---|---|---|
| Gate/Up（3.2 A） | 同一 16 行权重块的相邻两个 64-K 步 | 每行都是这个 token（第 0–7 行相同、第 8–15 行相同） | 第 0 行列 0–7、第 8 行列 8–15 |
| 槽对 Down（3.4 B） | 低槽 `2p` 的 expert / 高槽 `2p+1` 的 expert 的同一 64-K 步（各 lane 按槽取 expert 偏移） | 第 `i` 行只在 `i%2 = ⌊g/2⌋` 的 K 段放「该槽 `mq` 行的同一 K 组」，其余放 0（读 LDS 的全 0 行）：偶数行只含低槽，奇数行只含高槽 | 低槽取第 0 / 8 行，高槽取第 1 / 9 行，各乘自己的通道因子、`ms`、路由权重 |

**激活操作数**：
- 激活在内存里是自然 K 序：lane `16g + j` 取第 `j` 行 64-K 步里的第 `16g..16g+15` 个字节（FP8 一值一字节），正好是权重 K 组 `g` 的那 16 个 K。decode 的激活只有一个 token，从 LDS 按 K 组广播读。
- prefill Gate/Up 在每个 128-K 步内重排 K：K 段 `g` 的 lane 在两个 64-K 半步里读同一个 32-K 组（一个 MXFP4 指数组），每个 lane 每步只建一张小表；从 LDS 读激活时按同样的重排取。
- Pro 的 Down（16 B 不成对）：每个 128-K 块里 K 段 `g` 的 lane 取激活的第 `32g..32g+31` 个字节（两次 16 B，前 16 B 的两半进第 0、1 条 MFMA，后 16 B 进第 2、3 条）。decode 从 LDS 广播读；stream 从 LDS（行距 `K + 16` B，16 行起始 bank 两两不同）或全局直读；prefill 由 tiled MMA 的 K 置换（每 128 个 K 一组，K 段 `g` 取连续 32 个）从 LDS 读。量化点不改，仍写自然序（`xq` 还要给 shared 的 FP8 GEMM 用）。

**16 B 不成对的结果怎么取**：两块（相邻两个 16 列块）各一条累加链，链内一个 128-K 块 4 条 MFMA 首尾相依。decode（激活广播）的第 0 行就是这块的 16 个通道：lane `i` 拿第 `i` 个，不再相加列 `n` 与 `n+8`；stream / prefill（权重作 `A`）的 lane `16q + t` 拿每块第 `4q..4q+3` 个通道、排序行 `t`，stream 写出：块 16 / 32 每块一次 8 B；块 64 让 lane `16q + t` 与 `16(q ^ 1) + t` 对换一半，凑成 8 个连续通道、一次 16 B（8 B 布局本来就是 16 B）。Gate/Up 的两条链是同通道的 gate 块与 up 块：同一 lane 已有这 4 个通道的 gate 与 up，`SiLU(gate)·up` 不再跨 lane 交换（行成对的 `l ^ 32` 交换只留给 8 B 布局）。

**shared 的 FP8 权重**（decode 混合 Gate/Up）：按 16 行 × 64-K 块存、不解码，直接当操作数；一个 WG 算 8 个通道：lane `16g + n` 读 K 组 `g` 的 gate 行（`n < 8`）或同通道的 up 行（`n ≥ 8`），一条 MFMA 的 16 列 = 8 个 gate + 8 个 up，4 个 wave 各管 K 的四分之一。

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
- **SDMA 队列**（H 切的 x / `mid` 全收集与推送）：每对（本卡，对端）一条用户态队列，包由 kernel 写、写写指针、敲门铃，不经主机，CUDA graph 重放照常推进；每次提交前先等本队列空闲（有上限，超时置入口错误位、这次不发包）；`reset()` 不动队列，只有 `close()` 销毁。

<details><summary>缓冲与 owner · 两种协议的取舍 · 可见性 · 跨调用不覆盖 · 不会死锁</summary>

- decode 交换的是未舍入的 f32，其余送的是已舍入成 bf16 的 partial。
- 同一实例第一次跑某个 M 时等待上限放宽到 300 s（对方可能还在编译）。

**为什么先写进对方的 `inbox` / `landing` 再由对方拷**：`out` 和入口的输出是每次调用传入的普通张量，不在共享映射里，别的卡寻址不到；Pro DP8 过了 decode 档的入口反过来把输出放在本卡 `inbox` 里，不拷（3.1 A 直写）。

**共享缓冲多大**（每卡；`m_max` = 建层时给的批上限，DP 为 `W` × 每卡 token 上限）：

| 缓冲 | 谁用 | 字节 | 例 |
|---|---|---|---|
| decode 交换的 f32 `inbox`（两套） | 3.5 A | `2·W·32·H·4`（最多 32 行） | DS 5.2 MB、Pro 14.7 MB |
| 整层单 kernel 的 `mid` 落地区（两套；不缓存，但只有本卡读写；建了 `decode_fused` 的 AR 层才建，建层时） | 3.2 A 整层单 kernel | `2·32·槽列·I·4` | DS 1.0 MB |
| `moesum_lamport` 的 `inbox` + `landing`（两套） | 3.5 B | `2·(W+1)·mid_m·H·2`（`mid_m` = `moesum_lamport` 的行上限，DS / Pro AR 1024） | DS 105 MB、Pro 264 MB |
| `reduce_flag` / `Down_tp` 的 `inbox`、`landing`（各一套，epoch 旗） | 3.5 C、D | 各约 `m_max·H·2` | DS `m_max` 32768：各 335 MB |
| DP 入口的 `inbox` | 3.1 A | `m_max·(H + 128)`（≥ 2^31 时不建，3.1 A） | — |
| H 切 `mid` 的落地槽与段计数（第一次走 H 切的批次才建） | 3.5 E | `W` 个槽 × 排序块上界 × 64 行 × 约 596 B | DS `max_local_tokens` 2048 / 8192：175 / 526 MB |
| stream 档 H 切的落地槽（第一次走这一档的批次才建） | 3.5 E2 | `W` 个槽 × `W`·min(`max_local_tokens`, 864)·7 行 × 624 B（864 = `R` 54 的批；不建 H 切的层没有这一项） | DS `max_local_tokens` 256 / 512 / ≥ 864：18 / 36 / 60 MB；`w2h_only` 的 DP 层按 1120（`R` 70）：≥ 1120 为 78 MB（与默认层共用工作区时按大者重建，旧槽与它的指针表 `htab` 留到 `close`：之前捕获的 graph 仍按它们的地址重放） |
| H 切推送的落地块（两种 H 切共用，第一次用到时建） | 3.5 E、E2 | `max_local_tokens`·`H`·2 | DS `max_local_tokens` 8192：84 MB |
| H 切 x 的定序区：按序排好的本卡 x 行、各卡的行表与需求表（第一次走 H 切的批次才建） | 3.5 E | 约 `max_local_tokens`·`H` | DS `max_local_tokens` 8192：42 MB |
| 旗、epoch、完成计数、奇偶位 | 各 kernel | 按 tile / 单元数，KB–MB 级 | — |

- H 切的 w2 不在共享缓冲里，是层的权重（设权重时各卡交换），只给 `W`·`max_local_tokens` 到得了 H 切（TUNE 的 `dp_hsplit` /
  `dp_stream_hsplit` 开着的界）的层建：两种 H 切（3.5 E、E2）共读 16 B 的一份（w2h，DS 每层每卡 608 MB），要 `max_local_tokens` ≥ 256
  （层的 `HSPLIT_G128` 关时 stream 档不走 H 切，≥ 1409 才建），stream 档 H 切另有 shared 行 3 MB（对照表见 2.1）；超过 33946 都不建
  （32 位偏移，3.5 E）。M17 之前 256–1408 的层（M16 时 256–1248）建 8 B 的 w2s（469 MB），≥ 1409 的层 w2h 与 w2s 两份（1.08 GB）；
  实测每层每卡（torch 分配器差分，对 M17 之前的代码）：`max_local_tokens` 256 / 1408 的层 w2 各份合计 1.232 GB（TP 路径 621.3 + w2h 607.5
  + shared 行 3.0 MB；之前 1.090 GB：TP 路径与 w2s 的 3 片同缓冲 1087.2 + shared 行），多 141.6 MB（分配器差分 +141.2 MB）；1409 / 8192
  的层同为 1.232 GB（之前再加 w2h，1.698 GB），省 466.0 MB（分配器差分 −467.0 MB）。建层后才第一次用到的这些缓冲（连同 SDMA x 的队列与旗区）
  是各卡一起的集体分配，不能放进 CUDA graph 捕获：第一次用到它们的批次（第一次 H 切或 SDMA x 批次）在捕获里时，层在任何集合操作之前
  抛 RuntimeError，先在捕获外跑一次这个批量（或 `prepare`）。

- 本卡的中间量不在共享缓冲里：`routes` 按排序行开（含填充行），`M·TOPK·H·2` 字节量级（3.4 C）。
- **owner**：
  - AR 把 token tile（`moesum_lamport` 里是更小的单元）按编号轮流分给各卡（`owner = 编号 % W`），同时在途的 tile 用上所有卡间链路；owner 收齐、相加、写本卡 `out`，再写进其余卡的 `landing`，其余卡拷进自己的 `out`。
  - decode 档不设 owner，每张卡收齐各卡 partial 自己加。
  - DP 的 owner 就是 home 卡，只写本卡 `out`，不广播。

**两种协议的取舍**：

| | 数据即旗 | epoch 旗 |
|---|---|---|
| 谁用 | decode 交换（3.5 A）、`moesum_lamport`（3.5 B） | DP 入口（3.1 A；Pro、DS 的 decode 档并进 Gate/Up，3.2 A；DS DP4 stream 档块 64 段的行并进 Gate/Up，3.2 B；DS DP4 stream 档的路由旗，排序并进入口，3.1 A Ⓓ）、`reduce_flag`（3.5 C）、`Down_tp`（3.5 D） |
| 发 | 直接把数据写穿到对方的接收缓冲 | 先写穿数据 → 等写落地 + barrier → 再写穿旗 = 本次 epoch |
| 收 | 接收缓冲平时存哨兵；逐字轮询到不是哨兵就是到了 | wave 0 系统级轮询旗到本次 epoch → barrier → 再系统级读数据 |
| 跨调用复用 | 收完写回哨兵；缓冲两套，每个交换单位一个奇偶位轮换 | epoch 存在设备上、每次调用 +1；旗只留最近的值，不用清 |
| 为什么用它 | 省掉单独旗的一趟跨卡往返：这个大小上 aiter 的 custom all-reduce（数据即旗）快过 `reduce_flag` / `Down_tp` | 只写一个 4 B 旗，不用逐字查、不用复位哨兵；大输出改用它的对比实测依据未记录 |
| 代价 | 每个字都要查、收完都要写回哨兵，缓冲按数据量开两套（`moesum_lamport` 到 M1024 每卡约 105 MB） | 多一趟旗的往返；先写后旗要等写落地 |

**同步字总表**（照 host.py 的工作区与各 kernel 读出；「共享」= 在 hipIpc 对称堆里、各卡可写，「本卡」= 只有本卡读写）。graph 下都成立的共同原因：这些字都在设备上、只由 kernel 推进，主机不存每次调用的状态，重放同一串 kernel 就照常推进；表里只写各自多出来的条件。

| 同步字 | 在哪 | 谁写 | 谁读 / 等 | 每次调用怎么推进 | `reset()` 清不清 | graph 下 |
|---|---|---|---|---|---|---|
| decode 交换的收件箱 + 奇偶位 | 工作区：f32 收件箱两套（共享，平时哨兵）；奇偶位每个交换单位一字（本卡） | 发方把未舍入的 f32 partial 写穿进对方收件箱的第「奇偶位」套 | 收方逐字轮询到不是哨兵，收完写回哨兵 | Down 末步收完、写回哨兵后，lane 0 把本单位的奇偶位异或 1 | 收件箱重填哨兵，奇偶位清零 | 见表前 |
| 整层单 kernel 的 `mid` 落地区 + 奇偶字 | 工作区：落地区两套 [奇偶, 32·槽列 行, I] f32（不缓存，平时哨兵）；奇偶字每个 Gate/Up 任务一字（按 token、槽、通道块）、每个 Down WG 一字（本卡） | 同一 kernel 的 Gate/Up 任务把 mid 值写穿进第「奇偶字」套（数据即旗），并把另一套的同一字写回哨兵 | 本卡同一 kernel 的 Down WG 逐行轮询到不是哨兵（有界，超时置 decode 错误位），读完不写回 | 每个任务 / WG 末尾线程 0 把自己的奇偶字异或 1；同一 token 的写方与读方每次调用都翻，所以一致 | 落地区重填哨兵，奇偶字清零 | 同上 |
| 读 w2h 的整层单 kernel 的 `mid` 落地区、出口槽 + 奇偶字 | 工作区（`add_dhsplit`，建层时建）：落地区两套 [奇偶, 源卡, 32·槽列 行, I] f32、出口槽两套 [奇偶, 源卡, 32, H/4/16, 片, 16] f32（都在对称堆里，不缓存，平时哨兵）；奇偶字同上一行（本卡，另一组） | 各卡同一 kernel 的 Gate/Up 任务把 mid 值写穿进 4 张卡落地区的 [奇偶, 本卡, …]（先把本卡落地区另一套、4 个源卡的同一字写回哨兵）；Down WG 把本片 partial 写穿进 4 张卡的出口槽 | 本卡 Down WG 逐行轮询落地区 [奇偶, 片 z]，读完不写回；出口逐字轮询本卡出口槽里卡 z 送来的 4 片，收完写回哨兵（都有界，超时置 decode 错误位） | 同上一行；出口槽用 Down WG 的奇偶字；各卡同一 token 的调用次数相同，所以跨卡也一致 | 都重填哨兵，奇偶字清零 | 同上 |
| 读 w2h 的整层单 kernel DP 版的入口旗 + 调用计数、路由字 | 工作区（`add_dhsplit_entry`，建层时建）：入口旗区每来源行（卡 p 的第 i 行）一字（共享，0 起）；调用计数每个 Gate/Up 任务（按来源行、槽、通道块）一字、每个推送者（按 x、行）一字（本卡）；路由字在落地区之后 [奇偶, 32, 2·槽列]（共享堆里，只有本卡读写，平时哨兵） | 推送者写穿 x 行后发旗 = 自己这一行的计数 + 1，存回；token 的首个任务把路由写穿进本卡路由字的第「奇偶字」套（数据即旗），另一套写回哨兵 | Gate/Up 任务的 wave 0 等自己来源行的旗 = 自己的计数 + 1（有上限，超时置入口错误位）；Down WG 轮询本卡路由字（有上限，decode 错误位） | 每个任务 / 推送者做完自己那一行就把自己的计数加 1；各卡同一来源行的调用次数相同，所以收发两方一致；路由字随奇偶字 | 旗与计数清零，路由字重填哨兵（随落地区） | 同上 |
| `w2h_only` stream 档 H 切的落地区、出口收件箱 + 奇偶字 | 工作区（`add_har`，建层时建，一个对称堆，不缓存）：落地区两套 [奇偶, 源卡片, T·7 行, 592 B]（平时哨兵 0x80）、收件箱两套 [奇偶, 源卡, T·5 单元, 512 B]（平时全 1），T = min(W·`max_local_tokens`, 2816)；落地区的奇偶字与到达计数（本卡 2 字）、每单元一个奇偶字（本卡） | 各卡的 Gate/Up 把 FP8 `mid` 与行 scale 按路由行写穿进 4 张卡落地区的 [落地奇偶, 本卡片]（数据即旗）；出口把本卡列的路由和写穿进 3 张卡收件箱的 [单元奇偶, 本卡, 单元] | 本卡 Down H 按片系统级读落地区，查到哨兵整片重读（有界，超时置入口错误位）；出口逐字轮询收件箱里 3 张卡的片（有界，超时置求和错误位），收完写回全 1 | 出口把本 token 在本卡落地区 [本次奇偶] 的行写回哨兵（本卡 Down H 已读完）、翻单元奇偶；每个 WG 到达计数 + 1，最后到的翻落地奇偶、计数清零；对端下一次写这一套要隔一次调用（3.5 E3） | 落地区重填哨兵、收件箱重填全 1，奇偶字与计数清零 | 同上 |
| decode 入口并进的调用计数 | 工作区：奇偶位数组末尾一字（本卡） | `dp` 的 decode Down 末尾（块 0 的 lane 0）加 1 | 入口并进的 Gate/Up 只读：本次 epoch = 存的 + 1（它的旗在入口旗区） | 每次调用 +1 | 清零（随奇偶位） | 同上 |
| `moesum_lamport` 的收件箱、landing + 奇偶位 | 工作区：收件箱与 landing 各两套（共享，哨兵）；奇偶位每单元一字（本卡） | 发方写穿；AR 的 owner 把和写进各卡 landing | 收方逐半字轮询到不是哨兵，收完写回哨兵 | 每个单元末尾 lane 0 把奇偶位异或 1 | 重填哨兵，奇偶位清零 | 同上 |
| `reduce_flag` 的旗 + epoch | 工作区：旗区（共享，每 tile `W` + 1 字）；epoch 每 tile 一字（本卡） | 非 owner 写完 partial 发旗 = 本次 epoch；owner 加完发 AG 旗（等不齐时带中毒位） | owner 的 wave 0 等各卡的旗；其余卡等 AG 旗 | 本次 = 存的 + 1；每个 tile 做完由线程 0 存回 | 都清零 | 同上 |
| `Down_tp` 的旗 + epoch + 列块计数 | 工作区：旗区 2（共享）；epoch 每（列块，tile）一字、计数每个列块一字（本卡） | 计算 WG 做完一块给本列块计数 +1（设备级原子）；求和 WG 发旗 = 本次 epoch | 求和 WG 先等计数到齐（本列块与列块 0 的），再等对方的旗 | epoch 同上；计数由第二个 kernel（gather / wait）开头清零 | 都清零 | 同上 |
| DP 入口的旗 + epoch | 工作区：入口旗区（共享：数据旗 [推的 WG][来源卡]、decode 入口并进的旗、stream Gate/Up 推行段的旗 [段][来源卡][推送 WG]、排序并进的 R 旗 [推的 WG][来源卡]）；epoch（本卡：每个推的 WG 一字 + 排序到达计数一字） | 推的 WG 写穿数据后发旗 = 本次 epoch；推送 WG 发段旗（值 = 入口存回的 epoch） | 各卡 wave 0 等齐；排序 WG 等 R 旗；stream Gate/Up 等段旗 | 推的 WG 收尾存回（本次 = 存的 + 1；排序并进时先等本代到达计数凑满）；到达计数每代 +128 | 旗、epoch、到达计数都清零 | 同上 |
| stream Gate/Up 收尾量化的同步区（3.2 B Ⓠ） | 层私有：每个排序块 160 字（到达计数 + 行最大的两个半区） | 同块各通道组 WG 原子 max 行最大，wave 0 到达 | 同块通道组的 wave 0 等计数到本代起点 + 16（有上限） | 每代固定 +16（通道组 0 加 17 − G，其余加 1）；计数 & ~15 是本代起点；通道组 0 清另一个半区给下一代 | **不清**：计数自定界，超时后照常前进，不需要清 | 分配时清零、只增长不释放（graph 记的是地址） |
| H 切的旗 + epoch | 工作区：旗区（共享：段旗 [来源卡][段]、done 旗、推送旗 [列组][来源卡]、x 旗 [来源卡]）；epoch 一字（本卡） | 都由对端 SDMA 的 FENCE 包写：段旗、done、推送旗 = 本次 epoch；x 旗 = (epoch, 已到行数) | Down 等段旗，Y 等推送旗，Gate/Up（按项）或 x 的等待 kernel 等 x 旗 | 全收集发包 kernel 取 e = 存的 + 1、写进包、发完存回；x 全收集发包用同一个 e、不存回，只有 `Down_tp` 档（x 走 SDMA 的全部批次，M16 起即全部 `Down_tp` 档；没有全收集发包）由它自己存回 | 清零 | 包里的旗值由 kernel 按设备上的 epoch 写 |
| H 切的段计数与块计数 | 工作区（本卡） | Gate/Up 写完自己那份（一项或一个通道组）就给所在段的计数加（行 scale 回退另用块计数） | SDMA 的 POLL 包轮询段计数（不设重试上限） | 全收集发包 kernel 开头清零本次用到的计数 | 清零 | 见表前 |
| SDMA 队列的写指针与完成栅栏 | 设备上的指针页（本卡） | 发包 kernel 写包、写写指针、敲门铃；引擎执行到批尾写完成栅栏 | 下一次发包前先等本队列空闲（栅栏 = 写指针，有上限，超时置入口错误位、不发包） | 每批推进一次 | **不动**（`close()` 才销毁） | 包由 kernel 写，不经主机 |
| gateup_lm 的取票计数 | 层私有：8 个 XCD 队列各一字 + 取完票的 WG 数 | WG 原子取票（空了去偷别的队列） | — | 每次 launch 末由最后一个取完的 WG 清零 | 不清（不需要） | 分配时清零一次 |

**SDMA 队列：跨调用、graph 与超时**（H 切的 `xag_send`、`midag_send*`、`hsplit_push*`）：
- 每对（本卡，对端）一条用户态 SDMA 队列，环 64 KiB；写指针与「上一批完成」的栅栏字放在设备上的指针页，发包 kernel 的 wave 读写指针、写包、写写指针、敲门铃（都是系统级写，每步之间等访存计数归零），不经主机，所以 graph 重放时照常推进。
- 每次提交前发包 kernel 先等本队列空闲（上一批的完成栅栏 = 写指针），有上限；超时置入口错误位、这次不发包（环不会被写爆），等它的对端随后也超时。
- 段的 POLL 包不设重试上限：它等的段计数由本卡自己的 Gate/Up 写，Gate/Up 里的等待超时后仍照常计数，所以 POLL 总会完成；队列卡死没有专门的用例。
- `reset()`（集体）：同步、跨卡 barrier 后清零各组的旗、epoch、计数与奇偶位（含 H 切的旗、epoch 与段计数），把哨兵缓冲重新填满，再同步、barrier；不动 SDMA 队列。gateup_lm 的取票计数每次 launch 末由最后一个 WG 清零；stream Gate/Up 收尾量化的同步字（3.2 B Ⓠ）与入口排序的到达计数按「每代固定增量」推进，不靠清零。

| 错误位 | 谁置 |
|---|---|
| 1 | `reduce_flag` / `Down_tp` 的等待 |
| 2 | decode 交换的等待；整层单 kernel 的 Down 等本卡 `mid` 行 |
| 4 | `moesum_lamport` 的等待 |
| 8 | DP 入口及其后的等待：入口、排序并进、Gate/Up 收尾量化与推行段、H 切的 x / 段 / 推送旗、SDMA 队列空闲 |

`check_errors()` 读到非 0 就清位并抛 RuntimeError（带位值）；`poll_errors()` 只读，`error_flag()` 是设备上的张量（不同步）。

**有界等待的细节**：错误位已置时再等只轮询一次（一张卡掉线只花一次超时）；epoch 协议里 owner 等不齐时仍发旗、带「中毒」位，晚到的卡读到也置错误位；集体重置把旗、epoch、计数清零，把哨兵缓冲重新填满。

**可见性：写穿与「等写落地」**：
- 写穿 = 系统级缓存策略：写直达目标内存、读绕过 cache。gfx942 有多个 XCD（MI308X 4 个、MI300X 8 个），L2 各自独立，所以跨卡、以及同一次 launch 里跨 XCD 传的数据（`Down_tp` 的 `routes`、`loc`、partial）都用写穿：同一张卡上不同 WG 之间传数据也要这样做。
- 发布 = 数据写出 → 等本 wave 访存计数归零 → WG barrier → 系统级写旗；获取 = wave 0 系统级轮询旗 → barrier → 系统级读数据；同卡的完成计数用设备级原子加、系统级轮询。
- 数据即旗没有旗也没有 fence：一个 16 B 的包可能分几次落地，所以每个半字（`moesum_lamport`）或字（decode 交换）都单独查是不是哨兵。
- **哨兵**：kernel 写不出的 NaN（算出的值恰好是它时改发另一个 NaN）。超时可能在缓冲里留下晚到的包，之后的调用会错，直到集体重置把缓冲恢复成哨兵、奇偶位清零。

**数据即旗为什么两套缓冲就够**：
- 本卡第 `n` 次调用写对方的缓冲 `b`，同一交换单位下次写同一套 `b` 是第 `n+2` 次。中间第 `n+1` 次本卡收到了对方的数据，而对方发它时自己第 `n` 次的 kernel（含写回哨兵）已经结束——同一条 stream 上的 kernel 按顺序执行。
- 只有一套时，第 `n+1` 次的数据可能赶在对方复位第 `n` 次之前到达、被复位抹掉。
- 前提：每次调用每张卡都从每个对方收到数据——decode 交换的 AR 天然满足；`moesum_lamport` 的 AR 要单元数 `M·H/512 ≥ W`；DP 要 `M_r ≥ 1`。

**跨调用不覆盖：epoch 协议与 H 切的缓冲**：
- `reduce_flag` / `Down_tp`：
  - 非 owner 下次写 owner 的 `inbox` 之前，本次 kernel 必已等到 owner 的 AG 旗（owner 读完 `inbox` 才发；DP 不拷也要等）。
  - owner 下次写某卡的 `landing` 之前，必已收到那张卡下次的 RS（那张卡拷完本次 `landing` 才发）。
  - `Down_tp` 的旗槽按（列块，tile）固定，换列块数的调用也落在同一个槽。
- DP 入口：下次写对方 `inbox` 之前，本次出口的 reduce-scatter 必已收齐各卡数据，而对方是在自己入口拷贝结束之后才发的。直写变体没有拷，靠的是对方读完本次入口输出才发：读它的排序、Gate/Up 与侧流 shared 都在发送的 kernel 之前结束（侧流在此前汇合）；decode 档的 Down 在同一个 kernel 里一边读路由一边发送，不满足，所以 decode 档仍拷。
- decode 入口并进 Gate/Up（3.2 A 的 AG 变体）：Gate/Up 直接读本卡 `inbox`，路由另抄一份给 Down；下次写对方 `inbox` 之前，本卡 Down 的交换必已收到对方的 partial，而对方发它时自己的 Gate/Up（全部读 `inbox`）已结束。旗的 epoch 不能由 Gate/Up 自己加（同一 kernel 里晚开的 WG 会读到加过的值），改用 decode 交换奇偶位数组末尾的一个字：Gate/Up 只读（本次 = 存的 + 1），`dp` 的 Down 末尾加 1；旗按来源卡一字、每次调用每张卡都写，不会读到更早一次的同值。
- stream 入口并进 Gate/Up（3.2 B 的 Ⓐ）：推送 WG 把本卡行的其余各段写进对方 `inbox`，与直写入口同理——下次写之前，本次出口的 reduce-scatter 必已收齐对方的数据，而对方读 `inbox` 的 Gate/Up 在它发送之前已结束。旗按（段，来源卡，推送 WG）各一字，值 = 本次入口存回的 epoch（Gate/Up 只读不加），每次调用都写。
- 排序并进入口（3.1 A Ⓓ）：路由写进对方 `inbox` 同直写入口；R 旗按（推的 WG，来源卡）各一字，值 = 该推的 WG 本次的 epoch，每次调用都写。排序 WG 在同一次 launch 里读各推的 WG 的 epoch，推的 WG 改它（存回）之前要先等本卡的排序 WG 都到达：到达计数每次调用正好加 128（第 0 个排序 WG 补齐），推的 WG 在发 R 旗之前读到的计数就是本代起点（排序 WG 等齐 R 旗才到达），所以不需要清零，graph 重放与超时后照常对齐；集体重置把它与旗、epoch 一起清零。
- H 切的各块缓冲（3.5 E、E2；靠队列空闲与跨卡等待的先后，不靠 epoch；除 stage 一条照代码注释，其余照代码的发出顺序与等待推出，代码没有注释写明）：
  - 入口 `inbox`（含 SDMA 送来的 x 行）：H 切档的出口不是 reduce-scatter，是 Y 等齐各对端的推送；对端的推送排在它的 Down 之后，Down 又在它读 `inbox` 的 Gate/Up 之后，所以论证同上面的 DP 入口。
  - 落地槽的本卡槽（本卡 Gate/Up 写，本卡的 SDMA 拷给对端）：下一次调用的 Gate/Up 排在发包 kernel 之后，而发包 kernel 先等本卡每条队列空闲，即上一批包（含拷这个槽的 COPY）都已执行完；等超时就置错误位、这次不发包。
  - 落地槽的对端槽（对端的 SDMA 写，本卡 Down 读）：对端下一次调用开始之前，它上一次的 Y 已等到本卡的推送旗，而本卡的推送排在本卡读落地槽的 Down 之后（同一条流）。
  - 推送落地块（对端的推送写，本卡 Y 读）：对端下一次的推送排在它下一次的 Down 之后，那次 Down 要等本卡下一次全收集的段旗；本卡发出下一次的全收集时，本卡上一次的 Y 已结束（同一条流）。
  - stage（X 写，本卡的推送从它拷走）：代码注释——调用返回时本卡的推送可能还在读它（对端等它、本卡不等）；下一次调用要在每张对端的下一次 Gate/Up 之后才写它（X 排在 Down 之后，Down 等对端下一次的段旗）。下一次的发包 kernel 先等本队列空闲，也已把上一次的推送等完。
  - x 定序区：本卡按序排好的 x 行（x 全收集的源）在下一次调用里先于发包 kernel 被重写；那时本卡上一次的 x 包已执行完：同一条队列里 x 包排在全收集包之前，对端上一次的 Down 等到了本卡的段旗（FENCE 在 x 包之后），本卡上一次的 Y 又等到了对端的推送。各卡的行表与需求表（本卡的定序 kernel 写进各卡，各卡 Gate/Up 读）同理：对端上一次的 Gate/Up 在它的推送之前结束。`Down_tp` 档（M16 起全部批次）以入口 `inbox` 的本卡槽为源：对端上一次的 `Down_tp` 在它等齐 x 之后，本卡上一次的出口又等到了它的 partial。

**为什么不会死锁**（各跨卡 kernel 共用的三条；对方根本不来时由有界等待兜底）：
- ① 先发后等：每个等待者在等之前已把自己要发的数据发出（decode 交换、`moesum_lamport`、DP 入口的推、`reduce_flag` 的非 owner）；stream 入口并进 Gate/Up 的推送 WG 只推不等，编号排在计算 WG 之前（②③）。
- ② 只等「同号」或「编号更小」的 WG：各卡同号 WG 按同序处理相同的单位，`Down_tp` 里被等方在 grid 里排在前面。
- ③ 按 XCD 编号派发：WG `i` 落在 XCD `i mod n`（`n` = XCD 数，MI308X 4、MI300X 8），每个 XCD 内按编号从小到大派发上 CU，编号最小的未完成 WG 总在 CU 上跑，等待链必然走到头。这是硬件的派发行为：decode 交换、`moesum_lamport`、`reduce_flag`、`Down_tp`、DP 入口与整层单 kernel（本卡 Down 等编号在前的 Gate/Up）不会死锁的论证都依赖它；没有单独测它的用例；与别的进程共用 GPU 或设了 CU 掩码时是否仍成立没有验证；万一不成立由有界等待兜底。

</details>

## 3. 从前往后：各步的 kernel

按一次调用的先后：3.1 ① 前端 → 3.2 ② Gate/Up → 3.3 ③ 行量化 → 3.4 ④ Down → 3.5 ⑤ 跨卡求和 → 3.6 shared。卡片统一为用在哪 → 输入 → 输出 → 任务划分（含占用）→ 数据放置 → 流水线 → 关键设计，理由与实测在末尾折叠里；流水线是一张「序言 → 稳态 → 收尾」流程图，照代码的发出顺序、调度与数据依赖画，图例在 [3.1 A](#a-dp-入口) 写全；占用的算法与全表见[第 4 节](#4-资源与占用一览)，grid 例里「一轮」= 全部 WG 能同时驻留；三档各自的思路见 1.1 的折叠。

### 3.1 前端

#### A. DP 入口

- **用在哪**：DP（#3、#7、#8、#12）在 ① 之前的入口，标签 `a8w4_quant_ag`；Pro DP8 与 DS DP 过了 decode 档（#7、#8、#12）用直写变体（下表只列 Pro 的占用与流程，DS 的同一变体按 `W` 4 编译）；它们的 #12 在 TUNE 的 `dp_shared_preq` 开的档换先量化变体 `a8w4_quant_ag_pq`（下文 Ⓑ：本卡行已由主流量化好，只推送，3.6 B）；DS DP4 的 #8 块 64 段（`M_r` 401–864，TUNE 的 `dp_stream_ag`）换只发首块的变体（下文 Ⓒ：其余各卡只收每行首 1 KiB 与 scale、路由，剩下的段由 Gate/Up 推，3.2 B Ⓐ）；DS DP4 stream 档的 `M_r` 16–864（TUNE 的 `dp_entry_sort`）把 ① 的排序并进同一次 launch（下文 Ⓓ：先推路由，排序 WG 等齐各卡路由就排、与 x 的量化和推送重叠；标签 `a8w4_quant_ag_sort`；`M_r` 256–864 走 H 切（[3.5 E2](#e2-stream-档的-h-切)），并进的是它的确定性排序（带紧凑起点），标签加 `_det`：块 32 为 `a8w4_quant_ag_sort_det`、401–864 加 Ⓒ 为 `a8w4_quant_ag_head_sort_det`；不带 `_det` 的 `a8w4_quant_ag_head_sort` 只在不建 H 切的层（`max_local_tokens` > 33946）的 401–704 用）；DS DP4 的 H 切档（#12 `M_r` ≥ 1409，层的 `HSPLIT_XAG`）本卡行先量化，x 行由 SDMA 按 token 最小 routed expert 号的顺序全收集（`Down_tp` 档全部按 TUNE 的 `dp_xag_min_m` 也由 SDMA 全收集，按行号顺序发（没有 `xag_order`），Gate/Up 前 `xag_wait` 等齐全部行）（[3.5 E](#e-h-切的全收集与推送) 的 `xag_order`、`xag_send`），本 kernel 只推 scale 与路由（`a8w4_quant_ag_pq_head`：Ⓑ 加首块数 0，64 个 WG），它的旗也发布 `xag_order` 写进各卡的行表与需求表。Pro DP8 的 decode 档与 DS DP4 `M_r` ≤ 2（#3）不单独发它，推与等并进 decode Gate/Up（[3.2 A](#a-decode) 的 AG 变体，推的字节相同），DS DP4 `M_r` 3–4 与 MTP 的 DP decode 还用它。
- **输入 → 输出**：本卡 `x` bf16 `[M_r, H]` 与路由 `[M_r, 槽列]` → 每卡都有全部 `M` 行的 `xq` FP8 `[M, H]`、`xs` f32 `[M]` 与路由，字节与 AR 的前端量化相同；直写变体的这些输出就在本卡 `inbox` 里。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>4 卡（DS / MTP）</td><td>#3、#7、#8、#12 的入口</td><td>4（寄存器）</td><td>104 → 4</td><td>0</td><td>4 行 × <code>H</code> 列（一组），各 WG 轮流取组</td><td>4</td><td>1 → 4</td><td>4×1</td><td>这一组的一行</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS / MTP DP（#3、#7、#8、#12） · 主路径</summary><pre>序言
  读本 WG 的 epoch（本次值 = 存的 + 1）与各卡 inbox、旗的地址 → 等
推：本 WG 的每一组（4 行，wave i 管第 i 行；越界行的读写都作废）
  发读 x 行 | 发读这一行的路由 id、路由权重
  → 等 x 行 → 行最大值 → scale、倒数（[极端行] 这一行逐值除法）
  → 逐段：量化 → 写本卡 xq | 写穿其余各卡的 inbox（从本卡 +1 号卡起）
  → 等路由 → 写本卡 xs、路由 id、路由权重 | 写穿其余各卡 inbox 的行尾
发布与等待
  等写落地 → b → 线程 0 在其余各卡置旗 F[w][本卡] = epoch
  → wave 0 轮询本卡上其余各卡 s 的 F[w][s] 到 epoch（有界等待，超时置入口错误位）→ b
拷：本 WG 的每一组
  发读本卡 inbox 里各卡推来的这一组行（FP8 行 + 行尾，系统级读）→ 等 → 写本卡 xq、xs、路由 id、路由权重
收尾
  线程 0 存回 epoch</pre></details></td></tr>
<tr><td>8 卡（Pro）</td><td>Pro DP8 的 #3（decode 档）</td><td>2（寄存器）</td><td>256 → 2</td><td>0</td><td>同上</td><td>4</td><td>1 → 2</td><td>4×1</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro DP8（#3） · 主路径</summary><pre>序言
  读本 WG 的 epoch（本次值 = 存的 + 1）与各卡 inbox、旗的地址 → 等
推：本 WG 的每一组（4 行，wave i 管第 i 行；越界行的读写都作废）
  发读 x 行 | 发读这一行的路由 id、路由权重
  → 等 x 行 → 行最大值 → scale、倒数（[极端行] 这一行逐值除法）
  → 逐段：量化 → 写本卡 xq | 写穿其余各卡的 inbox（从本卡 +1 号卡起）
  → 等路由 → 写本卡 xs、路由 id、路由权重 | 写穿其余各卡 inbox 的行尾
发布与等待
  等写落地 → b → 线程 0 在其余各卡置旗 F[w][本卡] = epoch
  → wave 0 轮询本卡上其余各卡 s 的 F[w][s] 到 epoch（有界等待，超时置入口错误位）→ b
拷：本 WG 的每一组
  发读本卡 inbox 里各卡推来的这一组行（FP8 行 + 行尾，系统级读）→ 等 → 写本卡 xq、xs、路由 id、路由权重
收尾
  线程 0 存回 epoch</pre></details></td></tr>
<tr><td>8 卡直写（Pro）</td><td>Pro DP8 的 #7、#8，与 <code>dp_shared_preq</code> 关的 #12</td><td>3（寄存器）</td><td>136 → 3</td><td>0</td><td>同上</td><td>4</td><td>1 → 3</td><td>4×1</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro DP8（#7、#8、#12） · 主路径 + Ⓐ 直写</summary><pre>序言
  读本 WG 的 epoch（本次值 = 存的 + 1）与各卡 inbox、旗的地址 → 等
推：本 WG 的每一组（4 行，wave i 管第 i 行；越界行的读写都作废）
  发读 x 行 | 发读这一行的路由 id、路由权重
  → 等 x 行 → 行最大值 → scale、倒数（[极端行] 这一行逐值除法）
  → 逐段：量化 → 写本卡 inbox 的 xq 段 | 写穿其余各卡 inbox 的 xq 段（同一行号；从本卡 +1 号卡起） ◀Ⓐ
  → 等路由 → 写本卡 inbox 的 xs、路由 id、路由权重三段 | 写穿其余各卡 inbox 的这三段 ◀Ⓐ
发布与等待
  等写落地 → b → 线程 0 在其余各卡置旗 F[w][本卡] = epoch
  → wave 0 轮询本卡上其余各卡 s 的 F[w][s] 到 epoch（有界等待，超时置入口错误位）→ b
收尾
  线程 0 存回 epoch</pre></details></td></tr>
<tr><td>8 卡直写 + 先量化（Pro，<code>a8w4_quant_ag_pq</code>）</td><td>Pro DP8 的 #12，<code>dp_shared_preq</code> 开的档（<code>M_r</code> 353–2048）</td><td>8（上限）</td><td>47 → 8</td><td>0</td><td>同上</td><td>4</td><td>1 → 8</td><td>4×1</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro DP8（#12，先量化） · 主路径 + Ⓐ 直写 + Ⓑ 先量化</summary><pre>序言
  读本 WG 的 epoch（本次值 = 存的 + 1）与各卡 inbox、旗的地址 → 等
推：本 WG 的每一组（4 行，wave i 管第 i 行；越界行的读写都作废）
  发读本卡 inbox 里这一行的 FP8 段（主流的行量化写的）| 发读这一行的路由 id、路由权重与 xs ◀Ⓑ
  → 逐段：等 → 写穿其余各卡 inbox 的 xq 段（同一行号；从本卡 +1 号卡起） ◀Ⓑ
  → 等路由与 xs → 写本卡 inbox 的 xs（原值）、路由 id、路由权重三段 | 写穿其余各卡 inbox 的这三段 ◀Ⓑ
发布与等待
  等写落地 → b → 线程 0 在其余各卡置旗 F[w][本卡] = epoch
  → wave 0 轮询本卡上其余各卡 s 的 F[w][s] 到 epoch（有界等待，超时置入口错误位）→ b
收尾
  线程 0 存回 epoch</pre></details></td></tr>
<tr><td>4 卡直写 + 排序并进（DS，<code>a8w4_quant_ag_sort</code>）</td><td>DS DP4 的 #7、#8，<code>dp_entry_sort</code> 开、非 H 切的档（<code>M_r</code> 16–255）</td><td>4（寄存器）</td><td>104 → 4</td><td>6.8 KiB</td><td>推的 WG 同上；排序 WG、shared 行 WG 同 3.1 B</td><td>4</td><td>1 → 4</td><td>4×1</td><td>推的 WG 同上；排序 WG 同 3.1 B</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS DP4（#7、#8，M_r 16–255） · 主路径 + Ⓐ 直写 + Ⓓ 排序并进</summary><pre>序言
  读本 WG 的 epoch（本次值 = 存的 + 1）与各卡 inbox、旗的地址 → 等
  读排序到达计数（本次一代的起点） ◀Ⓓ
推路由：本 WG 的每一组（4 行，wave i 管第 i 行） ◀Ⓓ
  发读这一行的路由 id、路由权重 → 等 → 写穿本卡与其余各卡 inbox 的路由 id、路由权重两段 ◀Ⓓ
  → 等写落地 → b → 线程 0 在每张卡（含本卡）置旗 R[w][本卡] = epoch ◀Ⓓ
推：本 WG 的每一组（4 行，wave i 管第 i 行；越界行的读写都作废）
  发读 x 行 ◀Ⓓ
  → 等 x 行 → 行最大值 → scale、倒数（[极端行] 这一行逐值除法）
  → 逐段：量化 → 写本卡 inbox 的 xq 段 | 写穿其余各卡 inbox 的 xq 段（同一行号；从本卡 +1 号卡起） ◀Ⓐ
  → 写本卡 inbox 的 xs | 写穿其余各卡 inbox 的 xs ◀Ⓓ
发布与等待
  等写落地 → b → 线程 0 在其余各卡置旗 F[w][本卡] = epoch
  → wave 0 轮询本卡上其余各卡 s 的 F[w][s] 到 epoch（有界等待，超时置入口错误位）→ b
收尾
  wave 0 等排序到达计数到起点 + 128（有界等待，超时置入口错误位）→ b ◀Ⓓ
  线程 0 存回 epoch
排序 WG（排在推的 WG 之后：n_sort 个排序 WG，再是 shared 行 WG，共 n 个） ◀Ⓓ
  wave 0 读各推 WG 的 epoch（本次值 = 存的 + 1）→ 轮询本卡的 R[w][s] 到本次值（lane w 一次读全部来源卡 s；有界等待，超时置入口错误位）→ b ◀Ⓓ
  → 线程 0 到达一次（第 0 个加 129 − n、其余加 1：一代共 128） ◀Ⓓ
  → [排序 WG] 照 3.1 B 的排序 WG 排序（路由用系统级读；H 切档为确定性排序、另写各块的紧凑起点）| [shared 行 WG] 照 3.1 B 写 shared 块的排序行 ◀Ⓓ</pre></details></td></tr>
<tr><td>4 卡直写 + 排序并进 + 确定性排序（DS，<code>a8w4_quant_ag_sort_det</code>）</td><td>DS DP4 stream 档 H 切的块 32 段（<code>M_r</code> 256–400）</td><td>4（寄存器，也受 LDS）</td><td>107 → 4</td><td>15.8 KiB</td><td>推的 WG 同上；排序 WG、shared 行 WG 同 3.1 B 的确定性排序</td><td>4</td><td>1 → 4</td><td>4×1</td><td>推的 WG 同上；排序 WG 同 3.1 B</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS DP4（#8 H 切，M_r 256–400） · 主路径 + Ⓐ 直写 + Ⓓ 排序并进</summary><pre>序言
  读本 WG 的 epoch（本次值 = 存的 + 1）与各卡 inbox、旗的地址 → 等
  读排序到达计数（本次一代的起点） ◀Ⓓ
推路由：本 WG 的每一组（4 行，wave i 管第 i 行） ◀Ⓓ
  发读这一行的路由 id、路由权重 → 等 → 写穿本卡与其余各卡 inbox 的路由 id、路由权重两段 ◀Ⓓ
  → 等写落地 → b → 线程 0 在每张卡（含本卡）置旗 R[w][本卡] = epoch ◀Ⓓ
推：本 WG 的每一组（4 行，wave i 管第 i 行；越界行的读写都作废）
  发读 x 行 ◀Ⓓ
  → 等 x 行 → 行最大值 → scale、倒数（[极端行] 这一行逐值除法）
  → 逐段：量化 → 写本卡 inbox 的 xq 段 | 写穿其余各卡 inbox 的 xq 段（同一行号；从本卡 +1 号卡起） ◀Ⓐ
  → 写本卡 inbox 的 xs | 写穿其余各卡 inbox 的 xs ◀Ⓓ
发布与等待
  等写落地 → b → 线程 0 在其余各卡置旗 F[w][本卡] = epoch
  → wave 0 轮询本卡上其余各卡 s 的 F[w][s] 到 epoch（有界等待，超时置入口错误位）→ b
收尾
  wave 0 等排序到达计数到起点 + 128（有界等待，超时置入口错误位）→ b ◀Ⓓ
  线程 0 存回 epoch
排序 WG（排在推的 WG 之后：n_sort 个排序 WG，再是 shared 行 WG，共 n 个） ◀Ⓓ
  wave 0 读各推 WG 的 epoch（本次值 = 存的 + 1）→ 轮询本卡的 R[w][s] 到本次值（lane w 一次读全部来源卡 s；有界等待，超时置入口错误位）→ b ◀Ⓓ
  → 线程 0 到达一次（第 0 个加 129 − n、其余加 1：一代共 128） ◀Ⓓ
  → [排序 WG] 照 3.1 B 的排序 WG 排序（路由用系统级读；H 切档为确定性排序、另写各块的紧凑起点）| [shared 行 WG] 照 3.1 B 写 shared 块的排序行 ◀Ⓓ</pre></details></td></tr>
<tr><td>4 卡直写 + 只发首块 + 排序并进 + 确定性排序（DS，<code>a8w4_quant_ag_head_sort_det</code>）</td><td>DS DP4 stream 档 H 切的块 64 段（<code>M_r</code> 401–864）</td><td>4（寄存器，也受 LDS）</td><td>107 → 4</td><td>15.8 KiB</td><td>同上</td><td>4</td><td>1 → 4</td><td>4×1</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS DP4（#8 H 切，M_r 401–864） · 主路径 + Ⓐ 直写 + Ⓒ 只发首块 + Ⓓ 排序并进</summary><pre>序言
  读本 WG 的 epoch（本次值 = 存的 + 1）与各卡 inbox、旗的地址 → 等
  读排序到达计数（本次一代的起点） ◀Ⓓ
推路由：本 WG 的每一组（4 行，wave i 管第 i 行） ◀Ⓓ
  发读这一行的路由 id、路由权重 → 等 → 写穿本卡与其余各卡 inbox 的路由 id、路由权重两段 ◀Ⓓ
  → 等写落地 → b → 线程 0 在每张卡（含本卡）置旗 R[w][本卡] = epoch ◀Ⓓ
推：本 WG 的每一组（4 行，wave i 管第 i 行；越界行的读写都作废）
  发读 x 行 ◀Ⓓ
  → 等 x 行 → 行最大值 → scale、倒数（[极端行] 这一行逐值除法）
  → 逐段：量化 → 写本卡 inbox 的 xq 段 | [第 0 段] 写穿其余各卡 inbox 的 xq 段（同一行号；从本卡 +1 号卡起） ◀Ⓒ
  → 写本卡 inbox 的 xs | 写穿其余各卡 inbox 的 xs ◀Ⓓ
发布与等待
  等写落地 → b → 线程 0 在其余各卡置旗 F[w][本卡] = epoch
  → wave 0 轮询本卡上其余各卡 s 的 F[w][s] 到 epoch（有界等待，超时置入口错误位）→ b
收尾
  wave 0 等排序到达计数到起点 + 128（有界等待，超时置入口错误位）→ b ◀Ⓓ
  线程 0 存回 epoch
排序 WG（排在推的 WG 之后：n_sort 个排序 WG，再是 shared 行 WG，共 n 个） ◀Ⓓ
  wave 0 读各推 WG 的 epoch（本次值 = 存的 + 1）→ 轮询本卡的 R[w][s] 到本次值（lane w 一次读全部来源卡 s；有界等待，超时置入口错误位）→ b ◀Ⓓ
  → 线程 0 到达一次（第 0 个加 129 − n、其余加 1：一代共 128） ◀Ⓓ
  → [排序 WG] 照 3.1 B 的排序 WG 排序（路由用系统级读；H 切档为确定性排序、另写各块的紧凑起点）| [shared 行 WG] 照 3.1 B 写 shared 块的排序行 ◀Ⓓ</pre></details></td></tr>
<tr><td>4 卡直写 + 只发首块 + 排序并进（DS，<code>a8w4_quant_ag_head_sort</code>）</td><td>DS DP4 的 #8 块 64 段（<code>M_r</code> 401–704），只在不建 H 切的层（<code>max_local_tokens</code> &gt; 33946）</td><td>4（寄存器）</td><td>104 → 4</td><td>6.8 KiB</td><td>同上</td><td>4</td><td>1 → 4</td><td>4×1</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS DP4（#8，M_r 401–704，不建 H 切的层） · 主路径 + Ⓐ 直写 + Ⓒ 只发首块 + Ⓓ 排序并进</summary><pre>序言
  读本 WG 的 epoch（本次值 = 存的 + 1）与各卡 inbox、旗的地址 → 等
  读排序到达计数（本次一代的起点） ◀Ⓓ
推路由：本 WG 的每一组（4 行，wave i 管第 i 行） ◀Ⓓ
  发读这一行的路由 id、路由权重 → 等 → 写穿本卡与其余各卡 inbox 的路由 id、路由权重两段 ◀Ⓓ
  → 等写落地 → b → 线程 0 在每张卡（含本卡）置旗 R[w][本卡] = epoch ◀Ⓓ
推：本 WG 的每一组（4 行，wave i 管第 i 行；越界行的读写都作废）
  发读 x 行 ◀Ⓓ
  → 等 x 行 → 行最大值 → scale、倒数（[极端行] 这一行逐值除法）
  → 逐段：量化 → 写本卡 inbox 的 xq 段 | [第 0 段] 写穿其余各卡 inbox 的 xq 段（同一行号；从本卡 +1 号卡起） ◀Ⓒ
  → 写本卡 inbox 的 xs | 写穿其余各卡 inbox 的 xs ◀Ⓓ
发布与等待
  等写落地 → b → 线程 0 在其余各卡置旗 F[w][本卡] = epoch
  → wave 0 轮询本卡上其余各卡 s 的 F[w][s] 到 epoch（有界等待，超时置入口错误位）→ b
收尾
  wave 0 等排序到达计数到起点 + 128（有界等待，超时置入口错误位）→ b ◀Ⓓ
  线程 0 存回 epoch
排序 WG（排在推的 WG 之后：n_sort 个排序 WG，再是 shared 行 WG，共 n 个） ◀Ⓓ
  wave 0 读各推 WG 的 epoch（本次值 = 存的 + 1）→ 轮询本卡的 R[w][s] 到本次值（lane w 一次读全部来源卡 s；有界等待，超时置入口错误位）→ b ◀Ⓓ
  → 线程 0 到达一次（第 0 个加 129 − n、其余加 1：一代共 128） ◀Ⓓ
  → [排序 WG] 照 3.1 B 的排序 WG 排序（路由用系统级读；H 切档为确定性排序、另写各块的紧凑起点）| [shared 行 WG] 照 3.1 B 写 shared 块的排序行 ◀Ⓓ</pre></details></td></tr>
</tbody>
</table>

  - grid = min(256, ⌈`M_r`/4⌉)：最多 256 个 WG，组多时各 WG 轮流取；直写变体 min(n, ⌈`M_r`/4⌉)，n 取 `TUNE` 的 `dp_entry_wgs`：16，DS DP4 的 stream 档（`M_r` ≤ 864）64；DS DP4 的 prefill 档 x 行走 SDMA，本 kernel 只推 scale 与路由（Ⓑ 加首块数 0），64 个 WG；同一份代码按 `W`（2 / 4 / 8）编译。只发首块的变体（Ⓒ）grid 同直写。排序并进（Ⓓ）= 推的 WG（同直写）+ 3.1 B 的排序 WG 与 shared 行 WG，推的 WG 编号最小、最先上 CU（DS `M_r` 16 / 128 / 256：4 + 2 + 1 / 32 + 14 + 2 / 64 + 28 + 4 个 WG）。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | DS `M_r` 1（MI308X，80 个 CU） | 1 | 1 | 4 | 一轮 |
  | DS `M_r` 8192 | 256 | 256 | 4 | 一轮（全驻留） |
  | Pro `M_r` 4096 直写（MI300X，304 个 CU） | 16 | 16 | 1 | 一轮，只占 16 个 CU |

- **数据放置**：不用 LDS；`inbox` 每行 = FP8 行 + scale + 路由 id + 路由权重；直写变体的 `inbox` 是消费者的布局：`xq` `[M, H]`、`xs` `[M]`、路由 id 与路由权重 `[M, 槽列]` 四段相接，第 `r` 卡的行写进各卡每段的 `[r·M_r, (r+1)·M_r)`；每个 WG 对每张来源卡一面 epoch 旗。
- **流水线**（epoch 旗；一个 WG 先推完自己的各组，再统一等、拷；`F[w][s]` = 第 `w` 个 WG（WG 号，不是卡号）收来源卡 `s` 的那面旗）。下图是推 → 等 → 拷的主路径（MTP DP 与 DS DP4 `M_r` 3–4）；DS DP4 过了 decode 档的默认 = 主路径 + Ⓐ 直写（同 Pro 那行，按 `W` 4 编译；`M_r` 5–15 只有它）+ Ⓓ 排序并进（16–864；256–864 并进的是 3.1 B 的确定性排序）+ Ⓒ 只发首块（401–864），各自的完整流程在上表 DS 各行下面；prefill 档（≥ 865）是 Ⓑ 先量化加首块数 0（x 行走 SDMA，3.5 E）：

```text
序言
  读本 WG 的 epoch（本次值 = 存的 + 1）与各卡 inbox、旗的地址 → 等
推：本 WG 的每一组（4 行，wave i 管第 i 行；越界行的读写都作废）
  发读 x 行 | 发读这一行的路由 id、路由权重
  → 等 x 行 → 行最大值 → scale、倒数（[极端行] 这一行逐值除法）
  → 逐段：量化 → 写本卡 xq | 写穿其余各卡的 inbox（从本卡 +1 号卡起）
  → 等路由 → 写本卡 xs、路由 id、路由权重 | 写穿其余各卡 inbox 的行尾
发布与等待
  等写落地 → b → 线程 0 在其余各卡置旗 F[w][本卡] = epoch
  → wave 0 轮询本卡上其余各卡 s 的 F[w][s] 到 epoch（有界等待，超时置入口错误位）→ b
拷：本 WG 的每一组
  发读本卡 inbox 里各卡推来的这一组行（FP8 行 + 行尾，系统级读）→ 等 → 写本卡 xq、xs、路由 id、路由权重
收尾
  线程 0 存回 epoch
```

图例（第 3 节各图通用）：`→` 必要先后；`|` 穿插、不定精确顺序；「等 X」= 用之前等异步读 X 到达（编译器按数据依赖插入的等待也写出来）。
`[条件]` = 只在条件成立时做：写在行首（缩进与开头的 `→`、`|` 之后）时管这一行余下的步骤和它缩进更深的续行，写在行中时只管紧跟的一步。
`b` = WG barrier：各 wave 先等自己的 LDS 读写完成再会合，不等全局读；`b（不等 LDS 写）` = 会合前不等本 wave 的 LDS 写，只用在持久化版的内存阶段末（3.2 D），这次写由同组下一个计算阶段的末尾显式等。
「等写落地」= 等本 wave 发出的全局读写全部完成（跨卡 / 跨 WG 发布前用；访存计数读写共用、按发出顺序完成，所以连带等掉已发出的预取读）；写穿 / 系统级读 = 绕过 cache 直达内存；「有界等待」= 轮询间短暂休眠，超时放弃并置错误位，错误位已置时只查一次（2.4）。
越过最后一个迭代的预取 / 解码 / 写入跳过；乒乓 kernel 另配阶段时间线，多角色 kernel 每个角色一张图；缓冲生命周期表（为什么一个 b 够）放在用到它的那节折叠里。

<details><summary>Ⓐ 直写 · Pro DP8 的 #7、#8、#12：推直接写进各卡 inbox 里消费者布局的四段（本卡的输出就是本卡 inbox），删掉「拷」这一段</summary>

```diff
-   → 逐段：量化 → 写本卡 xq | 写穿其余各卡的 inbox（从本卡 +1 号卡起）
-   → 等路由 → 写本卡 xs、路由 id、路由权重 | 写穿其余各卡 inbox 的行尾
+   → 逐段：量化 → 写本卡 inbox 的 xq 段 | 写穿其余各卡 inbox 的 xq 段（同一行号；从本卡 +1 号卡起）
+   → 等路由 → 写本卡 inbox 的 xs、路由 id、路由权重三段 | 写穿其余各卡 inbox 的这三段
  …
- 拷：本 WG 的每一组
-   发读本卡 inbox 里各卡推来的这一组行（FP8 行 + 行尾，系统级读）→ 等 → 写本卡 xq、xs、路由 id、路由权重
```

</details>

<details><summary>Ⓑ 先量化 · Pro DP8 与 DS DP 的 #12（TUNE 的 `dp_shared_preq` 开的档，标签 `a8w4_quant_ag_pq`）：本卡行已由主流的行量化写进 inbox 本卡槽（字节与本 kernel 量化的相同），推只读这些 FP8 行与 xs 发给其余各卡，不读 x、不量化</summary>

```diff
-   发读 x 行 | 发读这一行的路由 id、路由权重
-   → 等 x 行 → 行最大值 → scale、倒数（[极端行] 这一行逐值除法）
-   → 逐段：量化 → 写本卡 inbox 的 xq 段 | 写穿其余各卡 inbox 的 xq 段（同一行号；从本卡 +1 号卡起）
-   → 等路由 → 写本卡 inbox 的 xs、路由 id、路由权重三段 | 写穿其余各卡 inbox 的这三段
+   发读本卡 inbox 里这一行的 FP8 段（主流的行量化写的）| 发读这一行的路由 id、路由权重与 xs
+   → 逐段：等 → 写穿其余各卡 inbox 的 xq 段（同一行号；从本卡 +1 号卡起）
+   → 等路由与 xs → 写本卡 inbox 的 xs（原值）、路由 id、路由权重三段 | 写穿其余各卡 inbox 的这三段
```

</details>

<details><summary>Ⓒ 只发首块 · DS DP4 的 #8 块 64 段（`M_r` 401–864，TUNE 的 `dp_stream_ag`，标签 `a8w4_quant_ag_head`）：本卡行照常量化、整行写进本卡 inbox，其余各卡只收每行首 1 KiB（第 0 段）与 scale、路由；第 1 段起由 Gate/Up 前置的推送 WG 边算边推（3.2 B Ⓐ）</summary>

```diff
-   → 逐段：量化 → 写本卡 inbox 的 xq 段 | 写穿其余各卡 inbox 的 xq 段（同一行号；从本卡 +1 号卡起）
+   → 逐段：量化 → 写本卡 inbox 的 xq 段 | [第 0 段] 写穿其余各卡 inbox 的 xq 段（同一行号；从本卡 +1 号卡起）
```

</details>

<details><summary>Ⓓ 排序并进 · DS DP4 stream 档的 `M_r` 16–864（TUNE 的 `dp_entry_sort`，标签加 `_sort`；H 切档 256–864 并进的是确定性排序，再加 `_det`；`w2h_only` 的 DP 层 5–1120，`dp_w2h_entry_sort`）：路由先推、发 R 旗；同一次 launch 里排在后面的排序 WG 等齐各卡的 R 旗就排序（3.1 B），与 x 的量化和推送重叠；推的 WG 等排序 WG 都到达后才存回 epoch</summary>

```diff
  序言
    读本 WG 的 epoch（本次值 = 存的 + 1）与各卡 inbox、旗的地址 → 等
+   读排序到达计数（本次一代的起点）
+ 推路由：本 WG 的每一组（4 行，wave i 管第 i 行）
+   发读这一行的路由 id、路由权重 → 等 → 写穿本卡与其余各卡 inbox 的路由 id、路由权重两段
+   → 等写落地 → b → 线程 0 在每张卡（含本卡）置旗 R[w][本卡] = epoch
  推：本 WG 的每一组（4 行，wave i 管第 i 行；越界行的读写都作废）
-   发读 x 行 | 发读这一行的路由 id、路由权重
+   发读 x 行
  …
-   → 等路由 → 写本卡 inbox 的 xs、路由 id、路由权重三段 | 写穿其余各卡 inbox 的这三段
+   → 写本卡 inbox 的 xs | 写穿其余各卡 inbox 的 xs
  …
  收尾
+   wave 0 等排序到达计数到起点 + 128（有界等待，超时置入口错误位）→ b
    线程 0 存回 epoch
+ 排序 WG（排在推的 WG 之后：n_sort 个排序 WG，再是 shared 行 WG，共 n 个）
+   wave 0 读各推 WG 的 epoch（本次值 = 存的 + 1）→ 轮询本卡的 R[w][s] 到本次值（lane w 一次读全部来源卡 s；有界等待，超时置入口错误位）→ b
+   → 线程 0 到达一次（第 0 个加 129 − n、其余加 1：一代共 128）
+   → [排序 WG] 照 3.1 B 的排序 WG 排序（路由用系统级读；H 切档为确定性排序、另写各块的紧凑起点）| [shared 行 WG] 照 3.1 B 写 shared 块的排序行
```

</details>

- **关键设计**：各卡只量化自己的行、传 FP8，替代「all-gather bf16 + 各卡再量化全部 `M` 行」：字节减半、不重复量化，DP 约快 6%。Pro DP8 过了 decode 档直写：各卡直接写成消费者的布局，省掉拷这一段；只发 16 个 WG（带宽受 XGMI 限，与 256 个时相同），其余 CU 让给侧流上的本地 shared（3.6 B）。DS DP4 的 x 在 `Down_tp` 档全部走 SDMA：同窗对 CU 远端写 `M_r` 768–992 bench 0.960–0.965、背靠背 0.950–0.964、动态能量约 0.98，1024 bench 0.973、背靠背 0.979、能量 0.991（SDMA 不占 CU，每 GB 约省 0.1 J）。排序并进入口（Ⓓ）从 `M_r` 16 起：8 bench 快 1.5–1.7%，背靠背两次 1.036 / 1.066：GPU 时间约 210 µs、与主机下发约 230 µs 相当，持续窗时而落进主机受限的慢模式，同一模式内快约 1.3%，没过背靠背 ≤ 1.005 的事先门槛，不开；9–15 没测（`w2h_only` 层 5–15 也并进，1.4）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 任务细节：wave `i` 管一组的第 `i` 行；一行沿 `H` 每 1024 个值一段、每 lane 16 个；第 `r` 卡的行落在各卡的 `[r·M_r, (r+1)·M_r)`。
- 先写对方 `inbox` 再由对方拷：输出是普通张量、别的卡寻址不到（2.4）。
- 量化用正确舍入的倒数 + 1 次修正（穷举核过），不用「判不准就整个 wave 退回除法」的判定（2.3）：遇到舍入平局时一行慢几 µs。
- 不会死锁：推从不等，WG `w` 只等各卡的 WG `w`（各卡 WG 数相同）。
- 推送按卡号从本卡 +1、+2 … 依次推（模 `W`）：各卡同时从不同的链路开始。
- 入口缓冲 `W·max_local_tokens·(H + 128)` 字节超过 32 位偏移时（`H` 5120 的 4 卡：每卡 token 上限 > 102300；Pro：> 36792）不建，退回 bf16 all-gather 再像 AR 一样由前端量化，字节与融合入口相同。
- 退回时每卡 `x` 到 6 MiB 起改走 RCCL、路由仍走 aiter 的 custom 汇集：两者在 `H` 5120、`M_r` 614 实测等耗时（184 / 183 µs）。
- 8 卡层不设这个门槛，custom 接受（每卡 `x` 与路由 ≤ 16 MiB）就用；对照同样的汇集实测 3 MiB 起 RCCL 快，按此推断 Pro 退回时 `M_r` 约 220–1165 会慢（没有用例与 case）。
- 入口之后前端只排序（`a8w4_stream_sort`，3.1 B）；decode 档的混合 Gate/Up 直接读 `xq`、全部先发（3.2 A）。
- epoch 按 WG 存在设备上；旗只留最近一次的低 30 位。
- 直写（Pro DP8 的 #7、#8、#12）：消费者（排序、Gate/Up、折叠的 shared）直接读 `inbox`（hipIpc 映射、不进 L2 的内存），单卡实测与读普通显存的最快一次同耗时（MALL 兜住）；跨调用复用的论证变了，decode 档不满足、仍拷（2.4）。
- 直写的 WG 数：入口带宽受 XGMI 限，16 个 WG 不比 256 个慢。逐 kernel 模式（折叠 + 直写，入口单跑）：`M_r` 512 / 1024 / 4096 为 100.9 / 196.5 / 804.0 µs、每链路 36.7 / 37.7 / 36.8 GB/s（占可达 88% / 91% / 89%）；拷贝变体（256 个 WG）同次 104.6 / 203.9 / 902.2 µs、35.4 / 36.3 / 32.8 GB/s（85% / 87% / 79%）。256 个 WG 直写时入口的远端写占满各 CU，侧流 kernel 落在同一批 CU 上爬（`M_r` 4096：侧流清 `loc` 末列 348 µs、`x` 行量化 755 µs），本地 shared 只换来 3%；16 个 WG 时侧流在入口结束前算完（3.6 B）。
- 拷贝变体的 8 卡版 256 个寄存器（每 SIMD 2 个 wave），直写没有拷的循环，136 个（3 个）。
- DS DP4 的 stream 档直写用 64 个 WG：这一档没有侧流 shared，首块变体与块 32 段的整行入口也不全受 XGMI 限（不发行也要 32 µs，下一条），限它的是本卡行的量化。同窗对 16 个 WG（3 份）：入口 `M_r` 401 / 512 / 704 为 26.8 → 19.8 / 30.2 → 22.6 / 38.9 → 28.2 µs，整层 `M_r` 128 / 256 / 401 / 512 / 704 bench 0.997 / 0.994 / 0.992 / 0.991 / 0.992、背靠背 0.998 / 0.996 / 0.988 / 0.993 / 0.995、能量 0.996 / 0.993 / 0.982 / 0.995 / 0.995；128 个 WG 与 64 个相同；`M_r` ≤ 64 时 ⌈`M_r`/4⌉ ≤ 16，不变。
- 排序并进（Ⓓ）：stream 档的排序（3.1 B）单独一次 launch 时串在入口之后，`M_r` 8 / 32 / 128 / 512 为 6.8 / 7.1 / 7.0 / 10.4 µs（占整次调用 3.1 / 1.6 / 1.3 / 1.2%）；并进入口后排序 WG 只等路由（每行 56 B，先推），与 x 的量化和推送重叠。同窗 4 轮对单独 launch 的排序（两边都是 64 个入口 WG；另在关掉 NUMA 绑定后复测一次）：`M_r` 16–512 bench 0.977–0.994、背靠背 0.976–0.990、能量 0.976–0.995，512 为 0.977–0.988 / 0.976–0.979 / 0.976–0.979；层输出逐位不变。`M_r` 8 不开：它的 GPU 时间约 210 µs 与主机下发约 230 µs 相当，背靠背持续窗时快时慢（每窗 0.225 或 0.25–0.33 ms），两次测量 1.036 / 1.066，同一模式内 Ⓓ 快约 1.3%，判不出 0.5%；`M_r` 9–15 没测，不开。H 切档（`M_r` 256–864，3.5 E2）并进的是它自己的确定性排序（带紧凑起点，标签加 `_det`）：排序结果与单独 launch 的逐位相同，层输出逐位不变（256 改走 H 切，与单独排序的 H 切逐位相同）。同窗 4 轮对排序单独 launch（256 对当时的 TP 路径，它的排序已并进入口）：`M_r` 256 / 257 / 320 / 400 / 401 / 512 / 704 bench 0.957 / 0.988 / 0.986 / 0.986 / 0.985 / 0.988 / 0.997，背靠背 0.978 / 0.982 / 0.972 / 0.973 / 0.988 / 0.987 / 0.992，能量 0.987 / 0.988 / 0.991 / 0.992 / 0.997 / 0.996 / 0.992；255、705 不变。256 用单独排序的 H 切只到 bench 0.973、背靠背 1.003。协议的要点在 2.4：排序 WG 读各推 WG 的 epoch，推的 WG 等排序 WG 到达满一代才存回。一代 = 128（`AG_SORT_GEN`）：到达计数每次调用正好加 128（第 0 个排序 WG 加 129 − n、其余各加 1），所以排序 WG 与 shared 行 WG 合计 n < 128（层里断言），推的 WG 在发 R 旗之前读到的计数就是本代起点；推的 WG 至多 64 个（`AG_SORT_NWG`）。为什么取 128 依据未记录。编译：ENTRY 版 104 个 VGPR，15 个 SGPR 溢出到 VGPR 的 lane（无 scratch，只在序言与各段入口）；带确定性排序的 107 个 VGPR、LDS 15.8 KiB，SGPR 溢出到 VGPR lane 的读写 162 条（单独 launch 的确定性排序本来就有 184 条，在排序的逐 lane 排名循环里）；`dp_entry_sort` 关时入口与排序的 ISA 与不带 Ⓓ 时逐字相同。
- 只发首块（Ⓒ）：入口只比完全不发行多 0.4–1.5 µs（逐 kernel 同次，DS `M_r` 512 / 704：整行 72 / 96 µs、首块 33 / 43 µs、不发行 32 / 42 µs）：首段在等各卡路由的那段时间里传完；首 2、3 段整层反而慢（3.2 B 折叠）。
- 评估过没做：Gate/Up 先算只含本卡 token 的排序块、把入口藏到计算下面（DP 约 +0.3%，要多读一遍权重）；把入口并进 decode 的第一个 kernel（估计 ≤ 1%）。

</details>

#### B. 排序与量化

- **用在哪**：stream 与 prefill 档（#4–#12）的 ①，标签 `a8w4_stream_prep`；DP 的 `x` 已在入口量化，同一个 kernel 只发排序 WG，标签 `a8w4_stream_sort`（DS DP4 stream 档的 `M_r` 16–864 不单独发，256–864 的确定性排序也一样（`w2h_only` 的 DP 层 5–1120）：排序 WG 与 shared 行 WG 排在入口的推送 WG 之后、同一次 launch，先等齐各卡的路由，3.1 A Ⓓ）；Pro DP8 与 DS DP 的 #12 shared 本地化（3.6 B），排序不写 `loc` 的末槽列（由侧流写）；shared 并进 routed 时（3.6 C），多几个 WG 把 shared 列写成排在最前的 ⌈M/BM⌉ 个 expert `E` 的块（routed 的排序行整体后移）。DS DP4 的 H 切档（#12，`M_r` ≥ 1409）用确定性排序（每个 expert 内按 (token, 槽) 排，各卡排序行号相同），拆两次 launch：`a8w4_stream_sort_det_count` 先由各排序 WG 数自己那几段路由的每 expert 计数，`a8w4_stream_sort_det` 再取这些计数求总数与前缀后落位。DS DP4 stream 档的 H 切（`M_r` 256–864，[3.5 E2](#e2-stream-档的-h-切)）也用确定性排序（一次排序，带 shared 块，并进入口，3.1 A Ⓓ），并多写每块的紧凑起点 `cs`（块的有效行在全部有效行里的起点：落地槽只放有效行）。
- **输入 → 输出**：路由 `[M, 槽列]`、`x` bf16 `[M, H]` → 排序表、`loc` `[M, 槽列]`、`xq` FP8 `[M, H]`、`xs` f32 `[M]`；Qwen 另把 `out` 清零。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>Qwen</td><td>#4、#5、#9、#11</td><td>6（寄存器，也受 LDS）</td><td>75–76 → 6</td><td>9.8 KiB</td><td>排序 WG：一段或连续几段路由（每段 256 条）；量化 WG：4 行 × <code>H</code> 列</td><td>4</td><td>1 → 6</td><td>排序 WG 不按输出切；量化 WG 4×1</td><td>排序 WG：每线程一条路由；量化 WG：一行 <code>x</code></td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen 流式（#4、#5、#9） · 主路径 + Ⓐ 清零 out</summary><pre>排序 WG
序言
  发读本 WG 第一段的路由 id、路由权重（落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id
计数：每轮 4096 条，扫全部路由
  发读下一轮的 id
  | 等本轮 → 逐条 LDS 原子加 cnt[e]；[本轮有排在本 WG 之前的路由] 同时加 bef[e]
前缀和（各轮都数完）
  b → 每线程取自己几个 expert 的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
落位：本 WG 的每一段
  发读下一段的 id、权重
  | 等本段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽为 −1）
收尾
  第 e % n 个排序 WG 写 expert e 的块号与填充行（token = M、权重 0）；WG 0 写总行数与 M
量化 WG（其余 WG，每个 wave 一行）
  发读整行 x → 等 → 行最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq | 这一行的 out 写 0 ◀Ⓐ
  → lane 0 写 xs</pre></details><details><summary>完整流程 · Qwen prefill（#11） · 主路径</summary><pre>排序 WG
序言
  发读本 WG 第一段的路由 id、路由权重（落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id
计数：每轮 4096 条，扫全部路由
  发读下一轮的 id
  | 等本轮 → 逐条 LDS 原子加 cnt[e]；[本轮有排在本 WG 之前的路由] 同时加 bef[e]
前缀和（各轮都数完）
  b → 每线程取自己几个 expert 的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
落位：本 WG 的每一段
  发读下一段的 id、权重
  | 等本段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽为 −1）
收尾
  第 e % n 个排序 WG 写 expert e 的块号与填充行（token = M、权重 0）；WG 0 写总行数与 M
量化 WG（其余 WG，每个 wave 一行）
  发读整行 x → 等 → 行最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq
  → lane 0 写 xs</pre></details></td></tr>
<tr><td>DS / MTP</td><td>#6、#10、#11；DP 的 #7、#8、#12 只发排序 WG</td><td>4（寄存器）</td><td>118 → 4</td><td>3.8–6.8 KiB</td><td>同上</td><td>4</td><td>1 → 4</td><td>同上</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS / MTP AR（#6、#10、#11） · 主路径</summary><pre>排序 WG
序言
  发读本 WG 第一段的路由 id、路由权重（落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id
计数：每轮 4096 条，扫全部路由
  发读下一轮的 id
  | 等本轮 → 逐条 LDS 原子加 cnt[e]；[本轮有排在本 WG 之前的路由] 同时加 bef[e]
前缀和（各轮都数完）
  b → 每线程取自己几个 expert 的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
落位：本 WG 的每一段
  发读下一段的 id、权重
  | 等本段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽为 −1）
收尾
  第 e % n 个排序 WG 写 expert e 的块号与填充行（token = M、权重 0）；WG 0 写总行数与 M
量化 WG（其余 WG，每个 wave 一行）
  发读整行 x → 等 → 行最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq
  → lane 0 写 xs</pre></details><details><summary>完整流程 · DS / MTP DP（#7、#8；MTP 的 #12） · 主路径 + Ⓑ 只排序</summary><pre>排序 WG
序言
  发读本 WG 第一段的路由 id、路由权重（落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id
计数：每轮 4096 条，扫全部路由
  发读下一轮的 id
  | 等本轮 → 逐条 LDS 原子加 cnt[e]；[本轮有排在本 WG 之前的路由] 同时加 bef[e]
前缀和（各轮都数完）
  b → 每线程取自己几个 expert 的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
落位：本 WG 的每一段
  发读下一段的 id、权重
  | 等本段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽为 −1）
收尾
  第 e % n 个排序 WG 写 expert e 的块号与填充行（token = M、权重 0）；WG 0 写总行数与 M</pre></details><details><summary>完整流程 · DS DP（#12 的 M_r 865–1408，shared 本地化） · 主路径 + Ⓑ 只排序 + Ⓒ 末槽列留给侧流</summary><pre>排序 WG
序言
  发读本 WG 第一段的路由 id、路由权重（落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id
计数：每轮 4096 条，扫全部路由
  发读下一轮的 id
  | 等本轮 → 逐条 LDS 原子加 cnt[e]；[本轮有排在本 WG 之前的路由] 同时加 bef[e]
前缀和（各轮都数完）
  b → 每线程取自己几个 expert 的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
落位：本 WG 的每一段
  发读下一段的 id、权重
  | 等本段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽为 −1；末槽列不写） ◀Ⓒ
收尾
  第 e % n 个排序 WG 写 expert e 的块号与填充行（token = M、权重 0）；WG 0 写总行数与 M</pre></details></td></tr>
<tr><td>Pro</td><td>#6、#10、#11；DP8 的 #7、#8 只发排序 WG</td><td>3（寄存器）</td><td>158 → 3</td><td>6.8 KiB</td><td>同上</td><td>4</td><td>1 → 3</td><td>同上</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro AR（#6、#10、#11） · 主路径</summary><pre>排序 WG
序言
  发读本 WG 第一段的路由 id、路由权重（落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id
计数：每轮 4096 条，扫全部路由
  发读下一轮的 id
  | 等本轮 → 逐条 LDS 原子加 cnt[e]；[本轮有排在本 WG 之前的路由] 同时加 bef[e]
前缀和（各轮都数完）
  b → 每线程取自己几个 expert 的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
落位：本 WG 的每一段
  发读下一段的 id、权重
  | 等本段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽为 −1）
收尾
  第 e % n 个排序 WG 写 expert e 的块号与填充行（token = M、权重 0）；WG 0 写总行数与 M
量化 WG（其余 WG，每个 wave 一行）
  发读整行 x → 等 → 行最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq
  → lane 0 写 xs</pre></details><details><summary>完整流程 · Pro DP8（#7、#8） · 主路径 + Ⓑ 只排序</summary><pre>排序 WG
序言
  发读本 WG 第一段的路由 id、路由权重（落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id
计数：每轮 4096 条，扫全部路由
  发读下一轮的 id
  | 等本轮 → 逐条 LDS 原子加 cnt[e]；[本轮有排在本 WG 之前的路由] 同时加 bef[e]
前缀和（各轮都数完）
  b → 每线程取自己几个 expert 的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
落位：本 WG 的每一段
  发读下一段的 id、权重
  | 等本段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽为 −1）
收尾
  第 e % n 个排序 WG 写 expert e 的块号与填充行（token = M、权重 0）；WG 0 写总行数与 M</pre></details></td></tr>
<tr><td>Pro DP8，shared 本地化</td><td>#12（只发排序 WG）</td><td>3（寄存器）</td><td>158 → 3</td><td>6.8 KiB</td><td>同上</td><td>4</td><td>1 → 3</td><td>同上</td><td>同上，<code>loc</code> 末槽列不写</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro DP8（#12） · 主路径 + Ⓑ 只排序 + Ⓒ 末槽列留给侧流</summary><pre>排序 WG
序言
  发读本 WG 第一段的路由 id、路由权重（落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id
计数：每轮 4096 条，扫全部路由
  发读下一轮的 id
  | 等本轮 → 逐条 LDS 原子加 cnt[e]；[本轮有排在本 WG 之前的路由] 同时加 bef[e]
前缀和（各轮都数完）
  b → 每线程取自己几个 expert 的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
落位：本 WG 的每一段
  发读下一段的 id、权重
  | 等本段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽为 −1；末槽列不写） ◀Ⓒ
收尾
  第 e % n 个排序 WG 写 expert e 的块号与填充行（token = M、权重 0）；WG 0 写总行数与 M</pre></details></td></tr>
<tr><td>DS DP4 H 切的确定性排序（<code>a8w4_stream_sort_det_count</code> → <code>a8w4_stream_sort_det</code>）</td><td>#12 的 DS DP4 <code>M_r</code> ≥ 1409（只发排序 WG，两次 launch）</td><td>计数 4（LDS）/ 排序 3（寄存器）</td><td>13 → 8 / 133 → 3</td><td>15.8 KiB</td><td>同上</td><td>4</td><td>1 → 4 / 1 → 3</td><td>同上</td><td>同上，<code>loc</code> 末槽列不写</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS DP4（#12 H 切） · 主路径 + Ⓑ 只排序 + Ⓒ 末槽列留给侧流 + Ⓓ 确定性落位 + Ⓔ 计数单独一次 launch</summary><pre>排序 WG
序言
  发读本 WG 第一段的路由 id、路由权重（落位时用）| cnt、bef 两张表清零（LDS）
  → b ◀Ⓔ
计数：读计数 launch 写下的各排序 WG 的每 expert 计数 → cnt[e] = 全部之和、bef[e] = 编号更小的 WG 之和，写 LDS ◀Ⓔ
前缀和 ◀Ⓔ
  b → 每线程取自己几个 expert 的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
落位：本 WG 的每一段（段内按路由号 = token × 槽列数 + 槽的顺序，每线程一条） ◀Ⓓ
  发读下一段的 id、权重
  | 等本段 → 各 wave 把本 wave 的路由按 expert 计数进 LDS → b → pos = cur[e] + 前面各 wave 的同 expert 条数 + 本 wave 里 lane 号更小的同 expert 条数（逐 lane 比 64 次）→ 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽为 −1；末槽列不写） ◀ⒸⒹ
  → b → 本段里每个 expert 的最后一条把 cur[e] 推到 pos + 1，各 wave 的计数清零 → b ◀Ⓓ
收尾
  第 e % n 个排序 WG 写 expert e 的块号与填充行（token = M、权重 0）；WG 0 写总行数与 M</pre></details></td></tr>
</tbody>
</table>

  - grid = n + ⌈`M`/4⌉（DP 只有 n）：前 n 个 WG 排序，其余量化；段数按路由张量的全部列算（含 shared 的末列），≤ 64 段时每段一个 WG，更多时每个 WG 管 ⌈段数/64⌉ 段、n = ⌈段数 / 每 WG 段数⌉。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M512（22 段；MI308X，80 个 CU） | 22 + 128 | 150 | 6 | 一轮 |
  | Qwen TP2 M4096（176 段，每 WG 3 段） | 59 + 1024 | 1083 | 6 | 约 2.3 轮 |
  | Pro TP8 M4096（7 列共 112 段，每 WG 2 段；MI300X，304 个 CU） | 56 + 1024 | 1080 | 3 | 约 1.2 轮 |
  | Pro DP8 `M_r` 512（只排序） | 56 | 56 | 3 | 一轮 |

  - 排序、量化 `x`、清零三件事合在一次 launch 里（H 切档的确定性排序例外：计数单独一次 launch）。
- **数据放置**：排序 WG 在 LDS 放每个 expert 的计数与游标；量化 WG 整行在寄存器里。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；WG 之间零通信；排序 WG 各管连续几段，每段 256 条路由、每线程一条）：

```text
排序 WG
序言
  发读本 WG 第一段的路由 id、路由权重（落位时用）| cnt、bef 两张表清零（LDS）
  → b → 发读第 0 轮 4096 条路由 id
计数：每轮 4096 条，扫全部路由
  发读下一轮的 id
  | 等本轮 → 逐条 LDS 原子加 cnt[e]；[本轮有排在本 WG 之前的路由] 同时加 bef[e]
前缀和（各轮都数完）
  b → 每线程取自己几个 expert 的 cnt、补齐到 BM → wave 内前缀和 → 各 wave 的合计写 LDS
  → b → 读 4 个合计 → 各 expert 的首行；cur[e] = 首行 + bef[e] 写 LDS → b
落位：本 WG 的每一段
  发读下一段的 id、权重
  | 等本段 → cur[e] 原子加得 pos → 写排序行 pos（token、槽号与路由权重），写 loc（屏蔽为 −1）
收尾
  第 e % n 个排序 WG 写 expert e 的块号与填充行（token = M、权重 0）；WG 0 写总行数与 M
量化 WG（其余 WG，每个 wave 一行）
  发读整行 x → 等 → 行最大值 → scale
  → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq
  → lane 0 写 xs
```

记号：`→` 必要先后；`|` 穿插、不定精确顺序；「等 X」= 用之前等 X 到达；`b` = WG barrier；`[条件]` 写在行首管这一行余下的步骤，写在行中只管紧跟的一步（全套图例见 [3.1 A](#a-dp-入口)）。

<details><summary>Ⓐ 清零 out · Qwen 流式的 #4、#5、#9：量化 WG 写 xq 时把 out 的这一行写 0（这几条路径的 Down 原子加进 out）</summary>

```diff
-   → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq
+   → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq | 这一行的 out 写 0
```

</details>

<details><summary>Ⓑ 只排序 · DP 的 #7、#8、#12（标签 a8w4_stream_sort）：x 已在入口量化，不发量化 WG，删掉末段</summary>

```diff
- 量化 WG（其余 WG，每个 wave 一行）
-   发读整行 x → 等 → 行最大值 → scale
-   → 量化（倒数 + 1 次修正；[极端行] 这一行逐值除法）→ 写 xq
-   → lane 0 写 xs
```

</details>

<details><summary>Ⓒ 末槽列留给侧流 · Pro DP8 与 DS DP 的 #12（shared 本地化，3.6 B）：落位时 loc 的末槽列不写，由侧流写</summary>

```diff
~ 「写 loc（屏蔽为 −1）」→「写 loc（屏蔽为 −1；末槽列不写）」
```

</details>

<details><summary>Ⓓ 确定性落位 · DS DP4 的两种 H 切（#12 的 <code>M_r</code> ≥ 1409；#8 的 256–864 在入口的同一次 launch 里，3.1 A Ⓓ）：不用原子抢游标，pos = 本 expert 的首行 + 编号更小的排序 WG、本 WG 前面各段、本段前面各 wave、本 wave 里 lane 号更小的同 expert 路由数，只由路由决定、与 WG 的先后无关，所以各卡的排序行号相同、每个 expert 内按 (token, 槽) 排</summary>

```diff
    | 等本段 → cur[e] 原子加得 pos → …
+   → b → 本段里每个 expert 的最后一条把 cur[e] 推到 pos + 1，各 wave 的计数清零 → b
~ 「落位：本 WG 的每一段」→「落位：本 WG 的每一段（段内按路由号 = token × 槽列数 + 槽的顺序，每线程一条）」
~ 「| 等本段 → cur[e] 原子加得 pos → 」→「| 等本段 → 各 wave 把本 wave 的路由按 expert 计数进 LDS → b → pos = cur[e] + 前面各 wave 的同 expert 条数 + 本 wave 里 lane 号更小的同 expert 条数（逐 lane 比 64 次）→ 」
```

</details>

<details><summary>Ⓔ 计数单独一次 launch · DS DP4 的 #12 H 切：先发 a8w4_stream_sort_det_count（各排序 WG 只数自己那几段路由，写出每 expert 计数），排序 kernel 读这些计数求总数与「编号更小的 WG 之和」，不再各自扫全部路由（层内 4096 / 8192 的排序 55 / 219 → 27 / 153 µs，3.5 E 折叠）</summary>

```diff
-   → b → 发读第 0 轮 4096 条路由 id
- 计数：每轮 4096 条，扫全部路由
-   发读下一轮的 id
-   | 等本轮 → 逐条 LDS 原子加 cnt[e]；[本轮有排在本 WG 之前的路由] 同时加 bef[e]
+   → b
+ 计数：读计数 launch 写下的各排序 WG 的每 expert 计数 → cnt[e] = 全部之和、bef[e] = 编号更小的 WG 之和，写 LDS
~ 「前缀和（各轮都数完）」→「前缀和」
```

</details>

- **关键设计**：每个排序 WG 自己把全部路由数一遍，就知道各 expert 从第几行开始、自己从第几行写起，省掉全局前缀和与 WG 间等待：比 aiter 排序 + 单独行量化快 1.6–2.5 倍（M4096，单卡测量）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

**排序 WG 的算法**（每个 WG 管一段或连续几段路由）：

1. 计数：每条路由给 `cnt[e]` 加 1，排在本 WG 这段之前的再给 `bef[e]` 加 1。
2. 前缀和：`cnt[e]` 向上取整到 `BM` 求前缀和，得 expert `e` 的首行 `first[e]`；游标 `cur[e] = first[e] + bef[e]`。
3. 落位：`pos = cur[e]++`（LDS 原子加），写排序行 `pos`（token 号 | 槽号 << 24、路由权重）与 `loc`。
4. 收尾：expert `e` 的填充行与块号由第 `e % n` 个排序 WG 写；第一个 WG 写总行数。

LDS 里是每个 expert 三张表 `cnt` / `bef` / `cur` 与前缀和用的各 wave 合计，大小随 `E`。
每张表后各留每 lane 一个哑槽：屏蔽的路由靠选地址计进哑槽，不用分支。

**为什么这样排**：
- 不用全局前缀和：全局前缀和要么多一次 launch，要么 WG 之间互等；自己数一遍全部路由只多读 id（每条 4 B）。
- 代价：总读量 = 排序 WG 数 × `M·TOPK`。排序 WG 不封顶时 WG 数随路由数增长、排序随路由数平方增长，大 M 只能另走 aiter 排序 + 行量化；封顶后排序随路由数线性增长，prefill 也用它（单卡任务的提交信息）。
- 收益（单卡任务的提交信息）：比 aiter 排序 + 单独行量化快 1.6–2.5 倍（M4096：Qwen TP2 36 → 21.8 µs、DS 47.5 → 22.4 µs）；路由 36 万时排序段约 100 µs。「省前缀和」与「合并量化 launch」两部分没有分开测。
- 每段 256 条 = 每个线程放一条；每轮 4096 条 = 每个线程 4 次 16 B 读、每次 4 个 id。
- 取值的实测（Qwen TP2 M8192–32768，在前端的一个原型上测，mf 实验记录）：封顶降到 16 / 32 / 48 更慢或持平；每轮改成 8192 / 16384 时含量化的前端慢 8–60%（寄存器涨了，拖慢同一 launch 里的量化 WG）。封顶往上（如 128）没有记录。
- 单卡测量：只排序约 5–8 µs + 每条路由 0.25 ns，整体约等于 max(排序, 量化) 再加部分交叠；大 M 时前端仍比只量化 `x` 慢 15–20%（排序 WG 运行时的干扰，不是占用；前端只占整次调用的 ≤ 2%）。

**给后续 kernel 的约定**：排序行记路由的 token 号、槽号与路由权重，排序块记 expert id，另记总行数；填充行的 token 号是越界的 `M`、权重为 0；`loc` 记每条路由的排序行号（屏蔽为 −1）；`mid` / `mq` 始终按 `(token, 槽)` 存，与排序无关。细节：
- 填充行：全是填充行的部分整个跳过（stream 与 prefill 的 Gate/Up 按 16 行子块，prefill Down 按半个排序块；DS DP4 的 `Down_tp` 档另按 1/4 块（`TUNE` 的 `dp_down_q16`、`compile_a8w4_gemm2(Q16)`：有效行 ≤ 16 的块只算 16 行，C 写回改 8 B 一片；L19 同窗 `M_r` 1024 / 2048 背靠背 0.995 / 0.994、能量 0.996 / 0.996，512 持平））；其余填充行照算，但越界的读返回 0、越界的写被丢弃，不产生任何结果。
- `mid` / `mq`：Gate/Up 按排序行记的 `(token, 槽)` 写回，行量化逐行做，Down 再按排序行取回。
- Down 的结果两种去向：按排序行写进 `routes`（之后按 token 求和时靠 `loc` 找行），或直接原子加进 `out`（3.4 C）。
- `loc` 由前端在排序时写；prefill Down 再写一遍同样的值，现在是多余的（3.4 D）。折叠 shared 的输出放在 `routes` 末尾的 `M` 行，`loc` 的末槽列指向它（3.6）；折叠时末槽列不参与排序。Pro DP8 的 #12 本地化时 `routes` 末尾只有本卡的 `M_r` 行，`loc` 末槽列由侧流写（本卡 token 指向它、其余 −1），排序不碰这一列，两条流写同一行的不同字。

**要点**：同一 expert 内的行序不确定（原子加抢游标；H 切档的确定性排序除外），不影响结果（1.4）。

</details>

### 3.2 Gate/Up

#### A. decode

- **用在哪**：decode 档（#1–#3）的 ②，标签 `a8w4_gateup_decode`；Pro DP8 的 decode 档、DS DP4 `M_r` ≤ 2 把 DP 入口并进来（AG 变体，TUNE 的 `dp_decode_ag`），标签 `a8w4_gateup_decode_ag`；DS TP4 M 2–6 是[整层单 kernel](#整层单-kernel) `a8w4_decode_fused_ar` 的 Gate/Up 任务（TUNE 的 `decode_fused`）；DS TP4 `w2h_only` 层的 M 1–16（CUDA graph 捕获里 1–9）是[读 w2h 的整层单 kernel](#读-w2h-的整层单-kernel) `a8w4_decode_fused_h_ar` 的 Gate/Up 任务（TUNE 的 `decode_w2h`，Ⓦ），DS DP4 `w2h_only` 层的 `M_r` 1–4 是它的 DP 版 `a8w4_decode_fused_h_ag_rs` 的（另带 Ⓐ 的入口并进，旗与计数按来源行，那一节的「DP 版」）。
- **输入 → 输出**：`x` bf16（DP：已量化的 `xq`、`xs`；AG：本卡的 `x` bf16 行与路由，读各卡推进本卡 `inbox` 的 FP8 行）与路由 → f32 `mid` `[M, 槽列, I]`，屏蔽的路由那一行为 0（AG 另把全部 `M` 行的路由抄给 Down）。
- **任务划分**：

  | 变体 | 用在哪 | 每 CU 几个 WG（受什么限） | 寄存器 → 每 SIMD 最多几个 wave | LDS / WG | WG tile | wave 数 | wave / SIMD（每个 WG → 满载） | 排布 | 每个 wave 管什么 |
  |---|---|---|---|---|---|---|---|---|---|
  | 1 块 | #1：Qwen | 6（寄存器） | 76–78 → 6 | 3.1 KiB | 1 条路由 × 16 个通道（gate、up 各 16 个），走完整个 K | 4 | 1 → 6 | 1×1（不按输出切，收尾经 LDS 把 K 两半相加、配对 gate 与 up） | wave 0 / 1：16 个通道的 gate / up 在 K 前半的部分和；wave 2 / 3：K 后半 |
  | 2 块（成对，`B` = 2） | 同上，⌈块数 / CU 数⌉ 为偶数时 | 3（寄存器） | 同上 | 3.6 KiB | 1 条路由 × 32 个通道 | 8 | 2 → 6 | 1×2（每个 16 通道块 4 个 wave，同上） | 同上 |
  | 混合版 / 混合版 DP | #2、#3：MTP（DP 版 `x` 已量化） | 4 / 3（寄存器） | 102 → 4 / 142 → 3（DP 版的数是 DS 8 B 布局时的） | 5.6 KiB | 1 条路由 × 16 个通道；shared 每 16 个通道拆给 2 个 WG | 4 | 1 → 4 / 3 | 同 1 块 | routed 同 1 块；shared：8 个通道在 K 四分之一上的部分和 |
  | 混合版（16 B 布局）AR / DP | #2、#3：Pro TP8 M ≤ 22 / DP8 `M_r` ≤ 2；DS TP4 M ≤ 16（CUDA graph 捕获里 ≤ 9，1.4）/ DP4 `M_r` 3–4 | 5 / 3（寄存器） | 96 → 5 / 158 → 3（Pro；DS 依据未记录） | 7.6 KiB（Pro） | 同上 | 4 | 1 → 5 / 3 | 1×1（不按输出切，收尾经 LDS 把 4 个四分之一相加） | routed：16 个通道在 K 四分之一上的 gate 与 up（两条累加链）；shared 同上 |
  | 混合版 + 入口（AG） | #3：Pro DP8 / DS DP4 `M_r` ≤ 2（都是 16 B） | 3（寄存器） | 158 / 144（DS 8 B 布局时）→ 3 | 7.6 / 5.6 KiB | 同上 | 4 | 1 → 3 | 同上 | 同 DP 版；x 维 < `W`、y 0 的 WG 先把本卡各行推给一张卡（wave `i` 管第 `i` 行） |

  - grid = (`I`/(16·`B`), `M`·槽列数)：x 维 = 16 通道块（成对时 32），y 维 = 每个 token 的各槽列；带 shared 的层每个 token 再加 1 行（shared 拆成两半）。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M1 / M2（MI308X，80 个 CU；M2 成对） | (20, 11) / (10, 22) | 220 / 220 | 2.75 | 一轮 |
  | DS M1（MI308X） | (36, 8) | 288 | 3.6 | 一轮 |
  | Pro TP8 M1 / M22（MI300X，304 个 CU） | (24, 8) / (24, 176) | 192 / 4224 | 0.6 / 13.9 | 一轮 / 约 2.8 轮 |
  | Pro DP8 `M_r` 1 / 2（`M` 8 / 16） | (24, 64) / (24, 128) | 1536 / 3072 | 5.1 / 10.1 | 约 1.7 / 3.4 轮 |

  - 混合版（DS / MTP / Pro）把 shared 当末槽列一起算。
  - AG：y 维按「本卡的 token 在前」轮转（token = (y / 槽列数 + 本卡 · `M_r`) mod `M`），本卡的行最先到；输出仍按 token 写，与轮转无关。
  - `B` 一般为 1。decode 没有前端，每个 WG 都要自己读整行 `x` 并量化；`B = 2`（8 个 wave、32 个通道）时这份量化与 WG 开销减半。代价是负载可能不均：总块数 `T = M·TOPK·(I/16)` 摊到 80 个 CU，最忙的 CU 分到 ⌈`T`/80⌉ 块，偶数时成对不变、奇数时多 1 块，所以只在偶数时成对（Qwen TP2 M2 的 `T` = 440 成对，M1 的 `T` = 220 不成对）；混合版保持 `B = 1`。
- **数据放置**：`x` 行量化后放 LDS 给各 wave 共用（DP 直接搬 `xq`，AG 搬从 `inbox` 读到的 FP8 行）；routed 权重块成对直读寄存器、不经 LDS（每份权重只服务一条路由，没有复用，经 LDS 只多一次搬运），每 wave 先发 6 对、用掉一对补发一对（DP 版 `x` 已量化，全部先发）；shared 的 FP8 权重直接当 MFMA 操作数。Pro 的权重读（routed、shared 与指数差字）按非临时策略发：单卡 Gate/Up M1 / 2 / 4 是常规读的 0.65 / 0.62 / 0.58×。
  - Pro、DS 读 16 B 布局（2.1）：每个 128-K 块两条 16 B（同通道块的 gate 行、up 行各一条，一行的一个 32-K 组），两条累加链共用一份激活；在途 6 条（AR 量化 `x` 之前先发 4 条、之后补 2 条；DP 全部先发：Pro 28 条、DS 20 条）；指数差字每 4 个 128-K 块一个，在它覆盖的第一块的权重之前发。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；各 wave 同步走）：

```text
序言
  WG 的前 12 个线程各写一张小表进 LDS（d = 0–11 一套，全 WG 共用）
  发读 x 行（bf16；DP：已量化的 xq 行与 xs）
  | 读这条路由的 expert id（shared：末槽列 id 与首个 routed id）
  → 等 id → 发读前 6 对权重（DP 版全部）：每 2 对先发 1 个指数差字，再发这 2 对（块成对）
     [16 B 布局（Pro、DS）] 先发本 wave 头两个指数差字（gate、up 各两个）再发前 4 条（DP：全部，Pro 28 条、DS 20 条；每 4 块前补 1 个字）
  → [路由没被屏蔽] 发读本块 gate、up 的通道因子
  DP：等 xq → 写进 LDS → b
  否则：等 x → 本 wave 的 |x| 最大值写 LDS → b → 读各 wave 的最大值 → scale
        → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b
  [16 B 布局的 AR] 补发 2 条（在途 6 条）
稳态：每对 p（相邻两个 64-K 步）
  [p ≥ 1] 补发第 p+5 对（偶数对先发它的指数差字）
  → 从 LDS 读这对的激活（按 K 组广播）→ 等 W(p) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条，见 2.2）
  [shared 槽列] 每步一个 64-K 块：补发 → 读激活 → 2 条 MFMA（FP8 权重不解码）
稳态（16 B 布局的 routed 槽列）：本 wave 的 K 四分之一里每个 128-K 块 i
  [i ≥ 1] 补发第 i+2 块的 gate、up（块 4q 的读之前先发两个 key 的指数差字 q+1）
  → [i 是 4 的倍数] 两个 key 各用一条字节置换把字 q、q+1 拼成从本 wave 第一块对齐的字
  → 从 LDS 读激活两次 16 B（K 段 g 取 32g..32g+31，广播）→ 等 W(i) → gate、up 各查一次小表、各解 4 个字
  → 8 条 MFMA（gate、up 两条链交替）
收尾
  各 wave 把第 0 行列 0–7、第 8 行列 8–15（见 2.2）写进 LDS → b
  → 线程 < 16·B：列 n 与 n+8 相加（见 2.2）；gate = wave 0 + wave 2、up = wave 1 + wave 3
     → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid
  [16 B 布局的 routed] 各 wave 把 gate、up 两条链的第 0 行写进 LDS → b
     → 线程 < 16：4 个四分之一各自相加，同样收尾
  [shared] 线程 < 8：4 个 wave 的四分之一相加，同样收尾
  [Qwen TP4] 最后一个实通道块的 WG 把补零通道写 0
```

记号：`→` 必要先后；`|` 穿插；「等 X」= 用前等读到达；`b` = WG barrier；`W(p)` / `W(i)` = 第 `p` 对 / 第 `i` 块的权重读；`[条件]` = 只在条件成立时做。

图中「第 0 行」「列 n」指 MFMA 的行、列（1.2）：A 是广播到 16 行的激活，有用的只有第 0 / 8 行（各管 K 组 {0, 2} / {1, 3}），列是通道，列 `n` 与 `n+8` 是同一通道在两组 K 上的部分和。「2 行 × 2 条」的「行」是权重行：每个 lane 读两行权重（两条累加链），各 2 条 MFMA。16 B 布局不成对（2.2）：激活仍广播到 16 行，第 0 行的列 `n` 就是通道 `n`。

<table>
<thead><tr><th>变体</th><th>用在哪</th></tr></thead>
<tbody>
<tr><td>1 块 / 2 块 / 混合版 / 混合版 DP / 16 B 布局</td><td>#1–#3（入口并进之外）</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · 1 块 / 2 块 / 混合版 / 混合版 DP / 16 B 布局 · 主路径</summary><pre>序言
  WG 的前 12 个线程各写一张小表进 LDS（d = 0–11 一套，全 WG 共用）
  发读 x 行（bf16；DP：已量化的 xq 行与 xs）
  | 读这条路由的 expert id（shared：末槽列 id 与首个 routed id）
  → 等 id → 发读前 6 对权重（DP 版全部）：每 2 对先发 1 个指数差字，再发这 2 对（块成对）
     [16 B 布局（Pro、DS）] 先发本 wave 头两个指数差字（gate、up 各两个）再发前 4 条（DP：全部，Pro 28 条、DS 20 条；每 4 块前补 1 个字）
  → [路由没被屏蔽] 发读本块 gate、up 的通道因子
  DP：等 xq → 写进 LDS → b
  否则：等 x → 本 wave 的 |x| 最大值写 LDS → b → 读各 wave 的最大值 → scale
        → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b
  [16 B 布局的 AR] 补发 2 条（在途 6 条）
稳态：每对 p（相邻两个 64-K 步）
  [p ≥ 1] 补发第 p+5 对（偶数对先发它的指数差字）
  → 从 LDS 读这对的激活（按 K 组广播）→ 等 W(p) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条，见 2.2）
  [shared 槽列] 每步一个 64-K 块：补发 → 读激活 → 2 条 MFMA（FP8 权重不解码）
稳态（16 B 布局的 routed 槽列）：本 wave 的 K 四分之一里每个 128-K 块 i
  [i ≥ 1] 补发第 i+2 块的 gate、up（块 4q 的读之前先发两个 key 的指数差字 q+1）
  → [i 是 4 的倍数] 两个 key 各用一条字节置换把字 q、q+1 拼成从本 wave 第一块对齐的字
  → 从 LDS 读激活两次 16 B（K 段 g 取 32g..32g+31，广播）→ 等 W(i) → gate、up 各查一次小表、各解 4 个字
  → 8 条 MFMA（gate、up 两条链交替）
收尾
  各 wave 把第 0 行列 0–7、第 8 行列 8–15（见 2.2）写进 LDS → b
  → 线程 &lt; 16·B：列 n 与 n+8 相加（见 2.2）；gate = wave 0 + wave 2、up = wave 1 + wave 3
     → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid
  [16 B 布局的 routed] 各 wave 把 gate、up 两条链的第 0 行写进 LDS → b
     → 线程 &lt; 16：4 个四分之一各自相加，同样收尾
  [shared] 线程 &lt; 8：4 个 wave 的四分之一相加，同样收尾
  [Qwen TP4] 最后一个实通道块的 WG 把补零通道写 0</pre></details></td></tr>
<tr><td>整层单 kernel 的 Gate/Up 任务</td><td>#2：DS TP4 M 2–6（<code>decode_fused</code>：2–3 每 WG 一个任务，4–6 两个）</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS TP4（#2，M 2–6） · 主路径 + Ⓕ 整层单 kernel</summary><pre>序言
  WG 的前 12 个线程各写一张小表进 LDS（d = 0–11 一套，全 WG 共用）
  读本任务的奇偶字（任务 = token × 槽 × 16 通道块，一字一个） ◀Ⓕ
  发读 x 行（bf16；DP：已量化的 xq 行与 xs）
  | 读这条路由的 expert id（shared：末槽列 id 与首个 routed id）
  → 等 id → 发读前 6 对权重（DP 版全部）：每 2 对先发 1 个指数差字，再发这 2 对（块成对）
     [16 B 布局（Pro、DS）] 先发本 wave 头两个指数差字（gate、up 各两个）再发前 4 条（DP：全部，Pro 28 条、DS 20 条；每 4 块前补 1 个字）
  → [路由没被屏蔽] 发读本块 gate、up 的通道因子
  DP：等 xq → 写进 LDS → b
  否则：等 x → 本 wave 的 |x| 最大值写 LDS → b → 读各 wave 的最大值 → scale
        → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b
  [16 B 布局的 AR] 补发 2 条（在途 6 条）
稳态：每对 p（相邻两个 64-K 步）
  [p ≥ 1] 补发第 p+5 对（偶数对先发它的指数差字）
  → 从 LDS 读这对的激活（按 K 组广播）→ 等 W(p) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条，见 2.2）
  [shared 槽列] 每步一个 64-K 块：补发 → 读激活 → 2 条 MFMA（FP8 权重不解码）
稳态（16 B 布局的 routed 槽列）：本 wave 的 K 四分之一里每个 128-K 块 i
  [i ≥ 1] 补发第 i+2 块的 gate、up（块 4q 的读之前先发两个 key 的指数差字 q+1）
  → [i 是 4 的倍数] 两个 key 各用一条字节置换把字 q、q+1 拼成从本 wave 第一块对齐的字
  → 从 LDS 读激活两次 16 B（K 段 g 取 32g..32g+31，广播）→ 等 W(i) → gate、up 各查一次小表、各解 4 个字
  → 8 条 MFMA（gate、up 两条链交替）
收尾
  各 wave 把第 0 行列 0–7、第 8 行列 8–15（见 2.2）写进 LDS → b
  → 线程 &lt; 16·B：列 n 与 n+8 相加（见 2.2）；gate = wave 0 + wave 2、up = wave 1 + wave 3
     → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 系统级写进落地区 [奇偶, token·槽列数 + 槽列, 通道]（数据即旗；算出的哨兵写成 0x7FFFFFFF），另一奇偶的同一字写回哨兵 ◀Ⓕ
  [16 B 布局的 routed] 各 wave 把 gate、up 两条链的第 0 行写进 LDS → b
     → 线程 &lt; 16：4 个四分之一各自相加，同样收尾
  [shared] 线程 &lt; 8：4 个 wave 的四分之一相加，同样收尾
  [Qwen TP4] 最后一个实通道块的 WG 把补零通道写 0
  线程 0 把本任务的奇偶字异或 1 ◀Ⓕ</pre></details></td></tr>
<tr><td>读 w2h 的整层单 kernel 的 Gate/Up 任务</td><td>#2：DS TP4 <code>w2h_only</code> 层 M 1–16，捕获里 1–9（<code>decode_w2h</code>：1–2 与 9–16 每 WG 一个任务，3–8 两个）</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS TP4 w2h_only（#2，M 1–16） · 主路径 + Ⓕ 整层单 kernel + Ⓦ 读 w2h</summary><pre>序言
  WG 的前 12 个线程各写一张小表进 LDS（d = 0–11 一套，全 WG 共用）
  读本任务的奇偶字（任务 = token × 槽 × 16 通道块，一字一个）与各卡落地区的地址表 ◀ⒻⓌ
  发读 x 行（bf16；DP：已量化的 xq 行与 xs）
  | 读这条路由的 expert id（shared：末槽列 id 与首个 routed id）
  → 等 id → 发读前 6 对权重（DP 版全部）：每 2 对先发 1 个指数差字，再发这 2 对（块成对）
     [16 B 布局（Pro、DS）] 先发本 wave 头两个指数差字（gate、up 各两个）再发前 4 条（DP：全部，Pro 28 条、DS 20 条；每 4 块前补 1 个字）
  → [路由没被屏蔽] 发读本块 gate、up 的通道因子
  DP：等 xq → 写进 LDS → b
  否则：等 x → 本 wave 的 |x| 最大值写 LDS → b → 读各 wave 的最大值 → scale
        → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b
  [16 B 布局的 AR] 补发 2 条（在途 6 条）
稳态：每对 p（相邻两个 64-K 步）
  [p ≥ 1] 补发第 p+5 对（偶数对先发它的指数差字）
  → 从 LDS 读这对的激活（按 K 组广播）→ 等 W(p) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条，见 2.2）
  [shared 槽列] 每步一个 64-K 块：补发 → 读激活 → 2 条 MFMA（FP8 权重不解码）
稳态（16 B 布局的 routed 槽列）：本 wave 的 K 四分之一里每个 128-K 块 i
  [i ≥ 1] 补发第 i+2 块的 gate、up（块 4q 的读之前先发两个 key 的指数差字 q+1）
  → [i 是 4 的倍数] 两个 key 各用一条字节置换把字 q、q+1 拼成从本 wave 第一块对齐的字
  → 从 LDS 读激活两次 16 B（K 段 g 取 32g..32g+31，广播）→ 等 W(i) → gate、up 各查一次小表、各解 4 个字
  → 8 条 MFMA（gate、up 两条链交替）
收尾
  各 wave 把第 0 行列 0–7、第 8 行列 8–15（见 2.2）写进 LDS → b
  → 线程 &lt; 16·B：列 n 与 n+8 相加（见 2.2）；gate = wave 0 + wave 2、up = wave 1 + wave 3
     → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 本卡落地区里另一奇偶、4 个源卡的同一字先写回哨兵，再系统级写进 4 张卡落地区的 [奇偶, 本卡, token·槽列数 + 槽列, 通道]（数据即旗；算出的哨兵写成 0x7FFFFFFF） ◀ⒻⓌ
  [16 B 布局的 routed] 各 wave 把 gate、up 两条链的第 0 行写进 LDS → b
     → 线程 &lt; 16：4 个四分之一各自相加，同样收尾
  [shared] 线程 &lt; 8：4 个 wave 的四分之一相加，同样收尾
  [Qwen TP4] 最后一个实通道块的 WG 把补零通道写 0
  线程 0 把本任务的奇偶字异或 1 ◀Ⓕ</pre></details></td></tr>
<tr><td>混合版 + 入口（AG）</td><td>#3：Pro DP8 <code>M_r</code> ≤ 2、DS DP4 <code>M_r</code> ≤ 2</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · Pro DP8 / DS DP4（#3，M_r ≤ 2） · 主路径 + Ⓐ 入口并进</summary><pre>序言
  WG 的前 12 个线程各写一张小表进 LDS（d = 0–11 一套，全 WG 共用）
  读调用计数（奇偶位数组末字，本次 = 存的 + 1） ◀Ⓐ
  [x 维 &lt; W、y 0 的 WG] 推给 (本卡 + x) 号卡（x 0 是本卡）：逐行（wave i 管第 i 行）读 x 行与路由 → 行最大值 → scale ◀Ⓐ
     → 量化（字节同 quant_ag）→ FP8 行与行尾（scale、路由 id、权重）写穿它的 inbox → 等写落地 → b → 线程 0 置它的旗[本卡] = 本次 ◀Ⓐ
  wave 0 系统级轮询本卡上 token 所属卡的旗（有界等待，超时置入口错误位）→ b ◀Ⓐ
  → 系统级读行尾与 FP8 行（即 xs 与 xq 行）；[槽 0、x 0 的 WG] 写给 Down 的路由 ◀Ⓐ
  读这条路由的 expert id（取自行尾；shared：末槽列 id 与首个 routed id） ◀Ⓐ
  → 等 id → 发读前 6 对权重（DP 版全部）：每 2 对先发 1 个指数差字，再发这 2 对（块成对）
     [16 B 布局（Pro、DS）] 先发本 wave 头两个指数差字（gate、up 各两个）再发前 4 条（DP：全部，Pro 28 条、DS 20 条；每 4 块前补 1 个字）
  → [路由没被屏蔽] 发读本块 gate、up 的通道因子
  DP：等 xq → 写进 LDS → b
  否则：等 x → 本 wave 的 |x| 最大值写 LDS → b → 读各 wave 的最大值 → scale
        → 量化（倒数 + 1 次修正；[极端行] 逐值除法）写进 LDS → b
  [16 B 布局的 AR] 补发 2 条（在途 6 条）
稳态：每对 p（相邻两个 64-K 步）
  [p ≥ 1] 补发第 p+5 对（偶数对先发它的指数差字）
  → 从 LDS 读这对的激活（按 K 组广播）→ 等 W(p) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条，见 2.2）
  [shared 槽列] 每步一个 64-K 块：补发 → 读激活 → 2 条 MFMA（FP8 权重不解码）
稳态（16 B 布局的 routed 槽列）：本 wave 的 K 四分之一里每个 128-K 块 i
  [i ≥ 1] 补发第 i+2 块的 gate、up（块 4q 的读之前先发两个 key 的指数差字 q+1）
  → [i 是 4 的倍数] 两个 key 各用一条字节置换把字 q、q+1 拼成从本 wave 第一块对齐的字
  → 从 LDS 读激活两次 16 B（K 段 g 取 32g..32g+31，广播）→ 等 W(i) → gate、up 各查一次小表、各解 4 个字
  → 8 条 MFMA（gate、up 两条链交替）
收尾
  各 wave 把第 0 行列 0–7、第 8 行列 8–15（见 2.2）写进 LDS → b
  → 线程 &lt; 16·B：列 n 与 n+8 相加（见 2.2）；gate = wave 0 + wave 2、up = wave 1 + wave 3
     → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid
  [16 B 布局的 routed] 各 wave 把 gate、up 两条链的第 0 行写进 LDS → b
     → 线程 &lt; 16：4 个四分之一各自相加，同样收尾
  [shared] 线程 &lt; 8：4 个 wave 的四分之一相加，同样收尾
  [Qwen TP4] 最后一个实通道块的 WG 把补零通道写 0</pre></details></td></tr>
</tbody>
</table>

<details><summary>Ⓐ 入口并进 · Pro DP8 与 DS DP4 的 #3（`M_r` ≤ 2，TUNE 的 `dp_decode_ag`）：序言里 x 维小于 `W` 的 WG 先把本卡各行量化、推进各卡 inbox 并置旗，各 WG 等 token 所属卡的旗再读 FP8 行与路由；不单独发 quant_ag</summary>

```diff
    WG 的前 12 个线程各写一张小表进 LDS（d = 0–11 一套，全 WG 共用）
+   读调用计数（奇偶位数组末字，本次 = 存的 + 1）
+   [x 维 < W、y 0 的 WG] 推给 (本卡 + x) 号卡（x 0 是本卡）：逐行（wave i 管第 i 行）读 x 行与路由 → 行最大值 → scale
+      → 量化（字节同 quant_ag）→ FP8 行与行尾（scale、路由 id、权重）写穿它的 inbox → 等写落地 → b → 线程 0 置它的旗[本卡] = 本次
+   wave 0 系统级轮询本卡上 token 所属卡的旗（有界等待，超时置入口错误位）→ b
+   → 系统级读行尾与 FP8 行（即 xs 与 xq 行）；[槽 0、x 0 的 WG] 写给 Down 的路由
-   发读 x 行（bf16；DP：已量化的 xq 行与 xs）
-   | 读这条路由的 expert id（shared：末槽列 id 与首个 routed id）
+   读这条路由的 expert id（取自行尾；shared：末槽列 id 与首个 routed id）
```

</details>

<details><summary>Ⓕ 整层单 kernel · DS TP4 的 #2（M 2–6，TUNE 的 `decode_fused`）：序言多读本任务的奇偶字；收尾的 f32 mid 改为系统级写进本卡落地区（数据即旗），另一奇偶的同一字写回哨兵，最后线程 0 翻转奇偶字</summary>

```diff
    WG 的前 12 个线程各写一张小表进 LDS（d = 0–11 一套，全 WG 共用）
+   读本任务的奇偶字（任务 = token × 槽 × 16 通道块，一字一个）
  …
    [Qwen TP4] 最后一个实通道块的 WG 把补零通道写 0
+   线程 0 把本任务的奇偶字异或 1
~ 「→ SiLU(gate)·up → 写 f32 mid」→「→ SiLU(gate)·up → 系统级写进落地区 [奇偶, token·槽列数 + 槽列, 通道]（数据即旗；算出的哨兵写成 0x7FFFFFFF），另一奇偶的同一字写回哨兵」
```

</details>

<details><summary>Ⓦ 读 w2h · DS TP4 `w2h_only` 层的 #2（M 1–16，TUNE 的 `decode_w2h`）：在 Ⓕ 上，序言另读各卡落地区的地址表；收尾先把本卡落地区里另一奇偶、4 个源卡的同一字写回哨兵，再把 mid 值系统级写进 4 张卡落地区的 [奇偶, 本卡, 行, 通道]</summary>

```diff
~ 「读本任务的奇偶字（任务 = token × 槽 × 16 通道块，一字一个）」→「读本任务的奇偶字（任务 = token × 槽 × 16 通道块，一字一个）与各卡落地区的地址表」
~ 「系统级写进落地区 [奇偶, token·槽列数 + 槽列, 通道]（数据即旗；算出的哨兵写成 0x7FFFFFFF），另一奇偶的同一字写回哨兵」→「本卡落地区里另一奇偶、4 个源卡的同一字先写回哨兵，再系统级写进 4 张卡落地区的 [奇偶, 本卡, token·槽列数 + 槽列, 通道]（数据即旗；算出的哨兵写成 0x7FFFFFFF）」
```

</details>

- **关键设计**：少先发、边用边补，在途读少、寄存器少，每 SIMD 能多驻 wave 掩盖读延迟：DS M1 0.93×（对全部先发，kernel 耗时，probe6）。
- **AG（DP decode 入口并进来）**：省掉 `quant_ag` 这个 kernel 与它和 Gate/Up 之间的边界、拷贝；推先于等（推的 WG 编号最小、最先派发，自己不等别的卡），不会死锁。同窗 ×3（对 quant_ag + Gate/Up，整层）：Pro DP8 `M_r` 1 / 2 为 0.922 / 0.956×，DS DP4 `M_r` 1 / 2 / 4 为 0.922 / 0.961 / 1.009×（`M_r` 4 不并）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- wave 分工的由来（由任务划分推出，没有对比实测，推断）：一个 WG 只管 16 个 gate + 16 个 up 通道（两个 16 行 MFMA 块），极小的 M 也有足够多的 WG 铺满 80 个 CU（Qwen TP2 M1 为 220 个）；4 个 wave 都要有活，只剩沿 K 切两半（wave 0 / 1 管 K 前半的 gate / up，wave 2 / 3 管后半），两半在收尾经 LDS 相加。
- 成对的实测：奇数时成对让最忙的 CU 多 1 块，慢 3–9%；偶数时成对，单卡测量 Qwen TP4 M1 5.97 → 5.65 µs；DS / MTP 的混合版成对是 0.94–1.16×，所以不成对。
- **只先发 6 对**：在现在的编译产物上轮流跑 2 / 3 / 4 / 6 / 8 / 全部、比 kernel 耗时（2 轮；13 个核内量化的 decode case，8 对与全部测了其中 6 个；probe6），6 是折中：别的取值都至少有一个 case 慢 ≥ 3%。
  - 全部先发慢 0.6–9%（寄存器 DS / MTP 155 个、每 SIMD 3 个 wave，Qwen 84 / 82 个、5 个）；8 对慢 0.4–7%。
  - 4 对寄存器最少：Qwen 1 块 / 2 块 68 / 66 个、DS / MTP 84 个，每 SIMD 分别 7、5 个 wave（6 对是 78 / 76、102 个，6、4 个 wave）。
  - 4 对在 WG 多的 Qwen TP2 M1 / M4、TP4 M2、DS M2、MTP M2 快 1.9–2.4%（其余 WG 多的在 ±1.2% 内）；grid 稀的慢：Qwen TP4 M1（55 个 8 wave 的 WG）慢 5.9%、MTP M1（180 个 WG）慢 3.4%。
  - 每 CU 只有一两个 WG 时，读延迟要靠每个 wave 自己先发得深来盖；WG 多时少先发换来的占用才划算。按形状细调可再快 1.9–2.4%，要加派发规则，没做（probe6）。
  - 2 / 3 对：寄存器反而比 4 对多（80–96 个），最多慢 27%。
- DP（`x` 已量化，不用等量化）全部先发：少先发没有收益（寄存器 142 个、每 SIMD 3 个 wave）。
- 每个指数差字的读紧挨它覆盖的两对：否则调度器把它排到全部权重读之后，最前面的权重要等所有读回来。
- `x` 的量化不逐值除法（2.3，修正 1 次）；SiLU 用硬件的近似 exp / 倒数，精度在容差内，每个值省几条 VALU。
- 成对（`B = 2`）只给核内量化、不带 shared 的版本；host 按 ⌈块数 / CU 数⌉ 的奇偶决定（`_gateup_block_pairs`）。Qwen TP4 只算真实通道：`T = M·11·10`，M1 的 `T` = 110 成对。
- shared 槽列每 16 个通道拆给 2 个 WG（各 8 个通道），4 个 wave 各管 K 的四分之一：FP8 权重字节是 fp4 的两倍，拆开后每个 WG 读的字节与 routed 相同（lane 映射见 2.2 末）。grid 的行数因此是 `M·(槽列数 + 1)`：DS 每个 token 6 个 routed 槽列 + shared 的两半。
- shared 只在 token 的第一个 routed id ≥ 0 且末槽列是 `E` 时算（ATOM 约定），否则不读权重、那行为 0。
- 屏蔽的路由用 0 字节的缓冲视图去读，硬件越界检查直接返回 0、不访存，没有分支。
- 补零的通道（Qwen TP4，`I` 160 → 192）不发 WG，最后一个实通道块的 WG 把补零通道写 0。跳过补零的收益：decode M1 / 2 / 4 / 8 0.97 / 0.90 / 0.95 / 0.92×（stream 见 3.2 B；prefill 照算补零）。
- decode 档不排序的收益：M1 快 2.6–5.8 倍（单卡测量）；代价是多一套 kernel，求和次序与排序档不同。
- LDS：`x` 行（自然顺序；一个 K 组的 16 个 lane 读同一地址，是广播读、不冲突）、各 wave 输出的第 0 / 8 行、求最大值的小区、小表。
- **Pro 为什么非临时读**（ATT，单卡 M1）：主循环每对约 860 clk，等全局读（`s_waitcnt vmcnt`）占 34%；8 个 wave 拆 K（每个管 K/4）与先发更多都不快，限在经 cache 的读吞吐（约 1.9 TB/s），不是 CU 占不满。改非临时读后 TP8 M1 的 Gate/Up 14.75 → 9.5 µs、1.57 → 2.43 TB/s（占可达 53%），整层 M1–5 为原来的 0.65–0.69×。Qwen / DS / MTP 没改（MI308X 上没测，编译产物不变）。
- **Pro 的 16 B 布局**（2.1；对 8 B 布局同窗轮换，见下面的实测）：
  - wave 分工改成每个 wave 管 K 的四分之一、gate 与 up 两条链：16 B 不成对，一条读只含一行，两条链共用同一份激活（8 B 是 wave 0 / 1 管 K 前半的 gate / up）。
  - 指数差字：K 的四分之一是 14 个 128-K 块，wave 1、3 从字的中间开始；每 4 块用一条字节置换把字 `q`、`q+1` 拼成从本 wave 第一块对齐的字（选择子 wave 内一致），每个 wave 读 gate、up 各 4 个字。
  - AR 的寄存器：量化前先发 6 条时 101 个（每 SIMD 4 个 wave），峰值在量化的逐值除法路径（极端行才走，28 个值的除法一起算）；量化前先发 4 条、量化后补 2 条是 96 个、5 个 wave。也试过先发 6 条、逐值除法改成每 4 个值打包写完再算下 4 个（调度屏障隔开，同样 96 个）：同窗 4 轮 TP8 M4 慢 5%（25.1 → 26.5 µs）、其余 ±1%，所以取 4 + 2（M4 为什么慢没查）。
  - 实测（对 `38c6f3a027` 的 8 B 布局同窗轮换 4 轮，kernel 耗时中位）：TP8 M1 / 2 / 4 / 8 / 16 为 9.56 → 9.06、13.00 → 12.75、27.12 → 25.12、42.50 → 41.00、76.25 → 76.44 µs（0.95 / 0.98 / 0.93 / 0.96 / 1.00×；2.55 / 3.19 / 2.96 / 3.39 / 3.31 TB/s，占峰值 48–64% / 占可达 56–75%）；DP8 `M_r` 1 / 2 为 43.50 → 42.12、78.12 → 75.00 µs（0.97 / 0.96×；3.31 / 3.43 TB/s，占峰值 62 / 65%、占可达 73 / 75%）。M16 不变：两种布局都卡在约 3.3 TB/s。
  - 线程跟踪（单卡、一个 CU；AR M8 是量化前先发 6 条的版本，DP 是汇集后的 M16）：CU 跨度 AR 101456 → 99876、DP 196548 → 190152 个时钟（16 B 的 AR 每 SIMD 5 个 WG 同时跑，8 B 分两批）；每 wave 的 LDS 指令 101 → 73 / 87 → 59；两种布局发不出 VMEM 都占 62–77%：仍受读权重限。
- **AG（Ⓐ，同窗 ×3，对 quant_ag + Gate/Up 的整层）**：
  - 为什么还要等：远端 token 的 expert id 跟行一起到，权重读只能在旗之后发；等旗的 WG 占着首轮的 CU 槽位（Pro `M_r` 1 1536 个 WG 约 1.7 轮、DS `M_r` 1 1152 个约 1.3 轮），所以只省掉 kernel 边界与拷贝，到不了上界（「DP ÷ 同 M 的 TP」）。DS `M_r` 4（4608 个 WG）占槽的代价盖过省下的，慢 0.9%，留在 `quant_ag`。
  - 试过不行的：路由先推、单独一个旗（WG 拿到路由就发权重读，暂存 `x` 前再等行旗）：Pro `M_r` 1 / 2 0.951 / 0.984×、DS 0.973 / 1.000 / 1.050×，都不如一个旗——推的 WG 要先等路由的写落地才推行，行晚到一趟往返；行另由一组 WG 并行推（x 维 `W`–`2W`）：Pro 0.944 / 0.980×，仍不如一个旗。
  - 每个 WG 从不缓存的 `inbox` 系统级读自己 token 的整行（Pro `M_r` 1：1536 × 7 KiB），没有单独测代价。

</details>

##### 整层单 kernel

- **用在哪**：DS TP4 的 #2，M 2–6（TUNE 的 `decode_fused`：M 2–3 每 WG 一个 Gate/Up 任务，4–6 两个；M 1、≥ 7 与 DP 仍是两个 kernel），标签 `a8w4_decode_fused_ar`；②④⑤ 在一次 launch 里，输出与两个 kernel 逐位相同。
- **结构**：一维 grid、512 线程的 WG。编号 [0, NG) 的 WG 跑 Gate/Up 任务（[3.2 A](#a-decode) 的混合版 16 B 布局，变体表「整层单 kernel 的 Gate/Up 任务」；一个任务 = 一条路由 × 16 通道，按 token、槽、通道块的顺序编号）：每 WG 一个时 wave 4–7 一开始就结束，两个时 wave 0–3 / 4–7 各跑一个（WG 级 barrier 两半同数同序）；NG = M·8·36 /（1 或 2）。编号 [NG, NG + 160·M) 的 WG 跑 Down（[3.4 A](#a-decode-单槽--混合) 的混合版，变体表「整层单 kernel 的 Down」；一个 token × 32 列，按 token、列的顺序）。两种 WG 不同时用 LDS，共用一块（Down 6.1 KiB，Gate/Up 一个 / 两个任务 5.6 / 11.2 KiB）。
- **mid 怎么交接**：Gate/Up 任务把 f32 值系统级写进本卡的落地区 [奇偶, 行, 通道]（工作区里的不缓存缓冲，只有本卡读写，平时哨兵；3.2 A Ⓕ），同时把另一奇偶的同一字写回哨兵；Down 的每个 wave 先发全部权重读，再轮询自己那一行到没有哨兵（3.4 A Ⓕ），读完不写回。奇偶：每个 Gate/Up 任务、每个 Down WG 各一字，自己做完时翻转；同一 token 的写方与读方每次调用都翻，所以总是一致，上一次调用读过的那一套这次正好被复位（kernel 按顺序跑完才轮到下一次）。
- **不会死锁**：Gate/Up 任务不等任何东西（AR 没有入口），编号又都在 Down 之前；派发按编号顺序（每个 XCD 内），每个 XCD 都先派发完自己的 Gate/Up 才派发 Down，Down 占着的位置挡不住任何 Gate/Up，所以全部 Gate/Up 都会跑完，Down 等的 mid（来自各个 XCD）总会到；之后的 decode 交换与两 kernel 版相同（各卡同编号的 WG 互等）。

<details><summary>整层单 kernel：为什么能省 · 实测（graph / eager）· 开在哪些 M · 试过不行的</summary>

- 省的是 Gate/Up 与 Down 之间的 kernel 边界：Down 的权重读与 Gate/Up 的计算重叠（M ≤ 2 时 Down WG 与 Gate/Up 同轮驻留，开头就把 9 块权重发出去），Gate/Up 的收尾不必等整个 kernel 结束。代价：mid 走不缓存的落地区（写穿 + 系统级读，每行 2.3 KB）、多一次复位写；每个 Gate/Up 任务占一个 512 线程 WG 的位置，M 大时 Gate/Up 段的驻留比单独的 4 wave kernel 少（每 CU 2 个 WG：寄存器 96 → 每 SIMD 5 个 wave）。
- 实测（同窗、对两 kernel，比值是两个独立进程的均值，MI300X；graph = CUDA graph 的三种口径：K 四次调用一图背靠背、B 每次重放前对齐 + GPU 空转 60 µs、F 每次冲缓存；bench 协议 = 第 4 节 bench 的口径：冲缓存 + 空等 + 对齐，eager）：

  | M | 每 WG 任务 | graph K / B / F | bench 协议 | 开不开 |
  |---|---|---|---|---|
  | 1 | 1 | 0.992–0.997 / 0.949–0.955 / 1.011–1.015 | —（两 kernel） | 不开：F 慢 |
  | 2 | 1 | 0.975 / 0.962 / 0.999 | 0.982–0.985 | 开 |
  | 3 | 1 | 0.995 / 0.969 / 0.989 | 0.989–0.992 | 开 |
  | 4 | 2 | 0.952 / 0.954 / 0.942 | 0.933–0.940 | 开 |
  | 5 | 2 | 0.981 / 0.983 / 0.974 | 0.970–0.974 | 开 |
  | 6 | 2 | 0.983 / 0.998 / 0.986 | 0.991 | 开 |
  | 7 | 1 | 0.992 / 1.000 / 0.993 | 1.003–1.005 | 不开：bench 协议慢 |
  | 8 | 2 / 1 | 0.983–0.990 / 1.003–1.007 / 0.983；1 个任务 0.994–1.001 / 1.004–1.006 / 0.986–0.995 | — | 不开：B 慢 |
  | 9–16 | 1 / 2 | 12 持平（0.984 / 0.999 / 0.989），其余 B 慢 0.3–5%（16：1.013–1.037） | — | 不开 |

  每 WG 一个还是两个任务：M ≤ 3 一个快（M 1–2 只有一轮，两个任务的 WG 是 Gate/Up 的一半、各管两份活）；M 4–6 两个快（Gate/Up 段每 CU 4 个任务对 2 个）；M ≥ 7 两种都不再快。
- 比只把两个 kernel 拼进一次 launch 的写法（Gate/Up 另写一份 f32 mid、复位各卡四套）在 M 1–2 快 2–4 点，M 4–8 相当。
- DP（DS DP4 `M_r` 1–4）也实现并测过，没有开（代码不在仓库里）：入口并进的版本（`M_r` 1–2）入口旗按来源行（卡 p 的第 i 行）一字、值是该行的调用计数，每个 Gate/Up 任务与推送者各有自己的计数字（核内不能改共用的调用计数：后派发的 WG 会读到已加过的值），token 的首个任务把路由经落地区交给 Down（Down 不再先等入口旗、再读 inbox 的行尾）；`M_r` 1 graph 0.977 / 0.979 / 0.989，但 bench 协议 1.008–1.010；`M_r` 2 graph B 1.018–1.023；`M_r` 3–4（`quant_ag` 之后，x 已量化）graph B / F 1.01–1.03。入口并进的 Gate/Up 按「本卡 token 在前」轮转，单 kernel 里 Down 仍按 token 序时 home 卡要等最后才算它的对端，轮转关掉才不慢；奇偶字按 token 而不是按 WG 编号取，否则轮转后 M 变化时写读两方不一致。
- 风险：派发顺序是假设（每个 XCD 内按编号派发，CU 掩码或与别的进程共用 GPU 只少驻留、不改顺序）；Gate/Up 任务若将来要等别卡（例如并进入口），推的任务必须编号最小、先推后等。

</details>

##### 读 w2h 的整层单 kernel

- **用在哪**：`w2h_only` 的 DS TP4 AR 层（`MegaMoeTPGfx942(w2h_only=True)`，README 2）的 #2，M 1–16（整个 decode 档，CUDA graph 捕获里 1–9，之后走 [3.5 E3](#e3-ar-层-stream-档的-h-切w2h_only)；TUNE 的 `decode_w2h`：M 1–2 与 9–16 每 WG 一个 Gate/Up 任务，3–8 两个），标签 `a8w4_decode_fused_h_ar`；DP 版（`w2h_only` 的 DS DP4 层的 #3，`M_r` 1–4，同一张表按 M = 4·`M_r` 取任务数）标签 `a8w4_decode_fused_h_ag_rs`，见本节末「DP 版」。这种层不建 TP 路径的 w2，Down 读 H 切的 w2h（2.1 的对照表）；②④⑤ 在一次 launch 里，输出与默认构造（TP 路径：M 2–6 的[整层单 kernel](#整层单-kernel)，其余两个 kernel）逐位相同。
- **结构**：同[整层单 kernel](#整层单-kernel) 的一维 grid、512 线程的 WG。编号 [0, NG) 跑 Gate/Up 任务（3.2 A Ⓕ + Ⓦ），之后 160·M 个 Down WG：编号 NG + (t·40 + j)·4 + z 管 token t、本卡 `H`/4 行里第 32j..32j+31 列、K 的第 z 片（卡 z 的 `I` 切片，576；3.4 A Ⓦ），片号最快，同一 (j, t) 的 4 片编号相邻。Down WG 的个数、每个 WG 的权重字节与 MFMA 条数（7 个槽列 × 18 条）都与 TP 路径相同：40 个列块 × 4 片，对 160 个列块 × 本卡切片。
- **mid 怎么交接**：落地区 [奇偶, 源卡, 32·7 行, `I`] f32 在对称堆里，各卡可写。Gate/Up 任务的 16 个通道值先把本卡落地区里另一奇偶、4 个源卡的同一字写回哨兵，再系统级写进 4 张卡落地区的 [奇偶, 本卡, 行, 通道]（数据即旗）；Down WG (z, j, t) 的每个 wave 先发 w2h 第 z 片的全部权重读，再轮询本卡落地区 [奇偶, z] 里自己那一行（同 Ⓕ）；M = 1 时（`TUNE` 的 `decode_w2h_pre`，编译参数 `PRE`）routed wave 在轮询之前先把这片权重解码成 MFMA 操作数、留在寄存器（3.4 A Ⓦ），行到之后只剩量化与 MFMA。复位为什么不抢先：本卡落地区 [另一奇偶, q, 行] 是卡 q 上一次（到这个 token 的调用）写的，本卡的 Down 上一次已经读完（本卡的 kernel 按顺序跑完）；卡 q 下一次再写它之前要先跑完自己的上一次，而那一次的出口要等本卡第 rank 片的 partial，这一片读的是本卡这个任务这次写的值，复位写在值之前发出。
- **出口**：Down WG 的 wave 0、1 各管一个 16 列块。本片的 partial（7 个槽列已加好，f32）写穿进 4 张卡出口槽的 [奇偶, 本卡, t, j, z, 列]（lane 16g + c 写卡 g；z = g = rank 的一份不写、直接用），再逐字轮询本卡出口槽里卡 z 这些列的 4 片 [奇偶, z, t, j, g, 列]（数据即旗，有界；本卡错误位已置时不等），按片序 f32 相加，lane 组 0 写 bf16 `out`[t, z·`H`/4 + 列]，收完写回哨兵。片 g 就是 TP 路径里卡 g 的 partial，片序就是 decode 交换的卡号序；每卡每个 token 收发的也正好是 `H` 个 f32（同 decode 交换），各卡都得到整个输出。
- **奇偶字与不会死锁**：每个 Gate/Up 任务、每个 Down WG 一字，自己做完时翻转（同 Ⓕ，另一组字）；出口槽用 Down WG 的字。各卡对同一 token 的调用次数相同，所以写方、读方、发方、收方跨卡也一致。Gate/Up 任务不等；Down WG 等编号在前的 Gate/Up（各卡的）与同 (j, t) 的 4 片（编号相邻）。派发按编号顺序（每个 XCD 内；编号 i 在 XCD i mod 8，4 片落在同一组 4 个 XCD 上）：最慢的 XCD 上下一个要派发的 WG，它等的同组 WG 在别的 XCD 上编号不比它大、已经派发，所以总能推进。片号若不在最快的一维，WG 不能全驻留时出口会互等成环（P26：M16 实测超时）。
- **数值**：mid 仍按每卡 576 片一行一个 scale 量化（同 TP 路径的 Down，不用 1×128 组），每片 partial 读 w2h 的 16 B 布局：4 个整 128-K 块各 4 条 MFMA（两块各一条累加链），尾组（本片最后 64 个 K；两片的尾合成一个 128-K 块）只读半块、每 lane 8 B、2 条 MFMA。w2h 的指数差按整行 2304 个 K 的最大码取，解码值与 TP 路径只差 2 的幂（小表的值都是正规数，差 ≤ 11 的组不清零），乘通道因子后相同；MFMA 的 K 分组与 8 B 布局不同（16 B 一条 MFMA 取间隔 32 的 4 段 8-K，8 B 取间隔 16），实测仍逐位相同：M 1–16 × 4 组 × 普通 / 带屏蔽与补齐行，共约 560 万个输出，0 个不同（下表）。前提：没有 32-K 组的码比 w2h 那一行（4 片）的最大码低 11 以上、却比本片的最大码低不到 11（那样 w2h 清零、TP 路径不清）——随机权重不会，真实权重没有核对过。
- **工作区**（每卡，`host.Workspace.add_dhsplit`，建层时建，`reset()` 复位）：落地区 [2, 4, 224, 576] f32 4.1 MB（其后 DP 版的路由字 [2, 32, 14]）、出口槽 [2, 4, 32, 80, 4, 16] f32 5.2 MB（一个对称堆，共 9.4 MB），奇偶字 57 KB。
- **DP 版**（`compile_decode_fused_h(DEST="dp", AG=4)`，`a8w4_decode_fused_h_ag_rs`）：各卡算全部 M = 4·`M_r` 个 token 的本卡 `I` 切片（Gate/Up）与本卡 H/4 列（Down），结构同上；三处不同。① 入口并进：同 3.2 A Ⓐ 的入口并进 Gate/Up——编号最小的 4 个 Gate/Up 任务（token 0、槽 0、通道块 0–3）先把本卡行（按 `quant_ag` 的字节量化）推进卡 (rank + x) 的入口收件箱、再发旗，从不先等；每个任务等自己 token 那一行的旗再从本卡收件箱读行。旗按来源行（卡 p 的第 i 行）一字，值是这一行的调用计数：每个 Gate/Up 任务（按来源行、槽、通道块）与每个推送者（按 x、行）各有自己的计数字，自己做完时加 1（核内不能改共用的计数：后派发的 WG 会读到已加过的值）；token 不轮转（入口并进的两 kernel 版先算本卡 token，单 kernel 里 Down 按 token 序，轮转会让 home 卡最后才算它的对端）。② 路由交给 Down：参数里只有本卡的行，token 的首个任务（槽 0、通道块 0）把收件箱行尾的路由（id + 1 与权重）写进本卡落地区后面的路由字（数据即旗，奇偶同 mid 行），Down WG 先轮询它、再发权重读。③ 出口只送 home 卡：lane 组 g = home 的 16 个 lane 把本片 partial 写穿进 home 卡出口槽 [奇偶, 本卡, t, j, z, 列]，只有 home 卡的 WG 收卡 z 那些列的 4 片、按片序加、写它那几行 `out`；非 home 卡的 Down WG 不等出口。每卡每个 token 发给 home 的是 `H` 个 f32（与 DP 的 decode 交换同字节）。输出与默认构造的 DP decode 档（`gateup_decode[_ag]` → `down_decode_mixed_rs`）逐位相同：mid、片 partial 同上，home 按片序（= 卡号序）f32 加。入口的旗与计数在 `add_dhsplit_entry`（建层时建；旗区 128 B 在对称堆里，计数 36 KB 在本卡，`reset()` 清零）；收件箱用 `quant_ag` 的。复位与读写为什么不抢先：Down 要读每张卡这个 token 的 mid，卡 q 完成第 n 次调用就意味着各卡第 n 次的 Gate/Up 都已写完（复位写在值之前），所以卡 q 第 n + 2 次写别卡落地区 [同一奇偶] 时对方已复位过；出口槽只有 home 收、收完写回哨兵，发方第 n + 2 次发之前要先等到 home 第 n + 1 次的 mid。不死锁：推送者编号最小、先推后等；其余 Gate/Up 任务只等各卡推送者（各卡编号最小的 WG）；Down 等编号在前的 Gate/Up 与本卡路由字，home 的出口等同 (j, t) 的 4 片（编号相邻）。代价（同窗 ÷ 默认构造，2 进程 × 2 份，均匀路由）：`M_r` 1 / 2 / 3 / 4 bench 0.993 / 1.033 / 1.042 / 1.070×（Zipf 0.7 0.999 / 1.038 / 1.046 / 1.077×），背靠背 0.77 / 0.78 / 0.93 / 0.99×（少一个 kernel 的主机下发）；不并进入口、先 `quant_ag` 的变体（`PREQUANT`，`a8w4_decode_fused_h_rs`，`dp_decode_w2h_ag` 关时用）同窗 bench 1.033 / 1.046 / 1.048 / 1.059× 对并进的 0.979 / 1.019 / 1.041 / 1.065×，取并进（`TUNE` 的 `dp_decode_w2h_ag`）。

<details><summary>读 w2h 的整层单 kernel：实测（graph / eager）· 每 WG 几个任务 · 显存 · 没做的</summary>

- 实测（MI300X，GPU 4–7，同窗对默认构造的同一份权重与输入，比值是独立进程的均值、括号为进程间范围；graph = CUDA graph 的三种口径：K 四次调用一图背靠背、B 每次重放前对齐、F 每次冲缓存；eager = 第 4 节 bench 的协议：冲缓存 + 空等 + 对齐）。默认构造在 M 2–6 是 TP 路径的整层单 kernel，其余两个 kernel：

  | bs | 默认 µs（graph K / B / F） | ÷ 默认：graph K / B / F（4 进程） | ÷ 默认：eager bench 协议（3 进程） |
  |---|---|---|---|
  | 1（Down 等 mid 前先解码，graph 7 进程） | 19.7 / 35.0 / 35.7 | 1.015（1.006–1.026）/ 0.987（0.977–1.005）/ 1.013（0.993–1.024） | 1.038（1.032–1.041） |
  | 2 | 28.9 / 47.5 / 43.5 | 1.001（0.996–1.006）/ 1.020（1.005–1.040）/ 1.000（0.990–1.014） | 1.001（0.990–1.008） |
  | 3 | 37.5 / 52.0 / 51.6 | 0.989（0.984–0.994）/ 0.994（0.982–1.011）/ 0.990（0.982–0.997） | 1.004（0.995–1.015） |
  | 4 | 45.4 / 52.9 / 58.8 | 0.998（0.993–1.002）/ 1.005（0.990–1.040）/ 0.995（0.979–1.011） | 0.997（0.984–1.007） |
  | 6 | 63.8 / 70.4 / 76.4 | 0.997（0.989–1.001）/ 1.003（0.991–1.010）/ 1.000（0.999–1.002） | 1.002（0.998–1.006） |
  | 8 | 83.9 / 89.1 / 95.5 | 0.995（0.976–1.008）/ 1.002（0.996–1.008）/ 0.995（0.992–1.001） | 1.003（1.000–1.005） |
  | 12 | 122.8 / 124.8 / 130.0 | 1.022（1.018–1.028）/ 1.009（1.002–1.017）/ 1.002（0.999–1.006） | 1.020（1.015–1.026） |
  | 16 | 159.2 / 157.6 / 162.3 | 1.044（1.041–1.048）/ 1.016（1.010–1.024）/ 1.017（1.012–1.026） | 1.035（1.033–1.038） |

  bs 2–8 持平（±1%）；bs 1 在 K 与 eager 慢 0.3–0.8 µs（1.5–4%），B 快 1%；bs 12–16 慢 1–4%。原因：比 TP 路径多一跳卡间同步——卡 r 的 Down 要等卡 z 的 Gate/Up（mid 推过来），出口再等各卡的片；各卡在 GPU 上对齐时（K 里上一次调用的出口、层间上下文里 attention 的 all-reduce）这一跳露出来，B 由主机分别下发、各卡起点错开约 10 µs，它藏在等晚到的卡里（所以 B 偏乐观）；bs 12–16 推的 f32 mid 多（每 token 每对端 16 KB），盖不住。
- M1 的 Down 等 mid 前先解码（`TUNE` 的 `decode_w2h_pre`，编译参数 `PRE`；3.4 A Ⓦ）：routed wave 发完这片 w2h 的读，就等权重、查 LDS 小表把 4 个整块与尾组解成 MFMA 操作数（空 asm 钉在寄存器里，不让编译器推到轮询之后），再轮询 mid 行；行一到只剩量化与 MFMA。寄存器 96 → 103，不溢出，仍每 CU 2 个 WG；输出逐位不变（同一进程对不先解码与默认层，M 1–9，eager 两次与一图重放两次、各卡）。同窗（÷ 默认构造；先解码 / 不先解码，后者即 M21 的做法）：层间上下文（一图 8 层：attention 替身（V4.1-Flash TP4 一卡的投影形状，每层一份权重）+ 它的 custom all-reduce + MoE；MoE 部分 = 减去无 MoE 臂的同轮差）单组权重 1.034 / 1.054、每层各一组权重（全冷，同 sglang 一步 decode）1.030 / 1.056（每层 +0.5 / +1.0 µs，每层一步 1.006 / 1.010），去掉 attention 的 all-reduce 1.017 / 1.029，graph K 1.015 / 1.030、B 0.987 / 1.002、F 1.013 / 1.027（7 进程；全冷 6 进程），eager bench 1.038 / 1.041（3 进程）。M 2–8 不开：那里 Down 轮询时 mid 多半已到，先解码只把等权重与解码串起来、不再与 MFMA 交错，上下文里 +0.4 / +0.5 / +0.9 µs（另一窗）。剩下的约 +0.5 µs 是多出的那一跳，结构性。
- 每 WG 几个 Gate/Up 任务（3 进程，graph K / B / F，÷ 默认；一个 → 两个）：bs 1 1.015 / 0.982 / 1.002 → 1.035 / 0.996 / 1.032；2 0.995 / 0.998 / 1.007 → 0.995 / 1.000 / 1.006；3 0.992 / 1.002 / 0.988 → 0.984 / 1.008 / 0.985；4 1.028 / 1.028 / 1.031 → 0.997 / 0.994 / 0.991；5–8 两个快 0–1.5 点；10 1.014 / 1.017 / 0.999 → 1.005 / 1.022 / 1.008；12 1.012 / 1.003 / 0.998 → 1.006 / 1.011 / 1.003；14、16 一个在 B / F 快 1–2 点（K 持平）。所以 1–2 与 9–16 一个、3–8 两个（`decode_w2h`）。
- 显存（每层每卡，同一进程依次建两个默认层、两个 `w2h_only` 层，取第二个的 `memory_allocated` 增量）：默认 1762.3 MB，`w2h_only` 1746.6 MB（w2h 608 MB 换掉 TP 路径的 w2 约 621 MB，另省 shared Down 尾；stream 档的 shared w1 预排 5.9 MB 与 3.5 E3 的 shared w2 布局 2.9 MB 仍在）；第一个 `w2h_only` 层另建 9.4 MB 的对称落地区与出口槽（decode）与 3.5 E3 的落地区与收件箱（`max_local_tokens` 256 时 52.4 MiB、≥ 704 时 144 MiB；每个工作区一次）。分块转换之前 `memory_reserved` 增量默认 1890 MB、`w2h_only` 2520 MB：w2h 的 all-to-all 与转换的大临时量在缓存分配器里多留约 0.6 GB 碎片（默认 ag_rs 层建 w2h 时同样）；按 expert 分块交换、转换后消掉（2.1「分块转换与借权重的实测」）。单看一层两者相当；sglang 的 ar 实例借 ag_rs 实例的权重（`weights_from`）、ag_rs 层也只建 w2h 时，两实例每层每卡共 1782 MB，比默认构造 + 借权重的 2378 MB 省 596 MB（2.1）。
- 逐位核对（同一进程，`w2h_only` 层对默认层，M 1–16 各 4 组 × 2 轮交替调用，普通与带屏蔽、补齐行各一遍）：全部逐位相同、两次调用逐位、各卡逐位、无错误位，补齐行为 0。

- 没做的：mid 推 bf16（省一半跨卡字节）或 1×128 组 FP8——Down 要按 576 片的 f32 行求 amax 才与默认构造逐位相同，Gate/Up 任务只有 16 个通道，算不出整行（1×128 组版慢 1–5%、只在判据内，P27）；出口改成「片在本卡加好、再拼列交换」（P26 的 hfc）多一次卡内同步，更慢；两 kernel 的 H 切（Gate/Up 推 mid → Down）慢 2–7%（P26）。
- 风险：同[整层单 kernel](#整层单-kernel)，另加出口对 4 片相邻派发的依赖；只有均匀路由测过。

</details>

#### B. stream

- **用在哪**：stream 档（#4–#10）的 ②，标签 `a8w4_gateup_stream_bmB`；DS DP4 的 #8 块 64 段（`M_r` 401–864，TUNE 的 `dp_stream_ag`）换入口并进的变体（标签 `a8w4_gateup_stream_bm64_sh_ag`，下文 Ⓐ）；DS DP4 的整个 stream 档（TUNE 的 `dp_stream_qout`）在收尾自己量化 `mid`（标签加 `_q`，下文 Ⓠ），不发 ③；其中 `M_r` 256–864（TUNE 的 `dp_stream_hsplit`）改按每卡 `I` 切片的 1×128 组量化（576 = 4 × 128 + 64，f32 组 scale），FP8 与 5 个组 scale 按紧凑行写穿进 H 切的落地槽（行距 624 B），每个 WG 写完给本块所在段计数加 1（标签再加 `_h`，[3.5 E2](#e2-stream-档的-h-切)）；`w2h_only` 的 DS AR 层过 decode 档的批（M ≥ 17，捕获里 ≥ 10）也走 Ⓠ，但按行 scale（同 `row_quant_fp8`）、按路由行写进 4 张卡的落地区（标签 `_q_h_ar`：WG 的 64 个通道经 LDS 拼成每行 64 B 一次写本卡与 3 张对端卡，行 scale 由 WG 0 写成 16 B，数据即旗，不计段，[3.5 E3](#e3-ar-层-stream-档的-h-切w2h_only)）。
- **输入 → 输出**：`xq` FP8 `[M, H]`、`xs`、排序行 → f32 `mid` `[M, TOPK, I]`（Ⓠ：FP8 `mq` `[M·TOPK, I]` 与行 scale `ms`，与 `row_quant_fp8` 逐位相同；`_h`：落地槽 `[行, 624]` 的 FP8 与 5 个组 scale）；Ⓐ 的 `xq` 是本卡 inbox：本卡行整行、其余各卡的行开始时只有首 1 KiB（3.1 A Ⓒ），其余段由各卡本 kernel 的推送 WG 在运行中写进来。
- **任务划分**：

  | 变体 | 用在哪 | 每 CU 几个 WG（受什么限） | 寄存器 → 每 SIMD 最多几个 wave | LDS / WG | WG tile | wave 数 | wave / SIMD（每个 WG → 满载） | 排布 | 每个 wave 管什么 |
  |---|---|---|---|---|---|---|---|---|---|
  | 块 16 | #4–#10 里每 expert 行数最少的一档：Qwen、MTP | 7（寄存器）；Qwen TP4 的 5 wave WG 5 | 65–70 → 7 | 4.1–8.6 KiB | 16 行 × 64 个通道（gate、up 各 64 个），走完整个 K | 4（Qwen TP4 为 5） | 1 → 7 | 1×4 | 一个 16 通道的 gate 块与同通道的 up 块 |
  | 块 32 | 中间一档 | 5（寄存器；Qwen TP2 6）；Qwen TP4 的 5 wave WG 4 | 82 → 5（Qwen TP2 78 → 6） | 8.1–8.6 KiB | 32 行 × 64 个通道 | 同上 | 1 → 5 / 6 | 同上 | 同上 |
  | 块 64 | 行数最多的一档 | 4（寄存器，也受 LDS） | 126–128 → 4 | 16 KiB | 64 行 × 64 个通道 | 4 | 1 → 4 | 同上 | 同上 |
  | 块 16 / 32 / 64（16 B 布局） | Pro：TP8 M 23–3584、DP8 `M_r` 3–352；DS：TP4 M 17–2816（CUDA graph 捕获里 10 起，1.4）、DP4 `M_r` 5–400 | Pro 7（也受 LDS）/ 5 / 4（也受 LDS）；DS 块 16 为 6 | Pro 72 → 7（溢出 4 个）/ 86 → 5 / 126 → 4；DS 块 16 76 → 6（`TUNE` 的 `stream_gateup_waves`；按 7 编溢出 4 个、慢 6–10%）、块 64 128 → 4（溢出 1 个） | 8.1 / 8.1 / 16 KiB | 16 / 32 / 64 行 × 64 个通道 | 4 | 1 → 7 / 5 / 4（DS 块 16 为 1 → 6） | 同上 | 同上，gate、up 各一条累加链（不成对，2.2） |
  | 块 64 + Ⓐ（16 B 布局） | DS DP4 `M_r` 401–864 | 4（寄存器，也受 LDS） | 128 → 4（溢出 7 个；8 B 布局时 18 个） | 16 KiB | 同块 64 | 4 | 1 → 4 | 同上 | 计算 WG 同块 64；推送 WG 的 wave i 管本 WG 行段里的第 i、i+4、… 行 |

  - grid = (`I`/64, 排序块上界)：x 维 = 64 通道一组，y 维 = 排序块（按上界发、空块一进来就退出）。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M8（块 16，MI308X，80 个 CU） | (5, 88) | 440 | 5.5 | 一轮 |
  | DS M1024（块 32，MI308X） | (9, 564) | 5076 | 63 | 约 13 轮 |
  | Pro TP8 M23 / M48（块 16，MI300X，304 个 CU） | (6, 138) / (6, 288) | 828 / 1728 | 2.7 / 5.7 | 一轮 |
  | Pro TP8 M128（块 32） | (6, 396) | 2376 | 7.8 | 约 1.6 轮 |
  | Pro DP8 `M_r` 256（块 64，`M` 2048） | (6, 570) | 3420 | 11.3 | 约 2.8 轮 |

  - Qwen TP4 块 16 / 32 只覆盖真实的 10 块：2 组 × 5 个 wave。
  - Ⓐ 的 grid = (`I`/64, 排序块上界 + ⌈8/(`I`/64)⌉)：y 维前几行（DS 1 行 9 个 WG）里前 8 个是推送 WG，各管本卡 `M_r` 行的 1/8，编号最小、最先上 CU；其后的 WG 照常计算。
  - `_sh` 变体（shared 并进，3.6 C）：块头读到 expert `E` 时换一份计算体，读预排好的 shared FP8 权重、不解码；shared 块按 XCD 取发射号；其余相同。
  - DS DP4 `M_r` 65–864（TUNE 的 `dp_stream_xcd_chunk`）：routed 块 4 块一组，一组的全部通道格发到同一个 XCD（`_xcd_routed`：发射号 x 优先、轮流发给 8 个 XCD，组号 ≡ XCD；grid 的 routed 块补到 8 × 4 块的整轮，补的块是空块），同一 expert 的相邻块与同一块的各通道组共用一个 L2；原来同一 expert 的相邻块落在相邻 XCD，偏斜路由下多块 expert 的 W 片按块各读一遍。
- **数据放置**：权重直读寄存器，提前 5 个 64-K 步；激活放 LDS 环（两组，每组 2 个或 g 个 64-K 步，见流水线）。
  - Pro、DS 读 16 B 布局（2.1）：仍每个 64-K 步发一条 16 B，偶数步发一个 128-K 块的 gate 行、奇数步发同块的 up 行；指数差字每 4 个 128-K 块一个（gate、up 各一）；激活环不变，读的一侧按 16 B 布局的 K 序取。
- **流水线**（图例见 [3.1 A](#a-dp-入口)）：

```text
激活两种环：① 4 槽环，每槽一个 64-K 步（Qwen 块 16 / 32）
            ② 分组环：每组 g 步、环 = 两组（DS / MTP 块 16 / 32 / 64 的 g = 4 / 2 / 2，Qwen 块 64 的 g = 2）
序言
  每个 wave 把整套小表写进 LDS（块 64 不用表，现算）
  读块头：总行数、本块 expert、各子块的排序行号（每 lane 一个）→ 等
  → 有效子块数 S（尾部全是填充的子块不算；S = 0 退出；每种 S 一份代码）
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  ① 发读 A(0..4) | 发读 W(0..4)（每 4 步多一个指数差字）→ 等 A(0)、A(1) → 写进环槽 0、1 → b
  ② 发读第 0、1 组激活 | 发读 W(0..4) → 等第 0 组 → 写进环的前一半 → b
稳态：每个 64-K 步 k（全展开，每步一个调度区）
  ① 发读 A(k+5)、再发 W(k+5)（激活在前：等激活不连带等后面的权重）
     → 等 A(k+2) → 写进环槽 (k+2) % 4（k−2 用过的槽）
     → 从环读 A(k) | 等 W(k) → 查小表解码 W(k) → 4·S 条 MFMA
     → [k 为奇数] b
  ② 发读：[k 是组首] 第 k/g + 2 组激活；每步 W(k+5)
     → 从环读 A(k) | 等 W(k) → 解码 W(k) → 4·S 条 MFMA
     → [k 是组末] 等第 k/g + 1 组 → 写进环的另一半（上一组读过的那半）→ b
  [S = 4] 解码提前一步：第 k 步的 16 条 MFMA 用上一步解好的 W(k)，每条 MFMA 后插 3 条 VALU 解 W(k+1)（先等 W(k+1)）
  [16 B 布局（Pro、DS）] 第 k 步 = 128-K 块 ⌊k/2⌋ 的前半（k 偶）/ 后半（k 奇）：W(k+5) 是块 ⌊(k+5)/2⌋ 的 gate（k+5 偶）或 up 行
     → 从环读 A：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B（两套 lane 基址预先算好）
     → [k 偶] 等这块的 gate、up → 两个 key 各取一次小表（块 64 现算）
     → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这块的第 2(k%2)、2(k%2)+1 条，两条链）
     [S = 4] 同样提前一步解，MFMA 按子块在外排（每个子块的 A 用完即可释放）
收尾
  发读 xs（每个子块一个 token）与本 wave 16 个通道的 gate / up 通道因子 | 交换一半累加器（lane l 与 l^32）
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid（填充行写到缓冲外，丢弃）
  [16 B 布局（Pro、DS）] 不交换：lane 16q + t 的两条链就是第 4q..4q+3 个通道的 gate、up（排序行 t）
  [Qwen TP4 跳过补零] 管最后几个实块的 wave 顺带把对应的补零块写 0
  [Ⓠ] 主循环前：发读本块的到达计数（系统级读；本次调用里计数只在本代之内变，主循环后才用）
  [Ⓠ] 不写 f32：每行在本 wave 16 个通道上的行最大字（maxnum 编码，lane t、t^16、t^32、t^48 交换）
       → b → 经 LDS（激活环已空）合成本 WG 64 个通道的 → wave s 对子块 s 的 16 行原子 max 进本代半区（设备级，越过 L2）→ 等写完 →（S > 1）b
     → wave 0 替本 WG 到达一次（通道组 0 加 17 − G、其余加 1，一代共 16）→ wave 0 等计数到本代起点 + 16（有界等待，超时记 ERR_ENTRY）→ b
     → 读整行最大 → scale = amax / 240（0 → 1）、商同 row_quant_fp8 → 写 FP8（每 lane 4 字节）；通道组 0 写行 scale → [通道组 0] 清下一代的半区
  [Ⓠ 落地槽（_h，H 切）] 按 1×128 组：通道组 2k、2k+1 用组对 k 自己的到达计数与半区（2k 加 15、2k+1 加 1，2k 写组 scale、清下一代的半区），
     尾组的通道组 8 不原子、不等，直接用本 WG 的行最大；FP8 与组 scale（行内字节 I + 4k）按紧凑行写穿进落地槽 → 等写落地 → b → 本块所在段计数 + 1
```

记号：`→` 必要先后；`|` 穿插；「等 X」= 用前等读到达；`b` = WG barrier；`A(k)` / `W(k)` = 第 `k` 个 64-K 步的激活 / 权重读；`S` = 本块的有效子块数；`[条件]` = 只在条件成立时做。

<table>
<thead><tr><th>变体</th><th>用在哪</th></tr></thead>
<tbody>
<tr><td>块 16 / 32 / 64 / 16 B 布局</td><td>#4–#10（入口并进之外）</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · 块 16 / 32 / 64 / 16 B 布局 · 主路径</summary><pre>激活两种环：① 4 槽环，每槽一个 64-K 步（Qwen 块 16 / 32）
            ② 分组环：每组 g 步、环 = 两组（DS / MTP 块 16 / 32 / 64 的 g = 4 / 2 / 2，Qwen 块 64 的 g = 2）
序言
  每个 wave 把整套小表写进 LDS（块 64 不用表，现算）
  读块头：总行数、本块 expert、各子块的排序行号（每 lane 一个）→ 等
  → 有效子块数 S（尾部全是填充的子块不算；S = 0 退出；每种 S 一份代码）
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  ① 发读 A(0..4) | 发读 W(0..4)（每 4 步多一个指数差字）→ 等 A(0)、A(1) → 写进环槽 0、1 → b
  ② 发读第 0、1 组激活 | 发读 W(0..4) → 等第 0 组 → 写进环的前一半 → b
稳态：每个 64-K 步 k（全展开，每步一个调度区）
  ① 发读 A(k+5)、再发 W(k+5)（激活在前：等激活不连带等后面的权重）
     → 等 A(k+2) → 写进环槽 (k+2) % 4（k−2 用过的槽）
     → 从环读 A(k) | 等 W(k) → 查小表解码 W(k) → 4·S 条 MFMA
     → [k 为奇数] b
  ② 发读：[k 是组首] 第 k/g + 2 组激活；每步 W(k+5)
     → 从环读 A(k) | 等 W(k) → 解码 W(k) → 4·S 条 MFMA
     → [k 是组末] 等第 k/g + 1 组 → 写进环的另一半（上一组读过的那半）→ b
  [S = 4] 解码提前一步：第 k 步的 16 条 MFMA 用上一步解好的 W(k)，每条 MFMA 后插 3 条 VALU 解 W(k+1)（先等 W(k+1)）
  [16 B 布局（Pro、DS）] 第 k 步 = 128-K 块 ⌊k/2⌋ 的前半（k 偶）/ 后半（k 奇）：W(k+5) 是块 ⌊(k+5)/2⌋ 的 gate（k+5 偶）或 up 行
     → 从环读 A：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B（两套 lane 基址预先算好）
     → [k 偶] 等这块的 gate、up → 两个 key 各取一次小表（块 64 现算）
     → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这块的第 2(k%2)、2(k%2)+1 条，两条链）
     [S = 4] 同样提前一步解，MFMA 按子块在外排（每个子块的 A 用完即可释放）
收尾
  发读 xs（每个子块一个 token）与本 wave 16 个通道的 gate / up 通道因子 | 交换一半累加器（lane l 与 l^32）
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid（填充行写到缓冲外，丢弃）
  [16 B 布局（Pro、DS）] 不交换：lane 16q + t 的两条链就是第 4q..4q+3 个通道的 gate、up（排序行 t）
  [Qwen TP4 跳过补零] 管最后几个实块的 wave 顺带把对应的补零块写 0
  [Ⓠ] 主循环前：发读本块的到达计数（系统级读；本次调用里计数只在本代之内变，主循环后才用）
  [Ⓠ] 不写 f32：每行在本 wave 16 个通道上的行最大字（maxnum 编码，lane t、t^16、t^32、t^48 交换）
       → b → 经 LDS（激活环已空）合成本 WG 64 个通道的 → wave s 对子块 s 的 16 行原子 max 进本代半区（设备级，越过 L2）→ 等写完 →（S &gt; 1）b
     → wave 0 替本 WG 到达一次（通道组 0 加 17 − G、其余加 1，一代共 16）→ wave 0 等计数到本代起点 + 16（有界等待，超时记 ERR_ENTRY）→ b
     → 读整行最大 → scale = amax / 240（0 → 1）、商同 row_quant_fp8 → 写 FP8（每 lane 4 字节）；通道组 0 写行 scale → [通道组 0] 清下一代的半区
  [Ⓠ 落地槽（_h，H 切）] 按 1×128 组：通道组 2k、2k+1 用组对 k 自己的到达计数与半区（2k 加 15、2k+1 加 1，2k 写组 scale、清下一代的半区），
     尾组的通道组 8 不原子、不等，直接用本 WG 的行最大；FP8 与组 scale（行内字节 I + 4k）按紧凑行写穿进落地槽 → 等写落地 → b → 本块所在段计数 + 1</pre></details></td></tr>
<tr><td>块 64 + Ⓐ</td><td>DS DP4 的 #8 块 64 段（<code>M_r</code> 401–864，<code>dp_stream_ag</code>）</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS DP4（#8，M_r 401–864） · 主路径 + Ⓐ 入口并进</summary><pre>激活两种环：① 4 槽环，每槽一个 64-K 步（Qwen 块 16 / 32）
            ② 分组环：每组 g 步、环 = 两组（DS / MTP 块 16 / 32 / 64 的 g = 4 / 2 / 2，Qwen 块 64 的 g = 2）
序言
  读本次 epoch（入口存回的）与各卡 inbox、旗的地址 ◀Ⓐ
  [推送 WG] 逐段 c = 1 … H/1024 − 1：本 WG 管的本卡行（每 wave 每轮 2 行）读本卡 inbox 的第 c 段 → 等 → 写穿其余各卡 inbox 的同一位置 ◀Ⓐ
    → 等写落地 → b → 线程 0 在其余各卡置旗 S[c][本卡][本 WG] = epoch；推完退出 ◀Ⓐ
  每个 wave 把整套小表写进 LDS（块 64 不用表，现算）
  读块头：总行数、本块 expert、各子块的排序行号（每 lane 一个）→ 等
  → 有效子块数 S（尾部全是填充的子块不算；S = 0 退出；每种 S 一份代码）
  → 搬运的 lane 用跨 lane 置换取它要搬的那一行的 token 号
  ① 发读 A(0..4) | 发读 W(0..4)（每 4 步多一个指数差字）→ 等 A(0)、A(1) → 写进环槽 0、1 → b
  ② 系统级读第 1 段的旗（lane = 来源卡 × 8 + 推送 WG）→ 发读 W(0..4) → 系统级发读第 0、1 组激活 → 等第 0 组 → 写进环的前一半 → b ◀Ⓐ
稳态：每个 64-K 步 k（全展开，每步一个调度区）
  [发第 c 段（c ≥ 1）的第一次激活读之前] 预读的第 c 段旗没齐就有界等待（超时置入口错误位）→ [c 不是末段] 预读第 c+1 段的旗 ◀Ⓐ
  激活都用系统级读 ◀Ⓐ
  ① 发读 A(k+5)、再发 W(k+5)（激活在前：等激活不连带等后面的权重）
     → 等 A(k+2) → 写进环槽 (k+2) % 4（k−2 用过的槽）
     → 从环读 A(k) | 等 W(k) → 查小表解码 W(k) → 4·S 条 MFMA
     → [k 为奇数] b
  ② 发读：[k 是组首] 第 k/g + 2 组激活；每步 W(k+5)
     → 从环读 A(k) | 等 W(k) → 解码 W(k) → 4·S 条 MFMA
     → [k 是组末] 等第 k/g + 1 组 → 写进环的另一半（上一组读过的那半）→ b
  [S = 4] 解码提前一步：第 k 步的 16 条 MFMA 用上一步解好的 W(k)，每条 MFMA 后插 3 条 VALU 解 W(k+1)（先等 W(k+1)）
  [16 B 布局（Pro、DS）] 第 k 步 = 128-K 块 ⌊k/2⌋ 的前半（k 偶）/ 后半（k 奇）：W(k+5) 是块 ⌊(k+5)/2⌋ 的 gate（k+5 偶）或 up 行
     → 从环读 A：K 段 g 读环槽 2⌊k/2⌋ + ⌊g/2⌋ 的第 2(g%2) + k%2 个 16 B（两套 lane 基址预先算好）
     → [k 偶] 等这块的 gate、up → 两个 key 各取一次小表（块 64 现算）
     → 解 gate、up 各 2 个字 → 4·S 条 MFMA（这块的第 2(k%2)、2(k%2)+1 条，两条链）
     [S = 4] 同样提前一步解，MFMA 按子块在外排（每个子块的 A 用完即可释放）
收尾
  发读 xs（每个子块一个 token）与本 wave 16 个通道的 gate / up 通道因子 | 交换一半累加器（lane l 与 l^32）
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 写 f32 mid（填充行写到缓冲外，丢弃）
  [16 B 布局（Pro、DS）] 不交换：lane 16q + t 的两条链就是第 4q..4q+3 个通道的 gate、up（排序行 t）
  [Qwen TP4 跳过补零] 管最后几个实块的 wave 顺带把对应的补零块写 0
  [Ⓠ] 主循环前：发读本块的到达计数（系统级读；本次调用里计数只在本代之内变，主循环后才用）
  [Ⓠ] 不写 f32：每行在本 wave 16 个通道上的行最大字（maxnum 编码，lane t、t^16、t^32、t^48 交换）
       → b → 经 LDS（激活环已空）合成本 WG 64 个通道的 → wave s 对子块 s 的 16 行原子 max 进本代半区（设备级，越过 L2）→ 等写完 →（S &gt; 1）b
     → wave 0 替本 WG 到达一次（通道组 0 加 17 − G、其余加 1，一代共 16）→ wave 0 等计数到本代起点 + 16（有界等待，超时记 ERR_ENTRY）→ b
     → 读整行最大 → scale = amax / 240（0 → 1）、商同 row_quant_fp8 → 写 FP8（每 lane 4 字节）；通道组 0 写行 scale → [通道组 0] 清下一代的半区
  [Ⓠ 落地槽（_h，H 切）] 按 1×128 组：通道组 2k、2k+1 用组对 k 自己的到达计数与半区（2k 加 15、2k+1 加 1，2k 写组 scale、清下一代的半区），
     尾组的通道组 8 不原子、不等，直接用本 WG 的行最大；FP8 与组 scale（行内字节 I + 4k）按紧凑行写穿进落地槽 → 等写落地 → b → 本块所在段计数 + 1</pre></details></td></tr>
</tbody>
</table>

<details><summary>Ⓐ 入口并进 · DS DP4 的 #8 块 64 段（`M_r` 401–864，TUNE 的 `dp_stream_ag`）：入口只发每行首 1 KiB（3.1 A Ⓒ），其余 4 段由本 kernel 前置的 8 个推送 WG 边算边推；计算 WG 每段第一次读激活前等这一段的旗</summary>

```diff
  序言
+   读本次 epoch（入口存回的）与各卡 inbox、旗的地址
+   [推送 WG] 逐段 c = 1 … H/1024 − 1：本 WG 管的本卡行（每 wave 每轮 2 行）读本卡 inbox 的第 c 段 → 等 → 写穿其余各卡 inbox 的同一位置
+     → 等写落地 → b → 线程 0 在其余各卡置旗 S[c][本卡][本 WG] = epoch；推完退出
  …
-   ② 发读第 0、1 组激活 | 发读 W(0..4) → 等第 0 组 → 写进环的前一半 → b
+   ② 系统级读第 1 段的旗（lane = 来源卡 × 8 + 推送 WG）→ 发读 W(0..4) → 系统级发读第 0、1 组激活 → 等第 0 组 → 写进环的前一半 → b
  稳态：每个 64-K 步 k（全展开，每步一个调度区）
+   [发第 c 段（c ≥ 1）的第一次激活读之前] 预读的第 c 段旗没齐就有界等待（超时置入口错误位）→ [c 不是末段] 预读第 c+1 段的旗
+   激活都用系统级读
```

</details>

- **关键设计**：权重不经 LDS、每个 wave 直读且只读一遍，激活全 WG 读一次经 LDS 共享：这一档在 R44 时是 prefill 的 0.93×（Qwen TP2）。DS DP4 块 64 段把入口的行汇集挑进这个 kernel（Ⓐ）：行边算边到，入口里整行传输的时间只剩首段，整层快 2.3–3.9%（同窗 ×3，5 个窗口）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- Qwen TP4 的 5 wave WG 每 CU 块 16 放 5 个、块 32 放 4 个。小表在 LDS（块 64 现算）。
- **提前 5 步**：在现在的编译产物上轮流跑 3–6 步、比 kernel 耗时（2 轮，7 个 stream case，probe6），5 是唯一没有一处慢 ≥ 1% 的取值。
  - 6 步多 0–6 个寄存器：Qwen TP2 块 64（M2048）128 → 132、每 SIMD 4 → 3 个 wave，慢 4.6%；Qwen TP4 块 16（M256，5 wave 的 WG）每 CU 5 → 4 个 WG，慢 1.9%；其余在 ±0.8% 内。
  - 4 步少 4–8 个：Qwen TP4 块 16 每 CU 5 → 6 个 WG，快 1.6%；Qwen TP2 块 32（M1024）每 SIMD 6 → 7 个 wave，却慢 1.2%（块 32 上提前量比占用要紧）。按形状细调可再快 1.6%，要加派发规则，没做（probe6）。
  - 3 步：Qwen TP2 块 32 慢 2.1%；DS / MTP 块 16 每次搬 4 步激活，提前量不能小于 4。
  - 7 步：除 DS / MTP 块 32（仍 5 个 wave）外每种块都掉一档，没测。
- 激活读排在权重读前：读计数按发出顺序数，等激活时不必连带等后面的权重。
- 每 2 步一次 barrier（比每步一次快约 1%），它同时保护两件事：这 2 步写进环的激活在下 2 步读之前落地；上 2 步对环的读在槽被重写之前完成。4 槽环里每个槽的生命周期（b 只在奇数步末）：

  ```text
  环槽 k % 4   | 步 k−2           | 步 k−1  | 步 k             | 步 k+1  | 步 k+2
  k 为偶数     | 写 A(k)          | 步末 b  | 读 A(k)          | 步末 b  | 写 A(k+4)
  k 为奇数     | 写 A(k) · 步末 b |         | 读 A(k) · 步末 b |         | 写 A(k+4)
  ```

  写与读之间、读与下次写之间各隔一个 b；分组环同理、以组为单位：组内读环的一半，组末写另一半再 b。
- 每个 64-K 步（stream Down 是每一对）自成一个调度区：读、写环与 barrier 都留在本步，编译器不能跨步挪动（单独的收益依据未记录）。
- 块 64 的激活每次搬两个 64-K 步：一行 128 B 正好一条 cache line；只搬半条时，半条的请求堵在访存队列里、挡住后面的权重读。
- 块 64 的小表改现算：LDS 恰好 16 KiB，每 CU 4 个 WG 而不是 3 个：0.88–0.97×。
- `H ≥ 5120`：每 lane 一次读 16 B 激活、覆盖几步（块 16 每 4 步、块 32 每 2 步一次），而不是每步读 4 / 8 B。
- **提前解码**：4 个子块时，每步 16 条 MFMA 盖得住两行 36 条解码 VALU，就在第 `k` 步的 MFMA 之间解第 `k+1` 步，每条 MFMA 后插 3 条 VALU（VALU 与 MFMA 同发的比例 46% → 70%）。子块少时解码 VALU 是瓶颈，各步自己解（提前解码多占 8 个寄存器）。
- 权重非临时读（读一次就不再用）：Gate/Up 快 10–24%。
- 跳过补零（Qwen TP4 块 16 / 32 只覆盖 10 个真实块：从 4 个 wave 起取最少能整除块数的个数，即 5 个）：stream M16–512 0.90–0.96×。块 64 照算补零的 12 块（3 组 × 4 个 wave）：一次搬两个 64-K 步的激活（8 KiB）分不匀给 5 个 wave。
- **试过 Gate/Up 收尾直接量化，不用**：收尾经 LDS 汇总整行最大值、直接写 FP8，省掉 ③；为凑齐整行，一个 WG 的 4 个 wave 覆盖全部 `I`，累加器多（寄存器 218–236 个、每 SIMD 2 个 wave）。
  - 适用条件（块 > 16、`H < 4096`、累加器 `8·(I/64)·(BM/16)` ≤ 96 个寄存器、补零的 `I` 只从块 64 起）只剩 Qwen TP2 块 32、TP4 块 64：`H ≥ 4096` 时普通版 + 行量化快（0.8×）；Qwen TP4 块 32 跳过补零的普通版 + 行量化是它的 0.97–0.99×。
  - 这两处普通版 + 行量化也快 1.6% / 1.9%（M1024 / M2048，提交信息）：省下的行量化抵不过占用的损失（推断）。
- **Pro 的 16 B 布局**（2.1；编译产物计数与同窗轮换实测）：
  - 每 128 K 读 2 条 dwordx4、取 2 次表（8 B 是 4 次）：LDS 读块 16 / 32 从 336 / 784 条降到 224 / 560 条；收尾不交换，`ds_bpermute` 块 16 / 32 / 64 从 5 / 14 / 48 条降到 1 / 2 / 8 条（剩下的都在搬运行号的置换里）；每 16 个 FP4 的解码类 VALU 15.2 / 15.2 / 18.2 → 14.7 / 14.7 / 16.2 条。
  - 块 64 的 MFMA 按子块在外排：按原顺序 130 个寄存器（每 SIMD 3 个 wave），强制 4 个 wave 则溢出 3 个；改后 126 个、4 个 wave、不溢出。
  - up 行比 gate 晚一步发，up 的实际提前量只有 4 步：试过块 32 / 64 提前 6 步，同窗 30 例与 5 步没有差别（stream Gate/Up 对 8 B 的几何均值 1.000 / 0.998×），块 32 多 6 个寄存器，保留 5 步。
  - 实测（对 `38c6f3a027` 的 8 B 布局同窗轮换 3 轮，kernel 耗时中位）：15 例 0.99–1.01×、几何均值 1.00×（按同 log 的 a8w4_ptpc 归一也是 1.00×）；块 16 / 32 在 3.7–4.35 TB/s（峰值 70–82%、可达 81–96%），块 64 在 3.45 TB/s（65% / 76%）。读已接近可达，解码与取表省下的指令换不来时间。
  - 线程跟踪（单卡、一个 CU，满负荷 wave 的中位；块 16 M23 / 块 32 M128）：每 wave 的 VMEM 读条数两种布局相同（174 / 203 条），LDS 指令 370 → 254 / 398 → 282，VALU 少 4%；块 32 等 vmcnt 13.9 → 14.1%、发不出 VMEM 63.6 → 65.6%：时间都在读（上一条）。
- LDS：激活环两组 × 每组 2 或 g 个 64-K 步，按 [子块][行][64 B] 排，行内 16 B 块按行号异或换位（换位理由与是否无冲突依据未记录）；小表（块 64 现算）。
- **入口并进（Ⓐ）**（同窗 ×3、整层、对现状；逐 kernel 为同次的 `--kernels`）：
  - 为什么推在 Gate/Up 里：入口里本卡行的远端写是独占的一段（DS `M_r` 704：整行 96 µs，不传行 42），挑进 Gate/Up 就与 GEMM 重叠；排序只等路由。逐 kernel：入口 96 → 43 µs，Gate/Up 437 → 457 µs（推送与等旗多 20），其余不变。
  - 实测（5 个窗口，各窗中位）：DS `M_r` 512 / 704 0.963–0.965 / 0.961–0.977×（704 随窗口漂移，原因没查）；上界（入口不传行、只计时，输出作废）0.956–0.959 / 0.949–0.954×，剩下的差距在被推送挤慢的 Gate/Up。
  - 推得越猛越慢（`M_r` 704）：16 个推送 WG、每 wave 12 / 8 / 4 行在途 0.997 / 0.989 / 0.974–0.980×，8 个、每 wave 2 行 0.961–0.966×（3 行、或 12 个 WG 相同）；4 个 WG 追不上计算（1.013×）。推断远端写挤占同 CU 上计算 WG 的访存。读计数读写共用，推送每轮的读要连带等上一轮的远端写落地，所以在途行少时推得慢。
  - 入口先发几段（`M_r` 704）：0 段（Gate/Up 从第 0 段起等，两次跨卡等待）比 1 段慢约 0.6%；2 / 3 段 0.970 / 0.983×（入口里的传输不再藏在等路由的时间里）。
  - 激活用系统级读（远端写进来的行不能在 L2 里留旧值），与普通读同窗无差别（0.977 / 0.979×）。时间探针（Ⓐ 版不推不等、入口传整行）1.000–1.003×：多出的 SGPR 与溢出不是差距来源。
  - 不开的档：DS 块 32（`M_r` ≤ 400）`M_r` 256 0.974–0.977×、128 0.986–0.991×；Pro DP8（7 段，8 个推送 WG 是旗布局的上限）`M_r` 256 / 352 0.973–0.977 / 0.976–0.978×，上界也只 0.960–0.967 / 0.959–0.966×；小批（`M_r` 16–64）慢 0.8–1.4%。都不到 3%，不开。
- **收尾量化（Ⓠ，DS DP4 stream 档，TUNE 的 `dp_stream_qout`）**：
  - 为什么：③ 之前每 token 7 行 f32 `mid`（576 列）写出再读回（`M_r` 512 每次 33 MB 写 + 33 MB 读），再写读一遍 FP8；功耗墙下背靠背时间 ≈ 动态能量 ÷ 约 500 W（定义见 [1.5](#15-功耗墙与两种口径)；能量分解：128–512 每 token 比 hybrid-eval 多 25 µJ，其中 f32 往返约 4 µJ）。Ⓠ 只写 FP8 与行 scale，f32 不出寄存器，③ 不再发射。
  - 一行的 576 列分在同块 G = 9 个通道组 WG 里：各 WG 先把本组的行最大原子 max 进 `qsync`，等同块各 WG 都到再量化自己的列。没有选「最后到的 WG 读回整块再量化」：那要写 f32，省不掉写。
  - 行最大的语义同 `row_quant_fp8` 的 maxnum 链（NaN 输给任何数，全 NaN 才是 NaN）：每 lane 先对自己的 4 个值做 maxnum，再编码成无符号字（全 NaN 为 0，否则 |x| 的位模式 + 1），lane 间、wave 间与原子都按无符号 max 合并（与顺序无关，0 是单位元），读回时 0 还原成默认 NaN。直接比 |x| 位模式（NaN 压过 inf，`_abs_bits_max`）在含 NaN 的行上与 ③ 不同：`test_dp_entry_and_sum_order` 的 3e38 行（SwiGLU 限幅后 gate = −inf → NaN）就是这样抓到的。
  - 前进性：WG 只等同块的其它通道组；它们发射号相邻（RXCD 时同一 XCD 上相邻），按发射号顺序派发，最早未完成的块的成员都已上 CU，不会互等；等待有界（层的 `limit`，超时记 ERR_ENTRY，计数照常前进）。
  - 同步字（`qsync`，每块 `QSYNC_WORDS` = 160 个字，跨调用沿用，层里第一次用时 `torch.zeros`、按倍数增长且旧的保留：捕获的 graph 记住的是地址）：到达计数独占一个 128 B 行，之后是两个 64 字的行最大半区。每代（块的一次使用）G 个 WG 各到达一次，通道组 0 加 17 − G、其余加 1，一代正好加 16：主循环前读到的计数 & ~15 就是本代起点，第 4 位是本代用的半区（32 位回绕也连续），通道组 0 在收尾最后清下一代的半区（不在等待链上）。所以不需要离开计数，也不需要最后一个 WG 清零。S = 1 时只有 wave 0 做原子，它等自己的原子写完就到达，不设 barrier。
  - 原子与读：设备级原子 max（不带缓存位：实测设备级原子全部越过 L2、在内存侧执行）与系统级计数（sc1）；系统级读计数与行最大。系统级 max 会被展开成 CAS 循环，所以不用。
  - 试过不行（同窗 off / on 臂逐 kernel）：每个 wave 各到达、各离开（每块 9·S + 36 次系统级原子），计数字按块连续存放（16 块挤一个 64 B 行），最后离开的 wave 清零——GateUp 多 74 / 121 / 112 / 146 µs（`M_r` 8 / 32 / 128 / 512，1.62 / 1.49 / 1.38 / 1.32×），同窗对 M7 bench 1.18–1.34×、背靠背 1.09–1.17×：同一行上的原子与轮询排队。改成现在的做法后 GateUp 只多 3.0 / 5.9 / 6.6 / 3.6 µs，约是 原子确认 → 轮询 → 读行最大 三次往返。
  - 编译：块 16 / 32 VGPR 76 / 88（块 32 原 86，每 SIMD 仍 5 个 wave）、块 64 + Ⓐ 128（溢出 7 个，与原来相同）；Ⓠ 关时各变体与 `row_quant_fp8` 的 ISA 与 M7 逐字相同。
  - **落地槽版按 1×128 组（`_h`，M17；P25 探测、L50 上线）**：stream 档 H 切的 Down H 读 w2h（3.5 E2），w2h 每行只有一个整 `K` 的通道因子，按片的行 scale 不能再与片自己的通道因子相乘，所以 `mid` 按每卡 `I` 切片的 1×128 组量化（同 3.4 E 的 down_lm G128）。同块的 9 个通道组 WG 里 2k、2k+1 共用组 k 的行最大：各用组对自己的到达计数与半区（每块 4 组对 × 160 字，层私有，与行版的同步字分开放），2k 加 15、2k+1 加 1，一代仍凑 16；尾组只有 64 通道，通道组 8 用本 WG 的行最大、不原子不等。组 scale 写在行内字节 `I` + 4k，行距 624 B（3.5 E2）。编译：块 32 VGPR 86、LDS 8320 B，块 64 + Ⓐ 128、溢出 4 个（与行版相同）；ISA 与 P25 探针的完整版逐字相同。逐 kernel（P25，4 进程中位，对行版）0.982–1.000：每组只 2 个 WG 同步、尾组 WG 不同步。
  - 实测（同窗对单独发 `row_quant_fp8` 3 轮）：`M_r` 8–512 bench 0.998–1.004；背靠背（持续窗）128 / 256 / 512 0.992 / 0.983 / 0.989、能量 0.986 / 0.972 / 0.980，8–64 持平（8 的背靠背受主机下发限，少一次 launch 0.94–0.97）。GateUp 本身多 3–7 µs，省掉的 `row_quant_fp8` 5–12 µs。

</details>

#### C. prefill 4 wave 版

- **用在哪**：prefill 档（#11、#12）的 ②，路由不到持久化门槛时用（否则换 D），标签 `a8w4_gateup_prefill_bm64_bn128_tk128`。
- **输入 → 输出**：`xq` FP8 `[M, H]`、`xs`、64 行一块的排序行 → bf16 `mid` `[M, TOPK, I]`。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>4 wave 版</td><td>#11、#12，路由数低于持久化门槛：Qwen、MTP</td><td>4（寄存器，也受 LDS）</td><td>128（钉住）→ 4</td><td>16 KiB</td><td>64 行 × 128 个通道（64 gate + 64 up），K 每步 128，只算有效行</td><td>4</td><td>1 → 4</td><td>1×4</td><td>64 行 × (16 gate + 16 up)</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen / MTP（#11、#12） · 主路径</summary><pre>序言
  读总行数（本块越界就整块退出）| 读本块 expert id
  本块 64 个排序行号 → LDS → b
  各线程取输出行号（收尾用）与激活行号；按第 16 / 32 / 48 行是否填充定有效行数 16 / 32 / 48 / 64
    → b（这块 LDS 让给激活缓冲）
  发读 A(0)、W(0) → 等齐
  → 发读 W(1)（W 槽 1）→ A(0) 写入 LDS 缓冲 0 → [H ≤ 2560] 发读 A(1)（A 槽 1）
  → 解码 W(0) 前半 → b
稳态：每个 K-tile k（W 槽、LDS 缓冲按 k % 2 轮换）；下面是有效行数 64、H ≤ 2560 的排法，
     一个 K-tile 32 条 MFMA：前半第 1–16 条、后半第 17–32 条
  前半（不发全局读）
    从 LDS 读 A(k,0)
    → 交错：MFMA(k,0)
            | 解码 W(k,1)
            | 从 LDS 读 A(k,1)（每隔一条 MFMA 读一条：第 2 / 4 / 6 / 8 条后）
  后半
    交错：MFMA(k,1)
        | 第 17、18 条后发读 W(k+2) 进 W(k) 的槽（W(k,1) 已在前半解码完）
        | 等 W(k+1) → 解码 W(k+1,0)
        | 第 25、26 条后发读 A(k+2) 进 A 槽 k%2（[k 偶数] 第 25 条后先发 W(k+2) 的指数差字）
        | 等 A(k+1) → 写入另一块 LDS（最后两条 MFMA 旁）
    → b
  有效行数 16 / 32 / 48（一个 K-tile 8 / 16 / 24 条 MFMA）或 H &gt; 2560 时，全局读改在：
    前半开头 1–2 条 MFMA 后发激活读（H &gt; 2560 发 A(k+1)：只有一个 A 槽，同阶段末写进 LDS）；
    后半开头连着发 W(k+2) 与 [k 偶数] 指数差字
  [16 B 布局（Pro、DS）] W(k) = gate、up 各一条 16 B，W(k,i) 是两条各自的第 2i、2i+1 个字；[k 偶数] 的指数差字 gate、up 各一个，
    小表取它的第 k % 4 个字节（K-tile 号在循环里是变量：字节选择子由标量算）；A(k+1) 的读发在阶段最前、用调度栅栏隔开
收尾
  发读通道因子（gate、up）与各输出行的 xs | 交换一半累加器（16 B 布局（Pro、DS）不交换：gate、up 同通道本来在同一 lane）
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 舍入 bf16 → 按输出行号写 mid</pre></details></td></tr>
<tr><td>4 wave 版（16 B 布局）</td><td>Pro：TP8 M 3585–16383、DP8 <code>M_r</code> 353–2047；DS：TP4 M 2817–16383、DP4 <code>M_r</code> 865–1408（不建 H 切的层 705–1695）</td><td>同上</td><td>128（钉住；Pro 不溢出，DS 依据未记录）→ 4</td><td>16 KiB</td><td>同上</td><td>4</td><td>1 → 4</td><td>1×4</td><td>同上，gate、up 各一条累加链</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro / DS（#11、#12） · 主路径</summary><pre>序言
  读总行数（本块越界就整块退出）| 读本块 expert id
  本块 64 个排序行号 → LDS → b
  各线程取输出行号（收尾用）与激活行号；按第 16 / 32 / 48 行是否填充定有效行数 16 / 32 / 48 / 64
    → b（这块 LDS 让给激活缓冲）
  发读 A(0)、W(0) → 等齐
  → 发读 W(1)（W 槽 1）→ A(0) 写入 LDS 缓冲 0 → [H ≤ 2560] 发读 A(1)（A 槽 1）
  → 解码 W(0) 前半 → b
稳态：每个 K-tile k（W 槽、LDS 缓冲按 k % 2 轮换）；下面是有效行数 64、H ≤ 2560 的排法，
     一个 K-tile 32 条 MFMA：前半第 1–16 条、后半第 17–32 条
  前半（不发全局读）
    从 LDS 读 A(k,0)
    → 交错：MFMA(k,0)
            | 解码 W(k,1)
            | 从 LDS 读 A(k,1)（每隔一条 MFMA 读一条：第 2 / 4 / 6 / 8 条后）
  后半
    交错：MFMA(k,1)
        | 第 17、18 条后发读 W(k+2) 进 W(k) 的槽（W(k,1) 已在前半解码完）
        | 等 W(k+1) → 解码 W(k+1,0)
        | 第 25、26 条后发读 A(k+2) 进 A 槽 k%2（[k 偶数] 第 25 条后先发 W(k+2) 的指数差字）
        | 等 A(k+1) → 写入另一块 LDS（最后两条 MFMA 旁）
    → b
  有效行数 16 / 32 / 48（一个 K-tile 8 / 16 / 24 条 MFMA）或 H &gt; 2560 时，全局读改在：
    前半开头 1–2 条 MFMA 后发激活读（H &gt; 2560 发 A(k+1)：只有一个 A 槽，同阶段末写进 LDS）；
    后半开头连着发 W(k+2) 与 [k 偶数] 指数差字
  [16 B 布局（Pro、DS）] W(k) = gate、up 各一条 16 B，W(k,i) 是两条各自的第 2i、2i+1 个字；[k 偶数] 的指数差字 gate、up 各一个，
    小表取它的第 k % 4 个字节（K-tile 号在循环里是变量：字节选择子由标量算）；A(k+1) 的读发在阶段最前、用调度栅栏隔开
收尾
  发读通道因子（gate、up）与各输出行的 xs | 交换一半累加器（16 B 布局（Pro、DS）不交换：gate、up 同通道本来在同一 lane）
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 舍入 bf16 → 按输出行号写 mid</pre></details></td></tr>
</tbody>
</table>

  - grid = (`I`/64, 排序块上界)：x 维 = 64 个通道一组，y 维 = 排序块；按 XCD 分块时（`H ≥ 5120` 且路由 ≥ 16384，见折叠）改成一维、个数取整到「XCD 数 × 通道组数」的倍数。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M4096（MI308X，80 个 CU） | (5, 1208) | 6040 | 约 75 | 约 19 |
  | DS M2048（MI308X） | (9, 570) | 5130 | 约 64 | 约 16 |
  | Pro TP8 M4096 / DP8 `M_r` 512（MI300X，304 个 CU；一维） | (4608) | 4608 | 约 15 | 约 3.8 |

- **数据放置**：激活按 token 号从 `xq` 取进寄存器，再写进 LDS 双缓冲（每次一个 K-tile），提前 2 个 K-tile（`H ≤ 2560`；有效行数 64 时在阶段后半才发）或 1 个；权重 gate 行与同通道 up 行成对直读寄存器，两槽轮换、提前 2 个 K-tile。
  - Pro、DS 读 16 B 布局（2.1）：一个 K-tile 正好一个 128-K 块，gate、up 各一条 16 B（不成对）；指数差字每 4 个 K-tile 一个（gate、up 各一），偶数 K-tile 读、奇数 K-tile 复制；激活的读法不变（MMA 的 K 序本来就让 K 段 `g` 在一个 K-tile 里取一个 32-K 组，2.2）。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；`A(k)`、`W(k)` = 第 `k` 个 K-tile 的激活、权重，`A(k,i)`、`W(k,i)` = 它的第 `i` 个 64-K 半步）：

```text
序言
  读总行数（本块越界就整块退出）| 读本块 expert id
  本块 64 个排序行号 → LDS → b
  各线程取输出行号（收尾用）与激活行号；按第 16 / 32 / 48 行是否填充定有效行数 16 / 32 / 48 / 64
    → b（这块 LDS 让给激活缓冲）
  发读 A(0)、W(0) → 等齐
  → 发读 W(1)（W 槽 1）→ A(0) 写入 LDS 缓冲 0 → [H ≤ 2560] 发读 A(1)（A 槽 1）
  → 解码 W(0) 前半 → b
稳态：每个 K-tile k（W 槽、LDS 缓冲按 k % 2 轮换）；下面是有效行数 64、H ≤ 2560 的排法，
     一个 K-tile 32 条 MFMA：前半第 1–16 条、后半第 17–32 条
  前半（不发全局读）
    从 LDS 读 A(k,0)
    → 交错：MFMA(k,0)
            | 解码 W(k,1)
            | 从 LDS 读 A(k,1)（每隔一条 MFMA 读一条：第 2 / 4 / 6 / 8 条后）
  后半
    交错：MFMA(k,1)
        | 第 17、18 条后发读 W(k+2) 进 W(k) 的槽（W(k,1) 已在前半解码完）
        | 等 W(k+1) → 解码 W(k+1,0)
        | 第 25、26 条后发读 A(k+2) 进 A 槽 k%2（[k 偶数] 第 25 条后先发 W(k+2) 的指数差字）
        | 等 A(k+1) → 写入另一块 LDS（最后两条 MFMA 旁）
    → b
  有效行数 16 / 32 / 48（一个 K-tile 8 / 16 / 24 条 MFMA）或 H > 2560 时，全局读改在：
    前半开头 1–2 条 MFMA 后发激活读（H > 2560 发 A(k+1)：只有一个 A 槽，同阶段末写进 LDS）；
    后半开头连着发 W(k+2) 与 [k 偶数] 指数差字
  [16 B 布局（Pro、DS）] W(k) = gate、up 各一条 16 B，W(k,i) 是两条各自的第 2i、2i+1 个字；[k 偶数] 的指数差字 gate、up 各一个，
    小表取它的第 k % 4 个字节（K-tile 号在循环里是变量：字节选择子由标量算）；A(k+1) 的读发在阶段最前、用调度栅栏隔开
收尾
  发读通道因子（gate、up）与各输出行的 xs | 交换一半累加器（16 B 布局（Pro、DS）不交换：gate、up 同通道本来在同一 lane）
  → 等 → × 通道因子 × xs →（限幅）→ SiLU(gate)·up → 舍入 bf16 → 按输出行号写 mid
```

记号：`→` 必要先后；`|` 穿插、不定精确顺序；「等 X」= 用前等 X 到达；`b` = WG barrier；`A(k)` / `W(k)` = 第 `k` 个 K-tile 的激活 / 权重（`A(k,i)`、`W(k,i)` = 它的第 `i` 个 64-K 半步）；`[条件]` = 只在条件成立时做。

- **关键设计**：两块 LDS 缓冲每阶段只读当前块、只写另一块，每个 K-tile 一次 barrier 同时保护读与写；`mid` 写 bf16，行量化读的字节减半（是写 f32 `mid` 时的 0.66–0.80×）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

**tile 为什么是 64 行 × 128 通道 × 128 K**（沿用单卡 op 在路由多时的选择）：
- 64 行 = 一个排序块；128 通道 = 4 个 wave × (16 gate + 16 up)，同号的 gate / up 在 lane `l` 与 `l ^ 32` 之间收尾交换（2.2）。
- K-tile 128 = 两个 64-K 半步：LDS 双缓冲 2 × 64 行 × 128 B = 16 KiB，与钉住的 128 个寄存器一起把每 CU 定在 4 个 WG。
- 单卡 op 在路由少时用 256 的 K-tile（LDS 32 KiB）；TP 进 prefill 档时路由一定多，那个分支走不到，已删。
- 更大的 tile 评估过、放不下（提交信息）：256 通道约要 330 个寄存器，`I` 320 / 192 / 576 还要补零 20% / 33% / 11%；128 行约要 300 个寄存器、LDS 64 KiB，且一项要同一 expert 的两个排序块。
- 其余组合在 TP 的形状上没有实测。

**为什么每个 K-tile 只要一次 barrier**（LDS 两块缓冲的生命周期）：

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
  - 前半发 `A(k+2)`：两条读多占 8 个寄存器、活到阶段末；奇数 K-tile 阶段的前半本来就比偶数阶段多占约 3 个，按图穿插要 129 个、超过 128。
  - 超过时编译器把这一阶段退回源码顺序：读与解码成块排在 MFMA 之后，还溢出 5 个寄存器；读挪到后半，两个阶段都按图穿插、不溢出。
  - 代价：`A(k+2)` 从发出到必须到齐约 1.2 个阶段，前半发读约 1.5 个（访存计数按发出顺序，下一阶段后半等 `W(k+2)` 时连带等它）。
  - 程序里先写 `W(k+2)` 的读、后写 `A(k+2)` 的读：调度提示按程序顺序把读分到各个位置。试过只挪奇数阶段的读：不再退回，但溢出 8–17 个寄存器。
  - 有效行数 16 / 32 / 48 与 `H > 2560` 在前半发读没有被退回、按图穿插，所以不挪，激活提前得更多。
- 占用钉在 4 wave：放开时编译器用 132 个寄存器、每 SIMD 3 个 wave，更慢（幅度依据未记录）。钉住后 8 B 布局在 `H` 5120（MTP）仍溢出：编译产物里每 lane 12 B 写到 scratch；Qwen 不溢出；DS 的 16 B 布局依据未记录。
- 只算有效行（向上取整到 16），激活仍按 32 行一趟搬进 LDS；收尾每 lane 写 8 B，填充行的写落在缓冲外、被丢弃。
- 两个 K-tile 共用一个指数差字（只在偶数 K-tile 读）；每个 128-K 步内重排 K，每步只建一张小表（2.2）。Pro 的 16 B 布局一个字管 4 个 K-tile，仍每个偶数 K-tile 读（`k % 4 = 2` 时重读同一个字），循环不必按 4 个 K-tile 展开。
- **Pro 的 16 B 布局**：gate、up 各一条累加链，收尾不交换（不再 `_unpair`）；钉住 128 个寄存器时不再溢出（8 B 布局溢出 2 个、scratch 12 B）；每 16 个 FP4 的解码 VALU 不变（18 条），每 2 个 K-tile 的全局读 9 → 10 条（指数差字 gate、up 各一条 dword，8 B 是一条 dwordx2）。
  - `A(k+1)` 的读要用调度栅栏排在阶段最前：按「前半开头发激活读」的分组提示，调度器把第二条激活读排到了阶段末尾、紧挨着把它写进 LDS（`s_waitcnt vmcnt(0)`，整段读延迟露出）。同窗 3 轮：不加栅栏时 TP8 M4096 / DP8 `M_r` 512 是 8 B 的 1.04 / 1.04×（按同 log 的 a8w4_ptpc 归一），加栅栏后 0.99 / 0.99×。
  - 线程跟踪（单卡 M4096、一个 CU，8 B → 16 B）：不加栅栏时等 vmcnt 27 → 32%；加栅栏后 25 → 5%、发不出 VMEM 28 → 48%，两者基本是互相转换；被跟踪的 CU 每条 MFMA 100 → 112 个时钟，与 bench 的持平不符（单 CU、带跟踪开销，以 bench 为准）。
  - 实测（同窗 3 轮）：TP8 M4096 / 8192、DP8 `M_r` 512 / 1024 在 550–580 TFLOPS（峰值 21–22%、可达 48–51%）；对 8 B 归一后 0.98–0.99×、几何均值 0.98×（原始中位 0.99–1.03×：同 log 的 a8w4_ptpc 在这两例一起慢了 3–5%，是窗口漂移）。
- 按 XCD 分块（`H ≥ 5120` 且路由 ≥ 16384）：grid 改一维，同一排序块的各通道格与同 expert 的相邻块排在同一个 XCD、共用 L2：DS M32768 0.96×。
  - 每块的排序块数：默认 1；DS TP4（`TUNE` 的 `gateup_xcd_chunk`）4 块一组，expert 的第 2 个排序块与第 1 个落在同一个 XCD，W 只读一遍。
  - 依据（L19）：DP4 `M_r` 1024 单卡读 2.02 → 1.81 GB、每次能量 −2.4%。层内同窗配对：
    - DP4 `M_r` 1024：bench 0.999、背靠背 0.992、能量 0.995；
    - TP4 M4096：1.001 / 0.998 / 0.999；
    - TP4 M8192：0.996 / 0.984。
  - 2 块与 8 块相近。重读多半命中 MALL，层内每 GB 只值约 0.03 J。
- `mid` 写 bf16 的代价：多一次舍入（精度守护用例核过误差 ≤ 按行量化 f32 的 1.05 倍）；舍入用 RNE，与 torch 的转换逐位相同；试过在 `Down_tp` 序言里量化：4–5 个列块各量化一遍，`Down_tp` 慢 2–15%。
- LDS：激活双缓冲，一行 = 一个 K-tile 的 128 B，16 B 块按行号异或换位（同 aiter 单卡 FP8 MoE 的 Gate/Up；依据未记录），共 16 KiB。

</details>

#### D. prefill 持久化乒乓版

- **用在哪**：prefill 档（#11、#12）的 ②，路由数 `M·TOPK` 很多时（Qwen ≥ 65536、DS 与 Pro ≥ 98304；DS DP4 的 `Down_tp` 档从 `M_r` 1696 起也用（只有不建 H 切的层走得到；1695 及以下用 4 wave 版，实测不慢于持久化版，1.4；`TUNE` 的 `dp_gateup_persist`）；MTP 不用）替换 C，标签同 C。DS DP4 的 H 切档（#12，`M_r` ≥ 1409，[3.5 E](#e-h-切的全收集与推送)）M7 起默认用 [E](#e-prefill-大行-tile-版h-切) 的大行 tile 版；层的 `HSPLIT_GU_LM` 关时不论路由数都用这里的 Ⓖ 变体（`HSPLIT_G128` 也关时是行 scale 版的 Ⓠ；标签都是 `a8w4_gateup_prefill_bm64_bn128_tk128_q`）：Ⓖ 每项收尾按（行，128 列）组量化，FP8 与组 scale 直接写进全收集的落地槽；Ⓠ 按排序行写 bf16 `mid`，每块 64 行计齐后由固定的组量化进落地槽；③ 都并进这里。
- **输入 → 输出**：同 C，输出与 C 逐位相同（Ⓖ / Ⓠ 的输出是全收集落地槽里的 FP8 与 scale，见各自的折叠）。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>持久化版</td><td>#11，路由数达门槛：Qwen（DS 的 w1 是 16 B 布局，用下一行）</td><td>1，常驻（寄存器）</td><td>195–201 → 2</td><td>32 KiB（每组一套双缓冲）</td><td>一「项」= 一个排序块的 64 行 × 128 个通道（64 gate + 64 up），K 每步 128；两组各做各的项</td><td>8（两组各 4 个）</td><td>2 → 2</td><td>1×4（组内，同 C；每个 SIMD 上两组各一个 wave）</td><td>本组当前项的 64 行 × (16 gate + 16 up)</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen（#11） · 主路径</summary><pre>每组（4 个 wave）：自己一套 LDS 双缓冲（按 K-tile 奇偶轮换）、A 两个寄存器槽、W 四个寄存器槽（按 K-tile % 4 轮换）、
累加器两套（本项一套，上一项那套留着收尾）
序言（每组）
  读总行数 → 本组的项数（按 XCD 静态分；为 0 的组直接结束）
  → 定本组前两项 → 读这两项的 expert id | 读第一项的排序行号 → 各线程的激活行偏移
  → 发读 A(0)、W(0) → 等齐 → A(0) 写入 LDS 缓冲 0
  → 发读第一项的通道因子（给「上一项」的收尾占位）→ 发读 A(1)（A 槽 1）、W(1)（W 槽 1）
  → 解码 W(0) 前半 → 等 LDS 写 → b
  [组 1] 再过一次 b：从此比组 0 晚一个阶段
稳态：每一项（上一项的收尾摊进本项的头 16 个 K-tile）→ 每个 K-tile k（头 16 个展开、中间每 4 个一轮循环、尾 4 个展开）
  内存阶段（优先级 0，不发 VALU）
    [k = 3n+1] 交换上一项第 n 块的半个累加器（16 B 布局（Pro、DS）不交换）
    [尾部头两个 K-tile] 跨 lane 广播本项的行号（第一个）、xs（第二个）
    从 LDS 缓冲 k%2 读 A(k)
    → 等 A(k+1)、W(k+1)（按发出顺序算好的计数：之后发的元数据读、写出不等）
    → A(k+1) 写入 LDS 缓冲 (k+1)%2
      | [k 是本项最后一个] 发读本项的通道因子（下一项收尾用）
      | 发读 A(k+2) 进 A 槽 k%2、W(k+2) 进 W 槽 (k+2)%4
        （16 B 布局（Pro、DS）：gate、up 各一条，(k+2) % 4 = 0 时再发两个指数差字）
        （本项最后两个 K-tile 改发下一项的 A(0) / A(1)、W(0) / W(1)；没有下一项时读 0 字节视图）
      | [k = 2、3、6、9 与尾部第一个 K-tile] 元数据（排在 tile 读之后）：下一项的行号与缓冲、再下一项的 expert、本项的行号与 xs
      | [k = 3n+5] 写出上一项第 n 块
    → b（不等 LDS 写）
  计算阶段（优先级 3）
    等 LDS 读 A(k)（与交换）到达（A(k+1) 的 LDS 写不等）
    → 32 条 MFMA：前半 C += W(k,0)·A(k,0)（上一阶段解好的）、后半 C += W(k,1)·A(k,1)
      其间按 VALU 条数均匀插入：解码 W(k,1)（排在后半之前）→ 解码 W(k+1,0)
        → [k ≤ 12] 上一项收尾的小段
        → [k = 8、12 与尾部头两个 K-tile] 元数据计算
    → 钉住累加器与 W(k+1,0) → 等 A(k+1) 的 LDS 写落地 → 优先级 0 → b
收尾
  [组 0] 补一次 b（配组 1 序言多的那次）
  → 等全部读写 → 最后一项的收尾不再摊：逐块 选数 → 交换 → 拼 gate / up → × 通道因子 × xs →（限幅）→ SiLU·up → bf16 → 写出
     （16 B 布局（Pro、DS）：不选数、不交换，直接 × 通道因子 × xs 起）</pre></details></td></tr>
<tr><td>持久化版（16 B 布局）</td><td>Pro：路由 ≥ 98304（TP8 M ≥ 16384、DP8 <code>M_r</code> ≥ 2048）；DS：AR M ≥ 16384、DP4 <code>M_r</code> ≥ 1696 的 <code>Down_tp</code>（只在不建 H 切的层，<code>dp_gateup_persist</code>）</td><td>同上</td><td>195 → 2</td><td>同上</td><td>同上</td><td>8</td><td>2 → 2</td><td>同上</td><td>同上，gate、up 各一条累加链</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro / DS（#11、#12） · 主路径</summary><pre>每组（4 个 wave）：自己一套 LDS 双缓冲（按 K-tile 奇偶轮换）、A 两个寄存器槽、W 四个寄存器槽（按 K-tile % 4 轮换）、
累加器两套（本项一套，上一项那套留着收尾）
序言（每组）
  读总行数 → 本组的项数（按 XCD 静态分；为 0 的组直接结束）
  → 定本组前两项 → 读这两项的 expert id | 读第一项的排序行号 → 各线程的激活行偏移
  → 发读 A(0)、W(0) → 等齐 → A(0) 写入 LDS 缓冲 0
  → 发读第一项的通道因子（给「上一项」的收尾占位）→ 发读 A(1)（A 槽 1）、W(1)（W 槽 1）
  → 解码 W(0) 前半 → 等 LDS 写 → b
  [组 1] 再过一次 b：从此比组 0 晚一个阶段
稳态：每一项（上一项的收尾摊进本项的头 16 个 K-tile）→ 每个 K-tile k（头 16 个展开、中间每 4 个一轮循环、尾 4 个展开）
  内存阶段（优先级 0，不发 VALU）
    [k = 3n+1] 交换上一项第 n 块的半个累加器（16 B 布局（Pro、DS）不交换）
    [尾部头两个 K-tile] 跨 lane 广播本项的行号（第一个）、xs（第二个）
    从 LDS 缓冲 k%2 读 A(k)
    → 等 A(k+1)、W(k+1)（按发出顺序算好的计数：之后发的元数据读、写出不等）
    → A(k+1) 写入 LDS 缓冲 (k+1)%2
      | [k 是本项最后一个] 发读本项的通道因子（下一项收尾用）
      | 发读 A(k+2) 进 A 槽 k%2、W(k+2) 进 W 槽 (k+2)%4
        （16 B 布局（Pro、DS）：gate、up 各一条，(k+2) % 4 = 0 时再发两个指数差字）
        （本项最后两个 K-tile 改发下一项的 A(0) / A(1)、W(0) / W(1)；没有下一项时读 0 字节视图）
      | [k = 2、3、6、9 与尾部第一个 K-tile] 元数据（排在 tile 读之后）：下一项的行号与缓冲、再下一项的 expert、本项的行号与 xs
      | [k = 3n+5] 写出上一项第 n 块
    → b（不等 LDS 写）
  计算阶段（优先级 3）
    等 LDS 读 A(k)（与交换）到达（A(k+1) 的 LDS 写不等）
    → 32 条 MFMA：前半 C += W(k,0)·A(k,0)（上一阶段解好的）、后半 C += W(k,1)·A(k,1)
      其间按 VALU 条数均匀插入：解码 W(k,1)（排在后半之前）→ 解码 W(k+1,0)
        → [k ≤ 12] 上一项收尾的小段
        → [k = 8、12 与尾部头两个 K-tile] 元数据计算
    → 钉住累加器与 W(k+1,0) → 等 A(k+1) 的 LDS 写落地 → 优先级 0 → b
收尾
  [组 0] 补一次 b（配组 1 序言多的那次）
  → 等全部读写 → 最后一项的收尾不再摊：逐块 选数 → 交换 → 拼 gate / up → × 通道因子 × xs →（限幅）→ SiLU·up → bf16 → 写出
     （16 B 布局（Pro、DS）：不选数、不交换，直接 × 通道因子 × xs 起）</pre></details></td></tr>
<tr><td>持久化版 Ⓖ（H 切，M6）</td><td>#12 的 H 切档：DS DP4 <code>M_r</code> ≥ 1409，层的 <code>HSPLIT_GU_LM</code> 关时（M7 起默认是 E）</td><td>1，常驻（寄存器）</td><td>219 → 2</td><td>41 KiB（每组一套双缓冲 + 部分最大 9 KiB）</td><td>同上；另：一个 WG 的两组同时算同一 128 列组的两个通道组（64 + 64 列）</td><td>8（两组各 4 个）</td><td>2 → 2</td><td>同上</td><td>同上（16 B 布局：gate、up 各一条累加链）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS DP4（#12，M_r ≥ 1409） · 主路径 + Ⓖ 1×128 收尾量化</summary><pre>每组（4 个 wave）：自己一套 LDS 双缓冲（按 K-tile 奇偶轮换）、A 两个寄存器槽、W 四个寄存器槽（按 K-tile % 4 轮换）、
累加器两套（本项一套，上一项那套留着收尾）
序言（每组）
  读总行数 → 本组的项数：XCD 内的项按两块一对排（块 2m 的通道组 0–8、块 2m+1 的通道组 8、0–7），偶数号给组 0、奇数号给组 1， ◀Ⓖ
    同一 WG 的两组同时算同一块的通道组 2k、2k+1（一个 128 列组），或两块各自的通道组 8（64 列，各自成组）； ◀Ⓖ
    两组项数取偶数流的（XCD 项数为奇数时组 1 最后多一项：重复 XCD 的最后一项、不写不计） ◀Ⓖ
  → 定本组前两项 → 读这两项的 expert id | 读第一项的排序行号 → 各线程的激活行偏移
  → 发读 A(0)、W(0) → 等齐 → A(0) 写入 LDS 缓冲 0
  → 发读第一项的通道因子（给「上一项」的收尾占位）→ 发读 A(1)（A 槽 1）、W(1)（W 槽 1）
  → 解码 W(0) 前半 → 等 LDS 写 → b
  [组 1] 再过一次 b：从此比组 0 晚一个阶段
稳态：每一项（上一项的收尾摊进本项的头 16 个 K-tile）→ 每个 K-tile k（头 16 个展开、中间每 4 个一轮循环、尾 4 个展开）
  内存阶段（优先级 0，不发 VALU）
    [尾部头两个 K-tile] 跨 lane 广播本项的行号（第一个）、xs（第二个）
    从 LDS 缓冲 k%2 读 A(k)
    → 等 A(k+1)、W(k+1)（按发出顺序算好的计数：之后发的元数据读、写出不等）
    → A(k+1) 写入 LDS 缓冲 (k+1)%2
      | [k 是本项最后一个] 发读本项的通道因子（下一项收尾用）
      | 发读 A(k+2) 进 A 槽 k%2、W(k+2) 进 W 槽 (k+2)%4
        （16 B：gate、up 各一条，(k+2) % 4 = 0 时再发两个指数差字） ◀Ⓖ
        （本项最后两个 K-tile 改发下一项的 A(0) / A(1)、W(0) / W(1)；没有下一项时读 0 字节视图）
      | [k = 2、3、6、9 与尾部第一个 K-tile] 元数据（排在 tile 读之后）：下一项的行号与缓冲、再下一项的 expert、本项的行号与 xs
      | [k = 3n+2] 上一项第 n 块（16 个 token）各 lane 的部分最大写进 LDS（[块 n][token][两组 × 16 lane]，行距 144 B：b128 读无 bank 冲突） ◀Ⓖ
      | [k = 3n+4] 读回这 16 个 token 两组的 32 个部分最大（另一组晚一个阶段，隔两段才保证写完） ◀Ⓖ
      | [k = 3n+5] 写出上一项第 n 块：FP8 dword 进落地槽的本卡槽（不写 bf16 mid）；组 0（通道组 8：各组）写组 scale ◀Ⓖ
      | [尾部第二个 K-tile] gtid 0 给上一项计一次段计数（各 wave 的写已在第一个 K-tile 的等待里落地；每块 9 次） ◀Ⓖ
    → b（不等 LDS 写）
  计算阶段（优先级 3）
    等 LDS 读 A(k) 到达（A(k+1) 的 LDS 写不等） ◀Ⓖ
    → 32 条 MFMA：前半 C += W(k,0)·A(k,0)（上一阶段解好的）、后半 C += W(k,1)·A(k,1)
      其间按 VALU 条数均匀插入：解码 W(k,1)（排在后半之前）→ 解码 W(k+1,0)
        → [k ≤ 13] 上一项收尾的小段：[k = 3n] 第 n 块 × 通道因子 × xs →（限幅）→ 前 2 个通道 SiLU·up；[k = 3n+1] 后 2 个通道 ◀Ⓖ
          SiLU·up → bf16 → 每 lane 4 个值的 |最大|；[k = 3n+4] 两组的 32 个部分最大取 amax（通道组 8 只取本组） ◀Ⓖ
          → scale = amax / 240（0 → 1）→ FP8 = RN(值 × 1/scale)（1/scale 上限 2^126） ◀Ⓖ
        → [k = 8、12 与尾部头两个 K-tile] 元数据计算
    → 钉住累加器与 W(k+1,0) → 等 A(k+1) 的 LDS 写落地 → 优先级 0 → b
收尾
  [组 0] 补一次 b（配组 1 序言多的那次）
  → 等全部读写 → 最后一项的收尾不再摊（两组项数相同）：逐块 × 通道因子 × xs →（限幅）→ SiLU·up → bf16 → |最大| ◀Ⓖ
     → 各隔一个 b 交换两组的部分最大 → amax → FP8 与组 scale 写进落地槽 → 等齐 → 计一次段计数 ◀Ⓖ</pre></details></td></tr>
<tr><td>持久化版 Ⓠ（H 切，行 scale 回退）</td><td>同上，层的 <code>HSPLIT_G128</code> 关时</td><td>1，常驻（寄存器）</td><td>235 → 2</td><td>32 KiB（每组一套双缓冲）</td><td>同上；另：跑一块最后一个通道组的组量化这块 64 行</td><td>8（两组各 4 个）</td><td>2 → 2</td><td>同上</td><td>同上；量化时 wave w 管块的第 16w..16w+15 行</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS DP4（#12，M_r ≥ 1409） · 主路径 + Ⓠ 按块量化</summary><pre>每组（4 个 wave）：自己一套 LDS 双缓冲（按 K-tile 奇偶轮换）、A 两个寄存器槽、W 四个寄存器槽（按 K-tile % 4 轮换）、
累加器两套（本项一套，上一项那套留着收尾）
序言（每组）
  读总行数 → 本组的项数（按 XCD 静态分；为 0 的组直接结束）
  → 定本组前两项 → 读这两项的 expert id | 读第一项的排序行号 → 各线程的激活行偏移
  → 发读 A(0)、W(0) → 等齐 → A(0) 写入 LDS 缓冲 0
  → 发读第一项的通道因子（给「上一项」的收尾占位）→ 发读 A(1)（A 槽 1）、W(1)（W 槽 1）
  → 解码 W(0) 前半 → 等 LDS 写 → b
  [组 1] 再过一次 b：从此比组 0 晚一个阶段
稳态：每一项（上一项的收尾摊进本项的头 16 个 K-tile）→ 每个 K-tile k（头 16 个展开、中间每 4 个一轮循环、尾 4 个展开）
  内存阶段（优先级 0，不发 VALU）
    [k = 3n+1] 交换上一项第 n 块的半个累加器（16 B 布局（Pro、DS）不交换）
    [尾部头两个 K-tile] 跨 lane 广播本项的行号（第一个）、xs（第二个）
    从 LDS 缓冲 k%2 读 A(k)
    → 等 A(k+1)、W(k+1)（按发出顺序算好的计数：之后发的元数据读、写出不等）
    → A(k+1) 写入 LDS 缓冲 (k+1)%2
      | [k 是本项最后一个] 发读本项的通道因子（下一项收尾用）
      | 发读 A(k+2) 进 A 槽 k%2、W(k+2) 进 W 槽 (k+2)%4
        （16 B 布局（Pro、DS）：gate、up 各一条，(k+2) % 4 = 0 时再发两个指数差字）
        （本项最后两个 K-tile 改发下一项的 A(0) / A(1)、W(0) / W(1)；没有下一项时读 0 字节视图）
      | [k = 2、3、6、9 与尾部第一个 K-tile] 元数据（排在 tile 读之后）：下一项的行号与缓冲、再下一项的 expert、本项的行号与 xs
      | [k = 3n+5] 写出上一项第 n 块（按排序行写 bf16，写穿） ◀Ⓠ
      | [尾部第一个 K-tile] 上一项计入它排序块的项计数 | 读本组待量化块的项计数（尾部第三个 K-tile 判定、写进 LDS，第四个读出） ◀Ⓠ
      | [k = 4] 上一项末量化的块计入它所在段（64 个排序块）的段计数（量化的写已在 k = 1 的等待里落地） ◀Ⓠ
    → b（不等 LDS 写）
  计算阶段（优先级 3）
    等 LDS 读 A(k)（与交换）到达（A(k+1) 的 LDS 写不等）
    → 32 条 MFMA：前半 C += W(k,0)·A(k,0)（上一阶段解好的）、后半 C += W(k,1)·A(k,1)
      其间按 VALU 条数均匀插入：解码 W(k,1)（排在后半之前）→ 解码 W(k+1,0)
        → [k ≤ 12] 上一项收尾的小段
        → [k = 8、12 与尾部头两个 K-tile] 元数据计算
    → 钉住累加器与 W(k+1,0) → 等 A(k+1) 的 LDS 写落地 → 优先级 0 → b
  项末：[待量化块的 9 个项都已计入] 本组量化它的 64 行：wave w 发读第 16w..16w+15 行的 bf16（两半一起发） ◀Ⓠ
    → 每行 |值| 最大 → scale = 最大 / 240 → 商（倒数 + 2 次修正）→ FP8 与 scale 写进落地槽的本卡槽 ◀Ⓠ
  → [本组跑了上一项所在块的最后一个通道组] 它成为本组的待量化块（上一个待量化块还没计齐就先等它计齐、量化：有上限，超时置入口错误位） ◀Ⓠ
收尾
  [组 0] 补一次 b（配组 1 序言多的那次）
  → 等全部读写 → 最后一项的收尾不再摊：逐块 选数 → 交换 → 拼 gate / up → × 通道因子 × xs →（限幅）→ SiLU·up → bf16 → 写出
     （16 B 布局（Pro、DS）：不选数、不交换，直接 × 通道因子 × xs 起）
  → 最后一项计入项计数 → 上一项末量化的块计入段计数 → b ◀Ⓠ
  → 本组的待量化块、[本组跑了最后一项所在块的最后一个通道组] 最后一项的块：等计齐（有上限）→ 量化 → 计入段计数 ◀Ⓠ</pre></details></td></tr>
</tbody>
</table>

  - grid = CU 数取 XCD 数的倍数，常驻一轮；项（排序块 × 通道组）按 XCD 静态分给各组，组 `q` 取第 `q`、`q+G`、… 项（折叠）。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | MI308X（80 个 CU） | (80) | 80 | 1 | 一轮（常驻） |
  | Pro TP8 M16384 / M32768（MI300X，304 个 CU） | (304) | 304 | 1 | 一轮：每组约 19 / 34 项 |

- **数据放置**：累加器两套（当前项一套，上一项那套留着收尾）；激活与权重都提前 2 个 K-tile，而且跨项提前。
  - Pro、DS 读 16 B 布局（2.1）：W(k) = gate、up 各一条 16 B；指数差字每 4 个 K-tile 一个（gate、up 各一），随 K-tile 号 % 4 = 0 的 W 读发进「新」字，这一块建小表时转成「在用」字、后三块接着用（下一组的字同时在读）。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；每个 K-tile 两个阶段，各以一次 WG 级 b 结束；下图是一个组的视角；上一项的收尾分 4 个 16 行块（块 `n` = 0..3），选数、交换、乘、SiLU、写出在头 16 个 K-tile 里的位置见折叠的排布表）：

```text
每组（4 个 wave）：自己一套 LDS 双缓冲（按 K-tile 奇偶轮换）、A 两个寄存器槽、W 四个寄存器槽（按 K-tile % 4 轮换）、
累加器两套（本项一套，上一项那套留着收尾）
序言（每组）
  读总行数 → 本组的项数（按 XCD 静态分；为 0 的组直接结束）
  → 定本组前两项 → 读这两项的 expert id | 读第一项的排序行号 → 各线程的激活行偏移
  → 发读 A(0)、W(0) → 等齐 → A(0) 写入 LDS 缓冲 0
  → 发读第一项的通道因子（给「上一项」的收尾占位）→ 发读 A(1)（A 槽 1）、W(1)（W 槽 1）
  → 解码 W(0) 前半 → 等 LDS 写 → b
  [组 1] 再过一次 b：从此比组 0 晚一个阶段
稳态：每一项（上一项的收尾摊进本项的头 16 个 K-tile）→ 每个 K-tile k（头 16 个展开、中间每 4 个一轮循环、尾 4 个展开）
  内存阶段（优先级 0，不发 VALU）
    [k = 3n+1] 交换上一项第 n 块的半个累加器（16 B 布局（Pro、DS）不交换）
    [尾部头两个 K-tile] 跨 lane 广播本项的行号（第一个）、xs（第二个）
    从 LDS 缓冲 k%2 读 A(k)
    → 等 A(k+1)、W(k+1)（按发出顺序算好的计数：之后发的元数据读、写出不等）
    → A(k+1) 写入 LDS 缓冲 (k+1)%2
      | [k 是本项最后一个] 发读本项的通道因子（下一项收尾用）
      | 发读 A(k+2) 进 A 槽 k%2、W(k+2) 进 W 槽 (k+2)%4
        （16 B 布局（Pro、DS）：gate、up 各一条，(k+2) % 4 = 0 时再发两个指数差字）
        （本项最后两个 K-tile 改发下一项的 A(0) / A(1)、W(0) / W(1)；没有下一项时读 0 字节视图）
      | [k = 2、3、6、9 与尾部第一个 K-tile] 元数据（排在 tile 读之后）：下一项的行号与缓冲、再下一项的 expert、本项的行号与 xs
      | [k = 3n+5] 写出上一项第 n 块
    → b（不等 LDS 写）
  计算阶段（优先级 3）
    等 LDS 读 A(k)（与交换）到达（A(k+1) 的 LDS 写不等）
    → 32 条 MFMA：前半 C += W(k,0)·A(k,0)（上一阶段解好的）、后半 C += W(k,1)·A(k,1)
      其间按 VALU 条数均匀插入：解码 W(k,1)（排在后半之前）→ 解码 W(k+1,0)
        → [k ≤ 12] 上一项收尾的小段
        → [k = 8、12 与尾部头两个 K-tile] 元数据计算
    → 钉住累加器与 W(k+1,0) → 等 A(k+1) 的 LDS 写落地 → 优先级 0 → b
收尾
  [组 0] 补一次 b（配组 1 序言多的那次）
  → 等全部读写 → 最后一项的收尾不再摊：逐块 选数 → 交换 → 拼 gate / up → × 通道因子 × xs →（限幅）→ SiLU·up → bf16 → 写出
     （16 B 布局（Pro、DS）：不选数、不交换，直接 × 通道因子 × xs 起）
```

记号：`→` 必要先后；`|` 穿插；「等 X」= 用前等 X 到达；`b` = WG barrier（`b（不等 LDS 写）` 见 3.1 A 图例）；`A(k)` / `W(k)` = 第 `k` 个 K-tile 的激活 / 权重；`[k = …]` = 只在这些 K-tile 做；内存 / 计算阶段 = 两组 wave 交替的两种阶段（见下面的阶段时间线）。

阶段时间线（每个 b 把组 0 的一个阶段与组 1 的一个阶段配成一对）：

```text
barrier          b          b          b          b          b
组 0       | 内存 k     | 计算 k     | 内存 k+1   | 计算 k+1   |
组 1       | 计算 k−1   | 内存 k     | 计算 k     | 内存 k+1   |
内存 k（优先级 0，无 VALU）：[部分 K-tile] 交换 / 广播 · 读 LDS 的 A(k) · 等 A(k+1)、W(k+1) · A(k+1) 写进 LDS
                            · 发 A(k+2)、W(k+2) · [部分 K-tile] 元数据读、上一项写出 · b（不等 LDS 写）
计算 k（优先级 3）：等 A(k) 读到 · 32 条 MFMA，其间均匀插入解码 W(k) 后半、W(k+1) 前半、[部分 K-tile] 上一项收尾小段与元数据计算
                    · 等 A(k+1) 写落地 · b
```

<details><summary>Ⓠ 按块量化 · DS DP4 H 切的行 scale 版（#12，M_r ≥ 1409，层的 HSPLIT_G128 关时）：按排序行写 bf16 mid（写穿）；尾部第一个 K-tile 给上一项的块计数，项末由固定的组把计齐的块量化进全收集落地槽，下一项的 K-tile 4 再给段计数</summary>

```diff
-       | [k = 3n+5] 写出上一项第 n 块
+       | [k = 3n+5] 写出上一项第 n 块（按排序行写 bf16，写穿）
+       | [尾部第一个 K-tile] 上一项计入它排序块的项计数 | 读本组待量化块的项计数（尾部第三个 K-tile 判定、写进 LDS，第四个读出）
+       | [k = 4] 上一项末量化的块计入它所在段（64 个排序块）的段计数（量化的写已在 k = 1 的等待里落地）
  …
      → 钉住累加器与 W(k+1,0) → 等 A(k+1) 的 LDS 写落地 → 优先级 0 → b
+   项末：[待量化块的 9 个项都已计入] 本组量化它的 64 行：wave w 发读第 16w..16w+15 行的 bf16（两半一起发）
+     → 每行 |值| 最大 → scale = 最大 / 240 → 商（倒数 + 2 次修正）→ FP8 与 scale 写进落地槽的本卡槽
+   → [本组跑了上一项所在块的最后一个通道组] 它成为本组的待量化块（上一个待量化块还没计齐就先等它计齐、量化：有上限，超时置入口错误位）
  …
       （16 B 布局（Pro、DS）：不选数、不交换，直接 × 通道因子 × xs 起）
+   → 最后一项计入项计数 → 上一项末量化的块计入段计数 → b
+   → 本组的待量化块、[本组跑了最后一项所在块的最后一个通道组] 最后一项的块：等计齐（有上限）→ 量化 → 计入段计数
```

</details>

<details><summary>Ⓖ 1×128 收尾量化 · DS DP4 的 H 切档（#12，M_r ≥ 1409；默认，层的 HSPLIT_G128）：不写 bf16 mid、不做第二遍；一个 WG 的两组同时算同一 128 列组的两个通道组，收尾里经 LDS 取组的 amax，FP8 与组 scale 直接写进落地槽</summary>

```diff
~ 「（16 B 布局（Pro、DS）：gate、up 各一条」→「（16 B：gate、up 各一条」
~ 「等 LDS 读 A(k)（与交换）到达」→「等 LDS 读 A(k) 到达」
-   读总行数 → 本组的项数（按 XCD 静态分；为 0 的组直接结束）
+   读总行数 → 本组的项数：XCD 内的项按两块一对排（块 2m 的通道组 0–8、块 2m+1 的通道组 8、0–7），偶数号给组 0、奇数号给组 1，
+     同一 WG 的两组同时算同一块的通道组 2k、2k+1（一个 128 列组），或两块各自的通道组 8（64 列，各自成组）；
+     两组项数取偶数流的（XCD 项数为奇数时组 1 最后多一项：重复 XCD 的最后一项、不写不计）
  …
-     [k = 3n+1] 交换上一项第 n 块的半个累加器（16 B 布局（Pro、DS）不交换）
  …
-       | [k = 3n+5] 写出上一项第 n 块
+       | [k = 3n+2] 上一项第 n 块（16 个 token）各 lane 的部分最大写进 LDS（[块 n][token][两组 × 16 lane]，行距 144 B：b128 读无 bank 冲突）
+       | [k = 3n+4] 读回这 16 个 token 两组的 32 个部分最大（另一组晚一个阶段，隔两段才保证写完）
+       | [k = 3n+5] 写出上一项第 n 块：FP8 dword 进落地槽的本卡槽（不写 bf16 mid）；组 0（通道组 8：各组）写组 scale
+       | [尾部第二个 K-tile] gtid 0 给上一项计一次段计数（各 wave 的写已在第一个 K-tile 的等待里落地；每块 9 次）
  …
-         → [k ≤ 12] 上一项收尾的小段
+         → [k ≤ 13] 上一项收尾的小段：[k = 3n] 第 n 块 × 通道因子 × xs →（限幅）→ 前 2 个通道 SiLU·up；[k = 3n+1] 后 2 个通道
+           SiLU·up → bf16 → 每 lane 4 个值的 |最大|；[k = 3n+4] 两组的 32 个部分最大取 amax（通道组 8 只取本组）
+           → scale = amax / 240（0 → 1）→ FP8 = RN(值 × 1/scale)（1/scale 上限 2^126）
  …
-   → 等全部读写 → 最后一项的收尾不再摊：逐块 选数 → 交换 → 拼 gate / up → × 通道因子 × xs →（限幅）→ SiLU·up → bf16 → 写出
-      （16 B 布局（Pro、DS）：不选数、不交换，直接 × 通道因子 × xs 起）
+   → 等全部读写 → 最后一项的收尾不再摊（两组项数相同）：逐块 × 通道因子 × xs →（限幅）→ SiLU·up → bf16 → |最大|
+      → 各隔一个 b 交换两组的部分最大 → amax → FP8 与组 scale 写进落地槽 → 等齐 → 计一次段计数
```
落地槽（`[4, 行容量, 596]` 的按块布局）：每 64 行一块 = 64 行 × 576 B 的 FP8，再接 5 组 × 64 行的 f32 scale（组优先；块内第 r 与 r+32 行相邻，Down 一次 8 B 读两行）。全收集每段仍是连续 `块数 × 64 × 596` 字节，一次 SDMA 拷贝；Down 是 3.4 E 的 G128 合并（w2 按 K 组重排），route_sum 不读 rscale（`RS` 关，等于乘 1）。

</details>

- **关键设计**：两组错开一个阶段，一组在算、一组在搬，项与项之间流水线不断：MFMA 忙的比例 DS M32768 73.2% → 81.6%。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

**为什么常驻**：C 每个 WG 只做一项，序言与收尾期间 MFMA 空着；乒乓若仍是每项一个 WG，收益会被序言和收尾吃掉，所以做成常驻。MFMA 忙的比例：DS M32768 73.2% → 81.6%、Qwen TP2 69.1% → 80.2%（线程跟踪，单卡任务的提交信息）。

**门槛**（Gate/Up 耗时对 4 wave 版，同进程，单卡测量）：
- 代价在小批：持久化版每项都按整 64 行算，4 wave 版只算到第一个填充行（取整到 16）；`R` 越小，不满的块占比越高。
- Qwen TP2 M4096（路由 45056）1.06×、M8192（90112）0.95×、M16384 0.91×（TP4 1.07× / 0.97× / 0.92×）；DS M8192（49152）1.02×、M16384（98304）0.94×。
- 门槛取在输、赢两点之间：Qwen 的 65536 落在 45056 与 90112 之间；DS 的 98304 就是赢的那一点，沿用此前「每 CU 限 3 个 WG 的 4 wave 版」的门槛。中间没有测点，更细的交叉点没测。
- MTP（`E` 128）M16384 / 32768 是 1.01–1.02× / 0.99–1.00×，不用。
- `H` 要是 512 的倍数且 ≥ 2560：一项 `H`/128 个 K-tile = 头 16 个 + 每轮 4 个的循环体 + 尾 4 个，所以 K-tile 数是 4 的倍数且 ≥ 20（提交信息：只建 BM64 / BN128 / TK128、`K` 是 512 的倍数且 ≥ 2560）。

**项的分配**：wave 0–3 是组 0、4–7 是组 1；一项的 64 行里填充行也算。排序块每 4 个一批轮流分给各 XCD（MI308X 4 个；Pro 按 MI300X 的 8 个）：同 expert 的相邻块共用 L2（对每批 1 个：DS M32768 0.99×）；每个 XCD 上 `G` 个组（MI308X 40、MI300X 76）按固定间隔取项（组 `q` 取第 `q`、`q+G`、… 项），做完就退出。

**跨项提前**：一项的最后 4 个 K-tile 已发下一项的描述和前两个 K-tile；内存阶段在 `A(k+1)` 写进 LDS 之后发 `A(k+2)`、`W(k+2)`（地址只改标量偏移），再发元数据的读与上一项的写出。

**为什么每个阶段一个 b 够**（本组两块 LDS 缓冲的生命周期；内存阶段末的 b 不等 LDS 写）：

```text
本组的阶段      | 内存 k−1   | 计算 k−1           | 内存 k     | 计算 k             | 内存 k+1
缓冲 k % 2      | 写 A(k)    | 末尾等写落地 · b   | 读 A(k)    | 开头等读到达 … b   | 写 A(k+2)
缓冲 (k+1) % 2  | 读 A(k−1)  | 开头等读到达 … b   | 写 A(k+1)  | 末尾等写落地 · b   | 读 A(k+1)
```

写由同组下一个计算阶段的末尾等、读由下一个计算阶段的开头等，之后都还隔一个 b 才轮到另一侧。

**收尾怎么摊**：上一项的 4 个 16 行块（块 `n = 0..3`，运算同 C 的收尾）各占头里 6 个 K-tile，相邻块错开 3 个。一个组的头 16 个 K-tile 如下（每个 K-tile 先走内存阶段、再走计算阶段；元数据的读与计算也排在这里，图中未画）：

```text
K-tile     0    1    2    3    4    5    6    7    8    9    10   11   12   13   14   15
内存阶段   ·    X0   ·    ·    X1   W0   ·    X2   W1   ·    X3   W2   ·    ·    W3   ·
计算阶段   S0   P0   Q0   R0   P1   Q1   R1   P2   Q2   R2   P3   Q3   R3   ·    ·    ·
                          S1             S2             S3    （与上一块的 R 同在一个计算阶段）
```

- S 选数（第 `3n` 个计算阶段）：lane `l` 与 `l ^ 32` 拿着同一批 8 个通道，一个是 gate、一个是 up（2.2）；每个 lane 用 select 把这一块的 8 个累加器分成两半，自己收尾的 4 个通道留下，对方收尾的 4 个放进待发寄存器。
- X 交换（第 `3n+1` 个内存阶段）：经 LDS 硬件的跨 lane 置换，不发 VALU，所以能放进内存阶段。
- P（第 `3n+1` 个计算阶段）：留下的与收到的拼成 4 个通道的 gate / up；前 2 个通道 × 通道因子 × `xs`，（DS / MTP）限幅。
- Q（第 `3n+2` 个计算阶段）：后 2 个通道同样乘、限幅；前 2 个通道算 `SiLU(gate)·up`、舍入成 bf16。
- R（第 `3n+3` 个计算阶段）：后 2 个通道算 `SiLU(gate)·up`、舍入。
- W 写出（第 `3n+5` 个内存阶段）：每 lane 8 B，排在该阶段的 tile 读之后；4 块到第 14 个 K-tile 写完。
- 16 B 布局（Pro、DS）：同通道的 gate、up 本来在同一 lane（2.2 的 16 B 不成对），没有 S、X；P、Q、R、W 的位置照旧，P、Q 直接读上一项那套累加器。
- 依据：提交信息只说收尾拆成小段、铺进头部的计算阶段与内存阶段，没有记间隔与位置的理由。隔 3 个 K-tile 让相邻两块只在一个计算阶段重叠（R 与下一块的 S），各计算阶段分到的收尾 VALU 大致相当，便于按条数均匀插进 MFMA 之间（推断）。为什么是 3、写出为什么放 `3n+5` 而不是 `3n+4`：依据未记录。

**为什么这样排**：
- 两组错开一个阶段：任何时刻一组在算、一组在搬，同一 CU 上 MFMA 与访存重叠。
- barrier 是 WG 级的：每次都把组 0 的一个阶段与组 1 的一个阶段配成一对、同时结束（一对的长度取较长者）；两组的项数可能差一项，那时 barrier 配上的是别的阶段，已退出的组不再计入。
- **优先级**：wave 的发射优先级 0–3，同一 SIMD 上几个 wave 都有指令可发时先发高的。两组在每个 SIMD 上各一个 wave，计算组优先，MFMA 不断流；内存组的读写只填空隙（发出后在后台跑）。
  - 取值 3 / 0：源码与提交信息只记了值，它单独的收益依据未记录。
  - 试过不行：流式 kernel 与自写 shared Down（3.6，同一 SIMD 上的 wave 做同样的事）加优先级，实测无效（提交信息）；所以它只在两组角色不同时起作用（推断）。
- **内存阶段不发 VALU**：它和另一组的计算阶段同时跑，VALU 会和对方的 MFMA、解码抢发射：把收尾 VALU 放进内存阶段是 1.02–1.03×。为此内存阶段要的地址都预先算好放寄存器，按项变的块号、expert 号放标量偏移与缓冲描述符（标量指令不占 VALU），项坐标推进也不用除法。
- **收尾摊进头 16 个 K-tile**：上面的排布到第 14 个 K-tile 才写完，16 又是循环展开 4 的倍数（`H` 2560 一项正好 20 个 K-tile = 16 个头 + 4 个尾，没有循环体）；更短的头没有实测记录。
- **收益怎么分**：摊销与禁 VALU 各自对总收益的贡献没有分开记录。整体：Gate/Up 耗时 TP2 M16384 0.91×、DS 0.94×；单卡任务受影响的 13 例 Gate/Up 0.88–0.95×、整次调用 0.93–0.98×（提交信息）。同结构的自写 shared Down 乒乓版（3.6）记过：每 tile 一个 WG 时序言露出 10–12%、收尾露出 2–7%。
- **提前 2 个 K-tile**：每 CU 约 32 条读在途；提前 3 个时在途数与读延迟都翻倍，慢 0.5%。
- **Pro 的 16 B 布局**：每个 K-tile 的权重读 2 条（gate、up 各一条 16 B），K-tile 号 % 4 = 0 时再加 2 条指数差字；各内存阶段的全局读条数与 8 B 相差 +1 / 0 / −1 / 0（按 K-tile 号 % 4），等待计数逐阶段与 8 B 相同（编译产物核对）；寄存器 195 个不变。线程跟踪（单卡 M4096 强制持久化、一个 CU）：每项 262 条 VMEM 两种布局相同，每条 MFMA 66 → 61 个时钟。实测（同窗 3 轮）：TP8 M16384 / 32768、DP8 `M_r` 2048 / 4096 在 700–780 TFLOPS（峰值 27–30%、可达 62–69%），对 8 B 0.95–1.00×、几何均值 0.98×（归一后同样 0.98×）。
- **编排细节**（改代码时要守的规则，讲设计时不必展开）：
  - 每阶段末把累加器与下阶段要用的解码结果「钉住」，否则编译器把 MFMA 链和解码挪过 barrier（TP2 耗时 6 倍、寄存器溢出）。
  - VALU 按条数均匀插在 MFMA 之间（每条 MFMA 后 2–3 条）；权重 lane 排布同 C（不用交换的排布慢 5%）。
  - 插 VALU 的分组提示按「VALU 或超越函数指令」计数，指数与倒数也算在内，否则 SiLU 那几段扎堆。
  - MFMA 原地累加，结果写回输入累加器的寄存器；让输入累加器活过本条 MFMA，每条都要写新寄存器，慢 4–5%。
  - 各累加器之间的 MFMA 顺序：`H` 2560（一项 20 个 K-tile，没有循环体）时 K 半步在外，否则行在外，各快约 1%。
  - 元数据：每个内存阶段最多 2 条额外的读、排在 tile 的读之后；每项一条 token 号、一条 `xs` 的读，经跨 lane 置换广播到收尾的行。
  - 额外的读只改后两个阶段的等待计数，所以循环体每 4 个 K-tile 重复一次（有断言核对）。
- 寄存器 195–201 个、每 SIMD 2 个 wave，不溢出到内存。
- **Ⓖ 对 Ⓠ**（单卡同进程，DS 形状 `M` = 4·`M_r`，Gate/Up 本身）：8192 bench 0.957×、背靠背 0.966×、稳态能量 0.972×；4096 0.965× / 0.973× / 0.974×。对不量化不计数的持久化版仍多 bench 170 µs、背靠背 51 µs（8192）：头 16 个 K-tile 每段平均约 108 条 VALU（W 解码 73 条），已到每段 32 条 MFMA 能遮盖的上限附近，收尾量化的 VALU 几乎全露出。寄存器 219、LDS 41 KiB、不溢出。
- **试过不行（H 切的 Ⓖ / Ⓠ）**：
  - Ⓖ 先让一组连做一个 128 列组的两个通道组（第一个的 bf16 留寄存器）：配对发项让每流项数差到 ±3（Ⓠ 按 XCD 静态分时 ±1），部分最大按 64 / 128 B 行距放 LDS、b128 读有 8 / 16 路 bank 冲突，Gate/Up 比 Ⓠ 慢 0–5%（4096 bench +5%）；改成两组同时算、行距 144 B 后才赢（上面的数）。
  - Ⓖ 用精确除法（倒数 + 2 次修正，同 Ⓠ）：头部每项多约 280 条 VALU，乘倒数版省约 40 µs（8192）；Ⓖ 不要求与 `Down_tp` 路径的 `mid`（按行量化）逐位，测试参考按组做 x / scale（`bf16g`，容差内）。
  - Ⓠ 的量化挪进下一项的循环体（读提前一轮，VALU 与 MFMA 交织，写在循环第 2 段，逐位不变）：Gate/Up bench −1.2%，但背靠背 +0.6–0.9%、能量 +1.4%（循环体多 466 条 VALU，约 77 条是循环携带的搬运，首末两轮约 1/4 空算），不用。

</details>

#### E. prefill 大行 tile 版（H 切）

- **用在哪**：DS DP4 的 H 切档（#12，`M_r` ≥ 1409，[3.5 E](#e-h-切的全收集与推送)；M7 起默认），层的 `HSPLIT_GU_LM`（要 `w1_w16`、`HSPLIT_G128`，`E` ≤ 512），替换 D 的 Ⓖ。标签 `a8w4_gateup_lm128_g128`（kernel 名同）。
- **输入 → 输出**：同 D Ⓖ：本卡 `I` 切片的 1×128 组量化 `mid` 写进落地槽（64 行一块：64 × 576 B FP8，再接 [5 组][64 行] f32 scale，块内第 r 与 r+32 行相邻），与 Ⓖ 逐字节相同（同一组 amax、scale = amax / 240、FP8 = RN(x × min(1/scale, 2^126))）；段计数：每项给它覆盖的每块所在段 +1（每块 `ceil(I/128)` = 5 次，全收集 POLL 5 × 段内块数）。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>BM128（<code>P</code> 2）</td><td>H 切档</td><td>1（寄存器：每 SIMD 2 个 wave，一个 WG 8 个 wave），常驻 304 个 WG</td><td>253 → 2</td><td>40.1 KiB（x 环 16 + 收尾表 4 + 量化 4 + tile 表 10 + 按项等 x 的需求表与已见计数 6）</td><td>一项 = 一个 tile（同 expert 相邻 ≤ 2 个排序块，128 行）× 一个 128 列组（128 gate + 128 up 通道），K 每步 128</td><td>8（两组各 4）</td><td>2 → 2</td><td>1×8（通道）</td><td>本项 128 行 × (16 gate + 16 up)；列组 4 只有 64 列，wave 4–7 不算</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS DP4（#12，M_r ≥ 1409） · 主路径</summary><pre>常量：K = 5120 → 40 个 K 块；每 K 块 2 段（包 p = 0, 1）；头 8 个 K 块、尾 6 个 K 块展开，中间 26 个是一个循环（一轮 2 个 K 块）
序言（每个 WG，512 线程）
  读排序行数 → 每线程 8 个排序块：与前后块比 expert → 各 expert 的首 / 末块进 LDS → b
  → 各 expert 的 tile 数 ceil(块数/2)：wave 内前缀和（跨 lane 置换）+ 各 wave 总数（LDS）→ 各 expert 之前的 tile 数 → b
  → 线程 0：取本 XCD 队列的第一张票（空了去别的队列）→ LDS → b → 查 expert（两次 ballot：lane l 看第 8l 个 expert 之前的 tile 数，再看那 8 个）→ tile 的首块、块数
  → 第一项：expert、各行 token → x 前 3 包、W 第 0、1 块 → 解码 W 第 0 块
每项，直到取不到票（两组错开一个 barrier：一组的内存段对着另一组的计算段）
  第一包写进 LDS 环 → b → [组 1] b（两组错开一个 barrier）
  每段（K 块 k，包 p；段号 s = 2k + p）
    内存段（优先级 0，不做 VALU 计算）
      x 包 s+1 写环 → 读本段的包 → 发 x 包 s+3（先于 W：读按序完成）
      → [p = 0] 发 W 第 k+2 块（过了末块：下一项的）
      → [第 1–8 段] 上一项 16 行块 s−1 的 |最大|：跨 lane 交换 → LDS；[第 2–9 段] 读块 s−2 的 8 个 wave 部分最大
      → [K 块 7 段 0] 线程 0–1：上一项的每块给所在段计数 +1（它的写在第 12 段等 x 包时已落地，过 b 后各 wave 都过了那次等待）
      → [第 68 段] 线程 0：本队列取下一张票（原子加）；[第 71 段] 票过了队尾：按 XCD 序去别的队列偷 →（队列，项）进 LDS
      → [第 72 段] 各 wave 读票，查 expert → 项就绪：wave 0 先看 LDS 里这个 expert 的需求与已见计数，不够才系统级轮询各来源卡的 x 旗（有上限，超时置入口错误位），本段末的 b 让其余 wave 等它 → tile
      → [第 73 段] expert、各行 token；[第 74 段] 行表（token → 入口 inbox 的行）、W 描述符；[第 75 段] x 偏移（取不到票：本项再来一遍，只为预取无害，循环随后结束）
      → [尾 2 个 K 块] 本项收尾表：各行 token → xs，通道因子 → LDS
      → 等 LDS → b
    计算段（优先级 3）：32 条 MFMA（4 个 16 行块 × gate / up × 4 个 K 子步），VALU 按条数摊在 MFMA 之间（每条 MFMA 后 n 条，sched_group_barrier）：
      解码 W 第 k+1 块（p = 0 gate 半、p = 1 up 半；过了末块：下一项第 0 块）
      [第 0–7 段] 上一项 16 行块 s（包 s % 2、行 16 (s / 2)）：acc × 通道因子 × xs →（限幅）→ SiLU·up → bf16 → 本 wave 16 列的 |最大|
      [第 2–9 段] 上一项 16 行块 s−2：amax → scale、min(1/scale, 2^126)（两次除法各 4 条 VALU，逐位同 IEEE）→ FP8 dword 写落地槽；wave 0 写组 scale
      → b
  中间 26 个 K 块：本 wave 的通道全在 I 外（列组 4 的 wave 4–7）走不发 MFMA、不解码 W 的同一循环（持有的 W 是被丢弃的读解出的 0）
  → [组 0] b（两组对齐）
收尾（最后一项）：每包相位 1（SwiGLU、|最大|）→ b → 相位 2（amax、FP8、scale）；等写落地 → b → 计数
→ 线程 0：取完票的 WG 数 +1；最后一个把各队列计数与该数清零</pre></details></td></tr>
</tbody>
</table>

  - grid = 304（每 CU 一个常驻 WG，与 `M` 无关）；项数 = tile 数 × 5，tile 数 = 各 expert 的 ceil(排序块数 / 2) 之和。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | `M_r` 8192（约 3250 个排序块、1720 个 tile、8600 项） | 304 | 304 | 1 | 常驻；每个 WG 约 28 项 |
  | `M_r` 4096（约 1720 个排序块、950 个 tile、4750 项） | 304 | 304 | 1 | 常驻；每个 WG 约 16 项 |

  - tile：每个 expert 的排序块两块一组（块数为奇数时最后一个 tile 1 块，第二个包不读 x、不写），按块序；项 = tile × 5 个列组，项号 = tile 号 × 5 + 列组。
  - 项的分配（`DYN` 1，默认）：40 个连续项一块，块 c 进 XCD c % 8 的队列；WG L 先按序取本 XCD（L % 8）队列的票（原子加），取空了按 XCD 序去别的队列偷；全部 WG 取完后最后一个把计数清零（下次发射从 0 开始）。项仍按排序顺序发出，与全收集的段同序。`DYN` 0：XCD 内 38 个 WG 按间隔取项（WG j 取第 j、j+38、… 项）。
- **数据放置**：w1 用 16 B 布局（2.1），每个 wave 自读、自解码自己的 16 通道 gate 块与 up 块，留在寄存器里给 tile 的 2 个 64 行包用；x 按排序行 gather 成 64 行包（每行 128 B），经 16 KiB LDS 环（两包，16 B 列按行号异或错开）由 8 个 wave 共用；每项的行 `xs` 与通道因子先进 LDS 收尾表（两套，按项奇偶）。tile 表由每个 WG 在序言里从 `sorted_expert_ids` 自己建（LDS），GateUp 前不另发 kernel。
- **流水线**：

```text
常量：K = 5120 → 40 个 K 块；每 K 块 2 段（包 p = 0, 1）；头 8 个 K 块、尾 6 个 K 块展开，中间 26 个是一个循环（一轮 2 个 K 块）
序言（每个 WG，512 线程）
  读排序行数 → 每线程 8 个排序块：与前后块比 expert → 各 expert 的首 / 末块进 LDS → b
  → 各 expert 的 tile 数 ceil(块数/2)：wave 内前缀和（跨 lane 置换）+ 各 wave 总数（LDS）→ 各 expert 之前的 tile 数 → b
  → 线程 0：取本 XCD 队列的第一张票（空了去别的队列）→ LDS → b → 查 expert（两次 ballot：lane l 看第 8l 个 expert 之前的 tile 数，再看那 8 个）→ tile 的首块、块数
  → 第一项：expert、各行 token → x 前 3 包、W 第 0、1 块 → 解码 W 第 0 块
每项，直到取不到票（两组错开一个 barrier：一组的内存段对着另一组的计算段）
  第一包写进 LDS 环 → b → [组 1] b（两组错开一个 barrier）
  每段（K 块 k，包 p；段号 s = 2k + p）
    内存段（优先级 0，不做 VALU 计算）
      x 包 s+1 写环 → 读本段的包 → 发 x 包 s+3（先于 W：读按序完成）
      → [p = 0] 发 W 第 k+2 块（过了末块：下一项的）
      → [第 1–8 段] 上一项 16 行块 s−1 的 |最大|：跨 lane 交换 → LDS；[第 2–9 段] 读块 s−2 的 8 个 wave 部分最大
      → [K 块 7 段 0] 线程 0–1：上一项的每块给所在段计数 +1（它的写在第 12 段等 x 包时已落地，过 b 后各 wave 都过了那次等待）
      → [第 68 段] 线程 0：本队列取下一张票（原子加）；[第 71 段] 票过了队尾：按 XCD 序去别的队列偷 →（队列，项）进 LDS
      → [第 72 段] 各 wave 读票，查 expert → 项就绪：wave 0 先看 LDS 里这个 expert 的需求与已见计数，不够才系统级轮询各来源卡的 x 旗（有上限，超时置入口错误位），本段末的 b 让其余 wave 等它 → tile
      → [第 73 段] expert、各行 token；[第 74 段] 行表（token → 入口 inbox 的行）、W 描述符；[第 75 段] x 偏移（取不到票：本项再来一遍，只为预取无害，循环随后结束）
      → [尾 2 个 K 块] 本项收尾表：各行 token → xs，通道因子 → LDS
      → 等 LDS → b
    计算段（优先级 3）：32 条 MFMA（4 个 16 行块 × gate / up × 4 个 K 子步），VALU 按条数摊在 MFMA 之间（每条 MFMA 后 n 条，sched_group_barrier）：
      解码 W 第 k+1 块（p = 0 gate 半、p = 1 up 半；过了末块：下一项第 0 块）
      [第 0–7 段] 上一项 16 行块 s（包 s % 2、行 16 (s / 2)）：acc × 通道因子 × xs →（限幅）→ SiLU·up → bf16 → 本 wave 16 列的 |最大|
      [第 2–9 段] 上一项 16 行块 s−2：amax → scale、min(1/scale, 2^126)（两次除法各 4 条 VALU，逐位同 IEEE）→ FP8 dword 写落地槽；wave 0 写组 scale
      → b
  中间 26 个 K 块：本 wave 的通道全在 I 外（列组 4 的 wave 4–7）走不发 MFMA、不解码 W 的同一循环（持有的 W 是被丢弃的读解出的 0）
  → [组 0] b（两组对齐）
收尾（最后一项）：每包相位 1（SwiGLU、|最大|）→ b → 相位 2（amax、FP8、scale）；等写落地 → b → 计数
→ 线程 0：取完票的 WG 数 +1；最后一个把各队列计数与该数清零
```

记号：`→` 同一 wave 的先后；b = workgroup barrier；段 = 一个 K 块的一个 64 行包（内存段 + 计算段）；s = 项内的段号（k × 2 + p）；
包 = 64 个排序行的 x；项 = tile × 128 列组。

- **关键设计**：
  - 单相、按排序顺序发项：段（64 个排序块）在 Gate/Up 进行中逐段计齐，全收集边算边发。A26 的两相版（先全部完整 4 块 BM256，再全部余数 BM128）单卡更快，层内却慢 1.25–1.28×：每段都有余数块，要等余数相做完。
  - BM128：每 K 块的 W 读与解码给 2 个 64 行包用，W 的字节与解码 VALU 按 FLOP 是 BM64 的 1/2；一项正好是一个 128 列组，组 amax 经 LDS 在 8 个 wave 间取，收尾不另起一遍。
  - 整块丢弃（tile 只有 1 块、上一项不存在）靠逐 lane 的偏移 `_DROP`，不靠描述符的记录数（soffset 是否计入越界检查不依赖）。
  - 动态取项（L16）：静态分项时末端散布 160–300 µs（偶数 XCD 各卡都稳定慢约 3%，XCD 7 少 6% 的项），取票 + 偷之后 80–100 µs。均匀路由下层内收益小（4096 持平、8192 −0.5%）：功耗墙下末端空闲的 CU 本来就把功率让给了忙的 CU，时间约等于能量 ÷ 功率。取票放在每项展开的尾段：原子加往返约 1 µs，隔 3 段再用；放在头段（第 10 / 13 段）每项多约 1.5 k 周期。查 expert 用两次 ballot，不用 9 次相依的 LDS 读。M8 的"项就绪"等待接在读票之后（`item_ready`）。
  - 偏斜路由才是 `DYN` 1 的主要收益（L23，expert 热度 Zipf 0.7 ≈ DeepSeek-V4-Pro 实测 EP4 R 1.2）：静态分项时冷 expert 多 1 块 tile、项时长不一，XCD 内 38 个 WG 失步。同 tile 5 个列项的起始间隔 p50 0.4 → 10.4 µs，同 (expert, 列组) 的 W 列块 11–21 µs，超过 L2 的保留时间，x 与 W 都重读：单卡读字节 3.32 → 6.82 GB（`M_r` 8192）。取票按序发项，共享者的起始间隔回到约 1 / 9 µs，读 3.82 GB（均匀 3.48）。跨 XCD 复制不是主因：热列块平均落在 2.8 个 XCD，(expert, XCD) 对数两种路由相同。
  - 入口流水（M8，层的 `HSPLIT_XAG` 2，L28）：x 由 SDMA 按 token 最小 routed expert 号的顺序边算边到（[3.5 E](#e-h-切的全收集与推送)），取到下一项的票、查到它的 expert 后，wave 0 先看 LDS 里的需求表（[e][来源卡] 整读）与已见计数，不够才 SYS 轮询各来源卡的 x 旗（有上限，超时置入口错误位）；x 行经行表（token → 入口 inbox 的行）读，行表读在上下文段、偏移晚一段算。GateUp 从排序后就起步，不再等全收集：同窗对 A52 bench 2048 / 4096 / 8192 0.954 / 0.936 / 0.959、背靠背 0.979 / 0.986 / 0.983；GateUp 自身因前 ~30% 的项等 x（链路受限）与开头和 shared GEMM 并发多 100–165 µs，按项检查本身 +0.5%。编译产物 253 VGPR、0 溢出、LDS 41040 B（需求表若按 [来源卡][e] 放、每 lane 的地址跨项常驻，会溢出 5 个 VGPR、用 16 B scratch）。

<details><summary>实测 · 试过不行的</summary>

- 层内同窗（L14，A36 树上，2 个窗口各 4 份，÷ `HSPLIT_GU_LM` 关 = A34；IL 1（默认）对 IL 0）：`M_r` 4096 bench 1.008–1.026（IL 0：1.011–1.026）、背靠背 0.948–0.959（0.954–0.964）、能量 0.959（0.961–0.962）；8192 bench 0.957–0.973（0.964–0.974）、背靠背 0.967–0.972（0.972–0.976）、能量 0.967–0.970（0.972）。kernel 内时钟探针（`s_memtime` / `s_memrealtime`）：IL 1 每 WG 周期 −7%（4096 1.886M → 1.755M），时钟随之 −4%（功耗墙），墙钟约 −3%。
- bench 比背靠背慢 12–13%（Ⓖ 与本版都是）：每 WG、每项周期相同（≤ 0.3%），全是时钟（bench 1.05–1.18 GHz，背靠背 1.22–1.33 GHz）。起因是 bench 协议调用前 ≥ 1.6 ms 的空等（旧机器，已过它 1.06–1.65 ms 的门槛，[1.5](#15-功耗墙与两种口径)）：空等 × 1/4 或不空等时与背靠背同，不冲缓存不变。序言（tile 表）每次 5–8 µs，两口径相同。
- 试过不行：A1（1 块 tile 的 K 主循环不发第 1 包 MFMA，第三份循环）：每 WG 周期中位 −4% 但最大值不变，末端散布 +90 µs，时钟 −5%；层内 4096 背靠背 1.016、能量 1.027（IL 1 0.948 / 0.959）。
- 层内同窗（M7：A34 树上，4 份，÷ `HSPLIT_GU_LM` 关 = M6）：`M_r` 4096 bench 1.029、背靠背 0.950、能量 0.958；8192 0.981 / 0.976 / 0.972；其余 29 例同码，bench 0.994–1.006。4096 的 bench 与背靠背不一致，按背靠背取舍。
- 逐 kernel（M7，bench 协议，最慢卡）：4096 Gate/Up 1.049×、Down 首列组 0.976×；8192 Gate/Up 0.988×、Down 首列组 1568 → 1297 µs（0.827×）、末列组与求和 0.86–0.91×。
- 层内同窗（L10，A32 树上 4 卡、4 份，÷ Ⓖ；lay4 的 `lw` 臂即默认）：`M_r` 4096 bench 0.997、背靠背 0.947、能量 0.949；8192 0.961 / 0.971 / 0.970。另 3 个窗口（lay1–lay3，`WPF` 2）：4096 bench 0.995–1.012、背靠背 0.945–0.949；8192 0.962–0.976 / 0.971–0.974。
- 逐 kernel（bench 协议，最慢卡）：4096 Gate/Up 1.05–1.07×、8192 0.99–1.00×；之后的 Down 各列组、求和快 7–12%（8192 Down 首列组 1165 → 1031 µs；推断是功耗余量：层能量 −3–5%）。
- 单卡 Gate/Up 本身（同进程，随机路由）：稳态 4096 0.976–0.989×、8192 0.957–0.960×（能量同）；背靠背 1.005–1.019 / 0.966–0.983；bench 协议（冲缓存 + 空等 200 µs）1.09–1.25×（空等 3 ms 时 8192 只差 1.03×）。
- 线程跟踪（单卡冷启动一次，CU 1，`M_r` 8192）：大行 tile 版 3.23 M 周期、MFMA 忙 64.5%，Ⓖ 2.66 M、75.6%；延迟里 barrier 27%、vmcnt 只 1%。每项约 115 k 周期：循环里解码的内存段 740 周期长过计算段 508（每 K 块多约 220，项的 11%），头 3 段收尾的内存段 392 / 477 / 241 条 VALU（项的 12.6%）。不受功耗墙时周期数决定时间，所以单卡 bench 慢；功耗墙下 W 字节与解码按 FLOP 减半、频率高，所以背靠背与层内快。
- 试过：`SKIP` 3（hybrid 式按段跳 1 块 tile 第二包的 MFMA）层内背靠背 4096 0.975（比 `SKIP` 2 差约 3 点）；`XCD_CH` 20 与 40 同（±0.5%）；（IL 0 时，M7 之前）`PF` 1 / 3、`WPF` 2 都在 ±1% 内，取 `WPF` 1：bench 8192 好约 1 点，每 CU VMEM 在途约 88 → 56 条；M7 起默认 IL 1，`WPF` 随之为 2（1.2 开关表）。
- 试过：收尾按 16 行块摊到头 8 段（头 7 个 K 块、243 VGPR，逐字节同 Ⓖ）：单卡 bench 快 5.5% / 8.9%，背靠背只快 0.4–0.8%、稳态慢 0.4–1%；层内 bench −0.4%、背靠背 +0.0–0.3%、能量 +0.5–2%，不用。
- BM256（`P` 4）：P10 单卡随机路由补齐包约 15%，比 BM128 慢，没进层。

- 层内同窗（L16，A40 树上，`DYN` 1 对 0，3 个窗口各 4 份）：取票在头段（第 10 / 13 段）时 4096 bench 1.001–1.004、背靠背 1.004–1.006、能量 1.001–1.002，8192 0.993–0.994 / 0.997–0.998 / 0.997–0.998；取票在尾段（默认）4096 1.001 / 1.001 / 1.002，8192 0.995 / 0.995 / 0.994。时钟探针：末端散布 4096 160–190 → 80–90 µs、8192 240–290 → 90–110 µs；每项周期在头段 +1.5 k（+1.4%）、尾段 +0.8 k。单卡 bench 协议（不受功耗墙）快 7.6% / 10.6%。
- 试过不行（L16）：`DYN` 上的 A1（1 块 tile 的 K 主循环不发第 1 包 MFMA）：每 WG 周期 −4.2%（4096），时钟却 −7%，层内能量 1.014 / 0.996。补齐包的 MFMA 操作数是 0，几乎不耗能；省下的周期变成了更高的功率。
- 层内同窗（L23，A49 树上 4 卡、2 份，`DYN` 1 对 0；路由按 tools/p15_arms.py，排列 seed 161）：Zipf 0.7 的 4096 bench / 背靠背 / 能量 0.977 / 0.938 / 0.934，8192 0.942 / 0.924 / 0.922；均匀 4096 1.002 / 1.003 / 1.002，8192 0.995 / 0.994 / 0.996。`DYN` 1 下 Zipf 0.7 / 1.0 与均匀的背靠背只差 0–0.5%。落地块（FP8 + 组 scale）与 `DYN` 0、Ⓖ 逐字节相同。对 hybrid（p7_gap 口径）Zipf 0.7 的比值 8192 bench 0.952、背靠背 0.893，4096 0.972 / 0.917（静态分项时 1.016 / 0.974、1.007 / 0.998）。
- 试过不行（L23，`DYN` 1 上）：`XCD_CH` 200（热 expert 跨 XCD 少）单卡读字节 −0.15–0.2 GB，层内背靠背 4096 +2.0–2.8%、8192 +0.3–0.7%（均匀、Zipf 0.7 / 1.0 都差）；块内按列分组 `ORD` 4 / 8（L19 的探针）Zipf 0.7 读 4.19 / 5.50 GB，比按 tile 序（3.82）多。
</details>

### 3.3 行量化

- **用在哪**：③：#4–#12 用 `a8w4_row_quant_fp8`；decode 槽对（Qwen M ≥ 3）用 `a8w4_row_quant_decode`。DS DP4 的 stream 档（#7、#8）不发它：stream Gate/Up 的 `_q` 版（3.2 B Ⓠ）在收尾量化，FP8 与行 scale 与这里逐位相同（商取同一个 `common._markstein`）。DS DP4 的 H 切档（#12，`M_r` ≥ 1409）不发它：Gate/Up 收尾按 1×128 组量化（M7 起默认 3.2 E 的大行 tile 版，`HSPLIT_GU_LM` 关时 3.2 D Ⓖ；每卡 `I` 切片 128 × 4 + 64），不与这里逐位相同；层的 `HSPLIT_G128` 关掉时是行 scale 版的按块量化（3.2 D Ⓠ），每行的商与 scale 和这里逐位相同。
- **输入 → 输出**：f32 `mid`（stream、decode 槽对）或 bf16 `mid`（prefill）→ FP8 行 + 每行 f32 scale；规则同 2.3，两者输出逐位相同。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td><code>row_quant_fp8</code></td><td>#4–#12（stream 档 f32 <code>mid</code>、prefill 档 bf16 <code>mid</code>）</td><td>8（wave 上限）；DS prefill 的 bf16 <code>mid</code> 5（寄存器）</td><td>16–61 → 8；DS prefill 的 bf16 <code>mid</code> 88 → 5</td><td>0</td><td>256/L 行 × 整行（一行由相邻 L 个 lane 分摊）</td><td>4</td><td>1 → 8（DS prefill 1 → 5）</td><td>4×1</td><td>64/L 行</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · row_quant_fp8 · 主路径</summary><pre>row_quant_fp8（一行由相邻 L 个 lane 分摊，L = 4 / 8 / 16；一个 WG 256/L 行）
  发读本行的 16 B 块（lane l 取第 l、l+L、… 块）→ 等 → |值| 最大
  → L 个 lane 间逐步取最大 → scale（全零行取 1）→ 每行第 0 个 lane 写 scale
  → 商：[scale ≥ 2^-64] 倒数 + 2 次修正（bf16、f32 输入都是），否则逐值除法 → 打包 FP8 → 写回
row_quant_decode（一个 wave 一行）
  发读整行 → 等 → wave 内最大值 → scale
  → 商：[行最大值在快路径范围] 倒数 + 2 次修正，否则逐值除法 → 写 FP8 → lane 0 写 scale</pre></details></td></tr>
<tr><td><code>row_quant_decode</code></td><td>decode 槽对：Qwen M ≥ 3</td><td>8（wave 上限）</td><td>同上（两个 kernel 合计 16–61）</td><td>0</td><td>4 行 × 整行</td><td>4</td><td>1 → 8</td><td>4×1</td><td>一行</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · row_quant_decode · 主路径</summary><pre>row_quant_fp8（一行由相邻 L 个 lane 分摊，L = 4 / 8 / 16；一个 WG 256/L 行）
  发读本行的 16 B 块（lane l 取第 l、l+L、… 块）→ 等 → |值| 最大
  → L 个 lane 间逐步取最大 → scale（全零行取 1）→ 每行第 0 个 lane 写 scale
  → 商：[scale ≥ 2^-64] 倒数 + 2 次修正（bf16、f32 输入都是），否则逐值除法 → 打包 FP8 → 写回
row_quant_decode（一个 wave 一行）
  发读整行 → 等 → wave 内最大值 → scale
  → 商：[行最大值在快路径范围] 倒数 + 2 次修正，否则逐值除法 → 写 FP8 → lane 0 写 scale</pre></details></td></tr>
</tbody>
</table>

  - grid = ⌈行数 / (256/L)⌉：L 按行宽取，每 lane 至少 4 个 16 B 块：bf16 `mid`（`I` 192）为 4，bf16 `mid`（`I` 320 / 384 / 576）与 f32 `mid`（`I` 192）为 8，f32 `mid`（`I` 320 / 384 / 576）为 16；`row_quant_decode` 一个 wave 一行（即 L = 64）。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M4096 的 bf16 `mid`（45056 行，L 8；MI308X，80 个 CU） | 1408 | 1408 | 8 | 约 2.2 轮 |
  | Qwen TP2 M3 的 `mid`（`row_quant_decode`，3 × 11 个槽列 = 33 行） | 9 | 9 | 8 | 一轮 |

- **数据放置**：整行在寄存器里，不用 LDS、没有 barrier。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；只有「读 → 等 → 归约 → 写」）：

```text
row_quant_fp8（一行由相邻 L 个 lane 分摊，L = 4 / 8 / 16；一个 WG 256/L 行）
  发读本行的 16 B 块（lane l 取第 l、l+L、… 块）→ 等 → |值| 最大
  → L 个 lane 间逐步取最大 → scale（全零行取 1）→ 每行第 0 个 lane 写 scale
  → 商：[scale ≥ 2^-64] 倒数 + 2 次修正（bf16、f32 输入都是），否则逐值除法 → 打包 FP8 → 写回
row_quant_decode（一个 wave 一行）
  发读整行 → 等 → wave 内最大值 → scale
  → 商：[行最大值在快路径范围] 倒数 + 2 次修正，否则逐值除法 → 写 FP8 → lane 0 写 scale
```

记号：`→` 必要先后；「等」= 用前等读到达；L = 一行由几个相邻 lane 分摊；`[条件]` = 只在条件成立时做；倒数 + 2 次修正 = 与除法逐位相同的商（2.3）。

- **关键设计**：每条读写指令覆盖一段连续内存；prefill 的 `mid` 已是 bf16，读的字节减半：是写 f32 `mid` 时的 0.66–0.80×。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- `row_quant_fp8` 的分摊：lane `l` 取第 `l`、`l+L`、… 个 16 B 块，所以 L 个 lane 的同一条读写指令覆盖一段连续内存；L 取能整除块数、且每 lane 至少 4 块的最大的 2 的幂（4–64），「至少 4 块」这条下限的理由依据未记录。
- `row_quant_decode` 只搬 0.04–0.17 MB、耗时 2.4–4.1 µs，几乎全是 kernel 的固定开销（单卡测量），所以槽对 Down 从 M3 起才划算（1.4）；一个 WG 4 个 wave、4 行。
- 量化规则见 2.3；两个 kernel 都修正 2 次，bf16 的 prefill `mid` 也是（修正 1 次只用在 `x` 的量化点）。

</details>

### 3.4 Down

#### A. decode 单槽 / 混合

- **用在哪**：#1–#3 的 ④：Qwen `M ≤ 2`（单槽版）、DS、MTP 与 Pro（混合版；都是整个 decode 档，DS AR 的 decode 档在 CUDA graph 捕获里只到 M9（`w2h_only` 层同），1.4），标签 `a8w4_down_decode[_mixed]_{ar,rs}`；DS TP4 M 2–6 的混合版是[整层单 kernel](#整层单-kernel) `a8w4_decode_fused_ar` 里的 Down WG（Ⓕ）；DS TP4 `w2h_only` 层 M 1–16 是[读 w2h 的整层单 kernel](#读-w2h-的整层单-kernel) `a8w4_decode_fused_h_ar` 里的 Down WG（Ⓕ + Ⓦ：读 w2h 的一片，出口按片收齐），DS DP4 `w2h_only` 层 `M_r` 1–4 是 DP 版 `a8w4_decode_fused_h_ag_rs` 里的（路由先从本卡路由字轮询，出口只送 home 卡）。
- **输入 → 输出**：f32 `mid` `[M, 槽列, I]`、路由、Down 权重（混合版另有 shared 的 FP8 权重）→ 本卡 f32 partial，收尾经 [decode 交换](#a-decode-交换) 写 bf16 `out`。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>单槽版</td><td>#1：Qwen <code>M ≤ 2</code></td><td>2（wave 上限）</td><td>50–60 → 8</td><td>4.5–5.8 KiB</td><td>1 个 token × 32 列（两个 16 列块，行成对），走完整个 K</td><td>11</td><td>2–3 → 5–6</td><td>1×1（不按输出切，收尾经 LDS 相加）</td><td>一个槽列的路由对这 32 列的贡献</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen（#1） · 主路径</summary><pre>序言（每个 wave）
  lane 0–11 各写一张，把本 wave 自己的一套小表写进 LDS
  读本槽列的 expert id、路由权重与首个 routed id | 发读本路由的 f32 mid 行
  → 等 id → 发读前几块权重（单槽：3 块；混合：全部）：每 4 块先发 1 个指数差字
     [Pro 的 routed wave] 16 B 布局全部先发：每块先 1 个指数差字，再每个 128-K 块一条 16 B（两块交替）
     [shared wave] FP8 权重全部先发，没有指数差字
  → 发读这两个 16 列块的通道因子
  → 等 mid 行 → wave 内 |值| 最大 → scale → 量化（倒数 + 2 次修正；[极端行] 逐值除法）写进本 wave 的 LDS 段
    （每个 wave 只读自己写的，不要 b）
稳态：每个 64-K 步 i
  [i ≥ 1 且还有没发的块] 补发第 i+2 块（它是 4 的倍数时先发指数差字）
  → 从 LDS 读激活 → 等 W(i) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条）
  [Qwen TP4 最后一步] 后 32 个 K 全是补零：每行只解、只算前一半（共 2 条 MFMA）
  [shared wave] 不解码，每块 2 条 MFMA
稳态（Pro 的 routed wave，16 B 布局，代替上面的 64-K 步）：每个 128-K 块 kc
  从 LDS 读激活两次 16 B（K 段 g 取这块的第 32g..32g+31 个 K）→ 等 W(kc)
  → 两块各查一次 LDS 小表、各解 4 个字 → 8 条 MFMA（2 块 × 4 条，两块交替）
收尾
  × 通道因子 × scale × 路由权重（屏蔽的槽选成 0）→ lane &lt; 16 写进 LDS 的 partial 区（16 B 布局：lane i 写两块各自的第 i 列）
  → b（全程唯一一次）→ decode 交换（3.5 A：wave 0、1 各换一个 16 列块）</pre></details></td></tr>
<tr><td>混合版</td><td>#2、#3：DS / MTP 整个 decode 档</td><td>2 / 4（寄存器）</td><td>86 → 5 / 104 → 4</td><td>6.1 / 3.1 KiB</td><td>同上</td><td>8 / 4</td><td>2 → 4 / 1 → 4</td><td>同上</td><td>同上；DS 的 shared 拆给两个 wave、各管一个 16 列块</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS / MTP（#2、#3） · 主路径</summary><pre>序言（每个 wave）
  lane 0–11 各写一张，把本 wave 自己的一套小表写进 LDS
  读本槽列的 expert id、路由权重与首个 routed id | 发读本路由的 f32 mid 行
  → 等 id → 发读前几块权重（单槽：3 块；混合：全部）：每 4 块先发 1 个指数差字
     [Pro 的 routed wave] 16 B 布局全部先发：每块先 1 个指数差字，再每个 128-K 块一条 16 B（两块交替）
     [shared wave] FP8 权重全部先发，没有指数差字
  → 发读这两个 16 列块的通道因子
  → 等 mid 行 → wave 内 |值| 最大 → scale → 量化（倒数 + 2 次修正；[极端行] 逐值除法）写进本 wave 的 LDS 段
    （每个 wave 只读自己写的，不要 b）
稳态：每个 64-K 步 i
  [i ≥ 1 且还有没发的块] 补发第 i+2 块（它是 4 的倍数时先发指数差字）
  → 从 LDS 读激活 → 等 W(i) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条）
  [Qwen TP4 最后一步] 后 32 个 K 全是补零：每行只解、只算前一半（共 2 条 MFMA）
  [shared wave] 不解码，每块 2 条 MFMA
稳态（Pro 的 routed wave，16 B 布局，代替上面的 64-K 步）：每个 128-K 块 kc
  从 LDS 读激活两次 16 B（K 段 g 取这块的第 32g..32g+31 个 K）→ 等 W(kc)
  → 两块各查一次 LDS 小表、各解 4 个字 → 8 条 MFMA（2 块 × 4 条，两块交替）
收尾
  × 通道因子 × scale × 路由权重（屏蔽的槽选成 0）→ lane &lt; 16 写进 LDS 的 partial 区（16 B 布局：lane i 写两块各自的第 i 列）
  → b（全程唯一一次）→ decode 交换（3.5 A：wave 0、1 各换一个 16 列块）</pre></details></td></tr>
<tr><td>整层单 kernel 的 Down</td><td>#2：DS TP4 M 2–6</td><td>2（寄存器）</td><td>96 → 5（整个 kernel 的数）</td><td>6.1 KiB（与 Gate/Up 任务共用一块）</td><td>同上</td><td>8</td><td>2 → 4</td><td>同上</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS TP4（#2，M 2–6） · 主路径 + Ⓕ 整层单 kernel</summary><pre>序言（每个 wave）
  lane 0–11 各写一张，把本 wave 自己的一套小表写进 LDS
  读本槽列的 expert id、路由权重与首个 routed id | 读本 WG 的奇偶字（一个 WG 一字） ◀Ⓕ
  → 等 id → 发读前几块权重（单槽：3 块；混合：全部）：每 4 块先发 1 个指数差字
     [Pro 的 routed wave] 16 B 布局全部先发：每块先 1 个指数差字，再每个 128-K 块一条 16 B（两块交替）
     [shared wave] FP8 权重全部先发，没有指数差字
  → 发读这两个 16 列块的通道因子
  → 系统级轮询落地区 [奇偶] 里本路由的 mid 行：先每 lane 一字（间隔 sleep 4），再整行，到没有哨兵为止（有界，超时置 decode 错误位） ◀Ⓕ
  → wave 内 |值| 最大 → scale → 量化（倒数 + 2 次修正；[极端行] 逐值除法）写进本 wave 的 LDS 段 ◀Ⓕ
    （每个 wave 只读自己写的，不要 b）
稳态：每个 64-K 步 i
  [i ≥ 1 且还有没发的块] 补发第 i+2 块（它是 4 的倍数时先发指数差字）
  → 从 LDS 读激活 → 等 W(i) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条）
  [Qwen TP4 最后一步] 后 32 个 K 全是补零：每行只解、只算前一半（共 2 条 MFMA）
  [shared wave] 不解码，每块 2 条 MFMA
稳态（Pro 的 routed wave，16 B 布局，代替上面的 64-K 步）：每个 128-K 块 kc
  从 LDS 读激活两次 16 B（K 段 g 取这块的第 32g..32g+31 个 K）→ 等 W(kc)
  → 两块各查一次 LDS 小表、各解 4 个字 → 8 条 MFMA（2 块 × 4 条，两块交替）
收尾
  × 通道因子 × scale × 路由权重（屏蔽的槽选成 0）→ lane &lt; 16 写进 LDS 的 partial 区（16 B 布局：lane i 写两块各自的第 i 列）
  → b（全程唯一一次）→ decode 交换（3.5 A：wave 0、1 各换一个 16 列块）
  线程 0 把本 WG 的奇偶字异或 1 ◀Ⓕ</pre></details></td></tr>
<tr><td>读 w2h 的整层单 kernel 的 Down</td><td>#2：DS TP4 <code>w2h_only</code> 层 M 1–16（捕获里 1–9）</td><td>2（寄存器）</td><td>96 → 5（整个 kernel 的数；M = 1 先解码的版本 103 → 4）</td><td>6.1 KiB（与 Gate/Up 任务共用一块）</td><td>1 个 token × 本卡 <code>H</code>/4 行里的 32 列（两个 16 列块，不成对）× K 的一片（卡 z 的 <code>I</code>）</td><td>8</td><td>2 → 4</td><td>同上</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS TP4 w2h_only（#2，M 1–16） · 主路径 + Ⓕ 整层单 kernel + Ⓦ 读 w2h</summary><pre>序言（每个 wave）
  lane 0–11 各写一张，把本 wave 自己的一套小表写进 LDS
  读本槽列的 expert id、路由权重与首个 routed id | 读本 WG 的奇偶字（一个 WG 一字；WG = token × 本卡 H/4 行里的 32 列 × K 的第 z 片） ◀ⒻⓌ
  → 等 id → 发读前几块权重（单槽：3 块；混合：全部）：每 4 块先发 1 个指数差字
     [Pro 的 routed wave] 16 B 布局全部先发：每块先 1 个指数差字，再每个 128-K 块一条 16 B（两块交替）
     [w2h 的 routed wave] w2h 第 z 片全部先发：两块各 4 个整 128-K 块一条 16 B 与 1 个指数差字；尾组（两片的 64-K 尾合一个 128-K 块）只读本片那半块，每 lane 8 B 与它那组的字 ◀Ⓦ
     [shared wave] FP8 权重全部先发，没有指数差字
  → 发读这两个 16 列块的通道因子
  → [w2h 的 routed wave，M = 1] 等这片权重 → 查 LDS 小表全部解码成 MFMA 操作数，留在寄存器（空 asm 钉住，不推迟到 mid 到达之后） ◀Ⓦ
  → 系统级轮询落地区 [奇偶, 片 z] 里本路由的 mid 行（卡 z 推来的）：先每 lane 一字（间隔 sleep 4），再整行，到没有哨兵为止（有界，超时置 decode 错误位） ◀ⒻⓌ
  → wave 内 |值| 最大 → scale → 量化（倒数 + 2 次修正；[极端行] 逐值除法）写进本 wave 的 LDS 段 ◀Ⓕ
    （每个 wave 只读自己写的，不要 b）
稳态：每个 64-K 步 i
  [i ≥ 1 且还有没发的块] 补发第 i+2 块（它是 4 的倍数时先发指数差字）
  → 从 LDS 读激活 → 等 W(i) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条）
  [Qwen TP4 最后一步] 后 32 个 K 全是补零：每行只解、只算前一半（共 2 条 MFMA）
  [shared wave] 不解码，每块 2 条 MFMA
稳态（Pro 的 routed wave，16 B 布局，代替上面的 64-K 步）：每个 128-K 块 kc
  从 LDS 读激活两次 16 B（K 段 g 取这块的第 32g..32g+31 个 K）→ 等 W(kc)
  → 两块各查一次 LDS 小表、各解 4 个字 → 8 条 MFMA（2 块 × 4 条，两块交替）
稳态（w2h 的 routed wave，代替上面的 64-K 步）：4 个整 128-K 块同 Pro；尾组每块解一次 8 B、2 条 MFMA；[M = 1] 不再解码，只做 MFMA ◀Ⓦ
收尾
  × 通道因子 × scale × 路由权重（屏蔽的槽选成 0）→ lane &lt; 16 写进 LDS 的 partial 区（16 B 布局：lane i 写两块各自的第 i 列）
  → b（全程唯一一次）→ 片出口（wave 0、1 各一个 16 列块：partial 写穿进 4 张卡的出口槽，收卡 z 这些列的 4 片、按片序加、写 bf16，3.2 A 读 w2h 的整层单 kernel） ◀Ⓦ
  线程 0 把本 WG 的奇偶字异或 1 ◀Ⓕ</pre></details></td></tr>
<tr><td>混合版（16 B 布局）</td><td>#2、#3：Pro 整个 decode 档（M ≤ 22，DP <code>M_r</code> ≤ 2）</td><td>3（寄存器）</td><td>68 → 7</td><td>4.6 KiB</td><td>1 个 token × 32 列（两个 16 列块，不成对），走完整个 K</td><td>8</td><td>2 → 6</td><td>同上</td><td>6 个 routed 槽列各一个 wave；shared 拆给两个 wave、各管一个 16 列块</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro（#2、#3） · 主路径</summary><pre>序言（每个 wave）
  lane 0–11 各写一张，把本 wave 自己的一套小表写进 LDS
  读本槽列的 expert id、路由权重与首个 routed id | 发读本路由的 f32 mid 行
  → 等 id → 发读前几块权重（单槽：3 块；混合：全部）：每 4 块先发 1 个指数差字
     [Pro 的 routed wave] 16 B 布局全部先发：每块先 1 个指数差字，再每个 128-K 块一条 16 B（两块交替）
     [shared wave] FP8 权重全部先发，没有指数差字
  → 发读这两个 16 列块的通道因子
  → 等 mid 行 → wave 内 |值| 最大 → scale → 量化（倒数 + 2 次修正；[极端行] 逐值除法）写进本 wave 的 LDS 段
    （每个 wave 只读自己写的，不要 b）
稳态：每个 64-K 步 i
  [i ≥ 1 且还有没发的块] 补发第 i+2 块（它是 4 的倍数时先发指数差字）
  → 从 LDS 读激活 → 等 W(i) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条）
  [Qwen TP4 最后一步] 后 32 个 K 全是补零：每行只解、只算前一半（共 2 条 MFMA）
  [shared wave] 不解码，每块 2 条 MFMA
稳态（Pro 的 routed wave，16 B 布局，代替上面的 64-K 步）：每个 128-K 块 kc
  从 LDS 读激活两次 16 B（K 段 g 取这块的第 32g..32g+31 个 K）→ 等 W(kc)
  → 两块各查一次 LDS 小表、各解 4 个字 → 8 条 MFMA（2 块 × 4 条，两块交替）
收尾
  × 通道因子 × scale × 路由权重（屏蔽的槽选成 0）→ lane &lt; 16 写进 LDS 的 partial 区（16 B 布局：lane i 写两块各自的第 i 列）
  → b（全程唯一一次）→ decode 交换（3.5 A：wave 0、1 各换一个 16 列块）</pre></details></td></tr>
</tbody>
</table>

  - grid = (`H`/32, `M`)：x 维 = 32 列一组，y 维 = token。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M1（MI308X，80 个 CU） | (80, 1) | 80 | 2 | 一轮 |
  | DS M1 / M2（MI308X） | (160, 1) / (160, 2) | 160 / 320 | 2 | 一轮 / 两轮 |
  | Pro TP8 M1 / M22（MI300X，304 个 CU） | (224, 1) / (224, 22) | 224 / 4928 | 3 | 一轮 / 约 5.4 轮 |

  - 核内量化 `mid`，不另起行量化 kernel。
- **数据放置**：每个 wave 把自己那条路由的 `mid` 行量化后放进 LDS 自己的一段；权重直读寄存器，单槽版先发 3 块，混合版全部先发；Pro 的权重读按非临时策略发（同 3.2 A），读 16 B 布局（2.1）：每个 16 列块每个 128-K 块一条 16 B（一行一个 32-K 组）、整个 `K` 一个指数差字，两块各一条累加链。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；每个 wave 独立走，到最后才汇合）：

```text
序言（每个 wave）
  lane 0–11 各写一张，把本 wave 自己的一套小表写进 LDS
  读本槽列的 expert id、路由权重与首个 routed id | 发读本路由的 f32 mid 行
  → 等 id → 发读前几块权重（单槽：3 块；混合：全部）：每 4 块先发 1 个指数差字
     [Pro 的 routed wave] 16 B 布局全部先发：每块先 1 个指数差字，再每个 128-K 块一条 16 B（两块交替）
     [shared wave] FP8 权重全部先发，没有指数差字
  → 发读这两个 16 列块的通道因子
  → 等 mid 行 → wave 内 |值| 最大 → scale → 量化（倒数 + 2 次修正；[极端行] 逐值除法）写进本 wave 的 LDS 段
    （每个 wave 只读自己写的，不要 b）
稳态：每个 64-K 步 i
  [i ≥ 1 且还有没发的块] 补发第 i+2 块（它是 4 的倍数时先发指数差字）
  → 从 LDS 读激活 → 等 W(i) → 查 LDS 小表解码 → 4 条 MFMA（2 行 × 2 条）
  [Qwen TP4 最后一步] 后 32 个 K 全是补零：每行只解、只算前一半（共 2 条 MFMA）
  [shared wave] 不解码，每块 2 条 MFMA
稳态（Pro 的 routed wave，16 B 布局，代替上面的 64-K 步）：每个 128-K 块 kc
  从 LDS 读激活两次 16 B（K 段 g 取这块的第 32g..32g+31 个 K）→ 等 W(kc)
  → 两块各查一次 LDS 小表、各解 4 个字 → 8 条 MFMA（2 块 × 4 条，两块交替）
收尾
  × 通道因子 × scale × 路由权重（屏蔽的槽选成 0）→ lane < 16 写进 LDS 的 partial 区（16 B 布局：lane i 写两块各自的第 i 列）
  → b（全程唯一一次）→ decode 交换（3.5 A：wave 0、1 各换一个 16 列块）
```

记号：`→` 必要先后；`|` 穿插；「等 X」= 用前等 X 到达；`b` = WG barrier（全程一次）；`W(i)` = 第 `i` 个 64-K 步（Pro 16 B：第 `kc` 个 128-K 块）的权重；`[条件]` = 只在条件成立时做。

<details><summary>Ⓕ 整层单 kernel · DS TP4 的 #2（M 2–6）：序言不读 mid 行、改读本 WG 的奇偶字；权重读发完后系统级轮询落地区里本路由的 mid 行（数据即旗，有界）再量化；最后线程 0 翻转奇偶字</summary>

```diff
-   读本槽列的 expert id、路由权重与首个 routed id | 发读本路由的 f32 mid 行
+   读本槽列的 expert id、路由权重与首个 routed id | 读本 WG 的奇偶字（一个 WG 一字）
  …
-   → 等 mid 行 → wave 内 |值| 最大 → scale → …
+   → 系统级轮询落地区 [奇偶] 里本路由的 mid 行：先每 lane 一字（间隔 sleep 4），再整行，到没有哨兵为止（有界，超时置 decode 错误位）
+   → wave 内 |值| 最大 → scale → 量化（倒数 + 2 次修正；[极端行] 逐值除法）写进本 wave 的 LDS 段
  …
    → b（全程唯一一次）→ decode 交换（3.5 A：wave 0、1 各换一个 16 列块）
+   线程 0 把本 WG 的奇偶字异或 1
```

</details>

<details><summary>Ⓦ 读 w2h · DS TP4 `w2h_only` 层的 #2（M 1–16）：在 Ⓕ 上，WG 管 K 的一片（卡 z 的 `I`），routed wave 读 w2h 的这一片（16 B 布局，尾组只读半块），轮询落地区里卡 z 推来的 mid 行，出口按片收齐；M = 1 时轮询前先把这一片解码好、留在寄存器</summary>

```diff
~ 「读本 WG 的奇偶字（一个 WG 一字）」→「读本 WG 的奇偶字（一个 WG 一字；WG = token × 本卡 H/4 行里的 32 列 × K 的第 z 片）」
       [Pro 的 routed wave] 16 B 布局全部先发：…
+      [w2h 的 routed wave] w2h 第 z 片全部先发：两块各 4 个整 128-K 块一条 16 B 与 1 个指数差字；尾组（两片的 64-K 尾合一个 128-K 块）只读本片那半块，每 lane 8 B 与它那组的字
  …
    → 发读这两个 16 列块的通道因子
+   → [w2h 的 routed wave，M = 1] 等这片权重 → 查 LDS 小表全部解码成 MFMA 操作数，留在寄存器（空 asm 钉住，不推迟到 mid 到达之后）
  …
    → 两块各查一次 LDS 小表、各解 4 个字 → 8 条 MFMA（2 块 × 4 条，两块交替）
+ 稳态（w2h 的 routed wave，代替上面的 64-K 步）：4 个整 128-K 块同 Pro；尾组每块解一次 8 B、2 条 MFMA；[M = 1] 不再解码，只做 MFMA
~ 「系统级轮询落地区 [奇偶] 里本路由的 mid 行」→「系统级轮询落地区 [奇偶, 片 z] 里本路由的 mid 行（卡 z 推来的）」
~ 「→ decode 交换（3.5 A：wave 0、1 各换一个 16 列块）」→「→ 片出口（wave 0、1 各一个 16 列块：partial 写穿进 4 张卡的出口槽，收卡 z 这些列的 4 片、按片序加、写 bf16，3.2 A 读 w2h 的整层单 kernel）」
```

</details>

- **关键设计**：WG 只在求和前汇合一次，每个 wave 在量化之前就把权重读发出去，`out` 也不用预清零：单槽版先发 3 块是全部先发的 0.83–0.92×（DS M1–3）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 一个 WG 把 token 的全部路由加完，`out` 不用预清零、也不要另外的求和 kernel；每个 wave 自带一套小表（只读自己写的）。
- 先发多少：单槽版先发 3 块，DS M1–3 0.83–0.92×（对 9 块全部先发）；混合版全部先发（只先发 3 块是 1.00–1.03×）。
- 每个 wave 序言里最先发 `mid` 行的读，再读 expert id、发前几块权重与通道因子；量化是 f32 输入，修正 2 次（2.3）。
- DS 的 shared 拆给两个 wave：它的 FP8 权重字节是 routed 的两倍，一个 wave 会拖住整个 WG 的求和；拆后 wave 数是 4 的倍数，每个 SIMD 一样多。只在再加一个 wave 正好凑成 4 的倍数、且 LDS 放得下（最多 16 个 wave）时拆；MTP 不拆：拆了是 5 个 wave，慢 4–7%。
- 补零的 `I`（Qwen TP4）：最后一个 64-K 步的后 32 个 K 全是补零，只算前一半（一条 MFMA 而不是两条）。
- 屏蔽的槽用 select 丢掉（不管权重与 `mid` 是什么），全屏蔽的 token 得 +0。
- LDS：每个 wave 自己的 `mid` 行、各 wave 的 partial、每 wave 一套小表；各 wave 只读自己写的，MFMA 前不用 WG barrier。
- Pro 的 16 B 布局（对 8 B 布局 `b235c45e3` 同窗 A/B，M1–4 各 4 轮、其余 2 轮，比 kernel 耗时，含 decode 交换的等待）：TP8 M1 / 2 / 4 / 8 / 16 为 0.973 / 0.979 / 0.996 / 0.986 / 0.983×，DP8 `M_r` 1 / 2 为 0.985 / 0.987×；例：M1 9.32 → 9.06 µs（1.28 → 1.32 TB/s，占峰值 24 → 25% / 可达 28 → 29%），M16 56.1 → 55.2 µs（2.35 → 2.39 TB/s，44 → 45% / 52%）。寄存器 66 → 68，仍 7 个 wave。

</details>

#### B. decode 槽对

- **用在哪**：#1–#3 的 ④：Qwen `M ≥ 3`；多一个 shared wave 的 DS 变体白名单形状不用（DS 的 decode 全走混合，1.4），标签 `a8w4_down_decode_pq[_mixed]_{ar,rs}`。
- **输入 → 输出**：`a8w4_row_quant_decode` 量化好的 FP8 `mq` `[M·槽列, I]` 与 `ms`、路由、Down 权重 → 本卡 f32 partial，收尾经 decode 交换写 bf16 `out`。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>Qwen TP2 / TP4</td><td>#1：Qwen <code>M ≥ 3</code></td><td>9（寄存器）/ 10（wave 上限）</td><td>70 → 7 / 62 → 8</td><td>4.5 / 2.9 KiB</td><td>1 个 token × 16 列，走完整个 K</td><td>3（min(槽对数, 3)）</td><td>0–1 → 6–7 / 7–8</td><td>1×1（不按输出切）</td><td>一次一个槽对（槽 <code>2p</code>、<code>2p+1</code>，块成对）；槽对多时分轮（Qwen 6 对、3 个 wave、两轮）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen（#1） · 主路径</summary><pre>序言（每个 wave）
  把一套小表（lane 0–11 各写一张）和一行全 0 写进 LDS（各 wave 把同样的字节写到同一处，只读自己写的）
  读各轮两个槽的 expert id、路由权重（越界的槽改指最后一个真实槽，结果之后丢掉）
  | 发读各轮的 mq 行（lane &lt; 32 低槽、≥ 32 高槽）与两个槽的 ms
  → 等 id → 按轮次顺序发读前 6 块权重（块成对：一条 16 B 读取两个槽的同一步；每 4 步先发指数差字）
  → 发读各轮两个槽的通道因子
  → 等 mq 行 → 写进本 wave 的 LDS 段（不要 b）
稳态：每轮 r、每个 64-K 步（各轮的步连续编号）
  [步号 ≥ 1 且还有没发的块] 补发第「步号 + 5」块
  → 从 LDS 读激活（第 m 行只在本槽对应的 K 段放 mq，其余读全 0 行）→ 等这一步的权重 → 解码 → 4 条 MFMA
  每轮末：低槽取第 0 / 8 行、高槽取第 1 / 9 行，× 各自的通道因子 × ms × 路由权重（屏蔽的选 0）→ 加进本 wave 的和
[shared wave（DS）] 发读 shared 的 mq 行 | 全部 FP8 块、通道因子、id、路由权重、ms → 等 mq → 写 LDS → 每块 2 条 MFMA
                    → × 通道因子 × ms × 路由权重（不算 shared 的 token 选 0）
收尾
  lane 0–7 与 40–47 把第 0 / 8 行写进 LDS → b
  → wave 0：每个 wave 的列 n 与 n+8 相加 → 各 wave 相加（shared 最后）→ decode 交换（3.5 A）</pre></details></td></tr>
<tr><td>DS</td><td>#2、#3：白名单形状不用（DS 的 decode 全走混合）</td><td>8（wave 上限）</td><td>62 → 8</td><td>5.1 KiB</td><td>同上</td><td>3 + 1 个 shared wave</td><td>1 → 8</td><td>同上</td><td>同上；shared wave 算 shared</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS（#2、#3） · 主路径</summary><pre>序言（每个 wave）
  把一套小表（lane 0–11 各写一张）和一行全 0 写进 LDS（各 wave 把同样的字节写到同一处，只读自己写的）
  读各轮两个槽的 expert id、路由权重（越界的槽改指最后一个真实槽，结果之后丢掉）
  | 发读各轮的 mq 行（lane &lt; 32 低槽、≥ 32 高槽）与两个槽的 ms
  → 等 id → 按轮次顺序发读前 6 块权重（块成对：一条 16 B 读取两个槽的同一步；每 4 步先发指数差字）
  → 发读各轮两个槽的通道因子
  → 等 mq 行 → 写进本 wave 的 LDS 段（不要 b）
稳态：每轮 r、每个 64-K 步（各轮的步连续编号）
  [步号 ≥ 1 且还有没发的块] 补发第「步号 + 5」块
  → 从 LDS 读激活（第 m 行只在本槽对应的 K 段放 mq，其余读全 0 行）→ 等这一步的权重 → 解码 → 4 条 MFMA
  每轮末：低槽取第 0 / 8 行、高槽取第 1 / 9 行，× 各自的通道因子 × ms × 路由权重（屏蔽的选 0）→ 加进本 wave 的和
[shared wave（DS）] 发读 shared 的 mq 行 | 全部 FP8 块、通道因子、id、路由权重、ms → 等 mq → 写 LDS → 每块 2 条 MFMA
                    → × 通道因子 × ms × 路由权重（不算 shared 的 token 选 0）
收尾
  lane 0–7 与 40–47 把第 0 / 8 行写进 LDS → b
  → wave 0：每个 wave 的列 n 与 n+8 相加 → 各 wave 相加（shared 最后）→ decode 交换（3.5 A）</pre></details></td></tr>
</tbody>
</table>

  - grid = (`H`/16, `M`)：x 维 = 16 列一组，y 维 = token。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M3（MI308X，80 个 CU） | (160, 3) | 480 | 9 | 一轮 |
  | DS M4（MI308X） | (320, 4) | 1280 | 8 | 两轮 |

- **数据放置**：每个 wave 把各轮的 `mq` 行与一行全 0 放进 LDS（只读自己写的）；先发 6 块权重，用掉一块补发一块。
- **流水线**（图例见 [3.1 A](#a-dp-入口)）：

```text
序言（每个 wave）
  把一套小表（lane 0–11 各写一张）和一行全 0 写进 LDS（各 wave 把同样的字节写到同一处，只读自己写的）
  读各轮两个槽的 expert id、路由权重（越界的槽改指最后一个真实槽，结果之后丢掉）
  | 发读各轮的 mq 行（lane < 32 低槽、≥ 32 高槽）与两个槽的 ms
  → 等 id → 按轮次顺序发读前 6 块权重（块成对：一条 16 B 读取两个槽的同一步；每 4 步先发指数差字）
  → 发读各轮两个槽的通道因子
  → 等 mq 行 → 写进本 wave 的 LDS 段（不要 b）
稳态：每轮 r、每个 64-K 步（各轮的步连续编号）
  [步号 ≥ 1 且还有没发的块] 补发第「步号 + 5」块
  → 从 LDS 读激活（第 m 行只在本槽对应的 K 段放 mq，其余读全 0 行）→ 等这一步的权重 → 解码 → 4 条 MFMA
  每轮末：低槽取第 0 / 8 行、高槽取第 1 / 9 行，× 各自的通道因子 × ms × 路由权重（屏蔽的选 0）→ 加进本 wave 的和
[shared wave（DS）] 发读 shared 的 mq 行 | 全部 FP8 块、通道因子、id、路由权重、ms → 等 mq → 写 LDS → 每块 2 条 MFMA
                    → × 通道因子 × ms × 路由权重（不算 shared 的 token 选 0）
收尾
  lane 0–7 与 40–47 把第 0 / 8 行写进 LDS → b
  → wave 0：每个 wave 的列 n 与 n+8 相加 → 各 wave 相加（shared 最后）→ decode 交换（3.5 A）
```

记号：`→` 必要先后；`|` 穿插；「等」= 用前等读到达；`b` = WG barrier；块成对 = 一条 16 B 读取两个槽同一步的权重；`[条件]` = 只在条件成立时做。

- **关键设计**：一条 16 B 读同时取两个槽同一步的权重；先行量化多一个小 kernel，M ≥ 3 才摊得开：Qwen TP2 M3 槽对是单槽的 0.98×。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- LDS 里还有小表（各 wave 把同样的字节写到同一处）和一行全 0：屏蔽位置的激活读那一行。
- 算槽对的 3 个 wave：2 个或 4 个都会慢到 1.07×。
- 先发 6 块：DS M16 0.94×（对全部先发）；按轮次顺序发，用掉一块补发一块；序言里各轮 `mq` 行的读最先发，写进 LDS 不要 barrier。
- 除不尽多出来的位置、`TOPK` 为奇数时空着的高槽，都改指最后一个真实的槽、结果用 select 丢掉：空闲的 wave 白算一遍，换所有 wave 控制流相同。
- 分轮：每个 wave 走 ⌈槽对数 / n⌉ 轮，第 `r` 轮 wave `w` 算第 `w + r·n` 对。
- 槽对怎么从一条 MFMA 里取出两个槽的结果见 2.2「块成对」。
- 先行量化的 kernel 几乎全是固定开销（3.3），所以单槽 → 槽对的交点在 M3（1.4）。

</details>

#### C. stream

- **用在哪**：stream 档 #4–#8 的 ④（DS AR 在 CUDA graph 捕获里从 M10 起，1.4），标签 `a8w4_down_stream_bmB`；#9、#10 的流式 `Down_tp` 用同一个计算体（[3.5 D](#d-求和藏进-down-的列块)）。DS DP4 `M_r` 256–864 换 H 切的 `a8w4_down_stream_h_bmB_sh_g128`（读 w2h，本卡 `H`/4 列、整个 `K`，按片从落地槽搬进 LDS、按 1×128 组合并组 scale，[3.5 E2](#e2-stream-档的-h-切)）。
- **输入 → 输出**：FP8 `mq` `[M·TOPK, I]`、`ms`、排序行、Down 权重 → Qwen：原子加进 bf16 `out` `[M, H]`（前端已清零）；DS / MTP / Pro：按排序行写 bf16 `routes`。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>块 16，单 wave</td><td>不带求和的 Down（#4–#8）：Qwen / DS、MTP / Pro（16 B 布局）</td><td>20 / 16 / 20（寄存器）</td><td>88 → 5 / 116 → 4 / 92 → 5</td><td>1.1 KiB</td><td>16 行 × 256 列，每对 16 列块走完整个 K</td><td>1</td><td>1 → 5 / 4 / 5</td><td>1×1</td><td>16 个 16 列块，两两一对、一对一对地算</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · 块 16，单 wave · 主路径</summary><pre>序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各子块排序行号）→ 等
  → 有效子块数 S（S = 0 跳过计算；Down_tp 里非计算角色也跳过，见 3.5 D）
  [共享激活（块 32 / 64，多 wave）] 跨 lane 置换取每行的路由号 → 全 WG 分工发读 mq 行（排在权重读之前）
  [拆分布局（Qwen TP2 块 64）] 最后一个子块的 mq 各 lane 直接读进寄存器
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等；[拆分布局] 行在 out 里的偏移与行 scale 写进 LDS 表）
  → 发读本 wave 的通道因子 → 发读前 P 对的全部权重块与指数差字（16 B 布局：指数差字在前）
  → 等通道因子 → 写进本 wave 的 LDS 区
  [共享激活] 等 mq → 写进 LDS → b → 读进寄存器常驻（或留在 LDS 每步现读，按块大小见上面的数据放置）
  [不共享（块 16）] 各 wave 自己发读本块 mq 行进寄存器
  [原子加（Qwen）] 跨 lane 置换算出每行在 out 里的偏移与行 scale；记下每个子块的 16 行是否全有效
  [8 B 布局] 等对 0 的指数差字 → 跨 16 个 lane 交换成本 lane 要的那份
稳态（8 B 布局）：每对 u
  [u + P &lt; 对数] 发读对 u+P 的指数差字
  → [默认] 等对 u+1 的指数差字 → 跨 16 lane 交换（提前一对）
  → 每个 64-K 步 k：[有对 u+P] 发读它的第 k 块 | [现读] 从 LDS 读 A(k) | 等 W(u,k) → 查小表解码 → 4·S 条 MFMA
  → [不共享且 I &gt; 512] 这时才交换对 u+1 的指数差字（换来的字不跨本对 MFMA 常驻）
  → 收尾（对 u）：从 LDS 读这两块的通道因子 → × 通道因子 × 行 scale → bf16
     [写 routes（DS / MTP）] 按排序行写 routes（Down_tp 写穿）
     [原子加（Qwen）] 原子加进 out（每条加相邻两个 bf16；子块不满 16 行时逐行判断）
  → 调度屏障：下一对的指令不挪到这之前；写出在后台完成，下一对的权重读已在本对发出
稳态（Pro，16 B 布局）：每对 u
  [u + P &lt; 对数] 发读对 u+P 两块的指数差字
  → 每个 128-K 块 kc：[有对 u+P] 发读它两块的第 kc 个 128-K 块 | [现读] 从 LDS 读 A(kc)（两次 16 B）
       | 等 W(u,kc) → 两块各查一次小表、各解 4 个字 → 8·S 条 MFMA（两块各一条链）
  → 收尾（对 u）：从 LDS 读两块的通道因子 → × 通道因子 × 行 scale → bf16
     [块 16 / 32] 每块按排序行写 8 B 到 routes（lane 16q + t：第 4q..4q+3 个通道）
     [块 64] lane 16q + t 与 16(q ^ 1) + t 对换一半 → 8 个连续通道，按排序行写 16 B（Down_tp 写穿）
  → 调度屏障（同上）</pre></details></td></tr>
<tr><td>块 32</td><td>不带求和：DS、MTP / Pro（16 B 布局）</td><td>3 / 4（LDS）</td><td>118 → 4 / 88 → 5</td><td>20.6 / 14.6 KiB</td><td>32 行 × 512 列，同上</td><td>4</td><td>1 → 3 / 4</td><td>1×4</td><td>8 个 16 列块（4 对）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · 块 32 · 主路径</summary><pre>序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各子块排序行号）→ 等
  → 有效子块数 S（S = 0 跳过计算；Down_tp 里非计算角色也跳过，见 3.5 D）
  [共享激活（块 32 / 64，多 wave）] 跨 lane 置换取每行的路由号 → 全 WG 分工发读 mq 行（排在权重读之前）
  [拆分布局（Qwen TP2 块 64）] 最后一个子块的 mq 各 lane 直接读进寄存器
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等；[拆分布局] 行在 out 里的偏移与行 scale 写进 LDS 表）
  → 发读本 wave 的通道因子 → 发读前 P 对的全部权重块与指数差字（16 B 布局：指数差字在前）
  → 等通道因子 → 写进本 wave 的 LDS 区
  [共享激活] 等 mq → 写进 LDS → b → 读进寄存器常驻（或留在 LDS 每步现读，按块大小见上面的数据放置）
  [不共享（块 16）] 各 wave 自己发读本块 mq 行进寄存器
  [原子加（Qwen）] 跨 lane 置换算出每行在 out 里的偏移与行 scale；记下每个子块的 16 行是否全有效
  [8 B 布局] 等对 0 的指数差字 → 跨 16 个 lane 交换成本 lane 要的那份
稳态（8 B 布局）：每对 u
  [u + P &lt; 对数] 发读对 u+P 的指数差字
  → [默认] 等对 u+1 的指数差字 → 跨 16 lane 交换（提前一对）
  → 每个 64-K 步 k：[有对 u+P] 发读它的第 k 块 | [现读] 从 LDS 读 A(k) | 等 W(u,k) → 查小表解码 → 4·S 条 MFMA
  → [不共享且 I &gt; 512] 这时才交换对 u+1 的指数差字（换来的字不跨本对 MFMA 常驻）
  → 收尾（对 u）：从 LDS 读这两块的通道因子 → × 通道因子 × 行 scale → bf16
     [写 routes（DS / MTP）] 按排序行写 routes（Down_tp 写穿）
     [原子加（Qwen）] 原子加进 out（每条加相邻两个 bf16；子块不满 16 行时逐行判断）
  → 调度屏障：下一对的指令不挪到这之前；写出在后台完成，下一对的权重读已在本对发出
稳态（Pro，16 B 布局）：每对 u
  [u + P &lt; 对数] 发读对 u+P 两块的指数差字
  → 每个 128-K 块 kc：[有对 u+P] 发读它两块的第 kc 个 128-K 块 | [现读] 从 LDS 读 A(kc)（两次 16 B）
       | 等 W(u,kc) → 两块各查一次小表、各解 4 个字 → 8·S 条 MFMA（两块各一条链）
  → 收尾（对 u）：从 LDS 读两块的通道因子 → × 通道因子 × 行 scale → bf16
     [块 16 / 32] 每块按排序行写 8 B 到 routes（lane 16q + t：第 4q..4q+3 个通道）
     [块 64] lane 16q + t 与 16(q ^ 1) + t 对换一半 → 8 个连续通道，按排序行写 16 B（Down_tp 写穿）
  → 调度屏障（同上）</pre></details></td></tr>
<tr><td>块 64</td><td>不带求和：#8 的 MTP（<code>I ≥ 512</code>）/ Pro（16 B 布局）</td><td>1（也受 LDS）/ 2（寄存器）</td><td>184 → 2 / 246 → 2</td><td>39.1 / 27.1 KiB</td><td>64 行 × 512 列，同上</td><td>8 / 4</td><td>2 → 2 / 1 → 2</td><td>1×8 / 1×4</td><td>4 个（2 对）/ 8 个 16 列块（4 对）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · 块 64 · 主路径</summary><pre>序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各子块排序行号）→ 等
  → 有效子块数 S（S = 0 跳过计算；Down_tp 里非计算角色也跳过，见 3.5 D）
  [共享激活（块 32 / 64，多 wave）] 跨 lane 置换取每行的路由号 → 全 WG 分工发读 mq 行（排在权重读之前）
  [拆分布局（Qwen TP2 块 64）] 最后一个子块的 mq 各 lane 直接读进寄存器
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等；[拆分布局] 行在 out 里的偏移与行 scale 写进 LDS 表）
  → 发读本 wave 的通道因子 → 发读前 P 对的全部权重块与指数差字（16 B 布局：指数差字在前）
  → 等通道因子 → 写进本 wave 的 LDS 区
  [共享激活] 等 mq → 写进 LDS → b → 读进寄存器常驻（或留在 LDS 每步现读，按块大小见上面的数据放置）
  [不共享（块 16）] 各 wave 自己发读本块 mq 行进寄存器
  [原子加（Qwen）] 跨 lane 置换算出每行在 out 里的偏移与行 scale；记下每个子块的 16 行是否全有效
  [8 B 布局] 等对 0 的指数差字 → 跨 16 个 lane 交换成本 lane 要的那份
稳态（8 B 布局）：每对 u
  [u + P &lt; 对数] 发读对 u+P 的指数差字
  → [默认] 等对 u+1 的指数差字 → 跨 16 lane 交换（提前一对）
  → 每个 64-K 步 k：[有对 u+P] 发读它的第 k 块 | [现读] 从 LDS 读 A(k) | 等 W(u,k) → 查小表解码 → 4·S 条 MFMA
  → [不共享且 I &gt; 512] 这时才交换对 u+1 的指数差字（换来的字不跨本对 MFMA 常驻）
  → 收尾（对 u）：从 LDS 读这两块的通道因子 → × 通道因子 × 行 scale → bf16
     [写 routes（DS / MTP）] 按排序行写 routes（Down_tp 写穿）
     [原子加（Qwen）] 原子加进 out（每条加相邻两个 bf16；子块不满 16 行时逐行判断）
  → 调度屏障：下一对的指令不挪到这之前；写出在后台完成，下一对的权重读已在本对发出
稳态（Pro，16 B 布局）：每对 u
  [u + P &lt; 对数] 发读对 u+P 两块的指数差字
  → 每个 128-K 块 kc：[有对 u+P] 发读它两块的第 kc 个 128-K 块 | [现读] 从 LDS 读 A(kc)（两次 16 B）
       | 等 W(u,kc) → 两块各查一次小表、各解 4 个字 → 8·S 条 MFMA（两块各一条链）
  → 收尾（对 u）：从 LDS 读两块的通道因子 → × 通道因子 × 行 scale → bf16
     [块 16 / 32] 每块按排序行写 8 B 到 routes（lane 16q + t：第 4q..4q+3 个通道）
     [块 64] lane 16q + t 与 16(q ^ 1) + t 对换一半 → 8 个连续通道，按排序行写 16 B（Down_tp 写穿）
  → 调度屏障（同上）</pre></details></td></tr>
<tr><td>块 16 <code>Down_tp</code></td><td>#9：Qwen</td><td>5（寄存器）</td><td>87–91 → 5</td><td>4.1 KiB</td><td>16 行 × 512 列，同上</td><td>4</td><td>1 → 5</td><td>1×4</td><td>8 个 16 列块；各 wave 自己读激活、不共享</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · 块 16 Down_tp · 主路径</summary><pre>序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各子块排序行号）→ 等
  → 有效子块数 S（S = 0 跳过计算；Down_tp 里非计算角色也跳过，见 3.5 D）
  [共享激活（块 32 / 64，多 wave）] 跨 lane 置换取每行的路由号 → 全 WG 分工发读 mq 行（排在权重读之前）
  [拆分布局（Qwen TP2 块 64）] 最后一个子块的 mq 各 lane 直接读进寄存器
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等；[拆分布局] 行在 out 里的偏移与行 scale 写进 LDS 表）
  → 发读本 wave 的通道因子 → 发读前 P 对的全部权重块与指数差字（16 B 布局：指数差字在前）
  → 等通道因子 → 写进本 wave 的 LDS 区
  [共享激活] 等 mq → 写进 LDS → b → 读进寄存器常驻（或留在 LDS 每步现读，按块大小见上面的数据放置）
  [不共享（块 16）] 各 wave 自己发读本块 mq 行进寄存器
  [原子加（Qwen）] 跨 lane 置换算出每行在 out 里的偏移与行 scale；记下每个子块的 16 行是否全有效
  [8 B 布局] 等对 0 的指数差字 → 跨 16 个 lane 交换成本 lane 要的那份
稳态（8 B 布局）：每对 u
  [u + P &lt; 对数] 发读对 u+P 的指数差字
  → [默认] 等对 u+1 的指数差字 → 跨 16 lane 交换（提前一对）
  → 每个 64-K 步 k：[有对 u+P] 发读它的第 k 块 | [现读] 从 LDS 读 A(k) | 等 W(u,k) → 查小表解码 → 4·S 条 MFMA
  → [不共享且 I &gt; 512] 这时才交换对 u+1 的指数差字（换来的字不跨本对 MFMA 常驻）
  → 收尾（对 u）：从 LDS 读这两块的通道因子 → × 通道因子 × 行 scale → bf16
     [写 routes（DS / MTP）] 按排序行写 routes（Down_tp 写穿）
     [原子加（Qwen）] 原子加进 out（每条加相邻两个 bf16；子块不满 16 行时逐行判断）
  → 调度屏障：下一对的指令不挪到这之前；写出在后台完成，下一对的权重读已在本对发出
稳态（Pro，16 B 布局）：每对 u
  [u + P &lt; 对数] 发读对 u+P 两块的指数差字
  → 每个 128-K 块 kc：[有对 u+P] 发读它两块的第 kc 个 128-K 块 | [现读] 从 LDS 读 A(kc)（两次 16 B）
       | 等 W(u,kc) → 两块各查一次小表、各解 4 个字 → 8·S 条 MFMA（两块各一条链）
  → 收尾（对 u）：从 LDS 读两块的通道因子 → × 通道因子 × 行 scale → bf16
     [块 16 / 32] 每块按排序行写 8 B 到 routes（lane 16q + t：第 4q..4q+3 个通道）
     [块 64] lane 16q + t 与 16(q ^ 1) + t 对换一半 → 8 个连续通道，按排序行写 16 B（Down_tp 写穿）
  → 调度屏障（同上）</pre></details></td></tr>
<tr><td>块 32 <code>Down_tp</code></td><td>#9、#10：Qwen TP4 / TP2 / DS / MTP</td><td>4 / 4 / 3 / 3（后三个受 LDS 限）</td><td>104 / 112 / 161 / 119 → 4 / 4 / 3 / 4</td><td>8.6 / 12.6 / 20.6 / 20.6 KiB</td><td>32 行 × 512 列，同上</td><td>4</td><td>1 → 4 / 4 / 3 / 3</td><td>1×4</td><td>8 个 16 列块（4 对）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · 块 32 Down_tp · 主路径</summary><pre>序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各子块排序行号）→ 等
  → 有效子块数 S（S = 0 跳过计算；Down_tp 里非计算角色也跳过，见 3.5 D）
  [共享激活（块 32 / 64，多 wave）] 跨 lane 置换取每行的路由号 → 全 WG 分工发读 mq 行（排在权重读之前）
  [拆分布局（Qwen TP2 块 64）] 最后一个子块的 mq 各 lane 直接读进寄存器
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等；[拆分布局] 行在 out 里的偏移与行 scale 写进 LDS 表）
  → 发读本 wave 的通道因子 → 发读前 P 对的全部权重块与指数差字（16 B 布局：指数差字在前）
  → 等通道因子 → 写进本 wave 的 LDS 区
  [共享激活] 等 mq → 写进 LDS → b → 读进寄存器常驻（或留在 LDS 每步现读，按块大小见上面的数据放置）
  [不共享（块 16）] 各 wave 自己发读本块 mq 行进寄存器
  [原子加（Qwen）] 跨 lane 置换算出每行在 out 里的偏移与行 scale；记下每个子块的 16 行是否全有效
  [8 B 布局] 等对 0 的指数差字 → 跨 16 个 lane 交换成本 lane 要的那份
稳态（8 B 布局）：每对 u
  [u + P &lt; 对数] 发读对 u+P 的指数差字
  → [默认] 等对 u+1 的指数差字 → 跨 16 lane 交换（提前一对）
  → 每个 64-K 步 k：[有对 u+P] 发读它的第 k 块 | [现读] 从 LDS 读 A(k) | 等 W(u,k) → 查小表解码 → 4·S 条 MFMA
  → [不共享且 I &gt; 512] 这时才交换对 u+1 的指数差字（换来的字不跨本对 MFMA 常驻）
  → 收尾（对 u）：从 LDS 读这两块的通道因子 → × 通道因子 × 行 scale → bf16
     [写 routes（DS / MTP）] 按排序行写 routes（Down_tp 写穿）
     [原子加（Qwen）] 原子加进 out（每条加相邻两个 bf16；子块不满 16 行时逐行判断）
  → 调度屏障：下一对的指令不挪到这之前；写出在后台完成，下一对的权重读已在本对发出
稳态（Pro，16 B 布局）：每对 u
  [u + P &lt; 对数] 发读对 u+P 两块的指数差字
  → 每个 128-K 块 kc：[有对 u+P] 发读它两块的第 kc 个 128-K 块 | [现读] 从 LDS 读 A(kc)（两次 16 B）
       | 等 W(u,kc) → 两块各查一次小表、各解 4 个字 → 8·S 条 MFMA（两块各一条链）
  → 收尾（对 u）：从 LDS 读两块的通道因子 → × 通道因子 × 行 scale → bf16
     [块 16 / 32] 每块按排序行写 8 B 到 routes（lane 16q + t：第 4q..4q+3 个通道）
     [块 64] lane 16q + t 与 16(q ^ 1) + t 对换一半 → 8 个连续通道，按排序行写 16 B（Down_tp 写穿）
  → 调度屏障（同上）</pre></details></td></tr>
<tr><td>块 64 <code>Down_tp</code></td><td>#9、#10：Qwen TP2 / TP4 / MTP / Pro（16 B 布局）</td><td>3 / 2 / 1 / 1（TP2、MTP、Pro 也受 LDS；Pro 撑到 32.5 KiB）</td><td>156 / 187 / 341 / 250 → 3 / 2 / 1 / 2</td><td>18.4 / 15.1 / 39.1 / 32.5 KiB</td><td>64 行 × 512 列，同上</td><td>4</td><td>1 → 3 / 2 / 1 / 1</td><td>1×4</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · 块 64 Down_tp · 主路径</summary><pre>序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各子块排序行号）→ 等
  → 有效子块数 S（S = 0 跳过计算；Down_tp 里非计算角色也跳过，见 3.5 D）
  [共享激活（块 32 / 64，多 wave）] 跨 lane 置换取每行的路由号 → 全 WG 分工发读 mq 行（排在权重读之前）
  [拆分布局（Qwen TP2 块 64）] 最后一个子块的 mq 各 lane 直接读进寄存器
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等；[拆分布局] 行在 out 里的偏移与行 scale 写进 LDS 表）
  → 发读本 wave 的通道因子 → 发读前 P 对的全部权重块与指数差字（16 B 布局：指数差字在前）
  → 等通道因子 → 写进本 wave 的 LDS 区
  [共享激活] 等 mq → 写进 LDS → b → 读进寄存器常驻（或留在 LDS 每步现读，按块大小见上面的数据放置）
  [不共享（块 16）] 各 wave 自己发读本块 mq 行进寄存器
  [原子加（Qwen）] 跨 lane 置换算出每行在 out 里的偏移与行 scale；记下每个子块的 16 行是否全有效
  [8 B 布局] 等对 0 的指数差字 → 跨 16 个 lane 交换成本 lane 要的那份
稳态（8 B 布局）：每对 u
  [u + P &lt; 对数] 发读对 u+P 的指数差字
  → [默认] 等对 u+1 的指数差字 → 跨 16 lane 交换（提前一对）
  → 每个 64-K 步 k：[有对 u+P] 发读它的第 k 块 | [现读] 从 LDS 读 A(k) | 等 W(u,k) → 查小表解码 → 4·S 条 MFMA
  → [不共享且 I &gt; 512] 这时才交换对 u+1 的指数差字（换来的字不跨本对 MFMA 常驻）
  → 收尾（对 u）：从 LDS 读这两块的通道因子 → × 通道因子 × 行 scale → bf16
     [写 routes（DS / MTP）] 按排序行写 routes（Down_tp 写穿）
     [原子加（Qwen）] 原子加进 out（每条加相邻两个 bf16；子块不满 16 行时逐行判断）
  → 调度屏障：下一对的指令不挪到这之前；写出在后台完成，下一对的权重读已在本对发出
稳态（Pro，16 B 布局）：每对 u
  [u + P &lt; 对数] 发读对 u+P 两块的指数差字
  → 每个 128-K 块 kc：[有对 u+P] 发读它两块的第 kc 个 128-K 块 | [现读] 从 LDS 读 A(kc)（两次 16 B）
       | 等 W(u,kc) → 两块各查一次小表、各解 4 个字 → 8·S 条 MFMA（两块各一条链）
  → 收尾（对 u）：从 LDS 读两块的通道因子 → × 通道因子 × 行 scale → bf16
     [块 16 / 32] 每块按排序行写 8 B 到 routes（lane 16q + t：第 4q..4q+3 个通道）
     [块 64] lane 16q + t 与 16(q ^ 1) + t 对换一半 → 8 个连续通道，按排序行写 16 B（Down_tp 写穿）
  → 调度屏障（同上）</pre></details></td></tr>
</tbody>
</table>

  - grid = (列组, 排序块)：列组 = `H`/512（块 16 的单 wave 版为 `H`/256），排序块取上界（3.5 D）；`Down_tp` 的 grid 见 3.5 D。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M8（块 16，MI308X，80 个 CU） | (10, 88) | 880 | 20 | 一轮 |
  | DS M1024（块 32，MI308X） | (10, 564) | 5640 | 3 | 约 24 轮 |
  | Pro TP8 M23 / M48（块 16，MI300X，304 个 CU） | (28, 138) / (28, 288) | 3864 / 8064 | 20 | 一轮 / 约 1.3 轮 |
  | Pro TP8 M128（块 32） | (14, 396) | 5544 | 4 | 约 4.6 轮 |
  | Pro DP8 `M_r` 256（块 64） | (14, 570) | 7980 | 2 | 约 13 轮 |

  - 块 32 / 64 的激活全 WG 读一次进 LDS。`Down_tp` 一律 4 个 wave × 8 块，块 16 时各 wave 自己读激活、不共享。
  - 一对 = 相邻两个 16 列块：8 B 布局行成对（一条 16 B 读两块）；Pro 的 16 B 布局不成对，两块各读各的、各一条累加链（2.2）。
  - `_sh` 变体（shared 并进，3.6 C）：expert `E` 的块读预排好的 shared FP8 权重（每步两条 16 B、不解码，平铺前瞻）；不带求和的 Down 里 shared 块按 XCD 取发射号；其余相同。
  - 不带求和的 Down 在 DS DP4 `M_r` 65–255 同 Gate/Up 一样按 XCD 4 块一组（`dp_stream_xcd_chunk`，[3.2 B](#b-stream)；256–864 的 H 切 Down 也分，3.5 E2）；层不建 H 切时 `M_r` 401–704 的流式 `Down_tp` 也分（层常量 `STREAM_TP_XCD`）：每个列块的 compute WG（`idx` 落在 XCD `idx mod 8`：各段起点是 8 的倍数，要求 `NX`、`NY` 是 8 的倍数）过了 shared 块的头一轮后 4 块一组（`_xcd_routed_tp`），`task_pad` 补到头一轮加 8 × 4 块的整轮（`_routed_pad`，补的 WG 不算、照常计数）。
- **数据放置**：权重按对直读寄存器，块 64 提前 2 对、更小 1 对，且不超过每 wave 的对数 − 1（MTP 8 wave 版每 wave 只有 2 对，所以也是 1 对）。激活按块大小放（理由与实测见折叠里的表）：
  - 块 16：各 wave 自己读进寄存器、常驻（不带求和的 Down 一个 WG 一个 wave；`Down_tp` 的 4 个 wave 不共享）；
  - 块 32：全 WG 读进 LDS，Qwen TP2 与 DS / MTP 每步现读，Qwen TP4 再读进各 wave 的寄存器、常驻；
  - 块 64：只有 #8 的 MTP（8 wave 版）留在 LDS 每步现读；Qwen TP2（`I` 320）拆分布局，最后一个子块常驻寄存器、其余每步从 LDS 读；Qwen TP4、#10 的 MTP 与 Pro 读进寄存器、常驻。
  - Pro（16 B 布局）：每对先发两块各 1 个指数差字（整个 `K` 一个，不交换），再每个 128-K 块两块各一条 16 B；激活按 2.2 的 K 置换读（每个 128-K 块两次 16 B）。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；P = 权重提前的对数：每个 wave 8 块的块 64 为 2，其余 1）：

```text
序言
  每个 wave 写整套小表进 LDS → 读块头（总行数、expert、各子块排序行号）→ 等
  → 有效子块数 S（S = 0 跳过计算；Down_tp 里非计算角色也跳过，见 3.5 D）
  [共享激活（块 32 / 64，多 wave）] 跨 lane 置换取每行的路由号 → 全 WG 分工发读 mq 行（排在权重读之前）
  [拆分布局（Qwen TP2 块 64）] 最后一个子块的 mq 各 lane 直接读进寄存器
  → 发读每行的 ms、排序权重（行 scale = ms × 路由权重，用到时等；[拆分布局] 行在 out 里的偏移与行 scale 写进 LDS 表）
  → 发读本 wave 的通道因子 → 发读前 P 对的全部权重块与指数差字（16 B 布局：指数差字在前）
  → 等通道因子 → 写进本 wave 的 LDS 区
  [共享激活] 等 mq → 写进 LDS → b → 读进寄存器常驻（或留在 LDS 每步现读，按块大小见上面的数据放置）
  [不共享（块 16）] 各 wave 自己发读本块 mq 行进寄存器
  [原子加（Qwen）] 跨 lane 置换算出每行在 out 里的偏移与行 scale；记下每个子块的 16 行是否全有效
  [8 B 布局] 等对 0 的指数差字 → 跨 16 个 lane 交换成本 lane 要的那份
稳态（8 B 布局）：每对 u
  [u + P < 对数] 发读对 u+P 的指数差字
  → [默认] 等对 u+1 的指数差字 → 跨 16 lane 交换（提前一对）
  → 每个 64-K 步 k：[有对 u+P] 发读它的第 k 块 | [现读] 从 LDS 读 A(k) | 等 W(u,k) → 查小表解码 → 4·S 条 MFMA
  → [不共享且 I > 512] 这时才交换对 u+1 的指数差字（换来的字不跨本对 MFMA 常驻）
  → 收尾（对 u）：从 LDS 读这两块的通道因子 → × 通道因子 × 行 scale → bf16
     [写 routes（DS / MTP）] 按排序行写 routes（Down_tp 写穿）
     [原子加（Qwen）] 原子加进 out（每条加相邻两个 bf16；子块不满 16 行时逐行判断）
  → 调度屏障：下一对的指令不挪到这之前；写出在后台完成，下一对的权重读已在本对发出
稳态（Pro，16 B 布局）：每对 u
  [u + P < 对数] 发读对 u+P 两块的指数差字
  → 每个 128-K 块 kc：[有对 u+P] 发读它两块的第 kc 个 128-K 块 | [现读] 从 LDS 读 A(kc)（两次 16 B）
       | 等 W(u,kc) → 两块各查一次小表、各解 4 个字 → 8·S 条 MFMA（两块各一条链）
  → 收尾（对 u）：从 LDS 读两块的通道因子 → × 通道因子 × 行 scale → bf16
     [块 16 / 32] 每块按排序行写 8 B 到 routes（lane 16q + t：第 4q..4q+3 个通道）
     [块 64] lane 16q + t 与 16(q ^ 1) + t 对换一半 → 8 个连续通道，按排序行写 16 B（Down_tp 写穿）
  → 调度屏障（同上）
```

记号：`→` 必要先后；`|` 穿插；「等 X」= 用前等 X 到达；`b` = WG barrier；对 `u` = 第 `u` 对 16 列块，`W(u,k)` = 它第 `k` 个 64-K 步的权重；`S` = 本块的有效子块数；`[条件]` = 只在条件成立时做。

- **关键设计**：Qwen 原子加省掉 `routes` 的写读与求和，DS / MTP 写 `routes` 换逐位可复现：两者含求和互有快慢，0.94–1.04×（单卡测量）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

**激活放哪**（slim = `TUNE` 给 Qwen TP2、DS / MTP 打开的选项：块 32 共享的激活每步从 LDS 现读；表里只列白名单形状实际用到的组合，寄存器与 LDS 见第 4 节）：

| 用在 | 块 | 激活放法 | 理由（实测） |
|---|---|---|---|
| 不带求和的 Down（#4–#8）：全部形状 | 16 | 一个 WG 一个 wave，自己读进寄存器、常驻 | 没有可共享的 wave |
| 不带求和：DS / MTP（`I` 576） | 32 | 全 WG 读进 LDS，每步现读 | 能多驻 WG：`I` 576 每 CU 2 → 3 个，0.89–0.91×；slim 引入时连同「通道因子只放本 WG 用到的」一起测：DS 寄存器 181 → 120、LDS 27 → 21 KiB，DS M1024 0.964×（提交信息） |
| 不带求和：只 #8 的 MTP（`M_r` 299–341） | 64 | 8 wave × 4 块，留 LDS 每步现读 | 激活 36–40 KiB → 每 CU 1 个 WG；4 wave 版放寄存器要 313 / 338 个 → 每 SIMD 1 个 wave；8 wave 0.84–0.91×（在单卡 op 的 DS 形状上测） |
| `Down_tp`（#9、#10）：Qwen | 16 | 4 wave × 8 块，各 wave 自己读进寄存器、常驻，不共享 | 依据未记录 |
| `Down_tp`：Qwen TP2、DS / MTP（slim） | 32 | 全 WG 读进 LDS，每步现读 | slim 引入时实测（提交信息）：Qwen TP2 M1024 0.971×、DS 0.96×（DS 每 CU 2 → 3 个 WG，TP2 的占用变化没记录）；同一改动还把通道因子减到本 WG 用到的、越界的搬运 lane 写到行尾填充区 |
| `Down_tp`：Qwen TP4（不开 slim） | 32 | 全 WG 读进 LDS，再读进各 wave 的寄存器、常驻 | 每个 wave 走 4 对、每对都要整行激活，常驻只读一次 LDS；TP4 不开 slim 的依据未记录 |
| `Down_tp`：Qwen TP2（`I` 320，原子加） | 64 | 拆分布局：最后一个子块留寄存器，其余每步从 LDS 读 | 单形状特例：寄存器 239 → 156、LDS 23680 → 18816 B，每 CU 2 → 3 个 WG；Qwen TP2 M2048 Down 0.90× |
| `Down_tp`：Qwen TP4、#10 的 MTP | 64 | 全 WG 读进 LDS，再读进各 wave 的寄存器、常驻 | TP4 187 个寄存器 → 每 SIMD 2 个 wave；MTP 341 个（含 85 个 AGPR）→ 1 个，没有 8 wave 版 |

- 不带求和的 Down 还有两条白名单用不到的规则：块 32 且 `I ≤ 256`、块 64 且 `I ≤ 256` 时留 LDS 每步现读（块 64 每 SIMD 2 → 3 个 wave）；`Down_tp` 不走这两条。
- 两个 `I` 320 的数测的不是同一件事：不带求和的 Down 在块 32、`I` 320 只改成每步现读时占用不变、多读 LDS，慢 3–4%，所以它的规则跳过 256 < `I` < 512；0.971× 是 `Down_tp` 引入 slim 时连同上表那两项瘦身一起测的（Qwen TP2 M1024）。本层不带求和的 Down 在 `I` 320 只用块 16，碰不到前一条。

**为什么这样排**：
- 序言里全 WG 分工发 `mq` 行的读（每 lane 16 B），再发前几对的权重、指数差与通道因子。
- 激活默认常驻寄存器，只在能多驻 WG / wave 时改每步现读（上表）；代价是多读 LDS。
- 提前量受寄存器限：块 16 提前 1 对，是提前 2 对的 0.81×（Qwen TP2 M48）；块 64 提前 2 对（轮流跑 1–3 对、比 kernel 耗时，2 轮，probe6）：
  - 1 对：占用不变，慢 3.6–7.9%（Qwen TP2 / TP4 M2048、#10 的 MTP M1280）。
  - 3 对：Qwen TP2 寄存器分配 160 → 184、每 SIMD 3 → 2 个 wave，慢 10.5%；#10 的 MTP 慢 2.1%；只有 Qwen TP4（仍 2 个 wave）快 2.0%。按形状细调可再快 2.0%，要加派发规则，没做（probe6）。
- 一个 wave 只有两对时，第二对在第一对的计算中逐块发、不在开头一起发：开头一起发时每个 wave 有 16–18 条权重读排在激活读后面；改后每 CU 在途读 71–74 → 44–45 条，0.91–0.93×。
- 下一对的指数差字要跨 16 个 lane 交换，默认提前一对交换，藏住它的延迟。
  - 例外：不共享激活且 `I > 512`（≥ 3 个 256-K 组）时，换来的 6 个以上的字跨本对 MFMA 常驻会掉一档占用，改在本对 MFMA 之后交换（读仍提前一对）。
  - 实测（`I` 576、块 16 单 wave）：124 个寄存器、每 SIMD 4 个 wave，对提前交换的 130 个、3 个。
- 收尾的乘法不用打包 FP32 指令：普通 f32 乘法能和别的 wave 的 MFMA 同发，打包的不能。
- 权重非临时读只在 `H ≥ 5120` 有用（快 2–4%）。
- 写出：原子加一条指令加相邻两个 bf16，一次覆盖 4 行各 64 B；写 `routes` 时 lane `16q + t` 拿着这一对第 `8q..8q+7` 个通道，按排序行一次写 16 B（2.2）。
- Qwen TP4 最后一个 64-K 步跳过后 32 个补零的 K。
- LDS：小表、各 wave 的通道因子、（共享时）激活行；激活行距 `K + 16` B：16 行同时各读 16 B 落在不同 bank（源码注释）。

**Pro 的 16 B 布局**（对 8 B 布局 `b235c45e3` 同窗 A/B，各 2 轮 ABBA，比 bench `--kernels` 的 kernel 耗时）：

| 变体 | 例子 | 8 B → 16 B | TB/s（占峰值 / 占可达） |
|---|---|---|---|
| 块 16 | TP8 M32 / DP8 `M_r` 4 | 62.9 → 61.8 µs（0.982×）/ 65.8 → 66.1 µs（1.005×） | 3.66 → 3.73（69 → 70% / 80 → 82%） |
| 块 32 | TP8 M64–512、DP8 `M_r` 8–128（9 例） | 0.986–0.995×；TP8 M128 126.1 → 125.2 µs | 4.03 → 4.06（76 → 77% / 89%） |
| 块 64 | DP8 `M_r` 256 | 284.2 → 240.8 µs（0.847×） | 2.69 → 3.18（51 → 60% / 59 → 70%） |
| `Down_tp` 块 64 | TP8 M1024 / 1280 / 2048 | 0.991 / 1.006 / 0.989×；M1024 292.9 → 290.4 µs | 2.75 → 2.77（52% / 60 → 61%）；XGMI 每链路 12.5 → 12.6 GB/s（占可达 30%） |

- 块 64：每对累加链 4 条 → 2 条，寄存器 264 + 8 个 AGPR → 246，每 SIMD 1 → 2 个 wave；写出对换成 16 B 单测 0.927×（DP8 `M_r` 256，对不对换的 16 B 版）。
- 线程跟踪（单卡、一个 CU，满负荷 wave 的中位；块 16 M23 / 块 32 M128 / 块 64 M2048）：
  - 每对 LDS 指令 16.3 → 8.3 / 23.5 → 15.5（跨 lane 交换没了、查小表减半），VALU 少 7%，VMEM 每对多 1 条（两块各一个指数差字）。
  - 等 vmcnt 的时间占比 59 → 29% / 41 → 30% / 29 → 10%，转成发不出 VMEM（20 → 34% / 31 → 37% / 6 → 40%）：读队列满；块 16 每个 wave 105.0k → 92.8k 个时钟。
- 块 16 跨到每 SIMD 5 个 wave（99 → 92 个寄存器），预测的 +2–8% 没兑现：块 16 / 32 已到可达带宽的 79–89%，多驻的 wave 只是多排队（上一条）。
- 试过不行的：
  - 块 16 / 32 也对换成 16 B 写：1.025× / 1.017×（TP8 M32 / M128，对不对换）。
  - `Down_tp` 块 64 按寄存器驻每 CU 2 个 WG：1.170 / 1.096 / 1.043×（TP8 M1024 / 1280 / 2048，对 8 B 布局）；只加 16 B 写出仍 1.161×（M1024）；LDS 撑到 32.5 KiB、限每 CU 1 个 WG 后才回到 0.986–0.994×。慢在哪没拆（没对它做线程跟踪）。

**原子加还是写 `routes`**：

| | 原子加（Qwen） | 写 `routes`（DS / MTP） |
|---|---|---|
| 额外字节与缓冲 | 没有中间结果；`out` 先清零（`M·H·2` B，前端顺带） | `routes` 多写、多读一遍 `M·TOPK·H·2` B（DS M1024 约 63 MB），缓冲按排序行开（含填充行） |
| 额外 kernel | 不要按 token 求和 | 要求和步（`moesum_lamport` / `reduce_flag` / `Down_tp` 的 X 顺带做） |
| 结果 | 每条路由舍入一次、落地先后不定：两次调用末位可能不同 | 逐位可复现、能核对求和顺序 |
| 耗时 | 单卡测量：两种做法含求和后互有快慢，0.94–1.04× | 同左 |

- Qwen 沿用单卡 op 的原子加，接受两次调用不逐位（README 第 1 节的验收里 Qwen 流式按容差判）。
- DS / MTP 的 AR / DP 要逐位可复现、可核对求和顺序，所以写 `routes`（[README 3.2](README.md#32-为什么这样设计)）。
- prefill 也试过原子累加：理想的整行原子 + X 只读一行仍慢 9–23%，正确的 128 位原子慢 32–66%（gfx942 没有 128 位 bf16 原子），没用。

</details>

#### D. prefill

- **用在哪**：prefill 档（#11、#12）的 ④，标签 `a8w4_down_prefill_bm64_{ar,rs}`（Pro AR M ≥ 8192、DS AR M ≥ 8192 为 `_ar_sc`：每列块再算 shared Down，下文 Ⓢ）；即 [`Down_tp`](#d-求和藏进-down-的列块) 的计算角色，只有跨卡版。
- **输入 → 输出**：FP8 `mq` `[M·TOPK, I]`、`ms`、排序行、Down 权重 → 按排序行写 bf16 `routes`（写穿）与 `loc`；`_ar_sc` 的 `mq` / `ms` 末尾多 M 行 shared 中间量，另写 `routes` 的 shared 行。
- **任务划分**：

  | 变体 | 用在哪 | 每 CU 几个 WG（受什么限） | 寄存器 → 每 SIMD 最多几个 wave | LDS / WG | WG tile | wave 数 | wave / SIMD（每个 WG → 满载） | 排布 | 每个 wave 管什么 |
  |---|---|---|---|---|---|---|---|---|---|
  | 8 B 布局 | #11、#12：Qwen TP4 / TP2 / DS、MTP | 4 / 3 / 2（寄存器；Qwen 也受 LDS） | 98–102 / 133 / 225–229 → 4 / 3 / 2 | 16 / 20 / 20 KiB | 64 行（一个排序块）× 一个列块，每步 64 列（一个列步），列步里 K 每步 64 | 4 | 1 → 4 / 3 / 2 | 1×4 | 每个列步 64 行 × 16 列 |
  | 16 B 布局 | #11、#12：Pro（ar / rs） | 2（LDS） | 162 / 158 → 3 | 24 KiB | 同上，列步里 K 每步 128 | 4 | 1 → 2 | 1×4 | 同上 |
  | 16 B 布局 + C_s（`a8w4_down_prefill_bm64_ar_sc`） | #11：Pro AR M ≥ 8192 | 2（LDS） | 172 → 2 | 24 KiB（routed 与 shared 块共用一份） | 同上；shared 块 = 64 个 token × 一个列块 | 4 | 1 → 2 | 1×4 | 同上 |
  | 8 B 布局 + C_s（同名） | #11：DS AR M ≥ 8192 | 2（寄存器） | 232 → 2 | 20 KiB（共用一份） | 同上 | 4 | 1 → 2 | 1×4 | 同上 |

  - grid = `S` × 每列块的计算 WG + 求和 WG（`(S − 1)·(n_X + n_Y) + n_XT + n_YT`，3.5 D）：`H` 切成 `S` 个列块（4–5 个；Pro AR 14、DP 7），每列块的计算 WG = 排序块数上界取整到 XCD 的倍数。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M4096（MI308X，80 个 CU） | 5 × 1208 + 4 × 48 + 384 | 6616 | 3 | 约 28 轮 |
  | DS M2048（MI308X） | 5 × 572 + 4 × 48 + 384 | 3436 | 2 | 约 21 轮 |
  | Pro TP8 M4096（MI300X，304 个 CU） | 14 × 768 + 13 × 48 + 384 | 11760 | 2 | 约 19 轮 |
  | Pro DP8 `M_r` 512 | 7 × 768 + 6 × 48 + 384 | 6048 | 2 | 约 10 轮 |

  - 跨卡求和由同一次 launch 的其他 WG 做（3.5 D）。
- **数据放置**：`mq` 一次取进 LDS，读进寄存器常驻，之后 LDS 改当 bf16 输出双缓冲；权重不成对、两槽轮换，提前 1 个列步，读均摊在当前列步的各 K 步里发。每个列步每 lane 的读：8 B 布局 6 条 8 B + 2 个指数差字（`I` 384）；Pro 的 16 B 布局 3 条 16 B（每个 128-K 步一条，一行一个 32-K 组）+ 1 个字，每步一张小表、解 4 个字。C_s 的 FP8 权重（Ⓢ）：16 B 布局每个 128-K 步两条 16 B，同 routed 提前 1 个列步；8 B 布局每个 64-K 步一条 16 B，平铺提前 3 个 K 步（Ⓣ），在途的权重与 FP4 的差不多。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；列步 `n` = 本列块里第 `n` 个 64 列；`I ≥ 512` 时上一列步的收尾延后、夹进本列步）：

```text
序言
  解出角色（3.5 D）；读总行数 → [本块越界] 直接到收尾的完成计数；[不是计算角色] 转去做 X / Y（3.5 D）
  读本块 expert id
  读排序行号 → 发读第一段 mq（I ≤ 512：整行；I 576：前 5 个 64-K 步）→ 等 → 写进 LDS → b
  读第 32 行的排序行号：后一半全是填充就只算前 32 行（下面的「行」都按它）
  → 从 LDS 读进寄存器常驻
     [两段] b → 读排序行号 → 发读第二段 mq → 等 → 写进 LDS → b → 读进寄存器
  → b（LDS 改作 bf16 输出的双缓冲）
  [DS / MTP / Pro 的 AR] 发读各行 ms 与排序权重 → 行 scale（Qwen 与 DP 留给 X 在求和时乘）
  发读列步 0 的全部读：每 4 个 K 步先 1 个指数差字，权重每步一条（8 B 布局 8 B、不成对；16 B 布局 16 B），通道因子最后
  → 算列步 0（同时均摊发列步 1 的读）
  [I < 512] 收尾(0) → LDS 缓冲 0 → b
稳态：列步 n = 1 … 末列步（输出缓冲 n % 2）
  I < 512（Qwen、Pro）：从 LDS 读列步 n−1 → 写穿 routes → 算列步 n → 收尾(n) → LDS 缓冲 n%2 → b
  I ≥ 512（DS / MTP）：算列步 n（其间夹列步 n−1 的收尾小块）→ b → 从 LDS 读列步 n−1 → 写穿 routes
  「算列步 n」
    优先级 3 → 等 W(n,0) → 解码 W(n,0)
    → 每个 K 步 k（64 个 K，16 B 布局 128 个；一个调度区）：交错 MFMA(n,k)
         | 等 W(n,k+1) → 解码 W(n,k+1)
         | 发读列步 n+1 的一份读（按上面的顺序均摊）
         | [I ≥ 512] 列步 n−1 的 16 行收尾小块；最后一块的下一步把 bf16 写进 LDS 缓冲 (n−1)%2
    → 等通道因子 → × 通道因子 → 优先级 0
  「收尾(n)」=（× 行 scale）→ bf16（平局远离 0）→ 写进 LDS 缓冲 n%2
收尾
  [I ≥ 512] 收尾(末列步) → LDS → b
  → 从 LDS 读末列步 → 写穿 routes
  → [列块 0] 本块每条有效路由的排序行号写进 loc（与前端写的相同、现在多余，见折叠；放在最后，免得之后每次等读都连带等它）
  → 等写落地 → b → 线程 0 给本列块的完成计数原子加 1（3.5 D 的 C）
```

记号：`→` 先后；`|` 穿插；「等 X」= 用前等读到达；`b` = WG barrier；列步 `n` = 本列块第 `n` 个 64 列；`W(n,k)` = 列步 `n` 第 `k` 个 K 步的权重读。

<table>
<thead><tr><th>变体</th><th>用在哪</th></tr></thead>
<tbody>
<tr><td>routed 块</td><td>#11、#12</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · routed 块 · 主路径</summary><pre>序言
  解出角色（3.5 D）；读总行数 → [本块越界] 直接到收尾的完成计数；[不是计算角色] 转去做 X / Y（3.5 D）
  读本块 expert id
  读排序行号 → 发读第一段 mq（I ≤ 512：整行；I 576：前 5 个 64-K 步）→ 等 → 写进 LDS → b
  读第 32 行的排序行号：后一半全是填充就只算前 32 行（下面的「行」都按它）
  → 从 LDS 读进寄存器常驻
     [两段] b → 读排序行号 → 发读第二段 mq → 等 → 写进 LDS → b → 读进寄存器
  → b（LDS 改作 bf16 输出的双缓冲）
  [DS / MTP / Pro 的 AR] 发读各行 ms 与排序权重 → 行 scale（Qwen 与 DP 留给 X 在求和时乘）
  发读列步 0 的全部读：每 4 个 K 步先 1 个指数差字，权重每步一条（8 B 布局 8 B、不成对；16 B 布局 16 B），通道因子最后
  → 算列步 0（同时均摊发列步 1 的读）
  [I &lt; 512] 收尾(0) → LDS 缓冲 0 → b
稳态：列步 n = 1 … 末列步（输出缓冲 n % 2）
  I &lt; 512（Qwen、Pro）：从 LDS 读列步 n−1 → 写穿 routes → 算列步 n → 收尾(n) → LDS 缓冲 n%2 → b
  I ≥ 512（DS / MTP）：算列步 n（其间夹列步 n−1 的收尾小块）→ b → 从 LDS 读列步 n−1 → 写穿 routes
  「算列步 n」
    优先级 3 → 等 W(n,0) → 解码 W(n,0)
    → 每个 K 步 k（64 个 K，16 B 布局 128 个；一个调度区）：交错 MFMA(n,k)
         | 等 W(n,k+1) → 解码 W(n,k+1)
         | 发读列步 n+1 的一份读（按上面的顺序均摊）
         | [I ≥ 512] 列步 n−1 的 16 行收尾小块；最后一块的下一步把 bf16 写进 LDS 缓冲 (n−1)%2
    → 等通道因子 → × 通道因子 → 优先级 0
  「收尾(n)」=（× 行 scale）→ bf16（平局远离 0）→ 写进 LDS 缓冲 n%2
收尾
  [I ≥ 512] 收尾(末列步) → LDS → b
  → 从 LDS 读末列步 → 写穿 routes
  → [列块 0] 本块每条有效路由的排序行号写进 loc（与前端写的相同、现在多余，见折叠；放在最后，免得之后每次等读都连带等它）
  → 等写落地 → b → 线程 0 给本列块的完成计数原子加 1（3.5 D 的 C）</pre></details></td></tr>
<tr><td>shared 块（C_s）</td><td>Pro AR 的 #11（M ≥ 8192）、DS AR 的 #11（M ≥ 8192）：块号越过补齐后的排序块</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · Pro AR（#11，M ≥ 8192） · 主路径 + Ⓢ shared 块</summary><pre>序言
  解出角色（3.5 D）；读总行数 → [本块越界] 直接到收尾的完成计数；[不是计算角色] 转去做 X / Y（3.5 D）
  [shared 块 j] expert 取 E：通道因子 = w_scale 第 E 行，权重 = 其后的 FP8（每个 K128 步每 lane 两条 16 B） ◀Ⓢ
  发读 a2 第 M·TOPK + 64j 行起的 64 行（越过 M 的读 0）→ 等 → 写进 LDS → b ◀Ⓢ
  → 从 LDS 读进寄存器常驻
     [两段] b → 读排序行号 → 发读第二段 mq → 等 → 写进 LDS → b → 读进寄存器
  → b（LDS 改作 bf16 输出的双缓冲）
  [DS / MTP / Pro 的 AR] 发读各行 ms[M·TOPK + 64j + r] → 行 scale（已含 shared 路由权重） ◀Ⓢ
  发读列步 0 的全部读：权重每步两条 16 B（FP8），通道因子最后 ◀Ⓢ
  → 算列步 0（同时均摊发列步 1 的读）
  [I &lt; 512] 收尾(0) → LDS 缓冲 0 → b
稳态：列步 n = 1 … 末列步（输出缓冲 n % 2）
  I &lt; 512（Qwen、Pro）：从 LDS 读列步 n−1 → 写穿 routes → 算列步 n → 收尾(n) → LDS 缓冲 n%2 → b
  I ≥ 512（DS / MTP）：算列步 n（其间夹列步 n−1 的收尾小块）→ b → 从 LDS 读列步 n−1 → 写穿 routes
  「算列步 n」
    优先级 3 → 等 W(n,0) → W(n,0) 拼成 MFMA 操作数 ◀Ⓢ
    → 每个 K 步 k（64 个 K，16 B 布局 128 个；一个调度区）：交错 MFMA(n,k)
         | 等 W(n,k+1) → W(n,k+1) 拼成 MFMA 操作数 ◀Ⓢ
         | 发读列步 n+1 的一份读（按上面的顺序均摊）
         | [I ≥ 512] 列步 n−1 的 16 行收尾小块；最后一块的下一步把 bf16 写进 LDS 缓冲 (n−1)%2
    → 等通道因子 → × 通道因子 → 优先级 0
  「收尾(n)」=（× 行 scale）→ bf16（平局远离 0）→ 写进 LDS 缓冲 n%2
收尾
  [I ≥ 512] 收尾(末列步) → LDS → b
  → 从 LDS 读末列步 → 写穿 routes
  → 等写落地 → b → 线程 0 给本列块的完成计数原子加 1（3.5 D 的 C）</pre></details><details><summary>完整流程 · DS AR（#11，M ≥ 8192） · 主路径 + Ⓢ shared 块 + Ⓣ 8 B 平铺提前</summary><pre>序言
  解出角色（3.5 D）；读总行数 → [本块越界] 直接到收尾的完成计数；[不是计算角色] 转去做 X / Y（3.5 D）
  [shared 块 j] expert 取 E：通道因子 = w_scale 第 E 行，权重 = 其后的 FP8（每个 64-K 步每 lane 一条 16 B） ◀ⓈⓉ
  发读 a2 第 M·TOPK + 64j 行起的 64 行（越过 M 的读 0）→ 等 → 写进 LDS → b ◀Ⓢ
  → 从 LDS 读进寄存器常驻
     [两段] b → 读排序行号 → 发读第二段 mq → 等 → 写进 LDS → b → 读进寄存器
  → b（LDS 改作 bf16 输出的双缓冲）
  [DS / MTP / Pro 的 AR] 发读各行 ms[M·TOPK + 64j + r] → 行 scale（已含 shared 路由权重） ◀Ⓢ
  发读列步 0 前 3 个 K 步的权重（各一条 16 B）与通道因子 ◀ⓈⓉ
  → 算列步 0（同时均摊发列步 1 的读）
  [I &lt; 512] 收尾(0) → LDS 缓冲 0 → b
稳态：列步 n = 1 … 末列步（输出缓冲 n % 2）
  I &lt; 512（Qwen、Pro）：从 LDS 读列步 n−1 → 写穿 routes → 算列步 n → 收尾(n) → LDS 缓冲 n%2 → b
  I ≥ 512（DS / MTP）：算列步 n（其间夹列步 n−1 的收尾小块）→ b → 从 LDS 读列步 n−1 → 写穿 routes
  「算列步 n」
    优先级 3 → 等 W(n,0) → W(n,0) 拼成 MFMA 操作数 ◀Ⓢ
    → 每个 K 步 k（64 个 K，16 B 布局 128 个；一个调度区）：交错 MFMA(n,k)
         | 等 W(n,k+1) → W(n,k+1) 拼成 MFMA 操作数 ◀Ⓢ
         | 发读本列步第 k+3 个 K 步的权重；末 3 步改发列步 n+1 的前 3 步（第一步带通道因子） ◀Ⓣ
         | [I ≥ 512] 列步 n−1 的 16 行收尾小块；最后一块的下一步把 bf16 写进 LDS 缓冲 (n−1)%2
    → 等通道因子 → × 通道因子 → 优先级 0
  「收尾(n)」=（× 行 scale）→ bf16（平局远离 0）→ 写进 LDS 缓冲 n%2
收尾
  [I ≥ 512] 收尾(末列步) → LDS → b
  → 从 LDS 读末列步 → 写穿 routes
  → 等写落地 → b → 线程 0 给本列块的完成计数原子加 1（3.5 D 的 C）</pre></details></td></tr>
</tbody>
</table>

<details><summary>Ⓢ shared 块 · Pro AR 的 #11（M ≥ 8192）、DS AR 的 #11（M ≥ 8192）：shared 块 j 的 A = a2 第 M·TOPK + 64j 起的 64 行，B = w_scale 第 E 行之后的 FP8（直读、不解码），行 scale 只有 ms，不看排序行、不写 loc</summary>

```diff
-   读本块 expert id
+   [shared 块 j] expert 取 E：通道因子 = w_scale 第 E 行，权重 = 其后的 FP8（每个 K128 步每 lane 两条 16 B）
    读排序行号 → 发读第一段 mq…
-   读第 32 行的排序行号：…
  …
-   → [列块 0] 本块每条有效路由的排序行号写进 loc…
~ 「读排序行号 → 发读第一段 mq（I ≤ 512：整行；I 576：前 5 个 64-K 步）」→「发读 a2 第 M·TOPK + 64j 行起的 64 行（越过 M 的读 0）」
~ 「发读各行 ms 与排序权重 → 行 scale（Qwen 与 DP 留给 X 在求和时乘）」→「发读各行 ms[M·TOPK + 64j + r] → 行 scale（已含 shared 路由权重）」
~ 「每 4 个 K 步先 1 个指数差字，权重每步一条（8 B 布局 8 B、不成对；16 B 布局 16 B）」→「权重每步两条 16 B（FP8）」
~ 「解码 W(n,0)」→「W(n,0) 拼成 MFMA 操作数」
~ 「解码 W(n,k+1)」→「W(n,k+1) 拼成 MFMA 操作数」
```

</details>

<details><summary>Ⓣ 8 B 平铺提前 · DS AR 的 #11（M ≥ 8192）：C_s 的 FP8 权重每个 64-K 步每 lane 一条 16 B，不按列步两槽轮换、改为平铺提前 3 个 K 步（本列步第 k+3 步；末 3 步接着发下一列步的前 3 步与通道因子）</summary>

```diff
~ 「权重 = 其后的 FP8（每个 K128 步每 lane 两条 16 B）」→「权重 = 其后的 FP8（每个 64-K 步每 lane 一条 16 B）」
~ 「发读列步 0 的全部读：权重每步两条 16 B（FP8），通道因子最后」→「发读列步 0 前 3 个 K 步的权重（各一条 16 B）与通道因子」
~ 「| 发读列步 n+1 的一份读（按上面的顺序均摊）」→「| 发读本列步第 k+3 个 K 步的权重；末 3 步改发列步 n+1 的前 3 步（第一步带通道因子）」
```

</details>

- **关键设计**：读均摊让数据用到时已过了 0.7–1 个列步的 MFMA：访存停顿 12.8% → 2.4%（`I` 576）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- grid 例：DS M2048 每个列块 572 个计算 WG，加求和 WG 共 3436 个（约 21 轮）。
- **为什么每个列步一个 b 够**（`I ≥ 512` 时输出双缓冲的生命周期）：

  ```text
  列步 n 的块    | 算列步 n（中途写 bf16(n−1) 进缓冲 (n−1)%2）→ b → 读出 (n−1)、写穿 routes
  列步 n+1 的块  | 算列步 n+1（中途写 bf16(n) 进缓冲 n%2，不碰 (n−1)%2）→ b → …
  列步 n+2 的块  | 算列步 n+2（中途写 bf16(n+1) 进缓冲 (n−1)%2）…
  ```

  缓冲 (n−1)%2 的写与读之间隔列步 n 的 b，读与下次写之间隔列步 n+1 的 b；`I < 512` 时每块是「读出 n−1 → 算 n → 写 bf16(n) → b」，同样一写一读、一读一写之间各隔一个 b。
- 每个列块的计算 WG 数 = 排序块数上界，取整到 4 的倍数（按 XCD 分块时取整到整批），空的排序块也算一个（3.5 D 的完成计数靠它）。
- **读均摊**：改成段头一次发完（各 wave 同时），访存停顿从 wave 时间的 2.4% 回到 12.8%（`I` 576，线程跟踪）。
- 权重不成对：每个列步每 lane 13 条读对 72 条 MFMA（`I` 576），读不是瓶颈（单卡分析）。
- 每个 64-K 步一个调度屏障：不加时编译器把下一步的解码与 MFMA 提前、把读压到段尾（访存停顿 8.9%）。
- **收尾延后只在 `I ≥ 512`**：延后快 10–12%，代价是上一列步的累加器多活一个列步、多占 15–21 个寄存器。
  - 大 `I` 的计算体本来就在每 SIMD 2 个 wave 那一档（≤ 256 个寄存器；DS AR 229 个），延后后仍在这一档。
  - 小 `I` 在 4 wave 档（≤ 128）：延后让 `I` 256 掉一档（4 → 3）、`I` 320 慢 1–1.5%、`I` 192 持平（提交信息），所以 `I < 512` 不延后。
  - 512 这个界在 320 与 576 之间没有数据点。
- 延后时 bf16 结果的 LDS 写放在「最后一个小块的下一步」，在剩下的 MFMA 下面完成，而不是挤在 barrier 前的等待里：快 2%。
- 段头解码 `W(n,0)` 不挪进上一列步的最后一步：挪了以后它等的读少一步提前量，慢 0.6–2.1%（`I` 192 最差）。
- **`routes` 的写放在哪**：位置由 bf16(n−1) 何时进 LDS 决定（读计数按发出顺序数、读和写一起数，`routes` 写穿、落地慢）。
  - `I ≥ 512`：收尾(n−1) 延后进算列步 n，它的 LDS 写在本列步末尾附近才落地，要过本列步末的 b 才能读出，所以写必然在计算之后；顺带的好处是等列步 n+1 的读（算列步 n 时已发出）不连带等这些写。
  - `I < 512`：bf16(n−1) 在上一列步末尾（收尾 + b）就已在 LDS，写排在最前、与算列步 n 的 MFMA 重叠；代价是等列步 n+1 的读要连带等它，好在它已有整个列步 n 的时间落地。
  - `I < 512` 原先还可以把写挪到计算之后；它与另几种序言排法（权重先发、搬运合发、占用提示）一起删掉时，prefill 无例变慢超过 3%（最差 Qwen TP4 M16384 慢 1.2%，提交信息），单独的 A/B 没有记录。现在只有上面这一种排法。
- **`loc` 最后写**：写在开头整个 kernel 慢约 30%（Qwen TP2），机理没有单独记录。按同一条计数规则推断：开头的写穿 `loc` 排在全部读之前，之后每次等读都要连带等它落地；提交信息记过同类现象：WG 开头一条写穿的写让每个 WG 多 3–15 µs。
- `loc` 由 Down 再写一遍是多余的：前端已写同样的值，这一写只为不产出 `loc` 的 aiter 保序排序（试过的分段 + SDMA 用它，3.5 D）；去掉它要改 #11、#12 的 kernel，连带去掉 X 对列块 0 的等待还要改流式 `Down_tp`，要单独实测。
- 关掉打包 FP32（线程跟踪 `I` 192：16.9 万条打包指令没有一条与 MFMA 同发；开着慢 4%）；行 scale 每 16 行一个寄存器。Qwen 与 DP 的行 scale 不在这里乘，由求和 WG 乘（3.5 D）。
- 出处：计算体出自 aiter 单卡 FP8 MoE 默认的 prefill Down，权重换成 MXFP4。
  - 计算段高优先级、收尾与写出段低优先级，以及 MFMA / VALU / 访存的交织，都沿用它的 8×1 版（单独的收益依据未记录）。
- 调度只改指令顺序，不改每个累加器的 MFMA 链与收尾运算顺序：收尾延后与否、读写怎么排，输出都逐位相同。
- Qwen TP4 的 `I` 只有 192：每列步 MFMA 少、访存发射跟不上（K192 访存停顿 17%，单卡测量）。
- 激活分两段取：`I > 512` 时 LDS 20 KiB（不分是 36 KiB），每 CU 2 个 WG（1.4）。
- LDS：先放本排序块的 `mq`（`I` 576 时分 5 + 4 块两段），读进寄存器后改当 bf16 输出双缓冲（2 × 64 行 × 64 列），16 B 块按行号异或换位（依据未记录）。

**Pro 的 16 B 布局**（对 8 B 布局 `b235c45e3` 同窗 A/B，比整个 kernel 的耗时，含跨卡求和）：
- DP（rs）`M_r` 512 / 1024 / 2048 / 4096：0.978 / 0.976 / 0.971 / 0.997×；`M_r` 1024 1084.5 → 1058.1 µs（249.6 → 255.9 TFLOPS，占峰值 9.5 → 9.8% / 可达 22.0 → 22.5%；XGMI 每链路 13.5 → 13.9 GB/s，占可达 32 → 33%）。
- AR M4096 / 8192：0.967 / 0.978×（M4096 653.1 → 631.3 µs，207 → 214 TFLOPS，7.9 → 8.2% / 18.2 → 18.9%；XGMI 22.5 → 23.3 GB/s，54 → 56%）；M16384 / 32768 慢：1.014 / 1.021×（6 轮中位；M32768 5178 → 5285 µs，209 → 205 TFLOPS，8.0 → 7.8% / 18.4 → 18.0%；XGMI 22.7 → 22.2 GB/s，55 → 53%）。
- 大 M 的 AR 慢不在计算：
  - 单卡只跑全部列块的计算 WG（没有 X / Y），M16384 / 32768 是 0.973 / 0.975×。8 卡上这时整个 kernel 由跨卡求和主导（M32768 计算约 2.2 ms、整个 5.2 ms）。
  - 计算 WG 每列步后加 `s_sleep(3)` 限速：8 卡 M16384 / 32768 反而 0.981 / 0.989×（对不限速，2 轮），M4096 1.035×：更快的计算 WG 挤了求和。
  - 没做按 M 限速：要加分派规则，8 B 布局是否同样受益也没测。
- 线程跟踪（单卡 M4096，路由均匀让两边都是满块；AR / DP 每个 wave 8 / 16 个列步）：
  - 每列步 VMEM 指令 7.5 → 3.5（6 条 8 B → 3 条 16 B），VALU 少 9%（136 → 124），VALU / MFMA 2.83 → 2.57。
  - MFMA 间隔不变（AR 105、DP 130 个时钟），等 vmcnt 仍占 47–62%：受读延迟限，不受发射限；AR 每个 wave 65.4k → 63.2k 个时钟、DP 不变。
- 试过：解码改 64 位移位（`_decode_pair`），每两个列步 VALU 334 → 310、寄存器不变，耗时 1.000–1.006×（AR）/ 0.978–0.999×（DP），在噪声内，没用。L29 连 4 wave Gate/Up 一起再试（每 216 条 MFMA 的 VALU 693 → 639）：DS DP4 `M_r` 1024 层内同窗 bench 1.015（1.009–1.019）、背靠背 1.002、能量 0.998，不用。

</details>

#### E. prefill H 切

- **用在哪**：#12 的 DS DP4 prefill 档 `M_r` ≥ 1409（TUNE 的 `dp_hsplit`；整条流程见 [3.5 E](#e-h-切的全收集与推送)）的 ④，
  替换 D 与 `Down_tp`；标签 `a8w4_down_lm256_h_c04` 等（`lm128` / `lm256` = 每项 128 / 256 行，`_cXY` = 从第 X 个列块起的 Y 个列块，
  一个列组一次 launch）。
- **输入 → 输出**：全收集的落地槽 uint8（槽 q = 卡 q 的 `I` 切片）、本卡的 w2h（2.1 的对照表：每个 expert 的本卡 1280 行 × 全部 `W·I` = 2304 个 K，
  设权重时各卡交换一次；16 B 布局（2.1），1×128 的 K 重排在转换前，每个 128-K 块是重排后的 128 个 K）
  → `routes` bf16 `[行数, 1280]`（按排序行）。默认按 1×128 组量化：落地槽按 64 个排序行一块
  （块内 64 × 576 B FP8，再接 [5 组][64 行] 的 f32 组 scale），w2 的 K 按组重排，`routes` 已乘组 scale。行 scale 版（层的
  `HSPLIT_G128` 关）：落地槽 `[W, 行数, 592]`（每行 576 B FP8 + 这一片的 f32 scale），`routes` 在该行末片的 scale 上，另写 `rscale`
  f32 `[行数]`（每行末片的 scale，X 求和时乘）。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>BM 256 · 1×128（默认）</td><td><code>M_r</code> ≥ 4097（<code>W·M_r</code> &gt; 16384）</td><td>1，常驻（LDS）</td><td>256 → 2（0 溢出）</td><td>48 KiB</td><td>一项 = 同一 expert 至多 4 个排序块（256 行）× 256 列，K 每步 128（共 18 步）</td><td>8（两组各 4 个）</td><td>2 → 2</td><td>2×4（两组各管每个 M64 包的一半行；组内每 wave 64 列）</td><td>128 行 × 64 列</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS DP4（#12，M_r ≥ 4097） · 主路径 + Ⓖ 1×128 + Ⓟ PF 1、项末收尾</summary><pre>常量：K = 2304 = 18 个 K128 步，按 1×128 组重排（每卡 4 个整 128 组各占一个 K128 步，4 个 64 尾组两两并进最后 2 步；w2 同序）；一项 = 256 行（4 个 M64 包 p）× 256 列； ◀Ⓖ
     阶段 s = 4·kb + p，共 72 个；8 个 wave：组 g 管每个 M64 包的第 16g..16g+15、32+16g..47+16g 行（两个 M16 行组），wave w 管 64 列（4 个 N16）
序言（每个 WG，常驻到本 XCD 的项取完）
  读第一项的 tile、expert → 发读它 K128 步 0 的 W 片 → 等 → 解码写进 LDS
  → 等第一项各行所在段的旗（各对端 SDMA 已落地；有上限，超时置入口错误位）→ 发读第一项阶段 0–1 的 x 包与阶段 0 的组 scale ◀ⒼⓅ
for 每一项 ◀Ⓟ
  x 包 0 写进 LDS 环 → b → [组 1] 再 b（从此比组 0 晚一个 b）
  for s = 0 … 71（kb = s / 4，p = s % 4）
    内存部分（优先级 0）
      [s ≤ 70] x 包 s+1 写进 LDS 环的另一槽
      | [p = 0] 从 LDS 读 K128 步 kb 的 W 进寄存器（整块持有到 p = 3）
      | [p = 2、3] K128 步 kb+1 的 W 片（p = 0、1 发的读）解码后写进 LDS
      | 从 LDS 读 x 包 s（2 个 K64 × 2 个 M16 行组）
      | [s = 0、1、2] 下一项的 tile、expert、权重描述符、段旗
      | [s = 68] 等下一项各行所在段的旗（有上限） ◀Ⓟ
      | 读阶段 s+1 本包两个行组的组 scale（每组一次 8 B：第 r、r+32 行相邻；过了本项是下一项的） ◀Ⓖ
      | 发读 x 包 s+2（过了本项就是下一项的） ◀Ⓟ
      | [p = 0、1] 发读 K128 步 kb+1 的 W 片（每 wave 1 片：16 个 W 行 × 128 K，每 lane 16 B）
      | [s = 71] 发读本项 256 列的通道因子
    → 等 LDS → b
    计算部分（优先级 0） ◀Ⓖ
      [p = 0，kb &gt; 0] tile 不足 P 块时，上一 K128 步末包的待并单元按块数选位并进累加器（retire_tail） ◀Ⓖ
      → 32 条 MFMA 分 4 个单元（1 个 M16 行组 × 2 个 N16 × 本组的 K；尾组的两步 8 个单元、各一个 K64）：单元先进部分累加器， ◀Ⓖ
        每条 MFMA 后把上一单元的 1–2 个元素并进累加器（acc = fma(部分, 组 scale, acc)，项的 K128 步 0 用乘；栅栏 + 空 asm 钉住） ◀Ⓖ
    → b
  [组 0] 补一次 b（两组重新对齐）
  本项最后一个待并单元并进累加器（不足 P 块的先按块数选位） ◀Ⓖ
  本项的收尾：× 通道因子 → bf16 → 经 x 环的 LDS 转成整行 → 写 routes ◀Ⓟ</pre></details></td></tr>
<tr><td>BM 128 · 1×128（默认）</td><td><code>M_r</code> 1409–4096</td><td>同上</td><td>195 → 2</td><td>64 KiB</td><td>同一 expert 至多 2 个排序块（128 行）× 256 列，同上</td><td>8</td><td>2 → 2</td><td>同上</td><td>64 行 × 64 列</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS DP4（#12，M_r 1409–4096） · 主路径 + Ⓐ BM 128 + Ⓖ 1×128</summary><pre>常量：K = 2304 = 18 个 K128 步，按 1×128 组重排（每卡 4 个整 128 组各占一个 K128 步，4 个 64 尾组两两并进最后 2 步；w2 同序）；一项 = 128 行（2 个 M64 包 p）× 256 列； ◀ⒶⒼ
     阶段 s = 2·kb + p，共 36 个；8 个 wave：组 g 管每个 M64 包的第 16g..16g+15、32+16g..47+16g 行（两个 M16 行组），wave w 管 64 列（4 个 N16） ◀Ⓐ
序言（每个 WG，常驻到本 XCD 的项取完）
  读第一项的 tile、expert → 发读它 K128 步 0 的 W 片 → 等 → 解码写进 LDS
  → 等第一项各行所在段的旗（各对端 SDMA 已落地；有上限，超时置入口错误位）→ 发读第一项阶段 0–2 的 x 包与阶段 0 的组 scale ◀Ⓖ
for 每一项（上一项的收尾在本项的 K128 步 0 里）
  x 包 0 写进 LDS 环 → b → [组 1] 再 b（从此比组 0 晚一个 b）
  for s = 0 … 35（kb = s / 2，p = s % 2） ◀Ⓐ
    内存部分（优先级 0）
      [s ≤ 34] x 包 s+1 写进 LDS 环的另一槽 ◀Ⓐ
      | [p = 0] 从 LDS 读 K128 步 kb 的 W 进寄存器（整块持有到 p = 1） ◀Ⓐ
      | [p = 1] K128 步 kb+1 的 W 片（p = 0 发的读）解码后写进 LDS ◀Ⓐ
      | 从 LDS 读 x 包 s（2 个 K64 × 2 个 M16 行组）
      | [s = 0、1、2] 下一项的 tile、expert、权重描述符、段旗
      | [s = 31] 等下一项各行所在段的旗（有上限） ◀Ⓐ
      | 读阶段 s+1 本包两个行组的组 scale（每组一次 8 B：第 r、r+32 行相邻；过了本项是下一项的） ◀Ⓖ
      | 发读 x 包 s+3（过了本项就是下一项的）
      | [p = 0] 发读 K128 步 kb+1 的 W 片（每 wave 2 片：16 个 W 行 × 128 K，每 lane 16 B） ◀Ⓐ
      | [s = 35] 发读本项 256 列的通道因子 ◀Ⓐ
      | [kb = 0] 上一项 M64 包 p 的收尾：× 通道因子 → bf16 → 经 LDS 转成整行 → 写 routes
    → 等 LDS → b
    计算部分（优先级 0） ◀Ⓖ
      [p = 0，kb &gt; 0] tile 不足 P 块时，上一 K128 步末包的待并单元按块数选位并进累加器（retire_tail） ◀Ⓖ
      → 32 条 MFMA 分 4 个单元（1 个 M16 行组 × 2 个 N16 × 本组的 K；尾组的两步 8 个单元、各一个 K64）：单元先进部分累加器， ◀Ⓖ
        每条 MFMA 后把上一单元的 1–2 个元素并进累加器（acc = fma(部分, 组 scale, acc)，项的 K128 步 0 用乘；栅栏 + 空 asm 钉住） ◀Ⓖ
    → b
  [组 0] 补一次 b（两组重新对齐）
  本项最后一个待并单元并进累加器（不足 P 块的先按块数选位） ◀Ⓖ
收尾
  最后一项的收尾：× 通道因子 → bf16 → 经 LDS 转成整行 → 写 routes</pre></details></td></tr>
<tr><td>BM 256 · 行 scale（回退）</td><td><code>M_r</code> ≥ 4097，层的 <code>HSPLIT_G128</code> 关时（A/B 对照）</td><td>1，常驻（LDS）</td><td>250 → 2</td><td>64 KiB</td><td>一项 = 同一 expert 至多 4 个排序块（256 行）× 256 列，K 每步 128（共 18 步）</td><td>8（两组各 4 个）</td><td>2 → 2</td><td>2×4（两组各管每个 M64 包的一半行；组内每 wave 64 列）</td><td>128 行 × 64 列</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS DP4（#12，M_r ≥ 4097，行 scale） · 主路径</summary><pre>常量：K = 2304 = 18 个 K128 步（每张卡一片 576 = 4.5 步：片界在 K128 步 4 的后半、9 的开头、13 的后半）；一项 = 256 行（4 个 M64 包 p）× 256 列；
     阶段 s = 4·kb + p，共 72 个；8 个 wave：组 g 管每个 M64 包的第 16g..16g+15、32+16g..47+16g 行（两个 M16 行组），wave w 管 64 列（4 个 N16）
序言（每个 WG，常驻到本 XCD 的项取完）
  读第一项的 tile、expert → 发读它 K128 步 0 的 W 片 → 等 → 解码写进 LDS
  → 等第一项各行所在段的旗（各对端 SDMA 已落地；有上限，超时置入口错误位）→ 发读第一项阶段 0–2 的 x 包
for 每一项（上一项的收尾在本项的 K128 步 0 里）
  x 包 0 写进 LDS 环 → b → [组 1] 再 b（从此比组 0 晚一个 b）
  for s = 0 … 71（kb = s / 4，p = s % 4）
    内存部分（优先级 0）
      [s ≤ 70] x 包 s+1 写进 LDS 环的另一槽
      | [p = 0] 从 LDS 读 K128 步 kb 的 W 进寄存器（整块持有到 p = 3）
      | [p = 2、3] K128 步 kb+1 的 W 片（p = 0、1 发的读）解码后写进 LDS
      | 从 LDS 读 x 包 s（2 个 K64 × 2 个 M16 行组）
      | [s = 0、1、2] 下一项的 tile、expert、权重描述符、段旗
      | [s = 67] 等下一项各行所在段的旗（有上限）
      | [片界前 2 个阶段] 读本包两个行组在片界两边的 scale
      | 发读 x 包 s+3（过了本项就是下一项的）
      | [p = 0、1] 发读 K128 步 kb+1 的 W 片（每 wave 1 片：16 个 W 行 × 128 K，每 lane 16 B）
      | [s = 71] 发读本项 256 列的通道因子
      | [kb = 0] 上一项 M64 包 p 的收尾：× 通道因子 → bf16 → 经 LDS 转成整行 → 写 routes
    → 等 LDS → b
    计算部分（优先级 3）
      [片界所在的 K64 半步] 本包累加器 × s_q / s_q+1（重标定到下一片的 scale）；[最后一个片界] 本包各行末片的 scale 写进 rscale
      → 32 条 MFMA（2 个 K64 × 2 个 K32 × 4 个 N16 × 2 个 M16 行组）
    → b
  [组 0] 补一次 b（两组重新对齐）
收尾
  最后一项的收尾：× 通道因子 → bf16 → 经 LDS 转成整行 → 写 routes</pre></details></td></tr>
<tr><td>BM 128 · 行 scale（回退）</td><td><code>M_r</code> 1409–4096，<code>HSPLIT_G128</code> 关时</td><td>同上</td><td>181 → 2</td><td>64 KiB</td><td>同一 expert 至多 2 个排序块（128 行）× 256 列，同上</td><td>8</td><td>2 → 2</td><td>同上</td><td>64 行 × 64 列</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS DP4（#12，M_r 1409–4096，行 scale） · 主路径 + Ⓐ BM 128</summary><pre>常量：K = 2304 = 18 个 K128 步（每张卡一片 576 = 4.5 步：片界在 K128 步 4 的后半、9 的开头、13 的后半）；一项 = 128 行（2 个 M64 包 p）× 256 列； ◀Ⓐ
     阶段 s = 2·kb + p，共 36 个；8 个 wave：组 g 管每个 M64 包的第 16g..16g+15、32+16g..47+16g 行（两个 M16 行组），wave w 管 64 列（4 个 N16） ◀Ⓐ
序言（每个 WG，常驻到本 XCD 的项取完）
  读第一项的 tile、expert → 发读它 K128 步 0 的 W 片 → 等 → 解码写进 LDS
  → 等第一项各行所在段的旗（各对端 SDMA 已落地；有上限，超时置入口错误位）→ 发读第一项阶段 0–2 的 x 包
for 每一项（上一项的收尾在本项的 K128 步 0 里）
  x 包 0 写进 LDS 环 → b → [组 1] 再 b（从此比组 0 晚一个 b）
  for s = 0 … 35（kb = s / 2，p = s % 2） ◀Ⓐ
    内存部分（优先级 0）
      [s ≤ 34] x 包 s+1 写进 LDS 环的另一槽 ◀Ⓐ
      | [p = 0] 从 LDS 读 K128 步 kb 的 W 进寄存器（整块持有到 p = 1） ◀Ⓐ
      | [p = 1] K128 步 kb+1 的 W 片（p = 0 发的读）解码后写进 LDS ◀Ⓐ
      | 从 LDS 读 x 包 s（2 个 K64 × 2 个 M16 行组）
      | [s = 0、1、2] 下一项的 tile、expert、权重描述符、段旗
      | [s = 31] 等下一项各行所在段的旗（有上限） ◀Ⓐ
      | [片界前 2 个阶段] 读本包两个行组在片界两边的 scale
      | 发读 x 包 s+3（过了本项就是下一项的）
      | [p = 0] 发读 K128 步 kb+1 的 W 片（每 wave 2 片：16 个 W 行 × 128 K，每 lane 16 B） ◀Ⓐ
      | [s = 35] 发读本项 256 列的通道因子 ◀Ⓐ
      | [kb = 0] 上一项 M64 包 p 的收尾：× 通道因子 → bf16 → 经 LDS 转成整行 → 写 routes
    → 等 LDS → b
    计算部分（优先级 3）
      [片界所在的 K64 半步] 本包累加器 × s_q / s_q+1（重标定到下一片的 scale）；[最后一个片界] 本包各行末片的 scale 写进 rscale
      → 32 条 MFMA（2 个 K64 × 2 个 K32 × 4 个 N16 × 2 个 M16 行组）
    → b
  [组 0] 补一次 b（两组重新对齐）
收尾
  最后一项的收尾：× 通道因子 → bf16 → 经 LDS 转成整行 → 写 routes</pre></details></td></tr>
</tbody>
</table>

  - grid = CU 数（304），常驻一轮。项 = 行 tile × 本列组的一个列块（256 列）；同一行 tile 的列块相邻，每 38 项（每 XCD 的 WG 数，
    一段正好一轮）一段轮流分给各 XCD（x 在 XCD 的 L2 里复用），XCD 内的 WG 每隔 38 项取一项。末组（1 个列块）只算整轮：行 tile 数除以
    304 的余数那几个 tile 的末组列块挪到前一组的项尾（末组因此少一轮；挪去的项先占前一组最后一轮空着的 WG，放不下时前一组多一轮）。
    行 tile 由前一个小 kernel 在设备上从排序结果切（每个 expert 的连续排序块每 P 个一组，P = 4 / 2），不用主机同步。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | `M_r` 8192（BM 256，947 个行 tile；列组 4 / 1 个列块） | 304 | 304 | 1 | 一轮常驻：每 WG 约 12.6 / 3 项（末组 35 个 tile 挪进前组） |
  | `M_r` 4096（BM 128，951 个行 tile；列组 4 / 1 个列块） | 304 | 304 | 1 | 一轮常驻：每 WG 约 12.6 / 3 项（末组 39 个 tile 挪进前组） |

- **数据放置**：x 按排序行连续（全收集按排序行落地）：一个 M64 包 = 64 行 × 128 K 的 FP8（8 KiB），提前 3 个阶段（BM 256 的 1×128
  为 2 个）发读进寄存器，再写进 LDS 两槽环；W 每个 K128 步一块（256 行 × 128 K），8 个 wave 各发 2 片（16 个 W 行 × 128 K：每 lane
  一次 16 B = 一行的一个 32-K 组，指数差一个字管 4 个 K128 步）的读、解码成 FP8 写进 LDS（一片的一行占两个 16 B 列，按行异或换位），
  下一步的第一个阶段每个 wave 把自己 64 列的整块读进寄存器、各包共用（32 个寄存器）；累加器一份（BM 256 每 wave
  32 个 16×16 块 = 128 个寄存器）；收尾在下一项的 K128 步 0 里做，经第三块 LDS（每 wave 2 KiB）转成整行写出，BM 256 的 1×128 则在
  项末借 x 环的 LDS 做收尾。1×128 另每阶段提前读下一阶段的组 scale（每组一次 8 B，第 r、r+32 行），单元先进部分累加器再并进累加器。
- **流水线**（一个 WG；两组 wave 每个阶段分内存、计算两部分，组 1 晚一个 b，一组算时另一组搬）。默认路径（1×128 组 scale）逐行展开的完整流程在上表前两行下面：BM 256（`M_r` ≥ 4097）= 主路径 + Ⓖ + Ⓟ，BM 128（1409–4096）= 主路径 + Ⓐ + Ⓖ；下图画的主路径是 `HSPLIT_G128` 关时的行 scale 回退版 BM 256，只作改动包的底稿。Ⓖ 与图的差别：K 按 1×128 组重排、每阶段提前读下一阶段的组 scale、单元先进部分累加器再逐条并进累加器，不再片界重标定、不写 rscale；BM 256 再加 Ⓟ（x 提前 2 个阶段、收尾在项末借 x 环），BM 128 再加 Ⓐ（一项 2 个 M64 包、每 K128 步 2 个阶段）：

```text
常量：K = 2304 = 18 个 K128 步（每张卡一片 576 = 4.5 步：片界在 K128 步 4 的后半、9 的开头、13 的后半）；一项 = 256 行（4 个 M64 包 p）× 256 列；
     阶段 s = 4·kb + p，共 72 个；8 个 wave：组 g 管每个 M64 包的第 16g..16g+15、32+16g..47+16g 行（两个 M16 行组），wave w 管 64 列（4 个 N16）
序言（每个 WG，常驻到本 XCD 的项取完）
  读第一项的 tile、expert → 发读它 K128 步 0 的 W 片 → 等 → 解码写进 LDS
  → 等第一项各行所在段的旗（各对端 SDMA 已落地；有上限，超时置入口错误位）→ 发读第一项阶段 0–2 的 x 包
for 每一项（上一项的收尾在本项的 K128 步 0 里）
  x 包 0 写进 LDS 环 → b → [组 1] 再 b（从此比组 0 晚一个 b）
  for s = 0 … 71（kb = s / 4，p = s % 4）
    内存部分（优先级 0）
      [s ≤ 70] x 包 s+1 写进 LDS 环的另一槽
      | [p = 0] 从 LDS 读 K128 步 kb 的 W 进寄存器（整块持有到 p = 3）
      | [p = 2、3] K128 步 kb+1 的 W 片（p = 0、1 发的读）解码后写进 LDS
      | 从 LDS 读 x 包 s（2 个 K64 × 2 个 M16 行组）
      | [s = 0、1、2] 下一项的 tile、expert、权重描述符、段旗
      | [s = 67] 等下一项各行所在段的旗（有上限）
      | [片界前 2 个阶段] 读本包两个行组在片界两边的 scale
      | 发读 x 包 s+3（过了本项就是下一项的）
      | [p = 0、1] 发读 K128 步 kb+1 的 W 片（每 wave 1 片：16 个 W 行 × 128 K，每 lane 16 B）
      | [s = 71] 发读本项 256 列的通道因子
      | [kb = 0] 上一项 M64 包 p 的收尾：× 通道因子 → bf16 → 经 LDS 转成整行 → 写 routes
    → 等 LDS → b
    计算部分（优先级 3）
      [片界所在的 K64 半步] 本包累加器 × s_q / s_q+1（重标定到下一片的 scale）；[最后一个片界] 本包各行末片的 scale 写进 rscale
      → 32 条 MFMA（2 个 K64 × 2 个 K32 × 4 个 N16 × 2 个 M16 行组）
    → b
  [组 0] 补一次 b（两组重新对齐）
收尾
  最后一项的收尾：× 通道因子 → bf16 → 经 LDS 转成整行 → 写 routes
```

记号：`→` 必要先后；`|` 穿插、不定精确顺序；`b` = WG barrier；内存 / 计算部分 = 一个阶段的两半，两组 wave 错开一个 b；
片界 = 两张卡的 `I` 切片在 K 上的交界（scale 在此换片）；`[条件]` = 只在条件成立时做。

<details><summary>Ⓐ BM 128 · DS DP4 的 M_r 1409–4096：一项 128 行（2 个 M64 包），每个 K128 步 2 个阶段；W 片在 p = 0 一次发 4 片、p = 1 解码写进 LDS</summary>

```diff
~ 「256 行（4 个 M64 包 p）」→「128 行（2 个 M64 包 p）」
~ 「阶段 s = 4·kb + p，共 72 个」→「阶段 s = 2·kb + p，共 36 个」
~ 「for s = 0 … 71（kb = s / 4，p = s % 4）」→「for s = 0 … 35（kb = s / 2，p = s % 2）」
~ 「[s ≤ 70]」→「[s ≤ 34]」
~ 「（整块持有到 p = 3）」→「（整块持有到 p = 1）」
~ 「[p = 2、3] K128 步 kb+1 的 W 片（p = 0、1 发的读）」→「[p = 1] K128 步 kb+1 的 W 片（p = 0 发的读）」
~ 「[s = 67]」→「[s = 31]」
~ 「[p = 0、1] 发读 K128 步 kb+1 的 W 片（每 wave 1 片」→「[p = 0] 发读 K128 步 kb+1 的 W 片（每 wave 2 片」
~ 「[s = 71]」→「[s = 35]」
```

</details>

<details><summary>Ⓖ 1×128 · DS DP4 H 切的默认（层的 <code>HSPLIT_G128</code>；写法照 hybrid kloop）：K 按组重排，每阶段提前读下一阶段的组 scale，单元进部分累加器、下一单元的每条 MFMA 后并进它的 1–2 个元素；不再片界重标定、不写 rscale；计算部分优先级 0（3 → 0 在 BM 128 快 5%、BM 256 快 1–2%，并进的 FMA 与另一组内存部分的 W 解码争 VALU 发射口）</summary>

```diff
~ 「（每张卡一片 576 = 4.5 步：片界在 K128 步 4 的后半、9 的开头、13 的后半）」→「，按 1×128 组重排（每卡 4 个整 128 组各占一个 K128 步，4 个 64 尾组两两并进最后 2 步；w2 同序）」
~ 「阶段 0–2 的 x 包」→「阶段 0–2 的 x 包与阶段 0 的组 scale」
~ 「| [片界前 2 个阶段] 读本包两个行组在片界两边的 scale」→「| 读阶段 s+1 本包两个行组的组 scale（每组一次 8 B：第 r、r+32 行相邻；过了本项是下一项的）」
~ 「计算部分（优先级 3）」→「计算部分（优先级 0）」
  …
-       [片界所在的 K64 半步] 本包累加器 × s_q / s_q+1（重标定到下一片的 scale）；[最后一个片界] 本包各行末片的 scale 写进 rscale
-       → 32 条 MFMA（2 个 K64 × 2 个 K32 × 4 个 N16 × 2 个 M16 行组）
+       [p = 0，kb > 0] tile 不足 P 块时，上一 K128 步末包的待并单元按块数选位并进累加器（retire_tail）
+       → 32 条 MFMA 分 4 个单元（1 个 M16 行组 × 2 个 N16 × 本组的 K；尾组的两步 8 个单元、各一个 K64）：单元先进部分累加器，
+         每条 MFMA 后把上一单元的 1–2 个元素并进累加器（acc = fma(部分, 组 scale, acc)，项的 K128 步 0 用乘；栅栏 + 空 asm 钉住）
  …
    [组 0] 补一次 b（两组重新对齐）
+   本项最后一个待并单元并进累加器（不足 P 块的先按块数选位）
```

</details>

<details><summary>Ⓟ PF 1、项末收尾 · BM 256 的 1×128（<code>HSPLIT_G128_DOWN</code>）：x 提前 2 个阶段；收尾在项末、借 x 环的 LDS（腾寄存器：256 个、0 溢出；PF 2 时溢出 5 个，收尾放下一项头部慢 1–2%）。项末怎么排：72 个阶段跑完、组 0 补一次 b，两组对齐后同时收尾（不再错开 b，这段没有 MFMA）：并进末单元 → × 通道因子 → bf16 → 写进 x 环里本 wave 的 2 KiB → 同一 wave 读回整行写 routes → 等 LDS → b；下一项的 x 包 0–1（阶段 70、71 发读）、K128 步 0 的 W（阶段 68、69 发读，70、71 解码进 LDS）与阶段 0 的组 scale（阶段 71 读）都在收尾之前发出、收尾时在途；下一项开头组 1 再补一个 b，重新错开</summary>

```diff
~ 「阶段 0–2 的 x 包」→「阶段 0–1 的 x 包」
~ 「[s = 67]」→「[s = 68]」
~ 「发读 x 包 s+3」→「发读 x 包 s+2」
~ 「for 每一项（上一项的收尾在本项的 K128 步 0 里）」→「for 每一项」
  …
-       | [kb = 0] 上一项 M64 包 p 的收尾：× 通道因子 → bf16 → 经 LDS 转成整行 → 写 routes
  …
    本项最后一个待并单元并进累加器（不足 P 块的先按块数选位）
+   本项的收尾：× 通道因子 → bf16 → 经 x 环的 LDS 转成整行 → 写 routes
  …
- 收尾
-   最后一项的收尾：× 通道因子 → bf16 → 经 LDS 转成整行 → 写 routes
```

</details>

- **关键设计**：一项 256 行 × 256 列、算完整个 `K`：每条 W 读喂的 MFMA 是 `Down_tp`（M64 块）的 4 倍，跨卡只剩 token 和；
  单卡 C 对 `Down_tp` 的计算体快 1.28–1.32×（`M_r` 8192，稳态，单卡原型）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **来源**：hybrid-eval large_M 的 K 循环（两组 wave 乒乓、W 整块持有、x 两槽环），先做单卡原型，再移植到本仓库的 8 B 布局（M7 起 16 B 布局）。
  x 按排序行连续是前提：按路由取行时 K 循环被访存等待卡住（vmcnt 8.1% 对 0.9%），只快 1.11–1.15×。
- **行 scale 版：每片一个 scale、片界重标定**（`HSPLIT_G128` 关）：Gate/Up 按每卡四分之一行 amax / 240 量化（与 `Down_tp` 路径同网格、`mid` 逐位相同，精度与之
  一致）；在片界把累加器乘 s_q / s_q+1，末片 scale 留给 X 乘。每包每 wave 32 条 VALU 乘，片界的 scale 提前 2 个阶段读；重标定占单卡 C 的 4–6%（去掉重标定对比）。
  试过按 K 步链式重标定合并的 1×64 / 1×128 分块 scale（Down 每个 K64 / K128 合并一次 scale）：C 慢 16–53%（部分累加器溢出、或乘与
  重分发的 VALU），不用；E8M0 分块 scale 过不了容差。1×128 要用下一条的部分累加器写法才不慢。
- **1×128（默认，层的 `HSPLIT_G128`；down_lm 的 `G128`）**：照 hybrid kloop 的写法合并（issue_pairs / retire_tail）——K 重排（每卡 4 个整 128 组各占一个 K128 块，
  4 个 64 尾组两两并进最后 2 块；w2 同序重排，建层时做），单元 = 1 个 M 片 × 2 个 N 片 × 一组 K，部分累加器 2 槽，下一单元每条 MFMA
  后并进 1–2 个元素（尾组 2 个；项的 K128 步 0 用乘；acc = fma(part, s, acc)），sched_barrier + 空 asm 钉住次序；不再片界重标定、
  不写 rscale（route_sum 乘 1）；BM 256（P = 4）要 PF 1 + EPI_NEXT 0（253 个寄存器）。落地槽按 64 行一块（`GBLOCK`：块内 FP8 行后接
  [组][64 行] 的 scale，第 r 与 r+32 行相邻，一次 8 B 读两行的 scale）。单卡：周期与按片重标定持平（−1.3…+0.6%），每条 MFMA 后多出的
  1–2 条 FMA 让功耗墙下的时钟低约 4%，背靠背能量 +3.4–4.1%；层内与 Gate/Up 收尾量化（3.2 D Ⓖ）一起算更快（3.5 E「关键设计」里的同窗数）。
- **BM 256 去溢出**（首版 139 个寄存器溢出到 scratch）：片界的 scale 按需在前 2 个阶段读、x 的行偏移改成标量（只剩不变的 lane 偏移）、
  scale / rscale 的地址拆成不变的 lane 偏移 + 标量 → 249 个、0 溢出。
- **P 按批**：`M_r` ≤ 4096 每个 expert 只有 1–5 个排序块，BM 256 一半是空包，用 BM 128（4096 换 BM 256 层内慢 2.2%）；8192 用 BM 256。空包跳过 MFMA。
- **列组**：Down 按列组分 2 次 launch（列块 0–3、4），前一组的推送拷贝压在后一组的 C 与 X 下（3.5 E）；末组 1 个列块，露出的尾巴短；
  再多分一组就多一次 launch 的收尾，得不偿失（4 / 1 对 3 / 2（4096）、3 / 1 / 1（8192）同窗 bench 0.991 / 0.983×、背靠背 0.985 / 0.980×）。
  层内逐 kernel（bench 协议，最慢卡中位）：`M_r` 8192 C 1539 + 352 µs，4096 735 + 200 µs。
- **整轮**（down_lm 的 `EXTRA` / `TRIM`，XCD 段长 = 每 XCD 的 WG 数）：每 40 项一段时一个 XCD 两三段 = 80 / 120 项，38 个 WG 要多跑一轮
  （120 / 38 → 4 轮，平均才 3.1）；38 项一段、末组的余数 tile 挪进前组，末组正好 3 轮。对每 40 项一段：C 末组 8192 445 → 352 µs、
  4096 247 → 200 µs，前组 1584 → 1539 / 738 → 735 µs；同窗 bench 0.991 / 0.991×、背靠背 0.987 / 0.986×、能量 0.983 / 0.990×（8192 / 4096）。
  单卡同理：M 16384 的末组只改段长 269 → 204 µs。
- **w2 的 16 B 布局**（L13；M7 删掉 8 B 布局的分支，只留这一种）：每 wave 每 K128 步 2 条 16 B 读 + 2 个指数差字（8 B 布局 4 条 8 B + 4 个字），
  查表少建一半，解码后写进同一 LDS 块（读法与累加不变）；寄存器 BM 256 253 → 256（0 溢出）、BM 128 190 → 195。BM 256 的 W 片按
  p = 0、1 发、p = 2、3 解码（PF 1 也是；试过 0 / 2 发 1 / 3 解码、1 / 2 发 2 / 3 解码：单卡 bench 慢 1–2.5%，稳态持平）。单卡同窗
  （1×128，÷ 8 B）：BM 128（M 16384）bench 0.930、稳态时间与能量 0.976（周期 −8%、时钟也降）；BM 256（M 32768，3 张卡）bench 0.97、
  稳态 0.99。层内同窗 3 份：`M_r` 4096 bench 0.983–0.993、背靠背 0.983–0.988、能量 0.987；8192 0.999 / 0.998 / 0.995——C 省下的
  周期在功耗墙下大多变成更低的时钟，BM 256 每 K128 步 4 个阶段、W 的份量本来就小。
- **读量**（单卡 PMC，`M_r` 8192，读字节 = TCC_BUBBLE × 128 + 其余读请求 × 64）：5 个列块一次 launch EA 读 1.52 GB（A 读一遍 + W 约 1.1 GB，
  多出的是 W 跨 XCD 段、半行跨 128 B 线），两个列组合计 2.10 GB（A 读两遍）。同一行 tile 的列块是相邻项、同一 XCD 同时算，已经是行 tile
  优先；C 平均只读约 0.9 TB/s，不受访存限制，再排也只能省约 0.4 GB（约 0.02 J / 次）。
- **为什么每个阶段一个 b 够**（三块 LDS 的生命周期，照 down_lm 的代码读出；每个内存部分末尾先等本 wave 的 LDS 读写完成再 b，计算部分末尾也 b）：
  组 1 在项开头多一个 b，从此比组 0 晚一个 b，于是组 0 的内存部分 s 与组 1 的计算部分 s−1 同时、组 0 的计算部分 s 与组 1 的内存部分 s 同时：

  ```text
  b 之间      │ 段 1        │ 段 2        │ 段 3          │ 段 4
  组 0        │ 内存 s      │ 计算 s      │ 内存 s+1      │ 计算 s+1
  组 1        │ 计算 s−1    │ 内存 s      │ 计算 s        │ 内存 s+1
  ```

  | 缓冲（大小） | 谁写、何时 | 谁读、何时 | 为什么一个 b 够 |
  |---|---|---|---|
  | x 环（16 KiB：两槽，每槽一个 M64 包 = 64 行 × 128 K 的 FP8） | 包 s+1 写进槽 (s+1) % 2：每个 wave 写 8 行（每线程 16 B；组 0 写第 0–31 行、组 1 写 32–63 行），各在自己的内存部分 s 写 | 包 s 在内存部分 s 读进寄存器：组 0 读每包第 0–15、32–47 行，组 1 读 16–31、48–63 行 | 槽 (s+1) % 2 上一次被读是包 s−1：组 1 在它的内存 s−1 读，那段末的 b 正是组 0 内存 s（写这个槽）开始前的 b；反过来组 1 在内存 s 写它那一半时，组 0 早在内存 s−1 读完。写好的包 s+1：组 1 写的一半在它内存 s 末的 b 之后才轮到组 0 的内存 s+1 读，组 0 写的一半隔三个 b 才被组 1 读 |
  | W 块（32 KiB：K128 步 kb 解码后的 256 行 × 128 K） | K128 步 kb+1 的 W 片：每个 wave 解 2 片（16 行 × 128 K）写进来，BM 256 在 p = 2、3（读在 p = 0、1 发），BM 128 在 p = 1（读都在 p = 0 发） | p = 0 每个 wave 把自己 64 列的整块读进寄存器（32 个），整个 K128 步持有 | 组 1 在它的内存部分 4kb（BM 128：2kb）读完旧块，那段末的 b 之后组 0 才进入写新块的内存部分（BM 128 正好隔一个 b，BM 256 隔三个）；新块写完到下一步 p = 0 再读之间至少隔一个 b |
  | 收尾暂存（默认第三块 LDS，每 wave 2 KiB 共 16 KiB；BM 256 的 1×128 借 x 环） | 本 wave 把上一项（或本项）的 bf16 结果按 16 行 × 128 B 写进自己那块 | 同一个 wave 按整行读回、写 `routes` | 同一个 wave 写了再读，只等 LDS 写完、不要 b；借 x 环时在项末：组 0 先补一个 b 让两组对齐（此时两组都读完了最后一包），暂存后再 b，下一项才往槽 0 写包 0 |

  累加器只有一份（寄存器）：默认路径上一项包 p 的收尾放在下一项 K128 步 0 的内存部分 p，赶在同一阶段的计算部分重新初始化这两个 M16 行组的累加器之前。
  下一项各行所在段的旗在 s = S − PF − 3（BM 256 的 1×128 为 68、行 scale 版 67，BM 128 为 31）等，比第一次发读下一项的 x 包早两个阶段；为什么早两个阶段依据未记录。
- **收尾挪进下一项**（同单卡原型）：收尾 VALU 与写出摊进下一项 K128 步 0 的内存部分；只有一份累加器，所以每个包的收尾要在本项的 MFMA 覆盖
  它之前做完。1×128 的 BM 256 例外（Ⓟ）：为寄存器把收尾放回项末、借 x 环的 LDS（摊进下一项时 256 个寄存器 + 5 个溢出、慢 1–2%）。
- **11 条核对**（compute bound kernel；单卡原型的 ATT：BM 256 @ 2304 × 1280 MFMA 忙 77.7%，等待 barrier 18% / LDS 14% / vmcnt 3.6%）：
  1 已做：8 wave 两组乒乓、常驻 304 WG；2 部分：内存部分有 W 片解码（每 K128 步每 wave 2 片 16 B，查表 2 次）
  与 K128 步 0 的上一项收尾；
  3 已做：行偏移是标量、片界 scale 的地址拆成不变 lane 偏移 + 标量；4 已做：一个 K128 步一阶段，x 两槽环 16 KiB、W 整块持有；
  5 已做：计算部分只有 MFMA 与片界的 32 条乘，无 `v_pk_`；6 已做：x 提前 3 个阶段、W 提前一个 K128 步；7 每阶段每 wave
  ≤ 1 个 x 包 + 1 片 W（16 B），约 ≤ 48 / CU（未单测）；8 已做：收尾挪进下一项；9 已做（单卡原型的 ATT）；10 已做（阶段末 barrier、
  优先级、乒乓）；11 已做：256 × 256 tile，`M_r` ≤ 4096 退到 128 行（空包多）。
  1×128（Ⓖ）的差别：5 每条 MFMA 后并进 1–2 个元素（尾组 2 个；项的 K128 步 0 用乘；栅栏交织，`v_pk_` 试过无效）；6 组 scale 提前 1 个阶段
  （提前 2 个无效）；7 组 scale 一次 8 B 读两行；8 BM 128 摊进下一项、BM 256 为寄存器放回项末；9 未做 ATT（用功耗计数把差异拆成周期与时钟，
  见上面 1×128 一条）。
- **试过不行的（H 切的 C）**：C 直接用 BF16 原子把每条路由加进 token 行（hybrid 的写法），见 3.5 E 折叠。

</details>

### 3.5 跨卡求和

⑤ 各档用哪种做法见 1.1 的表（选法见 [README 3.1](README.md#31-分档与跨卡求和)，协议见 [2.4](#24-跨卡同步)）；#4 用 aiter 的 custom all-reduce，不是本文的 kernel，不可用时退回 RCCL。

#### A. decode 交换

- **用在哪**：decode 档（#1–#3）的 ④ + ⑤，即 decode Down（[3.4 A](#a-decode-单槽--混合)、[B](#b-decode-槽对)）的最后一步，标签 `a8w4_down_decode[_pq][_mixed]_ar`，DP 换成 `_rs`；DS TP4 M 2–6 在[整层单 kernel](#整层单-kernel) `a8w4_decode_fused_ar` 的 Down WG 末尾（交换本身不变）。
- **输入 → 输出**：各 wave 写进 LDS 的本卡 f32 partial → bf16 `out` `[M, H]`（DP 只写本卡 token 的行）。
- **任务划分**（就是本卡 Down 的 WG，grid 与占用同 3.4 A / B；交换单位是 16 列的一「块」）：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>单槽 / 混合版的末步</td><td>#1–#3：Qwen <code>M ≤ 2</code>、DS / MTP / Pro 整个 decode 档</td><td>2–4（同 3.4 A；Pro 3，寄存器）</td><td>50–104 → 4–8（Pro 68 → 7）</td><td>3.1–6.1 KiB（Pro 4.6 KiB）</td><td>1 个 token × 32 列（两块）</td><td>WG 的 4–11 个里，做交换的 2 个</td><td>同 3.4 A（Pro 2 → 6）</td><td>1×2（每个 wave 换一块）</td><td>wave 0、1 各一块：lane <code>16g + c</code> 管第 <code>c</code> 列、来源卡 <code>g</code>（8 卡还管 <code>g + 4</code>）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · 单槽 / 混合版的末步 · 主路径</summary><pre>b（各 wave 的 partial 已写进 LDS）
→ 交换的 wave（单槽 / 混合：wave 0、1 各一个 16 列块；槽对：wave 0）
   读本块的奇偶位、错误位与各卡 inbox 地址
   | 读 LDS 里各 wave 的 partial，按固定顺序（shared 最后）加成本卡这一块的 f32 partial
→ [值恰好是哨兵] 换成另一个 NaN
→ lane 16g + c 把第 c 列写穿到第 g 号卡 inbox 里「本卡」的格 | [8 卡] 再写穿到第 g + 4 号卡（本卡不发；DP 只发给 home 卡）
→ 轮询本卡 inbox 里卡 g 发来的格 | [8 卡] 与卡 g + 4 的格（系统级读），到整个 wave 都不是哨兵（有界等待）
→ 收到的格写回哨兵
→ 卡号 0 … W−1 依次 f32 相加（本卡那份在寄存器；卡 s 的取自 lane 16·(s mod 4) + c 收到的第 ⌊s/4⌋ 格）→ 舍入 bf16 → lane &lt; 16 写 out
→ lane 0 翻转本块的奇偶位 → [超时] lane 0 置 decode 错误位</pre></details></td></tr>
<tr><td>槽对版的末步</td><td>#1–#3：Qwen <code>M ≥ 3</code></td><td>8–10（同 3.4 B）</td><td>62–70 → 7–8</td><td>2.9–5.1 KiB</td><td>1 个 token × 16 列（一块）</td><td>WG 的 3–4 个里，做交换的 1 个（wave 0）</td><td>同 3.4 B</td><td>1×1</td><td>同上，只有一块</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · 槽对版的末步 · 主路径</summary><pre>b（各 wave 的 partial 已写进 LDS）
→ 交换的 wave（单槽 / 混合：wave 0、1 各一个 16 列块；槽对：wave 0）
   读本块的奇偶位、错误位与各卡 inbox 地址
   | 读 LDS 里各 wave 的 partial，按固定顺序（shared 最后）加成本卡这一块的 f32 partial
→ [值恰好是哨兵] 换成另一个 NaN
→ lane 16g + c 把第 c 列写穿到第 g 号卡 inbox 里「本卡」的格 | [8 卡] 再写穿到第 g + 4 号卡（本卡不发；DP 只发给 home 卡）
→ 轮询本卡 inbox 里卡 g 发来的格 | [8 卡] 与卡 g + 4 的格（系统级读），到整个 wave 都不是哨兵（有界等待）
→ 收到的格写回哨兵
→ 卡号 0 … W−1 依次 f32 相加（本卡那份在寄存器；卡 s 的取自 lane 16·(s mod 4) + c 收到的第 ⌊s/4⌋ 格）→ 舍入 bf16 → lane &lt; 16 写 out
→ lane 0 翻转本块的奇偶位 → [超时] lane 0 置 decode 错误位</pre></details></td></tr>
</tbody>
</table>

  - grid = (`H`/32, `M`)（槽对版 (`H`/16, `M`)），同本卡 Down。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Pro TP8 M1（混合；MI300X，304 个 CU） | (224, 1) | 224 | 3 | 一轮 |
  | Qwen TP2 M3（槽对；MI308X，80 个 CU） | (160, 3) | 480 | 9 | 一轮 |

  - 一个 wave 的 64 个 lane 分 4 组：lane `16g + c` 管块里第 `c` 列、来源卡 `g`，8 卡时同一个 lane 还管卡 `g + 4`（不足 4 卡时 `g ≥ W` 的组空着）。
- **数据放置**：每卡一个 f32 `inbox`（发送的卡 × 块 × 16 列，两套，每块一个奇偶位，数据即旗），按最多 32 行开。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；AR：每张卡收齐各卡的 partial 自己加；DP：只有 token 的 home 卡收、写；`[8 卡]` = `W` = 8 时才做）：

```text
b（各 wave 的 partial 已写进 LDS）
→ 交换的 wave（单槽 / 混合：wave 0、1 各一个 16 列块；槽对：wave 0）
   读本块的奇偶位、错误位与各卡 inbox 地址
   | 读 LDS 里各 wave 的 partial，按固定顺序（shared 最后）加成本卡这一块的 f32 partial
→ [值恰好是哨兵] 换成另一个 NaN
→ lane 16g + c 把第 c 列写穿到第 g 号卡 inbox 里「本卡」的格 | [8 卡] 再写穿到第 g + 4 号卡（本卡不发；DP 只发给 home 卡）
→ 轮询本卡 inbox 里卡 g 发来的格 | [8 卡] 与卡 g + 4 的格（系统级读），到整个 wave 都不是哨兵（有界等待）
→ 收到的格写回哨兵
→ 卡号 0 … W−1 依次 f32 相加（本卡那份在寄存器；卡 s 的取自 lane 16·(s mod 4) + c 收到的第 ⌊s/4⌋ 格）→ 舍入 bf16 → lane < 16 写 out
→ lane 0 翻转本块的奇偶位 → [超时] lane 0 置 decode 错误位
```

记号：`→` 必要先后；`|` 穿插；`b` = WG barrier；写穿 / 系统级读 = 跨卡可见的写与读（3.1 A 图例）；哨兵 = inbox 空格的值；`[条件]` = 只在条件成立时做。

- **关键设计**：一个 kernel 替代 Down + all-reduce（DP：reduce-scatter），交换没舍入的 f32、只舍入一次：0.90–0.94×（Qwen TP2 M1–4，对单卡 decode + custom all-reduce）。
- **8 卡**：同一套流程，每个 lane 管两张源卡（多发一次、多轮询一个格），仍按卡号 0 … 7 的顺序在 f32 里相加，所以各卡逐位相同；寄存器不涨（第 4 节）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 交换不用 LDS；一个 wave 里每 16 个 lane 管一张卡（8 卡时管两张）。
- 对照（单卡 op 的 decode kernel + 单独 custom all-reduce，README 第 4 节 bench）：Qwen TP2 M1–4 0.90–0.94×，混合版（DS M1–2、MTP M1–4）0.92–0.995×；提交信息另记 TP2 32 行 0.97×（32 行在现在的 decode 上限之外）。
- lane `16g + c` 管卡 `g`（8 卡还有 `g + 4`）的第 `c` 列；`inbox` 按最多 32 行开（DS 5.2 MB、Pro 14.7 MB，两套），decode 上限由 1.4 定。
- **8 卡为什么每 lane 管两张卡**：64 个 lane 放不下 16 列 × 8 张卡各一组；每 lane 多发一次、多轮询一个格，交换仍在同一个 wave 里、一次等待收完，不另起 wave、不分两轮等（推断：没有与「两个 wave」「两轮」对比的实测）。
- 轮询与之后的取值都在整个 wave 一起做：任一 lane 的任一格还是哨兵就整个 wave 再轮询，不在发散的分支里做跨 lane 操作（发散分支后的跨 lane 读会静默出错）。
- `W` ≤ 4 时每 lane 只管一张卡，编译产物与只支持 4 卡时逐字相同（W = 2 / 4 的全部 kernel 核过）。
- 8 卡寄存器：Pro 只用混合版，68 个（16 B 布局，换前 66；DS 86，`I` 不同），没有 scratch。
- 8 卡实测（README 第 4 节生成块的「当前」列，即 mf 复核的中位，对 a8w4_ptpc；对照在 `H` 7168 的 M1–7 也走它的 decode kernel + custom all-reduce，放行见 [README 第 4 节](README.md#4-性能与精度)）：Pro TP8 M1 / 2 / 4 / 8 0.64 / 0.62 / 0.62 / 0.74×、DP8 `M_r` 1 / 2 0.72 / 0.85×；拟合前（冻结的 3 次中位）TP8 M1 / 2 / 4 0.94 / 0.95 / 0.96×、M8 1.16×、DP8 `M_r` 1 1.08×，差在 decode Gate/Up 读权重（3.2 A 折叠）。
- 读奇偶位、错误位与地址的标量读夹在读 LDS 里各 wave partial 的那批读下面，不放在 kernel 开头：放开头会让槽对版的寄存器在部分形状上跨过一个占用档。
- 不会死锁：每个 WG 先发后等、只等各卡同一块的 WG，加上按 XCD 编号派发（2.4）。

</details>

#### B. 路由求和与跨卡求和合一

- **用在哪**：#6（DS / MTP 的 AR，`M ≤ 1024`；Pro `M ≤ 832`）、#7（DP，`M_r` 2–25；Pro 3–9）的 ⑤，标签 `a8w4_moesum_{ar,rs}_lamport`。
- **输入 → 输出**：bf16 `routes`、`loc` `[M, 槽列]` → bf16 `out`（AR 各卡全部 `[M, H]`；DP home 卡自己的 `[M_r, H]`）。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>4 卡（DS / MTP）</td><td>#6（AR <code>M ≤ 1024</code>）、#7（DP <code>M_r</code> 2–25）</td><td>8（wave 上限）</td><td>40–41 → 8</td><td>0</td><td>4 个相邻单元（单元 = 1 个 token × 512 列，按 token、列序编号）</td><td>4</td><td>1 → 8</td><td>1×4</td><td>一个单元</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · DS / MTP（#6、#7） · 主路径</summary><pre>读本单元的奇偶位、错误位、各卡 inbox / landing 地址
| 读 loc 这一行（lane k 读槽 k）→ 等 → 逐槽取行号、发读各槽的 routes 行（全部在途）
→ 等 → 按槽号序 f32 相加 → 舍入 bf16 → 恰为哨兵的半字换成另一个 NaN（发出去的和自己用的是同一份）
owner
  轮询本卡 inbox 里各卡的格（系统级读）到没有哨兵半字（有界等待）
  → 写回哨兵 → [超时] lane 0 置求和错误位
  → W 份按卡号序 f32 相加（本卡那份在寄存器）→ 舍入 bf16（AR 再换掉哨兵半字）→ 写本卡 out
  → [AR] 写穿其余各卡的 landing
非 owner
  写穿 owner 的 inbox 里「本卡」的格
  → [AR] 轮询本卡 landing 到没有哨兵（有界等待）→ 写回哨兵 → 写本卡 out → [超时] 置错误位
  （DP 的非 owner 只发、不收）
→ lane 0 翻转本单元的奇偶位</pre></details></td></tr>
<tr><td>8 卡（Pro）AR / DP</td><td>#6（M23–832）/ #7（<code>M_r</code> 3–9）</td><td>7（SGPR）/ 8（wave 上限）</td><td>63 → 7（SGPR 106 限）/ 62 → 8</td><td>0</td><td>同上</td><td>4</td><td>1 → 7 / 1 → 8</td><td>1×4</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro（#6、#7） · 主路径</summary><pre>读本单元的奇偶位、错误位、各卡 inbox / landing 地址
| 读 loc 这一行（lane k 读槽 k）→ 等 → 逐槽取行号、发读各槽的 routes 行（全部在途）
→ 等 → 按槽号序 f32 相加 → 舍入 bf16 → 恰为哨兵的半字换成另一个 NaN（发出去的和自己用的是同一份）
owner
  轮询本卡 inbox 里各卡的格（系统级读）到没有哨兵半字（有界等待）
  → 写回哨兵 → [超时] lane 0 置求和错误位
  → W 份按卡号序 f32 相加（本卡那份在寄存器）→ 舍入 bf16（AR 再换掉哨兵半字）→ 写本卡 out
  → [AR] 写穿其余各卡的 landing
非 owner
  写穿 owner 的 inbox 里「本卡」的格
  → [AR] 轮询本卡 landing 到没有哨兵（有界等待）→ 写回哨兵 → 写本卡 out → [超时] 置错误位
  （DP 的非 owner 只发、不收）
→ lane 0 翻转本单元的奇偶位</pre></details></td></tr>
</tbody>
</table>

  - grid = ⌈`M·H`/512/4⌉：单元按编号轮流分给各卡当 owner（DP 为 home 卡）；同一份代码按 `W`（2 / 4 / 8）编译。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | DS M8（MI308X，80 个 CU） | 20 | 20 | 8 | 一轮 |
  | DS M1024 | 2560 | 2560 | 8 | 约 4 轮 |
  | Pro TP8 M832（MI300X，304 个 CU） | 2912 | 2912 | 7 | 约 1.4 轮 |

- **数据放置**：bf16 的 `inbox` 与 `landing`，都是两套、数据即旗，每个单元一个奇偶位；不用 LDS、没有 barrier。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；一个 wave 管一个单元：一个 token 的 512 列，每 lane 8 列；owner = 单元号 % `W`，DP 为 token 的 home 卡）：

```text
读本单元的奇偶位、错误位、各卡 inbox / landing 地址
| 读 loc 这一行（lane k 读槽 k）→ 等 → 逐槽取行号、发读各槽的 routes 行（全部在途）
→ 等 → 按槽号序 f32 相加 → 舍入 bf16 → 恰为哨兵的半字换成另一个 NaN（发出去的和自己用的是同一份）
owner
  轮询本卡 inbox 里各卡的格（系统级读）到没有哨兵半字（有界等待）
  → 写回哨兵 → [超时] lane 0 置求和错误位
  → W 份按卡号序 f32 相加（本卡那份在寄存器）→ 舍入 bf16（AR 再换掉哨兵半字）→ 写本卡 out
  → [AR] 写穿其余各卡的 landing
非 owner
  写穿 owner 的 inbox 里「本卡」的格
  → [AR] 轮询本卡 landing 到没有哨兵（有界等待）→ 写回哨兵 → 写本卡 out → [超时] 置错误位
  （DP 的非 owner 只发、不收）
→ lane 0 翻转本单元的奇偶位
```

记号：`→` 必要先后；`|` 穿插；owner = 负责相加的卡（DP 为 home）；写穿 / 系统级读 = 跨卡可见的写与读；哨兵 = 空格的值；`[条件]` = 只在条件成立时做。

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

- **用在哪**：#5（Qwen TP4 M205–384）的 ⑤ 用 `a8w4_ar_flag`；#8（DP stream 档、输出 ≥ 1 MiB；DS DP4 `M_r` 256–864 除外，走 H 切，3.5 E2）的 ⑤ 用 `a8w4_moesum_rs_flag`。
- **输入 → 输出**：#5：Down 已原子加好的本卡 bf16 `out`；#8：bf16 `routes`、`loc` → bf16 `out`（#5 各卡全部行；#8 home 卡自己的 `[M_r, H]`）。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>4 卡：<code>ar_flag</code>（Qwen TP4）/ <code>moesum_rs_flag</code>（DS / MTP）</td><td>#5（M205–384）/ #8（DP <code>M_r</code> 26–384，MTP 到 341）</td><td>7（SGPR）</td><td>54–56 → 8，SGPR 106 再限到 7</td><td>0</td><td>1 个 tile（<code>TT</code> 个 token × <code>H</code> 列，白名单里都是 1 个 token），一次一个</td><td>4</td><td>1 → 7</td><td>1×4</td><td>轮流取这个 tile 的 512 列单元</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Qwen TP4 / DS / MTP（#5、#8） · 主路径</summary><pre>第一遍：tile = 本 WG 号起，每次加 grid 大小
  读本 tile 的 epoch（本次值 = 存的 + 1）
  → 每个单元：
       [#8] 读 loc 这一行 → 等 → 发读各槽 routes 行 → 等 → 按槽号序相加、舍入 bf16
       [#5] 读本卡 out 的这一行
     （一个单元的各行一起在途；单元之间有调度屏障，不交叠）
  owner
    wave 0 轮询本卡旗里各卡的 RS 到本次 epoch（有界等待；超时记中毒）→ b
    → 每个单元：系统级读本卡 inbox 里各卡送来的行（本卡那份在寄存器）→ 按卡号序 f32 相加 → 舍入 bf16 → 写本卡 out
         → [AR] 写穿其余各卡 landing
    → 等写落地 → b → 线程 0 在其余各卡置 AG = epoch（中毒时带中毒位）→ 线程 0 存回 epoch
  非 owner
    写穿 owner 的 inbox → 等写落地 → b → 线程 0 在 owner 置 RS = epoch（epoch 第二遍才存回）
第二遍：同样逐 tile，只做不归本卡的
  读 epoch → wave 0 轮询本卡旗里的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
  → [AR] 先发读 landing 的全部行（系统级）→ 再全部写进 out（DP 只等、不拷）
  → 线程 0 存回 epoch</pre></details></td></tr>
<tr><td>8 卡：<code>moesum_rs_flag</code>（Pro）</td><td>#8（DP <code>M_r</code> 10–352）</td><td>5（寄存器）</td><td>92 → 5</td><td>0</td><td>同上</td><td>4</td><td>1 → 5</td><td>1×4</td><td>同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · Pro（#8） · 主路径</summary><pre>第一遍：tile = 本 WG 号起，每次加 grid 大小
  读本 tile 的 epoch（本次值 = 存的 + 1）
  → 每个单元：
       [#8] 读 loc 这一行 → 等 → 发读各槽 routes 行 → 等 → 按槽号序相加、舍入 bf16
       [#5] 读本卡 out 的这一行
     （一个单元的各行一起在途；单元之间有调度屏障，不交叠）
  owner
    wave 0 轮询本卡旗里各卡的 RS 到本次 epoch（有界等待；超时记中毒）→ b
    → 每个单元：系统级读本卡 inbox 里各卡送来的行（本卡那份在寄存器）→ 按卡号序 f32 相加 → 舍入 bf16 → 写本卡 out
         → [AR] 写穿其余各卡 landing
    → 等写落地 → b → 线程 0 在其余各卡置 AG = epoch（中毒时带中毒位）→ 线程 0 存回 epoch
  非 owner
    写穿 owner 的 inbox → 等写落地 → b → 线程 0 在 owner 置 RS = epoch（epoch 第二遍才存回）
第二遍：同样逐 tile，只做不归本卡的
  读 epoch → wave 0 轮询本卡旗里的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
  → [AR] 先发读 landing 的全部行（系统级）→ 再全部写进 out（DP 只等、不拷）
  → 线程 0 存回 epoch</pre></details></td></tr>
</tbody>
</table>

  - grid = tile 数（DP 按各卡的 `M_r` 行分 tile）：tile 按编号轮流分给各卡当 owner（DP 归 home）；同一份代码按 `W`（2 / 4 / 8）编译。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP4 M256（MI308X，80 个 CU） | 256 | 256 | 7 | 一轮 |
  | DS DP `M_r` 32（4 × 32 个 token） | 128 | 128 | 7 | 一轮 |
  | Pro DP8 `M_r` 256（8 × 256 个 token；MI300X，304 个 CU） | 2048 | 2048 | 5 | 约 1.3 轮 |

  - 各卡把 partial（#8 先按 `loc` 加 `routes`）送到 owner → owner 相加 → 广播（DP 不广播）。
- **数据放置**：不用 LDS；每个 tile 两面 epoch 旗：RS = 某卡的 partial 已进 owner 的 `inbox`，AG = owner 的和已进各卡 `landing`。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；一个 WG 一次一个 tile，4 个 wave 分摊 tile 里「token × 512 列」的单元；owner = tile % `W`，DP 为 home 卡）：

```text
第一遍：tile = 本 WG 号起，每次加 grid 大小
  读本 tile 的 epoch（本次值 = 存的 + 1）
  → 每个单元：
       [#8] 读 loc 这一行 → 等 → 发读各槽 routes 行 → 等 → 按槽号序相加、舍入 bf16
       [#5] 读本卡 out 的这一行
     （一个单元的各行一起在途；单元之间有调度屏障，不交叠）
  owner
    wave 0 轮询本卡旗里各卡的 RS 到本次 epoch（有界等待；超时记中毒）→ b
    → 每个单元：系统级读本卡 inbox 里各卡送来的行（本卡那份在寄存器）→ 按卡号序 f32 相加 → 舍入 bf16 → 写本卡 out
         → [AR] 写穿其余各卡 landing
    → 等写落地 → b → 线程 0 在其余各卡置 AG = epoch（中毒时带中毒位）→ 线程 0 存回 epoch
  非 owner
    写穿 owner 的 inbox → 等写落地 → b → 线程 0 在 owner 置 RS = epoch（epoch 第二遍才存回）
第二遍：同样逐 tile，只做不归本卡的
  读 epoch → wave 0 轮询本卡旗里的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
  → [AR] 先发读 landing 的全部行（系统级）→ 再全部写进 out（DP 只等、不拷）
  → 线程 0 存回 epoch
```

记号：`→` 必要先后；`b` = WG barrier；RS / AG = 两种旗（partial 已送到 owner / 和已写回）；epoch = 本次调用的旗值；「等写落地」= 等本 wave 的读写全部完成；`[条件]` = 只在条件成立时做。

- **关键设计**：Down 后只多一个 kernel，用在 `Down_tp` 摊不开的中间段：Qwen TP4 M256 融进 Down 是 1.05×。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- #8 覆盖 DP stream 档：DS `M_r` 26–255（256–864 走 H 切，3.5 E2；层不建 H 切时到 400，401–704 融进 Down，3.5 D）、MTP 26–341、Pro 10–352。寄存器只要 54–56 个，是 SGPR（106 个）把每 SIMD 限在 7 个 wave。
- tile 大小：`M < 1024` 时 1 个 token 一个，否则约 10 KB bf16 一个（`H` 2560 两个 token、5120 一个）。tile 大则寄存器多、在途的 WG 少；约 10 KB 的 tile 在 DS TP4 比 4 个 token 的快 1.5–1.9%。
- DP 不写 `landing`，AG 照发：告诉送出方「你的 partial 我读完了」，下次调用才能覆盖（2.4）。
- 不会死锁：各卡同号 WG 以相同顺序处理相同的 tile，加上按 XCD 编号派发。
- 为什么 DP 的 stream 档（块 32）不融进 Down：每卡只有 `M_r` 行，X / Y 的开销摊不开（融进 Down 是对照的 1.014–1.059×，`Down → reduce_flag` 是 0.979–0.996×，1.4）；DS DP4 块 64（`M_r` 401–704）融进后快 2–8%（1.4 ⑤；现在只在不建 H 切的层用，其余走 3.5 E2）。

</details>

#### D. 求和藏进 Down 的列块

- **用在哪**：#9–#12（输出大）的 ④ + ⑤，标签 `a8w4_down_stream_bmB_ar`（流式：AR，另有 DS DP4 `M_r` 401–704 的 `a8w4_down_stream_bm64_rs_sh`，只在层不建 H 切（`max_local_tokens` > 33946）或 TUNE 的 `dp_stream_hsplit` 关时；否则走 3.5 E2）、`a8w4_down_prefill_bm64_{ar,rs}`，后接 `a8w4_down_ar_gather`（DP：`a8w4_down_rs_wait`）。
- **输入 → 输出**：同 3.4 C / D 的 Down，加 `loc` → bf16 `out`（AR 各卡全部行；DP home 卡自己的 `[M_r, H]`）；中间产物 `routes`（Qwen 流式没有：C 原子加进 `out`）、`inbox` / `landing`。
- **任务划分**：

<table>
<thead><tr><th>变体</th><th>用在哪</th><th>每 CU 几个 WG（受什么限）</th><th>寄存器 → 每 SIMD 最多几个 wave</th><th>LDS / WG</th><th>WG tile</th><th>wave 数</th><th>wave / SIMD（每个 WG → 满载）</th><th>排布</th><th>每个 wave 管什么</th></tr></thead>
<tbody>
<tr><td>流式：<code>down_stream_bmB_ar</code>（C、X、Y 同一个 kernel，资源同 C）</td><td>#9（Qwen）、#10（DS / MTP / Pro）；#8 的 DS DP4 <code>M_r</code> 401–704，不建 H 切的层（<code>down_stream_bm64_rs_sh</code>：5 个列块、每 tile 4 个 token，owner 是 home 卡）</td><td>1–5，同 3.4 C 的 <code>Down_tp</code> 行（Pro 块 64 为 1，LDS）</td><td>87–341 → 1–5（Pro 250 → 2）</td><td>4.1–39.1 KiB（Pro 32.5 KiB）</td><td>C：一个排序块 × 512 列；X / Y：一次一个单元（1 个 token × 512 列）</td><td>4</td><td>1 → 1–5</td><td>1×4</td><td>C：同 3.4 C；X / Y：一个单元</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · 流式：down_stream_bmB_ar（C、X、Y 同一个 kernel，资源同 C） · 主路径</summary><pre>C（计算）
  3.4 C / D 的计算体（Qwen 流式：原子加进本卡 out；空的排序块不计算，也照样往下走）
  → 等写落地 → b → 线程 0 给列块 q 的完成计数原子加 1（设备级）
X（送出：列块 q 的第 j 个，取 tile j、j + n_X、…；4 个 wave 轮流取单元 = 一个 token 的 512 列）
  wave 0 轮询完成计数：列块 0 与列块 q 都达到每列块的计算 WG 数（系统级读；有界等待）→ b
    （等列块 0：prefill 的列块 0 的 C 收尾时写 loc，3.4 D）
  → 读 tile 0 的 loc（系统级）→ 等 → 逐槽取行号、发读 tile 0 第一步的 routes 行（系统级）
     | 读 tile 1 的 loc | [乘 scale] 读 tile 0 各行的 ms、排序权重
  → 等全部读（进循环时不留在途）
  每个 tile i
    [乘 scale] 行 scale = ms × 路由权重（shared 行为 1，没有路由为 0）
    每一步（Qwen：每个 wave 一个单元；DS / MTP：整个 tile 一步，各 wave 的全部单元）
      等本步的行 → 按槽号序 f32 相加（[乘 scale] 每行先乘行 scale）→ 舍入 bf16
      → 发读下一步的行（本 tile 最后一步：下一 tile 第一步的行 | [乘 scale] 下一 tile 的 ms、权重 | 再下一 tile 的 loc）
      → 写穿 owner 的 inbox
    → [每 G_X 个 tile，及最后一个] 读这批 tile 的 epoch → 等写落地（连带等掉已发的预取读）→ b
       → 线程 t &lt; G_X 在第 t 个 tile 的 owner 置 RS = epoch
  （Qwen 流式：直接读本卡 out 的行当 partial，没有 loc）
Y（相加：列块 q 的第 j 个；只管归本卡的 tile，每 G_Y 个一组，取第 j、j + n_Y、… 组）
  读这组的 epoch（每 lane 一个（tile, 来源卡））
  → wave 0 轮询本卡旗里这组 W·G_Y 个 RS 到本次 epoch（有界等待；超时记中毒）→ b
  → 发读第一个 tile 的 W 份 partial（本卡 inbox，系统级）
  → 每个 tile：等 → 按卡号序 f32 相加 → 舍入 bf16 → [还有下一个] 发读它的 W 份 → 写本卡 out → [AR] 写穿其余各卡 landing
  → 读 epoch → 等写落地 → b → 线程 t &lt; G_Y 在其余各卡置 AG = epoch（中毒时带中毒位）→ 存回 epoch
gather（第二个 kernel：AR 拷，DP 只等）
  WG 0 先把各列块的完成计数清零（系统级写）
  每个 item（列块, tile），跳过归本卡的；item ≥ 2048 个时每 4 个一组，一起等、一起拷
    读 epoch → wave 0 轮询本卡旗里的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
    → [AR] 先发读 landing 的全部行（系统级）→ 再全部写进 out（DP 只等、不拷）
    → 存回 epoch</pre></details></td></tr>
<tr><td>prefill：<code>down_prefill_bm64_{ar,rs}</code>（同上）</td><td>#11、#12</td><td>2–4，同 3.4 D（Pro 2，LDS）</td><td>98–229 → 2–4（Pro 162 / 158 → 3）</td><td>16–24 KiB</td><td>C：一个排序块 × 一个列块；X / Y：同上</td><td>4</td><td>1 → 2–4</td><td>1×4</td><td>C：同 3.4 D；X / Y：同上</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · prefill：down_prefill_bm64_{ar,rs}（同上） · 主路径</summary><pre>C（计算）
  3.4 C / D 的计算体（Qwen 流式：原子加进本卡 out；空的排序块不计算，也照样往下走）
  → 等写落地 → b → 线程 0 给列块 q 的完成计数原子加 1（设备级）
X（送出：列块 q 的第 j 个，取 tile j、j + n_X、…；4 个 wave 轮流取单元 = 一个 token 的 512 列）
  wave 0 轮询完成计数：列块 0 与列块 q 都达到每列块的计算 WG 数（系统级读；有界等待）→ b
    （等列块 0：prefill 的列块 0 的 C 收尾时写 loc，3.4 D）
  → 读 tile 0 的 loc（系统级）→ 等 → 逐槽取行号、发读 tile 0 第一步的 routes 行（系统级）
     | 读 tile 1 的 loc | [乘 scale] 读 tile 0 各行的 ms、排序权重
  → 等全部读（进循环时不留在途）
  每个 tile i
    [乘 scale] 行 scale = ms × 路由权重（shared 行为 1，没有路由为 0）
    每一步（Qwen：每个 wave 一个单元；DS / MTP：整个 tile 一步，各 wave 的全部单元）
      等本步的行 → 按槽号序 f32 相加（[乘 scale] 每行先乘行 scale）→ 舍入 bf16
      → 发读下一步的行（本 tile 最后一步：下一 tile 第一步的行 | [乘 scale] 下一 tile 的 ms、权重 | 再下一 tile 的 loc）
      → 写穿 owner 的 inbox
    → [每 G_X 个 tile，及最后一个] 读这批 tile 的 epoch → 等写落地（连带等掉已发的预取读）→ b
       → 线程 t &lt; G_X 在第 t 个 tile 的 owner 置 RS = epoch
  （Qwen 流式：直接读本卡 out 的行当 partial，没有 loc）
Y（相加：列块 q 的第 j 个；只管归本卡的 tile，每 G_Y 个一组，取第 j、j + n_Y、… 组）
  读这组的 epoch（每 lane 一个（tile, 来源卡））
  → wave 0 轮询本卡旗里这组 W·G_Y 个 RS 到本次 epoch（有界等待；超时记中毒）→ b
  → 发读第一个 tile 的 W 份 partial（本卡 inbox，系统级）
  → 每个 tile：等 → 按卡号序 f32 相加 → 舍入 bf16 → [还有下一个] 发读它的 W 份 → 写本卡 out → [AR] 写穿其余各卡 landing
  → 读 epoch → 等写落地 → b → 线程 t &lt; G_Y 在其余各卡置 AG = epoch（中毒时带中毒位）→ 存回 epoch
gather（第二个 kernel：AR 拷，DP 只等）
  WG 0 先把各列块的完成计数清零（系统级写）
  每个 item（列块, tile），跳过归本卡的；item ≥ 2048 个时每 4 个一组，一起等、一起拷
    读 epoch → wave 0 轮询本卡旗里的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
    → [AR] 先发读 landing 的全部行（系统级）→ 再全部写进 out（DP 只等、不拷）
    → 存回 epoch</pre></details></td></tr>
<tr><td>第二个 kernel：<code>down_ar_gather</code> / <code>down_rs_wait</code></td><td>#9–#12 的末步</td><td>5–8（寄存器）</td><td>7–88 → 5–8（Pro 26–48 / 15 → 8）</td><td>0</td><td>1 个 item（列块，tile），item 共 ≥ 2048 个时 4 个</td><td>4</td><td>1 → 5–8</td><td>1×4</td><td>轮流取 item 里的单元，把 <code>landing</code> 拷进 <code>out</code>（DP 只等、不拷）</td></tr>
<tr><td colspan="10"><details><summary>完整流程 · 第二个 kernel：down_ar_gather / down_rs_wait · 主路径</summary><pre>C（计算）
  3.4 C / D 的计算体（Qwen 流式：原子加进本卡 out；空的排序块不计算，也照样往下走）
  → 等写落地 → b → 线程 0 给列块 q 的完成计数原子加 1（设备级）
X（送出：列块 q 的第 j 个，取 tile j、j + n_X、…；4 个 wave 轮流取单元 = 一个 token 的 512 列）
  wave 0 轮询完成计数：列块 0 与列块 q 都达到每列块的计算 WG 数（系统级读；有界等待）→ b
    （等列块 0：prefill 的列块 0 的 C 收尾时写 loc，3.4 D）
  → 读 tile 0 的 loc（系统级）→ 等 → 逐槽取行号、发读 tile 0 第一步的 routes 行（系统级）
     | 读 tile 1 的 loc | [乘 scale] 读 tile 0 各行的 ms、排序权重
  → 等全部读（进循环时不留在途）
  每个 tile i
    [乘 scale] 行 scale = ms × 路由权重（shared 行为 1，没有路由为 0）
    每一步（Qwen：每个 wave 一个单元；DS / MTP：整个 tile 一步，各 wave 的全部单元）
      等本步的行 → 按槽号序 f32 相加（[乘 scale] 每行先乘行 scale）→ 舍入 bf16
      → 发读下一步的行（本 tile 最后一步：下一 tile 第一步的行 | [乘 scale] 下一 tile 的 ms、权重 | 再下一 tile 的 loc）
      → 写穿 owner 的 inbox
    → [每 G_X 个 tile，及最后一个] 读这批 tile 的 epoch → 等写落地（连带等掉已发的预取读）→ b
       → 线程 t &lt; G_X 在第 t 个 tile 的 owner 置 RS = epoch
  （Qwen 流式：直接读本卡 out 的行当 partial，没有 loc）
Y（相加：列块 q 的第 j 个；只管归本卡的 tile，每 G_Y 个一组，取第 j、j + n_Y、… 组）
  读这组的 epoch（每 lane 一个（tile, 来源卡））
  → wave 0 轮询本卡旗里这组 W·G_Y 个 RS 到本次 epoch（有界等待；超时记中毒）→ b
  → 发读第一个 tile 的 W 份 partial（本卡 inbox，系统级）
  → 每个 tile：等 → 按卡号序 f32 相加 → 舍入 bf16 → [还有下一个] 发读它的 W 份 → 写本卡 out → [AR] 写穿其余各卡 landing
  → 读 epoch → 等写落地 → b → 线程 t &lt; G_Y 在其余各卡置 AG = epoch（中毒时带中毒位）→ 存回 epoch
gather（第二个 kernel：AR 拷，DP 只等）
  WG 0 先把各列块的完成计数清零（系统级写）
  每个 item（列块, tile），跳过归本卡的；item ≥ 2048 个时每 4 个一组，一起等、一起拷
    读 epoch → wave 0 轮询本卡旗里的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
    → [AR] 先发读 landing 的全部行（系统级）→ 再全部写进 out（DP 只等、不拷）
    → 存回 epoch</pre></details></td></tr>
</tbody>
</table>

  - grid = `S`·C 数 + (`S` − 1)·(`n_X` + `n_Y`) + 末块的 (`n_X` + `n_Y`)；gather 的 grid = ⌈item 数 / 每 WG 的 item 数⌉。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Qwen TP2 M512（流式，`BM` 16；MI308X，80 个 CU） | 5 × 832 + 4 × (16 + 8) + (128 + 64) | 4448 | 5 | 约 11 轮 |
  | Qwen TP2 M4096（prefill） | 5 × 1208 + 4 × (32 + 16) + (256 + 128) | 6616 | 3 | 约 28 轮 |
  | 同上的 gather（2560 个 item，每 WG 4 个） | 640 | 640 | 8 | 一轮 |
  | Pro TP8 M1024（流式块 64；MI300X，304 个 CU） | 7 × 952 + 6 × (32 + 16) + (256 + 128) | 7336 | 1 | 约 24 轮 |
  | Pro TP8 M4096（prefill） | 14 × 768 + 13 × (32 + 16) + (256 + 128) | 11760 | 2 | 约 19 轮 |

  - Down 沿 `H` 分 `S` 个列块逐块算；WG 按编号启动，把列块 `q` 的求和 WG（X 送出、Y 相加）插在列块 `q+1` 的计算 WG（C）中间，求和就与下一列块的计算同时进行，只有末块的求和与 gather 露在外面。
  - 列块：512 列的整数倍、≤ 16 块；stream 等宽 5 块（DS 10 块、Pro 7 块）；prefill 末块 512 列，MTP 前宽后窄、Qwen 多为 5 × 512，DS 10 × 512、Pro AR 14 × 512、DP 7 × 1024 等宽。
  - `W` 通用：同一份代码按 `W`（2 / 4 / 8）编译，8 卡的寄存器见[第 4 节](#4-资源与占用一览)。
  - C：同 3.4 C / D。每个列块的 C 数 = 排序块数的上界 ⌊(M·TOPK + min(E, M·TOPK)·(BM − 1)) / BM⌋（每个 expert 最多多出 BM − 1 行填充；`TOPK` 同 1.2，不含 DS / MTP 的 FP8 shared），取整到 XCD 数（4；DS 与 Pro 8）的倍数（按 XCD 分块时取整到整批）；stream 档一个 C 管 512 列，MTP / Pro 的列块是 1024 列，每个排序块 2 个 C（C 数按上式的 2 倍再取整）。Pro AR M ≥ 8192 每列块再接 ⌈M/64⌉ 个 C_s（同样取整到整批，3.4 D Ⓢ），完成计数的目标就是两者之和。
  - X、Y：一个 wave 一次管一个 token 的 512 列。每列块的个数 `n_X` / `n_Y`：stream 16 / 8（Pro 32 / 16）；prefill 的 Qwen TP2、DS AR、DS DP `M_r ≤ 2048`、MTP 与 Pro AR `M ≤ 8192` 32 / 16，Pro AR 更大 M 48 / 24，Qwen TP4、DS DP 更大的 `M_r` 与 Pro DP 64 / 32。末块多得多：stream 128 / 64（Pro 256 / 128），prefill 256 / 128（DS DP `M_r ≤ 2048` 64 / 32）。
  - tile：每 `TT` 个 token 一个（DS / MTP / Pro 的 prefill 4，其余 8），轮流分给各卡当 owner（DP 归 home）；X 每做完 `G_X` 个 tile 置一次 RS，Y 每次等 `G_Y` 个 tile 的 RS（DS / MTP / Pro 的 prefill 8 / 4，其余 4 / 2）。
  - gather：一个 WG（4 个 wave）管 1 个（列块，tile），这样的 item 共 ≥ 2048 个时管 4 个。
- **数据放置**：`routes`、`loc` 在本卡，但 C 与 X 可能在不同 XCD 上，所以也写穿；各卡的 partial 都写进 owner 的 `inbox`；X、Y、gather 不用 LDS。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；四种角色各一张图，epoch 旗分 RS / AG 两面；`n_X`、`n_Y`、`G_X`、`G_Y` 的取值见上面的任务划分；`[乘 scale]` = Qwen 与 DP 的 prefill，行 scale 由 X 在求和时乘）：

```text
C（计算）
  3.4 C / D 的计算体（Qwen 流式：原子加进本卡 out；空的排序块不计算，也照样往下走）
  → 等写落地 → b → 线程 0 给列块 q 的完成计数原子加 1（设备级）
X（送出：列块 q 的第 j 个，取 tile j、j + n_X、…；4 个 wave 轮流取单元 = 一个 token 的 512 列）
  wave 0 轮询完成计数：列块 0 与列块 q 都达到每列块的计算 WG 数（系统级读；有界等待）→ b
    （等列块 0：prefill 的列块 0 的 C 收尾时写 loc，3.4 D）
  → 读 tile 0 的 loc（系统级）→ 等 → 逐槽取行号、发读 tile 0 第一步的 routes 行（系统级）
     | 读 tile 1 的 loc | [乘 scale] 读 tile 0 各行的 ms、排序权重
  → 等全部读（进循环时不留在途）
  每个 tile i
    [乘 scale] 行 scale = ms × 路由权重（shared 行为 1，没有路由为 0）
    每一步（Qwen：每个 wave 一个单元；DS / MTP：整个 tile 一步，各 wave 的全部单元）
      等本步的行 → 按槽号序 f32 相加（[乘 scale] 每行先乘行 scale）→ 舍入 bf16
      → 发读下一步的行（本 tile 最后一步：下一 tile 第一步的行 | [乘 scale] 下一 tile 的 ms、权重 | 再下一 tile 的 loc）
      → 写穿 owner 的 inbox
    → [每 G_X 个 tile，及最后一个] 读这批 tile 的 epoch → 等写落地（连带等掉已发的预取读）→ b
       → 线程 t < G_X 在第 t 个 tile 的 owner 置 RS = epoch
  （Qwen 流式：直接读本卡 out 的行当 partial，没有 loc）
Y（相加：列块 q 的第 j 个；只管归本卡的 tile，每 G_Y 个一组，取第 j、j + n_Y、… 组）
  读这组的 epoch（每 lane 一个（tile, 来源卡））
  → wave 0 轮询本卡旗里这组 W·G_Y 个 RS 到本次 epoch（有界等待；超时记中毒）→ b
  → 发读第一个 tile 的 W 份 partial（本卡 inbox，系统级）
  → 每个 tile：等 → 按卡号序 f32 相加 → 舍入 bf16 → [还有下一个] 发读它的 W 份 → 写本卡 out → [AR] 写穿其余各卡 landing
  → 读 epoch → 等写落地 → b → 线程 t < G_Y 在其余各卡置 AG = epoch（中毒时带中毒位）→ 存回 epoch
gather（第二个 kernel：AR 拷，DP 只等）
  WG 0 先把各列块的完成计数清零（系统级写）
  每个 item（列块, tile），跳过归本卡的；item ≥ 2048 个时每 4 个一组，一起等、一起拷
    读 epoch → wave 0 轮询本卡旗里的 AG 到本次 epoch（读到中毒位就置错误位；有界等待）→ b
    → [AR] 先发读 landing 的全部行（系统级）→ 再全部写进 out（DP 只等、不拷）
    → 存回 epoch
```

记号：C / X / Y = 计算 / 送出 / 相加三种 WG；`→` 必要先后；`|` 穿插；`b` = WG barrier；RS / AG = 两种旗（partial 已送到 owner / 和已写回）；「等写落地」= 等本 wave 的读写全部完成；`[条件]` = 只在条件成立时做。

grid 排列与阶段时间线（`X(q)`、`Y(q)` 插在 `C(q+1)` 的 2/8、6/8 处；DS 与 Pro 的 prefill `M ≤ 8192` 在 4/8 处与末尾）：

```text
grid：C(0) | C(1)前 X(0) C(1)中 Y(0) C(1)后 | … | C(S−1)前 X(S−2) C(S−1)中 Y(S−2) C(S−1)后 | X(S−1) Y(S−1)

计算 WG | C(0) ………… | C(1) ………………… | C(2) ………………… | … | C(S−1) ……… |
求和 WG |              | X(0) ……  Y(0) …… | X(1) ……  Y(1) …… | … | X(S−2) Y(S−2) | X(S−1) Y(S−1)（露在外面）|
第二个 kernel                                                                        | gather：等 AG，拷 landing → out |
```

- **关键设计**：Down 后单独求和时通信露出 12–33%，藏进 Down 后 M ≥ 4096 藏住其中的 28–61%。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **藏通信的收益**：Down 后单独求和时露出的通信占 DS 12–21%、Qwen TP4 22–24%、TP2 23–33%（提交信息）；Qwen TP2 整体是「单卡 Down + `reduce_flag`」的 0.87–0.90×。
- 角色细节：每个列块的 C 数量固定（空的排序块也算一个），所以完成计数满了就是这个列块算完了；prefill 列块 0 的 C 还写 `loc`（多余，3.4 D），所以 X 要等列块 0；Qwen stream 的 C 原子加进 `out`、X 直读 `out`，没有 `routes`；Qwen 与 DP 的 prefill 由 X 边加边乘行 scale；Y 等不齐时 AG 带中毒位（2.4）。MTP DP 与 Qwen TP4 M > 8192 切 4 块（下表）。
- grid 排列：`C(q)` = 列块 `q` 的全部计算 WG，按先后切成前 2/8、中 4/8、后 2/8，取整到 4 的倍数；`X(q)` 插在 `C(q+1)` 的 2/8 处、`Y(q)` 插在 6/8 处（两处在 `TUNE` 里按八分之几给，X 不晚于 Y；DS 与 Pro 的 prefill `M ≤ 8192` 取 4/8 与 8/8，即 Y 排在整个 `C(q+1)` 之后）。时间线里时间向右，`X(q)`、`Y(q)` 与 `C(q+1)` 在同一批 CU 上交错跑。完成计数用设备级原子加、系统级轮询；gather 寄存器 16–88 个。

**X / Y / gather 怎么分活**（源码；C 的个数见本节的任务划分）：
- X：列块 `q` 的第 `j` 个 X（共 `n_X` 个，末块 `n_XT` 个；`n_X`、`n_Y`、`G_X`、`G_Y` 即下表的「每列块 X / Y」「每组 tile X / Y」）取 tile `j`、`j + n_X`、…；一个 tile 有 `TT` × 列块宽 / 512 个单元，4 个 wave 轮流取，一个单元 = 一个 token 的 512 列（每 lane 8 列）；每做完 `G_X` 个 tile，给这批 tile 的 owner 置一次 RS。
- 旗：RS 按（列块，tile，来源卡）各一格，值 = 本次 epoch；AG 按（列块，tile）写到其余各卡，等不齐时带中毒位。
- Y：只管归本卡的 tile（编号 % `W` = 本卡；DP 的 tile 按 home 卡编号），每 `G_Y` 个一组，第 `j` 个 Y 取第 `j`、`j + n_Y`、… 组；一组等这些 tile 的 `W` 份 RS 都到，按卡号序相加，写本卡 `out` 与其余卡 `landing`（DP 不写），再置 AG。
- gather：item =（列块，tile），归本卡的跳过；item 数 ≥ 2048 时每个 WG 管 4 个，否则 1 个；每个 item 等它的 AG，再把 `landing` 的这几行拷进 `out`（DP 只等）。

**各形状的取值**（`TUNE`；「每组 tile」= X 每做完几个 tile 置一次 RS / Y 每次等几个 tile 的 RS）：

| 形状 / 档 | 列块宽度（× 512 列） | 每列块 X / Y | 末块 X / Y | `TT` | 每组 tile X / Y |
|---|---|---|---|---|---|
| Qwen TP2 prefill（#11） | 1 / 1 / 1 / 1 / 1 | 32 / 16 | 256 / 128 | 8 | 4 / 2 |
| Qwen TP4 prefill `M ≤ 8192` | 1 / 1 / 1 / 1 / 1 | 64 / 32 | 256 / 128 | 8 | 4 / 2 |
| Qwen TP4 prefill `M > 8192` | 2 / 1 / 1 / 1 | 64 / 32 | 256 / 128 | 8 | 4 / 2 |
| DS AR / DP prefill（#11、#12）`M ≤ 8192`（DP `M_r` ≤ 2048） | 10 等宽：1 | 32 / 16（插在 4/8、8/8 处） | AR 256 / 128、DP 64 / 32 | 4 | 8 / 4 |
| DS prefill 更大的 M | 10 等宽：1 | AR 32 / 16、DP 64 / 32 | 256 / 128 | 4 | 8 / 4 |
| MTP AR prefill（#11） | 3 / 3 / 2 / 1 / 1 | 32 / 16 | 256 / 128 | 4 | 8 / 4 |
| MTP DP prefill（#12） | 4 / 3 / 2 / 1 | 32 / 16 | 256 / 128 | 4 | 8 / 4 |
| Pro AR prefill（#11）`M ≤ 8192` | 14 等宽：1 | 32 / 16（插在 4/8、8/8 处） | 256 / 128 | 4 | 8 / 4 |
| Pro AR prefill `M > 8192` | 14 等宽：1 | 48 / 24 | 256 / 128 | 4 | 8 / 4 |
| Pro DP prefill（#12） | 7 等宽：2 | 64 / 32（`M ≤ 8192` 插在 4/8、8/8 处） | 256 / 128 | 4 | 8 / 4 |
| stream（Qwen #9；DS / MTP #10） | 等宽：Qwen 5 块 × 1、DS 10 块 × 1、MTP 5 块 × 2 | 16 / 8 | 128 / 64 | 8 | 4 / 2 |
| Pro stream（#10，块 64） | 等宽：7 块 × 2 | 32 / 16 | 256 / 128 | 8 | 4 / 2 |

**列块**：
- 宽度是 512 的整数倍：X / Y 的一个 wave 一次管一个 token 的 512 列；stream 档只能等宽（`H / S` 是 512 的倍数）；prefill 前宽后窄、末块 512 列：只有末块的求和露在外面，窄末块缩短这段尾巴。
- 块数不能多：每多一块，每个 C 多一次序言、每个排序块的激活多取一遍。DS 早先用 10 块，调完调度后首尾开销成了主项，改成 5 块；`H` 2560 等宽只能切 1 或 5 块（提交信息）；DS 只切 2 块慢 16–20%（实现报告）。以上在 MI308X；MI300X（304 个 CU）上 DS 又回到 10 × 512 等宽：AR 是 5 块不等宽的 M4096 / 8192 / 32768 0.939 / 0.942 / 0.928×，DP 是 4 块的 `M_r` 1024 / 4096 / 8192 0.944 / 0.921 / 0.940×（5 块 0.945–0.965×），都在 XCD 8 上测（MI300X 同窗 A/B）；DS 的流式 `Down_tp` 也由 5 × 1024 改 10 × 512：M1024 / 1280 / 2048 1.002 / 0.994 / 0.981×（同窗 ×3）。
- DP 没有 AG、一块的求和更快：用更少更宽的块，4 块比 5 × 1024 快 1%。
- Qwen TP4 `M > 8192` 也用 4 块：每个排序块的激活取 4 遍而不是 5 遍，M32768 0.987×。
- Pro（8 卡，同进程轮换 A/B）：AR prefill 14 × 512 是 7 × 1024 的 M3585 / 8192 / 16384 / 32768 0.972 / 0.953 / 0.931 / 0.912×（M4096 0.99–1.01），不等宽与 X / Y 64 / 32 都更慢；DP 保留 7 块（14 块慢 1.5–3%，少一趟 AG、块宽更划算）；流式块 64 的 X / Y 32 / 16 是 16 / 8 的 M896–1536 0.992–1.000×、M1793–3584 0.976–0.987×。

**X / Y 个数怎么来的**（prefill 档：mf 实验记录；换现在的 C 计算体后重测过，取值不变，提交信息）：
- Qwen TP2：每列块 32 / 16 比 64 / 32 快 1–3%；只把 X 加到 48 或 64，`M ≤ 4096` 慢 0–2%；X 减半普遍更慢。
- Qwen TP4：64 / 32；X 加到 96 或 128 在噪声内或更慢（M4096 慢 1%）。
- DS（MI308X）：64 / 32 慢 1.5–3%；末块改 128 / 64 或 384 / 192 都在噪声内或更慢。
- DS 的 tile 4 个 token、每组 8 / 4 个 tile（每次置旗的 token 数与 8 个 token × 4 相同）：11 点 0.989–0.997×（提交信息）；16 个 token 一个 tile 慢 17–19%。
- stream 档的 16 / 8、128 / 64：依据未记录，没有扫过。
- Pro prefill（8 卡同窗 A/B，3 轮）：TP8 `M ≤ 8192` 受计算限，X / Y 往后放（4/8、8/8）快 0.8–2.8%、加 WG 反而慢 1–11%；更大 M 的 48 / 24 快 1.9–2.4%（56 / 40 都不如 48）；DP8 受求和限（链路只有 14.5 GB/s），64 / 32 快 1.5–6.2%（`M_r` 1024 的 `Down_tp` 1010 → 898 µs），80 / 40 再快不超过 0.6%（噪声内）；单项（只后移或只加 WG）都有一例变慢，合起来 8 例各轮都不慢。
- DS（MI300X，4 卡同窗 A/B，3 轮）：`M ≤ 8192`（DP `M_r` ≤ 2048）X / Y 往后放（4/8、8/8）快 0.2–1.3%，更大 M 往后放慢 0.4–1.1%；DP `M_r` ≥ 4096 的 64 / 32 快 2.4–3.2%，AR 与更小的 `M_r` 用 64 / 32 慢 0.3–6.6%。
- DS DP 的末块（MI300X，4 卡同窗 A/B，两次扫描各 6 对，bench 与背靠背两种口径）：`M_r` ≤ 2048 的 64 / 32 比 256 / 128 快 0.6–1.5%（`M_r` 1024 / 2048；同卡交替复核快 0.4–2.3%）。尾巴里每个求和 WG 都带着 `Down_tp` 的整份资源（223 个寄存器、20 KiB LDS，每 CU 最多 2 个）上 CU 空等（3.5 F），小档的求和活少，64 + 32 个就够；128 / 64、96 / 48、80 / 40 快得更少，56 / 28 到 32 / 16 bench 相当、背靠背略差（32 / 16 只快 0.1–0.3%）。`M_r` ≥ 4096 减到 128 / 64、96 / 48、64 / 32 都在噪声内（0.995–1.006×），48 / 24 起变慢（32 / 16 bench 慢 2.5–2.7%），保留 256 / 128。只改 WG 个数，输出逐位不变（各 token 按槽号序、各卡按卡号序相加，与 WG 数无关）。

**插入位置**：
- 硬约束（不死锁）是 `X(q)` 排在它要等的 `C(0)`、`C(q)` 之后，`Y(q)` 在每张卡的 grid 里都排在 `X(q)` 之后（X 的插入点不晚于 Y 的）；WG 按编号启动，被等的 WG 编号更小、已经启动，它们自己也只等编号更小的，所以每个等待都会结束。
- X 若排到它要等的 C 之前：先上 CU 空转占位，这样的 X 占满所有位置时，那些 C 再也上不来，只能等到有界等待超时（输出作废、置错误位）。
- 约束之内是取舍：插得越早，X / Y 越可能在数据到之前就上 CU 空转、占着计算 WG 的位置；插得越晚，求和开始得越晚，与下一列块计算重叠的时间越短。早期配置的线程跟踪：`X(q)` 要等派发走到 `C(q+1)` 的插入点才上 CU，`C(q)` 结束后 110–170 µs 才开始；`Y(q)` 在 `X(q)` 结束后约 170 µs 才开始，链路约 45% 的时间空着（mf 实验记录）。
- 扫过的位置（prefill 档，mf 实验记录）：Y 放在 `C(q+1)` 末尾（8/8）比 6/8 慢 0.5–2%（Qwen TP4 M8192–32768）；X 放到最前（0/8）没有稳定收益；X、Y 都往后挪（4/8、8/8）DS 在 MI308X 上慢 0.5–1.4%（MI300X 上 `M ≤ 8192` 反快，见上）；另一轮重调：X、Y 提前或推后都在噪声内。
- 结论：参数空间基本平，2/8、6/8 是扫过后留下的默认值；早期提交里的「1/4、3/4」就是这同一组值。stream 档沿用同一组位置，没有单独扫过。

**藏通信的代价**：每个列块重新取一遍激活（M32768 计算多 28–37%），本卡的路由求和与 Down 抢带宽（提交信息）。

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

**分段 + SDMA（不用）**：Qwen TP2 `M ≥ 8192` 可把 token 切两段，由拷贝引擎（SDMA）把前段的 partial 推给对卡、藏在后段计算下，耗时是不分段的 0.90–0.96×（M8192–32768，逐位相同；其余形状与更小的 M 每段重读一遍权重，得不偿失）。它要自建用户态 SDMA 队列、保序排序与分段 kernel，约 1,300 行，为省代码不用。

**试过不行的**（实现报告与 mf 实验记录）：
- X、Y 合并（X 送完接着做 owner 求和与 AG，只等同号 WG、不死锁）：逐位正确，但慢 3–6%。
- X 置 RS 前不等预取读：「等写落地」连带等掉已发的预取读是有意的。访存计数读写共用、按发出顺序完成，要不等预取只能让 partial 写先于预取发出；预取本来在置旗后立刻被用，改序后每个 tile 等预取反而要连带等上一 tile 的远端 partial 写。实测整体慢 0.46%（37 个走 `Down_tp` 的 case 没有一例变快）。
- 求和放在旁路流上常驻：本机普通优先级的旁路流与主流串行执行，消费者先提交会一直等到超时。
- gather 并进 Down、输出放进对称堆、更细的统一列块、末块再对半、小 M 强制走 prefill、按 token 段排序：都没有收益（只记了结论）；XCD 重映射 ≤ 1%。
- 没做：C 常驻 + 跨排序块预取（换现在的计算体之前的估算：Qwen TP4 已用满 128 个寄存器与 16 KiB LDS、每 CU 4 个 WG，预取要多 12 个寄存器或 12 KiB LDS，会掉到每 CU 3 个 WG；提交信息）。

</details>

#### E. H 切的全收集与推送

- **用在哪**：#12 的 DS DP4 prefill 档 `M_r` ≥ 1409（TUNE 的 `dp_hsplit`；1408 及以下仍走 D 的 `Down_tp`，界按均匀与 Zipf 0.7 两种路由的最坏损失相近定，实测见 1.4），
  替换 `Down_tp` + `down_rs_wait`；标签见 README 3.1 的 #12 行与用例 PATHS 的 `ds_dp4` 1409 起各行（基本功能取 1409 与 4097）。
- **输入 → 输出**：各卡的 FP8 `mid` 与组 scale（本卡 `I` 切片；Gate/Up 收尾按 1×128 组量化，默认由 [3.2 E](#e-prefill-大行-tile-版h-切) 的
  大行 tile 版写，`HSPLIT_GU_LM` 关时 [3.2 D](#d-prefill-持久化乒乓版) Ⓖ；层的 `HSPLIT_G128` 关掉时是行 scale 版的按块量化 Ⓠ）→ 每卡收齐四张卡的 `mid`
  （落地槽，按排序行；排序是确定性的，各卡排序行号相同，[3.1 B](#b-排序与量化)）→ 本卡 `H` 四分之一列的全部路由（[3.4 E](#e-prefill-h-切)）
  → 按 token 加 → 推给 token 的 home 卡 → home 加 shared 写 `out`。卡 q 推来的块就是 home 卡 token 在卡 q 那 `H`/4 列的最终和：Y 把它写进 `out[t, q·H/4 …]`（拼列，不是跨卡相加），每列再 f32 加 home 卡本地算的 shared、舍入一次；本卡列由 Y 自己按 token 加本卡的路由行（+ shared）。
- **任务划分**（按角色，一行一个 kernel；各变体的完整流程在主路径图下面的表里）：

  | 变体 | 用在哪 | 每 CU 几个 WG（受什么限） | 寄存器 → 每 SIMD 最多几个 wave | LDS / WG | WG tile | wave 数 | wave / SIMD（每个 WG → 满载） | 排布 | 每个 wave 管什么 |
  |---|---|---|---|---|---|---|---|---|---|
  | x 定序 `xag_order` | 本卡行量化之后 | 全卡 1 个 WG | 47 → 8 | 2.1 KiB | 本卡全部 token | 16 | 4 | 不按输出切 | 每线程每轮 4 个 token，按 wave 分段 |
  | x 全收集发包 `xag_send`（`HSPLIT_XAG` 1：另有等 x `xag_wait`，1 个 wave、5 个寄存器） | 定序、按序排好之后 | 全卡 1 个 WG | 30 → 8（`Down_tp` 档自己推进 epoch 的版本 32） | 0 | 3 条 SDMA 队列 × 本卡行的各段（768 行一段） | 4 | 1 | 不按输出切 | wave k（k < 3）给到 rank+1+k 号卡的队列写包 |
  | 全收集发包 `midag_send` | Gate/Up 之前 | 全卡 1 个 WG | 44 → 8 | 0 | 3 条 SDMA 队列（各到一张对端卡）× 全部段 | 4 | 1 | 不按输出切 | wave k（k < 3）给到 rank+1+k 号卡的队列写包 |
  | Gate/Up `gateup_lm128_g128` | 同 3.2 E（`HSPLIT_GU_LM` 关：3.2 D Ⓖ `gateup_prefill_bm64_bn128_tk128_q`，`HSPLIT_G128` 也关：Ⓠ） | 1，常驻（寄存器） | 253 → 2（Ⓖ / Ⓠ 219 / 235） | 40.1 KiB（Ⓖ / Ⓠ 41 / 32） | 同 3.2 E | 8 | 2 → 2 | 同 3.2 E | 同 3.2 E |
  | Down C `down_lm{128,256}_h_cXY` | 每个列组一次 | 1，常驻（LDS） | 195 / 256 → 2（1×128；行 scale 181 / 250） | 64 / 48 KiB（行 scale 64 / 64） | 见 3.4 E | 8 | 2 → 2 | 2×4 | 见 3.4 E |
  | 求和 X `route_sum_h_wt_rs_cX` | 每个列组一个，紧跟它的 C；只算对端卡的 token | 8（wave 上限） | 63 → 8 | 0 | 256 段（一段 = 一个 token 的 8 列）一轮，跨步取 | 4 | 1 → 8 | 不按输出切（段号跨步） | 每 lane 一段，跨步循环 |
  | 推送 `hsplit_push[_gN]` | 每个列组一个，紧跟它的 X | 全卡 1 个 WG | 14 → 8 | 0 | 3 条队列 × 本组列的 3 个 home 块 | 4 | 1 | 不按输出切 | wave k 给第 k 条队列写包 |
  | 相加 Y `hsplit_y` | 最后一次推送之后，一次 | 7（寄存器） | 72 → 7 | 0 | 先本卡 token 的本卡列（同 X 的路由和 + shared），再逐列组：本卡 token 的一段 8 列 × 3 个对端 | 4 | 1 → 7 | — | 每 lane 一段，跨步循环；每组前 wave 0 等旗、整 WG barrier |

  - grid = 发包、推送各 1 个 WG；X、Y 各 1216 个 WG（每 CU 4 个，与 `M` 无关，按 8 列一段跨步循环）；C 见 3.4 E。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | `M_r` 8192 的 X，列组 0（1024 列） | 1216 | 1216 | 4 | 一轮；每个线程约 10 段（3 张对端卡的 24576 个 token × 128 段） |
  | `M_r` 8192 的 Y | 1216 | 1216 | 4 | 一轮；每个线程约 4.2 段本卡和（8192 个 token × 160 段）+ 10 段列组 0（3 个对端 × 8192 × 128）+ 2.5 段列组 1 |

  - 段 = 64 个排序块（约 2.4 MB）：SDMA 的拷贝单位，也是 Gate/Up 计数、Down 等旗的单位。

  | 例子 | 段数 | 每链收的 mid | 每链推的 token 和 | 列组 |
  |---|---|---|---|---|
  | `M_r` 8192 | 51（3250 个排序块） | 约 123 MB（3 个对端各一份） | 21 MB（8192 个 token × 1280 列 × 2 B） | 2：列块 0–3 / 4 |
  | `M_r` 4096 | 27（1719 个排序块） | 约 65 MB | 10.5 MB | 2：列块 0–3 / 4 |

- **数据放置**：落地槽、段计数与旗、推送落地块都在层的 hipIpc 对称工作区（uncached），各卡可直接寻址；落地槽每卡一个槽，按 64 个排序行
  一块（块内 64 行 FP8 后接 [5 组][64 行] 的 f32 组 scale，平均每行 596 B），一段是连续字节、一次 SDMA 拷贝；SDMA 队列每个对端一条，
  包由 kernel 写进环、敲门铃，引擎按序执行（POLL 在内存里轮询某个字到期望值、COPY 拷贝、FENCE 写旗），全程不经主机；
  X 的结果先写进本卡常驻的 stage（写穿），推送从它拷走。shared 与 C 共用一块 `routes`：bf16 `[rows + M_r, H]`（rows = 排序行数），C 的输出只用它开头的 rows·`H`/4 个元素、看成 `[rows, H/4]`；侧流的 shared Down GEMM 写 `routes[rows : rows + M_r]`（`[M_r, H]`，整 `H` 宽、按本卡 token），Y 把这一段当 shared，按 token t、列 q·`H`/4 + c 读；`loc` 的末列由侧流的中间步写，X 不读。落地槽与段计数在层第一次走 H 切的批次才建（之前 `Down_tp` 档走
  SDMA x 的批次只建队列与旗区，表里先记 0、建时原地补上），推送落地块与 x 定序区也是第一次用到时建（不能在 CUDA graph 捕获里建，[2.4](#24-跨卡同步) 的共享缓冲表）。
- **流水线**（主流按序发 kernel；SDMA 与主流并行）。默认路径逐行展开的完整流程在图下表的前两行：`M_r` ≥ 4097 = 主路径 + Ⓛ，1409–4096 = 主路径 + Ⓐ + Ⓛ；下图画的主路径，Gate/Up 是层的 `HSPLIT_GU_LM` 关时用的持久化版（3.2 D 的 Ⓖ），只作改动包的底稿。Ⓛ 与图的差别：Gate/Up 换 3.2 E 的大行 tile 版（项按排序顺序，取项后先等它的 expert 的 x 行），每项给它覆盖的每块所在段计数 +1，全收集 POLL 5 × 段内块数（图里 9 ×）；`M_r` ≤ 4096 再加 Ⓐ（Down 每项 128 行）：

```text
常量：M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）；本卡 1280 列 = 5 个列块，分 2 个列组（列块 0–3、4）
主流
  本卡行量化 → x 定序：本卡 token 按最小 routed expert 号（稳定）排序 → 各卡的行表（token → 入口 inbox 的行）与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行 → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端入口 inbox 本卡的槽，FENCE 对端 x 旗 = (epoch, 已到行数)]…
  → 入口（3.1 A，只推 scale 与路由）→ 确定性排序（两次 launch：各排序 WG 数自己段的路由 → 排序取这些计数；各卡排序行号相同）
  → 全收集发包：epoch + 1、清零段计数与块计数；3 条队列各写：每段 [POLL 段计数 = 9 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = epoch]，
     末尾 FENCE 对端 done 旗
  → Gate/Up（3.2 D Ⓖ）：每项收尾按（行，128 列）组量化，FP8 与组 scale 写进本卡槽的这一块，下一项给段计数加 1（SDMA 按段边算边发）
  → 切行 tile（设备上）→ 记事件（放行侧流的 shared Down GEMM，3.6 B）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down C（3.4 E，BM 256）：每项读行之前等它各行所在段在各对端的旗（有上限）
    → X：对端卡每个 token 的 6 条路由行 × 路由权重（C 已乘组 scale），按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块
       （本卡 token 留给 Y）
    → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = epoch]
  → 等侧流（本地 shared，3.6 B）→ Y（一次 launch）：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再逐列组 g = 0 … 1：每个 WG 的 wave 0
     等 3 张对端卡的推送旗 g（有上限，超时置入口错误位），整个 WG 再写 out[本卡 token, 本组列] = 对端推来的和 + shared
SDMA（3 条队列，各到一张对端卡；队列内按序）
  x 的各段 → 全收集的各段（POLL 到齐才拷）→ done 旗 → 推送 0 → 推送 1
```

记号：`→` 同一条流（或队列）上的先后；POLL / COPY / FENCE = SDMA 包：轮询到期望值 / 拷贝 / 写旗；段 = 64 个排序块；
列组 = 一次 Down launch 管的列块；home = token 所在的卡；epoch = 本次调用的旗值。

<table>
<thead><tr><th>变体</th><th>用在哪</th></tr></thead>
<tbody>
<tr><td>BM 256 · 1×128 · 大行 tile Gate/Up（默认）</td><td><code>M_r</code> ≥ 4097</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS DP4（#12，M_r ≥ 4097） · 主路径 + Ⓛ 大行 tile Gate/Up</summary><pre>常量：M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）；本卡 1280 列 = 5 个列块，分 2 个列组（列块 0–3、4）
主流
  本卡行量化 → x 定序：本卡 token 按最小 routed expert 号（稳定）排序 → 各卡的行表（token → 入口 inbox 的行）与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行 → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端入口 inbox 本卡的槽，FENCE 对端 x 旗 = (epoch, 已到行数)]…
  → 入口（3.1 A，只推 scale 与路由）→ 确定性排序（两次 launch：各排序 WG 数自己段的路由 → 排序取这些计数；各卡排序行号相同）
  → 全收集发包：epoch + 1、清零段计数与块计数；3 条队列各写：每段 [POLL 段计数 = 5 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = epoch]， ◀Ⓛ
     末尾 FENCE 对端 done 旗
  → Gate/Up（3.2 E）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗，有上限），x 行按行表读；收尾按（行，128 列）组量化写进本卡槽的块，项写完后给它覆盖的每块所在段计数加 1（SDMA 按段边算边发） ◀Ⓛ
  → 切行 tile（设备上）→ 记事件（放行侧流的 shared Down GEMM，3.6 B）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down C（3.4 E，BM 256）：每项读行之前等它各行所在段在各对端的旗（有上限）
    → X：对端卡每个 token 的 6 条路由行 × 路由权重（C 已乘组 scale），按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块
       （本卡 token 留给 Y）
    → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = epoch]
  → 等侧流（本地 shared，3.6 B）→ Y（一次 launch）：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再逐列组 g = 0 … 1：每个 WG 的 wave 0
     等 3 张对端卡的推送旗 g（有上限，超时置入口错误位），整个 WG 再写 out[本卡 token, 本组列] = 对端推来的和 + shared
SDMA（3 条队列，各到一张对端卡；队列内按序）
  x 的各段 → 全收集的各段（POLL 到齐才拷）→ done 旗 → 推送 0 → 推送 1</pre></details></td></tr>
<tr><td>BM 128 · 1×128 · 大行 tile Gate/Up（默认）</td><td><code>M_r</code> 1409–4096</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS DP4（#12，M_r 1409–4096） · 主路径 + Ⓐ BM 128 + Ⓛ 大行 tile Gate/Up</summary><pre>常量：M_r = 4096（全部 16384 个 token，约 1720 个排序块 = 27 段，每段 64 块）；本卡 1280 列 = 5 个列块，分 2 个列组（列块 0–3、4） ◀Ⓐ
主流
  本卡行量化 → x 定序：本卡 token 按最小 routed expert 号（稳定）排序 → 各卡的行表（token → 入口 inbox 的行）与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行 → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端入口 inbox 本卡的槽，FENCE 对端 x 旗 = (epoch, 已到行数)]…
  → 入口（3.1 A，只推 scale 与路由）→ 确定性排序（两次 launch：各排序 WG 数自己段的路由 → 排序取这些计数；各卡排序行号相同）
  → 全收集发包：epoch + 1、清零段计数与块计数；3 条队列各写：每段 [POLL 段计数 = 5 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = epoch]， ◀Ⓛ
     末尾 FENCE 对端 done 旗
  → Gate/Up（3.2 E）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗，有上限），x 行按行表读；收尾按（行，128 列）组量化写进本卡槽的块，项写完后给它覆盖的每块所在段计数加 1（SDMA 按段边算边发） ◀Ⓛ
  → 切行 tile（设备上）→ 记事件（放行侧流的 shared Down GEMM，3.6 B）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down C（3.4 E，BM 128）：每项读行之前等它各行所在段在各对端的旗（有上限） ◀Ⓐ
    → X：对端卡每个 token 的 6 条路由行 × 路由权重（C 已乘组 scale），按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块
       （本卡 token 留给 Y）
    → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = epoch]
  → 等侧流（本地 shared，3.6 B）→ Y（一次 launch）：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再逐列组 g = 0 … 1：每个 WG 的 wave 0
     等 3 张对端卡的推送旗 g（有上限，超时置入口错误位），整个 WG 再写 out[本卡 token, 本组列] = 对端推来的和 + shared
SDMA（3 条队列，各到一张对端卡；队列内按序）
  x 的各段 → 全收集的各段（POLL 到齐才拷）→ done 旗 → 推送 0 → 推送 1</pre></details></td></tr>
<tr><td>BM 256 · 1×128 · 持久化 Gate/Up（M6）</td><td><code>M_r</code> ≥ 4097，层的 <code>HSPLIT_GU_LM</code> 关时</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS DP4（#12，M_r ≥ 4097，持久化 Gate/Up） · 主路径</summary><pre>常量：M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）；本卡 1280 列 = 5 个列块，分 2 个列组（列块 0–3、4）
主流
  本卡行量化 → x 定序：本卡 token 按最小 routed expert 号（稳定）排序 → 各卡的行表（token → 入口 inbox 的行）与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行 → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端入口 inbox 本卡的槽，FENCE 对端 x 旗 = (epoch, 已到行数)]…
  → 入口（3.1 A，只推 scale 与路由）→ 确定性排序（两次 launch：各排序 WG 数自己段的路由 → 排序取这些计数；各卡排序行号相同）
  → 全收集发包：epoch + 1、清零段计数与块计数；3 条队列各写：每段 [POLL 段计数 = 9 × 段内块数 → COPY 本卡槽这段的块到对端槽 → FENCE 对端段旗 = epoch]，
     末尾 FENCE 对端 done 旗
  → Gate/Up（3.2 D Ⓖ）：每项收尾按（行，128 列）组量化，FP8 与组 scale 写进本卡槽的这一块，下一项给段计数加 1（SDMA 按段边算边发）
  → 切行 tile（设备上）→ 记事件（放行侧流的 shared Down GEMM，3.6 B）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down C（3.4 E，BM 256）：每项读行之前等它各行所在段在各对端的旗（有上限）
    → X：对端卡每个 token 的 6 条路由行 × 路由权重（C 已乘组 scale），按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块
       （本卡 token 留给 Y）
    → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = epoch]
  → 等侧流（本地 shared，3.6 B）→ Y（一次 launch）：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再逐列组 g = 0 … 1：每个 WG 的 wave 0
     等 3 张对端卡的推送旗 g（有上限，超时置入口错误位），整个 WG 再写 out[本卡 token, 本组列] = 对端推来的和 + shared
SDMA（3 条队列，各到一张对端卡；队列内按序）
  x 的各段 → 全收集的各段（POLL 到齐才拷）→ done 旗 → 推送 0 → 推送 1</pre></details></td></tr>
<tr><td>BM 256 · Ⓠ 行 scale（回退）</td><td><code>M_r</code> ≥ 4097，层的 <code>HSPLIT_G128</code> 关时</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS DP4（#12，M_r ≥ 4097，Ⓠ） · 主路径 + Ⓠ 行 scale</summary><pre>常量：M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）；本卡 1280 列 = 5 个列块，分 2 个列组（列块 0–3、4）
主流
  本卡行量化 → x 定序：本卡 token 按最小 routed expert 号（稳定）排序 → 各卡的行表（token → 入口 inbox 的行）与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行 → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端入口 inbox 本卡的槽，FENCE 对端 x 旗 = (epoch, 已到行数)]…
  → 入口（3.1 A，只推 scale 与路由）→ 确定性排序（两次 launch：各排序 WG 数自己段的路由 → 排序取这些计数；各卡排序行号相同）
  → 全收集发包：epoch + 1、清零段计数与块计数；3 条队列各写：每段 [POLL 段计数 = 4 × 段内块数 → COPY 本卡槽这段的行到对端槽 → FENCE 对端段旗 = epoch]， ◀Ⓠ
     末尾 FENCE 对端 done 旗
  → Gate/Up（3.2 D Ⓠ）：每块 9 个项计齐后，固定的组量化这块进本卡槽、给段计数加 4（SDMA 按段边算边发） ◀Ⓠ
  → 切行 tile（设备上）→ 记事件（放行侧流的 shared Down GEMM，3.6 B）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down C（3.4 E，BM 256）：每项读行之前等它各行所在段在各对端的旗（有上限）
    → X：对端卡每个 token 的 6 条路由行 × 该行末片 scale × 路由权重，按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块 ◀Ⓠ
       （本卡 token 留给 Y）
    → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = epoch]
  → 等侧流（本地 shared，3.6 B）→ Y（一次 launch）：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再逐列组 g = 0 … 1：每个 WG 的 wave 0
     等 3 张对端卡的推送旗 g（有上限，超时置入口错误位），整个 WG 再写 out[本卡 token, 本组列] = 对端推来的和 + shared
SDMA（3 条队列，各到一张对端卡；队列内按序）
  x 的各段 → 全收集的各段（POLL 到齐才拷）→ done 旗 → 推送 0 → 推送 1</pre></details></td></tr>
<tr><td>BM 128 · Ⓠ 行 scale（回退）</td><td><code>M_r</code> 1409–4096，<code>HSPLIT_G128</code> 关时</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS DP4（#12，M_r 1409–4096，Ⓠ） · 主路径 + Ⓐ BM 128 + Ⓠ 行 scale</summary><pre>常量：M_r = 4096（全部 16384 个 token，约 1720 个排序块 = 27 段，每段 64 块）；本卡 1280 列 = 5 个列块，分 2 个列组（列块 0–3、4） ◀Ⓐ
主流
  本卡行量化 → x 定序：本卡 token 按最小 routed expert 号（稳定）排序 → 各卡的行表（token → 入口 inbox 的行）与需求表（[来源卡][e] = 最小号 ≤ e 的行数）
  → 按序排好本卡行 → x 全收集发包：3 条队列各写 [COPY 768 行 → 对端入口 inbox 本卡的槽，FENCE 对端 x 旗 = (epoch, 已到行数)]…
  → 入口（3.1 A，只推 scale 与路由）→ 确定性排序（两次 launch：各排序 WG 数自己段的路由 → 排序取这些计数；各卡排序行号相同）
  → 全收集发包：epoch + 1、清零段计数与块计数；3 条队列各写：每段 [POLL 段计数 = 4 × 段内块数 → COPY 本卡槽这段的行到对端槽 → FENCE 对端段旗 = epoch]， ◀Ⓠ
     末尾 FENCE 对端 done 旗
  → Gate/Up（3.2 D Ⓠ）：每块 9 个项计齐后，固定的组量化这块进本卡槽、给段计数加 4（SDMA 按段边算边发） ◀Ⓠ
  → 切行 tile（设备上）→ 记事件（放行侧流的 shared Down GEMM，3.6 B）
  for 列组 g = 0 … 1（列块 0–3 / 4）
    Down C（3.4 E，BM 128）：每项读行之前等它各行所在段在各对端的旗（有上限） ◀Ⓐ
    → X：对端卡每个 token 的 6 条路由行 × 该行末片 scale × 路由权重，按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块 ◀Ⓠ
       （本卡 token 留给 Y）
    → 推送 g：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 g = epoch]
  → 等侧流（本地 shared，3.6 B）→ Y（一次 launch）：本卡 token 的本卡列 = 同 X 的路由和 + shared → out；再逐列组 g = 0 … 1：每个 WG 的 wave 0
     等 3 张对端卡的推送旗 g（有上限，超时置入口错误位），整个 WG 再写 out[本卡 token, 本组列] = 对端推来的和 + shared
SDMA（3 条队列，各到一张对端卡；队列内按序）
  x 的各段 → 全收集的各段（POLL 到齐才拷）→ done 旗 → 推送 0 → 推送 1</pre></details></td></tr>
</tbody>
</table>

<details><summary>Ⓐ BM 128 · DS DP4 的 M_r 1409–4096：Down 每项 128 行（每个 expert 只有 1–5 个排序块，BM 256 一半是空包，3.4 E 的 P 按批）</summary>

```diff
~ 「M_r = 8192（全部 32768 个 token，约 3250 个排序块 = 51 段，每段 64 块）」→「M_r = 4096（全部 16384 个 token，约 1720 个排序块 = 27 段，每段 64 块）」
~ 「Down C（3.4 E，BM 256）」→「Down C（3.4 E，BM 128）」
```

</details>

<details><summary>Ⓛ 大行 tile Gate/Up · M7 起默认（层的 <code>HSPLIT_GU_LM</code>，要 1×128）：Gate/Up 换 3.2 E（同 expert 两块一 tile × 一个 128 列组一项，项按排序顺序），落地槽与 3.2 D Ⓖ 逐字节相同；每项给它覆盖的每块所在段计数 +1（每块 5 次）</summary>

```diff
~ 「POLL 段计数 = 9 × 段内块数」→「POLL 段计数 = 5 × 段内块数」
  …
-   → Gate/Up（3.2 D Ⓖ）：每项收尾按（行，128 列）组量化，FP8 与组 scale 写进本卡槽的这一块，下一项给段计数加 1（SDMA 按段边算边发）
+   → Gate/Up（3.2 E）：项按排序顺序，取项后先等它的 expert 在各对端的需求行数（x 旗，有上限），x 行按行表读；收尾按（行，128 列）组量化写进本卡槽的块，项写完后给它覆盖的每块所在段计数加 1（SDMA 按段边算边发）
```

</details>

<details><summary>Ⓠ 行 scale · 层的 <code>HSPLIT_G128</code> 关时的回退：Gate/Up 是 3.2 D 的 Ⓠ（每块 9 个项计齐后由固定的组按行量化整块，段计数每块加 4）；落地槽按行（每行 576 B FP8 + 这一片的 f32 scale，共 592 B）；Down 是 3.4 E 的行 scale 版，X 再乘该行末片的 scale（route_sum 的 rscale）</summary>

```diff
~ 「POLL 段计数 = 9 × 段内块数」→「POLL 段计数 = 4 × 段内块数」
~ 「COPY 本卡槽这段的块到对端槽」→「COPY 本卡槽这段的行到对端槽」
~ 「6 条路由行 × 路由权重（C 已乘组 scale）」→「6 条路由行 × 该行末片 scale × 路由权重」
  …
-   → Gate/Up（3.2 D Ⓖ）：每项收尾按（行，128 列）组量化，FP8 与组 scale 写进本卡槽的这一块，下一项给段计数加 1（SDMA 按段边算边发）
+   → Gate/Up（3.2 D Ⓠ）：每块 9 个项计齐后，固定的组量化这块进本卡槽、给段计数加 4（SDMA 按段边算边发）
```

</details>

- **整层时间线**（新机器；`M_r` 8192 与 2048 各连续调 24 次、去掉前 2 次；每格是卡 1 的中位「起 → 止」，µs，0 点 = 该次调用最早一卡的第一个 op，起与长分别取中位、相邻两段可差几 µs；测的是现行的 kernel 与发射顺序；整次（最早开始 → 最晚结束）的中位：8192 背靠背 5511、bench 5959，2048 背靠背 2013）：

  | 段 | 主流 kernel（`last_path` 标签） | 8192 背靠背 | 8192 bench | 2048 背靠背 | 同时在跑的（8192 背靠背的数） |
  |---|---|---|---|---|---|
  | 入口与排序 | `a8w4_row_quant_fp8` → `a8w4_xag_order` →（按序排好本卡行）→ `a8w4_xag_send` → `a8w4_quant_ag_pq_head` → `a8w4_stream_sort_det_count` → `a8w4_stream_sort_det` → `a8w4_midag_send` | 1 → 459 | 0 → 667 | 0 → 148 | 侧流：loc 末列置 −1（57 → 64）、shared Gate/Up GEMM（63 → 493）；SDMA：x 全收集（`xag_send` 153 → 163 发包之后，起止看不到） |
  | Gate/Up | `a8w4_gateup_lm128_g128` | 460 → 3234 | 666 → 3734 | 149 → 1177 | 侧流：shared 中间步（495 → 3252：被常驻的 Gate/Up 饿到它结束）；SDMA：mid 全收集（按段边算边拷，起止看不到） |
  | 切行 tile | `a8w4_lm_tiles` | 3229 → 3246 | 3724 → 3740 | 1169 → 1176 | 记事件，放行侧流的 shared Down GEMM |
  | C0（列块 0–3） | `a8w4_down_lm256_h_c04`（2048：`lm128`） | 3257 → 4603 | 3746 → 4936 | 1183 → 1655 | 侧流：shared Down GEMM（3263 → 4886） |
  | X0 | `a8w4_route_sum_h_wt_rs_c0` | 4594 → 4773 | 4963 → 5133 | 1669 → 1722 | 侧流：同上 |
  | push0 | `a8w4_hsplit_push` | 4774 → 4782 | 5152 → 5161 | 1727 → 1733 | — |
  | C1（列块 4） | `a8w4_down_lm256_h_c41`（2048：`lm128`） | 4782 → 5155 | 5163 → 5569 | 1733 → 1811 | SDMA：推送 0（起止看不到）；侧流 GEMM 到 4886 |
  | X1 | `a8w4_route_sum_h_wt_rs_c1024` | 5158 → 5194 | 5607 → 5637 | 1809 → 1820 | SDMA：推送 0 |
  | push1 | `a8w4_hsplit_push_g1` | 5193 → 5199 | 5637 → 5643 | 1821 → 1826 | — |
  | Y | 等侧流（`shared_join`）→ `a8w4_hsplit_y` | 5207 → 5494 | 5652 → 5911 | 1833 → 2022 | SDMA：推送 1；Y 逐组等 3 张对端的推送旗 |

  - 读法：x 全收集的包在 `xag_send` 发出，拷贝与入口、排序同时进行；Gate/Up 在排序之后起步，每项只等它要的 x 行。推送 0 在主流上只占约 8 µs，拷贝压在 C1 + X1 下。
  - Y 的时长四卡不等（8192 背靠背 118 / 287 / 307 / 263 µs，bench 235 / 259 / 112 / 144，2048 背靠背 114 / 189 / 156 / 132），而 Y 的工作量各卡相同，差的主要是等对端推送落地；SDMA 段的起止不在 profiler 里，只能从 Y 的等待推。
  - profiler 里的名字与标签不同：`down_lm256_h_g_pf1_e0_x2_cp0_c04` = `a8w4_down_lm256_h_c04`（多了编译变体）、`stream_sort_det_split` = `a8w4_stream_sort_det`、`kernel_gemm_0` / `kernel_gemm_0#1` = shared 的 Gate/Up / Down GEMM（`shared_local_gemm_gateup` / `shared_local_gemm_down`，aiter 的 FP8 GEMM）、`shared_mid_swiglu` = `shared_local_mid`；torch 的 elementwise 与 gather 两个小 kernel 是侧流的 loc 末列置 −1 与主流的按序排好本卡行（没有标签）。

- **关键设计**：跨卡只推本卡列的 token 和（`M_r` 8192 每链 21 MB），全收集藏在 Gate/Up 下：`M_r` 8192 整层 0.931×、背靠背 0.933×、
  能量 0.927×（同窗 ÷ `Down_tp` 版；H 切为行 scale 版）。1×128（3.2 D Ⓖ + 3.4 E 的组 scale 合并）对行 scale 版（同窗 3 份，层内）：
  8192 bench 0.990×、背靠背 0.973×、能量 0.979×；4096 0.994× / 0.996× / 0.992×（逐 kernel：Gate/Up −1.5% / −3.0%，Down 列块 0–2 的列组
  −1.9% / +1%）。现行整体（1×128、排序两次 launch、Down 整轮、列组 4 / 1）对行 scale 版配一次 launch 的排序、每 40 项一段、列组 3 / 1 / 1
  （4096 为 3 / 2；同窗 2 份，层内）：8192 bench 0.953×、背靠背 0.937×、能量 0.942×；4096 0.952× / 0.953× / 0.960×。
  M7 的大行 tile Gate/Up（Ⓛ）对 M6（同窗 4 份）：8192 bench 0.981×、背靠背 0.976×、能量 0.972×；4096 1.029× / 0.950× / 0.958×
  （bench 与背靠背不一致，按背靠背采用）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **为什么按 `H` 切**（1×4，对 `Down_tp` 的每卡整 `H` partial + reduce-scatter，以及 3.5 F 的 2×2）：每卡算整个 `K`，不再有跨卡
  partial，只推 token 和；Down 的 K 从 576 变 2304，配大行 tile（3.4 E）。代价：mid 全收集（每链约 123 MB @8192）与 w2 交换
  （每卡每层多存本卡 1280 行 × 全部 `I` 的 w2h，16 B 布局 608 MB，只给到得了这一档的层建（2.4），设权重时 all-to-all 一次）。
- **全收集用 SDMA、POLL 段计数**（层内只收集假数据，÷ 同窗 `Down_tp` 版）：Gate/Up 变慢 1.3–3.5%，收集在 Gate/Up 结束后的尾巴
  166–283 µs；只计数不拷 +0.2% 以内；SDMA 忙轮询本身让背靠背慢约 2–5%（引擎一直活跃）。
  试过不行：门铃触发（侧流 1 个 wave 读计数、给完成的段写包敲门铃，引擎在两次门铃之间空闲）背靠背只省 0.2–0.4 点能量；
  2048 的非持久化 Gate/Up 占满 wave 槽，读计数的 wave 排不上，拷贝拖进 Down（bench 1.23×）→ 用 POLL。
- **确定性排序**：每个 expert 内按 (token, 槽) 排，各卡排序行号相同（全收集按排序行落地的前提）；排序 kernel 慢 4–39 µs，
  在入口之后的主流上，整层 bench 1.002–1.009×。分两次 launch（`stream_sort_det_count` → `stream_sort_det`）：先每个排序 WG
  只数自己那几片路由、写出每 expert 计数，排序再对这些计数求总数与前缀。对每个 WG 都数全部路由的一次 launch：层内排序 4096 55 → 27 µs、
  8192 219 → 153 µs（8192 仍与 shared 的 Down GEMM 抢 CU），同窗 bench 1.006 / 0.993×、背靠背 0.990 / 0.985×、能量 0.986 / 0.983×，
  排序结果相同（逐次、各卡核对）。
- **量化在 Gate/Up 里**（行 scale 版，3.2 D Ⓠ）：跑一块最后一个通道组的组负责（固定指派；"第 9 个到的组来做"会让慢组更慢，量化时间最大 560 µs、
  Gate/Up +29%）；块计数推迟到下一项的 K-tile 4（去掉项末等全部访存的那一下：单卡 Gate/Up `M_r` 4096 / 8192 快 4–10%，层内持平）；
  商只走倒数一条路（微小 scale 两数同乘 2^96，与除法逐位相同），代码量减半。层内 Gate/Up 比 `Down_tp` 版的 Gate/Up 慢 3–8%（`M_r` 8192 / 4096 多 217 / 127 µs，原本单独的行量化 kernel 只要 90 / 41 µs；量化时两组都停）。
- **列组与尾巴**：前一组的推送拷贝压在后一组的 C 与 X 下。X 与推送 kernel 和 C 同在主流、串行（上面整层时间线的 8192 背靠背：
  X0 4594 → 4773、C1 4782 → 5155），藏住的只有推送 kernel 发出后的 SDMA 拷贝（8192 每链 16 MB 约 355 µs，压在 C1 + X1 下）。
  末组越小尾巴越短（8192 的 3 / 1 / 1 把尾巴从 550 压到 200 µs），末组 1 个列块时
  4 / 1 比 3 / 1 / 1 少一次 launch 的收尾（3.4 E 折叠的「列组」）。尾巴受链路字节数限制（逐卡时间线，8192，较早的排法：X 还算本卡 token、推送晚约 40 µs 起飞）：每链 20 MB 推送在后一组的 C 下
  只有 33–35 GB/s（同次测的空载 47–48），前一组 16 MB 到后一组 X 结束时刚推完，末组 4 MB 再飞约 120 µs；另有卡间快慢差（最慢卡的 C 比最快卡慢约 14%，到末组 X 结束差约 300 µs），
  各卡都等最慢卡的推送。推送的旗按列组分开，Y 逐组等。
- **出口段**（L30；调用结束 − 最晚一卡 C0 结束，逐卡时间线，8192 bench 约 620 µs）由两条几乎等长的链定：最慢卡自己的串行链
  （X0 → 推送 → C1 → X1 → 推送 → 等旗 → Y），与推送链路（现行排法的逐卡时间线：X0 之后每链 20 MB，从 X0 结束到落地平均约 47–49 GB/s / 链，推送 0 的拷贝同样压在 C1 + X1 下；前一组 16 MB 约 355 µs、末组 4 MB
  约 85 µs，同一条 SDMA 队列先后执行）。所以：X 只算对端卡的 token（推送 0 早约 40 µs 起飞），本卡 token 的和挪进 Y；Y 一次 launch
  （本卡和 → 逐组 wave 0 等旗 → 加推来的），去掉两个等旗 kernel 与一次 Y 的 launch；Y 每 CU 1 → 4 个 WG（每 SIMD 1 个 wave 时受访存延迟
  限制：最慢卡 Y 76 → 57 µs；304 个 WG 同窗 1.000–1.003×，等旗 wave 多 4 倍无可见代价）。同窗（对 A59，l6_arms 口径 bench / 背靠背 / 能量）：
  1536 0.992 / 1.000 / 1.000×、2048 0.991 / 1.000 / 0.997×（5 对）、4096 0.994 / 0.999 / 0.999×、8192 0.988 / 0.998 / 0.997×（3 对）；
  测试文件 bench（3 轮）2048 / 4096 / 8192 0.993 / 1.002 / 0.997×。输出逐位不变（求和次序不变）。
  上界探针（输出不对）：不发 X1（列块计数融进末组 C 的上限）bench 1.002 / 0.990 / 0.997×（2048 / 4096 / 8192）——推送链路与最慢卡的串行链
  几乎等长，单缩一条没用；不发 X0（推送 0 紧跟 C0）0.990 / 0.982 / 0.991×、背靠背 / 能量约 0.98×。
- **H 切从 `M_r` 1409 起**（M23；M16–M19 从 1249 起，M7–M15 从 1536 起）：M16 在两口径不一致时按背靠背取舍；M23 取均匀与 Zipf 0.7 两种路由的最坏损失相近处（不是交叉点）。M7 的 kernel（Down 16 B 布局 BM 128、Gate/Up 大行 tile IL 1）下 H 切对
  `Down_tp`（`M_r` > 1024 用持久化 16 B Gate/Up）同窗：1536 / 1792 / 2048 bench 0.972 / 0.985 / 0.989×、背靠背 0.954 / 0.947 / 0.961×、
  能量 0.953 / 0.929 / 0.938×（2–3 份）；1024 1.148 / 1.098 / 1.083×（大行 tile Gate/Up 795 对 538 µs，加推送与 Y 的固定尾巴），留 `Down_tp`。
  M6 时 2048 的 H 切三口径都慢（行 scale 版 1.032 / 1.026 / 1.020×，1×128 1.017 / 1.010 / 1.009×）。
  M16（P24 起头、L46 定界；同进程同窗 ÷ A80，4 进程 × 2 份，bench / 背靠背 / 动态能量）：`Down_tp` 先换 4 wave Gate/Up（1040–1408 为
  0.951–0.968 / 0.958–0.994 / 0.975–0.987×），H 切再与它比：1152 0.959 / 1.001 对 0.953 / 0.966，1216 0.944 / 0.984 对 0.951 / 0.963，
  1248 0.914–0.930 / 0.962–0.970 对 0.951–0.955 / 0.958–0.963（两窗），1280 0.916–0.928 / 0.962–0.965 对 0.953–0.954 / 0.961–0.962
  （另有 P24 两窗 H 切背靠背好 1–3 点），1312 / 1408 H 切两口径都好；1248 背靠背 `Down_tp` 好约 0.5 点 → 界取 1249。H 切的动态能量
  从 1216 起就更低（0.972 对 0.978），背靠背却到 1280 才持平（两口径的差没有单独拆）。
  M23（均匀与 Zipf 0.7 三个排列 + Zipf 1.0 参考，逐点 1249–2048；数见 1.4「`Down_tp` → H 切」一行）：Zipf 0.7 下 1249 的 H 切背靠背
  慢 10–12%，到约 1690 才两口径都在 2% 内；均匀下 H 切从 1249 起 bench 就快（1408 时 `Down_tp` 慢 7.5%）。界取两种路由最坏损失相近的 1409：
  均匀的 `Down_tp` 段最坏 1408 慢 7.5% / 3.3%，Zipf 0.7 的 H 切段最坏 1409–1440 慢 4.4% / 9.3%（bench / 背靠背）。
- **精度**：行 scale 版（Ⓠ）与 `Down_tp` 路径的 `mid` 逐位相同，calc_diff 同（`M_r` 8192 5.6e-4）；各卡、两次调用逐位相同（40 次 × 4 卡 × 3 档 0 不同）。
  1×128（3.2 D Ⓖ）不与之逐位：用例对 H 切行的参考按每卡切片 128 × 4 + 64 分组量化 bf16 中间（`bf16g`；stream 档 H 切按 f32 中间分组，`f32g`，3.5 E2）；精度守护（ds_dp4
  `M_r` 2049）：参考对不量化的相对 L2 误差 1.39%，行 scale 版 1.55%；shared 关时层的输出离 1×128 参考 calc_diff 3.9e-6、
  离行 scale 参考 4.3e-4（容差放得过两种量化，守护要求近 10 倍以上）。bench 对 H 切也用 `bf16g` 参考：H 切档误差 3.38–4.14%·max|ref|
  （11 组种子，上限 4.5%）；按行参考时同样的种子是 3.94–4.53%，偶超上限。
  stream 档 H 切（3.5 E2）的 Down 标签以 `_g128` 结尾（mid 在 f32 上按同样的组量化、不经 bf16），用 `f32g` 参考：
  routed 与 shared 的 mid 都从 f32 按每卡切片 128 × 4 + 64 分组量化，与仓库外误差工具的 g128 参考逐元素相同，判据不变；
  按行参考时余量只有 0.7–1.3 个百分点，所以参考随 kernel 换口径，同 `bf16g`（两种参考的误差见 3.5 E2 的「组 scale 版与 w2h」）。
- **试过不行的**：
  - 预求和（C 把每条路由 FP32 原子加进按 token 的缓冲）：MI300X 的设备级原子在内存侧执行、按 64 B 请求约 23 G/s 封顶，C + X 慢
    1.19–1.29×。
  - BF16 原子合并（hybrid 的写法：LDS 转置后每条指令 2 行 × 128 B）：本卡缓冲版原子 ≈ 同写法普通写，但按 token 写本身比按路由行写慢
    8–10%，bench 三档净亏、背靠背 ±1%，BF16 精度差 2 倍；跨卡版（C 直接加到 home 的 `out`）：远端原子 41–44 GB/s / 链 ≈ 链速
    （早先测的 7.6 是 LLVM 在 system scope 把 BF16 对 fadd 展开成 cmpswap 循环），但按路由每链约 126 MB，2.9 ms > C 的 2.1 ms。
  - 按 K 步链式重标定合并的 1×64 / 1×128 分块 scale：C 慢 16–53%，见 3.4 E 折叠（现行的 1×128 用部分累加器合并）。H 切的 Gate/Up 单独换 16 B 布局：
    单卡 ±1–3%，无收益（DS 的 w1 现在全档都是 16 B，3.2 D）。
  - 末组推送改由 X 的 CU 直写对端落地（远端写 + 最后一个 WG 置旗，不排在前一组的 SDMA 推送后）：同窗 bench 1.008 / 1.019×（4096 /
    8192）——前一组推送的余量与 X 的远端写共用链路，合计仍约 30 GB/s / 链，X 本身变成 118 / 233 µs。
  - 排序挪进 AG（入口前先 all-gather 路由 id，独立流上排序）：bench 1.030–1.045×。独立流与 shared 侧流落在同一个硬件队列
    （HIP 默认 4 条，流轮流分配）而串行；8192 的 AG 窗口本来就被 shared 链占满（约 1240 µs > AG 1120 µs），排序的 CU 时间无处可藏。
  - Y 并进后组 C：去掉 Y 的上界探针（输出不对）bench / 背靠背 0.998–1.012×，Y 已藏在末组推送的飞行时间里。
  - Y 的前一组挪到侧流、压在末组 C 下（L30）：Y c0 要等推送 0 落地，而最慢卡的推送 0 在 X0 之后约 355 µs 才到（晚于它的 C1 结束），
    压不到 C1 下；侧流上等旗的 kernel 先占了 CU 还会拖住常驻的 C1。不做。只把 X 拆成对端 / 本卡两次 launch（本卡和放在末组推送后或
    推送 0 后，Y 不动）：出口段 638 / 637 对 621 µs（各一次时间线）——工作只是挪了位置，最慢卡的串行链没变短。

</details>

#### E2. stream 档的 H 切

- **用在哪**：#8 的 DS DP4 stream 档 `M_r` 256–864（TUNE 的 `dp_stream_hsplit`，要 `dp_stream_qout` 与并进的 shared、层的 `HSPLIT_G128`；上界
  `R` 54 是 `dp_stream_hsplit_max_rows`，界与实测见 1.4），替换不建 H 切的层在这一段的做法：3.4 C 的 Down 与 3.5 C 的 `moesum_rs_flag`（块 32，`M_r` 256–400）、
  3.5 D 的流式 `Down_tp`（块 64，`M_r` 401–704，那种层 stream 档上限仍是 `R` 44）与 #12 的 prefill `Down_tp`（705–864）。
  标签：`a8w4_quant_ag[_head]_sort_det` → `a8w4_midag_send_bmB_cs` → `a8w4_gateup_stream_bmB_sh[_ag]_q_h` → `a8w4_down_stream_h_bmB_sh_g128`
  → `a8w4_route_sum_h_s` → `a8w4_hsplit_push` → `a8w4_hsplit_y_s`（B = 32 / 64；确定性排序（带紧凑起点）并进 64 个 WG 的直写入口，
  3.1 A 的 Ⓓ；块 64 的入口只发首块，`_head`）。`w2h_only` 的 DP 层整个 stream 档（`M_r` 5–1120，界见 1.4）都走这一节：块 16（`M_r` 5–16）用同一组 kernel 的 B = 16 版（Down H 4 wave、每 wave 2 个 16 列块、前瞻 4，102 VGPR、10 KiB LDS；SDMA 段 32 块），5–15 的确定性排序也并进入口（`a8w4_quant_ag_sort_det`，不同于其他层 5–15 的单独 `stream_sort`，1.4）；不看输出是否过 1 MiB（小批同样走 X → 推送 → Y，不换 `moesum_rs_lamport`）。`max_local_tokens` 超过 33946 的层不建 H 切（同 3.5 E 的 32 位偏移上限），层的 `HSPLIT_G128` 关时也不开（Down H 只读 G128 序的
  w2h），这一段走原来的 TP 路径。
- **输入 → 输出**：3.2 B Ⓠ 的落地槽版：FP8 `mid` 与每卡 `I` 切片的 1×128 组 scale（576 = 4 × 128 + 64，5 个 f32），按紧凑行写进本卡落地槽
  → 各卡收齐四张卡的 `mid` → 每卡读 w2h（3.5 E 的那一份，2.1）算本卡 `H`/4 列（1280 列）、整个 `K`（4 片 × 576）→ 按 token 加 → 推给
  token 的 home 卡 → home 卡的 `out`。
  shared 是第 7 条路由（expert `E` 的块），跟着走，Y 不另加。
- **任务划分**（按角色，一行一个 kernel；两个变体的完整流程在主路径图下面的表里）：

  | 变体 | 用在哪 | 每 CU 几个 WG（受什么限） | 寄存器 → 每 SIMD 最多几个 wave | LDS / WG | WG tile | wave 数 | wave / SIMD（每个 WG → 满载） | 排布 | 每个 wave 管什么 |
  |---|---|---|---|---|---|---|---|---|---|
  | 入口并确定性排序 `quant_ag[_head]_sort_det` | 第一个 kernel（3.1 A Ⓓ） | 4（寄存器，也受 LDS） | 107 → 4 | 15.8 KiB | 推的 WG：本卡 4 行一组；排序 WG：一段或连续几段路由（3.1 B） | 4 | 1 → 4 | 推的 WG 4×1；排序 WG 不按输出切 | 推的 WG：一行；排序 WG：每线程一条路由 |
  | 全收集发包 `midag_send_bmB_cs` | 排序之后、Gate/Up 之前 | 全卡 1 个 WG | 44 → 8 | 0 | 3 条 SDMA 队列 × 全部段 | 4 | 1 | 不按输出切 | wave k（k < 3）给到 rank+1+k 号卡的队列写包 |
  | Gate/Up `gateup_stream_bm32_sh_q_h` / `bm64_sh_ag_q_h` | 同 3.2 B 的 Ⓠ 落地槽版（按 1×128 组；块 64 另带 Ⓐ） | 5 / 4（寄存器；块 64 也受 LDS） | 86 → 5 / 128 → 4（溢出 4 个） | 8.1 / 16 KiB | 32 / 64 行 × 64 个通道（gate、up 各 64 个），走完整个 K | 4 | 1 → 5 / 4 | 1×4 | 一个 16 通道的 gate 块与同通道的 up 块 |
  | Down H `down_stream_h_bm32_sh_g128` / `bm64_sh_g128` | Gate/Up 之后 | 3 / 1（寄存器；块 64 也受 LDS） | 166 → 3 / 230 → 2 | 19.6 / 39.1 KiB | 32 行 × 128 列 / 64 行 × 256 列，整个 K（4 片 × 5 个单元：4 个 128-K 组 + 64-K 尾） | 4 / 8 | 1 → 3 / 2 → 2 | 1×4 / 1×8 | 32 列（2 个 N16 块）× 块里有效的 M16 块 |
  | 求和 X `route_sum_h_s` | Down 之后；只算对端卡的 token | 8（wave 上限） | 63 → 8 | 0 | 256 段（一段 = 一个 token 的 8 列）一轮，跨步取 | 4 | 1 → 8 | 不按输出切（段号跨步） | 每 lane 一段，跨步循环 |
  | 推送 `hsplit_push` | X 之后 | 全卡 1 个 WG | 14 → 8 | 0 | 3 条队列 × 本卡列的 3 个 home 块 | 4 | 1 | 不按输出切 | wave k 给第 k 条队列写包 |
  | 相加 Y `hsplit_y_s` | 推送之后，一次 | 8（wave 上限） | 52 → 8 | 0 | 先本卡 token 的本卡列，再本卡 token 的一段 8 列 × 3 个对端 | 4 | 1 → 8 | 不按输出切（段号跨步） | 每 lane 一段，跨步循环；wave 0 等旗、整 WG barrier |

  - grid = 入口：推的 WG（min(64, ⌈`M_r`/4⌉)）+ 排序 WG + shared 行 WG；Gate/Up：(`I`/64, 排序块上界)，块 64 另加 1 行推送 WG（3.2 B Ⓐ）；
    Down H：(1280 ÷ 每 WG 列数 = 10 / 5, 排序块上界)，routed 块按 XCD 4 块一组补到整轮；X 1216 个、Y 4 × CU 数个 WG（MI300X 都是 1216）；发包、推送各 1 个。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | `M_r` 256 的 Down H（块 32，MI300X，304 个 CU） | (10, 608) | 6080，非空块的约 4160 | 13.7（非空） | 约 4.6 |
  | `M_r` 512 的 Down H（块 64） | (5, 608) | 3040，非空块的约 2080 | 6.8（非空） | 约 6.8 |
  | `M_r` 512 的 Gate/Up（块 64 + Ⓐ） | (9, 609) | 5481，非空块的约 3744 + 8 个推送 WG | 12.3（非空） | 约 3.1 |

  - 非空块：均匀路由下每个 expert 一块（块 32 约 16 行、块 64 约 32 行有效，其余补齐），加 shared 的 32 块，共约 416 块；空块一进来就退出。
  - 段 = 32 个排序块：Gate/Up 计数、SDMA 拷贝、Down 等旗的单位（`M_r` 256 / 512 都是 13 段；每段一次 FENCE，段数决定全收集的串行步数）。
- **数据放置**：落地槽在层工作区的 fine-grained 对称堆（第一次走这一档的批次才建；不建 3.5 E 的落地槽），每卡一槽，槽内按紧凑行：只放有效行，不放块里的补齐行（块 32 在 `M_r` 256 时
  一半是补齐行，整块拷贝会让 SDMA 字节翻倍）；每行 576 B FP8 + 这一片的 5 个 f32 组 scale（字节 576 + 4k）+ 填充，行距 624 B（`stream.land_row_bytes`：
  16 B 的奇数倍，16 行的 16 B LDS 读落在不同的 bank；592 放不下 5 个 f32，608 读 2 路冲突）；段计数、旗、epoch 与 SDMA 队列沿用 3.5 E。
  w2：routed 块读 w2h（2.1 的对照表；与 3.5 E 的 down_lm 同一份，16 B 布局、K 按 1×128 组重排，到得了这一档的层就建，`max_local_tokens` ≥ 256），
  每片 4 个整组每 lane 读 16 B，片的 64-K 尾每 lane 读 8 B（尾块的一半）；shared 块读 shared w2 的本卡 1280 行（每片一份、各带行 scale，3 MB）。
  块的有效行在 LDS 里的行距 = 落地槽行距，整段直拷。
  推送：每卡给每个对端推一次 `M_r`·`H`/4·2 B（对端 token 在本卡列的和，`M_r` 512 时 1.25 MiB）。
  Down H 为什么等「下一块所在段」的旗：SDMA 每条队列按序落地，而紧凑行不按块对齐，本块的最后一条落地线可能也装着下一块的首字节，要下一块所在段也落地才完整；队列按序，那一段的旗到了，本块的行一定整行落地（末块等自己的段）。
  Gate/Up 收尾量化的到达计数为什么「凑 16」：同块的组对 WG 2k、2k+1 每代（一次调用）正好加 16（2k 加 15、2k+1 加 1；尾组的 WG 不到达），计数跨调用不清零：主循环前读到的计数 & ~15 是本代起点，第 4 位选行最大字的半区，2k 清另一半给下一代（3.2 B Ⓠ）；组对的同步字每块 4 × 160 字，与非 H 切批次的行同步字分开放。
- **流水线**（主流按序发 kernel；SDMA 与主流并行）：

```text
常量：M_r = 256（全部 1024 个 token × 7 条路由 = 7168 个有效行）；块 32：约 416 个非空排序块（每个 expert 约 16 行有效 + 16 行补齐，shared 32 块）
     = 13 段（每段 32 块）；本卡 1280 列 = 10 个列组 × 128 列；整个 K = 4 片 × 576（片 q = 第 q 张卡的 I 切片 = 4 个 128-K 组 + 64-K 尾）
主流
  入口并确定性排序（一次 launch，3.1 A Ⓓ）：推的 WG 先写穿本卡路由、置 R 旗，再量化本卡 x 行、整行写穿各卡 inbox；
     排序 WG 等齐 R 旗 → 每个 expert 内按 (token, 槽) 排 → 写每块的紧凑起点 cs（块 b 的有效行从紧凑行 cs[b] 起）
  → 全收集发包：epoch + 1、清零段计数；3 条队列各写：每段 [POLL 段计数 = 9 × 段内块数 → COPY 本卡槽里这段的紧凑行 → FENCE 对端段旗 = epoch]
  → Gate/Up（3.2 B Ⓠ 落地槽版）：收尾按 1×128 组量化（WG 2k、2k+1 合用组 k 的行最大，尾组的 WG 用自己的），FP8 与组 scale 按紧凑行写穿进本卡落地槽 → 等写落地 → b → 本块所在段计数 + 1
  → Down H（每个 WG：1 个排序块 × 128 列；4 个 wave 各管 2 个 N16 块）：
     wave 0 等 3 张对端卡「下一块所在段」的旗（末块等本块的段）→ b
     → 发读片 0 的有效行、片 0 的指数差、前 2 个权重单元
     for 片 q = 0 … 3
       [q ≥ 1] b（各 wave 都读完了片 q−1）
       → 等片 q 的行 → 写进 LDS → b → [q ≤ 2] 发读片 q+1 的行与指数差；[q = 3] 发读本 wave 各行的通道因子
       for 单元 j = 0 … 4（j ≤ 3：组 j，每 lane 读 16 B；j = 4：片的 64-K 尾，每 lane 读 8 B）：
         等 W(q,j) → 解码 → MFMA 进部分和（2 个 N16 块 × 有效的 M16 块 × 组 4 条 / 尾 2 条）| 发读后面第 2 个单元（跨片不断）
         → 从 LDS 读行的组 j scale → acc = fma(部分和, 组 scale, acc)（f32）
     → × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 1280]
  → X：对端卡每个 token 的 7 条路由行按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块（本卡 token 留给 Y）
  → 推送：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 = epoch]
  → Y（一次 launch）：本卡 token 的本卡列 = 7 条路由行之和 → out；wave 0 等 3 张对端卡的推送旗 → b → 推来的列写进 out
SDMA（3 条队列，各到一张对端卡；队列内按序）
  全收集的各段（POLL 到齐才拷）→ done 旗 → 推送
```

记号：`→` 同一条流（或队列）上的先后；`|` 穿插；`b` = WG barrier；POLL / COPY / FENCE = SDMA 包：轮询到期望值 / 拷贝 / 写旗；
段 = 32 个排序块；紧凑行 = 只数有效行的行号（cs）；片 q = 第 q 张卡的 `I` 切片；单元 = 片里的一个 128-K 组或 64-K 尾（一个组 scale）；home = token 所在的卡；epoch = 本次调用的旗值。

<table>
<thead><tr><th>变体</th><th>用在哪</th></tr></thead>
<tbody>
<tr><td>块 32</td><td>#8 的 DS DP4 H 切，<code>M_r</code> 256–400</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS DP4（#8 H 切，M_r 256–400） · 主路径</summary><pre>常量：M_r = 256（全部 1024 个 token × 7 条路由 = 7168 个有效行）；块 32：约 416 个非空排序块（每个 expert 约 16 行有效 + 16 行补齐，shared 32 块）
     = 13 段（每段 32 块）；本卡 1280 列 = 10 个列组 × 128 列；整个 K = 4 片 × 576（片 q = 第 q 张卡的 I 切片 = 4 个 128-K 组 + 64-K 尾）
主流
  入口并确定性排序（一次 launch，3.1 A Ⓓ）：推的 WG 先写穿本卡路由、置 R 旗，再量化本卡 x 行、整行写穿各卡 inbox；
     排序 WG 等齐 R 旗 → 每个 expert 内按 (token, 槽) 排 → 写每块的紧凑起点 cs（块 b 的有效行从紧凑行 cs[b] 起）
  → 全收集发包：epoch + 1、清零段计数；3 条队列各写：每段 [POLL 段计数 = 9 × 段内块数 → COPY 本卡槽里这段的紧凑行 → FENCE 对端段旗 = epoch]
  → Gate/Up（3.2 B Ⓠ 落地槽版）：收尾按 1×128 组量化（WG 2k、2k+1 合用组 k 的行最大，尾组的 WG 用自己的），FP8 与组 scale 按紧凑行写穿进本卡落地槽 → 等写落地 → b → 本块所在段计数 + 1
  → Down H（每个 WG：1 个排序块 × 128 列；4 个 wave 各管 2 个 N16 块）：
     wave 0 等 3 张对端卡「下一块所在段」的旗（末块等本块的段）→ b
     → 发读片 0 的有效行、片 0 的指数差、前 2 个权重单元
     for 片 q = 0 … 3
       [q ≥ 1] b（各 wave 都读完了片 q−1）
       → 等片 q 的行 → 写进 LDS → b → [q ≤ 2] 发读片 q+1 的行与指数差；[q = 3] 发读本 wave 各行的通道因子
       for 单元 j = 0 … 4（j ≤ 3：组 j，每 lane 读 16 B；j = 4：片的 64-K 尾，每 lane 读 8 B）：
         等 W(q,j) → 解码 → MFMA 进部分和（2 个 N16 块 × 有效的 M16 块 × 组 4 条 / 尾 2 条）| 发读后面第 2 个单元（跨片不断）
         → 从 LDS 读行的组 j scale → acc = fma(部分和, 组 scale, acc)（f32）
     → × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 1280]
  → X：对端卡每个 token 的 7 条路由行按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块（本卡 token 留给 Y）
  → 推送：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 = epoch]
  → Y（一次 launch）：本卡 token 的本卡列 = 7 条路由行之和 → out；wave 0 等 3 张对端卡的推送旗 → b → 推来的列写进 out
SDMA（3 条队列，各到一张对端卡；队列内按序）
  全收集的各段（POLL 到齐才拷）→ done 旗 → 推送</pre></details></td></tr>
<tr><td>块 64 + 入口只发首块</td><td>#8 的 DS DP4 H 切，<code>M_r</code> 401–864</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS DP4（#8 H 切，M_r 401–864） · 主路径 + Ⓑ 块 64</summary><pre>常量：M_r = 512（全部 2048 个 token × 7 条路由 = 14336 个有效行）；块 64：约 416 个非空排序块（每个 expert 约 32 行有效 + 32 行补齐，shared 32 块） ◀Ⓑ
     = 13 段（每段 32 块）；本卡 1280 列 = 5 个列组 × 256 列；整个 K = 4 片 × 576（片 q = 第 q 张卡的 I 切片 = 4 个 128-K 组 + 64-K 尾） ◀Ⓑ
主流
  入口并确定性排序（一次 launch，3.1 A Ⓓ）：推的 WG 先写穿本卡路由、置 R 旗，再量化本卡 x 行、整行写进本卡 inbox，其余各卡只写穿每行首 1 KiB； ◀Ⓑ
     排序 WG 等齐 R 旗 → 每个 expert 内按 (token, 槽) 排 → 写每块的紧凑起点 cs（块 b 的有效行从紧凑行 cs[b] 起）
  → 全收集发包：epoch + 1、清零段计数；3 条队列各写：每段 [POLL 段计数 = 9 × 段内块数 → COPY 本卡槽里这段的紧凑行 → FENCE 对端段旗 = epoch]
  → Gate/Up（3.2 B Ⓠ 落地槽版 + Ⓐ）：前 8 个推送 WG 把本卡行的其余 4 段写穿各卡、置段旗；计算 WG 每段第一次读激活前等它的旗；收尾按 1×128 组量化（WG 2k、2k+1 合用组 k 的行最大，尾组的 WG 用自己的），FP8 与组 scale 按紧凑行写穿进本卡落地槽 → 等写落地 → b → 本块所在段计数 + 1 ◀Ⓑ
  → Down H（每个 WG：1 个排序块 × 256 列；8 个 wave 各管 2 个 N16 块）： ◀Ⓑ
     wave 0 等 3 张对端卡「下一块所在段」的旗（末块等本块的段）→ b
     → 发读片 0 的有效行、片 0 的指数差、前 4 个权重单元 ◀Ⓑ
     for 片 q = 0 … 3
       [q ≥ 1] b（各 wave 都读完了片 q−1）
       → 等片 q 的行 → 写进 LDS → b → [q ≤ 2] 发读片 q+1 的行与指数差；[q = 3] 发读本 wave 各行的通道因子
       for 单元 j = 0 … 4（j ≤ 3：组 j，每 lane 读 16 B；j = 4：片的 64-K 尾，每 lane 读 8 B）：
         等 W(q,j) → 解码 → MFMA 进部分和（2 个 N16 块 × 有效的 M16 块 × 组 4 条 / 尾 2 条）| 发读后面第 4 个单元（跨片不断） ◀Ⓑ
         → 从 LDS 读行的组 j scale → acc = fma(部分和, 组 scale, acc)（f32）
     → × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 1280]
  → X：对端卡每个 token 的 7 条路由行按槽号序 f32 加 → bf16 → 写穿进 stage 里 home 的块（本卡 token 留给 Y）
  → 推送：3 条队列各追加 [COPY stage 里该卡的块 → 它的推送落地块，FENCE 它的推送旗 = epoch]
  → Y（一次 launch）：本卡 token 的本卡列 = 7 条路由行之和 → out；wave 0 等 3 张对端卡的推送旗 → b → 推来的列写进 out
SDMA（3 条队列，各到一张对端卡；队列内按序）
  全收集的各段（POLL 到齐才拷）→ done 旗 → 推送</pre></details></td></tr>
</tbody>
</table>

<details><summary>Ⓑ 块 64 · DS DP4 的 M_r 401–864：入口只给其余各卡发每行首 1 KiB（3.1 A Ⓒ），Gate/Up 前置的 8 个推送 WG 边算边推其余 4 段、计算 WG 每段先等旗（3.2 B Ⓐ）；Down H 每个 WG 8 个 wave、256 列（5 个列组），权重前瞻 4 个单元</summary>

```diff
~ 「M_r = 256（全部 1024 个 token × 7 条路由 = 7168 个有效行）；块 32：约 416 个非空排序块（每个 expert 约 16 行有效 + 16 行补齐，shared 32 块）」→「M_r = 512（全部 2048 个 token × 7 条路由 = 14336 个有效行）；块 64：约 416 个非空排序块（每个 expert 约 32 行有效 + 32 行补齐，shared 32 块）」
~ 「本卡 1280 列 = 10 个列组 × 128 列」→「本卡 1280 列 = 5 个列组 × 256 列」
~ 「再量化本卡 x 行、整行写穿各卡 inbox」→「再量化本卡 x 行、整行写进本卡 inbox，其余各卡只写穿每行首 1 KiB」
~ 「→ Gate/Up（3.2 B Ⓠ 落地槽版）：收尾按」→「→ Gate/Up（3.2 B Ⓠ 落地槽版 + Ⓐ）：前 8 个推送 WG 把本卡行的其余 4 段写穿各卡、置段旗；计算 WG 每段第一次读激活前等它的旗；收尾按」
~ 「1 个排序块 × 128 列；4 个 wave 各管 2 个 N16 块」→「1 个排序块 × 256 列；8 个 wave 各管 2 个 N16 块」
~ 「前 2 个权重单元」→「前 4 个权重单元」
~ 「发读后面第 2 个单元」→「发读后面第 4 个单元」
```

</details>

- **关键设计**：stream 档的 TP 路径每条路由写一行整 `H` 的 bf16 partial（10 KB）再由出口读回，功耗墙下这是小 M 每 token 能量的大头；
  H 切只写 `H`/4 列的路由行，跨卡改成 `mid` 全收集（每行 624 B，发给 3 张对端卡）加 `H`/4 列的 token 和推送。同窗对 TP 路径
  （同进程两份，M8 的行 scale 版）：`M_r` 512 bench 0.969×、背靠背 0.968×，每 token 动态能量少 6.8 µJ。M17 起 `mid` 按 1×128 组、Down H
  读与 prefill H 切同一份的 w2h（不再另存 8 B 的 w2s），同窗对 M16 不慢（见折叠）。从 `M_r` 256 起开（1.4）：128 同窗对 TP 路径现行实现 bench 1.001、背靠背 1.021（L41 的一个窗口；L39 的窗口为 1.02–1.04 / 1.02–1.03，两组都 > 1，见折叠；另试的「Gate/Up 不计段、Down 自己发 SDMA」版 1.013 / 1.007），是结构性的——写穿落地槽的能量是大头（去掉写穿，背靠背 1.014 → 1.001，输出作废），Down 分 4 片、每块激活被 10 个列组重读；192 bench 0.978、背靠背 0.994，没到背靠背 ≤ 0.99 的采用门槛（测时 H 切的确定性排序还是单独 launch）；并进入口的确定性排序之后 129–255 没测。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- **同窗**（M8 的行 scale + w2s 版对 TP 路径，同进程两份；当时两边的排序都是单独 launch）：

  | `M_r` | 256 | 400 | 401 | 512 | 704 |
  |---|---|---|---|---|---|
  | bench | 0.974 | 0.962 | 0.966 | 0.969 | 0.977 |
  | 背靠背 | 0.998 | 0.966 | 0.964 | 0.968 | 0.952 |
  | 动态能量 µJ/token | −4.1 | −14.3 | −13.5 | −6.8 | −7.6 |

  确定性排序并进入口后（3.1 A Ⓓ，同窗 4 轮对排序单独 launch）：257–704 bench 0.985–0.997、背靠背 0.972–0.992；`M_r` 256 对 TP 路径
  （它的排序也并进入口）bench 0.957、背靠背 0.978，排序单独 launch 时只到 0.973 / 1.003：256 要配并进的排序才开。
- **上界 `R` 54（`M_r` 864，M16）**：原先随 `I` ≥ 512 的 stream 上限封在 `R` 44（704），705 起走 prefill `Down_tp`。H 切的 Down 不受
  那条封顶的理由（TP stream Down 的激活放法），按同窗另定（÷ A80，bench / 背靠背 / 动态能量）：768 0.910 / 0.901 / 0.895×、832 0.931 / 0.926 / 0.915×、
  864 0.946 / 0.943 / 0.927×；对手是 x 改走 SDMA 的 `Down_tp`（768–960 为 0.960–0.965 / 0.950–0.964 / 0.98×）：872 bench H 切好 0.9 点、背靠背持平，
  880 背靠背 0.963 对 0.955、896 0.965 对 0.953、960 0.997 对 0.954 → 取 `R` 54。越往上越慢：stream Gate/Up 的耗时随 64 行排序块数涨
  （每块整读该 expert 的 W1，约 1.3–1.4 µs / 块），`R` 过 56 后溢出到第 2 块的 expert 越来越多（`R` 60 28%、64 47%，P24）。
  落地槽按层的 `R` 上限建（每卡 4 槽 × min(`W`·`max_local_tokens`, 3456)·7 行 × 624 B，`max_local_tokens` ≥ 864 时 60 MB，704 时为 49 MB；M16 的 592 B 行为 57 / 47 MB）。
- **128 / 192 不开**：`M_r` 128 开 H 切 bench 1.02–1.04、背靠背 1.02–1.03、动态能量每 token +14–19 µJ（L39 的 3 个窗口，Down 有前瞻 4 / 8 / 16 三版，现行的前瞻 4 为 1.019 / 1.023）；L41 在另一窗口（3 份，现行版）测同一对比为 bench 1.001、背靠背 1.021：跨窗 bench 差约 2 点、背靠背一致，两组都 > 1，结论一致：不开。192 背靠背 0.994（L41）、256 起 ≤ 0.99。
  逐项去掉同步的探针（输出作废）：发包 kernel 在关键路径上 8 µs、Gate/Up 段计数的原子争用、写穿落地槽（能量大头）、Down 等段旗约 4 µs、
  Y 等推送约 31 µs；这些全部白给时 128 背靠背也只到 1.000——剩下的是 `mid` 全收集的 SDMA 能量与 Down 分 4 片、每块激活被 10 个列组重读，结构性的。
- **上界臂**（不对的输出，只量能量）：TP 的 Gate/Up 不变 + `mid` 整段 SDMA 发出 + TP 形状的 Down 只存本卡 1280 列 + X / 推送 / Y：
  背靠背动态能量 128 / 256 / 512 = −21.4 / −17.9 / −10.1 µJ/token。按字节的能量投影（−14 µJ/token）把 `mid` 全收集的字节少算了 4 倍
  （routes × `I` × 0.75 应为 routes × `W`·`I` × 0.75）。
- **真实现比上界臂多花的**（128 每次约 +20 mJ）：Gate/Up 收尾要等写穿的落地槽写完才能计段（+16–20 µs）；Down 分 4 片、每片
  barrier 与 LDS 搬运（块 32 比 TP 的 Down 慢 12–17 µs）。Down 读落地槽的普通内存副本同速，不是落地槽内存类型所致；
  落地槽 uncached 与 fine-grained 能量差在噪声内。
- **组 scale 版与 w2h（M17；P25 探测，L50 上线）**：
  - 为什么：M17 之前 Down H 读按片转换的 8 B w2s，是 3.5 E 的 w2h 之外同一矩阵的第二份（M15 起 469 MB / 层 / 卡）；改读 w2h 后
    到得了 stream 档的层只存一份 H 切 w2（2.1、2.4）。w2h 每行只有一个整 `K` 的通道因子，按片的行 scale 没法再与片自己的通道因子相乘，
    所以 `mid` 改按每卡 `I` 切片的 1×128 组量化（3.2 B Ⓠ 落地槽版），Down H 在 K 循环里合并组 scale（同 3.4 E 的 down_lm G128）：
    每个单元的点积进部分和，acc = fma(部分和, 组 scale, acc)，通道因子最后乘一次。
  - 尾组不浪费：576 = 4.5 个 128-K 块，片的 64-K 尾与另一片的尾同在一个 128-K 块（w2h 的 K 序）。每片的尾单独 2 条 MFMA：lane 16g + i
    从 lane 16(2h + ⌊g/2⌋) + i 那 16 B 里读 8 B（h = 片号 % 2），即这一片尾的 K 16g..16g+15，指数差取持有那 8 B 的 lane 的字，
    激活读同样的 16 B；静态 MFMA（块 32 / 64：864 / 2880）与权重字节都与 8 B 版相同。权重前瞻按单元计（一对 N16 块 2 次读），
    块 32 / 64 前瞻 2 / 4 个单元，在途字节同 8 B 版的 4 / 8 步。
  - 落地行 624 B：576 B FP8 + 5 个 f32 组 scale + 填充；16 B 的奇数倍，16 行的 16 B LDS 读落在不同的 bank（592 放不下 5 个 f32，
    608 读 2 路冲突）。全收集的 SDMA 字节 +5.4%（624 / 592）。
  - 寄存器与 LDS：块 32 166 个 VGPR（8 B 版 150；每 SIMD 仍 3 个 wave）、LDS 20112 B（每 CU 仍 3 个 WG）；块 64 230 个（244）、
    40080 B（42128）。去掉了通道因子的 LDS 区：routed 块的因子 w2h 每行一个，最后一片时读；shared 块按片从内存读（提前一片）。
    两个 kernel 的 ISA 与 P25 探针的完整版逐字相同；其余 41 个 H 切与 stream 档 kernel 的 ISA 与 M16 逐字相同（ISA 守卫）。
  - 实测：P25（探针树同进程两臂，对 M14c，4 进程 8 对 + 确认 2 进程 4 对，`M_r` 256 / 320 / 400 / 401 / 512 / 704）bench 0.987–1.001、
    背靠背 0.975–1.000、每次能量 0.995–1.005；逐 kernel 组版 Gate/Up 0.982–1.000、Down H 0.991–1.018（落地行 +5.4% 与每行每片 5 次
    LDS 读组 scale，未单独量）。M17 上线后同窗（两树交替进程，对 M16，`M_r` 256 / 320 / 401 / 512 / 704 / 768 / 864）：bench 0.990 / 0.993 / 0.986 / 0.984 / 0.983 / 0.984 / 0.999、背靠背 0.994 / 0.996 / 0.984 / 0.989 / 0.990 / 0.983 / 0.991、每次能量（校正）1.004 / 1.000 / 0.997 / 0.996 / 0.989 / 0.989 / 0.990（4 轮 × 2 树，配对比值中位，单对范围 0.969–1.021）。
  - 精度：对 1×128 组参考（每卡 `I` 切片 128 × 4 + 64，routed 与 shared 同口径，f32 组 scale）calc_diff 2.81–2.88e-6、
    err_ratio 0.53–0.65%（`M_r` 256 / 401 / 512 / 704 / 864，4 卡 × 4 组取最大）；对按行参考 4.3e-4 / 3.3–3.9%，对不量化参考
    2.5e-4（行 scale 版 3.1e-4）；各卡、两次调用逐位相同，无错误位。用例与 bench 按 Down H 标签的 `_g128` 用这一参考（`f32g`）：
    PATHS 的 256 / 401 / 704 / 705 / 864 行与 512 calc_diff 2.75–2.88e-6、err_ratio ≤ 0.65%（4 卡 × 4 组，带与不带掩码），离 4.5% 约 3.9 个
    百分点（按行参考时余量 0.7–1.3 个）；精度守护（`M_r` 512，shared 开）要求层输出离它比离按行参考近 10 倍以上（2.8e-6 对 4.3e-4）。
  - w2h 在整个 K 2304 上转换：比整行（整 K）最大组小 2^11 倍以上的组存 0（2.1），按片转换时按片的最大算；测试权重的组指数差
    ≤ 3，没有组被归零，两种转换解出的值相同（L44、P25 核过）。真实权重若有片间指数差 > 11 的行会多归零（同 prefill H 切）。
- **行 scale 版的精度（M17 之前）**：按片转换时 calc_diff 2.9e-6（TP 路径 4.4e-6）。片间求和用显式 tot（每片点积 × 该片通道因子 ×
  行 scale），不用比值链：零权重片的通道因子 2^-132 会让比值溢出（DP_RULE 的分卡权重用例）；组版用 fma 合并组 scale、通道因子最后乘，
  同样不用比值。各卡、两次调用逐位相同；求和次序与 TP 路径不同，与 AR 层不逐位（1.4）。
- **段大小**：段 8 块时每段一次 FENCE（单程约 3.5 µs）串行，`M_r` 512 的 Down 等全收集到 530 µs；32 块时 264 µs。
- **Down H 的寄存器（8 B 版，M17 之前）**：块 32 每 wave 2 个 16 列块、前瞻 4 条权重读 → 150 个、每 SIMD 3 个 wave（前瞻 8 / 16：
  188 / 232，慢 3–5%）；块 64 是 8 wave、前瞻 8，244 个；每 wave 4 个 16 列块（每 WG 256 列）218 个、每 SIMD 2 个 wave，128 背靠背
  1.018×，不用。组 scale 版见上。
- **M15 的 w2s 本卡片复用（M17 随 w2s 删掉）**：w2s 本卡那一片与 TP 路径 w2 的本卡 1280 行逐字节相同，M15 让它读 TP 路径的 w2
  （同放一块缓冲，每层每卡省 155 MB，624 → 469 MB）；M17 起 Down H 读 w2h，TP 路径的 w2 回到自己的缓冲。
- **试过不行的**：
  - 每 wave 各计一次段（每块 36 次原子，同一计数字争用，Gate/Up +20%）；Down 前瞻 8 / 16（占用降到每 SIMD 2 个 wave）。
  - 去掉 Gate/Up 的计段与发包 kernel（L41；Gate/Up 普通存储、kernel 结束时写回；Down 的首个 WG 自己提交 SDMA，每块先算本卡那一片、
    片间各 wave 等对端旗）：全收集整段落进 Down（128 / 256 的 Down 184 → 201 / 206 → 234 µs），128 背靠背 1.007、256 0.985，
    与计段版（1.021 / 0.988）相比 128 仍 > 1，没采用；它再改回写穿 1.022、等待点放在整片之后 1.016、Down 8 wave 1.044。
  - L44（行 scale 版读 w2h）：按片累加时片的 64-K 尾所在的 128-K 块整块读、另一半激活置 0，MFMA 与权重字节都多 11%。同窗 4 轮对
    8 B 版（`M_r` 256 / 320 / 400 / 401 / 512 / 704）：bench 1.015–1.027、背靠背 1.02–1.04、能量 1.022–1.029；块 32 改两条累加链 +
    权重全部提前发后 256–400 的 bench 仍 1.017–1.022。超过门槛（背靠背 ≤ 1.01、bench ≤ 1.015），当时保留两份。M17 的尾按半块读（上面
    组 scale 版）去掉了这 11%。
  - 组 scale 存 bf16（向上取整后再量化，5 × 2 B 放进 16 B 的尾）让行距留 592 B：省 5.4% 的落地 / SDMA 字节、块 64 Down H 约 1–2%（P25
    估），参考要同样取整；没做，参考口径（M16a）定为 f32 组 scale。

</details>

#### E3. ar 层 stream 档的 H 切（`w2h_only`）

- **用在哪**：`w2h_only` 的 DS TP4 AR 层（README 2）过 decode 档的批：eager M 17–2816，CUDA graph 捕获里 10 起（`TUNE` 的
  `decode_w2h_max_m_graph` 9，1.4）；更大的批（到层的 `W`·`max_local_tokens`）均分成几段、每段 ≤ 2816 行（层的行数更少时取它），
  每段是一次完整的调用（自己的排序、奇偶），依次跑这一档。默认构造这一段走 3.4 C 的 Down + 3.5 B `moesum_ar_lamport`（M ≤ 512）、
  3.5 D 的流式 `Down_tp`（513–2816）与 #11 的 prefill（≥ 2817）。标签：`a8w4_stream_prep` → `a8w4_gateup_stream_bmB_sh_q_h_ar`
  → `a8w4_down_stream_h_bmB_sh_ar` → `a8w4_hsplit_cat_lamport`（B 同 TP 路径的 stream 档：R ≤ 1 取 16、≤ 13 取 32、否则 64）。
- **输入 → 输出**：各卡同样排序全部 M 行（原 `stream_prep`，不用确定性排序：落地按路由，不按排序行）→ Gate/Up 收尾按每卡 `I`
  切片一行一个 scale 量化 `mid`（与 TP 路径的 `row_quant_fp8` 逐位相同，3.2 B Ⓠ），FP8 与行 scale 按路由行（token·7 + 槽）
  写进 4 张卡落地区的 [本次奇偶, 本卡片] → 每卡的 Down H 读 w2h 算本卡 `H`/4 列（1280 列）、整个 `K`（4 片 × 576），按排序行写
  routes [行, 1280] → 出口按 token 加 7 条路由行、推给各卡、拼列 → 各卡同一个 `out` [M, `H`]。shared 是第 7 条路由（expert `E`
  的块，读 shared w2 的本卡 1280 行 × 各卡切片）。与默认构造只差求和次序：Down 一次加完整个 `K`（默认是每卡加自己的 576 片、
  再跨卡按卡号序加），路由和与拼列各舍入一次。
- **任务划分**（按角色，一行一个 kernel；三种块的完整流程在主路径图下面的表里）：

  | 变体 | 用在哪 | 每 CU 几个 WG（受什么限） | 寄存器 → 每 SIMD 最多几个 wave | LDS / WG | WG tile | wave 数 | wave / SIMD（每个 WG → 满载） | 排布 | 每个 wave 管什么 |
  |---|---|---|---|---|---|---|---|---|---|
  | 排序并量化 x `stream_prep` | 第一个 kernel（同 TP 路径的 stream 档，3.1 B） | 同 3.1 B | 同 3.1 B | 同 3.1 B | 同 3.1 B | 4 | 同 3.1 B | 同 3.1 B | 同 3.1 B |
  | Gate/Up `gateup_stream_bmB_sh_q_h_ar`（B = 16 / 32 / 64） | 排序之后 | 6 / 5 / 4（寄存器；块 64 也受 LDS） | 76 → 6 / 88 → 5 / 128 → 4（块 64 溢出 2 个） | 8.1 / 8.1 / 16 KiB | 16 / 32 / 64 行 × 64 个通道（gate、up 各 64 个），走完整个 K | 4 | 1 → 6 / 5 / 4 | 1×4 | 一个 16 通道的 gate 块与同通道的 up 块 |
  | Down H `down_stream_h_bmB_sh_ar`（块 32：M 137–832） | Gate/Up 之后 | 4 / 3 / 1（寄存器；块 64 也受 LDS） | 126 → 4 / 161 → 3 / 256 → 2（块 64 溢出 3 个） | 9.4 / 18.6 / 37.1 KiB | 16 / 32 行 × 128 列、64 行 × 256 列，整个 K（4 片 × 5 个单元） | 4 / 4 / 8 | 1 → 4 / 3、2 → 2 | 1×4 / 1×4 / 1×8 | 32 列（2 个 N16 块）× 块里有效的 M16 块 |
  | 同上，块 32、M 65–136 | 同上 | 2（寄存器） | 247 → 2（SGPR 溢出 12 个） | 18.6 KiB | 32 行 × 256 列，整个 K | 4 | 1 → 2 | 1×4 | 64 列（4 个 N16 块）× 块里有效的 M16 块 |
  | 出口 `hsplit_cat_lamport` | Down H 之后 | 8（wave 上限） | 26 → 8 | 0 | 4 个单元（一个单元 = 一个 token 的 256 列） | 4 | 1 → 8 | 不按输出切（单元号 = WG 号 × 4 + wave） | 一个单元 |

  - grid = Gate/Up：(`I`/64 = 9, 排序块上界)；Down H：(1280 ÷ 每 WG 列数 = 10 / 10（M ≤ 136：5）/ 5, 排序块上界)；M > 256 时两者的 routed 块按
    XCD 4 块一组补到整轮（`dp_stream_xcd_chunk`，同 DS DP4 stream 档）；出口 ⌈5M/4⌉ 个 WG。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | M 32 的 Down H（块 16，MI300X，304 个 CU） | (10, 194) | 1940，非空块的约 1520 | 5.0（非空） | 约 1.3 |
  | M 136 的 Down H（块 32，每 WG 256 列） | (5, 402) | 2010，非空块的约 1725 | 5.7（非空） | 约 2.8 |
  | M 1024 的 Down H（块 64） | (5, 496) | 2480，非空块的约 2000 | 6.6（非空） | 约 6.6 |
  | M 1024 的 Gate/Up（块 64） | (9, 496) | 4464，非空块的约 3600 | 11.8（非空） | 约 3.0 |
  | M 1024 的出口 | 1280 | 1280 | 4.2 | 不到一轮 |

  - 空块（补到上界的排序块）一进来就退出；块 16 在 M 17–64 每个非空 expert 多为 1–3 行有效（其余补齐行不读不写）。
- **数据放置**：落地区在层工作区一个对称堆里（`add_har`，建层时建，不缓存），每卡一份 [2 个奇偶, 4 个源卡片, `T`·7 行, 592 B]，
  `T` = min(`W`·`max_local_tokens`, 2816)：每行 576 B FP8 + 16 B（f32 行 scale，后 12 B 写 0；16 B 的奇数倍，16 行的 16 B LDS 读落在
  不同的 bank），平时是哨兵 0x80（e4m3fnuz 的 NaN：量化不会产生，正的 scale 也不会是它）。出口收件箱 [2 个奇偶, 4 个源卡, `T`·5 个单元,
  512 B]，平时全 1。DS 的 `max_local_tokens` ≥ 704 时 `T` = 2816，落地区 89 MiB、收件箱 55 MiB；sglang ar 实例的
  `max_local_tokens` 256 时 `T` = 1024，32.4 MiB + 20 MiB（每个工作区一次，实测 `arland` / `arbox` 的字节）。另有落地区的奇偶字与到达计数各 1 字、出口每单元一个奇偶字（本卡）。
  w2：routed 块读 w2h（3.5 E 的那一份，decode 档的 Ⓦ 也读它）；shared 块读 shared w2 的本卡 1280 行 × 各卡切片（`_sw2s`：建层时
  all-to-all 的那份 shuffle 布局转成 stream Down 的 shared 布局，2.9 MB），Gate/Up 的 shared 块读 shared w1 的 stream 布局（5.9 MB）。
- **流水线**（主流按序发 kernel）：

```text
常量：M = 32（32 个 token × 7 条路由 = 224 个有效行）；块 16：routed 每个 expert 0–2 行有效，约 150 个非空 routed 块 + shared 2 块；
     本卡 1280 列 = 10 个列组 × 128 列；整个 K = 4 片 × 576（片 q = 第 q 张卡的 I 切片 = 4 个 128-K 组 + 64-K 尾）
主流
  排序并量化 x（stream_prep：各卡同样排全部 M 行，shared 列并进 expert E 的块）
  → Gate/Up（3.2 B Ⓠ 的 ar 落地版）：收尾 9 个 WG 经 qsync 合每行的最大值（同 row_quant_fp8 的位）→ 量化本 WG 的 64 个通道
     → WG 0 的 wave 0 每行一个 lane：行 scale（16 B，后 12 B 为 0）写穿进 4 张卡落地区的 [本次奇偶, 本卡片, token·7 + 槽]
     → 经 LDS 拼成每行 64 B → b → wave s 管子块 s，每行 4 个 lane 各 16 B 写穿进 4 张卡的同一行（数据即旗：不计段、不发旗）
  → Down H（每个 WG：1 个排序块 × 128 列；4 个 wave 各管 2 个 N16 块）：
     按路由算本块各行在片里的偏移（bpermute 取行的 token、槽；补齐行不读）
     → 发读片 0 的行（系统级）、片 0 的指数差、前 2 个权重单元
     for 片 q = 0 … 3
       [q ≥ 1] b（各 wave 都读完了片 q−1）
       → 写进 LDS → 有字还是哨兵：本 wave 重读这片的行、写进 LDS，直到没有（有界，超时置入口错误位）→ b
       → [q ≤ 2] 发读片 q+1 的行与指数差；[q = 3] 发读本 wave 各行的通道因子
       for 单元 j = 0 … 4（j ≤ 3：组 j，每 lane 读 16 B；j = 4：片的 64-K 尾，每 lane 读 8 B）：
         等 W(q,j) → 解码 → MFMA 接着本片的累加链 | 发读后面第 2 个单元（跨片不断）
       → 从 LDS 读行 scale → acc = fma(本片的点积, 行 scale, acc)（f32）
     → × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 1280]
  → 出口 hsplit_cat_lamport（每个 wave 一个单元 = 一个 token 的 256 列，lane 管 4 列）：
     7 条路由行按槽号序 f32 加 → bf16 → 写 out 的本卡列，写穿进 3 张卡收件箱的 [单元奇偶, 本卡, 单元]
     → 本 token 在本卡落地区 [本次奇偶] 4 片的 7 行写回哨兵（本卡的 Down H 已读完）
     → 逐字轮询 3 张卡的片（有界，超时置求和错误位）→ 写进 out 的那些列 → 写回全 1 → 翻单元奇偶
     → b → 每个 WG 到达计数 + 1，最后到的翻落地区的奇偶、计数清零
```

记号：`→` 同一条流上的先后；`|` 穿插；`b` = WG barrier；片 q = 第 q 张卡的 `I` 切片；单元（Down H）= 片里的一个 128-K 组或 64-K 尾；
单元（出口）= 一个 token 的 256 列；奇偶 = 两套缓冲按调用轮换；哨兵 = 还没写到的字（落地区 0x80808080，收件箱全 1）。

<table>
<thead><tr><th>变体</th><th>用在哪</th></tr></thead>
<tbody>
<tr><td>块 16</td><td>DS TP4 <code>w2h_only</code>，M 17–64（捕获里 10–64）</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS TP4 w2h_only（M 17–64） · 主路径</summary><pre>常量：M = 32（32 个 token × 7 条路由 = 224 个有效行）；块 16：routed 每个 expert 0–2 行有效，约 150 个非空 routed 块 + shared 2 块；
     本卡 1280 列 = 10 个列组 × 128 列；整个 K = 4 片 × 576（片 q = 第 q 张卡的 I 切片 = 4 个 128-K 组 + 64-K 尾）
主流
  排序并量化 x（stream_prep：各卡同样排全部 M 行，shared 列并进 expert E 的块）
  → Gate/Up（3.2 B Ⓠ 的 ar 落地版）：收尾 9 个 WG 经 qsync 合每行的最大值（同 row_quant_fp8 的位）→ 量化本 WG 的 64 个通道
     → WG 0 的 wave 0 每行一个 lane：行 scale（16 B，后 12 B 为 0）写穿进 4 张卡落地区的 [本次奇偶, 本卡片, token·7 + 槽]
     → 经 LDS 拼成每行 64 B → b → wave s 管子块 s，每行 4 个 lane 各 16 B 写穿进 4 张卡的同一行（数据即旗：不计段、不发旗）
  → Down H（每个 WG：1 个排序块 × 128 列；4 个 wave 各管 2 个 N16 块）：
     按路由算本块各行在片里的偏移（bpermute 取行的 token、槽；补齐行不读）
     → 发读片 0 的行（系统级）、片 0 的指数差、前 2 个权重单元
     for 片 q = 0 … 3
       [q ≥ 1] b（各 wave 都读完了片 q−1）
       → 写进 LDS → 有字还是哨兵：本 wave 重读这片的行、写进 LDS，直到没有（有界，超时置入口错误位）→ b
       → [q ≤ 2] 发读片 q+1 的行与指数差；[q = 3] 发读本 wave 各行的通道因子
       for 单元 j = 0 … 4（j ≤ 3：组 j，每 lane 读 16 B；j = 4：片的 64-K 尾，每 lane 读 8 B）：
         等 W(q,j) → 解码 → MFMA 接着本片的累加链 | 发读后面第 2 个单元（跨片不断）
       → 从 LDS 读行 scale → acc = fma(本片的点积, 行 scale, acc)（f32）
     → × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 1280]
  → 出口 hsplit_cat_lamport（每个 wave 一个单元 = 一个 token 的 256 列，lane 管 4 列）：
     7 条路由行按槽号序 f32 加 → bf16 → 写 out 的本卡列，写穿进 3 张卡收件箱的 [单元奇偶, 本卡, 单元]
     → 本 token 在本卡落地区 [本次奇偶] 4 片的 7 行写回哨兵（本卡的 Down H 已读完）
     → 逐字轮询 3 张卡的片（有界，超时置求和错误位）→ 写进 out 的那些列 → 写回全 1 → 翻单元奇偶
     → b → 每个 WG 到达计数 + 1，最后到的翻落地区的奇偶、计数清零</pre></details></td></tr>
<tr><td>块 32</td><td>M 65–832</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS TP4 w2h_only（M 65–832） · 主路径 + Ⓑ 块 32</summary><pre>常量：M = 136（136 个 token × 7 条路由 = 952 个有效行）；块 32：routed 每个 expert 约 2 行有效，约 340 个非空 routed 块 + shared 5 块； ◀Ⓑ
     本卡 1280 列 = 5 个列组 × 256 列（M 137–832：10 个列组 × 128 列）；整个 K = 4 片 × 576（片 q = 第 q 张卡的 I 切片 = 4 个 128-K 组 + 64-K 尾） ◀Ⓑ
主流
  排序并量化 x（stream_prep：各卡同样排全部 M 行，shared 列并进 expert E 的块）
  → Gate/Up（3.2 B Ⓠ 的 ar 落地版）：收尾 9 个 WG 经 qsync 合每行的最大值（同 row_quant_fp8 的位）→ 量化本 WG 的 64 个通道
     → WG 0 的 wave 0 每行一个 lane：行 scale（16 B，后 12 B 为 0）写穿进 4 张卡落地区的 [本次奇偶, 本卡片, token·7 + 槽]
     → 经 LDS 拼成每行 64 B → b → wave s 管子块 s，每行 4 个 lane 各 16 B 写穿进 4 张卡的同一行（数据即旗：不计段、不发旗）
  → Down H（每个 WG：1 个排序块 × 256 列；4 个 wave 各管 4 个 N16 块（M 137–832：128 列，各管 2 个））： ◀Ⓑ
     按路由算本块各行在片里的偏移（bpermute 取行的 token、槽；补齐行不读）
     → 发读片 0 的行（系统级）、片 0 的指数差、前 2 个权重单元
     for 片 q = 0 … 3
       [q ≥ 1] b（各 wave 都读完了片 q−1）
       → 写进 LDS → 有字还是哨兵：本 wave 重读这片的行、写进 LDS，直到没有（有界，超时置入口错误位）→ b
       → [q ≤ 2] 发读片 q+1 的行与指数差；[q = 3] 发读本 wave 各行的通道因子
       for 单元 j = 0 … 4（j ≤ 3：组 j，每 lane 读 16 B；j = 4：片的 64-K 尾，每 lane 读 8 B）：
         等 W(q,j) → 解码 → MFMA 接着本片的累加链 | 发读后面第 2 个单元（跨片不断）
       → 从 LDS 读行 scale → acc = fma(本片的点积, 行 scale, acc)（f32）
     → × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 1280]
  → 出口 hsplit_cat_lamport（每个 wave 一个单元 = 一个 token 的 256 列，lane 管 4 列）：
     7 条路由行按槽号序 f32 加 → bf16 → 写 out 的本卡列，写穿进 3 张卡收件箱的 [单元奇偶, 本卡, 单元]
     → 本 token 在本卡落地区 [本次奇偶] 4 片的 7 行写回哨兵（本卡的 Down H 已读完）
     → 逐字轮询 3 张卡的片（有界，超时置求和错误位）→ 写进 out 的那些列 → 写回全 1 → 翻单元奇偶
     → b → 每个 WG 到达计数 + 1，最后到的翻落地区的奇偶、计数清零</pre></details></td></tr>
<tr><td>块 64</td><td>M 833–2816；更大的批分段跑</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS TP4 w2h_only（M 833–2816，及分段的大批） · 主路径 + Ⓒ 块 64</summary><pre>常量：M = 1024（1024 个 token × 7 条路由 = 7168 个有效行）；块 64：routed 每个 expert 约 16 行有效，384 个非空 routed 块 + shared 16 块； ◀Ⓒ
     本卡 1280 列 = 5 个列组 × 256 列；整个 K = 4 片 × 576（片 q = 第 q 张卡的 I 切片 = 4 个 128-K 组 + 64-K 尾） ◀Ⓒ
主流
  排序并量化 x（stream_prep：各卡同样排全部 M 行，shared 列并进 expert E 的块）
  → Gate/Up（3.2 B Ⓠ 的 ar 落地版）：收尾 9 个 WG 经 qsync 合每行的最大值（同 row_quant_fp8 的位）→ 量化本 WG 的 64 个通道
     → WG 0 的 wave 0 每行一个 lane：行 scale（16 B，后 12 B 为 0）写穿进 4 张卡落地区的 [本次奇偶, 本卡片, token·7 + 槽]
     → 经 LDS 拼成每行 64 B → b → wave s 管子块 s，每行 4 个 lane 各 16 B 写穿进 4 张卡的同一行（数据即旗：不计段、不发旗）
  → Down H（每个 WG：1 个排序块 × 256 列；8 个 wave 各管 2 个 N16 块）： ◀Ⓒ
     按路由算本块各行在片里的偏移（bpermute 取行的 token、槽；补齐行不读）
     → 发读片 0 的行（系统级）、片 0 的指数差、前 4 个权重单元 ◀Ⓒ
     for 片 q = 0 … 3
       [q ≥ 1] b（各 wave 都读完了片 q−1）
       → 写进 LDS → 有字还是哨兵：本 wave 重读这片的行、写进 LDS，直到没有（有界，超时置入口错误位）→ b
       → [q ≤ 2] 发读片 q+1 的行与指数差；[q = 3] 发读本 wave 各行的通道因子
       for 单元 j = 0 … 4（j ≤ 3：组 j，每 lane 读 16 B；j = 4：片的 64-K 尾，每 lane 读 8 B）：
         等 W(q,j) → 解码 → MFMA 接着本片的累加链 | 发读后面第 4 个单元（跨片不断） ◀Ⓒ
       → 从 LDS 读行 scale → acc = fma(本片的点积, 行 scale, acc)（f32）
     → × 通道因子 × 路由权重 → bf16 → 按排序行写 routes [行, 1280]
  → 出口 hsplit_cat_lamport（每个 wave 一个单元 = 一个 token 的 256 列，lane 管 4 列）：
     7 条路由行按槽号序 f32 加 → bf16 → 写 out 的本卡列，写穿进 3 张卡收件箱的 [单元奇偶, 本卡, 单元]
     → 本 token 在本卡落地区 [本次奇偶] 4 片的 7 行写回哨兵（本卡的 Down H 已读完）
     → 逐字轮询 3 张卡的片（有界，超时置求和错误位）→ 写进 out 的那些列 → 写回全 1 → 翻单元奇偶
     → b → 每个 WG 到达计数 + 1，最后到的翻落地区的奇偶、计数清零</pre></details></td></tr>
</tbody>
</table>

<details><summary>Ⓑ 块 32 · M 65–832：每块 32 行（2 个子块），Gate/Up 的 wave 0、1 各写一个子块的 64 B 行；Down H 到 M 136 每个 WG 256 列（每个 wave 4 个 N16 块），137 起同主路径的 128 列</summary>

```diff
~ 「M = 32（32 个 token × 7 条路由 = 224 个有效行）；块 16：routed 每个 expert 0–2 行有效，约 150 个非空 routed 块 + shared 2 块」→「M = 136（136 个 token × 7 条路由 = 952 个有效行）；块 32：routed 每个 expert 约 2 行有效，约 340 个非空 routed 块 + shared 5 块」
~ 「本卡 1280 列 = 10 个列组 × 128 列」→「本卡 1280 列 = 5 个列组 × 256 列（M 137–832：10 个列组 × 128 列）」
~ 「1 个排序块 × 128 列；4 个 wave 各管 2 个 N16 块」→「1 个排序块 × 256 列；4 个 wave 各管 4 个 N16 块（M 137–832：128 列，各管 2 个）」
```

</details>

<details><summary>Ⓒ 块 64 · M 833–2816：每块 64 行；Down H 每个 WG 8 个 wave、256 列（5 个列组），权重前瞻 4 个单元</summary>

```diff
~ 「M = 32（32 个 token × 7 条路由 = 224 个有效行）；块 16：routed 每个 expert 0–2 行有效，约 150 个非空 routed 块 + shared 2 块」→「M = 1024（1024 个 token × 7 条路由 = 7168 个有效行）；块 64：routed 每个 expert 约 16 行有效，384 个非空 routed 块 + shared 16 块」
~ 「本卡 1280 列 = 10 个列组 × 128 列」→「本卡 1280 列 = 5 个列组 × 256 列」
~ 「1 个排序块 × 128 列；4 个 wave 各管 2 个 N16 块」→「1 个排序块 × 256 列；8 个 wave 各管 2 个 N16 块」
~ 「前 2 个权重单元」→「前 4 个权重单元」
~ 「发读后面第 2 个单元」→「发读后面第 4 个单元」
```

</details>

- **关键设计**：sglang 的 ar 实例（decode，bs 1–136，CUDA graph）在只建 w2h 时，过 decode 档也得读 w2h，于是跨卡要多一次层中
  同步：Down 前要拿到 4 张卡的 `mid`。`mid` 全收集用 CU 远端写、按路由落地、数据即旗（不发旗、不计段、不用确定性排序），由 Gate/Up
  收尾直接写进 4 张卡；出口按单元的 lamport 交换（与 `moesum_lamport` 同一套奇偶 + 哨兵，单元是一个 token 的 256 列，只拼列不相加）。
  比 TP 路径省掉 `row_quant_fp8` 与半个出口，多出 Gate/Up 的远端写与 Down H 的轮询；同窗对默认构造：CUDA graph 下 M 10–136 持平或更快
  （±1.5%）、256 慢 1.5%（K / B）、512 快 1.5%，eager bench 协议 M 17–136 持平（±1.3%）、256 慢 2%；M 2048 起跨卡字节多 31% 且没藏住，
  2048 / 2816 慢 10–25%，分段的 4096 / 8192 慢 1.4–1.6×（见折叠）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 实测（MI300X，GPU 0–3，同窗对默认构造的同一份权重与输入；graph = CUDA graph 的三种口径：K 四次调用一图背靠背、B 每次重放前
  对齐、F 每次冲缓存；eager = 第 4 节 bench 的协议（冲缓存 + 空等 + 对齐）与背靠背；比值是 3 个独立进程的均值）。默认构造在捕获里 M ≤ 9 是 decode 档、
  10–16 是 TP 路径的 stream 档（10–12 三行是另一窗、默认在捕获里也走 stream 档时的数），eager 到 16 是 decode 档；`w2h_only` 的 eager 也到 16 是 decode 档（3.2 A 读 w2h 的整层单 kernel）：

  | bs | 默认 µs（graph K / B / F） | ÷ 默认：graph K / B / F | ÷ 默认：eager bench / 背靠背 | 走哪档（捕获里；eager） |
  |---|---|---|---|---|
  | 8 | 85.2 / 90.9 / 97.1 | 0.976 / 0.995 / 0.992 | 0.999 / 0.781 | 两边 decode；两边 decode |
  | 9 | 94.0 / 98.7 / 105.2 | 0.990 / 1.011 / 0.995 | 1.013 / 0.855 | 同上 |
  | 10 | 95.1 / 100.3 / 112.6 | 0.989 / 0.979 / 0.966 | 1.022 / 0.981 | 这一档、默认 TP stream；两边 decode |
  | 11 | 105.7 / 111.3 / 121.3 | 0.999 / 0.982 / 0.995 | 1.023 / 0.943 | 同上 |
  | 12 | 111.6 / 122.5 / 133.7 | 0.991 / 0.975 / 0.984 | 1.023 / 1.022 | 同上 |
  | 13 | 117.7 / 121.9 / 132.4 | 0.990 / 0.992 / 1.010 | 1.039 / 1.025 | 同上 |
  | 16 | 128.5 / 131.6 / 141.3 | 1.000 / 1.004 / 1.018 | 1.041 / 1.043 | 同上 |
  | 17 | 134.0 / 138.9 / 145.8 | 1.013 / 0.978 / 1.006 | 0.991 / 1.008 | 这一档、默认 TP stream（块 16） |
  | 24 | 178.9 / 178.1 / 184.4 | 1.010 / 0.983 / 1.007 | 1.008 / 1.027 | 同上 |
  | 32 | 218.8 / 211.7 / 222.8 | 0.999 / 0.995 / 0.988 | 1.000 / 0.996 | 同上 |
  | 48 | 296.5 / 278.3 / 289.3 | 1.000 / 0.996 / 0.975 | 1.009 / 1.034 | 同上 |
  | 64 | 342.4 / 335.3 / 331.5 | 1.012 / 1.014 / 1.000 | 1.013 / 1.029 | 同上 |
  | 96 | 417.8 / 432.6 / 459.3 | 1.009 / 1.008 / 0.970 | 1.010 / 1.015 | 同上（块 32，Down H 每 WG 256 列；另一窗） |
  | 128 | 469.2 / 466.2 / 472.9 | 0.998 / 1.000 / 1.010 | 0.999 / 1.007 | 同上（另一窗） |
  | 136 | 474.1 / 473.4 / 509.5 | 1.002 / 0.997 / 0.976 | 0.989 / 1.005 | 同上（另一窗） |
  | 256 | 541.3 / 545.2 / 583.9 | 1.014 / 1.015 / 0.992 | 1.018 / 1.021 | 同上 |
  | 512 | 608.5 / 596.7 / 644.7 | 0.986 / 0.984 / 0.968 | 0.984 / 0.986 | 同上 |
  | 1024 | 717.6 / 696.5 / 726.7 | 1.012 / 1.014 / 0.994 | 1.070 / 1.009 | 这一档（块 64）、默认流式 `Down_tp` |
  | 2048 | 927.1 / 910.2 / 925.8 | 1.099 / 1.123 / 1.124 | 1.172 / 1.169 | 同上（2 进程） |
  | 2816 | 1093.9 / 1073.7 / 1084.4 | 1.188 / 1.224 / 1.216 | 1.252 / 1.240 | 同上（2 进程） |
  | 4096 | 1449.8 / 1423.3 / 1460.2 | 1.405 / 1.438 / 1.411 | 1.417 / 1.453 | 这一档分两段、默认 prefill 档（2 进程） |
  | 8192 | 2382.7 / 2390.5 / 2451.2 | 1.593 / 1.592 / 1.559 | 1.526 / 1.617 | 这一档分三段、同上（2 进程） |

  M 10–12 捕获里两边都是 stream 档，这一档快 0.1–3.4%；13–136 在 ±1.5% 内；256 在 K / B 慢 1.5%、F 不慢。块 32 到 M 136 的
  Down H 每个 wave 管 4 个 N16 块（每 WG 256 列，读每个落地行的 WG 少一半）：同窗对每 WG 128 列，M 80 / 96 / 128 / 136 的 K 快
  0.8 / 0.6 / 1.5 / 1.1%、eager bench 快 1.2 / 0.3 / 1.5 / 1.6%，M 256 / 512 的 K 慢 0.5 / 1.2%，所以只用到 136。eager 的 13–16
  是两边的 decode 档（3.2 A 读 w2h 的整层单 kernel 的代价），8–11 的背靠背受主机下发限（`w2h_only` 的 decode 档一个 kernel，默认
  两个）。M 1024 的 eager bench 慢 7%、graph 不慢（块 64 的 Down H 有 3 个 VGPR 溢出，没查）。M 2048 起跨卡字节露出：逐 kernel（4 卡，
  torch.profiler）M 2816 的 Gate/Up 765 µs（默认 479 + `row_quant_fp8` 16）、Down H 301 µs（默认带交换的 Down 513）、出口 256 µs
  （默认收集 14）；每卡收的字节是默认的 1.31 倍（3 张卡各推 `mid` M·7·592 B 与本卡列 M·2560 B，默认 reduce-scatter + all-gather
  各 M·2560 B），Gate/Up 收尾的远端写与出口的交换都没藏进计算。

- 数值（M 17–8192，4 卡，每个 M 2 组带屏蔽、补齐行的输入）：对独立 FP32 参考（按行量化的 `mid`）calc_diff 2.8e-6–3.0e-6、err_ratio
  0.39–0.69%（默认构造到 2816 是 4.2e-6–4.4e-6、0.40–0.65%，2817 起是 prefill 档的 1.0e-4、1.6–2.1%）；对默认构造的输出 err_ratio
  0.4–0.75%（到 2816）；各卡、两次调用逐位相同，无错误位，补齐行为 0；捕获重放与 eager 逐位相同（M 17 / 64 / 136；13 / 16 的 eager
  是 decode 档，两者在判据内）。
- 为什么按路由落地：不用确定性排序与紧凑起点（P27 的 cp 版比按路由的 cr 版慢约 1–2 µs），落地区按 token·7 + 槽寻址，读的一方
  用块里各行的 token、槽算偏移；代价是落地区按最大批的路由行数开（M·7 行，不是有效排序行）。
- 为什么 CU 远端写不用 SDMA：P27 的 SDMA 版（Gate/Up 计段、发包 kernel、Down H 等段旗）1.00–1.09×，发包 kernel 5.5–8.3 µs 在关键
  路径上；Gate/Up 收尾直接写 4 张卡，`mid` 每行 64 B 一次（经 LDS 拼行），各卡 Down H 读本地内存。
- 为什么行 scale：与默认构造的量化逐位相同（同 `row_quant_fp8`），只差求和次序；1×128 组量化（M17 的 DP 版）误差大一个量级
  （对按行参考 3.1–3.6%），且 Gate/Up 收尾多组同步。Down H 每片的 5 个单元接成一条 MFMA 累加链、片末乘一次行 scale（组版每个单元
  乘一次组 scale），块 32 / 64 的 VALU 少 2% / 17%。
- 数据即旗的条件：落地区的每个字都由写方写到（行 scale 那 16 B 整段写，后 12 B 写 0），读方查到哨兵就整片重读；量化值的字节不会是
  0x80（`_pack_fp8x4` 把 0x80 变 0），行 scale 是正数。奇偶两套：卡 r 第 n 次调用复位的那一套，对端第 n + 2 次才写，其间隔着卡 r
  第 n + 1 次出口的发送（对端第 n + 1 次出口要收它），kernel 边界保证复位先落地。复位放在出口的单元里（发出之后、轮询之前），藏在
  等对端的时间里；每个 WG 读奇偶字之后才到达，最后到的翻奇偶。
- 分段（≥ 2817）：最简单的正确做法，每段一次完整的协议、权重各读一遍；M 2817 / 4096 两段、8192 三段（都过判据、各卡与两次调用
  逐位）；代价是各段之和，对默认的 prefill 档 4096 慢 1.41–1.45×、8192 慢 1.53–1.62×（上表）。
- 显存：每层每卡 `memory_allocated` 1746.6 MB（默认构造 1762.3 MB；同 3.2 A 的测法），比只有 decode 档时多 9.1 MB（shared w1 的
  stream 布局 5.9 MB、`_sw2s` 2.9 MB）；工作区另 144 MiB（落地区 89 MiB + 收件箱 55 MiB，DS、`max_local_tokens` ≥ 704；256 时 52.4 MiB；对称堆，
  不计进 `memory_allocated`）。
- 与 P27 探针（cr1）的差别：片内累加链（探针每单元乘一次 scale）、行 scale 整 16 B 写（探针 4 B，读方要分数据字与填充字）、落地区
  复位挪到出口的单元里（探针在出口开头整段复位、再交换）、重读时每轮直接写 LDS（不带寄存器）；P27 的 cr1 在 M 64–136 慢 1.6–4.9%，
  这里 −0.3–1.4%（K / B）。
- 没做的：Down H 先算本卡那一片（片序按卡号轮转，等对端的时间更长）；块 64 的 Down H 有 3 个 VGPR 溢出（M ≥ 833 不是 sglang ar
  实例的范围，没调）；落地区单套（读方算完一块就复位，要块内 10 个列组的到达计数）。

</details>

#### F. 未采用：Down 2×2（I×H 二维切）

DS DP4 的 prefill 档（`M_r` ≥ 1025）试过把 Down 改成 2×2：每卡只算 `H` 的一半，约减维换成本卡与一个搭档的两份 `I` 切片。
原型能用、正确（bench 全例通过，`M_r` 8192 calc_diff 5.6e-4），但同窗只快 1.025–1.029×（bench 协议）、背靠背稳态 1.008–1.012×，
没到预定的 1.03×，还要每层每卡多存 0.57 GB 权重 → 不合入，代码存档（见折叠末尾）。

- **切法**：卡 r 算 `H` 的第 r mod 2 半（2560 列），K = [搭档的 `I` 切片, 本卡的] = 1152；搭档按 16 个 expert 一组轮换
  （偶数组 r⊕1、奇数组 r⊕3），两条链同时用；每个 `H` 半边的 partial 只来自两张卡（r 与 r⊕2），求和量减半。
- **权重**：每卡另存一份 2×2 用的 w2（每个 expert：本卡的 `H` 半边 × 两份切片，16 B 布局），设权重时与两个搭档交换一次。
- **mid 交换藏进 Gate/Up**：Gate/Up 之前一个 WG 把拷贝引擎（SDMA）的包写好：先发本卡的排序 id，再按段（约 2 MB 的排序块）
  等该段的完成计数到齐就拷给搭档、每组拷完置旗；Gate/Up 每写完一个排序块给它的段计数。`M_r` < 4096（非持久化 Gate/Up）
  由 Gate/Up 自己量化每块的行、发 FP8 与行 scale；`M_r` ≥ 4096（持久化）发 bf16，Gate/Up 之后再量化本卡与搭档两份。
- **排序行号两卡不对应**（expert 内的顺序不确定）：搭档按它自己的排序序发行；Down 前一个小 kernel 建逆映射
  （本卡排序行 → 搭档行号、两份行 scale 之比）。
- **Down 计算体**：新写的 8 wave 常驻乒乓体（同 [3.2 D](#d-prefill-持久化乒乓版) 的两组 wave 一组算一组搬，每 CU 一个 WG），
  1152×2560。64 行 × 1152 B 的 x 放不下 LDS，沿 K 流式（三槽环、每槽一个 128-K、提前两槽取）；两份切片各带行 scale，在片界把累加器乘以比值再接着累加。16 B 布局下片界落在
  一个 128-K 的中间：这一块在权重与 x 两边同样置换（16-K 片 4p+g 放到 2g+p），前两条 MFMA 只含搭档片、后两条只含本片，
  中间重标定；这一块的权重另存两个解码偏移。
- **求和**：同 D，X 只读半宽的 `routes`、推本半边的列，Y 只等两个来源；304 个 CU 里 240 个计算、48 个专职 X、16 个专职 Y；
  X / Y 等数据时每次轮询的间隔从约 128 拉到约 4096 个周期（省下的功耗给计算 CU）。

| e2e ÷ 现状（同窗，两个窗口） | `M_r` 1024\* | 2048 | 4096 | 8192 | 几何 |
|---|---|---|---|---|---|
| bench 协议（每次调用前冲刷、空等、对齐） | 1.000 / 0.999 | 0.955 / 0.961 | 0.982 / 0.985 | 0.950 / 0.957 | 0.9715 / 0.9754 |
| 背靠背稳态（连续调用，不冲刷、不空等） | 1.001 / 1.006 | 0.973 / 0.976 | 0.983 / 0.988 | 0.996 / 0.998 | 0.988 / 0.992 |

\* 1024 两边都走现状（2×2 在 1024 的所有窗口都慢 4–9%），比值就是噪声。

**为什么不赢**（`M_r` 8192 的层内时间线与线程跟踪）：
1. Down 只省 12–15% 周期（层内时钟与线程跟踪在 8 B 版上测，定稿的 16 B 版 Down 再快 0–4.5%）：计算 WG 的 MFMA
   只忙 61%（解码、片界重标定、打包的 VALU 拉长计算段），只有 240 个 CU 在算，计算结束后 X / Y 还要 448 µs；两边时钟同为 0.94–0.96 GHz。
2. 2×2 自己的开销吃掉一半：Gate/Up +68 µs、量化 341 对 90 µs（两倍量化 + 等最后一段拷贝）、逆映射与发包 28 µs，
   对 Down −678 µs。
3. 功耗墙：层里顶着 750 W，Down 时间 ≈ 周期 ÷ 时钟，时钟看前面空了多久；背靠背每次调用能量 5.34 对 5.36 J（8 B 版），
   周期省了、能量没省，稳态收益约为零；定稿把 X / Y 的轮询间隔拉长、省下等待的功耗，稳态才有约 1%；
   bench 口径（旧机器，每次调用前空等 1.5–2.8 ms）才有 1.025–1.029×：空等后调用开头不在功耗墙的稳态上，省下的周期能变成时间；背靠背稳态约为零。两种口径的机理见 [1.5](#15-功耗墙与两种口径)。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

**数据**：同窗逐次轮换、最慢卡中位、配对比值；背靠背 = 每臂一轮 12 次连续调用、跳过前 4 次、4 轮 × 2 份。
都是 mf 实验记录（出处见提交信息）；层内时钟、能量与线程跟踪在 8 B 版、轮询间隔未拉长时测。

**`M_r` 8192 时间线**（µs，逐 kernel，定稿；入口与 shared 两边相同，略）：

| 步骤 | 现状 | 2×2 |
|---|---|---|
| 发拷贝包（Gate/Up 前） | — | 14 |
| Gate/Up（持久化） | 2928 | 2996 |
| 行量化（2×2：本卡 + 搭档两份，含等最后一段） | 90 | 341 |
| 逆映射 | — | 14 |
| Down（含求和） | 3255 | 2577 |
| 末步等待 | 35 | 19 |
| e2e（两份） | 7510 / 7468 | 7089 / 7137 |

- 量化拆分（2 MB 段）：`M_r` 4096 / 8192 共 197 / 314 µs；不拷贝时 91 / 199（现状只量化本卡 41 / 90）→ 两倍量化多
  50 / 109 µs，等最后一段拷贝约 106 / 115 µs。

**单卡与层内**：
- 单卡（只算 C，稳态）：同 FLOPs 的 1152×2560 比现状 576×5120 快 1.24×（`M_r` 8192），但同设计的 576×5120 只差 1.07–1.08×，
  全部来自时钟（写字节减半，功耗墙下时钟高）；16 B 比 8 B 快 0.5–4%，读指令少 42%。
- 层内只算 C（304 个 CU 全算、无 X / Y）：Down ÷ 现状只算 C `M_r` 2048 / 4096 / 8192 = 0.877 / 0.827 / 0.803
  （16 B），8 B + 片界重标定 0.933 / 0.883 / 0.899；只换计算体、不切 2×2（576×5120）0.96–1.05，e2e 几何 1.004。
- 层内时钟探针要放在读 expert id 之后：放在之前，读改成逐 lane 循环，现状的 Down 慢 13–26%，早先只算 C、用这种探针估的周期省 25–30% 偏高。
- 层内全功能（线程跟踪）：理想 0.93M 周期 → ×1.08 补齐行 → ×1.27 只有 240 / 304 个 CU 在算 → ×1.64 计算段
  → ×1.23 尾巴 → 实测 2.56M；计算 WG 每 64×512 块 29.1–29.7k 周期（单卡 26.9k）；X / Y 的 wave 0 轮询 57% 的时间，
  其余 7 个 wave 64–72% 停在 barrier。Down 实测 433 TFLOPS（峰值 16.6%）。
- compute bound 11 条（2×2 计算体）：1、8、9、10 已做，2、3 基本，4、7 到上限（寄存器 250、每 CU 约 48 个在途读），5 已做但不满
  （层内最大损失），6 部分（块首等访存 466–721 周期），11 未做（64×512 tile，128 行要 ≥ 256 个累加寄存器）。

**X / Y 放在哪**（层内探针，e2e ÷ 现状几何；都不置旗、没有 Y，DRY = X 只写本卡、不推送）：X 全员分担、不让 CU，DRY 0.878，
但真推送全挤到末尾 0.969（被链路卡住）；专职 32 / 48 个 CU + 真推送 0.933 / 0.932；专职 16 个（DRY）1.029
→ 用 48 个专职 X、16 个专职 Y。

**试过的改动**（同窗，e2e ÷ 现状；三个数时按 `M_r` 2048 / 4096 / 8192）：

| 改动 | 结果 |
|---|---|
| X / Y 交织进计算 WG（item 之间领 X 单元） | 全局票据 1.11–1.27、静态分配 1.006–1.059（÷ 专职 X）；不做 X 数据的上界 0.953–0.976 |
| X 兼做 Y、24 X + 8 Y | 0.997–1.081、1.005–1.118（÷ 专职） |
| 伙伴分组 8 / 4 个 expert（现 16） | `M_r` 1024 / 8192：1.127 / 0.971、1.221 / 0.971（16 个 1.077 / 0.984） |
| 非持久化 Gate/Up 内量化、发 FP8 | `M_r` 1024 1.092 → 1.040、2048 1.022 → 1.014（采用） |
| 持久化 Gate/Up 内量化 | 返回式计数：Gate/Up +1331 µs（`M_r` 8192）；属主轮询：Gate/Up +115–163 / +217–282 µs（4096 / 8192），e2e 4096 慢 2.4%、8192 持平 |
| 拷贝段 4 / 2 / 1 MB | 量化 + 等尾巴 244 / 197 / 240 µs（4096）、355 / 314 / 451（8192）→ 2 MB |
| Down 内按组等落地 | X / Y 先处理落地、起步晚：1.026 / 1.020 / 1.005；非持久化每波版 2048 慢 1.4% |
| 16 B + 片界置换 | 几何 −0.6%（Down −0–4.5%，寄存器 256 → 250）（采用） |
| X 每 WG 3 个 tile 在途 | `M_r` 8192 求和错（原因未查清）；安全放旗后无收益 → 删 |
| 专职 X 32 / 24 个 CU | 32 持平，24 慢 4–9%（X 吞吐不够） |
| 末列块的 X / Y 全员分担 | 2048 慢 1.6%、8192 快 1.1%，稳态持平 |
| X / Y 轮询间隔 ×8 / ×32 / ×64 | bench −0.7 / −1.2 / −1.2%；×32 稳态 2048 −1.5–1.9%、8192 −1.1–1.4%（采用）；现状加同样间隔不受益 |
| 两个列块一个 item（x 流一遍） | 2560 列 = 5 个 512 列块，不能两两成对，未做 |
| 起点 | `M_r` 1024 所有窗口 1.04–1.09（Down 持平，交换与量化是净增）→ 从 1025 起 |

**代价**：每层每卡多 0.57 GB 权重；`set_weights` 变成集体调用（DS DP4 本来就是）；代码相对现状 +3446 / −141 行
（11 个文件：新计算体、拷贝引擎队列、交换与逆映射 kernel、Gate/Up 与求和的 2×2 分支、用例）。

**若要再做**：功耗墙下只有减能量的改动会变成稳态时间。按大小：① 权重读（每 64×512 块 288 KiB，最大的一项）：
同 expert 两个 64 行任务经 LDS 共用权重，读减半，要先腾出寄存器；② 持久化档省掉两倍量化（Gate/Up 量化本卡行
再发 FP8，不卡乒乓）、不等最后一段拷贝（合计约 160–220 µs）；③ 专职 X / Y 的 21% CU 与 448 µs 尾巴；④ 解码 VALU（16 B 已让查表减半）。

**存档**：分支 `mf/mega-tp-v41-tp4/L1` 的提交 `9f71ae7288`（未合入；测量脚本不在本仓库）。

</details>

#### G. 跨层：MoE 尾巴能否藏进下一层 GEMM（替身测量，未采用）

问题：MoE 出口的跨卡求和（DP 为 RS）能否藏到下一层的 RMSNorm + GEMM 类算子下面（RMSNorm 太短，要找 GEMM）。
DS DP4 的 prefill 档（`M_r` 2048 / 4096 / 8192）里这段求和在 Down_tp 内：计算 WG 全部结束后，末列块的 X / Y 与末步等待
还要 196 / 242 / 482 µs（下称尾巴；测于末列块 X / Y 256 / 128，下称现状），约占「本层 + 下一层首段」的 7.4 / 5.2 / 5.4%。
下一层 attention 的输入就是本层输出，能与尾巴重叠的只有不依赖它的工作（两批交错的另一批）。用替身量这部分的上界：
现状只藏住尾巴的 6–19%；本层与下一层的 kernel 都改后 32–46%，稳态约快 2% → 不为此改框架。

- **替身**：下一层 attention 首段，本卡 `M_r` 行：RMSNorm + 逐行 FP8 量化 → GEMM1（wq_a + wkv，5120 → 1792）
  → q 的 RMSNorm + 量化 → GEMM2（wq_b，1280 → 32768），GEMM 用 hipBLASLt。单独跑（bench 协议）330 / 606 / 1193 µs，
  其中 RMSNorm + 量化只有 21 / 36 / 59 µs（尾巴的 11 / 15 / 12%）。
- **排法**（同一份层调用 + 替身，e2e 到两者都完成）：S 同流串行；U 另一条流与层同时发；G 另一条流上先发一个 1 WG 的
  等待 kernel，等 Down_tp 末列块的计算完成计数到齐（= 计算结束）再放行替身；GY 另一条流等层整个结束再发（= 依赖本层输出）。
  等待 kernel 连同计时戳使层慢 0.3–0.6%。

| e2e ÷ S（同窗；`M_r` 2048 / 4096 / 8192） | U | G | GY | G，两侧都改\* |
|---|---|---|---|---|
| bench（每次调用前冲刷、空等、对齐） | 0.955 / 0.981 / 1.012 | 0.990 / 0.990 / 0.997 | 1.021 / 1.006 / 1.001 | 0.950 / 0.967 / 0.974 |
| 背靠背稳态（连续调用，不冲刷、不空等） | 0.982 / 0.989 / 1.012 | 1.003 / 1.000 / 0.999 | 1.007 / 1.005 / 1.004 | 0.981 / 0.978 / 0.980 |

| 藏住尾巴的比例（S − G）÷ 尾巴 | 2048 | 4096 | 8192 |
|---|---|---|---|
| 现状 | 0.13 | 0.19 | 0.06 |
| 末列块 X / Y 由 256 / 128 减到 64 / 32 | 0.01 | 0.37 | 0.19 |
| \* 两侧都改：再把下一层 GEMM 换成小 tile 版 | 0.32 | 0.41 | 0.46 |

\* 另一组进程，÷ 同组的 S；小 tile 版 GEMM 单卡与 hipBLASLt 同速。

现行 `M_r` ≤ 2048 的末列块已是 64 / 32（即上表第二行，3.5 D），4096 / 8192 仍是现状。

**为什么藏不住**：
1. 尾巴里的 CU 被占着：X / Y 与计算 WG 同一个 kernel，每个 WG 占 4 个 wave × 223 个寄存器 + 20 KiB LDS（每 CU 最多 2 个）；
   末列块的 256 + 128 = 384 个 X / Y（现行 `M_r` ≤ 2048 为 64 + 32 个）排在 grid 最后，计算一结束就铺满 304 个 CU 等数据。
   hipBLASLt 的 GEMM 每个 WG 要 432–456 个寄存器、60–63.5 KiB LDS，即一整个 CU：CU 上只要还有一个尾巴 WG 就放不进。
2. GEMM 的波次：`M_r` 8192 的 GEMM1 只有 301 个 WG（约一波），有 CU 被占就变两波。G 下放行后 RMSNorm 474 µs 才完成
   （单独 59 µs），GEMM1 在层结束后 136 µs 才完成，替身从放行起共 1777 µs（同窗串行 1335）：尾巴里几乎没前进。
3. 功耗墙：稳态里各排法都顶着 731–744 W（96–99% 的时间在限流），每次调用的能量几乎相同，时间 ≈ 能量 ÷ 功率；
   藏尾巴只省下尾巴期间的静态与空等能量。bench 协议下尾巴里时钟只略回升，替身在 S、G 里同为 0.96–1.00 GHz。
4. 不门控（U）的替身在 Gate/Up 与 Down 的空隙里抢 CU：`M_r` 2048 赚 119 µs，8192 亏 106 µs（层本身被拖慢约 900 µs）；
   依赖本层输出（GY）比 S 还慢（跨流多 12–55 µs）。

**要藏住需要什么**（缺一不可；四项都做也只约 2%）：
- 框架：MoE 层异步返回 +「计算结束」信号（上面的 1 WG 等待 kernel 即原型）；有不依赖本层输出的工作可发（两批交错）。
  按 token 分块就绪在现有 Down_tp 上不成立：它按列块主序，所有 token 要到最后一个列块才齐；
  改成 token 主序就是按 token 分段，每段要再读一遍 w2。
- 本层 kernel：尾巴让出 CU，末列块 X / Y 减到 64 / 32 即可（层本身不慢；`M_r` ≤ 2048 已采用，3.5 D）；再进一步把 X / Y 挪出计算 kernel 或交给拷贝引擎。
- 下一层 kernel：小资源、多波次的 GEMM（例：64 × 128 tile 的 FP8 GEMM，104 个寄存器、16 KiB LDS）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

**数据**：同窗逐次轮换、最慢卡中位；bench 协议下每次计时调用前先不计时跑一次只有层的调用，使前史相同。
6 个独立进程、每臂 30 次，µs 为各进程中位的均值，比值为同窗配对比值的均值；背靠背 = 每臂连续调用约 1 s、
读能量计数器，18 窗（每进程 3 轮），比值为各窗均值之比；下一层换小 tile 版的一组另 2 个进程、6 窗。
都是 mf 实验记录（出处见提交信息）；测量脚本不在本仓库。

**bench 协议 e2e**（µs；尾巴 = 计算结束到层结束，4 卡均值 [范围]）：

| `M_r` | 层 L | 替身 R | RMSNorm N | S | U | G | GY | 尾巴 | S − G |
|---|---|---|---|---|---|---|---|---|---|
| 2048 | 2189 | 330 | 21 | 2646 | 2526 | 2619 | 2701 | 196 [142–216] | 26 |
| 4096 | 3909 | 606 | 36 | 4694 | 4606 | 4648 | 4720 | 242 [201–307] | 46 |
| 8192 | 7617 | 1193 | 59 | 9002 | 9108 | 8973 | 9014 | 482 [402–590] | 30 |

- 替身只有 RMSNorm 时：S − G = 20 / 22 / 15 µs（G ÷ S = 0.991 / 0.995 / 0.998）。等待 kernel 加时间戳 ÷ L = 1.006 / 1.006 / 1.003。
- 跨流依赖（GY − S）多 55 / 26 / 12 µs。

**背靠背稳态**（ms / 次，括号内 J / 次；功率与限流占比取表中各臂均值的范围）：

| `M_r` | L | S | U | G | GY | G，末列块 64 / 32 | 功率 / 限流 |
|---|---|---|---|---|---|---|---|
| 2048 | 2.190 | 2.504（1.924） | 2.458（1.867） | 2.511（1.905） | 2.521（1.926） | 2.498（1.887） | 731–739 W / 96–98% |
| 4096 | 3.795 | 4.428（3.340） | 4.380（3.304） | 4.427（3.339） | 4.449（3.356） | 4.385（3.301） | 742–744 W / 98–99% |
| 8192 | 7.026 | 8.342（6.294） | 8.438（6.365） | 8.333（6.305） | 8.373（6.309） | 8.225（6.218） | 740–743 W / 98–99% |

**末列块 X / Y 减到 64 / 32**（hipBLASLt 替身）：尾巴 179 / 259 / 473 µs，S − G = 2 / 95 / 90 µs，
G ÷ 现状 S（bench）0.973 / 0.977 / 0.986；层本身 ÷ 现状 0.980 / 0.998 / 0.997（bench）。
`M_r` 2048 只改这一项，层的 bench 快 2.0%、稳态快 0.4%（现行 `M_r` ≤ 2048 已采用，取值依据与复核见 3.5 D）。
减到 32 / 16：尾巴变长，`M_r` 8192 的层本身慢 3.2%（bench）/ 2.5%（稳态）。

**下一层 GEMM 换成小 tile 版**（64 × 128 × 128 tile 的 FP8 GEMM；单卡替身 305 / 571 / 1077 µs，hipBLASLt 306 / 558 / 1080）：
- 本层不改：可藏 0.39 / 0.13 / 0.10（CU 上有 2 个尾巴 WG 时寄存器只剩约 64 个，小 tile 版的 104 个也放不进）；
  U ÷ S bench 0.980 / 0.989 / 1.016、稳态 0.998 / 0.967 / 1.035。
- 两侧都改（本层末列块再减到 64 / 32）：可藏 0.32 / 0.41 / 0.46（S − G = 62 / 113 / 219 µs）；
  G ÷ S 的稳态每次能量 0.991 / 0.977 / 0.977。

**时间戳**（单进程，相对层起点，µs，4 卡均值；放行 = 计算结束）：

| `M_r` | 排法 | 放行 | RMSNorm 完 | GEMM1 完 | 层结束 | 替身完 |
|---|---|---|---|---|---|---|
| 8192 | S | 6985 | 7576 | 7769 | 7489 | 8820 |
| 8192 | G | 7020 | 7494 | 7709 | 7573 | 8795 |
| 8192 | G，末列块 64 / 32 | 6988 | 7164 | 7507 | 7469 | 8638 |
| 4096 | G / G，末列块 64 / 32 | 3590 / 3564 | 3808 / 3658 | 3968 / 3848 | 3880 / 3818 | 4531 / 4426 |
| 2048 | G / G，末列块 64 / 32 | 1936 / 1943 | 2048 / 1997 | 2145 / 2109 | 2148 / 2108 | 2412 / 2402 |

- G 下 GEMM1 都在层结束前后才完成（8192 晚 136 / 38 µs，4096 晚 88 / 30 µs，2048 几乎同时）：
  尾巴里替身只做完 RMSNorm 和部分 GEMM1。

**资源**（编译产物与 kernel 跟踪；WG 数为 `M_r` 8192）：

| kernel | 寄存器 / lane（VGPR + AGPR） | LDS / WG | WG 数 |
|---|---|---|---|
| Down_tp（C、X、Y 同一个 kernel） | 223 | 20 KiB | 末列块 X / Y 共 384 |
| RMSNorm + 量化 | 120 | 0 | 304 |
| GEMM1（hipBLASLt，256 × 192 tile） | 112 + 320 | 60 KiB | 301 |
| GEMM2（hipBLASLt，256 × 224 tile） | 104 + 352 | 63.5 KiB | 4736 |
| GEMM1 / GEMM2（小 tile 版，64 × 128） | 92 + 12 | 16 KiB | 1792 / 32768 |

**时钟**（1 WG 采样器所在 CU 的时钟，GHz；`M_r` 2048 的窗太短，不取）：

| `M_r` | 计算段 | 计算段末 300 µs | 尾巴 | 替身：S | 替身：G | 替身：G，末列块 64 / 32 |
|---|---|---|---|---|---|---|
| 4096 | 1.07 | 1.04–1.07 | 1.02–1.07 | 0.96 | 0.97 | 0.97 |
| 8192 | 0.99 | 0.90–0.91 | 0.93–0.95 | 1.00 | 0.98 | 0.95 |

- bench 协议下 G 的替身时钟最多低约 4%；稳态由功耗墙决定（上面背靠背表：各排法每次能量几乎不变）。

</details>

### 3.6 shared expert

DS / MTP / Pro 的 FP8 shared expert 每个 token 都算、输出乘一个路由权重。按档四种形态（何时不算、理由与实测见各节折叠）：

| 形态 | 适用路径 | 做法 |
|---|---|---|
| 混合 | #2（DS M1–16、MTP M1–6、Pro M1–22）、#3（DS、MTP、Pro） | 作末槽列并进 decode Gate/Up 与 Down（[3.2 A](#a-decode)、[3.4 A](#a-decode-单槽--混合)） |
| 槽对 + shared wave | 白名单形状不用（带 shared 的层 decode 全走混合，1.4） | Gate/Up 同上；槽对 Down 多 1 个 wave 算 shared（[3.4 B](#b-decode-槽对)） |
| 折叠 | #6–#8、#10–#12（DS 与 Pro DP 的 #12 除外；stream 档的 DS / Pro 只在下一行的档外） | 三个 kernel 按 `I` 切片算全部 `M` 行，当一条路由并进求和（[3.6 A](#a-折叠)） |
| 并进 routed | DS / Pro 的 stream 档（#6–#8、#10），按 `M` 分档（TUNE 的 `stream_fused_shared`） | 作 expert `E` 的 ⌈M/BM⌉ 个块并进流式 Gate/Up 与 Down，没有侧流（[3.6 C](#c-并进-routedstream-档)） |
| 折叠 · Down 进 `Down_tp` | Pro AR 的 #11（M ≥ 8192）、DS AR 的 #11（M ≥ 8192）（TUNE 的 `shared_in_downtp_min_m`） | Gate/Up 与中间步同折叠；shared Down 不单独发 GEMM，改作 `Down_tp` 每列块的 C_s 任务（[3.6 A](#a-折叠) Ⓓ、[3.4 D](#d-prefill) Ⓢ） |
| 本地 | DS DP 的 #12（`M_r` ≥ 865，不建 H 切的层 ≥ 705）、Pro DP8 的 #12（`M_r` ≥ 353） | 每卡用完整的 shared 权重只算本卡 `M_r` 行，在侧流上与入口并行，只进 home 卡的求和（[3.6 B](#b-本地)） |

#### A. 折叠

- **用在哪**：#6–#8、#10–#12 中 DS / MTP / Pro 的 shared 分支（DS 与 Pro DP 的 #12 走 [3.6 B](#b-本地)），标签 `shared_fold_gemm_gateup` → `shared_fold_mid` → `shared_fold_gemm_down`。
- **输入 → 输出**：`xq` FP8 `[M, H]`、`xs`、shared 的 FP8 权重与路由权重 → `routes` 末 `M` 行的 bf16 shared 结果，`loc` 末槽列指向它。
- **任务划分**：

  | 变体 | 用在哪 | 每 CU 几个 WG（受什么限） | 寄存器 → 每 SIMD 最多几个 wave | LDS / WG | WG tile | wave 数 | wave / SIMD（每个 WG → 满载） | 排布 | 每个 wave 管什么 |
  |---|---|---|---|---|---|---|---|---|---|
  | `shared_fold_gemm_gateup` / `shared_fold_gemm_down`（aiter 的 preshuffle GEMM） | #6–#8、#10–#12 的 shared | 随 tile（占用没有单独导出） | 没有单独导出 | 没有单独导出 | tile_m × tile_n，按行数选：`K` ≥ 2048 时小 M 16 × 64、大 M 64 × 128（DS 的 Gate/Up 从 4096 行起 64 × 192） | 4（tile_n 32 时 2） | 没有单独导出 | 1×4 | 沿列 tile_n/4 列 |
  | `shared_fold_mid`（中间步） | 同上 | 8（wave 上限） | 41–60 → 8 | 0 | ≤ 512 行时 4 行，更多时 16 或 32 行（整行） | 4 | 1 → 8 | 4×1 | ≤ 512 行时一行；更多时 4 或 8 行，每行 16 或 8 个 lane |

  - grid = ⌈行数 / tile_m⌉ × ⌈列数 / tile_n⌉（每个 GEMM；行多时分段发，见本节折叠）；中间步 grid = ⌈行数 / 每 WG 行数⌉。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | DS Gate/Up M1152（N1152，64 × 128 的 tile；MI308X，80 个 CU） | 18 × 9 | 162 | 2 | 刚过一轮（160 个位置），所以实际换下一行的 tile |
  | 同上，48 × 192 的 tile | 24 × 6 | 144 | 2 | 一轮 |
  | `shared_fold_mid` M256（一个 wave 一行） | 64 | 64 | 8 | 一轮 |

  - 中间步做 `SiLU(gate)·up`、量化、乘路由权重。
- **数据放置**：中间步不用 LDS；它写的 FP8 `mid` 行宽补零到 128 的倍数（`I` 576 为 640，补的列写 0），Down 的 K 取这个宽度，与加载时同样补零的 shared Down 权重对齐。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；kernel 之间的发射顺序；同一条流上按序执行）：

```text
主流：前端 → 记事件 → routed Gate/Up → 行量化 → Down → 等侧流 → 求和 kernel
侧流：（主流发出 routed Gate/Up 之后才发）等事件 → shared Gate/Up GEMM → 中间步 → shared Down GEMM
      （写 routes 末 M 行与 loc 末槽列）
```

记号：`→` 同一条流上的先后；「记事件」/「等事件」= 主流在前端之后记、侧流第一个 kernel 之前等；「等侧流」= 主流等侧流做完（汇合）。

<table>
<thead><tr><th>变体</th><th>用在哪</th></tr></thead>
<tbody>
<tr><td>stream 档，求和 kernel 之前汇合</td><td>#6–#8（<code>moesum_lamport</code> / <code>reduce_flag</code> 之前）</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS / MTP / Pro（#6–#8） · 主路径</summary><pre>主流：前端 → 记事件 → routed Gate/Up → 行量化 → Down → 等侧流 → 求和 kernel
侧流：（主流发出 routed Gate/Up 之后才发）等事件 → shared Gate/Up GEMM → 中间步 → shared Down GEMM
      （写 routes 末 M 行与 loc 末槽列）</pre></details></td></tr>
<tr><td>stream 档，<code>Down_tp</code> 之前汇合</td><td>#10（<code>Down_tp</code> 要读 shared 行）</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS / MTP / Pro AR（#10） · 主路径 + Ⓐ Down_tp 前汇合</summary><pre>主流：前端 → 记事件 → routed Gate/Up → 行量化 → 等侧流 → Down_tp → gather ◀Ⓐ
侧流：（主流发出 routed Gate/Up 之后才发）等事件 → shared Gate/Up GEMM → 中间步 → shared Down GEMM
      （写 routes 末 M 行与 loc 末槽列）</pre></details></td></tr>
<tr><td>prefill 档，不开侧流</td><td>#11、#12（DS 与 Pro DP 的 #12 除外）</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS / MTP / Pro AR（#11） · 主路径 + Ⓑ 主流串行</summary><pre>主流：前端 → shared Gate/Up GEMM → 中间步 → shared Down GEMM（写 routes 末 M 行与 loc 末槽列） ◀Ⓑ
      → routed Gate/Up → 行量化 → Down_tp → gather ◀Ⓑ</pre></details><details><summary>完整流程 · DS / MTP DP（#12） · 主路径 + Ⓑ 主流串行 + Ⓒ 只等不拷</summary><pre>主流：前端 → shared Gate/Up GEMM → 中间步 → shared Down GEMM（写 routes 末 M 行与 loc 末槽列） ◀Ⓑ
      → routed Gate/Up → 行量化 → Down_tp → wait ◀ⒷⒸ</pre></details></td></tr>
<tr><td>prefill 档，shared Down 进 <code>Down_tp</code></td><td>Pro AR 的 #11（M ≥ 8192）、DS AR 的 #11（M ≥ 8192）</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · Pro / DS AR（#11，M ≥ 8192） · 主路径 + Ⓑ 主流串行 + Ⓓ Down 进 Down_tp</summary><pre>主流：前端 → shared Gate/Up GEMM → 中间步（写 a2 / ms 末 M 行与 loc 末槽列） ◀Ⓓ
      → routed Gate/Up → 行量化（写 a2 / ms 前 M·TOPK 行）→ Down_tp（每列块的 C 后接 C_s，写 routes 的 shared 行）→ gather ◀Ⓓ</pre></details></td></tr>
</tbody>
</table>

<details><summary>Ⓐ Down_tp 前汇合 · AR 的 #10：主流发完行量化就等侧流，再发 Down_tp 与 gather（Down_tp 要读 shared 行）</summary>

```diff
- 主流：前端 → 记事件 → routed Gate/Up → 行量化 → Down → 等侧流 → 求和 kernel
+ 主流：前端 → 记事件 → routed Gate/Up → 行量化 → 等侧流 → Down_tp → gather
```

</details>

<details><summary>Ⓑ 主流串行 · prefill 档的 #11、#12：不开侧流，shared 三步在主流上排在前端之后、routed Gate/Up 之前</summary>

```diff
- 主流：前端 → 记事件 → routed Gate/Up → 行量化 → Down → 等侧流 → 求和 kernel
- 侧流：（主流发出 routed Gate/Up 之后才发）等事件 → shared Gate/Up GEMM → 中间步 → shared Down GEMM
-       （写 routes 末 M 行与 loc 末槽列）
+ 主流：前端 → shared Gate/Up GEMM → 中间步 → shared Down GEMM（写 routes 末 M 行与 loc 末槽列）
+       → routed Gate/Up → 行量化 → Down_tp → gather
```

</details>

<details><summary>Ⓒ 只等不拷 · DP 的 #12：Down_tp 之后的末个 kernel 是 down_rs_wait（只等、不拷）</summary>

```diff
~ 「Down_tp → gather」→「Down_tp → wait」
```

</details>

<details><summary>Ⓓ Down 进 Down_tp · Pro AR 的 #11（M ≥ 8192）、DS AR 的 #11（M ≥ 8192）：中间步把 FP8 结果与 scale 写进 a2 / ms 的末 M 行、不发 shared Down GEMM；Down_tp 每列块在 routed 的 C 之后多 ⌈M/64⌉ 个 C_s 任务算 shared Down，写 routes 的 shared 行（3.4 D Ⓢ）</summary>

```diff
- 主流：前端 → shared Gate/Up GEMM → 中间步 → shared Down GEMM（写 routes 末 M 行与 loc 末槽列）
-       → routed Gate/Up → 行量化 → Down_tp → gather
+ 主流：前端 → shared Gate/Up GEMM → 中间步（写 a2 / ms 末 M 行与 loc 末槽列）
+       → routed Gate/Up → 行量化（写 a2 / ms 前 M·TOPK 行）→ Down_tp（每列块的 C 后接 C_s，写 routes 的 shared 行）→ gather
```

</details>

- **关键设计**：shared 当作多一条路由写进 `routes`，由 routed 的求和一并加，不另做跨卡求和；矩阵乘都用现成 GEMM，本目录只写中间步（自写 Down 整层大 M 只快 1–3%，见折叠）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

**什么时候不算**：只有 token 的第一个 routed id ≥ 0 且末槽列是 `E` 时才算（ATOM 约定）；padding 行连 shared 一起丢掉，丢掉的不读权重，折叠时那一行写 +0。槽对 + shared wave 形态里，shared 的 `mid` 与 routed 一起行量化。

**权重的 scale**：shared 的 FP8 权重给的是 32 × 32 或 128 × 128 块的 E8M0 scale 时（128 块先把每块的码铺到它的 16 个 32 块上，因子相同；行列须是块长的倍数），加载时折成每行一个 2 的幂 scale（能把本行最大值放进 E4M3FN 的最小 2 的幂），元素按它重新舍入。
- 比本行最大块小的块指数下移、落进次正规数时多舍入一次：真实 shared expert 的相对 L2 误差约 1e-7。
- 与 FP4PTPC@97cc9b32 对主干层 shared 的折法逐字节相同。

**三种形态为什么这样分**（实测，提交信息）：
- 混合：不为 shared 另起 kernel：DS AR M4 混合是折叠的 0.91×（DP `M_r` 1 0.95×）。
- 槽对 + shared wave：混合的 wave 数随工作量涨：DS M4 混合是槽对的 1.02×（1.4）；M5–7 是折叠的 0.96–1.00×（MI308X；MI300X 上混合更快，DS 不用槽对，1.4）。
- 折叠：stream / prefill 的 routed kernel 不认 shared；把 shared 并进 stream 档 routed kernel 评估过：DS M16 只快约 1.5%、多约 700 行，没做。

**折叠什么时候算**：
- stream 档在侧流上：前端（DP 是排序）发完后侧流等主流（记一个事件），三个 kernel 在主流发出 Gate/Up 之后才发到侧流——主流的 Gate/Up 不会排到侧流后面（0.89–1.00×，对先发 shared）。
- #6–#8 里它与 Gate/Up、行量化、Down 并行，在求和 kernel 前汇合；#10 在 `Down_tp` 前汇合（X 要读 shared 行），只与 Gate/Up、行量化并行。
- graph 重放下一次分叉 + 汇合约 8 µs：stream 档用侧流是串行的 0.96–1.03×。
- 侧流要与主流在不同的硬件队列上才并发：HIP 在一条流第一次 launch 时把它绑到（默认 4 个）硬件队列里用得最少的一个，
  与主流同队列时侧流排在主流后面，等于串行（推断：最多慢约 4%，即上一条的收益）；层不控制这一点，进程里先建的流多时可能撞上。
- bench 因此在起池时先在主流、本实现与对照的副流上各 launch 一次（各占一个队列）并自检并发；修正前对照的 shared 侧流在全量 bench 里与主流同队列，比单跑慢 2–22%（bench 注释）。
- prefill 档不开侧流（1.00–1.02×）。

**三步的细节**：
1. `shared_fold_gemm_gateup`：gfx942 上没有为这些形状调过的 CK 配置，preshuffle GEMM 更快；输入直接复用 routed 的 `xq`、`xs`，出 bf16 的 gate、up；行很多时分段，让每段输入放得进 MALL。
   - tile 按行数自选，多数快过 CK 的默认 kernel：N1152 M256 13.0 对 22.2 µs。
   - 刚过一轮 64 × 128 的 tile 时（N1152 M1152：162 个 tile 对 160 个位置）换 48 行的 tile（N 是 192 的倍数时再加宽到 192 列）：整层 0.98–0.99×。
   - DS 从 M4096 起另配更宽的 tile：GEMM 本身 0.91–0.97×，逐位相同。
   - 约束：这个 GEMM 每个线程用一次 16 B 的读把 A tile 搬进 LDS（128 或 256 个线程）；A tile 不足「线程数 × 16」字节时会多搬 tile 以外的行，写进另一级 LDS 缓冲，而别的 wave 可能还在读它。
   - 实测：4 wave、16 行 × 128-K 的 tile 与别的 kernel 共用 CU 时偶发 8 × 16 的输出块出错；所以只选够大的 tile。
   - 分段按字节：每段输入 ≤ 200 MiB（放得进 256 MB 的 MALL），行数 = 200 MiB ÷ `H`（`H` 5120 为 40960 行，7168 为 29257 行），各段等分：`H` 5120 时到 40960 行每 1000 行 26.3 µs，57344 行起 32.2 µs。Down 每段 65536 行（再分小不更快）。
2. `shared_fold_mid`：≤ 512 行一个 wave 一行（延迟最短），更多时 8 或 16 个 lane 一行（字节相同）；不用 LDS。

   ```text
   读 token 的首个 routed id、末槽列 id 与路由权重 → 这行算不算 shared
   | 发读这一行的 gate、up（bf16）
   → 等 → 逐值（限幅）SiLU(gate)·up，不算的行置 0 → 行最大值 → scale
   → 量化（一个 wave 一行：逐值除法；多 lane 一行：倒数 + 2 次修正，有一行不在快路径范围就整个 wave 逐值除法）
   → 写 FP8 行（补零的列写 0）→ 每行第 0 个 lane：写 scale × 路由权重、loc 末槽列（不算的行写 −1）
   ```

   - 每 lane 最多 5 段 8 个值：`I ≤ 320` 用 8 个 lane，到 640 用 16 个（`I` 576 在 80 个槽里空 8 个）。
   - 一个 wave 一行时逐值做除法，多 lane 一行时经倒数（字节相同）：`I` 576 M256 3.6 对 4.8 µs、M1000 6.6 对 5.0 µs（一个 wave 一行对 16 个 lane 一行）。
3. `shared_fold_gemm_down`：同一个 preshuffle GEMM，K 取 `mid` 补零后的行宽（`I` 576 为 640）；tile 按行数自选，没有另调。
   - 试过自写 Down（只读真实的 `I`；每 lane 写 16 B 且与后面列的 MFMA 交叠；大 M 另有常驻乒乓版）：Down 本身是 preshuffle 的 0.84–0.86×（`I` 576 M1024–4096），输出逐位相同。
   - 但折到整层只快 1–3%：≥ 4096 行时用它的整层耗时是现在的 0.968–0.990×（MTP，最低是 DP `M_r` 8192）、0.981–0.994×（DS）；为省约 700 行不用。

**Down 进 `Down_tp`（Ⓓ，Pro AR M ≥ 8192）**：shared Down 复用 prefill Down 的计算体（3.4 D Ⓢ），B 直读 FP8、不解码，排在每列块 routed 的 C 之后，X 等的完成计数跟着变大；不加侧流、不加跨流等待。
- 同窗臂（b = 单独的 shared Down GEMM、s = C_s，各 3 轮，8 卡 MI300X，慢卡中位）：整层 M16384 4693.8 → 4539.9 µs（0.967×）、M32768 9388.0 → 8793.7 µs（0.937×）；`Down_tp` 2512 → 2539 µs（+27 µs，吃下 184 µs 的 GEMM）、5319.5 → 5097.6 µs（−222 µs）；TFLOPS（routed + shared Down）215 → 249（9.5% / 21.9%）、204 → 248（9.5% / 21.8%）；XGMI 23.4 → 23.2、22.1 → 23.1 GB/s/链路（占可达 56% / 55%）。
- 为什么从 M8192 开：先导实验（Down_tp 每列块多算 1/6 的 C）在 M4096 / 8192 让 `Down_tp` 变长 131 / 98 µs（受 C 限，比省下的 GEMM 还多），M16384 / 32768 +24 / −192 µs，先只开 M ≥ 16384；`M ≤ 8192` 的 X / Y 后移（3.5 D）之后再测（同窗 ×3）：整层 M8192 0.988×、M4096 1.000×，界改 8192（M8192 这一档的寄存器、LDS 与 M16384 相同）。
- 单卡只跑列块 0 的 C：M16384 106.9 → 119.1 µs，C_s 每列块（512 列）12.2 µs，约 528 TFLOPS 等效（GEMM 492）；shared 行对 f32 参考 calc_diff 1.3e-6、误差 2.8e-3·max|ref|（M16400 末块不满同样）。
- DS（8 B 布局）：同窗臂（b = 单独的 shared Down GEMM、n = C_s，各 3 份，4 卡 MI300X，慢卡中位）：整层 M4096 1391.7 → 1431.4 µs（1.029×，`Down_tp` 受 C 限，界取 8192）、M8192 2509.9 → 2421.3 µs（0.965×）、M16384 4801.2 → 4609.3 µs（0.960×）、M32768 9397.0 → 9022.1 µs（0.960×）；上界（只计时、不算 shared Down 的错输出臂）是 0.966 / 0.964 / 0.965×，基本拿满。8 B 版的权重读平铺提前 3 个 K 步：照 16 B 版提前整个列步要 260 个寄存器 + 4 个 AGPR（每 SIMD 掉到 1 个 wave），平铺后 232 → 2，与 routed 同档。
- 逐位：对单独 GEMM 不再逐位相同（K 序、平局远离 0 的舍入不同），在 FP32 判据内；AR 各卡逐位、两次调用逐位不变。

</details>

#### B. 本地

- **用在哪**：Pro DP8 prefill 档（#12，`M_r` ≥ 353）与 DS DP prefill 档（`M_r` ≥ 865，不建 H 切的层 ≥ 705）的 shared，标签 `a8w4_row_quant_fp8`（主流、入口之前）→ `a8w4_quant_ag_pq` → `shared_local_fork` → `shared_local_gemm_gateup` → `shared_local_mid` → `shared_local_gemm_down`，`down_prefill_bm64_rs` 之前 `shared_join`；DS DP 的 H 切档（`M_r` ≥ 1409，Ⓗ）`shared_local_gemm_down` 挪到 `lm_tiles` 之后（前面多一个 `shared_local_after`），`shared_join` 挪到 `hsplit_y` 之前。
- **输入 → 输出**：本卡 `x` bf16 `[M_r, H]` 与本卡路由、完整的 shared 权重（FP8 w1 `[2·I_s, H]`、w2 `[H, I_s]`，每行一个 f32 scale：Pro 6144 × 7168、7168 × 3072；DS 4608 × 5120、5120 × 2304，即 4 张卡各 576 的 `I` 切片拼成）→ `routes` 末 `M_r` 行的 bf16 shared 结果；`loc` 末槽列：本卡 token 指向这些行、其余 −1。
- **任务划分**：

  | 变体 | 用在哪 | 每 CU 几个 WG（受什么限） | 寄存器 → 每 SIMD 最多几个 wave | LDS / WG | WG tile | wave 数 | wave / SIMD（每个 WG → 满载） | 排布 | 每个 wave 管什么 |
  |---|---|---|---|---|---|---|---|---|---|
  | `row_quant_fp8`（本卡 `x`，`H` 7168 bf16；主流，写进 inbox 的本卡槽） | #12 的本地 shared 与入口 | 3（寄存器） | 136 → 3 | 0 | 4 行 × 整行 | 4 | 1 → 3 | 4×1 | 一行（每 lane 14 个 16 B 块） |
  | `shared_local_gemm_gateup`（preshuffle GEMM，N 6144、K 7168） | 同上 | 随 tile（没有单独导出） | 没有单独导出 | 没有单独导出 | `M_r` < 1024 按折叠的自选规则（≤ 512 行 64 × 128 × 512，其后 64 × 128 × 256）；≥ 1024 行 128 × 192 × 128 | 4 | 没有单独导出 | 1×4 | 沿列 tile_n/4 列 |
  | `shared_local_gemm_down`（同上，N 7168、K 3072） | 同上 | 同上 | 同上 | 同上 | 同上（DS 的 K 2304 不是 512 的倍数：< 1024 行 64 × 128 × 128，其后 128 × 128 × 128） | 4 | 同上 | 1×4 | 同上 |
  | `shared_local_mid`（`shared_fold_mid` 的一个 wave 一行版，`I` 3072） | 同上 | 3（寄存器） | 131 → 3 | 0 | 4 行 × 整行 | 4 | 1 → 3 | 4×1 | 一行（每 lane 6 段 8 个值） |

  - grid = ⌈`M_r` / tile_m⌉ × ⌈N / tile_n⌉（每个 GEMM）；`row_quant_fp8` 与中间步 grid = ⌈`M_r`/4⌉。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Gate/Up GEMM `M_r` 4096（128 × 192 的 tile；MI300X，304 个 CU） | 32 × 32 | 1024 | 没有单独导出 | 1024 个 WG 对 304 个 CU |
  | 中间步 `M_r` 4096 | 1024 | 1024 | 3 | 约 1.1 轮 |

  - 标签里哪些是标记：`last_path` 里的 `shared_local_fork`、`shared_local_after`、`shared_join`（还有 decode 档的 `shared_mixed`、折叠的 `shared_fork`、H 切末尾不带前缀的 `hsplit_y`）是层在发 kernel 时记的事件或分支，不是 kernel：fork = 侧流等主流记的事件（随后发侧流链），after = 侧流再等主流切完行 tile 后记的事件（H 切档），join = 主流等侧流（汇合），`shared_mixed` = shared 已作末槽列并进 decode 的两个 kernel，`hsplit_y` 记在 `a8w4_hsplit_y` 之后（代码没有注释它另有什么用）。上表各行都是 kernel（两个 GEMM 是 aiter 的 FP8 preshuffle GEMM）。

- **数据放置**：权重在 `set_weights` 时由各卡的切片 all-gather 拼成（w1 按各卡 gate 行、再各卡 up 行排，与切片同布局；w2 沿 K 拼接后每行重折成一个 2 的幂 scale，K 补零到 128 的倍数），切片也留着给 decode 档与 stream 档的折叠用，每卡每层多 66 MB；中间步不用 LDS。
- **流水线**（图例见 [3.1 A](#a-dp-入口)；kernel 之间的发射顺序）：

```text
主流：本卡 x 行量化（写 inbox 本卡槽）→ 记事件 → quant_ag_pq（直写，16 个 WG；本卡行只推送）→ 排序（不写 loc 末槽列）
      → routed Gate/Up → 行量化 → 等侧流 → Down_tp → wait
侧流：（主流发出 quant_ag 之后、排序之前发）等事件 → loc 末槽列置 −1 → shared Gate/Up GEMM（读 inbox 本卡槽）
      → 中间步（写本卡 token 的 loc 末槽列）→ shared Down GEMM（写 routes 末 M_r 行）
```

记号：`→` 同一条流上的先后；「记事件」/「等事件」= 主流在本卡行量化之后、入口之前记，侧流第一个 kernel 之前等，所以侧流与入口同时开始；「等侧流」= 汇合。

<table>
<thead><tr><th>变体</th><th>用在哪</th></tr></thead>
<tbody>
<tr><td>本地</td><td>Pro DP8 的 #12（<code>M_r</code> 353–2048）；DS DP 的 #12（<code>M_r</code> 865–1408，不建 H 切的层 705 起；入口的 x 走 SDMA，3.1 A）同一流程</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · Pro DP8 / DS DP（#12） · 主路径</summary><pre>主流：本卡 x 行量化（写 inbox 本卡槽）→ 记事件 → quant_ag_pq（直写，16 个 WG；本卡行只推送）→ 排序（不写 loc 末槽列）
      → routed Gate/Up → 行量化 → 等侧流 → Down_tp → wait
侧流：（主流发出 quant_ag 之后、排序之前发）等事件 → loc 末槽列置 −1 → shared Gate/Up GEMM（读 inbox 本卡槽）
      → 中间步（写本卡 token 的 loc 末槽列）→ shared Down GEMM（写 routes 末 M_r 行）</pre></details></td></tr>
<tr><td>本地，侧流量化</td><td>Pro DP8 的 #12（<code>M_r</code> ≥ 2049）：TUNE 的 <code>dp_shared_preq</code> 关（DS 不走：x 走 SDMA 的 prefill 档全部先量化）</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · Pro DP8（#12，侧流量化） · 主路径 + Ⓐ 侧流量化</summary><pre>主流：记事件 → quant_ag（直写，16 个 WG）→ 排序（不写 loc 末槽列） ◀Ⓐ
      → routed Gate/Up → 行量化 → 等侧流 → Down_tp → wait
侧流：（主流发出 quant_ag 之后、排序之前发）等事件 → loc 末槽列置 −1 → 本卡 x 行量化 → shared Gate/Up GEMM ◀Ⓐ
      → 中间步（写本卡 token 的 loc 末槽列）→ shared Down GEMM（写 routes 末 M_r 行）</pre></details></td></tr>
<tr><td>本地 · H 切</td><td>DS DP 的 #12（<code>M_r</code> ≥ 1409，H 切档，3.5 E）</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · DS DP（#12，H 切档） · 主路径 + Ⓗ H 切档：shared Down GEMM 等切行 tile、Y 前汇合</summary><pre>主流：本卡 x 行量化（写 inbox 本卡槽）→ 记事件 → x 全收集与入口（3.5 E）→ 排序（不写 loc 末槽列） ◀Ⓗ
      → routed Gate/Up → 切行 tile → 记事件 2 → 每个列组 [Down C → X → 推送] → 等侧流 → Y ◀Ⓗ
侧流：（主流发出 quant_ag 之后、排序之前发）等事件 → loc 末槽列置 −1 → shared Gate/Up GEMM（读 inbox 本卡槽）
      → 中间步（写本卡 token 的 loc 末槽列）→ 等事件 2 → shared Down GEMM（写 routes 末 M_r 行） ◀Ⓗ</pre></details></td></tr>
</tbody>
</table>

<details><summary>Ⓗ H 切档：shared Down GEMM 等切行 tile、Y 前汇合 · DS DP 的 #12（`M_r` ≥ 1409）：routed 链换成 H 切（3.5 E）；shared Down GEMM 等主流切完行 tile 才发、与 Down C0 同时放行（不再夹在 Gate/Up 与 C0 之间），汇合挪到 Y 前</summary>

```diff
- 主流：本卡 x 行量化（写 inbox 本卡槽）→ 记事件 → quant_ag_pq（直写，16 个 WG；本卡行只推送）→ 排序（不写 loc 末槽列）
-       → routed Gate/Up → 行量化 → 等侧流 → Down_tp → wait
+ 主流：本卡 x 行量化（写 inbox 本卡槽）→ 记事件 → x 全收集与入口（3.5 E）→ 排序（不写 loc 末槽列）
+       → routed Gate/Up → 切行 tile → 记事件 2 → 每个列组 [Down C → X → 推送] → 等侧流 → Y
  侧流：（主流发出 quant_ag 之后、排序之前发）等事件 → loc 末槽列置 −1 → shared Gate/Up GEMM（读 inbox 本卡槽）
-       → 中间步（写本卡 token 的 loc 末槽列）→ shared Down GEMM（写 routes 末 M_r 行）
+       → 中间步（写本卡 token 的 loc 末槽列）→ 等事件 2 → shared Down GEMM（写 routes 末 M_r 行）
```

- 不变量：侧流写 `routes` 的 shared 行与 `loc` 末槽列；Y 之前主流的 kernel 两者都不读（X 只读 `loc` 的 routed 槽），所以 Y 是第一个要等侧流的 kernel。
- 输出契约：`routes` 是 bf16 `[rows + M_r, H]`（rows = 排序行数）；H 切的 Down C 只用它开头的 rows·`H`/4 个元素、看成 `[rows, H/4]`；侧流的 shared Down GEMM 写 `routes[rows : rows + M_r]`（`[M_r, H]`，整 `H` 宽、按本卡 token）；Y 把这一段当 shared，按 token t、列 q·`H`/4 + c 读（3.5 E）；`loc` 末槽列由侧流的中间步写，X 不读。

</details>

<details><summary>Ⓐ 侧流量化 · Pro DP8 的 #12（`M_r` ≥ 2049）：主流不先量化，入口用 quant_ag（直写）自己量化；本卡 x 行量化是侧流链的第一步</summary>

```diff
- 主流：本卡 x 行量化（写 inbox 本卡槽）→ 记事件 → quant_ag_pq（直写，16 个 WG；本卡行只推送）→ 排序（不写 loc 末槽列）
+ 主流：记事件 → quant_ag（直写，16 个 WG）→ 排序（不写 loc 末槽列）
        → routed Gate/Up → 行量化 → 等侧流 → Down_tp → wait
- 侧流：（主流发出 quant_ag 之后、排序之前发）等事件 → loc 末槽列置 −1 → shared Gate/Up GEMM（读 inbox 本卡槽）
+ 侧流：（主流发出 quant_ag 之后、排序之前发）等事件 → loc 末槽列置 −1 → 本卡 x 行量化 → shared Gate/Up GEMM
```

</details>

- **关键设计**：shared 不再按 `I` 切到各卡、每卡算全部 `M` 行，而是每卡用完整权重只算本卡 `M_r` 行：运算量相同，但输入只要本卡的 `x`，整条链能从入口之前开始、藏在入口下面；只进 home 卡的求和（别的卡对这些 token 的 `loc` 末槽列是 −1）。本卡行只量化一次：主流在入口之前写进 inbox 的本卡槽（与入口量化的字节相同），入口只推送、侧流直接读（TUNE 的 `dp_shared_preq`，按 W·`M_r` 分档：Pro `M_r` ≤ 2048、DS `M_r` ≤ 2048 与 > 4096，DS 的 x 走 SDMA 的批次（prefill 档全部）也先量化；其余仍由侧流自己量化，Ⓐ）。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

**本卡行只量化一次**：原先侧流链的第一步是本卡 `x` 的行量化，与入口争 CU / 带宽，单跑几微秒的活拉长到 26–66 µs（逐 kernel 表），整条链因此溢出入口窗口、挤着 routed Gate/Up 跑；现在主流先量化（入口晚开始这么久）、入口只推送、侧流链早约 30 µs 开始。同窗臂（b = 侧流自己量化、n = 主流先量化，各 3 份）：Pro `M_r` 512 / 1024 / 2048 / 4096 0.985 / 0.986 / 0.981 / 1.016×；DS 1024 / 2048 / 4096 / 8192 1.001 / 0.991 / 1.020 / 0.979×（3 份方向一致）。慢的点不开（`dp_shared_preq` 分档，档界取测点）；DS 4096 慢、8192 快的原因没有拆。没开的档见 Ⓐ。

**整层**（同窗 A/B 两遍，对起点行为 = 折叠 + 拷贝入口；括号是只开入口直写的同次）：`M_r` 353 0.969 / 0.971×（1.000 / 0.999），512 0.966 / 0.965×（1.003 / 1.000），1024 0.914 / 0.929×（0.990 / 1.011），2048 0.930 / 0.929×（0.973 / 0.991），4096 0.892 / 0.875×（0.979 / 0.965）。

**时间线**（rocprofv3 kernel trace，0 号卡 5 次调用的中位，从入口开始计）：
- `M_r` 4096：入口 0–1051 µs；侧流 6–896 µs（行量化 134、Gate/Up GEMM 473、中间步 65、Down GEMM 243 µs）；主流的排序在入口结束时开始，入口这段的关键路径 = 入口本身（串行是 1931 µs）。
- `M_r` 1024：入口 0–222 µs；侧流的 Gate/Up GEMM 到 255 µs 结束（晚于入口 33 µs，与排序、routed Gate/Up 并行）；中间步 131 个寄存器（每 SIMD 3 个 wave），挤不进 routed Gate/Up 占着的 CU，等到它快结束才跑完；Down_tp 为汇合多等约 16 µs。

**两个 GEMM**：单卡单跑 `M_r` 4096：Gate/Up 355 µs、1016 TFLOPS（占峰值 38.9% / 占可达 89.5%），Down 175 µs、1031 TFLOPS（39.4% / 90.8%）；`M_r` 1024：812 / 707 TFLOPS（31.1% / 71.5%、27.0% / 62.3%）。整层里（逐 kernel 模式，与入口重叠）`M_r` 4096 为 748 / 625 TFLOPS（28.6% / 65.9%、23.9% / 55.1%），`M_r` 1024 为 437 / 469（16.7% / 38.5%、17.9% / 41.3%）。折叠同次 `M_r` 4096：Gate/Up 两段共 451 µs、约 800 TFLOPS（30.6% / 70.5%），中间步 25 µs，Down 366 µs、493 TFLOPS（18.9% / 43.4%；N 7168、K 只有 384），串行共 843 µs、全露在关键路径上。

**为什么只在 prefill 档**：stream 档（`M_r` ≤ 352）的 routed kernel 受读权重的带宽限，本地化每次多读 58 MB 完整权重、侧流还与它们争带宽：对折叠 `M_r` 32–256 慢 2–7%（1.018–1.066×），352 才快 2%（0.977–0.979×）；交叉点在 256 与 352 之间，没有更细的测点，取档界。

**H 切档的 shared Down GEMM（Ⓗ，MI300X）**：入口提速后常驻 Gate/Up 一开始就占满全部 CU，中间步被饿到 Gate/Up 结束，原先 Down GEMM 紧跟中间步、主流在 Down 循环前等侧流，GEMM 整段夹在 Gate/Up 与 C0 之间：Gate/Up 结束到 C0 开始 104 / 150 / 260 µs（`M_r` 2048 / 4096 / 8192，bench 逐次中位，最慢卡）。Ⓗ 让 GEMM 与 C0 一起在切行 tile 之后放行，汇合挪到 Y 前（Y 之前没有 kernel 读 shared 行），这段空隙降到 12 / 15 / 22 µs；GEMM 的 CU 时间一部分落进 C0（+21 / +42 / −6 µs），8192 另有一段落进 C1（+186 µs，down_lm 按 WG 静态分项，晚上卡的 WG 拖整个 kernel），整次调用 −58 / −89 / −129 µs（−2.8 / −2.6 / −2.1%）。同进程 3 份配对（两个进程窗）÷ 原排法：bench `M_r` 1536 / 2048 / 4096 / 8192 为 0.991–0.992 / 0.984–0.993 / 0.987–0.997 / 0.985，背靠背 0.997–0.998 / 0.988–0.992 / 0.993 / 0.990–0.993，能量 0.991–0.995 / 0.985–0.988 / 0.995 / 0.990–0.994；输出逐位不变。上界（侧流不发 Down GEMM，输出不对）bench 0.965–0.968，Ⓗ 拿到约四成到八成。
试过不行的（同进程 3 份配对 ÷ 原排法，bench `M_r` 4096 / 8192）：只挪汇合、GEMM 仍紧跟中间步 1.003 / 0.994（GEMM 在 Gate/Up 尾巴就占卡，C0 晚上卡）；GEMM 等 C0 完 0.996 / 0.990；等 X0 完 1.015 / 1.025、等 C1 完 0.999 / 0.994（拖住常驻的 C1 或出口）；routed Gate/Up 等整条 shared 链 1.009 / 0.999；GEMM 前在侧流空转 20000 / 60000 周期（让 C0 先上卡）与 Ⓗ 无差别；H 切段放到高优先级流（torch 优先级 −1）：进程里一建高优先级队列，所有臂（包括不用它的）都慢 23–46%，不可用。并进 down_lm 作额外项会改求和次序（输出不再逐位相同），且 shared 权重是 FP8 行 scale、要新解码路径，CU 时间不省，只评估未做。

**细节**：
- 侧流第一个 kernel 等主流在入口之前记的事件：入口与侧流同时开始；侧流各 kernel 在主流发出排序之前发出。
- 入口只用 16 个 WG（3.1 A）：256 个 WG 时侧流在入口占着的 CU 上爬，整层只快 3%。
- 中间步用一个 wave 一行：`I` 3072 一行 384 段 8 个值，16 个 lane 一行时每 lane 24 段、寄存器放不下。
- Down 的权重沿 K 拼了 8 张卡的切片，切片各自的每行 scale 不同，拼后每行重折成一个 2 的幂（E8M0 块折出的切片 scale 本就是 2 的幂，重折只在元素移进次正规数时多舍入一次；其余 float32 比值再舍入一次）。
- 用例：`M_r` 353 的路径（basic）与 DP 规则用例里的 prefill 行（home 卡收的输出与各卡 partial 之和）都按 FP32 参考判（1.4）。
- 精度：bench 的 DP8 prefill 档 calc_diff 3.8e-4、误差 ≤ 3.2%·max|ref|（折叠时约 1.0e-4、2.4%），都在判据内；本地 shared 的 mid 每行 3072 个值共一个 scale（折叠时每卡 384 个值一个），推断是主因，没有单独验证。

</details>

#### C. 并进 routed（stream 档）

- **用在哪**：Pro 与 DS 的 stream 档，按 `M` 分档（TUNE 的 `stream_fused_shared`；DP 按汇集后的 W·`M_r` 行、与 AR 同界，DP 的行才逐位等于 AR 层）：Pro `M` ≤ 256 与 ≥ 833（DP `M_r` ≤ 32 与 ≥ 105）；DS 全部 stream 档。其余 stream 档（Pro `M` 257–832）与 MTP 仍走 [3.6 A](#a-折叠)。标签 `a8w4_gateup_stream_bmB_sh` → `a8w4_row_quant_fp8` → `a8w4_down_stream_bmB_sh`（流式 `Down_tp` 为 `a8w4_down_stream_bmB_ar_sh`；DS DP4 为 `a8w4_gateup_stream_bmB_sh_q` → `a8w4_down_stream_bmB_sh`，3.2 B Ⓠ）。
- **输入 → 输出**：同 routed 的 stream 档；`mid` 多一列（`[M, TOPK+1, I]`），shared 行按排序行写进 `routes`，`loc` 末槽列指向它。
- **任务划分**：前端把 shared 列排成 ⌈M/BM⌉ 个 expert `E` 的块，放在 routed 块之前（第 t 行是 token t；路由权重：算 shared 时取末槽列的权重，否则 0；`loc` 末槽列：算时 t，否则 −1）。块头读到 expert `E` 就换一份计算体，tile、wave 分工与 routed 相同（[3.2 B](#b-stream)、[3.4 C](#c-stream)）；Gate/Up 与 Down（流式 `Down_tp` 除外）的 shared 块按 XCD 取发射号（发射号 x 优先、轮流发给 8 个 XCD；把 shared 的（通道组, 块）对按 XCD 顺序、通道组优先分下去，同一通道组的重读落在 1–2 个 XCD 的 L2 上，原来是 4–8 个）；寄存器括号里是 routed 版。

  | 变体 | 用在哪 | 每 CU 几个 WG（受什么限） | 寄存器 → 每 SIMD 最多几个 wave | LDS / WG | WG tile | wave 数 | wave / SIMD（每个 WG → 满载） | 排布 | 每个 wave 管什么 |
  |---|---|---|---|---|---|---|---|---|---|
  | Gate/Up `_sh` 块 16 / 32 / 64（Pro，16 B 布局） | Pro 上述各档 | 7 / 5 / 4（寄存器，编译时钉在 routed 的占用） | 72 / 86 / 128 → 7 / 5 / 4（72 / 86 / 126；块 16 溢出 4 个、块 64 溢出 1 个寄存器） | 8.1 / 8.1 / 16 KiB | 16 / 32 / 64 行 × 64 个通道，走完整个 K | 4 | 1 → 7 / 5 / 4 | 1×4 | 一个 16 通道的 gate 块与同通道的 up 块；shared 块每 64-K 步两条 16 B 直读、不解码 |
  | Gate/Up `_sh` 块 16 / 32 / 64（DS，16 B 布局） | DS 上述各档 | 6 / 5 / 4（寄存器，编译时钉住：块 16 按 `TUNE` 的 `stream_gateup_waves` 钉 6 个 wave，其余钉在 routed 的占用） | 76 / 依据未记录 / 128 → 6 / 5 / 4（块 16 不溢出、块 64 溢出 1 个；8 B 布局时 72 / 86 / 128 → 7 / 5 / 4，routed 版 70 / 82 / 124，块 64 溢出 4 个） | 同上 | 同上 | 4 | 1 → 6 / 5 / 4 | 1×4 | 同上 |
  | Down `_sh` 块 16 / 32 / 64（Pro） | Pro 上述各档里不带求和的 Down | 20（寄存器）/ 4（LDS）/ 2（寄存器） | 96 / 92 / 250 → 5 / 5 / 2（92 / 88 / 246） | 1.1 / 14.6 / 27.1 KiB | 16 行 × 256 列 / 32、64 行 × 512 列，每对 16 列块走完整个 K | 1 / 4 / 4 | 1 → 5、1 → 4、1 → 2 | 1×1 / 1×4 / 1×4 | 同 routed；shared 块平铺前瞻、逐步钉住（见下面「为什么这样排」） |
  | Down `_sh` 块 16 / 32 / 64（DS） | DS 上述各档里不带求和的 Down | 16（寄存器）/ 3（LDS）/ 1（也受 LDS） | 122 / 120 / 188 → 4 / 4 / 2（116 / 118 / 184） | 1.1 / 20.6 / 39.1 KiB | 同上 | 1 / 4 / 8 | 1 → 4、1 → 3、2 → 2 | 1×1 / 1×4 / 1×8 | 同上 |
  | 流式 `Down_tp` `_sh` 块 16 / 32 / 64（Pro） | Pro TP M ≥ 833 | 1（LDS 撑到 32.5 KiB） | 162 / 162 / 257 + 1 AGPR → 3 / 3 / 1（162 / 162 / 250） | 32.5 KiB | 16 / 32 / 64 行 × 512 列 | 4 | 1 → 1 | 1×4 | 同 routed |
  | 流式 `Down_tp` `_sh` 块 16 / 32 / 64（DS） | DS TP M ≥ 513 | 4（寄存器）/ 3（LDS）/ 1（寄存器，也受 LDS） | 123 / 123 / 346 + 90 AGPR → 4 / 4 / 1（119 / 119 / 341 + 85 AGPR） | 4.1 / 20.6 / 39.1 KiB | 同上 | 4 | 1 → 4 / 3 / 1 | 1×4 | 同 routed |

  - grid = routed 的 grid，y 维（排序块上界）多 ⌈`M`/BM⌉ 个 shared 块；`Down_tp` 的 grid 见 3.5 D（排序块同样多出这些块）。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Pro TP8 M128 Gate/Up（块 32，MI300X，304 个 CU） | (6, 400) | 2400 | 7.9 | 约 1.6 轮 |
  | Pro TP8 M128 Down（块 32） | (14, 400) | 5600 | 4 | 约 4.6 轮 |

- **数据放置**：shared 的 FP8 权重在 `set_weights` 时按 routed 解码后的操作数顺序另排一份（每卡 Pro 5.5 + 2.75 MB、DS 5.9 + 2.9 MB）：每个 64-K 步每个 lane 两条 16 B 直读，不解码；scale 用 shared 的逐通道 scale。shared 块 ≤ 8 个时 shared 权重非临时读（与 routed 一样只流过），更多时可缓存（每个 shared 块都重读同一份）。
- **流水线**（kernel 之间的发射顺序）：

```text
主流：前端（shared 块排在 routed 块之前）→ Gate/Up（routed 块 + shared 块）→ 行量化（M·(TOPK+1) 行）
      → Down（routed 块 + shared 块）→ 求和 kernel
```

记号：`→` 同一条流上的先后；没有侧流、没有汇合。

<table>
<thead><tr><th>变体</th><th>用在哪</th></tr></thead>
<tbody>
<tr><td>stream 档，求和 kernel 之前</td><td>Pro TP <code>M</code> ≤ 256、DP <code>M_r</code> ≤ 32 与 ≥ 105；DS TP <code>M</code> ≤ 512、DP 全部</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · stream 档，求和 kernel 之前 · 主路径</summary><pre>主流：前端（shared 块排在 routed 块之前）→ Gate/Up（routed 块 + shared 块）→ 行量化（M·(TOPK+1) 行）
      → Down（routed 块 + shared 块）→ 求和 kernel</pre></details></td></tr>
<tr><td>stream 档的 <code>Down_tp</code> 子档</td><td>Pro TP M ≥ 833；DS TP M ≥ 513</td></tr>
<tr><td colspan="2"><details><summary>完整流程 · stream 档的 Down_tp 子档 · 主路径 + Ⓐ Down_tp 子档</summary><pre>主流：前端（shared 块排在 routed 块之前）→ Gate/Up（routed 块 + shared 块）→ 行量化（M·(TOPK+1) 行）
      → Down_tp（routed 块 + shared 块）→ gather ◀Ⓐ</pre></details></td></tr>
</tbody>
</table>

<details><summary>Ⓐ Down_tp 子档 · TP 的大 M：Down 换成流式 Down_tp（shared 块同样并进），之后 gather</summary>

```diff
-       → Down（routed 块 + shared 块）→ 求和 kernel
+       → Down_tp（routed 块 + shared 块）→ gather
```

</details>

- **关键设计**：shared 当作第 `E` 个 expert 的块并进 routed 的流式 kernel；权重预排成 routed 解码后的样子，块体只换掉读权重与解码，激活环、累加与收尾全部复用。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

**上界与实得**：上界臂（错输出、只计时：两个 shared GEMM 都不算）stream 档 Σln Pro 0.685、DS 0.586。并进后 shared 的读不再免费：每个 shared 块都要读一遍整份 shared 权重，⌈M/BM⌉ 块共 ⌈M/BM⌉·|W| 字节（Pro M512 约 88 MB、DS DP `M_r` 512 约 189 MB）。

**逐 kernel**（同窗 b = 折叠、n = 并进，慢卡中位）：
- Gate/Up 多 8–26 µs（等效 7–10 TB/s）；折叠时侧流的 shared GEMM 几乎全藏在 routed Gate/Up 下面。
- Down 多 0.6–13 µs。
- 收益来自折叠的汇合等待：`Down_tp` 子档（折叠要在 `Down_tp` 前等侧流）与小 M。

**怎么读 shared 权重**（同窗 ×2）：shared 块少时非临时读好（Pro M32–256 0.980–0.995×，可缓存读 0.998–1.009×）；块多时可缓存读好（Pro M1024–2048 0.965–0.984×，非临时读 0.983–0.986×；DS 同样）；按 8 块分界。

**按 XCD 发射**（同窗 ×2）：Gate/Up 的 shared 块按 XCD 取发射号后，Pro 15 例几何 0.9903 → 0.9885×、Flash 0.9891 → 0.9844×（DS TP M64 / M256、DP `M_r` 16–64 各快 0.6–1.4%）。Down 的 shared 块同样排（同窗 ×3）：Pro 0.9868 → 0.9860×、Flash 0.9820 → 0.9805×。

**分档**：Pro TP M512（块 32、16 个 shared 块）两种读法都慢约 2%：仍走折叠（侧流把 shared GEMM 藏住了）。DP 与 AR 用同一个界（按批的总行数），DP 的行才逐位等于 AR 层（`test_dp_entry_and_sum_order`）。shared 块按 XCD 发射之前，Pro `M` ≤ 32 与 DS M257–512 并进不划算（DP `M_r` 4 慢约 1%、DS TP M512 持平到慢 1%）；按 XCD 发射之后（同窗 ×3，b = 折叠、f = 并进）：Pro TP M32 0.988×、DP `M_r` 4 0.995×，DS TP M512 0.998×、DP `M_r` 128 0.991×，并进；Pro TP M512 1.018×（DP `M_r` 64 0.994×，同界取折叠）。

**试过不行的**：
- shared 块在发射序里均匀插入：每例慢 1–4%。
- shared 块放最后：Pro 几何均值 1.012×、DS 0.994×，`Down_tp` 子档丢掉收益。
- 每 expert 4 行起就用块 64（shared 块减半）：与块 32 持平。
- Down 的 shared 体按对预取：整对 KB 条读被调度器提前，寄存器 Pro 块 32 88 → 126、DS 118 → 152（每 SIMD 少一个 wave）；改成平铺前瞻、每步加一道调度屏障后回到 routed 水平。

**精度**：shared 的 gate、up 在 f32 里做 SiLU（折叠先舍入成 bf16 GEMM 输出）：同窗臂对 FP32 参考的 diff 约 4e-6（折叠约 8e-5）；AR 各卡逐位、两次调用逐位不变。

</details>

## 4. 资源与占用一览

数字取自当前代码的编译产物（kernel 名省略前缀 `a8w4_`）。gfx942：每 SIMD 512 个寄存器（VGPR + AGPR），8 个一档、最多 8 个 wave；SGPR 每 SIMD 800 个；LDS 每 CU 64 KiB（512 B 一档）。每 CU 同时的 WG = 4 × 每 SIMD wave ÷ 每 WG wave（最多 16 个，单 wave 的 WG 32 个），再受 LDS 限；括号注明限制，不注的受寄存器限，「上限」= 已到 8 个 wave。`Down_tp` 的求和 WG 资源同计算体。

| kernel（形状 / 变体） | 每 WG wave | 寄存器 → 每 SIMD wave | LDS | 每 CU 同时 WG | 提前量 / 在途 |
|---|---|---|---|---|---|
| ① `quant_ag` | 4 | 104 → 4 | 0 | 4 | — |
| ① `quant_ag_head`（DS DP4 #8 块 64 段：直写，只发每行首 1 KiB） | 4 | 105 → 4 | 0 | 4 | — |
| ① `quant_ag_sort` / `quant_ag[_head]_sort_det`（DS DP4 stream 档，排序并进入口） | 4 | 104 / 107 → 4 | 6.8 / 15.8 KiB | 4（确定性排序版也受 LDS） | 推的 WG 同直写；排序 WG 同 `stream_prep` |
| ① `quant_ag_pq_head`（DS DP4 prefill 档全部：x 由 SDMA 全收集，入口只推 scale 与路由，64 个 WG） | 4 | 18 → 8 | 0 | 8（上限） | — |
| ① `xag_order` / `xag_send` / `xag_wait`（DS DP4 的 SDMA x：定序、发包、等齐；`xag_order` 只在 H 切档、`xag_wait` 只在 `Down_tp` 档） | 16 / 4 / 1 | 47 / 30（`Down_tp` 档 32）/ 5 → 8 | 2.1 KiB / 0 / 0 | 全卡各 1 个 WG | x 768 行一段，每段一个 COPY + FENCE |
| ① `stream_sort_det_count` / `stream_sort_det`（DS DP4 #12 H 切的确定性排序，两次 launch） | 4 | 13 → 8 / 133 → 3 | 15.8 KiB | 4（LDS）/ 3（寄存器） | 同 `stream_prep` |
| ① `stream_prep`（DP 的 `stream_sort` 是同一个 kernel）：Qwen / DS、MTP | 4 | 75–76 → 6 / 118 → 4 | 9.8 / 3.8–6.8 KiB | 6（也受 LDS）/ 4 | 下一轮 4096 条路由的读在途 |
| ② `gateup_decode`：Qwen 1 块 / 2 块 | 4 / 8 | 76–78 → 6 | 3.1 / 3.6 KiB | 6 / 3 | 每 wave 先发 6 对 |
| 同上：MTP 混合 / 混合的 DP 版（142 是 DS 8 B 布局时的；DS 现用 16 B 布局，依据未记录） | 4 | 102 → 4 / 142 → 3 | 5.6 KiB | 4 / 3 | 6 对 / 全部先发 |
| ② `gateup_decode_ag`：Pro / DS（都是 16 B 布局） | 4 | 158 / 144（DS 8 B 布局时）→ 3 | 7.6 / 5.6 KiB | 3 | 旗到了全部先发 |
| ② `gateup_stream`：块 16 / 32 / 64 | 4（Qwen TP4 块 16 / 32 为 5） | 65–70 → 7 / 82 → 5（Qwen TP2 78 → 6）/ 126–128 → 4 | 4.1–8.6 / 8.1–8.6 / 16 KiB | 7 / 5（Qwen TP2 6）/ 4（块 64 也受 LDS）；5 wave 的 WG 5 / 4 | 权重提前 5 个 64-K 步；激活两组环 |
| ② `gateup_stream_bm64_sh_ag`（DS DP4 #8 块 64 段，入口并进） | 4 | 128 → 4，溢出 7 个（8 B 布局时 18 个、scratch 每 lane 76 B） | 16 KiB | 4（也受 LDS） | 同块 64；推送 WG 每 wave 2 行在途 |
| ② `gateup_stream_bmB_sh[_ag]_q[_h]`（DS DP4 stream 档，收尾量化 `mid`；`_h` 按 1×128 组写进 H 切落地槽） | 4 | 块 16 / 32 76 / 88（`_h` 86）→ 6 / 5；块 64 + Ⓐ 128 → 4（溢出 7 个，`_h` 4 个） | 同不量化的版本 | 6 / 5 / 4 | 同不量化的版本 |
| ② `gateup_stream_bmB_sh_q_h_ar`（DS TP4 `w2h_only` 层 stream 档：行 scale、按路由写进 4 张卡的落地区） | 4 | 块 16 / 32 / 64：76 / 88 / 128 → 6 / 5 / 4（块 64 溢出 2 个） | 8.1 / 8.1 / 16 KiB | 6 / 5 / 4 | 同不量化的版本；收尾每行 64 B 经 LDS 一次写 4 张卡 |
| ② `gateup_prefill`：4 wave 版 / 持久化版 | 4 / 8 | 128（钉住）→ 4 / 195–201 → 2 | 16 / 32 KiB | 4（也受 LDS）/ 1 | 权重 2 个 K-tile，激活 2（`H ≤ 2560`；有效行数 64 时在阶段后半发）或 1；持久化版跨项提前，每 CU 约 32 条读在途 |
| ② `gateup_lm128_g128`（DS DP4 #12 H 切，默认：大行 tile、取票、按项等 x、收尾按 1×128 组量化） | 8 | 253 → 2 | 40.1 KiB | 1，常驻 | x 包提前 3 段发读、W 提前 2 个 K 块；下一张票在项尾第 68 段取 |
| ② `gateup_prefill_bm64_bn128_tk128_q`（kernel 名 `gateup_prefill_pt_cnt_g128`；DS DP4 #12 H 切、层的 `HSPLIT_GU_LM` 关时：Ⓖ 1×128 收尾量化） | 8 | 219 → 2 | 41 KiB | 1 | 同持久化版（16 B） |
| ② `gateup_prefill_bm64_bn128_tk128_q`（kernel 名 `gateup_prefill_pt_cnt_q`；DS DP4 #12 H 切、`HSPLIT_G128` 也关时：Ⓠ 按块量化） | 8 | 235 → 2 | 32 KiB | 1 | 同持久化版；量化一块时两半的 18 条读一起发 |
| ③ `row_quant_fp8` / `row_quant_decode` | 4 | 16–61 → 8；DS prefill 的 bf16 `mid` 88 → 5 | 0 | 8（上限）；DS prefill 的 bf16 `mid` 5 | — |
| ④⑤ `down_decode_ar`（Qwen 单槽） | 11 | 50–60 → 8 | 4.5–5.8 KiB | 2（上限） | 先发 3 块 |
| ④⑤ `down_decode_mixed_{ar,rs}`：DS / MTP | 8 / 4 | 86 → 5 / 104 → 4 | 6.1 / 3.1 KiB | 2 / 4 | 全部先发 |
| ②④⑤ `decode_fused_ar`（DS TP4 M 2–6：每 WG 一个 / 两个 Gate/Up 任务，或一个 Down） | 8 | 96 → 5 | 6.1 / 11.2 KiB | 2 | Gate/Up 任务同 `gateup_decode`、Down 同 `down_decode_mixed`（权重全部先发，再等 `mid`） |
| ②④⑤ `decode_fused_h_ar` / `decode_fused_h_ag_rs`（DS TP4 `w2h_only` 层 M 1–16，捕获里 1–9 / DP4 `M_r` 1–4，入口并进：每 WG 一个 / 两个 Gate/Up 任务，或一个 Down 片） | 8 | 96 → 5（M1 先解码 103 → 4）/ 126 → 4 | 6.1 / 11.2 KiB | 2 | 同上；Down 片的 routed wave 全部先发 w2h 的 4 个整 128-K 块与尾组半块（每 lane 4 条 16 B、1 条 8 B） |
| ④⑤ `down_decode_pq[_mixed]_ar`：Qwen TP2 / TP4 / DS | 3 / 3 / 4 | 70 → 7 / 62 → 8 / 62 → 8 | 4.5 / 2.9 / 5.1 KiB | 9 / 10（上限）/ 8（上限） | 先发 6 块 |
| ④ `down_stream`：块 16 的 Qwen / DS | 1 | 88 → 5 / 116 → 4 | 1.1 KiB | 20 / 16 | 提前 1 对 |
| 同上：DS 块 32 / MTP 块 64 | 4 / 8 | 118 → 4 / 184 → 2 | 20.6 / 39.1 KiB | 3（LDS）/ 1（也受 LDS） | 1 对 / 2 对，最多「对数 − 1」 |
| ④⑤ `down_stream_bm16_ar`（Qwen） | 4 | 87–91 → 5 | 4.1 KiB | 5 | 1 对 |
| ④⑤ `down_stream_bm32_ar`：Qwen TP4 / TP2 / DS | 4 | 104 / 112 / 161 → 4 / 4 / 3 | 8.6 / 12.6 / 20.6 KiB | 4 / 4 / 3（后两个也受 LDS） | 1 对 |
| 同上：MTP | 4 | 119 → 4 | 20.6 KiB | 3（LDS） | 1 对 |
| ④⑤ `down_stream_bm64_ar`：Qwen TP2 / TP4 / MTP | 4 | 156 / 187 / 341 → 3 / 2 / 1 | 18.4 / 15.1 / 39.1 KiB | 3 / 2 / 1（TP2、MTP 也受 LDS） | 2 对 |
| ④⑤ `down_prefill_bm64_{ar,rs}`：Qwen TP4 / TP2 / DS、MTP | 4 | 98–102 / 133 / 225–229 → 4 / 3 / 2 | 16 / 20 / 20 KiB | 4 / 3 / 2（Qwen 也受 LDS） | 1 个列步，均摊在各 64-K 步；收尾延后多 15–21 个寄存器 |
| ④⑤ `down_prefill_bm64_ar_sc`：DS（8 B 布局，AR M ≥ 8192） | 4 | 232 → 2 | 20 KiB | 2（寄存器） | routed 同上；C_s 的权重平铺提前 3 个 64-K 步 |
| ④ `down_lm128_h_cXY` / `down_lm256_h_cXY`（标签；kernel 名另带 `_g` 等变体后缀；DS DP4 #12 H 切，默认 1×128） | 8 | 195 / 256 → 2 | 64 / 48 KiB | 1（LDS） | x 包提前 3 / 2 个阶段；组 scale 提前 1 个阶段（一次 8 B 读两行）；W（16 B 布局）提前一个 K128 步、整块持有 |
| ④ `down_lm128_h` / `down_lm256_h`（DS DP4 #12 H 切，`HSPLIT_G128` 关） | 8 | 181 / 250 → 2 | 64 KiB | 1（LDS） | x 包提前 3 个阶段；W 提前一个 K128 步、整块持有；片界的 scale 提前 2 个阶段 |
| ④ `down_stream_h_bm32_sh_g128` / `bm64_sh_g128`（DS DP4 #8 stream 档 H 切，读 w2h；`w2h_only` 的 DP 层另有 `bm16_sh_g128`：4 wave、102 → 4、9.9 KiB） | 4 / 8 | 166 / 230 → 3 / 2 | 19.6 / 39.1 KiB | 3 / 1（块 64 也受 LDS） | 权重读前瞻 2 / 4 个单元（128-K 组或 64-K 尾，跨片不断）；下一片的行在本片计算时发读；组 scale 在 K 循环里合并 |
| ④ `down_stream_h_bm16_sh_ar` / `bm32_sh_ar` / `bm64_sh_ar`（DS TP4 `w2h_only` 层 stream 档 H 切，读 w2h；块 32 到 M 136 每个 wave 4 个 N16 块） | 4 / 4 / 8 | 126 / 161（M ≤ 136：247）/ 256 → 4 / 3（2）/ 2（块 32 SGPR 溢出 6（12）个、块 64 VGPR 溢出 3 个） | 9.4 / 18.6 / 37.1 KiB | 4 / 3（2）/ 1（块 64 也受 LDS） | 同 g128 版；片的行按路由系统级读，查到哨兵整片重读 |
| ⑤ `lm_tiles`（H 切：在设备上切行 tile） | 4 | 15 → 8 | 6.0 KiB | 全卡 1 个 WG | — |
| ⑤ `route_sum_h_wt_rs_…`（H 切的 X） | 4 | 63 → 8 | 0 | 8（上限） | — |
| ⑤ `midag_send` / `hsplit_push` / `hsplit_y`（H 切） | 4 / 4 / 4 | 44 / 14 / 72 → 8 / 8 / 7 | 0 | 8 / 8 / 7（上限 / 上限 / 寄存器） | SDMA 包由 kernel 写、引擎执行 |
| ⑤ `midag_send_bmB_cs` / `route_sum_h_s` / `hsplit_y_s`（stream 档 H 切） | 4 | 44 / 63 / 52 → 8 | 0 | 8（上限） | SDMA 包由 kernel 写、引擎执行 |
| ⑤ `moesum_{ar,rs}_lamport` | 4 | 40–41 → 8 | 0 | 8（上限） | — |
| ⑤ `hsplit_cat_lamport`（`w2h_only` 层 stream 档 H 切的出口） | 4 | 26 → 8 | 0 | 8（上限） | — |
| ⑤ `ar_flag` / `moesum_rs_flag` | 4 | 54–56 → 8，SGPR 106 → 7 | 0 | 7（SGPR） | — |
| ⑤ `down_ar_gather` / `down_rs_wait` | 4 | 7–88 → 5–8 | 0 | 5–8 | — |
| shared `shared_fold_mid` | 4 | 41–60 → 8 | 0 | 8（上限） | — |
| ②④ 并进 shared 的 `_sh` 变体（3.6 C 的表） | 同 routed 版 | 比 routed 版多 0–7 个（Gate/Up 编译时钉在 routed 的档位，部分块溢出 1–4 个），每 SIMD wave 不变 | 同 routed 版 | 同 routed 版 | shared 块：Gate/Up 权重提前 2 步，Down 平铺前瞻 |

**8 卡（Pro，`H` 7168、每卡 `I` 384）**：跨卡 kernel 与上表是同一份代码、按 `W` 编译，寄存器随 `W` 涨（同 `H` 5120 只编译对比：`quant_ag` 104 → 243、`moesum_rs_flag` 56 → 86、`moesum_ar_lamport` 40 → 63；`H` 7168 再多 0–13 个）。都没有 scratch（4 wave prefill Gate/Up 换 16 B 布局后也不再溢出）；「借 lane」= SGPR 溢出到 VGPR 的 lane 数，括号里是 4 卡（DS / MTP）的同一 kernel。

| kernel（Pro） | 寄存器 → 每 SIMD wave | SGPR / 借 lane | LDS |
|---|---|---|---|
| ① `quant_ag` | 256 → 2（104 → 4） | 106 / 54（9） | 0 |
| ① `quant_ag` 直写（DP8 的 #7、#8、#12） | 136 → 3 | 106 / 40 | 0 |
| ① `quant_ag_pq`（DP8 的 #12，先量化；DS 的 `W` 4 版 34–36 → 8） | 47 → 8 | 106 / 18 | 0 |
| ④⑤ `down_decode_mixed_{ar,rs}` | 68 → 7（86 → 5） | 51 / 59，不借 | 4.6 KiB |
| ⑤ `moesum_ar_lamport` / `moesum_rs_lamport` | 63 → 7（SGPR）/ 62 → 8（40–41 → 8） | 106 / 2；70，不借 | 0 |
| ⑤ `moesum_rs_flag` | 92 → 5（56 → 7，SGPR） | 106 / 116（34） | 0 |
| ④⑤ `down_stream_bm64_ar` | 250 → 2，LDS 撑到 32.5 KiB 限每 CU 1 个 WG | 106 / 203 | 32.5 KiB |
| ④⑤ `down_prefill_bm64_{ar,rs}` | 162 / 158 → 3，LDS 限每 CU 2 个 WG（225–229 → 2） | 106 / 90、201（55–57、331–332） | 24 KiB |
| ④⑤ `down_prefill_bm64_ar_sc`（AR M ≥ 8192） | 172 → 2，每 CU 2 个 WG（也受 LDS 限） | 106 / 78 | 24 KiB |
| ⑤ `down_ar_gather` / `down_rs_wait` | 26–48 / 15 → 8 | 58–68 / 50，不借 | 0 |
| 本卡 kernel：`gateup_decode` AR / DP、`stream_prep`、`gateup_stream` 块 16 / 32 / 64、`down_stream` 块 16 / 32 / 64 | 96 → 5 / 158 → 3、158 → 3、72 → 7 / 86 → 5 / 126 → 4、92 / 88 → 5 / 246 → 2 | — | 7.6、6.8、8.1 / 8.1 / 16、1.1 / 14.6 / 27.1 KiB |
| DP8 #12 的本地 shared：`row_quant_fp8`（`x`，`H` 7168 bf16）、`shared_local_mid`（`I` 3072） | 136 → 3、131 → 3 | 22、26，不借 | 0 |

<details><summary>溢出与数据来源</summary>

- 真正把寄存器溢出到 scratch 的只有 8 B 布局的 MTP 4 wave prefill Gate/Up（每 lane 12 B；DS 的 16 B 布局依据未记录）与 DS 的 stream Gate/Up 块 64（16 B 布局：`_sh` 版 1 个、入口并进的 `_sh_ag` 版 7 个，scratch 字节数依据未记录；8 B 布局时 4 个、每 lane 20 B 与 18 个、76 B，`_sh_ag` 的推送与等旗多占 SGPR 69 → 80 和 VGPR，整层仍快 2.3–3.9%，3.2 B Ⓐ）；其余 kernel 的溢出是 SGPR 借用 VGPR 的 lane，不写内存。
- DP 的 `a8w4_stream_sort` 与 `a8w4_stream_prep` 是同一个编译好的 kernel（参数相同），DP 运行时只发排序 WG，所以占用就是 `stream_prep` 的；Pro DP8 #12 不写 `loc` 末槽列的排序（3.1 B）是另一个编译结果，寄存器与 LDS 相同（158 → 3、6.8 KiB）。
- MTP AR 的混合 Down（`a8w4_down_decode_mixed_ar`，4 个槽列）与 DP 版相同：每 WG 4 个 wave、104 个寄存器、LDS 3200 B；MTP 的混合 decode Gate/Up 102 个寄存器。
- Pro 的 Down 换 16 B 布局（2.1）前后：混合 decode 66 → 68（仍 7 个 wave）；stream 块 16 / 32 为 99 / 100 → 92 / 88（每 SIMD 4 → 5 个 wave，块 32 仍受 LDS 限每 CU 4 个 WG）；块 64 为 264 + 8 个 AGPR → 246（每 SIMD 1 → 2 个 wave），`Down_tp` 块 64 为 265 + 9 → 250（借 lane 215 → 203），但 LDS 撑到 32.5 KiB、仍每 CU 1 个 WG（3.4 C）；prefill 158 / 153 → 162 / 158（仍 3）。省下的主要是 stream 的累加链（每对 4 条 → 2 条）。
- Pro 的 Gate/Up 换 16 B 布局前后：decode AR / DP 104 → 96 / 182 → 158（每 SIMD 4 → 5 / 2 → 3 个 wave；AR 量化 `x` 之前只先发 4 条、之后补 2 条，先发 6 条是 101 个，见 3.2 A）；stream 块 16 / 32 / 64 为 70 / 82 / 128 → 72 / 86 / 126（仍 7 / 5 / 4）；prefill 4 wave 仍钉在 128、溢出 2 个寄存器（每 lane 12 B scratch）→ 不溢出；持久化 195 不变。

</details>
