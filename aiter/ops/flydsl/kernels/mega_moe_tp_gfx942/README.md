# mega_moe_tp_gfx942：设计说明

<!-- mf:summary -->
> 由 mf 生成（12-04 09:12）· 目标：从 mega-tp-a8w4-glue-M4（663a4777b9）出发，推送到同一分支 luocheng/mega-tp-a8w4-roofline：① 删除未使用的代码（死代码、只给用例用的开关、可写死的配置、调试仪表；加构造期形状白名单后删表外形状回退；精简注释与 docstring），约 −3k 行；② 用例按 shape 覆盖重写到约 1100 行（基础功能 / 性能 / 其他），bench 去掉 mega_tp_m7 臂、对照改为 PTPC（roofline M32 单卡 op + AR / AG+RS）并重新冻结；③ 入口文档第 2 节改为路径表 + kernel 表。维护型：生产形状的 kernel ISA 不变，66 例逐例 ≥0.99×（1× 相对冻结基线）· 已完成 10 个里程碑（含本提交 M10） · 最佳累计 — · 下一步：写报告

<!-- /mf:summary -->

> 面向 tech lead 与评审者（约 10 分钟读完）：回答**做什么 · 整体怎么做 · 为什么这样做 · 做到什么程度 · 风险与下一步**。
> 本文只写骨架；每个 kernel 怎么排、为什么、实测见 [kernels.md](kernels.md)；精确取值与接口契约在源码 docstring、`TUNE` 与用例。

## 1. 目标与范围

在 MI308X 上提供与 `MegaMoeTP` 同接口的 TP MoE 层 `MegaMoeTPGfx942`：FP8 激活（按行量化）× MXFP4 routed 权重，各卡持有全部 expert 的中间维 1/W（本卡 I）。
- AR（`comm_mode="ar"`）：各卡输入相同的 x（bf16 [M, H]）与路由，各卡输出整层 y [M, H]。
- DP（`comm_mode="ag_rs"`，DP4 attention + TP4 MoE）：每卡输入自己的 M_r 个 token（各卡 M_r 相同，padding 行路由全 −1），输出它们的 [M_r, H]。
- 形状只支持白名单 `SUPPORTED`（建层时查，表外报 ValueError 并列出支持的形状）：

| 模型层 | 卡数 W | H | routed E | topk | 每卡 I | shared expert | 模式 |
|---|---|---|---|---|---|---|---|
| Qwen3.8-Flash-Next TP2 / TP4 | 2 / 4 | 2560 | 513（第 513 个是融合的 MXFP4 shared，占每个 token 的末槽） | 11 | 320 / 160（补零到 192） | 无单独的 | AR |
| DeepSeek-V4.1-Flash 主干（DS）/ MTP 层（MTP） | 4 | 5120 | 384 / 128 | 6 / 3 | 576 | 1 个 FP8，Gate/Up 限幅 10 | AR、DP |

- 验收（正确性）：对独立 FP32 参考 calc_diff ≤ 1e-3、误差 ≤ 4.5%·max|ref|；AR 各卡逐位相同；再调一次逐位相同（Qwen 流式按容差）；性能对照 PTPC 见第 4 节。
- 不做：表外形状（含 Qwen 的 DP、DS 的 TP2）、fused tail、gfx950 字段、非 bf16 的 x（都在建层或首个集合操作前报错）。

## 2. 总体设计

每卡用同一套单卡 A8W4 kernel 算本卡 I 切片，跨卡求和融进末个 kernel；按批大小分 decode / stream / prefill 三档，档决定本卡怎么算，输出大小决定跨卡怎么求和。
- 路由与槽列：token t 选的第 k 个 expert 是一条路由 (t, k)；路由张量的第 k 列叫槽列，id −1 表示屏蔽，DS / MTP 的末槽列是 shared（id E）。
- R 与排序块：R = M·topk/E 是每个 expert 平均分到的行数（DP 的 M = 4·M_r）；排序块是同一 expert 的路由补齐成的 B 行（R ≤ 12 取 16、≤ 28 取 32、否则 64）。
- routes 与 loc：stream / prefill 档的 Down 把每条路由的结果写成 routes 的一行（Qwen 流式直接原子加进 out），loc[t, k] 记它在哪一行。
- partial：一张卡在本卡 I 切片上算出的整层输出，W 份相加才是结果；owner 负责相加某组 token，DP 里由 token 来自的卡（home）当；列指 Down 的输出通道（沿 H）。

### 2.1 一次调用

```text
DP 入口       quant_ag_tp：各卡只量化本卡 M_r 行，连同路由推给各卡；此后与 AR 相同，在 M = 4·M_r 行上算
→ ① 前端      decode 档不排序；其余档把路由排成排序块，并按行量化 x（DP 只排序）
→ ② Gate/Up   mid = SiLU(gate)·up，本卡 I 个通道（DS / MTP 先限幅）
→ ③ 量化      mid 按行量化成 FP8（有的路径并进 ② 的收尾或 ④）
→ ④ Down      每条路由乘路由权重，按 token 相加 → 本卡 partial
→ ⑤ 跨卡求和  W 份 partial 按卡号序在 f32 里相加 → 输出
钩子          _TPHooks 把各档末步换成带跨卡求和的版本（见 2.2）
shared 分支   DS / MTP 的 shared：decode 档并进 ② ④；其余档另起三个 kernel 当一条路由（见 2.3）
```

### 2.2 分档与跨卡求和

decode 按 M 分，stream / prefill 按 R 分，跨卡求和的做法按输出字节 M·H·2 选；路由数 = M·topk。

| 档（路径） | M 区间（Qwen TP2 / TP4、DS / MTP；DP 为 M_r） | 按什么分（依据见 [kernels.md 1.5](kernels.md#15-分档规则与依据)） | 瓶颈 | 本卡怎么算 | 跨卡怎么求和 | 为什么（一个数字） |
|---|---|---|---|---|---|---|
| decode（#1–#3） | TP2 1–6、TP4 1–10；DS / MTP 1–6；DP 1 | M ≤ 按形状给的 decode 上限（`TUNE`）：TP2 M8 stream 耗时已是 decode 的 0.94×、TP4 M16 0.90× | 读权重的延迟与指令数、kernel 固定开销 | 不排序：Gate/Up 每个 WG 管一条路由，Down 每个 WG 管一个 token 的一段列；Qwen M ≥ 3、DS M ≥ 4 先行量化 mid，Down 一次读两个槽（槽对） | 融进 Down 末步：各卡交换未舍入的 f32 partial，各自按卡号序相加 | 是对照（单卡 op 的 decode kernel + 单独 custom all-reduce）的 0.89–0.94×（Qwen TP2 M1–4，第 4 节 bench） |
| stream · 小输出（#4、#6、#7） | TP2 7–409、TP4 11–204；DS / MTP 7–1024；DP 2–25 | 未到 prefill；Qwen 输出 < 2 MiB（TP2）/ 1 MiB（TP4）；DS / MTP：AR M ≤ 1024，DP 输出 < 1 MiB | 读一遍权重的带宽 | 排成 B 行的排序块，权重直读寄存器、只读一遍；Down：Qwen 原子加进 out，DS / MTP 每条路由写一行 routes | Qwen：op 后一次 custom all-reduce；DS / MTP：sum_tp 在一个 kernel 里按 token 加 routes、再跨卡求和 | 一趟往返最快：TP2 的 all-reduce 到 1.3 MB 都更快、融进 Down 从 2.6 MB 起更快，门槛取其间的 2 MiB；DS AR 1024 行内 sum_tp 是融进 Down 的 0.98–0.99× |
| stream · 中间（#5、#8） | TP4 205–384；DP：DS 26–384、MTP 26–341 | Qwen TP4 输出 ≥ 1 MiB 且 M ≤ 384；DS / MTP DP 输出 ≥ 1 MiB | 同上 | 同上 | Down 之后一个 tp_reduce：各卡 partial（DP 先按 token 加 routes）送 owner，owner 相加后广播（DP 不广播） | 行少时 Down_tp 摊不开：TP4 M256 融进 Down 是 1.05× |
| stream · 大输出（#9–#11） | TP2 410–2052、TP4 385–2611；DS 1025–1536、MTP 1025–1365 | Qwen 输出 ≥ 2 MiB（TP2）/ M > 384（TP4）；DS / MTP AR M > 1024 | 同上 | 同上；#10 的 Gate/Up 收尾直接量化 | 流式 Down_tp：Down 沿 H 等宽分 5 个列块，同 grid 的求和 WG 把上一列块的跨卡和藏在下一列块的计算下 | Down 后单独求和时通信占 12–33% |
| prefill（#12、#13） | TP2 2053–8191、TP4 ≥ 2612；DS ≥ 1537、MTP ≥ 1366；DP：DS ≥ 385、MTP ≥ 342 | R > 44（Qwen TP4 56；H5120 且路由数 ≥ 4096 时 24） | MFMA 吞吐 | 64 行排序块，激活过 LDS 双缓冲；Gate/Up 写 bf16 mid，路由数多时（Qwen ≥ 65536、DS ≥ 98304）换持久化版 | prefill Down_tp：4–5 个列块、前宽后窄（DS DP 与 Qwen TP4 M > 8192 为 4 块）；DP 由 home 卡求和，末个 kernel 只等不拷 | TP2 是 Down 后接 tp_reduce 的 0.87–0.90× |
| Qwen TP2 大批（#14） | TP2 ≥ 8192 | TP2、M ≥ 8192，且两卡都建成 SDMA 队列 | 同上 | 同上，按 token 切两段（切点 0.78·M）依次算 | 两卡互送 partial：SDMA 把前一段推给对卡，与后一段的计算重叠，最后相加 | 0.91–0.96×（对比不分段） |

- stream → prefill 档界（耗时比）：TP2 R44 stream 是 prefill 的 0.93×、R88 1.00×，DS R24 / 26 0.97 / 1.00×。
- 取 R44 不取更高：单卡 op 只把 bench 上 stream 已更快的 TP2 M2048 划进 stream，R44–88 间没有 case；TP 下估约 60 行更好，因 bench 无 case 没改。
- 持久化 Gate/Up 的起点：TP2 M16384 是 4 wave 版的 0.91×、M4096 1.06×（不满的块也算整 64 行）；DS M16384 0.94×；MTP 1.01×，不用。
- 跨卡求和共六种做法：decode 交换、custom all-reduce、sum_tp、tp_reduce、Down_tp、分段 + SDMA，按档与输出字节选（上表）。
- 不统一在 op 后接一次 all-reduce：它的通信全露在计算之后、多发一个 kernel（decode 还多舍入一次）；只在 Qwen 小输出时最快，才保留。

### 2.3 shared 与 DP

- shared · decode 档：当末条路由并进 routed 的 Gate/Up 与 Down（混合版；槽对版另开一个 shared wave 专算它），不另发 kernel：DS AR M4 混合是折叠的 0.91×。
- shared · 其余档折叠：`shared_fold_gemm_gateup` → `shared_fold_mid` → `shared_fold_gemm_down` 写出 shared 行，loc 的末槽列指向它，当一条路由。
- 为什么不并进 routed kernel：stream / prefill 的 routed kernel 不认 shared；并进 stream 档评估过，DS M16 只快约 1.5%、要多约 700 行，没做。
- 折叠排在哪：stream 档放侧流与 routed 并行（是串行的 0.96–1.03×），主流发出 Gate/Up 后才发（是先发的 0.89–1.00×）；prefill 档侧流没收益（1.00–1.02×），不开。
- 怎么进 partial：求和时按 loc 把各槽列的 routes 行连同 shared 行一起加；Down_tp 的求和 WG 在 Down 还在算时就读 routes，所以 #11 要在 ④ 前汇合。
- DP 入口：`quant_ag_tp` 顶替“all-gather bf16 + 各卡再量化全部 M 行”：各卡只量化本卡 M_r 行、传 FP8，字节减半，DP 约快 6%。
- DP 出口：home 卡当 owner，按卡号 0..3 在 f32 里相加、只舍入一次，只写本卡 out；`route_sum_tile_tp_rs` 先按 token 加 routes 再送 home 卡。
- DP 与 AR 逐位相同只在 decode 与流式档（#3、#7、#8，用例核 M_r 1 / 4 / 32）；prefill 的 #13 与 DS / MTP AR 的 #12 bit 不同，只在容差内一致。
- #13 与 Qwen 的 #12 由求和 WG 边加边乘行 scale，计算 WG 收尾每 16 行 VALU 10 → 6 条；DS / MTP AR 这样只快 0.5–1%（66 例 < 0.05%），要改用例期望的 bit，没做。

### 2.4 查阅：14 条路径与各 kernel

| # | 形状与模式 | M 区间（DP 为 M_r） | kernel 序列（省略前缀 `a8w4_`；bmB 的 B 见第 2 节开头） | shared / 备注 |
|---|---|---|---|---|
| 1 | Qwen TP2 / TP4 | TP2 1–6；TP4 1–10 | `gateup_decode` → [`row_quant_decode` →] `down_decode[_pq]_tp` | M ≥ 3 走槽对：出现 `[…]` 与 `_pq` |
| 2 | DS / MTP AR | 1–6 | `gateup_decode` → [`row_quant_decode` →] `down_decode[_pq]_mixed_tp` | shared 在这两个 kernel 里；DS 4–6 走槽对 + shared wave，其余混合 |
| 3 | DS / MTP DP | 1 | `quant_ag_tp` → `gateup_decode` → [`row_quant_decode` →] `down_decode[_pq]_mixed_tp_rs` | DS 走槽对 + shared wave；MTP 混合 |
| 4 | Qwen TP2 / TP4 | TP2 7–409；TP4 11–204 | `stream_prep` → `gateup_stream_bm16` → `row_quant_fp8` → `down_stream_bm16` → `custom_all_reduce` | Down 原子加进 out；末步是 aiter 的 all-reduce |
| 5 | Qwen TP4 | 205–384 | `stream_prep` → `gateup_stream_bm16` → `row_quant_fp8` → `down_stream_bm16` → `sum_tile_tp` | 同 #4，末步换 tp_reduce |
| 6 | DS / MTP AR | 7–1024 | `stream_prep` → `gateup_stream_bmB` → `row_quant_fp8` → `down_stream_bmB` → `route_sum_tp` | shared 折叠在侧流，求和前汇合 |
| 7 | DS / MTP DP | 2–25 | `quant_ag_tp` → `stream_sort` → `gateup_stream_bm16` → `row_quant_fp8` → `down_stream_bm16` → `route_sum_tp_rs` | 同 #6 |
| 8 | DS / MTP DP | DS 26–384；MTP 26–341 | `quant_ag_tp` → `stream_sort` → `gateup_stream_bmB` → `row_quant_fp8` → `down_stream_bmB` → `route_sum_tile_tp_rs` | 同 #6 |
| 9 | Qwen TP2 / TP4 | TP2 410–2052；TP4 385–2611（除 #10） | `stream_prep` → `gateup_stream_bmB` → `row_quant_fp8` → `down_stream_bmB_tp` → `down_tp_gather` | Down 原子加进 out |
| 10 | Qwen TP2 / TP4 | TP2 560–1305（B 32）；TP4 1306–2611（B 64） | `stream_prep` → `gateup_quant_stream_bmB` → `down_stream_bmB_tp` → `down_tp_gather` | Gate/Up 收尾直接量化，省掉 `row_quant_fp8` |
| 11 | DS / MTP AR | DS 1025–1536；MTP 1025–1365 | `stream_prep` → `gateup_stream_bmB` → `row_quant_fp8` → `down_stream_bmB_tp` → `down_tp_gather` | shared 折叠在侧流，Down_tp 前汇合 |
| 12 | Qwen；DS / MTP AR | TP2 2053–8191；TP4 ≥ 2612；DS ≥ 1537；MTP ≥ 1366 | `stream_prep` → `gateup_prefill_bm64_bn128_tk128` → `row_quant_fp8` → `down_prefill_bm64_tp` → `down_tp_gather` | DS / MTP 的 shared 折叠在主流，排在 `stream_prep` 后 |
| 13 | DS / MTP DP | DS ≥ 385；MTP ≥ 342 | `quant_ag_tp` → `stream_sort` → `gateup_prefill_bm64_bn128_tk128` → `row_quant_fp8` → `down_prefill_bm64_tp_rs` → `down_tp_wait_rs` | shared 折叠在主流，排在 `stream_sort` 后 |
| 14 | Qwen TP2 | ≥ 8192（两卡都建成 SDMA 队列，否则走 #12） | `moe_sorting_opus` → `row_quant_fp8` → `chunk_blocks` → 两段各（`gateup_prefill_bm64_bn128_tk128` → `row_quant_fp8` → `down_prefill_bm64_tp`）→ `down_tp_pair_sum` | 切点 0.78·M；SDMA 推送 partial |

| 步 | kernel（省略前缀 `a8w4_`） | 做什么（一句话） | 详见 [kernels.md](kernels.md) |
|---|---|---|---|
| ① 前端 | `quant_ag_tp` | DP 入口：各卡量化本卡 M_r 行，连同路由写进各卡 | 4.1 |
| | `stream_prep` / `stream_sort`；#14 用 `moe_sorting_opus` → `chunk_blocks` | 把路由排成排序块并按行量化 x（`stream_sort` 只排序；#14 用 aiter 的保序排序，再按 token 界把块分给两段） | 3.1、4.6 |
| ② Gate/Up | `gateup_decode` | 逐路由 Gate/Up，核内量化 x，写 f32 mid；混合版把 shared 当末条路由 | 3.3 |
| | `gateup_stream_bmB` / `gateup_quant_stream_bmB` | 流式 Gate/Up：权重直读寄存器、只读一遍，写 f32 mid（quant 版收尾直接量化） | 3.4 |
| | `gateup_prefill_bm64_bn128_tk128` | 64 行排序块共用权重，写 bf16 mid；路由数多时换持久化乒乓版（标签相同） | 3.5 |
| ③ 量化 | `row_quant_fp8` / `row_quant_decode` | 按行量化成 FP8 + 行 scale（mid；#14 也用它量化 x） | 3.2 |
| ④ Down | `down_decode[_pq][_mixed]_tp[_rs]` | decode Down，末步与各卡交换 f32 partial；`_pq` 槽对读预量化行，`_mixed` 带 shared | 3.3、4.2 |
| | `down_stream_bmB` | 流式 Down：Qwen 原子加进 out，DS / MTP 每条路由写一行 routes | 3.4 |
| ④ + ⑤ | `down_stream_bmB_tp` / `down_prefill_bm64_tp[_rs]`，后接 `down_tp_gather` / `down_tp_wait_rs` / `down_tp_pair_sum` | Down_tp：同 grid 的求和 WG 求上一列块的跨卡和；第二个 kernel 拷回别卡的和 / 只等 / 两卡相加 | 3.4、3.5、4.5、4.6 |
| ⑤ 跨卡求和 | `route_sum_tp[_rs]` | sum_tp：按 token 加 routes 与跨卡求和合在一个 kernel | 4.3 |
| | `sum_tile_tp` / `route_sum_tile_tp_rs` | tp_reduce：Down 之后按 token tile 送 owner 相加、广播（DP 先按 token 加 routes，不广播） | 4.4 |
| shared | `shared_fold_gemm_gateup` → `shared_fold_mid` → `shared_fold_gemm_down` | FP8 Gate/Up GEMM → SiLU·up、按行量化、乘路由权重 → FP8 Down GEMM，写在 routes 末尾当一条路由 | 3.6 |

## 3. 关键决策

| 决策 | 备选 | 为什么（一个数字） | 代价 / 限制 |
|---|---|---|---|
| 建层查白名单 `SUPPORTED` | 表外形状走通用回退 | 表外形状未测未调；删回退省约 560 行代码 | 新形状要先加进白名单、`TUNE` 与用例 |
| 单卡 kernel 只一套，TP 经编译期钩子 `_TPHooks` 换末步 | 维护独立的 TP kernel 分支 | 一套代码不分叉；跨卡角色直接插在 Down 的计算体上 | 各卡要同序、同参数调用 |
| 按 M 与 R 分 decode / stream / prefill 三档 | 统一用 64 行 prefill 块 | M128（Qwen）时 64 行块约 95% 是填充（单卡测量） | 三套 kernel 与分档边界要维护 |
| 大输出用 Down_tp：同 grid 交错计算 WG 与求和 WG | Down 后单独跑 tp_reduce | 单独求和时通信占 12–33%；Down_tp 只露最后一个列块 | 列块与求和 WG 数按形状写在 `TUNE` |
| prefill mid 写 bf16，再行量化 | f32 mid；或在 Down_tp 序言里量化 | mid 字节减半，行量化 0.66–0.80×；序言量化要按列块重复 4–5 遍 | 多一次 bf16 舍入（精度守护用例） |
| DS / MTP 流式档写 routes 再求和；Qwen 原子加 | 全部原子加 | DS 的 AR / DP 要逐位可复现、可核对求和序；Qwen 省 routes 与求和 kernel | Qwen 流式档两次调用末位可能不同 |
| TP2 M ≥ 8192 按 token 切两段 + 设备端 SDMA | 不分段的 Down_tp | 两卡无 owner，SDMA 推送与后一段计算重叠：0.91–0.96× | 依赖 KFD ioctl；排序换保序的 `moe_sorting_opus` |
| DP 入口 `quant_ag_tp` 合并量化与汇集；home 卡按卡号序求和 | all-gather bf16 再各卡量化；RCCL reduce-scatter | 字节减半、不重复量化：DP 约快 6%；RCCL 逐跳 bf16 相加，不能逐位核对 | `max_local_tokens > 102300` 时入口缓冲超 32 位偏移，退回 bf16 all-gather |

## 4. 性能与精度

对 PTPC：100 例几何均值 0.889×（MTP AR 0.909×、MTP DP 0.836×），逐例 0.76–0.99×；除 Qwen TP2 流式小批基本持平外，各档都更快。

| 档（AR：M；DP：M_r） | 耗时 ÷ 对照 | 本实现最高 TB/s / TFLOPS（占峰值） | 对照同 case | 主要收益来源 |
|---|---|---|---|---|
| Qwen decode：TP2 1–4、TP4 1–8 | 0.83–0.94 | 1.40（26%）/ 5.27（0.9%） | 1.21 / 4.94 | 求和融进 Down，省掉单独的 all-reduce |
| DS / MTP decode：1–4、DP 1 | 0.76–0.98 | 1.39（26%）/ 5.58（0.9%） | 1.21 / 4.85 | 同上；DP 入口并进量化，出口免单独的 reduce-scatter |
| Qwen 流式 + all-reduce：TP2 8–256、TP4 16–128 | 0.78–0.99 | 2.37（45%）/ 45.3（7.5%） | 2.34 / 44.5 | 与对照同路径：TP2 持平、TP4 更快；首例对照走 decode |
| sum_tp：DS / MTP 8–1024、DP 2–16 | 0.77–0.98 | 2.77（52%）/ 151（25%） | 2.64 / 136 | 路由求和与跨卡求和合一，一趟往返 |
| tp_reduce：TP4 256、DP 32–320 | 0.85–0.95 | 2.68（51%）/ 159（26%） | 2.53 / 144 | 求和单独一个 kernel，未与 Down 重叠 |
| 流式 Down_tp：Qwen 512–2048、DS 1280、MTP 1152 / 1280 | 0.82–0.98 | 1.98（37%）/ 176（29%） | 1.79 / 144 | 求和藏在后续列块的计算下 |
| Qwen prefill：TP2 4096、TP4 ≥ 4096 | 0.83–0.90 | 0.63（12%）/ 193（32%） | 0.52 / 159 | 同上；对照要原子加 Down 再 RCCL all-reduce |
| 分段 + SDMA：TP2 8192–32768 | 0.77–0.81 | 0.39（7.4%）/ 259（43%） | 0.32 / 199 | SDMA 推送藏在后一段的计算下 |
| DS / MTP prefill：≥ 2048、DP ≥ 512 | 0.76–0.87 | 1.50（28%）/ 304（50%） | 1.29 / 255 | 求和融进 Down_tp；DP 入口并进量化 |

- 对照 `a8w4_ptpc`（bench 唯一的 MF_REF）：moe-a8w4-roofline M32（f495a13d7）的单卡 `flydsl_moe_a8w4_ptpc`。
- 对照的调用：从 `MEGA_TP_REF_SRC` 的固定树私有载入；AR 后接 all-reduce，DP 先 all-gather、再 reduce-scatter；与本实现同进程逐次交替、同协议计时。
- 对照在各档自己选 kernel：decode 到 Qwen TP2 8、TP4 16，DS / MTP 8，DP 2；prefill 从 Qwen 4096、DS / MTP 2048、DP 512 起。
- 基线与计时：基线冻结于 27fd9be07c（生成块首行）；每次调用前写 512 MiB 冲掉 L2 / MALL、对齐各卡，4 组输入轮换，30 次取中位、取最慢的卡；字节与 FLOPs 按本卡 I。
- 精度：参考是独立的 FP32 实现（用例的 mid 按路径量化：prefill 先舍入 bf16，其余按行 FP8；bench 一律按行），bench 实测误差 ≤ 2.7%·max|ref|。

<!-- mf:perf -->
基线来源（mf 记录）：12-03 17:08 冻结于提交 `27fd9be07c`，bench 跑 3 次取中位数，GPU0,1,2,3，噪声 ±0.24%；bench 命令 `{task_dir}/venv/bin/python op_tests/multigpu_tests/test_mega_moe_tp_gfx942.py`。对照实现与精度参考的来源见本节手写部分。

最近的性能里程碑 M5：相对当时的冻结基线 1.000×（mf 复核 V9，旧 bench）。之后 bench 改了（重新冻结于 `27fd9be07c`，含 M5 的代码）：下表是当前代码在新 bench 上的逐 case 数据。

<details><summary>逐 case（100 个，mf 冻结 3 次中位，当前代码）</summary>

| case | 当前 µs | 对照 µs | 当前/对照 | 当前 TB/s | 对照 TB/s | 当前 TFLOPS | 对照 TFLOPS |
|---|---|---|---|---|---|---|---|
| ds_dp4_m1 | 95.9 | 125.84 | 0.762 | 1.26 (23.8%) | 0.96 (18.1%) | 5.17 (0.9%) | 3.94 (0.6%) |
| ds_dp4_m2 | 143.36 | 184.48 | 0.785 | 1.59 (30.0%) | 1.24 (23.3%) | 6.91 (1.1%) | 5.37 (0.9%) |
| ds_dp4_m4 | 202 | 224.28 | 0.907 | 2.04 (38.4%) | 1.83 (34.6%) | 9.81 (1.6%) | 8.84 (1.5%) |
| ds_dp4_m8 | 309.08 | 334.56 | 0.923 | 2.40 (45.4%) | 2.22 (41.9%) | 12.8 (2.1%) | 11.8 (2.0%) |
| ds_dp4_m12 | 383.84 | 414.54 | 0.926 | 2.57 (48.6%) | 2.38 (45.0%) | 15.5 (2.6%) | 14.3 (2.4%) |
| ds_dp4_m16 | 440.24 | 478.94 | 0.920 | 2.60 (49.1%) | 2.39 (45.1%) | 18.0 (3.0%) | 16.6 (2.7%) |
| ds_dp4_m32 | 597.78 | 631.66 | 0.946 | 2.68 (50.5%) | 2.53 (47.8%) | 26.5 (4.4%) | 25.1 (4.1%) |
| ds_dp4_m64 | 686.16 | 733.08 | 0.940 | 2.62 (49.5%) | 2.46 (46.4%) | 46.2 (7.6%) | 43.3 (7.1%) |
| ds_dp4_m128 | 760.02 | 814.14 | 0.934 | 2.42 (45.6%) | 2.25 (42.5%) | 83.4 (13.8%) | 77.9 (12.9%) |
| ds_dp4_m256 | 914.95 | 994.17 | 0.921 | 2.01 (38.0%) | 1.85 (34.9%) | 139 (22.9%) | 128 (21.1%) |
| ds_dp4_m512 | 1258.11 | 1486.59 | 0.848 | 1.47 (27.7%) | 1.24 (23.4%) | 202 (33.3%) | 171 (28.2%) |
| ds_dp4_m1024 | 2023.91 | 2453.67 | 0.825 | 0.92 (17.3%) | 0.76 (14.3%) | 251 (41.4%) | 207 (34.1%) |
| ds_dp4_m2048 | 3587.7 | 4356.33 | 0.824 | 0.52 (9.9%) | 0.43 (8.1%) | 283 (46.7%) | 233 (38.4%) |
| ds_dp4_m4096 | 6821.24 | 8193.81 | 0.832 | 0.28 (5.3%) | 0.23 (4.4%) | 298 (49.1%) | 248 (40.9%) |
| ds_dp4_m8192 | 13365 | 15932.17 | 0.839 | 0.15 (2.8%) | 0.13 (2.4%) | 304 (50.1%) | 255 (42.0%) |
| ds_layer_tp4_m1 | 30.42 | 32.54 | 0.935 | 1.24 (23.4%) | 1.16 (21.9%) | 4.07 (0.7%) | 3.81 (0.6%) |
| ds_layer_tp4_m2 | 50.6 | 51.74 | 0.978 | 1.31 (24.7%) | 1.28 (24.2%) | 4.90 (0.8%) | 4.79 (0.8%) |
| ds_layer_tp4_m4 | 88.86 | 102.08 | 0.870 | 1.39 (26.2%) | 1.21 (22.8%) | 5.58 (0.9%) | 4.85 (0.8%) |
| ds_layer_tp4_m8 | 130.18 | 155.52 | 0.841 | 1.72 (32.4%) | 1.44 (27.1%) | 7.61 (1.3%) | 6.37 (1.1%) |
| ds_layer_tp4_m16 | 194.32 | 198.24 | 0.984 | 2.11 (39.8%) | 2.07 (39.0%) | 10.2 (1.7%) | 10.00 (1.6%) |
| ds_layer_tp4_m32 | 291.12 | 301.64 | 0.964 | 2.48 (46.8%) | 2.39 (45.2%) | 13.6 (2.2%) | 13.1 (2.2%) |
| ds_layer_tp4_m48 | 370.04 | 385.66 | 0.960 | 2.63 (49.7%) | 2.53 (47.7%) | 16.1 (2.7%) | 15.4 (2.5%) |
| ds_layer_tp4_m64 | 433.44 | 452.36 | 0.966 | 2.69 (50.8%) | 2.58 (48.6%) | 18.3 (3.0%) | 17.5 (2.9%) |
| ds_layer_tp4_m128 | 582.08 | 610.92 | 0.953 | 2.77 (52.2%) | 2.64 (49.8%) | 27.2 (4.5%) | 26.0 (4.3%) |
| ds_layer_tp4_m256 | 676.14 | 704.76 | 0.957 | 2.67 (50.3%) | 2.56 (48.3%) | 46.9 (7.7%) | 45.0 (7.4%) |
| ds_layer_tp4_m512 | 756.26 | 788.64 | 0.959 | 2.44 (46.1%) | 2.34 (44.2%) | 83.9 (13.8%) | 80.4 (13.3%) |
| ds_layer_tp4_m1024 | 911.75 | 965.43 | 0.946 | 2.04 (38.4%) | 1.92 (36.3%) | 139 (23.0%) | 131 (21.7%) |
| ds_layer_tp4_m1280 | 992.75 | 1069.33 | 0.928 | 1.88 (35.4%) | 1.74 (32.8%) | 160 (26.4%) | 148 (24.5%) |
| ds_layer_tp4_m2048 | 1253.17 | 1455.89 | 0.861 | 1.50 (28.3%) | 1.29 (24.3%) | 202 (33.4%) | 174 (28.8%) |
| ds_layer_tp4_m4096 | 2025.39 | 2387.37 | 0.848 | 0.95 (17.9%) | 0.80 (15.2%) | 250 (41.3%) | 213 (35.1%) |
| ds_layer_tp4_m8192 | 3629.04 | 4249.64 | 0.854 | 0.55 (10.4%) | 0.47 (8.9%) | 280 (46.1%) | 239 (39.4%) |
| ds_layer_tp4_m16384 | 6874.66 | 7960.49 | 0.864 | 0.32 (6.0%) | 0.27 (5.1%) | 295 (48.7%) | 255 (42.1%) |
| ds_layer_tp4_m32768 | 13536.4 | 15564.23 | 0.870 | 0.19 (3.5%) | 0.16 (3.0%) | 300 (49.5%) | 261 (43.0%) |
| mtp_dp4_m1 | 60.62 | 72.86 | 0.832 | 1.05 (19.9%) | 0.88 (16.6%) | 4.67 (0.8%) | 3.89 (0.6%) |
| mtp_dp4_m2 | 102.34 | 134.14 | 0.769 | 1.12 (21.2%) | 0.86 (16.2%) | 5.53 (0.9%) | 4.22 (0.7%) |
| mtp_dp4_m4 | 133.9 | 150.66 | 0.876 | 1.48 (27.9%) | 1.32 (24.8%) | 8.46 (1.4%) | 7.52 (1.2%) |
| mtp_dp4_m8 | 184.24 | 205.32 | 0.897 | 1.77 (33.3%) | 1.59 (29.9%) | 12.3 (2.0%) | 11.0 (1.8%) |
| mtp_dp4_m16 | 234.04 | 263.88 | 0.889 | 2.10 (39.6%) | 1.86 (35.1%) | 19.4 (3.2%) | 17.2 (2.8%) |
| mtp_dp4_m32 | 287.74 | 315.40 | 0.905 | 2.05 (38.8%) | 1.87 (35.4%) | 31.5 (5.2%) | 28.7 (4.7%) |
| mtp_dp4_m64 | 316.2 | 353.74 | 0.891 | 1.96 (37.0%) | 1.75 (33.0%) | 57.3 (9.5%) | 51.2 (8.5%) |
| mtp_dp4_m128 | 381.36 | 426.26 | 0.893 | 1.63 (30.7%) | 1.46 (27.5%) | 95.0 (15.7%) | 85.0 (14.0%) |
| mtp_dp4_m256 | 480.1 | 564.98 | 0.850 | 1.30 (24.5%) | 1.10 (20.8%) | 151 (24.9%) | 128 (21.2%) |
| mtp_dp4_m320 | 568.92 | 629.56 | 0.902 | 1.10 (20.7%) | 0.99 (18.7%) | 159 (26.3%) | 144 (23.7%) |
| mtp_dp4_m512 | 727.46 | 915.76 | 0.794 | 0.86 (16.3%) | 0.69 (12.9%) | 199 (32.9%) | 158 (26.1%) |
| mtp_dp4_m1024 | 1204.15 | 1557.25 | 0.772 | 0.53 (10.0%) | 0.41 (7.7%) | 241 (39.7%) | 186 (30.7%) |
| mtp_dp4_m2048 | 2115.87 | 2783.24 | 0.761 | 0.31 (5.9%) | 0.24 (4.5%) | 274 (45.2%) | 208 (34.4%) |
| mtp_dp4_m4096 | 4058.28 | 5314.89 | 0.764 | 0.17 (3.3%) | 0.13 (2.5%) | 286 (47.2%) | 218 (36.0%) |
| mtp_dp4_m8192 | 8145.35 | 10552.68 | 0.772 | 0.10 (1.8%) | 0.07 (1.4%) | 285 (47.0%) | 220 (36.3%) |
| mtp_layer_tp4_m1 | 23.8 | 26.18 | 0.913 | 0.99 (18.6%) | 0.90 (16.9%) | 2.97 (0.5%) | 2.70 (0.4%) |
| mtp_layer_tp4_m2 | 32.42 | 34.80 | 0.935 | 1.17 (22.0%) | 1.09 (20.5%) | 4.37 (0.7%) | 4.07 (0.7%) |
| mtp_layer_tp4_m4 | 53.9 | 54.96 | 0.981 | 1.23 (23.2%) | 1.21 (22.8%) | 5.25 (0.9%) | 5.15 (0.9%) |
| mtp_layer_tp4_m8 | 93.04 | 111.02 | 0.838 | 1.24 (23.4%) | 1.04 (19.6%) | 6.09 (1.0%) | 5.10 (0.8%) |
| mtp_layer_tp4_m16 | 124.74 | 128.10 | 0.974 | 1.64 (30.9%) | 1.60 (30.1%) | 9.08 (1.5%) | 8.84 (1.5%) |
| mtp_layer_tp4_m32 | 172.96 | 177.44 | 0.968 | 1.93 (36.5%) | 1.88 (35.6%) | 13.1 (2.2%) | 12.8 (2.1%) |
| mtp_layer_tp4_m64 | 219.36 | 229.44 | 0.956 | 2.18 (41.2%) | 2.09 (39.4%) | 20.7 (3.4%) | 19.7 (3.3%) |
| mtp_layer_tp4_m128 | 271.46 | 295.84 | 0.912 | 2.20 (41.6%) | 2.02 (38.1%) | 33.4 (5.5%) | 30.6 (5.1%) |
| mtp_layer_tp4_m256 | 304.32 | 331.40 | 0.914 | 2.04 (38.5%) | 1.87 (35.3%) | 59.5 (9.8%) | 54.7 (9.0%) |
| mtp_layer_tp4_m512 | 378.32 | 407.60 | 0.927 | 1.66 (31.3%) | 1.54 (29.1%) | 95.8 (15.8%) | 88.9 (14.7%) |
| mtp_layer_tp4_m1024 | 479.18 | 534.84 | 0.890 | 1.33 (25.2%) | 1.19 (22.5%) | 151 (25.0%) | 136 (22.4%) |
| mtp_layer_tp4_m1152 | 521.42 | 592.02 | 0.881 | 1.23 (23.2%) | 1.08 (20.4%) | 156 (25.8%) | 138 (22.7%) |
| mtp_layer_tp4_m1280 | 601.1 | 611.14 | 0.984 | 1.07 (20.2%) | 1.05 (19.9%) | 151 (24.9%) | 148 (24.5%) |
| mtp_layer_tp4_m2048 | 755.3 | 880.04 | 0.857 | 0.87 (16.5%) | 0.75 (14.1%) | 192 (31.7%) | 165 (27.2%) |
| mtp_layer_tp4_m4096 | 1278.97 | 1498.01 | 0.854 | 0.55 (10.4%) | 0.47 (8.8%) | 227 (37.4%) | 194 (31.9%) |
| mtp_layer_tp4_m8192 | 2298.81 | 2691.62 | 0.855 | 0.34 (6.4%) | 0.29 (5.5%) | 252 (41.6%) | 215 (35.5%) |
| mtp_layer_tp4_m16384 | 4437.63 | 5138.93 | 0.864 | 0.21 (4.1%) | 0.19 (3.5%) | 261 (43.1%) | 226 (37.2%) |
| mtp_layer_tp4_m32768 | 8926.59 | 10227.38 | 0.873 | 0.14 (2.7%) | 0.13 (2.4%) | 260 (42.9%) | 227 (37.4%) |
| tp2_m1 | 17.98 | 20.18 | 0.890 | 0.82 (15.4%) | 0.73 (13.7%) | 3.01 (0.5%) | 2.68 (0.4%) |
| tp2_m2 | 25.5 | 27.90 | 0.913 | 1.10 (20.7%) | 1.00 (19.0%) | 4.24 (0.7%) | 3.88 (0.6%) |
| tp2_m4 | 41.06 | 43.82 | 0.937 | 1.31 (24.7%) | 1.23 (23.1%) | 5.27 (0.9%) | 4.94 (0.8%) |
| tp2_m8 | 63.16 | 72.70 | 0.869 | 1.61 (30.4%) | 1.40 (26.4%) | 6.85 (1.1%) | 5.95 (1.0%) |
| tp2_m16 | 102.3 | 104.04 | 0.987 | 1.88 (35.4%) | 1.84 (34.8%) | 8.46 (1.4%) | 8.31 (1.4%) |
| tp2_m32 | 149.44 | 152.98 | 0.978 | 2.14 (40.5%) | 2.09 (39.5%) | 11.6 (1.9%) | 11.3 (1.9%) |
| tp2_m48 | 187.38 | 190.56 | 0.985 | 2.23 (42.1%) | 2.19 (41.4%) | 13.9 (2.3%) | 13.6 (2.2%) |
| tp2_m64 | 210.98 | 215.38 | 0.980 | 2.33 (44.0%) | 2.29 (43.1%) | 16.4 (2.7%) | 16.1 (2.7%) |
| tp2_m128 | 267.82 | 271.56 | 0.986 | 2.37 (44.7%) | 2.34 (44.1%) | 25.8 (4.3%) | 25.5 (4.2%) |
| tp2_m256 | 305.78 | 310.90 | 0.983 | 2.23 (42.1%) | 2.19 (41.4%) | 45.3 (7.5%) | 44.5 (7.3%) |
| tp2_m512 | 347.82 | 385.70 | 0.902 | 1.98 (37.4%) | 1.79 (33.7%) | 79.6 (13.1%) | 71.8 (11.8%) |
| tp2_m1024 | 457.66 | 525.68 | 0.868 | 1.52 (28.6%) | 1.32 (24.9%) | 121 (20.0%) | 105 (17.4%) |
| tp2_m2048 | 629.48 | 769.56 | 0.818 | 1.12 (21.1%) | 0.92 (17.3%) | 176 (29.0%) | 144 (23.7%) |
| tp2_m4096 | 1147.89 | 1389.09 | 0.826 | 0.63 (11.9%) | 0.52 (9.9%) | 193 (31.8%) | 159 (26.3%) |
| tp2_m8192 | 1947.57 | 2410.93 | 0.807 | 0.39 (7.4%) | 0.32 (6.0%) | 227 (37.5%) | 184 (30.3%) |
| tp2_m16384 | 3569.44 | 4546.07 | 0.785 | 0.24 (4.5%) | 0.19 (3.5%) | 248 (41.0%) | 195 (32.2%) |
| tp2_m32768 | 6852.6 | 8919.83 | 0.769 | 0.15 (2.8%) | 0.11 (2.2%) | 259 (42.7%) | 199 (32.8%) |
| tp4_m1 | 15.6 | 17.94 | 0.871 | 0.56 (10.7%) | 0.49 (9.3%) | 1.73 (0.3%) | 1.51 (0.2%) |
| tp4_m2 | 18.9 | 22.76 | 0.830 | 0.87 (16.4%) | 0.72 (13.6%) | 2.86 (0.5%) | 2.38 (0.4%) |
| tp4_m4 | 29.24 | 33.34 | 0.877 | 1.08 (20.4%) | 0.95 (17.9%) | 3.70 (0.6%) | 3.24 (0.5%) |
| tp4_m8 | 44.18 | 51.14 | 0.863 | 1.40 (26.4%) | 1.21 (22.8%) | 4.90 (0.8%) | 4.23 (0.7%) |
| tp4_m16 | 68.78 | 87.76 | 0.780 | 1.60 (30.2%) | 1.26 (23.7%) | 6.29 (1.0%) | 4.93 (0.8%) |
| tp4_m32 | 110.54 | 114.82 | 0.959 | 1.77 (33.3%) | 1.70 (32.1%) | 7.83 (1.3%) | 7.53 (1.2%) |
| tp4_m48 | 128.74 | 132.02 | 0.972 | 1.93 (36.5%) | 1.88 (35.6%) | 10.1 (1.7%) | 9.83 (1.6%) |
| tp4_m64 | 142.94 | 148.94 | 0.963 | 2.08 (39.2%) | 1.99 (37.6%) | 12.1 (2.0%) | 11.6 (1.9%) |
| tp4_m128 | 176.78 | 190.60 | 0.927 | 2.15 (40.6%) | 2.00 (37.7%) | 19.6 (3.2%) | 18.2 (3.0%) |
| tp4_m256 | 210 | 226.68 | 0.928 | 1.95 (36.9%) | 1.81 (34.1%) | 33.0 (5.4%) | 30.5 (5.0%) |
| tp4_m512 | 241.64 | 271.66 | 0.889 | 1.72 (32.5%) | 1.53 (28.9%) | 57.3 (9.5%) | 51.0 (8.4%) |
| tp4_m1024 | 309.78 | 354.86 | 0.873 | 1.36 (25.6%) | 1.19 (22.4%) | 89.4 (14.7%) | 78.0 (12.9%) |
| tp4_m2048 | 480.36 | 543.18 | 0.884 | 0.90 (16.9%) | 0.79 (15.0%) | 115 (19.0%) | 102 (16.8%) |
| tp4_m4096 | 805.86 | 911.84 | 0.884 | 0.56 (10.6%) | 0.50 (9.4%) | 137 (22.7%) | 121 (20.0%) |
| tp4_m8192 | 1388.31 | 1541.35 | 0.900 | 0.36 (6.7%) | 0.32 (6.1%) | 160 (26.3%) | 144 (23.7%) |
| tp4_m16384 | 2566.76 | 2867.52 | 0.895 | 0.23 (4.3%) | 0.20 (3.8%) | 173 (28.5%) | 154 (25.5%) |
| tp4_m32768 | 4939.39 | 5561.67 | 0.889 | 0.15 (2.8%) | 0.13 (2.5%) | 179 (29.6%) | 159 (26.3%) |

TB/s、TFLOPS = bench 给出的每次调用数据量 / 运算量 ÷ 中位耗时，括号内占峰值（带宽 5.3 TB/s、算力 606 TFLOPS）；对照 = a8w4_ptpc（MF_REF，同一 bench 进程、同一协议）

</details>

<!-- /mf:perf -->

## 5. 测试覆盖

| 基本功能：[test_mega_moe_tp_gfx942.py](../../../../../op_tests/multigpu_tests/test_mega_moe_tp_gfx942.py) `-m basic`（`commands.correctness`，27 例：25 种 last_path 各一例 + 两个空批，约 70 s） | 用例 | 结果 |
|---|---|---|
| decode 档 #1–#3：单槽 / 槽对、混合 / 槽对 + shared wave、DP 入口 | tp2_m1、m3；ds_layer_tp4_m2、m4；ds_dp4_m1；mtp_dp4_m1 | 过 |
| stream 档 #4–#11：all-reduce、sum_tp、tp_reduce、流式 Down_tp，块 16 / 32 / 64 | tp2_m7、m410、m560、m1306；tp4_m205、m560、m1306；ds_layer_tp4_m7、m769、m1025；mtp_layer_tp4_m1195；ds_dp4_m2、m26、m193；mtp_dp4_m299 | 过 |
| prefill 档 #12–#14：prefill Down_tp（bf16 mid）、分段 + SDMA（M 不整除）；空批不发 kernel | tp2_m2053、m9999；ds_layer_tp4_m1537；ds_dp4_m385；空批 tp4_m0、ds_dp4_m0 | 过 |

- 每例调两次（带 −1 掩码与 padding 行；第二次用 int64 / bf16 的非连续路由视图、NaN 预填的 out），核路径、错误位、判据、AR 各卡逐位、两次逐位、padding 行为 0。

| 性能：同一文件 `python <文件>`（`commands.bench`，100 case，每次计时都过判据与逐位检查） | case | 结果 |
|---|---|---|
| 每个形状的全部分档：AR 的 M 取 1…32768、DP 的 M_r 取 1…8192 的 2 的幂，另加档内的点（Qwen 与 DS 48、DS 1280、MTP 1152 / 1280、DS DP 12、MTP DP 320） | tp2_m*、tp4_m*（34）；ds_layer_tp4_m*、mtp_layer_tp4_m*（36）；ds_dp4_m*、mtp_dp4_m*（30） | ÷ 对照 0.76–0.99；最高 2.77 TB/s、304 TFLOPS |

| 其他覆盖：同一文件 `-m "not basic"`（`commands.verify_extra`，29 例，约 65 s） | 为什么前两类覆盖不了 | 用例 | 结果 |
|---|---|---|---|
| MTP 层其余 9 条路径行；MTP AR 层用默认组建、再 `set_weights` | 路径同基本功能行；bench 不核路径与区间端点 | test_basic 的非 basic 行（9） | 过 |
| 表外形状与非法配置、权重、参数在首个集合操作前报错，之后仍算对 | 只建表内形状、只传合法参数 | test_rejected_arguments（24 种） | 过 |
| CUDA graph 捕获、两组输入重放：AR 8 个出口、DP 3 例 | 都是 eager | test_cuda_graph（11） | 过 |
| 晚到 0.5 s 仍对；缺席时超时置错误位、报错，`reset()` 恢复 | 各卡同时启动、不超时 | test_peer_waits_and_timeouts（6） | 过 |
| bf16 mid 的精度：误差 ≤ 按行量化 f32 的 1.05 倍（TP2 M4096） | 参考与 kernel 同舍入，容差看不出 | test_mid_precision_guard | 过 |
| DP 的逐位规则：M_r 1 / 4 / 32 与 AR 相同，M_r 385 等于各卡 partial 的 f32 和 | 容差放过别的量化与求和序 | test_dp_entry_and_sum_order | 过 |

- 未覆盖：不足 4 张 gfx942 时跳过；AR 的 RCCL 回退、DP 入口退回 bf16 all-gather、真实权重精度、多 stream 并发、各卡 M_r 不同都无用例。
- 只测一部分：分派交界的上侧、分段与不分段是否逐位相同只靠 bench 判精度；graph 不含 tp_reduce 与 DP sum_tp 出口。

## 6. 风险与待定

- DS 大 M：Down_tp 里求和 WG 与计算 WG 争 CU 占位，提速只兑现一部分 → 改求和 WG 的结构；sum_tp 缓冲每卡约 105 MB（到 M1024）→ 显存紧时调小 `ar.mid_max_m`。
- bench 代表性：路由均匀随机、不重复 expert，偏斜路由下的分档边界与 ÷ 对照没评估 → 拿到真实路由分布后复测；tp2_m32 的对照随运行顺序变约 6% → 单独查。
- 共用 GPU：跨卡 kernel 在 GPU 内自旋等别卡，超过 `WAIT_S`（10 s，每档首次 300 s）就放弃、置粘滞错误位 → 独占 GPU；`check_errors()` 报错后集体 `reset()`。
- SDMA 环境：用户态队列靠 KFD ioctl 自建、复用 ROCr 的 doorbell，阈值只在 MI308X × 4 上测过 → 升级 ROCm 或换机器时复测；任一卡建不成队列自动走 #12。
- 合入 roofline 的单卡改动：差异在 TP 块、TP 参数与已删代码 → 先改路径（gfx9_fp8 → a8w4/、moe_a8w4 → moe_op），丢掉落在已删代码的 hunk，同版 black 格式化后三方合并。

## 7. 代码分层与入口

| 层 | 代码 | 职责与入口 |
|---|---|---|
| TP 层 | [mega_moe_tp_gfx942.py](../../mega_moe_tp_gfx942.py) | 建层查白名单；权重反 shuffle 后转成私有 A8W4 布局（只转一次）；分档表 `TUNE`；DP 先发入口 kernel，再调本卡 op；docstring 写接口约定与报错清单 |
| 本卡 op | [a8w4/moe_op.py](a8w4/moe_op.py) | `_flydsl_moe_a8w4_ptpc_tp` 按 M 与 R 选档、依次发 kernel（无 host 同步，可被 CUDA graph 捕获）；钩子 `_TPHooks` 换掉各档末步，它的 docstring 是接口契约 |
| kernel | [a8w4/](a8w4/) 其余文件；[decode_tp.py](decode_tp.py)、[sum_tp.py](sum_tp.py)、[tp_reduce.py](tp_reduce.py)、[down_tp.py](down_tp.py)、[quant_ag_tp.py](quant_ag_tp.py) | 本卡 kernel；跨卡 kernel（共用原语在 [common_tp.py](common_tp.py)） |
| 主机侧 | [layer_workspace.py](layer_workspace.py)、[sdma.py](sdma.py)、[layer_comm.py](layer_comm.py) | 同组实例共享的 hipIpc 对称工作区、用户态 SDMA 队列、custom all-reduce / RCCL 通信器 |
| 设计 | [kernels.md](kernels.md) | 每个 kernel 怎么排、为什么、实测 |

<!-- mf:roadmap -->
- M1 ✅ 已推送 · 维护 · 用例按 shape 重写（约 1100 行），bench 去掉 mega_tp… · [提交](https://github.com/luocheng25/aiter/commit/b067c0f8aee0532f33047dfe9126c890aff7e84e)
- M2 ✅ 已推送 · 维护 · 删死代码、只给用例用的开关、可写死的配置与调试仪表（D1–D4） · 1.000× 对 M1 · [提交](https://github.com/luocheng25/aiter/commit/bf8a9cbecb325c9158955af4df15d89e20481275)
- M3 ✅ 已推送 · 维护 · 建层时加形状白名单，删 op 与 TP 层的表外形状回退 · 1.000× 对 M2 · [提交](https://github.com/luocheng25/aiter/commit/73f90c7cdeb1175e2908a322b9ccfd77d3282c0d)
- M4 ✅ 已推送 · 维护 · 删 kernel 侧的表外回退：decode_dedup 整个文件、非 TP … · 1.001× 对 M3 · [提交](https://github.com/luocheng25/aiter/commit/da7fb893d892db23b12474e18b07fda8b503620d)
- M5 ✅ 已推送 · 维护 · 精简代码注释与 docstring，顺带删 stream 两个已走不到的 19… · 1.001× 对 M4 · [提交](https://github.com/luocheng25/aiter/commit/613ef6e9cc3127891e46409c3c046ee70f503f4b)
- M6 ✅ 已推送 · 维护 · bench 补 DS 流式 Down_tp 档与 MTP 层（AR / ag_… · [提交](https://github.com/luocheng25/aiter/commit/14e8de3085ea5d184556603dc226ffc87b8209eb)
- M7 ✅ 已推送 · 维护 · bench 补 MTP 的三个分档 case（mtp_layer_tp4_m1… · [提交](https://github.com/luocheng25/aiter/commit/50a0d322a1655cd3bc48e44e5c09585da08e989b)
- M8 ✅ 已推送 · 维护 · kernel 设计文档重写：以 kernels_v2 为底稿，补流水线理由与实… · [提交](https://github.com/luocheng25/aiter/commit/617d03606a6f8f1567b14c2c44e55ad2cdcb1d7d)
- M9 ✅ 已推送 · 维护 · 入口文档第 5 节在 GitHub 上渲染不出来：性能生成块的 </detai… · [提交](https://github.com/luocheng25/aiter/commit/f2a92d3c10b6a67e77285db39edc0e198661bcb5)
- M10 ✅ 本提交 · 维护 · 设计文档重组：README 以 v3 为底稿，第 2 节按五步 → 分档与跨卡…

下一步（本提交的承诺）：写报告

<!-- /mf:roadmap -->
