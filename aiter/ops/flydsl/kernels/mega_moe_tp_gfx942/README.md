# mega_moe_tp_gfx942：gfx942 上的 TP MoE 层

<!-- mf:summary -->
> 由 mf 生成（12-17 12:15）· 目标：把 DeepSeek-V4.1-Flash TP4 的 AR 与 DP 各档都切到 w2h 新族，输出与基线逐位相同、不慢；Flash MTP TP4 当作换参数的 Flash（w1 改 16 B、只存 w2h，AR 与 DP 都切新族，不要求逐位、过 FP32 判据、不慢）；删 Flash / MTP 独用的旧 kernel 与 8 B 布局，重写 kernels.md 并过听讲（M1–M3）；M4：Pro AR 也切 w2h 新族、ar 借 ag_rs 的权重（单节点可同时部署），删整个 TP 排法族；Pro AR 对 M4 不逐位（FP32 + 各卡与两次调用逐位），部署范围（eager ≤ 256、graph ≤ 136）几何不慢、单例最多慢 5%；Flash、MTP、Pro DP 对 M3 逐位（1× 相对冻结基线）· 已完成 5 个里程碑（含本提交 M4） · 累计 1.009× · 下一步：写报告

<!-- /mf:summary -->

`MegaMoeTPGfx942` 是 gfx942（MI308X、MI300X）上与 `MegaMoeTP` 同接口的 TP MoE 层：FP8 激活 × MXFP4 routed expert，跨卡求和融进末个 kernel。

> 读法：README 讲用法、设计概要、性能与测试覆盖，从这里开始读；每个 kernel 怎么做、为什么这样做、实测见 [kernels.md](kernels.md)，术语见它的 [1.2 术语表](kernels.md#12-符号与术语)。

## 1. 是什么与支持范围

各卡持有全部 expert 与中间维的 1/W（本卡 I）；只受理 `MODELS` 的 3 种模型层（建层时查，表外报 ValueError），每种在 AR、DP 下都支持任意批（每卡 ≤ `max_local_tokens`）：

| 模型层（`MODELS` 的名字） | 卡数 W | H | routed E | topk | 每卡 I | shared expert | 权重与档（3.1） | sglang 部署（两个实例）：AR 层（decode，注意力按头切） | sglang 部署：DP 层（prefill，注意力按 token 切） | 用例与 bench 测到的批 | DP 层每卡 `max_local_tokens` 上限（超了建层报错） |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash TP4（Flash） | 4 | 5120 | 384 | 6 | 576 | 1 个 FP8；Gate/Up 的激活（routed、shared 同）是限幅 10 的 SwiGLU：gate 夹到 ≤ 10、up 夹到 [−10, 10]，再 SiLU(gate)·up（`swiglu_limit`） | w2 只存 [w2h](kernels.md#12-符号与术语)（本卡 H/4 行 × 各卡的 I）；AR 两档（decode M 1–16、stream 17 起），DP 三档（decode `M_r` 1–4、stream 5–1120、prefill 1121 起） | eager M ≤ 256、CUDA graph M ≤ 136（`max_local_tokens` 256，借 DP 实例的权重） | `M_r` ≤ 4096（`max_local_tokens` 8192） | AR M ≤ 32768（CUDA graph ≤ 2817）、DP `M_r` ≤ 8192；`commands.bench` 7 例（AR M 1 / 16 / 256、DP `M_r` 1 / 4096、CUDA graph M 1 / 136），其余例另跑 | 33946（[H 切](kernels.md#12-符号与术语)的 route_sum / Y 按排序行读 Down 输出，偏移要在 32 位内；建层时查，公式见 [kernels.md 1.6](kernels.md#16-接新模型)、第 6 节） |
| DeepSeek-V4.1-Flash MTP TP4（MTP） | 4 | 5120 | 128 | 3 | 576 | 同上 | 同 Flash：w2 只存 w2h；AR 两档（decode M 1–12、stream 13 起），DP 三档（decode `M_r` 1–4、stream 5–960、prefill 961 起） | 未知 | 未知 | 各档用例（AR 到 M 4097、DP 到 `M_r` 1537）；`commands.bench` 3 例（AR M 1 / 64、DP `M_r` 1），bench 例到 M 32768、`M_r` 8192（另跑） | 102300（入口缓冲 < 2³¹ B） |
| DeepSeek-V4-Pro TP8（Pro） | 8（TP4 每卡 routed 权重约 205 GB，192 GB 的卡放不下；TP8 约 105 GB） | 7168 | 384 | 6 | 384 | 同上 | 同 Flash：w2 只存 w2h；AR 两档（decode M 1–12、stream 13 起），DP 三档（decode `M_r` 1–2、stream 3–576、prefill 577 起） | eager M ≤ 256、CUDA graph M ≤ 136（`max_local_tokens` 256，借 DP 实例的权重：单节点可同时部署两个实例） | 未知 | 各档用例（AR 到 M 8192、DP 到 `M_r` 4096，要 8 卡）；`commands.bench` 20 例（AR eager M 1–256 的 2 的幂 9、CUDA graph M 1 / 8 / 16 / 64 / 136、DP `M_r` 1 / 2 / 8 / 32 / 512 / 4096），bench 例 AR 到 M 32768（另跑） | 36792（同 MTP） |

| 模式 | 输入 → 输出 | 逐位相同（确定性） | 只在判据内一致 |
|---|---|---|---|
| AR（`comm_mode="ar"`） | 各卡输入相同的 x（bf16 [M, H]）与路由 → 各卡输出整层 y [M, H] | 各卡的输出（各卡输出同一个 y）；两次调用（全部档） | Flash M10–16、Pro M10–12 的 CUDA graph 重放对 eager（捕获里走 stream 档，3.2） |
| DP（`comm_mode="ag_rs"`，DP attention + TP MoE，Flash / MTP 4 卡、Pro 8 卡） | 每卡输入自己的 M_r 个 token → 输出它们的 [M_r, H]；各卡的 M_r 必须相同（不检查），凑数的 padding 行路由全 −1，输出 0，连 shared 一起丢掉 | 两次调用（全部档；各卡输出的是各自的 token，不谈各卡逐位）；同一 token 对 AR 的输出：三种层的 decode 档（x 全为 ±inf 的行除外，第 6 节） | 对 AR：三种层的 stream、prefill 档（mid 的量化与求和次序不同） |

- 对上一里程碑（M3）：Flash、MTP、Pro DP 各档逐位相同；Pro AR 换了做法、不逐位，过同一 FP32 判据，各卡与两次调用逐位（第 4 节）。
- 权重布局：MXFP4 的 w1 与 w2h 都只有 16 B 布局一种（[kernels.md 2.1](kernels.md#21-权重布局)）；不再有按 I 切的 TP 排法 w2。
- 不支持：表外的层（含不再受理的 Qwen3.8-Flash-Next TP2 / TP4）、Silu 以外的激活、fused tail、gfx950 字段、非 bf16 的 x（都在建层或首个集合操作前报错）。

## 2. 用法

```python
from aiter.ops.flydsl.mega_moe_tp_gfx942 import MegaMoeTPConfig, MegaMoeTPGfx942  # 完整契约与报错：各公开方法的 docstring

cfg = MegaMoeTPConfig(rank=rank, world_size=4, comm_mode="ar", model_dim=5120, inter_dim=576, # Flash AR；inter_dim 是本卡 I
                      experts=384, topk=6, swiglu_limit=10.0, max_local_tokens=8192)  # 每次本卡至多几个 token：AR ⌈M/W⌉，DP M_r
layer = MegaMoeTPGfx942(cfg, **weights,  # 本卡 I 切片、不补零的 MXFP4 w1 / w2 与 E8M0 w1_scale / w2_scale（MegaMoeTP 布局）
                        group=tp_group, cpu_group=tp_gloo_group)  # 默认全体进程；不传 cpu_group 时构造里对全体进程 new_group（只在部分卡上建层就要传）
ar256 = MegaMoeTPGfx942(cfg_ar256, weights_from=dp_layer, group=tp_group, cpu_group=tp_gloo_group)  # sglang 两实例，见下
layer.set_weights(**next_weights)        # 换同形状另一层的权重（只转换一次，借方仍用借走的旧权重）；有无 shared 须与构造时一致
y = layer.forward(x, topk_weights, topk_ids, out=None)  # AR：x [M, 5120] bf16、路由 [M, 7] → y [M, 5120]；给 out 就写进它
y_r = dp_layer.forward(x_r, topk_weights_r, topk_ids_r)  # DP（comm_mode="ag_rs" 建的层）：本卡 M_r 行 → [M_r, 5120]
layer.prepare([1, 2, 4, 8])              # 上线与 CUDA graph 捕获前：编译并跑一遍列表里的批（DP 按 M_r；AR 按 ⌈M/W⌉，W = 4 时 2 对应 M 5–8）
layer.check_errors(); layer.close()      # 有过等待超时就抛 RuntimeError（恢复见下）；释放权重与本实例的工作区、通信器
```

- 共用权重：`weights_from=` 读同层同组同卡另一实例的权重，不转换、不复制（sglang 两实例每层每卡[共 1782 MiB](kernels.md#21-权重布局)，不借 3528 MiB）。
- ar 实例借 ag_rs 实例的权重：三种层都借得了（两种模式都只读 w2h）；Pro 因此单节点可同时部署两个实例。
- 借的是 w1、w2h、shared 的 w1 切片与两份 shared w2 行（decode、stream 档各一份）；DP 才用的完整 shared 不借，AR 层也不存。
- 出借方没有本层要读的数组就在建层时报 ValueError（例：Pro 的出借方 `max_local_tokens` ≤ 2 时不建 stream 档的 shared w2 行）。
- `w2h_only`（构造参数）：照收、无作用（每个层都只存 w2h），留给传它的调用方。
- 工作区：每实例一份（同通信器、H、批上限的实例共用）；AR 与 decode 的状态建层时建，DP 的 H 切缓冲第一次用到时集体分配，[kernels.md 2.3](kernels.md#23-跨卡同步)。
- 集体调用：构造、`forward`、`prepare`、`reset`、`close`、`set_weights`（各卡交换 w2 行）各卡同序调；共用工作区的实例只在一条 stream 上串行用。
- shared（三种层都有，必传）：另传 FP8 `shared_w1` / `shared_w2` 及其 `_scale`（按行 f32，或 32×32 / 128×128 块 E8M0）；I 补零到 64 的倍数由层做。
- 路由：宽 `[M, topk + 1]`（末列是 shared expert，id 填 E）；重复 id 各算一条，非法 id 不检查（约定见 docstring）。
- CUDA graph：要捕获的批量先在捕获外跑过（`prepare` 或预热，同首次编译）：DP 的 SDMA x 与 H 切缓冲在第一次用到的批次才集体分配，没跑过就捕获时各卡在集合操作前抛 RuntimeError。
- 超时与恢复：跨卡 kernel 自旋等别卡，超时（10 s，某批首次 300 s）只置本卡粘滞错误位、不挂住；`check_errors()` 只查本卡（晚到的卡可能不报错），抛错即输出作废，上层跨卡汇总后一起 `reset()`。
- 运行要求：MI308X 或 MI300X（gfx942）× 4（Pro 用 8 张）、FlyDSL 0.5.3；GPU 独占、不设 CU 掩码（不死锁靠 WG 按编号派发，掩码下未验证，[2.3](kernels.md#23-跨卡同步)、[3.2 B](kernels.md#b-整层单-kernel)）。

## 3. 设计概要

- 一次调用五步：（DP 先过入口：各卡量化本卡行、汇集到各卡）→ ① 排序、按行量化 x → ② Gate/Up → ③ 行量化 mid → ④ Down → ⑤ 跨卡求和；decode 档无 ①。
- 一套 kernel、Down 按 H 切（[kernels.md 1.1](kernels.md#11-一次调用五步--三档)）：先把各卡的 mid 送到每张卡，每卡读 w2h 算本卡 H/W 列的整个 K、只送 token 和。
- M4 把最后一个按 I 切的模式（Pro AR，「TP 排法」）也换过来、删掉整套 TP 排法的 kernel：代码 15598 → 10717 行，只剩一种 w2 布局。
- kernel 生成器收形状 Spec、常量由它推出：三种层、两种模式共用同一套生成器，只差档表参数（哪些由 Spec 推出、哪些是档表字段：3.3 的表）。
- 按批大小分三档：decode 看 M，stream / prefill 看 R = M·topk/E（每个 expert 平均分到的行数，DP 的 M = W·M_r）：R 越大一份权重被越多行共用，瓶颈从读权重移到 MFMA。
- 分档怎么定：每个模型层每种模式一张[档表](kernels.md#14-分档边界与确定性)（[plan.py](plan.py)）：一行 = 上界 + 配方（decode / stream / prefill 三种），planner 按批取行、给出依次发的 kernel 步，执行器照步发射。

### 3.1 分档与跨卡求和

| 档（路径） | M 区间（AR：M；DP：M_r） | 本卡怎么算 | 跨卡怎么求和（输出 bf16 舍入次数） | 档界的依据（换形状要重测，[kernels.md 1.4](kernels.md#14-分档边界与确定性)） | 瓶颈 · 离峰值（占峰值 5.3 TB/s、2614.9 TFLOPS / 占本机可达 4.55 TB/s、1135 TFLOPS） |
|---|---|---|---|---|---|
| decode（#1 AR、#2 DP） | Flash：AR 1–16（CUDA graph 捕获里 1–9）、DP 1–4；MTP：AR 1–12、DP 1–4；Pro：AR 1–12（捕获里 1–9）、DP 1–2 | 整层一个 kernel：Gate/Up 任务把本卡 I 切片的 f32 mid 推给 W 张卡；编号在后的 Down WG 先发 w2h 的读、再等各卡的 mid，算本卡 H/W 列 × K 的一片（每 WG：Flash 32 列，MTP 与 Pro 64 列）；shared 作末槽列并进（[kernels.md 3.2 B](kernels.md#b-整层单-kernel)）；AR 的首批（Flash 与 MTP 的 M 1、Pro 的 M 1–2）由表参数 pre 让 Down 在 mid 到前先把 w2h 解码进寄存器；8 卡 AR 的 Gate/Up 任务先发 x 的读；DP 另把入口并进：编号最小的 W 个任务先推本卡行、发旗，各任务等自己 token 那行的旗 | 各片 partial 送 W 张卡（DP 只送 token 的 [home 卡](kernels.md#12-符号与术语)；8 卡时出口一组 lane 管两张卡），各卡按片序（= 卡号序）f32 加齐、拼列（1 次） | Flash AR：eager 16 沿用旧做法的界（背靠背时 stream 档受主机下发限）；捕获里 9：M10–12 走 stream 档快 2–13%，M9 冷缓存慢 3%；MTP AR 12：同窗 ≤ 12 走 decode 不慢，13 起 stream 快 1–15%；Pro AR 12：同窗 12 两档相等、14 起 stream 快，捕获里 9 / 10 交叉，先解码用到 M2（M2 对旧做法 0.95–0.99 → 1.00）；Flash DP 与 AR 同一条规则（M = 4·`M_r` ≤ 16）；MTP DP 4：`M_r` 3 / 4 走 decode 比块 16 快 13% / 5%；Pro DP 2：`M_r` 3 / 4 走 decode 比 stream 档慢 13% / 21%（都是同窗） | 读权重的延迟与指令数、kernel 与 WG 的固定开销：Flash AR M8 2.72 TB/s（51.3% / 60%），Flash DP `M_r` 2 2.57 TB/s（48.5% / 56%）；MTP AR M4 1.97 TB/s（37.2% / 43%）；Pro DP `M_r` 2 2.62 TB/s（49.3% / 57%），Pro AR M8 2.59 TB/s（48.8% / 57%） |
| AR stream（#3） | Flash 17 起（捕获里 10 起），过 2816 均分成[子批](kernels.md#12-符号与术语)；MTP 13 起，过 4096 均分成子批；Pro 13 起（捕获里 10 起），过 2816 均分成子批；每个子批一次 | 排序 → Gate/Up 收尾按行量化 mid（与 `row_quant_fp8` 逐位相同），CU 远端写进 W 张卡的[落地区](kernels.md#12-符号与术语) → Down 读 w2h 算本卡 H/W 列的整个 K（块 16 / 32 / 64，[kernels.md 3.5 F](kernels.md#f-stream-档-ar-的落地与拼列)） | 出口按槽号序 f32 加每个 token 的路由（Flash 与 Pro 7 条、MTP 4 条）、推给各卡、拼列；出口一个单元 256 列，本卡列不是 256 的倍数时 128 列（Pro 896 列）（2 次：路由行、token 和） | Flash：子批上限 2816（stream 档上限 R44），块界 R1 / R13（M 64 / 832）。MTP：子批上限 4096（R96：M2048 / 4096 比 R44 快 20% / 17%），块界 R1 / R13（42 / 554），XCD 分组从 86 起。Pro：块 16 到 136（sglang 的 graph 上限）、块 32 到 R13（832）、块 64 到 R44（2816），XCD 分组全程（同窗扫的；块 64 起点与子批上限在部署范围外，取缺省） | 读一遍权重的带宽：Flash M128 3.75 TB/s（70.7% / 82%），MTP M64 2.98 TB/s（56.2% / 65%），Pro M128 3.65 TB/s（68.9% / 80%）；分子批的大批慢于旧做法：Flash M ≥ 4096、MTP M4096、Pro M ≥ 1024（第 4 节） |
| DP stream（#4） | Flash 5–1120；MTP 5–960；Pro 3–576 | 入口直写各卡（64 个 WG）、并进确定性排序（各卡排序行号相同）；块 64 起入口只发每行首 1 KiB，其余由 Gate/Up 边算边推 → Gate/Up 收尾把 mid 按每卡 I 切片的 1×128 组量化，SDMA 边算边全收集（发包由 Gate/Up 里的一个 WG 写）；块 64：Pro（无尾组）每 WG 算一个 1×128 组（8 个 wave），Flash 与 MTP（I 带 64 尾组）每 WG 64 列、两个 WG 合一组的行最大值 → Down 读 w2h 算本卡 H/W 列的整个 K（每 WG 128 列，Flash 与 MTP 的块 64 为 256 列，[kernels.md 3.4 C](kernels.md#c-stream-down-h)） | 对端 token 的路由和由 SDMA 推给 home 卡，home 写本卡列 + 推来的列（2 次） | Flash 1120（R70）：对 prefill，均匀与 Zipf 0.7 两种路由下最坏多花相近处（交叉点约 1056 / 1250）；块界 R 1 / 25（16 / 400）。MTP 960（R90）：同窗 896 块 64 快 2.6%、960 持平、992 走 prefill 快 1.2%；块界 R4 / R20（42 / 213）。Pro 576：同窗交叉点（512 走 prefill 慢约 10%，640 / 704 走 stream 慢约 5 / 9%）；块界 32 / R25（200） | 读一遍权重的带宽与功耗墙：Flash `M_r` 32 3.70 TB/s（69.8% / 81%），512 2.25 TB/s（42.4% / 49%）；MTP `M_r` 16 2.77 TB/s（52.3% / 61%）；Pro `M_r` 32 3.51 TB/s（66.3% / 77%） |
| DP prefill（#5） | Flash ≥ 1121；MTP ≥ 961；Pro ≥ 577 | 主流先量化本卡行，x 由 SDMA 按 token 最小 routed expert 号的顺序全收集；大行 tile Gate/Up 每项只等它要的 x 行，收尾按 1×128 组量化 mid、SDMA 全收集；Down 用 128 / 256 行大 tile（256：Flash 4097 起，MTP 1537 起，Pro 1153 起）分 2 个[列组](kernels.md#12-符号与术语)算（Flash 与 MTP：256 列块 4 / 1；Pro：256 列块 3 / 128 列块 1，[kernels.md 3.4 E](kernels.md#e-prefill-大行-tile)）；shared 在侧流上只算本卡行 | 每个列组的对端 token 和由 SDMA 推给 home 卡、压在下一组 Down 下（Pro 的末组列块比前一组窄、自成一轮：非末组的路由和与推送在侧流上、与下一组 Down 并行，`M_r` 2048 快约 2%；Flash 与 MTP 两组列块同宽，留在主流：挪到侧流时 Flash `M_r` 8192 慢 6.5%）；最后拼列、加 shared（3 次） | Flash：下界见上一行；[行 tile](kernels.md#12-符号与术语) 256 从 4097（4096 换 256 慢 2.2%）。MTP：行 tile 256 从 1537（交叉点在 1366–1536 之间，每 expert 行数对 tile 的余数决定，不单调）。Pro：行 tile 256 从 1153（1280–2048 快 1.0–1.9%，1024 换 256 慢 3.3%） | MFMA 与功耗墙（时间 ≈ 能量 ÷ 墙功率）：Flash `M_r` 8192 698 TFLOPS（26.7% / 61%）；MTP `M_r` 4096 564 TFLOPS（21.6% / 50%）；Pro `M_r` 4096 656 TFLOPS（25.1% / 58%） |

| ⑤ 跨卡交换的做法（三种层） | 怎么做（传什么、CU 远端写或 SDMA、用什么旗） | 何时用、为什么这样传 | AR（M） | DP（`M_r`） |
|---|---|---|---|---|
| 整层单 kernel 的出口（`a8w4_decode_ar`、`a8w4_decode_rs`） | Gate/Up 任务把 f32 mid 写进 W 张卡的落地区，Down 把每片 partial 写进 W 张卡的出口槽（AR 每卡都收，DP 只写 home；8 卡时一组 lane 管两张卡），各卡按片序（= 卡号序）加齐、拼列；CU 远端写、数据即旗 | decode 档：交换在同一次 launch 里，Down 的权重读压在它下面 | Flash 1–16、MTP 1–12、Pro 1–12 | Flash 与 MTP 1–4、Pro 1–2 |
| H 切的出口：AR 的 mid 落地与拼列（`a8w4_gateup_stream_h_ar_bmB_sh_q` → `a8w4_hsplit_cat_lamport`）；DP 的 SDMA 全收集与推送（`a8w4_xag_sdma`、`a8w4_midag_sdma`（stream 档并进 Gate/Up）、`a8w4_sum_push*`；每卡 W − 1 条 SDMA 队列） | AR：Gate/Up 收尾把按行量化的 FP8 mid 按路由行写进 W 张卡的落地区；出口把本卡列的 token 和写进其余各卡的收件箱，各卡拼列；CU 远端写、数据即旗。DP：mid（prefill 档另有 x）按[段](kernels.md#12-符号与术语)由 SDMA 拷到各卡、写段旗（x 旗记已到行数）；prefill 档 mid 的发包 kernel 在 Gate/Up 之前发（stream 档由 Gate/Up 的一个 WG 写包），每段的包先 POLL 段计数（Gate/Up 写完自己那份就给所在段加一），到数才拷（[kernels.md 2.3](kernels.md#23-跨卡同步)）；对端 token 在本卡列的和由 SDMA 推给 home 卡（推送旗），home 拼列；stream 档的入口仍由 CU 直写 x 与路由（epoch 旗；块 64 起其余[行段](kernels.md#12-符号与术语)由 Gate/Up 推） | AR stream 档：不发旗、不计段；SDMA 版要多一个发包 kernel（关键路径上 5.5–8.3 µs），慢 0–9%（[kernels.md 3.5 F](kernels.md#f-stream-档-ar-的落地与拼列)）。DP stream / prefill 档：SDMA 不占 CU、比 CU 远端写省能量，代价是多发包 kernel（3.2） | Flash 17 起、MTP 13 起、Pro 13 起 | Flash 5–1120、≥ 1121；MTP 5–960、≥ 961；Pro 3–576、≥ 577 |

<details><summary>5 条路径（#1–#5）：各形状、各 M 依次调哪些 kernel</summary>

| # | 形状与模式 | M 区间（DP 为 M_r） | kernel 序列（省略前缀 `a8w4_`；bmB 的 B：R 不过第一个界取 16、不过第二个界取 32、否则 64，各层的两个界：Flash 与 MTP 的 AR R1 / R13，Pro AR 136 / R13，Flash DP 16 / R25，MTP DP R4 / R20，Pro DP `M_r` 32 / R25。名字的后缀：`_sh` 并进 shared（decode 叫 `_mixed`），`_q` Gate/Up 收尾量化 mid，`_h` 按 H 切，`_g128` 按 1×128 组的 scale（Gate/Up 出、Down 合并），`_ar` / `_rs` 结果给各卡 / 只给 home 卡，`_ag` 把 x 行的汇集并进来，`_det` 确定性排序（入口名后的 `_sort_det` 是并进入口；单独发时两次 launch，先 `_det_count` 计数），`_head` 入口只发每行首 1 KiB，`_pq` 本卡行已由主流量化，`lm128` / `lm256` 大行 tile 的行数，`_bnN` 列块 N 列，`_cXY` 从列块 X 起 Y 块，`_wt` 乘路由权重，`_c0` / `_c1024` 列组的起始列，`_g1` 第 2 个列组的推送，`_s` stream 档版，`_lamport` 数据即旗；`stream_prep` 排序并按行量化 x（DP 的 x 已由入口量化，只排序的叫 `stream_sort`）；`xag_order` 按 token 最小 routed expert 号给本卡行定序，`xag_sdma` / `midag_sdma` 是 x / mid 全收集的 SDMA 发包，`sum_push` 把路由和推给 home 卡；`quant_ag_pq_head` 是 DP prefill 的入口：x 已由 SDMA 发，它只推 scale 与路由；`lm_tiles` 是切行 tile 的单 WG kernel；`shared_*_gemm_*` 是 aiter 的 FlyDSL preshuffle FP8 GEMM（不在本目录），`shared_*_mid` 是本目录的 kernel；`shared_*_fork`、`shared_local_after`、`shared_join` 是侧流的分叉、放行、汇合点，`shared_mixed`、末尾不带前缀的 `hsplit_y` 是标记，都不是 kernel） | shared / 备注 |
|---|---|---|---|---|
| 1 | Flash / MTP / Pro AR | Flash 1–16（CUDA graph 捕获里 1–9）；MTP 1–12；Pro 1–12（捕获里 1–9） | `decode_ar`（整层单 kernel；Flash 与 MTP 的 M 1、Pro 的 M 1–2 是先解码 w2h 的 pre 版，标签相同） | shared 在这个 kernel 里（混合，标签末尾记 `shared_mixed`） |
| 2 | Flash / MTP / Pro DP | Flash 1–4；MTP 1–4；Pro 1–2 | `decode_rs`（整层单 kernel） | 同 #1；它把入口并进（先推本卡行、再等 token 所属卡的旗） |
| 3 | Flash / MTP / Pro AR | Flash 17 起（CUDA graph 捕获里 10 起）；MTP 13 起；Pro 13 起（捕获里 10 起） | `stream_prep` → `gateup_stream_h_ar_bmB_sh_q` → `down_stream_h_ar_bmB_sh` → `hsplit_cat_lamport`，过 Flash 与 Pro 2816、MTP 4096 分子批、每个子批一串 | shared 并进 routed，mid 在 Gate/Up 收尾按行量化（`_q`）、写进各卡落地区；routed 块按 XCD 分组发射（Flash M > 256、MTP M > 85、Pro 全程；标签不变） |
| 4 | Flash / MTP / Pro DP | Flash 5–1120；MTP 5–960；Pro 3–576 | B 取 16 / 32（Flash `M_r` ≤ 16 取 16、≤ 400 取 32，MTP ≤ 42 / ≤ 213，Pro ≤ 32 / ≤ 200）：`quant_ag_stream_sort_det` → `gateup_stream_h_rs_bmB_sh_q` → `down_stream_h_rs_bmB_sh_g128` → `route_sum_h_s` → `sum_push` → `hsplit_y_s`；块 64（Flash 401–1120、MTP 214–960、Pro 201–576）：`quant_ag_stream_head_sort_det` → `gateup_stream_h_rs_bm64_sh_ag_q` → `down_stream_h_rs_bm64_sh_g128` → 同上三个 | shared 是末条路由（对端 token 的随路由在 `route_sum_h_s` 里加、推给 home，本卡 token 的在 `hsplit_y_s` 里加）；排序并进入口；块 64 起入口只发每行首 1 KiB 与 scale、路由，其余行段由 Gate/Up 边算边推（`_ag`）；mid 在 Gate/Up 收尾按 1×128 组量化，发包由 Gate/Up 里的一个 WG 写；routed 块 4 块一组发到同一 XCD（Flash 与 MTP `M_r` ≥ 65、Pro ≥ 33；标签不变） |
| 5 | Flash / MTP / Pro DP | Flash ≥ 1121；MTP ≥ 961；Pro ≥ 577 | H 切（`last_path` 按发出顺序记，主流与侧流交错；下面分开写），主流：`row_quant_fp8` → `xag_order` → `xag_sdma` → `quant_ag_pq_head` → `stream_sort_det_count` → `stream_sort_det` → `midag_sdma` → `gateup_lm128_rs_g128` → `lm_tiles` → 两个列组的 Down 与推送 → `shared_join` → `hsplit_y`（`last_path` 末尾再记一个不带前缀的 `hsplit_y` 标记）；Flash 与 MTP 的列组：`down_lm128_rs_bn256_c04` → `route_sum_h_wt_rs_c0` → `sum_push` → `down_lm128_rs_bn256_c41` → `route_sum_h_wt_rs_c1024` → `sum_push_g1`（Flash `M_r` ≥ 4097、MTP ≥ 1537 为 `down_lm256_rs_*`）；Pro：`down_lm128_rs_bn256_c03` → `route_sum_h_wt_rs_c0` → `sum_push` → `down_lm128_rs_bn128_c61` → `route_sum_h_wt_rs_c768` → `sum_push_g1`（`M_r` ≥ 1153 为 `down_lm256_rs_*`；`route_sum_h_wt_rs_c0` → `sum_push` 发在侧流上）；侧流（主机在 `quant_ag_pq_head` 之后才发；GPU 上它只等主流 `row_quant_fp8` 之后记的事件）`shared_local_fork` → `shared_local_gemm_gateup` → `shared_local_mid`，`lm_tiles` 之后再发 `shared_local_after` → `shared_local_gemm_down` | shared 每卡只算本卡 M_r 行、在侧流上与入口并行（标签 `shared_local_*`），本卡行由主流先量化；Pro 的侧流在 shared Down GEMM 之后再跑非末组的路由和与推送，末组的路由和之前主流等侧流（推送共用一组 SDMA 队列，一次只能一个提交者）；x 行按 token 最小 routed expert 号的顺序由 SDMA 发，大行 tile Gate/Up 每项只等它要的行（要 E ≤ 510） |

</details>

### 3.2 为什么这样设计

| 决策 | 备选 | 为什么 | 代价 |
|---|---|---|---|
| 建层查模型档案 `MODELS`：每个模型层一行（名字、形状、模式、sglang 部署的批、两种模式的档表、2 个钩子：XCD 数、Gate/Up 的激活），层按 cfg 的形状与激活取它那一行；档表的行（decode / stream / prefill 三档）由 planner（纯函数，不看张量与层状态）变成本批依次发的 kernel 步，执行器按步发射；建表时还查表里用到的 kernel 对形状的前提（卡数、`H` 的倍数、路由宽、`I` 是 64 的倍数、`E` ≤ 510 等），不满足的一次列全 | 表外形状走通用回退；调参按（卡数，H，E）拼键另查一张表；分档写成层里逐档的 if 判断 | 表外形状未测未调，删回退省约 560 行代码；一个模型层的受理、部署、档界与调参集中在一行；档界与每档的选项在表里只写一处、建层时校验，CPU 用例逐行核对路径表与表规划的路径、每个表行都有路径表的行走到；kernel 的结构前提在 import 时一处报清哪条不满足 | 接新模型的步骤与前提的出路见 3.3；档界与调参换形状要重定 |
| 层直接选档、依次发各档 kernel，末步就是带跨卡求和的 kernel（跨卡角色在编译期插进本卡 Down 或出口的计算体）；Flash 与 Pro 的 AR 按是否在 CUDA graph 捕获里取两个 decode 界（捕获里到 M9，eager 到 16 / 12；层只在捕获界与 decode 末行之间看 `torch.cuda.is_current_stream_capturing()`，捕获流须是当前流） | 保留单卡 op，层经钩子换末步；Down 后统一做一次 all-reduce 或 reduce-scatter；graph 与 eager 同一个界 | 计算代码只一套、不分叉；不统一 all-reduce：H 切只送本卡列的 token 和（每卡收的字节约是整 H partial 的 1/W），decode 档省 launch 与一次舍入，带 shared 的层顺带做路由求和；按捕获选界：sglang 的 decode（bs 1–136）都在 graph 里，捕获里 Flash 的 stream 档 M10–12 比 decode 档快 2–13%，Pro 在 9 / 10 交叉；eager 背靠背受主机下发限（stream 档每次调用的 kernel 多） | 各卡要同序、同参数调用；与单卡 op（roofline）分叉，那边的改动要按档手工移植；按捕获选界：同一批（Flash M10–16、Pro M10–12）graph 重放与 eager 只在判据内一致，用例只按捕获的路径核判据；`prepare` 对这几批两档都跑 |
| 确定性：流式档每条路由写一行 routes，由求和 kernel 按槽号序相加 | Down 用 bf16 原子加进输出 | 各卡、两次调用逐位相同，求和序固定、可核对（AR / DP 的逐位关系靠它） | 每条路由多写、读一行 bf16（本卡列） |
| 全部模式按 H 切、只存 w2h：每卡算本卡 H/W 列的整个 K，跨卡收齐 mid、只送 token 和（拼列）；decode 档是读 w2h 的整层单 kernel，Down 的权重读藏住 mid 全收集（[kernels.md 3.2 B](kernels.md#b-整层单-kernel)）；每个生成器收形状 Spec，卡数、`I` 的尾组、decode 的 Down WG 列数、AR 出口的单元宽等常量由它推出（prefill 的列组与 Down 行 tile（128 / 256 行）、stream Down H 的分工是档表字段，换形状要选、要测） | 按 I 切、读 TP 排法的 w2（M3 的 Pro AR）；两种 w2 都存、按档选；为每种层各写一套 kernel | sglang 的 ar、ag_rs 两实例共用一份 w2h（`weights_from`）：Flash 每层每卡 1782 MiB，比两种都存省 596 MiB（sglang 实测 KV 池 +72%、端到端各组中位差 ≤ 0.3%），Pro 每卡省一份 routed 权重（约 105 GB），单节点可同时部署；大批的 H 切本来就快：Down 的 K 从 576 变 2304，大行 tile 每读一次 W 喂的 MFMA 是 M64 块的 2 / 4 倍，不再写回、读回按路由的整 H partial，功耗墙下省能量（DP `M_r` 8192 是 Down_tp 的 0.931×，[kernels.md 3.5 D](kernels.md#d-prefill-的全收集与推送)）；对读 TP 排法：Pro DP 的 decode / stream / prefill 几何 1.040 / 1.053 / 1.247×，MTP DP 1.33 / 1.10 / 1.50×，MTP AR 的 decode / stream 1.38 / 1.05×，Pro AR 部署范围内 14 例几何 1.019×（第 4 节）；删掉 TP 排法后代码少 31% | AR 不做 prefill 档，大批由子批代替：Flash AR M ≥ 4096、MTP AR M4096 慢 6.5%、Pro AR M ≥ 1024（块 64 的 stream 档与子批）是旧做法的 0.53–0.88×（部署只跑小批，只报实测）；Pro AR 的 eager M1 0.952×（Down WG 等最慢的远端片）、不在 bench 的 graph M96 约 0.94×（stream 档，原因没单独查）；Gate/Up 只有大行 tile 版（要 E ≤ 512），x 定序要 E ≤ 510；Flash 的 DP `max_local_tokens` ≤ 33946；Pro DP `M_r` 4–16 比读 TP 排法慢 0.1–2.5%（Gate/Up 期间 7 条 SDMA 队列的轮询拖慢读权重） |
| DP 先量化后汇集（`quant_ag`），来源卡按卡号序求和；decode 档入口并进整层单 kernel（[kernels.md 3.2 B](kernels.md#b-整层单-kernel)）；过了 decode 档入口直写消费者布局（prefill 档 Pro 16 个 WG、Flash 与 MTP 64 个；stream 档 64 个、并进确定性排序，块 64 起行汇集并进 Gate/Up，[3.1 A](kernels.md#a-dp-入口)）；DP prefill 的 shared 每卡用完整权重只算本卡 M_r 行、在侧流上与入口并行（shared Down GEMM 等主流切完行 tile 才发、Y 前汇合）；DP prefill 的 x 行由 SDMA 按 token 最小 routed expert 号的顺序拷到各卡，Gate/Up 每项只等它要的行 | all-gather bf16 再各卡量化；排序单独一次 launch；RCCL reduce-scatter；shared 折叠（按 I 切、串在入口之后）；shared Down GEMM 紧跟中间步；x 由 CU 远端写 | 字节减半、不重复量化：DP 约快 6%；decode 档再省一个 kernel 与拷贝：Pro DP8 M_r 1 / 2 0.922 / 0.956×（在 TP 排法的两 kernel 版上测）；Flash 排序并进入口：`M_r` 5–15 bench 0.960–0.981×，行边算边到：`M_r` 512 / 704 0.963–0.965 / 0.961–0.977×；RCCL 逐跳 bf16 相加，不能逐位核对；shared 藏到入口下面：Pro DP8 M_r 1024–4096 0.88–0.93×、Flash 1024–8192 0.93–0.95×，Down GEMM 移出 Gate/Up 与 Down 之间整次 −2.1–2.8%（[kernels.md 3.6 B](kernels.md#b-本地)）；SDMA 不占 CU、每 GB 比 CU 远端写省约 0.1 J：Flash `M_r` 2048–8192 bench 0.936–0.959× | 入口缓冲 W·`max_local_tokens`·(H + 128) B 要 < 2³¹：每卡至多 MTP 102300、Pro 36792，超了建层报错；每卡每层多存完整 shared 权重（Pro 63 MiB、Flash 与 MTP 33.8 MiB）、`set_weights` 成集体调用；SDMA 多 2 次 launch（主机下发约 +60–80 µs） |

### 3.3 接新模型

- 加一个模型层 = `MODELS` 加一行（形状、模式、sglang 部署的批、钩子）+ AR / DP 两张档表（界写 M 或按 R 写）+ 用例；步骤与三个例子见 [kernels.md 1.6](kernels.md#16-接新模型)。
- 只有一套 kernel：形状满足它们的前提（4 或 8 卡、`I` 是 64 的倍数、`H`/`W` 按 128 列块，prefill 要 E ≤ 510 等）就只需写表与调参；
  不满足的只能新写 kernel 变体或不开那条路径（没有别的做法可退）。MTP 与 Flash 共用全部 kernel，只差 `E`、`TOPK` 与档表。
- Pro AR 换到这套 kernel 只需改一处：AR 出口的单元宽由本卡列数推出（896 列用 128 列单元）；x 先发是另加的性能改动（下表）。
- 各层不同的地方（8 卡的 Pro 对 4 卡的 Flash / MTP，及 Flash 对 MTP）分两类：

| 档 | 由 Spec 推出（不用调；规则见 [kernels.md 1.6](kernels.md#16-接新模型)） | 档表字段与钩子（实测定的，换形状要重测：[kernels.md 1.4](kernels.md#14-分档边界与确定性)） |
|---|---|---|
| decode | Down WG 的列数：一个路由 wave 的权重寄存器（⌈`TOPK`/3⌉ 条路由 × 4 个 16 列块）≤ 128 时 64 列，否则 32 列（Flash 168 → 32；MTP 84、Pro 120 → 64）；出口 4 组 lane，每组管 W/4 张卡（8 卡管两张）；8 卡 AR 的 Gate/Up 先发 x（只在 8 卡、无入口时） | 末行（AR：Flash 16、MTP 与 Pro 12；DP `M_r`：Flash 与 MTP 4、Pro 2）；先解码的批（Flash 与 MTP 的 M1、Pro 的 M 1–2）；捕获界（Flash 与 Pro 9） |
| stream | AR 出口的单元宽（256 整除本卡列用 256 列，否则 128：Pro 896 列用 128）；Down 的 K128 步数 = W × 整组数 + 尾组并步（Flash / MTP 18、Pro 24）；DP 每卡 W − 1 条 SDMA 队列 | 块 16 / 32 / 64 的界、XCD 分组与起点、Down H 的分工、DP 入口只发的首块；AR 的子批上限（Flash 与 Pro 2816、MTP 4096）；钩子 `xcds`（Flash 与 Pro 8、MTP 4） |
| prefill（只 DP） | 发包与推送 WG 有 64·W 个线程（每条对端队列一个 wave）；x 段行数 = min(768, 4 MiB ÷ H 取到 64 的倍数)（Pro 576） | 档的下界（Flash 1121、MTP 961、Pro 577）；Down 行 tile 换 256 行的界；列组（Flash 与 MTP 256 列 × 4 + 1，Pro 256 列 × 3 + 128 列 × 1）；入口 WG 数（Flash 与 MTP 64、Pro 16） |

- 每个 DP 层建层时查 H 切的 32 位偏移（Flash 上限 33946，MTP / Pro 不会多拒；式子见 [kernels.md 1.6](kernels.md#16-接新模型)）。
- 建 `MODELS`（import）时先查表的行序与配方，再查表里 kernel 对形状的前提（卡数、H 的倍数、路由宽、I 的倍数、E 的上限、激活），一次列全；只拒不放。
- 建表不查、到设权重或编译时才断言：shared 只收一个与 routed 同 H、I 的 FP8；各生成器对 Spec 的断言（与前提同一个常量）。
- 档界与调参没有可移植的成本模型：写成 H、I、R、字节的规则直接套，阈值与写成具体 M 的界都要在新形状上同窗重测（各项见 [kernels.md 1.6](kernels.md#16-接新模型)）。

## 4. 性能与精度

M4 对冻结基线（`52a4f1a14e` = M3 + bench 加 Pro graph 例，代码同 M4a；8 卡 30 例）几何 1.009×（噪声 ±0.60%；对 M4a 1.007×）。
Pro AR 换到 H 切：部署范围内 14 例几何 1.019×（对 M4a 1.014×；要求 ≥ 1.0、单例最多慢 5%），最慢 eager M1 0.952×（用户接受 ≤ 8%）。

| 档（`commands.bench` 的例数） | 本实现 ÷ 冻结基线（几何，最慢–最快） | 本实现 / 冻结基线的 TB/s 或 TFLOPS（占峰值） | 结论 |
|---|---|---|---|
| Pro AR decode，eager M 1–8（4）、graph M 1 / 8（2） | 1.014×（0.952–1.075） | M8 2.59 / 2.48 TB/s（48.8% / 46.8%） | 整层单 kernel 对旧的两个 kernel：eager M4 / M8、graph M1 快 4–8%；eager M1 0.952（Down WG 等最慢的远端片约 8k 周期；本卡先加 8 片再发的出口变体缩不短这条链，没做），M2 0.994（先解码用到 M2 后持平），graph M8 0.975 |
| Pro AR stream，eager M 16–256（5）、graph M 16–136（3） | 1.022×（0.973–1.102） | M128 3.65 / 3.69 TB/s（68.9% / 69.7%） | stream 档从 13 起（旧做法的 decode 档到 22）：M16、graph M16 快约 10%，M32 快 5%，其余持平到慢 3%（graph M136 0.973） |
| 守护：Pro DP（6）、Flash（7）、MTP（3） | 1.000×（0.989–1.012；对 M4a 1.001×，0.993–1.021） | 见下面的生成块 | 代码路径的 ISA 只改名、同内容，输出逐位同：持平（噪声内） |

- Pro AR 范围外（M ≥ 1024，不进 bench、不考核）：同窗一轮是旧做法的 0.53–0.88×（M512 1.03×）：
  到 2816 是块 64 的 stream 档对 `Down_tp`（0.78–0.88×），过 2816 是子批对 prefill 档（0.53–0.63×）。
- Pro AR 不在 bench 的部署点：graph M96 约 0.94×（stream 档；块 16 / 32、各种 XCD 分组都在 0.93–0.945，原因没单独查，用户接受）；M1 / M2 跨进程波动约 ±3%。
- M1–M3 对原冻结基线（aiter `31745ad754`，4 卡 46 例）几何 1.068×：MTP 换到 H 切快 1.03–1.65×（AR M4096 慢 6.5%），Flash 各档 0.973–1.043×。
- 测法：两边跑同一冻结 bench（每次调用先冲 512 MiB 缓存、空等、对齐各卡，4 组输入 30 次取中位、取最慢卡），同一组 8 卡上冻结基线、M4a 与 M4 三方交替 4 轮。
- 对照只看冻结基线；生成块的「对照」列是冻结 bench 自带的 MF_REF `a8w4_ptpc`（单卡 op + 冻结的集合通信，同进程），不作目标。
- 精度：r 为独立 FP32 参考，o 全有限、calc_diff = 1 − 2Σ(o·r)/Σ(o²+r²) ≤ 1e-3、err_ratio = max|o−r|/max|r| ≤ 4.5%。
- 逐位：Flash、MTP、Pro DP 与 M3 逐位；Pro AR 不逐位，用例与 bench 的每次计时都过 FP32 判据，另核各卡、两次调用逐位。
- MTP 对原冻结基线不逐位（w1 改 16 B 布局、换到 H 切），过同一判据、两次调用逐位。

<!-- mf:perf -->
基线来源（mf 记录）：12-17 03:47 冻结于提交 `52a4f1a14e`，bench 跑 3 次取中位数，GPU0,1,2,3,4,5,6,7，噪声 ±0.45%；bench 命令 `{task_dir}/venv/bin/python op_tests/multigpu_tests/test_mega_moe_tp_gfx942.py --cases pro_layer_tp8_m1 pro_layer_tp8_m2 pro_layer_tp8_m4 pro_layer_tp8_m8 pro…`。对照实现与精度参考的来源见本节手写部分。

最近的性能里程碑 M4：相对冻结基线 1.009×，相对 M4a 1.007×（mf 复核 V16：同卡 ABBA 4 对，GPU0,1,2,3,4,5,6,7，噪声 ±0.60%）。

<details><summary>逐 case（30 个，mf 生成）</summary>

| case | 基线 | 当前 | 累计加速 | 增量加速 | 对照 µs | 当前/对照 | 基线 TB/s | 当前 TB/s | 对照 TB/s | 基线 TFLOPS | 当前 TFLOPS | 对照 TFLOPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ds_dp4_m1 | 54.5 | 54.09 | 1.004× | 1.005× | 138.54 | 0.391 | 2.26 (42.7%) | 2.28 (43.0%) | 0.89 (16.8%) | 9.09 (0.3%) | 9.16 (0.4%) | 3.58 (0.1%) |
| ds_dp4_m4096 | 3336.88 | 3298.74 | 1.012× | 1.019× | 6155.79 | 0.536 | 0.58 (10.9%) | 0.58 (11.0%) | 0.31 (5.9%) | 608 (23.3%) | 615 (23.5%) | 330 (12.6%) |
| ds_layer_tp4_g1 | 19.24 | 19.26 | 0.999× | 0.994× | 18.77 | 1.029 | 1.96 (37.0%) | 1.96 (37.0%) | 2.01 (38.0%) | 6.44 (0.2%) | 6.43 (0.2%) | 6.60 (0.3%) |
| ds_layer_tp4_g136 | 481.105 | 481.7 | 0.998× | 1.002× | 495.98 | 0.970 | 3.42 (64.5%) | 3.42 (64.5%) | 3.32 (62.6%) | 35.0 (1.3%) | 35.0 (1.3%) | 34.0 (1.3%) |
| ds_layer_tp4_m1 | 20.915 | 20.93 | 0.998× | 0.997× | 30.11 | 0.695 | 1.81 (34.1%) | 1.80 (34.0%) | 1.25 (23.7%) | 5.92 (0.2%) | 5.92 (0.2%) | 4.11 (0.2%) |
| ds_layer_tp4_m16 | 156.85 | 156.455 | 1.002× | 1.000× | 157.99 | 0.990 | 2.65 (49.9%) | 2.65 (50.0%) | 2.63 (49.6%) | 12.6 (0.5%) | 12.7 (0.5%) | 12.5 (0.5%) |
| ds_layer_tp4_m256 | 508.35 | 507.77 | 1.001× | 1.000× | 526.90 | 0.963 | 3.56 (67.2%) | 3.56 (67.3%) | 3.43 (64.8%) | 62.4 (2.4%) | 62.4 (2.4%) | 60.2 (2.3%) |
| mtp_dp4_m1 | 37.28 | 37.51 | 0.995× | 0.999× | 65.51 | 0.573 | 1.78 (33.6%) | 1.77 (33.3%) | 1.01 (19.1%) | 7.59 (0.3%) | 7.55 (0.3%) | 4.32 (0.2%) |
| mtp_layer_tp4_m1 | 15.67 | 15.65 | 1.000× | 0.995× | 23.66 | 0.661 | 1.50 (28.3%) | 1.50 (28.3%) | 0.99 (18.7%) | 4.52 (0.2%) | 4.52 (0.2%) | 2.99 (0.1%) |
| mtp_layer_tp4_m64 | 167.72 | 167.22 | 1.001× | 1.003× | 182.95 | 0.914 | 2.96 (55.8%) | 2.96 (55.9%) | 2.71 (51.1%) | 27.0 (1.0%) | 27.1 (1.0%) | 24.8 (0.9%) |
| pro_dp8_m1 | 85.7 | 86.01 | 0.996× | 0.994× | 133.97 | 0.642 | 2.41 (45.4%) | 2.40 (45.2%) | 1.54 (29.0%) | 10.8 (0.4%) | 10.8 (0.4%) | 6.90 (0.3%) |
| pro_dp8_m2 | 149.54 | 148.72 | 1.005× | 1.004× | 172.79 | 0.861 | 2.59 (48.9%) | 2.61 (49.2%) | 2.24 (42.3%) | 12.4 (0.5%) | 12.4 (0.5%) | 10.7 (0.4%) |
| pro_dp8_m8 | 324.415 | 326.35 | 0.995× | 0.995× | 342.50 | 0.952 | 3.41 (64.4%) | 3.39 (64.0%) | 3.23 (61.0%) | 22.8 (0.9%) | 22.7 (0.9%) | 21.6 (0.8%) |
| pro_dp8_m32 | 483.23 | 483.53 | 0.999× | 1.001× | 512.15 | 0.944 | 3.50 (66.1%) | 3.50 (66.1%) | 3.31 (62.4%) | 61.2 (2.3%) | 61.2 (2.3%) | 57.8 (2.2%) |
| pro_dp8_m512 | 1244.39 | 1246.32 | 1.000× | 1.002× | 1765.13 | 0.706 | 1.39 (26.2%) | 1.39 (26.2%) | 0.98 (18.5%) | 381 (14.6%) | 380 (14.5%) | 268 (10.3%) |
| pro_dp8_m4096 | 5777.67 | 5839.99 | 0.989× | 0.998× | 11607.33 | 0.503 | 0.32 (6.0%) | 0.31 (5.9%) | 0.16 (3.0%) | 656 (25.1%) | 649 (24.8%) | 326 (12.5%) |
| pro_layer_tp8_g1 | 18.51 | 17.57 | 1.060× | 1.025× | 18.82 | 0.934 | 1.89 (35.7%) | 1.99 (37.6%) | 1.86 (35.1%) | 6.25 (0.2%) | 6.58 (0.3%) | 6.14 (0.2%) |
| pro_layer_tp8_g8 | 82.48 | 84.605 | 0.975× | 0.975× | 93.33 | 0.907 | 2.57 (48.5%) | 2.51 (47.3%) | 2.27 (42.9%) | 11.2 (0.4%) | 10.9 (0.4%) | 9.91 (0.4%) |
| pro_layer_tp8_g16 | 149.905 | 136.88 | 1.094× | 1.097× | 134.02 | 1.024 | 2.57 (48.4%) | 2.81 (53.0%) | 2.87 (54.1%) | 12.3 (0.5%) | 13.5 (0.5%) | 13.8 (0.5%) |
| pro_layer_tp8_g64 | 356.935 | 358.745 | 0.995× | 0.997× | 353.18 | 1.016 | 3.05 (57.5%) | 3.03 (57.3%) | 3.08 (58.2%) | 20.7 (0.8%) | 20.6 (0.8%) | 20.9 (0.8%) |
| pro_layer_tp8_g136 | 462.205 | 474.965 | 0.973× | 0.958× | 470.15 | 1.010 | 3.27 (61.7%) | 3.18 (60.1%) | 3.22 (60.7%) | 34.0 (1.3%) | 33.1 (1.3%) | 33.4 (1.3%) |
| pro_layer_tp8_m1 | 19.91 | 20.905 | 0.956× | 0.945× | 30.19 | 0.687 | 1.76 (33.2%) | 1.67 (31.6%) | 1.16 (21.9%) | 5.81 (0.2%) | 5.53 (0.2%) | 3.83 (0.1%) |
| pro_layer_tp8_m2 | 29.935 | 30.12 | 1.006× | 0.997× | 44.50 | 0.675 | 2.02 (38.2%) | 2.01 (38.0%) | 1.36 (25.7%) | 7.73 (0.3%) | 7.68 (0.3%) | 5.20 (0.2%) |
| pro_layer_tp8_m4 | 46.82 | 43.55 | 1.073× | 1.063× | 73.11 | 0.596 | 2.41 (45.5%) | 2.59 (48.9%) | 1.54 (29.1%) | 9.88 (0.4%) | 10.6 (0.4%) | 6.33 (0.2%) |
| pro_layer_tp8_m8 | 85.46 | 81.97 | 1.044× | 1.042× | 112.56 | 0.730 | 2.48 (46.8%) | 2.59 (48.8%) | 1.88 (35.5%) | 10.8 (0.4%) | 11.3 (0.4%) | 8.22 (0.3%) |
| pro_layer_tp8_m16 | 148.18 | 134.49 | 1.102× | 1.102× | 150.89 | 0.891 | 2.60 (49.0%) | 2.86 (53.9%) | 2.55 (48.1%) | 12.5 (0.5%) | 13.8 (0.5%) | 12.3 (0.5%) |
| pro_layer_tp8_m32 | 219.03 | 208.41 | 1.048× | 1.047× | 219.36 | 0.951 | 3.10 (58.5%) | 3.26 (61.5%) | 3.10 (58.5%) | 16.9 (0.6%) | 17.8 (0.7%) | 16.9 (0.6%) |
| pro_layer_tp8_m64 | 305.975 | 311.93 | 0.980× | 0.977× | 312.21 | 1.000 | 3.56 (67.1%) | 3.49 (65.8%) | 3.49 (65.8%) | 24.2 (0.9%) | 23.7 (0.9%) | 23.7 (0.9%) |
| pro_layer_tp8_m128 | 404.48 | 409.12 | 0.988× | 0.990× | 423.39 | 0.965 | 3.69 (69.7%) | 3.65 (68.9%) | 3.53 (66.6%) | 36.6 (1.4%) | 36.2 (1.4%) | 35.0 (1.3%) |
| pro_layer_tp8_m256 | 478.79 | 480.33 | 0.998× | 0.996× | 490.94 | 0.977 | 3.55 (67.0%) | 3.54 (66.8%) | 3.47 (65.4%) | 61.8 (2.4%) | 61.6 (2.4%) | 60.3 (2.3%) |

TB/s、TFLOPS = bench 给出的每次调用数据量 / 运算量 ÷ 中位耗时，括号内占峰值（带宽 5.3 TB/s、算力 2614.9 TFLOPS）；对照 = a8w4_ptpc（MF_REF，同一 bench 进程、同一协议）

</details>

<!-- /mf:perf -->

## 5. 测试覆盖

| 基本功能：[test_mega_moe_tp_gfx942.py](../../../../../op_tests/multigpu_tests/test_mega_moe_tp_gfx942.py) `-m basic`（`commands.correctness`，50 例，8 卡）：每种 last_path 各一例（4 卡与 8 卡各算，Flash 与 MTP 同标签时取先出现的一例；Pro AR 6 种、Pro DP 6 种）、sglang ar 实例的 4 种层各一例、两个空批、工作区垃圾 17 例、档表核对与路径预算 3 例；每例调两次（第二次用 int64 / bf16 的非连续路由视图写进 NaN 预填的 out），核路径、错误位、判据、两次调用逐位（AR 另核各卡逐位）、padding 行为 0、out 原样返回；各层另核不再持有本卡 I 切片的 shared w2（`shared_w2` / `shared_w2_scale`：已换成交换来的本卡 H/W 行） | 用例 | 结果 |
|---|---|---|
| decode 档 #1、#2：整层单 kernel，AR 版（Flash 的 M1、Pro 的 M 1–2 是先解码的版本；Pro AR 的 Gate/Up 任务先发 x）与 DP 版（入口并进）；MTP 的版本 Down WG 64 列、带 64 尾组，basic 里只由垃圾用例走到、核重跑逐位；sglang 的 ar 实例（`max_local_tokens` 256，借 DP 或 `w2h_only=True` 的层：输出与自持层逐位相同，借来的层只持有出借方的权重张量）；整层单 kernel 在分配器空闲块填垃圾后再调同一批（落地区、出口槽与奇偶字是协议状态，不填） | ds_layer_tp4_m1；ds_dp4_m1；pro_layer_tp8_m1；pro_dp8_m1；ds_borrow_tp4_m2、ds_w2h_borrow_tp4_m4、ds_w2h_borrow_dp_tp4_m4；test_workspace_garbage：ds_layer_tp4_m4、mtp_layer_tp4_m4、ds_dp4_m4、mtp_dp4_m4、pro_dp8_m2、pro_layer_tp8_m4 | 过 |
| stream 档 #3、#4：AR 的 H 切（三种层同标签）：块 16 / 32 / 64（mid 按行 scale 写进各卡落地区、Down H 读 w2h、出口拼列；Pro 的出口 128 列单元）与过子批上限的子批（Flash 与 Pro 2817 两个、8192 三个）；DP：块 16 / 32（入口并进确定性排序）与块 64（入口只发首块、Gate/Up 推行；Pro 每 WG 一个 1×128 组），mid 的发包并进 Gate/Up；sglang ar 实例的 M1024；垃圾用例（落地区、收件箱与奇偶是协议状态，不填；再调时路由止于 4 KiB 页界、起点不按 16 B 对齐） | ds_layer_tp4_m17、m65、m2817、m8192；mtp_layer_tp4_m1025；pro_layer_tp8_m13、m137、m833、m2817、m8192；ds_ar256_tp4_m1024；ds_dp4_m5、m256；mtp_dp4_m214；pro_dp8_m3、m33、m201；test_workspace_garbage：ds_layer_tp4_m17、mtp_layer_tp4_m13、pro_layer_tp8_m13、ds_dp4_m5、m401、mtp_dp4_m214、pro_dp8_m201 | 过 |
| prefill 档 #5：DP 的 H 切（三种层；x 按 token 最小 expert 号的顺序由 SDMA 全收集，大行 tile Gate/Up 按项等 x、取票、收尾按 1×128 组量化，确定性排序两次 launch，mid 全收集与推送，Down 合并组 scale，2 个列组，侧流 shared Down GEMM 在切行 tile 之后发、最后一次 launch 前汇合；行 tile 128、256 各一例）；H 切的持久缓冲与空闲块填垃圾后再调同一批；空批不发 kernel | ds_dp4_m1409、m4097；pro_dp8_m577、m1153；test_workspace_garbage：ds_dp4_m1536、m4097、mtp_dp4_m961、pro_dp8_m577；空批 ds_layer_tp4_m0、ds_dp4_m0 | 过 |
| 分档（档表）：planner 按各层档表规划路径表每行与 GRAPH 每例（捕获里）：规划出的 kernel 序列与路径表逐字相同（含 AR 过上限的子批），bf16 mid 的行恰是 prefill 档；各表每行（本形状的批走得到的）至少被一行路径表或 GRAPH 例规划到；路径预算：每个（模型、模式、档）规划出的结构签名 ≤ 2 种（现在都只有 1 种）（CPU，不建层） | test_paths_planned、test_tables_covered、test_path_budget | 过（CPU） |

| 性能：同一文件 `python <文件> --cases <例>`（`commands.bench` 在 8 卡上跑 30 例，M4a 重新冻结（噪声 ±0.45%）：Pro AR eager M 1–256 的 2 的幂（9）；Pro AR CUDA graph M 1 / 8 / 16 / 64 / 136（5：sglang 的 Pro decode ar 实例在 graph 里跑 M ≤ 136，这几例加进了受保护 bench 区的 graph 例表）；守护 Pro DP `M_r` 1 / 2 / 8 / 32 / 512 / 4096（6）、Flash AR M 1 / 16 / 256、DP `M_r` 1 / 4096、graph M 1 / 136（7）、MTP AR M 1 / 64、DP `M_r` 1（3）；其余例同法另跑；每次计时都过判据与逐位检查（graph 例核最后一次重放）；起池时先自检两实现的 shared 侧流都与主流并发，否则退出） | case | 结果 |
|---|---|---|
| 每个形状的全部分档：AR 的 M 取 1…32768、DP 的 M_r 取 1…8192（Pro 到 4096）的 2 的幂，另加档内的点；Flash TP4 另有 CUDA graph 口径 11 例、Pro TP8 5 例（sglang 的 decode：捕获里 decode 档到 9、之后是 stream 档；计时协议见 bench 注释）；`ds_w2h_*` 8 例：层多传 `w2h_only=True`，构造与同 M 的 `ds_*` 例相同 | ds_layer_tp4_m*、mtp_layer_tp4_m*；ds_dp4_m*、mtp_dp4_m*；pro_layer_tp8_m*、pro_dp8_m*；ds_layer_tp4_g*、pro_layer_tp8_g*；ds_w2h_tp4_g*、ds_w2h_dp4_m* | 30 例对冻结基线的结果见第 4 节；`--kernels`（手动开）另打印每个 kernel 的 TFLOPS、TB/s（整层单 kernel 与入口、发包、推送 kernel 没有模型，记 `?`） |

| 其他覆盖：同一文件 `-m "not basic"`（`commands.verify_extra`，152 例，8 卡） | 为什么前两类覆盖不了 | 用例 | 结果 |
|---|---|---|---|
| 其余路径行：Flash 37 条、MTP AR 12 条、MTP DP 16 条（各档首末批、块界两侧、sglang 的补齐点、子批前后，同 M3）；Pro AR 9 条（decode 的 2、5、9、10 与末行 12，stream 块 16 的末行 136、块 32 的 256 与末行 832、子批前的末批 2816）；Pro DP 14 条（各档末行与块界、行 tile 与 x 分段的批）；传了 `w2h_only=True` 的层另比同形状的层逐位相同；层先用另一组权重建好、再 `set_weights` | 路径同基本功能行；bench 不核路径与区间端点、不比两次调用，也不建借权重的层 | test_basic 的非 basic 行 | 过 |
| 表外的层、非法配置、权重、参数在首个集合操作前报错，之后仍算对；`weights_from` 的各种误用与出借方缺本层要读的数组；E8M0 码 255；档表违反建表规则时建 `MODELS` 行即报 ValueError（每条规则一例），形状破了 kernel 前提时一次列出（每条前提一例，[kernels.md 1.6](kernels.md#16-接新模型) 的规则名） | 只建表内形状、只传合法参数；`MODELS` 里只有合法的档表 | test_rejected_arguments；test_tables_checked（CPU） | 过 |
| DP 层建层时查 H 切的 32 位偏移：Flash `max_local_tokens` 到 33946（33947 报错），MTP / Pro 到各自入口缓冲的上限（102300 / 36792）都不拒 | 要每卡 3 万–10 万行的批，用例与 bench 的层到不了 | test_hsplit_offsets_checked（CPU）；33947 的报错在 test_rejected_arguments | 过 |
| 实例的生命周期：借来的权重归借方（Flash、MTP 与 Pro 的 ar 实例借 ag_rs 层：Pro M2 / 13 / 136，stream 档的 shared w2 行（128×128 块 scale）取自出借方的汇集；出借方换权重、再 `close`，借方的输出始终与自建权重的层逐位相同）；自带 gloo 组的通信器在调用之间关闭（池里不传 `cpu_group` 建的层，4 卡池 MTP AR、8 卡池 Pro AR） | 用例与 bench 的层建一次、只设一次权重、开到池退出 | test_borrowed_weights_outlive_lender（Flash、MTP、Pro）、test_own_gloo_group_close | 过 |
| CUDA graph 捕获、两组输入重放：Flash AR M1 / 2 / 4 / 9 / 10 / 16 / 17 / 833 / 2817，MTP AR 13 / 4097，Pro AR M1 / 5 / 9 / 10 / 12 / 13 / 136 / 2817（10 / 12 捕获里走 stream 档，按 `GRAPH_PATH` 核），DP 的三档（Flash、MTP、Pro）；sglang ar 实例 M2 / 13；两种 H 切各用一层捕获它的首个 H 切批次：没在捕获外跑过时各卡在集合操作之前报错，`prepare` 后再捕获；每例重放后再 eager 调一次，输出与重放逐位相同（`GRAPH_PATH` 的批除外） | 都是 eager；H 切的缓冲在第一次 H 切批次才建；AR 的档界在捕获里另取 | test_cuda_graph | 过 |
| 晚到 0.5 s 仍对；缺席时超时置错误位、报错，`reset()` 恢复：Flash AR M4 / 17、Pro AR M5（decode）/ 13 / 2817（stream 与子批：Down H 等各卡写来的 mid 行、出口等各卡的列）；DP：Flash 与 Pro 的三档、MTP 的 decode；sglang ar 实例 M17；DP 形状晚到的那次之前先调一次同组 AR 层（decode 状态按模式各一套） | 各卡同时启动、不超时 | test_peer_waits_and_timeouts | 过 |
| mid 量化的精度守护（bf16 mid 对按行量化 f32、H 切的 1×128 对按行，Flash 与 Pro DP）；DP 的逐位规则：三种层 `M_r` 1 的输出与 AR 相同（两边都是整层单 kernel），stream 块 64 与 prefill 的输出与各卡 partial 之和按 FP32 参考判 | 参考与 kernel 同舍入、同分组，容差看不出；容差放过别的量化与求和序 | test_mid_precision_guard、test_hsplit_g128_precision_guard、test_dp_entry_and_sum_order | 过 |
| 未覆盖：`MODELS` 里形状对上、模式不在该行的拒绝；多种激活；建表前提挡在前面的 kernel 内断言；路由越读本身的访存错；真实权重精度、多 stream 并发、各卡 M_r 不同、建工作区出错清理；分块转换与两实例的显存；sglang 两实例的端到端（Flash 只在仓库外核过，Pro 没跑）；Pro AR 范围外大批只在 bench 例另跑、不核路径；仓库外另有跨树逐位核对（四池：Flash、MTP、Pro DP 对 M3 全同，Pro AR 预期改变，同名 kernel 的 ISA 只改名、同内容） | — | — | — |

## 6. 风险与待定

- Pro AR 余量：eager M1 0.952×、graph M8 / M136 0.975 / 0.973×、M96 约 0.94×、范围外大批 0.53–0.88× → 用户已接受；大批再做 AR prefill 档。
- Pro DP 对 EP 对照（[hybrid-eval](https://github.com/tingqli/aiter/commits/tmp/mega-gfx942-hybrid-eval/) 加同一份 shared）`M_r` 512 / 2048 / 4096 为 1.068 / 1.109 / 1.061× → 已接受，另做。
- 代表性：调参不分设备（三种层都按 MI300X）；用例与 bench 只用均匀路由，Flash 的 H 切界只按均匀与 Zipf 0.7 定；
  x 全为 ±inf 的行在 decode 档出有限值、DP 与 AR 不同 → 复测或按设备分行、定语义。
- 32 位偏移：只有 route_sum / Y 按排序行读 Down 输出这一处受限：每个 DP 层建层时查，Flash `max_local_tokens` ≤ 33946；
  MTP、Pro 到 69237 / 24462 才越界，高于 forward 的 2³¹ 检查放行的 52428 / 18724，不会报 → 后续可选：分块 64 位偏移放宽 Flash。
- 平台依赖：跨卡等待与整层单 kernel 不卡死靠各 XCD 内按 WG 编号派发，失效即超时报错；launcher 靠 FlyDSL 0.5.3 内部实现 → 换卡、升级时复跑超时用例。

## 7. 代码与文档索引

| 层 | 代码 | 职责与入口 |
|---|---|---|
| TP 层 | [mega_moe_tp_gfx942.py](../../mega_moe_tp_gfx942.py)、[plan.py](plan.py)、[exec.py](exec.py) | 建层查模型档案 `MODELS`（每个模型层一行：形状、模式、sglang 部署、钩子 `xcds` / `act`、两张档表）；每次调用先校验参数（两种模式同一份），planner 按档表规划本批，执行器 exec.py 按规划的步依次发 kernel（DP 的入口、shared 的侧流链都是其中的步；无 host 同步，可被 CUDA graph 捕获，AR 过末行时分子批）；docstring 写接口约定与报错清单；plan.py 放档表的数据模型（`Decode` / `Stream` / `Prefill` / `Table`）、规划与建表校验（表的规则与 kernel 前提） |
| 权重 | [weights.py](weights.py) | 层把 MegaMoeTP 布局的权重交给它，按 expert 分块反 shuffle、转成私有 A8W4 布局（只转一次；每块 16 MiB 的 fp4 码，临时量在私有分配器池里、转完还给设备，构造峰值只比建完多约 120 MiB；w1 与 w2h 只有 16 B 布局一种，[kernels.md 2.1](kernels.md#21-权重布局)）；w2 各卡交换成 w2h（逐块 all-to-all 再转；K 序 `w2_k_order`：无尾组时即自然序）；shared（FP8）：每层存本卡 I 切片的 w1（stream 档并进用的按 routed 解码后的顺序再预排一份，[kernels.md 3.6 C](kernels.md#c-并进-routed)）与 w2 的本卡 H/W 行 × 各卡的 I（各卡交换得来，decode、stream 档各一份；本卡切片的 w2 不留）；DP 层另把各卡的切片拼成完整的 shared（w1、w2 都是整份，prefill 档在侧流上算本卡行，[kernels.md 3.6 B](kernels.md#b-本地)），AR 层不存 |
| kernel | [spec.py](spec.py)、[decode.py](decode.py)、[entry.py](entry.py)、[cross_rank.py](cross_rank.py)、[stream.py](stream.py)、[gateup_s.py](gateup_s.py)、[down_s.py](down_s.py)、[gateup_lm.py](gateup_lm.py)、[down_lm.py](down_lm.py)、[xfer.py](xfer.py)、[hsplit.py](hsplit.py)、[common.py](common.py) | 形状 Spec 与前提（spec.py）；decode 档的整层单 kernel（AR 与 DP 两种模式，DP 并进入口）；DP 入口 `quant_ag` 与 stream 档的入口并确定性排序（cross_rank.py、entry.py）；排序 `stream_prep`（stream.py）；stream 档的 Gate/Up 与 Down H（AR 写各卡落地区，DP 内含 mid 的发包）；prefill 档的大行 tile Gate/Up 与 Down；x 定序与 SDMA 的发包、推送（xfer.py）；行 tile、路由和、Y 与 AR 的拼列出口（hsplit.py）；共用原语、16 B 布局的解码、激活表、launcher 工厂与 `row_quant_fp8`、shared 的 mid（common.py）；源码只留调用契约与关键不变量，怎么排、为什么、实测见 [kernels.md](kernels.md) |
| 主机侧 | [host.py](host.py)、[sdma.py](sdma.py) | 同组实例共享的 hipIpc 对称工作区：H 切的落地槽（stream 版在细粒度内存）、x 的行表与需求表、推送暂存，按同卡数、同 H 的 DP 层中最大的建，第一次用到时集体分配（捕获里报错）；建层时就建的状态按模式与（路由宽，I）各一套：整层单 kernel 的落地区、出口槽与奇偶字（DP 另有入口旗与调用计数），AR stream 档的落地区、出口收件箱与奇偶字；TP 组的通信器；H 切的用户态 SDMA 队列（主机建队列，包由 kernel 写） |

- kernel 设计（任务划分、流水线、理由与实测）：[kernels.md](kernels.md)；接口契约与报错清单：代码 docstring。
- 里程碑（每个提交写了改了什么、为什么）：

<!-- mf:roadmap -->
- M1 ✅ 已推送 · 维护 · Flash DP 与 MTP DP 切到 w2h 新族：Flash 换档表（逐… · 1.053× 对基线 · [提交](https://github.com/luocheng25/aiter/commit/a1b9495676376c77c44d9ff40bf0edf79d96394b)
- M2 ✅ 已推送 · 维护 · 新族加 AR 模式：Flash AR 与 MTP AR 切到 w2h 新族（d… · 1.021× 对 M1 · [提交](https://github.com/luocheng25/aiter/commit/f2cf539e37f61661ac97bb5ecaecd1aa36fb67c6)
- M3 ✅ 已推送 · 维护 · 搬家与删旧：新族复用的旧工具搬进 w2h/、删掉只有 Flash / MTP … · 1.001× 对 M2 · [提交](https://github.com/luocheng25/aiter/commit/dded76874683793d1468174220f8aef61217d504)
- M4 ✅ 本提交 · 维护 · Pro AR 切 w2h 新族并删整个 TP 排法族：8 卡 decode A… · 1.007× 对 M4a（预期 1×）
- M4a ✅ 已推送 · 维护 · bench 加 Pro AR 的 CUDA graph 例（g1 / g8 /… · 预期 1× · [提交](https://github.com/luocheng25/aiter/commit/71d8aa76cc709ad643dafef6ab5cadad3db95457)

下一步（本提交的承诺）：写报告

<!-- /mf:roadmap -->
