# mega_moe_tp_gfx942：gfx942 上的 TP MoE 层

<!-- mf:summary -->
> 由 mf 生成（12-15 13:35）· 目标：不改数值、不变慢，把 MegaMoeTPGfx942 整理到「加一个模型 = 加一张档表 + 少数钩子」：① 定部署矩阵；② 删 A/B 回退开关的非默认分支与无覆盖、无部署的路径（DS 是否只留 w2h 由用户定）；③ 抽 planner + 每模型档表，层里的分档判断收进表，用例路径表与之对齐；④ 参数化 DS 写死项（卡数、I/W 尾组、列块 256、E ≤ 512、X 1216 WG、topk、激活钩子）；⑤ 写清接新模型的步骤（本任务不接新模型）。现有支持形状的输出与基线逐位相同（被删变体除外）、留下的 kernel ISA 不变、bench 不慢、结构指标下降（1× 相对冻结基线）· 已完成 14 个里程碑（含本提交 M6） · 累计 1.000×（最佳 1.003×） · 下一步：写报告

<!-- /mf:summary -->

`MegaMoeTPGfx942` 是 gfx942（MI308X、MI300X）上与 `MegaMoeTP` 同接口的 TP MoE 层：FP8 激活 × MXFP4 routed expert，多数档把跨卡求和融进末个 kernel。

> 读法：README 讲用法、设计概要、性能与测试覆盖，从这里开始读；每个 kernel 怎么做、为什么这样做、实测见 [kernels.md](kernels.md)，术语见它的 [1.2 术语表](kernels.md#12-符号与术语)。

## 1. 是什么与支持范围

各卡持有全部 expert、中间维的 1/W（本卡 I）。只受理模型档案 `MODELS` 的 3 种模型层（建层时按形状、模式与激活查，表外报 ValueError 并列出它们），
每种都支持 AR、DP 两种模式下的任意批（每卡 ≤ `max_local_tokens`，第 2 节）；部署矩阵（批：AR 为 M，DP 为每卡 M_r）：

| 模型层（`MODELS` 的名字） | 卡数 W | H | routed E | topk | 每卡 I | shared expert | Down 的权重（3.2） | sglang 部署（方案 C，两个 4 卡实例）：AR 层（decode，注意力按头切） | sglang 部署：DP 层（prefill，注意力按 token 切） | 用例与 bench 测到的批 |
|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash TP4（DS） | 4 | 5120 | 384 | 6 | 576 | 1 个 FP8；Gate/Up 的激活（routed、shared 同）是限幅 10 的 SwiGLU：gate 夹到 ≤ 10、up 夹到 [−10, 10]，再 SiLU(gate)·up（`swiglu_limit`） | 只存 w2h（本卡 H/4 行 × 各卡的 I），各档都读它 | eager M ≤ 256（更大的 AR 批在这个部署里走不到）、CUDA graph M ≤ 136（`max_local_tokens` 256，借 DP 实例的权重） | `M_r` ≤ 4096（`max_local_tokens` 8192） | AR M ≤ 32768（CUDA graph ≤ 2817）、DP `M_r` ≤ 8192；`commands.bench` 的 51 例都是它 |
| DeepSeek-V4.1-Flash MTP TP4（MTP） | 4 | 5120 | 128 | 3 | 576 | 同上 | [TP 排法](kernels.md#12-符号与术语)（全部 H 行 × 本卡 I） | 未知 | 未知 | 各档用例（AR 到 M 1366、DP 到 `M_r` 342）；bench 例到 M 32768、`M_r` 8192（另跑） |
| DeepSeek-V4-Pro TP8（Pro） | 8（TP4 每卡 routed 权重约 205 GB，192 GB 的卡放不下；TP8 约 105 GB） | 7168 | 384 | 6 | 384 | 同上 | 同 MTP | 未知 | 未知 | 各档用例（AR 到 M 16384、DP 到 `M_r` 2049，要 8 卡）；bench 例到 M 32768、`M_r` 4096（另跑） |

| 模式 / 对照 | 输入 → 输出 | 逐位相同（确定性） | 只在判据内一致 |
|---|---|---|---|
| AR（`comm_mode="ar"`） | 各卡输入相同的 x（bf16 [M, H]）与路由 → 各卡输出整层 y [M, H] | 各卡的输出（各卡输出同一个 y）；两次调用（全部档） | DS M10–16 的 CUDA graph 重放对 eager（捕获里走 stream 档，3.2） |
| DP（`comm_mode="ag_rs"`，DP attention + TP MoE，DS / MTP 4 卡、Pro 8 卡） | 每卡输入自己的 M_r 个 token → 输出它们的 [M_r, H]；各卡的 M_r 必须相同（不检查），凑数的 padding 行路由全 −1，输出 0，连 shared 一起丢掉 | 两次调用（全部档；各卡输出的是各自的 token，不谈各卡逐位）；同一 token 对 AR 的输出：三种层的 decode 档、MTP / Pro 的 stream 档（x 全为 ±inf 的行除外，第 6 节） | 对 AR：DS 的 stream 与 prefill 档（mid 的量化与求和次序不同）、MTP / Pro 的 prefill 档 |
| 对早期实现（父任务 mega-tp-v41-tp4 的 M7 之前：那时 DS 的 DP 只有 `M_r` ≥ 2049 的 prefill 按 H 切、mid 按 1×128 组，其余档按 I 切 Down、mid 按行 scale；之后 DS 各档陆续改成 H 切，只存 w2h 起 stream 与 prefill 全走 H 切） | 同一输入与权重 | DS 的 decode 档（AR 1–16、DP 1–4）：读 w2h 的整层单 kernel 按[片](kernels.md#12-符号与术语)序（= 卡号序）相加，同早期的 decode 交换（权重的前提见 [kernels.md 3.2 A](kernels.md#读-w2h-的整层单-kernel)）；DS 的 DP prefill `M_r` ≥ 2049（当时已是 H 切）；MTP / Pro 各档 | 求和次序不同的只有 DS 的全部 stream 档（AR 17 起、捕获里 10 起，含过 2816 的子批；DP 5–1120）与 DP prefill 1121–2048：Down 每卡一次加满整个 K（4 张卡的 I 片）、跨卡只加 token 和，输出 bf16 舍入 3 → 2 次（DP prefill 再加 shared，仍 3 次）；DP 的 mid 改按每卡 I 切片的 1×128 组 scale（AR 仍按行）。差多少：AR stream 档到 2816 实测对旧输出 err_ratio（= max\|o − r\| / max\|r\|，这里 r 是旧输出；即下面精度判据中 ≤ 4.5% 的那个量）0.4–0.75%；其余没有直接比新与旧：stream 档各对自己路径的 FP32 参考 calc_diff，H 切 2.75e-6–3.0e-6、旧的 TP 排法 4.2e-6–4.4e-6（[kernels.md 3.5 E2](kernels.md#e2-stream-档的-h-切)、[E3](kernels.md#e3-ar-层-stream-档的-h-切) 折叠），prefill H 切的见第 5 节。可以接受：次序仍固定（各卡、两次调用照样逐位），参考照路径量化 mid、判据不变 |

- 精度（o = 输出，r = 独立 FP32 参考，float64）：o 全有限；calc_diff = 1 − 2·Σ(o·r) / Σ(o² + r²) ≤ 1e-3；max|o − r| / max|r| ≤ 4.5%；每次都核。
- 不支持：表外的层（含不再受理的 Qwen3.8-Flash-Next TP2 / TP4）、Silu 以外的激活、fused tail、gfx950 字段、非 bf16 的 x（都在建层或首个集合操作前报错）。
- 上限：DP 层每卡 `max_local_tokens` ≤ DS 33946（[H 切](kernels.md#12-符号与术语)按排序行的 Down 输出与[落地槽](kernels.md#12-符号与术语)要在 32 位偏移内）、MTP 102300、Pro 36792（入口缓冲 < 2³¹ B），超了建层报错。

## 2. 用法

```python
from aiter.ops.flydsl.mega_moe_tp_gfx942 import MegaMoeTPConfig, MegaMoeTPGfx942  # 完整契约与报错：各公开方法的 docstring

cfg = MegaMoeTPConfig(rank=rank, world_size=4, comm_mode="ar", model_dim=5120, inter_dim=576,  # DS AR；inter_dim 是本卡 I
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

- 共用权重：`weights_from=` 读同层同组同卡另一实例的权重（不转换、不复制）：sglang 两实例每层每卡[共 1782 MiB](kernels.md#21-权重格式与解码)，不借 3528 MiB。
- 工作区：每实例一份（同通信器、H、批上限的实例共用），DS 的层不建只有 MTP / Pro 读的缓冲：每卡少 750 MiB（ag_rs 8192）、128 MiB（ar 256），[kernels.md 2.4](kernels.md#24-跨卡同步)。
- `w2h_only`（构造参数，默认 False）：DS 不论取值都只建 w2h；MTP / Pro 传 True 报 ValueError（它们读 TP 排法的 w2）。
- 集体调用：构造、`forward`、`prepare`、`reset`、`close`（DS 与 Pro DP 另有 `set_weights`）各卡同序调；同通信器、H、批上限的实例共享工作区，只在一条 stream 上串行用。
- shared（三种层都有，必传）：另传 FP8 `shared_w1` / `shared_w2` 及其 `_scale`（按行 f32，或 32×32 / 128×128 块 E8M0）；I 补零到 64 的倍数由层做。
- 路由：宽 `[M, topk + 1]`（末列是 shared expert，id 填 E）；重复 id 各算一条，非法 id 不检查（约定见 docstring）。
- CUDA graph：要捕获的批量先在捕获外跑过（`prepare` 或预热，同首次编译）：SDMA x 与 H 切的缓冲在第一次用到的批次才集体分配，没跑过就捕获时各卡在集合操作前抛 RuntimeError。
- 超时与恢复：跨卡 kernel 自旋等别卡，超时（10 s，某批首次 300 s）只置本卡粘滞错误位、不挂住；`check_errors()` 只查本卡（晚到的卡可能不报错），抛错即输出作废，上层跨卡汇总后一起 `reset()`。
- 运行要求：MI308X 或 MI300X（gfx942）× 4（Pro 用 8 张）、FlyDSL 0.5.3；GPU 独占、不设 CU 掩码（不死锁靠 WG 按编号派发，掩码下未验证，[2.4](kernels.md#24-跨卡同步)、[3.2 A](kernels.md#读-w2h-的整层单-kernel)）。

## 3. 设计概要

- 一次调用五步：（DP 先过入口：各卡量化本卡行、汇集到各卡）→ ① 排序、按行量化 x → ② Gate/Up → ③ 行量化 mid → ④ Down → ⑤ 跨卡求和；decode 档无 ①。
- Down 两种切法：MTP / Pro 按 I 切（每卡算整层的一份 partial，末步带跨卡求和）；DS 按 H 切（每卡读 w2h 算本卡 H/4 列的整个 K，跨卡收齐 mid、只送 token 和，3.2）。
- 按批大小分三档：decode 看 M，stream / prefill 看 R = M·topk/E（每个 expert 平均分到的行数，DP 的 M = W·M_r）：R 越大一份权重被越多行共用，瓶颈从读权重移到 MFMA。
- 分档怎么定：每个模型层每种模式一张[档表](kernels.md#14-分档边界与确定性)（[plan.py](plan.py)）：一行 = 上界 + 配方（decode / stream / prefill 三种），planner 按批取行、给出依次发的 kernel 步，层照步发射。

### 3.1 分档与跨卡求和

| 档（路径） | MTP / Pro 的 M 区间（DP 为 M_r；界按实测或规则定，依据见 [kernels.md 1.4](kernels.md#14-分档边界与确定性)，换形状要重测） | 本卡怎么算 | 跨卡怎么求和（输出 bf16 舍入次数） | 一个数字 |
|---|---|---|---|---|
| decode（#1、#2） | MTP 1–6、Pro 1–22；DP：MTP 1、Pro 1–2 | 不排序（路由太少，排序块几乎全是填充）：Gate/Up 每个 WG 管一条路由的 16 个通道、核内量化 x（DP 用入口量化好的；Pro DP8 的入口并进 Gate/Up），Down 每个 WG 管一个 token 的一段 H、自己量化 mid；shared 作末槽列并进这两个 kernel（混合） | decode 交换（1 次） | 不排序：M1 快 2.6–5.8 倍（单卡测量） |
| stream（#3–#6） | MTP 7–1365、Pro 23–3584；DP：MTP 2–341、Pro 3–352（上限按 R：MTP 32，Pro AR 56、DP 44） | 路由排成 16 / 32 / 64 行的排序块，权重直读寄存器、只读一遍；Down 每条路由写一行 routes；shared：Pro M ≤ 256、≥ 833（DP 按 W·M_r）作 expert E 的块并进 Gate/Up 与 Down，其余（MTP、Pro 257–832）折成一条路由、在[侧流](kernels.md#12-符号与术语)上算（[kernels.md 3.6](kernels.md#36-shared-expert)） | 按输出字节：一趟往返、reduce_flag 或流式 Down_tp（下表；3 次：路由行、本卡 partial、跨卡和） | 比 prefill 快：DS 形状 R24 是 prefill 的 0.97× |
| prefill（#7、#8） | MTP ≥ 1366、Pro ≥ 3585；DP：MTP ≥ 342、Pro ≥ 353 | 64 行排序块，激活过 LDS 双缓冲；Gate/Up 写 bf16 mid；路由多时换持久化版（每 CU 一个常驻 WG、两组 wave 一组算一组搬，MFMA 不断流）；shared 折成一条路由，Pro 的 DP 每卡只算本卡行、在侧流上与入口并行 | prefill Down_tp（3 次） | mid 写 bf16：行量化是写 f32 mid 时的 0.66–0.80× |

| DS 的档（路径；只存 w2h，各档按 H 切） | M 区间（AR：M；DP：M_r） | 本卡怎么算 | 跨卡怎么求和（输出 bf16 舍入次数） | 档界的依据（换形状要重测，[kernels.md 1.4](kernels.md#14-分档边界与确定性)） | 瓶颈 · 离峰值（第 4 节生成块；占峰值 5.3 TB/s、2614.9 TFLOPS / 占本机可达） |
|---|---|---|---|---|---|
| decode（#1 AR、#2 DP） | AR 1–16（CUDA graph 捕获里 1–9）；DP 1–4 | 整层一个 kernel：Gate/Up 任务把本卡 I 切片的 f32 mid 推给 4 张卡；编号在后的 Down WG 先发 w2h 的读、再等各卡的 mid，算本卡 H/4 列 × K 的一片；shared 作末槽列并进（[kernels.md 3.2 A](kernels.md#读-w2h-的整层单-kernel)）；DP 另把入口并进：编号最小的 4 个任务先推本卡行、发旗，各任务等自己 token 那行的旗 | 各片 partial 送 4 张卡（DP 只送 token 的 [home 卡](kernels.md#12-符号与术语)），各卡按片序（= 卡号序）f32 加齐、拼列（1 次） | AR：eager 16 沿用 TP 排法的界（stream 档 kernel 多，背靠背时受主机下发限；没在 w2h 上重调；背靠背 = 连续调用、不冲缓存不空等，bench = 官方 bench 协议，每次先冲缓存、空等、对齐各卡，[kernels.md 1.5](kernels.md#15-功耗墙与两种口径)）；捕获里 9：M10–12 走 stream 档快 2–13%，M9 冷缓存慢 3%；DP 与 AR 同一条规则（M = 4·`M_r` ≤ 16） | 读权重的延迟与指令数、kernel 与 WG 的固定开销：AR M8 2.64 TB/s（49.8% / 58%），DP `M_r` 2 2.50 TB/s（47.1% / 55%） |
| AR stream（#3） | 17 起（捕获里 10 起）；过 2816 均分成[子批](kernels.md#12-符号与术语)，每个子批一次 | 排序 → Gate/Up 收尾按行量化 mid（与 `row_quant_fp8` 逐位相同），CU 远端写进 4 张卡的[落地区](kernels.md#12-符号与术语) → Down 读 w2h 算本卡 H/4 列的整个 K（块 16 / 32 / 64，[kernels.md 3.5 E3](kernels.md#e3-ar-层-stream-档的-h-切)） | 出口按槽号序 f32 加每个 token 的 7 条路由、推给各卡、拼列（2 次：路由行、token 和） | 段长 2816：stream 档上限 R44；块界 R 1 / 13（M64 / 832） | 读一遍权重的带宽：M128 3.73 TB/s（70.4% / 82%）；分子批的 M ≥ 4096 是对照的 1.20–1.31×（第 4 节） |
| DP stream（#5） | 5–1120 | 入口直写各卡（64 个 WG）、并进确定性排序（各卡排序行号相同）；401 起入口只发每行首 1 KiB，其余由 Gate/Up 边算边推 → Gate/Up 收尾把 mid 按每卡 I 切片的 1×128 组量化，SDMA 边算边全收集 → Down 读 w2h 算本卡 H/4 列的整个 K（[kernels.md 3.5 E2](kernels.md#e2-stream-档的-h-切)） | 对端 token 的路由和由 SDMA 推给 home 卡，home 写本卡列 + 推来的列（2 次） | 1120（R70）：对 prefill H 切，均匀与 Zipf 0.7 两种路由下最坏多花相近处（交叉点约 1056 / 1250）；块界 R 1 / 25（16 / 400） | 读一遍权重的带宽与功耗墙：`M_r` 32 3.57 TB/s（67.4% / 78%），512 2.20 TB/s（41.5% / 48%） |
| DP prefill（#8） | ≥ 1121 | 主流先量化本卡行，x 由 SDMA 按 token 最小 routed expert 号的顺序全收集；大行 tile Gate/Up 每项只等它要的 x 行，收尾按 1×128 组量化 mid、SDMA 全收集；Down 用 128 / 256 行大 tile（4097 起 256）分 2 个[列组](kernels.md#12-符号与术语)算（[kernels.md 3.4 D](kernels.md#d-prefill-h-切)）；shared 在侧流上只算本卡行 | 每个列组的对端 token 和由 SDMA 推给 home 卡、压在下一组下；最后拼列、加 shared（3 次） | 下界见上一行；[行 tile](kernels.md#12-符号与术语) 256 从 4097（4096 换 256 慢 2.2%） | MFMA 与功耗墙（时间 ≈ 能量 ÷ 墙功率）：`M_r` 8192 699 TFLOPS（26.7% / 62%） |

| ⑤ 跨卡交换的做法（三种层） | 怎么做（传什么、CU 远端写或 SDMA、用什么旗） | 何时用、为什么这样传 | AR（M） | DP（`M_r`） |
|---|---|---|---|---|
| decode 交换（MTP / Pro：`a8w4_down_decode_mixed_{ar,rs}`；DS 在整层单 kernel 内：`a8w4_decode_fused_h_{ar,ag_rs}`） | MTP / Pro：融进 decode Down 的末步：各卡交换未舍入的 f32 partial（CU 远端写、数据即旗；DP 只送 home 卡），各自按卡号序相加（8 卡时一个 lane 管两张源卡）。DS：Gate/Up 任务把 f32 mid 写进 4 张卡的落地区，Down 把每片 partial 写进 4 张卡的出口槽（DP 只写 home），各卡按片序（= 卡号序）加齐、拼列；CU 远端写、数据即旗 | MTP / Pro 的 decode 档；DS 的 decode 档：交换在同一次 launch 里，Down 的权重读压在它下面 | MTP 1–6、Pro 1–22、DS 1–16 | MTP 1、Pro 1–2、DS 1–4 |
| 一趟往返（`a8w4_moesum_{ar,rs}_lamport`） | `moesum_lamport` 一个 kernel 按 token 加 routes、再跨卡求和（DP 只写 home 卡，即 token 所在的卡），是 all-reduce 的 0.97–0.99×；CU 远端写、数据即旗 | MTP / Pro：输出 M·H·2 < 1 MiB；带 shared 的 AR 另用到 M1024（Pro M832） | MTP 7–1024、Pro 23–832 | MTP 2–25、Pro 3–9 |
| reduce_flag（`a8w4_moesum_rs_flag`） | Down 之后一个 kernel：先按 token 加 routes，再把各卡 partial 送到 token 的 home 卡相加、只写 home 卡；CU 远端写、epoch 旗 | MTP / Pro 过了门槛但行少、Down_tp 摊不开：DP 的 stream 档（每卡只有 M_r 行） | — | MTP 26–341、Pro 10–352 |
| 流式 Down_tp（`a8w4_down_stream_bmB_ar` → `a8w4_down_ar_gather`） | Down 沿 H 等宽分列块（MTP 5 个、Pro 7 个），同 grid 的求和 WG 把上一列块的跨卡和藏在下一列块的计算下（CU 远端写、epoch 旗）；后接 `down_ar_gather`，把别卡 owner 加好的行从 landing（各卡上收 owner 广播结果的对称缓冲）拷进 out | MTP / Pro 其余过了门槛的 AR stream 档 | MTP 1025–1365、Pro 833–3584 | — |
| prefill Down_tp（`a8w4_down_prefill_bm64_{ar,rs}`，Pro AR M ≥ 8192 为 `_ar_sc` → `a8w4_down_ar_gather` / `a8w4_down_rs_wait`） | 同上，列块：MTP 前宽后窄（AR 5 个、DP 4 个），Pro AR 14 个、DP 7 个等宽；DP 由 home 卡求和，末个 kernel 只等不拷；Pro AR M ≥ 8192 每列块在 routed 之后再算 shared Down，省掉单独的 shared Down GEMM（M8192 / 16384 / 32768 整层 0.988 / 0.967 / 0.937×，M4096 不快、不开）；Down 后单独求和时通信占 12–21%（DS 形状），这样 M ≥ 4096 藏住其中 28–61% | MTP / Pro 的 prefill 档 | MTP ≥ 1366、Pro ≥ 3585 | MTP ≥ 342、Pro ≥ 353 |
| DS 的 H 切出口：AR mid 全收集与拼列（`…_q_h_ar` → `a8w4_hsplit_cat_lamport`）；DP SDMA 全收集与推送（`a8w4_xag_send`、`a8w4_midag_send*`、`a8w4_hsplit_push*`） | AR：Gate/Up 收尾把按行量化的 FP8 mid 按路由行写进 4 张卡的落地区；出口把本卡列的 token 和写进 3 张卡的收件箱，各卡拼列；CU 远端写、数据即旗。DP：mid（prefill 档另有 x）按[段](kernels.md#12-符号与术语)由 SDMA 拷到各卡、写段旗（x 旗记已到行数）；mid 的发包 kernel 在 Gate/Up 之前发，每段的包先 POLL 段计数（Gate/Up 写完自己那份就给所在段加一），到数才拷（[kernels.md 2.4](kernels.md#24-跨卡同步)）；对端 token 在本卡列的和由 SDMA 推给 home 卡（推送旗），home 拼列；stream 档的入口仍由 CU 直写 x 与路由（epoch 旗；401 起其余[行段](kernels.md#12-符号与术语)由 Gate/Up 推） | AR stream 档：不发旗、不计段；SDMA 版要多一个发包 kernel（关键路径上 5.5–8.3 µs），慢 0–9%（[kernels.md 3.5 E3](kernels.md#e3-ar-层-stream-档的-h-切)）。DP stream / prefill 档：SDMA 不占 CU、比 CU 远端写省能量，代价是多发包 kernel（3.2） | DS 17 起 | DS 5–1120、≥ 1121 |

<details><summary>8 条路径（#1–#8）：各形状、各 M 依次调哪些 kernel</summary>

| # | 形状与模式 | M 区间（DP 为 M_r） | kernel 序列（省略前缀 `a8w4_`；bmB 的 B：R ≤ 12 取 16、≤ 28 取 32、否则 64；DS 的两个界 AR 1 / 13、DP 1 / 25，Pro AR 0.75 / 13、DP 0.75 / 25。名字的后缀：`_sh` 并进 shared（decode 叫 `_mixed`），`_q` Gate/Up 收尾量化 mid，`_h` 按 H 切，`_g128` 按 1×128 组的 scale（Gate/Up 出、Down 合并），`_ar` / `_rs` 结果给各卡 / 只给 home 卡，`_ag` 把 x 行的汇集并进来，`_det` 确定性排序（入口名后的 `_sort_det` 是并进入口；单独发时两次 launch，先 `_det_count` 计数），`_head` 入口只发每行首 1 KiB，`_pq` 本卡行已由主流量化，`_cs` 按紧凑行（只放有效行），`lm128` / `lm256` 大行 tile 的行数，`_cXY` 从列块 X 起 Y 块，`_wt` 乘路由权重，`_c0` / `_c1024` 列组的起始列，`_g1` 第 2 个列组的推送，`_s` stream 档版，`_sc` shared Down 并进 Down_tp，`bn128_tk128` 每块 128 列、K 每步 128，`_lamport` / `_flag` 数据即旗 / epoch 旗；`stream_prep` 排序并按行量化 x（DP 的 x 已由入口量化，只排序的叫 `stream_sort`）；`xag_order` 按 token 最小 routed expert 号给本卡行定序，SDMA 按这个序发 x；`quant_ag_pq_head` 是 DS prefill 的入口：x 已由 SDMA 发，它只推 scale 与路由；`lm_tiles` 是切行 tile 的单 WG kernel（把同 expert 相邻的排序块并成 down_lm 的行 tile）；`shared_*_gemm_*` 是 aiter 的 FlyDSL preshuffle FP8 GEMM（不在本目录），`shared_*_mid` 是本目录的 kernel；`shared_*_fork`、`shared_local_after`、`shared_join` 是侧流的分叉、放行、汇合点，`shared_mixed`、末尾不带前缀的 `hsplit_y` 是标记，都不是 kernel） | shared（折叠 = `shared_fold_gemm_gateup` → `shared_fold_mid` → `shared_fold_gemm_down`）/ 备注 |
|---|---|---|---|---|
| 1 | DS / MTP / Pro AR | DS 1–16（CUDA graph 捕获里 1–9）；MTP 1–6；Pro 1–22 | MTP / Pro：`gateup_decode` → `down_decode_mixed_ar`；DS：`decode_fused_h_ar`（读 w2h 的整层单 kernel） | shared 在这些 kernel 里（混合，标签末尾记 `shared_mixed`） |
| 2 | DS / MTP / Pro DP | DS 1–4；MTP 1；Pro 1–2 | MTP：`quant_ag` → `gateup_decode` → `down_decode_mixed_rs`；Pro：`gateup_decode_ag` → `down_decode_mixed_rs`；DS：`decode_fused_h_ag_rs` | 同 #1；`gateup_decode_ag` 与 `decode_fused_h_ag_rs` 把入口并进（先推本卡行、再等 token 所属卡的旗） |
| 3 | DS / MTP / Pro AR | DS 17 起（CUDA graph 捕获里 10 起）；MTP 7–1024；Pro 23–832 | MTP / Pro：`stream_prep` → `gateup_stream_bmB` → `row_quant_fp8` → `down_stream_bmB` → `moesum_ar_lamport`；DS：`stream_prep` → `gateup_stream_bmB_sh_q_h_ar` → `down_stream_h_bmB_sh_ar` → `hsplit_cat_lamport`，过 2816 分子批、每个子批一串 | Pro M ≤ 256 的 shared 并进 routed（`gateup_stream_bmB_sh`、`down_stream_bmB_sh`，没有侧流）；Pro 257–832 与 MTP 折叠在侧流，求和前汇合；DS 的 shared 并进 routed，mid 在 Gate/Up 收尾按行量化（`_q`）、写进各卡落地区（`_h_ar`），M > 256 的 routed 块 4 块一组落同一 XCD |
| 4 | MTP / Pro DP | MTP 2–25；Pro 3–9 | `quant_ag` → `stream_sort` → `gateup_stream_bmB` → `row_quant_fp8` → `down_stream_bmB` → `moesum_rs_lamport` | Pro 的 shared 并进 routed（`_sh` 版：expert E 的排序块，Down 给每个 token 写一行 routes，`moesum_rs_lamport` 按 token 加路由时当末条加上），MTP 同 #3；Pro 入口直写 |
| 5 | DS / MTP / Pro DP | DS 5–1120；MTP 26–341；Pro 10–352 | MTP / Pro：`quant_ag` → `stream_sort` → `gateup_stream_bmB` → `row_quant_fp8` → `down_stream_bmB` → `moesum_rs_flag`；DS 5–400：`quant_ag_sort_det` → `midag_send_bmB_cs` → `gateup_stream_bmB_sh_q_h` → `down_stream_h_bmB_sh_g128` → `route_sum_h_s` → `hsplit_push` → `hsplit_y_s`（B 16 / 32）；DS 401–1120：`quant_ag_head_sort_det` → `midag_send_bm64_cs` → `gateup_stream_bm64_sh_ag_q_h` → `down_stream_h_bm64_sh_g128` → 同上三个 | Pro `M_r` 10–32 与 ≥ 105 的 shared 并进 routed（`moesum_rs_flag` 当末条路由加），其余同 #3；Pro 入口直写；DS 的 shared 是第 7 条路由（对端 token 的随路由在 `route_sum_h_s` 里加、推给 home，本卡 token 的在 `hsplit_y_s` 里加），排序并进入口（`_sort_det`），401 起入口只发每行首 1 KiB 与 scale、路由，其余行段由 Gate/Up 边算边推（`_ag`），mid 在 Gate/Up 收尾按 1×128 组量化（`_q_h`，不发 `row_quant_fp8`），`M_r` ≥ 65 的 routed 块 4 块一组发到同一 XCD（标签不变） |
| 6 | MTP / Pro AR | MTP 1025–1365；Pro 833–3584 | `stream_prep` → `gateup_stream_bmB` → `row_quant_fp8` → `down_stream_bmB_ar` → `down_ar_gather` | Pro 的 shared 并进 routed（`gateup_stream_bmB_sh`、`down_stream_bmB_ar_sh`）；MTP 折叠在侧流，Down_tp 前汇合 |
| 7 | MTP / Pro AR | MTP ≥ 1366；Pro ≥ 3585 | `stream_prep` → `gateup_prefill_bm64_bn128_tk128` → `row_quant_fp8` → `down_prefill_bm64_ar[_sc]` → `down_ar_gather` | 路由数 M·topk ≥ 98304（Pro M ≥ 16384）时 Gate/Up 换持久化版，标签相同，MTP 不用；shared 折叠在主流，排在 `stream_prep` 后；Pro M ≥ 8192 的折叠不发 `shared_fold_gemm_down`，shared Down 并进 Down（`_sc`） |
| 8 | DS / MTP / Pro DP | DS ≥ 1121；MTP ≥ 342；Pro ≥ 353 | MTP / Pro：[`row_quant_fp8` →] `quant_ag[_pq]` → `stream_sort` → `gateup_prefill_bm64_bn128_tk128` → `row_quant_fp8` → `down_prefill_bm64_rs` → `down_rs_wait`；DS 走 H 切（`last_path` 按发出顺序记，主流与侧流交错；下面分开写），主流：`row_quant_fp8` → `xag_order` → `xag_send` → `quant_ag_pq_head` → `stream_sort_det_count` → `stream_sort_det` → `midag_send` → `gateup_lm128_g128` → `lm_tiles` → `down_lm128_h_c04` → `route_sum_h_wt_rs_c0` → `hsplit_push` → `down_lm128_h_c41` → `route_sum_h_wt_rs_c1024` → `hsplit_push_g1` → `shared_join` → `hsplit_y`（M_r ≥ 4097 为 `down_lm256_*`；`last_path` 末尾再记一个不带前缀的 `hsplit_y` 标记，不是 kernel），侧流（`quant_ag_pq_head` 之后发）`shared_local_fork` → `shared_local_gemm_gateup` → `shared_local_mid`，`lm_tiles` 之后再发 `shared_local_after` → `shared_local_gemm_down` | 持久化门槛同 #7（Pro `M_r` ≥ 2048）；MTP 的 shared 折叠在主流，排在 `stream_sort` 后；Pro 的 shared 每卡只算本卡 M_r 行、在侧流上与入口并行（标签 `shared_local_*`），入口直写，`M_r` ≤ 2048 的本卡行由主流先量化（`[…]` 与 `_pq`）；DS 的 x 行按 token 最小 routed expert 号的顺序由 SDMA 发，大行 tile Gate/Up 每项只等它要的行（要 16 B 布局的 w1 与 E ≤ 512），本卡行由主流先量化 |

</details>

### 3.2 为什么这样设计

| 决策 | 备选 | 为什么 | 代价 |
|---|---|---|---|
| 建层查模型档案 `MODELS`：每个模型层一行（名字、形状、模式、sglang 部署的批、两种模式的档表、7 个钩子：权重布局 3 个（只存 w2h、w1 / w2 的 16 B 布局）、XCD 数、decode 权重读的缓存策略、stream Gate/Up 每 EU 的 wave 数、Gate/Up 的激活），层按 cfg 的形状与激活取它那一行；档表的行（decode / stream / prefill 三档）由 planner（纯函数，不看张量与层状态）变成本批依次发的 kernel 步，层按步发射；建表时还查表里用到的 kernel 对形状的前提（卡数、`H` 的倍数、路由宽、`I` 的 64 尾组、`E` ≤ 510 等），不满足的一次列全 | 表外形状走通用回退；调参按（卡数，H，E）拼键另查一张表；分档写成层里逐档的 if 判断 | 表外形状未测未调，删回退省约 560 行代码；一个模型层的受理、部署、档界与调参集中在一行；档界与每档的选项在表里只写一处、建层时校验，CPU 用例逐行核对路径表与表规划的路径、每个表行都有路径表的行走到；kernel 的结构前提大多在 import 时一处报清哪条不满足、不再散在首个用到的批才触发的断言里（例外如 `Down_tp` 的列块字段到规划时才断言，见 3.3） | 接新模型的步骤与前提的出路见 3.3；planner 的调优规则（prefill 的 XCD 分组与持久化 Gate/Up 的门槛按 H ≥ 5120）换形状要重定 |
| 层直接选档、依次发各档 kernel，末步就是带跨卡求和的 kernel（跨卡角色在编译期插进本卡 Down 的计算体）；DS AR 的 decode / stream 分界按是否在 CUDA graph 捕获里取两个（捕获里 decode 到 M9，eager 仍到 16；层只在 M10–16 看 `torch.cuda.is_current_stream_capturing()`，捕获流须是当前流，同 `torch.cuda.graph`） | 保留单卡 op，层经钩子换末步；维护独立的 TP kernel 分支；Down 后统一做一次 all-reduce；graph 与 eager 同一个界（同取 16 或 9） | 计算代码只一套、不分叉；单卡 op 只经层调用：去掉钩子间接层与重复的校验；不统一 all-reduce：小批省 launch 与一次舍入，带 shared 的层顺带做路由求和，大批把通信藏进列块（数字见 3.1 的 ⑤ 表）；按捕获选界：sglang 的 decode（bs 1–136）都在 graph 里，捕获里 DS 的 stream 档 M10–12 比 decode 档快 2–13%（graph 三种口径），M9 冷缓存慢 3%，界取 9；eager 背靠背受主机下发限（stream 档每次调用的 kernel 多），eager 留 16（[kernels.md 1.4](kernels.md#14-分档边界与确定性)） | 各卡要同序、同参数调用；与单卡 op（roofline）分叉、文件不一一对应，那边的改动要按档、按函数手工移植；按捕获选界：同一批（M10–16）graph 重放与 eager 只在判据内一致，AR 捕获的这几批与 DP 的 decode 档也不逐位，用例只按捕获的路径核判据；`prepare` 对这几批两档都跑 |
| 确定性：流式档每条路由写一行 routes，由求和 kernel 按槽号序相加 | Down 用 bf16 原子加进输出 | 各卡、两次调用逐位相同，求和序固定、可核对（AR / DP 的逐位关系靠它） | 每条路由多写、读一行 bf16 partial（求和与跨卡求和在同一个 kernel 里） |
| DS 只存 w2h、各档都按 H 切：每卡算本卡 H/4 列的整个 K，跨卡收齐 mid、只送 token 和（拼列）；decode 档是读 w2h 的整层单 kernel，Down 的权重读藏住 mid 全收集（[kernels.md 3.2 A](kernels.md#读-w2h-的整层单-kernel)） | 只存 TP 排法的 w2、按 I 切（MTP / Pro 的做法）；两种 w2 都存、按档选（以前的 DS 层） | sglang 的 ar、ag_rs 两实例共用一份 w2h（`weights_from`）：每层每卡 1782 MiB，比两种都存省 596 MiB（sglang 实测 KV 池 +72%、端到端各组中位差 ≤ 0.3%）；大批的 H 切本来就快：Down 的 K 从 576 变 2304，大行 tile 每读一次 W 喂的 MFMA 是 M64 块的 2 / 4 倍，不再写回、读回按路由的整 H partial，功耗墙下省能量（DP `M_r` 8192 是 Down_tp 的 0.931×，[kernels.md 3.5 E](kernels.md#e-h-切的全收集与推送)）；decode 用两个 kernel 的 H 切慢 2–7% | 对两种 w2 都存的旧 DS 层（改成只存 w2h 的提交 e8dad5a3f3 复核时测）：AR eager M1024–32768 慢到 0.94–0.60×（每卡收的跨卡字节是 TP 排法的 1.31 倍、没藏进计算；sglang 的 ar 实例只到 M 1024），DP `M_r` 4–64 与 1024 慢 2–6%（stream 档多 3 个 kernel、decode 多一次卡间同步），AR M1 / M16 慢 4%；Gate/Up 只有大行 tile 版（要 16 B 布局的 w1 与 E ≤ 512），x 定序要 E ≤ 510；DP `max_local_tokens` ≤ 33946 |
| DP 先量化后汇集（`quant_ag`），来源卡按卡号序求和；decode 档入口并进 Gate/Up（Pro DP8；DS 并进读 w2h 的整层单 kernel，[kernels.md 3.2 A](kernels.md#a-decode)）；过了 decode 档入口直写消费者布局（Pro DP8 的 prefill 档 16 个 WG；DS stream 档 64 个、并进确定性排序，401 起行汇集并进 Gate/Up，[3.2 B](kernels.md#b-stream)）；Pro、DS 的 DP prefill 的 shared 每卡用完整权重只算本卡 M_r 行、在侧流上与入口并行（DS 的 shared Down GEMM 等主流切完行 tile 才发、Y 前汇合）；DS prefill 的 x 行由 SDMA 按 token 最小 routed expert 号的顺序拷到各卡，Gate/Up 每项只等它要的行 | all-gather bf16 再各卡量化；排序单独一次 launch；RCCL reduce-scatter；shared 折叠（按 I 切、串在入口之后）；shared Down GEMM 紧跟中间步；x 由 CU 远端写 | 字节减半、不重复量化：DP 约快 6%；decode 档再省一个 kernel 与拷贝：Pro DP8 M_r 1 / 2 0.922 / 0.956×；DS 排序并进入口：`M_r` 5–15 bench 0.968–0.981×，行边算边到：`M_r` 512 / 704 0.963–0.965 / 0.961–0.977×；RCCL 逐跳 bf16 相加，不能逐位核对；shared 藏到入口下面：Pro DP8 M_r 1024–4096 0.88–0.93×、DS 1024–8192 0.93–0.95×，Down GEMM 移出 Gate/Up 与 Down 之间整次 −2.1–2.8%（[kernels.md 3.6 B](kernels.md#b-本地)）；SDMA 不占 CU、每 GB 比 CU 远端写省约 0.1 J：DS `M_r` 2048–8192 bench 0.936–0.959× | 入口缓冲 W·`max_local_tokens`·(H + 128) B 要 < 2³¹：每卡至多 MTP 102300、Pro 36792，超了建层报错；每卡每层多存完整 shared 权重（Pro 63 MiB、DS 33.8 MiB）、`set_weights` 成集体调用；SDMA 多 2 次 launch（主机下发约 +60–80 µs） |

### 3.3 接新模型

- 加一个模型层 = `MODELS` 加一行（形状、模式、sglang 部署的批、7 个钩子）+ AR / DP 两张档表（界写 M 或按 R 写）+ 用例；步骤与三个例子见 [kernels.md 1.6](kernels.md#16-接新模型)。
- 建 `MODELS`（import）时先查表的行序与配方，再查表里 kernel 对形状的前提（卡数、H 的倍数、路由宽、I 的尾组、E 的上限、激活），一次列全；只拒不放：出路是新写 kernel 变体或不开那条路径。
- 建表不查、到规划、设权重或编译时才断言：`Down_tp` 的列块字段；shared 只收一个与 routed 同 H、I 的 FP8；16 B 布局的 w2 要补零后的本卡 I 是 128 的倍数；混合 decode 的 LDS 等。
- 档界与调参没有可移植的成本模型：写成 H、I、R、字节的规则直接套，阈值与写成具体 M 的界都要在新形状上同窗重测（各项见 [kernels.md 1.6](kernels.md#16-接新模型)）。
- H 切（钩子 `w2h`）一开整层各档都读 w2h、前提最多（4 卡、路由宽 7、I 带 64 尾组等）；DS 上它赢在 DP 中大批、输在 AR 大批与小批，判据见 [kernels.md 1.6](kernels.md#16-接新模型)。

## 4. 性能与精度

mf 指标：bench 51 例（都是 DS）耗时几何均值 ÷ 冻结基线（目标 1.0×，现行持平）；冻结基线是只存 w2h 的 DS 层（提交 e8dad5a3f3），对两种 w2 都存的旧层 0.956×（用户认可，3.2）。

| 档（AR：M；DP：M_r） | MI308X 耗时 ÷ 对照（测于修正对照副流之前，推断带侧流的档偏低；MTP 各行含旧调参下的 DS，现行 DS 未测；与已不受理的层合在一行测的两档不列） | MI308X 本实现最高 TB/s / TFLOPS（占峰值 5.3 TB/s、FP8 606 TFLOPS） | MI308X 对照同 case | MI300X 耗时 ÷ 对照（MTP：旧 100 例冻结 3 次中位（之后 MTP 的 ISA 没变；逐 case 在本节第二个生成块）；Pro：上一冻结下的复核中位（逐 case 在提交 ffc3c0c7ca 的生成块），TP8 0.839、DP8 0.812；Flash：现行代码，逐 case 在本节第一个生成块（mf 同卡交替复核），几何均值 TP4 eager 0.914、DP4 0.716、graph 0.932） | MI300X 本实现最高 TB/s / TFLOPS（占峰值 5.3 TB/s、FP8 稠密 2614.9 TFLOPS / 占本机可达 4.55 TB/s、1135 TFLOPS；下面两个生成块的括号只算占峰值，TFLOPS 的分母不同：Flash 块 2614.9、旧 100 例块 1307.4，同一 TFLOPS 在旧块里占比是两倍） | MI300X 对照同 case | 主要收益来源 |
|---|---|---|---|---|---|---|---|
| MTP decode：1–4、DP 1 | 0.76–0.995 | 1.35（25%）/ 5.56（0.9%） | 1.17 / 4.85 | 0.83–0.95 | 1.42（27% / 31%）/ 6.07（0.2% / 0.5%） | 1.36 / 5.79 | 求和融进 Down，省掉单独的 all-reduce；DP 入口并进量化，出口免单独的 reduce-scatter |
| moesum_lamport：MTP 8–1024、DP 2–16 | 0.77–0.99 | 2.70（51%，DS M128）/ 148（24%） | 2.61 / 135 | 0.52–0.91 | 2.89（55% / 64%）/ 188（7.2% / 17%） | 2.40 / 170 | 路由求和与跨卡求和合一，一趟往返 |
| reduce_flag：MTP DP 32–320 | — | — | — | 0.77–0.79 | 2.74（52% / 60%）/ 228（8.7% / 20%） | 2.10 / 179 | 求和单独一个 kernel，未与 Down 重叠 |
| 流式 Down_tp：MTP 1152 / 1280 | — | — | — | 0.85–1.03 | 1.60（30% / 35%）/ 225（8.6% / 20%） | 1.37 / 192 | 求和藏在后续列块的计算下 |
| MTP prefill：≥ 2048、DP ≥ 512 | 0.77–0.90 | 1.49（28%）/ 297（49%，DS DP `M_r` 8192） | 1.29 / 254 | 0.76–1.03 | 1.07（20% / 24%）/ 359（14% / 32%） | 0.93 / 275 | 求和融进 Down_tp；DP 入口并进量化 |
| Flash decode：TP4 1–16、DP4 1–4（20.4–167.4 µs） | — | — | — | 0.401–1.032 | 2.64（50% / 58%）/ 12.3（0.5% / 1.1%） | 1.40 / 12.7 | 读 w2h 的整层单 kernel（3.1）：Down 的权重读与 Gate/Up、mid 全收集重叠，DP 的入口并进；TP4 M16（对照在这里已走 stream 档）1.032：读 w2h 的 decode 在 M13–16 比 TP 排法的两个 kernel 慢约 4%；M1 多一跳卡间同步（每层约 +0.5 µs） |
| Flash stream：TP4 32–2048、DP4 8–1024（215–1406 µs） | — | — | — | 0.722–1.028 | 3.73（70% / 82%）/ 361（14% / 32%） | 3.62 / 270 | H 切：每卡读 w2h 的本卡 H/4 列、整个 K，只读一遍；shared 是第 7 条路由；DP 入口直写 64 个 WG、确定性排序并进入口，401 起行汇集并进 Gate/Up，`M_r` ≥ 65 的 routed 块 4 块一组落同一 XCD；TP4 M1024 / 1280 比对照慢 1.8 / 2.8%：块 64 的 Down 溢出寄存器、跨卡字节露出 |
| Flash TP4 子批：M4096–32768（2151–15262 µs） | — | — | — | 1.197–1.311 | 0.89（17% / 20%）/ 266（10% / 23%） | 1.07 / 348 | stream 档 H 切按至多 2816 行的子批跑；比对照（prefill + all-reduce）慢：每卡收的跨卡字节是 TP 排法的 1.31 倍、没藏进计算（sglang 的 ar 实例只到 M 1024） |
| Flash DP4 prefill：`M_r` 1280–8192（1544–5803 µs） | — | — | — | 0.485–0.667 | 1.21（23% / 27%）/ 699（27% / 62%） | 0.80 / 340 | H 切（3.1）：x 由 SDMA 全收集、Gate/Up 按项等 x，Down 的 K 是整个 2304、跨卡只推 token 和；shared 本地化、在侧流上藏到入口下面 |
| Flash graph：TP4 1–136（19.9–478.8 µs；sglang 的 decode 口径，计时见来源表；`ds_w2h_tp4_g*` 4 例构造相同） | — | — | — | 0.675–1.032 | 3.42（65% / 75%）/ 35.2（1.3% / 3.1%） | 3.33 / 34.3 | 选档同 eager 的 AR 行，只是捕获里 decode 到 M9：M 1–8 走 decode 档（M4 0.675），10 起走 stream 档（10 / 12 是只在捕获里走 stream 档的两点：0.879 / 0.955）；M1 与对照持平（1.000），M2 1.032（对照是 decode 两个 kernel 加 custom all-reduce） |
| Pro decode：TP8 1–16、DP8 1–2（19.4–139.6 µs） | — | — | — | 0.61–0.89 | 2.81（53% / 62%）/ 13.6（0.5% / 1.2%） | 2.50 / 12.1 | 同 MTP decode 行；decode 到 M22（DP `M_r` 2）全用混合 Down、权重非临时读，DP8 的入口并进 Gate/Up：M1 的 Gate/Up 2.57 TB/s（48% / 56%），对照同一 kernel 1.18 TB/s（22% / 26%）；对照 M8 起换 stream |
| Pro stream：TP8 32–2048、DP8 4–256（218–808 µs） | — | — | — | 0.85–1.01 | 3.87（73% / 85%）/ 298（11% / 26%） | 3.61 / 272 | 按输出字节：TP8 M ≤ 832 与 DP8 `M_r` ≤ 9 走 moesum_lamport，DP8 更大走 reduce_flag，DP8 入口直写、免拷贝段；TP8 M833 起流式 Down_tp 块 64；M ≤ 256 与 ≥ 833（DP 按 W·M_r）的 shared 并进 routed：M1024 / 1280 与对照持平（1.009 / 1.002×；→ Gate/Up 改块 32） |
| Pro prefill：TP8 ≥ 4096、DP8 ≥ 512（1185–8646 µs） | — | — | — | 0.67–0.83 | 1.46（28% / 32%）/ 506（19% / 45%） | 1.09 / 339 | 求和融进 Down_tp（AR 14 个列块，求和 WG 的个数与位置按 M 分两档）；TP8 M ≥ 8192 的 shared Down 也并进 Down_tp；DP8 的 shared 本地化、在侧流上藏到入口下面（`M_r` ≤ 2048 本卡行先量化），入口直写 |

| 来源 | 实现与版本 | 怎么调、怎么计时 | 口径 |
|---|---|---|---|
| 对照 `a8w4_ptpc`（bench 每例首个 MF_REF，即 mf 表的对照列） | moe-a8w4-roofline M32（f495a13d7）的单卡 `flydsl_moe_a8w4_ptpc` | 从 `MEGA_TP_REF_SRC` 的固定树私有载入；AR 后接 all-reduce，DP 先 all-gather、再 reduce-scatter，三种都在 custom 与 RCCL 实测等耗时的点换 RCCL（按卡数取值，见 bench 注释）：Pro 的 all-reduce 从 M4096、all-gather 从 M_r 256、reduce-scatter 从 M_r 512 起走 RCCL；与本实现同进程逐次交替、同协议计时：每次调用前写 512 MiB 冲掉 L2 / MALL、对齐各卡，4 组输入轮换，30 次取中位、取最慢的卡；两实现的 shared 侧流在起池时紧跟主流各 launch 一次、各占一个硬件队列，并自检与主流并发（否则退出）；graph 例（`ds_layer_tp4_g<M>`、`ds_w2h_tp4_g<M>`）另一套：两实现依次各做一遍（本实现在前，先 `prepare`）、不交替，不同时持有两张图（同时持有让本实现 M1 慢 2–4%）：每组输入 eager 预热 3 轮，把 4 组输入（路由各不同）的 4 次调用捕获进一张图，重放 2 次预热、对齐各卡后再空跑 2 次，然后背靠背计时重放 120 次（不冲缓存、不空等、不对齐；30 次时窗中位差 3–9%，120 次 0.7–2.2%），每次重放取最慢的卡、取中位、÷ 4；判据同 eager 例，核最后一次重放的输出，之后释放图 | 同一份工作（含 shared），字节与 FLOPs 按本卡 I；它在各档自己选 kernel：decode 到 DS / MTP 8、DP 2；prefill 从 DS / MTP 2048、DP 512 起；Pro 的 H7168：它的 decode Gate/Up 支持 K % 512 == 0、却只放行 H ≤ 4096 与 5120，bench 载入后在内存里放行 7168（对照输出每次计时照样过判据），档界按它对其余 H ≥ 4096 的规则（decode 到 M7、不按 expert 去重；按 5120 的规则 M8 起去重，慢 1.34–1.41×，不取）：TP8 M1–7 decode、M8–2048 stream、≥ 4096 prefill，DP8（汇集后 M = 8·M_r）M_r ≤ 256 stream、≥ 512 prefill；它的耗时随 case 的先后顺序变（旧例集里至多约 6%）；graph 例的 FLOPs、字节同 eager 同 M 的例，对照同法捕获（custom all-reduce 走 copy-in），图里的选档同 eager；`ds_w2h_*` 例（`ds_w2h_tp4_g<M>`、`ds_w2h_dp4_m<M>`）的输入、权重、参考、FLOPs、字节与对照都同 `ds_layer_tp4` / `ds_dp4` 同 M 的例，本实现的层多传 `w2h_only=True`（对 DS 无效，构造相同） |
| 额外对照（EP，只 DP 例；不进 mf 表；hybrid-eval + 同一份 shared 是任务目标的对照，逐档在仓库外判定）：#8530 有 Pro DP8（bench 内，在 a8w4_ptpc 之后打印）与 DS DP4（冻结 bench 只对 pro_dp8 跑 #8530，DS 由仓库外的测量脚本补测）；hybrid-eval 有 Pro DP8 与 DS DP4，不在 bench 里 | 都是 `MegaMoEGfx942` 的 EP a8w4，Pro DP8 对 EP8、DS DP4 对 EP4（TP 例各卡 token 相同，EP 没有对应，不测）：#8530 为 ROCm/aiter#8530（`tingqli:tq/mega-gfx942-dsv41` @ fca78a10d），bench 里 MF_REF 名 `mega_moe_gfx942_8530_ep8_noshared`；hybrid-eval 为 tingqli/aiter `tmp/mega-gfx942-hybrid-eval` @ 5377daea3 | 都以独立包名载入其树、内存里放行 Pro；同 token、同权重（每卡它的 E/W 个 expert，全 I）、同路由；与本实现同进程逐次交替、同协议计时；各条路径分别计时，每例取最快且过判据的（对它们偏有利）。改 bench 要换基线重新冻结，所以 bench 外的两项（hybrid-eval、DS 上的 #8530）由仓库外的测量脚本借冻结 bench 的进程池与计时协议另测，2 轮 × 30 次中位。#8530：从 `MEGA_TP_REF8530_SRC` 载入，main / small_M（M_r ≤ 128）/ large_M，选中：Pro M_r ≤ 128 small_M、256–512 main、≥ 1024 large_M；DS ≤ 128 small_M、256–2048 main、≥ 4096 large_M。hybrid-eval：路径 main / hybrid（main 加 large_M 的 256 行任务）/ small_M（一个 kernel 占满整卡），small_M 开到 M_r 256（它在 MI300X 的默认档界；任务目标判定开到 512）：M_r ≤ 256 small_M，Pro 512–1024 与 DS 512–2048 main，更大 hybrid（任务目标判定选中 DS ≤ 128 small_M、256–2048 main）；x 按它默认的每 1×128 量化 | 任务目标的判定（DS 只存 w2h 之前的代码；只存 w2h 之后对它 `M_r` 4–64 与 1024 慢 2–6%、1280 快 6%，3.2；新机器，均匀路由，同窗 2 个进程合并；bench 协议 30 次中位，背靠背连调 1 s × 4 轮；hybrid-eval 的 main、hybrid、small_M（开到 `M_r` 512）与它的默认分派逐个测，每点取最快）：本实现 ÷（hybrid-eval 最快路径的实测 + 同一份 shared 链的单卡实测），bench / 背靠背：DS DP4 `M_r` 1–512（取 2 的幂）bench 0.405 / 0.509 / 0.697 / 0.782 / 0.755 / 0.809 / 0.846 / 0.897 / 0.912 / 0.986、背靠背 0.699 / 0.547 / 0.791 / 0.861 / 0.921 / 0.957 / 0.965 / 1.001 / 0.975 / 0.985，1024 1.067 / 1.059，2048 0.974 / 0.952，4096 1.049 / 0.989，8192 0.977 / 0.949（仍慢的只有 1024 两种口径（测时走 `Down_tp` 档，现在是 stream 档 H 切）与 4096 bench，128 背靠背 1.001 持平；新机器上 bench 口径空等 0.8–1 ms 后就限流，没有不改数值、两种口径都成立的杠杆，列为已知差距，第 6 节；两种口径为什么会相反、新旧机器的定义见 [kernels.md 1.5](kernels.md#15-功耗墙与两种口径)）；Zipf 0.7 路由下都 ≤ 0.976（旧机器）。以下是更早的测量：不含 shared expert（约占 1/7 FLOPs；本实现含，比值对本实现偏严），TB/s、TFLOPS 各按自己的工作量；EP：每卡只算自己的 expert，token 按 expert 派发再收回；精度按它的量化点（x 与中间量每 1×128 一组，按每卡本地 expert 的全 I 分组；DS 每卡 I 576 不是 128 的倍数，不能按 TP 切片分）建的 FP32 参考核，判据同本实现，都过。EP 两项都测于 H 切之前（DS DP4 `M_r` ≥ 1409 未复测）。本实现 ÷ #8530：Pro DP8（复核中位，同卡 4 轮）几何均值 0.99×，M_r 1–32 快（0.66–0.94×），≥ 64 持平到慢（1.00–1.51×）；DS DP4 0.915×，M_r ≤ 256 快（0.62–0.97×），512–2048 持平（0.98–1.04×），4096 / 8192 慢（1.20 / 1.30×），M_r 8192 按各自工作量本实现 552 TFLOPS（21.1% / 48.6%）、#8530 614（23.5% / 54.1%）。本实现 ÷ hybrid-eval（M_r 取 1、2、4…）：Pro DP8 几何均值 1.035，M_r ≤ 32 快（0.65–0.95×）、≥ 64 慢（1.03–1.61×），逐个 0.655 / 0.760 / 0.867 / 0.809 / 0.869 / 0.949 / 1.034 / 1.126 / 1.217 / 1.266 / 1.261 / 1.485 / 1.606（到 4096）；DS DP4 0.949，≤ 128 快（0.62–0.96×）、256 持平（1.015）、≥ 512 慢（1.10–1.36×），逐个 0.616 / 0.668 / 0.844 / 0.850 / 0.850 / 0.858 / 0.911 / 0.962 / 1.015 / 1.175 / 1.135 / 1.100 / 1.268 / 1.355（到 8192）；小批本实现读权重快（Pro M_r 1：2.42 TB/s（46% / 53%）对它 1.50（28% / 33%）），大批它算得快（Pro M_r 4096：本实现 508 TFLOPS（19.4% / 44.8%）对它 699（26.7% / 61.6%）；DS 8192：552 对 640（24.5% / 56.4%）），快在 Down 的 K 是全 I、跨卡只搬路由行；#8530 ÷ hybrid-eval：Pro 1.046、DS 1.045（两个 EP 对照里 hybrid-eval 更强）。同口径（同一测量脚本，2 轮 × 30 次中位）：本实现去掉 shared（同权重建不含 shared 的层，Pro M_r ≥ 512、DS ≥ 8 有路径；其余档跳过 shared GEMM、只计时，慢 2–4%），hybrid-eval 的 x 改每 token 量化（比它默认的 1×128 快 1–5%），本实现 ÷ 它：Pro DP8 几何均值 1.125（stream 0.83–1.22×、prefill 1.26–1.72×），DS DP4 1.004（stream 0.80–1.11×、prefill 1.10–1.40×）；shared 只占本实现 0–8%（DP prefill 的 shared 在侧流上、藏在入口 all-gather 下）。大批差在两处：入口 all-gather 不与计算重叠（Pro M_r 4096：1024 µs 对它 99 µs，收 197 MiB，约 30 GB/s/链路，占可达 73%）；Down 的 K 只有 I/W（Down_tp 303 TFLOPS（11.6% / 26.7%）、HBM 6.77 GB，同例 Gate/Up 749（28.6% / 66%），它整层 777；Down 若到 Gate/Up 的效率，Pro M_r 4096 少 2131 µs、DS 8192 少 1588 µs）。中批两段通信露在外面（Pro M_r 256：入口 67 µs、出口求和 174 µs，GEMM 部分比它整个 kernel 少 91 µs）；小批本实现快在 EP 每卡选中的 expert 不均（M_r 1 时最忙卡是均值的 1.49–1.66×） |
| 逐 kernel（bench `--kernels`，手动开）：性能优化的衡量标准，以后的性能里程碑按它验收；配合 ATT（Advanced Thread Trace，rocprofv3 的指令级追踪）找瓶颈 | bench 的 `kernel_cost`：按 kernel 名前缀给 FLOPs、本卡 HBM 与 XGMI 字节（用该例实际路由；每个张量只算一次，是下界；集合通信、排序是近似） | 正常计时后两实现各再调 10 次（同协议），torch.profiler 设备时间线按空转 kernel 切出每次调用的 kernel，每个 kernel 取各卡中位里最慢的；打印 `MF_KERNEL` 行与每例一张表，不进 mf 表 | 每个 kernel 的 TFLOPS、TB/s（跨卡 kernel 另有 XGMI 每链路 GB/s）各给两个比：占 MI300X spec 峰值（FP8 稠密 2614.9 TFLOPS、HBM 5.3 TB/s）与占本机可达（FP8 GEMM 1135 TFLOPS、HBM 读 4.55 TB/s、XGMI 每链路 41.6 GB/s，本机实测，测法见 bench 注释；4 卡实测每链路 46，4 卡用例的 XGMI 占可达偏高约 11%）；Pro 各档最耗时的 kernel 见 [kernels.md 1.1](kernels.md#11-一次调用五步--三档) 折叠层 |
| 精度参考（判据里的 r） | 独立 FP32 torch 参考，不调被测 kernel：各卡算本卡 I 切片，跨卡求和 | 用例与 bench 的每次输出都核（graph 例核最后一次重放），容差见第 1 节 | mid 照路径量化：用例的 prefill 先舍入 bf16，prefill 的 H 切再按每卡 I 切片的 1×128 组（`bf16g`）；stream 档 H 切（Down 标签带 `_g128`）在 f32 上按同样的 1×128 组（`f32g`，不经 bf16）；bench 的两种 H 切同用例、其余按行（误差见第 5 节） |

<!-- mf:perf -->
基线来源（mf 记录）：12-14 22:52 冻结于提交 `e8dad5a3f3`（里程碑 M3，tag `mega-tp-refactor-M3`），bench 跑 3 次取中位数，GPU0,1,2,3，噪声 ±0.35%；bench 命令 `{task_dir}/venv/bin/python op_tests/multigpu_tests/test_mega_moe_tp_gfx942.py --cases ds_layer_tp4_m1 ds_layer_tp4_m2 ds_layer_tp4_m4 ds_layer_tp4_m8 ds_laye…`。对照实现与精度参考的来源见本节手写部分。

最近的性能里程碑 M6：相对冻结基线 1.000×，相对 M5 1.001×（mf 复核 V27：同卡 ABBA 4 对，GPU0,1,2,3，噪声 ±0.45%）。

<details><summary>逐 case（51 个，mf 生成）</summary>

| case | 基线 | 当前 | 累计加速 | 增量加速 | 对照 µs | 当前/对照 | 基线 TB/s | 当前 TB/s | 对照 TB/s | 基线 TFLOPS | 当前 TFLOPS | 对照 TFLOPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ds_dp4_m1 | 54.71 | 54.82 | 0.998× | 0.993× | 135.74 | 0.404 | 2.25 (42.5%) | 2.25 (42.5%) | 0.91 (17.1%) | 9.06 (0.3%) | 9.04 (0.3%) | 3.65 (0.1%) |
| ds_dp4_m2 | 92 | 91.74 | 0.998× | 0.997× | 181.68 | 0.505 | 2.40 (45.3%) | 2.41 (45.4%) | 1.22 (22.9%) | 10.8 (0.4%) | 10.8 (0.4%) | 5.45 (0.2%) |
| ds_dp4_m4 | 167.49 | 168.05 | 0.994× | 0.997× | 178.76 | 0.940 | 2.48 (46.9%) | 2.47 (46.7%) | 2.33 (43.9%) | 11.8 (0.5%) | 11.8 (0.5%) | 11.1 (0.4%) |
| ds_dp4_m8 | 231.76 | 232.14 | 1.001× | 1.000× | 247.07 | 0.939 | 3.12 (58.9%) | 3.12 (58.8%) | 2.93 (55.3%) | 17.1 (0.7%) | 17.1 (0.7%) | 16.0 (0.6%) |
| ds_dp4_m16 | 334.24 | 334.005 | 1.001× | 1.000× | 354.45 | 0.941 | 3.49 (65.9%) | 3.50 (66.0%) | 3.29 (62.2%) | 23.7 (0.9%) | 23.7 (0.9%) | 22.4 (0.9%) |
| ds_dp4_m32 | 445.16 | 445.89 | 0.998× | 1.000× | 458.68 | 0.974 | 3.56 (67.2%) | 3.56 (67.1%) | 3.46 (65.3%) | 35.6 (1.4%) | 35.6 (1.4%) | 34.6 (1.3%) |
| ds_dp4_m64 | 514.05 | 512.57 | 1.003× | 0.999× | 542.65 | 0.946 | 3.51 (66.2%) | 3.52 (66.4%) | 3.33 (62.7%) | 61.7 (2.4%) | 61.9 (2.4%) | 58.4 (2.2%) |
| ds_dp4_m128 | 551.13 | 550.05 | 1.003× | 0.999× | 607.62 | 0.908 | 3.33 (62.9%) | 3.34 (63.0%) | 3.02 (57.0%) | 115 (4.4%) | 115 (4.4%) | 104 (4.0%) |
| ds_dp4_m256 | 638.31 | 639.56 | 0.998× | 1.005× | 737.74 | 0.868 | 2.88 (54.4%) | 2.88 (54.3%) | 2.50 (47.1%) | 199 (7.6%) | 198 (7.6%) | 172 (6.6%) |
| ds_dp4_m512 | 830.34 | 831.81 | 0.998× | 1.002× | 1154.69 | 0.720 | 2.22 (41.9%) | 2.22 (41.9%) | 1.60 (30.2%) | 306 (11.7%) | 305 (11.7%) | 220 (8.4%) |
| ds_dp4_m1024 | 1422.83 | 1422.5 | 1.000× | 0.993× | 1889.62 | 0.752 | 1.30 (24.6%) | 1.31 (24.6%) | 0.98 (18.5%) | 357 (13.6%) | 357 (13.6%) | 268 (10.3%) |
| ds_dp4_m1280 | 1541.66 | 1543.79 | 0.997× | 0.999× | 2309.91 | 0.669 | 1.21 (22.8%) | 1.21 (22.8%) | 0.81 (15.2%) | 411 (15.7%) | 411 (15.7%) | 275 (10.5%) |
| ds_dp4_m2048 | 2065.68 | 2068.2 | 0.999× | 0.998× | 3300.20 | 0.626 | 0.91 (17.1%) | 0.91 (17.1%) | 0.57 (10.7%) | 491 (18.8%) | 491 (18.8%) | 307 (11.8%) |
| ds_dp4_m4096 | 3341.23 | 3415.32 | 0.980× | 0.998× | 6186.40 | 0.551 | 0.57 (10.8%) | 0.56 (10.6%) | 0.31 (5.9%) | 607 (23.2%) | 594 (22.7%) | 328 (12.5%) |
| ds_dp4_m8192 | 5806.15 | 5815.9 | 1.000× | 1.000× | 12028.14 | 0.483 | 0.35 (6.5%) | 0.34 (6.5%) | 0.17 (3.1%) | 699 (26.7%) | 698 (26.7%) | 337 (12.9%) |
| ds_layer_tp4_g1 | 19.85 | 19.29 | 1.028× | 1.005× | 19.62 | 0.983 | 1.90 (35.9%) | 1.96 (37.0%) | 1.92 (36.3%) | 6.24 (0.2%) | 6.43 (0.2%) | 6.31 (0.2%) |
| ds_layer_tp4_g2 | 29.925 | 29.625 | 1.011× | 1.004× | 29.30 | 1.010 | 2.18 (41.1%) | 2.20 (41.5%) | 2.22 (42.0%) | 8.28 (0.3%) | 8.36 (0.3%) | 8.46 (0.3%) |
| ds_layer_tp4_g4 | 46.735 | 46.935 | 0.998× | 1.008× | 66.59 | 0.703 | 2.62 (49.3%) | 2.60 (49.1%) | 1.84 (34.7%) | 10.6 (0.4%) | 10.6 (0.4%) | 7.45 (0.3%) |
| ds_layer_tp4_g8 | 86.385 | 85.805 | 1.013× | 1.011× | 92.03 | 0.927 | 2.59 (48.8%) | 2.60 (49.1%) | 2.43 (45.8%) | 11.5 (0.4%) | 11.5 (0.4%) | 10.8 (0.4%) |
| ds_layer_tp4_g10 | 93.68 | 93.565 | 0.998× | 1.009× | 105.81 | 0.883 | 2.87 (54.1%) | 2.87 (54.2%) | 2.54 (47.9%) | 13.2 (0.5%) | 13.2 (0.5%) | 11.7 (0.4%) |
| ds_layer_tp4_g12 | 112.455 | 112.2 | 1.005× | 1.007× | 116.81 | 0.962 | 2.89 (54.5%) | 2.89 (54.6%) | 2.78 (52.4%) | 13.2 (0.5%) | 13.2 (0.5%) | 12.7 (0.5%) |
| ds_layer_tp4_g13 | 118.805 | 118.775 | 0.998× | 1.001× | 126.31 | 0.943 | 3.00 (56.6%) | 3.00 (56.7%) | 2.82 (53.3%) | 13.6 (0.5%) | 13.6 (0.5%) | 12.7 (0.5%) |
| ds_layer_tp4_g16 | 132.65 | 133.22 | 0.996× | 1.002× | 138.91 | 0.958 | 3.16 (59.7%) | 3.15 (59.4%) | 3.02 (57.0%) | 14.9 (0.6%) | 14.9 (0.6%) | 14.3 (0.5%) |
| ds_layer_tp4_g32 | 227.14 | 229.565 | 0.991× | 1.002× | 227.19 | 1.012 | 3.22 (60.7%) | 3.18 (60.0%) | 3.21 (60.7%) | 17.5 (0.7%) | 17.3 (0.7%) | 17.4 (0.7%) |
| ds_layer_tp4_g64 | 350.655 | 351.355 | 0.999× | 1.002× | 355.87 | 0.989 | 3.38 (63.8%) | 3.37 (63.6%) | 3.33 (62.8%) | 22.6 (0.9%) | 22.6 (0.9%) | 22.3 (0.9%) |
| ds_layer_tp4_g136 | 477.645 | 478.89 | 0.997× | 1.000× | 489.15 | 0.977 | 3.43 (64.7%) | 3.42 (64.6%) | 3.35 (63.2%) | 35.3 (1.3%) | 35.2 (1.3%) | 34.4 (1.3%) |
| ds_layer_tp4_m1 | 20.32 | 20.63 | 0.985× | 0.996× | 30.02 | 0.682 | 1.86 (35.1%) | 1.83 (34.5%) | 1.26 (23.7%) | 6.10 (0.2%) | 6.00 (0.2%) | 4.13 (0.2%) |
| ds_layer_tp4_m2 | 29.74 | 29.64 | 1.004× | 0.998× | 45.79 | 0.647 | 2.19 (41.3%) | 2.20 (41.5%) | 1.42 (26.8%) | 8.33 (0.3%) | 8.36 (0.3%) | 5.41 (0.2%) |
| ds_layer_tp4_m4 | 49.075 | 48.835 | 1.010× | 1.009× | 109.84 | 0.445 | 2.49 (47.0%) | 2.50 (47.2%) | 1.11 (21.0%) | 10.1 (0.4%) | 10.1 (0.4%) | 4.51 (0.2%) |
| ds_layer_tp4_m8 | 86.375 | 85.955 | 1.005× | 1.006× | 158.78 | 0.541 | 2.59 (48.8%) | 2.60 (49.0%) | 1.41 (26.5%) | 11.5 (0.4%) | 11.5 (0.4%) | 6.24 (0.2%) |
| ds_layer_tp4_m16 | 160.94 | 162.04 | 0.993× | 0.998× | 156.52 | 1.036 | 2.61 (49.2%) | 2.59 (48.9%) | 2.68 (50.6%) | 12.3 (0.5%) | 12.2 (0.5%) | 12.7 (0.5%) |
| ds_layer_tp4_m32 | 211.48 | 211.43 | 1.000× | 0.997× | 228.86 | 0.924 | 3.45 (65.2%) | 3.45 (65.2%) | 3.19 (60.2%) | 18.7 (0.7%) | 18.7 (0.7%) | 17.3 (0.7%) |
| ds_layer_tp4_m64 | 320.32 | 318.38 | 1.004× | 1.006× | 334.15 | 0.954 | 3.70 (69.8%) | 3.72 (70.2%) | 3.55 (66.9%) | 24.7 (0.9%) | 24.9 (1.0%) | 23.7 (0.9%) |
| ds_layer_tp4_m128 | 429.32 | 427.76 | 1.003× | 1.001× | 440.24 | 0.972 | 3.70 (69.8%) | 3.71 (70.1%) | 3.61 (68.1%) | 36.9 (1.4%) | 37.1 (1.4%) | 36.0 (1.4%) |
| ds_layer_tp4_m256 | 505.08 | 506.255 | 0.997× | 0.997× | 522.98 | 0.969 | 3.59 (67.7%) | 3.58 (67.6%) | 3.47 (65.4%) | 62.8 (2.4%) | 62.6 (2.4%) | 60.6 (2.3%) |
| ds_layer_tp4_m512 | 557.905 | 561.2 | 0.994× | 0.999× | 585.29 | 0.959 | 3.31 (62.4%) | 3.29 (62.1%) | 3.15 (59.5%) | 114 (4.3%) | 113 (4.3%) | 108 (4.1%) |
| ds_layer_tp4_m1024 | 727.71 | 731.32 | 0.997× | 0.994× | 718.61 | 1.018 | 2.55 (48.1%) | 2.54 (47.9%) | 2.58 (48.7%) | 174 (6.7%) | 173 (6.6%) | 177 (6.7%) |
| ds_layer_tp4_m1280 | 824.67 | 824.31 | 1.001× | 0.998× | 793.19 | 1.039 | 2.26 (42.6%) | 2.26 (42.6%) | 2.35 (44.3%) | 192 (7.4%) | 192 (7.4%) | 200 (7.6%) |
| ds_layer_tp4_m2048 | 1074.48 | 1071.97 | 1.001× | 1.003× | 1135.55 | 0.945 | 1.75 (33.0%) | 1.75 (33.0%) | 1.65 (31.2%) | 236 (9.0%) | 237 (9.0%) | 223 (8.5%) |
| ds_layer_tp4_m4096 | 2147.02 | 2143.45 | 1.002× | 0.999× | 1786.00 | 1.201 | 0.89 (16.9%) | 0.90 (16.9%) | 1.07 (20.3%) | 236 (9.0%) | 237 (9.1%) | 284 (10.9%) |
| ds_layer_tp4_m8192 | 3938.17 | 3941.6 | 0.999× | 1.001× | 3157.87 | 1.245 | 0.51 (9.6%) | 0.51 (9.6%) | 0.63 (12.0%) | 258 (9.9%) | 257 (9.8%) | 321 (12.3%) |
| ds_layer_tp4_m16384 | 7658.69 | 7671.7 | 0.997× | 1.000× | 5770.95 | 1.330 | 0.28 (5.3%) | 0.28 (5.3%) | 0.38 (7.1%) | 265 (10.1%) | 265 (10.1%) | 352 (13.4%) |
| ds_layer_tp4_m32768 | 15204.3 | 15233.1 | 0.997× | 1.000× | 11670.18 | 1.306 | 0.16 (3.1%) | 0.16 (3.1%) | 0.21 (4.1%) | 267 (10.2%) | 266 (10.2%) | 348 (13.3%) |
| ds_w2h_dp4_m4 | 166.81 | 167.76 | 0.994× | 1.002× | 176.96 | 0.947 | 2.49 (47.0%) | 2.48 (46.8%) | 2.35 (44.3%) | 11.9 (0.5%) | 11.8 (0.5%) | 11.2 (0.4%) |
| ds_w2h_dp4_m64 | 510.14 | 512.98 | 0.994× | 0.997× | 540.87 | 0.948 | 3.54 (66.7%) | 3.52 (66.4%) | 3.34 (63.0%) | 62.2 (2.4%) | 61.8 (2.4%) | 58.6 (2.2%) |
| ds_w2h_dp4_m1024 | 1428 | 1424.83 | 1.003× | 1.004× | 1890.32 | 0.753 | 1.30 (24.5%) | 1.30 (24.6%) | 0.98 (18.5%) | 355 (13.6%) | 356 (13.6%) | 268 (10.3%) |
| ds_w2h_dp4_m4096 | 3318.9 | 3400.02 | 0.979× | 0.998× | 6208.56 | 0.547 | 0.58 (10.9%) | 0.56 (10.7%) | 0.31 (5.8%) | 611 (23.4%) | 597 (22.8%) | 327 (12.5%) |
| ds_w2h_tp4_g1 | 20.02 | 18.89 | 1.059× | 1.037× | 18.88 | 1.001 | 1.89 (35.6%) | 2.00 (37.7%) | 2.00 (37.7%) | 6.19 (0.2%) | 6.56 (0.3%) | 6.56 (0.3%) |
| ds_w2h_tp4_g8 | 87.13 | 87.355 | 0.998× | 0.993× | 91.03 | 0.960 | 2.56 (48.4%) | 2.56 (48.2%) | 2.45 (46.3%) | 11.4 (0.4%) | 11.3 (0.4%) | 10.9 (0.4%) |
| ds_w2h_tp4_g64 | 352.06 | 351.615 | 1.002× | 1.001× | 357.37 | 0.986 | 3.37 (63.5%) | 3.37 (63.6%) | 3.32 (62.6%) | 22.5 (0.9%) | 22.5 (0.9%) | 22.2 (0.8%) |
| ds_w2h_tp4_g136 | 478.725 | 478.645 | 1.000× | 1.000× | 488.00 | 0.981 | 3.42 (64.6%) | 3.42 (64.6%) | 3.36 (63.4%) | 35.2 (1.3%) | 35.2 (1.3%) | 34.5 (1.3%) |

TB/s、TFLOPS = bench 给出的每次调用数据量 / 运算量 ÷ 中位耗时，括号内占峰值（带宽 5.3 TB/s、算力 2614.9 TFLOPS）；对照 = a8w4_ptpc（MF_REF，同一 bench 进程、同一协议）

</details>

<!-- /mf:perf -->

<!-- mf:perf_mi300x -->
MI300X 数据来源（mf 记录）：12-07 05:03 冻结于提交 `6727de49c7`，bench 跑 3 次取中位数，GPU0,1,2,3（AMD Instinct MI300X，304 CU），噪声 ±0.62%；环境 torch 2.11.0+rocm7.2、FlyDSL 0.5.3、triton 3.9.0；bench 命令 `{task_dir}/venv/bin/python op_tests/multigpu_tests/test_mega_moe_tp_gfx942.py`。对照实现与精度参考的来源见本节手写部分。

<details><summary>逐 case（100 个，MI300X，mf 冻结 3 次中位）</summary>

| case | 当前 µs | 对照 µs | 当前/对照 | 当前 TB/s | 对照 TB/s | 当前 TFLOPS | 对照 TFLOPS |
|---|---|---|---|---|---|---|---|
| ds_dp4_m1 | 88.4 | 155.30 | 0.570 | 1.37 (25.8%) | 0.78 (14.7%) | 5.60 (0.4%) | 3.19 (0.2%) |
| ds_dp4_m2 | 123.75 | 226.56 | 0.546 | 1.84 (34.8%) | 1.01 (19.0%) | 8.01 (0.6%) | 4.37 (0.3%) |
| ds_dp4_m4 | 165.02 | 220.79 | 0.743 | 2.49 (47.0%) | 1.86 (35.1%) | 12.0 (0.9%) | 8.98 (0.7%) |
| ds_dp4_m8 | 240.89 | 297.40 | 0.810 | 3.08 (58.2%) | 2.50 (47.1%) | 16.5 (1.3%) | 13.3 (1.0%) |
| ds_dp4_m12 | 290.55 | 354.54 | 0.820 | 3.40 (64.2%) | 2.79 (52.6%) | 20.5 (1.6%) | 16.8 (1.3%) |
| ds_dp4_m16 | 327.19 | 389.98 | 0.839 | 3.50 (66.0%) | 2.94 (55.4%) | 24.2 (1.9%) | 20.3 (1.6%) |
| ds_dp4_m32 | 444.02 | 504.22 | 0.881 | 3.61 (68.0%) | 3.17 (59.9%) | 35.7 (2.7%) | 31.4 (2.4%) |
| ds_dp4_m64 | 515.23 | 578.87 | 0.891 | 3.49 (65.9%) | 3.11 (58.6%) | 61.5 (4.7%) | 54.8 (4.2%) |
| ds_dp4_m128 | 574.34 | 644.20 | 0.892 | 3.20 (60.4%) | 2.85 (53.8%) | 110 (8.4%) | 98.4 (7.5%) |
| ds_dp4_m256 | 662.97 | 751.49 | 0.883 | 2.78 (52.4%) | 2.45 (46.2%) | 191 (14.6%) | 169 (12.9%) |
| ds_dp4_m512 | 981 | 1074.47 | 0.916 | 1.88 (35.5%) | 1.72 (32.4%) | 259 (19.8%) | 236 (18.1%) |
| ds_dp4_m1024 | 1388.38 | 1660.80 | 0.831 | 1.34 (25.2%) | 1.12 (21.1%) | 365 (28.0%) | 305 (23.4%) |
| ds_dp4_m2048 | 2527.84 | 3227.69 | 0.795 | 0.74 (14.0%) | 0.58 (11.0%) | 401 (30.7%) | 314 (24.0%) |
| ds_dp4_m4096 | 4913.64 | 6131.46 | 0.801 | 0.39 (7.4%) | 0.31 (5.9%) | 413 (31.6%) | 331 (25.3%) |
| ds_dp4_m8192 | 9235.92 | 11464.92 | 0.805 | 0.22 (4.1%) | 0.17 (3.3%) | 439 (33.6%) | 354 (27.1%) |
| ds_layer_tp4_m1 | 28.47 | 30.01 | 0.949 | 1.33 (25.0%) | 1.26 (23.7%) | 4.35 (0.3%) | 4.13 (0.3%) |
| ds_layer_tp4_m2 | 44.66 | 46.87 | 0.953 | 1.48 (28.0%) | 1.41 (26.7%) | 5.55 (0.4%) | 5.29 (0.4%) |
| ds_layer_tp4_m4 | 79.96 | 119.60 | 0.669 | 1.54 (29.1%) | 1.03 (19.5%) | 6.20 (0.5%) | 4.14 (0.3%) |
| ds_layer_tp4_m8 | 110.59 | 185.47 | 0.596 | 2.02 (38.1%) | 1.20 (22.7%) | 8.96 (0.7%) | 5.34 (0.4%) |
| ds_layer_tp4_m16 | 153.47 | 179.91 | 0.849 | 2.67 (50.4%) | 2.28 (43.0%) | 12.9 (1.0%) | 11.0 (0.8%) |
| ds_layer_tp4_m32 | 222.35 | 249.31 | 0.892 | 3.25 (61.3%) | 2.90 (54.6%) | 17.8 (1.4%) | 15.9 (1.2%) |
| ds_layer_tp4_m48 | 277.98 | 309.19 | 0.898 | 3.51 (66.1%) | 3.15 (59.5%) | 21.4 (1.6%) | 19.2 (1.5%) |
| ds_layer_tp4_m64 | 319.66 | 353.15 | 0.896 | 3.65 (68.8%) | 3.30 (62.3%) | 24.8 (1.9%) | 22.4 (1.7%) |
| ds_layer_tp4_m128 | 424.84 | 470.14 | 0.904 | 3.79 (71.5%) | 3.43 (64.7%) | 37.3 (2.9%) | 33.7 (2.6%) |
| ds_layer_tp4_m256 | 500.79 | 546.66 | 0.921 | 3.61 (68.1%) | 3.30 (62.3%) | 63.3 (4.8%) | 58.0 (4.4%) |
| ds_layer_tp4_m512 | 572.5 | 609.60 | 0.939 | 3.22 (60.8%) | 3.03 (57.1%) | 111 (8.5%) | 104 (8.0%) |
| ds_layer_tp4_m1024 | 695.2 | 725.07 | 0.963 | 2.67 (50.4%) | 2.56 (48.3%) | 182 (14.0%) | 175 (13.4%) |
| ds_layer_tp4_m1280 | 742.01 | 753.23 | 0.974 | 2.51 (47.3%) | 2.47 (46.6%) | 214 (16.3%) | 210 (16.1%) |
| ds_layer_tp4_m2048 | 1055.81 | 1067.46 | 0.990 | 1.78 (33.6%) | 1.76 (33.2%) | 240 (18.4%) | 238 (18.2%) |
| ds_layer_tp4_m4096 | 1487.58 | 1628.19 | 0.916 | 1.29 (24.3%) | 1.18 (22.2%) | 341 (26.1%) | 312 (23.8%) |
| ds_layer_tp4_m8192 | 2692.5 | 2950.41 | 0.912 | 0.74 (14.0%) | 0.68 (12.8%) | 377 (28.8%) | 344 (26.3%) |
| ds_layer_tp4_m16384 | 5230.07 | 5708.53 | 0.921 | 0.42 (7.8%) | 0.38 (7.2%) | 388 (29.7%) | 355 (27.2%) |
| ds_layer_tp4_m32768 | 10343.7 | 10905.18 | 0.949 | 0.24 (4.6%) | 0.23 (4.3%) | 392 (30.0%) | 372 (28.5%) |
| mtp_dp4_m1 | 55.45 | 66.99 | 0.830 | 1.15 (21.7%) | 0.95 (18.0%) | 5.11 (0.4%) | 4.23 (0.3%) |
| mtp_dp4_m2 | 90.49 | 174.46 | 0.523 | 1.27 (24.0%) | 0.66 (12.4%) | 6.26 (0.5%) | 3.25 (0.2%) |
| mtp_dp4_m4 | 115.81 | 178.49 | 0.654 | 1.71 (32.3%) | 1.11 (21.0%) | 9.78 (0.7%) | 6.34 (0.5%) |
| mtp_dp4_m8 | 141.59 | 203.99 | 0.696 | 2.30 (43.4%) | 1.60 (30.1%) | 16.0 (1.2%) | 11.1 (0.8%) |
| mtp_dp4_m16 | 182.82 | 247.53 | 0.739 | 2.69 (50.7%) | 1.98 (37.4%) | 24.8 (1.9%) | 18.3 (1.4%) |
| mtp_dp4_m32 | 216.18 | 281.27 | 0.769 | 2.74 (51.6%) | 2.10 (39.7%) | 41.9 (3.2%) | 32.2 (2.5%) |
| mtp_dp4_m64 | 240.13 | 308.07 | 0.780 | 2.57 (48.6%) | 2.01 (37.9%) | 75.5 (5.8%) | 58.8 (4.5%) |
| mtp_dp4_m128 | 290.93 | 372.78 | 0.783 | 2.13 (40.2%) | 1.66 (31.4%) | 125 (9.5%) | 97.2 (7.4%) |
| mtp_dp4_m256 | 359.55 | 458.60 | 0.787 | 1.73 (32.7%) | 1.36 (25.6%) | 202 (15.4%) | 158 (12.1%) |
| mtp_dp4_m320 | 396.97 | 505.99 | 0.783 | 1.57 (29.7%) | 1.23 (23.3%) | 228 (17.5%) | 179 (13.7%) |
| mtp_dp4_m512 | 585.81 | 674.15 | 0.871 | 1.07 (20.2%) | 0.93 (17.6%) | 247 (18.9%) | 215 (16.4%) |
| mtp_dp4_m1024 | 968.23 | 1208.48 | 0.807 | 0.66 (12.5%) | 0.53 (10.0%) | 299 (22.9%) | 240 (18.3%) |
| mtp_dp4_m2048 | 1637.55 | 2113.48 | 0.774 | 0.40 (7.6%) | 0.31 (5.9%) | 354 (27.1%) | 274 (21.0%) |
| mtp_dp4_m4096 | 3231.06 | 4211.98 | 0.767 | 0.22 (4.1%) | 0.17 (3.1%) | 359 (27.5%) | 275 (21.1%) |
| mtp_dp4_m8192 | 6477.82 | 8584.65 | 0.756 | 0.12 (2.3%) | 0.09 (1.7%) | 358 (27.4%) | 270 (20.7%) |
| mtp_layer_tp4_m1 | 21.61 | 23.73 | 0.911 | 1.09 (20.5%) | 0.99 (18.7%) | 3.28 (0.3%) | 2.98 (0.2%) |
| mtp_layer_tp4_m2 | 30.77 | 32.73 | 0.944 | 1.23 (23.2%) | 1.15 (21.8%) | 4.60 (0.4%) | 4.33 (0.3%) |
| mtp_layer_tp4_m4 | 46.67 | 48.91 | 0.953 | 1.42 (26.8%) | 1.36 (25.6%) | 6.07 (0.5%) | 5.79 (0.4%) |
| mtp_layer_tp4_m8 | 81.39 | 135.93 | 0.599 | 1.42 (26.7%) | 0.85 (16.0%) | 6.96 (0.5%) | 4.17 (0.3%) |
| mtp_layer_tp4_m16 | 107.97 | 138.86 | 0.778 | 1.89 (35.7%) | 1.47 (27.8%) | 10.5 (0.8%) | 8.16 (0.6%) |
| mtp_layer_tp4_m32 | 134.99 | 167.75 | 0.810 | 2.48 (46.7%) | 1.99 (37.6%) | 16.8 (1.3%) | 13.5 (1.0%) |
| mtp_layer_tp4_m64 | 172.64 | 203.57 | 0.848 | 2.77 (52.3%) | 2.35 (44.4%) | 26.2 (2.0%) | 22.3 (1.7%) |
| mtp_layer_tp4_m128 | 206.68 | 249.09 | 0.824 | 2.89 (54.6%) | 2.40 (45.3%) | 43.8 (3.4%) | 36.4 (2.8%) |
| mtp_layer_tp4_m256 | 232.59 | 275.31 | 0.841 | 2.68 (50.6%) | 2.26 (42.7%) | 77.9 (6.0%) | 65.8 (5.0%) |
| mtp_layer_tp4_m512 | 293.8 | 338.38 | 0.864 | 2.14 (40.4%) | 1.86 (35.0%) | 123 (9.4%) | 107 (8.2%) |
| mtp_layer_tp4_m1024 | 385.41 | 425.62 | 0.905 | 1.66 (31.3%) | 1.50 (28.3%) | 188 (14.4%) | 170 (13.0%) |
| mtp_layer_tp4_m1152 | 481.31 | 464.43 | 1.025 | 1.33 (25.1%) | 1.38 (26.1%) | 169 (13.0%) | 176 (13.4%) |
| mtp_layer_tp4_m1280 | 402.47 | 471.32 | 0.854 | 1.60 (30.2%) | 1.37 (25.8%) | 225 (17.2%) | 192 (14.7%) |
| mtp_layer_tp4_m2048 | 672.99 | 653.79 | 1.029 | 0.98 (18.5%) | 1.01 (19.0%) | 215 (16.5%) | 222 (17.0%) |
| mtp_layer_tp4_m4096 | 1094.26 | 1115.87 | 0.981 | 0.64 (12.1%) | 0.63 (11.9%) | 265 (20.3%) | 260 (19.9%) |
| mtp_layer_tp4_m8192 | 1903.26 | 1984.23 | 0.955 | 0.41 (7.8%) | 0.40 (7.5%) | 305 (23.3%) | 292 (22.4%) |
| mtp_layer_tp4_m16384 | 3727.51 | 3966.41 | 0.943 | 0.26 (4.8%) | 0.24 (4.5%) | 311 (23.8%) | 292 (22.4%) |
| mtp_layer_tp4_m32768 | 7606.69 | 8135.73 | 0.935 | 0.17 (3.2%) | 0.16 (3.0%) | 305 (23.3%) | 285 (21.8%) |
| tp2_m1 | 16.78 | 18.98 | 0.878 | 0.87 (16.5%) | 0.77 (14.6%) | 3.22 (0.2%) | 2.85 (0.2%) |
| tp2_m2 | 23.33 | 25.24 | 0.929 | 1.20 (22.7%) | 1.11 (21.0%) | 4.63 (0.4%) | 4.28 (0.3%) |
| tp2_m4 | 39.07 | 41.52 | 0.941 | 1.38 (25.9%) | 1.29 (24.4%) | 5.54 (0.4%) | 5.21 (0.4%) |
| tp2_m8 | 56.75 | 65.77 | 0.867 | 1.79 (33.8%) | 1.55 (29.2%) | 7.62 (0.6%) | 6.58 (0.5%) |
| tp2_m16 | 87.52 | 87.54 | 0.998 | 2.19 (41.4%) | 2.19 (41.4%) | 9.88 (0.8%) | 9.88 (0.8%) |
| tp2_m32 | 125.93 | 126.73 | 0.994 | 2.54 (48.0%) | 2.53 (47.7%) | 13.7 (1.1%) | 13.7 (1.0%) |
| tp2_m48 | 161.69 | 161.47 | 1.001 | 2.58 (48.7%) | 2.59 (48.8%) | 16.1 (1.2%) | 16.1 (1.2%) |
| tp2_m64 | 186.45 | 186.13 | 1.003 | 2.64 (49.8%) | 2.64 (49.9%) | 18.6 (1.4%) | 18.6 (1.4%) |
| tp2_m128 | 235.3 | 235.38 | 1.000 | 2.70 (50.9%) | 2.70 (50.9%) | 29.4 (2.2%) | 29.4 (2.2%) |
| tp2_m256 | 268.14 | 269.16 | 0.998 | 2.54 (48.0%) | 2.53 (47.8%) | 51.6 (3.9%) | 51.4 (3.9%) |
| tp2_m512 | 352.33 | 320.68 | 1.100 | 1.96 (36.9%) | 2.15 (40.6%) | 78.6 (6.0%) | 86.3 (6.6%) |
| tp2_m1024 | 403.71 | 403.23 | 1.003 | 1.72 (32.5%) | 1.72 (32.5%) | 137 (10.5%) | 137 (10.5%) |
| tp2_m2048 | 522.7 | 568.51 | 0.920 | 1.35 (25.5%) | 1.24 (23.4%) | 212 (16.2%) | 195 (14.9%) |
| tp2_m4096 | 1032.86 | 1067.98 | 0.967 | 0.70 (13.3%) | 0.68 (12.8%) | 214 (16.4%) | 207 (15.9%) |
| tp2_m8192 | 1669.6 | 1837.31 | 0.909 | 0.46 (8.7%) | 0.42 (7.9%) | 265 (20.3%) | 241 (18.4%) |
| tp2_m16384 | 3116.52 | 3517.76 | 0.886 | 0.27 (5.2%) | 0.24 (4.6%) | 284 (21.7%) | 252 (19.3%) |
| tp2_m32768 | 6165.93 | 6864.38 | 0.897 | 0.17 (3.1%) | 0.15 (2.8%) | 287 (22.0%) | 258 (19.7%) |
| tp4_m1 | 14.19 | 16.48 | 0.864 | 0.62 (11.7%) | 0.53 (10.1%) | 1.91 (0.1%) | 1.64 (0.1%) |
| tp4_m2 | 17 | 20.15 | 0.845 | 0.97 (18.2%) | 0.82 (15.4%) | 3.18 (0.2%) | 2.68 (0.2%) |
| tp4_m4 | 26.42 | 30.83 | 0.858 | 1.20 (22.6%) | 1.03 (19.4%) | 4.09 (0.3%) | 3.51 (0.3%) |
| tp4_m8 | 39.67 | 46.99 | 0.844 | 1.56 (29.3%) | 1.31 (24.8%) | 5.45 (0.4%) | 4.60 (0.4%) |
| tp4_m16 | 56.89 | 71.53 | 0.795 | 1.94 (36.5%) | 1.54 (29.1%) | 7.60 (0.6%) | 6.05 (0.5%) |
| tp4_m32 | 85.96 | 93.18 | 0.922 | 2.27 (42.8%) | 2.09 (39.5%) | 10.1 (0.8%) | 9.28 (0.7%) |
| tp4_m48 | 102.3 | 108.97 | 0.938 | 2.43 (45.9%) | 2.28 (43.1%) | 12.7 (1.0%) | 11.9 (0.9%) |
| tp4_m64 | 112.9 | 121.46 | 0.930 | 2.63 (49.6%) | 2.44 (46.1%) | 15.3 (1.2%) | 14.2 (1.1%) |
| tp4_m128 | 138.92 | 151.99 | 0.911 | 2.74 (51.7%) | 2.50 (47.3%) | 24.9 (1.9%) | 22.8 (1.7%) |
| tp4_m256 | 158.75 | 182.22 | 0.871 | 2.58 (48.7%) | 2.25 (42.5%) | 43.6 (3.3%) | 38.0 (2.9%) |
| tp4_m512 | 243.12 | 207.52 | 1.163 | 1.71 (32.3%) | 2.00 (37.8%) | 56.9 (4.4%) | 66.7 (5.1%) |
| tp4_m1024 | 288.2 | 257.45 | 1.118 | 1.46 (27.6%) | 1.64 (30.9%) | 96.1 (7.3%) | 108 (8.2%) |
| tp4_m2048 | 318.69 | 369.67 | 0.861 | 1.35 (25.5%) | 1.17 (22.0%) | 174 (13.3%) | 150 (11.5%) |
| tp4_m4096 | 858.94 | 708.99 | 1.211 | 0.53 (9.9%) | 0.64 (12.0%) | 129 (9.9%) | 156 (11.9%) |
| tp4_m8192 | 1321.3 | 1206.46 | 1.095 | 0.37 (7.1%) | 0.41 (7.7%) | 168 (12.8%) | 184 (14.0%) |
| tp4_m16384 | 2270.69 | 2280.71 | 0.994 | 0.25 (4.8%) | 0.25 (4.8%) | 195 (14.9%) | 194 (14.9%) |
| tp4_m32768 | 4152.14 | 4341.33 | 0.955 | 0.18 (3.4%) | 0.17 (3.2%) | 213 (16.3%) | 204 (15.6%) |

TB/s、TFLOPS = bench 给出的每次调用数据量 / 运算量 ÷ 中位耗时，括号内占峰值（带宽 5.3 TB/s、算力 1307.4 TFLOPS）；对照 = a8w4_ptpc（MF_REF，同一 bench 进程、同一协议）

</details>

<!-- /mf:perf_mi300x -->

## 5. 测试覆盖

| 基本功能：[test_mega_moe_tp_gfx942.py](../../../../../op_tests/multigpu_tests/test_mega_moe_tp_gfx942.py) `-m basic`（`commands.correctness`，54 例；4 卡跑 39 例约 95 s（其中档表核对 2 例只用 CPU），Pro 的 15 例要 8 卡）：每种 last_path 各一例（DS 12 种、MTP 12 种、Pro 15 种）、sglang ar 实例的 4 种层各一例、两个空批、工作区垃圾 7 例、档表核对 2 例；每例调两次（第二次用 int64 / bf16 的非连续路由视图写进 NaN 预填的 out），核路径、错误位、判据、两次调用逐位（AR 另核各卡逐位）、padding 行为 0、out 原样返回；DS 的层另核不持有 TP 排法的 w2，sglang ar 实例的工作区（只有 DS 的层用）不建只有 TP 档读的缓冲 | 用例 | 结果（MI308X / MI300X） |
|---|---|---|
| decode 档 #1、#2：DS 读 w2h 的整层单 kernel（AR M1 是 Down 等 mid 前先解码 w2h 的版本，每 WG 一个 Gate/Up 任务；DP 版入口并进）；MTP 的两个 kernel 与 DP 入口（`quant_ag`）；sglang 的 ar 实例（`max_local_tokens` 256：`ds_borrow_tp4` 用 `weights_from` 借 ds_dp4 层，`ds_w2h_borrow_tp4` / `ds_w2h_borrow_dp_tp4` 借传了 `w2h_only=True` 的 AR / DP 层：输出都与 ds_layer_tp4 逐位相同，借来的层只持有出借方的权重张量）；两种整层单 kernel 在分配器空闲块填垃圾后再调同一批（落地区、出口槽与奇偶字是协议状态，同 decode 交换的收件箱，不填） | ds_layer_tp4_m1；ds_dp4_m1；ds_borrow_tp4_m2、ds_w2h_borrow_tp4_m4、ds_w2h_borrow_dp_tp4_m4；mtp_layer_tp4_m6、mtp_dp4_m1；test_workspace_garbage：ds_layer_tp4_m4、ds_dp4_m4 | 过（DS 未复测）/ 过 |
| stream 档 #3–#6：MTP 的 moesum_lamport、reduce_flag、流式 Down_tp，块 16 / 32 / 64，shared 在侧流折叠；DS 的 H 切：AR 版块 16 / 32 / 64（mid 按行 scale 写进各卡落地区、Down H 读 w2h、出口拼列）与过 2816 的子批（2817 两个、8192 三个），DP 版块 16 / 32（入口并进确定性排序）与块 64（入口只发首块、Gate/Up 推行，routed 块按 XCD 4 块一组）；sglang ar 实例的 M1024（自建权重）；垃圾用例 AR M17、DP `M_r` 5 / 401（落地区、收件箱与奇偶是协议状态，不填；再调时路由止于 4 KiB 页界、起点不按 16 B 对齐：AR M17 的排序按 16 B 一块读会跨页，层先复制路由，输出逐位不变） | ds_layer_tp4_m17、m65、m833、m2817、m8192；ds_ar256_tp4_m1024；ds_dp4_m5、m256、m401；mtp_layer_tp4_m7、m513、m1025、m1195；mtp_dp4_m2、m26、m129、m299；test_workspace_garbage：ds_layer_tp4_m17、ds_dp4_m5、m401 | 过（DS 未复测）/ 过 |
| prefill 档 #7、#8：MTP 的 prefill Down_tp（bf16 mid）与 DP 的 shared 折叠；DS DP 的 H 切（x 按 token 最小 expert 号的顺序由 SDMA 全收集，大行 tile Gate/Up 按项等 x、取票、收尾按 1×128 组量化，确定性排序两次 launch，mid 全收集与推送，Down 合并组 scale，2 个列组按整轮分项（余数 0 的整轮随机输入走不到），最后一次 launch 加本卡与推来的和，侧流 shared Down GEMM 在切行 tile 之后发、最后一次 launch 前汇合（路径核先后）；行 tile 128、256 各一例，参考的 mid 也按 1×128 组）；H 切的持久缓冲与分配器空闲块填垃圾后再调同一批，输出逐位不变、无超时；空批不发 kernel | ds_dp4_m1409、m4097；mtp_layer_tp4_m1366；mtp_dp4_m342；test_workspace_garbage：ds_dp4_m1536、m4097；空批 ds_layer_tp4_m0、ds_dp4_m0 | 过（DS 未复测）/ 过 |
| Pro（8 卡）三档各路径：decode 混合、moesum_lamport（块 16 / 32）、reduce_flag（块 32 / 64）、流式（块 64）与 prefill Down_tp，stream 档的 shared 并进与折叠都有（折叠段的首行 TP8 M257、DP8 `M_r` 33，后者接 reduce_flag），Gate/Up 与 Down 都读 16 B 布局；shared 用 128×128 块 scale；TP8 M8192 的 shared Down 在 Down_tp 里算（M 不是 64 的倍数时 shared 任务的末块不满与补齐任务没有用例，只有单卡 kernel 实测）；DP8 decode 档入口并进 Gate/Up，过了 decode 档入口直写，prefill 的 shared 本地化（M_r 353 本卡行由主流先量化，2049 起在侧流量化） | pro_layer_tp8_m1、m23、m49、m257、m833、m3585、m8192；pro_dp8_m1、m3、m7、m10、m33、m201、m353、m2049 | 未跑 / 过 |
| 分档（档表）：planner 按各层档表规划路径表每行与 GRAPH 每例（捕获里）：规划出的 kernel 序列与路径表逐字相同（三档都在表里，含 DS AR 过 2816 的子批），bf16 mid 的行恰是 prefill 档；各表每行（本形状的批走得到的）至少被一行路径表或 GRAPH 例规划到（Pro DP 表末行由 pro_dp8 2049 走到）（CPU，不建层） | test_paths_planned、test_tables_covered | 过（CPU） |

| 性能：同一文件 `python <文件> --cases <例>`（`commands.bench` 跑 Flash 51 例：eager 36 + CUDA graph 15，其中 `ds_w2h_*` 8 例与同 M 的 `ds_*` 构造相同；MTP、Pro 的例同法另跑（不在 `commands.bench`）；不带 `--cases` 的默认例表仍列着不再受理的 Qwen 例，跑到第一例 tp2 就报错；每次计时都过判据与逐位检查（graph 例核最后一次重放；判据的 mid 参考：DP 的两种 H 切按 1×128 组，prefill 版 `bf16g`、stream 版 `f32g`（误差 ≤ 0.65%），其余按行；DS DP prefill H 切的 bench 例（`M_r` 2048 / 4096 / 8192）在 11 组种子（0–9 与 1527905550）下，1×128 组参考的 err_ratio 3.38–4.14%，离 4.5% 至少 0.36 个百分点，按行参考时 3.94–4.53%，一个种子在 4096 超线）；起池时先自检两实现的 shared 侧流都与主流并发，否则退出） | case | 结果（MI308X / MI300X） |
|---|---|---|
| 每个形状的全部分档：AR 的 M 取 1…32768、DP 的 M_r 取 1…8192（Pro 到 4096）的 2 的幂，另加档内的点（DS 48、DS 与 Pro 1280、MTP 1152 / 1280、DS DP 12 / 1280（sglang 的补齐点）、MTP DP 320）；Pro DP8 另对照 #8530；DS DP `M_r` 1024（stream 档 H 切块 64 的中段）只有这里的例（核判据与两次调用逐位，不核路径）；DS TP4 另有 CUDA graph 口径 11 例（sglang 的 decode：M 1、2、4、8 是 decode 档，10、12、13、16、32、64、136 是捕获里的 stream 档，10 / 12 在 eager 里仍是 decode 档；没有 128，取 sglang 的上限 136；捕获里的界 9 本身没有例，计时见第 4 节来源表）；`ds_w2h_*` 8 例（graph M 1 / 8 / 64 / 136、DP `M_r` 4 / 64 / 1024 / 4096）：层多传 `w2h_only=True`，构造与同 M 的 `ds_*` 例相同 | ds_layer_tp4_m*、mtp_layer_tp4_m*（36）；ds_dp4_m*、mtp_dp4_m*（31）；pro_layer_tp8_m*（17）、pro_dp8_m*（13）；ds_layer_tp4_g*（11）；ds_w2h_tp4_g*、ds_w2h_dp4_m*（8） | MTP：MI308X 见第 4 节表 / 旧 100 例 ÷ 对照 0.52–1.03，最高 2.89 TB/s、359 TFLOPS；Pro ÷ 对照 0.61–1.01，最高 3.87 TB/s（73% / 85%）、506 TFLOPS（19% / 45%）；Flash（第 4 节第一个生成块，现行代码）eager ÷ 对照 0.401–1.311，最高 3.73 TB/s（70% / 82%）、699 TFLOPS（27% / 62%），graph ÷ 对照 0.675–1.032，`ds_w2h_*` ÷ 对照 0.540–1.016（MI300X 旧 100 例是冻结的 3 次中位，Pro 是复核中位，Flash 是同卡交替复核）；`--kernels`（手动开，不在 `commands.bench` 里）跑过 Pro 30 例：每个 kernel 都有 FLOPs / 字节模型，无一项超本机可达（最高是 stream Gate/Up 读 HBM 96%、shared GEMM 的 FP8 71%、DP 入口 XGMI 85%），无副流时 kernel 时间之和等于设备跨度；例外是 DP8 prefill 档的本地 shared：模型把本卡 `x` 的行量化按全部 W·M_r 行计字节（报出的 TB/s 是实际的 8 倍），清 `loc` 末列的 fill 没建模；TP8 M ≥ 8192 的 `down_prefill_bm64_ar_sc` 按不带求和的 prefill Down 计（不含 shared Down 与跨卡求和，报出的 TFLOPS 偏低）；stream 档并进 shared 的 `_sh` kernel 按只有 routed 计（流式 Down_tp 的 `_ar_sh` 也不计跨卡求和，报出的偏低）；`gateup_decode_ag` 按 Gate/Up 计（不含入口的推与 XGMI），`quant_ag_pq` 按 `quant_ag` 计（多算读 `x`） |

| 其他覆盖：同一文件 `-m "not basic"`（`commands.verify_extra`，102 例；4 卡跑 72 例约 2 分钟（其中建表校验 1 例只用 CPU），Pro 的 30 例要 8 卡） | 为什么前两类覆盖不了 | 用例 | 结果（MI308X / MI300X） |
|---|---|---|---|
| DS 其余 35 条：读 w2h 的整层单 kernel AR M2 / 3、8 / 9（每 WG 一个 / 两个 Gate/Up 任务的两处交界）、4、10、16（decode 档末行；9 / 10 / 16 eager 都是 decode，graph 用例在 9 / 10 两侧换档），DP `M_r` 2 / 3（两个 / 一个任务）、4；AR stream H 切块 16 / 32 的末行 64 / 832（下一行 65 / 833 在基本功能）、137（Down H 每 wave 管的列由 64 减到 32 的首批），sglang 的 136、512、1024 与 stream 档末行 2816；DP stream H 切块 16 / 32 的两侧 16 / 17、65（routed 块按 XCD 分组的首批）、864、末行 1120；prefill H 切首行 1121、1535 / 1536、2048（sglang 补齐到 256 的倍数）、2049（graph、超时、DP 逐位与 1×128 精度用例用的批）与行 tile 128 的末行 4096；传了 `w2h_only=True` 的层（`ds_w2h_tp4` 6 行、`ds_w2h_dp4` 2 行）另比同形状的层逐位相同，并先用另一组权重建好、再 `set_weights`（各卡重新交换 w2 行与 shared w2 行）；sglang ar 实例借 ds_dp4 层的 M1 / 13 / 17 / 136 / 1024、借传了 `w2h_only=True` 的 AR 层的 M1 / 16（与出借方的调用穿插）；Pro 其余 17 条路径行（TP8 M5、M48（与 M23 同路径）、M1025、M1793（与 M833 同路径）；各档末行 TP8 M22、3584，DP8 `M_r` 2、6（与 3 同路径）、200、352，档界含端点；shared 并进 / 折叠的交界 TP8 M256 / 832，DP8 `M_r` 32 / 104 / 105（按 W·M_r）；持久化 Gate/Up：TP8 M16384（带 C_s）、DP8 `M_r` 2048）；层的卡数等于池的卡数时用默认组建（4 卡池是 MTP AR，8 卡池换成基本功能里的 Pro AR），MTP AR 层也先用另一组权重建、再 `set_weights`；MTP 的分派交界与 DS DP 的块界 400 / 401 只测上侧（同一条块界规则在 Pro 的 200 / 201 两侧都测），其余两侧都测；冗余（与另一行同路径、同配方，已不是档界，留着不删）：ds_dp4_m1535（同 m1536）、ds_w2h_tp4_m512（同 m832） | 路径同基本功能行；bench 不核路径与区间端点、不比两次调用，也不建借权重的层 | test_basic 的 DS（35）、Pro（17）非 basic 行 | 未跑 / 过 |
| 表外的层（Qwen3.8 TP4、DS 的 E 512 与 TP2；报错列出 `MODELS` 各行的名字、形状、模式与激活）、非法配置、权重、参数在首个集合操作前报错，之后仍算对；128×128 块 scale：行列不是 128 的倍数、与 32×32 块混用、形状两种都不是；DS 的 DP 层建不了 H 切（`max_local_tokens` 33947）、MTP 层传 `w2h_only=True`；DP 层的入口缓冲超 32 位偏移（DS `max_local_tokens` 102301）；`weights_from`：既不给权重也不借、既给又借、借的不是开着的实例、另一层 / 组（出借方的通信器临时换成只含 0、2 号卡的组：4 卡池没有含 0 号卡的另一 4 卡组）/ 卡，出借方没有本层要读的权重（ag_rs 借 ar；8 卡池另有 Pro：`max_local_tokens` 1024 的 ar 借 ag_rs，最大批恰到 8192 行，缺 shared Down 尾）；E8M0 码 255 只在 w2 scale 末个 expert（分块检查的末块）；档表违反建表规则时建 `MODELS` 行即报 ValueError，每条规则一例：decode 行（每种模式一张、行序（上界递增、decode 行在前）、decode 交换的 32 行上限、整层单 kernel 只给只存 w2h 的层、入口并进只在 DP、任务数、先解码、捕获界）与 stream 行（排序块与 shared 的取值、Down 的做法按模式、H 切只给只存 w2h 的层且 shared 并进（三种破法）、Down_tp 字段与 Down H 列宽只随各自的做法（三例，含 DP H 切缺列宽）、Down H 列宽整除本卡 H / W、XCD 分组只给 H 切、入口字段只在 DP、只发首块与排序并进要直写且 shared 并进、子批只给末行是 AR H 切的表）、prefill 行（Down 的做法：只存 w2h 的层用 H 切、只在 DP 表，其余层用 Down_tp；Down_tp 字段与 H 切的行 tile / 列组只随各自的做法；shared 折叠 / C_s / 本地，H 切只用本地；本地只在 DP、C_s 只给 AR 且 w2 是 16 B 布局；入口字段只在 DP；先量化要本地且直写；H 切要先量化、16 B 布局的 w1 与 E ≤ 512；列组合计本卡 H / W 的 256 列块、2–8 组、末组 1 块）与行序及表尾（prefill 行排在 stream 行之后；不设上界的只能是末行，表不分子批时末行必须不设上界）；形状破了表里 kernel 的前提时同样报错、一次列出，每条前提一例：激活、卡数（全层、Down_tp、DP 的 H 切、整层单 kernel）、H 是 512 与 DP 的 1024 的倍数、路由宽（DP 入口 ≤ 15、两 kernel 的 decode ≤ 16、整层单 kernel = 7）、H 切 I 的 64 尾组、AR H 切的 H / W 是 256 的倍数、prefill H 切的 E ≤ 510 与 x 段字节 | 只建表内形状、只传合法参数；`MODELS` 里只有合法的档表 | test_rejected_arguments（4 卡 38 种、8 卡 39 种）；test_tables_checked（48 种，CPU） | 过 / 过；CPU 过 |
| 借来的权重归借方：另建一个 ds_dp4 层借给 ar 256 层，出借方换一组权重（之后两者不再共用张量）、再 `close`，借方 M2（整层单 kernel）与 M17（stream 档）的输出始终与自建权重的层逐位相同 | 用例的层只设一次权重、从不关；bench 不建借权重的层 | test_borrowed_weights_outlive_lender | 未跑 / 过 |
| 自带 gloo 组的通信器在调用之间关闭：池里不传 `cpu_group` 建的层（4 卡池 MTP AR、8 卡池 Pro AR）跑一批（M7）后 `close`，它是这个通信器的最后一个实例：各卡在这个组上 barrier 后销毁组；再同样建（新的自带组）、跑同一批，输出与路径都与关之前逐位相同，各卡都返回（`close` 不挂） | 用例与 bench 的层建一次、开到池退出（池退出时才关，不核） | test_own_gloo_group_close | 未跑 / 过（4 卡、8 卡池） |
| CUDA graph 捕获、两组输入重放：DS AR 读 w2h 的整层单 kernel M1 / 2 / 4（M1 先解码 w2h，2 / 4 每 WG 一个 / 两个 Gate/Up 任务；落地区、出口槽与奇偶跨调用沿用）、M9 / 10（捕获里 decode 档末批与 stream 档首批；10 起捕获的路径与 eager 不同，按表 `GRAPH_PATH` 核）与 16，stream 档 H 切 M17 / 833（两套落地区与出口收件箱的奇偶跨调用沿用）与分两个子批的 2817；DS DP `M_r` 1 / 3（入口并进，入口旗与调用计数跨调用沿用）、5 / 256（stream H 切块 16 / 32，排序并进入口）、401 / 864（块 64：Gate/Up 推行、按设备上的 epoch 等旗）、2049（prefill H 切：SDMA 包由 kernel 写、敲门铃，侧流上的本地 shared）；sglang ar 实例（借 ds_dp4 层的权重）M2 / 13（落地区按 1024 行开）；MTP DP `M_r` 1；Pro AR 4 个出口（5 例，M5 与 M1 同是混合 decode 出口）、DP 2 例（M_r 353 同）；两种 H 切各用一层捕获它的首个 H 切批次（`max_local_tokens` 2049 先捕获 864 再 2049，256 先捕获 decode 档的 4 再 256）：没在捕获外跑过时各卡在集合操作之前报错，`prepare` 后再捕获，两张图都对；每例重放后再 eager 调一次：路径同基本功能，输出与重放逐位相同（`GRAPH_PATH` 的批除外）；DS AR M10–16 不经 `prepare` 直接捕获与 `reset()` 后重放没有用例 | 都是 eager；H 切的缓冲在第一次 H 切批次才建；DS AR 的档界在捕获里另取 | test_cuda_graph（28） | 过（无 Pro，DS 未复测）/ 过 |
| 晚到 0.5 s 仍对；缺席时超时置错误位、报错，`reset()` 恢复：DS AR 读 w2h 的整层单 kernel M4（Down 等各卡推来的 mid、出口等各卡的片）与 stream 档 H 切 M17（Down H 等各卡写来的 mid 行，置入口错误位；出口等各卡的列，置求和错误位）；DS DP `M_r` 1（Gate/Up 等入口旗，置入口与 decode 位）、5 / 256（stream H 切块 16 / 32：入口排序等路由旗、Down 等段旗、Y 等推送旗）、401（Gate/Up 等推来的行段）、2049（prefill H 切：Gate/Up 按项等 x 的旗、全收集的段旗与推送的旗；都置入口错误位）；Pro 5 个出口；DP 形状晚到的那次之前先调一次同组 AR 层（ds_dp4 两层共用工作区：decode 状态按 ar / dp 各一套，晚到卡的行没到时别卡读到的须是本次的路由；共用一套时 `M_r` 1 必错）；sglang ar 实例的 M17（它的工作区没有 TP 档的缓冲，`reset()` 跳过它们） | 各卡同时启动、不超时；同一工作区上两种层交替调用是跨调用状态，shape 走不到 | test_peer_waits_and_timeouts（13） | 过（无 Pro，DS 未复测）/ 过 |
| mid 量化的精度：bf16 mid 误差 ≤ 按行量化 f32 的 1.05 倍（DS TP4 M4096 的参考）；H 切的 1×128 参考误差不大于按行（DS DP4 `M_r` 2049：相对 L2 1.39% 对 1.55%），shared 关时层的输出离 1×128 参考比离按行参考近 10 倍以上（calc_diff 3.9e-6 对 4.3e-4）；stream 档 H 切（`M_r` 512，shared 开）离 `f32g` 参考比离按行参考近 10 倍以上（2.8e-6 对 4.3e-4）；未覆盖：1×128 的极小 amax、非有限输入（随机输入走不到） | 参考与 kernel 同舍入、同分组，容差看不出，也放得过两种量化 | test_mid_precision_guard、test_hsplit_g128_precision_guard | 过 / 过；H 切：未跑 / 过 |
| DP 的逐位规则（DS、MTP 4 卡，Pro 8 卡）：Pro `M_r` 1 / 4 / 32 / 33 / 128 与 DS `M_r` 1 的输出与 AR 相同（decode 档只到 `M_r` 1，第 6 节；`M_r` > 1 的输入带极端值行：±0、次正规数、±inf、NaN、FP8 平局，输出非有限的行不比；DS、Pro 的 `M_r` 1 是入口并进的版本，DS 是读 w2h 的整层单 kernel 对 AR 的同一 kernel；Pro 33：DP 折叠 shared + reduce_flag 对 AR 折叠 + moesum_lamport，128：DP 块 32 + reduce_flag 对 AR 块 64 + 流式 Down_tp）；MTP 的 prefill（`M_r` 342，shared 折叠）核 home 卡按卡号序相加、只舍入一次；DS `M_r` 401（stream H 切块 64：shared 是第 7 条路由、各卡算本卡列，求和次序与 mid 量化都与 AR 不同）、2049（prefill H 切）与 Pro 353（后两者 shared 只在 home 卡算）的输出与各卡 partial 之和按 FP32 参考判，DS 每次 `set_weights` 都重新交换 w2h | 容差放过别的量化、求和序与不逐位的实现 | test_dp_entry_and_sum_order（3） | 过（无 Pro；DS、MTP 行未复测）/ 过 |
| 未覆盖：`MODELS` 里形状对上、模式不在该行的拒绝（三行都两种模式，没有 shape 走得到）；形状对上、激活不同的拒绝与多种激活的受理（激活表只有 SwiGLU）；建表前提或现有钩子值挡在前面的 kernel 内断言（H 切发包与推送的卡数、H 切 Gate/Up 的 XCD 数 ≤ 8）；stream 档 H 切单独发的确定性排序（DS 的入口总并进排序）；路由越读本身的访存错（只在下一页没映射时出错，用例定不住显存映射；复制路径由垃圾用例 AR M17 走到、逐位核对）；DS 的 DP 层 `max_local_tokens` 33946 一侧（建得出）；真实权重精度、多 stream 并发、各卡 M_r 不同、单次调用 M 过大的 32 位偏移报错、建工作区出错清理、shared Down 过 65536 行分次、逐 kernel 模型；借权重只测 DS 的 ar 借 ag_rs / ar（sglang 的用法，ag_rs 借 ag_rs 与其他模型没有）；分块转换与两实例的显存（1782 MiB）与碎片、没有 `torch.cuda.MemPool` 时退回默认池（判据看不出，只在仓库外实测）；sglang 两实例（ar 256 借 ag_rs 8192）的端到端：ar bs 1–136（9 个点）的 eager 与 graph、ag_rs `M_r` 1–4096（12 个点）各档两轮，120 项检查全过（判据、两次调用逐位（ar 另核各卡逐位）、错误位 0，借来的层对自持层逐位），只在仓库外核过；仓库外另有跨树逐位核对（任务工具）：用例各行、bench 与 graph 各例、各层档界两侧与最大 M（4 卡 250 例、8 卡 72 例），对上一版逐位、ISA 全同 | — | — | — |

## 6. 风险与待定

- 性能余量：DS 慢于两种 w2 都存的旧层（AR M ≥ 1024、DP `M_r` 4–64）与 hybrid-eval（1024 两种口径、4096 bench，第 4 节）；Pro DP 大批慢于 EP → 用户认可。
- 代表性：调参不分设备（DS、Pro 按 MI300X，MTP 按 MI308X）；用例与 bench 只用均匀路由，DS 的 H 切界只按均匀与 Zipf 0.7 定 → 复测或按设备分行。
- 输入边界：x 全为 ±inf 的行在 decode 档出有限值、DP 与 AR 不同 → 定语义。
- 平台依赖：跨卡等待与整层单 kernel 不卡死靠各 XCD 内按 WG 编号派发，失效即超时报错；launcher 靠 FlyDSL 0.5.3 内部实现 → 换卡、升级时复跑超时用例。

## 7. 代码与文档索引

| 层 | 代码 | 职责与入口 |
|---|---|---|
| TP 层 | [mega_moe_tp_gfx942.py](../../mega_moe_tp_gfx942.py)、[plan.py](plan.py) | 建层查模型档案 `MODELS`（每个模型层一行：形状、模式、sglang 部署、7 个钩子、两张档表）；每次调用先校验参数（两种模式同一份），按档表规划本批、按规划的步依次发 kernel（DP 的入口、shared 的侧流链都是其中的步；无 host 同步，可被 CUDA graph 捕获）；docstring 写接口约定与报错清单；plan.py 放档表的数据模型、规划（按批给出 kernel 步）与建表校验（表的规则与 kernel 前提） |
| 权重 | [weights.py](weights.py) | 层把 MegaMoeTP 布局的权重交给它，按 expert 分块反 shuffle、转成私有 A8W4 布局（只转一次；每块 16 MiB 的 fp4 码，临时量在私有分配器池里、转完还给设备（构造峰值只比建完多约 120 MiB，不留缓存碎片），DS 的 w2h 逐块 all-to-all 再转；Pro 的 w1、w2 与 DS 的 w1 转成 16 B 布局，[kernels.md 2.1](kernels.md#21-权重格式与解码)）；DS DP 与 Pro DP8 另把各卡的 shared 切片拼成完整权重（层在 `set_weights` 里 all-gather，[kernels.md 3.6 B](kernels.md#b-本地)）；Pro 的 AR 层（批到得了表里 C_s 行（M ≥ 8192）的）另把 shared w2 按 Down_tp 读的顺序接在 w2 的 scale 之后（[kernels.md 3.6 A](kernels.md#a-折叠)）；DS、Pro 另把 shared 的 FP8 权重（DS 只有 w1）按 routed 解码后的顺序预排一份，给 stream 档并进用（[kernels.md 3.6 C](kernels.md#c-并进-routedstream-档)） |
| kernel | [decode.py](decode.py)、[stream.py](stream.py)、[prefill.py](prefill.py)、[gateup_lm.py](gateup_lm.py)；[down_tp.py](down_tp.py)、[down_lm.py](down_lm.py)；[cross_rank.py](cross_rank.py)、[midag.py](midag.py)、[hsplit.py](hsplit.py)；[common.py](common.py) | 按档分文件：各档的 kernel（带求和的 Down 的计算体也在本档文件里；stream 档 H 切的 Down（DP 版与 AR 版）在 stream.py，[kernels.md 3.5 E2](kernels.md#e2-stream-档的-h-切)、[E3](kernels.md#e3-ar-层-stream-档的-h-切)），H 切的大行 tile Gate/Up；Down_tp 的求和角色与其后的 gather / wait，H 切的大行 tile Down；moesum_lamport、reduce_flag 与 DP 入口，H 切的 x 与 mid 的 SDMA 全收集、推送、行 tile、token 求和与最后一次求和、AR 版的拼列出口（[kernels.md 3.4 D](kernels.md#d-prefill-h-切)、[3.5 E](kernels.md#e-h-切的全收集与推送)）；各档共用的原语、激活表（现只有 SwiGLU）、launcher 工厂与 mid kernel（`row_quant_fp8`、shared 的 mid）；源码只留调用契约与关键不变量，怎么排、为什么、实测见 [kernels.md](kernels.md) |
| 主机侧 | [host.py](host.py)、[sdma.py](sdma.py) | 同组实例共享的 hipIpc 对称工作区（只有 TP 排法的档读的缓冲由 MTP / Pro 的层建层时补建；含 H 切的落地槽（stream 版在细粒度内存）、x 的行表与需求表；它们与 SDMA 队列在第一次用到时集体分配，在 CUDA graph 捕获里报错；读 w2h 的整层单 kernel 的落地区、出口槽与奇偶字在建层时按 ar / dp 各建一套，DP 版另有入口旗与调用计数；DS AR 层 stream 档 H 切的落地区与出口收件箱在建层时建）与 TP 组的通信器；H 切的用户态 SDMA 队列（主机建队列，包由 kernel 写） |

<!-- mf:roadmap -->
- M1 ✅ 已推送 · 维护 · 部署矩阵与模型档案：MODELS 表取代 SUPPORTED 与 TUNE 键… · 1.001× 对基线 · [提交](https://github.com/luocheng25/aiter/commit/b427c6be364567ff14454c269bf6f38dbd48d7ec)
- M2a ✅ 已推送 · 维护 · 删 Qwen3.8 独有路径：层里的分支、整函数级 kernel 与常量（ke… · 0.999× 对 M1 · [提交](https://github.com/luocheng25/aiter/commit/fd1101fec305af3fe2d17fff2177ba0d8056a943)
- M2b ✅ 已推送 · 维护 · 删 A/B 回退开关的非默认分支与走不到的 TUNE 取值（含 Comm.al… · 1.000× 对 M2a · [提交](https://github.com/luocheng25/aiter/commit/701af3c027ac50cfb115bae4ca85d027ec6dff11)
- M2c ✅ 已推送 · 维护 · 删 prefill 持久 Gate/Up 的 QOUT/G128/COUNT/… · 1.001× 对 M2b · [提交](https://github.com/luocheng25/aiter/commit/b0dfd4f60718c1f0ab684579a1b215d5af9485bf)
- M2d ✅ 已推送 · 维护 · 删 kernel 生成器里只给 Qwen3.8 用的编译参数与分支（原子流式 … · 1.000× 对 M2c · [提交](https://github.com/luocheng25/aiter/commit/deb91cb941e39653c46773d01471c1170d608aea)
- M3 ✅ 已推送 · 功能 · DeepSeek-V4.1-Flash 主干默认只建 w2h：删 DS 的 T… · [提交](https://github.com/luocheng25/aiter/commit/e8dad5a3f34d91c75caac94ea3955ba878972a04)
- M2e ✅ 已推送 · 维护 · 删 decode 生成器里只给 Qwen3.8 用的 BLOCKS / PAD… · 1.000× 对 M2d · [提交](https://github.com/luocheng25/aiter/commit/ee8cb2122744c18562c03e579300093d7777a95c)
- M3b ✅ 已推送 · 维护 · 删 DS 才走的 TP 排法 w2 死代码与字段（M3 拆分的第二段，纯删除） · 0.998× 对基线 · [提交](https://github.com/luocheng25/aiter/commit/be4718031fce333a5bb674b59d11b4398e587f68)
- M3c ✅ 已推送 · 维护 · 主机侧修 stream_prep 越读、DS 工作区不再分配 TP 档缓冲（省… · 1.001× 对 M3b · [提交](https://github.com/luocheng25/aiter/commit/1f31995fa759c536010ac54dd018f6e688c77c75)
- M4a ✅ 已推送 · 维护 · planner 骨架与 decode 档：plan.py（档表数据模型、R()… · 0.999× 对 M3c · [提交](https://github.com/luocheng25/aiter/commit/16bed3bb049f15c562d167c85c9c61640d166d0a)
- M4b ✅ 已推送 · 维护 · planner 的 stream 档：Stream 配方与各模型表的 stre… · 0.999× 对 M4a · [提交](https://github.com/luocheng25/aiter/commit/490b40602de9b19632f7736a69791837d9bb1076)
- M4c ✅ 已推送 · 维护 · planner 的 prefill 档（TP Down_tp 与 H 切）：P… · 0.999× 对 M4b（预期 1×） · [提交](https://github.com/luocheng25/aiter/commit/155b1637d626175d524d3c82a6d02a3de89e24b4)
- M5a ✖ 放弃 · 维护 · 参数化 DS 写死项（一）：kernel 前提在建表时一处报清，层里的 DS … · 预期 1×
- M5b ✖ 放弃 · 维护 · 参数化 DS 写死项（二）：SDMA 旗区按卡数 W 计算、激活函数接口化（只… · 预期 1×
- M5 ✅ 已推送 · 维护 · 参数化 DS 写死项：kernel 前提在建表时一处报清、层里的 DS 字面量… · 1.001× 对 M4c（预期 1×） · [提交](https://github.com/luocheng25/aiter/commit/153a458bbb69bbaa076dcc99789368db44687d20)
- M6 ✅ 本提交 · 维护 · 接新模型的步骤（只改文档）：入口文档与 kernels.md 写清“加一个模型… · 1.001× 对 M5（预期 1×）

下一步（本提交的承诺）：写报告

<!-- /mf:roadmap -->
