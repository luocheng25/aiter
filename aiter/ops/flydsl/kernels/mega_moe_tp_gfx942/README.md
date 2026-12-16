# mega_moe_tp_gfx942：gfx942 上的 TP MoE 层

<!-- mf:summary -->
> 由 mf 生成（12-16 08:38）· 目标：在新文件里新写一套 w2h kernel 族（旧 kernel 不动、共享函数只增不改、公开接口不变），先把 DeepSeek-V4-Pro TP8 的 DP（ag_rs）三类 batch——decode（kernel 最少）、中间 batch、prefill（H 切、SDMA 传输、追求 TFLOPS）——改读 w2h 并切到新族；新 kernel 不写死（卡数、H、I 有无 64 尾组、E、topk、激活、CU / XCD 由形状与设备推出），在 DS Flash 形状上与现有 Flash 路径对拍，为之后把 Flash 反向集成到新族铺路；每类 batch 不超过 2 条路径（最多 3），新增路径须快 ≥5%；Pro DP 过 FP32 判据、两次调用逐位，其余形状与基线逐位相同、旧 kernel ISA 不变（1× 相对冻结基线）· 已完成 4 个里程碑（含本提交 M4） · 累计 1.070× · 下一步：写报告

<!-- /mf:summary -->

`MegaMoeTPGfx942` 是 gfx942（MI308X、MI300X）上与 `MegaMoeTP` 同接口的 TP MoE 层：FP8 激活 × MXFP4 routed expert，多数档把跨卡求和融进末个 kernel。

> 读法：README 讲用法、设计概要、性能与测试覆盖，从这里开始读；每个 kernel 怎么做、为什么这样做、实测见 [kernels.md](kernels.md)，术语见它的 [1.2 术语表](kernels.md#12-符号与术语)。

## 1. 是什么与支持范围

各卡持有全部 expert 与中间维的 1/W（本卡 I）；只受理 `MODELS` 的 3 种模型层（建层时查，表外报 ValueError），每种在 AR、DP 下都支持任意批（每卡 ≤ `max_local_tokens`）：

| 模型层（`MODELS` 的名字） | 卡数 W | H | routed E | topk | 每卡 I | shared expert | Down 的权重（3.2） | sglang 部署（方案 C，两个 4 卡实例）：AR 层（decode，注意力按头切） | sglang 部署：DP 层（prefill，注意力按 token 切） | 用例与 bench 测到的批 | DP 层每卡 `max_local_tokens` 上限（超了建层报错） |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash TP4（DS） | 4 | 5120 | 384 | 6 | 576 | 1 个 FP8；Gate/Up 的激活（routed、shared 同）是限幅 10 的 SwiGLU：gate 夹到 ≤ 10、up 夹到 [−10, 10]，再 SiLU(gate)·up（`swiglu_limit`） | 只存 w2h（本卡 H/4 行 × 各卡的 I），各档都读它 | eager M ≤ 256（更大的 AR 批在这个部署里走不到）、CUDA graph M ≤ 136（`max_local_tokens` 256，借 DP 实例的权重） | `M_r` ≤ 4096（`max_local_tokens` 8192） | AR M ≤ 32768（CUDA graph ≤ 2817）、DP `M_r` ≤ 8192；`commands.bench` 有它的 4 个守护例（AR M 1 / 16、DP `M_r` 1 / 16），其余例另跑 | 33946（[H 切](kernels.md#12-符号与术语)按排序行的 Down 输出与[落地槽](kernels.md#12-符号与术语)要在 32 位偏移内） |
| DeepSeek-V4.1-Flash MTP TP4（MTP） | 4 | 5120 | 128 | 3 | 576 | 同上 | [TP 排法](kernels.md#12-符号与术语)（全部 H 行 × 本卡 I） | 未知 | 未知 | 各档用例（AR 到 M 1366、DP 到 `M_r` 342）；bench 例到 M 32768、`M_r` 8192（另跑） | 102300（入口缓冲 < 2³¹ B） |
| DeepSeek-V4-Pro TP8（Pro） | 8（TP4 每卡 routed 权重约 205 GB，192 GB 的卡放不下；TP8 约 105 GB） | 7168 | 384 | 6 | 384 | 同上 | AR 同 MTP；DP 只存 w2h，三档（decode `M_r` 1–2、stream 3–576、prefill 577 起）都由 [w2h 新族](kernels.md#17-w2h-新族)读它，不另存 TP 排法的 w2（每层每卡省 0.55 GiB）、不建只有 TP 排法的档读的工作区（每卡另省 1.6–1.8 GiB 显存，`max_local_tokens` 4096） | 未知 | 未知 | 各档用例（AR 到 M 16384、DP 到 `M_r` 4096，要 8 卡）；`commands.bench` 的 13 例是 DP `M_r` 1–4096 的 2 的幂，AR 例到 M 32768（另跑） | 36792（同 MTP） |

| 模式 | 输入 → 输出 | 逐位相同（确定性） | 只在判据内一致 |
|---|---|---|---|
| AR（`comm_mode="ar"`） | 各卡输入相同的 x（bf16 [M, H]）与路由 → 各卡输出整层 y [M, H] | 各卡的输出（各卡输出同一个 y）；两次调用（全部档） | DS M10–16 的 CUDA graph 重放对 eager（捕获里走 stream 档，3.2） |
| DP（`comm_mode="ag_rs"`，DP attention + TP MoE，DS / MTP 4 卡、Pro 8 卡） | 每卡输入自己的 M_r 个 token → 输出它们的 [M_r, H]；各卡的 M_r 必须相同（不检查），凑数的 padding 行路由全 −1，输出 0，连 shared 一起丢掉 | 两次调用（全部档；各卡输出的是各自的 token，不谈各卡逐位）；同一 token 对 AR 的输出：三种层的 decode 档、MTP 的 stream 档（x 全为 ±inf 的行除外，第 6 节） | 对 AR：DS 与 Pro 的 stream 档、DS 的 prefill 档（mid 的量化与求和次序不同）、MTP / Pro 的 prefill 档 |

- 对冻结基线：Pro DP 的 stream、prefill 档不逐位（mid 按每卡 I 切片的 1×128 组、Down 一次加满整个 K），过同一 FP32 判据；其余各档逐位（第 4 节）。
- 不支持：表外的层（含不再受理的 Qwen3.8-Flash-Next TP2 / TP4）、Silu 以外的激活、fused tail、gfx950 字段、非 bf16 的 x（都在建层或首个集合操作前报错）。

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

- 共用权重：`weights_from=` 读同层同组同卡另一实例的权重（不转换、不复制）：sglang 两实例每层每卡[共 1782 MiB](kernels.md#21-权重格式与解码)，不借 3528 MiB；Pro 的 ar 借不了 ag_rs（缺 TP 排法的 w2）。
- 工作区：每实例一份（同通信器、H、批上限的实例共用）；DS 与 Pro DP 不建只有 TP 排法的档读的缓冲：DS 每卡省 750 MiB（ag_rs 8192）、128 MiB（ar 256），[kernels.md 2.4](kernels.md#24-跨卡同步)。
- `w2h_only`（构造参数，默认 False）：对 DS 与 Pro DP 不起作用（本来只存 w2h）；MTP、Pro AR 传 True 报 ValueError。
- 集体调用：构造、`forward`、`prepare`、`reset`、`close`（DS 与 Pro DP 另有 `set_weights`）各卡同序调；同通信器、H、批上限的实例共享工作区，只在一条 stream 上串行用。
- shared（三种层都有，必传）：另传 FP8 `shared_w1` / `shared_w2` 及其 `_scale`（按行 f32，或 32×32 / 128×128 块 E8M0）；I 补零到 64 的倍数由层做。
- 路由：宽 `[M, topk + 1]`（末列是 shared expert，id 填 E）；重复 id 各算一条，非法 id 不检查（约定见 docstring）。
- CUDA graph：要捕获的批量先在捕获外跑过（`prepare` 或预热，同首次编译）：SDMA x 与 H 切的缓冲在第一次用到的批次才集体分配，没跑过就捕获时各卡在集合操作前抛 RuntimeError。
- 超时与恢复：跨卡 kernel 自旋等别卡，超时（10 s，某批首次 300 s）只置本卡粘滞错误位、不挂住；`check_errors()` 只查本卡（晚到的卡可能不报错），抛错即输出作废，上层跨卡汇总后一起 `reset()`。
- 运行要求：MI308X 或 MI300X（gfx942）× 4（Pro 用 8 张）、FlyDSL 0.5.3；GPU 独占、不设 CU 掩码（不死锁靠 WG 按编号派发，掩码下未验证，[2.4](kernels.md#24-跨卡同步)、[3.2 A](kernels.md#读-w2h-的整层单-kernel)）。

## 3. 设计概要

- 一次调用五步：（DP 先过入口：各卡量化本卡行、汇集到各卡）→ ① 排序、按行量化 x → ② Gate/Up → ③ 行量化 mid → ④ Down → ⑤ 跨卡求和；decode 档无 ①。
- Down 两种切法：MTP 与 Pro AR 按 I 切（每卡算整层 partial，末步求和）；DS 与 Pro DP 各档按 H 切（每卡读 w2h 算本卡 H/W 列的整个 K、只送 token 和，3.2）。
- 按批大小分三档：decode 看 M，stream / prefill 看 R = M·topk/E（每个 expert 平均分到的行数，DP 的 M = W·M_r）：R 越大一份权重被越多行共用，瓶颈从读权重移到 MFMA。
- 分档怎么定：每个模型层每种模式一张[档表](kernels.md#14-分档边界与确定性)（[plan.py](plan.py)）：一行 = 上界 + 配方（decode / stream / prefill 三种），planner 按批取行、给出依次发的 kernel 步，层照步发射。

### 3.1 分档与跨卡求和

| 档（路径） | MTP / Pro 的 M 区间（DP 为 M_r；界按实测或规则定，依据见 [kernels.md 1.4](kernels.md#14-分档边界与确定性)，换形状要重测） | 本卡怎么算 | 跨卡怎么求和（输出 bf16 舍入次数） | 一个数字 |
|---|---|---|---|---|
| decode（#1、#2） | MTP 1–6、Pro 1–22；DP：MTP 1（Pro 1–2 走下表的 H 切） | 不排序（路由太少，排序块几乎全是填充）：Gate/Up 每个 WG 管一条路由的 16 个通道、核内量化 x（DP 用入口量化好的），Down 每个 WG 管一个 token 的一段 H、自己量化 mid；shared 作末槽列并进这两个 kernel（混合） | decode 交换（1 次） | 不排序：M1 快 2.6–5.8 倍（单卡测量） |
| stream（#3–#6） | MTP 7–1365、Pro 23–3584；DP：MTP 2–341（Pro 3–576 走下表的 H 切）（上限按 R：MTP 32，Pro 56） | 路由排成 16 / 32 / 64 行的排序块，权重直读寄存器、只读一遍；Down 每条路由写一行 routes；shared：Pro M ≤ 256、≥ 833 作 expert E 的块并进 Gate/Up 与 Down，其余（MTP、Pro 257–832）折成一条路由、在[侧流](kernels.md#12-符号与术语)上算（[kernels.md 3.6](kernels.md#36-shared-expert)） | 按输出字节：一趟往返、reduce_flag 或流式 Down_tp（下表；3 次：路由行、本卡 partial、跨卡和） | 比 prefill 快：DS 形状 R24 是 prefill 的 0.97× |
| prefill（#7、#8） | MTP ≥ 1366、Pro ≥ 3585；DP：MTP ≥ 342（Pro ≥ 577 走下表的 H 切） | 64 行排序块，激活过 LDS 双缓冲；Gate/Up 写 bf16 mid；路由多时换持久化版（每 CU 一个常驻 WG、两组 wave 一组算一组搬，MFMA 不断流）；shared 折成一条路由 | prefill Down_tp（3 次） | mid 写 bf16：行量化是写 f32 mid 时的 0.66–0.80× |

| H 切的档（路径；DS 只存 w2h、各档按 H 切；Pro DP 三档由 [w2h 新族](kernels.md#17-w2h-新族)按 H 切） | M 区间（AR：M；DP：M_r） | 本卡怎么算 | 跨卡怎么求和（输出 bf16 舍入次数） | 档界的依据（换形状要重测，[kernels.md 1.4](kernels.md#14-分档边界与确定性)） | 瓶颈 · 离峰值（占峰值 5.3 TB/s、2614.9 TFLOPS / 占本机可达 4.55 TB/s、1135 TFLOPS） |
|---|---|---|---|---|---|
| decode（#1 AR、#2 DP） | DS：AR 1–16（CUDA graph 捕获里 1–9）、DP 1–4；Pro DP 1–2 | 整层一个 kernel：Gate/Up 任务把本卡 I 切片的 f32 mid 推给 W 张卡；编号在后的 Down WG 先发 w2h 的读、再等各卡的 mid，算本卡 H/W 列 × K 的一片（每 WG：DS 32 列，Pro 64 列）；shared 作末槽列并进（[kernels.md 3.2 A](kernels.md#读-w2h-的整层单-kernel)）；DP 另把入口并进：编号最小的 W 个任务先推本卡行、发旗，各任务等自己 token 那行的旗 | 各片 partial 送 W 张卡（DP 只送 token 的 [home 卡](kernels.md#12-符号与术语)；8 卡时出口一组 lane 管两张卡），各卡按片序（= 卡号序）f32 加齐、拼列（1 次） | AR：eager 16 沿用 TP 排法的界（stream 档 kernel 多，背靠背时受主机下发限；没在 w2h 上重调；背靠背 = 连续调用、不冲缓存不空等，bench = 官方 bench 协议，每次先冲缓存、空等、对齐各卡，[kernels.md 1.5](kernels.md#15-功耗墙与两种口径)）；捕获里 9：M10–12 走 stream 档快 2–13%，M9 冷缓存慢 3%；DS DP 与 AR 同一条规则（M = 4·`M_r` ≤ 16）；Pro DP 2：`M_r` 3 / 4 走新族 decode 比走它的 stream 档慢 13% / 21%（同窗） | 读权重的延迟与指令数、kernel 与 WG 的固定开销：AR M8 2.64 TB/s（49.8% / 58%），DP `M_r` 2 2.50 TB/s（47.1% / 55%）；Pro DP `M_r` 2 2.62 TB/s（49.3% / 57%） |
| AR stream（#3） | 17 起（捕获里 10 起）；过 2816 均分成[子批](kernels.md#12-符号与术语)，每个子批一次 | 排序 → Gate/Up 收尾按行量化 mid（与 `row_quant_fp8` 逐位相同），CU 远端写进 4 张卡的[落地区](kernels.md#12-符号与术语) → Down 读 w2h 算本卡 H/4 列的整个 K（块 16 / 32 / 64，[kernels.md 3.5 E3](kernels.md#e3-ar-层-stream-档的-h-切)） | 出口按槽号序 f32 加每个 token 的 7 条路由、推给各卡、拼列（2 次：路由行、token 和） | 段长 2816：stream 档上限 R44；块界 R 1 / 13（M64 / 832） | 读一遍权重的带宽：M128 3.73 TB/s（70.4% / 82%）；分子批的 M ≥ 4096 慢于两种 w2 都存的做法（3.2） |
| DP stream（#5） | DS 5–1120；Pro 3–576 | 入口直写各卡（64 个 WG）、并进确定性排序（各卡排序行号相同）；块 64 起入口只发每行首 1 KiB，其余由 Gate/Up 边算边推 → Gate/Up 收尾把 mid 按每卡 I 切片的 1×128 组量化，SDMA 边算边全收集（Pro 的发包由 Gate/Up 里的一个 WG 写，4 个 wave 轮流管 7 条队列；Pro 块 64 的 Gate/Up 每 WG 算一个 1×128 组（8 个 wave），量化要的行最大值在 WG 内合并、不跨 WG 同步，`M_r` 256 / 512 快约 3%）→ Down 读 w2h 算本卡 H/W 列的整个 K（Pro 每 WG 128 列，[kernels.md 3.5 E2](kernels.md#e2-stream-档的-h-切)） | 对端 token 的路由和由 SDMA 推给 home 卡，home 写本卡列 + 推来的列（2 次） | DS 1120（R70）：对 prefill H 切，均匀与 Zipf 0.7 两种路由下最坏多花相近处（交叉点约 1056 / 1250）；块界 R 1 / 25（16 / 400）。Pro 576：同窗交叉点（512 走新族 prefill 慢约 10%，640 / 704 走 stream 比新族 prefill 慢约 5 / 9%）；块界 32 / R25（200） | 读一遍权重的带宽与功耗墙：DS `M_r` 32 3.57 TB/s（67.4% / 78%），512 2.20 TB/s（41.5% / 48%）；Pro `M_r` 32 3.51 TB/s（66.3% / 77%） |
| DP prefill（#8） | DS ≥ 1121；Pro ≥ 577 | 主流先量化本卡行，x 由 SDMA 按 token 最小 routed expert 号的顺序全收集；大行 tile Gate/Up 每项只等它要的 x 行，收尾按 1×128 组量化 mid、SDMA 全收集；Down 用 128 / 256 行大 tile（DS 4097 起 256，Pro 1153 起 256）分 2 个[列组](kernels.md#12-符号与术语)算（DS：256 列块 4 / 1；Pro：256 列块 3 / 128 列块 1，[kernels.md 3.4 D](kernels.md#d-prefill-h-切)）；shared 在侧流上只算本卡行 | 每个列组的对端 token 和由 SDMA 推给 home 卡、压在下一组 Down 下（Pro：非末组的路由和与推送在侧流上、与下一组 Down 并行，`M_r` 2048 快约 2%）；最后拼列、加 shared（3 次） | DS：下界见上一行；[行 tile](kernels.md#12-符号与术语) 256 从 4097（4096 换 256 慢 2.2%）。Pro：下界见上一行；行 tile 256 从 1153（1280–2048 快 1.0–1.9%，1024 换 256 慢 3.3%） | MFMA 与功耗墙（时间 ≈ 能量 ÷ 墙功率）：DS `M_r` 8192 699 TFLOPS（26.7% / 62%）；Pro `M_r` 4096 656 TFLOPS（25.1% / 58%） |

| ⑤ 跨卡交换的做法（三种层） | 怎么做（传什么、CU 远端写或 SDMA、用什么旗） | 何时用、为什么这样传 | AR（M） | DP（`M_r`） |
|---|---|---|---|---|
| decode 交换（MTP / Pro AR：`a8w4_down_decode_mixed_{ar,rs}`；DS 与 Pro DP 在整层单 kernel 内：`a8w4_decode_fused_h_{ar,ag_rs}`、`a8w4_w2h_decode_ag_rs`） | MTP / Pro AR：融进 decode Down 的末步：各卡交换未舍入的 f32 partial（CU 远端写、数据即旗；DP 只送 home 卡），各自按卡号序相加（8 卡时一个 lane 管两张源卡）。DS 与 Pro DP：Gate/Up 任务把 f32 mid 写进 W 张卡的落地区，Down 把每片 partial 写进 W 张卡的出口槽（DP 只写 home；8 卡时一组 lane 管两张卡），各卡按片序（= 卡号序）加齐、拼列；CU 远端写、数据即旗 | MTP / Pro AR 的 decode 档；DS 与 Pro DP 的 decode 档：交换在同一次 launch 里，Down 的权重读压在它下面 | MTP 1–6、Pro 1–22、DS 1–16 | MTP 1、Pro 1–2、DS 1–4 |
| 一趟往返（`a8w4_moesum_{ar,rs}_lamport`） | `moesum_lamport` 一个 kernel 按 token 加 routes、再跨卡求和（DP 只写 home 卡，即 token 所在的卡），是 all-reduce 的 0.97–0.99×；CU 远端写、数据即旗 | MTP / Pro：输出 M·H·2 < 1 MiB；带 shared 的 AR 另用到 M1024（Pro M832） | MTP 7–1024、Pro 23–832 | MTP 2–25 |
| reduce_flag（`a8w4_moesum_rs_flag`） | Down 之后一个 kernel：先按 token 加 routes，再把各卡 partial 送到 token 的 home 卡相加、只写 home 卡；CU 远端写、epoch 旗 | MTP 过了门槛但行少、Down_tp 摊不开：DP 的 stream 档（每卡只有 M_r 行） | — | MTP 26–341 |
| 流式 Down_tp（`a8w4_down_stream_bmB_ar` → `a8w4_down_ar_gather`） | Down 沿 H 等宽分列块（MTP 5 个、Pro 7 个），同 grid 的求和 WG 把上一列块的跨卡和藏在下一列块的计算下（CU 远端写、epoch 旗）；后接 `down_ar_gather`，把别卡 owner 加好的行从 landing（各卡上收 owner 广播结果的对称缓冲）拷进 out | MTP / Pro 其余过了门槛的 AR stream 档 | MTP 1025–1365、Pro 833–3584 | — |
| prefill Down_tp（`a8w4_down_prefill_bm64_{ar,rs}`，Pro AR M ≥ 8192 为 `_ar_sc` → `a8w4_down_ar_gather` / `a8w4_down_rs_wait`） | 同上，列块：MTP 前宽后窄（AR 5 个、DP 4 个），Pro AR 14 个等宽；DP 由 home 卡求和，末个 kernel 只等不拷；Pro AR M ≥ 8192 每列块在 routed 之后再算 shared Down，省掉单独的 shared Down GEMM（M8192 / 16384 / 32768 整层 0.988 / 0.967 / 0.937×，M4096 不快、不开）；Down 后单独求和时通信占 12–21%（DS 形状），这样 M ≥ 4096 藏住其中 28–61% | MTP / Pro AR 的 prefill 档 | MTP ≥ 1366、Pro ≥ 3585 | MTP ≥ 342 |
| H 切的出口：DS AR mid 全收集与拼列（`…_q_h_ar` → `a8w4_hsplit_cat_lamport`）；DP SDMA 全收集与推送（DS：`a8w4_xag_send`、`a8w4_midag_send*`、`a8w4_hsplit_push*`；Pro 的新族：`a8w4_w2h_xsend`、`a8w4_w2h_send`（stream 档并进 Gate/Up）、`a8w4_w2h_push*`，每卡 7 条 SDMA 队列） | AR：Gate/Up 收尾把按行量化的 FP8 mid 按路由行写进 4 张卡的落地区；出口把本卡列的 token 和写进 3 张卡的收件箱，各卡拼列；CU 远端写、数据即旗。DP：mid（prefill 档另有 x）按[段](kernels.md#12-符号与术语)由 SDMA 拷到各卡、写段旗（x 旗记已到行数）；mid 的发包 kernel 在 Gate/Up 之前发（Pro 的 stream 档由 Gate/Up 的一个 WG 写包），每段的包先 POLL 段计数（Gate/Up 写完自己那份就给所在段加一），到数才拷（[kernels.md 2.4](kernels.md#24-跨卡同步)）；对端 token 在本卡列的和由 SDMA 推给 home 卡（推送旗），home 拼列；stream 档的入口仍由 CU 直写 x 与路由（epoch 旗；401 起其余[行段](kernels.md#12-符号与术语)由 Gate/Up 推） | AR stream 档：不发旗、不计段；SDMA 版要多一个发包 kernel（关键路径上 5.5–8.3 µs），慢 0–9%（[kernels.md 3.5 E3](kernels.md#e3-ar-层-stream-档的-h-切)）。DP stream / prefill 档：SDMA 不占 CU、比 CU 远端写省能量，代价是多发包 kernel（3.2） | DS 17 起 | DS 5–1120、≥ 1121；Pro 3–576、≥ 577 |

<details><summary>8 条路径（#1–#8）：各形状、各 M 依次调哪些 kernel</summary>

| # | 形状与模式 | M 区间（DP 为 M_r） | kernel 序列（省略前缀 `a8w4_`；bmB 的 B：R ≤ 12 取 16、≤ 28 取 32、否则 64；DS 的两个界 AR 1 / 13、DP 1 / 25，Pro AR 0.75 / 13、DP `M_r` 32 / R25。名字的后缀：`_sh` 并进 shared（decode 叫 `_mixed`），`_q` Gate/Up 收尾量化 mid，`_h` 按 H 切，`_g128` 按 1×128 组的 scale（Gate/Up 出、Down 合并），`_ar` / `_rs` 结果给各卡 / 只给 home 卡，`_ag` 把 x 行的汇集并进来，`_det` 确定性排序（入口名后的 `_sort_det` 是并进入口；单独发时两次 launch，先 `_det_count` 计数），`_head` 入口只发每行首 1 KiB，`_pq` 本卡行已由主流量化，`_cs` 按紧凑行（只放有效行），`lm128` / `lm256` 大行 tile 的行数，`_cXY` 从列块 X 起 Y 块，`w2h_` / `_w2h` w2h 新族的 kernel（`_bnN` 列块 N 列），`_wt` 乘路由权重，`_c0` / `_c1024` 列组的起始列，`_g1` 第 2 个列组的推送，`_s` stream 档版，`_sc` shared Down 并进 Down_tp，`bn128_tk128` 每块 128 列、K 每步 128，`_lamport` / `_flag` 数据即旗 / epoch 旗；`stream_prep` 排序并按行量化 x（DP 的 x 已由入口量化，只排序的叫 `stream_sort`）；`xag_order` 按 token 最小 routed expert 号给本卡行定序，SDMA 按这个序发 x；`quant_ag_pq_head` 是 DS prefill 的入口：x 已由 SDMA 发，它只推 scale 与路由；`lm_tiles` 是切行 tile 的单 WG kernel（把同 expert 相邻的排序块并成 down_lm 的行 tile）；`shared_*_gemm_*` 是 aiter 的 FlyDSL preshuffle FP8 GEMM（不在本目录），`shared_*_mid` 是本目录的 kernel；`shared_*_fork`、`shared_local_after`、`shared_join` 是侧流的分叉、放行、汇合点，`shared_mixed`、末尾不带前缀的 `hsplit_y` 是标记，都不是 kernel） | shared（折叠 = `shared_fold_gemm_gateup` → `shared_fold_mid` → `shared_fold_gemm_down`）/ 备注 |
|---|---|---|---|---|
| 1 | DS / MTP / Pro AR | DS 1–16（CUDA graph 捕获里 1–9）；MTP 1–6；Pro 1–22 | MTP / Pro：`gateup_decode` → `down_decode_mixed_ar`；DS：`decode_fused_h_ar`（读 w2h 的整层单 kernel） | shared 在这些 kernel 里（混合，标签末尾记 `shared_mixed`） |
| 2 | DS / MTP / Pro DP | DS 1–4；MTP 1；Pro 1–2 | MTP：`quant_ag` → `gateup_decode` → `down_decode_mixed_rs`；DS：`decode_fused_h_ag_rs`；Pro：`w2h_decode_ag_rs`（w2h 新族的整层单 kernel） | 同 #1；`decode_fused_h_ag_rs` 与 `w2h_decode_ag_rs` 把入口并进（先推本卡行、再等 token 所属卡的旗） |
| 3 | DS / MTP / Pro AR | DS 17 起（CUDA graph 捕获里 10 起）；MTP 7–1024；Pro 23–832 | MTP / Pro：`stream_prep` → `gateup_stream_bmB` → `row_quant_fp8` → `down_stream_bmB` → `moesum_ar_lamport`；DS：`stream_prep` → `gateup_stream_bmB_sh_q_h_ar` → `down_stream_h_bmB_sh_ar` → `hsplit_cat_lamport`，过 2816 分子批、每个子批一串 | Pro M ≤ 256 的 shared 并进 routed（`gateup_stream_bmB_sh`、`down_stream_bmB_sh`，没有侧流）；Pro 257–832 与 MTP 折叠在侧流，求和前汇合；DS 的 shared 并进 routed，mid 在 Gate/Up 收尾按行量化（`_q`）、写进各卡落地区（`_h_ar`），M > 256 的 routed 块 4 块一组落同一 XCD |
| 4 | MTP DP | 2–25 | `quant_ag` → `stream_sort` → `gateup_stream_bmB` → `row_quant_fp8` → `down_stream_bmB` → `moesum_rs_lamport` | shared 同 #3 的 MTP：折叠在侧流，求和前汇合 |
| 5 | DS / MTP / Pro DP | DS 5–1120；MTP 26–341；Pro 3–576 | MTP：`quant_ag` → `stream_sort` → `gateup_stream_bmB` → `row_quant_fp8` → `down_stream_bmB` → `moesum_rs_flag`；DS 5–400：`quant_ag_sort_det` → `midag_send_bmB_cs` → `gateup_stream_bmB_sh_q_h` → `down_stream_h_bmB_sh_g128` → `route_sum_h_s` → `hsplit_push` → `hsplit_y_s`（B 16 / 32）；DS 401–1120：`quant_ag_head_sort_det` → `midag_send_bm64_cs` → `gateup_stream_bm64_sh_ag_q_h` → `down_stream_h_bm64_sh_g128` → 同上三个；Pro（w2h 新族；B：`M_r` ≤ 32 取 16、≤ 200 取 32）3–200：`w2h_quant_ag_sort_det` → `w2h_gateup_bmB_sh_q` → `down_stream_h_w2h_bmB_sh_g128` → `route_sum_h_s` → `w2h_push` → `hsplit_y_s`；Pro 201–576：`w2h_quant_ag_head_sort_det` → `w2h_gateup_bm64_sh_ag_q` → `down_stream_h_w2h_bm64_sh_g128` → 同上三个 | MTP 的 shared 同 #3；DS 的 shared 是第 7 条路由（对端 token 的随路由在 `route_sum_h_s` 里加、推给 home，本卡 token 的在 `hsplit_y_s` 里加），排序并进入口（`_sort_det`），401 起入口只发每行首 1 KiB 与 scale、路由，其余行段由 Gate/Up 边算边推（`_ag`），mid 在 Gate/Up 收尾按 1×128 组量化（`_q_h`，不发 `row_quant_fp8`），`M_r` ≥ 65 的 routed 块 4 块一组发到同一 XCD（标签不变）；Pro 同 DS 的做法，但 `mid` 的发包由 Gate/Up 里的一个 WG 写（没有单独的发包 kernel），33 起 routed 块按 XCD 分组，201 起入口只发首块 |
| 6 | MTP / Pro AR | MTP 1025–1365；Pro 833–3584 | `stream_prep` → `gateup_stream_bmB` → `row_quant_fp8` → `down_stream_bmB_ar` → `down_ar_gather` | Pro 的 shared 并进 routed（`gateup_stream_bmB_sh`、`down_stream_bmB_ar_sh`）；MTP 折叠在侧流，Down_tp 前汇合 |
| 7 | MTP / Pro AR | MTP ≥ 1366；Pro ≥ 3585 | `stream_prep` → `gateup_prefill_bm64_bn128_tk128` → `row_quant_fp8` → `down_prefill_bm64_ar[_sc]` → `down_ar_gather` | 路由数 M·topk ≥ 98304（Pro M ≥ 16384）时 Gate/Up 换持久化版，标签相同，MTP 不用；shared 折叠在主流，排在 `stream_prep` 后；Pro M ≥ 8192 的折叠不发 `shared_fold_gemm_down`，shared Down 并进 Down（`_sc`） |
| 8 | DS / MTP / Pro DP | DS ≥ 1121；MTP ≥ 342；Pro ≥ 577 | MTP：`quant_ag` → `stream_sort` → `gateup_prefill_bm64_bn128_tk128` → `row_quant_fp8` → `down_prefill_bm64_rs` → `down_rs_wait`；DS 走 H 切（`last_path` 按发出顺序记，主流与侧流交错；下面分开写），主流：`row_quant_fp8` → `xag_order` → `xag_send` → `quant_ag_pq_head` → `stream_sort_det_count` → `stream_sort_det` → `midag_send` → `gateup_lm128_g128` → `lm_tiles` → `down_lm128_h_c04` → `route_sum_h_wt_rs_c0` → `hsplit_push` → `down_lm128_h_c41` → `route_sum_h_wt_rs_c1024` → `hsplit_push_g1` → `shared_join` → `hsplit_y`（M_r ≥ 4097 为 `down_lm256_*`；`last_path` 末尾再记一个不带前缀的 `hsplit_y` 标记，不是 kernel），侧流（`quant_ag_pq_head` 之后发）`shared_local_fork` → `shared_local_gemm_gateup` → `shared_local_mid`，`lm_tiles` 之后再发 `shared_local_after` → `shared_local_gemm_down`；Pro 同 DS 的 H 切，换成 w2h 新族的 kernel：`xag_send` → `w2h_xsend`、`midag_send` → `w2h_send`、`gateup_lm128_g128` → `w2h_gateup_lm128_g128`，Down 与推送为 `down_lm128_w2h_bn256_c03` → `route_sum_h_wt_rs_c0` → `w2h_push` → `down_lm128_w2h_bn128_c61` → `route_sum_h_wt_rs_c768` → `w2h_push_g1`（`M_r` ≥ 1153 为 `down_lm256_w2h_*`；`route_sum_h_wt_rs_c0` → `w2h_push` 发在侧流上，`last_path` 照发出顺序记） | MTP 的 shared 折叠在主流，排在 `stream_sort` 后；DS 与 Pro 的 shared 每卡只算本卡 M_r 行、在侧流上与入口并行（标签 `shared_local_*`），本卡行由主流先量化；Pro 的侧流在 shared Down GEMM 之后再跑非末组的路由和与推送（等该组 Down 的事件），末组的路由和之前主流等侧流（推送共用一组 SDMA 队列，一次只能一个提交者）；DS 的 x 行按 token 最小 routed expert 号的顺序由 SDMA 发，大行 tile Gate/Up 每项只等它要的行（要 16 B 布局的 w1 与 E ≤ 512），本卡行由主流先量化 |

</details>

### 3.2 为什么这样设计

| 决策 | 备选 | 为什么 | 代价 |
|---|---|---|---|
| 建层查模型档案 `MODELS`：每个模型层一行（名字、形状、模式、sglang 部署的批、两种模式的档表、7 个钩子：权重布局 3 个（只存 w2h、w1 / w2 的 16 B 布局）、XCD 数、decode 权重读的缓存策略、stream Gate/Up 每 EU 的 wave 数、Gate/Up 的激活），层按 cfg 的形状与激活取它那一行；档表的行（decode / stream / prefill 三档）由 planner（纯函数，不看张量与层状态）变成本批依次发的 kernel 步，层按步发射；建表时还查表里用到的 kernel 对形状的前提（卡数、`H` 的倍数、路由宽、`I` 的 64 尾组、`E` ≤ 510 等），不满足的一次列全 | 表外形状走通用回退；调参按（卡数，H，E）拼键另查一张表；分档写成层里逐档的 if 判断 | 表外形状未测未调，删回退省约 560 行代码；一个模型层的受理、部署、档界与调参集中在一行；档界与每档的选项在表里只写一处、建层时校验，CPU 用例逐行核对路径表与表规划的路径、每个表行都有路径表的行走到；kernel 的结构前提大多在 import 时一处报清哪条不满足、不再散在首个用到的批才触发的断言里（例外如 `Down_tp` 的列块字段到规划时才断言，见 3.3） | 接新模型的步骤与前提的出路见 3.3；planner 的调优规则（prefill 的 XCD 分组与持久化 Gate/Up 的门槛按 H ≥ 5120）换形状要重定 |
| 层直接选档、依次发各档 kernel，末步就是带跨卡求和的 kernel（跨卡角色在编译期插进本卡 Down 的计算体）；DS AR 的 decode / stream 分界按是否在 CUDA graph 捕获里取两个（捕获里 decode 到 M9，eager 仍到 16；层只在 M10–16 看 `torch.cuda.is_current_stream_capturing()`，捕获流须是当前流，同 `torch.cuda.graph`） | 保留单卡 op，层经钩子换末步；维护独立的 TP kernel 分支；Down 后统一做一次 all-reduce；graph 与 eager 同一个界（同取 16 或 9） | 计算代码只一套、不分叉；单卡 op 只经层调用：去掉钩子间接层与重复的校验；不统一 all-reduce：小批省 launch 与一次舍入，带 shared 的层顺带做路由求和，大批把通信藏进列块（数字见 3.1 的 ⑤ 表）；按捕获选界：sglang 的 decode（bs 1–136）都在 graph 里，捕获里 DS 的 stream 档 M10–12 比 decode 档快 2–13%（graph 三种口径），M9 冷缓存慢 3%，界取 9；eager 背靠背受主机下发限（stream 档每次调用的 kernel 多），eager 留 16（[kernels.md 1.4](kernels.md#14-分档边界与确定性)） | 各卡要同序、同参数调用；与单卡 op（roofline）分叉、文件不一一对应，那边的改动要按档、按函数手工移植；按捕获选界：同一批（M10–16）graph 重放与 eager 只在判据内一致，AR 捕获的这几批与 DP 的 decode 档也不逐位，用例只按捕获的路径核判据；`prepare` 对这几批两档都跑 |
| 确定性：流式档每条路由写一行 routes，由求和 kernel 按槽号序相加 | Down 用 bf16 原子加进输出 | 各卡、两次调用逐位相同，求和序固定、可核对（AR / DP 的逐位关系靠它） | 每条路由多写、读一行 bf16 partial（求和与跨卡求和在同一个 kernel 里） |
| DS 只存 w2h、各档都按 H 切：每卡算本卡 H/4 列的整个 K，跨卡收齐 mid、只送 token 和（拼列）；decode 档是读 w2h 的整层单 kernel，Down 的权重读藏住 mid 全收集（[kernels.md 3.2 A](kernels.md#读-w2h-的整层单-kernel)）；Pro DP 三档也按 H 切，由新写的 [w2h 新族](kernels.md#17-w2h-新族)执行（decode 档同样是读 w2h 的整层单 kernel）：每个生成器收形状 Spec，卡数、`I` 的尾组、列块宽由它推出；档表全是新族行的模式（Pro DP）只存 w2h，不存 TP 排法的 w2、不建只有 TP 排法的档读的工作区 | 只存 TP 排法的 w2、按 I 切（MTP / Pro 的做法）；两种 w2 都存、按档选（以前的 DS 层）；Pro：在旧族里加 8 卡与无尾组的分支 | sglang 的 ar、ag_rs 两实例共用一份 w2h（`weights_from`）：每层每卡 1782 MiB，比两种都存省 596 MiB（sglang 实测 KV 池 +72%、端到端各组中位差 ≤ 0.3%）；大批的 H 切本来就快：Down 的 K 从 576 变 2304，大行 tile 每读一次 W 喂的 MFMA 是 M64 块的 2 / 4 倍，不再写回、读回按路由的整 H partial，功耗墙下省能量（DP `M_r` 8192 是 Down_tp 的 0.931×，[kernels.md 3.5 E](kernels.md#e-h-切的全收集与推送)）；decode 用两个 kernel 的 H 切慢 2–7%；Pro DP 的 Down 的 K 从 384 变 3072、decode 的两个 kernel 并成一个：三档对读 TP 排法的冻结基线的加速见第 4 节；新族另起文件、不动旧 kernel：其余形状逐位、旧 ISA 不变，在 DS 上与旧族逐位（影子用例） | 对两种 w2 都存的做法：AR eager M1024–32768 慢到 0.94–0.60×（每卡收的跨卡字节是 TP 排法的 1.31 倍、没藏进计算；sglang 的 ar 实例只到 M 1024），DP `M_r` 4–64 与 1024 慢 2–6%（stream 档多 3 个 kernel、decode 多一次卡间同步），AR M1 / M16 慢 4%；Gate/Up 只有大行 tile 版（要 16 B 布局的 w1 与 E ≤ 512），x 定序要 E ≤ 510；DP `max_local_tokens` ≤ 33946；Pro 的 ar 实例借不了 ag_rs 实例的权重（各存一份）；Pro DP `M_r` 4–16 略慢于基线（Gate/Up 期间 7 条 SDMA 队列的轮询拖慢读权重，第 6 节） |
| DP 先量化后汇集（`quant_ag`），来源卡按卡号序求和；decode 档入口并进读 w2h 的整层单 kernel（DS、Pro DP8，[kernels.md 3.2 A](kernels.md#a-decode)）；过了 decode 档入口直写消费者布局（Pro DP8 的 prefill 档 16 个 WG；DS 与 Pro DP8 的 stream 档 64 个、并进确定性排序，块 64 起行汇集并进 Gate/Up，[3.2 B](kernels.md#b-stream)）；Pro、DS 的 DP prefill 的 shared 每卡用完整权重只算本卡 M_r 行、在侧流上与入口并行（DS 的 shared Down GEMM 等主流切完行 tile 才发、Y 前汇合）；DS prefill 的 x 行由 SDMA 按 token 最小 routed expert 号的顺序拷到各卡，Gate/Up 每项只等它要的行 | all-gather bf16 再各卡量化；排序单独一次 launch；RCCL reduce-scatter；shared 折叠（按 I 切、串在入口之后）；shared Down GEMM 紧跟中间步；x 由 CU 远端写 | 字节减半、不重复量化：DP 约快 6%；decode 档再省一个 kernel 与拷贝：Pro DP8 M_r 1 / 2 0.922 / 0.956×（在 TP 排法的两 kernel 版上测）；DS 排序并进入口：`M_r` 5–15 bench 0.968–0.981×，行边算边到：`M_r` 512 / 704 0.963–0.965 / 0.961–0.977×；RCCL 逐跳 bf16 相加，不能逐位核对；shared 藏到入口下面：Pro DP8 M_r 1024–4096 0.88–0.93×、DS 1024–8192 0.93–0.95×，Down GEMM 移出 Gate/Up 与 Down 之间整次 −2.1–2.8%（[kernels.md 3.6 B](kernels.md#b-本地)）；SDMA 不占 CU、每 GB 比 CU 远端写省约 0.1 J：DS `M_r` 2048–8192 bench 0.936–0.959× | 入口缓冲 W·`max_local_tokens`·(H + 128) B 要 < 2³¹：每卡至多 MTP 102300、Pro 36792，超了建层报错；每卡每层多存完整 shared 权重（Pro 63 MiB、DS 33.8 MiB）、`set_weights` 成集体调用；SDMA 多 2 次 launch（主机下发约 +60–80 µs） |

### 3.3 接新模型

- 加一个模型层 = `MODELS` 加一行（形状、模式、sglang 部署的批、7 个钩子）+ AR / DP 两张档表（界写 M 或按 R 写）+ 用例；步骤与三个例子见 [kernels.md 1.6](kernels.md#16-接新模型)。
- 建 `MODELS`（import）时先查表的行序与配方，再查表里 kernel 对形状的前提（卡数、H 的倍数、路由宽、I 的尾组、E 的上限、激活），一次列全；只拒不放：出路是新写 kernel 变体或不开那条路径。
- 建表不查、到规划、设权重或编译时才断言：`Down_tp` 的列块字段；shared 只收一个与 routed 同 H、I 的 FP8；16 B 布局的 w2 要补零后的本卡 I 是 128 的倍数；混合 decode 的 LDS 等。
- 档界与调参没有可移植的成本模型：写成 H、I、R、字节的规则直接套，阈值与写成具体 M 的界都要在新形状上同窗重测（各项见 [kernels.md 1.6](kernels.md#16-接新模型)）。
- H 切两种开法：钩子 `w2h` 一开整层各档都读 w2h、前提最多（4 卡、路由宽 7、I 带 64 尾组）；`w2h_modes` 按模式开新族、前提少（判据见 [kernels.md 1.6](kernels.md#16-接新模型)、[1.7](kernels.md#17-w2h-新族)）。

## 4. 性能与精度

Pro DP 对冻结基线加速（mf 三臂复核，各档几何均值）：decode（`M_r` 1–2）1.040×、stream（3–576）1.053×、prefill（577 起）1.247×；17 例几何 1.070×。

- 加速 = 冻结基线耗时 ÷ 本实现耗时；三臂 = 冻结基线、上一里程碑、本提交在同一组卡上交替跑 bench，逐 case 见下面的生成块。
- 生成块的「对照」列（含对照的 TB/s、TFLOPS）是冻结 bench 自带的 MF_REF，本任务不用，只看「基线 / 当前 / 累计加速 / 增量加速」。

EP 对照（性能目标：本实现 ÷（hybrid-eval + 同一份 shared）每例 ≤ 1.05×）：bench 口径 13 例中 10 例达标，`M_r` 512 / 2048 / 4096 未达（第 6 节）。

| 档 | `M_r` | 本实现 µs（EP 同窗；与 mf 复核的中位差 −3.4…+2.4%） | hybrid-eval µs（它选的路径） | hybrid-eval + shared µs | 比值 |
|---|---|---|---|---|---|
| decode | 1 | 85.6 | 136.2（small_M） | 191.6 | 0.447 |
| decode | 2 | 149.4 | 184.1（small_M） | 241.6 | 0.618 |
| stream | 4 | 231.3 | 269.9（small_M） | 325.2 | 0.711 |
| stream | 8 | 323.7 | 392.9（small_M） | 444.7 | 0.728 |
| stream | 16 | 424.3 | 484.1（small_M） | 535.5 | 0.792 |
| stream | 32 | 481.9 | 530.7（small_M） | 586.7 | 0.821 |
| stream | 64 | 508.2 | 541.0（small_M） | 624.9 | 0.813 |
| stream | 128 | 591.9 | 596.2（small_M） | 687.0 | 0.862 |
| stream | 256 | 760.0 | 723.5（small_M） | 864.0 | 0.880 |
| stream | 512 | 1216.5 | 942.2（main） | 1138.8 | 1.068 ✗ |
| prefill | 1024 | 2017.2 | 1758.9（main） | 1996.6 | 1.010 |
| prefill | 2048 | 3307.6 | 2571.4（hybrid） | 2981.3 | 1.109 ✗ |
| prefill | 4096 | 5914.2 | 4884.5（hybrid） | 5571.7 | 1.061 ✗ |

- hybrid-eval：[tingqli/aiter `tmp/mega-gfx942-hybrid-eval`](https://github.com/tingqli/aiter/commits/tmp/mega-gfx942-hybrid-eval/) `5377daea3a`，EP8 a8w4 over MORI、不含 shared；Pro 形状在内存里补进白名单。
- 测法（仓库外的任务脚本）：8 卡整机、均匀路由，三者同进程逐次交替，按 bench 协议计时（每次冲 512 MiB 缓存、空等、对齐各卡，30 次中位、取最慢卡）。
- hybrid-eval 每例取 main / hybrid / small_M（`M_r` ≤ 512）里过自身 FP32 判据的最快路径（x 每 token 量化）；+ shared：同一条流上再串行跑本实现的本地 shared 链。
- Flash、MTP、Pro AR：输出与冻结基线逐位相同、旧 kernel ISA 不变（verify.sh 四池，第 5 节），性能同基线；bench 的 Flash 守护 4 例 0.997–1.004×。
- 精度（r 为独立 FP32 参考）：输出 o 全有限，calc_diff = 1 − 2Σ(o·r)/Σ(o²+r²) ≤ 1e-3，err_ratio = max|o−r|/max|r| ≤ 4.5%；Pro DP 另核两次调用逐位。

<!-- mf:perf -->
基线来源（mf 记录）：12-15 16:03 冻结于提交 `0937c475ac`，bench 跑 3 次取中位数，GPU0,1,2,3,4,5,6,7，噪声 ±0.35%；bench 命令 `{task_dir}/venv/bin/python op_tests/multigpu_tests/test_mega_moe_tp_gfx942.py --cases pro_dp8_m1 pro_dp8_m2 pro_dp8_m4 pro_dp8_m8 pro_dp8_m16 pro_dp8_m32 pro…`。对照实现与精度参考的来源见本节手写部分。

最近的性能里程碑 M4：相对冻结基线 1.070×，相对 M3 1.004×（mf 复核 V1：同卡 ABBA 4 对，GPU0,1,2,3,4,5,6,7，噪声 ±0.36%）。

<details><summary>逐 case（17 个，mf 生成）</summary>

| case | 基线 | 当前 | 累计加速 | 增量加速 | 对照 µs | 当前/对照 | 基线 TB/s | 当前 TB/s | 对照 TB/s | 基线 TFLOPS | 当前 TFLOPS | 对照 TFLOPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ds_dp4_m1 | 54.49 | 54.67 | 0.997× | 0.991× | 135.82 | 0.403 | 2.20 (41.5%) | 2.19 (41.3%) | 0.88 (16.6%) | 9.09 (0.3%) | 9.06 (0.3%) | 3.65 (0.1%) |
| ds_dp4_m16 | 331.68 | 331.28 | 1.001× | 1.001× | 351.42 | 0.942 | 3.48 (65.7%) | 3.49 (65.8%) | 3.29 (62.0%) | 23.9 (0.9%) | 23.9 (0.9%) | 22.6 (0.9%) |
| ds_layer_tp4_m1 | 20.51 | 20.44 | 1.004× | 1.004× | 30.30 | 0.675 | 1.84 (34.7%) | 1.85 (34.9%) | 1.25 (23.5%) | 6.04 (0.2%) | 6.06 (0.2%) | 4.09 (0.2%) |
| ds_layer_tp4_m16 | 161.79 | 161.8 | 1.000× | 1.000× | 155.99 | 1.037 | 2.56 (48.3%) | 2.56 (48.3%) | 2.65 (50.1%) | 12.2 (0.5%) | 12.2 (0.5%) | 12.7 (0.5%) |
| pro_dp8_m1 | 91 | 85.64 | 1.064× | 1.002× | 135.09 | 0.634 | 2.29 (43.2%) | 2.43 (45.9%) | 1.54 (29.1%) | 10.2 (0.4%) | 10.8 (0.4%) | 6.85 (0.3%) |
| pro_dp8_m2 | 152.56 | 149.86 | 1.017× | 1.001× | 174.30 | 0.859 | 2.57 (48.5%) | 2.62 (49.3%) | 2.25 (42.4%) | 12.1 (0.5%) | 12.3 (0.5%) | 10.6 (0.4%) |
| pro_dp8_m4 | 229.46 | 229.98 | 0.999× | 0.999× | 245.87 | 0.935 | 2.99 (56.5%) | 2.99 (56.3%) | 2.79 (52.7%) | 16.1 (0.6%) | 16.1 (0.6%) | 15.0 (0.6%) |
| pro_dp8_m8 | 314.14 | 322.48 | 0.975× | 0.993× | 339.67 | 0.949 | 3.47 (65.6%) | 3.38 (63.9%) | 3.21 (60.6%) | 23.6 (0.9%) | 22.9 (0.9%) | 21.8 (0.8%) |
| pro_dp8_m16 | 416.4 | 422.84 | 0.985× | 0.995× | 438.27 | 0.964 | 3.59 (67.7%) | 3.53 (66.7%) | 3.41 (64.3%) | 35.5 (1.4%) | 35.0 (1.3%) | 33.8 (1.3%) |
| pro_dp8_m32 | 485.28 | 482.07 | 1.008× | 0.998× | 511.25 | 0.944 | 3.49 (65.8%) | 3.51 (66.3%) | 3.31 (62.5%) | 61.0 (2.3%) | 61.4 (2.3%) | 57.9 (2.2%) |
| pro_dp8_m64 | 541.54 | 506.8 | 1.069× | 1.000× | 582.63 | 0.870 | 3.17 (59.9%) | 3.39 (64.0%) | 2.95 (55.6%) | 109 (4.2%) | 117 (4.5%) | 102 (3.9%) |
| pro_dp8_m128 | 645.45 | 586.9 | 1.100× | 1.001× | 711.74 | 0.827 | 2.66 (50.3%) | 2.93 (55.3%) | 2.42 (45.6%) | 183 (7.0%) | 202 (7.7%) | 166 (6.4%) |
| pro_dp8_m256 | 929.79 | 765.05 | 1.215× | 1.029× | 1048.09 | 0.730 | 1.85 (35.0%) | 2.25 (42.5%) | 1.64 (31.0%) | 255 (9.7%) | 309 (11.8%) | 226 (8.6%) |
| pro_dp8_m512 | 1376.47 | 1259.85 | 1.092× | 1.038× | 1770.40 | 0.711 | 1.26 (23.7%) | 1.37 (25.9%) | 0.98 (18.4%) | 344 (13.2%) | 376 (14.4%) | 267 (10.2%) |
| pro_dp8_m1024 | 2351.34 | 2023.48 | 1.159× | 0.999× | 3170.78 | 0.638 | 0.74 (14.0%) | 0.86 (16.3%) | 0.55 (10.4%) | 403 (15.4%) | 468 (17.9%) | 299 (11.4%) |
| pro_dp8_m2048 | 3951.82 | 3231.73 | 1.227× | 1.011× | 5812.28 | 0.554 | 0.45 (8.5%) | 0.55 (10.4%) | 0.31 (5.8%) | 479 (18.3%) | 586 (22.4%) | 326 (12.5%) |
| pro_dp8_m4096 | 7913.25 | 5774.8 | 1.362× | 1.012× | 11350.99 | 0.506 | 0.23 (4.4%) | 0.32 (6.0%) | 0.16 (3.0%) | 479 (18.3%) | 656 (25.1%) | 334 (12.8%) |

TB/s、TFLOPS = bench 给出的每次调用数据量 / 运算量 ÷ 中位耗时，括号内占峰值（带宽 5.3 TB/s、算力 2614.9 TFLOPS）；对照 = a8w4_ptpc（MF_REF，同一 bench 进程、同一协议）

</details>

<!-- /mf:perf -->

## 5. 测试覆盖

| 基本功能：[test_mega_moe_tp_gfx942.py](../../../../../op_tests/multigpu_tests/test_mega_moe_tp_gfx942.py) `-m basic`（`commands.correctness`，56 例，8 卡整机约 3 分钟；4 卡能跑其中 40 例（含只用 CPU 的 3 例），Pro 的 16 例要 8 卡）：每种 last_path 各一例（DS 12 种、MTP 12 种、Pro 13 种）、sglang ar 实例的 4 种层各一例、两个空批、工作区垃圾 10 例、档表核对与路径预算 3 例；每例调两次（第二次用 int64 / bf16 的非连续路由视图写进 NaN 预填的 out），核路径、错误位、判据、两次调用逐位（AR 另核各卡逐位）、padding 行为 0、out 原样返回；DS 与 Pro DP 的层另核不持有 TP 排法的 w2（路由与 shared），sglang ar 实例的工作区（只有 DS 的层用）不建只有 TP 档读的缓冲 | 用例 | 结果 |
|---|---|---|
| decode 档 #1、#2：DS 读 w2h 的整层单 kernel（AR M1 是 Down 等 mid 前先解码 w2h 的版本，每 WG 一个 Gate/Up 任务；DP 版入口并进）；MTP 的两个 kernel 与 DP 入口（`quant_ag`）；sglang 的 ar 实例（`max_local_tokens` 256：`ds_borrow_tp4` 用 `weights_from` 借 ds_dp4 层，`ds_w2h_borrow_tp4` / `ds_w2h_borrow_dp_tp4` 借传了 `w2h_only=True` 的 AR / DP 层：输出都与 ds_layer_tp4 逐位相同，借来的层只持有出借方的权重张量）；两种整层单 kernel 在分配器空闲块填垃圾后再调同一批（落地区、出口槽与奇偶字是协议状态，同 decode 交换的收件箱，不填） | ds_layer_tp4_m1；ds_dp4_m1；ds_borrow_tp4_m2、ds_w2h_borrow_tp4_m4、ds_w2h_borrow_dp_tp4_m4；mtp_layer_tp4_m6、mtp_dp4_m1；test_workspace_garbage：ds_layer_tp4_m4、ds_dp4_m4 | 过 |
| stream 档 #3–#6：MTP 的 moesum_lamport、reduce_flag、流式 Down_tp，块 16 / 32 / 64，shared 在侧流折叠；DS 的 H 切：AR 版块 16 / 32 / 64（mid 按行 scale 写进各卡落地区、Down H 读 w2h、出口拼列）与过 2816 的子批（2817 两个、8192 三个），DP 版块 16 / 32（入口并进确定性排序）与块 64（入口只发首块、Gate/Up 推行，routed 块按 XCD 4 块一组）；sglang ar 实例的 M1024（自建权重）；垃圾用例 AR M17、DP `M_r` 5 / 401（落地区、收件箱与奇偶是协议状态，不填；再调时路由止于 4 KiB 页界、起点不按 16 B 对齐：AR M17 的排序按 16 B 一块读会跨页，层先复制路由，输出逐位不变） | ds_layer_tp4_m17、m65、m833、m2817、m8192；ds_ar256_tp4_m1024；ds_dp4_m5、m256、m401；mtp_layer_tp4_m7、m513、m1025、m1195；mtp_dp4_m2、m26、m129、m299；test_workspace_garbage：ds_layer_tp4_m17、ds_dp4_m5、m401 | 过 |
| prefill 档 #7、#8：MTP 的 prefill Down_tp（bf16 mid）与 DP 的 shared 折叠；DS DP 的 H 切（x 按 token 最小 expert 号的顺序由 SDMA 全收集，大行 tile Gate/Up 按项等 x、取票、收尾按 1×128 组量化，确定性排序两次 launch，mid 全收集与推送，Down 合并组 scale，2 个列组按整轮分项（余数 0 的整轮随机输入走不到），最后一次 launch 加本卡与推来的和，侧流 shared Down GEMM 在切行 tile 之后发、最后一次 launch 前汇合（路径核先后）；行 tile 128、256 各一例，参考的 mid 也按 1×128 组）；H 切的持久缓冲与分配器空闲块填垃圾后再调同一批，输出逐位不变、无超时；空批不发 kernel | ds_dp4_m1409、m4097；mtp_layer_tp4_m1366；mtp_dp4_m342；test_workspace_garbage：ds_dp4_m1536、m4097；空批 ds_layer_tp4_m0、ds_dp4_m0 | 过 |
| Pro（8 卡）三档各路径：TP8 的 decode 混合、moesum_lamport（块 16 / 32）、流式（块 64）与 prefill Down_tp，stream 档的 shared 并进与折叠都有（折叠段的首行 TP8 M257），Gate/Up 与 Down 都读 16 B 布局；shared 用 128×128 块 scale；TP8 M8192 的 shared Down 在 Down_tp 里算（M 不是 64 的倍数时 shared 任务的末块不满与补齐任务没有用例，只有单卡 kernel 实测）；DP8 三档都走 w2h 新族，层先用另一组权重建好、再 `set_weights`（各卡重新交换 w2 行与 decode 读的 shared w2 行）：decode 档读 w2h 的整层单 kernel（入口并进、Down WG 64 列、8 卡出口一组 lane 管两张卡）；stream 档（3 起）与 prefill 档（577 起）参考的 mid 都按 1×128 组：stream 块 16 / 32（routed 块按 XCD 分组）/ 64（入口只发首块；Gate/Up 每 WG 一个 1×128 组），入口并进确定性排序、Gate/Up 收尾量化、发包并进 Gate/Up（8 卡各 7 条 SDMA 队列）、Down H 每 WG 128 列；prefill 的 x 与 mid 由 SDMA 全收集、Gate/Up 按项等 x、Down 列组 256 × 3 + 128 × 1（行 tile 128 / 256：577 / 1153 起）、推送（非末组的路由和与推送在侧流上），shared 本地化、本卡行由主流先量化；新族的持久缓冲与分配器空闲块填垃圾后再调 2（入口收件箱填 NaN）、201 与 577，输出逐位不变、无超时 | pro_layer_tp8_m1、m23、m49、m257、m833、m3585、m8192；pro_dp8_m1、m3、m33、m201、m577、m1153；test_workspace_garbage：pro_dp8_m2、m201、m577 | 过 |
| 分档（档表）：planner 按各层档表规划路径表每行与 GRAPH 每例（捕获里）：规划出的 kernel 序列与路径表逐字相同（三档都在表里，含 DS AR 过 2816 的子批），bf16 mid 的行恰是 prefill 档；各表每行（本形状的批走得到的）至少被一行路径表或 GRAPH 例规划到（Pro DP 表末两行由 pro_dp8 577 / 1153 走到）；路径预算：每个（模型、模式、档）规划出的结构签名（标签去掉表参数后缀、折叠重复的列组段）≤ 2 种（档按名字的前缀分：新族的 `decode_w2h` 算 decode），Pro AR 的 stream 档既有 3 种除外（CPU，不建层） | test_paths_planned、test_tables_covered、test_path_budget | 过（CPU） |

| 性能：同一文件 `python <文件> --cases <例>`（`commands.bench` 跑 17 例：Pro DP8 `M_r` 1–4096 的 2 的幂 13 例 + Flash 小 M 守护 4 例（`ds_layer_tp4_m1` / `m16`、`ds_dp4_m1` / `m16`）；其余例（Flash 的 eager 与 graph、`ds_w2h_*`、MTP、Pro AR）同法另跑；不带 `--cases` 的默认例表仍列着不再受理的 Qwen 例，跑到第一例 tp2 就报错；每次计时都过判据与逐位检查（graph 例核最后一次重放；判据的 mid 参考：DP 的两种 H 切按 1×128 组，prefill 版 `bf16g`、stream 版 `f32g`（误差 ≤ 0.65%），其余按行；Pro DP 的 stream / prefill 档实测 calc_diff 2.8e-6–4.4e-6 / 3.5e-4、err_ratio 0.49–0.56% / 2.8–3.0%；DS DP prefill H 切的 bench 例（`M_r` 2048 / 4096 / 8192）在 11 组种子（0–9 与 1527905550）下，1×128 组参考的 err_ratio 3.38–4.14%，离 4.5% 至少 0.36 个百分点，按行参考时 3.94–4.53%，一个种子在 4096 超线）；起池时先自检两实现的 shared 侧流都与主流并发，否则退出） | case | 结果 |
|---|---|---|
| 每个形状的全部分档：AR 的 M 取 1…32768、DP 的 M_r 取 1…8192（Pro 到 4096）的 2 的幂，另加档内的点（DS 48、DS 与 Pro 1280、MTP 1152 / 1280、DS DP 12 / 1280（sglang 的补齐点）、MTP DP 320）；DS DP `M_r` 1024（stream 档 H 切块 64 的中段）只有这里的例（核判据与两次调用逐位，不核路径）；DS TP4 另有 CUDA graph 口径 11 例（sglang 的 decode：M 1、2、4、8 是 decode 档，10、12、13、16、32、64、136 是捕获里的 stream 档，10 / 12 在 eager 里仍是 decode 档；没有 128，取 sglang 的上限 136；捕获里的界 9 本身没有例，计时协议见 bench 注释：背靠背重放 120 次）；`ds_w2h_*` 8 例（graph M 1 / 8 / 64 / 136、DP `M_r` 4 / 64 / 1024 / 4096）：层多传 `w2h_only=True`，构造与同 M 的 `ds_*` 例相同 | ds_layer_tp4_m*、mtp_layer_tp4_m*（36）；ds_dp4_m*、mtp_dp4_m*（31）；pro_layer_tp8_m*（17）、pro_dp8_m*（13）；ds_layer_tp4_g*（11）；ds_w2h_tp4_g*、ds_w2h_dp4_m*（8） | Pro DP8 13 例对冻结基线 0.975–1.362×（几何 1.093×），最高 3.53 TB/s（66.7%，`M_r` 16）、656 TFLOPS（25.1%，4096）；Flash 守护 4 例 0.997–1.004×；其余例另跑，代码与基线逐位相同，本任务不比性能；`--kernels`（手动开）另打印每个 kernel 的 TFLOPS、TB/s（新族的整层单 kernel 与入口、发包、推送 kernel 没有模型，记 `?`） |

| 其他覆盖：同一文件 `-m "not basic"`（`commands.verify_extra`，112 例，8 卡整机约 4.7 分钟；4 卡能跑其中 73 例（建表校验 1 例只用 CPU），Pro 的 39 例要 8 卡） | 为什么前两类覆盖不了 | 用例 | 结果 |
|---|---|---|---|
| DS 其余 35 条：读 w2h 的整层单 kernel AR M2 / 3、8 / 9（每 WG 一个 / 两个 Gate/Up 任务的两处交界）、4、10、16（decode 档末行；9 / 10 / 16 eager 都是 decode，graph 用例在 9 / 10 两侧换档），DP `M_r` 2 / 3（两个 / 一个任务）、4；AR stream H 切块 16 / 32 的末行 64 / 832（下一行 65 / 833 在基本功能）、137（Down H 每 wave 管的列由 64 减到 32 的首批），sglang 的 136、512、1024 与 stream 档末行 2816；DP stream H 切块 16 / 32 的两侧 16 / 17、65（routed 块按 XCD 分组的首批）、864、末行 1120；prefill H 切首行 1121、1535 / 1536、2048（sglang 补齐到 256 的倍数）、2049（graph、超时、DP 逐位与 1×128 精度用例用的批）与行 tile 128 的末行 4096；传了 `w2h_only=True` 的层（`ds_w2h_tp4` 6 行、`ds_w2h_dp4` 2 行）另比同形状的层逐位相同，并先用另一组权重建好、再 `set_weights`（各卡重新交换 w2 行与 shared w2 行）；sglang ar 实例借 ds_dp4 层的 M1 / 13 / 17 / 136 / 1024、借传了 `w2h_only=True` 的 AR 层的 M1 / 16（与出借方的调用穿插）；Pro 其余 23 条路径行（TP8 M5、M48（与 M23 同路径）、M1025、M1793（与 M833 同路径）；各档末行 TP8 M22、3584，DP8 `M_r` 2（新族 decode 档末行），档界含端点；shared 并进 / 折叠的交界 TP8 M256 / 832；持久化 Gate/Up：TP8 M16384（带 C_s）；w2h 新族 stream 档：块 16 的 32（末行；shared 权重读在 `M_r` ≤ 16 非临时、之后缓存）、块 32 的 200（末行）、块 64 的 576（末行，577 起 prefill），prefill 档行 tile 128 的末行 1152（1153 起 256）、2049（x 分 4 段）与末批 4096（x 8 段、推送过 4 MiB 分两包））；层的卡数等于池的卡数时用默认组建（4 卡池是 MTP AR，8 卡池换成基本功能里的 Pro AR），MTP AR 层也先用另一组权重建、再 `set_weights`；MTP 的分派交界与 DS DP 的块界 400 / 401 只测上侧（同一条块界规则在 Pro 的 200 / 201 两侧都测），其余两侧都测；冗余（与另一行同路径、同配方，已不是档界，留着不删）：ds_dp4_m1535（同 m1536）、ds_w2h_tp4_m512（同 m832）、pro_dp8_m2049（同 m1153 / m4096，是超时与 1×128 守护用的批）、pro_dp8_m6 / m7 / m10（同 m3；m10 是超时用例的批）、m104 / m105（同 m33）、m352 / m353（同 m201；m353 是 graph 与 DP 逐位用例的批） | 路径同基本功能行；bench 不核路径与区间端点、不比两次调用，也不建借权重的层 | test_basic 的 DS（35）、Pro（23）非 basic 行 | 过 |
| 表外的层（Qwen3.8 TP4、DS 的 E 512 与 TP2；报错列出 `MODELS` 各行的名字、形状、模式与激活）、非法配置、权重、参数在首个集合操作前报错，之后仍算对；128×128 块 scale：行列不是 128 的倍数、与 32×32 块混用、形状两种都不是；DS 的 DP 层建不了 H 切（`max_local_tokens` 33947）、MTP 层与 Pro 的 AR 层（8 卡池）传 `w2h_only=True`；DP 层的入口缓冲超 32 位偏移（DS `max_local_tokens` 102301）；`weights_from`：既不给权重也不借、既给又借、借的不是开着的实例、另一层 / 组（出借方的通信器临时换成只含 0、2 号卡的组：4 卡池没有含 0 号卡的另一 4 卡组）/ 卡，出借方没有本层要读的权重（ag_rs 借 ar；8 卡池另有 Pro：`max_local_tokens` 1024 的 ar 借 ag_rs，最大批恰到 8192 行，缺 shared Down 尾；256 的 ar 借 ag_rs，缺 TP 排法的 w2）；E8M0 码 255 只在 w2 scale 末个 expert（分块检查的末块）；档表违反建表规则时建 `MODELS` 行即报 ValueError，每条规则一例：decode 行（每种模式一张、行序（上界递增、decode 行在前）、decode 交换的 32 行上限、整层单 kernel 只给只存 w2h 的层、入口并进只在 DP、任务数、先解码、捕获界）与 stream 行（排序块与 shared 的取值、Down 的做法按模式、H 切只给只存 w2h 的层且 shared 并进（三种破法）、Down_tp 字段与 Down H 列宽只随各自的做法（三例，含 DP H 切缺列宽）、Down H 列宽整除本卡 H / W、XCD 分组只给 H 切、入口字段只在 DP、只发首块与排序并进要直写且 shared 并进、子批只给末行是 AR H 切的表）、prefill 行（Down 的做法：只存 w2h 的层用 H 切、只在 DP 表，其余层用 Down_tp；Down_tp 字段与 H 切的行 tile / 列组只随各自的做法；shared 折叠 / C_s / 本地，H 切只用本地；本地只在 DP、C_s 只给 AR 且 w2 是 16 B 布局；入口字段只在 DP；先量化要本地且直写；H 切要先量化、16 B 布局的 w1 与 E ≤ 512；列组合计本卡 H / W 的 256 列块、2–8 组、末组 1 块）与行序及表尾（prefill 行排在 stream 行之后；不设上界的只能是末行，表不分子批时末行必须不设上界）；形状破了表里 kernel 的前提时同样报错、一次列出，每条前提一例：激活、卡数（全层、Down_tp、DP 的 H 切、整层单 kernel）、H 是 512 与 DP 的 1024 的倍数、路由宽（DP 入口 ≤ 15、两 kernel 的 decode ≤ 16、整层单 kernel = 7）、H 切 I 的 64 尾组、AR H 切的 H / W 是 256 的倍数、prefill H 切的 E ≤ 510 与 x 段字节；w2h 新族：`w2h_modes` 不在本层的模式里、HPrefill / HStream / HDecode 行放在没有 `w2h_modes` 的层、HDecode 行超 32 行（`M_r` 5）、P 不是 2 / 4、列组（只一组；合计超出本卡 H / W）、stream 行的块 48、Down H 每 WG 256 列（不整除 896）、只发首块 7 块（`H` 只有 7 个 1 KiB）、I 1024 时块 64 的落地行超 LDS，新族的前提：I 不是 64 的倍数、E 512、w1 不是 16 B 布局（prefill 与 stream 各一条）、stream 的 I > 1024、2 卡、decode 的推送任务不够（I 64：8 卡要 8 个）与 LDS（I 9216） | 只建表内形状、只传合法参数；`MODELS` 里只有合法的档表 | test_rejected_arguments（4 卡 38 种、8 卡 41 种）；test_tables_checked（68 种，CPU） | 过 |
| 实例的生命周期：借来的权重归借方（另建一个 ds_dp4 层借给 ar 256 层，出借方换一组权重（之后两者不再共用张量）、再 `close`，借方 M2（整层单 kernel）与 M17（stream 档）的输出始终与自建权重的层逐位相同）；自带 gloo 组的通信器在调用之间关闭（池里不传 `cpu_group` 建的层（4 卡池 MTP AR、8 卡池 Pro AR）跑一批（M7）后 `close`，它是这个通信器的最后一个实例：各卡在这个组上 barrier 后销毁组；再同样建（新的自带组）、跑同一批，输出与路径都与关之前逐位相同，各卡都返回（`close` 不挂）） | 用例与 bench 的层建一次、只设一次权重、开到池退出（池退出时才关，不核）；bench 不建借权重的层 | test_borrowed_weights_outlive_lender、test_own_gloo_group_close | 过 |
| CUDA graph 捕获、两组输入重放：DS AR 读 w2h 的整层单 kernel M1 / 2 / 4（M1 先解码 w2h，2 / 4 每 WG 一个 / 两个 Gate/Up 任务；落地区、出口槽与奇偶跨调用沿用）、M9 / 10（捕获里 decode 档末批与 stream 档首批；10 起捕获的路径与 eager 不同，按表 `GRAPH_PATH` 核）与 16，stream 档 H 切 M17 / 833（两套落地区与出口收件箱的奇偶跨调用沿用）与分两个子批的 2817；DS DP `M_r` 1 / 3（入口并进，入口旗与调用计数跨调用沿用）、5 / 256（stream H 切块 16 / 32，排序并进入口）、401 / 864（块 64：Gate/Up 推行、按设备上的 epoch 等旗）、2049（prefill H 切：SDMA 包由 kernel 写、敲门铃，侧流上的本地 shared）；sglang ar 实例（借 ds_dp4 层的权重）M2 / 13（落地区按 1024 行开）；MTP DP `M_r` 1；Pro AR 4 个出口（5 例，M5 与 M1 同是混合 decode 出口）、DP 3 例（都是 w2h 新族：M_r 1 是 decode 档，落地区、出口槽与奇偶建层时建、跨调用沿用；353 / 577 是 stream / prefill 档：8 卡各 7 条 SDMA 队列，包由 kernel 写）；两种 H 切各用一层捕获它的首个 H 切批次（`max_local_tokens` 2049 先捕获 864 再 2049，256 先捕获 decode 档的 4 再 256）：没在捕获外跑过时各卡在集合操作之前报错，`prepare` 后再捕获，两张图都对；每例重放后再 eager 调一次：路径同基本功能，输出与重放逐位相同（`GRAPH_PATH` 的批除外）；DS AR M10–16 不经 `prepare` 直接捕获与 `reset()` 后重放没有用例 | 都是 eager；H 切的缓冲在第一次 H 切批次才建；DS AR 的档界在捕获里另取 | test_cuda_graph（29） | 过 |
| 晚到 0.5 s 仍对；缺席时超时置错误位、报错，`reset()` 恢复：DS AR 读 w2h 的整层单 kernel M4（Down 等各卡推来的 mid、出口等各卡的片）与 stream 档 H 切 M17（Down H 等各卡写来的 mid 行，置入口错误位；出口等各卡的列，置求和错误位）；DS DP `M_r` 1（Gate/Up 等入口旗，置入口与 decode 位）、5 / 256（stream H 切块 16 / 32：入口排序等路由旗、Down 等段旗、Y 等推送旗）、401（Gate/Up 等推来的行段）、2049（prefill H 切：Gate/Up 按项等 x 的旗、全收集的段旗与推送的旗；都置入口错误位）；Pro 3 个出口（TP8 decode、moesum_lamport、`Down_tp`）与 w2h 新族的 decode（DP8 `M_r` 1：Gate/Up 等入口旗、Down 等各卡的 mid、home 等各卡的片；置入口与 decode 位）、stream（DP8 `M_r` 10：入口排序等路由旗、Down 等段旗、Y 等推送旗）与 prefill（2049：Gate/Up 按项等 x 的旗、Down 等段旗、Y 等推送旗）；DP 形状晚到的那次之前先调一次同组 AR 层（ds_dp4 两层共用工作区：decode 状态按 ar / dp 各一套，晚到卡的行没到时别卡读到的须是本次的路由；共用一套时 `M_r` 1 必错）；sglang ar 实例的 M17（它的工作区没有 TP 档的缓冲，`reset()` 跳过它们） | 各卡同时启动、不超时；同一工作区上两种层交替调用是跨调用状态，shape 走不到 | test_peer_waits_and_timeouts（14） | 过 |
| mid 量化的精度：bf16 mid 误差 ≤ 按行量化 f32 的 1.05 倍（DS TP4 M4096 的参考）；H 切的 1×128 参考误差不大于按行（DS DP4 `M_r` 2049：相对 L2 1.39% 对 1.55%），shared 关时层的输出离 1×128 参考比离按行参考近 10 倍以上（calc_diff 3.9e-6 对 4.3e-4）；Pro DP8 `M_r` 2049（w2h 新族，`I` 384 是 3 个整 128 组，行 tile 256）同样核这两条；stream 档 H 切（DS `M_r` 512、Pro 新族 256，shared 开）离 `f32g` 参考比离按行参考近 10 倍以上（DS 2.8e-6 对 4.3e-4）；未覆盖：1×128 的极小 amax、非有限输入（随机输入走不到） | 参考与 kernel 同舍入、同分组，容差看不出，也放得过两种量化 | test_mid_precision_guard、test_hsplit_g128_precision_guard（ds_dp4、pro_dp8） | 过 |
| DP 的逐位规则（DS、MTP 4 卡，Pro 8 卡）：Pro 与 DS `M_r` 1、MTP `M_r` 4 / 32 的输出与 AR 相同（decode 档只到 `M_r` 1，第 6 节；Pro、DS 的 `M_r` 1 是入口并进的读 w2h 的整层单 kernel：DS 对 AR 的同一 kernel，Pro 的新族对 AR 的 TP 排法两个 kernel；MTP 4 / 32 是 TP 排法 stream 档的 moesum_lamport / reduce_flag 对 AR 的 moesum_lamport，输入带极端值行：±0、次正规数、±inf、NaN、FP8 平局，输出非有限的行不比）；MTP 的 prefill（`M_r` 342，shared 折叠）核 home 卡按卡号序相加、只舍入一次；DS `M_r` 401（stream H 切块 64：shared 是第 7 条路由、各卡算本卡列，求和次序与 mid 量化都与 AR 不同）、2049（prefill H 切）与 Pro 353、577（w2h 新族的 stream / prefill 档；DS 2049 与 Pro 577 的 shared 只在 home 卡算）的输出与各卡 partial 之和按 FP32 参考判，DS 与 Pro 的新族每次 `set_weights` 都重新交换 w2 行；w2h 新族在 Flash 的 DP 形状上与现行 Flash 路径逐位（影子：`MODELS` 的 DS 行把 decode、stream 与 prefill 行换成新族的、同一份权重建第二层，w2h 逐字节相同，屏蔽路由的 `M_r` 1 / 2、3 / 4（decode；旧 kernel 每 WG 两个 / 一个 Gate/Up 任务，两层在同一工作区交替调用：入口收件箱、旗与计数共用，落地区与出口槽各一套）、5 / 16（块 16）、17 / 64（块 32）、65 / 256 / 400（XCD 分组）、401 / 1120（块 64、只发首块）、1121 / 1409 / 2048（行 tile 128）与 4097（256）；走到 Pro 走不到的 4 卡、64 尾组（decode：Down WG 32 列、尾组半块；stream 块 64：尾组 WG 的两个 wave 各算一份、只存一份）、发包 WG 每 wave 一条队列与两组同宽的整轮） | 容差放过别的量化、求和序与不逐位的实现 | test_dp_entry_and_sum_order（3）、test_w2h_flash_shadow | 过 |
| 未覆盖：`MODELS` 里形状对上、模式不在该行的拒绝（三行都两种模式，没有 shape 走得到）；形状对上、激活不同的拒绝与多种激活的受理（激活表只有 SwiGLU）；建表前提或现有钩子值挡在前面的 kernel 内断言（H 切发包与推送的卡数、H 切 Gate/Up 的 XCD 数 ≤ 8）；stream 档 H 切单独发的确定性排序（DS 的入口总并进排序）；路由越读本身的访存错（只在下一页没映射时出错，用例定不住显存映射；复制路径由垃圾用例 AR M17 走到、逐位核对）；DS 的 DP 层 `max_local_tokens` 33946 一侧（建得出）；真实权重精度、多 stream 并发、各卡 M_r 不同、单次调用 M 过大的 32 位偏移报错、建工作区出错清理、shared Down 过 65536 行分次、逐 kernel 模型；借权重只测 DS 的 ar 借 ag_rs / ar（sglang 的用法，ag_rs 借 ag_rs 与其他模型没有）；分块转换与两实例的显存（1782 MiB）与碎片、没有 `torch.cuda.MemPool` 时退回默认池（判据看不出，只在仓库外实测）；sglang 两实例（ar 256 借 ag_rs 8192）的端到端：ar bs 1–136（9 个点）的 eager 与 graph、ag_rs `M_r` 1–4096（12 个点）各档两轮，120 项检查全过（判据、两次调用逐位（ar 另核各卡逐位）、错误位 0，借来的层对自持层逐位），只在仓库外核过；仓库外另有跨树逐位核对（任务工具 verify.sh 四池，对冻结基线）：用例各行、bench 与 graph 各例、各层档界两侧与最大 M，4 卡 250 例逐位同，8 卡 72 例中非 Pro DP 的 32 例逐位同、Pro DP 的 40 例按预期改变（decode 档 3 例只改路径名、输出逐位同），四池旧 kernel ISA 0 违规（新增特化都只由 Pro DP 首次编译）；w2h 新族：Pro 上两组同宽的整轮（只在 DS 影子里走到）、SDMA 队列忙时的等待超时（上一次调用的包没做完；缺席用例里各卡的包都做得完）、x 段超 4 MiB 与 `H`/`W` 不是 128 的倍数两条前提（前者要 `H` > 65536，后者先被列组规则挡住）、设备前提（XCD 数，构造时查）、Pro DP 层传 `w2h_only=True` 被受理（要 8 卡集体构造；这个参数对它不起作用）；新族 decode 的路由列数不是 3 的倍数（3 个路由 wave 轮流管，末轮有空槽）、64 列的 Down WG 带尾组、mid 行 amax 越出快除范围时的 IEEE 除法（现有形状与随机输入都走不到；DP 逐位用例的极端行只用于 `M_r` > 1，Pro 的 decode 只核 `M_r` 1） | — | — | — |

## 6. 风险与待定

- 性能余量：Pro DP 对 EP 对照 3 例 > 1.05×（`M_r` 512：Gate/Up 尾轮、Down 每 SIMD 2 个 wave；2048 / 4096：Down 读 W 的 LDS 往返）→ 已接受，后续再调。
- 小批与 DS：Pro DP `M_r` 4–16 比基线慢 0.1–2.5%（SDMA 轮询拖慢读权重，单例 ≤ 5% 内）；DS 慢于两种 w2 都存的做法（3.2）→ 用户认可。
- 代表性：调参不分设备（DS、Pro 按 MI300X，MTP 按 MI308X）；用例与 bench 只用均匀路由，DS 的 H 切界只按均匀与 Zipf 0.7 定 → 复测或按设备分行。
- 输入边界：x 全为 ±inf 的行在 decode 档出有限值、DP 与 AR 不同 → 定语义。
- 平台依赖：跨卡等待与整层单 kernel 不卡死靠各 XCD 内按 WG 编号派发，失效即超时报错；launcher 靠 FlyDSL 0.5.3 内部实现 → 换卡、升级时复跑超时用例。

## 7. 代码与文档索引

| 层 | 代码 | 职责与入口 |
|---|---|---|
| TP 层 | [mega_moe_tp_gfx942.py](../../mega_moe_tp_gfx942.py)、[plan.py](plan.py) | 建层查模型档案 `MODELS`（每个模型层一行：形状、模式、sglang 部署、7 个钩子、两张档表）；每次调用先校验参数（两种模式同一份），按档表规划本批、按规划的步依次发 kernel（DP 的入口、shared 的侧流链都是其中的步；无 host 同步，可被 CUDA graph 捕获；档名以 `_w2h` 结尾的批交给 w2h 新族的执行器 [w2h/exec.py](w2h/exec.py)）；docstring 写接口约定与报错清单；plan.py 放档表的数据模型、规划（按批给出 kernel 步）与建表校验（表的规则与 kernel 前提） |
| 权重 | [weights.py](weights.py) | 层把 MegaMoeTP 布局的权重交给它，按 expert 分块反 shuffle、转成私有 A8W4 布局（只转一次；每块 16 MiB 的 fp4 码，临时量在私有分配器池里、转完还给设备（构造峰值只比建完多约 120 MiB，不留缓存碎片），DS 的 w2h 逐块 all-to-all 再转；Pro 的 w1、w2 与 DS 的 w1 转成 16 B 布局，[kernels.md 2.1](kernels.md#21-权重格式与解码)）；DS DP 与 Pro DP8 另把各卡的 shared 切片拼成完整权重（层在 `set_weights` 里 all-gather，[kernels.md 3.6 B](kernels.md#b-本地)）；Pro 的 AR 层（批到得了表里 C_s 行（M ≥ 8192）的）另把 shared w2 按 Down_tp 读的顺序接在 w2 的 scale 之后（[kernels.md 3.6 A](kernels.md#a-折叠)）；DS、Pro 另把 shared 的 FP8 权重（DS 与 Pro DP 只有 w1）按 routed 解码后的顺序预排一份，给 stream 档并进用（[kernels.md 3.6 C](kernels.md#c-并进-routedstream-档)）；Pro DP 层只把 w2 各卡交换成 w2h（K 序 `w2h_k_order`：无尾组时即自然序），给 w2h 新族读，不转 TP 排法的 w2 |
| kernel | [decode.py](decode.py)、[stream.py](stream.py)、[prefill.py](prefill.py)、[gateup_lm.py](gateup_lm.py)；[down_tp.py](down_tp.py)、[down_lm.py](down_lm.py)；[cross_rank.py](cross_rank.py)、[midag.py](midag.py)、[hsplit.py](hsplit.py)；[common.py](common.py)；w2h 新族 [w2h/](w2h/)：[spec.py](w2h/spec.py)、[decode.py](w2h/decode.py)、[xfer.py](w2h/xfer.py)、[entry.py](w2h/entry.py)、[gateup_s.py](w2h/gateup_s.py)、[down_s.py](w2h/down_s.py)、[gateup_lm.py](w2h/gateup_lm.py)、[down_lm.py](w2h/down_lm.py)、[exec.py](w2h/exec.py) | 按档分文件：各档的 kernel（带求和的 Down 的计算体也在本档文件里；stream 档 H 切的 Down（DP 版与 AR 版）在 stream.py，[kernels.md 3.5 E2](kernels.md#e2-stream-档的-h-切)、[E3](kernels.md#e3-ar-层-stream-档的-h-切)），H 切的大行 tile Gate/Up；Down_tp 的求和角色与其后的 gather / wait，H 切的大行 tile Down；moesum_lamport、reduce_flag 与 DP 入口，H 切的 x 与 mid 的 SDMA 全收集、推送、行 tile、token 求和与最后一次求和、AR 版的拼列出口（[kernels.md 3.4 D](kernels.md#d-prefill-h-切)、[3.5 E](kernels.md#e-h-切的全收集与推送)）；各档共用的原语、激活表（现只有 SwiGLU）、launcher 工厂与 mid kernel（`row_quant_fp8`、shared 的 mid）；w2h 新族（[kernels.md 1.7](kernels.md#17-w2h-新族)）：形状 Spec 与前提、decode 档读 w2h 的整层单 kernel（入口并进）、按卡数通用的 SDMA 发包与推送、stream 档的入口并确定性排序、Gate/Up（内含 `mid` 的发包）与 128 列的 Down H、prefill 档的大行 tile Gate/Up 与 128 / 256 列块的 Down、三档的执行器（prefill 的入口与排序、行 tile、路由和与 Y 复用上面的 kernel）；源码只留调用契约与关键不变量，怎么排、为什么、实测见 [kernels.md](kernels.md) |
| 主机侧 | [host.py](host.py)、[sdma.py](sdma.py) | 同组实例共享的 hipIpc 对称工作区（只有 TP 排法的档读的缓冲由档表里有 TP 排法行的层（MTP、Pro AR）建层时补建；含 H 切的落地槽（stream 版在细粒度内存）、x 的行表与需求表；它们与 SDMA 队列在第一次用到时集体分配，在 CUDA graph 捕获里报错；读 w2h 的整层单 kernel 的落地区、出口槽与奇偶字在建层时按 ar / dp / 新族各建一套，两个 DP 版共用入口旗与调用计数；DS AR 层 stream 档 H 切的落地区与出口收件箱在建层时建）与 TP 组的通信器；H 切的用户态 SDMA 队列（主机建队列，包由 kernel 写） |

<!-- mf:roadmap -->
- M1 ✅ 已推送 · 功能 · 新 w2h kernel 族的基础设施与 prefill：Spec、通用卡数的… · 预期 1× · [提交](https://github.com/luocheng25/aiter/commit/58a5f7274d4329b476fd52ca96dda8c5673de0ad)
- M2 ✅ 已推送 · 功能 · 新族的中间 batch：stream H 切（入口直写 + 确定性排序、SDM… · 预期 1× · [提交](https://github.com/luocheng25/aiter/commit/e31eb68d5d3e6d0d96b8e5c11059ac5f36d98d2b)
- M3 ✅ 已推送 · 功能 · 新族的 decode：读 w2h 的整层单 kernel（DP 入口并进、8 … · 预期 1× · [提交](https://github.com/luocheng25/aiter/commit/23380098f7ceb61a9f9955f419bd50c2956e2851)
- M4 ✅ 本提交 · 维护 · 新族调参与收尾：Pro DP 各档界、BM、列组、down_h 与 prefi… · 1.004× 对 M3（预期 1.02×）

下一步（本提交的承诺）：写报告

<!-- /mf:roadmap -->
