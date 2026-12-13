# mega_moe_tp_gfx942：gfx942 上的 TP MoE 层

<!-- mf:summary -->
> 由 mf 生成（12-13 18:46）· 目标：DeepSeek-V4.1-Flash 4 卡（TP4 MoE）第三阶段（用户 12-13）：按 sglang deepseek_v4.1_mi325 的用法（decode 走 ar 实例 bs 1–136、CUDA graph；prefill 走 ag_rs CP 分片每卡 ≤ 4096 行）判断并尽量做到所有路径只用 H 切的 w2h 一种 w2 排法、去掉 TP 排法的 w2（约 0.57 GB/层/卡），最高优先级是 TP（ar）decode 在 w2h 上不慢于现行 ar decode（graph 口径）；各路径代价逐档实测，达不到的由用户取舍；mf 指标照旧（ds_dp4 1–512 对 M13a，只作进度参考），其余 Flash 例不慢 > 2%（1.02× 相对冻结基线）· 已完成 22 个里程碑（含本提交 M24） · 累计 1.002× · 下一步：M22 「只用 w2h」构造选项（三）：ag_rs 层全档读 w2h——DP decode（M_r 1–4，H 切整层单 kernel 的 DP 版）、stream 小档 5–255（M17 的 G128 stream H 切下延）、865–1408（只用 w2h 时改走 H 切），代价按均匀与 z07 逐档实测；M21 「只用 w2h」构造选项（二）：ar 层 stream 档及更大 M 读 w2h（P27 cr1：Gate/Up 收尾 CU 远端写 mid、按 route 落地、cat 出口），代价逐档实测

<!-- /mf:summary -->

`MegaMoeTPGfx942` 是 gfx942（MI308X、MI300X）上与 `MegaMoeTP` 同接口的 TP MoE 层：FP8 激活 × MXFP4 routed expert，多数档把跨卡求和融进末个 kernel。

> 读法：README 讲用法、设计概要、性能与测试覆盖，从这里开始读；每个 kernel 怎么做、为什么这样做、实测见 [kernels.md](kernels.md)。

## 1. 是什么与支持范围

各卡持有全部 expert、中间维的 1/W（本卡 I）。只支持白名单 `SUPPORTED` 的 5 种层（建层时查，表外报 ValueError 并列出支持的形状）：

| 模型层 | 卡数 W | H | routed E | topk | 每卡 I | shared expert | 模式 |
|---|---|---|---|---|---|---|---|
| Qwen3.8-Flash-Next TP2 / TP4 | 2 / 4 | 2560 | 513（第 513 个是融合的 MXFP4 shared，占每个 token 的末槽） | 11 | 320 / 160（补零到 192） | 无单独的 | AR |
| DeepSeek-V4.1-Flash 主干（DS）/ MTP 层（MTP） | 4 | 5120 | 384 / 128 | 6 / 3 | 576 | 1 个 FP8，Gate/Up 限幅 10 | AR、DP |
| DeepSeek-V4-Pro 主干（Pro） | 8（TP4 每卡 routed 权重约 205 GB，192 GB 的卡放不下；TP8 约 105 GB） | 7168 | 384 | 6 | 384 | 1 个 FP8，Gate/Up 限幅 10 | AR、DP |

| 模式 | 输入 → 输出 | 确定性：比什么 | 求和次序 |
|---|---|---|---|
| AR（`comm_mode="ar"`；DS 主干可另建 `w2h_only` 层，2、3.2） | 各卡输入相同的 x（bf16 [M, H]）与路由 → 各卡输出整层 y [M, H] | 各卡输出同一个 y：比各卡逐位相同（全部档）；两次调用逐位相同，Qwen 流式档除外（bf16 原子加，按容差），DS M13–16 的 CUDA graph 重放与 eager 也除外（捕获里走 stream 档，与 eager、DP 的 decode 档只在判据内一致，3.2）；`w2h_only` 层的输出与默认构造逐位相同（捕获里也走 decode 档） | 每卡出本卡 I 切片的 partial，owner（decode 档是各卡自己）按卡号序 f32 相加、舍入一次 |
| DP（`comm_mode="ag_rs"`，DP attention + TP MoE，DS / MTP 4 卡、Pro 8 卡） | 每卡输入自己的 M_r 个 token → 输出它们的 [M_r, H]；各卡的 M_r 必须相同（不检查），凑数的 padding 行路由全 −1，输出 0，连 shared 一起丢掉 | 各卡输出各自的 token：比两次调用逐位相同（全部档）；decode 与非 H 切的 stream 档另比同一 token 与 AR 的输出逐位相同（x 有 ±inf 的行除外，第 6 节）；DS DP4 的两个 H 切档与 prefill 档和 AR 只在判据内一致 | home 卡按卡号序 f32 加各卡 partial、舍入一次；DS DP4 的两个 H 切档改成每列只由一张卡算整个 K（仍确定、过同一判据，舍入次数与误差见第 3 节一览表）。以 M7 为界：`M_r` ≥ 2049 在 M7 之前已改（M5 改按 H 切，M6 起 mid 按 1×128 组），1536–2048 在 M7 由 Down_tp 改走 H 切；M7 之后只有 256–704（M8 的 stream 档 H 切）、M16 的 705–864（改走 stream 档 H 切）、1249–1535（改走 H 切）与 M23 的 1249–1408（改回 Down_tp）改了求和次序，M17 的 256–864 改按 1×128 组量化 mid，其余改动层输出逐位不变（M16 的 865–1248 换了 x 的收集方式与 Gate/Up 版本，逐位核对过） |

- 精度（o = 输出，r = 独立 FP32 参考，float64）：o 全有限；calc_diff = 1 − 2·Σ(o·r) / Σ(o² + r²) ≤ 1e-3；max|o − r| / max|r| ≤ 4.5%；每次都核。
- 不支持：表外形状（含 Qwen 的 DP、DS 的 TP2、Pro 的 TP4）、fused tail、gfx950 字段、非 bf16 的 x、`w2h_only` 层的 M ≥ 17（都在建层或首个集合操作前报错）。

## 2. 用法

```python
from aiter.ops.flydsl.mega_moe_tp_gfx942 import MegaMoeTPConfig, MegaMoeTPGfx942  # 完整契约与报错：各公开方法的 docstring

cfg = MegaMoeTPConfig(rank=rank, world_size=4, comm_mode="ar",  # DS 主干 AR；inter_dim 填本卡真实的 I（Qwen TP4 填 160）
                      model_dim=5120, inter_dim=576, experts=384, topk=6, swiglu_limit=10.0,
                      max_local_tokens=8192)  # 一次调用最多的本卡 token 数：AR 为 ⌈M/W⌉，DP 为 M_r
layer = MegaMoeTPGfx942(cfg, **weights,  # 本卡 I 切片、不补零的 MXFP4 w1 / w2 与 E8M0 w1_scale / w2_scale（MegaMoeTP 布局）
                        group=tp_group, cpu_group=tp_gloo_group)  # 默认全体进程；不传 cpu_group 时构造里对全体进程 new_group（只在部分卡上建层就要传）
ar256 = MegaMoeTPGfx942(cfg_ar256, weights_from=dp_layer, group=tp_group, cpu_group=tp_gloo_group)  # sglang 两实例，见下
layer.set_weights(**next_weights)        # 换同形状另一层的权重（只转换一次，借方仍用借走的旧权重）；有无 shared 须与构造时一致
y = layer.forward(x, topk_weights, topk_ids, out=None)  # AR：x [M, 5120] bf16、路由 [M, 7] → y [M, 5120]；给 out 就写进它
y_r = dp_layer.forward(x_r, topk_weights_r, topk_ids_r)  # DP（comm_mode="ag_rs" 建的层）：本卡 M_r 行 → [M_r, 5120]
layer.prepare([1, 2, 4, 8])              # 上线与 CUDA graph 捕获前：编译并跑一遍列表里的批（DP 按 M_r；AR 按 ⌈M/W⌉，W = 4 时 2 对应 M 5–8）
layer.check_errors(); layer.close()      # 有过等待超时就抛 RuntimeError（恢复见下）；释放权重与本实例的工作区、通信器
```

- 共用权重：`weights_from=` 读同层、同组、同卡、同 `w2h_only` 的另一实例已转好的权重（不转换、不复制）：sglang 两实例的权重每层每卡共 2378 MB（各自建 4139 MB，[实测](kernels.md#21-权重格式与解码)）。
- 只用 w2h：`w2h_only=True`（默认 False，只 DS 主干 AR 层）只建 H 切的 w2h、不建 TP 排法的 w2，`set_weights` 成集体调用；只跑 decode 档（M ≤ 16，3.2）。
- 集体调用：构造、`forward`、`prepare`、`reset`、`close`（DS / Pro DP 另有 `set_weights`）各卡同序调；同通信器、H、批上限的实例共享工作区，只在一条 stream 上串行用。
- shared（DS / MTP / Pro）：另传 FP8 `shared_w1` / `shared_w2` 及其 `_scale`（按行 f32，或 32×32 / 128×128 块 E8M0）；I 补零到 64 的倍数由层做。
- 路由：宽 Qwen `[M, 11]`（末槽 id 512 是融合 shared，调用方填）、带 shared 的层 `[M, topk + 1]`；重复 id 各算一条，非法 id 不检查（约定见 docstring）。
- CUDA graph：要捕获的批量先在捕获外跑过（`prepare` 或预热，同首次编译）：SDMA x 与 H 切的缓冲在第一次用到的批次才集体分配，没跑过就捕获时各卡在集合操作前抛 RuntimeError。
- 超时与恢复：跨卡 kernel 自旋等别卡，超时（10 s，某批首次 300 s）只置本卡粘滞错误位、不挂住；`check_errors()` 只查本卡（晚到的卡可能不报错），抛错即输出作废，上层跨卡汇总后一起 `reset()`。
- 运行要求：MI308X 或 MI300X（gfx942）× 4（TP2 用 2 张、Pro 用 8 张）、FlyDSL 0.5.3；GPU 独占、不设 CU 掩码（不死锁靠 WG 按编号派发，掩码下未验证，[2.4](kernels.md#24-跨卡同步)、[3.2 A](kernels.md#整层单-kernel)）。

## 3. 设计概要

- 一次调用五步：（DP 先过入口：各卡量化本卡行、汇集到各卡）→ ① 排序、按行量化 x → ② Gate/Up → ③ 行量化 mid → ④ Down → ⑤ 跨卡求和；decode 档无 ①。
- 每卡在本卡 I 切片上算出整层的一份 partial（W 份相加才是结果，DP 只加到 home 卡）；末步直接发带跨卡求和的 kernel，④⑤ 常是同一个（融进 Down 的叫 Down_tp）。
- 按批大小分三档：decode 看 M，stream / prefill 看 R = M·topk/E（每个 expert 平均分到的行数，DP 的 M = W·M_r）：R 越大一份权重被越多行共用，瓶颈从读权重移到 MFMA。

| DS DP4 的 `M_r`（路径 #） | 入口：x 怎么到各卡（[kernels.md 3.1 A](kernels.md#a-dp-入口)） | 排序 | Gate/Up → Down | ⑤ 跨卡（硬件通道） | shared：哪条流、在哪并进结果 | 求和次序（bf16 舍入次数） | 档界的依据（换形状要重测，[kernels.md 1.4](kernels.md#14-分档边界与确定性)） | 瓶颈 · 离峰值（MI300X 生成块；占峰值 5.3 TB/s、2614.9 TFLOPS / 占本机可达） |
|---|---|---|---|---|---|---|---|---|
| 1–4 decode（#3） | 1–2：并进 Gate/Up（`gateup_decode_ag` 先推本卡行、再等各卡的旗，CU 远端写）；3–4：`quant_ag`（推进各卡 inbox 再拷，CU 远端写） | 不排序 | `gateup_decode[_ag]`（每个 WG 一条路由的 16 / 32 个通道）→ `down_decode_mixed_rs`（每个 WG 一个 token 的一段 H，自己量化 mid） | 融在 Down 末步的 decode 交换：各卡把未舍入的 f32 partial 写到 home 卡（CU 远端写，数据即旗） | 混合：作末槽列并进这两个 kernel（主流） | home 按卡号序 f32 加，1 次 | 上界 4：测点 4 仍快（decode 是 stream 的 0.955×），5 起的实测未记录；入口并进到 2：2 快（0.958–0.968×）、4 慢（1.007–1.011×），3 的实测未记录 | 读权重的延迟与指令数、kernel 与 WG 的固定开销：`M_r` 4 2.58 TB/s（48.6%） |
| 5–25 stream（#7） | `quant_ag` 直写消费者布局（CU 远端写，min(64, ⌈`M_r`/4⌉) 个 WG） | 5–15 单独 `stream_sort`；16 起并进入口（`quant_ag_sort`：先推路由，排序与 x 的推送重叠） | 块 16（17 起块 32）：`gateup_stream_bmB_sh_q`（收尾量化 mid，不发 ③）→ `down_stream_bmB_sh`（每条路由写一行 routes） | `moesum_rs_lamport`：按 token 加 routes 再跨卡求和、只写 home 卡（CU 远端写，数据即旗） | 并进 routed：expert E 的排序块（主流，无侧流），Down 给每个 token 写一行 routes（第 topk + 1 条路由），求和 kernel 当末条加上 | 本卡按槽号序 f32 加路由行，home 按卡号序 f32 加，3 次（路由行、本卡 partial、跨卡和） | 上界 25：输出 W·M_r·H·2 < 1 MiB 的规则；16 起排序并进：8 判不出、9–15 没测；17 起块 32：R = M_r/16 的界 1（16 用块 16 是 0.989×） | 读一遍权重的带宽：`M_r` 16 3.69 TB/s（69.6%） |
| 26–255 stream（#8） | 同上 | 并进入口（`quant_ag_sort`） | 块 32，同上；65 起 routed 块 4 块一组落同一 XCD | `moesum_rs_flag`（reduce_flag）：按 token 加 routes、送 home 卡相加（CU 远端写，epoch 旗）；不建 H 切的层用到 400 | 同上，`moesum_rs_flag` 当末条加 | 同上，3 次 | 上界 255：H 切 192 背靠背只到 0.994×（门槛 ≤ 0.99）、256 起 ≤ 0.99；并进确定性排序后 129–255 没测 | 同上：`M_r` 32 3.69 TB/s（69.6%） |
| 256–864 stream 的 H 切（#8） | 同上；401 起只发每行首 1 KiB 与 scale、路由，其余由 Gate/Up 的推送 WG 边算边推 | 并进入口的确定性排序（`quant_ag[_head]_sort_det`，另写每块有效行的紧凑起点） | 块 32（401 起块 64）：`midag_send_bmB_cs`（写 SDMA 包）→ `gateup_stream_bmB_sh[_ag]_q_h`（mid 按每卡 I 切片的 1×128 组量化、按紧凑行写进落地槽，SDMA 边算边全收集到各卡）→ `down_stream_h_bmB_sh_g128`（读 w2h：本卡 H/4 列、整个 K，分 4 片、按组合并组 scale） | `route_sum_h_s`（对端 token 的路由和）→ `hsplit_push`（SDMA 推给 home 卡）→ `hsplit_y_s`（本卡 token 的本卡列 + 推来的列）；不建 H 切的层：256–400 同上一行，401–704 流式 Down_tp（`quant_ag_head_sort` → `gateup_stream_bm64_sh_ag_q` → `down_stream_bm64_rs_sh` → `down_rs_wait`） | 同上；第 7 条路由，在 `route_sum_h_s`（对端 token）/ `hsplit_y_s`（本卡 token）里加 | 里程碑 M8 起（705–864 自 M16；mid 1×128 组、读 w2h 自 M17）：Down 按片序、片内按组 f32 累加（fma 合并组 scale），路由行 bf16，再按槽号序 f32 加 7 条，2 次；对 1×128 组参考 calc_diff 2.8–2.9e-6（对按行参考 4.3e-4，TP 路径 4.4e-6） | 下界见上一行；401 起块 64 与入口只发首块：块界 R 25 沿用 Pro DP 的实测交叉点（R24–26，DS 上依据未记录）；上界 864（R54，`TUNE` 的 `dp_stream_hsplit_max_rows`；不建 H 切的层仍是 R44 即 704）：同窗对下一行的做法 864 bench 0.946 对 0.962×、背靠背 0.943 对 0.956×，880 背靠背 0.963 对 0.955×（都 ÷ x 由 CU 远端写的 `Down_tp`；按背靠背取舍；[kernels.md 1.4](kernels.md#14-分档边界与确定性)） | 读一遍权重的带宽与功耗墙：`M_r` 512 2.23 TB/s（42% / 49%） |
| 865–1408 prefill（#12；不建 H 切的层 705 起全部） | 主流先量化本卡行 → x 行由 SDMA 全收集（`xag_send`，按行号顺序），入口只推 scale 与路由（`quant_ag_pq_head`，64 个 WG），Gate/Up 前 `xag_wait` 等齐 | 单独 `stream_sort` | `gateup_prefill_bm64_bn128_tk128`（4 wave 版；不建 H 切的层 1696 起换持久化 16 B 版，同标签）→ `row_quant_fp8` → `down_prefill_bm64_rs` | prefill Down_tp：求和 WG 把上一列块的 partial 写到 home 卡、藏在下一列块下（CU 远端写）→ `down_rs_wait` | 本地：侧流用完整权重只算本卡 `M_r` 行（`shared_local_*`，与入口并行），写 routes 末 `M_r` 行；主流在 Down_tp 前 `shared_join`，只进 home 卡的和 | 路由行（平局远离 0）、本卡 partial、home 按卡号序 f32 加，3 次 | 下界 865：见上一行；上界 1408 不是交叉点，取均匀与 Zipf 0.7 偏斜（expert 热度 ∝ 名次^−0.7，名次随机排到 expert）两种路由下最坏损失相近处：本行做法 ÷ 下一行的 H 切（bench / 背靠背）均匀 1249 1.041 / 1.003×、1408 1.075 / 1.033×（这段的最坏），Zipf 0.7（三个排列）1249 0.926–0.936 / 0.896–0.909×、1408 0.959–0.970 / 0.926–0.938×；sglang 的补齐点 1280 走本行（均匀慢 5.0% / 0.6%，Zipf 0.7 快 5.5–6.5% / 9.5–9.9%）；x 走 SDMA 对 CU 远端写（`quant_ag_pq`）：768–992 bench 0.960–0.965×、背靠背 0.950–0.964×；4 wave Gate/Up 对持久化版：1040–2048 bench 0.95–1.00×、背靠背 0.96–1.02×；864 的界按均匀路由定，Zipf 0.7 / 1.0 下（bench 与背靠背）本行一侧成立：865 改走上一行慢 2.5–8.8%；上一行一侧不成立：864 改走本行快 0.9–5.4%，没改界 | MFMA 与功耗墙：`M_r` 1024 376 TFLOPS（14.4%） |
| ≥ 1409 prefill 的 H 切（#12） | 主流先量化 → `xag_order`（本卡 token 按最小 routed expert 号定序）→ `xag_send`（SDMA，按这个顺序）→ `quant_ag_pq_head`；Gate/Up 每项只等它要的 x 行 | 确定性排序，两次 launch（`stream_sort_det_count` → `stream_sort_det`） | `midag_send`（写 SDMA 包）→ `gateup_lm128_g128`（大行 tile，收尾按 1×128 组量化 mid，SDMA 边算边全收集）→ `lm_tiles` → 每个列组 `down_lm{128,256}_h_cXY`（本卡 H/4 列、整个 K；4096 及以下 128 行一项） | 每个列组 `route_sum_h_wt_rs_cX` → `hsplit_push[_gN]`（SDMA 推给 home 卡，压在下一组下）→ 最后 `hsplit_y`；不建 H 切的层留 Down_tp（同上一行） | 本地，同上；侧流的 Down GEMM 等 `lm_tiles` 后才发（`shared_local_after`），主流在 Y 前 `shared_join`，Y 对每列 f32 加 shared | 里程碑 M5 起（`M_r` ≥ 2049；1536–2048 自 M7，1409–1535 自 M16（1249–1408 在 M16–M19 也走 H 切）；mid 1×128 组自 M6）：K 循环里合并组 scale，路由行 bf16，按槽号序 f32 加，home 再加 shared，3 次；1×128 参考相对 L2 1.39%（按行 1.55%） | 下界 1409：见上一行；Zipf 0.7 下本行在 1409–1440 慢至多 bench 4.4%、背靠背 9.3%（÷ 上一行做法），约 1690 起才两口径都在 2% 内，均匀下上一行做法 bench 慢 6–13%；sglang 的补齐点 1536 起走本行；4097 起 BM 256：4096 换 BM 256 慢 2.2% | MFMA 与功耗墙（时间 ≈ 能量 ÷ 墙功率）：`M_r` 8192 701 TFLOPS（27% / 62%） |

### 3.1 分档与跨卡求和

| 档（路径） | M 区间（Qwen TP2 / TP4、DS / MTP / Pro；DP 为 M_r；界都是实测定的，换形状要重测） | 本卡怎么算 | 跨卡怎么求和 | 一个数字 |
|---|---|---|---|---|
| decode（#1–#3） | TP2 1–6、TP4 1–10；DS 1–16（CUDA graph 捕获里 1–12）、MTP 1–6、Pro 1–22；DP：DS 1–4、MTP 1、Pro 1–2 | 不排序（路由太少，排序块几乎全是填充）：Gate/Up 每个 WG 管一条路由的 16（或 32）个通道、核内量化 x（DP 用入口量化好的；Pro DP8 与 DS DP4 M_r ≤ 2 的入口并进 Gate/Up），Down 每个 WG 管一个 token 的一段 H；Qwen M ≥ 3 先行量化 mid，Down 一次读两个槽（槽对），其余由 Down 自己量化；shared 作末槽列并进这两个 kernel（混合）；DS AR M 2–6 这两个 kernel 合成一个（整层单 kernel：Gate/Up 任务的 WG 在前，Down 的 WG 先发权重读、再等本卡 mid，[kernels.md 3.2 A 整层单 kernel](kernels.md#整层单-kernel)）；`w2h_only` 的 DS AR 层 M 1–16（CUDA graph 捕获里也是）全走读 w2h 的整层单 kernel（Gate/Up 把 mid 推给各卡，Down 按本卡 H/4 列 × K 的一片切，[kernels.md 3.2 A 读 w2h 的整层单 kernel](kernels.md#读-w2h-的整层单-kernel)） | decode 交换（`w2h_only`：按片收齐、拼列） | 不排序：M1 快 2.6–5.8 倍（单卡测量） |
| stream（#4–#10） | TP2 7–2052、TP4 11–2611；DS 17–2816（CUDA graph 捕获里 13 起）、MTP 7–1365、Pro 23–3584；DP：DS 5–864（不建 H 切的层 5–704）、MTP 2–341、Pro 3–352（上限按 R：默认 44，Qwen TP4 与 Pro AR 56，MTP 32，DS DP 的 stream 档 H 切 54） | 路由排成 16 / 32 / 64 行的排序块，权重直读寄存器、只读一遍；Down：Qwen 原子加进输出，带 shared 的层每条路由写一行 routes；shared：DS 全部与 Pro M ≤ 256、≥ 833（DP 按 W·M_r）作 expert E 的块并进 Gate/Up 与 Down，其余（MTP、Pro 257–832）折成一条路由、在侧流上算（[kernels.md 3.6](kernels.md#36-shared-expert)）；DS DP4 的 mid 在 Gate/Up 收尾量化（不发 ③），`M_r` 256–864 改按 H 切（上表） | 按输出字节：一趟往返、reduce_flag 或流式 Down_tp；DS DP4 `M_r` 256–864：H 切（下表） | Qwen TP2 R44 是 prefill 的 0.93×、R88 1.00×（交叉点在两者之间，没有实测点；TP4 的 56 是实测交叉点） |
| prefill（#11、#12） | TP2 ≥ 2053、TP4 ≥ 2612；DS ≥ 2817、MTP ≥ 1366、Pro ≥ 3585；DP：DS ≥ 865（不建 H 切的层 ≥ 705）、MTP ≥ 342、Pro ≥ 353 | 64 行排序块，激活过 LDS 双缓冲；Gate/Up 写 bf16 mid；路由多时换持久化版：4 wave 版每个 WG 只做一块，序言与收尾时 MFMA 空着，改成每 CU 一个常驻 WG、两组 wave 一组算一组搬，MFMA 不断流（Gate/Up 耗时：Qwen TP2 M16384 0.91×、DS 0.94×）；shared 折成一条路由，DS、Pro 的 DP 每卡只算本卡行、在侧流上与入口并行；DS DP4 M_r ≥ 1409 走 H 切（上表）：Gate/Up 换大行 tile 版，收尾把 mid 按每卡 I 切片的 1×128 组（576 = 128×4 + 64）量化，每卡用 128 / 256 行大 tile 算整个 K 的 H/4 列、在 K 循环里合并组 scale | prefill Down_tp；DS DP4 M_r ≥ 1409：H 切 | mid 写 bf16：行量化是写 f32 mid 时的 0.66–0.80×（DS M32768 170 → 113 µs） |

| ⑤ 做法 | 怎么做 | 何时用（按形状与输出字节选） | Qwen TP2 | Qwen TP4 | DS / MTP AR | DS / MTP DP（M_r） | Pro AR | Pro DP（M_r） |
|---|---|---|---|---|---|---|---|---|
| decode 交换（`a8w4_down_decode[_pq][_mixed]_{ar,rs}`；DS AR M 2–6 在 `a8w4_decode_fused_ar` 里，`w2h_only` 层在 `a8w4_decode_fused_h_ar` 里） | 融进 decode Down 的末步：各卡交换未舍入的 f32 partial（CU 远端写、数据即旗；DP 只送 home 卡），各自按卡号序相加（8 卡时一个 lane 管两张源卡）；是「decode kernel + all-reduce」的 0.90–0.94×（Qwen TP2 M1–4）；`w2h_only` 层：每个 Down WG 的 partial 是本卡列在一片 K 上的，送 4 张卡，各卡收卡 z 那些列的 4 片、按片序（= 卡号序）相加，拼成整行 | decode 档 | 1–6 | 1–10 | DS 1–16（CUDA graph 捕获里 1–12）、MTP 1–6 | DS 1–4、MTP 1 | 1–22 | 1–2 |
| 一趟往返（`custom_all_reduce`；`a8w4_moesum_{ar,rs}_lamport`） | Qwen：原子加的 Down 之后发 aiter 的 custom all-reduce；DS / MTP / Pro：`moesum_lamport` 一个 kernel 按 token 加 routes、再跨卡求和（DP 只写 home 卡，即 token 所在的卡），是 all-reduce 的 0.97–0.99×；都是 CU 远端写、数据即旗（custom all-reduce 不可用时退回 RCCL） | 输出 M·H·2 < 2 MiB（TP2：all-reduce 到 1.3 MB 都更快、融进 Down 从 2.6 MB 起更快）/ 1 MiB（TP4、TP8）；带 shared 的 AR 另用到 M1024（DS M512、Pro M832；MI308X 上 DS 1024 行内是融进的 0.98–0.99×） | 7–409 | 11–204 | DS 17–512（CUDA graph 捕获里 13 起）、MTP 7–1024 | DS 5–25、MTP 2–25 | 23–832 | 3–9 |
| reduce_flag（`a8w4_ar_flag` / `a8w4_moesum_rs_flag`） | Down 之后一个 kernel：各卡 partial 送到 tile 的 owner（负责相加这个 tile 的卡，按 tile 编号轮流分）相加、再广播（DP 先按 token 加 routes，只写 home 卡、不广播）；CU 远端写、epoch 旗 | 过了门槛但行少、Down_tp 摊不开：Qwen TP4 M ≤ 384（M256 融进是 1.05×）、DP 的 stream 档（每卡只有 M_r 行；DS DP4 `M_r` ≥ 256 走 H 切，不建 H 切的层到 400） | — | 205–384 | — | DS 26–255（不建 H 切的层到 400）、MTP 26–341 | — | 10–352 |
| 流式 Down_tp（`a8w4_down_stream_bmB_ar` → `a8w4_down_ar_gather`；DP 为 `_rs_sh` → `a8w4_down_rs_wait`） | Down 沿 H 等宽分 5 个列块（DS AR 10 个、Pro 7 个），同 grid 的求和 WG 把上一列块的跨卡和藏在下一列块的计算下（CU 远端写、epoch 旗）；后接 `down_ar_gather`，把别卡 owner 加好的行从 landing（各卡上收 owner 广播结果的对称缓冲）拷进 out；DP 由 home 卡求和、末个 kernel 只等不拷：DS DP4 块 64 段是「Down → reduce_flag」的 bench 0.926×、背靠背 0.981×（`M_r` 512，同窗；bench = 官方 bench 协议，每次调用前冲缓存、空等、对齐各卡，第 4 节；背靠背 = 连续调用、不冲不等） | 其余过了门槛的 stream 档；DP 只在不建 H 切的 DS 层的块 64 段（块 32 的 Down 吃满 HBM，融进只是挪时间） | 410–2052 | 385–2611 | DS 513–2816、MTP 1025–1365 | DS 401–704（不建 H 切的层） | 833–3584 | — |
| prefill Down_tp（`a8w4_down_prefill_bm64_{ar,rs}`，Pro、DS AR M ≥ 8192 为 `_ar_sc` → `a8w4_down_ar_gather` / `a8w4_down_rs_wait`） | 同上，列块：MTP 前宽后窄（AR 5 个、DP 4 个）；Qwen 5 个等宽，TP4 M > 8192 为 4 个；DS 10 个、Pro AR 14 个、Pro DP 7 个等宽；DP 由 home 卡求和，末个 kernel `down_rs_wait` 只等不拷；Pro、DS AR M ≥ 8192 每列块在 routed 之后再算 shared Down（B 直读 FP8），省掉单独的 shared Down GEMM，整层耗时是单独 GEMM 时的 Pro 0.988 / 0.967 / 0.937×、DS 0.965 / 0.960 / 0.960×（M8192 / 16384 / 32768，同窗）；M4096 时 Down_tp 受计算限，多算的抵掉省下的（Pro 1.000×、DS 1.029×），不开；Down 后单独求和时通信占 12–33%，这样 M ≥ 4096 藏住其中 28–61% | prefill 档 | ≥ 2053 | ≥ 2612 | DS ≥ 2817、MTP ≥ 1366 | DS 865–1408（不建 H 切的层 ≥ 705）、MTP ≥ 342 | ≥ 3585 | ≥ 353 |
| H 切（`a8w4_down_lm{128,256}_h_cXY` → `a8w4_route_sum_h_wt_rs_cX` → `a8w4_hsplit_push[_gN]`，最后一次 `a8w4_hsplit_y`；stream 版 `a8w4_down_stream_h_bmB_sh_g128` → `a8w4_route_sum_h_s` → `a8w4_hsplit_push` → `a8w4_hsplit_y_s`） | 每卡只算 H 的四分之一列（本卡列，1280）、整个 K：mid 由 SDMA 在 Gate/Up 期间全收集到各卡，w2 另存一份本卡 H/4 行 × 整个 K（w2h，K 按 1×128 组重排，两版共读这一份）；Down 按列组分 2 次 launch（列块 256 列，`_c04` = 从列块 0 起 4 个、`_c41` = 列块 4），末组的项凑成 CU 数的整轮（余数挪进前组）；每组算完，X（`route_sum_h_wt_rs_c<起始列>`）把对端卡 token 的路由行按 token 加好，推送（`hsplit_push`，组 1 为 `_g1`）用 SDMA 送到它们的 home 卡，压在下一组下；最后一次 launch 的 Y 先写本卡 token 的本卡列（同 X 的路由和 + shared），再逐组等推送落地：卡 q 推来的块就是 home 卡 token 在卡 q 那 H/4 列的最终和，Y 把它写进 out 的那些列（拼列，不是跨卡相加），每列再 f32 加本卡算的 shared、舍入一次；`last_path` 末尾不带 `a8w4_` 的 `hsplit_y` 是层记的标记、不是 kernel。stream 版（256–864，[kernels.md 3.5 E2](kernels.md#e2-stream-档的-h-切)）：mid 按每卡 I 切片的 1×128 组量化，Down 分 4 片读整个 K、按组合并组 scale，shared 是第 7 条路由（在 X、Y 的路由和里），Y 不另读 shared。两版的排序都是确定性的（各卡排序行号相同，全收集按排序行落地）。代价：w2 每层每卡多存、落地槽与推送块占工作区（第 6 节）；为什么这样切见 3.2 | DS DP4 prefill 档 M_r ≥ 1409；stream 档 256–864（stream 版）；只在建了 H 切的层（`max_local_tokens` ≤ 33946） | — | — | — | DS 256–864、≥ 1409 | — | — |


<details><summary>12 条路径（#1–#12）：各形状、各 M 依次调哪些 kernel</summary>

| # | 形状与模式 | M 区间（DP 为 M_r） | kernel 序列（省略前缀 `a8w4_`；bmB 的 B：R ≤ 12 取 16、≤ 28 取 32、否则 64；DS 的两个界 AR 1 / 13、DP 1 / 25，Pro AR 0.75 / 13、DP 0.75 / 25） | shared（折叠 = `shared_fold_gemm_gateup` → `shared_fold_mid` → `shared_fold_gemm_down`）/ 备注 |
|---|---|---|---|---|
| 1 | Qwen TP2 / TP4 | TP2 1–6；TP4 1–10 | `gateup_decode` → [`row_quant_decode` →] `down_decode[_pq]_ar` | M ≥ 3 走槽对：出现 `[…]` 与 `_pq` |
| 2 | DS / MTP / Pro AR | DS 1–16（CUDA graph 捕获里 1–12）；MTP 1–6；Pro 1–22 | `gateup_decode` → `down_decode_mixed_ar`（DS 2–6：`decode_fused_ar`，整层一个 kernel；DS `w2h_only` 层 1–16（捕获里同）：`decode_fused_h_ar`） | shared 在这两个 kernel 里；都走混合（槽对 + shared wave 的 `_pq` 版白名单形状不用）；`decode_fused_ar`、`decode_fused_h_ar` 输出与两个 kernel 逐位相同 |
| 3 | DS / MTP / Pro DP | DS 1–4；MTP 1；Pro 1–2 | `quant_ag` → `gateup_decode` → `down_decode_mixed_rs`（Pro、DS M_r ≤ 2：`gateup_decode_ag` → `down_decode_mixed_rs`） | 同 #2；`gateup_decode_ag` 把入口并进 Gate/Up（先推本卡行、再等 token 所属卡的旗） |
| 4 | Qwen TP2 / TP4 | TP2 7–409；TP4 11–204 | `stream_prep` → `gateup_stream_bm16` → `row_quant_fp8` → `down_stream_bm16` → `custom_all_reduce` | Down 原子加进 out；末步是 aiter 的 all-reduce |
| 5 | Qwen TP4 | 205–384 | `stream_prep` → `gateup_stream_bm16` → `row_quant_fp8` → `down_stream_bm16` → `ar_flag` | 同 #4，末步换 reduce_flag |
| 6 | DS / MTP / Pro AR | DS 17–512（CUDA graph 捕获里 13–512）；MTP 7–1024；Pro 23–832 | `stream_prep` → `gateup_stream_bmB` → `row_quant_fp8` → `down_stream_bmB` → `moesum_ar_lamport` | DS 全部、Pro M ≤ 256 的 shared 并进 routed（`gateup_stream_bmB_sh`、`down_stream_bmB_sh`，没有侧流）；Pro 257–832 与 MTP 折叠在侧流，求和前汇合 |
| 7 | DS / MTP / Pro DP | DS 5–25；MTP 2–25；Pro 3–9 | `quant_ag` → `stream_sort` → `gateup_stream_bmB` → `row_quant_fp8` → `down_stream_bmB` → `moesum_rs_lamport`（DS 5–15：`quant_ag` → `stream_sort` → `gateup_stream_bm16_sh_q` → `down_stream_bm16_sh` → `moesum_rs_lamport`；DS 16–25：`quant_ag_sort` → 同上，17 起块 32） | DS、Pro 的 shared 并进 routed（`_sh` 版：expert E 的排序块，Down 给每个 token 写一行 routes，`moesum_rs_lamport` 按 token 加路由时当末条加上），MTP 同 #6；DS、Pro 入口直写；DS 的 mid 在 Gate/Up 收尾量化、不发 `row_quant_fp8`（`_q`，同 #8）；DS M_r 16–25 的排序并进入口（`quant_ag_sort`，不发 `stream_sort`） |
| 8 | DS / MTP / Pro DP | DS 26–864；MTP 26–341；Pro 10–352 | `quant_ag` → `stream_sort` → `gateup_stream_bmB` → `row_quant_fp8` → `down_stream_bmB` → `moesum_rs_flag`（DS 26–255：`quant_ag_sort` → `gateup_stream_bm32_sh_q` → `down_stream_bm32_sh` → `moesum_rs_flag`；DS 256–400 走 H 切：`quant_ag_sort_det` → `midag_send_bm32_cs` → `gateup_stream_bm32_sh_q_h` → `down_stream_h_bm32_sh_g128` → `route_sum_h_s` → `hsplit_push` → `hsplit_y_s`；DS 401–864：`quant_ag_head_sort_det` → `midag_send_bm64_cs` → `gateup_stream_bm64_sh_ag_q_h` → `down_stream_h_bm64_sh_g128` → 同上三个） | DS 全部、Pro M_r 10–32 与 ≥ 105 的 shared 并进 routed（`_sh` 版：`moesum_rs_flag` 当末条路由加；H 切时是第 7 条路由，在 `route_sum_h_s` / `hsplit_y_s` 里加），其余同 #6；DS、Pro 入口直写；DS M_r 401–864 入口只发每行首 1 KiB 与路由，其余段由 Gate/Up 边算边推（`_ag`）；DS M_r ≥ 65 的 routed 块 4 块一组发到同一 XCD（同 expert 的块共用 L2，标签不变）；DS 全部的 mid 在 Gate/Up 收尾量化（标签加 `_q`、不发 `row_quant_fp8`）：成 FP8 与行 scale（与 `row_quant_fp8` 逐位相同），H 切改按每卡 I 切片的 1×128 组、写进落地槽（`_h`）；DS M_r 16–864 的排序并进入口（`_sort`，H 切为确定性排序 `_sort_det`）；不建 H 切的层（`max_local_tokens` > 33946）256–704 留 TP 路径（256–400 同 26–255；401–704 为 `quant_ag_head_sort` → `gateup_stream_bm64_sh_ag_q` → `down_stream_bm64_rs_sh` → `down_rs_wait`，求和融进 Down） |
| 9 | Qwen TP2 / TP4 | TP2 410–2052；TP4 385–2611 | `stream_prep` → `gateup_stream_bmB` → `row_quant_fp8` → `down_stream_bmB_ar` → `down_ar_gather` | Down 原子加进 out |
| 10 | DS / MTP / Pro AR | DS 513–2816；MTP 1025–1365；Pro 833–3584 | `stream_prep` → `gateup_stream_bmB` → `row_quant_fp8` → `down_stream_bmB_ar` → `down_ar_gather` | DS、Pro 的 shared 并进 routed（`gateup_stream_bmB_sh`、`down_stream_bmB_ar_sh`）；MTP 折叠在侧流，Down_tp 前汇合 |
| 11 | Qwen；DS / MTP / Pro AR | TP2 ≥ 2053；TP4 ≥ 2612；DS ≥ 2817；MTP ≥ 1366；Pro ≥ 3585 | `stream_prep` → `gateup_prefill_bm64_bn128_tk128` → `row_quant_fp8` → `down_prefill_bm64_ar[_sc]` → `down_ar_gather` | 路由数 M·topk ≥ 65536（Qwen，M ≥ 5958）/ 98304（DS、Pro，M ≥ 16384）时 Gate/Up 换持久化版，标签相同，MTP 不用；带 shared 的层把 shared 折叠在主流，排在 `stream_prep` 后；DS、Pro M ≥ 8192 的折叠不发 `shared_fold_gemm_down`，shared Down 并进 Down（`_sc`） |
| 12 | DS / MTP / Pro DP | DS ≥ 865；MTP ≥ 342；Pro ≥ 353 | [`row_quant_fp8` →] `quant_ag[_pq]` → `stream_sort` → `gateup_prefill_bm64_bn128_tk128` → `row_quant_fp8` → `down_prefill_bm64_rs` → `down_rs_wait`（`last_path` 按发出顺序记，主流与侧流交错；下面分开写。DS 865–1408（不建 H 切的层 ≥ 705）主流：`row_quant_fp8` → `xag_send` → `quant_ag_pq_head` → `stream_sort` → `xag_wait` → `gateup_prefill_bm64_bn128_tk128` → `row_quant_fp8` → `shared_join` → `down_prefill_bm64_rs` → `down_rs_wait`，侧流（`quant_ag_pq_head` 之后发）：`shared_local_fork` → `shared_local_gemm_gateup` → `shared_local_mid` → `shared_local_gemm_down`；DS ≥ 1409 走 H 切，主流：`row_quant_fp8` → `xag_order` → `xag_send` → `quant_ag_pq_head` → `stream_sort_det_count` → `stream_sort_det` → `midag_send` → `gateup_lm128_g128` → `lm_tiles` → `down_lm128_h_c04` → `route_sum_h_wt_rs_c0` → `hsplit_push` → `down_lm128_h_c41` → `route_sum_h_wt_rs_c1024` → `hsplit_push_g1` → `shared_join` → `hsplit_y`（M_r ≥ 4097 为 `down_lm256_*`；`last_path` 末尾再记一个不带前缀的 `hsplit_y` 标记），侧流（`quant_ag_pq_head` 之后发）`shared_local_fork` → `shared_local_gemm_gateup` → `shared_local_mid`，`lm_tiles` 之后再发 `shared_local_after` → `shared_local_gemm_down`） | 持久化门槛同 #11（Pro M_r ≥ 2048）；DS 的 `Down_tp` 档到 M_r 1695 用 4 wave 版，1696 起（只在不建 H 切的层）换持久化 16 B 版（TUNE `dp_gateup_persist`，同标签），H 切的 Gate/Up 是大行 tile 版（每项先等它的 expert 所需的 x 行；层的 `HSPLIT_GU_LM` 关时是持久化版 `gateup_prefill_bm64_bn128_tk128_q`）；MTP 的 shared 折叠在主流，排在 `stream_sort` 后；DS、Pro 的 shared 每卡只算本卡 M_r 行、在侧流上与入口并行（标签 `shared_local_*`），入口直写；Pro M_r ≤ 2048 与 DS 全部的本卡行由主流先量化（`[…]` 与 `_pq`；DS 2049–4096 是因为 x 走 SDMA），入口只推送、本地 shared 直接读；DS 的 `Down_tp` 档（TUNE `dp_xag_min_m`：全部批次）的 x 由 SDMA 按行号顺序全收集（不定序），Gate/Up 前 `xag_wait` 等齐全部行；H 切档（≥ 1409）的 x 行按 token 最小 routed expert 号的顺序发，Gate/Up 每项只等它要的行 |

</details>

### 3.2 为什么这样设计

| 决策 | 备选 | 为什么 | 代价 |
|---|---|---|---|
| 建层查白名单 `SUPPORTED` | 表外形状走通用回退 | 表外形状未测未调；删回退省约 560 行代码 | 新形状要先加进白名单、`TUNE` 与用例 |
| 层直接选档、依次发各档 kernel，末步就是带跨卡求和的 kernel（跨卡角色在编译期插进本卡 Down 的计算体）；DS AR decode M 2–6 整层一个 kernel（`decode_fused_ar`：Gate/Up 任务把 mid 写进本卡落地区、数据即旗，同一 grid 里编号在后的 Down WG 先发权重读再等它；[kernels.md 3.2 A 整层单 kernel](kernels.md#整层单-kernel)）；DS AR 的 decode / stream 分界按是否在 CUDA graph 捕获里取两个（`TUNE` 的 `decode_max_m_graph`：捕获里 decode 到 M12，eager 仍到 16；层看 `torch.cuda.is_current_stream_capturing()`，捕获流须是当前流，同 `torch.cuda.graph`） | 保留单卡 op，层经钩子换末步；维护独立的 TP kernel 分支；Down 后统一做一次 all-reduce；decode 分 Gate/Up、Down 两个 kernel；graph 与 eager 同一个界（同取 16 或 12） | 计算代码只一套、不分叉；单卡 op 只经层调用：去掉钩子间接层与重复的校验；不统一 all-reduce：小批省 launch 与一次舍入，带 shared 的层顺带做路由求和，大批把通信藏进列块（数字见 3.1 的 ⑤ 表）；整层一个 kernel：Down 的权重读与 Gate/Up 重叠、去掉 kernel 边界，同窗 M4 graph 0.942–0.954×、bench 0.933–0.940×，M 2–6 都不慢，数值逐位不变；按捕获选界：sglang 的 decode（bs 1–136）都在 graph 里，graph 里 stream 档的 5 个 kernel 首尾相接，M13–16 同窗快 3–18%（4 次调用一图 0.82–0.90×、重放前对齐 0.84–0.94×、冷缓存 0.88–0.97×），M12 冷缓存慢约 1%、M9 慢 5%，取 12（M10–11 的 7–9% 放弃）；eager 背靠背受主机下发限（stream 档每次调用下发约 130–320 µs、decode 档约 100 µs），stream 在 M13 慢 1.2–1.3×、M9–12 慢 1.5–2.4×，eager 留 16（bench 协议有空等、藏住下发，stream 从 M10 就快，[kernels.md 1.4](kernels.md#14-分档边界与确定性)） | 各卡要同序、同参数调用；与单卡 op（roofline）分叉、文件不一一对应，那边的改动要按档、按函数手工移植；整层单 kernel 每卡多 1 MB 落地区，Down 等本卡 Gate/Up 的 mid 不卡死靠每个 XCD 内按编号派发且 Gate/Up 从不等（第 6 节；Gate/Up 若要等别卡（如并进 DP 入口），推的任务须编号最小、先推后等）；M1、≥ 7 与 DP（`M_r` 1–4）测过，没做到 graph 与 bench 两种口径都不慢，不开；按捕获选界：同一批（M13–16）graph 重放与 eager 只在判据内一致（重放对 eager calc_diff 5.2e-6、误差 ≤ 0.72%·max\|ref\|），AR 捕获的这几批与 DP 的 decode 档也不逐位，用例只按捕获的路径核判据；要逐位一致就把 `decode_max_m_graph` 设成 `None`（放弃 M13–16 在 graph 里快的 3–18%）；`prepare` 对这几批两档都跑（没 `prepare` 时捕获里第一次走 stream 档也能捕获、重放正确，`reset()` 后重放仍对） |
| 确定性取舍：DS / MTP 流式档写 routes 再求和，Qwen 原子加 | 全部原子加 | DS 的 AR / DP 要逐位可复现、可核对求和序；Qwen 省 routes 与求和 kernel | Qwen 流式档两次调用末位可能不同 |
| 按 H 切（DS DP4 `M_r` 256–864 与 ≥ 1409）：每卡算本卡 H/4 列的整个 K，跨卡只推 token 和 | 按 I 切、Down 后跨卡求和整 H 的 partial（Down_tp、reduce_flag，或 Down → RS） | 大 M：Down 的 K 从 576 变 2304，大行 tile 每读一次 W 喂的 MFMA 是 M64 块的 2 / 4 倍，也不再写回、读回按路由的整 H partial，功耗墙下省能量：整层是 Down_tp 版的 8192 0.931×、4096 0.963×（背靠背 0.933 / 0.957×，同窗）；1024 留 Down_tp（1.148×，H 切的固定开销；865–1408 留 Down_tp 的同窗实测见第 3 节一览表，其中 1249–1408 是兼顾 Zipf 0.7 偏斜留的）；小批：每条路由写整 H 的 partial 再读回是功耗墙下的能量大头，H 切只写 H/4：`M_r` 512 bench 0.969×、背靠背 0.968×（对 TP 路径），128 开反而慢（背靠背约 1.02×：mid 全收集的 SDMA 能量与 Down 重读激活，结构性）；「Down → RS」在 ds_dp4 大 M 没有同窗直测，只有对照 a8w4_ptpc（AG → 单卡 MoE → RS）的比值（4096 / 8192 为 0.535 / 0.482，含 kernel 本身的差别）与 Down 后单独求和时通信占 12–33%；mid 的 1×128 组量化、大行 tile Gate/Up、16 B 的 w2 见 [kernels.md 3.4 E](kernels.md#e-prefill-h-切)、[3.5 E](kernels.md#e-h-切的全收集与推送)，备选 Down 2×2 与跨层藏尾巴见 [3.5 F](kernels.md#f-未采用down-22ih-二维切)、[3.5 G](kernels.md#g-跨层moe-尾巴能否藏进下一层-gemm替身测量未采用) | `max_local_tokens` ≥ 256 的层每层每卡多存一份 w2（w2h，0.61 GB）；SDMA 与确定性排序多几次 launch；与 AR 不再逐位；只有建了 H 切的层能走（第 6 节） |
| DP 先量化后汇集（`quant_ag`），来源卡按卡号序求和；decode 档入口并进 Gate/Up（Pro DP8、DS DP4 M_r ≤ 2，[kernels.md 3.2 A](kernels.md#a-decode)）；DS DP4 stream 档 M_r 401–864 的行汇集并进 stream Gate/Up（入口只发首 1 KiB，余段由 Gate/Up 的推送 WG 边算边推，[3.2 B](kernels.md#b-stream)）；DS、Pro 的 DP prefill 的 shared 每卡用完整权重只算本卡 M_r 行、在侧流上与入口并行（本卡行由主流先量化一次；DS DP4 H 切档的 shared Down GEMM 等主流切完行 tile 才发、Y 前汇合），过了 decode 档入口直写消费者布局（prefill 档 16 个 WG，DS DP4 stream 档至多 64 个、每 WG 至少 4 行：min(64, ⌈M_r/4⌉) 个；`M_r` 16–864 的排序并进入口：路由先推，排序与 x 的推送重叠）；DS DP4 prefill 档（`M_r` ≥ 865）的 x 行由 SDMA 拷到各卡（H 切按 token 最小 routed expert 号的顺序发，Gate/Up 每项只等它要的行） | all-gather bf16 再各卡量化；排序单独一次 launch；RCCL reduce-scatter；shared 折叠（按 I 切、串在入口之后）；H 切档 shared Down GEMM 紧跟中间步（夹在 Gate/Up 与 Down 之间）；x 由 CU 远端写 | 字节减半、不重复量化：DP 约快 6%；decode 档再省一个 kernel 与拷贝：Pro DP8 M_r 1 / 2 0.922 / 0.956×；DS DP4 M_r 512 / 704 行边算边到：0.963–0.965 / 0.961–0.977×（Pro DP8 stream 档同法只快 1.3–2.9%，未开）；排序并进入口：DS DP4 `M_r` 16–512 0.977–0.994×；RCCL 逐跳 bf16 相加，不能逐位核对；shared 藏到入口下面：Pro DP8 M_r 1024–4096 0.88–0.93×、DS DP 1024–8192 0.93–0.95×；H 切档 Down GEMM 移出 Gate/Up 与 Down 之间：整次 −2.8 / −2.6 / −2.1%（M_r 2048 / 4096 / 8192，逐位不变，[kernels.md 3.6 B](kernels.md#b-本地)）；SDMA 不占 CU、每 GB 比 CU 远端写省约 0.1 J，Gate/Up 从排序后起步：DS DP4 M_r 2048–8192 bench 0.936–0.959×、背靠背 0.979–0.986×（同窗） | `max_local_tokens` 超过 2³¹ / (W·(H + 128))（DS 102300、Pro 36792）时入口缓冲超 32 位偏移，退回 bf16 all-gather；每卡每层多存完整 shared 权重（Pro 66 MB、DS 约 35 MB）、`set_weights` 成集体调用；stream 档多读权重反慢 2–7%，只在 prefill 档；SDMA 多 2 次 launch（主机下发约 +60–80 µs） |
| `w2h_only`（构造参数，默认 False；DS AR）：不建 TP 排法的 w2（fp4 码、指数差、通道因子）和只给 TP 档用的 shared Down 尾、stream 档 shared 预排，只建 H 切的 w2h（本卡 1280 行 × 各卡的 `I`，16 B 布局、K 按 1×128 组排，与 DS DP4 两种 H 切共读的同一种排法）与 shared w2 的本卡 1280 行 × 各卡切片，`set_weights` 因此是集体调用（各卡交换 w2 行与 shared w2 行）；decode 档（M ≤ 16，CUDA graph 捕获里也是：这种层还没有 stream 档）全走读 w2h 的整层单 kernel（`decode_fused_h_ar`：Gate/Up 把 f32 mid 推给 4 张卡，Down 算本卡 H/4 列 × K 的一片，出口按片收齐、拼列；mid 仍按每卡 576 片一行一个 scale 量化，[kernels.md 3.2 A 读 w2h 的整层单 kernel](kernels.md#读-w2h-的整层单-kernel)）；AR 的 M ≥ 17（stream / prefill 档，留给 M21）在任何集合操作前报 ValueError，ag_rs 层（留给 M22）与其他模型构造时报 ValueError | 留 TP 排法的 w2（默认构造仍是）；H 切两个 kernel（Gate/Up 推 mid → Down）；mid 按 1×128 组量化 | 用户的取舍是默认保留 TP w2、另加只用 w2h 的选项：目标是 sglang 的 ar、ag_rs 两个实例只存一份 w2h，省下 TP 排法的 w2（约 0.6 GB / 层 / 卡；ag_rs 层与 AR 的 stream / prefill 档由 M21 / M22 补，两实例共用一份由 `weights_from` 做到，第 2 节）；单 kernel 把多出的卡间同步（mid 全收集）藏在 Down 的权重读下，两个 kernel 的 H 切慢 2–7%；按片行 scale 才与默认构造逐位相同（1×128 组慢 1–5%、只在判据内） | 多一次卡间同步，对默认构造：bs 1 慢 2–5%（graph K 1.035、eager 1.049）、2–8 持平、12–16 慢 1–4%（第 4 节）；CUDA graph 里 13–16 仍走 decode 档，没有默认构造在捕获里换 stream 档的快 3–18%（M21 改回按捕获分界）；每卡多 9.4 MB 对称工作区；Down 等各卡推来的 mid、出口等同一 (列块, token) 的 4 片：不死锁靠派发顺序（第 6 节平台依赖）且这 4 片的 WG 编号相邻；与默认构造逐位相同的前提是没有 32-K 组的码比它在 w2h 那一行（4 片）的最大码低 11 以上而比本片的最大码低不到（那样 w2h 清零、TP 排法不清；随机权重不会，真实权重没有核对过）；显存：单层只省约 25 MB（每层每卡 1737.5 对 1762.3 MB）；sglang 的两个实例用 `weights_from` 共用一份（默认构造亦可），要省下 TP 排法的 w2，ag_rs 层也得只建 w2h（M22） |

## 4. 性能与精度

mf 指标：DS DP4 `M_r` 1–512 几何均值 ÷ 冻结基线（目标 1.02×；bench 改后以现行代码重新冻结，现为 1.0×）；对 hybrid-eval + shared 的未达项见来源表与第 6 节。

| 档（AR：M；DP：M_r） | MI308X 耗时 ÷ 对照（几何均值 0.897；测于修正对照副流之前，推断带侧流的档偏低；MTP 各行含旧 `TUNE` 下的 DS，现行 DS 未测） | MI308X 本实现最高 TB/s / TFLOPS（占峰值 5.3 TB/s、FP8 606 TFLOPS） | MI308X 对照同 case | MI300X 耗时 ÷ 对照（Qwen / MTP：旧 100 例冻结 3 次中位（之后 Qwen、MTP 的 ISA 没变），100 例几何均值 0.905，含旧 DS；Pro：上一冻结下的复核中位（逐 case 在提交 ffc3c0c7ca 的生成块），TP8 0.839、DP8 0.812；Flash：现行代码的 mf 复核中位（本节生成块），几何均值 TP4 0.808、DP4 0.705、graph 0.927） | MI300X 本实现最高 TB/s / TFLOPS（占峰值 5.3 TB/s、FP8 稠密 2614.9 TFLOPS / 占本机可达 4.55 TB/s、1135 TFLOPS；下面两个生成块的括号只算占峰值，TFLOPS 的分母不同：Flash 块 2614.9、旧 100 例块 1307.4，同一 TFLOPS 在旧块里占比是两倍） | MI300X 对照同 case | 主要收益来源 |
|---|---|---|---|---|---|---|---|
| Qwen decode：TP2 1–4、TP4 1–8 | 0.83–0.94 | 1.37（26%）/ 5.19（0.9%） | 1.19 / 4.89 | 0.84–0.94 | 1.58（30% / 35%）/ 5.53（0.2% / 0.5%） | 1.32 / 4.64 | 求和融进 Down，省掉单独的 all-reduce |
| MTP decode：1–4、DP 1 | 0.76–0.995 | 1.35（25%）/ 5.56（0.9%） | 1.17 / 4.85 | 0.83–0.95 | 1.42（27% / 31%）/ 6.07（0.2% / 0.5%） | 1.36 / 5.79 | 同上；DP 入口并进量化，出口免单独的 reduce-scatter |
| Qwen 流式 + all-reduce：TP2 8–256、TP4 16–128 | 0.79–1.001 | 2.32（44%）/ 44.0（7.3%） | 2.31 / 43.9 | 0.80–1.002 | 2.77（52% / 61%）/ 51.5（2.0% / 4.5%） | 2.52 / 51.5 | 与对照同路径：TP2 持平、TP4 更快；首例对照走 decode |
| moesum_lamport：MTP 8–1024、DP 2–16 | 0.77–0.99 | 2.70（51%，DS M128）/ 148（24%） | 2.61 / 135 | 0.52–0.91 | 2.89（55% / 64%）/ 188（7.2% / 17%） | 2.40 / 170 | 路由求和与跨卡求和合一，一趟往返 |
| reduce_flag：Qwen TP4 256、MTP DP 32–320 | 0.86–0.95 | 2.65（50%）/ 159（26%） | 2.51 / 144 | 0.77–0.87 | 2.74（52% / 60%）/ 228（8.7% / 20%） | 2.10 / 179 | 求和单独一个 kernel，未与 Down 重叠 |
| 流式 Down_tp：Qwen 512–2048、MTP 1152 / 1280 | 0.82–0.99 | 1.90（36%）/ 172（28%） | 1.76 / 142 | 0.85–1.16 | 1.96（37% / 43%）/ 225（8.6% / 20%） | 2.15 / 192 | 求和藏在后续列块的计算下 |
| Qwen prefill：TP2、TP4 ≥ 4096 | 0.83–0.91 | 0.63（12%）/ 231（38%） | 0.52 / 198 | 0.88–1.24 | 0.70（13% / 15%）/ 286（11% / 25%） | 0.69 / 253 | 同上；对照要原子加 Down 再 RCCL all-reduce |
| MTP prefill：≥ 2048、DP ≥ 512 | 0.77–0.90 | 1.49（28%）/ 297（49%，DS DP `M_r` 8192） | 1.29 / 254 | 0.76–1.03 | 1.07（20% / 24%）/ 359（14% / 32%） | 0.93 / 275 | 求和融进 Down_tp；DP 入口并进量化 |
| Flash decode：TP4 1–16、DP4 1–4（20.0–158.2 µs） | — | — | — | 0.406–0.994 | 2.69（51% / 59%）/ 12.7（0.5% / 1.1%） | 2.68 / 12.7 | 同 Pro decode 行：到 M16（DP `M_r` 4）全用混合 Down、权重非临时读；DP4 `M_r` ≤ 2 的入口并进 Gate/Up；TP4 M 2–6 整层单 kernel，Down 的权重读与 Gate/Up 重叠（M4 bench 是两 kernel 的 0.933–0.940×，3.2） |
| Flash decode `w2h_only`：TP4 1–16（只建 w2h 的层，同窗 ÷ 默认构造的 decode 档、不是 ÷ 对照；不在 mf 的 bench 里，仓库外的测量脚本测） | — | — | — | CUDA graph K / B / F（4 进程；K = 四次调用一图背靠背、B = 每次重放前对齐、F = 每次冲缓存）与 eager 的 bench 协议（3 进程），bs 1 / 2 / 3 / 4 / 6 / 8 / 12 / 16：K 1.035 / 1.001 / 0.989 / 0.998 / 0.997 / 0.995 / 1.022 / 1.044；B 0.970 / 1.020 / 0.994 / 1.005 / 1.003 / 1.002 / 1.009 / 1.016；F 1.017 / 1.000 / 0.990 / 0.995 / 1.000 / 0.995 / 1.002 / 1.017；eager 1.049 / 1.001 / 1.004 / 0.997 / 1.002 / 1.003 / 1.020 / 1.035 | — | — | 输出与默认构造逐位相同（M 1–16 × 4 组，普通与带屏蔽、补齐行）；bs 2–8 持平，bs 1 慢 2–5%（K 1.035、eager 1.049；B 快 3%），bs 12–16 慢 1–4%：多一跳卡间同步（Down 等各卡推来的 mid），各卡不对齐时露出来（[kernels.md 3.2 A 读 w2h 的整层单 kernel](kernels.md#读-w2h-的整层单-kernel)）；graph 的 13–16 比的是默认构造的 decode 档；默认构造在捕获里换 stream 档（快 3–18%，3.2），`w2h_only` 没有这一换；显存见 3.2 |
| Flash stream：TP4 32–2048、DP4 8–512（214–916 µs） | — | — | — | 0.722–0.985 | 3.76（71% / 83%）/ 307（12% / 27%） | 3.65 / 221 | TP4 M ≤ 512 与 DP4 `M_r` ≤ 25 走 moesum_lamport，DP4 26–255 走 reduce_flag、256–864 走 H 切（同窗对 TP 路径 `M_r` 512 bench 0.969 / 背靠背 0.968；bench 无例的 768 对 `Down_tp`（x 由 CU 远端写）bench 0.911×、背靠背 0.903×，同进程两臂交替），TP4 M1024–2048 走流式 Down_tp（10 × 512 列）；shared 全部并进 routed，不等侧流汇合；Gate/Up 读 16 B 布局的 w1，DP4 的 mid 在 Gate/Up 收尾量化；DP4 入口直写 64 个 WG，`M_r` 16–864 的排序并进入口（同窗 0.977–0.994×），401–864 入口只发行首 1 KiB、余段由 Gate/Up 边算边推（同窗对不并进 0.963–0.965×）：`M_r` 512 827 µs、2.23 TB/s（42% / 49%）/ 307 TFLOPS（12% / 27%），对照 1146 µs；DP4 `M_r` ≥ 65 的 routed 块 4 块一组落同一 XCD（偏斜路由下背靠背 0.973–0.975×，均匀 0.987–0.993×） |
| Flash prefill：TP4 ≥ 4096、DP4 ≥ 1024（1348–9197 µs） | — | — | — | 0.482–0.852 | 1.38（26% / 30%）/ 701（27% / 62%） | 0.98 / 338 | 求和融进 Down_tp（10 × 512 列、按 8 个 XCD 分块，求和 WG 的个数与位置按 M 分两档）；TP4 M ≥ 8192 的 shared Down 也并进 Down_tp；DP4 的 shared 本地化、在侧流上藏到入口下面（本卡行先量化），入口直写；DP4 `M_r` ≤ 2048 末列块的求和 WG 只放 64 + 32 个（其余 256 + 128），尾巴里少占 CU：`M_r` 1024 / 2048 快 0.4–2.3%（同卡交替复核）；DP4 prefill 档（`M_r` ≥ 865）的 x 由 SDMA 全收集，`Down_tp`（865–1408）用 4 wave Gate/Up；DP4 `M_r` ≥ 1409 换 H 切（3.1）：4096 / 8192 ÷ 对照 0.535 / 0.482，8192 达 701 TFLOPS；bench 无例的档界附近（同进程两臂交替，对「705 起 `Down_tp`、x 到 1023 由 CU 远端写、1025 起持久化 Gate/Up、1536 起 H 切」的分档，bench / 背靠背）：896 0.959 / 0.954×、960 0.959 / 0.957×（x 走 SDMA），1088 0.961 / 0.964×、1152 0.952 / 0.962×、1216 0.953 / 0.963×（4 wave Gate/Up；1280 也走它，bench 有例（÷ 对照 0.702），均匀路由下比 H 切慢 bench 5.0%、背靠背 0.6%，见第 3 节一览表），1535 0.917 / 0.949×（H 切）；H 切档 shared Down GEMM 等切行 tile 再发、Y 前汇合（3.2） |
| Flash graph：TP4 1–136（19.8–472.1 µs；sglang 的 decode 口径，计时见来源表） | — | — | — | 0.666–1.009 | 3.42（65% / 75%）/ 35.7（1.4% / 3.1%） | 3.30 / 34.4 | 选档同 eager 的 AR 行，只是捕获里 decode 到 M12（3.1）：M 1–8 走 decode 档（2、4 是整层单 kernel，M4 0.666），13 起走 stream 档（块 16，136 块 32）0.950–0.985；M2 慢 0.9%（冻结时 3 次都慢，中位 2.9%；对照是 decode 两个 kernel 加 custom all-reduce，原因未查）；M1 冻结 3 次 18.3–19.7 µs（同作业两遍差 ≤ 1.7%） |
| Pro decode：TP8 1–16、DP8 1–2（19.4–139.6 µs） | — | — | — | 0.61–0.89 | 2.81（53% / 62%）/ 13.6（0.5% / 1.2%） | 2.50 / 12.1 | 同 MTP decode 行；decode 到 M22（DP `M_r` 2）全用混合 Down、权重非临时读，DP8 的入口并进 Gate/Up：M1 的 Gate/Up 2.57 TB/s（48% / 56%），对照同一 kernel 1.18 TB/s（22% / 26%）；对照 M8 起换 stream |
| Pro stream：TP8 32–2048、DP8 4–256（218–808 µs） | — | — | — | 0.85–1.01 | 3.87（73% / 85%）/ 298（11% / 26%） | 3.61 / 272 | 同 Flash：TP8 M ≤ 832 与 DP8 `M_r` ≤ 9 走 moesum_lamport，DP8 更大走 reduce_flag，DP8 入口直写、免拷贝段；TP8 M833 起流式 Down_tp 块 64；M ≤ 256 与 ≥ 833（DP 按 W·M_r）的 shared 并进 routed：M1024 / 1280 与对照持平（1.009 / 1.002×；→ Gate/Up 改块 32） |
| Pro prefill：TP8 ≥ 4096、DP8 ≥ 512（1185–8646 µs） | — | — | — | 0.67–0.83 | 1.46（28% / 32%）/ 506（19% / 45%） | 1.09 / 339 | 求和融进 Down_tp（AR 14 个列块，求和 WG 的个数与位置按 M 分两档）；TP8 M ≥ 8192 的 shared Down 也并进 Down_tp；DP8 的 shared 本地化、在侧流上藏到入口下面（`M_r` ≤ 2048 本卡行先量化），入口直写 |

| 来源 | 实现与版本 | 怎么调、怎么计时 | 口径 |
|---|---|---|---|
| 对照 `a8w4_ptpc`（bench 每例首个 MF_REF，即 mf 表的对照列） | moe-a8w4-roofline M32（f495a13d7）的单卡 `flydsl_moe_a8w4_ptpc` | 从 `MEGA_TP_REF_SRC` 的固定树私有载入；AR 后接 all-reduce，DP 先 all-gather、再 reduce-scatter，三种都在 custom 与 RCCL 实测等耗时的点换 RCCL（按卡数取值，见 bench 注释）：Pro 的 all-reduce 从 M4096、all-gather 从 M_r 256、reduce-scatter 从 M_r 512 起走 RCCL；与本实现同进程逐次交替、同协议计时：每次调用前写 512 MiB 冲掉 L2 / MALL、对齐各卡，4 组输入轮换，30 次取中位、取最慢的卡；两实现的 shared 侧流在起池时紧跟主流各 launch 一次、各占一个硬件队列，并自检与主流并发（否则退出）；graph 例（`ds_layer_tp4_g<M>`）另一套：两实现依次各做一遍（本实现在前，先 `prepare`）、不交替，不同时持有两张图（同时持有让本实现 M1 慢 2–4%）：每组输入 eager 预热 3 轮，把 4 组输入（路由各不同）的 4 次调用捕获进一张图，重放 2 次预热、对齐各卡后再空跑 2 次，然后背靠背计时重放 120 次（不冲缓存、不空等、不对齐；30 次时窗中位差 3–9%，120 次 0.7–2.2%），每次重放取最慢的卡、取中位、÷ 4；判据同 eager 例，核最后一次重放的输出，之后释放图 | 同一份工作（含 shared），字节与 FLOPs 按本卡 I；它在各档自己选 kernel：decode 到 Qwen TP2 8、TP4 16，DS / MTP 8，DP 2；prefill 从 Qwen 4096、DS / MTP 2048、DP 512 起；Pro 的 H7168：它的 decode Gate/Up 支持 K % 512 == 0、却只放行 H ≤ 4096 与 5120，bench 载入后在内存里放行 7168（对照输出每次计时照样过判据），档界按它对其余 H ≥ 4096 的规则（decode 到 M7、不按 expert 去重；按 5120 的规则 M8 起去重，慢 1.34–1.41×，不取）：TP8 M1–7 decode、M8–2048 stream、≥ 4096 prefill，DP8（汇集后 M = 8·M_r）M_r ≤ 256 stream、≥ 512 prefill；它的耗时随 case 的先后顺序变（tp2_m32 约 6%）；graph 例的 FLOPs、字节同 eager 同 M 的例，对照同法捕获（custom all-reduce 走 copy-in），图里的选档同 eager |
| 额外对照（EP，只 DP 例；不进 mf 表；hybrid-eval + 同一份 shared 是任务目标的对照，逐档在仓库外判定）：#8530 有 Pro DP8（bench 内，在 a8w4_ptpc 之后打印）与 DS DP4（冻结 bench 只对 pro_dp8 跑 #8530，DS 由仓库外的测量脚本补测）；hybrid-eval 有 Pro DP8 与 DS DP4，不在 bench 里 | 都是 `MegaMoEGfx942` 的 EP a8w4，Pro DP8 对 EP8、DS DP4 对 EP4（TP 例各卡 token 相同，EP 没有对应，不测）：#8530 为 ROCm/aiter#8530（`tingqli:tq/mega-gfx942-dsv41` @ fca78a10d），bench 里 MF_REF 名 `mega_moe_gfx942_8530_ep8_noshared`；hybrid-eval 为 tingqli/aiter `tmp/mega-gfx942-hybrid-eval` @ 5377daea3 | 都以独立包名载入其树、内存里放行 Pro；同 token、同权重（每卡它的 E/W 个 expert，全 I）、同路由；与本实现同进程逐次交替、同协议计时；各条路径分别计时，每例取最快且过判据的（对它们偏有利）。改 bench 要换基线重新冻结，所以 bench 外的两项（hybrid-eval、DS 上的 #8530）由仓库外的测量脚本借冻结 bench 的进程池与计时协议另测，2 轮 × 30 次中位。#8530：从 `MEGA_TP_REF8530_SRC` 载入，main / small_M（M_r ≤ 128）/ large_M，选中：Pro M_r ≤ 128 small_M、256–512 main、≥ 1024 large_M；DS ≤ 128 small_M、256–2048 main、≥ 4096 large_M。hybrid-eval：路径 main / hybrid（main 加 large_M 的 256 行任务）/ small_M（一个 kernel 占满整卡），small_M 开到 M_r 256（它在 MI300X 的默认档界）：M_r ≤ 256 small_M，Pro 512–1024 与 DS 512–2048 main，更大 hybrid；x 按它默认的每 1×128 量化 | 任务目标的判定（现行代码，新机器，均匀路由，同窗两个进程合并，1024 为三个进程，`M_r` 1–512 为四个进程）：本实现 ÷（hybrid-eval 较快路径的实测 + 同一份 shared 链的单卡实测），bench / 背靠背：DS DP4 `M_r` 1–512（取 2 的幂）bench 0.415 / 0.513 / 0.710 / 0.800 / 0.775 / 0.809 / 0.853 / 0.904 / 0.923 / 1.005、背靠背 0.723 / 0.578 / 0.815 / 0.883 / 0.930 / 0.952 / 0.969 / 1.009 / 1.017 / 1.020，1024 1.065 / 1.053，2048 0.983 / 0.972，4096 1.020 / 0.995，8192 0.968 / 0.951（128–512 背靠背与 512 bench：功耗墙下每次调用的动态能量多 3.5–7.3%，128 去掉同步开销也只到 1.000，结构性；1024 两口径与 4096 bench：新机器空等 0.8–1 ms 后就限流；都列为已知差距，第 6 节；两种口径为什么会相反、新旧机器的定义见 [kernels.md 1.5](kernels.md#15-功耗墙与两种口径)）；Zipf 0.7 路由下都 ≤ 0.976（旧机器）。以下是更早的测量：不含 shared expert（约占 1/7 FLOPs；本实现含，比值对本实现偏严），TB/s、TFLOPS 各按自己的工作量；EP：每卡只算自己的 expert，token 按 expert 派发再收回；精度按它的量化点（x 与中间量每 1×128 一组，按每卡本地 expert 的全 I 分组；DS 每卡 I 576 不是 128 的倍数，不能按 TP 切片分）建的 FP32 参考核，判据同本实现，都过。EP 两项都测于 H 切之前（DS DP4 `M_r` ≥ 1409 未复测）。本实现 ÷ #8530：Pro DP8（复核中位，同卡 4 轮）几何均值 0.99×，M_r 1–32 快（0.66–0.94×），≥ 64 持平到慢（1.00–1.51×）；DS DP4 0.915×，M_r ≤ 256 快（0.62–0.97×），512–2048 持平（0.98–1.04×），4096 / 8192 慢（1.20 / 1.30×），M_r 8192 按各自工作量本实现 552 TFLOPS（21.1% / 48.6%）、#8530 614（23.5% / 54.1%）。本实现 ÷ hybrid-eval（M_r 取 1、2、4…）：Pro DP8 几何均值 1.035，M_r ≤ 32 快（0.65–0.95×）、≥ 64 慢（1.03–1.61×），逐个 0.655 / 0.760 / 0.867 / 0.809 / 0.869 / 0.949 / 1.034 / 1.126 / 1.217 / 1.266 / 1.261 / 1.485 / 1.606（到 4096）；DS DP4 0.949，≤ 128 快（0.62–0.96×）、256 持平（1.015）、≥ 512 慢（1.10–1.36×），逐个 0.616 / 0.668 / 0.844 / 0.850 / 0.850 / 0.858 / 0.911 / 0.962 / 1.015 / 1.175 / 1.135 / 1.100 / 1.268 / 1.355（到 8192）；小批本实现读权重快（Pro M_r 1：2.42 TB/s（46% / 53%）对它 1.50（28% / 33%）），大批它算得快（Pro M_r 4096：本实现 508 TFLOPS（19.4% / 44.8%）对它 699（26.7% / 61.6%）；DS 8192：552 对 640（24.5% / 56.4%）），快在 Down 的 K 是全 I、跨卡只搬路由行；#8530 ÷ hybrid-eval：Pro 1.046、DS 1.045（两个 EP 对照里 hybrid-eval 更强）。同口径（同一测量脚本，2 轮 × 30 次中位）：本实现去掉 shared（同权重建不含 shared 的层，Pro M_r ≥ 512、DS ≥ 8 有路径；其余档跳过 shared GEMM、只计时，慢 2–4%），hybrid-eval 的 x 改每 token 量化（比它默认的 1×128 快 1–5%），本实现 ÷ 它：Pro DP8 几何均值 1.125（stream 0.83–1.22×、prefill 1.26–1.72×），DS DP4 1.004（stream 0.80–1.11×、prefill 1.10–1.40×）；shared 只占本实现 0–8%（DP prefill 的 shared 在侧流上、藏在入口 all-gather 下）。大批差在两处：入口 all-gather 不与计算重叠（Pro M_r 4096：1024 µs 对它 99 µs，收 197 MiB，约 30 GB/s/链路，占可达 73%）；Down 的 K 只有 I/W（Down_tp 303 TFLOPS（11.6% / 26.7%）、HBM 6.77 GB，同例 Gate/Up 749（28.6% / 66%），它整层 777；Down 若到 Gate/Up 的效率，Pro M_r 4096 少 2131 µs、DS 8192 少 1588 µs）。中批两段通信露在外面（Pro M_r 256：入口 67 µs、出口求和 174 µs，GEMM 部分比它整个 kernel 少 91 µs）；小批本实现快在 EP 每卡选中的 expert 不均（M_r 1 时最忙卡是均值的 1.49–1.66×） |
| 逐 kernel（bench `--kernels`，手动开）：性能优化的衡量标准，以后的性能里程碑按它验收；配合 ATT（Advanced Thread Trace，rocprofv3 的指令级追踪）找瓶颈 | bench 的 `kernel_cost`：按 kernel 名前缀给 FLOPs、本卡 HBM 与 XGMI 字节（用该例实际路由；每个张量只算一次，是下界；集合通信、排序是近似） | 正常计时后两实现各再调 10 次（同协议），torch.profiler 设备时间线按空转 kernel 切出每次调用的 kernel，每个 kernel 取各卡中位里最慢的；打印 `MF_KERNEL` 行与每例一张表，不进 mf 表 | 每个 kernel 的 TFLOPS、TB/s（跨卡 kernel 另有 XGMI 每链路 GB/s）各给两个比：占 MI300X spec 峰值（FP8 稠密 2614.9 TFLOPS、HBM 5.3 TB/s）与占本机可达（FP8 GEMM 1135 TFLOPS、HBM 读 4.55 TB/s、XGMI 每链路 41.6 GB/s，本机实测，测法见 bench 注释；4 卡实测每链路 46，4 卡用例的 XGMI 占可达偏高约 11%）；Pro 各档最耗时的 kernel 见 [kernels.md 1.1](kernels.md#11-一次调用五步--三档) 折叠层 |
| 精度参考（判据里的 r） | 独立 FP32 torch 参考，不调被测 kernel：各卡算本卡 I 切片，跨卡求和 | 用例与 bench 的每次输出都核（graph 例核最后一次重放），容差见第 1 节 | mid 照路径量化：用例的 prefill 先舍入 bf16，prefill 的 H 切再按每卡 I 切片的 1×128 组（`bf16g`）；stream 档 H 切（Down 标签带 `_g128`）在 f32 上按同样的 1×128 组（`f32g`，不经 bf16）；bench 的两种 H 切同用例、其余按行（误差见第 5 节） |

<!-- mf:perf -->
基线来源（mf 记录）：12-13 14:31 冻结于提交 `272aaf3285`，bench 跑 3 次取中位数，GPU4,5,6,7，噪声 ±0.41%；bench 命令 `{task_dir}/venv/bin/python op_tests/multigpu_tests/test_mega_moe_tp_gfx942.py --cases ds_layer_tp4_m1 ds_layer_tp4_m2 ds_layer_tp4_m4 ds_layer_tp4_m8 ds_laye…`。对照实现与精度参考的来源见本节手写部分。

最近的性能里程碑 M24：相对冻结基线 1.002×，相对 M20 0.999×（mf 复核 V37：同卡 ABBA 4 对，GPU0,1,2,4，噪声 ±0.43%）。

<details><summary>逐 case（41 个，mf 生成）</summary>

| case | 基线 | 当前 | 累计加速 | 增量加速 | 对照 µs | 当前/对照 | 基线 TB/s | 当前 TB/s | 对照 TB/s | 基线 TFLOPS | 当前 TFLOPS | 对照 TFLOPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ds_dp4_m1 | 55.26 | 55.32 | 0.999× | 0.991× | 136.78 | 0.404 | 2.21 (41.7%) | 2.21 (41.7%) | 0.89 (16.9%) | 8.97 (0.3%) | 8.96 (0.3%) | 3.62 (0.1%) |
| ds_dp4_m2 | 88.75 | 89.09 | 0.997× | 0.999× | 184.75 | 0.483 | 2.52 (47.5%) | 2.51 (47.3%) | 1.21 (22.8%) | 11.2 (0.4%) | 11.1 (0.4%) | 5.36 (0.2%) |
| ds_dp4_m4 | 158.36 | 158.4 | 1.002× | 0.998× | 180.72 | 0.877 | 2.63 (49.6%) | 2.63 (49.5%) | 2.30 (43.4%) | 12.5 (0.5%) | 12.5 (0.5%) | 11.0 (0.4%) |
| ds_dp4_m8 | 218.33 | 217.83 | 1.002× | 1.009× | 251.73 | 0.865 | 3.31 (62.5%) | 3.32 (62.6%) | 2.87 (54.2%) | 18.2 (0.7%) | 18.2 (0.7%) | 15.7 (0.6%) |
| ds_dp4_m16 | 315.335 | 314.05 | 1.004× | 1.000× | 353.40 | 0.888 | 3.72 (70.2%) | 3.74 (70.5%) | 3.32 (62.7%) | 25.1 (1.0%) | 25.2 (1.0%) | 22.4 (0.9%) |
| ds_dp4_m32 | 431.665 | 428.9 | 1.006× | 1.000× | 460.47 | 0.932 | 3.70 (69.8%) | 3.72 (70.2%) | 3.47 (65.4%) | 36.7 (1.4%) | 37.0 (1.4%) | 34.4 (1.3%) |
| ds_dp4_m64 | 499.41 | 497.83 | 1.002× | 0.997× | 541.30 | 0.920 | 3.63 (68.5%) | 3.64 (68.7%) | 3.35 (63.2%) | 63.5 (2.4%) | 63.7 (2.4%) | 58.6 (2.2%) |
| ds_dp4_m128 | 550.13 | 552.695 | 0.994× | 0.996× | 602.14 | 0.918 | 3.34 (63.0%) | 3.33 (62.7%) | 3.05 (57.6%) | 115 (4.4%) | 115 (4.4%) | 105 (4.0%) |
| ds_dp4_m256 | 643.12 | 634.43 | 1.009× | 0.993× | 733.71 | 0.864 | 2.86 (54.0%) | 2.90 (54.7%) | 2.51 (47.3%) | 197 (7.5%) | 200 (7.6%) | 173 (6.6%) |
| ds_dp4_m512 | 835.66 | 827.645 | 1.010× | 1.012× | 1143.30 | 0.722 | 2.21 (41.7%) | 2.23 (42.1%) | 1.61 (30.5%) | 304 (11.6%) | 306 (11.7%) | 222 (8.5%) |
| ds_dp4_m1024 | 1353.55 | 1347.16 | 1.003× | 1.001× | 1887.37 | 0.714 | 1.37 (25.9%) | 1.38 (26.0%) | 0.98 (18.6%) | 375 (14.3%) | 377 (14.4%) | 269 (10.3%) |
| ds_dp4_m1280 | 1646.73 | 1649.31 | 0.998× | 0.993× | 2325.51 | 0.709 | 1.13 (21.3%) | 1.13 (21.3%) | 0.80 (15.1%) | 385 (14.7%) | 385 (14.7%) | 273 (10.4%) |
| ds_dp4_m2048 | 2067.36 | 2067.03 | 1.000× | 0.999× | 3310.49 | 0.625 | 0.91 (17.1%) | 0.91 (17.1%) | 0.57 (10.7%) | 491 (18.8%) | 491 (18.8%) | 307 (11.7%) |
| ds_dp4_m4096 | 3357.78 | 3340.3 | 1.002× | 1.010× | 6214.05 | 0.537 | 0.57 (10.8%) | 0.57 (10.8%) | 0.31 (5.8%) | 604 (23.1%) | 608 (23.2%) | 327 (12.5%) |
| ds_dp4_m8192 | 5790.81 | 5804.15 | 0.997× | 0.998× | 11992.13 | 0.483 | 0.35 (6.5%) | 0.35 (6.5%) | 0.17 (3.2%) | 701 (26.8%) | 699 (26.7%) | 338 (12.9%) |
| ds_layer_tp4_g1 | 19.745 | 19.79 | 0.999× | 0.996× | 20.07 | 0.984 | 1.91 (36.1%) | 1.91 (36.0%) | 1.88 (35.5%) | 6.27 (0.2%) | 6.26 (0.2%) | 6.17 (0.2%) |
| ds_layer_tp4_g2 | 29.82 | 29.78 | 1.002× | 0.999× | 29.48 | 1.012 | 2.22 (42.0%) | 2.23 (42.0%) | 2.25 (42.4%) | 8.31 (0.3%) | 8.32 (0.3%) | 8.40 (0.3%) |
| ds_layer_tp4_g4 | 46.355 | 46.54 | 0.996× | 0.992× | 68.59 | 0.677 | 2.59 (48.8%) | 2.58 (48.6%) | 1.75 (33.0%) | 10.7 (0.4%) | 10.6 (0.4%) | 7.22 (0.3%) |
| ds_layer_tp4_g8 | 86.37 | 87.33 | 0.990× | 0.994× | 94.94 | 0.922 | 2.61 (49.3%) | 2.59 (48.8%) | 2.38 (44.9%) | 11.5 (0.4%) | 11.3 (0.4%) | 10.4 (0.4%) |
| ds_layer_tp4_g13 | 118.245 | 119.945 | 0.983× | 1.002× | 126.14 | 0.952 | 2.97 (56.0%) | 2.92 (55.2%) | 2.78 (52.5%) | 13.6 (0.5%) | 13.4 (0.5%) | 12.8 (0.5%) |
| ds_layer_tp4_g16 | 132.915 | 133.67 | 0.992× | 0.995× | 140.04 | 0.954 | 3.20 (60.4%) | 3.18 (60.1%) | 3.04 (57.4%) | 14.9 (0.6%) | 14.8 (0.6%) | 14.2 (0.5%) |
| ds_layer_tp4_g32 | 217.945 | 218.1 | 0.999× | 0.996× | 223.19 | 0.977 | 3.30 (62.3%) | 3.30 (62.3%) | 3.22 (60.8%) | 18.2 (0.7%) | 18.2 (0.7%) | 17.8 (0.7%) |
| ds_layer_tp4_g64 | 341.345 | 345.5 | 0.990× | 0.997× | 348.43 | 0.993 | 3.40 (64.1%) | 3.35 (63.3%) | 3.33 (62.8%) | 23.2 (0.9%) | 22.9 (0.9%) | 22.8 (0.9%) |
| ds_layer_tp4_g136 | 476.68 | 476.865 | 1.000× | 1.000× | 488.79 | 0.976 | 3.43 (64.7%) | 3.43 (64.7%) | 3.34 (63.1%) | 35.3 (1.4%) | 35.3 (1.4%) | 34.5 (1.3%) |
| ds_layer_tp4_m1 | 20.01 | 19.96 | 1.003× | 1.015× | 30.17 | 0.663 | 1.89 (35.6%) | 1.89 (35.7%) | 1.25 (23.6%) | 6.19 (0.2%) | 6.21 (0.2%) | 4.11 (0.2%) |
| ds_layer_tp4_m2 | 29.36 | 29.44 | 0.997× | 0.998× | 45.87 | 0.642 | 2.26 (42.6%) | 2.25 (42.5%) | 1.45 (27.3%) | 8.44 (0.3%) | 8.41 (0.3%) | 5.40 (0.2%) |
| ds_layer_tp4_m4 | 48.54 | 48.885 | 0.995× | 0.987× | 110.74 | 0.443 | 2.47 (46.6%) | 2.45 (46.3%) | 1.08 (20.4%) | 10.2 (0.4%) | 10.1 (0.4%) | 4.47 (0.2%) |
| ds_layer_tp4_m8 | 86.135 | 86.39 | 0.998× | 0.997× | 163.08 | 0.531 | 2.62 (49.5%) | 2.61 (49.3%) | 1.38 (26.1%) | 11.5 (0.4%) | 11.5 (0.4%) | 6.08 (0.2%) |
| ds_layer_tp4_m16 | 154.5 | 154.74 | 0.998× | 1.000× | 158.94 | 0.975 | 2.76 (52.0%) | 2.75 (51.9%) | 2.68 (50.5%) | 12.8 (0.5%) | 12.8 (0.5%) | 12.5 (0.5%) |
| ds_layer_tp4_m32 | 208.98 | 209.41 | 0.999× | 1.001× | 224.36 | 0.934 | 3.44 (65.0%) | 3.44 (64.8%) | 3.21 (60.5%) | 19.0 (0.7%) | 18.9 (0.7%) | 17.7 (0.7%) |
| ds_layer_tp4_m64 | 307.11 | 306.46 | 1.002× | 0.999× | 324.29 | 0.944 | 3.77 (71.2%) | 3.78 (71.4%) | 3.57 (67.4%) | 25.8 (1.0%) | 25.9 (1.0%) | 24.4 (0.9%) |
| ds_layer_tp4_m128 | 418.03 | 417.655 | 1.002× | 1.001× | 434.75 | 0.961 | 3.79 (71.4%) | 3.79 (71.5%) | 3.64 (68.7%) | 37.9 (1.5%) | 38.0 (1.5%) | 36.5 (1.4%) |
| ds_layer_tp4_m256 | 498.44 | 498.1 | 1.001× | 1.003× | 519.26 | 0.959 | 3.64 (68.7%) | 3.64 (68.7%) | 3.49 (65.9%) | 63.6 (2.4%) | 63.7 (2.4%) | 61.1 (2.3%) |
| ds_layer_tp4_m512 | 574.75 | 574.19 | 1.001× | 1.003× | 586.45 | 0.979 | 3.21 (60.6%) | 3.21 (60.7%) | 3.15 (59.4%) | 110 (4.2%) | 110 (4.2%) | 108 (4.1%) |
| ds_layer_tp4_m1024 | 681.73 | 681.67 | 1.000× | 1.001× | 721.60 | 0.944 | 2.72 (51.4%) | 2.72 (51.4%) | 2.57 (48.5%) | 186 (7.1%) | 186 (7.1%) | 176 (6.7%) |
| ds_layer_tp4_m1280 | 749.46 | 747.23 | 1.001× | 1.002× | 796.01 | 0.939 | 2.48 (46.9%) | 2.49 (47.0%) | 2.34 (44.1%) | 212 (8.1%) | 212 (8.1%) | 199 (7.6%) |
| ds_layer_tp4_m2048 | 916.99 | 918.57 | 0.998× | 0.994× | 1136.62 | 0.808 | 2.05 (38.6%) | 2.04 (38.6%) | 1.65 (31.2%) | 277 (10.6%) | 276 (10.6%) | 223 (8.5%) |
| ds_layer_tp4_m4096 | 1529.69 | 1527.73 | 1.001× | 0.999× | 1793.12 | 0.852 | 1.25 (23.7%) | 1.26 (23.7%) | 1.07 (20.2%) | 332 (12.7%) | 332 (12.7%) | 283 (10.8%) |
| ds_layer_tp4_m8192 | 2617.74 | 2617.19 | 0.999× | 0.999× | 3156.53 | 0.829 | 0.77 (14.4%) | 0.77 (14.4%) | 0.63 (12.0%) | 388 (14.8%) | 388 (14.8%) | 321 (12.3%) |
| ds_layer_tp4_m16384 | 4786.35 | 4780.79 | 1.002× | 1.001× | 5775.16 | 0.828 | 0.45 (8.6%) | 0.45 (8.6%) | 0.38 (7.1%) | 424 (16.2%) | 424 (16.2%) | 351 (13.4%) |
| ds_layer_tp4_m32768 | 9202.48 | 9194.92 | 1.000× | 1.001× | 11712.84 | 0.785 | 0.27 (5.1%) | 0.27 (5.1%) | 0.21 (4.0%) | 441 (16.9%) | 441 (16.9%) | 347 (13.3%) |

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

| 基本功能：[test_mega_moe_tp_gfx942.py](../../../../../op_tests/multigpu_tests/test_mega_moe_tp_gfx942.py) `-m basic`（`commands.correctness`，62 例：37 种 last_path 各一例、Pro 的 14 种再各一例、sglang ar 实例的 3 种层各一例 + 两个空批 + 工作区垃圾 6 例；不足 4 卡全跳、不足 8 卡跳 Pro 行）；每例调两次（第二次用 int64 / bf16 的非连续路由视图写进 NaN 预填的 out），核路径、错误位、判据、各卡与两次逐位、padding 行为 0、out 原样返回 | 用例 | 结果（MI308X / MI300X） |
|---|---|---|
| decode 档 #1–#3：单槽 / 槽对、混合、整层单 kernel（DS AR M 2–6：M2 每 WG 一个 Gate/Up 任务；界下的 M1 仍两个 kernel）、读 w2h 的整层单 kernel（DS AR `w2h_only` 层，用例形状 `ds_w2h_tp4`：权重、输入、参考同 ds_layer_tp4，层多传 `w2h_only=True`，先用另一组权重建、再 `set_weights`（各卡重新交换 w2 行与 shared w2 行）；输出另比默认构造逐位相同，并核层不持有 TP 排法的 w2 与只给 TP 档用的 shared 数组）、DP 入口（MTP）与入口并进 Gate/Up（DS）；sglang 的 ar 实例（`max_local_tokens` 256：用例形状 `ds_ar256_tp4` 自建、`ds_borrow_tp4` 用 `weights_from` 借 ds_dp4 层、`ds_w2h_borrow_tp4` 借 `w2h_only` 层；输出另比 ds_layer_tp4 逐位相同，借来的层只持有出借方的权重张量）；两种整层单 kernel 在分配器空闲块填垃圾后再调同一批（落地区、出口槽与奇偶字是协议状态，同 decode 交换的收件箱，不填） | tp2_m1、m3；ds_layer_tp4_m1、m2；ds_w2h_tp4_m1；ds_borrow_tp4_m2、ds_w2h_borrow_tp4_m4；mtp_dp4_m1、ds_dp4_m1；test_workspace_garbage：ds_layer_tp4_m4、ds_w2h_tp4_m4 | 过（DS 未复测）/ 过 |
| stream 档 #4–#10：all-reduce、moesum_lamport、reduce_flag、流式 Down_tp，块 16 / 32 / 64；DS 的 shared 并进 routed（`_sh`）与 MTP 的侧流折叠各走一遍；DS DP4 的 mid 在 Gate/Up 收尾量化（`_q`），`M_r` 16 起排序并进入口（块 16 / 32），256 起 H 切（块 32 / 64：mid 按 1×128 组量化后全收集、Down 读 w2h 算 H/4 列的整个 K、token 和推给 home），401 起入口的行汇集并进 Gate/Up（`_ag`），routed 块按 XCD 4 块一组；DS 各档的 Gate/Up 读 16 B 布局的 w1（stream 块 16 带 shared 每 EU 6 个 wave）；只供 A/B 的 `TUNE` 开关 `dp_entry_sort`、`dp_stream_qout`、`dp_stream_hsplit` 关时没有用例 | tp2_m7、m410、m560、m1306；tp4_m205；ds_layer_tp4_m17、m65、m513、m833；ds_ar256_tp4_m1024；mtp_layer_tp4_m7、m513、m1025、m1195；ds_dp4_m5、m16、m17、m26、m256、m401；mtp_dp4_m2、m26、m129、m299 | 过（DS 未复测）/ 过 |
| prefill 档 #11、#12：prefill Down_tp（bf16 mid），DS M8192 的 shared Down 在 Down_tp 里算（8 B 布局）；DP 的 shared 折叠（MTP）与本地化（DS，本卡行先量化）；DS DP `M_r` ≤ 2048 的 Down_tp 末列块只放 64 + 32 个求和 WG；DS DP4 `Down_tp` 档的 x 由 SDMA 全收集、Gate/Up 前等齐（865：`Down_tp` 档全部如此，Gate/Up 为 4 wave 版）；DS DP4 的 H 切（x 按 token 最小 expert 号的顺序由 SDMA 全收集，大行 tile Gate/Up 按项等 x、取票、收尾按 1×128 组量化，确定性排序两次 launch，mid 全收集与推送，Down 合并组 scale，2 个列组按整轮分项（余数 0 的整轮随机输入走不到），最后一次 launch 加本卡与推来的和，侧流 shared Down GEMM 在切行 tile 之后发、最后一次 launch 前汇合（路径核先后）；BM 128、BM 256 各一例，参考的 mid 也按 1×128 组；只供 A/B 的模块常量 `HSPLIT_G128`、`HSPLIT_GU_LM`、`HSPLIT_XAG`、`HSPLIT_SH_LATE` 关时没有用例）；DP prefill 与 stream 档 H 切的持久缓冲与分配器空闲块填垃圾后再调同一批，输出逐位不变、无超时；空批不发 kernel | tp2_m2053；ds_layer_tp4_m2817、m8192；mtp_dp4_m342；ds_dp4_m865、m1409、m4097；test_workspace_garbage：ds_dp4_m865、m1536、m4097、m401；空批 tp4_m0、ds_dp4_m0 | 过（DS 未复测）/ 过 |
| Pro（8 卡）三档各路径：decode 混合、moesum_lamport（块 16 / 32）、reduce_flag（块 32 / 64）、流式（块 64）与 prefill Down_tp，stream 档的 shared 并进与折叠都有（折叠段的首行 TP8 M257、DP8 `M_r` 33，后者接 reduce_flag），Gate/Up 与 Down 都读 16 B 布局；shared 用 128×128 块 scale；TP8 M8192 的 shared Down 在 Down_tp 里算（M 不是 64 的倍数时 shared 任务的末块不满与补齐任务没有用例，只有单卡 kernel 实测）；DP8 decode 档入口并进 Gate/Up，过了 decode 档入口直写，prefill（M_r 353）的 shared 本地化、本卡行先量化 | pro_layer_tp8_m1、m23、m49、m257、m833、m3585、m8192；pro_dp8_m1、m3、m7、m10、m33、m201、m353 | 未跑 / 过 |
| 性能：同一文件 `python <文件> --cases <例>`（`commands.bench` 跑 Flash 41 例：eager 32 + CUDA graph 9；Pro 30 例同法另跑，不带 `--cases` 跑全部 140 例；每次计时都过判据与逐位检查（graph 例核最后一次重放；判据的 mid 参考：H 切按 1×128 组、同用例，11 组种子误差 3.38–4.14%·max\|ref\|，离 4.5% 至少 0.36 个百分点；按行参考时同样的种子 3.94–4.53%，种子 1527905550 在 4096 超线，所以 M13a 起 H 切改按 1×128 组；stream 档 H 切的 Down 标签带 `_g128` 时用 `f32g`（误差 ≤ 0.65%）；其余按行）；起池时先自检两实现的 shared 侧流都与主流并发，否则退出） | case | 结果（MI308X / MI300X） |
| 每个形状的全部分档：AR 的 M 取 1…32768、DP 的 M_r 取 1…8192（Pro 到 4096）的 2 的幂，另加档内的点（Qwen 与 DS 48、DS 与 Pro 1280、MTP 1152 / 1280、DS DP 12 / 1280（sglang 的补齐点）、MTP DP 320）；Pro DP8 另对照 #8530；Qwen TP4 的 prefill 档、Pro DP8 prefill `M_r` > 2048（Down_tp X / Y 换档、本卡行在侧流量化）与 DS DP4 `M_r` 1024（SDMA x 的界）只有这里的例（核判据与各卡逐位，不核路径）；DS TP4 另有 CUDA graph 口径 9 例（sglang 的 decode：M 1、2、4、8 是 decode 档，13、16、32、64、136 是捕获里的 stream 档；没有 128，取 sglang 的上限 136；计时见第 4 节来源表）；`w2h_only` 层没有例（它的代价表由仓库外的测量脚本测，第 4 节） | tp2_m*、tp4_m*（34）；ds_layer_tp4_m*、mtp_layer_tp4_m*（36）；ds_dp4_m*、mtp_dp4_m*（31）；pro_layer_tp8_m*（17）、pro_dp8_m*（13）；ds_layer_tp4_g*（9） | ÷ 对照 0.76–1.001，最高 2.70 TB/s、297 TFLOPS / 旧 100 例 ÷ 对照 0.62–1.24，最高 3.77 TB/s、440 TFLOPS；Pro ÷ 对照 0.61–1.01，最高 3.87 TB/s（73% / 85%）、506 TFLOPS（19% / 45%）；Flash（第 4 节生成块）eager ÷ 对照 0.406–0.994，最高 3.76 TB/s（71% / 83%）、701 TFLOPS（27% / 62%），graph ÷ 对照 0.666–1.009（MI300X 旧 100 例是冻结的 3 次中位，Pro 与 Flash 是复核中位；M32768 走到 shared Gate/Up 的分段）；`--kernels`（手动开，不在 `commands.bench` 里）跑过 Pro 30 例：每个 kernel 都有 FLOPs / 字节模型，无一项超本机可达（最高是 stream Gate/Up 读 HBM 96%、shared GEMM 的 FP8 71%、DP 入口 XGMI 85%），无副流时 kernel 时间之和等于设备跨度；例外是 DP8 prefill 档的本地 shared：模型把本卡 `x` 的行量化按全部 W·M_r 行计字节（报出的 TB/s 是实际的 8 倍），清 `loc` 末列的 fill 没建模；TP8 M ≥ 8192 的 `down_prefill_bm64_ar_sc` 按不带求和的 prefill Down 计（不含 shared Down 与跨卡求和，报出的 TFLOPS 偏低）；stream 档并进 shared 的 `_sh` kernel 按只有 routed 计（流式 Down_tp 的 `_ar_sh` 也不计跨卡求和，报出的偏低）；`gateup_decode_ag` 按 Gate/Up 计（不含入口的推与 XGMI），`quant_ag_pq` 按 `quant_ag` 计（多算读 `x`） |

| 其他覆盖：同一文件 `-m "not basic"`（`commands.verify_extra`，118 例） | 为什么前两类覆盖不了 | 用例 | 结果（MI308X / MI300X） |
|---|---|---|---|
| DS 其余 25 条（整层单 kernel 的 M3（每 WG 一个 Gate/Up 任务的末行）、M4 / M6（两个任务的首、末行）与界后的 M7；M12、M13（eager 都是 decode，graph 用例在这两批两侧换档）；各档末行 M16、2816，DP `M_r` 4、864（stream 档 H 切的 R54；704 / 705 是 R44 的两侧，在建了 H 切的层上同走 stream H 切，不建 H 切的层见容量一行）；DP `M_r` 193；DP 入口并进的末行与下一行 `M_r` 2 / 3；stream 档 shared 全并进，原折叠段两端 M257 / 512、DP `M_r` 65 / 128；H 切过了基本功能那一例（1409）的 `M_r` 1536、2049（`dp_shared_preq` 第一档之后）、几个界的下侧 2048 与 4096（BM 128）与 1535（与 1536 是 M16 之前的界两侧），之后紧接 `Down_tp` 档的首末两例 865 / 1408（`dp_hsplit` 的界）：同一层从 H 切换回 `Down_tp`）、`w2h_only` 其余 6 条（M2 / 3、8 / 9：每 WG 一个 / 两个 Gate/Up 任务的交界；M4；decode 档末行 M16；每行另比默认构造逐位相同）、sglang ar 实例其余 7 条（借 ds_dp4 层的 M1 / 13 / 17 / 136 / 1024，借 `w2h_only` 层的 M1 / 16：借来的权重走 decode、stream、流式 Down_tp 各档，与出借方的调用穿插）、MTP 其余 2 条、Pro 其余 17 条路径行（TP8 M5、M48（与 M23 同路径）、M1025、M1793（与 M833 同路径）；各档末行 TP8 M22、3584，DP8 `M_r` 2、6（与 3 同路径）、200、352，档界含端点；shared 并进 / 折叠的交界 TP8 M256 / 832，DP8 `M_r` 32 / 104 / 105（按 W·M_r）；持久化 Gate/Up：TP8 M16384（带 C_s）、DP8 `M_r` 2048）；MTP AR 层与 `w2h_only` 层都先用另一组权重建好、再 `set_weights`；层的卡数等于池的卡数时用默认组建（4 卡池是 MTP AR，8 卡池换成基本功能里的 Pro AR）；Qwen、MTP 的分派交界只测上侧（DS、Pro 两侧都测） | 路径同基本功能行；bench 不核路径与区间端点、不比两次调用，也不建 `w2h_only` 层；DP8 `M_r` 2048 的持久化 Gate/Up 与 4 wave 版同标签，Pro 的基本功能只走到 4 wave 版 | test_basic 的 DS（25）、`w2h_only`（6：ds_w2h_tp4 的 M2、3、4、8、9、16）、sglang ar 实例（7）、MTP（2）、Pro（17）非 basic 行 | MTP 过，DS、Pro 未跑 / 过 |
| Qwen TP4 自己的 kernel 与上限：块 32 / 64 的起点（kernel 按 TP4 的形状另编）、stream 上限 R56 的交界 M2611（2612 起 prefill）；TP2 大 M 的 #11（M9999）：持久化 Gate/Up，gather 每 WG 4 个 item，末个 WG 与末个 token tile 不满 | 基本功能每条路径只取 TP2 一例（#11 是 M2053：4 wave 版、每 WG 1 个 item）；bench 只有 2 的幂（都整除），不核路径、不比两次调用，M2053–2611 无 case | test_basic 的 tp4_m560、m1306、m2611，tp2_m9999 | 过 / 过 |
| 表外形状与非法配置、权重、参数在首个集合操作前报错，之后仍算对；128×128 块 scale：行列不是 128 的倍数、与 32×32 块混用、形状两种都不是；`w2h_only` 的 ag_rs 层、Qwen 层与 M17 的批；`weights_from`：既不给权重也不借、既给又借、借的不是开着的实例、另一层 / 组 / 卡 / `w2h_only`，出借方没有本层要读的权重（ag_rs 借 ar；`max_local_tokens` 2048 的 ar 借 ag_rs：最大批恰到 8192 行，缺 shared Down 尾）；E8M0 码 255 只在 w2 scale 末个 expert（分块检查的末块） | 只建表内形状、只传合法参数 | test_rejected_arguments（43 种） | 过 / 过 |
| 借来的权重归借方：另建一个 ds_dp4 层借给 ar 256 层，出借方换一组权重（之后两者不再共用张量）、再 `close`，借方 M2（整层单 kernel）与 M17（stream 档）的输出始终与自建权重的层逐位相同 | 用例的层只设一次权重、从不关；bench 不建借权重的层 | test_borrowed_weights_outlive_lender | 未跑 / 过 |
| CUDA graph 捕获、两组输入重放：AR 7 个出口（不含 reduce_flag；DS M2 / M4 是整层单 kernel，每 WG 一个 / 两个 Gate/Up 任务，奇偶字跨调用沿用），DS AR 的 M12 / 13（捕获里 decode 档的末批与 stream 档的首批，`decode_max_m_graph`；13 捕获的路径与 eager 不同，按表 `GRAPH_PATH` 核），`w2h_only` 层 M1 / M4 / M16（读 w2h 的整层单 kernel，每 WG 一个 / 两个 / 一个 Gate/Up 任务，落地区、出口槽与奇偶跨调用沿用；16 在捕获里仍走 decode 档，`prepare` 也不另跑 stream 档）、sglang ar 实例（借 ds_dp4 层的权重）M2 / 13、DP 7 例（不含 moesum_lamport 出口；DS `M_r` 865 含侧流上的本地 shared；`M_r` 128 的排序并进入口与 Gate/Up 收尾量化，到达计数跨调用沿用；256 与 401 / 864 的 stream H 切，块 32 / 64，按 1×128 组量化的到达计数跨调用沿用，后者 Gate/Up 推行、按设备上的 epoch 等旗）；Pro AR 4 个出口（5 例，M5 与 M1 同是混合 decode 出口）、DP 2 例（M_r 353 同）；DS `M_r` 2049 的 H 切（SDMA 包由 kernel 写、敲门铃）与 1408 的 `Down_tp`（x 由 SDMA 全收集、发包的 kernel 自己推进 epoch）；两种 H 切各用一层捕获它的首个 H 切批次（`max_local_tokens` 2049 先捕获 1408 再 2049，256 先 128 再 256）：没在捕获外跑过时各卡在集合操作之前报错，`prepare` 后再捕获，两张图都对；每例重放后再 eager 调一次：路径同基本功能，输出与重放逐位相同（Qwen 流式与 `GRAPH_PATH` 的批除外）；DS AR M13–16 不经 `prepare` 直接捕获（捕获里第一次跑 stream 档）与 `reset()` 后重放没有用例（池里 kernel 已编译、工作区已建，只在仓库外测过） | 都是 eager；H 切的缓冲在第一次 H 切批次才建；DS AR 的档界在捕获里另取（`w2h_only` 层不另取） | test_cuda_graph（32） | 过（无 Pro，DS 未复测）/ 过 |
| 晚到 0.5 s 仍对；缺席时超时置错误位、报错，`reset()` 恢复；Pro 5 个出口；DS M4 的整层单 kernel（Down 的交换；Down 等本卡 mid 的超时要派发顺序失效才走得到，没有用例）；`w2h_only` 层 M4（Down 等各卡推来的 mid、出口等各卡的片）；DS `M_r` 401 的 Gate/Up 等推来的行段、256 的 stream H 切（入口排序等路由旗、Down 等段旗、Y 等推送旗）、DS `M_r` 2049 的 H 切（Gate/Up 按项等 x 的旗、全收集的段旗与推送的旗）、1408 的 `Down_tp` 等 SDMA 送来的 x（都置入口错误位） | 各卡同时启动、不超时 | test_peer_waits_and_timeouts（16） | 过（无 Pro，DS 未复测）/ 过 |
| mid 量化的精度：bf16 mid 误差 ≤ 按行量化 f32 的 1.05 倍（TP2 M4096）；H 切的 1×128 参考误差不大于按行（DS DP4 `M_r` 2049：相对 L2 1.39% 对 1.55%），shared 关时层的输出离 1×128 参考比离按行参考近 10 倍以上（calc_diff 3.9e-6 对 4.3e-4）；stream 档 H 切（`M_r` 512，shared 开）离 `f32g` 参考比离按行参考近 10 倍以上（2.8e-6 对 4.3e-4）；未覆盖：1×128 的极小 amax、非有限输入（随机输入走不到） | 参考与 kernel 同舍入、同分组，容差看不出，也放得过两种量化 | test_mid_precision_guard、test_hsplit_g128_precision_guard | 过 / 过；H 切：未跑 / 过 |
| H 切的 2 GiB 上限与不可达：`max_local_tokens` 让 route_sum 的 [行, H/4] 或落地槽超 32 位偏移（DS DP4 每卡 33947 起）时建层整层不建 H 切：prefill 留 `Down_tp`（`M_r` 2049 的 Gate/Up 是持久化版、705 是 4 wave 版：两版同标签、输出逐位相同，`dp_gateup_persist` 的界 1695 / 1696 用例分不出），stream 档留 TP 路径、上限仍是 R44（`M_r` 401：非确定性排序并进入口 + 流式 `Down_tp`；705：`Down_tp`，x 走 SDMA），都仍算对（只测超界一侧；判据的参考按该层自己走的路径选）；它、到不了 H 切的层（1408）与到得了但还没走过 H 切的层（2049）走 SDMA x 时工作区只多队列与旗区（< 1 MiB，不建落地槽；前两种层的 graph 与超时后 reset 没有用例，kernel 与参数同 1408 行；它的 stream 档的 graph 与超时也没有，协议同 128 / 401 的例）；三种层设权重时建的 H 切 w2 分别是：无、w2h、w2h（两种 H 切共读这一份；TP 路径的 w2 独占自己的 storage，w2h 的 fp4 码与 TP 路径的一样多，按 storage 核）；`max_local_tokens` 255 的层不建（stream 批 `M_r` 193 走原路径），256 的层建 w2h、它的 stream 档 H 切批（`M_r` 256）不建大 M 的落地槽 | 用例与 bench 都用默认的 `max_local_tokens`（8192），到不了；多存几份 w2 不改输出，判据看不出 | test_hsplit_capacity_falls_back（5 种层） | 未跑 / 过 |
| DP 的逐位规则（DS、MTP 4 卡，Pro 8 卡）：M_r 1 / 4 / 32（DS 1 / 5 / 32 / 128；decode 档只到 M_r 1，第 6 节）与 AR 相同，M_r > 1 的输入带极端值行（±0、次正规数、±inf、NaN、FP8 平局），输出非有限的行不比（DS、Pro 的 M_r 1 是入口并进 Gate/Up 的版本，DS 的 128 是块 32 按 XCD 分组、入口 32 个 WG（上限 64）并进排序、Gate/Up 收尾量化的版本；Pro 另有 M_r 33：DP 折叠 shared + reduce_flag 对 AR 折叠 + moesum_lamport，M_r 128：DP 块 32 + reduce_flag 对 AR 块 64 + 流式 Down_tp；其余 stream 点 shared 并进）；MTP 的 prefill（M_r 342，shared 折叠）核 home 卡按卡号序相加、只舍入一次；DS M_r 865、Pro 353 的 shared 只在 home 卡算，输出与各卡 partial 之和按 FP32 参考判；DS M_r 401 / 704（stream 档 H 切）与 2049（H 切）同判，它们每次 set_weights 都重新交换 w2（两种 H 切共读的 w2h）；DS AR 的整层单 kernel（M 2 / 3 每 WG 一个、4 / 6 两个 Gate/Up 任务，两组输入）与同批改走两个 kernel 的输出逐位相同（DP 规则只走到 AR M4） | 容差放过别的量化、求和序与不逐位的实现 | test_dp_entry_and_sum_order（3）、test_decode_fused_bitwise | 过（无 Pro；DS、MTP 行未复测，整层单 kernel 未跑）/ 过 |
| 未覆盖：AR 的 RCCL 回退、DP 入口的 bf16 回退、真实权重精度、多 stream 并发、各卡 M_r 不同、32 位偏移报错、建工作区出错清理、shared Down 过 65536 行分段、逐 kernel 模型；借权重只测 DS 的 ar 借 ag_rs / ar（sglang 的用法，ag_rs 借 ag_rs 与其他模型没有）；分块转换的显存与碎片、没有 `torch.cuda.MemPool` 时退回默认池（判据看不出，池里各用例共用分配器，只在仓库外实测） | — | — | — |

## 6. 风险与待定

- 性能余量：对 hybrid-eval + shared，`M_r` 128–512 背靠背、512 bench 与 1024、4096 慢 0.5–6.5%（新机器，原因见第 4 节）→ 用户定为已知差距；Pro DP 大批慢于 EP。
- w2h 的显存：H 切的层每层每卡多 0.61 GB、工作区 0.7 GB → 紧时 256–1408 的层关 `dp_stream_hsplit`；`w2h_only` 单层只省 25 MB → ag_rs 层只建 w2h（M22）。
- 代表性：`TUNE` 不分设备（DS、Pro 按 MI300X，余按 MI308X 拟合）；用例与 bench 只用均匀路由；H 切上界 864 没兼顾偏斜（Zipf 下走 Down_tp 快至多 5.4%）→ 复测或按设备分行。
- ±inf 输入：decode 档对 x 全为 ±inf 的行出有限值（不传播 inf），DP 与 AR 还不同（差到 1410，quant_ag 版同）；有限行逐位相同，只涉非法输入 → 定语义后补 DP decode 逐位用例。
- 平台依赖：跨卡等待与整层单 kernel 不卡死靠各 XCD 内按 WG 编号派发（后者另靠 Gate/Up 不等），失效即超时报错；launcher 靠 FlyDSL 0.5.3 内部实现 → 换卡、升级时复跑超时用例、核对 ISA。

## 7. 代码与文档索引

| 层 | 代码 | 职责与入口 |
|---|---|---|
| TP 层 | [mega_moe_tp_gfx942.py](../../mega_moe_tp_gfx942.py) | 建层查白名单；分档表 `TUNE`；每次调用先校验参数（两种模式同一份），DP 先发入口 kernel，再按 M 与 R 选档、依次发各档 kernel（无 host 同步，可被 CUDA graph 捕获）；docstring 写接口约定与报错清单 |
| 权重 | [weights.py](weights.py) | 层把 MegaMoeTP 布局的权重交给它，按 expert 分块反 shuffle、转成私有 A8W4 布局（只转一次；每块 16 MiB 的 fp4 码，临时量在私有分配器池里、转完还给设备（构造峰值只比建完多约 120 MB，不留缓存碎片），H 切的 w2h 也逐块 all-to-all 再转；Pro 的 w1、w2 与 DS 的 w1 转成 16 B 布局，[kernels.md 2.1](kernels.md#21-权重格式与解码)）；DS DP 与 Pro DP8 另把各卡的 shared 切片拼成完整权重（层在 `set_weights` 里 all-gather，[kernels.md 3.6 B](kernels.md#b-本地)）；Pro、DS 的 AR 层（批到得了 `shared_in_downtp_min_m` 的）另把 shared w2 按 Down_tp 读的顺序接在 w2 的 scale 之后（DS 按 8 B 布局，[kernels.md 3.6 A](kernels.md#a-折叠)）；DS、Pro 另把 shared 的 FP8 权重按 routed 解码后的顺序预排一份，给 stream 档并进用（[kernels.md 3.6 C](kernels.md#c-并进-routedstream-档)） |
| kernel | [decode.py](decode.py)、[stream.py](stream.py)、[prefill.py](prefill.py)、[gateup_lm.py](gateup_lm.py)；[down_tp.py](down_tp.py)、[down_lm.py](down_lm.py)；[cross_rank.py](cross_rank.py)、[midag.py](midag.py)、[hsplit.py](hsplit.py)；[common.py](common.py) | 按档分文件：各档的 kernel（带求和的 Down 的计算体也在本档文件里；stream 档 H 切的 Down 在 stream.py，[kernels.md 3.5 E2](kernels.md#e2-stream-档的-h-切)），H 切的大行 tile Gate/Up；Down_tp 的求和角色与其后的 gather / wait，H 切的大行 tile Down；moesum_lamport、reduce_flag 与 DP 入口，H 切的 x 与 mid 的 SDMA 全收集、推送、行 tile、token 求和与最后一次求和（[kernels.md 3.4 E](kernels.md#e-prefill-h-切)、[3.5 E](kernels.md#e-h-切的全收集与推送)）；各档共用的原语、launcher 工厂与 mid kernel（`row_quant_fp8`、shared 的 mid）；源码只留调用契约与关键不变量，怎么排、为什么、实测见 [kernels.md](kernels.md) |
| 主机侧 | [host.py](host.py)、[sdma.py](sdma.py) | 同组实例共享的 hipIpc 对称工作区（含 H 切的落地槽（stream 版在细粒度内存）、x 的行表与需求表；它们与 SDMA 队列在第一次用到时集体分配，在 CUDA graph 捕获里报错；整层单 kernel 的 mid 落地区与奇偶字在建层时建，读 w2h 的另有出口槽）、custom all-reduce / RCCL 通信器；H 切的用户态 SDMA 队列（主机建队列，包由 kernel 写） |

<!-- mf:roadmap -->
- M2 ✅ 已推送 · 分析 · 分析：Down 2×2（I×H 二维切）层内原型评估——未采用；层内时间线、A… · 预期 1× · [提交](https://github.com/luocheng25/aiter/commit/2101aa9f51e3dbe84060643a8806d80bb4d0cba5)
- M3 ✅ 已推送 · 分析 · 分析：跨层替身——DP4 大批量 MoE 尾巴（Down_tp 计算结束后的 … · 预期 1× · [提交](https://github.com/luocheng25/aiter/commit/2e71b6606b4244358055afae68e416ad7ab6af55)
- M4 ✅ 已推送 · 维护 · ds_dp4 prefill 档末列块 X / Y WG 数（NXT / NY… · 1.009× 对 M3（预期 1.009×） · [提交](https://github.com/luocheng25/aiter/commit/04c62e49020eaf53a018d041464102c11d438328)
- M5 ✅ 已推送 · 性能 · ds_dp4 prefill 档 Down 按 H 切（1×4）：GateUp… · 1.025× 对 M4（预期 1.08×） · [提交](https://github.com/luocheng25/aiter/commit/56f7c880ab1c56460a90bc309f8198f884382649)
- M6 ✅ 已推送 · 性能 · ds_dp4 prefill 档 GateUp 与 H 切流水线：DS w1 … · 1.033× 对 M5（预期 1.03×） · [提交](https://github.com/luocheng25/aiter/commit/6df8b82e293175f7b848d498efeea9fe82fe8a46)
- M7 ✅ 已推送 · 性能 · ds_dp4 prefill 档累积（用户 12-12 00:40：bench… · 1.069× 对 M6（预期 1.06×） · [提交](https://github.com/luocheng25/aiter/commit/7514d9211d8ec442e425b56ff55a80f594eb8a3a)
- M8 ✅ 已推送 · 维护 · 扩到全部 ds_dp4 小 M（M_r 1–512）：① mid 量化并进 G… · 1.013× 对 M13a（预期 1.02×） · [提交](https://github.com/luocheng25/aiter/commit/117d41fb672808ac7b521c94a7253eec1482177b)
- M9 ✖ 放弃 · 性能 · 降每次调用能量（P13 排序）：① GateUp 的 x 重复读（同一行块的列… · 预期 1.02×
- M10 ✖ 放弃 · 性能 · （并入 M7）H 切档尾巴：Y c0 压到 c41 下、route_sum c… · 预期 1.01×
- M11 ✖ 放弃 · 性能 · 1024 / 2048 档：新 GateUp + 入口流水后重评 2048（及… · 预期 1.04×
- M12 ✖ 放弃 · 分析 · 扩到全部 ds_dp4：测 hybrid-eval 小 M 路径（small_… · 预期 1×
- M13 ✅ 已推送 · 维护 · ds_dp4 H 切档 shared 链移出关键路径（L36 A70：shar… · 1.015× 对 M7（预期 1.01×） · [提交](https://github.com/luocheng25/aiter/commit/e586eae5d06fdaf29c3eb2d6e040bac797ee98f8)
- M13a ✅ 已推送 · 维护 · bench 正确性参考与 kernel 量化一致：H 切路径（down_lm、… · [提交](https://github.com/luocheng25/aiter/commit/5bacca05a23e9131ae8443bdf1440ec9c3e96fff)
- M14 ✅ 已推送 · 维护 · 显存与清理（L34 报告的后续项）：w2h 只给能到达 H 切的层建（大 M … · 1.000× 对 M8 · [提交](https://github.com/luocheng25/aiter/commit/a4f9dcc107cac62650793c092875f459e5ecd6b9)
- M14a ✅ 已推送 · 维护 · 听讲 tb1 未过后的文档修订：README 加 ds_dp4 按 M_r 一… · 预期 1× · [提交](https://github.com/luocheng25/aiter/commit/bf39016f0a72cf9a4333c32f88d4b4516b1a461d)
- M14b ✅ 已推送 · 维护 · 听讲 tb2 未过后的第二轮文档修订：入口文档补 M7 分界、判据算式与 DP… · 预期 1× · [提交](https://github.com/luocheng25/aiter/commit/3a5a2b41499fad4923efb020bb727b0d6e58f8ee)
- M14c ✅ 已推送 · 维护 · 听讲 tb3 通过后的补充小修：kernels.md 标测量所在机器、对照代号… · 预期 1× · [提交](https://github.com/luocheng25/aiter/commit/9b48631c46c91a04061a82e428460cb12a2f805a)
- M15 ✅ 已推送 · 维护 · stream 档 H 切的 w2s 本卡那一片改读本卡 TP w2：w2s 只… · 0.997× 对 M14c（预期 1×） · [提交](https://github.com/luocheng25/aiter/commit/b880d140784785622de247743a5f5742a57fdcb0)
- M16 ✅ 已推送 · 维护 · ds_dp4 705–1535 分档重调（P24）：705–~960 走 st… · 1.000× 对 M15（预期 1×） · [提交](https://github.com/luocheng25/aiter/commit/2b628bb13edd7ca8bb71bebb9f2e8937c7c393a3)
- M18 ✅ 已推送 · 维护 · decode 档整层单 kernel（TP 排法，数值逐位不变）：Gate/U… · 0.999× 对 M16（预期 1×） · [提交](https://github.com/luocheng25/aiter/commit/7781b581f45b723b650d31007384115a3390e9a5)
- M16a ✅ 已推送 · 维护 · bench 契约变更：stream 档 H 切带 _g128 标签的 Down… · 预期 1× · [提交](https://github.com/luocheng25/aiter/commit/dd56d7e6711ee99c042fd6ae99419278733e9444)
- M17 ✅ 已推送 · 维护 · stream 档 H 切改读 w2h（P25 上线）：Gate/Up 收尾 m… · 1.003× 对 M16a（预期 1×） · [提交](https://github.com/luocheng25/aiter/commit/8de61be599a0504cc7ed70def4a4d11b4dbc0e30)
- M19 ✅ 已推送 · 维护 · ds_layer_tp4 decode / stream 分界按 CUDA g… · 1.000× 对 M18（预期 1×） · [提交](https://github.com/luocheng25/aiter/commit/82f886d4bfcb18a86b6b1af2e708fc9f45d6ed4e)
- M20 ✅ 已推送 · 维护 · 「只用 w2h」构造选项（一）：构造参数打开后不建 TP w2、只建 16 B… · 0.998× 对 M17（预期 1×） · [提交](https://github.com/luocheng25/aiter/commit/3e9a84c08b608acee95887d36f16d8d0db991c41)
- M21 · 暂定 · 维护 · 「只用 w2h」构造选项（二）：ar 层 stream 档及更大 M 读 w2… · 预期 1×
- M22 · 暂定 · 维护 · 「只用 w2h」构造选项（三）：ag_rs 层全档读 w2h——DP deco… · 预期 1×
- M23 ✅ 已推送 · 维护 · 大 M H 切下沿按均匀与 z07 偏斜重定：M16 的 1249 在 DS … · 0.997× 对 M19（预期 1×） · [提交](https://github.com/luocheng25/aiter/commit/b1c80eb4422668abd981349d2ffa7333bcca0c7e)
- M24 ✅ 本提交 · 维护 · w2h 分块转换与两实例共用权重：w2h 按 expert 分块 all-to… · 0.999× 对 M20（预期 1×）

下一步（本提交的承诺）：M22 「只用 w2h」构造选项（三）：ag_rs 层全档读 w2h——DP decode（M_r 1–4，H 切整层单 kernel 的 DP 版）、stream 小档 5–255（M17 的 G128 stream H 切下延）、865–1408（只用 w2h 时改走 H 切），代价按均匀与 z07 逐档实测；M21 「只用 w2h」构造选项（二）：ar 层 stream 档及更大 M 读 w2h（P27 cr1：Gate/Up 收尾 CU 远端写 mid、按 route 落地、cat 出口），代价逐档实测

<!-- /mf:roadmap -->
