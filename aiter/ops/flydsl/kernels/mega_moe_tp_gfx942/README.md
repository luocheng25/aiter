# mega_moe_tp_gfx942（gfx942 TP MoE 层：FP8 激活（按 token）× MXFP4 routed + FP8 shared expert，all-reduce 与 DP（ag_rs）两种模式）：设计说明
<!-- mf:summary -->
> 由 mf 生成（12-02 15:10）· 目标：从 mega-tp-a8w4-roofline-M7（d77ffa0ea6）出发，推送到同一分支：① TP 用到的 A8W4 kernel 与 op 逻辑搬进 TP 目录，删除单卡专用入口/路径/用例/文档，moe_gemm_2stage 与 fused_moe / flydsl 导出恢复上游原样（维护型，逐例不回退，TP kernel ISA 不变）；② 移植 roofline M32（f495a13d7）的 bf16 中间结果到 Down_tp，Qwen prefill 8 例 ≥1.015×，探索 DS prefill；66 例逐例不回退；M30 原子收尾不做（1.002× 相对冻结基线）· 已完成 1 个里程碑（含本提交 M1a） · 最佳累计 — · 下一步：M1 A8W4 kernel 与 op 搬进 kernels/mega_moe_tp_gfx942/a8w4/，撤回 fused_moe 与导出，删单卡用例；之后：M2 删单卡专用代码：公共入口、tile 选项、fused_moe 路由与 WEIGHT_TAG（暂定）；M2b 删单卡计量（recording_launches / KernelLaunch / _Cost）（暂定）；M3a TP 用例精度参考按派发语义（mid bf16 / 按行量化）判分（暂定）；M3 Down_tp 支持 bf16 中间结果，Qwen prefill 的 GU 改 MID_BF16（暂定）
<!-- /mf:summary -->
<!-- 设计文档标准（skill myflow-review）：读者是 tech lead，10 分钟读完，只靠本文能回答
     做什么 · 整体怎么做 · 为什么这样做 · 做到什么程度 · 风险与下一步。
     正文 ≤150 行；一行只说一件事（≤120 字，链接地址不计）；每节第一句是结论；只写当前设计（过程写在提交信息里）；
     接口细节、报错清单、数据格式留在代码 docstring，这里只给链接。这些注释读者看不到，也不计入篇幅。 -->
## 1. 目标与范围
在 MI308X（gfx942）上提供与 `MegaMoeTP` 同接口的 TP MoE 层 `MegaMoeTPGfx942`：每卡算本卡 I 切片，跨卡求和尽量融进本卡末个 kernel。
- AR（`comm_mode="ar"`）：各卡输入相同的 x bf16 [M, H] 与路由，每卡输出整层 y [M, H]，各卡逐位相同。
- DP（`comm_mode="ag_rs"`，DP4 attention + TP4 MoE）：每卡输入本卡 M_r 个 token，输出其 out [M_r, H]；各卡 M_r 相同，padding 行路由全 −1。
- 权重：routed 复制、I 按 TP 切，收 `MegaMoeTP` 的 MXFP4 布局；shared 收本卡 FP8 切片，路由多一列、末列为 E（ATOM 约定）。
- 形状：Qwen3.8-Flash-Next TP2 / TP4（H2560、E513 含 1 个融合 MXFP4 shared、topk 11、每卡 I 320 / 160 补零到 192）。
- 形状：DeepSeek-V4.1-Flash 主干 TP4（H5120、E384 + 1 个 FP8 shared、topk 6 + 1、每卡 I576、SwiGLU limit 10）。
- 本卡 kernel 来自 moe-a8w4-roofline 的单卡 op（gfx9_fp8）：钩子关时 ISA 与它相同，单卡 bench 同形状逐 case 不慢于它 2% 以上。
- 验收：66 case（AR 51、DP 15）对冻结基线（mega-tp-a8w4-roofline-M7 的代码）逐 case ≥ 0.99×；中间结果改 bf16 的 Qwen prefill 8 例几何均值 ≥ 1.015×。
- 精度：过 FP32 参考；AR 各卡逐位相同；DP 每个 token 由 home 卡按 rank 0..3 的顺序 f32 相加、只舍入一次（全部 M_r）。
- 不做：fused tail、gfx950 字段、非 bf16 的 x（都明确报错）；TP8 能跑但不融合、未测；Qwen 流式档（原子加）AR / ag_rs 两次调用都不保证逐位相同。
## 2. 总体设计
本卡计算沿用单卡入口的 kernel（gfx9_fp8）；TP 层经 `_TPHooks` 把末个 kernel 换成带跨卡求和的融合 kernel，不划算的档才单独通信。
```text
构造 / set_weights：MegaMoeTP 布局 → 反 shuffle 成标准 MXFP4 → prepare_moe_a8w4_ptpc_weight（routed + 可选 shared，转一次）
构造（集合操作）：同组实例共用通信器（aiter CustomAllreduce + RCCL）与 hipIpc 对称工作区（只 TP2 / TP4 建）
forward(x, topk_weights, topk_ids, out=None)，AR（可被 CUDA graph 捕获；M = 0 不发 kernel）：
  _flydsl_moe_a8w4_ptpc_tp(x, weight, …, hooks=self._hooks(M))   # 单卡入口，末步可换；_hooks 按 M 选下表的融合 kernel
  融合档：末个 kernel 写出整层 y（各卡逐位相同）；其余档：y = CustomAllreduce(本卡 bf16 部分和)，≥ AR_RCCL_MIN_BYTES 或 CA 不收时 RCCL
  TP2 M ≥ 8192：钩子另给 prefill_chunks，约 0.78·M 处按 token 切两块，每块 Gate/Up（可持久化）→ 量化 → one-shot Down；SDMA 推给对卡
forward(x_local, …)，DP（同样可捕获；参数全在首个集合操作前校验，免得一卡报错、别卡卡死）：
  xq, xs, ia, wa = quant_ag_tp(x_local, 路由)   # 只量化本卡 M_r 行，连同路由写进各卡；rank r 的行在 [r·M_r, (r+1)·M_r)
  同一入口（收预量化行）与 _hooks（按 4·M_r 选档），融合 kernel 换成 _rs 版：只 home 卡收齐各卡 partial、按 rank 序 f32 相加、写 out
  入口不融合（`_entry_fuses` 不成立）时 AG bf16 行再由 op 量化；钩子不接管时 reduce_scatter_ordered；ds_dp4 各档都融合
```
| 末个 kernel（含跨卡求和） | tp2 M | tp4 M | ds M | DP M_r | 为什么这样分 |
|---|---|---|---|---|---|
| decode_tp：Down decode 末步换成交换 | 1–6 | 1–10 | 1–6 | 1 | 省掉 Down 后的通信，快 1–12% |
| 原子流式 Down → 单独 CA | 7–409 | 11–204 | — | — | 胜过 decode；三种融合都不快于 CA |
| sum_tp：route_sum 与 AR / RS 合一 | — | — | 7–1024 | 2–25 | 比单独通信快 1–5%，比融合 Down 快 1–2% |
| 原 Down → tp_reduce | — | 205–384 | — | 26–384 | 行少，Down_tp 摊不开、慢 1–6% |
| 流式 Down_tp → gather | 410–2052 | 385–2611 | 1025–1536 | — | 求和藏在后续列块的计算下 |
| prefill Down_tp → gather | 2053–8191 | ≥ 2612 | ≥ 1537 | ≥ 385 | 同上；DP 比 tp_reduce 快约 3% |
| 分块 Down_tp（OS）+ SDMA → gather | ≥ 8192 | — | — | — | 比不分块快 7–10%（TP4 / ds 不快） |
- 融合门槛：M ≥ `FUSED_MIN_M`（33）且输出 ≥ `FUSED_MIN_BYTES`（TP2 2 MiB、TP4 1 MiB）；AR 的 ds 另要 M > `ar.mid_max_m`（1024）；TP8 不融合。
- decode_tp 变体：Qwen M1–2 单槽、M ≥ 3 槽对（先量化 mid）；止于 `decode_max_m`（TP2 6、TP4 10、ds 6），再往上流式档快 1–11%。
- ds decode 的 shared（DP 按 4·M_r 行）：M1–3 混合（shared 作末路）、M4–6 槽对（Down 多一个 shared wave）；MTP 层 M1–6 混合。
- Qwen TP4 去补零（`UNPAD_I`，I 160 补到 192）：decode / 流式的 Gate/Up 只算真实通道块，Down 末个 64-K 步只算 32 K；prefill 不去。
- 形状表 `TUNE`：每 (TP, H) 一个 `LayerTune`：decode 上限、PIPE / SLIM，`ar` 段（Down_tp 规格与调度、分块、sum_tp 上限）、`dp` 段（DP 的覆盖），每次现查。
- 按形状开的选项（逐位不变）：流式 Down 的 PIPE / SLIM、Down_tp 的列块宽 / 序言 / store 次序、shared GEMM tile、混合 decode 的 DEFER。
- 等待有界：等 peer 超过 `WAIT_S`（10 s；每档首次 300 s）即放弃并置粘滞错误位，`check_errors()` 报错，`reset()` 恢复。
```text
quant_ag_tp 每 WG 4 wave、每 wave 一行：bf16 行 → amax → scale = amax/240 → FP8（RNE）→ 连同路由写进本卡输出
           与各 peer 的 inbox → 在各 peer 置旗 F[w][rank] = epoch → 等齐各 peer 的旗 → 把 peer 的行从 inbox 拷进输出
decode_tp  grid (H/32 或 H/16, M)：单卡 Down decode 主体（槽对加 shared 时多一个 wave 算 shared）→ 各 wave 部分和经 LDS
           相加 → 交换 wave 把 16 通道的 f32 partial sys_store 进各 peer 的 inbox → 轮询收齐 → rank 序 f32 相加 → 写 bf16
sum_tp     每 wave 一个 unit（1 token × 512 列）：route 行求和成 bf16 partial → 推进 owner（u % W；dp 为 home）
           → owner 收齐、rank 序 f32 相加、写 out；ar 再推到各 peer 的 landing，peer 等到后拷进 out
tp_reduce  每 CTA 一个 token tile：SUM 先按 loc 求 route 和（COPY 直接读 out）→ 非 owner 推进 owner 的 inbox
           → owner rank 序 f32 相加、写 out 并推到各 peer 的 landing（AG=0 不推）→ 各卡等到后拷进 out
down_tp    一个 1-D grid：计算 CTA 按列块（宽度可不等）算 Down、写 bf16 route 行（RTA：平局远离 0）；插在其间的 X CTA
           按 token 求和（XS：先按槽乘行 scale）、推给 owner，Y CTA rank 序 f32 相加后推给 peer（AG=0 不推）；gather 拷进 out
           计算 CTA 的主体：单卡 Down prefill（分段交织）/ 单卡流式 Down 的 TP 编译变体，钩子关时单卡 kernel 不变；流式 tile 参数取单卡推导，LDS_ACTS 有意按 TP 规则
  OS 模式  分块用（无 Y CTA）：X CTA 把本卡 partial 写进本卡 out，X(0) 向 SDMA 队列提交「等列块 → 拷进对卡 landing」；
           gather 等对卡的已到、本卡的已发出，out = f32(out + landing)，只舍入一次
```
文件：kernel 各一个模块（见 [kernels.md](kernels.md)）；[common_tp.py](common_tp.py)：共用设备函数与常量、单卡私有原语的唯一导入点，`tp_name` 定 kernel 符号（即 `last_path` 标签）。
TP 层主机侧：[layer_workspace.py](layer_workspace.py) 管对称工作区、注册表与 SDMA 队列（[sdma.py](sdma.py)）；[layer_comm.py](layer_comm.py) 是通信器及其注册表：custom / RCCL 的选择与两个阈值。
单卡入口 [moe_a8w4.py](../../moe_a8w4.py) 里 TP 专用的规则与钩子集中在紧跟 `flydsl_moe_a8w4_ptpc` 的 TP 块（块首列出共用函数里的挂载点）；与 roofline 的差异主要在此块和共用函数的 TP 参数上。
## 3. 关键决策
单卡 kernel 只留一套（roofline 版），跨卡求和经编译期钩子融进末个 kernel；ds 流式档保留逐位可复现的 route 行 Down。
| 决策 | 备选 | 为什么（关键数字） | 代价 / 限制 |
|---|---|---|---|
| 单卡 kernel 只一套（含 Down_tp 计算体），TP 挂编译期钩子 | 两套并存（M7 不认 shared、旧 Down 体） | 钩子关时 ISA 不变；ds Down_tp 快 2–10% | 要等齐各卡 |
| 大 M：Down 内专分 WG 做 RS / 求和 / AG | Down 后接 tp_reduce | 接在后面露出 12–33% | 列块与 WG 数按形状调（`TUNE`） |
| ds 流式档在钩子里写 route 行再求和 | 单卡 op 的原子加 | ds 的 DP / AR 要逐位可复现、可核对求和序 | 多一个只由钩子编译的流式 Down |
| TP2 大 M：token 分块，SDMA 推 partial | 不分块的 Down_tp | M ≥ 8192 快 7–10%，与 M7 持平 | 依赖 KFD ioctl；分块仍用 moe_sorting |
| ds decode M4–6：shared 并进槽对 Down（多一 wave） | 单卡 op 的混合 decode；折叠 | 比混合快 2–5%，比折叠快 0–13% | M ≥ 7 走流式档（快 6–10%） |
| DP：AG 并进量化，home 卡按 rank 序求和 | AG bf16 再各卡量化；RCCL RS（逐跳舍入） | AG 字节减半、快约 6%；可逐位核对 | 只用于收预量化行的档；不融合时 CA RS |
## 4. 性能与精度
对集成前的本层（tag mega-tp-a8w4-shared-M5，bench 只放宽 DP 对照臂的复现检查；同卡交替 4 对；同一 ISA 七次复核）：66 case 1.018–1.020×；下表该列取七次并集、其余列取最近一次。
AR 1.017–1.020×、DP 1.017–1.024×；提升在大 M（AR M ≥ 1024、DP M_r ≥ 256）的 24 例 1.039–1.041×，其余 42 例 1.005–1.008×。
低于 0.99×：tp2_m32 0.947–0.960×（计时假象，见第 6 节）；tp4_m32、ds_dp4_m12、ds_layer_tp4_m32 / m48 / m64 偶发 0.987–0.989×（m64 两次）。
| 档（AR：M；DP：M_r） | 对 shared-M5（七次并集） | 耗时÷对照 | 本实现最高 TB/s / TFLOPS（占峰值） | 对照同 case | 结论 |
|---|---|---|---|---|---|
| Qwen decode：tp2 1–4、tp4 1–8 | 0.994–1.075× | M7 0.79–0.99 | 1.39（26%）/ 5.23（0.9%） | M7 1.23 / 5.15 | decode_tp 省掉 AR |
| ds decode 1–4、DP 1 | 0.996–1.021× | 单卡 0.76–0.98 | 1.35（25%）/ 5.57（0.9%） | 单卡 1.18 / 4.88 | 持平：主体同单卡 |
| Qwen 流式 + CA：tp2 8–256、tp4 16–128 | 0.947–1.025× | M7 0.76–0.93 | 2.35（44%）/ 44.7（7.4%） | M7 2.17 / 41.6 | 同单卡 + CA |
| sum_tp：ds 8–1024、DP 2–16 | 0.988–1.111× | 单卡 0.80–0.99 | 2.73（52%）/ 140（23%） | 单卡 2.63 / 132 | ds M8 走此档快 3–11% |
| tp_reduce：tp4 256、DP 32–256 | 0.994–1.012× | M7 0.88、单卡 0.92–0.96 | 2.63（50%）/ 138（23%） | 单卡 2.52 / 128 | 未与 Down 重叠 |
| 流式 Down_tp：tp2 / tp4 512–2048 | 1.001–1.094× | M7 0.89–0.93 | 1.95（37%）/ 175（29%） | M7 1.82 / 157 | tp2 2048 改走此档 |
| Qwen prefill：tp2 4096、tp4 ≥ 4096 | 1.020–1.055× | M7 0.93–0.97 | 0.62（12%）/ 190（31%） | M7 0.60 / 184 | 单卡 Gate/Up 变快 |
| 分块 + SDMA：tp2 8192–32768 | 1.012–1.061× | M7 0.94–0.97 | 0.39（7.4%）/ 255（42%） | M7 0.38 / 238 | 块的 Gate/Up 持久化 |
| prefill：ds ≥ 2048、DP ≥ 512 | 1.040–1.062× | 单卡 0.83–0.88 | 1.50（28%）/ 302（50%） | 单卡 1.29 / 255 | Gate/Up、Down_tp 变快 |
- 对照 M7：bench 从 `MEGA_TP_M7_SRC`（tag mega-tp-a8w4-M7 的 aiter 树）私有加载，只 tp2 / tp4，同进程逐次交替、同协议计时。
- M7 各档：M ≤ 16 decode_tp，tp2 32–256 / tp4 32–128 CA，tp4 256 tp_reduce，其后 Down_tp（tp2 ≥ 8192 分块 + SDMA）。
- 对照单卡（bench 的 a8w4_shared_ar / agrs）：moe-a8w4-roofline M32（f495a13d7）的单卡 op（走它自己的档）+ CA（大时 RCCL）AR / AG + RS，同进程交替。
- 计时：调用前写 512 MiB 冲掉 L2 / MALL、对齐各卡，4 组输入轮换，30 次取中位、取最慢的卡；字节与 FLOPs 按本卡 I 切片（DP 计 4·M_r 行）。
- 精度参考：独立 FP32 参考（torch），calc_diff ≤ 1e-3 且 max 误差 ≤ 4.5%·max|ref|；AR 最大 9.0e-5 / 1.9%，DP 9.1e-5 / 1.9%。
<!-- mf:perf -->
基线来源（mf 记录）：12-02 14:18 冻结于提交 `c265408c6b`，bench 跑 3 次取中位数，GPU0,1,2,3，噪声 ±0.22%；bench 命令 `{task_dir}/venv/bin/python op_tests/multigpu_tests/test_mega_moe_tp_gfx942.py`。对照实现与精度参考的来源见本节手写部分。

（尚无复核数据）
<!-- /mf:perf -->
## 5. 测试覆盖
三类用例都在 [test_mega_moe_tp_gfx942.py](../../../../../op_tests/multigpu_tests/test_mega_moe_tp_gfx942.py)（96 例全过）；按 FP32 参考判据校验，`_want` 由分派规则推期望 kernel；单卡的覆盖见 [gfx9_fp8 README](../moe_gemm_2stage/gfx9_fp8/README.md) 第 5 节。\
**基本功能测试**（`commands.correctness` = `pytest <文件> -m basic`，21 例约 2 min；另跑单卡文件 `-m basic` 19 例）
| 覆盖什么 | 用例 | 结果 |
|---|---|---|
| decode_tp：Qwen 单槽 / 槽对（tp4 去补零）、TP2 上限 6；ds 混合、DEFER、槽对加 shared | tp2_m1、tp4_m8、tp2_m6；ds_layer_tp4_m1 / m2 / m4 | 过 |
| 原子流式 Down + CA（块 16）；tp_reduce COPY | tp2_m256；tp4_m256 | 过 |
| sum_tp（ds：流式 Down 写 route 行，shared 在侧流） | ds_layer_tp4_m8、m64（同档，冗余保留） | 过 |
| 流式 Down_tp：块 32（tp4 去补零）/ 64，ds 带 shared | tp4_m1024、tp4_m2048、ds_layer_tp4_m1280 | 过 |
| prefill Down_tp（单卡 Down 体的 TP 变体），ds 带 shared | tp2_m4096、tp4_m4096、ds_layer_tp4_m2048 | 过 |
| TP2 分块 + SDMA（moe_sorting；首块 Gate/Up 持久化） | tp2_m8192 | 过 |
| DP 每档 1 例（入口融合；每例调两次、逐位相同） | ds_dp4 M_r 1、4、32、2048 | 过 |

**性能测试**（`commands.bench` = `python <文件>`，66 case：AR 3 形状 × M 1…32768 的 2 的幂及 48，DP M_r 1…8192 的 2 的幂及 12；输出都过判据与逐位检查）
| 覆盖什么（每档至少 1 个 case） | case | 对 shared-M5（七次并集） | 耗时÷对照 | 最高 TB/s / TFLOPS |
|---|---|---|---|---|
| Qwen TP2 / TP4 的全部档（第 2 节表） | tp2_m*、tp4_m*（34） | 0.947–1.094× | M7 0.76–0.99 | 2.35 / 255 |
| ds 主干 + shared，流式 Down_tp 档除外 | ds_layer_tp4_m*（17） | 0.988–1.111× | 单卡 0.85–0.99 | 2.73 / 298 |
| DP（4·M_r 行）的全部档 | ds_dp4_m*（15） | 0.988–1.075× | 单卡 0.76–0.96 | 2.63 / 302 |

**其他覆盖测试**（`commands.verify_extra` = `pytest <文件> -m "not basic"`，75 例约 4 min；另跑[单卡文件](../../../../../op_tests/test_flydsl_moe_a8w4.py)全量 348 例，3 例跳过）
| 覆盖什么 | 为什么前两类覆盖不了 | 用例 | 结果 |
|---|---|---|---|
| 分档交界两侧（M − 1 / M，含分块 8191 / 8192） | 只取 2 的幂，交界不在两侧 | test_dispatch_boundaries（4，含 ds_dp4） | 过 |
| 分块（含持久化 Gate/Up；M 9999 不整除）与不分块、`reset` 后逐位相同 | bench 只取 8192 倍数、不比对 | test_tp2_token_chunks（3） | 过 |
| 等 peer（AR 各出口、DP 入口）：晚到仍对；缺席超时置位、报错，`reset` 恢复 | 各卡同时启动 | test_peer_waits_and_timeouts（8，含 ds_dp4 2） | 过 |
| DP 逐位：入口行 = 单卡量化（含奇异行、FP8 平局行）；求和规则（参照单卡 op / inbox 实收值） | 只用高斯行、按容差判 | test_dp_entry_bitwise、test_dp_sum_rule | 过 |
| 通信器：AR 取快（阈值两侧）、DP 的 AG、有序 RS | forward 到不了这些分支 | test_all_reduce_rule（2）、test_dp_all_gather_reduce_scatter_rule | 过 |
| `out=`：每个出口都写进 `out`；空批不发 kernel、不通信 | 不传 `out`、没有空批 | test_out_argument_and_empty_batch（ar / ag_rs） | 过 |
| 跨档反复调用、`reset`、错误位；TP2 / TP4、AR / DP 层交替 | 不重复调用、一次一层 | test_repeated_calls_and_reset、test_layers_interleaved（2） | 过 |
| CUDA graph 捕获与重放，每个出口 1 例（含 DEFER、槽对 shared、分块 + SDMA） | 都是 eager | test_cuda_graph（15：DP 4；ds m8 与 m64 同档） | 过 |
| `set_weights` 换权重；不传组时自建 gloo 组、`close` 释放 | 构造一次、显式传组 | test_set_weights、test_default_communicators | 过 |
| 非法参数在首个集合操作前报错（含 DP 各卡 M_r 不同） | 只走合法输入 | test_rejected_arguments（ar / ag_rs） | 过 |
| DownTP、流式 Down_tp、`tp_name` 拒收非法字段与名字（纯 CPU） | 表里只有合法值 | test_column_width_checks、test_spec_and_name_checks | 过 |
| 路径判定：融合 kernel、shared 步骤、坏路径、DP 拒收 RCCL RS；9 个改名标签、旧名不收 | 放行一切也过；跑不出旧名 | test_path_checks（2）、test_renamed_labels | 过 |
| 多卡检查先读错误位：读到即报等待超时（输出对也失败），读不到时判定照旧 | 独占 GPU 时从不超时；2.13 自判错误位 | test_timeout_verdicts（纯 CPU） | 过 |
| MTP 层（E128）M4、M1280；真实 shared 权重（误差 ≤ 量化 1.5 倍） | SPEC 形状、随机权重 | test_mtp_layer、test_real_shared_experts_tp4（2） | 过 |
| 表外形状的路径：ds TP2 的 tp_reduce SUM、折叠 decode；Qwen / MTP ag_rs 的 COPY、`_rs` decode | 只有 SPEC 形状 | test_extra_paths（7） | 过 |
| DP padding 行得 0；int64 / bf16 / 跨步路由与连续版逐位相同 | 只有真实 token、连续路由 | test_dp_padding_rows、test_dp_routing_dtypes | 过 |
| decode 档 shared 各模式（按规则；ds、MTP、DP），带 padding 与掩码路由 | 只取 2 的幂、只用高斯路由 | test_shared_decode_modes（3） | 过 |
| 形状表选项（SLIM、PIPE、列宽、序言、tile、去补零）表界两侧开 / 关：ds 逐位相同，Qwen 流式按容差 | 不改 kernel 名，表界非 2 的幂 | test_tp_options（4） | 过 |
| 流式 Down_tp 的 tile 参数：单卡推导 + TP 两处覆盖（纯 CPU） | 不改名不改位；上行以它为基线 | test_stream_down_tp_params | 过 |
| RTA / XS 按表开（位变、精度相当）；LAS / PRO 开关逐位相同 | 不改名、按容差判，开关失效也过 | test_route_row_arithmetic（5）、test_store_order（2） | 过 |

未覆盖 / 跳过（一行一条，写原因）：
- 跳过：少于 4 张 gfx942 时多卡用例（常驻池拉不起）、没有真实权重时的真实权重用例；单卡文件 3 例（本机缺权重数据）。
- 超时与回退：DP 只测入口与 decode、tp_reduce 出口的超时（其余出口与 AR 同一 kernel）；SDMA 建不成、graph 捕获中首次分块不测。
- 只按容差：Qwen ag_rs 的 COPY 例：原子流式 Down 的 ag_rs 两次调用不保证逐位相同（按设计），只有 I_pad ≥ 512 的层（ds）逐位可复现。
- 不测：TP8（不融合）、DP 的真实 shared 权重（同 AR 入口）、K ≥ 512 的 PRO（表里到不了）、tp_reduce SUM 的 prefill 档（要 I_pad ≤ 1024 的表外 H）。
- 符号名：用例只核 `last_path` 标签，不比对编译产物里的符号（要 dump IR）；两者由同一个命名函数给出。
- 不支持的用法不测：各卡 M_r 不同而没开 `DEBUG_CHECKS`、多 stream 并发 forward（SDMA 队列每设备共享）；sum_tp 晚到的卡不置位。
## 6. 风险与待定
- ds：大 M 的 Down_tp 里 X / Y WG 与计算 WG 争占位，提速只兑现一部分 → 改 X / Y 角色的结构；sum_tp 缓冲每卡约 105 MB（到 M1024）→ 显存紧时调小 `ar.mid_max_m`。
- tp2_m32 名义 0.947–0.960×：对照臂刚跑过同一串流式 kernel 时本实现多约 8 µs（基线也如此）→ 逐 case 门槛误报（换对照臂 0.98–0.995）→ 单独查。
- 多卡作业共用 GPU：TP kernel 在 GPU 内自旋等别卡，两个作业会互等到 `WAIT_S` 放弃 → 输出错且置错误位直到 `reset()`（Down_tp 也不再等本卡计数）→ 独占无影响；调用方查错误位并 reset。
- 环境：SDMA 靠 KFD ioctl 自建队列、复用 ROCr 的 doorbell，阈值只在本机（MI308X × 4，常有外部租户）测 → 升级 ROCm / 换机器时复测；SDMA 建不成自动不分块。
- 合入 roofline 的单卡改动：共用函数的 TP 参数与 black 换行处会冲突 → 三方合并前先用同版 black（26.10.1）格式化 roofline 一侧，回放少 3 处冲突。
## 7. 进一步阅读
- 代码入口：[mega_moe_tp_gfx942.py](../../mega_moe_tp_gfx942.py)（类、分档常量与 `TUNE`、接口约定与报错清单在 docstring）；kernel：[kernels.md](kernels.md)、[gfx9_fp8/kernels.md](../moe_gemm_2stage/gfx9_fp8/kernels.md)。
- 单卡入口：[moe_a8w4.py](../../moe_a8w4.py)（`flydsl_moe_a8w4_ptpc` 与 `_TPHooks` 的 docstring 是接口契约）；单卡设计：[gfx9_fp8 README](../moe_gemm_2stage/gfx9_fp8/README.md)；里程碑：本分支提交历史。
<!-- mf:roadmap -->
- M1a ✅ 本提交 · 维护 · 用例去耦：多卡用例在搬移前后两种布局下都成立
- M1 ⏳ 承诺 · 维护 · A8W4 kernel 与 op 搬进 kernels/mega_moe_tp…
- M2 · 暂定 · 维护 · 删单卡专用代码：公共入口、tile 选项、fused_moe 路由与 WEIG…
- M2b · 暂定 · 维护 · 删单卡计量（recording_launches / KernelLaunch…
- M3a · 暂定 · 维护 · TP 用例精度参考按派发语义（mid bf16 / 按行量化）判分
- M3 · 暂定 · 性能 · Down_tp 支持 bf16 中间结果，Qwen prefill 的 GU … · 预期 1.002×

下一步（本提交的承诺）：M1 A8W4 kernel 与 op 搬进 kernels/mega_moe_tp_gfx942/a8w4/，撤回 fused_moe 与导出，删单卡用例；之后：M2 删单卡专用代码：公共入口、tile 选项、fused_moe 路由与 WEIGHT_TAG（暂定）；M2b 删单卡计量（recording_launches / KernelLaunch / _Cost）（暂定）；M3a TP 用例精度参考按派发语义（mid bf16 / 按行量化）判分（暂定）；M3 Down_tp 支持 bf16 中间结果，Qwen prefill 的 GU 改 MID_BF16（暂定）
<!-- /mf:roadmap -->
