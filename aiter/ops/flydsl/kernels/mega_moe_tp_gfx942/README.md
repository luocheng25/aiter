# mega_moe_tp_gfx942（gfx942 TP MoE 层：FP8 激活（按 token）× MXFP4 routed + FP8 shared expert，all-reduce 与 DP（ag_rs）两种模式）：设计说明
<!-- mf:summary -->
> 由 mf 生成（12-03 08:46）· 目标：从 mega-tp-a8w4-glue-M4（663a4777b9）出发，推送到同一分支 luocheng/mega-tp-a8w4-roofline：① 删除未使用的代码（死代码、只给用例用的开关、可写死的配置、调试仪表；加构造期形状白名单后删表外形状回退；精简注释与 docstring），约 −3k 行；② 用例按 shape 覆盖重写到约 1100 行（基础功能 / 性能 / 其他），bench 去掉 mega_tp_m7 臂、对照改为 PTPC（roofline M32 单卡 op + AR / AG+RS）并重新冻结；③ 入口文档第 2 节改为路径表 + kernel 表。维护型：生产形状的 kernel ISA 不变，66 例逐例 ≥0.99×（1× 相对冻结基线）· 已完成 1 个里程碑（含本提交 M1） · 最佳累计 — · 下一步：M2 删死代码、只给用例用的开关、可写死的配置与调试仪表（D1–D4）；之后：M3 建层时加形状白名单，删 op 与 TP 层的表外形状回退（暂定）；M4 删 kernel 侧的表外回退：decode_dedup 整个文件、非 TP decode Down、route_sum、gemm2 TP=None 等（暂定）；M5 精简代码注释与 docstring，入口文档第 2 节改为路径表 + kernel 表（暂定）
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
- 形状：DeepSeek-V4.1-Flash 主干 TP4（H5120、E384 + 1 个 FP8 shared、topk 6 + 1、每卡 I576、SwiGLU limit 10）及 MTP 层（E128、topk 3 + 1）。
- 本卡 op 与 kernel 在 [a8w4/](a8w4/README.md)，与 moe-a8w4-roofline 的单卡 op 同源，钩子关时 ISA 相同（曾验收单卡 bench 不慢 2%，今不再验收）。
- 验收：66 case（AR 51、DP 15）对冻结基线（9781f4827）逐例 ≥ 0.99×，生产形状 kernel ISA 不变；对照 PTPC 见第 4 节。
- 精度：过 FP32 参考（中间结果按派发语义量化，见第 4 节）；AR 各卡逐位相同；DP 每个 token 由 home 卡按 rank 0..3 的顺序 f32 相加、只舍入一次（全部 M_r）。
- 不做：fused tail、gfx950 字段、非 bf16 的 x（都明确报错）；TP8 能跑但不融合、未测；Qwen 流式档（原子加）AR / ag_rs 两次调用都不保证逐位相同。
## 2. 总体设计
本卡计算在 [a8w4/](a8w4/README.md)（op 与 kernel，TP 规则与钩子在 [moe_op.py](a8w4/moe_op.py) 的 TP 块）；TP 层经 `_TPHooks` 把末个 kernel 换成带跨卡求和的融合 kernel，不划算的档才单独通信。
```text
构造 / set_weights：MegaMoeTP 布局 → 反 shuffle 成标准 MXFP4 → prepare_moe_a8w4_ptpc_weight（routed + 可选 shared，转一次）
构造（集合操作）：同组实例共用通信器（aiter CustomAllreduce + RCCL）与 hipIpc 对称工作区（只 TP2 / TP4 建）
forward(x, topk_weights, topk_ids, out=None)，AR（可被 CUDA graph 捕获；M = 0 不发 kernel）：
  _flydsl_moe_a8w4_ptpc_tp(x, weight, …, hooks=self._hooks(M))   # 本卡 op，末步可换；_hooks 按 M 选下表的融合 kernel
  融合档：末个 kernel 写出整层 y（各卡逐位相同）；其余档：y = CustomAllreduce(本卡 bf16 部分和)，≥ AR_RCCL_MIN_BYTES 或 CA 不收时 RCCL
  prefill Down_tp 档：Gate/Up 写 bf16 mid；TP2 M ≥ 8192 另约 0.78·M 处按 token 切两块，每块 GU（可持久化）→ 量化 → one-shot Down，SDMA 推给对卡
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
| prefill Down_tp → gather（routed：bf16 mid） | 2053–8191 | ≥ 2612 | ≥ 1537 | ≥ 385 | 同上；DP 比 tp_reduce 快约 3% |
| 分块 Down_tp（OS）+ SDMA → gather（bf16 mid） | ≥ 8192 | — | — | — | 比不分块快 7–10%（TP4 / ds 不快） |
- 融合门槛：M ≥ `FUSED_MIN_M`（33）且输出 ≥ `FUSED_MIN_BYTES`（TP2 2 MiB、TP4 1 MiB）；AR 的 ds 另要 M > `ar.mid_max_m`（1024）；TP8 不融合。
- decode_tp 变体：Qwen M1–2 单槽、M ≥ 3 槽对（先量化 mid）；止于 `decode_max_m`（TP2 6、TP4 10、ds 6），再往上流式档快 1–11%。
- ds decode 的 shared（DP 按 4·M_r 行）：M1–3 混合（shared 作末路）、M4–6 槽对（Down 多一个 shared wave）；MTP 层 M1–6 混合。
- Qwen TP4 去补零（`UNPAD_I`，I 160 补到 192）：decode / 流式的 Gate/Up 只算真实通道块，Down 末个 64-K 步只算 32 K；prefill 不去。
- 形状表 `TUNE`：每 (TP, H) 一个 `LayerTune`：decode 上限、PIPE / SLIM、mid_bf16（都开），`ar` 段（Down_tp 规格与调度、分块、sum_tp 上限）、`dp` 段，每次现查。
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
文件：kernel 各一个模块（见 [kernels.md](kernels.md)）；[common_tp.py](common_tp.py)：共用设备函数与常量、a8w4 私有原语的唯一导入点，`tp_name` 定 kernel 符号（即 `last_path` 标签）。
TP 层主机侧：[layer_workspace.py](layer_workspace.py) 管对称工作区、注册表与 SDMA 队列（[sdma.py](sdma.py)）；[layer_comm.py](layer_comm.py) 是通信器及其注册表：custom / RCCL 的选择与两个阈值。
## 3. 关键决策
单卡 kernel 只留一套（roofline 版），跨卡求和经编译期钩子融进末个 kernel；ds 流式档保留逐位可复现的 route 行 Down。
| 决策 | 备选 | 为什么（关键数字） | 代价 / 限制 |
|---|---|---|---|
| 单卡 kernel 只一套（含 Down_tp 计算体），TP 挂编译期钩子 | 两套并存（旧 TP 版不认 shared、旧 Down 体） | 钩子关时 ISA 不变；ds Down_tp 快 2–10% | 要等齐各卡 |
| 大 M：Down 内专分 WG 做 RS / 求和 / AG | Down 后接 tp_reduce | 接在后面露出 12–33% | 列块与 WG 数按形状调（`TUNE`） |
| ds 流式档在钩子里写 route 行再求和 | 单卡 op 的原子加 | ds 的 DP / AR 要逐位可复现、可核对求和序 | 多一个只由钩子编译的流式 Down |
| TP2 大 M：token 分块，SDMA 推 partial | 不分块的 Down_tp | M ≥ 8192 快 7–10% | 依赖 KFD ioctl；分块仍用 moe_sorting |
| prefill：GU 写 bf16 mid，再行量化 | Down_tp 序幕量化（单卡 M32）；ds 留 f32 | 4–5 列块各量化一遍，Down_tp 慢 2–15% | 仍读写一遍 bf16 mid；ds 只快 0.4% |
| ds decode M4–6：shared 并进槽对 Down（多一 wave） | 单卡 op 的混合 decode；折叠 | 比混合快 2–5%，比折叠快 0–13% | M ≥ 7 走流式档（快 6–10%） |
| DP：AG 并进量化，home 卡按 rank 序求和 | AG bf16 再各卡量化；RCCL RS（逐跳舍入） | AG 字节减半、快约 6%；可逐位核对 | 只用于收预量化行的档；不融合时 CA RS |
## 4. 性能与精度
对 PTPC（单卡 op + 通信）：66 例耗时比几何均值 0.895、逐例 0.77–0.99，各档都更快；增益主要来自跨卡求和融进末个 kernel。
| 档（AR：M；DP：M_r） | 耗时 ÷ 对照 | 本实现最高 TB/s / TFLOPS（占峰值） | 对照同 case | 结论 |
|---|---|---|---|---|
| Qwen decode：tp2 1–4、tp4 1–8 | 0.82–0.94 | 1.39（26%）/ 5.27（0.9%） | 1.19 / 4.94 | decode_tp 省掉单独的 AR |
| ds decode 1–4、DP 1 | 0.77–0.97 | 1.37（26%）/ 5.51（0.9%） | 1.21 / 4.85 | 同上；DP 入口并 AG、免 RS |
| Qwen 流式 + CA：tp2 8–256、tp4 16–128 | 0.78–0.99 | 2.37（45%）/ 45.2（7.5%） | 2.33 / 44.4 | 同为流式 + CA；首例对照走 decode |
| sum_tp：ds 8–1024、DP 2–16 | 0.79–0.98 | 2.75（52%）/ 139（23%） | 2.63 / 131 | route_sum 与 AR / RS 合一 |
| tp_reduce：tp4 256、DP 32–256 | 0.92–0.95 | 2.64（50%）/ 138（23%） | 2.52 / 127 | 求和单独一个 kernel，未与 Down 重叠 |
| 流式 Down_tp：tp2 / tp4 512–2048 | 0.82–0.90 | 1.99（38%）/ 176（29%） | 1.79 / 143 | 求和藏在后续列块的计算下 |
| Qwen prefill：tp2 4096、tp4 ≥ 4096 | 0.83–0.90 | 0.63（12%）/ 192（32%） | 0.52 / 160 | 同上；免对照的原子 Down + RCCL |
| 分块 + SDMA：tp2 8192–32768 | 0.77–0.81 | 0.40（7.5%）/ 259（43%） | 0.32 / 199 | 块的 GU 持久化；推送藏在计算下 |
| prefill：ds ≥ 2048、DP ≥ 512 | 0.83–0.87 | 1.50（28%）/ 304（50%） | 1.29 / 255 | 求和融进 Down_tp；DP 的 AG 并进量化 |
- 基线：冻结于 9781f4827（本代码 + 本 bench，跑 3 次取中位），即 mf 表的“基线”列；上表取自它。
- 对照 = `a8w4_ptpc`（bench 唯一的 MF_REF，即 mf 表的“对照”列）：moe-a8w4-roofline M32（f495a13d7）的单卡
  `flydsl_moe_a8w4_ptpc`，从 `MEGA_TP_REF_SRC` 的固定树私有载入；AR 后接 all-reduce，DP 先 all-gather、后 reduce-scatter。
- 对照与本实现同进程逐次交替、同协议计时；它走自己的档：decode 到 tp2 8、tp4 16、ds 8、DP 2，prefill 从 Qwen 4096、ds 2048、DP 512 起。
- 计时：调用前写 512 MiB 冲掉 L2 / MALL、对齐各卡，4 组输入轮换，30 次取中位、取最慢的卡；字节与 FLOPs 按本卡 I 切片（DP 计 4·M_r 行）。
- 精度参考：独立 FP32，用例的 mid 按路径表（prefill 档 bf16 先舍入，其余按行 FP8），bench 一律按行（实测误差 ≤ 2.7%）。
- 判据：calc_diff ≤ 1e-3、误差 ≤ 4.5%·max|ref|；AR 各卡逐位相同；再调一次逐位相同（Qwen 流式档原子加只按容差）。
<!-- mf:perf -->
基线来源（mf 记录）：12-03 08:19 冻结于提交 `9781f4827f`，bench 跑 3 次取中位数，GPU0,1,2,3，噪声 ±0.24%；bench 命令 `{task_dir}/venv/bin/python op_tests/multigpu_tests/test_mega_moe_tp_gfx942.py`。对照实现与精度参考的来源见本节手写部分。

（尚无复核数据）
<!-- /mf:perf -->
## 5. 测试覆盖
三类都在 [test_mega_moe_tp_gfx942.py](../../../../../op_tests/multigpu_tests/test_mega_moe_tp_gfx942.py)（56 例全过 + bench 66 case），只经生产接口，判据见第 4 节。\
**基本功能测试**（`commands.correctness` = `pytest <文件> -m basic`，27 例，热 70 s、冷 143 s）：字面路径表 `PATHS` 每条路径一行
| 覆盖什么（区间首个 M；期望的 `last_path` 与 mid 写在表里） | 用例 | 结果 |
|---|---|---|
| decode_tp：Qwen 单槽 / 槽对；ds 混合（DEFER）/ 槽对加 shared；DP 入口 | tp2_m1、m3；ds_layer_tp4_m2、m4；ds_dp4_m1；mtp_dp4_m1 | 过 |
| 原子流式 Down + CA；tp_reduce：Qwen、DP 块 16 / 32 / 64 | tp2_m7；tp4_m205；ds_dp4_m26、m193；mtp_dp4_m299 | 过 |
| sum_tp：ds 块 16 / 32；DP | ds_layer_tp4_m7、m769；ds_dp4_m2 | 过 |
| 流式 Down_tp：Qwen 块 16 / 32 / 64（GU 内或外量化） | tp2_m410、m560、m1306；tp4_m560、m1306 | 过 |
| 流式 Down_tp：ds、MTP 带 shared（块 32 / 64） | ds_layer_tp4_m1025；mtp_layer_tp4_m1195 | 过 |
| prefill Down_tp（bf16 mid）：Qwen、ds 带 shared GEMM、DP | tp2_m2053；ds_layer_tp4_m1537；ds_dp4_m385 | 过 |
| TP2 分块 + SDMA（M 不整除）；空批不发 kernel | tp2_m9999；tp4_m0、ds_dp4_m0 | 过 |
- 每例调两次：先带 −1 掩码与 padding 行；再用 int64 / BF16 列视图路由、NaN 预填的 out（AR 偏 2 B）。
- 核路径、错误位为 0、判据、AR 各卡逐位、两次逐位（Qwen 流式原子加按容差）、padding 行为 0、返回传入的 out。

**性能测试**（`commands.bench` = `python <文件>`，66 case；每次计时的输出都过判据与逐位检查）
| 覆盖什么（每档至少 1 个 case） | case | 耗时 ÷ 对照 | 最高 TB/s / TFLOPS |
|---|---|---|---|
| Qwen TP2 / TP4 全部档：M 取 1…32768 的 2 的幂及 48 | tp2_m*、tp4_m*（34） | 0.77–0.99 | 2.37 / 259 |
| ds 主干 + shared，流式 Down_tp 档（M 1025–1536）除外 | ds_layer_tp4_m*（17） | 0.84–0.98 | 2.75 / 300 |
| DP（4·M_r 行）全部档：M_r 取 1…8192 的 2 的幂及 12 | ds_dp4_m*（15） | 0.77–0.95 | 2.64 / 304 |

**其他覆盖测试**（`commands.verify_extra` = `pytest <文件> -m "not basic"`，29 例约 85 s）
| 覆盖什么 | 为什么前两类覆盖不了 | 用例 | 结果 |
|---|---|---|---|
| MTP 层其余 9 行；MTP AR 层用默认组建、再 `set_weights` | 路径同基本行；bench 无 MTP | test_basic 的非 basic 行（9） | 过 |
| 非法配置、权重、参数在首个集合操作前报错，之后仍算对 | 只走合法输入 | test_rejected_arguments（20 种） | 过 |
| CUDA graph 捕获、两组输入重放：AR 8 个出口、DP 入口 3 例 | 都是 eager | test_cuda_graph（11） | 过 |
| 晚到 0.5 s 仍对；缺席时超时置位、报错，`reset` 恢复 | 各卡同时启动、不超时 | test_peer_waits_and_timeouts（6） | 过 |
| 精度守护：bf16 mid 参考误差 ≤ 按行量化 × 1.05（tp2 M4096） | 参考与 kernel 同舍入 | test_mid_precision_guard | 过 |
| DP = AR 逐位（含奇异、平局行）；home 卡按 rank 序 f32 求和 | 容差放过别的量化与和序 | test_dp_entry_and_sum_order | 过 |

未覆盖 / 跳过（一行一条，写原因）：
- 跳过：不足 4 张 gfx942 时整个文件跳过。
- 只有 bench 判精度兜底：形状表选项开 / 关与表界两侧、bf16 mid 舍入细节、分块与不分块逐位、分派交界上侧。
- 无用例：RCCL AR / AG / 有序 RS（表内形状到不了）、真实权重精度、shared GEMM 按行分块（> 40960 行）、prepare 重试。
- 少测：graph 无 tp_reduce 与 DP sum_tp 出口；超时 DP 只测入口、AR 不测流式 Down_tp；报错只留 20 种代表。
- bench 无 MTP 层与 ds 流式 Down_tp 档（只有基本行）；不测 TP8、表外形状、各卡 M_r 不同、多 stream 并发 forward。
## 6. 风险与待定
- ds：大 M 的 Down_tp 里 X / Y WG 与计算 WG 争占位，提速只兑现一部分 → 改 X / Y 角色的结构；sum_tp 缓冲每卡约 105 MB（到 M1024）→ 显存紧时调小 `ar.mid_max_m`。
- 臂序：tp2_m32 紧跟跑过同一串流式 kernel 的臂时多约 8 µs，现两臂互为前序 → 该例 µs 与 ÷ 对照随臂序变约 6% → 单独查。
- 多卡作业共用 GPU：TP kernel 在 GPU 内自旋等别卡，两个作业会互等到 `WAIT_S` 放弃 → 输出错且置错误位直到 `reset()`（Down_tp 也不再等本卡计数）→ 独占无影响；调用方查错误位并 reset。
- 环境：SDMA 靠 KFD ioctl 自建队列、复用 ROCr 的 doorbell，阈值只在本机（MI308X × 4，常有外部租户）测 → 升级 ROCm / 换机器时复测；SDMA 建不成自动不分块。
- 合入 roofline 的单卡改动：差异在 TP 块、TP 参数与已删的单卡代码 → 先改路径（gfx9_fp8 → a8w4/、moe_a8w4 → moe_op）、丢弃落在已删代码的 hunk，同版 black 格式化后三方合并。
## 7. 进一步阅读
- 代码入口：[mega_moe_tp_gfx942.py](../../mega_moe_tp_gfx942.py)（类、分档常量与 `TUNE`、接口约定与报错清单在 docstring）；kernel：[kernels.md](kernels.md)、[a8w4/kernels.md](a8w4/kernels.md)。
- 本卡 op：[a8w4/moe_op.py](a8w4/moe_op.py)（`_flydsl_moe_a8w4_ptpc_tp` 与 `_TPHooks` 的 docstring 是接口契约）；设计：[a8w4/README.md](a8w4/README.md)；里程碑：本分支提交历史。
<!-- mf:roadmap -->
- M1 ✅ 本提交 · 维护 · 用例按 shape 重写（约 1100 行），bench 去掉 mega_tp…
- M2 · 暂定 · 维护 · 删死代码、只给用例用的开关、可写死的配置与调试仪表（D1–D4）
- M3 · 暂定 · 维护 · 建层时加形状白名单，删 op 与 TP 层的表外形状回退
- M4 · 暂定 · 维护 · 删 kernel 侧的表外回退：decode_dedup 整个文件、非 TP …
- M5 · 暂定 · 维护 · 精简代码注释与 docstring，入口文档第 2 节改为路径表 + kern…

下一步（本提交的承诺）：M2 删死代码、只给用例用的开关、可写死的配置与调试仪表（D1–D4）；之后：M3 建层时加形状白名单，删 op 与 TP 层的表外形状回退（暂定）；M4 删 kernel 侧的表外回退：decode_dedup 整个文件、非 TP decode Down、route_sum、gemm2 TP=None 等（暂定）；M5 精简代码注释与 docstring，入口文档第 2 节改为路径表 + kernel 表（暂定）
<!-- /mf:roadmap -->
