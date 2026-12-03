# a8w4（TP 层的本卡 A8W4 MoE：FP8 按 token 激活 × MXFP4 routed + FP8 shared expert）：op 与 kernel 设计
<!-- 设计文档标准（skill myflow-review）：读者是 tech lead，10 分钟读完，只靠本文能回答
     做什么 · 整体怎么做 · 为什么这样做 · 做到什么程度 · 风险与下一步。
     正文 ≤150 行；一行只说一件事（≤120 字，链接地址不计）；每节第一句是结论；只写当前设计（过程写在提交信息里）；
     接口细节、报错清单、数据格式留在代码 docstring，这里只给链接。这些注释读者看不到，也不计入篇幅。
     本文是 TP 层（上一级 README）的子文档：只讲每卡的 op 与 kernel，跨卡求和、性能验收与用例见上一级。 -->
## 1. 目标与范围
本目录是 TP 层 `MegaMoeTPGfx942` 每卡的计算：在本卡 I 切片上算整个 MoE，末步经钩子交给 TP 层做跨卡求和。
- 来源：由 moe-a8w4-roofline 的单卡 op 精简而来（kernel 文件名不变；op 改名 [moe_op.py](moe_op.py)，只留 TP 入口）；只有 TP 层调用。
- 调用：构造 / `set_weights` 时 `prepare_moe_a8w4_ptpc_weight` 转一次权重；每次 forward 调 `_flydsl_moe_a8w4_ptpc_tp`。
- 输入：bf16 x [M, H]（或 TP 层量化好的 FP8 行 + 行 scale）、路由 [M, topk(+1)]，id −1 为屏蔽、末列为 shared（id E）。
- 输出：本卡 bf16 部分和，或钩子里跨卡求和后的整层 / home 卡输出（见 [TP README](../README.md) 第 2 节）。
- 形状：Qwen3.8-Flash-Next TP2 / TP4（H2560、E513、topk 11、I 320 / 160→192）；DeepSeek-V4.1-Flash 主干 / MTP TP4
  （H5120、E384 / 128 + FP8 shared、topk 6 / 3、I576、swiglu_limit 10）；其余形状走规则默认。
- 精度：x 与 mid 按行量化成 FP8（scale = amax/240，商逐位等于 IEEE 除法）；验收随 TP 层（独立 FP32 参考）。
- 不做：EP / expert_mask、bias、SiLU 以外的激活、gfx950。
## 2. 总体设计
权重经 LUT 解成 fp8 走 fp8 MFMA；激活按行量化；按 M 与每 expert 行数分四档；shared 有混合、槽对、折叠三种；全文见 [kernels.md](kernels.md)。
```text
加载时 prepare_moe_a8w4_ptpc_weight：mxfp4 → 私有布局（按 MFMA K 序排的 fp4、每 32-K 组 delta、每通道因子），I 补零到 64 的倍数
  [shared FP8：块 scale 先折叠成每行 2 的幂 → e4m3fn 转 fnuz（scale ×2）→ I 补零 → shuffle(16,16)，作 expert E]
_flydsl_moe_a8w4_ptpc_tp(x, weight, 路由, output, hooks)：无 host 同步，可被 graph 捕获；out 未 4 B 对齐时写对齐缓冲再拷回
  decode：[行量化(x)] → Gate/Up decode（WG 管一条路由）→ mid f32 → [行量化(mid) → 槽对版] Down decode（WG 管一个 token）→ out
    混合（带 shared、M·topk·I ≤ 10368）：两个 kernel 的 SHARED 变体，shared 作末路（FP8 直读；Down 末 wave，DS 末 2 wave）
    槽对（带 shared、超混合上限、M ≤ 7、Down 跨卡求和时）：混合 Gate/Up → 行量化(mid) → 槽对 Down 多一个 shared wave
  H5120 去重（M8–10）：计划 + 行量化(x) → Gate/Up 去重（组首 WG 算同 expert 的 2 条路由）→ 行量化(mid) → 槽对 Down → out
  流式：prep（排序成 16 / 32 / 64 行的块 + 一行一 wave 量化 x + 清零 out）→ Gate/Up 流式 → [行量化(mid)] → Down 流式原子加进 out
  prefill：prep（64 行的块；≤64 个排序 WG）→ Gate/Up prefill（gather xq 行；路由多时持久化）→ mid f32（钩子要时 bf16）→ 行量化(mid)
    → Down prefill（× 通道因子 × ms × 路由权重，写 loc_ids）→ routes bf16（≥ 768 MiB 时 nt 写）→ route_sum → out
  折叠（带 shared 的其余调用）：shared GU GEMM(xq) → shared_mid（SiLU(L)·up、行量化、× 权重）→ shared Down
    → 写 out（槽对 / 原子 Down 加在其上）或 routes 末尾 M 行；prefill 档外在侧流；首列 −1 或末列非 E 时丢 shared
钩子 _TPHooks（TP 层给，None 的项用本卡 kernel）：换 decode 的 Down、流式 / prefill 的 Down 与末次规约（跨卡求和）；
  流式 Down 改写 route 行（逐位可复现）；TP2 大 M 的 prefill 按 token 分块（moe_sorting 排序，块的 Gate/Up 收 CHUNKED）；
  另给 decode 上限与只改调度的选项：预量化行（x_scale）、流式 Down 的 PIPE / SLIM；prefill 的 bf16 mid（prefill_mid）
I 补零的权重：decode 与流式档的 kernel 跳过补零的通道块 / K 半段（_unpad_inter，按权重自动，结果不变）；prefill 照算
```
| 输入范围 | 路径 | 为什么 |
|---|---|---|
| H<4096 且 GU 网格 < 2560 WG；H5120 到 M10；其余到 M7（不超 TP 上限） | decode（放不下改流式；GU 不收的 H>4096 按档外规则，即流式） | M1 快 2.6–5.8 倍 |
| （decode）H<4096 或 5120、M ≥ 4 或 topk > 16（decode_tp 从 M3）、w2 ≤ 4 GiB | 先量化 mid，Down 用槽对版 | 16 B 读两槽 |
| （decode）H5120、I%128≠0、M8–10 | 只去重 Gate/Up（组 2），Down 用槽对版 | I576 非 128 倍数；M8 比逐路由快 1.5% |
| decode 档外，每 expert ≤44 行（H≥4096、I<512 为 256；I>960 为 28） | 流式：排序块 16（≤12 行）/ 32（≤28）/ 64 | 读权重为主；上限内比 prefill 快 2–7% |
| （流式）BM ≥ 32、H < 4096 且累加器 ≤ 96 VGPR（H2560 BM64 到 56 行） | Gate/Up 一个 WG 管全部 I、尾部量化 | 省一次行量化；H4096 时轻 wave 更快 |
| （流式 Down）默认；块 64、I 512–960 用 8 wave | 原子加进清零的 out；5 种 tile | 免 routes 读写与求和；8 wave 快 9–16% |
| （H5120）流式路由 ≥ 4096；prefill 路由 ≥ 16384 | 流式上限 24 行（I<512 为 48）；按 XCD 分块 | 流式快到约 26 行（I576）；XCD 快 1–4% |
| （prefill）路由≥65536（H2560–4095）、262144（H4096–5119、I≥512）、98304（H≥5120、E≥256） | GU 持久化 | 0.88–0.98× |
| （prefill）钩子给 prefill_mid（TP 的 Qwen TP2 / TP4、ds TP4） | GU 收尾 RNE 写 bf16 mid，行量化读 bf16 | mid 读写减半：行量化快 20–34% |
| 其余 M | prefill BM64·BN128·TK128；64·I_pad > 64 KiB 走流式 | 多行共用权重；TK128 的 LDS 与寄存器减半 |
| （prefill）I ≥ 256 且排序块少；I > 512 且 WG > 80 | Down 的 H 切给 2 / 4 个 WG；激活分两段 | 末轮少空闲（M2048 快 10%）；每 CU 2 WG |
| 带 shared：decode 档、M ≤ 10、M·topk·I ≤ 10368、≤ 16 列 | 混合：shared 作末路 | 不另起 kernel；MTP TP8 M5 为折叠的 0.63 |
| 带 shared、超混合上限、M ≤ 7、Down 跨卡求和 | 槽对：混合 Gate/Up + 槽对 Down 多一 wave | 不起侧流；DS M5–6 比折叠快 2–4% |
| 带 shared 的其余调用 | 折叠进末次规约；GU 每块输入 ≤ 200 MiB | 省量化与相加；GU 块超 MALL 慢 19% |
| （折叠）每块 M ≥ 769（I ≤ 384）/ 1024（I576） | shared Down 自写：4 / 8 wave 与持久乒乓按估计时间选 | 只读真实 K；I576 为 preshuffle 的 0.68–0.93× |
- decode：GU 每 WG 管一条路由的 16 通道（核内量化版 ⌈块数/CU⌉ 为偶数时 2 块）；Down 每 WG 管一 token 的 32 通道、每列一 wave
- 流式：GU 每 wave 管 G 对 gate/up 块，权重直读 VGPR 提前 P 步，激活经 LDS 环；Down 激活留 VGPR/LDS，权重提前 1–2 对
- prefill：GU 4 wave 或每 CU 1 WG 持久化乒乓，权重提前 2 tile；Down 的 mq 驻留 VGPR，逐 64 列块解码与下块读穿插 MFMA
- 钩子换下的 kernel（decode_tp、sum_tp、tp_reduce、Down_tp）见 [TP kernels.md](../kernels.md)；prefill Down 的 `TP=` /
  `CHUNKED=` 变体即 Down_tp 的计算体，持久化 Gate/Up 也收 `CHUNKED`（规则 PT11）
## 3. 关键决策
routed 输出除原子加（容差内）外与移植源 pyhip M17 逐位相同（只改读取宽度、解码、量化与预取）；跨卡求和只换末步，kernel 体不分叉。
| 决策 | 备选 | 为什么 | 代价 / 限制 |
|---|---|---|---|
| fp4 按 MFMA K 序预排；每 lane 读 16 B | 解成 bf16；8 B 读 | 流式读指令 226→126；decode VGPR 153→87 | prefill Down 仍 8 B；delta>11 按 0 |
| 排序用自写 prep（排序与量化 x 一次 launch，排序 WG ≤ 64） | Opus 排序 + 行量化 | M4096 前端快 1.6–2.5 倍 | 块内顺序不定（结果不变）；TP2 分块用 moe_sorting |
| 行量化商逐位等于 IEEE 除法，每行一次倒数 + FMA 修正 | 乘倒数不修正；逐值除法 | 不翻转量化；逐值除法约占 decode wave 1/3 VALU | 极端行逐值除 |
| decode 档不排序、按 GU 网格划界；行少时小块流式、原子 Down | 全走 BM64；按 M 划界 | BM64 在 M128 时约 95% 是填充 | 四套 kernel；原子加不逐位确定 |
| shared 作 expert E：混合 / 槽对（decode）或折叠（其余） | split 后相加；按 M 划界 | 省量化与相加；混合 wave 随 topk·I 增 | 占末列；未对齐的 out 多拷贝一次 |
| 跨卡求和经编译期钩子（`_TPHooks`）换末步 | TP 另写一套 kernel | 钩子关时 kernel 与 ISA 不变，一套代码 | 共用函数带 TP 参数 |
## 4. 性能与精度
本卡 op 不单独验收：性能与精度随 TP 层的 66 例 bench 与 FP32 参考（[TP README](../README.md) 第 4 节）。
- 逐 kernel 的 roofline、可达上限与差距分解在 [kernels.md](kernels.md) 各节末（单卡口径）：解码 VALU 与每 kernel 固定开销占大头。
- 精度参考：独立 FP32（MXFP4 / FP8 精确反量化，x、mid 逐 token FP8；bf16 mid 先舍入）；shared 只用随机权重（ds 按行 scale、MTP 块 scale）。
## 5. 测试覆盖
用例在 TP 层的测试文件（[TP README](../README.md) 第 5 节）：基本功能（每条路径一行）与 bench 经 TP 层覆盖各档；op 不单独测。
- 掩码路由与 padding 行、int64 / BF16 列视图路由、未对齐 out（AR 偏 2 B）：TP 基本功能每例的两次调用。
- Gate/Up 的 MID_BF16：只经 prefill 行的 bf16 参考判据与精度守护（bf16 参考 ≤ 按行量化 × 1.05），舍入细节不逐位核。
- 未覆盖：shared GEMM 按行分块（GU 输入 > 200 MiB、两次 GEMM > 65536 行；bench 最多 32768 行）、表外 hidden 的分档。
- 只间接覆盖：布局、行量化商、排序与各 tile 的逐位格式，只经端到端的 FP32 判据（位错可能藏在容差内）。
## 6. 风险与待定
- 固定开销：每 kernel 约 2.3–2.5 µs、每 WG 序言 1.5–2.7 µs → decode 差距的约四成；只能少发 kernel 与 WG。
- FP4 解码 VALU：每 16 值 14 条，已到 4 位存储 + v_perm 的下限 → 流式块 16 GU 差距的六成；只能少解码（复用、分摊）。
- 表外形状：GU 不收的宽 hidden（> 4096 且非 5120）在 decode 档内也走流式（任意 I_pad），用例不再测 → 用到时再测、再调性能。
## 7. 进一步阅读
- 代码入口：[moe_op.py](moe_op.py)（`_flydsl_moe_a8w4_ptpc_tp` 与 `_TPHooks` 的 docstring 是与 TP 层的接口契约；分派规则与常量）；任务划分见 [kernels.md](kernels.md)。
- kernel：[gemm1_a8w4.py](gemm1_a8w4.py)、[gemm2_a8w4.py](gemm2_a8w4.py)、[decode_a8w4.py](decode_a8w4.py)（含混合）、
  [decode_dedup_a8w4.py](decode_dedup_a8w4.py)（H5120 去重）、[stream_a8w4.py](stream_a8w4.py)、[shared_a8w4.py](shared_a8w4.py)、
  [quant_a8w4.py](quant_a8w4.py)、[common_a8w4.py](common_a8w4.py)（私有布局）、[chunks_a8w4.py](chunks_a8w4.py)（TP2 分块的块列表）。
- 移植源：[pyhip M17 README](https://github.com/luocheng25/pyhip/blob/moe-ptpc-a8w4-r2-M17/src/pyhip/ops/moe/flydsl/moe_gemm_2stage/README.md)；TP 层：[README](../README.md)、[kernels.md](../kernels.md)。
