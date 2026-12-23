# mega_moe_tp_gfx942：MI308X 的 kernel 差异

> 读法：只写 MI308X（80 CU、4 个 XCD）上与 MI300X 不同的发射设置与 kernel 变体；每节先给结论，理由、实测与试过不行的折叠在节末。
> 共用的主线（任务划分、流水线图、为什么这样排）见 [kernels.md](kernels.md) 的对应小节，那里的数字与占用都是 MI300X（304 CU）的；分档、性能与测试见 [README_MI308X.md](README_MI308X.md)。
> 数字：「1.05×」= 速度比 = 对比方案的耗时 ÷ 本方案的耗时（> 1 = 本方案快）；「快 / 慢 x%」= 耗时少 / 多 x%；「同窗」= 同一进程交替计时的 A/B。

## 1. 整体

### 1.1 设备配置与变体一览

建层按 CU 数取 `DeviceConfig`：80 CU 时档表换成 `MODELS_MI308X`，另有几项发射设置与只在 MI308X 打开的编译期变体（下表）；缺省值都是 MI300X 的原行为，所以 MI300X 的规划与编译产物不变。

| 变体 | kernel（标签省略前缀 `a8w4_`） | 用在哪（MI308X） | 改了什么 | 一个数字 | 详见 |
|---|---|---|---|---|---|
| Down WG 列数减半（jb 2） | `decode_ar`、`decode_rs` | MTP AR M 1–4、DP `M_r` 1 | Down WG 由 64 列改 32 列、个数加倍；寄存器 186 / 178 → 108–126，每 SIMD 2 → 4 个 wave | MTP AR M2 1.172× | [2.1](#21-整层单-kernel) |
| 按每 SIMD 4 wave 分配寄存器（eu 4） | `decode_rs` | Flash DP `M_r` 1 | 寄存器 130 → 128、每 SIMD 3 → 4 个 wave，不溢出 | Flash DP `M_r` 1 1.073× | [2.1](#21-整层单-kernel) |
| shared 块不按 XCD 重排 | `gateup_stream_h_*` | 全部 stream 档 | 同一 shared 块的 WG 发射号相邻 | 防 AR 大子批死锁 | [2.2](#22-stream-gateup) |
| shared 块两两配对（SH2） | `gateup_stream_h_ar_bm16_sh_q` | Flash AR M 5–640、MTP AR M 137–256 | 偶数号 shared 块的 WG 一次算两块（32 行），奇数号的直接退出：shared 权重读减半 | Flash M256 快 0.7–0.9%、MTP M256 快 1.3–1.4% | [2.2](#22-stream-gateup) |
| 两段 Down（split） | `down_stream_h_rs_bm64_sh_g128_c04` / `_c41`（Pro `_c06` / `_c61`） | Flash DP `M_r` 433–1120、Pro 201–576 | Down 按列组分两次发射，前段的路由和与推送压在后段 Down 下面 | Flash `M_r` 1024 1.016× | [2.3](#23-dp-块-64-的-stream-down-h) |
| Down 权重预取 8 个单元（LA 8） | Pro 的 `down_stream_h_rs_bm64_sh_g128_*` | Pro DP `M_r` 201–576 | 每 wave 在途的 K 单元 4 → 8，寄存器正好 256、不溢出 | Pro `M_r` 512 快 3.1% | [2.3](#23-dp-块-64-的-stream-down-h) |
| VALU 切细交织（FINE） | `gateup_lm128_rs_g128` | 全部 prefill | 解码与收尾拆成 1–7 条的单元，每条 MFMA 后跟 1–3 个 | 快 3.0–3.8% | [2.4](#24-prefill-gateup) |
| 1 块 tile 的第 2 包只解码（HALF） | `gateup_lm128_rs_g128` | 全部 prefill | 只有 1 个 64 行块的 tile 走另一份主循环：第 2 包不读写 x、不发 MFMA | 快 1.5–2.8% | [2.4](#24-prefill-gateup) |
| 每阶段两包（PACKS 2） | `down_lm256_rs_bn128_c61` | Pro 行 tile 256（`M_r` ≥ 1001）的末组 | 128 列块每阶段取两个 64 行包，每个 K128 步 2 个阶段 | Pro `M_r` 2048 快 1.1% | [2.5](#25-prefill-down-与切行-tile) |
| 短 tile 走第二个循环（SHORT） | `down_lm256_rs_bn256_*`、`lm_tiles` | 行 tile 256 的 256 列块 | ≤ 2 块的 tile 排到 tile 表末尾，按每个 K128 步 2 个阶段跑 | 快 0.8–2.9% | [2.5](#25-prefill-down-与切行-tile) |
| 偶数号 SDMA 引擎 | DP 的 SDMA 队列 | 全部 DP stream / prefill | 只用 2 / 4 / 6 号 xGMI 引擎，对端多于 3 个时几条队列共用一个 | 防等待超时 | [2.6](#26-sdma-队列与-xcd-数) |

### 1.2 分档边界的依据

- 规则与 MI300X 相同（[kernels.md 1.4](kernels.md#14-分档边界与确定性)），只是交界在 80 CU 上重测：算力约为 MI300X 的 1/4、HBM 相同，算力受限的档来得早。
- AR 的 decode 档只到 M4：M ≥ 8 时 decode 只到 1.7 TB/s（56%），stream 档同批 2.2–2.7 TB/s；AR 的 M5 起 stream 快（Flash 1.6%、MTP 10%，Pro 持平）。
- DP 的 decode 只到 `M_r` 1（Flash、MTP 的 `M_r` 2 走 stream 快 9% / 15%）；Pro DP 仍到 `M_r` 2。
- 捕获界（CUDA graph 捕获里 decode 的末批）：Flash 2、Pro 3（M4 在捕获里 stream 快 2.8% / 2.2%）；MTP 不设，jb 2 后捕获里 M4 decode 比 stream 快 15%。
- stream 档的块界按 R（每 expert 平均行数）定：块 16 用到 R6–R10（Flash AR 到 R10），Pro AR 的块 16 到 M64 不分组。
- prefill 的行 tile 256 一律从每 expert 125 行起：行 tile 128 的一项是 128 行，接近时行 tile 256 每阶段的固定开销摊得更薄。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 每个界都在两侧补点、同进程多张表轮换计时（bench 口径）；同窗对沿用 MI300X 界的表（只把 `xcds` 改 4）：57 例快 33、持平 24、慢 0。
- 先解码：Flash M1 去掉快 7.7%；Pro 只留 M1（M2 先解码慢 8.6%）；MTP 的 M1 先解码，开 jb 2 后再快 8.3%。
- 行 tile 256 对 128（同窗，比值 = 256 ÷ 128 的耗时）：Pro `M_r` 640 / 768 / 896 / 1024 为 1.033 / 1.033 / 1.146 / 0.987；Flash 1280 / 1536 / 1792 / 2048 为 1.004 / 1.005 / 1.003 / 0.976；MTP 1024 / 1216 / 1344 / 1472 为 1.001 / 1.019 / 0.988 / 0.980。交界都在每 expert 约 125 行（Flash `M_r` 2000、MTP 1333、Pro 1000）；大批用行 tile 128 慢 3.1–4.1%。
- stream 与 prefill 的交界：Flash `M_r` 1120 与 Pro 576 沿用 MI300X 的界（Pro DP 表的各界实测已最优）；MTP 从 960 前移到 746（R70）。
- 不改的设置（实测不更快或要成倍的落地区显存）：prefill 的列组与入口 WG 数、AR 子批上限、钩子 `xcds` 取 8。
- 档表的各界都换形状要重测（[kernels.md 1.4](kernels.md#14-分档边界与确定性) 的清单同样适用）。

</details>

## 2. 各 kernel 的 MI308X 变体

### 2.1 整层单 kernel

- **用在哪**：decode 档（[kernels.md 3.2 A](kernels.md#a-整层单-kernel)），MI308X 上 AR 到 M4、DP 到 `M_r` 1（Pro 2）；标签不变。
- **改了什么**：MTP 的 Down WG 由 64 列（4 个 N16 块）改成 32 列（2 个 N16 块）、个数加倍（档表行的 jb 2）；Flash DP 按每 SIMD 4 wave 分配寄存器（eu 4）。
- **任务划分**（只列 MI308X 的变体；其余变体同 kernels.md 3.2 A）：

  | 变体 | 用在哪 | 每 CU 几个 WG（受什么限） | 寄存器 → 每 SIMD 最多几个 wave | LDS / WG | WG tile | wave 数 | wave / SIMD（每个 WG → 满载） | 排布 | 每个 wave 管什么 |
  |---|---|---|---|---|---|---|---|---|---|
  | MTP AR（jb 2） | M 2–4 | 4（寄存器） | 110 → 4 | 5.6 KiB | Gate/Up 任务同 MI300X；Down WG：1 个 token × 32 列（2 个 N16 块）× 一片 | 4 | 1 → 4 | 同 kernels.md 3.2 A | Down：wave 0–2 各管 1 个路由列（2 个 N16 块），wave 3 管 shared |
  | MTP AR 先解码（jb 2） | M1 | 4（寄存器） | 108 → 4 | 5.6 KiB | 同上 | 4 | 1 → 4 | 同上 | 同上；路由 wave 等 `mid` 前先把本列 w2h 解成 FP8 操作数 |
  | MTP DP（jb 2） | `M_r` 1 | 4（寄存器） | 126 → 4 | 5.6 KiB | 同 MTP AR（jb 2） | 4 | 1 → 4 | 同上 | 同 MTP AR（jb 2）；编号最小的 4 个 Gate/Up 任务先推本卡行 |
  | Flash DP（eu 4） | `M_r` 1 | 4（寄存器） | 128 → 4 | 5.6 KiB | 同 MI300X 的 Flash DP | 4 | 1 → 4 | 同上 | 同 MI300X 的 Flash DP |

  - grid = `M`·（每 token 的 Gate/Up 任务 + 每 token 的 Down WG），编号规则同 MI300X；每 token 的数：MTP 180 + 160（jb 2；MI300X 180 + 80），Flash 288 + 160。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | MTP AR M1 / M4 | 340 / 1360 | 340 / 1360 | 4.3 / 17.0 | 约 1.1 / 4.3 轮 |
  | MTP DP `M_r` 1（M 4） | 1360 | 1360 | 17.0 | 约 4.3 轮 |
  | Flash DP `M_r` 1（M 4） | 1792 | 1792 | 22.4 | 约 5.6 轮 |

  - 寄存器峰值在 Down 的 shared wave：它一次发出本片所有块的读（JB × K 块条 16 B）；JB 4 时 36 条（144 个寄存器）让整个 kernel 到 186 个，JB 2 时 18 条。
  - 出口不变：每个 N16 块一个 wave、按片序（= 卡号序）加齐；Down 各列块独立，数值逐位不变。
- **不变量**：同一张档表的 Decode 行必须同 jb（建表时查）：Down WG 的奇偶字按 WG 编号存、每次调用翻转，jb 不同时同一编号落到别的 token，与 Gate/Up 的奇偶失步而卡死。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 同窗（对不开 jb 的同一张表）：MTP AR M1 / M2 / M4 1.083 / 1.172 / 1.095×，graph M1 / M2 1.102 / 1.171×，MTP DP `M_r` 1 1.177×；Flash DP 开 eu 4 后 `M_r` 1 1.073×。
- ATT（MTP AR M4，jb 2）：每 SIMD 常驻 3.4 / 4 个 wave；Gate/Up 段占窗口 60%，每 wave 12.2K 周期里 VALU 与 LDS 7.0K（每个任务自己量化整行 x、查小表解码），Down 段在最后一轮 Gate/Up 时进驻、等各卡 `mid`，两段只重叠约 15%。
- PR #9 的 decode 是两个 kernel（Gate/Up 与 Down 各 104 个寄存器、每 SIMD 4 wave）；本实现靠 jb 2 把单 kernel 也压到 4 wave，graph M4 41.7 对 43.5 µs。
- 不用的：Pro 开 jb 2（AR M2 慢 2%、DP 慢 8–10%，且 Pro AR 两行须同 jb）；eu 5（Flash、MTP 溢出 12–48 个寄存器）；Pro eu 4（溢出 20–69 个）。

</details>

### 2.2 stream Gate/Up

- **用在哪**：stream 档的 ②（[kernels.md 3.2 B](kernels.md#b-stream)）；不重排 shared 块对全部 stream 档生效，shared 块配对只在 Flash AR 块 16（M 5–640）与 MTP AR 的 M 137–256。
- **改了什么**：
  - 不重排：MI300X 把 shared 块按组号先排，同一 shared 块的 `I`/64 个 WG（Flash、MTP 9 个）散在整段 shared 区；MI308X 上同块成员按发射号相邻，块内的 q 同步只要这几个 WG 同时驻留。
  - 配对：shared 的 16 行块两两配对，偶数号块的 WG 读本块与下一块的块头、拼成 32 行，用块 32 的激活环几何（每槽 2 KiB、4 槽，与块 16 的 8 KiB 同一片 LDS）算 shared；奇数号块的 WG 直接退出。
  - 下一块不是 shared 块时，第二个 16 行子块的 token 置成 `M`，整段丢弃；routed 块、落地区写法与 Down 的读法都不变。
  - q 同步用偶数块自己的槽（每槽放得下 64 行的行最大），9 个列组 WG 照常计数；奇数块的槽这次不动，下次用到时它的半区已清零。
- **任务划分**（只列 MI308X 的变体；其余同 kernels.md 3.2 B）：

  | 变体 | 用在哪 | 每 CU 几个 WG（受什么限） | 寄存器 → 每 SIMD 最多几个 wave | LDS / WG | WG tile | wave 数 | wave / SIMD（每个 WG → 满载） | 排布 | 每个 wave 管什么 |
  |---|---|---|---|---|---|---|---|---|---|
  | AR 块 16 + shared 配对 | Flash M 5–640；MTP M 137–256 | 6（寄存器） | 74 → 6 | 8.1 KiB | routed 块：16 行 × 64 个通道；偶数号 shared 块：32 行 × 64 个通道；奇数号 shared 块：无 | 4 | 1 → 6 | 1×4 | 一个 16 通道的 gate 块与同通道的 up 块（两条累加链） |

  - grid = (`I`/64, 排序块上界)：同 MI300X 的 AR 块 16；MTP 137–256 再按 4 个 XCD 补到整轮。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Flash AR M256 | (9, 472) | 4248（16 个 shared 块里 8 块的 72 个 WG 直接退出） | 53.1 | 约 8.9 轮 |
  | MTP AR M256 | (9, 192) | 1728 | 21.6 | 约 3.6 轮 |

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 不重排的原因：Flash 子批 2731 行要 43 块 × 9 = 387 个 shared WG 同时驻留，80 CU 的块 64 只放得下约 320 个 → 死锁到超时（Flash 1409 行、Pro 2731 行不死锁）；代价是丢了 shared 权重的跨块 L2 复用，重开按 XCD 重排对 AR 块 16 只差 ±0.5%。
- 配对的依据：诊断里 Gate/Up 权重改读 L2 层快 14–17%（Gate/Up 真受 HBM 与每 CU 访存所限）；shared 块在 Gate/Up 段的上界 Flash 1.2 / 1.8 / 2.9%（M64 / 128 / 256）、MTP 3.9 / 6.7%（M128 / 256）。
- 实测（同窗）：几何快 0.4%，Flash M256 快 0.7–0.9%、MTP M256 快 1.3–1.4%。
- MTP 的 M ≤ 136 不配对：只有 1–2 个 shared 块时领头 WG 用块 32 的环（每 2 步一次 b、空子块照发激活读），去掉后 graph M8 / M16 快 2.7% / 1.7%、eager M8 / M16 快 1.9% / 1.2%；Flash 去掉配对在 M64–256 慢 0.6–1.1%，所以保留。
- Gate/Up 也试过（持平或更慢，撤回）：权重预取 5 → 6 步或 5 → 4 步、激活预取减一组换 7 个 wave、按 PR #9 的取法读权重、shared 块预取 2 → 3 级、shared 移到旁流单独算（eager 持平、graph 慢 1.5–2.5%）、去掉出口 q 同步的上界（eager ≤ 1.2%、graph 0）。
- 同档的 Down 也试过：权重预取 6 / 8 个单元（慢 0.6–11%）、LAG 2 → 3 加每 SIMD 4 wave（溢出、慢 2%）、出口晚查错误位与落地区改普通读（≤ 0.7%）、落地区按排序位置排布的上界（慢 0.4–2.0%）。
- 余下对 PR #9 的差距（ATT，Flash AR M128）：每 SIMD 的 K 循环吞吐相同，每 CU 访存 32.5 对 35.0 B/周期，根因没定位（已排除预取深度、wave 数、取法、q 同步、shared 块、指令数）。

</details>

### 2.3 DP 块 64 的 stream Down H

- **用在哪**：DP stream 档块 64 的 ④（[kernels.md 3.4 A](kernels.md#a-stream-down-h)）：Flash `M_r` 433–1120、Pro 201–576 分两段；MTP 的块 64 不分段。
- **改了什么**：
  - 两段：Down 按列组分两次发射，Flash 是前 4 个与末 1 个 256 列组（`_c04` + `_c41`），Pro 是前 6 个与末 1 个 128 列组（`_c06` + `_c61`）。
  - 每段 Down 后紧跟本段的路由和（只算这段列：行距仍是本卡列宽，起始列 0 / 1024，Pro 0 / 768）与推送（第 0 / 1 组），都在主流上。
  - 前段的 SDMA 推送与后段 Down 重叠，y 等两组的推送旗；每个元素的求和次序不变，数值逐位不变。
  - Pro 块 64 的 Down 权重预取 4 → 8 个 K 单元（`DOWN_H` 由 (4, 2, 4) 改 (4, 2, 8)）。
- **任务划分**（只列 MI308X 的变体；其余同 kernels.md 3.4 A）：

  | 变体 | 用在哪 | 每 CU 几个 WG（受什么限） | 寄存器 → 每 SIMD 最多几个 wave | LDS / WG | WG tile | wave 数 | wave / SIMD（每个 WG → 满载） | 排布 | 每个 wave 管什么 |
  |---|---|---|---|---|---|---|---|---|---|
  | Flash DP 块 64，两段 | `M_r` 433–1120 | 1（寄存器，也受 LDS） | 230 → 2 | 39.1 KiB | 64 行 × 256 列，整个 K（前段发列组 0–3、后段发列组 4） | 8 | 2 → 2 | 1×8 | 32 列（2 个 N16 块）× 块里有效的 M16 块 |
  | Pro DP 块 64，两段 + LA 8 | `M_r` 201–576 | 2（寄存器） | 256 → 2 | 25.1 KiB | 64 行 × 128 列，整个 K（前段发列组 0–5、后段发列组 6） | 4 | 1 → 2 | 1×4 | 同上 |

  - grid = (本段的列组数, 排序块上界补到 4 个 XCD 的整轮, 1)：x 维只发本段的列组（编号再加段首列组），两次 XCD 重映射都按本段的列组数做。

  | 例子 | grid | WG 数 | 每 CU | 几轮 |
  |---|---|---|---|---|
  | Flash DP `M_r` 1024（M 4096） | 前段 (4, 832)、后段 (1, 832) | 3328 + 832 | 41.6 + 10.4 | 约 41.6 + 10.4 轮 |
  | Pro DP `M_r` 512（M 4096） | 前段 (6, 832)、后段 (1, 832) | 4992 + 832 | 62.4 + 10.4 | 约 31.2 + 5.2 轮 |

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 收尾露在 Down 之后（kernel trace）：路由和 15–17 µs、推送 5 µs、y 89–105 µs，Flash `M_r` 1024 合计 111 µs、Pro 512 125 µs，其间 CU 基本空闲、等 3 个 SDMA 引擎推完。分两段后收尾 Flash 约 100、Pro 55 µs。
- 实测（同窗 24 轮）：Flash `M_r` 1024 1.016×、512 1.004×，Pro 512 1.008×；MTP 的块 64 与 Pro 256 持平（0.996 / 0.999），所以 MTP 不分段。
- 代价：多一次 kernel 边界（约 10–14 µs）；末段并行度低（Pro 末段做 1/7 的活要 131 µs）；Flash 的 y 仍要等最慢一卡（卡间差约 50–80 µs）。
- 路由和与推送放侧流更慢：侧流的路由和（4 × CU 数个 WG）抢后段 Down 的 CU，后段多 37 µs。
- LA 8（Pro，同窗，比值 = LA 8 ÷ LA 4 的耗时）：`M_r` 256 / 384 / 512 为 0.992 / 0.980 / 0.969；LA 6 为 0.975、LA 2 为 1.021（`M_r` 512）。ATT：本段窗口短 7%，等 VALU 由 46% 降到 40%。
- tile 与 wave 实验（比值 = 变体 ÷ 现配置）：Flash 4 wave 的 (4, 2, 4) / (4, 4, 4) 1.21 / 1.10–1.13；LA 4 / LA 12 1.00–1.02；块 32（每 CU 两个 WG）1.10–1.12；Pro 块 32 1.16–1.19。
- 用 prefill 的持久化乒乓代替块 64：Flash `M_r` 1024 1.068、MTP 512 1.286、Pro 512 1.283，中批输给块 64。
- Flash 块 64 用 8 wave 最好：要每 CU 放两个 WG 得把 LDS 降到 32 KiB 以下，只有块 32 做得到，但更慢。
- 余下的差距（ATT，Flash `M_r` 1024）：Down 每 CU 1 个 WG，MFMA 忙 39%，q 换段的 b 与写 LDS 约占 21%；Pro 512 的 MFMA 忙 42.5%，等 VALU（int4 解码）约 40%。
- 也试过：Pro prefill 入口 WG 16 → 64（持平：那 124 µs 是跨卡等待）；stream Gate/Up 关 v_pk（持平）；Down 提前发下一单元的激活读（慢 0.2–2.2%）。

</details>

### 2.4 prefill Gate/Up

- **用在哪**：DP prefill 档的 ②（[kernels.md 3.2 C](kernels.md#c-prefill-大行-tile-版)），三种层都开 FINE 与 HALF；4 个 XCD 各一条票队列（MI300X 的 Flash、Pro 是 8 条）。
- **改了什么**（叠在 kernels.md 3.2 C 的主路径图上）：
  - FINE：计算部分的 VALU 切成 1–7 条的单元、每条 MFMA 后跟 1–3 个单元。
  - FINE 的切法：解码切成查表（4 条）、取半字节（2 条）、每半字（3 条）；收尾 1 切成每个值的限幅（6）、exp（5）、SiLU（7）、bf16（5）与 |最大|（4）。
  - FINE 的切法（续）：收尾 2 切成组最大（6）、scale（7）、倒数（5）、量化（7）、写出（4）；算式与原来逐位一致。
  - HALF：只有 1 个 64 行块的 tile 走另一份主循环：p = 0 的阶段不往环里写第 2 包的 x，p = 1 的阶段不读 x、不发 MFMA，只解码权重与做收尾单元。
  - HALF 的范围：项首与项尾的展开阶段沿用原代码，只换中间的主循环。
- **数据放置与资源**：同 MI300X（253 个寄存器、每 CU 1 个 WG、两组 wave 乒乓）；FINE 不加寄存器，HALF 多一份主循环的代码。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 瓶颈（ATT，Flash `M_r` 2048，频率不降）：主循环 MFMA 忙 87.5%，但每项头 16 个阶段的收尾 VALU（每阶段约 130 条、含 exp 与倒数）成块出现，MFMA 影子只盖住 47–56%。
- FINE：同窗快 3.0–3.8%（三例）；HALF：1 块 tile 在每 expert 约 128 行时占 31%，同窗快 1.5–2.8%。
- 开 FINE 与 HALF 后 Pro `M_r` 2048 的 Gate/Up 约 344 TFLOPS，与 EP 的 348 持平（kernel trace）。
- 试过不行：收尾按 16 行块隔 2 个阶段摊开（0.98–0.99×）；推迟 shared 的 Down GEMM（持平）。

</details>

### 2.5 prefill Down 与切行 tile

- **用在哪**：DP prefill 档的 ④（[kernels.md 3.4 B](kernels.md#b-prefill-大行-tile)）；只在行 tile 256（P 4）：PACKS 2 给 128 列块（Pro 末组），SHORT 给 256 列块。
- **PACKS 2**：Pro 末组的 128 列块每个阶段取两个 64 行包（每个 K128 步 2 个阶段，原来 4 个），每阶段 32 条 MFMA；LDS 环每槽放两包，组 scale 一次读两包的。
- **SHORT**：切行 tile 的 kernel 先把 ≤ 2 块的 tile 排到 tile 表末尾（两部分各按 expert 序），并记下长 tile 的个数。
  - 计数打包成一个字：低 16 位是长 tile 数，高 16 位是短 tile 数，一次扫描排好两部分。
  - Down 的项循环分成两个：长 tile 照原样每个 K128 步 4 个阶段；短 tile 按行 tile 128 的排法跑（p = 0 发读权重块、p = 1 解码写进 LDS），每个 K128 步 2 个阶段。
  - 两个循环之间照常携带下一项的前两个 mid 包、首个组 scale 与 K128 步 0 的权重。
  - 本 WG 在长 tile 上的项数由项号随 k 单调推出：k_long = ⌈(长 tile 数 · 列块数 − 首项号) / CU 数⌉。
  - Flash 与 MTP 的前组还接过末组余下的 tile（整轮）：余数比短 tile 多时整组都走第一个循环。
- **数值**：两种排法只改阶段与项的顺序，每个输出元素的求和次序不变，逐位不变。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 瓶颈（ATT，Pro `M_r` 2048）：Down 只有 243 TFLOPS（前组 MFMA 忙 66.5%），空闲里内存段的 SALU 30–35%、VALU 25%；1 块 tile 占前组项数的 41%，每项却约要整 tile 的 71% 时间。
- 实测（同窗）：PACKS 2 Pro `M_r` 2048 快 1.1%；SHORT Pro 2048 / Flash 4096 / Pro 4096 快 2.0 / 2.9 / 0.8%。
- 两种项体不能并进一个条件分支：合流会让 256 个寄存器的 4 阶段项体溢出（60 B），所以分成两个循环；SHORT 只在循环外有 8 B 的 scratch。
- 不做的：256 列块也开 PACKS 2（溢出 76 B）；缺块的阶段不读写 mid（持平）。
- 余下的差距：权重解码仍在内存段（每 K 块 64 条 VALU），项是静态分配；要更快得改成按票动态分项、把解码移出内存段（要新写 kernel）。

</details>

### 2.6 SDMA 队列与 XCD 数

- **SDMA 引擎**：MI308X 只在 2 / 4 / 6 号 xGMI 引擎里取，优先取拓扑推荐的，对端多于 3 个时几条队列共用一个引擎（8 卡 7 条队列用 3 个）。其余同 [kernels.md 2.3](kernels.md#23-跨卡同步)。
- **XCD 数**：钩子 `xcds` 三种层都是 4（设备的实数）；它决定 stream 档的 XCD 分组、prefill 的票队列数与 Down 的 XCD 轮转。

<details><summary>为什么这样排 · 实测 · 试过不行的</summary>

- 本机每卡只有偶数号引擎执行 kernel 写门铃的提交（约 3 µs），奇数号 2 s 内从不执行（GPU0–4 全测）。
- 按拓扑推荐常取到 5 / 7 号：段旗迟到 4–10 s，之后旧提交的 POLL 对上新一代的段计数，队列永久错位（读回的读指针停在旧提交），每次调用的空闲等待都超时。
- 8 卡 7 个对端只有 6 个 xGMI 引擎，原逻辑建队列时就报错。
- 共用引擎是安全的：同引擎的两条队列互不阻塞，一条卡在 POLL 时另一条照常执行（4 µs）。
- 换机或升级驱动 / 固件后要复测：每个引擎提交一个 kernel 写门铃的包，看 2 s 内是否执行。
- `xcds` 取 8 在 MI308X 上不更快（XCD 数只影响分活与 L2 局部性，重排是双射）。

</details>

## 3. 资源与占用一览（MI308X 的变体）

占用取自 80 CU 规格的编译产物（寄存器按 8 个一档分配，每 SIMD 512 个、至多 8 个 wave；LDS 每 CU 64 KiB）；其余 kernel 同 [kernels.md 第 4 节](kernels.md#4-资源与占用一览)。

| kernel（MI308X 变体） | 详见 | VGPR / SGPR / LDS 字节（scratch） | 每 CU 几个 WG（受什么限） | wave / SIMD（满载） |
|---|---|---|---|---|
| `decode_ar` MTP（jb 2 · 先解码 + jb 2） | [2.1](#21-整层单-kernel) | 110 / 88 / 5744 · 108 / 88 / 5744 | 4（寄存器） | 4 |
| `decode_rs` MTP（jb 2）· Flash（eu 4） | [2.1](#21-整层单-kernel) | 126 / 92 / 5744 · 128 / 102 / 5744 | 4（寄存器） | 4 |
| `gateup_stream_h_ar_bm16_sh_q`（配对） | [2.2](#22-stream-gateup) | 74 / 76 / 8320 | 6（寄存器） | 6 |
| `down_stream_h_rs_bm64_sh_g128_c04` / `_c41`（Flash） | [2.3](#23-dp-块-64-的-stream-down-h) | 230 / 89 / 40080 | 1（寄存器，也受 LDS） | 2 |
| `down_stream_h_rs_bm64_sh_g128_c06` / `_c61`（Pro，LA 8） | [2.3](#23-dp-块-64-的-stream-down-h) | 256 / — / 25744 | 2（寄存器） | 2 |
| `gateup_lm128_rs_g128`（FINE + HALF） | [2.4](#24-prefill-gateup) | Flash 253 / 106 / 41040，Pro 253 / 106 / 47200 | 1，常驻 | 2 |
| `down_lm256_rs_bn128_c61`（Pro，PACKS 2） | [2.5](#25-prefill-down-与切行-tile) | 188 / 106 / 49152 | 1，常驻（LDS） | 2 |
| `down_lm256_rs_bn256_*`（SHORT） | [2.5](#25-prefill-down-与切行-tile) | 256 / 104–106 / 49152（8 B） | 1，常驻 | 2 |
