# mamba-moonbit

[![CI](https://github.com/2d5rrr333/mamba-moonbit/actions/workflows/stable_check.yml/badge.svg)](https://github.com/2d5rrr333/mamba-moonbit/actions/workflows/stable_check.yml)
[![mooncakes.io](https://img.shields.io/badge/mooncakes.io-2d5rrr333%2Fmamba--moonbit-orange)](https://mooncakes.io/docs/2d5rrr333/mamba-moonbit)

纯 **MoonBit** 实现的 Mamba-1 / Mamba-2 / Mamba-3 **float32 推理库**，无任何 C/C++ FFI，默认 SISO，保留 MIMO 开关。
支持 `(batch, seq_len, d_model)` 整段前向（prefill）与带状态缓存的单步增量解码（decode）。

- 目标平台：`native`、`wasm`、`wasm-gc` 均已验证可构建（依赖 `matrixlt/ml_kernels` 的纯 MoonBit V128 内核）。
- 依赖：`matrixlt/tensor@0.2.0`、`matrixlt/ml_kernels@0.2.0`。
- 测试：24 个测试，含 NumPy 独立参考生成的 golden 数值测试、SSD vs recurrent 一致性、Mamba-3 λ=1 退化等价性、复数旋转状态（含 β 项旋转回归）、BCNorm、MIMO、形状/边界错误与端到端有限性测试。

## 环境要求

- MoonBit 工具链，`moonc` ≥ `1.0.0-rc3`（本机验证环境：`moon 0.1.20261218`、`moonc v1.0.0-rc3`）。
- 支持目标：`native`（推荐，示例默认运行目标）、`wasm`、`wasm-gc`；纯 MoonBit，无 C/C++ FFI，无其他系统依赖。

## 安装与使用

已发布到 [mooncakes.io](https://mooncakes.io/docs/2d5rrr333/mamba-moonbit)，在已有 MoonBit 模块中引入：

```bash
moon add 2d5rrr333/mamba-moonbit
```

- 依赖方在 `moon.pkg` 中使用 `import { "2d5rrr333/mamba-moonbit" @mamba }`（本仓库的 `cmd/main/moon.pkg` 即为示例写法）。
- 本地开发阶段也可将本仓库作为本地路径依赖引入，模块名同为 `2d5rrr333/mamba-moonbit`。
- 在本仓库内可直接运行示例或测试：
  ```bash
  moon run cmd/main
  moon test
  ```
- 依赖声明见 `moon.mod`：`matrixlt/tensor@0.2.0`、`matrixlt/ml_kernels@0.2.0`。

## 快速开始与运行示例

完整可运行版本见 `cmd/main/main.mbt`（固定种子的确定性权重，构造 Mamba-1 并跑 forward + 2 次 step，再构造 Mamba-2 与 Mamba-3 复数模型各跑一次 forward，打印形状、前 4 个元素与校验和）。

```bash
moon run cmd/main
```

预期输出摘要（5 行，确定性可复现）：

```text
Mamba-1 forward: shape=[1, 8, 8] first4=[0.054498184, -0.072608136, -0.070614874, -0.0022054706] sum=-2.711678
Mamba-1 step 1: shape=[1, 8] first4=[0.054491214, -0.07259624, -0.070583396, -0.0021880802] sum=-0.33896306
Mamba-1 step 2: shape=[1, 8] first4=[0.054537054, -0.07263544, -0.07063684, -0.0022342678] sum=-0.33891883
Mamba-2 forward: shape=[1, 8, 8] first4=[-0.038874798, -0.054886904, 0.0013176857, 0.088068925] sum=-0.20265836
Mamba-3 forward (complex): shape=[1, 8, 8] first4=[0.07895155, 0.03966973, 0.010645136, -0.046112932] sum=0.27259395
```

下面的代码片段为 API 用法示意（`nocheck`，权重变量需由调用方准备；完整可运行代码以 `cmd/main/main.mbt` 为准）。

```moonbit nocheck
// moon.pkg 中需要引入本库：import { "2d5rrr333/mamba-moonbit" @mamba }

///|
test "mamba1 forward and incremental decode" {
  let cfg = @mamba.Mamba1Config::new(
    8,
    d_state=4,
    d_inner=8,
    d_conv=4,
    dt_rank=2,
  )
  // 权重均为 @tensor.Tensor；Linear 权重布局 [out_dim, in_dim]
  let in_proj = @mamba.Linear::new(in_proj_w) // [2*d_inner + dt_rank + 2*d_state, d_model]
  let dt_proj = @mamba.Linear::new(dt_proj_w) // [d_inner, dt_rank]
  let conv = @mamba.DepthwiseConv1d::new(
    8,
    4,
    conv_w,
    bias=conv_b, // conv_w: [8, 4], conv_b: [8]
  )
  let out_proj = @mamba.Linear::new(out_proj_w, bias=out_b)
  let model = @mamba.Mamba1::new(
    cfg, in_proj, dt_proj, dt_bias, conv, a_log, d_vec, out_proj,
  ) // a_log: [8, 4], d_vec: [8]

  // 1) 整段 prefill: x 形状 [batch, seq_len, d_model]
  let state = @mamba.Mamba1State::new(cfg, 1)
  let y = model.forward(x_tensor, state~) // Tensor [1, T, 8]

  // 2) 单步增量解码: x_step 为 [batch * d_model] 连续 FixedArray
  let y_step = model.step(x_step_flat, state) // FixedArray[batch * 8]
}
```

Mamba-2 与 Mamba-3 的使用方式完全一致：`Mamba2Config::new` / `Mamba3Config::new`、`Mamba2::new` / `Mamba3::new`、`Mamba2State` / `Mamba3State`，同样提供 `forward(x, state?=...)`、`forward_raw(x, batch, seq_len, state)` 和 `step(x_flat, state)`。

### Mamba-2 SSD 矩阵 API

```moonbit nocheck
// x: [batch, seq_len, nheads*headdim], dt: [batch, seq_len, nheads]
// B/C: [batch, seq_len, ngroups*d_state], A/D: [nheads]

///|
let rec = @mamba.mamba2_ssd_forward_recurrent(
  cfg,
  x,
  dt,
  b,
  c,
  a,
  d,
  batch,
  seq_len,
  initial_state=init_state,
)

///|
let ssd = @mamba.mamba2_ssd_forward_chunked(
  cfg,
  x,
  dt,
  b,
  c,
  a,
  d,
  batch,
  seq_len,
  chunk_size=16,
  initial_state=init_state,
)

///|
let par = @mamba.mamba2_ssd_forward_parallel(
  cfg,
  x,
  dt,
  b,
  c,
  a,
  d,
  batch,
  seq_len,
  initial_state=init_state,
)
// rec.y / rec.final_state 与 ssd/par 在浮点误差内一致
```

### Mamba-3 低层扫描 API

```moonbit nocheck
// 单 head：x[seq_len, channels], dt[seq_len], lambda[seq_len], b/c[seq_len, d_state]
// 可选 theta[seq_len, d_state/2] 启用 2x2 旋转块复数状态

///|
let out = @mamba.mamba3_scan(
  x,
  dt,
  a_scalar,
  lambda_vec,
  b,
  c,
  d_scalar,
  seq_len,
  channels,
  d_state,
  initial_state=init_state,
  theta=theta_angles,
)
// out.y, out.final_state, out.prev_b, out.prev_x
```

## 公式推导摘要

记输入为 `u_t ∈ R^{d_model}`，时间步 `t`。三个模型共享因果 depthwise conv1d（`d_conv=4`）、SiLU 激活和输出门控：
`out = out_proj(y ⊙ SiLU(z))`。

### Mamba-1（S6，Gu & Dao 2023）

1. `[x, z, dt_raw, B, C] = split(in_proj(u))`
2. `x = SiLU(causal_dwconv(x))`
3. `dt = clamp(softplus(dt_proj(dt_raw) + dt_bias), dt_min, dt_max)`，`A = -exp(a_log)` 为负对角参数（`[d_inner, d_state]`）
4. 离散化（Euler 形式，按任务约定）：`A_bar = exp(dt · A)`，`B_bar = dt · B`
5. 选择性扫描（论文 Eq. (1)-(4)）：
   - `h_t = A_bar ⊙ h_{t-1} + B_bar ⊙ x_t`
   - `y_t = C_t · h_t + D ⊙ x_t`
6. `out = out_proj(y ⊙ SiLU(z))`

### Mamba-2（SSD，Dao & Gu 2024）

- `A` 参数化为每个 head 的标量乘以单位阵：`A_h = -exp(a_log_h)`，`A = A_h ⊗ I_P`。
- `dt_t` 每个 head 一个标量；`B_t, C_t` 按 `ngroups` 分组共享，要求 `nheads % ngroups == 0`。
- 离散化：`α_t = exp(dt_t · A_h)`，`γ_t = dt_t`。
- Multi-head recurrent 前向（`headdim = P`）：
  - 状态 `H_t ∈ R^{N × P}`，`H_t = α_t H_{t-1} + γ_t B_t x_t^T`
  - 输出 `y_t = C_t^T H_t + D_h x_t`
- **SSD 矩阵形式**：对长度为 `L` 的 chunk，记块内累积衰减 `L_i = Σ_{s=0..i} dt_s A_h`，
  构造下三角矩阵 `M[i,k] = exp(L_i - L_k) · (C_i · B_k) · dt_k`（`k ≤ i`，否则为 0），则
  - 块内输出 `Y = M X + exp(L_i) · C_i^T H_prev + D_h ⊙ X`
  - 块间状态 `H_end = exp(L_last) H_prev + Σ_k exp(L_last - L_k) dt_k B_k x_k^T`
  - 当 `chunk_size ≥ seq_len` 时即为整序列 parallel 形式；`chunk_size` 分段实现见 `mamba2.mbt`，并在测试中与 recurrent 形式逐元素对比。

### Mamba-3（ICLR 2026）

- **指数-梯形离散化（Eq. (3)/(4)）**：
  - `α_t = exp(Δ_t A_t)`，`β_t = (1 - λ_t) Δ_t α_t`，`γ_t = λ_t Δ_t`
  - `λ_t = sigmoid(proj_λ(x_t) + λ_bias) ∈ [0, 1]` 数据相关
  - 梯形递推：`h_t = α_t h_{t-1} + β_t B_{t-1} x_{t-1} + γ_t B_t x_t`
  - 当 `λ_t = 1` 时 `β_t = 0, γ_t = Δ_t`，递推严格退化为 Mamba-2 的 `h_t = α_t h_{t-1} + Δ_t B_t x_t`（测试验证低层与完整模型均与 Mamba-2 对齐）。
- **复数状态更新**（论文 Eq. 1 / Eq. 5–11）：状态按 2×2 旋转块（RoPE 风格）更新
  - `R_t = [[cos θ_t, -sin θ_t], [sin θ_t, cos θ_t]]`（每个 `(2j, 2j+1)` 状态对共享旋转角）
  - `h_t = α_t R_t h_{t-1} + β_t R_t (B_{t-1} x_{t-1}) + γ_t (B_t x_t)`
  - **β 项（上一步输入）与状态 h 一样经过同一个旋转 `R_t`；γ 项（当前输入）不旋转**。等价地可以把累积旋转作用到 B/C 上而保持 h 不旋转；本实现的 `prev_b`/`prev_x` 仍保存未旋转的 B 与 x，旋转只在 β 项合成时进行。
  - 角度由投影产生：`θ_{t,h} = (rot_proj(x_t)_h + rot_base_h) · Δ_t`，第 `j` 对旋转角为 `θ_{t,h} · freq_j`，`freq_j = 10000^{-2j/N}`。
  - **简化差异**：当前参数化是"每 head 标量投影 + 固定 RoPE 频率基 `10000^{-2j/N}`"，而论文使用 per-pair 输入相关角度 `ω_t ∈ R^{N/2}`（对 B/C 做累积 RoPE）；本实现在每对频率固定成比例的意义下与之对应，但不具备论文 per-pair 任意角度的完整表达能力。
- **BCNorm/QKNorm**：B、C 投影后按 `d_state` 维做 RMSNorm（可选开关 `use_bcnorm`），再加 channel-wise bias（形状 `[ngroups * mimo_rank, d_state]`，布局 `[group, rank, state]`）。实现顺序为 `RMSNorm(raw) * weight + bias`。
- **MIMO**：`mimo_rank = R`。`x_t ∈ R^{P×R}`，`B_t, C_t ∈ R^{N×R}`，状态 `H_t ∈ R^{N×P}`：
  - `H_t[n,p] = α H_{t-1}[n,p] + Σ_r (β B_{t-1}[n,r] x_{t-1}[p,r] + γ B_t[n,r] x_t[p,r])`
  - `y_t[p,r] = Σ_n C_t[n,r] H_t[n,p] + D_h x_t[p,r]`
  - SISO 即 `R = 1`，`H_t` 的每个通道 `p` 独立。

## Mamba-1 / 2 / 3 差异对照表

| 维度 | Mamba-1 (S6) | Mamba-2 (SSD) | Mamba-3 |
| :--- | :--- | :--- | :--- |
| 状态转移 `A` | 每个 `(channel, state)` 独立负对角 `A=-exp(a_log)` | 每 head 标量 `A_h` × 单位阵 `I_P` | 每 head 标量（`A_t` 可在扩展实现中数据相关） |
| 离散化 | `A_bar=exp(dt·A)`，`B_bar=dt·B` | `α=exp(dt·A_h)`，`γ=dt` | 指数-梯形：`α=exp(ΔA)`，`β=(1-λ)Δα`，`γ=λΔ`；复数时 `α R_t h + β R_t(B_{t-1}x_{t-1}) + γ B_t x_t` |
| 选择机制 | `dt, B, C` 数据相关（来自 `in_proj`） | `dt, B, C` 数据相关；分组 B/C | `dt, λ, B, C` 数据相关；可选数据相关旋转角 |
| 状态结构 | `[batch, d_inner, d_state]` | 多头矩阵 `[batch, nheads, d_state, headdim]` | 同 Mamba-2；复数时为旋转 2×2 块；MIMO 共享 `[N,P]` |
| 核心算法 | 逐时间步选择性扫描 | recurrent + chunked/parallel SSD 矩阵形式 | 梯形递推 + 旋转更新 + recurrent/chunked 扫描（低层 scan） |
| B/C 归一化 | 无 | 无（论文可选 gated norm，本实现未包含） | BCNorm/QKNorm RMSNorm + channel-wise bias |
| 输出门控 | `y ⊙ SiLU(z)` | `y ⊙ SiLU(z)` | `y ⊙ SiLU(z)` |
| MIMO | 否 | 否 | 可选 `mimo_rank`（默认 1 = SISO） |
| 主要接口 | `Mamba1::forward` / `step` | `Mamba2::forward` / `step` + `mamba2_ssd_forward_*` | `Mamba3::forward` / `step` + `mamba3_scan` |

## 张量与状态布局

- 公共输入/输出：`@tensor.Tensor`，形状 `[batch, seq_len, d_model]`，`Float32`。
- `Linear`：权重 `[out_dim, in_dim]`，构造时调用 `matrixlt/ml_kernels/gemm` 的 `pack_matrix_b_transposed_f32` 预打包，前向使用 `matmul_2d_prepacked_simd_f32`（V128 SIMD 微内核；M=1 时自动走小 M 尾部路径）。支持可选 bias。
- `DepthwiseConv1d`：权重 `[channels, kernel_size]`，可选 bias `[channels]`；`Conv1dState.history` 布局 `[batch, channels, kernel_size-1]`（旧到新）。
- `Mamba1State.ssm`：`[batch, d_inner, d_state]`。
- `Mamba2State.ssm`：`[batch, nheads, d_state, headdim]`。
- `Mamba3State.ssm`：`[batch, nheads, d_state, headdim]`；`prev_b`：`[batch, ngroups, rank, d_state]`；`prev_x`：`[batch, nheads, headdim, rank]`。
- 所有 `*::forward_raw` / `step` 使用连续 `FixedArray[Float]`，`forward` 接受/返回 `@tensor.Tensor`；`step` 输入 `[batch, d_model]` 展开的连续数组，返回同形状。

## 依赖选择理由

- **`matrixlt/tensor@0.2.0`（采用）**：零依赖、四端可编译的 N 维张量，提供紧凑 `FixedArray[Float]` 存储、形状/步长、`contiguous()` 与 `to_f32_buffer()`，用于本库的权重、输入输出张量和形状校验；`BufferPool` 等工具保留给调用方。其未内置矩阵乘法，因此计算内核交由 `ml_kernels`。
- **`matrixlt/ml_kernels@0.2.0`（部分采用）**：使用其 `gemm` 子包的预打包 V128 GEMM（`PackedMatrixB` + `matmul_2d_prepacked_simd_f32`）与 `matmul_2d_simd_f32`（SSD 块内 `M @ X`）。未使用其 `conv`（只有 2D depthwise，无 1D causal depthwise + 状态缓存）、`vecmath`（本库逐元素标量实现更直接且避免小张量 SIMD 尾部开销）和 `quant`（本库目标为 float32 推理）。
- **`moonbitstack/moonvec`（未引入）**：现有 `matrixlt/ml_kernels` 已覆盖 GEMM 加速且零额外依赖，避免引入重型依赖。
- 所有扫描算子（选择性扫描、SSD chunk 状态传递、Mamba-3 梯形/旋转移位）均为纯 MoonBit 标量实现，无 FFI。

## 目录与测试

- 库源码：`errors.mbt`（错误与基础层：Linear/RMSNorm/DepthwiseConv1d/激活/dt）、`mamba1.mbt`、`mamba2.mbt`、`mamba3.mbt`。
- 测试：`layers_wbtest.mbt`、`mamba1_wbtest.mbt`、`mamba2_wbtest.mbt`、`mamba3_wbtest.mbt`、`e2e_wbtest.mbt`；固定数值常量在 `golden_data.mbt`。
- 参考实现：`tools/reference.py`（独立 NumPy float64 参考）与 `tools/gen_golden.py`（生成 `golden_data.mbt`）；运行时不依赖 Python。
- 设计说明：`docs/DESIGN.md`。

## 许可证与第三方

- 本项目许可证：**Apache-2.0**（见根目录 `LICENSE`）。
- 第三方依赖：`matrixlt/tensor@0.2.0` 与 `matrixlt/ml_kernels@0.2.0`，均为 **Apache-2.0**。
- `tools/reference.py` 与 `tools/gen_golden.py` 为本项目原创的开发期 NumPy 参考实现与 golden 常量生成脚本，仅开发/测试期使用；MoonBit 测试运行时只读取已生成的固定常量，不依赖 Python/NumPy。

## 验收自检命令

```bash
moon check --deny-warn
moon fmt
moon test --target all
moon test --target all --release
moon build --target all
moon run cmd/main
```

## 已知限制

- 仅推理，无训练、反向传播、优化器或梯度检查。
- 仅 Float32；没有模型权重文件格式/序列化、checkpoint 加载或量化推理。
- CPU 参考实现：GEMM 使用 V128 SIMD 预打包内核，但选择性扫描/SSD 状态传递/梯形与旋转更新为逐时间步标量循环，未做分块并行调度或跨线程优化。
- Mamba-2 模型自身 `forward` 使用 recurrent 形式；chunked/parallel SSD 作为独立公开 API 提供并完成数值一致性测试。
- Mamba-1 的 `B_bar = dt * B` 采用任务给定的 Euler 离散化，而非 ZOH 的 `(A_bar - I)/A · B`。
- Mamba-2 未实现论文可选的 gated output RMSNorm；三个模型统一使用 `y ⊙ SiLU(z)` 门控 + `out_proj`。
- Mamba-3 复数状态的角度参数化为“每 head 标量（数据相关投影 `rot_proj(x_t)_h` + 可学习 `rot_base_h`）× `dt` × 固定频率基 `10000^{-2j/N}`”，这是对论文 per-pair 输入相关角度 `ω_t ∈ R^{N/2}` 的简化近似（两者在固定频率成比例时等价，但不覆盖任意 per-pair 角度；见上节与 `docs/DESIGN.md` 5.2）。MIMO 状态矩阵 `[N,P]` 不随 rank 扩维，输出为每 head `P×R` 后由 `out_proj` 混合；BCNorm 顺序为 `RMSNorm(raw) * weight + bias`，bias 按 `(group, rank)` 通道共享（`ngroups == nheads` 时即 head-specific）。
- 所有张量接口要求连续行主序布局；非连续输入会先做 `contiguous()` 拷贝。
