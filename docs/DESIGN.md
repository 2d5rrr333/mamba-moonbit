# 设计说明（DESIGN）

## 1. 目标与边界

本库在 MoonBit 0.1.20261218 工具链上实现纯 MoonBit、float32、无 FFI 的 Mamba 系列推理核心：

- 整段输入：`(batch, seq_len, d_model)` 前向（prefill）；
- 增量解码：单步 `step`，状态包含 causal depthwise conv1d 历史与 SSM 状态（Mamba-3 额外保存上一步 B 与激活输入 x，用于 trapezoidal β 项）；
- 同一套权重可交替执行 `forward(seq_len=T)` 与 `T` 次 `step`，两者数值一致（测试覆盖）。

包结构为单 MoonBit 包 `2d5rrr333/mamba-moonbit`，依赖：

- `matrixlt/tensor`：公开张量类型 `@tensor.Tensor` 与形状/连续性工具；
- `matrixlt/ml_kernels/gemm`：预打包 V128 GEMM 与即时 SIMD GEMM；
- `moonbitlang/core/math`：`expf/lnf/sqrt/sinf/cosf` 等超越函数。

未引入 `matrixlt/ml_kernels/conv`（只有 2D depthwise conv，无 1D causal + 状态缓存）、`vecmath`（逐元素小张量用标量实现即可）和 `moonbitstack/moonvec`（避免无必要的重型依赖）。

## 2. 基础组件（errors.mbt）

- `MambaError`：`InvalidConfig`、`ShapeMismatch`、`DTypeMismatch`。
- `Linear`：权重 `@tensor.Tensor [out_dim, in_dim]`，可选 bias `[out_dim]`。构造时校验 dtype 与形状，将权重通过 `pack_matrix_b_transposed_f32` 打包为 `(in_dim, out_dim)` 的 `PackedMatrixB`；前向 `forward_rows(x, rows)` 调用 `matmul_2d_prepacked_simd_f32` 并加 bias。同时提供遵循前导形状的 `Tensor -> Tensor` 接口。
- `RMSNorm` / `rmsnorm_rows`：逐行 `x / sqrt(mean(x^2) + eps) * w`，`eps > 0` 配置校验。
- `DepthwiseConv1d`：权重 `[channels, kernel_size]`、可选 bias `[channels]`；因果左填充 `K-1`，`y[t] = b + Σ_k w[k] x[t-k]`。
- `Conv1dState`：保存 `[batch, channels, K-1]` 历史（旧到新），`forward` 对序列逐步计算并原地更新，因此同一函数同时支持 prefill 与单步解码。
- 激活：`sigmoid`、`silu_scalar`、`softplus_scalar`、`discretize_dt`（`clamp(softplus(raw+bias), dt_min, dt_max)`）。softplus 对大正/负输入分段稳定。

## 3. Mamba-1（mamba1.mbt）

配置：`d_model, d_state, d_inner, d_conv=4, dt_rank=max(1,ceil(d_model/16)), dt_min, dt_max, eps`。

权重与形状：

- `in_proj`: `[2*d_inner + dt_rank + 2*d_state, d_model]`，输出顺序 `[x, z, dt_raw, B, C]`；
- `dt_proj`: `[d_inner, dt_rank]`（无 bias），`dt_bias: [d_inner]`；
- `conv`: depthwise `channels=d_inner, K=d_conv`；
- `a_log: [d_inner, d_state]`，`A = -exp(a_log)`；`D: [d_inner]`；
- `out_proj`: `[d_model, d_inner]`，可选 bias。

前向（论文 Eq. (1)-(4)）：

1. `proj = in_proj(u)` 后按 token 拆分；
2. `x_act = SiLU(conv(x))`；
3. `dt = clamp(softplus(dt_proj(dt_raw) + dt_bias), dt_min, dt_max)`；
4. `A_bar = exp(dt * A)`，`B_bar = dt * B`；
5. 逐 batch/token/channel/state：`h = A_bar * h + B_bar * x_act`，`y = Σ_n C_n h_n + D_i x_act`；
6. `out = out_proj(y ⊙ SiLU(z))`。

状态：`Mamba1State.ssm` 布局 `[batch, d_inner, d_state]`。

## 4. Mamba-2 与 SSD（mamba2.mbt）

配置：`d_model, d_state, nheads, headdim, ngroups, d_conv, dt_min, dt_max, eps`，其中 `d_inner = nheads * headdim`，要求 `nheads % ngroups == 0`。`headdim=0` 时推导 `d_model / nheads`。

模型权重：

- `in_proj`: `[2*d_inner + nheads + 2*ngroups*d_state, d_model]`，输出 `[x, z, dt_raw, B, C]`；
- `dt_bias: [nheads]`，`a_log: [nheads]`（`A_h = -exp(a_log_h)`），`D: [nheads]`；
- `conv`: depthwise `channels=d_inner`；`out_proj`: `[d_model, d_inner]`。

Recurrent 形式（模型 `forward` 使用）：对每个 batch/token/head `h`（组 `g = h / (nheads/ngroups)`）：

- `α = exp(dt_h * A_h)`，`γ = dt_h`
- `H[h] = α H[h] + γ B_g x_h^T`（`H ∈ R^{N×P}`）
- `y_h = C_g^T H[h] + D_h x_h`
- 最后 `out = out_proj(y ⊙ SiLU(z))`。

独立 SSD API 输入 `x[B,T,H,P]`, `dt[B,T,H]`, `B/C[B,T,G,N]`, `A/D[H]`, 可选 `initial_state[B,H,N,P]`：

- Recurrent：逐时间步递推；
- Chunked/Parallel：将序列按 `chunk_size` 切块。对每块长度 `Lc`，计算块内累计 log-decay
  `L_i = Σ_{s=0..i} dt_s A_h`（即 `α` 连乘的对数），矩阵
  `M[i,k] = exp(L_i - L_k) (C_i · B_k) dt_k`（`k ≤ i`），`Y = M X + exp(L_i) (C_i^T H_prev) + D_h X`；
  块末状态 `H_end = exp(L_last) H_prev + Σ_k exp(L_last - L_k) dt_k B_k x_k^T`。
  当 `chunk_size ≥ T` 时等价于整序列 parallel 形式。

测试覆盖：chunk_size=1/2/3/5/9 与 recurrent、parallel、NumPy golden 的 y 与 final_state 全部在 `1e-4` 内一致（golden `1e-3`）。

## 5. Mamba-3（mamba3.mbt）

配置增加 `mimo_rank`（默认 1）、`complex_state`（默认 false）、`use_bcnorm`（默认 true）。派生维度：

- `x_dim = nheads * headdim * rank`
- `bc_dim = ngroups * rank * d_state`
- `in_proj_dim = 2*x_dim + 3*nheads + 2*bc_dim`，输出顺序 `[x, z, dt_raw, lambda_raw, rot_raw, B, C]`。

参数：`dt_bias`, `lambda_bias`, `rot_base`, `a_log`, `D` 均为 `[nheads]`；`b_bias/c_bias` 形状 `[ngroups*rank, d_state]`（布局 `[group, rank, state]`）；`b_norm_weight/c_norm_weight` 形状 `[d_state]`；`conv` 通道数 `x_dim`。

### 5.1 指数-梯形离散化（Eq. (3)/(4)）

每个 batch/token/head：

- `α = exp(dt * A_h)`，`β = (1-λ) dt α`，`γ = λ dt`，`λ = sigmoid(lambda_raw + lambda_bias)`
- 实数状态：`H_t = α H_{t-1} + β B_{t-1} x_{t-1} + γ B_t x_t`
- 复数状态（论文 Eq. 1 / Eq. 5–11）：`H_t = α R_t H_{t-1} + β R_t (B_{t-1} x_{t-1}) + γ (B_t x_t)`，
  即 **β 项与 h 一样经过同一个旋转 `R_t`，γ 项不旋转**。

其中 `B_t` 是经过（可选）BCNorm + bias 后的 B；`x_t` 是 conv+SiLU 后的激活分支。`Mamba3State.prev_b` 保存上一步未旋转的 B（按 group），`prev_x` 保存上一步未旋转的激活 x（按 head）；旋转只在合成 β 项时与状态同步应用（等价于对 B/C 做累积 RoPE 的全局写法）。

`λ=1` 时 `β=0, γ=dt`，递推成为 `H_t = α H_{t-1} + dt B_t x_t`，与 Mamba-2 recurrent 完全一致；测试同时验证低层 `mamba3_scan` 与完整模型（通过构造等价权重、`use_bcnorm=false`、`lambda_bias=20` 使 sigmoid 饱和到 1）输出一致。

### 5.2 复数状态旋转

- 状态按 2×2 对 `(2j, 2j+1)` 组织；对每对与每个通道 p，取同一 `(ct, st) = (cos θ, sin θ)`：
  - 旧状态：`h0' = α (h0 ct - h1 st)`，`h1' = α (h0 st + h1 ct)`（旋转-衰减）
  - β 项（MIMO 时先对 rank 求和）：`p0, p1` 经同一旋转 `(p0 ct - p1 st, p0 st + p1 ct)` 后乘 `β` 加到状态
  - γ 项：`γ (B_t x_t)` 直接相加，不旋转
  - 合并即 `H_t = α R_t H_{t-1} + β R_t (B_{t-1} x_{t-1}) + γ (B_t x_t)`。
- 每步每 head 的角度 `θ_{t,h} = (rot_raw + rot_base_h) * dt_h`，每对固定频率
  `freq_j = 10000^{-2j/N}`，实际旋转角 `θ_{t,h} * freq_j`。
- **与论文的简化差异**：该参数化是“每 head 标量 + 固定 RoPE 频率基”，论文使用 per-pair 输入相关角度
  `ω_t ∈ R^{N/2}`（对 B/C 做累积 RoPE）。两者在每对角度 = scalar × fixed_freq 时对应，但本实现不覆盖
  任意 per-pair 输入相关角度；若后续需要完全对齐，可将 `rot_raw` 扩展为 `[tokens, nheads, N/2]` 并直接作为
  每对角度（模型与 `mamba3_scan` 的旋转接口已按对组织，改动局部）。
- `complex_state=false` 时退化为标量衰减 `h' = α h`；`theta=0` 时复数 `mamba3_scan` 与实数版本一致；测试用
  低层“仅 β 项”场景与完整模型 golden 校验 β 项旋转（漏旋转会产生 >1e-2 的偏差）。

### 5.3 BCNorm/QKNorm

对每 token 的每个 `(group, rank)` 行（长度 `d_state`）：

- `raw` 先过 RMSNorm：`raw / sqrt(mean(raw^2) + eps) * norm_weight`
- 再加 channel-wise bias：`+ b_bias/c_bias[group, rank, :]`
- `use_bcnorm=false` 时跳过 Norm，仅加 bias。

### 5.4 MIMO

`rank=R`：输入 `x[p,r]` 与 `B/C[r,n]` 均为 `N×R` / `P×R` 形式，状态 `H[n,p]` 保持 `N×P`（每个通道共享状态矩阵）：

- 实数：`H_t[n,p] = α H_{t-1}[n,p] + Σ_r (β B_{t-1}[n,r] x_{t-1}[p,r] + γ B_t[n,r] x_t[p,r])`
- 复数：α 项与 β 项按 `(n0,n1)` 状态对同乘 `R_t`（β 项先对 rank 求和），γ 项不旋转
- `y_t[p,r] = Σ_n C_t[r,n] H_t[n,p] + D_h x_t[p,r]`

`R=1` 精确退化为 SISO。低层 `mamba3_scan` 只处理单 head `R=1` 的通用扫描（可选 theta），MIMO 由模型层实现；测试包含 `rank=2` 的 golden 与随机权重端到端测试。

## 6. 测试策略

- `tools/reference.py` 使用 NumPy float64 独立重写 conv、Mamba-1/2/3、SSD、梯形扫描与旋转扫描；`tools/gen_golden.py` 生成固定常量到 `golden_data.mbt`（测试运行不依赖 Python）。
- 覆盖矩阵：
  - conv 整段、逐 token、prefill+step、历史状态、reset；
  - softplus/silu/sigmoid/dt clamp golden；
  - Mamba-1/2/3 完整模型 golden（含 BCNorm、复数模型、MIMO 模型）；
  - SSD recurrent vs chunked 多 chunk_size vs parallel vs golden（含非零初始状态与 `seq_len=0` 边界）；
  - Mamba-3 trapezoidal golden、`λ=1` 与 Mamba-2 低层/完整模型等价、旋转 2×2 单元与扫描 golden、`theta=0` 退化；
  - 复数 β 项旋转回归：低层单步仅剩 β 项时与 `R(θ)·β·B_{-1}x_{-1}` 解析值一致；完整模型（complex、no BCNorm、lambda_bias=0、rot 非零）golden 与 prefill+step；
  - 形状/配置/dtype/边界错误；
  - 随机权重端到端 batch=2/seq=16 输出形状、有限性（无 NaN/Inf）、确定性与单步解码。
- 所有测试位于 `*_wbtest.mbt`，当前 24 个测试全部通过；`moon check --deny-warn`、`moon test`、`moon test --target native`、`moon build --target native` 均绿；`wasm` / `wasm-gc` 目标也可构建。
