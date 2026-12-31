///|
/// Mamba-3 (ICLR 2026) 配置。
/// 默认 SISO（`mimo_rank = 1`）；`complex_state` 打开 2×2 旋转块复数状态；
/// `use_bcnorm` 打开 B/C 投影后的 RMSNorm。
pub(all) struct Mamba3Config {
  d_model : Int32
  d_state : Int32
  headdim : Int32
  nheads : Int32
  ngroups : Int32
  d_conv : Int32
  mimo_rank : Int32
  x_dim : Int32
  in_proj_dim : Int32
  dt_min : Float
  dt_max : Float
  eps : Float
  complex_state : Bool
  use_bcnorm : Bool
}

///|
/// 构造 Mamba-3 配置。`headdim = 0` 时默认 `d_model / nheads`。
pub fn Mamba3Config::new(
  d_model : Int32,
  d_state~ : Int32 = 16,
  nheads~ : Int32 = 1,
  headdim~ : Int32 = 0,
  ngroups~ : Int32 = 1,
  d_conv~ : Int32 = 4,
  mimo_rank~ : Int32 = 1,
  dt_min~ : Float = 0.001,
  dt_max~ : Float = 0.1,
  eps~ : Float = 1.0e-5,
  complex_state~ : Bool = false,
  use_bcnorm~ : Bool = true,
) -> Mamba3Config raise MambaError {
  check_positive("Mamba3Config.d_model", d_model)
  check_positive("Mamba3Config.d_state", d_state)
  check_positive("Mamba3Config.nheads", nheads)
  check_positive("Mamba3Config.ngroups", ngroups)
  check_positive("Mamba3Config.d_conv", d_conv)
  check_positive("Mamba3Config.mimo_rank", mimo_rank)
  check_range("Mamba3Config.dt_range", dt_min, dt_max)
  if !(eps > 0.0) {
    raise InvalidConfig("Mamba3Config.eps must be > 0")
  }
  if nheads % ngroups != 0 {
    raise InvalidConfig(
      "Mamba3Config: nheads (" +
      nheads.to_string() +
      ") must be divisible by ngroups (" +
      ngroups.to_string() +
      ")",
    )
  }
  if complex_state && d_state % 2 != 0 {
    raise InvalidConfig(
      "Mamba3Config: d_state must be even when complex_state=true",
    )
  }
  let resolved_headdim = if headdim == 0 {
    if d_model % nheads != 0 {
      raise InvalidConfig(
        "Mamba3Config: d_model must be divisible by nheads when headdim=0",
      )
    }
    d_model / nheads
  } else {
    headdim
  }
  check_positive("Mamba3Config.headdim", resolved_headdim)
  let x_dim = nheads * resolved_headdim * mimo_rank
  let bc_dim = ngroups * d_state * mimo_rank
  let in_proj_dim = 2 * x_dim + 3 * nheads + 2 * bc_dim
  {
    d_model,
    d_state,
    headdim: resolved_headdim,
    nheads,
    ngroups,
    d_conv,
    mimo_rank,
    x_dim,
    in_proj_dim,
    dt_min,
    dt_max,
    eps,
    complex_state,
    use_bcnorm,
  }
}

///|
/// Mamba-3 循环状态：卷积历史 + 矩阵状态 `[batch, nheads, d_state, headdim]`
/// + 上一步的 B（用于 trapezoidal 的 β 项）与上一步的激活输入 x。
pub(all) struct Mamba3State {
  batch : Int32
  x_dim : Int32
  nheads : Int32
  headdim : Int32
  d_state : Int32
  rank : Int32
  ngroups : Int32
  conv : Conv1dState
  /// `[batch, nheads, d_state, headdim]`
  ssm : FixedArray[Float]
  /// `[batch, ngroups, rank, d_state]`
  prev_b : FixedArray[Float]
  /// `[batch, nheads, headdim, rank]`
  prev_x : FixedArray[Float]
}

///|
/// 创建零初始化的 Mamba-3 状态。
pub fn Mamba3State::new(
  cfg : Mamba3Config,
  batch : Int32,
) -> Mamba3State raise MambaError {
  check_positive("Mamba3State.batch", batch)
  let conv = Conv1dState::new(batch, cfg.x_dim, cfg.d_conv)
  let ssm = FixedArray::make(
    batch * cfg.nheads * cfg.d_state * cfg.headdim,
    (0.0 : Float),
  )
  let prev_b = FixedArray::make(
    batch * cfg.ngroups * cfg.mimo_rank * cfg.d_state,
    (0.0 : Float),
  )
  let prev_x = FixedArray::make(
    batch * cfg.nheads * cfg.headdim * cfg.mimo_rank,
    (0.0 : Float),
  )
  {
    batch,
    x_dim: cfg.x_dim,
    nheads: cfg.nheads,
    headdim: cfg.headdim,
    d_state: cfg.d_state,
    rank: cfg.mimo_rank,
    ngroups: cfg.ngroups,
    conv,
    ssm,
    prev_b,
    prev_x,
  }
}

///|
/// 将状态清零。
pub fn Mamba3State::reset(self : Mamba3State) -> Unit {
  self.conv.reset()
  for i = 0; i < self.ssm.length(); i = i + 1 {
    self.ssm[i] = (0.0 : Float)
  }
  for i = 0; i < self.prev_b.length(); i = i + 1 {
    self.prev_b[i] = (0.0 : Float)
  }
  for i = 0; i < self.prev_x.length(); i = i + 1 {
    self.prev_x[i] = (0.0 : Float)
  }
}

///|
/// Mamba-3 推理模型（float32，纯推理）。
///
/// 关键公式（Mamba-3, ICLR 2026）：
/// - 指数-梯形离散化（Eq. (3)/(4)）：
///   `alpha_t = exp(dt_t * A_t)`，
///   `beta_t = (1 - lambda_t) * dt_t * alpha_t`，
///   `gamma_t = lambda_t * dt_t`，
///   `h_t = alpha_t h_{t-1} + beta_t B_{t-1} x_{t-1} + gamma_t B_t x_t`
/// - `lambda_t = sigmoid(proj(x_t)) ∈ [0, 1]` 数据相关
/// - 复数状态：状态按 2×2 旋转块 `R(theta) = [[cos,-sin],[sin,cos]]` 更新，
///   `h_t = alpha_t R(theta_t) h_{t-1} + beta_t B_{t-1} x_{t-1} + gamma_t B_t x_t`
/// - BCNorm/QKNorm：B、C 投影后按 `d_state` 做 RMSNorm，并加 channel-wise bias
/// - MIMO：`B ∈ R^{N×R}`、`x ∈ R^{P×R}`，状态 `H ∈ R^{N×P}`，
///   `H_t = alpha H_{t-1} + sum_r (beta B_{t-1,r} x_{t-1,p,r} + gamma B_{t,r} x_{t,p,r})`
pub struct Mamba3 {
  cfg : Mamba3Config
  in_proj : Linear
  dt_bias : FixedArray[Float]
  lambda_bias : FixedArray[Float]
  rot_base : FixedArray[Float]
  conv : DepthwiseConv1d
  a_vals : FixedArray[Float]
  b_bias : FixedArray[Float]
  c_bias : FixedArray[Float]
  b_norm_weight : FixedArray[Float]
  c_norm_weight : FixedArray[Float]
  d_vals : FixedArray[Float]
  out_proj : Linear
  rot_freq : FixedArray[Float]
}

///|
/// 构造 Mamba-3 模型并校验所有参数形状。
/// `b_bias/c_bias` 形状为 `[ngroups * mimo_rank, d_state]`，通道布局 `[group, rank, state]`；
/// `b_norm_weight/c_norm_weight` 形状为 `[d_state]`。
pub fn Mamba3::new(
  cfg : Mamba3Config,
  in_proj : Linear,
  dt_bias : @tensor.Tensor,
  lambda_bias : @tensor.Tensor,
  rot_base : @tensor.Tensor,
  conv : DepthwiseConv1d,
  a_log : @tensor.Tensor,
  b_bias : @tensor.Tensor,
  c_bias : @tensor.Tensor,
  b_norm_weight : @tensor.Tensor,
  c_norm_weight : @tensor.Tensor,
  d : @tensor.Tensor,
  out_proj : Linear,
) -> Mamba3 raise MambaError {
  let nheads = cfg.nheads
  let d_state = cfg.d_state
  let rank = cfg.mimo_rank
  let bc_dim = cfg.ngroups * rank * d_state
  if in_proj.in_dim() != cfg.d_model || in_proj.out_dim() != cfg.in_proj_dim {
    raise ShapeMismatch(
      "Mamba3.in_proj: expected [" +
      cfg.in_proj_dim.to_string() +
      ", " +
      cfg.d_model.to_string() +
      "]",
    )
  }
  let dt_bias_buf = tensor_f32_checked(dt_bias, [nheads], "Mamba3.dt_bias")
  let lambda_bias_buf = tensor_f32_checked(
    lambda_bias,
    [nheads],
    "Mamba3.lambda_bias",
  )
  let rot_base_buf = tensor_f32_checked(rot_base, [nheads], "Mamba3.rot_base")
  if conv.channels() != cfg.x_dim || conv.kernel_size() != cfg.d_conv {
    raise ShapeMismatch("Mamba3.conv: channels/kernel_size do not match config")
  }
  let a_log_buf = tensor_f32_checked(a_log, [nheads], "Mamba3.a_log")
  let a_vals = FixedArray::make(nheads, (0.0 : Float))
  for h = 0; h < nheads; h = h + 1 {
    a_vals[h] = -@math.expf(a_log_buf[h])
  }
  let b_bias_buf = tensor_f32_checked(
    b_bias,
    [cfg.ngroups * rank, d_state],
    "Mamba3.b_bias",
  )
  let c_bias_buf = tensor_f32_checked(
    c_bias,
    [cfg.ngroups * rank, d_state],
    "Mamba3.c_bias",
  )
  if b_bias_buf.length() != bc_dim || c_bias_buf.length() != bc_dim {
    raise ShapeMismatch(
      "Mamba3: B/C bias length must equal ngroups*rank*d_state",
    )
  }
  let b_norm_weight = tensor_f32_checked(
    b_norm_weight,
    [d_state],
    "Mamba3.b_norm_weight",
  )
  let c_norm_weight = tensor_f32_checked(
    c_norm_weight,
    [d_state],
    "Mamba3.c_norm_weight",
  )
  let d_vals = tensor_f32_checked(d, [nheads], "Mamba3.D")
  if out_proj.in_dim() != cfg.x_dim || out_proj.out_dim() != cfg.d_model {
    raise ShapeMismatch("Mamba3.out_proj: expected [d_model, x_dim]")
  }
  let half = d_state / 2
  let rot_freq = FixedArray::make(half, (0.0 : Float))
  if half > 0 {
    let base : Float = 10000.0
    let log_base = @math.lnf(base)
    for j = 0; j < half; j = j + 1 {
      let exponent : Float = -2.0 *
        Float::from_int(j) /
        Float::from_int(d_state)
      rot_freq[j] = @math.expf(exponent * log_base)
    }
  }
  {
    cfg,
    in_proj,
    dt_bias: dt_bias_buf,
    lambda_bias: lambda_bias_buf,
    rot_base: rot_base_buf,
    conv,
    a_vals,
    b_bias: b_bias_buf,
    c_bias: c_bias_buf,
    b_norm_weight,
    c_norm_weight,
    d_vals,
    out_proj,
    rot_freq,
  }
}

///|
/// 读取配置。
pub fn Mamba3::config(self : Mamba3) -> Mamba3Config {
  self.cfg
}

///|
/// 读取离散化后的负 A 标量 `[nheads]`。
pub fn Mamba3::a_values(self : Mamba3) -> FixedArray[Float] {
  self.a_vals.copy()
}

///|
/// 对连续输入 `x[batch, seq_len, d_model]` 执行前向推理并原地更新 `state`。
pub fn Mamba3::forward_raw(
  self : Mamba3,
  x : FixedArray[Float],
  batch : Int32,
  seq_len : Int32,
  state : Mamba3State,
) -> FixedArray[Float] raise MambaError {
  if batch <= 0 || seq_len < 0 {
    raise InvalidConfig("Mamba3.forward_raw: invalid batch/seq_len")
  }
  let cfg = self.cfg
  if x.length() != batch * seq_len * cfg.d_model {
    raise ShapeMismatch(
      "Mamba3.forward_raw: expected input length " +
      (batch * seq_len * cfg.d_model).to_string() +
      ", got " +
      x.length().to_string(),
    )
  }
  if state.batch != batch ||
    state.x_dim != cfg.x_dim ||
    state.nheads != cfg.nheads ||
    state.headdim != cfg.headdim ||
    state.d_state != cfg.d_state ||
    state.rank != cfg.mimo_rank ||
    state.ngroups != cfg.ngroups ||
    state.conv.channels != cfg.x_dim ||
    state.conv.kernel_size != cfg.d_conv {
    raise ShapeMismatch(
      "Mamba3.forward_raw: state dimensions do not match model",
    )
  }
  let x_dim = cfg.x_dim
  let headdim = cfg.headdim
  let nheads = cfg.nheads
  let ngroups = cfg.ngroups
  let d_state = cfg.d_state
  let rank = cfg.mimo_rank
  let bc_dim = ngroups * rank * d_state
  let rows = batch * seq_len
  let proj_dim = self.in_proj.out_dim()
  let proj = self.in_proj.forward_rows(x, rows)
  let x_raw = FixedArray::make(rows * x_dim, (0.0 : Float))
  let z = FixedArray::make(rows * x_dim, (0.0 : Float))
  let dt_raw = FixedArray::make(rows * nheads, (0.0 : Float))
  let lambda_raw = FixedArray::make(rows * nheads, (0.0 : Float))
  let rot_raw = FixedArray::make(rows * nheads, (0.0 : Float))
  let b_raw = FixedArray::make(rows * bc_dim, (0.0 : Float))
  let c_raw = FixedArray::make(rows * bc_dim, (0.0 : Float))
  let off_z = x_dim
  let off_dt = 2 * x_dim
  let off_lambda = off_dt + nheads
  let off_rot = off_lambda + nheads
  let off_b = off_rot + nheads
  let off_c = off_b + bc_dim
  for r = 0; r < rows; r = r + 1 {
    let src = r * proj_dim
    let dst_x = r * x_dim
    for i = 0; i < x_dim; i = i + 1 {
      x_raw[dst_x + i] = proj[src + i]
      z[dst_x + i] = proj[src + off_z + i]
    }
    for h = 0; h < nheads; h = h + 1 {
      let idx = r * nheads + h
      dt_raw[idx] = proj[src + off_dt + h]
      lambda_raw[idx] = proj[src + off_lambda + h]
      rot_raw[idx] = proj[src + off_rot + h]
    }
    for i = 0; i < bc_dim; i = i + 1 {
      b_raw[r * bc_dim + i] = proj[src + off_b + i]
      c_raw[r * bc_dim + i] = proj[src + off_c + i]
    }
  }
  // conv1d + SiLU
  let conv_out = self.conv.forward(x_raw, batch, seq_len, state.conv)
  let x_act = FixedArray::make(rows * x_dim, (0.0 : Float))
  for i = 0; i < rows * x_dim; i = i + 1 {
    x_act[i] = silu_scalar(conv_out[i])
  }
  // dt / lambda 逐 head
  let dt = FixedArray::make(rows * nheads, (0.0 : Float))
  let lam = FixedArray::make(rows * nheads, (0.0 : Float))
  for r = 0; r < rows; r = r + 1 {
    for h = 0; h < nheads; h = h + 1 {
      let idx = r * nheads + h
      dt[idx] = discretize_dt(
        dt_raw[idx],
        self.dt_bias[h],
        cfg.dt_min,
        cfg.dt_max,
      )
      lam[idx] = sigmoid(lambda_raw[idx] + self.lambda_bias[h])
    }
  }
  // BCNorm/QKNorm：B/C 投影后 RMSNorm（按 d_state 行），再加 channel-wise bias
  let b_post = FixedArray::make(rows * bc_dim, (0.0 : Float))
  let c_post = FixedArray::make(rows * bc_dim, (0.0 : Float))
  let inv_n : Float = 1.0 / Float::from_int(d_state)
  for r = 0; r < rows; r = r + 1 {
    for gr = 0; gr < ngroups * rank; gr = gr + 1 {
      let base = r * bc_dim + gr * d_state
      let ch_base = gr * d_state
      if cfg.use_bcnorm {
        let mut b_sum : Float = 0.0
        let mut c_sum : Float = 0.0
        for n = 0; n < d_state; n = n + 1 {
          let bv = b_raw[base + n]
          let cv = c_raw[base + n]
          b_sum = b_sum + bv * bv
          c_sum = c_sum + cv * cv
        }
        let b_inv : Float = 1.0 / (b_sum * inv_n + cfg.eps).sqrt()
        let c_inv : Float = 1.0 / (c_sum * inv_n + cfg.eps).sqrt()
        for n = 0; n < d_state; n = n + 1 {
          b_post[base + n] = b_raw[base + n] * b_inv * self.b_norm_weight[n] +
            self.b_bias[ch_base + n]
          c_post[base + n] = c_raw[base + n] * c_inv * self.c_norm_weight[n] +
            self.c_bias[ch_base + n]
        }
      } else {
        for n = 0; n < d_state; n = n + 1 {
          b_post[base + n] = b_raw[base + n] + self.b_bias[ch_base + n]
          c_post[base + n] = c_raw[base + n] + self.c_bias[ch_base + n]
        }
      }
    }
  }
  let heads_per_group = nheads / ngroups
  let y_gated = FixedArray::make(rows * x_dim, (0.0 : Float))
  let head_dim_total = headdim * rank
  for bi = 0; bi < batch; bi = bi + 1 {
    for t = 0; t < seq_len; t = t + 1 {
      let r = bi * seq_len + t
      for h = 0; h < nheads; h = h + 1 {
        let g = h / heads_per_group
        let idx_h = r * nheads + h
        let dtv = dt[idx_h]
        let lamv = lam[idx_h]
        let alpha = @math.expf(dtv * self.a_vals[h])
        let beta : Float = (1.0 - lamv) * dtv * alpha
        let gamma : Float = lamv * dtv
        let state_base = (bi * nheads + h) * d_state * headdim
        let x_head_base = r * x_dim + h * head_dim_total
        let prev_x_base = (bi * nheads + h) * head_dim_total
        let b_cur_base = r * bc_dim + g * rank * d_state
        let prev_b_base = (bi * ngroups + g) * rank * d_state
        let c_cur_base = b_cur_base
        // 复数状态：h_t = alpha R(theta) h_{t-1} + beta R(theta) (B_{t-1} x_{t-1}) + gamma (B_t x_t)
        // 即 beta 项与状态同样经过旋转 R(theta)，gamma 项不旋转（论文 Eq. 5-11）。
        if cfg.complex_state {
          let theta_h = (rot_raw[idx_h] + self.rot_base[h]) * dtv
          let half = d_state / 2
          for j = 0; j < half; j = j + 1 {
            let angle = theta_h * self.rot_freq[j]
            let ct = @math.cosf(angle)
            let st = @math.sinf(angle)
            let n0 = 2 * j
            let n1 = n0 + 1
            for p = 0; p < headdim; p = p + 1 {
              let pos0 = state_base + n0 * headdim + p
              let pos1 = state_base + n1 * headdim + p
              let h0 = state.ssm[pos0]
              let h1 = state.ssm[pos1]
              let mut new0 = alpha * (h0 * ct - h1 * st)
              let mut new1 = alpha * (h0 * st + h1 * ct)
              let mut prev0 : Float = 0.0
              let mut prev1 : Float = 0.0
              let mut cur0 : Float = 0.0
              let mut cur1 : Float = 0.0
              for rk = 0; rk < rank; rk = rk + 1 {
                let x_cur = x_act[x_head_base + p * rank + rk]
                let x_prev = state.prev_x[prev_x_base + p * rank + rk]
                prev0 = prev0 +
                  state.prev_b[prev_b_base + rk * d_state + n0] * x_prev
                prev1 = prev1 +
                  state.prev_b[prev_b_base + rk * d_state + n1] * x_prev
                cur0 = cur0 + b_post[b_cur_base + rk * d_state + n0] * x_cur
                cur1 = cur1 + b_post[b_cur_base + rk * d_state + n1] * x_cur
              }
              new0 = new0 + beta * (prev0 * ct - prev1 * st) + gamma * cur0
              new1 = new1 + beta * (prev0 * st + prev1 * ct) + gamma * cur1
              state.ssm[pos0] = new0
              state.ssm[pos1] = new1
            }
          }
        } else {
          // 实数状态：h_t = alpha h_{t-1} + beta (B_{t-1} x_{t-1}) + gamma (B_t x_t)
          for n = 0; n < d_state; n = n + 1 {
            for p = 0; p < headdim; p = p + 1 {
              let mut add_prev : Float = 0.0
              let mut add_cur : Float = 0.0
              for rk = 0; rk < rank; rk = rk + 1 {
                let x_cur = x_act[x_head_base + p * rank + rk]
                let x_prev = state.prev_x[prev_x_base + p * rank + rk]
                add_cur = add_cur +
                  b_post[b_cur_base + rk * d_state + n] * x_cur
                add_prev = add_prev +
                  state.prev_b[prev_b_base + rk * d_state + n] * x_prev
              }
              let pos = state_base + n * headdim + p
              state.ssm[pos] = alpha * state.ssm[pos] +
                beta * add_prev +
                gamma * add_cur
            }
          }
        }
        // 输出 y[p, r] = sum_n C[n, r] h[n, p] + D * x[p, r]
        for p = 0; p < headdim; p = p + 1 {
          for rk = 0; rk < rank; rk = rk + 1 {
            let mut out_val = self.d_vals[h] *
              x_act[x_head_base + p * rank + rk]
            for n = 0; n < d_state; n = n + 1 {
              let c_val = c_post[c_cur_base + rk * d_state + n]
              out_val = out_val +
                c_val * state.ssm[state_base + n * headdim + p]
            }
            let out_idx = x_head_base + p * rank + rk
            y_gated[out_idx] = out_val * silu_scalar(z[out_idx])
          }
        }
        // 更新 prev_x（当前 head）
        for pr = 0; pr < head_dim_total; pr = pr + 1 {
          state.prev_x[prev_x_base + pr] = x_act[x_head_base + pr]
        }
      }
      // 所有 head 共用同一 group 的 B 历史，待本时间步全部 head 计算完后更新
      for g = 0; g < ngroups; g = g + 1 {
        let b_cur_base = r * bc_dim + g * rank * d_state
        let prev_b_base = (bi * ngroups + g) * rank * d_state
        for i = 0; i < rank * d_state; i = i + 1 {
          state.prev_b[prev_b_base + i] = b_post[b_cur_base + i]
        }
      }
    }
  }
  self.out_proj.forward_rows(y_gated, rows)
}

///|
/// 张量接口：输入 shape `[batch, seq_len, d_model]`，输出同 shape。
pub fn Mamba3::forward(
  self : Mamba3,
  x : @tensor.Tensor,
  state? : Mamba3State,
) -> @tensor.Tensor raise MambaError {
  let sh = x.shape()
  if sh.length() != 3 || sh[2] != self.cfg.d_model {
    raise ShapeMismatch(
      "Mamba3.forward: expected [batch, seq_len, d_model] with d_model=" +
      self.cfg.d_model.to_string(),
    )
  }
  let batch = sh[0]
  let seq_len = sh[1]
  let buf = tensor_f32_any(x, "Mamba3.forward input")
  let st = match state {
    Some(s) => s
    None => Mamba3State::new(self.cfg, batch)
  }
  let out = self.forward_raw(buf, batch, seq_len, st)
  make_tensor([batch, seq_len, self.cfg.d_model], out)
}

///|
/// 单步增量解码：输入 `[batch, d_model]`，返回 `[batch, d_model]` 并原地更新 `state`。
pub fn Mamba3::step(
  self : Mamba3,
  x : FixedArray[Float],
  state : Mamba3State,
) -> FixedArray[Float] raise MambaError {
  if x.length() != state.batch * self.cfg.d_model {
    raise ShapeMismatch(
      "Mamba3.step: expected input length " +
      (state.batch * self.cfg.d_model).to_string() +
      ", got " +
      x.length().to_string(),
    )
  }
  self.forward_raw(x, state.batch, 1, state)
}

///|
/// 2×2 旋转块：`(re + i im) * exp(i theta)`。
pub fn mamba3_rotate_pair(
  re : Float,
  im : Float,
  theta : Float,
) -> (Float, Float) {
  let ct = @math.cosf(theta)
  let st = @math.sinf(theta)
  (re * ct - im * st, re * st + im * ct)
}

///|
/// 单 head 低层 Mamba-3 扫描输出。
pub struct Mamba3ScanOut {
  y : FixedArray[Float]
  final_state : FixedArray[Float]
  /// 最后一步的 B（布局 `[d_state]`）与激活输入 x（布局 `[channels]`）。
  prev_b : FixedArray[Float]
  prev_x : FixedArray[Float]
}

///|
/// 读取扫描输出 `y`（布局 `[seq_len, channels]`）。
pub fn Mamba3ScanOut::y(self : Mamba3ScanOut) -> FixedArray[Float] {
  self.y
}

///|
/// 读取最终状态（布局 `[d_state, channels]`）。
pub fn Mamba3ScanOut::final_state(self : Mamba3ScanOut) -> FixedArray[Float] {
  self.final_state
}

///|
/// 读取最后一步的 B。
pub fn Mamba3ScanOut::prev_b(self : Mamba3ScanOut) -> FixedArray[Float] {
  self.prev_b
}

///|
/// 读取最后一步的 x。
pub fn Mamba3ScanOut::prev_x(self : Mamba3ScanOut) -> FixedArray[Float] {
  self.prev_x
}

///|
/// 单 head 低层 Mamba-3 exponential-trapezoidal 扫描（无 BCNorm / 无 conv）。
/// 输入布局：`x[seq_len, channels]`、`dt[seq_len]`、`lambda[seq_len]`、
/// `b/c[seq_len, d_state]`、`d` 为标量 skip。
/// 若传入 `theta`（布局 `[seq_len, d_state/2]`），每个状态对按 2×2 旋转块更新。
pub fn mamba3_scan(
  x : FixedArray[Float],
  dt : FixedArray[Float],
  a : Float,
  lambda : FixedArray[Float],
  b : FixedArray[Float],
  c : FixedArray[Float],
  d : Float,
  seq_len : Int32,
  channels : Int32,
  d_state : Int32,
  initial_state? : FixedArray[Float],
  theta? : FixedArray[Float],
) -> Mamba3ScanOut raise MambaError {
  if seq_len < 0 {
    raise InvalidConfig("mamba3_scan: seq_len must be >= 0")
  }
  check_positive("mamba3_scan.channels", channels)
  check_positive("mamba3_scan.d_state", d_state)
  if x.length() != seq_len * channels {
    raise ShapeMismatch("mamba3_scan.x: length must be seq_len*channels")
  }
  if dt.length() != seq_len || lambda.length() != seq_len {
    raise ShapeMismatch("mamba3_scan.dt/lambda: length must be seq_len")
  }
  if b.length() != seq_len * d_state || c.length() != seq_len * d_state {
    raise ShapeMismatch("mamba3_scan.b/c: length must be seq_len*d_state")
  }
  let has_theta = match theta {
    Some(th) => {
      if th.length() != seq_len * (d_state / 2) {
        raise ShapeMismatch(
          "mamba3_scan.theta: length must be seq_len*(d_state/2)",
        )
      }
      if d_state % 2 != 0 {
        raise InvalidConfig("mamba3_scan: theta requires even d_state")
      }
      true
    }
    None => false
  }
  let state = FixedArray::make(d_state * channels, (0.0 : Float))
  match initial_state {
    Some(s) => {
      if s.length() != d_state * channels {
        raise ShapeMismatch(
          "mamba3_scan.initial_state: length must be d_state*channels",
        )
      }
      for i = 0; i < d_state * channels; i = i + 1 {
        state[i] = s[i]
      }
    }
    None => ()
  }
  let prev_b = FixedArray::make(d_state, (0.0 : Float))
  let prev_x = FixedArray::make(channels, (0.0 : Float))
  let y = FixedArray::make(seq_len * channels, (0.0 : Float))
  let half = d_state / 2
  let theta_arr = match theta {
    Some(th) => th
    None => FixedArray::make(0, (0.0 : Float))
  }
  for t = 0; t < seq_len; t = t + 1 {
    let dtv = dt[t]
    let lamv = lambda[t]
    let alpha = @math.expf(dtv * a)
    let beta : Float = (1.0 - lamv) * dtv * alpha
    let gamma : Float = lamv * dtv
    if has_theta {
      // h_t = alpha R(theta) h_{t-1} + beta R(theta)(B_{t-1} x_{t-1})
      //       + gamma (B_t x_t)（论文 Eq. 5-11）
      for j = 0; j < half; j = j + 1 {
        let ang = theta_arr[t * half + j]
        let ct = @math.cosf(ang)
        let st = @math.sinf(ang)
        let n0 = 2 * j
        let n1 = n0 + 1
        for p = 0; p < channels; p = p + 1 {
          let h0 = state[n0 * channels + p]
          let h1 = state[n1 * channels + p]
          let x_cur = x[t * channels + p]
          let x_prev = prev_x[p]
          let b0 = beta * prev_b[n0] * x_prev
          let b1 = beta * prev_b[n1] * x_prev
          let c0 = gamma * b[t * d_state + n0] * x_cur
          let c1 = gamma * b[t * d_state + n1] * x_cur
          state[n0 * channels + p] = alpha * (h0 * ct - h1 * st) +
            (b0 * ct - b1 * st) +
            c0
          state[n1 * channels + p] = alpha * (h0 * st + h1 * ct) +
            (b0 * st + b1 * ct) +
            c1
        }
      }
    } else {
      for i = 0; i < d_state * channels; i = i + 1 {
        state[i] = alpha * state[i]
      }
      for n = 0; n < d_state; n = n + 1 {
        let b_cur = b[t * d_state + n]
        let b_prev = prev_b[n]
        for p = 0; p < channels; p = p + 1 {
          let x_cur = x[t * channels + p]
          let x_prev = prev_x[p]
          state[n * channels + p] = state[n * channels + p] +
            beta * b_prev * x_prev +
            gamma * b_cur * x_cur
        }
      }
    }
    for p = 0; p < channels; p = p + 1 {
      let mut acc = d * x[t * channels + p]
      for n = 0; n < d_state; n = n + 1 {
        acc = acc + c[t * d_state + n] * state[n * channels + p]
      }
      y[t * channels + p] = acc
    }
    for n = 0; n < d_state; n = n + 1 {
      prev_b[n] = b[t * d_state + n]
    }
    for p = 0; p < channels; p = p + 1 {
      prev_x[p] = x[t * channels + p]
    }
  }
  { y, final_state: state, prev_b, prev_x, }
}
