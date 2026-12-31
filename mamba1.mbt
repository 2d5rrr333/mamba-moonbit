///|
/// Mamba-1 (S6, Gu & Dao 2023) 配置。
pub(all) struct Mamba1Config {
  d_model : Int32
  d_state : Int32
  d_inner : Int32
  d_conv : Int32
  dt_rank : Int32
  dt_min : Float
  dt_max : Float
  eps : Float
}

///|
/// 构造 Mamba-1 配置。
/// - `d_inner = 0` 时默认等于 `d_model`
/// - `dt_rank = 0` 时默认 `max(1, ceil(d_model / 16))`
pub fn Mamba1Config::new(
  d_model : Int32,
  d_state~ : Int32 = 16,
  d_inner~ : Int32 = 0,
  d_conv~ : Int32 = 4,
  dt_rank~ : Int32 = 0,
  dt_min~ : Float = 0.001,
  dt_max~ : Float = 0.1,
  eps~ : Float = 1.0e-5,
) -> Mamba1Config raise MambaError {
  check_positive("Mamba1Config.d_model", d_model)
  check_positive("Mamba1Config.d_state", d_state)
  check_positive("Mamba1Config.d_conv", d_conv)
  if d_inner < 0 {
    raise InvalidConfig("Mamba1Config.d_inner must be >= 0")
  }
  if dt_rank < 0 {
    raise InvalidConfig("Mamba1Config.dt_rank must be >= 0")
  }
  check_range("Mamba1Config.dt_range", dt_min, dt_max)
  if !(eps > 0.0) {
    raise InvalidConfig("Mamba1Config.eps must be > 0")
  }
  let resolved_inner = if d_inner == 0 { d_model } else { d_inner }
  let resolved_rank = if dt_rank == 0 {
    let r = (d_model + 15) / 16
    if r < 1 {
      1
    } else {
      r
    }
  } else {
    dt_rank
  }
  {
    d_model,
    d_state,
    d_inner: resolved_inner,
    d_conv,
    dt_rank: resolved_rank,
    dt_min,
    dt_max,
    eps,
  }
}

///|
/// Mamba-1 循环状态：卷积历史 + 选择性扫描状态 `[batch, d_inner, d_state]`。
pub(all) struct Mamba1State {
  batch : Int32
  d_inner : Int32
  d_state : Int32
  conv : Conv1dState
  ssm : FixedArray[Float]
}

///|
/// 创建零初始化的 Mamba-1 状态。
pub fn Mamba1State::new(
  cfg : Mamba1Config,
  batch : Int32,
) -> Mamba1State raise MambaError {
  check_positive("Mamba1State.batch", batch)
  let conv = Conv1dState::new(batch, cfg.d_inner, cfg.d_conv)
  let ssm = FixedArray::make(batch * cfg.d_inner * cfg.d_state, (0.0 : Float))
  { batch, d_inner: cfg.d_inner, d_state: cfg.d_state, conv, ssm, }
}

///|
/// 将状态清零。
pub fn Mamba1State::reset(self : Mamba1State) -> Unit {
  self.conv.reset()
  let n = self.ssm.length()
  for i = 0; i < n; i = i + 1 {
    self.ssm[i] = (0.0 : Float)
  }
}

///|
/// Mamba-1 推理模型（float32，纯推理）。
///
/// 公式（Gu & Dao 2023, Eq. (1)-(4)）：
/// - `[x, z, dt_raw, B, C] = split(in_proj(u))`
/// - `x = SiLU(causal_dwconv(x))`
/// - `dt = clamp(softplus(dt_proj(dt_raw) + dt_bias), dt_min, dt_max)`
/// - `A_bar = exp(dt * A)`，`A = -exp(a_log)` 为负对角
/// - `B_bar = dt * B`
/// - `h_t = A_bar ⊙ h_{t-1} + B_bar ⊙ x_t`（Eq. (2) 离散 SSM）
/// - `y_t = C_t · h_t + D ⊙ x_t`（Eq. (1)(3) 选择性扫描）
/// - `out = out_proj(y ⊙ SiLU(z))`
pub struct Mamba1 {
  cfg : Mamba1Config
  in_proj : Linear
  dt_proj : Linear
  dt_bias : FixedArray[Float]
  conv : DepthwiseConv1d
  a_vals : FixedArray[Float]
  d_vals : FixedArray[Float]
  out_proj : Linear
}

///|
/// 构造 Mamba-1 模型并校验所有参数形状。
pub fn Mamba1::new(
  cfg : Mamba1Config,
  in_proj : Linear,
  dt_proj : Linear,
  dt_bias : @tensor.Tensor,
  conv : DepthwiseConv1d,
  a_log : @tensor.Tensor,
  d : @tensor.Tensor,
  out_proj : Linear,
) -> Mamba1 raise MambaError {
  let d_inner = cfg.d_inner
  let d_state = cfg.d_state
  let dt_rank = cfg.dt_rank
  let expected_in = 2 * d_inner + dt_rank + 2 * d_state
  if in_proj.in_dim() != cfg.d_model || in_proj.out_dim() != expected_in {
    raise ShapeMismatch(
      "Mamba1.in_proj: expected [" +
      expected_in.to_string() +
      ", " +
      cfg.d_model.to_string() +
      "]",
    )
  }
  if dt_proj.in_dim() != dt_rank || dt_proj.out_dim() != d_inner {
    raise ShapeMismatch("Mamba1.dt_proj: expected [d_inner, dt_rank]")
  }
  let dt_bias_buf = tensor_f32_checked(dt_bias, [d_inner], "Mamba1.dt_bias")
  if conv.channels() != d_inner || conv.kernel_size() != cfg.d_conv {
    raise ShapeMismatch("Mamba1.conv: channels/kernel_size do not match config")
  }
  let a_log_buf = tensor_f32_checked(a_log, [d_inner, d_state], "Mamba1.a_log")
  let a_vals = FixedArray::make(d_inner * d_state, (0.0 : Float))
  for i = 0; i < d_inner * d_state; i = i + 1 {
    a_vals[i] = -@math.expf(a_log_buf[i])
  }
  let d_vals = tensor_f32_checked(d, [d_inner], "Mamba1.D")
  if out_proj.in_dim() != d_inner || out_proj.out_dim() != cfg.d_model {
    raise ShapeMismatch("Mamba1.out_proj: expected [d_model, d_inner]")
  }
  {
    cfg,
    in_proj,
    dt_proj,
    dt_bias: dt_bias_buf,
    conv,
    a_vals,
    d_vals,
    out_proj,
  }
}

///|
/// 读取配置。
pub fn Mamba1::config(self : Mamba1) -> Mamba1Config {
  self.cfg
}

///|
/// 读取离散化后的负 A 参数 `[d_inner, d_state]`（只读副本）。
pub fn Mamba1::a_values(self : Mamba1) -> FixedArray[Float] {
  self.a_vals.copy()
}

///|
/// 对连续输入 `x[batch, seq_len, d_model]` 执行前向推理并原地更新 `state`。
pub fn Mamba1::forward_raw(
  self : Mamba1,
  x : FixedArray[Float],
  batch : Int32,
  seq_len : Int32,
  state : Mamba1State,
) -> FixedArray[Float] raise MambaError {
  if batch <= 0 || seq_len < 0 {
    raise InvalidConfig("Mamba1.forward_raw: invalid batch/seq_len")
  }
  if x.length() != batch * seq_len * self.cfg.d_model {
    raise ShapeMismatch(
      "Mamba1.forward_raw: expected input length " +
      (batch * seq_len * self.cfg.d_model).to_string() +
      ", got " +
      x.length().to_string(),
    )
  }
  if state.batch != batch ||
    state.d_inner != self.cfg.d_inner ||
    state.d_state != self.cfg.d_state ||
    state.conv.channels != self.cfg.d_inner ||
    state.conv.kernel_size != self.cfg.d_conv {
    raise ShapeMismatch(
      "Mamba1.forward_raw: state dimensions do not match model",
    )
  }
  let d_inner = self.cfg.d_inner
  let d_state = self.cfg.d_state
  let dt_rank = self.cfg.dt_rank
  let rows = batch * seq_len
  let proj_dim = self.in_proj.out_dim()
  let proj = self.in_proj.forward_rows(x, rows)
  // 拆分 in_proj 输出
  let x_branch = FixedArray::make(rows * d_inner, (0.0 : Float))
  let z = FixedArray::make(rows * d_inner, (0.0 : Float))
  let dt_raw = FixedArray::make(rows * dt_rank, (0.0 : Float))
  let b_raw = FixedArray::make(rows * d_state, (0.0 : Float))
  let c_raw = FixedArray::make(rows * d_state, (0.0 : Float))
  let off_z = d_inner
  let off_dt = 2 * d_inner
  let off_b = off_dt + dt_rank
  let off_c = off_b + d_state
  for r = 0; r < rows; r = r + 1 {
    let src = r * proj_dim
    let dst_inner = r * d_inner
    for i = 0; i < d_inner; i = i + 1 {
      x_branch[dst_inner + i] = proj[src + i]
      z[dst_inner + i] = proj[src + off_z + i]
    }
    let dst_dt = r * dt_rank
    for i = 0; i < dt_rank; i = i + 1 {
      dt_raw[dst_dt + i] = proj[src + off_dt + i]
    }
    let dst_bc = r * d_state
    for i = 0; i < d_state; i = i + 1 {
      b_raw[dst_bc + i] = proj[src + off_b + i]
      c_raw[dst_bc + i] = proj[src + off_c + i]
    }
  }
  // 因果 depthwise conv1d + SiLU
  let conv_out = self.conv.forward(x_branch, batch, seq_len, state.conv)
  let x_act = FixedArray::make(rows * d_inner, (0.0 : Float))
  for i = 0; i < rows * d_inner; i = i + 1 {
    x_act[i] = silu_scalar(conv_out[i])
  }
  // dt = clamp(softplus(dt_proj(dt_raw) + dt_bias), dt_min, dt_max)
  let dt_lin = self.dt_proj.forward_rows(dt_raw, rows)
  let dt = FixedArray::make(rows * d_inner, (0.0 : Float))
  for r = 0; r < rows; r = r + 1 {
    let base = r * d_inner
    for i = 0; i < d_inner; i = i + 1 {
      dt[base + i] = discretize_dt(
        dt_lin[base + i],
        self.dt_bias[i],
        self.cfg.dt_min,
        self.cfg.dt_max,
      )
    }
  }
  // 选择性扫描（逐 batch、逐时间步）
  let y_vec = FixedArray::make(rows * d_inner, (0.0 : Float))
  for bi = 0; bi < batch; bi = bi + 1 {
    for t = 0; t < seq_len; t = t + 1 {
      let r = bi * seq_len + t
      let inner_base = r * d_inner
      let bc_base = r * d_state
      for i = 0; i < d_inner; i = i + 1 {
        let xv = x_act[inner_base + i]
        let dtv = dt[inner_base + i]
        let h_base = (bi * d_inner + i) * d_state
        let mut acc : Float = self.d_vals[i] * xv
        for n = 0; n < d_state; n = n + 1 {
          let a_bar = @math.expf(dtv * self.a_vals[i * d_state + n])
          let b_bar = dtv * b_raw[bc_base + n]
          let h_new = a_bar * state.ssm[h_base + n] + b_bar * xv
          state.ssm[h_base + n] = h_new
          acc = acc + c_raw[bc_base + n] * h_new
        }
        y_vec[inner_base + i] = acc
      }
    }
  }
  // 门控 y ⊙ SiLU(z)
  let gated = FixedArray::make(rows * d_inner, (0.0 : Float))
  for i = 0; i < rows * d_inner; i = i + 1 {
    gated[i] = y_vec[i] * silu_scalar(z[i])
  }
  self.out_proj.forward_rows(gated, rows)
}

///|
/// 张量接口：输入 shape `[batch, seq_len, d_model]`，输出同 shape。
/// 可传入 `state` 以在多次调用之间保持增量状态；不传则使用零初始状态。
pub fn Mamba1::forward(
  self : Mamba1,
  x : @tensor.Tensor,
  state? : Mamba1State,
) -> @tensor.Tensor raise MambaError {
  let sh = x.shape()
  if sh.length() != 3 || sh[2] != self.cfg.d_model {
    raise ShapeMismatch(
      "Mamba1.forward: expected [batch, seq_len, d_model] with d_model=" +
      self.cfg.d_model.to_string(),
    )
  }
  let batch = sh[0]
  let seq_len = sh[1]
  let buf = tensor_f32_any(x, "Mamba1.forward input")
  let st = match state {
    Some(s) => s
    None => Mamba1State::new(self.cfg, batch)
  }
  let out = self.forward_raw(buf, batch, seq_len, st)
  make_tensor([batch, seq_len, self.cfg.d_model], out)
}

///|
/// 单步增量解码：输入 `[batch, d_model]`，返回 `[batch, d_model]` 并原地更新 `state`。
pub fn Mamba1::step(
  self : Mamba1,
  x : FixedArray[Float],
  state : Mamba1State,
) -> FixedArray[Float] raise MambaError {
  if x.length() != state.batch * self.cfg.d_model {
    raise ShapeMismatch(
      "Mamba1.step: expected input length " +
      (state.batch * self.cfg.d_model).to_string() +
      ", got " +
      x.length().to_string(),
    )
  }
  self.forward_raw(x, state.batch, 1, state)
}
