///|
/// Mamba-2 (SSD, Dao & Gu 2024) 配置。
/// `A` 参数化为每个 head 一个标量乘以单位阵；多头结构 `headdim = P`，
/// `ngroups` 控制 B/C 分组（要求 `nheads % ngroups == 0`）。
pub(all) struct Mamba2Config {
  d_model : Int32
  d_state : Int32
  headdim : Int32
  nheads : Int32
  ngroups : Int32
  d_conv : Int32
  d_inner : Int32
  dt_min : Float
  dt_max : Float
  eps : Float
}

///|
/// 构造 Mamba-2 配置。`headdim = 0` 时默认 `d_model / nheads`。
pub fn Mamba2Config::new(
  d_model : Int32,
  d_state~ : Int32 = 16,
  nheads~ : Int32 = 1,
  headdim~ : Int32 = 0,
  ngroups~ : Int32 = 1,
  d_conv~ : Int32 = 4,
  dt_min~ : Float = 0.001,
  dt_max~ : Float = 0.1,
  eps~ : Float = 1.0e-5,
) -> Mamba2Config raise MambaError {
  check_positive("Mamba2Config.d_model", d_model)
  check_positive("Mamba2Config.d_state", d_state)
  check_positive("Mamba2Config.nheads", nheads)
  check_positive("Mamba2Config.ngroups", ngroups)
  check_positive("Mamba2Config.d_conv", d_conv)
  check_range("Mamba2Config.dt_range", dt_min, dt_max)
  if !(eps > 0.0) {
    raise InvalidConfig("Mamba2Config.eps must be > 0")
  }
  if nheads % ngroups != 0 {
    raise InvalidConfig(
      "Mamba2Config: nheads (" +
      nheads.to_string() +
      ") must be divisible by ngroups (" +
      ngroups.to_string() +
      ")",
    )
  }
  let resolved_headdim = if headdim == 0 {
    if d_model % nheads != 0 {
      raise InvalidConfig(
        "Mamba2Config: d_model must be divisible by nheads when headdim=0",
      )
    }
    d_model / nheads
  } else {
    headdim
  }
  check_positive("Mamba2Config.headdim", resolved_headdim)
  {
    d_model,
    d_state,
    headdim: resolved_headdim,
    nheads,
    ngroups,
    d_conv,
    d_inner: nheads * resolved_headdim,
    dt_min,
    dt_max,
    eps,
  }
}

///|
/// Mamba-2 循环状态：卷积历史 + 每个 head 的矩阵状态 `[batch, nheads, d_state, headdim]`。
pub(all) struct Mamba2State {
  batch : Int32
  nheads : Int32
  headdim : Int32
  d_state : Int32
  conv : Conv1dState
  ssm : FixedArray[Float]
}

///|
/// 创建零初始化的 Mamba-2 状态。
pub fn Mamba2State::new(
  cfg : Mamba2Config,
  batch : Int32,
) -> Mamba2State raise MambaError {
  check_positive("Mamba2State.batch", batch)
  let conv = Conv1dState::new(batch, cfg.d_inner, cfg.d_conv)
  let ssm = FixedArray::make(
    batch * cfg.nheads * cfg.d_state * cfg.headdim,
    (0.0 : Float),
  )
  {
    batch,
    nheads: cfg.nheads,
    headdim: cfg.headdim,
    d_state: cfg.d_state,
    conv,
    ssm,
  }
}

///|
/// 将状态清零。
pub fn Mamba2State::reset(self : Mamba2State) -> Unit {
  self.conv.reset()
  let n = self.ssm.length()
  for i = 0; i < n; i = i + 1 {
    self.ssm[i] = (0.0 : Float)
  }
}

///|
/// Mamba-2 推理模型（float32，纯推理，recurrent 前向）。
///
/// 公式（Dao & Gu 2024, Mamba-2 SSD）：
/// - `A_h = -exp(a_log_h)` 为标量，等价于 `A = A_h * I_P`
/// - `alpha_t = exp(dt_t * A_h)`，`gamma_t = dt_t`
/// - `h_t = alpha_t h_{t-1} + gamma_t B_t x_t^T`（Eq. (1) 的标量衰减特例）
/// - `y_t = C_t^T h_t + D_h x_t`
/// - 门控与投影：`out_proj((y + D x) ⊙ SiLU(z))`
pub struct Mamba2 {
  cfg : Mamba2Config
  in_proj : Linear
  dt_bias : FixedArray[Float]
  conv : DepthwiseConv1d
  a_vals : FixedArray[Float]
  d_vals : FixedArray[Float]
  out_proj : Linear
}

///|
/// 构造 Mamba-2 模型并校验参数形状。
pub fn Mamba2::new(
  cfg : Mamba2Config,
  in_proj : Linear,
  dt_bias : @tensor.Tensor,
  conv : DepthwiseConv1d,
  a_log : @tensor.Tensor,
  d : @tensor.Tensor,
  out_proj : Linear,
) -> Mamba2 raise MambaError {
  let expected_in = 2 * cfg.d_inner + cfg.nheads + 2 * cfg.ngroups * cfg.d_state
  if in_proj.in_dim() != cfg.d_model || in_proj.out_dim() != expected_in {
    raise ShapeMismatch(
      "Mamba2.in_proj: expected [" +
      expected_in.to_string() +
      ", " +
      cfg.d_model.to_string() +
      "]",
    )
  }
  let dt_bias_buf = tensor_f32_checked(dt_bias, [cfg.nheads], "Mamba2.dt_bias")
  if conv.channels() != cfg.d_inner || conv.kernel_size() != cfg.d_conv {
    raise ShapeMismatch("Mamba2.conv: channels/kernel_size do not match config")
  }
  let a_log_buf = tensor_f32_checked(a_log, [cfg.nheads], "Mamba2.a_log")
  let a_vals = FixedArray::make(cfg.nheads, (0.0 : Float))
  for h = 0; h < cfg.nheads; h = h + 1 {
    a_vals[h] = -@math.expf(a_log_buf[h])
  }
  let d_vals = tensor_f32_checked(d, [cfg.nheads], "Mamba2.D")
  if out_proj.in_dim() != cfg.d_inner || out_proj.out_dim() != cfg.d_model {
    raise ShapeMismatch("Mamba2.out_proj: expected [d_model, d_inner]")
  }
  { cfg, in_proj, dt_bias: dt_bias_buf, conv, a_vals, d_vals, out_proj, }
}

///|
/// 读取配置。
pub fn Mamba2::config(self : Mamba2) -> Mamba2Config {
  self.cfg
}

///|
/// 读取离散化后的负 A 标量 `[nheads]`。
pub fn Mamba2::a_values(self : Mamba2) -> FixedArray[Float] {
  self.a_vals.copy()
}

///|
/// 对连续输入 `x[batch, seq_len, d_model]` 执行 recurrent 前向并原地更新 `state`。
pub fn Mamba2::forward_raw(
  self : Mamba2,
  x : FixedArray[Float],
  batch : Int32,
  seq_len : Int32,
  state : Mamba2State,
) -> FixedArray[Float] raise MambaError {
  if batch <= 0 || seq_len < 0 {
    raise InvalidConfig("Mamba2.forward_raw: invalid batch/seq_len")
  }
  let cfg = self.cfg
  if x.length() != batch * seq_len * cfg.d_model {
    raise ShapeMismatch(
      "Mamba2.forward_raw: expected input length " +
      (batch * seq_len * cfg.d_model).to_string() +
      ", got " +
      x.length().to_string(),
    )
  }
  if state.batch != batch ||
    state.nheads != cfg.nheads ||
    state.headdim != cfg.headdim ||
    state.d_state != cfg.d_state ||
    state.conv.channels != cfg.d_inner ||
    state.conv.kernel_size != cfg.d_conv {
    raise ShapeMismatch(
      "Mamba2.forward_raw: state dimensions do not match model",
    )
  }
  let d_inner = cfg.d_inner
  let headdim = cfg.headdim
  let nheads = cfg.nheads
  let ngroups = cfg.ngroups
  let d_state = cfg.d_state
  let rows = batch * seq_len
  let proj_dim = self.in_proj.out_dim()
  let proj = self.in_proj.forward_rows(x, rows)
  let x_branch = FixedArray::make(rows * d_inner, (0.0 : Float))
  let z = FixedArray::make(rows * d_inner, (0.0 : Float))
  let dt_raw = FixedArray::make(rows * nheads, (0.0 : Float))
  let b_raw = FixedArray::make(rows * ngroups * d_state, (0.0 : Float))
  let c_raw = FixedArray::make(rows * ngroups * d_state, (0.0 : Float))
  let off_z = d_inner
  let off_dt = 2 * d_inner
  let off_b = off_dt + nheads
  let off_c = off_b + ngroups * d_state
  for r = 0; r < rows; r = r + 1 {
    let src = r * proj_dim
    let dst_inner = r * d_inner
    for i = 0; i < d_inner; i = i + 1 {
      x_branch[dst_inner + i] = proj[src + i]
      z[dst_inner + i] = proj[src + off_z + i]
    }
    for h = 0; h < nheads; h = h + 1 {
      dt_raw[r * nheads + h] = proj[src + off_dt + h]
    }
    let bc_len = ngroups * d_state
    for i = 0; i < bc_len; i = i + 1 {
      b_raw[r * bc_len + i] = proj[src + off_b + i]
      c_raw[r * bc_len + i] = proj[src + off_c + i]
    }
  }
  let conv_out = self.conv.forward(x_branch, batch, seq_len, state.conv)
  let x_act = FixedArray::make(rows * d_inner, (0.0 : Float))
  for i = 0; i < rows * d_inner; i = i + 1 {
    x_act[i] = silu_scalar(conv_out[i])
  }
  let dt = FixedArray::make(rows * nheads, (0.0 : Float))
  for r = 0; r < rows; r = r + 1 {
    for h = 0; h < nheads; h = h + 1 {
      dt[r * nheads + h] = discretize_dt(
        dt_raw[r * nheads + h],
        self.dt_bias[h],
        cfg.dt_min,
        cfg.dt_max,
      )
    }
  }
  let heads_per_group = nheads / ngroups
  let y = FixedArray::make(rows * d_inner, (0.0 : Float))
  let bc_len = ngroups * d_state
  for bi = 0; bi < batch; bi = bi + 1 {
    for t = 0; t < seq_len; t = t + 1 {
      let r = bi * seq_len + t
      for h = 0; h < nheads; h = h + 1 {
        let g = h / heads_per_group
        let dtv = dt[r * nheads + h]
        let alpha = @math.expf(dtv * self.a_vals[h])
        let state_base = (bi * nheads + h) * d_state * headdim
        let x_base = r * d_inner + h * headdim
        let b_base = r * bc_len + g * d_state
        let c_base = b_base
        let y_base = x_base
        for p = 0; p < headdim; p = p + 1 {
          let xp = x_act[x_base + p]
          y[y_base + p] = self.d_vals[h] * xp
        }
        for n = 0; n < d_state; n = n + 1 {
          let bn = b_raw[b_base + n] * dtv
          let cn = c_raw[c_base + n]
          let h_base = state_base + n * headdim
          for p = 0; p < headdim; p = p + 1 {
            let xp = x_act[x_base + p]
            let h_new = alpha * state.ssm[h_base + p] + bn * xp
            state.ssm[h_base + p] = h_new
            y[y_base + p] = y[y_base + p] + cn * h_new
          }
        }
      }
    }
  }
  let gated = FixedArray::make(rows * d_inner, (0.0 : Float))
  for i = 0; i < rows * d_inner; i = i + 1 {
    gated[i] = y[i] * silu_scalar(z[i])
  }
  self.out_proj.forward_rows(gated, rows)
}

///|
/// 张量接口：输入 shape `[batch, seq_len, d_model]`，输出同 shape。
pub fn Mamba2::forward(
  self : Mamba2,
  x : @tensor.Tensor,
  state? : Mamba2State,
) -> @tensor.Tensor raise MambaError {
  let sh = x.shape()
  if sh.length() != 3 || sh[2] != self.cfg.d_model {
    raise ShapeMismatch(
      "Mamba2.forward: expected [batch, seq_len, d_model] with d_model=" +
      self.cfg.d_model.to_string(),
    )
  }
  let batch = sh[0]
  let seq_len = sh[1]
  let buf = tensor_f32_any(x, "Mamba2.forward input")
  let st = match state {
    Some(s) => s
    None => Mamba2State::new(self.cfg, batch)
  }
  let out = self.forward_raw(buf, batch, seq_len, st)
  make_tensor([batch, seq_len, self.cfg.d_model], out)
}

///|
/// 单步增量解码：输入 `[batch, d_model]`，返回 `[batch, d_model]` 并原地更新 `state`。
pub fn Mamba2::step(
  self : Mamba2,
  x : FixedArray[Float],
  state : Mamba2State,
) -> FixedArray[Float] raise MambaError {
  if x.length() != state.batch * self.cfg.d_model {
    raise ShapeMismatch(
      "Mamba2.step: expected input length " +
      (state.batch * self.cfg.d_model).to_string() +
      ", got " +
      x.length().to_string(),
    )
  }
  self.forward_raw(x, state.batch, 1, state)
}

///|
/// SSD 前向输出：`y` 布局 `[batch, seq_len, nheads, headdim]`，
/// `final_state` 布局 `[batch, nheads, d_state, headdim]`。
pub struct SsdOutput {
  y : FixedArray[Float]
  final_state : FixedArray[Float]
}

///|
/// 读取 SSD 输出 `y`。
pub fn SsdOutput::y(self : SsdOutput) -> FixedArray[Float] {
  self.y
}

///|
/// 读取 SSD 最终状态。
pub fn SsdOutput::final_state(self : SsdOutput) -> FixedArray[Float] {
  self.final_state
}

///|
/// 校验 SSD 接口的连续缓冲区形状。
fn ssd_check_inputs(
  cfg : Mamba2Config,
  x : FixedArray[Float],
  dt : FixedArray[Float],
  b : FixedArray[Float],
  c : FixedArray[Float],
  a : FixedArray[Float],
  d : FixedArray[Float],
  initial_state : FixedArray[Float]?,
  batch : Int32,
  seq_len : Int32,
) -> Unit raise MambaError {
  if batch <= 0 || seq_len < 0 {
    raise InvalidConfig("SSD: invalid batch/seq_len")
  }
  let x_len = batch * seq_len * cfg.nheads * cfg.headdim
  let dt_len = batch * seq_len * cfg.nheads
  let bc_len = batch * seq_len * cfg.ngroups * cfg.d_state
  if x.length() != x_len {
    raise ShapeMismatch(
      "SSD.x: expected length " +
      x_len.to_string() +
      ", got " +
      x.length().to_string(),
    )
  }
  if dt.length() != dt_len {
    raise ShapeMismatch(
      "SSD.dt: expected length " +
      dt_len.to_string() +
      ", got " +
      dt.length().to_string(),
    )
  }
  if b.length() != bc_len || c.length() != bc_len {
    raise ShapeMismatch(
      "SSD.B/C: expected length " +
      bc_len.to_string() +
      ", got B=" +
      b.length().to_string() +
      ", C=" +
      c.length().to_string(),
    )
  }
  if a.length() != cfg.nheads || d.length() != cfg.nheads {
    raise ShapeMismatch(
      "SSD.A/D: expected length nheads=" + cfg.nheads.to_string(),
    )
  }
  match initial_state {
    Some(s) => {
      let st_len = batch * cfg.nheads * cfg.d_state * cfg.headdim
      if s.length() != st_len {
        raise ShapeMismatch(
          "SSD.initial_state: expected length " +
          st_len.to_string() +
          ", got " +
          s.length().to_string(),
        )
      }
    }
    None => ()
  }
}

///|
/// Mamba-2 SSD recurrent 形式（逐时间步）：
/// `h_t = exp(dt_t A_h) h_{t-1} + dt_t B_t x_t^T`，`y_t = C_t^T h_t + D_h x_t`。
/// 输入 `x[batch, seq_len, nheads, headdim]`、`dt[batch, seq_len, nheads]`、
/// `B/C[batch, seq_len, ngroups, d_state]`、`A/D[nheads]`。
pub fn mamba2_ssd_forward_recurrent(
  cfg : Mamba2Config,
  x : FixedArray[Float],
  dt : FixedArray[Float],
  b : FixedArray[Float],
  c : FixedArray[Float],
  a : FixedArray[Float],
  d : FixedArray[Float],
  batch : Int32,
  seq_len : Int32,
  initial_state? : FixedArray[Float],
) -> SsdOutput raise MambaError {
  ssd_check_inputs(cfg, x, dt, b, c, a, d, initial_state, batch, seq_len)
  let nheads = cfg.nheads
  let headdim = cfg.headdim
  let ngroups = cfg.ngroups
  let d_state = cfg.d_state
  let st_len = batch * nheads * d_state * headdim
  let state = match initial_state {
    Some(s) => s.copy()
    None => FixedArray::make(st_len, (0.0 : Float))
  }
  let y = FixedArray::make(batch * seq_len * nheads * headdim, (0.0 : Float))
  let heads_per_group = nheads / ngroups
  for bi = 0; bi < batch; bi = bi + 1 {
    for t = 0; t < seq_len; t = t + 1 {
      for h = 0; h < nheads; h = h + 1 {
        let g = h / heads_per_group
        let dtv = dt[(bi * seq_len + t) * nheads + h]
        let alpha = @math.expf(dtv * a[h])
        let x_base = ((bi * seq_len + t) * nheads + h) * headdim
        let b_base = ((bi * seq_len + t) * ngroups + g) * d_state
        let c_base = b_base
        let state_base = (bi * nheads + h) * d_state * headdim
        for p = 0; p < headdim; p = p + 1 {
          y[x_base + p] = d[h] * x[x_base + p]
        }
        for n = 0; n < d_state; n = n + 1 {
          let bn = b[b_base + n] * dtv
          let cn = c[c_base + n]
          let h_base = state_base + n * headdim
          for p = 0; p < headdim; p = p + 1 {
            let h_new = alpha * state[h_base + p] + bn * x[x_base + p]
            state[h_base + p] = h_new
            y[x_base + p] = y[x_base + p] + cn * h_new
          }
        }
      }
    }
  }
  { y, final_state: state, }
}

///|
/// Mamba-2 SSD 的 chunked/parallel 矩阵形式。将序列切成 `chunk_size` 块，
/// 块内构造 decayed 下三角 SSD 矩阵
/// `M[i,k] = exp(L_i - L_k) (C_i · B_k) dt_k`（`k <= i`，`L_i` 为块内累积 log-decay），
/// 通过矩阵乘 `M @ X` 一次算出块内输出，并用 `exp(L_last)` 传递跨块状态。
/// 当 `chunk_size >= seq_len` 时退化为整序列 parallel 形式。
pub fn mamba2_ssd_forward_chunked(
  cfg : Mamba2Config,
  x : FixedArray[Float],
  dt : FixedArray[Float],
  b : FixedArray[Float],
  c : FixedArray[Float],
  a : FixedArray[Float],
  d : FixedArray[Float],
  batch : Int32,
  seq_len : Int32,
  chunk_size~ : Int32 = 16,
  initial_state? : FixedArray[Float],
) -> SsdOutput raise MambaError {
  if chunk_size <= 0 {
    raise InvalidConfig("SSD.chunk_size must be > 0")
  }
  ssd_check_inputs(cfg, x, dt, b, c, a, d, initial_state, batch, seq_len)
  let nheads = cfg.nheads
  let headdim = cfg.headdim
  let ngroups = cfg.ngroups
  let d_state = cfg.d_state
  let st_len = batch * nheads * d_state * headdim
  let final_state = match initial_state {
    Some(s) => s.copy()
    None => FixedArray::make(st_len, (0.0 : Float))
  }
  let y = FixedArray::make(batch * seq_len * nheads * headdim, (0.0 : Float))
  let heads_per_group = nheads / ngroups
  for bi = 0; bi < batch; bi = bi + 1 {
    for h = 0; h < nheads; h = h + 1 {
      let g = h / heads_per_group
      let state_off = (bi * nheads + h) * d_state * headdim
      let head_state = FixedArray::make(d_state * headdim, (0.0 : Float))
      for idx = 0; idx < d_state * headdim; idx = idx + 1 {
        head_state[idx] = final_state[state_off + idx]
      }
      let mut chunk_start = 0
      while chunk_start < seq_len {
        let lc = if chunk_start + chunk_size <= seq_len {
          chunk_size
        } else {
          seq_len - chunk_start
        }
        // 块内累积 log-decay（包含当前时刻的 alpha）
        let logcum = FixedArray::make(lc, (0.0 : Float))
        let mut running : Float = 0.0
        for i = 0; i < lc; i = i + 1 {
          let t = chunk_start + i
          let dtv = dt[(bi * seq_len + t) * nheads + h]
          running = running + dtv * a[h]
          logcum[i] = running
        }
        // X[lc, P]
        let xmat = FixedArray::make(lc * headdim, (0.0 : Float))
        for i = 0; i < lc; i = i + 1 {
          let t = chunk_start + i
          let x_base = ((bi * seq_len + t) * nheads + h) * headdim
          for p = 0; p < headdim; p = p + 1 {
            xmat[i * headdim + p] = x[x_base + p]
          }
        }
        // 下三角 SSD 矩阵 M[lc, lc]
        let mmat = FixedArray::make(lc * lc, (0.0 : Float))
        for i = 0; i < lc; i = i + 1 {
          let t_i = chunk_start + i
          let c_base = ((bi * seq_len + t_i) * ngroups + g) * d_state
          for k = 0; k < i + 1; k = k + 1 {
            let t_k = chunk_start + k
            let b_base = ((bi * seq_len + t_k) * ngroups + g) * d_state
            let mut dot : Float = 0.0
            for n = 0; n < d_state; n = n + 1 {
              dot = dot + c[c_base + n] * b[b_base + n]
            }
            let dt_k = dt[(bi * seq_len + t_k) * nheads + h]
            let decay = @math.expf(logcum[i] - logcum[k])
            mmat[i * lc + k] = decay * dot * dt_k
          }
        }
        let mx = FixedArray::make(lc * headdim, (0.0 : Float))
        @gemm.matmul_2d_simd_f32(mmat, 0, xmat, 0, mx, 0, lc, lc, headdim)
        // 块内输出 + 跨块 carry + D skip
        for i = 0; i < lc; i = i + 1 {
          let t_i = chunk_start + i
          let x_base = ((bi * seq_len + t_i) * nheads + h) * headdim
          let c_base = ((bi * seq_len + t_i) * ngroups + g) * d_state
          let decay_i = @math.expf(logcum[i])
          for p = 0; p < headdim; p = p + 1 {
            let mut carry : Float = 0.0
            for n = 0; n < d_state; n = n + 1 {
              carry = carry + c[c_base + n] * head_state[n * headdim + p]
            }
            let xv = xmat[i * headdim + p]
            y[x_base + p] = mx[i * headdim + p] + decay_i * carry + d[h] * xv
          }
        }
        // 块状态更新：h_end = exp(L_last) h_prev + sum_k w_k B_k x_k^T
        let l_last = logcum[lc - 1]
        let decay_last = @math.expf(l_last)
        let weights = FixedArray::make(lc, (0.0 : Float))
        for k = 0; k < lc; k = k + 1 {
          let t_k = chunk_start + k
          let dt_k = dt[(bi * seq_len + t_k) * nheads + h]
          weights[k] = @math.expf(l_last - logcum[k]) * dt_k
        }
        let new_state = FixedArray::make(d_state * headdim, (0.0 : Float))
        for n = 0; n < d_state; n = n + 1 {
          for p = 0; p < headdim; p = p + 1 {
            let mut acc = decay_last * head_state[n * headdim + p]
            for k = 0; k < lc; k = k + 1 {
              let t_k = chunk_start + k
              let b_val = b[((bi * seq_len + t_k) * ngroups + g) * d_state + n]
              acc = acc + weights[k] * b_val * xmat[k * headdim + p]
            }
            new_state[n * headdim + p] = acc
          }
        }
        for idx = 0; idx < d_state * headdim; idx = idx + 1 {
          head_state[idx] = new_state[idx]
        }
        chunk_start = chunk_start + lc
      }
      for idx = 0; idx < d_state * headdim; idx = idx + 1 {
        final_state[state_off + idx] = head_state[idx]
      }
    }
  }
  { y, final_state, }
}

///|
/// 整序列 parallel 版 SSD（等价于 `chunk_size = seq_len` 的 chunked 形式）。
pub fn mamba2_ssd_forward_parallel(
  cfg : Mamba2Config,
  x : FixedArray[Float],
  dt : FixedArray[Float],
  b : FixedArray[Float],
  c : FixedArray[Float],
  a : FixedArray[Float],
  d : FixedArray[Float],
  batch : Int32,
  seq_len : Int32,
  initial_state? : FixedArray[Float],
) -> SsdOutput raise MambaError {
  let cs = if seq_len > 0 { seq_len } else { 1 }
  mamba2_ssd_forward_chunked(
    cfg,
    x,
    dt,
    b,
    c,
    a,
    d,
    batch,
    seq_len,
    chunk_size=cs,
    initial_state?,
  )
}
