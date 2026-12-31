///|
/// 库内统一错误类型：配置非法、形状不匹配、数据类型不匹配。
pub suberror MambaError {
  InvalidConfig(String)
  ShapeMismatch(String)
  DTypeMismatch(String)
}

///|
/// 校验正整数维度参数。
fn check_positive(name : String, value : Int32) -> Unit raise MambaError {
  if value <= 0 {
    raise InvalidConfig(name + " must be > 0, got " + value.to_string())
  }
}

///|
/// 校验 `a` 与 `b` 均为正值且 `a <= b`。
fn check_range(
  name : String,
  low : Float,
  high : Float,
) -> Unit raise MambaError {
  if !(low > 0.0) || !(high >= low) {
    raise InvalidConfig(
      name +
      " must satisfy 0 < low <= high, got [" +
      low.to_string() +
      ", " +
      high.to_string() +
      "]",
    )
  }
}

///|
/// 从 @tensor.Tensor 提取连续 Float32 缓冲区，不检查形状。
fn tensor_f32_any(
  t : @tensor.Tensor,
  name : String,
) -> FixedArray[Float] raise MambaError {
  if t.dtype() != @tensor.Float32 {
    raise DTypeMismatch(
      name + ": expected Float32 tensor, got " + t.dtype().short_name(),
    )
  }
  let c = t.contiguous() catch {
    _ => raise ShapeMismatch(name + ": failed to materialize contiguous tensor")
  }
  c.to_f32_buffer() catch {
    _ => raise DTypeMismatch(name + ": failed to extract Float32 buffer")
  }
}

///|
/// 校验张量形状与 dtype 后返回连续 Float32 缓冲区。
fn tensor_f32_checked(
  t : @tensor.Tensor,
  expected : Array[Int32],
  name : String,
) -> FixedArray[Float] raise MambaError {
  let sh = t.shape()
  let mut ok = sh.length() == expected.length()
  if ok {
    for i = 0; i < sh.length(); i = i + 1 {
      if sh[i] != expected[i] {
        ok = false
      }
    }
  }
  if !ok {
    raise ShapeMismatch(
      name +
      ": expected shape " +
      @tensor.format_shape(expected) +
      ", got " +
      @tensor.format_shape(sh),
    )
  }
  tensor_f32_any(t, name)
}

///|
/// 从连续 Float32 缓冲区构造 @tensor.Tensor。
fn make_tensor(
  shape : Array[Int32],
  buf : FixedArray[Float],
) -> @tensor.Tensor raise MambaError {
  @tensor.Tensor::from_f32(shape, buf) catch {
    _ => raise ShapeMismatch("failed to construct output tensor")
  }
}

///|
/// 深度可分离一维卷积（causal depthwise conv1d，Mamba 系列默认 d_conv = 4）。
///
/// 权重布局 `weight[channels, kernel_size]`，`w[c, k]` 作用于 `x[t - k]`；
/// 序列左侧以 0 填充，因此输出长度与输入长度一致：
/// `y[b, t, c] = bias[c] + sum_{k=0}^{K-1} w[c, k] * x[b, t-k, c]`
pub struct DepthwiseConv1d {
  channels : Int32
  kernel_size : Int32
  weight : @tensor.Tensor
  bias : @tensor.Tensor?
  w : FixedArray[Float]
  b : FixedArray[Float]
}

///|
/// 创建因果深度可分离一维卷积层。
pub fn DepthwiseConv1d::new(
  channels : Int32,
  kernel_size : Int32,
  weight : @tensor.Tensor,
  bias? : @tensor.Tensor,
) -> DepthwiseConv1d raise MambaError {
  check_positive("DepthwiseConv1d.channels", channels)
  check_positive("DepthwiseConv1d.kernel_size", kernel_size)
  let w = tensor_f32_checked(
    weight,
    [channels, kernel_size],
    "DepthwiseConv1d.weight",
  )
  let b_buf = match bias {
    Some(bt) => tensor_f32_checked(bt, [channels], "DepthwiseConv1d.bias")
    None => FixedArray::make(channels, (0.0 : Float))
  }
  let b_tensor = match bias {
    Some(_) => bias
    None => None
  }
  { channels, kernel_size, weight, bias: b_tensor, w, b: b_buf, }
}

///|
/// 读取通道数。
pub fn DepthwiseConv1d::channels(self : DepthwiseConv1d) -> Int32 {
  self.channels
}

///|
/// 读取卷积核宽度。
pub fn DepthwiseConv1d::kernel_size(self : DepthwiseConv1d) -> Int32 {
  self.kernel_size
}

///|
/// 卷积增量状态：保存每个 batch/channel 最近 `kernel_size - 1` 个输入。
pub(all) struct Conv1dState {
  batch : Int32
  channels : Int32
  kernel_size : Int32
  /// 布局 `[batch, channels, kernel_size - 1]`，按时间从旧到新排列。
  history : FixedArray[Float]
}

///|
/// 创建零初始化的卷积状态。
pub fn Conv1dState::new(
  batch : Int32,
  channels : Int32,
  kernel_size : Int32,
) -> Conv1dState raise MambaError {
  check_positive("Conv1dState.batch", batch)
  check_positive("Conv1dState.channels", channels)
  check_positive("Conv1dState.kernel_size", kernel_size)
  let hist_len = kernel_size - 1
  {
    batch,
    channels,
    kernel_size,
    history: FixedArray::make(batch * channels * hist_len, (0.0 : Float)),
  }
}

///|
/// 将卷积状态清零（用于重新开始一段序列）。
pub fn Conv1dState::reset(self : Conv1dState) -> Unit {
  let n = self.history.length()
  for i = 0; i < n; i = i + 1 {
    self.history[i] = (0.0 : Float)
  }
}

///|
/// 对 `[batch, seq_len, channels]` 连续输入执行因果深度可分离一维卷积，
/// 同时读取并原地更新 `state`（因此可无缝支持 prefill 后接单步增量解码）。
pub fn DepthwiseConv1d::forward(
  self : DepthwiseConv1d,
  x : FixedArray[Float],
  batch : Int32,
  seq_len : Int32,
  state : Conv1dState,
) -> FixedArray[Float] raise MambaError {
  if batch <= 0 || seq_len < 0 {
    raise InvalidConfig("DepthwiseConv1d.forward: invalid batch/seq_len")
  }
  if x.length() != batch * seq_len * self.channels {
    raise ShapeMismatch(
      "DepthwiseConv1d.forward: expected input length " +
      (batch * seq_len * self.channels).to_string() +
      ", got " +
      x.length().to_string(),
    )
  }
  if state.batch != batch ||
    state.channels != self.channels ||
    state.kernel_size != self.kernel_size {
    raise ShapeMismatch(
      "DepthwiseConv1d.forward: conv state shape does not match conv layer",
    )
  }
  let c = self.channels
  let k_size = self.kernel_size
  let hist_len = k_size - 1
  let out = FixedArray::make(batch * seq_len * c, (0.0 : Float))
  for bi = 0; bi < batch; bi = bi + 1 {
    for t = 0; t < seq_len; t = t + 1 {
      let x_base = (bi * seq_len + t) * c
      let out_base = x_base
      for ch = 0; ch < c; ch = ch + 1 {
        let x_cur = x[x_base + ch]
        let hist_base = (bi * c + ch) * hist_len
        let mut acc = self.b[ch]
        for k = 0; k < k_size; k = k + 1 {
          let val = if k == 0 {
            x_cur
          } else {
            // k=1 取最近一次输入 history[hist_len-1]，k=hist_len 取最旧输入 history[0]
            state.history[hist_base + hist_len - k]
          }
          acc = acc + self.w[ch * k_size + k] * val
        }
        out[out_base + ch] = acc
        // 更新历史：左移并写入当前输入
        for j = 0; j < hist_len - 1; j = j + 1 {
          state.history[hist_base + j] = state.history[hist_base + j + 1]
        }
        if hist_len > 0 {
          state.history[hist_base + hist_len - 1] = x_cur
        }
      }
    }
  }
  out
}

///|
/// 逐元素 sigmoid，数值稳定写法。
pub fn sigmoid(x : Float) -> Float {
  if x >= 0.0 {
    let e = @math.expf(-x)
    1.0 / (1.0 + e)
  } else {
    let e = @math.expf(x)
    e / (1.0 + e)
  }
}

///|
/// 逐元素 SiLU：`x * sigmoid(x)`。
pub fn silu_scalar(x : Float) -> Float {
  x * sigmoid(x)
}

///|
/// 数值稳定的 softplus：`log(1 + exp(x))`。
pub fn softplus_scalar(x : Float) -> Float {
  if x > 20.0 {
    x
  } else if x < -20.0 {
    @math.expf(x)
  } else {
    @math.lnf(1.0 + @math.expf(x))
  }
}

///|
/// dt 离散化：`softplus(raw + bias)` 后 clamp 到 `[dt_min, dt_max]`。
pub fn discretize_dt(
  raw : Float,
  bias : Float,
  dt_min : Float,
  dt_max : Float,
) -> Float {
  let v = softplus_scalar(raw + bias)
  if v < dt_min {
    dt_min
  } else if v > dt_max {
    dt_max
  } else {
    v
  }
}

///|
/// 逐行 RMSNorm：`y[r, j] = x[r, j] / sqrt(mean(x[r]^2) + eps) * weight[j]`。
pub fn rmsnorm_rows(
  x : FixedArray[Float],
  rows : Int32,
  dim : Int32,
  weight : FixedArray[Float],
  eps : Float,
) -> FixedArray[Float] {
  let out = FixedArray::make(rows * dim, (0.0 : Float))
  let inv_dim : Float = 1.0 / Float::from_int(dim)
  for r = 0; r < rows; r = r + 1 {
    let base = r * dim
    let mut sum_sq : Float = 0.0
    for j = 0; j < dim; j = j + 1 {
      let v = x[base + j]
      sum_sq = sum_sq + v * v
    }
    let inv_rms : Float = 1.0 / (sum_sq * inv_dim + eps).sqrt()
    for j = 0; j < dim; j = j + 1 {
      out[base + j] = x[base + j] * inv_rms * weight[j]
    }
  }
  out
}

///|
/// RMSNorm 层（权重形状 `[dim]`，eps 可配置）。
pub struct RMSNorm {
  dim : Int32
  weight_tensor : @tensor.Tensor
  weight : FixedArray[Float]
  eps : Float
}

///|
/// 构造 RMSNorm 层。
pub fn RMSNorm::new(
  dim : Int32,
  weight : @tensor.Tensor,
  eps~ : Float = 1.0e-5,
) -> RMSNorm raise MambaError {
  check_positive("RMSNorm.dim", dim)
  if !(eps > 0.0) {
    raise InvalidConfig("RMSNorm.eps must be > 0")
  }
  let w = tensor_f32_checked(weight, [dim], "RMSNorm.weight")
  { dim, weight_tensor: weight, weight: w, eps, }
}

///|
/// RMSNorm 前向：输入 `[rows, dim]`。
pub fn RMSNorm::forward_rows(
  self : RMSNorm,
  x : FixedArray[Float],
  rows : Int32,
) -> FixedArray[Float] {
  rmsnorm_rows(x, rows, self.dim, self.weight, self.eps)
}

///|
/// RMSNorm 前向（张量接口，作用于最后一维）。
pub fn RMSNorm::forward(
  self : RMSNorm,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise MambaError {
  let sh = x.shape()
  if sh.length() < 1 || sh[sh.length() - 1] != self.dim {
    raise ShapeMismatch(
      "RMSNorm.forward: last dimension must equal " + self.dim.to_string(),
    )
  }
  let buf = tensor_f32_any(x, "RMSNorm.forward input")
  let rows = x.numel() / self.dim
  let out = self.forward_rows(buf, rows)
  let out_shape = Array::make(sh.length(), 0)
  for i = 0; i < sh.length(); i = i + 1 {
    out_shape[i] = sh[i]
  }
  make_tensor(out_shape, out)
}

///|
/// 线性层：`y = x @ weight^T + bias`。
/// 权重布局 `weight[out_dim, in_dim]`，使用 matrixlt/ml_kernels 的预打包 V128 GEMM 内核。
pub struct Linear {
  in_dim : Int32
  out_dim : Int32
  weight : @tensor.Tensor
  bias : @tensor.Tensor?
  packed : @gemm.PackedMatrixB
  bias_buf : FixedArray[Float]?
}

///|
/// 构造线性层并预打包权重（推理期只打包一次）。
pub fn Linear::new(
  weight : @tensor.Tensor,
  bias? : @tensor.Tensor,
) -> Linear raise MambaError {
  let sh = weight.shape()
  if sh.length() != 2 {
    raise ShapeMismatch(
      "Linear.weight: expected rank-2 [out_dim, in_dim], got " +
      @tensor.format_shape(sh),
    )
  }
  let out_dim = sh[0]
  let in_dim = sh[1]
  check_positive("Linear.in_dim", in_dim)
  check_positive("Linear.out_dim", out_dim)
  let wbuf = tensor_f32_checked(weight, [out_dim, in_dim], "Linear.weight")
  // pack_matrix_b_transposed_f32 将 [N, K] 权重转置打包为 (K, N) 的右矩阵
  let packed = @gemm.pack_matrix_b_transposed_f32(wbuf, 0, out_dim, in_dim)
  let bias_buf = match bias {
    Some(bt) => Some(tensor_f32_checked(bt, [out_dim], "Linear.bias"))
    None => None
  }
  let bias_tensor = match bias {
    Some(_) => bias
    None => None
  }
  { in_dim, out_dim, weight, bias: bias_tensor, packed, bias_buf, }
}

///|
/// 输入维度。
pub fn Linear::in_dim(self : Linear) -> Int32 {
  self.in_dim
}

///|
/// 输出维度。
pub fn Linear::out_dim(self : Linear) -> Int32 {
  self.out_dim
}

///|
/// 对 `[rows, in_dim]` 连续输入做矩阵乘 + 偏置，返回 `[rows, out_dim]`。
pub fn Linear::forward_rows(
  self : Linear,
  x : FixedArray[Float],
  rows : Int32,
) -> FixedArray[Float] {
  let out = FixedArray::make(rows * self.out_dim, (0.0 : Float))
  @gemm.matmul_2d_prepacked_simd_f32(x, 0, self.packed, out, 0, rows)
  match self.bias_buf {
    Some(b) =>
      for r = 0; r < rows; r = r + 1 {
        let base = r * self.out_dim
        for j = 0; j < self.out_dim; j = j + 1 {
          out[base + j] = out[base + j] + b[j]
        }
      }
    None => ()
  }
  out
}

///|
/// 张量接口：作用于最后一维，保留其余前导形状。
pub fn Linear::forward(
  self : Linear,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise MambaError {
  let sh = x.shape()
  if sh.length() < 1 || sh[sh.length() - 1] != self.in_dim {
    raise ShapeMismatch(
      "Linear.forward: last dimension must equal " + self.in_dim.to_string(),
    )
  }
  let buf = tensor_f32_any(x, "Linear.forward input")
  let rows = x.numel() / self.in_dim
  let out = self.forward_rows(buf, rows)
  let out_shape = Array::make(sh.length(), 0)
  for i = 0; i < sh.length(); i = i + 1 {
    out_shape[i] = sh[i]
  }
  out_shape[sh.length() - 1] = self.out_dim
  make_tensor(out_shape, out)
}
