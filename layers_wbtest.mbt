///|
/// 构造 [n] 的 Float32 张量（测试辅助）。
fn t1(n : Int32, data : Array[Float]) -> @tensor.Tensor raise MambaError {
  @tensor.Tensor::from_f32_array([n], data) catch {
    _ => raise ShapeMismatch("t1 construction failed")
  }
}

///|
/// 构造 [m, n] 的 Float32 张量（测试辅助）。
fn t2(
  m : Int32,
  n : Int32,
  data : Array[Float],
) -> @tensor.Tensor raise MambaError {
  @tensor.Tensor::from_f32_array([m, n], data) catch {
    _ => raise ShapeMismatch("t2 construction failed")
  }
}

///|
/// 构造 [m, n] 形状但使用 Int32 数据的张量（用于 DTypeMismatch 测试）。
fn t2_i32(m : Int32, n : Int32) -> @tensor.Tensor raise MambaError {
  @tensor.Tensor::from_i32([m, n], FixedArray::make(m * n, 0)) catch {
    _ => raise ShapeMismatch("t2_i32 construction failed")
  }
}

///|
/// 构造 [a, b, c] 的 Float32 张量（测试辅助）。
fn t3(
  a : Int32,
  b : Int32,
  c : Int32,
  data : Array[Float],
) -> @tensor.Tensor raise MambaError {
  @tensor.Tensor::from_f32_array([a, b, c], data) catch {
    _ => raise ShapeMismatch("t3 construction failed")
  }
}

///|
/// 从 Array 拷贝为 FixedArray。
fn fa(a : Array[Float]) -> FixedArray[Float] {
  FixedArray::from_array(a)
}

///|
/// 拷贝 Array 的一段为新的 Array[Float]。
fn arr_slice(a : Array[Float], start : Int32, len : Int32) -> Array[Float] {
  let out = Array::make(len, (0.0 : Float))
  for i = 0; i < len; i = i + 1 {
    out[i] = a[start + i]
  }
  out
}

///|
/// 断言两个浮点数组逐元素在绝对误差 tol 内相等。
fn assert_close(
  actual : FixedArray[Float],
  expected : Array[Float],
  tol : Float,
  label : String,
) -> Unit raise {
  if actual.length() != expected.length() {
    panic()
  }
  for i = 0; i < actual.length(); i = i + 1 {
    let diff = (actual[i] - expected[i]).abs()
    if !(diff <= tol) {
      println(
        label +
        " mismatch at index " +
        i.to_string() +
        ": actual=" +
        actual[i].to_string() +
        ", expected=" +
        expected[i].to_string() +
        ", diff=" +
        diff.to_string(),
      )
      assert_true(false)
    }
  }
}

///|
/// 断言两个 FixedArray 逐元素在绝对误差 tol 内相等。
fn assert_close_fa(
  actual : FixedArray[Float],
  expected : FixedArray[Float],
  tol : Float,
  label : String,
) -> Unit raise {
  if actual.length() != expected.length() {
    panic()
  }
  for i = 0; i < actual.length(); i = i + 1 {
    let diff = (actual[i] - expected[i]).abs()
    if !(diff <= tol) {
      println(
        label +
        " mismatch at index " +
        i.to_string() +
        ": actual=" +
        actual[i].to_string() +
        ", expected=" +
        expected[i].to_string(),
      )
      assert_true(false)
    }
  }
}

///|
/// 断言张量所有元素有限（无 NaN/Inf）。
fn assert_all_finite(buf : FixedArray[Float], label : String) -> Unit raise {
  for i = 0; i < buf.length(); i = i + 1 {
    if !buf[i].is_finite() {
      println(label + " has non-finite value at index " + i.to_string())
      assert_true(false)
    }
  }
}

///|
/// 确定性伪随机权重数组，值域约 [-scale, scale]。
fn pseudo_random(n : Int32, seed : Int32, scale : Float) -> Array[Float] {
  let out = Array::make(n, (0.0 : Float))
  let mut state : Int32 = seed * 1103515245 + 12345
  for i = 0; i < n; i = i + 1 {
    state = (state * 1103515245 + 12345) % 2147483647
    if state < 0 {
      state = -state
    }
    let u : Float = Float::from_int(state % 2001 - 1000) / 1000.0
    out[i] = u * scale
  }
  out
}

///|
test "conv1d causal golden, state cache, prefill + incremental steps" {
  let conv = DepthwiseConv1d::new(
    2,
    4,
    t2(2, 4, golden_conv_w),
    bias=t1(2, golden_conv_b),
  )
  let x = fa(golden_conv_x) // [1, 5, 2]
  // 一次性前向
  let state = Conv1dState::new(1, 2, 4)
  let y = conv.forward(x, 1, 5, state)
  assert_close(y, golden_conv_y, 1.0e-5, "conv full")

  // 逐 token 增量前向
  let st_inc = Conv1dState::new(1, 2, 4)
  let y_inc = FixedArray::make(10, (0.0 : Float))
  for t = 0; t < 5; t = t + 1 {
    let xt = FixedArray::make(2, (0.0 : Float))
    xt[0] = x[t * 2]
    xt[1] = x[t * 2 + 1]
    let yt = conv.forward(xt, 1, 1, st_inc)
    y_inc[t * 2] = yt[0]
    y_inc[t * 2 + 1] = yt[1]
  }
  assert_close(y_inc, golden_conv_y, 1.0e-5, "conv incremental")

  // prefill 前 3 步 + 单步解码后 2 步
  let st_pre = Conv1dState::new(1, 2, 4)
  let x_pre = FixedArray::make(6, (0.0 : Float))
  for i = 0; i < 6; i = i + 1 {
    x_pre[i] = x[i]
  }
  let y_pre = conv.forward(x_pre, 1, 3, st_pre)
  for i = 0; i < 6; i = i + 1 {
    assert_true((y_pre[i] - golden_conv_y[i]).abs() <= 1.0e-5)
  }
  for t = 3; t < 5; t = t + 1 {
    let xt = FixedArray::make(2, (0.0 : Float))
    xt[0] = x[t * 2]
    xt[1] = x[t * 2 + 1]
    let yt = conv.forward(xt, 1, 1, st_pre)
    assert_true((yt[0] - golden_conv_y[t * 2]).abs() <= 1.0e-5)
    assert_true((yt[1] - golden_conv_y[t * 2 + 1]).abs() <= 1.0e-5)
  }

  // 卷积历史应为最近 kernel_size-1 = 3 个输入（按旧到新）
  for ch = 0; ch < 2; ch = ch + 1 {
    for j = 0; j < 3; j = j + 1 {
      let expected = x[(2 + j) * 2 + ch]
      assert_true((state.history[ch * 3 + j] - expected).abs() <= 1.0e-6)
    }
  }
  // reset 清零
  state.reset()
  for i = 0; i < state.history.length(); i = i + 1 {
    assert_eq(state.history[i], (0.0 : Float))
  }
}

///|
test "activations and dt discretization golden" {
  for i = 0; i < golden_dt_raw.length(); i = i + 1 {
    let got = discretize_dt(
      golden_dt_raw[i],
      golden_dt_bias[i],
      golden_dt_min,
      golden_dt_max,
    )
    assert_true((got - golden_dt_expected[i]).abs() <= 1.0e-5)
  }
  // 边界 clamp 行为
  assert_eq(
    discretize_dt(-100.0, 0.0, golden_dt_min, golden_dt_max),
    golden_dt_min,
  )
  assert_eq(
    discretize_dt(100.0, 0.0, golden_dt_min, golden_dt_max),
    golden_dt_max,
  )
  // softplus / silu 数值稳定
  assert_true((softplus_scalar(0.0) - 0.6931472).abs() <= 1.0e-5)
  assert_true(softplus_scalar(100.0) == 100.0)
  assert_true(softplus_scalar(-100.0).abs() < 1.0e-5)
  assert_true(silu_scalar(0.0) == 0.0)
  assert_true((sigmoid(0.0) - 0.5).abs() <= 1.0e-6)
  let sp_neg = softplus_scalar(-25.0)
  assert_true(sp_neg.is_finite())
}

///|
test "rmsnorm rows and Linear match hand computed values" {
  let x = fa([1.0, 2.0, 3.0, 4.0]) // [2, 2]
  let w = fa([1.0, 2.0])
  let eps : Float = 1.0e-5
  let out = rmsnorm_rows(x, 2, 2, w, eps)
  // row0: mean=2.5, inv=1/sqrt(2.5 + eps); y=[inv*1, 2*inv*2]
  let inv0 : Float = 1.0 / ((2.5 : Float) + eps).sqrt()
  assert_true((out[0] - 1.0 * inv0 * 1.0).abs() <= 1.0e-6)
  assert_true((out[1] - 2.0 * inv0 * 2.0).abs() <= 1.0e-6)
  let norm = RMSNorm::new(2, t1(2, [1.0, 2.0]), eps~)
  let out2 = norm.forward_rows(x, 2)
  assert_close_fa(out2, out, 1.0e-6, "RMSNorm forward_rows")
  // Linear [2,3] @ [3,2]^T + bias
  let lin = Linear::new(
    t2(2, 3, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    bias=t1(2, [0.5, -0.5]),
  )
  let inp = fa([1.0, 0.0, -1.0])
  let out3 = lin.forward_rows(inp, 1)
  assert_true((out3[0] - (1.0 - 3.0 + 0.5)).abs() <= 1.0e-5)
  assert_true((out3[1] - (4.0 - 6.0 - 0.5)).abs() <= 1.0e-5)
  // 张量接口保留前导形状
  let tin = t2(1, 3, [1.0, 0.0, -1.0])
  let tout = lin.forward(tin)
  assert_eq(tout.shape(), [1, 2])
}

///|
test "error handling: config, shapes, dtype, boundary" {
  let raised_cfg = try {
    ignore(Mamba1Config::new(0))
    false
  } catch {
    InvalidConfig(_) => true
    _ => false
  }
  assert_true(raised_cfg)
  let raised_range = try {
    ignore(Mamba1Config::new(8, dt_min=0.2, dt_max=0.1))
    false
  } catch {
    InvalidConfig(_) => true
    _ => false
  }
  assert_true(raised_range)
  let raised_groups = try {
    ignore(Mamba2Config::new(8, nheads=2, ngroups=3))
    false
  } catch {
    InvalidConfig(_) => true
    _ => false
  }
  assert_true(raised_groups)
  let raised_odd = try {
    ignore(
      Mamba3Config::new(8, d_state=3, nheads=2, headdim=4, complex_state=true),
    )
    false
  } catch {
    InvalidConfig(_) => true
    _ => false
  }
  assert_true(raised_odd)
  let raised_rank = try {
    ignore(Linear::new(t1(3, [1.0, 2.0, 3.0])))
    false
  } catch {
    ShapeMismatch(_) => true
    _ => false
  }
  assert_true(raised_rank)
  let raised_dtype = try {
    ignore(Linear::new(t2_i32(2, 2)))
    false
  } catch {
    DTypeMismatch(_) => true
    _ => false
  }
  assert_true(raised_dtype)
  let bad_conv_w = Array::make(6, (0.0 : Float))
  for i = 0; i < 6; i = i + 1 {
    bad_conv_w[i] = golden_conv_w[i]
  }
  let raised_conv = try {
    ignore(DepthwiseConv1d::new(2, 4, t2(2, 3, bad_conv_w)))
    false
  } catch {
    ShapeMismatch(_) => true
    _ => false
  }
  assert_true(raised_conv)
  let raised_eps = try {
    ignore(RMSNorm::new(2, t1(2, [1.0, 1.0]), eps=0.0))
    false
  } catch {
    InvalidConfig(_) => true
    _ => false
  }
  assert_true(raised_eps)
}
