///|
/// 用 golden_data.mbt 的权重构造 Mamba-1 模型。
fn build_golden_m1() -> Mamba1 raise MambaError {
  let cfg = Mamba1Config::new(
    8,
    d_state=4,
    d_inner=8,
    d_conv=4,
    dt_rank=2,
    dt_min=golden_dt_min,
    dt_max=golden_dt_max,
  )
  let in_proj = Linear::new(t2(26, 8, golden_m1_in_proj_w))
  let dt_proj = Linear::new(t2(8, 2, golden_m1_dt_proj_w))
  let conv = DepthwiseConv1d::new(
    8,
    4,
    t2(8, 4, golden_m1_conv_w),
    bias=t1(8, golden_m1_conv_b),
  )
  let out_proj = Linear::new(
    t2(8, 8, golden_m1_out_proj_w),
    bias=t1(8, golden_m1_out_proj_b),
  )
  Mamba1::new(
    cfg,
    in_proj,
    dt_proj,
    t1(8, golden_m1_dt_bias),
    conv,
    t2(8, 4, golden_m1_a_log),
    t1(8, golden_m1_D),
    out_proj,
  )
}

///|
test "mamba1 golden forward matches numpy reference" {
  let model = build_golden_m1()
  let cfg = model.config()
  assert_eq(cfg.d_inner, 8)
  assert_eq(cfg.dt_rank, 2)
  let x = t3(1, 8, 8, golden_m1_x)
  let state = Mamba1State::new(cfg, 1)
  let out = model.forward(x, state~)
  assert_eq(out.shape(), [1, 8, 8])
  let out_buf = out.contiguous().to_f32_buffer()
  assert_close(out_buf, golden_m1_y, 1.0e-3, "mamba1 golden output")
  assert_close(state.ssm, golden_m1_state, 1.0e-3, "mamba1 golden state")
  // A = -exp(a_log) 始终为负
  let a_vals = model.a_values()
  for i = 0; i < a_vals.length(); i = i + 1 {
    assert_true(a_vals[i] < 0.0)
  }
}

///|
test "mamba1 prefill + incremental step equals full sequence golden" {
  let model = build_golden_m1()
  let cfg = model.config()
  let state = Mamba1State::new(cfg, 1)
  // prefill 前 4 步
  let pre_x = t3(1, 4, 8, arr_slice(golden_m1_x, 0, 32))
  let pre_out = model.forward(pre_x, state~)
  let pre_buf = pre_out.contiguous().to_f32_buffer()
  for i = 0; i < 32; i = i + 1 {
    assert_true((pre_buf[i] - golden_m1_y[i]).abs() <= 1.0e-3)
  }
  // 单步解码剩余 4 步
  for t = 4; t < 8; t = t + 1 {
    let tok = FixedArray::make(8, (0.0 : Float))
    for j = 0; j < 8; j = j + 1 {
      tok[j] = golden_m1_x[t * 8 + j]
    }
    let y_t = model.step(tok, state)
    for j = 0; j < 8; j = j + 1 {
      assert_true((y_t[j] - golden_m1_y[t * 8 + j]).abs() <= 1.0e-3)
    }
  }
  assert_close(state.ssm, golden_m1_state, 1.0e-3, "mamba1 incremental state")
  // reset 后状态清零
  state.reset()
  for i = 0; i < state.ssm.length(); i = i + 1 {
    assert_eq(state.ssm[i], (0.0 : Float))
  }
}

///|
test "mamba1 batch=2 tensor forward and shape errors" {
  let model = build_golden_m1()
  let cfg = model.config()
  // 两个 batch 使用相同输入：输出应与 batch=1 一致
  let x1 = t3(1, 4, 8, arr_slice(golden_m1_x, 0, 32))
  let out1 = model.forward(x1)
  let b1 = out1.contiguous().to_f32_buffer()
  let b2_arr = Array::make(64, (0.0 : Float))
  for i = 0; i < 32; i = i + 1 {
    b2_arr[i] = golden_m1_x[i]
    b2_arr[32 + i] = golden_m1_x[i]
  }
  let x2 = t3(2, 4, 8, b2_arr)
  let out2 = model.forward(x2)
  assert_eq(out2.shape(), [2, 4, 8])
  let b2 = out2.contiguous().to_f32_buffer()
  for i = 0; i < 32; i = i + 1 {
    assert_true((b2[i] - b1[i]).abs() <= 1.0e-4)
    assert_true((b2[32 + i] - b1[i]).abs() <= 1.0e-4)
  }
  // 形状错误：d_model 不匹配
  let raised_shape = try {
    let bad = t3(1, 4, 7, Array::make(28, (0.0 : Float)))
    ignore(model.forward(bad))
    false
  } catch {
    ShapeMismatch(_) => true
    _ => false
  }
  assert_true(raised_shape)
  // 秩错误
  let raised_rank = try {
    ignore(model.forward(t2(1, 8, arr_slice(golden_m1_x, 0, 8))))
    false
  } catch {
    ShapeMismatch(_) => true
    _ => false
  }
  assert_true(raised_rank)
  // state 形状不匹配（用 d_inner 不同的 config 构造 state）
  let raised_state = try {
    let bad_cfg = Mamba1Config::new(
      8,
      d_state=4,
      d_inner=16,
      d_conv=4,
      dt_rank=2,
    )
    let bad_state = Mamba1State::new(bad_cfg, 1)
    ignore(model.forward(x1, state=bad_state))
    false
  } catch {
    ShapeMismatch(_) => true
    _ => false
  }
  assert_true(raised_state)
  // state batch 与输入 batch 不匹配
  let raised_batch = try {
    let st1 = Mamba1State::new(cfg, 1)
    ignore(model.forward(x2, state=st1))
    false
  } catch {
    ShapeMismatch(_) => true
    _ => false
  }
  assert_true(raised_batch)
  let raised_step = try {
    let st1 = Mamba1State::new(cfg, 1)
    ignore(model.step(FixedArray::make(7, (0.0 : Float)), st1))
    false
  } catch {
    ShapeMismatch(_) => true
    _ => false
  }
  assert_true(raised_step)
}
