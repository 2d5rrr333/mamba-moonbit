///|
/// 用 golden_data.mbt 的权重构造 Mamba-3（实数、BCNorm）模型。
fn build_golden_m3() -> Mamba3 raise MambaError {
  let cfg = Mamba3Config::new(
    8,
    d_state=4,
    nheads=2,
    headdim=4,
    ngroups=1,
    d_conv=4,
    mimo_rank=1,
    complex_state=false,
    use_bcnorm=true,
    dt_min=golden_dt_min,
    dt_max=golden_dt_max,
  )
  let in_proj = Linear::new(t2(30, 8, golden_m3_in_proj_w))
  let conv = DepthwiseConv1d::new(
    8,
    4,
    t2(8, 4, golden_m3_conv_w),
    bias=t1(8, golden_m3_conv_b),
  )
  let out_proj = Linear::new(
    t2(8, 8, golden_m3_out_proj_w),
    bias=t1(8, golden_m3_out_proj_b),
  )
  Mamba3::new(
    cfg,
    in_proj,
    t1(2, golden_m3_dt_bias),
    t1(2, golden_m3_lambda_bias),
    t1(2, golden_m3_rot_base),
    conv,
    t1(2, golden_m3_a_log),
    t2(1, 4, golden_m3_b_bias),
    t2(1, 4, golden_m3_c_bias),
    t1(4, golden_m3_b_norm_w),
    t1(4, golden_m3_c_norm_w),
    t1(2, golden_m3_D),
    out_proj,
  )
}

///|
/// 构造 Mamba-3 复数状态模型。
fn build_golden_m3cx() -> Mamba3 raise MambaError {
  let cfg = Mamba3Config::new(
    8,
    d_state=4,
    nheads=2,
    headdim=4,
    ngroups=1,
    d_conv=4,
    mimo_rank=1,
    complex_state=true,
    use_bcnorm=true,
    dt_min=golden_dt_min,
    dt_max=golden_dt_max,
  )
  let in_proj = Linear::new(t2(30, 8, golden_m3cx_in_proj_w))
  let conv = DepthwiseConv1d::new(
    8,
    4,
    t2(8, 4, golden_m3cx_conv_w),
    bias=t1(8, golden_m3cx_conv_b),
  )
  let out_proj = Linear::new(
    t2(8, 8, golden_m3cx_out_proj_w),
    bias=t1(8, golden_m3cx_out_proj_b),
  )
  Mamba3::new(
    cfg,
    in_proj,
    t1(2, golden_m3cx_dt_bias),
    t1(2, golden_m3cx_lambda_bias),
    t1(2, golden_m3cx_rot_base),
    conv,
    t1(2, golden_m3cx_a_log),
    t2(1, 4, golden_m3cx_b_bias),
    t2(1, 4, golden_m3cx_c_bias),
    t1(4, golden_m3cx_b_norm_w),
    t1(4, golden_m3cx_c_norm_w),
    t1(2, golden_m3cx_D),
    out_proj,
  )
}

///|
/// 构造 Mamba-3 MIMO（mimo_rank = 2）模型。
fn build_golden_m3mimo() -> Mamba3 raise MambaError {
  let cfg = Mamba3Config::new(
    8,
    d_state=4,
    nheads=2,
    headdim=2,
    ngroups=1,
    d_conv=4,
    mimo_rank=2,
    complex_state=false,
    use_bcnorm=true,
    dt_min=golden_dt_min,
    dt_max=golden_dt_max,
  )
  let in_proj = Linear::new(t2(38, 8, golden_m3mimo_in_proj_w))
  let conv = DepthwiseConv1d::new(
    8,
    4,
    t2(8, 4, golden_m3mimo_conv_w),
    bias=t1(8, golden_m3mimo_conv_b),
  )
  let out_proj = Linear::new(
    t2(8, 8, golden_m3mimo_out_proj_w),
    bias=t1(8, golden_m3mimo_out_proj_b),
  )
  Mamba3::new(
    cfg,
    in_proj,
    t1(2, golden_m3mimo_dt_bias),
    t1(2, golden_m3mimo_lambda_bias),
    t1(2, golden_m3mimo_rot_base),
    conv,
    t1(2, golden_m3mimo_a_log),
    t2(2, 4, golden_m3mimo_b_bias),
    t2(2, 4, golden_m3mimo_c_bias),
    t1(4, golden_m3mimo_b_norm_w),
    t1(4, golden_m3mimo_c_norm_w),
    t1(2, golden_m3mimo_D),
    out_proj,
  )
}

///|
test "mamba3 trapezoidal scan golden" {
  let x = fa(golden_m3scan_x)
  let dt = fa(golden_m3scan_dt)
  let lam = fa(golden_m3scan_lam)
  let b = fa(golden_m3scan_b)
  let c = fa(golden_m3scan_c)
  let init = fa(golden_m3scan_init)
  let out = mamba3_scan(
    x,
    dt,
    golden_m3scan_a,
    lam,
    b,
    c,
    golden_m3scan_d,
    6,
    2,
    4,
    initial_state=init,
  )
  assert_close(out.y(), golden_m3scan_y, 1.0e-3, "mamba3 scan y golden")
  assert_close(
    out.final_state(),
    golden_m3scan_final,
    1.0e-3,
    "mamba3 scan state golden",
  )
  assert_close(
    out.prev_b(),
    golden_m3scan_prev_b,
    1.0e-3,
    "mamba3 scan prev_b golden",
  )
  assert_close(
    out.prev_x(),
    golden_m3scan_prev_x,
    1.0e-3,
    "mamba3 scan prev_x golden",
  )
}

///|
test "mamba3 lambda=1 trapezoidal reduces to mamba2 exact golden" {
  let x = fa(golden_m3scan_x)
  let dt = fa(golden_m3scan_dt)
  let b = fa(golden_m3scan_b)
  let c = fa(golden_m3scan_c)
  let init = fa(golden_m3scan_init)
  let ones = FixedArray::make(6, (1.0 : Float))
  let m3 = mamba3_scan(
    x,
    dt,
    golden_equiv_a,
    ones,
    b,
    c,
    golden_equiv_d,
    6,
    2,
    4,
    initial_state=init,
  )
  assert_close(m3.y(), golden_equiv_y, 1.0e-3, "m3 lambda=1 y golden")
  assert_close(
    m3.final_state(),
    golden_equiv_state,
    1.0e-3,
    "m3 lambda=1 state golden",
  )
  // Mamba-2 recurrent 同一输入
  let cfg2 = Mamba2Config::new(8, d_state=4, nheads=1, headdim=2, ngroups=1)
  let a2 = fa([golden_equiv_a])
  let d2 = fa([golden_equiv_d])
  let m2 = mamba2_ssd_forward_recurrent(
    cfg2,
    x,
    dt,
    b,
    c,
    a2,
    d2,
    1,
    6,
    initial_state=init,
  )
  assert_close(m2.y(), golden_equiv_y, 1.0e-3, "m2 equiv y golden")
  assert_close(
    m2.final_state(),
    golden_equiv_state,
    1.0e-3,
    "m2 equiv state golden",
  )
  assert_close_fa(m3.y(), m2.y(), 1.0e-5, "m3 lambda=1 vs m2 y")
  assert_close_fa(
    m3.final_state(),
    m2.final_state(),
    1.0e-5,
    "m3 lambda=1 vs m2 state",
  )
  // lambda = 0 时只保留 beta * B_{t-1} x_{t-1} 梯形项，首步无输入项
  let zeros = FixedArray::make(6, (0.0 : Float))
  let m3_l0 = mamba3_scan(
    x, dt, golden_equiv_a, zeros, b, c, golden_equiv_d, 6, 2, 4,
  )
  for i = 0; i < m3_l0.y().length(); i = i + 1 {
    assert_true(m3_l0.y()[i].is_finite())
  }
}

///|
test "mamba3 rotation block and complex scan golden" {
  // 纯 2x2 旋转：90 度旋转
  let half_pi : Float = 1.5707963
  let (r90, i90) = mamba3_rotate_pair(1.0, 0.0, half_pi)
  assert_true(r90.abs() <= 1.0e-5)
  assert_true((i90 - 1.0).abs() <= 1.0e-5)
  // 旋转保持范数
  let (rr, ri) = mamba3_rotate_pair(3.0, -4.0, 0.7)
  assert_true((rr * rr + ri * ri - 25.0).abs() <= 1.0e-4)
  // theta = 0 为恒等
  let (r0, i0) = mamba3_rotate_pair(2.5, -1.5, 0.0)
  assert_true((r0 - 2.5).abs() <= 1.0e-6)
  assert_true((i0 + 1.5).abs() <= 1.0e-6)

  // 复数扫描 golden
  let x = fa(golden_m3rot_x)
  let dt = fa(golden_m3rot_dt)
  let lam = fa(golden_m3rot_lam)
  let b = fa(golden_m3rot_b)
  let c = fa(golden_m3rot_c)
  let init = fa(golden_m3rot_init)
  let theta = fa(golden_m3rot_theta) // [T=4, N/2=2]
  let cx = mamba3_scan(
    x,
    dt,
    golden_m3rot_a,
    lam,
    b,
    c,
    golden_m3rot_d,
    4,
    2,
    4,
    initial_state=init,
    theta~,
  )
  assert_close(cx.y(), golden_m3rot_y, 1.0e-3, "mamba3 complex scan y golden")
  assert_close(
    cx.final_state(),
    golden_m3rot_final,
    1.0e-3,
    "mamba3 complex scan state golden",
  )

  // theta 全 0 时复数更新退化为实数更新
  let zero_theta = FixedArray::make(8, (0.0 : Float))
  let real = mamba3_scan(
    x,
    dt,
    golden_m3rot_a,
    lam,
    b,
    c,
    golden_m3rot_d,
    4,
    2,
    4,
    initial_state=init,
  )
  let cx0 = mamba3_scan(
    x,
    dt,
    golden_m3rot_a,
    lam,
    b,
    c,
    golden_m3rot_d,
    4,
    2,
    4,
    initial_state=init,
    theta=zero_theta,
  )
  assert_close_fa(cx0.y(), real.y(), 1.0e-5, "complex theta=0 vs real y")
  assert_close_fa(
    cx0.final_state(),
    real.final_state(),
    1.0e-5,
    "complex theta=0 vs real state",
  )
  // 非零 theta 应产生与实数版本不同的输出
  let mut max_diff : Float = 0.0
  for i = 0; i < real.y().length(); i = i + 1 {
    let d = (cx.y()[i] - real.y()[i]).abs()
    if d > max_diff {
      max_diff = d
    }
  }
  assert_true(max_diff > 1.0e-3)
}

///|
test "mamba3 real/model golden and incremental decoding" {
  let model = build_golden_m3()
  let cfg = model.config()
  let x = t3(1, 8, 8, golden_m3_x)
  let state = Mamba3State::new(cfg, 1)
  let out = model.forward(x, state~)
  assert_eq(out.shape(), [1, 8, 8])
  let buf = out.contiguous().to_f32_buffer()
  assert_close(buf, golden_m3_y, 1.0e-3, "mamba3 model golden output")
  assert_close(state.ssm, golden_m3_state, 1.0e-3, "mamba3 model golden state")

  // prefill 4 + step 4
  let st2 = Mamba3State::new(cfg, 1)
  let pre = model.forward(t3(1, 4, 8, arr_slice(golden_m3_x, 0, 32)), state=st2)
  let pre_buf = pre.contiguous().to_f32_buffer()
  for i = 0; i < 32; i = i + 1 {
    assert_true((pre_buf[i] - golden_m3_y[i]).abs() <= 1.0e-3)
  }
  for t = 4; t < 8; t = t + 1 {
    let tok = FixedArray::make(8, (0.0 : Float))
    for j = 0; j < 8; j = j + 1 {
      tok[j] = golden_m3_x[t * 8 + j]
    }
    let y_t = model.step(tok, st2)
    for j = 0; j < 8; j = j + 1 {
      assert_true((y_t[j] - golden_m3_y[t * 8 + j]).abs() <= 1.0e-3)
    }
  }
  assert_close(st2.ssm, golden_m3_state, 1.0e-3, "mamba3 incremental state")
}

///|
test "mamba3 complex model golden and incremental decoding" {
  let model = build_golden_m3cx()
  let cfg = model.config()
  let state = Mamba3State::new(cfg, 1)
  let x = t3(1, 5, 8, golden_m3cx_x)
  let out = model.forward(x, state~)
  let buf = out.contiguous().to_f32_buffer()
  assert_close(buf, golden_m3cx_y, 2.0e-3, "mamba3 complex model golden output")
  assert_close(
    state.ssm,
    golden_m3cx_state,
    2.0e-3,
    "mamba3 complex model golden state",
  )
  // prefill 2 + step 3
  let st2 = Mamba3State::new(cfg, 1)
  let pre = model.forward(
    t3(1, 2, 8, arr_slice(golden_m3cx_x, 0, 16)),
    state=st2,
  )
  let pre_buf = pre.contiguous().to_f32_buffer()
  for i = 0; i < 16; i = i + 1 {
    assert_true((pre_buf[i] - golden_m3cx_y[i]).abs() <= 2.0e-3)
  }
  for t = 2; t < 5; t = t + 1 {
    let tok = FixedArray::make(8, (0.0 : Float))
    for j = 0; j < 8; j = j + 1 {
      tok[j] = golden_m3cx_x[t * 8 + j]
    }
    let y_t = model.step(tok, st2)
    for j = 0; j < 8; j = j + 1 {
      assert_true((y_t[j] - golden_m3cx_y[t * 8 + j]).abs() <= 2.0e-3)
    }
  }
  assert_close(
    st2.ssm,
    golden_m3cx_state,
    2.0e-3,
    "mamba3 complex incremental state",
  )
}

///|
test "mamba3 MIMO model golden" {
  let model = build_golden_m3mimo()
  let cfg = model.config()
  assert_eq(cfg.mimo_rank, 2)
  assert_eq(cfg.x_dim, 8)
  let x = t3(1, 4, 8, golden_m3mimo_x)
  let state = Mamba3State::new(cfg, 1)
  let out = model.forward(x, state~)
  assert_eq(out.shape(), [1, 4, 8])
  let buf = out.contiguous().to_f32_buffer()
  assert_close(buf, golden_m3mimo_y, 1.0e-3, "mamba3 MIMO output golden")
  assert_close(
    state.ssm,
    golden_m3mimo_state,
    1.0e-3,
    "mamba3 MIMO state golden",
  )
}

///|
test "mamba3 with lambda->1 matches mamba2 full model" {
  let m2 = build_golden_m2()
  let x = t3(1, 8, 8, golden_m2_x)
  let m2_state = Mamba2State::new(m2.config(), 1)
  let m2_out = m2.forward(x, state=m2_state)
  // 用 M2 权重拼装 M3 in_proj: x(8), z(8), dt(2), lambda(2), rot(2), B(8), C(8)
  let m3_in = Array::make(38 * 8, (0.0 : Float))
  for r = 0; r < 18; r = r + 1 {
    for j = 0; j < 8; j = j + 1 {
      m3_in[r * 8 + j] = golden_m2_in_proj_w[r * 8 + j]
    }
  }
  for r = 0; r < 8; r = r + 1 {
    for j = 0; j < 8; j = j + 1 {
      m3_in[(22 + r) * 8 + j] = golden_m2_in_proj_w[(18 + r) * 8 + j]
      m3_in[(30 + r) * 8 + j] = golden_m2_in_proj_w[(26 + r) * 8 + j]
    }
  }
  let cfg3 = Mamba3Config::new(
    8,
    d_state=4,
    nheads=2,
    headdim=4,
    ngroups=2,
    d_conv=4,
    mimo_rank=1,
    complex_state=false,
    use_bcnorm=false,
    dt_min=golden_dt_min,
    dt_max=golden_dt_max,
  )
  let lambda_bias = t1(2, [20.0, 20.0])
  let zeros2 = t1(2, [0.0, 0.0])
  let zeros_bc = t2(2, 4, Array::make(8, (0.0 : Float)))
  let ones_n = t1(4, [1.0, 1.0, 1.0, 1.0])
  let m3 = Mamba3::new(
    cfg3,
    Linear::new(t2(38, 8, m3_in)),
    t1(2, golden_m2_dt_bias),
    lambda_bias,
    zeros2,
    DepthwiseConv1d::new(
      8,
      4,
      t2(8, 4, golden_m2_conv_w),
      bias=t1(8, golden_m2_conv_b),
    ),
    t1(2, golden_m2_a_log),
    zeros_bc,
    zeros_bc,
    ones_n,
    ones_n,
    t1(2, golden_m2_D),
    Linear::new(
      t2(8, 8, golden_m2_out_proj_w),
      bias=t1(8, golden_m2_out_proj_b),
    ),
  )
  let m3_state = Mamba3State::new(cfg3, 1)
  let m3_out = m3.forward(x, state=m3_state)
  let m3_buf = m3_out.contiguous().to_f32_buffer()
  let m2_buf = m2_out.contiguous().to_f32_buffer()
  assert_close(
    m3_buf, golden_m2_y, 1.0e-3, "mamba3 lambda=1 full model vs m2 golden",
  )
  assert_close_fa(
    m3_buf, m2_buf, 1.0e-5, "mamba3 lambda=1 full model vs mamba2",
  )
  assert_close(
    m3_state.ssm,
    golden_m2_state,
    1.0e-3,
    "mamba3 lambda=1 state vs m2 golden",
  )
  assert_close_fa(
    m3_state.ssm,
    m2_state.ssm,
    1.0e-5,
    "mamba3 lambda=1 state vs mamba2",
  )
}

///|
test "mamba3 shape/boundary errors" {
  let model = build_golden_m3()
  let cfg = model.config()
  let raised_dim = try {
    ignore(model.forward(t3(1, 4, 7, Array::make(28, (0.0 : Float)))))
    false
  } catch {
    ShapeMismatch(_) => true
    _ => false
  }
  assert_true(raised_dim)
  let raised_state = try {
    let bad_cfg = Mamba3Config::new(
      8,
      d_state=4,
      nheads=2,
      headdim=2,
      ngroups=1,
      mimo_rank=1,
      complex_state=false,
      use_bcnorm=true,
    )
    let bad_state = Mamba3State::new(bad_cfg, 1)
    ignore(
      model.forward(t3(1, 4, 8, arr_slice(golden_m3_x, 0, 32)), state=bad_state),
    )
    false
  } catch {
    ShapeMismatch(_) => true
    _ => false
  }
  assert_true(raised_state)
  let raised_step = try {
    let st = Mamba3State::new(cfg, 2)
    ignore(model.step(FixedArray::make(8, (0.0 : Float)), st))
    false
  } catch {
    ShapeMismatch(_) => true
    _ => false
  }
  assert_true(raised_step)
  let raised_config = try {
    ignore(Mamba3Config::new(7, nheads=2, headdim=0))
    false
  } catch {
    InvalidConfig(_) => true
    _ => false
  }
  assert_true(raised_config)
  let raised_scan_x = try {
    ignore(
      mamba3_scan(
        FixedArray::make(5, (0.0 : Float)),
        FixedArray::make(6, (0.0 : Float)),
        (-0.5 : Float),
        FixedArray::make(6, (0.5 : Float)),
        FixedArray::make(24, (0.0 : Float)),
        FixedArray::make(24, (0.0 : Float)),
        (0.0 : Float),
        6,
        2,
        4,
      ),
    )
    false
  } catch {
    ShapeMismatch(_) => true
    _ => false
  }
  assert_true(raised_scan_x)
  let raised_scan_theta = try {
    ignore(
      mamba3_scan(
        fa(golden_m3scan_x),
        fa(golden_m3scan_dt),
        golden_m3scan_a,
        fa(golden_m3scan_lam),
        fa(golden_m3scan_b),
        fa(golden_m3scan_c),
        golden_m3scan_d,
        6,
        2,
        4,
        theta=FixedArray::make(5, (0.0 : Float)),
      ),
    )
    false
  } catch {
    ShapeMismatch(_) => true
    _ => false
  }
  assert_true(raised_scan_theta)
  let raised_odd_theta = try {
    ignore(
      mamba3_scan(
        FixedArray::make(2, (0.0 : Float)),
        FixedArray::make(2, (0.0 : Float)),
        (-0.5 : Float),
        FixedArray::make(2, (0.5 : Float)),
        FixedArray::make(6, (0.0 : Float)),
        FixedArray::make(6, (0.0 : Float)),
        (0.0 : Float),
        2,
        1,
        3,
        theta=FixedArray::make(2, (0.0 : Float)),
      ),
    )
    false
  } catch {
    InvalidConfig(_) => true
    _ => false
  }
  assert_true(raised_odd_theta)
}

///|
/// 构造复数状态、无 BCNorm、lambda_bias=0 的 Mamba-3 回归模型。
fn build_golden_m3rotfull() -> Mamba3 raise MambaError {
  let cfg = Mamba3Config::new(
    8,
    d_state=4,
    nheads=2,
    headdim=4,
    ngroups=1,
    d_conv=4,
    mimo_rank=1,
    complex_state=true,
    use_bcnorm=false,
    dt_min=golden_dt_min,
    dt_max=golden_dt_max,
  )
  let in_proj = Linear::new(t2(30, 8, golden_m3rotfull_in_proj_w))
  let conv = DepthwiseConv1d::new(
    8,
    4,
    t2(8, 4, golden_m3rotfull_conv_w),
    bias=t1(8, golden_m3rotfull_conv_b),
  )
  let out_proj = Linear::new(
    t2(8, 8, golden_m3rotfull_out_proj_w),
    bias=t1(8, golden_m3rotfull_out_proj_b),
  )
  Mamba3::new(
    cfg,
    in_proj,
    t1(2, golden_m3rotfull_dt_bias),
    t1(2, golden_m3rotfull_lambda_bias),
    t1(2, golden_m3rotfull_rot_base),
    conv,
    t1(2, golden_m3rotfull_a_log),
    t2(1, 4, golden_m3rotfull_b_bias),
    t2(1, 4, golden_m3rotfull_c_bias),
    t1(4, golden_m3rotfull_b_norm_w),
    t1(4, golden_m3rotfull_c_norm_w),
    t1(2, golden_m3rotfull_D),
    out_proj,
  )
}

///|
test "mamba3 complex beta term is rotated (low-level scan regression)" {
  // 两步序列：t=0 取 lambda=0 使 gamma_0=0，初始状态为 0 => h_0=0，
  // 但 prev_b=b_0 与 prev_x=x_0 非零；t=1 令 x_1=0 使 gamma 项为 0，
  // 只剩 beta_1 * R(theta_1) * (B_0 x_0)。若 beta 项漏掉旋转会明显偏离。
  let x = fa([2.0, 0.0]) // [T=2, channels=1]
  let dt = fa([0.5, 0.4])
  let lam = fa([0.0, 0.5])
  let b = fa([3.0, -1.0, 0.7, 0.2]) // [T=2, N=2]
  let c = fa([1.0, 0.0, 1.0, 1.0]) // [T=2, N=2]
  let theta = fa([0.0, 0.7]) // [T=2, N/2=1]
  let out = mamba3_scan(
    x,
    dt,
    (-0.7 : Float),
    lam,
    b,
    c,
    (0.0 : Float),
    2,
    1,
    2,
    theta~,
  )
  let alpha1 = @math.expf((0.4 : Float) * (-0.7 : Float))
  let beta1 : Float = (1.0 - 0.5) * 0.4 * alpha1
  // v = B_0 * x_0 = (3*2, -1*2) = (6, -2)
  let (rv, ri) = mamba3_rotate_pair(6.0, -2.0, 0.7)
  let expected_h0 = beta1 * rv
  let expected_h1 = beta1 * ri
  let expected_y1 = expected_h0 + expected_h1
  // t=0 输出应为 0（h_0=0 且 d=0）
  assert_true(out.y()[0].abs() <= 1.0e-6)
  assert_true((out.y()[1] - expected_y1).abs() <= 1.0e-4)
  assert_true((out.final_state()[0] - expected_h0).abs() <= 1.0e-4)
  assert_true((out.final_state()[1] - expected_h1).abs() <= 1.0e-4)
  // 若错误地未旋转 beta 项，第二项会是 beta1*(-2)，与本结果差异显著
  let unrotated_y = beta1 * (6.0 + -2.0)
  assert_true((expected_y1 - unrotated_y).abs() > 1.0e-2)
  // theta=0 时退化为未旋转结果
  let zero_theta = fa([0.0, 0.0])
  let out0 = mamba3_scan(
    x,
    dt,
    (-0.7 : Float),
    lam,
    b,
    c,
    (0.0 : Float),
    2,
    1,
    2,
    theta=zero_theta,
  )
  assert_true((out0.final_state()[0] - beta1 * 6.0).abs() <= 1.0e-5)
  assert_true((out0.final_state()[1] - beta1 * -2.0).abs() <= 1.0e-5)
}

///|
test "mamba3 complex model golden with beta rotation regression" {
  let model = build_golden_m3rotfull()
  let cfg = model.config()
  assert_true(cfg.complex_state)
  assert_false(cfg.use_bcnorm)
  let x = t3(1, 5, 8, golden_m3rotfull_x)
  let state = Mamba3State::new(cfg, 1)
  let out = model.forward(x, state~)
  let buf = out.contiguous().to_f32_buffer()
  assert_close(buf, golden_m3rotfull_y, 1.0e-3, "mamba3 rotfull golden output")
  assert_close(
    state.ssm,
    golden_m3rotfull_state,
    1.0e-3,
    "mamba3 rotfull golden state",
  )
  // prefill 2 + step 3 应与整段前向及 golden 一致（覆盖 prev_b/prev_x 跨步传递）
  let st2 = Mamba3State::new(cfg, 1)
  let pre = model.forward(
    t3(1, 2, 8, arr_slice(golden_m3rotfull_x, 0, 16)),
    state=st2,
  )
  let pre_buf = pre.contiguous().to_f32_buffer()
  for i = 0; i < 16; i = i + 1 {
    assert_true((pre_buf[i] - golden_m3rotfull_y[i]).abs() <= 1.0e-3)
  }
  for t = 2; t < 5; t = t + 1 {
    let tok = FixedArray::make(8, (0.0 : Float))
    for j = 0; j < 8; j = j + 1 {
      tok[j] = golden_m3rotfull_x[t * 8 + j]
    }
    let y_t = model.step(tok, st2)
    for j = 0; j < 8; j = j + 1 {
      assert_true((y_t[j] - golden_m3rotfull_y[t * 8 + j]).abs() <= 1.0e-3)
    }
  }
  assert_close(
    st2.ssm,
    golden_m3rotfull_state,
    1.0e-3,
    "mamba3 rotfull incremental state",
  )
}
