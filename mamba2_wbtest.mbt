///|
/// 用 golden_data.mbt 的权重构造 Mamba-2 模型。
fn build_golden_m2() -> Mamba2 raise MambaError {
  let cfg = Mamba2Config::new(
    8,
    d_state=4,
    nheads=2,
    headdim=4,
    ngroups=2,
    d_conv=4,
    dt_min=golden_dt_min,
    dt_max=golden_dt_max,
  )
  let in_proj = Linear::new(t2(34, 8, golden_m2_in_proj_w))
  let conv = DepthwiseConv1d::new(
    8,
    4,
    t2(8, 4, golden_m2_conv_w),
    bias=t1(8, golden_m2_conv_b),
  )
  let out_proj = Linear::new(
    t2(8, 8, golden_m2_out_proj_w),
    bias=t1(8, golden_m2_out_proj_b),
  )
  Mamba2::new(
    cfg,
    in_proj,
    t1(2, golden_m2_dt_bias),
    conv,
    t1(2, golden_m2_a_log),
    t1(2, golden_m2_D),
    out_proj,
  )
}

///|
test "mamba2 golden forward matches numpy reference" {
  let model = build_golden_m2()
  let cfg = model.config()
  assert_eq(cfg.d_inner, 8)
  assert_eq(cfg.ngroups, 2)
  let x = t3(1, 8, 8, golden_m2_x)
  let state = Mamba2State::new(cfg, 1)
  let out = model.forward(x, state~)
  assert_eq(out.shape(), [1, 8, 8])
  let out_buf = out.contiguous().to_f32_buffer()
  assert_close(out_buf, golden_m2_y, 1.0e-3, "mamba2 golden output")
  assert_close(state.ssm, golden_m2_state, 1.0e-3, "mamba2 golden state")
}

///|
test "mamba2 prefill + incremental step equals full sequence golden" {
  let model = build_golden_m2()
  let cfg = model.config()
  let state = Mamba2State::new(cfg, 1)
  let pre_x = t3(1, 4, 8, arr_slice(golden_m2_x, 0, 32))
  let pre_out = model.forward(pre_x, state~)
  let pre_buf = pre_out.contiguous().to_f32_buffer()
  for i = 0; i < 32; i = i + 1 {
    assert_true((pre_buf[i] - golden_m2_y[i]).abs() <= 1.0e-3)
  }
  for t = 4; t < 8; t = t + 1 {
    let tok = FixedArray::make(8, (0.0 : Float))
    for j = 0; j < 8; j = j + 1 {
      tok[j] = golden_m2_x[t * 8 + j]
    }
    let y_t = model.step(tok, state)
    for j = 0; j < 8; j = j + 1 {
      assert_true((y_t[j] - golden_m2_y[t * 8 + j]).abs() <= 1.0e-3)
    }
  }
  assert_close(state.ssm, golden_m2_state, 1.0e-3, "mamba2 incremental state")
}

///|
test "mamba2 SSD recurrent, chunked and parallel agree with golden" {
  let cfg = Mamba2Config::new(8, d_state=4, nheads=2, headdim=3, ngroups=1)
  let s_x = fa(golden_ssd_x)
  let s_dt = fa(golden_ssd_dt)
  let s_b = fa(golden_ssd_b)
  let s_c = fa(golden_ssd_c)
  let s_a = fa(golden_ssd_a)
  let s_d = fa(golden_ssd_d)
  let s_init = fa(golden_ssd_init)
  let rec = mamba2_ssd_forward_recurrent(
    cfg,
    s_x,
    s_dt,
    s_b,
    s_c,
    s_a,
    s_d,
    2,
    5,
    initial_state=s_init,
  )
  assert_close(rec.y(), golden_ssd_y, 1.0e-3, "SSD recurrent y golden")
  assert_close(
    rec.final_state(),
    golden_ssd_final,
    1.0e-3,
    "SSD recurrent state golden",
  )
  // chunk_size = 2 跨越多个 chunk（2 + 2 + 1）
  let ch2 = mamba2_ssd_forward_chunked(
    cfg,
    s_x,
    s_dt,
    s_b,
    s_c,
    s_a,
    s_d,
    2,
    5,
    chunk_size=2,
    initial_state=s_init,
  )
  assert_close(ch2.y(), golden_ssd_y, 1.0e-3, "SSD chunked(2) y golden")
  assert_close(
    ch2.final_state(),
    golden_ssd_final,
    1.0e-3,
    "SSD chunked(2) state golden",
  )
  assert_close_fa(ch2.y(), rec.y(), 1.0e-4, "SSD chunked(2) vs recurrent y")
  assert_close_fa(
    ch2.final_state(),
    rec.final_state(),
    1.0e-4,
    "SSD chunked(2) vs recurrent state",
  )
  // 不同 chunk 尺寸一致性
  for cs in [1, 3, 5, 9] {
    let ch = mamba2_ssd_forward_chunked(
      cfg,
      s_x,
      s_dt,
      s_b,
      s_c,
      s_a,
      s_d,
      2,
      5,
      chunk_size=cs,
      initial_state=s_init,
    )
    assert_close_fa(
      ch.y(),
      rec.y(),
      1.0e-4,
      "SSD chunked(" + cs.to_string() + ") vs recurrent y",
    )
    assert_close_fa(
      ch.final_state(),
      rec.final_state(),
      1.0e-4,
      "SSD chunked(" + cs.to_string() + ") vs recurrent state",
    )
  }
  // 整序列 parallel 形式
  let par = mamba2_ssd_forward_parallel(
    cfg,
    s_x,
    s_dt,
    s_b,
    s_c,
    s_a,
    s_d,
    2,
    5,
    initial_state=s_init,
  )
  assert_close_fa(par.y(), rec.y(), 1.0e-4, "SSD parallel vs recurrent y")
  assert_close_fa(
    par.final_state(),
    rec.final_state(),
    1.0e-4,
    "SSD parallel vs recurrent state",
  )
  // 无初始状态等价于零初始状态
  let zero_init = FixedArray::make(2 * 2 * 4 * 3, (0.0 : Float))
  let rec_none = mamba2_ssd_forward_recurrent(
    cfg, s_x, s_dt, s_b, s_c, s_a, s_d, 2, 5,
  )
  let rec_zero = mamba2_ssd_forward_recurrent(
    cfg,
    s_x,
    s_dt,
    s_b,
    s_c,
    s_a,
    s_d,
    2,
    5,
    initial_state=zero_init,
  )
  assert_close_fa(
    rec_none.y(),
    rec_zero.y(),
    (0.0 : Float),
    "SSD None vs zero init y",
  )
  assert_close_fa(
    rec_none.final_state(),
    rec_zero.final_state(),
    (0.0 : Float),
    "SSD None vs zero init state",
  )
  // seq_len = 0 边界
  let empty_ch = mamba2_ssd_forward_chunked(
    cfg,
    FixedArray::make(0, (0.0 : Float)),
    FixedArray::make(0, (0.0 : Float)),
    FixedArray::make(0, (0.0 : Float)),
    FixedArray::make(0, (0.0 : Float)),
    s_a,
    s_d,
    2,
    0,
    chunk_size=4,
    initial_state=s_init,
  )
  assert_eq(empty_ch.y().length(), 0)
  assert_close_fa(
    empty_ch.final_state(),
    s_init,
    (0.0 : Float),
    "SSD seq_len=0 state unchanged",
  )
}

///|
test "mamba2 SSD error handling and batch/groups behavior" {
  let cfg = Mamba2Config::new(8, d_state=4, nheads=2, headdim=3, ngroups=1)
  let s_x = fa(golden_ssd_x)
  let s_dt = fa(golden_ssd_dt)
  let s_b = fa(golden_ssd_b)
  let s_c = fa(golden_ssd_c)
  let s_a = fa(golden_ssd_a)
  let s_d = fa(golden_ssd_d)
  let raised_x = try {
    let bad = FixedArray::make(59, (0.0 : Float))
    ignore(
      mamba2_ssd_forward_recurrent(cfg, bad, s_dt, s_b, s_c, s_a, s_d, 2, 5),
    )
    false
  } catch {
    ShapeMismatch(_) => true
    _ => false
  }
  assert_true(raised_x)
  let raised_chunk = try {
    ignore(
      mamba2_ssd_forward_chunked(
        cfg,
        s_x,
        s_dt,
        s_b,
        s_c,
        s_a,
        s_d,
        2,
        5,
        chunk_size=0,
      ),
    )
    false
  } catch {
    InvalidConfig(_) => true
    _ => false
  }
  assert_true(raised_chunk)
  let raised_state = try {
    let bad_init = FixedArray::make(10, (0.0 : Float))
    ignore(
      mamba2_ssd_forward_recurrent(
        cfg,
        s_x,
        s_dt,
        s_b,
        s_c,
        s_a,
        s_d,
        2,
        5,
        initial_state=bad_init,
      ),
    )
    false
  } catch {
    ShapeMismatch(_) => true
    _ => false
  }
  assert_true(raised_state)
  // 模型形状错误
  let model = build_golden_m2()
  let raised_model = try {
    ignore(model.forward(t3(1, 4, 7, Array::make(28, (0.0 : Float)))))
    false
  } catch {
    ShapeMismatch(_) => true
    _ => false
  }
  assert_true(raised_model)
  let raised_step = try {
    let st = Mamba2State::new(model.config(), 2)
    ignore(model.step(FixedArray::make(8, (0.0 : Float)), st))
    false
  } catch {
    ShapeMismatch(_) => true
    _ => false
  }
  assert_true(raised_step)
}
