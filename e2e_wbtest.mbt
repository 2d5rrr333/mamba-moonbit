///|
/// 构造 Mamba-1 随机权重模型（用于端到端形状/有限性测试）。
fn build_random_m1() -> Mamba1 raise MambaError {
  let cfg = Mamba1Config::new(
    8,
    d_state=4,
    d_inner=8,
    d_conv=4,
    dt_rank=2,
    dt_min=0.001,
    dt_max=0.1,
  )
  Mamba1::new(
    cfg,
    Linear::new(t2(26, 8, pseudo_random(26 * 8, 11, 0.2))),
    Linear::new(t2(8, 2, pseudo_random(8 * 2, 12, 0.2))),
    t1(8, pseudo_random(8, 13, 0.2)),
    DepthwiseConv1d::new(
      8,
      4,
      t2(8, 4, pseudo_random(8 * 4, 14, 0.3)),
      bias=t1(8, pseudo_random(8, 15, 0.1)),
    ),
    t2(8, 4, pseudo_random(8 * 4, 16, 0.5)),
    t1(8, pseudo_random(8, 17, 0.3)),
    Linear::new(
      t2(8, 8, pseudo_random(8 * 8, 18, 0.2)),
      bias=t1(8, pseudo_random(8, 19, 0.1)),
    ),
  )
}

///|
/// 构造 Mamba-2 随机权重模型。
fn build_random_m2() -> Mamba2 raise MambaError {
  let cfg = Mamba2Config::new(
    8,
    d_state=4,
    nheads=2,
    headdim=4,
    ngroups=1,
    d_conv=4,
    dt_min=0.001,
    dt_max=0.1,
  )
  // proj_dim = 2*8 + 2 + 2*1*4 = 26
  Mamba2::new(
    cfg,
    Linear::new(t2(26, 8, pseudo_random(26 * 8, 21, 0.2))),
    t1(2, pseudo_random(2, 22, 0.2)),
    DepthwiseConv1d::new(
      8,
      4,
      t2(8, 4, pseudo_random(8 * 4, 23, 0.3)),
      bias=t1(8, pseudo_random(8, 24, 0.1)),
    ),
    t1(2, pseudo_random(2, 25, 0.5)),
    t1(2, pseudo_random(2, 26, 0.3)),
    Linear::new(
      t2(8, 8, pseudo_random(8 * 8, 27, 0.2)),
      bias=t1(8, pseudo_random(8, 28, 0.1)),
    ),
  )
}

///|
/// 构造 Mamba-3 随机权重模型（SISO 或 MIMO，实数或复数状态）。
fn build_random_m3(
  complex_state : Bool,
  mimo_rank : Int32,
  seed : Int32,
) -> Mamba3 raise MambaError {
  let headdim = if mimo_rank == 1 { 4 } else { 2 }
  let cfg = Mamba3Config::new(
    8,
    d_state=4,
    nheads=2,
    headdim~,
    ngroups=1,
    d_conv=4,
    mimo_rank~,
    complex_state~,
    use_bcnorm=true,
    dt_min=0.001,
    dt_max=0.1,
  )
  let x_dim = cfg.x_dim
  let bc_dim = cfg.ngroups * cfg.mimo_rank * cfg.d_state
  let proj_dim = cfg.in_proj_dim
  let norm_w_b = pseudo_random(4, seed + 9, 0.1)
  let norm_w_c = pseudo_random(4, seed + 10, 0.1)
  for i = 0; i < 4; i = i + 1 {
    norm_w_b[i] = norm_w_b[i] + 1.0
    norm_w_c[i] = norm_w_c[i] + 1.0
  }
  Mamba3::new(
    cfg,
    Linear::new(t2(proj_dim, 8, pseudo_random(proj_dim * 8, seed + 1, 0.2))),
    t1(2, pseudo_random(2, seed + 2, 0.2)),
    t1(2, pseudo_random(2, seed + 3, 0.3)),
    t1(2, pseudo_random(2, seed + 4, 0.5)),
    DepthwiseConv1d::new(
      x_dim,
      4,
      t2(x_dim, 4, pseudo_random(x_dim * 4, seed + 5, 0.3)),
      bias=t1(x_dim, pseudo_random(x_dim, seed + 6, 0.1)),
    ),
    t1(2, pseudo_random(2, seed + 7, 0.5)),
    t2(cfg.ngroups * mimo_rank, 4, pseudo_random(bc_dim, seed + 8, 0.1)),
    t2(cfg.ngroups * mimo_rank, 4, pseudo_random(bc_dim, seed + 11, 0.1)),
    t1(4, norm_w_b),
    t1(4, norm_w_c),
    t1(2, pseudo_random(2, seed + 12, 0.3)),
    Linear::new(
      t2(8, x_dim, pseudo_random(8 * x_dim, seed + 13, 0.2)),
      bias=t1(8, pseudo_random(8, seed + 14, 0.1)),
    ),
  )
}

///|
test "end-to-end random weights: Mamba1 batch=2 seq=16 shape/finite/deterministic" {
  let model = build_random_m1()
  let cfg = model.config()
  let batch = 2
  let seq_len = 16
  let x_flat = fa(pseudo_random(batch * seq_len * 8, 101, 0.6))
  let st1 = Mamba1State::new(cfg, batch)
  let out1 = model.forward_raw(x_flat, batch, seq_len, st1)
  assert_eq(out1.length(), batch * seq_len * 8)
  assert_all_finite(out1, "mamba1 e2e")
  // 确定性：相同输入与零初始状态应产生相同输出
  let st2 = Mamba1State::new(cfg, batch)
  let out2 = model.forward_raw(x_flat, batch, seq_len, st2)
  assert_close_fa(out1, out2, (0.0 : Float), "mamba1 deterministic")
  // 张量接口 shape 检查
  let x_t = t3(batch, seq_len, 8, pseudo_random(batch * seq_len * 8, 101, 0.6))
  let out_t = model.forward(x_t)
  assert_eq(out_t.shape(), [batch, seq_len, 8])
  // 单步解码（batch=2）保持有限
  let step_out = model.step(fa(pseudo_random(batch * 8, 102, 0.6)), st1)
  assert_eq(step_out.length(), batch * 8)
  assert_all_finite(step_out, "mamba1 e2e step")
}

///|
test "end-to-end random weights: Mamba2 batch=2 seq=16 shape/finite/deterministic" {
  let model = build_random_m2()
  let cfg = model.config()
  let batch = 2
  let seq_len = 16
  let x_flat = fa(pseudo_random(batch * seq_len * 8, 201, 0.6))
  let st1 = Mamba2State::new(cfg, batch)
  let out1 = model.forward_raw(x_flat, batch, seq_len, st1)
  assert_eq(out1.length(), batch * seq_len * 8)
  assert_all_finite(out1, "mamba2 e2e")
  let st2 = Mamba2State::new(cfg, batch)
  let out2 = model.forward_raw(x_flat, batch, seq_len, st2)
  assert_close_fa(out1, out2, (0.0 : Float), "mamba2 deterministic")
  let x_t = t3(batch, seq_len, 8, pseudo_random(batch * seq_len * 8, 201, 0.6))
  let out_t = model.forward(x_t)
  assert_eq(out_t.shape(), [batch, seq_len, 8])
  let step_out = model.step(fa(pseudo_random(batch * 8, 202, 0.6)), st1)
  assert_eq(step_out.length(), batch * 8)
  assert_all_finite(step_out, "mamba2 e2e step")
}

///|
test "end-to-end random weights: Mamba3 real/complex/MIMO finite and shaped" {
  // 实数 SISO
  let m_real = build_random_m3(false, 1, 300)
  let cfg_real = m_real.config()
  let x256 = fa(pseudo_random(2 * 16 * 8, 301, 0.6))
  let st_real = Mamba3State::new(cfg_real, 2)
  let out_real = m_real.forward_raw(x256, 2, 16, st_real)
  assert_eq(out_real.length(), 2 * 16 * 8)
  assert_all_finite(out_real, "mamba3 real e2e")
  let out_real2 = m_real.forward_raw(
    fa(pseudo_random(2 * 16 * 8, 301, 0.6)),
    2,
    16,
    Mamba3State::new(cfg_real, 2),
  )
  assert_close_fa(
    out_real,
    out_real2,
    (0.0 : Float),
    "mamba3 real deterministic",
  )
  // 复数状态 SISO
  let m_cx = build_random_m3(true, 1, 400)
  let cfg_cx = m_cx.config()
  let st_cx = Mamba3State::new(cfg_cx, 2)
  let out_cx = m_cx.forward_raw(x256, 2, 16, st_cx)
  assert_eq(out_cx.length(), 2 * 16 * 8)
  assert_all_finite(out_cx, "mamba3 complex e2e")
  let step_cx = m_cx.step(fa(pseudo_random(16, 401, 0.6)), st_cx)
  assert_eq(step_cx.length(), 16)
  assert_all_finite(step_cx, "mamba3 complex e2e step")
  // 张量接口 shape 检查
  let x_t = t3(2, 16, 8, pseudo_random(2 * 16 * 8, 302, 0.6))
  let out_t = m_real.forward(x_t)
  assert_eq(out_t.shape(), [2, 16, 8])
  // MIMO（rank=2，batch=2，seq=8）
  let m_mimo = build_random_m3(false, 2, 500)
  let cfg_mimo = m_mimo.config()
  let x_mimo = fa(pseudo_random(2 * 8 * 8, 501, 0.6))
  let st_mimo = Mamba3State::new(cfg_mimo, 2)
  let out_mimo = m_mimo.forward_raw(x_mimo, 2, 8, st_mimo)
  assert_eq(out_mimo.length(), 2 * 8 * 8)
  assert_all_finite(out_mimo, "mamba3 MIMO e2e")
  let step_mimo = m_mimo.step(fa(pseudo_random(16, 502, 0.6)), st_mimo)
  assert_eq(step_mimo.length(), 16)
  assert_all_finite(step_mimo, "mamba3 MIMO e2e step")
}
