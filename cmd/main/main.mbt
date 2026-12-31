///|
/// 确定性伪随机权重（简单 LCG，固定种子，无额外依赖）。
fn rnd_array(n : Int32, seed : Int32, scale : Float) -> Array[Float] {
  let out = Array::make(n, (0.0 : Float))
  let mut state : Int32 = seed * 1103515245 + 12345
  let denom : Float = 1000.0
  for i = 0; i < n; i = i + 1 {
    state = (state * 1103515245 + 12345) % 2147483647
    if state < 0 {
      state = -state
    }
    out[i] = Float::from_int(state % 2001 - 1000) / denom * scale
  }
  out
}

///|
/// 构造一维张量。
fn t1(n : Int32, data : Array[Float]) -> @tensor.Tensor raise {
  @tensor.Tensor::from_f32_array([n], data) catch {
    _ => raise Failure("t1 construction failed")
  }
}

///|
/// 构造二维张量。
fn t2(m : Int32, n : Int32, data : Array[Float]) -> @tensor.Tensor raise {
  @tensor.Tensor::from_f32_array([m, n], data) catch {
    _ => raise Failure("t2 construction failed")
  }
}

///|
/// 构造三维张量。
fn t3(
  a : Int32,
  b : Int32,
  c : Int32,
  data : Array[Float],
) -> @tensor.Tensor raise {
  @tensor.Tensor::from_f32_array([a, b, c], data) catch {
    _ => raise Failure("t3 construction failed")
  }
}

///|
/// 打印前几个元素。
fn preview(buf : FixedArray[Float], n : Int32) -> String {
  let sb = StringBuilder()
  sb.write_string("[")
  let lim = if buf.length() < n { buf.length() } else { n }
  for i = 0; i < lim; i = i + 1 {
    if i > 0 {
      sb.write_string(", ")
    }
    sb.write_string(buf[i].to_string())
  }
  sb.write_string("]")
  sb.to_string()
}

///|
/// 所有元素求和作为校验和。
fn checksum(buf : FixedArray[Float]) -> Float {
  let mut sum : Float = 0.0
  for i = 0; i < buf.length(); i = i + 1 {
    sum = sum + buf[i]
  }
  sum
}

///|
/// 打印张量输出的形状、前 4 个元素和校验和。
fn print_tensor(label : String, t : @tensor.Tensor) -> Unit raise {
  let buf = t.contiguous().to_f32_buffer() catch {
      _ => raise Failure("failed to read output tensor")
    }
  println(
    label +
    ": shape=" +
    @tensor.format_shape(t.shape()) +
    " first4=" +
    preview(buf, 4) +
    " sum=" +
    checksum(buf).to_string(),
  )
}

///|
/// 打印平铺输出的前 4 个元素和校验和。
fn print_flat(label : String, buf : FixedArray[Float], rows : Int32) -> Unit {
  println(
    label +
    ": shape=[" +
    rows.to_string() +
    ", " +
    (buf.length() / rows).to_string() +
    "] first4=" +
    preview(buf, 4) +
    " sum=" +
    checksum(buf).to_string(),
  )
}

///|
/// 固定种子构造一个小尺寸 Mamba-1 模型（d_model=8, d_state=4, d_inner=8）。
fn build_mamba1() -> @lib.Mamba1 raise {
  let cfg = @lib.Mamba1Config::new(8, d_state=4, d_inner=8, d_conv=4, dt_rank=2)
  // proj_dim = 2*8 + 2 + 2*4 = 26
  let in_proj = @lib.Linear::new(t2(26, 8, rnd_array(26 * 8, 11, 0.2)))
  let dt_proj = @lib.Linear::new(t2(8, 2, rnd_array(8 * 2, 12, 0.2)))
  let conv = @lib.DepthwiseConv1d::new(
    8,
    4,
    t2(8, 4, rnd_array(8 * 4, 14, 0.3)),
    bias=t1(8, rnd_array(8, 15, 0.1)),
  )
  let out_proj = @lib.Linear::new(
    t2(8, 8, rnd_array(8 * 8, 18, 0.2)),
    bias=t1(8, rnd_array(8, 19, 0.1)),
  )
  @lib.Mamba1::new(
    cfg,
    in_proj,
    dt_proj,
    t1(8, rnd_array(8, 13, 0.2)),
    conv,
    t2(8, 4, rnd_array(8 * 4, 16, 0.5)),
    t1(8, rnd_array(8, 17, 0.3)),
    out_proj,
  )
}

///|
/// 固定种子构造一个小尺寸 Mamba-2 模型（nheads=2, headdim=4, ngroups=2）。
fn build_mamba2() -> @lib.Mamba2 raise {
  let cfg = @lib.Mamba2Config::new(
    8,
    d_state=4,
    nheads=2,
    headdim=4,
    ngroups=2,
    d_conv=4,
  )
  // proj_dim = 2*8 + 2 + 2*2*4 = 34
  let in_proj = @lib.Linear::new(t2(34, 8, rnd_array(34 * 8, 21, 0.2)))
  let conv = @lib.DepthwiseConv1d::new(
    8,
    4,
    t2(8, 4, rnd_array(8 * 4, 23, 0.3)),
    bias=t1(8, rnd_array(8, 24, 0.1)),
  )
  let out_proj = @lib.Linear::new(
    t2(8, 8, rnd_array(8 * 8, 27, 0.2)),
    bias=t1(8, rnd_array(8, 28, 0.1)),
  )
  @lib.Mamba2::new(
    cfg,
    in_proj,
    t1(2, rnd_array(2, 22, 0.2)),
    conv,
    t1(2, rnd_array(2, 25, 0.5)),
    t1(2, rnd_array(2, 26, 0.3)),
    out_proj,
  )
}

///|
/// 固定种子构造一个小尺寸 Mamba-3 模型（complex_state=true, BCNorm 开启）。
fn build_mamba3() -> @lib.Mamba3 raise {
  let cfg = @lib.Mamba3Config::new(
    8,
    d_state=4,
    nheads=2,
    headdim=4,
    ngroups=1,
    d_conv=4,
    mimo_rank=1,
    complex_state=true,
    use_bcnorm=true,
  )
  // proj_dim = 2*8 + 3*2 + 2*1*4 = 30
  let in_proj = @lib.Linear::new(t2(30, 8, rnd_array(30 * 8, 31, 0.2)))
  let conv = @lib.DepthwiseConv1d::new(
    8,
    4,
    t2(8, 4, rnd_array(8 * 4, 35, 0.3)),
    bias=t1(8, rnd_array(8, 36, 0.1)),
  )
  let out_proj = @lib.Linear::new(
    t2(8, 8, rnd_array(8 * 8, 43, 0.2)),
    bias=t1(8, rnd_array(8, 44, 0.1)),
  )
  let norm_b = rnd_array(4, 39, 0.1)
  let norm_c = rnd_array(4, 40, 0.1)
  for i = 0; i < 4; i = i + 1 {
    norm_b[i] = norm_b[i] + 1.0
    norm_c[i] = norm_c[i] + 1.0
  }
  @lib.Mamba3::new(
    cfg,
    in_proj,
    t1(2, rnd_array(2, 32, 0.2)),
    t1(2, rnd_array(2, 33, 0.3)),
    t1(2, rnd_array(2, 34, 0.5)),
    conv,
    t1(2, rnd_array(2, 37, 0.5)),
    t2(1, 4, rnd_array(4, 38, 0.1)),
    t2(1, 4, rnd_array(4, 41, 0.1)),
    t1(4, norm_b),
    t1(4, norm_c),
    t1(2, rnd_array(2, 42, 0.3)),
    out_proj,
  )
}

///|
/// 运行示例：Mamba-1 prefill + 2 次 step，Mamba-2 与 Mamba-3 各一次前向。
fn run_demo() -> Unit raise {
  let x = t3(1, 8, 8, rnd_array(1 * 8 * 8, 101, 0.6))
  // Mamba-1: forward + 2 incremental decode steps
  let m1 = build_mamba1()
  let state1 = @lib.Mamba1State::new(m1.config(), 1)
  let y1 = m1.forward(x, state=state1)
  print_tensor("Mamba-1 forward", y1)
  for s = 1; s < 3; s = s + 1 {
    let tok = FixedArray::from_array(rnd_array(8, 200 + s, 0.6))
    let ys = m1.step(tok, state1)
    print_flat("Mamba-1 step " + s.to_string(), ys, 1)
  }
  // Mamba-2: forward
  let m2 = build_mamba2()
  let y2 = m2.forward(x)
  print_tensor("Mamba-2 forward", y2)
  // Mamba-3: complex_state=true forward
  let m3 = build_mamba3()
  let y3 = m3.forward(x)
  print_tensor("Mamba-3 forward (complex)", y3)
}

///|
fn main {
  run_demo() catch {
    _ => println("example failed")
  }
}
