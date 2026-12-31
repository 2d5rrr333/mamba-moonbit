// Learn more about moon.mod configuration:
// https://docs.moonbitlang.com/en/latest/toolchain/moon/module.html
//
// To add a dependency, run this command in your terminal:
//   moon add moonbitlang/x
//
// Or manually declare it in `import`, for example:
// import {
//   "moonbitlang/x@0.4.6",
// }

name = "2d5rrr333/mamba-moonbit"

version = "0.1.0"

readme = "README.md"

repository = "https://github.com/2d5rrr333/mamba-moonbit"

license = "Apache-2.0"

keywords = [ "mamba", "state-space-model", "ssm", "inference", "moonbit" ]

preferred_target = "wasm"

description = "Pure MoonBit float32 inference library for Mamba-1, Mamba-2 (SSD) and Mamba-3 with complex/MIMO states."

import {
  "matrixlt/tensor@0.2.0",
  "matrixlt/ml_kernels@0.2.0",
}
