package mlx.llm

import mlx.*
import mlx.Mlx.*

/** QWEN4'S HYPER-CONNECTION'S ELEMENTWISE PARTS, each in one pass over the memory. As MLX's operations they are
 * four passes each, every one writing its 8 to 16 MB of a 512-token chunk: 1.3 and 1.7 ms against 0.3 and 0.2
 * (`hyperBench`). Computed in float32, rounded once at the end */
object HyperKernels:
  private val normKernel = Kernel("okm_hyper_norm", Seq("x", "w", "eps"), Seq("out"), """
    uint row = threadgroup_position_in_grid.y;
    uint lane = thread_position_in_threadgroup.x;
    const device T* in = x + row * D + lane * PER;
    const device float* wt = w + (row % HC) * D + lane * PER;
    float v[PER];
    float s = 0;
    for (int i = 0; i < PER; ++i) { v[i] = static_cast<float>(in[i]); s += v[i] * v[i]; }
    threadgroup float sums[32];
    sums[simdgroup_index_in_threadgroup] = simd_sum(s);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float all = 0;
    for (uint i = 0; i < simdgroups_per_threadgroup; ++i) all += sums[i];
    float r = rsqrt(all / D + eps[0]);
    device T* to = out + row * D + lane * PER;
    for (int i = 0; i < PER; ++i) to[i] = static_cast<T>(v[i] * r * wt[i]);
  """)
  /** x [1, n, hc·d] normed per stream, scaled by `w` [hc, d] (float32): [1, n, hc, d] */
  def norm(x: Arr, w: Arr, hc: Int, eps: Float)(using Scope): Arr =
    val n = x.dim(1); val d = x.dim(2) / hc
    normKernel(Seq(contiguous(x), w, floats(Array(eps), 1)), Seq(Seq(1, n, hc, d)), Seq(x.dtype), (256, n * hc, 1),
      (256, 1, 1), Seq("T" -> x.dtype, "D" -> d, "HC" -> hc, "PER" -> d / 256)).head

  private val mixKernel = Kernel("okm_hyper_mix", Seq("gate", "x"), Seq("out"), """
    uint i = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    float s = 0;
    for (int h = 0; h < HC; ++h) {
      uint at = (row * HC + h) * D + i;
      s += static_cast<float>(x[at]) / (1.0f + exp(-static_cast<float>(gate[at])));
    }
    out[row * D + i] = static_cast<T>(s / HC);
  """)
  /** the streams x [1, n, hc, d] weighted by sigmoid(gate) [1, n, hc·d], their mean: [1, n, d] */
  def mix(gate: Arr, x: Arr, hc: Int)(using Scope): Arr =
    val n = x.dim(1); val d = x.dim(3)
    mixKernel(Seq(contiguous(gate), contiguous(x)), Seq(Seq(1, n, d)), Seq(x.dtype), (d, n, 1), (256, 1, 1),
      Seq("T" -> x.dtype, "D" -> d, "HC" -> hc)).head
