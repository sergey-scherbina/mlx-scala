package mlx.llm

import mlx.*
import mlx.Mlx.*

/** QWEN4'S HYPER-CONNECTION'S ELEMENTWISE PARTS, each in one pass over the memory. As MLX's operations they are
 * four passes each, every one writing its 8 to 16 MB of a 512-token chunk: 1.3 and 1.7 ms against 0.3 and 0.2
 * (`hyperBench`). Computed in float32, rounded once at the end */
object HyperKernels:
  // THE KERNELS' INPUTS ARE MADE ROW-CONTIGUOUS BY MLX (okm_kernel_new asks it to): no `contiguous` of our own, an
  // array less each to build; and a scalar made once, not each call
  private val held = new Scope
  private val constants = java.util.concurrent.ConcurrentHashMap[Float, Arr]()
  /** a float32 [1] of `v`, made once */
  private[llm] def constant(v: Float): Arr = constants.computeIfAbsent(v, x => floats(Array(x), 1)(using held).eval())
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
    normKernel(Seq(x, w, constant(eps)), Seq(Seq(1, n, hc, d)), Seq(x.dtype), (256, n * hc, 1),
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
    mixKernel(Seq(gate, x), Seq(Seq(1, n, d)), Seq(x.dtype), (d, n, 1), (256, 1, 1),
      Seq("T" -> x.dtype, "D" -> d, "HC" -> hc)).head

  private val lowKernel = Kernel("okm_hyper_low", Seq("r"), Seq("act", "gate"), """
    uint i = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    float v = static_cast<float>(r[row * (L + HC) + i]) / HC;
    if (i < L) act[row * L + i] = static_cast<T>(v / (1.0f + exp(-v)));
    else gate[row * HC + (i - L)] = static_cast<T>(2.0f / (1.0f + exp(-v)));
  """)
  /** the low-rank projection and the injection in one product's output r [1, n, l + hc]: silu(r / hc) of its first l
   * [1, n, l], 2·sigmoid(r / hc) of its last hc [1, n, hc] — five of MLX's operations (and two scalars) in one */
  def low(r: Arr, l: Int, hc: Int)(using Scope): (Arr, Arr) =
    val n = r.dim(1)
    val out = lowKernel(Seq(r), Seq(Seq(1, n, l), Seq(1, n, hc)), Seq(r.dtype, r.dtype), (l + hc, n, 1),
      (math.min(256, l + hc), 1, 1), Seq("T" -> r.dtype, "L" -> l, "HC" -> hc))
    (out(0), out(1))

  private val backKernel = Kernel("okm_hyper_back", Seq("x", "branch", "gate"), Seq("out"), """
    uint i = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    float g = static_cast<float>(gate[row * HC + i / D]);
    float b = static_cast<float>(branch[row * D + i % D]);
    out[row * HC * D + i] = static_cast<T>(static_cast<float>(x[row * HC * D + i]) + b * g);
  """)
  /** the streams x [1, n, hc·d] plus the branch [1, n, d] weighted per stream by gate [1, n, hc] */
  def back(x: Arr, branch: Arr, gate: Arr, hc: Int)(using Scope): Arr =
    val n = x.dim(1); val d = branch.dim(2)
    backKernel(Seq(x, branch, gate), Seq(Seq(1, n, hc * d)), Seq(x.dtype),
      (hc * d, n, 1), (256, 1, 1), Seq("T" -> x.dtype, "D" -> d, "HC" -> hc)).head

  private val backNormKernel = Kernel("okm_hyper_back_norm", Seq("x", "branch", "gate", "w", "eps"),
    Seq("out", "normed"), """
    uint row = threadgroup_position_in_grid.y;
    uint lane = thread_position_in_threadgroup.x;
    uint t = row / HC;
    float g = static_cast<float>(gate[row]);
    const device T* in = x + row * D + lane * PER;
    const device T* br = branch + t * D + lane * PER;
    const device float* wt = w + (row % HC) * D + lane * PER;
    float v[PER];
    float s = 0;
    for (int i = 0; i < PER; ++i) {
      T sum = static_cast<T>(static_cast<float>(in[i]) + static_cast<float>(br[i]) * g);
      out[row * D + lane * PER + i] = sum;
      v[i] = static_cast<float>(sum);
      s += v[i] * v[i];
    }
    threadgroup float sums[32];
    sums[simdgroup_index_in_threadgroup] = simd_sum(s);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float all = 0;
    for (uint i = 0; i < simdgroups_per_threadgroup; ++i) all += sums[i];
    float r = rsqrt(all / D + eps[0]);
    device T* to = normed + row * D + lane * PER;
    for (int i = 0; i < PER; ++i) to[i] = static_cast<T>(v[i] * r * wt[i]);
  """)
  /** `back` and the next hyper-connection's `norm` in one pass: the streams x [1, n, hc·d] plus the branch [1, n, d]
   * weighted per stream by gate [1, n, hc], and those streams normed per stream by `w` [hc, d] ([1, n, hc, d]) — the
   * same numbers as the two kernels (the sum rounded, then normed) */
  def backNorm(x: Arr, branch: Arr, gate: Arr, w: Arr, hc: Int, eps: Float)(using Scope): (Arr, Arr) =
    val n = x.dim(1); val d = branch.dim(2)
    val out = backNormKernel(Seq(x, branch, gate, w, constant(eps)), Seq(Seq(1, n, hc * d), Seq(1, n, hc, d)),
      Seq(x.dtype, x.dtype), (256, n * hc, 1), (256, 1, 1), Seq("T" -> x.dtype, "D" -> d, "HC" -> hc, "PER" -> d / 256))
    (out(0), out(1))
