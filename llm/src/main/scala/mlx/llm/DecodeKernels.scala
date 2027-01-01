package mlx.llm

import mlx.*
import mlx.Mlx.*

/** QWEN4'S DECODE STEP IN FEWER KERNELS: a decode step is ~5000 small kernels, their building and encoding the CPU's
 * time, not the GPU's. Each here is some of MLX's operations in one, computed in float32 and rounded once.
 *
 * A linear layer's four projections come as one product's output `r` [1, n, W] (qkv, z, a, b side by side): the
 * kernels read their parts from it in place, no slice copied. */
object DecodeKernels:
  private val prepKernel = Kernel("okm_delta_prep",
    Seq("r", "past", "w", "alog", "dtb", "consts", "len"), Seq("q", "k", "v", "g", "beta", "keep", "input"), """
    uint c = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    float s = 0;
    if (c < C) {
      float acc = 0;
      for (int j = 0; j < K; ++j) {
        int row = t + j;
        float x = row < K - 1 ? static_cast<float>(past[row * C + c])
                              : static_cast<float>(r[(row - (K - 1)) * W + c]);
        acc += static_cast<float>(w[c * K + j]) * x;
      }
      s = acc / (1.0f + exp(-acc));
    }
    threadgroup float sums[D / 32];
    float sq = simd_sum(s * s);
    if (thread_index_in_simdgroup == 0) sums[simdgroup_index_in_threadgroup] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float all = 0;
    for (int i = 0; i < D / 32; ++i) all += sums[i];
    if (c < 2 * KD) {
      float u = s * rsqrt(all + 1e-6f);
      if (c < KD) q[t * KD + c] = static_cast<T>(u * consts[0]);
      else k[t * KD + c - KD] = static_cast<T>(u);
    } else if (c < C) {
      v[t * (C - 2 * KD) + c - 2 * KD] = static_cast<T>(s);
    } else {
      uint h = c - C;
      if (h < HV) {
        float a = static_cast<float>(r[t * W + AOFF + h]) + static_cast<float>(dtb[h]);
        float sp = max(a, 0.0f) + log(1.0f + exp(-fabs(a)));
        g[t * HV + h] = static_cast<T>(exp(-exp(static_cast<float>(alog[h])) * sp));
        float b = static_cast<float>(r[t * W + AOFF + HV + h]);
        beta[t * HV + h] = static_cast<T>(1.0f / (1.0f + exp(-b)));
      }
    }
    if (c < C) {
      if (t == 0) {
        for (int j = 0; j < K - 1; ++j) {
          int row = len[0] + j;
          keep[j * C + c] = row < K - 1 ? static_cast<T>(past[row * C + c])
                                        : static_cast<T>(r[(row - (K - 1)) * W + c]);
          input[j * C + c] = static_cast<T>(past[j * C + c]);
        }
      }
      input[(t + K - 1) * C + c] = static_cast<T>(r[t * W + c]);
    }
  """)

  /** A LINEAR LAYER'S INPUTS TO THE DELTA RULE from r [1, n, W] (its first `c` channels qkv, then z, a at `aOff`, b
   * after a): the convolution over `past` [1, K-1, c] and qkv with `w` [c, K, 1], silu, the query's and key's L2
   * norms (per head of `kd / hk`; the query scaled by `scale`), g = exp(-exp(A_log)·softplus(a + dt_bias)) and
   * beta = sigmoid(b). Returns q, k [1, n, hk, dk], v [1, n, hv, dv], g, beta [1, n, hv], the window after [1, K-1, c]
   * and the whole input [1, K-1+n, c] (a pass recorded) — about twenty of MLX's operations in one.
   * n is an input, not a constant of the source: each new length of a prompt would compile the kernel again */
  def prep(r: Arr, past: Arr, w: Arr, aLog: Arr, dtBias: Arr, scale: Float, hk: Int, dk: Int, hv: Int, dv: Int,
      aOff: Int)(using Scope): Vector[Arr] =
    val n = r.dim(1); val wd = r.dim(2); val kd = hk * dk; val c = 2 * kd + hv * dv; val k = w.dim(1)
    require(dk == 128 && c % 128 == 0 && hv <= 128, "the prep kernel: heads of 128")
    val dt = r.dtype
    prepKernel(Seq(r, past, w, aLog, dtBias, HyperKernels.constant(scale), ints(Array(n), 1)),
      Seq(Seq(1, n, hk, dk), Seq(1, n, hk, dk), Seq(1, n, hv, dv), Seq(1, n, hv), Seq(1, n, hv), Seq(1, k - 1, c),
        Seq(1, k - 1 + n, c)), Seq.fill(7)(dt), (c + 128, n, 1), (128, 1, 1),
      Seq("T" -> dt, "C" -> c, "W" -> wd, "K" -> k, "D" -> 128, "KD" -> kd, "HV" -> hv, "AOFF" -> aOff))

  private val gatedKernel = Kernel("okm_delta_gated", Seq("y", "wt", "r", "consts"), Seq("out"), """
    uint i = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    float yv = static_cast<float>(y[t * VD + i]);
    threadgroup float sums[DV / 32];
    float sq = simd_sum(yv * yv);
    if (thread_index_in_simdgroup == 0) sums[simdgroup_index_in_threadgroup] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float all = 0;
    for (int j = 0; j < DV / 32; ++j) all += sums[j];
    float nrm = static_cast<float>(static_cast<T>(yv * rsqrt(all / DV + consts[0]) * static_cast<float>(wt[i % DV])));
    float z = static_cast<float>(r[t * W + ZOFF + i]);
    out[t * VD + i] = static_cast<T>(nrm / (1.0f + exp(-z)));
  """)
  /** the gated norm of the delta rule's output y [1, n, hv, dv]: rmsNorm(y, w) · sigmoid(z), z in r [1, n, W] at
   * `zOff`: [1, n, hv·dv] — seven operations in one */
  def gated(y: Arr, w: Arr, r: Arr, zOff: Int, eps: Float)(using Scope): Arr =
    val n = y.dim(1); val hv = y.dim(2); val dv = y.dim(3)
    gatedKernel(Seq(y, w, r, HyperKernels.constant(eps)), Seq(Seq(1, n, hv * dv)), Seq(y.dtype), (hv * dv, n, 1),
      (dv, 1, 1),
      Seq("T" -> y.dtype, "VD" -> hv * dv, "DV" -> dv, "W" -> r.dim(2), "ZOFF" -> zOff)).head

  private val combineKernel = Kernel("okm_moe_combine", Seq("y", "s0", "r", "shared"), Seq("out"), """
    uint i = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    float tot = 0;
    for (int j = 0; j < K; ++j) tot += static_cast<float>(s0[t * K + j]);
    float acc = 0;
    for (int j = 0; j < K; ++j)
      acc += static_cast<float>(y[(t * K + j) * H + i]) * (static_cast<float>(s0[t * K + j]) / tot);
    float g = static_cast<float>(r[t * W + ROFF]);
    out[t * H + i] = static_cast<T>(acc + static_cast<float>(shared[t * H + i]) / (1.0f + exp(-g)));
  """)
  /** the mixture's end: the experts' outputs y [1, n, k, H] weighted by their picks' gates s0 [1, n, k] normalised,
   * plus the shared expert's [1, n, H] gated by sigmoid of r [1, n, W] at `rOff` — seven operations in one */
  def combine(y: Arr, s0: Arr, r: Arr, rOff: Int, shared: Arr)(using Scope): Arr =
    val n = y.dim(1); val k = y.dim(2); val h = y.dim(3)
    combineKernel(Seq(y, s0, r, shared), Seq(Seq(1, n, h)), Seq(shared.dtype), (h, n, 1), (256, 1, 1),
      Seq("T" -> shared.dtype, "K" -> k, "H" -> h, "W" -> r.dim(2), "ROFF" -> rOff)).head

  private val routeKernel = Kernel("okm_moe_route", Seq("logits"), Seq("inds", "s0"), """
    uint e = thread_position_in_threadgroup.x;
    uint t = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup float red[E / 32];
    threadgroup uint redi[E / 32];
    threadgroup uint winner;
    float v = static_cast<float>(logits[t * E + e]);
    float m = simd_max(v);
    if (lane == 0) red[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = red[0];
    for (int i = 1; i < E / 32; ++i) m = max(m, red[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ex = exp(v - m);
    float s = simd_sum(ex);
    if (lane == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (int i = 0; i < E / 32; ++i) total += red[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // picked by the gate before it is rounded (ties of the rounded gates go to the larger one), kept rounded as MLX's
    float key = ex / total;
    bool taken = false;
    for (int j = 0; j < K; ++j) {
      float cand = taken ? -1.0f : key;
      float best = simd_max(cand);
      uint idx = simd_min(cand == best ? e : 0xffffffffu);
      if (lane == 0) { red[sg] = best; redi[sg] = idx; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (e == 0) {
        float bv = red[0]; uint bi = redi[0];
        for (int i = 1; i < E / 32; ++i)
          if (red[i] > bv || (red[i] == bv && redi[i] < bi)) { bv = red[i]; bi = redi[i]; }
        inds[t * K + j] = bi;
        s0[t * K + j] = static_cast<T>(bv);  // the winner's own gate, rounded
        winner = bi;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      taken = taken || e == winner;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  """)
  /** the router's logits [1, n, E] to the k experts picked [1, n, k] (uint32) and their gates [1, n, k]: softmax, the
   * k largest gates (by the gate before it is rounded), as softmax, argpartition and takeAlong: four operations in one */
  def route(logits: Arr, k: Int)(using Scope): (Arr, Arr) =
    val n = logits.dim(1); val e = logits.dim(2)
    require(e % 32 == 0 && e <= 1024, "the route kernel: experts a multiple of 32, at most 1024")
    val out = routeKernel(Seq(logits), Seq(Seq(1, n, k), Seq(1, n, k)), Seq(Dtype.UInt32, logits.dtype), (e, n, 1),
      (e, 1, 1), Seq("T" -> logits.dtype, "E" -> e, "K" -> k))
    (out(0), out(1))
