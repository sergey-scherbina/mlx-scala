package mlx.llm

import mlx.*
import mlx.Mlx.*

/** A PROMPT'S PASS through the joined kernels against MLX's operations, no model: a linear layer's own part (after its
 * projection) and the mixture's end at Qwen4's sizes, by turns; and what a length never seen costs Qsa's kernel */
@main def promptKernelsBench(rounds: Int): Unit =
  Mlx.init()
  val (hk, hv, dk, dv, kw, h, k) = (16, 64, 128, 128, 4, 2048, 8)
  val c = 2 * hk * dk + hv * dv
  val aOff = c + hv * dv
  given own: Scope = new Scope
  val rnd = new java.util.Random(1)
  def noise(size: Float, shape: Int*): Arr =
    val some = Array.fill(4096)(rnd.nextGaussian().toFloat * size)
    astype(floats(Array.tabulate(shape.product)(i => some((i * 31) & 4095)), shape*), Dtype.BFloat16).eval()
  val (conv, aLog, dtBias, gw) = (noise(0.5f, c, kw, 1), noise(0.5f, hv), noise(0.5f, hv), noise(0.3f, dv))
  val past = noise(1f, 1, kw - 1, c)
  val scale = (1 / math.sqrt(dk)).toFloat
  def median(v: Seq[Double]) = v.sorted.apply(v.length / 2)
  def ms(f: Scope ?=> Seq[Arr]): Double =
    val s = new Scope
    val t = System.nanoTime()
    val out = f(using s)
    out.foreach(_.evalAsync())
    out.foreach(_.eval())
    val d = (System.nanoTime() - t) / 1e6
    s.close(); d
  for n <- Seq(26, 110, 200, 512) do
    val r = noise(1f, 1, n, aOff + 2 * hv)
    val y = noise(2f, 1, n, hv, dv)
    val (ye, s0, sh, sr) = (noise(1f, 1, n, k, h), noise(1f, 1, n, k), noise(1f, 1, n, h), noise(1f, 1, n, 1))
    def part(a: Arr, from: Int, to: Int)(using Scope) = slice(a, Seq(0, 0, from), Seq(1, n, to))
    def fused(using Scope): Seq[Arr] =
      DecodeKernels.prep(r, past, conv, aLog, dtBias, scale, hk, dk, hv, dv, aOff).take(6) :+
        DecodeKernels.gated(y, gw, r, c, 1e-6f)
    def ops(using Scope): Seq[Arr] =
      val in = concatenate(Seq(past, part(r, 0, c)), 1)
      val cv = silu(conv1d(in, conv, groups = c))
      def l2(t: Arr) = multiply(t, rsqrt(add(sum(multiply(t, t), -1, keepdims = true), astype(scalar(1e-6f), t.dtype))))
      val q = multiply(l2(reshape(part(cv, 0, hk * dk), 1, n, hk, dk)), astype(scalar(scale), r.dtype))
      val key = l2(reshape(part(cv, hk * dk, 2 * hk * dk), 1, n, hk, dk))
      val v = contiguous(reshape(part(cv, 2 * hk * dk, c), 1, n, hv, dv))
      val g = exp(negative(multiply(exp(aLog), log(add(scalar(1f), exp(add(part(r, aOff, aOff + hv), dtBias)))))))
      val z = reshape(part(r, c, aOff), 1, n, hv, dv)
      val gated = astype(multiply(astype(rmsNorm(y, gw, 1e-6f), Dtype.Float32), sigmoid(astype(z, Dtype.Float32))), r.dtype)
      Seq(q, key, v, g, sigmoid(part(r, aOff + hv, aOff + 2 * hv)),
        contiguous(slice(in, Seq(0, n, 0), Seq(1, n + kw - 1, c))), reshape(gated, 1, n, hv * dv))
    def end(using Scope): Seq[Arr] = Seq(DecodeKernels.combine(ye, s0, sr, 0, sh))
    def endOps(using Scope): Seq[Arr] =
      val w = divide(s0, sum(s0, -1, keepdims = true))
      Seq(add(sum(multiply(ye, expandDims(w, -1)), -2), multiply(sigmoid(sr), sh)))
    for f <- 1 to 3 do { ms(fused); ms(ops); ms(end); ms(endOps) }
    val got = Seq.fill(rounds)((ms(ops), ms(fused), ms(endOps), ms(end)))
    println(f"$n%3d tokens: a linear layer's part ${median(got.map(_._1))}%.2f -> ${median(got.map(_._2))}%.2f ms, " +
      f"the mixture's end ${median(got.map(_._3))}%.2f -> ${median(got.map(_._4))}%.2f ms")
  // a length never seen: the first call against the next ones of the same length
  val (d, heads, kv, len, block, topk) = (128, 16, 4, 4096, 16, 128)
  val (ks, vs) = (noise(1f, 1, kv, len, d), noise(1f, 1, kv, len, d))
  val first = for n <- Seq(37, 61, 83, 109, 131) yield
    val qs = noise(1f, 1, heads, n, d)
    val blocks = ints(Array.tabulate(n * topk)(i => i % topk), 1, n, topk).eval()
    val ends = ints(Array.fill(n)(len), 1, n).eval()
    def call = ms(Seq(Qsa.attention(qs, ks, vs, blocks, ends, 0.1f, block, headsPerGroup = 2)))
    (call, median(Seq.fill(7)(call)))
  println("Qsa, a new length: " + first.map((a, b) => f"$a%.1f then $b%.1f").mkString("; ") + " ms")
