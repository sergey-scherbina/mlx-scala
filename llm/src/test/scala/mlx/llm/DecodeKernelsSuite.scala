package mlx.llm

import mlx.*
import mlx.Mlx.*

/** THE DECODE KERNELS, no model: bfloat16 in and out, against MLX's operations on the same inputs in float32 */
class DecodeKernelsSuite extends munit.FunSuite:
  Mlx.init()
  private val (hk, hv, dk, dv, kw) = (4, 8, 128, 128, 4)
  private val c = 2 * hk * dk + hv * dv

  private def f32(a: Arr)(using Scope) = astype(a, Dtype.Float32).toFloats
  /** each within 1% of the largest value plus bfloat16's rounding of its own */
  private def near(got: Arr, want: Arr, name: String)(using Scope) =
    assertEquals(got.shape.toSeq, want.shape.toSeq, name)
    val (g, w) = (f32(got), f32(want))
    val top = w.map(math.abs).max
    g.indices.foreach(i =>
      assert(math.abs(g(i) - w(i)) <= math.abs(w(i)) / 128 + top / 100 + 1e-6, s"$name $i: ${g(i)} ${w(i)}"))

  for n <- Seq(1, 3, 9, 130) do
    test(s"the delta rule's inputs and the gated norm of $n tokens are MLX's operations'"):
      given s: Scope = new Scope
      val rnd = new java.util.Random(n)
      def noise(size: Float, shape: Int*) =
        astype(floats(Array.fill(shape.product)(rnd.nextGaussian().toFloat * size), shape*), Dtype.BFloat16).eval()
      val zOff = c; val aOff = c + hv * dv
      val w = aOff + 2 * hv
      val r = noise(1f, 1, n, w)
      val past = noise(1f, 1, kw - 1, c)
      val conv = noise(0.5f, c, kw, 1)
      val aLog = noise(0.5f, hv)
      val dtBias = noise(0.5f, hv)
      val scale = (1 / math.sqrt(dk)).toFloat
      val Vector(q, k, v, g, beta, keep, input) = DecodeKernels.prep(r, past, conv, aLog, dtBias, scale, hk, dk, hv, dv,
        aOff): @unchecked
      // the same by MLX's operations in float32, as Qwen4's linear layer has them
      def part(a: Arr, from: Int, to: Int) = slice(a, Seq(0, 0, from), Seq(1, n, to))
      val rf = astype(r, Dtype.Float32)
      val in = concatenate(Seq(astype(past, Dtype.Float32), part(rf, 0, c)), 1)
      val cv = silu(conv1d(in, astype(conv, Dtype.Float32), groups = c))
      def l2(t: Arr) = multiply(t, rsqrt(add(sum(multiply(t, t), -1, keepdims = true), scalar(1e-6f))))
      near(q, multiply(l2(reshape(part(cv, 0, hk * dk), 1, n, hk, dk)), scalar(scale)), "q")
      near(k, l2(reshape(part(cv, hk * dk, 2 * hk * dk), 1, n, hk, dk)), "k")
      near(v, reshape(part(cv, 2 * hk * dk, c), 1, n, hv, dv), "v")
      val a = add(part(rf, aOff, aOff + hv), astype(dtBias, Dtype.Float32))
      val softplus = log(add(scalar(1f), exp(a)))
      near(g, exp(negative(multiply(exp(astype(aLog, Dtype.Float32)), softplus))), "g")
      near(beta, sigmoid(part(rf, aOff + hv, aOff + 2 * hv)), "beta")
      near(keep, slice(in, Seq(0, n, 0), Seq(1, n + kw - 1, c)), "keep")
      near(input, in, "input")
      // the gated norm
      val y = noise(2f, 1, n, hv, dv)
      val gw = noise(0.3f, dv)
      val z = reshape(part(rf, zOff, zOff + hv * dv), 1, n, hv, dv)
      val want = reshape(multiply(rmsNorm(astype(y, Dtype.Float32), astype(gw, Dtype.Float32), 1e-6f), sigmoid(z)), 1,
        n, hv * dv)
      near(DecodeKernels.gated(y, gw, r, zOff, 1e-6f), want, "gated")
      s.close()

  for n <- Seq(1, 3, 130) do
    test(s"the mixture's end of $n tokens is MLX's operations'"):
      given s: Scope = new Scope
      val rnd = new java.util.Random(11 + n)
      def noise(size: Float, shape: Int*) =
        astype(floats(Array.fill(shape.product)(rnd.nextGaussian().toFloat * size), shape*), Dtype.BFloat16).eval()
      val (k, h) = (8, 2048)
      val y = noise(1f, 1, n, k, h)
      val s0 = astype(sigmoid(noise(1f, 1, n, k)), Dtype.BFloat16).eval()
      val r = noise(2f, 1, n, 1030)
      val shared = noise(1f, 1, n, h)
      val got = DecodeKernels.combine(y, s0, r, 1029, shared)
      val sf = astype(s0, Dtype.Float32)
      val scores = divide(sf, sum(sf, -1, keepdims = true))
      val mixed = sum(multiply(astype(y, Dtype.Float32), expandDims(scores, -1)), -2)
      val gate = sigmoid(astype(slice(r, Seq(0, 0, 1029), Seq(1, n, 1030)), Dtype.Float32))
      near(got, add(mixed, multiply(gate, astype(shared, Dtype.Float32))), "combine")
      s.close()

  for n <- Seq(1, 3, 16) do
    test(s"the picks of $n tokens are MLX's softmax, argpartition and takeAlong's"):
      given s: Scope = new Scope
      val rnd = new java.util.Random(40 + n)
      val (e, k) = (256, 8)
      val logits = astype(floats(Array.fill(n * e)(rnd.nextGaussian().toFloat * 2), 1, n, e), Dtype.BFloat16).eval()
      val (inds, s0) = DecodeKernels.route(logits, k)
      assertEquals((inds.shape.toSeq, inds.dtype, s0.shape.toSeq), (Seq(1, n, k), Dtype.UInt32, Seq(1, n, k)))
      val gates = softmax(logits, -1)
      val want = slice(argpartition(gates, e - k, -1), Seq(0, 0, e - k), Seq(1, n, e))
      val (got, wanted) = (astype(inds, Dtype.Int32).toInts, astype(want, Dtype.Int32).toInts)
      val gs = f32(gates)
      val mine = f32(s0)
      for t <- 0 until n do
        // the same gates picked (equal gates, bf16's ties, may be other experts)
        def of(ix: Array[Int]) = ix.slice(t * k, t * k + k).map(i => gs(t * e + i)).sorted.toSeq
        assertEquals(of(got), of(wanted), s"token $t")
        assertEquals(got.slice(t * k, t * k + k).distinct.length, k, s"token $t: distinct")
        for j <- 0 until k do assertEquals(mine(t * k + j), gs(t * e + got(t * k + j)), s"token $t gate $j")
      s.close()
