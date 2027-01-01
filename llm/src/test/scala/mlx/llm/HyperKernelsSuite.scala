package mlx.llm

import mlx.*
import mlx.Mlx.*

/** THE FUSED HYPER-CONNECTION KERNELS, no model: bfloat16 in and out, against the same computed in float32 */
class HyperKernelsSuite extends munit.FunSuite:
  Mlx.init()
  private val (hc, d) = (4, 2048)

  for n <- Seq(1, 3, 130) do
    test(s"the norm and the mix of $n tokens are float32's, rounded once"):
      given s: Scope = new Scope
      val rnd = new java.util.Random(n)
      def noise(size: Float, shape: Int*) =
        floats(Array.fill(shape.product)(rnd.nextGaussian().toFloat * size), shape*)
      // streams of very different sizes, as they are after many layers
      val x = astype(multiply(noise(1f, 1, n, hc * d), scalar(30f)), Dtype.BFloat16).eval()
      val w = add(noise(0.2f, hc, d), scalar(1f)).eval()
      val gate = astype(noise(4f, 1, n, hc * d), Dtype.BFloat16).eval()
      val (xs, ws, gs) = (astype(x, Dtype.Float32).toFloats, w.toFloats, astype(gate, Dtype.Float32).toFloats)
      val normed = Array.ofDim[Double](xs.length)
      for r <- 0 until n * hc do
        val mean = (0 until d).map(i => xs(r * d + i).toDouble * xs(r * d + i)).sum / d
        for i <- 0 until d do normed(r * d + i) = xs(r * d + i) / math.sqrt(mean + 1e-6) * ws(r % hc * d + i)
      val got = HyperKernels.norm(x, w, hc, 1e-6f)
      assertEquals((got.shape.toSeq, got.dtype), (Seq(1, n, hc, d), Dtype.BFloat16))
      def near(a: Array[Float], want: Array[Double], name: String) =
        assertEquals(a.length, want.length)
        // bfloat16 rounded to the nearest: at most 2^-8 of the value (cut off, it would be twice that)
        a.indices.foreach(i =>
          assert(math.abs(a(i) - want(i)) <= math.abs(want(i)) / 255 + 1e-5, s"$name $i: ${a(i)} ${want(i)}"))
      near(astype(got, Dtype.Float32).toFloats, normed, "norm")
      val kept = astype(got, Dtype.Float32).toFloats
      val mean = Array.tabulate(n * d) { j =>
        val (t, i) = (j / d, j % d)
        (0 until hc).map(h => kept((t * hc + h) * d + i) / (1 + math.exp(-gs((t * hc + h) * d + i)))).sum / hc }
      near(astype(HyperKernels.mix(gate, got, hc), Dtype.Float32).toFloats, mean, "mix")
      s.close()

  for n <- Seq(1, 5) do
    test(s"the low-rank rest and the branch back of $n tokens are float32's, rounded once"):
      given s: Scope = new Scope
      val rnd = new java.util.Random(7 + n)
      def noise(size: Float, shape: Int*) =
        astype(floats(Array.fill(shape.product)(rnd.nextGaussian().toFloat * size), shape*), Dtype.BFloat16).eval()
      val l = 256
      val r = noise(6f, 1, n, l + hc)
      val (act, gate) = HyperKernels.low(r, l, hc)
      val rs = astype(r, Dtype.Float32).toFloats
      val (as, gs) = (astype(act, Dtype.Float32).toFloats, astype(gate, Dtype.Float32).toFloats)
      for row <- 0 until n; i <- 0 until l + hc do
        val v = rs(row * (l + hc) + i) / hc
        if i < l then
          val want = v / (1 + math.exp(-v))
          val got = as(row * l + i)
          assert(math.abs(got - want) <= math.abs(want) / 128 + 1e-6, s"act $row $i: $got $want")
        else
          val want = 2 / (1 + math.exp(-v))
          val got = gs(row * hc + i - l)
          assert(math.abs(got - want) <= want / 128 + 1e-6, s"gate $row ${i - l}: $got $want")
      val x = noise(10f, 1, n, hc * d); val branch = noise(3f, 1, n, d)
      val back = astype(HyperKernels.back(x, branch, gate, hc), Dtype.Float32).toFloats
      val (xs, bs) = (astype(x, Dtype.Float32).toFloats, astype(branch, Dtype.Float32).toFloats)
      for row <- 0 until n; h <- 0 until hc; i <- 0 until d do
        val want = xs((row * hc + h) * d + i) + bs(row * d + i).toDouble * gs(row * hc + h)
        val got = back((row * hc + h) * d + i)
        assert(math.abs(got - want) <= math.abs(want) / 128 + 1e-5, s"back $row $h $i: $got $want")

  for n <- Seq(1, 3) do
    test(s"the branch back and the next norm in one kernel are the two kernels', bit for bit ($n tokens)"):
      given s: Scope = new Scope
      val rnd = new java.util.Random(31 + n)
      def noise(size: Float, shape: Int*) =
        astype(floats(Array.fill(shape.product)(rnd.nextGaussian().toFloat * size), shape*), Dtype.BFloat16).eval()
      val x = noise(20f, 1, n, hc * d)
      val branch = noise(3f, 1, n, d)
      val gate = noise(1f, 1, n, hc)
      val w = add(floats(Array.fill(hc * d)(rnd.nextGaussian().toFloat * 0.2f), hc, d), scalar(1f)).eval()
      val (out, normed) = HyperKernels.backNorm(x, branch, gate, w, hc, 1e-6f)
      val two = HyperKernels.back(x, branch, gate, hc)
      assertEquals(f32(out).toSeq, f32(two).toSeq)
      assertEquals(f32(normed).toSeq, f32(HyperKernels.norm(two, w, hc, 1e-6f)).toSeq)
      s.close()
  private def f32(a: Arr)(using Scope) = astype(a, Dtype.Float32).toFloats
