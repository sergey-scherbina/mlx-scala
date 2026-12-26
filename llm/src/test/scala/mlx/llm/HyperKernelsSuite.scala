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
