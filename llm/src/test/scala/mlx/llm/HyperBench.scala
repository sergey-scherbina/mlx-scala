package mlx.llm

import mlx.*
import mlx.Mlx.*

/** QWEN4'S HYPER-CONNECTION on a prompt's chunk, no model: MLX's operations one by one, as `Qwen4.Hyper` has them,
 * against two fused kernels — each part's time, 40 of them to an evaluation, and how far the results are apart */
@main def hyperBench(n: Int): Unit =
  Mlx.init()
  given hold: Scope = new Scope
  val (hc, d, low) = (4, 2048, 256)
  val rnd = new java.util.Random(1)
  def noise(shape: Int*) = floats(Array.fill(shape.product)(rnd.nextGaussian().toFloat), shape*)
  val half = Dtype.BFloat16
  val x = astype(noise(1, n, hc * d), half).eval()
  val norm = add(multiply(noise(hc, d), scalar(0.1f)), scalar(1f)).eval()
  val none = floats(Array.fill(d)(1f), d).eval()
  def linear(in: Int, out: Int): Arr => Arr =
    val (w, s, b) = quantize(astype(multiply(noise(out, in), scalar(0.02f)), half), 64, 8)
    Seq(w, s, b).foreach(_.eval())
    v => quantizedMatmul(v, w, s, b, transpose = true, 64, 8)
  val (down, up, inject) = (linear(hc * d, low), linear(low, hc * d), linear(hc * d, hc))
  val four = astype(scalar(4f), half)

  def normed(v: Arr) =
    astype(multiply(rmsNorm(reshape(astype(v, Dtype.Float32), 1, n, hc, d), none, 1e-6f), norm), half)
  def mixed(up: Arr, normed: Arr) =
    multiply(sum(multiply(reshape(sigmoid(up), 1, n, hc, d), normed), -2), astype(scalar(0.25f), half))
  val a = normed(x).eval()
  val flat = reshape(a, 1, n, hc * d).eval()
  val lowed = silu(divide(down(flat), four)).eval()
  val u = up(lowed).eval()

  def time(name: String)(f: => Arr): Unit =
    val ms = Vector.fill(7) {
      val outs = Vector.fill(40)(f)
      val t = System.nanoTime(); evalAll(outs); (System.nanoTime() - t) / 40e6 }
    println(f"$name%-28s ${ms.drop(2).sorted.apply(2)}%.3f ms")
  def apart(name: String, p: Arr, q: Arr): Unit =
    val (a, b) = (astype(p, Dtype.Float32).toFloats, astype(q, Dtype.Float32).toFloats)
    def rms(v: Iterator[Double]) = { val w = v.toArray; math.sqrt(w.map(e => e * e).sum / w.length) }
    val off = rms(a.indices.iterator.map(i => (a(i) - b(i)).toDouble)) / rms(a.iterator.map(_.toDouble))
    println(f"$name apart: $off%.5f")

  time("norm, as now")(normed(x))
  time("norm, fused")(HyperKernels.norm(x, norm, hc, 1e-6f))
  time("down")(down(flat))
  time("up")(up(lowed))
  time("inject")(inject(flat))
  time("mix, as now")(mixed(u, a))
  time("mix, fused")(HyperKernels.mix(u, a, hc))
  apart("norm", normed(x), HyperKernels.norm(x, norm, hc, 1e-6f))
  apart("mix", mixed(u, a), HyperKernels.mix(u, a, hc))
