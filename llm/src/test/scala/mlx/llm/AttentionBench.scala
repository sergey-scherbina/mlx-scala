package mlx.llm

import mlx.*
import mlx.Mlx.*

/** A PROMPT CHUNK'S CAUSAL ATTENTION at a shape, no model: `c` queries at the end of `n` keys; `way` 0 is MLX's own
 * choice, else the queries in tiles of `way` rows, each over the keys it may see. The time, and the peak of memory
 * over the inputs (a process a way: the peak is the process's) */
@main def attentionBench(n: Int, c: Int, heads: Int, kvHeads: Int, dim: Int, way: Int): Unit =
  Mlx.init()
  given hold: Scope = new Scope
  val _ = Mlx.setCacheLimit(0)
  val rnd = new java.util.Random(1)
  def noise(shape: Int*): Arr =
    astype(floats(Array.fill(shape.product)(rnd.nextGaussian.toFloat), shape*), Dtype.BFloat16).eval()
  val (q, k, v) = (noise(1, heads, c, dim), noise(1, kvHeads, n, dim), noise(1, kvHeads, n, dim))
  val scale = (1 / math.sqrt(dim)).toFloat
  def run(using Scope): Arr =
    if way == 0 then attention(q, k, v, scale, causal = true)
    else concatenate((0 until c by way).map { a =>
      val b = math.min(c, a + way)
      val to = n - c + b
      attention(slice(q, Seq(0, 0, a, 0), Seq(1, heads, b, dim)), slice(k, Seq(0, 0, 0, 0), Seq(1, kvHeads, to, dim)),
        slice(v, Seq(0, 0, 0, 0), Seq(1, kvHeads, to, dim)), scale, causal = true)
    }, 2)
  val before = activeMemory
  val ms = (0 until 6).map { _ =>
    val t = System.nanoTime(); Scope(hold) { run.eval(); () }; (System.nanoTime() - t) / 1e6 }.tail.sorted
  val sum = Scope(hold) { astype(run, Dtype.Float32).eval().toFloats.map(x => x.toDouble * x).sum }
  println(f"n $n c $c heads $heads/$kvHeads dim $dim way $way: ${ms(2)}%7.1f ms (best ${ms.head}%.1f), peak over inputs " +
    f"${(peakMemory - before) / 1e6}%.0f MB, |y|² $sum%.3f")
