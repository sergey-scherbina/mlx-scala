package mlx.llm

import mlx.*
import mlx.Mlx.*

/** THE SPARSE ATTENTION at Qwen4's shape, no model: the dense masked sdpa over every key (what `sparseMask` +
 * `attentionMasked` cost) against the fused kernel over the selected blocks (Qsa). `n` the context, `c` the chunk. */
@main def qsaBench(n: Int, c: Int): Unit =
  Mlx.init()
  given hold: Scope = new Scope
  val rnd = new java.util.Random(1)
  def noise(shape: Int*): Arr =
    astype(floats(Array.fill(shape.product)(rnd.nextGaussian.toFloat), shape*), Dtype.BFloat16).eval()
  def time(name: String)(f: Scope ?=> Arr): Unit =
    def once(): Double =
      val t = System.nanoTime()
      Scope(hold) { val r = f; r.eval(); () }
      (System.nanoTime() - t) / 1e6
    once()
    val xs = (0 until 3).map(_ => once())
    println(f"$name%-44s ${xs.sum / xs.length}%8.1f ms")
  val q = noise(1, 16, c, 256)
  val k = noise(1, 2, n, 256)
  val v = noise(1, 2, n, 256)
  val topk = 512
  // distinct-ish blocks before each query's end, as the indexer's selection
  val blocks = ints(Array.tabulate(c * topk)(i => math.min(n / 4 - 1, (i * 37) % (n / 4))), 1, c, topk)
  val ends = ints(Array.tabulate(c)(j => n - c + j + 1), 1, c)
  val mask = floats(Array.tabulate(c * n)(i => if i % 7 == 0 && i % n <= n - c + i / n then 1f else 0f), 1, 1, c, n)
  time("masked sdpa over all keys")(attentionMasked(q, k, v, 0.0625f, greater(mask, scalar(0.5f))))
  for g <- Seq(1, 2, 4) do
    time(s"qsa kernel, $g heads a threadgroup")(Qsa.attention(q, k, v, blocks, ends, 0.0625f, 4, headsPerGroup = g))
