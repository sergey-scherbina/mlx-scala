package mlx.llm

import mlx.*
import mlx.Mlx.*

/** A PASS OF GUESSED TOKENS over a long context, one layer's cache, no model: 9 positions added and 3 of them dropped
 * (`LongKv`), by the context's length, 8 positions beside it. `sbt "llmJVM/Test/runMain mlx.llm.longKvGuessBench"` */
@main def longKvGuessBench(): Unit =
  def scoped(f: Scope ?=> Unit): Unit =
    val s = new Scope
    try f(using s) finally s.close()
  val (kv, d) = (2, 256)
  for depth <- Seq(10000, 70000) do
    val cache = LongKv(kv, d)
    def fresh(n: Int)(using Scope) = zeros(Seq(1, kv, n, d), Dtype.BFloat16)
    def round(n: Int): Double =
      val t = System.nanoTime()
      scoped {
        cache.add(fresh(n), fresh(n))
        val (k, v) = cache.pick(ints(Array.tabulate(2048)(i => i * (depth / 2048)), 2048))
        k.eval(); v.eval()
      }
      cache.offset = cache.offset - 3
      scoped { val (k, _) = cache.pick(ints(Array(0), 1)); k.eval() }
      (System.nanoTime() - t) / 1e6
    scoped(cache.add(fresh(depth), fresh(depth)))
    for n <- Seq(8, 9, 8, 9) do round(n): Unit
    val ms = scala.util.Random(7).shuffle(Seq.fill(25)(Seq(8, 9)).flatten).map(n => n -> round(n))
    for n <- Seq(8, 9) do
      val s = ms.collect { case (`n`, t) => t }.sorted
      println(f"depth $depth%6d, $n positions: ${s(s.length / 2)}%.2f ms a layer")
    cache.close()
