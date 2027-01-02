package mlx.llm

import mlx.*
import mlx.Mlx.*

/** WHAT A PROMPT'S MARK COSTS at a depth, one full-attention layer's cache, no model: its snapshot (8 bits) and the cache
 * restored from it. Qwen4 has ten such layers. `sbt "llmJVM/Test/runMain mlx.llm.longKvSnapshotBench"` */
@main def longKvSnapshotBench(): Unit =
  for depth <- Seq(30000, 100000) do
    val cache = LongKv(2, 256, 8)
    val s = new Scope
    locally {
      given Scope = s
      def noise = zeros(Seq(1, 2, depth, 256), Dtype.BFloat16)
      cache.add(noise, noise)
    }
    s.close()
    def ms(f: => Unit): Double = { val t = System.nanoTime(); f; (System.nanoTime() - t) / 1e6 }
    val runs = Vector.fill(12) {
      var snap: KvCache.Snap | Null = null
      val a = ms { snap = cache.snapshot() }
      val b = ms(cache.restore(snap.nn))
      snap.nn.close()
      (a, b)
    }.drop(2)
    def mid(xs: Vector[Double]) = xs.sorted.apply(xs.length / 2)
    println(f"depth $depth%6d: a snapshot ${mid(runs.map(_._1))}%.1f ms a layer, restored ${mid(runs.map(_._2))}%.1f ms")
    val chunk = Vector.fill(8)(ms {
      val sc = new Scope
      try { given Scope = sc; cache.add(zeros(Seq(1, 2, 300, 256), Dtype.BFloat16), zeros(Seq(1, 2, 300, 256),
        Dtype.BFloat16)) }
      finally sc.close()
    }).drop(2)
    println(f"depth $depth%6d: 300 tokens joined to the context ${mid(chunk)}%.1f ms a layer")
    cache.close()
