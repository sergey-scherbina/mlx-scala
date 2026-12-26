package mlx.llm

import mlx.*
import mlx.Mlx.*

/** A PROMPT'S CHUNK in one sparse attention layer, no model: a query's keys gathered (`Qwen4.sparseGather`'s way, its
 * groups) against the fused kernel (`Qsa`), over `len` positions: the time, and the process peak so far (it never
 * falls: the least runs first) */
@main def chunkBench(len: Int, chunks: Int*): Unit =
  Mlx.init()
  given hold: Scope = new Scope
  val topk = 512
  for c <- chunks do
    val rnd = new java.util.Random(1)
    def noise(shape: Int*) =
      astype(floats(Array.fill(shape.product)(rnd.nextGaussian().toFloat), shape*), Dtype.BFloat16).eval()
    val (q, k, v) = (noise(1, 16, c, 256), noise(1, 2, len, 256), noise(1, 2, len, 256))
    val most = (len - c) / 4
    val blocks = ints(Array.tabulate(c * topk)(i => ((i.toLong * 7919 + i / topk) % most).toInt), 1, c, topk).eval()
    val ends = ints(Array.tabulate(c)(j => len - c + j + 1), 1, c).eval()
    def gather(group: Int)(using Scope): Arr =
      val at = reshape(add(expandDims(multiply(blocks, int(4)), -1), ints(Array(0, 1, 2, 3), 1, 1, 1, 4)), c, topk * 4)
      concatenate((0 until c by group).map { from =>
        val g = math.min(c, from + group) - from
        val pos = reshape(slice(at, Seq(from, 0), Seq(from + g, topk * 4)), g * topk * 4)
        def of(a: Arr) = transpose(reshape(take(a, pos, 2), 2, g, topk * 4, 256), 1, 0, 2, 3)
        val qg = transpose(slice(q, Seq(0, 0, from, 0), Seq(1, 16, from + g, 256)), 2, 1, 0, 3)
        transpose(Mlx.attention(qg, of(k), of(v), 0.0625f, causal = false), 2, 1, 0, 3) }, 2)
    def time(name: String)(f: Scope ?=> Arr): Unit =
      var peak = 0.0
      val xs = (0 until 4).map { _ =>
        Mlx.clearCache(); val before = Mlx.activeMemory
        val t = System.nanoTime()
        Scope(hold) { f.eval(); () }
        val ms = (System.nanoTime() - t) / 1e6
        peak = math.max(peak, (Mlx.peakMemory - before) / 1e9)
        ms }
      println(f"context $len, chunk $c, $name: ${xs.drop(1).sorted.apply(1)}%.0f ms, ${peak}%.2f GB more at the peak")
    time("the kernel")(Qsa.attention(q, k, v, blocks, ends, 0.0625f, 4, headsPerGroup = 2))
    time("gathered by 32")(gather(32))
    time("gathered by 128")(gather(128))
