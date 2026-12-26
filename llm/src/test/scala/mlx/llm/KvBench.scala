package mlx.llm

import mlx.*
import mlx.Mlx.*

/** WHAT A DECODE STEP PAYS TO HAND THE KV CACHE TO THE SPARSE ATTENTION, no model: Qwen4's ten attention layers (one
 * cache written ten times a step), one more position written and 2048 of all taken, a step begun while the one before
 * it is on the GPU, as a decode runs. `blocks`: `KvCache`, its blocks joined each time; `in place`: one array with
 * room, sliceUpdate'd; `LongKv`: a history and a short tail. The ways alternated, the median and the best of a step */
@main def kvBench(contexts: Int*): Unit =
  Mlx.init()
  for len <- contexts do
    given hold: Scope = new Scope
    val one = zeros(Seq(1, 2, 1, 256), Dtype.BFloat16).eval()
    val at = ints(Array.tabulate(2048)(i => ((i * 7919L) % len).toInt), 2048).eval()
    val blocks = KvCache(2, 256)
    for _ <- 0 until len / 1000 do Scope(hold) {
      val p = zeros(Seq(1, 2, 1000, 256), Dtype.BFloat16)
      val (a, b) = blocks.update(p, p); a.eval(); b.eval(); () }
    val long = LongKv(2, 256)
    Scope(hold) { val p = zeros(Seq(1, 2, len, 256), Dtype.BFloat16); long.add(p, p) }
    var k = zeros(Seq(1, 2, len + 4000, 256), Dtype.BFloat16).eval()
    var v = zeros(Seq(1, 2, len + 4000, 256), Dtype.BFloat16).eval()
    var end = len
    def put(a: Arr): Arr =
      val next = Scope(hold)(sliceUpdate(a, one, Seq(0, 0, end, 0), Seq(1, 2, end + 1, 256)).moveTo(hold))
      hold.release(a)
      next
    val ways = Vector[(String, Scope ?=> (Arr, Arr))](
      "blocks" -> { val (ks, vs) = blocks.update(one, one); (take(ks, at, 2), take(vs, at, 2)) },
      "in place" -> { k = put(k); v = put(v); end += 1; (take(k, at, 2), take(v, at, 2)) },
      "LongKv" -> { long.add(one, one); long.pick(at) })
    val times = Array.fill(ways.length)(Vector.empty[Double])
    for _ <- 0 until 5; w <- ways.indices do
      var last: Arr | Null = null
      val xs = (0 until 16).map { _ =>
        val t = System.nanoTime()
        val next = Scope(hold) {
          val got = (0 until 10).map { _ => val (a, b) = ways(w)._2; add(sum(a, -1), sum(b, -1)) }
          got.reduce(add).moveTo(hold)
        }
        next.evalAsync()
        if last != null then { last.nn.eval(); hold.release(last.nn) }
        last = next
        (System.nanoTime() - t) / 1e6
      }
      last.nn.eval(); hold.release(last.nn)
      times(w) ++= xs.drop(3)
    println(s"context $len, ms a step: " + ways.indices.map { w =>
      val xs = times(w).sorted
      f"${ways(w)._1} ${xs(xs.length / 2)}%.1f (best ${xs.head}%.1f)" }.mkString(", "))
    blocks.close(); long.close(); hold.close()
