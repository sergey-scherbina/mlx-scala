package mlx.llm

import mlx.*
import mlx.Mlx.*

/** WHAT A STEP PAYS TO HAND THE KV CACHE TO THE SPARSE ATTENTION, one of Qwen4's attention layers, no model: `n` more
 * positions written, then 2048 positions of all of them taken. `blocks`: the cache as it is (its blocks joined into
 * one array each step); `whole`: one array with room to grow, written in place and read where it lies. */
@main def kvBench(contexts: Int*): Unit =
  Mlx.init()
  for len <- contexts do
    given hold: Scope = new Scope
    def part(n: Int) = zeros(Seq(1, 2, n, 256), Dtype.BFloat16).eval()
    val at = ints(Array.tabulate(2048)(i => ((i * 7919L) % len).toInt), 2048).eval()
    val one = part(1)
    val cache = KvCache(2, 256)
    for _ <- 0 until len / 1000 do Scope(hold) {
      val p = zeros(Seq(1, 2, 1000, 256), Dtype.BFloat16)
      val (a, b) = cache.update(p, p); a.eval(); b.eval(); () }
    var k = zeros(Seq(1, 2, len + 1000, 256), Dtype.BFloat16).eval()
    var v = zeros(Seq(1, 2, len + 1000, 256), Dtype.BFloat16).eval()
    var end = len
    def time(f: => Unit): String =
      val xs = (0 until 24).map { _ => val t = System.nanoTime(); f; (System.nanoTime() - t) / 1e6 }.drop(4).sorted
      f"${xs(10)}%6.2f ms (best ${xs.head}%.2f)"
    val joined = time(Scope(hold) {
      val (ks, vs) = cache.update(one, one)
      add(sum(take(ks, at, 2), -1), sum(take(vs, at, 2), -1)).eval(); () })
    def put(a: Arr): Arr =
      val next = Scope(hold)(sliceUpdate(a, one, Seq(0, 0, end, 0), Seq(1, 2, end + 1, 256)).moveTo(hold))
      hold.release(a)
      next
    val whole = time { k = put(k); v = put(v); end += 1
      Scope(hold) { add(sum(take(k, at, 2), -1), sum(take(v, at, 2), -1)).eval(); () } }
    println(s"context $len, a layer a step: blocks joined $joined, one array in place $whole")
    hold.close()
