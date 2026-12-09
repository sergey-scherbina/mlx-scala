package mlx.llm

import mlx.*
import mlx.Mlx.*

/** the gathered sparse prefill against the mask's, on the real model: the same prompt past the indexer's budget fed in
 * chunks both ways; the last chunk's logits compared */
@main def qwen4GatherCheck(n: Int): Unit =
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val model = Model.load(dir, mapped = true)
  val unit = Array.tabulate(997)(i => (i * 7919) % 150000 + 1000)
  val prompt = Array.tabulate(n)(i => if i < 8 then 1000 + i else unit((i * 31 + i / 7) % unit.length))
  var chunk = 1000
  def run(gather: Boolean): (Array[Float], Double) =
    Qwen4.gatherPrefill = gather
    val state = model.newState()
    val t = System.nanoTime()
    var at = 0
    var last: Array[Float] = Array.empty
    while at < n do
      val m = math.min(if n - at <= 300 then 300 else chunk, n - at)
      Scope(new Scope) {
        val out = model.logits(ints(prompt.slice(at, at + m), 1, m), state).eval()
        if at + m == n then last = out.toFloats
      }
      at += m
    state.close()
    (last, (System.nanoTime() - t) / 1e9)
  run(true) // warm
  val (a, ta) = run(false)
  val (b, tb) = run(true)
  chunk = 700
  val (c, _) = run(false)
  val noise = a.zip(c).map((x, y) => math.abs(x - y)).max
  println(f"mask vs mask at another chunking: max diff $noise%.4f; mean diff gather ${a.zip(b).map((x, y) => math.abs(x - y)).sum / a.length}%.5f")
  val diff = a.zip(b).map((x, y) => math.abs(x - y)).max
  val top = (v: Array[Float]) => v.indices.maxBy(v(_))
  println(f"mask ${ta}%.1f s, gather ${tb}%.1f s; max |logit diff| $diff%.4f of range ${a.max - a.min}%.1f; argmax ${top(a)} vs ${top(b)}")
  model.close()
