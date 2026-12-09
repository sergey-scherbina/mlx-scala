package mlx.llm

import mlx.*
import mlx.Mlx.*

/** where the time of a long prompt goes when others decode beside it: Qwen4's prefill of n tokens at chunk sizes, alone;
 * then at a chunk with one decoding session stepping between the chunks (what the gateway's thread does) */
@main def qwen4Interleave(n: Int): Unit =
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val model = Model.load(dir, mapped = true)
  val unit = Array.tabulate(997)(i => (i * 7919) % 150000 + 1000)
  def prompt(salt: Int) = Array.tabulate(n)(i => if i < 8 then 1000 + salt * 7 + i else unit(i % unit.length))
  def prefill(salt: Int, chunk: Int, between: () => Unit): Double =
    val s = Session(model, prompt(salt), 2, _ => false)
    val t = System.nanoTime()
    while s.prefillStep(chunk) do between()
    val secs = (System.nanoTime() - t) / 1e9
    s.close()
    n / secs
  // warm up (kernels, first touches)
  prefill(0, 2048, () => ())
  var salt = 1
  for chunk <- Seq(2048, 1024, 512, 256) do
    salt += 1
    println(f"alone, chunk $chunk%4d: ${prefill(salt, chunk, () => ())}%6.0f tok/s")
  // a decoding session A beside it: one step between chunks
  val a = Session(model, Array.tabulate(64)(i => unit(i)), 100000, _ => false)
  a.next()
  var steps = 0
  var stepNanos = 0L
  def step(): Unit =
    val t = System.nanoTime()
    a.next(); steps += 1
    stepNanos += System.nanoTime() - t
  for chunk <- Seq(512, 256) do
    salt += 1; steps = 0; stepNanos = 0L
    val t = System.nanoTime()
    val tps = prefill(salt, chunk, () => step())
    println(f"A steps between chunks, chunk $chunk%4d: ${tps}%6.0f tok/s; A did $steps steps, ${stepNanos / 1e6 / math.max(1, steps)}%.0f ms each")
  a.close()
  model.close()
