package mlx.llm

import mlx.*

/** where Qwen4's time goes at a long context, per stage (`Qwen4.profile`): a prompt of n tokens prefilled in big chunks,
 * then a small chunk (what an agent's next turn is) and some decode steps, each with its stages' times.
 * Needs the machine quiet (the model is 22 GB): stop the gateway's model first. */
@main def qwen4LongProfile(n: Int): Unit =
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val model = Model.load(dir, mapped = true)
  val unit = Array.tabulate(997)(i => (i * 7919) % 150000 + 1000)
  val prompt = Array.tabulate(n)(i => if i < 8 then 1000 + i else unit(i % unit.length))
  val s = Session(model, prompt, 2, _ => false)
  val t0 = System.nanoTime()
  while s.prefillAt < n - 700 && s.prefillStep(math.min(2048, n - 700 - math.max(0, s.prefillAt))) do ()
  println(f"prefill to ${s.prefillAt}: ${(System.nanoTime() - t0) / 1e9}%.0f s")
  def report(title: String): Unit =
    val total = Qwen4.spent.values.sum / 1e6
    println(s"-- $title (stages ${"%.0f".format(total)} ms)")
    Qwen4.spent.synchronized { Qwen4.spent.toSeq.sortBy(-_._2).foreach((k, v) => println(f"   $k%-12s ${v / 1e6}%9.1f ms")); Qwen4.spent.clear() }
  Qwen4.profile = true
  for chunk <- Seq(128, 128, 512) do
    val t = System.nanoTime()
    s.prefillStep(chunk)
    println(f"chunk $chunk at ${s.prefillAt}: ${(System.nanoTime() - t) / 1e6}%.0f ms")
    report(s"chunk $chunk")
  while s.prefillStep(512) do ()
  Qwen4.spent.clear()
  val t = System.nanoTime()
  for _ <- 0 until 10 do s.next()
  println(f"decode 10 steps: ${(System.nanoTime() - t) / 1e6}%.0f ms")
  report("decode x10")
  Qwen4.profile = false
  val t2 = System.nanoTime()
  for _ <- 0 until 10 do s.next()
  println(f"decode 10 steps, no profile: ${(System.nanoTime() - t2) / 1e6}%.0f ms")
  s.close(); model.close()
