package mlx.llm

import java.nio.file.{Files, Paths}

/** `Qwen4.ahead` on against off in one process, the order alternated: 1, 2 and 3 sequences at once (and one with its
 * drafts), greedy, the same tokens required — `sbt "llmJVM/Test/runMain mlx.llm.qwen4Ahead 80"` */
@main def qwen4Ahead(tokens: Int): Unit =
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val chat = Chat.load(dir)
  val model = Model.load(dir, mapped = true)
  val root = Paths.get("llm", "src", "main", "scala", "mlx", "llm")
  val prompts = Seq("Generate.scala", "PrefixCache.scala", "Chat.scala").map { f =>
    chat.ask(s"Explain what this Scala code does.\n\n```scala\n${Files.readString(root.resolve(f)).take(2500)}\n```",
      Map("enable_thinking" -> false)) }
  def run(n: Int, drafts: Int): (Vector[Vector[Int]], Double) =
    val batch = Batch(model)
    val ss = prompts.take(n).map(p => Session(model, p, tokens, chat.stops, drafts = drafts, batch = batch))
    val outs = ss.map(s => Vector.newBuilder[Int].addAll(s.next()))
    val t = System.nanoTime()
    var live = ss.indices.toSet
    var made = 0
    while live.nonEmpty do live.toSeq.sorted.foreach { i =>
      ss(i).next() match
        case Some(tok) => outs(i) += tok; made += 1
        case None => live -= i }
    val speed = made / ((System.nanoTime() - t) / 1e9)
    ss.foreach(_.close())
    (outs.map(_.result()).toVector, speed)
  run(1, 0): Unit
  for (n, drafts) <- Seq(1 -> 0, 1 -> 1, 2 -> 0, 3 -> 0) do
    val rs = Seq(false, true, true, false).map { on => Qwen4.ahead = on; on -> run(n, drafts) }
    def speeds(on: Boolean) = rs.filter(_._1 == on).map(r => f"${r._2._2}%.1f").mkString(", ")
    println(s"$n at once, drafts $drafts: waiting ${speeds(false)}; ahead ${speeds(true)} tok/s in all; " +
      s"same tokens: ${rs.map(_._2._1).distinct.size == 1}")
  println(f"peak ${mlx.Mlx.peakMemory / 1e9}%.1f GB")
  model.close()
