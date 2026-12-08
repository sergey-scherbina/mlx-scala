package mlx.llm

import java.nio.file.{Files, Paths}

/** QWEN4'S DRAFT LAYER (`mtp.*`) on the real model: a greedy answer with drafts must equal the plain one token for
 * token, and the drafts taken (of those made) and the speeds are printed.
 *
 * `sbt "llmJVM/Test/runMain mlx.llm.qwen4MtpCheck 2 200"` (drafts, tokens) */
@main def qwen4MtpCheck(drafts: Int, tokens: Int): Unit =
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val model = Model.load(dir)
  val chat = Chat.load(dir)
  val source = Files.readString(Paths.get(sys.props("user.home"), "work", "my", "mlx-scala", "llm", "src", "main",
    "scala", "mlx", "llm", "Generate.scala")).take(3000)
  val prompt = chat.ask(s"Explain what this Scala code does, in detail.\n\n```scala\n$source\n```",
    Map("enable_thinking" -> false))
  println(s"prompt ${prompt.length} tokens, drafts $drafts")
  def run(d: Int, g: Int = 0): (Vector[Int], Double, Session) =
    val s = Session(model, prompt, tokens, chat.stops, drafts = d, guesses = g)
    val t = System.nanoTime()
    val first = s.next()
    val t1 = System.nanoTime()
    val rest = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toVector
    val t2 = System.nanoTime()
    val out = first.toVector ++ rest
    val speed = rest.length / ((t2 - t1) / 1e9)
    println(f"  drafts $d: ${out.length} tokens, prefill ${(t1 - t) / 1e9}%.1f s, decode $speed%.1f tok/s, " +
      f"passes ${s.passes}, taken ${s.taken}")
    (out, speed, s)
  val (plain, v0, _) = run(0)
  val (again, _, _) = run(0)
  println(s"plain twice: equal for ${plain.zip(again).takeWhile((a, b) => a == b).length} tokens")
  val (with_, v1, s) = run(drafts)
  val (guessed, _, _) = run(0, 4)
  println(s"guesses vs plain: equal for ${plain.zip(guessed).takeWhile((a, b) => a == b).length} tokens")
  val same = plain.zip(with_).takeWhile((a, b) => a == b).length
  println(s"equal for $same of ${plain.length} tokens; speed ${f"${v1 / v0}%.2f"}×")
  println("plain : " + plain.slice(18, 28).map(t => chat.tokenizer.decode(Seq(t))).mkString("|"))
  println("drafts: " + with_.slice(18, 28).map(t => chat.tokenizer.decode(Seq(t))).mkString("|"))
  model.close()

/** the margin of the model's first and second choice at the place the drafts diverged (a near-tie, not a bug, when small) */
@main def qwen4Margin(): Unit =
  import mlx.*
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val model = Model.load(dir)
  val chat = Chat.load(dir)
  val source = Files.readString(Paths.get(sys.props("user.home"), "work", "my", "mlx-scala", "llm", "src", "main",
    "scala", "mlx", "llm", "Generate.scala")).take(3000)
  val prompt = chat.ask(s"Explain what this Scala code does, in detail.\n\n```scala\n$source\n```",
    Map("enable_thinking" -> false))
  val s = Session(model, prompt, 23, chat.stops)
  val out = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toArray
  given Scope = new Scope
  val ids = prompt ++ out
  val st = model.newState()
  val l = model.logits(Mlx.ints(ids, 1, ids.length), st).toFloats
  val top = l.zipWithIndex.sortBy(-_._1).take(3)
  println(s"after ${out.length} tokens: " + top.map((v, i) => f"${chat.tokenizer.decode(Seq(i))}%s $v%.3f").mkString(" | "))
