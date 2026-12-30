package mlx.llm

import okay.effects.json.Json

import java.nio.file.{Files, Path}

/** A SQUEEZED MODEL AGAINST THE ONE IT WAS MADE FROM, whole: `qwen4Against <squeezed dir> <questions.json> <out.json>`.
 * The questions (`[{"q", "expect": [any of these in the answer]}]`) must be none the layers were chosen by. The model
 * answers them first; then the squeezed one, held against those answers (`Sensitivity`: the KL, the share of the same
 * picks) and answering itself (right or not, tokens a second). One model in memory at a time. */
@main def qwen4Against(squeezed: String, questions: String, out: String): Unit =
  val dir = Models.snapshot(Qwen4Held.name).get
  val chat = Chat.load(dir)
  val asked = Json.fromText(Files.readString(Path.of(questions))).list.map { q =>
    (q("q").string, q.field("expect").fold(Vector.empty[String])(_.list.map(_.string).toVector)) }.toVector
  val prompts = asked.map((q, _) => chat.ask(q, Map("enable_thinking" -> false)))
  final case class Run(tokens: Vector[Array[Int]], texts: Vector[String], right: Vector[Boolean], perSecond: Double)
  def run(model: Qwen4): Run =
    var (n, nanos) = (0, 0L)
    val tokens = prompts.map { p =>
      val s = Session(model, p, 200, chat.stops.contains)
      try
        val first = s.next()
        val t = System.nanoTime()
        val rest = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toArray
        nanos += System.nanoTime() - t; n += rest.length
        first.toArray ++ rest
      finally s.close()
    }
    val texts = tokens.map(t => chat.tokenizer.decode(t.toIndexedSeq))
    val right = texts.zip(asked).map((t, a) => a._2.isEmpty || a._2.exists(t.contains))
    Run(tokens, texts, right, n / (nanos / 1e9))
  def windows(r: Run) = prompts.zip(r.tokens).filter(_._2.length >= 8).map((p, t) => (p ++ t, p.length))
  def loaded[A](d: Path)(f: Qwen4 => A): A =
    val m = Model.load(d, mapped = true).asInstanceOf[Qwen4]
    try f(m) finally m.close()

  val (own, refs) = loaded(dir) { m =>
    val r = run(m)
    println(f"as it is: ${r.right.count(identity)} of ${asked.length} right, ${r.perSecond}%.1f tok/s")
    (r, windows(r).map((ids, from) => Sensitivity.of(m).reference(ids, from)))
  }
  val (now, costs) = loaded(Path.of(squeezed)) { m =>
    (run(m), refs.map(r => Sensitivity.of(m).cost(r, 0, 0)))
  }
  val places = costs.map(_.places).sum.toDouble
  def mean(f: Sensitivity.Cost => Double) = costs.map(c => f(c) * c.places).sum / places
  println(f"squeezed: ${now.right.count(identity)} of ${asked.length} right, ${now.perSecond}%.1f tok/s")
  println(f"KL ${mean(_.kl)}%.5f, the same pick ${mean(_.agree) * 100}%.2f%%, ${places.toInt} places")
  Files.writeString(Path.of(out), Json.Arr(asked.indices.toVector.map { i => Json.obj("q" -> Json.Str(asked(i)._1),
    "own" -> Json.Str(own.texts(i)), "squeezed" -> Json.Str(now.texts(i)), "own_right" -> Json.Bool(own.right(i)),
    "squeezed_right" -> Json.Bool(now.right(i))) }).render)
  asked.indices.filter(i => own.right(i) != now.right(i)).foreach(i => println(s"differ: ${asked(i)._1}"))
