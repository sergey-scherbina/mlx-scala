package mlx.llm

import java.nio.file.{Files, Paths}
import scala.util.chaining.*
import okay.effects.json.Json

/** QWEN4'S DRAFT LAYER (`mtp.*`) on the real model: a greedy answer with drafts must equal the plain one token for
 * token, and the drafts taken (of those made) and the speeds are printed.
 *
 * `sbt "llmJVM/Test/runMain mlx.llm.qwen4MtpCheck 2 200"` (drafts, tokens) */
@main def qwen4MtpCheck(drafts: Int, tokens: Int, slots: Int = 0): Unit =
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val model = Model.load(dir, mapped = true, expertSlots = slots)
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

/** THE KV SNAPSHOT IN 8 BITS against the dense one: a state restored from each, the next token's logits compared, and
 * the snapshots' bytes — `sbt "llmJVM/Test/runMain mlx.llm.qwen4KvSnap"` */
@main def qwen4KvSnap(): Unit =
  import mlx.*
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val model = Model.load(dir)
  val chat = Chat.load(dir)
  val source = Files.readString(Paths.get(sys.props("user.home"), "work", "my", "mlx-scala", "llm", "src", "main",
    "scala", "mlx", "llm", "Generate.scala"))
  val prompt = chat.ask(s"Explain what this Scala code does, in detail.\n\n```scala\n$source\n```",
    Map("enable_thinking" -> false))
  println(s"prompt ${prompt.length} tokens")
  given Scope = new Scope
  val generated = scala.collection.mutable.Map.empty[Int, Array[Int]]
  def top(x: Array[Float]) = x.indexOf(x.max)
  def run(bits: Int): (Array[Float], Array[Float], Long) =
    Qwen4.kvSnapBits = bits
    val st = model.newState()
    val head = prompt.take(prompt.length - 1)
    var at = 0
    while at < head.length do
      val m = math.min(512, head.length - at)
      model.logits(Mlx.ints(head.slice(at, at + m), 1, m), st).eval()
      at += m
    val snap = st.snapshot()
    val last = Mlx.ints(Array(prompt.last), 1, 1)
    val a = model.logits(last, st).toFloats                      // the live state
    val restored = model.restore(snap)
    val b = model.logits(last, restored).toFloats                // restored from the snapshot
    // greedy on from the restored state: 80 tokens
    var tok = top(b)
    val made = Array.fill(80)({ val t = tok; tok = top(model.logits(Mlx.ints(Array(t), 1, 1), restored).toFloats); t })
    generated(bits) = made
    (a, b, snap.bytes)
  val (live0, back0, bytes0) = run(0)
  val (live8, back8, bytes8) = run(8)
  def diff(x: Array[Float], y: Array[Float]) = x.zip(y).map((p, q) => math.abs(p - q)).max
  println(f"dense snapshot ${bytes0 / 1e6}%.1f MB, 8-bit ${bytes8 / 1e6}%.1f MB (${bytes8.toDouble / bytes0}%.2f)")
  println(f"live vs restored dense: max |Δlogit| ${diff(live0, back0)}%.3f; live vs restored 8-bit: ${diff(live8, back8)}%.3f")
  println(s"top token: live ${top(live0)}, dense ${top(back0)}, 8-bit ${top(back8)}")
  println(s"greedy 80 tokens from the restored state: 8-bit equals dense for ${generated(0).zip(generated(8)).takeWhile((a, b) => a == b).length}")
  model.close()

/** the prefix cache on Qwen4: the same long system prompt twice, the second turn's cached tokens (bits as given) */
@main def qwen4CacheHit(bits: Int, drafts: Int): Unit =
  import mlx.*
  Qwen4.kvSnapBits = bits
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val model = Model.load(dir)
  val chat = Chat.load(dir)
  val system = Json.obj("role" -> Json.Str("system"), "content" -> Json.Str("Explain this line in detail: x = 1 + y * 2. " * 400))
  def msg(t: String) = Json.obj("role" -> Json.Str("user"), "content" -> Json.Str(t))
  val cache = PrefixCache(4L << 30)
  for t <- Seq("Say hi.", "Say bye.") do
    val prompt = chat.prompt(Seq(system, msg(t)), Nil, Map("enable_thinking" -> false))
    println("lookup says " + cache.lookup(prompt).map(_._1) + " for " + prompt.length)
    val s = Session(model, prompt, 8, chat.stops, cache, chat.marks(prompt), drafts = drafts)
    Iterator.continually(s.next()).takeWhile(_.isDefined).foreach(_ => ())
    println(s"$t: ${prompt.length} tokens, cached ${s.timing.cachedTokens}, marks ${chat.marks(prompt)}, entries ${cache.size}")
    s.close()
  model.close()

@main def qwen4Common(): Unit =
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val chat = Chat.load(dir)
  val system = Json.obj("role" -> Json.Str("system"), "content" -> Json.Str("Explain this line in detail: x = 1 + y * 2. " * 400))
  def msg(t: String) = Json.obj("role" -> Json.Str("user"), "content" -> Json.Str(t))
  val Seq(a, b) = Seq("Say hi.", "Say bye.").map(t => chat.prompt(Seq(system, msg(t)), Nil, Map("enable_thinking" -> false)))
  val common = a.zip(b).takeWhile((x, y) => x == y).length
  println(s"common prefix $common of ${a.length}/${b.length}; marks ${chat.marks(a)} ${chat.marks(b)}")
  println(chat.tokenizer.decode(a.slice(common - 5, common + 5).toIndexedSeq))
  println("HEAD: " + chat.tokenizer.decode(a.take(40).toIndexedSeq).replace("\n", "\\n"))

/** MLX's peak memory as a prompt is prefilled: after the load, then after prompts of growing length (the peak only grows) */
@main def qwen4Peak(): Unit =
  import mlx.*
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val model = Model.load(dir, mapped = true)
  def gb(b: Long) = f"${b / 1e9}%.1f"
  println(s"after load: active ${gb(Mlx.activeMemory)} cache ${gb(Mlx.cacheMemory)} peak ${gb(Mlx.peakMemory)}")
  val unit = Array.tabulate(997)(i => (i * 7919) % 150000 + 1000)
  for n <- Seq(2000, 8000, 16000, 32000) do
    val prompt = Array.tabulate(n)(i => unit(i % unit.length))
    val s = Session(model, prompt, 2, _ => false)
    val t = System.nanoTime()
    s.next()
    println(f"prefill $n tokens: ${(System.nanoTime() - t) / 1e9}%.1f s (${n / ((System.nanoTime() - t) / 1e9)}%.0f tok/s); " +
      s"active ${gb(Mlx.activeMemory)} cache ${gb(Mlx.cacheMemory)} peak ${gb(Mlx.peakMemory)}")
    s.close()
  model.close()

/** MTP drafts with and without the text's repeats checked instead (lookupMin 0 / n) on a prompt that copies a file:
 * speed and rounds — `sbt "llmJVM/Test/runMain mlx.llm.qwen4Hybrid 1 300"` (drafts, tokens) */
@main def qwen4Hybrid(drafts: Int, tokens: Int): Unit =
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val model = Model.load(dir)
  val chat = Chat.load(dir)
  val source = Files.readString(Paths.get(sys.props("user.home"), "work", "my", "mlx-scala", "llm", "src", "main",
    "scala", "mlx", "llm", "PrefixCache.scala"))
  val prompt = chat.ask("Here is a Scala file. Output the whole file again, unchanged except that the class PrefixCache " +
    s"is renamed PrefixKeep.\n\n```scala\n$source\n```", Map("enable_thinking" -> false))
  println(s"prompt ${prompt.length} tokens")
  for (min, label) <- Seq((0, "MTP only"), (6, "copy>=6"), (4, "copy>=4"), (0, "MTP only"), (6, "copy>=6")) do
    Session.lookupMin = min
    val s = Session(model, prompt, tokens, chat.stops, drafts = drafts)
    val first = s.next()
    val t1 = System.nanoTime()
    val rest = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toVector
    val secs = (System.nanoTime() - t1) / 1e9
    println(f"  $label%-9s ${rest.length + 1} tokens, ${rest.length / secs}%.1f tok/s, passes ${s.passes} (text ${s.textRounds}), " +
      f"taken ${s.taken} of ${s.guessed}")
    s.close()
  model.close()

/** the text's repeats checked (guesses, no draft layer) against plain decode on hot experts, on a prompt that copies a file */
@main def qwen4HotCopy(slots: Int, guesses: Int, tokens: Int): Unit =
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val model = Model.load(dir, mapped = true, expertSlots = slots)
  val chat = Chat.load(dir)
  val source = Files.readString(Paths.get(sys.props("user.home"), "work", "my", "mlx-scala", "llm", "src", "main",
    "scala", "mlx", "llm", "PrefixCache.scala"))
  val prompt = chat.ask("Here is a Scala file. Output the whole file again, unchanged except that the class PrefixCache " +
    s"is renamed PrefixKeep.\n\n```scala\n$source\n```", Map("enable_thinking" -> false))
  for (g, label) <- Seq((0, "plain"), (guesses, s"guesses $guesses"), (0, "plain"), (guesses, s"guesses $guesses")) do
    val s = Session(model, prompt, tokens, chat.stops, guesses = g)
    s.next()
    val t1 = System.nanoTime()
    val rest = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toVector
    val secs = (System.nanoTime() - t1) / 1e9
    println(f"  slots $slots $label%-11s ${rest.length / secs}%.1f tok/s, passes ${s.passes}, taken ${s.taken} of ${s.guessed}")
    s.close()
  model.close()


/** a decode's expert picks recorded (MLX_SCALA_EXPERT_TRACE) on a few texts, for simulating hot-set policies */
@main def qwen4Trace(slots: Int, tokens: Int): Unit =
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val chat = Chat.load(dir)
  val model = Model.load(dir, mapped = true, expertSlots = slots)
  val root = Paths.get(sys.props("user.home"), "work", "my", "mlx-scala", "llm", "src", "main", "scala", "mlx", "llm")
  for n <- Seq("Generate.scala", "PrefixCache.scala", "Qwen3.scala", "Chat.scala") do
    val src = Files.readString(root.resolve(n)).take(3000)
    val prompt = chat.ask(s"Explain what this Scala code does, in detail.\n\n```scala\n$src\n```", Map("enable_thinking" -> false))
    val s = Session(model, prompt, tokens, chat.stops)
    Iterator.continually(s.next()).takeWhile(_.isDefined).foreach(_ => ())
    s.close()
  ExpertCache.flushTrace()
  val (h, m) = model.expertHits
  println(f"trace written; live LRU hit rate ${100.0 * h / (h + m)}%.1f%% ($h hits, $m misses)")
  model.close()

/** where a prefill's time goes at a context length (Qwen4.profile: a wait after each stage, so slower than real) */
@main def qwen4PrefillProfile(n: Int): Unit =
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val model = Model.load(dir, mapped = true)
  val unit = Array.tabulate(997)(i => (i * 7919) % 150000 + 1000)
  val prompt = Array.tabulate(n)(i => unit(i % unit.length))
  Session(model, prompt.take(600), 1, _ => false).tap(_.next()).close() // warm
  Qwen4.profile = true
  Qwen4.spent.clear()
  val t = System.nanoTime()
  val s = Session(model, prompt, 1, _ => false)
  s.next()
  s.close()
  val total = (System.nanoTime() - t) / 1e9
  println(f"prefill $n: $total%.1f s")
  Qwen4.spent.toSeq.sortBy(-_._2).foreach((k, v) => println(f"  $k%-10s ${v / 1e9}%7.2f s  ${100.0 * v / 1e9 / total}%5.1f%%"))
  model.close()

/** EXPERTS THAT WORK NEVER USES, cut: the routing counted over a training set of prompts (Scala files of our projects,
 * two kinds of task), the rarest fraction of each layer's experts pruned, and a HELD-OUT set judged: the unpruned model's
 * greedy answers fed back (teacher forcing), the share of tokens the pruned model would also pick, and its mean
 * log-probability of them. `sbt "llmJVM/Test/runMain mlx.llm.qwen4Prune 36 12 100"` (train, held, tokens) */
@main def qwen4Prune(train: Int, held: Int, tokens: Int): Unit =
  import mlx.*
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val chat = Chat.load(dir)
  val model = Model.load(dir, mapped = true).asInstanceOf[Qwen4]
  val home = Paths.get(sys.props("user.home"), "work", "my")
  import scala.jdk.CollectionConverters.*
  val roots = Seq("okay-scala", "okay-simple", "okay-store", "okay-serverless", "okay-faces", "okay-ui", "okay-guard",
    "okay-agent", "okay-llm", "okay-mlx", "okay-cardano", "okay-facts", "symdex", "okay-datalog", "mlx-scala")
    .map(home.resolve).filter(Files.isDirectory(_))
  val files = roots.flatMap(r => Files.walk(r).iterator.asScala.toVector).filter(p => p.toString.endsWith(".scala") &&
    Files.isRegularFile(p) && !p.toString.contains("/target/") && !p.toString.contains("/.") && Files.size(p) > 6000)
    .sortBy(_.toString)
  val shuffled = scala.util.Random(5).shuffle(files)
  println(s"${files.size} files; train $train, held $held")
  def promptOf(f: java.nio.file.Path, kind: Int): Array[Int] =
    val src = Files.readString(f).take(5500)
    val task = if kind == 0 then "Review this Scala code and point out problems." else "Rewrite this Scala code more simply, keeping behaviour."
    chat.ask(s"$task\n\n```scala\n$src\n```", Map("enable_thinking" -> false))
  def generate(p: Array[Int]): Array[Int] =
    val s = Session(model, p, tokens, _ => false)
    val out = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toArray
    s.close()
    out
  // the counts kept in a file (QWEN4_COUNTS), a rerun does not count again
  val countsFile = Paths.get(sys.env.getOrElse("QWEN4_COUNTS", "/tmp/qwen4-counts.txt"))
  val counts: Array[Array[Long]] =
    if Files.exists(countsFile) then Files.readAllLines(countsFile).toArray.map(l => l.toString.split(' ').map(_.toLong))
    else
      Qwen4.routingCounts = Array.fill(model.config.layers)(new Array[Long](model.config.experts))
      for (f, i) <- shuffled.take(train).zipWithIndex do
        generate(promptOf(f, i % 2))
        if (i + 1) % 12 == 0 then println(s"  counted ${i + 1} of $train")
      val c = Qwen4.routingCounts.nn
      Qwen4.routingCounts = null
      Files.writeString(countsFile, c.map(_.mkString(" ")).mkString("\n"))
      c
  val total = counts.map(_.sum).sum
  val e = model.config.experts
  println(f"routing counted: $total picks; mean share of the top 25%% of experts ${counts.map(c => c.sorted.reverse.take(e / 4).sum.toDouble / c.sum).sum / counts.length}%.2f")
  val heldSet = shuffled.drop(train).take(held).zipWithIndex.map((f, i) => { val p = promptOf(f, i % 2); (p, generate(p)) })
  println(s"held-out answers made: ${heldSet.map(_._2.length).sum} tokens")
  def judge(label: String): Unit =
    var agree = 0; var n = 0; var logp = 0.0
    for (p, out) <- heldSet do
      given Scope = new Scope
      val st = model.newState()
      val ids = p ++ out
      var at = 0
      while at < p.length - 1 do
        val m = math.min(512, p.length - 1 - at)
        model.logits(Mlx.ints(ids.slice(at, at + m), 1, m), st).eval()
        at += m
      val rows = model.logitsAll(Mlx.ints(ids.slice(p.length - 1, p.length - 1 + out.length), 1, out.length), st).toFloats
      val v = model.config.vocab
      for j <- out.indices do
        val row = rows.slice(j * v, (j + 1) * v)
        val top = row.indexOf(row.max)
        if top == out(j) then agree += 1
        val lse = row.max + math.log(row.map(x => math.exp(x - row.max)).sum)
        logp += row(out(j)) - lse
        n += 1
      st.close()
    println(f"  $label%-22s agree ${100.0 * agree / n}%.1f%%  mean log-prob ${logp / n}%.4f")
  judge("unpruned")
  for frac <- Seq(0.2, 0.3, 0.4, 0.5) do
    val k = (e * frac).toInt
    model.prune(counts.zipWithIndex.map((c, l) => l -> c.zipWithIndex.sortBy(_._1).take(k).map(_._2)).toMap)
    judge(f"pruned ${100 * frac}%.0f%% ($k a layer)")
  model.close()

/** where a DECODE step's time goes (Qwen4.profile: a wait after each stage, so slower than real) */
@main def qwen4DecodeProfile(tokens: Int): Unit =
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val chat = Chat.load(dir)
  val model = Model.load(dir, mapped = true)
  val prompt = chat.ask("Explain how a B-tree works, in detail.", Map("enable_thinking" -> false))
  Session(model, prompt, 10, chat.stops).tap(s => Iterator.continually(s.next()).takeWhile(_.isDefined).foreach(_ => ())).close()
  Qwen4.profile = true
  Qwen4.spent.clear()
  val s = Session(model, prompt, tokens, chat.stops)
  s.next()
  Qwen4.spent.clear()
  val t = System.nanoTime()
  val n = Iterator.continually(s.next()).takeWhile(_.isDefined).size
  val total = (System.nanoTime() - t) / 1e9
  s.close()
  println(f"decode $n tokens: ${total / n * 1000}%.1f ms a token")
  Qwen4.spent.toSeq.sortBy(-_._2).foreach((k, v) => println(f"  $k%-10s ${v / 1e6 / n}%7.2f ms a token  ${100.0 * v / 1e9 / total}%5.1f%%"))
  model.close()

/** Qwen4's batched decode: `n` sessions on different prompts through one `Batch`, against each alone (greedy, no draft
 * layer: a batch is plain): the tokens equal as far as near-ties allow, and the speed — each alone, then all together */
@main def qwen4Batch(n: Int, tokens: Int): Unit =
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val chat = Chat.load(dir)
  val model = Model.load(dir, mapped = true)
  val root = Paths.get(sys.props("user.home"), "work", "my", "mlx-scala", "llm", "src", "main", "scala", "mlx", "llm")
  val prompts = Seq("Generate.scala", "PrefixCache.scala", "Qwen3.scala", "Chat.scala", "Model.scala", "Mtp.scala").take(n).map { f =>
    chat.ask(s"Explain what this Scala code does.\n\n```scala\n${Files.readString(root.resolve(f)).take(2500)}\n```",
      Map("enable_thinking" -> false)) }
  def alone(p: Array[Int]): (Vector[Int], Double) =
    val s = Session(model, p, tokens, chat.stops)
    s.next()
    val t = System.nanoTime()
    val rest = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toVector
    s.close()
    (rest, rest.length / ((System.nanoTime() - t) / 1e9))
  alone(prompts.head) // warm
  val refs = prompts.map(alone)
  println(f"alone: ${refs.map(_._2).map(x => f"$x%.1f").mkString(", ")} tok/s")
  val batch = Batch(model)
  val ss = prompts.map(p => Session(model, p, tokens, chat.stops, batch = batch))
  ss.foreach(_.next()) // each past its first token (prefill done)
  val t = System.nanoTime()
  val outs = Array.fill(n)(Vector.newBuilder[Int])
  var live = ss.indices.toSet
  while live.nonEmpty do
    for i <- live.toSeq do
      ss(i).next() match
        case Some(tok) => outs(i) += tok
        case None => live -= i
  val secs = (System.nanoTime() - t) / 1e9
  val got = outs.map(_.result())
  println(f"batched ($n): ${got.map(_.length).sum / secs}%.1f tok/s in all; ${batch.stepped.toDouble / batch.rounds}%.2f a round")
  for i <- 0 until n do
    val same = refs(i)._1.zip(got(i)).takeWhile((a, b) => a == b).length
    println(s"  session $i: equal to alone for $same of ${refs(i)._1.length} tokens")
  ss.foreach(_.close())
  model.close()

/** one batched step against the same step of each sequence alone, from copies of the same states: the largest logit
 * difference and whether the picks agree — `sbt "llmJVM/Test/runMain mlx.llm.qwen4BatchExact"` */
@main def qwen4BatchExact(): Unit =
  import mlx.*
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val chat = Chat.load(dir)
  val model = Model.load(dir, mapped = true).asInstanceOf[Qwen4]
  val root = Paths.get(sys.props("user.home"), "work", "my", "mlx-scala", "llm", "src", "main", "scala", "mlx", "llm")
  given Scope = new Scope
  val prompts = Seq("Generate.scala", "Chat.scala", "Model.scala").map { f =>
    chat.ask(s"Explain.\n\n```scala\n${Files.readString(root.resolve(f)).take(2500)}\n```", Map("enable_thinking" -> false)) }
  val states = prompts.map { p =>
    val st = model.newState()
    model.logits(Mlx.ints(p.dropRight(1), 1, p.length - 1), st).eval()
    st
  }
  val copies = states.map(st => model.restore(st.snapshot()))
  val ids = prompts.map(_.last)
  val many = model.stepMany(Mlx.ints(ids.toArray, 1, ids.length), states).toFloats
  val v = model.config.vocab
  for r <- ids.indices do
    val one = model.logits(Mlx.ints(Array(ids(r)), 1, 1), copies(r)).toFloats
    val row = many.slice(r * v, (r + 1) * v)
    val d = one.zip(row).map((a, b) => math.abs(a - b)).max
    println(f"  row $r: max |Δlogit| $d%.3f, picks ${one.indexOf(one.max)} / ${row.indexOf(row.max)}")
  model.close()

/** WHAT A CONTEXT COSTS: MLX's active memory before a prompt, the highest seen (sampled every 20 ms) while it is
 * prefilled, and after it with the session open (its KV caches, linear states, indexer keys), then a decode step's
 * rise — `sbt "llmJVM/Test/runMain mlx.llm.qwen4Context 32000,100000"` */
@main def qwen4Context(sizes: String): Unit =
  import mlx.*
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val model = Model.load(dir, mapped = true)
  def gb(b: Long) = f"${b / 1e9}%.2f"
  println(s"after load: active ${gb(Mlx.activeMemory)} cache ${gb(Mlx.cacheMemory)}")
  val unit = Array.tabulate(997)(i => (i * 7919) % 150000 + 1000)
  for n <- sizes.split(",").map(_.trim.toInt) do
    Mlx.clearCache()
    val base = Mlx.activeMemory
    @volatile var top = 0L
    @volatile var run = true
    val sampler = new Thread(() => while run do { top = math.max(top, Mlx.activeMemory + Mlx.cacheMemory); Thread.sleep(20) })
    sampler.setDaemon(true); sampler.start()
    val t = System.nanoTime()
    val s = Session(model, Array.tabulate(n)(i => unit(i % unit.length)), 4, _ => false)
    s.next()
    run = false; sampler.join()
    val secs = (System.nanoTime() - t) / 1e9
    val open = Mlx.activeMemory
    println(f"$n tokens: prefill $secs%.0f s; before ${gb(base)}, highest during ${gb(top)} (+${gb(top - base)}), " +
      f"open after ${gb(open)} (+${gb(open - base)} = the context's own), cache ${gb(Mlx.cacheMemory)}")
    s.next()
    println(f"   after a decode step: active ${gb(Mlx.activeMemory)}")
    s.close()
    Mlx.clearCache()
    println(f"   closed: active ${gb(Mlx.activeMemory)}")
  model.close()

/** THE ROUTER LEANING TO WHAT IS IN MEMORY: with the hottest `slots` experts of each layer (by the counts `qwen4Prune`
 * keeps in QWEN4_COUNTS) favoured by alpha in the picks, a HELD-OUT set judged as `qwen4Prune` does (the unpruned
 * model's answers fed back): the share of tokens still picked, the mean log-probability, and the SHARE OF PICKS inside
 * the resident set — what the hot cache would hit. `sbt "llmJVM/Test/runMain mlx.llm.qwen4Favour 12 100 32"` */
@main def qwen4Favour(held: Int, tokens: Int, slots: Int): Unit =
  import mlx.*
  import scala.jdk.CollectionConverters.*
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val chat = Chat.load(dir)
  val model = Model.load(dir, mapped = true).asInstanceOf[Qwen4]
  val countsFile = Paths.get(sys.env.getOrElse("QWEN4_COUNTS", "/tmp/qwen4-counts.txt"))
  require(Files.exists(countsFile), s"$countsFile: run qwen4Prune once (it counts the routing and writes it)")
  val counts = Files.readAllLines(countsFile).asScala.toArray.map(_.split(' ').map(_.toLong))
  val resident = counts.zipWithIndex.map((c, l) => l -> c.zipWithIndex.sortBy(-_._1).take(slots).map(_._2)).toMap
  val home = Paths.get(sys.props("user.home"), "work", "my")
  val roots = Seq("okay-scala", "okay-simple", "okay-store", "okay-serverless", "okay-faces", "okay-ui", "okay-guard",
    "okay-agent", "okay-llm", "okay-mlx", "okay-cardano", "okay-facts", "symdex", "okay-datalog", "mlx-scala")
    .map(home.resolve).filter(Files.isDirectory(_))
  val files = roots.flatMap(r => Files.walk(r).iterator.asScala.toVector).filter(p => p.toString.endsWith(".scala") &&
    Files.isRegularFile(p) && !p.toString.contains("/target/") && !p.toString.contains("/.") && Files.size(p) > 6000)
    .sortBy(_.toString)
  // the held files are those `qwen4Prune 36 <held>` judges: after its 36 training files, the same shuffle
  val heldFiles = scala.util.Random(5).shuffle(files).drop(36).take(held)
  def promptOf(f: java.nio.file.Path, kind: Int): Array[Int] =
    val src = Files.readString(f).take(5500)
    val task = if kind == 0 then "Review this Scala code and point out problems."
      else "Rewrite this Scala code more simply, keeping behaviour."
    chat.ask(s"$task\n\n```scala\n$src\n```", Map("enable_thinking" -> false))
  val heldSet = heldFiles.zipWithIndex.map { (f, i) =>
    val p = promptOf(f, i % 2)
    val s = Session(model, p, tokens, _ => false)
    val out = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toArray
    s.close()
    (p, out)
  }
  println(s"held-out answers made: ${heldSet.map(_._2.length).sum} tokens; $slots resident of ${model.config.experts}")
  val inSet = resident.map((l, es) => l -> es.toSet)
  var hit = 0L; var all = 0L
  def judge(label: String): Unit =
    var agree = 0; var n = 0; var logp = 0.0
    Qwen4.routingCounts = Array.fill(model.config.layers)(new Array[Long](model.config.experts))
    for (p, out) <- heldSet do
      given Scope = new Scope
      val st = model.newState()
      val ids = p ++ out
      var at = 0
      while at < p.length - 1 do
        val m = math.min(512, p.length - 1 - at)
        model.logits(Mlx.ints(ids.slice(at, at + m), 1, m), st).eval()
        at += m
      Qwen4.routingCounts.nn.foreach(java.util.Arrays.fill(_, 0L))   // the answer's picks only, not the prompt's
      val last = ids.slice(p.length - 1, p.length - 1 + out.length)
      val rows = model.logitsAll(Mlx.ints(last, 1, out.length), st).toFloats
      val v = model.config.vocab
      for j <- out.indices do
        val row = rows.slice(j * v, (j + 1) * v)
        if row.indexOf(row.max) == out(j) then agree += 1
        logp += row(out(j)) - (row.max + math.log(row.map(x => math.exp(x - row.max)).sum))
        n += 1
      st.close()
      // this answer's picks, split by the resident set
      val c = Qwen4.routingCounts.nn
      hit += c.zipWithIndex.map((a, l) =>
        a.zipWithIndex.collect { case (k, e) if inSet(math.min(l, resident.size - 1))(e) => k }.sum).sum
      all += c.map(_.sum).sum
    Qwen4.routingCounts = null
    println(f"  $label%-18s agree ${100.0 * agree / n}%.1f%%  mean log-prob ${logp / n}%.4f"
      + f"  picks in resident ${100.0 * hit / all}%.1f%%")
    hit = 0L; all = 0L
  for alpha <- Seq(0f, 0.1f, 0.2f, 0.4f, 0.8f) do
    model.favour(resident, alpha)
    judge(f"alpha $alpha%.1f")
  model.close()

/** THE HOT CACHE LEANED ON, LIVE: `slots` hot experts a layer, the picks of every decode step favouring (`favourLive`)
 * what is in a slot now. The unpruned, unleaned model's answers fed back ONE TOKEN A STEP (the path the cache serves),
 * per alpha: the share of tokens still picked, the mean log-probability, the KL to the first run (alpha 0; over its 64
 * likeliest tokens), and the cache's hit rate and tokens a second.
 * `sbt "llmJVM/Test/runMain mlx.llm.qwen4Lean 12 100 32"` (held, tokens, slots) */
@main def qwen4Lean(held: Int, tokens: Int, slots: Int): Unit =
  import mlx.*
  import scala.jdk.CollectionConverters.*
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val chat = Chat.load(dir)
  val model = Model.load(dir, mapped = true).asInstanceOf[Qwen4]
  val home = Paths.get(sys.props("user.home"), "work", "my")
  val roots = Seq("okay-scala", "okay-simple", "okay-store", "okay-serverless", "okay-faces", "okay-ui", "okay-guard",
    "okay-agent", "okay-llm", "okay-mlx", "okay-cardano", "okay-facts", "symdex", "okay-datalog", "mlx-scala")
    .map(home.resolve).filter(Files.isDirectory(_))
  val files = roots.flatMap(r => Files.walk(r).iterator.asScala.toVector).filter(p => p.toString.endsWith(".scala") &&
    Files.isRegularFile(p) && !p.toString.contains("/target/") && !p.toString.contains("/.") && Files.size(p) > 6000)
    .sortBy(_.toString)
  val heldFiles = scala.util.Random(5).shuffle(files).drop(36).take(held)
  def promptOf(f: java.nio.file.Path, kind: Int): Array[Int] =
    val src = Files.readString(f).take(5500)
    val task = if kind == 0 then "Review this Scala code and point out problems."
      else "Rewrite this Scala code more simply, keeping behaviour."
    chat.ask(s"$task\n\n```scala\n$src\n```", Map("enable_thinking" -> false))
  val heldSet = heldFiles.zipWithIndex.map { (f, i) =>
    val p = promptOf(f, i % 2)
    val s = Session(model, p, tokens, _ => false)
    val out = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toArray
    s.close()
    (p, out)
  }
  println(s"held-out answers made: ${heldSet.map(_._2.length).sum} tokens")
  require(model.reslot(slots), "the model cannot run on hot experts (not mapped)")
  val reference = scala.collection.mutable.ArrayBuffer.empty[(Array[Int], Array[Float])]
  def judge(label: String): Unit =
    var agree = 0; var n = 0; var logp = 0.0; var secs = 0.0
    var kl = 0.0
    val (h0, m0) = model.expertHits
    for (p, out) <- heldSet do
      given Scope = new Scope
      val st = model.newState()
      var at = 0
      while at < p.length - 1 do
        val m = math.min(512, p.length - 1 - at)
        model.logits(Mlx.ints(p.slice(at, at + m), 1, m), st).eval()
        at += m
      var prev = p.last
      val t = System.nanoTime()
      for j <- out.indices do
        val row = model.logits(Mlx.ints(Array(prev), 1, 1), st).toFloats
        if row.indexOf(row.max) == out(j) then agree += 1
        val lse = row.max + math.log(row.map(x => math.exp(x - row.max)).sum)
        logp += row(out(j)) - lse
        // KL(reference || this) over the reference's 64 likeliest tokens (renormalised): the first run is the reference
        if reference.length <= n then
          val top = row.indices.sortBy(i => -row(i)).take(64).toArray
          reference += (top -> top.map(i => (row(i) - lse).toFloat))
        else
          val (top, refLogp) = reference(n)
          val mass = refLogp.map(l => math.exp(l)).sum
          kl += top.indices.map(i => math.exp(refLogp(i)) / mass * (refLogp(i) - (row(top(i)) - lse))).sum
        n += 1
        prev = out(j)
      secs += (System.nanoTime() - t) / 1e9
      st.close()
    val (h1, m1) = model.expertHits
    val (h, m) = (h1 - h0, m1 - m0)
    println(f"  $label%-12s agree ${100.0 * agree / n}%.1f%%  mean log-prob ${logp / n}%.4f  KL ${kl / n}%.4f" +
      f"  hit rate ${100.0 * h / (h + m)}%.1f%%  ${n / secs}%.1f tok/s")
  for alpha <- Seq(0f, 0.1f, 0.2f, 0.4f, 0.8f) do
    model.favourLive = alpha
    judge(f"alpha $alpha%.1f")
  model.close()
