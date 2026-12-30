package mlx.llm

import java.nio.file.{Files, Path, Paths, StandardOpenOption}
import scala.jdk.CollectionConverters.*

/** BITS BY SENSITIVITY for Qwen4's experts — LookAtMyQuant's `measure` then `allocate`, on our files:
 *  1. `qwen4Sensitivity held tokens bits`: for each layer alone, its experts squeezed in memory
 *     (`Qwen4.squeezeExperts`), a held-out set judged teacher-forced against the unsqueezed run: the KL (over the
 *     reference's 64 likeliest tokens), the share of tokens still picked, the mean log-prob. One line a layer in the
 *     TSV (resumable).
 *     `sbt "llmJVM/Test/runMain mlx.llm.qwen4Sensitivity 8 100 2"`
 *  2. `qwen4Squeezed tsv saveGB bits out planes`: the knapsack over the layers (KL added up) under the bytes
 *     `saveGB` less than all at the model's own width, and `Requant.experts` writing the model directory `out`. */
private object Qwen4Held:
  val name = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
  def tsv(bits: Int): Path =
    Paths.get(sys.props("user.home"), "work", "my", "okay-desk-private", "qwen4", s"sensitivity-$bits.tsv")

  def prompts(chat: Chat, count: Int): Vector[Array[Int]] =
    val home = Paths.get(sys.props("user.home"), "work", "my")
    val roots = Seq("okay-scala", "okay-simple", "okay-store", "okay-serverless", "okay-faces", "okay-ui", "okay-guard",
      "okay-agent", "okay-llm", "okay-mlx", "okay-cardano", "okay-facts", "symdex", "okay-datalog", "mlx-scala")
      .map(home.resolve).filter(Files.isDirectory(_))
    val files = roots.flatMap(r => Files.walk(r).iterator.asScala.toVector).filter(p => p.toString.endsWith(".scala") &&
      Files.isRegularFile(p) && !p.toString.contains("/target/") && !p.toString.contains("/.") && Files.size(p) > 6000)
      .sortBy(_.toString)
    // the same shuffle as qwen4Prune; after its 36 training files
    scala.util.Random(5).shuffle(files).drop(36).take(count).zipWithIndex.map { (f, i) =>
      val task = if i % 2 == 0 then "Review this Scala code and point out problems."
        else "Rewrite this Scala code more simply, keeping behaviour."
      chat.ask(s"$task\n\n```scala\n${Files.readString(f).take(5500)}\n```", Map("enable_thinking" -> false))
    }.toVector

@main def qwen4Sensitivity(held: Int, tokens: Int, bits: Int): Unit =
  import mlx.*
  val dir = Models.snapshot(Qwen4Held.name).get
  val chat = Chat.load(dir)
  val model = Model.load(dir, mapped = true).asInstanceOf[Qwen4]
  val heldSet = Qwen4Held.prompts(chat, held).map { p =>
    val s = Session(model, p, tokens, _ => false)
    val out = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toArray
    s.close()
    (p, out)
  }
  println(s"held-out answers made: ${heldSet.map(_._2.length).sum} tokens")
  /** per position: the likeliest 64 tokens and their log-probs, the answer token's log-prob, whether it was the top */
  def run(): Vector[(Array[Int], Array[Float], Float, Boolean)] =
    heldSet.flatMap { (p, out) =>
      given Scope = new Scope
      val st = model.newState()
      val ids = p ++ out
      var at = 0
      while at < p.length - 1 do
        val m = math.min(512, p.length - 1 - at)
        model.logits(Mlx.ints(ids.slice(at, at + m), 1, m), st).eval()
        at += m
      val last = ids.slice(p.length - 1, p.length - 1 + out.length)
      val rows = model.logitsAll(Mlx.ints(last, 1, out.length), st).toFloats
      val v = model.config.vocab
      val r = out.indices.map { j =>
        val row = rows.slice(j * v, (j + 1) * v)
        val lse = row.max + math.log(row.map(x => math.exp(x - row.max)).sum)
        val top = row.indices.sortBy(i => -row(i)).take(64).toArray
        (top, top.map(i => (row(i) - lse).toFloat), (row(out(j)) - lse).toFloat, row.indexOf(row.max) == out(j))
      }.toVector
      st.close()
      r
    }
  val reference = run()
  val file = Qwen4Held.tsv(bits)
  Files.createDirectories(file.getParent)
  val done = if !Files.exists(file) then Set.empty[Int]
    else Files.readAllLines(file).asScala.map(_.split('\t')(0).toInt).toSet
  for layer <- 0 until model.config.layers if !done(layer) do
    model.squeezeExperts(layer, bits)
    val now = run()
    model.squeezeExperts(layer, 0)
    val kl = reference.zip(now).map { case ((top, refLogp, _, _), (top2, logp2, _, _)) =>
      val mass = refLogp.map(l => math.exp(l)).sum
      // this run's log-prob of the reference's tokens: only its own top 64 are kept — a token outside them is floored
      val at = top2.zip(logp2).toMap
      top.indices.map(i => math.exp(refLogp(i)) / mass * (refLogp(i) - at.getOrElse(top(i), -20f))).sum
    }.sum / now.length
    val agree = now.count(_._4).toDouble / now.length
    val logp = now.map(_._3.toDouble).sum / now.length
    val line = f"$layer%d\t$kl%.6f\t$agree%.4f\t$logp%.4f\n"
    Files.writeString(file, line, StandardOpenOption.CREATE, StandardOpenOption.APPEND)
    print(s"layer $layer: $line")
  model.close()

@main def qwen4Squeezed(tsv: String, saveGB: Double, bits: Int, out: String, planes: Boolean): Unit =
  val dir = Models.snapshot(Qwen4Held.name).get
  val config = okay.effects.json.Json.fromText(Files.readString(dir.resolve("config.json")))
  val t = config.field("text_config").getOrElse(config)
  val experts = t("num_experts").int.toLong
  val expertDim = t("moe_intermediate_size").int.toLong
  val hidden = t("hidden_size").int.toLong
  val q = config("quantization")
  val (group, own) = (q("group_size").int, q("bits").int)
  val values = 3L * experts * expertDim * hidden
  val sensitivity = Files.readAllLines(Paths.get(tsv)).asScala.filterNot(_.startsWith("#")).map(_.split('\t'))
    .map(a => a(0).toInt -> a(1).toDouble).toMap
  val layers = sensitivity.keys.toVector.sorted
  val full = Squeeze.bytes(values, group, own)
  val squeezed = Squeeze.bytes(values, group, bits)
  val groups = layers.map(l => Squeeze.Group(s"layer $l",
    Vector(Squeeze.Option(own, 0.0, full), Squeeze.Option(bits, sensitivity(l), squeezed))))
  val budget = full * layers.length - (saveGB * 1e9).toLong
  val pick = Squeeze.allocate(groups, budget).getOrElse(sys.error(s"$saveGB GB cannot be saved by $bits bits"))
  val chosen = layers.zip(pick).collect { case (l, 1) => l }
  println(f"layers at $bits bits: ${chosen.mkString(", ")}")
  println(f"saved ${chosen.length * (full - squeezed) / 1e9}%.2f GB, summed KL ${chosen.map(sensitivity).sum}%.5f")
  Requant.experts(dir, Paths.get(out), chosen.map(_ -> bits).toMap, group, planes)
  println(s"written: $out")

/** `counts`: how often each expert was asked, a list a layer (okay-mlx's `/admin/against` `"counts"`); the `k` asked
 * most in each layer stay exact, the others are coarse, into `out`. No GPU and little memory */
@main def qwen4Blurred(counts: String, k: Int, out: String): Unit =
  val asked = okay.effects.json.Json.fromText(Files.readString(Paths.get(counts))).list
    .map(_.list.map(_.long).toArray).toVector
  val exact = asked.zipWithIndex.map((c, l) => l -> Picks.most(c, k).toSet).toMap
  println(f"the $k asked most take ${exact.map((l, es) => Picks.share(asked(l), es.toVector)).sum / exact.size}%.3f")
  Requant.blurred(Models.snapshot(Qwen4Held.name).get, Paths.get(out), exact)
  println(s"written: $out")
