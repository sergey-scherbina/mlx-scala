package mlx.llm

import mlx.*
import mlx.Mlx.*
import java.nio.file.*

/** do Qwen4's experts specialise by domain? For each text domain two disjoint samples of `n` tokens are fed (prefill
 * only, fresh state) and the router's picks counted per layer and expert; then: how far apart the domains' expert
 * distributions are, against how far two samples of the SAME domain are (the noise), and how much of a domain's picks
 * its top quarter of experts covers, on its own text and on the others' */
@main def qwen4Domains(n: Int): Unit =
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val chat = Chat.load(dir)
  val model = Model.load(dir, mapped = true).asInstanceOf[Qwen4]
  val domains = sys.env.getOrElse("DOMAINS", "code,en,ru,pl").split(",").toSeq
  def tokens(d: String): Array[Int] =
    val text = String(Files.readAllBytes(Paths.get(s"/tmp/dom/$d.txt")), "UTF-8")
    chat.tokenizer.encode(text)
  def count(ids: Array[Int]): Array[Array[Long]] =
    Qwen4.routingCounts = Array.fill(model.config.layers)(new Array[Long](model.config.experts))
    val state = model.newState()
    var at = 0
    while at < ids.length do
      val m = math.min(1000, ids.length - at)
      Scope(new Scope)(model.logits(ints(ids.slice(at, at + m), 1, m), state).eval())
      at += m
    state.close()
    val c = Qwen4.routingCounts.nn
    Qwen4.routingCounts = null
    c
  val samples = domains.map { d =>
    val all = tokens(d)
    println(s"$d: ${all.length} tokens available")
    val a = all.slice(0, n)
    val b = all.slice(all.length / 2, all.length / 2 + n)
    d -> (count(a), count(b))
  }.toMap
  val layers = model.config.layers
  val e = model.config.experts
  def dist(c: Array[Long]): Array[Double] = { val s = c.sum.toDouble; c.map(_ / s) }
  def js(p: Array[Double], q: Array[Double]): Double =
    val m = p.zip(q).map((x, y) => (x + y) / 2)
    def kl(a: Array[Double]) = a.zip(m).map((x, y) => if x > 0 then x * math.log(x / y) / math.log(2) else 0.0).sum
    (kl(p) + kl(q)) / 2
  def meanJs(x: Array[Array[Long]], y: Array[Array[Long]]): Double =
    (0 until layers).map(l => js(dist(x(l)), dist(y(l)))).sum / layers
  println(f"\nJensen-Shannon (bits, 0..1) between expert distributions, mean over $layers layers")
  println("same domain, two samples (noise): " + domains.map(d => f"$d ${meanJs(samples(d)._1, samples(d)._2)}%.3f").mkString("  "))
  println("different domains (sample A vs sample B):")
  for x <- domains; y <- domains if x < y do println(f"  $x%-4s vs $y%-4s ${meanJs(samples(x)._1, samples(y)._2)}%.3f")
  // coverage: the top quarter of experts by the domain's sample A, on sample B of each domain
  def top(c: Array[Long]): Set[Int] = c.indices.sortBy(-c(_)).take(e / 4).toSet
  println(f"\ncoverage of picks by the top quarter (${e / 4} of $e) experts of a domain's sample A (uniform would be 0.25):")
  println("            on: " + domains.map(d => f"$d%-6s").mkString(" "))
  for x <- domains do
    val cov = domains.map { y =>
      (0 until layers).map { l =>
        val set = top(samples(x)._1(l)); val c = samples(y)._2(l)
        c.indices.filter(set.contains).map(c(_)).sum.toDouble / c.sum
      }.sum / layers
    }
    println(f"  top of $x%-4s " + cov.map(v => f"$v%.2f  ").mkString(" "))
  // layers: where do domains differ most
  val perLayer = (0 until layers).map(l => domains.flatMap(x => domains.filter(_ > x).map(y => js(dist(samples(x)._1(l)), dist(samples(y)._2(l))))).sum / 6)
  println("layers by domain divergence (layer:js): " + perLayer.zipWithIndex.sortBy(-_._1).take(8).map((v, l) => f"$l:$v%.2f").mkString(" "))
  // A SHALLOW PROBE: the first two domains' top quarter of experts kept, the rest never picked (`prune`); the loss (nats
  // a token) on every domain's held-out text before and after. A deep check (tasks, fine-tuning after the cut) is later
  val probe = 1200
  def nll(ids: Array[Int]): Double =
    val state = model.newState()
    var at = 0; var sum = 0.0; var cnt = 0
    while at < probe - 1 do
      val m = math.min(300, probe - 1 - at)
      Scope(new Scope) {
        val lg = model.logitsAll(ints(ids.slice(at, at + m), 1, m), state).eval()
        val v = lg.dim(2)
        val f = astype(lg, Dtype.Float32).eval().toFloats
        for j <- 0 until m do
          val row = j * v
          var mx = Float.NegativeInfinity; var i = 0
          while i < v do { if f(row + i) > mx then mx = f(row + i); i += 1 }
          var z = 0.0; i = 0
          while i < v do { z += math.exp(f(row + i) - mx); i += 1 }
          sum += math.log(z) + mx - f(row + ids(at + j + 1)); cnt += 1
      }
      at += m
    state.close()
    sum / cnt
  val held = domains.map { d => val t = tokens(d); d -> t.slice(t.length / 2 + n, t.length / 2 + n + probe + 1) }.toMap
  val before = domains.map(d => d -> nll(held(d))).toMap
  println("\nloss a token, all experts : " + domains.map(d => f"$d ${before(d)}%.2f").mkString("  "))
  for keep <- domains.take(2) do
    val dropped = (0 until layers).map { l =>
      val k = top(samples(keep)._1(l))
      l -> (0 until e).filterNot(k.contains).toArray
    }.toMap
    model.prune(dropped)
    println(f"loss a token, only the top quarter of $keep%-4s: " + domains.map(d => f"$d ${nll(held(d))}%.2f").mkString("  "))
  model.prune(Map.empty)
  model.close()
