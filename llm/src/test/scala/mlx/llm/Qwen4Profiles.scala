package mlx.llm

import mlx.*
import mlx.Mlx.*
import java.nio.file.*
import scala.jdk.CollectionConverters.*

/** STAGE 1 of specs/knowledge-construction.md §6: the profiles of many domains, several samples each. Samples are
 * counted once and kept in /tmp/dom2/counts (a stopped run goes on from there); then: the noise floor (even vs odd
 * samples of one domain), the footprint (how many experts cover 80% of a domain), the distance matrix, the tree
 * (average linkage on Jensen-Shannon), the trunk (experts every domain's core holds). Corpora: /tmp/dom2/<name>.txt */
@main def qwen4Profiles(samples: Int, n: Int): Unit =
  val dir0 = Paths.get("/tmp/dom2"); val cdir = dir0.resolve("counts"); Files.createDirectories(cdir)
  val names = sys.env.get("DOMAINS").map(_.split(",").toVector).getOrElse(
    Files.list(dir0).iterator.asScala.map(_.getFileName.toString).filter(_.endsWith(".txt")).map(_.stripSuffix(".txt"))
      .filter(_ != "matrix").toVector.sorted)
  val layers = 40; val e = 256
  def counted(d: String, i: Int): Path = cdir.resolve(s"$d-$i.txt")
  val todo = for d <- names; i <- 0 until samples if !Files.exists(counted(d, i)) yield (d, i)
  if todo.nonEmpty then
    val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
    val chat = Chat.load(dir)
    val model = Model.load(dir, mapped = true).asInstanceOf[Qwen4]
    val tokens = scala.collection.mutable.Map.empty[String, Array[Int]]
    for (d, i) <- todo do
      val all = tokens.getOrElseUpdate(d, chat.tokenizer.encode(String(Files.readAllBytes(dir0.resolve(s"$d.txt")), "UTF-8")))
      val stride = math.max(n, (all.length - n) / math.max(1, samples - 1))
      val from = math.min(i * stride, math.max(0, all.length - n))
      val ids = all.slice(from, from + n)
      Qwen4.routingCounts = Array.fill(layers)(new Array[Long](e))
      val state = model.newState()
      var at = 0
      while at < ids.length do
        val m = math.min(1000, ids.length - at)
        Scope(new Scope)(model.logits(ints(ids.slice(at, at + m), 1, m), state).eval())
        at += m
      state.close()
      val c = Qwen4.routingCounts.nn; Qwen4.routingCounts = null
      Files.writeString(counted(d, i), c.map(_.mkString(" ")).mkString("\n"))
      println(s"counted $d sample $i (${ids.length} tokens of ${all.length})")
    model.close()
  def load(d: String, i: Int): Array[Array[Long]] =
    Files.readAllLines(counted(d, i)).asScala.map(_.split(' ').map(_.toLong)).toArray
  val data = names.map(d => d -> (0 until samples).map(load(d, _)).toVector).toMap
  def sum(xs: Seq[Array[Array[Long]]]): Array[Array[Long]] =
    Array.tabulate(layers)(l => Array.tabulate(e)(x => xs.map(_(l)(x)).sum))
  def dist(c: Array[Long]): Array[Double] = { val s = c.sum.toDouble; c.map(_ / s) }
  def js(p: Array[Double], q: Array[Double]): Double =
    val m = p.zip(q).map((x, y) => (x + y) / 2)
    def kl(a: Array[Double]) = a.zip(m).map((x, y) => if x > 0 then x * math.log(x / y) / math.log(2) else 0.0).sum
    (kl(p) + kl(q)) / 2
  def meanJs(x: Array[Array[Long]], y: Array[Array[Long]]): Double = (0 until layers).map(l => js(dist(x(l)), dist(y(l)))).sum / layers
  val even = names.map(d => d -> sum(data(d).zipWithIndex.collect { case (c, i) if i % 2 == 0 => c })).toMap
  val odd = names.map(d => d -> sum(data(d).zipWithIndex.collect { case (c, i) if i % 2 == 1 => c })).toMap
  val whole = names.map(d => d -> sum(data(d))).toMap
  println(f"\n== per domain: noise (even vs odd samples), footprint = experts covering 80%% / 90%% of picks, share of 256")
  def footprint(c: Array[Array[Long]], alpha: Double): Double =
    (0 until layers).map { l =>
      val s = c(l).sorted.reverse; val tot = s.sum.toDouble
      var acc = 0.0; var k = 0
      while acc < alpha * tot && k < e do { acc += s(k); k += 1 }
      k.toDouble / e
    }.sum / layers
  for d <- names do println(f"  $d%-9s noise ${meanJs(even(d), odd(d))}%.3f   footprint80 ${footprint(whole(d), 0.8)}%.2f  footprint90 ${footprint(whole(d), 0.9)}%.2f")
  // distance: even samples of one against odd of the other (the same domain's value is the noise)
  val dm = names.map(a => names.map(b => meanJs(even(a), odd(b))))
  val out = StringBuilder("domain," + names.mkString(",") + "\n")
  for (a, i) <- names.zipWithIndex do out.append(a + "," + dm(i).map(v => f"$v%.3f").mkString(",") + "\n")
  Files.writeString(dir0.resolve("matrix.csv"), out.toString)
  println("\n== nearest domains (excluding itself), distance")
  for (a, i) <- names.zipWithIndex do
    val near = names.indices.filter(_ != i).sortBy(dm(i)(_)).take(3).map(j => f"${names(j)} ${dm(i)(j)}%.2f")
    println(f"  $a%-9s " + near.mkString("   "))
  // average-linkage tree on the symmetrised distances
  val sym = (i: Int, j: Int) => (dm(i)(j) + dm(j)(i)) / 2
  var clusters = names.indices.map(i => (Vector(i), names(i))).toVector
  println("\n== tree (average linkage; the number is the height of the merge)")
  while clusters.length > 1 do
    var best = (0, 1, Double.MaxValue)
    for a <- clusters.indices; b <- a + 1 until clusters.length do
      val ds = for x <- clusters(a)._1; y <- clusters(b)._1 yield sym(x, y)
      val avg = ds.sum / ds.length
      if avg < best._3 then best = (a, b, avg)
    val (a, b, h) = best
    val merged = (clusters(a)._1 ++ clusters(b)._1, f"(${clusters(a)._2} + ${clusters(b)._2} @${h}%.2f)")
    clusters = clusters.zipWithIndex.collect { case (c, i) if i != a && i != b => c } :+ merged
  println("  " + clusters.head._2)
  // trunk: experts in EVERY domain's 80% core, and in at least one
  def core(c: Array[Long], alpha: Double): Set[Int] =
    val idx = c.indices.sortBy(-c(_)); val tot = c.sum.toDouble
    var acc = 0.0; var k = 0
    while acc < alpha * tot && k < e do { acc += c(idx(k)); k += 1 }
    idx.take(k).toSet
  val cores = names.map(d => d -> (0 until layers).map(l => core(whole(d)(l), 0.8))).toMap
  val inAll = (0 until layers).map(l => names.map(cores(_)(l)).reduce(_ intersect _).size).sum.toDouble / layers
  val inAny = (0 until layers).map(l => names.map(cores(_)(l)).reduce(_ union _).size).sum.toDouble / layers
  val inHalf = (0 until layers).map(l => (0 until e).count(x => names.count(cores(_)(l).contains(x)) >= names.length / 2)).sum.toDouble / layers
  println(f"\n== trunk at 80%% cores, per layer of $e experts: in every domain's core $inAll%.1f, in at least half of them $inHalf%.1f, in any $inAny%.1f")
