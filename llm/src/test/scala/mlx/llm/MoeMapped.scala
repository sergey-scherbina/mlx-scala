package mlx.llm

import java.nio.file.Path
import mlx.*
import mlx.Mlx.*

/** ONE LAYER'S EXPERTS OF QWEN4, its own weights: the three products of a chunk of `n` tokens on the arrays mapped from
 * the file (as the model has them) and on a copy in MLX's memory (0.45 GB), alternated; one evaluation a layer, as
 * the model's pass has them; then on `layers` mapped layers in turn, as a pass goes. `dir`: the model's */
@main def moeMapped(dir: String, n: Int, layer: Int, layers: Int): Unit =
  Mlx.init()
  given hold: Scope = new Scope
  val (experts, k, d) = (256, 8, 2048)
  def prefix(l: Int) = s"language_model.model.layers.$l.mlp.switch_mlp."
  val wanted = (layer until layer + layers).map(prefix)
  def mine(name: String) = wanted.exists(name.startsWith)
  val all = SafeTensors.shards(Path.of(dir)).filter(f => SafeTensors.header(f).tensors.exists(t => mine(t._1)))
    .flatMap(f => SafeTensors.map(f).filter(t => mine(t._1))).toMap
  type Q = (Arr, Arr, Arr)
  def of(l: Int) = Vector("gate_proj", "up_proj", "down_proj").map { m =>
    val p = prefix(l) + m
    (all(s"$p.weight"), all(s"$p.scales"), all(s"$p.biases")) }
  val each = (layer until layer + layers).toVector.map(of)
  val mapped = each(0)
  def copy(a: Arr) = { val h = a.dim(0) / 2; concatenate(Seq(slice(a, Seq(0, 0, 0), Seq(h, a.dim(1), a.dim(2))),
    slice(a, Seq(h, 0, 0), Seq(a.dim(0), a.dim(1), a.dim(2)))), 0).eval() }
  val copied = mapped.map((a, b, c) => (copy(a), copy(b), copy(c)))
  val bits = mapped(0)._1.dim(2) * 32 / d
  val rnd = new java.util.Random(1)
  val x = astype(floats(Array.fill(n * d)(rnd.nextGaussian().toFloat), 1, n, d), Dtype.BFloat16).eval()
  val picks = Array.fill(n)(Iterator.continually((math.abs(rnd.nextGaussian()) * 90).toInt).filter(_ < experts)
    .distinct.take(k).toArray).flatten
  val flat = astype(ints(picks, n * k), Dtype.UInt32).eval()
  def pass(w: Vector[Q])(using Scope): Arr =
    val o = argsort(flat, 0)
    val r = take(reshape(x, n, 1, d), floorDivide(o, astype(int(k), o.dtype)), 0)
    val i = take(flat, o, 0)
    def on(q: Q, v: Arr) = gatherQmm(v, q._1, q._2, q._3, i, transpose = true, 64, bits, true)
    on(w(2), swiglu(on(w(0), r), on(w(1), r)))
  def ms(w: Vector[Q]): Double =
    val t = System.nanoTime()
    Scope(hold) { pass(w).eval(); () }
    (System.nanoTime() - t) / 1e6
  for round <- 1 to 4 do
    val (a, b) = (Vector.fill(20)(ms(mapped)).sorted, Vector.fill(20)(ms(copied)).sorted)
    println(f"round $round: mapped ${a(10)}%.2f ms (best ${a(0)}%.2f), copied ${b(10)}%.2f ms (best ${b(0)}%.2f)")
  each.foreach(ms)
  for round <- 1 to 4 do
    val t = Vector.fill(3)(each.map(ms)).flatten.sorted
    println(f"$layers layers in turn, round $round: ${t(t.length / 2)}%.2f ms a layer (best ${t(0)}%.2f)")
  for round <- 1 to 3 do
    val t = System.nanoTime()
    Scope(hold) { evalAll(each.map(pass)); () }
    println(f"$layers layers in one evaluation: ${(System.nanoTime() - t) / 1e6 / layers}%.2f ms a layer")
