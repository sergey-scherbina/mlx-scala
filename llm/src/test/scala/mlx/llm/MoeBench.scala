package mlx.llm

import mlx.*
import mlx.Mlx.*

/** THE EXPERTS OF A PROMPT'S CHUNK, no model: `Qwen4.moe`'s sorted way taken apart, 8 of 256 experts a token. The
 * weights are one layer's size (0.45 GB at 4 bits); each part's time, its inputs computed, 10 to an evaluation */
@main def moeBench(n: Int, bits: Int): Unit =
  Mlx.init()
  given hold: Scope = new Scope
  val (experts, k, d, inner) = (256, 8, 2048, 512)
  val rnd = new java.util.Random(1)
  val half = Dtype.BFloat16
  def noise(shape: Int*) = floats(Array.fill(shape.product)(rnd.nextGaussian().toFloat), shape*)
  type Q = (Arr, Arr, Arr)
  def expert(in: Int, out: Int): Q =
    val one = astype(multiply(noise(out, in), scalar(0.02f)), half)
    val (w, s, b) = quantize(one, 64, bits)
    def all(a: Arr) = contiguous(concatenate(Seq.fill(experts)(expandDims(a, 0)), 0)).eval()
    (all(w), all(s), all(b))
  val (gate, up, down) = (expert(d, inner), expert(d, inner), expert(inner, d))
  val x = astype(noise(1, n, d), half).eval()
  // popular experts and rare ones, as a text's are
  val picks = Array.fill(n)(Iterator.continually((math.abs(rnd.nextGaussian()) * 90).toInt).filter(_ < experts)
    .distinct.take(k).toArray).flatten
  val inds = astype(ints(picks, 1, n, k), Dtype.UInt32).eval()
  val scores = astype(floats(Array.fill(n * k)(1f / k), 1, n, k), half).eval()
  val router = astype(noise(experts, d), half).eval()

  def time(name: String, times: Int = 10)(f: => Arr): Double =
    val ms = Vector.fill(7) {
      val outs = Vector.fill(times)(f)
      val t = System.nanoTime(); evalAll(outs); (System.nanoTime() - t) / 1e6 / times }.drop(2).sorted.apply(2)
    println(f"$name%-34s $ms%.2f ms"); ms

  val flat = reshape(inds, n * k).eval()
  val order = argsort(flat, 0).eval()
  val inverse = argsort(order, 0).eval()
  val token = floorDivide(order, astype(int(k), order.dtype)).eval()
  val rows = take(reshape(x, n, 1, d), token, 0).eval()
  val sortedIdx = take(flat, order, 0).eval()
  def at(q: Q, v: Arr, sorted: Boolean = true) =
    gatherQmm(v, q._1, q._2, q._3, sortedIdx, transpose = true, 64, bits, sorted)
  val (g, u) = (at(gate, rows).eval(), at(up, rows).eval())
  val act = swiglu(g, u).eval()
  val y = at(down, act).eval()

  time("router and the best 8") {
    val gates = softmax(matmul(x, transpose(router, 1, 0)), -1)
    slice(argpartition(gates, experts - k, -1), Seq(0, 0, experts - k), Seq(1, n, experts)) }
  time("the two sorts")(argsort(argsort(flat, 0), 0))
  time("rows taken")(take(reshape(x, n, 1, d), token, 0))
  time("gate")(at(gate, rows))
  time("up")(at(up, rows))
  time("swiglu")(swiglu(g, u))
  time("down")(at(down, act))
  time("put back in order")(take(y, inverse, 0))
  time("weighted sum")(sum(multiply(reshape(y, 1, n, k, d), expandDims(scores, -1)), -2))
  time("all of it") {
    val o = argsort(flat, 0)
    val r = take(reshape(x, n, 1, d), floorDivide(o, astype(int(k), o.dtype)), 0)
    val i = take(flat, o, 0)
    def on(q: Q, v: Arr) = gatherQmm(v, q._1, q._2, q._3, i, transpose = true, 64, bits, true)
    val z = take(on(down, swiglu(on(gate, r), on(up, r))), argsort(o, 0), 0)
    sum(multiply(reshape(z, 1, n, k, d), expandDims(scores, -1)), -2) }
  // the same products with one expert for all: what the machine does when nothing is gathered
  def first(a: Arr) = contiguous(reshape(slice(a, Seq(0, 0, 0), Seq(1, inner, a.dim(2))), inner, a.dim(2))).eval()
  val (dw, ds, db) = (first(gate._1), first(gate._2), first(gate._3))
  time("gate, one expert for all rows")(
    quantizedMatmul(reshape(rows, n * k, d), dw, ds, db, transpose = true, 64, bits))
