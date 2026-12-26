package mlx.llm

import mlx.*
import mlx.Mlx.*

/** HOW EXACT the two sparse attentions are, no model: the fused kernel (`Qsa`) and the gathered keys in bfloat16, each
 * against the gathered keys in float32 over the same blocks — rms and largest error over the output's own
 * size. `sharp` makes queries look like some of their keys, as a trained head's do */
@main def exactBench(len: Int, n: Int): Unit =
  Mlx.init()
  given Scope = new Scope
  val topk = 512
  for sharp <- Seq(0f, 0.3f, 1f, 3f) do
    val rnd = new java.util.Random(7)
    def noise(shape: Int*) = floats(Array.fill(shape.product)(rnd.nextGaussian().toFloat), shape*)
    val k = noise(1, 2, len, 256)
    val v = noise(1, 2, len, 256)
    val most = (len - n) / 4
    val picks = Array.tabulate(n)(i => new java.util.Random(i).ints(0, most).distinct().limit(topk).toArray)
    // each query leans to one of its own keys
    val lean = ints(Array.tabulate(n)(i => picks(i)(i % topk) * 4 + i % 4), n)
    val near = reshape(take(k, lean, 2), 1, 2, 1, n, 256)
    val q = add(noise(1, 16, n, 256), multiply(scalar(sharp),
      reshape(multiply(near, floats(Array.fill(8)(1f), 1, 1, 8, 1, 1)), 1, 16, n, 256)))
    val ends = Array.tabulate(n)(j => len - n + j + 1)
    def gather(t: Dtype): Arr =
      val m = topk * 4 + 3
      val at = ints(picks.zip(ends).flatMap((p, e) => p.flatMap(b => (0 until 4).map(b * 4 + _)) ++
        (0 until 3).map(i => math.min(len - 1, e / 4 * 4 + i))), n * m)
      val ok = greater(ints(ends.flatMap(e => Array.fill(topk * 4)(1) ++
        (0 until 3).map(i => if e / 4 * 4 + i < e then 1 else 0)), n, 1, 1, m), int(0))
      def of(a: Arr) = transpose(reshape(take(astype(a, t), at, 2), 2, n, m, 256), 1, 0, 2, 3)
      transpose(Mlx.attentionMasked(transpose(astype(q, t), 2, 1, 0, 3), of(k), of(v), 0.0625f, ok), 2, 1, 0, 3)
    val half = Dtype.BFloat16
    val truth = gather(Dtype.Float32).toFloats
    def off(name: String, a: Arr): Unit =
      val x = astype(a, Dtype.Float32).toFloats
      val size = math.sqrt(truth.map(t => t.toDouble * t).sum / truth.length)
      val d = x.zip(truth).map((a, b) => math.abs(a - b).toDouble)
      val rms = math.sqrt(d.map(e => e * e).sum / d.length) / size
      println(f"sharp $sharp, $name: rms $rms%.5f, largest ${d.max / size}%.4f")
    off("the kernel", Qsa.attention(astype(q, half), astype(k, half), astype(v, half),
      ints(picks.flatten, 1, n, topk), ints(ends, 1, n), 0.0625f, 4, headsPerGroup = 2))
    off("gathered  ", gather(half))
