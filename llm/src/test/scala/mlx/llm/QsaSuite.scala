package mlx.llm

import mlx.*
import mlx.Mlx.*

/** THE FUSED SPARSE ATTENTION (Qsa) against the dense masked attention over the same selection: each query's selected
 * blocks (with sentinels) and its incomplete last block, causal. No model: random tensors of Qwen4's shape. */
class QsaSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(5, "min")
  Mlx.init()

  private val heads = 16
  private val kvHeads = 2
  private val d = 256
  private val ratio = 4
  private val topk = 128

  private def one(len: Int, n: Int, seed: Long, g: Int): Unit =
    given s: Scope = new Scope
    val rnd = new scala.util.Random(seed)
    def noise(shape: Int*): Arr =
      astype(floats(Array.fill(shape.product)(rnd.nextGaussian.toFloat), shape*), Dtype.BFloat16)
    val q = noise(1, heads, n, d)
    val k = noise(1, kvHeads, len, d)
    val v = noise(1, kvHeads, len, d)
    // each query ends somewhere in the last n tokens; its blocks are distinct and sorted, some sentinels at the end
    val ends = Array.tabulate(n)(j => len - n + j + 1)
    val blocks = Array.fill(n * topk)(-1)
    for j <- 0 until n do
      val complete = ends(j) / ratio
      val chosen = rnd.shuffle((0 until complete).toList).take(topk - 3).sorted
      (chosen ++ List(-1, -1, -1)).zipWithIndex.foreach((b, i) => blocks(j * topk + i) = b)
    // the reference selection as a dense mask: a selected block or the incomplete block before the query's end
    val mask = Array.fill(n * len)(0f)
    for j <- 0 until n do
      val selected = (0 until topk).map(i => blocks(j * topk + i)).filter(_ >= 0).toSet
      val tail = (ends(j) / ratio) * ratio
      for p <- 0 until ends(j) do if selected.contains(p / ratio) || p >= tail then mask(j * len + p) = 1f
    val scale = (1.0 / math.sqrt(d)).toFloat
    val ref = attentionMasked(q, k, v, scale, greater(floats(mask, 1, 1, n, len), scalar(0.5f)))
    val out = Qsa.attention(q, k, v, ints(blocks, 1, n, topk), ints(ends, 1, n), scale, ratio, headsPerGroup = g)
    // the same keys and values in buffers with room past them, anything in it: the same bits
    def roomy(a: Arr) = concatenate(Seq(a, noise(1, kvHeads, 77, d)), 2)
    val out2 = Qsa.attention(q, roomy(k), roomy(v), ints(blocks, 1, n, topk), ints(ends, 1, n), scale, ratio,
      headsPerGroup = g, length = len)
    out.eval(); ref.eval(); out2.eval()
    assert(out.toFloats.sameElements(out2.toFloats), s"len $len n $n g $g: another answer with room past the keys")
    val a = out.toFloats
    val b = ref.toFloats
    assertEquals(a.length, b.length)
    val maxd = a.indices.map(i => math.abs(a(i) - b(i))).max
    val maxv = b.map(math.abs).max
    assert(maxd <= 0.02f * math.max(1f, maxv), s"len $len n $n g $g: max difference $maxd, values up to $maxv")
    s.close()

  test("the kernel equals the dense masked attention over the same blocks"):
    for g <- Seq(1, 2, 4) do
      one(len = 4096, n = 8, seed = 7, g)
      one(len = 1024, n = 16, seed = 11, g)
      one(len = 2052, n = 5, seed = 13, g)   // a query whose end is an exact block multiple: no tail
