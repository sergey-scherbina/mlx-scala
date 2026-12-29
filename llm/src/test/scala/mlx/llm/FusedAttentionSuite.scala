package mlx.llm

import mlx.*
import mlx.Mlx.*

/** THE FUSED ATTENTION (tiles, a running softmax) says what the matrix of scores says: its output at the shapes where
 * MLX's own choice would keep the matrix, and its gradient where training kept one a layer */
class FusedAttentionSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(5, "min")
  private val rnd = new java.util.Random(3)
  private def noise(shape: Int*)(using Scope) = floats(Array.fill(shape.product)(rnd.nextGaussian.toFloat), shape*)
  private def byOps(q: Arr, k: Arr, v: Arr, scale: Float, mask: Arr)(using Scope): Arr =
    val (b, h, kv, n, d) = (q.dim(0), q.dim(1), k.dim(1), q.dim(2), q.dim(3))
    val qg = reshape(q, b, kv, h / kv, n, d)
    val s = add(multiply(matmul(qg, transpose(expandDims(k, 2), 0, 1, 2, 4, 3)), scalar(scale)), mask)
    reshape(matmul(softmax(s, -1), expandDims(v, 2)), b, h, n, d)
  private def causal(n: Int, len: Int)(using Scope) =
    floats(Array.tabulate(n * len)(i => if i % len <= len - n + i / len then 0f else -1e9f), n, len)
  private def apart(a: Arr, b: Arr)(using Scope): Double =
    val (x, y) = (astype(a, Dtype.Float32).eval().toFloats, astype(b, Dtype.Float32).eval().toFloats)
    math.sqrt(x.zip(y).map((p, r) => (p - r).toDouble * (p - r)).sum / y.map(p => p.toDouble * p).sum)

  test("head dim 256 past the limit: causal and masked, the matrix's output and not its memory"):
    given s: Scope = new Scope
    Mlx.init()
    val (n, len) = (512, 8192)
    val (q, k, v) = (noise(1, 16, n, 256).eval(), noise(1, 4, len, 256).eval(), noise(1, 4, len, 256).eval())
    val before = activeMemory
    val a = attention(q, k, v, 0.0625f, causal = true).eval()
    val fused = peakMemory - before
    val mask = causal(n, len)
    val b = attentionMasked(q, k, v, 0.0625f, mask)
    val want = byOps(q, k, v, 0.0625f, mask)
    println(f"causal ${apart(a, want)}%.2e, masked ${apart(b, want)}%.2e; peak over the inputs ${fused / 1e6}%.0f MB")
    assert(apart(a, want) < 1e-4)
    assert(apart(b, want) < 1e-4)
    assert(fused < 16L * n * len * 4 / 2, s"$fused bytes") // the matrix alone: 268 MB
    s.close()

  test("the gradient through the fused attention and the checkpointed one == through the matrix"):
    given s: Scope = new Scope
    val ps = Seq(noise(2, 8, 40, 128), noise(2, 4, 40, 128), noise(2, 4, 40, 128))
    val w = noise(2, 8, 40, 128)
    val mask = causal(40, 40)
    def grads(f: (Arr, Arr, Arr, Scope) => Arr) = valueAndGrad(ps, Seq(0, 1, 2))(as => sum(reshape(multiply(f(as(0), as(1), as(2), summon), w), -1), 0))
    val (l1, g1) = grads((q, k, v, sc) => attention(q, k, v, 0.088f, causal = true)(using sc))
    val (l2, g2) = grads((q, k, v, sc) => byOps(q, k, v, 0.088f, mask)(using sc))
    val (_, g3) = grads((q, k, v, sc) =>
      attentionCheckpointed(q, k, v, 0.088f, greater(mask, scalar(-1f)))(using sc))
    val d = g1.zip(g2).map(apart(_, _)) ++ g3.zip(g2).map(apart(_, _))
    println(s"the value ${l1.toFloats.head} ${l2.toFloats.head}, the gradients apart ${d.mkString(" ")}")
    assert(d.forall(_ < 1e-4), d)
    s.close()
