package mlx.llm

import mlx.*
import mlx.Mlx.*

/** what the per-step O(L) work of Qwen4's sparse decode costs at length n, with no model: the indexer's raw-key append
 * and its block scoring, as `Qwen4.attention` does them, against the same with the blocks kept as they are scored */
@main def qwen4DecodeOps(n: Int): Unit =
  Mlx.init()
  val d = 128
  val b = n / 4
  given hold: Scope = new Scope
  val rnd = new java.util.Random(1)
  def noise(shape: Int*): Arr = floats(Array.fill(shape.product)(rnd.nextGaussian.toFloat), shape*)
  def time(name: String)(f: Scope ?=> Arr): Unit =
    def once(): Double =
      val t = System.nanoTime()
      Scope(hold) { val r = f; r.eval(); () }
      (System.nanoTime() - t) / 1e6
    for _ <- 0 until 3 do once()
    val xs = (0 until 10).map(_ => once())
    println(f"$name%-38s ${xs.sum / xs.length}%7.2f ms")
  val raw = astype(noise(1, n, d), Dtype.BFloat16).eval()
  val blocks = astype(noise(1, 1, b, d), Dtype.BFloat16).eval()
  val blocks32 = transpose(astype(blocks, Dtype.Float32), 0, 1, 3, 2).eval()
  val fresh = astype(noise(1, 1, d), Dtype.BFloat16).eval()
  val q = noise(1, 4, 1, d).eval()
  def scores(k: Arr)(using Scope) = divide(sum(maximum(matmul(q, k), scalar(0f)), 1), scalar(11.3f))
  time("raw append (concat)")(concatenate(Seq(raw, fresh), 1))
  time("blocks astype+transpose")(transpose(astype(blocks, Dtype.Float32), 0, 1, 3, 2))
  time("scores, blocks converted each step")(scores(transpose(astype(blocks, Dtype.Float32), 0, 1, 3, 2)))
  time("scores, blocks kept float32")(scores(blocks32))
  time("scores + argpartition (kept)")(slice(argpartition(scores(blocks32), b - 512, -1), Seq(0, 0, b - 512), Seq(1, 1, b)))

/** a prefill chunk of c queries at context n: the masked attention over all n keys (as `sparseMask` + `attentionMasked`)
 * against each query's own 2051 keys gathered (queries as a batch) */
@main def qwen4ChunkOps(n: Int, c: Int): Unit =
  Mlx.init()
  given hold: Scope = new Scope
  val rnd = new java.util.Random(1)
  def noise(shape: Int*): Arr = astype(floats(Array.fill(shape.product)(rnd.nextGaussian.toFloat), shape*), Dtype.BFloat16).eval()
  def time(name: String)(f: Scope ?=> Arr): Unit =
    def once(): Double =
      val t = System.nanoTime()
      Scope(hold) { val r = f; r.eval(); () }
      (System.nanoTime() - t) / 1e6
    once()
    val xs = (0 until 3).map(_ => once())
    println(f"$name%-40s ${xs.sum / xs.length}%8.1f ms")
  val q = noise(1, 16, c, 256)
  val k = noise(1, 2, n, 256)
  val v = noise(1, 2, n, 256)
  val mask = floats(Array.tabulate(c * n)(i => if (i % 7 == 0) 1f else 0f), 1, 1, c, n)
  time("masked sdpa over all keys")(attentionMasked(q, k, v, 0.0625f, greater(mask, scalar(0.5f))))
  val m = 2051
  val at = ints(Array.tabulate(c * m)(i => (i * 37) % n), c * m)
  val qb = transpose(q, 2, 1, 0, 3)                                   // [c, 16, 1, 256]
  def gather(t: Arr)(using Scope) = transpose(reshape(take(t, at, 2), 1, 2, c, m, 256), 2, 1, 0, 3) // wrong layout ok for cost
  time("gather keys+values per query")({ val kk = take(k, at, 2); val vv = take(v, at, 2); add(sum(kk, 2), sum(vv, 2)) })
  val kg = reshape(take(k, at, 2), 2, c, m, 256)
  val vg = reshape(take(v, at, 2), 2, c, m, 256)
  val kb = transpose(kg, 1, 0, 2, 3).eval(); val vb = transpose(vg, 1, 0, 2, 3).eval() // [c, 2, m, 256]
  val vmask = greater(floats(Array.tabulate(c * m)(i => if (i % 2051 < 2048 || i % 3 == 0) 1f else 0f), c, 1, 1, m), scalar(0.5f))
  time("batched sdpa on gathered (c as batch)")(attentionMasked(qb, kb, vb, 0.0625f, vmask))
