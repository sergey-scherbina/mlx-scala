package mlx.llm

import mlx.*
import mlx.Mlx.*

/** A CHUNK ADDED TO A LONG CONTEXT, two ways, one array [1, 2, positions, 256], no model: joined into a new array, as
 * `LongKv.add` does, or written into a buffer with room to spare, the old handle let go before the write is computed
 * (MLX then writes in place). By turns. `sbt "llmJVM/Test/runMain mlx.llm.inPlaceBench"` */
@main def inPlaceBench(): Unit =
  Mlx.setCacheLimit(250_000_000L)  // as the gateway with Qwen4
  val n = 512
  for depth <- Seq(30000, 100000) do
    val keep = new Scope
    def made(len: Int): Arr = Scope(keep)(contiguous(zeros(Seq(1, 2, len, 256), Dtype.BFloat16)).eval())
    def chunk(v: Float)(using Scope) = astype(add(zeros(Seq(1, 2, n, 256), Dtype.Float32), scalar(v)), Dtype.BFloat16)
    var joined = made(depth)
    var roomy = made(depth + 20 * n)
    var at = depth
    val (a, b) = (Vector.newBuilder[Double], Vector.newBuilder[Double])
    for i <- 0 until 16 do
      val t0 = System.nanoTime()
      val j = Scope(keep)(concatenate(Seq(joined, chunk(i + 1f)), 2).eval())
      keep.release(joined); joined = j
      val t1 = System.nanoTime()
      val r = Scope(keep)(sliceUpdate(roomy, chunk(i + 1f), Seq(0, 0, at, 0), Seq(1, 2, at + n, 256)))
      keep.release(roomy); roomy = r.eval(); at += n
      val t2 = System.nanoTime()
      if i > 2 then { a += (t1 - t0) / 1e6; b += (t2 - t1) / 1e6 }
    def mid(xs: Vector[Double]) = xs.sorted.apply(xs.length / 2)
    val same = Scope(keep) {
      val d = subtract(joined, slice(roomy, Seq(0, 0, 0, 0), Seq(1, 2, at, 256)))
      sum(reshape(astype(multiply(d, d), Dtype.Float32), 2 * at * 256), 0).eval()
    }.toFloats.head
    println(f"depth $depth%6d: joined ${mid(a.result())}%.2f ms, in place ${mid(b.result())}%.2f ms an array; " +
      s"they differ by $same")
    keep.close()
