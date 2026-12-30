package mlx.llm

import mlx.*
import mlx.Mlx.*

class PlanesSuite extends munit.FunSuite:
  private val (e, rows, cols) = (5, 8, 128)
  private def weights(using Scope): Arr =
    val rnd = scala.util.Random(11)
    floats(Array.fill(e * rows * cols)(rnd.nextGaussian().toFloat), e, rows, cols)
  private def flat(a: Arr)(using Scope): Array[Float] = contiguous(astype(a, Dtype.Float32)).toFloats
  private def error(a: Array[Float], b: Array[Float]): Double =
    a.indices.map(i => math.pow(a(i) - b(i), 2)).sum / a.length

  test("the high bits of every code, cell by cell; the matrices taken two at a time or all at once"):
    Mlx.init()
    given Scope = new Scope
    for (width, keep) <- Seq((4, 2), (8, 4), (8, 2)) do
      val (w, s, b) = quantize(weights, 64, width)
      val codes = flat(dequantize(w, floats(Array.fill(e * rows * 2)(1f), e, rows, 2),
        floats(Array.fill(e * rows * 2)(0f), e, rows, 2), 64, width))
      val (ss, bs) = (flat(s), flat(b))
      val cut = 1 << (width - keep)
      val want = codes.indices.map { i =>
        val g = i / 64
        (codes(i).toInt / cut * cut + (cut - 1) / 2f) * ss(g) + bs(g) }
      for at <- Seq(2, 16) do
        val (w2, s2, b2) = Planes.top(w, s, b, 64, width, keep, at)
        assertEquals(w2.shape.toList, List(e, rows, cols * keep / 32))
        val got = flat(dequantize(w2, s2, b2, 64, keep))
        assert(got.indices.forall(i => math.abs(got(i) - want(i)) < 1e-5), s"$width -> $keep, $at at a time")

  test("nearer to the weights than quantizing them again at 2 bits, and it multiplies as any 2-bit matrix"):
    Mlx.init()
    given Scope = new Scope
    val (w, s, b) = quantize(astype(weights, Dtype.BFloat16), 64, 4)
    val dense = dequantize(w, s, b, 64, 4)
    val (w2, s2, b2) = Planes.top(w, s, b, 64, 4, 2)
    assertEquals(s2.dtype, Dtype.BFloat16)
    val (wq, sq, bq) = quantize(dense, 64, 2)
    val (planes, again) = (error(flat(dequantize(w2, s2, b2, 64, 2)), flat(dense)),
      error(flat(dequantize(wq, sq, bq, 64, 2)), flat(dense)))
    assert(planes < again * 0.9, s"$planes against $again")
    val x = floats(Array.tabulate(e * cols)(i => math.sin(i.toDouble).toFloat), e, 1, cols)
    val one = flat(quantizedMatmul(x, w2, astype(s2, Dtype.Float32), astype(b2, Dtype.Float32), true, 64, 2))
    val two = flat(matmul(x, transpose(astype(dequantize(w2, s2, b2, 64, 2), Dtype.Float32), 0, 2, 1)))
    assert(one.indices.forall(i => math.abs(one(i) - two(i)) < 2e-2), "the product")
