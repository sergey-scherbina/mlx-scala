package mlx.llm

import mlx.*
import mlx.Mlx.*

/**
 * A QUANTIZED MATRIX AS ITS BITS: a 4-bit code is 8 b3 + 4 b2 + 2 b1 + b0, so the matrix is four matrices of one bit
 * added up, and a product with it is their four products added up — exactly, a product being linear. Keeping the high
 * ones only is a narrower matrix of the same format: the codes cut from the right, the scale as many times wider, the
 * bias moved to the middle of what was cut.
 *
 * Against quantizing again (`quantize` of the dense weights) this errs less: MLX puts the ends of its grid on the
 * group's least and greatest values, so a quarter of the 2-bit grid lies outside the bulk; the cut codes' cells tile
 * the range. On Qwen4's experts the error is 12-14 % of the weights' energy against 15-17 (2026-12-30).
 */
object Planes:
  /** the `keep` high bits of `width`-bit codes packed in uint32 (`w` [E, rows, words], `scales` and `biases` [E, rows,
   * groups]); the matrices taken `at` a time, for the codes are numbers of 32 bits on the way */
  def top(w: Arr, scales: Arr, biases: Arr, group: Int, width: Int, keep: Int, at: Int = 16)(using s: Scope)
      : (Arr, Arr, Arr) =
    require(Set(2, 4)(keep) && Set(4, 8)(width) && keep < width, s"$keep high bits of $width")
    val cut = 1 << (width - keep)
    val word = 32 / keep
    val (e, rows, groups) = (w.dim(0), w.dim(1), scales.dim(2))
    val parts = (0 until e by at).map { from =>
      val inner = new Scope
      try
        given Scope = inner
        val to = math.min(e, from + at)
        val part = slice(w, Seq(from, 0, 0), Seq(to, rows, w.dim(2)))
        val (one, zero) = (Array.fill((to - from) * rows * groups)(1f), Array.fill((to - from) * rows * groups)(0f))
        // the codes themselves: the weights read back at scale 1 and bias 0
        val codes = dequantize(part, floats(one, to - from, rows, groups), floats(zero, to - from, rows, groups), group,
          width)
        val high = astype(floorDivide(codes, scalar(cut.toFloat)), Dtype.UInt32)
        val places = astype(ints(Array.tabulate(word)(i => 1 << (i * keep)), word), Dtype.UInt32)
        val packed = sum(multiply(reshape(high, to - from, rows, groups * group / word, word), places), 3)
        evalAll(Seq(packed))
        packed.moveTo(s)
      finally inner.close()
    }
    val t = scales.dtype
    val wide = astype(multiply(astype(scales, Dtype.Float32), scalar(cut.toFloat)), t)
    val middle = astype(add(astype(biases, Dtype.Float32),
      multiply(astype(scales, Dtype.Float32), scalar((cut - 1) / 2f))), t)
    val out = (if parts.length == 1 then parts.head else concatenate(parts, 0), wide, middle)
    evalAll(Seq(out._1, out._2, out._3))
    out
