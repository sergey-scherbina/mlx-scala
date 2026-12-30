package mlx.llm

import mlx.*
import mlx.Mlx.*

/** A PICTURE IN A SEQUENCE: its tokens from `at` on, `rows` × `cols` of them (the tower's merged grid), each at the
 * rotary position (base, base + row, base + col); `features` the vectors that stand in place of their embeddings
 * until the prompt has been read (then dropped: positions are all a later token needs) */
final case class Span(at: Int, rows: Int, cols: Int, base: Int, features: Arr | Null):
  def count: Int = rows * cols
  def end: Int = at + count
  /** the position of the text token after it: one past its largest */
  def after: Int = base + math.max(rows, cols)

/**
 * A SEQUENCE'S PICTURES, and so every token's rotary position (M-RoPE, as Qwen-VL's `get_rope_index`): a text token
 * at index i stands at (p, p, p), p = i + the shift the pictures before it left; a picture's token at (base, base +
 * row, base + col), base being where its first token would have stood as text. With no picture every position is
 * its index: the model as it was.
 */
final class Places:
  @volatile var spans: Vector[Span] = Vector.empty
  def isEmpty: Boolean = spans.isEmpty

  /** the shift of a text token at index i: what the pictures ended before it left (0 before any) */
  def shift(i: Int): Int = spans.filter(_.end <= i).lastOption.fold(0)(s => s.after - s.end)

  /** a picture of `rows` × `cols` tokens from index `at` on: its base where its first token would stand as text */
  def add(at: Int, rows: Int, cols: Int, features: Arr | Null): Span =
    require(spans.forall(_.end <= at), s"a picture at $at before one already placed")
    val s = Span(at, rows, cols, at + shift(at), features)
    spans = spans :+ s
    s

  /** the (t, h, w) position of the token at index i */
  def at(i: Int): (Int, Int, Int) = spans.find(s => i >= s.at && i < s.end) match
    case Some(s) => val k = i - s.at; (s.base, s.base + k / s.cols, s.base + k % s.cols)
    case None => val p = i + shift(i); (p, p, p)

  /** the one shift of the tokens from..from+n when none of them is a picture's and no picture ends among them */
  def plain(from: Int, n: Int): Option[Int] =
    if spans.exists(s => s.at < from + n && s.end > from) then None
    else
      val d = shift(from)
      if shift(from + n - 1) == d then Some(d) else None

  /** the positions of the tokens from..from+n, (t, h, w) each, one after another */
  def positions(from: Int, n: Int): Array[Int] =
    val out = new Array[Int](3 * n)
    for k <- 0 until n do
      val (t, h, w) = at(from + k)
      out(3 * k) = t; out(3 * k + 1) = h; out(3 * k + 2) = w
    out

  /** the features no longer needed: the prompt has been read past them */
  def readPast(len: Int, owner: Scope): Unit =
    spans = spans.map { s =>
      if s.features != null && s.end <= len then { owner.release(s.features.nn); s.copy(features = null) } else s }

object Places:
  /** the selector of each rotary frequency: which of (t, h, w) drives it — interleaved, as Qwen-VL's `mrope_section`
   * [11, 11, 10]: 1, 4, 7, … the row, 2, 5, 8, … the column, the rest time */
  def selector(section: Vector[Int], freqs: Int): Array[Int] =
    val sel = new Array[Int](freqs)
    for (axis, off) <- Seq(1 -> 1, 2 -> 2) if section.length > axis do
      var i = off
      while i < math.min(section(axis) * 3, freqs) do { sel(i) = axis; i += 3 }
    sel

  /**
   * ROTARY BY EXPLICIT POSITIONS ([1, heads, n, d], the first `dims` rotated as MLX's non-traditional rope: the
   * halves of them in pairs): frequency j turns by the position its selector names. With t = h = w it is MLX's rope
   * at those positions.
   */
  def rope(x: Arr, positions: Array[Int], dims: Int, base: Float, selector: Array[Int])(using s: Scope): Arr =
    val sh = x.shape; val n = sh(2); val d = sh(3); val half = dims / 2
    val cs = new Array[Float](n * half); val sn = new Array[Float](n * half)
    for k <- 0 until n; j <- 0 until half do
      val inv = math.pow(base.toDouble, -j.toDouble / half).toFloat
      val a = positions(3 * k + selector(j)) * inv
      cs(k * half + j) = math.cos(a).toFloat; sn(k * half + j) = math.sin(a).toFloat
    val cos = floats(cs, 1, 1, n, half); val sin = floats(sn, 1, 1, n, half)
    val f = astype(x, Dtype.Float32)
    def part(from: Int, until: Int) = slice(f, Seq(0, 0, 0, from), Seq(sh(0), sh(1), n, until))
    val x1 = part(0, half); val x2 = part(half, dims)
    val r1 = subtract(multiply(x1, cos), multiply(x2, sin)); val r2 = add(multiply(x1, sin), multiply(x2, cos))
    val turned = if dims < d then Seq(r1, r2, part(dims, d)) else Seq(r1, r2)
    astype(concatenate(turned, 3), x.dtype)
