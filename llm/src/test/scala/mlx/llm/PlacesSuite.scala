package mlx.llm

import mlx.*
import mlx.Mlx.*

/** M-RoPE LAWS: with no picture every position is its index and the explicit rope is MLX's; with one, the positions
 * are mlx_vlm's `get_rope_index` (okay-desk-private/qwen4/vision/vision_ref.safetensors, if it is there) */
class PlacesSuite extends munit.FunSuite:
  val selector = Places.selector(Vector(11, 11, 10), 32)

  test("the selector interleaves: 1, 4, … the row, 2, 5, … the column, the rest time"):
    assertEquals(selector.take(9).toSeq, Seq(0, 1, 2, 0, 1, 2, 0, 1, 2))
    assertEquals(selector.count(_ == 1), 11); assertEquals(selector.count(_ == 2), 10)

  test("explicit rope at t = h = w = p is MLX's rope at offset p"):
    given Scope = new Scope
    val rnd = new scala.util.Random(7)
    val x = floats(Array.fill(2 * 5 * 256)(rnd.nextGaussian().toFloat), 1, 2, 5, 256)
    for p <- Seq(0, 3, 1000) do
      val pos = (0 until 5).flatMap(k => Seq.fill(3)(p + k)).toArray
      val ours = Places.rope(x, pos, 64, 1e7f, selector).toFloats
      val theirs = rope(x, 64, false, 1e7f, 1f, p).toFloats
      val worst = ours.indices.map(i => math.abs(ours(i) - theirs(i))).max
      assert(worst < 1e-3, s"offset $p: worst difference $worst")

  test("no picture: every token at its index, one plain shift 0"):
    val pl = Places()
    assertEquals(pl.at(17), (17, 17, 17)); assertEquals(pl.plain(0, 100), Some(0))

  test("a picture: its grid from base, the text after shifted, plain only around it"):
    val pl = Places(); pl.add(4, 15, 20, null)
    assertEquals(pl.at(4), (4, 4, 4)); assertEquals(pl.at(4 + 21), (4, 5, 5))
    assertEquals(pl.at(304), (24, 24, 24))
    assertEquals(pl.shift(304), -280)
    assertEquals(pl.plain(0, 4), Some(0)); assertEquals(pl.plain(3, 2), None)
    assertEquals(pl.plain(304, 5), Some(-280)); assertEquals(pl.plain(303, 2), None)

  test("the positions are mlx_vlm's get_rope_index"):
    val ref = java.nio.file.Path.of(sys.props("user.home"),
      "work/my/okay-desk-private/qwen4/vision/vision_ref.safetensors")
    assume(java.nio.file.Files.exists(ref), s"$ref is not here")
    given Scope = new Scope
    val r = loadSafetensors(ref.toString)
    val ids = r("positions.ids").toInts; val thw = r("positions.thw").toInts; val n = ids.length
    val pl = Places()
    var i = 0
    while i < n do
      if ids(i) == 248056 then
        var j = i; while j < n && ids(j) == 248056 do j += 1
        // the merged grid of the reference picture: the rows its t positions do not tell, its h positions do
        val rows = (i until j).map(k => thw(n + k)).distinct.size
        pl.add(i, rows, (j - i) / rows, null); i = j
      else i += 1
    val ours = pl.positions(0, n)
    for k <- 0 until n; a <- 0 until 3 do
      assertEquals(ours(3 * k + a), thw(a * n + k), s"token $k axis $a")
    assertEquals(pl.shift(n), r("positions.delta").toInts.head)
