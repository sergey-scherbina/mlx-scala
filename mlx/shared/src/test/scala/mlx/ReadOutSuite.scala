package mlx

import mlx.Mlx.*

/** an array read out is in the order of its shape, whatever its layout in memory */
class ReadOutSuite extends munit.FunSuite:
  Mlx.init()

  test("a transpose, a slice and a take along an inner axis: floats and ints"):
    given s: Scope = new Scope
    val f = floats(Array.tabulate(24)(_.toFloat), 2, 3, 4)
    val i = ints(Array.tabulate(24)(identity), 2, 3, 4)
    def at(a: Int, b: Int, c: Int) = a * 12 + b * 4 + c
    val turned = for c <- 0 until 4; a <- 0 until 2; b <- 0 until 3 yield at(a, b, c)
    assertEquals(transpose(i, 2, 0, 1).toInts.toSeq, turned)
    assertEquals(transpose(f, 2, 0, 1).toFloats.toSeq, turned.map(_.toFloat))
    val cut = for a <- 0 until 2; b <- 1 until 3; c <- 2 until 4 yield at(a, b, c)
    assertEquals(slice(i, Seq(0, 1, 2), Seq(2, 3, 4)).toInts.toSeq, cut)
    assertEquals(slice(f, Seq(0, 1, 2), Seq(2, 3, 4)).toFloats.toSeq, cut.map(_.toFloat))
    val some = for a <- 0 until 2; b <- Seq(2, 0); c <- 0 until 4 yield at(a, b, c)
    assertEquals(take(i, ints(Array(2, 0), 2), 1).toInts.toSeq, some)
    assertEquals(take(f, ints(Array(2, 0), 2), 1).toFloats.toSeq, some.map(_.toFloat))
    s.close()
