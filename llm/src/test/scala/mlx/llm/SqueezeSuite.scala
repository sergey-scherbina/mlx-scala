package mlx.llm

import Squeeze.*

class SqueezeSuite extends munit.FunSuite:
  private def noise(n: Int, seed: Int) =
    val r = new scala.util.Random(seed)
    Array.fill(n)(r.nextGaussian().toFloat)

  test("quantize: the error of reading back is within half a code's step, and shrinks as the bits grow"):
    val x = noise(4096, 1)
    val errs = Seq(2, 3, 4, 8).map { bits =>
      val q = quantize(x, 64, bits)
      val back = dequantize(q)
      val worst = x.indices.map(i => math.abs(x(i) - back(i)) / q.scales(i / 64)).max
      assert(worst <= 0.5001, s"$bits bits: ${worst} steps")
      x.indices.map(i => math.pow(x(i) - back(i), 2)).sum / x.length
    }
    assertEquals(errs, errs.sorted.reverse)

  test("quantize: a constant group is read back exactly"):
    val q = quantize(Array.fill(64)(0.7f), 64, 2)
    assert(dequantize(q).forall(v => math.abs(v - 0.7f) < 1e-6))

  test("allocate: the cheapest cost under the budget; the roomiest budget gives each its best option"):
    val a = Group("a", Vector(Option(2, 9.0, 10), Option(4, 1.0, 20)))
    val b = Group("b", Vector(Option(2, 2.0, 10), Option(4, 0.5, 20)))
    val c = Group("c", Vector(Option(2, 1.0, 10), Option(4, 0.9, 20)))
    val u = 1L
    assertEquals(allocate(Vector(a, b, c), 60, u), scala.Some(Vector(1, 1, 1)))
    // 50 bytes: one group stays at 2 bits — the one that loses least by it (c: 0.1)
    assertEquals(allocate(Vector(a, b, c), 50, u), scala.Some(Vector(1, 1, 0)))
    // 40: two at 2 bits — b and c
    assertEquals(allocate(Vector(a, b, c), 40, u), scala.Some(Vector(1, 0, 0)))
    assertEquals(allocate(Vector(a, b, c), 29, u), None)

  test("allocate: the same answer as trying every combination"):
    val r = new scala.util.Random(3)
    val groups = Vector.tabulate(6)(i =>
      Group(s"g$i", Vector(2, 3, 4).map(b => Option(b, r.nextDouble() * (5 - b), b * 10L))))
    val budget = 150L
    val all = groups.map(_.options.indices)
      .foldLeft(Vector(Vector.empty[Int]))((acc, ks) => for p <- acc; k <- ks yield p :+ k)
    val fits = all.filter(p => p.zip(groups).map((k, g) => g.options(k).bytes).sum <= budget)
    val bestCost = fits.map(p => p.zip(groups).map((k, g) => g.options(k).cost).sum).min
    val got = allocate(groups, budget, 1L).get
    assertEqualsDouble(got.zip(groups).map((k, g) => g.options(k).cost).sum, bestCost, 1e-9)
