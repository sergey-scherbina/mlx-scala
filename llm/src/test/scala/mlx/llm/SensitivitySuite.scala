package mlx.llm

import mlx.*
import mlx.Mlx.*

/** `Sensitivity` over a toy: a table of logits that a "squeezed layer" bends; the law that matters — the layer is given
 * back whatever happens */
class SensitivitySuite extends munit.FunSuite:
  private val vocab = 200
  private class Toy(var bits: Int = 0, var fail: Boolean = false):
    val seen = scala.collection.mutable.ArrayBuffer.empty[Int]
    def logits(ids: Array[Int], from: Int, s: Scope): Arr =
      seen += bits
      if fail then throw IllegalStateException("no memory")
      val n = ids.length - from
      val bend = (i: Int) => if bits > 0 then math.sin(i.toDouble) * 2 / bits else 0.0
      floats(Array.tabulate(n * vocab)(i => ((i * 37 % 101) / 20.0 + bend(i)).toFloat), n, vocab)(using s)
    val of = Sensitivity((_, b, _) => bits = b, logits)
  private val ids = Array.tabulate(12)(_ * 7)

  test("fewer bits cost more, the model as it is nothing; the KL never above the whole distribution's"):
    val t = Toy()
    val ref = t.of.reference(ids, 4)
    val same = t.of.cost(ref, 0, 0)
    assert(math.abs(same.kl) < 1e-5, same.toString); assertEquals(same.agree, 1.0); assertEquals(same.places, 8)
    val (two, four) = (t.of.cost(ref, 0, 2), t.of.cost(ref, 0, 4))
    assert(two.kl > four.kl && four.kl > 1e-4, s"$two $four")
    def whole(bend: Int): Double =
      def lp(b: Int, r: Int) =
        val x = Array.tabulate(vocab) { j => val i = r * vocab + j
          (i * 37 % 101) / 20.0 + (if b > 0 then math.sin(i.toDouble) * 2 / b else 0.0) }
        val z = math.log(x.map(math.exp).sum); x.map(_ - z)
      (0 until 8).map(r => lp(0, r).zip(lp(bend, r)).map((p, q) => math.exp(p) * (p - q)).sum).sum / 8
    assert(two.kl <= whole(2) + 1e-4 && two.kl > whole(2) / 3, s"${two.kl} of ${whole(2)}")

  test("the layer is given back after a window and after a failure; the window itself ran squeezed"):
    val t = Toy()
    val ref = t.of.reference(ids, 4)
    t.of.cost(ref, 0, 2)
    assertEquals(t.seen.last, 2); assertEquals(t.bits, 0)
    t.fail = true
    intercept[IllegalStateException](t.of.cost(ref, 0, 2))
    assertEquals(t.seen.last, 2); assertEquals(t.bits, 0)
