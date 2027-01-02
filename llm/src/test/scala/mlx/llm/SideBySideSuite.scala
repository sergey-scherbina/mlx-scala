package mlx.llm

import mlx.*
import mlx.Mlx.*

/** Qwen4's copies of linear layers side by side: the same numbers held and let go (a prompt's
 * chunk: but for the last bit of a few); their memory given back at a deep
 * prompt's pass, made again once the deep reading is over */
class SideBySideSuite extends munit.FunSuite:
  override def beforeAll(): Unit = Mlx.init()
  private val width = 1024

  for bits <- Seq(4, 8) do test(s"held or let go the same numbers, $bits bits"):
    val own = new Scope
    given Scope = own
    val r = scala.util.Random(3)
    def random(shape: Int*): Arr =
      astype(floats(Array.fill(shape.product)(r.nextGaussian().toFloat), shape*), Dtype.BFloat16).eval()
    var deep = 1000
    var now = 0L
    val copies = SideBySide(own, () => deep, () => now, quiet = 100)
    val parts = Seq(2048, 512, 64, 32).map { out =>
      val (w, s, b) = quantize(random(out, width), 64, bits)
      (w.eval(), s.eval(), b.eval())
    }
    val copy = copies.Copy(parts.map((w, s, b) => QLinear(w, s, b, 64, bits)), parts, 64, bits)
    val xs = Seq(1, 7, 512).map(n => random(1, n, width))
    def outs = xs.map(x => copy(x).toFloats.toVector)
    assertEquals(copies.bytes, 0L, "made at the first use")
    val held = outs
    val size = parts.map((w, s, b) => w.nbytes + s.nbytes + b.nbytes).sum
    assertEquals(copies.bytes, size)
    def active() = Mlx.activeMemory

    copies.pass(512, 999)
    copies.pass(1, 5000)
    assert(!copies.letGo, "neither a prompt less deep nor a deep decode step lets them go")
    val before = active()
    copies.pass(512, 1000)
    assert(copies.letGo)
    assertEquals(copies.bytes, 0L)
    assert(before - active() >= size, s"given back ${before - active()} of $size")
    for ((a, b), x) <- held.zip(outs).zip(xs) do
      if x.dim(1) <= 16 then assert(a == b, s"let go: other numbers on ${x.shape}")
      else
        // a prompt's chunk: the last bit of a few numbers in ten thousand (MLX cuts a wider product otherwise)
        val most = a.iterator.map(_.abs).max
        val off = a.iterator.zip(b).map((p, q) => math.abs(p - q)).filter(_ > 0).toVector
        assert(off.size < a.size / 1000 && off.forall(_ <= most / 128), s"${off.size} of ${a.size}, ${off.maxOption}")
    assertEquals(copies.bytes, 0L)

    now = 50
    copies.pass(1, 10)
    assert(copies.letGo, "another's step beside the deep read: not made again yet")
    now = 200
    copies.pass(1, 5000)
    assert(copies.letGo, "the deep answer goes on without them")
    copies.pass(1, 10)
    assert(!copies.letGo)
    assertEquals(outs, held)
    assertEquals(copies.bytes, size)

    copies.pass(512, 1000)
    deep = 0
    copies.pass(512, 2000)
    assert(!copies.letGo, "0: always held")
    own.close()
