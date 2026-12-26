package mlx.llm

import mlx.*
import mlx.Mlx.*

/** LongKv against KvCache: the same positions written, dropped, kept and brought back give the same arrays, bit
 * for bit */
class LongKvSuite extends munit.FunSuite:
  Mlx.init()

  for bits <- Seq(0, 8) do
    test(s"as KvCache, whatever is written, dropped, kept and brought back (snapshots of $bits bits)"):
      given hold: Scope = new Scope
      val rnd = new scala.util.Random(5 + bits)
      var both = 0
      for round <- 0 until 6 do
        var a = KvCache(2, 64, bits)
        var b = LongKv(2, 64, bits)
        def same(why: String): Unit = Scope(hold) {
          assertEquals(b.offset, a.offset, why)
          if a.offset > 0 then
            val (k, v) = a.update(zeros(Seq(1, 2, 0, 64), Dtype.BFloat16), zeros(Seq(1, 2, 0, 64), Dtype.BFloat16))
            val (k2, v2) = b.all
            assert(k.toFloats.sameElements(k2.toFloats) && v.toFloats.sameElements(v2.toFloats), why)
            val at = Array.fill(300)(rnd.nextInt(a.offset))
            val (pk, pv) = b.pick(ints(at, 300))
            assert(take(k, ints(at, 300), 2).toFloats.sameElements(pk.toFloats), s"$why: keys picked")
            assert(take(v, ints(at, 300), 2).toFloats.sameElements(pv.toFloats), s"$why: values picked")
          ()
        }
        for step <- 0 until 60 do
          rnd.nextInt(8) match
            case 0 if a.offset > 0 =>
              val fewer = if rnd.nextInt(4) == 0 then rnd.nextInt(a.offset + 1) else rnd.nextInt(4)
              val to = math.max(0, a.offset - fewer)
              a.offset = to; b.offset = to
              same(s"round $round, step $step: back to $to")
            case 1 =>
              // each from the other's snapshot
              val (sa, sb) = (a.snapshot(), b.snapshot())
              assertEquals(sb.bytes, sa.bytes)
              val (a2, b2) = (KvCache(2, 64, bits), LongKv(2, 64, bits))
              a2.restore(sb); b2.restore(sa)
              a.close(); b.close(); sa.close(); sb.close()
              a = a2; b = b2
              both += 1
              same(s"round $round, step $step: brought back")
            case r =>
              val n = if r == 2 then 9 + rnd.nextInt(700) else 1 + rnd.nextInt(8)
              Scope(hold) {
                def noise =
                  astype(floats(Array.fill(2 * n * 64)(rnd.nextGaussian().toFloat), 1, 2, n, 64), Dtype.BFloat16)
                val (k, v) = (noise, noise)
                val (x, y) = a.update(k, v)
                x.eval(); y.eval()
                b.add(k, v)
              }
              same(s"round $round, step $step: $n more")
        // and many small steps, past the tail's end
        a.close(); b.close()
      assert(both > 5)
      hold.close()

  test("steps of one token past the tail's end"):
    given hold: Scope = new Scope
    val b = LongKv(2, 64)
    def ramp(from: Int, n: Int) =
      astype(floats(Array.tabulate(2 * n * 64)(i => ((from + i / 64 % n) % 200).toFloat), 1, 2, n, 64), Dtype.BFloat16)
    Scope(hold) { b.add(ramp(0, 500), ramp(0, 500)) }
    for i <- 500 until 500 + 2 * LongKv.tailMost + 10 do Scope(hold) { b.add(ramp(i, 1), ramp(i, 1)) }
    val at = Array.tabulate(b.offset)(identity)
    Scope(hold) {
      val got = b.pick(ints(at, at.length))._1.toFloats
      assert(at.forall(i => got(i * 64) == (i % 200).toFloat))
      ()
    }
    b.close(); hold.close()
