package mlx.llm

import mlx.*
import mlx.Mlx.*

/** THE INDEXER'S RAW KEYS in a history and a tail, against a plain list of positions: added, cut, kept, put back */
class IndexStateSuite extends munit.FunSuite:
  Mlx.init()

  private def inside(f: Scope ?=> Unit): Unit = { val s = new Scope; try f(using s) finally s.close() }
  private def rows(from: Int, n: Int)(using Scope) =
    floats(Array.tabulate(n * 2)(i => (from + i / 2) * 10f + i % 2), 1, n, 2)
  private def same(x: IndexState, want: Vector[Int]): Unit = inside {
    assertEquals(x.length, want.length)
    def check(f: Int, u: Int) =
      if u > f then assertEquals(contiguous(x.rawOf(f, u)).toFloats.toVector,
        want.slice(f, u).flatMap(p => Seq(p * 10f, p * 10f + 1)), s"$f until $u of ${want.length}")
    check(0, want.length)
    for back <- Seq(1, 4, 30, 1100) do check(math.max(0, want.length - back), want.length)
  }

  test("adds, cuts, snapshots: the positions a plain list has") {
    val rnd = new scala.util.Random(3)
    for _ <- 0 until 6 do
      val x = IndexState()
      var want = Vector.empty[Int]
      var next = 0
      def add(n: Int) = inside { x.add(rows(next, n)); want ++= (next until next + n); next += n }
      add(300)
      for _ <- 0 until 60 do
        rnd.nextInt(6) match
          case 0 => add(20 + rnd.nextInt(500))
          case 1 =>
            val to = math.max(0, want.length - 1 - rnd.nextInt(12))
            x.truncate(to, 4); want = want.take(to)
          case 2 =>
            val (snap, then0) = (x.snapshot(), want)
            for _ <- 0 until 5 do add(1)
            x.restore(snap); want = then0
            inside { if want.nonEmpty then assertEquals(contiguous(snap.raw.nn).toFloats.length, want.length * 2) }
            snap.close()
          case _ => for _ <- 0 until 1 + rnd.nextInt(400) do add(1 + rnd.nextInt(3))
        same(x, want)
      x.close()
  }

  test("blocks: added, cut, written after a snapshot, which keeps its own") {
    val rnd = new scala.util.Random(4)
    val x = IndexState()
    var want = Vector.empty[Float]
    def keys(a: Arr)(using Scope) = contiguous(a).toFloats.toVector
    def add(m: Int) = inside {
      val fresh = Vector.fill(m)(rnd.nextInt(1000).toFloat)
      x.addBlocks(floats(fresh.toArray, 1, 1, m, 1), if rnd.nextBoolean() then 1 else 100)
      want ++= fresh
    }
    add(40)
    for _ <- 0 until 200 do
      val (snap, then0) = (x.snapshot(), want)
      val to = want.length - rnd.nextInt(math.min(8, want.length))
      x.truncate(to * 4, 4); want = want.take(to)
      for _ <- 0 until 3 do add(1 + rnd.nextInt(60))
      inside { assertEquals(keys(x.blockKeys), want); assertEquals(keys(snap.blockKeys.nn), then0) }
      if rnd.nextInt(3) == 0 then { x.restore(snap); want = then0; add(5) }
      inside { assertEquals(x.count, want.length); assertEquals(keys(snap.blockKeys.nn), then0) }
      snap.close()
    x.close()
  }
