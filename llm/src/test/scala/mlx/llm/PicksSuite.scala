package mlx.llm

import mlx.*
import mlx.Mlx.*

class PicksSuite extends munit.FunSuite:
  test("each pick by its own way, and the way it must not go never sees it"):
    Mlx.init()
    given Scope = new Scope
    val (experts, h) = (6, 4)
    val p = Picks(Vector(4, 1), experts)
    val seen = scala.collection.mutable.Map.empty[String, Set[Int]]
    // an expert's answer: its number, and 100 more on the coarse way
    def way(name: String, plus: Float)(idx: Arr): Arr =
      seen(name) = astype(idx, Dtype.Int32).toInts.toSet
      val v = reshape(add(astype(idx, Dtype.Float32), scalar(plus)), (idx.shape.toSeq ++ Seq(1, 1))*)
      multiply(v, floats(Array.fill(h)(1f), h))
    for shape <- Seq(Seq(1, 2, 3), Seq(6)) do
      val idx = astype(ints(Array(0, 1, 2, 4, 5, 1), shape*), Dtype.UInt32)
      val out = p(idx)(way("full", 0f), way("coarse", 100f))
      assertEquals(out.shape.toSeq, shape ++ Seq(1, h))
      assertEquals(contiguous(out).toFloats.grouped(h).map(_.toSet).toVector,
        Vector(100f, 1f, 102f, 4f, 105f, 1f).map(Set(_)))
      assertEquals(seen("full"), Set(1, 4))
      assert(seen("coarse").intersect(Set(1, 4)).isEmpty, seen("coarse").toString)

  test("the experts asked most, and what share of the asking they take"):
    val c = Array[Long](5, 0, 9, 5, 1)
    assertEquals(Picks.most(c, 3), Vector(2, 0, 3))
    assertEquals(Picks.share(c, Vector(2, 0, 3)), 0.95)
    assertEquals(Picks.share(new Array[Long](5), Vector(1)), 0.0)
