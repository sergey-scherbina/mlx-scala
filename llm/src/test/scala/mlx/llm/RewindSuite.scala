package mlx.llm

import mlx.*
import mlx.Mlx.*

/** Qwen4's small states gone back into a pass, no model: as if only the kept positions had been fed */
class RewindSuite extends munit.FunSuite:
  Mlx.init()

  test("the n-gram layer's window and tokens, after any of a pass's positions"):
    for keep <- 1 to 4 do
      given s: Scope = new Scope
      val st = PleState(Array(7, 8))
      // the window's three positions, then the pass's five; two numbers a position
      val input = floats(Array.tabulate(16)(_.toFloat), 1, 8, 2)
      st.window = contiguous(slice(input, Seq(0, 5, 0), Seq(1, 8, 2))).eval().moveTo(st.scope)
      st.tokens = Array(4, 5)
      st.record(Array(7, 8), Array(1, 2, 3, 4, 5), contiguous(input).eval())
      st.backTo(keep)
      assertEquals(st.window.nn.toFloats.toSeq, (keep * 2 until keep * 2 + 6).map(_.toFloat))
      assertEquals(st.tokens.toSeq, (Seq(7, 8) ++ (1 to keep)).takeRight(2))
      assert(!st.recorded)
      st.close(); s.close()

  test("the indexer's raw keys and blocks cut to the positions kept"):
    given s: Scope = new Scope
    val x = IndexState()
    x.raw = contiguous(floats(Array.tabulate(22)(_.toFloat), 1, 11, 2)).eval().moveTo(x.scope)
    x.blocks = contiguous(floats(Array.tabulate(4)(_.toFloat), 1, 1, 2, 2)).eval().moveTo(x.scope)
    x.count = 2
    x.truncate(7, 4)
    assertEquals((x.raw.nn.toFloats.toSeq, x.blocks.nn.toFloats.toSeq, x.count), ((0 until 14).map(_.toFloat),
      Seq(0f, 1f), 1))
    x.close(); s.close()
