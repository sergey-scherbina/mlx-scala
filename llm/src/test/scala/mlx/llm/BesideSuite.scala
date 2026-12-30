package mlx.llm

import mlx.*

/** `Beside` on a small model, when one is in the cache and the machine has room: the tokens `Session` gives */
class BesideSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(3, "min")
  private val dir = Models.snapshot("mlx-community/Qwen3-0.6B-4bit")

  test("a greedy answer in pieces of three tokens is the session's; its limit and its stop kept"):
    assume(dir.isDefined, "Qwen3-0.6B-4bit is not in the cache")
    val chat = Chat.load(dir.get)
    val model = Model.load(dir.get)
    try
      val p = chat.ask("Name three rivers of Europe.", Map("enable_thinking" -> false))
      val s = Session(model, p, 40, chat.stops.contains)
      val want = try Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toVector finally s.close()
      val b = Beside(model, p, 40, chat.stops.contains)
      try
        while b.steps(3) do ()
        assertEquals(b.tokens.toVector, want)
        assert(b.done && !b.steps(3) && b.timed > 0)
      finally b.close()
      // asked again and again, at the lengths a builder's array is full
      for n <- Seq(16, 32) do
        val c = Beside(model, p, n, _ => false)
        try
          while c.steps(3) do assertEquals(c.tokens.toVector, c.tokens.toVector)
          assertEquals(c.tokens.length, n)
          assertEquals(c.tokens.toVector, c.tokens.toVector)
        finally c.close()
      val few = Beside(model, p, 5, _ => false)
      try { while few.steps(3) do (); assertEquals(few.tokens.toVector, want.take(5)) } finally few.close()
    finally model.close()
