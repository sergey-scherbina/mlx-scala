package mlx.llm

import okay.effects.json.Json

/** `Session.worth`: a short prompt read in one pass, no snapshots that do not pay, a shared beginning kept */
class ShortPromptSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(3, "min")
  private val rules = "You read one sentence of a book and write down the facts it states, one a line, in the order " +
    "they come, with no words of your own and nothing the sentence does not say. The sentence: "

  // a plain model, and a hybrid one (recurrent layers: a state cannot be cut back)
  for repo <- Seq("mlx-community/Qwen3-0.6B-4bit", "mlx-community/Qwen3.5-0.8B-MLX-4bit") do
    test(s"$repo: the same answer in one pass; the beginning shared is kept, the rest is not"):
      val dir = Models.snapshot(repo)
      assume(dir.isDefined, s"$repo is not in the cache")
      val chat = Chat.load(dir.get)
      val model = Model.load(dir.get)
      try
        def ask(q: String) = chat.ask(q, Map("enable_thinking" -> false))
        def run(p: Array[Int], c: PrefixCache | Null, worth: Int, heads: Set[Int] = Set.empty) =
          val s = Session(model, p, 16, chat.stops, c, (chat.marks(p) ++ heads).distinct.sorted)
          s.worth = worth
          s.heads = heads
          var passes = 1
          while s.prefillStep() do passes += 1
          val out = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toVector
          val t = s.timing
          s.close()
          (out, t, passes)
        val ps = Seq("The river Vistula flows into the Baltic Sea.", "A clock has two hands.").map(x => ask(rules + x))
        val head = ps(0).zip(ps(1)).takeWhile(_ == _).length
        assert(head > 30, s"$head shared")
        for p <- ps do
          val (want, _, _) = run(p, null, 0)
          val c = PrefixCache()
          val (got, _, passes) = run(p, c, 128)
          assertEquals(got, want)
          assertEquals(passes, 1)
          assertEquals(c.size, 0)
        val c = PrefixCache()
        val (_, _, _) = run(ps(0), c, 128, Set(head))
        assertEquals(c.size, 1)
        val (got, t, _) = run(ps(1), c, 128, Set(head))
        assertEquals(t.cachedTokens, head)
        assertEquals(got, run(ps(1), null, 0)._1)
        // a conversation that has grown keeps its end, as before
        val long = ask(rules + Seq.fill(30)("The river Vistula flows into the Baltic Sea.").mkString(" "))
        val d = PrefixCache()
        run(long, d, 128)
        assert(d.size >= 1, "nothing kept of a prompt worth it")
      finally model.close()

  // read in one pass a session HAS its first pick before it is asked for a token: a neighbour's round in between
  // turned its drafts off by feeding a token never chosen, and the pick was lost
  test("Qwen3.5-4B: drafts, one pass, and a neighbour's round before the first token is asked for"):
    val dir = Models.snapshot("mlx-community/Qwen3.5-4B-MLX-4bit")
    assume(dir.isDefined, "mlx-community/Qwen3.5-4B-MLX-4bit is not in the cache")
    val chat = Chat.load(dir.get)
    val model = Model.load(dir.get, mapped = true)
    try
      val d = model.newDraft()
      assume(d != null, "no draft layer: mtpFetch")
      d.nn.close()
      def ask(of: String) = chat.ask(s"Write a numbered list of ten facts about $of.", Map("enable_thinking" -> false))
      def left(s: Session) = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toVector
      def agree(a: Vector[Int], b: Vector[Int]) = a.zip(b).takeWhile(_ == _).length
      def text(v: Vector[Int]) = chat.tokenizer.decode(v)
      val want = left(Session(model, ask("Mars"), 40, chat.stops))
      // alone: the draft layer fed in the same pass, its drafts good
      val one = Session(model, ask("Mars"), 40, chat.stops, drafts = 2)
      one.worth = 128
      assert(!one.prefillStep(), "one pass")
      val drafted = left(one)
      assert(agree(want, drafted) >= 10, s"alone: ${text(drafted)}")
      println(s"one pass, drafts alone: ${one.taken} of ${one.guessed} taken")
      assert(one.taken * 2 > one.guessed, s"few drafts taken: ${one.taken} of ${one.guessed}")
      val batch = Batch(model)
      val a = Session(model, ask("the Moon"), 40, chat.stops, batch = batch)
      val b = Session(model, ask("Mars"), 40, chat.stops, drafts = 2, batch = batch)
      b.worth = 128
      assert(!b.prefillStep(), "one pass")
      assert(b.draftingNow, "begun alone: it drafts")
      a.next(); a.next(); a.next()
      val got = left(b)
      assert(agree(want, got) >= 10, s"beside another: ${text(got)}; wanted ${text(want)}")
      assert(b.timing.decodeNanos > 0, "its first token's time is told")
      a.close()
    finally model.close()
