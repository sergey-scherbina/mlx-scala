package mlx.llm

import okay.effects.json.Json

/** a prompt's prefix reused: the same tokens as computing it all, the next turn from where the last one's messages
 * end — on a model of attention alone (Qwen3) and a hybrid one (Qwen3.5: linear layers' recurrent state) */
class PrefixCacheSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(10, "min")

  private def msg(role: String, text: String) = Json.obj("role" -> Json.Str(role), "content" -> Json.Str(text))
  private val system = msg("system", "You are a terse assistant. " + "Answer in one short sentence. " * 40)

  test("size and bytes are numbers kept as the entries change: a closed snapshot is never asked"):
    final class Once(n: Long) extends Model.Snapshot:
      var closed = false
      val bytes: Long = n
      def close(): Unit = closed = true
      def tensors(using mlx.Scope): Vector[(String, mlx.Arr)] = Vector.empty
      def meta: Map[String, String] = Map.empty
    val c = PrefixCache(10L)
    val (a, b, b2, d) = (Once(3), Once(4), Once(5), Once(6))
    c.add(Array(1), a)
    c.add(Array(1, 2), b)
    assertEquals((c.size, c.bytes), (2, 7L))
    c.add(Array(1, 2), b2)                       // the same tokens: replaced
    assert(b.closed)
    assertEquals((c.size, c.bytes), (2, 8L))
    c.add(Array(1, 2, 3), d)                     // 14 over 10: the least recently used dropped until 10 or less
    assert(a.closed && b2.closed)
    assertEquals((c.size, c.bytes), (1, 6L))
    c.add(Array(7), Once(1))
    assertEquals((c.size, c.bytes), (2, 7L))
    c.budget = 2L
    assertEquals(c.trim(), 6L)
    assert(d.closed)
    assertEquals((c.size, c.bytes), (1, 1L))
    c.remove(Array(7))
    assertEquals((c.size, c.bytes), (0, 0L))
    c.add(Array(9), Once(2))
    c.clear()
    assertEquals((c.size, c.bytes), (0, 0L))

  test("the budget smaller: the least recently used dropped now, not at the next add"):
    final class FakeSnap(n: Long) extends Model.Snapshot:
      var closed = false
      def bytes: Long = n
      def close(): Unit = closed = true
      def tensors(using mlx.Scope): Vector[(String, mlx.Arr)] = Vector.empty
      def meta: Map[String, String] = Map.empty
    val c = PrefixCache(12L << 30)
    val (s1, s2) = (FakeSnap(6L << 30), FakeSnap(6L << 30))
    c.add(Array(1), s1)
    c.add(Array(1, 2), s2)
    assertEquals(c.size, 2)
    c.budget = 7L << 30
    assertEquals(c.trim(), 6L << 30)
    assertEquals(c.size, 1)
    assert(s1.closed)
    assert(!s2.closed)

  test("pushed out, a state without blocks is written once in `spillGap` tokens, and a conversation's end always"):
    final class Whole extends Model.Snapshot:
      def bytes: Long = 10L
      def close(): Unit = ()
      def tensors(using mlx.Scope): Vector[(String, mlx.Arr)] = Vector("s" -> mlx.Mlx.ints(Array(1, 2), 2))
      def meta: Map[String, String] = Map.empty
    val dir = java.nio.file.Files.createTempDirectory("spill")
    val store = PrefixStore(dir, null.asInstanceOf[Model])
    val c = PrefixCache(10L, store)              // one snapshot in memory: each add pushes the one before out
    def talk(k: Int, n: Int) = Array.tabulate(n)(i => i * 10 + k)
    val lengths = Seq(20000, 20030, 20060, 20090, 24000, 24200, 24230, 24260)
    def onDisk = lengths.filter(n => store.best(talk(1, n + 1), n - 1).contains(n))
    lengths.foreach(n => c.add(talk(1, n), Whole()))
    assertEquals(onDisk, Seq(20000, 24200))      // 24200 is past 4096 from 20000; the others are not
    c.add(talk(2, 5000), Whole())                // another conversation: this one's end is written however near
    assertEquals(onDisk, Seq(20000, 24200, 24260))
    assertEquals(c.spilled, 3)

  test("twins: the leader keeps the state of all but the last token; the same prompt after it feeds nothing"):
    val dir = Models.snapshot("mlx-community/Qwen3-4B-4bit")
    assume(dir.isDefined, "Qwen3-4B-4bit is not in the HuggingFace cache")
    val chat = Chat.load(dir.get)
    val model = Model.load(dir.get)
    val cache = PrefixCache()
    val off = Map[String, Any]("enable_thinking" -> false)
    val prompt = chat.prompt(Seq(system, msg("user", "Name three rivers.")), Nil, off)
    val lead = Session(model, prompt, 10, chat.stops, cache, Nil)
    lead.shareEnd = true
    val a = Iterator.continually(lead.next()).takeWhile(_.isDefined).flatten.toVector
    lead.close()
    val follow = Session(model, prompt, 10, chat.stops, cache, Nil)
    val b = Iterator.continually(follow.next()).takeWhile(_.isDefined).flatten.toVector
    assertEquals(follow.timing.cachedTokens, prompt.length - 1)
    assertEquals(b, a)
    follow.close()

  for repo <- Seq("mlx-community/Qwen3-4B-4bit", "mlx-community/Qwen3.5-9B-MLX-4bit") do
    test(s"$repo: a prefix kept, reused, the same tokens"):
      val dir = Models.snapshot(repo)
      assume(dir.isDefined, s"$repo is not in the HuggingFace cache")
      val chat = Chat.load(dir.get)
      val model = Model.load(dir.get)
      val cache = PrefixCache()
      val off = Map[String, Any]("enable_thinking" -> false)
      def run(prompt: Array[Int], c: PrefixCache | Null): (Vector[Int], Timing) =
        val s = Session(model, prompt, 12, chat.stops, c, chat.marks(prompt))
        val out = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toVector
        val t = s.timing
        s.close()
        (out, t)
      val turn1 = Seq(system, msg("user", "What is the capital of France?"))
      val p1 = chat.prompt(turn1, Nil, off)
      val (a, ta) = run(p1, cache)
      assertEquals(ta.cachedTokens, 0)
      assertEquals(cache.size, chat.marks(p1).size + 1) // and the answer
      // the same prompt again: from the closest snapshot at or past it, cut back to its last token (the read depth),
      // the same answer
      val (b, tb) = run(p1, cache)
      assertEquals(b, a)
      assertEquals(tb.cachedTokens, p1.length - 1)
      // the next turn: the conversation so far reused up to where the last turn's question began
      val reply = chat.tokenizer.decode(a)
      val p2 = chat.prompt(turn1 ++ Seq(msg("assistant", reply), msg("user", "And of Italy?")), Nil, off)
      val (c, tc) = run(p2, cache)
      assert(tc.cachedTokens >= chat.marks(p1).head, s"${tc.cachedTokens} cached of ${p2.length}")
      println(s"$repo: ${chat.tokenizer.decode(a).trim} / ${chat.tokenizer.decode(c).trim} — " +
        s"cached ${tb.cachedTokens} of ${p1.length}, then ${tc.cachedTokens} of ${p2.length}; ${cache.bytes >> 20} MB")
      cache.clear()

      // the answer kept: a prompt beginning with the prompt and the answer (its stop token too) computed from the end
      // of the answer, the same tokens as computing it all; an anchor's state kept where the anchor was fed
      val (d, _) = run(p1, cache)
      val stop = chat.stops.find(t => cache.lookup(p1 ++ d :+ t :+ 0).exists(_._1 == p1.length + d.length + 1))
      assert(stop.isDefined, s"the answer's state not kept: ${cache.size} entries")
      val p3 = p1 ++ d ++ stop.toSeq ++ chat.tokenizer.encode("\n<|im_start|>user\nAnd of Italy?<|im_end|>\n" +
        "<|im_start|>assistant\n")
      val (e, te) = run(p3, cache)
      assertEquals(te.cachedTokens, p1.length + d.length + 1)
      val (f, _) = run(p3, null)
      assertEquals(e, f)
      cache.clear()
      val at = math.min(2, d.length - 1)
      val anchor = d(at)
      val s = Session(model, p1, 12, chat.stops, cache, Nil, anchors = Set(anchor))
      Iterator.continually(s.next()).takeWhile(_.isDefined).foreach(_ => ())
      s.close()
      assert(cache.lookup(p1 ++ d.take(at + 1) :+ 0).exists(_._1 == p1.length + at + 1), "the anchor's state not kept")
      cache.clear()
      model.close()
