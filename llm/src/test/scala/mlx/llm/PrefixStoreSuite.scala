package mlx.llm

import okay.effects.json.Json

/** prefixes on disk: written on the first run, found by a cache that has none in memory (as after a restart), the
 * same answer — on Qwen3 (KV) and Qwen3.5 (KV and linear layers' state) */
class PrefixStoreSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(10, "min")
  private def msg(role: String, text: String) = Json.obj("role" -> Json.Str(role), "content" -> Json.Str(text))
  private val system = msg("system", "You are a terse assistant who answers in one short sentence. " * 120)

  for repo <- Seq("mlx-community/Qwen3-4B-4bit", "mlx-community/Qwen3.5-9B-MLX-4bit") do
    test(s"$repo: a prefix from disk, the same answer"):
      val dir = Models.snapshot(repo)
      assume(dir.isDefined, s"$repo is not in the HuggingFace cache")
      val chat = Chat.load(dir.get)
      val model = Model.load(dir.get)
      val root = java.nio.file.Files.createTempDirectory("prefixes")
      def run(cache: PrefixCache, prompt: Array[Int]) =
        val s = Session(model, prompt, 12, chat.stops, cache, chat.marks(prompt))
        val out = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toVector
        val t = s.timing
        s.close()
        (out, t)
      val prompt = chat.prompt(Seq(system, msg("user", "What is the capital of Japan?")), Nil,
        Map("enable_thinking" -> false))
      val first = PrefixCache(store = PrefixStore.forModel(root, dir.get, model))
      val (a, ta) = run(first, prompt)
      assertEquals(ta.cachedTokens, 0)
      first.clear()
      val restarted = PrefixCache(store = PrefixStore.forModel(root, dir.get, model))
      assert(restarted.store.nn.size >= 1, "nothing written")
      val (b, tb) = run(restarted, prompt)
      assertEquals(b, a)
      assert(tb.cachedTokens >= 1024, s"${tb.cachedTokens} cached")
      println(s"$repo: ${chat.tokenizer.decode(a).trim} — ${prompt.length} tokens, ${tb.cachedTokens} from disk; " +
        f"prefill ${ta.prefillNanos / 1e6}%.0f ms, then ${tb.prefillNanos / 1e6}%.0f ms")
      restarted.clear()
      model.close()

/** the whole cache written before a model is closed (`PrefixCache.persist`): the conversation's later snapshots, not
 * only the first mark, come back after the model is loaded again */
class PrefixPersistSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(10, "min")
  private def msg(role: String, text: String) = Json.obj("role" -> Json.Str(role), "content" -> Json.Str(text))

  test("persist: the snapshots after the first mark come back from disk"):
    val repo = "mlx-community/Qwen3-4B-4bit"
    val dir = Models.snapshot(repo)
    assume(dir.isDefined, s"$repo is not in the HuggingFace cache")
    val chat = Chat.load(dir.get)
    val model = Model.load(dir.get)
    val root = java.nio.file.Files.createTempDirectory("prefixes")
    def run(cache: PrefixCache, prompt: Array[Int]) =
      val s = Session(model, prompt, 8, chat.stops, cache, chat.marks(prompt), anchors = chat.anchors)
      val out = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toVector
      val t = s.timing
      s.close()
      (out, t)
    val system = msg("system", "You are a terse assistant who answers in one short sentence. " * 120)
    val prompt = chat.prompt(Seq(system, msg("user", "What is the capital of Japan?")), Nil,
      Map("enable_thinking" -> false))
    val first = PrefixCache(store = PrefixStore.forModel(root, dir.get, model))
    val (a, _) = run(first, prompt)
    val onDisk = first.store.nn.size
    val written = first.persist()
    assertEquals(first.store.nn.size, onDisk + written)
    assertEquals(first.persist(), 0, "a second persist writes nothing new")
    first.clear()
    val again = PrefixCache(store = PrefixStore.forModel(root, dir.get, model))
    assertEquals(again.store.nn.size, onDisk + written)
    val (b, tb) = run(again, prompt)
    assertEquals(b, a)
    assert(tb.cachedTokens >= 1024, s"${tb.cachedTokens} cached")
    again.clear()
    model.close()

/** a long prompt cut off keeps its state where it was, so sent again it continues from there */
class CheckpointSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(10, "min")
  private def msg(role: String, text: String) = Json.obj("role" -> Json.Str(role), "content" -> Json.Str(text))

  // the smallest is run beside a working gateway; Qwen3.5's state has recurrent layers, as Qwen4's: no cutting back
  for repo <- Seq("Qwen3-0.6B-4bit", "Qwen3.5-0.8B-MLX-4bit", "Qwen3-4B-4bit").map("mlx-community/" + _) do
   test(s"$repo: a prompt cut off is continued from where it was, the same answer; nothing is kept as it is read"):
    val dir = Models.snapshot(repo)
    assume(dir.isDefined, s"$repo is not in the HuggingFace cache")
    val chat = Chat.load(dir.get)
    val model = Model.load(dir.get)
    val prompt = chat.prompt(Seq(msg("system", "You are a terse assistant. " * 400), msg("user", "Capital of Japan?")),
      Nil, Map("enable_thinking" -> false))
    val saved = Session.cutLeast
    Session.cutLeast = 512
    try
      val cache = PrefixCache()
      // cut off too early: not worth keeping
      val early = Session(model, prompt, 8, chat.stops, cache, Nil)
      early.prefillStep(256): Unit
      early.close()
      assertEquals(cache.size, 0)
      // cut off 1000 tokens in (a client gone)
      val cut = Session(model, prompt, 8, chat.stops, cache, Nil)
      while cut.prefillAt < 1000 && cut.prefillStep(256) do ()
      assertEquals(cache.size, 0, "nothing kept while it is read")
      cut.close()
      cut.close()
      assertEquals(cache.size, 1, "its state once")
      val whole = PrefixCache()
      def answer(c: PrefixCache) =
        val s = Session(model, prompt, 8, chat.stops, c, Nil)
        val out = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toVector
        val t = s.timing
        s.close()
        (out, t)
      val (a, ta) = answer(cache)
      assertEquals(ta.cachedTokens, 1024, "resumed from where it was cut")
      val (b, tb) = answer(whole)
      assertEquals(tb.cachedTokens, 0)
      assertEquals(a, b)
      cache.clear(); whole.clear()
    finally
      Session.cutLeast = saved
      model.close()

/** two gateways may share a prefix directory: a file the other one evicted is a miss, not a crash (found 2026-12-09 as a
 * NoSuchFileException between a lookup and its read). No model: the files are bare headers with the tokens' metadata */
class PrefixStoreSharedSuite extends munit.FunSuite:
  private def bare(dir: java.nio.file.Path, tokens: Array[Int]): java.nio.file.Path =
    val header = s"""{"__metadata__":{"mlx-scala":"prefix 1","tokens":"${tokens.mkString(",")}"}}""".getBytes("UTF-8")
    val buf = java.nio.ByteBuffer.allocate(8 + header.length).order(java.nio.ByteOrder.LITTLE_ENDIAN)
    buf.putLong(header.length.toLong); buf.put(header)
    val p = dir.resolve(s"${tokens.length}.safetensors")
    java.nio.file.Files.write(p, buf.array()); p

  test("a prefix file evicted by another process is a miss, and the bytes still count") {
    val dir = java.nio.file.Files.createTempDirectory("shared-prefixes")
    val a = bare(dir, Array.tabulate(1100)(identity)); bare(dir, Array.tabulate(1200)(identity))
    val store = new PrefixStore(dir, null.asInstanceOf[Model])
    assertEquals(store.size, 2)
    java.nio.file.Files.delete(a)   // the other gateway evicted it
    assertEquals(store.bytes, java.nio.file.Files.size(dir.resolve("1200.safetensors")))
    val prompt = Array.tabulate(1300)(identity)
    assertEquals(store.best(prompt, 0), Some(1200))
    assertEquals(store.load(prompt, 1100), None)   // gone: no exception
    assertEquals(PrefixStore.stat(a), None)
  }

/** SPILLED, NOT LOST: a conversation pushed out of memory by another's prompts (the budget) is written to disk as it
 * goes, its next turn read from past the system part; without `spill` from the system part alone (its first mark,
 * durable at once) */
class PrefixSpillSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(10, "min")
  private def msg(role: String, text: String) = Json.obj("role" -> Json.Str(role), "content" -> Json.Str(text))

  test("spill: the turn after another's prompts begins past the system part"):
    val repo = "mlx-community/Qwen3-4B-4bit"
    val dir = Models.snapshot(repo)
    assume(dir.isDefined, s"$repo is not in the HuggingFace cache")
    val chat = Chat.load(dir.get)
    val model = Model.load(dir.get)
    val off = Map("enable_thinking" -> false)
    def run(cache: PrefixCache, prompt: Array[Int]) =
      val s = Session(model, prompt, 8, chat.stops, cache, chat.marks(prompt), anchors = chat.anchors)
      val out = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toVector
      val t = s.timing
      s.close()
      (chat.tokenizer.decode(out), t)
    val system = msg("system", "You are a terse assistant who answers in one short sentence. " * 120)
    val other = msg("system", "You are a careful reviewer who lists the problems you see. " * 120)
    val q1 = msg("user", "What is the capital of Japan? " + "Answer after thinking it over. " * 60)
    def turns(spill: Boolean): (Int, Int, Int) =
      val root = java.nio.file.Files.createTempDirectory("prefixes")
      val cache = PrefixCache(budget = 1L, store = PrefixStore.forModel(root, dir.get, model), spill = spill)
      val p1 = chat.prompt(Seq(system, q1), Nil, off)
      val (a1, _) = run(cache, p1)
      run(cache, chat.prompt(Seq(other, msg("user", "Review: x = x + 1")), Nil, off))
      val p2 = chat.prompt(Seq(system, q1, msg("assistant", a1), msg("user", "And of France?")), Nil, off)
      val (_, t2) = run(cache, p2)
      val firstMark = chat.marks(p1).head
      val spilled = cache.spilled
      cache.clear()
      (t2.cachedTokens, firstMark, spilled)
    val (withSpill, firstMark, spilled) = turns(spill = true)
    val (without, _, _) = turns(spill = false)
    println(s"spill: next turn $withSpill cached (system part $firstMark), without $without; $spilled spilled")
    assert(spilled >= 1, "nothing spilled")
    assert(withSpill > firstMark + 100, s"$withSpill cached, the system part is $firstMark")
    assertEquals(without, firstMark)
    model.close()

/** A SHORT HEAD ASKED FOR AGAIN is on disk: pushed out of memory by the budget it is read from there; one computed
 * once is not written */
class ShortHeadSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(10, "min")
  private def msg(role: String, text: String) = Json.obj("role" -> Json.Str(role), "content" -> Json.Str(text))

  // attention alone, and a hybrid whose state is written whole
  for repo <- Seq("mlx-community/Qwen3-0.6B-4bit", "mlx-community/Qwen3.5-0.8B-MLX-4bit") do
    test(s"computed twice, then read from disk: $repo"):
      val dir = Models.snapshot(repo)
      assume(dir.isDefined, s"$repo is not in the HuggingFace cache")
      val chat = Chat.load(dir.get)
      val model = Model.load(dir.get)
      val root = java.nio.file.Files.createTempDirectory("prefixes")
      val store = PrefixStore.forModel(root, dir.get, model)
      val cache = PrefixCache(budget = 1L, store = store)
      def run(system: String, user: String, cache: PrefixCache | Null = cache): (String, Int, Int) =
        val p = chat.prompt(Seq(msg("system", system), msg("user", user)), Nil, Map("enable_thinking" -> false))
        val s = Session(model, p, 8, chat.stops, cache, chat.marks(p), anchors = chat.anchors)
        val out = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toVector
        val cached = s.timing.cachedTokens
        s.close()
        (chat.tokenizer.decode(out), cached, chat.marks(p).head)
      val unread = Session(model, chat.prompt(Seq(msg("user", "Hi")), Nil), 8, chat.stops)
      assert(unread.timing.prefillNanos >= 0 && unread.timing.decodeNanos == 0, unread.timing.toString)
      unread.close()
      val head = "You answer with one word and nothing else. " * 10
      val other = "You say what is wrong with a text, briefly. " * 10
      assertEquals(run(head, "The capital of Japan?")._2, 0)
      assertEquals(run(other, "x = x + 1")._2, 0)
      assertEquals(store.size, 0, "a head computed once was written")
      assertEquals(run(head, "The capital of France?")._2, 0)   // lost by memory, computed again: written now
      assertEquals(store.size, 1)
      run(other, "y = y - 1")
      val (text, cached, mark) = run(head, "The capital of Italy?")
      assertEquals(cached, mark)
      assertEquals(text, run(head, "The capital of Italy?", null)._1)
      cache.clear()
      model.close()
