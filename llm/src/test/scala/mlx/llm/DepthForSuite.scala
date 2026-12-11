package mlx.llm

import okay.effects.json.Json

/** THE READ DEPTH (okay-mlx `specs/context-log.md`, `ContextLogSuite.depthFor`): a prompt shorter than a snapshot kept
 * reuses that snapshot cut back to its own last token, not only the longest shorter prefix. Qwen3-4B (a pure KV
 * cache can be cut; a recurrent state cannot, and asks for the shorter snapshot as before). */
class DepthForSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(10, "min")
  private def msg(role: String, text: String) = Json.obj("role" -> Json.Str(role), "content" -> Json.Str(text))

  test("mlx-community/Qwen3-4B-4bit: a shorter prompt reuses a longer snapshot, cut back"):
    val repo = "mlx-community/Qwen3-4B-4bit"
    val dir = Models.snapshot(repo)
    assume(dir.isDefined, s"$repo is not in the HuggingFace cache")
    val chat = Chat.load(dir.get)
    val model = Model.load(dir.get, mapped = true)
    val prompt = chat.prompt(Seq(msg("system", "You are a terse assistant. " * 100),
      msg("user", "What is the capital of France?")), Nil, Map("enable_thinking" -> false))
    val cache = PrefixCache()
    def run(p: Array[Int], c: PrefixCache): (Vector[Int], Timing) =
      val s = Session(model, p, 4, chat.stops, c, chat.marks(p))
      val out = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toVector
      val t = s.timing
      s.close()
      (out, t)
    run(prompt, cache)
    // cut 100 tokens: a snapshot past the prompt's end is kept (the last mark), the shorter lookup would find far less
    val short = prompt.take(prompt.length - 100)
    val (a, ta) = run(short, cache)
    assertEquals(ta.cachedTokens, short.length - 1)
    val (b, tb) = run(short, PrefixCache())
    assertEquals(tb.cachedTokens, 0)
    assertEquals(a, b)
    cache.clear()
    model.close()

  test("mlx-community/Qwen3-4B-4bit: the depth from the store after the memory is dropped"):
    val repo = "mlx-community/Qwen3-4B-4bit"
    val dir = Models.snapshot(repo)
    assume(dir.isDefined, s"$repo is not in the HuggingFace cache")
    val chat = Chat.load(dir.get)
    val model = Model.load(dir.get, mapped = true)
    val prompt = chat.prompt(Seq(msg("system", "You are a terse assistant. " * 300),
      msg("user", "What is the capital of France?")), Nil, Map("enable_thinking" -> false))
    val root = java.nio.file.Files.createTempDirectory("depth-store")
    val cache = PrefixCache(store = PrefixStore.forModel(root, dir.get, model))
    def run(p: Array[Int], c: PrefixCache): (Vector[Int], Timing) =
      val s = Session(model, p, 4, chat.stops, c, chat.marks(p))
      val out = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toVector
      val t = s.timing
      s.close()
      (out, t)
    run(prompt, cache)
    cache.persist()
    cache.clear()   // the memory gone, the store keeps the snapshots
    val short = prompt.take(prompt.length - 100)
    val (a, ta) = run(short, cache)
    assertEquals(ta.cachedTokens, short.length - 1)
    val (b, _) = run(short, PrefixCache())
    assertEquals(a, b)
    model.close()
