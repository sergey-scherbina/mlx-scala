package mlx.llm

import okay.effects.json.Json

/** a mark inside the system prompt (not at a message's start): its state is kept and a prompt sharing it restores it */
class MidMarkSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(10, "min")

  test("mlx-community/Qwen3-4B-4bit: a mark in the middle of the system prompt is kept and restored"):
    val dir = Models.snapshot("mlx-community/Qwen3-4B-4bit")
    assume(dir.isDefined, "mlx-community/Qwen3-4B-4bit is not in the HuggingFace cache")
    val chat = Chat.load(dir.get)
    val model = Model.load(dir.get, mapped = true)
    val cache = PrefixCache(4L << 30)
    def prompt(where: String) = chat.prompt(Vector(
      Json.obj("role" -> Json.Str("system"), "content" -> Json.Str((1 to 40).map(i => s"Rule $i: be short.\n").mkString +
        s"Working directory: $where\n")),
      Json.obj("role" -> Json.Str("user"), "content" -> Json.Str("Hi"))), Nil, Map("enable_thinking" -> false))
    val a = prompt("/a/one")
    val b = prompt("/b/two")
    val shared = a.zip(b).takeWhile(_ == _).length
    val marks = chat.marks(a)
    assert(shared < marks.head, s"shared $shared, marks $marks")
    val s = Session(model, a, 2, chat.stops, cache, marks = marks :+ (shared - 3))
    Iterator.continually(s.next()).takeWhile(_.isDefined).foreach(_ => ())
    s.close()
    assert(cache.lookup(b).exists(_._1 == shared - 3), s"entries ${cache.size}, lookup ${cache.lookup(b).map(_._1)}")
    val t = Session(model, b, 2, chat.stops, cache, marks = chat.marks(b))
    Iterator.continually(t.next()).takeWhile(_.isDefined).foreach(_ => ())
    assertEquals(t.timing.cachedTokens, shared - 3)
    t.close()
    model.close()
