package mlx.llm

import mlx.*
import mlx.Mlx.*
import okay.effects.json.Json

/** TWO SESSIONS ON ONE MODEL, one prompt: the second adopts the prefix the first computed while it was still
 * prefilling (a chunk boundary looks the cache up again), and its answer is a fresh run's */
class AdoptSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(10, "min")

  test("mlx-community/Qwen3-4B-4bit: a longer prefix another session computed is adopted mid-prefill"):
    val dir = Models.snapshot("mlx-community/Qwen3-4B-4bit")
    assume(dir.isDefined, "mlx-community/Qwen3-4B-4bit is not in the HuggingFace cache")
    val chat = Chat.load(dir.get)
    val model = Model.load(dir.get, mapped = true)
    val cache = PrefixCache(4L << 30)
    val system = "You are an agent. " +
      (1 to 40).map(i => s"Rule $i: keep the answer short and precise.").mkString(" ")
    val messages = Vector(
      Json.obj("role" -> Json.Str("system"), "content" -> Json.Str(system)),
      Json.obj("role" -> Json.Str("user"), "content" -> Json.Str("Write a numbered list of ten facts about the Moon.")))
    val long = chat.prompt(messages, Nil, Map("enable_thinking" -> false))
    val marks = chat.marks(long)
    assert(marks.nonEmpty && marks.head > 64, s"marks $marks in a prompt of ${long.length}")
    val firstMark = marks.head
    val n = 64
    val chunk = 32
    val before = Session.relookEvery
    Session.relookEvery = 1
    try
      val a = Session(model, long, n, chat.stops, cache, marks = marks)
      val b = Session(model, long, n, chat.stops, cache, marks = marks)
      var adopted = false
      var guard = 0
      // a is one chunk ahead of b; when a passes the mark, b's next call finds it and continues from there
      while b.prefillAt < long.length - 1 && !adopted && guard < 500 do
        guard += 1
        if a.prefillAt <= firstMark then a.prefillStep(chunk)
        b.prefillStep(chunk)
        // cached (a prefix the cache gave) past the mark: b did not compute that part itself
        if b.timing.cachedTokens >= firstMark then adopted = true
      assert(adopted, s"no adoption: b ${b.prefillAt}, a ${a.prefillAt}, first mark $firstMark")
      while b.prefillStep(chunk) do ()
      val got = Iterator.continually(b.next()).takeWhile(_.isDefined).flatten.toVector
      val fresh = Session(model, long, n, chat.stops)
      val want = Iterator.continually(fresh.next()).takeWhile(_.isDefined).flatten.toVector
      val agree = got.zip(want).takeWhile(_ == _).length
      // the noise floor: the same fresh prompt in 32-token chunks against whole - the adopted run is no worse than
      // a run that never adopted, and against the same chunking it should be much closer
      val chunked = Session(model, long, n, chat.stops)
      while chunked.prefillStep(chunk) do ()
      val wantChunked = Iterator.continually(chunked.next()).takeWhile(_.isDefined).flatten.toVector
      val agreeSame = got.zip(wantChunked).takeWhile(_ == _).length
      println(s"chunk 32 against whole: ${wantChunked.zip(want).takeWhile(_ == _).length} of ${want.length}; " +
        s"the adopted run against whole: $agree, against chunk 32: $agreeSame")
      assert(agree >= wantChunked.zip(want).takeWhile(_ == _).length,
        s"adopted run agrees $agree, less than chunk 32 alone: $got against $want")
      assert(agreeSame >= math.min(16, wantChunked.length),
        s"adopted run agrees $agreeSame with chunk 32: $got against $wantChunked")
    finally Session.relookEvery = before
    model.close()

  test("mlx-community/Qwen3-4B-4bit: the time to the first token is the session's own prompt work and the waiting"):
    val dir = Models.snapshot("mlx-community/Qwen3-4B-4bit")
    assume(dir.isDefined, "mlx-community/Qwen3-4B-4bit is not in the HuggingFace cache")
    val chat = Chat.load(dir.get)
    val model = Model.load(dir.get, mapped = true)
    val prompt = chat.prompt(Vector(Json.obj("role" -> Json.Str("user"),
      "content" -> Json.Str((1 to 60).map(i => s"Fact $i: the sky is blue.").mkString(" ")))), Nil,
      Map("enable_thinking" -> false))
    val s = Session(model, prompt, 4, chat.stops)
    // made, then left waiting (another session's turn on the thread), then fed in chunks
    Thread.sleep(400)
    while s.prefillStep(64) do ()
    Iterator.continually(s.next()).takeWhile(_.isDefined).foreach(_ => ())
    val t = s.timing
    s.close()
    model.close()
    assert(t.prefillWorkNanos > 0, t.toString)
    assert(t.prefillWorkNanos <= t.prefillNanos, t.toString)
    assert(t.waitNanos >= 400L * 1000000, s"waited ${t.waitNanos / 1000000} ms: $t")
