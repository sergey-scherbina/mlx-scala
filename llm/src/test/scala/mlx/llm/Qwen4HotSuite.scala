package mlx.llm

import okay.effects.json.Json

/** Qwen4's hot experts: the same greedy answer on all the experts, on 64 a layer, and on a model changed IN PLACE
 * (`reslot`) from one to the other — the picks come from the same router, only where the weights are read from changes */
class Qwen4HotSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(20, "min")
  private val repo = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"

  test("hot experts and reslot give the answer of the whole model"):
    val dir = Models.snapshot(repo)
    assume(dir.isDefined, s"$repo is not in the HuggingFace cache")
    val chat = Chat.load(dir.get)
    val prompt = chat.prompt(Seq(Json.obj("role" -> Json.Str("user"),
      "content" -> Json.Str("List the planets of the solar system, one per line."))), Nil,
      Map("enable_thinking" -> false))
    def answer(model: Model): Vector[Int] =
      val s = Session(model, prompt, 24, chat.stops, null, Nil)
      val out = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toVector
      s.close()
      out
    val whole = Model.load(dir.get, mapped = true)
    val reference = answer(whole)
    whole.close()
    val hot = Model.load(dir.get, mapped = true, expertSlots = 64)
    assertEquals(hot.expertSlots, 64)
    val a = answer(hot)
    assertEquals(a, reference, "64 hot experts")
    assert(hot.reslot(32), "reslot in place")
    assertEquals(hot.expertSlots, 32)
    assertEquals(answer(hot), reference, "reslot to 32")
    assert(hot.reslot(0))
    assertEquals(hot.expertSlots, 0)
    assertEquals(answer(hot), reference, "reslot to all")
    for n <- Seq(10, 20, 5) do
      assert(hot.reslot(32, n))
      assertEquals((hot.expertSlots, hot.hotLayers), (32, n))
      assertEquals(answer(hot), reference, s"hot experts on $n layers")
    assert(hot.reslot(0))
    assertEquals((hot.expertSlots, hot.hotLayers), (0, 0))
    hot.close()
