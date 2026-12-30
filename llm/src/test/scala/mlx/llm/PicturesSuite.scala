package mlx.llm

import mlx.*
import okay.effects.json.Json

/** A PROMPT WITH PICTURES: Qwen4's template writes one pad a picture; `Pictures` makes it the tower's count, the
 * cache's key its own a picture (the tower alone is loaded, 0.85 GB: never the model) */
class PicturesSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(5, "min")
  val name = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"

  def picture(w: Int, h: Int, shade: Int): Picture =
    val rgb = Array.tabulate[Byte](w * h * 3)(i => ((i / 3 % w) * shade % 256).toByte)
    Picture(w, h, rgb)

  test("one pad a picture, made the tower's count; the key a picture's own"):
    val dir = Models.snapshot(name)
    assume(dir.isDefined, s"$name is not in the HuggingFace cache")
    val chat = Chat.load(dir.get)
    val message = Json.obj("role" -> Json.Str("user"), "content" -> Json.Arr(Vector(
      Json.obj("type" -> Json.Str("image_url"), "image_url" -> Json.obj("url" -> Json.Str("x"))),
      Json.obj("type" -> Json.Str("text"), "text" -> Json.Str("What is drawn?")))))
    val text = chat.template(Seq(message), Nil, addGenerationPrompt = true, Map.empty)
    assert(text.contains("<|vision_start|><|image_pad|><|vision_end|>What is drawn?"), text)
    val prompt = chat.tokenizer.encode(text)
    val pad = chat.tokenizer.id("<|image_pad|>")
    assertEquals(prompt.count(_ == pad), 1)
    val vision = Vision.load(dir.get).get
    try
      val a = Pictures(prompt, pad, Seq(picture(320, 240, 3)), vision)
      val b = Pictures(prompt, pad, Seq(picture(320, 240, 5)), vision)
      try
        val it = a.items.head
        assertEquals((it.rows, it.cols), (8, 10))   // 320 × 240 → 320 × 256 (factor 32) → 16 × 20 patches, merged 8 × 10
        assertEquals(a.prompt.count(_ == pad), it.count)
        assertEquals(a.prompt.length, prompt.length - 1 + it.count)
        assertEquals(a.features.head.shape.toSeq, Seq(it.count, 2048))
        assert(a.prompt.sameElements(b.prompt))
        assert(!a.key.sameElements(b.key))
        assert(a.key.take(it.at).sameElements(a.prompt.take(it.at)))
        assert(a.key.drop(it.at + it.count).sameElements(a.prompt.drop(it.at + it.count)))
      finally { a.close(); b.close() }
    finally vision.close()
