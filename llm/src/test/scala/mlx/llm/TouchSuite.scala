package mlx.llm

import mlx.{Mlx, Scope}

/** KEPT WARM: a model's own buffers and its newest prefixes read once — when Qwen3-4B is in the HuggingFace cache */
class TouchSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(5, "min")
  private lazy val dir = Models.snapshot("mlx-community/Qwen3-4B-4bit")

  test("resident: all a dense model's weights; touched in milliseconds; a prefix touched stays found"):
    assume(dir.isDefined, "mlx-community/Qwen3-4B-4bit is not in the HuggingFace cache")
    val model = Qwen3.load(dir.get)
    val bytes = model.resident.map(_.nbytes).sum
    assert(math.abs(bytes - BigModel.bytes(dir.get)) < BigModel.bytes(dir.get) / 50, s"$bytes")
    Model.touch(model.resident)                              // a first read: the pages in
    val t = System.nanoTime()
    Model.touch(model.resident)
    val ms = (System.nanoTime() - t) / 1e6
    println(f"touched ${bytes / 1e9}%.2f GB in $ms%.0f ms")
    assert(ms < 2000, f"$ms%.0f ms")
    val cache = PrefixCache()
    val tokens = Array.tabulate(64)(i => 100 + i)
    val state = model.newState()
    val s = new Scope
    try
      given Scope = s
      model.logits(Mlx.ints(tokens, 1, tokens.length), state).eval()
    finally s.close()
    cache.add(tokens, state.snapshot())
    state.close()
    assertEquals(cache.touch(4), 1)
    assertEquals(cache.lookup(tokens ++ Array(7, 8)).map(_._1), Some(64))
    cache.clear()
    model.close()
