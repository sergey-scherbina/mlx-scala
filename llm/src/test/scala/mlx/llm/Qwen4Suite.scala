package mlx.llm

import okay.effects.json.Json

import java.nio.file.Files

/** Qwen4-35B-A3B (mlx-community oQ4e-mtp), when it is in the HuggingFace cache: the config read, the loader's tensor
 * names equal to the checkpoint's (both ways: none missing, none left over but the vision tower's and the MTP's) */
class Qwen4Suite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(20, "min")
  private val QWEN4_PROMPT = Vector(248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045,
    846, 198, 3710, 369, 220, 16, 22, 9, 17, 18, 30, 21134, 303, 799, 11316, 13, 248046, 198, 248045, 74455, 198,
    248068, 248069)
  private val repo = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
  private lazy val dir = Models.snapshot(repo)
  private def need() = assume(dir.isDefined, s"$repo is not in the HuggingFace cache")
  private lazy val config = Qwen4Config(Json.fromText(Files.readString(dir.get.resolve("config.json"))))

  test("the config: layers, hyper-connections, PLE, quantization per tensor") {
    need()
    val c = config
    assertEquals((c.hidden, c.layers, c.vocab), (2048, 40, 248320))
    assertEquals((c.heads, c.kvHeads, c.headDim, c.ropeDims), (16, 2, 256, 64))
    assertEquals((c.experts, c.expertsPerToken, c.expertDim, c.sharedExpertDim), (256, 8, 512, 512))
    assertEquals((c.hcCount, c.hcLowrank), (4, 256))
    assertEquals((c.indexerHeads, c.indexerKvHeads, c.indexerHeadDim, c.indexerBudget, c.indexerCompress),
      (4, 1, 128, 2048, 4))
    assertEquals(c.layerTypes.count(_ == "full_attention"), 10)
    assertEquals((0 until c.layers).filter(!c.linear(_)), (0 until c.layers).filter(i => (i + 1) % 4 == 0))
    assertEquals((0 until c.layers).filter(c.hasPle), Seq(1))
    assertEquals(c.eos, Vector(248046, 248044))
    assertEquals((c.groupSize, c.bits), (64, 4))
    assertEquals(c.quantized(s"${Qwen4Names.P}layers.0.linear_attn.in_proj_qkv"), (64, 8))
    assertEquals(c.quantized(s"${Qwen4Names.P}layers.1.ple.ple_embedding.ngram_embedding.shards.0"), (32, 4))
  }

  test("the names the loader reads are the checkpoint's: none missing, none left over") {
    need()
    val index = Json.fromText(Files.readString(dir.get.resolve("model.safetensors.index.json")))
    val have = index("weight_map").record.map(_._1).toSet
    val want = (Qwen4Names.trunk(config) ++ Qwen4Names.tables(config)).toSet
    assertEquals(want.diff(have).toVector.sorted.take(10), Vector.empty[String], "named but not in the checkpoint")
    val rest = have.diff(want).filterNot(k => k.startsWith("vision_tower.") || k.startsWith("mtp.")).toVector.sorted
    assertEquals(rest.take(10), Vector.empty[String], "in the checkpoint but not named")
  }

  // the ids of the prompt mlx_vlm's reference ran (okay-desk-private/qwen4/ref.py): "What is 17*23? Answer in one
  // sentence." as a user turn, thinking off. The oQ4e checkpoint ships a tiktoken tokenizer (Python code); the
  // -4bit-text repository's tokenizer.json and template are the same vocabulary
  test("the chat: the reference's prompt ids, from the -4bit-text repository's tokenizer.json and template") {
    val text = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp")
    assume(text.isDefined, "mlx-community/Qwen4-35B-A3B-oQ4e-mtp is not in the HuggingFace cache")
    val chat = Chat.load(text.get)
    val ids = chat.ask("What is 17*23? Answer in one sentence.", Map("enable_thinking" -> false)).toVector
    assertEquals(ids, QWEN4_PROMPT)
  }

  // ---- against mlx_vlm's activations (okay-desk-private/qwen4/layers.safetensors, dump.py): the prompt's streams
  private val testScope = new mlx.Scope
  private lazy val reference: Option[Map[String, mlx.Arr]] =
    given mlx.Scope = testScope
    val f = java.nio.file.Path.of(sys.props("user.home"), "work", "my", "okay-desk-private", "qwen4", "layers.safetensors")
    if java.nio.file.Files.exists(f) then Some(mlx.Mlx.loadSafetensors(f.toString)) else None
  private lazy val model: Qwen4 = Qwen4Load(dir.get)

  /** (largest |a − b|, mean |a − b|, mean |b|) */
  private def distance(a: mlx.Arr, b: mlx.Arr): (Float, Float, Float) =
    val x = a.toFloats
    val y = b.toFloats
    assertEquals(x.length, y.length, "sizes")
    val d = x.zip(y).map((p, q) => math.abs(p - q))
    (d.max, d.sum / d.length, y.map(math.abs).sum / y.length)

  private def check(name: String, got: mlx.Arr, ref: mlx.Arr, relMean: Double): Unit =
    val (mx, mean, scale) = distance(got, ref)
    println(f"  $name%-8s max |Δ| $mx%.4f  mean |Δ| $mean%.5f  mean |ref| $scale%.4f  relative ${mean / scale}%.5f")
    assert(mean / scale < relMean, s"$name: mean |Δ| / mean |ref| = ${mean / scale}")

  test("the streams and layer 0 (linear attention + experts) equal mlx_vlm's") {
    need()
    assume(reference.isDefined, "no okay-desk-private/qwen4/layers.safetensors")
    val ref = reference.get
    given mlx.Scope = new mlx.Scope
    val ids = mlx.Mlx.ints(QWEN4_PROMPT.toArray, 1, QWEN4_PROMPT.length)
    val x = model.embedStreams(ids)
    check("embed", mlx.Mlx.slice(x, Seq(0, 0, 0), Seq(1, 37, 2048)), ref("embed"), 1e-3)
    val ids0 = QWEN4_PROMPT.toArray
    val st0 = model.newState()
    var h = x
    for i <- 0 to 2 do
      h = model.layer(i, h, st0, ids0)
      check(s"layer $i", mlx.Mlx.astype(h, mlx.Dtype.Float32), ref(s"layer$i"), 0.02)
  }

  test("the drift layer by layer (printed): where it leaves mlx_vlm's") {
    need()
    assume(reference.isDefined, "no okay-desk-private/qwen4/layers.safetensors")
    val ref = reference.get
    given mlx.Scope = new mlx.Scope
    val ids = QWEN4_PROMPT.toArray
    val states = model.newState()
    var h = model.embedStreams(mlx.Mlx.ints(ids, 1, ids.length))
    for i <- 0 until 40 do
      h = model.layer(i, h, states, ids)
      if ref.contains(s"layer$i") then
        val (mx, mean, scale) = distance(mlx.Mlx.astype(h, mlx.Dtype.Float32), ref(s"layer$i"))
        println(f"  layer $i%2d  max |Δ| $mx%.4f  relative ${mean / scale}%.5f")
  }

  test("the whole model on the prompt: the last logits equal mlx_vlm's (top 8, and the argmax the answer's first token)") {
    need()
    assume(reference.isDefined, "no okay-desk-private/qwen4/layers.safetensors")
    val ref = reference.get
    given mlx.Scope = new mlx.Scope
    val states = model.newState()
    val logits = model.logits(QWEN4_PROMPT.toArray, states)
    val ours = logits.toFloats
    val top = ours.zipWithIndex.sortBy(-_._1).take(8).map(_._2).toVector
    println(s"  top 8: ${top.map(i => s"$i:${ours(i)}").mkString(" ")}   (reference: 16:24.125 760:20.625 3:17.5 " +
      "78592:15.875 57487:14.5 17317:14.188 55334:14.188 38493:13.75)")
    // the drift (24 % on the logits' mean, SPRINT.md) moves the third place: the first two are mlx_vlm's
    assertEquals(top.take(2), Vector(16, 760))
    check("logits", mlx.Mlx.astype(logits, mlx.Dtype.Float32), ref("logits_last"), 0.35)
  }

  test("greedy: the reference's answer, token by token (prefill, then one token a step with the states)") {
    need()
    val text = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp")
    assume(text.isDefined, "the -4bit-text repository's tokenizer")
    val chat = Chat.load(text.get)
    given mlx.Scope = new mlx.Scope
    val state = model.newState()
    val out = Vector.newBuilder[Int]
    val t0 = System.nanoTime()
    var logits = model.logits(QWEN4_PROMPT.toArray, state)
    val first = mlx.Mlx.argmax(logits, -1).toInts.head
    println(f"  prefill ${QWEN4_PROMPT.length} tokens: ${(System.nanoTime() - t0) / 1e9}%.2f s")
    var more = true
    var pending = Option(first)
    while more && out.result().length < 30 do
      val next = pending.getOrElse(mlx.Mlx.argmax(logits, -1).toInts.head)
      pending = None
      out += next
      more = !chat.stops.contains(next)
      if more then
        val t = System.nanoTime()
        logits = model.logits(Array(next), state)
        logits.eval()
        println(f"  step: ${(System.nanoTime() - t) / 1e9}%.3f s")
    val ids = out.result()
    val answer = chat.tokenizer.decode(ids)
    println(s"  ours: ${answer.replace("\n", "\\n")}  $ids")
    // mlx_vlm's: "17 × 23 equals 391." — ours drifts a little (bf16, SPRINT.md) and takes "multiplied by" at the
    // third token, a near tie; the answer is the same
    assert(answer.startsWith("17 ") && answer.contains("391") && answer.endsWith("<|im_end|>"), answer)
  }

  test("where a decode step's time goes (printed): per layer, one token after the prompt") {
    need()
    given mlx.Scope = new mlx.Scope
    val state = model.newState()
    model.logits(QWEN4_PROMPT.toArray, state).eval()
    val id = Array(16)
    var h = model.embedStreams(mlx.Mlx.ints(id, 1, 1)).eval()
    Qwen4.profile = true
    val times = (0 until 40).map { i =>
      val t = System.nanoTime()
      h = model.layer(i, h, state, id).eval()
      (i, (System.nanoTime() - t) / 1e6)
    }
    println("  per layer (ms): " + times.map((i, ms) => f"$i:$ms%.0f").mkString(" "))
    println(f"  linear mean ${times.filter(t => (t._1 + 1) % 4 != 0).map(_._2).sum / 30}%.0f ms, " +
      f"full mean ${times.filter(t => (t._1 + 1) % 4 == 0).map(_._2).sum / 10}%.0f ms, total ${times.map(_._2).sum}%.0f ms")
    Qwen4.profile = false
    println("  stages (ms, 40 layers): " + Qwen4.spent.map((k, v) => f"$k ${v / 1e6}%.0f").mkString(", "))
  }

  test("a long prompt (12341 tokens, past the indexer's 2048 budget): mlx_vlm's first token and its answer's beginning") {
    need()
    val f = java.nio.file.Path.of(sys.props("user.home"), "work", "my", "okay-desk-private", "qwen4", "long_ref.json")
    assume(java.nio.file.Files.exists(f), "no okay-desk-private/qwen4/long_ref.json (dump_long.py)")
    val ref = Json.fromText(java.nio.file.Files.readString(f))
    val ids = ref("ids").list.map(_.int).toArray
    val answer = ref("answer").list.map(_.int).toVector
    sys.env.get("Q4_CACHE_GB").foreach(g => mlx.Mlx.setCacheLimit((g.toDouble * 1e9).toLong))
    val refTop = ref("top8").list.map(t => t.list.head.int -> t.list(1).double.toFloat)
    given mlx.Scope = new mlx.Scope
    val state = model.newState()
    val t0 = System.nanoTime()
    var logits = model.logits(ids, state)
    logits.eval()
    val prefill = (System.nanoTime() - t0) / 1e9
    println(f"  prefill ${ids.length} tokens: $prefill%.1f s (${ids.length / prefill}%.0f tok/s)")
    val ours = logits.toFloats
    val top = ours.zipWithIndex.sortBy(-_._1).take(8).map(_._2).toVector
    println(s"  ours top 8: ${top.map(i => s"$i:${ours(i)}").mkString(" ")}")
    println(s"  reference:  ${refTop.map((i, v) => s"$i:$v").mkString(" ")}")
    val out = Vector.newBuilder[Int]
    var next = top.head
    var steps = 0
    val t1 = System.nanoTime()
    while steps < 12 do
      out += next
      logits = model.logits(Array(next), state)
      next = mlx.Mlx.argmax(logits, -1).toInts.head
      steps += 1
    println(f"  decode: ${12 / ((System.nanoTime() - t1) / 1e9)}%.1f tok/s at ${ids.length} tokens of context")
    val got = out.result()
    println(s"  ours:      $got")
    println(s"  reference: ${answer.take(12)}")
    assertEquals(top.head, refTop.head._1)
    assert(top.take(3).toSet == refTop.take(3).map(_._1).toSet || top.take(2).toSet == refTop.take(2).map(_._1).toSet,
      s"the top places: $top against ${refTop.map(_._1)}")
  }

  test("a decode step at a long context (printed stages): 2600 tokens of the long prompt, then one token") {
    need()
    val f = java.nio.file.Path.of(sys.props("user.home"), "work", "my", "okay-desk-private", "qwen4", "long_ref.json")
    assume(java.nio.file.Files.exists(f), "no long_ref.json")
    val ids = Json.fromText(java.nio.file.Files.readString(f))("ids").list.map(_.int).take(sys.env.get("Q4_TOKENS").map(_.toInt).getOrElse(2600)).toArray
    given mlx.Scope = new mlx.Scope
    sys.env.get("Q4_CACHE_GB").foreach(g => mlx.Mlx.setCacheLimit((g.toDouble * 1e9).toLong))
    val state = model.newState()
    model.logits(ids, state).eval()
    def mem(tag: String) = println(f"  memory $tag: active ${mlx.Mlx.activeMemory / 1e9}%.1f GB, cache ${mlx.Mlx.cacheMemory / 1e9}%.1f GB, " +
      f"peak ${mlx.Mlx.peakMemory / 1e9}%.1f GB")
    mem("after the prefill")
    if sys.env.contains("Q4_CLEAR") then { mlx.Mlx.clearCache(); mem("after clearCache") }
    def step(tag: String) =
      Qwen4.spent.clear()
      Qwen4.profile = true
      val t = System.nanoTime()
      model.logits(Array(16), state).eval()
      Qwen4.profile = false
      println(f"  $tag: step ${(System.nanoTime() - t) / 1e6}%.0f ms (moe ${Qwen4.spent.getOrElse("moe", 0L) / 1e6}%.0f)")
    step("first"); step("second")
    if sys.env.contains("Q4_TOUCH") then
      val other = model.newState()
      model.logits(ids.take(600), other).eval()
      other.close()
      step("after touching the weights with a 600-token prefill")
    Qwen4.spent.clear()
    Qwen4.profile = true
    val t = System.nanoTime()
    model.logits(Array(16), state).eval()
    Qwen4.profile = false
    println(f"  step ${(System.nanoTime() - t) / 1e6}%.0f ms; stages: " +
      Qwen4.spent.map((k, v) => f"$k ${v / 1e6}%.0f").mkString(", "))
  }

  test("as a Model (what okay-mlx runs): Generate.greedy, a snapshot restored, a checkpoint rewound") {
    need()
    val m: Model = model
    val prompt = QWEN4_PROMPT.toArray
    val stops = Set(248046, 248044)
    val full = Vector.newBuilder[Int]
    Generate.greedy(m, prompt, 14, stops.contains)(full += _)
    val tokens = full.result()
    println(s"  Generate.greedy: $tokens")
    // the session feeds the prompt another way than `logits` does: the rounding differs, and here the third word is
    // mlx_vlm's ("×": "17 × 23 equals 391.") where the direct path took "multiplied by"
    val text = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp")
    assume(text.isDefined, "the -4bit-text repository's tokenizer")
    val said = Chat.load(text.get).tokenizer.decode(tokens)
    println(s"  said: $said")
    assert(said.startsWith("17 ") && said.contains("391") && stops.contains(tokens.last), said)
    given mlx.Scope = new mlx.Scope
    // a snapshot after the prompt: continuing from it twice gives the same tokens
    val st = m.newState()
    m.logits(mlx.Mlx.ints(prompt, 1, prompt.length), st).eval()
    val snap = st.snapshot()
    def continueFrom(state: Model.State): Vector[Int] =
      var next = 16
      (0 until 6).toVector.map { _ =>
        val out = next
        next = mlx.Mlx.argmax(m.logits(mlx.Mlx.ints(Array(out), 1, 1), state), -1).toInts.head
        out
      }
    val first = continueFrom(st)
    val restored = m.restore(snap)
    val second = continueFrom(restored)
    println(s"  from the state: $first; from its snapshot: $second")
    assertEquals(second, first)
    // a checkpoint, three tokens fed, rewound: the same three give the same logits
    val cp = restored.checkpoint()
    val feed = mlx.Mlx.ints(Array(220, 17, 18), 1, 3)
    val before = m.logitsAll(feed, restored).toFloats
    assert(restored.rewind(cp, 0))
    val again = m.logitsAll(feed, restored).toFloats
    assertEquals(again.toVector, before.toVector)
    // back INTO a pass: two of its three tokens kept, what comes next as if they alone had been fed
    val (some, two) = (m.restore(snap), m.restore(snap))
    val at = some.checkpoint()
    m.logitsAll(feed, some).eval()
    assert(some.rewind(at, 2), "gone back into the pass exactly")
    at.close()
    m.logitsAll(mlx.Mlx.ints(Array(220, 17), 1, 2), two).eval()
    assertEquals(continueFrom(some), continueFrom(two))
  }

  test("the drift is the kernels' (printed): fed one token at a time, layers 0..2 are closer to mlx_vlm's (whose prefill runs each row alone)") {
    need()
    assume(reference.isDefined, "no layers.safetensors")
    val ref = reference.get
    given mlx.Scope = new mlx.Scope
    val ids = QWEN4_PROMPT.toArray
    val state = model.newState()
    val rows = ids.indices.map { t =>
      var h = model.embedStreams(mlx.Mlx.ints(Array(ids(t)), 1, 1))
      val outs = (0 until 3).map { i =>
        h = model.layer(i, h, state, Array(ids(t)))
        h.eval()
        mlx.Mlx.astype(h, mlx.Dtype.Float32)
      }
      outs
    }
    for i <- 0 until 3 do
      val joined = mlx.Mlx.concatenate(rows.map(_(i)), 1)
      val (mx, mean, scale) = distance(joined, ref(s"layer$i"))
      println(f"  layer $i one token at a time: max |Δ| $mx%.4f  relative ${mean / scale}%.5f")
  }

  test("layer 0 piece by piece, each on mlx_vlm's own input (printed): where the numbers leave its") {
    need()
    val f = java.nio.file.Path.of(sys.props("user.home"), "work", "my", "okay-desk-private", "qwen4", "layer0_ops.safetensors")
    assume(java.nio.file.Files.exists(f), "no layer0_ops.safetensors (dump_ops.py)")
    given mlx.Scope = new mlx.Scope
    val ref = mlx.Mlx.loadSafetensors(f.toString)
    val pieces = model.probe0(ref).toMap
    // which is nearer the true value (float32 from the dequantized weights): ours, or mlx_vlm's?
    val truth = pieces("sh_gate_exact")
    val (_, ours, s0) = distance(mlx.Mlx.astype(pieces("sh_gate"), mlx.Dtype.Float32), truth)
    val (_, theirs, _) = distance(ref("sh_gate"), truth)
    println(f"  sh_gate against the exact value: ours ${ours / s0}%.5f, mlx_vlm's ${theirs / s0}%.5f (relative mean error)")
    for (name, got) <- pieces if ref.contains(name) do
      val (mx, mean, scale) = distance(mlx.Mlx.astype(got, mlx.Dtype.Float32), ref(name))
      println(f"  $name%-13s max |Δ| $mx%.5f  mean |Δ| $mean%.6f  mean |ref| $scale%.5f  relative ${mean / scale}%.5f")
  }

  test("where a prefill chunk's time goes (printed): a 512-token chunk at the end of Q4_DEPTH tokens (default 8192)") {
    need()
    val f = java.nio.file.Path.of(sys.props("user.home"), "work", "my", "okay-desk-private", "qwen4", "long_ref.json")
    assume(java.nio.file.Files.exists(f), "no long_ref.json")
    val all = Json.fromText(java.nio.file.Files.readString(f))("ids").list.map(_.int).toArray
    given mlx.Scope = new mlx.Scope
    mlx.Mlx.setCacheLimit(1000000000L)
    val state = model.newState()
    val depth = sys.env.get("Q4_DEPTH").map(_.toInt).getOrElse(8192)
    val deep = Array.tabulate(depth)(i => all(i % all.length))
    model.logits(deep.take(depth - 512), state).eval()
    Qwen4.spent.clear()
    Qwen4.profile = true
    val t = System.nanoTime()
    model.logits(deep.slice(depth - 512, depth), state).eval()
    Qwen4.profile = false
    println(f"  chunk of 512: ${(System.nanoTime() - t) / 1e6}%.0f ms = ${512 / ((System.nanoTime() - t) / 1e9)}%.0f tok/s; stages (ms): " +
      Qwen4.spent.map((k, v) => f"$k ${v / 1e6}%.0f").mkString(", "))
  }

  test("prefill speed at depth (printed): Q4_DEPTH tokens (default 24000)") {
    need()
    val f = java.nio.file.Path.of(sys.props("user.home"), "work", "my", "okay-desk-private", "qwen4", "long_ref.json")
    assume(java.nio.file.Files.exists(f), "no long_ref.json")
    val base = Json.fromText(java.nio.file.Files.readString(f))("ids").list.map(_.int).toArray
    val n = sys.env.get("Q4_DEPTH").map(_.toInt).getOrElse(24000)
    val ids = Array.tabulate(n)(i => base(i % base.length))
    given mlx.Scope = new mlx.Scope
    mlx.Mlx.setCacheLimit(1000000000L)
    val st = model.newState()
    val t = System.nanoTime()
    model.logits(ids, st).eval()
    val s = (System.nanoTime() - t) / 1e9
    st.close()
    println(f"  prefill $n tokens: $s%.1f s = ${n / s}%.0f tok/s")
  }
