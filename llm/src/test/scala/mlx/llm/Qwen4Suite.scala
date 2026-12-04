package mlx.llm

import okay.effects.json.Json

import java.nio.file.Files

/** Qwen4-35B-A3B (mlx-community oQ4e-mtp), when it is in the HuggingFace cache: the config read, the loader's tensor
 * names equal to the checkpoint's (both ways: none missing, none left over but the vision tower's and the MTP's) */
class Qwen4Suite extends munit.FunSuite:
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
    val text = Models.snapshot("mlx-community/Qwen4-35B-A3B-4bit-text")
    assume(text.isDefined, "mlx-community/Qwen4-35B-A3B-4bit-text is not in the HuggingFace cache")
    val chat = Chat.load(text.get)
    val ids = chat.ask("What is 17*23? Answer in one sentence.", Map("enable_thinking" -> false)).toVector
    assertEquals(ids, QWEN4_PROMPT)
  }
