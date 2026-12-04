package mlx.llm

import okay.effects.json.Json

import java.nio.file.Files

/** Qwen4-35B-A3B (mlx-community oQ4e-mtp), when it is in the HuggingFace cache: the config read, the loader's tensor
 * names equal to the checkpoint's (both ways: none missing, none left over but the vision tower's and the MTP's) */
class Qwen4Suite extends munit.FunSuite:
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
