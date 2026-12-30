package mlx.llm

import okay.effects.json.Json

import java.nio.file.Files
import mlx.*
import mlx.Mlx.*

class RequantSuite extends munit.FunSuite:
  private val p = Qwen4Names.P

  test("Requant.experts: the named layer's experts at 2 bits, the others and the other shards as they were"):
    Mlx.init()
    given sc: Scope = new Scope
    val dir = Files.createTempDirectory("requant-src")
    val out = Files.createTempDirectory("requant-out").resolve("m")
    val rnd = new scala.util.Random(7)
    def dense() = floats(Array.fill(2 * 64 * 128)(rnd.nextGaussian().toFloat), 2, 64, 128)
    val sources = for l <- 0 to 1; proj <- Seq("gate_proj", "up_proj", "down_proj") yield (l, proj, dense())
    val tensors = sources.flatMap { (l, proj, d) =>
      val (w, s, b) = quantize(astype(d, Dtype.BFloat16), 64, 4)
      val m = s"${p}layers.$l.mlp.switch_mlp.$proj"
      Seq(s"$m.weight" -> w, s"$m.scales" -> s, s"$m.biases" -> b)
    }
    evalAll(tensors.map(_._2))
    Mlx.saveSafetensors(dir.resolve("model-00001-of-00002.safetensors").toString, tensors, Map("format" -> "mlx"))
    val other = Seq("language_model.model.norm.weight" -> floats(Array.fill(8)(1f), 8))
    Mlx.saveSafetensors(dir.resolve("model-00002-of-00002.safetensors").toString, other, Map("format" -> "mlx"))
    Files.writeString(dir.resolve("config.json"),
      """{"model_type": "x", "quantization": {"group_size": 64, "bits": 4}}""")
    Files.writeString(dir.resolve("tokenizer.json"), "{}")

    Requant.experts(dir, out, Map(0 -> 2))

    val cfg = Json.fromText(Files.readString(out.resolve("config.json")))
    val q = cfg("quantization")
    assertEquals(q("bits").int, 4)
    assertEquals(q(s"${p}layers.0.mlp.switch_mlp.gate_proj")("bits").int, 2)
    assertEquals(q(s"${p}layers.0.mlp.switch_mlp.down_proj")("group_size").int, 64)
    assert(q.field(s"${p}layers.1.mlp.switch_mlp.gate_proj").isEmpty)
    assert(Files.exists(out.resolve("tokenizer.json")))
    assertEquals(Files.readAllBytes(out.resolve("model-00002-of-00002.safetensors")).toList,
      Files.readAllBytes(dir.resolve("model-00002-of-00002.safetensors")).toList)

    val now = Mlx.loadSafetensors(out.resolve("model-00001-of-00002.safetensors").toString)
    def err(l: Int, proj: String, bits: Int): Double =
      val m = s"${p}layers.$l.mlp.switch_mlp.$proj"
      val back = dequantize(now(s"$m.weight"), now(s"$m.scales"), now(s"$m.biases"), 64, bits)
      val d = sources.find(s => s._1 == l && s._2 == proj).get._3
      val diff = subtract(astype(back, Dtype.Float32), d)
      val sq = multiply(diff, diff).toFloats
      sq.map(_.toDouble).sum / sq.length
    assertEquals(now(s"${p}layers.0.mlp.switch_mlp.gate_proj.weight").shape.toList, List(2, 64, 128 * 2 / 32))
    assertEquals(now(s"${p}layers.1.mlp.switch_mlp.gate_proj.weight").shape.toList, List(2, 64, 128 * 4 / 32))
    val cut = out.resolveSibling("planes")
    Requant.experts(dir, cut, Map(0 -> 2), planes = true)
    val high = Mlx.loadSafetensors(cut.resolve("model-00001-of-00002.safetensors").toString)
    val m = s"${p}layers.0.mlp.switch_mlp.gate_proj"
    val byHand = Planes.top(tensors.toMap.apply(s"$m.weight"), tensors.toMap.apply(s"$m.scales"),
      tensors.toMap.apply(s"$m.biases"), 64, 4, 2)
    def bits(a: Arr) = contiguous(astype(a, Dtype.Float32)).toFloats.toList
    // the codes read at scale 1, the scales and the biases: each as Planes.top makes it, bit for bit
    val (one, none) = (floats(Array.fill(2 * 64 * 2)(1f), 2, 64, 2), floats(Array.fill(2 * 64 * 2)(0f), 2, 64, 2))
    assertEquals(bits(dequantize(high(s"$m.weight"), one, none, 64, 2)), bits(dequantize(byHand._1, one, none, 64, 2)))
    assertEquals(bits(high(s"$m.scales")), bits(byHand._2))
    assertEquals(bits(high(s"$m.biases")), bits(byHand._3))
    val same = s"${p}layers.1.mlp.switch_mlp.up_proj"
    assertEquals(bits(dequantize(high(s"$same.weight"), high(s"$same.scales"), high(s"$same.biases"), 64, 4)),
      bits(dequantize(tensors.toMap.apply(s"$same.weight"), tensors.toMap.apply(s"$same.scales"),
        tensors.toMap.apply(s"$same.biases"), 64, 4)))
    assert(SafeTensors.header(cut.resolve("model-00001-of-00002.safetensors")).aligned)
    // expert 1 exact, expert 0 coarse, both in the 4-bit format: the exact bits, and the 2-bit file's numbers
    val blurred = out.resolveSibling("blurred")
    Requant.blurred(dir, blurred, Map(0 -> Set(1)))
    for f <- Seq("config.json", "model-00002-of-00002.safetensors") do
      assertEquals(Files.readAllBytes(blurred.resolve(f)).toList, Files.readAllBytes(dir.resolve(f)).toList)
    val file = blurred.resolve("model-00001-of-00002.safetensors")
    assert(SafeTensors.header(file).aligned)
    val mixed = Mlx.loadSafetensors(file.toString)
    assertEquals(mixed.size, tensors.size)
    assertEquals(bits(dequantize(mixed(s"$same.weight"), mixed(s"$same.scales"), mixed(s"$same.biases"), 64, 4)),
      bits(dequantize(high(s"$same.weight"), high(s"$same.scales"), high(s"$same.biases"), 64, 4)))
    for proj <- Seq("gate_proj", "up_proj", "down_proj") do
      val m = s"${p}layers.0.mlp.switch_mlp.$proj"
      def expert(t: collection.Map[String, Arr], e: Int, width: Int) =
        bits(slice(dequantize(t(s"$m.weight"), t(s"$m.scales"), t(s"$m.biases"), 64, width), Seq(e, 0, 0),
          Seq(e + 1, 64, 128)))
      assertEquals(expert(mixed, 1, 4), expert(tensors.toMap, 1, 4))
      assertEquals(expert(mixed, 0, 4), expert(high, 0, 2))
    val e2 = err(0, "gate_proj", 2); val e4 = err(1, "gate_proj", 4)
    assert(e2 < 0.5, s"2 bits: mean squared error $e2 against a unit-variance weight")
    assert(e2 > e4 * 4, s"2 bits ($e2) should be much worse than 4 ($e4)")
