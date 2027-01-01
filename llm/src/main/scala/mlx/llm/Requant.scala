package mlx.llm

import okay.effects.json.Json

import java.nio.file.{Files, Path, StandardCopyOption}
import mlx.*
import mlx.Mlx.*

/** A QWEN4 MODEL DIRECTORY WITH SOME LAYERS' EXPERTS AT OTHER WIDTHS (the writer behind `Squeeze.allocate`): each
 * named layer's `switch_mlp` gate, up and down read back to dense (from the width the config says), quantized again at
 * the width asked (MLX's own quantizer, the packing every loader reads), the new width and group written in the
 * config's `quantization` as a module override — which `Qwen4Config` and the hot cache's slot buffers already follow
 * (a slot's size is its layer's). A shard no asked layer is in is hard-linked, not copied. The source is whatever 4-bit
 * the model was made at, not bf16: a squeeze from it compounds the error. */
object Requant:
  private val projections = Vector("gate_proj", "up_proj", "down_proj")

  /** `bits(layer)`: that layer's experts' new width (2, 4 or 8: the widths a uint32 holds whole; 3, 5, 6 pack
   * otherwise). `planes`: the high bits of the codes there are, 2 of 4 (`Planes`, on the file by
   * `PlanesFile`: a few MB of memory, not a shard), not quantized again */
  def experts(dir: Path, out: Path, bits: Map[Int, Int], groupSize: Int = 64, planes: Boolean = false): Unit =
    require(!Files.exists(out) || !Files.isSameFile(dir, out), "the model itself is not written over")
    require(bits.values.forall(b => Set(2, 4, 8)(b)), s"widths 2, 4 and 8 only: ${bits.values.toSet}")
    if !planes then Mlx.init()
    val config = Json.fromText(Files.readString(dir.resolve("config.json")))
    val quant = config("quantization")
    val (gs0, bits0) = (quant("group_size").int, quant("bits").int)
    val old: Map[String, (Int, Int)] =
      quant.record.collect { case (k, o: Json.Obj) => k -> (o("group_size").int, o("bits").int) }.toMap
    if planes then
      require(bits.values.forall(_ == 2), "planes: 2 bits of 4")
      require((for l <- bits.keys; p <- projections yield old.getOrElse(module(l, p), (gs0, bits0)))
        .forall(_ == (groupSize, 4)), s"planes: of 4-bit codes in groups of $groupSize")
    def module(layer: Int, proj: String) = s"${Qwen4Names.P}layers.$layer.mlp.switch_mlp.$proj"
    Files.createDirectories(out)
    for f <- Files.list(dir).toArray.map(_.asInstanceOf[Path]) if !f.getFileName.toString.endsWith(".safetensors") &&
        f.getFileName.toString != "config.json" do
      Files.copy(f, out.resolve(f.getFileName.toString), StandardCopyOption.REPLACE_EXISTING)
    val wanted = bits.flatMap((l, b) => projections.map(p => module(l, p) -> b))
    for shard <- SafeTensors.shards(dir) do
      val target = out.resolve(shard.getFileName.toString)
      Files.deleteIfExists(target)
      val names = SafeTensors.header(shard).tensors.map(_._1)
      if !names.exists(n => wanted.keys.exists(m => n.startsWith(m + "."))) then
        // the file itself: a link to a link (HuggingFace's cache) would point to nothing from here
        try Files.createLink(target, shard.toRealPath()) catch case _: Exception => Files.copy(shard, target)
      else if planes then PlanesFile.write(shard, target, wanted.keySet)
      else
        val sc = new Scope
        given Scope = sc
        try
          val tensors = Mlx.loadSafetensors(shard.toString)
          val changed = wanted.filter((m, _) => tensors.contains(s"$m.weight")).toVector.sortBy(_._1)
          val replaced = changed.flatMap { (m, b) =>
            val (gs, bt) = old.getOrElse(m, (gs0, bits0))
            val inner = new Scope
            try
              given Scope = inner
              val (w0, s0, b0) = (tensors(s"$m.weight"), tensors(s"$m.scales"), tensors(s"$m.biases"))
              val (w, s, bi) = quantize(astype(dequantize(w0, s0, b0, gs, bt), Dtype.BFloat16), groupSize, b)
              val r = Seq(s"$m.weight" -> w, s"$m.scales" -> s, s"$m.biases" -> bi)
              evalAll(r.map(_._2))
              // moved out of the inner scope, which frees the rest (the dense copy)
              r.map((n, a) => n -> a.moveTo(sc))
            finally inner.close()
          }
          val keep = tensors.toSeq.filterNot((n, _) => replaced.exists(_._1 == n))
          Mlx.saveSafetensors(target.toString, keep ++ replaced, Map("format" -> "mlx"))
        finally sc.close()
    // the config: the new widths as module overrides
    val overrides = wanted.map((m, b) => m -> Json.obj("group_size" -> Json.Num(groupSize), "bits" -> Json.Num(b)))
    val merged = Json.Obj(quant.record.filterNot((k, _) => overrides.contains(k)) ++ overrides)
    val cfg = config.record.map {
      case ("quantization", _) => "quantization" -> merged
      case ("quantization_config", _) => "quantization_config" -> merged
      case kv => kv
    }
    Files.writeString(out.resolve("config.json"), Json.Obj(cfg).render)

  /** the model `dir` into `out` with each layer's `exact` experts as they are and the others as coarse as at 2 bits,
   * all in the 4-bit format (`PlanesFile.blur`): what keeping some exact loses, measured before anything that saves
   * memory is built */
  def blurred(dir: Path, out: Path, exact: Map[Int, Set[Int]]): Unit =
    require(!Files.exists(out) || !Files.isSameFile(dir, out), "the model itself is not written over")
    val quant = Json.fromText(Files.readString(dir.resolve("config.json")))("quantization")
    val wanted = exact.flatMap((l, es) => projections.map(p => s"${Qwen4Names.P}layers.$l.mlp.switch_mlp.$p" -> es))
    for m <- wanted.keys do
      val q = quant.field(m).collect { case o: Json.Obj => o }.getOrElse(quant)
      require(q("bits").int == 4, s"$m: its codes are not of 4 bits")
    Files.createDirectories(out)
    for f <- Files.list(dir).toArray.map(_.asInstanceOf[Path]) do
      val target = out.resolve(f.getFileName.toString)
      if !f.getFileName.toString.endsWith(".safetensors") then
        Files.copy(f, target, StandardCopyOption.REPLACE_EXISTING)
      else if SafeTensors.header(f).tensors.exists((n, _) => wanted.contains(n.take(n.lastIndexOf('.')))) then
        PlanesFile.blur(f, target, wanted)
      else
        Files.deleteIfExists(target)
        try Files.createLink(target, f.toRealPath()) catch case _: Exception => Files.copy(f, target)
