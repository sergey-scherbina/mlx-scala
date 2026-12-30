package mlx.llm

import okay.effects.json.Json

import java.nio.{ByteBuffer, ByteOrder}
import java.nio.channels.FileChannel
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path, StandardCopyOption, StandardOpenOption}

/**
 * `Planes` ON A FILE, a few MB at a time: the 4-bit codes' two high bits taken word by word, no MLX, no GPU and no
 * shard in memory (`Mlx.saveSafetensors` holds a whole one, 5 GB) — a model squeezed beside one that is serving on a
 * machine with nothing to spare. The numbers are `Planes.top`'s, bit for bit.
 */
object PlanesFile:
  private val piece = 4 << 20

  /** two words of eight 4-bit codes to one of sixteen 2-bit ones: each code's high half */
  def word(a: Int, b: Int): Int = half(a) | (half(b) << 16)
  private def half(x: Int): Int =
    val y = (x >>> 2) & 0x33333333
    val z = (y | (y >>> 2)) & 0x0f0f0f0f
    val w = (z | (z >>> 4)) & 0x00ff00ff
    (w | (w >>> 8)) & 0xffff

  private def float(b: Short): Float = java.lang.Float.intBitsToFloat(b << 16)
  /** to the nearest bfloat16, a tie to the even one */
  private def bf16(f: Float): Short =
    val i = java.lang.Float.floatToRawIntBits(f)
    ((i + 0x7fff + ((i >>> 16) & 1)) >>> 16).toShort

  /** `src` to `dst`, the quantized `modules` (`<m>.weight` U32 of 4-bit codes, `<m>.scales`, `<m>.biases` BF16) at 2
   * bits, every other tensor's bytes as they are; `dst` appears whole or not at all */
  def write(src: Path, dst: Path, modules: Set[String]): Unit =
    val h = SafeTensors.header(src)
    def range(t: Json): (Long, Long) =
      val Vector(from, to) = t("data_offsets").list.map(_.long): @unchecked
      (from, to)
    val all = h.tensors.sortBy((_, t) => range(t)._1)
    val byName = all.toMap
    def cut(name: String): Boolean = name.endsWith(".weight") && modules(name.stripSuffix(".weight"))
    for m <- modules if byName.contains(s"$m.weight") do
      require(byName(s"$m.weight")("dtype").string == "U32", s"$m: its codes are not packed in uint32")
      for x <- Seq("scales", "biases") do
        require(byName(s"$m.$x")("dtype").string == "BF16", s"$m.$x is not bfloat16")
    var at = 0L
    val placed = all.map { (name, t) =>
      val (from, to) = range(t)
      val n = if cut(name) then (to - from) / 2 else to - from
      val shape = t("shape").list.map(_.long)
      val now = if cut(name) then shape.init :+ shape.last / 2 else shape
      val e = name -> Json.obj("dtype" -> t("dtype"), "shape" -> Json.Arr(now.map(d => Json.num(d.toDouble))),
        "data_offsets" -> Json.Arr(Vector(Json.num(at.toDouble), Json.num((at + n).toDouble))))
      at += n
      e
    }
    val meta = h.json.field("__metadata__").map("__metadata__" -> _).toVector
    val text = Json.Obj(meta ++ placed).render.getBytes(UTF_8)
    val pad = ((-(8 + text.length)) % 64 + 64) % 64
    val tmp = dst.resolveSibling(dst.getFileName.toString + ".part")
    val in = FileChannel.open(src, StandardOpenOption.READ)
    val out = FileChannel.open(tmp, StandardOpenOption.CREATE, StandardOpenOption.WRITE,
      StandardOpenOption.TRUNCATE_EXISTING)
    def put(b: ByteBuffer): Unit = while b.hasRemaining do out.write(b)
    val buffer = ByteBuffer.allocateDirect(piece).order(ByteOrder.LITTLE_ENDIAN)
    def read(from: Long, n: Int): ByteBuffer =
      buffer.clear().limit(n)
      while buffer.hasRemaining do
        if in.read(buffer, from + buffer.position()) < 0 then throw java.io.EOFException(src.toString)
      buffer.flip()
    try
      put(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(text.length.toLong + pad).flip())
      put(ByteBuffer.wrap(text ++ Array.fill(pad)(' '.toByte)))
      for (name, t) <- all do
        val (from, to) = range(t)
        val module = name.take(name.lastIndexOf('.'))
        // a bias moves by its own scale, which lies elsewhere in the file
        val steps = Option.when(modules(module) && name.endsWith(".biases")) {
          val (s, e) = range(byName(s"$module.scales"))
          require(e - s == to - from, s"$module: as many scales as biases")
          val b = ByteBuffer.allocate((e - s).toInt).order(ByteOrder.LITTLE_ENDIAN)
          while b.hasRemaining do
            if in.read(b, h.base + s + b.position()) < 0 then throw java.io.EOFException(src.toString)
          b.flip().asShortBuffer()
        }
        var pos = from
        while pos < to do
          val n = math.min(piece.toLong, to - pos).toInt
          val b = read(h.base + pos, n)
          if cut(name) then
            var i = 0
            while i < n do { b.putInt(i / 2, word(b.getInt(i), b.getInt(i + 4))); i += 8 }
            b.limit(n / 2)
          else if modules(module) && name.endsWith(".scales") then
            for i <- 0 until n by 2 do b.putShort(i, bf16(float(b.getShort(i)) * 4f))
          else steps.foreach { of =>
            for i <- 0 until n by 2 do
              b.putShort(i, bf16(float(b.getShort(i)) + float(of.get(((pos - from + i) / 2).toInt)) * 1.5f))
          }
          put(b)
          pos += n
      out.force(true)
    finally
      in.close()
      out.close()
    Files.move(tmp, dst, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)

  /** A WIDTH TRIED WITHOUT ITS SAVING: of `src` the experts of the modules `exact` names, still at 4 bits, but
   * every expert not in its module's set with the two low bits of its codes cleared and its bias moved to their
   * middle: the numbers the 2-bit file gives, in the format of the exact ones beside them. So "these exact, those
   * coarse" is measured with one set of weights in memory, at the model's own speed; `dst` holds those tensors only */
  def blur(src: Path, dst: Path, exact: Map[String, Set[Int]]): Unit =
    val h = SafeTensors.header(src)
    def range(t: Json): (Long, Long) =
      val Vector(from, to) = t("data_offsets").list.map(_.long): @unchecked
      (from, to)
    val byName = h.tensors.toMap
    val ours = h.tensors.filter((n, _) => exact.contains(n.take(n.lastIndexOf('.')))).sortBy((_, t) => range(t)._1)
    var at = 0L
    val placed = ours.map { (name, t) =>
      val want = if name.endsWith(".weight") then "U32" else "BF16"
      require(t("dtype").string == want, s"$name: $want is wanted")
      val (from, to) = range(t)
      val e = name -> Json.obj("dtype" -> t("dtype"), "shape" -> t("shape"),
        "data_offsets" -> Json.Arr(Vector(Json.num(at.toDouble), Json.num((at + to - from).toDouble))))
      at += to - from
      e
    }
    val text = Json.Obj(placed.toVector).render.getBytes(UTF_8)
    val pad = ((-(8 + text.length)) % 64 + 64) % 64
    val tmp = dst.resolveSibling(dst.getFileName.toString + ".part")
    val in = FileChannel.open(src, StandardOpenOption.READ)
    val out = FileChannel.open(tmp, StandardOpenOption.CREATE, StandardOpenOption.WRITE,
      StandardOpenOption.TRUNCATE_EXISTING)
    def put(b: ByteBuffer): Unit = while b.hasRemaining do out.write(b)
    /** one expert's part of a tensor */
    def part(t: Json, expert: Int): ByteBuffer =
      val (from, to) = range(t)
      val n = (to - from) / t("shape").list.head.long
      val b = ByteBuffer.allocate(n.toInt).order(ByteOrder.LITTLE_ENDIAN)
      while b.hasRemaining do
        if in.read(b, h.base + from + expert * n + b.position()) < 0 then throw java.io.EOFException(src.toString)
      b.flip()
    try
      put(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(text.length.toLong + pad).flip())
      put(ByteBuffer.wrap(text ++ Array.fill(pad)(' '.toByte)))
      for (name, t) <- ours do
        val module = name.take(name.lastIndexOf('.'))
        for e <- 0 until t("shape").list.head.int do
          val b = part(t, e)
          if !exact(module)(e) then
            if name.endsWith(".weight") then
              for i <- 0 until b.limit by 4 do b.putInt(i, b.getInt(i) & 0xcccccccc)
            else if name.endsWith(".biases") then
              val steps = part(byName(s"$module.scales"), e)
              for i <- 0 until b.limit by 2 do
                b.putShort(i, bf16(float(b.getShort(i)) + float(steps.getShort(i)) * 1.5f))
          put(b)
      out.force(true)
    finally
      in.close()
      out.close()
    Files.move(tmp, dst, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
