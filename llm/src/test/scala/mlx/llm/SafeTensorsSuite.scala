package mlx.llm

import java.nio.file.Files
import mlx.*
import mlx.Mlx.*

/** weights mapped: an unaligned file's aligned copy, the same values; a model mapped, the same tokens */
class SafeTensorsSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(10, "min")
  Mlx.init()

  test("an unaligned file: its aligned copy maps, the values as read"):
    val dir = Files.createTempDirectory("safetensors")
    given s: Scope = new Scope
    val a = astype(ints(Array.range(0, 1000), 10, 100), Dtype.UInt32)
    val b = astype(ints(Array.range(0, 30), 3, 10), Dtype.BFloat16)
    // a key whose length leaves the header's end off a multiple of 4
    var key = "weight"
    val file = dir.resolve("m.safetensors")
    while { saveSafetensors(file.toString, Seq(key -> a, "b" -> b)); SafeTensors.header(file).aligned } do
      key = key + "x"
      Files.delete(file)
    val copy = SafeTensors.alignedOf(file, dir.resolve("aligned"))
    assert(copy != file && SafeTensors.header(copy).aligned)
    assertEquals(SafeTensors.alignedOf(copy, dir.resolve("aligned")), copy)
    val read = loadSafetensors(file.toString)
    val mapped = SafeTensors.map(copy)
    for k <- Seq(key, "b") do
      assertEquals(mapped(k).shape, read(k).shape)
      assertEquals(mapped(k).dtype, read(k).dtype)
      val diff = subtract(astype(mapped(k), Dtype.Float32), astype(read(k), Dtype.Float32))
      assertEquals(sum(reshape(multiply(diff, diff), -1), 0).eval().itemFloat, 0f)
    s.close()

  test("two models' files of one name and one size: two aligned copies, each its own values"):
    val dir = Files.createTempDirectory("safetensors")
    given s: Scope = new Scope
    def written(at: java.nio.file.Path, from: Int) =
      val a = astype(ints(Array.range(from, from + 1000), 10, 100), Dtype.UInt32)
      var key = "weight"
      Files.createDirectories(at)
      val file = at.resolve("model.safetensors")
      while { saveSafetensors(file.toString, Seq(key -> a)); SafeTensors.header(file).aligned } do
        key = key + "x"
        Files.delete(file)
      (file, key)
    val (one, k1) = written(dir.resolve("one"), 0)
    val (two, k2) = written(dir.resolve("two"), 5000)
    assertEquals(k1, k2)
    assertEquals(Files.size(one), Files.size(two))
    val root = dir.resolve("aligned")
    val (c1, c2) = (SafeTensors.alignedOf(one, root), SafeTensors.alignedOf(two, root))
    assertNotEquals(c1, c2)
    assertEquals(SafeTensors.map(c2)(k2).eval().shape, Seq(10, 100))
    val diff = subtract(astype(SafeTensors.map(c2)(k2), Dtype.Float32), astype(loadSafetensors(two.toString)(k2),
      Dtype.Float32))
    assertEquals(sum(reshape(multiply(diff, diff), -1), 0).eval().itemFloat, 0f)
    s.close()

  test("an unaligned file aligned in place, through its link: the values as read"):
    val dir = Files.createTempDirectory("safetensors")
    given s: Scope = new Scope
    val a = astype(ints(Array.range(0, 1000), 10, 100), Dtype.UInt32)
    var key = "w"
    val blob = dir.resolve("blob.safetensors")   // MLX names a file it writes so
    while { saveSafetensors(blob.toString, Seq(key -> a)); SafeTensors.header(blob).aligned } do key = key + "x"
    val link = Files.createSymbolicLink(dir.resolve("m.safetensors"), blob)
    val before = loadSafetensors(link.toString)(key)
    assertEquals(SafeTensors.alignInPlace(link), link)
    assert(Files.isSymbolicLink(link) && SafeTensors.header(blob).aligned)
    assert(Files.list(dir).toArray.length == 2, "nothing left beside it")
    val mapped = SafeTensors.map(link)(key)
    val diff = subtract(astype(mapped, Dtype.Float32), astype(before, Dtype.Float32))
    assertEquals(sum(reshape(multiply(diff, diff), -1), 0).eval().itemFloat, 0f)
    s.close()

  test("a tensor off inside the data: put in another order, the values and the metadata as read"):
    val dir = Files.createTempDirectory("safetensors")
    given s: Scope = new Scope
    // written by hand: MLX would order them itself. One BF16 number puts the U32 after it 2 bytes off
    val rnd = new scala.util.Random(7)
    val parts = Vector(("first", "U32", Seq(3, 5), 60), ("odd", "BF16", Seq(1), 2), ("next", "U32", Seq(50, 7), 1400),
      ("bytes", "U8", Seq(3), 3), ("long", "I64", Seq(2), 16), ("half", "BF16", Seq(4, 2), 16))
      .map((k, t, sh, n) => (k, t, sh, { val b = new Array[Byte](n); rnd.nextBytes(b); b }))
    val at = parts.scanLeft(0)(_ + _._4.length)
    val fields = parts.zip(at).map { case ((k, t, sh, b), from) =>
      s""""$k":{"dtype":"$t","shape":[${sh.mkString(",")}],"data_offsets":[$from,${from + b.length}]}""" }
    val head = (fields :+ """"__metadata__":{"format":"mlx"}""").mkString("{", ",", "}")
    val text = (head + " " * ((64 - (head.length + 8) % 64) % 64)).getBytes("UTF-8")
    val file = dir.resolve("m.safetensors")
    val size = java.nio.ByteBuffer.allocate(8).order(java.nio.ByteOrder.LITTLE_ENDIAN).putLong(text.length.toLong).array
    Files.write(file, size ++ text ++ parts.flatMap(_._4))
    assert(SafeTensors.header(file).base % 64 == 0 && !SafeTensors.header(file).aligned)
    SafeTensors.alignInPlace(file)
    val h = SafeTensors.header(file)
    assert(h.aligned && h.base % 64 == 0)
    assertEquals(h.json("__metadata__")("format").string, "mlx")
    val whole = Files.readAllBytes(file)
    val places = SafeTensors.locate(file)
    assertEquals(places.keySet, parts.map(_._1).toSet)
    for (k, _, sh, b) <- parts do
      val t = places(k)
      assertEquals(t.shape, sh.toVector)
      assertEquals(whole.slice(t.offset.toInt, (t.offset + t.nbytes).toInt).toVector, b.toVector, k)
    // no gap and nothing over: readers of the format refuse a file with either
    val ends = places.values.toVector.sortBy(_.offset).foldLeft(h.base) { (e, t) =>
      assertEquals(t.offset, e); e + t.nbytes }
    assertEquals(ends, whole.length.toLong)
    assertEquals(loadSafetensors(file.toString).keySet, places.keySet)
    val once = Files.getLastModifiedTime(file)
    SafeTensors.alignInPlace(file)
    assertEquals(Files.getLastModifiedTime(file), once)
    s.close()

  test("a model mapped: the tokens as read"):
    val dir = Models.snapshot("mlx-community/Qwen3-4B-4bit")
    assume(dir.isDefined, "mlx-community/Qwen3-4B-4bit is not in the HuggingFace cache")
    val chat = Chat.load(dir.get)
    val prompt = chat.ask("Name three colors.", Map("enable_thinking" -> false))
    def run(mapped: Boolean) =
      val model = Model.load(dir.get, mapped)
      val session = Session(model, prompt, 24, chat.stops)
      val out = Iterator.continually(session.next()).takeWhile(_.isDefined).flatten.toVector
      session.close()
      model.close()
      out
    assertEquals(run(mapped = true), run(mapped = false))
