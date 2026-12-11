package mlx.llm

import mlx.*
import mlx.Mlx.*
import okay.effects.json.Json

/** PREFIXES AS BLOCK TABLES on disk (okay-mlx `specs/context-log.md`): a block written once however many prefixes
 * share it, loaded once and shared in memory, swept only when no manifest names it, deleted after a grace. Qwen3-4B. */
class PrefixBlockSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(10, "min")
  private def msg(role: String, text: String) = Json.obj("role" -> Json.Str(role), "content" -> Json.Str(text))
  private val system = msg("system", "You are a terse assistant. " * 260)

  private def blockNames(store: PrefixStore): Set[String] =
    PrefixStore.files(store.dir.resolve("blocks")).map(_.getFileName.toString.stripSuffix(".safetensors")).toSet

  private def manifests(store: PrefixStore): Vector[PrefixStore.Manifest] =
    PrefixStore.files(store.dir).filter(_.getFileName.toString.endsWith(".json"))
      .flatMap(p => PrefixStore.manifestOf(p))

  test("mlx-community/Qwen3-4B-4bit: blocks written once, shared in memory, swept with no manifest left"):
    val repo = "mlx-community/Qwen3-4B-4bit"
    val md = Models.snapshot(repo)
    assume(md.isDefined, s"$repo is not in the HuggingFace cache")
    val chat = Chat.load(md.get)
    val model = Model.load(md.get, mapped = true)
    val root = java.nio.file.Files.createTempDirectory("prefix-blocks")
    val prompt = chat.prompt(Seq(system, msg("user", "What is the capital of Japan?")), Nil,
      Map("enable_thinking" -> false))
    assert(prompt.length > 1400, prompt.length)
    val (a, b) = (1100, 1300)
    val s = new Scope
    given Scope = s
    val state = model.newState()
    model.logits(ints(prompt.take(a), 1, a), state).eval()
    val snapA = state.snapshot()
    model.logits(ints(prompt.slice(a, b), 1, b - a), state).eval()
    val snapB = state.snapshot()
    val store = PrefixStore.forModel(root, md.get, model)
    store.save(prompt.take(a), snapA)
    store.save(prompt.take(b), snapB)
    // two manifests, and the blocks of the two prefixes written once: the union, not the sum
    val ms = manifests(store)
    val ma = ms.find(_.tokens.length == a).get
    val mb = ms.find(_.tokens.length == b).get
    assertEquals(ms.length, 2)
    assertEquals(ma.blocks.length, (a + KvCache.block - 1) / KvCache.block)
    assertEquals(mb.blocks.length, (b + KvCache.block - 1) / KvCache.block)
    assertEquals(ma.blocks.take(ma.blocks.length - 1), mb.blocks.take(ma.blocks.length - 1))
    assertEquals(blockNames(store), (ma.blocks ++ mb.blocks).toSet)

    // loaded again: the shared blocks are one set of arrays, held twice
    val again = PrefixStore.forModel(root, md.get, model)
    val sa = again.load(prompt.take(a), a).get._2
    val sb = again.load(prompt.take(b), b).get._2
    val (ka, kb) = (sa.kvBlocks.head._2, sb.kvBlocks.head._2)
    assert(ka.store eq kb.store, "the loaded snapshots share no store")
    assertEquals(ka.table.nn.take(ma.blocks.length - 1).toVector, kb.table.nn.take(ma.blocks.length - 1).toVector)
    assertEquals(ka.store.refsOf(ka.table.nn(0)), 2)
    // the values read back are the ones written
    val written = snapA.kvBlocks.head._2.tensors(0).toMap
    val read = ka.tensors(0).toMap
    assertEquals(read("0.k").toFloats.toVector, written("0.k").toFloats.toVector)

    // no manifest names them: swept, then deleted
    val pathA = PrefixStore.files(store.dir).find(p => PrefixStore.manifestOf(p).exists(_.tokens.length == a)).get
    java.nio.file.Files.delete(pathA)
    again.gc(graceMs = 0)
    assertEquals(blockNames(again), mb.blocks.toSet)
    val pathB = PrefixStore.files(store.dir).find(p => PrefixStore.manifestOf(p).exists(_.tokens.length == b)).get
    java.nio.file.Files.delete(pathB)
    // older than the grace, the blocks are swept; the swept files wait out the grace before they are deleted
    PrefixStore.files(again.dir.resolve("blocks")).foreach(p =>
      java.nio.file.Files.setLastModifiedTime(p, java.nio.file.attribute.FileTime.fromMillis(0)))
    again.gc(graceMs = 3600000)
    assertEquals(blockNames(again), Set.empty[String])
    assert(PrefixStore.files(again.dir.resolve("gc")).nonEmpty, "a swept block was deleted before its grace")
    again.gc(graceMs = 0)
    assertEquals(PrefixStore.files(again.dir.resolve("gc")), Vector.empty)

    // a block gone: the manifest is a miss, not a crash
    val later = PrefixStore.forModel(root, md.get, model)
    later.save(prompt.take(b), snapB)
    val h = manifests(later).head.blocks.head
    java.nio.file.Files.delete(later.dir.resolve("blocks").resolve(h + ".safetensors"))
    assert(later.load(prompt.take(b), b).isEmpty, "a manifest with a block gone loaded")
    assert(manifests(later).isEmpty, "the unreadable manifest stayed")

    sa.close(); sb.close(); snapA.close(); snapB.close(); state.close(); model.close(); s.close()
