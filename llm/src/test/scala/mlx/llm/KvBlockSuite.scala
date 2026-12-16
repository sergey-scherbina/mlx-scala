package mlx.llm

import mlx.*
import mlx.Mlx.*

/** THE BLOCK TABLE of `KvCache` (okay-mlx `specs/context-log.md`'s invariants, at the cache): fixed blocks, the tail
 * block copy-on-write, snapshots sharing blocks by refcount, a read gathered only as deep as asked. No model needed
 * but the last test (Qwen3-4B). */
class KvBlockSuite extends munit.FunSuite:
  private val (kv, hd) = (2, 8)

  /** position `p`'s values: the same whatever the chunk it was fed in */
  private def expected(from: Int, n: Int, seed: Int): Vector[Float] =
    Vector.tabulate(kv * n * hd) { i =>
      val h = i / (n * hd)
      val p = (i / hd) % n
      val d = i % hd
      (seed + h * 1000 + (from + p) * 10 + d).toFloat
    }

  /** the keys a snapshot holds, read back through its table */
  private def tensor(snap: KvCache.Snap, name: String)(using Scope): Vector[Float] =
    val m = snap.tensors(0).toMap
    m(name).toFloats.toVector

  private def feed(c: KvCache, from: Int, n: Int, seed: Int)(using Scope): (Vector[Float], Vector[Float]) =
    val k = floats(expected(from, n, seed).toArray, 1, kv, n, hd)
    val v = floats(expected(from, n, seed + 500).toArray, 1, kv, n, hd)
    val (keys, values) = c.update(k, v)
    (keys.toFloats.toVector, values.toFloats.toVector)

  test("the positions are read back whole across blocks, and the table covers them"):
    given Scope = new Scope
    val c = KvCache(kv, hd)
    val n = 2 * KvCache.block + 7
    val (keys, values) = feed(c, 0, n, 1)
    assertEquals(keys, expected(0, n, 1))
    assertEquals(values, expected(0, n, 501))
    assertEquals(c.offset, n)
    assertEquals(c.blocks.length, 3)

  test("a snapshot's block does not change when the cache writes past it (the tail is copied, a sealed block not)"):
    given Scope = new Scope
    val c = KvCache(kv, hd)
    feed(c, 0, KvCache.block + 5, 1)
    val snap = c.snapshot()
    val held = tensor(snap, "0.k")
    assertEquals(c.refs, Vector(2, 2))
    feed(c, KvCache.block + 5, 3, 1)
    // the sealed block is shared still, the tail is the cache's alone: the snapshot's copy stayed behind
    assertEquals(c.refs, Vector(2, 1))
    assertEquals(tensor(snap, "0.k"), held)
    assertEquals(held, expected(0, KvCache.block + 5, 1))
    snap.close()
    c.close()

  test("a rewind: the blocks past the offset go, a read stops at it, and the next write overwrites the tail"):
    given Scope = new Scope
    val c = KvCache(kv, hd)
    feed(c, 0, 2 * KvCache.block + 10, 1)
    c.offset = KvCache.block + 3
    assertEquals(c.offset, KvCache.block + 3)
    assertEquals(c.blocks.length, 2)
    val snap = c.snapshot()
    assertEquals(snap.offset, KvCache.block + 3)
    assertEquals(tensor(snap, "0.k"), expected(0, KvCache.block + 3, 1))
    // the same positions fed again: the stale values past the offset are not read
    val n = 6
    val (keys, _) = feed(c, KvCache.block + 3, n, 1)
    assertEquals(keys, expected(0, KvCache.block + 3 + n, 1))
    // the snapshot's tail was copied, not written into
    assertEquals(tensor(snap, "0.k"), expected(0, KvCache.block + 3, 1))
    snap.close()
    c.close()

  test("a restore shares the snapshot's blocks; a later append copies the tail, and the snapshot outlives the cache"):
    given Scope = new Scope
    val a = KvCache(kv, hd)
    feed(a, 0, KvCache.block + 4, 1)
    val snap = a.snapshot()
    val b = KvCache(kv, hd)
    b.restore(snap)
    assertEquals(b.offset, a.offset)
    // the cache, the snapshot and the restored cache hold each block
    assertEquals(b.refs, Vector(3, 3))
    feed(b, KvCache.block + 4, 4, 1)
    assertEquals(b.refs, Vector(3, 1))
    // b's copy-on-write dropped the shared tail's count: the sealed block is still a's and the snapshot's
    assertEquals(a.refs, Vector(3, 2))
    a.close()
    assertEquals(tensor(snap, "0.k"), expected(0, KvCache.block + 4, 1))
    snap.close()
    b.close()

  test("Qwen3-4B: a long prompt's snapshots share their sealed blocks (a write copies the tail alone)"):
    val dir = Models.snapshot("mlx-community/Qwen3-4B-4bit")
    assume(dir.isDefined, "mlx-community/Qwen3-4B-4bit is not in the HuggingFace cache")
    val chat = Chat.load(dir.get)
    val model = Model.load(dir.get, mapped = true)
    val s = new Scope
    given Scope = s
    val long = (1 to 60).map(i => s"Fact $i: the number $i is ${if i % 2 == 0 then "even" else "odd"}. ").mkString
    val prompt = chat.ask("Summarize in one sentence: " + long, Map("enable_thinking" -> false))
    assert(prompt.length > 2 * KvCache.block, prompt.length)
    val state = model.newState()
    model.logits(ints(prompt, 1, prompt.length), state).eval()
    val a = state.snapshot()
    val more = chat.ask("And count from one to three.", Map("enable_thinking" -> false))
    model.logits(ints(more, 1, more.length), state).eval()
    val b = state.snapshot()
    val (sa, sb) = (a.kvBlocks.head._2, b.kvBlocks.head._2)
    val (ta, tb) = (sa.table.nn.toVector, sb.table.nn.toVector)
    assertEquals(ta.length, (prompt.length + KvCache.block - 1) / KvCache.block)
    // every sealed block of a is b's too, held by three (the cache, a, b); only a's tail was copied
    val whole = prompt.length / KvCache.block
    assertEquals(tb.take(whole), ta.take(whole))
    (0 until whole).foreach(i => assertEquals(sa.store.nn.refsOf(ta(i)), 3))
    if prompt.length % KvCache.block != 0 then
      assertNotEquals(tb(whole), ta(whole))
      assertEquals(sa.store.nn.refsOf(ta(whole)), 1)
    a.close(); b.close(); state.close(); s.close(); model.close()

  test("Qwen3-4B: a state restored from a snapshot decodes on as the state did"):
    val dir = Models.snapshot("mlx-community/Qwen3-4B-4bit")
    assume(dir.isDefined, "mlx-community/Qwen3-4B-4bit is not in the HuggingFace cache")
    val chat = Chat.load(dir.get)
    val model = Model.load(dir.get, mapped = true)
    val s = new Scope
    given Scope = s
    val prompt = chat.ask("Count from one to five.", Map("enable_thinking" -> false))
    val state = model.newState()
    model.logits(ints(prompt, 1, prompt.length), state).eval()
    val snap = state.snapshot()
    val more = prompt.take(4)
    val before = model.logits(ints(more, 1, more.length), state).toFloats
    val restored = model.restore(snap)
    val after = model.logits(ints(more, 1, more.length), restored).toFloats
    assertEquals(after.toVector, before.toVector)
    restored.close()
    snap.close()
    state.close()
    model.close()

  test("a live cache's bytes: its blocks, and those a snapshot shares; a write after it unshares the tail"):
    given Scope = new Scope
    val c = KvCache(kv, hd)
    assertEquals(c.bytes, Model.Bytes(0L, 0L, 0L))
    val n = 2 * KvCache.block + 7
    feed(c, 0, n, 1)
    val block = 2L * kv * KvCache.block * hd * 4 // keys and values, float32
    assertEquals(c.bytes, Model.Bytes(3 * block, 0L, 0L))
    val snap = c.snapshot()
    assertEquals(c.bytes, Model.Bytes(3 * block, 3 * block, 0L))
    feed(c, n, 1, 2) // the tail block copied before the write
    assertEquals(c.bytes, Model.Bytes(3 * block, 2 * block, 0L))
    snap.close()
    assertEquals(c.bytes, Model.Bytes(3 * block, 0L, 0L))

  test("Qwen3-4B: a session tells what its state holds — one block a layer for a short conversation"):
    val dir = Models.snapshot("mlx-community/Qwen3-4B-4bit")
    assume(dir.isDefined, "mlx-community/Qwen3-4B-4bit is not in the HuggingFace cache")
    val chat = Chat.load(dir.get)
    val model = Model.load(dir.get, mapped = true)
    val prompt = chat.ask("Count from one to fifty.", Map("enable_thinking" -> false))
    val s = Session(model, prompt, 40, _ => false)
    assertEquals(s.stateBytes, Model.Bytes(0L, 0L, 0L))
    while s.next().nonEmpty do ()
    // 36 layers, 8 KV heads of 128, 2-byte elements: one 256-position block each, keys and values
    assertEquals(s.stateBytes, Model.Bytes(36L * 2 * 8 * KvCache.block * 128 * 2, 0L, 0L))
    s.close()
    model.close()

  test("a prefix cache counts a block its snapshots share once, and stops counting it when the last one goes"):
    given Scope = new Scope
    val c = KvCache(kv, hd)
    val block = 2L * kv * KvCache.block * hd * 4 // keys and values, float32
    def held(s: KvCache.Snap): Model.Snapshot = new Model.Snapshot:
      def bytes: Long = s.bytes
      def close(): Unit = s.close()
      def tensors(using Scope): Vector[(String, Arr)] = s.tensors(0)
      def meta: Map[String, String] = s.meta(0)
      override def kvSnaps: Vector[KvCache.Snap] = Vector(s)
    val cache = PrefixCache(budget = 1L << 40)
    feed(c, 0, 2 * KvCache.block, 1)
    cache.add(Array(1), held(c.snapshot()))
    assertEquals(cache.bytes, 2 * block)
    feed(c, 2 * KvCache.block, KvCache.block + 3, 2) // a turn more: two blocks shared, two new
    cache.add(Array(1, 2), held(c.snapshot()))
    assertEquals(cache.bytes, 4 * block)
    cache.remove(Array(1))
    assertEquals(cache.bytes, 4 * block)
    cache.remove(Array(1, 2))
    assertEquals(cache.bytes, 0L)

  test("a linear layer's snapshot tells its bytes: the convolution's window and the delta rule's state"):
    given Scope = new Scope
    val l = LinearState()
    l.keep(Mlx.zeros(Seq(1, 3, 64), Dtype.BFloat16), Mlx.zeros(Seq(1, 4, 16, 128), Dtype.Float32))
    val s = l.snapshot()
    assertEquals(s.bytes, 3L * 64 * 2 + 4L * 16 * 128 * 4)
    s.close()
    l.close()
