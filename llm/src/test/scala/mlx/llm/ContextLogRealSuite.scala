package mlx.llm

import mlx.*
import mlx.Mlx.*

/** CONTEXTS AS FILES, for real (okay-mlx `specs/context-log.md`): per-context snapshot chains and text logs on disk,
 * `current` switched by an atomic rename, blocks content addressed and shared, the read depth, fork, compaction and a
 * mark-and-sweep with a grace. No model: a fake one over real `KvCache` blocks. */
class ContextLogRealSuite extends munit.FunSuite:
  private val (kv, hd) = (2, 8)

  private def chunk(from: Int, n: Int, seed: Int): Array[Float] =
    Array.tabulate(kv * n * hd) { i =>
      val h = i / (n * hd)
      val r = (i / hd) % n
      val d = i % hd
      (seed + h * 10000 + (from + r) * 10 + d).toFloat
    }

  /** one cache grown to each of `offsets`, a snapshot after each: the earlier ones share their sealed blocks */
  private def growing(offsets: Seq[Int], seed: Int)(using Scope): Vector[Model.Snapshot] =
    val caches = (0 until 2).map(_ => KvCache(kv, hd))
    var at = 0
    offsets.map { n =>
      val k = floats(chunk(at, n - at, seed), 1, kv, n - at, hd)
      caches.foreach(_.update(k, k))
      at = n
      FakeSnapshot(caches.map(_.snapshot()).toVector)
    }.toVector

  private final class FakeSnapshot(val snaps: Vector[KvCache.Snap]) extends Model.Snapshot:
    def bytes: Long = snaps.map(_.bytes).sum
    def close(): Unit = snaps.foreach(_.close())
    def tensors(using Scope): Vector[(String, Arr)] = snaps.zipWithIndex.flatMap((s, i) => s.tensors(i))
    def meta: Map[String, String] = snaps.zipWithIndex.flatMap((s, i) => s.meta(i)).toMap
    override def kvBlocks: Vector[(Int, KvCache.Snap)] = snaps.zipWithIndex.map((s, i) => i -> s)

  private final class FakeModel extends Model:
    def newState(): Model.State = sys.error("no state")
    def restore(snapshot: Model.Snapshot): Model.State = sys.error("no state")
    def snapshotOf(tensors: Map[String, Arr], meta: Map[String, String], owner: Scope): Model.Snapshot =
      sys.error("a context log reads block tables only")
    override def snapshotOfBlocks(blocks: Map[Int, KvCache.Snap], tensors: Map[String, Arr],
        meta: Map[String, String], owner: Scope): Model.Snapshot =
      FakeSnapshot(Vector.tabulate(2)(i => blocks.getOrElse(i, sys.error(s"no block for layer $i"))))
    def logits(ids: Arr, state: Model.State)(using Scope): Arr = sys.error("no logits")
    def logitsAll(ids: Arr, state: Model.State)(using Scope): Arr = sys.error("no logits")
    def close(): Unit = ()

  test("appends, reopens after a restart, the read depth, a fork and a compaction"):
    given Scope = new Scope
    val root = java.nio.file.Files.createTempDirectory("contexts")
    val model = new FakeModel
    val log = new ContextLog(root, model)
    val c = log.create("a")
    val snaps = growing(Seq(300, 600, 900), 1)
    val tokens = Array.tabulate(900)(identity)
    var at = 0
    snaps.zip(Seq(300, 600, 900)).foreach { (s, n) =>
      log.append(c, "user", s"message $n", tokens.slice(at, n), s)
      at = n
    }
    assertEquals(c.current, Some(3L))
    assertEquals(c.entries.length, 3)
    // a restart reads the same: current, the text, the snapshots
    val again = new ContextLog(root, model)
    val c2 = again.create("a")
    assertEquals(c2.current, Some(3L))
    assertEquals(c2.entries.map(_.text), c.entries.map(_.text))
    assertEquals(c2.snapshots.map(_.offset), Vector(300, 600, 900))
    // the read depth: the smallest at or past, else the largest before and the gap fed again
    assertEquals(again.depthFor(c2, 400), (Some(2L), 0))
    assertEquals(again.depthFor(c2, 900), (Some(3L), 0))
    assertEquals(again.depthFor(c2, 950), (Some(3L), 50))
    // the snapshot opened is the KV written (the last one, by its table)
    val (snap, gap) = again.read(c2, 950).get
    assertEquals(gap, 50)
    val read = snap.kvBlocks.head._2.tensors(0).toMap
    val wrote = snaps(2).kvBlocks.head._2.tensors(0).toMap
    assertEquals(read("0.k").toFloats.toVector, wrote("0.k").toFloats.toVector)
    // a fork copies the small files, not the blocks
    val blockFiles = PrefixStore.files(root.resolve("blocks")).toSet
    val d = again.fork(c2, "b")
    assertEquals(d.current, Some(3L))
    assertEquals(d.snapshots.map(_.id), c2.snapshots.map(_.id))
    assertEquals(PrefixStore.files(root.resolve("blocks")).toSet, blockFiles)
    // a compaction: one root snapshot and one entry, the old blocks garbage
    val summary = growing(Seq(50), 7).head
    val id = again.compact(d, "the conversation so far", tokens.take(50), summary)
    assertEquals(d.entries.map(_.role), Vector("summary"))
    assertEquals(d.snapshots.map(_.id), Vector(id))
    // the context forked from goes too: then no table names the old blocks
    PrefixStore.files(c2.dir.resolve("snapshots")).foreach(java.nio.file.Files.delete)
    val (moved, _) = again.gc(graceMs = 0)
    assert(moved > 0, "the retired blocks were not swept")
    // the summary context opens
    assert(again.open(d, id).isDefined)

  test("eviction: the LRU budget and the TTL drop snapshots, a pinned one stays, the chain is promoted"):
    given Scope = new Scope
    val root = java.nio.file.Files.createTempDirectory("contexts-evict")
    val log = new ContextLog(root, new FakeModel)
    val c = log.create("a")
    val snaps = growing(Seq(300, 600, 900), 1)
    val tokens = Array.tabulate(900)(identity)
    var at = 0
    snaps.zip(Seq(300, 600, 900)).foreach { (s, n) =>
      log.append(c, "user", s"message $n", tokens.slice(at, n), s)
      at = n
    }
    log.pin(c, 1L)
    // over the budget: the oldest unpinned go, but the pinned one and the newest kept
    assertEquals(log.evict(budget = 0, keep = 1), 1)
    assertEquals(c.snapshots.map(_.id).toSet, Set(1L, 3L))
    // the survivor's parent went: it is a whole prefix, so it is a root now, and it still opens
    assertEquals(c.snapshot(3L).get.parent, None)
    assertEquals(c.current, Some(3L))
    assert(log.open(c, 3L).isDefined)
    log.unpin(c, 1L)
    assertEquals(log.evict(budget = 0, keep = 1), 1)
    assertEquals(c.snapshots.map(_.id), Vector(3L))
    // the blocks of the dropped snapshots are swept (the grace over, here at once); the survivor's four stay
    log.gc(graceMs = 0)
    assertEquals(PrefixStore.files(root.resolve("blocks")).length, 4)
    // the TTL: a snapshot not used for long goes too, and current with it
    java.nio.file.Files.setLastModifiedTime(
      c.dir.resolve("snapshots").resolve("3.json"), java.nio.file.attribute.FileTime.fromMillis(0))
    assertEquals(log.evict(budget = Long.MaxValue, ttlMs = 1, keep = 0), 1)
    assertEquals(c.snapshots, Vector.empty)
    assertEquals(c.current, None)

  test("the index: find, what is missing from the loaded window, and a fork at an old entry"):
    given Scope = new Scope
    val root = java.nio.file.Files.createTempDirectory("contexts-index")
    val log = new ContextLog(root, new FakeModel)
    val c = log.create("a")
    val snaps = growing(Seq(300, 600, 900), 1)
    val tokens = Array.tabulate(900)(identity)
    log.append(c, "user", "A simply supported beam carries 1000 N; the deflection?", tokens.take(300), snaps(0))
    log.append(c, "assistant", "The current through the resistors is 18 mA.", tokens.slice(300, 600), snaps(1))
    log.append(c, "user", "What is the probability of a dominant phenotype?", tokens.slice(600, 900), snaps(2))
    assertEquals(log.find(c, "deflection of the beam").head.snapshot, 1L)
    assertEquals(log.find(c, "resistors current").head.snapshot, 2L)
    assertEquals(log.find(c, "zzz qqq"), Vector.empty)
    // the window holds the newest: the beam entry is missing (it scores above every loaded one)
    assertEquals(log.missing(c, loaded = Set(3L), "deflection beam").map(_.snapshot), Some(1L))
    // the window holds the beam entry: nothing missing
    assertEquals(log.missing(c, loaded = Set(1L, 3L), "deflection beam"), None)
    // a fork at an old entry: its snapshots and text up to it, the blocks shared
    val blocks = PrefixStore.files(root.resolve("blocks")).toSet
    val d = log.forkAt(c, "b", 1L)
    assertEquals(d.current, Some(1L))
    assertEquals(d.snapshots.map(_.id), Vector(1L))
    assertEquals(d.entries.map(_.snapshot), Vector(1L))
    assertEquals(PrefixStore.files(root.resolve("blocks")).toSet, blocks)

  test("a crash's leftovers: an orphan block not swept before the grace, a snapshot with a block gone not opened"):
    given Scope = new Scope
    val root = java.nio.file.Files.createTempDirectory("contexts-crash")
    val model = new FakeModel
    val log = new ContextLog(root, model)
    val c = log.create("a")
    val s = growing(Seq(300), 1).head
    log.append(c, "user", "hello", Array.tabulate(300)(identity), s)
    // a block written, then the process died before its snapshot
    val orphan = root.resolve("blocks").resolve("orphan.safetensors")
    java.nio.file.Files.write(orphan, Array[Byte](1, 2, 3))
    // fresh, it is not swept before the grace
    assertEquals(log.gc(graceMs = 3600000)._1, 0)
    assert(java.nio.file.Files.exists(orphan))
    // old, it is swept (and deleted once the grace is over)
    java.nio.file.Files.setLastModifiedTime(orphan, java.nio.file.attribute.FileTime.fromMillis(0))
    assertEquals(log.gc(graceMs = 3600000)._1, 1)
    assertEquals(log.gc(graceMs = 0)._2, 1)
    // a block gone: the snapshot is not opened (no crash)
    val first = c.snapshots.head.blocks.head
    java.nio.file.Files.delete(root.resolve("blocks").resolve(first + ".safetensors"))
    assertEquals(log.open(c, c.snapshots.head.id), None)
