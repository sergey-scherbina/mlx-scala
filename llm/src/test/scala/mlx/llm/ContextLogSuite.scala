package mlx.llm

/** CONTEXTS AS FILES (okay-mlx `specs/context-log.md`) as a simulation, no model: a sealed block is immutable and
 * shared, a snapshot is a block table plus its text, and what no snapshot references is garbage after a crash.
 * The blocks are content-addressed, so a prefix is shared without a table of its own (as the real store's
 * `blocks/<hash>`). */
class ContextLogSuite extends munit.FunSuite:
  private val blockSize = 4

  private final case class Snapshot(id: Long, parent: Option[Long], text: Vector[Int], blocks: Vector[String],
      summary: Option[String])

  /** an entry of the text log beside the KV: what the retrieval index is built from at write time */
  private final case class Entry(snapshot: Long, role: String, text: String, entities: Set[String], files: Set[String])

  private final class Store:
    val blocks = scala.collection.mutable.LinkedHashMap.empty[String, Vector[Int]]
    val snapshots = scala.collection.mutable.LinkedHashMap.empty[Long, Snapshot]
    val entries = scala.collection.mutable.ArrayBuffer.empty[Entry]
    var current: Option[Long] = None
    private var nextId = 0L

    /** a text entry kept with its snapshot: the index is written as it is saved, not rebuilt later */
    def note(sid: Long, role: String, text: String, entities: Set[String] = Set.empty, files: Set[String] = Set.empty): Unit =
      entries += Entry(sid, role, text, entities, files)

    /** the entries a question is likely covered by, best first: a shared word scores 1, a shared entity or file 2
     * (a name found again is worth more than a common word), newer entries first on a tie */
    def find(query: String, n: Int = 3): Vector[Entry] =
      val terms = query.toLowerCase.split("[^a-z0-9_.]+").filter(_.length > 2).toSet
      def score(e: Entry): Int =
        val words = e.text.toLowerCase.split("[^a-z0-9_.]+").toSet
        val names = (e.entities ++ e.files).flatMap(_.toLowerCase.split("[^a-z0-9_.]+")).toSet
        terms.count(words.contains) + 2 * terms.count(names.contains)
      entries.zipWithIndex.filter((e, _) => score(e) > 0)
        .sortBy((e, i) => (-score(e), -i)).take(n).map((e, _) => e).toVector

    /** a block written: the same positions are the same block, whichever snapshot writes them */
    private def seal(data: Vector[Int]): String =
      val id = "b" + data.mkString("_")
      if !blocks.contains(id) then blocks(id) = data
      id

    /** the tokens appended: the sealed blocks are reused, the tail block is a new one (copy-on-write) */
    def append(tokens: Vector[Int], summary: Option[String] = None): Long =
      val parent = current.flatMap(snapshots.get)
      val all = parent.fold(Vector.empty[Int])(_.text) ++ tokens
      val full = all.length / blockSize
      val ids = (0 until full).map(i => seal(all.slice(i * blockSize, (i + 1) * blockSize))) ++
        (if all.length % blockSize > 0 then Seq(seal(all.takeRight(all.length % blockSize))) else Seq.empty)
      nextId += 1
      val s = Snapshot(nextId, current, all, ids.toVector, summary)
      snapshots(s.id) = s
      current = Some(s.id)
      s.id

    /** the text read back from a snapshot's blocks, in order */
    def read(sid: Long): Vector[Int] = snapshots(sid).blocks.flatMap(blocks)

    /** the snapshot to open for an entry ending at position `p`: the smallest one at or past it (the least extra
     * context), else the largest before it and how many tokens to feed again (a snapshot is a whole prefix, never a
     * part of one) */
    def depthFor(p: Int): (Option[Long], Int) =
      snapshots.values.filter(_.text.length >= p).minByOption(_.text.length) match
        case Some(s) => (Some(s.id), 0)
        case None =>
          val below = snapshots.values.maxByOption(_.text.length)
          (below.map(_.id), p - below.fold(0)(_.text.length))

    /** the references of every block, as a scan of the tables says (a counter is an optimisation over it) */
    def refs: Map[String, Int] =
      snapshots.values.toVector.flatMap(_.blocks).groupBy(identity).map((b, xs) => b -> xs.size)

    /** the blocks no snapshot references go */
    def gc(): Vector[String] =
      val used = snapshots.values.toVector.flatMap(_.blocks).toSet ++ pinned.toVector.flatMap(s => snapshots.get(s).toVector.flatMap(_.blocks))
      val dead = blocks.keys.filterNot(used).toVector
      dead.foreach(id => { blocks.remove(id); () })
      dead

    /** the snapshots a reader holds: eviction leaves them */
    val pinned = scala.collection.mutable.Set.empty[Long]
    /** swept blocks waiting out the grace period (a reader may have opened one just before pinning) */
    var grace = Vector.empty[String]

    /** the `keep` newest unpinned snapshots stay, the rest are retired; the blocks they alone held are swept into
     * grace. The swept ids */
    def evict(keep: Int): Vector[String] =
      snapshots.values.toVector.sortBy(-_.id).filterNot(s => pinned(s.id)).drop(keep)
        .foreach(s => snapshots.remove(s.id))
      val dead = gc()
      grace ++= dead
      dead

    /** the grace period over: the swept blocks go for good (the files deleted) */
    def flushGrace(): Vector[String] = { val g = grace; grace = Vector.empty; g }

    /** a compaction: the summary is the whole text now, the snapshots before it retired (their blocks go at gc) */
    def compact(summary: Vector[Int]): Long =
      snapshots.clear()
      current = None
      append(summary, Some("the conversation so far"))

  test("a snapshot's table is its text, read whole from the blocks"):
    val st = Store()
    val id = st.append((0 until 10).toVector)
    assertEquals(st.read(id), (0 until 10).toVector)
    assertEquals(st.snapshots(id).blocks.flatMap(st.blocks), st.snapshots(id).text)

  test("a fork shares its prefix's blocks: two references each, and a later append changes neither"):
    val st = Store()
    val a = st.append((0 until 8).toVector)
    val before = st.snapshots(a)
    val b = st.append((8 until 12).toVector)
    assertEquals(st.snapshots(b).blocks.take(2), before.blocks.take(2))
    assertEquals(st.refs.values.max, 2)
    st.append((12 until 16).toVector)
    assertEquals(st.snapshots(a), before)
    assertEquals(st.read(a), (0 until 8).toVector)

  test("the tail is copy-on-write: a snapshot's last block does not change when more is appended"):
    val st = Store()
    val a = st.append((0 until 6).toVector)
    val dataA = st.read(a)
    st.append((6 until 10).toVector)
    assertEquals(st.read(a), dataA)

  test("a crash: a block written with no snapshot is garbage; what a snapshot holds is intact"):
    val st = Store()
    val a = st.append((0 until 9).toVector)
    st.blocks("orphan") = Vector(99, 99, 99, 99)   // written, then the process died before its snapshot
    assertEquals(st.gc(), Vector("orphan"))
    assertEquals(st.read(a), (0 until 9).toVector)

  test("a compaction replaces the text and its blocks together"):
    val st = Store()
    st.append((0 until 20).toVector)
    val before = st.blocks.keySet.toSet
    val s = st.compact(Vector(7, 7, 7))
    assertEquals(st.snapshots(s).text, Vector(7, 7, 7))
    assertEquals(st.read(s), Vector(7, 7, 7))
    val dead = st.gc().toSet
    assert(dead.nonEmpty && dead.subsetOf(before))
    // the blocks left are exactly the ones the latest snapshot references
    assertEquals(st.blocks.keySet.toSet, st.snapshots(s).blocks.toSet)

  test("the index: a name found again outweighs a shared word, and the newer entry wins a tie"):
    val st = Store()
    val a = st.append(Vector(1))
    st.note(a, "user", "A simply supported beam of 3 m carries 1000 N at mid-span; the deflection in mm?",
      entities = Set("beam"), files = Set("src/Beam.scala"))
    val b = st.append(Vector(2))
    st.note(b, "assistant", "The current from the source is 18 mA through the resistors.", entities = Set("resistors"))
    val c = st.append(Vector(3))
    st.note(c, "user", "What is the probability of a dominant phenotype in the genetics cross?")
    assertEquals(st.find("the deflection of the beam").head.snapshot, a)
    assertEquals(st.find("resistors current").head.snapshot, b)
    assertEquals(st.find("what does Beam.scala do").head.snapshot, a)
    // a word both share: the newer one first
    assertEquals(st.find("the").head.snapshot, c)
    assertEquals(st.find("zzz qqq"), Vector.empty)

  test("the read depth: the smallest snapshot past the entry, else the largest before it and the gap fed again"):
    val st = Store()
    val a = st.append((0 until 4).toVector)    // a prefix of 4
    val b = st.append((4 until 12).toVector)   // a prefix of 12
    assertEquals(st.depthFor(2), (Some(a), 0))
    assertEquals(st.depthFor(4), (Some(a), 0))
    assertEquals(st.depthFor(6), (Some(b), 0))
    assertEquals(st.depthFor(13), (Some(b), 1))

  test("eviction: a pinned snapshot holds its blocks, and the rest go once it lets go"):
    val st = Store()
    st.append((0 until 4).toVector)
    val b = st.append((4 until 8).toVector)
    st.pinned += b
    st.evict(0)   // every unpinned snapshot retired; b's blocks are the shared prefix's too
    assertEquals(st.snapshots.keySet.toSet, Set(b))
    assertEquals(st.blocks.keySet.toSet, st.snapshots(b).blocks.toSet)
    st.pinned -= b
    val dead = st.evict(0)
    assert(dead.nonEmpty && st.blocks.isEmpty)
    assertEquals(st.grace.toSet, dead.toSet)
    assertEquals(st.flushGrace().toSet, dead.toSet)
    assert(st.grace.isEmpty)
