package mlx.llm

/** CONTEXTS AS FILES (okay-mlx `specs/context-log.md`) as a simulation, no model: a sealed block is immutable and
 * shared, a snapshot is a block table plus its text, and what no snapshot references is garbage after a crash.
 * The blocks are content-addressed, so a prefix is shared without a table of its own (as the real store's
 * `blocks/<hash>`). */
class ContextLogSuite extends munit.FunSuite:
  private val blockSize = 4

  private final case class Snapshot(id: Long, parent: Option[Long], text: Vector[Int], blocks: Vector[String],
      summary: Option[String])

  private final class Store:
    val blocks = scala.collection.mutable.LinkedHashMap.empty[String, Vector[Int]]
    val snapshots = scala.collection.mutable.LinkedHashMap.empty[Long, Snapshot]
    var current: Option[Long] = None
    private var nextId = 0L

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

    /** the references of every block, as a scan of the tables says (a counter is an optimisation over it) */
    def refs: Map[String, Int] =
      snapshots.values.toVector.flatMap(_.blocks).groupBy(identity).map((b, xs) => b -> xs.size)

    /** the blocks no snapshot references go */
    def gc(): Vector[String] =
      val used = snapshots.values.toVector.flatMap(_.blocks).toSet
      val dead = blocks.keys.filterNot(used).toVector
      dead.foreach(id => { blocks.remove(id); () })
      dead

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
