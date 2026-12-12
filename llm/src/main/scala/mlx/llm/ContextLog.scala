package mlx.llm

import java.nio.channels.FileChannel
import java.nio.file.{Files, Path, StandardCopyOption, StandardOpenOption}
import java.security.MessageDigest
import scala.collection.mutable
import okay.effects.json.Json
import mlx.*
import mlx.Mlx.*

/** CONTEXTS AS FILES (okay-mlx `specs/context-log.md`): a context is a directory of snapshots of one model's KV (block
 * tables; the blocks content addressed and shared at the log's root) and of its text, the snapshot in use named by
 * `current`, switched by an atomic rename. A snapshot is a whole prefix, never a delta; a sealed block is immutable
 * and shared (refcounted in memory, content addressed on disk), the tail copy-on-write. The order is: blocks,
 * snapshot, current - what no snapshot names is garbage after a crash, swept by a mark and sweep with a grace
 * period before the delete. */
final class ContextLog(val dir: Path, model: Model):
  import ContextLog.*

  private val blocksDir = dir.resolve("blocks")
  private val gcDir = dir.resolve("gc")
  private val contextsDir = dir.resolve("contexts")
  Files.createDirectories(blocksDir)
  Files.createDirectories(gcDir)
  Files.createDirectories(contextsDir)

  /** the blocks opened, one store a layer: every snapshot opened here shares them */
  private val stores = mutable.Map.empty[Int, KvCache.Blocks]
  /** a block the store has, by (layer, content hash): its id and the keys' handle (a freed id reused is another) */
  private final case class Held(id: Int, keys: Arr)
  private val held = mutable.Map.empty[(Int, String), Held]
  /** the snapshots a reader holds: the sweep leaves their blocks */
  private val pinned = mutable.Set.empty[(String, Long)]
  /** a block group's hash once written, by its (layer, keys handle) in order */
  private val groupHashes = mutable.Map.empty[Vector[(Int, Arr)], String]

  /** A CONTEXT: a directory of snapshots and a text log, its `current` the snapshot in use */
  final class Context private[ContextLog] (val id: String):
    val dir: Path = contextsDir.resolve(id)
    def exists: Boolean = Files.isDirectory(dir)
    def current: Option[Long] = readCurrent(this)
    def snapshots: Vector[Snapshot] = allSnapshots(this)
    def snapshot(n: Long): Option[Snapshot] = snapshots.find(_.id == n)
    /** the text log, in order */
    def entries: Vector[Entry] = readEntries(this)

  def contexts: Vector[String] =
    val st = Files.list(contextsDir)
    try st.toArray.map(_.asInstanceOf[Path]).filter(Files.isDirectory(_)).map(_.getFileName.toString).toVector
    finally st.close()

  /** a context, made if it is not there */
  def create(id: String): Context =
    val c = new Context(id)
    Files.createDirectories(c.dir.resolve("snapshots"))
    if !Files.exists(c.dir.resolve("text.jsonl")) then Files.writeString(c.dir.resolve("text.jsonl"), "")
    c

  // ---- writing: blocks, then the snapshot, then current (a crash between leaves garbage, never a broken prefix)

  /** the tokens of a message appended to the context: their text entry and a snapshot of the KV after them. The
   * snapshot's offset must be the text's length. Its id */
  def append(c: Context, role: String, text: String, tokens: Array[Int], snapshot: Model.Snapshot,
      entities: Set[String] = Set.empty, files: Set[String] = Set.empty): Long =
    val parent = c.current
    val (count, hash0) = parent.flatMap(p => stateAt(c, p)).getOrElse((0, root))
    KvCache.tableOf(snapshot) match
      case None => sys.error("a snapshot without KV blocks")
      case Some((offset, groups)) =>
        if offset != count + tokens.length then
          sys.error(s"the KV is at $offset, the text at ${count + tokens.length}")
        val hashes = groups.map(writeBlock)
        val id = c.snapshots.map(_.id).maxOption.getOrElse(0L) + 1
        val h = chain(hash0, tokens)
        writeSnapshot(c, Snapshot(id, parent, offset, h, hashes, System.currentTimeMillis(), None))
        appendEntry(c, Entry(id, role, text, tokens, entities, files))
        setCurrent(c, id)
        id

  /** a compaction: the summary is the context now - one root snapshot and one text entry, the old ones retired
   * (their blocks swept when no table names them). Its id */
  def compact(c: Context, summary: String, tokens: Array[Int], snapshot: Model.Snapshot): Long =
    KvCache.tableOf(snapshot) match
      case None => sys.error("a snapshot without KV blocks")
      case Some((offset, groups)) =>
        if offset != tokens.length then sys.error(s"the KV is at $offset, the summary at ${tokens.length}")
        val hashes = groups.map(writeBlock)
        val id = c.snapshots.map(_.id).maxOption.getOrElse(0L) + 1
        writeSnapshot(c, Snapshot(id, None, offset, chain(root, tokens), hashes, System.currentTimeMillis(),
          Some(summary)))
        rewriteEntries(c, Vector(Entry(id, "summary", summary, tokens, Set.empty, Set.empty)))
        setCurrent(c, id)
        c.snapshots.filter(_.id != id).foreach(s => Files.deleteIfExists(snapshotPath(c, s.id)))
        id

  /** a context with the same beginning: the snapshots and the text copied (small), the blocks shared by content */
  def fork(from: Context, to: String): Context =
    val c = create(to)
    from.snapshots.foreach(s => Files.copy(snapshotPath(from, s.id), snapshotPath(c, s.id),
      StandardCopyOption.REPLACE_EXISTING))
    Files.copy(from.dir.resolve("text.jsonl"), c.dir.resolve("text.jsonl"), StandardCopyOption.REPLACE_EXISTING)
    from.current.foreach(id => setCurrent(c, id))
    c

  /** a fork at a snapshot, not only the latest: the ones up to it and their text entries copied, its blocks shared.
   * Where the retrieval index says to fork from (an old entry) */
  def forkAt(from: Context, to: String, id: Long): Context =
    val upTo = from.snapshots.takeWhile(_.id <= id)
    if !upTo.exists(_.id == id) then sys.error(s"no snapshot $id in ${from.id}")
    val c = create(to)
    upTo.foreach(s => Files.copy(snapshotPath(from, s.id), snapshotPath(c, s.id), StandardCopyOption.REPLACE_EXISTING))
    rewriteEntries(c, from.entries.takeWhile(_.snapshot <= id))
    setCurrent(c, id)
    c

  // ---- reading: the depth policy (depthFor): the smallest snapshot at or past a position, else the largest before
  // and the gap fed again

  /** the snapshot to open for an entry ending at position `p`: the smallest one at or past it (the least extra
   * context), else the largest before it and how many tokens to feed again */
  def depthFor(c: Context, p: Int): (Option[Long], Int) =
    val ss = c.snapshots
    ss.filter(_.offset >= p).minByOption(_.offset) match
      case Some(s) => (Some(s.id), 0)
      case None =>
        val below = ss.maxByOption(_.offset)
        (below.map(_.id), p - below.fold(0)(_.offset))

  /** the snapshot for `p` and the gap to feed again, opened */
  def read(c: Context, p: Int): Option[(Model.Snapshot, Int)] =
    val (id, gap) = depthFor(c, p)
    id.flatMap(i => open(c, i)).map(snap => (snap, gap))

  /** a snapshot opened: its chain complete, its blocks there, its hash the text's. The blocks shared with every
   * snapshot opened before */
  def open(c: Context, id: Long): Option[Model.Snapshot] =
    c.snapshot(id).flatMap { s =>
      def chainOk(p: Option[Long]): Boolean = p match
        case None => true
        case Some(x) => c.snapshot(x).exists(ps => chainOk(ps.parent))
      val present = s.blocks.forall(h => Files.isRegularFile(blocksDir.resolve(h + ".safetensors")))
      if !chainOk(s.parent) || s.blocks.isEmpty || !present then None
      else stateAt(c, s.id) match
        case Some((n, h)) if n == s.offset && h == s.hash =>
          val r = load(s)
          // used now: the LRU eviction sees it
          if r.isDefined then
            Files.setLastModifiedTime(snapshotPath(c, id), java.nio.file.attribute.FileTime.fromMillis(
              System.currentTimeMillis()))
          r
        case _ => None
    }

  /** the entries a question is likely covered by, best first: a shared word scores 1, a shared entity or file 2,
   * newer entries first on a tie */
  def find(c: Context, query: String, n: Int = 3): Vector[Entry] = ranked(c, query).take(n).map(_._1)

  /** WHAT IS MISSING from a loaded window for a question: the best scoring entry whose snapshot is not loaded, when
   * it scores above every loaded one - its snapshot is where to fork. None when the window covers the question */
  def missing(c: Context, loaded: Set[Long], query: String): Option[Entry] =
    val ranked = this.ranked(c, query)
    ranked.headOption.filter((e, s) => !loaded(e.snapshot) && ranked.forall((x, sx) => !loaded(x.snapshot) || sx < s))
      .map(_._1)

  private def ranked(c: Context, query: String): Vector[(Entry, Int)] =
    val terms = query.toLowerCase.split("[^a-z0-9_.]+").filter(_.length > 2).toSet
    def score(e: Entry): Int =
      val words = e.text.toLowerCase.split("[^a-z0-9_.]+").toSet
      val names = (e.entities ++ e.files).flatMap(_.toLowerCase.split("[^a-z0-9_.]+")).toSet
      terms.count(words.contains) + 2 * terms.count(names.contains)
    c.entries.zipWithIndex.map((e, i) => (e, score(e), i)).filter(_._2 > 0).sortBy((_, s, i) => (-s, -i))
      .map((e, s, _) => (e, s)).toVector

  // ---- pinning, eviction and garbage collection

  /** a snapshot a reader holds: the sweep leaves its blocks, even when its file is evicted */
  def pin(c: Context, id: Long): Unit = pinned += ((c.id, id))
  def unpin(c: Context, id: Long): Unit = pinned -= ((c.id, id))

  /** the store's bytes: the live blocks and the contexts' files */
  def bytes: Long =
    PrefixStore.files(blocksDir).iterator.map(p => PrefixStore.stat(p).fold(0L)(_._2)).sum +
      contexts.iterator.map { cid =>
        val c = new Context(cid)
        (PrefixStore.files(c.dir.resolve("snapshots")) ++ Seq(c.dir.resolve("text.jsonl"),
          c.dir.resolve("current"))).map(p => PrefixStore.stat(p).fold(0L)(_._2)).sum
      }.sum

  /** THE LRU BUDGET AND THE TTL: the least recently used snapshots dropped, the oldest first, a pinned one never,
   * the `keep` newest unpinned kept; a survivor whose parent went becomes a root (a snapshot is a whole prefix) and
   * `current` moves to a survivor. The blocks no table names are swept. How many were dropped */
  def evict(budget: Long, ttlMs: Long = Long.MaxValue, keep: Int = 1): Int =
    val now = System.currentTimeMillis()
    val all = contexts.flatMap { cid =>
      val c = new Context(cid)
      c.snapshots.map(s => (c, s, PrefixStore.stat(snapshotPath(c, s.id)).fold(0L)(_._1)))
    }
    val unpinned = all.filterNot((c, s, _) => pinned((c.id, s.id))).sortBy(_._3)
    val guarded = unpinned.takeRight(math.max(0, keep)).map((c, s, _) => (c.id, s.id)).toSet
    // the blocks' bytes, freed when a dropped snapshot was the last to name them
    val sizes = mutable.Map.empty[String, Long]
    PrefixStore.files(blocksDir).foreach { p =>
      sizes(p.getFileName.toString.stripSuffix(".safetensors")) = PrefixStore.stat(p).fold(0L)(_._2)
    }
    val named = mutable.Map.empty[String, Int]
    all.foreach((_, s, _) => s.blocks.foreach(h => named(h) = named.getOrElse(h, 0) + 1))
    var total = bytes
    var dropped = 0
    unpinned.foreach { (c, s, at) =>
      if !guarded((c.id, s.id)) && (total > budget || now - at > ttlMs) then
        s.blocks.foreach { h =>
          named(h) -= 1
          if named(h) == 0 then total -= sizes.getOrElse(h, 0L)
        }
        total -= PrefixStore.stat(snapshotPath(c, s.id)).fold(0L)(_._2)
        Files.deleteIfExists(snapshotPath(c, s.id))
        dropped += 1
    }
    if dropped > 0 then
      contexts.foreach { cid =>
        val c = new Context(cid)
        val ss = c.snapshots
        val ids = ss.map(_.id).toSet
        ss.foreach(s => if s.parent.exists(p => !ids(p)) then writeSnapshot(c, s.copy(parent = None)))
        c.current match
          case Some(cur) if !ids(cur) =>
            ss.lastOption match
              case Some(s) => setCurrent(c, s.id)
              case None => Files.deleteIfExists(c.dir.resolve("current"))
          case _ => ()
      }
      gc()
    dropped

  /** mark and sweep: a block no live snapshot's table names (nor a pinned one's) is moved to gc/, and a gc file past
   * the grace is deleted. (moved, deleted) */
  def gc(graceMs: Long = ContextLog.graceMs): (Int, Int) =
    val now = System.currentTimeMillis()
    val live = mutable.Set.empty[String]
    contexts.foreach { id => allSnapshots(new Context(id)).foreach(s => live ++= s.blocks) }
    pinned.foreach((cid, sid) => new Context(cid).snapshot(sid).foreach(s => live ++= s.blocks))
    var moved = 0
    PrefixStore.files(blocksDir).foreach { p =>
      val hash = p.getFileName.toString.stripSuffix(".safetensors")
      val age = now - PrefixStore.stat(p).fold(now)(_._1)
      if !live(hash) && age >= graceMs then
        Files.move(p, gcDir.resolve(s"${p.getFileName}.$now"), StandardCopyOption.REPLACE_EXISTING)
        moved += 1
    }
    var deleted = 0
    PrefixStore.files(gcDir).foreach { p =>
      val stamp = p.getFileName.toString.split('.').lastOption.flatMap(_.toLongOption).getOrElse(0L)
      if now - stamp >= graceMs then
        Files.deleteIfExists(p)
        deleted += 1
    }
    (moved, deleted)

  // ---- the pieces

  private def snapshotPath(c: Context, id: Long): Path = c.dir.resolve("snapshots").resolve(s"$id.json")

  private def readCurrent(c: Context): Option[Long] =
    val p = c.dir.resolve("current")
    if !Files.isRegularFile(p) then None else Files.readString(p).trim.toLongOption

  private def setCurrent(c: Context, id: Long): Unit = writeSynced(c.dir.resolve("current"), id.toString)

  private def allSnapshots(c: Context): Vector[Snapshot] =
    PrefixStore.files(c.dir.resolve("snapshots")).flatMap(snapshotOf).sortBy(_.id)

  private def readEntries(c: Context): Vector[Entry] =
    val p = c.dir.resolve("text.jsonl")
    if !Files.isRegularFile(p) then Vector.empty
    else Files.readAllLines(p).toArray.toVector.map(_.asInstanceOf[String]).filter(_.nonEmpty).flatMap(entryOf)

  private def appendEntry(c: Context, e: Entry): Unit =
    Files.writeString(c.dir.resolve("text.jsonl"), Json.print(jsonOf(e), false) + "\n",
      StandardOpenOption.CREATE, StandardOpenOption.APPEND)

  private def rewriteEntries(c: Context, es: Vector[Entry]): Unit =
    writeSynced(c.dir.resolve("text.jsonl"), es.map(e => Json.print(jsonOf(e), false) + "\n").mkString)

  /** the text read up to a snapshot: its length and the chain hash of its tokens, from the entries */
  private def stateAt(c: Context, sid: Long): Option[(Int, String)] =
    var (n, h) = (0, root)
    var found = false
    c.entries.foreach { e =>
      if !found then
        n += e.tokens.length
        h = chain(h, e.tokens)
        if e.snapshot == sid then found = true
    }
    if found then Some((n, h)) else None

  private def writeSnapshot(c: Context, s: Snapshot): Unit =
    writeSynced(snapshotPath(c, s.id), Json.print(jsonOf(s), false))

  /** a block group's file, written once (content addressed): its hash */
  private def writeBlock(g: Vector[(Int, KvCache.Blocks, Int, Int)]): String =
    val key = g.map((layer, store, id, _) => layer -> store.k(id))
    groupHashes.getOrElse(key, {
      val s = new Scope
      try
        given Scope = s
        val tensors = g.flatMap { (layer, store, id, n) =>
          val k = store.k(id)
          val v = store.v(id)
          Seq(s"$layer.k" -> slice(k, Seq(0, 0, 0, 0), Seq(1, k.dim(1), n, k.dim(3))),
            s"$layer.v" -> slice(v, Seq(0, 0, 0, 0), Seq(1, v.dim(1), n, v.dim(3))))
        }
        val tmp = blocksDir.resolve(s"tmp-${java.util.UUID.randomUUID()}.safetensors")
        Mlx.saveSafetensors(tmp.toString, tensors,
          Map("mlx-scala" -> "context block 1", "positions" -> g.head._4.toString))
        val h = PrefixStore.fileHash(tmp)
        val file = blocksDir.resolve(h + ".safetensors")
        if Files.exists(file) then Files.delete(tmp) else Files.move(tmp, file, StandardCopyOption.ATOMIC_MOVE)
        groupHashes(key) = h
        h
      finally s.close()
    })

  /** the snapshot's blocks into the shared stores, the table rebuilt by layer */
  private def load(s: Snapshot): Option[Model.Snapshot] =
    try
      val tables = mutable.LinkedHashMap.empty[Int, mutable.ArrayBuffer[Int]]
      val tmp = new Scope
      try
        given Scope = tmp
        s.blocks.zipWithIndex.foreach { (h, j) =>
          val tensors = Mlx.loadSafetensors(blocksDir.resolve(h + ".safetensors").toString)
          val n = math.min(KvCache.block, s.offset - j * KvCache.block)
          tensors.toVector.collect { case (name, a) if name.endsWith(".k") =>
            val i = name.stripSuffix(".k").toInt
            val store = stores.getOrElseUpdate(i, new KvCache.Blocks)
            val id = held.get((i, h)) match
              case Some(Held(id, keys)) if store.alive(id) && (store.peek(id) eq keys) =>
                store.retain(id)
                id
              case _ =>
                val id = store.insert(KvCache.padded(a, n), KvCache.padded(tensors(s"$i.v"), n))
                held((i, h)) = Held(id, store.k(id))
                id
            tables.getOrElseUpdate(i, mutable.ArrayBuffer.empty) += id
          }
        }
      finally tmp.close()
      val snaps = tables.toMap.map { (i, t) =>
        val k0 = stores(i).k(t.head)
        i -> KvCache.Snap(new Scope, null, null, s.offset, k0.dim(1), k0.dim(3), null, stores(i), t.toArray)
      }
      if snaps.isEmpty then None else Some(model.snapshotOfBlocks(snaps, Map.empty, Map.empty, new Scope))
    catch case err @ (_: RuntimeException | _: java.io.IOException) =>
      System.err.println(s"context log: a block unread ($err)")
      None

  /** a file written whole, synced, then renamed into place */
  private def writeSynced(path: Path, text: String): Unit =
    val tmp = path.resolveSibling(path.getFileName.toString + ".tmp")
    Files.writeString(tmp, text)
    val ch = FileChannel.open(tmp, StandardOpenOption.WRITE)
    try ch.force(true)
    finally ch.close()
    Files.move(tmp, path, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)

object ContextLog:
  /** how long a swept block waits before it is deleted: a reader may have opened it just before pinning its snapshot */
  val graceMs: Long = 10 * 60 * 1000
  /** the chain hash before any token */
  val root: String = ""

  /** a snapshot of a context: a prefix (offset positions), its text's chain hash, and the blocks of its table */
  final case class Snapshot(id: Long, parent: Option[Long], offset: Int, hash: String, blocks: Vector[String],
      created: Long, summary: Option[String])

  /** a line of the text log beside the KV: the message, its tokens, and the snapshot after it */
  final case class Entry(snapshot: Long, role: String, text: String, tokens: Array[Int], entities: Set[String],
      files: Set[String])

  /** the hash of a token chain: chain(h, ts) after h and the tokens ts */
  def chain(h: String, tokens: Array[Int]): String =
    val md = MessageDigest.getInstance("SHA-256")
    md.update(h.getBytes("UTF-8"))
    val buf = java.nio.ByteBuffer.allocate(tokens.length * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN)
    tokens.foreach(t => buf.putInt(t))
    md.update(buf.array())
    PrefixStore.hex(md.digest)

  private def jsonOf(s: Snapshot): Json =
    val fields = Seq[(String, Json)](
      "mlx-scala" -> Json.Str("context 1"), "id" -> Json.num(s.id), "offset" -> Json.num(s.offset),
      "hash" -> Json.Str(s.hash), "created" -> Json.num(s.created),
      "blocks" -> Json.arr(s.blocks.map(Json.Str(_))*)) ++
      s.parent.map(p => "parent" -> Json.num(p)).toSeq ++ s.summary.map(t => "summary" -> Json.Str(t)).toSeq
    Json.obj(fields*)

  private def jsonOf(e: Entry): Json =
    Json.obj("snapshot" -> Json.num(e.snapshot), "role" -> Json.Str(e.role), "text" -> Json.Str(e.text),
      "tokens" -> Json.Str(e.tokens.mkString(",")),
      "entities" -> Json.arr(e.entities.toVector.sorted.map(Json.Str(_))*),
      "files" -> Json.arr(e.files.toVector.sorted.map(Json.Str(_))*))

  private def snapshotOf(p: Path): Option[Snapshot] =
    try
      val j = Json.fromText(Files.readString(p))
      if !j.field("mlx-scala").exists(_.string == "context 1") then None
      else Some(Snapshot(j("id").long, j.field("parent").map(_.long), j("offset").int, j("hash").string,
        j("blocks").list.map(_.string), j("created").long, j.field("summary").map(_.string)))
    catch case _: Exception => None

  private def entryOf(line: String): Option[Entry] =
    try
      val j = Json.fromText(line)
      val ts = j("tokens").string
      Some(Entry(j("snapshot").long, j("role").string, j("text").string,
        if ts.isEmpty then Array.empty[Int] else ts.split(',').map(_.toInt),
        j("entities").list.map(_.string).toSet, j("files").list.map(_.string).toSet))
    catch case _: Exception => None
