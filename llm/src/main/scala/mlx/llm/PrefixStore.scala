package mlx.llm

import java.nio.file.{Files, Path, StandardCopyOption}
import java.security.MessageDigest
import scala.collection.mutable
import okay.effects.json.Json
import mlx.*
import mlx.Mlx.*

/** PREFIXES ON DISK: snapshots of a model's state written in a directory of the model's own, so a prefix computed
 * before a restart is not computed again. A snapshot of KV blocks is written BLOCK BY BLOCK, content addressed (the
 * same positions once, however many prefixes share them), a manifest naming its table; any other snapshot is written
 * whole as .safetensors with the prefix's tokens in the metadata (the earlier format, read still). The index is the
 * files' headers and manifests, read at start (no tensor loaded); a snapshot is loaded when a prompt wants it, its
 * blocks shared with every snapshot loaded before. Prefixes shorter than `minTokens` are not written (computing them
 * is cheaper than reading); the oldest go when the store holds more than `budget` bytes. The blocks no manifest names
 * are swept (mark and sweep: the manifests are the truth), deleted after a grace period. */
final class PrefixStore(val dir: Path, model: Model, val budget: Long = 4L << 30, val minTokens: Int = 1024):
  import PrefixStore.*

  Files.createDirectories(blocksDir)
  Files.createDirectories(gcDir)

  private final class Entry(val tokens: Array[Int], val path: Path, val manifest: Boolean)

  private val index = mutable.ArrayBuffer.empty[Entry]
  /** the blocks loaded, one store a layer: every snapshot loaded from here shares them */
  private val stores = mutable.Map.empty[Int, KvCache.Blocks]
  /** a block the store has, by (layer, content hash): its id and the keys' handle (a freed id reused is another) */
  private final case class Held(id: Int, keys: Arr)
  private val held = mutable.Map.empty[(Int, String), Held]
  /** a block group's content hash once written, by its (layer, keys handle) in order */
  private val groupHashes = mutable.Map.empty[Vector[(Int, Arr)], String]

  scan()
  gc()

  private def blocksDir: Path = dir.resolve("blocks")
  private def gcDir: Path = dir.resolve("gc")

  private def scan(): Unit =
    index.clear()
    files(dir).foreach { p =>
      val name = p.getFileName.toString
      if name.endsWith(".json") then manifestOf(p).foreach(m => index += Entry(m.tokens, p, true))
      else if name.endsWith(".safetensors") then tokensOf(p).foreach(t => index += Entry(t, p, false))
    }

  def size: Int = index.size

  /** the prefix files' and the live blocks' bytes */
  def bytes: Long =
    index.iterator.map(e => stat(e.path).fold(0L)(_._2)).sum +
      files(blocksDir).iterator.map(p => stat(p).fold(0L)(_._2)).sum

  /** the longest prefix on disk that `prompt` begins with, shorter than it */
  def best(prompt: Array[Int], longerThan: Int): Option[Int] =
    index.iterator.filter(e => e.tokens.length > longerThan && e.tokens.length < prompt.length &&
      PrefixCache.startsWith(prompt, e.tokens)).map(_.tokens.length).maxOption

  /** the smallest prefix on disk at or past `prompt`'s end whose tokens begin the same (the caller cuts it back to
   * the prompt): the read depth `PrefixCache.lookup(atOrPast)` wants */
  def bestAtOrPast(prompt: Array[Int]): Option[Int] =
    index.iterator.filter(e => e.tokens.length >= prompt.length && PrefixCache.startsWith(e.tokens, prompt))
      .map(_.tokens.length).minOption

  /** the snapshot of that prefix, loaded: the one `prompt` begins with, or (`atOrPast`) the one that begins with
   * `prompt` */
  def load(prompt: Array[Int], length: Int, atOrPast: Boolean = false): Option[(Array[Int], Model.Snapshot)] =
    index.find(e => e.tokens.length == length &&
      (if atOrPast then PrefixCache.startsWith(e.tokens, prompt) else PrefixCache.startsWith(prompt, e.tokens)))
      .flatMap(e => if e.manifest then loadBlocks(e) else loadDense(e))

  private def remove(e: Entry): Unit =
    index -= e
    Files.deleteIfExists(e.path)

  /** a whole .safetensors prefix */
  private def loadDense(e: Entry): Option[(Array[Int], Model.Snapshot)] =
    // MLX answers a missing file by ENDING THE PROCESS (its C++ error handler), not by an exception: look first
    if !Files.isRegularFile(e.path) then { index -= e; None } else
    try
      val owner = new Scope
      given Scope = owner
      val tensors = Mlx.loadSafetensors(e.path.toString)
      Files.setLastModifiedTime(e.path, java.nio.file.attribute.FileTime.fromMillis(System.currentTimeMillis()))
      Some((e.tokens, model.snapshotOf(tensors, metaOf(e.path), owner)))
    // a file another process (a second gateway on the same directory) evicted between the index and now is a miss
    catch case err @ (_: RuntimeException | _: java.io.IOException) =>
      System.err.println(s"prefix store: ${e.path} unread ($err), dropped")
      remove(e)
      None

  /** a block-table manifest: its blocks read once (one already in memory shared), the table rebuilt */
  private def loadBlocks(e: Entry): Option[(Array[Int], Model.Snapshot)] =
    if model == null then None
    else manifestOf(e.path).flatMap { m =>
      val paths = m.blocks.map(b => blocksDir.resolve(b + ".safetensors"))
      if m.blocks.isEmpty || m.layers.isEmpty || paths.exists(p => !Files.isRegularFile(p)) then
        // a block gone (another process's sweep, a crash): the manifest cannot be read
        remove(e)
        None
      else
        val tables = mutable.LinkedHashMap.empty[Int, mutable.ArrayBuffer[Int]]
        var ok = false
        try
          val tmp = new Scope
          try
            given Scope = tmp
            m.blocks.foreach { h =>
              val file = blocksDir.resolve(h + ".safetensors")
              val tensors = Mlx.loadSafetensors(file.toString)
              // a tail was written cut to its positions: a block in memory is whole (what follows is written next)
              val n = header(file).flatMap(_.get("positions")).flatMap(_.toIntOption).getOrElse(KvCache.block)
              def whole(a: Arr): Arr =
                if n >= KvCache.block then a
                else concatenate(Seq(a, zeros(Seq(1, a.dim(1), KvCache.block - n, a.dim(3)), a.dtype)), 2)
              m.layers.foreach { i =>
                val k = whole(tensors.getOrElse(s"$i.k", sys.error(s"no $i.k in block $h")))
                val v = whole(tensors.getOrElse(s"$i.v", sys.error(s"no $i.v in block $h")))
                val store = stores.getOrElseUpdate(i, new KvCache.Blocks)
                val id = held.get((i, h)) match
                  case Some(Held(id, keys)) if store.alive(id) && (store.peek(id) eq keys) =>
                    store.retain(id)
                    id
                  case _ =>
                    val id = store.insert(k, v)
                    held((i, h)) = Held(id, store.k(id))
                    id
                tables.getOrElseUpdate(i, mutable.ArrayBuffer.empty) += id
              }
            }
            ok = true
          finally
            tmp.close()
            if !ok then tables.foreach((i, t) => t.foreach(id => stores(i).release(id)))
          val snaps = tables.toMap.map { (i, t) =>
            val k0 = stores(i).k(t.head)
            i -> KvCache.Snap(new Scope, null, null, m.offset, k0.dim(1), k0.dim(3), null, stores(i), t.toArray)
          }
          Files.setLastModifiedTime(e.path, java.nio.file.attribute.FileTime.fromMillis(System.currentTimeMillis()))
          Some((e.tokens, model.snapshotOfBlocks(snaps, Map.empty, Map.empty, new Scope)))
        catch case err @ (_: RuntimeException | _: java.io.IOException) =>
          System.err.println(s"prefix store: ${e.path} unread ($err), dropped")
          remove(e)
          None
    }

  /** a prefix written, unless short or there already */
  def save(tokens: Array[Int], snapshot: Model.Snapshot): Unit =
    if tokens.length >= minTokens && !index.exists(_.tokens.sameElements(tokens)) then
      tableOf(snapshot) match
        case Some((offset, groups)) => saveBlocks(tokens, offset, groups)
        case None => saveDense(tokens, snapshot)

  /** a whole .safetensors prefix: the snapshot's tensors as they are */
  private def saveDense(tokens: Array[Int], snapshot: Model.Snapshot): Unit =
    val path = dir.resolve(f"${java.util.Arrays.hashCode(tokens)}%08x-${tokens.length}.safetensors")
    val s = new Scope
    given Scope = s
    try
      Mlx.saveSafetensors(path.toString, snapshot.tensors,
        snapshot.meta + ("tokens" -> tokens.mkString(",")) + ("mlx-scala" -> "prefix 1"))
      index += Entry(tokens, path, false)
    finally s.close()
    trim()

  /** the snapshot as one table of KV blocks, when it is all KV and its layers agree: (offset, each block's layers
   * with the store, block and positions) */
  private def tableOf(snapshot: Model.Snapshot): Option[(Int, Vector[Vector[(Int, KvCache.Blocks, Int, Int)]])] =
    val kvs = snapshot.kvBlocks.sortBy(_._1)
    val tables = kvs.map(_._2.table)
    if kvs.isEmpty || tables.exists(_ == null) then None
    else
      val offsets = kvs.map(_._2.offset).distinct
      val ts = tables.map(_.nn.toVector)
      if offsets.length != 1 || ts.head.isEmpty || ts.exists(_.length != ts.head.length) then None
      else
        val offset = offsets.head
        Some((offset, (0 until ts.head.length).toVector.map { j =>
          kvs.indices.toVector.map { li =>
            val (i, snap) = kvs(li)
            (i, snap.store, ts(li)(j), math.min(KvCache.block, offset - j * KvCache.block))
          }
        }))

  /** the blocks written once each (a file already there is the same content), the manifest after them (a crash
   * between leaves blocks no manifest names: garbage, swept) */
  private def saveBlocks(tokens: Array[Int], offset: Int,
      groups: Vector[Vector[(Int, KvCache.Blocks, Int, Int)]]): Unit =
    val s = new Scope
    try
      given Scope = s
      val hashes = groups.map { g =>
        // the hash of what the file holds, read from the file written (converting every value to the host is slow)
        val key = g.map((layer, store, id, _) => layer -> store.k(id))
        groupHashes.getOrElse(key, {
          val tensors = g.flatMap { (layer, store, id, n) =>
            val k = store.k(id)
            val v = store.v(id)
            Seq(s"$layer.k" -> slice(k, Seq(0, 0, 0, 0), Seq(1, k.dim(1), n, k.dim(3))),
              s"$layer.v" -> slice(v, Seq(0, 0, 0, 0), Seq(1, v.dim(1), n, v.dim(3))))
          }
          // MLX adds .safetensors to a name without it: the temporary one ends with it, and the move is atomic
          val tmp = blocksDir.resolve(s"tmp-${java.util.UUID.randomUUID()}.safetensors")
          Mlx.saveSafetensors(tmp.toString, tensors,
            Map("mlx-scala" -> "block 1", "positions" -> g.head._4.toString))
          val h = fileHash(tmp)
          val file = blocksDir.resolve(h + ".safetensors")
          if Files.exists(file) then Files.delete(tmp)
          else Files.move(tmp, file, StandardCopyOption.ATOMIC_MOVE)
          groupHashes(key) = h
          h
        })
      }
      writeManifest(tokens, offset, groups.head.map(_._1), hashes)
    finally s.close()
    trim()

  private def writeManifest(tokens: Array[Int], offset: Int, layers: Vector[Int], hashes: Vector[String]): Unit =
    val path = dir.resolve(f"${java.util.Arrays.hashCode(tokens)}%08x-${tokens.length}.json")
    val j = Json.obj("mlx-scala" -> Json.Str("prefix 2"), "tokens" -> Json.Str(tokens.mkString(",")),
      "offset" -> Json.num(offset), "layers" -> Json.arr(layers.map(i => Json.num(i))*),
      "blocks" -> Json.arr(hashes.map(Json.Str(_))*))
    val tmp = path.resolveSibling(path.getFileName.toString + ".tmp")
    Files.writeString(tmp, Json.print(j, false))
    Files.move(tmp, path, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
    index += Entry(tokens, path, true)

  /** over budget: the least recently used prefixes dropped, the blocks no manifest names swept. The bytes given back */
  def trim(): Long =
    val before = bytes
    while bytes > budget && index.nonEmpty do
      remove(index.minBy(e => stat(e.path).fold(Long.MaxValue)(_._1)))
      gc()
    before - bytes

  /** mark and sweep: a block no manifest names is moved to gc/ (a writer may have written it and not its manifest
   * yet: not before the grace), a gc file past the grace deleted. (moved, deleted) */
  def gc(graceMs: Long = PrefixStore.graceMs): (Int, Int) =
    val now = System.currentTimeMillis()
    val live = mutable.Set.empty[String]
    files(dir).foreach { p =>
      if p.getFileName.toString.endsWith(".json") then manifestOf(p).foreach(m => live ++= m.blocks)
    }
    var moved = 0
    files(blocksDir).foreach { p =>
      val hash = p.getFileName.toString.stripSuffix(".safetensors")
      val age = now - stat(p).fold(now)(_._1)
      if !live(hash) && age >= graceMs then
        Files.move(p, gcDir.resolve(s"${p.getFileName}.$now"), StandardCopyOption.REPLACE_EXISTING)
        moved += 1
    }
    var deleted = 0
    files(gcDir).foreach { p =>
      val stamp = p.getFileName.toString.split('.').lastOption.flatMap(_.toLongOption).getOrElse(0L)
      if now - stamp >= graceMs then
        Files.deleteIfExists(p)
        deleted += 1
    }
    (moved, deleted)

object PrefixStore:
  /** how long a swept block waits before it is deleted: a reader may have opened it just before its snapshot */
  val graceMs: Long = 10 * 60 * 1000

  /** a block-table prefix: its tokens, how far it holds, its KV layers and its blocks (a hash each), in order */
  private[llm] final case class Manifest(tokens: Array[Int], offset: Int, layers: Vector[Int],
      blocks: Vector[String])

  /** the regular files of a directory (none if it is gone) */
  private[llm] def files(dir: Path): Vector[Path] =
    if !Files.isDirectory(dir) then Vector.empty
    else
      val st = Files.list(dir)
      try st.toArray.map(_.asInstanceOf[Path]).filter(Files.isRegularFile(_)).toVector
      finally st.close()

  /** a file's (modified time in ms, bytes), or none when it is gone */
  def stat(p: Path): Option[(Long, Long)] =
    try Some((Files.getLastModifiedTime(p).toMillis, Files.size(p))) catch case _: java.io.IOException => None

  /** a directory for a model's prefixes: under `root`, by the model's directory's name */
  def forModel(root: Path, modelDir: Path, model: Model, budget: Long = 4L << 30): PrefixStore =
    val snap = modelDir.getFileName.toString
    val repo = Option(modelDir.getParent).flatMap(p => Option(p.getParent)).map(_.getFileName.toString).getOrElse("")
    PrefixStore(root.resolve(s"$repo-$snap".replaceAll("[^A-Za-z0-9._-]", "_")), model, budget)

  /** a .safetensors file's metadata: its header's `__metadata__`, read without the tensors */
  private def header(p: Path): Option[Map[String, String]] =
    try
      val in = Files.newInputStream(p)
      try
        val len = java.nio.ByteBuffer.wrap(in.readNBytes(8)).order(java.nio.ByteOrder.LITTLE_ENDIAN).getLong
        if len <= 0 || len > (64L << 20) then None
        else
          val h = Json.fromText(String(in.readNBytes(len.toInt), "UTF-8"))
          Some(h("__metadata__") match
            case Json.Obj(f) => f.collect { case (k, Json.Str(v)) => k -> v }.toMap
            case _ => Map.empty)
      finally in.close()
    catch case _: Exception => None
  private def metaOf(p: Path): Map[String, String] = header(p).getOrElse(Map.empty)
  private def tokensOf(p: Path): Option[Array[Int]] =
    header(p).filter(_.get("mlx-scala").contains("prefix 1")).flatMap(_.get("tokens"))
      .map(t => if t.isEmpty then Array.empty[Int] else t.split(',').map(_.toInt))

  /** a manifest read, or none when it is not one (or its JSON is broken) */
  private[llm] def manifestOf(p: Path): Option[Manifest] =
    try
      val j = Json.fromText(Files.readString(p))
      if !j.field("mlx-scala").exists(_.string == "prefix 2") then None
      else
        val tokens = j("tokens").string
        Some(Manifest(if tokens.isEmpty then Array.empty[Int] else tokens.split(',').map(_.toInt),
          j("offset").int, j("layers").list.map(_.int), j("blocks").list.map(_.string)))
    catch case _: Exception => None

  /** a file's content hash: what a block is named by (the bytes written, so no value is converted to hash it) */
  private[llm] def fileHash(p: Path): String =
    val md = MessageDigest.getInstance("SHA-256")
    val in = Files.newInputStream(p)
    try
      val buf = new Array[Byte](1 << 20)
      var n = in.read(buf)
      while n > 0 do
        md.update(buf, 0, n)
        n = in.read(buf)
    finally in.close()
    hex(md.digest)

  private[llm] def hex(bs: Array[Byte]): String =
    val sb = new StringBuilder(bs.length * 2)
    bs.foreach(b => sb.append(f"${b & 0xff}%02x"))
    sb.toString
