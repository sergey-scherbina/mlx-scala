package mlx.llm

import java.nio.{ByteBuffer, ByteOrder}
import java.nio.file.Path
import mlx.Mlx

/** THE ROWS OF A TABLE THAT STAYS ON THE DISK (the PLE's n-gram table): read by byte range, the OS NOT keeping their
 * pages (F_NOCACHE — a table's random rows would else push the experts' pages out of the cache under pressure;
 * MLX_SCALA_PLE_NOCACHE=0 turns it off) */
object Rows:
  val noCache: Boolean = !sys.env.get("MLX_SCALA_PLE_NOCACHE").contains("0")
  private val fds = scala.collection.mutable.HashMap.empty[Path, Int]
  private def fd(p: Path): Int = fds.synchronized(fds.getOrElseUpdate(p,
    if noCache then Mlx.openFdNoCache(p.toString) else Mlx.openFd(p.toString)))

  // false once the native library turns out to be an older one (no okm_pread): the plain read below from then on
  @volatile private var native = true
  private val channels = scala.collection.mutable.HashMap.empty[Path, java.nio.channels.FileChannel]

  /** `bytes` of the file at `at`, little-endian */
  def read(file: Path, at: Long, bytes: Int): ByteBuffer =
    val b = new Array[Byte](bytes)
    if native then
      try Mlx.pread(fd(file), b, at)
      catch case _: (LinkageError | NoSuchElementException | IllegalArgumentException) =>   // an older libokm
        native = false
        plain(file, at, b)
    else plain(file, at, b)
    ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN)

  private def plain(file: Path, at: Long, into: Array[Byte]): Unit =
    val ch = channels.synchronized(channels.getOrElseUpdate(file,
      java.nio.channels.FileChannel.open(file, java.nio.file.StandardOpenOption.READ)))
    val b = ByteBuffer.wrap(into)
    var pos = at
    while b.hasRemaining do
      val r = ch.read(b, pos)
      require(r > 0, "short read")
      pos += r

  /** reads at once (MLX_SCALA_PLE_THREADS, 32; 1: one after another). A row off the disk is ~0.1 ms of waiting, and a
   * token of Qwen4 asks for 16 rows of three parts: one after another 5.2 ms a token, four fifths of a prompt's time on
   * an M4 Max, the GPU idle; the SSD serves 32 at once at 5-7 µs each */
  val threads: Int = sys.env.get("MLX_SCALA_PLE_THREADS").flatMap(_.toIntOption).getOrElse(32).max(1)
  private lazy val pool = java.util.concurrent.Executors.newFixedThreadPool(threads - 1, { (r: Runnable) =>
    val t = Thread(r, "table-rows")
    t.setDaemon(true)
    t
  })

  /** `f` of each of 0 until n, `threads` at a time, the caller's among them; all done when it returns. The first
   * failure is thrown */
  def each(n: Int)(f: Int => Unit): Unit =
    val next = java.util.concurrent.atomic.AtomicInteger(0)
    val work: Runnable = () =>
      var i = next.getAndIncrement()
      while i < n do { f(i); i = next.getAndIncrement() }
    val others = Vector.fill(math.min(threads, n) - 1)(pool.submit(work))
    try work.run()
    finally next.set(n)   // a failure here: the others stop at their next one
    others.foreach(o => try o.get() catch case e: java.util.concurrent.ExecutionException => throw e.getCause)

  /** rows kept in memory (MLX_SCALA_PLE_ROWS a layer, default 8192; 0: none) — HOT ROWS: an n-gram bucket a text
   * repeats (its common words, its code's keywords) is read once, not again every token */
  val cacheRows: Int = sys.env.get("MLX_SCALA_PLE_ROWS").flatMap(_.toIntOption).getOrElse(8192)

/** the most recently used `capacity` dequantized rows of one table, by row number */
final class RowCache(limit: Int):
  private val map = new java.util.LinkedHashMap[Long, Array[Float]](16, 0.75f, true):
    override def removeEldestEntry(e: java.util.Map.Entry[Long, Array[Float]]): Boolean = size() > limit
  var hits = 0L
  var misses = 0L
  def get(row: Long): Array[Float] | Null = synchronized {
    val r = map.get(row)
    if r == null then misses += 1 else hits += 1
    r
  }
  def put(row: Long, values: Array[Float]): Unit = if limit > 0 then synchronized { map.put(row, values); () }

/** THE ROWS OF ONE TABLE by number: from the cache, or read (`read` a row, many at once) — and READ AHEAD: a prompt's
 * next chunk is known while this one is computed, so its rows (6400 of 512 tokens of Qwen4, 0.1 s with the GPU idle)
 * come from the disk meanwhile. What is read ahead waits outside the cache (a chunk's rows nearly fill it) until asked
 * for. A row is always found by its number: a wrong guess of the next chunk costs reads, never a wrong value */
final class RowReader(limit: Int, read: Long => Array[Float]):
  val cache = RowCache(limit)
  private final class Ahead(val rows: Array[Long]):
    val values = new Array[Array[Float] | Null](rows.length)
    val at: Map[Long, Int] = rows.iterator.zipWithIndex.toMap
    val done = java.util.concurrent.CountDownLatch(1)
  private var coming = Vector.empty[Ahead]

  private def fill(rows: Array[Long], values: Array[Array[Float] | Null]): Unit =
    val missing = rows.indices.filter(values(_) == null).toArray
    Rows.each(missing.length)(m => values(missing(m)) = read(rows(missing(m))))

  /** the values of `rows` (distinct), in their order. It takes what was read ahead for it — the most of both the same —
   * and leaves another chunk's: neighbours share common n-grams, and by one of those the next chunk's was taken */
  def of(rows: Array[Long]): Array[Array[Float]] =
    val mine = synchronized {
      val (a, b) = coming.partition { c =>
        val both = rows.count(c.at.contains)
        both * 2 > rows.length && both * 2 > c.rows.length
      }
      coming = b
      a
    }
    mine.foreach(_.done.await())
    val values = rows.map(r => mine.iterator.flatMap(a => a.at.get(r).map(a.values(_))).find(_ != null)
      .getOrElse(cache.get(r)))
    fill(rows, values)
    rows.indices.foreach(i => cache.put(rows(i), values(i).nn))
    values.map(_.nn)

  /** `rows` (distinct) read in the background for an `of` to come. At most `RowReader.most` wait: the eldest (a
   * request gone) is dropped. A failure to read is left to `of`, which reads again and throws */
  def ahead(rows: Array[Long]): Unit =
    val fresh = synchronized {
      if rows.isEmpty || coming.exists(c => rows.forall(c.at.contains)) then None
      else
        val a = Ahead(rows)
        coming = (coming :+ a).takeRight(RowReader.most)
        Some(a)
    }
    fresh.foreach(a => RowReader.reader.execute { () =>
      try
        rows.indices.foreach(i => a.values(i) = cache.get(rows(i)))
        fill(a.rows, a.values)
      catch case _: Exception => ()
      finally a.done.countDown()
    })

object RowReader:
  val most = 4
  private lazy val reader = java.util.concurrent.Executors.newSingleThreadExecutor { (r: Runnable) =>
    val t = Thread(r, "rows-ahead")
    t.setDaemon(true)
    t
  }
