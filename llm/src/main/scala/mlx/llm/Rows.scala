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

  /** `bytes` of the file at `at`, little-endian */
  def read(file: Path, at: Long, bytes: Int): ByteBuffer =
    val b = new Array[Byte](bytes)
    Mlx.pread(fd(file), b, at)
    ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN)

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
