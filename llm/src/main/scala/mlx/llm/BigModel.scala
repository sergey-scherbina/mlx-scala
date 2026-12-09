package mlx.llm

import java.nio.file.{Files, Path, StandardOpenOption}

/** ONE BIG MODEL AT A TIME on a machine: two processes with a 20 GB model each page each other (a swap of 45 of 46 GB,
 * a decode at 0.2 tok/s). A model whose weights are over `limit` takes the machine's lock before it is loaded and gives
 * it back when closed; a second one finds the lock held and is refused at once, naming who holds it
 * (MLX_SCALA_BIG_WAIT_SECONDS: wait that long instead; MLX_SCALA_BIG_LOCK=off: no lock). Within one process the lock
 * is shared (a model of the gateway and one of its own weft). The lock is a file; one whose process is gone is stale
 * and taken over (a crash leaves no lock behind). The weights' pages themselves are shared by mapping (SafeTensors) */
object BigModel:
  /** gigabytes: OKAY_BIG_MODEL_GB (8) */
  def limit: Long =
    (sys.env.get("OKAY_BIG_MODEL_GB").orElse(sys.props.get("okay.big.gb")).flatMap(_.toDoubleOption).getOrElse(8.0) * 1e9).toLong

  def lockFile: Path = sys.env.get("MLX_SCALA_BIG_LOCK_FILE").orElse(sys.props.get("mlx.scala.big.lock")).map(Path.of(_))
    .getOrElse(Path.of(sys.props("user.home"), ".cache", "mlx-scala", "big-model.lock"))

  /** a held lock: `close` gives it back (once) */
  final class Hold private[BigModel] (counts: Boolean):
    private var open = counts
    def close(): Unit = synchronized { if open then { open = false; BigModel.release() } }

  private val none = Hold(false)
  private var holders = 0

  /** the weights of a directory, bytes */
  def bytes(dir: Path): Long =
    Files.list(dir).toArray.map(_.asInstanceOf[Path]).filter(_.toString.endsWith(".safetensors"))
      .map(p => Files.size(p.toRealPath())).sum

  /** the lock for the model of `dir` (`label`: what to say to the one refused), none held if it is small */
  def acquire(dir: Path, label: String): Hold =
    if sys.env.get("MLX_SCALA_BIG_LOCK").contains("off") || bytes(dir) < limit then none
    else
      val wait = sys.env.get("MLX_SCALA_BIG_WAIT_SECONDS").flatMap(_.toLongOption).getOrElse(0L)
      val until = System.nanoTime() + wait * 1_000_000_000L
      var got = tryTake(label)
      while got.isEmpty && System.nanoTime() < until do { Thread.sleep(2000); got = tryTake(label) }
      got match
        case Some(h) => h
        case None =>
          throw IllegalStateException(s"another big model is loaded on this machine (${holder.getOrElse("?")}); " +
            s"two do not fit (MLX_SCALA_BIG_WAIT_SECONDS=n waits, MLX_SCALA_BIG_LOCK=off ignores)")

  /** who holds the lock: "pid label" */
  def holder: Option[String] = try Some(Files.readString(lockFile).trim).filter(_.nonEmpty) catch case _: Exception => None

  private def pid: Long = ProcessHandle.current().pid()

  private def alive(p: Long): Boolean =
    try java.lang.ProcessBuilder("/bin/ps", "-p", p.toString).redirectErrorStream(true).start().waitFor() == 0
    catch case _: Exception => true

  private def tryTake(label: String): Option[Hold] = synchronized {
    if holders > 0 then { holders += 1; Some(Hold(true)) }
    else
      Files.createDirectories(lockFile.getParent)
      def create(): Boolean =
        try { Files.writeString(lockFile, s"$pid $label\n", StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE); true }
        catch case _: java.nio.file.FileAlreadyExistsException => false
      val ok = create() || {
        val gone = holder.flatMap(_.takeWhile(_ != ' ').toLongOption).forall(p => !alive(p))
        gone && { Files.deleteIfExists(lockFile); create() }
      }
      if ok then { holders = 1; Some(Hold(true)) } else None
  }

  private def release(): Unit = synchronized {
    holders -= 1
    if holders <= 0 then { holders = 0; Files.deleteIfExists(lockFile) }
  }

  private val byModel = java.util.IdentityHashMap[AnyRef, Hold]()

  /** `hold` kept for `model`: `free(model)` gives it back (when the model is closed) */
  def keep(model: AnyRef, hold: Hold): Unit = synchronized { byModel.put(model, hold) }
  def free(model: AnyRef): Unit = synchronized(Option(byModel.remove(model))).foreach(_.close())

  /** `load` under the lock: given back if the load fails, else with `model` (`free` it when closed) */
  def loading[M <: AnyRef](dir: Path, label: String)(load: => M): M =
    val hold = acquire(dir, label)
    try { val m = load; keep(m, hold); m } catch case e: Throwable => { hold.close(); throw e }
