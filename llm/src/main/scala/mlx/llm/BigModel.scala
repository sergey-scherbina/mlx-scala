package mlx.llm

import java.nio.file.{Files, Path, StandardOpenOption}

/** ONE BIG MODEL AT A TIME on a machine: two processes with a 20 GB model each page each other (a swap of 45 of 46 GB,
 * a decode at 0.2 tok/s). A model whose weights are over `limit` takes the machine's lock before it is loaded and gives
 * it back when closed; a second one finds the lock held and is refused at once, naming who holds it
 * (MLX_SCALA_BIG_WAIT_SECONDS: wait that long instead; MLX_SCALA_BIG_LOCK=off: no lock). Within one process the lock
 * is shared (a model of the gateway and one of its own weft). The lock is a file; one whose process is gone is stale
 * and taken over (a crash leaves no lock behind); the same model in two processes shares it. The weights' pages themselves are shared by mapping (SafeTensors) */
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

  /** this process's id (no ProcessHandle on Scala Native): the parent of a shell it starts */
  private lazy val pid: Long =
    val p = java.lang.ProcessBuilder("/bin/sh", "-c", "echo $PPID").start()
    val out = String(p.getInputStream.readAllBytes()).trim
    p.waitFor()
    out.toLongOption.getOrElse(0L)

  private def alive(p: Long): Boolean =
    try java.lang.ProcessBuilder("/bin/ps", "-p", p.toString).redirectErrorStream(true).start().waitFor() == 0
    catch case _: Exception => true

  private def lines: Vector[String] =
    try Files.readString(lockFile).linesIterator.map(_.trim).filter(_.nonEmpty).toVector catch case _: Exception => Vector.empty

  private def pidOf(l: String): Long = l.takeWhile(_ != ' ').toLongOption.getOrElse(0L)

  /** the lock file is changed by one process at a time: a guard file made atomically (one older than 10 s is stale) */
  private def guarded[A](f: => A): A =
    val guard = lockFile.resolveSibling(lockFile.getFileName.toString + ".guard")
    Files.createDirectories(guard.getParent)
    def take(): Boolean =
      try { Files.writeString(guard, "x", StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE); true }
      catch case _: java.nio.file.FileAlreadyExistsException => false
    var n = 0
    while !take() do
      n += 1
      if n > 50 then { Files.deleteIfExists(guard); n = 0 }
      Thread.sleep(200)
    try f finally Files.deleteIfExists(guard)

  /** the lock is one file, a line "pid label" for each process that holds it. A process of the SAME model (the same
   * label: the stable and the next gateway, a gateway and its weft) takes a line beside the others — the weights are
   * mapped files, their pages are shared, only the caches are each one's; a different model is refused */
  private def tryTake(label: String): Option[Hold] = synchronized {
    if holders > 0 then { holders += 1; Some(Hold(true)) }
    else
      Files.createDirectories(lockFile.getParent)
      guarded {
        val live = lines.filter(l => pidOf(l) != pid && alive(pidOf(l)))
        if live.forall(_.dropWhile(_ != ' ').trim == label) then
          Files.writeString(lockFile, (live :+ s"$pid $label").mkString("", "\n", "\n"))
          holders = 1
          Some(Hold(true))
        else
          Files.writeString(lockFile, live.mkString("", "\n", "\n"))
          None
      }
  }

  private def release(): Unit = synchronized {
    holders -= 1
    if holders <= 0 then
      holders = 0
      guarded {
        val rest = lines.filter(l => pidOf(l) != pid && alive(pidOf(l)))
        if rest.isEmpty then Files.deleteIfExists(lockFile) else Files.writeString(lockFile, rest.mkString("", "\n", "\n"))
      }
  }

  private val byModel = java.util.IdentityHashMap[AnyRef, Hold]()

  /** `hold` kept for `model`: `free(model)` gives it back (when the model is closed) */
  def keep(model: AnyRef, hold: Hold): Unit = synchronized { byModel.put(model, hold) }
  def free(model: AnyRef): Unit = synchronized(Option(byModel.remove(model))).foreach(_.close())

  /** `load` under the lock: given back if the load fails, else with `model` (`free` it when closed) */
  def loading[M <: AnyRef](dir: Path, label: String)(load: => M): M =
    val hold = acquire(dir, label)
    try { val m = load; keep(m, hold); m } catch case e: Throwable => { hold.close(); throw e }
