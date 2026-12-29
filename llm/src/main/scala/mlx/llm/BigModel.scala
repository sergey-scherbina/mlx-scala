package mlx.llm

import java.nio.file.{Files, Path, StandardOpenOption}

/** ONE BIG MODEL AT A TIME, A PERSON'S FIRST. A process is `interactive` (MLX_SCALA_BIG_ROLE=interactive: the gateway an
 * agent is waiting on) or `batch` (everything else: a benchmark, a self-play round, a trainer). A batch process does not
 * take a big model while an interactive one was used lately (its heartbeat file, `beat()`, younger than
 * OKAY_BIG_INTERACTIVE_SECONDS, 600); and an interactive one that finds a batch process holding the lock asks it to
 * leave (SIGTERM, MLX_SCALA_BIG_PREEMPT=off: not) and takes the lock when it is gone — a person's request is never
 * refused for a benchmark. Before: whoever came first kept the machine, and the gateway, unloaded after its idle
 * minutes, came back to a benchmark's 12–27 GB and swap.
 *
 * ONE BIG MODEL AT A TIME on a machine: two processes with a 20 GB model each page each other (a swap of 45 of 46 GB,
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

  def interactive: Boolean =
    sys.props.get("mlx.scala.big.role").orElse(sys.env.get("MLX_SCALA_BIG_ROLE")).contains("interactive")
  private def role: String = if interactive then "interactive" else "batch"

  /** the interactive side's heartbeat: a file touched at each request and while one generates */
  def beatFile: Path = lockFile.resolveSibling("interactive.beat")
  def beat(): Unit =
    try
      Files.createDirectories(beatFile.getParent)
      Files.writeString(beatFile, System.currentTimeMillis().toString)
    catch case _: Exception => ()
  def interactiveSeconds: Long = sys.env.get("OKAY_BIG_INTERACTIVE_SECONDS").flatMap(_.toLongOption).getOrElse(600L)
  /** seconds since an interactive process last beat, if it did */
  def beatAge: Option[Long] =
    try Some((System.currentTimeMillis() - Files.readString(beatFile).trim.toLong) / 1000) catch case _: Exception => None
  private def interactiveLately: Boolean = beatAge.exists(_ < interactiveSeconds)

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

  /** WHAT OF A DIRECTORY'S WEIGHTS A LOAD NEVER HOLDS, bytes: the n-gram tables' shards (`Qwen4Names.tables`), read
   * from the disk a row at a time past the page cache (`Rows`) — 12.8 of Qwen4-35B's 35.2 GB. Counted whole, the 36 GB
   * machine could never run it in a batch process, whatever was free. 0 when the rows go through the page cache */
  def readByRows(dir: Path): Long =
    def tables(p: Path): Long =
      SafeTensors.header(p).tensors.collect { case (name, t) if name.contains(".ngram_embedding.shards.") =>
        val Vector(from, to) = t("data_offsets").list.map(_.long): @unchecked
        to - from }.sum
    if !Rows.noCache then 0L
    else Files.list(dir).toArray.map(_.asInstanceOf[Path]).filter(_.toString.endsWith(".safetensors"))
      .map(p => try tables(p.toRealPath()) catch case _: Exception => 0L).sum   // a header not read: counted whole

  /** ROOM BEFORE A BATCH LOAD, of any size: a small model is no business of the lock, yet its benchmark took
   * 23 GB beside the gateway and the machine swapped into a panic (2026-12-22). A batch process loads only when the
   * machine has room for the weights and MLX_SCALA_BATCH_RESERVE_GB (4) more, and its pressure is not critical; else it
   * waits for room (MLX_SCALA_BIG_WAIT_SECONDS) and is refused, saying why. MLX_SCALA_ROOM_CHECK=off: no check; an
   * interactive process is never checked. The room is free, speculative and file-backed pages, less the weights an
   * interactive process of another model holds by the lock while it was used lately (`heldByOthers`, the policy of
   * the lock: the OS would give them up, paging out the model a person waits on; an idle one may be paged) */
  def reserve: Long =
    (sys.env.get("MLX_SCALA_BATCH_RESERVE_GB").orElse(sys.props.get("mlx.scala.batch.reserve.gb"))
      .flatMap(_.toDoubleOption).getOrElse(4.0) * 1e9).toLong

  /** why `room` bytes at `pressure` are short of `need`, if they are (-1: not told, not short) */
  def short(room: Long, pressure: Int, need: Long): Option[String] =
    if pressure >= 4 then Some(s"the memory pressure is critical ($pressure)")
    else if room >= 0 && room < need then Some(f"room ${room / 1e9}%.1f GB, needed ${need / 1e9}%.1f GB")
    else None

  /** the weights in memory of the model an INTERACTIVE process holds by the lock (its label the directory), bytes: the
   * OS counts their mapped pages as room, but a batch load that takes it pages the gateway's model out */
  def heldByOthers(label: String): Long =
    lines.map(_.split(" ", 3)).filter(p => p.length == 3 && p(1) == "interactive" && p(2) != label)
      .filter(p => p(0).toLongOption.exists(q => q != pid && alive(q)))
      .map(p => try inMemory(Path.of(p(2))) catch case _: Exception => 0L).sum

  /** what of a directory's weights is in memory now, bytes: what the OS counts as room and a batch load would push
   * out. A gateway may keep a part of its files out of memory (Qwen4: 22 GB in of 35), and that part is nobody's; a
   * file it is not told of counts whole */
  private def inMemory(dir: Path): Long =
    Files.list(dir).toArray.map(_.asInstanceOf[Path]).filter(_.toString.endsWith(".safetensors")).map(_.toRealPath())
      .map(p => { val in = mlx.Mlx.resident(p.toString); if in < 0 then Files.size(p) else in }).sum

  /** room less what is held, not below 0 (-1, not told, stays) */
  def less(room: Long, held: Long): Long = if room < 0 then room else math.max(0L, room - held)

  /** the room without the pages held: they are among the FILES' pages of it, never among the unused. While the gateway
   * generates its weights are wired and in no part of the room (measured 2026-12-28: 18.1 GB of them in memory, room
   * 1.8 GB), so nothing is taken off the unused for them; between requests they are files' pages again */
  def without(room: Long, unused: Long, held: Long): Long =
    if room < 0 || unused < 0 then less(room, held) else math.min(room, unused) + math.max(0L, room - unused - held)

  private def roomChecked: Boolean =
    !interactive && !sys.env.get("MLX_SCALA_ROOM_CHECK").orElse(sys.props.get("mlx.scala.room.check")).contains("off")

  /** a batch process waits for room (up to `wait` s), else refused */
  private def roomFor(label: String, wait: Long, now: () => Option[String]): Unit =
    val until = System.nanoTime() + wait * 1_000_000_000L
    var why = now()
    while why.nonEmpty && System.nanoTime() < until do { Thread.sleep(2000); why = now() }
    why.foreach { w =>
      throw IllegalStateException(s"no room for $label on this machine: $w (the weights and " +
        s"MLX_SCALA_BATCH_RESERVE_GB=${reserve / 1e9} GB; MLX_SCALA_BIG_WAIT_SECONDS=n waits, " +
        "MLX_SCALA_ROOM_CHECK=off ignores)")
    }

  /** the lock for the model of `dir` (`label`: what to say to the one refused), none held if it is small */
  def acquire(dir: Path, label: String): Hold =
    val weights = bytes(dir)
    val wait = sys.env.get("MLX_SCALA_BIG_WAIT_SECONDS").flatMap(_.toLongOption).getOrElse(0L)
    if roomChecked then
      val loaded = weights - readByRows(dir)
      roomFor(label, wait, () =>
        val held = if interactiveLately then heldByOthers(label) else 0L
        val room = without(mlx.Mlx.memoryRoom, mlx.Mlx.memoryUnused, held)
        short(room, mlx.Mlx.memoryPressure, loaded + reserve).map(w =>
          if held > 0 then
            f"$w, the interactive gateway's model, ${held / 1e9}%.1f GB in memory, not counted (used lately)"
          else w))
    if sys.env.get("MLX_SCALA_BIG_LOCK").contains("off") || weights < limit then none
    else
      val until = System.nanoTime() + wait * 1_000_000_000L
      var got = tryTake(label)
      if got.isEmpty && interactive then got = preempt(label)
      while got.isEmpty && System.nanoTime() < until do { Thread.sleep(2000); got = tryTake(label) }
      got match
        case Some(h) => h
        case None =>
          if !interactive && interactiveLately && holder.isEmpty then
            throw IllegalStateException(s"the interactive gateway was used ${beatAge.getOrElse(0L)} s ago: a batch job does " +
              s"not take a big model beside it (OKAY_BIG_INTERACTIVE_SECONDS=${interactiveSeconds}; " +
              "MLX_SCALA_BIG_WAIT_SECONDS=n waits, MLX_SCALA_BIG_LOCK=off ignores)")
          throw IllegalStateException(s"another big model is loaded on this machine (${holder.getOrElse("?")}); " +
            s"two do not fit (MLX_SCALA_BIG_WAIT_SECONDS=n waits, MLX_SCALA_BIG_LOCK=off ignores)")

  /** an interactive process finding a BATCH process (by the lock's role word) holding the lock: it is asked to leave
   * (SIGTERM) and the lock taken over once it is gone (up to 40 s) */
  private def preempt(label: String): Option[Hold] =
    val parts = lines.find(_.split(" ", 3).lift(1).contains("batch")).orElse(lines.headOption).map(_.split(" ", 3).toVector).getOrElse(Vector.empty)
    val victim = parts.headOption.flatMap(_.toLongOption)
    if sys.env.get("MLX_SCALA_BIG_PREEMPT").contains("off") || parts.lift(1).forall(_ != "batch") || victim.isEmpty then None
    else
      System.err.println(s"[Warn] BigModel: the batch process ${victim.get} (${parts.drop(2).mkString(" ")}) holds the big-model " +
        "lock, an interactive one needs it: asked to leave (SIGTERM)")
      try java.lang.ProcessBuilder("/bin/kill", "-TERM", victim.get.toString).start().waitFor() catch case _: Exception => ()
      val until = System.nanoTime() + 40_000_000_000L
      var got = tryTake(label)
      while got.isEmpty && System.nanoTime() < until do { Thread.sleep(500); got = tryTake(label) }
      got

  /** who holds the lock: "pid role label" */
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

  /** a line's label: the last word group of "pid [role] label" */
  private def labelOf(l: String): String = l.split(" ", 3).last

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
    else if !interactive && interactiveLately then None
    else
      Files.createDirectories(lockFile.getParent)
      guarded {
        val live = lines.filter(l => pidOf(l) != pid && alive(pidOf(l)))
        if live.forall(labelOf(_) == label) then
          Files.writeString(lockFile, (live :+ s"$pid $role $label").mkString("", "\n", "\n"))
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
