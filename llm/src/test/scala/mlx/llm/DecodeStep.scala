package mlx.llm

import mlx.*

/**
 * A QWEN4 DECODE STEP, MEASURED on the real weights without a second whole model: the first `layers` layers alone
 * (`Qwen4Load(layers = n)`: mapped from the same files as the gateway's, a fifth of the memory for 8). Tokens a second
 * alone (no drafts, no guesses: the plain step), arrays made a token (`Scope.made`: every op's result), then the
 * stages with a wait after each (`Qwen4.profile`). `decodeStep [layers] [tokens] [runs] [ab] [modes=base,proj,..]`
 */
@main def decodeStep(args: String*): Unit =
  val layers = args.lift(0).flatMap(_.toIntOption).getOrElse(8)
  val tokens = args.lift(1).flatMap(_.toIntOption).getOrElse(200)
  val runs = args.lift(2).flatMap(_.toIntOption).getOrElse(3)
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val t0 = System.nanoTime()
  val model = Qwen4Load(dir, layers = layers)
  println(f"$layers layers loaded in ${(System.nanoTime() - t0) / 1e9}%.1f s, MLX active ${Mlx.activeMemory / 1e9}%.1f GB")
  val chat = Chat.load(dir)
  val prompt = chat.ask("Write a short story about a lighthouse keeper.", Map("enable_thinking" -> false))
  val os = java.lang.management.ManagementFactory.getOperatingSystemMXBean
    .asInstanceOf[com.sun.management.OperatingSystemMXBean]
  // the CPU time of THIS thread, the one that builds each step's graph and encodes its kernels (MLX encodes on the
  // caller's thread): what the GPU's other work hardly changes
  val threads = java.lang.management.ManagementFactory.getThreadMXBean
  var cpuMs = 0.0
  def run(n: Int): (Double, Double) =
    val s = Session(model, prompt, n, _ => false)
    s.next(): Unit
    val made0 = Scope.made
    val t = System.nanoTime()
    val c0 = threads.getCurrentThreadCpuTime
    var k = 0
    while s.next().isDefined do k += 1
    val secs = (System.nanoTime() - t) / 1e9
    cpuMs = (threads.getCurrentThreadCpuTime - c0) / 1e6 / k
    val ops = (Scope.made - made0).toDouble / k
    s.close()
    (k / secs, ops)
  def text(n: Int): Seq[Int] =
    val s = Session(model, prompt, n, _ => false)
    val out = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toSeq
    s.close(); out
  // THE SWITCHES (`ab`): each of the decode's fusions alone over the ones live before (`base`: the hyper-connection
  // in five kernels), then all; the logits of each against base's, the same greedy tokens, then runs alternated
  val ab = args.contains("ab")
  val only = args.find(_.startsWith("modes=")).map(_.drop(6).split(',').toSeq)
  val modes = only.getOrElse(if ab then Seq("base", "proj", "delta", "moe", "all") else Seq("all"))
  def set(m: String): Unit =
    Qwen4.fusedHyper = m != "ops"; Qwen4.fusedLow = m != "ops"
    Qwen4.fusedProj = Set("proj", "delta", "all", "bn", "rt")(m)
    Qwen4.fusedDelta = Set("delta", "all", "bn", "rt")(m)
    Qwen4.fusedMoeEnd = Set("moe", "all", "bn", "rt")(m)
    Qwen4.fusedBackNorm = Set("bn", "rt")(m)
    Qwen4.fusedRoute = m == "rt"
  // the logits after the prompt, after each of 16 tokens fed one by one and of 4 threes (a pass checking drafts)
  def logits(m: String): Array[Float] =
    set(m)
    given Scope = new Scope
    val st = model.newState()
    val rows = Seq(model.logits(Mlx.ints(prompt, 1, prompt.length), st)) ++
      prompt.take(16).map(t => model.logits(Mlx.ints(Array(t), 1, 1), st)) ++
      prompt.slice(16, 28).grouped(3).map(t => model.logits(Mlx.ints(t, 1, 3), st))
    val out = rows.flatMap(r => Mlx.astype(r, Dtype.Float32).toFloats).toArray
    st.close(); out
  def apart(name: String, a: Array[Float], b: Array[Float]): Unit =
    val rms = math.sqrt(a.indices.map(i => math.pow(a(i) - b(i), 2)).sum / a.length)
    val scale = math.sqrt(a.map(x => x.toDouble * x).sum / a.length)
    val worst = a.indices.map(i => math.abs(a(i) - b(i))).max
    println(f"logits $name: rms diff $rms%.4f of $scale%.3f (${100 * rms / scale}%.2f%%), worst $worst%.3f")
  if ab then
    val plain = logits("ops")
    val base = logits("base")
    apart("ops vs base", plain, base)
    for m <- modes.filter(_ != "base") do
      val l = logits(m)
      apart(s"base vs $m", base, l)
      apart(s"ops vs $m", plain, l)
    val texts = modes.map { m => set(m); text(60) }
    println(s"greedy, 60 tokens, ${modes.head}: ${chat.tokenizer.decode(texts(0)).take(160)}")
    for (m, t) <- modes.zip(texts).tail do
      println(s"  $m the same for ${texts(0).zip(t).takeWhile(_ == _).length}")
  run(20): Unit // warm
  val got = scala.collection.mutable.LinkedHashMap.empty[String, Vector[(Double, Double, Double)]]
  for r <- 1 to runs; m <- modes do
    set(m)
    val (tps, ops) = run(tokens)
    got(m) = got.getOrElse(m, Vector.empty) :+ (tps, cpuMs, ops)
    println(f"run $r $m%-5s: $tps%.1f tok/s (${1000 / tps}%.2f ms a token, CPU $cpuMs%.2f ms), $ops%.0f arrays a token")
  def median(v: Seq[Double]) = v.sorted.apply(v.length / 2)
  println("medians (best) of tok/s and main-thread CPU ms a token, arrays a token:")
  for (m, v) <- got do
    val (tps, cpu) = (v.map(_._1), v.map(_._2))
    println(f"  $m%-5s ${median(tps)}%.1f (${tps.max}%.1f)  ${median(cpu)}%.2f (${cpu.min}%.2f)  ${v.head._3}%.0f")
  set(modes.last)
  // A STEP'S THREE PARTS, by hand (greedy, one token a step, waited for): the graph built (lazy: our code and MLX's
  // nodes), its kernels encoded and started (evalAsync returns), the wait for the GPU and the token back
  locally {
    given Scope = new Scope
    val st = model.newState()
    var y = Mlx.astype(Mlx.argmax(model.logits(Mlx.ints(prompt, 1, prompt.length), st), -1), Dtype.Int32)
    var tok = y.toInts.last
    var (build, encode, waitNs, cpuBuild, cpuEncode) = (0L, 0L, 0L, 0L, 0L)
    val steps = 100
    for _ <- 1 to steps do
      val (t0, c0) = (System.nanoTime(), threads.getCurrentThreadCpuTime)
      val l = model.logits(Mlx.ints(Array(tok), 1, 1), st)
      val next = Mlx.astype(Mlx.argmax(l, -1), Dtype.Int32)
      val (t1, c1) = (System.nanoTime(), threads.getCurrentThreadCpuTime)
      next.evalAsync()
      val (t2, c2) = (System.nanoTime(), threads.getCurrentThreadCpuTime)
      tok = next.toInts.last
      val t3 = System.nanoTime()
      build += t1 - t0; encode += t2 - t1; waitNs += t3 - t2; cpuBuild += c1 - c0; cpuEncode += c2 - c1
    def ms(v: Long) = v / 1e6 / steps
    println(f"a step by hand: build ${ms(build)}%.2f ms (CPU ${ms(cpuBuild)}%.2f), encode ${ms(encode)}%.2f " +
      f"(CPU ${ms(cpuEncode)}%.2f), wait ${ms(waitNs)}%.2f")
    st.close()
  }
  Qwen4.profile = true
  Qwen4.spent.clear(); Qwen4.made.clear()
  val (tps, _) = run(50)
  Qwen4.profile = false
  val total = Qwen4.spent.values.sum.toDouble
  println(f"with a wait after each stage: $tps%.1f tok/s; stages, ms a token:")
  Qwen4.spent.toSeq.sortBy(-_._2).foreach((k, v) =>
    println(f"  $k%-12s ${v / 1e6 / 50}%.2f (${100 * v / total}%.0f%%), ${Qwen4.made.getOrElse(k, 0L) / 50.0}%.0f arrays"))
  model.close()
