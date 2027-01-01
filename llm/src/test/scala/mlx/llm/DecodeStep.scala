package mlx.llm

import mlx.*

/**
 * A QWEN4 DECODE STEP, MEASURED on the real weights without a second whole model: the first `layers` layers alone
 * (`Qwen4Load(layers = n)`: mapped from the same files as the gateway's, a fifth of the memory for 8). Tokens a second
 * alone (no drafts, no guesses: the plain step), arrays made a token (`Scope.made`: every op's result), then the
 * stages with a wait after each (`Qwen4.profile`). `decodeStep [layers] [tokens] [runs]`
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
  // THE SWITCH (`ab`): Qwen4.fusedLow off and on, the same greedy tokens, then runs alternated
  val ab = args.contains("ab")
  val modes = if ab then Seq(false, true) else Seq(Qwen4.fusedLow)
  // `end`: the switch is Qwen4.endAhead instead (fusedLow on in both)
  val end = args.contains("end")
  def set(m: Boolean): Unit = if end then Qwen4.endAhead = m else Qwen4.fusedLow = m
  // the logits after the prompt and after each of 16 tokens fed one by one, in a mode: [17, V] as floats
  def logits(m: Boolean, hyper: Boolean = true): Array[Float] =
    Qwen4.fusedLow = m
    Qwen4.fusedHyper = hyper
    given Scope = new Scope
    val st = model.newState()
    val rows = Seq(model.logits(Mlx.ints(prompt, 1, prompt.length), st)) ++
      prompt.take(16).map(t => model.logits(Mlx.ints(Array(t), 1, 1), st))
    val out = rows.flatMap(r => Mlx.astype(r, Dtype.Float32).toFloats).toArray
    st.close(); out
  def apart(name: String, a: Array[Float], b: Array[Float]): Unit =
    val rms = math.sqrt(a.indices.map(i => math.pow(a(i) - b(i), 2)).sum / a.length)
    val scale = math.sqrt(a.map(x => x.toDouble * x).sum / a.length)
    val worst = a.indices.map(i => math.abs(a(i) - b(i))).max
    println(f"logits $name, 17 steps: rms diff $rms%.4f of $scale%.3f (${100 * rms / scale}%.2f%%), worst $worst%.3f")
  if ab then
    val plain = logits(false, hyper = false)
    val before = logits(false)
    apart("ops vs the kernels before", plain, before)
    apart("the kernels before vs now", before, logits(true))
    apart("ops vs now", plain, logits(true))
    Qwen4.fusedHyper = true
    val texts = modes.map { m => Qwen4.fusedLow = m; text(60) }
    val same = texts(0).zip(texts(1)).takeWhile(_ == _).length
    println(s"greedy, 60 tokens: the same for $same; off: ${chat.tokenizer.decode(texts(0)).take(160)}")
    println(s"  on: ${chat.tokenizer.decode(texts(1)).take(160)}")
  run(20): Unit // warm
  for r <- 1 to runs; m <- modes do
    set(m)
    val (tps, ops) = run(tokens)
    println(f"run $r ${if m then "on " else "off"}: $tps%.1f tok/s (${1000 / tps}%.2f ms a token, CPU $cpuMs%.2f ms), " +
      f"$ops%.0f arrays a token")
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
