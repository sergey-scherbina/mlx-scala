package mlx.llm

import mlx.*

/**
 * A QWEN4 BATCH'S ROUND, MEASURED on the first `layers` layers of the real weights (as `decodeStep`): `stepMany` over
 * B sequences with the linear layers' own parts by MLX's operations and by the joined kernels (`Qwen4.fusedRows`), by
 * turns; then the logits of both against each row fed alone. `rowsStep [layers] [steps] [turns]`
 */
@main def rowsStep(args: String*): Unit =
  def arg(i: Int, d: Int) = args.lift(i).flatMap(_.toIntOption).getOrElse(d)
  val (layers, steps, turns) = (arg(0, 8), arg(1, 40), arg(2, 7))
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val model = Qwen4Load(dir, layers = layers)
  println(f"$layers layers, MLX active ${Mlx.activeMemory / 1e9}%.1f GB")
  val chat = Chat.load(dir)
  val prompts = Seq("a lighthouse keeper", "the history of bread", "how rivers shape valleys", "a game of chess")
    .map(t => chat.ask(s"Write a text about $t.", Map("enable_thinking" -> false)))
  /** B states after their prompts, then `k` rounds of the same tokens fed: ms a round, and the last round's logits */
  def rounds(b: Int, k: Int, together: Boolean): (Double, Array[Float]) =
    val s = new Scope
    given Scope = s
    val sts = (0 until b).map { r =>
      val st = model.newState()
      model.logits(Mlx.ints(prompts(r), 1, prompts(r).length), st).eval()
      st
    }
    def ids(i: Int) = (0 until b).map(r => prompts(r)(i % prompts(r).length)).toArray
    var out: Arr | Null = null
    val t = System.nanoTime()
    for i <- 0 until k do
      val last = out
      out = Scope(s)(
        if together then model.stepMany(Mlx.ints(ids(i), 1, b), sts)
        else Mlx.concatenate(ids(i).toSeq.zip(sts)
          .map((t, st) => model.logits(Mlx.ints(Array(t), 1, 1), st)), 1)).eval()
      if last != null then s.release(last.nn)
    val ms = (System.nanoTime() - t) / 1e6 / k
    val logits = Mlx.astype(out.nn, Dtype.Float32).toFloats
    sts.foreach(_.close())
    s.close()
    (ms, logits)
  def apart(a: Array[Float], b: Array[Float]): Double =
    val d = a.indices.map(i => math.pow(a(i) - b(i), 2)).sum
    100 * math.sqrt(d / a.map(x => x.toDouble * x).sum)
  for b <- Seq(2, 4) do
    val alone = rounds(b, 12, together = false)._2
    for on <- Seq(false, true) do
      Qwen4.fusedRows = on
      val off = apart(alone, rounds(b, 12, together = true)._2)
      println(f"$b rows, joined $on: the logits are $off%.2f%% from each alone")
    val ms = for turn <- 0 until turns yield
      val order = if turn % 2 == 0 then Seq(false, true) else Seq(true, false)
      order.map { on => Qwen4.fusedRows = on; on -> rounds(b, steps, together = true)._1 }.toMap
    def median(on: Boolean) = ms.map(_(on)).sorted.apply(turns / 2)
    println(f"$b rows: ${median(false)}%.2f -> ${median(true)}%.2f ms a round")
  model.close()
