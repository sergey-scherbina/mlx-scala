package mlx.llm

import mlx.Mlx

/** A TRAINING STEP'S PEAK of memory and its time (a process a way: the peak is the process's): eight examples of
 * `tokens` tokens after a common beginning of `shared` — over their trie, as a padded batch, or one of them alone */
@main def trainPeak(name: String, way: String, tokens: Int, shared: Int): Unit =
  val model = Model.load(Models.snapshot(name).get, mapped = true).asInstanceOf[Qwen3]
  val rnd = new scala.util.Random(5)
  val head = Array.fill(shared)(rnd.nextInt(20000))
  val set = Vector.fill(8)((head ++ Array.fill(tokens - shared)(rnd.nextInt(20000)), tokens - 20))
  val lora = Lora(model, rank = 8, projs = Seq("q", "v"), lr = 1e-4f)
  val before = Mlx.activeMemory
  val runs = (1 to 5).map { _ =>
    val t = System.nanoTime
    val loss = way match
      case "tree" => lora.stepTree(set)
      case "batch" => lora.stepBatch(set)
      case _ => lora.step(set.head._1, set.head._2)
    (loss, (System.nanoTime - t) / 1e9)
  }
  println(f"$way $tokens/$shared: ${runs.tail.map(_._2).sorted.apply(1)}%.2f s a step, peak over the model " +
    f"${(Mlx.peakMemory - before) / 1e6}%.0f MB, losses ${runs.map(r => f"${r._1}%.3f").mkString(" ")}")
