package mlx.llm

import mlx.*
import mlx.Mlx.*

/** A LONG PROMPT READ by a model in chunks: its time, the process's peak of memory over the model, and the greedy tokens
 * after it (a process a way: MLX_SCALA_SCORES_MB=-1 is MLX's own choice of the attention) */
@main def longPromptPeak(name: String, tokens: Int, chunk: Int): Unit =
  val dir = Models.snapshot(name).get
  val model = Model.load(dir, mapped = true)
  val tok = Chat.load(dir).tokenizer
  val text = (1 to tokens).iterator.map(i => s"Order $i: ${Seq("Kyiv", "Lviv", "Odesa")(i % 3)}, amount ${i * 7 % 101}.\n")
  val ids = tok.encode(text.take(tokens / 8).mkString).take(tokens)
  val before = activeMemory
  val st = model.newState()
  val t = System.nanoTime
  var last = 0
  for at <- ids.indices by chunk do
    val part = ids.slice(at, at + chunk)
    given s: Scope = new Scope
    last = argmax(model.logits(ints(part, 1, part.length), st))
    s.close()
  val read = (System.nanoTime - t) / 1e9
  val out = (1 to 24).map { _ =>
    given s: Scope = new Scope
    val was = last
    last = argmax(model.logits(ints(Array(last), 1, 1), st))
    s.close()
    was
  }
  println(f"$name, ${ids.length} tokens by $chunk: read in $read%.1f s, peak over the model " +
    f"${(peakMemory - before) / 1e6}%.0f MB; then ${tok.decode(out.toArray).replace("\n", "|")}")

private def argmax(logits: Arr)(using Scope): Int =
  astype(logits, Dtype.Float32).toFloats.takeRight(logits.dim(-1)).zipWithIndex.maxBy(_._1)._2
