package mlx.llm

import mlx.*
import mlx.Mlx.*

/**
 * A TEXT TAUGHT TO QWEN4 AS CHANGES OF ITS N-GRAM TABLE'S ROWS (its per-layer embedding, PLE: a row for a token with
 * the one or two before it). The weights stay as they are: only the rows a text's tokens read change, so the model
 * predicts the text better. The changes are a file of their own (row numbers and changes, `save`), put on the model
 * and taken off as an adapter is (`Qwen4.pleChanges`).
 *
 * Row-wise Adagrad, as sparse embeddings are trained: one sum of squares a row, so a row read often moves less each
 * time and a row read once still moves. A step (`step`) runs on the MLX thread; between steps the model is its own
 * (the changes are in force only during a step).
 */
final class PleRows(model: Qwen4, lr: Float, decay: Float = 0f, answerOnly: Boolean = false):
  private val (layers, width) = model.pleLayersWidth
  private val change: Map[Int, java.util.HashMap[Long, Array[Float]]] =
    layers.map(i => i -> java.util.HashMap[Long, Array[Float]]()).toMap
  private val squares: Map[Int, java.util.HashMap[Long, java.lang.Float]] =
    layers.map(i => i -> java.util.HashMap[Long, java.lang.Float]()).toMap

  /** the rows changed so far, all layers */
  def rows: Int = change.values.map(_.size).sum

  /** the changes as the model takes them */
  def changes: Map[Int, java.util.Map[Long, Array[Float]]] = change.map((i, m) => i -> (m: java.util.Map[Long, Array[Float]]))

  private def during[A](f: => A): A =
    val before = model.pleChanges
    model.pleChanges = changes
    try f finally model.pleChanges = before

  /** one step on `ids` (the loss on the tokens from `from` on): the loss before the step */
  def step(ids: Array[Int], from: Int): Float = during {
    val (loss, grads) = model.pleGradient(ids, from)
    // ANSWER ONLY (`answerOnly`): the rows the prompt alone reads stay as the table has them — an instruction and a
    // template the same in every window moved most and bent the start of every answer ("The: the", 2026-12-30)
    val own = if answerOnly then Some(model.pleRowsFrom(ids, from)) else None
    for (layer, (rows, g)) <- grads do
      val ch = change(layer)
      val sq = squares(layer)
      for k <- rows.indices if own.forall(_(layer).contains(rows(k))) do
        val r = rows(k)
        var s = 0.0
        var j = 0
        while j < width do { val x = g(k * width + j); s += x * x; j += 1 }
        val acc = Option(sq.get(r)).fold(0f)(_.floatValue) + (s / width).toFloat
        sq.put(r, acc)
        val c = Option(ch.get(r)).getOrElse { val a = new Array[Float](width); ch.put(r, a); a }
        // DECAY (L2 on the change, `decay`): a row the text reads again is pulled back toward the table as it was,
        // so what stays is what many windows agree on, not what one window wants
        if decay > 0f then
          j = 0
          while j < width do { g(k * width + j) += decay * c(j); j += 1 }
        val by = (lr / math.sqrt(acc + 1e-12)).toFloat
        j = 0
        while j < width do { c(j) -= by * g(k * width + j); j += 1 }
    loss
  }

  /** the changes now, copied: to come back to (`restore`) — the best of a training kept, not its last */
  def snapshot(): Map[Int, java.util.HashMap[Long, Array[Float]]] =
    change.map { (i, m) =>
      val c = java.util.HashMap[Long, Array[Float]](m.size * 2)
      m.forEach((r, v) => c.put(r, v.clone()))
      i -> c
    }

  /** the changes as `snapshot` had them */
  def restore(s: Map[Int, java.util.HashMap[Long, Array[Float]]]): Unit =
    for (i, m) <- change do
      m.clear()
      s.get(i).foreach(c => c.forEach((r, v) => m.put(r, v.clone())))

  /** the loss of `ids` from `from` on with the changes so far (no step) */
  def loss(ids: Array[Int], from: Int): Float = during(model.pleLoss(ids, from))

  /** the gradient's direction checked against the loss itself: (the slope the gradient says, the slope measured by
   * moving the rows ±`eps` along it), on `ids`. They agree when the gradient is right */
  def check(ids: Array[Int], from: Int, eps: Float): (Double, Double) = during {
    val (_, grads) = model.pleGradient(ids, from)
    val norm = math.sqrt(grads.values.map(_._2.map(x => x.toDouble * x).sum).sum)
    def moved(sign: Int): Float =
      val shifted = layers.map { i =>
        val m = java.util.HashMap[Long, Array[Float]](change(i))
        grads.get(i).foreach { (rows, g) =>
          for k <- rows.indices do
            val base = Option(m.get(rows(k))).getOrElse(new Array[Float](width))
            m.put(rows(k), Array.tabulate(width)(j => base(j) + sign * eps * (g(k * width + j) / norm).toFloat))
        }
        i -> (m: java.util.Map[Long, Array[Float]])
      }.toMap
      val before = model.pleChanges
      model.pleChanges = shifted
      try model.pleLoss(ids, from) finally model.pleChanges = before
    (norm, (moved(1) - moved(-1)) / (2.0 * eps))
  }

  /** the changes written: per PLE layer `ple.<layer>.rows` (int32 [m]) and `ple.<layer>.change` (float32 [m, width]) */
  def save(path: String, metadata: Map[String, String] = Map.empty): Unit =
    val s = new Scope
    try
      val arrays = change.toSeq.sortBy(_._1).flatMap { (i, m) =>
        val rows = m.keySet.toArray.map(_.asInstanceOf[Long]).sorted
        val values = new Array[Float](rows.length * width)
        for (r, k) <- rows.zipWithIndex do System.arraycopy(m.get(r), 0, values, k * width, width)
        Seq(s"ple.$i.rows" -> ints(rows.map(_.toInt), rows.length)(using s),
          s"ple.$i.change" -> floats(values, rows.length, width)(using s))
      }
      saveSafetensors(path, arrays, metadata + ("kind" -> "ple-rows"))
    finally s.close()

object PleRows:
  /** a file of `save`: does it hold rows' changes (not a LoRA)? */
  def isRows(path: String): Boolean =
    val s = new Scope
    try loadSafetensors(path)(using s).keys.exists(_.startsWith("ple.")) finally s.close()

  /** the changes of a file of `save`, as `Qwen4.pleChanges` takes them */
  def load(path: String): Map[Int, java.util.Map[Long, Array[Float]]] =
    val s = new Scope
    try
      val t = loadSafetensors(path)(using s)
      t.keys.filter(k => k.startsWith("ple.") && k.endsWith(".rows")).map { k =>
        val i = k.stripPrefix("ple.").stripSuffix(".rows").toInt
        val rows = t(k).toInts
        val change = t(s"ple.$i.change")
        val width = change.dim(1)
        val values = change.toFloats
        val m = java.util.HashMap[Long, Array[Float]]()
        for (r, k) <- rows.zipWithIndex do m.put(r.toLong, java.util.Arrays.copyOfRange(values, k * width, (k + 1) * width))
        i -> (m: java.util.Map[Long, Array[Float]])
      }.toMap
    finally s.close()
