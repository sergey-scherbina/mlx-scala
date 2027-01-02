package mlx.llm

import mlx.*
import mlx.Mlx.*

/** THE COPIES OF LINEAR LAYERS SIDE BY SIDE, one model's: projections of one input as one product (fewer kernels to
 * encode in a decode step). Qwen4's are 1.3 GB beside the weights they are made of, which stay mapped. A LONG READ
 * needs that room for its context (on a 36 GB Mac macOS drops the weights' pages at ~100k tokens, and they are read
 * from the disk again and again), so a prompt's pass at `deep` positions or more lets them all go; they are made again,
 * each at its next use, by a pass less deep once no deep one was seen for `quiet` nanoseconds. Away or held, a
 * decode step's
 * products are the same numbers, a prompt's chunk's but for the last bit of a few in ten thousand. Used on the MLX
 * thread alone */
private[llm] final class SideBySide(own: Scope, deep: () => Int, clock: () => Long = () => System.nanoTime,
    quiet: Long = 30_000_000_000L):
  private val made = scala.collection.mutable.ArrayBuffer.empty[Copy]
  private var away = false
  private var lastDeep = 0L

  /** whether the copies are let go now */
  def letGo: Boolean = away
  /** the bytes the copies hold now */
  def bytes: Long = made.iterator.map(_.bytes).sum

  /** before a pass of `n` positions fed to a state that holds `at` */
  def pass(n: Int, at: Int): Unit =
    val limit = deep()
    if limit > 0 && at >= limit && n >= SideBySide.chunk then
      lastDeep = clock()
      if !away then
        away = true
        made.foreach(_.drop())
        Mlx.clearCache()
    else if away && (limit <= 0 || (at < limit && clock() - lastDeep >= quiet)) then away = false

  /** the projections `parts`, whose tensors (weight, scales, biases) are `tensors`, all quantized alike */
  final class Copy(parts: Seq[QLinear], tensors: Seq[(Arr, Arr, Arr)], groupSize: Int, bits: Int):
    private var held: Option[(QLinear, Seq[Arr])] = None
    made += this
    private[SideBySide] def bytes: Long = held.fold(0L)(_._2.map(_.nbytes).sum)
    private[SideBySide] def drop(): Unit =
      held.foreach(_._2.foreach(own.release))
      held = None
    private def one: QLinear = held.fold {
      // in the model's own scope: a pass's would free them when it closes
      def cat(ts: Seq[Arr]) = concatenate(ts, 0)(using own).eval()
      val ts = Seq(cat(tensors.map(_._1)), cat(tensors.map(_._2)), cat(tensors.map(_._3)))
      val q = QLinear(ts(0), ts(1), ts(2), groupSize, bits)
      held = Some((q, ts))
      q
    }(_._1)
    /** the outputs of x [.., n, H] side by side */
    def apply(x: Arr)(using Scope): Arr = if away then concatenate(parts.map(_(x)), -1) else one(x)

private[llm] object SideBySide:
  /** a pass of so many positions is a prompt's chunk, not a decode's step */
  val chunk = 64
