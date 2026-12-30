package mlx.llm

import mlx.*
import mlx.Mlx.*

/**
 * WHAT A LAYER'S EXPERTS LOSE AT FEWER BITS, measured on a model that is serving: `cost` squeezes the layer, runs one
 * window and gives the layer back, ALL IN ONE CALL. On the one thread MLX runs on (a gateway's) nothing comes between,
 * so no request ever meets a squeezed layer; it waits for the call to end, a second or two. No second copy of the
 * model.
 *
 * The measure is the KL of the next token's distribution, the model as it is against it squeezed, over the window's
 * tokens from `from` on: exact over the reference's 64 likeliest tokens and "any other" as one more (so never below 0,
 * and never above the whole distribution's).
 */
final class Sensitivity(squeeze: (Int, Int, Boolean) => Unit, logits: (Array[Int], Int, Scope) => Arr):
  import Sensitivity.*

  /** the model's own distributions of a window: what the squeezed ones are held against */
  def reference(ids: Array[Int], from: Int): Reference =
    val s = new Scope
    try
      val lp = logProbs(ids, from, s)
      given Scope = s
      val (n, v) = (lp.dim(0), lp.dim(1))
      val k = math.min(top, v)
      val order = argsort(lp, 1)
      val best = contiguous(slice(order, Seq(0, v - k), Seq(n, v)))
      Reference(ids, from, k, best.toInts, contiguous(takeAlong(lp, best, 1)).toFloats, argmax(lp, 1).toInts)
    finally s.close()

  /** `layer`'s experts at `bits` on the reference's window; the layer is as it was when this returns or throws.
   * `bits` 0: the layer as it is — 0 but for rounding, what says that the model was given back.
   * `planes`: the high bits of the codes there are (`Planes`), not the weights quantized again */
  def cost(ref: Reference, layer: Int, bits: Int, planes: Boolean = false): Cost =
    val s = new Scope
    try
      if bits > 0 then squeeze(layer, bits, planes)
      given Scope = s
      val lp = logProbs(ref.ids, ref.from, s)
      val n = lp.dim(0)
      val there = contiguous(takeAlong(lp, ints(ref.best, n, ref.k), 1)).toFloats
      val said = reshape(takeAlong(lp, ints(ref.ids.drop(ref.from), n, 1), 1), n).toFloats
      val picks = argmax(lp, 1).toInts
      val agree = (0 until n).count(i => picks(i) == ref.picks(i))
      Cost(kl(ref.logp, there, ref.k), agree.toDouble / n, said.map(_.toDouble).sum / n, n)
    finally
      try s.close() finally if bits > 0 then squeeze(layer, 0, false)

  /** the log-probabilities of the tokens after each of `ids` from `from` - 1 on: [n - from, V] */
  private def logProbs(ids: Array[Int], from: Int, s: Scope): Arr =
    require(from >= 1 && from < ids.length, "an answer after a token")
    given Scope = s
    val l = astype(logits(ids, from, s), Dtype.Float32)
    subtract(l, logsumexp(l, 1, keepdims = true))

object Sensitivity:
  val top = 64

  /** a window, and for each place its `k` likeliest tokens with their log-probabilities, and the one picked (by argmax,
   * as the squeezed one's: of two equally likely a sort takes another) */
  final class Reference(val ids: Array[Int], val from: Int, val k: Int, val best: Array[Int], val logp: Array[Float],
    val picks: Array[Int])

  /** the mean KL of a place, the share of places whose likeliest token stayed, the window's mean log-probability */
  final case class Cost(kl: Double, agree: Double, logp: Double, places: Int)

  def of(model: Qwen4): Sensitivity =
    Sensitivity(model.squeezeExperts(_, _, _), (ids, from, s) => model.answerLogits(ids, from)(using s))

  /** the mean over the places of KL(p || q), `p` and `q` log-probabilities of the same `k` tokens a place, the rest of
   * each distribution one more outcome */
  private[llm] def kl(p: Array[Float], q: Array[Float], k: Int): Double =
    val n = p.length / k
    (0 until n).map { i =>
      var (sum, inP, inQ) = (0.0, 0.0, 0.0)
      for j <- i * k until (i + 1) * k do
        val at = math.exp(p(j))
        sum += at * (p(j) - q(j)); inP += at; inQ += math.exp(q(j))
      val (restP, restQ) = (1 - inP, math.max(1 - inQ, 1e-9))
      sum + (if restP > 1e-9 then restP * math.log(restP / restQ) else 0.0)
    }.sum / n
