package mlx.llm

import mlx.*
import mlx.Mlx.*

/** THE KV CACHE OF A SPARSE ATTENTION over a long context (Qwen4): a step reads a few thousand positions of all, so it
 * must not pay for all. The keys and values lie in a HISTORY, never written once made, and a short TAIL: a decode step
 * makes the tail anew (at most `tailMost` positions), and picks its positions from both; the tail joins the history
 * when it is full, and with each of a prompt's chunks (their many picks then read one array).
 *
 * `KvCache` joins its blocks into one array each step: 200 MB a layer at 100k tokens, each token (`KvBench`). One array
 * written in place does not help: MLX writes in place only when no step on the GPU still holds the array, and a decode
 * begins a step while the one before it runs. The snapshots are `KvCache.Snap`s, the same in memory and in the files */
final class LongKv(kvHeads: Int, headDim: Int, snapBits: Int = 0) extends Model.Draft:
  private val scope = new Scope
  // the arrays [1, kvHeads, positions, headDim], null when they hold none
  private var history: (Arr, Arr) | Null = null
  private var tail: (Arr, Arr) | Null = null
  private def held(p: (Arr, Arr) | Null): Int = if p == null then 0 else p._1.dim(2)

  def offset: Int = held(history) + held(tail)
  /** back to `at` (a checkpoint, a draft's guesses): the positions past it dropped */
  def offset_=(at: Int): Unit =
    val h = held(history)
    if at < offset then
      if at <= h then
        putTail(null)
        if at < h then putHistory(cut(history.nn, at))
      else // computed with the next step, as `add`'s: a round of drafts comes here
        val t = tail.nn
        given Scope = scope
        def one(a: Arr) = slice(a, Seq(0, 0, 0, 0), Seq(1, kvHeads, at - h, headDim))
        putTail((one(t._1), one(t._2)))

  private def cut(p: (Arr, Arr), n: Int): (Arr, Arr) | Null =
    def one(a: Arr) = Scope(scope)(contiguous(slice(a, Seq(0, 0, 0, 0), Seq(1, kvHeads, n, headDim))).eval())
    if n == 0 then null else (one(p._1), one(p._2))
  private def drop(p: (Arr, Arr) | Null): Unit = if p != null then { scope.release(p._1); scope.release(p._2) }
  private def putHistory(p: (Arr, Arr) | Null): Unit = { val old = history; history = p; drop(old) }
  private def putTail(p: (Arr, Arr) | Null): Unit = { val old = tail; tail = p; drop(old) }

  /** `k`, `v` [1, kvHeads, n, headDim] after the positions held */
  def add(k: Arr, v: Arr)(using Scope): Unit =
    val n = k.dim(2)
    val whole = n > LongKv.few || held(tail) + n > LongKv.tailMost
    val before = (if whole then Seq(history, tail) else Seq(tail)).filter(_ != null).map(_.nn)
    def joined(of: ((Arr, Arr)) => Arr, x: Arr) =
      val a = if before.isEmpty then contiguous(x) else concatenate(before.map(of) :+ x, 2)
      // a prompt's chunk is computed here; a decode step's with the step that reads it: started by itself, two arrays
      // a layer, it cost the GPU a command buffer each
      (if n > LongKv.few then a.eval() else a).moveTo(scope)
    val p = (joined(_._1, k), joined(_._2, v))
    if whole then { putHistory(p); putTail(null) } else putTail(p)

  /** all the positions in one array each: a context the attention still reads whole */
  def all(using Scope): (Arr, Arr) =
    val ps = Seq(history, tail).filter(_ != null).map(_.nn)
    if ps.length == 1 then ps.head else (concatenate(ps.map(_._1), 2), concatenate(ps.map(_._2), 2))

  /** the positions `at` [m] alone: keys and values [1, kvHeads, m, headDim] */
  def pick(at: Arr)(using Scope): (Arr, Arr) =
    if tail == null then (take(history.nn._1, at, 2), take(history.nn._2, at, 2))
    else if history == null then (take(tail.nn._1, at, 2), take(tail.nn._2, at, 2))
    else
      val h = held(history)
      val late = greater(at, int(h - 1))
      val inHistory = where(late, int(0), at)
      val inTail = where(late, subtract(at, int(h)), int(0))
      val which = reshape(late, 1, 1, at.dim(0), 1)
      def one(a: Arr, b: Arr) = where(which, take(b, inTail, 2), take(a, inHistory, 2))
      (one(history.nn._1, tail.nn._1), one(history.nn._2, tail.nn._2))

  /** the cache as it is: with `snapBits` a quantized copy (about half the bytes), without it a dense one */
  def snapshot(): KvCache.Snap =
    val sc = new Scope
    val ps = Seq(history, tail).filter(_ != null).map(_.nn)
    if ps.isEmpty then KvCache.Snap(sc, null, null, 0, kvHeads, headDim)
    else Scope(sc) {
      def join(as: Seq[Arr]): Arr =
        (if as.length == 1 then contiguous(as.head) else concatenate(as, 2)).eval().moveTo(sc)
      if snapBits > 0 && headDim % KvCache.group == 0 then
        // a group of values sharing a scale lies within a position's row: the parts quantized are the whole quantized
        def q(as: Seq[Arr]): (Arr, Arr, Arr) =
          val qs = as.map(quantize(_, KvCache.group, snapBits))
          (join(qs.map(_._1)), join(qs.map(_._2)), join(qs.map(_._3)))
        val quant = KvCache.Quant(q(ps.map(_._1)), q(ps.map(_._2)), snapBits)
        KvCache.Snap(sc, null, null, offset, kvHeads, headDim, quant)
      else KvCache.Snap(sc, join(ps.map(_._1)), join(ps.map(_._2)), offset, kvHeads, headDim)
    }

  /** the cache a snapshot was */
  def restore(snap: KvCache.Snap): Unit =
    putTail(null)
    putHistory(if snap.offset == 0 then null else Scope(scope) {
      val (k, v) =
        if snap.quant != null then
          val q = snap.quant.nn
          (dequantize(q.k._1, q.k._2, q.k._3, KvCache.group, q.bits), dequantize(q.v._1, q.v._2, q.v._3, KvCache.group,
            q.bits))
        else if snap.table != null then
          KvCache.gathered(snap.store.nn, snap.table.nn.toSeq, snap.offset, kvHeads, headDim)
        else (contiguous(snap.keys.nn), contiguous(snap.values.nn))
      (k.eval().moveTo(scope), v.eval().moveTo(scope))
    })

  /** what it holds, none of it a snapshot's too (on the MLX thread) */
  def bytes: Model.Bytes =
    Model.Bytes(Seq(history, tail).filter(_ != null).map(p => p.nn._1.nbytes + p.nn._2.nbytes).sum, 0L, 0L)
  def close(): Unit = scope.close()

object LongKv:
  /** the tail's most positions: what a step copies at most, and how often the history is made anew */
  val tailMost = 1024
  /** a pass of more positions than this is a prompt's: joined to the history at once. Over what guessing makes: the
   * last token and `Session.lookupMax` guesses are 9, and with 8 here every such pass copied the whole context (1.4 GB
   * at 70k tokens of Qwen4), again when a guess was wrong */
  val few = 16
