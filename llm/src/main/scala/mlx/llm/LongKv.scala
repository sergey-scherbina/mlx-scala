package mlx.llm

import mlx.*
import mlx.Mlx.*

/** THE KV CACHE OF A SPARSE ATTENTION over a long context (Qwen4): a step reads a few thousand positions of all, so it
 * must not pay for all. The keys and values lie in a HISTORY, a buffer with room to spare, and a short TAIL: a decode
 * step makes the tail anew (at most `tailMost` positions), and picks its positions from both; the tail joins the
 * history when it is full, and with each of a prompt's chunks (their many picks then read one array).
 *
 * WRITTEN IN PLACE: what joins the history is written past what it holds, its old handle let go before the write is
 * computed, so MLX writes into the same memory; when somebody else holds the array (a step on the GPU, a dense
 * snapshot) MLX copies it, and they keep theirs. Joined into a new array at each chunk, as until 2027-01-02, 512 tokens
 * at 100k deep cost 8 ms an array, twenty arrays; written in place 0.4 (`inPlaceBench`). `KvCache` joins its blocks
 * into one array each step: 200 MB a layer at 100k tokens, each token (`KvBench`). The snapshots are `KvCache.Snap`s,
 * the same in memory and in the files */
final class LongKv(kvHeads: Int, headDim: Int, snapBits: Int = 0) extends Model.Draft:
  private val scope = new Scope
  // the history [1, kvHeads, room, headDim], its first `used` positions held, the rest anything; null when none
  private var history: (Arr, Arr) | Null = null
  private var used = 0
  // the tail [1, kvHeads, positions, headDim], null when it holds none
  private var tail: (Arr, Arr) | Null = null
  private def held(p: (Arr, Arr) | Null): Int = if p == null then 0 else p._1.dim(2)

  def offset: Int = used + held(tail)
  /** back to `at` (a checkpoint, a draft's guesses): the positions past it dropped */
  def offset_=(at: Int): Unit =
    val h = used
    if at < offset then
      if at <= h then
        putTail(null)
        used = at   // what lies past it is written over
      else // computed with the next step, as `add`'s: a round of drafts comes here
        val t = tail.nn
        given Scope = scope
        def one(a: Arr) = slice(a, Seq(0, 0, 0, 0), Seq(1, kvHeads, at - h, headDim))
        putTail((one(t._1), one(t._2)))

  /** the positions the history holds, without the room past them */
  private def past(using Scope): (Arr, Arr) | Null =
    def one(a: Arr) = if a.dim(2) == used then a else slice(a, Seq(0, 0, 0, 0), Seq(1, kvHeads, used, headDim))
    if used == 0 then null else (one(history.nn._1), one(history.nn._2))
  private def drop(p: (Arr, Arr) | Null): Unit = if p != null then { scope.release(p._1); scope.release(p._2) }
  private def putHistory(p: (Arr, Arr) | Null, n: Int): Unit = { val old = history; history = p; used = n; drop(old) }
  private def putTail(p: (Arr, Arr) | Null): Unit = { val old = tail; tail = p; drop(old) }

  /** `k`, `v` [1, kvHeads, n, headDim] after the positions held */
  def add(k: Arr, v: Arr)(using Scope): Unit =
    val n = k.dim(2)
    val whole = n > LongKv.few || held(tail) + n > LongKv.tailMost
    def joined(of: ((Arr, Arr)) => Arr, x: Arr) =
      if tail == null then contiguous(x) else concatenate(Seq(of(tail.nn), x), 2)
    // a prompt's chunk is computed here; a decode step's with the step that reads it: started by itself, two arrays
    // a layer, it cost the GPU a command buffer each
    def done(a: Arr) = (if n > LongKv.few then a.eval() else a).moveTo(scope)
    if !whole then putTail((done(joined(_._1, k)), done(joined(_._2, v))))
    else
      val (freshK, freshV) = (joined(_._1, k), joined(_._2, v))
      val until = used + freshK.dim(2)
      def write(of: ((Arr, Arr)) => Arr, fresh: Arr): Arr =
        val a = of(history.nn)
        val b = sliceUpdate(a, fresh, Seq(0, 0, used, 0), Seq(1, kvHeads, until, headDim))
        scope.release(a)   // before it is computed: the write is then in its memory
        done(b)
      // made anew with room: none at first (most prompts are short), then as much as it holds, `LongKv.room` at most
      def grown(a: Arr | Null, fresh: Arr): Arr =
        val parts = if a == null then Seq(fresh)
          else Seq(a, fresh, zeros(Seq(1, kvHeads, math.min(until, LongKv.room), headDim), fresh.dtype))
        done(if parts.length == 1 then contiguous(fresh) else concatenate(parts, 2))
      if history != null && history.nn._1.dim(2) >= until then
        val a = write(_._1, freshK)
        val b = write(_._2, freshV)
        history = (a, b)
        used = until
      else
        val p = past
        putHistory((grown(if p == null then null else p._1, freshK), grown(if p == null then null else p._2, freshV)),
          until)
      putTail(null)

  /** the history whole, its room too, and the positions it holds: for a kernel that takes the two lengths apart. After
   * a prompt's chunk, which leaves no tail */
  def buffers: (Arr, Arr, Int) =
    require(tail == null && history != null, "a tail beside the history")
    (history.nn._1, history.nn._2, used)

  /** all the positions in one array each: a context the attention still reads whole */
  def all(using Scope): (Arr, Arr) =
    val ps = Seq(past, tail).filter(_ != null).map(_.nn)
    if ps.length == 1 then ps.head else (concatenate(ps.map(_._1), 2), concatenate(ps.map(_._2), 2))

  /** the positions `at` [m] alone: keys and values [1, kvHeads, m, headDim] */
  def pick(at: Arr)(using Scope): (Arr, Arr) =
    if tail == null then (take(history.nn._1, at, 2), take(history.nn._2, at, 2))
    else if used == 0 then (take(tail.nn._1, at, 2), take(tail.nn._2, at, 2))
    else
      val h = used
      val late = greater(at, int(h - 1))
      val inHistory = where(late, int(0), at)
      val inTail = where(late, subtract(at, int(h)), int(0))
      val which = reshape(late, 1, 1, at.dim(0), 1)
      def one(a: Arr, b: Arr) = where(which, take(b, inTail, 2), take(a, inHistory, 2))
      (one(history.nn._1, tail.nn._1), one(history.nn._2, tail.nn._2))

  /** the cache as it is: with `snapBits` a quantized copy (about half the bytes), without it a dense one */
  def snapshot(): KvCache.Snap =
    val sc = new Scope
    if offset == 0 then KvCache.Snap(sc, null, null, 0, kvHeads, headDim)
    else Scope(sc) {
      val ps = Seq(past, tail).filter(_ != null).map(_.nn)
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
    }, snap.offset)

  /** what it holds, none of it a snapshot's too (on the MLX thread) */
  def bytes: Model.Bytes =
    Model.Bytes(Seq(history, tail).filter(_ != null).map(p => p.nn._1.nbytes + p.nn._2.nbytes).sum, 0L, 0L)
  def close(): Unit = scope.close()

object LongKv:
  /** the tail's most positions: what a step copies at most, and how often the history is made anew */
  val tailMost = 1024
  /** the most positions of room a history is made with (Qwen4: 20 KB each): how often it is copied after all */
  val room = 8192
  /** a pass of more positions than this is a prompt's: joined to the history at once. Over what guessing makes: the
   * last token and `Session.lookupMax` guesses are 9, and with 8 here every such pass copied the whole context (1.4 GB
   * at 70k tokens of Qwen4), again when a guess was wrong */
  val few = 16
