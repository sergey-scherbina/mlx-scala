package mlx.llm

import okay.effects.json.Json

import java.nio.file.{Files, Path}
import mlx.*
import mlx.Mlx.*

/** Qwen3's shape, from its config.json. `layerMap`: A LOOPED MODEL (okay-desk SPRINT; Inkling 2's middle layers run
 * three times): the weights each of the `layers` applications uses, by their index in the file (`okay_layer_map`
 * in config.json) — one layer's weights applied more than once; each application keeps its own cache and its
 * own LoRA. Empty: application i uses layer i */
final case class Qwen3Config(
    hidden: Int, layers: Int, heads: Int, kvHeads: Int, headDim: Int, ropeTheta: Float, eps: Float,
    groupSize: Int, bits: Int, eos: Int, layerMap: Vector[Int] = Vector.empty):
  def weightsOf(application: Int): Int = if layerMap.isEmpty then application else layerMap(application)

object Qwen3Config:
  def apply(json: Json): Qwen3Config =
    require(json("model_type").string == "qwen3", s"a qwen3 model expected: ${json("model_type")}")
    val q = json("quantization")
    Qwen3Config(json("hidden_size").int, json("num_hidden_layers").int, json("num_attention_heads").int,
      json("num_key_value_heads").int, json("head_dim").int, json("rope_theta").double.toFloat,
      json("rms_norm_eps").double.toFloat, q("group_size").int, q("bits").int, json("eos_token_id").int,
      json.field("okay_layer_map").fold(Vector.empty[Int])(_.list.map(_.int)))

/** a linear layer with quantized weights: x · wᵀ */
final class QLinear(w: Arr, scales: Arr, biases: Arr, groupSize: Int, bits: Int):
  // DENSE (`densify`): the weights unpacked once [out, in] — on the CPU, MLX has no fast kernel for quantized
  // products (Qwen3-Embedding-0.6B: minutes a text), a plain matmul is BLAS's
  private var dense: Arr | Null = null
  def apply(x: Arr)(using Scope): Arr =
    if dense == null then quantizedMatmul(x, w, scales, biases, transpose = true, groupSize, bits)
    else matmul(astype(x, dense.nn.dtype), transpose(dense.nn, 1, 0))
  /** its input and output widths (the weights packed `32 / bits` to a 32-bit word) */
  def inDim: Int = w.dim(1) * (32 / bits)
  def outDim: Int = w.dim(0)
  /** rows of the weights, dequantized: an embedding's lookup */
  def rows(ids: Arr)(using Scope): Arr =
    if dense != null then take(dense.nn, ids, 0)
    else dequantize(take(w, ids, 0), take(scales, ids, 0), take(biases, ids, 0), groupSize, bits)
  /** the weights unpacked to `dtype`, kept in `owner`: products by a plain matmul from now on */
  def densify(dtype: Dtype, owner: Scope): Unit =
    if dense == null then
      dense = Scope(owner)(astype(dequantize(w, scales, biases, groupSize, bits), dtype).eval())

/** A LAYER'S KV CACHE: the keys and values of the positions so far in blocks of `KvCache.block` positions, a block
 * table naming them in order. A position is written into the tail block alone, so a write copies a block, not the
 * whole cache; attention reads the positions so far gathered through the table, only as deep as asked. A snapshot
 * shares the blocks (refcounted): a sealed block is immutable, the tail block copy-on-write. NOT in place: MLX's
 * SliceUpdate copies the source into a new buffer before writing the slice (its Metal eval does `copy_gpu(in, out)`;
 * it never donates `in` even when `in.is_donatable`), so a block's write copies that block. Removing even that needs
 * the donation patch, or a paged attention kernel */
final class KvCache(kvHeads: Int, headDim: Int, snapBits: Int = 0) extends Model.Draft:
  private var store = new KvCache.Blocks
  private val table = scala.collection.mutable.ArrayBuffer.empty[Int]
  private var off = 0

  def offset: Int = off
  /** back to `at` (a checkpoint, a draft's guesses): the blocks past it dropped; a position inside a block is
   * overwritten by the next write, and a read stops at `offset` */
  def offset_=(at: Int): Unit =
    if at < off then
      val keep = (math.max(0, at) + KvCache.block - 1) / KvCache.block
      while table.length > keep do store.release(table.remove(table.length - 1))
    off = at

  def update(k: Arr, v: Arr)(using s: Scope): (Arr, Arr) =
    val n = k.dim(2)
    write(k, v, n)
    off += n
    KvCache.gathered(store, table, off, kvHeads, headDim)

  /** `n` positions of `k`/`v` [1, kvHeads, n, headDim] written at `offset`: a block at a time, the tail block
   * copied first when a snapshot shares it */
  private def write(k: Arr, v: Arr, n: Int)(using s: Scope): Unit =
    var done = 0
    while done < n do
      val pos = off + done
      val b = pos / KvCache.block
      val within = pos % KvCache.block
      if b == table.length then table += store.allocate(kvHeads, headDim, k.dtype)
      else if store.refsOf(table(b)) > 1 then table(b) = store.copyOf(table(b))
      val take = math.min(KvCache.block - within, n - done)
      store.write(table(b), k, v, done, within, take)
      done += take

  private def releaseAll(): Unit =
    while table.nonEmpty do store.release(table.remove(table.length - 1))

  /** the cache as it is: the table's blocks kept (immutable: a later write copies the tail block, not this), or with
   * `snapBits` > 0 a quantized copy of the positions */
  def snapshot(): KvCache.Snap =
    val sc = new Scope
    if off == 0 then KvCache.Snap(sc, null, null, 0, kvHeads, headDim)
    else if snapBits > 0 && headDim % KvCache.group == 0 then
      // QUANTIZED (`snapBits`): the positions held, 8 bits and a scale and a bias a group — about half the bytes, in
      // memory and on disk; the live cache stays dense
      val tmp = new Scope
      given Scope = tmp
      // a block at a time (a group is within a head's row, so a block's quantization is the whole's): no dense copy
      def q(get: Int => Arr): (Arr, Arr, Arr) =
        val parts = table.indices.map { i =>
          val n = math.min(KvCache.block, off - i * KvCache.block)
          val a = if n == KvCache.block then get(table(i))
            else slice(get(table(i)), Seq(0, 0, 0, 0), Seq(1, kvHeads, n, headDim))
          val (w, s, b) = quantize(a, KvCache.group, snapBits)
          (w.eval().moveTo(sc), s.eval().moveTo(sc), b.eval().moveTo(sc))
        }
        (concatenate(parts.map(_._1), 2).eval().moveTo(sc), concatenate(parts.map(_._2), 2).eval().moveTo(sc),
          concatenate(parts.map(_._3), 2).eval().moveTo(sc))
      val quant = KvCache.Quant(q(store.k), q(store.v), snapBits)
      tmp.close()
      KvCache.Snap(sc, null, null, off, kvHeads, headDim, quant)
    else
      val ids = table.take((off + KvCache.block - 1) / KvCache.block).toArray
      ids.foreach(store.retain)
      KvCache.Snap(sc, null, null, off, kvHeads, headDim, null, store, ids)

  /** the cache a snapshot was: its blocks shared (kept), or a dense/quantized copy written into blocks */
  def restore(snap: KvCache.Snap): Unit =
    releaseAll()
    if snap.offset == 0 then off = 0
    else if snap.quant != null then
      // back to dense (bf16) a block at a time
      val q = snap.quant.nn
      val tmp = new Scope
      given Scope = tmp
      val dk = dequantize(q.k._1, q.k._2, q.k._3, KvCache.group, q.bits)
      val dv = dequantize(q.v._1, q.v._2, q.v._3, KvCache.group, q.bits)
      off = 0
      write(dk, dv, snap.offset)
      off = snap.offset
      tmp.close()
    else if snap.table != null then
      store = snap.store.nn
      snap.table.foreach { id => table += id; store.retain(id) }
      off = snap.offset
    else
      val tmp = new Scope
      given Scope = tmp
      off = 0
      write(snap.keys.nn, snap.values.nn, snap.offset)
      off = snap.offset
      tmp.close()

  /** its blocks' bytes, and those of them a snapshot shares too (on the MLX thread) */
  def bytes: Model.Bytes =
    if table.isEmpty then Model.Bytes(0L, 0L, 0L)
    else
      // every block of a cache is alike: one read of the arrays, then integers
      if blockBytes == 0L then blockBytes = store.k(table(0)).nbytes + store.v(table(0)).nbytes
      val shared = table.count(id => store.refsOf(id) > 1)
      Model.Bytes(table.length * blockBytes, shared * blockBytes, 0L)
  private var blockBytes = 0L
  def close(): Unit = releaseAll()

  /** for tests: the blocks of the table and how many holders each has */
  private[llm] def blocks: Vector[Int] = table.toVector
  private[llm] def refs: Vector[Int] = table.toVector.map(store.refsOf)

object KvCache:
  /** the positions a block holds: a write copies at most this many */
  val block = 256
  /** the quantization group: values of a head's row that share a scale */
  val group = 64
  /** keys and values quantized (weights, scales, biases each) */
  final class Quant(val k: (Arr, Arr, Arr), val v: (Arr, Arr, Arr), val bits: Int)

  /** THE BLOCKS of a cache and its snapshots: a key and a value array of `block` positions each, a reference count (a
   * cache and any number of snapshots may share one), and the ids freed to reuse. At zero references the arrays go */
  private[llm] final class Blocks:
    private val scope = new Scope
    private val ks = scala.collection.mutable.ArrayBuffer.empty[Arr | Null]
    private val vs = scala.collection.mutable.ArrayBuffer.empty[Arr | Null]
    private val counts = scala.collection.mutable.ArrayBuffer.empty[Int]
    private val free = scala.collection.mutable.ArrayBuffer.empty[Int]

    def k(id: Int): Arr = ks(id).nn
    def v(id: Int): Arr = vs(id).nn
    def refsOf(id: Int): Int = counts(id)
    /** whether `id` still holds a block (a freed id may be reused for another) */
    def alive(id: Int): Boolean = ks(id) != null
    def peek(id: Int): Arr | Null = ks(id)

    def allocate(kvHeads: Int, headDim: Int, dtype: Dtype): Int =
      val shape = Seq(1, kvHeads, block, headDim)
      val nk = zeros(shape, dtype)(using scope)
      val nv = zeros(shape, dtype)(using scope)
      if free.nonEmpty then
        val id = free.remove(free.length - 1)
        ks(id) = nk; vs(id) = nv; counts(id) = 1
        id
      else
        ks += nk; vs += nv; counts += 1
        counts.length - 1

    /** a block from arrays made elsewhere (a file's): moved into this store, one reference */
    def insert(k0: Arr, v0: Arr): Int =
      val nk = k0.moveTo(scope)
      val nv = v0.moveTo(scope)
      if free.nonEmpty then
        val id = free.remove(free.length - 1)
        ks(id) = nk; vs(id) = nv; counts(id) = 1
        id
      else
        ks += nk; vs += nv; counts += 1
        counts.length - 1

    def retain(id: Int): Unit = counts(id) += 1

    def release(id: Int): Unit =
      counts(id) -= 1
      if counts(id) == 0 then
        scope.release(ks(id).nn)
        scope.release(vs(id).nn)
        ks(id) = null
        vs(id) = null
        free += id

    /** a private copy of a shared block (copy-on-write): the old one loses a reference, the copy has one */
    def copyOf(id: Int): Int =
      val tmp = new Scope
      try
        val shape = k(id).shape
        val zk = zeros(shape, k(id).dtype)(using tmp)
        val zv = zeros(shape, k(id).dtype)(using tmp)
        val nk = sliceUpdate(zk, k(id), Seq(0, 0, 0, 0), shape)(using scope)
        val nv = sliceUpdate(zv, v(id), Seq(0, 0, 0, 0), shape)(using scope)
        counts(id) -= 1
        if free.nonEmpty then
          val nid = free.remove(free.length - 1)
          ks(nid) = nk; vs(nid) = nv; counts(nid) = 1
          nid
        else
          ks += nk; vs += nv; counts += 1
          counts.length - 1
      finally tmp.close()

    /** `n` positions of `k`/`v` from `from` written into block `id` at `within` */
    def write(id: Int, k: Arr, v: Arr, from: Int, within: Int, n: Int): Unit =
      val tmp = new Scope
      try
        val kUp = slice(k, Seq(0, 0, from, 0), Seq(1, k.dim(1), from + n, k.dim(3)))(using tmp)
        val vUp = slice(v, Seq(0, 0, from, 0), Seq(1, v.dim(1), from + n, v.dim(3)))(using tmp)
        val start = Seq(0, 0, within, 0)
        val stop = Seq(1, k.dim(1), within + n, k.dim(3))
        val nk = sliceUpdate(ks(id).nn, kUp, start, stop)(using scope)
        val nv = sliceUpdate(vs(id).nn, vUp, start, stop)(using scope)
        scope.release(ks(id).nn)
        scope.release(vs(id).nn)
        ks(id) = nk
        vs(id) = nv
      finally tmp.close()

  /** a block's positions as a whole block: a tail written cut is zero-padded (a block in memory is whole) */
  private[llm] def padded(a: Arr, n: Int)(using Scope): Arr =
    if n >= block then a
    else concatenate(Seq(a, zeros(Seq(1, a.dim(1), block - n, a.dim(3)), a.dtype)), 2)

  /** the snapshot as one table of KV blocks, when it is all KV and its layers agree: (offset, each block's layers
   * with the store, block and positions) */
  private[llm] def tableOf(snapshot: Model.Snapshot): Option[(Int, Vector[Vector[(Int, Blocks, Int, Int)]])] =
    val kvs = snapshot.kvBlocks.sortBy(_._1)
    val tables = kvs.map(_._2.table)
    if kvs.isEmpty || tables.exists(_ == null) then None
    else
      val offsets = kvs.map(_._2.offset).distinct
      val ts = tables.map(_.nn.toVector)
      if offsets.length != 1 || ts.head.isEmpty || ts.exists(_.length != ts.head.length) then None
      else
        val offset = offsets.head
        Some((offset, (0 until ts.head.length).toVector.map { j =>
          kvs.indices.toVector.map { li =>
            val (i, snap) = kvs(li)
            (i, snap.store, ts(li)(j), math.min(block, offset - j * block))
          }
        }))

  /** the positions `0..length` gathered through `table` into one array: the blocks in order, the tail cut to what is
   * held (the depth wanted, not every block allocated) */
  private[llm] def gathered(store: Blocks, table: scala.collection.Seq[Int], length: Int, kvHeads: Int, headDim: Int)
      (using s: Scope): (Arr, Arr) =
    if length == 0 then
      (zeros(Seq(1, kvHeads, 0, headDim), Dtype.BFloat16), zeros(Seq(1, kvHeads, 0, headDim), Dtype.BFloat16))
    else
      val full = length / block
      val rest = length % block
      def parts(get: Int => Arr): Seq[Arr] =
        val fulls = (0 until full).map(i => get(table(i)))
        if rest == 0 then fulls
        else fulls :+ slice(get(table(full)), Seq(0, 0, 0, 0), Seq(1, kvHeads, rest, headDim))
      def one(ps: Seq[Arr]): Arr = if ps.length == 1 then ps.head else concatenate(ps, 2)
      (one(parts(store.k)), one(parts(store.v)))

  /** a cache kept: its blocks (shared, refcounted) or a dense/quantized copy, and how far it holds */
  final class Snap(private[llm] val scope: Scope, private[llm] val keys: Arr | Null,
      private[llm] val values: Arr | Null, private[llm] val offset: Int, kvHeads: Int,
      headDim: Int, private[llm] val quant: Quant | Null = null, private[llm] val store: Blocks | Null = null,
      private[llm] val table: Array[Int] | Null = null):
    private var closed = false
    val bytes: Long =
      if quant == null then 2L * offset * kvHeads * headDim * 2
      else (2L * offset * kvHeads * headDim * (quant.nn.bits / 8.0 + 4.0 / group)).toLong
    /** the blocks it shares with its cache and other snapshots (none when it is a copy), and the bytes of one: a holder
     * of several snapshots (`PrefixCache`) counts a block once */
    private[llm] def blockIds: Array[Int] = if store != null && table != null then table.nn else Array.emptyIntArray
    private[llm] lazy val blockBytes: Long = // read on the MLX thread, once
      if blockIds.isEmpty then 0L else store.nn.k(blockIds(0)).nbytes + store.nn.v(blockIds(0)).nbytes
    def close(): Unit =
      if !closed then
        closed = true
        if store != null && table != null then table.foreach(store.nn.release)
        scope.close()
    /** the buffers cut to what they hold, named after layer `i` */
    def tensors(i: Int)(using Scope): Vector[(String, Arr)] =
      if quant != null then
        val q = quant.nn
        Vector(s"$i.kq" -> q.k._1, s"$i.ks" -> q.k._2, s"$i.kb" -> q.k._3,
          s"$i.vq" -> q.v._1, s"$i.vs" -> q.v._2, s"$i.vb" -> q.v._3)
      else if store != null && table != null then
        val (k, v) = gathered(store.nn, table.toSeq, offset, kvHeads, headDim)
        Vector(s"$i.k" -> k, s"$i.v" -> v)
      else if keys == null then Vector.empty
      else
        val stop = Seq(1, kvHeads, offset, headDim)
        Vector(s"$i.k" -> slice(keys.nn, Seq(0, 0, 0, 0), stop), s"$i.v" -> slice(values.nn, Seq(0, 0, 0, 0), stop))
    def meta(i: Int): Map[String, String] = Map(s"$i.offset" -> offset.toString) ++
      (if quant == null then Map.empty else Map(s"$i.kvbits" -> quant.nn.bits.toString))

  /** a snapshot of layer `i` from a file's tensors (they hold `offset` positions) */
  def snapOf(i: Int, t: Map[String, Arr], meta: Map[String, String], kvHeads: Int, headDim: Int): Snap =
    val offset = meta.get(s"$i.offset").map(_.toInt).getOrElse(0)
    meta.get(s"$i.kvbits").map(_.toInt) match
      case Some(bits) =>
        def part(c: String) = (t(s"$i.${c}q"), t(s"$i.${c}s"), t(s"$i.${c}b"))
        Snap(new Scope, null, null, offset, kvHeads, headDim, Quant(part("k"), part("v"), bits))
      case None => Snap(new Scope, t.get(s"$i.k").orNull, t.get(s"$i.v").orNull, offset, kvHeads, headDim)

/** QWEN3: a decoder of `layers` blocks — attention with GQA and q/k RMS norms, RoPE; a SwiGLU MLP — over quantized
 * weights; the embedding is the output layer too (tied) */
final class Qwen3 private (val config: Qwen3Config, weights: Map[String, Arr], own: Scope) extends Adaptable:
  import config.*
  override def resident: Seq[Arr] = Model.ownWeights(weights)
  private def w(name: String): Arr = weights.getOrElse(name, sys.error(s"no weight $name"))
  private def lin(prefix: String) =
    QLinear(w(s"$prefix.weight"), w(s"$prefix.scales"), w(s"$prefix.biases"), groupSize, bits)

  private final class Layer(i: Int):
    private val p = s"model.layers.$i"
    val inNorm: Arr = w(s"$p.input_layernorm.weight")
    val postNorm: Arr = w(s"$p.post_attention_layernorm.weight")
    val q: QLinear = lin(s"$p.self_attn.q_proj")
    val k: QLinear = lin(s"$p.self_attn.k_proj")
    val v: QLinear = lin(s"$p.self_attn.v_proj")
    val o: QLinear = lin(s"$p.self_attn.o_proj")
    val qNorm: Arr = w(s"$p.self_attn.q_norm.weight")
    val kNorm: Arr = w(s"$p.self_attn.k_norm.weight")
    val gate: QLinear = lin(s"$p.mlp.gate_proj")
    val up: QLinear = lin(s"$p.mlp.up_proj")
    val down: QLinear = lin(s"$p.mlp.down_proj")

  // (a looped model: the applications that share weights share these objects' arrays, `weightsOf`)
  private val blocks = Vector.tabulate(layers)(i => Layer(config.weightsOf(i)))
  /** after each layer, the residual stream [1, n, hidden] to a hook: read (a direction measured) or changed (steered);
   * none by default */
  var hook: Qwen3.Hook | Null = null
  /** LoRA adapters: `"<layer>.<proj>"` (proj q, k, v, o, gate, up, down) → (A [in, r], B [r, out]); a projection
   * with one gives `W x + scale · (x A) B`. Set by training (the adapters its inputs), or loaded */
  var lora: Map[String, (Arr, Arr)] = Map.empty
  var loraScale: Float = 1f
  private def adapted(i: Int, proj: String, base: QLinear, x: Arr)(using Scope): Arr =
    lora.get(s"$i.$proj") match
      case None => base(x)
      case Some((a, b)) =>
        val t = x.dtype
        add(base(x), multiply(matmul(matmul(x, astype(a, t)), astype(b, t)), astype(scalar(loraScale), t)))
  /** a projection's input and output widths: what an adapter on it is shaped by */
  def layerCount: Int = layers
  def widths(i: Int, proj: String): Option[(Int, Int)] =
    val l = blocks(i)
    val p: QLinear | Null = proj match
      case "q" => l.q
      case "k" => l.k
      case "v" => l.v
      case "o" => l.o
      case "gate" => l.gate
      case "up" => l.up
      case "down" => l.down
      case _ => null
    if p == null then None else Some((p.nn.inDim, p.nn.outDim))
  private val embed = lin("model.embed_tokens")
  private val norm = w("model.norm.weight")
  private val scale = (1.0 / math.sqrt(headDim)).toFloat

  /** a KV cache a layer */
  final class State(val caches: Vector[KvCache]) extends Model.State:
    def close(): Unit = caches.foreach(_.close())
    override def bytes: Model.Bytes = caches.foldLeft(Model.Bytes(0L, 0L, 0L))(_ + _.bytes)
    def snapshot(): Model.Snapshot = Snapshot(caches.map(_.snapshot()))
    // a cache of keys and values goes back to any place: its offset
    def checkpoint(): Model.Checkpoint = Qwen3.Offsets(caches.map(_.offset))
    def rewind(c: Model.Checkpoint, keep: Int): Boolean =
      caches.zip(c.asInstanceOf[Qwen3.Offsets].at).foreach((cache, o) => cache.offset = o + keep)
      true
    // a KV cache goes back to any place: the blocks past it dropped, the tail overwritten
    override def truncate(at: Int): Boolean =
      if caches.isEmpty || at < 0 || at > caches.head.offset then false
      else
        caches.foreach(_.offset = at)
        true
  private final class Snapshot(val snaps: Vector[KvCache.Snap], owner: Scope | Null = null) extends Model.Snapshot:
    val bytes: Long = snaps.map(_.bytes).sum
    def close(): Unit = { snaps.foreach(_.close()); if owner != null then owner.nn.close() }
    def tensors(using Scope): Vector[(String, Arr)] = snaps.zipWithIndex.flatMap((sn, i) => sn.tensors(i))
    def meta: Map[String, String] = snaps.zipWithIndex.flatMap((sn, i) => sn.meta(i)).toMap
    override def kvBlocks: Vector[(Int, KvCache.Snap)] = snaps.zipWithIndex.map((sn, i) => i -> sn)
  def snapshotOf(tensors: Map[String, Arr], meta: Map[String, String], owner: Scope): Model.Snapshot =
    Snapshot(Vector.tabulate(layers)(i => KvCache.snapOf(i, tensors, meta, kvHeads, headDim)), owner)
  override def snapshotOfBlocks(blocks: Map[Int, KvCache.Snap], tensors: Map[String, Arr], meta: Map[String, String],
      owner: Scope): Model.Snapshot =
    Snapshot(Vector.tabulate(layers)(i => blocks.getOrElse(i, KvCache.snapOf(i, tensors, meta, kvHeads, headDim))),
      owner)
  def newState(): State = State(Vector.fill(layers)(KvCache(kvHeads, headDim)))
  override def canTruncate: Boolean = true
  def restore(snapshot: Model.Snapshot): State =
    val st = newState()
    st.caches.zip(snapshot.asInstanceOf[Snapshot].snaps).foreach((c, sn) => c.restore(sn))
    st
  def logits(ids: Arr, state: Model.State)(using Scope): Arr = logits(ids, state.asInstanceOf[State].caches)
  def logitsAll(ids: Arr, state: Model.State)(using Scope): Arr =
    logits(ids, state.asInstanceOf[State].caches, all = true)

  /** while training, attention by ops: MLX's fused kernel has no gradient for a short query ("the vector kernels do
   * not produce a logsumexp") — a query head's group of `heads / kvHeads` on its key head, the future masked */
  private var differentiable = false
  override def training(on: Boolean): Unit = differentiable = on
  private def attentionByOps(q: Arr, keys: Arr, values: Arr, n: Int, offset: Int)(using Scope): Arr =
    val rep = config.heads / kvHeads
    val t = keys.dim(2)
    val qg = reshape(q, 1, kvHeads, rep * n, headDim)
    val s = astype(multiply(matmul(qg, transpose(keys, 0, 1, 3, 2)), astype(scalar(scale), q.dtype)), Dtype.Float32)
    val mask = Array.tabulate(rep * n * t) { k =>
      val (row, j) = (k / t, k % t)
      if j <= offset + row % n then 0f else -1e9f
    }
    val p = astype(softmax(add(s, floats(mask, rep * n, t)), -1), q.dtype)
    reshape(matmul(p, values), 1, config.heads, n, headDim)

  private def attention(i: Int, l: Layer, x: Arr, n: Int, cache: KvCache)(using Scope): Arr =
    val offset = cache.offset
    def split(t: Arr, count: Int) = transpose(reshape(t, 1, n, count, headDim), 0, 2, 1, 3)
    val qx = adapted(i, "q", l.q, x)
    val kx = adapted(i, "k", l.k, x)
    val q = rope(transpose(rmsNorm(reshape(qx, 1, n, config.heads, headDim), l.qNorm, eps), 0, 2, 1, 3),
      headDim, false, ropeTheta, 1f, offset)
    val k = rope(transpose(rmsNorm(reshape(kx, 1, n, kvHeads, headDim), l.kNorm, eps), 0, 2, 1, 3),
      headDim, false, ropeTheta, 1f, offset)
    val (keys, values) = cache.update(k, split(adapted(i, "v", l.v, x), kvHeads))
    val a = if differentiable then attentionByOps(q, keys, values, n, offset)
      else Mlx.attention(q, keys, values, scale, causal = n > 1)
    adapted(i, "o", l.o, reshape(transpose(a, 0, 2, 1, 3), 1, n, config.heads * headDim))

  /** A BATCHED DECODE STEP: one token of each of B sequences (x [1, B, H]); the projections and the MLP on the B rows
   * at once, RoPE, the cache and the attention row by row */
  override def stepMany(ids: Arr, states: Seq[Model.State])(using s: Scope): Arr =
    if states.length == 1 || differentiable || hook != null then super.stepMany(ids, states)
    else
      val b = states.length
      val caches = states.map(_.asInstanceOf[State].caches)
      def row(t: Arr, r: Int)(using Scope) = slice(t, Seq(0, r, 0, 0), Seq(1, r + 1, t.dim(2), t.dim(3)))
      var h = Scope(s)(reshape(embed.rows(reshape(ids, b)), 1, b, hidden))
      var i = 0
      while i < layers do
        val l = blocks(i)
        val x = h
        h = Scope(s) {
          val xn = rmsNorm(x, l.inNorm, eps)
          val qAll = reshape(adapted(i, "q", l.q, xn), 1, b, config.heads, headDim)
          val kAll = reshape(adapted(i, "k", l.k, xn), 1, b, kvHeads, headDim)
          val vAll = reshape(adapted(i, "v", l.v, xn), 1, b, kvHeads, headDim)
          val outs = caches.zipWithIndex.map { (c, r) =>
            val cache = c(i)
            val offset = cache.offset
            val q = rope(transpose(rmsNorm(row(qAll, r), l.qNorm, eps), 0, 2, 1, 3), headDim, false, ropeTheta, 1f,
              offset)
            val k = rope(transpose(rmsNorm(row(kAll, r), l.kNorm, eps), 0, 2, 1, 3), headDim, false, ropeTheta, 1f,
              offset)
            val (keys, values) = cache.update(k, transpose(row(vAll, r), 0, 2, 1, 3))
            reshape(transpose(Mlx.attention(q, keys, values, scale, causal = false), 0, 2, 1, 3), 1, 1,
              config.heads * headDim)
          }
          val a = add(x, adapted(i, "o", l.o, concatenate(outs, 1)))
          val m = rmsNorm(a, l.postNorm, eps)
          add(a, adapted(i, "down", l.down, multiply(silu(adapted(i, "gate", l.gate, m)), adapted(i, "up", l.up, m))))
        }
        s.release(x)
        i += 1
      val out = Scope(s)(embed(rmsNorm(h, norm, eps)))
      s.release(h)
      out

  /** the next token's logits after `ids` [1, n], the cache moved on by n: the last position's alone.
   *
   * Each layer in a scope of its own, its output alone moved out: a handle held keeps MLX from freeing its buffer
   * once used — with every intermediate of a pass held, a 4096-token prompt peaked at 48.7 GB */
  def logits(ids: Arr, cache: Vector[KvCache], all: Boolean = false)(using s: Scope): Arr =
    val h = forward(ids, cache, all)
    val r = Scope(s)(embed(h))
    s.release(h)
    r

  override def hiddenStates(ids: Arr, state: Model.State, all: Boolean)(using Scope): Arr =
    forward(ids, state.asInstanceOf[State].caches, all)
  override def head(h: Arr)(using Scope): Arr = embed(h)

  /** the hidden states after the last norm, of the last of `ids` [1, n] or of each */
  private def forward(ids: Arr, cache: Vector[KvCache], all: Boolean)(using s: Scope): Arr =
    val n = ids.dim(1)
    var h = Scope(s)(reshape(embed.rows(reshape(ids, n)), 1, n, hidden))
    var i = 0
    while i < layers do
      val l = blocks(i)
      val x = h
      h = Scope(s) {
        val a = add(x, attention(i, l, rmsNorm(x, l.inNorm, eps), n, cache(i)))
        val m = rmsNorm(a, l.postNorm, eps)
        val out = add(a, adapted(i, "down", l.down,
          multiply(silu(adapted(i, "gate", l.gate, m)), adapted(i, "up", l.up, m))))
        if hook == null then out else hook.nn.after(i, out)
      }
      s.release(x)
      i += 1
    Scope(s) {
      val last = if n == 1 || all then h else slice(h, Seq(0, n - 1, 0), Seq(1, n, hidden))
      rmsNorm(last, norm, eps)
    }

  /** A BATCH FOR TRAINING: the hidden states after the last norm of B sequences at once (`ids` [B, n], each padded
   * on the right to n: with the future masked, a sequence's rows never see its padding), no cache, attention by ops
   * (a gradient through it) under one causal mask for all layers and rows — [B, n, hidden]. `Lora.stepBatch`'s pass:
   * the projections, the MLP and the adapters on B·n rows at once instead of B passes */
  override def hiddenBatch(ids: Arr)(using s: Scope): Arr =
    val (b, n) = (ids.dim(0), ids.dim(1))
    val rep = config.heads / kvHeads
    // the causal mask once: a query row (its group's rep heads stacked: row % n is its position) sees keys up to it
    val mask = Scope(s)(floats(Array.tabulate(rep * n * n) { k =>
      val (row, j) = (k / n, k % n)
      if j <= row % n then 0f else -1e9f
    }, rep * n, n))
    var h = Scope(s)(reshape(embed.rows(reshape(ids, b * n)), b, n, hidden))
    var i = 0
    while i < layers do
      val l = blocks(i)
      val x = h
      h = Scope(s) {
        val xn = rmsNorm(x, l.inNorm, eps)
        val q = rope(transpose(rmsNorm(reshape(adapted(i, "q", l.q, xn), b, n, config.heads, headDim), l.qNorm, eps),
          0, 2, 1, 3), headDim, false, ropeTheta, 1f, 0)
        val k = rope(transpose(rmsNorm(reshape(adapted(i, "k", l.k, xn), b, n, kvHeads, headDim), l.kNorm, eps),
          0, 2, 1, 3), headDim, false, ropeTheta, 1f, 0)
        val v = transpose(reshape(adapted(i, "v", l.v, xn), b, n, kvHeads, headDim), 0, 2, 1, 3)
        val qg = reshape(q, b, kvHeads, rep * n, headDim)
        val sc = astype(multiply(matmul(qg, transpose(k, 0, 1, 3, 2)), astype(scalar(scale), q.dtype)), Dtype.Float32)
        val p = astype(softmax(add(sc, mask), -1), q.dtype)
        val att = reshape(matmul(p, v), b, config.heads, n, headDim)
        val a = add(x, adapted(i, "o", l.o, reshape(transpose(att, 0, 2, 1, 3), b, n, config.heads * headDim)))
        val m = rmsNorm(a, l.postNorm, eps)
        add(a, adapted(i, "down", l.down, multiply(silu(adapted(i, "gate", l.gate, m)), adapted(i, "up", l.up, m))))
      }
      s.release(x)
      i += 1
    Scope(s)(rmsNorm(h, norm, eps))

  /** A TREE FOR TRAINING: the hidden states of a trie's tokens (`ids`, `parent(j) < j`, −1 at a root) in one pass —
   * each token attends to its ancestors and itself, its position its depth. Examples that share a prefix (the
   * frame's rule, a table's description) run it once: `Lora.stepTree`'s pass. RoPE by tables of the depths (the
   * fused rope takes one offset), the halves rotated as MLX's non-traditional rope does — [1, n, hidden] */
  override def hiddenTree(ids: Array[Int], parent: Array[Int])(using s: Scope): Arr =
    val n = ids.length
    val depth = new Array[Int](n)
    for j <- 0 until n do
      require(parent(j) < j, s"a parent comes before its child: $j ← ${parent(j)}")
      depth(j) = if parent(j) < 0 then 0 else depth(parent(j)) + 1
    val rep = config.heads / kvHeads
    // the mask: a row its ancestors and itself; rep rows a position (a key head's group stacked: row % n)
    val one = Array.fill(n * n)(-1e9f)
    for j <- 0 until n do
      var a = j
      while a >= 0 do { one(j * n + a) = 0f; a = parent(a) }
    val mask = Scope(s)(floats(Array.tabulate(rep * n * n)(k => one(k % (n * n))), rep * n, n))
    val half = headDim / 2
    val angle = Array.tabulate(n * half)(k => depth(k / half) * math.pow(ropeTheta, -2.0 * (k % half) / headDim))
    val cos = Scope(s)(floats(angle.map(a => math.cos(a).toFloat), n, half))
    val sin = Scope(s)(floats(angle.map(a => math.sin(a).toFloat), n, half))
    // (in float32, as the fused rope computes, then back to the input's type)
    def rotate(x0: Arr, heads: Int)(using Scope): Arr =   // x [1, heads, n, headDim]
      val x = astype(x0, Dtype.Float32)
      val x1 = slice(x, Seq(0, 0, 0, 0), Seq(1, heads, n, half))
      val x2 = slice(x, Seq(0, 0, 0, half), Seq(1, heads, n, headDim))
      astype(concatenate(Seq(subtract(multiply(x1, cos), multiply(x2, sin)), add(multiply(x2, cos),
        multiply(x1, sin))), 3), x0.dtype)
    var h = Scope(s)(reshape(embed.rows(ints(ids, n)), 1, n, hidden))
    var i = 0
    while i < layers do
      val l = blocks(i)
      val x = h
      h = Scope(s) {
        val xn = rmsNorm(x, l.inNorm, eps)
        val q = rotate(transpose(rmsNorm(reshape(adapted(i, "q", l.q, xn), 1, n, config.heads, headDim), l.qNorm, eps),
          0, 2, 1, 3), config.heads)
        val k = rotate(transpose(rmsNorm(reshape(adapted(i, "k", l.k, xn), 1, n, kvHeads, headDim), l.kNorm, eps),
          0, 2, 1, 3), kvHeads)
        val v = transpose(reshape(adapted(i, "v", l.v, xn), 1, n, kvHeads, headDim), 0, 2, 1, 3)
        val qg = reshape(q, 1, kvHeads, rep * n, headDim)
        val sc = astype(multiply(matmul(qg, transpose(k, 0, 1, 3, 2)), astype(scalar(scale), q.dtype)), Dtype.Float32)
        val p = astype(softmax(add(sc, mask), -1), q.dtype)
        val att = reshape(matmul(p, v), 1, config.heads, n, headDim)
        val a = add(x, adapted(i, "o", l.o, reshape(transpose(att, 0, 2, 1, 3), 1, n, config.heads * headDim)))
        val m = rmsNorm(a, l.postNorm, eps)
        add(a, adapted(i, "down", l.down, multiply(silu(adapted(i, "gate", l.gate, m)), adapted(i, "up", l.up, m))))
      }
      s.release(x)
      i += 1
    Scope(s)(rmsNorm(h, norm, eps))

  /** every projection unpacked once (`QLinear.densify`): for the CPU, where quantized products are slow */
  def densify(dtype: Dtype = Dtype.Float32): Unit =
    (embed +: blocks.flatMap(l => Seq(l.q, l.k, l.v, l.o, l.gate, l.up, l.down))).foreach(_.densify(dtype, own))

  /** its weights freed, and MLX's buffers kept for reuse given back: the memory free for another model */
  def close(): Unit =
    own.close()
    Mlx.clearCache()

object Qwen3:
  /** a hook on the residual stream: after layer `layer`, `h` [1, n, hidden] — what to go on with */
  trait Hook:
    def after(layer: Int, h: Arr)(using Scope): Arr
  private final case class Offsets(at: Vector[Int]) extends Model.Checkpoint:
    def close(): Unit = ()
  /** the model in a directory: config.json and its .safetensors shards — read, or mapped (`SafeTensors`); under the
   * machine's guards as `Model.load` (`BigModel`: a batch process's room, the big-model lock; MLX's cache bounded) —
   * a benchmark calling this directly skipped them (2026-12-22: 9.7 GB beside the gateway's Qwen4) */
  def load(dir: Path, mapped: Boolean = SafeTensors.mappedByDefault,
      inPlace: Boolean = SafeTensors.alignInPlace): Qwen3 =
    BigModel.loading(dir, dir.toString) { Mlx.init(); Mlx.defaultCacheLimit(); loadBare(dir, mapped, inPlace) }

  private[llm] def loadBare(dir: Path, mapped: Boolean, inPlace: Boolean): Qwen3 =
    Mlx.init()
    val config = Qwen3Config(Json.fromText(Files.readString(dir.resolve("config.json"))))
    val own = new Scope
    given Scope = own
    val weights = SafeTensors.shards(dir).flatMap(SafeTensors.load(_, mapped, inPlace)).toMap
    evalAll(weights.values.toSeq)
    new Qwen3(config, weights, own)
