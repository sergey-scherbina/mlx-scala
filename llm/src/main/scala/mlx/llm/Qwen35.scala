package mlx.llm

import okay.effects.json.Json

import java.nio.file.{Files, Path}
import mlx.*
import mlx.Mlx.*

/** Qwen3.5 / Qwen3.6's shape (config.json's text_config): which layers are linear, the MoE when there is one */
final case class Qwen35Config(
    hidden: Int, layers: Int, heads: Int, kvHeads: Int, headDim: Int, ropeDims: Int, ropeTheta: Float, eps: Float,
    interval: Int, linearKeyHeads: Int, linearValueHeads: Int, linearKeyDim: Int, linearValueDim: Int,
    convKernel: Int, experts: Int, expertsPerToken: Int, normTopK: Boolean,
    groupSize: Int, bits: Int, quantized: Map[String, (Int, Int)])

object Qwen35Config:
  def apply(json: Json): Qwen35Config =
    val t = json.field("text_config").getOrElse(json)
    val rope = t.field("rope_parameters").getOrElse(t)
    val q = json("quantization")
    val overrides = q.record.collect { case (k, o: Json.Obj) => k -> (o("group_size").int, o("bits").int) }.toMap
    val headDim = t("head_dim").int
    val partial = rope.field("partial_rotary_factor").orElse(t.field("partial_rotary_factor")).map(_.double)
      .getOrElse(0.25)
    Qwen35Config(t("hidden_size").int, t("num_hidden_layers").int, t("num_attention_heads").int,
      t("num_key_value_heads").int, headDim, (headDim * partial).toInt,
      rope.field("rope_theta").orElse(t.field("rope_theta")).map(_.double).getOrElse(1e7).toFloat,
      t("rms_norm_eps").double.toFloat, t.field("full_attention_interval").map(_.int).getOrElse(4),
      t("linear_num_key_heads").int, t("linear_num_value_heads").int, t("linear_key_head_dim").int,
      t("linear_value_head_dim").int, t.field("linear_conv_kernel_dim").map(_.int).getOrElse(4),
      t.field("num_experts").map(_.int).getOrElse(0), t.field("num_experts_per_tok").map(_.int).getOrElse(0),
      t.field("norm_topk_prob").forall(_.boolean), q("group_size").int, q("bits").int, overrides)

/** A LINEAR LAYER'S RECURRENT STATE: the convolution's last inputs, the delta rule's state */
final class LinearState:
  private val own = new Scope
  var conv: Arr | Null = null
  var state: Arr | Null = null
  /** guesses being checked: the next pass keeps each position's state (`record`) */
  var recording = false
  private var steps: Arr | Null = null
  private var input: Arr | Null = null
  private var window = 0
  /** a pass's states after each position [1, n, Hv, Dv, Dk], and its convolution's input (the window before it, then
   * its own) — to go back to after any of its positions */
  def record(steps: Arr, input: Arr, kernel: Int): Unit =
    forget()
    this.steps = steps.moveTo(own)
    this.input = input.moveTo(own)
    window = kernel - 1
  def recorded: Boolean = steps != null
  /** back to after the pass's position `j` (0-based): its state, the convolution's window then */
  def backTo(j: Int)(using Scope): Unit =
    val sh = steps.nn.shape
    val at = reshape(slice(steps.nn, Seq(0, j, 0, 0, 0), Seq(1, j + 1, sh(2), sh(3), sh(4))), 1, sh(2), sh(3), sh(4))
    val in = input.nn
    val c = contiguous(slice(in, Seq(0, j + 1, 0), Seq(1, j + 1 + window, in.dim(2))))
    keep(c, contiguous(at))
    forget()
  def forget(): Unit =
    if steps != null then own.release(steps.nn)
    if input != null then own.release(input.nn)
    steps = null
    input = null
  def keep(conv: Arr, state: Arr): Unit =
    val (c0, s0) = (this.conv, this.state)
    this.conv = conv.moveTo(own)
    this.state = state.moveTo(own)
    if c0 != null then own.release(c0.nn)
    if s0 != null then own.release(s0.nn)
  def snapshot(): LinearState.Snap =
    val sc = new Scope
    LinearState.Snap(sc, if conv == null then null else conv.nn.retain(sc),
      if state == null then null else state.nn.retain(sc))
  def restore(snap: LinearState.Snap): Unit =
    conv = if snap.conv == null then null else snap.conv.nn.retain(own)
    state = if snap.state == null then null else snap.state.nn.retain(own)
  /** back to a snapshot's: what it holds now let go */
  def rewind(snap: LinearState.Snap): Unit =
    val (c0, s0) = (conv, state)
    restore(snap)
    if c0 != null then own.release(c0.nn)
    if s0 != null then own.release(s0.nn)
  /** its arrays' bytes: the state, the convolution's window, a pass recorded (on the MLX thread) */
  def bytes: Long = Seq(conv, state, steps, input).map(a => if a == null then 0L else a.nn.nbytes).sum
  def close(): Unit = own.close()

object LinearState:
  final class Snap(private[llm] val scope: Scope, private[llm] val conv: Arr | Null,
      private[llm] val state: Arr | Null):
    /** its arrays' bytes, read where it is made (the MLX thread): Qwen4's snapshots said 0 here — ~65 MB a snapshot of
     * delta-rule states unseen, a prefix cache of 100 held 8.3 GB while it counted 1.0 and its budget never acted */
    val bytes: Long = (if conv == null then 0L else conv.nn.nbytes) + (if state == null then 0L else state.nn.nbytes)
    def close(): Unit = scope.close()
    def tensors(i: Int): Vector[(String, Arr)] =
      (if conv == null then Vector.empty else Vector(s"$i.conv" -> conv.nn)) ++
        (if state == null then Vector.empty else Vector(s"$i.state" -> state.nn))

/** QWEN3.5 AND QWEN3.6: a hybrid decoder — three layers in four linear attention (Gated DeltaNet: a causal
 * convolution, then the gated delta rule's recurrence, a Metal kernel), the fourth full attention with an output
 * gate and partial RoPE; its MLP dense, or a mixture of experts (top-k of many, and a shared expert) — over quantized
 * weights. As MLX's mlx_lm (qwen3_5.py, qwen3_next.py, gated_delta.py) computes it */
final class Qwen35 private (val config: Qwen35Config, weights: Map[String, Arr], own: Scope,
    hotAtLoad: Map[String, ExpertCache], hotFor: Int => Map[String, ExpertCache])
    extends Adaptable:
  import config.*
  // THE HOT EXPERTS NOW: changed in place (`reslot`), between steps — the rest of the model, its prefixes and states
  // untouched
  @volatile private var hotExperts: Map[String, ExpertCache] = hotAtLoad

  /** the hot experts a layer now; 0: all of them, mapped */
  override def expertSlots: Int = hotExperts.values.headOption.map(_.slots).getOrElse(0)
  override def resident: Seq[Arr] = Model.ownWeights(weights) ++ hotExperts.values.flatMap(_.buffers)

  /** HOT EXPERTS CHANGED IN PLACE: `slots` a layer (0: all of them, on the mapped file) — the old caches closed, their
   * buffers given back, new ones made empty (filled by the next steps' misses). No reload: the weights stay mapped,
   * the prefix cache and the states hold (the same model, the same numbers). The caller runs no step meanwhile.
   * False when this model cannot (its weights not mapped: hot experts need the file) */
  override def reslot(slots: Int): Boolean =
    val want = if slots >= experts then 0 else slots
    if want == expertSlots then true
    else
      val next = if want == 0 then Map.empty[String, ExpertCache] else hotFor(want)
      if want > 0 && next.isEmpty then false
      else
        val old = hotExperts
        hotExperts = next
        old.values.foreach { c => c.close(); c.buffers.foreach(own.release) }
        Mlx.clearCache()
        true
  private val P = "language_model.model."
  private def w(name: String): Arr = weights.getOrElse(name, sys.error(s"no weight $name"))
  private def lin(prefix: String): QLinear =
    val (gs, b) = quantized.getOrElse(prefix, (groupSize, bits))
    QLinear(w(s"$prefix.weight"), w(s"$prefix.scales"), w(s"$prefix.biases"), gs, b)

  /** a layer's experts: all of them, or a cache of the hot ones (`ExpertCache`: its buffers in their place) */
  private final class Experts(prefix: String):
    // the cache now, and its slots in place: looked up each step (`reslot` may change it between steps)
    private var seen: ExpertCache | Null = null
    private var hotSeen: (Q, Q, Q) | Null = null
    def cache: ExpertCache | Null =
      val c = hotExperts.get(prefix).orNull
      if c ne seen then
        seen = c
        hotSeen = if c == null then null else
          def s(t: Q, at: Int): Q = (c.buffers(at), c.buffers(at + 1), c.buffers(at + 2), t._4, t._5)
          (s(all._1, 0), s(all._2, 3), s(all._3, 6))
      c
    private type Q = (Arr, Arr, Arr, Int, Int)
    private def q(n: String) =
      val p = s"$prefix.$n"
      val (gs, b) = quantized.getOrElse(p, (groupSize, bits))
      (w(s"$p.weight"), w(s"$p.scales"), w(s"$p.biases"), gs, b)
    private val all: (Q, Q, Q) = (q("gate_proj"), q("up_proj"), q("down_proj"))
    private def glu(x: Arr, idx: Arr, sorted: Boolean, on: (Q, Q, Q) = all)(using Scope) =
      def at(t: Q, v: Arr) = gatherQmm(v, t._1, t._2, t._3, idx, transpose = true, t._4, t._5, sorted)
      at(on._3, swiglu(at(on._1, x), at(on._2, x)))
    /** x [1, n, 1, 1, D], idx [1, n, k]: [1, n, k, D]. With many rows (n·k ≥ 64) they go sorted by expert, each
     * expert's weights read once — mlx_lm's `_gather_sort` */
    /** a step's few picks (n·k < 64) on the hot experts, when there is a cache: read to the CPU, the missing ones
     * read in, the picks mapped to their slots. A prompt's many on all of them (mapped: the GPU reads the file's
     * pages, the OS's cache — a prompt uses nearly every expert, too many to copy) */
    def run(x: Arr, idx: Arr, ahead: (Arr, ExpertCache) | Null = null)(using Scope): Arr =
      val cache = this.cache
      val hot = hotSeen
      val n = idx.dim(1)
      val k = idx.dim(2)
      if n * k < 64 then
        if hot == null then squeeze(glu(x, idx, sorted = false), -2)
        else
          // the next layer's guess computed with these picks (one wait), its experts read ahead meanwhile
          val t = System.nanoTime()
          val picks =
            if ahead == null then idx.toInts
            else
              val Seq(p, g) = readInts(Seq(idx, ahead._1)): @unchecked
              ahead._2.prefetch(g)
              p
          Qwen35.waitNanos += System.nanoTime() - t
          // more experts at once than slots (guesses checked: a pass of several tokens): on all of them, mapped
          if picks.distinct.length > cache.nn.slots then squeeze(glu(x, idx, sorted = false), -2)
          else
            val slots = cache.nn.slotsOf(picks)
            squeeze(glu(x, astype(ints(slots, 1, n, k), Dtype.UInt32), sorted = false, hot.nn), -2)
      else
        val flat = reshape(idx, n * k)
        val order = argsort(flat, 0)
        val inverse = argsort(order, 0)
        val rows = take(reshape(x, n, 1, x.dim(-1)), floorDivide(order, astype(int(k), order.dtype)), 0)
        val y = glu(rows, take(flat, order, 0), sorted = true)
        squeeze(reshape(take(y, inverse, 0), 1, n, k, 1, y.dim(-1)), -2)

  /** a decoder layer: the i-th, or the draft layer (`full`: full attention, after the last: `i` = layers) */
  private final class Layer(val i: Int, prefix: String = "", full: Boolean = false):
    private val p = if prefix.isEmpty then s"${P}layers.$i" else prefix
    val linear: Boolean = !full && (i + 1) % interval != 0
    val inNorm: Arr = w(s"$p.input_layernorm.weight")
    val postNorm: Arr = w(s"$p.post_attention_layernorm.weight")
    // full attention
    lazy val q: QLinear = lin(s"$p.self_attn.q_proj")
    lazy val k: QLinear = lin(s"$p.self_attn.k_proj")
    lazy val v: QLinear = lin(s"$p.self_attn.v_proj")
    lazy val o: QLinear = lin(s"$p.self_attn.o_proj")
    lazy val qNorm: Arr = w(s"$p.self_attn.q_norm.weight")
    lazy val kNorm: Arr = w(s"$p.self_attn.k_norm.weight")
    // linear attention
    lazy val qkv: QLinear = lin(s"$p.linear_attn.in_proj_qkv")
    lazy val z: QLinear = lin(s"$p.linear_attn.in_proj_z")
    lazy val a: QLinear = lin(s"$p.linear_attn.in_proj_a")
    lazy val b: QLinear = lin(s"$p.linear_attn.in_proj_b")
    lazy val out: QLinear = lin(s"$p.linear_attn.out_proj")
    lazy val conv: Arr = w(s"$p.linear_attn.conv1d.weight")
    lazy val aLog: Arr = w(s"$p.linear_attn.A_log")
    lazy val dtBias: Arr = w(s"$p.linear_attn.dt_bias")
    lazy val gNorm: Arr = w(s"$p.linear_attn.norm.weight")
    // MLP
    lazy val gate: QLinear = lin(s"$p.mlp.gate_proj")
    lazy val up: QLinear = lin(s"$p.mlp.up_proj")
    lazy val down: QLinear = lin(s"$p.mlp.down_proj")
    lazy val router: QLinear = lin(s"$p.mlp.gate")
    lazy val experts: Experts = Experts(s"$p.mlp.switch_mlp")
    lazy val sharedGate: QLinear = lin(s"$p.mlp.shared_expert.gate_proj")
    lazy val sharedUp: QLinear = lin(s"$p.mlp.shared_expert.up_proj")
    lazy val sharedDown: QLinear = lin(s"$p.mlp.shared_expert.down_proj")
    lazy val sharedRouter: QLinear = lin(s"$p.mlp.shared_expert_gate")

  private val blocks = Vector.tabulate(layers)(Layer(_))
  /** LoRA adapters (`Adaptable`): `"<layer>.<proj>"` → (A, B) on o (full attention), out (linear), gate, up, down */
  /** after each layer, the residual stream [1, n, hidden] to a hook (as Qwen3.Hook): read or changed; none by default */
  var hook: Qwen3.Hook | Null = null
  var lora: Map[String, (Arr, Arr)] = Map.empty
  var loraScale: Float = 1f
  /** while training, the delta rule by ops (differentiable) instead of its kernel */
  private var differentiable = false
  override def training(on: Boolean): Unit = differentiable = on
  def layerCount: Int = layers
  private def adapted(i: Int, proj: String, base: QLinear, x: Arr)(using Scope): Arr =
    lora.get(s"$i.$proj") match
      case None => base(x)
      case Some((a, b)) =>
        val t = x.dtype
        add(base(x), multiply(matmul(matmul(x, astype(a, t)), astype(b, t)), astype(scalar(loraScale), t)))
  /** layer `layers` (one past the last): the draft layer's, and its `fc` too */
  def widths(i: Int, proj: String): Option[(Int, Int)] =
    if i == layers && mtpLayer == null then return None
    val l = if i == layers then mtpLayer.nn else blocks(i)
    val p: QLinear | Null = proj match
      case "fc" if i == layers => mtpFc
      case "o" if !l.linear => l.o
      case "out" if l.linear => l.out
      case "gate" if experts == 0 => l.gate
      case "up" if experts == 0 => l.up
      case "down" if experts == 0 => l.down
      case _ => null
    if p == null then None else Some((p.nn.inDim, p.nn.outDim))
  private val embed = lin(s"${P}embed_tokens")
  private val lmHead =
    if weights.contains("language_model.lm_head.weight") then lin("language_model.lm_head") else embed
  private val norm = w(s"${P}norm.weight")
  private val keyDim = linearKeyHeads * linearKeyDim
  private val valueDim = linearValueHeads * linearValueDim
  private val convDim = keyDim * 2 + valueDim

  /** a KV cache for a full attention layer, a recurrent state for a linear one */
  final class State(val caches: Vector[KvCache | LinearState]) extends Model.State:
    override def bytes: Model.Bytes = Qwen35.bytesOf(caches)
    def close(): Unit = caches.foreach { case c: KvCache => c.close(); case l: LinearState => l.close() }
    def snapshot(): Model.Snapshot = Snapshot(caches.map { case c: KvCache => c.snapshot(); case l: LinearState =>
      l.snapshot() })
    // the caches' offsets, the recurrent states as they are (held: arrays do not change): those go back to here
    // alone, the tokens kept fed again
    def checkpoint(): Model.Checkpoint =
      caches.foreach { case l: LinearState => l.recording = true; case _ => () }
      Qwen35.Place(caches.map {
        case c: KvCache => c.offset
        case l: LinearState => l.snapshot()
      }, this)
    def rewind(c: Model.Checkpoint, keep: Int): Boolean =
      val exact = keep > 0 && caches.forall { case l: LinearState => l.recorded; case _ => true }
      // the steps' slices made in a scope of their own: what each state keeps moved out of it
      val sc = new Scope
      given Scope = sc
      caches.zip(c.asInstanceOf[Qwen35.Place].at).foreach {
        case (k: KvCache, o: Int) => k.offset = if exact then o + keep else o
        case (l: LinearState, snap: LinearState.Snap) => if exact then l.backTo(keep - 1) else l.rewind(snap)
        case _ => sys.error("a checkpoint of another state")
      }
      sc.close()
      exact || keep == 0
    private[llm] def stopRecording(): Unit =
      caches.foreach { case l: LinearState => l.recording = false; l.forget(); case _ => () }
  private final class Snapshot(val snaps: Vector[KvCache.Snap | LinearState.Snap], owner: Scope | Null = null)
      extends Model.Snapshot:
    val bytes: Long = snaps.map { case k: KvCache.Snap => k.bytes; case l: LinearState.Snap => l.bytes }.sum
    override def kvSnaps: Vector[KvCache.Snap] = snaps.collect { case k: KvCache.Snap => k }
    def close(): Unit =
      snaps.foreach { case k: KvCache.Snap => k.close(); case l: LinearState.Snap => l.close() }
      if owner != null then owner.nn.close()
    def tensors(using Scope): Vector[(String, Arr)] = snaps.zipWithIndex.flatMap {
      case (k: KvCache.Snap, i) => k.tensors(i)
      case (l: LinearState.Snap, i) => l.tensors(i)
    }
    def meta: Map[String, String] = snaps.zipWithIndex.collect { case (k: KvCache.Snap, i) => k.meta(i) }.flatten.toMap
  def snapshotOf(tensors: Map[String, Arr], meta: Map[String, String], owner: Scope): Model.Snapshot =
    Snapshot(blocks.zipWithIndex.map((l, i) =>
      if l.linear then LinearState.Snap(new Scope, tensors.get(s"$i.conv").orNull, tensors.get(s"$i.state").orNull)
      else KvCache.snapOf(i, tensors, meta, kvHeads, headDim)), owner)
  def restore(snapshot: Model.Snapshot): State =
    val st = newState()
    st.caches.zip(snapshot.asInstanceOf[Snapshot].snaps).foreach {
      case (c: KvCache, k: KvCache.Snap) => c.restore(k)
      case (l: LinearState, k: LinearState.Snap) => l.restore(k)
      case _ => sys.error("a snapshot of another model")
    }
    st
  def newState(): State = State(blocks.map(l =>
    if l.linear then LinearState() else KvCache(kvHeads, headDim)))

  private def attention(l: Layer, x: Arr, n: Int, cache: KvCache)(using Scope): Arr =
    val offset = cache.offset
    val qg = reshape(l.q(x), 1, n, heads, 2 * headDim)
    val q = slice(qg, Seq(0, 0, 0, 0), Seq(1, n, heads, headDim))
    val gate = reshape(slice(qg, Seq(0, 0, 0, headDim), Seq(1, n, heads, 2 * headDim)), 1, n, heads * headDim)
    val qs = rope(transpose(rmsNorm(q, l.qNorm, eps), 0, 2, 1, 3), ropeDims, false, ropeTheta, 1f, offset)
    val ks = rope(transpose(rmsNorm(reshape(l.k(x), 1, n, kvHeads, headDim), l.kNorm, eps), 0, 2, 1, 3),
      ropeDims, false, ropeTheta, 1f, offset)
    val vs = transpose(reshape(l.v(x), 1, n, kvHeads, headDim), 0, 2, 1, 3)
    val (keys, values) = cache.update(ks, vs)
    val a = Mlx.attention(qs, keys, values, (1.0 / math.sqrt(headDim)).toFloat, causal = n > 1)
    adapted(l.i, "o", l.o, multiply(reshape(transpose(a, 0, 2, 1, 3), 1, n, heads * headDim), sigmoid(gate)))

  private val inv = (1.0 / math.sqrt(linearKeyDim)).toFloat
  /** the readout scales inv² and inv at an array type, made once: an `astype` a step is a kernel a step */
  private val scaleCache = scala.collection.mutable.HashMap.empty[Dtype, (Arr, Arr)]
  private def scales(dt: Dtype): (Arr, Arr) = scaleCache.getOrElseUpdate(dt, {
    given Scope = own
    val pair = (astype(scalar(inv * inv), dt).eval(), astype(scalar(inv), dt).eval())
    pair
  })

  private def linearAttention(l: Layer, x: Arr, n: Int, st: LinearState)(using Scope): Arr =
    val qkv = l.qkv(x)
    val z = reshape(l.z(x), 1, n, linearValueHeads, linearValueDim)
    val beta = sigmoid(l.b(x))
    // g = exp(-exp(A_log) · softplus(a + dt_bias)), in float32
    val g = computeG(l.aLog, l.a(x), l.dtBias)
    val y = linearCore(l, qkv, beta, g, st, n, x.dtype)
    // the gated RMS norm: silu(z) · norm(y), in float32
    val gated = preciseSwiglu(y, z, rmsNorm(y, l.gNorm, eps))
    adapted(l.i, "out", l.out, reshape(gated, 1, n, valueDim))

  // A BATCHED DECODE STEP (`stepMany`): x [1, B, H] is one token of each of B sequences. What reads weights runs on
  // the B rows at once; what is a sequence's own — RoPE at its offset, its KV cache, its attention, its linear
  // layer's convolution and state — row by row (n = 1)
  private def row(t: Arr, r: Int)(using Scope): Arr = slice(t, Seq.fill(t.ndim)(0).updated(1, r),
    t.shape.updated(0, 1).updated(1, r + 1))

  private def attentionRows(l: Layer, x: Arr, cs: Seq[KvCache])(using Scope): Arr =
    val b = cs.length
    val qgAll = reshape(l.q(x), 1, b, heads, 2 * headDim)
    val kAll = reshape(l.k(x), 1, b, kvHeads, headDim)
    val vAll = reshape(l.v(x), 1, b, kvHeads, headDim)
    val outs = cs.zipWithIndex.map { (cache, r) =>
      val offset = cache.offset
      val qg = row(qgAll, r)
      val q = slice(qg, Seq(0, 0, 0, 0), Seq(1, 1, heads, headDim))
      val gate = reshape(slice(qg, Seq(0, 0, 0, headDim), Seq(1, 1, heads, 2 * headDim)), 1, 1, heads * headDim)
      val qs = rope(transpose(rmsNorm(q, l.qNorm, eps), 0, 2, 1, 3), ropeDims, false, ropeTheta, 1f, offset)
      val ks = rope(transpose(rmsNorm(row(kAll, r), l.kNorm, eps), 0, 2, 1, 3), ropeDims, false, ropeTheta, 1f,
        offset)
      val (keys, values) = cache.update(ks, transpose(row(vAll, r), 0, 2, 1, 3))
      val a = Mlx.attention(qs, keys, values, (1.0 / math.sqrt(headDim)).toFloat, causal = false)
      multiply(reshape(transpose(a, 0, 2, 1, 3), 1, 1, heads * headDim), sigmoid(gate))
    }
    adapted(l.i, "o", l.o, concatenate(outs, 1))

  private def linearRows(l: Layer, x: Arr, sts: Seq[LinearState])(using Scope): Arr =
    val b = sts.length
    val qkv = l.qkv(x)
    val z = reshape(l.z(x), 1, b, linearValueHeads, linearValueDim)
    val beta = sigmoid(l.b(x))
    val g = computeG(l.aLog, l.a(x), l.dtBias)
    val y = concatenate(sts.zipWithIndex.map((st, r) =>
      linearCore(l, row(qkv, r), row(beta, r), row(g, r), st, 1, x.dtype)), 1)
    val gated = preciseSwiglu(y, z, rmsNorm(y, l.gNorm, eps))
    adapted(l.i, "out", l.out, reshape(gated, 1, b, valueDim))

  override def stepMany(ids: Arr, states: Seq[Model.State])(using s: Scope): Arr =
    if states.length == 1 || differentiable || hook != null then super.stepMany(ids, states)
    else
      val caches = states.map(_.asInstanceOf[State].caches)
      val b = states.length
      var h = Scope(s)(reshape(embed.rows(reshape(ids, b)), 1, b, hidden))
      var i = 0
      while i < layers do
        val l = blocks(i)
        val x = h
        h = Scope(s) {
          val normed = rmsNorm(x, l.inNorm, eps)
          val r = caches.head(i) match
            case _: KvCache => attentionRows(l, normed, caches.map(_(i).asInstanceOf[KvCache]))
            case _: LinearState => linearRows(l, normed, caches.map(_(i).asInstanceOf[LinearState]))
          val a = add(x, r)
          add(a, mlp(l, rmsNorm(a, l.postNorm, eps), b))
        }
        s.release(x)
        i += 1
      val out = Scope(s)(lmHead(rmsNorm(h, norm, eps)))
      s.release(h)
      out

  /** a linear layer's own part for ONE sequence: its projections given (qkv [1, n, conv], beta and g [1, n, Hv]),
   * the convolution over its past and the gated delta rule from its state, both kept for the next step;
   * y [1, n, Hv, Dv] */
  private def linearCore(l: Layer, qkv: Arr, beta: Arr, g: Arr, st: LinearState, n: Int, dt: Dtype)(
      using Scope): Arr =
    val past = if st.conv == null then zeros(Seq(1, convKernel - 1, convDim), dt) else st.conv.nn
    val input = concatenate(Seq(past, qkv), 1)
    val keep = contiguous(slice(input, Seq(0, n, 0), Seq(1, n + convKernel - 1, convDim)))
    val conv = silu(conv1d(input, l.conv, groups = convDim))
    def part(from: Int, to: Int, h: Int, d: Int) = reshape(slice(conv, Seq(0, 0, from), Seq(1, n, to)), 1, n, h, d)
    // q and k L2-normalized, the readout scale folded into q; a scale is of the array's type (as Python's float is
    // to MLX: 128^-0.5 in bf16 is 0.0883789, not 0.0883883)
    val (invSq, invOne) = scales(dt)
    def scaled(t: Arr, c: Arr) = multiply(rmsNorm(t, Mlx.none, 1e-6f * inv * inv), c)
    val q = scaled(part(0, keyDim, linearKeyHeads, linearKeyDim), invSq)
    val k = scaled(part(keyDim, 2 * keyDim, linearKeyHeads, linearKeyDim), invOne)
    val v = part(2 * keyDim, convDim, linearValueHeads, linearValueDim)
    val state = if st.state == null then zeros(Seq(1, linearValueHeads, linearValueDim, linearKeyDim), Dtype.Float32)
      else st.state.nn
    // the packed kernel where it fits (Dk 128: eight value rows a SIMD-group), as mlx_lm; else the generic one
    val packed = Qwen35.packedAllowed && linearKeyDim == 128 && linearValueDim % 8 == 0
    // guesses checked (the state recording): each position's state kept too, to go back to
    val steps = st.recording && n > 1
    val (kernel, grid, group) =
      if packed then
        (if steps then Qwen35.deltaRulePackedSteps else Qwen35.deltaRulePacked,
          (32, linearValueDim / 8, linearValueHeads), (32, 2, 1))
      else (if steps then Qwen35.deltaRuleSteps else Qwen35.deltaRule, (32, linearValueDim, linearValueHeads),
        (32, 4, 1))
    val stateShape = Seq(1, linearValueHeads, linearValueDim, linearKeyDim)
    // the first layer with an adapter: below it no gradient is wanted (the parameters are above), the kernel serves
    if differentiable && l.i >= lora.keys.map(_.takeWhile(_ != '.').toInt).minOption.getOrElse(0) then
      // training: the delta rule step by step in ops, as mlx_lm's gated_delta_ops — the kernel has no gradient
      val (y, last) = deltaOps(q, k, v, g, beta, state, n)
      st.keep(keep, last)
      return y
    val outs = kernel(Seq(q, k, v, g, beta, state, int(n)), Seq(Seq(1, n, linearValueHeads, linearValueDim),
      stateShape) ++ (if steps then Seq(1 +: n +: stateShape.tail) else Nil),
      Seq(dt, Dtype.Float32) ++ (if steps then Seq(Dtype.Float32) else Nil),
      grid, group, Seq("InT" -> dt, "StT" -> Dtype.Float32, "Dk" -> linearKeyDim, "Dv" -> linearValueDim,
      "Hk" -> linearKeyHeads, "Hv" -> linearValueHeads))
    st.keep(keep, outs(1))
    if steps then st.record(outs(2), input, convKernel)
    outs(0)

  /** the gated delta rule by ops, a position at a time (mlx_lm's `_gated_delta_step_ops`): per value head h, the
   * state [Dv, Dk] decayed by g, corrected toward v along k by beta, read along q. q, k [1, n, Hk, Dk] (key heads
   * shared by Hv / Hk value heads), v [1, n, Hv, Dv], g and beta [1, n, Hv], the state [1, Hv, Dv, Dk] in float32 */
  private def deltaOps(q: Arr, k: Arr, v: Arr, g: Arr, beta: Arr, state0: Arr, n: Int)(using Scope): (Arr, Arr) =
    Qwen35.deltaOps(q, k, v, g, beta, state0, n, linearKeyHeads, linearValueHeads, linearKeyDim)

  private def mlp(l: Layer, x: Arr, n: Int)(using Scope): Arr =
    if experts == 0 then
      adapted(l.i, "down", l.down, swiglu(adapted(l.i, "gate", l.gate, x), adapted(l.i, "up", l.up, x)))
    else
      val gates = softmax(l.router(x), -1)
      val inds = slice(argpartition(gates, experts - expertsPerToken, -1), Seq(0, 0, experts - expertsPerToken),
        Seq(1, n, experts))
      val s0 = takeAlong(gates, inds, -1)
      val scores = if normTopK then divide(s0, sum(s0, -1, keepdims = true)) else s0
      val seen = Qwen35.routes
      if seen != null then seen(l.i, inds.toInts)
      // a step on hot experts: the next layer's router on this input, a guess at its picks to read ahead
      val next = if n == 1 && l.i + 1 < layers then blocks(l.i + 1) else null
      val ahead =
        if next == null || next.experts.cache == null || !Qwen35.readAhead then null
        else (slice(argpartition(next.router(x), experts - expertsPerToken, -1), Seq(0, 0, experts - expertsPerToken),
          Seq(1, n, experts)), next.experts.cache.nn)
      val y = l.experts.run(expandDims(expandDims(x, -2), -2), inds, ahead)
      val mixed = sum(multiply(y, expandDims(astype(scores, y.dtype), -1)), -2)
      val shared = l.sharedDown(swiglu(l.sharedGate(x), l.sharedUp(x)))
      add(mixed, multiply(sigmoid(l.sharedRouter(x)), shared))

  /** each layer in a scope of its own, its output alone moved out (a handle held keeps its buffer) */
  def logitsAll(ids: Arr, state: Model.State)(using Scope): Arr = logits(ids, state, all = true)
  def logits(ids: Arr, state: Model.State)(using Scope): Arr = logits(ids, state, all = false)
  override def head(h: Arr)(using Scope): Arr = lmHead(h)

  private def logits(ids: Arr, state: Model.State, all: Boolean)(using s: Scope): Arr =
    val h = hiddenStates(ids, state, all)
    val r = Scope(s)(lmHead(h))
    s.release(h)
    r

  // THE DRAFT LAYER (multi-token prediction), when its weights were found (`Mtp`): the token after the next guessed
  // from the hidden state that chose the next and the next's embedding, a full attention layer of its own
  private val mtpLayer: Layer | Null = if weights.contains("mtp.fc.weight") then Layer(layers, "mtp.layers.0", true)
    else null
  private lazy val mtpFc = lin("mtp.fc")
  private lazy val mtpEmbedNorm = w("mtp.pre_fc_norm_embedding.weight")
  private lazy val mtpHiddenNorm = w("mtp.pre_fc_norm_hidden.weight")
  private lazy val mtpNorm = w("mtp.norm.weight")
  override def newDraft(): Model.Draft | Null = if mtpLayer == null then null else KvCache(kvHeads, headDim)
  override def draft(h: Arr, ids: Arr, d: Model.Draft)(using s: Scope): Arr =
    val l = mtpLayer.nn
    val n = ids.dim(1)
    val x = Scope(s) {
      val e = rmsNorm(reshape(embed.rows(reshape(ids, n)), 1, n, hidden), mtpEmbedNorm, eps)
      val hh = rmsNorm(h, mtpHiddenNorm, eps)
      adapted(layers, "fc", mtpFc, concatenate(Seq(e, hh), -1)) // the embedding first, as the checkpoint was trained
    }
    val y = Scope(s) {
      val a = add(x, attention(l, rmsNorm(x, l.inNorm, eps), n, d.asInstanceOf[KvCache]))
      rmsNorm(add(a, mlp(l, rmsNorm(a, l.postNorm, eps), n)), mtpNorm, eps)
    }
    s.release(x)
    y

  override def hiddenStates(ids: Arr, state: Model.State, all: Boolean)(using s: Scope): Arr =
    val caches = state.asInstanceOf[State].caches
    val n = ids.dim(1)
    var h = Scope(s)(reshape(embed.rows(reshape(ids, n)), 1, n, hidden))
    var i = 0
    while i < layers do
      val l = blocks(i)
      val x = h
      h = Scope(s) {
        val normed = rmsNorm(x, l.inNorm, eps)
        val r = caches(i) match
          case c: KvCache => attention(l, normed, n, c)
          case st: LinearState => linearAttention(l, normed, n, st)
        val a = add(x, r)
        val out = add(a, mlp(l, rmsNorm(a, l.postNorm, eps), n))
        if hook == null then out else hook.nn.after(i, out)
      }
      s.release(x)
      i += 1
    Scope(s) {
      val last = if n == 1 || all then h else slice(h, Seq(0, n - 1, 0), Seq(1, n, hidden))
      rmsNorm(last, norm, eps)
    }

  /** the hidden state's sum and sum of squares at the last position after each of the first `count` layers: a
   * comparison with another implementation */
  private[llm] def probe(ids: Arr, count: Int)(using s: Scope): Vector[(Float, Float)] =
    val caches = newState().caches
    val n = ids.dim(1)
    var h = reshape(embed.rows(reshape(ids, n)), 1, n, hidden)
    (0 until count).toVector.map { i =>
      val l = blocks(i)
      val normed = rmsNorm(h, l.inNorm, eps)
      val r = caches(i) match
        case c: KvCache => attention(l, normed, n, c)
        case st: LinearState => linearAttention(l, normed, n, st)
      val a = add(h, r)
      def stat(t: Arr) =
        val last = astype(slice(t, Seq(0, n - 1, 0), Seq(1, n, t.dim(-1))), Dtype.Float32)
        (sum(reshape(last, -1), 0).eval().itemFloat, sum(reshape(multiply(last, last), -1), 0).eval().itemFloat)
      h = add(a, mlp(l, rmsNorm(a, l.postNorm, eps), n))
      stat(h)
    }

  private[llm] def counts: (Long, Long) = (hotExperts.values.map(_.hits).sum, hotExperts.values.map(_.misses).sum)
  private[llm] def times: (Long, Long) =
    (hotExperts.values.map(_.missNanos).sum, hotExperts.values.map(_.awaitNanos).sum)
  private[llm] def ahead: (Long, Long) =
    (hotExperts.values.map(_.prefetched).sum, hotExperts.values.map(_.prefetchedUsed).sum)

  /** its weights freed, and MLX's buffers kept for reuse given back: the memory free for another model */
  def close(): Unit =
    hotExperts.values.foreach(_.close())
    own.close()
    Mlx.clearCache()

object Qwen35:
  /** THE GATED DELTA RULE BY OPS (differentiable: the kernels have no gradient), a position at a time (mlx_lm's
   * `_gated_delta_step_ops`) — Qwen3.5's and Qwen4's training path; see the class's `deltaOps` */
  def deltaOps(q: Arr, k: Arr, v: Arr, g: Arr, beta: Arr, state0: Arr, n: Int, linearKeyHeads: Int,
      linearValueHeads: Int, linearKeyDim: Int)(using Scope): (Arr, Arr) =
    val r = linearValueHeads / linearKeyHeads
    val ones = floats(Array.fill(r)(1f), 1, 1, 1, r, 1)
    def heads(t: Arr) = // [1, n, Hk, Dk] → [1, n, Hv, Dk], each key head for its r value heads
      reshape(multiply(expandDims(astype(t, Dtype.Float32), 3), ones), 1, n, linearValueHeads, linearKeyDim)
    val (qh, kh, vf) = (heads(q), heads(k), astype(v, Dtype.Float32))
    val (gf, bf) = (astype(g, Dtype.Float32), astype(beta, Dtype.Float32))
    def at(t: Arr, i: Int) = reshape(slice(t, Seq(0, i, 0, 0).take(t.ndim), (Seq(1, i + 1) ++ t.shape.drop(2))),
      (1 +: t.shape.drop(2))*)
    var state = state0
    val ys = (0 until n).map { i =>
      val (qi, ki, vi) = (at(qh, i), at(kh, i), at(vf, i)) // [1, Hv, Dk], [1, Hv, Dk], [1, Hv, Dv]
      val gi = reshape(slice(gf, Seq(0, i, 0), Seq(1, i + 1, linearValueHeads)), 1, linearValueHeads, 1, 1)
      val bi = reshape(slice(bf, Seq(0, i, 0), Seq(1, i + 1, linearValueHeads)), 1, linearValueHeads, 1)
      state = multiply(state, gi)
      val mem = sum(multiply(state, expandDims(ki, 2)), -1) // [1, Hv, Dv]
      val delta = multiply(subtract(vi, mem), bi)
      state = add(state, multiply(expandDims(ki, 2), expandDims(delta, -1)))
      expandDims(sum(multiply(state, expandDims(qi, 2)), -1), 1) // [1, 1, Hv, Dv]
    }
    (astype(concatenate(ys, 1), q.dtype), state)

  /** what a hybrid model's caches hold (KV and recurrent layers) */
  def bytesOf(caches: Vector[KvCache | LinearState]): Model.Bytes =
    caches.foldLeft(Model.Bytes(0L, 0L, 0L)) {
      case (b, c: KvCache) => b + c.bytes
      case (b, l: LinearState) => b + Model.Bytes(0L, 0L, l.bytes)
    }
  private final case class Place(at: Vector[Int | LinearState.Snap], state: Qwen35#State) extends Model.Checkpoint:
    def close(): Unit =
      at.foreach { case s: LinearState.Snap => s.close(); case _ => () }
      state.stopRecording()
  /** THE GATED DELTA RULE, a step a position: for each value head, state ← state·g; kv = state·k;
   * state += k ⊗ (v − kv)·β; y = state·q. MLX's mlx_lm kernel (gated_delta.py, MIT, Apple), unmasked, scalar gate */
  private val deltaRuleSource = """
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;
        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;
        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;
        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;
        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = static_cast<float>(i_state[s_idx]);
        }
        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;
        for (int t = 0; t < T; ++t) {
          float kv_mem = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] * g_[hv_idx];
            kv_mem += state[i] * k_[s_idx];
          }
          kv_mem = simd_sum(kv_mem);
          auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];
          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] + k_[s_idx] * delta;
            out += state[i] * q_[s_idx];
          }
          out = simd_sum(out);
          if (thread_index_in_simdgroup == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }
          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          o_state[s_idx] = static_cast<StT>(state[i]);
        }
    """
  private[llm] val deltaRule = Kernel("okm_gated_delta_step", Seq("q", "k", "v", "g", "beta", "state_in", "T"),
    Seq("y", "state_out"), deltaRuleSource)

  /** MLX_SCALA_GDN=unpacked: the generic kernel everywhere (an A/B) */
  /** WHO SEES THE ROUTING: each MoE layer's chosen experts (layer, n·k ids), read as they are chosen — a probe's
   * (it waits for the GPU each layer); null: none */
  @volatile var routes: ((Int, Array[Int]) => Unit) | Null = null
  /** a decode on hot experts: the time waiting for the router's picks (the GPU) */
  @volatile var waitNanos = 0L
  /** hot experts read ahead (a guess from the next layer's router): MLX_SCALA_READ_AHEAD=0 not */
  @volatile var readAhead: Boolean = !sys.env.get("MLX_SCALA_READ_AHEAD").contains("0")
  @volatile private[llm] var packedAllowed = !sys.env.get("MLX_SCALA_GDN").contains("unpacked")

  /** THE GATED DELTA RULE, Dk = 128: eight value rows packed in a SIMD-group, four lanes a row, each lane 32 state
   * elements in registers; the reductions in the generic kernel's order, so the numbers are its numbers. MLX's
   * mlx_lm (gated_delta.py, `_make_gated_delta_packed_kernel`, MIT, Apple) */
  private val deltaRulePackedSource = """
        constexpr int lanes_per_row = 4;
        constexpr int rows_per_simdgroup = 32 / lanes_per_row;
        constexpr int values_per_lane = Dk / lanes_per_row;
        constexpr int partials_per_lane = values_per_lane / 4;
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        auto lane = thread_index_in_simdgroup;
        auto row_in_simdgroup = lane / lanes_per_row;
        auto lane_in_row = lane & (lanes_per_row - 1);
        auto row_group = thread_position_in_grid.y;
        auto dv_idx = row_group * rows_per_simdgroup + row_in_simdgroup;
        auto q_ = q + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
        auto k_ = k + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
        auto v_ = v + (b_idx * T * Hv + hv_idx) * Dv;
        y += (b_idx * T * Hv + hv_idx) * Dv;
        auto i_state = state_in + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
        float state[values_per_lane];
        for (int i = 0; i < values_per_lane; ++i) {
          state[i] = static_cast<float>(i_state[i]);
        }
        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;
        for (int t = 0; t < T; ++t) {
          float gt = static_cast<float>(g_[hv_idx]);
          float part[partials_per_lane];
          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] * gt;
              acc += state[e] * static_cast<float>(k_[e]);
            }
            part[pb] = acc;
          }
          float kv_mem =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          kv_mem += simd_shuffle_xor(kv_mem, 1);
          kv_mem += simd_shuffle_xor(kv_mem, 2);
          auto delta =
              (static_cast<float>(v_[dv_idx]) - kv_mem) *
              static_cast<float>(beta_[hv_idx]);
          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] + static_cast<float>(k_[e]) * delta;
              acc += state[e] * static_cast<float>(q_[e]);
            }
            part[pb] = acc;
          }
          float out =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          out += simd_shuffle_xor(out, 1);
          out += simd_shuffle_xor(out, 2);
          if (lane_in_row == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }
          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }
        for (int i = 0; i < values_per_lane; ++i) {
          o_state[i] = static_cast<StT>(state[i]);
        }
    """
  private[llm] val deltaRulePacked = Kernel("okm_gated_delta_step_packed",
    Seq("q", "k", "v", "g", "beta", "state_in", "T"), Seq("y", "state_out"), deltaRulePackedSource)

  /** THE SAME, EACH STEP'S STATE KEPT too: `steps` [B, T, Hv, Dv, Dk], the state after each position — guesses
   * checked, a recurrent state goes back to any of them (not the pass computed again) */
  private val marker = "          q_ += Hk * Dk;"
  private[llm] val deltaRuleSteps = Kernel("okm_gated_delta_step_steps",
    Seq("q", "k", "v", "g", "beta", "state_in", "T"), Seq("y", "state_out", "steps"),
    deltaRuleSource.replace(marker, """          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            steps[(((b_idx * T + t) * Hv + hv_idx) * Dv + dv_idx) * Dk + s_idx] = state[i];
          }
""" + marker))
  private[llm] val deltaRulePackedSteps = Kernel("okm_gated_delta_step_packed_steps",
    Seq("q", "k", "v", "g", "beta", "state_in", "T"), Seq("y", "state_out", "steps"),
    deltaRulePackedSource.replace(marker, """          for (int i = 0; i < values_per_lane; ++i) {
            steps[(((b_idx * T + t) * Hv + hv_idx) * Dv + dv_idx) * Dk + lane_in_row * values_per_lane + i] =
                state[i];
          }
""" + marker))

  /** the model in a directory: config.json and its shards — the language model's weights alone (not the vision
   * tower's; the multi-token predictor's from its pack, `Mtp`, when there is one) */
  /** `expertSlots` > 0, fewer than its experts: a mixture of experts' hot ones alone in memory, that many a layer
   * (`ExpertCache`), the rest read from the files as picked */
  /** under the machine's guards as `Model.load` (`BigModel`; MLX's cache bounded) */
  def load(dir: Path, mapped: Boolean = SafeTensors.mappedByDefault,
      inPlace: Boolean = SafeTensors.alignInPlace, expertSlots: Int = 0, mtp: Boolean = true): Qwen35 =
    BigModel.loading(dir, dir.toString) {
      Mlx.init(); Mlx.defaultCacheLimit(); loadBare(dir, mapped, inPlace, expertSlots, mtp)
    }

  private[llm] def loadBare(dir: Path, mapped: Boolean, inPlace: Boolean, expertSlots: Int, mtp: Boolean): Qwen35 =
    Mlx.init()
    val base = Qwen35Config(Json.fromText(Files.readString(dir.resolve("config.json"))))
    val own = new Scope
    given Scope = own
    val hot = expertSlots > 0 && base.experts > expertSlots
    require(!hot || mapped, "hot experts need the weights mapped")
    // the experts mapped cold: their pages read only as a prompt's pass uses them
    val expertTensor = (k: String) => hot && k.contains(".mlp.switch_mlp.")
    val shards = SafeTensors.shards(dir)
    val all = shards.flatMap(SafeTensors.load(_, mapped, inPlace, expertTensor)).toMap
    val (trunk, drop) = all.partition((k, _) => k.startsWith("language_model.") && !k.contains(".mtp."))
    drop.values.foreach(own.release)
    // the draft layer's pack, when there is one (`Mtp`): read whole, its quantization as the model's layer 0
    val pack = Mtp.path(dir)
    val mtpWeights = if mtp && Files.exists(pack) then Mlx.loadSafetensors(pack.toString) else Map.empty[String, Arr]
    val keep = trunk ++ mtpWeights
    val config = base.copy(quantized = base.quantized ++ Mtp.overrides(mtpWeights.keys, base))
    evalAll(keep.values.toSeq)
    // the caches of `n` hot experts a layer, made now or later (`reslot`): the experts' places in the files — a
    // mixture of experts mapped alone (its pages the file's, the caches read from it)
    def hotFor(n: Int): Map[String, ExpertCache] =
      if !mapped || config.experts <= 0 || n <= 0 || n >= config.experts then Map.empty
      else
        val where = shards.flatMap(SafeTensors.locate(_, inPlace)).toMap
        (0 until config.layers).map { i =>
          val prefix = s"language_model.model.layers.$i.mlp.switch_mlp"
          val parts = for m <- Vector("gate_proj", "up_proj", "down_proj"); t <- Vector("weight", "scales", "biases")
            yield where(s"$prefix.$m.$t")
          prefix -> ExpertCache(n, config.experts, parts, own)
        }.toMap
    new Qwen35(config, keep, own, if hot then hotFor(expertSlots) else Map.empty, hotFor)

  /** a decode on hot experts, all layers: (nanos reading misses, nanos waiting for reads ahead) */
  def expertTimes(m: Model): (Long, Long) = m match
    case q: Qwen35 => q.times
    case _ => (0L, 0L)

  /** the reads ahead, all layers: (experts read ahead, of the guesses picked) */
  def expertsAhead(m: Model): (Long, Long) = m match
    case q: Qwen35 => q.ahead
    case _ => (0L, 0L)

  /** the hot experts' counts, all layers: (hits, misses) */
  def expertCounts(m: Model): (Long, Long) = m match
    case q: Qwen35 => q.counts
    case _ => (0L, 0L)
