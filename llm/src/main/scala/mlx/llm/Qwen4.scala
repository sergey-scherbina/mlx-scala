package mlx.llm

import okay.effects.json.Json

import java.nio.file.{Files, Path}
import mlx.*
import mlx.Mlx.*

/** Qwen4-35B-A3B's shape (config.json's text_config, model_type qwen4_moe): as Qwen3.5's — linear (Gated DeltaNet)
 * layers and full attention every `interval`-th — a residual of `hcCount` streams mixed by hyper-connections, the
 * full attention's sparse selection (the indexer), a per-layer embedding (PLE) from an n-gram table, a mixture of
 * experts. As mlx_vlm's qwen4_exp computes it (SPRINT.md) */
final case class Qwen4Config(
    hidden: Int, layers: Int, vocab: Int, layerTypes: Vector[String], eps: Float,
    heads: Int, kvHeads: Int, headDim: Int, ropeDims: Int, ropeTheta: Float,
    linearKeyHeads: Int, linearValueHeads: Int, linearKeyDim: Int, linearValueDim: Int, convKernel: Int,
    experts: Int, expertsPerToken: Int, expertDim: Int, sharedExpertDim: Int,
    hcCount: Int, hcLowrank: Int,
    indexerHeads: Int, indexerKvHeads: Int, indexerHeadDim: Int, indexerBudget: Int, indexerCompress: Int,
    pleLayers: Vector[Int], pleDim: Int, pleConvKernel: Int, ngramSize: Int, headsPerNgram: Int,
    ngramShards: Int, ngramVocabBase: Long, vocabDivisor: Int, eos: Vector[Int],
    groupSize: Int, bits: Int, quantized: Map[String, (Int, Int)]):
  def linear(i: Int): Boolean = layerTypes(i) == "linear_attention"
  /** the layers (0-based) that have a PLE: the config lists them 1-based */
  def hasPle(i: Int): Boolean = pleLayers.contains(i + 1)

object Qwen4Config:
  def apply(json: Json): Qwen4Config =
    val t = json.field("text_config").getOrElse(json)
    val rope = t.field("rope_parameters").getOrElse(t)
    val q = json("quantization")
    val overrides = q.record.collect { case (k, o: Json.Obj) => k -> (o("group_size").int, o("bits").int) }.toMap
    val headDim = t("head_dim").int
    val partial = rope.field("partial_rotary_factor").orElse(t.field("partial_rotary_factor")).map(_.double)
      .getOrElse(0.25)
    def int(k: String, d: Int) = t.field(k).map(_.int).getOrElse(d)
    val eos = json.field("eos_token_id").orElse(t.field("eos_token_id"))
      .map(v => scala.util.Try(v.list.map(_.int).toVector).getOrElse(Vector(v.int))).getOrElse(Vector.empty)
    Qwen4Config(t("hidden_size").int, t("num_hidden_layers").int, t("vocab_size").int,
      t("layer_types").list.map(_.string).toVector, t("rms_norm_eps").double.toFloat,
      t("num_attention_heads").int, t("num_key_value_heads").int, headDim, (headDim * partial).toInt,
      rope.field("rope_theta").orElse(t.field("rope_theta")).map(_.double).getOrElse(1e7).toFloat,
      t("linear_num_key_heads").int, t("linear_num_value_heads").int, t("linear_key_head_dim").int,
      t("linear_value_head_dim").int, int("linear_conv_kernel_dim", 4),
      t("num_experts").int, t("num_experts_per_tok").int, t("moe_intermediate_size").int,
      t("shared_expert_intermediate_size").int, int("hc_count", 4), t("hc_lowrank").int,
      int("indexer_n_heads", 4), int("indexer_kv_heads", 1), int("indexer_head_dim", 256),
      int("indexer_budget", 2048), int("indexer_compress_ratio", 4),
      t.field("ple_layer_ids").map(_.list.map(_.int).toVector).getOrElse(Vector.empty),
      int("ple_embed_dim", t("hidden_size").int), int("ple_conv_kernel_size", 4), int("ngram_size", 3),
      int("heads_per_ngram", 8), int("split_ngram_parts", 128),
      t.field("ngram_vocab_size_base").map(_.double.toLong).getOrElse(10000000L),
      int("make_ngram_vocab_size_divisible_by", 512), eos, q("group_size").int, q("bits").int, overrides)

/** the tensors Qwen4 reads, by name: THE LIST the loader is checked against the checkpoint's index with */
object Qwen4Names:
  val P = "language_model.model."
  /** a quantized linear's three tensors */
  private def lin(p: String): Vector[String] = Vector("weight", "scales", "biases").map(s => s"$p.$s")
  private def hc(p: String): Vector[String] =
    Vector(s"$p.hc_norm.weight") ++ lin(s"$p.input_mix_weight_down") ++ lin(s"$p.input_mix_weight_up")

  def layer(c: Qwen4Config, i: Int): Vector[String] =
    val p = s"${P}layers.$i"
    val branch =
      if c.linear(i) then
        Vector("A_log", "conv1d.weight", "dt_bias", "norm.weight").map(n => s"$p.linear_attn.$n") ++
          Vector("in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z", "out_proj").flatMap(n => lin(s"$p.linear_attn.$n"))
      else
        Vector("q_proj", "k_proj", "v_proj", "o_proj").flatMap(n => lin(s"$p.self_attn.$n")) ++
          Vector("q_norm.weight", "k_norm.weight", "indexer.k_layernorm.weight", "indexer.q_layernorm.weight")
            .map(n => s"$p.self_attn.$n") ++ lin(s"$p.self_attn.indexer.index_qk_proj")
    val mlp = Vector(s"$p.mlp.gate.weight") ++
      Vector("shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj", "shared_expert_gate",
        "switch_mlp.gate_proj", "switch_mlp.up_proj", "switch_mlp.down_proj").flatMap(n => lin(s"$p.mlp.$n"))
    val hcs = hc(s"$p.attn_hyper_connection").concat(lin(s"$p.attn_hyper_connection.block_inject_weight")) ++
      hc(s"$p.mlp_hyper_connection") ++ lin(s"$p.mlp_hyper_connection.block_inject_weight")
    branch ++ mlp ++ hcs

  /** a layer's PLE, apart from the n-gram table's shards (`ngramShards`) */
  def ple(c: Qwen4Config, i: Int): Vector[String] =
    val p = s"${P}layers.$i.ple"
    Vector("conv1d.weight", "norm_conv.weight", "norm_key.weight", "norm_query.weight",
      "ple_embedding.layer_multipliers", "ple_embedding.ngram_embedding.weight_scale",
      "ple_embedding.ngram_heads_offsets", "ple_embedding.ngram_heads_vocab_sizes").map(n => s"$p.$n") ++
      lin(s"$p.key_proj") ++ lin(s"$p.value_proj")

  def shards(c: Qwen4Config, i: Int): Vector[String] =
    (0 until c.ngramShards).flatMap(s => lin(s"${P}layers.$i.ple.ple_embedding.ngram_embedding.shards.$s")).toVector

  /** all the trunk's tensors: the layers', the PLE's (small ones), the embedding, the head, the final mixer */
  def trunk(c: Qwen4Config): Vector[String] =
    lin(s"${P}embed_tokens") ++ lin("language_model.lm_head") ++ hc(s"${P}hyper_connection_mixer") ++
      (0 until c.layers).flatMap(i => layer(c, i) ++ (if c.hasPle(i) then ple(c, i) else Vector.empty))

  /** the n-gram tables' tensors: kept on the disk, read by rows */
  def tables(c: Qwen4Config): Vector[String] =
    (0 until c.layers).filter(c.hasPle).flatMap(i => shards(c, i)).toVector

object Qwen4:
  /** whether a checkpoint is Qwen4's: its model_type */
  def is(dir: Path): Boolean =
    val f = dir.resolve("config.json")
    Files.exists(f) && Json.fromText(Files.readString(f)).field("model_type").exists(_.string == "qwen4_moe")

/** Qwen4-35B-A3B on MLX, in the pieces SPRINT.md checks one by one against mlx_vlm's qwen4_exp: the residual a
 * stream of `hcCount` copies mixed by hyper-connections, a layer = (attention or linear) then the experts, each
 * behind its own mixing; after the last layer a mixer, no final norm. What is not here yet: the full attention
 * (indexer), the PLE */
final class Qwen4 private[llm] (val config: Qwen4Config, weights: Map[String, Arr], own: Scope):
  import config.*
  import Qwen4Names.P
  private def w(name: String): Arr = weights.getOrElse(name, sys.error(s"no weight $name"))
  private def lin(prefix: String): QLinear =
    val (gs, b) = quantized.getOrElse(prefix, (groupSize, bits))
    QLinear(w(s"$prefix.weight"), w(s"$prefix.scales"), w(s"$prefix.biases"), gs, b)

  private val embed = lin(s"${P}embed_tokens")
  private val lmHead = lin("language_model.lm_head")
  private val streamDim = hcCount * hidden
  private val keyDim = linearKeyHeads * linearKeyDim
  private val valueDim = linearValueHeads * linearValueDim
  private val convDim = keyDim * 2 + valueDim
  private val inv = (1.0 / math.sqrt(linearKeyDim)).toFloat
  private val scaleCache = scala.collection.mutable.HashMap.empty[Dtype, (Arr, Arr)]
  private def scales(dt: Dtype): (Arr, Arr) = scaleCache.getOrElseUpdate(dt, {
    given Scope = own
    (astype(scalar(inv * inv), dt).eval(), astype(scalar(inv), dt).eval())
  })
  private val plusOne = scala.collection.mutable.HashMap.empty[String, Arr]
  /** a norm's weight as the model has it: the checkpoint's is centred, the scale is 1 + w (float32) */
  private def centred(name: String): Arr = plusOne.getOrElseUpdate(name, {
    given Scope = own
    add(astype(w(name), Dtype.Float32), scalar(1f)).eval()
  })

  /** A HYPER-CONNECTION: the streams [1, n, hc·H] normed per stream (weights centred), a branch's input = the
   * streams' mean weighted by a gate computed from them (down, silu(·/hc), up, sigmoid), and — with `combine` —
   * the weights the branch's output goes back into the streams with (2·sigmoid(inject(normed)/hc)) */
  private final class Hyper(prefix: String, combine: Boolean):
    private val norm = centred(s"$prefix.hc_norm.weight")
    private val down = lin(s"$prefix.input_mix_weight_down")
    private val up = lin(s"$prefix.input_mix_weight_up")
    private val inject: QLinear | Null = if combine then lin(s"$prefix.block_inject_weight") else null
    def apply(x: Arr)(using Scope): (Arr, Arr | Null) =
      val n = x.dim(1)
      val normed = astype(multiply(rmsNorm(reshape(astype(x, Dtype.Float32), 1, n, hcCount, hidden), none, eps),
        reshape(norm, hcCount, hidden)), x.dtype)
      val flat = reshape(normed, 1, n, streamDim)
      val four = astype(scalar(hcCount.toFloat), x.dtype)
      val mix = sigmoid(up(silu(divide(down(flat), four))))
      val mixed = multiply(sum(multiply(reshape(mix, 1, n, hcCount, hidden), normed), -2),
        astype(scalar(1f / hcCount), x.dtype))
      val gate = if inject == null then null
        else multiply(sigmoid(divide(inject.nn(flat), four)), astype(scalar(2f), x.dtype))
      (mixed, gate)

  /** the branch's output [1, n, H] back into the streams [1, n, hc·H]: x + branch · gate, per stream */
  private def back(x: Arr, branch: Arr, gate: Arr)(using Scope): Arr =
    val n = x.dim(1)
    add(x, reshape(multiply(expandDims(branch, -2), expandDims(gate, -1)), 1, n, streamDim))

  private final class Layer(val i: Int):
    private val p = s"${P}layers.$i"
    val linear: Boolean = config.linear(i)
    val attnHyper = Hyper(s"$p.attn_hyper_connection", true)
    val mlpHyper = Hyper(s"$p.mlp_hyper_connection", true)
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
    // the mixture of experts
    val router: Arr = w(s"$p.mlp.gate.weight")
    val sharedGate: QLinear = lin(s"$p.mlp.shared_expert.gate_proj")
    val sharedUp: QLinear = lin(s"$p.mlp.shared_expert.up_proj")
    val sharedDown: QLinear = lin(s"$p.mlp.shared_expert.down_proj")
    val sharedRouter: QLinear = lin(s"$p.mlp.shared_expert_gate")
    private type Q = (Arr, Arr, Arr, Int, Int)
    private def q(n: String): Q =
      val pre = s"$p.mlp.switch_mlp.$n"
      val (gs, bt) = quantized.getOrElse(pre, (groupSize, bits))
      (w(s"$pre.weight"), w(s"$pre.scales"), w(s"$pre.biases"), gs, bt)
    val experts: (Q, Q, Q) = (q("gate_proj"), q("up_proj"), q("down_proj"))

  private val blocks = Vector.tabulate(layers)(Layer(_))
  private val mixer = Hyper(s"${P}hyper_connection_mixer", false)

  /** the experts' mixture on x [1, n, H] */
  private def moe(l: Layer, x: Arr)(using Scope): Arr =
    val n = x.dim(1)
    val gates = softmax(matmul(x, transpose(l.router, 1, 0)), -1)
    val inds = slice(argpartition(gates, experts - expertsPerToken, -1), Seq(0, 0, experts - expertsPerToken),
      Seq(1, n, experts))
    val s0 = takeAlong(gates, inds, -1)
    val scores = divide(s0, sum(s0, -1, keepdims = true))
    def glu(v: Arr, idx: Arr, sorted: Boolean) =
      def at(t: (Arr, Arr, Arr, Int, Int), u: Arr) = gatherQmm(u, t._1, t._2, t._3, idx, transpose = true, t._4, t._5, sorted)
      at(l.experts._3, swiglu(at(l.experts._1, v), at(l.experts._2, v)))
    val xe = expandDims(expandDims(x, -2), -2)
    val k = expertsPerToken
    val y =
      if n * k < 64 then squeeze(glu(xe, inds, sorted = false), -2)
      else
        val flat = reshape(inds, n * k)
        val order = argsort(flat, 0)
        val inverse = argsort(order, 0)
        val rows = take(reshape(xe, n, 1, x.dim(-1)), floorDivide(order, astype(int(k), order.dtype)), 0)
        val sortedY = glu(rows, take(flat, order, 0), sorted = true)
        squeeze(reshape(take(sortedY, inverse, 0), 1, n, k, 1, sortedY.dim(-1)), -2)
    val mixed = sum(multiply(y, expandDims(astype(scores, y.dtype), -1)), -2)
    val shared = l.sharedDown(swiglu(l.sharedGate(x), l.sharedUp(x)))
    add(mixed, multiply(sigmoid(l.sharedRouter(x)), shared))

  /** a linear layer on x [1, n, H], its state moved on: Gated DeltaNet as Qwen3.5's, its output gate a sigmoid and
   * its norm weight plain */
  private def linearAttention(l: Layer, x: Arr, st: LinearState)(using Scope): Arr =
    val n = x.dim(1)
    val dt = x.dtype
    val qkv = l.qkv(x)
    val z = reshape(l.z(x), 1, n, linearValueHeads, linearValueDim)
    val beta = sigmoid(l.b(x))
    val g = computeG(l.aLog, l.a(x), l.dtBias)
    val past = if st.conv == null then zeros(Seq(1, convKernel - 1, convDim), dt) else st.conv.nn
    val input = concatenate(Seq(past, qkv), 1)
    val keep = contiguous(slice(input, Seq(0, n, 0), Seq(1, n + convKernel - 1, convDim)))
    val conv = silu(conv1d(input, l.conv, groups = convDim))
    def part(from: Int, to: Int, h: Int, d: Int) = reshape(slice(conv, Seq(0, 0, from), Seq(1, n, to)), 1, n, h, d)
    val (invSq, invOne) = scales(dt)
    def scaled(t: Arr, c: Arr) = multiply(rmsNorm(t, Mlx.none, 1e-6f * inv * inv), c)
    val q = scaled(part(0, keyDim, linearKeyHeads, linearKeyDim), invSq)
    val k = scaled(part(keyDim, 2 * keyDim, linearKeyHeads, linearKeyDim), invOne)
    val v = part(2 * keyDim, convDim, linearValueHeads, linearValueDim)
    val state = if st.state == null then zeros(Seq(1, linearValueHeads, linearValueDim, linearKeyDim), Dtype.Float32)
      else st.state.nn
    require(linearKeyDim == 128 && linearValueDim % 8 == 0, "the packed delta-rule kernel: Dk 128")
    val stateShape = Seq(1, linearValueHeads, linearValueDim, linearKeyDim)
    val outs = Qwen35.deltaRulePacked(Seq(q, k, v, g, beta, state, int(n)),
      Seq(Seq(1, n, linearValueHeads, linearValueDim), stateShape), Seq(dt, Dtype.Float32),
      (32, linearValueDim / 8, linearValueHeads), (32, 2, 1), Seq("InT" -> dt, "StT" -> Dtype.Float32,
      "Dk" -> linearKeyDim, "Dv" -> linearValueDim, "Hk" -> linearKeyHeads, "Hv" -> linearValueHeads))
    st.keep(keep, outs(1))
    val y = outs(0)
    // the gated norm, in float32: norm(y) · sigmoid(z)
    val gated = astype(multiply(astype(rmsNorm(y, l.gNorm, eps), Dtype.Float32), sigmoid(astype(z, Dtype.Float32))), dt)
    l.out(reshape(gated, 1, n, valueDim))

  /** the streams [1, n, hc·H] of ids [1, n]: the embedding, tiled */
  def embedStreams(ids: Arr)(using Scope): Arr =
    val e = reshape(embed.rows(reshape(ids, ids.dim(1))), 1, ids.dim(1), hidden)
    concatenate(Seq.fill(hcCount)(e), -1)

  /** the layer i's output on the streams (linear layers only so far), its state moved on */
  def layer(i: Int, x: Arr, st: LinearState)(using Scope): Arr =
    val l = blocks(i)
    require(l.linear, s"layer $i: full attention is not ported yet")
    val (mixed, gate) = l.attnHyper(x)
    val a = back(x, linearAttention(l, mixed, st), gate.nn)
    val (mixed2, gate2) = l.mlpHyper(a)
    back(a, moe(l, mixed2), gate2.nn)

  def close(): Unit = own.close()

object Qwen4Load:
  /** the weights of the trunk, mapped: the n-gram tables, the vision tower and the MTP head left unread */
  def apply(dir: Path, mapped: Boolean = true): Qwen4 =
    Mlx.init()
    val config = Qwen4Config(Json.fromText(Files.readString(dir.resolve("config.json"))))
    val own = new Scope
    given Scope = own
    val want = Qwen4Names.trunk(config).toSet
    val all = SafeTensors.shards(dir).flatMap(SafeTensors.load(_, mapped, SafeTensors.alignInPlace)).toMap
    val (trunk, rest) = all.partition((k, _) => want(k))
    rest.values.foreach(own.release)
    evalAll(trunk.values.toSeq)
    Qwen4(config, trunk, own)
