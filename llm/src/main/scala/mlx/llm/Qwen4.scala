package mlx.llm

import okay.effects.json.Json

import java.nio.file.{Files, Path}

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
