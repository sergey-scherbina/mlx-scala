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
    ngramShards: Int, ngramVocabBase: Long, vocabDivisor: Int, eos: Vector[Int], ngramEos: Int,
    groupSize: Int, bits: Int, quantized: Map[String, (Int, Int)], mrope: Vector[Int] = Vector.empty):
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
      int("make_ngram_vocab_size_divisible_by", 512), eos,
      t.field("eos_token_id").map(v => scala.util.Try(v.list.head.int).getOrElse(v.int)).getOrElse(eos.head),
      q("group_size").int, q("bits").int, overrides,
      rope.field("mrope_section").map(_.list.map(_.int).toVector).getOrElse(Vector.empty))

/** the tensors Qwen4 reads, by name: THE LIST the loader is checked against the checkpoint's index with */
object Qwen4Names:
  val P = "language_model.model."
  /** a quantized linear's three tensors */
  private def lin(p: String): Vector[String] = Vector("weight", "scales", "biases").map(s => s"$p.$s")
  private def hc(p: String): Vector[String] =
    Vector(s"$p.hc_norm.weight") ++ lin(s"$p.input_mix_weight_down") ++ lin(s"$p.input_mix_weight_up")

  def layer(c: Qwen4Config, i: Int): Vector[String] = layerAt(s"${P}layers.$i", c.linear(i))

  /** the draft layer's tensors (MTP): the fusion's two projections and norms, one full attention layer, a mixer */
  def mtp(c: Qwen4Config): Vector[String] =
    lin("mtp.fc_embedding") ++ lin("mtp.fc_hidden") ++
      Vector("mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight") ++ hc("mtp.hyper_connection_mixer") ++
      layerAt("mtp.layers.0", false)

  private def layerAt(p: String, linear: Boolean): Vector[String] =
    val branch =
      if linear then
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

/** THE N-GRAM TABLE'S ROWS: which rows of the table a token history asks for, on the host in exact 64-bit arithmetic
 * (mlx_vlm's `Qwen4ExpNGramEmbedding`): the history's tokens shifted (not across an eos), mixed by multipliers
 * (splitmix64 of a seed) with xor, reduced by each head's prime and moved by its offset */
object NGram:
  private val Gamma = 0x9E3779B97F4A7C15L
  private def splitmix64(v0: Long): Long =
    var v = v0 + Gamma
    v = (v ^ (v >>> 30)) * 0xBF58476D1CE4E5B9L
    v = (v ^ (v >>> 27)) * 0x94D049BB133111EBL
    v ^ (v >>> 31)

  def multipliers(unigramVocab: Int, ngramSize: Int, pleIndex: Int, seed: Int): Array[Long] =
    val half = math.max(1L, (Long.MaxValue / math.max(unigramVocab, 1)) / 2)
    val base = seed + 10007L * pleIndex
    Array.tabulate(ngramSize)(i => 2 * java.lang.Long.remainderUnsigned(splitmix64(base + Gamma * (i + 1)), half) + 1)

  private def isPrime(v: Long): Boolean =
    if v < 2 then false
    else if v % 2 == 0 then v == 2
    else
      var d = 3L
      while d * d <= v do { if v % d == 0 then return false; d += 2 }
      true

  private def nthPrimeAfter(start: Long, count: Int): Long =
    var prime = start
    for _ <- 0 until count do
      prime += 1
      while !isPrime(prime) do prime += 1
    prime

  /** each head's table size (a prime) and its first row */
  def heads(c: Qwen4Config, pleIndex: Int): (Array[Long], Array[Long]) =
    val n = (c.ngramSize - 1) * c.headsPerNgram
    primes.getOrElseUpdate((c.ngramVocabBase, n, pleIndex), headsOf(c, pleIndex, n))
  // found once: asked for at each step
  private val primes = scala.collection.concurrent.TrieMap.empty[(Any, Int, Int), (Array[Long], Array[Long])]
  private def headsOf(c: Qwen4Config, pleIndex: Int, n: Int): (Array[Long], Array[Long]) =
    val sizes = Array.tabulate(n)(h => nthPrimeAfter(c.ngramVocabBase - 1, pleIndex * n + h + 1))
    (sizes, sizes.scanLeft(0L)(_ + _).take(n))

  def rows(c: Qwen4Config, pleIndex: Int, previous: Array[Int], ids: Array[Int], eos: Int): Array[Array[Long]] =
    val mult = multipliers(c.vocab, c.ngramSize, pleIndex, 1234)
    val (sizes, offsets) = heads(c, pleIndex)
    val history = previous ++ ids
    val len = history.length
    // the last eos at or before each position
    val lastEos = Array.ofDim[Int](len)
    var run = -1
    for p <- 0 until len do { if history(p) == eos then run = p; lastEos(p) = run }
    def shifted(shift: Int): Array[Long] = Array.tabulate(len) { p =>
      if shift == 0 then history(p).toLong
      else
        val segmentStart = (if p == 0 then -1 else lastEos(p - 1)) + 1
        val source = p - shift
        if p - segmentStart >= shift && source >= 0 then history(source).toLong else eos.toLong
    }
    val sh = Array.tabulate(c.ngramSize)(shifted)
    Array.tabulate(ids.length) { j =>
      val p = len - ids.length + j
      Array.tabulate((c.ngramSize - 1) * c.headsPerNgram) { h =>
        val ngram = h / c.headsPerNgram + 2
        var mixed = sh(0)(p) * mult(0)
        for q <- 1 until ngram do mixed ^= sh(q)(p) * mult(q)
        java.lang.Math.floorMod(mixed, sizes(h)) + offsets(h)
      }
    }

object Qwen4:
  private[llm] type Q = (Arr, Arr, Arr, Int, Int)
  /** some layers' experts from another directory (`Qwen4.expertsOf`) */
  final class Others private[llm] (private[llm] val layers: Map[Int, (Q, Q, Q)], scope: Scope):
    def at: Vector[Int] = layers.keys.toVector.sorted
    private[llm] var exact: Map[Int, Picks] = Map.empty
    /** the experts of each layer that stay the model's own (none named: the whole layer is the other's) */
    def keep(own: Map[Int, Vector[Int]], experts: Int): Unit =
      exact = own.collect { case (i, es) if layers.contains(i) && es.nonEmpty => i -> Picks(es, experts)(using scope) }
    def close(): Unit = scope.close()

  /** the bits a KV cache is kept in by a snapshot (prefix cache, disk): 8 (about half the bytes), 0: as it is; the live
   * cache stays dense. MLX_SCALA_KV_SNAP_BITS */
  @volatile var kvSnapBits: Int = sys.env.get("MLX_SCALA_KV_SNAP_BITS").flatMap(_.toIntOption).getOrElse(8)
  /** the next layer's hot experts read ahead (MLX_SCALA_READ_AHEAD=0: off) */
  def readAhead: Boolean = !sys.env.get("MLX_SCALA_READ_AHEAD").contains("0")
  /** a state kept: each layer's cache (KV or linear), each PLE layer's and each indexer's */
  final class Snapshot(val snaps: Vector[KvCache.Snap | LinearState.Snap], val ple: Map[Int, PleState.Snap],
      val index: Map[Int, IndexState.Snap], owner: Scope | Null = null,
      val places: Vector[Span] = Vector.empty) extends Model.Snapshot:
    val bytes: Long = snaps.map { case k: KvCache.Snap => k.bytes; case l: LinearState.Snap => l.bytes }.sum +
      ple.values.map(_.bytes).sum + index.values.map(_.bytes).sum
    override def kvSnaps: Vector[KvCache.Snap] = snaps.collect { case k: KvCache.Snap => k }
    def close(): Unit =
      snaps.foreach { case k: KvCache.Snap => k.close(); case l: LinearState.Snap => l.close() }
      ple.values.foreach(_.close())
      index.values.foreach(_.close())
      if owner != null then owner.nn.close()
    def tensors(using Scope): Vector[(String, Arr)] =
      snaps.zipWithIndex.flatMap {
        case (k: KvCache.Snap, i) => k.tensors(i)
        case (l: LinearState.Snap, i) => l.tensors(i)
      } ++ ple.toVector.flatMap((i, p) => Option(p.window).map(w => s"$i.ple.window" -> w.nn)) ++
        index.toVector.flatMap((i, x) => Option(x.raw).map(r => s"$i.idx.raw" -> r.nn) ++
          Option(x.blockKeys).map(b => s"$i.idx.blocks" -> b.nn))
    def meta: Map[String, String] =
      snaps.zipWithIndex.collect { case (k: KvCache.Snap, i) => k.meta(i) }.flatten.toMap ++
        ple.map((i, p) => s"$i.ple.tokens" -> p.tokens.mkString(",")) ++
        index.map((i, x) => s"$i.idx.count" -> x.count.toString)
  /** where a state was: the KV caches' offsets, the linear states' snapshots; the PLE's and indexers' snapshots */
  final class Place(val at: Vector[Int | LinearState.Snap], val ple: Map[Int, PleState.Snap],
      val index: Map[Int, IndexState.Snap], state: Qwen4State) extends Model.Checkpoint:
    def close(): Unit =
      state.stopRecording()
      at.foreach { case l: LinearState.Snap => l.close(); case _ => () }
      ple.values.foreach(_.close())
      index.values.foreach(_.close())
  /** a prompt is fed in chunks of this many tokens */
  val chunk = 512
  /** the time of each stage of a layer, summed (nanoseconds), with a wait after each: `profile` on */
  @volatile var profile = false
  /** a prefill chunk past the indexer's budget attends over each query's own gathered keys (not a mask over all keys) */
  @volatile var gatherPrefill = true
  /** a prefill chunk past the indexer's budget attends in ONE fused kernel over the selected blocks (Qsa.scala), ahead
   * of the gather and the mask; MLX_SCALA_QSA=0: the gather. The gather copies each query's 2051 keys: at 40k tokens,
   * a chunk of 512, 114 ms and 4.9 GB a layer against 10 ms and none (`chunkBench`), and those gigabytes put the
   * mapped weights out of memory. As exact as the gather against float32 (`exactBench`) */
  @volatile var qsaKernel = !sys.env.get("MLX_SCALA_QSA").contains("0")
  /** A STATE KEPT BY A DECODE STEP (an indexer's raw keys and blocks, a PLE window) is started, not waited for: it hangs
   * on the whole pass so far, so a wait here, a layer and a row each, had the CPU and the GPU take turns (66% of the
   * MLX thread's time was in it). A prompt's chunk (`n` tokens) waits: with several layers in flight it holds more */
  @volatile var ahead = !sys.env.get("MLX_SCALA_AHEAD").contains("0")
  /** a pass of guesses gone back into exactly (each position's state recorded); off: the kept tokens fed again */
  @volatile var exactRewind = true
  /** the longest pass whose kept states are started, not waited for (MLX_SCALA_AHEAD_MOST): a step and its guesses are
   * 9 at most (`Session.lookupMax` and the last token), a short prompt tens or hundreds. Measured by turns on one load
   * (2027-01-01): 512 against 8 gains nothing on prompts of 16 to 1100 tokens (-5..+2 %) */
  @volatile var aheadMost: Int = sys.env.get("MLX_SCALA_AHEAD_MOST").flatMap(_.toIntOption).getOrElse(16)
  private[llm] def kept(a: Arr, n: Int): Arr = if ahead && n <= aheadMost then a.evalAsync() else a.eval()
  /** query heads of one KV head a Qsa threadgroup serves: K and V once for all of them (2 is the measured best) */
  @volatile var qsaHeads = 2
  /** a prompt's next chunk's n-gram rows read while this one is computed (MLX_SCALA_ROWS_AHEAD=0: off) */
  @volatile var rowsAhead = !sys.env.get("MLX_SCALA_ROWS_AHEAD").contains("0")
  /** the hyper-connections' norm and mix as one kernel each (`HyperKernels`); MLX_SCALA_HYPER=0: MLX's operations */
  @volatile var fusedHyper = !sys.env.get("MLX_SCALA_HYPER").contains("0")
  /** A HYPER-CONNECTION IN FIVE KERNELS (with `fusedHyper`): the low-rank projection and the injection one product
   * (their weights side by side, where quantized alike), its elementwise rest one kernel, the branch back one —
   * a decode step is ~5000 small kernels, their encoding the CPU's time (MLX_SCALA_LOW=0: as before) */
  @volatile var fusedLow = !sys.env.get("MLX_SCALA_LOW").contains("0")
  /** a decode pass's end started, not waited for (MLX_SCALA_END_AHEAD=1; off: no gain seen yet, a shared GPU) */
  @volatile var endAhead = sys.env.get("MLX_SCALA_END_AHEAD").contains("1")
  /** projections of one input as one product (their weights side by side, a copy): a linear layer's four, an
   * attention's four, the shared expert's three (MLX_SCALA_PROJ=0: each its own) */
  @volatile var fusedProj = !sys.env.get("MLX_SCALA_PROJ").contains("0")
  /** the copies `fusedProj` and `fusedLow` make (1.3 GB) let go while a prompt is read at this depth or deeper, the
   * room its context's (`SideBySide`; MLX_SCALA_COPIES_DEEP; 0: always held) */
  @volatile var copiesDeep: Int = sys.env.get("MLX_SCALA_COPIES_DEEP").flatMap(_.toIntOption).getOrElse(49152)
  /** with `fusedProj`, a linear layer's step of at most 16 positions in four kernels (`DecodeKernels.prep`, the delta
   * rule, `gated`, the output), not ~35 (MLX_SCALA_DELTA=0: MLX's operations) */
  @volatile var fusedDelta = !sys.env.get("MLX_SCALA_DELTA").contains("0")
  /** `fusedDelta` in a batch's round too, each row's own part in its kernels (MLX_SCALA_ROWS=0: MLX's operations).
   * Live by turns (2027-01-01): two answers 97 -> 101 tok/s, four 133 -> 137 */
  @volatile var fusedRows = !sys.env.get("MLX_SCALA_ROWS").contains("0")
  /** the longest pass `fusedDelta` and `fusedMoeEnd` take (MLX_SCALA_FUSED_MOST; 16: a decode's passes alone, a
   * prompt's chunk by MLX's operations) */
  @volatile var fusedMost: Int = sys.env.get("MLX_SCALA_FUSED_MOST").flatMap(_.toIntOption).getOrElse(16)
  /** the mixture's end (weights normalised, summed, the shared expert gated in) one kernel
   * (MLX_SCALA_MOE_END=0: MLX's operations) */
  @volatile var fusedMoeEnd = !sys.env.get("MLX_SCALA_MOE_END").contains("0")
  /** with `fusedLow`, the attention's branch back into the streams and the experts' hyper-connection's norm one
   * kernel (`HyperKernels.backNorm`: the same numbers); MLX_SCALA_BACK_NORM=0: two */
  @volatile var fusedBackNorm = !sys.env.get("MLX_SCALA_BACK_NORM").contains("0")
  /** a step's expert picks (softmax, top k, their gates) one kernel (`DecodeKernels.route`) where nothing reweighs
   * them (no pruning, bias or favour); MLX_SCALA_ROUTE=0: MLX's operations */
  @volatile var fusedRoute = !sys.env.get("MLX_SCALA_ROUTE").contains("0")
  /** queries per gathered group */
  val gatherGroup = 128
  /** the picks of each layer's experts counted over every pass (prefill and decode), `[layer][expert]` — for choosing
   * experts to prune; null: not counting (a counting pass waits for the picks on the host) */
  @volatile var routingCounts: Array[Array[Long]] | Null = null
  val spent = scala.collection.mutable.LinkedHashMap.empty[String, Long]
  /** the arrays each stage made (`Scope.made`), beside its time */
  val made = scala.collection.mutable.LinkedHashMap.empty[String, Long]
  /** whether a checkpoint is Qwen4's: its model_type */
  def is(dir: Path): Boolean =
    val f = dir.resolve("config.json")
    Files.exists(f) && Json.fromText(Files.readString(f)).field("model_type").exists(_.string == "qwen4_moe")

/** a PLE layer's state between steps: the last tokens of the history (the n-gram's context) and the short
 * convolution's window (its last inputs) */
final class PleState(history: Array[Int]):
  val scope = new Scope
  /** this session's PLE rows learned (`PleRows`, an adapter asked by one request): row -> its change, added as it
   * is read; null: the model's own (`Qwen4.pleChanges`) */
  @volatile var changes: java.util.Map[Long, Array[Float]] | Null = null
  var tokens: Array[Int] = history
  var window: Arr | Null = null
  /** guesses being checked: a pass keeps its inputs, to go back to after any of its positions (`backTo`) */
  var recording = false
  private var input: Arr | Null = null
  private var before, ids = Array.empty[Int]
  /** a pass over `ids` after the tokens `before`; `input`: the window before it and the pass's own positions */
  def record(before: Array[Int], ids: Array[Int], input: Arr): Unit =
    forget()
    this.before = before
    this.ids = ids
    this.input = input.moveTo(scope)
  def recorded: Boolean = input != null
  /** back to after `keep` of the pass's positions */
  def backTo(keep: Int): Unit =
    val (w0, in) = (window, input.nn)
    val width = in.dim(1) - ids.length
    window = Scope(scope)(Mlx.contiguous(Mlx.slice(in, Seq(0, keep, 0), Seq(1, keep + width, in.dim(2)))))
    tokens = (before ++ ids.take(keep)).takeRight(before.length)
    if w0 != null then scope.release(w0.nn)
    forget()
  def forget(): Unit =
    if input != null then scope.release(input.nn)
    input = null
  def bytes: Long = if window == null then 0L else window.nn.nbytes
  def snapshot(): PleState.Snap =
    val sc = new Scope
    PleState.Snap(sc, tokens, if window == null then null else window.nn.retain(sc))
  def restore(snap: PleState.Snap): Unit =
    val w0 = window
    tokens = snap.tokens
    window = if snap.window == null then null else snap.window.nn.retain(scope)
    if w0 != null then scope.release(w0.nn)
  def close(): Unit = scope.close()

object PleState:
  final class Snap(private[llm] val scope: Scope, val tokens: Array[Int], private[llm] val window: Arr | Null):
    val bytes: Long = if window == null then 0L else window.nn.shape.product * 2L
    def close(): Unit = scope.close()

/** a full-attention layer's INDEXER state: the raw index keys of every position [1, L, d], and the keys of the
 * complete blocks (mean of a block's raw keys, normed, rotated) [1, 1, B, d] — made when a context first needs them.
 * The raw keys lie as `LongKv`'s do: a history with room to spare, a prompt's chunk written in place, and a short
 * `late` tail, all a decode step makes anew; the blocks' keys lie in such a buffer too. An array another holds (a
 * snapshot's) is copied by the write, never written over: MLX writes in place only what no one else holds */
final class IndexState:
  import Mlx.*
  val scope = new Scope
  // [1, room, d], the first `used` positions held, the rest anything
  private var raw: Arr | Null = null
  private var used = 0
  private var late: Arr | Null = null
  // [1, 1, room, d], the first `count` blocks held
  private var blocks: Arr | Null = null
  private var made = 0
  /** how many blocks' keys it holds */
  def count: Int = made
  /** the sequence's pictures (its state's): the rotary positions of its tokens */
  var places: Places | Null = null
  private def held(a: Arr | Null): Int = if a == null then 0 else a.dim(1)
  private def putRaw(a: Arr | Null, n: Int): Unit =
    val old = raw
    raw = a; used = n
    if old != null && !(old eq a) then scope.release(old)
  private def putLate(a: Arr | Null): Unit =
    val old = late
    late = a
    if old != null then scope.release(old)
  private def putBlocks(a: Arr | Null, n: Int): Unit =
    val old = blocks
    blocks = a; made = n
    if old != null then scope.release(old)
  /** `fresh` after the first `n` of `old` along `axis`: written into its room, or a new buffer with room made. `old`
   * is let go here, before the write is computed (the write is then in its memory) */
  private def after(old: Arr | Null, n: Int, fresh: Arr, axis: Int)(using Scope): Arr =
    val until = n + fresh.dim(axis)
    def shape(from: Arr, len: Int) = from.shape.toSeq.updated(axis, len)
    if old == null then contiguous(fresh)
    else if old.dim(axis) >= until then
      val a = sliceUpdate(old, fresh, shape(fresh, n).zipWithIndex.map((x, i) => if i == axis then x else 0),
        shape(fresh, until))
      scope.release(old)
      a
    else
      val before = if old.dim(axis) == n then old
        else slice(old, old.shape.toSeq.map(_ => 0), shape(old, n))
      val a = concatenate(Seq(before, fresh, zeros(shape(fresh, math.min(until, LongKv.room)), fresh.dtype)), axis)
      scope.release(old)
      a
  /** the positions whose raw keys it holds */
  def length: Int = used + held(late)
  /** the raw keys [1, n, d] of the next n positions */
  def add(fresh: Arr)(using Scope): Unit =
    val n = fresh.dim(1)
    val whole = n > LongKv.few || held(late) + n > LongKv.tailMost
    val more = if late == null then fresh else concatenate(Seq(late.nn, fresh), 1)
    if whole then
      val until = used + more.dim(1)
      val old = raw
      raw = null
      putRaw(Qwen4.kept(after(old, used, more, 1), n).moveTo(scope), until)
      putLate(null)
    else putLate(Qwen4.kept(more, n).moveTo(scope))
  /** the raw keys of the positions from..until */
  def rawOf(from: Int, until: Int)(using Scope): Arr =
    val h = used
    def cut(a: Arr, f: Int, u: Int) = slice(a, Seq(0, f, 0), Seq(1, u, a.dim(2)))
    if until <= h then cut(raw.nn, from, until)
    else if from >= h then cut(late.nn, from - h, until - h)
    else concatenate(Seq(cut(raw.nn, from, h), cut(late.nn, 0, until - h)), 1)
  /** the keys [1, 1, m, d] of the next m complete blocks; `n`: the tokens of the pass they come with */
  def addBlocks(fresh: Arr, n: Int)(using Scope): Unit =
    val until = made + fresh.dim(2)
    val old = blocks
    blocks = null
    putBlocks(Qwen4.kept(after(old, made, fresh, 2), n).moveTo(scope), until)
  /** the keys of the blocks held [1, 1, count, d] */
  def blockKeys(using Scope): Arr = IndexState.first(blocks.nn, made)
  def bytes: Long = Seq(raw, late, blocks).filter(_ != null).map(_.nn.nbytes).sum
  def snapshot(): IndexState.Snap =
    val sc = new Scope
    def keep(a: Arr | Null) = if a == null then null else a.nn.retain(sc)
    IndexState.Snap(sc, keep(raw), keep(late), keep(blocks), made, used)
  def restore(snap: IndexState.Snap): Unit =
    def keep(a: Arr | Null) = if a == null then null else a.nn.retain(scope)
    putRaw(keep(snap.history), snap.used)
    putLate(keep(snap.late))
    putBlocks(keep(snap.blocks), snap.count)
  /** back to `len` positions: the raw keys past them dropped, and the blocks no longer complete (`ratio` tokens each).
   * What lies past them in the buffers is written over */
  def truncate(len: Int, ratio: Int): Unit =
    given Scope = scope
    if len <= used then
      putLate(null)
      if len == 0 then putRaw(null, 0) else used = len
    else if len < length then putLate(slice(late.nn, Seq(0, 0, 0), Seq(1, len - used, late.nn.dim(2))))
    val whole = len / ratio
    if made > whole then if whole == 0 then putBlocks(null, 0) else made = whole
  def close(): Unit = scope.close()

object IndexState:
  /** the first n of `a` [1, 1, room, d] */
  private def first(a: Arr, n: Int)(using Scope): Arr =
    if a.dim(2) == n then a else Mlx.slice(a, Seq(0, 0, 0, 0), Seq(1, 1, n, a.dim(3)))
  /** the state as it was: its buffers, `held` the raw keys and `count` the blocks they hold (none given: all) */
  final class Snap(private[llm] val scope: Scope, private[llm] val history: Arr | Null, private[llm] val late: Arr | Null,
      private[llm] val blocks: Arr | Null, val count: Int, held: Int = -1):
    private[llm] val used: Int = if held >= 0 then held else if history == null then 0 else history.dim(1)
    /** the raw keys in one array, as the files keep them */
    private[llm] def raw(using Scope): Arr | Null =
      val h = if history == null || history.dim(1) == used then history
        else Mlx.slice(history, Seq(0, 0, 0), Seq(1, used, history.dim(2)))
      if late == null then h else if h == null then late else Mlx.concatenate(Seq(h.nn, late.nn), 1)
    /** the blocks' keys without the room past them, as the files keep them */
    private[llm] def blockKeys(using Scope): Arr | Null = if blocks == null then null else first(blocks.nn, count)
    val bytes: Long = Seq(history, late, blocks).filter(_ != null).map(_.nn.shape.product * 2L).sum
    def close(): Unit = scope.close()

/** Qwen4's state: a layer's cache (linear state or KV) and each PLE and indexer layer's */
final class Qwen4State(val caches: Vector[LinearState | LongKv], val ple: Map[Int, PleState],
    val index: Map[Int, IndexState], ratio: Int) extends Model.State:
  /** its pictures: where their tokens are, their vectors until read, every token's rotary position */
  val places: Places = Places()
  index.values.foreach(_.places = places)
  /** the pictures' vectors, held until the prompt is read past them */
  private[llm] val pictures = new Scope
  def close(): Unit =
    pictures.close()
    caches.foreach { case c: LongKv => c.close(); case l: LinearState => l.close() }
    ple.values.foreach(_.close())
    index.values.foreach(_.close())
  def offset: Int = caches.collectFirst { case c: LongKv => c.offset }.getOrElse(0)
  override def bytes: Model.Bytes =
    caches.map { case c: LongKv => c.bytes; case l: LinearState => Model.Bytes(0L, 0L, l.bytes) }
      .foldLeft(Model.Bytes(0L, 0L, 0L))(_ + _) + Model.Bytes(0L, 0L, ple.values.map(_.bytes).sum + index.values.map(_.bytes).sum)
  def snapshot(): Model.Snapshot = Qwen4.Snapshot(
    caches.map { case c: LongKv => c.snapshot(); case l: LinearState => l.snapshot() },
    ple.view.mapValues(_.snapshot()).toMap, index.view.mapValues(_.snapshot()).toMap,
    places = places.spans.map(_.copy(features = null)))
  // where it is now: the KV caches' offsets, the recurrent, PLE and indexer states as they are (held: arrays do not
  // change). From here a pass of several tokens is recorded (each position's state), to go back to any of them: a
  // guess not taken costs no second pass
  def checkpoint(): Model.Checkpoint =
    caches.foreach { case l: LinearState => l.recording = true; case _ => () }
    ple.values.foreach(_.recording = true)
    Qwen4.Place(
    caches.map { case c: LongKv => c.offset; case l: LinearState => l.snapshot() },
      ple.view.mapValues(_.snapshot()).toMap, index.view.mapValues(_.snapshot()).toMap, this)
  def rewind(c: Model.Checkpoint, keep: Int): Boolean =
    val place = c.asInstanceOf[Qwen4.Place]
    val exact = Qwen4.exactRewind && keep > 0 && ple.values.forall(_.recorded) &&
      caches.forall { case l: LinearState => l.recorded; case _ => true }
    val sc = new Scope
    given Scope = sc
    caches.zip(place.at).foreach {
      case (k: LongKv, o: Int) => k.offset = if exact then o + keep else o
      case (l: LinearState, snap: LinearState.Snap) => if exact then l.backTo(keep - 1) else l.rewind(snap)
      case _ => sys.error("a checkpoint of another state")
    }
    ple.foreach((i, p) => if exact then p.backTo(keep) else p.restore(place.ple(i)))
    index.foreach((i, x) => if exact then x.truncate(offset, ratio) else x.restore(place.index(i)))
    sc.close()
    exact || keep == 0
  private[llm] def stopRecording(): Unit =
    caches.foreach { case l: LinearState => l.recording = false; l.forget(); case _ => () }
    ple.values.foreach { p => p.recording = false; p.forget() }

/** Qwen4-35B-A3B on MLX, in the pieces SPRINT.md checks one by one against mlx_vlm's qwen4_exp: the residual a
 * stream of `hcCount` copies mixed by hyper-connections, a layer = (attention or linear) then the experts, each
 * behind its own mixing; after the last layer a mixer, no final norm. What is not here yet: the full attention
 * (indexer), the PLE */
final class Qwen4 private[llm] (val config: Qwen4Config, weights: Map[String, Arr], own: Scope,
    tableFiles: Map[String, SafeTensors.Located], hotAtLoad: Map[String, ExpertCache] = Map.empty,
    hotFor: (Int, String => Boolean) => Map[String, ExpertCache] = (_, _) => Map.empty) extends Model:
  import config.*
  import Qwen4Names.P
  // THE HOT EXPERTS NOW (as Qwen35's): a layer's few picks on its `slots` hottest experts in memory, the rest read from
  // the files as picked; changed in place (`reslot`) between steps — the rest of the model and its prefixes untouched
  @volatile private var hotExperts: Map[String, ExpertCache] = hotAtLoad
  // a gradient taken now (`pleGradient`, on the MLX thread): the kernels with none give way to MLX's operations
  private var differentiable = false
  /** an index array cut off a gradient's tape (MLX has no vjp with respect to indices): while a gradient is taken
   * (`pleGradient`), its values as a constant — the router's picks and the indexer's blocks are not trained */
  private def held(a: Arr)(using Scope): Arr = if differentiable then ints(a.toInts, a.shape*) else a

  /** the hot experts a layer now; 0: all of them, mapped */
  override def expertSlots: Int = hotExperts.values.headOption.map(_.slots).getOrElse(0)
  override def hotLayers: Int = (0 until layers).count(i => hotExperts.contains(hotName(i)))
  private def hotName(layer: Int): String = s"${P}layers.$layer.mlp.switch_mlp"
  override def resident: Seq[Arr] = Model.ownWeights(weights) ++ hotExperts.values.flatMap(_.buffers)
  override def expertHits: (Long, Long) =
    (hotExperts.values.map(_.hits).sum, hotExperts.values.map(_.misses).sum)

  // THE EXPERTS PRUNED: a layer's gates multiplied by this [1, 1, experts] mask (1 kept, 0 pruned) before the picks
  @volatile private var pruneMask: Map[Int, Arr] = Map.empty
  /** the experts of each layer named dropped (`dropped(layer)`: their indices): never picked from now on — the weights
   * stay in memory (a measurement of the quality; cutting them from the files is another step) */
  def prune(dropped: Map[Int, Array[Int]]): Unit =
    given Scope = own
    pruneMask = dropped.filter(_._2.nonEmpty).map { (layer, es) =>
      val m = Array.fill(experts)(1f)
      es.foreach(m(_) = 0f)
      layer -> astype(floats(m, 1, 1, experts), Dtype.BFloat16).eval()
    }

  // THE EXPERTS SQUEEZED (a measurement, see `squeezeExperts`): a layer's three expert matrices requantized in memory
  private type Experts = ((Arr, Arr, Arr, Int, Int), (Arr, Arr, Arr, Int, Int), (Arr, Arr, Arr, Int, Int))
  @volatile private var squeezed: Map[Int, Experts] = Map.empty
  /** the experts of `layer` read back to dense and quantized again at `bits` (the same group), for the passes that run on
   * the mapped weights (a prompt, a teacher-forced run — NOT the hot cache's decode, which reads the files); `bits` 0
   * gives the layer back as it was. What `qwen4Sensitivity` measures (`Squeeze`, `Requant` write the result).
   * `planes`: the high bits of the codes there are instead (`Planes`) */
  def squeezeExperts(layer: Int, bits: Int, planes: Boolean = false): Unit =
    squeezed.get(layer).foreach { e =>
      squeezed -= layer
      Seq(e._1, e._2, e._3).foreach(t => Seq(t._1, t._2, t._3).foreach(own.release))
    }
    if bits > 0 then
      def again(t: (Arr, Arr, Arr, Int, Int)): (Arr, Arr, Arr, Int, Int) =
        val inner = new Scope
        try
          given Scope = inner
          val (w, s, b) = if planes then Planes.top(t._1, t._2, t._3, t._4, t._5, bits)
            else quantize(astype(dequantize(t._1, t._2, t._3, t._4, t._5), Dtype.BFloat16), t._4, bits)
          evalAll(Seq(w, s, b))
          (w.moveTo(own), s.moveTo(own), b.moveTo(own), t._4, bits)
        finally inner.close()
      val e = blocks(layer).experts
      squeezed = squeezed.updated(layer, (again(e._1), again(e._2), again(e._3)))

  /** THE EXPERTS OF ANOTHER DIRECTORY of this model (`Requant.experts` wrote it), the layers whose width there is not
   * this one's: mapped from its files, no memory until a pass runs on them, and then the OS's to take back.
   * What compares a squeezed model with this one where two do not fit (`Beside`) */
  def expertsOf(dir: Path): Qwen4.Others =
    val there = Qwen4Config(Json.fromText(Files.readString(dir.resolve("config.json"))))
    require(there.layers == layers && there.experts == experts && there.expertDim == expertDim, s"$dir: another model")
    val scope = new Scope
    try
      given Scope = scope
      val differ = (0 until layers).filter { i =>
        there.quantized.getOrElse(s"${hotName(i)}.up_proj", (there.groupSize, there.bits)) !=
          quantized.getOrElse(s"${hotName(i)}.up_proj", (groupSize, bits)) }
      val prefixes = differ.map(hotName).toSet
      val shards = SafeTensors.shards(dir)
        .filter(f => SafeTensors.header(f).tensors.exists((k, _) => prefixes(k.split('.').dropRight(2).mkString("."))))
      val all = shards.flatMap(SafeTensors.map(_, k => prefixes(k.split('.').dropRight(2).mkString(".")))).toMap
      val (ours, rest) = all.partition((k, _) => prefixes(k.split('.').dropRight(2).mkString(".")))
      rest.values.foreach(scope.release)
      def q(i: Int, n: String) =
        val m = s"${hotName(i)}.$n"
        val (gs, b) = there.quantized.getOrElse(m, (there.groupSize, there.bits))
        (ours(s"$m.weight"), ours(s"$m.scales"), ours(s"$m.biases"), gs, b)
      Qwen4.Others(differ.map(i => i -> (q(i, "gate_proj"), q(i, "up_proj"), q(i, "down_proj"))).toMap, scope)
    catch case e: Throwable => { scope.close(); throw e }

  /** `f` on those experts in place of its own; the model is as it was when this returns or throws. On the one thread
   * MLX runs on, and what `f` makes must be computed (`eval`) before it returns */
  def on[A](others: Qwen4.Others)(f: => A): A =
    require(expertSlots == 0, "other experts: the model is on hot experts")
    val (was, wasExact) = (squeezed, exactPicks)
    squeezed = was ++ others.layers
    exactPicks = others.exact
    try f finally { squeezed = was; exactPicks = wasExact }
  /** of the layers in `squeezed`, those where some experts stay the model's own (`Picks`) */
  @volatile private var exactPicks: Map[Int, Picks] = Map.empty

  /** how often each layer asks each of its experts over `ids`: [layers][experts] added to `into` */
  def countPicks(ids: Array[Int], from: Int, into: Array[Array[Long]]): Unit =
    val s = new Scope
    val was = Qwen4.routingCounts
    Qwen4.routingCounts = into
    try answerLogits(ids, from)(using s) finally { Qwen4.routingCounts = was; s.close() }

  // THE EXPERTS FAVOURED: a layer's gates multiplied by this [1, 1, experts] mask (1 + alpha resident, 1 the rest) for
  // the PICKS only; the picks' weights stay the model's own gates
  @volatile private var biasMask: Map[Int, Arr] = Map.empty
  /** the experts of each layer named resident (`resident(layer)`) favoured by `alpha` (0.2: a gate 20% higher in the
   * picks): a token goes to a resident expert when it is nearly as good, so the hot cache misses less. `alpha` 0 or no
   * experts: off. The model's mixture weights are not changed, only which experts are asked */
  def favour(resident: Map[Int, Array[Int]], alpha: Float): Unit =
    given Scope = own
    biasMask = if alpha <= 0f then Map.empty else resident.filter(_._2.nonEmpty).map { (layer, es) =>
      val m = Array.fill(experts)(1f)
      es.foreach(m(_) = 1f + alpha)
      layer -> astype(floats(m, 1, 1, experts), Dtype.BFloat16).eval()
    }

  /** THE HOT CACHE LEANED ON: a decode step's picks favour (by `alpha`) the experts in a slot NOW, so a miss is less
   * likely. 0: off. Needs the hot experts (`reslot`); a pass of several tokens has no cache and is not leaned */
  @volatile var favourLive: Float = 0f

  /** HOT EXPERTS CHANGED IN PLACE: `slots` a layer (0: all of them, on the mapped file) — new caches made empty (filled
   * by the next steps' misses), the old closed and their buffers given back. No reload: the weights stay mapped, the
   * prefix cache and the states hold. The caller runs no step meanwhile. False: the model cannot (not mapped) */
  override def reslot(slots: Int): Boolean = reslot(slots, layers)

  /** ... and on the LAST `count` layers alone, the others on the mapped file: a machine short of 2 GB gives up a few
   * layers' pages (~0.45 GB each) and waits for the CPU at those layers only. The caches that stay keep what they
   * hold */
  override def reslot(slots: Int, count: Int): Boolean =
    val want = if slots >= experts || count <= 0 then 0 else slots
    val hotCount = if want == 0 then 0 else math.min(count, layers)
    if want == expertSlots && hotCount == hotLayers then true
    else
      val names = (layers - hotCount until layers).map(hotName).toSet
      // the draft layer too when every layer is
      val wanted = (k: String) => names(k) || (hotCount == layers && !k.startsWith(P))
      val kept = if want == expertSlots then hotExperts.filter((k, _) => wanted(k)) else Map.empty[String, ExpertCache]
      val made = if want == 0 then Map.empty[String, ExpertCache] else hotFor(want, k => wanted(k) && !kept.contains(k))
      val next = kept ++ made
      if want > 0 && next.isEmpty then false
      else
        val old = hotExperts -- kept.keys
        hotExperts = next
        old.values.foreach { c => c.close(); c.buffers.foreach(own.release) }
        Mlx.clearCache()
        true
  private def w(name: String): Arr = weights.getOrElse(name, sys.error(s"no weight $name"))
  private def lin(prefix: String): QLinear =
    val (gs, b) = quantized.getOrElse(prefix, (groupSize, bits))
    QLinear(w(s"$prefix.weight"), w(s"$prefix.scales"), w(s"$prefix.biases"), gs, b)
  /** the copies side by side, let go in a long read (`Qwen4.copiesDeep`) */
  private[llm] val copies = SideBySide(own, () => Qwen4.copiesDeep)
  /** projections of one input as one (outputs side by side), when quantized alike */
  private def sideBySide(names: String*): copies.Copy | Null =
    val qa = quantized.getOrElse(names.head, (groupSize, bits))
    if names.exists(n => quantized.getOrElse(n, (groupSize, bits)) != qa) then null
    else copies.Copy(names.map(lin), names.map(n => (w(s"$n.weight"), w(s"$n.scales"), w(s"$n.biases"))), qa._1, qa._2)

  /** A JOINED PROJECTION (`Qwen4.fusedProj`): several of one input as one product, its output cut back into theirs */
  private final class Joined(names: Seq[String]):
    private val parts = names.map(lin)
    private lazy val one: copies.Copy | Null = sideBySide(names*)
    private val ends = parts.map(_.outDim).scanLeft(0)(_ + _)
    /** each projection of x [1, n, H], joined when on and not differentiated */
    def apply(x: Arr)(using Scope): Seq[Arr] = run(x)._1
    /** the projections and, when joined, their one output [1, n, W] (each at its `offset`) */
    def run(x: Arr)(using Scope): (Seq[Arr], Arr | Null) =
      if Qwen4.fusedProj && !differentiable && one != null then
        val y = one.nn(x)
        val n = x.dim(1)
        ((0 until parts.length).map(i => slice(y, Seq(0, 0, ends(i)), Seq(1, n, ends(i + 1)))), y)
      else (parts.map(_(x)), null)
    /** the joined output alone, when joined */
    def whole(x: Arr)(using Scope): Arr | Null =
      if Qwen4.fusedProj && !differentiable && one != null then one.nn(x) else null
    def offset(i: Int): Int = ends(i)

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
  /** a per-stream norm's weight [hc, H], 1 + w */
  private def groups(name: String): Arr =
    given Scope = own
    reshape(centred(name), hcCount, hidden).eval()

  /** a norm's weight as the model has it: the checkpoint's is centred, the scale is 1 + w (float32) */
  private def centred(name: String): Arr = plusOne.getOrElseUpdate(name, {
    given Scope = own
    add(astype(w(name), Dtype.Float32), scalar(1f)).eval()
  })

  /** A HYPER-CONNECTION: the streams [1, n, hc·H] normed per stream (weights centred), a branch's input = the
   * streams' mean weighted by a gate computed from them (down, silu(·/hc), up, sigmoid), and — with `combine` —
   * the weights the branch's output goes back into the streams with (2·sigmoid(inject(normed)/hc)) */
  /** x [1, n, hc·H] normed per stream (float32 inside), the weights `norm` [hc, H] already 1 + w */
  private def groupNorm(x: Arr, norm: Arr)(using Scope): Arr =
    val n = x.dim(1)
    astype(multiply(rmsNorm(reshape(astype(x, Dtype.Float32), 1, n, hcCount, hidden), none, eps), norm), x.dtype)

  private final class Hyper(prefix: String, combine: Boolean):
    private val norm = groups(s"$prefix.hc_norm.weight")
    private val down = lin(s"$prefix.input_mix_weight_down")
    private val up = lin(s"$prefix.input_mix_weight_up")
    private val inject: QLinear | Null = if combine then lin(s"$prefix.block_inject_weight") else null
    // the low-rank projection and the injection side by side (`Qwen4.fusedLow`)
    private lazy val both: copies.Copy | Null =
      if inject == null then null
      else sideBySide(s"$prefix.input_mix_weight_down", s"$prefix.block_inject_weight")
    private def lowrank: Int = down.outDim
    /** the per-stream norm's weight [hc, H] (1 + w) */
    def weight: Arr = norm
    /** the branch's input and gate from the streams x; `pre`: x normed already (`backNorm`) */
    def apply(x: Arr, pre: Arr | Null = null)(using Scope): (Arr, Arr | Null) =
      val n = x.dim(1)
      val fused = Qwen4.fusedHyper && !differentiable
      val normed = if pre != null then pre.nn
        else if fused then HyperKernels.norm(x, norm, hcCount, eps) else groupNorm(x, norm)
      val flat = reshape(normed, 1, n, streamDim)
      if fused && Qwen4.fusedLow && both != null then
        val (act, gate) = HyperKernels.low(both.nn(flat), lowrank, hcCount)
        return (HyperKernels.mix(up(act), normed, hcCount), gate)
      val four = astype(scalar(hcCount.toFloat), x.dtype)
      val mix = up(silu(divide(down(flat), four)))
      val mixed =
        if fused then HyperKernels.mix(mix, normed, hcCount)
        else multiply(sum(multiply(reshape(sigmoid(mix), 1, n, hcCount, hidden), normed), -2),
          astype(scalar(1f / hcCount), x.dtype))
      val gate = if inject == null then null
        else multiply(sigmoid(divide(inject.nn(flat), four)), astype(scalar(2f), x.dtype))
      (mixed, gate)

  /** the branch's output [1, n, H] back into the streams [1, n, hc·H]: x + branch · gate, per stream */
  /** `back`, and the streams normed for the next hyper-connection `h` in the same kernel when fused (`backNorm`) */
  private def backThen(x: Arr, branch: Arr, gate: Arr, h: Hyper)(using Scope): (Arr, Arr | Null) =
    if Qwen4.fusedHyper && Qwen4.fusedLow && Qwen4.fusedBackNorm && !differentiable then
      HyperKernels.backNorm(x, branch, gate, h.weight, hcCount, eps)
    else (back(x, branch, gate), null)

  private def back(x: Arr, branch: Arr, gate: Arr)(using Scope): Arr =
    if Qwen4.fusedHyper && Qwen4.fusedLow && !differentiable then return HyperKernels.back(x, branch, gate, hcCount)
    val n = x.dim(1)
    add(x, reshape(multiply(expandDims(branch, -2), expandDims(gate, -1)), 1, n, streamDim))

  private final class Layer(val i: Int, p: String, val linear: Boolean):
    val hotKey = s"$p.mlp.switch_mlp"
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
    lazy val linIn = Joined(Seq("qkv", "z", "a", "b").map(s => s"$p.linear_attn.in_proj_$s"))
    // full attention
    lazy val q: QLinear = lin(s"$p.self_attn.q_proj")
    lazy val k: QLinear = lin(s"$p.self_attn.k_proj")
    lazy val v: QLinear = lin(s"$p.self_attn.v_proj")
    lazy val o: QLinear = lin(s"$p.self_attn.o_proj")
    lazy val indexQk: QLinear = lin(s"$p.self_attn.indexer.index_qk_proj")
    lazy val indexQNorm: Arr = centred(s"$p.self_attn.indexer.q_layernorm.weight")
    lazy val indexKNorm: Arr = centred(s"$p.self_attn.indexer.k_layernorm.weight")
    lazy val qNorm: Arr = centred(s"$p.self_attn.q_norm.weight")
    lazy val kNorm: Arr = centred(s"$p.self_attn.k_norm.weight")
    lazy val attnIn = Joined(Seq("q_proj", "k_proj", "v_proj", "indexer.index_qk_proj").map(s => s"$p.self_attn.$s"))
    // the mixture of experts
    val router: Arr = w(s"$p.mlp.gate.weight")
    val sharedGate: QLinear = lin(s"$p.mlp.shared_expert.gate_proj")
    val sharedUp: QLinear = lin(s"$p.mlp.shared_expert.up_proj")
    val sharedDown: QLinear = lin(s"$p.mlp.shared_expert.down_proj")
    val sharedRouter: QLinear = lin(s"$p.mlp.shared_expert_gate")
    // the shared expert's gate and up (its router's quantization is another's: groups of 64, not 128)
    lazy val sharedIn = Joined(Seq(s"$p.mlp.shared_expert.gate_proj", s"$p.mlp.shared_expert.up_proj"))
    private type Q = (Arr, Arr, Arr, Int, Int)
    private def q(n: String): Q =
      val pre = s"$p.mlp.switch_mlp.$n"
      val (gs, bt) = quantized.getOrElse(pre, (groupSize, bits))
      (w(s"$pre.weight"), w(s"$pre.scales"), w(s"$pre.biases"), gs, bt)
    val experts: (Q, Q, Q) = (q("gate_proj"), q("up_proj"), q("down_proj"))

  /** A LAYER'S PLE: a per-token embedding from the n-gram table, gated into the streams by their similarity to it
   * (key · query / √H, signed square root, sigmoid), then a short dilated convolution over the gated values */
  private final class Ple(i: Int, val index: Int):
    private val p = s"${P}layers.$i.ple"
    private val keyProj = lin(s"$p.key_proj")
    private val valueProj = lin(s"$p.value_proj")
    private val normKey = groups(s"$p.norm_key.weight")
    private val normQuery = groups(s"$p.norm_query.weight")
    private val normConv = groups(s"$p.norm_conv.weight")
    private val conv = w(s"$p.conv1d.weight")
    private val rowWidth = pleDim / ((ngramSize - 1) * headsPerNgram)
    private val shardRows =
      val total = NGram.heads(config, index)._1.sum
      (total + vocabDivisor - 1) / vocabDivisor * vocabDivisor / ngramShards
    private val tables: Vector[(SafeTensors.Located, SafeTensors.Located, SafeTensors.Located)] =
      Vector.tabulate(ngramShards) { s =>
        val t = s"$p.ple_embedding.ngram_embedding.shards.$s"
        (tableFiles(s"$t.weight"), tableFiles(s"$t.scales"), tableFiles(s"$t.biases"))
      }
    private val (tg, _) = quantized(s"$p.ple_embedding.ngram_embedding.shards.0")
    /** the hot rows (dequantized), by row number: see `Rows.cacheRows` */
    private val reader = RowReader(Rows.cacheRows, row)
    def rowCache: RowCache = reader.cache
    private def read(t: SafeTensors.Located, row: Long, bytes: Int): java.nio.ByteBuffer =
      Rows.read(t.path, t.offset + row * bytes, bytes)

    /** the rows [m] of the table as [m, rowWidth] bf16 — ONLY those rows read from the file (a mapped array would
     * be read whole: 100 MB a shard), those not kept in memory read many at once (`Rows.each`); 4-bit affine
     * dequantized on the host: q · scale + bias a group of `tg` */
    private def lookup(rows: Array[Long], learned: java.util.Map[Long, Array[Float]] | Null)(using Scope): Arr =
      val out = Array.ofDim[Float](rows.length * rowWidth)
      val distinct = rows.distinct
      val at = distinct.iterator.zip(reader.of(distinct).iterator).toMap
      for (r, j) <- rows.zipWithIndex do System.arraycopy(at(r), 0, out, j * rowWidth, rowWidth)
      // the rows learned (`PleRows`): their change added as they are read
      if learned != null then
        for (r, j) <- rows.zipWithIndex do
          val c = learned.get(r)
          if c != null then
            var k = 0
            while k < rowWidth do { out(j * rowWidth + k) += c(k); k += 1 }
      astype(floats(out, rows.length, rowWidth), Dtype.BFloat16)

    /** the width of a row */
    def width: Int = rowWidth

    /** THE ROWS LEARNED (`PleRows`): row -> its change, added to the row as it is read; null: the table as it is */
    @volatile var changes: java.util.Map[Long, Array[Float]] | Null = null

    /** WHILE A GRADIENT IS TAKEN (`pleGradient`): each row's place in `learning._2` [m, width], float32 zeros added to
     * the rows read, so their gradient is the rows' own */
    var learning: (Map[Long, Int], Arr) | Null = null

    /** the rows of the tokens from..until of `prompt` read in the background */
    def foresee(prompt: Array[Int], from: Int, until: Int): Unit =
      val past = ngramSize - 1
      val before = (Array.fill(past)(ngramEos) ++ prompt.slice(from - past, from)).takeRight(past)
      reader.ahead(NGram.rows(config, index, before, prompt.slice(from, until), ngramEos).flatten.distinct)

    /** a row off the disk, dequantized */
    private def row(r: Long): Array[Float] =
      val groups = rowWidth / tg
      val (wt, sc, bi) = tables((r / shardRows).toInt)
      val local = r % shardRows
      val words = read(wt, local, rowWidth / 8 * 4).asIntBuffer
      val scales = read(sc, local, groups * 2).asShortBuffer
      val biases = read(bi, local, groups * 2).asShortBuffer
      Array.tabulate(rowWidth) { k =>
        val q = (words.get(k / 8) >>> (4 * (k % 8))) & 0xF
        val g = k / tg
        q * java.lang.Float.intBitsToFloat(scales.get(g) << 16) + java.lang.Float.intBitsToFloat(biases.get(g) << 16)
      }

    def apply(x: Arr, ids: Array[Int], st: PleState)(using Scope): Arr =
      val n = x.dim(1)
      val dt = x.dtype
      val before = st.tokens
      val picked = NGram.rows(config, index, before, ids, ngramEos)
      st.tokens = (before ++ ids).takeRight(ngramSize - 1)
      val flat = picked.flatten
      val read = reshape(lookup(flat, if st.changes != null then st.changes else changes), 1, n, pleDim)
      val l = learning
      val emb = if l == null then read else
        val (place, p) = l
        val extra = reshape(take(p, ints(flat.map(r => place(r)), flat.length), 0), 1, n, pleDim)
        astype(add(astype(read, Dtype.Float32), extra), read.dtype)
      val keys = groupNorm(keyProj(emb), normKey)
      val values = valueProj(emb)
      val queries = groupNorm(x, normQuery)
      val dot = divide(sum(multiply(reshape(keys, 1, n, hcCount, hidden), reshape(queries, 1, n, hcCount, hidden)), -1,
        keepdims = true), astype(scalar(math.sqrt(hidden).toFloat), dt))
      val floor = astype(scalar(1e-6f), dt)
      val zero = multiply(dot, astype(scalar(0f), dt))
      val gate = where(greater(dot, zero), sqrt(maximum(dot, floor)),
        where(greater(zero, dot), negative(sqrt(maximum(negative(dot), floor))), zero))
      val gated = reshape(multiply(sigmoid(gate), expandDims(values, -2)), 1, n, streamDim)
      val normed = reshape(groupNorm(gated, normConv), 1, n, streamDim)
      val keep = (pleConvKernel - 1) * ngramSize
      val pad = if st.window == null then zeros(Seq(1, keep, streamDim), dt) else st.window.nn
      val input = concatenate(Seq(pad, normed), 1)
      val window0 = st.window
      st.window = Qwen4.kept(contiguous(slice(input, Seq(0, n, 0), Seq(1, n + keep, streamDim))), n).moveTo(st.scope)
      if window0 != null then st.scope.release(window0.nn)
      val c = silu(conv1d(input, conv, dilation = ngramSize, groups = streamDim))
      if st.recording && n > 1 then st.record(before, ids, input)
      add(gated, c)

  private val ples: Map[Int, Ple] = (0 until layers).filter(config.hasPle)
    .map(i => i -> Ple(i, pleLayers.indexOf(i + 1))).toMap

  private val blocks = Vector.tabulate(layers)(i => Layer(i, s"${P}layers.$i", config.linear(i)))
  private val mixer = Hyper(s"${P}hyper_connection_mixer", false)

  /** the experts' mixture on x [1, n, H] */
  private def moe(l: Layer, x: Arr)(using Scope): Arr =
    val n = x.dim(1)
    val logits = matmul(x, transpose(l.router, 1, 0))
    val hot = if n * expertsPerToken < 64 then hotExperts.get(l.hotKey).orNull else null
    val favoured = hot != null && favourLive > 0f
    // THE PICKS IN ONE KERNEL (`Qwen4.fusedRoute`): softmax, the top k and their gates, when nothing reweighs them
    val routed = Qwen4.fusedRoute && n <= 16 && !differentiable && !favoured && !pruneMask.contains(l.i) &&
      !biasMask.contains(l.i)
    val (inds, s0) = if routed then DecodeKernels.route(logits, expertsPerToken) else
      val gates0 = softmax(logits, -1)
      // PRUNED experts (`prune`): their gates zero, the rest renormalised below as the picks' scores are
      val gates = pruneMask.get(l.i).fold(gates0)(m => multiply(gates0, m))
      // FAVOURED experts (`favour`, `favourLive`): picked from gates raised for them, weighted by the model's own
      val live = if !favoured then None else
        val flags = hot.nn.residentFlags
        Some(astype(floats(Array.tabulate(experts)(e => if flags(e) then 1f + favourLive else 1f), 1, 1, experts),
          Dtype.BFloat16))
      val pickFrom = biasMask.get(l.i).orElse(live).fold(gates)(m => multiply(gates, m))
      val picked = held(slice(argpartition(pickFrom, experts - expertsPerToken, -1),
        Seq(0, 0, experts - expertsPerToken), Seq(1, n, experts)))
      (picked, takeAlong(gates, picked, -1))
    if Qwen4.routingCounts != null then
      val c = Qwen4.routingCounts.nn(math.min(l.i, layers - 1))
      inds.toInts.foreach(e => c(e) += 1)
    type Q = (Arr, Arr, Arr, Int, Int)
    def glu(v: Arr, idx: Arr, sorted: Boolean, on: (Q, Q, Q) = squeezed.getOrElse(l.i, l.experts)) =
      def at(t: Q, u: Arr) = gatherQmm(u, t._1, t._2, t._3, idx, transpose = true, t._4, t._5, sorted)
      at(on._3, swiglu(at(on._1, v), at(on._2, v)))
    // on all of the experts, mapped: this layer's own, another directory's, or each pick by its own way
    def mapped(v: Arr, idx: Arr, sorted: Boolean): Arr = exactPicks.get(l.i).filter(_ => squeezed.contains(l.i)) match
      case Some(p) => p(idx)(glu(v, _, false, l.experts), glu(v, _, false, squeezed(l.i)))
      case None => glu(v, idx, sorted)
    val xe = expandDims(expandDims(x, -2), -2)
    val k = expertsPerToken
    val y =
      if n * k < 64 then
        // a step's few picks on the hot experts, when there are: read to the CPU, the missing ones read in, the picks
        // mapped to their slots; more distinct experts than slots (a pass of several tokens): on all of them, mapped
        if hot == null then squeeze(mapped(xe, inds, sorted = false), -2)
        else
          // READ AHEAD (as Qwen3.5's): the next layer's router on this layer's input guesses its picks, read in on a thread
          // while the GPU computes; the guess and these picks come to the CPU in one wait
          val nextHot = if l.i + 1 < layers then hotExperts.get(hotName(l.i + 1)) else None
          val picks =
            if nextHot.isEmpty || !Qwen4.readAhead then inds.toInts
            else
              val gl = matmul(x, transpose(blocks(l.i + 1).router, 1, 0))
              val guess = slice(argpartition(gl, experts - expertsPerToken, -1), Seq(0, 0, experts - expertsPerToken),
                Seq(1, n, experts))
              val Seq(p, g) = readInts(Seq(inds, guess)): @unchecked
              nextHot.get.prefetch(g)
              p
          if picks.distinct.length > hot.slots then squeeze(mapped(xe, inds, sorted = false), -2)
          else
            val slots = astype(ints(hot.slotsOf(picks), 1, n, k), Dtype.UInt32)
            def s(t: Q, at: Int): Q = (hot.buffers(at), hot.buffers(at + 1), hot.buffers(at + 2), t._4, t._5)
            val e = l.experts
            squeeze(glu(xe, slots, sorted = false, (s(e._1, 0), s(e._2, 3), s(e._3, 6))), -2)
      else
        val flat = reshape(inds, n * k)
        val order = argsort(flat, 0)
        val inverse = argsort(order, 0)
        val rows = take(reshape(xe, n, 1, x.dim(-1)), floorDivide(order, astype(int(k), order.dtype)), 0)
        val sortedY = mapped(rows, take(flat, order, 0), sorted = true)
        squeeze(reshape(take(sortedY, inverse, 0), 1, n, k, 1, sortedY.dim(-1)), -2)
    val Seq(sg, su) = l.sharedIn(x): @unchecked
    val sr = l.sharedRouter(x)
    val shared = l.sharedDown(swiglu(sg, su))
    if Qwen4.fusedMoeEnd && !differentiable && n <= Qwen4.fusedMost then DecodeKernels.combine(y, s0, sr, 0, shared)
    else
      val scores = divide(s0, sum(s0, -1, keepdims = true))
      val mixed = sum(multiply(y, expandDims(astype(scores, y.dtype), -1)), -2)
      add(mixed, multiply(sigmoid(sr), shared))

  /** a linear layer on x [1, n, H], its state moved on: Gated DeltaNet as Qwen3.5's, its output gate a sigmoid and
   * its norm weight plain */
  private def linearAttention(l: Layer, x: Arr, st: LinearState)(using Scope): Arr =
    val n = x.dim(1)
    val dt = x.dtype
    val whole = if Qwen4.fusedDelta && n <= Qwen4.fusedMost && !differentiable then l.linIn.whole(x) else null
    if whole != null then return linearFused(l, whole.nn, st)
    val Seq(qkv, zr, ar, br) = l.linIn(x): @unchecked
    val z = reshape(zr, 1, n, linearValueHeads, linearValueDim)
    val beta = sigmoid(br)
    val g = computeG(l.aLog, ar, l.dtBias)
    val past = if st.conv == null then zeros(Seq(1, convKernel - 1, convDim), dt) else st.conv.nn
    val input = concatenate(Seq(past, qkv), 1)
    val keep = contiguous(slice(input, Seq(0, n, 0), Seq(1, n + convKernel - 1, convDim)))
    val conv = silu(conv1d(input, l.conv, groups = convDim))
    def part(from: Int, to: Int, h: Int, d: Int) = reshape(slice(conv, Seq(0, 0, from), Seq(1, n, to)), 1, n, h, d)
    val (invSq, invOne) = scales(dt)
    // Qwen4's own normalisation, in the array's type as written: x · rsqrt(Σx² + 1e-6) (L2), the query scaled by d^-1/2
    def l2(t: Arr) = multiply(t, rsqrt(add(sum(multiply(t, t), -1, keepdims = true), astype(scalar(1e-6f), t.dtype))))
    val q = multiply(l2(part(0, keyDim, linearKeyHeads, linearKeyDim)), invOne)
    val k = l2(part(keyDim, 2 * keyDim, linearKeyHeads, linearKeyDim))
    val v = part(2 * keyDim, convDim, linearValueHeads, linearValueDim)
    val y = deltaRule(q, k, v, g, beta, st, keep, input, n, dt)
    // the gated norm, in float32: norm(y) · sigmoid(z)
    val gated = astype(multiply(astype(rmsNorm(y, l.gNorm, eps), Dtype.Float32), sigmoid(astype(z, Dtype.Float32))), dt)
    l.out(reshape(gated, 1, n, valueDim))

  private val zeroWindows = scala.collection.mutable.HashMap.empty[Dtype, Arr]
  /** A LINEAR LAYER'S STEP IN FOUR KERNELS (`Qwen4.fusedDelta`): the joined projection r [1, n, W], the delta rule's
   * inputs in one (`DecodeKernels.prep`), the delta rule, its gated norm in one, and the output projection */
  private def linearFused(l: Layer, r: Arr, st: LinearState)(using Scope): Arr =
    l.out(DecodeKernels.gated(linearOwn(l, r, st), l.gNorm, r, l.linIn.offset(1), eps))

  /** what is a sequence's own in it: the convolution and the delta rule from its state, the state moved on */
  private def linearOwn(l: Layer, r: Arr, st: LinearState)(using Scope): Arr =
    val dt = r.dtype
    val past = if st.conv != null then st.conv.nn else zeroWindows.getOrElseUpdate(dt, {
      given Scope = own
      zeros(Seq(1, convKernel - 1, convDim), dt).eval()
    })
    val Vector(q, k, v, g, beta, keep, input) = DecodeKernels.prep(r, past, l.conv, l.aLog, l.dtBias, inv,
      linearKeyHeads, linearKeyDim, linearValueHeads, linearValueDim, l.linIn.offset(2)): @unchecked
    deltaRule(q, k, v, g, beta, st, keep, input, r.dim(1), dt)

  /** the delta rule over n positions from the layer's state, the state and the convolution's window moved on */
  private def deltaRule(q: Arr, k: Arr, v: Arr, g: Arr, beta: Arr, st: LinearState, keep: Arr, input: Arr, n: Int,
      dt: Dtype)(using Scope): Arr =
    val state = if st.state == null then zeros(Seq(1, linearValueHeads, linearValueDim, linearKeyDim), Dtype.Float32)
      else st.state.nn
    require(linearKeyDim == 128 && linearValueDim % 8 == 0, "the packed delta-rule kernel: Dk 128")
    val stateShape = Seq(1, linearValueHeads, linearValueDim, linearKeyDim)
    // guesses checked (the state recording): each position's state kept too, to go back to
    val steps = st.recording && n > 1
    val y =
      if differentiable then
        // a gradient taken (`pleGradient`): the delta rule by ops — the kernel has none
        val (y0, last) = Qwen35.deltaOps(q, k, v, g, beta, state, n, linearKeyHeads, linearValueHeads, linearKeyDim)
        st.keep(keep, last)
        y0
      else
        val outs = (if steps then Qwen35.deltaRulePackedSteps else Qwen35.deltaRulePacked)(
          Seq(q, k, v, g, beta, state, int(n)),
          Seq(Seq(1, n, linearValueHeads, linearValueDim), stateShape) ++
            (if steps then Seq(1 +: n +: stateShape.tail) else Nil),
          Seq(dt, Dtype.Float32) ++ (if steps then Seq(Dtype.Float32) else Nil),
          (32, linearValueDim / 8, linearValueHeads), (32, 2, 1), Seq("InT" -> dt, "StT" -> Dtype.Float32,
          "Dk" -> linearKeyDim, "Dv" -> linearValueDim, "Hk" -> linearKeyHeads, "Hv" -> linearValueHeads))
        st.keep(keep, outs(1))
        if steps then st.record(outs(2), input, convKernel)
        outs(0)
    y

  // A BATCHED DECODE STEP of a linear layer: the projections in one pass over the B rows, the convolution and the
  // delta rule a row at a time from its own state, then the gated norm and the output projection over the B rows
  private def linearRows(l: Layer, x: Arr, sts: Seq[LinearState])(using Scope): Arr =
    val b = sts.length
    val whole = if Qwen4.fusedRows && Qwen4.fusedDelta && !differentiable then l.linIn.whole(x) else null
    if whole != null then
      val r = whole.nn
      val ys = concatenate(sts.zipWithIndex.map((st, i) => linearOwn(l, rowOf(r, i), st)), 1)
      return l.out(DecodeKernels.gated(ys, l.gNorm, r, l.linIn.offset(1), eps))
    val n = 1
    val dt = x.dtype
    val Seq(qkv, zr, ar, br) = l.linIn(x): @unchecked
    val z = reshape(zr, 1, b, linearValueHeads, linearValueDim)
    val beta = sigmoid(br)
    val g = computeG(l.aLog, ar, l.dtBias)
    require(linearKeyDim == 128 && linearValueDim % 8 == 0, "the packed delta-rule kernel: Dk 128")
    val stateShape = Seq(1, linearValueHeads, linearValueDim, linearKeyDim)
    val invOne = scales(dt)._2
    def l2(t: Arr) = multiply(t, rsqrt(add(sum(multiply(t, t), -1, keepdims = true), astype(scalar(1e-6f), t.dtype))))
    val ys = sts.zipWithIndex.map { (st, r) =>
      val past = if st.conv == null then zeros(Seq(1, convKernel - 1, convDim), dt) else st.conv.nn
      val input = concatenate(Seq(past, rowOf(qkv, r)), 1)
      val keep = contiguous(slice(input, Seq(0, n, 0), Seq(1, n + convKernel - 1, convDim)))
      val conv = silu(conv1d(input, l.conv, groups = convDim))
      def part(from: Int, to: Int, h: Int, d: Int) = reshape(slice(conv, Seq(0, 0, from), Seq(1, n, to)), 1, n, h, d)
      val q = multiply(l2(part(0, keyDim, linearKeyHeads, linearKeyDim)), invOne)
      val k = l2(part(keyDim, 2 * keyDim, linearKeyHeads, linearKeyDim))
      val v = part(2 * keyDim, convDim, linearValueHeads, linearValueDim)
      val state = if st.state == null then zeros(stateShape, Dtype.Float32) else st.state.nn
      val outs = Qwen35.deltaRulePacked(Seq(q, k, v, rowOf(g, r), rowOf(beta, r), state, int(n)),
        Seq(Seq(1, n, linearValueHeads, linearValueDim), stateShape), Seq(dt, Dtype.Float32),
        (32, linearValueDim / 8, linearValueHeads), (32, 2, 1), Seq("InT" -> dt, "StT" -> Dtype.Float32,
        "Dk" -> linearKeyDim, "Dv" -> linearValueDim, "Hk" -> linearKeyHeads, "Hv" -> linearValueHeads))
      st.keep(keep, outs(1))
      outs(0)
    }
    // the gated norm over the B rows at once: the same per-row normalisation (over the last axis)
    val y = concatenate(ys, 1)
    val gated = astype(multiply(astype(rmsNorm(y, l.gNorm, eps), Dtype.Float32), sigmoid(astype(z, Dtype.Float32))), dt)
    l.out(reshape(gated, 1, b, valueDim))

  /** a head's norm (centred weight, float32 inside) */
  private def headNorm(x: Arr, w1p: Arr)(using Scope): Arr = astype(rmsNorm(astype(x, Dtype.Float32), w1p, eps), x.dtype)

  /** a stage's time into `Qwen4.spent`, with a wait after it (only with `Qwen4.profile`) */
  private def stage[T](name: String)(f: => T): T =
    if !Qwen4.profile then f
    else
      val t = System.nanoTime()
      val m0 = Scope.made
      val r = f
      Qwen4.made(name) = Qwen4.made.getOrElse(name, 0L) + Scope.made - m0
      r match
        case a: Arr => a.eval()
        case (a: Arr, b) => a.eval(); b match { case g: Arr => g.eval(); case _ => () }
        case _ => ()
      Qwen4.spent.synchronized(Qwen4.spent(name) = Qwen4.spent.getOrElse(name, 0L) + System.nanoTime() - t)
      r
  /** the indexer's score of each complete block for the n queries at positions offset.. [1, n, B]: relu(q · blockKey)
   * summed over the indexer's heads, over √d. The blocks not made yet are made first (the mean of a block's raw
   * keys, normed, rotated at its first position), kept in `idx` */
  private def blockScores(l: Layer, x: Arr, idx: IndexState, offset: Int)(using Scope): Arr =
    val n = x.dim(1)
    val len = offset + n
    val ratio = indexerCompress
    val d = indexerHeadDim
    val complete = len / ratio
    val qk = reshape(l.indexQk(x), 1, n, indexerHeads + indexerKvHeads, d)
    if idx.count < complete then
      val from = idx.count
      val m = complete - from
      val raw = idx.rawOf(from * ratio, complete * ratio)
      val mean = astype(multiply(sum(reshape(astype(raw, Dtype.Float32), 1, m, ratio, d), 2), scalar(1f / ratio)),
        raw.dtype)
      val normed = reshape(headNorm(mean, l.indexKNorm), 1, 1, m, d)
      // a block rotated at its first token's position: its index × ratio, or where the pictures put that token
      val pl = idx.places
      val fresh =
        if pl == null || pl.isEmpty then rope(normed, ropeDims, false, ropeTheta, ratio.toFloat, from)
        else Places.rope(normed, Array.concat((from until complete).map(b => pl.positions(b * ratio, 1))*), ropeDims,
          ropeTheta, ropeSelector)
      idx.addBlocks(fresh, n)
    val query = roped(transpose(headNorm(slice(qk, Seq(0, 0, 0, 0), Seq(1, n, indexerHeads, d)), l.indexQNorm), 0, 2, 1,
      3), offset, idx.places)
    val keys = transpose(astype(idx.blockKeys, Dtype.Float32), 0, 1, 3, 2) // [1, 1, d, B]
    divide(sum(maximum(matmul(astype(query, Dtype.Float32), keys), scalar(0f)), 1), scalar(math.sqrt(d).toFloat))

  /** ONE QUERY's (a decode step's) selected positions: the tokens of the `topk` best blocks and of the incomplete
   * last block [S] — the keys and values taken from the cache, no mask */
  private def decodePositions(l: Layer, x: Arr, idx: IndexState, offset: Int)(using Scope): Arr =
    val len = offset + 1
    val ratio = indexerCompress
    val topk = indexerBudget / ratio
    val complete = len / ratio
    val scores = blockScores(l, x, idx, offset)                     // [1, 1, B]: every block is complete and visible
    val kth = complete - topk
    val best = held(slice(argpartition(scores, kth, -1), Seq(0, 0, kth), Seq(1, 1, complete)))   // [1, 1, topk]
    val within = ints(Array.tabulate(ratio)(identity), 1, 1, ratio)
    val inBlocks = reshape(add(expandDims(multiply(astype(best, Dtype.Int32), int(ratio)), -1), within), topk * ratio)
    if len == complete * ratio then inBlocks
    else concatenate(Seq(inBlocks, ints(Array.tabulate(len - complete * ratio)(complete * ratio + _), len - complete * ratio)), 0)

  /** the sparse selection's MASK for the n queries at positions offset.. of a context of `len` keys [1, 1, n, len]:
   * a query sees the whole causal past while its complete blocks (of `indexerCompress` tokens) number no more than
   * the budget's `topk`; past that, only the `topk` blocks the indexer scores highest and the tokens of its
   * incomplete last block. As mlx_vlm's `Qwen4ExpQSAIndexer` (`build_mask`) */
  private def sparseMask(l: Layer, x: Arr, idx: IndexState, offset: Int)(using Scope): Arr =
    val n = x.dim(1)
    val len = offset + n
    val ratio = indexerCompress
    val topk = indexerBudget / ratio
    val complete = len / ratio
    val scores0 = stage("idx scores")(blockScores(l, x, idx, offset))
    // each query's complete blocks, and where its causal past ends — on the host
    val ends = Array.tabulate(n)(j => offset + j + 1)
    val completes = ends.map(_ / ratio)
    val blockIdx = ints(Array.tabulate(complete)(identity), 1, 1, complete)
    val visible = greater(ints(completes, 1, n, 1), blockIdx)
    val scores = where(visible, scores0, scalar(Float.NegativeInfinity))
    // the topk-th highest score per query: the blocks at or above it are the selected (ties: all taken)
    val kth = complete - topk
    val parted = held(argpartition(scores, kth, -1))
    val threshold = takeAlong(scores, slice(parted, Seq(0, 0, kth), Seq(1, n, kth + 1)), -1)
    val picked = astype(greater(scores, subtract(threshold, scalar(1e-6f))), Dtype.Float32) // [1, n, B]
    val perToken = reshape(multiply(expandDims(picked, -1), floats(Array.fill(ratio)(1f), 1, 1, 1, ratio)), 1, n,
      complete * ratio)
    val selected = if len > complete * ratio then concatenate(Seq(perToken,
      zeros(Seq(1, n, len - complete * ratio), Dtype.Float32)), -1) else perToken
    val tokens = ints(Array.tabulate(len)(identity), 1, 1, len)
    val causal = astype(greater(ints(ends, 1, n, 1), tokens), Dtype.Float32)
    val inTail = multiply(subtract(scalar(1f), astype(greater(ints(completes.map(_ * ratio), 1, n, 1), tokens),
      Dtype.Float32)), causal) // tokens at or past the complete blocks' end, before the query's end
    val sparse = floats(completes.map(c => if c > topk then 1f else 0f), 1, n, 1)
    val sparseAttend = astype(greater(add(selected, inTail), scalar(0.5f)), Dtype.Float32)
    val attend = add(multiply(subtract(scalar(1f), sparse), causal), multiply(sparse, sparseAttend))
    reshape(greater(attend, scalar(0.5f)), 1, 1, n, len)

  /** the sparse attention of the n queries at positions offset.. (offset at least the budget, so every query is past
   * it), each over ITS OWN keys: the tokens of its `topk` best blocks and of its incomplete last block, gathered
   * [n, 2, topk·ratio + ratio - 1, d] and attended as a batch of n single queries — as `decodePositions` for one, and
   * the same selection as `sparseMask`'s (ties aside) without the n × len mask and the attention over every key.
   * In groups of `gatherGroup` queries, which bounds the gathered keys' memory */
  private def sparseGather(l: Layer, x: Arr, idx: IndexState, offset: Int, qs: Arr, cache: LongKv, scale: Float)
      (using Scope): Arr =
    val n = x.dim(1)
    val len = offset + n
    val ratio = indexerCompress
    val topk = indexerBudget / ratio
    val complete = len / ratio
    val tail = ratio - 1
    val scores0 = stage("idx scores")(blockScores(l, x, idx, offset))               // [1, n, B]
    val completes = Array.tabulate(n)(j => (offset + j + 1) / ratio)
    val visible = greater(ints(completes, 1, n, 1), ints(Array.tabulate(complete)(identity), 1, 1, complete))
    val scores = where(visible, scores0, scalar(Float.NegativeInfinity))
    val kth = complete - topk
    val best = held(slice(argpartition(scores, kth, -1), Seq(0, 0, kth), Seq(1, n, complete)))     // [1, n, topk]
    val within = ints(Array.tabulate(ratio)(identity), 1, 1, 1, ratio)
    val inBlocks = reshape(add(expandDims(multiply(astype(best, Dtype.Int32), int(ratio)), -1), within), n, topk * ratio)
    // the incomplete last block's tokens (clamped where past the query: masked out)
    val tails = ints(Array.tabulate(n * tail)(i => math.min(len - 1, completes(i / tail) * ratio + i % tail)), n, tail)
    val at = concatenate(Seq(inBlocks, tails), 1)                                          // [n, m]
    val m = topk * ratio + tail
    val ok = ints(Array.tabulate(n * tail)(i => if completes(i / tail) * ratio + i % tail <= offset + i / tail then 1 else 0), n, tail)
    val valid = concatenate(Seq(zeros(Seq(n, topk * ratio), Dtype.Int32), ok), 1)          // tails only may be invalid
    val mask = reshape(greater(add(valid, astype(greater(ints(Array.tabulate(m)(i => if i < topk * ratio then 1 else 0), 1, m),
      int(0)), Dtype.Int32)), int(0)), n, 1, 1, m)
    val out = (0 until n by Qwen4.gatherGroup).map { from =>
      val to = math.min(n, from + Qwen4.gatherGroup)
      val g = to - from
      val pos = reshape(slice(at, Seq(from, 0), Seq(to, m)), g * m)
      val (kp, vp) = cache.pick(pos)
      val kg = transpose(reshape(kp, kvHeads, g, m, headDim), 1, 0, 2, 3)                    // [g, kv, m, d]
      val vg = transpose(reshape(vp, kvHeads, g, m, headDim), 1, 0, 2, 3)
      val qg = transpose(slice(qs, Seq(0, 0, from, 0), Seq(1, heads, to, headDim)), 2, 1, 0, 3)  // [g, heads, 1, d]
      val a = Mlx.attentionMasked(qg, kg, vg, scale, slice(mask, Seq(from, 0, 0, 0), Seq(to, 1, 1, m)))
      transpose(a, 2, 1, 0, 3)                                                               // [1, heads, g, d]
    }
    if out.length == 1 then out.head else concatenate(out, 2)

  /** the sparse attention as ONE fused kernel (Qsa.scala): the same selection as `sparseGather` (each query's topk
    * blocks and its incomplete last block), with no gathered keys and no n x len mask */
  private def sparseKernel(l: Layer, x: Arr, idx: IndexState, offset: Int, qs: Arr, cache: LongKv, scale: Float)
      (using Scope): Arr =
    val (keys, values, filled) = cache.buffers
    val n = x.dim(1)
    val len = offset + n
    val ratio = indexerCompress
    val topk = indexerBudget / ratio
    val complete = len / ratio
    val scores0 = stage("idx scores")(blockScores(l, x, idx, offset))               // [1, n, B]
    val completes = Array.tabulate(n)(j => (offset + j + 1) / ratio)
    val visible = greater(ints(completes, 1, n, 1), ints(Array.tabulate(complete)(identity), 1, 1, complete))
    val scores = where(visible, scores0, scalar(Float.NegativeInfinity))
    val kth = complete - topk
    val best = held(astype(slice(argpartition(scores, kth, -1), Seq(0, 0, kth), Seq(1, n, complete)), Dtype.Int32))
    // a block the query cannot see yet is the sentinel -1: the kernel skips it
    val blocks = where(greater(ints(completes, 1, n, 1), best), best, int(-1))
    val ends = ints(Array.tabulate(n)(j => offset + j + 1), 1, n)
    // the largest group up to qsaHeads that divides both the heads and the KV head's share
    val share = qs.dim(1) / keys.dim(1)
    val group = (1 to math.min(Qwen4.qsaHeads, share)).filter(g => share % g == 0 && qs.dim(1) % g == 0).max
    Qsa.attention(qs, keys, values, blocks, ends, scale, ratio, headsPerGroup = group, length = filled)

  /** a full-attention layer on x [1, n, H]: queries with an output gate (the projection's second half), q and k normed
   * per head, partial RoPE, attention over the cache — causal while the context's complete blocks are within the
   * indexer's budget (2048 tokens), under the sparse selection's mask past it */
  private def attention(l: Layer, x: Arr, cache: LongKv, idx: IndexState)(using Scope): Arr =
    val n = x.dim(1)
    val offset = cache.offset
    val len = offset + n
    // the indexer's raw key of every position, kept always: a long context's blocks are made from them
    val Seq(qr, kr, vr, ir) = l.attnIn(x): @unchecked
    val rawNew = reshape(slice(reshape(ir, 1, n, indexerHeads + indexerKvHeads, indexerHeadDim),
      Seq(0, 0, indexerHeads, 0), Seq(1, n, indexerHeads + indexerKvHeads, indexerHeadDim)), 1, n, indexerHeadDim)
    stage("idx raw")(idx.add(rawNew))
    val qg = reshape(qr, 1, n, heads, 2 * headDim)
    val q = slice(qg, Seq(0, 0, 0, 0), Seq(1, n, heads, headDim))
    val gate = reshape(slice(qg, Seq(0, 0, 0, headDim), Seq(1, n, heads, 2 * headDim)), 1, n, heads * headDim)
    val pl = if idx == null then null else idx.places
    val qs = roped(transpose(headNorm(q, l.qNorm), 0, 2, 1, 3), offset, pl)
    val ks = roped(transpose(headNorm(reshape(kr, 1, n, kvHeads, headDim), l.kNorm), 0, 2, 1, 3), offset, pl)
    val vs = transpose(reshape(vr, 1, n, kvHeads, headDim), 0, 2, 1, 3)
    cache.add(ks, vs)
    val scale = (1.0 / math.sqrt(headDim)).toFloat
    val a =
      if len / indexerCompress <= indexerBudget / indexerCompress then
        val (keys, values) = cache.all
        Mlx.attention(qs, keys, values, scale, causal = n > 1)
      else if n == 1 then
        val at = stage("positions")(decodePositions(l, x, idx, offset))
        val (kSel, vSel) = stage("gather")(cache.pick(at))
        stage("sdpa")(Mlx.attention(qs, kSel, vSel, scale, causal = false))
      // a prompt's chunk only: a decode's few positions pick theirs, and need not join the whole history to its tail
      else if Qwen4.qsaKernel && n > LongKv.few && offset >= indexerBudget then
        stage("qsa")(sparseKernel(l, x, idx, offset, qs, cache, scale))
      else if Qwen4.gatherPrefill && offset >= indexerBudget then
        stage("sparse")(sparseGather(l, x, idx, offset, qs, cache, scale))
      else
        val mask = stage("idx mask")(sparseMask(l, x, idx, offset))
        val (keys, values) = cache.all
        stage("sdpa")(Mlx.attentionMasked(qs, keys, values, scale, mask))
    l.o(multiply(reshape(transpose(a, 0, 2, 1, 3), 1, n, heads * headDim), sigmoid(gate)))

  // A BATCHED DECODE STEP of a full-attention layer: the projections in one pass over the B rows, then a row at a
  // time its RoPE at its own position, its cache, its indexer's selection and its attention
  private def attentionRows(l: Layer, x: Arr, cs: Seq[LongKv], idxs: Seq[IndexState])(using Scope): Arr =
    val b = cs.length
    val n = 1
    val Seq(qAll, kAll, vAll, iAll) = l.attnIn(x): @unchecked
    val rawAll = reshape(iAll, 1, b, indexerHeads + indexerKvHeads, indexerHeadDim)
    val qgAll = reshape(qAll, 1, b, heads, 2 * headDim)
    val scale = (1.0 / math.sqrt(headDim)).toFloat
    val outs = (0 until b).map { r =>
      val cache = cs(r)
      val idx = idxs(r)
      val offset = cache.offset
      val len = offset + n
      // the indexer's raw key of this position, kept always: a long context's blocks are made from them
      val rawNew = reshape(slice(rowOf(rawAll, r), Seq(0, 0, indexerHeads, 0),
        Seq(1, n, indexerHeads + indexerKvHeads, indexerHeadDim)), 1, n, indexerHeadDim)
      idx.add(rawNew)
      val qg = rowOf(qgAll, r)
      val q = slice(qg, Seq(0, 0, 0, 0), Seq(1, n, heads, headDim))
      val gate = reshape(slice(qg, Seq(0, 0, 0, headDim), Seq(1, n, heads, 2 * headDim)), 1, n, heads * headDim)
      val qs = roped(transpose(headNorm(q, l.qNorm), 0, 2, 1, 3), offset, idx.places)
      val ks = roped(transpose(headNorm(reshape(rowOf(kAll, r), 1, n, kvHeads, headDim), l.kNorm), 0, 2, 1, 3), offset,
        idx.places)
      val vs = transpose(reshape(rowOf(vAll, r), 1, n, kvHeads, headDim), 0, 2, 1, 3)
      cache.add(ks, vs)
      val a =
        if len / indexerCompress <= indexerBudget / indexerCompress then
          val (keys, values) = cache.all
          Mlx.attention(qs, keys, values, scale, causal = false)
        else
          val at = decodePositions(l, rowOf(x, r), idx, offset)
          val (kSel, vSel) = cache.pick(at)
          Mlx.attention(qs, kSel, vSel, scale, causal = false)
      multiply(reshape(transpose(a, 0, 2, 1, 3), 1, n, heads * headDim), sigmoid(gate))
    }
    l.o(concatenate(outs, 1))

  /** the streams [1, n, hc·H] of ids [1, n]: the embedding, tiled — where a picture's tokens are (indices from `at`
   * on in `places`), the picture's vectors in place of their embeddings */
  def embedStreams(ids: Arr, at: Int = 0, places: Places | Null = null)(using Scope): Arr =
    val n = ids.dim(1)
    var e = reshape(embed.rows(reshape(ids, n)), 1, n, hidden)
    if places != null then
      for s <- places.spans if s.features != null && s.at < at + n && s.end > at do
        val from = math.max(s.at, at); val until = math.min(s.end, at + n)
        val rows = slice(s.features.nn, Seq(from - s.at, 0), Seq(until - s.at, hidden))
        e = sliceUpdate(e, reshape(astype(rows, e.dtype), 1, until - from, hidden), Seq(0, from - at, 0),
          Seq(1, until - at, hidden))
    concatenate(Seq.fill(hcCount)(e), -1)

  /** the rotary selector of each frequency (M-RoPE's interleaved sections; none: all by the one position) */
  private lazy val ropeSelector: Array[Int] =
    Places.selector(if mrope.nonEmpty then mrope else Vector(ropeDims / 2), ropeDims / 2)

  /** RoPE of x [1, h, n, d] at the tokens offset.. of a sequence whose pictures are `places`: MLX's rope where they
   * are all text (shifted by the pictures before them), explicit M-RoPE where a picture is among them */
  private def roped(x: Arr, offset: Int, places: Places | Null)(using Scope): Arr =
    if places == null || places.isEmpty then rope(x, ropeDims, false, ropeTheta, 1f, offset)
    else places.plain(offset, x.dim(2)) match
      case Some(d) => rope(x, ropeDims, false, ropeTheta, 1f, offset + d)
      case None => Places.rope(x, places.positions(offset, x.dim(2)), ropeDims, ropeTheta, ropeSelector)

  /** A PICTURE in a sequence: its `rows` × `cols` tokens (`<|image_pad|>` in the prompt) from index `at` on take
   * `features` [rows·cols, hidden] (the vision tower's) in place of their embeddings, and M-RoPE positions; the
   * features are moved to the state, dropped once the prompt is read past them */
  override def picture(state: Model.State, at: Int, rows: Int, cols: Int, features: Arr): Unit =
    val st = state.asInstanceOf[Qwen4State]
    st.places.spans.indexWhere(_.at == at) match
      case -1 => st.places.add(at, rows, cols, features.retain(st.pictures))
      // restored with it, partly read (a checkpoint inside it): its features again for the rest
      case i if st.places.spans(i).features == null && st.offset < st.places.spans(i).end =>
        st.places.spans = st.places.spans.updated(i, st.places.spans(i).copy(features = features.retain(st.pictures)))
      case _ => ()

  /** the layer i's output on the streams, its state moved on */
  def layer(i: Int, x0: Arr, state: Qwen4State, ids: Array[Int])(using Scope): Arr =
    val x = ples.get(i).fold(x0)(p => add(x0, p(x0, ids, state.ple(i))))
    block(blocks(i), x, state.caches(i), state.index.getOrElse(i, null))

  // A BATCHED DECODE STEP (`stepMany`): one token of each of B sequences. What a step spends its time on — the
  // hyper-connections, the streams' back-writes, the experts (one pass over the B rows' picks) — runs on the B rows
  // at once; what is a sequence's own — its PLE history, its attention's cache and indexer, its linear state — row by row
  private def rowOf(t: Arr, r: Int)(using Scope): Arr =
    slice(t, Seq.fill(t.ndim)(0).updated(1, r), t.shape.updated(0, 1).updated(1, r + 1))

  private def layerMany(i: Int, x0: Arr, sts: Seq[Qwen4State], toks: Array[Int])(using Scope): Arr =
    val l = blocks(i)
    val b = sts.length
    val x = ples.get(i).fold(x0) { p =>
      add(x0, concatenate((0 until b).map(r => p(rowOf(x0, r), Array(toks(r)), sts(r).ple(i))), 1))
    }
    val (mixed, gate) = l.attnHyper(x)
    // the layer is the same for every row: the projections run on the B rows at once, and only a sequence's own part
    // (its RoPE at its offset, its cache, its indexer, its linear state) a row at a time
    val branch = sts.head.caches(i) match
      case _: LinearState => linearRows(l, mixed, sts.map(_.caches(i).asInstanceOf[LinearState]))
      case _: LongKv => attentionRows(l, mixed, sts.map(_.caches(i).asInstanceOf[LongKv]), sts.map(_.index(i)))
    val (a, pre) = backThen(x, branch, gate.nn, l.mlpHyper)
    val (mixed2, gate2) = l.mlpHyper(a, pre)
    back(a, moe(l, mixed2), gate2.nn)

  override def stepMany(ids: Arr, states: Seq[Model.State])(using s: Scope): Arr =
    if states.length == 1 then super.stepMany(ids, states)
    else
      val sts = states.map(_.asInstanceOf[Qwen4State])
      val toks = ids.toInts
      copies.pass(1, sts.iterator.map(_.offset).max)
      var x = Scope(s)(embedStreams(ints(toks, 1, toks.length)))
      for i <- 0 until layers do
        val prev = x
        x = Scope(s)(layerMany(i, prev, sts, toks))
        s.release(prev)
      val out = Scope(s)(lmHead(mixed(x)))
      s.release(x)
      out

  /** a layer's attention (or linear) and experts on the streams x, its cache and indexer moved on */
  private def block(l: Layer, x: Arr, cache: LinearState | LongKv, index: IndexState | Null)(using Scope): Arr =
    val (mixed, gate) = stage("attnHyper")(l.attnHyper(x))
    val branch = stage(if l.linear then "linear" else "attention")(cache match
      case s: LinearState => linearAttention(l, mixed, s)
      case c: LongKv => attention(l, mixed, c, index.nn))
    val (a, pre) = stage("back1")(backThen(x, branch, gate.nn, l.mlpHyper))
    val (mixed2, gate2) = stage("mlpHyper")(l.mlpHyper(a, pre))
    val m = stage("moe")(moe(l, mixed2))
    stage("back2")(back(a, m, gate2.nn))

  /** the shared expert's gate projection of layer 0 in float32 from the dequantized weights: the true value */
  private def exactSharedGate(x: Arr)(using Scope): Arr =
    val pre = s"${P}layers.0.mlp.shared_expert.gate_proj"
    val (gs, b) = quantized(pre)
    val wd = astype(dequantize(w(s"$pre.weight"), w(s"$pre.scales"), w(s"$pre.biases"), gs, b), Dtype.Float32)
    matmul(astype(x, Dtype.Float32), transpose(wd, 1, 0))

  /** layer 0's pieces, each on the REFERENCE's own input (mlx_vlm's, dump_ops.py): where our numbers leave its */
  private[llm] def probe0(ref: Map[String, Arr])(using Scope): Vector[(String, Arr)] =
    val l = blocks(0)
    def bf(a: Arr) = astype(a, Dtype.BFloat16)
    val (m1, g1) = l.attnHyper(bf(ref("streams_in")))
    val lin = linearAttention(l, bf(ref("attn_mixed")), LinearState())
    val (m2, g2) = l.mlpHyper(bf(ref("after_attn")))
    val mo = moe(l, bf(ref("mlp_mixed")))
    val gates = softmax(matmul(bf(ref("mlp_mixed")), transpose(l.router, 1, 0)), -1)
    // the experts' and the shared expert's parts: the routing as ours (the gates equal the reference's)
    val x = bf(ref("mlp_mixed"))
    val n = x.dim(1)
    val k = expertsPerToken
    val inds = slice(argpartition(gates, experts - k, -1), Seq(0, 0, experts - k), Seq(1, n, experts))
    def at(t: (Arr, Arr, Arr, Int, Int), u: Arr, idx: Arr) = gatherQmm(u, t._1, t._2, t._3, idx, transpose = true, t._4, t._5, true)
    val flat = reshape(inds, n * k)
    val order = argsort(flat, 0)
    val inverse = argsort(order, 0)
    val rows = take(reshape(expandDims(expandDims(x, -2), -2), n, 1, hidden), floorDivide(order, astype(int(k), order.dtype)), 0)
    val sortedIdx = take(flat, order, 0)
    val y = squeeze(reshape(take(at(l.experts._3, swiglu(at(l.experts._1, rows, sortedIdx), at(l.experts._2, rows, sortedIdx)),
      sortedIdx), inverse, 0), 1, n, k, 1, hidden), -2)
    val sh = l.sharedDown(swiglu(l.sharedGate(x), l.sharedUp(x)))
    Vector("attn_mixed" -> m1, "attn_gate" -> g1.nn, "linear_out" -> lin, "mlp_mixed" -> m2, "mlp_gate" -> g2.nn,
      "moe_out" -> mo, "router_gates" -> gates, "experts_y" -> y, "shared_y" -> sh,
      "shared_scaled" -> multiply(sigmoid(l.sharedRouter(x)), sh), "sh_gate" -> l.sharedGate(x),
      "sh_up" -> l.sharedUp(x), "sh_gate_exact" -> exactSharedGate(x), "sh_act" -> swiglu(l.sharedGate(x), l.sharedUp(x)), "sh_down" -> sh)

  /** a fresh state: nothing fed yet (the PLE's history all eos) */
  def newState(): Qwen4State = Qwen4State(
    blocks.map(l => if l.linear then LinearState() else LongKv(kvHeads, headDim, Qwen4.kvSnapBits)),
    ples.keys.map(i => i -> PleState(Array.fill(ngramSize - 1)(ngramEos))).toMap,
    blocks.filterNot(_.linear).map(l => l.i -> IndexState()).toMap, indexerCompress)

  override def foresee(prompt: Array[Int], from: Int, until: Int): Unit =
    if Qwen4.rowsAhead && until > from then ples.values.foreach(_.foresee(prompt, from, until))

  /** the final mixer of the streams: [1, n, H] */
  def mixed(x: Arr)(using Scope): Arr = mixer(x)._1

  // ---- THE N-GRAM TABLE'S ROWS LEARNED (`PleRows`): a text taught as changes of the rows its tokens read

  /** the PLE layers (0-based) and the width of their rows */
  def pleLayersWidth: (Vector[Int], Int) = (ples.keys.toVector.sorted, ples.values.headOption.fold(0)(_.width))

  /** the rows each PLE layer reads for `ids` (from a fresh state), each once */
  def pleRows(ids: Array[Int]): Map[Int, Array[Long]] =
    ples.map((i, p) => i -> NGram.rows(config, p.index, Array.fill(ngramSize - 1)(ngramEos), ids, ngramEos).flatten
      .distinct)

  /** the rows each PLE layer reads at the positions from `from` on: an answer's own, not its prompt's */
  def pleRowsFrom(ids: Array[Int], from: Int): Map[Int, java.util.HashSet[Long]] =
    ples.map { (i, p) =>
      val set = java.util.HashSet[Long]()
      NGram.rows(config, p.index, Array.fill(ngramSize - 1)(ngramEos), ids, ngramEos).drop(from)
        .foreach(_.foreach(r => set.add(r)))
      i -> set
    }

  /** the changes of rows in force (by PLE layer; empty: the table as it is), to put on and take off as an adapter */
  def pleChanges: Map[Int, java.util.Map[Long, Array[Float]]] =
    ples.flatMap((i, p) => Option(p.changes).map(c => i -> c.nn))
  def pleChanges_=(c: Map[Int, java.util.Map[Long, Array[Float]]]): Unit =
    ples.foreach((i, p) => p.changes = c.getOrElse(i, null))

  /** ONE SESSION'S rows learned (`Session(prepare = ...)`): its states read them, the model's own stay as they are —
   * sessions with other rows, or none, run beside it in the same batch */
  def pleFor(c: Map[Int, java.util.Map[Long, Array[Float]]]): Model.State => Unit =
    case s: Qwen4State => s.ple.foreach((i, p) => p.changes = c.getOrElse(i, null))
    case _ => ()

  /** the mean cross-entropy of `ids`' tokens from `from` on, each predicted from those before: the logits [1, n, V] */
  private def nll(logits: Arr, ids: Array[Int], from: Int)(using Scope): Arr =
    val n = ids.length
    val l = astype(logits, Dtype.Float32)
    val pred = reshape(slice(l, Seq(0, from - 1, 0), Seq(1, n - 1, vocab)), n - from, vocab)
    val ce = subtract(logsumexp(pred, 1), reshape(takeAlong(pred, ints(ids.drop(from), n - from, 1), 1), n - from))
    divide(sum(ce, 0), scalar((n - from).toFloat))

  /** the loss of `ids` from `from` on, the rows' changes in force (no gradient: the fast path) */
  def pleLoss(ids: Array[Int], from: Int): Float =
    require(ids.length <= Qwen4.chunk && from >= 1 && from < ids.length, "pleLoss: one chunk, an answer after a token")
    val s = new Scope
    val st = newState()
    try nll(run(ids, st, all = true)(using s), ids, from)(using s).itemFloat
    finally { st.close(); s.close() }

  /** the logits after each of `ids` from `from` - 1 on, the last left out: [n - from, V] (one chunk, a state of its
   * own) — on the mapped weights: refused on hot experts, whose copies `squeezeExperts` does not change */
  def answerLogits(ids: Array[Int], from: Int)(using s: Scope): Arr =
    require(ids.length <= Qwen4.chunk && from >= 1 && from < ids.length, "answerLogits: one chunk, an answer")
    require(expertSlots == 0, "answerLogits: the model is on hot experts")
    val st = newState()
    try
      val l = slice(run(ids, st, all = true), Seq(0, from - 1, 0), Seq(1, ids.length - 1, vocab))
      reshape(l, ids.length - from, vocab).eval()
    finally st.close()

  /**
   * THE GRADIENT OF THE LOSS BY THE ROWS READ (each PLE layer's `pleRows(ids)`, [m, width] floats in their order),
   * and the loss. LAYER BY LAYER, so only one layer's graph is ever held: the streams entering each layer kept from a
   * pass with no gradient (the kernels), then from the head down, the cotangent of a layer's output taken back
   * through that layer alone (its fresh state: one chunk, as the pass had it) — `valueAndGrad` of Σ(layer(x) · g) by
   * x is Jᵀg. The same gradient as one graph of the whole would give (the delta rule by ops there, the kernel in the
   * pass: they agree to rounding), in the memory of a layer: a graph of all 40 layers held ~2 MB of delta-rule state
   * a position and linear layer, 7.5 GB for 128 tokens.
   */
  def pleGradient(ids: Array[Int], from: Int): (Float, Map[Int, (Array[Long], Array[Float])]) =
    val n = ids.length
    require(ples.nonEmpty, "pleGradient: a model with no PLE")
    require(n >= 8 && n <= Qwen4.chunk && from >= 1 && from < n, "pleGradient: 8 to one chunk of tokens, an answer")
    val lowest = ples.keys.min
    val rows = pleRows(ids)
    val s = new Scope
    try
      // the pass with no gradient: the streams entering each layer from the lowest PLE layer on
      val xs = new Array[Arr | Null](layers + 1)
      val st = newState()
      try
        var x = Scope(s)(embedStreams(ints(ids, 1, n))).eval()
        for i <- 0 until layers do
          if i >= lowest then xs(i) = x
          val next = Scope(s)(layer(i, x, st, ids)).eval()
          if i < lowest then s.release(x)
          x = next
        xs(layers) = x
      finally st.close()
      // the loss and its cotangent at the last layer's output (the final mix is a Hyper: by ops, as below)
      differentiable = true
      val (loss, top) =
        try valueAndGrad(Seq(xs(layers).nn), Seq(0))(in => nll(lmHead(mixed(in(0))), ids, from))(using s)
        finally differentiable = false
      val lossValue = loss.itemFloat
      s.release(xs(layers).nn)
      var g = top.head.eval()
      val grads = scala.collection.mutable.Map.empty[Int, (Array[Long], Array[Float])]
      differentiable = true
      try
        for i <- (layers - 1) to lowest by -1 do
          val ple = ples.get(i)
          val p0 = ple.map(p => zeros(Seq(rows(i).length, p.width), Dtype.Float32)(using s))
          val argnums = (if i > lowest then Seq(0) else Nil) ++ p0.map(_ => 1)
          val cot = g
          val (_, gs) = valueAndGrad(xs(i).nn +: p0.toSeq, argnums) { in =>
            val fresh = newState()
            ple.foreach(p => p.learning = (rows(i).zipWithIndex.toMap, in(1)))
            try
              val y = layer(i, in(0), fresh, ids)
              sum(reshape(multiply(astype(y, Dtype.Float32), astype(cot, Dtype.Float32)), n * streamDim), 0)
            finally
              ple.foreach(_.learning = null)
              fresh.close()
          }(using s)
          s.release(xs(i).nn)
          p0.foreach(s.release)
          if i > lowest then
            val next = gs.head.eval()
            s.release(g)
            g = next
          if ple.nonEmpty then grads(i) = (rows(i), gs.last.toFloats)
      finally differentiable = false
      (lossValue, grads.toMap)
    finally
      s.close()
      Mlx.clearCache()

  /** the logits [1, m, vocab] after the last token of `ids` (m = 1) or after each token of the last chunk (`all`),
   * the state moved on by them — a long prompt in chunks of `chunk` tokens (the sparse selection's mask is chunk ×
   * context) */
  private def run(ids: Array[Int], states: Qwen4State, all: Boolean)(using s: Scope): Arr =
    val h = forward(ids, states, keepAll = false)
    val out = Scope(s) {
      val m = mixed(h)
      val n = m.dim(1)
      lmHead(if all then m else slice(m, Seq(0, n - 1, 0), Seq(1, n, hidden)))
    }
    s.release(h)
    out

  /** THE STREAMS [1, m, hc·H] after the last layer (before the final mixer), the state moved on: of the last chunk of
   * `ids`, or with `keepAll` of every token (a draft layer is fed all of a prompt's) */
  private def forward(ids: Array[Int], states: Qwen4State, keepAll: Boolean)(using s: Scope): Arr =
    var kept = Vector.empty[Arr]
    var h: Arr | Null = null
    for part <- ids.grouped(Qwen4.chunk) do
      val at = states.offset
      copies.pass(part.length, at)
      var x = Scope(s)(embedStreams(ints(part, 1, part.length), at, states.places))
      if !states.places.isEmpty then states.places.readPast(at + part.length, states.pictures)
      for i <- 0 until layers do
        val prev = x
        x = Scope(s)(layer(i, prev, states, part))
        s.release(prev)
      if keepAll then kept :+= x.eval()
      else
        if h != null then s.release(h.nn)
        // a decode step's pass started, not waited for: the head and the pick are built while the GPU works
        // (`Qwen4.endAhead`; a prompt's chunk is waited for, as before)
        h = if Qwen4.endAhead && part.length <= 8 then x.evalAsync() else x.eval()
    if !keepAll then h.nn
    else if kept.size == 1 then kept.head
    else
      val all = Scope(s)(concatenate(kept, 1)).eval()
      kept.foreach(s.release)
      all

  // THE DRAFT LAYER (multi-token prediction): the token after the next guessed from the streams that chose the next
  // and the next's embedding — fused (the embedding projected, the streams normed together and projected each), a full
  // attention layer of its own (`mtp.layers.0`, hyper-connections, indexer, experts), the final mixer for the logits
  private val mtpLayer: Layer | Null =
    if weights.contains("mtp.fc_embedding.weight") then Layer(layers, "mtp.layers.0", false) else null
  private lazy val mtpMixer = Hyper("mtp.hyper_connection_mixer", false)
  private lazy val mtpFcEmbedding = lin("mtp.fc_embedding")
  private lazy val mtpFcHidden = lin("mtp.fc_hidden")
  private lazy val mtpEmbedNorm = centred("mtp.pre_fc_norm_embedding.weight")
  private lazy val mtpHiddenNorm = centred("mtp.pre_fc_norm_hidden.weight")

  override def newDraft(): Model.Draft | Null =
    if mtpLayer == null then null else Qwen4Draft(LongKv(kvHeads, headDim), IndexState(), indexerCompress)

  override def draft(h0: Arr, ids: Arr, d: Model.Draft)(using s: Scope): Arr =
    val dr = d.asInstanceOf[Qwen4Draft]
    val n = ids.dim(1)
    // a draft's own output carries its mixed hidden after the streams: only the streams are the next draft's input
    val h = if h0.dim(2) == streamDim then h0 else Scope(s)(slice(h0, Seq(0, 0, 0), Seq(1, n, streamDim)))
    val x = Scope(s) {
      val e = reshape(embed.rows(reshape(ids, n)), 1, n, hidden)
      val pe = mtpFcEmbedding(astype(multiply(rmsNorm(astype(e, Dtype.Float32), none, eps), mtpEmbedNorm), e.dtype))
      val hs = reshape(astype(multiply(rmsNorm(astype(h, Dtype.Float32), none, eps), mtpHiddenNorm), h.dtype),
        1, n, hcCount, hidden)
      val ph = mtpFcHidden(hs)
      reshape(add(expandDims(pe, -2), ph), 1, n, streamDim)
    }
    val streams = Scope(s)(block(mtpLayer.nn, x, dr.kv, dr.index))
    s.release(x)
    val y = Scope(s)(concatenate(Seq(streams, mtpMixer(streams)._1), -1))
    s.release(streams)
    if h.ne(h0) then s.release(h)
    y

  override def hiddenStates(ids: Arr, state: Model.State, all: Boolean)(using s: Scope): Arr =
    val h = forward(ids.toInts, state.asInstanceOf[Qwen4State], keepAll = all)
    if all then h
    else
      val n = h.dim(1)
      val last = Scope(s)(slice(h, Seq(0, n - 1, 0), Seq(1, n, streamDim)))
      s.release(h)
      last

  /** the logits of streams [1, n, hc·H] (a trunk pass's), or of a draft's output (streams, then its mixed hidden) */
  override def head(h: Arr)(using s: Scope): Arr = Scope(s) {
    if h.dim(2) == streamDim then lmHead(mixed(h))
    else lmHead(slice(h, Seq(0, 0, streamDim), Seq(1, h.dim(1), streamDim + hidden)))
  }

  /** the logits [1, vocab] after the last of `ids`, the state moved on by them */
  def logits(ids: Array[Int], states: Qwen4State)(using s: Scope): Arr =
    val out = run(ids, states, all = false)
    reshape(out, 1, vocab)

  // ---- the Model interface (okay-llm / okay-mlx): ids on the device, logits [1, 1, V]
  def logits(ids: Arr, state: Model.State)(using Scope): Arr =
    reshape(logits(ids.toInts, state.asInstanceOf[Qwen4State]), 1, 1, vocab)
  def logitsAll(ids: Arr, state: Model.State)(using Scope): Arr =
    require(ids.dim(1) <= Qwen4.chunk, "logitsAll: guesses, not a prompt")
    run(ids.toInts, state.asInstanceOf[Qwen4State], all = true)
  def restore(snapshot: Model.Snapshot): Qwen4State =
    val st = newState()
    val sn = snapshot.asInstanceOf[Qwen4.Snapshot]
    st.caches.zip(sn.snaps).foreach {
      case (c: LongKv, k: KvCache.Snap) => c.restore(k)
      case (l: LinearState, k: LinearState.Snap) => l.restore(k)
      case _ => sys.error("a snapshot of another model")
    }
    st.ple.foreach((i, p) => p.restore(sn.ple(i)))
    st.index.foreach((i, x) => x.restore(sn.index(i)))
    st.places.spans = sn.places
    st
  def snapshotOf(tensors: Map[String, Arr], meta: Map[String, String], owner: Scope): Model.Snapshot =
    Qwen4.Snapshot(
      blocks.map(l => if l.linear then LinearState.Snap(new Scope, tensors.get(s"${l.i}.conv").orNull,
        tensors.get(s"${l.i}.state").orNull) else KvCache.snapOf(l.i, tensors, meta, kvHeads, headDim)),
      ples.keys.map(i => i -> PleState.Snap(new Scope,
        meta.get(s"$i.ple.tokens").filter(_.nonEmpty).map(_.split(',').map(_.toInt)).getOrElse(Array.empty[Int]),
        tensors.get(s"$i.ple.window").orNull)).toMap,
      blocks.filterNot(_.linear).map(l => l.i -> IndexState.Snap(new Scope, tensors.get(s"${l.i}.idx.raw").orNull, null,
        tensors.get(s"${l.i}.idx.blocks").orNull, meta.get(s"${l.i}.idx.count").map(_.toInt).getOrElse(0))).toMap,
      owner)

  def close(): Unit =
    own.close()
    Mlx.clearCache()

object Qwen4Load:
  /** the bytes of the n-gram tables in the files: read from the headers alone (nothing aligned or mapped) — they stay on
   * disk, their rows read by range, so the model's memory is its files minus these (35.2 GB of files, ~22 GB) */
  def tableBytes(dir: Path): Long =
    val config = Qwen4Config(Json.fromText(Files.readString(dir.resolve("config.json"))))
    val tables = Qwen4Names.tables(config).toSet
    SafeTensors.shards(dir).map(SafeTensors.header).flatMap(_.tensors.collect { case (k, t) if tables(k) =>
      val Vector(from, to) = t("data_offsets").list.map(_.long): @unchecked
      to - from
    }).sum

  /** the weights of the trunk, mapped: the n-gram tables, the vision tower and the MTP head left unread. `layers` > 0:
   * only the first that many (a bench of a layer's cost on the real weights, a fifth of the memory for 8) */
  def apply(dir: Path, mapped: Boolean = SafeTensors.mappedByDefault, expertSlots: Int = 0, layers: Int = 0): Qwen4 =
    Mlx.init()
    // MLX keeps freed buffers for reuse: after a long prompt 7 GB of them beside the 20 GB of weights made a step 5×
    // slower (the weights paged out). A small limit: prefill 380 tok/s, decode 34 tok/s at 12k tokens (SPRINT.md).
    // MLX_SCALA_CACHE_GB changes it; a limit the process set itself stays (`Mlx.defaultCacheLimit`)
    Mlx.defaultCacheLimit()
    val whole = Qwen4Config(Json.fromText(Files.readString(dir.resolve("config.json"))))
    val config = if layers <= 0 || layers >= whole.layers then whole
      else whole.copy(layers = layers, layerTypes = whole.layerTypes.take(layers))
    val own = new Scope
    given Scope = own
    val want = (Qwen4Names.trunk(config) ++ Qwen4Names.mtp(config)).toSet
    val hot = expertSlots > 0 && config.experts > expertSlots
    require(!hot || mapped, "hot experts need the weights mapped")
    // the experts mapped cold when hot: their pages read only as the GPU uses them
    val expertTensor = (k: String) => hot && k.contains(".mlp.switch_mlp.")
    val all = SafeTensors.shards(dir).flatMap(SafeTensors.load(_, mapped, SafeTensors.alignInPlace, expertTensor)).toMap
    val (trunk, rest) = all.partition((k, _) => want(k))
    rest.values.foreach(own.release)
    evalAll(trunk.values.toSeq)
    // the n-gram tables: where their bytes are in the files — their rows are read as a prompt asks
    val tables = Qwen4Names.tables(config).toSet
    val located = SafeTensors.shards(dir).flatMap(SafeTensors.locate(_, SafeTensors.alignInPlace)).toMap
      .filter((k, _) => tables(k))
    // the caches of `n` hot experts a layer, made now or later (`reslot`): the experts' places in the files
    // `of`: the layers asked for, by their experts' name
    def hotFor(n: Int, of: String => Boolean): Map[String, ExpertCache] =
      if !mapped || config.experts <= 0 || n <= 0 || n >= config.experts then Map.empty
      else
        val where = SafeTensors.shards(dir).flatMap(SafeTensors.locate(_, SafeTensors.alignInPlace)).toMap
        (0 until config.layers).map(i => s"${Qwen4Names.P}layers.$i.mlp.switch_mlp").filter(of).map { prefix =>
          val parts = for m <- Vector("gate_proj", "up_proj", "down_proj"); t <- Vector("weight", "scales", "biases")
            yield where(s"$prefix.$m.$t")
          prefix -> ExpertCache(n, config.experts, parts, own)
        }.toMap ++ Option("mtp.layers.0.mlp.switch_mlp")
          .filter(p => of(p) && where.contains(s"$p.gate_proj.weight")).map { p =>
          val parts = for m <- Vector("gate_proj", "up_proj", "down_proj"); t <- Vector("weight", "scales", "biases")
            yield where(s"$p.$m.$t")
          p -> ExpertCache(n, config.experts, parts, own)
        }
    Qwen4(config, trunk, own, located, if hot then hotFor(expertSlots, _ => true) else Map.empty, hotFor)

/** Qwen4's draft layer's state: its KV cache and its indexer's; the positions set back drop the guesses past them */
final class Qwen4Draft(val kv: LongKv, val index: IndexState, ratio: Int) extends Model.Draft:
  def offset: Int = kv.offset
  def offset_=(at: Int): Unit =
    kv.offset = at
    index.truncate(at, ratio)
  def close(): Unit =
    kv.close()
    index.close()
