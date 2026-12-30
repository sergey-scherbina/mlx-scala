package mlx.llm

import okay.effects.json.Json

import java.nio.file.{Files, Path}
import mlx.*

/** A LANGUAGE MODEL on MLX: the next token's logits after some, its state (caches) carried from call to call */
trait Model:
  def newState(): Model.State
  /** a state as a snapshot of one was taken */
  def restore(snapshot: Model.Snapshot): Model.State
  /** a snapshot from its tensors and metadata (as `Snapshot.tensors`, `.meta` gave them: a file's), owned by `owner` */
  def snapshotOf(tensors: Map[String, Arr], meta: Map[String, String], owner: Scope): Model.Snapshot
  /** a snapshot from KV blocks a store loaded (layer → the cache they are) and a file's other tensors and metadata,
   * owned by `owner`: the blocks share a store's arrays. By default the file's whole tensors */
  def snapshotOfBlocks(blocks: Map[Int, KvCache.Snap], tensors: Map[String, Arr], meta: Map[String, String],
      owner: Scope): Model.Snapshot = snapshotOf(tensors, meta, owner)
  /** the next token's logits after `ids` [1, n], the state moved on by n */
  def logits(ids: Arr, state: Model.State)(using Scope): Arr
  /** a PICTURE in the sequence: its tokens at..at + rows·cols, `features` [rows·cols, hidden] read in place of their
   * embeddings (a handle of the caller's: the state keeps one of its own). Only a model that sees (Qwen4) */
  def picture(state: Model.State, at: Int, rows: Int, cols: Int, features: Arr): Unit =
    sys.error("this model sees no pictures")
  /** the tokens from..until of a prompt will be fed after those before them: what a model reads from the disk for them
   * may be read now, in the background. Only a hint: nothing is fed */
  def foresee(prompt: Array[Int], from: Int, until: Int): Unit = ()
  /** the logits after each of `ids` [1, n]: [1, n, V], the state moved on by n — n guesses checked in one pass */
  def logitsAll(ids: Arr, state: Model.State)(using Scope): Arr
  /** the hidden states after the last norm, of the last of `ids` [1, n] or of each: [1, 1 or n, H], the state moved
   * on by n — the logits by `head`, a draft layer's input (`draft`) */
  def hiddenStates(ids: Arr, state: Model.State, all: Boolean)(using Scope): Arr = sys.error("no hidden states")
  /** the logits of hidden states [1, n, H]: [1, n, V] */
  def head(h: Arr)(using Scope): Arr = sys.error("no hidden states")
  /** for training, B sequences at once (`ids` [B, n], padded on the right), no state: [B, n, H] after the last
   * norm, a gradient through every op */
  def hiddenBatch(ids: Arr)(using Scope): Arr = sys.error("no batched training pass")
  /** for training, a trie of tokens (`parent(j) < j`, −1 at a root) in one pass, each token attending to its
   * ancestors, its position its depth: [1, n, H] — examples sharing a prefix run it once */
  def hiddenTree(ids: Array[Int], parent: Array[Int])(using Scope): Arr = sys.error("no tree training pass")
  /** a state for the model's draft layer (multi-token prediction: the next token's next guessed), or null: it has
   * none */
  def newDraft(): Model.Draft | Null = null
  /** whether a state can be cut back (`State.truncate`): a pure KV cache can, a recurrent state cannot */
  def canTruncate: Boolean = false
  /** the draft layer on hidden states `h` [1, n, H] (`hiddenStates`', or its own) and the token after each [1, n]: its
   * hidden states [1, n, H] — the logits of the token after those by `head` — the draft's state moved on by n */
  def draft(h: Arr, ids: Arr, d: Model.Draft)(using Scope): Arr = sys.error("no draft layer")
  /** ONE TOKEN FOR EACH OF B SEQUENCES — a batched decode step: `ids` [1, B], row r fed to `states(r)`; the logits
   * [1, B, V]. By default each row apart (right for any model); a model may run the work the rows share (the
   * projections, the MLP, the experts: reading the weights) once for all — then the logits are close to the rows'
   * apart, not bit-exact (a product over B rows is another kernel than over one) */
  def stepMany(ids: Arr, states: Seq[Model.State])(using s: Scope): Arr =
    Mlx.concatenate(states.indices.map(r => logits(Mlx.slice(ids, Seq(0, r), Seq(1, r + 1)), states(r))), 1)
  /** a mixture of experts' hot experts a layer now (0: all of them, or not a mixture) */
  def expertSlots: Int = 0
  /** its hot experts changed in place, no step running (0: all of them): whether it could — the model, its prefixes
   * and states unchanged otherwise (no reload) */
  def reslot(slots: Int): Boolean = false
  /** the layers on hot experts now (all of a mixture's, or some: the others read all theirs from the mapped file) */
  def hotLayers: Int = 0
  /** hot experts on `layers` layers alone; false: the model cannot do it by layers */
  def reslot(slots: Int, layers: Int): Boolean = false
  /** the hot experts' hits and misses so far (a miss: read from the files) */
  def expertHits: (Long, Long) = (0L, 0L)
  /** the arrays a pass reads from the model's own memory: its weights but the experts of a mixture (mapped, read from
   * the files as picked: the system gives their pages up for free), and the hot experts' buffers — what
   * `Model.touch` reads back to keep an idle model warm */
  def resident: Seq[Arr] = Seq.empty
  def close(): Unit

object Model:
  /** every array read once (a sum each, 64 to an evaluation): what the system paged out while idle comes back now,
   * not in the next request. All resident: milliseconds (a read of memory). On the MLX thread */
  def touch(arrays: Seq[Arr]): Unit =
    arrays.grouped(64).foreach { g =>
      val s = new Scope
      try
        given Scope = s
        Mlx.evalAll(g.map(a => Mlx.sum(Mlx.reshape(a, a.shape.product), 0)))
      finally s.close()
    }

  /** the weights of a model but a mixture's experts (`.mlp.switch_mlp.`: mapped, read from the files as picked) */
  def ownWeights(weights: Map[String, Arr]): Seq[Arr] =
    weights.collect { case (k, a) if !k.contains(".mlp.switch_mlp.") => a }.toSeq

  /** what a model keeps between calls: caches */
  trait State:
    def close(): Unit
    /** the state as it is now, kept: a prompt's prefix not computed again (`PrefixCache`) */
    def snapshot(): Snapshot
    /** where it is now, to come back to (`rewind`): guesses checked, some of them wrong */
    def checkpoint(): Checkpoint
    /** back to `c` with `keep` of the tokens fed since kept: true — or false when only `c` itself can be come back
     * to (a recurrent state keeps no position but its last), the caller to feed those `keep` again */
    def rewind(c: Checkpoint, keep: Int): Boolean
    /** cut back to `at` positions (a snapshot past the prompt reused): whether it could — a recurrent state cannot */
    def truncate(at: Int): Boolean = false
    /** what it holds on the GPU now (`Model.Bytes`) — on the MLX thread: it reads the arrays */
    def bytes: Bytes = Bytes(0L, 0L, 0L)
  /** a live state's memory, bytes: its KV blocks (`kvShared` of them also held by a snapshot of the prefix
   * cache: counted once on the GPU, twice if both are added up) and the rest — recurrent states, PLE windows, indexer
   * keys */
  final case class Bytes(kv: Long, kvShared: Long, other: Long):
    def total: Long = kv + other
    def +(b: Bytes): Bytes = Bytes(kv + b.kv, kvShared + b.kvShared, other + b.other)
  /** a draft layer's state: its positions so far, set back to drop the guesses past them */
  trait Draft:
    def offset: Int
    def offset_=(at: Int): Unit
    def close(): Unit
  /** a state's place, kept for a while */
  trait Checkpoint:
    def close(): Unit
  /** a state kept: what it holds on the GPU, about — a number fixed when it is made (on the MLX thread), so any
   * thread may read it: a status must not touch the arrays (a snapshot closed meanwhile crashed the gateway) */
  trait Snapshot:
    def bytes: Long
    def close(): Unit
    /** what it holds, by name — the buffers cut to what they hold — and its numbers: for a file */
    def tensors(using Scope): Vector[(String, Arr)]
    def meta: Map[String, String]
    /** the KV the snapshot holds as blocks, by layer, for a store that keeps a block once: empty when it keeps no
     * KV blocks (a model with other states too, a quantized cache) */
    def kvBlocks: Vector[(Int, KvCache.Snap)] = Vector.empty
    /** its layers' KV snapshots, whatever else it holds: their blocks counted once by a holder of several */
    def kvSnaps: Vector[KvCache.Snap] = kvBlocks.map(_._2)

  private def modelType(dir: Path): Option[String] =
    val f = dir.resolve("config.json")
    if !Files.exists(f) then None else Json.fromText(Files.readString(f)).field("model_type").map(_.string)

  /** whether `load` loads the model of a directory: its model_type one of those below */
  def loads(dir: Path): Boolean = modelType(dir).exists(Set("qwen3", "qwen3_5", "qwen3_5_moe", "qwen4_moe"))

  /** the model of a directory, by its config.json's model_type; its weights read, or mapped (`SafeTensors`) */
  def load(dir: Path, mapped: Boolean = SafeTensors.mappedByDefault,
      inPlace: Boolean = SafeTensors.alignInPlace, expertSlots: Int = 0, mtp: Boolean = true): Model =
    BigModel.loading(dir, dir.toString)(loadUnlocked(dir, mapped, inPlace, expertSlots, mtp))

  private def loadUnlocked(dir: Path, mapped: Boolean, inPlace: Boolean, expertSlots: Int, mtp: Boolean): Model =
    Mlx.init()
    Mlx.defaultCacheLimit()   // freed buffers bounded, whatever the model (a process's own limit stays)
    modelType(dir).getOrElse(sys.error(s"no config.json in $dir")) match
      case "qwen3" => Qwen3.loadBare(dir, mapped, inPlace)
      case "qwen3_5" | "qwen3_5_moe" => Qwen35.loadBare(dir, mapped, inPlace, expertSlots, mtp)
      case "qwen4_moe" => Qwen4Load(dir, mapped, expertSlots)
      case other => sys.error(s"a model type not supported: $other")
