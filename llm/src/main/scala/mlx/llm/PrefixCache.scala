package mlx.llm

import mlx.Scope
import scala.collection.mutable

/** PROMPTS' PREFIXES KEPT: a model's state snapshot after a prompt's first n tokens, so a prompt beginning with them is
 * computed from there — an agent sends the same system prompt and tools, and the conversation so far, every turn.
 * Snapshots are taken at marks (`Chat.marks`: where messages begin), not anywhere: a linear layer's recurrent state
 * (Qwen3.5, Qwen3.6) cannot be cut back to a shorter prefix, so a prefix is reused whole or not at all. The least
 * recently used go first when the snapshots hold more than `budget` bytes. With a `store`, kept on disk too: a prefix
 * longer than any in memory is loaded from there. SPILLED, NOT LOST (`spill`, with a store): a snapshot the budget
 * pushes out is written to the store as it goes — an agent's own tool calling the same gateway (the weft loop's
 * 4k-token prompts) pushed the agent's conversation out between two of its turns, the next turn computed 1–3k tokens
 * again; on disk its KV blocks are written once (content addressed), a turn adds its own. A state WITHOUT blocks
 * (Qwen4's: written whole, 0.5–0.8 GB at 30–50k tokens) only where it is worth it (`near`): an agent's turn leaves
 * eight snapshots a few dozen tokens apart, each pushing the one before out — 6 GB written a turn, on the disk the
 * weights are read from, and two turns of one conversation filled the store */
final class PrefixCache(var budget: Long = 4L << 30, val store: PrefixStore | Null = null, var spill: Boolean = true):
  private final class Entry(val tokens: Array[Int], val snapshot: Model.Snapshot)
  private val entries = mutable.ArrayBuffer.empty[Entry]     // the most recently used last

  // the totals as numbers, set where the entries change (the MLX thread): read from any thread (a status) without
  // touching the entries or a snapshot's arrays
  @volatile private var count = 0
  @volatile private var held = 0L
  def size: Int = count
  def bytes: Long = held
  // A BLOCK HELD ONCE: a conversation's snapshots share their KV blocks (each turn's the one before and more), so a
  // block counts the first time a snapshot holds it and stops counting when the last one goes — summed per snapshot
  // the bytes were a multiple of what the GPU held (20 turns of an agent: ~10×)
  private val blocks = mutable.HashMap.empty[(KvCache.Blocks, Int), Int]
  private def shared(s: Model.Snapshot): Iterator[(KvCache.Blocks, Int, Long)] =
    s.kvSnaps.iterator.filter(_.blockIds.nonEmpty).flatMap(k => k.blockIds.iterator.map(id => (k.store.nn, id, k.blockBytes)))
  // what a snapshot holds that is its own: its states, its copies (a quantized or a dense KV)
  private def own(s: Model.Snapshot): Long = s.bytes - s.kvSnaps.filter(_.blockIds.nonEmpty).map(_.bytes).sum
  private def put(e: Entry): Unit =
    entries += e
    held += own(e.snapshot) + shared(e.snapshot).map { (st, id, b) =>
      val n = blocks.getOrElse((st, id), 0)
      blocks((st, id)) = n + 1
      if n == 0 then b else 0L
    }.sum
    count = entries.size
  private def drop(i: Int): Unit =
    val e = entries.remove(i)
    held -= own(e.snapshot) + shared(e.snapshot).map { (st, id, b) =>
      val n = blocks((st, id))
      if n == 1 then { blocks.remove((st, id)); b } else { blocks((st, id)) = n - 1; 0L }
    }.sum
    count = entries.size
    e.snapshot.close()

  /** whether what `e` holds is all but there without it: a longer snapshot of its conversation in memory, and on disk
   * a prefix at most `PrefixCache.spillGap` tokens shorter (what a prompt parting between the two computes again) */
  private def near(e: Entry): Boolean =
    val n = e.tokens.length
    KvCache.tableOf(e.snapshot).isEmpty &&
      entries.exists(o => o.tokens.length > n && PrefixCache.startsWith(o.tokens, e.tokens)) &&
      store.nn.best(e.tokens, n - PrefixCache.spillGap - 1).isDefined

  /** the least recently used pushed out by the budget: on disk first (`spill`), unless `near` */
  private def evict(): Unit =
    val e = entries(0)
    if spill && store != null && !near(e) then
      try
        val n = store.nn.size
        store.nn.save(e.tokens, e.snapshot)
        if store.nn.size > n then spilledCount += 1
      catch case t: Throwable => System.err.println(s"prefix cache: ${e.tokens.length} tokens not spilled ($t)")
    drop(0)

  /** how many snapshots the budget pushed out were written to the store */
  @volatile private var spilledCount = 0
  def spilled: Int = spilledCount

  /** the budget smaller (another gateway on the machine needs the memory): the least recently used dropped NOW, not
   * at the next add. The bytes given back */
  def trim(): Long =
    val before = bytes
    while bytes > budget && entries.size > 1 do evict()
    before - bytes

  /** the `n` most recently used snapshots read once (`Model.touch`), their order kept: an agent's next turn finds
   * its prefix in memory, not paged out while idle. How many. On the MLX thread */
  def touch(n: Int): Int =
    val newest = entries.takeRight(n).toVector
    newest.foreach { e =>
      val s = new Scope
      try
        given Scope = s
        Model.touch(e.snapshot.tensors.map(_._2))
      finally s.close()
    }
    newest.size

  /** the prefix kept for `prompt`: with `atOrPast`, the smallest snapshot at or past its end whose tokens begin the
   * same (the caller cuts it back - the read depth of `ContextLogSuite.depthFor`), else the longest shorter one. Its
   * length and snapshot; the length may exceed the prompt's */
  def lookup(prompt: Array[Int], atOrPast: Boolean = false): Option[(Int, Model.Snapshot)] =
    def touch(e: Entry): (Int, Model.Snapshot) =
      entries -= e
      entries += e
      (e.tokens.length, e.snapshot)
    val past =
      if !atOrPast || prompt.isEmpty then None
      else entries.filter(e => e.tokens.length >= prompt.length && PrefixCache.startsWith(e.tokens, prompt))
        .minByOption(_.tokens.length)
    past match
      case Some(e) => Some(touch(e))
      case None =>
        val fromDiskPast =
          if !atOrPast || prompt.isEmpty || store == null then None
          else store.nn.bestAtOrPast(prompt)
            .flatMap(n => store.nn.load(prompt, n, atOrPast = true)).map { (tokens, snap) =>
              keep(tokens, snap)
              (tokens.length, snap)
            }
        fromDiskPast.orElse {
          val best = entries.filter(e => e.tokens.length < prompt.length && PrefixCache.startsWith(prompt, e.tokens))
            .maxByOption(_.tokens.length)
          val inMemory = best.fold(0)(_.tokens.length)
          val fromDisk =
            if store == null then None
            else store.nn.best(prompt, inMemory).flatMap(n => store.nn.load(prompt, n)).map { (tokens, snap) =>
              keep(tokens, snap)
              (tokens.length, snap)
            }
          fromDisk.orElse(best.map(touch))
        }

  /** a prefix's snapshot kept (the cache owns it now); written to the store too when `durable` — a prompt's first
   * mark (the system prompt and the tools, the same across conversations and restarts), not each turn's (a long
   * conversation would write hundreds of megabytes a turn). A SHORT one is written when it is computed the second
   * time: it was asked for again and memory had lost it. A gateway's own questions to its model (which calculator,
   * is that all: heads of 582, 205 and 116 tokens) were read anew in 38 of 53, 5.1 s for 1.6 on Qwen4; the head of
   * a prompt never repeated is not written (a hybrid model's state is tens of megabytes however short it is) */
  def add(tokens: Array[Int], snapshot: Model.Snapshot, durable: Boolean = false): Unit =
    keep(tokens, snapshot)
    if durable && store != null then
      val short = tokens.length < store.nn.minTokens
      store.nn.save(tokens, snapshot, short = short && again(tokens))

  // the short heads computed once, by their tokens; the last `PrefixCache.remembered`
  private val once = mutable.LinkedHashSet.empty[Vector[Int]]
  private def again(tokens: Array[Int]): Boolean =
    val t = tokens.toVector
    val seen = once.remove(t)
    once += t
    if once.size > PrefixCache.remembered then once.remove(once.head)
    seen

  private def keep(tokens: Array[Int], snapshot: Model.Snapshot): Unit =
    entries.indexWhere(e => e.tokens.sameElements(tokens)) match
      case -1 =>
      case i => drop(i)
    put(Entry(tokens, snapshot))
    while bytes > budget && entries.size > 1 do evict()

  /** EVERY SNAPSHOT IN MEMORY, written to the store (those on disk already are skipped), the least recently used first so
   * the most recent are the newest files when the store's budget drops the oldest: called before the model is closed
   * (a reload for the memory, an unload) and in a pause — the conversation of an agent (100k tokens, 2.4 GB on Qwen4)
   * comes back from the disk in seconds instead of being computed again in minutes. How many were written */
  def persist(): Int =
    if store == null then 0
    else
      val before = store.nn.size
      entries.toVector.foreach(e => store.nn.save(e.tokens, e.snapshot))
      store.nn.size - before

  /** the snapshot of exactly these tokens dropped (a checkpoint the next one replaces) */
  def remove(tokens: Array[Int]): Unit =
    entries.indexWhere(e => e.tokens.sameElements(tokens)) match
      case -1 =>
      case i => drop(i)

  def clear(): Unit =
    entries.foreach(_.snapshot.close())
    entries.clear()
    blocks.clear()
    held = 0L
    count = 0

object PrefixCache:
  /** how many short heads computed once are remembered (their tokens alone) */
  val remembered = 256
  /** a snapshot pushed out is not written when the disk has its prefix this close (tokens; Qwen4 reads them in 20 s) */
  val spillGap = 4096
  def startsWith(a: Array[Int], prefix: Array[Int]): Boolean =
    var i = 0
    while i < prefix.length && a(i) == prefix(i) do i += 1
    i == prefix.length
