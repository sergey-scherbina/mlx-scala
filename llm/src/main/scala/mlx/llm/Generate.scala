package mlx.llm

import mlx.*
import mlx.Mlx.*

/** what a generation measured: the prompt's tokens and the time to the first new one (the prefill), the tokens
 * made after it and their time (the decode). `prefillWorkNanos`: of the time to the first token, what this session's
 * own prompt chunks took (the rest is waiting: other sessions' work on the same thread, a queue before it); 0 when
 * not measured */
final case class Timing(promptTokens: Int, prefillNanos: Long, tokens: Int, decodeNanos: Long, cachedTokens: Int = 0,
    prefillWorkNanos: Long = 0):
  /** the time to the first token that was not this session's own prompt work */
  def waitNanos: Long = math.max(0L, prefillNanos - prefillWorkNanos)
  /** the prompt's tokens computed a second (not those a cache gave) */
  def prefillPerSecond: Double = (promptTokens - cachedTokens) / (prefillNanos / 1e9)
  def decodePerSecond: Double = if tokens <= 1 then 0 else (tokens - 1) / (decodeNanos / 1e9)
  /** the shape before `prefillWorkNanos` (jars built against it construct a Timing so) */
  def this(promptTokens: Int, prefillNanos: Long, tokens: Int, decodeNanos: Long, cachedTokens: Int) =
    this(promptTokens, prefillNanos, tokens, decodeNanos, cachedTokens, 0L)

object Timing:
  /** the shape before `prefillWorkNanos`, for jars built against it */
  def apply(promptTokens: Int, prefillNanos: Long, tokens: Int, decodeNanos: Long, cachedTokens: Int): Timing =
    new Timing(promptTokens, prefillNanos, tokens, decodeNanos, cachedTokens, 0L)

/** A GENERATION, a token at a time: the prompt in one pass, then a step a token — each next step built and started
 * on the GPU before the last one's token is read, so the CPU's work overlaps the GPU's. Each token chosen as
 * `sampling` says (greedy by default).
 *
 * GUESSES CHECKED (`guesses` > 0, no penalties): the next tokens guessed from the text so far — where its
 * last three (or two) tokens were before, what followed them (prompt lookup: an agent rewrites what it has read) —
 * and up to `guesses` of them checked in one pass: the model's own pick at each place, the guesses taken while they
 * agree, its pick after them too. A pass a token or several; the tokens greedy's (but for a near tie the pass of
 * several computes apart) — or, drawn, a draw at each place (`Sampling.picks`): the draws' distribution unchanged.
 * Wrong guesses undone: the state back to before the pass, the tokens taken fed again where it cannot go back to
 * between (a recurrent state).
 *
 * KEPT FOR THE NEXT TURN (a `cache`): besides the prompt's marks, the state after the answer (its stop token fed:
 * the next turn's prompt begins with the conversation so far and this answer) and the state just after an anchor
 * token was fed (`anchors`, `Chat.anchors`: a tool call's opener — a client writes the call back its own way, the
 * next prompt parts right after it). A linear layer's state cannot be cut back: those are the places it is kept */
final class Session(model: Model, prompt: Array[Int], maxTokens: Int, stops: Int => Boolean,
    cache: PrefixCache | Null = null, marks: Seq[Int] = Nil, sampling: Sampling = Sampling.Greedy,
    guesses: Int = 0, port: Port | Null = null, anchors: Set[Int] = Set.empty, drafts: Int = 0,
    batch: Batch | Null = null, prepare: Model.State => Unit = Session.asIs, pictures: Pictures | Null = null):
  // the prompt as the cache knows it: a picture's pads its own (`Pictures.key`)
  private val keyed = if pictures == null || pictures.nn.isEmpty then prompt else pictures.nn.key
  if batch != null then batch.nn.join(this)
  private var state: Model.State | Null = null
  // a state made or restored for this session: `prepare` puts on what is its own (Qwen4: the PLE rows learned)
  // and the prompt's pictures put on it
  private def made(s: Model.State): Model.State =
    prepare(s)
    if pictures != null then pictures.nn.place(model, s)
    s
  private var cached = 0
  /** TWINS: when set (and a cache is there), the state of all but the prompt's last token is kept in the cache as
   * soon as it is fed, so a session of the very same prompt restores it instead of feeding the prompt again */
  @volatile var shareEnd = false
  // the tokens made that the state was fed, in order (the prompt's before them)
  private val fed = scala.collection.mutable.ArrayBuffer.empty[Int]
  private val carry = new Scope
  private val t0 = System.nanoTime()
  private var firstAt = 0L
  private var endAt = 0L
  private var y: Arr | Null = null
  private var made = 0
  private var finished = false
  private var stopped = false
  // with penalties: how often each token was made, and the token ids to count them by — both on the GPU
  private var counts: Arr | Null = null
  private var ids: Arr | Null = null
  private var started = false
  // DRAFTS of the model's own (`drafts` > 0 and a draft layer: multi-token prediction): its state, and the pairs it
  // is yet to be fed — the hidden states that chose tokens, and those tokens; the last of them the next token chosen
  // (`last`), not yet fed to the model
  private val draftState: Model.Draft | Null =
    if drafts > 0 && !sampling.penalizes && port == null then model.newDraft() else null
  // not while others decode: their batch is plain; the drafts come once this session is alone (`draftsBack`)
  private var drafting = draftState != null && !crowded
  private def crowded: Boolean = batch != null && batch.nn.crowded(this)
  private var pendingH: Arr | Null = null
  private var pendingT: Arr | Null = null
  private var last = 0
  // guesses checked: the text so far, the tokens made and not yet given
  private var checking = guesses > 0 && !sampling.penalizes && port == null && draftState == null
  // GUESSES UNDER A PORT (alone): a guess taken where the model's pick is it AND the port allows it there — greedy's
  // own choice under the mask; a draw, rejection sampling's first try. Not `checking`: the batch knows it as a port
  private val portGuesses = guesses > 0 && !sampling.penalizes && port != null && !drafting
  private val text = scala.collection.mutable.ArrayBuffer.from(prompt)
  private val ready = scala.collection.mutable.Queue.empty[Int]
  private var guessing = guesses
  // a pass taking no guess: that many steps without guessing, doubling while they keep failing
  private var resting = 0
  private var misses = 0
  /** tokens a port forced (jump-forward): taken without a pick, fed with the next pass */
  var jumped = 0
  /** guesses checked, taken, and passes made */
  var guessed = 0
  var taken = 0
  var passes = 0
  /** the rounds that checked a repeat of the text instead of the draft layer's guesses */
  var textRounds = 0

  private def step(input: Arr): Arr = Scope(carry)(choose(masked(model.logits(input, state.nn))))
  /** a pass run for the state alone: its output freed at once. (Given to `carry` it would stay until the session ends:
   * the draft layer's, 20 KB a token of Qwen4, was 1.6 GB after 80,000 tokens read) */
  private def fedOnly(pass: Scope ?=> Arr): Unit = Scope(carry) { pass.eval(); () }

  /** this session's next token from its logits [1, 1, V]: its sampling, its penalties (counted on the GPU) */
  private def choose(logits: Arr)(using Scope): Arr =
    if !sampling.penalizes then sampling.pick(logits).evalAsync()
    else
      val v = logits.dim(-1)
      if counts == null then
        counts = zeros(Seq(1, v), Dtype.Float32).moveTo(carry)
        ids = ints(Array.range(0, v), 1, v).moveTo(carry)
      val token = sampling.pick(sampling.penalize(astype(reshape(logits, 1, v), Dtype.Float32), counts.nn))
      val now = Sampling.counted(counts.nn, ids.nn, token).moveTo(carry)
      carry.release(counts.nn)
      counts = now
      token.evalAsync()
      now.evalAsync()
      token

  /** whether the port, as it is now, allows `t` */
  private def allows(t: Int): Boolean = port.nn.check match
    case Some(yes) => yes(t)
    case None => port.nn.allowed.forall(_.contains(t))

  /** the logits with what the port does not allow at −∞ (as they are without a port, or when it allows any) */
  private def masked(logits: Arr)(using Scope): Arr =
    if port == null then logits
    else port.nn.check match
      case Some(yes) => lazyMask(logits, yes)
      case None => listed(logits)

  private def listed(logits: Arr)(using Scope): Arr =
    port.nn.allowed match
      case None => logits
      case Some(ok) => keepOnly(logits, ok.filter(t => t >= 0 && t < logits.dim(-1)))

  // the flags of a mask, one array a session (a vocabulary of ints a token was most of a grammar's garbage: Immix grew
  // to 7 GB on grammar runs); set for the tokens kept, copied to the GPU, cleared again
  private var flags: Array[Int] = Array.emptyIntArray
  /** the logits with every token but `ok` at −∞ */
  private def keepOnly(logits: Arr, ok: Array[Int])(using Scope): Arr =
    val v = logits.dim(-1)
    if flags.length != v then flags = new Array[Int](v)
    ok.foreach(t => flags(t) = 1)
    val mask = ints(flags, 1, v)
    ok.foreach(t => flags(t) = 0)
    where(greater(mask, int(0)), logits, astype(scalar(Float.NegativeInfinity), logits.dtype))

  /** the logits with only the best tokens the port says yes to left: the best `keepBest` that `yes` accepts found among
   * the top 64, else 2048, else 16384, else all — a grammar's yes/no is a token's own text, not a walk of the
   * vocabulary (the full mask of a 150k vocabulary a token made ten sequences of a batch crawl: 0.4 tok/s each). The
   * top n are picked ON THE GPU (argpartition) and only they come to the host: the whole row a token (0.6–1 MB) was
   * garbage enough to grow Immix to 7 GB, and its host ranking O(vocabulary × n) */
  private def lazyMask(logits: Arr, yes: Int => Boolean)(using Scope): Arr =
    val v = logits.dim(-1)
    val row = astype(reshape(logits, v), Dtype.Float32)
    val keepBest = 40
    def best(n: Int): Array[Int] =
      if n >= v then argsort(negative(row), 0).toInts   // all of it, best first: the rare last resort
      else
        val top = slice(argpartition(negative(row), n - 1, 0), Seq(0), Seq(n))
        val ids = top.toInts
        val vals = take(row, top, 0).toFloats
        ids.indices.sortBy(i => -vals(i)).map(ids).toArray
    def found(n: Int): Array[Int] =
      val ok = best(math.min(n, v)).iterator.filter(yes).take(keepBest).toArray
      if ok.nonEmpty || n >= v then ok
      else found(if n < 2048 then 2048 else if n < 16384 then 16384 else v)
    val ok = found(64)
    if ok.isEmpty then throw new IllegalStateException("the port says yes to no token (a dead end of its grammar)")
    keepOnly(logits, ok)

  /** of whole continuations after `token` (read, not yet fed), the one the model scores best: each fed from a
   * checkpoint (`token` and it), its tokens' log-probabilities summed, the state put back */
  private def best(token: Int, alts: Seq[Array[Int]]): Array[Int] =
    val st = state.nn
    val scored = alts.map { a =>
      val at = st.checkpoint()
      val input = token +: a
      val lp = Scope(carry) {
        val logits = astype(model.logitsAll(ints(input, 1, input.length), st), Dtype.Float32)
        val v = logits.dim(-1)
        val probs = softmax(reshape(logits, input.length, v), 1)
        // the probability of each alternative's token where it comes: rows 0 .. a.length − 1
        takeAlong(probs, ints(a ++ Array(0), input.length, 1), 1).toFloats.take(a.length)
      }
      st.rewind(at, 0): Unit // back to the checkpoint itself (a recurrent state can too): nothing to feed again
      at.close()
      // the MEAN log-probability per token: a sum would favour the shortest alternative whatever the model means
      (a, lp.map(p => math.log(math.max(p, 1e-30f).toDouble)).sum / a.length)
    }
    scored.maxBy(_._2)._1

  // THE PROMPT'S PLACE while it is fed (-1: not begun), and the marks ahead of it
  private var at = -1
  private var points: Seq[Int] = Nil
  // chunks fed since the cache was last looked at: another session may have computed a longer prefix by now
  private var chunksFed = 0

  // a pass of the prompt begun and not ended: the state is between two places
  private var feeding = false
  private var closed = false
  /** A PROMPT CUT OFF (a client gone, a memory reload) keeps its state as it goes, once: sent again, it continues from
   * there, not from 0. Not every so many tokens while it is read: of 130k tokens of Qwen4 that copy is 1.9 GB, held
   * when the weights most need the memory, and every copy but the last was made for nothing */
  private def keepCut(): Unit =
    if !started && !feeding && cache != null && state != null && Session.cutLeast > 0 &&
        at - lastKept >= Session.cutLeast && at < prompt.length then
      try cache.nn.add(keyed.take(at), state.nn.snapshot())
      catch case e: RuntimeException => System.err.println(s"a prompt cut off at $at not kept ($e)")

  /** A SHORT PROMPT'S SNAPSHOTS cost more than they save: each is a pass of its own (a prompt of 180 tokens took
   * three: to the last message, to the last token, that token) and tens of MB. With `worth` > 0, a prompt under
   * `Session.shortPrompt` tokens keeps a state only `worth` tokens or more past the last one kept - one of its marks
   * in `heads` (a beginning many prompts share) always - and its rest is read in one pass. Set before the first step */
  var worth: Int = 0
  var heads: Set[Int] = Set.empty
  private def short: Boolean = worth > 0 && prompt.length < Session.shortPrompt
  private var lastKept = 0
  private def pointsFrom(from: Int): Seq[Int] =
    val all = marks.filter(m => m > from && m < prompt.length).distinct.sorted
    if !short then all
    else
      var kept = from
      all.filter { m =>
        val yes = heads(m) || m - kept >= worth && prompt.length - m >= worth
        if yes then kept = m
        yes
      }

  /** how far the prompt is fed (-1: not begun) and how long it is: a long prefill's progress */
  def prefillAt: Int = at
  def promptLength: Int = prompt.length

  /** THE PROMPT, A CHUNK AT A TIME: one pass of at most `chunk` tokens; whether more is left to feed (all but the
   * prompt's last token — the first step's, `next`'s). From the longest prefix a cache keeps, if any; the state
   * evaluated after each chunk (memory bounded), a snapshot kept at each mark — as mlx_lm's generate_step, so without
   * a cache the numbers are its numbers. `next` calls it until it is done; a server calls it task by task on its MLX
   * thread, so the steps of other sessions run between the chunks of a long prompt instead of after all of them */
  def prefillStep(chunk: Int = Session.chunk): Boolean =
    if started || finished then false
    else
      val began = System.nanoTime()
      try prefillChunk(chunk)
      finally workNanos += System.nanoTime() - began

  // the time this session's own prompt chunks took (`Timing.prefillWorkNanos`)
  private var workNanos = 0L

  private def prefillChunk(chunk: Int): Boolean =
      if at < 0 then
        sampling.seed.foreach(Mlx.randomSeed)
        val reused = if cache == null then None else cache.nn.lookup(keyed, atOrPast = model.canTruncate)
        state = made(reused.fold(model.newState())((_, snap) => model.restore(snap)))
        at = reused.fold(0)(_._1)
        // a snapshot at or past the prompt's end: cut back to all but its last token (the first step's)
        if prompt.nonEmpty && at >= prompt.length then
          if state.nn.truncate(prompt.length - 1) then at = prompt.length - 1
          else
            val old = state.nn
            cache.nn.lookup(keyed) match
              case Some((m, snap)) => state = made(model.restore(snap)); at = m
              case None => state = made(model.newState()); at = 0
            old.close()
        cached = at
        points = pointsFrom(at)
        lastKept = at
        chunksFed = 0
      // ANOTHER SESSION may have computed a longer prefix since this one began (two agents, one system prompt): at a
      // chunk boundary adopt it - the state replaced, the work after it done again from there, the cached count its
      if cache != null && chunksFed > 0 && chunksFed % Session.relookEvery == 0 then
        cache.nn.lookup(keyed) match
          case Some((m, snap)) if m > at =>
            val old = state.nn
            state = made(model.restore(snap))
            old.close()
            at = m
            cached = m
            points = pointsFrom(at)
            lastKept = at
          case _ => ()
      val next = points.find(_ > at).getOrElse(Int.MaxValue)
      if short && !shareEnd && next == Int.MaxValue && prompt.length - at > 1 &&
          prompt.length - at <= math.max(1, chunk) then
        // THE REST IN ONE PASS, the last token with it: its pick is the answer's first
        begin()
        y.nn.eval()
        at = prompt.length - 1
      else if prompt.length - at > 1 then
        val m = math.min(math.min(math.max(1, chunk), prompt.length - at - 1), next - at)
        feeding = true
        model.foresee(prompt, at + m, math.min(prompt.length - 1, at + m + math.max(1, chunk)))
        if !drafting then fedOnly(model.logits(Mlx.ints(prompt.slice(at, at + m), 1, m), state.nn))
        else fedOnly {
          // the draft layer fed too: each position's hidden state and the token after it
          val h = model.hiddenStates(Mlx.ints(prompt.slice(at, at + m), 1, m), state.nn, all = true)
          model.draft(h, Mlx.ints(prompt.slice(at + 1, at + m + 1), 1, m), draftState.nn)
        }
        at += m
        feeding = false
        chunksFed += 1
        if shareEnd && cache != null && prompt.length - at == 1 && at != next then
          cache.nn.add(keyed.take(at), state.nn.snapshot())
        if at == next && cache != null then
          lastKept = at
          cache.nn.add(keyed.take(at), state.nn.snapshot(), durable = marks.headOption.contains(at))
      measure()
      prompt.length - at > 1

  /** what is left of the prompt fed, the answer's first pick (`y`) from its last token */
  private def begin(): Unit =
    started = true
    val n = prompt.length - at
    val input = Scope(carry)(Mlx.ints(prompt.drop(at), 1, n))
    if !drafting then y = step(input)
    else
      val h = Scope(carry)(model.hiddenStates(input, state.nn, all = n > 1))
      if n == 1 then pendingH = h
      else
        // the draft layer fed too: each position's hidden state and the token after it, but the last's (pending)
        val d = h.dim(2)
        fedOnly(model.draft(slice(h, Seq(0, 0, 0), Seq(1, n - 1, d)),
          Mlx.ints(prompt.drop(at + 1), 1, n - 1), draftState.nn))
        pendingH = Scope(carry)(contiguous(slice(h, Seq(0, n - 1, 0), Seq(1, n, d))).eval())
        carry.release(h)
      y = Scope(carry)(sampling.pick(model.head(pendingH.nn)))
    carry.release(input)

  /** the next token, or none: the end of the turn (a stop token, not given), or `maxTokens` made */
  def next(): Option[Int] =
    if finished then None
    else if ready.nonEmpty then give(ready.dequeue())
    else
      if !started then
        while prefillStep() do ()
        if !started then begin()
      // the drafts go when others decode beside it, and are back when it is alone again
      if draftState != null && made > 0 then
        if drafting && crowded then goPlain()
        else if !drafting && !crowded then draftsBack()
      if ready.nonEmpty then return give(ready.dequeue())
      if drafting then
        if made == 0 then
          // the first token: the prompt's pick, its hidden state pending
          last = y.nn.itemInt
          carry.release(y.nn)
          y = null
          pendingT = ints(Array(last), 1, 1)(using carry)
          ready += last
          text += last
        else drafted()
        return give(ready.dequeue())
      val current = y.nn
      // a guess likely only if the last two tokens given were seen before: then the chosen one read now (no step
      // started ahead), the guesses looked up after it and checked; else a step ahead, as without guesses
      if checking && made + 1 < maxTokens && resting == 0 && seenBefore then
        val token = current.itemInt
        carry.release(current)
        ready += token
        text += token
        val guess = lookup(guessing)
        if guess.nonEmpty then checked(token, guess)
        else
          y = step(Scope(carry)(ints(Array(token), 1, 1)))
          fedMore(Array(token))
      else if port != null && (batch == null || !batch.nn.crowded(this)) then
        // a port: the token read first, told to it, then the next step built under its mask (no overlap); with other
        // sessions decoding it joins their rounds instead (below): one pass for all, its pick masked
        val token = current.itemInt
        carry.release(current)
        port.nn.took(token)
        afterRead(token)
      else if batch != null && !checking then
        // BATCHED: a round gives a token to every session decoding plainly on this model, this one among them
        batch.nn.join(this)
        batch.nn.round()
      else
        // the next step built and started BEFORE this one is read — as mlx_lm: the graph's building and encoding
        // overlap the GPU's running this one (read first, they did not: 13% of the decode's speed)
        val next = if made + 1 < maxTokens then step(current) else null
        val token = current.itemInt
        y = next
        carry.release(current)
        ready += token
        if next != null then fedMore(Array(token))
        if checking then
          text += token
          if resting > 0 then resting -= 1
      give(ready.dequeue())

  /** A PORT'S TOKEN READ (and told to it): the port's choices or its forced tokens taken after it, then the next step
   * built under its mask over all of them in one pass */
  private def afterRead(token: Int): Unit =
    val before = made + ready.length   // alone: none ready; in a round: what it has not been asked for yet
    ready += token
    val alts = if before + 1 < maxTokens then port.nn.choices.map(_.filter(_.nonEmpty)).filter(_.nonEmpty) else None
    val chosen = alts.map(best(token, _))
    chosen.foreach { b =>
      b.foreach(port.nn.took)
      ready ++= b
    }
    // JUMP-FORWARD: what the port allows only one way taken now, fed in the same pass (no stop token forced, and
    // room left for the model's own pick after them)
    val jump =
      if chosen.isDefined then Array.emptyIntArray
      else port.nn.forced.takeWhile(t => !stops(t)).take(math.max(0, maxTokens - before - 2))
    jump.foreach(port.nn.took)
    ready ++= jump
    jumped += jump.length
    val more = (token +: chosen.getOrElse(Array.empty[Int])) ++ jump
    if portGuesses then text ++= more
    val guess =
      if !portGuesses || more.length > 1 || before + 2 >= maxTokens then Array.emptyIntArray
      else if resting > 0 then { resting -= 1; Array.emptyIntArray }
      else if seenBefore then lookup(math.min(guessing, maxTokens - before - 2))
      else Array.emptyIntArray
    if guess.nonEmpty then checked(token, guess)
    else
      y = if before + more.length < maxTokens then step(Scope(carry)(ints(more, 1, more.length))) else null
      if y != null then fedMore(more)

  /** tokens made fed to the state: kept (`cache`) when one of them is an anchor */
  private def fedMore(tokens: Array[Int]): Unit =
    fed ++= tokens
    if cache != null && tokens.exists(anchors) then keepNow()

  /** the state as it is now kept, for the prompt and the tokens fed */
  private def keepNow(): Unit =
    cache.nn.add(keyed ++ fed, state.nn.snapshot())

  /** WHAT ITS STATE HOLDS on the GPU (`Model.Bytes`), as of its last prefill chunk or its last 32nd token: set on the
   * MLX thread, read on any (a status reads it, never the arrays) */
  @volatile private var bytesNow = Model.Bytes(0L, 0L, 0L)
  def stateBytes: Model.Bytes = bytesNow
  private def measure(): Unit = if state != null then bytesNow = state.nn.bytes

  /** a token given: the end at a stop token or `maxTokens` */
  private def give(token: Int): Option[Int] =
    // (a neighbour's round may have made the first one before this session was asked)
    if made == 0 then firstAt = System.nanoTime()
    made += 1
    if made % 32 == 0 then measure()
    if stops(token) || made >= maxTokens then
      endAt = System.nanoTime()
      finished = true
      stopped = stops(token)
      // the answer's state kept when the stop token is the last fed: its step run to the end first (its state then
      // computed, not a graph holding the one before)
      // (fed as far as given, the stop token too); else the stop token fed now when all before it were and no more
      if stopped && cache != null && !(short && prompt.length + fed.length - lastKept < worth) then
        if fed.length == made && fed.last == token then
          if y != null then y.nn.eval()
          keepNow()
        else if fed.length == made - 1 then
          fedOnly(model.logits(ints(Array(token), 1, 1), state.nn))
          fed += token
          keepNow()
      close()
      if stopped then None else Some(token)
    else Some(token)

  /** A ROUND OF DRAFTS (multi-token prediction): the draft layer fed the pairs pending, its last guessing the token
   * after `last`, then `drafts` − 1 more from its own hidden states — all on the GPU, no wait; then one pass of the
   * model over `last` and the drafts, the model's pick at each place, the drafts taken while they agree and its pick
   * after them the next chosen (one wait). The draft layer's guesses past the pairs dropped (its offset set back),
   * the model's state back to after the last taken — and the pairs it now owes the draft layer: each hidden state of
   * the pass up to that one, with the token after it */
  private def drafted(): Unit =
    val st = state.nn
    val d = draftState.nn
    val m = pendingT.nn.dim(1)
    var kept = 0
    // A LONG REPEAT in the text (an edit that copies the file, a quoted block) is checked instead of the draft layer's
    // guesses: `Session.lookupMin` tokens or more follow the last `like` ones where they were before. The pairs pending
    // stay for the draft layer, which takes them with its next round
    val copy = if Session.lookupMin > 0 then repeated(Session.lookupMax) else Array.empty[Int]
    val viaText = Session.lookupMin > 0 && copy.length >= Session.lookupMin
    val tries = if viaText then copy.length else drafts
    val input = if viaText then ints(last +: copy, 1, tries + 1)(using carry) else Scope(carry) {
      var o = model.draft(pendingH.nn, pendingT.nn, d)
      if m > 1 then o = slice(o, Seq(0, m - 1, 0), Seq(1, m, o.dim(2)))
      kept = d.offset
      def guess(h: Arr) = astype(reshape(argmax(model.head(h), -1), 1, 1), Dtype.Int32)
      val ts = scala.collection.mutable.ArrayBuffer(ints(Array(last), 1, 1), guess(o))
      while ts.length <= drafts do
        o = model.draft(o, ts.last, d)
        ts += guess(o)
      concatenate(ts.toSeq, 1)
    }
    // the drafts started on the GPU while the pass checking them is built
    input.evalAsync()
    if !viaText then
      d.offset = kept
      carry.release(pendingH.nn)
      carry.release(pendingT.nn)
    val at = st.checkpoint()
    val h = Scope(carry)(model.hiddenStates(input, st, all = true))
    val p = Scope(carry)(sampling.picks(model.head(h)))
    val Seq(in, picks) = Scope(carry)(readInts(Seq(input, p))): @unchecked
    carry.release(input)
    carry.release(p)
    var a = 0
    while a < tries && in(a + 1) == picks(a) do a += 1
    if a < tries && !st.rewind(at, a + 1) then
      fedOnly(model.logits(ints(in.take(a + 1), 1, a + 1), st))
    at.close()
    passes += 1
    guessed += tries
    taken += a
    if viaText then
      if a < 2 then like = math.min(math.max(like, Session.likeLeast / 2) * 2, Session.likeMost)
      else if a >= tries / 2 then like = Session.likeCopying
    fedMore(in.take(a + 1))
    last = picks(a)
    val chosen = in.slice(1, a + 1) :+ last
    ready ++= chosen
    text ++= chosen
    val newH = if a == tries then h else
      val r = Scope(carry)(slice(h, Seq(0, 0, 0), Seq(1, a + 1, h.dim(2))))
      carry.release(h)
      r
    val newT = ints(chosen, 1, a + 1)(using carry)
    if !viaText then
      pendingH = newH
      pendingT = newT
    else
      // the draft layer still owes the pairs of earlier rounds: these come after them
      val (oh, ot) = (pendingH.nn, pendingT.nn)
      pendingH = Scope(carry)(concatenate(Seq(oh, newH), 1)).eval()
      pendingT = Scope(carry)(concatenate(Seq(ot, newT), 1)).eval()
      carry.release(oh); carry.release(ot); carry.release(newH); carry.release(newT)
      textRounds += 1

  /** a pass checking guesses: `token` the last chosen (read, not fed), `guess` what the text says follows it. One
   * pass over `token` and the guesses; they are taken while the model's picks agree, its pick after them the next
   * chosen. Wrong ones undone: the state back, the tokens taken fed again if need be. A pass taking none: guesses
   * rest a while, longer each time again */
  private def checked(token: Int, guess: Array[Int]): Unit =
    val st = state.nn
    val at = st.checkpoint()
    val input = token +: guess
    // the model's pick at each place: greedy's, or a draw (a guess taken when the draw is it — speculative sampling)
    val logits = Scope(carry)(model.logitsAll(ints(input, 1, input.length), st))
    val picks = Scope(carry)(sampling.picks(logits).toInts)
    var a = 0
    // under a port the pick must be one it allows where it comes: each guess taken is told to it, so its state is
    // that of the place checked next
    while a < guess.length && guess(a) == picks(a) && (port == null || allows(picks(a))) do
      if port != null then port.nn.took(guess(a))
      a += 1
    // the pick after them: the model's own when the port allows it, else the masked pick of that row
    val next: Arr =
      if port == null || allows(picks(a)) then ints(Array(picks(a)), 1, 1)(using carry)
      else Scope(carry) {
        val v = logits.dim(-1)
        choose(masked(slice(logits, Seq(0, a, 0), Seq(1, a + 1, v)))).eval()
      }
    carry.release(logits)
    passes += 1
    guessed += guess.length
    taken += a
    if a < guess.length && !st.rewind(at, a + 1) then
      fedOnly(model.logits(ints(input.take(a + 1), 1, a + 1), st))
    at.close()
    guessing = if a == guess.length then math.min(guesses, guessing + 1) else math.max(1, a)
    if a == 0 then
      misses = math.min(misses + 1, 6)
      resting = 1 << misses
    else misses = 0
    y = next
    fedMore(token +: guess.take(a))
    val out = guess.take(a)
    ready ++= out
    text ++= out

  /** whether the text's last two tokens were in it before, together (a guess likely after the next: one token
   * alone — "the" — was before nearly always, its guesses mostly wrong) */
  private def seenBefore: Boolean =
    val n = text.length
    n >= 3 && {
      val (a, b) = (text(n - 2), text(n - 1))
      var j = n - 3
      while j >= 0 && !(text(j) == a && text(j + 1) == b) do j -= 1
      j >= 0
    }

  // how many of the last tokens a place in the text must repeat for what followed there to be guessed: in a long text
  // two or three are somewhere before nearly always, and what followed is wrong — a pass of nine tokens for one
  private var like = Session.likeLeast
  /** what followed the place most like the text's end (the later of equals), `k` at most; none below `like` */
  private def repeated(k: Int): Array[Int] =
    val n = text.length
    var best = like - 1
    var at = -1
    var j = n - 1 - Session.lookupMin
    while j >= like - 1 && best < Session.likeMost do
      var i = 0
      while i < Session.likeMost && i <= j && text(j - i) == text(n - 1 - i) do i += 1
      if i > best then { best = i; at = j }
      j -= 1
    if at < 0 then Array.empty else text.slice(at + 1, math.min(at + 1 + k, n)).toArray

  /** what followed the text's last three (else two) tokens where they were last before, `k` at most */
  private def lookup(k: Int): Array[Int] = scala.util.boundary {
    val n = text.length
    for g <- Seq(3, 2) if n > g do
      var j = n - g - 1
      while j >= 0 do
        var i = 0
        while i < g && text(j + i) == text(n - g + i) do i += 1
        if i == g then scala.util.boundary.break(text.slice(j + g, math.min(j + g + k, n)).toArray)
        j -= 1
    Array.empty[Int]
  }

  // A ROUND OF A BATCH (`Batch.round`): this session's part. A member decodes plainly (no port, no guesses, no
  // drafts: those are passes of one sequence), has a pick pending and is not yet due to end
  private var due = false
  private[llm] def done: Boolean = finished
  /** whether guesses are on now (a batch turns them off; alone again, back on) */
  private[llm] def checkingNow: Boolean = checking
  /** whether the model's own drafts are on now (a batch turns them off; alone again, back on) */
  private[llm] def draftingNow: Boolean = drafting
  /** whether the guesses were on before a batch turned them off */
  private var wasChecking = false
  /** THE DRAFTS BACK: the pending pick read and fed, the streams it gives and the pick after it the first pair of the
   * draft layer. What was decoded plainly it never saw: a gap in its context, so it guesses worse for a while; the
   * tokens are the model's own, every guess is checked */
  private def draftsBack(): Unit =
    if y != null && !due && made + 2 < maxTokens then
      val token = y.nn.itemInt
      if !stops(token) then
        carry.release(y.nn)
        y = null
        val input = Scope(carry)(ints(Array(token), 1, 1))
        pendingH = Scope(carry)(model.hiddenStates(input, state.nn, all = false))
        last = Scope(carry)(sampling.pick(model.head(pendingH.nn))).itemInt
        carry.release(input)
        fedMore(Array(token))
        pendingT = ints(Array(last), 1, 1)(using carry)
        ready ++= Seq(token, last)
        text ++= Seq(token, last)
        drafting = true
  /** TURNED PLAIN for a batch: no more guesses, no more drafts. Guessing leaves a session plain
   * after each step already (its pick pending, all before it fed); drafting leaves its chosen token (`last`) not yet
   * fed — fed now by a step, the pick after it pending, the draft layer left (closed with the session) */
  private[llm] def goPlain(): Unit =
    if !finished && port == null then
      if checking then wasChecking = true
      checking = false
      if drafting then
        drafting = false
        if started then
          if pendingH != null then { carry.release(pendingH.nn); pendingH = null }
          if pendingT != null then { carry.release(pendingT.nn); pendingT = null }
          // begun, no token asked for yet: its first pick is pending already, all before it fed - as a plain one's
          if y != null then ()
          else if made + ready.length < maxTokens then
            y = step(Scope(carry)(ints(Array(last), 1, 1)))
            fedMore(Array(last))
          else due = true
  /** TURNED BACK to its own passes when it is alone again: the guesses (their state is the text: nothing to catch up
   * with); the model's drafts come back by themselves (`draftsBack`) */
  private[llm] def goSpec(): Unit =
    if !finished && port == null && wasChecking then checking = true
  private[llm] def member: Boolean =
    !checking && !drafting && !finished && !due && y != null
  /** decoding now (its prompt read, not ended): a port's session alone keeps its own passes, else joins the rounds */
  private[llm] def decoding: Boolean = started && !finished && !due
  // A PORT IN A ROUND: its pending pick read and told to the port BEFORE its next pick is masked (the mask is of the
  // state after it), so `settle` does not read or tell it again
  private var readAhead = -1
  /** read and told; whether it takes ITS OWN PASS this time instead of a row of the round of `width` rows: the port
   * offers choices, or forces `width` tokens or more (an own pass delays every row by about one pass and saves this
   * session one pass a forced token but the first: worth it from `width` on; fewer ride along in the rounds) */
  private[llm] def readFirst(width: Int): Boolean =
    if port == null || y == null then false
    else
      readAhead = y.nn.itemInt
      port.nn.took(readAhead)
      !stops(readAhead) && made + ready.length + 2 < maxTokens &&
        (port.nn.choices.exists(_.exists(_.nonEmpty)) || port.nn.forced.length >= width)
  /** its own pass after `readFirst` said so: the token read, then what the port forces or chooses, in one step */
  private[llm] def ownPass(): Unit =
    val token = readAhead
    readAhead = -1
    carry.release(y.nn)
    afterRead(token)
    if y == null then due = true
  /** its pending pick [1, 1] — the input of the round's step — and the state it is fed to */
  private[llm] def pending: Arr = y.nn
  private[llm] def stateNow: Model.State = state.nn
  /** whether the round should step it: its token after the pending one is wanted */
  private[llm] def wantsMore: Boolean = made + ready.length + 1 < maxTokens
  /** the round's new pick for it from its row of the logits [1, 1, V] */
  private[llm] def pick(logits: Arr): Arr = Scope(carry)(choose(masked(logits)))
  /** the pending pick read into the tokens ready, the new one (or none) pending — as the plain step does */
  private[llm] def settle(next: Arr | Null): Unit =
    val current = y.nn
    val token = if readAhead >= 0 then readAhead else current.itemInt
    if readAhead < 0 && port != null then port.nn.took(token)
    readAhead = -1
    y = next
    carry.release(current)
    ready += token
    text += token
    if next != null then fedMore(Array(token))
    if next == null || stops(token) then due = true

  /** whether it ended at a stop token (else: at `maxTokens`) */
  def endedByStop: Boolean = stopped
  def timing: Timing =
    val end = if endAt == 0 then System.nanoTime() else endAt
    val first = if firstAt == 0 then end else firstAt // no token yet, or stopped in its prompt: all of it is prefill
    Timing(prompt.length, first - t0, made, end - first, cached,
      workNanos)
  def close(): Unit =
    if endAt == 0 then endAt = System.nanoTime()
    if !closed then { closed = true; keepCut() }
    finished = true
    if batch != null then batch.nn.leave(this)
    carry.close()
    if state != null then state.nn.close()
    if draftState != null then draftState.nn.close()

object Session:
  /** a state as the model made it */
  val asIs: Model.State => Unit = _ => ()
  /** the last tokens a repeat must be like: to begin, while the text is being copied (a word changed, the copy goes on
   * three tokens after it), and at most, after wrong guesses (doubled each time) */
  @volatile var likeLeast: Int = 8
  @volatile var likeCopying: Int = 3
  val likeMost = 32
  /** a repeat in the text of at least this many tokens is checked instead of the draft layer's guesses (0: never):
   * MLX_SCALA_LOOKUP_MIN, 6 */
  @volatile var lookupMin: Int = sys.env.get("MLX_SCALA_LOOKUP_MIN").flatMap(_.toIntOption).getOrElse(6)
  @volatile var lookupMax: Int = sys.env.get("MLX_SCALA_LOOKUP_MAX").flatMap(_.toIntOption).getOrElse(8)
  /** a prompt's chunks between two looks for a longer prefix another session may have computed
   * (MLX_SCALA_RELOOK_EVERY, 8): a lookup scans the cache's entries, so not every chunk */
  @volatile var relookEvery: Int =
    math.max(1, sys.env.get("MLX_SCALA_RELOOK_EVERY").flatMap(_.toIntOption).getOrElse(8))
  /** a prompt under this many tokens is short: `worth` */
  val shortPrompt = 2048
  /** a prompt's tokens a pass */
  val chunk = 2048
  /** a prompt cut off this many tokens or more past its last kept place keeps its state (MLX_SCALA_CHECKPOINT; 0:
   * never) */
  @volatile var cutLeast: Int = sys.env.get("MLX_SCALA_CHECKPOINT").flatMap(_.toIntOption).getOrElse(4096)

object Generate:
  /** every token to `emit`, the stop token too; what it measured */
  def greedy(model: Model, prompt: Array[Int], maxTokens: Int, stop: Int => Boolean)(emit: Int => Unit): Timing =
    val s = Session(model, prompt, maxTokens, _ => false)
    var done = false
    while !done do
      s.next() match
        case Some(t) => emit(t); done = stop(t)
        case None => done = true
    val t = s.timing
    s.close()
    t

/**
 * A BATCH OF SESSIONS DECODING ON ONE MODEL: a round steps every member at once — the pending picks stacked
 * [1, B], `Model.stepMany` (the weights read once for all), each member's own choice on its row (its sampling, mask,
 * penalties), the new steps started, then the old picks read into each member's ready tokens: the same overlap of
 * the GPU's work and the CPU's as one session's step. A session joins at its first plain step and leaves when closed;
 * one alone steps as it would without a batch. All on the thread MLX runs on: no locks.
 */
final class Batch(model: Model):
  private val sessions = scala.collection.mutable.LinkedHashSet.empty[Session]
  /** rounds run, and the members stepped in them (their mean: the batch's width) */
  var rounds = 0L
  var stepped = 0L
  def join(s: Session): Unit = sessions += s
  /** every session on the model, from its start: with two or more alive, those still guessing or drafting turn
   * plain and join the rounds; alone again, a session's guesses come back */
  def leave(s: Session): Unit = sessions -= s
  def size: Int = sessions.size
  /** another session decoding beside `s` (a port's session then joins the rounds) */
  def crowded(s: Session): Boolean = sessions.exists(o => (o ne s) && o.decoding)

  def round(): Unit =
    val alive = sessions.filter(!_.done)
    if alive.size > 1 then alive.foreach(_.goPlain())
    val members = alive.filter(_.member).toVector
    val wanting = members.filter(_.wantsMore)
    // a port's member: its token read and told BEFORE its pick is masked; one its port forces tokens for (or offers
    // choices) takes its own pass of them this time when that pays (`readFirst`), not a row
    val own = wanting.filter(_.readFirst(wanting.length))
    val going = wanting.filterNot(own.contains)
    val nexts: Map[Session, Arr] =
      if going.isEmpty then Map.empty
      else
        val scope = new Scope
        try
          given Scope = scope
          val ids = concatenate(going.map(s => reshape(s.pending, 1, 1)), 1)
          val logits = model.stepMany(ids, going.map(_.stateNow))
          val v = logits.dim(-1)
          going.zipWithIndex.map((s, r) =>
            s -> s.pick(slice(logits, Seq(0, r, 0), Seq(1, r + 1, v)))).toMap
        finally scope.close()
    rounds += 1
    stepped += going.length
    members.filterNot(own.contains).foreach(s => s.settle(nexts.getOrElse(s, null)))
    own.foreach(_.ownPass())
    // alone again: the guesses come back for the next call (not for this round: a checking session is no member)
    if alive.size == 1 then alive.foreach(_.goSpec())
