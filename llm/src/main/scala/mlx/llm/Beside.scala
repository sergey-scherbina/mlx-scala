package mlx.llm

import mlx.*
import mlx.Mlx.*

/**
 * A GREEDY ANSWER A FEW TOKENS AT A TIME, on a model that is serving: `steps(n)` is one short call on MLX's thread, so
 * requests run between; all it made is computed when it returns, so it may run on other experts (`Qwen4.on`) and leave
 * nothing of them behind. No drafts and no reading ahead: two models timed by it are timed alike.
 */
final class Beside(model: Model, prompt: Array[Int], most: Int, stops: Int => Boolean):
  private val state = model.newState()
  // not an ArrayBuilder: its `result` may be asked once (again at a length of 16, 32, 64: a null, on Native a crash)
  private val made = scala.collection.mutable.ArrayBuffer.empty[Int]
  private var next = -1
  private var fed = 0
  private var over = false
  /** the time its one-token steps took, and how many there were */
  var nanos = 0L
  var timed = 0
  def done: Boolean = over
  def tokens: Array[Int] = made.toArray

  private def feed(ids: Array[Int]): Unit =
    val s = new Scope
    try
      given Scope = s
      next = argmax(reshape(model.logits(ints(ids, 1, ids.length), state), 1, -1), 1).toInts.head
    finally s.close()

  /** a piece of the prompt, or `n` tokens; whether there is more to do */
  def steps(n: Int): Boolean =
    if !over then
      if fed < prompt.length then
        val to = math.min(prompt.length, fed + Qwen4.chunk)
        feed(prompt.slice(fed, to)); fed = to
        if fed == prompt.length then take()
      else
        var i = 0
        val t = System.nanoTime()
        while i < n && !over do { feed(Array(next)); take(); i += 1 }
        nanos += System.nanoTime() - t; timed += i
    !over

  private def take(): Unit =
    if stops(next) then over = true
    else { made += next; if made.length >= most then over = true }

  def close(): Unit = state.close()
