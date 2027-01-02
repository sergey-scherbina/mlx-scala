package mlx.llm

import mlx.*
import mlx.Mlx.*

/** A PROMPT CUT OFF, on a model of no weights whose state is the sum of what it was fed: what is kept, when, and that
 * it is the state of the tokens it is kept under. (`CheckpointSuite` is the same on real models) */
class CutOffSuite extends munit.FunSuite:
  private final class Kept(val sum: Long, val n: Int) extends Model.Snapshot:
    def bytes: Long = 8
    def close(): Unit = ()
    def tensors(using Scope): Vector[(String, Arr)] = Vector.empty
    def meta: Map[String, String] = Map.empty
  private final class Sum(var sum: Long, var n: Int) extends Model.State:
    def close(): Unit = ()
    def snapshot(): Model.Snapshot = Kept(sum, n)
    def checkpoint(): Model.Checkpoint = sys.error("no guesses here")
    def rewind(c: Model.Checkpoint, keep: Int): Boolean = false
  /** the next token is the sum so far modulo 50; `failAt`: a pass that begins there breaks half way */
  private final class Adder(failAt: Int = -2) extends Model:
    var fed = 0
    def newState(): Model.State = Sum(0, 0)
    def restore(s: Model.Snapshot): Model.State = s match
      case k: Kept => Sum(k.sum, k.n)
      case _ => sys.error("not mine")
    def snapshotOf(t: Map[String, Arr], m: Map[String, String], o: Scope): Model.Snapshot = sys.error("no files")
    def logits(ids: Arr, state: Model.State)(using Scope): Arr =
      val s = state.asInstanceOf[Sum]
      for t <- ids.toInts do
        if s.n == failAt + 1 then throw RuntimeException("broken half way")
        s.sum += t; s.n += 1; fed += 1
      floats(Array.tabulate(50)(i => if i == s.sum % 50 then 1f else 0f), 1, 1, 50)
    def logitsAll(ids: Arr, state: Model.State)(using Scope): Arr = sys.error("no guesses here")
    def close(): Unit = ()

  private val prompt = Array.tabulate(5000)(i => i * 7 % 101)
  private def session(m: Model, c: PrefixCache) = Session(m, prompt, 5, _ => false, c, Nil)
  private def answer(m: Model, c: PrefixCache): (Vector[Int], Int) =
    val s = session(m, c)
    val out = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toVector
    val cached = s.timing.cachedTokens
    s.close()
    (out, cached)
  private def until(s: Session, at: Int): Unit = while s.prefillAt < at do s.prefillStep(512): Unit

  override def beforeAll(): Unit = Mlx.init()

  test("kept once, when it is cut off; continued from there with the same answer"):
    val (m, cache) = (Adder(), PrefixCache())
    val s = session(m, cache)
    until(s, 4608)
    assertEquals(cache.size, 0)
    s.close(); s.close()
    assertEquals(cache.size, 1)
    val (out, cached) = answer(m, cache)
    assertEquals(cached, 4608)
    assertEquals(out, answer(Adder(), PrefixCache())._1)

  test("cut off early: nothing is kept"):
    val (m, cache) = (Adder(), PrefixCache())
    val s = session(m, cache)
    until(s, 1024)
    s.close()
    assertEquals(cache.size, 0)

  test("a pass that broke: its state is between two places, not kept"):
    val (m, cache) = (Adder(failAt = 4700), PrefixCache())
    val s = session(m, cache)
    until(s, 4608)
    intercept[RuntimeException](s.prefillStep(512))
    s.close()
    assertEquals(cache.size, 0)

  test("a prompt read to its end is not taken for one cut off"):
    val (m, cache) = (Adder(), PrefixCache())
    answer(m, cache): Unit
    assert(!cache.lookup(prompt :+ 1).exists(_._1 < prompt.length))
