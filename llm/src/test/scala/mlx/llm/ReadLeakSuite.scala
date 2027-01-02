package mlx.llm

import mlx.*
import mlx.Mlx.*

/** READING A PROMPT KEEPS NOTHING BUT THE STATE: on a model of no weights whose outputs are wide (40 KB a token), MLX's
 * active memory does not grow from chunk to chunk, with the draft layer fed and without it */
class ReadLeakSuite extends munit.FunSuite:
  private val width = 10240
  private final class Count extends Model.State:
    def close(): Unit = ()
    def snapshot(): Model.Snapshot = sys.error("no cache here")
    def checkpoint(): Model.Checkpoint = sys.error("no guesses here")
    def rewind(c: Model.Checkpoint, keep: Int): Boolean = false
  private final class Drafts extends Model.Draft:
    var offset = 0
    def close(): Unit = ()
  private final class Wide(draftLayer: Boolean) extends Model:
    def newState(): Model.State = Count()
    def restore(s: Model.Snapshot): Model.State = sys.error("no cache here")
    def snapshotOf(t: Map[String, Arr], m: Map[String, String], o: Scope): Model.Snapshot = sys.error("no files")
    private def wide(n: Int)(using Scope): Arr = add(zeros(Seq(1, n, width), Dtype.Float32), ints(Array(1), 1, 1, 1))
    def logits(ids: Arr, state: Model.State)(using Scope): Arr = wide(ids.dim(1))
    def logitsAll(ids: Arr, state: Model.State)(using Scope): Arr = wide(ids.dim(1))
    override def newDraft(): Model.Draft | Null = if draftLayer then Drafts() else null
    override def hiddenStates(ids: Arr, state: Model.State, all: Boolean)(using Scope): Arr = wide(ids.dim(1))
    override def draft(h: Arr, ids: Arr, d: Model.Draft)(using Scope): Arr = add(h, wide(ids.dim(1)))
    def close(): Unit = ()

  override def beforeAll(): Unit = Mlx.init()

  for draftLayer <- Seq(false, true) do
    test(s"active memory does not grow with the prompt, draft layer: $draftLayer"):
      val chunks = 32
      val s = Session(Wide(draftLayer), Array.fill(chunks * 512 + 1)(1), 5, _ => false, null, Nil,
        drafts = if draftLayer then 2 else 0)
      s.prefillStep(512): Unit
      val first = Mlx.activeMemory
      val held = (2 until chunks).map { _ => s.prefillStep(512): Unit; Mlx.activeMemory - first }
      s.close()
      // the last pass's own arrays (five at most, 21 MB each) may be let go a moment after it ends: seen both ways.
      // Kept to the end, one array a chunk, they would be 30
      val one = 512L * width * 4
      assert(held.max < 7 * one, s"bytes more after each chunk: ${held.mkString(", ")}")
