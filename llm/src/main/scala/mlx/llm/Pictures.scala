package mlx.llm

import mlx.*

/**
 * A PROMPT'S PICTURES, ready for a session: the prompt with each picture's one pad (`<|image_pad|>`, as the chat
 * template writes it) made as many pads as the tower gives it tokens — on any thread, the patches made there too —
 * and each picture's features, the tower run once, the first time `place` needs them (on the MLX thread). `place`
 * puts them on a state (`Model.picture`: the ones it has already are left alone, so a state restored past a picture
 * keeps its own); `key` is the prompt as the prefix cache knows it — a picture's pads negative and its own, so two
 * pictures of one size are not one prefix, and nothing past a picture is written to disk (`PrefixStore`).
 */
final class Pictures private (val prompt: Array[Int], val items: Vector[Pictures.Item], vision: Vision | Null):
  private val scope = new Scope
  def isEmpty: Boolean = items.isEmpty

  lazy val key: Array[Int] =
    val k = prompt.clone()
    for it <- items; i <- 0 until it.count do k(it.at + i) = -1 - ((it.hash + 31L * i) & 0x3fffffffL).toInt
    k

  /** each picture's features [count, hidden], the tower run on those not yet seen */
  def features: Vector[Arr] = synchronized {
    items.map { it =>
      if it.seen == null then it.seen = Scope(scope)(vision.nn.features(it.patches).eval())
      it.seen.nn
    }
  }

  def place(model: Model, state: Model.State): Unit =
    if items.nonEmpty then
      items.zip(features).foreach((it, f) => model.picture(state, it.at, it.rows, it.cols, f))

  def close(): Unit = scope.close()

object Pictures:
  /** a picture in a prompt: its tokens from `at` on, `rows` × `cols` (the merged grid); its features once seen */
  final class Item(val at: Int, val rows: Int, val cols: Int, val hash: Long, val patches: Patches):
    def count: Int = rows * cols
    @volatile private[Pictures] var seen: Arr | Null = null

  /** the prompt's pads, in order, one picture each: each made the tower's count of pads */
  def apply(prompt: Array[Int], pad: Int, pictures: Seq[Picture], vision: Vision): Pictures =
    val at = prompt.indices.filter(prompt(_) == pad)
    require(at.length == pictures.length, s"${at.length} picture places in the prompt, ${pictures.length} pictures")
    val out = Array.newBuilder[Int]
    val items = Vector.newBuilder[Item]
    var from = 0
    var placed = 0
    for (i, p) <- at.zip(pictures) do
      out ++= prompt.slice(from, i)
      val patches = vision.patches(p)
      val m = patches.merge
      items += Item(i + placed, patches.rows / m, patches.cols / m, hash(p), patches)
      out ++= Array.fill(patches.tokens)(pad)
      placed += patches.tokens - 1
      from = i + 1
    out ++= prompt.drop(from)
    new Pictures(out.result(), items.result(), vision)

  /** a picture's own number: its size and its bytes (FNV-1a) */
  def hash(p: Picture): Long =
    var h = 0xcbf29ce484222325L ^ (p.width.toLong << 32 | p.height)
    for b <- p.rgb do h = (h ^ (b & 0xff)) * 0x100000001b3L
    h
