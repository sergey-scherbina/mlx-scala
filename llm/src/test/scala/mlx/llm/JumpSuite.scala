package mlx.llm

/** JUMP-FORWARD (`Port.forced`): tokens a port allows one way only, taken without a pick and fed in one pass with the
 * token read — the same text as the port forcing them one step at a time by its mask, in fewer passes */
class JumpSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(10, "min")

  /** after the model's first `after` tokens, `fixed` is the only way on; then free again */
  private final class Fixed(fixed: Array[Int], after: Int, jump: Boolean) extends Port:
    private var taken = 0
    private def inFixed = taken >= after && taken < after + fixed.length
    def allowed: Option[Array[Int]] = if inFixed then Some(Array(fixed(taken - after))) else None
    def took(token: Int): Unit = taken += 1
    override def forced: Array[Int] =
      if jump && inFixed then fixed.drop(taken - after) else Array.emptyIntArray

  test("Qwen3-4B: forced tokens fed in one pass give the masked one-by-one text, the forced part in place"):
    val dir = Models.snapshot("mlx-community/Qwen3-4B-4bit")
    assume(dir.isDefined, "Qwen3-4B is not in the HuggingFace cache")
    val chat = Chat.load(dir.get)
    val model = Model.load(dir.get, mapped = true)
    val tok = chat.tokenizer
    val prompt = chat.ask("Write a short JSON object describing a cat, one key per line.",
      Map("enable_thinking" -> false))
    val fixed = tok.encode("{\n  \"name\": \"")
    def run(jump: Boolean): (Vector[Int], Int) =
      val s = Session(model, prompt, 60, chat.stops, port = Fixed(fixed, 1, jump))
      val out = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toVector
      s.close()
      (out, s.jumped)
    val (stepped, j0) = run(jump = false)
    val (jumped, j1) = run(jump = true)
    println(s"stepped: ${tok.decode(stepped)}")
    println(s"jumped:  ${tok.decode(jumped)} (${j1} forced)")
    assertEquals(j0, 0)
    assertEquals(j1, fixed.length)
    assertEquals(jumped.slice(1, 1 + fixed.length), fixed.toVector)
    // the same greedy text: one pass of many tokens and many passes of one agree (bf16: the first 24 at least)
    assertEquals(jumped.take(24), stepped.take(24))
    model.close()

  test("Qwen3-4B: a port's session in a batch: rows masked, the forced part its own pass, the plain one unchanged"):
    val dir = Models.snapshot("mlx-community/Qwen3-4B-4bit")
    assume(dir.isDefined, "Qwen3-4B is not in the HuggingFace cache")
    val chat = Chat.load(dir.get)
    val model = Model.load(dir.get, mapped = true)
    val tok = chat.tokenizer
    val p1 = chat.ask("Write a short JSON object describing a cat, one key per line.", Map("enable_thinking" -> false))
    val p2 = chat.ask("Explain in two sentences why the sky is blue.", Map("enable_thinking" -> false))
    val fixed = tok.encode("{\n  \"name\": \"")
    def alone(p: Array[Int], port: Port | Null): Vector[Int] =
      val s = Session(model, p, 60, chat.stops, port = port)
      val out = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toVector
      s.close(); out
    val a1 = alone(p1, Fixed(fixed, 1, jump = false))
    val a2 = alone(p2, null)
    val batch = Batch(model)
    val s1 = Session(model, p1, 60, chat.stops, port = Fixed(fixed, 1, jump = true), batch = batch)
    val s2 = Session(model, p2, 60, chat.stops, batch = batch)
    val (o1, o2) = (Vector.newBuilder[Int], Vector.newBuilder[Int])
    var open = Set(1, 2)
    while open.nonEmpty do
      if open(1) then s1.next() match { case Some(t) => o1 += t; case None => open -= 1 }
      if open(2) then s2.next() match { case Some(t) => o2 += t; case None => open -= 2 }
    val (b1, b2) = (o1.result(), o2.result())
    println(s"batched port: ${tok.decode(b1)} (rounds ${batch.rounds}, stepped ${batch.stepped}, jumped ${s1.jumped})")
    val j = s1.jumped
    s1.close(); s2.close()
    assertEquals(j, fixed.length)   // in a batch too: its own pass of the forced tokens
    assertEquals(b1.slice(1, 1 + fixed.length), fixed.toVector)
    // bf16 batched rows against alone: the same greedy text for a while
    assertEquals(b1.take(20), a1.take(20))
    assertEquals(b2.take(20), a2.take(20))
    assert(batch.stepped > batch.rounds, s"the port's session did not share the rounds: ${batch.stepped}/${batch.rounds}")
    model.close()
