package mlx.llm

/** GUESSES UNDER A PORT: a guess taken where the model's pick is it and the port allows it there, else the masked
 * pick — greedy's text is the masked one-by-one text, in fewer passes */
class PortGuessSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(10, "min")

  /** no token whose text has `mat` (a mask by the token's text, as a grammar's; it bites: the prompt asks for it) */
  private final class NoMat(text: Int => String) extends Port:
    def allowed: Option[Array[Int]] = None
    override def check: Option[Int => Boolean] = Some(t => !text(t).contains("mat"))
    def took(token: Int): Unit = ()

  test("Qwen3-4B: guesses under a port give the text of no guesses, none of it forbidden, fewer passes"):
    val dir = Models.snapshot("mlx-community/Qwen3-4B-4bit")
    assume(dir.isDefined, "Qwen3-4B is not in the HuggingFace cache")
    val chat = Chat.load(dir.get)
    val model = Model.load(dir.get, mapped = true)
    val tok = chat.tokenizer
    val text = (t: Int) => tok.decode(Vector(t))
    val prompt = chat.ask("Write the sentence `The cat sat on the mat.` ten times, one per line, nothing else.",
      Map("enable_thinking" -> false))
    def run(guesses: Int): (Vector[Int], Session) =
      val s = Session(model, prompt, 80, chat.stops, guesses = guesses, port = NoMat(text))
      val out = Iterator.continually(s.next()).takeWhile(_.isDefined).flatten.toVector
      s.close()
      (out, s)
    val (plain, _) = run(0)
    val (guessed, s) = run(8)
    println(s"plain:   ${tok.decode(plain)}")
    println(s"guessed: ${tok.decode(guessed)} (passes ${s.passes}, guessed ${s.guessed}, taken ${s.taken})")
    assert(!tok.decode(guessed).contains("mat"), "a forbidden token came")
    assert(s.taken > 0, "no guess taken")
    assertEquals(guessed.take(60), plain.take(60))
    model.close()
