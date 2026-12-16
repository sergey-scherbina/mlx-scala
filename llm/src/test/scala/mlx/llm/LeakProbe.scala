package mlx.llm

import mlx.*

/** WHAT A FINISHED SESSION LEAVES on the GPU: MLX's active memory after each session closed, less the prefix cache's
 * bytes — with no cache, a cache, a cache and marks, a batch of two. Grows when something a session made outlives it */
@main def leakProbe(repo: String, rounds: Int): Unit =
  val dir = Models.snapshot(repo).get
  val model = Model.load(dir)
  val chat = Chat.load(dir)
  def prompt(i: Int) = chat.ask(s"Story $i: tell a short tale about a fox number $i.", Map("enable_thinking" -> false))
  def gb(b: Long) = f"${b / 1e6}%.1f MB"
  def run(name: String, cache: PrefixCache | Null, marked: Boolean, twoAtOnce: Boolean): Unit =
    Mlx.clearCache()
    val base = Mlx.activeMemory
    for i <- 1 to rounds do
      val p = prompt(i)
      val batch = if twoAtOnce then Batch(model) else null
      val ss = (if twoAtOnce then Seq(p, prompt(1000 + i)) else Seq(p)).map(q =>
        Session(model, q, 64, chat.stops, cache, if marked then chat.marks(q) else Nil, batch = batch))
      var live = ss
      while live.nonEmpty do live = live.filter(_.next().nonEmpty)
      ss.foreach(_.close())
      Mlx.clearCache()
      val held = Mlx.activeMemory - base - (if cache == null then 0L else cache.bytes)
      if i == 1 || i % 5 == 0 then println(s"$name round $i: left ${gb(held)}" +
        (if cache == null then "" else s", cache ${gb(cache.bytes)} in ${cache.size}"))
    if cache != null then cache.clear()
    Mlx.clearCache()
    println(s"$name after clear: left ${gb(Mlx.activeMemory - base)}")
  run("plain", null, false, false)
  run("cache", PrefixCache(8L << 30), false, false)
  run("cache+marks", PrefixCache(8L << 30), true, false)
  run("batch2+cache+marks", PrefixCache(8L << 30), true, true)
  model.close()
