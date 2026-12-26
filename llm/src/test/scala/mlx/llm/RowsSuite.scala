package mlx.llm

import java.nio.file.Files

class RowsSuite extends munit.FunSuite:
  test("Rows.read: the bytes at an offset, without the OS keeping the file's pages"):
    val f = Files.createTempFile("rows", ".bin")
    val data = Array.tabulate[Byte](10000)(i => (i * 7 + 3).toByte)
    Files.write(f, data)
    val got = Rows.read(f, 1234, 500)
    val want = java.util.Arrays.copyOfRange(data, 1234, 1734)
    assert(java.util.Arrays.equals(got.array, want))
    // the end of the file: short is an error, not zeros
    intercept[Exception](Rows.read(f, 9900, 500))
    Files.delete(f)

  test("Rows.each: every one done once when it returns, many at once; a failure is thrown"):
    for n <- Seq(0, 1, 16, 1000) do
      val done = java.util.concurrent.atomic.AtomicIntegerArray(n)
      Rows.each(n)(i => done.incrementAndGet(i))
      assertEquals((0 until n).count(done.get(_) == 1), n)
    if Rows.threads > 1 then
      val both = java.util.concurrent.CountDownLatch(2) // one after another would wait for ever
      Rows.each(2) { _ => both.countDown(); assert(both.await(10, java.util.concurrent.TimeUnit.SECONDS)) }
    intercept[IllegalStateException](Rows.each(100)(i => if i == 57 then throw IllegalStateException("no row")))

  test("RowCache: the most recently used rows stay, the eldest goes, hits and misses are counted"):
    val c = RowCache(2)
    assertEquals(c.get(1L), null)
    c.put(1L, Array(1f)); c.put(2L, Array(2f))
    assertEquals(c.get(1L).toList, List(1f))   // 1 is now the freshest
    c.put(3L, Array(3f))                         // 2 goes
    assertEquals(c.get(2L), null)
    assertEquals(c.get(3L).toList, List(3f))
    assertEquals((c.hits, c.misses), (2L, 2L))

  test("RowCache of 0: keeps nothing"):
    val c = RowCache(0)
    c.put(1L, Array(1f))
    assertEquals(c.get(1L), null)

  test("RowReader: the same values whatever was read ahead, each row of an ahead read once; a failure is `of`'s"):
    val reads = java.util.concurrent.atomic.AtomicInteger(0)
    @volatile var broken = false
    def value(r: Long) = Array(r.toFloat, r * 2f)
    val x = RowReader(50, { r =>
      if broken then throw IllegalStateException("no row")
      reads.incrementAndGet(); value(r) })
    val rnd = new scala.util.Random(5)
    def some(n: Int) = Array.fill(n)(rnd.nextInt(400).toLong).distinct
    for _ <- 0 until 300 do
      val next = some(1 + rnd.nextInt(80))
      if rnd.nextBoolean() then x.ahead(next)
      if rnd.nextInt(4) == 0 then x.ahead(some(30))          // another request's, or a wrong guess
      val asked = if rnd.nextInt(3) == 0 then some(40) else next
      assertEquals(x.of(asked).map(_.toSeq).toSeq, asked.map(value(_).toSeq).toSeq)
    val fresh = Array.tabulate(60)(1000L + _)
    val before = { x.of(some(5)); Thread.sleep(50); reads.get }
    x.ahead(fresh); x.ahead(fresh); x.of(fresh)
    assertEquals(reads.get - before, 60)
    // the next chunk read ahead while this one is asked for, a third of their rows the same: still there for it
    val (a, b) = (Array.tabulate(60)(2000L + _), Array.tabulate(60)(2040L + _))
    x.ahead(a); x.ahead(b); x.of(a); x.of(Array(2045L)); Thread.sleep(50)
    val both = reads.get
    assertEquals(x.of(b).map(_.toSeq).toSeq, b.map(value(_).toSeq).toSeq)
    assertEquals(reads.get, both)
    broken = true
    x.ahead(Array(5000L)); intercept[IllegalStateException](x.of(Array(5000L)))
    broken = false
    assertEquals(x.of(Array(5000L)).head.toSeq, value(5000L).toSeq)
