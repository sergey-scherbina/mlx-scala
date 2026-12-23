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
