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
