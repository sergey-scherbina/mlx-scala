package mlx.llm

/** the platform's SHA-256 (JVM MessageDigest, Native CommonCrypto): FIPS 180-2 vectors, fed whole and in pieces */
class Sha256Suite extends munit.FunSuite:
  private def hash(parts: Array[Byte]*): String =
    val md = mlx.Sha256()
    parts.foreach(p => md.update(p, 0, p.length))
    PrefixStore.hex(md.digest())

  test("abc, the empty input, and two pieces equal one"):
    assertEquals(hash("abc".getBytes), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    assertEquals(hash(), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
    val s = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq".getBytes
    assertEquals(hash(s.take(10), s.drop(10)), hash(s))
    assertEquals(hash(s), "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1")
