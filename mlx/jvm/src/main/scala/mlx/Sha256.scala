package mlx

/** SHA-256, fed in pieces: on the JVM, its MessageDigest */
final class Sha256:
  private val md = java.security.MessageDigest.getInstance("SHA-256")
  def update(bytes: Array[Byte], off: Int, len: Int): Unit = md.update(bytes, off, len)
  def update(bytes: Array[Byte]): Unit = md.update(bytes)
  def digest(): Array[Byte] = md.digest()
