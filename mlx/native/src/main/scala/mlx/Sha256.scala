package mlx

import scala.scalanative.unsafe.*
import scala.scalanative.unsigned.*

/** CommonCrypto's SHA-256 (in libSystem: nothing to link) */
@extern
private object CommonCrypto:
  def CC_SHA256_Init(ctx: Ptr[Byte]): CInt = extern
  def CC_SHA256_Update(ctx: Ptr[Byte], data: Ptr[Byte], len: CUnsignedInt): CInt = extern
  def CC_SHA256_Final(md: Ptr[Byte], ctx: Ptr[Byte]): CInt = extern

/** SHA-256, fed in pieces: on Scala Native, CommonCrypto's (the javalib has no MessageDigest) */
final class Sha256:
  private val ctx = new Array[Byte](128)   // CC_SHA256_CTX is 104 bytes; the heap does not move arrays
  CommonCrypto.CC_SHA256_Init(ctx.at(0))
  def update(bytes: Array[Byte], off: Int, len: Int): Unit =
    if len > 0 then CommonCrypto.CC_SHA256_Update(ctx.at(0), bytes.at(off), len.toUInt)
  def update(bytes: Array[Byte]): Unit = update(bytes, 0, bytes.length)
  def digest(): Array[Byte] =
    val out = new Array[Byte](32)
    CommonCrypto.CC_SHA256_Final(out.at(0), ctx.at(0))
    out
