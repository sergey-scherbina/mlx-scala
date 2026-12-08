package mlx.llm

import mlx.*
import mlx.Mlx.*
import scala.util.chaining.*

/** A KV CACHE'S SNAPSHOT IN 8 BITS (Qwen4): about half the bytes; restored (from memory or from a file's tensors) the
 * keys and values are within the quantization's step, the positions the same; requantized they do not drift */
class KvSnapSuite extends munit.FunSuite:
  private val (kv, hd, n) = (2, 128, 300)
  private def data(seed: Int, count: Int) =
    val r = scala.util.Random(seed)
    Array.fill(count)((r.nextGaussian() * 2).toFloat)

  private def filled(bits: Int)(using Scope): KvCache =
    val c = KvCache(kv, hd, bits)
    val k = astype(floats(data(1, kv * n * hd), 1, kv, n, hd), Dtype.BFloat16)
    val v = astype(floats(data(2, kv * n * hd), 1, kv, n, hd), Dtype.BFloat16)
    c.update(k, v)
    c

  private def keysOf(c: KvCache)(using Scope): Array[Float] =
    val k = floats(Array.fill(kv * hd)(0f), 1, kv, 1, hd)
    val (keys, _) = c.update(astype(k, Dtype.BFloat16), astype(k, Dtype.BFloat16))
    val out = astype(slice(keys, Seq(0, 0, 0, 0), Seq(1, kv, n, hd)), Dtype.Float32).toFloats
    c.offset = n // the probe position dropped again
    out

  test("8 bits: about half the bytes, the same positions, values within the step") {
    given Scope = new Scope
    val dense = filled(0)
    val quant = filled(8)
    val (sd, sq) = (dense.snapshot(), quant.snapshot())
    assert(sq.bytes < sd.bytes * 0.6, s"${sq.bytes} of ${sd.bytes}")
    val back = KvCache(kv, hd)
    back.restore(sq)
    assertEquals(back.offset, n)
    val a = keysOf(KvCache(kv, hd).pipe { c => c.restore(sd); c })
    val b = keysOf(back)
    val worst = a.zip(b).map((x, y) => math.abs(x - y)).max
    assert(worst < 0.1, s"max |Δ| $worst")
  }

  test("through a file's tensors: the same cache") {
    given Scope = new Scope
    val quant = filled(8)
    val snap = quant.snapshot()
    val loaded = snap.tensors(3).toMap
    val meta = snap.meta(3)
    assertEquals(meta("3.kvbits"), "8")
    val again = KvCache.snapOf(3, loaded, meta, kv, hd)
    val (x, y) = (KvCache(kv, hd), KvCache(kv, hd))
    x.restore(snap)
    y.restore(again)
    assertEquals(keysOf(x).toVector, keysOf(y).toVector)
  }

  test("requantized, no drift") {
    given Scope = new Scope
    val first = KvCache(kv, hd, 8)
    first.restore(filled(8).snapshot())
    val a = keysOf(first)
    val second = KvCache(kv, hd, 8)
    second.restore(first.snapshot())
    val b = keysOf(second)
    // not bit-exact (the scales come out of bf16 values again) but within one step of the grid, 16 / 255 here
    val worst = a.zip(b).map((x, y) => math.abs(x - y)).max
    assert(worst < 0.1, s"max |Δ| $worst")
  }
