package mlx.llm

import java.nio.file.{Files, Path}
import mlx.*
import mlx.Mlx.*
import okay.effects.json.Json

/** A PICTURE as the vision tower takes it: `width` × `height` pixels, three bytes each (R, G, B), row after row.
 * Decoding a file (PNG, JPEG, ...) is the application's: macOS `sips` gives a BMP, `Picture.bmp` reads it. */
final case class Picture(width: Int, height: Int, rgb: Array[Byte]):
  require(rgb.length == width * height * 3, s"$width x $height needs ${width * height * 3} bytes, not ${rgb.length}")
  def at(x: Int, y: Int, c: Int): Int = rgb((y * width + x) * 3 + c) & 0xff

object Picture:
  /** an uncompressed BMP (24 or 32 bits a pixel, rows bottom-up or top-down), as `sips -s format bmp` writes it */
  def bmp(bytes: Array[Byte]): Picture =
    def u16(i: Int) = (bytes(i) & 0xff) | (bytes(i + 1) & 0xff) << 8
    def i32(i: Int) = u16(i) | u16(i + 2) << 16
    require(bytes.length > 54 && bytes(0) == 'B' && bytes(1) == 'M', "not a BMP")
    val data = i32(10); val w = i32(18); val h0 = i32(22); val bpp = u16(28); val compression = i32(30)
    require(bpp == 24 || bpp == 32, s"BMP of $bpp bits a pixel"); require(compression == 0 || compression == 3,
      s"compressed BMP ($compression)")
    val h = math.abs(h0); val up = h0 > 0; val step = bpp / 8; val row = (w * step + 3) / 4 * 4
    val rgb = new Array[Byte](w * h * 3)
    for y <- 0 until h; x <- 0 until w do
      val src = data + (if up then h - 1 - y else y) * row + x * step; val dst = (y * w + x) * 3
      rgb(dst) = bytes(src + 2); rgb(dst + 1) = bytes(src + 1); rgb(dst + 2) = bytes(src)
    Picture(w, h, rgb)

  /** PIL's bicubic resize (a = -0.5, the support widened when it shrinks), a pass a direction, each pass rounded to
   * bytes as PIL rounds an 8-bit image: the processor of Qwen-VL resizes with it */
  def resized(p: Picture, w: Int, h: Int): Picture =
    def cubic(x0: Double): Double =
      val a = -0.5; val x = math.abs(x0)
      if x < 1 then ((a + 2) * x - (a + 3)) * x * x + 1 else if x < 2 then (((x - 5) * x + 8) * x - 4) * a else 0
    // for each output place: the first input place and the weights
    def taps(in: Int, out: Int): Array[(Int, Array[Double])] =
      val scale = in.toDouble / out; val filterScale = math.max(scale, 1.0); val support = 2.0 * filterScale
      Array.tabulate(out) { i =>
        val center = (i + 0.5) * scale
        val lo = math.max((center - support + 0.5).toInt, 0); val hi = math.min((center + support + 0.5).toInt, in)
        val ws = Array.tabulate(hi - lo)(k => cubic((k + lo - center + 0.5) / filterScale))
        val sum = ws.sum; (lo, ws.map(_ / sum)) }
    def clip(v: Double) = math.min(255, math.max(0, math.round(v).toInt)).toByte
    var cur = p
    if w != cur.width then
      val t = taps(cur.width, w); val src = cur; val out = new Array[Byte](w * src.height * 3)
      for y <- 0 until src.height; x <- 0 until w; c <- 0 until 3 do
        val (lo, ws) = t(x); var s = 0.0; var k = 0
        while k < ws.length do { s += ws(k) * src.at(lo + k, y, c); k += 1 }
        out((y * w + x) * 3 + c) = clip(s)
      cur = Picture(w, src.height, out)
    if h != cur.height then
      val t = taps(cur.height, h); val src = cur; val out = new Array[Byte](src.width * h * 3)
      for y <- 0 until h; x <- 0 until src.width; c <- 0 until 3 do
        val (lo, ws) = t(y); var s = 0.0; var k = 0
        while k < ws.length do { s += ws(k) * src.at(x, lo + k, c); k += 1 }
        out((y * src.width + x) * 3 + c) = clip(s)
      cur = Picture(src.width, h, out)
    cur

final case class VisionConfig(depth: Int, hidden: Int, heads: Int, mlp: Int, patch: Int, temporal: Int, merge: Int,
    positions: Int, out: Int, minPixels: Int, maxPixels: Int, mean: Vector[Float], std: Vector[Float]):
  def side: Int = math.sqrt(positions.toDouble).round.toInt
  def headDim: Int = hidden / heads
  def factor: Int = patch * merge

object VisionConfig:
  def apply(dir: Path): VisionConfig =
    val v = Json.fromText(Files.readString(dir.resolve("config.json")))("vision_config")
    val pp = dir.resolve("preprocessor_config.json")
    val p = if Files.exists(pp) then Some(Json.fromText(Files.readString(pp))) else None
    def floats(k: String, d: Float) = p.flatMap(_.field(k)).map(_.list.map(_.double.toFloat))
      .getOrElse(Vector(d, d, d))
    VisionConfig(v("depth").int, v("hidden_size").int, v("num_heads").int, v("intermediate_size").int,
      v("patch_size").int, v("temporal_patch_size").int, v("spatial_merge_size").int,
      v("num_position_embeddings").int, v("out_hidden_size").int,
      p.flatMap(_.field("size")).flatMap(_.field("shortest_edge")).map(_.int).getOrElse(56 * 56),
      p.flatMap(_.field("size")).flatMap(_.field("longest_edge")).map(_.int).getOrElse(28 * 28 * 1280),
      floats("image_mean", 0.5f), floats("image_std", 0.5f))

/** A picture's patches as the tower reads them: `values` (n × temporal·patch·patch·3, each patch's pixels in the
 * order the patch embedding's weight [hidden, t, y, x, c] has them), its grid of patches, and how many tokens it is
 * for the language model (the grid's 2×2 blocks) */
final case class Patches(values: Array[Float], rows: Int, cols: Int, merge: Int):
  def tokens: Int = rows * cols / (merge * merge)

/**
 * QWEN-VL's VISION TOWER (Qwen3-VL, Qwen3.5, Qwen4: the same, `vision_tower.*`): a picture into the vectors the
 * language model takes in place of its `<|image_pad|>` tokens, one for each 2×2 block of 16-pixel patches.
 *
 * Patches by a linear map (the 3D convolution of stride = kernel), learned positions interpolated to the grid, 27
 * blocks (LayerNorm, attention with 2D rotary over the whole picture, MLP with gelu(tanh)), the merger (LayerNorm, the
 * 2×2 block's four vectors as one, a GELU MLP to the language model's width). As mlx_vlm's `qwen3_vl.VisionModel`.
 */
final class Vision(val config: VisionConfig, w: Map[String, Arr], own: Scope):
  import Vision.*
  private val c = config

  /** the size the processor resizes to: multiples of patch·merge, within its pixels (HF's `smart_resize`) */
  def size(width: Int, height: Int): (Int, Int) =
    val f = c.factor
    require(math.max(width, height).toDouble / math.min(width, height) <= 200, "a picture 200 times longer than wide")
    var hb = math.round(height.toDouble / f).toInt * f; var wb = math.round(width.toDouble / f).toInt * f
    if hb.toLong * wb > c.maxPixels then
      val beta = math.sqrt(height.toDouble * width / c.maxPixels)
      hb = math.max(f, math.floor(height / beta / f).toInt * f); wb = math.max(f, math.floor(width / beta / f).toInt * f)
    else if hb.toLong * wb < c.minPixels then
      val beta = math.sqrt(c.minPixels / (height.toDouble * width))
      hb = math.ceil(height * beta / f).toInt * f; wb = math.ceil(width * beta / f).toInt * f
    (wb, hb)

  /** the picture resized, normalized, cut into patches in the processor's order (2×2 blocks of patches, row by row) */
  def patches(picture: Picture): Patches =
    val (wb, hb) = size(picture.width, picture.height)
    val p = if wb == picture.width && hb == picture.height then picture else Picture.resized(picture, wb, hb)
    val ps = c.patch; val m = c.merge; val rows = hb / ps; val cols = wb / ps; val per = c.temporal * ps * ps * 3
    val out = new Array[Float](rows * cols * per)
    var n = 0
    for br <- 0 until rows / m; bc <- 0 until cols / m; mr <- 0 until m; mc <- 0 until m do
      val r = br * m + mr; val col = bc * m + mc; var i = n * per
      for _ <- 0 until c.temporal; y <- 0 until ps; x <- 0 until ps; ch <- 0 until 3 do
        out(i) = (p.at(col * ps + x, r * ps + y, ch) / 255f - c.mean(ch)) / c.std(ch); i += 1
      n += 1
    Patches(out, rows, cols, m)

  /** the picture's vectors for the language model: tokens × out (bf16) */
  def apply(picture: Picture)(using s: Scope): Arr = features(patches(picture))

  def features(p: Patches)(using s: Scope): Arr =
    val n = p.rows * p.cols
    var h = Scope(s)(embedded(p))
    val (cos, sin) = rotary(p)
    try
      for b <- 0 until c.depth do h = Scope(s)(block(b, h, cos, sin))
      Scope(s)(merger(h))
    finally { s.release(cos); s.release(sin) }

  /** the patches embedded, positions added: n × hidden (bf16) */
  def embedded(p: Patches)(using s: Scope): Arr =
    val n = p.rows * p.cols
    val x = astype(floats(p.values, n, p.values.length / n), Dtype.BFloat16)
    val wp = reshape(w("patch_embed.proj.weight"), c.hidden, -1)
    add(add(matmul(x, transpose(wp, 1, 0)), w("patch_embed.proj.bias")), positions(p))

  /** the learned positions (side × side) at the grid's places, bilinear, in the patches' order */
  private def positions(p: Patches)(using s: Scope): Arr =
    val side = c.side; val m = c.merge
    def lin(k: Int) = Array.tabulate(k)(i => if k == 1 then 0.0 else i * (side - 1).toDouble / (k - 1))
    val hs = lin(p.rows); val ws = lin(p.cols); val n = p.rows * p.cols
    val idx = new Array[Int](4 * n); val wt = new Array[Float](4 * n)
    var k = 0
    for br <- 0 until p.rows / m; bc <- 0 until p.cols / m; mr <- 0 until m; mc <- 0 until m do
      val r = br * m + mr; val col = bc * m + mc
      val h0 = hs(r).toInt; val w0 = ws(col).toInt
      val h1 = math.min(h0 + 1, side - 1); val w1 = math.min(w0 + 1, side - 1)
      val dh = (hs(r) - h0).toFloat; val dw = (ws(col) - w0).toFloat
      idx(k) = h0 * side + w0; idx(n + k) = h0 * side + w1; idx(2 * n + k) = h1 * side + w0; idx(3 * n + k) = h1 * side + w1
      wt(k) = (1 - dh) * (1 - dw); wt(n + k) = (1 - dh) * dw; wt(2 * n + k) = dh * (1 - dw); wt(3 * n + k) = dh * dw
      k += 1
    val rows = reshape(take(w("pos_embed.weight"), ints(idx, 4 * n), 0), 4, n, c.hidden)
    sum(multiply(rows, astype(floats(wt, 4, n, 1), Dtype.BFloat16)), 0)

  /** the 2D rotary's cos and sin (n × head dim, float32): half of the frequencies by the row, half by the column */
  def rotaryOf(p: Patches)(using s: Scope): (Arr, Arr) = rotary(p)
  private def rotary(p: Patches)(using s: Scope): (Arr, Arr) =
    val d = c.headDim / 2; val f = d / 2; val m = c.merge; val n = p.rows * p.cols
    val inv = Array.tabulate(f)(i => 1.0 / math.pow(10000.0, 2.0 * i / d))
    val cs = new Array[Float](n * c.headDim); val sn = new Array[Float](n * c.headDim)
    var k = 0
    for br <- 0 until p.rows / m; bc <- 0 until p.cols / m; mr <- 0 until m; mc <- 0 until m do
      val r = br * m + mr; val col = bc * m + mc
      for j <- 0 until d do
        val a = (if j < f then r * inv(j) else col * inv(j - f)).toFloat // float32 as the reference's outer product
        val cv = math.cos(a).toFloat; val sv = math.sin(a).toFloat
        cs(k * c.headDim + j) = cv; cs(k * c.headDim + d + j) = cv; sn(k * c.headDim + j) = sv; sn(k * c.headDim + d + j) = sv
      k += 1
    (floats(cs, n, 1, c.headDim), floats(sn, n, 1, c.headDim))

  def block(b: Int, x: Arr, cos: Arr, sin: Arr)(using s: Scope): Arr =
    val pre = s"blocks.$b."
    def wt(k: String) = w(pre + k)
    val n = x.shape(0); val hd = c.headDim
    val qkv = reshape(linear(layerNorm(x, wt("norm1.weight"), wt("norm1.bias")), wt("attn.qkv.weight"),
      wt("attn.qkv.bias")), n, 3, c.heads, hd)
    def part(i: Int) = reshape(slice(qkv, Seq(0, i, 0, 0), Seq(n, i + 1, c.heads, hd)), n, c.heads, hd)
    def roped(t: Arr) = astype(add(multiply(astype(t, Dtype.Float32), cos),
      multiply(astype(rotateHalf(t), Dtype.Float32), sin)), Dtype.BFloat16)
    def heads(t: Arr) = expandDims(transpose(t, 1, 0, 2), 0)
    val o = attention(heads(roped(part(0))), heads(roped(part(1))), heads(part(2)), math.pow(hd, -0.5).toFloat, false)
    val attn = linear(reshape(transpose(squeeze(o, 0), 1, 0, 2), n, c.hidden), wt("attn.proj.weight"), wt("attn.proj.bias"))
    val y = add(x, attn)
    val mlp = linear(geluTanh(linear(layerNorm(y, wt("norm2.weight"), wt("norm2.bias")), wt("mlp.linear_fc1.weight"),
      wt("mlp.linear_fc1.bias"))), wt("mlp.linear_fc2.weight"), wt("mlp.linear_fc2.bias"))
    add(y, mlp)

  def merger(x: Arr)(using s: Scope): Arr =
    val g = c.merge * c.merge
    val h = reshape(layerNorm(x, w("merger.norm.weight"), w("merger.norm.bias")), -1, c.hidden * g)
    linear(gelu(linear(h, w("merger.linear_fc1.weight"), w("merger.linear_fc1.bias"))), w("merger.linear_fc2.weight"),
      w("merger.linear_fc2.bias"))

  def close(): Unit = own.close()

object Vision:
  val prefix = "vision_tower."

  /** the tower's weights of a model directory (mapped, then read: 0.85 GB for Qwen4's), or None when it has none */
  def load(dir: Path): Option[Vision] =
    val cfg = Json.fromText(Files.readString(dir.resolve("config.json")))
    if cfg.field("vision_config").isEmpty then None
    else
      Mlx.init()
      val own = new Scope
      given Scope = own
      val all = SafeTensors.shards(dir).flatMap(SafeTensors.load(_, true)).toMap
      val (mine, rest) = all.partition((k, _) => k.startsWith(prefix))
      rest.values.foreach(own.release)
      if mine.isEmpty then { own.close(); None }
      else
        val w = mine.map((k, v) => k.stripPrefix(prefix) -> v)
        evalAll(w.values.toSeq)
        Some(Vision(VisionConfig(dir), w, own))

  def linear(x: Arr, weight: Arr, bias: Arr)(using s: Scope): Arr = add(matmul(x, transpose(weight, 1, 0)), bias)

  /** LayerNorm over the last axis, eps 1e-6, in float32, back to the input's type */
  def layerNorm(x: Arr, weight: Arr, bias: Arr)(using s: Scope): Arr =
    val d = x.shape.last
    val f = astype(x, Dtype.Float32)
    val mean = divide(sum(f, -1, true), scalar(d.toFloat))
    val xc = subtract(f, mean)
    val v = divide(sum(multiply(xc, xc), -1, true), scalar(d.toFloat))
    val y = multiply(xc, rsqrt(add(v, scalar(1e-6f))))
    astype(add(multiply(y, astype(weight, Dtype.Float32)), astype(bias, Dtype.Float32)), x.dtype)

  def rotateHalf(x: Arr)(using s: Scope): Arr =
    val sh = x.shape; val d = sh.last; val lo = Seq.fill(sh.length)(0)
    val first = slice(x, lo, sh.updated(sh.length - 1, d / 2)); val second = slice(x, lo.updated(sh.length - 1, d / 2), sh)
    concatenate(Seq(negative(second), first), sh.length - 1)

  private def tanh(x: Arr)(using s: Scope): Arr = subtract(multiply(scalar(2f), sigmoid(multiply(scalar(2f), x))),
    scalar(1f))

  /** gelu by tanh, as torch's approximate="tanh" (computed in float32) */
  def geluTanh(x: Arr)(using s: Scope): Arr =
    val f = astype(x, Dtype.Float32)
    val inner = multiply(scalar(math.sqrt(2 / math.Pi).toFloat), add(f, multiply(scalar(0.044715f), multiply(f,
      multiply(f, f)))))
    astype(multiply(multiply(scalar(0.5f), f), add(scalar(1f), tanh(inner))), x.dtype)

  /** erf by Abramowitz & Stegun 7.1.26 (error under 1.5e-7): MLX's erf is not bound here */
  def erf(x: Arr)(using s: Scope): Arr =
    val a = maximum(x, negative(x))
    val t = divide(scalar(1f), add(scalar(1f), multiply(scalar(0.3275911f), a)))
    val poly = Seq(1.061405429f, -1.453152027f, 1.421413741f, -0.284496736f, 0.254829592f)
      .foldLeft(scalar(0f))((acc, k) => multiply(add(acc, scalar(k)), t))
    val y = subtract(scalar(1f), multiply(poly, exp(negative(multiply(x, x)))))
    where(greater(x, scalar(0f)), y, negative(y))

  /** the exact gelu, x·Φ(x) (computed in float32) */
  def gelu(x: Arr)(using s: Scope): Arr =
    val f = astype(x, Dtype.Float32)
    astype(multiply(multiply(scalar(0.5f), f), add(scalar(1f), erf(multiply(f, scalar((1 / math.sqrt(2)).toFloat))))),
      x.dtype)
