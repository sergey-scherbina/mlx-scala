package mlx.llm

import java.nio.file.Path
import mlx.*
import mlx.Mlx.*

/** Qwen4's vision tower against mlx_vlm's (okay-desk-private/qwen4/vision/vision_ref.py: the tower alone): the
 * patches of each picture, then the tower on the REFERENCE's own patches — embedded, after block 0, the features.
 * `visionCheck <vision_ref.safetensors> <picture.png>...` (the pictures in the order the reference had them) */
@main def visionCheck(ref: String, pictures: String*): Unit =
  val dir = Models.snapshot("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").get
  val t0 = System.nanoTime()
  val vision = Vision.load(dir).get
  println(f"tower loaded in ${(System.nanoTime() - t0) / 1e9}%.1f s")
  given s: Scope = new Scope
  val r = loadSafetensors(ref)
  def compare(name: String, ours: Array[Float], theirs: Array[Float]): Unit =
    require(ours.length == theirs.length, s"$name: ${ours.length} values, the reference ${theirs.length}")
    var dot = 0.0; var a2 = 0.0; var b2 = 0.0; var worst = 0.0
    for i <- ours.indices do
      dot += ours(i) * theirs(i); a2 += ours(i) * ours(i); b2 += theirs(i) * theirs(i)
      worst = math.max(worst, math.abs(ours(i) - theirs(i)))
    val rms = math.sqrt(ours.indices.map(i => math.pow(ours(i) - theirs(i), 2)).sum / ours.length)
    println(f"  $name%-10s cosine ${dot / math.sqrt(a2 * b2)}%.6f  rms diff $rms%.5f (theirs ${math.sqrt(b2 /
      ours.length)}%.4f)  worst $worst%.4f")
  for (path, i) <- pictures.filterNot(_.startsWith("--")).zipWithIndex do
    val img = javax.imageio.ImageIO.read(java.io.File(path))
    val rgb = new Array[Byte](img.getWidth * img.getHeight * 3)
    for y <- 0 until img.getHeight; x <- 0 until img.getWidth do
      val p = img.getRGB(x, y); val k = (y * img.getWidth + x) * 3
      rgb(k) = (p >> 16).toByte; rgb(k + 1) = (p >> 8).toByte; rgb(k + 2) = p.toByte
    val picture = Picture(img.getWidth, img.getHeight, rgb)
    val ours = vision.patches(picture)
    val grid = r(s"img$i.grid").toInts
    println(s"$path: our grid ${ours.rows} x ${ours.cols}, theirs ${grid(1)} x ${grid(2)}")
    // the reference's patch values are (c, t, y, x): ours (t, y, x, c)
    val px = r(s"img$i.pixels").toFloats; val per = ours.values.length / (ours.rows * ours.cols)
    val ps = vision.config.patch; val tt = vision.config.temporal
    val theirs = new Array[Float](px.length)
    for n <- 0 until ours.rows * ours.cols; ch <- 0 until 3; t <- 0 until tt; y <- 0 until ps; x <- 0 until ps do
      theirs(n * per + ((t * ps + y) * ps + x) * 3 + ch) = px(n * per + ((ch * tt + t) * ps + y) * ps + x)
    compare("patches", ours.values, theirs)
    val same = Patches(theirs, ours.rows, ours.cols, ours.merge)
    val t1 = System.nanoTime()
    val f = vision.features(same).eval()
    val secs = (System.nanoTime() - t1) / 1e9
    Scope(s)(compare("embedded", astype(vision.embedded(same), Dtype.Float32).toFloats, r(s"img$i.embedded").toFloats))
    compare("features", astype(f, Dtype.Float32).toFloats, r(s"img$i.features").toFloats)
    Scope(s) {
      val e = vision.embedded(same); val n = same.rows * same.cols
      val (cs, sn) = vision.rotaryOf(same)
      compare("block 0", astype(vision.block(0, e, cs, sn), Dtype.Float32).toFloats, r(s"img$i.block0").toFloats) }
    println(f"  features ${f.shape.mkString(" x ")} in $secs%.2f s (${same.tokens} tokens for the language model)")
  s.close()
  vision.close()
