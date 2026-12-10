package mlx.llm

/** SQUEEZING EXPERTS BY SENSITIVITY (the idea of LookAtMyQuant's `measure` + `allocate`, on MLX's affine format): the
 * cost of squeezing each GROUP of weights (an expert block of a layer) to fewer bits is MEASURED (the KL to the
 * reference when only that group is squeezed), and a knapsack picks one bit width a group so the summed cost is least
 * inside a byte budget. Pure code: no model here — the measuring is a harness, the file writing another step. */
object Squeeze:
  /** MLX's affine quantization on the host: a group of `group` values -> `bits`-bit codes, a scale and a bias, a value
   * read back as `code * scale + bias`. The bias is the group's minimum, the scale its range over the codes' range */
  final case class Quantized(codes: Array[Int], scales: Array[Float], biases: Array[Float], group: Int, bits: Int)

  def quantize(x: Array[Float], group: Int, bits: Int): Quantized =
    require(x.length % group == 0, s"${x.length} values are not whole groups of $group")
    require(bits >= 1 && bits <= 8, s"$bits bits")
    val top = (1 << bits) - 1
    val groups = x.length / group
    val scales = new Array[Float](groups)
    val biases = new Array[Float](groups)
    val codes = new Array[Int](x.length)
    for g <- 0 until groups do
      val from = g * group
      var lo = Float.MaxValue; var hi = Float.MinValue
      for i <- from until from + group do { lo = math.min(lo, x(i)); hi = math.max(hi, x(i)) }
      val scale = if hi > lo then (hi - lo) / top else 1f
      scales(g) = scale
      biases(g) = lo
      for i <- from until from + group do codes(i) = math.max(0, math.min(top, math.round((x(i) - lo) / scale)))
    Quantized(codes, scales, biases, group, bits)

  def dequantize(q: Quantized): Array[Float] =
    Array.tabulate(q.codes.length)(i => q.codes(i) * q.scales(i / q.group) + q.biases(i / q.group))

  /** the bytes `values` weights take at `bits` bits with a 16-bit scale and bias a group */
  def bytes(values: Long, group: Int, bits: Int): Long = values * bits / 8 + values / group * 4

  /** One group's options: what each bit width costs (a measured KL, any non-negative number) and weighs (bytes) */
  final case class Group(name: String, options: Vector[Option])
  final case class Option(bits: Int, cost: Double, bytes: Long)

  /** THE KNAPSACK: one option of every group, the summed cost least among those whose bytes fit `budget`; the chosen
   * option's index a group, or None when even the lightest of each does not fit. Bytes counted in `unit`s (rounded up:
   * the budget is kept) so the table stays small — 4 MB over a 15 GB model is a few thousand columns. */
  def allocate(groups: Vector[Group], budget: Long, unit: Long = 1L << 20): scala.Option[Vector[Int]] =
    val cap = (budget / unit).toInt
    val inf = Double.PositiveInfinity
    // best(g)(w): the least cost of the first g groups in w units; from(g)(w): the option chosen to reach it
    val best = Array.fill(groups.length + 1)(Array.fill(cap + 1)(inf))
    val from = Array.fill(groups.length)(Array.fill(cap + 1)(-1))
    best(0)(0) = 0.0
    for (grp, g) <- groups.zipWithIndex; w <- 0 to cap if best(g)(w) < inf; (o, k) <- grp.options.zipWithIndex do
      val used = w + ((o.bytes + unit - 1) / unit).toInt
      if used <= cap && best(g)(w) + o.cost < best(g + 1)(used) then
        best(g + 1)(used) = best(g)(w) + o.cost
        from(g)(used) = k
    val end = (0 to cap).minByOption(best(groups.length)(_))
    end.filter(best(groups.length)(_) < inf).map { last =>
      var w = last
      Vector.tabulate(groups.length) { i =>
        val g = groups.length - 1 - i
        val k = from(g)(w)
        w -= ((groups(g).options(k).bytes + unit - 1) / unit).toInt
        k
      }.reverse
    }
