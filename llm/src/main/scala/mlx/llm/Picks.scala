package mlx.llm

import mlx.*
import mlx.Mlx.*

/**
 * SOME EXPERTS EXACT, THE OTHERS COARSE: a mixture asks few of a layer's experts often. Those are read at their full
 * width, the others at the narrow one, so the pages of the rare ones' exact weights and of the often ones' coarse
 * weights are never touched and the OS takes them back: with a share `s` exact a layer is `s` · 0.45 + (1 - s) · 0.25 GB.
 *
 * A pass computes every pick both ways and keeps the right one, no waiting for the CPU to sort them. A pick that is
 * not to be read one way is sent there to an expert that is (`first`), its number thrown away.
 */
final class Picks(val exact: Vector[Int], experts: Int)(using Scope):
  require(exact.nonEmpty && exact.distinct.length == exact.length && exact.length < experts &&
    exact.forall(e => e >= 0 && e < experts), s"some of the $experts experts exact, not all")
  private val is = exact.toSet
  private val other = (0 until experts).find(!is(_)).get
  private def table(f: Int => Int) = astype(ints(Array.tabulate(experts)(f), experts), Dtype.UInt32).eval()
  private val toExact = table(e => if is(e) then e else exact.head)
  private val toCoarse = table(e => if is(e) then other else e)
  private val which = astype(ints(Array.tabulate(experts)(e => if is(e) then 1 else 0), experts), Dtype.Bool).eval()

  /** the picks `idx` [..] through `full` and `coarse` (each [.., 1, H] for its picks), each pick by its own way */
  def apply(idx: Arr)(full: Arr => Arr, coarse: Arr => Arr)(using Scope): Arr =
    where(expandDims(expandDims(take(which, idx, 0), -1), -1), full(take(toExact, idx, 0)),
      coarse(take(toCoarse, idx, 0)))

object Picks:
  /** the `k` experts of a layer asked most, by how often each was */
  def most(counts: Array[Long], k: Int): Vector[Int] =
    counts.indices.sortBy(e => (-counts(e), e)).take(k).toVector
  /** the share of the picks that fall on `exact` */
  def share(counts: Array[Long], exact: Vector[Int]): Double =
    val all = counts.sum
    if all == 0 then 0.0 else exact.map(counts(_)).sum.toDouble / all
