package mlx.llm

import java.nio.file.{Files, Path}
import scala.jdk.CollectionConverters.*

/** ALIGN THE MODELS ON DISK, IN PLACE: every .safetensors under the given directories (default: the HuggingFace cache)
 * whose tensors sit unaligned gets its header padded, so mapping it shares its pages and nothing is copied.
 * `sbt "llmJVM/Test/runMain mlx.llm.align [dir ...]"` */
@main def align(dirs: String*): Unit =
  val roots = if dirs.nonEmpty then dirs.map(Path.of(_)) else Seq(Path.of(sys.props("user.home"), ".cache", "huggingface", "hub"))
  val files = roots.flatMap(r => Files.walk(r, java.nio.file.FileVisitOption.FOLLOW_LINKS).iterator.asScala
    .filter(p => p.toString.endsWith(".safetensors") && Files.isRegularFile(p))).map(_.toRealPath()).distinct
  val todo = files.filterNot(p => SafeTensors.header(p).aligned)
  println(s"${files.size} files, ${todo.size} unaligned")
  todo.foreach { p => SafeTensors.alignInPlace(p); println(s"aligned $p") }
