package mlx.llm

import java.nio.file.Path

/** ONE FILE'S ALIGNED COPY, the file itself left as it is: to check `SafeTensors.realign` on a real model before it is
 * aligned in place. `sbt "llmJVM/Test/runMain mlx.llm.alignedCopy <file> <copy>"` */
@main def alignedCopy(file: String, copy: String): Unit =
  val t = System.nanoTime()
  SafeTensors.realign(Path.of(file).toRealPath(), Path.of(copy))
  println(s"aligned: ${SafeTensors.header(Path.of(copy)).aligned}, ${(System.nanoTime() - t) / 1000000} ms")
