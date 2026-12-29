package mlx.llm

import java.nio.file.{Files, Path}

class BigModelSuite extends munit.FunSuite:
  /** a directory with 9 KB of "weights", the limit 1 KB (as GB), the lock a file of its own */
  private def withDir[A](f: Path => A): A =
    val dir = Files.createTempDirectory("big")
    Files.write(dir.resolve("m.safetensors"), new Array[Byte](9 * 1024))
    sys.props("okay.big.gb") = "0.000001"
    sys.props("mlx.scala.big.lock") = dir.resolve("big.lock").toString
    try f(dir) finally { sys.props.remove("okay.big.gb"); sys.props.remove("mlx.scala.big.lock") }

  test("under the limit: no lock") {
    withDir { dir =>
      sys.props("okay.big.gb") = "1"
      BigModel.acquire(dir, "small")
      assert(!Files.exists(BigModel.lockFile))
    }
  }

  test("over it: the lock is a file, shared within the process, gone with the last close") {
    withDir { dir =>
      val a = BigModel.acquire(dir, "first")
      assert(BigModel.holder.exists(_.endsWith("first")))
      val b = BigModel.acquire(dir, "second")
      a.close(); a.close()
      assert(Files.exists(BigModel.lockFile), "the second still holds it")
      b.close()
      assert(!Files.exists(BigModel.lockFile))
    }
  }

  test("held by a live process: refused, naming it; by one that is gone: taken over") {
    withDir { dir =>
      Files.writeString(BigModel.lockFile, "1 live-model\n")  // pid 1 lives
      val e = intercept[IllegalStateException](BigModel.acquire(dir, "mine"))
      assert(e.getMessage.contains("live-model"), e.getMessage)
      Files.writeString(BigModel.lockFile, "99999999 gone-model\n")
      val h = BigModel.acquire(dir, "mine")
      assert(BigModel.holder.exists(_.endsWith("mine")))
      h.close()
    }
  }

  test("a batch process does not take a big model beside an interactive one used lately; later it may") {
    withDir { dir =>
      BigModel.beat()
      val e = intercept[IllegalStateException](BigModel.acquire(dir, "bench"))
      assert(e.getMessage.contains("interactive gateway was used"), e.getMessage)
      Files.writeString(BigModel.beatFile, (System.currentTimeMillis() - 3600_000L).toString)  // an hour ago
      BigModel.acquire(dir, "bench").close()
    }
  }

  test("an interactive process asks a batch holder to leave and takes the lock; a live interactive holder is not touched") {
    withDir { dir =>
      val sleeper = new ProcessBuilder("/bin/sleep", "60").start()
      try
        Files.writeString(BigModel.lockFile, s"${sleeper.pid} batch bench-run\n")
        sys.props("mlx.scala.big.role") = "interactive"
        val h = BigModel.acquire(dir, "gateway")
        assert(!sleeper.isAlive, "the batch holder was asked to leave")
        assert(BigModel.holder.exists(_.contains("interactive gateway")), BigModel.holder.toString)
        h.close()
        // another interactive holder (a live process) is never preempted
        val other = new ProcessBuilder("/bin/sleep", "60").start()
        try
          Files.writeString(BigModel.lockFile, s"${other.pid} interactive other\n")
          intercept[IllegalStateException](BigModel.acquire(dir, "gateway2"))
          assert(other.isAlive)
        finally other.destroy()
      finally { sys.props.remove("mlx.scala.big.role"); sleeper.destroy() }
    }
  }

  test("the same model in another live process shares the lock; closing gives back only this process's line") {
    withDir { dir =>
      Files.writeString(BigModel.lockFile, "1 same-model\n")
      val h = BigModel.acquire(dir, "same-model")
      assertEquals(BigModel.lockFile.toFile.length > 0, true)
      assertEquals(Files.readAllLines(BigModel.lockFile).size, 2)
      h.close()
      assertEquals(Files.readString(BigModel.lockFile).trim, "1 same-model")

    }
  }

  test("room: short when under the need or the pressure critical; not told is not short") {
    assert(BigModel.short(10L, 1, 5L).isEmpty)
    assert(BigModel.short(4L, 1, 5L).exists(_.contains("needed")))
    assert(BigModel.short(10L, 4, 5L).exists(_.contains("critical")))
    assert(BigModel.short(-1L, -1, 5L).isEmpty)
  }

  test("a batch process with no room for a model, of any size, is refused saying why; with the check off it loads") {
    withDir { dir =>
      sys.props("okay.big.gb") = "1"                         // small: no lock
      sys.props("mlx.scala.batch.reserve.gb") = "1000000"     // a petabyte more: no machine has it
      try
        val e = intercept[IllegalStateException](BigModel.acquire(dir, "bench"))
        assert(e.getMessage.contains("no room for bench"), e.getMessage)
        sys.props("mlx.scala.room.check") = "off"
        BigModel.acquire(dir, "bench").close()
      finally { sys.props.remove("mlx.scala.batch.reserve.gb"); sys.props.remove("mlx.scala.room.check") }
    }
  }

  test("a table read by rows is not weights to hold; everything else is, and a header not read") {
    withDir { dir =>
      assertEquals(BigModel.readByRows(dir), 0L)            // m.safetensors is no safetensors: counted whole
      val head = """{"model.layers.2.ple.ple_embedding.ngram_embedding.shards.0.weight":
        {"dtype":"U8","shape":[700],"data_offsets":[0,700]},
        "model.layers.2.ple.key_proj.weight":{"dtype":"U8","shape":[300],"data_offsets":[700,1000]}}"""
        .getBytes("UTF-8")
      val b = java.nio.ByteBuffer.allocate(8 + head.length + 1000).order(java.nio.ByteOrder.LITTLE_ENDIAN)
      b.putLong(head.length).put(head)
      Files.write(dir.resolve("n.safetensors"), b.array)
      assertEquals(BigModel.readByRows(dir), if Rows.noCache then 700L else 0L)
    }
  }

  test("room less held is not below 0; not told stays not told") {
    assertEquals(BigModel.less(10L, 3L), 7L)
    assertEquals(BigModel.less(3L, 10L), 0L)
    assertEquals(BigModel.less(-1L, 10L), -1L)
  }

  test("the weights of another model a live interactive process holds are not room for a batch load while used") {
    withDir { dir =>
      sys.props("okay.big.gb") = "1"                          // the batch model small: no lock of its own
      val gw = Files.createTempDirectory("gw")
      val big = java.io.RandomAccessFile(gw.resolve("w.safetensors").toFile, "rw")
      big.setLength(1_000_000_000_000_000L); big.close()      // a petabyte, sparse
      Files.writeString(BigModel.lockFile, s"1 interactive $gw\n")  // pid 1 lives
      assertEquals(BigModel.heldByOthers(gw.toString), 0L, "its own model is shared, not held")
      assertEquals(BigModel.heldByOthers("other"), 1_000_000_000_000_000L)
      BigModel.beat()
      val e = intercept[IllegalStateException](BigModel.acquire(dir, "bench"))
      assert(e.getMessage.contains("not counted"), e.getMessage)
      Files.writeString(BigModel.beatFile, (System.currentTimeMillis() - 3600_000L).toString)  // idle an hour
      BigModel.acquire(dir, "bench").close()
      Files.delete(BigModel.lockFile)
    }
  }
