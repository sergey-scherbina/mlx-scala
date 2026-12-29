package mlx

import scala.scalanative.unsafe.*

/** libokm's functions as C declares them; a handle (a C pointer) declared a 64-bit integer: the same register in
 * the C ABI */
@extern @link("okm")
private object C:
  def okm_init(): CInt = extern
  def okm_error(): CString = extern
  def okm_free(a: Long): Unit = extern
  def okm_use_cpu(yes: CInt): Unit = extern
  def okm_retain(a: Long): Long = extern
  def okm_ndim(a: Long): CInt = extern
  def okm_dim(a: Long, i: CInt): CInt = extern
  def okm_dtype(a: Long): CInt = extern
  def okm_eval(a: Long): CInt = extern
  def okm_async_eval(a: Long): CInt = extern
  def okm_eval_all(as: Ptr[Long], n: CInt): CInt = extern
  def okm_item_i32(a: Long): CInt = extern
  def okm_to_i32(a: Long, out: Ptr[CInt], n: CInt): CInt = extern
  def okm_copy_i32(a: Long, out: Ptr[CInt], n: CInt): CInt = extern
  def okm_item_f32(a: Long): CFloat = extern
  def okm_from_i32(data: Ptr[CInt], shape: Ptr[CInt], ndim: CInt): Long = extern
  def okm_from_f32(data: Ptr[CFloat], shape: Ptr[CInt], ndim: CInt): Long = extern
  def okm_value_and_grad(fn: CFuncPtr5[Long, Ptr[Long], CInt, Ptr[Long], CInt, CInt], id: Long, ins: Ptr[Long],
      nin: CInt, argnums: Ptr[CInt], nargs: CInt, value: Ptr[Long], grads: Ptr[Long]): CInt = extern
  def okm_to_f32(a: Long, out: Ptr[CFloat], n: CInt): CInt = extern
  def okm_scalar_f32(v: CFloat): Long = extern
  def okm_add(a: Long, b: Long): Long = extern
  def okm_multiply(a: Long, b: Long): Long = extern
  def okm_matmul(a: Long, b: Long): Long = extern
  def okm_sigmoid(a: Long): Long = extern
  def okm_astype(a: Long, dtype: CInt): Long = extern
  def okm_reshape(a: Long, shape: Ptr[CInt], n: CInt): Long = extern
  def okm_transpose(a: Long, axes: Ptr[CInt], n: CInt): Long = extern
  def okm_argmax(a: Long, axis: CInt): Long = extern
  def okm_softmax(a: Long, axis: CInt): Long = extern
  def okm_take(a: Long, idx: Long, axis: CInt): Long = extern
  def okm_slice(a: Long, start: Ptr[CInt], stop: Ptr[CInt], n: CInt): Long = extern
  def okm_slice_update(src: Long, upd: Long, start: Ptr[CInt], stop: Ptr[CInt], n: CInt): Long = extern
  def okm_concatenate(as: Ptr[Long], n: CInt, axis: CInt): Long = extern
  def okm_zeros(shape: Ptr[CInt], n: CInt, dtype: CInt): Long = extern
  def okm_quantized_matmul(x: Long, w: Long, s: Long, b: Long, transpose: CInt, gs: CInt, bits: CInt): Long =
    extern
  def okm_dequantize(w: Long, s: Long, b: Long, gs: CInt, bits: CInt): Long = extern
  def okm_quantize(w: Long, gs: CInt, bits: CInt, outs: Ptr[Long]): CInt = extern
  def okm_subtract(a: Long, b: Long): Long = extern
  def okm_silu(a: Long): Long = extern
  def okm_cumsum(a: Long, axis: CInt): Long = extern
  def okm_greater(a: Long, b: Long): Long = extern
  def okm_where(c: Long, a: Long, b: Long): Long = extern
  def okm_categorical(logits: Long, axis: CInt): Long = extern
  def okm_random_seed(seed: Long): CInt = extern
  def okm_swiglu(gate: Long, x: Long): Long = extern
  def okm_precise_swiglu(h: Long, gate: Long, x: Long): Long = extern
  def okm_compute_g(aLog: Long, a: Long, dtBias: Long): Long = extern
  def okm_divide(a: Long, b: Long): Long = extern
  def okm_floor_divide(a: Long, b: Long): Long = extern
  def okm_exp(a: Long): Long = extern
  def okm_negative(a: Long): Long = extern
  def okm_log(a: Long): Long = extern
  def okm_sqrt(a: Long): Long = extern
  def okm_rsqrt(a: Long): Long = extern
  def okm_logsumexp(a: Long, axis: CInt, keepdims: CInt): Long = extern
  def okm_logaddexp(a: Long, b: Long): Long = extern
  def okm_contiguous(a: Long): Long = extern
  def okm_sum(a: Long, axis: CInt, keepdims: CInt): Long = extern
  def okm_max(a: Long, axis: CInt, keepdims: CInt): Long = extern
  def okm_maximum(a: Long, b: Long): Long = extern
  def okm_expand_dims(a: Long, axis: CInt): Long = extern
  def okm_squeeze(a: Long, axis: CInt): Long = extern
  def okm_argpartition(a: Long, kth: CInt, axis: CInt): Long = extern
  def okm_argsort(a: Long, axis: CInt): Long = extern
  def okm_take_along(a: Long, idx: Long, axis: CInt): Long = extern
  def okm_conv1d(x: Long, w: Long, stride: CInt, padding: CInt, dilation: CInt, groups: CInt): Long = extern
  def okm_conv2d(x: Long, w: Long, stride: CInt, padding: CInt): Long = extern
  def okm_scalar_i32(v: CInt): Long = extern
  def okm_gather_qmm(x: Long, w: Long, s: Long, b: Long, rhs: Long, transpose: CInt, gs: CInt, bits: CInt,
      sorted: CInt): Long = extern
  def okm_kernel_new(name: CString, inputs: Ptr[CString], nIn: CInt, outputs: Ptr[CString], nOut: CInt,
      source: CString, header: CString): Long = extern
  def okm_kernel_apply(kernel: Long, inputs: Ptr[Long], nIn: CInt, shapes: Ptr[CInt], ndims: Ptr[CInt],
      dtypes: Ptr[CInt], nOut: CInt, grid: Ptr[CInt], group: Ptr[CInt], tNames: Ptr[CString], tKinds: Ptr[CInt],
      tValues: Ptr[CInt], nT: CInt, outs: Ptr[Long]): CInt = extern
  def okm_rms_norm(x: Long, w: Long, eps: CFloat): Long = extern
  def okm_rope(x: Long, dims: CInt, traditional: CInt, base: CFloat, scale: CFloat, offset: CInt): Long = extern
  def okm_rope_dynamic(x: Long, dims: CInt, traditional: CInt, base: CFloat, scale: CFloat, offset: Long): Long = extern
  def okm_sdpa(q: Long, k: Long, v: Long, scale: CFloat, causal: CInt): Long = extern
  def okm_sdpa_mask(q: Long, k: Long, v: Long, scale: CFloat, mask: Long): Long = extern
  def okm_sdpa_checkpointed(q: Long, k: Long, v: Long, scale: CFloat, mask: Long): Long = extern
  def okm_load_open(path: CString): Long = extern
  def okm_buffer(shape: Ptr[CInt], ndim: CInt, dtype: CInt): Long = extern
  def okm_memory_pressure(): CInt = extern
  def okm_memory_free_percent(): CInt = extern
  def okm_memory_room(): Long = extern
  def okm_memory_unused(): Long = extern
  def okm_resident(path: CString): Long = extern
  def okm_open_fd(path: CString): CInt = extern
  def okm_close_fd(fd: CInt): CInt = extern
  def okm_read_into(fd: CInt, dst: Long, dstOffset: Long, fileOffset: Long, n: Long): CInt = extern
  def okm_open_fd_nocache(path: CString): CInt = extern
  def okm_pread(fd: CInt, dst: Ptr[Byte], n: Long, fileOffset: Long): CInt = extern
  def okm_map_tensor(path: CString, offset: Long, nbytes: Long, dtype: CInt, shape: Ptr[CInt], ndim: CInt,
      advise: CInt): Long = extern
  def okm_load_next(file: Long, key: Ptr[CString], value: Ptr[Long]): CInt = extern
  def okm_load_close(file: Long): Unit = extern
  def okm_save_safetensors(path: CString, names: Ptr[CString], arrays: Ptr[Long], n: CInt, keys: Ptr[CString],
      values: Ptr[CString], m: CInt): CInt = extern
  def okm_active_memory(): Long = extern
  def okm_clear_cache(): CInt = extern
  def okm_cache_memory(): Long = extern
  def okm_set_cache_limit(limit: Long): Long = extern
  def okm_export_dot(a: Long, path: CString): CInt = extern
  def okm_peak_memory(): Long = extern
  def okm_set_wired_limit(limit: Long): Long = extern
  def okm_wired_limit(): Long = extern

/** THE FLAT LAYER on Scala Native: the same functions as the JVM's `Okm`, called directly; int arrays copied to the
 * stack of the call */
private[mlx] object Okm:
  private inline def withInts[A](xs: Array[Int])(inline f: Ptr[CInt] => A): A =
    val p = stackalloc[CInt](xs.length.max(1))
    var i = 0
    while i < xs.length do
      p(i) = xs(i); i += 1
    f(p)

  def init(): Int = C.okm_init()
  def error(): String = fromCString(C.okm_error())
  def free(a: Long): Unit = C.okm_free(a)
  def useCpu(yes: Boolean): Unit = C.okm_use_cpu(if yes then 1 else 0)
  def retain(a: Long): Long = C.okm_retain(a)
  def ndim(a: Long): Int = C.okm_ndim(a)
  def dim(a: Long, i: Int): Int = C.okm_dim(a, i)
  def dtype(a: Long): Int = C.okm_dtype(a)
  def eval(a: Long): Int = C.okm_eval(a)
  def asyncEval(a: Long): Int = C.okm_async_eval(a)
  def evalAll(as: Array[Long]): Int = C.okm_eval_all(as.at(0), as.length)
  def itemI32(a: Long): Int = C.okm_item_i32(a)
  def toI32(a: Long, n: Int): Array[Int] = i32(a, n, copy = false)
  def copyI32(a: Long, n: Int): Array[Int] = i32(a, n, copy = true)
  private def i32(a: Long, n: Int, copy: Boolean): Array[Int] = Zone.acquire { implicit z =>
    val out = alloc[CInt](math.max(n, 1))
    val got = if copy then C.okm_copy_i32(a, out, n) else C.okm_to_i32(a, out, n)
    if got < 0 then null else Array.tabulate(math.min(got, n))(i => out(i))
  }
  def itemF32(a: Long): Float = C.okm_item_f32(a)
  def fromI32(data: Array[Int], shape: Array[Int]): Long =
    withInts(shape)(s => C.okm_from_i32(data.at(0), s, shape.length))
  def fromF32(data: Array[Float], shape: Array[Int]): Long =
    withInts(shape)(s => C.okm_from_f32(data.at(0), s, shape.length))
  def toF32(a: Long, n: Int): Array[Float] = Zone.acquire { implicit z =>
    val out = alloc[CFloat](math.max(n, 1))
    val got = C.okm_to_f32(a, out, n)
    if got < 0 then null else Array.tabulate(math.min(got, n))(i => out(i))
  }
  /** the C callback: the function registered under `id` (Grad); -1 if it throws */
  private val callback = CFuncPtr5.fromScalaFunction[Long, Ptr[Long], CInt, Ptr[Long], CInt, CInt] {
    (id: Long, ins: Ptr[Long], nin: CInt, outs: Ptr[Long], maxout: CInt) =>
      try
        val out = Grad.call(id, Array.tabulate(nin)(k => ins(k)))
        if out.length > maxout then -1
        else
          for k <- out.indices do outs(k) = out(k)
          out.length
      catch case e: Throwable =>
        System.err.println(s"mlx autograd: the function threw $e")
        -1
  }
  def valueAndGrad(id: Long, ins: Array[Long], argnums: Array[Int]): (Long, Array[Long]) | Null = Zone.acquire {
    implicit z =>
      val i = alloc[Long](math.max(1, ins.length))
      for k <- ins.indices do i(k) = ins(k)
      val a = alloc[CInt](math.max(1, argnums.length))
      for k <- argnums.indices do a(k) = argnums(k)
      val v = alloc[Long](1)
      val g = alloc[Long](math.max(1, argnums.length))
      val rc = C.okm_value_and_grad(callback, id, i, ins.length, a, argnums.length, v, g)
      if rc != 0 then null else (v(0), Array.tabulate(argnums.length)(k => g(k)))
  }
  def scalarF32(v: Float): Long = C.okm_scalar_f32(v)
  def add(a: Long, b: Long): Long = C.okm_add(a, b)
  def multiply(a: Long, b: Long): Long = C.okm_multiply(a, b)
  def matmul(a: Long, b: Long): Long = C.okm_matmul(a, b)
  def sigmoid(a: Long): Long = C.okm_sigmoid(a)
  def astype(a: Long, dtype: Int): Long = C.okm_astype(a, dtype)
  def reshape(a: Long, shape: Array[Int]): Long = withInts(shape)(s => C.okm_reshape(a, s, shape.length))
  def transpose(a: Long, axes: Array[Int]): Long = withInts(axes)(s => C.okm_transpose(a, s, axes.length))
  def argmax(a: Long, axis: Int): Long = C.okm_argmax(a, axis)
  def softmax(a: Long, axis: Int): Long = C.okm_softmax(a, axis)
  def take(a: Long, idx: Long, axis: Int): Long = C.okm_take(a, idx, axis)
  def slice(a: Long, start: Array[Int], stop: Array[Int]): Long =
    withInts(start)(s => withInts(stop)(e => C.okm_slice(a, s, e, start.length)))
  def sliceUpdate(src: Long, upd: Long, start: Array[Int], stop: Array[Int]): Long =
    withInts(start)(s => withInts(stop)(e => C.okm_slice_update(src, upd, s, e, start.length)))
  def concatenate(as: Array[Long], axis: Int): Long =
    val p = stackalloc[Long](as.length.max(1))
    var i = 0
    while i < as.length do
      p(i) = as(i); i += 1
    C.okm_concatenate(p, as.length, axis)
  def zeros(shape: Array[Int], dtype: Int): Long = withInts(shape)(s => C.okm_zeros(s, shape.length, dtype))
  def quantizedMatmul(x: Long, w: Long, scales: Long, biases: Long, transpose: Boolean, groupSize: Int, bits: Int)
      : Long = C.okm_quantized_matmul(x, w, scales, biases, if transpose then 1 else 0, groupSize, bits)
  def dequantize(w: Long, scales: Long, biases: Long, groupSize: Int, bits: Int): Long =
    C.okm_dequantize(w, scales, biases, groupSize, bits)
  def quantize(w: Long, groupSize: Int, bits: Int): Array[Long] = Zone.acquire { implicit z =>
    val outs = alloc[Long](3)
    if C.okm_quantize(w, groupSize, bits, outs) != 0 then Array.empty else Array.tabulate(3)(i => outs(i))
  }
  def rmsNorm(x: Long, w: Long, eps: Float): Long = C.okm_rms_norm(x, w, eps)
  def rope(x: Long, dims: Int, traditional: Boolean, base: Float, scale: Float, offset: Int): Long =
    C.okm_rope(x, dims, if traditional then 1 else 0, base, scale, offset)
  def ropeDynamic(x: Long, dims: Int, traditional: Boolean, base: Float, scale: Float, offsets: Long): Long =
    C.okm_rope_dynamic(x, dims, if traditional then 1 else 0, base, scale, offsets)
  def sdpa(q: Long, k: Long, v: Long, scale: Float, causal: Boolean): Long =
    C.okm_sdpa(q, k, v, scale, if causal then 1 else 0)
  def sdpaMask(q: Long, k: Long, v: Long, scale: Float, mask: Long): Long = C.okm_sdpa_mask(q, k, v, scale, mask)
  def sdpaCheckpointed(q: Long, k: Long, v: Long, scale: Float, mask: Long): Long =
    C.okm_sdpa_checkpointed(q, k, v, scale, mask)

  def subtract(a: Long, b: Long): Long = C.okm_subtract(a, b)
  def silu(a: Long): Long = C.okm_silu(a)
  def cumsum(a: Long, axis: Int): Long = C.okm_cumsum(a, axis)
  def greater(a: Long, b: Long): Long = C.okm_greater(a, b)
  def where(c: Long, a: Long, b: Long): Long = C.okm_where(c, a, b)
  def categorical(logits: Long, axis: Int): Long = C.okm_categorical(logits, axis)
  def randomSeed(seed: Long): Int = C.okm_random_seed(seed)
  def swiglu(gate: Long, x: Long): Long = C.okm_swiglu(gate, x)
  def preciseSwiglu(h: Long, gate: Long, x: Long): Long = C.okm_precise_swiglu(h, gate, x)
  def computeG(aLog: Long, a: Long, dtBias: Long): Long = C.okm_compute_g(aLog, a, dtBias)
  def divide(a: Long, b: Long): Long = C.okm_divide(a, b)
  def floorDivide(a: Long, b: Long): Long = C.okm_floor_divide(a, b)
  def exp(a: Long): Long = C.okm_exp(a)
  def negative(a: Long): Long = C.okm_negative(a)
  def log(a: Long): Long = C.okm_log(a)
  def sqrt(a: Long): Long = C.okm_sqrt(a)
  def rsqrt(a: Long): Long = C.okm_rsqrt(a)
  def logsumexp(a: Long, axis: Int, keepdims: Boolean): Long = C.okm_logsumexp(a, axis, if keepdims then 1 else 0)
  def logaddexp(a: Long, b: Long): Long = C.okm_logaddexp(a, b)
  def contiguous(a: Long): Long = C.okm_contiguous(a)
  def sum(a: Long, axis: Int, keepdims: Boolean): Long = C.okm_sum(a, axis, if keepdims then 1 else 0)
  def max(a: Long, axis: Int, keepdims: Boolean): Long = C.okm_max(a, axis, if keepdims then 1 else 0)
  def maximum(a: Long, b: Long): Long = C.okm_maximum(a, b)
  def expandDims(a: Long, axis: Int): Long = C.okm_expand_dims(a, axis)
  def squeeze(a: Long, axis: Int): Long = C.okm_squeeze(a, axis)
  def argpartition(a: Long, kth: Int, axis: Int): Long = C.okm_argpartition(a, kth, axis)
  def argsort(a: Long, axis: Int): Long = C.okm_argsort(a, axis)
  def takeAlong(a: Long, idx: Long, axis: Int): Long = C.okm_take_along(a, idx, axis)
  def conv1d(x: Long, w: Long, stride: Int, padding: Int, dilation: Int, groups: Int): Long =
    C.okm_conv1d(x, w, stride, padding, dilation, groups)
  def conv2d(x: Long, w: Long, stride: Int, padding: Int): Long = C.okm_conv2d(x, w, stride, padding)
  def scalarI32(v: Int): Long = C.okm_scalar_i32(v)
  def gatherQmm(x: Long, w: Long, scales: Long, biases: Long, rhs: Long, transpose: Boolean, groupSize: Int,
      bits: Int, sorted: Boolean): Long =
    C.okm_gather_qmm(x, w, scales, biases, rhs, if transpose then 1 else 0, groupSize, bits, if sorted then 1 else 0)

  private def strings(xs: Array[String])(using Zone): Ptr[CString] =
    val p = alloc[CString](xs.length.max(1))
    for (x, i) <- xs.zipWithIndex do p(i) = toCString(x)
    p
  private def cints(xs: Array[Int])(using Zone): Ptr[CInt] =
    val p = alloc[CInt](xs.length.max(1))
    for (x, i) <- xs.zipWithIndex do p(i) = x
    p
  def kernelNew(name: String, inputs: Array[String], outputs: Array[String], source: String, header: String): Long =
    Zone.acquire { implicit z =>
      C.okm_kernel_new(toCString(name), strings(inputs), inputs.length, strings(outputs), outputs.length,
        toCString(source), toCString(header))
    }
  def kernelApply(kernel: Long, inputs: Array[Long], shapes: Array[Int], ndims: Array[Int], dtypes: Array[Int],
      grid: Array[Int], group: Array[Int], tNames: Array[String], tKinds: Array[Int], tValues: Array[Int])
      : Array[Long] =
    Zone.acquire { implicit z =>
      val in = alloc[Long](inputs.length.max(1))
      for (x, i) <- inputs.zipWithIndex do in(i) = x
      val outs = alloc[Long](ndims.length.max(1))
      val e = C.okm_kernel_apply(kernel, in, inputs.length, cints(shapes), cints(ndims), cints(dtypes), ndims.length,
        cints(grid), cints(group), strings(tNames), cints(tKinds), cints(tValues), tNames.length, outs)
      if e != 0 then Array.empty else Array.tabulate(ndims.length)(i => outs(i))
    }

  def loadOpen(path: String): Long = Zone.acquire(implicit z => C.okm_load_open(toCString(path)))
  def memoryPressure(): Int = C.okm_memory_pressure()
  def memoryFreePercent(): Int = C.okm_memory_free_percent()
  def memoryRoom(): Long = C.okm_memory_room()
  def memoryUnused(): Long = C.okm_memory_unused()
  def resident(path: String): Long = Zone.acquire(implicit z => C.okm_resident(toCString(path)))
  def buffer(shape: Array[Int], dtype: Int): Long =
    Zone.acquire(implicit z => C.okm_buffer(cints(shape), shape.length, dtype))
  def openFd(path: String): Int = Zone.acquire(implicit z => C.okm_open_fd(toCString(path)))
  def closeFd(fd: Int): Int = C.okm_close_fd(fd)
  def openFdNoCache(path: String): Int = Zone.acquire(implicit z => C.okm_open_fd_nocache(toCString(path)))
  def pread(fd: Int, dst: Array[Byte], fileOffset: Long): Int =
    if dst.isEmpty then 0 else C.okm_pread(fd, dst.at(0), dst.length.toLong, fileOffset)
  def readInto(fd: Int, dst: Long, dstOffset: Long, fileOffset: Long, n: Long): Int =
    C.okm_read_into(fd, dst, dstOffset, fileOffset, n)
  def mapTensor(path: String, offset: Long, nbytes: Long, dtype: Int, shape: Array[Int], advise: Boolean): Long =
    Zone.acquire(implicit z => C.okm_map_tensor(toCString(path), offset, nbytes, dtype, cints(shape), shape.length,
      if advise then 1 else 0))
  def loadNext(file: Long): (String, Long) | Null =
    val key = stackalloc[CString]()
    val value = stackalloc[Long]()
    if C.okm_load_next(file, key, value) == 0 then null else (fromCString(!key), !value)
  def loadClose(file: Long): Unit = C.okm_load_close(file)
  def saveSafetensors(path: String, names: Array[String], arrays: Array[Long], keys: Array[String],
      values: Array[String]): Int =
    Zone.acquire { implicit z =>
      val as = alloc[Long](arrays.length.max(1))
      for (x, i) <- arrays.zipWithIndex do as(i) = x
      C.okm_save_safetensors(toCString(path), strings(names), as, names.length, strings(keys), strings(values),
        keys.length)
    }
  def activeMemory(): Long = C.okm_active_memory()
  def clearCache(): Int = C.okm_clear_cache()
  def cacheMemory(): Long = C.okm_cache_memory()
  def setCacheLimit(limit: Long): Long = C.okm_set_cache_limit(limit)
  def exportDot(a: Long, path: String): Int = Zone.acquire(implicit z => C.okm_export_dot(a, toCString(path)))
  def peakMemory(): Long = C.okm_peak_memory()
  def setWiredLimit(limit: Long): Long = C.okm_set_wired_limit(limit)
  def wiredLimit(): Long = C.okm_wired_limit()
