package mlx.llm

import mlx.*
import mlx.Mlx.*

/** THE SPARSE ATTENTION AS ONE METAL KERNEL (Qwen4's QSA): a query attends only to the tokens of the blocks the
 * indexer selected (and the incomplete block before it), each simdgroup striding over an interleaved subset of them
 * with its own online softmax, the 32 simdgroups combined at the end. It replaces the dense n x len mask (and the
 * attention over every key) or the gathered keys of the sparse path: no mask is built and no key is copied.
 *
 * The source is mlx_vlm's `qsa_kernel.py` (MIT, Apple), built as mlx-scala builds a kernel. One threadgroup is one
 * (batch, head, query) row: 1024 threads, 32 simdgroups, each lane holding D_SIZE/32 elements of q, k, v. */
object Qsa:
  val source = """
    uint row_idx = threadgroup_position_in_grid.y;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;

    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int qk_per_thread = D_SIZE / BD;
    constexpr int v_per_thread = D_SIZE / BD;

    typedef float U;
    thread U q[qk_per_thread];
    thread U o[v_per_thread];
    threadgroup U outputs[BN * BD];
    threadgroup U max_scores[BN];
    threadgroup U sum_exp_scores[BN];

    int key_length = int(k_size[0]);
    int query_idx = int(row_idx % Q_LEN);
    int batch_head_idx = int(row_idx / Q_LEN);
    int batch_idx = batch_head_idx / NUM_Q_HEADS;
    int q_head_idx = batch_head_idx - batch_idx * NUM_Q_HEADS;
    int kv_head_idx = q_head_idx / GQA_FACTOR;
    int query_end = int(query_ends[batch_idx * Q_LEN + query_idx]);

    const device T* qptr =
        queries + ((batch_head_idx * Q_LEN + query_idx) * D_SIZE) +
        int(simd_lid) * qk_per_thread;
    device T* optr =
        out + ((batch_head_idx * Q_LEN + query_idx) * D_SIZE) +
        int(simd_gid) * v_per_thread;

    U s = U(scale[0]);
    for (int i = 0; i < qk_per_thread; ++i) {
        q[i] = s * static_cast<U>(qptr[i]);
    }
    for (int i = 0; i < v_per_thread; ++i) {
        o[i] = 0;
    }

    int blocks_offset = (batch_idx * Q_LEN + query_idx) * TOPK_BLOCKS;
    U max_score = -3.4028234663852886e38f;
    U sum_exp_score = 0;

    // The selected blocks (sorted by position before launch): each SIMD group owns an
    // interleaved subset and the final reduction combines their online-softmax states.
    for (int selected_idx = int(simd_gid); selected_idx < SELECTED_LENGTH;
         selected_idx += BN) {
        int block_slot = selected_idx / BLOCK_SIZE;
        int block_offset = selected_idx - block_slot * BLOCK_SIZE;
        int block_idx = int(block_indices[blocks_offset + block_slot]);
        int key_pos = block_idx * BLOCK_SIZE + block_offset;
        bool valid = block_idx >= 0 && key_pos < key_length && key_pos < query_end;

        U score = -3.4028234663852886e38f;
        if (valid) {
            const device T* kptr =
                keys + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                         key_pos) * D_SIZE) +
                int(simd_lid) * qk_per_thread;
            score = 0;
            for (int j = 0; j < qk_per_thread; ++j) {
                score += q[j] * static_cast<U>(kptr[j]);
            }
            score = simd_sum(score);
        }

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = valid ? fast::exp(score - new_max) : U(0);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        if (valid) {
            const device T* vptr =
                values + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                           key_pos) * D_SIZE) +
                int(simd_lid) * v_per_thread;
            for (int j = 0; j < v_per_thread; ++j) {
                o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j]);
            }
        } else {
            for (int j = 0; j < v_per_thread; ++j) {
                o[j] *= factor;
            }
        }
    }

    // The incomplete block immediately after the selected complete blocks: at most
    // BLOCK_SIZE - 1 tokens, strided over by the SIMD groups too.
    int tail_start = (query_end / BLOCK_SIZE) * BLOCK_SIZE;
    int tail_end = min(query_end, key_length);
    for (int tail_pos = tail_start + int(simd_gid); tail_pos < tail_end;
         tail_pos += BN) {
        const device T* kptr =
            keys + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                     tail_pos) * D_SIZE) +
            int(simd_lid) * qk_per_thread;
        U score = 0;
        for (int j = 0; j < qk_per_thread; ++j) {
            score += q[j] * static_cast<U>(kptr[j]);
        }
        score = simd_sum(score);

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        const device T* vptr =
            values + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                       tail_pos) * D_SIZE) +
            int(simd_lid) * v_per_thread;
        for (int j = 0; j < v_per_thread; ++j) {
            o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j]);
        }
    }

    if (simd_lid == 0) {
        max_scores[simd_gid] = max_score;
        sum_exp_scores[simd_gid] = sum_exp_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    max_score = max_scores[simd_lid];
    U new_max = simd_max(max_score);
    U factor = fast::exp(max_score - new_max);
    U total_sum = simd_sum(sum_exp_scores[simd_lid] * factor);

    for (int i = 0; i < v_per_thread; ++i) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
        o[i] = total_sum == 0 ? U(0) : (o[i] / total_sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0) {
        for (int i = 0; i < v_per_thread; ++i) {
            optr[i] = static_cast<T>(o[i]);
        }
    }
  """

  private val kernel = Kernel("qwen4_qsa_sparse_attention",
    Seq("queries", "keys", "values", "block_indices", "query_ends", "scale", "k_size"), Seq("out"), source,
    "#include <metal_simdgroup>\nusing namespace metal;\n")

  /** THE ATTENTION of qs [1, heads, n, d] over keys and values [1, kvHeads, len, d]: each query only over the tokens
   * of the blocks in blocks [1, n, topk] (a block of `blockSize` tokens; -1 skips it) and the incomplete block before
   * its end ends [1, n] (exclusive, causal). What `sparseGather` computes, in one kernel */
  def attention(qs: Arr, keys: Arr, values: Arr, blocks: Arr, ends: Arr, scale: Float, blockSize: Int)
      (using s: Scope): Arr =
    val heads = qs.dim(1); val n = qs.dim(2); val d = qs.dim(3)
    val kvHeads = keys.dim(1); val len = keys.dim(2)
    val topk = blocks.dim(2)
    val t = qs.dtype
    kernel(Seq(contiguous(qs), contiguous(keys), contiguous(values), contiguous(blocks), contiguous(ends),
        floats(Array(scale), 1), ints(Array(len), 1)),
      Seq(Seq(1, heads, n, d)), Seq(t), (1024, heads * n, 1), (1024, 1, 1),
      Seq("T" -> t, "D_SIZE" -> d, "Q_LEN" -> n, "NUM_Q_HEADS" -> heads, "NUM_KV_HEADS" -> kvHeads,
        "GQA_FACTOR" -> (heads / kvHeads), "BLOCK_SIZE" -> blockSize, "TOPK_BLOCKS" -> topk,
        "SELECTED_LENGTH" -> (topk * blockSize))).head
