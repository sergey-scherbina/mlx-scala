package mlx.llm

import mlx.*
import mlx.Mlx.*

/** THE SPARSE ATTENTION AS ONE METAL KERNEL (Qwen4's QSA): a query attends only to the tokens of the blocks the
 * indexer selected (and the incomplete block before it), each simdgroup striding over an interleaved subset of them
 * with its own online softmax, the 32 simdgroups combined at the end. It replaces the dense n x len mask (and the
 * attention over every key) or the gathered keys of the sparse path: no mask is built and no key is copied.
 *
 * The source is mlx_vlm's `qsa_kernel.py` (MIT, Apple), built as mlx-scala builds a kernel, and G heads of one KV head
 * share a threadgroup: K and V are loaded once for all of them (the kernel was bound by those loads), and a token
 * below the running max skips the output's rescale. One threadgroup is one (batch, head group, query) row: 1024
 * threads, 32 simdgroups, each lane holding D_SIZE/32 elements of q, k, v. */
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
    thread U q[G * qk_per_thread];
    thread U o[G * v_per_thread];
    threadgroup U outputs[G * BN * BD];
    threadgroup U max_scores[G * BN];
    threadgroup U sum_exp_scores[G * BN];

    int key_length = int(k_size[0]);
    int key_room = int(k_size[1]);  // positions a head's keys lie apart: the buffer may have room past them
    int query_idx = int(row_idx % Q_LEN);
    int group_row = int(row_idx / Q_LEN);
    int groups = NUM_Q_HEADS / G;
    int batch_idx = group_row / groups;
    int q_head0 = (group_row - batch_idx * groups) * G;
    int kv_head_idx = q_head0 / GQA_FACTOR;
    int query_end = int(query_ends[batch_idx * Q_LEN + query_idx]);

    const device T* qptr =
        queries + ((batch_idx * NUM_Q_HEADS + q_head0) * Q_LEN + query_idx) * D_SIZE +
        int(simd_lid) * qk_per_thread;
    device T* optr =
        out + ((batch_idx * NUM_Q_HEADS + q_head0) * Q_LEN + query_idx) * D_SIZE +
        int(simd_gid) * v_per_thread;

    U s = U(scale[0]);
    for (int g = 0; g < G; ++g) {
        for (int i = 0; i < qk_per_thread; ++i) {
            q[g * qk_per_thread + i] = s * static_cast<U>(qptr[g * Q_LEN * D_SIZE + i]);
        }
        for (int i = 0; i < v_per_thread; ++i) {
            o[g * v_per_thread + i] = 0;
        }
    }

    int blocks_offset = (batch_idx * Q_LEN + query_idx) * TOPK_BLOCKS;
    U max_score[G];
    U sum_exp_score[G];
    for (int g = 0; g < G; ++g) {
        max_score[g] = -3.4028234663852886e38f;
        sum_exp_score[g] = 0;
    }

    // The selected blocks (sorted by position before launch): each SIMD group owns an
    // interleaved subset and the final reduction combines their online-softmax states.
    for (int selected_idx = int(simd_gid); selected_idx < SELECTED_LENGTH;
         selected_idx += BN) {
        int block_slot = selected_idx / BLOCK_SIZE;
        int block_offset = selected_idx - block_slot * BLOCK_SIZE;
        int block_idx = int(block_indices[blocks_offset + block_slot]);
        int key_pos = block_idx * BLOCK_SIZE + block_offset;
        bool valid = block_idx >= 0 && key_pos < key_length && key_pos < query_end;
        if (valid) {
            const device T* kptr =
                keys + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_room +
                         key_pos) * D_SIZE) +
                int(simd_lid) * qk_per_thread;
            const device T* vptr =
                values + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_room +
                           key_pos) * D_SIZE) +
                int(simd_lid) * v_per_thread;
            for (int g = 0; g < G; ++g) {
                U score = 0;
                for (int j = 0; j < qk_per_thread; ++j) {
                    score += q[g * qk_per_thread + j] * static_cast<U>(kptr[j]);
                }
                score = simd_sum(score);
                U e;
                if (score > max_score[g]) {
                    U factor = fast::exp(max_score[g] - score);
                    max_score[g] = score;
                    sum_exp_score[g] = sum_exp_score[g] * factor + 1;
                    e = 1;
                    for (int j = 0; j < v_per_thread; ++j) {
                        o[g * v_per_thread + j] *= factor;
                    }
                } else {
                    e = fast::exp(score - max_score[g]);
                    sum_exp_score[g] += e;
                }
                for (int j = 0; j < v_per_thread; ++j) {
                    o[g * v_per_thread + j] += e * static_cast<U>(vptr[j]);
                }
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
            keys + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_room +
                     tail_pos) * D_SIZE) +
            int(simd_lid) * qk_per_thread;
        const device T* vptr =
            values + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_room +
                       tail_pos) * D_SIZE) +
            int(simd_lid) * v_per_thread;
        for (int g = 0; g < G; ++g) {
            U score = 0;
            for (int j = 0; j < qk_per_thread; ++j) {
                score += q[g * qk_per_thread + j] * static_cast<U>(kptr[j]);
            }
            score = simd_sum(score);
            U e;
            if (score > max_score[g]) {
                U factor = fast::exp(max_score[g] - score);
                max_score[g] = score;
                sum_exp_score[g] = sum_exp_score[g] * factor + 1;
                e = 1;
                for (int j = 0; j < v_per_thread; ++j) {
                    o[g * v_per_thread + j] *= factor;
                }
            } else {
                e = fast::exp(score - max_score[g]);
                sum_exp_score[g] += e;
            }
            for (int j = 0; j < v_per_thread; ++j) {
                o[g * v_per_thread + j] += e * static_cast<U>(vptr[j]);
            }
        }
    }

    for (int g = 0; g < G; ++g) {
        if (simd_lid == 0) {
            max_scores[g * BN + simd_gid] = max_score[g];
            sum_exp_scores[g * BN + simd_gid] = sum_exp_score[g];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        U m = max_scores[g * BN + simd_lid];
        U new_max = simd_max(m);
        U factor = fast::exp(m - new_max);
        U total_sum = simd_sum(sum_exp_scores[g * BN + simd_lid] * factor);

        for (int i = 0; i < v_per_thread; ++i) {
            outputs[g * BN * BD + simd_lid * BD + simd_gid] = o[g * v_per_thread + i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            U r = simd_sum(outputs[g * BN * BD + simd_gid * BD + simd_lid] * factor);
            r = total_sum == 0 ? U(0) : (r / total_sum);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_lid == 0) {
                optr[g * Q_LEN * D_SIZE + i] = static_cast<T>(r);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  """

  private val kernel = Kernel("qwen4_qsa_sparse_attention",
    Seq("queries", "keys", "values", "block_indices", "query_ends", "scale", "k_size", "q_len"), Seq("out"),
    "    const int Q_LEN = int(q_len[0]);\n" +  // an input: as a constant each new length compiled anew
      source,
    "#include <metal_simdgroup>\nusing namespace metal;\n")

  /** THE ATTENTION of qs [1, heads, n, d] over keys and values [1, kvHeads, len, d]: each query only over the tokens
   * of the blocks in blocks [1, n, topk] (a block of `blockSize` tokens; -1 skips it) and the incomplete block before
   * its end ends [1, n] (exclusive, causal). What `sparseGather` computes, in one kernel; `headsPerGroup` heads of one
   * KV head share a threadgroup (a divisor of both heads and heads/kvHeads). `length`: the positions held, when keys
   * and values have room past them (`LongKv.buffers`) */
  def attention(qs: Arr, keys: Arr, values: Arr, blocks: Arr, ends: Arr, scale: Float, blockSize: Int,
      headsPerGroup: Int = 1, length: Int = -1)(using s: Scope): Arr =
    val heads = qs.dim(1); val n = qs.dim(2); val d = qs.dim(3)
    val kvHeads = keys.dim(1); val room = keys.dim(2)
    val len = if length < 0 then room else length
    val topk = blocks.dim(2)
    val g = headsPerGroup
    require(heads % g == 0 && (heads / kvHeads) % g == 0, s"$g heads a group of $heads heads and $kvHeads kv heads")
    val t = qs.dtype
    kernel(Seq(contiguous(qs), contiguous(keys), contiguous(values), contiguous(blocks), contiguous(ends),
        floats(Array(scale), 1), ints(Array(len, room), 2), ints(Array(n), 1)),
      Seq(Seq(1, heads, n, d)), Seq(t), (1024, (heads / g) * n, 1), (1024, 1, 1),
      Seq("T" -> t, "D_SIZE" -> d, "NUM_Q_HEADS" -> heads, "NUM_KV_HEADS" -> kvHeads,
        "GQA_FACTOR" -> (heads / kvHeads), "BLOCK_SIZE" -> blockSize, "TOPK_BLOCKS" -> topk,
        "SELECTED_LENGTH" -> (topk * blockSize), "G" -> g)).head
