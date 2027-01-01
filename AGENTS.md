# mlx-scala — notes for agents

Apple's MLX from Scala 3 on two platforms, one model code: the JVM through FFM (Java 22+), Scala Native (0.5).

- `native-lib/`: `build.sh` builds mlx-c (v0.8.0, MLX v0.32.4) as shared libraries into `native-lib/out` (not in
  git) and compiles `okm.c` — mlx-c FLATTENED: every argument a pointer, an int or a float, an array its handle
  (mlx_array's ctx), an op returning the result's handle (NULL on an error, `okm_error()` says which). No struct by
  value crosses the boundary, so FFM and Scala Native bind the same functions the same simple way.
- `mlx/` (crossProject Full): `Okm` per platform — jvm: FFM `MethodHandle`s, a handle passed as `long` (the same
  register as a pointer), int arrays through a buffer of the thread's; native: `@extern` with handles as `Long`,
  arrays on the stack. `shared/Mlx.scala`: `Arr`, `Scope`, the ops. Depends on nothing.
- `llm/`: JSON is okay-simple's value module, `okay-effects-json-value` (no dependency; `j("key")`, `.string`,
  `.list`, `Json.fromText`), the one JSON of mlx-scala, okay-llm and okay-mlx. `Tokenizer` (byte-level BPE; Qwen's
  pre-tokenizer regex written out by hand — its `(?!\S)` has no RE2 form; NFC when tokenizer.json says), `Nfc`
  (Unicode's data in the resource mlx/llm/nfc.txt, by `scripts/gen-nfc.py`; Native apps embed resources),
  `ChatTemplate` (a Jinja interpreter: transformers' jinja2 settings, trim_blocks and lstrip_blocks; checked against
  jinja2 in `resources/templates/cases.json` — regenerate with jinja2 when adding a template), `Chat` (tokenizer +
  template + stop tokens), `Qwen3`, `KvCache`, `Generate`. Depends on `mlx` alone.
- No effects here: the model as an effect, the gateway, the app are okay-llm and okay-mlx, repositories of their
  own. The one thing shared with them is the JSON value.

- `PrefixCache`: `Model.State.snapshot()` (handles of their own on the same arrays: `okm_retain`; MLX copies on
  the next update) at `Chat.marks` (the second and the last `<|im_start|>`); `Session(..., cache, marks)` restores the
  longest kept prefix of the prompt. Snapshots only at marks: a linear layer's state is not cut back. `PrefixStore`:
  the first mark's snapshot written as safetensors (tokens in the metadata; the index is the headers), 4 GB budget —
  NOT every turn's (a 60k conversation wrote 31 GB in one run).
  Pushed out by the budget a snapshot is written too (`spill`), one without KV blocks (Qwen4's) once in `spillGap`
  (4096) tokens of a conversation and at its end: all of them were 6 GB a turn.
  Also kept (memory only): the state after an answer (its stop token fed, fed now if a pass did not) and just after an
  anchor token (`Chat.anchors`: `<tool_call>`) — the next turn of an agent begins there.
- LIVE STATE SIZE (2026-12-16): `Model.State.bytes` (`Model.Bytes`: KV blocks, `kvShared` of them a snapshot holds
  too, and the rest — recurrent, PLE, indexer), on the MLX thread; `Session.stateBytes` keeps it as of the last prefill
  chunk and every 32nd token, readable on any thread (okay-mlx's /admin/status). A cache's blocks are alike: one
  array read, then integers.
- MTP (`Mtp`, `Session(drafts = k)`): Qwen3.5/3.6's own draft layer. mlx-community leaves `mtp.*` out; `mtpFetch`
  (JVM test main, `llm/.jvm`) reads them from the original checkpoint by byte ranges, quantizes them as the model
  (ALL norms +1, also `pre_fc_norm_*`: zero-centred), writes ~/.cache/mlx-scala/mtp/<models--org--name>/
  mtp.safetensors; `Qwen35.load` reads it when there. A round: drafts from the layer (argmax), one pass checks them
  (`hiddenStates` + `head`), the state rewound as for guesses. Greedy's tokens but for bf16 near ties. 35B-A3B k=2:
  93 → 121 tok/s (`draftBench`, alternated medians); `mtpProbe` (teacher-forced: 70%), `draftProbe` (costs).
- `Qwen4.ahead` (on; MLX_SCALA_AHEAD=0 off): what a decode step keeps (the indexer's raw keys and blocks, the PLE window)
  is started with `evalAsync`, not waited for. Through okay-mlx on an M4 Max, 2026-12-26, modes alternated: no hot copies
  51 -> 61 tok/s alone, 68 -> 93 for two at once, 85 -> 116 for three; with copies on 5-10 layers (their picks are read
  on the host, a wait each) +4 to +25%, noisy. The same tokens alone and on 6k-token prompts; two at once vary between
  runs in both modes (which round a session joins in: near ties).
- `LongKv` (Qwen4's KV cache, 2026-12-26): a history never written again and a tail of at most 1024 positions; a decode
  step copies the tail alone and picks its positions from both. `KvCache` joins all its blocks each step. `kvBench`, ten
  layers' worth a step, steps overlapping, beside another load, median (best): 13k tokens 7-9 (2.8) -> 1.5-2.0 (0.9) ms,
  50k 21-29 (6.3) -> 1.7 (1.1), 100k 55 (11.4) -> 1.5 (1.2). One array written in place: 13 ms at 100k — MLX copies it
  when a step on the GPU still holds it.
  Tried and left out: a kernel choosing the best blocks without argpartition's sort: 8 -> 1.5 ms a layer and 512-token
  chunk at 100k, about 1% of the chunk.
- GUESSES THAT PAY (2026-12-26, Qwen4 alone, 150 tokens through okay-mlx, builds alternated, tok/s before -> after): short
  56-64 -> 66-83, 3k tokens 41-45 -> 53-57, 14k 24-25 -> 48-52, 46k 20-21 -> 50-52, an answer copying its text 109-112 ->
  104-114. What did it: `Qwen4State.rewind` INTO a pass (`checkpoint` has the linear layers and PLEs record it), no second
  pass for a guess not taken (+20-40% by itself); a repeat of the text guessed only when it is like 8 tokens (3 while it is
  being copied, doubled after a miss: `Session.like*`) — by 2 or 3 nearly every place of a long text was, and was wrong;
  `LongKv`. The states after an exact rewind and after feeding again: the same tokens and positions, arrays within 3%
  (rounding), so near ties fall otherwise. `Session.draftsBack`: the drafts return to a session alone again.
- READING A LONG PROMPT (2026-12-26, Qwen4 through okay-mlx, fresh texts, the ways alternated): `Qsa` in place of the
  gather, 14.6k tokens 66 and 70 s -> 20 and 38 s; 46k 106 s (one run; 487 s on the build before, another hour). The
  gather copied 4.9 GB a layer and chunk (`chunkBench`), which put the mapped weights out of memory: they were read
  from the disk again, 17 GB in 10 s. Both computed in the model on the same inputs, 99 passes: 0.15% apart (rms), the
  worst row 0.4%, bfloat16's rounding; against float32 the kernel is the nearer one or equal (`exactBench`). So the
  other first token of the 12k prompt (Qwen4Suite) is the rounding carried through the layers, not a wrong attention.
- READING, WHAT IS LEFT (2026-12-27, 14.7k tokens, the weights in memory: the arithmetic now). A stage at a time with a
  wait after each, s of 30.8: moe 9.3, linear 5.2, attention 4.8 (its kernel 3.4), PLE 4.0 (3.3 of it 187k rows off the
  disk), the hyper-connections 5.9 and 1.5. Rows of the next chunk read ahead (`RowReader`): 23.6 -> 22.3 s, 3 pairs.
  The hyper-connections' norm and mix one kernel each (`HyperKernels`): 18.5-18.6 -> 17.7-18.2 s. Chunks of 1024 and
  2048 tokens (`Qwen4.chunk`): no faster, 2048 once put 15 GB of weights out. Rest 30 s before each run: a warm machine
  reads a third slower, and the difference drowns.
  THE EXPERTS (`moeBench`, `moeMapped`, a layer and 512 tokens): the three products 4.3 ms, 5 s of a 14.7k prompt's 18;
  with one expert for all rows, so nothing gathered, they would be 2.7. On weights mapped from the file as on a copy, on
  twelve layers in turn as on one. Tried and left out: the results put back and summed by one kernel, 0.6 -> 0.1 ms
  apart, 18.3 -> 18.1 s in the model (noise).
- `IndexState`'s raw keys lie as `LongKv`'s positions do, a history and a tail (12 MB a layer at 46k tokens were made
  anew each token): 46k context 51.7-53.3 -> 53.3-55.3 tok/s, three runs a build alternated, short answers 81 in both.
- MLX's peak of 35.3 GB is the LOADING: the files mapped whole (35.2 GB) with the n-gram tables, which stay on disk.
- Qwen4Suite loads the 35B past `BigModel`'s room guard (`Qwen4Load` directly): the gateway's model unloaded first, and
  nothing else big running.
- `Sampling` (greedy / temperature, top_k by argpartition, top_p by cumsum, categorical, seed); `Sampling.of(dir)`
  reads generation_config.json. Decode: `Session.next` builds and starts the next step BEFORE reading the current
  token (else no overlap: 13%); okm.c compiles mlx_lm's compiled functions (silu, swiglu, precise_swiglu,
  compute_g) with `mlx_compile` — same ops, same order, same numbers. Probes: decodeProbe (also exports a step's
  graph: okm_export_dot), prefillCurve, gdnAb.

Rules:
- A HANDLE HELD KEEPS ITS BUFFER: MLX frees an intermediate once the graph is done with it only if no handle holds
  it. Each layer runs in a `Scope` of its own, its output alone moved out (with a pass's intermediates held, a
  4096-token prompt peaked at 48.7 GB instead of 3.6).
- MLX reads safetensors on the CPU stream (`okm_load_open`); the weights are evaluated at load.
- Tests that need the model skip when mlx-community/Qwen3-4B-4bit is not in the HuggingFace cache
  (`rozum models pull mlx-community:Qwen3-4B-4bit`, or any HF download).

Build: `native-lib/build.sh` once; `sbt test` (JVM and Native); `sbt publishLocal` for okay-mlx. Scala Native has
no `java.time`, no `java.text.Normalizer`: write it, as `Nfc` and `ChatTemplate.strftime` do. Tests embed resources
on Native (`withEmbedResources`). Lines of code at most 120 characters.
- Embeddings (`Embedder`): Qwen3-Embedding (Qwen3's `hiddenStates`: the last token after the final norm, L2-normed;
  a query `Instruct: <task>\nQuery:<text>`) — equal to mlx_lm's on the same 4-bit model (EmbedderSuite). On the CPU:
  `Mlx.onCpu` (okm_use_cpu: a thread's ops on MLX's CPU stream) with the weights unpacked to float32 (`densify`:
  MLX's quantized products on the CPU take minutes) — 247 ms a 200-token text against 31 on the GPU, the GPU free.
  `EmbedTrain`: contrastive LoRA (InfoNCE, in-batch negatives); while training, Qwen3's attention by ops (the fused
  kernel has no gradient for short queries). Code search (`searchBench`, `embedTrainBench`, pairs from okay-forge's
  SearchPairs): held-out projects MRR 0.480 → 0.598, @1 34.1 → 47.3 in 2 minutes on 333 pairs.
- LoRA TRAINING OF A READER (2026-11-19, okay-desk specs/frames.md §5.12): train in tries, not one example a step —
  `lora.epochTree(examples, rnd, batch = 8)` (`Model.hiddenTree`: examples sharing a prompt's beginning run it once,
  each token attends to its ancestors, RoPE by depth). Batches of 8 at lr 2e-4: 1.8× faster an epoch AND the reader
  wrong 51 against 93 of 1004 never-trained questions, three seeds alike. `stepBatch` (padded, no sharing) is the
  plain batch. `stepChoices` (the listwise loss over a trie) ALONE collapsed a frame reader (it asked about 766 of
  1004: the options' scores flattened) — use it beside the generative loss, not instead. Laws: `LoraBatchSuite` (a
  batch's, a trie's and the choices' losses against single passes, within 1%).
- NO MATRIX OF SCORES (2026-12-29, FlashAttention's reason; `okm_sdpa`): for head dim 192 and 256 and more than 8 queries
  MLX (0.32.4, no NAX) goes by matmul and softmax and keeps heads x n x len scores a layer. Its tiled kernel is forced
  once they would pass MLX_SCALA_SCORES_MB (64; -1: never) — Qwen3.5/3.6's full attention, Qwen4's before the sparse
  selection, Gemma. `attentionBench` (16/4 heads, dim 256, bf16), peak over the inputs and time, before -> after: 512 queries
  at 8k tokens 155 -> 21 MB, 12.8 -> 15.9 ms; at 32k 571 -> 21 MB, 58 -> 48 ms; 2048 queries at 8k 621 -> 84 MB, 63 -> 50.
  Tiles of queries made here in Scala saved nothing: MLX is lazy, all the tiles' scores are alive in one evaluation.
  Training: a causal pass by the fused kernel (its backward keeps a number a row), a trie's by
  `Mlx.attentionCheckpointed` (an array mask: the scores computed again in the backward pass). FusedAttentionSuite.
  A LoRA step on Qwen3-0.6B, 512 tokens (`trainPeak`), peak over the model: one 2.6 -> 1.9 GB, a batch of 8 11.6 -> 6.9,
  a trie of 8 6.9 -> 2.7, each 14-21% faster. Whole models reading 16k tokens (`longPromptPeak`), the same answers and
  about the same time: Qwen3.5-4B by 2048 3.1 -> 2.3 GB, by 512 1.7 -> 1.5; 0.8B by 2048 2.3 -> 1.6, by 512 none.
- PORTS (2026-12-18/20): `Port.forced` — JUMP-FORWARD: tokens a port allows one way are taken without a pick and fed
  in one pass with the token read (`Session.jumped`; JumpSuite). A port's session joins the `Batch` rounds when other
  sessions decode (`Batch.crowded`): its pending token read and told to the port before its pick is masked
  (`readFirst`); an OWN pass instead of a row only when it pays — choices, or a forced run at least the round's width
  (an own pass delays every row about one pass, saves this session one a forced token). Alone: its own passes, as
  before. Measured (Qwen3-4B, 3 grammar + 3 plain at once, the machine shared): 12.3–14.2 s → 9.8–11.6 s a lot.
  GUESSES under a port (alone, ba0d8d5): a guess taken where the model's pick is it and the port allows it there
  (told to the port as taken); the pick after them its own when allowed, else that row's masked pick (PortGuessSuite:
  63 of 68 taken in 11 passes, the text of no guesses). The model's MTP drafts stay off under a port.
- CACHE LIMIT BY DEFAULT (2026-12-21): `Model.load` (any model) sets MLX's cache limit to MLX_SCALA_CACHE_GB (1 GB) unless
  the process set its own (`Mlx.setCacheLimit`, remembered; `Mlx.defaultCacheLimit`). MLX's own default is its memory limit:
  an okay-desk benchmark (SocketTransfer, thousands of prompts on Qwen3-0.6B/1.7B) held 23 GB of freed buffers beside the
  gateway's Qwen4 — the big-model lock never saw it (it counts weights, 8 GB, and these were small).
- ROOM BEFORE A BATCH LOAD (2026-12-22, `BigModel.acquire`): a batch-role process loads a model of ANY size only when
  `Mlx.memoryRoom` (free+speculative+file-backed pages) holds the weights + MLX_SCALA_BATCH_RESERVE_GB (4) and the
  pressure is not critical; else it waits (MLX_SCALA_BIG_WAIT_SECONDS) and is refused saying why.
  The n-gram tables read by rows past the page cache are not counted (`readByRows`): Qwen4-35B needs 26.4 GB, not 39.2.
  MLX_SCALA_ROOM_CHECK=off: no check; interactive processes are never checked. While the gateway was used lately
  (OKAY_BIG_INTERACTIVE_SECONDS) the weights of ANOTHER model an interactive process holds by the lock are not room
  (`heldByOthers`): on the 36 GB machine with Qwen4 (22 GB) up and used, a batch load is refused; idle, it may page it.
  The role: the prop mlx.scala.big.role before the env MLX_SCALA_BIG_ROLE (tests set the prop). `Qwen3.load` and
  `Qwen35.load` take the same guards as `Model.load` (benchmarks call them directly: one did, 9.7 GB beside Qwen4).
- KEPT WARM (2026-12-22): `Model.resident` (the weights but a mixture's mapped experts, plus the hot experts' buffers)
  and `Model.touch` (a sum each, 64 to an evaluation) read a model's own memory back; `PrefixCache.touch(n)` its
  newest snapshots, order kept. okay-mlx's idle gateway calls them (TouchSuite).

## symdex (2026-12-28)

- Who calls, implements or uses a symbol, and which tests to run after a change: ask symdex, not grep: it
  knows unqualified calls, overloads and dispatch. Text, comments, JSON, scripts: grep. MCP `symdex`, or
  `~/.symdex/current/symdex/bin/symdex` with `references query=Port callers=true`,
  `query 'goal=tests_for(@Port, T)'`.
- The index follows the last JVM compile of THIS checkout (a worktree needs its own):
  `sbt llmJVM/Test/compile mlxJVM/Test/compile`.
  The MCP entry is each machine's own: `claude mcp add -s local symdex -- <symdex> serve --root <checkout> --lean`.
- DECODE IN FEWER KERNELS (2027-01-01; a step was ~5000 small kernels, their building and encoding the CPU's time).
  Each a live flag (okay-mlx `POST /admin/qwen4`): `fusedLow` (the hyper-connection's down+inject one product, its rest
  one kernel, the branch back one), `fusedProj` (a linear layer's qkv/z/a/b, an attention's q/k/v/indexer, the shared
  expert's gate/up: one product each, weights side by side where quantized alike), `fusedDelta` (`DecodeKernels.prep`
  and `gated` around the delta rule, reading the joined output in place), `fusedMoeEnd` (`DecodeKernels.combine`).
  `decodeStep ab` (8 layers, 8 runs alternated), main-thread CPU a token: base 3.32, proj 4.14, delta 2.79, moe 2.90,
  all 2.56 ms; arrays 882 -> 656. Live, one gateway, 6 rounds of 200 tokens by turns, medians tok/s: base 77.5,
  proj 81.6, delta 81.3, moe 73.2, all 85.1 (+10%); 3 MTP drafts instead of 2: 63 (worse). Each mode the same text
  twice at temperature 0, but on vs off another text (bf16 near ties).
  Then (2027-01-01 evening): no `contiguous` of our own before a kernel (MLX makes inputs row-contiguous) and scalars
  made once: arrays a token 656 -> 513 on 8 layers. `fusedBackNorm` (the branch back and the next norm one kernel, bit
  for bit) and `fusedRoute` (a step's picks one kernel; other experts only at a tie of the rounded gates). The 8-layer
  bench gave the picks 81.6 -> 118 tok/s, but live, 5 rounds by turns in one gateway, medians: one answer 83.0 -> 84.2,
  four at once 129.4 -> 128.3 tok/s total: noise. A bench beside a busy GPU misleads; only the live A/B counts.
