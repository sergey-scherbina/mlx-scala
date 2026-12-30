# SPRINT — mlx-scala: Qwen4 sees (drawings, graphs), branch `vision`

Goal (2026-12-30, the owner: "сделай работу с графами и чертежами"): an image in a chat — a function's graph, a
geometry drawing, a table photographed — read by Qwen4's own vision tower, then answered by the model on :8090
(okay-mlx, OpenAI `image_url` parts). Nothing of it existed: mlx-scala read the language model alone.

Reference: mlx_vlm (LM Studio's python, as the Qwen4 port): `qwen4_exp/vision.py` = `qwen3_vl.VisionModel`,
`qwen3_5/language.py` `get_rope_index`, `rope_utils.py` (M-RoPE, interleaved), `qwen3_vl/processing_qwen3_vl.py`.
Scripts and dumps in ~/work/my/okay-desk-private/qwen4/ (outside git). NEVER a second Qwen4: the reference runs the
vision tower alone (its weights, 0.85 GB), the language side is checked by laws and inside the gateway.

Facts: tower = 27 blocks, hidden 1152, 16 heads, MLP 4304 gelu(tanh), LayerNorm with bias; patch 16, temporal 2
(an image is its frame twice), learned positions 48×48 (`pos_embed`, interpolated to the grid), 2D rotary; merger
2×2 → 2048; no deepstack; all BF16. Text side: M-RoPE interleaved, sections [11, 11, 10] over the 32 frequencies of
the 64 rotary dims (head 256 × 0.25); image tokens `<|vision_start|><|image_pad|>×N<|vision_end|>`, N = h·w/4 of the
patch grid; text after an image goes on from the image's largest position + 1 (a delta for every later token).

## Steps (each with its own check, then commit + push)
1. [x] Reference dump: a drawn graph PNG → the processor's pixel values and grid, the tower's output, the positions
       (t, h, w) of a prompt with it (`get_rope_index` without the model).
2. [x] Decoding is the application's (macOS `sips` → BMP, `Picture.bmp`): no C, the gateway's libokm untouched.
3. [x] Preprocessing: smart resize (multiples of 32, the processor's min/max pixels), normalize, patches in the
       processor's order; compared with the reference's pixel values.
4. [x] The tower (`Vision`): on the reference's own pixel values its output within bf16 noise of the reference's.
   Done 1-4 (2026-12-30, `visionCheck`): patches and embedding EXACT; after block 0 cosine 0.999985 (one bf16
   rounding), the features 0.9985-0.999 (27 blocks of it); a 640x480 picture 300 tokens in 0.3-1 s, the tower
   loaded in 10 s (0.85 GB).
5. [x] Qwen4 with images: the placeholders' embeddings replaced, M-RoPE positions for chunks with images (the fast
       rope with the delta elsewhere), the indexer's keys alike; a prompt without images exactly as before (law).
6. [ ] Chat + session: content parts with images → ids and features; the prefix cache keyed by the images too.
7. [ ] okay-mlx: `image_url` (data: URL or a local file) on /v1/chat/completions; the size of an image held.
8. [ ] Measured on drawings and graphs: right answers by a person's look, seconds an image.
# SPRINT — mlx-scala: Qwen4-35B-A3B

Goal: `Qwen4.load(dir)` runs mlx-community/Qwen4-35B-A3B-oQ4e-mtp on a 36 GiB Mac — n-gram table on SSD (20 GiB
resident) — logits equal to the reference. Then okay-mlx serves it.

Reference (2026-12-04, kept in ~/work/my/okay-desk-private/qwen4/, README there): mlx_vlm 0.7.3 `qwen4_exp`
(LM Studio's python), prompt "What is 17*23? ..." 37 tokens, greedy: top-8 logits at the last position in
`ref_logits_ple.json` (token 16: 24.125, 760: 20.625, 3: 17.5), answer `17 × 23 equals 391.`; 22.5 tok/s, 20.4 GiB.
Source to port: `.../site-packages/mlx_vlm/models/qwen4_exp/{language.py, qsa_kernel.py, ple_storage.py}`.
Model: ~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-oQ4e-mtp (35 GB). NOT `-4bit-text`: it has no
`block_inject_weight` (another layout, for mlx-lm PR #2140).

Facts found: 40 layers (3 linear : 1 full attention), 256 experts / 8 per token, head_dim 256; hyper-connections
(hc_count 4: a residual of 4 streams, `attn_/mlp_hyper_connection`, a mixer before layer 0); full-attention layers
have a QSA indexer (`indexer_*`: budget 2048, compress 4); PLE on the layers `ple_layer_ids`, its n-gram table
(`ngram_embedding.shards.N`, 128 shards, 4-bit group 32, 16 heads × ~10M rows, row width 128, 160003584 rows);
`ngram_embedding.weight_scale` is 1.0 (drop); mixed bits per tensor (config `quantization`); MTP head `mtp.*`.

## Steps (each: its own test against the reference, then commit + push)
1. [x] Config + weights (`Qwen4Load`: the trunk mapped, tables/vision/MTP unread; 20 GB resident): parse `qwen4_moe` config (text_config), per-tensor bits/group from `quantization`,
       load the resident shards (skip PLE shards); a loader test that names every tensor used.
2. [x] Tokenizer + chat (DONE: the 37 reference ids exactly; ChatTemplate learned `{% generation %}`, `sort`, comments with quotes): `tokenizer.json`/`chat_template.jinja` of the -4bit-text repo for oQ4e (same vocab? check
       ids: prompt = 37 tokens as in ref_logits.json); our `Tokenizer`/`ChatTemplate` give the same ids.
3. [x] Dump per-layer reference activations (python, mlx_vlm): embeddings, after layer 0 / 3 / 39, final logits,
       into the qwen4 dir — the points the port is compared at.
4. [x] Gated residual (hyper-connections): mixer + `attn_`/`mlp_` mix, inject, combine — compare after layer 0.
5. [x] Linear attention (Gated DeltaNet) with Qwen4's qk-norm/gates: reuse Qwen35's; compare after layers 0..2.
6. [x] MoE block (256 experts, shared expert + gate): reuse Qwen35's; compare after layer 0 (MLP part).
7. [x] QSA attention + indexer (DONE: causal to the 2048-token budget; past it the indexer's blocks, the top-512 and the tail as a MASK under `attentionMasked` — a dense masked sdpa, no Metal kernel yet) + indexer (full-attention layers 3, 7, ...): by ops first (mask from the indexer's selection),
       a Metal kernel only if too slow; compare after layer 3.
8. [x] PLE + n-gram embedding (DONE: NGram hashing on the host, rows read from the mapped shards; layers 1, 2 = 0.9 %, 1.3 %): row reader over safetensors byte ranges (as ple_storage.py), hashing
       (splitmix64, layer_multipliers, heads offsets), the short conv; compare after layer 2.
9. [~] Whole model (DONE for ≤ 2048 tokens: greedy "17 multiplied by 23 equals 391.", mlx_vlm's "17 × 23 equals 391." — a near tie flips at token 3; logits drift 24 % mean, top 2 equal, the layers 0..39 drift 0.7 % → 12 %): logits at the last prompt position vs `ref_logits_ple.json` (top-8 within bf16 tolerance),
       greedy answer `17 × 23 equals 391.`; decode with caches (KvCache for QSA, linear states) 
10. [x] okay-mlx (DONE on the JVM: `appJVM/run ask|serve` with MLX_MODEL=mlx-community/Qwen4-35B-A3B-oQ4e-mtp: "17 × 23 = 391." 31.6 tok/s, /v1/chat/completions: Scala code, a tool call parsed; the installed native binary NOT rebuilt). Qwen4 is a `Model` now: snapshot/restore, checkpoint/rewind, logitsAll, `Model.load` knows qwen4_moe; Generate.greedy gives mlx_vlm's "17 × 23 equals 391." — serving through okay-mlx next): `MlxBackend` picks Qwen4 by `model_type`; serve; Claude Code/opencode smoke test; measure tok/s.
11. [ ] MTP head (`mtp.*`, in the checkpoint), drafts; PrefixCache snapshots with the hyper-connection streams.

Resources: the 35 GB model + python reference must not run together with a big sbt run (36 GiB RAM); one JVM test at
a time; `sbt test` skips the Qwen4 suite when the model is not in the HF cache.

Rules: lines ≤ 120; no Python in the repo (the reference scripts live in okay-desk-private); commit + push each
step; log findings below.

## Log
- 2026-12-04: plan written; reference runs done (see above).
- 2026-12-04: step 3 done: ~/work/my/okay-desk-private/qwen4/layers.safetensors (dump.py): `embed` [1,37,2048], 
  `layer{0,1,2,3,4,7,20,39}` [1,37,8192] (4 streams × 2048, bf16→f32), `mixed` [1,37,2048], `logits_last` [1,248320].
  Forward: embed → tile ×4 → 40 × (ple? + attn_hc → branch → inject; mlp_hc → moe → inject) → mixer → lm_head
  (no final norm; the mixer's hc_norm is it). RMSNorm weights are centred: y·(1+w); hc_norm is grouped by 2048.
- 2026-12-04: step 2 done (Qwen4Suite "the chat"): our Tokenizer + ChatTemplate on the -4bit-text repo's tokenizer.json /
  chat_template.jinja give the reference's 37 ids. To SERVE oQ4e (it ships only tiktoken.model + Python): copy
  tokenizer.json, chat_template.jinja (+ vocab.json, merges.txt) from -4bit-text into its snapshot directory.
  Qwen4's template has a default system turn (ids start 248045 8678 198 ...), thinking off adds `<think></think>`.
- 2026-12-04: steps 4–6 done (`Qwen4`: Hyper, linearAttention, moe): embed exact, layer 0 mean |Δ|/mean |ref| = 0.69 %
  (bf16 noise) on the 37-token prompt. Run the suite with MLX_SCALA_ALIGN=in-place: the oQ4e shards sit unaligned and
  the default makes a 5 GB aligned COPY of each (26 GB!); in place rewrites the HF files once, no copy.
  Next: PLE (layer 1) → compare layers 1, 2; then the full attention + indexer (layer 3).
- 2026-12-04: step 8 done. The n-gram eos is text_config's `eos_token_id` (248044), NOT the root's list head (248046):
  with 248046 layer 1 was 2.75 % off, with 248044 0.9 %. Layers 0..2 vs mlx_vlm: 0.69 %, 0.90 %, 1.28 % mean relative.
  Left: the full attention + QSA indexer (layer 3, 7, ...), then the whole 40 layers + lm_head vs ref logits, decode
  states (PLE window + token history, linear states, KV + indexer cache), okay-mlx, MTP.
- 2026-12-04: the whole model runs (prefill + decode with linear/KV/PLE states) — Qwen4Suite "greedy". Open:
  (a) numeric drift vs mlx_vlm grows 0.7 % (layer 0) → 12 % (layer 39): find a systematic cause (softmax precise? the
  routers, q/k normalisation in bf16 as Qwen4's `_normalize_qk`, mean in float32) — per-op dumps of layer 0;
  (b) SPEED: 185 s for load + 37-token prefill + 13 decode steps — about 10 s a token, something pathological;
  (c) the sparse selection past 2048 tokens (indexer); (d) okay-mlx; (e) MTP.
- 2026-12-04: SPEED = MEMORY. With the okay-mlx gateway (LaunchAgent, 12.7 GB footprint: a model loaded) running beside,
  Qwen4 (20 GB) swapped: 9 s a step (mapped weights) / 140 s (read into memory). With the gateway stopped and the weights
  read into memory (NOT mapped: `Qwen4Load` default = SafeTensors.mappedByDefault): decode 27–30 ms a token = ~35 tok/s
  (mlx_vlm reference 22.5), 37-token prefill 8.4 s (cold: kernels, first touches — measure on long prompts).
  MoE is ~65 % of a step. The n-gram rows are read from the files by byte ranges (a mapped `take` read a whole 100 MB
  shard). RUN Qwen4 ONLY WITH THE GATEWAY STOPPED: `launchctl bootout gui/$(id -u)/io.github.okay-effects.okay-mlx`
  / `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/io.github.okay-effects.okay-mlx.plist`.
- 2026-12-04: the sparse selection works: ~/work/my/okay-desk-private/qwen4/dump_long.py → long_ref.json (12341 tokens,
  README+BACKLOG ×4). Ours: top-2 = reference's (25.375 / 24.125 vs 25.25 / 23.625), 11 of 12 answer tokens equal;
  prefill 194 tok/s (mlx_vlm: 195), decode 4.4 tok/s at 12k context (slow: the mask built on the host a layer a step —
  next: once a step, on the GPU, or gather the selected keys for n = 1). `okm_sdpa_mask` added to okm.c (+ both Okm
  bindings, `Mlx.attentionMasked`; rebuild: clang line of native-lib/build.sh). The indexer's stored arrays use
  `.moveTo(own)` + release (a stored array owned by a layer's scope was freed under us: SIGSEGV).
  A manifest of mlx_vlm's external PLE view holds byte offsets: rebuild it (prepare_external_ple_model) after the
  shards were realigned in place, else NaN.
- 2026-12-04: LONG-CONTEXT DECODE FIXED. n = 1 past the budget: the indexer's best blocks + the incomplete block's tokens
  are GATHERED from the KV cache (no mask), plain sdpa over ~2051 keys; all 12 answer tokens equal mlx_vlm's. The slowness was
  MLX's buffer cache (7 GB after a 12k prefill, beside 20 GB of weights → paged out): `Qwen4Load` sets cache limit 1 GB
  (MLX_SCALA_CACHE_GB). Now: prefill 380 tok/s (mlx_vlm 195), decode 34 tok/s at 12341 tokens of context.
  The numbers are noisy when the machine is shared (other sessions on the GPU/RAM): measure with the gateway stopped.
- 2026-12-04: Qwen4 implements `Model` (Qwen4State: KV + linear + PLE + indexer states; Snapshot with tensors/meta for
  PrefixStore; Place = a checkpoint, rewind is to the checkpoint itself (no per-step recording, `keep` refed)).
  Not done: hiddenStates/head/draft (MTP), stepMany batching (default row by row), LoRA.
- 2026-12-04: okay-mlx serves Qwen4 (JVM): mlx-scala 0.1.0 `publishLocal` (mlxJVM, llmJVM; same version), the oQ4e snapshot
  directory got tokenizer.json, chat_template.jinja, vocab.json, merges.txt from the -4bit-text repo (the oQ4e ships tiktoken
  + Python only). `ask`: 13 tokens at 31.6 tok/s; `serve 8091`: a chat completion, a tool call (get_weather) right.
  TO DEPLOY (not done: it replaces the running service's binary): `sbt mlxNative/publishLocal llmNative/publishLocal` here,
  then okay-mlx `appNative` link + install over ~/.okay-mlx/bin/okay-mlx; set MLX_MODEL / the desktop app's model to
  mlx-community/Qwen4-35B-A3B-oQ4e-mtp; stop other big models first (20 GB + a 36 GB machine).
- 2026-12-04: THE DRIFT IS NOT A BUG. Per-op probes on mlx_vlm's own inputs (dump_ops.py → layer0_ops.safetensors, `probe0`):
  the router's gates are exactly equal; attn hyper 0.03 %; the largest: linear 0.27 %, experts 0.8 %, shared expert 0.5 %.
  A plain 8-bit g128 `shared_expert.gate_proj` on the SAME input: ours is 0.15 % from the true value (float32 from the
  dequantized weights), mlx_vlm's (LM Studio's MLX 0.32.3) 0.32 % — ours is nearer. Two bf16 implementations diverge
  (12 % by layer 39), the answers agree. Feeding one token at a time does not help (its prefill is row-wise).
  Qwen4's own q/k L2 normalisation in the GDN (x·rsqrt(Σx²+1e-6) in bf16: `Mlx.rsqrt`, `okm_rsqrt`) cut linear 0.42 → 0.27 %
  and made Generate.greedy say mlx_vlm's "17 × 23 equals 391.". Whole Qwen4Suite: 13 tests green; 12k prompt: prefill 326 tok/s,
  decode 22 tok/s (shared machine). INSTALLED: ~/.okay-mlx/bin/okay-mlx = the native build with Qwen4 (the old one
  kept as okay-mlx.before-qwen4); a request naming mlx-community/Qwen4-35B-A3B-oQ4e-mtp switches to it (loads in ~20 s).
- 2026-12-04: END TO END with Claude Code (`ANTHROPIC_BASE_URL=http://localhost:8090 claude -p ... --model
  mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, /tmp scratch dir): `ls` + Read of a file answered right; Edit renamed a function and
  added a docstring in the file on disk. Standalone native `ask` at 9266 prompt tokens: prefill 408 tok/s, decode 37 tok/s;
  through the shared gateway 226 tok/s (other clients of the gateway at the same time). A 512-token prefill chunk at 8k
  context: 0.67 s (moe 202 ms, linear 144, attention 134, hypers ~120). Prefix cache: a repeated 9.3k prompt 1.3 s
  (cached 9274); a changed middle of one user message is recomputed (cache points are the message marks).
- 2026-12-04: OPENCHAMBER/opencode. The models list comes from the okay-mlx desktop app (it REWRITES the `okay-mlx` provider of
  ~/.config/opencode/opencode.jsonc from its supported-architecture list, so a hand edit is lost): okay-mlx desktop/ now lists
  qwen4_moe (Catalog, Installation, ModelCache) and caps the context it tells opencode at 262144 (Qwen4's window is 1M).
  Rebuilt (desktop/build.sh) and installed ~/Applications/okay-mlx.app (old: okay-mlx.app.before-qwen4); OpenChamber's service
  restarted (opencode reads its config only at start): `api/model` offers mlx-community/Qwen4-35B-A3B-oQ4e-mtp. The `okay-agent`
  provider (8092) has a hand-added Qwen4 entry (not synced). The -4bit-text repo was deleted (its layout has no
  block_inject_weight — Qwen4Load cannot open it); the tests use the oQ4e directory's tokenizer files.
- 2026-12-04: PREFILL AT DEPTH, measured (quiet machine): 12k 326–380 tok/s; 24k 741 tok/s; 64k 303 tok/s (a cold 80k prompt ~4.5 min,
  once: the prefix cache then holds it). Tried: attention over the UNION of the chunk's picked blocks (gathered keys, a small
  mask) instead of the whole context under a mask — masks identical on every chunk checked, but NOT faster (496 vs 741 tok/s at 24k,
  280 vs 303 at 64k: the per-layer host wait + the block scores' argpartition dominate, not the number of keys) — dropped.
  Where the time goes at depth is not yet known (candidates: `blockScores` over B = L/4 blocks, argpartition [n, B], the mask
  building, the unfused sdpa for head_dim 256). A fused sparse kernel (as mlx_vlm's qsa_kernel.py) is the real fix.
  The user's first OpenChamber session on Qwen4 was an 80k-token one switched from Qwen3.6: >4.5 min to the first token.
- 2026-12-04: a 512-token chunk at 40k depth: 1763 ms = 290 tok/s; attention 889 ms (idx mask 324, sdpa 510, idx scores 58), the
  rest 720 ms (moe 286, linear 169, mlpHyper 131, attnHyper 79). No single culprit; the mask's [n, len] float passes and the
  unfused sdpa (head_dim 256: MLX's fused kernel does not take it) grow with the context. Later: build the mask in fewer passes,
  or a Metal kernel. (A union of picked blocks was NOT faster, measured on a text repeated 5 times — maybe unfair to it.)
- 2026-12-04: A LIVE OPENCODE SESSION ON QWEN4 (new session, 54k tokens): turns 11–30 s with 90–98 % of the prompt cached, decode 30–34 tok/s;
  then ONE turn: 54919 tokens, 5628 cached, prefill 326 s (150 tok/s at that depth, while the machine swapped — my test JVMs ran beside).
  CAUSE of the cache miss: okay-mlx's PrefixCache budget is 1.5 GB (OKAY_MLX_PREFIX_GB, 4 GB without the disk store) and a Qwen4
  snapshot at 50k tokens is ~1.2 GB (KV of 10 full layers + the indexer's raw keys), one more per tool call → the snapshot the next
  turn needed was evicted. FIX applied: the service's plist has OKAY_MLX_PREFIX_GB=4 (backup plist.before-prefix-gb). Snapshot size
  grows with the context: ~24 KB a token (20 KB KV + 2.5 KB index + ...). If it still misses: share buffers between snapshots / cut the
  number of snapshots per turn (an anchor at every `<tool_call>`).
  An old gateway bug (not Qwen4): 294× `POST /mcp: ArrayIndexOutOfBoundsException` in serve.log (older than this work); not reproduced
  by any /mcp request tried; okay-llm Server now prints 8 stack frames (a5d2360), the binary with it installed (…before-stack = the
  one before): read serve.log when it happens next.
- 2026-12-14: THE SPARSE ATTENTION IS ONE METAL KERNEL (`Qsa.scala`: mlx_vlm's `qsa_kernel.py`, MIT, built with
  mlx-scala's `Kernel`): a threadgroup is one (head group, query) row, 32 simdgroups stride over the selected blocks
  with an online softmax each, combined at the end; the incomplete block comes from `query_ends`. `Qwen4.attention`
  uses it for a prefill past the budget (`Qwen4.qsaKernel`, ahead of the gather and the mask); selected blocks a query
  cannot see yet are sent -1. QsaSuite: equal to the dense masked attention over the same selection (Qwen4's shape,
  random tensors, tails, sentinels). The first version was bound by the K/V loads (~440 GB/s, the machine's
  bandwidth), and 8 query heads share one KV head: G heads a threadgroup load K/V once for all of them
  (`Qwen4.qsaHeads`, 2) and a token below the running max skips the output's rescale. Measured (no model, c = 512,
  the sdpa alone, stable over runs): n = 40k dense 36.6 ms; Qsa G=1 26.8, G=2 14.2, G=4 19.7 (registers), G=8 does
  not fit the threadgroup memory. And the n x len mask is gone with it (the other ~40 % of the attention time).
