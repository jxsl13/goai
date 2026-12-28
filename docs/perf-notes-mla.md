# DeepSeek latent attention on the M2 Pro

## Long-prefix prefill on M2 Pro (#2320)

DeepSeek-V2-Lite's compact latent attention uses the same 512 value features
and 64 rotary features across 16 heads. At 49,152 keys, the 16 MiB score
buffer accommodates five query tokens per pair of matrix products. A
32-token append took 237–246 ms in one attention layer. Splitting only the
QK output columns, with the original global softmax and value product,
reduced that time to about 220 ms. Splitting the value output columns was
slower. Both preserved the observed output bits.

There are two ways to avoid the skinny products on the 19-core M2 Pro.

- The default keeps all keys in each product. Between 32,769 and 65,536
  visible keys, a decoder can use score tiles of up to 32 queries for
  appends with more than eight query rows. The optional buffer belongs
  to one decoder and is limited to 128 MiB. The planner freezes its context, slot count, KV pool and
  other reservations before spending any spare budget. A decoder with
  insufficient room uses its ordinary score tile. In the 50,000-token
  decoder below the allowance was 102,400,000 bytes. It was allocated on
  the first eligible call.
- With `Decoder.SetFastCachedAttention(true)` or gollama's
  `--fast-cached-attention`, the full-key workspace is unnecessary.
  Once fewer than eight query tokens fit against all keys, MPS processes
  blocks of 2,048 keys. The softmax keeps a maximum and exponential sum
  for each query/head, rescales the previous weighted value, and adds the
  next product. Scores and statistics together use at most 16 MiB of
  explicit recorder workspace. MPS can allocate additional internal
  resources. This changes floating-point summation order.

### A partial score allowance

A 128-token append to 49,152 cached tokens sees 49,280 keys. One query
needs 16 × 49,280 float32 scores (3,153,920 bytes). A 64 MiB allowance
holds 21 queries per pair of matrix products. On `7307eb462` this append
required room for 32 queries to use the decoder-owned buffer, and fell
back to five per tile. The M2 Pro decoder now uses the largest tile that
fits, between eight and 32 queries, for eligible appends. The planner
can reserve a partial allowance from the bytes remaining after fitting
the context, slots, KV pool and other reservations. Allocation stays
lazy and the upper bound stays at 128 MiB.

On the 32 GiB M2 Pro with Go 1.27.5, populate compact F16 KV from
DeepSeek-V2-Lite-Chat Q4_K_M using the 6,144-token report repeated in
512-row chunks. Restore the same genuine prefix bytes to both decoders.
Limit each decoder's optional score storage to 64 MiB before its first
timed call. This models a memory-constrained plan and keeps the model
and system load independent from the amount of storage under test.
The following times cover synchronous `StepNLastInto` calls through
the vocabulary logits. At 49,152 the median and range include two
suffix texts and two processes per arm in reversed order. The first
eligible call in a process can also pay for lazy allocation.

| Cached tokens | New tokens | Previous seconds, median (range) | Partial tile seconds, median (range) |
| ---: | ---: | ---: | ---: |
| 49,152 | 32 | 6.684 (6.497–6.778) | 2.380 (1.819–4.184) |
| 49,152 | 128 | 24.820 (23.947–24.930) | 8.591 (8.169–8.989) |

At two prefix depths (32,768 and 49,152), append 9, 31, 32, 127 and
128 IDs from either the report or a held-out code suffix. All 100
complete vocabulary vectors, covering the final prompt position and
four teacher-forced continuations, matched the previous arithmetic
byte for byte. The operator regression also exercises storage just
below eight queries, partial tile boundaries, and a final one-row tile.

For the HTTP check, restore the same prefix rows into ordinary paged
KV and verify that the server reports exactly 49,152 cached tokens.
Use one slot, a 50,000-token context, 512-row chunks and four greedy
outputs. Time the entire loopback response after 128 new prompt tokens.
In the same reversed process order the previous responses took
18.72–20.29 s and the revised responses took 8.84–9.38 s. All response
texts matched. Both the HTTP and decoder intervals exclude computing
the existing prefix. To repeat the trained benchmark, set
`GOAI_BENCH_MLA_SCORE_MIB=64` and `GOAI_BENCH_DEEPSEEK_GGUF` before
running `BenchmarkDeepSeekMetalLongPrefill`.

### Verifying finite scores in a wide workspace

On the 19-core M2 Pro, the compact whole-key MPS score product
occasionally returned NaNs for finite queries and F16 cache values.
The full native suite on `abddc0542` and on the reconstructed-cache
change reproduced the same error at 31 queries × 49,183 keys using a
31-query tile, and at 65 × 65,536 using a 23-query tile. At the first
shape, returning directly after QK exposed 1,573,888 NaNs in one
observation, before scaling, softmax or the value product.

Exercise the scorer on fresh allocations in one process. Vary the
contents of the reusable score and output buffers independently from
the finite input tensors. Compare every output value with the ordinary
16 MiB route. At 31 × 49,183 the original produced differing output
on three of 64 allocation trials. Explicit clearing, subdividing QK
output columns, and rounding the score stride each still admitted a
failure in separate controls. Replacing just QK with the existing
16-head Metal matrix-unit score kernel reproduced the finite control
bits in all 64 trials. This identifies a failing operation and a
working substitution on this device. The internal MPS cause is unknown.

Wide whole-key tiles now write each visible score with that kernel.
The existing softmax applies the scale and masks the causal suffix.
The weighted value product still runs through MPS. The same buffer
holds the scores, including when a routed expert operation supplied it.
The test preloads scores and outputs with NaNs and checks the dispatch
labels as well as every returned float.

Sweep both dimensions before choosing the score kernel. At 32 queries
and 32,769 keys, the 16×16 score tile took 11.96 ms for complete
attention. Sharing a 32-key fragment across 32 query/head rows reduced
this to 9.69 ms. At 128 queries and 49,280 keys with space for 21
queries, the same change reduced 253.92 to 239.78 ms. All output bits
matched the 16×16 control across five tested shapes. The 32×32 tile
uses the same accumulation order and masks the final partial query
tile. Single-token and paged decode retain their 16×16 kernels.

For the trained check, build a 32,768-token real report cache, continue
it to 49,152 tokens with the native scorer, and restore identical KV
bytes for each comparison. Both snapshots had the same SHA-256 as the
archived partial-workspace campaign. At each depth append 9, 31, 32, 127
and 128 report or code tokens. The final prompt row and four fixed
continuation rows matched the previously recorded finite vectors
byte for byte at both 64 and 96 MiB allowances (200 row comparisons,
100 distinct positions). The table gives the range over the two
suffixes for the synchronous public call through its final logits.

| Cached tokens | New tokens | Score allowance | Previous seconds | Native scores, seconds |
| ---: | ---: | ---: | ---: | ---: |
| 32,768 | 128 | 64 MiB | 1.426–1.432 | 1.331–1.339 |
| 49,152 | 128 | 64 MiB | 8.154–8.156 | 6.698–6.702 |
| 49,152 | 128 | 96 MiB | 6.621–6.633 | 5.164–5.172 |

Restore the same 49,152-token prefix into the paged server with one slot
and a 64 MiB score allowance. For 128 new prompt tokens and four greedy
outputs, the previous loopback responses took 8.105–8.164 s, and the
native-score responses took 6.701–6.722 s. Each suffix ran twice in
reversed server order. Text and reported cached-token counts matched.

### Borrowing routed expert storage

DeepSeek's routed experts keep a private intermediate buffer on the
current Metal command. After the expert outputs have been combined into
the residual, the next attention layer can use those bytes for scores.
The exact M2 Pro compact path borrows this buffer only if it holds at
least eight complete queries and increases the usable tile. A larger
caller-owned score buffer still wins. The recorder orders the score and value products after the preceding
expert computation, and the next routed operation initializes its
intermediates again. Metal tracks directly bound buffers
created on the device across encoders on this queue.
[Metal resource synchronization](https://developer.apple.com/documentation/metal/resource-synchronization)

On `6749e33a5`, restore the trained DeepSeek-V2-Lite-Chat Q4_K_M
report prefix at 40,960 tokens on the 19-core M2 Pro and set the
optional decoder score allowance to zero. At 384 new rows, each
query's 16 heads need 2,646,016 score bytes. The ordinary 16 MiB
buffer fits six queries. The routed buffer requests 31,889,180 bytes
and fits 12. At 128 new rows, the 10,630,428-byte routed buffer fits
only four queries, leaving the ordinary dispatch in place.

| New rows | Suffix | Original direct call, s | Borrowing enabled, s |
| ---: | --- | ---: | ---: |
| 384 | Report | 28.177 | 18.107 |
| 384 | Code | 28.127 | 17.716 |
| 128 | Report | 12.071 | 12.460 |
| 128 | Code | 12.275 | 12.757 |

Each duration is one synchronous `StepNLastInto` call. The candidate
ran first at 384 rows and second at 128 rows. Replay four additional
fixed tokens after each suffix. All 20 complete 102,400-entry vocabulary
rows were finite and bit-identical between builds. Both builds reported
13,803,601,920 Metal allocation bytes after the 384-row replays and
13,738,131,456 after the 128-row replays. Neither decoder allocated its
optional score buffer.

The native HTTP check used one slot, F16 KV, a 50,000-token context,
512-row physical batches and the same restored prefix. Each request
had 385 uncached suffix tokens and generated four greedy tokens. Each
cell gives two complete response times in seconds from fresh processes
in parent, candidate, candidate, parent order.

| Suffix | Original, s | Borrowing enabled, s |
| --- | ---: | ---: |
| Report | 25.991, 25.772 | 17.832, 16.669 |
| Code | 27.287, 25.741 | 16.634, 16.606 |

All requests reported exactly 40,960 cached tokens, and each suffix
produced identical text in all four processes. To exercise ownership
directly, run `go test ./backend/metal -run '^TestMetalLatentBorrowsRoutedScratch$' -count=1`.
The test keeps two recorders live and compares outputs of MoE, attention
and another MoE operation on shared scratch with independent results.

### Complete decoder measurements

Use Go 1.27.5, parent `12314d6c5`, the DeepSeek-V2-Lite-Chat Q4_K_M
checkpoint from the [trained-model checks](#trained-model-checks), F16 KV and one sequence. Cycle the 6,144-token
library report from the grouped-expert comparison to populate a real
cache through each prefix. Compare synchronous calls on the same saved
cache bytes. Append either the subsequent report IDs or a held-out prefix
of `nlp/gpu/metal_mla_batch.go` tokenized with the checkpoint vocabulary.

Each GoAI cell gives the range in seconds for those two inputs, measured
through the public last-logit call in separate baseline, default and fast
processes. It excludes loading, seeding the prefix and subsequent decode.
The peer is llama.cpp b13435 with 28/28 layers offloaded and flash attention
enabled. Its column spans two report-suffix measurements. The peer allocated
13,230 MiB of KV at its rounded 50,176-token context. GoAI's 50,000-token
compact cache stores about 1,483 MiB of latent rows.

| Populated prefix | Append | Parent | Default with headroom | Fast mode | llama.cpp |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 32 | 0.705–0.784 | 0.386–0.403 | 0.361–0.370 | 0.267–0.268 |
| 32,768 | 128 | 2.586–2.589 | 1.290–1.299 | 1.117–1.126 | 0.6536–0.6542 |
| 49,152 | 32 | 6.520–6.523 | 1.533–1.547 | 0.476–0.495 | 0.340–0.341 |
| 49,152 | 128 | 24.010–24.105 | 5.876–5.879 | 1.577–1.578 | 0.883–0.891 |

In a separate mechanism check at the 49,152-token prefix, temporarily raising
the recorder score cap to 64 MiB cut the median 128-token append from 23.86 s
to 8.22 s. Keeping the original cap and tiling the keys gave 1.56 s.
Rounding the visible matrix width up to an aligned boundary had little effect.

For each of three prefixes (16,384, 32,768 and 49,152), two suffix texts
and two append lengths, compare the last prompt row and seven teacher-forced
continuation rows. **All 96 complete vocabulary vectors matched the parent
bit for bit in the default mode.** The fast path ran on 64 of the rows.
Its minimum cosine was 0.99764 and its maximum softmax total variation
was 0.05760. Of those 64 greedy choices, 63 matched the parent. At the one
changed position, the fifth continuation token after the 32-token code
suffix at 49,152, the fast choice matched llama.cpp. Across the 48 peer rows
checked at the two longer prefixes, the parent and default agreed with the
peer on 46 choices and the fast mode on 47. The remaining 32 short-prefix
control rows were identical to the parent in both modes.

At 49,152 cached tokens we repeated the default comparison with 9, 17,
31, 33 and 127 new tokens from each suffix. All 80 additional complete
vocabulary vectors matched byte for byte. The 31-row case covers the
serving path that reserves the final prompt token for sampling.

### Serving check

We also timed complete localhost HTTP responses with one slot, a 50,000-token
context, 512-row prompt chunks, four greedy output tokens and speculation
and calibration disabled. Each server loaded the same GGUF and evaluated
the complete 49,152-token prefix before the timed requests. Alternating
two suffixes kept the hit length at exactly 49,152 tokens on every request.
The measured interval includes request processing and the four output tokens.

For a 128-token suffix the original path took 24.09–24.15 s. The exact
wider tile took 6.61–6.66 s, and the explicitly enabled blocked path took
1.70–1.72 s. All answers had the same byte digest. The control used an
instrumented single process to alternate the old and blocked paths in
reverse order. We also ran each revised mode in a separate server with
ordinary CLI settings and recorded three hits per server. Fresh prompts of 64, 512, 2048 and
6144 tokens and a 2048-token cached-prefix control showed essentially the
same times before and after the long-prefix dispatch change. These controls
measure short contexts. The long-prefix response ratios apply after the
large prefix has been computed.

To replay the populated-cache benchmark, set `GOAI_BENCH_DEEPSEEK_GGUF` to
the checkpoint path. Repeat with `GOAI_BENCH_FAST_CACHED_ATTENTION=1` for
the alternative reduction. The Metal regression also checks a wholly masked
key-block tail, a change in the running maximum, reused output storage
containing NaNs, and a 65,537-key causal attention result.

```sh
go test ./nlp/gpu -run '^$' -bench '^BenchmarkDeepSeekMetalLongPrefill$' -benchtime=3x
GOAI_BENCH_MLA_LONG=1 go test ./backend/metal -run '^$' -bench '^BenchmarkMetalMLAAttention$' -benchtime=3x
go test ./backend/metal -run '^TestMetalLatent(PrefillTiles|WideScoreTile|BlockSoftmax|ScoreOverwrite)$' -count=1
```


## Decode work (#2319)

DeepSeek-V2-Lite has 27 layers and 16 query heads per layer. One
cached F16 row contains 512 latent features and 64 RoPE features.
The same first 512 features supply the values for every head.
For one token and K visible keys, the unique cache data across all
layers is 27 × K × 576 × 2 bytes.

At `a6d0cb9d3`, the value pass loaded each latent row separately for
each head. [#2326](https://github.com/jxsl13/goai/pull/2326) shares
that load across 16 heads. The score pass still loaded each key twice,
once per eight heads. The revised M2 Pro score kernel assigns 16 keys
and all 16 heads of one query to a SIMD group. It reuses each query
fragment for two sets of eight keys and each key fragment for two sets
of eight heads. Both passes retain their original float accumulation
order relative to `2dd4d25d9`.

| Visible keys | Unique MB | Original load MB | After #2326 MB | Revised load MB |
| ---: | ---: | ---: | ---: | ---: |
| 600 | 18.66 | 302.75 | 53.91 | 35.50 |
| 2000 | 62.21 | 1009.15 | 179.71 | 117.50 |
| 6700 | 208.40 | 3380.91 | 602.28 | 393.76 |
| 16000 | 497.66 | 8073.22 | 1437.70 | 940.03 |

These are decimal MB of cache loads implied by the shader loops
(INFERENCE-WORK-AMPLIFICATION-001). They exclude query, score and
partial-sum traffic. Hardware caches can serve multiple loads from
one DRAM read. Count 1024 bytes per value row and 1152 per key row,
rounding K up to eight keys for the old score tiles and sixteen for
the revised tiles. Incomplete tiles clamp their extra reads to the
last key. At 6700 keys the new score pass accounts for 208.52 MB
and the value pass for 185.24 MB.

## Isolated attention

Use Go 1.27.5 on the 19-core M2 Pro with 32 GiB. Measure complete
attention at one query and scale 1/24 with random queries and F16
cache rows from seeds 13 and 17. Record sixteen calls per command
buffer, discard two warmup buffers and divide the median GPU time of
nine buffers by sixteen. Run revised, parent, parent, revised and
average each pair of process medians. The parent is `2dd4d25d9`.
For a synchronized wall-clock check run
`go test ./backend/metal -run '^$' -bench '^BenchmarkMetalMLAAttention$'`.

| Keys | Parent µs | Revised µs |
| ---: | ---: | ---: |
| 257 | 35.32 | 36.30 |
| 600 | 74.74 | 61.82 |
| 2000 | 106.57 | 91.81 |
| 6700 | 206.43 | 157.27 |
| 16000 | 478.54 | 340.01 |

All eight decode and five 64-query prefill output hashes matched.
The 257-key case slowed slightly. Prefill uses the MPS score and
value products from [#2327](https://github.com/jxsl13/goai/pull/2327).
A separate 32-by-32 score tile was also tested. At 6700 keys the
64-query attention call took 5.35 ms with tiled scores versus 4.35 ms
with MPS, so only decode uses the new kernel.

## Trained-model checks

Use DeepSeek-V2-Lite-Chat.Q4_K_M.gguf with SHA-256
`5d33e5f045c7a03351c319aafc8afdad94b69d07bb68f36dc9bb5af340b343a4`.
Tokenize the report corpus below with llama-server b13435. Feed the
16000-token input followed by the first 32 IDs of the short prompt to
`NewMetalFromGGUF` with context 16384. Advance in blocks of at most
512 tokens with `StepNLast` until positions 600, 2000, 6700 and 16000.
At each position step through 20 fixed IDs, save all logits and use
the next ID for `ProfileMetalStep`. Continue from the resulting position.

The revised kernel and `2dd4d25d9` matched bit for bit on all 80 rows
of 102400 float32 logits. The MPS prefill change also matched
`4fc6499fb` on those rows. Separately, changing the value reduction
in #2326 preserved all 80 winners relative to `a6d0cb9d3`, with maximum
row-relative L2 differences of 0.000165, 0.02882, 0.04552 and 0.04272
at the four lengths. Some of those earlier runs shared the GPU with
another process, so only their numerical results are used here.

## Streaming replay

Generate 650 lines with i from 0 to 649, substituting the decimal
index for `{i}` and ending each line with a newline.

```text
Report {i}. A public library shares books between local branches and runs free training sessions. The board is comparing ways to improve access without increasing fixed costs.
```

Use llama-server's `/tokenize` with special tokens added for the
report. Tokenize the following suffix separately without adding
special tokens, including one leading and one trailing newline.

```text
Write an original essay of at least 900 words comparing the options discussed in this report. Provide concrete examples.
```

Truncate the report IDs so that appending the suffix produces each
input length. Send identical ID arrays to `/v1/completions`, requesting
128 greedy streamed tokens, `ignore_eos` enabled and prompt reuse
disabled. Use one slot, context 16384 and speculation off. Disable
calibration for GoAI and enable full Metal offload and flash attention
for llama-server. Warm up on the first 64 IDs with eight outputs.
Divide prompt length by time to first nonempty text and 127 by the
time from the first to last nonempty text. The first figure includes
HTTP overhead. Check the prompt and completion counts on every request.

Launch revised, parent, llama-server and reverse the order. The
parent is `2dd4d25d9`. Check for GPU utilization below 5% before
each request. One 2000-token revised request overlapped other tests
and returned 55.95 tokens/s. Replace that sample with the same request
in a fresh process (58.76 tokens/s, same text). The table gives median
rates in tokens/s over two runs. Decode ranges follow in parentheses.

| Prompt | Parent decode | Revised decode | llama-server decode | Parent prefill | Revised prefill | llama-server prefill |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 600 | 61.82 (61.78–61.85) | 62.22 (61.81–62.63) | 69.41 (69.37–69.45) | 462.04 | 467.06 | 735.90 |
| 2000 | 57.98 (57.63–58.34) | 58.56 (58.35–58.76) | 60.44 (60.17–60.72) | 492.02 | 496.04 | 790.96 |
| 6700 | 48.77 (48.12–49.42) | 51.56 (51.40–51.71) | 42.65 (42.53–42.77) | 400.44 | 400.01 | 668.30 |
| 16000 | 35.39 (35.31–35.47) | 39.51 (38.26–40.77) | 27.04 (27.04–27.05) | 263.84 | 264.79 | 516.59 |

For each interval, subtract the two median-rate token times in ms
and divide by the number of additional thousands of prompt tokens.

| Interval | Parent ms/1K | Revised ms/1K | llama-server ms/1K |
| --- | ---: | ---: | ---: |
| 600–2000 | 0.764 | 0.718 | 1.527 |
| 2000–6700 | 0.693 | 0.493 | 1.468 |
| 6700–16000 | 0.834 | 0.636 | 1.455 |

The 600-token control changed by less than 1%. At 16000 tokens
decode improved by 11.6%. Both GoAI builds returned the same text
in every pair. The llama-server completions differed from both GoAI
builds at every length, including on the earlier `a6d0cb9d3` baseline.
The results establish GoAI parity across the score change. They leave
cross-engine greedy agreement, short-context decode and prefill open.

## Routed expert work and bandwidth (#2323, #2324)

The revised `ProfileMetalStep` traces contain 565 encoder events each
with no MPS, unsupported or overflow omissions. The fixed-history
procedure above profiles one extra step after twenty decode calls, so
the first trace reads 621 keys. At all three positions below the 26
MoE blocks each issue one route, one paired gate/up, one down and one
combine dispatch. The indexed projection grid uses exactly six slots
per token. This requests and executes 26 × 6 × 3 = 468 routed expert
projections. Two shared experts per layer are outside those counts.
The bridge requests three internal memory barriers per MoE block
before gate/up, down and combine, plus any input synchronization.
The timestamps do not measure barrier cost separately.

The GGUF holds 2699034624 bytes each of routed gate and up weights
and 4129292288 bytes of routed down weights. Count six of 64 experts
per layer, including quantization metadata. For attention use the
latent loads above. Divide those bytes by the sum of the label's
durations to estimate effective bandwidth. The final column ranks
potential savings as elapsed ms minus MB divided by 170 GB/s, the
dense baseline in [#2323](https://github.com/jxsl13/goai/issues/2323).

| Keys | Label | MB | Profile ms | GB/s | Gap to dense rate, ms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 621 | `mha.rect.split` | 17.17 | 0.630 | 27.3 | 0.529 |
| 621 | `mha.rect.scores.16x16` | 19.41 | 0.573 | 33.9 | 0.459 |
| 621 | `moe.down` | 387.12 | 2.619 | 147.8 | 0.342 |
| 621 | `moe.gate_up` | 506.07 | 3.076 | 164.5 | 0.099 |
| 6721 | `mha.rect.split` | 185.82 | 2.427 | 76.6 | 1.334 |
| 6721 | `mha.rect.scores.16x16` | 209.52 | 1.570 | 133.4 | 0.338 |
| 6721 | `moe.down` | 387.12 | 2.581 | 150.0 | 0.304 |
| 6721 | `moe.gate_up` | 506.07 | 3.032 | 166.9 | 0.055 |
| 16021 | `mha.rect.split` | 442.95 | 5.700 | 77.7 | 3.094 |
| 16021 | `mha.rect.scores.16x16` | 498.66 | 3.323 | 150.1 | 0.389 |
| 16021 | `moe.down` | 387.12 | 2.596 | 149.1 | 0.319 |
| 16021 | `moe.gate_up` | 506.07 | 3.024 | 167.3 | 0.048 |

Each trace is a single profiled command buffer. Timestamp overhead,
arithmetic, additional buffers and cache hits all affect the result.
The gap is a screening estimate. In particular, reducing routed
gate/up traffic alone offers limited headroom at short context.
The split value pass has the largest long-context gap among these
labels. The [routing experiment](https://github.com/jxsl13/goai/issues/2323#issuecomment-8017649545)
then repeated the route behind a barrier to keep expert IDs valid.
The added work cost at most about 0.1 ms per DeepSeek step and 0.2 ms
per Qwen step in that screen. This measures marginal cost. Summing
profiled route events overstates how much removing routing would save.

### Counting submitted expert work

After [#2497](https://github.com/jxsl13/goai/pull/2497) and
[#2498](https://github.com/jxsl13/goai/pull/2498), repeat the audit
on 815080fbc with Go 1.27.5 and an M2 Pro. Use separate builds for
timings and counters. For the timing control, make packSharedGateUp
return three nil values before allocation, selecting the existing
separate projections. Leave asynchronous recording enabled for timing.

Use NewMetalFromGGUF with capacity 6200, fast cached attention enabled
and token i equal to (212 + 131 × i) mod 30000. Warm up on 64 tokens.
At each length start StepNLastInto at position zero, then time 128
StepInto calls with the next fixed IDs and preallocated vocabulary
rows. Check finiteness and hash all 129 FP32 rows after timing.
Alternate the two fresh processes within four pairs per checkpoint.
The table reports median milliseconds per step. Lower is faster.

| Checkpoint | Prompt | Separate | Fused | Fused wins |
|---|---:|---:|---:|---:|
| DeepSeek-V2-Lite-Chat Q4_K_M, 27 layers | 600 | 13.987 | 14.053 | 2/4 |
| DeepSeek-V2-Lite-Chat Q4_K_M, 27 layers | 6000 | 16.761 | 16.613 | 4/4 |
| Qwen3.6-35B-A3B UD-Q4_K_M, four-layer extract | 600 | 4.165 | 4.157 | 2/4 |
| Qwen3.6-35B-A3B UD-Q4_K_M, four-layer extract | 6000 | 4.260 | 4.275 | 1/4 |

All hashes matched within each row. Only the longer DeepSeek case
improved in every pair. The extract is a correctness control. The
complete 40-layer Qwen model paged heavily on this host. A retry
with 128-row chunks spent 38.44 s prefilling 600 tokens. Exclude both
attempts from throughput comparisons. See the [original full-model
measurements](https://github.com/jxsl13/goai/pull/2498) for the earlier
resident runs.

For an isolated step, disable Decoder.ops.asyncEncode before the
first submission. Count slots at encode_indexed_experts, requests at
recorder_memory_barrier and actual Metal buffer barrier calls inside
the encoder. A first Qwen Step with lookahead recorded 80 gate/up
grids. Only 40 belonged to the submitted step. The other 40 were for
the pending next token. Disabling lookahead halved the recorded grids
and left the full first-token logits identical on both builds.

| Complete checkpoint | MoE layers | Requested / dispatched slots per layer | Routed projections per step | Barrier requests / explicit buffer barriers |
|---|---:|---:|---:|---:|
| DeepSeek-V2-Lite | 26 | 6 / 6 | 468 | 350 / 0 |
| Qwen3.6-35B-A3B | 40 | 8 / 8 | 960 | 621 / 591 |

Count gate and up separately even though a single kernel computes
both. Exclude shared experts. DeepSeek uses serial encoders, so zero
explicit buffer barriers does not imply zero synchronization cost.
The DeepSeek counts held after both histories. Full Qwen counts cover
the initial step only.

ProfileMetalStep recorded 538 events before fusion and 512 after at
both DeepSeek lengths with no omissions. For seven further profiles
starting at positions 729 and 6129, median fused gate/up times were
3.198 and 3.224 ms. Down took 2.570 ms at both lengths. Using the
weight volumes above gives about 157–158 GB/s for gate/up and 151 GB/s
for down. The extra dispatches were measurable, but the original
dense-bandwidth estimate did not translate into a large fusion gain.

## DeepSeek prefill projections (#2320)

After [#2331](https://github.com/jxsl13/goai/pull/2331), the
non-positional query and attention output projections still reread
each head's weight matrix for every prompt row. The M2 Pro kernel
now reuses four output columns across eight tokens. It reads four
input components at once and retains the original float32 FMA order.
The query projection leaves the trailing RoPE band for the existing
cache preparation kernel. The output projection has no extra band.
Short inputs and unaligned shapes keep the previous dispatches.

For DeepSeek-V2-Lite at 512 tokens, both projections together request
27 × 16 × 512 × (128 × 512 + 512 × 128) float weights before reuse.
This is 116.0 GB of shader loads, reduced to 14.5 GB by processing
eight rows per thread. These counts exclude activations and physical
cache effects. They do not measure DRAM traffic.

The following `ProfileMetalStepN` times in ms sum the two projections
and cache preparation on `bc2335d7c` and the revised kernel. The
revised column shows two runs bracketing the baseline. At 512 tokens
the profiler recorded 27 calls per label and omitted 216 MPS calls
on both builds, with no overflow or unsupported events.

| Tokens | Baseline ms | Revised ms | Whole command before, ms | Whole command after, ms |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 31.62 | 7.20–7.53 | 225.6 | 212.0–218.1 |
| 128 | 52.63 | 10.30–10.36 | 275.4 | 229.3–229.9 |
| 512 | 200.39 | 39.00–39.21 | 836.0 | 666.7–667.3 |

The first unprofiled sweep isolates the MLA change, retaining the
separate DeepSeek expert down kernel from #2330. It used the
[grouped expert protocol](perf-notes-grouped-experts.md) on the same
19-core M2 Pro with Go 1.27.5, DeepSeek-V2-Lite-Chat Q4_K_M and the
verified ARM64 build of llama.cpp b13435. The order was llama.cpp,
baseline, revised, then reversed. Each cell gives median prompt
tokens/s with the two-run range. The last two columns compare all
16 greedy output tokens as text against the revised build.

| Tokens | Baseline | Revised | llama.cpp | Baseline match | Peer match |
| ---: | ---: | ---: | ---: | --- | --- |
| 64 | 245.8 (245.3–246.2) | 269.5 (269.2–269.7) | 346.4 (345.6–347.2) | yes | yes |
| 512 | 560.6 (559.8–561.3) | 679.4 (677.6–681.2) | 822.8 (821.1–824.5) | yes | no |
| 2048 | 550.4 (550.4–550.5) | 669.3 (669.1–669.5) | 790.8 (788.9–792.7) | yes | yes |
| 6144 | 447.4 (447.2–447.6) | 524.1 (523.8–524.5) | 689.0 (688.8–689.1) | yes | yes |

### Combined prefill results

A second sweep also uses the shared eight-row expert projection
[measured against the specialized kernel](perf-notes-grouped-experts.md#rechecking-the-deepseek-down-projection).
The same baseline and peer were rerun in this sweep. Each build used
the same input IDs, context limit and generation settings.

| Tokens | Baseline | Combined | llama.cpp | Baseline match | Peer match |
| ---: | ---: | ---: | ---: | --- | --- |
| 64 | 243.6 (243.1–244.1) | 267.7 (265.1–270.3) | 352.1 (348.6–355.6) | yes | yes |
| 512 | 562.4 (561.7–563.1) | 697.3 (694.8–699.8) | 817.9 (817.7–818.1) | yes | no |
| 2048 | 550.2 (550.1–550.3) | 684.4 (683.9–684.8) | 792.8 (792.1–793.6) | yes | yes |
| 6144 | 447.3 (446.9–447.6) | 534.8 (534.6–534.9) | 688.6 (688.5–688.6) | yes | yes |

Both changes together improved median prompt throughput by 10–24%.
The baseline and the combined build matched bit for bit over 136
full float32 logit vectors. We compared the last prompt row and 16
fixed continuation rows for prompts of 17, 64, 127, 128, 511, 512,
2048 and 6144 tokens. All logits were finite. The difference with
llama.cpp at 512 tokens also occurred on the baseline.

### Context growth

One additional 6144-token pass profiled twelve successive 512-row
chunks. The last logit vector matched the unprofiled pass. The table
shows durations in ms and counts of MPS operations without timestamps.
The profiler reported no overflow or unsupported events. Encoder
intervals can overlap, so their sum cannot determine omitted MPS time.

| Visible keys | Command | Grouped experts | Latent projections and cache | Rectangular attention labels | Omitted MPS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 684.6 | 399.3 | 39.1 | 7.0 | 270 |
| 2048 | 784.6 | 400.1 | 39.1 | 18.8 | 378 |
| 4096 | 1012.8 | 402.5 | 39.1 | 40.2 | 594 |
| 6144 | 1247.4 | 411.7 | 39.1 | 74.6 | 864 |

The grouped expert and latent projection costs explain little of
the growth after 1024 keys. Measuring the attention matrix products
separately would help quantify the remaining long-context gap.

## Score workspace at long prefixes (#2320)

At `446df900d`, a 16 MiB float32 score buffer held
`floor(262144 / keys)` tokens for a 16-head DeepSeek-V2-Lite prefill.
The attention path required room for 16 tokens, so adding one key at
16,384 switched the entire operation from two MPS products per tile
to direct attention. Each token already contributes 16 matrix rows.

For the M2 Pro with a 576-wide half cache and 512 value channels, the
revised path accepts four or more tokens per tile. It chooses 32,
64 or 128 tokens when those sizes fit, retaining the workspace cap.
Shorter tiles use the available capacity. The direct path still handles
more than 65,536 keys. An experimental one-token tile took 7.39 s at
163,840 keys compared with 3.13 s for direct attention.

The table reports GPU time for 32 queries on the same M2 Pro, using
the isolated attention inputs above. Through 32,769 keys each cell
is the median of three calls after warmup. The two longer cases are
single calls after warmup. The maximum absolute difference in the
attention outputs across these shapes was below 3e-7.

| Visible keys | Parent ms | Revised ms |
| ---: | ---: | ---: |
| 16384 | 5.33 | 5.30 |
| 16385 | 304.48 | 6.98 |
| 20000 | 372.28 | 8.82 |
| 24576 | 459.62 | 12.66 |
| 32768 | 613.22 | 17.63 |
| 32769 | 615.46 | 21.15 |
| 49152 | 920.97 | 240.32 |
| 65536 | 1242.86 | 536.88 |

Run `TestMetalLatentPrefillTiles` for causal output and dispatch checks
around the boundary. For synchronized timing, run

```sh
go test ./backend/metal -run '^$' -bench '^BenchmarkMetalMLAAttention$' -benchtime 5x
```

### Isolating attention costs

For 512 queries at 6144 keys, timing the parent score product alone
gave 12.68 ms. Including softmax gave 15.43 ms, and the complete call
took 29.93 ms. These are medians of five GPU calls after two warmups
with a test-only early exit after the indicated stage. The parent
workspace allowed 42 tokens per tile. Using 32 instead took 24.87 ms
in this sweep and returned identical float32 outputs. The measurements
include encoder overhead. They do not isolate hardware utilization.

### Query tile size at ordinary prompt lengths

The original #2333 experiment timed an entire attention call for 512 queries
on the M2 Pro. Each entry is median GPU time in milliseconds over five calls
after two warmups. The complete float32 output had the same SHA-256 digest
for all three tile sizes at each key count.

| Visible keys | 32 queries/tile | 64 queries/tile | 128 queries/tile | Tile on main |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 7.774 | 7.477 | 7.344 | 128 |
| 4,096 | 16.077 | 15.829 | 16.363 | 64 |
| 6,144 | 24.874 | 24.765 | 26.036 | 32 |

At 6,144 keys, doubling score scratch from 12 to 24 MiB saved 0.11 ms
per attention call in that experiment. The previously reported 29.93 ms
was the older 42-query tile. Using it as the baseline today would count
a gain already shipped in #2333. The sweep predates the softmax and score
overwrite changes in #2340 and #2344.

### Compact versus reconstructed KV at ordinary prompt lengths

At `12314d6c5`, run the DeepSeek-V2-Lite-Chat Q4_K_M report IDs through
`NewQuantDeepSeekV2F16LatentMetalFromGGUF` and
`NewQuantDeepSeekV2MetalFromGGUF`. Both accept batched prompt rows. Use a
6,208-token context, one untimed 512-row warmup per process, and 512-row
chunks. Start each prompt at position zero and time all synchronous
`StepNLastInto` calls through the final vocabulary row. The compact process
ran first. Each cell contains one observation.

| Prompt tokens | Compact F16 | Reconstructed F32 |
| ---: | ---: | ---: |
| 512 | 0.626 s | 0.766 s |
| 2,048 | 2.805 s | 5.335 s |
| 6,144 | 11.023 s | 34.614 s |

The reconstructed decoder took 3.14× as long on the 6,144-token prompt.
Its final chunk took 5.047 s versus 1.225 s with compact KV. Metal reported
10.63 GB allocated after compact decoder construction and 13.68 GB after
reconstructed decoder construction. These decimal figures describe allocations
at one point in time. Across the three prompt ends and four teacher-forced
continuations per prompt, all 15 full-vocabulary rows were finite and had
the same top token. Minimum cosine was 0.99920 and maximum TV was 0.04048.

The existing reconstructed implementation increases both time and memory on
this workload. This comparison varies precision, cache layout, projections
and attention kernels together. A future design that reconstructs just the
active tile inside attention would need its own benchmark.

### Matrix-unit prefill for the reconstructed cache

The reconstructed float32 API uses a 192-feature query and key and a
128-feature value per head. Its previous rectangular kernel processed
each query head independently using vector dot products. The M2 Pro
matrix-unit kernel now carries separate key and value widths through a tile. It uses
float32 fragments for both products and accumulates the softmax and
weighted values while the tile is on chip. Each query head addresses its
own key and value in the interleaved cache. It selects this path with
at least 32 new tokens and 256 visible keys. In a short-prompt control,
repeated 64-token calls took 0.172–0.173 s originally and 0.168–0.169 s
with tiling. A first tiled call at 63 tokens took 0.284 s, then 0.167 s.
Short fresh prompts retain the previous dispatch.

The following times are seconds from the first prompt chunk to the last
vocabulary row, including a synchronous read after each 512-row chunk.
Use the report IDs, one sequence, a 6,208-token context, and one 512-row
warmup in each fresh process. For GoAI compare the revision
`c0ee78efe` with the revised implementation in reversed process order.
The compact column is a separate control. Run llama.cpp b13435 with
all 28 layers on Metal, flash attention and the same batch size. It
rounded its KV capacity to 6,400. The peer columns give approximate
times from two reversed-order runs.

| Fresh prompt | Previous F32 | Tiled F32 | Compact F16 | llama.cpp F32 KV | llama.cpp F16 KV |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 0.765–0.766 | 0.596–0.618 | 0.626 | 0.629 | 0.605 |
| 2,048 | 5.337–5.338 | 2.550–2.551 | 2.801 | 2.836 | 2.576 |
| 6,144 | 34.606–34.622 | 9.287–9.291 | 11.009 | 11.093 | 8.931 |

The 6,144-token speedup over the previous F32 implementation was 3.73×.
Reported Metal allocations after model construction were 13.68 GB with
reconstructed KV and 10.63 GB with compact KV. The public library selects
the reconstructed decoder with `gpu.WithFullMetalGGUFKV()`. The default
server uses the compact layout. At this llama.cpp revision F32 and F16
KV storage both feed F16 operands to flash attention. The peer produced
identical complete vocabulary rows with both cache types.
[llama.cpp attention graph](https://github.com/ggml-org/llama.cpp/blob/b13435/src/llama-graph.cpp#L3294-L3301)

Across report and code histories of 9–2,047 tokens, all 272
teacher-forced rows passed the baseline distribution gates and selected
the same top token. Minimum cosine was 0.99647 and maximum TV was
0.03970. For the 512-, 2,048- and 6,144-token report prompts and four
continuation steps, the peer agreed on all 15 top tokens. Adding the
64-token report gave five more matching top tokens. The final row of
the 512-token prompt fell below the 0.995 cosine threshold for both
the previous F32 decoder (0.99409) and the tiled decoder (0.99422).
TV on the 512-token row was 0.00114 and 0.00197, respectively. All
other peer rows passed both thresholds. At 64, 512, 2,048 and 6,144
tokens the previous and tiled decoders generated identical 16-token
greedy continuations. The peer's text matched at three lengths and
diverged at 512, including on the previous GoAI build.

Run the full-model benchmark with the trained checkpoint in
`GOAI_BENCH_DEEPSEEK_GGUF`.

```sh
go test ./nlp/gpu -run '^$' -bench '^BenchmarkDeepSeekMetalReconstructedPrefill$' -benchtime=2x
go test ./backend/metal -run '^TestMetalReconstructedCausalPrefill$' -count=1 -v
```

For compact MLA, a separate same-binary experiment packed queries,
probabilities, or both as F16 MPS inputs, retaining F16 KV and float32
outputs. At 512 queries and 6,144 keys the complete attention call took
23.13 ms with the original inputs and 23.00 ms with both packed. The
best improvement at 2,048 keys was 1.7%. All 4,194,304 output values per
shape were finite. The largest absolute change with both packed at
6,144 keys was 0.000011. The compact path retains its existing precision.

A second control varied the compact decoder's physical prompt chunk size.
At 2,048 prompt tokens the median times for 512-, 1,024- and 2,048-row
chunks were 2.815, 2.647 and 2.588 s. At 6,144 prompt tokens they were
11.019, 10.549 and 10.386 s. Profiled calls used one command buffer at
each width. All ten checked top tokens matched the 512-row baseline, with
maximum TV 0.00325. The wider scratch increased reported allocation by
414 MB. The ordinary paged Metal server caps these batches at 512 physical
rows. A serving comparison must verify the physical batch size.

### Partitioning the retained prefix for short F32 appends

The reconstructed float32 cache has 16 attention heads, with 192 key and
128 value features per head. At 8–32 new tokens, one query tile per head
yields only 16 threadgroups. Each walks the full key history. At a prefix
of at least 1,024 tokens on M2 Pro, split those keys eight ways and merge
the partial weighted values using each partition's softmax maximum and
mass. Size and index the partial outputs by the 128 value features.
At 32 new tokens the partial buffer occupies about 2.03 MiB.

For reconstructed attention
with 31 queries and 6,144 visible keys, the scalar kernel took 13.13 ms,
the query tile with one partition 2.84 ms, and the same tile with eight
partitions 1.63 ms. These synchronized measurements include encoding and
completion. The latter two agree with the scalar result within 2e−5
on every tested output component.

Use DeepSeek-V2-Lite-Chat Q4_K_M, Go 1.27.5, one sequence, context 6,400
and `gpu.WithFullMetalGGUFKV()`. Populate the cache in 512-row chunks of
the library report. At each depth append either report IDs or tokenized
source code. Time the synchronous `StepNLastInto` call through its final
vocabulary row. Each GoAI median spans both suffixes on two runs of each
build in parent, revised, revised, parent order. The baseline is
`abddc0542`. For the peer use llama.cpp b13435 with all layers offloaded,
flash attention enabled, and the same cache capacity and token IDs.

| Cached tokens | New tokens | Previous ms | Revised ms | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 8 | 79.7 | 60.8 | 1.31× |
| 2,048 | 16 | 147.7 | 98.9 | 1.49× |
| 2,048 | 31 | 269.2 | 168.9 | 1.59× |
| 6,144 | 7 | 138.2 | 137.6 | 1.00× |
| 6,144 | 8 | 141.2 | 86.0 | 1.64× |
| 6,144 | 16 | 283.2 | 124.7 | 2.27× |
| 6,144 | 31 | 501.2 | 194.5 | 2.58× |
| 6,144 | 32 | 192.1 | 160.4 | 1.20× |
| 6,144 | 33 | 220.7 | 219.8 | 1.00× |

At 6,144 + 31 the revised calls took 193.9–194.7 ms and the previous
calls 498.7–502.4 ms. The peer took about 210 ms with F16 KV and
571 ms with F32 KV. At eight new tokens the faster F16 peer took
about 75 ms versus 86 ms for GoAI. This measures an append to a populated cache.
The default DeepSeek server uses compact F16 KV.

Compare the last prompt row and four teacher-forced continuation rows at
prefixes of 512, 1,024, 2,048 and 6,144, with 7, 8, 9, 16, 31, 32 and 33
new tokens. All 280 complete vocabulary rows were finite and matched
the parent's top choice. Minimum cosine was 0.998925 and maximum TV
0.034571. The 130 unchanged control rows matched byte for byte.
Against the peer, both GoAI builds agreed on 276/280 top choices. The
original exceeded a distribution threshold on eight rows, and the
revised exceeded one on six of those same rows. The peer produced
identical reference rows with physical F16 and F32 KV.

```sh
GOAI_BENCH_DEEPSEEK_GGUF="$model" go test ./nlp/gpu -run '^$' -bench '^BenchmarkDeepSeekMetalReconstructedAppend$' -benchtime=3x
go test ./backend/metal -run '^TestMetalReconstructedCausalPrefill$' -count=1 -v
```

A separate compact F16 experiment varied the key block size of the
opt-in blocked reduction while retaining its 16 MiB scratch cap. The
maximum and mass consume two floats per query/head. A block of 2,016
keys fits a 128-query tile where 2,048 keys leave room for only 127
queries, which the dispatch rounds down to 64. At 49,152 visible keys,
this changed complete attention time from 48.84 to 46.75 ms at 128
queries and from 197.90 to 190.37 ms at 512. At 32 queries it went
from 13.21 to 13.50 ms. The compact path retains its existing block
size.

### Short final batches

The scheduler reserves one history token for sampling. With 16,416
input tokens and 512-row chunks, this leaves a final prefill of 31
rows. Reducing the workspace threshold alone left that call on the
direct path because MPS also required a batch of at least 32 tokens.
Two HTTP runs with just the workspace change reached 263.3 and
264.0 prompt tokens/s. The revised path keeps the one-to-eight-token
decode kernels. It uses MPS for 9–31 queries starting at 512 visible
keys. A trial enabling MPS for shorter prompts changed a near-tied
winner after a nine-token prompt. Short prompts keep their original
reduction order.

For 31 queries at 16,415 keys, the median of three GPU calls after
two warmups went from 294.80 to 7.07 ms. Maximum absolute attention
output difference was 1.76e-7 or less. The eight-query control at
6144 keys returned identical float32 outputs.

### Trained-model checks

For the fixed-history check, repeat the 6144-token report input to
cover 16,416 tokens, advance in chunks of 512, then append 32 tokens
and follow with 16 more fixed IDs. The full 102,400-entry logit vector
matched bit for bit at 16,384 tokens.

Beyond the cutoff, MPS and direct attention reduce in different orders.
All 17 greedy winners matched. Maximum row-relative L2 difference was
0.02270 and maximum total variation distance after softmax was 0.000682.
The smallest baseline top-two margin was 1.08 logits. This sample
does not establish agreement on near ties.

For the same prefix followed by 31 tokens, the full decoder append
went from 8.12 s to 359 ms. All 17 winners again matched. Maximum
row-relative L2 difference was 0.03045 and maximum total variation
distance was 0.00158. These times exclude building the prefix.

### HTTP comparison

The full-prompt replay used Go 1.27.5, the same checkpoint and ARM64
llama.cpp b13435, one slot and 17,408 context tokens. Each input ended
with the same writing request. Prompt caching, calibration and
speculation were off. Engines ran in the order parent, llama.cpp,
revised, then reversed. Rates are median prompt tokens per second
to the first streamed text, with the two-run range. The last columns
compare the 16-token greedy completion with the revised build.

| Tokens | Parent | Revised | llama.cpp | Parent match | Peer match |
| ---: | ---: | ---: | ---: | --- | --- |
| 64 | 254.8 (251.2–258.4) | 251.8 (248.9–254.6) | 347.9 (344.3–351.4) | yes | yes |
| 512 | 678.7 (671.0–686.3) | 698.5 (697.9–699.1) | 821.7 (819.7–823.8) | yes | no |
| 2048 | 683.2 (682.5–683.8) | 684.2 (684.0–684.4) | 792.9 (792.5–793.2) | yes | yes |
| 6144 | 534.4 (534.1–534.7) | 533.1 (532.7–533.4) | 687.9 (686.7–689.1) | yes | yes |
| 16416 | 264.4 (263.9–264.8) | 302.1 (301.4–302.7) | 510.1 (510.0–510.2) | yes | yes |

The paired sweep preceded the safeguard for short prompts. None of
these requests used a 9–31 query batch below 512 keys. In a separate
replay with the safeguard, all 136 full logit vectors matched the
parent bit for bit for lengths 9, 17, 31, 64, 127, 511, 2048 and
6144 and 16 fixed continuations per input. The longer 31-row and
32-row append checks above exercise a different reduction order.

At 16,416 tokens, the median rate increased by 14.3%. The 64-token
control was 1.2% slower and the 6144-token rate changed by less than
1%. The two samples per build do not establish a general speedup
for shorter requests. The 512-token difference with llama.cpp also
occurred on the parent.

One further HTTP replay of the final build with the safeguard gave
245.1, 696.1, 684.7, 532.5 and 302.6 prompt tokens/s respectively.
The generated text matched the parent at all five lengths.

## Batched Metal serving (#2321)

The `deepseek2` decoder shares one set of model weights. A DeepSeek-V2-Lite
page holds 32 tokens, each with 512 latent and 64 rotary channels per
layer. At two bytes per channel across 27 layers this costs 995,328
bytes per page. The paged pool, prefix copies and disk cache use the
same single-slab layout. The batch path supports F16 KV. Q8 pages and
LoRA adapters are unavailable for this model.

On M2 Pro, one decode dispatch per stage handles independent slots
using the page table directly. Scores share each 16-key fragment
across the 16 heads. The value pass skips chunks beyond each slot's
visible keys. General shapes, mixed batches and prefill use a private
one-layer window. They gather the required prefix and publish only
new rows. The window pads MPS attention to 16-key boundaries without
extending the visible history of real queries. This avoids non-finite
outputs observed with four simultaneous 127-row prefills and on
[reused prefill windows](perf-notes-moe-decode.md#correctness-control).

An idle multi-slot scheduler waits up to 500 µs from the first
submission for simultaneous requests. Active decodes skip this wait.
Without grouping arrivals the four-request trial reached 58.3 output
tokens/s. Once one request started decoding, later prompts were
processed in smaller mixed steps.

### Paired serving comparison

On the 19-core M2 Pro with Go 1.27.5, run the checkpoint identified
above with `gollama -np 4 -c 8192 --no-cache-prompt --spec-type none
--calibrate off`. Run ARM64 llama-server b13435 with the same model,
slot count, context argument and cache and speculation controls, full
GPU offload and flash attention. Every request fits both servers'
context limits. Warm each fresh process with 96 input and eight output
tokens. For each concurrency level, start all clients together. Client
j takes 128 IDs starting at offset 31 × j in the 2048-token library
report input. Request 64 greedy tokens using streaming completions and
ignore EOS. Run llama.cpp, GoAI, GoAI, llama.cpp in one session.

Rates divide all generated tokens by elapsed time from the start
barrier through the last response, including queueing and prefill.
The table reports median and range over two runs. Request latency
in seconds pools both runs, including both waves of eight clients.

| Clients | GoAI tokens/s | llama.cpp tokens/s | GoAI seconds | llama.cpp seconds |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 51.53 (50.88–52.18) | 60.04 (59.80–60.29) | 1.242 (1.226–1.258) | 1.066 (1.062–1.070) |
| 2 | 66.17 (66.09–66.25) | 72.86 (72.78–72.95) | 1.934 (1.932–1.937) | 1.757 (1.754–1.759) |
| 4 | 91.36 (91.32–91.40) | 89.38 (89.26–89.50) | 2.802 (2.800–2.803) | 2.864 (2.859–2.868) |
| 8 | 91.58 (91.35–91.81) | 89.37 (89.21–89.53) | 4.187 (2.779–5.605) | 4.299 (2.873–5.739) |

All 30 completions matched the peer. The final replay after sharing
the single and batch projection helper reached 51.05, 66.06, 91.10
and 91.25 tokens/s respectively, with the same outputs. The small
lead at four and eight clients is specific to this workload. GoAI
still trails at one and two clients.

### Correctness and reuse

With a 1024-token context, compare against single-sequence prefill
and 16 fixed continuation IDs for each input. Use lengths 64, 95,
128 and 193 at offsets 0, 27, 54 and 81 of the same report. Test
one and four slots with both contiguous and paged storage. The
one-slot logits matched exactly. At four slots all four prefill
winners and all 64 continuation winners matched. Batching changes
projection arithmetic. The maximum row-relative L2 difference was
0.03740 and maximum total variation distance after softmax was 0.00315
or less for both storage layouts.

With prompt reuse enabled, a fresh process served 257 tokens with
zero cache hits. Reopening the disk cache in another process restored
256 prompt tokens. The first streamed text arrived in 24.5 ms after
restart versus 429.1 ms cold. These are individual observations.

## Shared-cache softmax traffic (#2320)

For each visible score the previous softmax wrote the exponential
to the score buffer, read it back, then wrote the final probability.
The new kernel recomputes the exponential during normalization. This
saves one float32 store per visible key. Each lane still sums the same
keys in order. Unrolling eight iterations exposes independent loads.
A separate loop zeros the masked suffix without evaluating it.

### Attention timing

On the 19-core M2 Pro, compare `0cadab750` with the revised kernel
using Go 1.27.5. Run the following in control, revised, revised,
control order. Each cell gives median elapsed ms and range across
six samples. The benchmark includes both MPS products and the wait.

```sh
go test ./backend/metal -run '^TestMetalLatentPrefillTiles$' \
  -bench '^BenchmarkMetalMLAAttention$/^rows512$' -benchtime 12x -count 3
```

| Visible keys | Control ms | Revised ms |
| ---: | ---: | ---: |
| 600 | 2.000 (1.983–2.643) | 1.971 (1.960–2.596) |
| 2000 | 7.221 (7.194–7.237) | 6.984 (6.970–6.996) |
| 6700 | 27.517 (27.356–27.771) | 26.519 (26.501–26.535) |
| 16000 | 84.896 (84.546–85.200) | 77.448 (77.030–77.717) |

Complete attention outputs were byte-identical across 14 random
shapes with 9–512 queries and 32–32769 visible keys. Profiling twelve
successive 512-token chunks on DeepSeek-V2-Lite gave a total of 447.8
versus 304.3 ms for the softmax label. The final chunk alone measured
83.6 versus 50.4 ms. This was one trace per build. The final chunk
omitted 1026 MPS operations in each trace, with no overflow or
unsupported events. All twelve chunk-end logit vectors matched.

### Serving check

Repeat the [grouped expert server comparison](perf-notes-grouped-experts.md#server-comparison-for-2320)
with llama.cpp b13435, control, revised and then the reverse order.
Each cell reports median prompt tokens/s and range for two processes.
The last column compares the 16 greedy output tokens as streamed text.
Qwen3.6 does not use this shared latent cache. Its results illustrate
run-to-run variation, especially at short lengths.

| Model | Input | Control | Revised | llama.cpp | Peer match |
| --- | ---: | ---: | ---: | ---: | --- |
| DeepSeek | 64 | 300.7 (300.4–301.1) | 302.5 (299.6–305.3) | 346.1 (340.6–351.6) | yes |
| DeepSeek | 512 | 724.0 (721.6–726.4) | 726.1 (725.7–726.4) | 820.1 (819.6–820.7) | no |
| DeepSeek | 2048 | 693.2 (693.2–693.3) | 697.1 (696.9–697.3) | 792.4 (791.9–792.8) | yes |
| DeepSeek | 6144 | 535.5 (535.4–535.5) | 540.6 (540.5–540.7) | 689.1 (688.8–689.3) | yes |
| Qwen | 64 | 187.1 (181.0–193.2) | 194.8 (194.1–195.4) | 221.0 (219.3–222.7) | no |
| Qwen | 512 | 528.9 (522.3–535.6) | 560.2 (559.7–560.7) | 564.7 (563.3–566.2) | yes |
| Qwen | 2048 | 589.9 (587.9–591.9) | 592.8 (592.6–593.1) | 613.2 (613.2–613.3) | yes |
| Qwen | 6144 | 559.0 (558.7–559.4) | 560.1 (560.1–560.2) | 585.0 (585.0–585.0) | yes |

All generated text matched the GoAI control. Both peer differences
were present on the control. Repeating the [fixed-history check](perf-notes-grouped-experts.md#time-to-first-text)
also matched all 544 finite float32 logit vectors byte for byte.

## Final-layer cache-only prefill (#2320)

At `47b3bb5ce`, a compact MLA cache append still projected queries
and evaluated attention in the last layer. The batched path also
ran the output and expert blocks even when no logits or hidden
states were requested. The revised path stops after projecting KV,
normalizing the latent and rotating the shared key suffix. It writes
the two bands directly to contiguous runs of cache rows. It never
needs to gather the previous prefix for that layer.

### Cache and continuation checks

Use the 19-core M2 Pro, Go 1.27.5 and DeepSeek-V2-Lite-Chat Q4_K_M.
Replay the 6144-token library report in control, revised, revised,
control order. For the single decoder take prefixes of 64, 512,
609, 2048 and 6144 tokens, in chunks of at most 512, with F16 KV.
Repeat the first three with F32 KV. Feed eight fixed tokens beginning
at offset 100 after each prefix.

For each of four slots take the same report starting at offset
31 times the slot index. Append successive groups of 31, 1, 128 and
512 prompt tokens per slot. After each group feed four decode steps
using IDs 3, 5, 7 and 9 respectively for the four slots at each step.
Repeat with contiguous and paged storage. All 96 continuation tensors
(192 vocabulary rows) were finite and matched byte for byte in all
four runs. The following times cover only the indicated cache append.

| Input | Control seconds | Revised seconds |
| --- | ---: | ---: |
| Single F16, 6144 tokens | 11.013–11.023 | 10.823–10.832 |
| Four contiguous slots, 512 each | 2.676–2.677 | 2.582–2.584 |
| Four paged slots, 512 each | 2.683–2.685 | 2.585–2.586 |

### HTTP prompt throughput

Use the [grouped expert server comparison](perf-notes-grouped-experts.md#server-comparison-for-2320)
with llama.cpp b13435, control, revised and the reverse order. Each
cell gives median tokens/s and range over two processes. The last
column compares both revised responses with both peer responses.

| Model | Input | Control | Revised | llama.cpp | Peer match |
| --- | ---: | ---: | ---: | ---: | --- |
| DeepSeek | 64 | 298.9 (294.6–303.2) | 311.2 (309.7–312.8) | 346.1 (343.0–349.3) | yes |
| DeepSeek | 512 | 731.9 (731.0–732.9) | 756.2 (755.4–757.0) | 821.9 (821.7–822.1) | no |
| DeepSeek | 2048 | 697.8 (697.4–698.3) | 723.6 (723.0–724.2) | 793.8 (793.4–794.3) | yes |
| DeepSeek | 6144 | 541.1 (540.8–541.4) | 561.7 (561.4–561.9) | 689.6 (689.6–689.6) | yes |
| Qwen | 64 | 197.4 (197.1–197.6) | 195.7 (194.6–196.9) | 225.2 (224.2–226.1) | no |
| Qwen | 512 | 559.6 (557.4–561.9) | 560.0 (559.1–560.8) | 571.4 (569.6–573.2) | yes |
| Qwen | 2048 | 588.8 (584.6–593.0) | 593.2 (592.0–594.4) | 613.2 (612.8–613.6) | yes |
| Qwen | 6144 | 561.0 (560.7–561.2) | 560.8 (560.6–560.9) | 584.8 (584.7–584.8) | yes |

DeepSeek gained 3.3–4.1% across these lengths. The Qwen3.6 control
does not use compact MLA. All greedy text and the 544 full vectors
from the [fixed-history check](perf-notes-grouped-experts.md#time-to-first-text)
matched the prior GoAI build. Both peer differences predated the change.

## Overwriting reused Metal scores (#2320)

On the M2 Pro, an MPS product with a non-unit scale and zero beta
propagated NaNs from the previous score matrix. The regression test
records a nonfinite query followed by a finite one using the same
score storage. The second call should give the analytical softmax
result. It failed in three of three runs at `8f636c957` and passed
ten of ten runs with the revised kernel.

Use a unit-scale matrix product and multiply the scores by the
attention scale in softmax. Disable contraction there so multiplication
rounds before subtracting the peak. With contraction enabled, all
14 random attention output hashes changed. With it disabled all
matched, including partial tiles and long histories.

```sh
go test ./backend/metal -run '^TestMetalLatentScoreOverwrite$' -count 10
```

The [512-query timing procedure](#attention-timing) gave the following
median milliseconds and ranges over six samples per build. The change
is for correctness. All median differences were under 0.5%.

| Visible keys | Control ms | Revised ms |
| ---: | ---: | ---: |
| 600 | 1.980 (1.970–2.503) | 1.971 (1.950–2.658) |
| 2000 | 6.986 (6.960–7.010) | 6.978 (6.960–6.990) |
| 6700 | 26.531 (26.505–26.550) | 26.466 (26.443–26.514) |
| 16000 | 77.193 (76.972–77.509) | 76.843 (76.535–77.050) |

### Streaming comparison

Use the [grouped expert server protocol](perf-notes-grouped-experts.md#server-comparison-for-2320)
with Go 1.27.5, llama.cpp b13435, the control and the revision, then
reverse the order. The table gives median prompt tokens/s and ranges.
All 544 fixed-history logit vectors and all streamed GoAI text matched
the control. Both greedy peer differences occurred on both builds.

| Model | Input | Control | Revised | llama.cpp | Peer match |
| --- | ---: | ---: | ---: | ---: | --- |
| DeepSeek | 64 | 310.7 (309.6–311.8) | 315.5 (312.3–318.6) | 345.6 (343.1–348.0) | yes |
| DeepSeek | 512 | 748.1 (746.3–749.9) | 749.1 (744.5–753.6) | 824.1 (823.5–824.8) | no |
| DeepSeek | 2048 | 723.2 (722.5–724.0) | 725.3 (724.7–726.0) | 792.3 (792.1–792.5) | yes |
| DeepSeek | 6144 | 561.9 (561.9–561.9) | 564.0 (563.5–564.5) | 688.9 (688.6–689.1) | yes |
| Qwen | 64 | 192.3 (192.0–192.6) | 192.3 (191.6–193.0) | 221.1 (212.3–230.0) | no |
| Qwen | 512 | 555.9 (549.4–562.4) | 564.5 (564.4–564.6) | 571.2 (567.4–575.0) | yes |
| Qwen | 2048 | 589.3 (584.9–593.6) | 594.1 (593.4–594.7) | 612.7 (612.4–613.0) | yes |
| Qwen | 6144 | 560.0 (558.8–561.1) | 561.3 (561.0–561.5) | 584.5 (584.3–584.7) | yes |

### Remaining stress failure

In a separate single-slot test, send 64, 80, 96, 112, 128, 160, 192,
224, 256, 320, 384, 448 and 512 input tokens in order. Use the report
prompts for 64 and 512 and prefixes of the 6144-token report elsewhere.
Generate 64 tokens per request. Repeat those lengths twice with eight
outputs and input IDs `1000 + (1301*i + 13*length + 17*j) % 8192`
for i = 1, 2 and zero-based position j.

One control process returned invalid token −1 for 28 successive
requests. In an instrumented build with the revised scaling, one of
156 requests still failed. Clearing partial half-precision projection
outputs also gave one failure in 156 requests. The isolated overwrite
test establishes one source of contamination. The trigger for the
first invalid token is unresolved.

### Ragged expanded projections on M2 Pro

On `12314d6c5`, a fresh single-slot server with the DeepSeek-V2-Lite-Chat
Q4_K_M weights returned HTTP 500 and sampler token −1 while prompt lengths
grew through the range between 256 and 512. The serving path reserves a
token to sample, so the first failure at 505 input tokens followed a
504-row prefill. The earlier wide feed-forward-only workaround also
failed on this workload. Instrumented failures sometimes contained
nonfinite values in the first layer's KV state.

For the compact batched DeepSeek geometry (width 2048, 16 heads, latent
rank 512, query width 128 plus 64 rotary channels), the M2 Pro recorder pads the private input
and result of an expanded half-precision matrix product to a multiple of
64 rows in this range. It zeroes the extra input rows and converts only
the logical result rows to float32. Attention, routing, KV and the output
head retain their original row counts. The observed behavior identifies
a geometry-dependent MPS failure; it does not identify a driver-internal
cause.

Use the same [checkpoint](#trained-model-checks) on a 19-core M2 Pro with
Go 1.27.5. Run the test binary in baseline, candidate, candidate,
baseline order, each in a fresh process:

```sh
GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf \
  go test ./cmd/gollama -run '^TestMetalRaggedDeepSeekPrefill$' -count=1 -v
```

The test warms the server, sends 16 growing prefixes from a library-report
prompt, then repeats the sizes with synthetic token IDs. Each request
asks for three greedy tokens with the prompt cache and speculation off.
The first baseline process failed at 473 input tokens; its second process
completed. Both candidate processes and a third run with the final
layer-scoped marker completed every request. On a separate HTTP pilot
the baseline failed at 505 tokens and padding only the wide feed-forward
projections failed at 281. This is an intermittent correctness issue.

For a numerical control, open `NewBatchedMetalFromGGUF` with one slot
and `WithMetalKVPoolTokens(8192)`. Prefill a fresh sequence with the
first 256, 257, 281, 304, 352, 417, 473, 505, 511 or 512 IDs from the
6144-token report. Feed tokens 3, 5 and 7 after each prompt and download
the complete logits at each step. All 30 pairs of 102,400-entry vectors
were finite and bit-identical across the two builds.

## Short appends beyond the 16 MiB score limit (#2320)

On M2 Pro, the compact DeepSeek-V2-Lite F16 cache uses one float32 score
per query, head and visible key. Eight queries across 16 heads fit 32,768
keys in 16 MiB. On `7307eb462` a public `StepNLastInto` call with eight
report tokens after a 49,152-token cached prefix fell back to rectangular
attention and returned Metal recorder error `-4`. The command buffer
reported `Impacting Interactivity` (IOGPU code 14). The native server
completed the corresponding cached requests on the same machine.

The recorder now splits up to eight queries when a full score matrix
exceeds the cap and at least one query fits. At 49,160 visible keys
it computes the last five queries and then the first three. Each slice
reads the original prefix, sees only its causal keys and writes its own
output rows. Processing the largest slice first lets the earlier slice
reuse both the score and value-reduction buffers.

On the 19-core M2 Pro, restore the same 27-layer F16 cache from the
trained report prefix before each engine run. Query the native
`/v1/completions` endpoint with the prefix and nine additional report
or code tokens, temperature zero, one slot and four generated tokens.
The scheduler uses eight rows of cache-only prefill and evaluates the
last token for logits. Check the exact cached-token count on every
response. Each cell below contains two complete HTTP request times
in seconds, with process order reversed in the second comparison.

| Cached tokens | Suffix | Original seconds | Tiled seconds |
| ---: | --- | ---: | ---: |
| 32,768 | Report | 4.425, 4.340 | 0.342, 0.330 |
| 32,768 | Code | 4.318, 4.287 | 0.304, 0.281 |
| 49,152 | Report | 7.245, 6.533 | 0.590, 0.389 |
| 49,152 | Code | 7.163, 6.524 | 0.393, 0.355 |

The generated text matched across implementations and repetitions in
all four cases. For the direct decoder, compare every prompt logit row
and four teacher-forced continuation rows with a separate token-at-a-time
replay from the same cache. Across 168 full-vocabulary rows, all values
were finite, all top tokens agreed, minimum cosine was 0.997487 and
maximum total variation was 0.065872. Ninety rows came from histories
that exercised the new dispatch. At 32,768 cached tokens, the original
eight-row direct call also completed. All ten full-vocabulary rows from
its two suffixes matched the tiled top tokens, with minimum cosine
0.999995 and maximum total variation 0.001735.

Run `go test ./backend/metal -run '^TestMetalShortLatentScoreTiles$' -count=1`
to compare against a float64 causal attention calculation at both sides
of the score limit for two through eight queries. The test checks the
selected GPU dispatches and all output channels through 262,145 keys.

## Value projection at long prefixes

On the 19-core M2 Pro, the compact DeepSeek-V2-Lite cache stores 512 value
features and 64 rotary features per key, all in F16. After global softmax
the value product reads the first 512 features with a 576-element stride.
A SIMD group now computes 16 query/head rows by 32 features using eight
FP32 matrix accumulators. Four groups span 128 features. Each group walks
the keys in ascending order, so the kernel writes the final vector directly
and requires no partial-sum buffer.

In a single executable based on `41fcb2a66`, compare six SIMD tile shapes
against the MPS value product. Time the entire unprofiled attention call
through command completion, including score generation and softmax. For
each shape and implementation, discard one warmup, take the median of
three calls, then reverse the order and repeat. Each cell below is the
mean of those two medians. A zero in the score column selects the
ordinary 16 MiB recorder buffer. Other values give the number of queries
that fit in the dedicated buffer.

| Queries | Keys | Dedicated score rows | MPS (ms) | 16 × 32 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 6,144 | 0 | 23.65 | 26.47 |
| 32 | 32,769 | 32 | 9.92 | 12.85 |
| 31 | 49,183 | 31 | 31.79 | 17.54 |
| 128 | 49,280 | 21 | 239.39 | 66.96 |
| 32 | 65,536 | 0 | 524.48 | 80.73 |

All 70 comparisons produced identical output bits and preserved the
output guard. Reproduce the ordinary-buffer comparison with the following
command on both revisions. On the baseline, use the same benchmark driver
so both builds request full-key attention.

```sh
GOAI_BENCH_MLA_LONG=exact go test ./backend/metal -run '^$' \
  -bench '^BenchmarkMetalMLAAttention$/^rows32$/^keys(49152|65536)$' -benchtime=3x -count=3
```

In a second sweep at 32 queries, MPS took 24.23 ms at 40,960 keys
with a 32-query score buffer and 118.37 ms with the ordinary buffer.
The native value kernel took 13.41 and 35.31 ms respectively. At
33,792 keys with the larger buffer MPS still led, 10.71 to 11.01 ms.
The initial dispatch in #2360 selected full-key calls with at least
49,152 total keys on the measured compact M2 Pro path.
The explicit 2,048-key blocked reduction retains its own dispatch.

For the trained check, restore the same 49,152-token report prefix to
the parent and candidate, using Go 1.27.5, DeepSeek-V2-Lite-Chat
Q4_K_M and a 64 MiB decoder score allowance. Append report or held-out
code tokens. Time each synchronous `StepNLastInto` through the final
logits. The table gives the median and range across both suffixes and
two processes per build, run in baseline, candidate, candidate,
baseline order.

| New tokens | Previous seconds | Native seconds | Speedup |
| ---: | ---: | ---: | ---: |
| 32 | 1.783 (1.572–1.925) | 0.594 (0.584–0.641) | 3.00× |
| 128 | 6.745 (6.713–6.750) | 2.031 (2.030–2.059) | 3.32× |

Across appends of 9, 31, 32, 127 and 128 tokens on both suffixes,
all 50 distinct full-vocabulary vectors matched both the parent and
the archived trained reference byte for byte. Each case checks the
last prompt row and four teacher-forced continuation rows with
102,400 finite logits per row.

Using the same process order, send 128 new prompt tokens to the native
HTTP server, request four greedy output tokens and time the full loopback
response. All eight responses reported exactly 49,152 cached tokens and
the two texts matched on every repeat. Median request time fell from
6.764 s (6.761–6.765) to 2.164 s (2.131–2.191), a 3.13× speedup.
These measurements cover reuse of an existing prefix. The fresh-prompt
comparison against llama.cpp is recorded in the
[paired serving measurements](perf-notes-frontier-matrix.md).

With the optional score allowance set to zero, both decoders reported
no owned score buffer. In a separate parent-then-candidate pair, the
128-token report and code appends took 23.90 and 23.87 s on the parent,
and 5.96 and 5.95 s with the new kernel. The 32-token pair went from
6.48 s for both suffixes to 1.64 and 1.60 s. All 20 vocabulary rows
matched byte for byte.

As an independent operator check, compute causal attention in scalar
float64 for six query/head rows at each of three shapes: 31 × 49,183,
65 × 65,536 and 128 × 49,280. Use exactly representable random F16 cache
values and compare all 512 value channels in each row. Maximum absolute
error across the 9,216 comparisons was 1.83 × 10⁻⁷.

### Score and value dispatch at 40,960 keys

On `5b2154014`, replay the complete compact attention call on the 19-core
M2 Pro, switching the score and value products independently in the same
binary. Use four calls per cell, discard the first and take the median
of three. Reverse the order and average the two medians. At 32 queries
and 40,960 keys, the ordinary 16 MiB buffer fits six queries per tile.

| Score product | Value product | Attention ms |
| --- | --- | ---: |
| MPS | MPS | 116.02 |
| Native 32 × 32 | MPS | 106.86 |
| MPS | Native 16 × 32 | 34.29 |
| Native 32 × 32 | Native 16 × 32 | 25.47 |

Every output element matched across these four configurations. With a
dedicated 32-query score buffer the score product was already native;
switching the value product cut the same call from 23.72 to 13.40 ms.
At 512 queries and 6,144 keys, switching both products increased time
from 23.50 to 26.56 ms. The revised dispatch starts at 40,960 total
keys and requires room for at least four queries on the existing
full-key path. The ordinary, decoder-owned and borrowed workspaces
keep their previous capacities.

Restore the same 27-layer F16 cache built by processing 40,960 trained
report tokens in chunks of 512. Append 128 report or code tokens. Time
`StepNLastInto` through the final vocabulary row in parent, candidate,
candidate, parent process order, with model loading and cache restoration
outside the timer. The table gives median seconds across both inputs
and two processes per build.

| Dedicated score allowance | Parent (s) | Revised (s) | Speedup |
| --- | ---: | ---: | ---: |
| None | 12.475 | 2.982 | 4.18× |
| 64 MiB | 3.230 | 1.937 | 1.67× |
| Automatic (102,400,000 bytes) | 2.734 | 1.780 | 1.54× |

With 32- and 128-token appends, the final prompt logits and four fixed
continuation rows matched the parent bit for bit at every allowance
(60 full-vocabulary comparisons). In a one-slot paged HTTP server,
each request reported exactly 40,960 cached tokens, consumed 128 new
prompt tokens and generated four greedy tokens. At 64 MiB the median
complete response fell from 3.289 to 2.072 s. Both suffix texts matched
across all four processes.

Run the exact-path operator benchmark on both revisions with the same
test driver to check the dispatch boundary:

```sh
GOAI_BENCH_MLA_LONG=exact go test ./backend/metal -run '^$' \
  -bench '^BenchmarkMetalMLAAttention$/^rows32$/^keys(40959|40960|49152)$' -benchtime=3x -count=3
```

### Exact prefill beyond 65,536 keys

On `b19de2af7`, the ordinary 16 MiB score buffer fits four whole
queries at 65,536 keys and three at 65,537. For a compact M2 Pro
append with more than eight queries, falling below four selected the
rectangular kernel. That kernel computed the same query/key scores
for each of the four 128-channel slices of the value output.

The revised path scores eight heads per key load and visits up to
8,192 keys per block. It retains the rectangular kernel's four
independent partial sums. Each SIMD group processes 32 consecutive keys
at a time and the next group takes the next 32. Carry the running maximum,
probability mass and weighted values into the next block and combine the
four partials in their original order. This lets several heads share each
value load while keeping the reference's float32 accumulation order.

At most 24 query tokens fit in a tile. The score block, one rescaling
factor per 32 keys, and four copies of the running state together use
16,134,144 bytes for that tile. The allocation fits the recorder's
existing 16 MiB budget and needs no decoder-owned score buffer.
[Online softmax normalization](https://arxiv.org/abs/1805.02867)

| Queries × visible keys | Rectangular (ms) | Ordered blocks (ms) |
| --- | ---: | ---: |
| 9 × 65,545 | 355.38 | 13.50 |
| 31 × 65,567 | 1,202.16 | 47.40 |
| 9 × 131,072 | 717.14 | 26.58 |

These are synchronized attention calls on the 19-core M2 Pro with
no dedicated score allowance. Discard one warmup, average two calls,
reverse variant order and repeat. All output bits matched. Against a
separate scalar float64 calculation, the maximum absolute error on
six query/head rows × 512 channels at each of five shapes through
163,840 keys was 6.44 × 10⁻⁸.

Populate a 27-layer compact F16 cache from DeepSeek-V2-Lite-Chat
Q4_K_M in 512-token chunks and restore the same 65,536-token prefix
in each build. Time synchronous appends through the final vocabulary
row, then feed four fixed continuation tokens. Medians below include
a report and a code suffix and two fresh processes per build in
reversed order. Loading the checkpoint and constructing the prefix
are outside the timer.

| New tokens | Rectangular (s) | Ordered blocks (s) |
| ---: | ---: | ---: |
| 9 | 9.661 | 0.411 |
| 32 | 33.642 | 1.394 |

All 20 distinct full-vocabulary rows matched the parent byte for byte.
Another candidate used the existing matrix score and value products
with the automatic 128 MiB score allowance. Its 32-token median was
0.926 s, but one of the 20 rows exceeded the 0.10 total variation
threshold (0.112). Keep the ordered reduction on the default path.

For the serving check, restore the same prefix into a one-slot paged
server and send 10 or 32 new tokens with four greedy outputs. All 16
requests reported exactly 65,536 cached tokens and the two texts per
length matched in both builds and repetitions. With the optional
decoder score allowance set to zero, median complete response time was
16.644 → 0.876 s for 10 new tokens and
32.668 → 1.565 s for 32.

To isolate the role of the matrix units, keep the ordered score and
softmax stages and substitute a matrix-unit value product inside each
of the four partial reductions. Three fragment shapes preserved every
tested output bit. At 31 queries and 65,567 keys the best took 78.49 ms
for the whole attention call, versus 47.33 ms with the shipped value
kernel in the same process. The earlier full matrix variant changed
several operations and cannot by itself locate the source of logit drift.

For an independent comparison, load the same GGUF in llama.cpp b13435
and prefill the same 65,536 report IDs in 512-row chunks. Use Metal
FlashAttention and a 66,048-token context. Restore the prefix by removing
only the appended tokens between measurements. Repeat the two suffixes
in reverse order. The table gives median time through the final vocabulary
row; it excludes prefix construction and subsequent decode.

| Append | GoAI compact F16 | llama.cpp reconstructed Q8_0 K/V |
| ---: | ---: | ---: |
| 9 tokens | 0.411 s | 0.384 s |
| 32 tokens | 1.394 s | 0.568 s |

The peer reserved 9,251.72 MiB for KV. GoAI's 65,536 populated
latent rows occupied 1,944 MiB across 27 layers in its 67,584-token
context. These are different cache representations. Both GoAI revisions
matched llama.cpp on 20/20 top tokens. For both, 18/20 rows passed
cosine ≥0.995 and total variation ≤0.10. Minimum cosine was 0.99863
and maximum TV was 0.10686. The faster matrix experiment's highest TV
against the peer was 0.11074.

Check attention placement separately from weight placement. A trial
with Q8_0 keys and F16 values reported 28/28 layers on GPU, yet the
Metal backend rejects unlike cache types for FlashAttention. It reserved
a 548 MiB CPU compute buffer and split the graph 56 ways. Discard its
timings. Matching Q8_0 types reduced this to two splits, and the log
identified the Metal Q8 cache conversion and 192-by-128 attention kernels.
[llama.cpp Metal support check](https://github.com/ggml-org/llama.cpp/blob/b13435/ggml/src/ggml-metal/ggml-metal-device.m#L1920-L1938)

For the revised nine-token GoAI call, a separate profile recorded all
243 score dispatches and all 243 value dispatches with zero event
overflow and zero omitted MPS calls. They accounted for 168 and 161 ms
of labelled intervals respectively. The full command took 409 ms.
The 32-token profile overflowed by 188 events; use the unprofiled
elapsed times above for that shape.

Run the rectangular oracle and the synchronized operator benchmark on
the target device. Use the same benchmark driver on both revisions.

```sh
go test ./backend/metal -run '^TestMetalLongOrderedPrefill$' -count=1
GOAI_BENCH_MLA_LONG=exact go test ./backend/metal -run '^$' \
  -bench '^BenchmarkMetalMLAAttention$/^rows9$/^keys(65536|65537|131073)$' -benchtime=2x -count=2
```

## DeepSeek matrix products below 40,960 visible keys

On M2 Pro, the compact F16 cache stores 576 features per visible key. Each
query contributes 16 rows to the score and value matrices. Sweep the
total number of visible keys with the query count held fixed, then repeat
with a caller-owned score buffer. With 31 queries and 32,799 keys, the
ordinary 16 MiB buffer fits seven queries per tile. A caller-owned buffer
can fit all 31. The same kernel change improved the former from 21.36 to
17.93 ms and slowed the latter from 10.38 to 12.44 ms.

At 34,816 keys and 31 queries, the native kernels beat the parent at both capacities.
With ordinary scratch, replacing both products reduced the complete
attention call from 41.05 to 20.06 ms. With space for all 31 queries,
the corresponding times were 10.80 and 13.42 ms. The latter parent already
used native scores. Repeat with synthetic FP32 queries and the same F16 KV,
one warmup and three synchronized calls per arm. Reverse the order and
average the two medians. Compare every output channel.

| Queries | Visible keys | Score storage | Parent ms | Native scores only ms | Native values only ms | Both native ms |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 31 | 32,767 | Ordinary | 15.75 | 15.68 | 15.12 | 15.06 |
| 31 | 32,799 | Ordinary | 21.36 | 19.63 | 19.70 | 17.93 |
| 128 | 40,000 | Ordinary | 390.24 | 355.24 | 124.33 | 91.10 |

All four configurations produced identical bits. The dispatch now begins
at 34,816 visible keys on the existing M2 Pro whole-key path. At shorter
histories, expanding the F16 cache to FP32 before either or both matrix
products gave 24.01–24.39 ms against 23.89 ms for 511 queries and 6,143
keys. Explicit query tiles from 32 to 512 also gave no meaningful gain
there. The revised dispatch uses the existing F16 cache and score workspace.

Restore 39,936 genuine cached report tokens from DeepSeek-V2-Lite-Chat
Q4_K_M on a 19-core M2 Pro with 32 GiB and Go 1.27.5. Run a report and a
code suffix through synchronous `StepNLastInto`. For 32 and 128 new tokens,
run parent, candidate, candidate, parent in separate processes, reusing
the local checkpoint. The table gives median seconds across four calls per
cell. Prefix construction, snapshot restoration and subsequent decoding are
outside the timer.

| Extra score allowance | New tokens | Parent seconds | Candidate seconds | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 0 MiB | 32 | 3.126 | 0.857 | 3.65× |
| 0 MiB | 128 | 11.314 | 2.880 | 3.93× |
| 128 MiB | 32 | 0.705 | 0.522 | 1.35× |
| 128 MiB | 128 | 2.544 | 1.741 | 1.46× |

The prompt-end logits and four teacher-forced continuation rows matched
the parent byte for byte for both suffixes at 9, 31, 32, 127 and 128
new tokens, at both allowances (100 full-vocabulary comparisons). At the
32,768-token control prefix, another 20 rows matched. All values were finite.

For the serving check, restore the same KV bytes into the paged server.
Start a fresh process for each suffix **length**. In the pilot, a 129-token
request also matched 32 tokens from an earlier 33-token request. Exclude
that observation. With one slot and four greedy outputs, all 32 comparison
requests reported exactly 39,936 cached tokens. All corresponding response
texts matched. The table gives median complete HTTP response times across
two texts and two processes per arm in reversed order.

| Extra score allowance | Uncached request tokens | Parent seconds | Candidate seconds | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 0 MiB | 33 | 3.161 | 0.987 | 3.20× |
| 0 MiB | 129 | 11.145 | 2.996 | 3.72× |
| 128 MiB | 33 | 0.862 | 0.671 | 1.29× |
| 128 MiB | 129 | 2.640 | 1.852 | 1.43× |

Truncate each layer of the trained snapshot to 34,784 positions and
repeat the two suffixes with the 128 MiB allowance. This puts 31 and
32 new queries on opposite sides of the production switch. All 50
full-vocabulary rows across the five append widths matched the parent.

For an independent comparison, llama.cpp b13435 populated its own F16
KV cache from the identical 39,936 IDs, with FlashAttention and 28/28
layers on Metal. At each allowance, all 50 GoAI rows passed cosine ≥ 0.995
and softmax total variation ≤ 0.10 against llama.cpp. Minimum cosine was
0.99735 and maximum TV was 0.08748. Both GoAI revisions agreed with the
peer on 49/50 greedy choices. The peer's median direct 128-token append
was 0.893 s. Its cache layout and kernels differ from GoAI's compact path.

## Finite fresh DeepSeek prompts on M2 Pro

A prefill benchmark must inspect the logits before accepting the time. At
`2b88cce13`, 19 of 81 tested fresh widths between 32 and 513 returned
nonfinite logits in the direct DeepSeek-V2-Lite-Chat Q4_K_M decoder on
the 19-core M2 Pro. Run each width in a fresh process with the same report
token IDs, then run the widths in ascending and descending order on a
reused decoder. Allocations and the order of earlier calls affect which
failures appear.

Stop the recorder after the first layer's attention and download
intermediate buffers. At 96 queries the normalized input was finite, yet
147,456 of 294,912 query-projection values and 27,648 of 55,296 compressed
KV values were nonfinite. At 127 queries the projected query and the
73,152 captured F16 cache elements were all finite. The latent attention
result contained 258,048 nonfinite values, every other output channel in
the final 63 rows. Replacing the score product alone still failed at 127.
Replacing the value product alone rescued that case but failed at 33.
Substituting both attention products alone still failed at 111. These
observations isolate two sites where failures appeared. They leave the
internal MPS cause unresolved.

For compact DeepSeek prefill on M2 Pro, the direct and batched decoders
enable 64-row padding of the private half projection operands for uneven
batches above 32 and below 512 rows. The compact attention recorder uses
native score and value products on the final partial query tile through
512 visible keys. Both changes preserve the logical query and cache lengths.
The short attention regression checks all output channels against the
closed-form causal result, guards the output boundary and verifies the
dispatches in both tiles. The trained test also scores two subsequent
decode steps.

Before attributing timing to a new expert kernel, replay it inside the
decoder. Reversing the matrix operands kept every synthetic layer output
bit but increased 512-row block-one time from 15.30 to 19.40 ms.
A 64-row expert tile took 14.68 ms against 15.32 ms in a separate layer
sweep. The original decoder's nonfinite outputs invalidated the trained
timing comparison. The production change addresses the invalid outputs.

On the same report, the revised decoder produced finite output at all
81 widths in both sweep directions and in a new process for each of the
19 original failures. At the 62 widths with finite parent output, all
310 distinct prompt-end and teacher-forced continuation vectors matched
the parent bit for bit. On report, Go source and multilingual text, the
revised decoder matched all 270 vectors from the independently switched
padding/tail experiment. Against llama.cpp b13435 with the same GGUF,
F16 KV and FlashAttention, 268/270 rows passed cosine ≥ 0.995 and total
variation ≤ 0.10. Greedy choices agreed on 267/270. Both cosine misses
occurred on the multilingual input, at the fourth continuation after
129 prompt tokens and the final prompt position at 511.

A separate native half-operand kernel fused activation conversion and
output rounding into the dense product. All six register-tile layouts
tested produced the same trained output in the layout sweep. The 32×64
version improved some short timings, but only 266/270 rows passed the peer
distribution gates. The production fix retains the padded dense product.

## Match cache layout before comparing kernels

On the 19-core M2 Pro, the b13435 DeepSeek-V2-Lite graph for this GGUF
executed FlashAttention over 16 reconstructed heads with 192 key and
128 value features in F16. GoAI's default shares a 576-feature F16 cache
row across 16 heads and uses its first 512 features as the value. Read
the peer graph's operator, source types and dimensions in a separate
trace. The checkpoint name and the setting “F16 KV” describe both runs.
[DeepSeek attention graph](https://github.com/ggml-org/llama.cpp/blob/b13435/src/models/deepseek2.cpp#L534-L607)

Capture the actual layer-zero queries, visible cache and output. Replay
the complete causal attention operation with 511 queries and 6,143
visible keys. Execute each shape on both backends in reversed process
order, discarding two warmups and taking the median of ten completed
calls per process. GoAI reproduced the captured output exactly. GGML
consumed the same compact F16 bytes. For the reconstructed comparison,
convert GoAI's F32 cache to the peer's F16 storage before timing. The
standalone peer mask covers the same visible keys. A trial setting
`n_kv_max` to the logical key count selected a sparse vector kernel;
setting the dense hint to zero reproduced the live graph's block kernel.
Exclude the sparse trial from the comparison.

| Layer-zero attention | GoAI ms | GGML Metal ms |
| --- | ---: | ---: |
| Shared 576/512-feature compact cache | 23.8–24.0 | 41.5–41.6 |
| Reconstructed 192/128-feature heads | 14.9 | 11.3 |

The production-layout difference at this layer was about 12.6 ms.
Multiplying by 27 layers gives roughly 340 ms, similar in size to the
347 ms final-chunk gap. This extrapolation uses one layer and excludes
projection and scheduling differences. The matched expert measurements
independently put their difference near 24 ms for that chunk.
[Matched routed-layer measurements](perf-notes-grouped-experts.md#replay-the-same-routed-layer-in-two-runtimes-2320)

### Price conversion and retention separately

One experiment kept GoAI's compact F16 cache for decode and reconstructed
per-head keys and values for prefill. It unpacked the latent, multiplied by
the dequantized projections, appended the rotary band, and ran rectangular
attention. Include this work in `StepNLastInto` timing. Compare rebuilding
the entire visible prefix in each layer of each chunk against retaining the
expanded rows across calls in a single sequence. This tests the same
distinction between compute and KV traffic described in the
[vLLM MLA implementation notes](https://docs.vllm.ai/en/v0.12.0/api/vllm/v1/attention/backends/mla/common/#mla-common-components).

For the 6,144-token report the compact control took 11.12–11.15 s.
Rebuilding F32 rows each time took 10.29–10.30 s. Retaining them took
9.33–9.34 s. With F16 reconstructed rows the respective times were
10.10–10.11 s and 9.22–9.23 s. The retained F16 trial reserved an
additional 1.58 GiB for 6,144 rows in 27 layers, plus 216 MiB of
reconstruction weights. All four trials changed the fourth teacher-forced
continuation's greedy choice at 6,144 versus the compact parent. The
single-sequence experiment did not exercise page sharing or cache restore.
The compact representation remains the server default.

A separate eight-part key reduction on GoAI's existing reconstructed F32
decoder reduced the 6,144-token report from about 9.34 to 8.83 s. Across
240 append and continuation rows it met the cosine and total-variation
gates against the unsplit control. Across consecutive chunks of a fresh
report, however, one continuation reached 0.230 total variation and the
next changed its greedy choice. Testing isolated appends alone missed the
accumulated effect. The default reduction stays in key order.

### Reconstruction work and storage at 24,576 tokens

For issue #2320, separate the cost of retaining expanded keys and values
from the cost of reconstructing them for each chunk. On the M2 Pro,
process 24,575 report IDs in chunks of at most 512, reserving the last
input token for the logits check. Across 27 layers, compact attention
does about 283.87 trillion floating-point operations on the logical causal
pairs. Per-head reconstruction reduces this to 83.49 trillion. Count each
multiply-add as two operations and exclude padding and softmax. Projecting
each token once adds 2.78 trillion operations. Rebuilding the whole visible
prefix for each chunk projects 602,111 rows per layer and adds 68.19 trillion.

Use Go 1.27.5, DeepSeek-V2-Lite-Chat Q4_K_M and a 25,088-token context.
Warm each process on 96 tokens and four fixed decode steps. Process prompts
of 512, 6,144 and 24,576 tokens from position zero. The long input repeats
the 6,144-token report IDs four times. Each timed interval ends after
retrieving the last vocabulary row of the final prefill chunk. The table
gives direct decoder wall time. Ranges span two fresh processes per
implementation. The compact and fully retained runs reversed order on
repeat. The public full-cache mode and the fastest streamed tile were
repeated after screening. A single time denotes one run. The allocation column
is the device's reported allocation after the prompt and four continuation
steps. Temporary live storage during a command can be higher.

| Implementation | 6,144 tokens, s | 24,576 tokens, s | Metal allocation after continuation, GiB |
| --- | ---: | ---: | ---: |
| Compact F16 | 11.06–11.07 | 102.17–102.26 | 12.18 |
| Public reconstructed F32 | 9.42–9.44 | 68.15–68.20 | 24.26 |
| Retain all 27 layers | 9.25–9.27 | 66.90–66.95 | 18.72 |
| Retain first nine layers, compact elsewhere | 10.52 | 89.83 | 14.37 |
| Rebuild all visible rows | 10.11 | 82.03 | 12.44 |
| Rebuild in 2,048-row tiles | 10.12 | 82.11 | 12.43 |
| Rebuild in 2,048-row tiles with F16 operands | 10.15 | 81.24 | 12.53 |
| Stream projection and attention, 2,048 rows | 10.12 | 77.90 | 12.42 |
| Stream projection and attention, 512 rows | 9.97–9.98 | 76.23–76.28 | 12.39 |
| llama.cpp b13435, F16 KV | 8.99 | 58.36 | — |

The retained trial allocates 6.33 GiB for a second F16 representation
of 24,576 tokens at all 27 layers, plus 216 MiB of projection weights.
The library keeps the compact cache for decode in this experiment. The
first-nine-layers arm applies the same representation to those layers
and uses ordinary compact attention elsewhere.

At the longest chunk, reconstructing all rows uses 432 MiB for widened
latents and the joined F32 projection. A 2,048-row tile caps those two
buffers at 36 MiB. Both implementations still materialize up to 240 MiB
of reconstructed F16 keys and values before attention. This distinction
matters when estimating the maximum live allocation. The half-operand
trial reads directly from the compact F16 rows and writes an F16
projection. The diagnostic keeps the F32 weights used to initialize its
F16 copy.

The streamed trial consumes each block of expanded K/V before reusing
its storage. Carry each query/head row's unnormalized F32 value vector,
peak and softmax mass across blocks and normalize on the final block.
For 512 queries, the statistics use 64 KiB. At 2,048 reconstructed rows,
the projection and K/V intermediates together use 56 MiB. At 512 rows
they use 14 MiB. Both streamed variants reproduced every bit of the 15
full vocabulary vectors from the fully retained trial. The named buffer
sizes exclude queries, outputs and the reconstruction weights.
vLLM also reconstructs bounded spans of compressed context during prefill.
[vLLM MLA implementation](https://docs.vllm.ai/en/v0.32.0/api/vllm/model_executor/layers/attention/mla_attention/).

The public reconstructed F32 row uses
`gpu.NewMetalFromGGUF(raw, 25088, gpu.WithFullMetalGGUFKV())` and
the existing working-set check. The compact and public full-cache arms
agreed with llama.cpp on all 15 greedy choices across these three prompts
and four teacher-forced continuation steps per prompt. Each passed both
distribution gates (cosine ≥ 0.995 and softmax total variation ≤ 0.10)
on 14/15 rows. The public full-cache arm's maximum variation against
llama.cpp was 0.23006.

The fully retained trial passed both peer distribution gates on 15/15
rows and agreed on 14/15 greedy choices. After the 6,144-token report,
its fourth continuation chose token 21 ahead of token 24 by 0.0423
logit units. The compact parent and llama.cpp chose token 24, by 0.0252
and 0.2640 respectively. Retaining only the first nine layers produced
the same ordering at that position. Rebuilding the F32 projection in
one matrix or in 2,048-row tiles reproduced all 15 retained vectors
byte for byte. Using F16 operands changed those vectors.

These trials cover monotonic prefill with one sequence at a time. The
experimental layouts would also need budget accounting and checks on shared
pages, prefix restoration and concurrent slots before use in the server.

### One query tile for 33–63 reconstructed rows

With `gpu.WithFullMetalGGUFKV()`, the M2 Pro rectangular attention
kernel formerly launched two 32-row query tiles for a 33–63-token append.
Each tile read the retained keys and values for its head. With at least
1,024 cached tokens, one 64-row tile now covers the append. Each real row
visits the same keys in the same order. No partial-sum buffer is needed.
The separate 8–32-row path retains its existing eight-way split.

Use the same trained checkpoint and exact report prefix. Restore each
suffix position by writing from that absolute offset, then feed four
teacher-forced continuation IDs. Measure the public synchronous
`StepNLastInto` call through its final logits. The table gives median
milliseconds across report and code suffixes and two fresh processes per
build in parent, candidate, candidate, parent order. Prefix construction
and continuation steps are outside the timer.

| Cached tokens | New tokens | Parent ms | Candidate ms |
| ---: | ---: | ---: | ---: |
| 1,023 | 48 | 154.2 | 154.5 |
| 1,024 | 48 | 155.1 | 151.7 |
| 6,144 | 48 | 215.3 | 196.4 |
| 12,288 | 33 | 287.4 | 251.5 |
| 12,288 | 48 | 289.8 | 253.0 |
| 12,288 | 63 | 311.9 | 275.6 |

All 280 complete vocabulary rows matched the parent bit for bit at
31, 32, 33, 48, 63, 64 and 65 queries across the four prefix depths.
In an independent 12,288-token comparison covering eight append widths,
both GoAI arms agreed with llama.cpp b13435 on all 80 greedy choices.
78/80 rows passed cosine ≥ 0.995 and softmax total variation ≤ 0.10
against the peer. The two peer differences were present on the parent.

```sh
GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf \
  go test ./nlp/gpu -run '^$' \
  -bench '^BenchmarkDeepSeekMetalReconstructedAppend$/prefix6144/rows(32|33|48|63|64)$' \
  -benchtime=4x -count=4
```

## Shared scores for short compact prefill

At `a4f03d045` the default DeepSeek-V2-Lite compact F16 decoder used
rectangular attention for 9–31 query rows with fewer than 512 visible
keys. Four threadgroups covered the 512 value channels. Each recomputed
the same dot of 576 query and key features. At 31 queries and 511 keys
that meant 984,064 dots for 246,016 distinct scores.

On the 19-core M2 Pro, reuse the ordered score, softmax and value kernels
for these short batches. The scorer shares a key load across eight
heads. The value kernel reuses each load across four heads. Preserve the
float4 dot order, each 32-key block's normalization, and the final merge
of the reference's one to four SIMD groups. A fresh nine-token prompt
therefore retains the reduction order required by the short-prompt
safeguard. Round scratch capacity to a multiple of 32 keys and reserve
carry vectors only for a multi-block history. The largest short shape
requests 1,063,424 bytes of recorder scratch.

Measure a complete attention call, including synchronization. Exclude one
warmup, take the median of seven calls per arm and repeat in reverse
order. At 31 queries and 511 keys on this machine, the rectangular
reference took 8.42 ms. Computing ordered scores once and feeding them
to the original value loop took 1.28 ms. Sharing the value loads as well
took 0.53 ms. Both substitutions reproduced every float32 output bit.
MPS took 0.34 ms and changed 240,146 of the 253,952 output elements.

For the trained check, start separate processes in parent, candidate,
candidate, parent order. Restore the same absolute prefix for each suffix,
then time `StepNLastInto` through the final vocabulary logits. The table
gives median milliseconds across three token histories and two processes
per build. Prefix construction and the four teacher-forced continuation
steps are outside the timer.

| Cached tokens | New tokens | Parent ms | Candidate ms | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 9 | 63.1 | 62.7 | 1.01× |
| 0 | 31 | 164.8 | 158.3 | 1.04× |
| 256 | 16 | 149.8 | 90.8 | 1.65× |
| 256 | 31 | 284.4 | 162.0 | 1.76× |
| 480 | 9 | 126.3 | 64.4 | 1.96× |
| 480 | 16 | 203.8 | 93.5 | 2.18× |
| 480 | 31 | 378.6 | 166.8 | 2.27× |
| 512 | 31 | 161.2 | 160.5 | 1.00× |

Across eight prefix depths and six append widths, all 720 complete
vocabulary rows matched the parent bit for bit. Against llama.cpp
b13435 on the same GGUF, 534/540 rows passed cosine ≥ 0.995 and softmax
total variation ≤ 0.10. Both GoAI revisions agreed with the peer on
532/540 greedy choices. The peer built its own prefix from the same
integer IDs with F16 KV and FlashAttention.

For the HTTP check, prime a normal one-slot server, start each suffix
with a distinct token, and require the exact cached-token count on every
response. Run parent, candidate, llama.cpp and the reverse order. Time
the complete loopback response for four greedy outputs. Each cell gives
the median over report and code suffixes in two fresh server processes.

| Cached tokens | New request tokens | Parent ms | Candidate ms | llama.cpp ms |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 24 | 183.0 | 179.4 | 193.8 |
| 256 | 24 | 273.1 | 183.6 | 196.8 |
| 480 | 10 | 231.0 | 124.2 | 116.7 |
| 480 | 17 | 256.9 | 151.0 | 166.7 |
| 480 | 24 | 343.9 | 185.1 | 198.2 |
| 480 | 32 | 218.9 | 217.2 | 181.2 |

All 72 candidate response texts matched the parent. Logical request size
and physical attention width can differ because the server holds the final
token for sampling and pads its compact window. Keep the 32-new-token
request as a boundary control.

```sh
go test ./backend/metal -run '^TestMetal(Short|Long)OrderedPrefill$' -count=1
go test ./backend/metal -run '^$' \
  -bench '^BenchmarkMetalMLAAttention$/rows(9|16|31)$/keys(511|512)$' -benchtime=32x -count=4
```

## Avoid the F32 compact prefill fallback

At `319a5f25a`, the shared F32 latent cache selected with
`gpu.WithFloatLatentMetalGGUFKV()` used rectangular attention below
32 query rows or when fewer than 16 queries fit in the score workspace.
For 16 heads and 16 MiB of float32 scores, 16,384 keys fit exactly
16 queries. One more key drops capacity to 15. Holding the query count
at 32 exposes the switch. On a 19-core M2 Pro, the complete attention
call took 5.27 ms at 16,384 keys and 325 ms at 16,385 keys.

The fallback calculated each 576-feature query/key dot four times to
produce 512 value channels. Use the existing ordered score, softmax and
value stages for the F32 shapes that reached this fallback. Specialize
the two cache readers on the stored element type. Both operate on the
original F32 data, share the scores across value slices and keep the
rectangular kernel's reduction order. The command still owns its scratch
and the explicit workspace remains bounded at 16 MiB.

Hold the synthetic F32 query and cache tensors fixed per shape. Warm
each pipeline once, measure the median of three complete synchronized
calls, reverse the order and average the two medians. At 32 queries and
16,385 keys the ordered call took 14.92 ms with every output bit matching
the parent. An MPS matrix-product trial took 7.35 ms but changed the
output bits. With 31 queries and 6,144 keys the parent took 114.22 ms and
the ordered path took 5.24 ms. Separate K and V storage selects the
original rectangular kernel for the regression oracle. Copy the value
columns from the F32 cache so that it covers values beyond F16 precision.

For the trained check, load DeepSeek-V2-Lite-Chat Q4_K_M with Go 1.27.5.
Build a 16,384-token compact F32 prefix in 512-row chunks. Restore the
corresponding bytes from each of the 27 layers in each process. Time the
synchronous `StepNLastInto` call through its final vocabulary row. The
table gives median seconds from report and Go-source suffixes with process
order reversed between runs. Prefix construction, snapshot transfer and
four subsequent teacher-forced decode steps are outside the append timer.

| Cached tokens | New tokens | Parent seconds | Candidate seconds | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 31 | 0.166 | 0.159 | 1.05× |
| 256 | 31 | 0.290 | 0.164 | 1.76× |
| 512 | 31 | 0.416 | 0.169 | 2.46× |
| 6,144 | 31 | 3.249 | 0.300 | 10.83× |
| 16,352 | 32 | 0.265 | 0.261 | 1.01× |
| 16,352 | 33 | 9.212 | 0.554 | 16.63× |
| 16,384 | 9 | 2.572 | 0.167 | 15.43× |
| 16,384 | 32 | 8.932 | 0.522 | 17.10× |

Across seven prefix depths and 52 trained histories, all 260 full-vocabulary
rows were finite and matched the parent byte for byte. The faster MPS trial
matched all 260 greedy choices, yet changed 150 full vectors. Its maximum
softmax total variation against the parent was 0.06583. The shipped path
retains the original logits at the crossover.

```sh
go test ./backend/metal -run '^TestMetal(Float|Short|Long)OrderedPrefill$' -count=1
GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf \
  go test ./nlp/gpu -run '^$' \
  -bench '^BenchmarkDeepSeekMetalFloatLatentAppend$/prefix16352/rows(32|33)$' -benchtime=2x -count=2
```

## Reusing expert storage during fresh prefill

On a 19-core M2 Pro, the ordinary 16 MiB buffer fits 32 queries at
8,192 visible keys, 16 at 16,384, and eight at 32,768. Fresh 512-token
prefill chunks cross all three capacities. With 511 queries and 32,767
visible keys, the parent needed 64 score/value product pairs per layer.

Hold the F16 cache and F32 queries fixed and vary query tile size,
score implementation and value implementation separately. In one
executable, warm each configuration, take the median of three calls
through GPU completion, then reverse the order and average the two
medians. Compare every F32 output bit with the ordinary tile result.
The table reports full attention time in milliseconds. The 32-query
experiments supply enough scratch even when the ordinary tile is smaller.

| Queries × keys | Ordinary tile, MPS | 32 queries, MPS | 32 queries, native scores and MPS values |
| --- | ---: | ---: | ---: |
| 511 × 12,287 | 59.24 | 49.00 | 50.64 |
| 512 × 16,384 | 76.23 | 67.17 | 68.53 |
| 511 × 24,575 | 156.72 | 104.60 | 105.97 |
| 511 × 32,767 | 244.06 | 142.14 | 143.47 |

The wider tile reduces repeated reads of the same cache. GoAI already
has a native score kernel for wide tiles that writes finite scores
from finite inputs on this GPU. Use it with MPS values. From 12,288 through
32,768 visible keys, take the existing workspace when it fits the
entire target of up to 32 queries or at least twice as many queries
as the ordinary tile. The production decoder can borrow scratch
allocated earlier in the same command by the routed expert layers.
This requires no additional decoder reservation.

For the full-model check, load DeepSeek-V2-Lite-Chat Q4_K_M under
Go 1.27.5. Warm each decoder, then start the same report at position
zero and process 32,768 tokens in 512-row chunks. Retrieve and hash each
chunk's full 102,400-entry vocabulary row. The cumulative wall times
include those reads, with one fresh process per build in parent then
candidate order. All 64 rows matched byte for byte.

| Fresh tokens processed | Parent seconds | Borrowing enabled, seconds |
| ---: | ---: | ---: |
| 6,144 | 11.02 | 11.02 |
| 16,384 | 50.83 | 48.82 |
| 24,576 | 113.75 | 98.91 |
| 32,768 | 213.12 | 171.10 |

Run the trained append benchmark to time the final chunk on its own.

```sh
GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf \
  go test ./nlp/gpu -run '^$' \
  -bench '^BenchmarkDeepSeekMetalLongPrefill$/prefix32256/rows(511|512)$' -benchtime=2x
```

## Finite value products in medium-context paged prefill

On a 19-core M2 Pro, the native server returned sampler token −1 for a
24,576-token DeepSeek-V2-Lite-Chat Q4_K_M prompt in two processes on
each of 731a0c2c and 05a67607. Use one slot, a 25,088-token context,
the default F16 cache and eight greedy outputs. Run a 96-token warmup,
then 64-, 512-, 2,048- and 6,144-token reports, followed by four
repetitions of the 6,144-token input IDs as a single fresh request.
llama.cpp b13435 completed both repetitions.

Scan the new F16 KV rows after each synchronous prefill chunk in the
warmed server. The first nonfinite entry was at token 8,192 in layer 1.
In a separate run, stop after layer 0 on the 512-row chunk ending at
8,704. All 4,718,592 prepared query elements and all 5,013,504 visible
cache elements were finite. The latent output contained 729,088 NaNs in
the even value columns of the first 178 token rows. On a fresh recorder,
all tested implementations produced identical finite results on those
same operand bytes, including with a poisoned destination.

Replay the request through the server with individual substitutions.
Keeping MPS values and substituting the native scorer still failed at
the original position. Native values produced eight tokens at 8,705
and 24,576 inputs. Substituting native values only when the visible
key count was uneven modulo eight moved the first failure to token
8,256. Testing key alignment modulo 16 alone moved it to token 21,632.

For compact F16 full-key attention at 8,193–32,768 visible keys, keep
MPS values when the tile's query count and visible key count are both
multiples of 16. Use the existing native value product otherwise. This
tests the physical dimensions of each tile, including the final one.
With the revised uninstrumented server the 24,576-token request produced
the same eight tokens as llama.cpp. Run the trained regression with

```sh
GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf \
  go test ./cmd/gollama -run '^TestMetalLongDeepSeekPrefill$' -count=1 -v
```

## Short F32 appends at the score limit

On Apple M2 Pro, the compact F32 cache uses a 16 MiB buffer for
float32 scores. Eight queries across 16 heads fit 32,768 keys. Seven
fit 37,449. One more visible key sends the short append to rectangular
attention on 2fa4b494. Each of four 128-channel value slices then
recomputes the 576-feature query/key dot.

Use ordered key blocks when the scores for the short append exceed
the cap. Preserve the rectangular kernel's floating-point order:
eight SIMD groups rotate through 32-key blocks for fewer than eight
queries, and four do so for eight queries. Reserve a running maximum,
mass and weighted value for each group. On the final block merge those
partials in ascending group order.

For an operator comparison, fix all F32 cache and query bytes and time
a complete Metal call through command completion. Discard a warmup,
take the median of three calls, reverse arm order and repeat. At eight
queries and 32,769 keys, rectangular attention took 172.25 ms and
ordered blocks took 7.36 ms. At seven queries and 37,450 keys the times
were 180.44 and 7.74 ms. Every output bit matched at both shapes.
Slicing queries to fit the ordinary score and split-value products took
7.49 and 7.61 ms, and changed 63,510 and 54,789 output values.

A second sweep tested one, two, four and eight heads per value
threadgroup and key blocks of 2,048, 8,192, 16,384 and 32,768.
Keep four heads and 8,192 keys. This pair gave the lowest median at the
seven- and eight-query crossovers. All sixteen variants reproduced the
reference bits. At two queries and 131,073 keys, two heads and 32,768
keys took 10.80 ms versus 11.38 ms for the shared choice.

Using Go 1.27.5 and DeepSeek-V2-Lite-Chat Q4_K_M, populate 37,888
trained tokens in 512-row chunks with `WithFloatLatentMetalGGUFKV()`.
Restore each layer's F32 bytes through the requested prefix length.
Time `StepNLastInto` through the final vocabulary row, excluding
model loading, restoration and subsequent decode. Each cell below is the
median of four measurements, with report and source-code suffixes and
reversed parent/candidate process order.

| Cached tokens | New tokens | Parent seconds | Ordered seconds | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 32,760 | 8 | 0.218 | 0.217 | 1.00× |
| 32,761 | 8 | 4.682 | 0.243 | 19.25× |
| 37,442 | 7 | 0.218 | 0.216 | 1.01× |
| 37,443 | 7 | 4.924 | 0.246 | 20.02× |
| 37,888 | 6 | 0.186 | 0.186 | 1.00× |
| 37,888 | 7 | 4.988 | 0.248 | 20.12× |
| 37,888 | 8 | 5.448 | 0.271 | 20.13× |

Across eight prefix depths and 46 append histories, all 230 full-vocabulary
rows were finite and bit-identical to the parent. The checks include the
prompt-end logits and four teacher-forced continuation rows per history.
The query-sliced alternative changed 60 of those vectors. It retained every
greedy choice, with maximum softmax total variation of 0.05878.
The timings above apply to an already populated compact F32 cache. On
a fresh 32,776-token prompt with the same cache type, the final eight-row
chunk fell from 4.698 to 0.292 s. The entire prompt took 382.772 s on the
parent and 378.496 s with ordered blocks, measured once per build in
candidate then parent order. The prompt-end and four continuation
vectors matched the restored-prefix experiment byte for byte.

```sh
go test ./backend/metal -run '^TestMetalFloatOrderedPrefill$' -count=1
GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf \
  go test ./nlp/gpu -run '^$' \
  -bench '^BenchmarkDeepSeekMetalFloatLatentAppend$/prefix32761/rows8$' -benchtime=2x
```

## Reconstructed binary16 cache for DeepSeek-V2

Select the reconstructed binary16 layout with
`gpu.NewMetalFromGGUF(raw, limit, gpu.WithFullF16MetalGGUFKV())`.
The decoder reconstructs K/V once as it appends each token. It rounds
the assembled per-head keys and values to F16 on write, after rotating
the shared key tail. Query projections and attention accumulators use F32.
The working-set check charges two bytes for each reconstructed component.
For DeepSeek-V2-Lite that is 276,480 KV bytes per token across 27 layers.
The default compact cache uses 31,104 bytes per token.

Measure prefill and subsequent decode on the same loaded decoder. On
the 19-core M2 Pro, use Go 1.27.5, DeepSeek-V2-Lite-Chat Q4_K_M and a
25,088-token context. Warm with 96 inputs and four decode steps. For
each request, hold back the final prompt token, prefill in chunks of at
most 512, and read the complete final vocabulary row of each chunk.
Then feed the held token and seven fixed IDs, reading the vocabulary
after each step. The 24,576-token input repeats the 6,144-token report
four times. The two established GoAI layouts give medians from two
processes. The new F16 row is one final-build process. The llama.cpp
b13435 reference ran once with full Metal offload, F16 KV,
FlashAttention and the same physical inputs. Allocation is the Metal
device count after the continuations.

| Layout | Prefill, s | Continuation, ms/token | Allocated GiB |
| --- | ---: | ---: | ---: |
| GoAI compact F16 | 102.56 | 25.41 | 12.18 |
| GoAI reconstructed F32 | 68.27 | 157.91 | 24.26 |
| GoAI reconstructed F16 | 61.81 | 52.24 | 17.80 |
| llama.cpp reconstructed F16 | 58.43 | 49.28 | — |

The storage and kernel changes have separate effects. With the new F16
cache, the original 64-row prefill tile and scalar rectangular attention
for short appends, the 24,576-token prefill took 66.90 s and the following
steps took a median 141.11 ms. For one through eight queries after at least 4,096 cached
tokens, one SIMD group now computes an eight-query by eight-key tile
in registers and writes its value partial, peak and mass. A second
dispatch merges partitions. Each partition targets 256 keys. The existing limit on
partial storage still applies.

At one query and 24,576 keys, a synchronized F16 attention call took
5.09 ms with rectangular attention and 1.66 ms with the register
kernel. At seven queries and 24,583 keys it took 13.29 and 1.78 ms.
Sweep query count, visible keys, cache dtype and keys per partition
independently. Compare a staged matrix tile, vector loads with several
lanes per key, and precomputing the scalar scores. Record the full
attention call including the merge. For one query the lane-based
alternative took 1.58 ms, but it reread K/V per query and took over
4 ms at seven. The register kernel reuses each load across the queries.
[llama.cpp Metal tuning methodology](https://github.com/ggml-org/llama.cpp/blob/b13435/tools/tuning/README.md)

An initial trial started partitioning at 1,024 cached tokens. On a
two-token source-code append at that boundary, its prompt distribution
differed from the scalar F16 reduction by 0.1240 total variation and a
later greedy choice differed. The trial was closer to llama.cpp at both
positions. Keep the existing reduction at this depth, where the complete
two-token append saved about 5 ms. Test the final 4,096-token cutoff with
two suffixes and widths 1, 2, 7 and 8 at 11 prefix depths, including one
token either side of the cutoff. All 440 prompt-end and teacher-forced
vocabulary rows met both distribution gates against scalar F16 and had
the same top token. The worst total variation was 0.00217.

For larger prompts, test the query tile height independently of the
precision used inside threadgroup memory. At 512 queries and 24,576 keys,
the 64-row tile took 60.84 ms with F32 staging and 60.90 ms with F16.
The 32-row tile took 82.84 ms with F32 staging and 52.79 ms with F16.
All four produced identical output bits with a 32-key tile. At 128
queries and the same key count, switching to the smaller F16 tile
increased time from 15.80 to 21.37 ms. Select the 32-row F16 tile for
321–512 queries and at least 4,096 visible keys on the M2 Pro. This
uses 13.5 KiB of threadgroup storage for the 192-feature key tile. A separate scalar float64 oracle checked all
128 value channels at three query/head rows for eight shapes. The
largest absolute error was 2.84 × 10⁻⁷.

Across seven report and source-code histories, check the last prefill
vector and eight teacher-forced continuation vectors. All 63 F16
vectors met cosine ≥ 0.995 and softmax total variation ≤ 0.10 against
compact GoAI. Against llama.cpp, 62 passed both distribution gates
and 61 had the same greedy choice. The original short reduction on
the same reconstructed F16 bytes had the same threshold and greedy
misses. Against that reduction the register path matched all 63
greedy choices. Both established GoAI layouts reproduced their parent
vectors byte for byte.

```sh
GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf \
  go test ./nlp/gpu -run '^$' \
  -bench '^BenchmarkDeepSeekMetalReconstructedF16Append$/prefix24576/rows(1|7|8)$' -benchtime=2x
```

## Streaming per-head K/V during compact prefill

On a 19-core M2 Pro, the compact DeepSeek-V2-Lite cache holds 576 F16
values per layer and token. For a large append, reconstructing per-head
keys and values makes the attention products narrower. The fast mode reads
512 keys at a time, consuming the tile before overwriting it. Each query
carries an FP32 maximum, exponential sum and unnormalized output across
tiles. The final tile normalizes the output. Each command reuses up to
5,308,416 bytes of explicit workspace for the tile and softmax statistics.
The output accumulator uses the ordinary output buffer. The serving plan
still reports 30.4 KiB of KV per token across 27 layers.

Unsloth's Llama inference code writes projections into the buffers that
consume them. Here the same placement principle lets the projection kernel
write F16 K/V directly in the layout consumed by rectangular attention,
using the decoder's existing FP32 weights in their two different
orientations. [Unsloth Llama inference](https://github.com/unslothai/unsloth/blob/bce421a83cf38755f7ff3e1bbf84061a189ed239/unsloth/models/llama.py)

With Go 1.27.5, DeepSeek-V2-Lite-Chat Q4_K_M used one slot, 25,088 context,
512-token chunks and a warm model. Each request disabled prompt reuse and
generated eight greedy tokens. The table shows median seconds to first text
with the range of two fresh processes. GoAI used fast cached attention in
both builds. Every eight-token text digest matched across the three engines.

| Prompt tokens | Parent `f50c2e140` | Streamed K/V | llama.cpp b13435 F16 |
| ---: | ---: | ---: | ---: |
| 64 | 0.189 (0.189–0.189) | 0.183 (0.183–0.184) | 0.172 (0.172–0.172) |
| 512 | 0.652 (0.651–0.652) | 0.648 (0.648–0.649) | 0.617 (0.616–0.618) |
| 2,048 | 2.822 (2.815–2.829) | 2.820 (2.815–2.825) | 2.611 (2.611–2.612) |
| 6,144 | 10.902 (10.890–10.913) | 10.557 (10.152–10.962) | 9.150 (9.142–9.158) |
| 24,576 | 109.345 (109.212–109.479) | 78.129 (78.068–78.189) | 60.891 (60.866–60.916) |

The 24,576-token input repeats the 6,144-token report four times. Median
time to first text fell by 28.5% at that length. At 6,144 tokens the two
candidate runs straddled the parent times.

An MPS prototype repacked the two weights into one FP32 matrix, widened the
latent tile and split the projected output. It reached 74.54 seconds once
at 24,576 tokens and needed 15.063 MiB of explicit scratch. The native
projection uses one third of that scratch and took 3.5 seconds longer in
the first paired comparison.
On a 512-row append to 5,632 cached tokens, the command took 1,085 ms,
including 226 ms for projection, 305 ms for attention and 398 ms for grouped
expert products. The profiler omitted timestamps for 162 MPS events.

The operator test compares the compact cache bytes and rotated queries to
independent recorder operations. A float64 reference checks the output on
both sides of a key-tile boundary. Across two corpora, the candidate and
parent agreed on 63/63 fixed-history greedy choices and met cosine ≥ 0.995
and softmax total variation ≤ 0.10 on all 63 vocabulary vectors. Both
passed 61/63 distribution comparisons to llama.cpp, with the same two
misses. The new fast mode uses a versioned disk-cache namespace. A real
8,704-token request restored 8,192 cached tokens and reproduced every fresh
continuation logit. A separate two-slot test exercises a partial-page fork,
ragged appends and reversed slot order.

An independent append sweep used prefixes of 1,536, 6,144 and 16,384 tokens,
five append widths (320, 321, 384, 511 and 512), report and code suffixes,
and five full vocabulary vectors per case. The parent and candidate agreed
on all 150 greedy choices. One parent-to-candidate cosine fell below 0.995
(0.9920, total variation 0.00012). On that row the candidate passed both
criteria against llama.cpp and the parent missed cosine. The other three
peer misses occurred below the dispatch threshold with byte-identical GoAI
outputs. Overall the candidate passed 147/150 and the parent passed 146/150
against llama.cpp. At 16,384 cached tokens, a 512-row append averaged 2.04 s
across the two suffixes, down from 3.02 s. The 320-row control took 1.91 s
in both builds.

The default-path architecture replay covered eleven small checkpoints across
nine Metal and two CPU runs. All 785 tested positions passed the existing
reference checks and reproduced the previous build's per-model metrics.

```sh
export GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
go test ./backend/metal -run '^TestMLAStreamPrefill$' -count=1
go test ./nlp/gpu -run '^Test(DeepSeekStreamedPrefillFork|MetalKVDiskStreamNamespace)$' -count=1
GOAI_BENCH_FAST_CACHED_ATTENTION=1 go test ./nlp/gpu -run '^$' \
  -bench '^BenchmarkDeepSeekMetalLongPrefill$/prefix24064/rows512$' -benchtime=2x
```

## Physical prefill width on M2 Pro

In `5c99c822` the scheduler could submit a 2,048-token prompt chunk and the
batched Metal decoder would still issue passes of up to 512 rows. In a
12,288-token DeepSeek-V2-Lite pilot, changing only the scheduler width from
512 to 1,024 gave 26.51 and 26.58 seconds to first text. An experimental
1,024-row physical tile took 22.56 seconds. A wider query tile amortizes
the cost of reconstructing each 512-key cache tile across more queries.

With fast cached attention enabled, the server now passes its planned row
budget into the decoder. A single compact DeepSeek-V2-Lite prompt on M2 Pro
can use complete 1,024- or 2,048-row passes when the resulting pass sees
2,048–32,768 keys. Each earlier pass uses the ordinary batch width.
Wider activation buffers are allocated on demand. The scheduler normally
holds back the sampling token. A tail of 1,023 or 2,047 query rows fits
in one pass within the corresponding width budget. Other remainders use
the largest complete width that fits, then the ordinary 512-row batching.
Multiple active prompts in one decoder call retain their existing tiling.
The calibration probe uses the scratch width fitted to its own budget.
The resulting physical width is part of the fast-mode disk-cache namespace.

For a 25,088-token direct decoder the final Metal allocation grew from
12.18 GiB for 512 rows to 12.30 GiB for 1,024 and 12.56 GiB for 2,048.
The persistent cache stays at 30.4 KiB per token. The projected tile and
statistics together request 5.25 MiB at 2,048 rows. The larger memory cost
comes from prompt activations and other operators' workspace.

On a 19-core M2 Pro, use one slot, 25,088 context, fast cached attention
and both command-line batch limits set to 2,048. Warm each server with
96 tokens, disable prompt reuse, and request eight greedy tokens. Each
cell gives median seconds to first text and the range from two fresh
processes. All eight-token text digests agreed. The 24,576-token input
repeated the 6,144-token report four times.

| Prompt tokens | Parent | Complete wide tiles only | Wide tiles and sampling tail | llama.cpp b13435 F16 |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.19 (0.19–0.19) | 0.19 (0.19–0.19) | 0.19 (0.19–0.19) | 0.17 (0.17–0.17) |
| 512 | 0.65 (0.65–0.65) | 0.65 (0.65–0.65) | 0.65 (0.65–0.65) | 0.62 (0.62–0.62) |
| 2,048 | 2.83 (2.83–2.83) | 2.75 (2.75–2.76) | 2.82 (2.81–2.82) | 2.40 (2.40–2.40) |
| 6,144 | 10.47 (10.16–10.78) | 8.85 (8.82–8.88) | 8.22 (8.22–8.23) | 8.44 (8.44–8.44) |
| 24,576 | 78.23 (78.22–78.23) | 58.54 (58.51–58.56) | 56.41 (56.30–56.51) | 56.81 (56.79–56.83) |

With 24,576 prompt tokens, holding back the sampling token leaves 2,047
queries on the last large pass. Splitting them into 1,024, 512 and 511
queries projects the long prefix three times. Finishing the tail in one
pass reached first text in 56.34 and 56.26 seconds in a separate focused
trial. A matched llama.cpp process between those runs took 56.77 seconds.

For the standard seven fixed histories, a 2,048-row serving scheduler and
a 512-row scheduler agreed on 62/63 greedy choices. All 63 comparisons
met cosine ≥ 0.995 and softmax total variation ≤ 0.10. On the fourth
teacher-forced continuation after the 6,144-token report the top two IDs
were 24 and 21. Their margin fell from 0.056 logits in favor of ID 24 to
0.026 in favor of ID 21. A 1,024-row scheduler kept all 63 greedy choices.
Against the independent 512-row llama.cpp b13435 reference, each GoAI
width passed 61/63 full-distribution checks. The misses occurred on the
same two histories.

A held-out 2,049-token prose history exposed a separate crossover at the
start of the prompt. After reserving the sampling token, the candidate
could widen a pass with fewer than 2,048 visible keys, before streamed
attention was eligible. At the eighth fixed continuation, cosine against
llama.cpp fell from 0.99513 to 0.99401. Both selected the same token and
softmax total variation was below 0.00005. The final dispatch tests the
visible key count of the actual physical pass before widening it.

A held-out sweep used eight different source and prose windows of 513 to
12,289 tokens, including odd widths beside 1,024 and 2,048. Each request
teacher-forced the actual following tokens from its text. All 72 candidate
vocabulary vectors passed both distribution gates against the 512-row
GoAI control and matched its greedy choices. Against llama.cpp at 2,048
rows, the candidate passed 72/72 distribution checks and agreed on
72/72 greedy choices. The control passed 72/72 and agreed on
72/72, respectively.

The trained fork test checked actual GPU scratch width, a shared partial
page, a ragged two-slot append and reversed slot order. All forked
continuation logits matched independent prefixes. A separate disk test
restored 8,192 tokens within an 8,704-token request and reproduced the
fresh request's complete continuation vector byte for byte.

Qwen3.6-35B-A3B UD-Q4_K_M does not select this dispatch. At 6,144
tokens one control request took 9.95 s on the parent, 9.88 s on the
candidate and 9.38 s on llama.cpp. At 64 tokens both GoAI builds produced
the same text and differed from llama.cpp. The eleven-checkpoint regression
matrix reproduced the previous metrics across all 785 positions.

A separate synchronized single-layer sweep held the prefix fixed and varied
only query width. At 49,152 visible keys, absorbed attention and streamed
reconstruction took 99 and 122 ms for 256 queries, 196 and 161 ms for 512,
and 390 and 246 ms for 1,024. The measurement includes query preparation,
attention and the value projection, using seeded finite buffers. The
crossover identifies a long-context candidate for a trained request test.

```sh
export GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
go test ./nlp/gpu -run '^$' \
  -bench '^BenchmarkDeepSeekMetalPhysicalPrefill$/rows(512|2048)$/prompt24576$' -benchtime=1x
```

## Complete wide tiles beyond 32,768 keys

The compact DeepSeek-V2-Lite-Chat Q4_K_M decoder on M2 Pro stores 576
binary16 features per token per layer. At `cfd7f826c`, crossing 32,768
visible keys changed two decisions in the fast serving path. The decoder
split a 2,048-row append into four passes of 512, and each pass used
key-blocked latent attention. To price each decision, fork the same
32,768-token trained prefix, append the same tokens, and time the cache-only
call through GPU completion. Each cell gives the median of two measurements
in opposite order, in seconds.

| Appended queries | Parent | Streamed attention only | Wider batch only | Both |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 4.00 | 3.39 | 4.00 | 3.39 |
| 2,048 | 16.32 | 13.80 | 16.08 | 9.24 |

The unrestricted 2,048-row trial lost two of five distribution checks on
this append against llama.cpp b13435. On a subsequent 40,960-token history
the parent assigned the greedy token probability 0.366, the peer 0.373
and the trial 0.535. Widening the projected keys or values to float32 did
not recover all five checks on the append. Route traces compared the six
selected experts at each layer and input row. The unrestricted trial
changed 3,469 of 51,330 sets across prefill and continuation.

The serving policy keeps the dense first block and first routed block in
their original 512-row batches. Later blocks reconstruct the 512-key tile
once for up to 2,048 queries. The first 512 residual rows fit in the unused
tail of the wide latent-output buffer while later stem chunks occupy its
front. The operator test compares the reassembled hidden rows and both KV
layers byte for byte with separate narrow commands.

This policy applies to complete wide tiles through 65,536 visible keys.
The smaller and one-row-short tails above 32,768 use the largest complete
tile that fits followed by ordinary batching. An unrestricted 2,047-row
experiment at a 49,152-token prefix produced non-finite logits once.
The saved prefix contained no non-finite binary16 values. Five isolated
replays at that depth remained finite. In a separate diagnostic at 16,384
cached tokens, filling the private half-precision matrix-product destination
with NaNs before each ragged projection produced non-finite logits at 2,047
rows. Rounding the private operands to 2,048 rows recovered finite outputs
in that diagnostic. The original long-context failure remains unattributed.
Long fast-mode decoders using the new schedule have a separate on-disk
cache namespace.

Across 27 append histories the bounded policy passed all 135 parent
vocabulary comparisons (cosine ≥ 0.995 and softmax total variation ≤ 0.10)
and kept all 135 greedy choices. A separate 15-history sweep passed all 75
comparisons and kept every greedy choice. With the original reconstructed
F16 llama.cpp graph, both GoAI builds passed 93/95 distribution checks in
the first sweep through 49,152 cached tokens and 65/75 in the held-out
sweep. The changed policy recovered the three peer checks lost by the
unrestricted trial. A 2,048-token append to 63,488 cached tokens took
16.77 s against 28.92 s on the parent.

For a separate F16 reference through 65,536 tokens, run the split-projection
graph in llama.cpp b13435. The conversion reproduced all 56,623,104
dequantized key/value projection coefficients bit for bit against the
original GoAI loader. On the same short inputs, the two llama.cpp layouts
passed all 30 vocabulary checks and agreed on all 30 greedy choices.
The compact peer reserved 1,966.78 MiB of KV at 66,304 context. At cached
depths of 63,488 through 65,536, the parent passed 31/40 distribution
checks against this peer and wide prefill passed 33/40. Both matched 34/40
greedy choices. Two newly passing rows reach the same token history by
different chunk boundaries. Across all 210 rows the parent passed 190
distribution checks and wide prefill passed 192. Both matched the peer’s
greedy choice on the same 202 rows. On one held-out row the cosine moved
from 0.99510 to 0.99433, crossing the 0.995 threshold. Its total variation
remained below 0.000001 and the greedy choice matched in all three runs.

To measure first text, start a fresh server for each run, warm it with 96
tokens, then stream eight greedy tokens per request. Use one slot, 41,472
context, a 2,048-token batch and microbatch, and zero cache hits. Run wide
prefill, parent, llama.cpp, then reverse the order. The 40,960-token prompt
repeats the 6,144-token input. The trained-cache checks above use separate
code and prose histories. Times are median seconds with the two-run range.

| Prompt tokens | Parent | Wide prefill | llama.cpp b13435 F16 |
| ---: | ---: | ---: | ---: |
| 64 | 0.213 (0.190–0.236) | 0.187 (0.186–0.189) | 0.172 (0.170–0.173) |
| 512 | 0.652 (0.651–0.653) | 0.655 (0.650–0.660) | 0.618 (0.618–0.619) |
| 2,048 | 2.826 (2.826–2.827) | 2.825 (2.825–2.826) | 2.405 (2.401–2.408) |
| 6,144 | 8.245 (8.227–8.262) | 8.258 (8.221–8.294) | 8.465 (8.432–8.498) |
| 40,960 | 159.74 (159.59–159.89) | 135.92 (135.91–135.92) | 129.95 (129.95–129.96) |

At 40,960 tokens, wide prefill removed 23.82 s (14.9%) from the parent's
time to first text. The released llama.cpp graph reached first text
5.96 s earlier than wide prefill. All three servers returned the same
eight-token text for each of the five prompt lengths.

Through the public scheduler, restore the same 32,768 trained tokens into
each decoder, then extend the input to 65,537 tokens. Time through the
first sampler callback, excluding initial cache restoration. The parent
took 364.05 s and wide prefill took 214.05 s. Each build's five complete
vocabulary rows matched its corresponding replay byte for byte. Repeating
the request reused 65,536 tokens. During 128 tokens of free greedy
generation the builds differed at the fifth output and agreed again on the
other 127 positions. The compact reference chose the parent's fifth token.
With the preceding tokens fixed, the parent assigned 40.33% to “ not” and
40.23% to “ got”. Wide prefill assigned 40.07% and 40.46%. Full-vocabulary
total variation on that row was 0.00495.

Teacher-forcing all 128 parent-generated tokens gave 126/128 distribution
matches to the parent. The two cosine misses had total variation below
0.000013 and unchanged greedy choices. On the 128 original source targets
all 128 distributions passed and 127 greedy choices matched. Mean source
negative log likelihood was 3.110 nats per token on the parent, 3.118
on wide prefill and 3.089 on the compact peer. Against that peer, the
parent passed 120/128 generated and 105/128 source distribution checks.
Wide prefill passed 122/128 and 106/128. Greedy agreement with the peer
fell by one token on each history (127 to 126, and 120 to 119). At
generated position 24, total variation against the peer rose from 0.0952
to 0.1494 with the same greedy choice.

With a 1,024-row scheduler limit and a separately grown prefix, the two
builds reused 33,797 tokens of a 40,961-token request. Time to first sample
fell from 64.52 s to 46.71 s. The ten vocabulary rows from the seed and
extension passed the parent distribution and greedy checks. The original
llama.cpp layout passed 9/10 distribution checks for each build. The
compact peer passed 9/10 for the parent and 10/10 for wide prefill.

An 8,704-token request restored 8,192 disk-cached tokens from the parent
in a short context. A long-context decoder using the new schedule missed
the parent's namespace, then restored 34,816 of 36,864 inputs from its own
pages. The restored vocabulary row matched the fresh row byte for byte
in both cases. The default-mode architecture replay on eleven checkpoints
reproduced the previous per-model metrics across all 785 tested positions
(nine Metal runs and two CPU runs).

```sh
export GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
go test ./nlp/gpu -run '^TestDeepSeekLongStemMatchesNarrowPasses$' -count=1
go test ./nlp/gpu -run '^$' \
  -bench '^BenchmarkDeepSeekMetalPhysicalPrefill$/rows2048/prompt40960$' -benchtime=1x
```

## Sampling the final row of a complete MLA tile

On the 19-core M2 Pro, the compact DeepSeek-V2-Lite Q4_K_M serving path at
`9ec5c5a16` processed a fresh 2,048-token prompt in four cache-only passes
of 512, 512, 512 and 511 rows before decoding the sampling token. Adding one
token to that input let the server process all 2,048 cache-only rows at
once. The physical pass boundary explained why a longer prompt could reach
first text half a second earlier.

With `--fast-cached-attention -b 2048 -ub 2048`, the scheduler can include
the sampling token when the remaining input fits one complete wide pass
and reserving that token would split the rest. The same tile selector
controls scheduling and execution, including the 32,768-key transition and
the upper limit of 65,536 keys. For greedy requests the decoder selects the
last row on the GPU. Samplers and log-probability requests receive the
complete vocabulary for that row. Drafted requests use their existing
schedule.

The table gives median seconds from HTTP submission to first text and the
two-process range. Each server used one slot, 8,192 context, a 2,048-token
batch and microbatch, and a 96-token warmup. Each measured request sent
an exact prefix of the same code/prose token history, requested eight
greedy outputs and reported zero reused tokens. The parent and candidate
returned identical text at all nine lengths. Both differed from the
reference at 3,072 tokens.

| Prompt tokens | Parent | Complete-tile sampling | llama.cpp b13435 F16 |
| ---: | ---: | ---: | ---: |
| 64 | 0.185 (0.183–0.188) | 0.182 (0.182–0.182) | 0.170 (0.168–0.172) |
| 512 | 0.650 (0.650–0.650) | 0.648 (0.647–0.648) | 0.616 (0.613–0.619) |
| 1,024 | 1.321 (1.321–1.321) | 1.320 (1.320–1.321) | 1.177 (1.176–1.178) |
| 2,047 | 2.804 (2.798–2.810) | 2.803 (2.797–2.809) | 2.409 (2.403–2.415) |
| 2,048 | 2.804 (2.799–2.810) | 2.350 (2.350–2.351) | 2.389 (2.389–2.389) |
| 2,049 | 2.345 (2.338–2.353) | 2.296 (2.293–2.298) | 2.404 (2.404–2.405) |
| 3,072 | 3.710 (3.706–3.715) | 3.711 (3.704–3.718) | 3.769 (3.769–3.769) |
| 4,096 | 5.039 (5.037–5.041) | 5.035 (5.033–5.037) | 5.179 (5.178–5.179) |
| 6,144 | 8.188 (8.185–8.191) | 8.189 (8.187–8.192) | 8.386 (8.385–8.387) |

At 2,048 tokens first-text latency fell 16.2%. The traced 2,049-token
request still runs one 2,048-row cache pass and a separate decode in
both builds. The preceding 2,048-token request already exercised the wide
scratch on the candidate. Treat the observed 2,049-token timing as an
order-sensitive control.

A separate public-scheduler replay grew canonical prefixes and branched
onto different source suffixes. The server reported the cached depth in
each case. The table gives seconds from submission to the first full
vocabulary row on the M2 Pro, one observation per build and history.

| Cached tokens | New prompt tokens | Parent | Complete-tile sampling |
| ---: | ---: | ---: | ---: |
| 1,024 | 1,024 | 1.506 | 1.286 |
| 4,096 | 2,048 | 3.220 | 3.207 |
| 16,384 | 2,048 | 5.959 | 5.970 |
| 32,768 | 1,024 | 8.196 | 5.816 |
| 32,768 | 2,048 | 14.050 | 10.172 |
| 40,960 | 1,024 | 9.905 | 6.982 |
| 40,960 | 2,048 | 16.847 | 12.112 |

Across 16 fresh and restored histories, all 80 complete vocabulary rows
passed cosine ≥ 0.995 and softmax total variation ≤ 0.10 against the
parent. One greedy choice changed. On that row the parent assigned 44.45%
to token 435 and 43.40% to token 4975. Complete-tile sampling assigned
36.71% and 50.48%. The original llama.cpp F16 graph assigned 40.71% and
44.08%. Overall the parent and candidate matched that reference on 76/80
and 77/80 distributions and 77/80 and 78/80 greedy choices, respectively.

A held-out sweep used 32 fresh requests drawn from twelve other code and
prose windows. All 160 greedy choices matched the parent. Of the 60 rows
from affected requests, 59 passed the parent distribution checks. One
cosine was 0.98575 with total variation 0.000148. Against llama.cpp the
cosine on that row improved from 0.95867 to 0.97628, and both GoAI builds
passed the same 153/160 distribution and 156/160 greedy checks. All 100
control rows were byte-identical to the parent.

At the upper cutoff, fork both schedules from the same trained compact
cache pages. Time from suffix submission to the last row of logits through
GPU completion, then score four teacher-forced continuation rows. For the
last eligible tile of each width, reverse the execution order and check
the complete output bytes on repeat.

| Cached tokens | New tokens | Visible keys | Parent, seconds | Complete-tile sampling, seconds |
| ---: | ---: | ---: | ---: | ---: |
| 63,488 | 2,048 | 65,536 | 24.679 (24.602–24.755) | 17.496 (17.489–17.503) |
| 64,512 | 1,024 | 65,536 | 15.057 (15.039–15.074) | 10.347 (10.331–10.363) |

All 50 rows from ten forks passed the parent distribution and greedy
checks. Above the cutoff, both control suffixes reproduced all ten parent
vocabulary rows byte for byte. For an independent check, run the b13435
compact F16 reference described above on the same tokens. Its temporary
checkpoint matched the previously verified conversion byte for byte.
The parent passed 48/50 distribution checks and the candidate passed 49/50.
Both matched all 50 independent greedy choices.

The disk-cache test restored 2,048 tokens in a 3,072-token request and
reproduced the fresh vocabulary row byte for byte. The new policy missed
pages computed by the old wide schedule. A short-context decoder that
cannot reach the new dispatch still restored 512 parent tokens. Nine
Metal and two CPU model checkpoints reproduced all 785 previous
architecture-matrix positions.

An exploratory policy also widened the first cache pass below 2,048
visible keys. On a held-out 1,024-token history its fourth vocabulary row
changed the greedy token, with total variation 0.111 against the parent.
One broader alignment trial produced a non-finite vocabulary row and
another returned a generation error during the intermediate-width sweep.
Replaying the 3,072-token request order on the parent and the alignment
trial produced finite outputs. The cause remains unresolved. Production uses the
existing attention dispatch.

The public scheduler benchmarks cover the fresh boundary and a trained
32,768-token prefix. The latter changes the first suffix token on each
iteration and checks the number of input tokens reused.

```sh
export GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
go test ./nlp/gpu -run '^TestCompleteMLAPromptSampling$'
go test ./nlp/gpu -run '^$' -bench '^BenchmarkDeepSeekMetalPhysicalPrefill$/rows2048/prompt204[789]$' -benchtime=1x -count=2
go test ./nlp/gpu -run '^$' -bench '^BenchmarkDeepSeekMetalCachedSampling$' -benchtime=2x
```

## Projection reuse and automatic batch width

On the 19-core M2 Pro, the default compact F16 DeepSeek attention path
reads the same 576-feature cache for both matrix products. One experiment
widened the cache to F32 once per operator call. Others rounded the query,
the probabilities, or both to F16. A separate experiment transposed the
keys, packed the first 512 value channels, or transposed the values.
Charge the packing kernels and wait for the output in each timing.
At 512 queries and 6,144 keys the existing operator took 23.5 ms.
Widening the operands took 24.5 ms. Transposing keys and compacting
values together took 24.0 ms.

A fused trial staged the 512 latent features once in threadgroup memory,
read the 64 rotary channels separately and reused the same staged features
for the value product. The fastest of the six runnable configurations took
113 ms at that shape. Two 512-thread configurations exceeded their
compiled pipeline's thread limit. Their timings measured the fallback
and were excluded. The supported variants passed a scalar FP64 comparison
on causal rows and kept the output guard. Timing establishes the cost of
these implementations. Attributing it to register spills needs hardware
counters. [FlashAttention-2 work partitioning](https://arxiv.org/abs/2307.08691)
and [Apple's Metal occupancy guidance](https://developer.apple.com/documentation/xcode/finding-your-metal-apps-gpu-occupancy).

In fast cached attention, a different cost grows with the prefix. Each
new 512-row pass reconstructs per-head keys and values for earlier tiles.
On DeepSeek-V2-Lite-Chat Q4_K_M, retain the first 6,144 projected keys
and values of every layer in a single-slot diagnostic. This requires
1,620 MiB for 27 layers in addition to the compact cache. Compare
three paths in forward and reverse order. A GPU validation run compared
the original compact bytes at every reused tile. All requests below used a 12,800-token context,
had zero prompt-cache hits, and returned eight greedy outputs. Times are median seconds to first text and the two-process range.

| Prompt tokens | Existing streamed path | Allocate and recompute | Reuse completed projections |
|---:|---:|---:|---:|
| 512 | 0.660 (0.660–0.660) | 0.660 (0.659–0.661) | 0.655 (0.653–0.658) |
| 2,048 | 2.831 (2.830–2.831) | 2.827 (2.826–2.828) | 2.833 (2.823–2.843) |
| 6,144 | 10.153 (10.153–10.153) | 10.295 (10.280–10.310) | 9.215 (9.198–9.232) |
| 12,288 | 26.527 (26.526–26.529) | 26.981 (26.980–26.982) | 23.242 (23.238–23.246) |

At 12,288 input tokens and a 512-row limit, retaining the first 2,048
projections took 25.25 s for 540 MiB. Retaining all 12,288 took 22.18 s
for 3,240 MiB. The existing 2,048-row path reached first text in 20.29 s
without retaining per-layer projections. Adding the 6,144-key projection
store to that wider path took 19.48 s.

The serving planner uses the existing 2,048-row path on M2 Pro when
fast cached attention is enabled for a compatible compact F16 model,
one slot uses paged KV, and no separate draft is reserved. It applies
the fallback only when the caller leaves the row budget automatic and
the planner has no standalone prefill timing. It checks the wider scratch
against the already selected context and KV pool. A smaller memory budget
keeps the previous width. The startup plan prints the reason when it
selects 2,048 rows. The same compact cache serves subsequent decode.


For the planner comparison, use Go 1.27.5, the same checkpoint and the same
12,800-token context, 96-token warmup, one slot and eight greedy outputs.
Both GoAI builds used fast cached attention with calibration off. Omit
both GoAI row-limit flags. The parent selected 512 rows and the candidate
selected 2,048. Set the llama.cpp b13435 batch and microbatch to 2,048.
Run peer, parent and candidate, then reverse the order. The two ranges
are from fresh processes. All eight-token text digests matched at every
prompt size. The 12,288-token case repeats the 6,144-token report IDs twice.

| Prompt tokens | Parent, s | Automatic width, s | llama.cpp, s |
|---:|---:|---:|---:|
| 64 | 0.186 (0.185–0.188) | 0.188 (0.187–0.188) | 0.171 (0.171–0.172) |
| 512 | 0.650 (0.649–0.650) | 0.649 (0.648–0.649) | 0.613 (0.613–0.613) |
| 2,047 | 2.823 (2.819–2.827) | 2.826 (2.823–2.829) | 2.403 (2.401–2.405) |
| 2,048 | 2.812 (2.807–2.817) | 2.358 (2.354–2.363) | 2.389 (2.389–2.389) |
| 2,049 | 2.777 (2.772–2.783) | 2.299 (2.299–2.299) | 2.404 (2.404–2.405) |
| 6,144 | 10.161 (10.152–10.170) | 8.203 (8.199–8.208) | 8.391 (8.390–8.392) |
| 12,288 | 26.526 (26.512–26.540) | 20.343 (20.257–20.430) | 20.569 (20.568–20.571) |

For this checkpoint the Go decoder estimate grows by 369.8 MiB from 512
to 2,048 rows. Metal reported 424.1 MiB more allocated after the first
2,048-token request in the wide library run. The planner also reserves
167.4 MiB for the streamed K/V tile, its per-head statistics, and the
largest routed expert workspace in the command. The fit test holds the
slot count, context and KV pool fixed on either side of the byte boundary.

At 15 fixed report and source histories, score the last prefill row and
four teacher-forced continuations. The wide path passed 74/75 comparisons
with the 512-row path at cosine ≥0.995 and softmax total variation ≤0.10.
It matched 74/75 greedy choices. The variation miss was 0.10224 on a
2,049-token held-out input. Against llama.cpp b13435 with 512-row F16
KV batches, the distribution pass count moved from 71 to 70 and greedy
agreement from 73 to 74. At step three on the 6,144-token report the
512-row path selected ID 24 and the 2,048-row path selected ID 21. The
peer selected ID 21. Both GoAI widths retain the opt-in fast attention
semantics. A 2,048-row process reused zero tokens from disk pages written
at width 512, then restored 2,048 of 2,305 tokens from its own pages and
reproduced the fresh vocabulary bytes.

## Exact score tiles at medium contexts

With sixteen heads and FP32 scores, one query at 16,384 visible keys
requires 1 MiB. The ordinary 16 MiB buffer fits sixteen queries there
and fifteen at the next key. The compact M2 Pro decoder previously
offered its separate score buffer from 32,769 keys onward. Below that
point a layer could borrow its expert scratch, whose size depends on
the incoming batch. A 127-row append and a 512-row append can therefore
reach the same key depth with different score capacities.

In default exact mode the decoder can now use its score buffer at
16,385–32,768 keys. It checks the capacity against the existing native
dispatch before allocating. The wider buffer must fit twice the
ordinary query count or the entire target tile, whichever is smaller.
The target is at most 32 queries. Planning fixes slots, context, KV bytes,
decoder scratch and any selected weight cache before pricing the optional
space. A 32,768-token context can use up to 64 MiB. The existing
long-context rule still admits partial eight-query tiles. The decoder
keeps ordinary attention when allocation fails.

On a 19-core M2 Pro with 32 GiB and Go 1.27.5, grow a DeepSeek-V2-Lite-Chat
Q4_K_M report prefix in 512-row passes. Fork it for every measurement and
append the same source IDs through the final vocabulary row. The times
below are median seconds from two calls per arm in reversed order.
Prefix creation and the next four fixed continuation inputs are outside
the timer. The ordinary arm retains its existing access to expert scratch.

| Cached tokens | New tokens | Ordinary | 64 MiB allowance |
|---:|---:|---:|---:|
| 11,776 | 9 | 0.117 | 0.116 |
| 11,776 | 31 | 0.262 | 0.262 |
| 11,776 | 127 | 0.586 | 0.585 |
| 11,776 | 256 | 1.119 | 1.119 |
| 11,776 | 512 | 1.965 | 1.954 |
| 15,872 | 9 | 0.135 | 0.135 |
| 15,872 | 31 | 0.298 | 0.277 |
| 15,872 | 127 | 0.758 | 0.680 |
| 15,872 | 256 | 1.412 | 1.257 |
| 15,872 | 512 | 2.462 | 2.439 |
| 16,384 | 9 | 0.176 | 0.138 |
| 16,384 | 31 | 0.341 | 0.282 |
| 16,384 | 127 | 0.837 | 0.694 |
| 16,384 | 256 | 1.569 | 1.289 |
| 16,384 | 512 | 2.541 | 2.505 |
| 24,064 | 9 | 0.222 | 0.180 |
| 24,064 | 31 | 0.467 | 0.341 |
| 24,064 | 127 | 1.270 | 0.930 |
| 24,064 | 256 | 2.432 | 1.757 |
| 24,064 | 512 | 4.064 | 3.447 |

The exploratory allowance was also enabled below the production cutoff
to locate the crossover. At 11,776 cached tokens its largest observed
benefit in this sweep was about 1%. At 24,064 cached tokens, the
127-row median fell from 1.27 s to 0.93 s. Across all six tested append
widths at each of these four depths, all 120 full-vocabulary rows matched
the ordinary path byte for byte. All 120 passed the independent llama.cpp
b13435 F16 comparison at cosine ≥0.995 and total variation ≤0.10, with
identical greedy choices.

Widening the complete exact decoder pass alone gave a smaller gain on
fresh requests. At 12,288 tokens a 512-row pass took 30.85 s and the
experimental 2,048-row pass took 29.37 s. The shipped change varies
score capacity inside the existing physical pass.

To time the trained append with the two allowances, set the checkpoint
path and repeat the benchmark for each value in a fresh process.

```sh
export GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
for mib in 0 64; do
  GOAI_BENCH_MLA_SCORE_MIB=$mib go test ./nlp/gpu -run '^$' \
    -bench '^BenchmarkDeepSeekMetalLongPrefill$/prefix24064$/rows128$' -benchtime=3x
done
```

## Reading compact MLA pages during a cached append

A two- to eight-token DeepSeek-V2-Lite append previously copied the
visible cache into a contiguous per-layer window, ran attention, and
copied its new rows back. On M2 Pro, the compact binary16 decoder can
use its existing paged prepare, score and value kernels once the prefix
has 8,192 tokens. Every row receives its slot and absolute position. The
decoder publishes the new rows once and the attention kernel uses the
causal end of each query. If the score matrix exceeds 16 MiB, process
slices from the end of the append, reducing the visible key extent by
the number of later rows. At 32,765 cached tokens, eight new queries
need a seven-query slice and a one-query slice. The single-row path and
the fallback for oversized independent slots retain their previous
dispatch.

To isolate page layout, reserve pages alternately for two sequences in
a real 27-layer DeepSeek-V2-Lite-Chat Q4_K_M decoder on the 19-core M2
Pro. Fill the prefix with the trained model. Fork it for every append
and time through the final vocabulary read. Then feed four fixed
continuation IDs. An 8,192-token prefix occupies 256 logical pages. With
one page per allocation turn, it took 256 physical runs to gather the
prefix. The median synchronized transfer for one layer was 0.327 ms
with separate blits, 0.247 ms with one blit encoder and 0.160 ms with
one page-table compute grid. A contiguous source needs far fewer blits.

On that interleaved layout, the two-token full append took 37.3 ms
with the ordinary window, 34.5 ms with the gather grid and 30.9 ms
when attending directly to pages. At 512 tokens, the grid and the
ordinary window both took about 1.73 s. The shipped path reads pages
directly only for a short consecutive append.

For a second comparison, grow one trained prefix to 65,536 tokens with
streamed prefill, then switch to default exact attention and fork the
same state at eleven depths. A two-token append at 65,536 cached tokens
took 132.9 ms with a window and 76.2 ms directly on the pages. The
four-token append went from 197.2 to 141.7 ms and the eight-token
append from 303.6 to 258.5 ms. All 165 parent vocabulary rows matched
bit for bit across these three widths and eleven depths. A nine-token
trial used a different reduction and produced different score bits.
Production limits this page dispatch to eight queries.

### Alignment in native ordered attention

For default compact F16 attention above 65,536 visible keys, the M2 Pro
uses an ordered native kernel even without a separate score buffer. Its
visible key bound for each query depends on the difference between key
and query counts and the query's position. Adding the same alignment
tail to both dimensions leaves that bound unchanged but makes the GPU
process additional query rows. The batched decoder passes the live
width at these depths. For a 65,536-token prefix and nine new tokens
this means nine queries in place of sixteen. A test compares all 512
output features at all sixteen heads for every real query, checks the
output guard, and crosses the 65,536-key boundary and the 131,072-key
boundary. Fast cached attention retains its original padding.

A separate run primed 65,664 real tokens in default exact mode and
persisted the compact cache. Each build restored those pages into a
new decoder. Fork the same history at eleven depths, append report
or code tokens, and compute four teacher-forced continuation rows.
All 1,370 full-vocabulary rows across 274 appends were byte-identical.
The table reports median milliseconds through the last prompt row across
the two suffixes. Prefix recovery and the continuations are outside
the timed interval.

| Cached tokens | New tokens | Parent | Revised |
|---:|---:|---:|---:|
| 65,530 | 2 | 94.7 | 76.3 |
| 65,530 | 8 | 272.6 | 258.0 |
| 65,530 | 9 | 980.5 | 425.7 |
| 65,530 | 16 | 1008.3 | 740.3 |
| 65,530 | 17 | 1016.1 | 809.6 |
| 65,536 | 2 | 95.3 | 76.7 |
| 65,536 | 8 | 271.4 | 257.2 |
| 65,536 | 9 | 714.7 | 424.9 |
| 65,536 | 16 | 741.3 | 738.0 |
| 65,536 | 17 | 1381.7 | 800.9 |

At 65,530 cached tokens, nine live queries previously occupied 22 query
rows. Removing thirteen alignment rows reduced the append from 981 ms to
426 ms. At 65,536 cached tokens a 16-row append is already aligned and
the two timings were within 1%.

The public scheduler benchmark checks the reused-token count every time
and changes the first suffix token on each iteration. It includes the
held-back sampling token in the request length.

```sh
export GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
go test ./nlp/gpu -run '^$' \
  -bench '^BenchmarkDeepSeekMetalShortCachedAppend$/^prefix8192$/^append(3|9|10)$' -benchtime=3x
```

Select `prefix65536` to exercise ordered attention at the longer boundary.

## Live queries in native whole-key attention

On M2 Pro, exact compact F16 DeepSeek attention switches both its score
and value products to native compute at 34,816 visible keys. The batched
decoder previously padded an unaligned key count up to a multiple of
sixteen throughout the range ending at 65,536 keys. Padding seventeen
queries to thirty-two makes the GPU compute fifteen query rows that no
caller reads. Passing the live query and key counts preserves their
difference, so each real query sees the same causal prefix.

The decoder now checks both compiled products on the eligible geometry.
A missing score or value pipeline leaves the MPS padding in place.
Already aligned calls, fast cached attention, and the ordered path above
65,536 keys retain their earlier dispatch. The score-buffer budget still
controls how many queries fit in one pass.

The negative control sits one key below the transition. On a 19-core
M2 Pro, 32 GiB and Go 1.27.5, nine queries at 34,815 keys took about
7.4 ms padded and 15.5 ms live using ordinary score scratch. The live
call included MPS products. At 34,817 keys both products were native;
nine live queries took 7.2 ms against 15.1 ms for the 24 padded rows.
With 64 MiB supplied the corresponding times were 4.4 and 8.3 ms.
These synchronized operator timings include score generation, softmax
and value projection. The full outputs for real queries matched bit for
bit at both sides of the cutoff.

For trained-model verification, fill the paged cache with 49,184
DeepSeek-V2-Lite-Chat Q4_K_M report tokens in exact mode. Restore the
same pages in each build and fork at the desired depth. Time the append
through its final vocabulary row, then teacher-force the next four IDs.
Use two suffix sources and vary the score allowance independently. At a
40,960-token prefix and a 96 MiB cap, seventeen new tokens took 477 ms on
the parent and 307 ms with live rows. A sixteen-token append was already
aligned and took 288 ms in both builds.

The replay covered 314 branches over thirteen prefix depths and score
caps of 0, 32, 64 and 96 MiB. All 1,570 vocabulary vectors matched the
parent bit for bit. The table gives median milliseconds across the two
suffix sources with a 96 MiB cap. The first three rows take the same
nine-token suffix width to immediately below, at and above the cutoff.

| Cached tokens | New tokens | Padded parent | Live rows |
|---:|---:|---:|---:|
| 34,806 | 9 | 194.6 | 193.2 |
| 34,807 | 9 | 191.6 | 191.9 |
| 34,808 | 9 | 291.7 | 192.6 |
| 40,960 | 16 | 287.7 | 287.6 |
| 40,960 | 17 | 476.9 | 306.7 |
| 49,152 | 9 | 302.5 | 246.8 |
| 49,152 | 17 | 695.0 | 348.5 |
| 49,152 | 31 | 754.5 | 638.9 |
| 49,152 | 128 | 2202.5 | 2203.7 |

The public scheduler benchmark changes the first suffix token on each
iteration and checks the actual cache hit count. Its request length
includes the token reserved for sampling.

```sh
export GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
go test ./nlp/gpu -run '^$' \
  -bench '^BenchmarkDeepSeekMetalShortCachedAppend$/^prefix40960$/^append(10|16|18)$' -benchtime=3x
```

## Short appends below 34,816 keys

On M2 Pro, the compact F16 exact path can also omit alignment rows for
9–32 queries at 8,193–34,815 visible keys when padding would add at
least seven rows. Both native pipelines must be available. The cutoff
targets short appends whose unused rows consume a substantial share of
the attention call. A 511-query control at 24,577 keys saved under 2%
with ordinary scratch when switching from padded automatic dispatch to
live native dispatch.

To separate the cost of the padded rows from the choice of product,
cross both decisions on the same buffers. Reverse the four arms for
the second pass. At nine queries and 24,577 keys the full attention
call took the following median times on the 19-core M2 Pro. The number
in parentheses counts MPS products recorded by the profiling encoder.

| Score allowance | Automatic, padded | Automatic, live | Native, padded | Native, live |
|---|---:|---:|---:|---:|
| Ordinary | 8.86 ms (3) | 3.30 ms (1) | 8.61 ms (0) | 3.17 ms (0) |
| 64 MiB | 5.83 ms (0) | 3.30 ms (1) | 5.84 ms (0) | 3.17 ms (0) |

Every real output bit matched at each of the 40 query/key/workspace
combinations. Removing alignment rows accounted for most of the gain.
Selecting both native products also avoids the uneven mixed-type MPS
products that caused nonfinite values in earlier trained-model tests.

Fork the same trained DeepSeek-V2-Lite-Chat Q4_K_M state at eight prefix
depths, vary the suffix source, and compare the prompt-end vocabulary and
four teacher-forced continuations. All 440 vocabulary vectors across 88
branches matched the parent bit for bit. This includes aligned controls
and extra 9- and 17-token appends with ordinary scratch. With a 96 MiB
score allowance, seventeen new tokens after 32,768 cached tokens took
356 ms on the parent and 262 ms with the native products.

The server test primes a private cache, requires the exact prefix hit
count, then times the first streamed text from an eight-token greedy
completion. The table gives median milliseconds over two processes
per engine, with process order reversed on the second pass. GoAI
reserves one input token for sampling. All 210 requests completed with
identical text across the three engines.

| Cached tokens | New tokens | GoAI parent | Short native path | llama.cpp b13435 |
|---:|---:|---:|---:|---:|
| 8,192 | 18 | 202 | 154 | 224 |
| 16,384 | 18 | 239 | 203 | 316 |
| 24,576 | 17 | 224 | 225 | 399 |
| 24,576 | 18 | 307 | 243 | 410 |
| 24,576 | 33 | 338 | 339 | 389 |
| 32,768 | 18 | 384 | 300 | 500 |

Reproduce the 8,192-token prefix using the public scheduler benchmark.

```sh
export GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
go test ./nlp/gpu -run '^$' \
  -bench '^BenchmarkDeepSeekMetalShortCachedAppend$/^prefix8192$/^append(10|16|18)$' -benchtime=3x
```

## Attributing the fresh prefill gap

On a 19-core M2 Pro, the 6,144-token report reached first text in
10.89 s on GoAI and 9.13 s on llama.cpp b13435. Both used the same
DeepSeek-V2-Lite-Chat Q4_K_M file, an 8,192-token context, one slot,
512-token batch and microbatch limits, zero cache hits and eight greedy
outputs. GoAI used its default exact compact F16 attention. llama.cpp
used reconstructed F16 KV and Flash Attention. Warm each process with
96 tokens, then measure 64, 512, 2,048 and 6,144 report tokens.

For a kernel screen, cross the automatic and native score product with
ten value choices. The first uses the existing dispatch. The other nine
use 2, 4 or 8 fragments along each axis of a SIMD group's value output.
Each fragment is 8 by 8. The aligned kernels accumulate in FP32, retain
the original key order and omit bounds checks only on complete tiles.
Time the whole attention call through GPU completion in forward and
reverse arm order. Compare all real outputs and the trailing guard.
The six geometries produced identical output bits for all 20 choices.

The ordinary 512-query, 6,144-key call took 23.47 ms and beat every
alternative. At 512 keys the best variant took 1.48 ms against 2.02 ms
on the parent. A traced 512-token HTTP request dispatched that variant
in all 26 eligible layers. Two fresh processes per arm gave median
time to first text of 648.3 ms on the parent and 647.3 ms with the
variant. At 6,144 tokens they took 10.888 and 10.887 s. These results
did not justify a runtime dispatch change.

For attribution, record the output of the two compact attention products
and the intervening softmax as one tensor, after the KV write and before
the output projection. Separately record the result of routed expert
execution after it has added to the residual. Keep the shared expert,
router projection and subsequent layers in their original positions.
During replay, match the layer call order, row and key counts, buffer
length and expert destination offset. Copy the saved result into its
original destination, clear the sequence between requests, and keep
prompt-cache hits at zero. Time the four combinations in both orders
after capture. Recording the output and recomputing it with the saved
buffers resident are separate controls.

For the independent control, build the b13435 Metal backend and copy
the output of its actual `FLASH_ATTN_EXT` node before any downstream
operation reads it. Key each private buffer by node, layer, query width,
key count and output size. Check its size and contiguous layout before
restoring it. The reference keeps its usual per-head projections, KV
writes and cache format. GoAI holds the sampling token back and bypasses
the final layer's attention during cache-only prefill. The 6,144-token
requests exercised 312 GoAI attention calls and 324 reference calls.
[llama.cpp Metal attention implementation](https://github.com/ggml-org/llama.cpp/blob/b13435/ggml/src/ggml-metal/ggml-metal-ops.cpp#L3721)

| Fresh tokens | GoAI normal | Reference normal | GoAI with attention replayed | Reference with attention replayed |
|---:|---:|---:|---:|---:|
| 512 | 0.643 s | 0.613 s | 0.608 s | 0.595 s |
| 2,048 | 2.825 s | 2.600 s | 2.397 s | 2.364 s |
| 6,144 | 10.907 s | 9.110 s | 7.141 s | 7.080 s |

At 6,144 tokens, replacing attention outputs in both engines reduced
the request gap from 1.797 s to 0.061 s. The net time removed was
3.767 s in GoAI and 2.030 s in the reference. Replaying only the GoAI
expert output reduced its normal 10.907 s to 6.638 s. Replaying both
left 2.891 s. Expert work takes substantial time in GoAI, but the
cross-engine difference almost disappears while both engines still
compute their experts. Holding the inputs and downstream calculations
fixed matters for this conclusion.

A separate depth sweep on the same report took 10.900 s normally,
10.488 s when replaying only calls through 2,048 keys, and 7.558 s
when replaying only later calls. The opportunity is concentrated in
the later prompt chunks. Check the prompt-end vocabulary and four
teacher-forced continuations at all three prompt lengths. Every
replay reproduced the corresponding engine's full vectors bit for bit.

For a target, hold the measured non-attention time at 7.141 s and allow
9.110 s for the request. That leaves 1.969 s for work that currently
adds 3.767 s, requiring about **1.91×** on that part alone. The fixed
token history makes the saved tensors usable only for attribution.
All replay timings include a GPU copy and its synchronization. The
diagnostic uses several GiB to retain tensors for a 6,144-token run.

The two compact products have 576 score features and 512 value features.
For 6,143 cache-only prompt rows, 26 layers and 16 heads, counting a
multiply-add as two operations gives 17.08 trillion useful causal
operations. This excludes masked cells, tail padding and softmax.
Doing the same work in 1.969 s would require 8.67 TFLOP/s before those
costs. On this GPU, resident MPS matrix products using F32 queries and
F16 cache operands reached 5.50 TFLOP/s for an 8,192 × 576 by
576 × 6,144 score product and 5.44 TFLOP/s for the corresponding
8,192 × 6,144 by 6,144 × 512 value product. These are medians of ten
GPU timestamps per shape, with the shape order reversed halfway
through. Check integer-valued input products against a scalar reference
at sampled output elements. These measured rates favor investigating
ways to reduce the work per key. A hardware peak would require separate
evidence. [Roofline performance model](https://escholarship.org/uc/item/5tz795vq)

Repeating the 6,144-token comparison with a second history (4,100
alternate-source tokens repeated to fill the prompt) gave a 1.789 s
normal gap and a 0.050 s gap with attention replayed. Each engine
produced the same eight greedy tokens in all conditions on that history.

### Choosing between existing F16 layouts

For direct library calls, compare the default compact cache with
`gpu.NewMetalFromGGUF(raw, 8192, gpu.WithFullF16MetalGGUFKV())`.
Both constructors already exist on the measured revision. Use the same
6,144 report tokens in 512-row `StepNLastInto` calls through the final
logits. In a separate pair of reversed-order runs, with shorter prompts
exercised first, compact prefill took 11.056–11.066 s and reconstructed
prefill 9.038–9.115 s. Allocated Metal memory after the continuations
was 11.68 and 13.44 GiB respectively. The alternate-source prompt took
11.039–11.044 s and 9.032 s. Across four histories, both layouts passed
18 of 20 independent distribution comparisons and matched all 20
reference greedy IDs. Each had one total-variation miss on each
6,144-token history. These direct API calls and the server use
different sampling schedules.

To price the slower decode, start fresh processes in reconstructed,
compact, compact, reconstructed order. Warm each with 96 tokens, time
the 6,144-token report, then feed 384 fixed continuation IDs. Time each
synchronous model call. The table gives the range across the two
processes per layout, including prefill in every row.

| Teacher-forced steps after prefill | Compact F16 | Reconstructed F16 |
|---:|---:|---:|
| 0 | 11.057–11.061 s | 9.043–9.713 s |
| 128 | 13.244–13.252 s | 12.252–12.927 s |
| 256 | 15.419–15.434 s | 15.497–16.167 s |
| 384 | 17.611–17.620 s | 18.771–19.406 s |

The first point at which compact completed sooner ranged from 167 to
249 additional steps across the four pairings. Most of the spread came
from the first reconstructed prefill. Both layouts passed the independent
distribution and greedy checks at the prompt end and every 32 steps,
13 positions per layout. For this checkpoint a short expected response
and sufficient device memory favor reconstructed F16 at this prompt
length. A longer response can recover the compact layout's prefill cost.

The benchmark below runs the direct API on the same report. It uses
384 fixed tokens from the in-repository report fixture for its
continuation. Each timing milestone includes the same prefill. Use
separate processes and reverse layout order when collecting a comparison.

```sh
export GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
for layout in compact reconstructed reconstructed compact; do
  go test ./nlp/gpu -run '^$' \
    -bench "^BenchmarkDeepSeekMetalF16Request$/^${layout}$" -benchtime=1x -count=1
done
```

## Bounding direct fast prefill on M2 Pro

The direct compact DeepSeek-V2-Lite decoder accepts a complete prompt
in one `StepNLastInto` call. With fast cached attention enabled, a
6,144-row pass on `d3d7f3e8` allocated scratch for all 6,144 rows.
The streamed attention path recognized complete 1,024- and 2,048-row
tiles. The larger pass took the compact attention fallback. The paged
server already chooses its physical prefill tiles in its own scheduler.

On the 19-core M2 Pro, compare trained 6,144-token report and
alternate-source histories, with an 8,192-token context and Go 1.27.5.
For the layer-order experiment, store the prompt residuals in one
device buffer. Advance one layer through the prompt in physical chunks,
then reuse the workspace for the next layer. A compact control changes
only loop order. A second arm uses the original checkpoint's per-head
projection for attention and writes compact F16 KV for later decoding.
It needs the additional projection weights. A third arm reuses projected
rows inside the existing streamed kernel with its original weights and
reduction order.

| Report, 6,144 tokens | Physical rows | Time through prompt logits |
|---|---:|---:|
| Compact, ordinary chunk order | 512 | 11.05 s |
| Compact, one layer at a time | 512 | 11.28–11.31 s |
| Reconstructed attention, compact cache for decode, one layer at a time | 512 | 9.28–9.31 s |
| Fast, ordinary chunk order | 2,048 | 8.27–8.28 s |
| Fast, one layer at a time with projected rows retained | 2,048 | 8.35–8.38 s |
| Existing fast direct call, one pass | 6,144 | 10.51 s |

The one-layer reconstruction trial sampled 11.95 GiB allocated and
retained 11.80 GiB after prefill. The existing fully reconstructed F16
decoder measured 13.44 GiB after prefill. Changing loop order saved
expanded storage, but it added residual copies and command boundaries.
The simpler chunk order at 2,048 rows won the matched comparison.

Fast direct generation now processes fresh prompts in 2,048-row chunks
through the existing streamed-attention range ending at 32,768 keys.
Earlier chunks finish after the final layer's cache write. The last
chunk produces the requested logits, and a single remaining sampling
token takes the ordinary decode path. The decoder uses its existing
compact cache and projections for subsequent appends. The policy
applies to direct generation, cache-only prefill and last-row scoring on
eligible M2 Pro models with `SetFastCachedAttention(true)`.

To reproduce the direct measurement, submit the entire prompt in one
call. Splitting the input in the test driver would measure the driver's
batching decision. The timed interval includes the final vocabulary
download.

```sh
export GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
go test ./nlp/gpu -run '^TestDeepSeekMetalDirectPrefillTail$' -count=1
go test ./nlp/gpu -run '^$' -bench '^BenchmarkDeepSeekMetalDirectFastPrefill$' -benchtime=1x -count=2
```

For correctness, take two token sources through the public direct API.
Check both sides of 2,048 and 4,096 tokens, aligned and ragged tails,
a nonzero-prefix append and exact mode. Score each prompt end and eight
teacher-forced continuations over all 102,400 vocabulary entries. All
270 distributions met cosine ≥ 0.995 and softmax total variation ≤ 0.10
against the parent. The largest parent-to-candidate variation was 0.080.
One greedy choice changed on a continuation after the 6,143-token
report. The parent preferred ID 24 over 21 by 0.0243 logit, and the
candidate preferred 21 by 0.0303. The independent F16 llama.cpp b13435
reference preferred 24 by 0.2640.

Both builds passed 262/270 independent distribution checks. Two
alternate-source continuations at 3,071 and 3,072 prompt tokens moved
above the variation limit, and two at 6,143 and 6,144 moved below it.
The exact-mode and nonzero-prefix control vectors matched their parents
byte for byte. All four public eight-token greedy generations matched
between GoAI builds. For the 6,144-token report the first comparison
took 10.53 s on the parent and 8.33 s on the candidate for all eight
tokens. During the multi-length sweep Metal reported 14.03 GiB and
12.06 GiB allocated respectively after the prompt.

For a longer check, set the context to 33,280 tokens, repeat the
6,144-token report IDs, and submit each prompt once after a 96-token
warmup. The parent and candidate each ran in a fresh process. Times
include the final 102,400-entry vocabulary download. Metal allocations
are sampled after the call and include the resident weights.

| Fresh tokens | Parent | Bounded prefill | Parent allocated | Bounded allocated |
|---:|---:|---:|---:|---:|
| 12,288 | 32.37 s | 20.32 s | 15.16 GiB | 12.75 GiB |
| 16,384 | 50.86 s | 30.53 s | 18.21 GiB | 12.75 GiB |

At 12,288 tokens, 6/9 candidate distributions passed the parent gate.
Against llama.cpp the pass count increased from 5/9 to 8/9, with all
nine greedy choices matching. At 16,384 tokens all nine distributions
passed the parent gate, and both builds passed 7/9 independent checks
with all nine greedy choices matching. A candidate-only whole-prompt
call at 32,769 tokens took 88.81 s with 12.76 GiB allocated. All nine
vocabulary rows passed the independent distribution and greedy checks
at that boundary.

## Long direct appends on M2 Pro

On `d68cf1be`, the compact direct decoder used streamed attention through
32,768 visible keys when fast cached attention was enabled. A complete
2,048-token append immediately after that prefix went back to key-blocked
latent attention. The paged serving decoder could already stream longer
histories. Its policy also ran the first dense block and first routed
block in 512-row batches. The original direct caller ran those blocks
at the full append width.

To separate these choices, append identical tokens to the same trained
compact F16 prefix. Time `StepNLastInto` through the final vocabulary
download, then teacher-force eight more IDs. Run the three arms in
forward and reverse order within one process. On the 19-core M2 Pro
with DeepSeek-V2-Lite-Chat Q4_K_M and Go 1.27.5, the report-suffix
medians for 2,048 new tokens are shown below.

| Cached tokens | Original direct call | Stream all layers | Paged decoder's narrow first two layers |
|---:|---:|---:|---:|
| 32,768 | 16.73 s | 9.65 s | 10.18 s |
| 40,960 | 20.30 s | 11.50 s | 12.15 s |

Score alternate-source suffixes as well. At 40,960 cached tokens, the
original direct path had maximum softmax total variation of 0.155 from
the independent reconstructed-F16 llama.cpp b13435 graph across nine
positions. Streaming every block gave 0.161. Narrowing the first two
blocks raised the maximum to 0.394. Keeping their original direct
batch width while retaining their original attention gave 0.176. The
6,144-token report was repeated to create the cached prefix. Each
suffix was forked at the recorded absolute position.

For a complete 1,024- or 2,048-row tile, every layer of the direct
schedule sees the same number of query rows. To choose how many early
blocks keep their compact attention, restore the
same prefix for each run. At the 40,960-token fork above, sweep the
number of protected blocks while keeping the remaining layers on the
existing streamed kernel. The time covers the public append and its
prompt-end logits. The score columns compare nine complete vocabulary
vectors against llama.cpp at cosine ≥ 0.995 and softmax total variation
≤ 0.10.

| Original-attention blocks | Seconds | Distribution passes | Maximum variation |
|---:|---:|---:|---:|
| All 27 (parent) | 20.28 | 7/9 | 0.155 |
| 0 | 11.47 | 6/9 | 0.161 |
| 2 | 12.23 | 6/9 | 0.176 |
| 4 | 12.86 | 6/9 | 0.222 |
| 8 | 14.15 | 7/9 | 0.156 |

Eight was the first tested depth that recovered the parent's pass
count on this suffix. The errors varied nonmonotonically with the
depth. Freeze the choice before evaluating the held-out token sources.
This direct decoder policy is opt-in via `SetFastCachedAttention(true)`.
It qualifies complete 1,024- and 2,048-row tiles with more than 32,768
and at most 65,536 visible keys. Longer calls can issue
multiple complete tiles. Earlier tiles finish at the final cache write
and the final tile produces the scores. An unaligned starting position can qualify when a complete tile fits.

For a past key visible to all 2,048 queries, one compact head requires
2,048 × (576 + 512) multiply-adds for scores and values. The streamed
alternative uses 2,048 × (192 + 128) plus 512 × (128 + 128) to reconstruct
the per-head key and value once. Applying the latter to 19 of 27 blocks
reduces this part of the arithmetic by about 46%. The count excludes
softmax, masks, expert computation and memory traffic.

For the upper boundary, a second llama.cpp graph keeps a single compact
F16 KV head. Recreate it from the original checkpoint, compare the
untouched tensors byte for byte, and verify all 56,623,104 converted
projection coefficients. Normalize the GGUF ranks and check the final
file digest against the [previously qualified split projection](#complete-wide-tiles-beyond-32768-keys).
At overlapping 32,768- and 40,960-token prefixes, this graph and the
original independent per-head F16 graph agreed on 18/18 greedy choices
and passed 17/18 distribution comparisons. The upper reference is
identified separately in the results.

The benchmark below prepares a trained prefix outside the timed section.
Each iteration replaces the suffix at the same absolute position and
downloads its full final vocabulary.

```sh
export GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
go test ./nlp/gpu -run '^TestDeepSeekMetalLongDirectAppend$' -count=1
go test ./nlp/gpu -run '^$' -bench '^BenchmarkDeepSeekMetalDirectFastAppend$' -benchtime=2x
```

First qualify complete tiles starting at or beyond 32,768 keys. Across
22 trained forks around this boundary, all 198 greedy choices matched
the parent. Of the 198 full-vocabulary comparisons,
197 met both parent distribution criteria. The cosine miss was 0.99414
with total variation 0.000020. The largest variation in the sweep was
0.0553. Against the original per-head F16 reference, distribution passes
went from 192/198 to 193/198. Both GoAI builds agreed with 195/198
reference greedy choices. The sweep included aligned and unaligned
prefixes, complete and ragged query widths, and an exact-mode control.

Use the visible key count at the end of the tile to decide when to
switch. With 30,721 cached tokens, adding 2,048 guide tokens reached
32,769 keys and took 15.97 s on the parent and 11.15 s on the candidate.
With 30,000 cached tokens, a 4,096-token code suffix went from 32.14 to
20.24 s. At exactly 32,768 visible keys the control retained its original
logits byte for byte. Across six crossing histories, all 54 candidate
rows passed the parent distribution and greedy checks. Against llama.cpp,
distribution passes went from 54 to 53 and all 54 greedy choices matched.
On the miss, reference and candidate both assigned token 184 over
99.94% probability. Cosine was 0.99315 and total variation 0.00018.

A ragged call can use a complete 1,024-row tile before its final
remainder. At a 32,768-token prefix, 1,025 report tokens took 8.31 s
on the parent and 6.31 s with this partition. For 4,095 report tokens,
the parent took 34.22 s. Taking a 2,048-row tile and leaving the whole
tail together took 28.92 s. Taking an additional 1,024-row tile took
26.91 s. All nine positions for each of those two prompts passed the
parent and independent distribution and greedy checks. A separate set
of eight forks, including previously unused repository guide and code
sources, passed all 72 parent and reference distribution checks under
the selected full-tile policy. Both builds matched 70/72 reference
greedy IDs.

Repeat the two sensitive 2,048-token forks in reverse implementation
order. After 32,768 cached report tokens, median time through the final
logits went from 16.64 s (16.49–16.78) to 11.78 s (11.76–11.81).
For the alternate suffix after 40,960 cached tokens, it went from
20.42 s (20.22–20.62) to 14.13 s (14.05–14.21). Each repeated fork
reproduced its earlier nine full-vocabulary rows bit for bit within
that build.

With the public greedy `Generate` call, submit the entire 40,960-token
report in one request. Use a 44,032-token context, warm each process
with 96 tokens, and generate eight tokens. In one run per GoAI build,
latency fell from 161.85 to 138.64 s. The eight token IDs matched both
the parent and llama.cpp. To check a longer prefix that the candidate
wrote itself, continue a common 32,768-token cache to 40,960 tokens with
each implementation. The appended F16 KV rows were byte-identical across
the first nine layers. The first difference was in layer 9 (zero-based),
whose input includes the output of the first streamed block.

Cross the prefix writer and suffix reader on two forks after 40,960
tokens. For the report suffix, all four writer/reader combinations
passed 8/9 reference distribution checks and matched all nine greedy
choices. For the alternate suffix, all four passed 7/9 and matched 7/9
greedy choices. The maximum variation on that suffix was 0.1550 with
the parent producing both prefix and suffix, and 0.1537 with the
candidate producing both.

For the upper boundary, restore a candidate-generated 65,536-token
cache into each decoder and fork it at seven combinations of prefix depth and append width, using
the same saved bytes in both arms. One 2,048-token report append after
63,488 cached tokens took 29.89 s on the parent and 20.41 s on the
candidate. An alternate-source append at the same depth took 29.89 and
20.40 s. After 64,512 cached tokens, a 2,048-token append could use
one complete streamed tile before reaching the limit, taking 26.31 s
against 30.32 s on the parent. The 512-row control after 65,536 cached
tokens reproduced all nine parent vectors bit for bit.

All 63 upper-boundary rows passed the parent distribution and greedy
checks. Against the independent compact F16 reference, both builds passed
62/63 distribution checks and all 63 greedy checks. These are isolated
append timings excluding creation and restore of the common prefix.

## All-row prefill on M2 Pro

On `0584220da`, the compact DeepSeek-V2-Lite fast decoder divided long
fresh prompts into physical batches for generation. A caller asking for
all vocabulary rows with `StepN` or `StepNInto` submitted one large pass.
Both the activation scratch and the device vocabulary matrix grew with
the complete prompt. A 6,144 × 102,400 F32 score matrix occupies 2.34 GiB,
above the single-buffer limit of the Metal bridge.

Test the operator layout separately from the scoring schedule. On a
19-core M2 Pro, project the transient per-head K/V into native 8 × 8
fragments and stage both matrices together in threadgroup memory. The
full attention call with 2,048 queries after a 32,768-token prefix took
265 ms against 282 ms on the parent. The two kernels agreed on every
output bit. With a trained 6,144-token report the median direct time
through the final vocabulary changed from 8.18 to 8.09 s in two fresh
processes per arm. The request-level gain did not justify changing the
Metal kernels.

Next hold the prompt, weights, output buffer and context fixed. Compare
one large model pass, a vocabulary projection split into smaller batches,
and physical model batches whose outputs are appended to caller storage.
Warm with 96 tokens, require zero prompt reuse, and time through the CPU
download. Use the same GGUF and explicit IDs for each engine. In the
independent llama.cpp b13435 driver, set the output flag for every query
row. The final prompt row alone cannot detect an omitted or invalid
earlier row.

For the 4,096-token report, the original all-row pass took 8.03–8.11 s.
Bounding only the vocabulary projection to 512 rows took 7.89 s in one
trial. Using the existing 2,048-row streamed model batches took
6.80–6.82 s in the counterbalanced comparison, before the final-row
projection check below. Metal allocations after the calls were 15.31 GiB
for the original schedule and 13.24 GiB for streamed batches. Both
include model weights. The caller also owned 1.56 GiB of F32 scores.

Nonzero prefix positions expose a separate problem. Score 4,094 new
report tokens after a 4,096-token prefix, following earlier report and
alternate-source requests in the same process. The parent returned
830 nonfinite vocabulary rows in two public runs. A diagnostic replay
found a finite first layer's compact cache and nonfinite entries in
the second. Which row failed first varied across runs. Batching restored
finite values in all 4,094 rows and both sampling paths. Padding private
half-precision matrix products in a diagnostic also completed the
sequence. Substituting native attention value products alone still
failed. The working scheduling change uses complete 2,048-, 1,024-
and 512-row passes where the per-head streamed kernel can run, and
preserves supported one-row-short passes below the long-context cutoff.

On the same-token continuation ending at 6,144 after 2,048 cached tokens,
the complete all-row call improved from 10.37 to 7.92 s in one paired
run. The public last-row call also uses the bounded schedule. The compact
F16 cache persists in both cases. The full-score decoder writes adjacent
slices of caller storage and the resident greedy verifier reduces each
device tile before its score buffer is reused. At 6,144 and 7,168 fresh
tokens the bounded scorer returned all requested rows in an initial
trial. For 6,144 tokens, the caller's 629,145,600 F32 elements exceed
the maximum elements in one F32 device buffer. Tiling bounds the device
scratch while the host output still contains every row.

Check single-row and batched arithmetic separately. On the parent, the
normalized final hidden vectors at 128 and 2,048 report tokens were
byte-identical between scoring paths. The multirow vocabulary projection
differed from its one-row counterpart by up to 0.037 logit on the 128-token
history. After matching the physical transformer passes, the compact fast
path also projects the final score row with its sampling kernel. Compare
the entire final vocabulary and four continuations, including ragged
inputs. The score corpus checks every prompt position against the reference
at cosine ≥ 0.995 and softmax total variation ≤ 0.10. Greedy agreement and
next-token negative log likelihood are recorded separately.

```sh
export GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
go test ./nlp/gpu -run '^TestDeepSeekMetalFullPrefillRows$' -count=1
go test ./nlp/gpu -run '^$' -bench '^BenchmarkDeepSeekMetalFullPrefill$' -benchtime=1x -count=1
```

Ten trained scoring histories covered 30,135 returned rows, including
guide text, source code, a repeated report, cached continuations, an
exact-mode control and a matrix larger than 2 GiB. Every candidate
score was finite. The parent completed eight of these histories with
finite full scores. It produced 2,431 nonfinite rows on a 3,071-token
guide input and rejected the single 6,144-row device buffer. The
4,094-row failure above depended on the preceding request sequence;
the isolated qualification process completed that case on the parent.

On the 20,920 positions available in both builds, the candidate passed
20,816 parent distribution checks and kept 20,845 parent greedy IDs.
Against the same independent F16 graph, distribution passes moved from
20,437 to 20,402. Both builds matched 20,648 independent greedy IDs.
The maximum independent variation on the paired parent rows was 0.515.
Across all 30,135 candidate rows, including the two additional matrices,
the maximum was 0.333. The candidate passed 29,504 independent
distribution checks and matched 29,770 independent greedy IDs on that
full set. The exact-mode control reproduced all 2,560 parent rows bit
for bit. The opt-in fast path reproduced the full last-row vocabulary
and all four continuation vectors between its two APIs on the other
nine histories.

Repeat the all-row timings through the host download in reverse process
order on the same M2 Pro (Go 1.27.5, 96 warmup tokens, context 8,192).
On the report-length sweep, the medians of two observations per arm were
3.69 → 3.33 s for 2,049 rows and 7.96 → 6.79 s for 4,096. At 2–512 rows
the largest absolute change in a median was 2.1 ms. In a separate
fresh-process comparison, GoAI took 6.98 and 10.88 s for 4,096 and 6,144
rows. llama.cpp b13435 took 6.25 and 9.98 s at physical width 512, and
5.84 and 9.33 s at width 2,048. Both engines materialized every host row.

For long-prefix scoring, restore the same trained compact KV bytes in
each GoAI build and exclude prefix construction from the timer. Build
the reference cache from the identical report tokens using F16 K/V.
The following are single observations per engine and history, in seconds.

| Cached tokens | New rows | Input | Parent | Bounded scorer | llama.cpp b13435, width 2,048 |
|---:|---:|---|---:|---:|---:|
| 16,384 | 4,096 | Code | 28.24 | 14.37 | 12.95 |
| 32,768 | 1,024 | Report | 8.74 | 6.85 | 4.89 |
| 32,768 | 2,048 | Alternate text | 17.71 | 12.64 | 10.09 |
| 32,768 | 2,049 | Code | 17.70 | 12.68 | 9.69 |

The candidate produced finite scores and matched all 9,217 host greedy
IDs in the resident verifier. Its full-score and sampling projections
agreed bit for bit at the end of each history. Against llama.cpp both
builds matched 9,073 greedy IDs. Distribution passes moved from 8,938
to 8,929. These results apply to the opt-in compact DeepSeek path.

## Default compact prefill on M2 Pro

On `6d23ffc3c`, disabling fast attention left the direct compact
DeepSeek-V2-Lite decoder with an unbounded physical pass. A 3,071-token
guide produced 2,431 nonfinite vocabulary rows, starting at row 640. Its
last-row-only call also returned nonfinite scores. A separate 6,144-token
report needed 2.34 GiB of F32 scores and exceeded the signed byte limit
of a single Metal buffer.

Compare one large pass with 512-, 1,024- and 2,048-row passes. For the
same fresh 6,144-token report the three bounded schedules took 13.68,
13.19 and 13.00 s respectively through the host download in a
single-process-per-width screen. The default scorer uses at most 2,048
rows per pass on the M2 Pro compact model that supports wide prefill.

Vary the final pass separately. On 2,049 alternate-source tokens and
4,097 code tokens, leaving a one-token final pass changed the last
vocabulary and the subsequent continuation vectors. Reserving 513 rows
for the last pass changed all 513 of those vocabulary rows. Splitting
the penultimate pass at 1,024 rows reproduced every original vocabulary
row and all four continuations on both histories. Large requests now
keep at least 1,024 rows in the last pass. Inside an uneven pass, pad
only the private half-precision operands of the existing expanded matrix
products to a multiple of 64. Copy back the logical rows. A separate
padding-only control recovered the guide with the original pass size.
These controls do not identify a unique faulty driver operation.
[Apple's MPS matrix multiplication dimensions](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrixmultiplication)

Eight trained scoring histories covered 26,621 rows, including two
nonzero prefix lengths and the oversized host matrix. All candidate
scores were finite. All 17,406 rows from the six fully finite parent
histories and their four continuations were byte-identical across builds.
Against llama.cpp b13435 with F16 K/V, 26,161 candidate rows passed the
cosine and total-variation thresholds above and 26,321 agreed on the
greedy token. On the 6,144-token report the independent graph at width
512 took 9.94 s and GoAI took 13.07 s, one observation per engine.

Repeat a fresh 4,096-token report and a 4,096-token append after a
2,048-token alternate-source prefix in parent, candidate, candidate,
parent process order. Fresh medians were 7.972 and 7.949 s. Append
medians were 9.507 and 9.532 s. On the fresh call, end-of-call Metal
allocations fell from 14.47 to 13.21 GiB. The caller owned another
1.56 GiB of F32 scores in both builds. The measured gain here is
capacity and finite results, with timing differences below 0.3%.

```sh
export GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
go test ./nlp/gpu -run '^TestDeepSeekMetalExactFullPrefillRows$' -count=1
go test ./nlp/gpu -run '^$' -bench '^BenchmarkDeepSeekMetalExactFullPrefill$' -benchtime=1x -count=1
```

## Unaligned serving prefixes on M2 Pro

A 96-token warmup followed by four generated tokens left 99 reusable KV
rows in a single serving slot. Resuming a 6,144-token report at that
offset with 512-row batches produced an invalid first token on main
(e0726c7e). Disabling reuse or changing the warmup to 64 tokens produced
finite output. Holding the inputs fixed, inspect the first affected
batch. Its padded query and key dimensions were 525 and 624. The first
nonfinite residual was in logical query row 384. The first four tiles
could see 227, 355, 483 and 611 keys.

Force the existing native score and value products independently on
uneven tiles. Changing only the score product still failed. Changing
only the value product restored finite residuals. Use the native value
product for uneven compact F16 tiles at these lengths. When the last
tile has room, shift three rows from the first tile to the last. For
this request the tile counts become 125, 128, 128, 128 and 16. The four
later tiles have aligned query and visible-key dimensions. The number of
dispatches stays constant.

On a 19-core M2 Pro with Go 1.27.5, DeepSeek-V2-Lite-Chat Q4_K_M,
one slot, context 8,192, batch and microbatch 512 and speculation off,
first text took 12.20 s with the conservative value fallback and 10.97 s
with the adjusted tiles (two fresh processes each). With reuse disabled,
parent and candidate took 10.89 and 10.88 s. A separate six-request
fork/repeat trace through four greedy output tokens took 23.26 s on
GoAI and 18.82 s on llama.cpp b13435. All six output texts matched.

All 24 cold vocabulary rows were byte-identical to the parent. Against
independent llama.cpp scores, all 24 cold and 24 cached rows agreed on
top-1, with minimum cosine 0.99726 and maximum total variation 0.03767.
Across 12 additional cached lengths from 19 to 1,003 rows, the cached
and fresh paths agreed on all 48 teacher-forced top-1 predictions
(minimum cosine 0.99843, maximum total variation 0.07116).

```sh
export GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
go test ./backend/metal -run '^TestMetalLatentPrefillTiles$' -count=1
go test ./nlp/gpu -run '^TestDeepSeekMetalUnalignedCachedPrefill$' -count=1 -v
```

## Reconstructed F16 prompt tiles

On `448d50a43`, the reconstructed F16 DeepSeek benchmark issued one
`StepNLastInto` per 512 tokens. Passing a whole document to `Generate`
on the same decoder produced one device pass. Two 6,144-token documents
sharing their first 4,200 tokens had no common *complete* pass, so the
direct prefix cache repeated the second prefill. The cache could still
restore an exact duplicate.

Use DeepSeek-V2-Lite-Chat Q4_K_M on a 19-core M2 Pro, Go 1.27.5.
Screen 512-, 1,024- and 2,048-row physical passes on the same trained
requests. With a 2,048-row cap, compare taking a one-token tail with
leaving at least 1,024 rows in the last pass. In a six-prompt sweep of
guide, code and report inputs from 2,049 to 6,151 tokens, the short-tail
arm changed score bits on five prompts. The balanced schedule reproduced
all four original vocabulary rows on every prompt. The decoder applies
the cap to the reconstructed F16 geometry measured here.

The original kernel-only comparison in #2410 used a Go overlay for
`metal_bridge.m`. Rebuilding that setup with a native dispatch marker
showed that the marker was absent from the executable. Its timings
cannot establish the effect of extending the 32-query F16 kernel.
The Go tile-schedule and hidden-row checks used separate controls.

Repeat the comparison at `448d50a43` with the Objective-C source in the
checkout. Verify the loaded pipeline and its query/key dimensions. Each
process warmed with 96 tokens, then generated four teacher-forced scores
on 6,144- and 12,288-token inputs at context 16,384. Run the existing
dispatch, extended dispatch, extended dispatch and existing dispatch in
fresh processes for each schedule. At 12,288 tokens the unbounded
schedule took 19.93 s with the existing kernel and 19.82 s with the
32-query F16 kernel. At width 2,048 the corresponding times were
20.38 and 20.21 s. All four vocabulary hashes per measured request
matched across arms within each schedule. The whole-request difference
at 12,288 tokens was under 1% in both comparisons.

For hidden-state consumers, compare `StepNHidden` with the normalized
activations from each physical pass. The parent returned the wrong first
hidden row on a 2,049-row compact prompt. It also overwrote the first row
when projecting the final sampling logit on a 64-row compact fast pass.
Download hidden rows before the next tile uses their scratch and use
separate normalization scratch for that last projection. A trained
regression checks every hidden and vocabulary row in both cases and
across a 3,072-token reconstructed prompt.

With `WithFullF16MetalGGUFKV()` and `WithDeepSeekPrefixCache()` enabled
in both builds, warm each process with 96 tokens, then time six
`Generate` requests through four greedy tokens. Use an 8,192-token
context and fresh processes in parent, candidate, candidate, parent
order. Seconds below are the medians of two observations per build.

| Direct request | Parent | Bounded tiles |
|---|---:|---:|
| Initial 6,144-token document | 8.15 | 8.24 |
| First fork, 4,200 shared tokens | 8.02 | 3.24 |
| Exact repeat | 0.100 | 0.099 |
| Longer fork, 6,350 tokens | 8.65 | 3.74 |
| Shorter prompt, 4,097 tokens | 5.13 | 2.94 |
| Unrelated 2,048-token prompt | 2.40 | 2.40 |
| **Six-request total** | **32.44** | **20.66** |

The six greedy continuations matched across all four processes. Metal
allocation at the end of the trace fell by 0.96 GiB. This is a warm
prefix and retained-memory gain. The initial document took 0.09 s longer.

Compare the six prompt-end vocabularies and three teacher-forced
continuations per prompt outside the timer. All 24 candidate rows were
byte-identical to the parent, with and without prefix reuse. All 24
agreed with llama.cpp b13435 on top-1 (minimum cosine 0.99757, maximum
total variation 0.03790).

For a separate capacity check, request all 6,144 vocabulary rows through
`StepNInto`. The parent tried to allocate a single Metal buffer of
629,145,600 F32 elements and returned an invalid-buffer-length error.
The bounded call completed in 11.00 s including the host download. Hash
each vocabulary row, then feed four fixed continuation tokens. Every
one of the 6,148 row digests matched separate 2,048-token parent calls.

```sh
export GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
go test ./nlp/gpu -run '^TestDeepSeekMetal(HiddenRowsAcrossTiles|PrefixForkScores)$' -count=1 -v
go test ./nlp/gpu -run '^$' -bench '^BenchmarkDeepSeekMetalReconstructedPrefixFork$' -benchtime=2x -count=1
```

## Reconstructed KV in the HTTP server

On `d3e33c331`, the batched DeepSeek-V2 server stored a 512-feature
latent and a 64-feature rotary key per token and layer. The direct
decoder could instead store 192 key features and 128 value features per
head. To price this change in the server, compare the ordinary paged
server, its one-slot contiguous adapter with compact KV, and the same
adapter with reconstructed KV. Hold the GGUF, prompt IDs, context and
generator fixed. After a 96-token warmup, a cold 6,144-token report
at batch and microbatch 512 reached first text in 10.85, 11.12 and
9.15 s respectively (one screen per configuration on a 19-core M2 Pro).
The isolated adapter trial still advertised compact memory costs.

The supported `--mla-cache reconstructed` layout allocates distinct
rectangular K and V matrices for each slot and layer. The memory planner
charges 276,480 bytes per token across 27 layers in this model, and
calibration records the layout in its cache key. For a mixed batch,
evaluate attention against each slot's own positions, then route all
residual rows through the feed-forward layer together. Test prefix copying
with a partial-page length because key and value rows have different
widths. Release the slots only after reading all continuation scores.

A 96-token warmup produced an invalid first token in an early native
trial at context 16,640, with both 512- and 2,048-row budgets. The same
request succeeded at context 8,192. Holding the inputs and larger
context fixed, allow the M2 Pro recorder to pad its private expanded
matrix operands to a multiple of 64. The warmup succeeded, as did a
sweep from 64 through 513 tokens. Check individual projection widths because
two ragged slot spans can add up to an aligned batch. The operator
continues to read and publish the logical token rows.

For Go callers, pass `gpu.WithMetalReconstructedMLA()` to both
`gpu.ProfileGGUF` and `gpu.NewBatchedMetalFromGGUF`. The library
accepts one contiguous cache per slot with this option. In HTTP
comparisons, record slot count, per-slot context, shared capacity,
prompt-cache hits and startup layout for each process. llama.cpp
distinguishes per-sequence and unified storage in its server options.
[llama.cpp b13435 server options](https://github.com/ggml-org/llama.cpp/blob/b13435/tools/server/README.md)

At batch 512 and 2,048, run a six-request trace spanning 2,048–6,350
tokens with document forks, an exact repeat and an unrelated control.
Run it once cold and again with prefix reuse. Save the prompt-end distribution and three more
teacher-forced rows separately from HTTP timing. Across the four
conditions all 96 rows agreed with llama.cpp b13435 on top-1 and met
cosine ≥ 0.995 and softmax total variation ≤ 0.10. The minimum cosine
was 0.99758 and the maximum variation was 0.03869.

Measure one slot at context 16,640 with speculation off, zero cached
tokens, a 96-token warmup, and four greedy outputs. Request batch and
microbatch limits of 2,048. Run parent, reconstructed, llama.cpp b13435,
llama.cpp, reconstructed, parent in fresh processes. The default compact
server caps physical passes at 512 rows on this schedule. Reconstructed
and compact fast can use wider passes. Times are median seconds to first
nonempty HTTP text. The compact fast column is a separate single-process
control. All four measured output texts matched across the engines.

| Input tokens | Default compact | Compact fast | Reconstructed | llama.cpp |
|---:|---:|---:|---:|---:|
| 2,048 | 2.81 | 2.38 | 2.43 | 2.38 |
| 6,144 | 10.86 | 8.17 | 8.20 | 8.31 |
| 12,288 | 30.78 | 20.28 | 20.13 | 20.26 |
| 16,384 | 48.25 | 30.50 | 30.54 | 30.29 |

For a width-controlled comparison, reserve two 8,192-token slots and set
both batch limits to 512. Submit independent 6,144-token requests from
a client barrier with prompt reuse off. Wall time through both fourth
tokens was 22.4 s with default compact KV, 21.0 s with compact fast,
18.5 s with reconstructed KV and 18.0 s with llama.cpp (two processes
per arm). The same binaries ran a separate 128-output request. After
first text, elapsed time per remaining token was about 17 ms for the
default, 25 ms for reconstructed KV and 22 ms for llama.cpp. Long
outputs can therefore consume the prefill saving.

To repeat the trained ragged regression and the split/fused, multi-slot
fork test on Metal, run the following commands.

```sh
export GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
go test ./nlp/gpu -run '^TestDeepSeekMetalReconstructedServingPrefill$' -count=1 -v
go test ./nlp/gpu -run '^TestQuantDeepSeekV2MetalFromGGUF/(Split|Fused)/ReconstructedBatch$' -count=1 -v
go test ./nlp/gpu -run '^$' -bench '^BenchmarkDeepSeekMetalServingKVLayout$' -benchtime=1x -count=1
```

## Precision of reconstructed query tiles

At the last layer of DeepSeek-V2-Lite-Chat Q4_K_M on a 19-core M2 Pro,
capture the query buffer after RoPE. Split each head into its 128 leading
features and its 64 rotary features. At widths 63, 511, 512, 1,024,
2,047 and 2,048, every sampled leading 8 × 8 fragment survived a
binary16 round trip exactly. None of the rotary fragments did.

In a separate instrumented serving run, read the classifier flags after
GPU completion for the 6,144- and 16,384-token requests. Across 234
eligible layer calls, all 119,808 tiles qualified for the half-input
product. Time the requests again without reading back those flags.

For reconstructed F16 KV, the decoder checks each live 64-query tile
of each head on the GPU. When all leading values are finite and exactly
representable, use half matrix operands for those first 128 features.
The rotary features use F32 operands. A tile containing an inexact
leading value takes the ordinary F32 product at its previous 32- or
64-query width. Both pipelines accumulate into
F32 in feature order and compute the softmax and the value product in
F32. The 16 heads need 512 bytes of flags for a 2,048-row pass. This
path covers 321–2,048 queries with 4,096–32,768 visible keys on the
measured M2 Pro geometry.

Compare the decision cost using synthetic queries with exact leading
features and full-precision rotary features. For 2,048 queries and
16,384 keys, the ordinary call took 128.9 ms. Branching per 8 × 8
fragment took 302.3 ms. Branching between two implementations inside
one shader took 132.4 ms. A separate GPU classifier followed by two
specialized pipelines took 75.6–75.7 ms, including both launches.
Each pipeline tests the same flag, so only one writes each tile.
All six sampled geometries reproduced every ordinary output bit.
These timings establish the effect of specialization. Determining the
actual register count or occupancy requires a hardware profile.
[Apple's Metal shader specialization guidance](https://developer.apple.com/videos/play/tech-talks/111373/)

A separate screen rounded all queries or both queries and probabilities.
These variants also reduced operator time but changed trained vocabulary
rows. Adding a second half product for the query rounding residual raised
16,384-token first-text latency to 46.44 s in a single trial. Direct
device fragment reads and repacking K/V before attention also slowed the
measured operator. The slot cache keeps its original per-head layout.

Use one gollama slot with reconstructed F16 KV, context 16,640, batch
and microbatch 2,048, cold prompt caches, speculation off and four greedy
outputs. Warm with 96 tokens, then submit the 6,144-token report twice
without cache reuse, followed by its 12,288- and 16,384-token extensions.
Run parent, candidate, llama.cpp b13435, llama.cpp, candidate, parent
in fresh processes. All timed text digests matched and the servers
reported zero reused tokens. The table gives median seconds from
submission to first nonempty HTTP text on the 19-core M2 Pro.

| Prompt | Parent | Checked query tiles | llama.cpp |
|---|---:|---:|---:|
| First 6,144-token request | 8.23 | 7.62 | 8.32 |
| Second 6,144-token request | 8.14 | 7.56 | 8.31 |
| 12,288 tokens | 20.12 | 17.31 | 20.26 |
| 16,384 tokens | 30.54 | 25.14 | 30.29 |

For the four report lengths 2,048 through 16,384, compare all 102,400
scores at the prompt boundary and three fixed continuation steps.
All 16 candidate rows were byte-identical to the ordinary path. All 16
passed cosine ≥ 0.995 and softmax total variation ≤ 0.10 against
b13435 and chose its top token. The check is automatic with the
reconstructed layout. The compact layout uses its existing dispatch.

```sh
export GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
go test ./backend/metal -run '^TestMetalReconstructedFastQK$' -count=1 -v
go test ./nlp/gpu -run '^$' -bench '^BenchmarkDeepSeekMetalServingKVLayout$/^reconstructed-16k$' -benchtime=1x -count=1
```
