# DeepSeek-V4: CPU reference, Metal experts and bytes per token

`nlp.QuantDeepSeekV4` decodes DeepSeek-V4 (`deepseek4`) on the CPU. It is the
reference for [Metal expert offload](#mapped-iq-experts-on-metal) (#2322).
Use `gollama -ngl 0` for the CPU reference. Metal also supports
[Q8_0 and Q5_K prompt projections](#mapping-the-attention-inputs).
[Shared-key attention](#shared-key-attention-on-metal) can run on Metal.
Routing, sparse selection and shared experts stay on the host.
There is no full GPU decoder yet.

## What differs from DeepSeek-V2

- Four residual streams replace the single one. Hyper-connections join them
  before each block part and mix them after it.
- All heads share one key per position, which is also the value.
- Every layer reads a window of 128 positions. Most layers also read
  compressed blocks: one key per 4 positions, of which a small indexer picks
  the best 512, or one key per 128 positions, all of which are read.
- The first three layers select experts by token ID from a table. The router
  still computes their weights.

## Comparison with llama.cpp

`internal/testutil.EncodeDeepSeekV4GGUF` writes a small checkpoint with five
layers that covers all three attention forms, the token table and the clamped
experts. Heads are 512 channels wide as in the real model. llama-server
b13171 and GoAI read the same file and token IDs. We compared 12 greedy tokens
and the log probabilities of all 64 tokens after the prompt.

| Weights | llama.cpp run | Prompts of 3 to 300 tokens | Largest difference |
|---|---|---:|---:|
| F32 | CPU, F32 KV, no flash attention | 13 of 13 equal | below 0.0001 |
| Q8_0, BF16, MXFP4 | CPU, repacked weights | 10 of 13 equal | 0.57 |
| Q8_0, BF16, MXFP4 | CPU, `--no-repack` | 6 of 13 equal | 0.88 |

llama.cpp also quantizes the activations for quantized weights, so its own two
runs differ from each other as well. The test therefore uses the F32 file.

Two details matter when repeating this:

- `-ngl 0` alone still sends large prompts to Metal. `--device none` does not.
- With few indexer heads, several blocks score exactly zero, because negative
  matches count as zero. llama.cpp's choice between equal scores is arbitrary.
  With 4 indexer heads this changed the output, with 16 it never occurred.
  The real model has 64.

The loader also accepts the headers of a real DeepSeek-V4-Flash file, with all
1,328 tensors. The smaller full checkpoint below has 83 GB and the test machine has 32 GiB.
The CPU measurements below use a four-layer extract of trained weights.

## Bytes per token

Counted from the headers of two DeepSeek-V4-Flash files (43 layers, 256
experts per layer, of which a token uses 6). Sizes are in GB.

| Weights | UD-IQ1_S | UD-Q8_K_XL |
|---|---:|---:|
| Routed experts, all | 75.55 | 147.17 |
| Routed experts, read per token | 1.77 | 3.45 |
| Attention projections | 4.82 | 9.20 |
| Shared experts | 0.80 | 2.16 |
| Compressors and indexer | 0.54 | 0.98 |
| Hyper-connections | 0.14 | 0.14 |
| Output | 0.30 | 1.06 |
| Routers, tables and norms | 0.10 | 0.10 |
| **Read per token** | **8.46** | **17.08** |

The attention projections, not the experts, are the largest part. The query
and output projections of each layer are low rank, but most of them stay in Q8_0 even in
the smaller file.

At 200 GB/s, the nominal bandwidth of an M2 Pro, the smaller file is limited
to 24 tokens per second, if all weights are in memory. They are not on this
machine, so experts would have to come from the SSD. A GPU decoder should be
measured against this limit on a machine with at least 96 GiB.

## Wide Q8_0 prefill on M2 Pro

The CPUQ8K backend used its exact ARM64 kernel only up to 128 outputs.
Wider Q8_0 attention projections fell back to a separate GGUF call per
prompt token. On M2 Pro, strict batches of 4–32 rows can decode each
weight once per four inputs while retaining each input's single-row
accumulation order. Before the native worker team exists, Go workers
divide the output columns. Each worker advances by the full output
width between rows. After the first resident projection, both performance
clusters can work on a wide projection.

A prototype using ordinary batched GGUF matrix products for Q8_0 and
the IQ expert formats changed final logits. Another prototype kept
single-row IQ dot products and shared only the scheduling. The latter
matched but made little difference. Both were discarded.

On Go 1.27.5, compare against d311ba4bc on the Apple M2 Pro. Run

```sh
go test ./backend/cpuq8k -run '^TestQ8ExactProjection$' -bench '^BenchmarkQ8WideProjection$' -cpu 8 -count 4 -benchtime 250ms
```

For 4096 outputs and 1024 inputs, median projection time at 32 rows
fell from 3245 to 896 µs. At four rows it fell from 418 to 238 µs.

For the model comparison, open the first four trained layers of
DeepSeek-V4-Flash UD-IQ1_S in each process. Use six launch pairs,
alternating which build runs first. Start a new decode state per prompt.
Use token (97 + 311 × i) modulo 32000 starting at i = 0, in chunks of
32 as in Generate. Time through the final prompt logits. After each
prompt feed four fixed tokens 97 through 100. Hash all five full
vocabulary rows as little-endian FP32 after checking finiteness.

| Prompt in launch order | Parent median ms | Revised median ms |
|---|---:|---:|
| 32, first use | 1008.96 | 867.21 |
| 4 | 121.45 | 99.24 |
| 7 | 209.38 | 175.09 |
| 32, warm | 895.46 | 735.05 |
| 129 | 3604.29 | 3039.94 |

All 30 paired prompt comparisons matched exactly. The last case crosses
the 128-token compression boundary with a single-token tail. Single-token
decode still takes the existing path. These timings apply to the CPU
extract only. These results do not cover the full model or GPU execution.

For a held-out HTTP check use `gollama -ngl 0 -np 1 -c 1024 --no-mmproj
--spec-type none` on the same extract. Run four alternating launch pairs.
In each process send 16, 64 and 33 prompt tokens to `/completion` in
that order, using (131 × i + 212) modulo 30000 and eight greedy outputs
with EOS ignored. All 24 responses matched their corresponding token IDs.
Median request times fell from 754 to 687 ms, 2096 to 1806 ms and
1189 to 1024 ms respectively. These include the eight output tokens.

## Mapped IQ experts on Metal

For #2322 the model can call `MapExperts` once before serving, then
`Close` before closing the GGUF handle. Metal reads the original mapped
IQ1_S gate and up tensors and IQ3_XXS down tensor. The first kernel
computes both projections and applies clamped SwiGLU. The second projects
the selected rows back to the model width. The CPU adds their weighted
contributions in expert order. No dense copy of the expert banks is needed.

On the M2 Pro with Go 1.27.5, the first three feed-forward stages took
565 ms of a warm 32-token CPU pass. All four attention stages together
took 154 ms. The last layer only runs its feed-forward stage on the
last row. A first prototype mapped the banks on every call. It reduced
prompt time but increased the cost of four subsequent tokens from 166
to 588 ms including logit checks. Retaining the banks removed that cost.
Across three model lifetimes Metal reported 6.64 GB while mapped and
442,368 bytes after each close.

Use the same four-layer extract as above, SHA-256
`af681dd788465ed6506fa2b87c0a76b1b38f9e3589896bd5f77fabb7064a3a21`.
Compare the same binary with and without mapping, six process pairs in
alternating order. Use the same token formula, prompt order and four
teacher-forced continuations as the CPU test. Start each process below
5% GPU utilization. Mapping all four layers took about 10 ms separately.
These are medians, in milliseconds through the last prompt logit.

| Prompt | CPU | CPU with Metal experts |
|---|---:|---:|
| 32, first use | 871.87 | 475.29 |
| 4 | 102.79 | 44.04 |
| 7 | 176.52 | 74.31 |
| 32, warm | 725.48 | 296.64 |
| 129 | 3007.57 | 1239.14 |

All 20 distinct fixed-history positions had the same best token.
The largest absolute probability difference was 0.00309, and maximum
KL divergence from CPU to hybrid was 0.0000303 nats. The Metal kernels
reduce in FP32, so logit bits differ.

Compare `-ngl 0` and `-ngl auto` in the previous HTTP test with four
alternating launch pairs and the same three requests. Median response
times including eight generated tokens fell from 711 to 324 ms (16
input tokens), 1798 to 860 ms (64) and 1029 to 534 ms (33). All 24
responses agreed on the eight token IDs. Median launch to readiness
increased from 251 to 319 ms. These are measurements on the extract.
The full 43-layer model and CUDA execution remain unverified.

For a separate natural-text check, tokenize "The capital of France is
Paris. The capital of Germany is" and take 371 and 2081 tokens of the
repeated text "At low tide, the boats near the harbour entrance wait for
a pilot. The harbour master records the tide and the names of all ships
in the log. " using the checkpoint BPE. Feed both paths the CPU winner
for 16 predictions per prompt. All 48 winners agreed, with a maximum
probability difference of 0.00411 and maximum KL of 0.0000753 nats.
The last prompt exercises selection among more than 512 compressed
blocks. One CPU-first run took 49.67 s for CPU prefill and 21.89 s with
Metal experts.

```sh
go test ./backend/metal ./nlp ./cmd/gollama -run 'IQExperts|DeepSeekV4' -count=1
GOEXPERIMENT=cgocheck2 go test ./backend/metal -run 'IQExperts' -count=5
```

## Grouped attention projections on Metal

For #2322 the 371-token trace on cd4fd966a spent about 1.4 seconds
in three Q8_0 projection shapes. In particular, output factor A was
stored as one stack, but each of eight groups copied its input slice
and ran separately. `MapAttention` maps the stack, query factor B and
output factor B independently before inference on Apple M2 devices.
Other Metal devices retain host projections. The Metal grid assigns
one dimension to the group, one to a 32-token tile and one to eight
output columns. The kernel reads Q8_0 in place, accumulates in FP32 and
writes directly to the combined output. Short chunks, unavailable mappings
and single-token decode still use the host projections.

A separate CPU measurement used layer zero's 24 × 16384 FP32
hyper-connection matrix. With 32 inputs, the median of three 250 ms
runs fell from 4.38 ms and 1156 allocations to 0.42 ms and 33 allocations.
Batching retains the single-row feature order. All values matched at
2, 4, 8 and 32 inputs.

Repeat the four-pair HTTP test above on M2 Pro, Go 1.27.5, with the
same four-layer extract. Compare cd4fd966a and the revised binary, both
using automatic offload. Use the same input formula, eight greedy outputs,
one slot and 1024 context. All responses reported zero cache hits. The
table gives median elapsed request time, including generation.

| Prompt tokens | Parent ms | Revised ms |
|---:|---:|---:|
| 8 | 247 | 243 |
| 15 | 334 | 309 |
| 16 | 324 | 278 |
| 17 | 347 | 285 |
| 32 | 471 | 362 |
| 33 | 512 | 373 |
| 64 | 822 | 558 |
| 129 | 1484 | 998 |
| 371 | 3823 | 2593 |

All 72 requests matched the parent token IDs. Starting Metal at eight
rows changed the second greedy token at that length while saving only
10 ms. The shipped threshold is 16 rows per chunk. FP32 reduction order
still differs, so near-tied tokens may change on other inputs.

For an independent comparison, alternate two pairs of the revised server
and llama-server b10566 (Metal, `-ngl all --skip-chat-parsing`). Disable
prompt caching and request just one token with the same input formula.
Both engines agreed on the first token at 16, 64, 129 and 371 rows. At
371 tokens GoAI took 2.380 seconds and llama.cpp 0.532 seconds. This gap
remains open. These measurements do not cover the full 43-layer model.

```sh
go test ./backend/metal ./nlp ./cmd/gollama -run 'GroupedQ8|DeepSeekV4' -count=1
```

Repeat the natural-text check above with 12 and 2081 tokens. Both
prompts matched all 16 CPU winners at identical histories. The largest
probability difference was 0.00250 on the longer prompt, with maximum
KL divergence 0.0000594 nats. The four-layer model reported 7.07 GB
of Metal allocations while mapped and 442,368 bytes after close.

## Overlapping shared and routed experts

Both experts consume the same normalized activations. Once routing
finishes, the mapped bank can submit the selected experts to Metal
while CPUQ8K computes the shared expert. Each request owns both
destinations. Wait for both computations before adding the weighted
rows to the shared result in the original expert order. Preserve the
synchronous path for unmapped layers and other host contexts.

On M2 Pro, Go 1.27.5, use the four-layer extract above and fb1de3ad2
as the parent. First compare the same layer with the optional overlap
method exposed and hidden. Give both paths identical inputs and routes,
alternate the order within each pair, discard two warmup pairs and
retain eight. Layer 0 uses the token table and layer 3 uses the router.
The median feed-forward time at 32 rows fell from 32.98 to 25.86 ms and
from 33.31 to 26.15 ms respectively. Overlap won at all tested widths
(1, 2, 4, 7, 8, 16, 24 and 32), with identical outputs.

In a separate four-round screen, expanding the 4 KiB IQ1 grid into
128 KiB of floats in advance increased median 371-token prefill from
2077 to 2685 ms on the prompt-only overlap prototype. Retain the
packed grid.

Repeat the prompt protocol above using both expert and attention
mapping, token (97 + 311 × i) modulo 32000 and six alternating process
pairs. The table gives median milliseconds through the last prompt
logits. Model loading and mapping precede timing.

| Prompt | Parent | Overlap |
|---|---:|---:|
| 32, first use | 352.05 | 290.66 |
| 4 | 44.45 | 42.62 |
| 16 | 103.59 | 91.40 |
| 32, warm | 185.35 | 157.48 |
| 129 | 793.23 | 683.26 |
| 371 | 2389.87 | 2034.36 |

All 36 paired FP32 vocabulary digests matched, each covering the
prompt and four fixed continuation steps. In the previous nine-length
HTTP test, all 72 responses matched the reference token IDs. Median
time for 371 input and eight output tokens fell from 2.554 to 2.179 s.
With 64 input and 64 output tokens, four alternating pairs increased
median server-reported decode from 32.50 to 35.90 tokens/s. All eight
64-token continuations matched.

In the separate single-output comparison, two alternating pairs at
371 tokens gave 2.054 s on GoAI and 0.534 s on llama-server b10566.
The two engines agreed on the first token at all four lengths.
The comparison covers only this extract.

```sh
go test -race ./backend/metal ./nlp -run 'IQExperts|DeepSeekV4SharedExpertDispatch' -count=4
```

## Shared-key attention on Metal

For #2322, `MapAttention` can also enable the score, softmax and
value calculation once it maps at least one projection. With 512
channels per head, every head reads the same keys as values. Go builds
one list of visible positions per prompt row. The list includes its
causal window followed by completed compressed blocks or their sparse
selection. Metal runs one threadgroup per row and head. Four SIMD
groups compute the scores, the sink participates in normalization, and
the threadgroup accumulates the visible values. The host still rotates
the output and manages the cache.

In two alternating pairs with the same binary, starting at 64 window
positions gave little benefit at 64 tokens. At 371 tokens it reduced
both prompt and decode time. Use the device when the window buffer
including the new chunk holds at least 96 entries. Fall back to the
host above 1024 visible scores per head or 4096 compressed blocks in
the cache. These bounds limit threadgroup score storage to 4 KiB and
compressed history transfers to 8 MiB per layer per call. A declined
device operation reuses the already selected indices, since evaluating
the indexer again would rotate its query twice.

On the M2 Pro and the trained four-layer extract above, compare
fdd400c8a with this change in four alternating process pairs. Use Go
1.27.5, automatic offload, one slot, context 4096, speculation disabled,
and prompts of (131 × i + 212) modulo 30000 starting at zero. Request
32 greedy outputs with EOS ignored. The table gives median server
prompt time and reported generation rate. Every request evaluated
the complete prompt.

| Input tokens | Parent prefill s | Revised prefill s | Parent tok/s | Revised tok/s |
|---:|---:|---:|---:|---:|
| 371 | 2.070 | 1.851 | 32.70 | 39.41 |
| 1024 | 5.612 | 4.899 | 30.87 | 41.21 |
| 2081 | 11.872 | 10.062 | 26.42 | 38.44 |

All 24 responses matched the reference token IDs. At 2081 tokens
median request time through the last output fell from 13.047 to
10.875 seconds. The nine-length, eight-output test also matched all
72 responses. In the 12- and 2081-token natural-text tests all 32
teacher-forced CPU winners agreed. The maximum absolute probability
difference was 0.00411 and the largest KL divergence was 0.000076
nats. Reduction order differs and near ties can change.

Two alternating single-output pairs at 371 tokens gave 1.811 s on
GoAI and 0.533 s on llama-server b10566. These results cover the
extract only. The full model and CUDA remain unverified.

```sh
go test ./backend/metal ./nlp -run 'SharedKV512|DeepSeekV4SharedKV' -count=2
```

## Grouping IQ expert rows

For #2322 the original 32-row chunks sent six routed assignments
per token. On the four-layer extract, the first three layers averaged
137 to 138 distinct experts for 192 assignments. This left most of an
eight-row tile empty. A two-row prototype reduced the number of weight
passes to about 147 but slowed 371-token prefill from 1.81 to 2.91 s.
Changing load order or unrolling the indexed kernel gave little benefit.

The revised decoder uses up to 256 prompt rows when all expert banks
support the M2 Pro matrix kernels, attention is mapped and CPUQ8K is
active. Host projections still run in chunks of at most 32 rows. For
at least 96 input rows and an average of two or more assignments per
tile, each SIMD group computes eight channels for up to eight inputs
of one expert. Pad missing lanes with the last input, mask their stores
and preserve the existing result order. Other shapes keep indexed
execution. Single-token decode still takes the indexed path.

In a 1024-token sweep, 256-row chunks had a peak process footprint of
about 1.06 GB in macOS `time -l`, versus 1.36 GB for 512 and 1.94 GB
for 1024. These readings exclude some mapped storage. The 1024-row
variant saved little time over 256. At 371 tokens, widening the chunk
alone to 256 took 1.68–1.70 s. Adding the matrix kernels brought that
to 1.24–1.30 s in the two-run screen.

Compare b8d07abd5 with this change on the same M2 Pro, Go 1.27.5 and
four-layer Flash extract. Repeat the preceding 4096-context HTTP test
with 32 greedy outputs in four alternating process pairs. Each input
ID is (131 × i + 212) modulo 30000 and every request evaluated the full
prompt. The table gives medians of the server timings.

| Input tokens | Parent prefill s | Revised prefill s | Parent decode tok/s | Revised decode tok/s |
|---|---:|---:|---:|---:|
| 371 | 1.905 | 1.298 | 40.05 | 40.14 |
| 1024 | 5.179 | 3.295 | 39.98 | 38.03 |
| 2081 | 10.537 | 6.729 | 37.34 | 34.88 |

At 2081 input tokens the 32-output decode rate fell by 6.6%. With
128 outputs in two more alternating pairs, decode varied from 31.3
to 33.9 tok/s before and 32.7 to 36.9 after. Median total request time
fell from 14.32 to 10.47 s. These results support a prefill gain.
The direction of the decode difference depends on the run.

All 24 long responses, four 128-token continuations and the 72 responses
in the nine-length short test matched the parent token IDs. Against the
CPU reference all 32 teacher-forced choices on the 12- and 2081-token
natural prompts matched. Maximum probability drift was 0.00266 and
maximum KL divergence was 0.000086 nats. The matrix reduction can
change near ties.

With a single output at 371 tokens, two alternating process pairs
gave 1.268 s on GoAI and 0.565 s on llama-server b10566. All four
first-token choices matched. The full model remains unmeasured.

```sh
go test ./backend/metal ./nlp -run 'IQRouteTable|IQExpert|DeepSeekV4PromptRows|DeepSeekV4HostProjectionChunks'
```

## Batching host work around Metal

On the four-layer DeepSeek-V4-Flash-UD-IQ1_S extract, CPUQ8K retried
BF16 routing one row at a time. Use the exact GGUF batch product for
8–32 rows and retain the existing fallback for shorter tails. Copy
each embedding into its residual streams and distribute stream RMS,
query RMS and rotary work over independent prompt rows. Within each
row the reduction order stays fixed.

On M2 Pro with Go 1.27.5, the 4096-input, 256-output router at 256 rows
took 16.75 ms in the retry loop and 2.78 ms with 32-row tiles (medians of four
benchmark runs). Allocations fell from 7943 to 229 per call while
allocated bytes rose from 5.02 to 6.48 MB. A single 256-row product
took 2.44 ms but allocated 15.4 MB. We kept the smaller tiles.
In a separate two-pair screen, overlapping CPU key and GPU query
projection saved 13 ms at 371 tokens but cost 12 ms at 129. We
left projection scheduling unchanged.

Compare against ce5fd2fc5 with Metal experts and 12 mapped attention
projections. Use token ID (212 + 131 × i) mod 30000 starting at i = 0.
In six alternating process pairs, start fresh decode states at 32,
129, 371, 371 and 1024 tokens. Median time through final logits fell
from 1226 to 1019 ms on the second 371 and from 3122 to 2581 ms at 1024.
All 30 paired SHA-256 digests matched, each covering the full finite
FP32 logits at the prompt boundary and after each forced ID 212–215.

For HTTP, run gollama with -ngl auto -np 1 -c 4096 --no-mmproj
--spec-type none. Request 32 greedy tokens ignoring EOS and verify
zero cached tokens. Four alternating process pairs gave these medians.

| Input | Parent prefill s | New prefill s | Parent decode tok/s | New decode tok/s | Parent total s | New total s |
|---|---:|---:|---:|---:|---:|---:|
| 371 | 1.252 | 1.049 | 41.15 | 41.21 | 2.008 | 1.802 |
| 1024 | 3.209 | 2.625 | 41.01 | 40.97 | 3.965 | 3.382 |
| 2081 | 6.564 | 5.483 | 38.00 | 38.14 | 7.382 | 6.343 |

All 24 responses matched by token ID, as did 72 responses with eight
outputs at context 1024 for lengths 8, 15, 16, 17, 32, 33, 64, 129
and 371. Decode rates provide no clear evidence of a speedup.

At context 1024 with one output and prompt caching disabled, compare
against llama-server b10566 with -ngl all --skip-chat-parsing. Median
request times in ms across six alternating pairs were as follows.

| Input | GoAI | llama.cpp | GoAI wins |
|---|---:|---:|---:|
| 16 | 96.6 | 70.8 | 0/6 |
| 64 | 277.9 | 287.5 | 6/6 |
| 129 | 414.5 | 376.9 | 0/6 |
| 371 | 1055.0 | 532.2 | 0/6 |

All first tokens matched. The remaining gap grows at 371 tokens.
These timings cover only the extract.

```sh
go test ./nlp -run DeepSeekV4BF16Router -bench DeepSeekV4BF16Router -benchmem -count=4 -benchtime=250ms
```

## Reusing Q8 input fragments

On the M2 Pro, the CPU profile showed mostly waits and native calls.
A wall-clock trace of a warm 371-token prefill on 38ba83c01 attributed
429 ms to the overlapping shared and routed experts and 164 ms to
query B and output A together. Measure the latter projections separately
because their inputs are shared across thousands of output channels.

Keep the 32-row tile. Each SIMD group now loads four input fragments
and uses them for four adjacent eight-column blocks. This preserves
the reduction order. A final partial tile reads its first valid block
again for unused columns and suppresses their stores. Compare groups
of 8, 16, 24, 48, 64 and 192 channels with a scalar dot product.

In a two-pair screen, warm 371-token medians were 1021, 983 and 946 ms
for 8, 16 and 32 output columns. Doubling the IQ expert tile width in
a separate trial increased 129-token latency from 406 to 420 ms with
less than 1% improvement at 1024. Keep that kernel unchanged.

Use Go 1.27.5 with the four-layer Flash extract above. Set
GOAI_BENCH_DEEPSEEK_V4_GGUF to its path. Compare the same benchmark
on both kernels, alternating process order in four pairs. These are
median milliseconds per layer-zero QMatMul including transfers.

| Projection | 32 rows old → new | 115 rows old → new | 256 rows old → new |
|---|---:|---:|---:|
| Query B | 2.62 → 1.44 | 6.52 → 4.93 | 12.55 → 10.27 |
| Output A | 2.68 → 2.08 | 6.40 → 5.83 | 12.62 → 10.10 |
| Output B | 1.58 → 1.33 | 5.46 → 3.67 | 9.78 → 7.11 |

```sh
go test ./backend/metal -run GroupedQ8 -bench GroupedQ8DeepSeekV4 -benchtime=250ms -count=1
```

Repeat the preceding host experiment against 38ba83c01. In six pairs
warm 371-token prefill fell from 1035 to 948 ms and 1024 tokens from
2584 to 2443 ms. All 30 full-logit digest pairs matched. All 96 HTTP
responses matched the parent by token ID. At 16 inputs median prefill
rose from 86 to 88 ms. With 32 outputs and four alternating pairs,
median server timings were as follows.

| Input | Parent prefill s | New prefill s | Parent decode tok/s | New decode tok/s |
|---|---:|---:|---:|---:|
| 371 | 1.051 | 0.983 | 41.31 | 41.40 |
| 1024 | 2.605 | 2.440 | 41.18 | 41.20 |
| 2081 | 5.387 | 5.082 | 37.87 | 38.10 |

For one output against llama-server b10566, median request times
in ms were 95.6 vs 70.6 at 16 inputs, 255.9 vs 287.1 at 64,
385.3 vs 376.3 at 129 and 956.4 vs 532.3 at 371. GoAI won six
of six pairs at 64 and zero at each other length. First tokens
matched across engines. The full model remains unmeasured.

## Mapping the attention inputs

On 264134125, time the two expert paths from a common launch to each
completion. At 256 rows the shared expert finished around 67 ms and the
Metal bank around 76 ms. At 115 rows these times were about 30 and 57 ms.
The shared work already overlaps the longer path. Look next at query A
and shared key/value projection, which run serially.

The M2 kernel now decodes Q5_K pairs from the nibble and high-bit
planes inside the same 32-by-32 tile used for Q8_0. It maps query A
and reuses the Q8_0 path for shared keys and values. The Flash extract
maps 20 attention matrices across four layers. The CPU still handles
these two projections through 32 rows, including short tails. Devices
may decline individual mappings.

On M2 Pro and Go 1.27.5, use the four-layer IQ1_S extract above.
Compare layer-zero CPUQ8K and Metal projections on the same input
(element i is (i mod 31) / 31). Each entry gives median milliseconds
over four 250 ms runs including transfers.

| Projection | 32 rows CPU → Metal | 115 rows CPU → Metal | 256 rows CPU → Metal |
|---|---:|---:|---:|
| Q5_K query A | 1.690 → 1.668 | 6.299 → 1.990 | 15.174 → 3.897 |
| Q8_0 shared key/value | 0.608 → 0.628 | 2.339 → 0.787 | 5.132 → 1.078 |

Set GOAI_BENCH_DEEPSEEK_V4_GGUF to the extract path to repeat the
Metal measurements. The scalar tests cover two Q5_K superblocks per
row, sliced inputs, partial tiles and mismatched formats.

```sh
go test ./backend/metal -run 'GroupedQ' -bench 'GroupedQ(5K|8)DeepSeekV4/(attn_q_a|attn_kv)' -benchtime=250ms -count=4
go test ./nlp -run 'DeepSeekV4Map|QuantDeepSeekV4Chunks'
```

Use the same HTTP protocol as the host experiment above. With four
alternating process pairs, zero cached tokens and 32 greedy outputs,
the server reported the following medians.

| Input | Parent prefill s | New prefill s | Parent decode tok/s | New decode tok/s |
|---|---:|---:|---:|---:|
| 371 | 0.962 | 0.884 | 41.30 | 41.31 |
| 1024 | 2.424 | 2.211 | 41.28 | 41.26 |
| 2081 | 5.063 | 4.620 | 38.20 | 38.22 |

All 24 long and 72 short responses matched the parent by token ID.
With a single output, all first tokens matched llama-server b10566.
The table reports median elapsed request time over six pairs.

| Input | GoAI ms | llama.cpp ms | GoAI wins |
|---|---:|---:|---:|
| 16 | 91.3 | 70.8 | 1/6 |
| 64 | 249.6 | 287.0 | 6/6 |
| 129 | 358.7 | 376.8 | 5/6 |
| 371 | 876.7 | 532.6 | 0/6 |

Logits differ. Repeat the 12- and 2081-token natural prompts, advancing
every path with the CPU winner for 16 decisions each. All 32 choices
matched for each configuration. The longer prompt exposed more drift.
The table shows maxima across its 16 full-vocabulary comparisons.

| Additional mappings | Absolute probability difference | KL from CPU, nats |
|---|---:|---:|
| Neither | 0.00266 | 0.000086 |
| Query A | 0.00778 | 0.000258 |
| Shared key/value | 0.00505 | 0.000101 |
| Both | 0.00709 | 0.000318 |

The changed accumulation order can flip near ties. Use -ngl 0 for
the CPU reference. Full-model quality and performance remain unverified.

## Skipping unused final-layer queries

Every layer must update its sliding window, compressed keys and indexer
state for the full input. Earlier layers must also produce all rows
for the next layer. At the last layer a prompt chunk without logits
can stop after the cache updates. Only the final query contributes to
the first prediction. Skip the other query and output projections,
attention reads and residual stream updates. Select the projection
backend using the original chunk size so the surviving row follows
the same reduction path. Advance its local position, window offset
and rotation slice together.

Compare against 7f811c415 on M2 Pro with Go 1.27.5 using the four-layer
Flash extract and token sequence from the host experiment above. In six
alternating process pairs, warm 371-token prefill through final logits
fell from 877 to 801 ms and 1024 tokens from 2219 to 2029 ms. All 30
paired digests matched across the full FP32 vocabulary at the prompt
boundary and four teacher-forced continuation steps.

On both quantized and floating-point fixtures, run every attention
layout as the final layer. Alternate cache-only and last-query chunks
of lengths 33, 105, 5, 7 and 1. Compare window contents, compressed
keys, pending compressor values and index state exactly with the
all-query path, and compare each retained output within 0.0001.

```sh
go test ./nlp -run 'DeepSeekV4TrailingQueries|DeepSeekV4MapAttention|QuantDeepSeekV4ChunksMatchSteps'
```

Using the preceding HTTP protocol with four alternating pairs and
zero cached tokens, the table gives median prefill in seconds.
CPU uses -ngl 0 with context 1024 and eight outputs. Hybrid uses
-ngl auto with context 4096 and 32 outputs.

| Backend | Input | Parent | Revised |
|---|---:|---:|---:|
| CPU | 32 | 0.726 | 0.693 |
| CPU | 129 | 2.818 | 2.657 |
| CPU | 371 | 8.058 | 7.629 |
| Hybrid | 371 | 0.908 | 0.847 |
| Hybrid | 1024 | 2.207 | 2.024 |
| Hybrid | 2081 | 4.631 | 4.186 |

All 24 CPU and 96 hybrid responses matched the parent by token ID.
At 2081 inputs hybrid decode stayed near 38.2 tokens/s. At 16 inputs
the median total time for eight outputs rose from 244 to 246 ms.

With one output, context 1024 and six alternating process pairs
against llama-server b10566, the median request times were as follows.

| Input | GoAI ms | llama.cpp ms | GoAI wins |
|---|---:|---:|---:|
| 16 | 93.1 | 70.8 | 0/6 |
| 64 | 238.4 | 287.3 | 6/6 |
| 129 | 339.9 | 376.4 | 6/6 |
| 371 | 811.4 | 532.4 | 0/6 |

First tokens matched across engines. Only one layer skips queries,
so the relative gain on this four-layer extract should not be
extrapolated to the unmeasured 43-layer model.

## Short prompts and indexed experts

The short-prompt path assigns an expert and an input row to each
route. On M2 Pro each SIMD group now projects four adjacent channels
from that input. Two SIMD groups therefore write eight channels per
threadgroup. Both expert dimensions are multiples of 256. Other GPUs
retain one channel per SIMD group. The separate eight-row expert
matrix kernel is unchanged.

For Q8_0 attention projections with at most eight or sixteen inputs,
use one or two eight-row fragments respectively. This also covers a
single final-layer query. Larger batches keep the 32-row tile.

On M2 Pro with Go 1.27.5, compare 8bce3b9d2 with the new kernels on
the four-layer Flash IQ1_S extract. First hold the route sequence fixed.
Use the same benchmark on both revisions with GOAI_BENCH_DEEPSEEK_V4_GGUF
set to the extract path. Alternate process order in four pairs. Times
include the indexed gate, up and down projections and host accumulation.

```sh
go test ./backend/metal -run 'IQExpert|GroupedQ' -bench IndexedIQExperts -benchtime=350ms -count=1
```

| Rows | Parent ms | Revised ms |
|---|---:|---:|
| 1 | 1.015 | 0.900 |
| 8 | 5.955 | 5.013 |
| 16 | 11.649 | 9.773 |
| 32 | 23.181 | 19.461 |
| 64 | 46.270 | 38.666 |

In a four-round screen, warm 16-input prefill took 78.76 ms on the
parent, 75.53 ms with four expert channels and 72.78 ms with smaller
Q8_0 tiles as well. Unrolling the superblock loop and replacing the
scalar IQ1 dot product with vector dot products both changed logits.
Discard those variants.

For six alternating pairs, repeat the host experiment with lengths
16, 8, 16, 32 and 64 in that order. All 30 full-vocabulary digests
matched through four forced continuations. The second 16-input median
fell from 79.08 to 72.29 ms. At 64 it fell from 240.31 to 214.04 ms.

The HTTP protocol above gave matching token IDs for all 96 GoAI
responses. Median server prefill at 64 inputs fell from 235.33 to
211.98 ms. At 1024 and 2081 inputs it rose from 2.007 to 2.021 s
and from 4.162 to 4.177 s. There is no demonstrated long-prompt gain.
For one output against llama-server b10566, all first tokens matched.

| Input | GoAI ms | llama.cpp ms | GoAI wins |
|---|---:|---:|---:|
| 16 | 83.3 | 70.9 | 1/6 |
| 64 | 213.6 | 287.4 | 6/6 |
| 129 | 333.5 | 376.4 | 6/6 |
| 371 | 805.4 | 532.3 | 0/6 |

For a separate decode check with 128 greedy outputs and four alternating
pairs, all 16 responses matched by token ID. Median decode rate rose
from 38.31 to 40.24 tokens/s after 16 inputs and from 40.65 to 41.16
after 64. A forced one-channel build passed the independent host
reference on this M2 Pro. Other devices and the full model remain
unmeasured.
