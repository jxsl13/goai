# Finding large inference speedups

Start with a slow request that someone actually makes. A fresh prompt, an
extension of a conversation, a request to score every input token and a single
generated token can exercise four different paths in the same decoder. Pick
one, record its output, and change one variable at a time.

## Generalize the optimization

When a benchmark reveals a win at one shape, identify the property
that makes it safe. Search sibling kernels and model loops for
that same property. Share the decision where possible and keep
model-specific state updates local. A measured dimension is a test
case. Use it as a dispatch condition only when the hardware,
layout or a measured crossover requires it.

Test the smallest legal input, uneven tails, both sides of any
threshold and a substantially different shape. Include a second
architecture or layout that shares the property and a control
that should keep its old behavior. Record exclusions and
regressions. Recheck the end-to-end request after broadening
the dispatch.

## Establish the baseline

Record the Go revision and toolchain, device, model revision and file hash,
weight and key/value (KV) cache formats, context, batch width, sampling
settings and token IDs. Specify what starts and stops the timer. Useful
boundaries include the first logits from a fresh prompt, a completed HTTP
response, or a synchronized block of decode steps. For serving, record both
per-request latency and aggregate throughput at the intended concurrency.

Warm shared weights before measuring steady-state inference. Start the sequence
at position zero for cold-prompt measurements. For a warm prefix, record how
many tokens the engine says it reused. Separate model loading, tokenization
and context setup when the claim concerns decoder time. Retain them when the
claim concerns the whole user request.

For a failure after a prefix hit, sweep the *actual* cached offset,
including generated tokens committed to the slot. Find the first
nonfinite row. Record each tile's absolute query range and visible
key count. Substitute the score and value kernels independently at
the failing shape. Once a finite fallback exists, time the same request
with fewer fallback tiles and compare its full output distribution to
an independent forward.
[Unaligned serving prefixes](perf-notes-mla.md#unaligned-serving-prefixes-on-m2-pro)

### Repeat the paired Metal comparison

Use the [frontier matrix](../internal/benchcompare/frontier_matrix.py)
with Python 3.11 or newer on Apple Silicon. Download the latest macOS
arm64 [llama.cpp build](https://github.com/ggml-org/llama.cpp/releases)
and verify its checksum. Set `LLAMA_SERVER` to that binary and
`LLAMA_BUILD` to its exact `b` tag. The script checks the reported build
before loading any model. Pass one or more local, single-file GGUFs.

```sh
go build -o ./gollama ./cmd/gollama
python3 internal/benchcompare/frontier_matrix.py \
  --goai ./gollama --llama "$LLAMA_SERVER" --build "$LLAMA_BUILD" \
  --dir measurements -- "$DEEPSEEK" "$QWEN_MOE" "$QWEN_DENSE"
```

Choose a new output directory. For each checkpoint the reference tokenizer
prepares fixed prompt IDs outside the timed runs. Each stream count gets
four fresh servers in GoAI, llama.cpp, llama.cpp, GoAI order. Both engines
use unified F16 KV, matching slot counts and per-slot limits, greedy
sampling, and no speculation or prompt reuse. GoAI calibration is off.
Each server warms up with 64 input and eight output tokens. Before each
probe the script waits for three consecutive GPU readings below 5%.

The default probes send 600 and 6400 prompt tokens at one and four
streams and request 128 tokens per stream. Use `--lengths`, `--streams`
and `--output` before `--` to change those dimensions. The script writes
server logs, `results.json` with commands, versions, hashes, IDs, GPU
readings, usage and content timestamps, and a Markdown table in
`ratios.md`. Copy the table into the benchmark report with the hardware
and checkpoint hashes. A ratio above one favors GoAI.

- Prefill divides input tokens by time to the first nonempty text chunk.
  It includes request processing and queueing.
- Decode divides output tokens after the first by the interval between
  first and last text chunks. This estimates token rate when chunks
  coalesce or UTF-8 output is buffered.
- Aggregate divides all generated tokens by elapsed time from releasing
  the clients until every request finishes.

For prefill and decode, take the median across clients in each run.
Record GoAI's token budget and standalone prefill limit from `/props` and
the reference context's reported `n_batch` and `n_ubatch` from its startup
log at verbosity 4. To compare a fixed setting, add `--prefill-rows 512`.
The matrix passes both batch flags to both servers and checks the reported
limits before warm-up. The test context also accommodates the requested
width. These are row limits. Short inputs and sampling
tails can use fewer rows.

Average the adjacent GoAI/llama.cpp ratios only when each engine repeats
its own observed limits. When a limit changes or an older report lacks
the observations, the table shows both ratios in run order. For default
serving comparisons the two engines can still choose different limits.
Inspect the individual process logs and rerun with a common limit before
attributing such a difference to a kernel. The last three columns count
exact output text matches by prompt within and across engines.
The probe rejects token-count mismatches, reported cache hits and
streams without two distinct content timestamps.
See the [M2 Pro results](perf-notes-frontier-matrix.md) for all three model families.

### Compare native MLX serving with GGUF engines

Use the native MLX checkpoint for oMLX and record its shard hashes. Verify
the engine class from its startup log; a GGUF may use an external backend.
For a cold prompt, send text to oMLX and verify its tokenizer returns the
same ordered IDs passed to the GGUF servers. Check the actual cache-hit
and output counts for every request. Report first text, decode rate and
time through the last response separately, especially when several clients
start together. Different weight formats can affect all three measurements.
[M2 Pro three-engine comparison](perf-notes-omlx.md)

### Distinguish runnable streams from occupied slots

Record times to first text for each client, token intervals after first
text, and time until every client finishes. Trace the prompt and decode
rows actually executed in each iteration. A median time to first text
can move substantially when the scheduler changes which request finishes
first. Compare it with the elapsed time for the complete batch.
[Sarathi-Serve scheduling experiments](https://www.usenix.org/conference/osdi24/presentation/agrawal)

Repeat with a second client's output buffer full, then resume that client.
Check its continuation logits and compare the other request against a
standalone run. For an HTTP reproduction, hold the response writer on a
streamed text chunk and confirm that the scheduler's output buffer fills
before timing the other request. This isolates server backpressure from
buffering inside the client or TCP stack.
[DeepSeek scheduler measurements](perf-notes-frontier-matrix.md#prefill-while-another-stream-is-paused)

## Separate prefill precision from decode accuracy

When two optimized paths disagree, run the same tokens through
`backend.Reference()`. Compare every decode logit against that
forward pass. Check both peak absolute error and normalized root
mean square error (NRMSE) for batched prefill. Keep the comparison
between production backends too. A single bad logit can disappear
in an average, and a shared rounding error can disappear in a
pairwise comparison.

On M2 Pro with Go 1.27.5 and cgo, run the mapped Qwen2-MoE fixture
twice. The two cases use Q5_0 and Q8_0 down projections.

```sh
go test ./nlp/gpu -run '^TestQuantQwen2MoEMetalMappedGGUF$' -count=1 -v
GOEXPERIMENT=simd go test ./nlp/gpu -run '^TestQuantQwen2MoEMetalMappedGGUF$' -count=1 -v
```

At revision `e260aed80`, CPU decode stayed within 0.000003 of
the reference. With SIMD, the 41-row CPU forward pass peaked at
0.00342 and 0.00354 with NRMSE below 0.00064. Bypassing half
operands for K-quant projections alone restored agreement within
0.0001. Time that substitution before adopting it. Across nine
matrix shapes, Q4_K and Q6_K, and 32, 41, 64 and 128 rows, half
operands took a median 62.4% of the FP32 kernel time. This measures
projection cost only.

Verify each test by injecting errors separately in a temporary
copy. A single prefill error of 0.01, a uniform prefill scale of
1.002 and a single decode error of 0.0002 should trip the peak,
NRMSE and decode checks respectively.

## Count the work and find where it jumps

Follow one call from the public entry point to the selected implementation.
Count what the caller needs and what the implementation actually computes.
Compare two cases that differ in one property. Read the dispatch condition at
the first shape where latency or work counts change. This applies the same
principle as comparing estimated and actual rows in a database execution
plan. [PostgreSQL execution plans](https://www.postgresql.org/docs/current/using-explain.html#USING-EXPLAIN-ANALYZE)

| Question | Paired probe | Observable |
| --- | --- | --- |
| Does prefill stop batching at a window boundary? | Submit the same suffix immediately before and after the first ring wrap. Also time a complete fresh prompt across the wrap. | Prompt rows per model pass, final logits and continuation state. |
| Is the decoder replaying usable state? | Try an exact repeat, an exact extension, a one-token divergence and an explicit cache opt-out. Reuse an actual prior answer in a text follow-up. | Returned cached-token count, tokens actually evaluated and complete response time. |
| Does sparse routing produce sparse execution? | Hold the chosen experts fixed and compare the number selected by the router with the number of expert projections evaluated. | Projection calls, shared-expert cost and full logits in the original reduction order. |
| Does history content make sampling expensive? | Hold history length fixed. Compare periodic text, the same repetition with a sequence breaker, and ordinary prose. Then vary history length. | Sampler time per draw, complete request time and changes to individual logits. |
| Was speculation active? | Run ordinary, automatic and explicit draft modes on the same weights. Compare single and concurrent requests. | Accepted **and** rejected proposals, output counts, text and total latency. In goai, masking end-of-sequence via `ignore_eos` adds a logit bias that can make a greedy request ineligible for speculation. |

The Gemma window, eager slot and DRY repetition-penalty investigations are
worked examples of the first, second and fourth probes. The speculation
comparison shows how to record proposals, acceptance and performance by
workload. [Gemma prefill](https://github.com/jxsl13/goai/pull/2291) ·
[Live Metal slots](https://github.com/jxsl13/goai/pull/2292) ·
[DRY matching](https://github.com/jxsl13/goai/pull/2290) ·
[Speculative inference measurements](perf-notes-qwen35-speculation.md)

A fixed-size attention workspace can cause a second boundary at long context.
Calculate how many queries fit as the key count grows. Time the same suffix
on either side, holding the populated KV state fixed. Temporarily increasing
the workspace tests the capacity hypothesis. Changing the dimension that is
tiled can recover throughput within the original memory limit. When comparing
the two implementations, check continuation logits through the entire model:
a small change in attention can alter a later expert-selection decision.

## Bound the gain before writing a kernel

If a stage takes a fraction `f` of wall time, eliminating it can speed up the
request by at most `1 / (1 - f)`. A 2× request-level target therefore needs
at least half the request time to be removable. Profile on the same path,
shape and input distribution as the slow request.

For batch-one dense decode, count the encoded bytes in the active matrices,
including the output head. Count tied weights once per pass. For a
mixture-of-experts model, count the shared and executed experts separately.
Divide sustained streaming bandwidth by active bytes per step for an
optimistic token rate under the one-read-per-weight assumption. Add KV
traffic when studying long contexts. Report this as a model of traffic.
Hardware counters can measure actual traffic.

For a roofline estimate, divide useful floating-point operations by
bytes transferred. Compare that intensity with sustained operations/s
divided by sustained bytes/s on the same device. The smaller of the
compute rate and bandwidth times intensity bounds useful throughput.
For example, one Q4_K block holds 256 weights in 144 bytes. With one
multiply-add per weight, a single decode row offers at most 3.56 FLOP
per weight byte, or about 604 GFLOP/s at 170 GB/s. Reusing the block
across 16 rows raises the ideal intensity to 56.9 FLOP/byte. For routed
experts use the rows that actually selected each expert. Include
activation traffic, repeated tile loads and unpacking cost before
inferring that a prefill kernel reaches the compute limit. Compare the
[measured label gaps and fixed-routing experiment](perf-notes-moe-decode.md)
to check how much of that headroom survives at request level.

On an M2 Pro, the following probe compares small cache-resident reads with
reads several hundred megabytes in size. Its output illustrates why a single
small matrix is a poor bandwidth reference for a model-sized working set.

```sh
go test ./backend/metal -run '^TestDecodeMatmulIsAtMemoryCeiling$' -count=1 -v
```

A Go CPU profile can locate tokenizer, sampler and host orchestration work.
Use the Metal timeline to distinguish GPU idle gaps, dispatch overhead,
occupancy and bandwidth pressure. Confirm timing outside the profiler.
[Roofline model](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html) ·
[Apple GPU timeline](https://developer.apple.com/documentation/xcode/analyzing-apple-gpu-performance-using-a-visual-timeline) ·
[Active benchmarking](https://www.brendangregg.com/activebenchmarking.html)

### Rank the measured costs

Use `Decoder.ProfileMetalStep` for one decode token and
`Decoder.ProfileMetalStepN` for a prefill chunk that fits one command
buffer. Check the profile's omission counters before quoting shares.
For example, an unlabelled MPS product can dominate wall time even if
a different operation accounts for most of the labelled duration.

For each bandwidth-limited label, sum the bytes its dispatches must
read and divide by their measured time. Compare that rate to a sustained
rate from the same device. Subtract bytes divided by that reference rate
from elapsed time to estimate the headroom. Keep the assumed traffic,
measured time and ceiling in separate columns. For a compute-limited
kernel use operations and sustained operations per second instead.
Repeat the request without profiling to check any predicted gain.
The [DeepSeek MLA and routed expert measurements](perf-notes-mla.md)
show how the ranking changes with context length.

### Replay routing before budgeting packed weights

A fixed token count and top-k leave the number of active experts and the rows
per expert undetermined. Save the ordered expert IDs from one trained block
before its scratch is reused. Replay them beside a uniform control using
the same activations and mapped weights. Check the actual IDs after routing,
count distinct experts, and sum the rows after rounding each expert to the
kernel tile. For a new weight format, measure packing time, resident bytes
per layer, and complete decoder latency with as many layers packed as the
device can afford. Qwen's 128-row experiment saved less than half as much
layer time on the captured route as on the uniform control.
[Trained expert replay](perf-notes-grouped-experts.md#replay-the-trained-expert-assignments-2320)

### Isolate an attention matrix product

Replay the entire attention call with the same queries and KV bytes. Replace
one product at a time and synchronize before stopping the timer. For the
probability–value product, vary how many query/head rows and output channels
each SIMD group owns while keeping the key reduction order fixed. This
changes register use and how often the operands are loaded. Benchmark each
shape in both orders against the original implementation. Include the
query tail, shorter histories, and a second score-buffer size. A larger
workspace can change the number of GPU dispatches even at identical input
dimensions.

Compare every output before timing the trained model. Restore the same
prefix in each decoder, compare full logits through several fixed next
tokens, then verify the cache hit count on a timed HTTP request.
[DeepSeek value-product measurements](perf-notes-mla.md#value-projection-at-long-prefixes)

When a large stage appears in both runtimes, capture its real inputs and
replay the same operator boundaries on each backend. Verify execution on
the target device, the input representation, any per-expert assignments
and the complete output. Trace the peer separately to confirm the replay
uses its production kernel family. A sparse-attention hint, for example,
can silently select a different kernel on the same GPU. Compare the
difference between stage times with the difference between complete calls.
Repeat at two prefix depths with the same physical query count. A stage can
remain expensive in absolute time while explaining little of the growing
gap between the runtimes.
[Matched DeepSeek expert replay](perf-notes-grouped-experts.md#replay-the-same-routed-layer-in-two-runtimes-2320)

When two adjacent products have hardware-specific dispatch, time all four
combinations of original and candidate products at the same workspace
budget. Repeat with the larger workspace, which may already select one of
the candidates. Compare every output element and retime the full decoder
at the same restored prefix. This exposed an additional 8.82 ms in the
score product after replacing the value product at 40,960 keys.
[Score and value dispatch measurements](perf-notes-mla.md#score-and-value-dispatch-at-40960-keys)

To locate a crossover, include key counts immediately on both sides of
an integer change in queries per tile, then sample inside the interval
where that capacity stays constant. Repeat with enough scratch for every
query. A faster kernel with the ordinary buffer can lose at the very
same key count when the entire query batch fits.
[DeepSeek workspace crossover](perf-notes-mla.md#deepseek-matrix-products-below-40960-visible-keys)

Score every output of a shape sweep before ranking its timings. Repeat
failing widths in fresh processes and replay them in both orders on a
reused decoder. Stop the same computation at a layer boundary and count
nonfinite values by row and channel. For attention, also check the actual
cache at its stored precision. Switch each adjacent product independently
and retest every failing width. A remedy for one width can leave another
failure upstream.
[Fresh DeepSeek prefill investigation](perf-notes-mla.md#finite-fresh-deepseek-prompts-on-m2-pro)

Check which indices a reduction depends on. In attention, a query/key
score is independent of the output value channel. If several channel
tiles recalculate it, time three complete alternatives on identical
inputs. Compare the original with shared scores feeding either the
original value loop or a tiled value loop. Preserve the dot order, softmax
blocks and final partial-sum merge, then compare every output bit. Size
scratch to the live keys and allocate cross-block values only when a
second block will consume them. Unsloth's grouped Llama decode also
materializes the scores before applying softmax and the value product.
[Unsloth grouped decode](https://github.com/unslothai/unsloth/blob/e1e5ddcd7985561396f7a7278b7e58f376ac50fc/unsloth/models/llama.py#L1008-L1016) ·
[DeepSeek short compact prefill](perf-notes-mla.md#shared-scores-for-short-compact-prefill)

Check the same workspace boundary independently for every supported cache
storage type. A dtype-specific dispatch can send one representation through
a fast kernel while another repeats the same dot for each output slice.
Hold the number of queries fixed, add exactly one visible key, and record
the selected kernel and full-vocabulary output. Restore each layer's
prefix bytes at the tested precision. Compare a faster arithmetic order
with the exact replacement on identical operands. Unsloth's MLX matrix
qualification also keys verification by shape and operand dtypes.
[DeepSeek F32 workspace crossover](perf-notes-mla.md#avoid-the-f32-compact-prefill-fallback) ·
[Unsloth MLX qualification](https://github.com/unslothai/unsloth-zoo/blob/288f496917eb2d1644ae372493bb4fcb58166641/unsloth_zoo/mlx/inference.py#L11239-L11275)

When a workspace limit selects a different reduction, inspect the
reference's addition order before moving the dispatch boundary. Carry
each independent partial sum across key blocks. Budget its storage and
the online normalization state alongside the score matrix. This can
recover parallelism while retaining the previous output bits. Check the
first and last partial blocks, a second query tile, the output guard and
reuse of the same scratch on successive calls. Then replay a trained
prefix against the unmodified decoder.
[DeepSeek at the four-query workspace boundary](perf-notes-mla.md#exact-prefill-beyond-65536-keys)

Include dispatch geometry in a numerical comparison. A rectangular
attention kernel can rotate 32-key blocks among different numbers of
SIMD groups on opposite sides of a query-count boundary. Record which
group owns each block and the order in which the final partials are
merged. Cross the score-buffer limit by one key at both query counts.
Time a query-sliced alternative as a separate arm and compare complete
vocabulary rows after both the append and fixed continuations.
[Short F32 appends at the score limit](perf-notes-mla.md#short-f32-appends-at-the-score-limit) ·
[Metal threadgroup geometry](https://developer.apple.com/documentation/metal/creating-threads-and-threadgroups)

When an attention implementation trades cache storage for arithmetic,
count both the logical query/key pairs and the number of cache rows
projected across successive physical calls. For a fresh prompt, retaining
a projection charges each row once. Rebuilding the visible prefix charges
the sum of the visible lengths. Limit the projection tile separately from
the retained state and record which intermediate actually shrinks. Replay
the same histories against the compact parent and an independent runtime.
[DeepSeek reconstruction work and storage](perf-notes-mla.md#reconstruction-work-and-storage-at-24576-tokens)

When changing a cache representation, time the first continuation as well
as prompt ingestion. Hold the stored bytes fixed to compare the original
short-query reduction with each replacement. Then repeat against an
independent model runtime on the same token IDs. Report per-token KV
storage and observed device allocation separately: weights and scratch
can dominate the total even when the new cache halves its bytes.
[Reconstructed binary16 DeepSeek measurements](perf-notes-mla.md#reconstructed-binary16-cache-for-deepseek-v2)

### Trace a batched Metal step

Use `gpu.ProfileMetalBatchStep` for one GPU-resident batch. It advances
the active sequences, so replay from the same prompts for a comparison.
The probe below takes a JSON array of token ID arrays, one per sequence.
Each row must contain a prompt followed by eight decode tokens.

```sh
go run ./internal/benchcompare/metalprofile -model "$GGUF" -tokens histories.json \
  -steps 8 -trace slow.trace -slow 30ms > steps.json
# Only if a step reached the threshold
go tool trace slow.trace
```

The probe runs ordinary steps first and rejects nonfinite logits or any
change in their SHA-256 digest on the profiled replay. The flight recorder
saves the first slow ordinary call (one-based `TraceStep`, region
`metalprofile.Logits`) and refuses to overwrite an existing trace.
Omit `-trace` to avoid tracing overhead.

Times are nanoseconds. Subtract `HostCommit` from `GPUStart` for submission
delay and `GPUEnd` from `HostWaitEnd` for time until the host resumes.
These four timestamps use uptime. Skip unavailable timestamps (zero).
`GPUGapNS` measures the interval between consecutive profiled commands.
It includes the prior step's logits readback and hashing (`ValidationNS`),
profile extraction and host preparation. Profiling also disables staging
of the next step. Measure serving throughput separately.

On an M2 Pro with Go 1.27.5, 128 prompt tokens per sequence, paged F16
KV and the 30 ms trace threshold above, all 112 output rows matched and
no events were omitted. These are median milliseconds per batch over
steps 2–8, excluding the first call.

| GGUF | Sequences | Ordinary | Profiled | GPU command | Commit to GPU start |
|---|---:|---:|---:|---:|---:|
| DeepSeek-V2-Lite-Chat Q4_K_M | 1 | 14.04 | 15.90 | 13.73 | 0.51 |
| DeepSeek-V2-Lite-Chat Q4_K_M | 2 | 22.70 | 24.01 | 20.79 | 0.55 |
| DeepSeek-V2-Lite-Chat Q4_K_M | 4 | 32.74 | 34.10 | 31.24 | 0.54 |
| Qwen3.6-35B-A3B UD-Q4_K_M | 1 | 19.33 | 22.44 | 19.47 | 0.54 |
| Qwen3.6-35B-A3B UD-Q4_K_M | 2 | 27.45 | 29.36 | 26.24 | 0.56 |
| Qwen3.6-35B-A3B UD-Q4_K_M | 4 | 37.51 | 40.03 | 35.80 | 0.57 |

### Measure memory-limited dispatch boundaries

For an attention workspace, divide its usable bytes by the size of one
complete score row, including every head. Test capacities immediately
above and below the resulting tile boundaries. Record the actual query
tile, number of products, and end-to-end time at fixed context and slot
capacity. A middle-sized allocation can expose a large fallback even
when both the minimum and maximum workspace benchmarks look reasonable.
Replay from the same computed KV bytes, check full continuation logits,
and verify cached-token counts through the serving endpoint.
[Partial score storage on M2 Pro](perf-notes-mla.md#a-partial-score-allowance)

When a dedicated workspace cannot grow, inventory buffers already held
by the same command. Identify the last reader, the next writer, and how
many complete query rows fit between those operations. Check ownership
with two live recorders, then run producer → borrower → producer in one
command and compare both results with independent executions. Measure a
smaller prompt whose buffer cannot increase the tile as a timing control.
[Borrowing routed expert storage](perf-notes-mla.md#borrowing-routed-expert-storage)

To price widening a score tile, vary its row capacity independently of
the score and value implementations. A larger allocation in a diagnostic
build gives a timing target. Repeat with the bytes actually available
on a trained command, including layers before the first routed expert.
Measure one complete fresh prompt: a gain in the last chunk affects only
the portion of the prompt that runs past the crossover.
[Medium-context DeepSeek prefill](perf-notes-mla.md#reusing-expert-storage-during-fresh-prefill)

When a fixed-history decoder comparison passes and a warmed server still
fails, retain the exact preceding requests. Scan only newly published KV
rows after each completed chunk and record the first nonfinite position
and layer. Stop the preceding layer after recording its products and
capture the operands and result. Replay those bytes on a fresh recorder
and substitute score and value products independently in the original
server. A successful isolated replay establishes that those inputs can
produce a finite result; the full request tests the substitution under
the original allocation and command history.
[DeepSeek paged prefill at 8,704 visible keys](perf-notes-mla.md#finite-value-products-in-medium-context-paged-prefill)

## Verify a cheap candidate before doing exhaustive work

When candidates have a known ordering, test the highest-ranked ones against
the original constraint. The first valid candidate is exact if every
unexamined candidate ranks lower and tie order is preserved. Keep all state
changes conditional on accepting it. When no candidate passes, fall back
to the original algorithm.

For greedy structured output, time the first nonempty content chunk after an
ordinary model warmup. The first structured request can include vocabulary
indexing and grammar-mask construction. Repeat the same request in the same
process with prompt caching disabled to measure the warm grammar separately.
Compare complete output and response time in both cases.
[Metal greedy grammar measurements and reproduction](../internal/benchcompare/leadership/evidence/m2-guided-shortlist-20261217/README.md)

## Verify the mechanism and the output

1. Run baseline and candidate in the same session and reverse their order.
   Keep the completed samples, report their range and median, and record
   background load or throttling. Count real output tokens if generation
   stops early. A microbenchmark measures the isolated stage. Repeat the
   experiment through the API or HTTP endpoint used for the claim.
2. Disable the proposed mechanism or use an input on which it cannot help.
   A cache win should disappear on a cold replay. A periodic-history win
   should shrink on ordinary prose. Verify route counters even when the
   command lines differ.
3. For an exact optimization, compare every affected value where practical,
   including cached state, continuation logits, and changed sampling options
   on a replay. Cover mismatches, cancellation and reset. For a numerical
   kernel, fix the tolerance before testing, compare full logit distributions
   and check near-tied token choices. A matching greedy continuation measures
   only that continuation.
4. For a quantization change, keep the model revision, tokenizer, runtime,
   prompt IDs, output boundary and sampling fixed. Feed identical true next
   tokens to each model and compare held-out log loss as well as tokens per
   second and memory. Different generated lengths otherwise confound timing.
   A small scoring fixture can reject a bad candidate but cannot establish
   general model quality.
5. Record a faster candidate that fails its quality check as an experiment.
   Preserve the failing shape and input for the next iteration. Unsloth Zoo's
   MLX inference code gives an example of qualifying a new fast path on a
   particular shape by comparing its output bits with the native quantized
   matrix product before selecting it.
   [Unsloth Zoo shape qualification](https://github.com/unslothai/unsloth-zoo/blob/288f496917eb2d1644ae372493bb4fcb58166641/unsloth_zoo/mlx/inference.py#L11239-L11275)

6. In a cross-runtime attention comparison record both **cache storage**
   and **matrix operand precision**. Confirm them from device placement,
   allocations and the executed graph. Compare full vocabulary rows with
   each cache type, and include the default cache as a separate control.
   An unchanged row hash across two storage types can explain a peer's
   numerical agreement even when conversion changes its runtime.
   [DeepSeek reconstructed-cache measurements](perf-notes-mla.md#matrix-unit-prefill-for-the-reconstructed-cache)

7. When MoE logits change across prompt chunk sizes, first capture the
   actual physical calls and replay identical input IDs. Compare residuals
   at the same absolute positions before and after each attention and expert
   block. At the first change in the selected expert set, record the router
   scores and the gap between the last admitted and first excluded expert.
   Recompute selection and expert outputs independently for each input.
   Then hold the original expert set fixed on the revised input. Comparing
   the two residual errors separates a routing decision that amplifies
   upstream rounding from an error in the expert projection.
   [Qwen3.6 chunk comparison](perf-notes-grouped-experts.md#qwen36-prompt-chunk-size-and-logit-drift-1928-2320)

8. For a dispatch threshold that changes two projections, measure all four
   combinations. First fix route assignments across adjacent physical widths
   to price the kernel change. Then run the trained decoder, preserving the
   slot mapping when only one projection changes layout. Include an unaffected
   width as a byte-exact control. At the fastest affected width, repeat the
   full-vocabulary comparison on additional input windows even when every
   greedy token matches. Report baseline-to-peer differences separately.
   [Qwen gate/up and down experiment](perf-notes-grouped-experts.md#isolating-gateup-and-down-at-127-physical-rows)

9. When a quantized kernel reuses weights across inputs, isolate the source
   of the gain. Run the existing dot in the new slot order, then unpack once
   and accumulate two independent sums. Compare an odd expert tail with the
   single-input path. Check partial prompt batches and subsequent decode rows
   against the parent. Price the winner again at the server's actual physical
   row count.
   [Qwen paired down projections](perf-notes-grouped-experts.md#pairing-q5_k-down-projections-on-m2-pro)

10. Measure the lifetime of intermediates. For compact attention, count bytes
    retained per token separately from the space needed by a single projection
    tile. Sweep the number of appended queries and visible keys independently.
    Charge cache reconstruction, RoPE, softmax carry, barriers and allocation
    to the candidate. Verify the cache bytes, then compare full logits after a
    ragged append, a prefix fork and a disk restore. Time a complete uncached
    request in both process orders to see whether the saved GPU time reaches
    the first streamed token.
    [DeepSeek streamed prefill](perf-notes-mla.md#streaming-per-head-kv-during-compact-prefill)

11. Verify the physical prompt width. Vary the scheduler limit while holding
    the decoder tile fixed, then vary both. Check how many rows the decoder
    actually records. Compare under the same token IDs, KV precision, context,
    physical width and cache policy in the peer. Include a prompt whose last
    sampling token leaves a partial tile, and account for peak activation
    storage at the wider width. llama.cpp exposes separate logical and
    physical limits. MLX-LM holds back the final token during generation, so
    a prompt one row short of a full tile is a normal serving case.
    [llama-bench parameters](https://github.com/ggml-org/llama.cpp/blob/b13435/tools/llama-bench/README.md)
    · [MLX-LM generation loop](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/generate.py#L421-L432)
    · [DeepSeek physical prefill widths](perf-notes-mla.md#physical-prefill-width-on-m2-pro)

12. Separate expert occupancy from the arithmetic used for each assignment.
    Freeze the input rows, router choices and quantized bank. Compare a
    completely indexed dispatch in original and expert order before assigning
    busy experts to matrix products. Score held-out windows at fixed token
    histories after the kernel test. For a scheduling change, measure a fresh
    request, a live-prefix extension and an identical repeat separately.
    Record the actual reused-token count. An extension and a fresh prompt can
    have the same number of new rows and different recurrent state.
    [Grouped scheduling and load balance](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/grouped_scheduler.md#improving-load-balance-by-sorting-problems)
    · [Qwen short-prompt experiments](perf-notes-grouped-experts.md#first-text-latency-on-short-qwen-moe-prompts)

13. When a context cutoff controls both the physical batch and the attention
    kernel, cross those decisions on forks of one trained prefix. Time each
    combination through GPU completion and record the actual query widths.
    Then grow a prefix separately under each policy and score held-out
    suffixes. A shared starting cache isolates the local change, while
    independently grown caches reveal accumulated differences. Verify the
    first changed expert set and score the later vocabulary distributions.
    For independent MLA checks, record whether the peer caches the latent
    vector or the per-head keys and values. When a checkpoint needs a layout
    conversion, compare every transformed projection weight before scoring
    outputs and compare both peer layouts on overlapping prompt lengths.
    At a free-generation disagreement, replay the shared history through the
    first changed token. Record both token probabilities in each engine.
    Teacher-force a full continuation from that point so later rows still
    have identical inputs. Also score the original source continuation.
    [llama.cpp DeepSeek conversion](https://github.com/ggml-org/llama.cpp/blob/b13435/conversion/deepseek.py)
    · [llama.cpp DeepSeek graph](https://github.com/ggml-org/llama.cpp/blob/b13435/src/models/deepseek2.cpp)
    [Long compact DeepSeek prefill](perf-notes-mla.md#complete-wide-tiles-beyond-32768-keys)

14. Sweep one token below, at and above a physical batch boundary using
    prefixes of the same input. Trace the submitted query count, the rows
    executed in each GPU pass and the row used for sampling. Repeat with
    a restored prefix. Reserving one token can split an otherwise complete
    tile into several passes. Compare both schedules wherever they use the
    same number of passes as a control. Check greedy and full-score callers
    separately because the latter must return exactly the last vocabulary
    row. Record logical and physical batch limits alongside prompt length and
    cached depth, as in the
    [llama.cpp benchmark output](https://github.com/ggml-org/llama.cpp/blob/b13435/tools/llama-bench/README.md#json).
    [Complete-tile sampling on M2 Pro](perf-notes-mla.md#sampling-the-final-row-of-a-complete-mla-tile)

15. When two quantized runtimes disagree strongly on a token, freeze its
    complete input history and score both against a CPU implementation
    that independently decodes the same GGUF weights. Cross the precision
    of the dense projections with the scheduling of the routed experts
    before attributing the difference. Compare a materialized FP32 weight
    matrix with an on-chip FP32 tile to price storage and execution at
    the same precision. Check sampled FP64 dots, one-hot inputs and
    full-vocabulary continuation rows. Record the cached-weight and
    uncached-weight timings separately. After correcting projection precision,
    replay the previously rejected expert schedule against the corrected
    baseline. Check the incremental change on every width in the new
    dispatch interval, on divergent suffixes of restored state, and on
    exact repeats. [Qwen expert grouping after FP32 projections](perf-notes-grouped-experts.md#smaller-expert-groups-with-fp32-q8-inputs).
    [Dense Q8 projection measurements](perf-notes-grouped-experts.md#dense-q8-projections-during-moe-prefill)

16. Count failed requests in every serving cell, including the first
    process. Preserve the entire warmup and request order when a later
    prompt fails. Replay that sequence on the previous revision, then
    switch each suspect projection independently in the same executable.
    Record the denominator, returned token counts and hashes before
    comparing latency. A median over successful calls hides intermittent
    generation failures. [DeepSeek 6,144-token replay](perf-notes-grouped-experts.md#deepseek-v2-lite-q8-down-projection)

17. To price repeated projections, compare three paths with the same
    weights, prompt and physical batch width. Run the existing path, then
    allocate storage for projected tiles and recompute each tile into it,
    then reuse tiles with identical source bytes. Include allocation on
    first use and time the request through its first streamed text. Compare
    the saved time and bytes with the best existing batch width that fits
    the same KV capacity. Independently validate the bytes on every trial
    cache hit before using this comparison to choose a serving policy.
    [DeepSeek projection reuse and batch sizing](perf-notes-mla.md#projection-reuse-and-automatic-batch-width)

18. Test score-buffer capacity independently of the prompt width. Divide
    the ordinary buffer size by the bytes per visible key and query,
    then test the first key count that drops a whole query row. Restore
    the same trained prefix for each append. Time the entire decoder
    with the ordinary buffer, a partial allowance and a full allowance.
    Record the actual pool and context sizes, and compare the complete
    prompt-end and continuation vectors. Repeat under a public server
    with the same cache hits so prefix construction and restoration
    do not masquerade as attention speedups.
    [Medium-context exact MLA measurements](perf-notes-mla.md#exact-score-tiles-at-medium-contexts)

19. For a cached append, hold each logical KV row fixed and vary the
    physical page order. Reserve pages in contiguous runs and in the
    order produced by interleaving two growing sequences. Time an isolated
    prefix gather and the full append separately. Compare the projected
    query, cache guards and vocabulary vectors when reading the page
    table directly. Sweep both sides of the score-buffer limit. Also
    record how many alignment rows reach each kernel. To test removing
    padding, keep the prefix and causal endpoints identical and compare
    every real output bit with the padded computation.
    [PagedAttention's logical and physical blocks](https://arxiv.org/abs/2309.06180)
    and [compact MLA append measurements](perf-notes-mla.md#reading-compact-mla-pages-during-a-cached-append).

20. When extending an optimization across a dispatch boundary, test
    the immediately preceding shape as a negative control. Record the
    actual score and value dispatches separately. A padded and a live
    shape can produce identical output while selecting different
    implementations. Compare complete synchronized calls at ordinary,
    partially funded and fully funded scratch sizes, then fork the same
    trained state and score every vocabulary entry. Gate the production
    change on the capabilities of the pipelines it will actually use.
    Metal reports the thread limit per compiled pipeline.
    [Apple threadgroup limits](https://developer.apple.com/documentation/metal/mtlcomputepipelinestate/maxtotalthreadsperthreadgroup)
    and [whole-key MLA verification](perf-notes-mla.md#live-queries-in-native-whole-key-attention).

21. When padding protects a fallback kernel, measure padding and kernel
    selection independently. Cross padded and live operand shapes with
    automatic and forced-native dispatch. Trace each arm, time the full
    synchronized operation and check every real output against the padded
    baseline. Repeat with the ordinary and caller-provided scratch sizes.
    Verify the selected pair at trained prefix forks and through the server.
    [Four-way compact attention comparison](perf-notes-mla.md#short-appends-below-34816-keys).

22. When two runtimes charge different work to the same layer, measure
    the request with and without that work on a fixed token history.
    Save the real operator output in a private device buffer on the first
    pass. On a fresh sequence, copy it back at the original call site.
    Preserve all cache writes, causal positions and downstream operators.
    Verify full vocabulary rows against ordinary execution in each runtime.
    Time normal execution again with the capture buffers still allocated.
    Cross two independent replacements, and split a growing prefix at a
    fixed depth, to see which work could close the measured request gap.
    The replay time includes the replacement copy and synchronization.
    [Fresh DeepSeek prefill measurements](perf-notes-mla.md#attributing-the-fresh-prefill-gap)
    and [active benchmarking](https://www.brendangregg.com/activebenchmarking.html).

23. When a faster representation costs too much memory to retain, vary
    the order of the layer and prompt-chunk loops independently of the
    representation. A layer can consume all the query chunks before its
    expanded keys and values are overwritten. Price the residual buffer,
    the copies between chunks, any extra weights and the first decode
    after releasing temporary storage. Hold physical chunk width fixed
    for this comparison. Then compare with the best existing width
    through the caller's normal entry point.
    [Direct DeepSeek prefill experiments](perf-notes-mla.md#bounding-direct-fast-prefill-on-m2-pro).

24. When transferring a prefill policy between decoders, check how the
    original caller batched the affected layers. Cross attention kernel
    selection with the number of rows per expert projection. Start each
    fork from the same trained KV bytes, compare the prompt-end vocabulary
    and teacher-forced continuations, then regenerate the prefix with the
    changed schedule and repeat the comparison. A shared implementation
    can have different numerical effects in its two callers.
    [Batched floating-point computations](https://docs.pytorch.org/docs/2.16/notes/numerical_accuracy.html#batched-computations-or-slice-computations)
    and [long direct appends](perf-notes-mla.md#long-direct-appends-on-m2-pro).

25. When testing full-vocabulary prefill, validate every prompt row.
    Poison the host destination and guard its boundaries. Compare the
    all-row call, the last-row call and an explicit sequence of physical
    batches on the same tokens. Score known continuation tokens after
    each run to expose differences in the retained cache. Separately time
    batching the vocabulary projection alone. Use a reference that marks
    every live prompt row for output and reports the time through the
    host download. [Direct all-row scoring](perf-notes-mla.md#all-row-prefill-on-m2-pro).

26. For a failure at a physical batch boundary, vary three dimensions
    independently. Change the number of logical tokens per model pass,
    the row count of its private matrix operands and the size of its
    last pass. Use the same trained prefix and warmup in each arm. Hash
    every vocabulary row and compare the cached continuations. A one-row
    remainder can change the final reduction even when every earlier
    score matches. If the original run has nonfinite scores, compare
    the replacement against both a finite control and an independent
    implementation.
    [Default compact prefill on M2 Pro](perf-notes-mla.md#default-compact-prefill-on-m2-pro).

27. To measure recurrent prefix reuse, hold both the checkpoint count and
    physical prefill width fixed. Record the first differing token, the
    deepest common chunk boundary, the checkpoint actually restored and
    the elapsed public request. Include the first request that exposes a
    fork in the trace total. Exercise exact repeats, ordinary extensions,
    nested branches and an unrelated document. Replay every history with
    reuse disabled and compare the full vocabulary through several
    continuations. [Qwen checkpoint retention on M2 Pro](perf-notes-omlx.md#reusing-a-shared-document-in-the-direct-go-decoder).

28. For growing input, sweep prompt lengths on both sides of the physical
    chunk width. Compare the longest matching token prefix, the last
    boundary common to both cold schedules, and the checkpoint actually
    resident at that boundary. Test monotonic growth, an exact repeat
    after each extension, a run of repeats, and an edit near the tip.
    Count tokens replayed across the whole trace and time through public
    generation. Validate the complete vocabulary at the prompt end and
    through continuations. A matching greedy ID can conceal a changed
    reduction. [Growing Qwen prompts](perf-notes-omlx.md#growing-prompts-with-a-bounded-recurrent-cache).

29. Separate a MoE router's numerical error from the error in the
    activations it receives. First check whether capturing routing logits
    changes the ordinary vocabulary bytes. Replay reference expert IDs
    while retaining the candidate's logits, weights and expert products.
    Capture the choices the candidate would have made along this path,
    then repeat the intervention only at the disagreeing layer-token
    positions. Re-rank the exact captured router inputs with the GGUF
    weights in higher precision. This distinguishes choices a better
    dot product could repair from choices that already differ upstream.
    [Long-prefill routing controls](perf-notes-grouped-experts.md#where-qwen-prefill-width-changes-the-answer).

30. For speculative prefill, count rows in the target and the draft
    separately. Restore the boundary state each needs for its next input.
    Compare the prompt-end distribution, every proposed distribution and
    both rows of each target verification window with a cold run. Include
    rejected proposals: identical emitted tokens can conceal a changed
    draft. Remove one boundary input in a diagnostic, then recheck the
    first proposal and total verified work.
    [Paired MTP prompt reuse](perf-notes-qwen35-speculation.md#paired-mtp-prompt-reuse-on-m2-pro).

31. Trace a speculative branch through the public server with a fresh process
    per build. Send a cold document, several prompts with a known common
    prefix, an exact repeat and an unrelated prompt. Record first content,
    completion time, cached input tokens and accepted and rejected proposals
    on each request. Require at least one proposal before attributing a gain
    to speculative inference. Replay the first restored draft input before
    appending any new target rows, then compare full draft and target scores
    against cold prefill through the suffix. This catches stale carry even
    when target verification corrects every wrong proposal.
    [Batched MTP prefix reuse](perf-notes-qwen35-speculation.md#batched-mtp-prefix-reuse).

32. To distinguish simultaneous prefix sharing from an idle-slot cache
    hit, warm a fresh server with a short, unrelated request. Release
    clients together from a barrier and give each a different suffix.
    Record the time until every stream finishes, per-stream first content,
    cached rows, proposal counts and outputs. Strip the common prefix
    and repeat to measure overhead when there is nothing to share. For
    the correctness check, compute the same prompt independently in the
    receiving slot. Overwrite that slot with an unrelated prompt before
    forking into it, and check its physical slot ID on each reservation.
    Otherwise old KV from the reference run can make an omitted copy
    appear correct. Compare the first draft scores before appending rows. Include a draft one token behind the target and advance
    the follower before verifying that the leader can still continue.
    [Concurrent MTP prefill](perf-notes-qwen35-speculation.md#concurrent-mtp-prefill).

33. For a scheduling change, measure when the first client receives
    content, the median first-content time across clients, and when the
    last stream finishes. Use separate readers so a slow stream cannot
    hide an earlier response from another client. Compare gaps between
    content chunks during longer generations and include a short request
    arriving during a long prefill. Record its latency from its own arrival.
    Chunked prefill work has shown that the time between tokens can move
    independently of prompt latency. [Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal).

    Compare scores from the actual schedules in separate diagnostic runs.
    Key each target verification row and each draft proposal by the prompt,
    absolute position and input token. A rejected proposal and its
    replacement can occupy the same position. Compare distributions only
    through matching histories, and check the target against an independent
    forward with the same GGUF and teacher tokens.
    [MTP first-content measurements](perf-notes-qwen35-speculation.md#time-to-first-content-under-concurrent-prefill).

34. When a wide prefill is memory-limited, distinguish live CPU loader
    objects from the mapped checkpoint, device weights and row scratch.
    Collect an in-use heap profile with the decoder reachable after
    garbage collection. Follow pointers into fields of large model
    structs. Check whether a small tensor descriptor can keep the mapped
    rows accessible after the parser object is collected. Compare latency
    and complete scores at the same width before exploring what a larger
    scratch allocation would buy.
    [Mapped embedding lifetime measurements](perf-notes-grouped-experts.md#go-heap-retained-during-metal-prefill).

35. When reusing attention KV, compare the token prefix *and* the widths
    of the previously computed tiles against the cold schedule for the new
    prompt. Exercise a fork, an exact repeat, a shorter prompt and an
    unrelated prompt in the same decoder. Overwrite an interior row through
    the low-level API. Compare the full vocabulary at the prompt end and
    after fixed continuation tokens. Time greedy generation separately
    from score downloads and record how many rows actually ran.
    [Direct DeepSeek prefix reuse](perf-notes-omlx.md#direct-deepseek-prefix-reuse).

36. When the benchmark splits a prompt in its caller, also submit the
    entire prompt through the public API. The two calls can allocate
    different device buffers and expose different reuse boundaries.
    Cross physical chunk width with kernel selection, and vary final
    chunk length separately on prose and code. Check normalized hidden
    rows as well as logits before scratch is reused. A correct vocabulary
    can conceal an overwritten activation used by an auxiliary head.
    [Reconstructed F16 prompt tiles](perf-notes-mla.md#reconstructed-f16-prompt-tiles).

37. To test whether a direct decoder gain transfers to serving, vary the
    matrix layout and the scheduler adapter independently. Use the same
    endpoint, prompt IDs, output budget, physical batch limit and cache
    policy. Check the advertised bytes per token against both matrix
    dimensions. Exercise independent slots with different lengths, a
    partial prefix fork and reversed decode order. Measure first text,
    time through the last token and concurrent completion separately.
    [Reconstructed KV in the HTTP server](perf-notes-mla.md#reconstructed-kv-in-the-http-server).

38. When HTTP texts differ on a fixed-length greedy run, recover the
    generated IDs and verify their decoded text against the timed run.
    Teacher-force a common history through the first different ID. Apply
    each server's actual generation mask to the saved scores before
    comparing greedy choices. Report raw cosine and total variation,
    the two competing logits, and total variation after masking. An EOS
    token can be the largest raw logit in both engines even when neither
    server is allowed to emit it.
    [Two short MoE histories](perf-notes-frontier-matrix.md#locate-the-first-differing-output).

39. Verify native build inputs independently of the Go harness. In a
    minimal Go 1.27.5 cgo probe on macOS, replacing a Go file and an
    Objective-C file with `go build -overlay` changed the Go result
    while the compiled Objective-C function still returned its parent
    value. Copying both replacements into the package and reusing that
    build cache repeated the parent native result. Building the same
    on-disk files with a fresh `GOCACHE` produced both candidate values.
    For a native kernel trial, check a unique compiled marker, then
    record the actual pipeline and dimensions at dispatch. Time a
    separate uninstrumented run when logging affects the measurement.
    [Reconstructed F16 dispatch replay](perf-notes-mla.md#reconstructed-f16-prompt-tiles).

40. Before narrowing an activation matrix, measure which values already
    survive the proposed conversion exactly. Count complete fragments at
    the trained operator boundary, including the features transformed by
    RoPE. Compare an unconditional specialized kernel, a branch inside the
    matrix loop, and independently compiled pipelines selected by a GPU
    tile classifier. Include classification and both launches in the
    timer. Verify the decision on live requests and compare every output
    bit on mixed tiles containing exact, inexact and extreme inputs.
    [Reconstructed query precision](perf-notes-mla.md#precision-of-reconstructed-query-tiles).

41. When the first prompt at a new width is slow, repeat the same token
    IDs with KV reuse disabled and reverse the order of the short and
    wide prompts in a fresh process. For mapped checkpoints, record how
    many file pages were resident before launch and how many bytes the
    server read during the request. Repeat with the same file already
    cached. Time both launch-to-first-text and request-to-first-text
    when testing read-ahead or GPU residency. Match output counts and
    digests in each condition.
    [Short MoE prefill with partially resident checkpoints](perf-notes-grouped-experts.md#short-moe-prefill-with-partially-resident-checkpoints).

    The frontier matrix retains its first 64-token HTTP response under
    each run's `startup.first_request`. Its first entry in `times`
    measures request-to-first-text in seconds. `startup.ready_s` and
    `startup.first_text_s` start immediately before launching the server.
    The latter includes readiness polling and limit verification. The
    matrix hashes and tokenizes the model before the paired server runs,
    so disk-cold measurements require separately prepared token IDs.

42. Trace each public operation that should reuse a prompt. A decoder
    can use checkpoints for generation while its scoring entry points
    still run a full forward pass. Alternate the allocating and
    caller-buffer score APIs on the same sequences. Include the first
    document, a new branch, a learned branch, an exact repeat and an
    unrelated document. Time until the complete vocabulary reaches the
    caller. Compare every score and several subsequent vocabulary rows
    with cold execution. Exercise a manual checkpoint and a change of
    attention mode before accepting a cache hit.
    [Direct Qwen final-row scoring](perf-notes-omlx.md#direct-qwen-final-row-scoring).

43. For speculative generation, trace the prompt consumed by the target
    and draft separately. Record the token held back for verification,
    physical KV rows reused, first emitted token time and final completion
    time. Check emitted IDs, proposal counts and accepted counts. Replay
    the lead token and fixed continuations to compare the underlying
    vocabularies. Switch between scored and KV-only calls on the same
    history to catch stale logits and incompatible final tiles.
    [DeepSeek speculative prefill](perf-notes-omlx.md#deepseek-speculative-prefill).

44. Time the interval between callbacks when prefill runs in stages.
    An external draft can begin processing its prompt after the target
    has already emitted a token. Keep the target, draft, token IDs,
    verification width and sampler fixed. Record each model's consumed
    position after acceptance or rollback, then force identical
    continuations through both states and compare complete vocabularies.
    [Recurrent draft prefill](perf-notes-omlx.md#recurrent-draft-prefill).

45. Count expert rows at three points during cold MoE scoring. The
    router selects logical rows, packing can add padding, and the dense
    reference evaluates every candidate. Check the singleton and native
    matrix dispatch thresholds before changing group sizes. Compare all
    vocabulary bits within each build configuration and measure accuracy
    against a second runtime separately. Report cumulative allocations
    alongside time when eliminating intermediate tensors.
    [DeepSeek CPU expert-row packing](perf-notes-cpu.md#deepseek-cpu-expert-row-packing).

46. Test repeated output constraints independently of prompt reuse.
    Keep the schema bytes and tokenizer fixed, disable the prompt KV
    cache, and give every request its own sampler. Count compilations
    and mask builds on the first request, on a repeat, and on concurrent
    requests for a new schema. Compare emitted token IDs per session.
    Time full-vocabulary mask preparation separately from HTTP completion
    under greedy and seeded sampling. Alternate fresh and reused keys in
    one live server if between-process timings vary. Greedy verification can accept a
    legal token without materializing its mask.
    [Repeated JSON Schema requests](perf-notes-serving.md#repeated-json-schema-requests).

47. Isolate the two costs of a repeated image. First compare cached
    projection rows with an independent fresh projection, bit for bit.
    Then keep projection caching enabled in both servers and change only
    the question after the image. Change a token before the same image as
    a negative control. Reverse server order, record first streamed text,
    and compare all vocabulary logits through several subsequent decode
    steps. Include empty suffixes, changed grids, failed requests and a
    return to a previous image. Check finiteness before comparing hashes.
    A bad fresh projection can make every subsequent cache hit repeat the
    same wrong answer. Account for the hybrid model's recurrent
    checkpoint in the startup plan.
    [Repeated images](perf-notes-vision-attention.md#repeated-images).

48. Separate prefix reuse, submission count and numerical precision when
    batching encoders. Count shared rows evaluated and command buffers
    completed for the same document groups on a new query and a follow-up.
    Alternate the old and new paths in one server with changed documents.
    Include scores near the middle of the classifier range. Compare all
    normalized features with independent forwards at the identical prefix
    boundary. Then exercise the HTTP queue with simultaneous clients, a
    cancelled waiter and a combined group containing an invalid input.
    [Shared Qwen3 encoder prefixes](perf-notes-serving-sweep.md#shared-qwen3-encoder-prefixes).

49. Measure the first submission after idle on an already loaded server.
    Fix the prompt token, disable prompt reuse and speculation, and request
    one output token. Record host uptime immediately before commit and
    read Metal's GPU start and end times after completion. Check timestamp
    order, output token, log probability, prompt usage and the gap since
    the preceding command. Compare each paused request with an immediate
    repeat. Record other GPU users and device utilization through the pause.
    Report contested intervals separately. For a proposed keep-alive,
    alternate enabled and disabled periods in the same process and measure
    idle GPU energy separately from the cost of the foreground request.
    [Metal requests after idle](perf-notes-calibration.md#metal-requests-after-idle).

50. Measure scheduling by changing only admission order. Queue more
    requests than slots and alternate distinct conversations whose reusable
    prefixes exceed the idle cache when kept together. Compare evaluated
    prompt rows, per-request cached rows, burst completion time and each
    client's output. Repeat with unrelated prompts and with spare capacity.
    For hybrid models, include a token match beyond the last recoverable
    recurrent state. Test an unfit older waiter against a stream of later
    arrivals and count how many successful admissions pass it.
    [Queued conversation prefill](perf-notes-serving-sweep.md#queued-conversation-prefill).

51. Before porting a recurrent solver, sum the device time of exactly the
    dispatches it replaces. Verify the expected number of layers in every
    physical chunk and retain the whole command duration as denominator.
    Screen aligned and partial tiles from identical nonzero state. Exercise
    zero and near-unit decays through successive state handoffs. Then run
    the trained model with fixed token IDs, alternate the order of the
    kernels, synchronize each timing, and compare boundary and fixed-history
    continuation logits. State the prompt length and physical chunk width.
    When an accuracy run must resume on a shared device, verify one
    interrupted replay against an uninterrupted control. Compare the
    full recurrent state and all continuation logits at the same boundary.
    Exclude checkpoint I/O from performance measurements.
    [Matrix-form gated delta on M2 Pro](perf-notes-omlx.md#matrix-form-gated-delta-on-m2-pro).

52. For a CPU/GPU split, start with the actual fused operator and its
    consumer. Use the same packed weights and vary the cut in aligned
    output channels. Time from submission through the join. Record the
    CPU duration, GPU timestamps and join duration separately. Poison the
    shared output before checking both bands and the downstream result.
    Repeat with sustained load and with the preceding activation produced
    inside the model. Include the cost of making that activation available
    to the CPU before claiming a prefill gain.
    [M2 Pro channel split](decisions/ADR-0021-simd-gpu-combination.md#m2-pro-channel-split-for-qwen35-prefill).

53. Measure tool-call prefill against the next recorded request. Render
    the preceding prompt and both versions of the next one, keeping or
    omitting the returned reasoning. Validate absolute prompt counts,
    then find the fork in token IDs. Count only known tokens that stay
    identical when the real tool result is appended. Pair each turn's
    known work with its own tool duration. Check actual restored rows,
    first-token latency and output parity on a live scheduler. Include
    a client that keeps the original history. Run that control with one
    slot and an empty second slot. Verify how many original continuation
    rows survive a fork and compare its full vocabulary with the
    unbranched control.
    [Known prefill before a tool returns](perf-notes-serving-agent.md#known-prefill-before-a-tool-returns).

54. Before adding grammar-driven short prefills, record the token IDs that
    the serving path actually selected. Replay them through a fresh grammar
    state and count legal vocabulary IDs at each position. Report payload
    runs, terminal EOS, and truncated replies separately. Check the returned
    JSON against the original schema. On the model with the largest share
    of singleton masks, replay the recorded prompt and continuation twice.
    Give one arm the forced positions for free and combine their forwards
    with the preceding input. Time synchronized continuation forwards in
    alternating order. A positive replay result still needs a live request
    benchmark and greedy and seeded output parity.
    [Exact forced tokens in tool arguments](perf-notes-serving.md#exact-forced-tokens-in-tool-arguments).

55. To diagnose host expert scheduling, replay trained expert assignments at
    the layer and prompt lengths that showed the gap. Record the start and
    finish of each projection and reconstruct the scheduled ranges. Compare
    the longest range with the mean, then time the whole layer. Nested matrix
    multiplications can use workers released by other ranges. Equalizing
    assigned rows can shorten the longest range without shortening the layer.
    Keep the expert reduction order fixed and compare every output bit. Use a
    CPU profile to decide whether to change scheduling or the hot projection.
    [Host expert scheduling](perf-notes-host-experts.md#host-expert-scheduling).

56. When an expert layer dominates prefill, count rows per expert and check
    which matrix kernel actually runs at those sizes. Compare a lower
    threshold for existing tiles against a tile built for short batches.
    Keep the weight layout, route order and precision fixed. Check all
    vocabulary logits on smaller architectures and use opposite-order pairs
    on a loaded server to measure request latency. Warm the output length
    used for timing, including decode when timing multiple generated tokens.
    [Exact short-row projection on M2](perf-notes-host-experts.md#exact-short-row-projection-on-m2).

57. When two servers return different greedy text, verify the input IDs
    and cache counts. Reproduce the text with the exact runtime bundled
    with each server. Locate the first differing ID and inspect both
    candidates' logits under identical history. Count tied maxima and
    repeat with wider precision in that runtime. Check against explicitly
    dequantized FP32 projections and compare the entire vocabulary at
    every position before changing selection or arithmetic.
    [MLX tie at output 32](perf-notes-omlx.md#first-differing-mlx-token-at-508-prompt-tokens).

58. Around a prefill crossover, log the physical row count at the matrix
    dispatch. Compare the direct decoder with the serving scheduler, which
    can reserve a row for sampling. Test a request on each side of the
    crossover and a longer request spanning several full chunks. Time the
    changed GPU stage separately from unprofiled wall latency. Include
    a request that bypasses the changed stage to expose timing variation.
    [MLX4 expansion](perf-notes-omlx.md#coalesced-mlx4-expansion-on-m2-pro).

59. Check trace coverage before interpreting summed GPU stage times.
    Changing dispatch count can move later layers inside the event limit
    and make a faster kernel look slower. Record sampled events, overflow,
    unsupported events and MPS omissions in each arm. If coverage differs,
    use matched unprofiled wall times for the comparison. Confirm that the
    intended dispatch count changed on a smaller fixture that fits the
    profiler and compare the entire output with separately computed slices.
    [MLX4 activation packing](perf-notes-omlx.md#share-the-activation-pack-across-mlx4-slices).

60. Trace each full-size weight allocation from the checkpoint through
    the backend upload. Look for an intermediate array consumed exactly
    once. Verify read and write ranges before reusing a buffer. Compare
    checkpoint open, decoder construction and first logits separately,
    then measure launch through first streamed text. Use fresh processes,
    rotate launch order, compare full vocabulary fingerprints, and record
    heap allocation, process footprint and CPU time alongside wall time.
    [MLX4 loading on M2 Pro](perf-notes-omlx.md#avoid-intermediate-mlx4-weight-copies).

61. When the scheduler repeatedly lands on a kernel crossover, first
    sweep its existing chunk sizes. If the best size differs by prompt,
    hold scheduling fixed and isolate the matrix dispatch. Compare the
    full command duration for wide and narrow shapes, including expansion
    and internal MPS work. Check one token below the first affected request
    and a repeated-chunk request. For changes in operand precision, compare
    both builds with the same explicit FP32 reference at fixed histories.
    Report changed winners, margins and probability drift on held-back tasks.
    [Full MLX4 chunks](perf-notes-omlx.md#full-512-row-mlx4-decoder-chunks).

62. Check repeated model loads in a single process when measuring memory.
    Record the Go heap and Metal allocation counters independently before
    load, after upload, after inference, and after close. Repeat without
    inference and compare immediate and delayed releases inside the same
    native resource scope. A growing post-close baseline can reveal
    retained weight buffers even when each launch's peak looks reasonable.
    [MLX weight lifetimes](perf-notes-omlx.md#metal-allocations-after-closing-mlx-weights).

63. On unified memory, calculate how many bytes the two layouts duplicate.
    Check pointer identity for aligned and unaligned inputs, then compare
    the predicted saving with peak process footprint in alternating fresh
    launches. Metal can report identical allocations for both builds.
    Credit only the pages already resident when probing host capacity
    and keep the full device charge. Time startup, grouped prefill and
    indexed decode separately and compare vocabulary hashes at fixed inputs.
    [Shared expert banks](perf-notes-omlx.md#sharing-mlx4-expert-banks-on-metal).

64. When cached startup costs more than expected, compare the selected
    plans before attributing the difference to cache I/O. Multiply the
    extra slots by state bytes per slot. Hold context and warmup fixed,
    vary only slot count and check whether startup time grows with bytes.
    Verify the allocator contract and read every word of a fresh buffer
    after releasing a dirty one. Measure through the first batch as well
    as readiness to catch work deferred to first use.
    [Metal buffer initialization](perf-notes-calibration.md#avoiding-a-duplicate-metal-buffer-clear-1928).

65. Replay finite bursts at widths on both sides of a kernel boundary.
    Sample running and waiting requests through the final completion.
    Report how many requests occupy the last batch, time to first token,
    aggregate throughput and median per-stream gap. Check the incremental
    admission rule separately from the best fixed width.
    [64-client trace](perf-notes-calibration.md#testing-intermediate-widths-on-the-64-client-trace-1928).

66. Check which weight formats fall back to projecting one prompt token
    at a time. Compare the reduction order before replacing that loop.
    Run the strict batch path on the same weights and input slices as
    independent single-row calls, including a partial tile and uneven
    output partitions. Compare every output bit. Test the first prompt
    before resident workers exist, then repeat after decode has created
    them. Check allocations on the existing single-token path as well.
    [DeepSeek-V4 CPU prefill](perf-notes-deepseek4.md#wide-q8_0-prefill-on-m2-pro).

67. Before moving a model stage to a device, measure each layer with
    a warm prompt and a single token. Separate one-time mapping from
    execution. Repeat both shapes with retained buffers and include setup
    in the first-request comparison. Check device memory after multiple
    close cycles and force a failure halfway through mapping. Where
    reduction order changes, compare full distributions at fixed token
    histories, including the first prompt that exceeds a sparse selector's
    capacity. Verify greedy output independently through the server.
    [Mapped IQ experts](perf-notes-deepseek4.md#mapped-iq-experts-on-metal).

68. Count copies and submissions when one checkpoint tensor holds a
    stack of projections. Record input stride and offsets for each group.
    Compare a single dispatch over all groups with the per-group loop.
    Test a nonzero input offset, odd group counts and both sides of the
    dispatch and tile boundaries. Verify the whole continuation. A small
    prompt-logit change can alter the second token when the first agrees.
    [DeepSeek-V4 grouped projections](perf-notes-deepseek4.md#grouped-attention-projections-on-metal).

69. Benchmark learned prefix compression against **warm** full KV.
    Keep the KV format, model, query IDs and output length fixed.
    Record preparation, first request and later requests separately.
    Check reported prefix reuse on both paths. Divide extra setup time
    by the saving per warm request to estimate when a session pays off.
    Count retained tokens, resident adapter stacks and original context
    storage separately. Ask about ordinary records among similar facts,
    even when the compressor reports no overflow. Compare the selected
    tokens alone and a tail of equal length to isolate adapter value.
    [Hybrid CLS-v2 evaluation](perf-notes-hybrid-cls.md).

70. When CPU and GPU stages share inputs, check which outputs depend
    on each other. Keep independent writes private until both stages
    finish and preserve the original reduction order. Compare serial
    and parallel execution on the same loaded layer by hiding the
    optional interface. Sweep one-token decode and full prompt chunks,
    then repeat across processes and through the server. Test failures
    in either stage and simultaneous calls on the same mapped weights.
    [Shared and routed experts](perf-notes-deepseek4.md#overlapping-shared-and-routed-experts).

71. When all heads read the same key and value vectors, build a single
    visibility list for each query row. Include only completed compressed
    blocks. Check the first row that loses a window key, the row completing
    a block, and noncontiguous selections. Include a large attention sink
    in the reference to catch accidental normalization over keys alone.
    Measure upload, execution and readback together. Verify the fallback
    consumes the same selection when computing it mutates the query.
    [Shared-key attention](perf-notes-deepseek4.md#shared-key-attention-on-metal).

72. Count actual route assignments per expert before choosing a tile.
    For a tile of width T, sum ceil(assignments / T) across experts and
    compare the number of real rows to the padded capacity. Sweep the
    outer prompt chunk independently of the host projection width. Check
    singleton groups, partial tiles and repeated output rows against the
    indexed kernel. Measure temporary memory and generation after prefill
    to catch costs that a kernel-only comparison misses.
    [Grouped IQ experts](perf-notes-deepseek4.md#grouping-iq-expert-rows).

73. Trace each weight type through the host fallback during GPU prefill.
    A batch can silently become one projection per row when a packed
    kernel declines the format. Benchmark the exact batch operation
    against that retry loop at the real router shape. Sweep tile size
    while tracking both bytes and allocations per call. For independent
    normalization work, split rows and preserve each reduction order.
    Compare full logits after prefill and forced continuation steps,
    including an input slice with an offset and a short final tile.
    [DeepSeek-V4 host work](perf-notes-deepseek4.md#batching-host-work-around-metal).

74. Time GPU calls at their synchronization points. When shared CPU
    work overlaps a kernel, attribute the elapsed interval to both
    together. Then benchmark the individual projections at real shapes.
    Hold the token tile fixed and sweep the output tile independently
    to test input reuse. Include partially filled output groups and
    compare every column with a scalar reference. Recheck full logits
    and server latency because a faster projection may have little
    effect on the request.
    [Grouped Q8 input reuse](perf-notes-deepseek4.md#reusing-q8-input-fragments).

75. Measure each side of overlapping CPU and GPU work from the same
    start time. The later completion determines when the caller resumes.
    Test the independent serial stages as well. If two projections change
    reduction order, run each alone and both together, feeding every path
    the same CPU-selected tokens. Compare probability drift and KL
    divergence even when greedy IDs agree. Measure the crossover at the
    final partial tile as well as the full prompt chunk.
    [DeepSeek-V4 input projections](perf-notes-deepseek4.md#mapping-the-attention-inputs).

76. Trace which rows feed the next layer and which update persistent
    state. At the final layer, distinguish chunks with no requested
    logits from those needing the last prediction. Keep cache writes
    for every row and preserve absolute positions, rotary offsets and
    the original projection dispatch. Compare cached values and partial
    compressor buffers after each chunk, then check full logits over a
    forced continuation. Report model depth because savings limited to
    one layer have a larger relative effect on a shallow extract.
    [Final-layer queries](perf-notes-deepseek4.md#skipping-unused-final-layer-queries).

77. For sparse expert batches, hold routes fixed and sweep adjacent
    output channels per SIMD group independently of token count. Scale
    the host dispatch with the shader width. Check single-token decode
    separately because a wider group reduces the number of independent
    work items. Compare cold and warm runs, and isolate the effect of
    attention tiles with a separate build. Reject arithmetic rewrites
    that change full-logit digests when the goal is input reuse.
    [Indexed expert measurements](perf-notes-deepseek4.md#short-prompts-and-indexed-experts).

78. Count submitted work separately from recorded work. A decoder
    can prepare the next command buffer while the current token runs.
    For a single-step audit, disable lookahead before the first step
    or track recorder identity through commit. Count expert slots at
    dispatch and distinguish barrier requests from emitted buffer
    barriers. Confirm logits against normal recording, then restore
    lookahead and remove the counters for throughput measurements.
    [Metal MoE dispatch audit](perf-notes-mla.md#counting-submitted-expert-work).

79. Separate file-backed paging from explicit expert reads. Record
    the selected plan, page-ins, swap-outs and per-request deltas for
    expert hits, misses, bytes and read wait. Pin the same expert cache
    size across builds. Reuse the process but disable prompt reuse to
    distinguish warm weights from cached KV. Check both fixed routes
    and natural prompts because they can select different numbers of
    experts. Compare prefill and total request time separately.
    [Overlapping expert reads](perf-notes-expert-cache.md#computing-cache-hits-during-reads).

80. Compare expert reads at a fixed cache capacity before testing
    automatic placement. Merging chunks can reduce repeated reads but
    needs extra workspace that competes with the cache. Record both
    slot count and context capacity. Repeat with prefix caching enabled
    because recurrent checkpoint boundaries limit merging even when no
    prefix is reused. Keep ordinary projection widths fixed and confirm
    the smaller batch already uses the same grouped kernel in every layer.
    [Shared reads across prompt chunks](perf-notes-expert-cache.md#sharing-reads-across-prompt-chunks).

81. Replay routing decisions before benchmarking a cache policy.
    Record the layer, batch size and ordered expert IDs immediately
    before placement. Replay each layer independently at the measured
    capacity. Require the baseline miss count to match the server.
    Separate prompt misses from decode misses and count how many
    batches actually stall. Check a different input sequence and a
    topic change. Then run both servers without tracing, holding cache
    capacity and chunk width fixed. Reproduce mismatches at the same
    capacity before attributing them to eviction.
    [Expert reuse measurements](perf-notes-expert-cache.md#ranking-experts-by-reuse).

82. Check whether cache capacity changes the arithmetic kernel. Choose
    two partial banks so a fixed set of experts fits in only one. Compare
    complete vocabulary rows at forced histories across capacities, then
    compare merged and separate passes. Hold chunk width fixed before
    testing automatic placement. Keep an all-resident control and exercise
    the boundary below which grouping is still conditional.
    [Q8 capacity comparison](perf-notes-expert-cache.md#stable-q8-prefill-across-cache-sizes).

83. Check the work done on cache hits. When a caller consumes only
    the first few entries of a sorted list, benchmark stable partial
    selection against the full sort. Replay the original routing order
    and compare every assignment, including ties and empty slots.
    Keep the number of transfers and bytes fixed when attributing a
    change to placement time. Report the full workload independently.
    [Expert placement costs](perf-notes-expert-cache.md#selecting-only-the-required-evictions).

84. Sweep both sides of the expert grouping threshold on the full
    checkpoint. A longer input finishing sooner can expose a dispatch
    change. Compare grouping alone with grouping plus higher precision
    in the dense projections feeding the router. Verify complete
    vocabulary rows against an independent engine at fixed histories.
    Separate first use from repeated uncached prompts and report time
    to first text, decode, total time and output agreement independently.
    [Full Qwen3.6 comparison](perf-notes-omlx.md#full-qwen36-mlx4-on-m2-pro).

85. Rotate routed expert IDs across the entire bank when measuring
    a decode kernel. A fixed route can turn a memory bandwidth test
    into a cache hit test. Cross output width with the packed-code
    arithmetic and verify the host grid uses the same width as the
    shader. Check short indexed prompts and the first grouped width
    before timing long generations on the complete checkpoint.
    [MLX4 indexed experts](perf-notes-omlx.md#four-channel-indexed-mlx4-experts).

86. When a shared expert has the same width as routed experts, test an
    extra slot in the projection grid. Normalize only the original
    routes and add the shared result last. Measure a separate scalar
    gate alongside the projections and a gate inside the kernel. Count
    threadgroup storage even for a branch taken by only one group.
    Compare full-vocabulary rows at fixed histories before timing
    streamed text. A lower dispatch count can still increase latency.
    [Shared MLX4 expert](perf-notes-omlx.md#shared-mlx4-expert-on-m2-pro).

87. Measure grouped projections by the number of tokens assigned to
    each expert. The same prompt can contain one-row and full tiles.
    If the packed values run along K, try computing the transposed
    product so adjacent values belong to the same SIMD lane. Compare
    loading fragments directly with staging them in threadgroup memory.
    Force every partial tile length alongside full groups in a CPU
    reference test. Check first use separately from warm throughput.
    [MLX4 expert tiles](perf-notes-omlx.md#short-mlx4-expert-tiles-on-m2-pro).

88. Compare on-disk and resident bytes for every projection that runs
    once per layer. Measure a transpose alone before adding compression.
    For a routing decision, check every reconstructed weight bitwise
    and preserve the original reduction order. Compare all router logits,
    then the full vocabulary at fixed token histories. Include the
    retained prefill copy in the memory budget and time cold startup
    separately from steady decode.
    [Packed router](perf-notes-omlx.md#packed-qwen-router-on-m2-pro).

89. Before attributing different completions to an optimized kernel,
    capture the actual server token IDs and replay its physical prompt
    chunks. A direct call using the same checkpoint can cross a different
    kernel threshold. Confirm that instrumentation preserves the original
    output hash and exclude synchronized score reads from throughput runs.
    [Server disagreement checks](inference-correctness.md#diagnose-a-disagreement-between-servers).

90. For a routed model, compare expert sets at each layer before
    changing precision. Record the score gap between the last selected
    and first excluded expert. In a separate diagnostic replay, swap
    those two scores at the first differing layer of the flagged token.
    Check preceding rows byte for byte and measure later rows against
    the original reference. Never use forced routes for throughput.
    [Qwen3.6 router sensitivity](perf-notes-omlx.md#qwen36-router-sensitivity-on-m2-pro).

91. Sweep one token below, at and above each scheduler boundary.
    Subtract the token reserved for sampling before calculating the
    final chunk size. Compare a separate pass with sharing just the
    routed expert work. Keep other products at their original widths.
    Cross the final chunk size with the number of full chunks already
    merged. Check every continuation logit and checkpoint location.
    [MLX4 partial chunks](perf-notes-omlx.md#partial-mlx4-prefill-chunks-on-m2-pro).

92. At a projection crossover, count activation packs and products
    separately. Cross input and output widths with lengths just before
    and after a complete slice. Try padding only scratch storage.
    Keep the logical row count for reads and stores and check an extra
    guard row. Compare every output with independent smaller products
    and verify the fallback precision at the next dispatch boundary.
    [MLX4 partial activation packs](perf-notes-omlx.md#partial-activation-packs-on-m2-pro).

93. When wide products dominate, vary both output channels and
    token rows per SIMD group. Count the resulting threadgroups as
    well as the bytes reused. Test full slices separately from a
    partial last slice. A short remainder can select a different
    reduction even if the full prefix is identical. Compare every
    live value around each remainder threshold and retain the original
    order of accumulation.
    [Wide MLX4 projection](perf-notes-omlx.md#wide-mlx4-projections-on-m2-pro).

94. Compare a small decode batch with both its previous implementation
    and independent single-row calls. A two-row batch can pay for an
    eight-row tile. Try sharing the weight loads across two full-precision
    dot products. Check all vocabulary rows at fixed histories before
    timing synchronized requests. Record agreement with the serial
    winners separately from response hashes against the parent.
    [Two-row MLX4 decode](perf-notes-omlx.md#two-row-mlx4-decode-on-m2-pro).

95. Sweep the delay between two clients around the scheduler's
    admission deadline. Timestamp client sends, scheduler submissions
    and the first prompt dispatch separately. Count later prompt steps
    interleaved with decoding. Report each client's first text, the
    longest inter-token gap and the time both clients finish. Keep lone
    requests and arrivals beyond the deadline as controls.
    [MLX4 prompt admission](perf-notes-omlx.md#idle-mlx4-prompt-admission-on-m2-pro).

96. Submit a second prompt after a fixed token of an active stream.
    Rotate chunk sizes on one loaded model and measure both the late
    client's wait and the longest gap in the first stream. Leave margin
    below the stall budget. Then repeat with fresh processes and pass
    each measured plan to the scheduler. Record busy-host fallbacks
    separately and compare token IDs for both streams.
    [MLX4 mixed steps](perf-notes-omlx.md#grouped-mlx4-prefill-during-active-decode).

97. Verify startup and serving separately. Give each revision and
    configuration its own empty calibration cache. Check for a fresh
    measurement on an idle host and a cache hit on every restart.
    Record the actual slot count, context, chunk size and speculation
    mode. Increase active streams up to one below capacity before
    admitting a late prompt. Count individual budget overruns and
    compare per-client hashes within each build as well as across builds.
    [Idle calibration replay](perf-notes-omlx.md#idle-cli-calibration-and-http-replay).

98. Hold token histories and decode width fixed while changing how
    prefill splits prompts across calls. Then fix prefill and vary
    decode width. At the first disagreement, compare the two candidate
    logits with an independent reference. Test expert grouping and
    dense projection precision separately. Replay the winning layout
    over HTTP to include the cost of waiting for peers.
    [MLX4 prompt groups](perf-notes-omlx.md#short-mlx4-batches-with-three-to-seven-prompts).

99. Test whether a kernel cutoff also belongs in admission control.
    Hold the waiting deadline fixed. Pack equal prompts around the
    cutoff, then repeat with automatic planning and mixed lengths.
    Time the earliest and latest first text from the same clock.
    Compare one large pass with two calibrated passes while keeping
    the scheduler's actual row and token limits intact.
    [MLX4 admission limits](perf-notes-omlx.md#idle-admission-across-the-mlx4-projection-boundary).

100. Replay a verified optimization with the actual chunk sizes chosen
     by fresh and cached startup plans. Sweep the remainder after
     reserving the sampling token. Include zero, one below eligibility,
     the first eligible remainder and the largest possible tail.
     Compare continuation logits exactly when sharing reads preserves
     the arithmetic. Repeat with prompt caching and cold prefixes to
     expose checkpoint boundaries.
     [Calibrated MLX4 tails](perf-notes-omlx.md#partial-mlx4-chunks-with-automatic-planning).

101. Separate per-request limits from limits on a whole GPU dispatch.
     Hold the first pass fixed, sweep the remaining rows per request
     across the kernel threshold and record their sum. Compare with
     cases where every span qualifies individually. Time the final
     pass in isolation, then measure the same layouts with real
     arrivals. Check that admission can collect enough peers while
     each pass still respects its own token budget.
     [Short MLX4 spans](perf-notes-omlx.md#short-spans-across-a-256-row-pass-boundary).

102. When an extra input token reduces latency, count the rows that
     actually reach the last GPU pass. Check the same width with one
     client and several clients. Sweep below the current cutoff to
     find the break-even point. Retest every enabled width and its
     immediate neighbors, then inspect dispatch labels to verify that
     unrelated projection kernels stayed on their original paths.
     [Short MLX4 crossover](perf-notes-omlx.md#short-mlx4-expert-crossover-on-m2-pro).

103. Audit which calibration measurements actually fit the startup
     deadline. Compare the same widths in different probe orders and
     check fresh and cached plans. Record both solo and concurrent
     performance. A wider pass can change expert routing, so replay
     differing outputs on identical histories and check an independent
     reference before applying the same width to both workloads.
     [MLX4 calibration order](perf-notes-omlx.md#calibrating-the-wide-mlx4-prefill-pass-first).

104. For routed prefill, keep the total assignments, activated expert
     set and input matrix fixed. Move one token between each pair of
     equally loaded expert groups. Compare the rows whose assignments
     stayed fixed to catch changes at tile boundaries. Verify the
     expected kernel labels in a profiling pass and warm the ordinary
     recorder separately. Require a gain on real requests before
     shipping a faster isolated kernel.
     [MLX4 assignment boundaries](perf-notes-omlx.md#mlx4-assignment-boundaries).

105. Separate calibration cache lookup, tokenizer conversion, runtime
     index construction and model loading. Look for intermediate
     objects built only to recover metadata. Hash the entire metadata
     map and measure allocations before testing fresh server processes
     through their first streamed text. Record whether checkpoints
     actually use distinct tokenizer layouts.
     [MLX startup costs](perf-notes-calibration.md#mlx-tokenizer-conversion-and-startup-cache-costs).

106. Inspect the machine code of repeated fixed-size copies. A constant
     destination length alone may still leave a variable-length copy
     in the inner loop. Check the generated instructions for both
     builds, compare complete tensor digests, then measure file loading
     separately from first text. Reverse launch order to expose page
     cache effects.
     [MLX4 BF16 copies](perf-notes-omlx.md#fixed-size-mlx4-parameter-copies).

107. Hold checkpoint bytes fixed and vary the number of independent
     tensors. Compare serial loading, a packing worker and concurrent
     readers. Sweep reader counts on both small and memory-intensive
     models. Record wall time, process CPU time and peak footprint
     separately. Check the full tensor digest, filter order and
     deterministic failure handling before timing the server.
     [Concurrent MLX loading](perf-notes-omlx.md#concurrent-mlx-checkpoint-loading).

108. Sweep the number of simultaneous prompts across one and two
     prefill passes. Count cache rows after reserving the sampling
     token. Record first text for each client, longest pause and
     last completion against a common clock. A late prompt can
     inflate decode time for clients already streaming. Repeat with
     unequal lengths and longer generations. Compare each prompt
     across runs and against a separate greedy implementation.
     [Idle MLX4 admission](perf-notes-omlx.md#two-512-row-passes-for-idle-mlx4-admission).

109. When servers disagree, run the same token IDs through both
     a pinned reference and the reference bundled with the peer.
     Keep the weights, cache initialization, precision and greedy
     policy fixed. Compare reference token IDs at the first differing
     step. Report timing for equal texts separately and count unique
     inputs alongside repeated responses.
     [Version comparison](perf-notes-omlx.md#cross-check-the-reference-version).

110. Sweep the shared chat header independently of the user message.
     Compare the token counts of the rendered header, the first prefill
     chunk and the first recurrent checkpoint. If an entire chunk fits
     before the first checkpoint, test retaining its state. Measure
     the cost of the first request separately from new conversations
     with varying questions. Verify cache hits and output hashes,
     including when automatic calibration falls back under load.
     [Short system prompts](perf-notes-omlx.md#short-system-prompts-between-prefill-boundaries).

111. Isolate a busy startup policy by overriding only the utilization
     sample in a test build, then repeat with production binaries and
     explicit settings. Where a recurrent checkpoint falls inside a
     matrix pass, split the scan independently. Check cold logits for
     exact agreement, then compare the narrower restored suffix by
     greedy winner, cosine and total variation.
     [Wide MLX4 pass](perf-notes-omlx.md#short-header-snapshots-inside-a-wide-mlx4-pass).

112. When one operation spans multiple prefill chunks, distinguish
     the cache position in the full prompt from the offset inside the
     current chunk. Test a checkpoint just inside the next chunk and
     one row before its end. Check a queued branch that must stop the
     merge. Alternate related headers to measure the cost of moving a
     checkpoint beyond their common prefix.
     [Merged header checkpoints](perf-notes-omlx.md#shared-headers-in-the-second-merged-chunk).

113. Test a cache optimization both before and after the slots fill.
     Log which idle slots can hold a state, the restored position on
     the first branch switch and the positions on both later branches.
     Repeat with more header families than the initial empty slots can
     serve. Revisit unrelated chats using their actual generated
     answers to detect displaced continuations.
     [Idle-slot comparison](perf-notes-omlx.md#retaining-a-common-chunk-for-related-headers).

114. Distinguish a KV page hit from a usable recurrent checkpoint.
     Trace the stored lengths and slot choices through eviction.
     Compare keeping an early boundary, moving the longer state and
     changing which idle slot yields next. Revisit in both orders,
     then replace the entire working set to check that old entries
     cannot crowd out new ones. Repeat the first-switch test as a
     control for related headers.
     [Header eviction](perf-notes-omlx.md#retaining-evicted-shared-headers).

115. Check cache limits against actual checkpoint positions. A
     512-token prefill tile and a 512-token checkpoint interval can
     hide two separate limits. Vary the maximum chain length and
     the size of the history eligible for replacement independently.
     Confirm the hit count in forward and reverse order and compare
     restored logits after releasing the original state buffer.
     [Long shared headers](perf-notes-omlx.md#long-shared-headers).

116. When a cache path checks a kernel capability, identify which
     operation actually needs that kernel. Test eviction of existing
     checkpoints separately from capture inside a pass. For dense
     and routed models, compare exact cold logits and restored
     distributions, and include a header below the eligibility limit.
     [Dense recurrent headers](perf-notes-omlx.md#dense-qwen35-header-reuse).

117. Time fresh requests separately from exact repeats and extensions.
     Sweep one input row at a time around matrix tile boundaries to
     find where scoring the final prompt token in the same pass pays
     off. Force identical continuation IDs for the full-logit comparison
     and verify the saved state immediately before the sampling token.
     [Dense short prompts](perf-notes-omlx.md#cold-short-prompts-on-dense-mlx4).

118. When including the sampling row changes the cost of a routed
     prompt, inspect both the row count and the output selection.
     Check whether a full expert product lost grouping just because
     the final layer returns one row. Test the first partial tile
     against immediate replay and an independent FP32 reference.
     [Routed short prompts](perf-notes-omlx.md#cold-short-prompts-on-routed-mlx4).

119. When a longer prompt runs faster, sweep the physical row count
     after reserving the sampling token. Repeat at offsets of whole
     prefill chunks. Check whether each output row reloads and decodes
     the same quantized weights. Compare scalar reuse and matrix tiles
     at the same precision, checking both wide and narrow outputs.
     [IQ4_XS FP32 batches](perf-notes-quant-prefill.md#iq4_xs-fp32-batches-on-m2-pro).

120. Group formats by the order in which lanes read packed values.
     Keep the matrix schedule fixed while specializing the byte stride,
     scale and bias at pipeline creation. Exercise every format in one
     process to catch shared pipeline cache keys. Check nonzero offsets,
     partial tiles and fallback shapes against independent dequantization.
     Like [Unsloth's row limits](https://github.com/unslothai/unsloth/blob/main/unsloth/kernels/utils.py),
     keep the crossover device-specific. Remeasure it for each new layout.
     [Four-bit layout comparison](perf-notes-quant-prefill.md#four-bit-layout-comparison).

121. Before lowering a row threshold, sweep output widths at the
     smallest proposed batch. Include the widths between a small win
     and a large win. GPU occupancy can change at tile boundaries.
     Keep the old dispatch through any intervening losses and test
     the first enabled width separately. Confirm the result on a
     full model with both short inputs and partial final chunks.
     [Q2_K and Q3_K row thresholds](perf-notes-quant-prefill.md#q2_k-and-q3_k-row-thresholds).

122. Separate token reuse from output reuse. Sweep the number of
     eight-token tiles per SIMD group independently of the number of
     output fragments. Include both short and long input dimensions
     at the same output width. Check unrolling at each tile count.
     Warm every specialization and compare full logits byte for byte
     when the reduction order should stay fixed.
     [Single-fragment tiles](perf-notes-quant-prefill.md#single-fragment-tiles).

123. When separate GPU timing sweeps disagree, pair the two paths
     in one profiling recorder. Use the same input and weight buffers,
     alternate the dispatch order and check both event labels. Compare
     warm medians at each shape. Choose a common threshold from the
     slowest layout and validate it with independent server builds.
     [Short IQ grid batches](perf-notes-quant-prefill.md#short-iq-grid-batches).

124. At a row threshold, benchmark both reserving and including
     the sampling token. Check which projection actually changes
     precision. Compare whole vocabulary vectors through subsequent
     forced steps, since a changed winner can first appear after the
     initial output. Recheck exact replay, extension and branching
     with the prompt cache enabled.
     [Scoring short Llama prompts](perf-notes-quant-prefill.md#scoring-short-llama-prompts).

125. When a request crosses both a scheduler and a kernel threshold,
     test the parent, kernel-only and combined builds on the same
     histories. If a later prediction changes, replay with the old
     scheduler before deciding which threshold to adjust. Sweep
     neighboring output widths and include partial final chunks.
     [Narrow four-bit projections](perf-notes-quant-prefill.md#narrow-four-bit-projections).

126. At a precision boundary, retest the scheduling choice for each
     architecture and weight layout. Include several offsets from
     natural histories and arithmetic token sequences. Feed both paths
     the same continuation IDs. For recurrent layers, also restore the
     state from immediately before sampling and compare the next scores.
     [Mapped Qwen3.5 IQ4_XS](perf-notes-omlx.md#short-mapped-iq4_xs-prompts-on-qwen35).

127. When the first input in a new tile breaks even, time the rest
     of that tile before setting a cutoff. The baseline may start the
     same tile one input later. Include every width in the validation
     sweep and keep the first width beyond the limit as a control.
     [Dense MLX4 scoring](perf-notes-omlx.md#extending-dense-mlx4-scoring-to-64-inputs).

128. Separate admission timing from prompt scoring in concurrent
     tests. Measure each change alone and both together, rotating
     the burst order. Record the earliest response, the time until
     everyone has text, the longest stream gap and completion time.
     Check uneven prompt lengths and each sequence's continuation.
     Resolve changed near ties with an independent reference.
     [Short concurrent dense prompts](perf-notes-omlx.md#short-concurrent-dense-prompts).

129. Sweep the remaining prompt length separately from the cached
     prefix length. Seed, extend, repeat and extend again. Compare
     both returned text and the number of restored tokens at each
     stage. Include a prefix one token short of a full page so that
     the pre-sampling state can fall exactly on a page boundary.
     [Dense Qwen3.5 suffixes](perf-notes-omlx.md#short-dense-qwen35-suffixes).

130. After a successful continuation, fork again from the original
     prefix. Record how many rows survive at each branch, including
     one token before and after a page boundary. Separate the cost
     of copying the live state on the first extension from the saving
     on the next branch. Compare restored logits with a direct live
     continuation and test under constrained snapshot budgets.
     [Live Qwen3.5 prefixes](perf-notes-omlx.md#keeping-a-live-qwen35-prefix-for-sibling-requests).

131. For a routed cache hit, compare direct live continuation,
     restoration after a sibling and cold recomputation. Keep the
     seed and next tokens identical. Compare every score before
     drawing the next token and stop at the first differing history.
     Check an independent engine with both split and continuous input.
     [Direct continuation as a cache oracle](perf-notes-omlx.md#direct-continuation-as-a-cache-oracle).

132. Test cache admission and replacement together. Fill the state
     pool with long histories, interleave shorter ones, then revisit
     the originals. Compare the parent, unrestricted admission and
     a capacity-aware policy. Trace owner and prefix length for all
     snapshot types, including ordinary prompt replay.
     [Short live prefixes](perf-notes-omlx.md#short-live-prefixes-under-cache-pressure).

133. Count the rows that actually reach each kernel on a cache hit.
     A separate sampling pass can put the remaining prefill one row
     below a grouping threshold. Test both sides, then replay and
     extend the prompt. Compare any changed follow-up against an
     independent engine with the same split and with continuous input.
     [Routed suffix measurements](perf-notes-omlx.md#short-routed-mlx4-suffixes).

134. Separate queue admission from scoring eligibility. Enable the
     default cache, vary the first token to force misses, then replay
     and extend. Measure the earliest client, the last client to see
     text, completion and gaps between chunks. Compare a lone request
     after a burst with one after idle time.
     [Dense burst measurements](perf-notes-omlx.md#short-dense-bursts-with-prompt-reuse-enabled).

135. Check that the scheduler actually reaches the optimized kernel.
     Populate dependency lists for both unrelated prompts and real
     forks. Test the decision on their contents. When a batch records
     several snapshots, force fewer buffers than requests and replay
     every surviving snapshot against separate scoring.
     [Batched scoring with private replay](perf-notes-omlx.md#batched-scoring-with-private-replay).

136. Sweep the replay boundary as well as the prompt length. Hold
     the cached prefix fixed, then vary suffix length so the snapshot
     falls before, on and after a page boundary. Track per-client hits,
     original answers, repeats, extensions and returns to older seeds.
     Compare differing repeats with both direct and cold scoring.
     [Batched suffix results](perf-notes-omlx.md#batched-suffixes-across-replay-boundaries).

137. Compare simultaneous requests with the number of recurrent
     snapshots that fit, then count idle slots separately. Trace the
     state owner during admission, prefill, release, repeat and
     extension. Fill previously empty slots before judging steady
     performance. Verify the retained continuations and buffer count.
     [Replays under pressure](perf-notes-omlx.md#replaying-bursts-beyond-the-snapshot-capacity).

138. Sweep replay lengths upward, then return to a shorter request.
     Record full hits per client and the time until everyone has text.
     Separate first launch, steady replacement and protected longer
     histories. Trace ownership when eviction moves a snapshot and
     assert the input length after constructing token fixtures.
     [Comparable idle histories](perf-notes-omlx.md#replacing-comparable-idle-histories).

139. Trace committed storage separately from configured capacity.
     Align simultaneous requests with a pool growth boundary and
     repeat from fresh processes. Identify the last writer and first
     reader before deferring a copy. Force exhaustion and copy failure,
     then compare restored scores and check reference counts.
     [Deferred KV page copy](perf-notes-omlx.md#deferring-the-final-kv-page-copy).

140. Split arrivals into early and late groups while keeping prompts
     and total concurrency fixed. Trace which earlier snapshots survive
     the first group. Force a partial reservation to fail and check that
     fallback rebuilds all destinations. Report per-client hits, median
     and maximum latency, and an unstaggered control.
     [Staggered arrivals](perf-notes-omlx.md#staggered-arrivals-under-snapshot-pressure).

141. Sweep client counts below, at and above the combined capacity
     of private buffers and spare slots. Precede a long prompt with a
     page-aligned one and inspect which states survive. Compare full
     score vectors on the same scan, then measure text variation
     across launches and against an independent implementation.
     [Routed replay capacity](perf-notes-omlx.md#routed-replay-capacity-and-idle-page-eviction).

142. Saturate all slots and distinguish a snapshot shortage from a
     KV shortage. Include output rows when sizing the control pool.
     Refit the full memory request before increasing a buffer limit.
     Compare identical host budgets, explicit context floors and
     pressure fallback alongside cold, repeat and extension timings.
     [Full-concurrency replay planning](perf-notes-omlx.md#full-concurrency-replay-planning-on-m2-pro).

143. Separate reserved, committed and live memory. Measure the fit
     on identical host budgets, then test a minimum context between
     the two fits. Force growth during live inference and verify both
     the byte bound before allocation and every score after growth.
     [Sharing uncommitted KV capacity](perf-notes-omlx.md#sharing-uncommitted-metal-kv-capacity-with-replays).

144. Check whether a slow intermediate batch width prevents reaching
     faster widths. Divide each measured stream count by its step time,
     including widths beyond the first admission rejection. Measure the
     rejected width with fixed parallelism, then recalibrate from scratch.
     Separate kernel speed from the effect of more slots and more cached
     prompts by running the kernel alone and with the new cache policy.
     [IQ4_XS paired decode](perf-notes-quant-prefill.md#paired-iq4_xs-decode-and-automatic-admission).

145. Compare the planner's model dimensions with the layers the
     decoder actually runs. Subtract declared draft layers before
     counting generation projections. Check one file with and one
     without a draft in tests. Sweep real checkpoints with different
     state sizes and predict how many simultaneous prompts fit before
     measuring the hit rate and forcing KV growth.
     [Qwen3.5 GGUF measurements](perf-notes-calibration.md#qwen35-q4_k_m-prompt-reuse).

146. Vary how the cache is populated independently of how it is
     queried. Fill one request at a time and replay the whole set
     simultaneously. Keep the process alive as lengths cross a page
     boundary. Include the sampling token when translating checkpoint
     positions to prompt lengths. Check for unused storage before
     evicting an idle history.
     [Staggered prompt reuse](perf-notes-calibration.md#staggered-prompt-reuse).

147. Test replacement policy with a changed suffix as well as an
     exact repeat. Run two rounds on the same decoder. A hit can change
     the eviction priority of a checkpoint in the next round. Count
     private, page-backed and detached states separately and distinguish
     full restoration from a partial hit. Force KV growth at peak usage.
     [Long prompt replay and branching](perf-notes-calibration.md#keeping-a-branch-point-and-a-final-prompt).

148. Hold the cache budget and request count fixed while increasing
     the number of intermediate checkpoints per prompt. Measure hits
     at the exact end, at the preceding full page and farther back.
     Compare edits near the end and halfway through the same input.
     Report losses for early edits separately from aggregate gains.
     [Checkpoint competition across chunks](perf-notes-calibration.md#checkpoint-competition-across-chunks).

149. Reproduce the worst regression from the preceding sweep. Keep
     the prefill splits unchanged and vary only the retention policy.
     Measure the extra storage at the same stream count. Check that
     lower cache limits still work and that growing KV releases the
     additional states first. Verify both the recovered case and the
     original wins. [Midpoint edits](perf-notes-calibration.md#recovering-midpoint-edits).

150. Trace a missing checkpoint from selection to eviction. Log
     scheduled positions, retained positions and slot owners after each
     completed request. Separate a checkpoint that was skipped from
     one that was displaced. Swap positions within the same interval
     and verify the count across budgets before timing fresh binaries.
     [Midpoint selection under pressure](perf-notes-calibration.md#midpoint-selection-under-pressure).

151. Compare single-request and multi-request eligibility for the
     same projection layout. Sweep the sum of input rows across
     dispatch thresholds as well as each prompt length. Require zero
     cached rows for every cold measurement. Check grouped scores and
     restored scores against separate scans before comparing text.
     [Dense Q4_K bursts](perf-notes-omlx.md#cold-q4_k-prompt-bursts).

152. Vary peer count, aggregate rows and the time allowed for arrivals
     independently. A higher row ceiling alone may leave a burst
     split across several steps. Check the first-arrival deadline
     with a virtual clock and benchmark smaller bursts that may pay
     extra waiting time without filling the batch.
     [Dense prompt arrival window](perf-notes-omlx.md#dense-prompt-arrival-window).

153. Check whether batching limits duplicate an existing eligibility
     check in the projection code. Test each newly eligible format.
     Repeat comparisons with identical native weights, verified IDs,
     caches disabled and a separate numerical reference. Count exact
     matches before inspecting whitespace differences.
     [Dense 9B comparison](perf-notes-omlx.md#dense-9b-bursts-on-mlx4-and-iq4_xs).

154. After a batching change, compare the first unequal greedy IDs
     on the shared history. Check their reference ranks and margin.
     Vary prefill, decode, output projection and KV storage precision
     independently. Reject expensive changes that merely move the
     disagreements. [First-decision audit](perf-notes-omlx.md#first-decision-audit-for-dense-mlx4).

155. When admission leaves one client waiting, measure adjacent
     widths with fixed slots before changing the estimator. Match
     dispatch thresholds against the actual projection dimensions
     after concatenation. Isolate the kernel on identical plans and
     check that the wider batch adds throughput before recalibrating.
     [Qwen3.5 2B gate crossover](perf-notes-calibration.md#qwen35-2b-at-the-16-stream-boundary).
156. Follow a projection through the recorder in dispatch order.
     Check the stored type, packed dimensions and earlier returns
     before widening a kernel threshold. Confirm the selected GPU
     event and compare with the expanded result. Alternate shapes
     within one process to catch incorrect pipeline reuse, then
     separate first text from completion on the real server.
     [Qwen3.8 27B recurrent projection](perf-notes-calibration.md#qwen38-27b-recurrent-projection).
157. Sweep both sides of the total prompt row budget at fixed
     concurrency, then change concurrency at the same row count.
     Check how the arrival deadline and the scoring pass each use
     the budget. Recheck every remaining input length after arrival.
     Compare both generated text and independent versus grouped
     vocabulary scores before enabling a model. A matching text
     sweep can still hide a changed top token on another prompt.
     [Short 2B bursts above 112 rows](perf-notes-calibration.md#short-2b-bursts-above-112-rows).
158. Separate arrival timing from scoring in the experiment.
     Compare the parent, a longer collection window with the
     existing scoring limit, and both changes together. Count
     prefix rows separately from the sampling rows. Replay an
     unequal output alone, in its original batch, and after the
     preceding requests. Save token IDs for each reproduction.
     [Collecting peers before separate scoring](perf-notes-calibration.md#collecting-peers-before-separate-scoring).
159. Sweep both dimensions of a partial matrix tile before
     generalizing a kernel crossover. Compare the remaining rows
     with an independent float64 dot product of the rounded operands.
     Keep full tiles bit-exact and test the first rejected shape on
     its original path. Verify the effect on adjacent stream rates
     before claiming an admission gain.
     [Two trailing rows on 2048-input projections](perf-notes-calibration.md#two-trailing-rows-on-2048-input-projections).
160. When a batching rule depends on a kernel tile, inspect whether
     that tile is needed to collect requests or only to score them.
     Hold the scoring cap fixed and test formats with different
     kernel layouts on the same model. Report synthetic and natural
     prompts separately. For text mismatches, compare each build
     with an independent reference using the same weights.
     [Collecting 9B MLX4 and IQ4_XS prefixes](perf-notes-omlx.md#collecting-9b-mlx4-and-iq4_xs-prefixes).
161. Trace the first rejected stream before tuning a cache-hit
     slowdown. Record both adjacent widths, sample counts, predicted
     steps, measured throughput and the actual queue decision.
     Benchmark the rejected width even if a much larger batch is
     faster. Compare each sweep separately and extend the run past
     the next observation window to see if the gain persists.
     [The ninth MLX4 stream after online calibration](perf-notes-calibration.md#the-ninth-mlx4-stream-after-online-calibration).
162. Check the sample count at the next width after a throughput
     improvement. A wide burst can skip over the newly exposed
     bottleneck before its timing bucket matures. Alternate just
     the two adjacent client counts, trace the first rejection,
     then restore the wider mix. Compare equal slot plans and
     cache hits before attributing latency to scheduling.
     [Ten-row MLX4 projection](perf-notes-calibration.md#ten-row-mlx4-projection).
163. After optimizing a partial tile, test every remaining width
     through the next full tile in the same binary. A faster width
     raises the throughput required to admit its neighbor. Compare
     full-tile and trailing-dot schedules, check single-channel
     indexing and bound the error on each changed row independently.
     [Extending MLX4 beyond ten rows](perf-notes-calibration.md#extending-mlx4-beyond-ten-rows).
164. Retest the arrival window after improving sustained concurrency.
     Divide the prefill tile by the maximum peer count and sweep
     through that boundary with the scoring cap fixed. Include the
     first excluded length, a one-token budget shortfall, mixed
     prefixes and restored logits. Compare simultaneous clients
     with smaller bursts that may pay the extra wait.
     [Full prefill window for dense 9B MLX4](perf-notes-omlx.md#full-prefill-window-for-dense-9b-mlx4).
165. Sweep client count and input length independently at the
     same prefill budget. When a full group no longer fits, check
     whether a smaller group still saves a pass. Compare collection
     deadlines at fixed capacity and report the slow individual
     bursts alongside the median. Include clients above the target
     and pairs on a server with spare slots.
     [Smaller MLX4 bursts with longer inputs](perf-notes-omlx.md#smaller-mlx4-bursts-with-longer-inputs).
166. Before increasing a collection deadline, distinguish the
     submitted length from the work left after prefix restoration.
     Benchmark cold, exact repeat and short extension separately.
     Compare a length-only rule with a checkpoint-aware rule, using
     the same warmup shapes. Test a matching history without a
     restorable state as well as a real checkpoint.
     [Estimate uncached Q4_K prompt rows before waiting](perf-notes-calibration.md#estimate-uncached-q4_k-prompt-rows-before-waiting).
167. Check the first prompt length above each scoring limit.
     If prefill can run independently, measure how many prefixes
     fit before the next tile boundary. Time pairs and larger
     bursts separately. Inject a third arrival during the initial
     wait and check the deadline against the first submission.
     Compare top tokens as well as distribution distances at every
     added length for each checkpoint. A small distance can still
     reverse the top two scores.
     [Collect longer prefixes before separate scoring](perf-notes-calibration.md#collect-longer-prefixes-before-separate-scoring).
168. Measure who benefits when a burst exceeds one prefill pass.
     A faster last response can hide higher latency for most clients.
     Record first and final text per client. Then stagger two groups
     so the second reaches the scheduler during the first prefill.
     Compare the rows left to process with the mixed rows available
     before decode finishes. Check each group, the mean across all
     clients and the slowest response at each output length.
     [Finish short MLX4 replies before a cold prefill](perf-notes-calibration.md#finish-short-mlx4-replies-before-a-cold-prefill).
169. Separate the timing of admission from the precision of sampling.
     Compare immediate admission, grouped prefixes with separate
     decode, and grouped prompts with selected scoring rows. Check
     full continuations even when all first-token tests pass. Replay
     the first disagreement on the CPU using the common generated
     prefix, verify the response hashes and record the logit gap.
     Repeat the failing input after changing the scoring path.
     [Short Qwen3 prompt groups](perf-notes-calibration.md#short-qwen3-prompt-groups).
170. Test a short prompt twice, once alone and once after a long
     shared prefix. Prime the prefix outside the timer. Verify the
     exact restored row count per client and keep the new tokens
     distinct. Compare the admission estimate with the position
     returned by the real reservation. Include a long prompt with
     the same number of rows left after a prefill chunk to catch
     accidental changes outside the cache path.
     [Short Qwen3 suffixes after a shared prefix](perf-notes-calibration.md#short-qwen3-suffixes-after-a-shared-prefix).
171. Sweep the shared length through the first KV page with
     distinct suffixes. Give each burst a new first ID so a hit
     must come from another active client. Count the followers
     that actually reuse the header. Test unequal lengths, no
     spare page, different adapters and disabled reuse. Compare
     each branch with independent full prefill, including every
     split point between the projection tile and page boundary.
     [Share the first partial KV page](perf-notes-calibration.md#share-the-first-partial-kv-page).
172. Vary how many matching rows the scheduler actually copies.
     Treat header length and copy length as separate variables.
     Keep every failed prompt in the comparison. Reset the KV pool
     between variants and fix admission order for score checks.
     After choosing a split, repeat in reverse launch order and
     test new headers and suffixes that were held out of selection.
     [Bound the Qwen3-8B first-page copy](perf-notes-calibration.md#bound-the-qwen3-8b-first-page-copy).
173. Cross the KV page boundary with unequal suffix lengths.
     Compare simultaneous HTTP arrivals with an already queued
     burst. Count executed and reused rows, checking their sum
     against all submitted prefixes before sampling. Late followers
     may copy extra rows after a leader commits its state. Test an
     exhausted pool separately to verify that an unavailable copy
     only credits complete pages.
     [Share partial pages after a complete prefix](perf-notes-calibration.md#share-partial-pages-after-a-complete-prefix).
174. When reuse falls short of the expected row count, trace
     committed capacity, free pages, idle pages, the protected
     prefix chain and the follower's existing pages at every
     failed copy. Repeat the same token IDs with a full pool
     and a larger pool. Compare the rows saved against the
     maximum possible saving and check that failed copies
     leave no references to uncommitted data.
     [Recycle idle pages at the KV limit](perf-notes-calibration.md#recycle-idle-pages-at-the-kv-limit).
175. Probe exact repeats just before, on and after a page
     boundary. Time priming and replay separately. Check the
     minimum cached rows per client and the worst burst as well
     as the median. Exercise a growing pool and a full pool.
     Put the source page first in eviction order to catch a
     copy that accidentally recycles its own input.
     [Recover the last page on exact replay](perf-notes-calibration.md#recover-the-last-page-on-exact-replay).
176. Vary the edit distance from the end of a published prompt.
     Hold the input length constant and replace 1, 4, 8, 16, 32
     and 33 final tokens. Compare the restored position with the
     first changed token. Check both the private copy and the old
     published page. Repeat with automatic sizing to distinguish a
     capacity-dependent gain from a general throughput gain.
     [Rewind inside a published KV page](perf-notes-calibration.md#rewind-inside-a-published-kv-page).
177. Rotate more independent prompts than there are serving slots.
     Measure cold, first replay and second replay separately. Include
     prompts that end just before a page boundary and vary output
     length so generation fills some of those pages. Check whether
     replacing a short history with a longer cached chain drops the
     old tail. Measure committed KV pages and repeat with a tight
     cache budget to price the latency gain.
     [Recover prompts after slot rotation](perf-notes-calibration.md#recover-prompts-after-slot-rotation).
178. Extend evicted prompts twice. Measure cache recovery and
     scheduler estimates separately. First change only the lookup,
     then let admission estimate the same prefix. Compare time
     until every client sees text at equal recovered row counts.
     Test stale hints, changes of adapter, page crossings and
     generation that fills an otherwise private page.
     [Extend displaced prompts](perf-notes-calibration.md#extend-displaced-prompts).
179. Sweep both sides of the scheduler's prompt length cutoff.
     Time the first client, the average client and the last
     client from the same clock. Compare collection alone with
     joint scoring. Repeat independent logit checks with no
     cache and with a fixed prefix before choosing either limit.
     [Cold Qwen3 prompt batches](perf-notes-calibration.md#cold-qwen3-prompt-batches).
180. Recheck old dispatch thresholds when a neighboring kernel
     changes. Sweep one sequence across query tile boundaries
     with a long retained prefix. Vary head width and compare
     grouping, key partitions and direct attention. Verify the
     selected dispatch and causal outputs on reordered pages.
     [Grouped attention for short appends](perf-notes-calibration.md#grouped-attention-for-short-appends).
181. Sweep the prompt length and the number of projected rows
     separately. Reserving one sampling row shifts an expensive
     kernel transition by one token. Compare a separate decode,
     scoring in the prompt pass, smaller prompt chunks and
     direct projection at the same width. Check cache policy,
     output guards and independent scores before combining wins.
     [Cold prompts around 128 rows](perf-notes-calibration.md#cold-prompts-around-128-rows).
182. Change a single token inside a cached page after more
     requests than slots. Count recomputed rows past the first
     difference and time each visit separately. Include pages
     finished by generation, branch replacement, full pools
     and a check of the next decode against full prefill.
     [Edits after slot rotation](perf-notes-calibration.md#edits-after-slot-rotation).
183. Hold the prefix index key constant while varying the
     first token after it. Compare each lookup to an exhaustive
     search during eviction. Repeat with separately allocated
     copies of the same parent and time both reads and writes
     as the number of branches grows.
     [Competing page branches](perf-notes-calibration.md#competing-page-branches).
184. Replay a differing token with the same per-slot context
     and rotary profile. Compare fresh split and unsplit prefill
     before blaming cached state. Test overlapping prompts in
     shuffled order, with all clients queued and over HTTP.
     [Nested prompt prefill](perf-notes-calibration.md#nested-prompt-prefill).
185. Interleave several independent prefix chains in one burst.
     Hold client count constant while varying the number of
     chains. Separate leader selection from arrival timing.
     Include unrelated streams and compare first, mean and
     last client latency before extending a collection deadline.
     [Interleaved nested prompts](perf-notes-calibration.md#interleaved-nested-prompts).
186. Prepend the same cached system prompt to otherwise
     independent groups. Measure the extra work they can
     still share after restoration. Test the group planner
     separately from collection and check cache counters
     across servers before comparing latencies.
     [Nested groups behind a cached header](perf-notes-calibration.md#nested-groups-behind-a-cached-header).
187. Separate the minimum shared length from the copy limit.
     When a full copy changes a greedy decision, replay every
     earlier split on that input with fresh KV storage. Test
     the candidate on unseen branches, longer continuations
     and both sides of the dispatch boundaries.
     [Short Qwen3-8B first-page forks](perf-notes-calibration.md#short-qwen3-8b-first-page-forks).
188. Compare prequeued bursts with prompts arriving during
     decode. Record the longest gap seen by an existing stream
     as well as time to first text for the incoming request.
     Count the decoding rows when testing projection widths.
     [Qwen3 mixed prefill alignment](perf-notes-calibration.md#qwen3-mixed-prefill-alignment).
189. Sweep the first two rows beyond a full tile with the aligned
     width and the next padded width as controls. Check the actual
     number of rows sent to the GPU. A scheduler that holds back
     the sampling row can hide a faster kernel. Compare both fresh
     and replayed scores with a standalone decode.
     [Wide projection tails](perf-notes-calibration.md#wide-projection-tails).
190. Test projection widths on each side of the output grid
     crossover. Measure the effect of packing the narrow outputs
     separately from the wide ones. Replay longer products whose
     first slice happens to equal the optimized prompt length.
     [Compact tails on even tile counts](perf-notes-calibration.md#compact-tails-on-even-tile-counts).
191. Change only the first token of a shared header between
     bursts to separate cold reuse within a batch from prior
     cache hits. Count work against the distinct rows in the
     prompt tree, then compare the earliest and last first
     responses with requests arriving over HTTP.
     [Nested groups behind a cold header](perf-notes-calibration.md#nested-groups-behind-a-cold-header).
192. Separate the cost of reading active KV from finding and
     loading cold pages. Give the first experiment the correct
     pages for free. Replay the entire question under the same
     policy to catch answer leakage through hidden states. Budget
     both average and refresh-step latency before adding storage.
     [HorizonKV feasibility on M2 Pro](perf-notes-horizonkv.md).
193. Move the end of a shared header inside a KV page while
     keeping total prompt lengths fixed. Count both copied
     and recomputed rows. Exhaust the page pool to check that
     requests receive credit only for committed copies.
     [Nested prompts with partial header pages](perf-notes-calibration.md#nested-prompts-with-partial-header-pages).
194. Sweep the length shared within each branch separately
     from the length shared across the batch. Compare against
     the distinct prefix rows and track any client outside
     the groups separately. Reject a faster batch that delays
     that client's first response.
     [Short nested suffixes](perf-notes-calibration.md#short-nested-suffixes).
195. Count how many times the decoder reads the weights to
     serve a short prompt. Time the final sampling row both
     ways and check exact cache replay at every changed width.
     Include prompts just outside the selected interval.
     [Scoring short mapped dense prompts](perf-notes-calibration.md#scoring-short-mapped-dense-prompts).
196. Separate the cost of waiting for peers from the cost of
     scoring them. Prequeue the same requests, then compare
     arrivals on an idle server and behind an active prefill.
     Record both the first and last client to receive text.
     [Scoring queued dense prompts](perf-notes-calibration.md#scoring-queued-dense-prompts).
197. While one stream decodes, time a second prompt from its
     arrival through first text. Check the original stream's
     largest overlapping gap and joint completion. Include the
     decode row when deciding whether another row fits a tile.
     [Scoring beside a live stream](perf-notes-calibration.md#scoring-beside-a-live-stream).
198. For recurrent models, distinguish advancing a live
     stream from creating a prompt snapshot. Verify both
     streams after the shared step, including exact replay
     and the cases with one spare KV page or none.
     [Live MLX4 scoring](perf-notes-omlx.md#live-mlx4-scoring).
199. Interleave exact replays with different continuations
     of the same header. Trace which slot owns the recurrent
     state before and after each extension. Check whether a
     retained state survives the next allocation under pressure.
     [Retaining aligned idle replays](perf-notes-omlx.md#retaining-aligned-idle-replays).
200. Test one row past a page boundary and one row before
     the next. Distinguish an idle slot from a private snapshot
     even when both report the same hit. Inject a failed tail
     copy and verify ownership before timing the next branch.
     [Retaining partial replay pages](perf-notes-omlx.md#retaining-partial-replay-pages).
201. Move a failing header to the front of a fresh server's
     workload. If the miss moves to another length, vary the
     number of retained snapshots. Count the first extension
     separately from later siblings and replay both streams.
     [Reusing a header before the first full page](perf-notes-omlx.md#reusing-a-header-before-the-first-full-page).
202. Vary the number of intervening headers independently of
     their lengths. Alternate distinct headers of equal length
     to catch key collisions. Compare private, idle and spare-slot
     restores, and require matching logits after the original
     owners have released their state.
     [Alternating short headers](perf-notes-omlx.md#alternating-short-headers).
203. Trace which slot supplies a hit and which slot receives
     the resumed request. Interleave a short branch with an
     exact repeat that ends on the next page boundary. Check
     that the repeat leaves the branch usable. Then evict its
     page and require a miss even if the state still exists.
     [Parking short headers in idle slots](perf-notes-omlx.md#parking-short-headers-in-idle-slots).
204. Measure the first and last clients to receive text in
     each synchronized burst, plus the time until all finish.
     Count the rows actually processed before sampling and test
     on each side of the pass boundary. Keep a throughput win
     that delays early clients behind the throughput profile.
     [Collecting two passes of cold dense prompts](perf-notes-omlx.md#collecting-two-passes-of-cold-dense-prompts).
205. Sort each burst by time to first nonempty text. Compare
     the first, second and last arrivals and the median across
     individual requests. A faster first reply can move most
     clients into a slower group even when the last reply also
     improves. Check a one-token reply to catch accidental
     serialization of the queue.
     [Prioritizing the first response](perf-notes-omlx.md#prioritizing-the-first-response).
206. When prompts need two passes, compare spreading partial
     prefixes across both passes with finishing whole prefixes
     in each. Sweep the output limit independently. Measure
     time to the first, middle and last replies as well as mean
     wait across all clients. Check the smaller pass for rounding
     changes against independent decoding.
     [Completing short replies between passes](perf-notes-omlx.md#completing-short-replies-between-passes).
207. Check both the grouped prediction and the restored
     sampling row before extending a scheduler policy to a
     different weight format. Distribute remainder rows as
     the scheduler does. On a changed winner, compare the top
     two logits with independent prefill and CPU decoding of
     exactly the same token IDs.
     [First response on mapped Q4_K models](perf-notes-omlx.md#first-response-on-mapped-q4_k-models).
208. Mix short and long inputs in the same burst and report
     each population separately. Compare the long prompt's
     progress before and after the short requests reach their
     sampling rows. Repeat with automatic calibration, since a
     larger mixed step can hide a gain from the first pass.
     [Short prompts beside long inputs](perf-notes-omlx.md#short-prompts-beside-long-inputs).
209. For tool requests, compare the rendered bytes with the
     published template before timing a model. Include history,
     parallel results and typed arguments. Benchmark schema parsing
     separately from streamed generation so a faster renderer is
     not mistaken for faster prefill.
     [Nano function calls](nvidia-models.md#nano-function-calls).

210. Count vocabulary projections per prompt and decode steps per
     emitted token. Keep the embedding representation identical in
     both binaries to isolate execution time. Check prompts below
     and above the matrix-vector crossover, then test a full chunk
     followed by one row and a second multi-row chunk. Compare against
     serial KV decoding and check token IDs separately from streamed
     bytes with the same EOS policy.
     [Mini 4B transformer prefill](nvidia-models.md#mini-4b-transformer-prefill).

211. Trace the actual matrix row count before sweeping a Metal tile
     boundary. A reserved sampling token shifts the boundary by one.
     Compare equal inputs with only the direct slice width changed,
     only the expansion threshold changed and only the incomplete
     group handled separately. Check the last group independently
     against CPU output. Include an aligned control and verify cache
     hits, misses and retained bytes after a second dispatch.
     [Partial Metal tiles on Mini 4B](nvidia-models.md#partial-metal-tiles-on-mini-4b).

212. Audit cache eligibility separately from multi-stream support.
     For one slot, record actual reused rows on an exact repeat,
     a branch, a continuation containing prior output and a forced
     cache miss. Check the first new row against fresh generation.
     Separate cache savings from any change to cold prefill by
     repeating the branch with reuse disabled. Compare servers only
     when both report the same number of reused rows.
     [Single-slot Nemotron reuse](nvidia-models.md#single-slot-nemotron-reuse).

213. Check whether a model serializes independent requests before
     tuning another projection. Compare synchronized bursts at one,
     two and four clients, keeping the total context and output
     lengths comparable. Divide generated tokens by the wall time
     until the slowest client finishes. Verify IDs per request,
     reverse slot order across a KV page boundary and compare full
     logits to CPU. Report automatic planning separately, including
     startup cost and whether the measurement was provisional.
     [Batched Mini 4B on Metal](nvidia-models.md#batched-mini-4b-on-metal).

214. Before attributing timing drift to GPU contention, verify the
     workload at both ends of the run. For screened output heads,
     compare the exact candidate count and winner per step in a
     separate diagnostic pass. Repeat with a fresh history. Measure
     process readiness independently of the stored calibration
     duration and include provisional runs in launch totals.
     [Repeatable drift checks](perf-notes-calibration.md#repeatable-drift-checks-for-screened-output-heads).

215. For a recurrent model, generate multiple tokens before testing
     prompt reuse. A one-token reply can leave its logits resident
     and conceal a missing checkpoint. Vary chunk boundaries and
     odd and even decode counts independently. Compare all logits
     after restoration, force a restart by editing an earlier token,
     and test the snapshot budget at its exact size and one byte
     below. Include snapshot memory and the first save in the report.
     [Nemotron-H prompt checkpoints](nvidia-models.md#nemotron-h-prompt-checkpoints).

216. Sweep edit distance as well as prompt length. Include a change
     just outside the reusable suffix and record actual cached rows
     per engine. Place a checkpoint on the first token of a chunk
     to expose missing convolution history. Compare the saved state
     with an independent scalar recurrence and confirm that the
     original scan still computes all later outputs.
     [Nemotron-H suffix edits](nvidia-models.md#nemotron-h-suffix-edits).

217. For a bounded recurrent cache, force a rewind past the newest
     checkpoint, then revisit the former branch. Verify the matched
     position and fresh output after each overwrite. Include an
     edit before the oldest retained state and a prompt just too
     short for the next checkpoint. Measure the first pass and
     record the maximum additional device storage.
     [Periodic Nemotron-H checkpoints](nvidia-models.md#periodic-nemotron-h-checkpoints).

218. For routed prefill, separate the threshold for grouping a
     physical batch from the number of tokens each expert receives.
     Benchmark earlier grouping alone, then change the projection
     tile. Hold the original inputs fixed while adding neighbors
     to cross the tile boundary. Check the full vocabulary scores
     and use a longer decode control to isolate time to first text.
     [Short Lightning prefill](perf-notes-grouped-experts.md#short-lightning-prefill-on-m2-pro).

219. For a hybrid CPU decoder, time projections and recurrent work
     separately. Hold the sampled row on the normal decode path.
     Compare serial and batched histories across chunk boundaries,
     checking convolution inputs, recurrent state, attention KV and
     final score distributions. Group expert projections by weight
     reuse while preserving each token's original reduction order.
     [Nemotron-H CPU prefill](nvidia-models.md#nemotron-h-cpu-prefill).

220. Profile the actual tensor encodings inside mixed GGUF files.
     Sample one long generation and one long prompt separately.
     Compare unpacking alone, then the dot product with the same
     unpacker. To preserve ordered sums, put independent output
     columns in SIMD lanes and advance every lane in feature order.
     Test all scale patterns, cancellation and dispatch boundaries.
     Repeat the entire timing sequence if another workload overlaps.
     [Nano Q5 projections](nvidia-models.md#nano-q5-projections).

221. When reusing a SIMD kernel across formats, compare the cost of
     a fused scalar loop with unpacking into bounded scratch followed
     by a vector dot. Include scratch traffic and worker scheduling in
     the timing. Measure any extra batch dispatch change separately.
     A shared bit width alone does not predict the best batch tile.
     [Lightning Q4 projections](nvidia-models.md#lightning-q4-projections).

222. For routed prefill, measure how often a prompt revisits each
     expert bank. Sweep prompt chunk sizes with serial expert dispatch
     first. Hold the chunk fixed and sweep concurrent expert groups.
     Include the cost of parallelism inside each projection. Bound
     scratch by the busiest expert in each group and report peak
     memory alongside latency. Check the first token beyond a full
     chunk against serial logits, KV and recurrent state.
     [Lightning CPU scheduling](nvidia-models.md#lightning-cpu-scheduling).

223. Measure matrix packing separately from multiplication. Hold
     the logical shape fixed and vary the temporary row stride to
     distinguish transpose throughput from cache conflicts. Sweep
     both sides of the physical tile boundary after subtracting
     the sampling row. Compare every score bit against the parent
     and run an independent reference with the same input IDs.
     [M2 panel packing](nvidia-models.md#m2-panel-packing).

224. For a hybrid model, profile each build mode separately. Check
     the quantization format of each dominant projection against
     the backend dispatch table. Verify the recurrent kernel against
     the actual scalar rounding sequence. For each parallel loop,
     compare the work estimate with the product of all loop bounds.
     Recheck memory, distributions and latency after changing the
     chunk size. [Nano SIMD prefill](nvidia-models.md#nano-simd-prefill).

225. For a decoder that processes the sampling row separately,
     count how often the request reads the layer weights. Compare
     batching that row with projecting the entire vocabulary only
     for the last hidden state. Test one row below, at and above
     each kernel threshold. Include two-token requests, where the
     parent may run two fast single-row steps. Check state and logits
     after the chunk boundary and record any competing CPU work.
     [Nano short prompts](nvidia-models.md#nano-short-prompts).

226. For a mostly empty matrix tile, measure the weight unpack,
     transpose and product separately. Compare the packed path
     against consuming a decoded block in registers. Include the
     first batch that needs to read a weight row twice. Validate
     the vector reduction against its scalar operation order and
     compare distributions with the parent independently.
     [Direct Q5 projections](nvidia-models.md#direct-q5-projections).

227. When CPU profiles show worker waits, measure wall time and
     total CPU time separately. Keep the maximum worker count
     fixed, vary the number of ranges claimed per worker and test
     concurrent calls from the same pool. Check alignment and
     exact row coverage under the race detector. Compare dense
     and routed models because nested projections change worker
     availability. [CPU scheduling](nvidia-models.md#quantized-projection-scheduling).

228. Test a new decode reduction twice. Generate freely from the
     same prompt and record the first differing token. Then replay
     identical token IDs after every prediction, comparing the full
     score distribution at each step. This separates numeric drift
     in the recurrent state from the effect of consuming different
     histories. Keep the two results separate.
     [Single-row Q5 decode](nvidia-models.md#single-row-q5-decode).

229. Trace fallback dispatch on the backend named in the test.
     A mixed checkpoint can use a native kernel for one encoding
     and a slower fallback for another. Time both paths independently.
     Look for recurrent updates followed by a strided read of the
     same state. Test fusing that read before parallelizing heads,
     then compare state and output with the original two passes.
     [CPUQ8K hybrid decode](nvidia-models.md#cpuq8k-hybrid-decode).

230. After a kernel change, revisit the caller's minimum batch
     size. A model can keep bypassing a fast kernel because an
     old cutoff selected serial decode. Sweep every input length
     below the old cutoff in each build mode and compare against
     serial execution with unused vocabulary projections removed.
     Test short chunks after a full prefix, then compare complete
     continuations. [Mini CPU batches](nvidia-models.md#short-mini-cpu-batches).

231. When a recurrent decoder projects one token at a time,
     first measure ordinary matrix batching as a speed ceiling.
     Compare it with single-token execution and multi-token
     verification. If the arithmetic changes, preserve the
     original feature order, partial sums and rounding boundaries
     while sharing decoded weights. Compare cache contents and
     score bits before checking greedy continuations.
     [Qwen3.5 CPU projections](perf-notes-omlx.md#qwen35-cpu-projections).

232. Hold the number of output cells and the reduction order fixed
     while changing the shape of the register tile. Count the vectors
     loaded per feature band. Check odd input and output tails together
     with worker boundaries, and remeasure the smallest useful batch.
     [Two-by-two ARM64 tile](perf-notes-omlx.md#two-by-two-arm64-tile).

233. Count completed batched operations by shape and build tag.
     A grouped projection can succeed but still be discarded when
     a later activation lacks a batch implementation. Time the
     entire attempt including the single-row retry. Compare every
     activation and final output bit with individual calls before
     counting avoided retries.
     [CPUQ8K SIMD batching](perf-notes-omlx.md#cpuq8k-simd-batching).
234. Trace a mixed-quantization model by the format of each matrix.
     The output head can select a backend that cannot batch the
     other layers. Compare the number of weight decodes per tile
     with the number of independent input rows. When sharing
     unpacked values, preserve the original reduction tree and
     test both sides of each tile boundary. Measure peak memory
     again after reusing the widened input buffer.
     [IQ4_XS strict prompt batches](perf-notes-omlx.md#iq4_xs-strict-prompt-batches).
235. Sweep both sides of any latency jump in a comparison runtime.
     Disable just the suspected backend and repeat with identical
     token IDs. Retain the faster control and record both results.
     For a kernel that rereads activations, calculate the live
     bytes per worker and test both matrix orientations. Measure
     dynamic scheduling separately from cache reuse.
     [IQ4_XS channel tiles](perf-notes-omlx.md#iq4_xs-channel-tiles).
236. Check both operand types in the comparison runtime. A shared
     model file can hide different activation precision. Keep a
     precision change opt-in and test it against an independent
     scalar implementation. Then feed identical known tokens to
     both versions and compare full distributions and held-out
     token losses. Report these separately from latency.
     [IQ4_XS with Q8_K inputs](perf-notes-omlx.md#optional-q8_k-activations-for-iq4_xs).
237. Count the rows that actually feed a sampler. Trace the last
     state update in each decoder and skip later operations for
     unobserved prompt rows. Check the last generated token too.
     Compare complete score vectors at every sampling point with
     public single-token decoding, including the first continuation.
     [Quantized generation across 14 models](perf-notes-quant-generation.md).
238. When synchronization dominates a profile, separate batching
     from kernel changes. First amortize dispatch with the existing
     single-row dot product. Then share weight loads and compare
     against both baselines. For a recurrent model check every
     state element after a tile shorter than the convolution
     window, a full tile and a single continuation token.
     [Mamba prefill on ARM64](perf-notes-quant-generation.md#bounded-mamba-prefill-on-arm64).
239. Attribute temporary storage to a request with an allocation
     profile. Identify which values cross the layer boundary
     before resetting any buffers. Measure a reuse-only variant
     separately from arithmetic changes and include a one-row
     control that bypasses reuse. Compare all recurrent state
     bits with a scalar reference after vectorizing the scan.
     [Mamba layer storage](perf-notes-quant-generation.md#reusing-mamba-layer-storage).
240. Separate the projection batch size from the attention query
     count. If matrix attention changes score bits, try batching
     the surrounding projections and processing queries independently.
     Derive each visible key range from the cached prefix and
     tile length. Verify cached values as well as logits across
     full tiles, uneven tails and the first generated token.
     [Per-query attention](perf-notes-quant-generation.md#batched-projections-with-per-query-attention).
241. Check which allocator the cache inherits on its first append.
     A view can outlive the workspace that produced its source.
     Overwrite all temporary storage and verify every cached row.
     Compare the lifetime change alone with the version that
     also removes conversions, and report allocation traffic and
     request latency separately.
     [Prompt workspace and rotary angles](perf-notes-quant-generation.md#prompt-workspace-and-rotary-angle-reuse).
242. Inspect existing matrix kernels for formats excluded by the
     dispatcher. Change only the format gate in the first experiment.
     Compare integer activation rounding, reordered floating-point
     accumulation and the original reduction order separately.
     Check all-position scores and long prompts, then repeat against
     the fastest external configuration for each input length.
     [Q8_0 FP32 AMX panels](perf-notes-quant-generation.md#q8_0-prefill-with-fp32-amx-panels).
243. Sweep all remainders between adjacent dispatch thresholds.
     Compare routing alone against a specialized tail and count
     weight decodes per remaining row. Put nonfinite sentinels
     just beyond the logical input, then move one into the last
     valid row to test both acceptance and rejection.
     [Short Q8_0 prompts](perf-notes-quant-generation.md#short-q8_0-prompts-on-arm64).
244. Count independent projections that consume one activation
     before a barrier. Schedule their combined output width
     while retaining the original per-matrix dot product. Test
     widths that force a worker to cross matrix boundaries. Verify
     separate and caller-owned results, then time both a single
     output and a longer reply.
     [Grouped Q8_0 dispatch](perf-notes-quant-generation.md#sharing-q8_0-projection-dispatches).
245. Profile what a cache hit still copies. Separate a checkpoint
     that can be restored from one already installed on the device.
     Count submitted commands and measure the caller-visible result.
     Rewind with a state-only checkpoint to the same position and
     check that a different score row cannot leak through. Verify a
     continuation after both a live hit and a cold restart.
     [Live Qwen3.5 score hits](perf-notes-omlx.md#live-qwen35-score-hits).
246. When two kernels require different row multiples, vary each
     remainder separately. Compare 512, 513, 543 and 544 rows to
     distinguish a 32-row feed-forward boundary from a 64-row
     projection boundary. Time each change alone and together.
     Verify that the native compiler rebuilt the intended source.
     At 544 rows, the feed-forward change alone must reproduce the
     parent logits exactly. Reject a build that fails this control.
     Test a non-square layer so that a second projection cannot
     reuse padding at the wrong stride. Compare the live rows
     with a complete tile and guard the residual beyond them.
     [Uneven cold prompts](perf-notes-omlx.md#uneven-cold-prompts-on-m2-pro).
247. Separate the stride of a packed activation from the number
     of tiles a group consumes. Hold the stride fixed and vary the
     live tiles per group. Count packs, compare every output bit
     against independent eight-row projections and check a guard
     row. Repeat just before and after the slice count changes.
     One correct first slice can conceal a wrong stride in later
     slices. [Shared K-quant packs](perf-notes-omlx.md#shared-k-quant-packs).

248. Compare engines at the same inference boundary. Supply identical
     token IDs from a deterministic integer sequence and the same GGUF.
     Request the final vocabulary row only. Synchronize and copy it to
     host memory before stopping the timer. Verify GPU offload and clear
     the sequence before every call. Reverse the order of the engines.
     Measure candidate drift against both the parent and an external
     engine so existing differences are visible.
     [Matched Metal prompts](perf-notes-omlx.md#matched-metal-prompts).

249. Check precision and weight formats per projection. A model
     labeled Q4_K_M can spend much of its time in Q5_0. Compare
     lengths on either side of the precision switch. Count how
     often each group decodes a weight, then test reuse within
     the original reduction and with matrix instructions. Verify
     the actual context capacity in each engine's logs. When the
     leading token changes, check both scores against independent
     references and repeat the comparison on fixed continuations.
     [Gemma 3 FP32 projections](perf-notes-quant-prefill.md#gemma-3-fp32-projections).

250. Separate arithmetic changes from thread layout. First profile
     a decoder with the production precision settings and check which
     matrix products the profiler omits. Compare alternate reductions
     with an unchanged dot product scheduled across neighboring rows.
     Require bitwise parity for layout-only changes. Test the same
     sequence alone and in a mixed-length batch with both contiguous
     and paged caches. A matching top token can hide a cache mismatch.
     [Gemma projection grids](perf-notes-quant-prefill.md#gemma-projection-grids).

251. When two engines disagree, replay identical IDs with different
     chunk boundaries inside each engine. Keep position IDs fixed and
     request the same final row. Vary attention and cache precision
     independently. Recompute the disputed prefixes with scalar
     float64 arithmetic on decoded weights. Record which code and data
     this reference shares with the optimized path. Compare the full
     distribution as well as the top two logits.
     [Gemma prompt splits](perf-notes-quant-prefill.md#gemma-prompt-splits).

252. Cross tile parity with the number of output groups before
     widening a shared pack. Measure narrow key/value projections
     and feed-forward down projections separately. Count activation
     packs and test all live rows against independent tiles. Rotate
     resident matrices to expose weight traffic, then verify the
     gain in a complete decoder with repeated score comparisons.
     [Two-slice projections](perf-notes-quant-prefill.md#two-slice-projections).

For an existing same-binary sampler comparison and the targeted correctness
checks on macOS, run the following from the repository root.

```sh
go test ./nlp -run '^TestDRY' -bench '^BenchmarkDRYLongHistory' -benchtime=3x -count=3
go test ./nlp -run '^TestQuantGemma4PrefillAcrossWindow$' -count=1
go test ./nlp/gpu -run '^TestSingleMetalEagerPromptContinuation$' -count=1 -v
```

For the project's measurement contracts and further examples, see the
[benchmarking guide](benchmarking.md) and
[performance specification](../performance/.spectackle/spec.md#inference-work-amplification-001).
