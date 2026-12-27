# Metal MoE decode on the M2 Pro (#2323)

The latest comparison with llama.cpp is in the
[grouped expert notes](perf-notes-grouped-experts.md#where-moe-serving-stands-december-24-2026).
Times active bytes per token, decoding after 512 prompt tokens reads 133 GB/s on
Qwen3.6-35B-A3B and 112 GB/s on DeepSeek-V2-Lite. That is 78% and 66% of the
170 GB/s that dense decode reaches, up from 75% and 56% when #2323 was opened.
[Bypassing the router](#fixed-routing-experiment) saves at most 7%, so most of
the rest lies in many small matrices, above all Q8_0 ones on Qwen3.6.

## Comparison

Tested on the 19-core M2 Pro with 32 GiB of unified memory, Go 1.27.5
and the ARM64 [llama.cpp b13435](https://github.com/ggml-org/llama.cpp/releases/tag/b13435)
release at `0c93da0d7`. The two GGUFs are DeepSeek-V2-Lite-Chat
Q4_K_M and Qwen3.6-35B-A3B UD-Q4_K_M. The parent is `a43de7710`.

### Correctness control

With a 96-token warmup, the parent failed to return a token on 16
of 19 successive DeepSeek prompts between 578 and 1600 tokens.
Take prefixes of the 6144-token report in this order and request
eight tokens each. The lengths were 600, 601, 602, 608, 609, 610,
585, 578, 590, 616, 632, 640, 641, 777, 1024, 1025, 1600, 599 and
600. An unprofiled 600-token request failed repeatedly. Reading the final
layer buffers after each command showed finite outputs for the first
512 rows and NaNs after the remaining 87 prefill rows. The scheduler
reserved the last input token for sampling. Adding per-layer tracing
changed the outcome.

Aligning the private attention window to 16 keys for the MPS path
cleared all 19 requests. Padding the query and key counts equally
preserves the causal boundary. Only real rows enter the persistent
cache. The synthetic-ID scheduler test covers this reuse pattern but
also passed on the parent. Use the HTTP sequence above to reproduce
the original failure. For the scheduler check set `GOAI_BENCH_DEEPSEEK_GGUF`
to the checkpoint and run
`go test ./nlp/gpu -run TestDeepSeekLatentWindowReuse -count=1`.

The timing control includes just that window correction so both
builds complete the same workload.

### Single-request decode

Use the [library report corpus](perf-notes-mla.md#streaming-replay)
and the peer tokenizer. Take exactly 600 and 6144 IDs including the
closing request. Warm each process with 96 IDs and eight output
tokens. Request 128 greedy tokens over streaming completions, ignore
EOS, disable prompt reuse and speculation, and use one slot with
8192 context tokens and full Metal offload. Disable GoAI calibration.
Divide 127 by seconds from the first to last streamed text. For each
model run llama.cpp, control, revised, then reverse the order. Rates
are median tokens/s with the observed range over two runs. The last
columns compare the complete output with the revised build.

| Model | Input | Control | Revised | llama.cpp | Control match | Peer match |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| DeepSeek | 600 | 61.89 (61.89–61.89) | 67.47 (67.44–67.51) | 69.90 (69.88–69.92) | yes | no |
| DeepSeek | 6144 | 49.51 (49.49–49.53) | 52.57 (52.34–52.79) | 44.28 (44.17–44.39) | yes | yes |
| Qwen | 600 | 49.22 (47.75–50.69) | 49.49 (49.24–49.75) | 42.41 (42.40–42.41) | yes | no |
| Qwen | 6144 | 41.70 (41.07–42.32) | 41.41 (41.24–41.58) | 39.98 (39.95–40.01) | yes | no |

DeepSeek improved by 9.0% at 600 tokens and 6.2% at 6144. Qwen's
ranges overlap. The peer differences were also present in the
control, so these workloads can select different experts across
engines. A final DeepSeek run after extracting the padding helper
completed all 19 requests and reached 67.56 and 52.19 tokens/s at
the two lengths. Both completions matched the control.

### Fixed histories

The decoder replay used the first 600 and all 6144 IDs from the
longer input, followed by 16 fixed tokens at each length. SHA-256
digests matched the parent for all 68 finite float32 logit vectors
across the two models. In a separate paged replay with two and four
DeepSeek slots, take 127 IDs per slot at offsets 0, 31, 62 and 93
in the 2048-token report. Feed the following 32 fixed tokens for
each slot. All 192 full logit vectors matched the parent.

A trial using narrow matrix-vector reductions for the 64-output
router was faster in isolation but changed batched logits. The chosen
eight-column matrix tile retains the original four-way reduction.
Both latent decode loops unroll four consecutive FMAs in order.
The router preloads two scores per lane for 64 experts without
selection bias. For at most eight selections, lanes rank their own
expert IDs in parallel before writing the reduction order.

## Routing and bandwidth

The first ordinary run at the longer history recorded 565 DeepSeek
and 862 Qwen encoder events without MPS or overflow omissions. Each
MoE block issued one router matrix product, one route, one paired
gate/up, one down and one combine dispatch. DeepSeek executed exactly
26 × 6 × 3 = 468 requested expert projections. Qwen executed exactly
40 × 8 × 3 = 960. The indexed decode grids have no padded expert
rows. Shared experts are separate. No routing results return to
the CPU. A separate instrumented build counted 323 DeepSeek and 621
Qwen calls to `recorder_memory_barrier` at both history lengths.
These are synchronization requests. The serial profiling recorder
orders encoders and only a concurrent encoder issues an explicit
buffer barrier.

For one fixed-history step after the 6144-token boundary and 36
decode calls, divide encoded weight bytes by elapsed time. The
reference is the owner's 170 GB/s dense rate. The final column
subtracts the time to read those bytes at that rate from measured
time. These are screening estimates. Encoder intervals can overlap
and cache reuse affects physical traffic. Do not sum the savings.

| Model | Label | Dispatches | MB | ms | GB/s | Gap in ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek | `matvec.f32.narrow` | 26 | 13.63 | 0.491 | 27.8 | 0.411 |
| DeepSeek | `moe.down` | 26 | 387.12 | 2.584 | 149.8 | 0.307 |
| DeepSeek | `mla.latent.project.split` | 27 | 113.25 | 0.800 | 141.6 | 0.134 |
| DeepSeek | `mla.latent.prepare` | 27 | 113.25 | 0.755 | 150.0 | 0.089 |
| DeepSeek | `moe.gate_up` | 26 | 506.07 | 3.015 | 167.9 | 0.038 |
| Qwen | `qmatmul.q8_0` | 250 | 1492.91 | 16.771 | 89.0 | 7.989 |
| Qwen | `matvec.f32.narrow` | 40 | 83.89 | 0.974 | 86.1 | 0.480 |
| Qwen | `moe.gate_up` | 40 | 377.49 | 2.688 | 140.4 | 0.467 |
| Qwen | `moe.down` | 40 | 234.03 | 1.775 | 131.9 | 0.398 |

In isolation, the 30 Qwen Q8 attention QKV matrices reached about
185 GB/s, while the 40 shared-expert down matrices reached about
76 GB/s. The aggregate label covers different shapes. A shorter
reduction for the down matrices increased the isolated rate but
changed their outputs and was excluded.

### Fixed-routing experiment

A temporary build skipped the router matrix product on single-row
steps and selected the first six or eight experts with equal weights.
Prefill retained normal routing. The modified build was only used
for timing. The input IDs stayed fixed across both builds, but expert
locality and hidden values changed. The experiment estimates the
effect of bypassing routing with that particular expert set.

Advance in chunks of at most 512 tokens to each boundary. Feed 36
fixed IDs and time the last 32 synchronous steps. For the second
boundary, retain the previous steps and the profiling token and fill
the rest from the longer report. Run ordinary, fixed, fixed, ordinary.
The table reports the median and range of the two process medians
in ms per token.

| Model | Input | Ordinary | Fixed | Time saved |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek | 600 | 14.51 (14.36–14.66) | 14.21 (14.06–14.35) | 2.1% |
| DeepSeek | 6144 | 18.55 (18.54–18.56) | 17.71 (17.38–18.05) | 4.5% |
| Qwen | 600 | 20.38 (20.24–20.52) | 18.95 (18.78–19.12) | 7.0% |
| Qwen | 6144 | 22.16 (22.11–22.20) | 20.98 (20.94–21.02) | 5.3% |

### Four-slot serving

One additional pass per build used the
[batched DeepSeek protocol](perf-notes-mla.md#paired-serving-comparison)
with the same 128 input and 64 output tokens per client. Aggregate
output rates include prefill and queueing. All 15 completions
matched the control. Each cell represents one run.

| Clients | Control tokens/s | Revised tokens/s |
| ---: | ---: | ---: |
| 1 | 50.85 | 54.32 |
| 2 | 65.90 | 68.95 |
| 4 | 91.14 | 92.81 |
| 8 | 89.93 | 93.48 |

## Latent normalization and value reads (#2323)

DeepSeek-V2-Lite stores 512 latent features followed by 64 rotary
features in each compressed row. Metal now normalizes the first 512
features directly at the 576-element input stride. The output remains
compact. This removes one copy per layer and leaves the rotary band
untouched. Other recorders can still normalize a compact copy.

The attention value loop resolves one address per 32-token page for
paged caches. A contiguous cache reads the entire chunk at once.
Unrolling four successive keys keeps the original accumulation order.
The narrow float32 projection also unrolls eight successive reads.
A separate experiment with concurrent encoding did not consistently
improve on direct normalization and was discarded.

### Fixed histories and dispatches

Use the single-request fixed histories above on the M2 Pro with
Go 1.27.5. After each prompt and 16 fixed continuation tokens, profile
the next token. Each revised profile recorded 538 events, down from
565 on `19f95d1aa`, with no MPS or overflow omissions. The table
reports summed GPU label durations in ms for one step. The middle
column isolates the normalization change.

| Prompt | Label | Parent | Direct normalization | Combined |
| ---: | --- | ---: | ---: | ---: |
| 600 | `copy2d` | 0.109 | 0 | 0 |
| 600 | `matvec.f32.narrow` | 0.497 | 0.501 | 0.299 |
| 600 | `mha.rect.split` | 0.675 | 0.675 | 0.528 |
| 6144 | `copy2d` | 0.126 | 0 | 0 |
| 6144 | `matvec.f32.narrow` | 0.489 | 0.482 | 0.276 |
| 6144 | `mha.rect.split` | 2.993 | 2.955 | 1.709 |

All 34 single-sequence and 192 two- and four-slot DeepSeek logit
vectors matched the parent bit for bit. The same check passed for
34 single-sequence Qwen3.6 vectors. `TestLatentRMSNormRows`
compares the two implementations with a padded input, a guard value
after the output, odd widths and the 4096-wide specialization.

### Server replay

Repeat the [single-request protocol](#single-request-decode) with the
same llama.cpp b13435 release and 128 generated tokens. Rates are
median decode tokens/s with the two-run range. The last columns
compare complete text against the revised server.

| Prompt | Parent | Combined | llama.cpp | Parent match | Peer match |
| ---: | ---: | ---: | ---: | --- | --- |
| 600 | 67.55 (67.20–67.90) | 69.21 (69.17–69.25) | 70.86 (69.99–71.73) | yes | no |
| 6144 | 52.85 (52.80–52.90) | 58.21 (58.07–58.35) | 44.42 (44.33–44.50) | yes | yes |

The combined change improved median decode throughput by 2.5% at
600 input tokens and 10.1% at 6144. The short-prompt text difference
with llama.cpp also occurred on the parent. In a separate paired
sweep, direct normalization alone moved the median from 67.70 to
68.45 tokens/s at 600 and from 52.73 to 54.31 at 6144. Each comparison
has only two runs per build.

One [four-slot serving](#four-slot-serving) pass per build returned
the same text on all 15 requests. At one, two, four and eight clients
the parent reached 53.49, 68.76, 92.69 and 93.70 aggregate tokens/s.
The revised build reached 54.63, 69.01, 92.99 and 93.48 respectively.
The differences above one client were below 0.4% in either direction.
