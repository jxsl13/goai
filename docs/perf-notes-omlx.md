# Native oMLX prefill on M2 Pro

On 21 December 2026, compare Qwen3.5-9B text completions on a 19-core
M2 Pro with 32 GiB of unified memory, macOS 27.0.1 and Go 1.27.5.
GoAI `7372dc592` and llama.cpp b13435 loaded the same Q4_K_M GGUF
(SHA-256 `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
oMLX 0.8.7 loaded the corresponding MLX 4-bit checkpoint in its native
`VLMBatchedEngine` with text-only inputs. Its official macOS 26–27 bundle
uses MLX 0.32.5 and mlx-lm at `0d4d3d04f8ab`. The two formats have
different weight quantization. Treat the results as serving measurements
for these checkpoints. [oMLX release](https://github.com/jundot/omlx/releases/tag/v0.8.7)
· [MLX weights](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit/tree/8b2b98c00a6b4d291155e4890773ca8f769aee53)

## Cold prompts

Warm each fresh server with seven input tokens and 32 greedy output
tokens. GoAI and llama.cpp used speculation off. The native oMLX
checkpoint shipped no MTP weights, and its model settings recorded MTP
as disabled. For each timed request, compare the ID sequence from the GGUF
tokenizer with oMLX's `/tokenize` response for the same text. Submit IDs
to the GGUF engines and text to oMLX. Disable prompt reuse and require
an explicit zero cache-hit count. Each client requests 32 output tokens.

Use one server at a time in oMLX, GoAI, llama.cpp, llama.cpp, GoAI, oMLX
order at each concurrency. Each server runs both prompt lengths. Release
the clients together. The table averages the two run values. First text
and decode rate use the median across clients within each run. Decode
rate divides the 31 tokens after the first by the interval between
the first and last text events. Batch elapsed covers the start barrier
through the final response. Two processes per engine show the direction
and size of the gaps on this workload.

| Engine | Clients | Input tokens | First text (s) | Decode (tokens/s per client) | Batch elapsed (s) | Text matches on repeat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GoAI | 1 | 508 | 1.87 | 31.5 | 2.85 | 1/1 |
| llama.cpp | 1 | 508 | 1.73 | 29.1 | 2.79 | 1/1 |
| oMLX | 1 | 508 | 2.04 | 36.4 | 2.90 | 1/1 |
| GoAI | 1 | 2,492 | 7.53 | 31.1 | 8.53 | 1/1 |
| llama.cpp | 1 | 2,492 | 8.16 | 28.9 | 9.23 | 1/1 |
| oMLX | 1 | 2,492 | 10.33 | 35.9 | 11.19 | 1/1 |
| GoAI | 4 | 508 | 6.31 | 19.5 | 8.20 | 3/4 |
| llama.cpp | 4 | 508 | 6.63 | 15.5 | 8.62 | 4/4 |
| oMLX | 4 | 508 | 6.40 | 15.2 | 11.04 | 3/4 |
| GoAI | 4 | 2,492 | 29.87 | 21.1 | 31.34 | 3/4 |
| llama.cpp | 4 | 2,492 | 32.39 | 11.3 | 35.45 | 4/4 |
| oMLX | 4 | 2,492 | 27.30 | 16.5 | 43.16 | 4/4 |

At 2,492 input tokens, GoAI delivered first text fastest at one client,
while oMLX generated subsequent tokens fastest. At four clients oMLX
delivered the median first text 2.57 s earlier than GoAI, while GoAI
finished the batch 11.82 s earlier. At 508 tokens with one client,
GoAI's two first-text times were 2.14 and 1.59 s, compared with
1.73 and 1.73 s for llama.cpp. The short-prompt ranking changed
between repetitions. The warmup exercises a shorter prompt than either
measured case.

The original five-percent GPU idle check timed out after warmup. The
published runner sampled the utilization counter at one-second intervals
for three seconds before each batch and retained those readings. Across
the 60 measured responses, input hashes, token counts and cold-cache
checks all matched. GoAI and llama.cpp produced the same complete text
on 8/20 paired requests, and GoAI and oMLX matched on 0/20.
Use fixed-history logits to investigate output differences before
attributing them to a kernel.

## Decode speed per byte read

On 24 December 2026, compare decode rates by the weight bytes each checkpoint
reads per token. The oMLX rows are oMLX's own community results for a 19-core
M2 Pro with 32 GB (oMLX 0.8.7 and 0.8.9, one request and a batching sweep,
[omlx.ai/benchmarks](https://omlx.ai/benchmarks)), not new measurements here.
GoAI ran `gollama --speculative off` with an idle GPU, a 1k-token prompt and
128 greedy tokens. Bytes per token count every tensor except the embedding
table, from which a step reads one row. For Qwen3.6-35B-A3B they count 8 of
256 experts.

| Model | Engine and checkpoint | Decode, 1 request | GB per token | Read rate |
| --- | --- | ---: | ---: | ---: |
| Qwen3.5-9B | GoAI, Q4_K_M | 31.4 tok/s | 5.10 | 160 GB/s |
| Qwen3.5-9B | oMLX, MLX 4-bit | 36.2–37.1 tok/s | 4.47 | 163 GB/s |
| Qwen3.6-35B-A3B | GoAI, UD-Q4_K_M | 50.4 tok/s | 2.63 | 132 GB/s |
| Qwen3.6-35B-A3B | oMLX, MLX 4-bit | 65.5–67.8 tok/s | about 1.66 | about 112 GB/s |

- Both engines read Qwen3.5-9B at the same rate. oMLX decodes faster because
  its checkpoint is smaller: Q4_K_M keeps the 0.83 GB output matrix and some
  projections in Q6_K, while MLX stores all of them at 4.5 bits.
- UD-Q4_K_M keeps 1.49 GB of Qwen3.6's non-expert weights in Q8_0.
- The Qwen3.6 MLX figure assumes 4.5 bits for every tensor, because the
  checkpoint was not available here.
- GoAI's Qwen3.6 rate comes from an earlier interleaved run at 649 tokens of
  context.
- With four requests, GoAI sums 82.7–85.6 tok/s on Qwen3.5-9B and oMLX
  reports 84.0 tok/s, even though GoAI reads 14% more bytes.
- GoAI prefilled Qwen3.5-9B at 335–341 tokens/s (1k) and 334–335 tokens/s
  (4k). oMLX reports 248.5–255.4 and 244.3–246.8.

oMLX's single-request lead comes from the checkpoints, not from its
kernels. Closing it means serving smaller checkpoints, such as Q4_K_S,
IQ4_XS or Q4_0 GGUFs, or a native Go reader for MLX 4-bit weights.

## Test an oMLX kernel choice inside GoAI

oMLX's Qwen prefill patch selects a gated delta recurrence for unmasked,
scalar-gated sequences of at least 64 tokens with 128-wide key and value
heads. Its pipelined kernel uses eight lanes per value row and stages
inputs in twelve-token blocks. GoAI's original FP32 kernel assigns four
lanes to each row. [oMLX dispatch](https://github.com/jundot/omlx/blob/v0.8.7/omlx/patches/qwen35_gdn_chunked.py)
· [oMLX kernel](https://github.com/jundot/omlx/blob/v0.8.7/omlx/custom_kernels/attention/gated_delta.py)

Test lane count and threadgroup staging in GoAI while keeping the sequence
of state updates fixed. Screen 64, 127, 512, 1,024 and 2,492 input tokens
at 16 key heads and 32 value heads. Compare both the output and final
recurrent state with a matched run from the same initial state. These
GoAI trials isolate lane count and staging; they cover only part of the
oMLX kernel design.

Replay the trained model with 512-row physical chunks. For each prompt
and variant, discard the first measurement and reverse the order for
the second measured sequence. At 2,492 input tokens the original
decoder took 7.411 s, four lanes with eight-token staging took 7.440 s,
and eight lanes with twelve-token staging took 7.432 s. The four-lane
variant reproduced all ten final-prompt and continuation vocabulary
vectors byte for byte. The eight-lane variant matched all ten top
tokens, with maximum total variation 0.000652. Retain the existing
GoAI recurrence. A profile confirmed the trial dispatch but exhausted
its event capacity, so elapsed decoder times come from unprofiled runs.

## Matrix-form gated delta on M2 Pro

A 512-row Qwen3.6-35B-A3B UD-Q4_K_M prefill spent 40.64 ms in the
30 `gated_delta128` dispatches of an 819.56 ms GPU command. Removing
the recurrence entirely could save 4.96% of command latency, or at most
1.052× throughput at that boundary. The 64-row share was 5.41 of
275.27 ms. Count only the state update that the proposed kernel replaces.
The profile at `87c7067ac` retained every event.

The MLX eight-row implementation solves the triangular recurrence in
8×8 simdgroup matrices. Specialize its FP32 input to GoAI's 16 key heads,
32 value heads and width 128. Map value head `h` to key head `h % 16`.
The alternative product formulation multiplies each interval's decays
directly, including exact zeros. Run all arms from identical nonzero
initial state. Compare every output and state element before timing.
[MLX kernel](https://github.com/ml-explore/mlx/blob/692952e76be54bbc7dd90d129b62d1fcbc37eb41/mlx/backend/metal/kernels/gated_delta_update.h)
· [Lattice C32 study](https://github.com/ohdearquant/lattice/blob/e750940e3b/docs/adr/ADR-081-prefill-gemm-optimization-priority.md)

| Input rows | Sequential | Eight-row matrix | Eight-row direct products |
|---:|---:|---:|---:|
| 64 | 0.202 ms | 0.231 ms | 0.236 ms |
| 127 | 0.323 ms | 0.383 ms | 0.401 ms |
| 512 | 1.134 ms | 1.397 ms | 1.486 ms |
| 2,492 | 7.211 ms | 7.769 ms | 8.250 ms |

These are median device times on the 19-core M2 Pro. Alternate forward
and reverse order for eight rounds and encode four independent calls
per sample. Stream 32,768 rows through 64 successive state handoffs.
With near-unit decay, the largest final state deviations from sequential
were 2.62e-6 for the matrix and 1.67e-6 for direct products. With forced
zero decays they were 3.80e-7 and zero. Synthetic state agreement and
model-level logit agreement measure different effects.

For a separate 32-row test, hold the incoming state fixed across four
8-row blocks. Solve the block lower-triangular system by forward
substitution and update the state once per record. The prototype
recomputes cross-block Gram tiles per value tile. Its aligned 512-row
median was 4.016 ms against 1.134 ms for sequential. At 2,492 rows
it took 19.014 ms against 6.688 ms. These measurements apply to this
implementation. Lattice compared its own tiled C32 solver with a scalar
C32 solver on a different model and GPU.

At 65, 68 and 73 rows, handing the last one, four or nine rows to the
sequential kernel took 0.533, 0.541 and 0.547 ms. Masking the last
record took 0.564, 0.569 and 0.614 ms. Running sequential throughout
took 0.151, 0.154 and 0.172 ms in the same trials. The 32-row solver's
largest final state deviation under near-unit decay at 32,768 rows was
6.50e-6.

### Trained Qwen3.5-9B prefill

On Qwen3.5-9B Q4_K_M at GoAI `dd02a2e8a`, a 512-row command spent
27.70 of 1,502.38 ms in the sequential recurrence (1.84%). The profile
captured 24 updates per physical chunk and 120 for the 2,492-row prompt.
The 512-row share differs from the 4.96% measured on the routed 35B model.

Time one public `StepNLastInto` call through return in a fresh decoder.
Use a 64-row warm-up, a 512-row physical chunk and the same recorded BPE
IDs for all three variants. Reverse the order every other round. Release
the GPU and repeat a sample if another inference process starts. Times
are medians over four rounds. The final column gives median paired
changes in latency for the eight- and 32-row solvers.

| Prompt rows | Sequential | Eight-row matrix | 32-row matrix | Paired latency change |
|---:|---:|---:|---:|---:|
| 64 | 0.181 s | 0.200 s | 0.191 s | +10.5% / +5.4% |
| 512 | 1.536 s | 1.652 s | 1.602 s | +7.6% / +4.3% |
| 2,492 | 7.419 s | 8.011 s | 7.748 s | +8.0% / +4.4% |

For 32,768 tokens, tokenize repository text with the model's BPE. Carry
state across 512-row chunks. To allow interrupted runs, save the consumed
F16 keys and values, FP32 recurrent state, active convolution windows and
position. In a separate control, restoring at 512 reproduced the
uninterrupted 1,024-row state and all five vocabulary vectors exactly.
Exclude the long run from the timing comparison because it includes
checkpoint I/O.

Compare the final vocabulary and four fixed continuation rows (token IDs
1, 3, 5 and 7) with sequential. The state comparison includes every
recurrent layer and its convolution history.

| Solver at 32k | Greedy matches | Minimum logit cosine | Maximum softmax TV | State max abs. difference | State relative L2 |
|---|---:|---:|---:|---:|---:|
| Eight rows | 5/5 | 0.99999952 | 0.000858845 | 0.03125 | 0.000811176 |
| 32 rows | 5/5 | 0.99999938 | 0.000766058 | 0.03125 | 0.000825708 |

Both candidates met the vocabulary comparator's cosine and total
variation gates on these five rows. The recurrent state changed with
the rounding order. Keep the sequential kernel on M2 Pro because it
won the paired whole-prefill comparison at every prompt length.

## Reproduce

Use the native MLX checkpoint directory as `MLX_MODEL` and the matching
GGUF as `GGUF`. Place `llama-tokenize` beside the matching llama.cpp
server binary. Supply a new directory for the results and oMLX state.
The runner records versions, model hashes, token ID hashes, cache usage,
stream timestamps, output digests and the ambient GPU samples.

```sh
python3 internal/benchcompare/omlx_prefill.py \
  --goai ./gollama --llama "$LLAMA_SERVER" --omlx "$OMLX_CLI" \
  --gguf "$GGUF" --mlx-model "$MLX_MODEL" --dir omlx-m2-results
```

For multi-turn chat and shared-prefix workloads, use the oMLX entry in the
[serving manifest](../internal/benchcompare/serve_engines.example.json).

## Reusing a shared document in the direct Go decoder

A checkpoint for a hybrid Qwen model contains the recurrent matrices and
active convolution windows at a particular token. The matching portion of
the attention KV cache must still be live. The terminal checkpoint also
stores the logits needed for an exact repeat. oMLX can write snapshots
of non-sliceable layers at block boundaries. GoAI's direct decoder lets
the caller bound resident snapshots with `WithQwen35PrefixCache(slots)`.
[oMLX boundary snapshot store](https://github.com/jundot/omlx/blob/v0.8.7/omlx/cache/boundary_snapshot_store.py)

On `1ec62b64d`, two slots kept the last two physical boundaries of the
most recent prompt. For five library documents sharing their first 3,130
tokens, both boundaries lay after the first differing token. Subsequent
documents repeated the whole prefill. The direct decoder can retain the
last shared boundary compatible with the cold chunk schedule in one of
the configured slots. The completed prompt continues to occupy a slot.

Use Qwen3.5-9B Q4_K_M on a 19-core M2 Pro, Go 1.27.5, 1,024-token
chunks, two checkpoint slots and four greedy output tokens. After a
five-token warmup, send A, B, C, D, an exact repeat of D, E, then an
unrelated 782-token prompt. Time `Decoder.Generate` through the fourth
output. Save the prompt-end vocabulary and the three subsequent
vocabularies outside the timer. The first call creates the cache and B
reveals the fork. The medians below use two processes per build in candidate, parent,
parent, candidate order.

| Request | Input tokens | Parent reused | Candidate reused | Parent time | Candidate time |
|---|---:|---:|---:|---:|---:|
| A, first document | 4,419 | 0 | 0 | 12.53 s | 12.57 s |
| B, first fork | 4,355 | 0 | 0 | 12.32 s | 12.32 s |
| C | 4,355 | 0 | 3,072 | 12.31 s | 3.93 s |
| D | 4,227 | 0 | 3,072 | 11.94 s | 3.54 s |
| Repeat D | 4,227 | 4,227 | 4,227 | 0.13 s | 0.13 s |
| E | 4,291 | 0 | 3,072 | 12.13 s | 3.74 s |

All seven calls together took 64.19 s on the parent and 39.07 s on the
candidate. The unrelated request took 2.84 s on both. All 32 full
vocabulary vectors per process, including warmup, matched cold replay
byte for byte. Across the four timed processes, the largest end-of-call
Metal allocation reading was 5.54 GiB on both builds. Timing includes
prefill, sampling and decoding.

A deeper shared boundary can be short-lived. Test pairs of documents
that share 2,048 tokens within a pair and 1,536 between pairs, then
continue along one deeper branch. With two slots, immediately replacing
the older checkpoint took 16.06 s across 18 Qwen3.5-2B requests, slower
than the parent's 13.95 s. Keeping the last useful fork through the first
deeper observation took 11.32 s. The next deeper request can move the
checkpoint. This deliberately pays for some extra prefill when the fork
moves and stays there. The exact prompt tip retains its slot in this two-slot fork workload.
The growing-prompt case is measured below.

In separate single-process comparisons on the same three later siblings,
Qwen3.5-2B fell from 3.00–3.10 s to 0.93–1.03 s and Qwen3.6-35B-A3B
fell from 7.11–7.30 s to 2.21–2.40 s. All four vocabularies per request
matched each checkpoint's own cold replay. With Q8 KV on the 2B model,
a mixed trace took 15.05 s on the parent and 14.00 s on the candidate.
Two near-tail forks that previously reused 2,048 tokens reused 1,536
and took 0.63 s each, up from 0.26 s. One extension rose from 0.56 to
0.89 s. The next extension reused 2,560 tokens on both builds. A
second nested run took 13.97 s on the parent and 11.32 s on the candidate.

For a reproducible code-review workload, alternate two suffixes on the
same 3,072-token prefix with zero and two resident checkpoints.

```sh
GOAI_BENCH_QWEN35_GGUF=/path/to/Qwen3.5-9B-Q4_K_M.gguf \
  go test ./nlp/gpu -run '^$' -bench '^BenchmarkQwen35SharedPrefix$' -benchtime=3x -count=1
```

On Qwen3.5-2B this uninstrumented benchmark took 2.806 s/request with
two slots on the parent and 0.921 s/request on the candidate. Disabling
the cache took 2.805 s/request on the candidate. Each figure covers
three timed calls after the two setup requests.

For an independent check, run the five document histories from scratch
on llama.cpp b13435 with F16 K/V. Request the prompt-end vocabulary and
three vocabulary vectors at continuation IDs chosen by GoAI. Across the
2B, 9B and 35B-A3B checkpoints, 59 of 60 vectors passed cosine ≥0.995
and softmax total variation ≤0.10. The one distribution miss on the MoE
had cosine 0.993662 and total variation 0.01136. Greedy IDs matched at
59 of 60 positions, with one different ID on the 9B model. All 60 GoAI
vectors were also checked bit for bit against the cache-disabled run.

### Serial HTTP comparison

Replay the same texts on native oMLX v0.8.7 and the same token IDs on
GoAI and llama.cpp b13435. Verify every native `/tokenize` result
against the GGUF input. Use a single local client, cache enabled, an
8,192-token context for the GGUF servers, and four generated tokens.
oMLX used the native MLX checkpoint, a 4 GB hot-cache limit and a 4 GB
SSD-cache limit in a new directory per process. Run the engines in
oMLX, llama.cpp, GoAI, GoAI, llama.cpp, oMLX order. These figures
measure each server's own scheduler and cache. The direct Go API timings
above measure the change in this PR.

| Request | GoAI cached / first text | oMLX cached / first text | llama.cpp cached / first text |
|---|---:|---:|---:|
| A, first document | 0 / 13.39 s | 0 / 18.81 s | 0 / 14.53 s |
| B, first fork | 3,072 / 4.03 s | 2,048 / 9.75 s | 0 / 14.36 s |
| C | 3,072 / 4.02 s | 3,130 / 5.41 s | 0 / 14.40 s |
| D | 3,072 / 3.66 s | 3,130 / 4.88 s | 0 / 13.90 s |
| Repeat D | 4,226 / 0.04 s | 4,226 / 0.15 s | 4,223 / 0.07 s |
| E | 3,072 / 3.84 s | 3,130 / 5.10 s | 0 / 14.09 s |

Each cell gives the reported cached input tokens and median seconds to
first content across two processes. On B, oMLX's log identified the fork
at token 3,130 after restoring 2,048. Its later siblings reused the
off-grid tail. The direct Go implementation retains a compatible existing
chunk boundary, which also preserves the cold projection widths.
[oMLX scheduler junction selection](https://github.com/jundot/omlx/blob/v0.8.7/omlx/scheduler.py#L2350-L2374)

Each engine repeated its complete output text on all seven measured
requests. GoAI matched six of the seven texts from llama.cpp and six
from oMLX in each process pair. The two GGUF servers loaded identical
weights. The native MLX checkpoint uses its own 4-bit quantization.

Two additional llama.cpp processes allowed 32 checkpoints and set both
minimum checkpoint spacing and batch width to 1,024 or 512. The first
fork B still reported zero cached tokens and took 14.32 and 14.41 s
respectively. In b13435 the server can skip an interior checkpoint when
the batch starts inside a user message and is away from the prompt end.
These traces use raw text completions. [llama.cpp checkpoint admission](https://github.com/ggml-org/llama.cpp/blob/b13435/tools/server/server-context.cpp#L4610-L4637)

## Growing prompts with a bounded recurrent cache

With one checkpoint on `084ea3c86`, the direct Qwen3.5 decoder saved
the terminal recurrent state and logits. An extension often changes
the width of the previous terminal chunk. The tokens still match but
that checkpoint cannot reproduce the cold prefill schedule. In a
ten-request Qwen3.5-2B growth trace, the parent reused zero tokens
and took 26.92 s on a 19-core M2 Pro.

After observing a strict extension, keep the latest boundary reached by
full-width chunks if it is still available or lies ahead of the restored
state. Only the checkpoint selection changes. The model still runs every
cold chunk at its original shape. With one slot, keeping that checkpoint
through the first exact repeat lets an alternating repeat and extension
continue to reuse it. A second repeat saves the tip and subsequent exact
repeats can restore its logits.

oMLX considers block-aligned and terminal snapshots separately when
storing recurrent state. For the direct Go decoder, use the actual cold
chunk schedule to determine which saved positions a longer request can
restore. [oMLX snapshot selection](https://github.com/jundot/omlx/blob/v0.8.7/omlx/scheduler.py#L2068-L2095)

Compare three policies on the same growing token prefixes,
with a 512-row physical width, one slot and four greedy tokens. In the
initial 2B screen, saving the tip after the first repeat took 24.21 s
on a mixed trace of 20 requests, versus 22.23 s on the parent. Allowing
one repeat to keep the checkpoint reduced this to 10.30 s. On monotonic
growth the two candidates took 7.36–7.37 s. A token-only match control
kept all four greedy IDs on each of nine appends but changed vocabulary
bytes on every append. The production policy requires compatible
physical boundaries. On a run of repeats at 5,011 tokens, the first two
repeats replayed 403 tokens each and took 0.40 s against 0.04 s with
the old tip retained. From the third repeat, both took 0.04 s.

Two slots can also miss a long prefix. With a 1,024-row width and a
6,146-token input, the final two boundaries are 6,143 and 6,146.
Extending to 6,148 changes both. A checkpoint at 5,120 remains compatible.
The policy selects it when growth has been observed. The complete 2B
boundary-crossing trace fell from 15.91 to 8.74 s. A separate trace
that switched from growth to same-length near-tip edits rose from
18.37 to 19.18 s. All four vocabularies per request on both traces
matched the corresponding cold runs.

To price making that choice before seeing any growth, start a fresh
decoder with 6,146 tokens. Always retaining the 5,120 boundary cut the
first two-token extension from 3.99 to 0.76 s. On a fresh trace editing
the end of the same-length prompt, it raised the first edit from 0.06 to
0.87 s. The shipped policy uses the observed extension as its signal
and preserves the parent's choice on that first request.

For a second trace, construct ten increasingly long meeting transcripts.
Tokenize each text independently and check that its IDs exactly extend
the previous transcript. Use Qwen3.5-9B Q4_K_M, one checkpoint, the
default 1,024-row width, Go 1.27.5 and four greedy output tokens. After
a five-token warmup, time the public `Generate` call through its final
token. The sampler captures the complete vocabulary at each step. Write
the vectors to disk after the timer. Run candidate, parent, parent,
candidate in four fresh processes. Medians for selected calls follow.

| Input tokens | Parent reused | Candidate reused | Parent time | Candidate time |
|---:|---:|---:|---:|---:|
| 2,782 | 0 | 0 | 8.29 s | 8.32 s |
| 2,917 | 0 | 0 | 8.66 s | 8.67 s |
| 3,084 | 0 | 2,048 | 8.59 s | 3.06 s |
| 3,283 | 0 | 3,072 | 9.27 s | 0.86 s |
| 4,109 | 0 | 3,072 | 11.50 s | 3.13 s |
| 4,523 | 0 | 4,096 | 12.84 s | 1.51 s |
| 4,969 | 0 | 4,096 | 14.56 s | 3.26 s |

The ten calls together took 105.60 s on the parent and 35.53 s on the
candidate. The parent processed all 36,690 input rows across the ten calls. The
candidate processed 11,090. Both used at most one checkpoint. The total
includes the first two requests, before the decoder has a reusable
growth checkpoint. Prefill for the 3,283-token request
fell to 211 new input rows.

On Qwen3.6-35B-A3B the same transcript took 55.79 s on the parent and
18.40 s on the candidate, one process per build. Both the dense 9B and
MoE candidates matched the cache-disabled vocabulary byte for byte
after each prompt and at all three generated continuation positions.
The mixed Q8-KV trace on the 2B model also matched its own cold replay.

A separate tiny-model differential test ran 1,260 growth, repeat, edit,
truncation and restart transitions across six chunk widths and one to
three slots. Every prompt vocabulary and teacher-forced continuation
matched cold execution, and the cache stayed within its slot budget.

To repeat an uninstrumented comparison on source text, the benchmark
below times six public calls per iteration. Each call appends tokens to
the prompt and produces four greedy tokens. With the 2B GGUF and one
checkpoint, the uninstrumented parent took 11.02 s/iteration and the
candidate took 5.45 s/iteration over two timed iterations each.

```sh
GOAI_BENCH_QWEN35_GGUF=/path/to/Qwen3.5-2B-Q4_K_M.gguf \
  go test ./nlp/gpu -run '^$' -bench '^BenchmarkQwen35GrowingPrefix$' -benchtime=2x -count=1
```

### Independent vocabulary checks

Use the same GGUF, prompt IDs and the first three Go-generated
continuation IDs in llama.cpp b13435 with 512-row batches and F16 K/V.
Evaluate five histories per model. The distribution criterion is cosine
at least 0.995 and softmax total variation at most 0.10. All 20 2B rows,
19 of 20 dense 9B rows and 10 of 20 MoE rows passed. Greedy IDs matched
at 59 of 60 positions. All 60 Go vectors were byte-identical between
the revised cache, the parent and cold Go execution.

For the largest discrepancy, use fresh contexts and cross Go and
llama.cpp prefill widths at 256, 512 and 1,024 on the 4,523-token
transcript. After the same three continuation IDs, cold Go at width
1,024 chose ID 15 and the reference chose 18, with total variation
0.930. Go widths 256 and 512 chose 18 and their maximum variation
over the four checked rows was 0.031 and 0.071 respectively. Both
still had cosine misses. All four reference vectors were byte-identical
across its three widths. Repeating the width sweep on a 3,527-token
control preserved the final greedy ID in both engines. This isolates
sensitivity to the cold Go batch width on these inputs. The operator
responsible remains open. [Earlier Qwen MoE width comparisons](perf-notes-grouped-experts.md#qwen36-prompt-chunk-size-and-logit-drift-1928-2320)

### Growing transcripts on the serving APIs

For a separate HTTP comparison, issue eight increasingly long transcripts
with an extra exact repeat at 3,593 tokens. Start each server with a fresh
cache, use one client and request four greedy output tokens. GoAI and
llama.cpp b13435 receive the same GGUF token IDs, with speculation
disabled and an 8,192-token context. GoAI calibration is off. oMLX v0.8.7
uses the native 4-bit MLX checkpoint, a 4 GB hot-cache limit and a 4 GB
SSD-cache limit. Check its tokenizer output against every GGUF input.
Run oMLX, llama.cpp, GoAI, GoAI, llama.cpp, oMLX. Each server manages its
own cache. These measurements describe the serving APIs independently
of the change to the direct Go decoder.

| Request | GoAI cached / first text | llama.cpp cached / first text | oMLX cached / first text |
|---|---:|---:|---:|
| 2,782-token first transcript | 0 / 8.37 s | 0 / 9.09 s | 0 / 11.47 s |
| 2,917-token extension | 2,785 / 0.49 s | 2,785 / 0.53 s | 2,781 / 0.83 s |
| 3,283-token extension | 3,087 / 0.71 s | 3,087 / 0.73 s | 3,083 / 1.04 s |
| Repeat of 3,593 tokens | 3,592 / 0.04 s | 3,589 / 0.07 s | 3,592 / 0.11 s |
| 4,109-token extension | 3,906 / 0.70 s | 3,906 / 0.84 s | 3,902 / 1.24 s |

Times are medians across the two fresh processes per engine. The
extension at 2,917 tokens starts with the previous prompt and the first
three continuation IDs generated by GoAI, giving 2,785 matching tokens.
Across all nine requests, median total elapsed time through the fourth
token was 13.92 s for GoAI, 15.35 s for llama.cpp and 19.76 s for oMLX.
Each engine repeated its own output text on all nine requests. GoAI
matched eight llama.cpp texts and one native oMLX text in each process
pair. In additional single-process runs limiting the GGUF servers to
one recurrent checkpoint per slot, both reported 3,087 cached tokens
at the 3,283-token extension, with first text at 0.71 and 0.73 s.

## Direct DeepSeek prefix reuse

For a single DeepSeek-V2 Metal decoder, pass
`gpu.WithDeepSeekPrefixCache()` to `gpu.NewMetalFromGGUF`.
`Generate`, `StepNLast` and `StepNLastInto` can reuse the previous
prompt when starting at position zero. The decoder retains the token
IDs and one host F32 vocabulary row (400 KiB on DeepSeek-V2-Lite).
The KV rows are already resident. On an exact repeat the saved logits
also allow a fresh sampling decision.

A shared token prefix identifies potential cache hits. The width of a
Metal projection can affect rounding, so compare the previous and new
cold tile widths from position zero. Stop at the first differing token
or width. A shortened prompt needs a fresh last tile to produce its own
logits. A low-level write truncates the reusable range. Keep the previous
prompt length to reconstruct its original geometry. A token-only
experimental control changed all four score-row hashes for the fork.
For block-based prefix identity in a serving engine, see the
[vLLM prefix caching design](https://docs.vllm.ai/en/v0.21.0/design/prefix_caching/).

Use the 19-core M2 Pro, Go 1.27.5, DeepSeek-V2-Lite-Chat Q4_K_M,
compact F16 KV and context 8,192. After a 96-token warmup, time six
successive `Generate` calls through four greedy output tokens. Force
four teacher tokens in a separate run and compare every vocabulary row.
The following row counts exclude warmup.

| Request | Prompt rows | Rows reused |
|---|---:|---:|
| Initial document | 6,144 | 0 |
| Fork after 4,200 matching tokens | 6,144 | 4,096 |
| Exact repeat | 6,144 | 6,144 |
| Longer fork | 6,350 | 4,096 |
| Shorter prompt | 4,097 | 2,048 |
| Unrelated prompt | 2,048 | 0 |

Across the trace, the decoder evaluated 14,543 of 30,927 prompt rows.
In paired runs the first fork fell from about 10 s to 4.5 s, and the
exact repeat completed in about 70 ms. All six greedy continuations
matched. All 24 vocabulary rows were byte-identical to cache-disabled
GoAI. Against llama.cpp b13435 with the same GGUF and histories, all
24 agreed on top-1 (minimum cosine 0.99758, maximum total variation
0.02895). Cold prompt processing remains a separate benchmark.

```sh
export GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
go test ./nlp/gpu -run '^TestDeepSeekMetalPrefixForkScores$' -count=1 -v
go test ./nlp/gpu -run '^$' -bench '^BenchmarkDeepSeekMetalPrefixFork$' -benchtime=2x -count=1
```

## Direct Qwen final-row scoring

A caller that configures `WithQwen35PrefixCache` on
`NewQuantQwen35MetalFromGGUF` can reuse the same recurrent checkpoints
when calling `Generate`, `StepNLast` or `StepNLastInto` at position zero.
On d3668e1ad the two scoring calls always evaluated the complete prompt.
An exact hit can restore the recurrent state and download the saved
vocabulary. A [live score hit](#live-qwen35-score-hits) avoids that restore. A partial hit restores a checkpoint compatible with the new
prompt's physical chunk boundaries and scores the suffix. A live manual
checkpoint preserves ordinary scoring restart semantics. Changing the
fast cached attention mode clears the automatic checkpoints.

Use the document trace from the shared-document experiment above with
two checkpoint slots on a 19-core M2 Pro, 32 GiB and Go 1.27.5. Alternate
the allocating and caller-buffer APIs. Stop the timer when the final
vocabulary row is available to the caller. Then evaluate three greedy
continuations and save their complete score rows outside the timer.
Use a fresh process for each build and reverse build order. The totals
sum the seven scoring calls after the five-token warm-up. These direct
library measurements use the same GGUF on each side.

| Scoring workload | Parent median | Prefix reuse median |
|---|---:|---:|
| Qwen3.5-2B, seven calls, width 512 | 19.27 s | 9.55 s |
| Qwen3.6-35B-A3B, seven calls, width 1,024 | 40.44 s | 20.73 s |
| MoE, first document, 4,419 tokens | 6.71 s | 6.75 s |
| MoE, first unseen branch, 4,355 tokens | 6.60 s | 6.61 s |
| MoE, learned branch, 4,355 tokens | 6.59 s | 2.16 s |
| MoE, exact repeat, 4,227 tokens | 6.41 s | 1.7 ms |

The two MoE totals ranged from 40.33 to 40.54 s on the parent and
20.73 to 20.74 s with reuse. Peak end-of-request Metal allocation
increased by 126.6 MiB on the MoE and 39.5 MiB on the 2B model as the
scorer populated the two requested checkpoint slots. Both builds
returned identical FP32 bytes on all 64 vocabulary rows across the two
models. For five documents per model, the archived llama.cpp b13435
reference used the same GGUF, prompt IDs and three continuation IDs.
All 40 rows matched its top token and met cosine ≥0.995 and softmax
total variation ≤0.10. Cold single-request prefill remains a separate
measurement.

The same alternating API trace on 0.8B and 9B brought the parent
comparison to 128 byte-identical vocabulary rows across four models.
On 9B, all 20 independent distributions passed and 19 top tokens
matched llama.cpp. Both GoAI builds had the same disagreement. In a
separate 0.8B test, interleave ordinary and MTP generation, last-row
scoring, full-row restarts and continuations with Q8 KV. Toggle fast
cached attention between two passes. Both the generated tokens and
score digests matched cache-disabled execution throughout.

```sh
export GOAI_BENCH_QWEN35_GGUF=/path/to/Qwen3.5-2B-Q4_K_M.gguf
go test ./nlp/gpu -run '^TestQwen35FinalScoresReusePrefix$' -count=1
go test ./nlp/gpu -run '^$' -bench '^BenchmarkQwen35RepeatedPromptScores$' -benchtime=2x
```

### Live Qwen3.5 score hits

A successful `StepNLast` or `StepNLastInto` at position zero can
leave both the recurrent state and the vocabulary row resident.
Track the exact scored checkpoint that owns that result. Consume
the marker on the next prefill and invalidate it before a state
update, a restore or a cache clear. Keep the existing token,
physical chunk and mode checks. Only a full match at the current
position can skip the restore. A caller-owned state-only checkpoint
can restore the same position while leaving unrelated logits on
the device, so checking the position alone would be incorrect.

On an M2 Pro with Go 1.27.5, cgo and SIMD, use the Metal decoder
with two checkpoint slots and the first 4,096 tokens of the
decoder source fixture. Warm once, then repeatedly read the full
final vocabulary row into caller-owned storage. Run `e260aed80`,
revision, revision and parent in separate processes per model.
The table reports mean microseconds per repeat over the two
processes per version. The first prefill and model loading are
outside the timer.

| Qwen3.5 GGUF | Parent µs | Revision µs | Speedup |
| --- | --- | --- | --- |
| 2B Q4_K_M | 491.13 | 21.09 | 23.29× |
| 9B Q4_K_M | 857.13 | 20.19 | 42.44× |
| 9B IQ4_XS | 885.49 | 21.27 | 41.64× |

The exact repeat submitted zero new recorders instead of one.
Each call still downloads the vocabulary row and allocated 56
host bytes in three allocations on both builds. These results
apply to consecutive live hits. Cold prompts, forks and prompts
repeated after ordinary continuation still need computation or
restoration. This benchmark does not measure HTTP throughput.

On all three trained files, compare every score bit after 1,025
inputs, a repeat and a cold restart. Compare the next token's
complete score vector after each path. The smaller fixture
also checks even and odd lengths, forks, manually restored
state without logits, caller buffer reuse and cache invalidation.

```sh
export GOAI_BENCH_QWEN35_GGUF=/path/to/Qwen3.5-2B-Q4_K_M.gguf
GOEXPERIMENT=simd go test ./nlp/gpu -run '^TestQwen35(MetalRepeatedScores|LiveScore.*|FinalScoresReusePrefix)$' -count=1
GOEXPERIMENT=simd go test ./nlp/gpu -run '^$' -bench '^BenchmarkQwen35RepeatedPromptScores/slots2$' -benchtime=500ms -benchmem
```

## DeepSeek speculative prefill

On 7863cfc90, the direct DeepSeek-V2 prefix cache accelerated ordinary
generation and final-row scoring. Speculative generation still ran a
complete KV-only prefill before each verification loop. For prompt
lookup, the target leaves the last input token for the first verification
window. A separate draft can have its own cached prompt and lead token.
Configure `gpu.WithDeepSeekPrefixCache()` on each direct decoder whose
prefix should be reusable.

Cache the input IDs and the physical boundaries implied by the original
pass. A cache-only hit can include the last matching tile of a shortened
prompt. A scored request needs a saved vocabulary or a fresh final tile.
When switching from a scored prompt to KV-only prefill, only the scored
prompt's interior tiles used the same final-layer path. Keep the existing
workspace and overwrite checks. A sequence of KV-only calls requires
no host vocabulary storage for the prefix cache.

Use the 19-core M2 Pro, Go 1.27.5, DeepSeek-V2-Lite-Chat Q4_K_M,
compact F16 KV and context 8,192. After a 96-token warm-up, run
`gpu.PromptLookupGenerate` for four greedy tokens with maximum n-gram
length three and draft length four. Use the same documents as the direct
DeepSeek prefix experiment above. Run parent, candidate, candidate,
parent in fresh processes. Stop timing after the fourth output token.
The table gives medians in seconds for the same cache-enabled option.

| Prompt | Parent | With KV-only reuse |
|---|---:|---:|
| Initial 6,144 tokens | 10.37 | 10.37 |
| 6,144-token fork | 10.28 | 4.38 |
| Exact repeat of the fork | 10.29 | 0.080 |
| 6,350-token fork | 10.79 | 4.88 |
| Shorten to 4,097 tokens | 5.96 | 0.041 |
| Unrelated 2,048 tokens | 2.69 | 2.68 |
| Six completions | 50.37 | 22.42 |

Both builds emitted identical IDs and accepted 13 of the same 24 draft
proposals. Peak end-of-request Metal allocation was 12,284 MiB on both.
A separate reconstructed F16 run took 38.83 s on the parent and 16.29 s
with reuse, one process per build. Replaying the held-back token and
three teacher-forced continuations yielded 28 byte-identical vocabulary
rows per layout, including warm-up. For each layout, all 24 document
rows agreed with the independent llama.cpp b13435 reference on the top
token and met cosine ≥0.995 and softmax total variation ≤0.10. The
reference used the same prompt and continuation IDs.

A separate trace counted 18,431 reused KV rows out of 30,921 requested
across the six prompts. The exact repeat reused 6,143 rows and the
shortened document reused 4,096. Each still supplied its final input
token to verification. In a separate same-build comparison at 64, 512,
2,048 and 6,144 tokens, record the first emitted token with
`WithTokenCallback`. Exact repeats went from 0.208, 0.660, 2.649 and
10.306 s with the cache disabled to 0.034, 0.034, 0.038 and 0.043 s
with reuse, one process per setting. All 36 full score rows on this
trace matched, including the first requests and warm-up.

```sh
export GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
go test ./nlp/gpu -run '^TestQuantDeepSeekV2MetalFromGGUF$|^TestMLAPromptCache' -count=1
go test ./nlp/gpu -run '^$' -bench '^BenchmarkDeepSeekMetalLookupPrefix$' -benchtime=2x
```

## Recurrent draft prefill

In the direct `gpu.SpeculativeGenerate` API, a Qwen3.5-family target
primes its first sample with the full prompt. If generation continues,
the external draft then needs recurrent state and KV for that prompt
before it can propose the next tokens. On fc0bcec51 the target could
restore its prefix while the draft recomputed every row. Configure
`gpu.WithQwen35PrefixCache` on the draft decoder to reuse compatible
checkpoints during this stage.

A state-only checkpoint holds the recurrent matrices and active
convolution windows. It can supply an exact draft hit without a saved
vocabulary. A subsequent scoring request needs a scored tip or a fresh
terminal chunk. The draft also skips scored checkpoints when choosing
a state-only restore because a one-row scored append can use the decode
kernel. MTP checkpoints retain their own target residual and remain
specific to that path. Restarts with a live caller-owned checkpoint use
the ordinary forward so the caller still observes its invalidation.

On a 19-core M2 Pro with 32 GiB and Go 1.27.5, pair Qwen3.6-35B-A3B
UD-Q4_K_M with Qwen3.5-2B Q4_K_M. Verify equality of their token tables
and BPE merges. Use F16 KV, context 8,192, chunk width 512 and two
checkpoint slots per model. Generate four greedy tokens with lookahead
three on the shared-document trace above. Run parent, candidate,
candidate, parent in fresh processes. Medians below exclude the
five-token warm-up. Measure through return for total time and use token
callbacks for the first-to-second-token interval.

| Request or interval | Before | With draft reuse |
|---|---:|---:|
| Seven requests through four outputs each | 45.00 s | 33.92 s |
| Learned 4,355-token branch, complete | 6.04 s | 3.46 s |
| Same branch, first to second token | 3.65 s | 1.06 s |
| Exact 4,227-token repeat, complete | 3.46 s | 0.131 s |
| Same repeat, first to second token | 3.40 s | 0.076 s |
| Unrelated 782-token prompt, complete | 1.88 s | 1.89 s |

First emission on the exact repeat took approximately 4 ms with either
build. Both builds accepted eight of the same 14 proposals across the
seven requests. The two requested draft slots added 38.5 MiB to the
largest end-of-request Metal allocation. After each call, obtain and
release a checkpoint from each model to read its consumed position.
Append four fixed tokens there outside the timer. Both builds returned
identical FP32 vocabulary bytes at all 64 positions, including warm-up.

A diagnostic counted 13,443 reused draft rows out of 26,656 requested.
The first unseen fork still evaluated its whole prompt. Dense 9B/2B
and 2B/0.8B target/draft pairs and a one-slot Q8-KV trace also matched
their parent on output IDs, acceptance counts, consumed positions and
every continuation score. For an independent check, start from KV-only
prefill and submit the same teacher tokens as the pinned llama.cpp
b13435 graph. Across five distinct documents per model, all 30
continuation rows matched the reference's top token. Of those rows,
29 met cosine ≥0.995 and softmax total variation ≤0.10. On the first
continuation of document C, the MoE cosine was 0.99366 in both the
cache-disabled and cache-enabled builds at width 512.

```sh
export GOAI_BENCH_QWEN35_GGUF=/path/to/Qwen3.5-2B-Q4_K_M.gguf
go test ./nlp/gpu -run '^TestQwen35SpeculativeDraftPrefix$' -count=1
go test ./nlp/gpu -run '^$' -bench '^BenchmarkQwen35DraftPrefill$' -benchtime=2x
```

## Same-checkpoint Qwen3.5-9B comparison on M2 Pro

Run GoAI `1fbcebf94` (Go 1.27.5) on both the MLX 4-bit checkpoint and
Q4_K_M GGUF above. Compare with oMLX 0.8.7 on the same MLX shards and
llama.cpp `bb4caa754` on the same GGUF. Use one client, 4,096 context
tokens, 32 greedy outputs and an explicit zero prompt-cache hit count.
Verify the prompt token sequence against oMLX before timing. Each process
receives a short warm-up followed by 508 and 2,492 input tokens.

Run oMLX, GoAI GGUF, GoAI MLX, llama.cpp and the reverse order twice.
The first sweep resumed at llama.cpp after removing an unsupported
per-slot flag. The second sweep ran uninterrupted. The table shows
medians over four launches. Prefill divides prompt length by elapsed
time to first text. Decode uses the 31 intervals after first text.

| Engine and checkpoint | Input | First text (s) | Prefill (tok/s) | Decode (tok/s) | Decode range |
|---|---:|---:|---:|---:|---:|
| GoAI MLX | 508 | 2.423 | 213.9 | 32.04 | 31.00–35.57 |
| GoAI MLX | 2,492 | 9.437 | 264.1 | 31.31 | 25.32–31.97 |
| oMLX | 508 | 2.272 | 223.6 | 34.36 | 32.56–35.88 |
| oMLX | 2,492 | 11.407 | 218.5 | 34.40 | 32.24–35.49 |
| GoAI GGUF | 508 | 1.951 | 260.7 | 24.04 | 22.78–30.18 |
| GoAI GGUF | 2,492 | 9.040 | 275.9 | 26.41 | 23.78–27.29 |
| llama.cpp | 508 | 2.207 | 230.7 | 21.84 | 19.52–23.99 |
| llama.cpp | 2,492 | 10.322 | 241.7 | 24.20 | 22.47–24.75 |

GoAI GGUF produced the same completion text as llama.cpp at both lengths.
The two MLX engines agreed at 2,492 tokens and differed at 508. Each
configuration returned the same text on all four launches at each length.
The streamed text hashes establish repeatability. They cannot establish
logit equivalence.

The 2,492-token MLX prompt reached first text 1.97 seconds earlier in
GoAI than in oMLX. At 508 tokens GoAI took 0.15 seconds longer. Relative
to GoAI GGUF, the native MLX model decoded faster but reached first text
later at both lengths. Using the 4.47 GB per token estimate above, GoAI
MLX sustained about 143 and 140 GB/s respectively. Both medians fell
short of the 155 GB/s goal in #2500. Ambient GPU utilization samples
varied from 0 to 99% before timed requests. The ranges reflect a shared
machine and include the slower launches.

Use the command in [Reproduce](#reproduce) with
`--include-goai-mlx --streams 1 --blocks 8 40 --output 32`. Run twice with
separate output directories. With one slot, the total context size also
sets the per-slot context on llama.cpp versions that lack a separate flag.

### First differing MLX token at 508 prompt tokens

The first 31 greedy output IDs agreed. At position 32 the two candidates
were ID 18142 (` Exchange`) and ID 5972 (` vs`). Two more streaming
requests to oMLX 0.8.7 reproduced the original text digest with 508 prompt
tokens, 32 outputs and zero cached tokens. Replaying the same token IDs
directly through the release's bundled MLX-LM reproduced that text.
Stream chunks can contain several tokens, so use the direct model's
token IDs to locate the first difference.

| Implementation | ID 18142 | ID 5972 | Selected ID |
|---|---:|---:|---:|
| Bundled MLX-LM, native precision | 18.50000 | 18.50000 | 5972 |
| Same bundle, floating parameters widened to FP32 | 18.49723 | 18.41855 | 18142 |
| Explicit FP32 dequantization | 18.49687 | 18.42011 | 18142 |
| GoAI Metal scheduler | 18.49916 | 18.41699 | 18142 |

The bundled runtime used MLX 0.32.5 and mlx-lm 0.32.3.dev8+g0d4d3d04f.
Local MLX 0.32.0 with mlx-lm 0.31.3 also picked 18142 in native precision.
Keep the runtime version fixed when testing precision. The last row of
the bundled native run had exactly two maxima. Its argmax selected the
lower ID. The FP32 reference separated them by 0.07676. GoAI agreed with
the reference at all 32 positions in both free generation and a second
pass feeding the reference history.

For the reference, use the local MLX-LM model and widen its floating
parameters with `set_dtype(mx.float32)`. Run a causal pass on the prompt
and the first 31 reference outputs. For each affine quantized linear
layer, call `mx.dequantize` on at most 8,192 output channels at a time
with the layer's scales, biases, group size and bit width. Compute
`x @ weights.T` in FP32, evaluate the result before expanding the next
slice, concatenate along the output dimension and add any linear bias.
Apply the output head only to the 32 relevant hidden rows. This run
expanded 7,935,623,168 weights across 249 projections with a peak MLX
allocation of 5.91 GB. Compare every vocabulary row before selection.
Across 7,946,240 logits, the maximum absolute difference from GoAI was
0.18915. Softmax total variation per row had median 0.00170 and maximum
0.00958. This is a fixed-history comparison for this checkpoint and prompt.

Run the opt-in check of prompt IDs, finite logits and greedy winners on Metal:

```sh
GOAI_TEST_MLX_QWEN35_9B="$MLX_MODEL" go test ./cmd/gollama -run '^TestMLXQwen35ReportParity$' -count=1 -v
```

### Coalesced MLX4 expansion on M2 Pro

Trace the physical projection width in addition to the prompt count. A
single-slot gollama request here keeps one input row for sampling. With
a 512-row prefill limit the 508-, 512- and 513-token inputs reached the
projection as 507, 511 and 512 rows. The last case switches from direct
quantized products to MLX4 expansion and a dense product. The direct
decoder's `StepNLast` can use all 512 rows for a 512-token input.

The row-major expansion used to assign a consecutive 32-weight band to
each lane. At each store, neighboring lanes wrote 64 bytes apart. Each
lane now reads one four-byte word of codes and writes eight consecutive
binary16 values, then the group advances 256 weights. The group still
covers up to 1,024 weights and the affine scale and bias still apply to
64 weights each. A partial final group stops at the row boundary.

Compare with `8e249d6a0` on a 19-core M2 Pro on battery, Go 1.27.5,
Qwen3.5-9B-4bit, 4,096 context rows. For the direct decoder append
IDs 1, 2, 3 and 4 to the 508-token report. Alternate launch order
in four pairs, warm each process, then run one profiled pass, two
unprofiled passes and one more profiled pass. Average each
pair of readings within a process. Median summed `dequant.mlx4.f16`
GPU time fell from 354.5 to 151.5 ms (paired median 2.34×). Median
unprofiled wall time fell from 1,921.8 to 1,697.2 ms (paired median
1.13×, range 0.95–1.36×). All 248,320 final logits matched bit for bit
across builds, including the profiled passes.

For the server check, alternate both pipelines in one process. Disable
calibration, speculation and prompt reuse. Warm each arm at each length,
time an HTTP completion through one greedy output, and verify input IDs
and the returned token. The 513-token prompt is the prefix of the longer
report. The 512-token input matches the direct probe, and the 1,024-token
input repeats that sequence twice. The short and long reports use the
same IDs as the comparison above.

| Prompt | Pairs | Previous median (ms) | Coalesced median (ms) | Median paired speedup | Range |
|---:|---:|---:|---:|---:|---:|
| 508 | 6 | 1,682 | 1,747 | 0.975× | 0.894–1.006× |
| 512 | 6 | 1,656 | 1,645 | 0.993× | 0.958–1.015× |
| 513 | 4 | 2,142 | 2,144 | 0.986× | 0.873–1.135× |
| 1,024 | 6 | 3,730 | 3,713 | 1.028× | 0.870–1.188× |
| 2,492 | 4 | 9,694 | 8,789 | 1.086× | 0.991–1.131× |

The longer report benefits from several full chunks. The two bypass
controls illustrate the timing noise, and the single-chunk serving case
showed no consistent gain. The GPU stage improved in every direct pair.
The Metal regression test includes a 1,088-input matrix, where eight lanes
in the last group have work. Replacing just its final 64 weights' codes
with zero failed the CPU comparison.

### Share the activation pack across MLX4 slices

On the M2 Pro, the 508-token report above reaches the first prefill
projection as 507 rows. The previous path packed and projected each
64-row slice separately. A wide projection now packs all 507 rows in one
dispatch, then issues one matrix dispatch whose second grid dimension
selects a 64-row slice. Every output keeps its original dot-product order.
Only the final eight-row tile may be partial. At 12,288 input features the
largest packed buffer for this prompt grows from 1.5 to 12 MiB. The path
requires at least 4,096 outputs and caps scratch at 16 MiB. It uses the
existing pipeline for eight token tiles.

Compare the same loaded Qwen3.5-9B-4bit model with the previous schedule
at `7e0267059`. Use Go 1.27.5, 19 GPU cores, one slot, a 4,096-token
context and one greedy output through the HTTP handler. Disable
calibration, speculation and prompt reuse. Warm both schedules at each
length. Alternate their order for eight pairs. Use the 508-token report,
its first 193 and 505 tokens and a 512-token version with IDs 1, 2, 3
and 4 appended. All pairs returned identical IDs. The 505-token control
leaves 504 prefill rows, or 63 tiles, so it uses the original schedule.

| Input tokens | Previous median (ms) | Shared median (ms) | Median paired speedup | Range |
|---:|---:|---:|---:|---:|
| 193 | 577.1 | 556.2 | 1.051× | 1.004–1.069× |
| 505 | 1,501.1 | 1,494.8 | 1.004× | 0.937–1.065× |
| 508 | 1,530.6 | 1,451.2 | 1.054× | 1.000–1.145× |
| 512 | 1,537.7 | 1,464.8 | 1.056× | 1.011–1.119× |

Use `ProfileMetalStepN` on 507 rows at position zero, with 2,048 events.
Read the omission counters before comparing stage totals. The previous
schedule filled all 2,048 slots and omitted 1,695 more events. The shared
pack recorded 1,209 with zero overflow. Both profiles separately omitted
24 MPS operations. The summed MLX4 projection time appeared to increase
from 743 to 1,313 ms on the first pair because the latter trace covers
later layers. Four alternating **unprofiled** pairs in the same process
reduced median direct latency from 1,482 to 1,423 ms. Every final FP32
logit matched across schedules.

Other direct probes used the same sequence and four paired timings each.
Packing 128 rows at a time gave 1.043×. Specializing the pipeline for
each full grid width gave 1.077× and striping the grid gave 1.070×.
The shared 64-row pipeline avoids six additional specializations. Verify
its dispatch counts and compare every output with independent 64-row
products on an M2 Pro:

```sh
go test ./backend/metal -run '^TestMLX4SharedActivationPack$' -count=1 -v
```

### Avoid intermediate MLX4 weight copies

Measure the decoder's construction separately from file loading, prompt
evaluation and token generation. In the 9B checkpoint, the loader needs
to turn three arrays into 36-byte groups. Read the packed codes at the
end of the final allocation, with four bytes of initial space per group.
Moving forward through the groups, the completed block always ends at
or before the next unread code. Go's overlapping copy handles the last
few blocks. The model still owns its canonical tensor bytes.

On upload, reorder those bytes directly into the retained shared Metal
buffer. Each row has all its codes followed by its scales and biases.
Use the same packing operation for dense matrices, expert bank slices
and whole expert banks. This eliminates a Go allocation the size of
each uploaded MLX4 matrix and the subsequent copy to Metal.

On a 32 GiB M2 Pro, Go 1.27.5, run four rotations of four builds in
fresh processes against Qwen3.5-9B-4bit. Start the timer at checkpoint
open. Use a 4,096-token direct decoder with the 508-token report above,
then check the first vocabulary vector and four further vectors at the
same greedy history. All 1,241,600 FP32 values matched bit for bit in
each run. Times below are medians. Go allocation counts cover decoder
construction only. Peak footprint is the macOS process measure from
`/usr/bin/time -l`. GB are decimal.

| Build | Open (s) | Construct (s) | First logits from open (s) | Allocated in Go (MB) | Peak (GB) |
|---|---:|---:|---:|---:|---:|
| Previous, c5c8dff17 | 2.037 | 0.830 | 4.634 | 4,476.4 | 14.11 |
| Direct Metal packing | 2.057 | 0.542 | 3.968 | 12.6 | 11.75 |
| Plus in-place loader | 1.954 | 0.523 | 3.846 | 12.6 | 11.35 |
| Plus parallel packing | 1.917 | 0.425 | 3.708 | 12.6 | 11.35 |

The in-place loader and serial direct packing reached first logits
1.21× faster by the median within-round speed ratio. The parallel probe used
the Go worker pool above 1 MiB per matrix. It saved another 0.14 s of
median wall time but increased median system CPU time from 1.09 to
4.44 seconds. Keep the serial path for this one-time conversion.

For the serving check, alternate four fresh process pairs. Use gollama
with one slot, 4,096 context tokens, calibration and speculation off,
and the default startup warm-up. Send the 508-token report twice per
process with prompt caching off and 32 greedy outputs. Measure from
launch to the first nonempty text chunk, including startup and the first
request. The median fell from 4.543 s to 4.232 s (paired median 1.074×,
range 0.977–1.130×). Peak sampled RSS fell from 12.90 to 10.51 GiB.
Second-request decode medians were 37.01 and 37.03 tokens/s. All 16
responses matched the previous MLX text digest.

### Full 512-row MLX4 decoder chunks

On an M2 Pro, the decoder previously switched at exactly 512 rows from
the direct MLX4 kernel to expansion followed by a mixed-precision MPS
product. The default scheduler issues 512-row chunks. For the 9B model
this boundary made expansion a recurring cost on each long request.
Doubling the scheduler budget to 1,024 rows changed median prefill from
344.75 to 356.15 tokens/s on the 2,492-token report, but from 346.17
to 327.16 on the 1,004-token report. Four measurements per configuration
used the same prompt IDs, two process launches per width in reverse order
and 32 greedy outputs. All 32-token text hashes matched across widths.
The 128-thread expansion probe also left the expanded stage close to
140 ms per 512-row pass.

Keep the scheduler's chunk boundaries and share the existing pack across
eight 64-row slices for eligible wide MLX4 products at 512 rows. This
applies on M2 Pro when the decoder uses scratch weights and permits half
precision. The shared pack requires at least 4,096 outputs, an input width
divisible by 256 and at most 16,384 inputs. The direct path rounds both
operands to binary16 before FP32 accumulation. The MPS path retains FP32
activations, so small logit changes are possible.

Check the crossover with six alternating pairs of complete 512-row
products on quantized synthetic weights. Measure command-buffer duration
including expansion and the MPS operation. The direct path took one pack
and one product for the wide shapes. Forcing it on narrow matrices took
32 dispatches, so those keep the expanded path.

| Input × output | Expanded median (µs) | Direct median (µs) | Paired speedup |
|---|---:|---:|---:|
| 512 × 4,096 | 627 | 588 | 1.07× |
| 4,096 × 4,096 | 3,906 | 3,503 | 1.11× |
| 4,096 × 8,192 | 6,902 | 6,018 | 1.15× |
| 4,096 × 12,288 | 10,196 | 8,972 | 1.14× |
| 12,288 × 4,096 | 10,597 | 9,302 | 1.14× |
| 4,096 × 1,024 | 1,372 | 2,222 | 0.62× |
| 1,024 × 512 | 129 | 401 | 0.32× |
| 2,048 × 2,048 | 907 | 1,381 | 0.66× |

#### Fixed-history comparison

Use the previous build at `b8bbe9b75` to generate 32 greedy IDs per
prompt. Replay the same history on each build and use the explicit FP32
reference described above. Compare each complete 248,320-element
vocabulary. Test 513- and 1,025-token prefixes of the long report and the
1,004- and 2,492-token reports. Hold back synthetic Go completion (770
tokens), order retrieval (1,107) and notebook summarization (1,612).
Across 224 rows the original and revised kernels matched 222 and 223
reference winners respectively. Median softmax total variation against FP32
went from 0.000126 to 0.000119 and the maximum from 0.010631 to 0.011627.
The largest total variation between the builds was 0.003336.

The only changed winner was output 32 on the 1,004-token report. The
previous scores put ID 4740 ahead of 760 by 0.000006. The new path and
FP32 picked 760 by 0.01662 and 0.04584 respectively. On the 2,492-token
report both builds picked 561 at output 25. FP32 picked 4962 by 0.00845.
Every winner on the three held-back prompts agreed with FP32.

#### One-token serving latency

Alternate the previous and revised dispatch in the same loaded
Qwen3.5-9B-4bit server on M2 Pro, AC power and Go 1.27.5. Warm each
arm once per length. Use one slot, 4,096 context rows, no prompt reuse,
calibration or speculation, and time the HTTP handler through one greedy
output. Four pairs per length used identical prompt IDs and returned
identical first IDs. The 512-token control leaves 511 rows before
sampling. The next token brings the changed kernel into use.

| Input | Previous median (ms) | Revised median (ms) | Paired speedup | Range |
|---:|---:|---:|---:|---:|
| 512 | 1,355 | 1,355 | 1.000× | 0.999–1.002× |
| 513 | 1,514 | 1,348 | 1.123× | 1.122–1.135× |
| 1,004 | 2,904 | 2,717 | 1.068× | 1.065–1.071× |
| 2,492 | 7,246 | 6,550 | 1.106× | 1.104–1.107× |

### Metal allocations after closing MLX weights

On the 32 GiB M2 Pro, the local four-layer extract of
Qwen3.6-35B-A3B-4bit holds 1,811,939,328 bytes of routed experts. The
first load used about 2.53 GB of Go heap and 2.20 GB of Metal buffers.
Each subsequent close left about 2.18 GB allocated on Metal. A control
that only opened and closed the model reproduced the problem, isolating
it to setup. The extract measures buffer lifetime. A full 40-layer model
has a different working set.

Reading a shared Metal buffer's `contents` can extend the lifetime of
its owner under Objective-C ARC. The caller already holds a retained
buffer while Go packs the weights. Drain the accessor's temporary
references in a local autorelease pool so the final release can reclaim
the storage inside a long-running process.

Run fresh processes for the previous and revised builds at the same
settings. Reopen the model in the same process for successive cycles.
Use one slot, 512 context tokens, calibration, speculation and warm-up
disabled, input IDs 1 through 8 and four greedy outputs. Read
`metal.MemoryBudget` after closing the engine, after Go garbage collection
and again one second later. Keep the checkpoint alive across the reading.
These are total Metal allocations in bytes, excluding the Go heap.

| Checkpoint and cycle | Previous | Revised |
|---|---:|---:|
| Qwen3.6 routed four-layer extract, 1 | 2,178,596,864 | 1,310,720 |
| Same process, 2 | 4,355,883,008 | 1,310,720 |
| Same process, 3 | 6,533,169,152 | 1,310,720 |
| Qwen3.5-9B-4bit, 1 | 4,464,377,856 | 589,824 |

The second 9B cycle on the revised build also ended at 589,824 bytes.
All four IDs agreed across builds and cycles for each checkpoint. The
one-second delay left every reading unchanged. The regression fixture
checks both dense and expert uploads before the surrounding native
resource scope ends.

```sh
go test ./backend/metal -run '^TestMLX4ReleaseWithinScope$' -count=3 -v
```

### Sharing MLX4 expert banks on Metal

For #2363, the indexed decode and grouped prefill kernels now read the
same 36-byte groups as the CPU. Each group starts with two BF16 parameters
and ends with 32 bytes of codes. Whole, page-aligned expert banks stay
pinned until Metal releases its last reference. Other banks use a copy.
Dense projections retain their existing layout.

Six alternating launch pairs on M2 Pro compared de15d4373 with shared
banks using the trained **four-layer extract** of Qwen3.6-35B-A3B-4bit.
The server used one slot, context 1024, no calibration, no prompt reuse
and no speculation. Medians include checkpoint opening and engine setup
for initialization. Process peaks come from macOS `/usr/bin/time -l`.

| Metric | Separate banks | Shared banks |
|---|---:|---:|
| Initialization | 1.401 s | 1.200 s |
| Peak footprint | 5.262 GB | 3.445 GB |
| Peak RSS | 5.311 GB | 3.499 GB |

The 1.817 GB footprint reduction closely matches the 1,811,939,328 bytes
of expert weights. Both builds reported 2,196,717,568 Metal bytes after
load in the first pair. Those counters include the shared buffers.

For each prompt length N, token i was (311 × i + 97) modulo 32000,
starting at i = 0. Run one warmup, sample five positions with full
vocabulary readback, then time two greedy 32-token requests. Average the
two timings within each launch. The table gives median paired baseline
time divided by candidate time. Values above one favor sharing.

| Prompt tokens | Time to first token | Next 31 tokens |
|---:|---:|---:|
| 1 | 0.981 | 1.012 |
| 8 | 0.998 | 1.008 |
| 64 | 1.005 | 0.998 |
| 256 | 1.002 | 1.001 |
| 512 | 1.004 | 1.001 |

All generated IDs and all 25 FP32 vocabulary hashes agreed across launches.
The benefit here is capacity and startup time. The 40-layer checkpoint
has 16.875 GiB of expert banks by geometry. The [full-model comparison](#full-qwen36-mlx4-on-m2-pro) below
measures footprint and throughput against oMLX.

```sh
GOEXPERIMENT=cgocheck2 go test ./backend/metal ./nlp/gpu -run 'MLX4|MLXMetal' -count=2
go test -race ./backend/metal -run 'MLX4SharedBanks|MLX4ReleaseWithinScope' -count=3
```

## Full Qwen3.6 MLX4 on M2 Pro

For #2363, compare ba2f379d6 and the revision on the same 40-layer
[Qwen3.6-35B-A3B-4bit checkpoint](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit/tree/38740b847e4cb78f352aba30aa41c76e08e6eb46)
as oMLX 0.8.7. Verify all four shard hashes. Use a 19-core M2 Pro,
32 GiB and Go 1.27.5. The safetensors headers give 18,119,393,280
bytes for routed experts. Excluding vision and embeddings, counting
all other language-model weights and eight of 256 experts gives
1.670 GB per token in the file format. This is a byte estimate.
GoAI expands the 8-bit router weights to FP32. A direct decoder
load through five vocabulary rows peaked at 22.73 GB according to
macOS time -l, including checkpoint loading.

### Finding the crossover

On the parent, prefill of 255 rows took 1129 ms while 256 took
427 ms. The latter grouped assignments by expert. The revision
enables grouping from one assignment per expert on average for
this single-prompt MLX4 geometry. The minimum is 32 rows. Keep
the original paths for decode, mixed requests and batches of at
least 256 rows. For the new range, eligible dense projections use
the FP32 tile as well. In dense rows the scale and bias pairs follow
the codes. In expert banks each pair precedes its own 64 codes.

For the report prefixes, run StepNLastInto four times per length
and take the median after the first sweep. These direct measurements
exclude the sampler and HTTP.

| Rows | Parent ms | Revised ms |
|---:|---:|---:|
| 32 | 157.5 | 128.0 |
| 64 | 291.6 | 169.1 |
| 74 | 340.0 | 191.9 |
| 128 | 563.1 | 258.8 |
| 192 | 852.5 | 341.5 |
| 255 | 1128.7 | 420.0 |
| 256 | 427.1 | 427.2 |

In a separate four-layer screen, computing gate and up inside
one SIMD group removed a barrier but changed median generation
time only from 445 to 444.5 ms. Discard that variant.

### Serving the same weights

Use the macOS 26–27 oMLX bundle, its native VLM engine with text
inputs and MTP off. Its default balanced memory guard rejected the
74-token request twice after warmup. Keep the guard enabled and set
its process ceiling to 23 GiB for these comparisons. This is below the
24.96 GiB recommended Metal working set. GoAI used one slot, context
4096, calibration off and speculation off. The GGUF supplies tokenizer
IDs only. Check them against oMLX for every prompt. Disable prompt
reuse and require zero cached tokens in usage. Warm each process with
seven inputs and 32 outputs. Request 64 greedy output tokens per case.

Run the parent, revision and oMLX, then reverse that order. Repeat
with the first two builds exchanged. Use one server at a time and
three idle GPU samples before launch. The table gives medians across
four launches per engine. First text and total request times are in
seconds. Decode counts 63 tokens between the first and last text events.

| Input | Parent first | Revised first | oMLX first | Revised tok/s | oMLX tok/s | Revised total | oMLX total |
|---|---:|---:|---:|---:|---:|---:|---:|
| 74 first | 0.362 | 0.233 | 0.364 | 66.0 | 74.9 | 1.190 | 1.207 |
| 74 repeat | 0.346 | 0.197 | 0.337 | 65.9 | 74.8 | 1.153 | 1.180 |
| 136 | 0.631 | 0.289 | 0.443 | 66.3 | 74.7 | 1.240 | 1.288 |
| 198 | 0.907 | 0.372 | 0.562 | 65.7 | 74.2 | 1.331 | 1.412 |
| 260 | 0.470 | 0.472 | 0.674 | 66.0 | 74.3 | 1.426 | 1.522 |
| 508 | 0.763 | 0.762 | 1.074 | 65.7 | 73.8 | 1.721 | 1.928 |
| 2492 | 3.298 | 3.300 | 5.231 | 63.6 | 71.3 | 4.295 | 6.115 |

The revision finished 27 of 28 paired requests sooner than oMLX.
oMLX decoded faster at every length. A longer answer can reverse
the total-time ranking. All 28 revised text digests matched the
parent. Twenty matched oMLX. The engines differed at 198 and 2492
inputs. No swap-outs were observed between warmup and the end of
the measured requests.

### Numerical checks

Use the bundled mlx-lm at 0d4d3d04f8ab with floating weights and
activations set to FP32 and the same quantized codes. Evaluate a
causal 256-token forward pass and apply the head to positions ending
at 32, 48, 64, 74, 96, 128, 160, 192, 224, 255 and 256 tokens.
Compare every logit with a separate GoAI prefill of each prefix.
Use the report plus held-out Go source, multilingual text and JSON.
The checks require cosine at least 0.995 and softmax total variation
at most 0.10. Count greedy matches separately.

| Build | Rows passing both | Top token matches | Worst cosine | Maximum TV |
|---|---:|---:|---:|---:|
| Parent | 40/44 | 43/44 | 0.93653 | 0.04864 |
| Grouping alone | 37/44 | 43/44 | 0.97560 | 0.06129 |
| Grouping with FP32 | 41/44 | 43/44 | 0.98549 | 0.03385 |

All three remaining cosine misses also missed on the parent. They
are Go source at 256, multilingual text at 224 and JSON at 192.
The largest TV among those rows was 0.000382. At 64 report tokens
both GoAI builds and single-step GoAI chose 20406. MLX preferred
35551 by 0.039 logits. These checks do not prove complete parity.

For a two-engine replication, use a fresh results directory and the
matching Qwen3.6 GGUF with llama-tokenize beside llama-server.

```sh
python3.11 internal/benchcompare/omlx_prefill.py \
  --goai ./gollama --llama "$LLAMA_SERVER" --omlx "$OMLX_CLI" \
  --gguf "$GGUF" --mlx-model "$MLX_MODEL" --dir mlx35-results \
  --mlx-only --omlx-memory-guard-gb 23 --streams 1 --context 4096 \
  --blocks 1 1 2 3 4 8 40 --warmup-output 32 --output 64
GOAI_TEST_MLX_QWEN36_35B="$MLX_MODEL" go test ./cmd/gollama -run TestMLXQwen36ExpertPrefill
go test ./backend/metal -run 'MLX4GroupedPromptF32|MetalMLX4Experts|Q8PrefillF32'
```

## Four-channel indexed MLX4 experts

For #2363, compare 662259e68 with the revised indexed kernel on the
same M2 Pro and 40-layer Qwen3.6-35B-A3B-4bit checkpoint. A SIMD group
now projects four adjacent channels. Gate and up share the column
range and the two SIMD groups in a down projection take separate
ranges. Keep each high nibble in place and multiply the corresponding
activation by 1/16 once per input fragment. Keep the unscaled input
sum for the affine bias. Other devices use two channels and shift the
codes. The grouped matrix path is unchanged.

Rotate eight selections through a bank of 256 experts with 2048 inputs and
512 hidden channels. Submit 32 layer calls per command buffer to
amortize host submission. In a screen at 24 rows, changing only the
width took 2010 µs per layer, changing only nibble extraction took
1998 µs, and combining both took 1741 µs against 2214 µs initially.
The synthetic output digests matched across all four variants.

Run the same benchmark on both implementations in four alternating
process pairs. The table gives median microseconds per layer.

```sh
go test ./backend/metal -run TestMetalMLX4Experts -bench BenchmarkIndexedMLX4Experts -benchtime=500ms
```

| Rows | Parent | Revised |
|---:|---:|---:|
| 1 | 120.6 | 106.3 |
| 8 | 757.6 | 592.9 |
| 24 | 2222 | 1707 |

The CPU reference test now includes the 2048 by 512 shape. A forced
two-channel build also passed on this Mac. The change to nibble scaling
can underflow on extremely small activations. Matching digests for the
tested inputs do not establish bitwise equality for every FP32 input.

Use prefixes of the 508-token report above in order, repeating the
sweep five times on each build. Time StepNLastInto through the logits
and then force the next four IDs of the report outside the timer.
All 35 full-vocabulary rows matched by digest on every sweep. Median
milliseconds after the first sweep were as follows.

| Input | Parent | Revised |
|---|---:|---:|
| 8 | 49.26 | 41.83 |
| 16 | 82.40 | 67.41 |
| 24 | 116.93 | 94.20 |
| 31 | 147.31 | 117.98 |
| 32 | 125.80 | 125.98 |
| 74 | 191.08 | 191.00 |

For serving, use one slot, context 4096, speculation and prompt reuse
off, and 32 greedy warmup outputs after seven tokens. Request 128
outputs for the one-, eight- and forty-block reports. Alternate fresh
process order in six pairs. All 36 timed text digests matched the
parent. Divide 127 by the seconds from first to last text. Every
pair improved at each prompt length.

| Input | Parent tok/s | Revised tok/s | Parent elapsed s | Revised elapsed s |
|---|---:|---:|---:|---:|
| 74 | 66.16 | 68.75 | 2.153 | 2.078 |
| 508 | 65.55 | 68.07 | 2.705 | 2.634 |
| 2492 | 63.88 | 66.11 | 5.296 | 5.213 |

The earlier oMLX run used 64 outputs, so it remains a separate
comparison. Decode still trails its measured rates. A separate
shared-expert fusion removed 80 dispatches but failed to reduce
whole-model step time. Keep the existing shared expert path.

For a short-output control, replay the 8, 16, 24, 31, 32 and 74
token prefixes with eight greedy outputs in three alternating server
pairs. All 36 responses matched by text digest. Median first text
fell from 157 to 129 ms at 31 inputs and rose from 223 to 236 ms at
74 inputs. This first-use result includes the transition to the
grouped path. The direct 74-row measurements above were steady.

## Shared MLX4 expert on M2 Pro

Use the full 40-layer Qwen3.6-35B-A3B-4bit checkpoint above with
Go 1.27.5 and parent `0a9d6c9d2`. For one row, project the shared
expert in a ninth slot beside the eight selected experts. The routed
banks store BF16 parameters before each group of codes. The shared
weights store them after the row's codes. Read both layouts in place.
Normalize the eight router weights as before and add the independently
gated ninth result last. This also applies to the single final query
of longer prefills. Wider expert batches keep their existing kernels.

### Dispatch and numerical checks

After the 508-token report, profile ten greedy steps and inspect
the last seven. The parent recorded 892 events per step. Computing
the shared sigmoid inside the projection reduced this to 692 but
reserved 16 KiB of staging per threadgroup. A separate scalar dispatch
can overlap the gate and up projections and reserves the storage only
once per layer. This version recorded 732 events.

For each of five repetitions, prefill again, then time 128 StepInto
calls forcing IDs 212 through 339. Include a copy of the complete
FP32 logit row into a running digest every 32 steps. Median wall
time was 1.870 s on the parent, 2.161 s with the embedded sigmoid
and 1.749 s with the separate scalar. The parent and final digest
matched including all IDs from four additional 128-output greedy
generations. The seven-prefix check above including length one also
matched on all five repetitions. Median direct prefill at 31 inputs
was 118.1 versus 118.0 ms. These measurements establish a decode
gain. They provide no evidence of a large multi-row prefill gain.

Run the analytic gated residual test and the trained-model dispatch
test on M2 Pro with the local checkpoint directory in MODEL.

```sh
go test ./backend/metal -run 'MLX4SharedMoE|SharedExpertAdd' -count=1
GOAI_TEST_MLX_QWEN36_35B="$MODEL" go test ./cmd/gollama -run TestMLXQwen36ExpertPrefill -count=1
```

### Paired serving results

Repeat the 128-output serving protocol above in six fresh process
pairs, alternating order. All 36 timed responses matched the parent
by text digest with identical input IDs and zero cached tokens.
Decode improved in all 18 pairs. Medians exclude the warmup request.

| Input | Parent tok/s | Revised tok/s | Parent elapsed s | Revised elapsed s |
|---|---:|---:|---:|---:|
| 74 | 68.84 | 73.95 | 2.067 | 1.939 |
| 508 | 68.06 | 72.87 | 2.633 | 2.508 |
| 2492 | 65.95 | 70.58 | 5.219 | 5.089 |

### Fresh oMLX 0.8.7 comparison

Repeat the 64-output protocol under [Serving the same weights](#serving-the-same-weights)
with the revised GoAI build and oMLX. Alternate process order in
four pairs, starting with GoAI. Each server handles the seven cases
in table order after warmup. The first 74-token case and its repeat
are both uncached. Times are median seconds.

| Input | GoAI first | oMLX first | GoAI tok/s | oMLX tok/s | GoAI total | oMLX total |
|---|---:|---:|---:|---:|---:|---:|
| 74 first | 0.224 | 0.362 | 73.56 | 74.82 | 1.081 | 1.204 |
| 74 repeat | 0.196 | 0.339 | 73.47 | 74.77 | 1.054 | 1.181 |
| 136 | 0.287 | 0.443 | 73.88 | 74.67 | 1.139 | 1.287 |
| 198 | 0.368 | 0.563 | 73.13 | 74.14 | 1.230 | 1.413 |
| 260 | 0.469 | 0.675 | 73.54 | 74.38 | 1.326 | 1.522 |
| 508 | 0.761 | 1.074 | 73.14 | 73.79 | 1.622 | 1.929 |
| 2492 | 3.292 | 5.227 | 70.78 | 71.21 | 4.181 | 6.112 |

GoAI completed all 28 paired requests sooner. oMLX maintained
higher median decode throughput at every length. The engines
produced identical text in 20 pairs and differed at 198 and 2492
inputs as in the earlier run. Those two cases compare different
generated histories. The forced-ID comparison above isolates the
GoAI change from that effect.

## Short MLX4 expert tiles on M2 Pro

Compare parent `ffdeccd9c` with the revised Metal kernel on the same
Qwen3.6-35B-A3B-4bit checkpoint and 19-core M2 Pro using Go 1.27.5.
For each grouped expert tile of one to eight tokens, compute the
transposed product W × Xᵀ. Each SIMD lane unpacks adjacent K values
from one byte into FP32 registers. Each group handles 16 channels
independently. Gate and up gather input rows. Down reads grouped
activations. Write the result back in the original token order within
the tile. Larger tiles still share staged weights across SIMD groups.

Use the 508-token report above and take prefixes in table order.
Time StepNLastInto and force four more report tokens outside the
timer. Digest all five FP32 vocabulary rows per case. Run five
sweeps per build and take median milliseconds after the first sweep.
All 45 prefix and continuation digests matched across builds.

| Inputs | Parent | Direct X × Wᵀ | Direct W × Xᵀ |
|---|---:|---:|---:|
| 24 | 94.8 | 95.0 | 94.8 |
| 31 | 118.7 | 118.9 | 118.5 |
| 32 | 126.8 | 119.9 | 114.2 |
| 48 | 151.7 | 144.6 | 138.7 |
| 74 | 191.7 | 183.8 | 177.9 |
| 128 | 258.8 | 250.2 | 244.3 |
| 198 | 363.7 | 355.8 | 348.7 |
| 256 | 428.1 | 422.0 | 417.8 |
| 504 | 769.7 | 771.2 | 764.3 |

The first two widths use indexed experts. Extending direct loads
to 16- and 32-row tiles raised the 504-token median to 812.3 ms.
Forcing a maximum tile size of eight on prompts up to 256 inputs
reduced the 32-token median to 111.6 ms but raised the 256-token
median to 437.6 ms. Keep the existing tile planner. Check both
partial and larger tiles against dequantized CPU weights with
`go test ./backend/metal -run '^TestMetalMLX4Experts$' -count=1`.

For serving, launch four pairs in alternating order with one slot,
4096 context, 512 prefill, FP16 KV, speculation off and reuse off.
Warm each process with seven inputs and 32 greedy outputs. Request
eight greedy outputs for each report prefix below in table order.
All 72 timed responses matched by text digest for identical input
IDs and zero cached tokens. Median time to first text in milliseconds
improved in every pair from 48 through 256 inputs. The direct gain
at 32 inputs did not carry over to HTTP.

| Inputs | Parent first text | Revised first text |
|---|---:|---:|
| 31 | 129.0 | 128.7 |
| 32 first | 129.0 | 128.8 |
| 32 repeat | 128.9 | 128.7 |
| 48 | 190.9 | 174.8 |
| 74 | 196.4 | 181.7 |
| 128 | 265.7 | 250.4 |
| 198 | 367.6 | 354.2 |
| 256 | 428.7 | 418.3 |
| 504 | 777.6 | 775.1 |

Two earlier decode experiments on the same parent were discarded.
For the 128-step forced history above, vectorizing the FP32 router
took 1.748 s versus 1.742 s. Writing the next convolution history
during preparation cut the event count from 732 to 672 but still
took 1.742 s. Both matched the original digest.

## Packed Qwen router on M2 Pro

Use parent `fb54d4ab2`, Go 1.27.5 and the full Qwen3.6-35B-A3B-4bit
model above. The MLX loader expands 8-bit router groups into FP32.
The 40 routers each have 256 experts and 2048 input features, so
reading every weight once takes 80 MiB per decode step. The optional
single-row representation stores two FP32 parameters and 64 byte
codes per group, or 22.5 MiB across the model. Keeping FP32 for
prefill and fallback increases retained weight storage by 22.5 MiB.

Inspect the range of the original byte codes in the 327,680 router
groups. In 265,286 groups the maximum minus minimum is 255, and in
62,394 it is 254. Try these two divisors on the FP32 range. Reject
the packed matrix if any weight fails bitwise reconstruction.
The product of a byte and the accepted step is
exact in FP32. Keep the 128 partial sums and shuffle order of the
original narrow matrix-vector kernel. One threadgroup owns one
expert. Test exact projection outputs and all 40 trained dispatches.

```sh
go test ./nlp/gpu ./backend/metal -run 'TestPack(ed)?Router$' -count=1
GOAI_TEST_MLX_QWEN36_35B="$MODEL" go test ./cmd/gollama -run TestMLXQwen36ExpertPrefill -count=1
```

To measure packing alone, load only the 40 MLX router matrices
and benchmark one full pass over them after loading. The reference
packer sorts each 64-value group and tries the smallest positive
spacing. Compare every packed word with the reference before
timing. Both produced identical bytes. Median time across three
Go benchmark runs fell from 594 to 52 ms. This excludes upload,
checkpoint I/O and GPU compilation.

Repeat the [fixed-history protocol](#dispatch-and-numerical-checks).
Median summed router timestamps over the last seven profiled steps
fell from 0.686 to 0.398 ms. A transposed FP32 control took 0.650 ms.
Compare unprofiled wall time separately. For 128 forced steps the
median of five runs was 1.738 s on the parent, 1.755 s transposed
and 1.699 s packed. The digests of the sampled full FP32 vocabulary
rows and greedy IDs matched, as did the seven-prefix sweep.

### Packed router serving comparison

Use six alternating fresh pairs, 128 greedy outputs and the
[paired serving setup](#paired-serving-results). All 36 timed
responses matched the parent by text digest. Decode improved in 17
of 18 pairs. Median process launch to readiness rose from 10.94
to 11.04 seconds. Median total request time at 2492 inputs rose
slightly as the first text arrived 22 ms later.

| Inputs | Parent tok/s | Packed tok/s | Parent total s | Packed total s |
|---|---:|---:|---:|---:|
| 74 | 73.47 | 74.76 | 1.951 | 1.914 |
| 508 | 72.85 | 73.89 | 2.509 | 2.483 |
| 2492 | 70.07 | 70.89 | 5.109 | 5.115 |

For a fresh comparison with oMLX 0.8.7, repeat the
[64-output protocol](#serving-the-same-weights) in four alternating pairs.
Confirm identical input IDs and zero reused tokens. Medians follow.

| Inputs | GoAI tok/s | oMLX tok/s | GoAI total s | oMLX total s |
|---|---:|---:|---:|---:|
| 74 first | 74.34 | 74.85 | 1.065 | 1.199 |
| 74 repeat | 74.42 | 74.70 | 1.027 | 1.181 |
| 136 | 75.02 | 74.65 | 1.112 | 1.287 |
| 198 | 74.18 | 74.14 | 1.203 | 1.413 |
| 260 | 74.57 | 74.33 | 1.304 | 1.522 |
| 508 | 74.20 | 73.77 | 1.606 | 1.928 |
| 2492 | 71.31 | 71.31 | 4.197 | 6.114 |

GoAI decoded faster in 19 of 28 pairs and completed 27 sooner.
The first 74-token request in the first GoAI launch took 1.052 s
to first text and 1.901 s total. Keep that outlier in the sample.
The two engines matched text in 20 pairs and differed at 198 and
2492 inputs. Small differences in decode rates warrant caution.
In a separate four-pair run with the slower sorting packer and
identical packed bytes, GoAI won 20 decode comparisons and all
28 total times. Both runs favored oMLX decode at 74 inputs.

## First differing Qwen3.6 server tokens

Replayed the two unmatched 64-output requests from the
[packed router comparison](#packed-router-serving-comparison) on
`eec0589a4`. Use the same Qwen3.6-35B-A3B-4bit shards, oMLX 0.8.7,
Go 1.27.5, 4096 context, one slot and no prompt reuse or speculation.
Use three and forty report blocks respectively. Check the SHA-256
of the little-endian 32-bit prompt IDs before running the model.

Capture output IDs at `Request.append_output_token` in the local
oMLX scheduler. In a separate process, also observe the last logit
row returned by `VLMModelAdapter.__call__`. Align the 64 consecutive
argmax IDs with the request's emitted IDs. Both runs reproduced the
original text hashes. Reading scores synchronizes the GPU, so exclude
these runs from performance measurements.

For GoAI, submit the prompts through the serving engine and replay
the greedy IDs through a sampler that records each vocabulary row.
For the reference, use the bundled mlx-lm with `set_dtype(mx.float32)`
on floating parameters, keeping the quantized codes. Start with an
empty prompt cache per request, prefill the whole prompt, then feed
one GoAI ID per step. Check that the reference itself picks every
forced ID before using the history as a greedy regression fixture.

The scores below are raw logits at the first disagreement, with
one-based output positions. Each score pair uses the same prefix.

| Inputs | Position | Candidate | ID | GoAI | oMLX server | FP32 mlx-lm |
|---:|---:|---|---:|---:|---:|---:|
| 198 | 39 | ` Data` | 2791 | 24.0732 | 24.000 | 24.0076 |
| 198 | 39 | ` Metrics` | 52369 | 23.6319 | 24.375 | 23.8458 |
| 2492 | 44 | ` many` | 1599 | 21.7559 | 21.250 | 21.7076 |
| 2492 | 44 | ` exchanging` | 75743 | 21.3373 | 21.625 | 21.3874 |

GoAI and the widened reference agreed on all 128 winners. The
server chose the reference runner-up at both divergences. Neither
was an exact tie. Across the 128 full-vocabulary rows, 126 met
both prior thresholds of cosine at least 0.995 and softmax total
variation at most 0.10. Maximum TV was 0.06414. Output 12 at 198
inputs missed the cosine threshold at 0.99054 with TV 0.00179.
Output 49 at 2492 inputs had cosine 0.97649 and TV 0.000022.
The regression test checks finite scores and greedy winners.
These results leave the two distribution differences unresolved.

### Varying the reference prefill

On the long prompt, native-precision mlx-lm with one prefill call
first differed from GoAI at output 36. Holding back the last prompt
token and processing the preceding 2491 IDs in one call gave the
same first difference. Splitting those IDs into chunks of at most
736 or 2048 tokens reproduced all 64 oMLX server IDs. On the short
prompt, both a single pass and a 197-plus-one split reproduced
GoAI. A direct native model call alone would therefore have
misidentified the server's first difference.

### Isolating the server prefill path

The memory guard chose different widths between initial trials.
Repeat with a fresh local oMLX process per variant and set
`SchedulerConfig.prefill_step_size` to 256 before scheduler creation.
Use a seven-input warmup, then the short and long requests. Verify
the adapter sees 197 rows for the short prefill and nine batches
of 256 followed by 187 for the long one. The final prompt token
runs separately. Confirm zero cached tokens and compare all 64
emitted IDs per case. Change only the named option per process.

| oMLX configuration | 198 inputs | 2492 inputs |
|---|---|---|
| Control | Original server IDs | Original server IDs |
| Skip fused routed-expert decode | Original server IDs | Original server IDs |
| Skip fused top-k routing and its dependent expert fusion | Original server IDs | Original server IDs |
| Raise Gated DeltaNet prefill minimum from 64 to 4096 | GoAI IDs | Native single-pass mlx-lm IDs |

For the last trial, set `omlx.patches.qwen35_gdn_chunked._MIN_T`
in the benchmark process before applying the prefill patch. Check
the active threshold in the server log. The optimized Gated DeltaNet
prefill changed both completions at fixed widths. Bypassing it
resolved the short disagreement and moved the long one to output
36. This establishes sensitivity to the reference execution path.
It does not establish a defect in either implementation.

Run both trained-model replay tests with local checkpoint directories.

```sh
GOAI_TEST_MLX_QWEN35_9B="$MODEL9" GOAI_TEST_MLX_QWEN36_35B="$MODEL35" \
  go test ./cmd/gollama -run '^TestMLXQwen3(5|6)ReportParity$' -count=1 -v
```

## Qwen3.6 router sensitivity on M2 Pro

The [server audit](#first-differing-qwen36-server-tokens) left two
cosine misses at `978a42847`. Both predictions were confident.
At output 12 after 198 inputs, GoAI assigned 0.99476 probability to
ID 1847. At output 49 after 2492 inputs it assigned 0.99999 to ID 348.
Subtracting the mean of each logit row gave cosine 0.98721 and
0.93326 respectively. A uniform logit offset cannot explain the misses.

### Trace the first expert change

Use the same 40-layer checkpoint and the same 64 forced IDs per
prompt. In a diagnostic build, copy the 256 FP32 router scores just
after each single-row projection into a separate device buffer, with
a barrier before and after the copy. Read them after the stream ends.
Align 40 layers with each emitted token and exclude unexecuted
lookahead work. In the bundled mlx-lm reference, retain the final
row of each 2048-to-256 router projection per step. Check that tracing
leaves both runs' full logit arrays byte-identical to their respective
untraced baselines.

Compare the sets of eight largest scores at each layer. Across
5120 layer-token pairs, 408 sets differed. On each failing token
find the first layer whose set differs. Layers and experts are
zero-based. Output positions are one-based.

| Inputs | Output | Layer | GoAI eighth / ninth | GoAI gap | FP32 eighth / ninth | FP32 gap |
|---|---:|---:|---|---:|---|---:|
| 198 | 12 | 8 | 194 / 3 | 0.000419 | 3 / 194 | 0.000114 |
| 2492 | 49 | 9 | 54 / 146 | 0.002905 | 146 / 54 | 0.006458 |

In a second GoAI replay, replace just that layer's router row at
that step with a copy of its original scores with ranks eight and
nine exchanged. This changes one selected expert while preserving
the ordered top-eight scores. Run all subsequent computations
normally. Verify the preceding vocabulary rows are identical.

| Inputs | Differing layers on that token, before → after | Cosine, before → after |
|---|---:|---:|
| 198 | 23 → 5 | 0.990539 → 0.996413 |
| 2492 | 16 → 14 | 0.976490 → 0.998407 |

Both interventions passed the original cosine and TV limits on all
64 rows in their respective runs. The swaps use reference knowledge
and are diagnostic only. A different expert set alone does not
prove that the router kernel made an error.

### Separate cache precision from projection precision

Keep the original FP32 comparison. Independently round the keys and
values passed to each mlx-lm attention cache to binary16 and back to
FP32. This approximates storage rounding while keeping attention math
in FP32. Also test a 512-token chunk limit and hold back the final
prompt token for the first decode call. The actual widths are
197 + 1 and 512 + 512 + 512 + 512 + 443 + 1.

| Inputs | Reference | GoAI cosine on flagged row | Differing expert sets over 64 steps |
|---|---|---:|---:|
| 198 | Full FP32 | 0.990539 | 210 |
| 198 | Rounded KV | 0.999970 | 13 |
| 2492 | Full FP32 | 0.976490 | 198 |
| 2492 | Rounded KV | 0.971187 | 210 |

With the split and rounded reference, the short prompt passed every
row with minimum cosine 0.998906 and maximum TV 0.016884. The long
prompt still missed output 49 at 0.973017. In a separate GoAI
experiment, extend the MLX4 FP32 dense projection kernel to 256–512
rows including merged prefill. Confirm the wide dispatch runs.
On the long prompt, this reduced expert-set differences against
the split and rounded reference from 204 to 53. Minimum cosine
rose to 0.998596 and maximum TV fell to 0.020963. All 64 winners
agreed. This changes several projections together and does not
identify a unique arithmetic operation responsible for the change.

Keep the production dispatch. In a same-binary screen the last warm
2492-input replay with 64 outputs took 4.38 seconds with all wide
projections in FP32 versus 4.27 seconds on the original path.
Widening only 8192-output projections changed a greedy winner.
These are exploratory timings with tracing enabled.

As a dense control, export the 508-token Qwen3.5-9B-4bit report
through the same scheduler fixture and replay with the bundled
FP32 mlx-lm. All 32 winners matched. Minimum cosine was 0.999997
and maximum TV was 0.002034. Run the models in separate processes
to release the first checkpoint before the next memory admission
check. See [full vocabulary replay](inference-correctness.md#replay-full-mlx-vocabulary-rows).

## Partial MLX4 prefill chunks on M2 Pro

Compare against `5e270f739` with Qwen3.6-35B-A3B-4bit, Go 1.27.5,
19 GPU cores and 32 GiB. With 512-row chunks, 1024 input tokens
leave 512 + 511 cache rows and one token for sampling. At 1025
inputs, both chunks are full and already share a pass. At 1024
the old scheduler rereads many of the same expert weights for a
separate 511-row pass.

Extend only the grouped expert projections across the final partial
chunk. Keep attention, DeltaNet, router and shared expert calls at
their existing widths. In particular, tails of 32–255 rows use
their ordinary FP32 dense projection path. Require a resident MLX4
bank, grouped Metal support, a lone foreground prompt and room
within the configured pass budget. Preserve all earlier checkpoint
stops, the final sampling token and the quiet period after concurrent
requests. A new request may wait for the extra rows in this pass.

### Finding the pass limit

Use the report prefixes below with context 4096, one slot, reuse
and speculation off. In a diagnostic build, alternate the partial
chunk policy on each request, reversing order on each sweep. Time
submission through the first token. Force IDs 271, 16, 13 and 220
and hash all four complete FP32 vocabulary rows outside the timer.
Use five sweeps and discard the first for timing. All 180 requests
matched by digest for their respective lengths.

| Input | Separate tail ms | Shared pass ms | Faster pairs out of four |
|---|---:|---:|---:|
| 544 | 823.8 | 823.2 | 3 |
| 545 | 818.1 | 775.4 | 4 |
| 561 | 847.0 | 793.7 | 4 |
| 577 | 861.6 | 806.4 | 4 |
| 641 | 941.8 | 878.8 | 4 |
| 705 | 1022.9 | 957.5 | 4 |
| 768 | 1100.8 | 1036.0 | 4 |
| 769 | 1115.4 | 1044.0 | 4 |
| 897 | 1284.7 | 1209.1 | 4 |
| 1024 | 1455.8 | 1379.0 | 4 |
| 1025 | 1320.3 | 1320.9 | 1 |
| 1089 | 1481.2 | 1428.1 | 4 |
| 1280 | 1728.2 | 1704.1 | 4 |
| 1281 | 1737.9 | 1701.8 | 3 |
| 1536 | 2082.6 | 2086.1 | 2 |
| 1601 | 2124.6 | 2103.7 | 3 |
| 1792 | 2367.7 | 2386.3 | 0 |
| 1985 | 2631.3 | 2674.8 | 0 |

At 544 and 1025 inputs both arms use the same path. The exploratory
policy also accepted the four longest cases. Cap passes containing
a partial chunk at 1280 cache rows because the gain became unreliable
beyond that point. Full chunks retain the existing pass limit.

### Fresh server validation

Use the first N token IDs of the forty-block report, 512 prefill
rows, a 2048-row merge budget, one slot and context 4096. Disable
calibration, speculation and prompt reuse. Alternate process order
in four pairs, warming each launch with seven inputs and 32 outputs.
Request eight greedy outputs at each length in table order. Verify
identical prompt IDs, zero cached tokens and matching response hashes
across all 96 timed requests. Median milliseconds to first text follow.

| Inputs | Parent | Revised | Partial chunk merged |
|---|---:|---:|:---:|
| 544 | 854.9 | 852.5 | No |
| 545 | 819.4 | 775.0 | Yes |
| 641 | 941.3 | 878.3 | Yes |
| 768 | 1099.1 | 1034.1 | Yes |
| 769 | 1114.1 | 1036.5 | Yes |
| 897 | 1283.1 | 1202.2 | Yes |
| 1024 | 1447.3 | 1374.9 | Yes |
| 1025 | 1317.2 | 1321.2 | No |
| 1089 | 1474.3 | 1426.8 | Yes |
| 1281 | 1732.9 | 1681.2 | Yes |
| 1282 | 1756.8 | 1760.9 | No |
| 1792 | 2363.0 | 2364.7 | No |

All 32 pairs using the new path improved. The remaining 16 used
the original scheduling policy. At 1024 inputs the 1025-input case
is still faster. Sharing routed weights addresses only part of
the difference between a 511-row and 512-row projection.

For independent verification, compare separate and merged passes
on the full checkpoint at five additional synthetic lengths, including
the 255/256-row transition. Compare the entire vocabulary for each
of two continuation tokens. Run the scheduler boundary tests as well.

```sh
GOAI_TEST_MLX_QWEN36_35B="$MODEL35" go test ./nlp/gpu -count=1 -run 'MergedPrefill|MergedExpert|MLX4Merge'
```

## Partial activation packs on M2 Pro

After the [scheduler change](#partial-mlx4-prefill-chunks-on-m2-pro)
at `9c8f77428`, 1024 inputs still required more time than 1025.
The sampling token leaves a final chunk of 511 or 512 cache rows.
At 511, a narrow MLX4 projection split the work into 16 pieces and
ran a pack and product for each. The revised path packs once and
dispatches all 64-row slices together. Only the internal activation
buffer is padded. Its stride rounds up to a multiple of eight
eight-row tiles. Logical dimensions still bound loads and stores.

Apply this to direct MLX4 products with 129–511 rows, 512–4095
outputs and at most 16384 input features in multiples of 256.
Existing FP32 overrides take precedence. At the maximum padded
shape the scratch buffer uses 16 MiB. Keep the existing dispatch
for narrow 512-row products. Forcing the half-activation path there
changed the output in all five narrow shapes of the initial screen.
Also keep the existing alignment check for 4096 or more outputs.
For example, padding 129 rows to 192 at 4096 inputs and 12288
outputs took about 31% longer than the original split.

### Projection measurements

On the 19-core M2 Pro with Go 1.27.5, generate uniform FP32 inputs
and weights in [-0.5, 0.5) from Go PCG seeds 2500 and 512. Quantize
weights to MLX4. Use a Metal profiling recorder with the decoder's
scratch policy. Compare all live outputs after warmup. Then alternate
the original and candidate dispatch in six pairs per shape. Report
median command microseconds and median paired speedup.

| Rows | Inputs | Outputs | Parent µs | Revised µs | Speedup |
|---:|---:|---:|---:|---:|---:|
| 257 | 2048 | 512 | 537.5 | 275.0 | 1.96× |
| 511 | 256 | 512 | 576.0 | 133.5 | 4.37× |
| 511 | 512 | 2048 | 1468.5 | 668.5 | 2.18× |
| 511 | 2048 | 512 | 566.0 | 234.0 | 2.40× |
| 511 | 2048 | 2048 | 1381.5 | 797.5 | 1.73× |
| 511 | 4096 | 2048 | 2573.5 | 1578.5 | 1.63× |

Across 17 matrix shapes at 129, 191, 257, 288, 320, 333, 384, 443,
449, 480, 511 and 512 rows, all 204 output comparisons matched.
Among the 143 affected cases the median paired speedup across
shapes was 1.63×. Verify dispatch counts, exact independent slice
outputs and guard rows on M2 Pro with
`go test ./backend/metal -run '^TestMLX4SharedActivationPack$' -count=1`.

### Partial pack serving results

Use the report prefixes, one slot, context 4096, 512 prefill rows,
calibration off, speculation off and no prompt reuse. For the 35B
model, alternate both dispatch policies in one binary in five sweeps
over 129, 130, 198, 256, 257, 258, 289, 334, 385, 444, 450, 481,
512, 513, 769, 1024, 1025 and 2492 input tokens. Reverse order
on each sweep. Hash the entire vocabulary at each of four forced
positions with IDs 271, 16, 13 and 220. All 180 request digests
matched at their respective lengths. After the first sweep, median
time to first token at 512 inputs fell from 767 to 690 ms.

Now alternate fresh server processes in four pairs per model.
Use the same lengths for Qwen3.6-35B-A3B-4bit. For Qwen3.5-9B-4bit
use 129, 130, 198, 257, 334, 444, 512, 513 and 1024. Warm each
launch with seven inputs and 32 outputs. Generate eight greedy
outputs per timed request. All 216 responses matched by text
digest with identical prompt IDs and zero cached tokens. Selected
median times to first text in milliseconds follow.

| Model | Input tokens | Parent | Revised |
|---|---:|---:|---:|
| 35B | 256 | 417.7 | 418.3 |
| 35B | 257 | 429.2 | 396.9 |
| 35B | 334 | 550.1 | 506.3 |
| 35B | 385 | 591.9 | 540.0 |
| 35B | 444 | 668.5 | 609.6 |
| 35B | 512 | 755.9 | 688.5 |
| 35B | 513 | 706.3 | 706.0 |
| 35B | 769 | 1036.6 | 1007.8 |
| 35B | 1024 | 1379.2 | 1309.5 |
| 35B | 1025 | 1316.0 | 1316.3 |
| 35B | 2492 | 3295.2 | 3244.8 |
| 9B | 257 | 693.8 | 689.1 |
| 9B | 444 | 1189.3 | 1180.1 |
| 9B | 512 | 1358.2 | 1346.8 |
| 9B | 513 | 1349.8 | 1351.0 |
| 9B | 1024 | 2676.9 | 2667.6 |

On the 35B model, 47 of 48 affected pairs improved. The 256-input
control still uses FP32 for eligible dense products. At 513 and
1025 inputs the sampling token leaves complete 512-row chunks, so
the narrow projections retain the existing fallback. The dense 9B
model saw gains below 1% at the measured lengths.

## Wide MLX4 projections on M2 Pro

Use parent `279f85aef`, Go 1.27.5, 19 GPU cores and the same MLX
checkpoints as above. The dense Qwen3.5-9B-4bit model has a 4096-wide
residual stream and 12288 intermediate features. At 507 rows,
`ProfileMetalStepN` recorded 197 short MLX4 projections totaling
1213 ms and 197 activation packs totaling 17 ms. The command took
1309 ms with 729 recorded events, no overflow and 24 omitted MPS
operations. GPU events can overlap. Use unprofiled request latency
to judge the change.

A SIMD group now computes two eight-channel blocks for 64 tokens,
reusing each activation in both products. Keep the half operands
and FP32 accumulation order. Use this grid only for shared packs
with at least three slices, 2048–16384 inputs divisible by 256
and at least 4096 outputs divisible by 16. A 64-row product with
4096 inputs and outputs took 428 µs on the original grid and
475 µs with two channel blocks, so small grids stay unchanged.

Where a prompt leaves an incomplete slice outside the existing
shared pack, process the complete 64-row slices in one pass and
the remaining rows in a second pass. In the first trial, remainders
of 9, 10, 17 or 18 rows could select a scalar dot product. This
changed 26 of 162 matrix comparisons. Keeping the matrix reduction
for the remainder restored agreement for all 162.

### Matrix and scheduler measurements

Use the [projection measurement method](#projection-measurements)
with four alternating pairs at each of 27 widths per shape.
Cross 2048 inputs with 4096 and 8192 outputs, 4096 inputs with
4096, 8192 and 12288 outputs, and 12288 inputs with 4096 outputs.
Include the four sensitive remainders after 256 rows. For 4096
inputs and 12288 outputs, the GPU command medians were as follows.

| Rows | Parent µs | Revised µs | Parent dispatches | Revised dispatches |
|---|---:|---:|---:|---:|
| 198 | 3763.5 | 3539.0 | 8 | 4 |
| 257 | 4930.5 | 4580.5 | 10 | 4 |
| 265 | 5059.0 | 4706.5 | 10 | 4 |
| 449 | 8442.5 | 7708.0 | 16 | 4 |
| 507 | 8972.0 | 8549.5 | 2 | 2 |
| 512 | 8966.0 | 8551.0 | 2 | 2 |

Run the 9B scheduler with one slot, context 4096, reuse and
speculation off. Alternate dispatch in a single process at 193,
198, 257, 258, 266, 275, 334, 444, 450, 481, 508, 513 and 1024
inputs from the sixty-block report. Reverse the order on each of
four sweeps. Force IDs 271, 16, 13 and 220 and compare all four
FP32 vocabulary rows per request. All 104 request digests matched.
After the first sweep the new path reached the first token sooner
in 39 of 39 pairs. At 481 inputs the median fell from 1356 to
1234 ms. At 508 it fell from 1348 to 1293 ms.

### Wide projection serving results

Alternate four pairs of fresh processes per model. Keep the same
one-slot settings and use prefixes of the forty-block report at
129, 185, 193, 198, 257, 258, 266, 275, 334, 444, 450, 481, 508,
513 and 1024 tokens. Warm each process with seven inputs and 32
outputs, then request eight greedy outputs at each length. Check
zero cached tokens and identical input IDs. All 240 response
digests matched the parent. Selected medians in milliseconds to
first text follow.

| Inputs | 9B parent | 9B revised | 35B parent | 35B revised |
|---|---:|---:|---:|---:|
| 185 | 536.4 | 534.1 | 329.9 | 330.5 |
| 193 | 526.9 | 515.2 | 334.7 | 336.0 |
| 198 | 588.5 | 552.8 | 352.6 | 352.7 |
| 257 | 688.6 | 671.1 | 395.7 | 393.5 |
| 258 | 760.6 | 708.2 | 421.6 | 409.9 |
| 334 | 951.8 | 879.8 | 505.4 | 491.7 |
| 450 | 1288.4 | 1167.5 | 649.2 | 626.6 |
| 481 | 1348.5 | 1234.6 | 675.7 | 655.4 |
| 508 | 1345.9 | 1293.2 | 685.8 | 679.6 |
| 513 | 1350.5 | 1297.9 | 705.3 | 698.9 |
| 1024 | 2669.5 | 2559.5 | 1311.2 | 1298.0 |

The new path improved first text in all 52 affected 9B pairs
and all 44 affected 35B pairs. After reserving the sampling token,
the 185-input control leaves 184 rows. The 35B model keeps its
existing FP32 path below 256 grouped rows. Run the independent
slice comparisons and guard checks with
`go test ./backend/metal -run '^TestMLX4SharedActivationPack$' -count=1`.

### Dense 9B comparison with oMLX 0.8.7

Repeat the [same-weights serving protocol](#serving-the-same-weights)
with the 9B checkpoint in both engines, alternating fresh process
order in four pairs. Each launch handles the seven reports below
in order with 64 greedy outputs. All prompt IDs matched and no
request reused cached tokens. Median first text and total times
are seconds. Decode counts 63 intervals.

| Inputs | GoAI first | oMLX first | GoAI tok/s | oMLX tok/s | GoAI total | oMLX total |
|---|---:|---:|---:|---:|---:|---:|
| 74 first | 0.266 | 0.452 | 37.22 | 37.41 | 1.958 | 2.137 |
| 74 repeat | 0.252 | 0.450 | 37.19 | 37.42 | 1.947 | 2.135 |
| 136 | 0.419 | 0.684 | 37.32 | 37.42 | 2.108 | 2.368 |
| 198 | 0.553 | 0.929 | 37.11 | 37.24 | 2.250 | 2.621 |
| 260 | 0.709 | 1.174 | 37.18 | 37.35 | 2.404 | 2.861 |
| 508 | 1.294 | 2.021 | 37.14 | 37.21 | 2.990 | 3.715 |
| 2492 | 6.287 | 10.307 | 36.56 | 36.45 | 8.009 | 12.040 |

GoAI reached first text and finished sooner in all 28 pairs.
oMLX decoded faster in 24 pairs. The engines returned identical
text in 16 pairs and differed at 74 and 508 inputs. Those decode
rates include different token histories. Neither engine's speed
establishes numerical correctness.
A separate parent launch reproduced all seven revised GoAI text
digests, including the two lengths that differed from oMLX.

## Two-row MLX4 decode on M2 Pro

Compare parent `6b510bca8` with the revised recorder on a 19-core
M2 Pro, 32 GiB and Go 1.27.5. Use the same Qwen3.5-9B-4bit and
Qwen3.6-35B-A3B-4bit checkpoints as above. The single-row 9B
vocabulary head already read its 248320 × 4096 MLX4 matrix in about
2.95 ms, equivalent to 194 GB/s of encoded weights. Changing the
threadgroup size or combining residual addition with the projection
did not produce a reliable full-model gain.

With two active rows the parent packed activations into an eight-row
half-precision matrix tile. Instead, read each group of weight codes
and BF16 parameters once for both rows. A SIMD group computes four
channels for both inputs with separate FP32 sums. The two-row kernel
requires at least 512 inputs and outputs, input width divisible by
256, output width divisible by eight and an eight-byte aligned weight
offset. Keep the existing paths for other batch sizes and explicit
FP32 requests. This also applies to eligible two-row prompt chunks.

A separate experiment split the input dimension among SIMD groups.
It helped some matrices but changed the reduction order. Two variants
each changed a winner on the eight-stream 9B replay. The paired kernel
keeps the single-row dot-product order. Run
`go test ./backend/metal -run 'TestMLX4PairMatchesMatvec|TestMLX4ShortPrefill' -count=1`
to compare with the original FP32 matvec and the dequantized CPU
product, including guard rows and a value outside binary16 range.

### Paired projection correctness

Load each checkpoint once through the batched Metal decoder. Allocate
eight slots with a 1024-token context and an 8192-token paged pool.
Use two active sequences. Stream the first 96 IDs of the ten-block
report into one sequence and start the other at offset 13. At every
step feed the same IDs to the serial and paired paths and compare
both complete vocabulary rows. Use fresh sequences between runs.
The parent used half activations for eligible two-row products.
The revised model uses FP32 for those products.

| Model | Parent winners matching serial | Revised winners matching serial | Parent minimum cosine | Revised minimum cosine |
|---|---:|---:|---:|---:|
| Qwen3.5-9B | 192/192 | 192/192 | 0.99997933 | 0.99999996 |
| Qwen3.6-35B-A3B | 186/192 | 192/192 | 0.98843635 | 0.99945364 |

Also test the transition from prompt processing to paired decode.
The first prototype changed the second client's completion after
74 inputs on the 35B model. Serial GoAI and the bundled FP32
mlx-lm reference both reproduced the parent text. Two 73-row
cache spans had used a different projection path from standalone
prefill. Keep the existing FP32 and grouped expert path when both
cache-only spans have at least 32 rows and their total is below
256. Mixed batches containing decode rows retain their prior
prefill policy. The trained test runs the first branch beside
the second and checks all 64 reference winners.

```sh
GOAI_TEST_MLX_QWEN36_35B="$MODEL35" go test ./nlp/gpu -run '^TestMLX4PairedPromptDecode$' -count=1 -v
```

### Two-client serving protocol

Use one server at a time with two slots, context 4096 per client,
calibration off for GoAI, speculation off and no reuse. Warm each
launch with seven inputs and 16 outputs. At each of one, three and
eight report blocks, prepare Branch 0 and Branch 1 and release both
clients from one barrier. Verify the input IDs, zero cached tokens
and 64 greedy outputs per request. Measure per-client decode as
63 divided by the time from first to last text. Take the median
of the two rates for each run. Batch elapsed time ends when both
requests finish. Alternate fresh process order in four pairs per
model. Repeat separately with oMLX 0.8.7 and the same weights,
using its 23 GiB process limit. A different history can affect
measured throughput, so report text agreement separately.

### Paired serving results

The first four 35B pairs showed staggered first text in three
candidate batches. Repeat four more pairs in reverse order and keep
all eight. Use four pairs for 9B. The table shows median tokens/s
per client and elapsed seconds for the whole batch.

| Model | Inputs per client | Parent tok/s | Revised tok/s | Parent elapsed | Revised elapsed |
|---|---:|---:|---:|---:|---:|
| 9B | 74 | 23.56 | 29.44 | 3.152 | 2.605 |
| 9B | 198 | 23.45 | 29.36 | 3.728 | 3.175 |
| 9B | 508 | 23.47 | 29.25 | 5.223 | 4.685 |
| 35B | 74 | 41.57 | 47.05 | 2.071 | 1.668 |
| 35B | 198 | 41.40 | 46.80 | 2.092 | 1.902 |
| 35B | 508 | 40.90 | 46.19 | 2.862 | 2.685 |

All 144 timed responses matched by text digest across builds.
Both throughput and elapsed time improved in 12 of 12 dense
and 20 of 24 routed comparisons. In the four slower candidate
batches, the two clients saw first text more than 100 ms apart.
At 198 inputs this happened three times. Median elapsed time
over the first four pairs rose from 2.092 to 2.185 seconds at
that length. In the full eight pairs it fell to 1.902 seconds.
First-text skew above 100 ms occurred once on the parent. These
synchronized launches do not guarantee simultaneous admission.
The change can affect near-tied predictions on other histories.

The separate oMLX comparison used four alternating pairs on each
model. GoAI completed all 24 batches sooner. It decoded faster
in all 12 dense cases and one of 12 routed cases. Only 16 of 48
client pairs had matching text across engines. Both clients agreed
at 198 inputs on the dense model. For other lengths, account for
different token histories when interpreting rates.

| Model | Inputs per client | GoAI tok/s | oMLX tok/s | GoAI elapsed | oMLX elapsed |
|---|---:|---:|---:|---:|---:|
| 9B | 74 | 29.30 | 28.21 | 2.615 | 3.171 |
| 9B | 198 | 29.27 | 28.14 | 3.181 | 4.122 |
| 9B | 508 | 29.21 | 28.17 | 4.686 | 6.320 |
| 35B | 74 | 47.04 | 48.14 | 1.662 | 2.050 |
| 35B | 198 | 46.73 | 48.50 | 1.904 | 2.455 |
| 35B | 508 | 46.07 | 48.12 | 2.687 | 3.489 |

## Idle MLX4 prompt admission on M2 Pro

After the [paired decode change](#two-row-mlx4-decode-on-m2-pro),
several clients released from a common barrier still received first
text hundreds of milliseconds apart. Trace the scheduler submission
time, prefill step start, step duration and prompt and decode row
counts. Write the trace after each step to avoid blocking admission
on log output. Compare submission times within the server. Client
timestamps also include work in the client and HTTP handler.

On parent `4346c66a6` one pair of 198-token requests reached the
scheduler 23 µs apart. The first step began after 9 µs. The second
request then needed seven prompt steps interleaved with decoding.
At 508 inputs a separate request needed 16 steps. The diagnostic
processes started with about 10–14% GPU activity. Use these traces
to identify the scheduling decision and time the final builds
without tracing.

An idle multi-slot paged Metal decoder with resident Qwen MLX4
experts can now collect a second prompt until 500 µs after the
first submission. Require room for two 32-row groups and a first
prompt with at least 32 cache rows that fits in one prefill pass.
Skip preempted requests, draft and MTP requests, and active decode.
Keep normal admission and KV capacity checks. A second queued
request ends the wait even if more slots exist. Compact MLA retains
its existing full-slot target. Timers can wake late under load.
A lone eligible request pays this waiting cost even when no peer
arrives. Single-slot servers skip it.

### Arrival sweep

Use Go 1.27.5, the 19-core M2 Pro, the full Qwen3.6-35B-A3B-4bit
checkpoint, two slots, 4096 context per slot, 512 prefill rows and
32 prompt rows during decode. Turn calibration, prompt reuse and
speculation off. Warm each fresh process with seven inputs and
16 outputs. Send each Branch 0 report alone before the pairs.
Request 32 greedy outputs for all measured requests. For each
of 0, 250, 2000, 0 and 250 µs in order, send the one-, three-
and eight-block reports. Release two workers at a barrier and
ask the Branch 1 worker to sleep for the specified delay before
sending. Measure from the earlier client send to first text on
each stream and through the end of both requests. Start offsets
vary with thread scheduling. Keep every observation.

In an exploratory four-pair run, two pairs started with 10–13%
background GPU activity. At the requested 250 µs delay, first-text
skew exceeded 100 ms in 21 of 24 parent batches and none of the
candidate batches. Repeat separately with the final one-pass size
guard in four fresh alternating pairs. All eight launches in the
validation run had three consecutive 0% GPU samples before launch.
The table reports validation medians in seconds for the 250 µs
case, with eight batches per length per build. The median actual
client start separation over the three lengths was 566 µs on
the parent and 564 µs on the revision.

| Inputs each | Earlier text, parent | Earlier text, revised | Later text, parent | Later text, revised | Both done, parent | Both done, revised |
|---|---:|---:|---:|---:|---:|---:|
| 74 | 0.296 | 0.281 | 0.492 | 0.281 | 1.146 | 0.943 |
| 198 | 0.465 | 0.553 | 1.156 | 0.553 | 1.781 | 1.218 |
| 508 | 0.782 | 1.313 | 2.733 | 1.313 | 3.282 | 1.978 |

At 508 inputs the earlier response arrived 531 ms later when both
prompts shared prefill. The later response arrived 1420 ms sooner.
The median longest gap between consecutive text events fell from
134 to 22 ms. Across the three lengths, both requests finished
sooner in 22 of 24 comparisons. Skew over 100 ms fell from 20
batches to zero.

With no requested delay, skew over 100 ms occurred in two of 24
parent batches and zero revised batches. With 2 ms requested, all
12 batches per build exceeded that threshold. At that delay median
elapsed times at each length differed by at most 5 ms. Median first
text for a lone client changed from 228 to 226 ms, 356 to 357 ms
and 676 to 678 ms respectively. All 264 validation responses
matched by text digest for each input ID sequence, with zero cache
hits. Changing which prompts share a batch may still affect rounding
on other inputs.

Run `go test ./nlp/gpu -run '^TestPromptPeerWindow$' -count=10`
to check peer arrival, wakeups, cancellation, shutdown and skipped
waits against a virtual clock.

## Grouped MLX4 prefill during active decode

On Qwen3.6-35B-A3B-4bit, a prompt arriving during decode runs a
separate forward pass. The original early calibration probe only
covered decoders that could combine the two operations. In two runs
on M2 Pro, the parent measured only 256 mixed prompt rows at 402 and
408 ms. Both exceeded the 200 ms stall budget, leaving the 32-row
fallback. Measure a smaller grouped pass plus one decode before
standalone prefill consumes the startup budget. The planner still
requires a complete median within its budget to select 56 rows.

For the width sweep, use two slots with 8192 tokens each, no prompt
reuse and speculation disabled. Generate 32 greedy tokens from
`mlxReportPrompt` with 1, 3 or 8 blocks. On token three, submit the
same prompt with Branch 0 changed to Branch 1 for eight greedy tokens.
Read both streams independently. Time the late client's first token
and completion of both requests from token three. Record the longest
subsequent inter-token gap in the first stream.

Rotate 32, 40, 48, 56, 64, 80 and 112 rows by three positions between
three repetitions on one loaded model. At 508 tokens, the maximum
observed gaps for 56, 64, 80 and 112 rows were 188, 195, 224 and
266 ms. Choose 56 for measurement to leave more margin. Both streams'
combined token digest matched at each length across all 63 pairs.
Different grouping can still change rounding on other inputs.

For validation, launch parent `c835f1c59`, candidate, candidate and
parent in separate processes on the 19-core M2 Pro with Go 1.27.5.
Give `gpu.Calibrate` 20 seconds, pass the result to `MakePlan` and
use `plannedSchedulerConfig` with `gpu.NewBatchScheduler`. Repeat
each length three times per process without overriding chunk size.
The parent picked 32 twice. The candidate measured 165 and 171 ms
and picked 56 twice. Calibration took 13.3–14.4 s on the parent and
15.1–15.7 s on the candidate.

Medians in ms over six pairs per version, parent → candidate.

| Tokens per prompt | Late first token | Both finished | Longest active gap |
| ---: | ---: | ---: | ---: |
| 74 | 347 → 284.5 | 738 → 702.5 | 128.7 → 160.8 |
| 198 | 854 → 684 | 1204 → 1069 | 134.9 → 175.4 |
| 508 | 2165 → 1652.5 | 2389 → 1951.5 | 143.8 → 182.3 |

All 36 pairs reproduced their respective token digests. The largest
individual gap reached 199.934 ms. A median calibration target cannot
guarantee a maximum pause, particularly with more active streams.

These are direct API measurements under load. GPU utilization sampled
before opening the decoder was 19%, 94%, 94% and 94%. The API harness
omitted the optional utilization check and wrote no serving cache.
The CLI reported a busy GPU and kept 32 rows on both builds. Two
further sets of 60 checks found no quiet window. The follow-up below covers idle startup.

### Idle CLI calibration and HTTP replay

Compare `c835f1c59` and `93d7549fa` with the same model, host and Go
version. Build each CLI in a clean checkout. Use separate empty home
directories per revision and configuration. Before each calibration
wait for three consecutive one-second GPU samples at or below 5%.
All four starts recorded 0% before GPU work.

Run `gollama -m "$MODEL" --no-mmproj --no-cache-prompt --calibrate only`.
For the fixed configuration also pass `-np 2 -c 8192 --spec-type none`.
Check `goai_plan.calibration` for `fresh`, then serve with the same
home and settings, changing `only` to `auto`. Confirm `cache` and
`mixed_prompt_chunk` via `/props` at each launch. Both configurations
selected 32 rows on the parent and 56 on the merge. The merge measured
159 ms for the mixed step in both cases. Reported calibration time
changed from 13.21 to 16.69 s with fixed settings and 16.11 to 17.58 s
with automatic settings. Automatic planning chose eight slots in both
builds. Context limits during serving differed with available memory
(232640 and 223776 tokens respectively).

Warm each server with one 74-token request for eight tokens. Replay
the two clients above via streaming `/v1/completions`, starting the
second request on the third nonempty text event. Use temperature zero,
repeat penalty one and ignore EOS. Require the exact output token
counts and explicit zero cached prompt tokens in usage. Run parent,
merge, merge, parent for fixed settings and reverse the order for
automatic settings. Each launch runs three cycles of all lengths.
All 72 pairs reproduced both text digests for their input length.

Medians in ms from the third text event over six pairs per build.
The gap column measures the largest subsequent interval between
nonempty text events on the active stream in each pair.

| Settings | Tokens | Late first text | Both finished | Active gap |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 74 | 329.5 → 275.5 | 707 → 671 | 122 → 157 |
| Fixed | 198 | 821 → 640.5 | 1149 → 1010.5 | 130 → 164 |
| Fixed | 508 | 2073.5 → 1560 | 2279.5 → 1848.5 | 133 → 171 |
| Auto | 74 | 331 → 275 | 712.5 → 670.5 | 122 → 156 |
| Auto | 198 | 825 → 640 | 1120 → 976 | 130 → 164 |
| Auto | 508 | 2078.5 → 1559 | 2287 → 1847.5 | 134 → 171 |

For the concurrency check, reuse the automatic plans. Start two, four
or seven clients with distinct 74-token prompts (branches numbered
from zero), requesting 64 tokens each. As soon as every client has
received three text events, submit branch 9 with 508 input tokens for
eight tokens. Keep reading the earlier streams independently. Include
the entire gap overlapping submission and any gap starting before the
late client's first text. Take the largest over all active clients.

Launch merge, parent, parent, merge. Rotate the active counts each
cycle for three cycles per launch. Times below are medians in ms over
six batches per build, measured from submission of the late request.

| Active | Late first text | All finished | Largest gap |
| ---: | ---: | ---: | ---: |
| 2 | 2242.5 → 1666 | 3214.5 → 2769 | 142.3 → 179.9 |
| 4 | 2419.5 → 1783.5 | 3786 → 3328 | 152.4 → 190.9 |
| 7 | 2603.5 → 1904.5 | 4310 → 3875.5 | 162.5 → 200.5 |

Five of six seven-stream batches on the merge crossed 200 ms, peaking
at 200.806 ms. The calibration probe measures one active decode.
Combined text hashes varied at four and seven streams. On the second
launch of each build, per-client hashes localized variation to active
branches 1 or 2. Branch 2 varied on the parent and branch 1 varied on
the merge. The late request matched throughout that per-client replay.
The cause of the variation remains unresolved.

As a separate experiment, cap a 56-row mixed step at 48 or 52 rows
once more than four clients are decoding on this model. Run one
server per width in order 48, 52, 56 with the same automatic settings.
The two experimental builds calibrated fresh and the control used its
cache. All three plans selected 56 before applying the experimental
cap. Alternate five and seven active clients for three repetitions
each. At seven active clients the combined output digest matched in
all nine batches. Five active clients produced two different digests.

| Cap | Active | Median late first text (ms) | Median all finished (ms) | Maximum gap (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 48 | 5 | 1988 | 3647 | 181.94 |
| 52 | 5 | 1901 | 3585 | 188.35 |
| 56 | 5 | 1824 | 3517 | 194.29 |
| 48 | 7 | 2075 | 4032 | 188.66 |
| 52 | 7 | 1982 | 3969 | 195.90 |
| 56 | 7 | 1909 | 3887 | 201.60 |

Both caps reduced the worst pause at the cost of longer waits and
slower batch completion. Keep them experimental. A single launch per
width gives limited evidence for a fixed cutoff. A follow-up should
measure the mixed step near the admission limit and check intermediate
stream counts and longer contexts before changing the serving policy.

## Short MLX4 batches with three to seven prompts

Compare `0cb3ed3c4` with grouped expert prefill on the full
Qwen3.6-35B-A3B-4bit checkpoint above. Use Go 1.27.5 on the 19-core
M2 Pro with 32 GiB. Keep the 500 µs idle admission deadline measured
from submission. Instead of waking on the second prompt, estimate how
many prompts of the first one's size fit in the slots, row budget and
255-row projection limit. Keep a target of at least two. This estimate
only controls how soon to stop waiting. Dispatch uses the real spans.

### Isolate prefill from decode

Use the first three branches of the one-block report. Reserve the last
token of each 74-token input for sampling. Compare the three 73-row
cache spans processed separately, as two plus one, and together.
Feed the same 64 output histories back to all variants. Changing only
the decode width from three to four or seven after separate prefills
preserved the first three vocabulary rows at the first step. Changing
the prefill layout changed Branch 2 at output 33. At that step the
separate and paired layouts favored 314, while the parent three-way
batch favored 11. Independent FP32 MLX-LM favored 11 by 0.116 logits.

A prototype that enabled both grouped expert reads and FP32 dense
projections for three prompts ran in 334–335 ms versus 739 ms for the
parent but picked 314. Grouping just the experts took 319 ms in the
first warm trial and preserved token 11. These timings isolate the
prefill call. The HTTP comparison below includes scheduling.

Use grouped experts alone for three or more paged, cache-only spans
of at least 32 rows each and fewer than 256 total rows. Exclude active
decode rows. Keep the existing dense projection choice for each layout.
The changed expert reduction can still affect rounding and close
predictions. Run the independent reference fixtures with

```sh
GOAI_TEST_MLX_QWEN36_35B="$MODEL35" go test ./nlp/gpu -run '^TestMLX4(Three|Paired)PromptDecode$' -count=1 -v
go test ./backend/metal -run '^TestMLX4GroupedPromptF32$' -count=1 -v
```

### HTTP prompt groups

Use eight slots with 2048 tokens per client, calibration off, no
speculation, no prompt reuse and no vision projector. Launch parent,
revision, revision, parent from separate checkouts. Each launch began
after three one-second GPU samples at 0%. Warm with 37 inputs and
eight outputs. Use the first N tokens of the 74-token report, changing
the third token to 15 plus the zero-based client index. Use a barrier,
temperature zero, repetition penalty one and ignore EOS. Require the
requested output count and explicit zero cached prompt tokens in usage.

Run three cycles per launch. In the first cycle use the five affected
shapes in ascending client count, followed by two and four clients at
74 inputs. Rotate by two places per cycle. Measure from the earliest
send until all clients have received nonempty text and until all have
received their last text. Medians in ms over six batches per build.

| Clients | Inputs each | Outputs each | All started | All finished | Matching texts |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 74 | 64 | 614 → 348 | 2336 → 2099 | 14/18 |
| 4 | 57 | 8 | 762 → 347 | 956 → 564 | 22/24 |
| 5 | 47 | 8 | 889 → 356 | 1087 → 595 | 30/30 |
| 6 | 41 | 8 | 935 → 366 | 1163 → 629 | 36/36 |
| 7 | 37 | 8 | 1013 → 377 | 1255 → 662 | 42/42 |
| 2 | 74 | 8 | 281 → 282 | 429 → 430 | 12/12 |
| 4 | 74 | 8 | 1005 → 694 | 1172 → 860 | 24/24 |

Compare text hashes by client, launch and cycle. On the parent,
Branch 2 at three clients and Branch 3 at four clients with 57 inputs
each produced two different texts across repetitions. Every revised
client produced a single text per shape, also observed on the parent.
This does not establish determinism for arbitrary arrival schedules.
Four 74-token requests exceed the limit in one pass. Staggered
admission can still place a subset on the new path.

### Vocabulary checks

Force the parent history on both builds with all prompts of each
shape present from the start. Compare 248320 scores per row in FP64.
All 416 greedy winners matched. Two clients at 74 tokens and four
clients at 74 tokens matched bit for bit. Across all rows the minimum
cosine between builds was 0.994198 and maximum softmax total variation
was 0.042306.

Repeat with the FP32 MLX-LM bundled in oMLX 0.8.7. Every winner agreed
with both builds. Both missed the 0.995 cosine threshold at the same
five positions in the three-client batch, Branch 0 output 16 and
Branch 2 outputs 20, 43, 57 and 58. Parent and revision had minimum
cosines of 0.989228 and 0.988242 and maximum TV of 0.057250 and
0.060477. All other shapes cleared both distribution thresholds.

For a second reference, split off the last input token and round the
attention keys and values through FP16 before caching. Keep attention
math in FP32. Both GoAI builds then matched 414/416 winners. The
reference chose 314 at Branch 2 output 33 with three clients and
9403 at Branch 3 output 7 with four 57-token inputs. GoAI chose 11
and 42304 respectively. Both builds fell below 0.995 cosine on four
rows, the same positions as above except Branch 2 output 20. Minimum
cosine rose from 0.990183 to 0.990424 and maximum TV fell from 0.076418
to 0.065194. The two reference modes favor different predictions at
the same two positions that varied in the parent HTTP replay.

### Short batch comparison with oMLX

Use the same checkpoint and workload. Launch oMLX 0.8.7, GoAI, GoAI,
oMLX with the 23 GiB oMLX process guard, caching off and eight
concurrent requests. Before each request, decode the prompt IDs to
text and check that oMLX returns the same IDs from `/tokenize`. Send
text to oMLX and IDs to GoAI. Exclude token verification from the
timed interval. Require the exact requested counts and zero cached
tokens. Both measurements use nonempty streamed text events.

| Clients | Inputs | Outputs | All started, oMLX / GoAI ms | All finished, oMLX / GoAI ms | Matching texts |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 74 | 8 | 785 / 282 | 890 / 430 | 12/12 |
| 3 | 74 | 64 | 1603 / 350 | 2994 / 2104 | 16/18 |
| 4 | 57 | 8 | 1344 / 348 | 1503 / 566 | 0/24 |
| 4 | 74 | 8 | 1132 / 559 | 1428 / 751 | 24/24 |
| 5 | 47 | 8 | 1527 / 356 | 1715 / 596 | 0/30 |
| 6 | 41 | 8 | 1750 / 366 | 1978 / 628 | 0/36 |
| 7 | 37 | 8 | 1949 / 377 | 2198 / 662 | 0/42 |

GoAI finished sooner on all seven shapes. At four clients with
74-token prompts, all texts agreed and the median time to finish
fell by 47%. Across all shapes only 52 of 186 text digests agreed.
Different generated histories and streaming behavior limit the
comparison to end-to-end serving on these inputs.

## Idle admission across the MLX4 projection boundary

The 255-row cutoff selects a short projection kernel. At 256 rows
the resident MLX4 expert path can already group eight assignments
per expert on average. Ending admission at the smaller cutoff can
leave peers processing many small prompt chunks after decoding starts.

Compare `f5632be81` and the revised idle scheduler on the 19-core M2 Pro
with 32 GiB, Go 1.27.5 and Qwen3.6-35B-A3B-4bit. Estimate the number of
similar prompts using up to 512 rows, subject to the backend confirming
grouping, slot count and token budget. When the planner picks 256 rows
with a token budget of at least 512, count two passes for admission.
This only changes when an idle scheduler stops waiting within its
500 µs deadline. Each actual pass keeps its existing row limit.

### Fixed 512-row passes

Use the [short batch protocol](#http-prompt-groups) with eight output
tokens throughout. For inputs longer than 74 tokens use the first
four report IDs followed by three copies of IDs at zero-based offsets
4 through 65 and the remaining eight IDs, then truncate. Start with
3 × 161, 4 × 129, 5 × 97, 6 × 81, 7 × 74, 8 × 65, 4 × 74, 2 × 129
and 3 × 74. Rotate by two each cycle. Run parent, revision, revision,
parent with calibration off. Both scheduler variants described below
use the same rule with this 512-row configuration.

Medians in ms over six batches per build. From the earliest client
send, record when the first client sees text, when every client has
seen text and when every client has received its final text.

| Clients | Inputs | First started | All started | All finished |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 129 | 381 → 383 | 381 → 383 | 528 → 530 |
| 3 | 74 | 347 → 349 | 347 → 349 | 540 → 542 |
| 3 | 161 | 609 → 638 | 881 → 638 | 1040 → 833 |
| 4 | 74 | 454 → 424 | 686 → 424 | 848 → 642 |
| 4 | 129 | 666 → 668 | 672 → 668 | 888 → 885 |
| 5 | 97 | 439 → 632 | 1505 → 632 | 1682 → 874 |
| 6 | 81 | 475 → 628 | 1428 → 628 | 1610 → 893 |
| 7 | 74 | 456 → 654 | 1568 → 654 | 1787 → 941 |
| 8 | 65 | 411 → 657 | 1666 → 658 | 1868 → 966 |

All 252 responses matched the parent by text digest. At five to eight
clients all 24 batches finished sooner. The first client waited up
to 246 ms longer by median across these shapes. This latency comes
from processing more rows before decoding, even though the admission
deadline itself stays at 500 µs.

### Automatic 256-row passes

Repeat without forcing slot count, context, speculation or disabling
calibration. Keep prompt reuse off. Use separate homes for each build.
Run parent, a one-pass trial, then the two-pass revision with fresh
calibration. Restart the revision and parent in reverse order with
their respective caches. All plans picked eight slots, 256 standalone
rows and 56 mixed rows. Context limits varied with available memory.
The one-pass trial at seven clients with 74 inputs still took 1589 ms
to finish by median over three batches. Waiting for enough peers to
share two passes took 994 ms on that fresh launch.

Use 4 × 65, 8 × 33, 4 × 74, 7 × 74, 4 × 129, 6 × 81, 3 × 74 and
2 × 74 with the same rotation. Below are the medians in ms for parent
and revision over six batches each, combining fresh and cached launches.

| Clients | Inputs | First started | All started | All finished |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 74 | 281 → 282 | 282 → 282 | 431 → 430 |
| 3 | 74 | 348 → 348 | 348 → 348 | 541 → 541 |
| 4 | 65 | 444 → 373 | 545 → 374 | 729 → 591 |
| 4 | 74 | 489 → 513 | 619 → 513 | 803 → 730 |
| 4 | 129 | 524 → 717 | 1202 → 717 | 1369 → 939 |
| 6 | 81 | 508 → 686 | 1224 → 686 | 1412 → 956 |
| 7 | 74 | 491 → 708 | 1373 → 709 | 1588 → 994 |
| 8 | 33 | 458 → 378 | 504 → 378 | 783 → 687 |

All 228 text digests matched their counterparts. At seven clients
the earlier client waited about 218 ms longer, while all clients
received text 664 ms sooner. On the two- and three-client controls
the median completion time changed by less than 1 ms.

### Unequal lengths and longer decode

Return to the fixed 512-row setup. Launch revision, parent, parent,
revision. Repeat each case four times per launch and reverse the
assignment of lengths to branch indices on alternate cycles. Use
32 outputs for seven clients and eight otherwise. Times are medians
in ms over eight batches per build.

| Inputs by client | First started | All started | All finished | Matching texts |
| --- | ---: | ---: | ---: | ---: |
| 65, 129, 97, 129, 73 | 501 → 718 | 1428 → 792 | 1568 → 1014 | 38/40 |
| 7 × 74 | 456 → 653 | 1660 → 654 | 2823 → 1926 | 56/56 |
| 4 × 129 | 491 → 667 | 1431 → 668 | 1575 → 886 | 32/32 |
| 97, 33, 33, 33, 33 | 366 → 366 | 367 → 367 | 609 → 608 | 40/40 |
| 65, 161, 161, 161, 161 | 636 → 744 | 1761 → 1630 | 1919 → 1758 | 40/40 |
| 2 × 74 | 281 → 282 | 281 → 282 | 430 → 430 | 16/16 |
| 1 × 74 | 187 → 187 | 187 → 187 | 280 → 281 | 8/8 |

Both text differences involved Branch 4 with 73 tokens in the first
case. The parent produced two texts twice each. The revision produced
one of those texts all four times. No projection kernel changed, but
batch membership can affect rounding. These comparisons check
repeatability and agreement with the parent. They do not measure independent accuracy.

## Partial MLX4 chunks with automatic planning

On the 19-core M2 Pro with 32 GiB and Go 1.27.5, automatic calibration
of Qwen3.6-35B-A3B-4bit selected 256 prefill rows and 56 mixed rows.
The [partial chunk optimization](#partial-mlx4-prefill-chunks-on-m2-pro)
only accepted 512-row chunks. With 321 input tokens, the decoder
therefore read expert weights again for the last 64 cache rows after
a full 256-row chunk. One token is reserved for sampling.

Allow the same merging for 256-row chunks. Keep the 32-row minimum
for grouped tails and the 1280-row cap on passes containing a tail.
The dense projections still use their original chunk sizes. A required
checkpoint or active stream can prevent merging. A request arriving
mid-pass may wait longer because the scheduler checks the queue at
the end of the combined pass.

### Single-client timing

Build parent `d3fdc62aa` and revision. Use separate empty calibration
caches. Launch parent, revision, revision, parent. Check for fresh plans
on the first launches and cache hits on the second. Use automatic
context, parallelism and speculation. Disable the vision projector
and prompt reuse. Each launch began after three 0% GPU samples a
second apart. Warm with 37 input tokens and eight outputs.

Send the first N tokens of the 24-block Branch 0 report to streaming
`/v1/completions`. Request eight greedy tokens, ignore EOS and set
repetition penalty to one. Verify the input and output counts and
zero cached tokens. Run the lengths below twice per launch, rotating
the order by two positions on the second cycle. Measure from send
to the first nonempty text event. Medians in ms over four requests
per build follow.

| Inputs | Partial rows | Parent | Revised |
| ---: | ---: | ---: | ---: |
| 288 | 31 | 510.6 | 508.5 |
| 289 | 32 | 507.3 | 467.4 |
| 321 | 64 | 552.3 | 498.0 |
| 385 | 128 | 626.8 | 571.4 |
| 508 | 251 | 779.7 | 724.3 |
| 513 | 0 | 698.1 | 699.5 |
| 545 | 32 | 816.2 | 769.6 |
| 641 | 128 | 935.9 | 874.0 |
| 769 | 0 | 1002.4 | 1002.5 |
| 833 | 64 | 1174.0 | 1102.6 |
| 1024 | 255 | 1406.9 | 1368.7 |
| 1153 | 128 | 1564.0 | 1527.8 |
| 1281 | 0 | 1665.4 | 1671.1 |

All 36 affected pairs improved and all 52 response texts matched
by digest. The 31-row tail and exact multiples used the original
path. At 508 inputs the revised latency still exceeds the 513-input
case because a partial chunk uses different dense projections.

### Prompt cache and continuation checks

Repeat with default prompt caching, using the existing calibration
caches in revision, parent, parent, revision order. Change the first
token to 17656 plus the one-based request index including warmup,
resetting the index per launch. Require zero cache hits. This time
the GPU was already active before launch, with three samples each
of 24/25/20%, 11/12/12%, 11/12/12% and 11/11/11%. Keep this run
separate from the idle comparison.

| Inputs | Parent ms | Revised ms |
| ---: | ---: | ---: |
| 288 | 530.6 | 534.8 |
| 289 | 526.2 | 498.6 |
| 321 | 570.4 | 526.3 |
| 385 | 644.2 | 596.9 |
| 508 | 806.1 | 768.5 |
| 513 | 725.2 | 738.7 |
| 545 | 848.5 | 860.9 |
| 641 | 969.4 | 985.2 |
| 833 | 1271.6 | 1250.7 |

All 36 text digests matched. Every pair at 289, 321, 385 and 508
inputs improved. The checkpoint at cache row 512 prevents the first
two full chunks from absorbing the tail at 545 and 641 inputs.
At 833 inputs the 320 rows after that checkpoint can merge.
The checkpoint tests cover the stop at 512, resumption and a last
full page inside a partial chunk.

On the full checkpoint, compare merged and separate calls at seven
synthetic cache lengths with 256-row chunks and five with 512-row
chunks. All 24 vocabulary rows after continuation tokens 271 and
16 were exactly equal. Run the tests with

```sh
GOAI_TEST_MLX_QWEN36_35B="$MODEL35" go test ./nlp/gpu -count=1 -run 'MergedPrefill|MLX4MergedExpertTail|MLX4MergeTailEligibility'
```

## Short spans across a 256-row pass boundary

On Qwen3.6-35B-A3B-4bit, eight 64-token requests leave 504 rows
before sampling. A first pass of 256 rows gives each request 32.
The second pass has 31 per request and 248 in total. The parent
`2a2b4dddd` checked each span against the 32-row minimum and missed
the grouped expert kernel in the second pass.

Use total rows for the grouped expert decision on paged cache-only
batches. The existing short projection range is 32 through 255
total rows. Retain the per-prompt minimum for a pair to use FP32
dense projections. Mixed decode rows stay on their original path.

### Isolate the last pass

On the 19-core M2 Pro with 32 GiB and Go 1.27.5, run the batched
decoder directly with eight 2048-token slots. Split the report inputs
evenly across 256-row passes, assigning any extra rows to the first
clients. Feed each client's remaining cache rows in the next pass.
Time the last cache call separately from the eight forced output
steps. One sample per build and shape isolates the kernel change.
Exclude the cold first shape from timings.

| Clients | Inputs | Final cache rows | Parent ms | Revised ms |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 73 | 32 | 139 | 86 |
| 4 | 81 | 64 | 235 | 130 |
| 4 | 97 | 128 | 212 | 211 |
| 5 | 78 | 129 | 499 | 221 |
| 6 | 74 | 182 | 636 | 281 |
| 7 | 68 | 213 | 771 | 299 |
| 8 | 64 | 248 | 855 | 328 |
| 7 | 74 | 255 | 356 | 360 |

The 128- and 255-row cases already qualified on the parent. The
248-row case ran 2.61 times as fast because no individual span had
qualified before.

### Numerical replay

Compare the complete vocabulary at every step, feeding the parent's
greedy IDs to both builds and FP32 MLX-LM from oMLX 0.8.7. Use the
eight shapes above plus 4 × 72, 4 × 25, 2 × 17, 2 × 32, 3 × 21
and 8 × 31. Both GoAI builds agreed on all 544 greedy winners.
Three unchanged layouts (4 × 72, 4 × 97 and 7 × 74) had identical
logits. Across builds the minimum cosine was 0.988766 and maximum
softmax TV was 0.040663.

Both builds agreed with MLX-LM on 542/544 winners. The two exceptions
were Branch 0 output 1 at 8 × 64 and Branch 2 output 3 at 3 × 21.
Against MLX-LM the number of rows below 0.995 cosine fell from five
to three. The lowest cosine fell from 0.934635 to 0.931041 at Branch
2 output 6 of 8 × 64. Maximum TV rose from 0.054441 to 0.061341.
The new reduction changes rounding. These samples do not establish
numerical equivalence on other prompts.

### Explicit microbatch HTTP comparison

The initial automatic run saw 13%, 17% and 12% GPU utilization before
startup and chose four slots with 512 prefill rows. Stop that comparison
and select 256 rows explicitly to exercise the split. An explicit
microbatch also caps the overall token budget at 256. Allow the same
two-pass idle admission used for automatic 256-row plans. The 500 µs
deadline stays fixed and both individual passes still obey the limit.

Use eight slots, 2048 tokens per client, `--ubatch-size 256`,
calibration off, speculation off, no projector and prompt reuse off.
Use the [short batch protocol](#http-prompt-groups) with eight greedy
outputs per request. Use the first N report IDs, extending the report
to three blocks for N above 74. Rotate the cases in table order by
two places each cycle. Run three cycles per launch.

First change expert grouping alone and launch parent, trial, trial,
parent. At 8 × 64 the median completion moved from 1736 to 1778 ms
and 47 of 48 texts matched. The scheduler could start decoding before
all peers arrived. For the combined change launch revision, parent,
parent, revision. GPU samples before those launches ranged from 10%
to 33%. Treat these as measurements under load. Medians in ms over
six batches per build start at the earliest send.

| Clients | Inputs | First text anywhere | All saw text | All finished |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 72 | 473 → 517 | 705 → 517 | 878 → 738 |
| 4 | 73 | 498 → 462 | 631 → 462 | 835 → 683 |
| 4 | 81 | 514 → 515 | 752 → 515 | 933 → 750 |
| 4 | 97 | 678 → 613 | 1035 → 614 | 1231 → 838 |
| 5 | 78 | 494 → 616 | 1075 → 616 | 1258 → 865 |
| 6 | 74 | 496 → 661 | 1342 → 662 | 1540 → 943 |
| 7 | 68 | 455 → 704 | 1551 → 704 | 1783 → 1007 |
| 8 | 64 | 516 → 715 | 1627 → 715 | 1826 → 1034 |
| 7 | 74 | 494 → 738 | 1635 → 738 | 1867 → 1037 |
| 4 | 25 | 382 → 258 | 446 → 314 | 658 → 519 |

The revision finished sooner in 58 of 60 paired batches. All 318
texts matched. At 8 × 64 the first client waited 199 ms longer,
while all clients finished 792 ms sooner. The admission change can
also affect layouts that already used grouped experts. These results
apply to the explicit settings above.

Repeat with 32 output tokens in parent, revision, revision, parent
order. Use the five cases below and the same rotation. The first
two launches had 11–22% GPU utilization before startup and the last
two had three zero samples each. All 180 texts matched. The revision
finished sooner in 29 of 30 batches.

| Clients | Inputs | First text anywhere | All saw text | All finished |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 73 | 486 → 453 | 611 → 453 | 1575 → 1418 |
| 5 | 78 | 493 → 593 | 1035 → 593 | 2040 → 1663 |
| 6 | 74 | 465 → 636 | 1301 → 646 | 2401 → 1853 |
| 7 | 68 | 452 → 670 | 1540 → 670 | 2742 → 1941 |
| 8 | 64 | 489 → 702 | 1613 → 703 | 2891 → 2078 |

### Automatic planning with short spans

When the GPU became idle, repeat the eight-output HTTP comparison
with automatic slot count, context, speculation and prefill width.
Use separate empty homes. Before each launch all three GPU samples
were zero. Both builds measured eight slots, 256 standalone rows
and 56 mixed rows. The parent already admits peers across two
passes here, so this comparison isolates the grouping change.
Run parent then revision, three cycles per launch. Times are median
milliseconds from the earliest send.

| Clients | Inputs | First text anywhere | All saw text | All finished |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 72 | 481 → 483 | 481 → 483 | 697 → 705 |
| 4 | 73 | 496 → 451 | 496 → 451 | 714 → 667 |
| 4 | 81 | 600 → 494 | 600 → 494 | 823 → 717 |
| 4 | 97 | 578 → 578 | 578 → 579 | 801 → 801 |
| 5 | 78 | 833 → 591 | 833 → 591 | 1079 → 838 |
| 6 | 74 | 992 → 636 | 993 → 637 | 1255 → 899 |
| 7 | 68 | 1095 → 668 | 1096 → 669 | 1381 → 956 |
| 8 | 64 | 1202 → 693 | 1202 → 693 | 1512 → 1002 |
| 7 | 74 | 707 → 707 | 708 → 708 | 995 → 992 |
| 4 | 25 | 306 → 244 | 432 → 298 | 632 → 497 |

158 of 159 response texts matched. Branch 7 at eight clients gave
two texts on the parent. The revision reproduced the more frequent
one in all three cycles. The unchanged 28-row remainder at 4 × 72
still takes longer than the 32-row remainder at 4 × 73.

Restart in reverse order with the same plans. Before startup the GPU
samples were 13%, 17%, 25% for the revision and 11%, 12%, 11% for the
parent. Both servers reported cache hits for calibration. All 159
response texts matched. At 8 × 64, median first text fell from 1247
to 729 ms and completion fell from 1566 to 1064 ms. The two unchanged
4 × 72 and 4 × 97 controls finished 22 and 27 ms later respectively.

### Short span comparison with oMLX

Use the [same checkpoint and token verification](#short-batch-comparison-with-omlx)
with oMLX 0.8.7 and the cached automatic GoAI plan. Launch oMLX,
GoAI, GoAI, oMLX. Each server used eight slots. Request 32 greedy
outputs per client, using the table order and rotating by two on
each cycle. GPU samples before launch ranged from 10% to 24%.
Times are medians in ms over six batches per engine.

| Clients | Inputs | First text anywhere, oMLX / GoAI | All saw text, oMLX / GoAI | All finished, oMLX / GoAI | Matching texts |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 73 | 355 / 476 | 1491 / 476 | 2494 / 1488 | 3/24 |
| 6 | 74 | 360 / 660 | 2153 / 660 | 3430 / 1865 | 36/36 |
| 7 | 68 | 370 / 704 | 2781 / 704 | 4131 / 2024 | 0/42 |
| 8 | 64 | 374 / 728 | 4419 / 728 | 5113 / 2152 | 0/48 |

oMLX started the first client sooner by median at every size. GoAI
finished sooner in all 24 paired batches. The six-client case had
identical text in every pair and finished 46% sooner by median.
Only 39 of 150 texts agreed overall, so different histories limit
the other comparisons to end-to-end timing.

## Short MLX4 expert crossover on M2 Pro

With four clients, 72 input tokens each left 28 cache rows after the
first 256-row pass. Adding one token per client brought the remainder
to 32 and made the batch faster. Investigate this inversion by varying
the number of cache rows independently of the number of clients.
Use parent `a727af61a`, Go 1.27.5, the 19-core M2 Pro with 32 GiB
and the full Qwen3.6-35B-A3B-4bit checkpoint.

### Select the minimum number of rows

In a trial, allow grouped expert products from eight cache rows.
Preserve dense projection precision. For a single client the scheduler
reserves one input token for sampling. With 8 and 12 cache rows,
median time to first text increased from 52.1 to 56.9 ms and from
67.1 to 70.4 ms respectively. At 16 cache rows the gain was 1.7 ms.
At 24 through 31 cache rows the observed gains were 12–25 ms on the
sampled widths. Choose 24 as the conservative cutoff. At 24 rows the
router assigns 192 slots across 256 experts, so an average of one
assignment per expert is too strict for this workload.

The new range requires a full paged cache-only pass on M2 Pro,
2048 input and 512 hidden features, 256 resident MLX4 experts and
eight routes per row. Keep the existing paths for decode, partial
output selections and mixed batches. The dense FP32 cutoff and
the partial chunk merge threshold stay at 32 rows.

### Fresh process validation

Use the [short batch protocol](#http-prompt-groups) with an explicit
256-row microbatch, eight slots, 2048 tokens per client, eight greedy
outputs, speculation and calibration off, no prompt reuse and no
vision projector. Warm with one 37-token request. Launch revision,
parent, parent, revision. Each launch began after three 0% GPU
samples. Run the table in order for four cycles per launch, rotating
by three positions each cycle. Measure from the earliest send until
every client receives nonempty text. Medians in ms over eight batches
per build follow.

| Clients | Inputs each | Last cache pass rows | Parent | Revised |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 8 | 53.7 | 53.6 |
| 1 | 17 | 16 | 78.0 | 78.8 |
| 1 | 24 | 23 | 102.3 | 102.2 |
| 1 | 25 | 24 | 104.8 | 92.9 |
| 1 | 26 | 25 | 112.4 | 98.3 |
| 1 | 27 | 26 | 115.3 | 98.7 |
| 1 | 28 | 27 | 117.7 | 99.5 |
| 1 | 29 | 28 | 120.8 | 100.6 |
| 1 | 30 | 29 | 123.2 | 101.3 |
| 1 | 31 | 30 | 126.1 | 102.7 |
| 1 | 32 | 31 | 128.7 | 103.8 |
| 1 | 33 | 32 | 124.6 | 124.5 |
| 4 | 70 | 20 | 455.1 | 454.7 |
| 4 | 71 | 24 | 465.4 | 432.1 |
| 4 | 72 | 28 | 481.9 | 441.2 |
| 4 | 73 | 32 | 448.6 | 448.3 |
| 8 | 36 | 24 | 472.8 | 433.8 |

All 288 response text digests matched their counterparts. The revised
build delivered text sooner in all 64 single-client comparisons within
the new range. The row counts assume simultaneous admission. Check
the actual dispatch independently with

```sh
GOAI_TEST_MLX_QWEN36_35B="$MODEL35" go test ./nlp/gpu -run '^TestMLX4ShortCacheDispatch$' -count=1 -v
```

The test checks Metal profiling events for grouped expert products at
24, 31 and 32 rows, with 23 as a control. Only 32 uses FP32 dense
prefill projections among these four cases.

### Short cache vocabulary replay

Use the [fixed history procedure](#numerical-replay) with 256-row
passes and compare all 248320 scores per output step. Run 16 steps
at single-client input lengths 8, 9, 13, 16, 17, 19, 21, 24, 25, 27,
29, 31, 32 and 33. Run eight steps at 2 × 13, 3 × 9, 4 × 7, 4 × 70,
4 × 71, 4 × 72, 4 × 73 and 8 × 36.

Both GoAI builds agreed on all 488 winners. Minimum cosine between
builds was 0.997313 and maximum softmax total variation was 0.047234.
The controls outside the new dispatch range reproduced the parent's
scores exactly.

Use MLX 0.32.0 and MLX-LM 0.31.3 with the same weights and FP32
activations as an independent reference. Both builds matched 481/488
winners. Both missed the 0.995 cosine or 0.10 TV threshold on the
same 20 rows. The worst TV changed from 0.252995 to 0.253598 at
4 × 72. All single-client cases in the new range passed both
thresholds and matched every reference winner. A change in the
expert reduction order can still affect close predictions.

### Automatic planning on short requests

Use 12 English and four German prompts covering programming,
translation, explanations, arithmetic and writing. Tokenize locally
with the checkpoint tokenizer and send IDs. Request 16 greedy outputs.
Keep default prompt caching enabled, require zero cache hits and leave
parallelism, context and speculation automatic. Warm each launch with
37 input tokens. Run parent, revision, revision, parent with separate
homes. All three GPU samples before each launch were zero. Both builds
measured eight slots, 256 standalone rows and 56 mixed rows on first
launch, then reused their calibration caches.

Thirteen prompts of 25–32 tokens exercised the new range. All 26
comparisons improved. Median first text fell from 123.6 to 99.4 ms
and completion fell from 321.3 to 296.5 ms. On three control prompts
of 23, 24 and 34 tokens, median first text changed from 105.2 to
104.2 ms. All 32 response texts matched the parent.

## Calibrating the wide MLX4 prefill pass first

On the 19-core M2 Pro with 32 GiB and Go 1.27.5, the startup budget
often fits a single standalone prompt measurement after the decode
grid and mixed step. Compare `24467a375` with a different measurement
order on Qwen3.6-35B-A3B-4bit. The model and decoder already support
both 256 and 512 rows.

### Check the first response and the last

First try filling the earliest requests before spreading prompt rows
among all peers. When the remaining cache rows fit one mixed step,
emit the completed clients' first tokens before continuing prefill.
Use eight slots, 2048 tokens per client, 256-row microbatches,
calibration and speculation off and 16 greedy outputs. With four
73-token prompts, the first client received text in 389 instead of
467 ms. The last client started in 564 instead of 467 ms, the longest
observed inter-event pause rose from 34 to 140 ms, and completion
went from 946 to 1005 ms. Reject this prototype. It delayed completion
on all six affected shapes in the three-cycle screen under load.

Instead, keep the same scheduling policy and try fitting the prompt
rows into one pass. A same-binary comparison of explicit 256 rows
against the 512-row default suggested a gain. The explicit limit
also disables expert merging, so validate again with both builds
using automatic settings.

### Trial with one width for all prompts

The eligible paged MLX4 decoder requests a 56-row mixed probe and
prefers measuring 512 standalone rows first. Require a completed
mixed measurement, enough context, token budget and KV pages.
If the wide median cannot finish, try 256 rows with the remaining
time. The planner still selects from completed measurements.

The first trial used that width for both lone and concurrent prompts.
Launch trial, parent, parent, trial. Each launch began after
three zero GPU samples. Keep separate homes, disable prompt reuse
and vision, and use automatic context, parallelism and speculation.
Both fresh calibrations measured eight slots and a 159 ms mixed step
for 56 prompt rows plus one decode. The parent measured 375 ms at
256 standalone rows and 389 ms for 256 rows with a decode. The new
order measured 674 ms at 512 standalone rows. The reported calibration
durations were 17.84 and 16.59 seconds respectively. Both restarts
used their own caches.

Use the [short batch protocol](#http-prompt-groups) with eight greedy
outputs. Use the first N IDs of the one-block report for N up to 74
and of the 24-block report otherwise. Warm each launch with 37 inputs.
Run three cycles per launch in table order, rotating by two positions
per cycle. Report median milliseconds to the earliest and latest
first text from the first send and until everyone finishes.

| Clients | Inputs | First text anywhere | All saw text | All finished |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 72 | 441 → 417 | 442 → 419 | 659 → 636 |
| 4 | 73 | 449 → 420 | 449 → 421 | 666 → 639 |
| 5 | 78 | 591 → 535 | 592 → 535 | 839 → 781 |
| 6 | 74 | 636 → 580 | 636 → 580 | 899 → 843 |
| 7 | 68 | 667 → 620 | 667 → 620 | 953 → 906 |
| 8 | 64 | 694 → 645 | 694 → 645 | 1003 → 953 |
| 4 | 129 | 717 → 668 | 718 → 669 | 938 → 891 |
| 1 | 289 | 507 → 438 | 507 → 438 | 568 → 498 |
| 1 | 321 | 552 → 462 | 552 → 462 | 613 → 524 |
| 1 | 385 | 626 → 532 | 626 → 532 | 686 → 593 |
| 1 | 508 | 780 → 673 | 780 → 673 | 842 → 735 |
| 1 | 513 | 754 → 692 | 754 → 692 | 871 → 782 |
| 1 | 641 | 990 → 928 | 990 → 928 | 1072 → 1009 |
| 1 | 833 | 1293 → 1132 | 1293 → 1132 | 1410 → 1249 |

The earliest text arrived sooner in 83 of 84 paired batches and all
clients received text sooner in 82. The longest observed pause in the
revision was 156 ms. Text digests agreed in 264 of 270 comparisons.
The six differences all came from the single-client 513-token case.

### Why preserve the single-client width

Force the parent's token history with 256- and 512-row passes in the
batched decoder. Compare every vocabulary score with FP32 MLX-LM
0.31.3 on MLX 0.32.0. Across 304 multi-client rows, both widths
agreed on every winner and matched 302 reference winners. Distribution
exceptions (cosine below 0.995 or total variation above 0.10) fell
from 19 to 16. The worst TV changed from 0.253598 to 0.240669.

The 56 lone-prompt rows were less conclusive. At 513 inputs the 512-row
pass matched the reference on output four, choosing 33606 instead of
795, but both GoAI widths had already missed output three. The two
GoAI widths agreed on 55 of 56 winners. Only 49 and 50 respectively
matched the reference. Maximum TV versus the reference exceeded 0.97
at both widths on the repeated report.

Repeat with default prompt caching and zero cache hits on 20 distinct
inputs. Use excerpts from the parent README and
`nlp/gpu/batch_scheduler_step.go`, offsetting each successive pair
by 256 tokens. Prepend the task number and filename, append a one-sentence
summary request, and truncate the excerpt to reach 256, 289, 321,
385, 508, 513, 641, 833, 1024 and 1281 inputs. Request 16 greedy
outputs. At 513 tokens of Go code, the 512-row trial changed output
seven from 1970 to 5805. Unsplit FP32 MLX-LM and both 256- and
512-row split references with FP16-rounded KV favored 1970 by
0.26 logits. At that step TV against unsplit FP32 rose to 0.135.
Reject the uniform width despite its lower median first-text times.

### Separate limits for lone and concurrent prompts

Keep the measured 512-row capacity for concurrent prefill and use
`SoloPrefillBatch` to cap a lone request at 256 when the M2 Pro
MLX4 planner measures the wide tile first and selects it. A zero
limit retains the original scheduler behavior. An explicit microbatch
size takes precedence. The lower limit preserves the previous dense
projection width even when a lone prompt shares expert reads across
several chunks.

Repeat the report comparison with the separate limits and the same
launch order. The revised server measured a fresh plan in 18.17 s
then reused it on restart. The parent reused its original plan on
both launches. All four launches had three zero GPU samples.
Medians in ms over six pairs follow.

| Clients | Inputs | First text anywhere | All saw text | All finished |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 72 | 441 → 420 | 441 → 420 | 660 → 636 |
| 4 | 73 | 450 → 420 | 451 → 420 | 669 → 638 |
| 5 | 78 | 592 → 534 | 592 → 535 | 837 → 781 |
| 6 | 74 | 635 → 580 | 635 → 580 | 897 → 843 |
| 7 | 68 | 668 → 618 | 668 → 619 | 954 → 905 |
| 8 | 64 | 693 → 645 | 693 → 645 | 1002 → 954 |
| 4 | 129 | 717 → 667 | 717 → 667 | 938 → 889 |

The first and last clients saw text sooner in all 42 concurrent
comparisons. The longest observed pause stayed below 46 ms on
both builds. All 270 text digests matched, including the 42 lone
requests. The largest absolute change in median lone first text
was 2.1 ms. The wider scratch reservation can reduce available
context. Actual planned contexts varied between launches with free
memory. The server reports both sizes through `/props` and logs
the reason for the lower solo limit.

Finally, replay all 20 document and code prompts with default prompt
caching on the separate limits and the parent. Verify zero reused
tokens. All 20 response digests matched, including the 513-token
code input. This restores the original behavior for lone prompts.
It does not resolve the reference differences on the repeated report.

## MLX4 assignment boundaries

On `92a2b0b43`, the M2 Pro Metal kernel uses SIMD registers for
at most eight rows of an MLX4 expert. Larger groups stage weights
in threadgroup memory. Each tile covers at most 32 rows. Measure
the effect of this choice without changing the amount of logical
work or the number of active experts.

Use the first layer of Qwen3.6-35B-A3B-4bit, with 256 experts,
eight routes per token, 2048 input and 512 hidden features. Prepare
32 groups of eight distinct experts. At 256 input rows the even
case routes eight tokens to each group. Move the last token of
each even-numbered group to the following group to produce alternating
counts of seven and nine. Repeat around 16 and 32. Each comparison
changes 16 token assignments, retains all 256 experts and keeps the
same synthetic activations. The test compares every output channel
of the other 240, 496 or 1008 rows for exact equality.

Set `GOAI_TEST_MLX_QWEN36_35B` to the local MLX checkpoint. A
four-layer extract containing the same first layer also works.
On a 19-core M2 Pro with 32 GiB and Go 1.27.5, run

```sh
go test ./backend/metal -run '^TestMLX4(ExpertTileNeighbors|TileScores)$' -bench '^BenchmarkMLX4ExpertTiles$' -benchtime=30x -count=5
```

Check for three grouped projections in the untimed profile, covering
gate, up and down. This matters because a rejected shader during
development silently selected the indexed path and produced
misleading timings. Warm the ordinary recorder separately with five
calls. In an earlier single run without those warmups the first
full-model case took 8.34 ms and reversed the apparent comparison.
Time one recorded expert layer including submission and completion.
These are synthetic routes and exclude the rest of the model.

Medians of five runs of 30 iterations per layout, in milliseconds
per layer, using the full checkpoint as the tensor source.

| Rows | Routes | Even hits | Uneven hits | Even ms | Uneven ms | Increase |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 2048 | 8 | 7 and 9 | 5.075 | 6.747 | 32.9% |
| 512 | 4096 | 16 | 15 and 17 | 9.386 | 10.232 | 9.0% |
| 1024 | 8192 | 32 | 31 and 33 | 14.367 | 16.223 | 12.9% |

The four-layer extract gave increases of 32.6%, 9.3% and 13.1%.
The 16-row case keeps the staged kernel but changes the number
of active eight-row SIMD groups. At 33 rows an expert needs a
second tile. On both checkpoint files every moved row changed
and every untouched row matched exactly. Filtering to the first
layer's gate, up and down tensors kept maximum resident set size
below 1.12 GB for both commands, measured with macOS time -l.
Repeated runs that opened the entire decoder caused heavy swap
activity and were stopped.

### Reject a local speedup that loses on full prompts

A separate experiment projected 9–16 tokens in registers using two
eight-token fragments and a second Metal pipeline. The same 256
experts received synthetic random scores from Go PCG seeds 1234
and 10. After three warmups take the median of ten calls from
submission through completion. At 256 and 512 rows the extra
pipeline reduced that interval from 6.311 to 6.013 ms and from
10.047 to 9.638 ms. At 1024 rows it rose from 16.403 to 16.470 ms.
The downloaded output hashes matched the parent across all 12
synthetic cases. These timings exclude encoding, unlike the Go
benchmark above.

Use the full 35B checkpoint to test whether that gain survives
real routing and extra dispatch costs. Launch parent, candidate,
candidate, parent. Before each launch three GPU samples were zero.
Use eight slots, 4096 context tokens per client, 512 prefill rows,
and disable prompt reuse, calibration, speculation and the projector.
Warm with 37 inputs and eight greedy outputs. Run a lone request
at each length below with eight greedy outputs. Use the first N IDs
of the one-block report through 74 inputs and the 32-block report
above that length. Rotate the order by two positions over three
cycles per launch. Verify the input length, zero prompt reuse and
the output count before comparing times.

| Inputs | Parent first text ms | Candidate first text ms |
| ---: | ---: | ---: |
| 33 | 124.7 | 127.3 |
| 74 | 186.5 | 189.3 |
| 128 | 253.9 | 256.3 |
| 198 | 356.3 | 358.3 |
| 256 | 418.2 | 420.3 |
| 257 | 391.3 | 392.8 |
| 385 | 530.6 | 530.9 |
| 513 | 688.6 | 690.6 |
| 769 | 1000.0 | 1002.2 |
| 1025 | 1304.5 | 1304.1 |
| 1537 | 1993.7 | 1976.1 |

All 66 response pairs matched by text digest. The candidate lost
at 33 inputs in all six pairs and improved only three of six at
1537 inputs. Keep the existing Metal kernel. The fixed assignment
test identifies a cost boundary, but a kernel change also has to
help the mix of tile sizes that the trained model actually produces.

### Weight staging controls

Repeat the fixed-route benchmark on `70d84455b` with the full
checkpoint as tensor source. Use two series of 20 iterations per
layout to screen variants. Compile the shader directly before each
run and verify the dispatch and unchanged neighbors. Times below
are mean milliseconds per layer across the two series.

| Change | 8 hits | 7/9 hits | 16 hits | 15/17 hits |
| --- | ---: | ---: | ---: | ---: |
| Parent | 5.08 | 6.73 | 9.36 | 10.29 |
| Load one channel per lane across 64 channels | 5.02 | 6.80 | 9.49 | 10.31 |
| Unpack two 32-bit words per lane | 5.08 | 6.78 | 9.49 | 10.33 |
| Write live FP32 pairs directly | 5.05 | 6.69 | 9.22 | 10.17 |
| Alternate two shared weight buffers | 5.50 | 8.17 | 11.77 | 12.54 |
| Double the input slice to 64 | 5.51 | 7.72 | 10.59 | 11.27 |
| Read codes before the first barrier | 5.09 | 6.67 | 9.35 | 10.21 |

The double-buffer variant removed one barrier per input slice but
raised static threadgroup memory from 8192 to 16384 bytes. It also
slowed the eight-hit case that bypasses shared staging. A change to
resource requirements can affect the entire compiled pipeline.
None of these trials justified a production kernel change.

## Fixed-size MLX4 parameter copies

Compare `d996e8b7f` and the revised loader on a 19-core M2 Pro with
32 GiB and Go 1.27.5. Each group of 64 weights needs a two-byte BF16
scale and a two-byte BF16 bias before its 32 packed code bytes. The
parent passed each remaining parameter slice to a two-byte destination.
The compiler emitted two calls to `runtime.memmove` per group. Bounding
both source slices to two bytes let it emit halfword loads and stores
instead. The layout, in-place traversal and overlapping code copy are
unchanged. This is portable Go. Check generated code on each target
because the compiler can make a different choice.

Use the same benchmark source for both builds. With cgo disabled,
build a test binary with `go test -c ./format/mlx`. Inspect
`format/mlx.readQuantized` with `otool -tvV` on macOS. Run

```sh
CGO_ENABLED=0 go test ./format/mlx -run '^TestOpen' -bench '^BenchmarkOpenMLX4$' -benchmem -benchtime=100x -count=4
```

The benchmark writes an eight-expert stack with 512 rows per expert
and 2048 weights per row before starting the timer. Measure the entire
open and conversion of 4,718,592 bytes including the temporary scales
and biases. Run parent, revision, revision, parent. Across eight
measurements per build, median time fell from 1.288 to 0.827 ms.
Both allocated about 5.27 MB in 99 allocations per open.

### Checkpoint and serving controls

In a fresh process, time `mlx.Open` with the CLI text filter excluding
vision and visual tensors. Stop timing before hashing. In sorted name
order write each tensor's name, shape and GGUF type as separate JSON
lines to SHA-256, followed by its exact data bytes. The digests matched
across builds on all three checkpoints. Use two reversed pairs for
the 9B checkpoint and the four-layer extract. Use four pairs on the
full 35B model, hashing the first pair and timing the remaining opens
without a digest. Leave the filesystem caches in place.

| Checkpoint | Text tensors | Tensor bytes | Median open, parent / revised |
| --- | ---: | ---: | ---: |
| Qwen3.6-35B-A3B-4bit four-layer extract | 76 | 2,471,983,232 | 708 / 473 ms |
| Qwen3.5-9B-4bit | 427 | 5,038,041,600 | 1431 / 981 ms |
| Qwen3.6-35B-A3B-4bit full | 733 | 19,570,631,936 | 7884 / 5995 ms |

The full-model parent range was 7.82–8.48 s and the revised range
was 5.93–6.26 s. For the serving check, repeat the
[launch-to-first-text protocol](perf-notes-calibration.md#launch-to-first-text)
with Metal-enabled binaries. Keep normal warmup, disable calibration,
speculation, prompt reuse and the projector. Use one slot, 2048 context
tokens, a 74-token input and eight greedy outputs. Include every launch
in the medians over four processes per build.

| Checkpoint | Ready ms, parent / revised | First text ms, parent / revised |
| --- | ---: | ---: |
| Four-layer extract | 1077 / 843 | 1120 / 883 |
| Full 9B | 2466 / 1974 | 2735 / 2243 |

All response digests agreed within each checkpoint. The full 35B
measurement covers loading only. No steady-state kernel changed.

## Concurrent MLX checkpoint loading

On a 19-core M2 Pro with 32 GiB and Go 1.27.5, compare `3435b9865`
with two readers. Each reader handles a whole tensor, including the
in-place expansion of the 4-bit blocks. Reads use explicit file offsets,
so unrelated tensors in the same shard can proceed independently.
The caller applies the filter serially in sorted name order. One extra
goroutine can help if at least two tensors remain and GOMAXPROCS is
above one. Join the readers before publishing results or closing
shards. Report the first tensor read error in sorted order.

### Choose the reader count

Use a fresh process for every open. Time only the MLX reader with
the CLI text filter. Start with a serial run, overlap packing with
reading, then try two, three and four readers. Reverse the order on
the smaller models. On the full 35B checkpoint compare four readers,
serial, serial, four readers, then one packing worker, two readers,
three readers and the reverse. These two-run averages are a screen.
Filesystem caches were left in place.

| Loader | Four-layer extract ms | Full 9B ms | Full 35B ms | Full 35B CPU s |
| --- | ---: | ---: | ---: | ---: |
| Serial | 510 | 1141 | 5595 | 5.39 |
| One packing worker | 328 | 638 | 4483 | 5.85 |
| Two readers | 245 | 498 | 4237 | 6.09 |
| Three readers | 181 | 370 | 5086 | 7.60 |
| Four readers | 154 | 308 | 5286 | 9.03 |

Four readers were fastest for the smaller models. Two were fastest
for the full 35B checkpoint and kept the extra temporary storage to
one additional tensor's working buffers. More concurrency also raised
the CPU time substantially. Use two readers as the portable limit.

### Matched loader measurements

Use four pairs per model in parent, revision, revision, parent,
revision, parent, parent, revision order. The first pair hashes every
text tensor after timing, following the [fixed-size copy protocol](#checkpoint-and-serving-controls).
All digests matched, including the full 35B checkpoint's 733 tensors
and 19,570,631,936 bytes. Report median open time over four runs per
build. For process CPU time (user plus system) exclude the first
pair to omit hashing. Report the median of peak memory footprints
from macOS time -l in decimal GB.

| Model | Open ms, parent / revised | CPU s, parent / revised | Peak GB, parent / revised |
| --- | ---: | ---: | ---: |
| Qwen3.6-35B-A3B-4bit four-layer extract | 406 / 226 | 0.41 / 0.46 | 2.574 / 2.585 |
| Qwen3.5-9B-4bit | 842 / 467 | 0.87 / 0.95 | 5.245 / 5.248 |
| Qwen3.6-35B-A3B-4bit full | 5556 / 4169 | 5.31 / 6.03 | 20.228 / 20.243 |

Run the following with the same benchmark source on each revision.

```sh
CGO_ENABLED=0 go test ./format/mlx -run '^TestOpen' -bench '^BenchmarkOpenMLX4' -benchmem -benchtime=100x -count=4
go test -race -cpu=1,2,8 ./format/mlx -count=10
```

With the same 4,718,592 bytes, one stack stayed serial (725 to
735 µs) while eight independent matrices went from 832 to 617 µs.
Use parent, revision, revision, parent order and take medians over
eight benchmark measurements per build. The tests check sharded
parameter triples, stateful filtering and multiple read failures.

### End-to-end startup

Use the [launch-to-first-text protocol](perf-notes-calibration.md#launch-to-first-text)
with Metal-enabled gollama binaries and the same four-pair order.
Keep the normal startup warmup and disable calibration, speculation,
prompt reuse and the projector. Use one slot, 2048 context tokens,
74 prompt IDs and eight greedy output tokens. Include all launches.

| Model | Ready ms, parent / revised | First text ms, parent / revised |
| --- | ---: | ---: |
| Qwen3.6-35B-A3B-4bit four-layer extract | 738 / 561 | 776 / 600 |
| Qwen3.5-9B-4bit | 1728 / 1359 | 1987 / 1618 |
| Qwen3.6-35B-A3B-4bit full | 9214 / 7967 | 9422 / 8180 |

All 24 response digests matched within their respective checkpoints.
On the full 35B model three pairs improved and one took 69 ms longer.
This change affects loading. Steady-state generation uses the same
weights and kernels.

## Two 512-row passes for idle MLX4 admission

Compare `a5a51ec77` and the revised idle scheduler on the 19-core
M2 Pro, 32 GiB and Go 1.27.5. A decode experiment on the full
Qwen3.6-35B-A3B-4bit model showed large changes in apparent
per-client decode speed at eight clients but little difference at
three through seven. Check first-text timestamps before attributing
that change to GPU arithmetic. At eight clients with 74 input tokens,
the 584 cache rows cross a 512-row pass boundary. If the scheduler
stops waiting after seven submissions, a later arrival can take
several small prompt steps while the other streams are decoding.
The decode interval then includes prompt work.

Discard the experimental projection changes. Instead, use the same
two-pass estimate for 512-row prefill that already applies at 256
rows. Use the first request's length minus its sampling token to
estimate how many peers fit. The estimate changes when an idle
scheduler stops waiting. Keep the 500 µs deadline from submission,
slot count, admission policy and actual token limit per pass. The
grouped expert capability check still applies.

### Fixed and automatic comparison

Use the [short batch protocol](#http-prompt-groups) with 16 greedy
outputs, eight available slots, no projector and no prompt reuse.
For lengths above 74 use the first N tokens of the three-block
report. Warm with one 37-token prompt and eight outputs. Run two
cycles per launch in table order, rotating by three positions in
the second. Record the first and last clients to see nonempty text,
the last text event across all clients and the largest inter-event
gap within any stream. Calculate elapsed times from the earliest
send. The table gives medians over four paired batches per build
in ms. The gap column gives maxima.

First use fixed settings with 2048 tokens per client, speculation
and calibration off. Launch parent, revision, revision, parent.
Use the reverse order for automatic context, parallelism, speculation
and calibration, with separate homes. Both fresh plans measured
512 concurrent rows, 256 solo rows and 56 mixed rows. Both restarts
reported cache hits. GPU samples before launch were 0–1% for the
fixed runs and zero throughout the automatic checks.

| Clients | Inputs | Auto first text | Auto all started | Auto all finished | Auto max gap | Fixed all finished |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 198 | 834 → 833 | 834 → 833 | 1252 → 1244 | 30 → 30 | 1254 → 1255 |
| 4 | 198 | 1083 → 1060 | 1084 → 1060 | 1550 → 1528 | 33 → 32 | 1535 → 1536 |
| 5 | 198 | 1034 → 1272 | 1889 → 1272 | 2362 → 1788 | 176 → 36 | 3262 → 1790 |
| 6 | 161 | 780 → 1222 | 2175 → 1223 | 2520 → 1740 | 176 → 74 | 3149 → 1791 |
| 7 | 129 | 811 → 1142 | 1882 → 1143 | 2338 → 1720 | 180 → 79 | 2812 → 1760 |
| 8 | 74 | 794 → 787 | 874 → 788 | 1507 → 1451 | 237 → 46 | 1605 → 1452 |
| 8 | 129 | 1269 → 1276 | 1660 → 1277 | 2244 → 1967 | 179 → 76 | 3384 → 1944 |
| 4 | 129 | 667 → 667 | 667 → 668 | 1039 → 1039 | 65 → 65 | 1134 → 1137 |
| 2 | 198 | 554 → 556 | 554 → 556 | 875 → 878 | 22 → 23 | 876 → 881 |

All 188 response digests per configuration matched the parent.
For the 5 × 198, 6 × 161, 7 × 129 and 8 × 129 cases, completion
improved in every pair under both configurations. This comes at a
cost for the earliest client. At 6 × 161, automatic scheduling
delivered the first text 442 ms later while all clients finished
780 ms sooner. The two-client and exact one-pass controls changed
by less than 5 ms in median completion.

### Longer outputs and unequal lengths

Repeat with 32 greedy outputs and cached automatic plans. For
lengths above 74, repeat the 62 report tokens at offsets 4 through
65 ten times after the first four tokens, then truncate. This changes
the end of the 198-token input compared with the short run. Keep
the branch index at offset two. Use one 74-token request, lengths
74/198/130/161/96/198, five at 198, eight at 129, four at 257,
four at 258, lengths 37/321/161/129/75 and two at 198. Reverse
the length assignments on alternate repetitions. Run four cycles
per launch after a 37-token warmup, in parent, revision, revision,
parent launch order.

Median completion at eight clients fell from 3329 to 2451 ms and
the longest pause from 183 to 136 ms. First text moved from 812
to 1279 ms. Four 257-token requests fit exactly in two passes and
finished in 2402 vs 2617 ms. At 258 tokens the estimate allows
three peers and completion took 2477 vs 2852 ms. The two unequal
groups improved by just 40 and 2 ms. Two clients took 32 ms longer.

Compare full SHA-256 digests of the streamed text by client and
repetition. Across builds 248 of 280 matched. Both builds varied
on repeated requests. For an independent check, run each of the
36 distinct inputs alone with MLX 0.32.0 and MLX-LM 0.31.3 on the
same checkpoint. Set floating parameters to FP32, start with an
empty cache, take argmax for 32 steps and hash the decoded text.
The parent matched 191 of 280 responses and the revision 192.
All 64 eight-client responses agreed with this reference in both
builds. Only 16 of 40 agreed in each build at five clients with
198 tokens. These counts measure exact text agreement on repeated
inputs. They do not establish numerical equivalence or output quality.

Repeat once per build with speculation disabled, revision first.
Fresh plans again chose eight slots and 512/256/56 rows for
concurrent, solo and mixed prompts. Available context varied by
launch and exceeded 160,000 tokens throughout. The builds agreed
on 123 of 140 responses. Each matched MLX-LM on 94 of 140.
Speculative lookup therefore cannot explain all the differences.
At eight clients with 129 inputs, all 32 responses again matched
the reference and median completion fell from 3056 to 2647 ms.

## Two-pass admission compared with oMLX

On 28 December 2026 compare GoAI `5a2135da1` with the official
[oMLX 0.8.7 macOS 26–27 bundle](https://github.com/jundot/omlx/releases/tag/v0.8.7)
on the same Qwen3.6-35B-A3B-4bit shards and M2 Pro as above.
Use the [short batch comparison](#short-batch-comparison-with-omlx)
protocol with 16 greedy outputs. Run oMLX, GoAI, GoAI, oMLX.
Use the native VLMBatchedEngine with a 23 GiB guard and eight slots.
GoAI used cached automatic plans with eight slots, 512 concurrent,
256 solo and 56 mixed prompt rows, automatic speculation and no
vision projector. Disable prompt reuse. Check text against oMLX's
tokenizer before the barrier, then send text to oMLX and IDs to
GoAI. Require zero cached tokens and exact input and output counts.

Use the 74-token report from
[serve_workload.py](../internal/benchcompare/serve_workload.py)
with the Branch prefix and continuation request from
[omlx_prefill.py](../internal/benchcompare/omlx_prefill.py).
Use token 15 plus client index at offset two. For longer inputs,
repeat offsets 4 through 65 three times (ten for 512), append the
suffix and truncate. Warm each launch with 37 inputs and eight
outputs. Run the table in order, then rotate left by two and repeat.
Require three one-second GPU samples at or below 10% before launch.
Defer the third launch after samples of 15, 13 and 27%. The four
successful starts measured 0–1%. This checks initial load only.

Measure from the earliest send. Times in ms are medians over four
batches per server. First is the earliest nonempty text, started
is the last client's first text and finished is the final text
across clients. Compare SHA-256 of concatenated UTF-8 text per
client, launch pair and cycle.

| Clients | Inputs | First oMLX / GoAI | Started oMLX / GoAI | Finished oMLX / GoAI | Matching texts |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 198 | 608 / 360 | 608 / 360 | 820 / 562 | 4/4 |
| 5 | 198 | 569 / 1280 | 3155 / 1312 | 3542 / 1851 | 20/20 |
| 6 | 161 | 478 / 1232 | 3129 / 1232 | 3569 / 1750 | 0/24 |
| 7 | 129 | 419 / 1146 | 3050 / 1147 | 3990 / 1752 | 0/28 |
| 8 | 129 | 535 / 1306 | 3631 / 1306 | 4251 / 2020 | 0/32 |
| 1 | 512 | 1081 / 809 | 1081 / 809 | 1300 / 936 | 0/4 |
| 8 | 74 | 347 / 806 | 2776 / 806 | 3806 / 1485 | 32/32 |

GoAI finished sooner in all 28 pairs. At eight clients with 74 inputs
the ratio of median completion times was 2.56 and the longest gap
between text events fell from 893 to 53 ms. At five clients with
198 inputs the ratio was 1.91. Both comparisons had identical text.
oMLX delivered the earliest text sooner at every concurrent width.
Different generated histories limit four rows to serving comparisons.

### Cross-check the reference version

Run all 28 distinct inputs individually with an empty KV cache and
the same quantized weights. Use MLX-LM with `set_dtype(mx.float32)`,
one unsplit prompt pass, finite logits and 16 argmax decisions.
Decode the IDs and compare the same text digests. With MLX 0.32.0
and MLX-LM 0.31.3, GoAI matched 140/144 and oMLX matched 56/144.
Repeat with the bundle's MLX 0.32.5 and MLX-LM. GoAI matched
144/144 and oMLX matched 56/144. The references produced identical
IDs on 27 inputs. At 512 inputs both began with 13, 39132 and 82,
then chose 271 and 3150 respectively. Preserve both results.
These are repeated completions of one report template. Text hashes
alone cannot distinguish formatting differences from model errors.

### Limits of further scheduling changes

On the same checkpoint, time a lone prompt three times before and
after a four-client burst of 74-token prompts. Request eight outputs,
alternate ascending and descending length order and use 32 report
blocks truncated to length. The minute-long limit on expert merging
after concurrent use raised median first text from 1321 to 1503 ms
at 1025 inputs. Across eleven lengths from 257 to 1537 the largest
increase was 14%. Keep the limit given the
[cost to a new arrival](perf-notes-grouped-experts.md#merged-expert-passes-in-the-scheduler-december-23-2026)
when a long pass is already running.

Separately try collecting up to three 512-row passes within the
same deadline. Run one launch per build and three cycles of 16
outputs with 3 × 385, 4 × 321, 4 × 385, 5 × 289, 6 × 198, 7 × 198,
8 × 193 and 8 × 198. Use ten report blocks before truncation.
The largest median completion reduction was 2798 to 2610 ms at
8 × 193 and only 23/24 texts matched there. Keep two passes.

## Short system prompts between prefill boundaries

Compare `dd6dcabe0` with the revised scheduler on a 19-core M2 Pro,
32 GiB and Go 1.27.5. A chat template can identify a shared system
prompt before the first periodic recurrent checkpoint. Count the
actual cached tokens as the shared header grows. With 256-row solo
chunks and default 512-token checkpoint spacing, the parent reused
zero tokens even after processing a full chunk inside the header.

For a lone request with reuse enabled, save the first full chunk
when it ends inside that header, before the first periodic checkpoint
and before the final cache row. Require whole pages, at least 256
rows and room for two snapshots. Leave the sampling row and projection
widths unchanged. The scheduler cannot merge expert reads across this
new checkpoint. Measure the first request separately.

### Reproduce the chat trace

Use the streaming chat completions endpoint with the native
Qwen3.6-35B-A3B-4bit and Qwen3.5-9B-4bit checkpoints. Use default
prompt caching, no vision projector, temperature zero, repetition
penalty one, thinking disabled via chat template options, ignore EOS
and require 16 generated tokens. Warm each launch by asking how
libraries manage returns. For N from 3 to 9, concatenate
`Network N. Refer to the following reports when answering questions. `
and N copies of
[CONTEXT_TEXT](../internal/benchcompare/serve_workload.py).
Use that system message for five separate chats. The user messages
in order are “Describe a shipping delay.”, “Outline two policies.”,
“Compare buses and vans.”, “Design an experiment.” and “Identify
three possible errors.” Each network starts with a distinct prefix.

Measure from send to first and last nonempty streamed content or
reasoning, record cached input tokens from usage and compare text
digests by network and question. For fixed settings use
`--calibrate off -ub 256 -np 8 -c 2048`. Launch parent, revision,
revision, parent for 35B and revision, parent for 9B. These runs
include background GPU activity. Three samples before each launch
ranged from 0 to 98%. Use the cache counts to check the mechanism
and keep these timings separate from idle runs.

Median first output in ms over the four later chats per launch
(eight pairs per row for 35B, four for 9B).

| N | Cached tokens | 35B parent → revised | 9B parent → revised |
| ---: | ---: | ---: | ---: |
| 4 | 0 → 256 | 490 → 110 | 762 → 129 |
| 5 | 0 → 256 | 603 → 219 | 922 → 287 |
| 6 | 0 → 256 | 687 → 301 | 1096 → 457 |
| 7 | 0 → 256 | 765 → 376 | 1234 → 594 |

All 105 paired response digests matched, including the first
requests and three control lengths. The controls retained zero,
512 and 576 cached tokens respectively at N = 3, 8 and 9.
At N = 4 the median last output moved from 707 to 322 ms on 35B
and from 1164 to 533 ms on 9B. With a busy GPU and no cached
calibration, a separate 35B run selected a provisional 512-row
plan without a smaller solo chunk. Short headers still had no
checkpoint on that plan.

### Automatic planning on the 35B model

Repeat the same chats with automatic settings, in revision, parent,
parent, revision order. Each launch began with three 0% GPU samples.
Both fresh plans and both cached plans chose eight slots, 512
concurrent rows, 256 solo rows and 56 mixed rows. The parent chose
speculation off and the revision chose automatic speculation.
The first chat has two measurements per build at each length and
the later chats have eight. Times in ms are medians.

| N | First output, first chat | First output, later chats | Last output, later chats |
| ---: | ---: | ---: | ---: |
| 3 | 389 → 387 | 378 → 378 | 583 → 583 |
| 4 | 489 → 489 | 482 → 110 | 685 → 320 |
| 5 | 538 → 599 | 531 → 219 | 736 → 426 |
| 6 | 611 → 676 | 610 → 302 | 810 → 506 |
| 7 | 686 → 751 | 683 → 377 | 887 → 584 |
| 8 | 782 → 782 | 93 → 93 | 298 → 296 |
| 9 | 938 → 935 | 85 → 84 | 292 → 288 |

All 70 paired digests matched. Both first and last output arrived
sooner in all 32 affected follow-ups. At N = 5 through 7, separating
the two expert passes cost 61–65 ms on the first chat. One later
chat with the same header recovered that cost in this workload.

Control for speculation with one fresh calibration per build,
parent first, using `--spec-type none`. Both started at 0% GPU
utilization and again selected 512/256/56 rows. All 35 digests
matched. Median first output for the later chats moved from 483
to 110 ms at N = 4 and 685 to 376 ms at N = 7. First and last
output improved in all 16 affected pairs.

## Short header snapshots inside a wide MLX4 pass

On M2 Pro with Qwen3.6-35B-A3B-4bit, a 512-row solo pass can
cross a shared system header before any checkpoint. Compare
`8189450c8` with a snapshot at the last complete 32-token page
inside the header. Require at least 256 shared tokens, a lone
cacheable prompt, space for two checkpoints and support for
resident grouped experts. Split only the recurrent scan and
convolution history update. Record the state of each layer before
the remaining rows advance it. The projections, attention and
experts process the original tile. A later request still has to
match the actual prefix to reuse that state.

### Separate the launch policy from the workload

Use the [chat trace](#reproduce-the-chat-trace). Give each launch a
fresh home. In a test-only Go overlay, set `host.GPUUtilization = 11`
after the startup probe in `makeStartupPlan` on both builds. This
selects the busy fallback without running a competing GPU workload.
Verify four slots, 512 prefill rows, no separate solo limit and 32
mixed rows. Launch revision, parent, parent, revision. Each launch
began with three 0% GPU samples. The table shows median times in ms
over eight follow-ups per header per build. Each first-chat column
uses two measurements per build.

| Shared tokens | Reused tokens | First output on first chat | First output on follow-ups | Last output on follow-ups |
| ---: | ---: | ---: | ---: | ---: |
| 268 | 0 → 256 | 437 → 439 | 435 → 110 | 649 → 324 |
| 330 | 0 → 320 | 502 → 503 | 499 → 109 | 707 → 310 |
| 392 | 0 → 384 | 574 → 573 | 570 → 107 | 776 → 312 |
| 454 | 0 → 448 | 647 → 648 | 645 → 101 | 851 → 308 |

All 70 response hashes matched, including the 206-, 516- and
578-token controls. The first 206-token header on the first launch
took 1256 ms to first output versus 393–399 ms on the other three
launches. This input cannot use the new path. Its subsequent chats
took 377 and 379 ms by median.

### Check the scan boundary and the restored suffix

Run the following on an M2 Pro with the full checkpoint.

```sh
GOAI_TEST_MLX_QWEN36_35B="$MODEL35" go test ./nlp/gpu -count=1 -v -run 'TestMLX4SharedScan|TestMetalRecurrentHeaderReplay'
```

With a 256-row header and 14 suffix lengths from 1 to 256, saving
the snapshot preserved every cold continuation logit exactly.
After restoration the suffix projections run at a different width.
All 14 greedy winners matched. The lowest cosine was 0.99973678
and the highest total variation distance was 0.018179.

Reject a separate trial that changed the entire fallback to
256-row solo chunks. That trial matched a calibrated launch on
35/35 chats but changed three responses versus the original
fallback. Both widths matched standalone FP32 MLX-LM on 28/35
chats. On 20 uncached README and Go excerpts from 256 to 1281
tokens, summed first-output time increased from 17.02 to 17.71 s.
Keep the existing planner.

### Production binaries on source excerpts

Repeat with no probe overlay and `--calibrate off`, which also gave
512-row solo passes. Launch parent, revision, revision, parent.
Use the same chat settings. For N from 3 to 10, choose README.md for
odd N and nlp/gpu/batch_scheduler_step.go for even N. Prefix the
system message with `Task N. Review the following excerpt from FILE. `
and take 1050 + 60 × (N − 3) characters starting at offset
500 × (N − 3). Ask in separate chats, in order, “Describe the main
purpose.”, “Identify three important details.”, “Explain it in German.”,
“Suggest a performance test for this component.” and “What is missing
from this description?”.

Across 64 follow-ups, median first output fell from 554.31 to
109.85 ms and last output from 761.77 to 314.45 ms. Both improved
in every pair. The first chat per excerpt took between 2.58 ms less
and 28.33 ms more to first output. All 80 response hashes matched.
These measurements cover the 512-row plan. A calibrated plan with
256-row solo chunks still uses its existing chunk checkpoint.

## Shared headers in the second merged chunk

Compare `edc693c0b` and the revision on the 19-core M2 Pro, 32 GiB,
Go 1.27.5 and Qwen3.6-35B-A3B-4bit. In the automatic plan, a lone
chat uses 256-row projections. Saving the first chunk checkpoint
prevented two chunks from reading the same experts together. A 454-token
shared header also left 198 shared tokens to recompute on every chat.

When the entire cache pass fits in two such chunks, check whether
another full page of the marked header ends inside the second chunk.
Keep the existing merge and checkpoint constraints, including queued
branches, context shifts and the quiet period after concurrent use.
Capture recurrent state one page before the last full shared page.
Leave at least 32 shared rows in the suffix so short questions
retain the grouped FP32 projection path. Use the checkpoint offset
within chunk two for the scan and its absolute position for the KV
index. Publish only after the combined pass completes. This uses
one shared checkpoint, replacing the one at row 256.

### Why leave one page in the suffix

First try saving the last complete page. At 454 shared tokens the
median time to first output on follow-ups fell from 377 to 101 ms.
All 70 report and 80 source-excerpt response hashes matched. Then
alternate two related headers. Use the [chat trace](#reproduce-the-chat-trace)
with N = 5, 6 and 7, speculation off and a calibrated plan. After
the fourth report block insert `Region A. ` or `Region B. `, in order
A, B, A, B, A, B. The user asks “Describe task I for the librarians.”
with I from 0 to 5.

One of 18 replies differed. For N = 6 and I = 5, the parent and
uncached GoAI agreed. Reusing 384 of 413 cache rows left 29 rows.
An independent FP32 MLX-LM run using the exact rendered token IDs
chose a third continuation. Both builds matched the reference on
14/18. Reject this faster variant and retain a page in the suffix.

### Calibrated chat comparison

Use the [chat trace](#reproduce-the-chat-trace) with automatic
calibration and `--spec-type none`. Launch revision, parent, parent,
revision. The first launch measured a fresh plan and
the next three used cached plans. All used eight slots and 512/256/56
concurrent, solo and mixed rows. GPU samples before launch ranged
from 0 to 1%. Medians in ms over
two first chats and eight follow-ups per header per build follow.

| Shared tokens | Reused tokens | First output on first chat | First output on follow-ups | Last output on follow-ups |
| ---: | ---: | ---: | ---: | ---: |
| 330 | 256 → 288 | 599 → 540 | 220 → 179 | 426 → 383 |
| 392 | 256 → 352 | 676 → 613 | 302 → 177 | 506 → 382 |
| 454 | 256 → 416 | 752 → 687 | 377 → 177 | 582 → 382 |

All 70 response hashes matched, including the four control lengths.
All 24 follow-ups gaining cached rows improved both times. On the
[separate source excerpts](#production-binaries-on-source-excerpts),
use automatic settings including speculation and a fresh home per
launch. Run parent, revision, revision, parent. All 80 hashes
matched. Across the 56 follow-ups with extra hits, median first
output fell from 305 to 177 ms and last output from 507 to 381 ms.
Both improved in every affected pair.

Repeat the alternating-header trace once per build, revision first.
All 18 replies now matched the parent and uncached GoAI. Both builds
matched FP32 MLX-LM on 14/18. The first B request no longer reused
256 tokens, costing 305–316 ms to first output. All 12 subsequent
requests to A or B improved. Summed time to first output for the six
requests rose from 1763 to 1845 ms at N = 5, fell from 2259 to 1994 ms
at N = 6 and fell from 2704 to 2139 ms at N = 7. A workload that
continually switches headers may benefit more from the earlier stop.

Run the full-model checks with the checkpoint directory in MODEL35.

```sh
GOAI_TEST_MLX_QWEN36_35B="$MODEL35" go test ./nlp/gpu -count=1 -v -run 'TestMLX4SharedScan|TestMLX4MergedExpertTail'
```

For the seven new cases with boundaries from 288 through 448, compare the
first continuation's vocabulary scores against separate chunks.
Saving state in the merged pass preserved those logits exactly.
Restoring the shorter suffix preserved every greedy winner, with
minimum cosine 0.99999996 and maximum total variation 0.000195.

## Retaining a common chunk for related headers

On `dd86acf88`, a second system header could match the first
256 rows but diverge before the only saved recurrent state.
The KV pages were present, but the model could not rewind its
recurrent state. Check the first switch separately from later hits.

During merged prefill, copy each recurrent layer's state and
convolution history after chunk one into an idle slot. Publish the
page key only after the combined pass completes. This uses existing
slot storage, pins no additional KV pages and keeps the longer
checkpoint in the usual budget. A hit at 256 can then save the
new branch's own longer checkpoint during its remaining scan.

### Slot pressure

Use the [alternating-header workload](#why-leave-one-page-in-the-suffix)
on Qwen3.6-35B-A3B-4bit, M2 Pro with 19 GPU cores and 32 GiB,
Go 1.27.5. Require three idle GPU samples before launch. The first
trial used only empty slots. It avoided the first miss at N = 5 but
missed again at N = 6 and 7. A trace of slot ownership showed that
old conversations still occupied the idle slots. Allowing only older
histories shorter than 256 tokens helped two of six switches in a
longer run. Prefer the usual idle checkpoint destinations. If none
is available, a merged prompt can replace the least recently used
eligible history of at most one 512-row tile. Exclude active slots,
private snapshots and the newest idle continuation.

### First switch and repeat measurements

Use the [chat settings](#reproduce-the-chat-trace). Launch parent,
revision, revision, parent for each workload. All eight launches
measured 0% GPU activity on three samples and used eight slots and
512/256/56 concurrent, solo and mixed rows. Use network IDs J from
0 through 5 in the first sentence of the system message. Start each
header with four report blocks, then insert `Region A. ` or
`Region B. ` as before.

- For reports, append 1, 2, 3, 1, 2 and 3 more blocks respectively.
  Use the six alternating requests above with speculation disabled.
- For source excerpts, append 450 characters starting at offset
  810 × J from README.md for even J and nlp/gpu/batch_scheduler_step.go
  for odd J. Use automatic speculation and the sequence A, B, A, B.
  Ask “Explain the purpose.”, “Review the limitations.”, “Identify
  the main risks.” and “Give a concise overview.” in separate chats.

Median elapsed ms across 12 paired requests at each position.
The first B request gained 256 cached tokens in every case.

| Workload | First A output | First B output | Last text of first B | Next A output | Next B output |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reports | 618 → 618 | 617 → 313 | 821 → 517 | 188 → 187 | 187 → 186 |
| Source excerpts | 616 → 615 | 613 → 300 | 816 → 504 | 177 → 176 | 175 → 173 |

All 72 report and 48 source responses matched by text digest.
First and last output improved on all 24 first switches. Starting
with the third request, both builds reused the same longer prefixes.
A parked state can disappear when its slot is needed or its KV
pages are evicted. A different request can also lose an old short
continuation when that slot is reused.

### Revisit older conversations

Run revision then parent, with speculation off, on eight distinct
headers numbered 0 through 7 with 5 + (J mod 3) blocks each. Omit
the region marker. Ask the report question with task 0, 1 and 2,
visiting the headers in ascending order twice and descending order
once. Separately, ask “Describe the work of the librarians.” in
ascending order. In reverse order append each actual assistant answer
and ask “Elaborate on the answer.” Both builds had the same cache
counts and response digests on all 40 requests. Only the newest three
continuations hit, reusing 1056 tokens in total. The median first
output across the eight continuations moved from 576 to 575 ms.
These controls do not establish that an older slot will always survive.

Run the branch checks with the checkpoint directory in MODEL35.

```sh
GOAI_TEST_MLX_QWEN36_35B="$MODEL35" go test ./nlp/gpu -count=1 -v -run 'TestMLX4MergedHeaderFork|TestMergedHeaderFork'
```

With a slot already occupied, the branch used the last free slot
and restored exactly one chunk. Only one snapshot buffer was charged
after the merged pass. Both longer headers restored independently.
The branch continuation logits matched separate cold chunks exactly
on the small Metal fixture and full 35B checkpoint.

## Retaining evicted shared headers

Compare `d14ba8e24` with the revised idle-slot policy on Qwen3.6-35B-A3B-4bit,
19-core M2 Pro, 32 GiB and Go 1.27.5. Eight slots held only three
usable shared headers after eight chats. The trace showed KV pages
still present after the recurrent checkpoint buffer was reassigned.
Some idle slots held different versions of the same conversation.

Use the [eight-chat controls](#revisit-older-conversations).
In single-launch trials, protecting the 256-token boundary from
private prompt copies gave four continuation hits. Moving the
longer evicted header into idle storage gave five. Giving these
headers priority when choosing an idle slot gave eight, but lost
four of six first switches between related headers. Preserve the
256-token checkpoint made by the current merged pass while saving
its prompt endpoint.

On eviction, follow the KV page chain back to its root. Only consider
complete shared headers longer than 256 and shorter than 512 tokens.
Copy the recurrent state before reusing its buffer. Record the page
key only after the copy succeeds. A missing terminal page or a new snapshot
for that header removes its priority. Reuse still requires matching
the full chain. Keep the 256 MiB checkpoint budget and existing idle
cache accounting. A slot retaining a header can be reassigned to an
active request, and replacing an older idle history may cost replay.

### Rotation and turnover

For each workload, launch parent, revision, revision, parent with
automatic calibration and speculation off. All launches had eight
slots, 512/256/56 concurrent, solo and mixed rows and three 0% GPU
samples before startup. Use separate processes for the continuation
and revisit controls. For turnover, use the revisit protocol with
two-digit network IDs 00 through 15, then revisit 15 through 08
and finally 08 through 15. Use 5 + (ID mod 3) blocks throughout.
Also rerun the six alternating report families from the
[first-switch comparison](#first-switch-and-repeat-measurements).

Medians in ms over 16 paired requests per row. A hit means the server
reported a positive cached-token count. These hits typically reused
288, 352 or 416 input tokens, leaving the rest to compute.

| Request | Hits out of 16 | First output | Last output |
| --- | ---: | ---: | ---: |
| Continue eight chats in reverse | 6 → 16 | 577 → 225 | 780 → 429 |
| Revisit eight headers in original order | 0 → 16 | 615 → 183 | 817 → 387 |
| Revisit the same eight in reverse | 6 → 16 | 538 → 184 | 743 → 388 |
| After 16 headers, newest eight in reverse | 6 → 16 | 539 → 184 | 743 → 390 |
| Then those eight in ascending order | 6 → 16 | 538 → 184 | 743 → 390 |

All 216 paired response digests matched. Both first and last text
arrived sooner in all 56 pairs gaining a hit. For the 12 first
switches between related headers, both builds reused 256 tokens
each. Median first output moved from 313 to 314 ms. The tests
cover short headers on one model. They do not guarantee eight hits
when active requests occupy the slots or memory pressure evicts KV.

Force the 352-token snapshot out of the checkpoint budget while its
original slot is active. Release the old buffer before restoration.
On the full checkpoint and a small Metal fixture the last slot
remained available, KV reference counts stayed unchanged and every
continuation logit matched the original.

```sh
GOAI_TEST_MLX_QWEN36_35B="$MODEL35" go test ./nlp/gpu -count=1 -v -run 'TestMLX4EvictedSharedHeader|TestMetalEvictedSharedHeader'
```

## Long shared headers

On `c297a4aaa`, the MLX4 decoder stopped following a checkpoint's
KV page chain at 512 tokens. That excluded the default periodic
checkpoint at exactly 512. The policy also protected idle histories
longer than 512 tokens from replacement by unrelated headers.

Use the [eight-chat protocol](#revisit-older-conversations) on
Qwen3.6-35B-A3B-4bit, 19-core M2 Pro, 32 GiB and Go 1.27.5.
Increase the block count to 10 + (J mod 6), giving 659–969 inputs.
In a single-launch screen, lifting just the chain limit kept zero
of eight same-order hits and improved reverse-order hits from two
to four. Letting a comparable idle history yield improved both to
eight. For checkpoints of at least 512 tokens, allow an older idle
history up to one 512-row tile longer than the checkpoint to yield.
Keep the existing protections for active slots, the newest idle
continuation and private snapshots. Bound the chain walk by the
number of resident pages and require the root. This leaves the
memory budget and actual projection widths unchanged.

### Repeated comparison

Launch parent, revision, revision, parent separately for each test.
Use automatic calibration. All launches used eight slots, 512/256/56
concurrent, solo and mixed rows and three GPU samples of 0–3% before
startup. Require 16 outputs. Compare text digests per launch pair,
network and turn. Use the same-order and reverse revisits above.
For the continuation test, use 18 + (J mod 6) blocks and include each
actual generated answer in the follow-up, giving 1187–1497 inputs.
Disable speculation for both report workloads.

For a separate test with automatic speculation, use README.md for
even J and nlp/gpu/batch_scheduler_step.go for odd J, from the parent.
Start the system message with `Task J. Review the following excerpt from FILE. `
and append 2450 + 220 × J characters starting at offset 810 × J.
Ask “Explain the purpose.” in ascending order, then “Review the
limitations.” in separate chats in reverse order.

Medians in ms over 16 paired requests per row. Hits count requests
with at least one reported cached token.

| Request | Hits out of 16 | First output | Last output |
| --- | ---: | ---: | ---: |
| Reports, original order | 0 → 16 | 1125 → 435 | 1331 → 640 |
| Reports, reverse order | 4 → 16 | 1118 → 436 | 1323 → 642 |
| Longer continuations | 4 → 16 | 1830 → 458 | 2036 → 666 |
| Source excerpts | 4 → 16 | 1259 → 595 | 1434 → 772 |

All 112 paired hashes matched, including cold requests. Both first
and last output improved in all 52 pairs gaining a cache hit.
Cold medians for first output changed by at most 2.2 ms across the
three tests. A different access pattern can require replay of an
older conversation displaced by the shared header.

Run the [eviction checks](#rotation-and-turnover) with the full
checkpoint and small fixture. At 352, 512 and 1024 tokens each
restored continuation matched every original logit after the
snapshot buffer was released. The portable page-chain test checks
32 through 2048 tokens and rejects a missing intermediate page.

### Mixed lengths

Use the report revisit test with block counts 5, 35, 6, 36, 7,
37, 5 and 38. Follow task 0 with task 1 in reverse order. Launch
revision, parent, parent, revision. The revision retained all
eight short-header hits across the two launches. Six longer
follow-ups went from zero to 2048 cached tokens. For those six
pairs median first output fell from 3183 to 470 ms and last output
from 3393 to 681 ms. Across all 16 follow-ups the median first
output was almost unchanged at 186 ms because most requests were
already hits. All 32 hashes matched including the first chats.

## Dense Qwen3.5 header reuse

On `e28aadb51`, moving a shared checkpoint into an idle slot and
capturing it inside a prefill pass both checked for a grouped expert
kernel. Dense Qwen3.5 uses the same recurrent state and convolution
history with no routed experts. Test the two operations separately
on the 19-core M2 Pro, 32 GiB and Go 1.27.5.

First allow eviction into idle storage for dense checkpoints. With
eight long report headers, one launch per build, median first output
on same-order revisits fell from 1916 to 655 ms on Qwen3.5-9B-4bit.
Next try capturing a full page inside the first prompt tile, keeping
the original projection widths. The trial reused 320, 384 and 448
tokens on short report headers, but lost a 256-token checkpoint
under pressure. Allow the 256-token boundary on dense models. The
routed decoder still reserves it for the first chunk of a merged pass.

### Dense chat protocol

Use the [chat trace](#reproduce-the-chat-trace) with automatic
calibration, the [revisit questions](#revisit-older-conversations),
temperature zero and 16 output tokens. For short reports, use five
headers with 3 through 7 report blocks, including the below-threshold
control. For long reports use eight with 10 + (J mod 6) blocks.
Disable speculation for the reports. Run in ascending order twice
then in descending order. Compare time from send to first and last
nonempty output and SHA-256 of concatenated streamed text.

For source excerpts use the [long-header protocol](#long-shared-headers)
with automatic speculation. Take 1050 + 60 × J characters at offset
500 × J. On the 9B model launch revision, parent, parent, revision.
Both builds selected 16 slots and 512 prefill rows. Across 16
follow-ups, 289–463 input tokens each, median first output fell
from 1023 to 118 ms and last output from 1409 to 512 ms. Median
first output on the initial chats moved from 1024 to 1027 ms.
All 32 response digests matched.

### Dense report results

Use Qwen3.5-9B-4bit (MLX) and Qwen3.5-4B-MTP-Q4_K_M and
Qwen3.5-0.8B-MTP-Q4_K_M (GGUF). Launch parent, revision, revision,
parent for the short 9B and 0.8B reports and the long 4B reports.
Reverse the order for the other two rows. All used 16 slots.
The 0.8B plan selected 1024 prefill rows and the others selected 512.
The short prompts still fit the 512-row scan limit.

Medians in ms. The same-order revisit includes the 225-token
below-threshold request for each short run. Each row represents
10 paired initial requests and 10 paired revisits for short reports,
16 of each for long reports.

| Model | Reports | First output, initial | First output, revisit | Last output, revisit |
| --- | --- | ---: | ---: | ---: |
| 0.8B | Short | 111 → 112 | 109 → 22 | 192 → 104 |
| 4B | Short | 609 → 617 | 607 → 67 | 896 → 357 |
| 9B | Short | 922 → 922 | 919 → 129 | 1323 → 532 |
| 4B | Long | 1216 → 1216 | 1214 → 449 | 1504 → 741 |
| 9B | Long | 1916 → 1917 | 1915 → 655 | 2320 → 1059 |

On the first 4B short run the 225-token cold control took 122 ms
longer. With launch order reversed the difference was 1.4 ms.
All 218 paired response hashes matched across the report and source
tests, counting both revisit orders. All 124 requests with additional
cache hits improved time to both first and last output. The gains
depend on shared text, available idle slots and matching KV pages.
An older idle history may need more replay.

### Dense state verification

Run the following with the 9B MLX checkpoint directory in MODEL9.

```sh
GOAI_TEST_MLX_QWEN35_9B="$MODEL9" go test ./nlp/gpu -count=1 -v -run 'TestDenseMLXSharedHeader|TestMetalEvictedSharedHeader|TestDenseSharedScanEligibility'
```

Force eviction at 256, 352, 512 and 1024 tokens. Release the original
snapshot buffer before comparing every continuation logit. All matched
exactly. At 11 suffix lengths from 1 to 256, capturing the 256-token
snapshot preserved all cold logits exactly. Restored suffixes retained
every greedy winner with maximum total variation 0.000109.

## Cold short prompts on dense MLX4

The [follow-up sweep](#extending-dense-mlx4-scoring-to-64-inputs)
extends this original 24-input limit to 64.

On the 19-core M2 Pro, 32 GiB and Go 1.27.5, compare `639464bdd`
with scoring the final input token in the same prefill pass as its
neighbors on Qwen3.5-9B-4bit. This saves a separate pass over model
weights. Require paged F16 KV, 32 dense Qwen3.5 layers, width 4096
and resident MLX4 gate projections with 12288 outputs on every layer.
Use a fresh single text prompt of 2–24 tokens. Exclude media,
adapters, control vectors, drafting and MTP. An extension keeps the
existing decode path. The earlier routed limit stays at 12 tokens
for its eligible Q4_K layout.

### Find the crossover

Use streaming completions, no projector, temperature zero, repetition
penalty one, ignore EOS and eight outputs. Check exact token counts.
Time first and last nonempty streamed text. For an exploratory run
enable the combined pass up to 80 inputs. On three histories median
first output went from 102 to 79 ms at 24 tokens but only 102 to
100 ms at 25. At 65 it increased from 207 to 220 ms. Stop at 24.

For the bounded comparison use one slot, context 4096, calibration,
prompt caching and speculation off. Launch revision, parent, parent,
revision. Tokenize three inputs without added special tokens using
the checkpoint tokenizer. Use three copies of
[CONTEXT_TEXT](../internal/benchcompare/serve_workload.py) concatenated,
the first 2500 characters of README.md and the first 2500 characters
of nlp/gpu/batch_prefix.go. Take prefixes of 1 through 26, 32 and 65
tokens. Warm each width with the third input in descending order.
Time one sweep per input, reversing the second. All 168 response
digests matched. Every one of the 138 eligible pairs reached first
text sooner. Medians in ms follow.

| Inputs | Pairs | First output | Last output |
| ---: | ---: | ---: | ---: |
| 2–8 | 42 | 64.9 → 42.2 | 250.4 → 228.2 |
| 9–16 | 48 | 82.1 → 59.6 | 267.9 → 246.0 |
| 17–24 | 48 | 101.3 → 78.4 | 286.9 → 265.1 |

### Automatic serving and prompt reuse

Launch parent, revision, revision, parent with automatic calibration,
speculation and default prompt caching. All selected 16 slots and
512 prefill rows. All automatic and fixed launches began after
three 0% GPU samples. For inputs N = 2 through 25, 32 and 65,
prepend token 1000 + 100 × J + N to the first N − 1 IDs of input
J = 0 or 1 above. Send it fresh, repeat immediately and then append
five tokens from offset 80 of input 2. Require zero hits for fresh
requests and compare both the text digest and cached count by case.

All 312 pairs matched on both checks. Median times in ms across 92
eligible histories per stage follow. First output improved on every
fresh pair. The remaining decode steps still dominate time to last text.

| Stage | First output | Last output |
| --- | ---: | ---: |
| Fresh | 84.44 → 61.28 | 270.25 → 247.15 |
| Repeat | 28.97 → 28.92 | 214.80 → 214.47 |
| Extension | 67.31 → 67.26 | 253.31 → 252.93 |

### Independent distribution check

From each of the three token arrays, take N consecutive IDs at
offsets 0, 31 and 77 for every eligible N. For each of 207 distinct
prompts, compare all vocabulary scores for the prompt and the next
three steps. Force greedy IDs from the separate pass in all runs.
Use a fresh paged GoAI decoder sequence for each pass and a fresh
cache with MLX-LM 0.31.3 on MLX 0.32.0 with floating parameters
set to FP32. Keep the same quantized weights. Use
[mlx_report.compare](../internal/benchcompare/mlx_report.py) for
cosine and total variation. All 828 greedy winners agreed across
the three implementations. Score vectors can differ in rounding.

| Comparison | Minimum cosine | Maximum TV |
| --- | ---: | ---: |
| Separate vs combined | 0.99999969 | 0.000960 |
| Separate vs MLX-LM | 0.99985020 | 0.009622 |
| Combined vs MLX-LM | 0.99983957 | 0.009842 |

Run the full-model replay checks with the 9B checkpoint in MODEL9.

```sh
GOAI_TEST_MLX_QWEN35_9B="$MODEL9" go test ./nlp/gpu -count=1 -v -run 'TestDenseMLXShortPrompt|TestFreshDensePromptSampling'
```

## Cold short prompts on routed MLX4

Compare `dbc244c88` with Qwen3.6-35B-A3B-4bit on a 19-core M2 Pro,
32 GiB and Go 1.27.5. For a single fresh text prompt of 8–31 tokens,
score the final token in the prefill pass. Require the existing
40-layer MLX4 expert layout and support for 24-row grouping from
every resident bank. Use paged F16 KV. Leave draft, MTP, media,
adapter, control-vector and restored-prefix requests on their
existing paths.

### Two crossover points

Repeat the [dense sweep](#find-the-crossover), first trying the
combined pass up to 40 rows. At 24 inputs median first output fell
from 102 to 93 ms, but at 25 it rose from 86 to 101 ms. The parent
had 24 cache rows at 25 inputs, enough to group the expert reads.
Selecting the final token inside prefill lost this grouping. Retain
grouping for the full expert products at 24–31 inputs. The last layer
still scores only the selected row. At 32 rows the dense projections
switch precision, so keep the existing policy from there.

A four-token prompt with IDs 1104, 2, 5805 and 15015 gave different
text on the first request and its immediate replay in both process
orders. The separate pass and FP32 MLX-LM agreed. A second check
using arithmetic token sequences changed greedy winners at three
and four inputs. Exclude prompts shorter than a full eight-row tile.

### Serving checks

Use the dense sweep settings with three histories at widths 1–33,
40 and 65. Warm in descending order and time the three sweeps in
ascending, descending and ascending order. Launch parent, revision,
revision, parent. Pre-launch GPU samples ranged from 0 to 1%.
All 210 response hashes matched and all 144 eligible pairs reached
first text sooner. At 24 inputs the median fell from 102.25 to
74.13 ms. Medians in ms by range follow.

| Inputs | Pairs | First output | Last output |
| ---: | ---: | ---: | ---: |
| 8–16 | 54 | 65.00 → 55.43 | 156.38 → 148.45 |
| 17–23 | 42 | 91.37 → 81.91 | 183.44 → 173.98 |
| 24–31 | 48 | 94.07 → 82.23 | 186.29 → 175.13 |

Use the [automatic comparison](#automatic-serving-and-prompt-reuse)
with lengths 2 through 33 and 65. Launch revision, parent, parent,
revision. All chose eight slots, 512 concurrent, 256 solo and 56
mixed rows with automatic speculation. All 396 text hashes and
cached counts matched. All 96 eligible fresh requests improved
first output, from a median 90.67 to 80.21 ms. Last output fell
from 183.21 to 171.24 ms. Median first output on repeats changed
from 15.70 to 15.66 ms and on extensions from 47.08 to 47.01 ms.

### Routed distribution check

Use the [independent check](#independent-distribution-check) at all
24 eligible widths with the same three offsets and three sources.
The 216 distinct prompts give 864 vocabulary rows. Every greedy
winner agreed with the parent. Both builds agreed with FP32 MLX-LM
on 851 of 864 winners. Both missed the 0.995 cosine threshold on
the same one reference row and stayed within 0.10 total variation.

| Comparison | Minimum cosine | Maximum TV |
| --- | ---: | ---: |
| Separate vs combined | 0.999069 | 0.035476 |
| Separate vs MLX-LM | 0.989198 | 0.091700 |
| Combined vs MLX-LM | 0.989205 | 0.091732 |

Recheck every eligible width and the saved state before the sampling
row with the full model.

```sh
GOAI_TEST_MLX_QWEN36_35B="$MODEL35" go test ./nlp/gpu -count=1 -v -run 'TestRoutedMLXShortPrompt|TestMLX4ExpertSampling|TestMLX4PromptSampleGrouping'
```

### Natural-language chat control

Use the streaming chat endpoint, one user message, thinking off,
16 greedy outputs and automatic server settings. Warm with “How do
libraries manage returns?” and run these prompts in order.

```text
Explain inertia.
Why do leaves change color?
What is the capital of Italy?
Count from one to five.
Name three prime numbers.
Write a haiku about rain.
Define a Go interface.
Where does the Rhine begin?
Translate hello into German.
Wie funktioniert ein Kompass?
List two advantages of caching.
Calculate 72 times 3.
```

Launch revision, parent, parent, revision. The rendered prompts had
16–20 tokens. All 24 pairs had zero cached tokens and identical text.
First output improved in each pair, from a median 83.81 to 77.30 ms.
Last output moved from 280.60 to 276.21 ms.

## Short mapped IQ4_XS prompts on Qwen3.5

Compare `96f627911` on a 19-core M2 Pro, Go 1.27.5, with
Qwen3.5-9B-IQ4_XS.gguf. All 32 feed-forward gates are mapped
4096-input, 12288-output IQ4_XS projections. Use the existing
dense Qwen3.5 sampling path for fresh single prompts from two
through 64 inputs. Preserve the checks for paged F16 KV, media,
adapters, control vectors, drafting, MTP and restored prefixes.
Other gate shapes and formats do not opt in through this policy.

The separate pass rereads the weights for the last token. The
saving shrinks when that token starts an additional tile. At 65
inputs the discovery medians were 204.47 and 204.71 ms. At 32
inputs, including the final token switches the main projections
from FP32 matrix tiles to binary16 operands. A [TinyLlama trial](perf-notes-quant-prefill.md#scoring-short-llama-prompts)
changed a greedy decision at this boundary. Test the actual
checkpoint before enabling the combined path.

### Vocabulary and replay

Use the [dense histories](#find-the-crossover), lengths 2–64
and offsets 0, 31 and 77. Start a new paged sequence per path.
Score the first output and three continuation steps. At each step
feed both paths the greedy ID from separate scoring. For extra
32-input cases, take slices from all three arrays at offsets
0 through 152 with stride four. Deduplicate these slices within
the extra set. Add 24 prompts with IDs 1000 + 17 × position +
73 × prompt index, counting from zero. The extra set can overlap
the original sweep.

Across 2268 vocabulary pairs in the width sweep and 536 extra
pairs, all top tokens matched. Minimum cosine exceeded 0.9999948
and maximum total variation stayed below 0.003008. Rounding
changed low bits. The replay check compares a fresh combined pass
and the state saved just before sampling against separate scoring
at each eligible length.

```sh
GOAI_TEST_IQ4_XS_QWEN35_9B="$MODEL" go test ./nlp/gpu -run '^TestDenseIQ4XSShortPrompt$' -count=1 -v
```

### Server measurements

Use the [fixed comparison](#find-the-crossover) with two measured
histories in opposite length orders. Warm on the third at lengths
2, 3, 8, 9, 10, 16, 17, 18, 24, 25, 26, 31, 32, 33, 40, 41,
48, 49, 56, 57, 64 and 65. Time all lengths from 1 through 65.
Launch parent, revision, revision, parent. Each cell below shows
median milliseconds to first nonempty text.

| Inputs | Parent | Combined |
| ---: | ---: | ---: |
| 2 | 52.04 | 50.20 |
| 8 | 74.95 | 52.51 |
| 16 | 98.39 | 75.93 |
| 24 | 120.45 | 98.23 |
| 25 | 120.41 | 120.78 |
| 32 | 144.43 | 104.21 |
| 48 | 164.59 | 142.85 |
| 64 | 203.88 | 182.02 |
| 65 | 204.25 | 204.65 |

First text arrived sooner on 249 of 252 eligible pairs. The
pooled median fell from 144.45 to 122.03 ms. At 25 inputs, the
extra tile erased the saving. All 260 response digests matched
including the controls.

Repeat the [automatic comparison](#automatic-serving-and-prompt-reuse)
with lengths 2, 3, 4, 5, 7, 8, 9, 10, 12, 16, 17, 18, 21, 24,
25, 26, 29, 31, 32, 33, 34, 40, 41, 48, 49, 56, 57, 64 and 65.
Launch revision, parent, parent, revision. Each chose a single
slot with 262144 context, 512 prefill rows and automatic speculation.
All 348 pairs matched text and cached counts. Across 112 eligible
fresh requests, median first text fell from 122.21 to 103.03 ms
and last text from 316.34 to 294.72 ms. First text changed from
30.47 to 30.45 ms on repeats and 75.77 to 75.71 ms on extensions.

Run llama-server `bb4caa754` twice on the identical GGUF after
the GoAI sweeps. Use the fixed protocol above, 999 requested GPU
layers, flash attention on, 512 batch and microbatch, one slot,
4096 context and prompt caching off. All 260 response hashes
matched. GoAI had lower median first-text latency at all 65
lengths. At 32 inputs llama.cpp took 222.99 ms and GoAI took
104.21 ms. The servers ran in separate processes at different
times. This result applies to this GGUF and workload. The
[native oMLX comparison](#dense-9b-comparison-with-omlx-087)
uses a different four-bit checkpoint.

## Extending dense MLX4 scoring to 64 inputs

Compare `b96036b04` with Qwen3.5-9B-4bit on a 19-core M2 Pro,
32 GiB and Go 1.27.5. Keep the existing dense 32-layer, 4096-wide,
paged F16 KV policy. Require every gate to use the 4096-input,
12288-output MLX4 layout. Only the limit changes, from 24 to 64
fresh input tokens. Mapped GGUF and routed expert limits stay put.

The [original trial](#find-the-crossover) stopped at 24 because
the next token opened a new tile and hardly saved time. Sweep
the rest of the tile too. At 25 inputs, scoring the last row
during prefill took 99.48 ms versus 101.83 ms separately. At 26
the parent now had to open that same tile. It took 122.26 ms
while combined scoring took 99.62 ms. At 65 the combined pass
rose to 220.44 ms versus 207.11 ms separately. Keep the old
schedule from there.

### Native serving comparison

Run the [official oMLX 0.8.7 bundle](https://github.com/jundot/omlx/releases/tag/v0.8.7)
for macOS 26–27 and GoAI on the same MLX shards. Use the
`VLMBatchedEngine` with one slot and cache disabled. Use one
GoAI slot with 4096 context, calibration, speculation, projector
and prompt cache off. Launch oMLX, GoAI, GoAI, oMLX. Each launch
began with three 0% GPU samples.

Use the [dense histories](#find-the-crossover) at 24, 25, 26, 28,
31, 32, 33, 36, 40, 41, 44, 48, 49, 53, 56, 57, 60, 64 and 65
tokens. Warm every length on the third history in descending
order and time the first two in ascending and descending order.
Before timing, decode each prefix and verify that both the local
tokenizer and oMLX's tokenize endpoint recover the exact IDs.
Send text to oMLX and IDs to GoAI. Request eight greedy outputs
and require exact token counts and zero cache hits. Each median
below is in milliseconds over four requests per engine and length.

| Inputs | oMLX first | GoAI first | oMLX last | GoAI last |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 197.91 | 99.97 | 403.32 | 286.48 |
| 32 | 201.03 | 107.33 | 403.81 | 294.36 |
| 40 | 318.48 | 124.52 | 524.75 | 313.05 |
| 48 | 321.60 | 144.52 | 528.80 | 331.87 |
| 56 | 322.24 | 164.35 | 527.80 | 351.99 |
| 64 | 325.55 | 184.64 | 528.46 | 372.37 |

GoAI reached first and last text sooner in all 76 pairs. Pooled
first text was 143.41 ms versus 318.36 ms. Both servers repeated
their own text on all 38 inputs. Only 32 of 76 cross-server
response hashes matched. The timing comparison includes different
decode histories.

### Parent and automatic settings

For the fixed comparison, repeat the [original protocol](#find-the-crossover)
for every width from 23 through 65. Warm on the third history at
2, 3, 8, 9, 10, 16, 17, 18, 24, 25, 26, 31, 32, 33, 40, 41,
48, 49, 56, 57, 64 and 65 inputs. Launch parent, revision, revision,
parent. All 172 response digests matched. Every one of the 160
newly eligible pairs reached first text sooner. Median first text
fell from 167.43 to 144.80 ms and last text from 354.46 to 331.79 ms.

| Inputs | Parent first, ms | Combined first, ms |
| ---: | ---: | ---: |
| 25 | 102.35 | 99.42 |
| 26 | 122.85 | 99.50 |
| 32 | 123.44 | 107.77 |
| 40 | 148.54 | 125.64 |
| 48 | 167.74 | 145.26 |
| 56 | 187.19 | 164.35 |
| 64 | 207.23 | 184.93 |
| 65 | 207.15 | 207.20 |

For automatic settings, use the same lengths as the native comparison
and the [reuse protocol](#automatic-serving-and-prompt-reuse). Launch
revision, parent, parent, revision. Each chose 16 slots, 512 prefill
rows and 31 mixed rows. All 228 pairs matched text and cached-token
counts. Across the 68 newly eligible fresh requests, median paired
first-text savings were 21.98 ms. The two pooled medians were 149.87
and 145.38 ms. Median first text on repeats changed from 29.08 to
29.19 ms and on extensions from 67.65 to 67.70 ms.

### Independent checks for the extended range

Use the [distribution protocol](#independent-distribution-check)
with the same checkpoint and FP32 MLX-LM 0.31.3 on MLX 0.32.0.
For each width from 25 through 64, take each of the three histories
at offsets 0, 31 and 77. Compare all vocabulary scores for the
first output and three continuation steps, forcing IDs from the
separate GoAI pass. All 1440 winners matched across the three
paths. Low bits changed with the order of accumulation.

| Comparison | Minimum cosine | Maximum TV |
| --- | ---: | ---: |
| Separate vs combined | 0.99999352 | 0.000704 |
| Separate vs MLX-LM | 0.99955060 | 0.006255 |
| Combined vs MLX-LM | 0.99956320 | 0.006359 |

For the 38 distinct prompts in the native comparison, also generate
eight greedy tokens independently with MLX-LM. Compare the decoded
text with the streamed responses. GoAI matched all 38 and oMLX
matched 16 per run. These are exact text matches on this workload.
They do not measure general output quality.

Run the full-model replay test with the MLX checkpoint directory
in MODEL9. It checks every length from two through 64, including
the recurrent state restored immediately before the final token.

```sh
GOAI_TEST_MLX_QWEN35_9B="$MODEL9" go test ./nlp/gpu -count=1 -run '^TestDenseMLXShortPrompt$' -v
```

## Short concurrent dense prompts

Compare `36580f4a7` on a 19-core M2 Pro, 32 GiB and Go 1.27.5.
For a fresh batch of two to eight uncached Qwen3.5-9B text requests,
include the last row of each prompt and select those rows for scoring
in a single pass. Keep each sequence's positions and recurrent state
separate. Count all but the sampling rows as prefill. The full batch
must fit the 64-row policy, step budget and recurrent scratch. The
existing single-prompt and mixed decode paths stay available.

When idle, collect peers until the earlier of the estimated batch
filling or 500 µs from the first submission. Use that window only
with at least two queued requests or a shared step within the last
second. A lone request after a quiet second starts immediately. Keep
prompt reuse, media, adapters, preemption, draft and MTP requests
out of the combined pass.

### Separating admission from scoring

First test combined scoring without waiting. In the eight-client,
eight-input MLX4 trial, arrival skew often let the first prompt
start alone. Time until everyone had text barely changed, from
279 to 280 ms. Next try the admission window alone, then the
window with scoring. In the second trial the parent took 284 ms,
the window alone 207 ms and both changes 187 ms. These two-burst
trials isolate mechanisms. Use the reversed comparisons below to
evaluate the final policy.

Also compare keeping the separate pass when including the last
rows crosses 32 total rows. Test client counts and inputs per client
of 2 × 16, 3 × 11, 4 × 8, 5 × 7, 6 × 6 and 8 × 4 on MLX4.
The combined pass reduced median time until everyone received
text at all six shapes. With four clients and eight inputs it took
110 ms versus 142 ms. All 112 paired responses matched.

### Numerical checks

For each of three histories and two through eight clients, use
five groups of prompt lengths. Give all clients three tokens, eight
tokens or the integer part of 64 divided by the client count.
For the two uneven cases give client i either 2 + i tokens or
4 + j + (i mod 3) tokens, with history index j and client index i
starting at zero. Use the [dense histories](#find-the-crossover)
at index (i + j) mod 3 and offset 47 × j + 7 × i.

Compare the combined pass with prefill excluding the last token
of each sequence followed by batched decode. Check sequence lengths
and all vocabulary scores for the initial output and three more
steps forced from separate scoring. There were 105 batches, 525
prompts and 2100 score pairs per checkpoint.

| File | Matching winners | Minimum cosine | Maximum TV |
| --- | ---: | ---: | ---: |
| Qwen3.5-9B-4bit | 2098 | 0.99999931 | 0.001570 |
| Qwen3.5-9B-IQ4_XS | 2100 | 0.99999880 | 0.001285 |

The two changed winners were the same six-token prompt at the
fourth score in two different groups. The separate pass favored
3254 over 1560 by 0.000183 logits. Combined scoring and independent
FP32 MLX-LM both selected 1560. Across all MLX4 scores, separate
and combined scoring matched 2090 and 2092 of the 2100 MLX-LM
winners respectively. Maximum TV versus MLX-LM stayed below 0.015
for both. Near ties can change generated text.

### Client bursts on M2 Pro

Use the [HTTP prompt groups](#http-prompt-groups) protocol with
eight greedy outputs, no prompt reuse and the two files above.
For each launch run two cycles. Test two clients with 8, 12, 16,
24 and 32 inputs each, three with 8 and 16, four with 8, 12 and
16, then eight with 4 and 8. Rotate that order left by three in
the second cycle. Measure from the first send. Compare medians
over four bursts per build. All 352 paired responses matched.
All 24 workloads improved time until everyone received first
text and time until everyone finished.

| File | Clients × inputs | All have text, ms | All finished, ms |
| --- | ---: | ---: | ---: |
| MLX4 | 2 × 8 | 91 → 63 | 328 → 299 |
| MLX4 | 4 × 12 | 214 → 147 | 505 → 453 |
| MLX4 | 8 × 8 | 280 → 186 | 599 → 507 |
| IQ4_XS | 2 × 8 | 150 → 83 | 507 → 466 |
| IQ4_XS | 4 × 12 | 279 → 144 | 655 → 536 |
| IQ4_XS | 8 × 8 | 338 → 184 | 752 → 603 |

The earliest client can wait longer when all clients start together.
For eight clients with eight inputs, median time to the earliest
text rose from 43 to 186 ms on MLX4 and 119 to 184 ms on IQ4_XS.
The largest observed gap between text events fell from 107 to
48 ms on MLX4 and 107 to 62 ms on IQ4_XS.

For MLX4 repeat with automatic calibration, stream count, context
and speculation. Continue disabling prompt reuse. Add a single
eight-input request before the first case, run three cycles per
launch and rotate by three cases each time. Launch revision,
parent, parent, revision. Each chose 16 slots and 512 prefill
rows. All 270 paired responses matched. At eight clients with
eight inputs each, time until all had text fell from 283 to
187 ms and completion fell from 597 to 509 ms. The single-client
control took 42.7 and 43.4 ms to first text and 229.6 and 229.9 ms
to finish.

Use the virtual-clock tests for the admission deadline and the
Metal fixture for sequence lengths, greedy and biased sampling,
log probabilities, continuation logits and token accounting.

```sh
go test -race ./nlp/gpu -run '^Test(PromptPeerWindow|DensePromptGroupBudget|DensePromptGroupSampling|MetalMixedStep)$' -count=3
```

## Short dense Qwen3.5 suffixes

Compare `1c6f51be2` on a 19-core M2 Pro with Go 1.27.5. After
a prefix hit the scheduler used a separate decode pass for the
final input token, even when the remaining rows fit the same
short prompt pass. Let the dense Qwen3.5 scan continue at its
current position and score the final row in that pass. Keep the
snapshot immediately before the sampling row for exact repeats.

Use the existing measured MLX4 and mapped IQ4_XS gate policies.
The limit applies to the remaining 2–64 rows including the final
token. The same choice can apply after a required prompt chunk.
Keep the existing checkpoint, token budget, context shift, media,
MTP, control vector and speculative decoding checks. Routed models
keep their fresh-only policy.

### Checking the continuation state

Use the [dense histories](#find-the-crossover). Start each sequence
with 7, 31 and 64 tokens respectively from the three histories.
Continue each with the next N tokens for every N from 2 through
64. Compare separate final-token decode with scoring all N rows
and saving the state at N − 1. Feed the greedy IDs from separate
scoring to both paths for the next three steps. Compare all
vocabulary entries and verify the resulting sequence length.

| File | Top tokens matched | Minimum cosine | Maximum TV |
| --- | ---: | ---: | ---: |
| Qwen3.5-9B-4bit | 756/756 | 0.99999918 | 0.001066 |
| Qwen3.5-9B-IQ4_XS | 756/756 | 0.99999978 | 0.000664 |

Rounding differs. The full-model tests also release and restore a
31-token prefix, score each suffix, release the resulting sequence
and restore the state before its last token. Check both the combined
scores and replay against the original two-pass result. The first
two-token suffix leaves the replay checkpoint on a full page.

```sh
GOAI_TEST_MLX_QWEN35_9B="$MODEL9" GOAI_TEST_IQ4_XS_QWEN35_9B="$GGUF" go test ./nlp/gpu -run '^TestDense(MLX|IQ4XS)ShortPrompt$' -count=1
```

### Serving suffixes and repeats

Use a single slot, 4096 context, prompt reuse on, no projector,
calibration or speculation. Launch parent, revision, revision,
parent. Use temperature zero, repetition penalty one and ignore
EOS. For each suffix length N, seed the cache with ID 500 + 100 × j
+ N followed by 30 IDs from history j. Request one output. Append
N IDs from offset 80 of the third history, repeat that request,
then append five IDs from offset 110 of the second history. Request
four outputs for each of those three stages. Verify text hashes,
usage counts and cached-token counts.

Warm with j = −1 using the third history at lengths 2, 8, 16, 24,
32, 40, 48, 56 and 64. Use j = 0 for ascending lengths and j = 1
for descending. Sweep 1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 16, 17,
18, 24, 25, 26, 31, 32, 33, 40, 41, 48, 49, 56, 57, 64 and 65.
Each cell gives median ms to first text across four requests.

| New inputs | MLX4 parent | MLX4 combined | IQ4_XS parent | IQ4_XS combined |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 54.27 | 35.25 | 55.35 | 51.96 |
| 5 | 66.47 | 43.35 | 74.46 | 51.97 |
| 8 | 66.65 | 43.70 | 76.59 | 53.83 |
| 16 | 84.37 | 61.48 | 99.45 | 77.56 |
| 24 | 102.94 | 80.00 | 122.28 | 99.48 |
| 25 | 103.03 | 100.88 | 122.21 | 121.79 |
| 32 | 124.28 | 109.04 | 145.78 | 105.93 |
| 64 | 208.68 | 186.17 | 205.84 | 183.36 |

All 864 pairs matched text and cached counts. Among the 100 eligible
extensions per file, first text improved on 100 MLX4 and 98 IQ4_XS
requests. Repeats changed by less than 0.1 ms in the median.

For automatic MLX4 serving, use a 64-token seed and lengths 1, 2,
3, 5, 8, 12, 16, 24, 25, 31, 32, 33, 48, 56, 64 and 65. Launch
revision, parent, parent, revision. Each chose 16 slots and 512
prefill rows. All 256 pairs matched. Each of the 56 eligible first
extensions improved. Median first text for those extensions fell
from 104.24 to 92.40 ms and for the second follow-up across all
64 cases from 68.15 to 45.68 ms.

For a longer MLX4 control use the fixed settings and seed lengths
512 and 1024. Use the seed length as the first ID and fill the
rest from the repeated first history. Append ID 3000 + N and
N − 1 IDs from offset 80 of the third history. Repeat and extend
as above. Use lengths 2, 3, 5, 8, 16, 24, 31, 32, 33, 40, 48, 56,
64 and 65 in that order. All 168 branch, replay and follow-up
pairs matched text and cached counts.

Inspect the counts before attributing the timings to a suffix.
After the two-token branch and its follow-up, the three-token
branch reused zero of 512 tokens and 992 of 1024 on both builds.
The 512-token case took about 1.3 seconds on both. This experiment
changes scheduling after a hit and leaves prefix retention unchanged.

For an independent check, run the complete MLX4 histories from the
continuation test through FP32 MLX-LM 0.31.3 on MLX 0.32.0 with
the same forced IDs. Both GoAI schedules matched all 756 top
tokens. Maximum TV against MLX-LM was below 0.01548 for separate
scoring and 0.01537 for combined scoring.

## Keeping a live Qwen3.5 prefix for sibling requests

The [suffix sweep](#short-dense-qwen35-suffixes) exposed a miss
on the second branch from a 512-token seed. The seed had a prompt
checkpoint at 511, immediately before its sampling token. The live
slot knew all 512 tokens. After a successful extension, its scan
state had advanced and the private prompt snapshot had been replaced.
The stored KV pages alone could not restore the recurrent state.

When a longer request actually takes over a live prefix, save the
current scan before appending. Wait until admission has applied the
request's cache limits. Skip a restored checkpoint, a preempted
request and exact replay. Use the existing dense header threshold
of 256 tokens. Keep the existing paged checkpoint allocator, owner
limits and eviction policy. A partial page uses the existing copy
for a writable branch. A trial saving only full pages recovered the
512-token case but still missed at 511.

For the tested 9B files this can use another 50.25 MiB recurrent
snapshot within the existing 256 MiB budget and one KV page for an
unaligned end. Skip slot-only caching, disabled checkpoints, a
single-checkpoint limit and byte limits below two snapshots. Keep
routed models, MTP, adapters and media on their existing paths.

### Branch sequence

Compare `13c5eabed` and the revision on a 19-core M2 Pro with
Go 1.27.5. Use one slot, 4096 context, prompt reuse on, temperature
zero, repetition penalty one and EOS suppressed. Disable calibration,
speculation and the projector. Launch parent, revision, revision,
parent. For each seed length S in 255, 256, 384, 511, 512, 513 and
1024, send ID S followed by S − 1 IDs from the repeated first
[dense history](#find-the-crossover). Request one output so that
the live slot ends exactly at S.

In order, branch from that seed with N = 2, 3 and 5 new tokens.
Append ID 3000 + N and N − 1 IDs from offset 80 of the third history.
For each branch, send it, repeat it, then append five tokens from
offset 110 of the second history. Request four outputs each time.
Compare text hashes, restored counts and latency at every stage.
The first extension pays for the snapshot. The three-token branch
shows whether the seed survived.

### First text after branching

Median milliseconds over two processes per build and file for
the three-token branch follow. The count column gives the number
of cached tokens before and after the change on both files.

| Seed | Cached | MLX4 parent | MLX4 revised | IQ4_XS parent | IQ4_XS revised |
| ---: | --- | ---: | ---: | ---: | ---: |
| 255 | 0 → 0 | 711.20 | 711.99 | 879.09 | 794.06 |
| 256 | 0 → 256 | 709.99 | 46.04 | 784.75 | 53.62 |
| 384 | 0 → 384 | 1012.88 | 46.46 | 1147.04 | 54.50 |
| 511 | 0 → 511 | 1303.21 | 63.73 | 1722.81 | 79.79 |
| 512 | 0 → 512 | 1307.57 | 46.56 | 1714.55 | 54.78 |
| 513 | 512 → 513 | 46.36 | 46.29 | 55.06 | 54.74 |
| 1024 | 992 → 1024 | 158.79 | 49.85 | 162.20 | 54.40 |

At 512 tokens, the first two-token extension rose from 35.11 to
36.23 ms on MLX4 and 52.93 to 53.80 ms on IQ4_XS. The extra copy
can cost more than it saves if no sibling arrives or a previous
checkpoint already covers almost the entire prefix, as at 513.
The 255-token control keeps the original dispatch.

Repeat on MLX4 with automatic settings, seed lengths 256, 511,
512 and 1024 and launch order revision, parent, parent, revision.
All launches chose 16 slots. Three used 512 prefill rows and one
revision launch used 256. At 512 tokens first text on the sibling
fell from 1300.99 to 46.55 ms. All 360 paired responses across the
fixed and automatic runs matched text, including 36 seed pairs.
No branch, repeat or follow-up lost cached tokens.

### Score and budget checks

Seed a single slot with 256, 270, 383, 480, 511, 512, 513, 544
and 1024 tokens. Append the first five IDs from the second history,
then branch with eight IDs from the third, then return to the first
branch. Use one output each time. Compare all 248320 scores of the
returning branch against its original live continuation. All 27
vectors matched exactly across MLX4, IQ4_XS and Q4_K_M on
Qwen3.5-9B. Snapshot storage peaked at 263454720 bytes per decoder.
At 511 tokens the sibling reused 511 and the returning branch
reused its longer 512-token checkpoint.

```sh
go test -race ./nlp/gpu -run '^Test(MetalLivePrefixBranch|MetalSlotOnlyCache|MetalPromptCheckpointLimit)$' -count=1
```

## Live prefixes on routed MLX4

Apply the [live branch protocol](#branch-sequence) to
Qwen3.6-35B-A3B-4bit on a 19-core M2 Pro, Go 1.27.5.
Compare `2bed78cca` with retaining live recurrent state for the
grouped MLX4 expert path. A checkpoint at 256 tokens can preserve
an actual continuation. The [idle slot policy](#retaining-evicted-shared-headers)
still reserves that boundary for a merged pass. Keep the existing
snapshot limits and fallbacks. Each additional snapshot here costs
62.81 MiB within the 256 MiB budget. An unaligned end can also
require a KV page copy.

### Serving results

Median milliseconds to first text over two processes per build.
The first extension has two new tokens. Its sibling has three.
The last column reports sibling hits in tokens.

| Seed | First extension | Sibling | Cached |
| ---: | ---: | ---: | ---: |
| 255 | 32.14 → 32.25 | 410.32 → 411.71 | 0 → 0 |
| 256 | 28.50 → 31.74 | 408.93 → 39.86 | 0 → 256 |
| 384 | 29.44 → 31.21 | 553.57 → 37.72 | 0 → 384 |
| 511 | 30.59 → 31.13 | 716.87 → 45.93 | 0 → 511 |
| 512 | 30.07 → 30.52 | 717.97 → 38.28 | 0 → 512 |
| 513 | 29.05 → 32.36 | 45.18 → 37.95 | 512 → 513 |
| 1024 | 29.61 → 30.97 | 156.40 → 38.22 | 992 → 1024 |

The first extension can pay for a snapshot even when no sibling
arrives. All 14 seeds and 122 of 126 subsequent responses matched
text. The five-token branch after 511 inputs and its immediate
repeat differed in both process pairs. Neither build changed its
answer on repeat. No request lost cached tokens.

With automatic planning, repeat at 256, 511, 512 and 1024 inputs
in revision, parent, parent, revision order. Each launch chose
eight slots, 512 prefill rows and 56 mixed rows. The three-token
sibling at 512 inputs fell from 720.60 to 39.86 ms. All 80 response
pairs including seeds matched. The automatic parent returned the same
text as the revision on the five-token branch at 511.

### Direct continuation as a cache oracle

Compare three histories in separate single-slot processes. Use
the same seeds and five-token branch, adding seed lengths 270,
383, 480 and 544 and omitting 255. In the first process follow
each seed directly with the five-token branch. In the second,
run the two- and three-token branches, repeats and follow-ups
first. In the third, evaluate the five-token branch cold. Generate
four greedy outputs and save all 248320 scores per step.

The direct and restored runs produced byte-identical scores on
all 40 rows. Cold evaluation can use different projection widths
and change expert selection. At 511 inputs its second token was
1267, while direct and restored scoring both chose 2738. FP32
MLX-LM 0.31.3 on MLX 0.32.0 chose 4532 with both a split and an
uninterrupted prompt. Stop comparing after a token differs to
avoid comparing different histories.

For the 38 comparable rows force the direct IDs into MLX-LM
after the initial scores. With the split prompt the restored and
cold runs each matched 36 reference winners. Two restored and
four cold rows missed the cosine ≥ 0.995 or total variation ≤ 0.10
checks. The worst restored cosine was 0.99029 and maximum TV
was 0.13788. Cache fidelity and cross-engine agreement are
separate results for this model.

### Natural-language control

Use 12 reports of 256, 270, 300, 351, 384, 420, 479, 480, 500,
511, 512 and 544 tokens. Start with `Report J. Read these notes on weekly library transfers. `
where J starts at one, then repeat CONTEXT_TEXT ten times. Truncate
to the requested length and replace the last ID with a period.
After the one-output seed, first append ` Give a short title for the report.\nTitle`.
Then branch from the seed with one of ` Which items are exchanged?\nAnswer`,
` What metrics are tracked?\nAnswer` and ` How often are results reported?\nAnswer`
in rotation. Use actual newlines and request eight greedy outputs.

Run a separate parent process without the title request as a live
control. All 12 revised branches recovered the full seed. The
parent with the title request had 11 misses and one partial hit.
Median first text across the 12 questions was 574.49 ms on the
parent, 54.67 ms after restoration and 50.88 ms on the direct
continuation. All 12 eight-token responses matched across the three
runs and split-input FP32 MLX-LM. The responses include formatting
tokens, so this check says little about longer answers.

Run the live branch test with the 35B MLX checkpoint in MODEL35.

```sh
GOAI_TEST_MLX_QWEN36_35B="$MODEL35" go test ./nlp/gpu -run '^Test(RoutedMLXLivePrefixBranch|MetalLivePrefixBranch|RoutedLiveHeaderPolicy)$' -count=1
```

## Short live prefixes under cache pressure

Compare `b2baa8330` on a 19-core M2 Pro, Go 1.27.5. At 255
tokens the [live branch protocol](#branch-sequence) still recomputed
the whole prefix. Test retaining live state from the first full
32-token page. The new range is 32 through 255 tokens. The existing
model, paging, cache, media and adapter checks still apply.

### Admission and eviction are separate decisions

Start a single MLX4 slot and seed independent histories of lengths
512, 384, 320, 288, 64, 80, 96, 112, 128, 144, 191, 224 and 255.
Use the [seed formula](#branch-sequence) and one output. After each seed append
IDs 1200 + i and 1402, with i the zero-based history index. Revisit
288, 320, 384 and 512 in that order, appending 4001, 109 and 101
to the original seed. Require the exact cached count for a full hit.

The parent retained two of four long histories. Lowering the
admission threshold alone lost both. Marking only newly saved
short branches for early recycling kept two, but failed on later
short branches. A trace of lengths, owners and state counts showed
that ordinary replay snapshots for short prompts filled the pool.

Classify a checkpoint by the length its page covers. For supported
models, first look for a short private replay in an idle slot
at the global limit. A 16-slot trial filled all five buffers with
private states. Looking only at the shared page table left no room
for the next branch. If no private candidate exists, prefer the
oldest short page checkpoint apart from shared headers and queued
branch points. At the per-slot limit consider only that slot's page
checkpoints. Skip a speculative short
snapshot when no eligible storage is available. Preserve the byte
limit, shared-header priority and disk spill path.

Run `TestMetalQueuedCheckpointBudget` alongside isolated branch
measurements. Treating every short non-shared page as cheap to
evict lost 96- and 108-token hits for siblings already in the queue.
Protecting every prior branch instead filled the pool after repeated
hits. The 255-token automatic sibling reverted to a miss at 708 ms.
Track whether the scheduler explicitly saved a branch for followers.
Exclude these checkpoints from preferential recycling, while keeping
ordinary hits eligible. Check both queue behavior and sustained
reuse after filling the pool.

In revision, parent, parent, revision order the new policy retained
288, 320 and 384 tokens on both passes. The parent retained only
288 and 320. First text on the 384-token revisit fell from about
1010 to 45 ms. Both missed at 512. This policy still spends one
recurrent snapshot per saved prefix and can evict a shorter history
earlier.

### Branch latency

Use the [branch sequence](#branch-sequence) with lengths 31, 32,
48, 63, 64, 65, 96, 127, 128, 160, 192, 224, 255 and 256. Compare
two processes per build and file. The table shows median milliseconds
to first text on the three-token sibling.

| Seed | MLX4 parent | MLX4 revised | IQ4_XS parent | IQ4_XS revised | 35B parent | 35B revised |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 31 | 133.63 | 133.82 | 126.00 | 124.84 | 144.08 | 141.95 |
| 32 | 125.55 | 44.95 | 124.22 | 52.90 | 129.48 | 37.32 |
| 63 | 244.92 | 45.90 | 246.92 | 53.35 | 171.18 | 37.52 |
| 64 | 243.53 | 45.39 | 243.50 | 53.47 | 172.31 | 37.85 |
| 96 | 320.99 | 45.42 | 324.18 | 53.11 | 220.32 | 38.61 |
| 128 | 414.96 | 45.52 | 418.34 | 53.15 | 266.34 | 37.77 |
| 192 | 553.01 | 45.70 | 597.97 | 53.10 | 350.89 | 38.55 |
| 224 | 629.96 | 45.87 | 680.69 | 53.22 | 393.54 | 38.58 |
| 255 | 709.82 | 45.51 | 793.01 | 53.18 | 411.85 | 39.20 |
| 256 | 45.13 | 45.72 | 53.55 | 53.26 | 38.87 | 39.38 |

MLX4 and IQ4_XS are Qwen3.5-9B. The routed model is Qwen3.6-35B-A3B
MLX4. At 255 tokens the first extension rose from 34.98 to 36.46 ms,
52.73 to 54.05 ms and 28.99 to 31.69 ms respectively. The benefit
requires a later branch. A cold prompt gains nothing from this reuse.

Repeat with automatic settings at 31, 32, 63, 64, 96, 128, 191,
224, 255 and 256 tokens. The dense MLX4 planner selected 16 slots
and the routed planner eight, both with 512-token prefill. Pool
capacities varied between launches. Reverse the launch order for
the routed model. At 128 and 255 tokens, dense sibling first text
fell from 414.42 to 46.00 ms and 707.43 to 46.13 ms. Routed sibling
first text fell from 272.21 to 40.35 ms and 403.97 to 39.76 ms.

### Checking restored state

All 124 seed text pairs matched. No branch lost cached tokens.
All 504 dense fixed-plan and 180 dense automatic branch text pairs
matched. Routed text matched in 250 of 252 fixed and 178 of 180
automatic pairs. Each difference was the same follow-up after
extending the three-token branch of a 32-token seed by five tokens.
Both builds reported 34 cached tokens. The parent had recomputed
the sibling from scratch, giving a different numerical history.

Omit the two-token branch to continue directly from the live seed.
Both builds then agreed with the revised output. Independent MLX-LM
with float32 model dtype and greedy decoding returned IDs 421, 8311,
303 and 264 for input splits (32, 3, 5), (32, 2, 6) and (40).
This checks the changed example. It does not guarantee identical
text across prefill schedules.

Separately, use one output per request and record the full score
vector for the seed plus the first five IDs of the second history.
Visit a sibling using the first eight IDs of the third history, then
return to the five-token suffix. Require a seed-length hit each time.
For all 13 lengths from 32 through 256 in the fixed sweep across
all three files, every restored vector matched direct continuation
exactly (39 comparisons of 248,320 scores each).

The tables describe the initial short-prefix policy. After protecting
queued checkpoints, the automatic dense 255-token sibling took
46.75 ms versus 707.59 ms on the parent. All 200 dense automatic
and 60 pressure requests on the revision reproduced the original
candidate's cached counts and text hashes.

## Short routed MLX4 suffixes

Compare `753f28144` with Qwen3.6-35B-A3B-4bit on a 19-core M2 Pro,
Go 1.27.5. The scheduler scored the final token inside prefill for
fresh prompts of 8–31 rows. On a hit it required a separate decode
for the same row count. The expert dispatch also checked for a
zero starting position. Change both decisions together for the
existing supported MLX4 banks. Keep the 8-row minimum and stop
before the precision change at 32 rows.

### Check the rows reaching each kernel

With 24 new inputs the parent processed 23 cache rows, one below
the expert grouping threshold. Including the sampling row reaches
24. Group the full routed layers and still select only the final
row for the last layer. At 25 inputs both schedules can group.
Use 7 and 32 inputs as controls. Verify cache hits and the next
extension, since the prompt snapshot precedes the sampling row.

Use the [three histories](#find-the-crossover), streaming completions,
temperature zero, repetition penalty one, EOS suppressed, prompt
reuse on and no projector. For history index J of 0 then 1, sweep
N from 7 to 32 then 32 to 7 respectively. Seed with ID 500 + 100J + N
and the first 30 tokens of history J. Request one output. Append N
tokens starting at offset 80 of the third history, repeat that
request, then append five tokens from offset 110 of the second
history. Request four outputs at each stage. Warm each process with
J = −1 (third history) and N of 8, 16, 24, 31 and 32.

Use one slot, context 4096, speculation and calibration off, launching
parent, revision, revision, parent. Reverse this order with automatic
planning. All launches had three GPU samples at 0% utilization.
Automatic planning chose eight slots, 512 prefill and 56 mixed rows,
with varying KV capacities. Median milliseconds to first nonempty
text after a 31-token hit follow.

| New inputs | Fixed parent | Fixed revised | Auto parent | Auto revised |
| ---: | ---: | ---: | ---: | ---: |
| 7 | 48.46 | 48.77 | 49.38 | 49.36 |
| 8 | 51.92 | 42.33 | 51.92 | 42.65 |
| 16 | 76.79 | 67.76 | 77.21 | 68.16 |
| 23 | 100.86 | 91.60 | 101.04 | 92.45 |
| 24 | 103.45 | 76.03 | 104.41 | 78.25 |
| 25 | 87.24 | 81.75 | 88.10 | 82.09 |
| 31 | 100.50 | 89.87 | 100.70 | 91.37 |
| 32 | 102.12 | 101.71 | 102.95 | 103.35 |

All 192 eligible pairs reached first text sooner. Across 8–31 inputs,
median first and last text fell from 88.20 and 128.19 to 79.13 and
120.25 ms fixed, and from 89.42 and 129.54 to 80.05 and 121.60 ms
automatic. These are short continuation measurements.

### Follow-up and score checks

All 832 timed request pairs agreed on cached counts. Text matched
in 828. All four differences were the five-token follow-up with
J = 0 and N = 24. Both schedules restored 54 tokens. Independent
float32 MLX-LM gave the revised IDs 421, 557, 5158 and 310 for
splits (31, 24, 5), (31, 23, 6) and (60).

Separately continue 7, 31 and 64 tokens of the respective histories
with the next 8 through 31 tokens. Compare the full score vectors
at the end and after each of three teacher-forced greedy steps
from the parent. All 288 top tokens agreed between GoAI paths.
Minimum cosine was 0.9991277 and maximum total variation was 0.03364.
Against continuous float32 MLX-LM both schedules matched 285 of 288
top tokens with identical disagreement positions. Cache reuse does
not imply bitwise equivalence across schedules.

```sh
GOAI_TEST_MLX_QWEN36_35B="$MODEL35" go test ./nlp/gpu -count=1 -run 'TestRoutedMLXShortPrompt|TestMLX4ExpertSuffixBudget|TestMLX4ExpertSampling|TestMLX4PromptSampleGrouping'
```

## Short dense bursts with prompt reuse enabled

Compare `20f1e5088` with Qwen3.5-9B-4bit and Qwen3.5-9B-IQ4_XS
on a 19-core M2 Pro, Go 1.27.5. Before cache lookup the scheduler
excluded requests allowing reuse from the [peer window](#short-concurrent-dense-prompts).
That restriction belongs at scoring time, where private snapshots
must survive. Allow these requests to join the same admission window
and keep separate final-row scoring for them.

When idle, wait only if at least two requests are queued or a shared
step occurred within the last second. Stop at the existing target or
500 µs from submission. A single request after a quiet second starts
immediately. A timer can wake late. Verify timing with
`TestPromptPeerWindow` and private replay eligibility with
`TestDensePromptGroupBudget`.

### Measure the entire burst

Use streaming completions, no projector, prompt caching enabled,
temperature zero, repetition penalty one, EOS suppressed and eight
outputs. Start K clients behind a barrier. Record each client's
first and last nonempty text relative to the earliest start in the
burst. Compare both the first client and time until everyone has text.
Also measure the largest gap between consecutive nonempty chunks.

Run three rounds R = 0, 1, 2. Use the first N tokens of the first
[dense history](#find-the-crossover), replacing token zero with
4000 + 2000R + 200K + 9N + i for zero-based client i. Require zero
hits. Warm with one 37-token request at R = −1. Rotate each list
of (K, N) pairs left by 3R.

- For fixed MLX4 use (2, 8), (2, 12), (2, 16), (2, 24), (2, 32),
  (3, 8), (3, 16), (4, 8), (4, 12), (4, 16), (8, 4), (8, 8).
- For automatic MLX4 and fixed IQ4_XS use (1, 8), (2, 8), (3, 8),
  (4, 4), (4, 8), (4, 12), (4, 16), (6, 8), (8, 4), (8, 8).

Fix eight slots, context 2048, calibration and speculation off.
Launch parent, revision, revision, parent. Reverse this for automatic
planning, which selected 16 slots and 31 mixed rows. Each launch
started with three 0% GPU samples. Medians in milliseconds over six
bursts per build follow. The final column is the maximum observed
gap across those bursts.

| Plan | Clients × inputs | Earliest text | Everyone has text | All finished | Max gap |
| --- | --- | ---: | ---: | ---: | ---: |
| Fixed MLX4 | 8 × 8 | 44.8 → 213.7 | 286.9 → 214.1 | 605.1 → 533.9 | 107.6 → 47.6 |
| Auto MLX4 | 1 × 8 | 44.2 → 45.0 | 44.2 → 45.0 | 230.6 → 231.3 | 28.6 → 28.6 |
| Auto MLX4 | 4 × 12 | 123.8 → 189.4 | 246.2 → 189.6 | 534.9 → 494.4 | 107.8 → 45.8 |
| Auto MLX4 | 8 × 8 | 44.6 → 214.1 | 287.5 → 214.5 | 605.8 → 534.8 | 107.4 → 48.3 |
| Fixed IQ4_XS | 4 × 8 | 159.8 → 181.5 | 217.4 → 182.3 | 606.6 → 571.7 | 59.0 → 108.7 |
| Fixed IQ4_XS | 8 × 8 | 59.3 → 225.4 | 343.3 → 225.8 | 756.3 → 644.1 | 122.7 → 66.5 |

The first client can wait substantially longer for a shared GPU
pass. The change favors completing the burst. Across four to eight
clients, 111 of 114 pairs got text to everyone sooner. All 792
response hashes matched. A fixed MLX4 trial requiring two requests
already queued even after a shared step improved that metric by
only 0.76% at the median across four to eight clients. With eight
clients and eight inputs it took 286.5 ms versus 287.0 ms.

### Repeat and extend

On fixed MLX4 use four, eight, two and one clients in that order
for three rounds. Send ID 1000 + 100R + 10K + i and the first seven
tokens from history i mod 3. Repeat, then append five tokens from
offset 110 of the second history. Compare text and cached counts
across the same four launches. All 270 response hashes matched.
At eight clients the five snapshot buffers could not cover every
request. The revision reused 210 tokens across six repeat bursts
versus 196, and 210 versus 182 on extension. Median time until
everyone saw text on extension fell from 326.5 to 239.9 ms.

## Batched scoring with private replay

Compare `56c1fad04` on a 19-core M2 Pro, Go 1.27.5. After admission,
a dense Qwen3.5 burst still needed a separate pass for the final
tokens when prompt reuse was enabled. Share projections and attention
for the whole batch. Split the recurrent scan and convolution history
immediately before each sampling row, save the surviving snapshots
and advance the last rows together.

### Prove that the scheduler reaches the kernel

The first prototype produced almost identical timings. Four MLX4
clients with eight inputs each all received text in 145.2 ms versus
145.1 ms. The direct Metal test alone missed the reason. Prefix
discovery sizes the dependency lists even when no requests share a
prefix. Check the actual waits and required stops. Keep requests with
dependencies or queued branches on the separate path.

Use the existing two to eight client and 64 total row limits. Require
all requests to start fresh with the same reuse policy. With reuse,
limit each to 2–32 tokens so the snapshot covers a partial page.
Reserve all buffers before recording any copies. A later reservation
can take a buffer from an earlier request. Attach only the surviving
buffers and publish the token prefixes after a successful pass.
Exercise one and three buffers for three unequal prompts with
`TestMetalDenseBatchReplay`. Exercise empty dependency lists, real
dependencies and page boundaries with `TestDensePrivateReplayBudget`.

### Latency and output

Repeat the [burst protocol](#measure-the-entire-burst), using the
automatic shape list for all three plans. Use an eight-slot fixed
plan for IQ4_XS and the fixed MLX4 run. Automatic MLX4 selected
16 slots with 31 mixed rows. Each row below shows median milliseconds
over six bursts per build. The last column gives the maximum observed
gap between nonempty text chunks.

| Plan | Clients × inputs | Earliest text | Everyone has text | All finished | Max gap |
| --- | --- | --- | --- | --- | --- |
| Auto MLX4 | 2 × 8 | 93.0 → 64.2 | 93.1 → 64.6 | 329.3 → 300.9 | 36.3 → 42.7 |
| Auto MLX4 | 4 × 4 | 106.0 → 69.2 | 106.2 → 69.4 | 410.9 → 375.2 | 45.7 → 46.3 |
| Auto MLX4 | 8 × 8 | 214.3 → 192.8 | 214.7 → 193.9 | 536.1 → 515.6 | 48.2 → 81.9 |
| Fixed IQ4_XS | 4 × 8 | 183.3 → 110.4 | 183.4 → 110.6 | 573.7 → 502.1 | 56.8 → 57.3 |
| Fixed IQ4_XS | 8 × 8 | 225.6 → 190.3 | 225.9 → 190.6 | 644.1 → 609.9 | 61.0 → 61.9 |
| Fixed MLX4 | 4 × 8 | 145.0 → 113.3 | 145.1 → 113.5 | 449.3 → 420.0 | 44.6 → 46.0 |

For three to eight clients, time until everyone saw text improved
in 140 of 144 paired bursts. Completion also improved in 140 pairs.
The largest observed streaming gap sometimes increased. This reduces
the cost of a shared pass but does not restore the earliest-client
latency of starting the first request separately.

All 792 fresh response hashes matched. Repeat the fixed MLX4
[replay and extension protocol](#repeat-and-extend). All 270 hashes
matched and total cached tokens agreed per shape and stage. Both
builds restored 210 tokens over six eight-client repeat bursts
and another 210 on extension.

### Numerical and eviction checks

Use the [short concurrent prompt matrix](#short-concurrent-dense-prompts)
with private replay enabled. Compare separate scoring with batched
scoring, including three teacher-forced steps. Compare each winner
pair against the archived uncached experiment as well. After release,
restore every retained prompt and score the sampling row again.
Require the number retained to equal the smaller of the group size
and the five-buffer capacity.

| File | Matching winners | Min cosine | Max TV | Restored winners | Max restored TV |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLX4 | 2098/2100 | 0.99999931 | 0.001570 | 435/435 | 0.002121 |
| IQ4_XS | 2100/2100 | 0.99999880 | 0.001284 | 435/435 | 0.000874 |

Every winner pair reproduced the earlier uncached result. The two
differences were the same six-token prompt at step four in two groups.
The archived FP32 MLX-LM reference and batched path selected 1560
while separate scoring selected 3254. Near ties can change output.

## Batched suffixes across replay boundaries

Compare `88c8c6ba0` on a 19-core M2 Pro, Go 1.27.5. After a hit,
budget only the remaining rows of each independent dense Qwen3.5
prompt. Retain the full token history up to the sampling row for
replay. Respect intermediate checkpoints, dependencies, context
and the existing 64-row cap. Prefill metrics exclude cached tokens
and the final sampling rows.

### Vary the checkpoint location independently

An initial experiment allowed only private tails. Four clients
continuing seven cached tokens with six inputs got text in 90.1 ms
versus 128.2 ms on fixed MLX4. But at 31 cached tokens plus two
inputs only one of four immediate repeats hit, just like the parent.
The snapshot belongs to the first 32 tokens, one before the end
of the request. The separate path tried to retain both older
private states and new page snapshots in a five-buffer pool.

Reserve the slot buffers before recording the scan. After the pass,
transfer each surviving buffer to the completed page or return it to
its slot with the entire private prefix. This can replace an older
private snapshot. Test the original seed again after the extension.

Use the [burst settings](#measure-the-entire-burst), including eight
greedy outputs and the same two launch orders. Start each stage
behind a client barrier. For case J, round R and client i, all
zero-based, send ID 2000 + 100R + 10J + i followed by P tokens from
history i mod 3. Append N − 1 tokens from offset 90 of history
(i + 1) mod 3. With P restored rows, N includes the seed's sampling
row. Repeat this request and then append five tokens from offset 110
of the second history. Run cases in order for R = 0 and reverse
order for R = 1. Compare hashes and cached counts at every stage.

For automatic MLX4 and fixed IQ4_XS use (clients, P, N) of (1, 7, 6),
(2, 7, 6), (4, 7, 6), (4, 15, 2), (4, 15, 16), (4, 31, 2),
(4, 31, 3), (4, 31, 8), (2, 63, 8) and (4, 64, 6).
Automatic planning selected 16 slots and 31 mixed rows. Medians
below measure milliseconds until every client saw text over four
bursts per build.

| Clients | P | N | Stage | MLX4 | IQ4_XS |
| ---: | ---: | ---: | --- | ---: | ---: |
| 1 | 7 | 6 | Extend | 46.8 → 46.1 | 59.6 → 59.2 |
| 2 | 7 | 6 | Extend | 90.8 → 66.8 | 135.2 → 87.1 |
| 4 | 15 | 2 | Extend | 92.0 → 54.1 | 116.1 → 68.0 |
| 4 | 31 | 2 | Extend | 92.1 → 53.7 | 116.5 → 67.8 |
| 4 | 31 | 2 | Repeat | 415.4 → 49.9 | 376.8 → 61.8 |
| 4 | 31 | 8 | Extend | 149.5 → 118.5 | 186.5 → 115.1 |
| 4 | 64 | 6 | Extend | 129.4 → 90.3 | 163.8 → 114.4 |

All 72 concurrent first extensions reached first and last text for
everyone sooner. All 1,056 response hashes matched. For each file
the 32-token repeat hit 16 times versus four on the parent. Other
cached counts matched.

### Four-client boundary sweep

On fixed MLX4 use (4, 31, 2), (4, 30, 3), (4, 27, 6), (4, 63, 2),
(4, 59, 6), (2, 31, 2) and (4, 31, 3). Add a fifth stage revisiting
the original seed. Across the first five cases, immediate repeat
hits rose from 26/80 to 80/80. Median first text for everyone fell
from 434.9 to 49.9 ms and completion from 717.0 to 356.3 ms.
Both builds missed all 80 original seed revisits. At two clients
both retained all repeats and first text went from 37.0 to 38.1 ms.

Of 520 response pairs, 519 matched. On the repeat for J = 3,
R = 1, i = 0, the parent missed once and recomputed from scratch.
At output six cold GoAI favored 14989 over 3165 by 0.000574 logits.
Float32 MLX-LM also chose 14989 for splits (65), (63, 2) and (64, 1).
Separate, combined and restored GoAI continuation from the original
63-row scan all favored 3165 by 0.000463 logits. The revision
reproduced the original answer in both process orders. Reuse can
preserve a different answer from the independent reference.

### Complete score checks

For each file use three histories and groups of 2, 3, 4, 5, 6 and
8 clients. For history index J and client i select history (i + J)
mod 3, starting at offset 7i after a unique leading ID
3100 + i + 10 × group size + 100J. Use starting positions 7, 31
and 64 by selected history. Test suffix lengths 2, 6, floor of 64
divided by group size and 2 + i. Decrement the starting position
by one if the snapshot would land on a complete page.

Then test snapshots at 32, 64 and 96 tokens for 2, 4 and 5 clients,
using suffix lengths 2 and 6. Use the same input rule with 4000
instead of 3100, J equal to the zero-based boundary index, and
starting position equal to the boundary plus one minus suffix length.
Compare against separate scoring at the last input and three more
steps forced from its greedy outputs. Release the sequences and
restore every surviving snapshot. Each group retained the smaller
of five and its client count.

| File | Matching winners | Minimum cosine | Max TV | Restored winners | Max restored TV |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLX4 | 1608/1608 | 0.99999398 | 0.005261 | 354/354 | 0.000665 |
| IQ4_XS | 1608/1608 | 0.99999961 | 0.000852 | 354/354 | 0.000593 |

## Replaying bursts beyond the snapshot capacity

Compare `6de64670b` on a 19-core M2 Pro, Go 1.27.5. One Qwen3.5-9B
recurrent snapshot occupies 50.25 MiB. The 256 MiB pool fits five,
but automatic planning provisioned 16 slots. A burst of eight clients
could miss three repeats even with eight slots idle.

Keep the snapshot limit. Use an eligible idle slot's existing scan
state and convolution history for overflow. Share complete KV pages
and copy the partial page so the original slot can continue writing.
A combined prefill records the copy before the sampling rows. The
ordinary path can copy the completed scan before decode. Do not
reuse a slot with an active request, a snapshot, a parked checkpoint,
a newer history or at least 256 live tokens. This can evict an older
short continuation. The extra tail also consumes a KV page.

### Trace state ownership across stages

Record the serving slot, live length, private snapshot, age, free
page count and placement of each replay. Test a new burst after
the first one has populated the slots.

- Using only empty slots improved one eight-client repeat but the
  median over six bursts stayed at 159 ms. Idle slots still held
  old short histories.
- Reusing older slots reduced that median to 57 ms. The next
  extension still took 240 ms. Its longest token match had advanced
  past the shared prefix. Prefer the earlier resumable scan when
  the longer match cannot restore an equally useful checkpoint.
- With staggered arrivals, the number of active requests fluctuated
  while saving prompts. Check configured capacity and actual buffer
  pressure. Tag the idle replay so admission does not save another
  copy and displace a waiting sibling.

### Eight-client measurements

Use the [burst settings](#measure-the-entire-burst) with prompt
reuse, eight greedy outputs and a barrier before each stage. For
round R use lengths 8, 16, 32, 33, 64, 96, 128 and 64 in that order.
For client i send ID 1080 + 100R + i followed by length minus one
tokens of history i mod 3. Repeat immediately, then append five
tokens from offset 110 of history 1. Indices start at zero.

For MLX4 use automatic planning (16 slots, 512 prefill, 31 mixed
rows) and launch revision, parent, parent, revision. For IQ4_XS
use 16 slots, context 2048, calibration and speculation off and
reverse the launch order. All launches began with three 0% GPU
samples. Compare 16 bursts per stage and format. The table shows
medians in milliseconds from the earliest submission and counts
requests reporting a nonzero cached prefix.

| File | Stage | Everyone has text | All finished | Hits out of 128 |
| --- | --- | ---: | ---: | ---: |
| MLX4 | New | 1261.4 → 1259.0 | 1579.6 → 1577.8 | 0 → 0 |
| MLX4 | Repeat | 586.6 → 58.2 | 875.1 → 381.3 | 80 → 121 |
| MLX4 | Extend | 703.9 → 162.4 | 1013.6 → 485.6 | 79 → 127 |
| IQ4_XS | New | 1280.9 → 1286.3 | 1692.8 → 1694.4 | 0 → 0 |
| IQ4_XS | Repeat | 793.8 → 99.6 | 1187.4 → 520.1 | 79 → 126 |
| IQ4_XS | Extend | 720.5 → 158.3 | 1139.3 → 581.0 | 79 → 128 |

All 64 paired repeats and extensions improved both timings. New
requests showed no consistent gain. In particular, the first
eight-token IQ4_XS burst took 357.1 ms versus 246.6 ms over two
launches each. The benefit depends on spare slots and later reuse.

All 768 response hashes matched. A preliminary fixed MLX4 trial
changed one of 192 responses on the 64-token extension in round
four, client three. Both builds reported 63 cached tokens. Independent
float32 MLX-LM agreed with the trial revision for continuous input
and the 63-token split. Scheduling and rounding can change text.

Run `TestIdleReplaySlot` and `TestIdleReplayBehindLongerHistory`
for selection rules. The full model test below retained all eight
continuations with five buffers. All eight replayed top tokens
matched original scoring, with minimum cosine 0.99999996 and maximum
total variation 0.000349.

```sh
GOAI_TEST_MLX_QWEN35_9B="$MODEL9" go test ./nlp/gpu -run '^TestDenseMLXIdleReplays$' -count=1 -v
```

## Replacing comparable idle histories

Compare `c93f87c6d` on a 19-core M2 Pro with Go 1.27.5. The
[overflow replay policy](#replaying-bursts-beyond-the-snapshot-capacity)
previously excluded every history of at least 256 tokens. After a
256-token prompt and eight outputs, even a continuation of equal
cost could no longer replace the old history. Under snapshot pressure
allow a candidate up to one KV page (32 tokens) longer than the
current scan, keeping the previous allowance through 255. This can
evict older continuations. Keep the existing age, snapshot and active
slot exclusions. No new snapshot buffers are allocated by this rule.

A trace of slot selection, private state transfers and restores also
showed that moving a private replay to an empty slot during eviction
lost its replay identity. Mark that copy as an idle replay for dense
Qwen3.5. An extension can then select it behind a longer history that
cannot rewind, without creating a duplicate checkpoint on admission.
A temporary copy for an immediate fork keeps its existing behavior.

### Sweep up and back down

Use the [eight-client protocol](#eight-client-measurements) with
lengths 256, 256, 320, 384, 512 and 256 in that order. Repeat each
source history as needed before slicing it to length minus one.
Assert every submitted length and verify server token counts.
Keep the same seed formula, third-stage five-token extension and
reversed launch orders. Use 8192 context tokens for fixed IQ4_XS.
Automatic MLX4 selected 16 slots and 31 mixed rows. Each launch began
with three 0% GPU samples. Across two processes per build and file,
each stage has 12 paired bursts. Times are medians in milliseconds.
A full hit restores the entire original prompt except the sampling
token, including when five more inputs follow.

| File | Stage | Everyone has text | All finished | Full hits out of 96 |
| --- | --- | ---: | ---: | ---: |
| MLX4 | New | 5994.5 → 5983.7 | 6322.9 → 6318.8 | 0 → 0 |
| MLX4 | Repeat | 2730.9 → 85.8 | 2998.1 → 413.3 | 66 → 88 |
| MLX4 | Extend | 2871.0 → 233.5 | 3143.1 → 558.7 | 63 → 88 |
| IQ4_XS | New | 7842.4 → 7280.0 | 8243.9 → 7650.0 | 0 → 0 |
| IQ4_XS | Repeat | 3009.1 → 101.7 | 3394.1 → 526.0 | 66 → 83 |
| IQ4_XS | Extend | 3119.6 → 323.4 | 3507.9 → 717.4 | 62 → 89 |

A single miss can delay the whole group. Between the first and last
rounds, MLX4 repeat hits rose from 40/64 to 63/64 and IQ4_XS from
40/64 to 61/64. At the final drop from 512 to 256, both builds kept
10/16 repeat hits per file. The longer histories stayed protected.

The first 256-token IQ4_XS repeat regressed from 88.0 to 2039.7 ms
over the initial two launch pairs. Run that round alone with four
additional fresh processes per build, alternating the starting build
in each pair. The parent retained 29/32 repeats and the revision
31/32. Median first text for everyone was 115.7 versus 71.5 ms,
but one revised burst still took 1291 ms. All 96 additional text
pairs agreed. Treat first-burst latency as variable.

Across the six-round sweeps, all 288 MLX4 hashes and 286/288
IQ4_XS hashes matched. The two differences were client 6 at 512
inputs in one launch pair, on first use and repeat. Both builds
reproduced their own first answer on repeat. Running this exact
prompt alone on both builds and llama.cpp with one slot and
2048 context gave the revised answer on all six requests. The
concurrent result is sensitive to scheduling.

### Direct comparison with llama.cpp

Use the identical Qwen3.5-9B-IQ4_XS file with the same eight-client
barrier, cached streaming completions and exact input IDs. Use
rounds of 256, 320 and 512 tokens with R starting at zero. Request
eight greedy outputs, suppress EOS and set repetition penalty to
one. Both servers use 16 slots and a context flag of 16384, enough
for every request. GoAI uses fixed planning without speculation.
For llama-server build 10566 (`bb4caa754`) request 999 GPU layers,
flash attention and 512 for batch and microbatch. Launch llama.cpp,
GoAI, GoAI, llama.cpp. Each process began with three 0% GPU samples.
Medians below are milliseconds across six bursts per stage.

| Stage | Everyone has text, llama.cpp | GoAI | All finished, llama.cpp | GoAI |
| --- | ---: | ---: | ---: | ---: |
| New | 10456.5 | 7994.5 | 11588.1 | 8405.2 |
| Repeat | 338.6 | 88.3 | 1808.6 | 513.6 |
| Extend | 578.8 | 330.5 | 2049.7 | 740.3 |

All 144 response hashes matched. GoAI got text to everyone sooner
in 15/18 paired bursts and finished sooner in 17/18. The three
first-text losses occurred on one 256-token repeat and extensions
of 256 and 320 tokens. Each had at least one GoAI miss. In this
sample llama.cpp reported a nonzero hit for all 96 warm requests
versus 91 for GoAI. This comparison covers one checkpoint and one
concurrency level.

## Deferring the final KV page copy

Compare `18bb7ce6c` on a 19-core M2 Pro, Go 1.27.5. The first
eight-client repeat sometimes lost exactly three of eight histories.
Trace the source and destination slots, committed KV pages, free and
idle counts, and the snapshot victim before each sampling row.

With eight 256-token prompts the scheduler could fill all 64 initial
pages before any client reached decode. Five recurrent snapshots fit
the buffer pool. The other three had idle slots available, but no
spare page for a private copy of the first 255 tokens. Saving the
later prompts recycled three earlier buffers. If clients arrived
far enough apart for decode to grow the pool first, the problem
disappeared. This explains why launch order alone did not reproduce
the miss reliably.

### Test ownership under pressure

Allow the idle state to reference the source page read-only when
only its final row remains and no free or idle page exists. The
source alone writes that row. If the page is still shared, require
a free page at admission and copy the tail before allowing the
replay to write. A failed copy restarts at zero because the recurrent
scan cannot rewind to the previous page. This does not grow the
pool for a speculative replay.

Use `TestMetalDeferredReplayTail` to fill three pages with two
requests. Check the shared reference count, reject a hit before a
page is freed, then release the competing request. Verify the copied
tail and compare every score with the original continuation for F16
and Q8 KV. Also force a recorder failure and check that no page leaks.
`TestIdleReplaySlot` checks the adjacent ineligible length.

### Fresh server runs

Repeat the [eight-client protocol](#eight-client-measurements) on
a new server for every sample. Use only R = 0 with 256 exact inputs
including ID 1080 + i. Repeat the source history before slicing.
For fixed Qwen3.5-9B-IQ4_XS use 16 slots, 8192 context, calibration
and speculation off. Launch pairs in parent/revision, revision/parent,
revision/parent, parent/revision order. Times below are medians in
milliseconds across four processes per build.

| Stage | Everyone has text | All finished | Hits out of 32 |
| --- | ---: | ---: | ---: |
| New | 6383.0 → 6386.2 | 6799.4 → 6806.3 | 0 → 0 |
| Repeat | 2025.0 → 72.4 | 2317.2 → 495.0 | 25 → 32 |
| Extend | 1157.2 → 215.1 | 1435.5 → 636.5 | 29 → 32 |

All 96 response hashes matched. The improvement depends on a miss
in the parent. Where both builds hit every repeat, first text for
everyone took 72.2 versus 72.6 ms and extension took 162.8 versus
326.7 ms. Cold latency showed no consistent improvement.

For automatic Qwen3.5-9B-4bit, launch revision, parent, parent,
revision. Both selected 16 slots and 31 mixed rows. Repeats hit
16/16 versus 13/16 on the parent. The two revised bursts took
57 and 59 ms until everyone saw text, versus 2509 and 60 ms.
One extension missed in the revision, taking 1355 ms versus 171 ms.
The other took 167 ms on both. All 48 hashes matched.

### Same-file comparison after deferring the copy

Repeat the [direct llama.cpp comparison](#direct-comparison-with-llamacpp)
with the same build, file, flags, launch order and eight clients.
Each launch in these comparisons began with three 0% GPU samples.
Medians in milliseconds across the six bursts per stage follow.

| Stage | Everyone has text, llama.cpp | GoAI | All finished, llama.cpp | GoAI |
| --- | ---: | ---: | ---: | ---: |
| New | 10430.0 | 8001.0 | 11552.4 | 8413.2 |
| Repeat | 329.4 | 73.6 | 1799.3 | 504.3 |
| Extend | 577.9 | 196.9 | 2048.9 | 624.7 |

All 144 response hashes matched. GoAI finished sooner in all 18
paired bursts and delivered text to everyone sooner in 17. One
320-token repeat took 1573 ms on GoAI after one client's cache miss.
GoAI reported 95/96 warm hits versus 96/96 for llama.cpp. The result
covers this model, concurrency and prompt sequence only.

## Staggered arrivals under snapshot pressure

Compare `42a328092` on a 19-core M2 Pro, Go 1.27.5. Eight
Qwen3.5-9B requests compete for five private recurrent buffers
with 16 slots available. A trace of an extension arriving in two
groups showed the first three clients recycling three private
buffers. Two evicted prompts moved to empty slots. The third was
gone when its owner arrived.

First try to assign the entire warm batch to its own buffers and
eligible idle slots without evicting any private snapshots. If the
plan fails, allocate as before and recompute every destination.
The final allocation can change earlier choices. A second trace
showed an early extension overwriting a parked replay because the
original continuation had run more recently. Prefer an eligible
completed continuation over an idle replay, keeping the existing
age and length limits. This can discard an older continuation.

### Separate simultaneous and staggered requests

Use the [eight-client protocol](#eight-client-measurements) with
four rounds of exactly 320 inputs. In round R, client i starts with
ID 1080 + 100R + i. Repeat the corresponding history before slicing
319 tokens. After the barrier, delay the initial submissions by
3i ms. Repeat without delay. On extension append five tokens from
offset 110 of history 1 and delay clients 0–4 by 15 ms. Time from
the earliest submission, including the arrival skew. Compare the
hash and cached count of every response, including the later group.

Run IQ4_XS with 16 slots, 16384 context, speculation and calibration
off. Launch parent, revision, revision, parent. Reverse this order
for automatic MLX4, which selected 16 slots and 31 mixed rows.
All launches began below 2% GPU utilization. Each row covers eight
paired bursts. Times are milliseconds until every client saw text.
The maximum is the worst observed burst, not a percentile estimate.
A hit here requires exactly 319 cached tokens.

| File | Stage | Median | Maximum | Hits out of 64 |
| --- | --- | ---: | ---: | ---: |
| IQ4_XS | Repeat | 806.1 → 73.4 | 1524.2 → 101.1 | 60 → 64 |
| IQ4_XS | Extend | 324.1 → 311.0 | 1659.7 → 322.3 | 62 → 64 |
| MLX4 | Repeat | 58.7 → 58.8 | 1421.9 → 85.9 | 62 → 64 |
| MLX4 | Extend | 242.5 → 241.1 | 2331.5 → 280.1 | 61 → 64 |

All 384 response hashes matched. The large IQ4_XS median change
depends on four misses in eight parent repeats, three from one
process. Cold median latency changed by less than 1 ms on both
files. The benefit comes from avoiding occasional recomputation.

Run `TestWarmBatchPreservesWaitingReplay`, `TestWarmReplayPlanFallback`
and `TestIdleReplayVictimPriority` for ownership and fallback.
With the [full-model test](#replaying-bursts-beyond-the-snapshot-capacity)
compare eight prompts together and five followed by three extensions.
Both retained five buffers. All 16 replayed winners matched the
original scores with minimum cosine 0.99999996 and maximum total
variation 0.000349.

### Simultaneous bursts against llama.cpp

Repeat the [same-file comparison](#direct-comparison-with-llamacpp)
without artificial delays, using llama.cpp build 10566
(`bb4caa754`), IQ4_XS, 16 slots and eight clients. All 144 hashes
matched. Both engines reported nonzero hits for all 96 warm requests.
GoAI reached first text for every client and finished sooner in
18/18 paired bursts. Each time is the median in milliseconds across
six bursts per stage. These runs cover one file and concurrency.

| Stage | Everyone has text, llama.cpp | GoAI | All finished, llama.cpp | GoAI |
| --- | ---: | ---: | ---: | ---: |
| New | 10427.6 | 7996.1 | 11550.3 | 8411.9 |
| Repeat | 340.3 | 88.7 | 1813.6 | 513.6 |
| Extend | 572.0 | 249.9 | 2042.4 | 660.1 |

## Routed replay capacity and idle page eviction

Compare `4e9728b99` on a 19-core M2 Pro, Go 1.27.5. With
Qwen3.6-35B-A3B-4bit a snapshot takes 62.81 MiB. Four fit in the
256 MiB pool. Reuse the [idle replay path](#replaying-bursts-beyond-the-snapshot-capacity)
for resident grouped MLX4 experts that already support sharing
recurrent state. With eight slots, six active clients can use four
buffers and two idle slots. Eight active clients have no spare slots.

### Vary client count and history order

Use the [eight-client protocol](#eight-client-measurements) with
client count K from each case. In round R, give client i a leading
ID of 1000 + 100R + 10K + i. Repeat history i mod 3 before slicing
to the requested length minus one. Confirm each exact input count.
Request eight greedy outputs, repeat, then extend by five tokens.
Launch revision, parent, parent, revision with automatic planning.
All selected eight slots, 512 prefill and 56 mixed rows. Each
launch began with three 0% GPU samples.

Use (clients, inputs) of (4, 64), (5, 64), (6, 64), (6, 128),
(6, 256), (6, 320), (7, 320), (8, 320), (6, 257) and (6, 512).
Medians in milliseconds measure from earliest submission to first
text for everyone and to last text for everyone. A full hit restores
the original prompt except its last token.

| Clients | Stage | Everyone has text | All finished | Full hits |
| --- | --- | ---: | ---: | ---: |
| 5–6 | New | 2363.9 → 2319.4 | 2583.3 → 2525.6 | 0/82 → 0/82 |
| 5–6 | Repeat | 1610.0 → 50.1 | 1759.0 → 327.0 | 50/82 → 76/82 |
| 5–6 | Extend | 1169.3 → 138.4 | 1339.2 → 410.9 | 50/82 → 76/82 |
| 7–8 | Repeat | 2397.6 → 2208.5 | 2593.1 → 2394.2 | 16/30 → 18/30 |
| 7–8 | Extend | 2530.2 → 2334.5 | 2733.3 → 2508.5 | 16/30 → 18/30 |

All 28 five- and six-client repeats and extensions improved both
timings. The four-client repeat stayed at 39.5 ms. The eight-client
extension rose from 2732.7 to 2991.7 ms with the same 8/16 hits.
Cold timings varied. With six clients and 320 inputs the repeat
fell from 1791.7 to 50.2 ms. After returning from 320 to 257 inputs,
both builds hit only 8/12 repeats.

### Preserve the original scan

After the 257-input case, an initial direct test missed on the
third 512-token replay. Three unreferenced 256-row page snapshots
remained while active 511-row private snapshots were recycled.
Before taking an active private state, look for an idle shorter
prompt checkpoint. Skip queued branches, shared headers and pages
still referenced by slots. This can trade an older prompt for a
longer current one. Test with `TestIdlePromptBeforeActiveReplay`.

Run the following with the 35B model path.

```sh
GOAI_TEST_MLX_QWEN36_35B="$MODEL35" go test ./nlp/gpu -run '^TestRoutedMLXIdleReplays$' -count=1 -v
```

Also run direct grouped prefill and replay for rounds 1 through 5
above followed by six clients with 33, 65, 257 and 512 inputs.
Keep the seed formula with rounds 6–9 for these last four cases.
Release private slots between cases while retaining published pages.
Compare all 248,320 vocabulary scores after replaying the sampling
row and three more steps forced from original greedy IDs. All 212
vectors matched exactly.

Across the automatic server sweep 326/360 texts matched between
builds. Repeating the same build across launches changed 13/180
parent texts and 18/180 revised texts. The parent repeated its
first answer in 114/120 requests and the revision in 119/120.
Independent continuous FP32 MLX-LM greedy generation agreed on
314/360 parent and 315/360 revised texts. Identical replay scores
for the same scan do not imply identical routing after recomputation
with a different batch.

### Six clients on the official oMLX bundle

Use the [oMLX 0.8.7 macOS 26–27 release](https://github.com/jundot/omlx/releases/tag/v0.8.7)
with its VLM engine, eight slots, prompt caching on and isolated
1 GB SSD and 1 GB hot caches. A 23 GiB guard unloaded the model
during the trial. Discard those timings. Repeat with a 24.9 GiB
guard below the reported Metal limit. Neither process reloaded the
model during measurement. Leave system memory settings unchanged.
Use GoAI with eight slots, 4096 context, caching on, projector,
calibration and speculation off. Launch oMLX, GoAI, GoAI, oMLX.
Initial GPU samples were 0–1%.

Warm each server with one 37-token request. Use six clients for 64,
128, 256 and 320 inputs. In round J starting at one for timed runs,
tokenize `Branch {i}. Round {J}. ` followed by ten copies of
[CONTEXT_TEXT](../internal/benchcompare/serve_workload.py). Take
the first N tokens, repeat, then use N + 5. Verify the exact IDs
with the checkpoint tokenizer and oMLX tokenize endpoint before
the barrier. Send text to oMLX and IDs to GoAI. Require exact usage
counts and eight outputs with temperature zero and repetition
penalty one. Medians in milliseconds cover eight bursts per stage.

| Stage | Everyone has text, oMLX | GoAI | All finished, oMLX | GoAI |
| --- | ---: | ---: | ---: | ---: |
| New | 3321.7 | 1662.7 | 3508.0 | 1902.5 |
| Repeat | 447.7 | 49.0 | 870.4 | 315.6 |
| Extend | 1173.6 | 124.8 | 1352.6 | 390.0 |

GoAI was faster on both measures for all 24 bursts. Both servers
reported hits for all 96 warm requests. Only 8/144 streamed texts
matched between servers. Against FP32 MLX-LM, GoAI matched 56/144
and oMLX 10/144 exactly. Removing leading whitespace from reference
text explained 42 additional oMLX matches. The parent in two
additional launches agreed with MLX-LM on 54/144, oMLX on 8/144
and the revision on 137/144. Treat these as server timings for
equal input and output token counts. Output equivalence is unresolved.

## Full-concurrency replay planning on M2 Pro

Compare `cfb79a09f` on a 19-core M2 Pro, Go 1.27.5. At eight
active requests, the [idle-slot strategy](#routed-replay-capacity-and-idle-page-eviction)
had nowhere to store the four remaining 62.8125 MiB recurrent states.
An exploratory 512 MiB pool avoided the misses through 320 inputs,
but 4096 shared KV tokens could not hold eight 512-token prompts and
their continuations. Test the final policy with extra KV space and
a separate automatic fit.

### Account for memory before changing the limit

For the measured resident 40-layer MLX4 expert layout, try one
snapshot per slot. Check the gate, up and down expert banks throughout
the model. Refit the same paged F16 request after subtracting the full
reservation, including the ordinary 256 MiB allowance. Require an
enabled prompt cache, room under the cache limit, unchanged slot count
and scratch width, and at least 80% of both automatic context and KV
capacity. Preserve explicit limits and the requested context floor.
Skip reservations above 512 MiB. The calibration probe does not get
this allowance.

At eight slots the server reports 502.5 MiB, an increase of up to
246.5 MiB in snapshot buffers. Allocation remains lazy. Extra buffers
can grow only while active streams exceed the original capacity
and Metal is not reporting memory pressure. A smaller cache setting
such as `--cache-ram 256` prevents the reservation. The library
default stays at 256 MiB.

In the first automatic pair the per-request contexts were 140384
tokens on the parent and 117248 on the revision. In the other pair
they were 243712 and 210304. Host availability varies between launches.
For a matched-budget control, `TestPromptReplayProtectsAutomaticContext`
uses a simulated profile with 62 MiB per stream and 20 KiB per KV
token. At 3 GiB available both fits kept 65824 tokens. At 5 GiB
the fit went from 170688 to 145280. Requiring the original context
as a minimum kept 170688 and disabled the reservation.

### Separate snapshot and KV saturation

Use the [routed protocol](#vary-client-count-and-history-order)
with (clients, inputs) of (6, 64), (7, 64), (8, 64), (8, 128),
(8, 256), (8, 320) and (8, 512). Serve Qwen3.6-35B-A3B-4bit.
For automatic planning launch revision, parent, parent, revision.
Both builds selected eight slots, 512 prefill and 56 mixed rows.
Reverse the order for fixed planning, with eight slots, 8192 total
context, calibration and speculation off. All eight launches began
with three 0% GPU samples. The table covers only the five
eight-client shapes. Each row gives medians in milliseconds over
ten bursts per build. A full hit restores the initial prompt except
its sampling row.

| Plan | Stage | Everyone has text | All finished | Full hits out of 80 |
| --- | --- | ---: | ---: | ---: |
| Auto | New | 3370.0 → 3589.2 | 3604.2 → 3810.9 | 0 → 0 |
| Auto | Repeat | 2281.3 → 58.8 | 2512.2 → 373.6 | 40 → 80 |
| Auto | Extend | 2352.0 → 168.3 | 2575.0 → 480.5 | 40 → 80 |
| Fixed | New | 3566.3 → 3284.1 | 3790.3 → 3522.3 | 0 → 0 |
| Fixed | Repeat | 2218.2 → 58.9 | 2440.3 → 374.8 | 40 → 80 |
| Fixed | Extend | 2320.3 → 169.0 | 2534.0 → 483.6 | 39 → 80 |

All 40 paired eight-client repeats and extensions improved both
timings. Cold timings varied. At six clients automatic repeats
already fit with two spare slots and went from 49.1 to 49.6 ms.

### Score and text checks

Use the same seven shapes in one eight-slot decoder with the
reservation applied. Compare batched scoring with a replay after
release, including three steps forced from the original greedy IDs.
All 212 vectors of 248320 scores matched exactly. For a smaller
check, run the following with the local model directory.

```sh
GOAI_TEST_MLX_QWEN36_35B="$MODEL35" go test ./nlp/gpu -run '^Test(PlannedMLXReplays|RoutedMLXIdleReplays)$' -count=1 -v
```

Across all client counts, 314/318 automatic and 305/318 fixed
response hashes matched the parent. Against continuous FP32 MLX-LM,
both automatic builds matched 254/318 texts. Fixed agreement changed
from 258/318 to 252/318. Every revised repeat reproduced its own
first answer. Caching preserves the original scan, which may choose
different experts than recomputation under another batch shape.

## Sharing uncommitted Metal KV capacity with replays

Compare `56623640c` on a 19-core M2 Pro, Go 1.27.5. In the previous
[full-concurrency plan](#full-concurrency-replay-planning-on-m2-pro),
the 35B model's eight snapshots permanently occupied 502.5 MiB of
the planning budget even when only one request was active.

When both context and KV capacity are fitted automatically, reserve
256 MiB and let optional replay buffers use the uncommitted portion
of the KV pool. Retain at least 90% of the context and pool that
would fit without the reservation. Explicit capacities continue to
use the separate reservation. The existing model, concurrency,
cache and pressure checks apply.

### Count bytes before every allocation

The maximum snapshot allocation is the smaller of the planned cap
and 256 MiB plus the bytes of pages in future slabs. Free pages in
a committed slab still occupy device memory. Before growing the pool,
calculate the allowance after the next slab, including a partial
last slab. Free idle private snapshots, then page checkpoints and
finally optional private copies of active requests until they fit.
Do not grow if the excess cannot be returned. Keep the live scans,
KV and context-shift states. Shift snapshots can only use the fixed
allowance. A missing shift snapshot can require recomputation.

Run `TestReplayBudgetFollowsKVCommit` with an allocator that checks
the byte count before creating a new buffer. Check the last slab and
non-reclaimable state with `TestReplayLimitAccountsForPartialSlab`
and `TestShiftStateCannotBorrowKV`. On Qwen3.6-35B-A3B-4bit,
force a real pool expansion between prefill and decode. The replay
count fell from eight to four. Every score across all eight active
streams matched a second pass starting with the entire pool committed.

```sh
GOAI_TEST_MLX_QWEN36_35B="$MODEL35" go test ./nlp/gpu -run '^TestMLXReplayReturnsKVSpace$' -count=1 -v
```

As the context grows, previously saved repeats may therefore miss.
This policy cannot promise both full replay retention and full KV
occupancy at once.

### Compare identical budgets before timing

In `TestPromptReplayProtectsAutomaticContext`, the simulated 5 GiB
host fits 170688 tokens with the reservation disabled. The previous
planner kept 145280 and this revision keeps 157568. At 3 GiB both
skip the reservation and keep 65824 tokens. Real host availability
varies. The two automatic launch pairs yielded 115584 and 223136
tokens on the parent and 125408 and 235744 on the revision.

Repeat the [automatic sweep](#separate-snapshot-and-kv-saturation)
with the same seven shapes and process order. All 160 eight-client
repeats and extensions restored the full original prefix on both
builds. Median time until everyone saw text was 58.5 versus 58.7 ms
for repeats and 169.0 versus 168.8 ms for extensions. Across all
client counts 311/318 texts matched. Both agreed with continuous
FP32 MLX-LM in 256/318 responses.

### Exercise a minimum context between the two fits

Use the same model and seed formula with eight clients at 128, 256
and 320 inputs. Set `--fit-ctx 230000 -np 8 --calibrate off --spec-type none`
and leave the pool and context sizes automatic. Launch parent,
revision, revision, parent. All launches began with three 0% GPU
samples. The parent fit 252128 tokens with four buffers, while the
revision fit 239040 and 231232 with eight buffers available at
short contexts. Both met the requested minimum. Each row gives
median milliseconds over six bursts per build.

| Stage | Everyone has text | All finished | Full hits out of 48 |
| --- | ---: | ---: | ---: |
| New | 3382.7 → 3547.9 | 3607.2 → 3768.4 | 0 → 0 |
| Repeat | 2193.9 → 59.8 | 2412.9 → 373.5 | 24 → 48 |
| Extend | 2291.1 → 167.2 | 2509.8 → 481.3 | 24 → 48 |

All 12 warm pairs improved both measures. Five of six new bursts
were slower. All new and repeated text hashes matched. Seven of
48 extension texts differed. FP32 MLX-LM agreed with 135/144
parent and 137/144 revised responses. Reusing the original scan
can select different experts than recomputation.

## Dense replay capacity at full occupancy

Compare `0b09900c5` on a 19-core M2 Pro with Go 1.27.5. Start with
two counts. Divide the 256 MiB snapshot allowance by 50.25 MiB per
dense Qwen3.5 9B state, rounding down to five. Then add the number
of idle slots that can hold another scan. With 16 calibrated slots,
eight clients have room for 13 states, twelve for nine and sixteen
for five. The latter two predict misses even on immediate repeats
of unrelated prompts. Sweep across this boundary before tuning the
prefill kernels. Record cached tokens for each request because one
miss can delay the entire burst.

Use the [eight-client protocol](#eight-client-measurements) with
Qwen3.5-9B-4bit, automatic calibration, and a barrier for each burst.
Run (clients, prompt length) in order as (8, 128), (12, 128),
(16, 128), (16, 256), (16, 320). For zero-based round j and client i
start with token 1000 + 100j + 10 × clients + i, then cycle source
i mod 3 to fill the requested length. Repeat and then append five
tokens. Generate eight greedy tokens per request. Reverse launch
order in the second pair. Both servers chose 16 slots, 262144 tokens
per request, 512 prefill rows and 31 mixed rows.

Medians in milliseconds from the earliest request. Each 16-client
row covers six bursts. Hits count requests reporting cached tokens.

| Clients | Stage | Everyone has text | All finished | Hits |
| ---: | --- | ---: | ---: | ---: |
| 12 | Repeat | 1611.3 → 99.3 | 1871.3 → 577.6 | 18 → 24 of 24 |
| 12 | Extend | 1963.0 → 313.2 | 2232.0 → 778.4 | 17 → 24 of 24 |
| 16 | New | 10726.8 → 10560.0 | 11066.7 → 10978.2 | 0 → 0 of 96 |
| 16 | Repeat | 7484.8 → 91.0 | 7908.7 → 595.9 | 30 → 96 of 96 |
| 16 | Extend | 8097.1 → 336.4 | 8502.6 → 842.4 | 30 → 96 of 96 |

Use the [KV borrowing policy](#sharing-uncommitted-metal-kv-capacity-with-replays)
for automatic paged FP16 KV plans with at most 16 slots. A 256 MiB
reservation can cost 8192 shared KV tokens at 32 KiB per token.
The other 548 MiB at full occupancy must be reclaimable before
allocating KV slabs. With all 16 requests active, force the pool
to grow after prefill and before decode. Snapshot count fell from
16 to five. Every live score matched the fully committed control.

```sh
GOAI_TEST_MLX_QWEN35_9B="$MODEL9" go test ./nlp/gpu -run '^TestDenseMLXReplayReturnsKVSpace$' -count=1 -v
```

All 408 paired response hashes matched each other and the greedy
float32 MLX-LM 0.32.2 reference on identical token IDs. This covers
136 distinct inputs including extensions. One eight-client extension
missed in the first candidate launch, taking 798 ms versus 165 ms.
Repeat the reversed pairs with one solo round followed by five
eight-client rounds at 128 tokens. Both builds hit all 80 repeats
and 80 extensions. Median time to first text for everyone on
extensions moved from 162.0 to 165.7 ms. Solo cold time moved from
393.8 to 392.8 ms. All 246 paired texts matched in this follow-up.
The advantage depends on filling the slots and reusing prompts.

## Cold Q4_K prompt bursts

Compare `096a9ba4e` with Go 1.27.5 on a 19-core M2 Pro.
The mapped Q4_K gates on Qwen3.5 4B and 9B could score individual
short prompts, but the [concurrent path](#short-concurrent-dense-prompts)
required a separate per-layer policy. Enable it for the measured
Q4_K gate shapes (input width, output width) of (1024, 3584),
(2560, 9216) and (4096, 12288). Check every layer. The 0.8B
layout has 24 layers and the other two have 32. The 0.8B path
also gains single-prompt scoring. Keep the existing 33- and
49-row exceptions for mapped short tiles on 4B and 9B.

Use the Qwen3.5 Q4_K_M files with automatic calibration and
`--no-mmproj`. Both builds chose 16 slots. Use the
[eight-client protocol](#eight-client-measurements) with a fresh
calibration directory per launch, reversing launch order in the
second pair. Run this sequence twice per process, numbering the
rounds continuously from zero.

- (clients, tokens per request) in order are (1, 8), (2, 8),
  (4, 8), (8, 8), (8, 4), (4, 12), (4, 16), (2, 24), (2, 32),
  (8, 9), (1, 32) and (1, 64).
- Start with token 1000 + 100 × round + client. Take the remaining
  IDs from source (client + round) mod 3. Repeat each prompt then
  extend it with five IDs from source one at offset 110. Use a
  barrier per stage and request eight greedy tokens.
- Report solo requests and the 72-row case separately. The table
  covers two to eight clients with at most 64 total input rows.
  Across 32 bursts per stage and file, all 136 cold requests
  reported zero cached tokens and all 136 repeats and extensions
  per stage reported reuse on both builds.

Median milliseconds from the earliest request until everyone has
text and until all clients finish. Run llama-server `bb4caa754`
once per file on the same IDs with `-np 8 -c 8192 -ngl 999 -fa on`.
Its smaller pool fits the tested requests. Compare cold stages
directly. The peer reported reuse for only 52 of 68 requests in
each warm stage. Its single launch is a directional comparison.

| Model | Stage | Everyone has text | All finished | llama.cpp first text for all |
| --- | --- | ---: | ---: | ---: |
| 0.8B | Cold | 33.2 → 21.8 | 88.2 → 77.6 | 76.6 |
| 4B | Cold | 124.7 → 89.6 | 319.7 → 281.6 | 264.3 |
| 9B | Cold | 219.5 → 147.4 | 531.9 → 469.4 | 401.5 |
| 0.8B | Extend | 24.1 → 16.8 | 79.1 → 72.8 | 66.8 |
| 4B | Extend | 81.7 → 58.6 | 273.3 → 251.8 | 233.0 |
| 9B | Extend | 131.6 → 91.7 | 452.5 → 414.1 | 342.9 |

Exact repeats changed by less than 1 ms on all three files. Solo
cold time moved from 20.7 to 16.4 ms on 0.8B, 62.6 to 63.0 ms on
4B and 103.3 to 103.8 ms on 9B. Eight simultaneous nine-token
inputs exceed the joint limit. On 9B that case moved from 314 to
307 ms. Actual grouping depends on arrival timing.

Across all shapes, 1617 of 1620 paired response hashes matched.
All three changes were on 0.8B. One cold response switched to
the peer's output and the same extension in two launches switched
away from it. Agreement with the peer on 0.8B moved from 492 to
491 of 540. Both larger files stayed at 510 of 540 each.

Check grouped scoring at 31, 32, 33 and 64 combined rows. Compare
every vocabulary score for each sequence and replay with a separate
prefill and sampling step. All 96 distributions kept their top
token with maximum total variation 0.001158. A separate sweep at
each eligible length from two to 64, at offsets zero and 31,
kept the same top token in 740 comparisons with maximum total
variation 0.000914. Run once per file.

```sh
GOAI_TEST_Q4_K_QWEN35="$MODEL" go test ./nlp/gpu -run '^TestDenseQ4K(PromptPeers|ShortPrompt)$' -count=1 -v
```

## Dense prompt arrival window

Compare `56d9ccc77` on a 19-core M2 Pro with Go 1.27.5. The
[short prompt sweep](#cold-q4_k-prompt-bursts) stopped at eight
clients and 64 combined rows. Separate the per-request scoring
limit from the aggregate budget. In exploratory runs, increasing
the aggregate limit to 256 alone slowed the two-client 32-token
4B case from 133 to 268 ms. Raising the peer limit to 16 as well
still left 16-client 4B bursts of six tokens at 329 versus 326 ms.

For the measured dense Qwen3.5 Q4_K layouts allow up to 16 peers
and 112 combined rows, below the 128-row expansion crossover.
Keep each input within the original 64-row scoring policy, including
its tile exceptions. The scheduler still checks scratch capacity,
token budget, output space and required checkpoints.

Use the existing 500 µs collection window. If at least two prompts
are waiting, the first has at most nine tokens and the estimated
batch can hold more than eight such prompts, allow up to 3 ms
from the first submission. A wake never resets the deadline.
A lone request after a quiet second still starts immediately.
A small burst may now wait longer for peers that never arrive.

### Client and row sweep

Repeat the [short prompt protocol](#cold-q4_k-prompt-bursts) on
the same files, with 16 client workers. Run these pairs of client
count and prompt length twice per launch in order. Use (1, 8),
(8, 8), (12, 4), (16, 4), (16, 3), (16, 2), (12, 8), (16, 6),
(16, 7), (16, 8), (16, 10) and (16, 16). Keep the same prompt
seed, repeats, five-token extensions and eight greedy outputs.
Both builds selected 16 slots under automatic calibration. Reverse
the second launch pair. Compare with one llama-server `bb4caa754`
launch per model using `-np 16 -c 8192 -ngl 999 -fa on` and the
same token IDs. The peer used a smaller pool. All requests fit.

The table covers the seven 12–16 client shapes with 32–112
aggregate input rows. Report median milliseconds over 28 bursts
per GoAI build and 14 per peer from the earliest request until
everyone received text and until all finished. Each GoAI build
reported zero cached tokens on all 416 cold requests per file.
All 416 requests per warm stage reused tokens. The peer reported
reuse for 88 of 208 requests per warm stage, so compare only
cold timings across servers.

| Model | Cold first text for all | Cold completion | llama.cpp cold first text for all | Extension first text for all |
| --- | ---: | ---: | ---: | ---: |
| 0.8B | 57.7 → 33.9 | 139.2 → 124.1 | 145.2 | 56.5 → 48.8 |
| 4B | 233.4 → 132.4 | 521.3 → 452.4 | 407.0 | 210.3 → 200.0 |
| 9B | 332.1 → 206.7 | 789.6 → 707.5 | 552.8 | 325.9 → 308.7 |

Exact repeats changed by less than 1 ms in the table's shapes.
For eight clients with eight tokens, cold latency moved from 41.5
to 46.4 ms on 0.8B, 152.8 to 154.4 ms on 4B and 245.8 to
197.9 ms on 9B. For 128–256 combined rows the three cold medians
rose from 82.4 to 84.0, 511.0 to 527.3 and 826.7 to 850.4 ms.
Solo cold medians moved from 11.2 to 12.6, 32.2 to 31.4 and
52.0 to 50.6 ms respectively. These controls have only four
bursts per shape.

All 5796 paired texts matched except one 4B extension after a
16-client burst of ten tokens. The peer matched the new output.
Agreement with the peer per 1932 responses was 1774 on 0.8B,
1794 → 1795 on 4B and 1846 on 9B. Compare grouped and replayed
vocabulary scores against separate scoring at 31–112 total rows
using `TestDenseQ4KPromptPeers` with each model. All 402 comparisons
kept the same top token, with maximum total variation 0.002322.
Use `TestDenseBurstDeadline` for the virtual clock and
`TestDensePeerScoringLimits` for admission boundaries.

## Dense 9B bursts on MLX4 and IQ4_XS

Compare `dc2a5f467` on a 19-core M2 Pro with Go 1.27.5. After
checking every layer's short scoring capability, the scheduler
also checked the short prefill tile or the model width. That
second condition excluded Qwen3.5-9B-4bit and Qwen3.5-9B-IQ4_XS
from the [wider arrival window](#dense-prompt-arrival-window).
Use the same 16-peer and 112-row limits for dense models that
pass the 64-row scoring check. Keep each prompt within that
original limit. All other scratch, dependency and timing gates
remain in place.

### Automatic plans

Repeat the preceding sweep in both launch orders. Report median
milliseconds from the earliest request until everyone has text
and until all eight-token greedy responses finish. The table
covers 28 bursts of 12 or 16 clients with 32–112 aggregate rows,
416 requests per stage per build. Every cold request reported
zero cached tokens.

| Layout | Stage | Everyone has text | All finished |
| --- | --- | ---: | ---: |
| MLX4 | Cold | 364.2 → 211.3 | 800.7 → 705.8 |
| MLX4 | Repeat | 87.9 → 88.4 | 580.9 → 581.6 |
| MLX4 | Extend | 330.5 → 310.7 | 823.0 → 805.8 |
| IQ4_XS | Cold | 339.1 → 207.9 | 938.5 → 839.4 |
| IQ4_XS | Repeat | 107.8 → 107.9 | 738.2 → 737.9 |
| IQ4_XS | Extend | 346.6 → 309.6 | 976.5 → 941.2 |

One IQ4_XS parent chose 19 slots. Every other launch chose 16.
The matched 16-slot IQ4_XS pair went from 322.7 to 208.8 ms cold.
The parent hit 336 of 416 requests per warm stage across both
launches versus 416 for the revision. The matched pair hit every
warm request. Eight-client repeat latency rose from 56.5 to 59.4 ms
on MLX4 and 70.9 to 73.5 ms on IQ4_XS. The extra wait can cost
smaller groups time. A single llama.cpp `bb4caa754` launch with
the preceding flags took 558.7 ms cold on IQ4_XS.

Across all shapes including controls, eleven of 1932 MLX4 response
hashes changed. Compare each input with a fresh greedy float32
MLX-LM 0.31.3 cache on the same weights. Exact agreement fell from
1902 to 1895 of 1932. On IQ4_XS two extensions changed. Agreement
with llama.cpp rose from 1926 to 1928 of 1932. Check grouped scores
and restored sampling rows against independent prefill and decode.
All 268 comparisons retained the same top token. Maximum total
variation was 0.002123. One-step agreement does not guarantee
identical eight-token continuations.

```sh
GOAI_TEST_MLX_QWEN35_9B="$MLX" GOAI_TEST_IQ4_XS_QWEN35_9B="$IQ" go test ./nlp/gpu -run '^TestDense(MLX|IQ4XS)PromptPeers$' -count=1 -v
```

### Same-weight oMLX comparison

Use the same 9B MLX4 directory for all servers. Start the parent,
revision, oMLX, oMLX, revision and parent in that order. Wait for
three idle GPU samples before each launch. Run GoAI with
`--no-mmproj -np 16 --calibrate off --spec-type none` and oMLX
0.8.9 with `--headless --no-cache --max-concurrent-requests 16`.
Use the cache-disabled completion method in
`internal/benchcompare/omlx_prefill.py`. Assert zero cached tokens,
matching prompt lengths and eight output tokens in every stream.

Start each prompt with one of Paris, London, Berlin, Madrid,
Boston, Chicago, Toronto, Washington, Singapore, Houston, Austin,
Mexico, Canada, China, Germany and Japan in that order. Append
successive words of “is the capital of which country” up to the
desired token count. Warm up with the seven-token Paris prompt.
Verify the model tokenizer's IDs against oMLX's tokenize endpoint
before timing. Submit the first K prompts at a barrier. Repeat
(K, length) of (12, 4), (16, 4), (16, 3), (16, 2), (12, 6),
(16, 6) and (16, 7) twice per launch.

| Server | Everyone has text (ms) | All finished (ms) |
| --- | ---: | ---: |
| Parent | 314.9 | 747.9 |
| Revision | 219.4 | 696.9 |
| oMLX | 2365.1 | 2747.6 |

All 416 responses per GoAI build matched float32 MLX-LM exactly.
On oMLX 64 matched exactly, 332 matched after removing a single
leading space from the reference and 20 differed further. oMLX
loaded its vision-language engine while GoAI disabled the vision
projector. These are HTTP timings for short text requests with
caching disabled. They include scheduling and streaming overhead.

## First-decision audit for dense MLX4

Investigate the [9B synthetic sweep](#dense-9b-bursts-on-mlx4-and-iq4_xs)
on a 19-core M2 Pro with Go 1.27.5, MLX 0.32.0 and mlx-lm 0.31.3.
Compare the original eight-peer rule with the 16-peer rule at
`3022d8b95`. Use the same MLX4 checkpoint and input IDs. Keep
the eight-token greedy budget, repeats and five-token extensions.
The original automatic runs had eleven differing texts out of 1932.
Capture token IDs separately with `/completion` and `return_tokens`
at `-np 16 --calibrate off --spec-type none`. Run the narrow rule,
the current rule twice, then the narrow rule again.

Use [paired MLX-LM replay](inference-correctness.md#score-the-first-differing-greedy-token)
on equal prompts. The new captures contained 12 differing pairs
and 1920 identical pairs. The two choices always ranked first and
second under float32 replay. Nine favored the narrow rule and
three favored the wider rule. Seven differences started at output
seven, two at five, two at six and one at the first output. Running
the paired diagnostic again on the same 1932 records took 6.76 s
including model load and reproduced the JSON byte for byte.

For the original eleven cases, match the same input IDs and
the SHA-256 of decoded output text against the new captures from
either launch. Each original text had one matching token sequence
in the captures. Text hashes alone cannot prove unique tokenization.
The matching pairs gave the following first differing decisions.

| Reference | Narrow rule wins | Wider rule wins | Minimum margin | Maximum margin |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 9 | 2 | 0.000149 | 0.006876 |
| FP32 with binary16 KV storage | 9 | 2 | 0.000311 | 0.007050 |

Two differences started at the first output and nine at outputs
five through seven. Rounding just the keys and values changed
one of 644 independently generated reference continuations.
Neither finding identifies which kernel first perturbed the logits.

### Precision experiments

Screen one launch per variant with the same fixed 16-slot settings.
Use 14 cold bursts of 12 or 16 clients with at most 112 combined
input rows for the timing medians. Count complete text matches
against FP32 over all 966 requests including controls and warm
stages. Times are milliseconds until everyone had text and until
all clients finished. The experiments used temporary builds.

| FP32 projection change | First text for all | All finished | Matches |
| --- | ---: | ---: | ---: |
| Unchanged | 219 | 713 | 948 |
| Multi-prompt passes at 32–112 rows | 251 | 745 | 947 |
| Staged 32-row kernel at 3–16 rows | 213 | 979 | 949 |
| Direct SIMD kernel at 3–16 rows | 214 | 833 | 949 |
| Direct kernel only for large output heads at 3–16 rows | 212 | 717 | 948 |
| Direct through 16 rows and staged through 112 | 286 | 906 | 949 |

The direct kernel decoded MLX4 codes into FP32 registers for
two eight-channel fragments and up to two eight-token tiles.
The staged version used the existing FP32 projection kernel.
Row counts select kernels, so the 3–16 row tests can also affect
short prompt passes. The largest apparent improvement was one
response and did not justify the added completion time. Keep
the production kernels unchanged. These one-launch screens do
not establish a statistically significant ranking.

## Collecting 9B MLX4 and IQ4_XS prefixes

Compare `ae4bd5d44` on a 19-core M2 Pro with Go 1.27.5. The
[separate scoring experiment](perf-notes-calibration.md#collecting-peers-before-separate-scoring)
showed that prompt prefixes can share prefill even when the last
tokens need a separate step. The scheduler used a mapped Q4_K
tile to identify candidates. Dense Qwen3.5 9B MLX4 and IQ4_XS
pass the same 64-row check in every layer without that tile.

The screen allowed both layouts to collect up to 16 peers within
a 256-row estimate when nine equal prompts already fit the old
budget. The final change enables this only for 9B MLX4. IQ4_XS
failed the restored score check below and keeps the previous rule.
At 12 tokens the old target was nine. With 16 slots and enough
budget all 16 can now share prefill of 176 prefix rows. The
112-row scoring cap stays in place. At 13 tokens the original
eight-peer target still applies. Small bursts can pay up to
2.5 ms more once a second request arrives. The first request
after a quiet second still starts immediately.

### Fixed-slot synthetic sweep

Repeat the [dense arrival window](#dense-prompt-arrival-window)
protocol with `-np 16 --calibrate off --spec-type none --no-mmproj`.
Use 16 clients, lengths seven through thirteen, two sweeps
per launch, fresh IDs and eight greedy outputs. Run parent,
revision, revision, parent. Report median milliseconds across
the 20 bursts of 8–12 input tokens per build. Include both
controls in the 448 text comparisons per checkpoint.

| File | Everyone has text | All finished | Equal texts |
| --- | ---: | ---: | ---: |
| Qwen3.5-9B-4bit | 739.9 → 490.5 | 1106.2 → 986.0 | 446/448 |
| Qwen3.5-9B-IQ4_XS.gguf | 759.0 → 517.1 | 1232.5 → 1150.0 | 447/448 |

On MLX4, client two in burst eight (zero based) differed in both
pairs. Greedy float32 MLX-LM with a fresh cache on the same weights
matched the revised text both times. On IQ4_XS the difference
occurred in the 13-token control on one parent launch. The other
parent and both revised launches agreed.

### Same-weight natural prompts

Repeat the [oMLX comparison](#same-weight-omlx-comparison) using
the same 16 place names. Append successive words of “is the capital
of which country and what is its population today” to reach seven
through thirteen tokens. Warm up with the longest Paris prompt.
Verify each tokenizer result against oMLX before timing. Use the
cache-disabled streaming completion method, checking 16 requests
per burst, zero cached tokens and eight outputs per request.

Run parent, revision, oMLX 0.8.9, oMLX, revision, parent. Each
launch runs two sweeps. These are HTTP times with the same MLX4
model. oMLX loaded its vision-language engine while GoAI disabled
the vision projector. For the 20 affected bursts per server,
compare decoded text hashes against independent greedy float32
MLX-LM continuations.

| Server | Everyone has text (ms) | All finished (ms) | Exact texts |
| --- | ---: | ---: | ---: |
| GoAI parent | 733.5 | 1114.6 | 320/320 |
| GoAI revision | 478.5 | 972.7 | 320/320 |
| oMLX | 2910.1 | 3318.6 | 54/320 |

Removing one leading space from the reference accounts for 233
additional oMLX responses. The remaining 33 differed further.
Both GoAI builds agreed on all 448 texts including the controls,
with four differences from MLX-LM on the 13-token control.

### Fresh automatic launches

Repeat the [automatic burst sweep](perf-notes-calibration.md#automatic-2b-burst-sweep)
with both 9B files. All eight launches selected 16 slots with fresh
calibration. Take the five affected shapes per sweep, 12 clients
at 12 tokens and 16 clients at 8, 9, 10 and 12 tokens. Report
milliseconds over 20 bursts per build. All 304 cold requests
per file and build missed the cache. Every repeat and five-token
extension reported cached tokens.

| Layout | Cold first text for all | Cold completion | Repeat first text | Extension first text |
| --- | ---: | ---: | ---: | ---: |
| MLX4 | 757.8 → 640.8 | 1082.0 → 1049.4 | 258.6 → 260.6 | 444.8 → 445.6 |
| IQ4_XS | 827.2 → 700.5 | 1233.7 → 1226.1 | 330.8 → 330.9 | 503.6 → 503.3 |

Split by sweep before interpreting these medians. On MLX4, cold
first text fell from 586.7 to 470.9 ms in the first sweep and
moved from 782.9 to 783.2 ms in the second. IQ4_XS went from
662.8 to 493.5 ms and from 878.7 to 879.1 ms respectively.
The change did not resolve the second-sweep slowdown. Even on
exact repeats the revised MLX4 median went from 88.5 ms to
434.8 ms between sweeps. For IQ4_XS it went from 108.2 to
560.3 ms. A reported cache hit does not measure wait time.

Of 1824 paired texts in the affected shapes, 1823 matched.
The MLX4 difference occurred in burst eight on client two with
12 input tokens. Both revised launches and one parent launch
matched float32 MLX-LM. There was one further IQ4_XS difference
in the 16-token control.
Both solo GoAI and llama.cpp matched the two parent responses
on that IQ4_XS prompt.

### Separate scoring and restored state

Check each checkpoint against independent prefill of each prefix
and one final scoring token. In the extended cases, prefill all
prefixes, remember each prefix before processing its final token
and compare the resulting vocabulary distributions. Release all
sequences and compare again after restoring each prefix. Use 16
prompts of each length from eight through twelve, 12 prompts of
length twelve, and four repetitions of the lengths 8, 9, 10, 12
in one mixed batch.

On IQ4_XS the exploratory test changed the top token for client
15 after restoring the eight-token case. Total variation was
0.000242. Keep the original IQ4_XS collection policy even though
the synthetic sweep showed a speedup. At model load, verify all
32 feed-forward gates are MLX4 in addition to the existing device,
layout and per-layer checks. Reject mixed and incomplete gate sets.

The final tests enable the longer cases on MLX4 and check that
IQ4_XS keeps its previous path. All 484 distribution comparisons
retained the top token, with maximum total variation 0.002123.
Replay the fixed-slot sweeps once on the final build. All 448
responses matched the corresponding exploratory MLX4 runs.
Median first text for all on affected natural prompts was 478.0 ms.

```sh
go test -race ./nlp/gpu -run '^TestDense(Burst|PeerScoring)|^TestQwen35MLX4Gates$' -count=10
GOAI_TEST_MLX_QWEN35_9B="$MLX" GOAI_TEST_IQ4_XS_QWEN35_9B="$IQ" go test ./nlp/gpu -run '^TestDense(MLX|IQ4XS)PromptPeers$' -count=1 -v
```

## Full prefill window for dense 9B MLX4

Compare `441410fd2` on a 19-core M2 Pro, Go 1.27.5, with
Qwen3.5-9B-4bit. After the [eleven-row change](perf-notes-calibration.md#extending-mlx4-beyond-ten-rows),
retest the [previous 12-token boundary](#collecting-9b-mlx4-and-iq4_xs-prefixes).
The decoder can keep 16 streams busy, yet the 112-row scoring
budget stopped collection at eight clients for 13-token inputs
and three clients for 32-token inputs.

For this layout the scheduler can prefill up to 16 prefixes and
score their last tokens separately. Estimate arrivals from the
512-row Metal tile when the first prompt has at most 32 tokens
and at least nine clients fit the configured budgets. Sixteen
32-token requests need 496 prefix rows. Keep the 112-row joint
scoring limit, the actual slot and token budgets and the existing
admission checks. The first request after a quiet second still
starts immediately. Smaller bursts may wait an additional 2.5 ms
after a second request arrives. At 33 tokens keep the original
target. IQ4_XS and Q4_K retain their previous rules.

### Synthetic boundary sweep

Use the [short prompt seed formula](#cold-q4_k-prompt-bursts),
16 simultaneous clients and eight greedy outputs. Run
`-np 16 --calibrate off --spec-type none --no-mmproj`. Sweep
12, 13, 16, 17, 20, 24, 28, 32 and 33 input tokens twice per
process, continuing the burst index. Launch parent, candidate,
candidate, parent. Each request reported zero cached tokens.
The candidate used a literal 32-token bound. The final code
derives it from tile size and maximum peer count.

Median milliseconds from earliest submission follow. The middle
row covers 28 bursts per build. Each control covers four bursts.

| Tokens per client | Everyone has text | All finished |
| --- | ---: | ---: |
| 12 | 599.1 → 599.1 | 1072.1 → 1071.6 |
| 13–32 | 1389.1 → 857.0 | 1702.2 → 1330.6 |
| 33 | 1731.8 → 1715.2 | 2177.5 → 2173.3 |

Of 576 paired texts, two differed. Both were client one of burst
12, a 17-token input. Both candidate outputs matched independent
float32 MLX-LM with a fresh cache. For every length from 13 to
32 compare grouped prefix prefill, final scoring and restored
sampling rows with independent requests. Include nine 16-token
prompts and a mixed burst repeating lengths 13, 17, 24 and 32.
All 1040 comparisons including existing cases kept their top
token with maximum total variation 0.000985.

```sh
GOAI_TEST_MLX_QWEN35_9B="$MLX" go test ./nlp/gpu -run '^TestDenseMLXPromptPeers$' -count=1 -v
go test -race ./nlp/gpu -run '^TestDense(Burst|PeerScoring)' -count=10
```

### Natural prompts through 33 tokens

Repeat the [same-weight natural prompt comparison](#same-weight-natural-prompts)
with the final executable. Use the same 16 place names. Append
successive words of “is the capital of which country and what is
its population today and how many people live in the largest city
in that country and which major languages are spoken there now”.
Check every input against the tokenizer and the oMLX tokenize
endpoint. Warm up on the longest Paris prompt, then run the
nine lengths in the same order as the synthetic sweep.

Disable caching and check the reported input and output lengths
and zero cache hits. Run parent, revision, oMLX, oMLX, revision,
parent. oMLX 0.8.9 loaded its vision-language engine. GoAI used
`--no-mmproj`. These are streaming HTTP measurements, including
scheduling and server overhead. The table covers the affected
lengths only, 28 bursts and 448 responses per server.

| Server | Everyone has text (ms) | All finished (ms) | Exact float32 MLX-LM texts |
| --- | ---: | ---: | ---: |
| GoAI parent | 1365.7 | 1683.6 | 444/448 |
| GoAI revision | 838.8 | 1310.8 | 444/448 |
| oMLX | 4128.7 | 4538.0 | 124/448 |

Removing one leading space from the reference accounts for 283
more oMLX texts. Another 41 differed further. All 576 GoAI texts
including controls matched across builds. Both builds agreed with
the float32 reference on 572.

### Automatic 9B prefill sweep

Repeat the synthetic method with fresh homes, automatic calibration
and `--no-mmproj`. Launch revision, parent, parent, revision. Each
launch selected 16 slots and 512 prefill rows. Repeat the following
(client count, prompt length) sequence twice with fresh IDs, exact
repeats and five-token extensions.

```text
(8,20) (9,16) (12,20) (16,12) (16,13) (16,16)
(16,17) (16,20) (16,24) (16,28) (16,32) (16,33)
```

Exclude the eight-client control and the 12- and 33-token controls
from the table. Each stage covers 36 bursts per build. All 532
cold requests missed the cache. All repeats and extensions reused
tokens. Report median milliseconds from earliest submission.

| Stage | Everyone has text | All finished |
| --- | ---: | ---: |
| Cold | 1161.0 → 721.4 | 1491.0 → 1193.3 |
| Repeat | 87.2 → 85.6 | 559.1 → 558.0 |
| Extend | 310.5 → 311.4 | 784.1 → 784.9 |

The nine-client repeat took 62.5 → 66.2 ms until everyone saw
text over four bursts per build. At 16 clients the 12-token cold
control took 567.7 → 567.3 ms and the 33-token cold control took
1714.9 → 1716.4 ms.

Across all stages and controls 2070 of 2076 paired texts matched.
Two differences came from the same 24-token cold input in both
launch pairs. Four came from the 33-token control, where both
builds produced both texts. Use the [paired decision method](inference-correctness.md#score-the-first-differing-greedy-token)
with the native completion endpoint and 16 and 13 clients.
Match the captured token sequences to the original text hashes.
The following rows include the fixed-slot discrepancy above.
Burst and client indices start at zero. Output positions start at
one. Each alternative ranked second under float32 replay.

| Sweep | Burst | Client | Inputs | First unequal output | Reference margin | Reference matched |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Fixed | 12 | 1 | 17 | 3 | 0.001011 | Revision |
| Automatic | 8 | 12 | 24 | 1 | 0.001297 | Parent |
| Automatic | 23 | 0 | 33 | 6 | 0.002936 | One launch of each build |

## Smaller MLX4 bursts with longer inputs

Compare `d41522a78` on a 19-core M2 Pro, Go 1.27.5, with
Qwen3.5-9B-4bit. The [full prefill window](#full-prefill-window-for-dense-9b-mlx4)
covered up to 32 tokens, the largest input that fits 16 times
in 512 rows. At 33 tokens the 112-row scoring budget again
limited collection to three clients. At 64 tokens it allowed
one. Eight 64-token prompts need only 504 prefill rows before
the separate sampling step.

For the existing dense MLX4 layout, allow collection through
the per-request scoring limit of 64 when the available slots
and configured budgets fit at least four equal prompts. Keep the
earlier policy for lengths through 32 and above 64. The scheduler
still caps arrivals by the first prompt length, slot count,
token budget and prefill budget. It checks actual lengths when
scheduling the pass. The 112-row joint scoring limit and all
GGUF policies stay unchanged.

### Choose the collection deadline

Use the [short prompt seed formula](#cold-q4_k-prompt-bursts)
with 16 slots, calibration and speculation off, no projector
and eight greedy outputs. At each length in 32, 33, 40, 48, 56,
64 and 65, submit 2, 4 and 8 clients at a barrier. Launch parent,
candidate, candidate, parent. In this screen the candidate also
allowed collection when only two prompts fit. Report median
milliseconds over ten cold bursts per build and client count,
excluding the 32- and 65-token controls.

| Clients | Everyone has text | All finished |
| ---: | ---: | ---: |
| 2 | 275.8 → 275.7 | 513.1 → 513.8 |
| 4 | 635.6 → 537.2 | 925.0 → 842.8 |
| 8 | 1380.0 → 999.9 | 1679.1 → 1322.4 |

One of 196 paired texts differed. At eight clients and 64 tokens
both candidate runs matched one parent launch on client zero.
The other parent matched independent float32 MLX-LM.

Require capacity for four because pairs gained little. This is
a capacity estimate before the rest of the requests arrive. A
pair on a larger server can still wait. Compare 500 µs with 3 ms
from the first submission once a second request has arrived.
Repeat 4 and 8 clients at 33, 48 and 64 tokens twice per launch
in both launch orders. At four clients the shorter deadline
improved median first text from 539.0 to 536.3 ms. At eight
clients with 64 tokens two of four shorter-deadline bursts took
1469 and 1695 ms. All four 3 ms bursts finished first text within
1306 ms. Keep 3 ms for a confirmed burst. A lone request after a
quiet second still starts immediately. A recent burst can leave
a lone request waiting up to 500 µs.

Compare batched prefixes and restored final rows with independent
prefill for all 32 added lengths at eight clients, six lengths
at four clients, one mixed burst and one two-client case. All
1620 distribution comparisons including existing cases kept
the top token. Maximum total variation was 0.000985.

```sh
GOAI_TEST_MLX_QWEN35_9B="$MLX" go test ./nlp/gpu -run '^TestDenseMLXPromptPeers$' -count=1 -v
go test -race ./nlp/gpu -run '^TestDenseBurstSeparateScoring$' -count=10
```

### Eight-client natural prompts

Repeat the [natural prompt comparison](#natural-prompts-through-33-tokens)
with eight slots on both servers and the first eight place names.
Append “and how far is the airport from the city center by train
or bus and what time does the last train leave for the city each
night during the summer months of the year” to the previous text.
Take prefixes of 32, 33, 40, 48, 56, 64 and 65 tokens. Check
token IDs against oMLX before timing. Use the longest Paris
prompt for warmup. Run two ascending sweeps per process with
caching disabled and verify zero cached tokens and eight outputs.

Launch parent, revision, oMLX 0.8.9, oMLX, revision, parent.
Use the same 9B MLX4 directory. oMLX loaded the vision-language
engine and GoAI disabled the projector. The table covers 20
affected bursts per server. Times include scheduling and streaming
through the HTTP endpoints.

| Server | Everyone has text (ms) | All finished (ms) | Exact float32 MLX-LM texts |
| --- | ---: | ---: | ---: |
| GoAI parent | 1357.2 | 1662.1 | 160/160 |
| GoAI revision | 988.0 | 1309.3 | 160/160 |
| oMLX | 3393.5 | 3653.4 | 28/160 |

Removing one leading space from the reference accounts for 119
additional oMLX texts. Another 13 differed further. Both GoAI
builds matched the reference on all 224 requests including the
controls. At 32 tokens median first text for all moved from
932.6 to 946.9 ms and at 65 from 1610.6 to 1611.1 ms.

### Automatic plans and requests beyond one tile

Use the same model with `--calibrate auto --no-mmproj` and
isolated homes. Run revision, parent, parent, revision. Each
launch selected 16 slots and 512 prefill rows with fresh
calibration. Run the following (client count, input length)
pairs twice with fresh IDs, exact repeats and five-token
extensions. Keep numbering continuously from zero.

```text
(1,48) (2,40) (4,33) (4,48) (4,64)
(8,32) (8,33) (8,40) (8,48) (8,56) (8,64) (8,65)
(12,40) (16,48) (16,64)
```

Exclude lengths 32 and 65 from the medians below. Times are
milliseconds from the earliest submission. All 396 cold requests
per build missed and all 396 requests per warm stage reused
tokens. The 16-client cases require more than one 512-row pass.

| Clients | Bursts per build and stage | Cold first text for all | Cold completion | Repeat first text | Extension first text |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 150.3 → 150.9 | 339.3 → 338.9 | 29.5 → 30.0 | 47.5 → 47.0 |
| 2 | 4 | 233.8 → 237.6 | 477.9 → 482.1 | 37.8 → 41.5 | 63.5 → 67.3 |
| 4 | 12 | 692.1 → 539.2 | 943.6 → 844.6 | 50.2 → 53.7 | 91.5 → 94.0 |
| 8 | 20 | 1383.5 → 1000.9 | 1683.0 → 1323.3 | 56.7 → 59.8 | 165.1 → 167.7 |
| 12 | 4 | 1568.5 → 1244.1 | 1949.6 → 1679.7 | 77.5 → 76.5 | 251.8 → 252.9 |
| 16 | 8 | 2814.7 → 2795.8 | 3182.7 → 3109.5 | 87.5 → 90.3 | 312.3 → 312.6 |

Of 1380 paired texts including controls, 1379 matched. The
difference was client three of cold burst 23 at 48 input tokens.
Both revisions and the second parent matched float32 MLX-LM.

## Live MLX4 scoring

At `6f108b58e`, a short Qwen3.5-9B-4bit request arriving
during generation waited for a second pass to score its
last row. On M2 Pro, include that row if one decode token
and the entire incoming suffix fit in eight rows. Use the
existing measured dense MLX4 policy. Leave other formats,
multiple active streams and previously split prompts alone.

The active slot advances once. Only the new prompt can
publish a replay. Exclude the live row from the prefix
scan, then include both sampling rows after the snapshot.
A zero-length span is invalid. Under snapshot pressure,
the incoming request can use an idle slot without reserving
space for a second replay. If no page is available, retain
the normal buffer recycling policy.

### Compare the servers

Use Go 1.27.5 on a 19-core M2 Pro and the same Qwen3.5-9B
MLX4 directory on all servers. Disable prompt caching,
speculation and calibration on GoAI. Use 16 slots and
16384 unified KV tokens with 2048 per slot. Run oMLX
0.8.9 with 16 concurrent requests and caching disabled.
oMLX selected its VLM engine. GoAI disabled the projector.
Use greedy streaming completions, repetition penalty one
and EOS ignored.

Take the first eight tokens of each of the
[natural prompts](#natural-prompts-through-33-tokens).
Use the same 16 place names in order. Verify every prefix
of length 2–8 against oMLX tokenization. Warm with the
eight-token Paris input and four outputs. Start an
eight-token prompt requesting ten outputs. Upon its
first text, submit a second request for four outputs.
Sweep lengths 2 through 8 twice. For trial r starting at
one, the live client uses place index r modulo 16 and
the new request uses (r + 8) modulo 16, indexed from zero.

Run parent, revision, oMLX, oMLX, revision, parent in
separate processes. Exclude the eight-token control from
the medians. Time from submission of the second request.
For each trial take the largest gap between nonempty text
events on the live stream overlapping the new client's
wait. Median milliseconds across 24 trials per server follow.

| Server | Incoming first text | Both finished | Live gap |
| --- | ---: | ---: | ---: |
| GoAI parent | 104.59 | 289.54 | 42.23 |
| GoAI revision | 71.69 | 287.13 | 42.79 |
| oMLX | 296.61 | 404.35 | 152.08 |

The revision saved 31% on incoming first text and added
0.56 ms to the median gap. At eight input tokens the
parent and revision took 106.84 and 105.37 ms to first
text. This comparison covers a short overlap with the
specified server configurations.

Generate both continuations independently with FP32
MLX-LM on the same weights. Include controls. Each GoAI
build matched all 56 reference texts. oMLX matched four
exactly. Removing leading spaces from the reference
accounted for all 52 remaining differences.

### Automatic calibration and replay

Repeat the [live stream protocol](perf-notes-calibration.md#scoring-beside-a-live-stream)
on Qwen3.5-9B-4bit with the same active and incoming
output counts. Sweep 2–8 tokens twice for each prefix
length, revision then parent, with fresh automatic
calibration. Both selected 16 slots, 512 prompt rows,
31 mixed rows and F16 KV.

| Cached tokens | Server | Incoming first text | Both finished | Live gap |
| ---: | --- | ---: | ---: | ---: |
| 0 | Parent | 103.53 | 285.19 | 42.36 |
| 0 | Revision | 69.94 | 279.11 | 42.81 |
| 128 | Parent | 107.02 | 289.19 | 43.34 |
| 128 | Revision | 73.23 | 282.66 | 46.17 |

Medians cover 12 trials per cell in milliseconds. The
cached case saved 33.79 ms for the new request and added
2.83 ms to the median live gap. All 56 paired response
texts matched, including controls.

For a separate fixed-capacity check enable caching and
repeat the incoming request and then the original stream
after each pair finishes. Sweep 2–8 tokens once per prefix
length. Run once with a single initial prime and once
with the 128-token header primed before each extension.
Across both builds and sweeps all 112 exact repeats
restored the prompt through its penultimate row and
reproduced the original response text.

An exact repeat does not establish that the earlier
header is still reusable. With just one prime, both
builds restored 128 tokens on the first extension and
zero on the next six. Re-priming restored every header.
The mixed scoring change leaves that eviction issue open.

Check the live and incoming predictions, the next live
row and the restored incoming sequence against the
previous schedule. All 51 distribution comparisons kept
the top token. Maximum total variation was 0.000497.

```sh
go test -race ./nlp/gpu -run '^TestLive(MLXReplay|DensePromptPlan)' -count=10
GOAI_TEST_MLX_QWEN35_9B="$MODEL" go test ./nlp/gpu -run '^TestLiveMLXPromptScores$' -count=1 -v
```

## Retaining aligned idle replays

At `35898e091`, [both exact replays](#live-mlx4-scoring)
could succeed while the next extension of their shared
header recomputed the entire prompt. Reproduce this with
16 slots on the 19-core M2 Pro and Go 1.27.5. Record each
slot's live length, private snapshot, idle replay flag,
selected length and shared page checkpoint count.

On Qwen3.5-9B-4bit, five private snapshots filled the
buffer pool. The 128-token header survived as an idle
slot's live recurrent state. Its first extension resumed
there, moving the scan beyond row 128. The KV pages alone
could not rewind that scan. The next extension hit zero
rows. Re-priming the header between requests hid the miss.

### Compare three ways to retain the header

* Copy the scan into the oldest idle slot before advancing.
  All seven extensions hit, but the destination could own
  another useful snapshot. Excluding protected slots and
  newer or longer histories left four hits out of seven.
* Save the aligned replay through the bounded checkpoint
  allocator as an intermediate stop. This restored all
  seven hits at 64, 128 and 160 rows on the 9B MLX4 model.
  At 256 rows the next allocation recycled the stop.
* Keep the original prompt priority when converting the
  idle replay to a page checkpoint. It remains evictable
  and receives no queue protection. The normal per-slot,
  byte and short-checkpoint limits still apply. Exact
  repeats and partial-page replays keep their old behavior.

This change applies to dense Qwen3.5. An eligible extension
can spend one snapshot or displace another cache entry.
It requires no new KV page and does not increase the
configured budget.

### Reproduce the pressure sequence

Use the [live stream timing protocol](perf-notes-calibration.md#scoring-beside-a-live-stream)
with caching enabled throughout. After warmup, visit
header lengths 0, 64, 128, 160 and 256. For nonempty
headers replace the first ID with 8000 plus the header
length and continue the 187-ID sequence cyclically. Prime
once with ID 13 appended and eight output tokens. For
each length sweep incoming suffixes 2 through 8 once.
Number the trials continuously from one. After each pair
finishes, repeat the incoming request and then the original
stream. Require full replay through the penultimate row
and compare complete response text.

```sh
go test ./nlp/gpu -run '^TestMetalIdleReplaySibling$' -count=1
go test -race ./nlp/gpu -run '^TestShortCheckpointPressure$|^TestIdleReplay' -count=10
```

### Fixed-capacity results

Compare one process per model and build, using the parent
timings from the checkpoint-priority screen. Report median
milliseconds to first nonempty text over seven extensions
per cell. Each pair is parent → revision.

| Model | No header | 64 tokens | 128 tokens | 160 tokens | 256 tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9B MLX4 | 72.4 → 70.5 | 319.4 → 72.0 | 545.9 → 72.0 | 646.2 → 72.2 | 955.7 → 72.1 |
| 9B Q4_K_M | 127.4 → 124.9 | 337.4 → 125.7 | 533.5 → 127.9 | 658.3 → 126.0 | 918.2 → 127.9 |
| 9B IQ4_XS | 123.5 → 124.6 | 338.0 → 124.8 | 567.1 → 125.1 | 670.9 → 124.2 | 949.4 → 124.1 |
| 2B Q4_K_M | 36.9 → 38.5 | 91.9 → 38.4 | 145.3 → 38.2 | 174.2 → 37.6 | 243.0 → 37.6 |

The parent hit the first extension of every header and
missed the next six. The revision hit all 112 extensions.
At 256 tokens on MLX4, median time until both streams
finished fell from 1041.6 to 282.3 ms and the median
largest overlapping live gap fell from 109.3 to 45.1 ms.
The benefit depends on repeated branches after snapshot
pressure. Cold medians on 9B IQ4_XS and 2B Q4_K_M
increased by up to 1.53 ms.

All 560 exact replay requests across the two builds
restored the expected number of rows. Of 280 original
responses, 279 matched across builds. Trial 17 on 9B
Q4_K_M changed the active stream, which ran alongside
four uncached rows instead of 132. Its exact repeat on
the revision also differed from that first response.
Token-by-token CPU replay of the active prompt starting
with ID 2700 chose token 220 at output six, ahead of
393 by 0.002035 logits. Continuing greedily after either
choice reproduced the parent and revised texts respectively.
The incoming response matched. Cache reuse changes the
projection width and can change a near-tied decision.

### Held-out lengths and automatic calibration

Repeat on 9B MLX4 in parent, revision, revision, parent
order with lengths 0, 32, 63, 96, 192 and 224. Use incoming
suffix lengths 3 through 7. Both builds retained all ten
32-token hits and missed eight of ten 63-token extensions.
The latter ends inside a page. For each of the last three
lengths the parent hit twice and the revision hit ten times.

| Header | Parent first text (ms) | Revised first text (ms) |
| ---: | ---: | ---: |
| 0 | 69.95 | 70.66 |
| 32 | 71.13 | 71.17 |
| 63 | 315.65 | 316.12 |
| 96 | 425.22 | 72.16 |
| 192 | 754.88 | 72.11 |
| 224 | 859.49 | 72.31 |

All 240 exact repeats restored the expected counts and
reproduced their original texts. Of 60 distinct first
responses, 59 matched across builds in both orders. The
exception was trial 27, a four-token extension of the
224-token header. FP32 MLX-LM favored the revision's first
token 198 over 271 by 0.003915 logits. Forcing 271 and
continuing greedily reproduced the parent text.

Repeat the initial 0–256 sweep with fresh automatic
calibration, parent then revision. Both selected 16 slots,
512 prompt rows, 31 mixed rows and F16 KV. Both already
retained all 28 nonempty header hits and all 70 exact
replays per build. All 70 paired original texts matched.
Median first text at 128 tokens was 72.22 versus 72.12 ms
and at 256 tokens 73.01 versus 72.55 ms. This workload
shows no material gain with sufficient replay capacity.

## Retaining partial replay pages

At `36a6dd7e1`, [aligned idle replays](#retaining-aligned-idle-replays)
survived an extension. With a 63-token header, the first
extension hit but later siblings still missed. Compare the
cache owner before extending, after extending and after an
exact repeat. Log the private buffer, live scan length and
idle replay flag separately from the reported token count.

On Qwen3.5-9B-4bit, extending the idle-slot policy to partial
pages restored all five hits at 76, 127, 159 and 255 tokens.
It still missed four of five extensions at 33 and 63.
Those headers lived in private snapshots. Saving the next
prompt in that slot replaced the previous snapshot.

Use the existing branch-page copy for dense Qwen3.5 once
the header contains at least one full page. Only the last
page is writable. If the restored slot owns a matching
private snapshot, transfer that buffer to the branch after
copying the tail. Otherwise save the idle scan under the
existing checkpoint limits. Budget one extra page for
the tail when the caller specifies a cache byte limit.
An exact repeat still needs only the sampling row.

The Metal tests write a different token in the first
continuation before checking the sibling's logits bit
for bit. Check both F16 and Q8 KV, snapshot accounting,
a full pool and a byte budget one byte below the required
amount. Force recorder failure and verify the private
snapshot and page count survive unchanged.

```sh
go test ./nlp/gpu -run '^TestMetal(IdleReplaySibling|PrivateReplaySibling|DeferredReplayTail|BranchReusesIdlePage)$' -count=1
```

### Fixed-capacity comparison

Follow the [pressure sequence](#reproduce-the-pressure-sequence)
on a 19-core M2 Pro with Go 1.27.5. Run revision then
parent in separate processes. Visit 0, 33, 63, 76, 127,
159 and 255 header tokens, with suffixes 2 through 6.
Use 16 slots and 16384 unified KV tokens with 2048 per
slot, calibration and speculation off. The table shows
median milliseconds until first text for the incoming
request across five extensions, parent → revision.

| Model | No header | 63 tokens | 127 tokens | 255 tokens |
| --- | ---: | ---: | ---: | ---: |
| 9B MLX4 | 71.7 → 71.8 | 318.2 → 72.4 | 537.5 → 72.7 | 941.9 → 72.1 |
| 9B Q4_K_M | 126.4 → 127.6 | 326.0 → 127.5 | 528.4 → 128.0 | 912.4 → 128.0 |
| 9B IQ4_XS | 124.5 → 124.7 | 332.6 → 125.2 | 542.6 → 123.5 | 950.4 → 125.9 |
| 2B Q4_K_M | 37.2 → 39.2 | 90.0 → 39.4 | 149.9 → 39.6 | 252.1 → 40.1 |

Across the nonempty headers, full hits rose from 28 to
120 out of 120. At 255 tokens on MLX4, time until both
clients finished fell from 1025.0 to 279.1 ms. The
median largest overlapping gap on the live stream fell
from 108.6 to 45.1 ms. Cold control medians rose by up
to 2 ms. Savings depend on the parent losing a header
that later requests need.

All 560 exact replay requests restored the expected token
counts. Of 280 original texts, 279 matched across builds.
On 9B Q4_K_M the active stream in trial 17 differed from
its own repeat on the parent. This is the [same near tie](#fixed-capacity-results)
with first ID 2700. The incoming request now has three new
tokens after a 76-token header. The revised stream matched
CPU greedy replay. Forcing the CPU runner-up at output
six reproduced the parent text. All revised texts matched
their own repeats.

### Held-out partial headers

Repeat on 9B MLX4 in parent, revision, revision, parent
order. Use lengths 0, 31, 32, 47, 95, 129, 193 and 257,
and four extensions of 3 through 6 tokens per header.
Each cell covers eight trials per build. Every original
text matched across builds and all 256 exact repeats
restored the expected count and reproduced their text.

| Header | Parent first text (ms) | Revised first text (ms) |
| ---: | ---: | ---: |
| 0 | 71.83 | 71.98 |
| 31 | 211.49 | 211.61 |
| 32 | 72.62 | 72.43 |
| 47 | 246.01 | 72.68 |
| 95 | 424.62 | 72.70 |
| 129 | 544.61 | 72.63 |
| 193 | 763.11 | 72.98 |
| 257 | 948.04 | 73.09 |

The 31-token case has no complete page to index.
Both builds missed six of its eight extensions.
The aligned 32-token control hit every time.

### Automatic calibration

Repeat on 9B MLX4 in parent, revision, revision, parent
order with fresh calibration directories. Use lengths
0, 63, 127 and 255 and suffixes 2 through 6. All four
launches selected 16 slots, 512 prompt rows, 31 mixed
rows and F16 KV. Shared KV capacity varied from 302848
to 376000 tokens. The parent still lost the longer
headers in both orders.

| Header | Full hits, parent → revision | First text (ms) | Both finished (ms) | Live gap (ms) |
| --- | ---: | ---: | ---: | ---: |
| 0 | n/a | 71.62 → 71.55 | 279.68 → 278.89 | 44.84 → 44.49 |
| 63 | 10 → 10 | 73.05 → 72.27 | 281.63 → 280.43 | 46.08 → 45.81 |
| 127 | 2 → 10 | 534.78 → 72.41 | 628.92 → 280.94 | 107.54 → 45.73 |
| 255 | 2 → 10 | 946.67 → 73.65 | 1027.88 → 283.63 | 108.88 → 46.31 |

Each cell covers ten trials per build. Times are medians.
The live gap is the longest pause between live text events
overlapping the incoming wait. All 80 paired response texts
matched. All 160 exact repeats restored their expected
counts and reproduced the originals. The large gains
require siblings that would otherwise miss. Unrelated
requests and already retained headers saw little change.

## Reusing a header before the first full page

The first 32-token page had no parent in the cache. An extension
could consume a shorter saved prompt and leave no way to find
it again. The first fix for dense Qwen3.5 on Metal kept the
most recent such fork at the root of the hash chain. Use the existing eight-token
page-start threshold as a minimum for spending a whole KV page.
Check longer matches first and clear the root on state eviction.
The snapshot counts against the same budget as longer prompts.

### Check the order of the misses

Compare against `a8b73feb2` on M2 Pro with Qwen3.5-9B MLX4,
16 slots, 16384 unified KV tokens and 2048 per slot.
Follow the [pressure sequence](#reproduce-the-pressure-sequence)
with suffixes 2 through 6. Start a fresh server for each sweep.

- Visit 0, 7, 8, 12, 16, 24, 31 and 32 tokens.
- Then visit 31, 30, 29, 25, 24, 16, 8, 7, 0 and 32 tokens.

The first prototype indexed multiple short snapshots. It missed
all five extensions at 31 tokens in the first sweep. Moving 31
to the front restored all five, but the prototype then missed
all five at 25. Limiting the root to one snapshot restored 60
of 60 eligible extensions across both sweeps, up from 15 with
the parent. The parent already hit four of five at 31 when it
came first. Both builds hit twice in ten trials at seven tokens
and ten times in ten at 32.

Median milliseconds to first nonempty text in the first sweep,
five trials per cell, before the final bookkeeping change to
report the precise length during eviction.

| Header | Parent | One snapshot |
| ---: | ---: | ---: |
| 0 | 71.44 | 71.31 |
| 7 | 117.72 | 115.71 |
| 8 | 116.95 | 71.97 |
| 12 | 120.99 | 72.12 |
| 16 | 140.12 | 73.06 |
| 24 | 162.22 | 72.82 |
| 31 | 212.37 | 72.06 |
| 32 | 72.35 | 71.96 |

All 180 paired responses matched across builds and all 360
exact repeats restored the expected token counts and text.
Alternating distinct short headers could still miss because
only the latest retained branch had a root snapshot. See
[Alternating short headers](#alternating-short-headers).

```sh
go test -race ./nlp/gpu -run '^TestMetal(RootReplayReplacement|IdleReplaySibling|PrivateReplaySibling)$' -count=10
```

### Automatic calibration with the final build

Run parent, revision, revision, parent with fresh calibration
directories, lengths 0, 8, 16, 24, 31 and 32 and the same five
suffixes. All four servers chose 16 slots, F16 KV, 512 prompt
rows and 31 mixed rows. Shared KV varied from 322528 to 387232
tokens. The table shows full hits out of ten and median times
in milliseconds. The gap is the longest pause between live
text events overlapping the incoming wait.

| Header | Hits | First text | Both finished | Live gap |
| ---: | ---: | ---: | ---: | ---: |
| 0 | n/a | 70.84 → 71.41 | 278.18 → 280.22 | 43.90 → 44.16 |
| 8 | 6 → 10 | 73.19 → 71.44 | 281.47 → 277.69 | 45.47 → 44.94 |
| 16 | 2 → 10 | 140.56 → 71.76 | 320.66 → 277.91 | 78.05 → 45.09 |
| 24 | 2 → 10 | 161.40 → 72.29 | 342.49 → 279.79 | 99.44 → 45.50 |
| 31 | 2 → 10 | 210.32 → 71.76 | 364.21 → 278.64 | 106.25 → 45.09 |
| 32 | 10 → 10 | 72.76 → 72.32 | 280.78 → 281.27 | 45.41 → 45.45 |

All 60 response texts agreed across all four launches.
All 240 exact repeats matched in text and cached token count.
These are cache reuse gains for sibling requests. Cold prompts
and headers already hitting the cache saw little change.

### Held-out GGUF lengths

Run the final build then the parent with fixed capacity,
Qwen3.5 Q4_K_M weights, lengths 0, 9, 15, 21, 30, 33 and 63
and suffixes 3 through 6. Here are the median milliseconds
to first text at the four eligible lengths.

| Model | Full hits | 9 | 15 | 21 | 30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2B | 6 → 16 | 40.67 → 39.29 | 46.48 → 39.28 | 50.37 → 40.52 | 64.16 → 39.83 |
| 9B | 4 → 16 | 141.41 → 127.59 | 161.70 → 127.56 | 170.57 → 127.41 | 224.82 → 127.84 |

All 112 original responses agreed across builds. All 224 exact
repeats restored the expected count. Two repeats changed text,
both at the same 9B control outside the new path. In trial 21
with a 33-token header and three-token suffix, both builds
originally returned the same text. Independent token-by-token
CPU decode ranked 6265 above 6522 by 0.00144 logits at step
four. Choosing 6522 reproduced the original Metal text hash.
The harness recorded a mismatch flag for the repeat, so its
winning token is unknown.

## Alternating short headers

A run of siblings from one prompt tests whether a replay
survives one extension. Alternating two prompts tests whether
it survives an intervening branch. With one root snapshot,
the second header could displace the first even when their
combined state fit in the cache.

Keep at most two short replays. Recycle the least recently
used state when a third arrives. Update recency after a
successful attachment or explicit reuse. A lookup alone must
leave the eviction order unchanged. Choose the longest match
even if the shorter one was used more recently.

Use the existing page and snapshot budgets. For a second root,
allow space for four snapshots in the ordinary allowance and
for four snapshots plus two pages under an explicit byte cap.
This leaves room for the incoming request and a live stream.
A two-checkpoint slot limit keeps the single-root policy.

### Separate ownership from reuse

The two-entry index alone restored all 20 alternating requests
on 9B MLX4 at fixed capacity. On 2B Q4_K_M it restored only six
of 16. The decoder could copy a private prompt to an empty slot
to preserve the original continuation. When the original slot
was recycled, the copy had already advanced past the shared
header. Mark the spare copy as a replay source before its first
extension. The same length, model and budget checks apply.

For a correctness check, prefill two 31-token headers that
differ only in their final token. Extend each through a spare
slot, discard the original owner's state and alternate six
restores. Require exact agreement with each original logit
vector. Also check overlapping lengths, eviction order,
adapter isolation and release accounting.

```sh
go test -race ./nlp/gpu -run '^TestMetal(RootReplay.*|IdleReplaySibling|PrivateReplaySibling)$' -count=10
```

### Reproduce the alternating requests

Compare against `6b52ae042` on M2 Pro. Use the
[pressure sequence](#reproduce-the-pressure-sequence) with
one live stream. For each suffix length, visit every header in
order. Number headers from zero and add 256 times this index
to the first token ID so even equal lengths have distinct
content. Prime each header immediately before its first use.
Continue numbering requests across all visits. Repeat the
incoming request and the live request after each pair.

For Qwen3.5-9B MLX4, alternate 24 and 31 tokens with suffixes
2, 3, 4, 5, 6, 3, 4, 5, 6 and 2. Run automatic calibration
in parent, revision, revision, parent order with fresh homes.
All four servers chose 16 slots, 512 prompt rows, 31 mixed
rows and F16 KV. Shared KV ranged from 313920 to 318464
tokens. Report medians in milliseconds over 20 trials per
header per build. The gap is the longest pause between live
text events overlapping the incoming wait.

| Header | Full hits | First text | Both finished | Live gap |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 8 → 20 | 162.62 → 73.52 | 343.69 → 282.68 | 99.70 → 46.33 |
| 31 | 20 → 20 | 73.58 → 73.53 | 283.07 → 283.00 | 46.51 → 46.61 |

All 40 original responses agreed across all four launches.
All 160 exact repeats restored their expected counts and text.

### Capacity and output controls

Use fixed capacity with 16 slots, 16384 unified tokens and
2048 tokens per slot. Run revision then parent. Cycle through
21, 27 and 31 tokens with suffixes 2 through 6. Full hits
improved from 7 to 11 of 15. The 27-token median fell from
163.12 to 73.25 ms. The 31-token header still missed four
times on each build. Two snapshots cannot retain every
branch in this workload.

All 30 original responses matched across builds and all 60
exact repeats restored the expected count. On both builds the
incoming text in trial 13 ended in “The TRA regional” and its
repeat ended in “The TRA”. This discrepancy remains unresolved.

Alternate two distinct 30-token headers with the ten suffixes
from the automatic run. Hits increased from 12 to 20 of 20.
The median moved only from 73.58 to 73.19 ms because most
requests already hit. Repeat the earlier sequential sweep at
31, 30, 29, 25, 24, 16, 8, 7, 0 and 32 tokens, with suffixes
2 through 6. Both builds retained all 35 eligible headers.
The zero-header control measured 71.88 and 71.69 ms. Across
these two checks, all 140 paired responses matched and all
280 exact repeats agreed in count and text.

### Held-out alternating GGUF prompts

Run parent then revision with the same fixed capacity. Alternate
23 and 29 tokens with suffixes 2, 3, 4, 5, 6, 3, 4 and 5.
Times are median milliseconds to first text over eight trials
per header. Hits combine the two headers.

| Qwen3.5 model | Full hits | 23 tokens | 29 tokens |
| --- | ---: | ---: | ---: |
| 2B Q4_K_M | 6 → 16 | 50.94 → 39.64 | 59.39 → 39.09 |
| 9B Q4_K_M | 10 → 16 | 181.36 → 127.26 | 128.02 → 127.87 |
| 9B IQ4_XS | 10 → 16 | 195.70 → 126.16 | 125.81 → 125.53 |

All 96 paired original responses matched and all 192 exact
repeats restored the expected count and text. These results
measure reuse across sibling prompts on GoAI. They do not
establish a cold prefill gain or a lead over another server.

## Parking short headers in idle slots

Two snapshots can serve two alternating families. To find out
where the next two went, trace the selected source, writable
destination, private prompt lengths, idle states and the two
root lengths before each admission. A 31-token header followed
by a two-token suffix is a useful diagnostic. Replaying all
but the final token lands exactly on a 32-token page boundary.

In a fixed-capacity screen with four families, the parent
restored 12 of 20 extensions. Copying an overflow prompt
to an ordinary idle history restored 13. Keeping a digest
with the idle state and leaving its page evictable restored
16. The exact repeat could still consume the 31-token slot
even though a full-page checkpoint supplied the answer.
Using another destination for that repeat restored all 20.

That prototype still tied parking to exhaustion of the
ordinary snapshot budget. Automatic calibration could enlarge
the budget, leaving the two-entry index as the limiting
factor. Both builds then restored only 14 of 20. The revised
policy checks idle slots separately once both root entries
are occupied. It uses at most a quarter of the slots for
these extra states, requires room under any explicit cache
budget and keeps the KV pages evictable. A match needs the
correct token digest, a resident page and a free writable
page. The two ordinary snapshots retain their existing limits.

### Verification

Compare against `0f61a14ba` on M2 Pro. Follow the
[alternating protocol](#reproduce-the-alternating-requests)
with Qwen3.5-9B MLX4. Visit 21, 27, 31 and 24 tokens for
each suffix length from 2 through 6. Prime each family once
and repeat both requests after every pair. Measure first
nonempty text, completion of both requests and the longest
live text gap overlapping the incoming wait, in milliseconds.

```sh
CGO_ENABLED=0 go test ./nlp/gpu -run '^TestParkedRootSelection$'
go test -race ./nlp/gpu -run '^TestMetal(ParkedRootReplay|RootReplay.*|IdleReplaySibling|PrivateReplaySibling)$' -count=10
```

The Metal fixture compares the complete logits with the
original prefill for F16 and Q8 KV. It refreshes one of two
parked headers, inserts another, checks the older one missed,
then evicts the refreshed header's page and requires a miss.

### Four rotating headers

Run automatic calibration in parent, revision, revision,
parent order with fresh homes. All servers chose 16 slots,
512 prompt rows, 31 mixed rows and F16 KV. Shared KV ranged
from 306528 to 362304 tokens. Each cell covers ten trials
per build. Times are medians, parent → revision.

| Header | Full hits | First text | Both finished | Live gap |
| ---: | ---: | ---: | ---: | ---: |
| 21 | 4 → 10 | 162.64 → 73.85 | 344.15 → 282.06 | 99.55 → 46.38 |
| 27 | 4 → 10 | 163.44 → 73.56 | 348.64 → 282.88 | 100.28 → 46.57 |
| 31 | 10 → 10 | 74.30 → 73.15 | 285.12 → 282.52 | 46.92 → 46.54 |
| 24 | 10 → 10 | 74.65 → 73.59 | 284.68 → 282.02 | 47.09 → 46.12 |

All 40 original responses agreed across all four launches.
All 160 exact repeats restored the expected counts and text.

Repeat with 16 slots and 16384 unified KV tokens, 2048 per
slot, calibration and speculation off. Run revision then
parent. With five trials per header, the misses shifted to
the last two families. Full hits improved from 12 to 20 of
20. At 31 tokens first text fell from 212.23 to 73.10 ms,
completion from 367.51 to 282.17 ms and the live gap from
107.29 to 45.74 ms. At 24 tokens first text fell from
162.55 to 72.96 ms. Both other medians stayed below 74 ms.
All 40 paired responses matched and all 80 exact repeats
agreed in count and text.

### Pressure controls and held-out models

At fixed capacity, repeat the sequential sweep over 31, 30,
29, 25, 24, 16, 8, 7, 0 and 32 tokens, suffixes 2 through 6.
Both builds hit all 35 eligible short branches. The zero-header
median was 71.67 ms on the parent and 71.56 ms on the revision.
Then rotate seven families in order, 21, 27, 31, 24, 16, 19
and 23, with suffixes 3 through 5. Hits rose from 11 to 19 of
21. The 31-token family still missed twice in three visits.
The two tests ran revision first. All 142 paired original
responses and all 284 exact repeats agreed, including counts
on the repeats.

For Qwen3.5 GGUF, run parent then revision with the same fixed
capacity. Visit 23, 29, 28 and 30 tokens for each suffix from
3 through 6. Times are median milliseconds to first text over
four trials per family. Hits combine the four families.

| Model | Full hits | 23 tokens | 29 tokens | 28 tokens | 30 tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2B Q4_K_M | 11 → 16 | 51.62 → 39.37 | 53.39 → 38.97 | 39.51 → 39.84 | 39.38 → 39.12 |
| 9B Q4_K_M | 10 → 16 | 127.72 → 128.18 | 127.78 → 127.72 | 205.01 → 127.34 | 227.53 → 127.70 |
| 9B IQ4_XS | 10 → 16 | 125.55 → 126.06 | 126.36 → 126.20 | 192.55 → 125.18 | 228.28 → 125.34 |

All 96 paired original responses matched and all 192 exact
repeats restored the expected counts and text. The gains
depend on repeated branches and available idle slots.

## Collecting two passes of cold dense prompts

The parent `31f901959` estimated the number of equal prompts
in one pass using their entire length. For eight 65-token
requests the scheduler could stop collecting at seven.
Each request actually uses 64 prefix rows before the separate
sampling step. All eight prefixes fit in one 512-row pass.
At longer lengths, collecting the remaining clients before
decode starts lets the scheduler spread two prompt passes
across a burst. Late prompts otherwise compete with active
decode for much smaller chunks.

The initial screen widened collection for lengths 33–128.
At 16 clients and 56 tokens, the last client received text in
2230 ms instead of 3036 ms. The earliest client waited 2229 ms
instead of 1376 ms. At 40 tokens, one response differed and
independent float32 MLX-LM agreed with the parent. Keep the
existing collection policy below two complete prefix pages
and enable the wider window only for `--profile throughput`.
The balanced and latency profiles keep the old behavior.

For dense MLX4 on the measured Metal path, require at least
eight slots, a 512-row budget and an initial prompt of 65–128
tokens without a known prefix hit. Collect up to the smaller
of 16, the slot count and `floor(1024 / (prompt length - 1))`.
This estimates the number of peers. The scheduler still enforces
the configured token limit independently in each pass. Give the
first two clients up to 500 µs to find peers and extend to 3 ms
when a third arrives. Both deadlines start at first submission.

### Cold comparison protocol

Use the M2 Pro with 19 GPU cores and Go 1.27.5. Serve the
same Qwen3.5-9B-4bit directory in both GoAI builds and native
oMLX 0.8.9. GoAI uses `--profile throughput --no-mmproj
--calibrate off --spec-type none -np 8`. oMLX uses its VLM
engine with `--max-concurrent-requests 8 --no-cache`. Verify
token IDs with oMLX before timing. Require an explicit zero
cached-token count, the requested prompt length and eight
generated tokens in each streamed completion. Use greedy
decoding, repetition penalty one and ignore EOS.

Take the first eight [place names](#natural-prompts-through-33-tokens)
and extend the [airport question](#eight-client-natural-prompts)
after “year” with “and how often do the trains go to the
central station by the town square each day and which stations
are the best to travel to the city by train in the morning and
when can visitors get tickets for the train and what is the best
place to stay for a week if you have never been there before in
your life”. Warm with the first 128 tokens of the Paris question.
Synchronize clients at a barrier. Sweep 64, 65, 66, 72, 80, 96,
112 and 128 tokens twice per process. Run parent, revision,
oMLX, oMLX, revision, parent. Measure from earliest submission
to the first and last clients' first nonempty text and to the
last text event of the entire burst.

### Burst latency and correctness

Exclude the unchanged 64-token control. Each value is the
median of 28 bursts per server in milliseconds. Use the same
weights with MLX-LM in float32 for independent greedy decoding,
one request at a time with a fresh prompt cache. Compare the
hash of the full decoded text, including leading whitespace.

| Server | First client | Everyone has text | All finished | Exact reference texts |
| --- | ---: | ---: | ---: | ---: |
| GoAI parent | 1326.14 | 1940.38 | 2188.59 | 221/224 |
| GoAI throughput | 1609.54 | 1611.24 | 1935.66 | 221/224 |
| oMLX | 465.03 | 3819.67 | 4136.56 | 0/224 |

oMLX delivered the earliest text fastest. GoAI throughput
reduced the wait for the last client by 17% versus the parent.
At 96 tokens the last client's median fell from 2445 to
1917 ms while the first client's median rose from 1327 to
1917 ms. The throughput policy favors the whole group.
The 64-token control varied from 1285 to 1418 ms for the
last client across builds. The first burst can split when
only one request arrives before the scheduler wakes.

Removing one leading space from the reference accounted
for 161 oMLX differences. Another 63 differed further. The
servers use different model engines and return different
text, so timings cover the complete serving configurations.
The parent differed from the reference twice at 80 tokens
and once at 112. The revision differed three times at 80.
Both returned both variants on the same 80-token prompt.

### Sixteen clients

Use the first 16 place names. Run revision, parent, parent,
revision with 16 slots and two sweeps of 40, 64 and 65 tokens
per process. The 65-token burst fills exactly two prefix
passes. Four trials per build yielded these medians in ms.

| Build | First client | Everyone has text | All finished |
| --- | ---: | ---: | ---: |
| Parent | 1225.19 | 3100.92 | 3461.82 |
| Throughput | 2561.73 | 2582.05 | 3089.00 |

One revised burst took 3287 ms until everyone had text.
The window cannot guarantee simultaneous arrival. All 64
responses at 65 tokens matched the reference on each build.
At the unchanged 40- and 64-token controls, last-client
medians moved from 2092 to 2201 and 3103 to 3188 ms.
Both builds differed from the reference once at 40 tokens
on the same prompt and agreed on every 64-token response.

```sh
go test -race ./nlp/gpu -run '^TestDenseThroughputWindow$' -count=10
GOAI_TEST_MLX_QWEN35_9B="$MLX" go test ./nlp/gpu -run '^TestDenseMLXThroughputPeers$' -count=1 -v
```

## Prioritizing the first response

The [cold comparison](#burst-latency-and-correctness) found
that oMLX started one stream early while a GoAI prefill pass
often kept everyone waiting for the first group. Use
`--profile first-response` for a caller who wants the first
available reply from a burst of independent short requests.
This profile uses balanced admission limits. The existing
balanced, latency and throughput profiles keep their behavior.

On dense Qwen3.5-9B MLX4 with at least four slots and a
512-row budget, start one fresh 65–128 token prompt requesting
up to eight outputs. Reserve the other streams on the next
admission. If their cold prefixes fit in two passes and the
mixed steps cannot cover them before the short reply ends,
finish that reply and then prefill the group. Each pass still
observes its row budget. An already queued follower cannot
become another leader when a one-token reply finishes.

### Compare the alternatives

Screen the same eight natural prompts at each length in the
[cold comparison protocol](#cold-comparison-protocol). Keep
eight explicit slots, eight greedy outputs and zero cached
tokens. During development the prototype used the latency
profile with explicit parallelism. Exclude the unchanged
64-token control. Serving one request first took 254 ms
to the first text over 14 bursts. Mixing prompt work with
its remaining decode steps took 333 ms, and serving two
requests first took 480 ms, each over seven bursts.

Sorting all eight first-text timestamps exposed the cost.
In the next screen, 28 bursts per build, the earliest client
improved from 1325 to 254 ms. The median across the 224
individual requests rose from 1330 to 1792 ms. This result
motivated a separate opt-in profile.

### First-response profile on M2 Pro

Compare balanced on `08b18b627` with `--profile first-response`
on the revision. Use the same Qwen3.5-9B-4bit weights and
[protocol](#cold-comparison-protocol) as above, including the
128-token warmup, token IDs, zero-hit assertion, two sweeps
per launch and eight output tokens. Run parent, revision,
revision, parent with eight slots. Sort each burst by elapsed
time to first nonempty text from earliest submission. Compute
each rank's median over the 28 eligible bursts per build.
Compute the individual median over all 224 requests.

| Median ms | Balanced | First-response |
| --- | ---: | ---: |
| First client | 1325.56 | 252.23 |
| Second client | 1325.63 | 1860.30 |
| All clients have text | 1928.99 | 1860.74 |
| Last text event | 2182.80 | 2179.72 |
| Individual client | 1338.88 | 1785.47 |

The previous oMLX 0.8.9 run under the same protocol measured
465.03 ms for the earliest client and 3819.67 ms for everyone
to have text. These are archived measurements from the
[earlier comparison](#burst-latency-and-correctness). Its
VLM engine and output differences limit the comparison.

Both GoAI builds reproduced 223 of 224 independent float32
MLX-LM texts. Each differed once on the same 80-token prompt.
All 32 responses per build at the unchanged 64-token control
matched the reference. The last client there received text at
a median of 1423 ms on the parent and 1417 ms on the revision.

### Other group sizes

Run revision then parent at four slots with 65, 80, 96 and
128 tokens. At 16 slots run parent then revision with 64 and
65 tokens. Sweep twice per launch. The table excludes the
64-token control. Each timing shows parent → revision in ms.

| Clients | Bursts per build | First client | All clients have text | Last text event |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 8 | 907 → 311 | 942 → 1176 | 1245 → 1472 |
| 16 | 2 | 835 → 208 | 3171 → 2778 | 3500 → 3253 |

At four clients both builds agreed with 30 of 32 reference
texts. At 16 clients both agreed with all 32 eligible texts.
The small samples check the direction of the tradeoff. Keep
balanced when most callers need a prompt response.

```sh
go test -race ./cmd/gollama ./nlp/gpu -run '^TestPrefillProfiles$|^TestColdBurstAdmission$|^TestDenseBurstFinishShortReplies$' -count=10
```

## Completing short replies between passes

The [first-response profile](#prioritizing-the-first-response)
starts one cold prompt ahead of the others. When the remaining
prefixes need two passes, dividing the first pass evenly can
leave every prompt unfinished. The second client then waits
almost as long as the last one.

### Screen the output length

Use the [cold comparison protocol](#cold-comparison-protocol)
with eight clients, the first-response profile and the same
Qwen3.5-9B-4bit weights on M2 Pro. Run one sweep of 65, 66,
72, 80, 96, 112 and 128 tokens per variant after a 64-token
control. At eight output tokens, filling the first tile in
order moved the median second response from 1871 to 1813 ms.
Completing four entire prefixes and then the other three
brought it down to 1371 ms. The last response moved from
1872 to 2258 ms.

Repeat the split with four and two outputs. The extra wait
for the last client fell to 233 and 109 ms respectively.
Keep the split for one or two outputs only. A 237-row second
pass at 80 input tokens also produced a different continuation
from the float32 reference. Require at least half a tile per
pass. The same prompt can still differ on the ordinary path.

### Selection and checks

After a leader finishes, require 7–15 untouched independent
prefixes of 64–127 rows before sampling. Keep the existing
order, placing the extra request in the first half for an odd
count. Each half must use 256–512 rows and the total must
exceed 512. Respect output backpressure, prefix dependencies,
checkpoint boundaries and the per-pass budget. Once the first
group can sample, finish its short replies before processing
the rest if small mixed steps would fragment the second pass.

```sh
go test -race ./nlp/gpu -run '^TestFirstResponseColdGroups$|^TestColdBurstAdmission$|^TestDenseBurstFinishShortReplies$' -count=10
```

### Client timing by rank

Compare `12209a17d` with the revision on the first-response
profile. Follow the [cold comparison](#cold-comparison-protocol)
with the same token IDs, warmup and zero-cache assertions.
For two outputs and eight slots, sweep lengths 72, 80, 96,
112 and 128 twice per launch in parent, revision, revision,
parent order. The first two lengths are controls. For 16
slots use 65 tokens twice per launch in revision, parent,
parent, revision order. For one output use eight slots and
96, 112 and 128 tokens twice per launch, parent then revision.
Accept a single text event for one output. Verify the count
and compare its text to the first token of the independent
float32 MLX-LM reference. For other lengths decode the
corresponding number of reference tokens together.

The individual median pools all eligible clients. For the
other columns, sort the clients in each burst by time to
first text from earliest submission and take the median
of each rank across bursts. Times are ms, parent → revision.

| Clients | Outputs | Bursts per build | First | Second | Individual median | Last |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 2 | 12 | 330 → 331 | 2330 → 1486 | 2330 → 1677 | 2330 → 2413 |
| 16 | 2 | 4 | 208 → 216 | 2615 → 1530 | 2617 → 1534 | 2618 → 2699 |
| 8 | 1 | 6 | 330 → 331 | 2300 → 1458 | 2299 → 1647 | 2301 → 2342 |

For two outputs, mean individual wait fell from 2080 to
1690 ms with eight clients and from 2407 to 1957 ms with
16. The median time until everyone finished rose from 2376
to 2455 ms and from 2686 to 2746 ms respectively. The
first-response profile trades a later final reply for earlier
responses to the middle of the group.

Both builds reproduced all 208 eligible reference texts.
At the unchanged 72- and 80-token controls both reproduced
63 of 64, differing once on the same 80-token input. Both
also reproduced all 24 eight-output controls at 96, 112 and
128 tokens, one sweep per build in revision then parent order.

## First response on mapped Q4_K models

A dense Qwen3.5 GGUF can use the same scheduling policy as
the [MLX4 first-response profile](#prioritizing-the-first-response)
when its mapped gate and scoring kernels support the measured
shapes. On M2 Pro, require the 64-row mapped Q4_K tile and
64-row scoring limit. Use 65–96 tokens for widths 2048 and
4096. Check the first prompt at admission
and each remaining prefix before grouping. Other profiles
keep their existing scheduling rules.

### Check the replay separately

Use 16 streams with 65 tokens, then seven and eight streams
at lengths 65, 80 and 96.
Compare the complete first-token distribution of each grouped
prompt with independent prefill. Restore each saved prompt and
compare again. When a group of seven crosses 512 rows, give
the first prefix 74 rows and the other six 73 rows before
the next pass. Equal 73-row chunks would leave one unused row.

An initial 2B screen also included 112 and 128. For the fifth
of eight 112-token prompts, IDs 17400 through 17511 inclusive,
the grouped result and independent Metal prefill chose 7642.
The replay chose 13. Independent Metal favored 7642 by
0.000097 logits. The replay favored 13 by 0.000068 and
token-by-token CPU decoding favored 13 by 0.000848. Total
variation between replay and independent Metal was 0.000257.
Keep the shorter 2B limit despite CPU agreement. This limits
the new scheduling policy. It does not resolve the underlying
sensitivity to rounding.

```sh
GOAI_TEST_Q4_K_QWEN35="$MODEL" go test ./nlp/gpu -run '^TestDenseQ4KBurstProfiles$' -count=1 -v
go test -race ./nlp/gpu -run '^TestMappedBurstProfiles$|^TestFirstResponseColdGroups$' -count=10
```

The initial 9B screen passed all 182 synthetic distribution
comparisons through 128 tokens. The natural prompts exposed
another difference at 112 tokens. On the sixth client both
parent runs, CPU decoding and both llama.cpp runs agreed.
Both candidate
runs returned a different continuation. The same three-page
limit applies to both GGUF sizes. This is a limit on the
first prompt used to choose the policy. Ordinary batching
can still produce a different greedy decision near a tie.

### Cold GGUF comparison

Use the [cold comparison protocol](#cold-comparison-protocol)
with the first eight clients, the same prompt IDs and eight
greedy outputs. Load the local Qwen3.5 Q4_K_M GGUF at each
size. Warm with 128 tokens, then visit 64, 65, 80, 96, 112
and 128 once per process. Check eight output tokens, the
input length and an explicit zero cached count in every
response. Use eight slots, 32768 unified KV tokens and no
projector, prompt cache or speculation. GoAI uses a 4096
per-slot cap, calibration off and `--profile first-response`.
Use the same GGUF and IDs with llama.cpp build 10566
(`bb4caa754`), GPU offload and flash attention enabled.

An IQ4_XS screen at 9B showed little first-response benefit.
A separate experiment widened the throughput window. On 2B
the apparent gain across 65–128 tokens disappeared after
excluding inputs above 96. The 9B throughput experiment
reduced time until everyone received text but delayed the
first response. Keep both changes out of this policy.

### Results within the three-page limit

Compare `2325501f8` with the revision in parent, revision,
revision, parent order. Use the two llama.cpp runs from the
preceding comparison on the same host. Include lengths 65,
80 and 96 for six bursts per build and model. Measure from
earliest submission to the first nonempty text on each stream
and the last text event across the burst. The individual
median pools all 48 clients. Other columns are medians across
bursts. All times are milliseconds.

| Model | Server | First client | Individual median | Everyone has text | All finished |
| --- | --- | ---: | ---: | ---: | ---: |
| 2B | Parent | 360 | 361 | 540 | 636 |
| 2B | Revision | 66 | 492 | 493 | 594 |
| 2B | llama.cpp | 566 | 567 | 568 | 937 |
| 9B | Parent | 1423 | 1426 | 1929 | 2262 |
| 9B | Revision | 256 | 2073 | 2079 | 2412 |
| 9B | llama.cpp | 2380 | 2381 | 2383 | 3654 |

Use this policy when one early reply matters. It increased
the individual median on both models and delayed completion
on 9B. Do not extrapolate these short bursts to sustained load.

For each eligible prompt, decode eight tokens independently
with GoAI's pure Go CPU backend on the same GGUF. Compare
the full decoded text including leading whitespace. Both
GoAI builds matched all 96 texts. llama.cpp matched 38 of
48 on 2B and 48 of 48 on 9B. Timing therefore includes some
different continuations. A two-output check on 96-token
prompts also matched all 16 CPU references per GoAI build.
At 112 tokens, outside the new policy, each 9B build produced
both variants of the sixth client's answer across two runs.

Across 122 distribution checks per model, every grouped and
replayed top token agreed with independent Metal prefill.
The maximum total variation was 0.004026 for 2B and 0.000661
for 9B.

## Short prompts beside long inputs

A short prompt that shares a full 512-row pass with a long
one must wait for all the rows in that pass. Separate the
time to reach the sampling row from the time to score it.
When automatic calibration picked 256 mixed rows on 2B,
the first short-only pass still left the short clients
waiting for another large projection.

### Choose the amount of work before sampling

On M2 Pro with Qwen3.5-2B Q4_K_M, submit three 16-token
prompts with one 512-token prompt. In the initial screen
the short clients waited a median 225 ms for text. Limiting
the long prompt to 64 rows took 137 ms. Running just the
short prefixes first took 62 ms. Finishing the short replies
before touching the long prompt took 38 ms, but prevented
progress on that prompt during decode.

Keep one short-only pass and allow the long request to start
during scoring. Cap the prompt allowance for this mixed step at 32 rows
before the decoder adjusts for active streams. The next step
uses the configured allowance again. Test progress after
cancellation and output backpressure. A long prompt that
already participated in a shared step cannot yield again.

The policy needs continuous batching, a 512-row budget and
two to eight independent cold requests. Short inputs span
2–65 tokens for mapped Q4_K or 33–65 for MLX4. Require up
to eight outputs on short requests and long inputs
of at least 384 tokens. The short prefixes together must fit
in half a tile. Leave partial prompts and planned prefix
dependencies on the usual path. The measured gate covers
dense MLX4 9B and mapped Q4_K 2B and 9B on M2 Pro.

A long request arriving just before the others can start
without any peers. After a busy period with a short prompt,
allow up to 500 µs from submission to collect up to four
requests when the first input has 384–1024 tokens and asks
for up to eight outputs. Skip the wait on a known cache hit
or a lone arrival after a quiet second. Waiting after every
long burst also delayed some homogeneous groups in a screen,
so remember whether a short request was present.

### Mixed burst protocol

Use the first four [natural prompts](#cold-comparison-protocol)
at 128 tokens each. Warm with the first one. Number bursts
and clients from zero. Cycle each client's IDs to its assigned
length and replace the first ID with `8000 + 16*burst + client`.
The first clients take the long inputs. At a barrier submit
the following groups twice per launch in order. Require zero
cached tokens and eight greedy outputs for each HTTP stream.

| Short tokens | Long tokens | Long clients | Short clients |
| ---: | ---: | ---: | ---: |
| 16 | 512 | 1 | 3 |
| 32 | 512 | 2 | 2 |
| 33 | 384 | 1 | 3 |
| 48 | 512 | 3 | 1 |
| 64 | 768 | 1 | 3 |

Measure from earliest submission to first nonempty text
and final text for each client. Use the maximum final time
per burst for group completion. Separate the short and long
clients before computing medians. Compare against `fb556f95d`
in parent, revision, revision, parent order. Use the default
balanced profile. Fix four slots, 16384 unified tokens and
4096 per slot. Disable calibration, speculation, projector
and prompt caching for this comparison.

```sh
go test -race ./nlp/gpu -run '^TestShortBeforeLong$|^TestLongBurstWindow$' -count=10
```

### Balanced results on GGUF

Report median milliseconds for cold Qwen3.5 Q4_K_M requests.
Each GoAI build covers 20 bursts with 48 short and 32 long
requests per model. Compare with llama.cpp build 10566
(`bb4caa754`) from a separate launch per model, ten bursts,
identical IDs, four slots, 16384 unified tokens, GPU offload
and flash attention. Every llama.cpp text matched its paired
GoAI parent text. All 160 paired GoAI texts matched.

| Model | Server | Short first | Short finish | Long first | Long finish | All finished |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2B | Parent | 250 | 448 | 798 | 891 | 834 |
| 2B | Revision | 92 | 291 | 800 | 896 | 784 |
| 2B | llama.cpp | 671 | 901 | 894 | 1110 | 1044 |
| 9B | Parent | 987 | 1648 | 3105 | 3333 | 3109 |
| 9B | Revision | 364 | 1089 | 3236 | 3562 | 3095 |
| 9B | llama.cpp | 2767 | 3482 | 3809 | 4479 | 4203 |

The long-request median weights a three-long-client burst
three times as heavily as a single-long-client burst. The
group completion median weights every burst equally. At 9B
the median long request finished 229 ms later even though
group completion changed little.

Repeat the four-client 2B test with automatic calibration,
speculation and prompt caching enabled, no explicit parallel
or context settings, and fresh calibration directories.
Launch revision, parent, parent, revision. Each selected 16
slots, 753664 shared tokens, 512 prefill rows and 256 mixed
rows. All 80 original response texts matched across builds
and cached counts were zero. First text on short requests
fell from 401 to 85 ms. Their completion median rose from
640 to 661 ms. Long first text rose from 767 to 826 ms
and median group completion from 797 to 804 ms. This policy
targets short-request latency in mixed batches.

A separate 2B control used equal lengths of 384, 512 and
768 plus one 512 alongside three 80s and one 256 alongside
three 16s. Visit twice per build, revision first. All 40
paired texts agreed. Group completion varied from 1221 to
1130 ms. Arrival order can change the grouping even when
the new pass is ineligible.

### MLX4 boundary and held-out concurrency

On Qwen3.5-9B-4bit, one 32-token input changed greedy text
when the initial group varied with arrival order. In the
first screen the parent and one revision launch agreed with
independent float32 MLX-LM. The other revision launch differed.
Keep the ordinary prefill path for MLX4 groups containing a
short input of at most 32 tokens.

Repeat the four-client protocol on the final revision in
revision, parent, parent, revision order. For the 33-, 48-
and 64-token groups, median short first text fell from 899
to 375 ms and short completion from 1678 to 1153 ms. Long
first text rose from 4110 to 4221 ms and long completion
from 4511 to 4525 ms. All 80 paired responses matched across
builds. Each build reproduced all 48 eligible float32 texts
and 30 of the 32 controls. The 32-token prompt that motivated
the guard agreed with the reference in both builds.

For a separate eight-client 2B Q4_K_M check, use short length,
long length and long-client count of (8, 448, 1), (24, 512, 2),
(40, 448, 3) and (63, 512, 4). Run two sweeps in one process
per build, parent first, with 32768 unified tokens. All 64
paired responses matched. Median short first text fell from
363 to 164 ms. Long completion rose from 1186 to 1214 ms.
Group completion fell from 1157 to 1129 ms.

The scheduling decision depends on which prompts reach the
queue together. It cannot interrupt a pass already submitted
to Metal. These results cover mixed cold bursts and do not
predict a speedup for a lone request.

## Qwen3.5 CPU projections

This comparison covers the ordinary ARM64 CPU backend. CPUQ8K,
Metal and custom backends keep their previous dispatch. In the
Go benchmark binary register CPU and the reference backend only.
The optional CPUQ8K backend can otherwise change the default
projection selection.

### Preserve single-token arithmetic

On Qwen3.5 2B Q4_K_M a single run at 32 prompt tokens took
1307 ms on the parent. Allowing unrestricted matrix batching
took 147 ms but failed both dense and routed multi-token
verification. Running separate token projections concurrently
took 673 ms. A Go SIMD trial with four input rows and the
original reduction order took 577 ms. These individual readings
guided the kernel selection. Use the repeated measurements
below for the end-to-end comparison.

The first ARM64 kernel decoded one Q4_K, Q5_K or Q6_K weight
row into worker scratch and shared it across the prompt.
It kept four independent FP32 accumulation chains for each of
four input rows. In Q6_K blocks, visit the even
16-feature bands before the odd bands in each half. Reduce each
256-feature subtotal in FP32 before adding to the ordered FP64
row sum. Repeat the last valid row to fill a partial tile and
store only valid results. In the initial screen two inputs took
79 ms versus 67 ms on the parent, so that revision used the batch path
from four rows through the existing 32-row limit. See the
[new tile](#two-by-two-arm64-tile) for the updated threshold.

The dense Q4_K gate and up matrices use the same dot order as
the paired single-row implementation. Use the CPU activation
kernel only for widths divisible by eight. Fall back to the
original row path for unsupported layouts, nonfinite projection
results, recording and backend overrides.

### CPU timing protocol

Compare with `471972028` using Go 1.27.5 on M2 Pro, cgo and SIMD
enabled and 12 logical CPUs. Use the same Qwen3.5 2B Q4_K_M
file for llama.cpp build 10566 with eight CPU threads and GPU
offload disabled. Repeat the [monitored comparison](nvidia-models.md#short-cpu-comparison)
twice with identical input IDs, warming each process with three
tokens. Report median milliseconds to one greedy token over
four processes. GoAI creates fresh state inside generation.
llama.cpp clears its context before timing.

| Input | Parent | Revision | llama.cpp | Parent / revision |
| --- | --- | --- | --- | --- |
| 2 | 68.5 | 67.5 | 26 | 1.01× |
| 3 | 96.5 | 96.5 | 34 | 1.00× |
| 4 | 125.5 | 82 | 34 | 1.53× |
| 8 | 241 | 122 | 53.5 | 1.98× |
| 16 | 467.5 | 206.5 | 99 | 2.26× |
| 31 | 863.5 | 383 | 176 | 2.25× |
| 32 | 880.5 | 385 | 171 | 2.29× |
| 33 | 915.5 | 413.5 | 189 | 2.21× |
| 64 | 1750.5 | 759.5 | 345 | 2.30× |
| 128 | 3567.5 | 1526.5 | 684 | 2.34× |

Both GoAI revisions and llama.cpp selected the same token at each length. llama.cpp
still led at every tested length. The 2- and 3-token controls
kept the original GoAI path.

### Additional CPU controls

Repeat with four lengths in parent, revision, revision, parent
order. Use the 2B file with cgo and SIMD disabled and the 9B
Q4_K_M file with cgo and SIMD enabled. Both processes per build
agreed on all greedy IDs. Mean milliseconds follow.

| Input | 2B parent | 2B revised | 9B parent | 9B revised |
| --- | --- | --- | --- | --- |
| 4 | 128.5 | 89 | 455.5 | 342.5 |
| 8 | 248.5 | 135.5 | 888 | 542.5 |
| 32 | 930.5 | 451 | 3490 | 1834 |
| 64 | 1854 | 885.5 | 6975 | 3734.5 |

For 2048 outputs and 2048 features, compare one batch with 32
individual calls to `QMatMul` in the same SIMD binary. Median
microseconds across three 250 ms measurements went from 3411
to 1319 for Q4_K, 4275 to 1299 for Q5_K and 3195 to 1279 for
Q6_K. These measurements include allocating the result tensors.
The batched path uses one decoded weight row per worker and
materializes the gate and up activations for a dense feed-forward
block. Median process peak footprint across the four 2B SIMD
runs was about 129 MB versus 130 MB on the parent.

### Verify exact results

Use token IDs `5 + (193*i) % 1900` for zero-based positions.
Run 2, 3, 4, 5, 8, 15, 16, 17, 31, 32, 33 and 65 inputs with
four greedy outputs each. On the 2B and 9B Q4_K_M checkpoints,
all 96 full-vocabulary score vectors matched the parent bit
for bit. Separately compare the key, value, convolution and
recurrent state and all score bits after batches of 3, 4, 7,
32 and 1 input rows against serial steps on each checkpoint.

```sh
export GOAI_BENCH_QWEN35_GGUF=/path/to/Qwen3.5-2B-Q4_K_M.gguf
GOEXPERIMENT=simd go test ./nlp -run '^TestQwen35CPU(FFN|Checkpoint)Rows$' -count=1 -v
GOEXPERIMENT=simd go test ./format/gguf -run 'QMatMulDecodeRows' -bench BenchmarkQMatMulDecodeRows -benchtime=250ms -count=3
```

## Two-by-two ARM64 tile

A CPU profile of 8, 32 and 128 inputs on Qwen3.5 2B Q4_K_M
attributed 34% of samples to the four-input dot product.
Unrolling the feature loop and replacing the first multiply-add
with a multiply gave inconsistent results. Changing the tile
shape reduced loads without changing the order of arithmetic.

For each band of 16 features the original four-by-one tile
loaded four activation vectors for each of four inputs plus
four weight vectors. The two-by-two tile loads eight activation
and eight weight vectors for the same four output cells.
Each input serves two output columns. Worker scratch now holds
two decoded weight rows, or 48 KiB at 6144 features. Align the
worker split to two columns. Repeat a valid pointer on either
odd edge and write only the requested cells. Qwen can use the
kernel from two inputs onward.

Repeat the [CPU timing protocol](#cpu-timing-protocol) on
`23b010f6f` and the revision with the same Qwen3.5 2B Q4_K_M
file. Use Go 1.27.5 with cgo and SIMD, 12 logical CPUs on
M2 Pro and eight threads for llama.cpp. Repeat any process
with detected concurrent test or compiler work. Each timing
is the median of four processes in milliseconds.

| Inputs | Parent | Revision | llama.cpp | Speedup over parent |
| --- | --- | --- | --- | --- |
| 2 | 71 | 61 | 28.5 | 1.16× |
| 3 | 103 | 76.5 | 39 | 1.35× |
| 4 | 90 | 74 | 38.5 | 1.22× |
| 8 | 138 | 104 | 60.5 | 1.33× |
| 16 | 232 | 167.5 | 104.5 | 1.39× |
| 31 | 437.5 | 284.5 | 198 | 1.54× |
| 32 | 444 | 287.5 | 193.5 | 1.54× |
| 33 | 488.5 | 318 | 207 | 1.54× |
| 64 | 820.5 | 570 | 388.5 | 1.44× |
| 128 | 1739 | 1143.5 | 753.5 | 1.52× |

The three implementations selected the same token at each length.
llama.cpp had the lowest median throughout. Median peak process
footprint was 129 MB on the parent and 130 MB on the revision.

Repeat the [additional controls](#additional-cpu-controls) in
parent, revision, revision, parent order. Use the 2B file without
cgo or experimental SIMD and enable both for 9B. Both revisions
produced the same greedy tokens. Mean milliseconds follow.

| Input | 2B parent | 2B revision | 9B parent | 9B revision |
| --- | --- | --- | --- | --- |
| 4 | 83 | 79 | 378.5 | 344.5 |
| 8 | 129 | 114 | 625.5 | 505 |
| 32 | 416.5 | 321.5 | 1949.5 | 1523.5 |
| 64 | 830 | 675.5 | 3755 | 2804.5 |

The 9B controls varied more. For example, four inputs took
426 and 331 ms on the parent and 393 and 296 ms on the revision.

Repeat the [exact checks](#verify-exact-results), including a
two-row batch before the 3, 4, 7, 32 and 1 row batches. All
96 score vectors matched the parent bit for bit. Both model
sizes matched serial execution on scores, keys, values,
convolution history and DeltaNet state. The projection tests
also exercise one, two and three output columns with three
inputs to catch incorrect handling of either tile edge.

## CPUQ8K SIMD batching

A chunk-size trial on ordinary CPU used the 2B Q4_K_M file and
256 input tokens. With limits of 32, 64, 128 and 256 rows the
first sweep took 2250, 2295, 2007 and 1984 ms. Peak process
footprint increased from 136 to 188 MB. The final 32-row control
took 2284 ms. Keep the existing limit while testing an independent
CPUQ8K bottleneck.

In macOS ARM64 builds with cgo and SIMD, the grouped CPUQ8K
backend could compute both gate and up matrices together.
The strict batch workspace then looked for an activation method
present only in the non-SIMD build. The caller discarded those
projections and retried the whole feed-forward block one token
at a time.

Count the attempts at the entry to `qwen35ProjectRows` and record
whether the batch returned successfully. Use one process with a
three-token warmup, then 32 and 128 inputs. On Qwen3.5 2B the
parent retried 115 batches of shape 32 × 2048 to 2048. That is
23 feed-forward blocks across five prompt chunks. The last layer
already projects just the sampling row.

The SIMD path can use the same in-place SiLU and multiply
operation as decode. Require whole four-lane vectors per row,
independent private buffers and finite results. A failed
activation still triggers the existing fallback. The non-SIMD
path keeps its own fused activation and quantization kernel.

After the change, zero of those 115 batches retried. The counter
was removed before measuring latency. Use Go 1.27.5 on M2 Pro
with cgo and `GOEXPERIMENT=simd`. Register CPUQ8K and verify
that the Qwen3.5 projection context selects it. Compare against
`b91fb3a58` with 12 logical CPUs and llama.cpp build 10566 with
eight CPU threads. Follow the [CPU timing protocol](#cpu-timing-protocol)
with the 2B Q4_K_M file. Repeat the six-process sequence twice.
The table reports median milliseconds for one greedy output
over four monitored processes per implementation.

| Input | Parent | Revision | llama.cpp | Speedup over parent |
| --- | --- | --- | --- | --- |
| 2 | 27.5 | 28 | 27 | 0.98× |
| 3 | 38.5 | 37.5 | 34 | 1.03× |
| 4 | 45 | 38 | 34 | 1.18× |
| 8 | 70 | 57 | 53.5 | 1.23× |
| 16 | 123.5 | 97 | 98 | 1.27× |
| 31 | 227 | 182 | 174.5 | 1.25× |
| 32 | 237.5 | 179 | 169 | 1.33× |
| 33 | 289 | 188 | 184.5 | 1.54× |
| 64 | 477.5 | 324.5 | 349.5 | 1.47× |
| 128 | 957.5 | 640 | 676 | 1.50× |

All three implementations selected the same token at every length.
The two-token control took 0.5 ms longer than the parent. GoAI
had a lower median than llama.cpp at 64 and 128 inputs. Treat the
1 ms difference at 16 inputs as inconclusive. The median peak
process footprint across the 2B runs rose from 1.89 to 2.02 GB.

For the 9B Q4_K_M file, run parent, revision, revision and parent.
At 4, 8, 32 and 64 inputs the mean times in milliseconds changed
from 192, 324.5, 1277 and 2634 to 85, 157, 530 and 1054. At 64
inputs both revised runs took 1054 ms and the parent took 2493
and 2775 ms.

In a separate 9B comparison, run revision, llama.cpp twice
and revision using the same four input lengths. Use eight CPU
threads for llama.cpp. Mean milliseconds follow.

| Input | GoAI | llama.cpp |
| --- | --- | --- |
| 4 | 87.5 | 124.5 |
| 8 | 167 | 218.5 |
| 32 | 529.5 | 780.5 |
| 64 | 1059.5 | 1548 |

All selected tokens matched. Additional single runs with six,
ten and twelve llama.cpp threads took 2025, 1770 and 1617 ms
at 64 inputs. GoAI led these CPU trials on this file. These
measurements do not cover GPU offload or sustained generation.

Repeat the [score comparison](#verify-exact-results) with the
CPUQ8K backend registered and selected. All 96 complete score
vectors matched the parent bit for bit across both checkpoints.

```sh
GOEXPERIMENT=simd go test ./backend/cpuq8k ./nlp -run 'StrictSIMD|Qwen35' -count=1
```

### IQ4_XS strict prompt batches

The Qwen3.5 9B IQ4_XS CPU profile showed the same nonlinear
weight lookup in every prompt row. The output head selects
CPUQ8K, but the IQ4_XS gate and up matrices have no resident
K-quant handles. The strict group therefore retried one row at a
time. Increasing the prompt chunk size alone cannot fix this.

Read four prompt rows per weight lookup. Widen input values once
per projection and keep the original four pairs of double sums,
the order of their horizontal reduction and the separate addition
of each 256-weight block. The last tile pads only the input.
Reuse scratch up to 4 MiB per buffer. The initial prototype with
fresh scratch reached 2.67 GB peak footprint in this screen.

Use the [CPU timing protocol](#cpu-timing-protocol) on M2 Pro
with Go 1.27.5, cgo, SIMD and the same Qwen3.5-9B-IQ4_XS.gguf
for all three programs. Register CPUQ8K. Run revision, llama.cpp,
parent, parent, llama.cpp and revision. The parent is
`d85ddda4f`. Each process warms with three input tokens and
then runs the lengths below in order. Report the mean of two
processes in milliseconds to one greedy token. This is a short
screen on a shared machine.

| Input | Parent | Revision | llama.cpp | Parent / revision |
| --- | --- | --- | --- | --- |
| 3 | 571 | 586 | 121.5 | 0.97× |
| 4 | 817.5 | 454 | 144 | 1.80× |
| 5 | 986 | 781.5 | 174.5 | 1.26× |
| 8 | 1587 | 838 | 264.5 | 1.89× |
| 16 | 3405.5 | 1598.5 | 495.5 | 2.13× |
| 32 | 6299 | 2999.5 | 2390.5 | 2.10× |

All greedy choices agreed. The three-row control stays on the
existing path. Five rows need two four-row tiles. Peak process
footprint averaged 2.31 GB for the parent and 2.21 GB for the
revision. llama.cpp led every length. Its jump from 16 to 32
inputs needs a separate sweep before extrapolating to longer
contexts.

For the [score comparison](#verify-exact-results) use prompts of
3, 4, 5, 8, 15, 16, 32, 33 and 37 tokens. All 36 full vectors
matched the parent bit for bit including three subsequent decode
steps per prompt. In a local overlay of
`TestQwen35CPUCheckpointRows`, register CPUQ8K and select it
instead of CPU. The key, value, convolution and recurrent state
also matched serial calls bitwise for consecutive batches of
2, 3, 4, 7, 32 and 1 input rows.

Check the packed kernel separately with offset
views, every tail size, signed scales, exceptional values and a
complete feed-forward layer.

```sh
GOEXPERIMENT=simd go test ./backend/cpuq8k -run '^TestIQ4XSStrict' -count=1
```

### IQ4_XS channel tiles

Check a sudden change in the comparison runtime before targeting it.
The installed llama.cpp CPU build loads a BLAS backend. The upstream
[ggml BLAS dispatcher](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-blas/ggml-blas.cpp)
checks a minimum batch of 32 for matrix multiplication. After calling
`ggml_backend_load_all`, use `ggml_backend_reg_by_name("BLAS")`
and `ggml_backend_unload` before model initialization in the control.
Check that a second lookup returns null. Keep eight CPU threads,
disable GPU offload and clear the context before each timing.

Use the same 9B IQ4_XS file and prompt IDs as in the
[previous screen](#iq4_xs-strict-prompt-batches). Sweep 16, 20, 24,
28, 30, 31, 32, 33, 36, 40, 48 and 64 inputs. Monitor for other
CPU benchmarks, builds and tests. Discard overlapping trials.
Mean milliseconds from two processes per configuration follow.

| Input | llama.cpp default CPU | llama.cpp without BLAS |
| --- | --- | --- |
| 16 | 501.5 | 472.5 |
| 31 | 884 | 847.5 |
| 32 | 2335.5 | 869.5 |
| 33 | 2506 | 899.5 |
| 64 | 2771.5 | 1725.5 |

The 32-token jump disappeared. Use the faster CPU configuration
when judging the remaining gap. Both produced identical greedy
choices across this sweep.

For GoAI, four widened input rows at width 12288 occupy 384 KiB.
Instead of streaming all four rows again for every channel, keep
one 8 KiB slice of 256 inputs per row in use for up to 32 channels.
Store the four double sums per channel locally. Preserve the order
of blocks within each output. Give faster cores additional channel
tiles as they finish. In an exploratory 32-token pair, dynamic
scheduling alone took 2391.5 ms, adding input reuse took 2128.5 ms
and the parent took 2981.5 ms.

Compare the final fixed tiles to `e363313b7` with Go 1.27.5, cgo,
SIMD, CPUQ8K and 12 logical CPUs on M2 Pro. Run revision, parent,
parent and revision at 4, 8, 16 and 32 tokens, with an experimental
variable-width scheduler between each adjacent revision and parent.
Repeat in reverse order without the experimental scheduler, adding
the other lengths in the table. Use the [CPU timing protocol](#cpu-timing-protocol)
and report medians across the resulting two or four processes.

| Input | Parent ms | Revision ms | Speedup |
| --- | --- | --- | --- |
| 3 | 646.5 | 658 | 0.98× |
| 4 | 436.5 | 318 | 1.37× |
| 5 | 719.5 | 542.5 | 1.33× |
| 8 | 832 | 568 | 1.46× |
| 15 | 1446.5 | 1115 | 1.30× |
| 16 | 1439.5 | 1136 | 1.27× |
| 31 | 2711 | 2189 | 1.24× |
| 32 | 2795.5 | 2181.5 | 1.28× |
| 33 | 3024 | 2484 | 1.22× |

Three inputs bypass this kernel. All greedy choices and all 36
full score vectors from the previous screen matched the parent.
At 32 inputs GoAI edged past the default llama.cpp CPU mean but
still took 2.51× as long as the BLAS-disabled control.

For the isolated projection benchmark use the same test file on
both revisions. Run parent, revision, revision, parent with two
samples per process. Median speedups on 32-row projections follow.

| Worker limit | 4096 inputs to 12288 | 12288 inputs to 4096 |
| --- | --- | --- |
| 1 | 0.97× | 1.23× |
| 4 | 0.98× | 1.98× |
| 8 | 0.98× | 1.38× |
| 12 | 1.29× | 1.61× |

The smaller input already fits more readily in cache. It slowed
slightly below twelve workers. The wider input benefited at every
tested limit.

```sh
GOEXPERIMENT=simd go test ./backend/cpuq8k -run '^TestIQ4XS' -bench BenchmarkIQ4XSChannelTiles -benchtime=5x -count=2
```

### Optional Q8_K activations for IQ4_XS

The [ggml CPU type table](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/ggml-cpu.c)
pairs IQ4_XS weights with Q8_K activations. Default GoAI
retains floating-point inputs and double sums for this format.
To try the integer path on an ARM64 CPU with dot product support,
build a cgo program that registers CPUQ8K with the additional tag
`goai_iq4q8`. It applies to CPUQ8K IQ4_XS projections across
the binary, including single-token decoding. It can change
generated text. Omit the tag to keep the default arithmetic.

Each 256-element input block uses CPUQ8K signed peak quantization
with ties to even. Decode the two nonlinear nibble groups into
signed bytes. Apply NEON dot products and the signed six-bit
subscale to each group of 32. The absolute integer sum fits in
32 bits even at 256 × 127 × 128 × 32. Apply the two block scales
and accumulate in float32. Use the same order for one, two, four
and eight prompt rows. No expanded copy of the model is required.

#### Matched CPU timings

Use the [CPU timing protocol](#cpu-timing-protocol) on M2 Pro,
Go 1.27.5, SIMD, 12 logical CPUs and Qwen3.5-9B-IQ4_XS.gguf.
Compare with `e6d0724b9` and the [BLAS-disabled llama.cpp control](#iq4_xs-channel-tiles) on eight CPU threads. Use the
same input IDs and one greedy output. Run tagged, llama.cpp,
parent, parent, llama.cpp, tagged. Repeat tagged, llama.cpp,
llama.cpp, tagged after screening six, ten and twelve reference
threads. Exclude samples overlapping active builds or test
binaries. Median milliseconds follow, with two processes for
the parent and four each for the tagged build and llama.cpp.

| Input | Parent | Tagged | llama.cpp | Parent / tagged | llama.cpp / tagged |
| --- | --- | --- | --- | --- | --- |
| 1 | 222 | 65.5 | 52 | 3.39× | 0.79× |
| 2 | 427 | 72.5 | 82 | 5.89× | 1.13× |
| 3 | 653.5 | 108.5 | 109 | 6.02× | 1.00× |
| 4 | 360 | 105 | 133 | 3.43× | 1.27× |
| 5 | 641 | 135.5 | 164 | 4.73× | 1.21× |
| 8 | 688 | 170.5 | 237.5 | 4.04× | 1.39× |
| 16 | 1168 | 302 | 447.5 | 3.87× | 1.48× |
| 31 | 2169 | 583 | 850 | 3.72× | 1.46× |
| 32 | 2120.5 | 588.5 | 871 | 3.60× | 1.48× |
| 33 | 2624.5 | 603 | 903.5 | 4.35× | 1.50× |
| 64 | 4564.5 | 1105 | 1732 | 4.13× | 1.57× |

All timed runs selected the same token per input. The one-input
control favors llama.cpp. Treat three inputs as a tie. The
additional six, ten and twelve thread runs took 1158, 897 and
1675 ms at 32 inputs. These single runs only screen thread
choices. Twelve threads showed large outliers. The comparison
covers this CPU checkpoint and excludes GPU and sustained decode.

#### Separate arithmetic and quality checks

Compare native results bitwise with a scalar reference that
rounds each input block independently. Check every batch size
from 1 through 32 against single rows. In a local overlay of
`TestQwen35CPUCheckpointRows`, register and select CPUQ8K.
The tagged build matched serial logits, key, value, convolution
and recurrent state bitwise over successive 2, 3, 4, 7, 32 and
1 token inputs.

Across builds the 36 greedy choices from the [prior score screen](#iq4_xs-strict-prompt-batches) agreed, but scores changed.
Separately tokenize twelve short examples spanning prose, code,
SQL, numbers, German, Spanish and Japanese. Withhold the final
four tokens per example. At each step record the full vocabulary
scores and feed the known token to both builds. All 48 top choices
agreed. Mean KL divergence from default to tagged was 0.00144
nats. Mean negative log likelihood of the held-out tokens changed
from 1.228 to 1.220 nats. This small sample cannot establish
quality equivalence.

```sh
GOEXPERIMENT=simd go test -tags goai_iq4q8 -race -cpu=1,4 ./backend/cpuq8k
GOEXPERIMENT=simd go test -tags goai_iq4q8 ./backend/cpuq8k -bench BenchmarkIQ4XSChannelTiles -run '^TestIQ4XS'
```

## Uneven cold prompts on M2 Pro

One extra token at 512 rows disabled two different paths. The
mapped Q4_K and Q6_K projections stopped peeling the last partial
64-row tile. The mapped feed-forward layer required a multiple
of 32 rows to keep the intermediates in half precision. At 544
rows only the first restriction applied.

For eligible projections above 256 and through 1024 rows, let MPS process whole tiles
and send the remaining rows through the direct quantized kernel.
For the fused feed-forward layer, round only its private matrix
buffers up to 32 rows. Zero the extra input rows before each
product because SwiGLU changes the stride. Conversion, activation
and residual addition still use the real row count. The optional
CPU split still requires complete tiles.

### Cold prefill measurement

Use the same Qwen3.5 Q4_K_M GGUF files on M2 Pro with Go 1.27.5,
cgo and SIMD. Copy the benchmark to parent `e2e6265d5` for the
baseline. Set `GOAI_BENCH_QWEN35_GGUF` to each checkpoint. Run
baseline, candidate, candidate, baseline in fresh processes.

```sh
GOEXPERIMENT=simd go test ./nlp/gpu -run '^$' \
  -bench '^BenchmarkQwen35ColdPrefillTiles$' -benchtime=2x -count=1
GOEXPERIMENT=simd go test ./backend/metal \
  -run '^TestMapped(BatchProjectionCacheTail|GatedFFNAdd)$' -count=1
```

The timing harness warmed each length once, then averaged four
synchronized calls per version across two processes. Reuse the
decoder with prefix reuse disabled and start at position zero.
Time through the last vocabulary row download. Model loading
and tokenization are outside the timer.

For context, run [llama.cpp b13895](https://github.com/ggml-org/llama.cpp/releases/tag/b13895)
separately on the same weights. Use mean prompt time from three
repetitions with the default 512-row microbatch. The harnesses
use different input IDs and result handling. Compare these as
prompt processing measurements only.

```sh
llama-bench -m "$GOAI_BENCH_QWEN35_GGUF" -n 0 -r 3 -o json \
  -p 512,513,543,544,641,777,897,1023,1024
```

| Model | Rows | Baseline ms | Candidate ms | Speedup | llama.cpp ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2B | 512 | 329.59 | 329.7 | 1.0× | 357.46 |
| 2B | 513 | 442.65 | 353.65 | 1.252× | 364.25 |
| 2B | 543 | 446.18 | 357.88 | 1.247× | 391.32 |
| 2B | 544 | 369.38 | 357.61 | 1.033× | 392.69 |
| 2B | 641 | 527.2 | 420.21 | 1.255× | 474.33 |
| 2B | 777 | 603.4 | 488.34 | 1.236× | 560.93 |
| 2B | 897 | 688.52 | 558.66 | 1.232× | 647.5 |
| 2B | 1023 | 703.32 | 603.69 | 1.165× | 717.2 |
| 2B | 1024 | 605.03 | 605.1 | 1.0× | 715.45 |
| 9B | 512 | 1455.33 | 1459.26 | 0.997× | 1639.72 |
| 9B | 513 | 1826.61 | 1549.45 | 1.179× | 1669.83 |
| 9B | 543 | 1836.05 | 1554.84 | 1.181× | 1772.3 |
| 9B | 544 | 1581.25 | 1552.47 | 1.019× | 1776.2 |
| 9B | 641 | 2189.86 | 1852.99 | 1.182× | 2169.21 |
| 9B | 777 | 2555.35 | 2168.16 | 1.179× | 2574.65 |
| 9B | 897 | 2916.3 | 2493.6 | 1.17× | 2971.65 |
| 9B | 1023 | 3122.68 | 2721.04 | 1.148× | 3298.13 |
| 9B | 1024 | 2729.49 | 2726.92 | 1.001× | 3284.45 |

### Isolating the two changes

In separate single-process screens at 641 rows, the projection
change alone took 437 ms on 2B and 2186 ms on 9B. The feed-forward
change alone took 437 and 1891 ms. The combined version took 420
and 1853 ms in the balanced runs. The two savings overlap because
the fused feed-forward path replaces three standalone projections.

Reject a feed-forward-only build if the 544-row logits differ from
the parent. The first temporary Go overlay produced the combined
result even on this control. Recompile the native source directly,
check the clang invocation with `go test -x` and confirm byte-for-byte
agreement on both models before using the isolation timings.

### Numerical controls

Compare each final vocabulary vector with the parent build on the
same token IDs. All 18 top tokens matched, with minimum cosine
0.999944 and maximum softmax total variation 0.03855 (9B at 544
rows). At 513, 543, 641, 777, 897 and 1023 rows, feed four further
source tokens to each decoder. All 48 continuation rows kept the
same top token. Across these histories including the prompt, maximum
total variation was 0.00769 or less. These are numerical comparisons.
Half precision changes individual logits.

Test mapped feed-forward layers with 2048 input columns and 2048
or 2304 hidden columns. Compare 513 and 543 live outputs against
the same rows of a 544-row call exactly and check the untouched
residual suffix for Q4_K, Q5_K, Q6_K and Q8_0. For the projection
split, compare each 64-row block and the last partial block with
the CPU reference, requiring NRMSE at most 0.001. Check the output
guard, dispatch counts and cache fills with retention on and off.

## Shared K-quant packs

On M2 Pro, the 129th token used to push a mapped projection off
the 128-row direct path. Some shapes expanded every quantized
weight into scratch for a single matrix product. Others split the
activation into several separately packed matrices.

For 129–256 rows, pack once for aligned Q4_K and Q6_K projections
using temporary storage with half operands enabled. The grid
requires at least 512 outputs in multiples of eight and 2048–16384
inputs in multiples of 256. Leave retained expansions and unaligned
output counts on their previous dispatch paths.

### Count physical and live tiles separately

At 129 tokens, store three 64-row slices in a buffer with a stride
of 24 eight-row tiles. Only 17 tiles contain live tokens. Give each
of three groups six tiles, computing 18 tiles instead of all 24.
At 193 tokens, four groups process seven tiles each with a stride
of 32. The packer zeroes missing inputs and only live rows store
results. A prototype that advanced by the group width changed the
9B top token at 193 rows and failed the distribution check.

Require one activation pack and bitwise agreement with independent
eight-row products. Guard the output and alternate narrow and wide
grids in the same process. Include both sides of the transitions
at 144, 168, 192 and 224 rows. A separate prototype that doubled
the output channels per group took 163 ms on 2B at 256 tokens
versus 156 ms for the selected grid and was discarded.

### Cold prompt comparison

Use the [cold prefill measurement](#cold-prefill-measurement)
protocol with parent `d3b2049ac`. Run the following on each
Qwen3.5 Q4_K_M model, in baseline, candidate, candidate,
baseline order with the same benchmark source in both builds.

```sh
GOEXPERIMENT=simd go test ./backend/metal -run '^TestMappedPrefillSharedPack$'
GOEXPERIMENT=simd go test ./nlp/gpu -run '^$' \
  -bench '^BenchmarkQwen35ColdPrefillTiles$/^[12][0-9][0-9]$' -benchtime=2x
```

Each time averages four synchronized calls after one warm-up per
length per process. The 128-row control keeps its previous dispatch.
Across 18 measured lengths from 129 through 256, 2B improved
1.11–1.22×. On 9B the range was 0.985–1.075×. At 193 tokens
the fourth slice requires seven tiles per group for 25 live tiles.
This extra work coincided with the largest 9B regression.

The table covers all lengths also timed with llama.cpp b13895 on
the same files, with three repetitions of prompt processing and
no generation. Use the command above for GoAI and the following
for llama.cpp. Input IDs and output handling differ between
harnesses, so the cross-engine numbers are directional.

```sh
llama-bench -m "$GOAI_BENCH_QWEN35_GGUF" -n 0 -r 3 -o json \
  -p 128,129,144,145,168,169,192,193,224,225,256
```

| Model | Rows | Baseline ms | Shared ms | Speedup | llama.cpp ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2B | 128 | 86.24 | 83.48 | 1.033× | 101.71 |
| 2B | 129 | 107.39 | 91.66 | 1.172× | 120.26 |
| 2B | 144 | 110.54 | 93.02 | 1.188× | 122.07 |
| 2B | 145 | 113.09 | 101.67 | 1.112× | 120.27 |
| 2B | 168 | 129.18 | 105.94 | 1.219× | 141.59 |
| 2B | 169 | 131.05 | 115.03 | 1.139× | 141.78 |
| 2B | 192 | 144.14 | 118.3 | 1.218× | 144.55 |
| 2B | 193 | 154.6 | 134.88 | 1.146× | 164.28 |
| 2B | 224 | 162.45 | 138.91 | 1.169× | 167.28 |
| 2B | 225 | 173.08 | 153.0 | 1.131× | 187.77 |
| 2B | 256 | 181.19 | 156.16 | 1.16× | 189.41 |
| 9B | 128 | 349.32 | 344.78 | 1.013× | 442.50 |
| 9B | 129 | 398.05 | 389.31 | 1.022× | 530.89 |
| 9B | 144 | 417.16 | 393.8 | 1.059× | 534.75 |
| 9B | 145 | 437.57 | 440.1 | 0.994× | 534.82 |
| 9B | 168 | 477.7 | 450.54 | 1.06× | 628.29 |
| 9B | 169 | 496.48 | 497.26 | 0.998× | 628.31 |
| 9B | 192 | 547.21 | 508.85 | 1.075× | 633.61 |
| 9B | 193 | 574.58 | 583.28 | 0.985× | 727.64 |
| 9B | 224 | 635.08 | 599.29 | 1.06× | 730.79 |
| 9B | 225 | 653.64 | 662.05 | 0.987× | 834.64 |
| 9B | 256 | 720.92 | 675.96 | 1.067× | 836.65 |

### Check other architectures and follow-up tokens

Use `NewMetalFromGGUF` with 512 context positions and Q4_K_M
weights. At zero-based position `i` use the token ID
`32 + (101*i + 71*(i/13)) % 4096` with integer division.
Measure `StepNLastInto` at position zero on 128, 129, 145, 168,
176, 192, 193, 201, 224, 225 and 256 tokens. Warm each length
once and time two calls, then use `Step` with each of the next
two input IDs. Save the prompt and both continuation score vectors.
Compare their full vocabulary with the parent at the same history.
Reverse process order and repeat. The median below is over ten
ratios of mean times, excluding the 128-row control.

| Checkpoint | Median speedup | 192 rows before (ms) | 192 rows after (ms) |
| --- | ---: | ---: | ---: |
| Phi-4 Mini Instruct | 1.144× | 322.71 | 269.07 |
| Qwen2.5 Coder 7B | 1.042× | 560.55 | 520.35 |
| Qwen3 4B Instruct 2507 | 1.203× | 348.99 | 277.24 |
| Qwen3 8B | 1.045× | 558.63 | 503.49 |
| Granite 4.2 3B | 1.189× | 317.06 | 255.68 |
| LFM2.5 1.2B Instruct | 1.229× | 105.03 | 78.70 |
| LFM3 1.7B | 1.222× | 152.71 | 115.91 |
| Gemma 3 1B IT | 1.001× | 115.89 | 115.80 |
| Qwen3.5 2B | 1.163× | 143.44 | 118.50 |
| Qwen3.5 9B | 1.017× | 547.31 | 509.69 |

All 330 parent versus candidate vectors had the same top token.
Minimum cosine was 0.9999985 and maximum softmax total variation
was 0.001754. Within each build every replay matched bit for bit.
This checks for regressions against the parent. Shared model or
tokenizer errors require a separate external reference.

## Matched Metal prompts

At 257 tokens a Qwen3.5 2B Q4_K_M prompt took 195.5 ms, up
from 159.4 ms at 256 on `6cd8d6a27`. Extend the
[shared K-quant pack](#shared-k-quant-packs) through 511 rows.
Keep the same device, format, cache and shape restrictions.
A separate experiment moved mapped feed-forward fusion down
to 257 rows. That raised 9B time at 257 rows from 766 to
846 ms, so fusion still starts at 512.

### Skip unused tiles within a pack

The physical stride still covers whole 64-row slices. Let T
be the number of live eight-row tiles, S the number of slices
and W the ceiling of T/S. Give the first S×W−T slices W−1
tiles each. The rest get W tiles. Subtract the count of earlier
short slices from each slice's original start. Both loop bounds
are compile-time constants for the Metal matrix accumulators.

For example, 449 rows need 57 tiles across eight groups. Seven
groups get seven tiles and the last gets eight. At 449 tokens
on 9B, equal groups took 1314 ms and mixed lengths took 1243 ms
in a single screen. Across 19 prompt lengths on each of 2B and
9B, the two schedules returned byte-identical final score vectors.
Test all eight possible counts of shorter groups with Q4_K and
Q6_K. Compare against separate eight-row products bit for bit
and verify the guard row after the live outputs.

### Measure the same operation across engines

On M2 Pro, compare Go 1.27.5 cgo SIMD against
[llama.cpp b13895](https://github.com/ggml-org/llama.cpp/releases/tag/b13895).
Use the same Q4_K_M files and 1024 context positions in both
engines. At zero-based position `i` use the token ID
`32 + (101*i + 71*(i/13)) % 4096` with integer division.
Do not add a chat template or extra tokens.

```sh
GOEXPERIMENT=simd go test ./backend/metal -run '^TestMappedPrefillSharedPack$'
GOEXPERIMENT=simd go test ./nlp/gpu -run '^$' \
  -bench '^BenchmarkMetalMatchedPrefill$' -benchtime=2x
```

Set `GOAI_BENCH_PREFILL_GGUF` to each checkpoint. GoAI uses
`NewMetalFromGGUF` and `StepNLastInto` at position zero.
In llama.cpp request all layers on Metal, with a 1024-token
batch and 512-token microbatch. Clear sequence memory with
`llama_memory_clear(mem, false)` before timing. Populate a
`llama_batch_ext` for sequence zero with explicit positions.
Enable logits only for the final token. Time `llama_process`
in decode mode through synchronization and copying the complete
final float vector to caller-owned host memory.

Run the parent, candidate and llama.cpp in order and then in
reverse order. Use a fresh process for each model and build.
Warm each length once per process, time two calls and average
the resulting four samples. The separate correctness harness
also feeds GoAI the next two fixed IDs after the timed calls.
No model loading, tokenization or sampling enters these timings.

### Matched results and limits

Measure 256, 257, 280, 281, 320, 321, 384, 385, 448, 449,
511 and 512 tokens. Take the median of the ten ratios of mean
times between 257 and 511 inclusive. The last three columns
give milliseconds at 257 tokens.

| Q4_K_M model | Speedup vs parent | Speedup vs llama.cpp | Parent | Revised | llama.cpp |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5 2B | 1.118× | 1.155× | 195.49 | 170.81 | 206.04 |
| Qwen3.5 9B | 1.057× | 1.231× | 764.02 | 724.99 | 939.95 |
| Qwen3 4B Instruct 2507 | 1.164× | 1.170× | 474.29 | 393.35 | 479.60 |
| Phi-4 Mini Instruct | 1.129× | 1.078× | 443.72 | 384.51 | 430.76 |
| LFM2.5 1.2B Instruct | 1.186× | 1.156× | 135.71 | 110.64 | 134.75 |

All 50 interior cases improved over the parent. At 256 tokens
latency rose by 0.3–1.2% across the five models. At 512 the
largest absolute change was under 0.2%. GoAI took less time
than llama.cpp across all 60 measured prompts. This covers
one synthetic ID sequence, one device and final-row prefill.

All 180 GoAI vectors retained the parent top token with minimum
cosine 0.9999974 and maximum softmax total variation 0.001978.
Within each build all replayed vectors matched byte for byte.
The candidate and llama.cpp agreed on 58 of 60 prompt top tokens,
with minimum cosine 0.997512 and maximum total variation 0.048204.
The parent disagreed on the same two prompts.

| Model and rows | Parent top ID and margin | Revised top ID and margin | llama.cpp top ID and margin |
| --- | --- | --- | --- |
| Qwen3.5 2B, 512 | 220 by 0.00430 | 220 by 0.00430 | 62 by 0.02405 |
| Phi-4 Mini, 511 | 77 by 0.00057 | 77 by 0.00023 | 75 by 0.00584 |

In both cases the two engines reversed the first two ranks.
Margins are differences between the largest and second largest
logits. Small distribution differences can still change greedy
generation. The continuation checks use fixed history.
