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
moves and stays there. The exact prompt tip retains its slot, and normal
extensions resume the recent-checkpoint policy.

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
