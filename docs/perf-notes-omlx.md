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
