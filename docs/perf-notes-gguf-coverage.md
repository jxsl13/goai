# GGUF architecture coverage on Metal

The Hugging Face snapshot from December 13, 2026 contains 500 GGUF
repositories and 446,854,925 downloads. The audit weights each repository
by downloads and uses the architecture field exposed by the Hub. Rows
without an architecture stay in the denominator. The GoAI scores count
registered Metal decoders, Metal encoders, and quantized CPU or GPU routes.
The llama.cpp column counts recognition in the pinned architecture name
table. Individual checkpoints still need loader and runtime verification.
[Hugging Face API](https://huggingface.co/docs/hub/api)
[llama.cpp b13171 architecture table](https://github.com/ggml-org/llama.cpp/blob/b13171/src/llama-arch.cpp)

| GoAI revision | Metal text decoder | Metal, including encoders | Any GoAI backend | llama.cpp b13171 names |
| --- | ---: | ---: | ---: | ---: |
| `387d23ff6` | 36.28% | 36.28% | 43.53% | 79.87% |
| `c92415f36` | 43.53% | 44.60% | 44.60% | 79.87% |
| LFM2 text decoder | 44.07% | 45.14% | 45.14% | 79.87% |
| LFM2 and LFM3 text decoders | 44.55% | 45.62% | 45.62% | 79.87% |
| LFM2, LFM2 MoE, and LFM3 text decoders | 45.37% | 46.44% | 46.44% | 79.87% |
| Add Hunyuan Dense text decoding | 45.91% | 46.98% | 46.98% | 79.87% |
| Add dense K2 Horizon text decoding | 46.26% | 47.33% | 47.33% | 79.87% |
| Add GPT-OSS text decoding | 46.70% | 47.77% | 47.77% | 79.87% |
| Add Gemma 3 text and batched decoding | 46.98% | 48.04% | 48.04% | 79.87% |

The text decoder gain includes Inkling 2, dense Qwen2 and Qwen3, Granite,
and Phi-3. The next measurement includes dense LFM2. BERT accounts for the additional 1.07 percentage points of
Metal encoder coverage. [#1906](https://github.com/jxsl13/goai/issues/1906)

Use the same snapshot to compare revisions without moving the download
denominator:

```sh
snapshot=internal/benchcompare/ggufcoverage/top500-2026-12-13.json
curl -fsSLo /tmp/llama-b13171-arch.cpp \
  https://raw.githubusercontent.com/ggml-org/llama.cpp/b13171/src/llama-arch.cpp
go run ./internal/benchcompare/ggufcoverage \
  -snapshot "$snapshot" -revision 387d23ff6 -llama-arch /tmp/llama-b13171-arch.cpp
go run ./internal/benchcompare/ggufcoverage \
  -snapshot "$snapshot" -revision c92415f36 -llama-arch /tmp/llama-b13171-arch.cpp
```

Omit `-snapshot` to fetch the current ranking. `-save-snapshot` records it for
reuse. The report includes download totals per architecture, counts for each
dispatch route, and the SHA-256 of the llama.cpp table used. Batched
Metal dispatch accounts for 31.76% of this snapshot at `bafca3602` and
32.39% with both K2 Horizon and Gemma 3 batch registration.

## Liquid text decoder graph

The official LFM2.5-1.2B Instruct Q4_K_M checkpoint has 16 layers, 2,048
hidden channels, 32 query heads, and 8 KV heads on its six attention
layers. The remaining ten layers have zero KV heads and use three-tap
depthwise convolution. The checkpoint stores its final RMSNorm as
`token_embd_norm.weight` and ties the vocabulary projection to the token
embeddings. [LiquidAI checkpoint](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF)

- **LFM2 attention** uses per-head query and key RMSNorm, RoPE, and GQA.
  The operator and SwiGLU FFN each have a separate input RMSNorm and
  residual addition. Upstream also defines a sliding-window mode and a
  decision-model graph with distinct attention and classifier behavior.
  [llama.cpp LFM2 graph](https://github.com/ggml-org/llama.cpp/blob/b13171/src/models/lfm2.cpp)
- **Short convolution** projects three channel bands B, C, and X. It
  multiplies B by X, applies a depthwise filter over those products,
  multiplies the output by C, then projects back to hidden width.
  Causal state retains the previous taps minus one B×X rows separately
  for each layer and sequence.
  [llama.cpp shared Liquid graph](https://github.com/ggml-org/llama.cpp/blob/b13171/src/models/lfm-base.cpp)
- **LFM2 MoE** shares the attention and convolution blocks. The FFN
  switches from SwiGLU to routed experts after the leading dense layers.
  The GGUF specifies the router gating function, expert scale, and
  per-expert selection bias.
  [llama.cpp LFM2 MoE graph](https://github.com/ggml-org/llama.cpp/blob/b13171/src/models/lfm2moe.cpp)
- **LFM3** adds a sigmoid attention gate per query head, mixes full and
  sliding-window layers with separate RoPE parameters, and can normalize
  both sublayer outputs before their residual adds. Its decision variant
  reads full-attention layers bidirectionally and keeps local layers
  causal.
  [llama.cpp LFM3 graph](https://github.com/ggml-org/llama.cpp/blob/b13171/src/models/lfm3.cpp)


On the M2 Pro, the native LFM2 CPU and Metal decoders chose identical
greedy tokens on three prompts from the official checkpoint. The two
12-token continuations matched llama.cpp token-for-token. The third prompt
ended at its first sampled token under the normal end-of-generation rule
on all three backends. CPU–Metal logit cosine was at least 0.999990 across
prefill and incremental decode. Both HTTP servers also answered the same
chat request with the same input and output token counts.


On the same machine, the official LFM3-1.7B Q4_K_M checkpoint produced the
same 28 greedy tokens on CPU, Metal, and llama.cpp b13171. The three
prompts included a 337-token input that crossed the 256-token window.
The comparison used a repetition penalty of 1 in all engines. CPU–Metal
logit cosine ranged from 0.99999087 to 0.99999989. With reasoning disabled,
both HTTP servers returned identical text and token counts on the chat
smoke test. The Metal window cache holds at most 767 rows per windowed
layer, independent of the model's declared context.


### Liquid Metal throughput on M2 Pro

Three isolated runs per engine used Go 1.27.5, llama.cpp b13171, and the same
official Q4_K_M checkpoint in both engines. Each result is the median for a
512-token prefill or 128-token single-sequence decode, in tokens per second.

| Checkpoint | GoAI prefill | llama.cpp prefill | GoAI decode | llama.cpp decode |
| --- | ---: | ---: | ---: | ---: |
| LFM2.5-1.2B Instruct | 2,248.25 | 2,182.28 | 167.52 | 185.05 |
| LFM3-1.7B | 792.29 | 1,502.23 | 102.25 | 119.80 |
| LFM2.5-24B-A2B | 654.61 | 812.62 | 83.44 | 80.73 |

The LFM2.5-24B-A2B checkpoint occupies 14,526,258,464 bytes. It has two
dense FFNs and 38 routed FFNs, each selecting four of 64 experts. The
selection bias ranks experts after gating. The residual uses unbiased
probabilities normalized over the selected experts. Metal uses its existing
memory-mapped expert banks for both prefill and decode.
[Official Liquid checkpoint](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF)

GoAI CPU and Metal selected the same 28 greedy tokens over three raw-prompt
probes with 11, 13, and 98 input tokens. CPU–Metal logit cosine ranged from
0.99870 to 0.999998 for prefill and incremental decode. The 98-token prompt
exposed near-tied expert scores. The fourth and fifth CPU scores at layer three were about 0.000012 apart.
Metal picked the other expert, which changed later activations. llama.cpp CPU and Metal also disagreed on greedy
continuations, and GoAI did not reproduce all llama.cpp token IDs on these
probes. Prefill remains a separate performance gap.

## Hunyuan Dense translation

The official Hy-MT2-1.8B Q4_K_M checkpoint uses 16 query heads, four KV
heads and 128 channels per head. The graph applies per-head Q/K
normalization after RoPE. The checkpoint stores its adjusted frequency
base as 11,158,840. The tokenizer uses number groups of up to three
digits and separates CJK runs before its word rules.
[Tencent checkpoint](https://huggingface.co/tencent/Hy-MT2-1.8B-GGUF)

GoAI's tokenizer reproduced llama.cpp b13171's input IDs for three
translation prompts. GoAI CPU, GoAI Metal, and llama.cpp all selected the
same 48 greedy tokens. CPU–Metal logit cosine ranged from 0.99999645 to
0.99999907.

Three alternating runs on the M2 Pro used Go 1.27.5, llama.cpp b13171,
and the same Q4_K_M checkpoint. The drivers use synthetic inputs with
matched lengths. Median Metal prefill was 1,425.50 tok/s in GoAI and
1,394.46 tok/s in llama.cpp at 512 tokens. Single-sequence decode was
101.20 versus 118.16 tok/s at 128 tokens.


## Dense K2 Horizon text decoding

The dense K2 Horizon decoder reuses the Llama-style projection and cache
paths, with independent RMS normalization groups across each residual row.
CPU and Metal both reproduced all 20 greedy tokens from llama.cpp b13171
Metal on three raw prompts, including the longer context probe. The
corresponding llama.cpp CPU run chose a different continuation on the short
prompt. The comparison used Diplodocus-preview Q4_K_M with matching input
token IDs in all runs.

The checkpoint contains 6,327,738,208 bytes and has SHA-256
`32c4d81cacb4af48c61e852e8bca2d974548900aca337088c14c2869e15311e4`.
The native fixture also checks grouped normalization and mapped decoding
across a prompt append and an incremental decode step.

## GPT-OSS text decoder

The 20B MXFP4 checkpoint uses a learned softmax sink per attention head,
alternates local and full attention, and selects four experts per token.
Metal reads the quantized expert banks directly from the mapped checkpoint
and runs the GPT-OSS SwiGLU variant with its trained biases and scaling.
[GPT-OSS checkpoint](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)

On M2 Pro, the GPT-OSS CPU and Metal decoders both reproduced
all 20 greedy tokens from llama.cpp b13171 Metal across three raw-prompt
probes, including a prompt spanning the local window. The model was the
12,109,566,624-byte MXFP4 file with SHA-256
`27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901`.
llama.cpp CPU selected a different second token on the JSON-format prompt.
Its top two choices there differed by 0.00198 in log probability.


Three interleaved M2 Pro runs measured median prefill at 476.89 tok/s for
512 tokens with grouped Metal experts, 98.12 tok/s with the indexed Metal
path, and 559.39 tok/s with llama.cpp b13171. The corresponding 128-token
decode rates were 46.65, 46.80, and 51.54 tok/s. The native scalar fixture
verified the grouped and indexed projections with learned expert biases
and confirmed the grouped dispatch during prefill.


## Gemma 3 text decoding

Gemma 3 uses alternating local and full attention, per-layer rotary frequencies,
sandwich normalization, and tanh GeGLU. The Metal decoder keeps the attention
projections in float32 and uses binary16 KV storage for both contiguous and paged
batches. Real Gemma 3 1B IT Q4_K_M native tests compare the CPU and Metal logits
and exercise the sliding-window boundary in both batch layouts.

CPU and Metal matched all 48 generated tokens on three probes. The llama.cpp
b13171 Metal continuation matched the two shorter prompts. On the 601-token
prompt, its sixth token was 886 during incremental generation and 614 when the
first five continuation tokens were included in the prompt prefill. Both outcomes
repeated three times with flash attention enabled and disabled. GoAI chose 614
in both schedules. llama.cpp CPU also changed its choice between the two schedules.

Three interleaved M2 Pro runs measured median prefill at 1,683.05 tok/s
for 512 tokens in GoAI and 2,755.35 tok/s in llama.cpp b13171. At 128 decode
tokens the rates were 110.79 and 128.03 tok/s, respectively.

## Sharp Spark text decoding

Sharp Spark's GGUF uses scaled partial rotary embeddings, causal sliding-window
attention, and tanh GeGLU. The CPU and Metal decoders matched all 20 reference
tokens on the Sharp Spark X2.5 4B Q4_K_XL checkpoint from three raw prompts.
The file has SHA-256
`8e5601dbd18fbc2b731cf674a040dd32f3ec2d09a312f4e0f3c4d7bc92998837`.

Three interleaved M2 Pro runs measured median prefill at 364.97 tok/s for
512 tokens in GoAI and 552.82 tok/s in llama.cpp b13171. At 128 decode
tokens, GoAI reached 45.41 tok/s and llama.cpp reached 51.99 tok/s.

The pinned snapshot attributes 3,907,403 downloads to Sharp Spark. Metal
text decoding covers 47.85% of downloads with this addition.

## Nemotron-H hybrid text decoding

The mapped Nemotron-H decoder supports Mamba-2, full attention, and the
checkpoint's routed and shared squared-ReLU experts. The Metal fixture
exercises the hybrid layer sequence and the native tests check chunked
Mamba-2 and mapped expert projections against scalar references.

CPU and Metal matched all 20 reference tokens from llama.cpp b13171 Metal
using the NVIDIA Nemotron 3.5 Lightning 30B-A3B Q4_0 checkpoint, including
the 206-token probe. Its SHA-256 is
`b09a3de2c7459c63590e23f4ddc52670d12dc7c28fd834e71cb6c917423b133b`.

Three interleaved M2 Pro runs measured median prefill at 396.66 tok/s for
512 tokens with grouped Q4_0 experts, 193.19 tok/s with indexed GoAI experts,
and 597.36 tok/s with llama.cpp b13171. The corresponding 128-token decode
rates were 48.44, 51.00, and 44.82 tok/s. The native scalar fixture verifies
both expert paths and the two grouped projections used during prefill.

The pinned snapshot attributes 903,632 downloads to this architecture.
Metal text decoding covers 48.05% of downloads with this addition.
