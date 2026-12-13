# Inkling 2 Mini inference

Inkling 2 Mini's mainline GGUF uses `inkling2_loop`, 24 physical layers, a 2,304-wide residual stream, 24 query heads and 8 KV heads of width 128, and 128 experts with 8 active per token. The checkpoint pads the output to 201,024 logits and exposes 200,058 vocabulary entries. The target checkpoint is the 16,610,544,608-byte `Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file` from revision `8078d149286eec7193795413b9e0643da6d11fa1`, SHA-256 `78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae`. [Checkpoint metadata](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1/Mainline_Support)

## Execution layout

Layers 0–5 run once, layers 6–17 run three times, and layers 18–23 run once. Each core pass starts at the same prelude output. Later passes mix normalized block outputs from the preceding pass and use low-rank gates to update the Q, K, V, and FFN inputs. Every visit has independent KV and convolution history. Each physical layer's projections and expert weights can share the same mapped bytes across visits. [Loop graph](https://github.com/ggml-org/llama.cpp/blob/b13171/src/models/inkling2-loop.cpp)

The 48 visits comprise 40 sliding-window visits at 1,024 tokens and eight full-attention visits. Attention combines query-dependent relative bias, a learned sink logit, and an output gate. Full-attention visits also apply logarithmic position scaling and input-dependent convolution taps to K and V. Both variants record the K, V, attention-output, and FFN-output inputs for their four-tap causal convolutions. Expert selection uses sigmoid scores, optional selection bias, normalized weights, and SiTU. [Layer graph](https://github.com/ggml-org/llama.cpp/blob/b13171/src/models/inkling2.cpp)

At 8,192 active tokens, half-precision KV would occupy 416 MiB if sliding visits use circular buffers. Float32 convolution history adds about 3.66 MiB per sequence. These figures are derived from the tensor geometry. Decode bandwidth also depends on which experts the repeated core visits select, so it needs an actual trace.

## NVFP4 expert weights

The model's fused gate and up projections and its expert down projections use GGUF wire type 40, with separate float32 per-expert multiplier tensors. Each 36-byte NVFP4 block stores 64 values in four groups. GoAI can map these bytes, gather individual rows, and run CPU matrix multiplication. A direct comparison with llama.cpp b13171 matched 8,192 synthetic outputs bit for bit, covering all 128 unsigned scale codes. A second comparison matched all 442,368 values from the first 128 rows of each layer-zero expert tensor. The Go fixture separately exercises GGUF loading, row gathering, and one- and three-token matmul.

## CPU decoder verification

The CPU decoder loads `inkling2_loop` through `nlp.QuantModelFromGGUF`. A small GGUF fixture exercises the full three-pass graph with the checkpoint's 24 query heads, eight KV heads and 128-wide heads. Against llama.cpp b13171 on the M2 Pro, both decoders selected the same greedy token for each of six prefixes. The largest absolute difference across all 144 logprobs was 0.000134. The largest top-one difference was 0.000032. This comparison used two CPU threads with flash attention disabled in llama.cpp. GoAI's test also checks that changing one visit's convolution history changes logits and that sliding caches retain their configured window.

The GGUF tokenizer uses GPT-4o pre-tokenization and whole-piece vocabulary lookup. GoAI and llama.cpp b13171 returned identical token IDs for eight probes using the pinned checkpoint vocabulary, including Go code, contractions, digit runs, emoji and multilingual text. `GOAI_TEST_INKLING2_GGUF=/path/to/model.gguf go test ./nlp -run '^TestInkling2'` checks fixed reference cases against that vocabulary.

## GPU NVFP4 projections

Metal and Vulkan read the original packed NVFP4 blocks in their projection kernels. Metal uses two SIMD groups per workgroup, with each lane unpacking the two E2M1 values stored in one byte. Vulkan uses a cooperative reduction for single-token decode and the portable compute path for wider batches. Tests cover direct dispatch, resident weights and decoder recording, plus a mapped projection on Metal.

On the M2 Pro, the native Metal and MoltenVK projections matched all 4,608 CPU outputs from the first gate-up and down experts in layer zero of the pinned checkpoint. This check compares the raw matrix products before the model applies the per-expert multipliers and activation.

## Metal indexed SiTU experts

The Metal recorder runs three dispatches for a routed layer. It selects experts using the biased sigmoid scores, projects the selected fused gate-up rows and applies SiTU, then projects and reduces the selected down rows. The packed banks can remain mapped to the GGUF file. Routing and the hidden activation stay on the GPU between dispatches.

On the M2 Pro, the indexed layer produced a maximum normalized error of `9.24e-7` against the CPU path for one input and eight selected experts using the checksum-verified checkpoint's layer-zero weights and router logits. The native fixture also verifies tied logits, a 67-expert bank, and a three-row batch. Reproduce the checkpoint test with `GOAI_TEST_INKLING2_GGUF=/path/to/model.gguf go test -tags metal ./backend/metal -run '^TestMetalInkling2CheckpointSiTU$' -count=1 -v`.

## Metal decoder integration

`gpu.NewMetalFromGGUF` maps each physical weight layer once and allocates independent KV and convolution history for every visit. The decoder records the loop, learned sink and relative-bias attention, indexed SiTU, and final logit cap on Metal. It defaults to an 8,192-token context when none is specified. Sliding layers use bounded rings.

The end-to-end fixture uses packed NVFP4 experts and the model's real attention widths. It compares all 144 logits over six prefixes against GoAI CPU, checks the same greedy decisions, rejects an out-of-order append, and verifies a fresh generation after resetting to position zero. Full-checkpoint generation parity and throughput are tracked separately in [#1791](https://github.com/jxsl13/goai/issues/1791).
