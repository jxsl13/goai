# Recorded vision attention on M2 Pro

Gemma 3 and Qwen3.5-9B use 72 features per attention head. The
recorded encoder now uses 8 × 8 matrix operations for full attention
at that width. The 64-wide path retains its existing kernel. When a
device cannot record the requested operation, the projector runs
eagerly. Gemma 3 uses separate Q, K and V matrices. Qwen uses a packed
matrix and rotates Q and K before attention.

## Image projection

On M2 Pro, Go 1.27.5, the baseline was `76d1aeb6e`. Each arm ran two
processes in opposite order. Each process loaded the F16 projector once
and projected four synthetic RGB gradients. The median below excludes
the first image of each process. Allocation figures are cumulative
Go heap bytes per projection from runtime.MemStats.TotalAlloc.
They exclude Metal buffers and do not measure peak memory.

| Projector | Image | Before | Recorded | Go heap before / after |
| --- | --- | ---: | ---: | ---: |
| Gemma 3 4B | 320–353 × 240, letterboxed to 896² | 2,736.5 ms | 1,275 ms | 11,016 / 92 MiB |
| Qwen3.5-9B | 448² | 2,878.5 ms | 226 ms | 33 / 33 MiB |

Across all eight paired images per model, maximum relative L2 error
against the previous embeddings was 7.17e-6 for Gemma and 2.56e-5
for Qwen. The order of floating-point reductions changes. The Metal
test compares the tiled implementation with scalar non-causal attention
at 32, 47, 64, 129 and 513 rows, including incomplete tiles.

## HTTP image requests

The comparison used the macOS ARM64 build of llama.cpp
[b13361](https://github.com/ggml-org/llama.cpp/releases/tag/b13361)
(`96ffc6887`), the same Q4_K_M weights and F16 projector for each
model, one slot, a 4,096-token context and greedy sampling. GoAI
calibration was off. We timed non-streaming localhost requests to
`/v1/chat/completions` after startup, with prompt caching disabled.
Each arm served four distinct PNGs in each of two fresh processes
in reverse order on the second pass. These are small, controlled
color recognition workloads.

Gemma 3 received solid red, blue, green and yellow images at 224 × 224,
320 × 200, 270 × 360 and 384 × 384. Each request asked “What color is
this image? Answer in one sentence.” All three servers reported 278
prompt tokens and generated the same first nine tokens as text across
eight requests per arm. Median completion time fell from 3.584 s to
2.067 s. llama-server took 3.198 s.

Qwen3.5-9B received the same four colors at 448 × 448 and the question
“What color is most of the picture? Answer with one color word.”
Thinking was disabled. Both GoAI builds used `--fit-target 1024`
because the default reserve left too little room for the text and
image engines during two preliminary launches. All three servers
reported 224 prompt tokens and three completion tokens. All eight
answers matched across servers. Median time fell from 3.895 s to
1.245 s. llama-server took 1.418 s. The old GoAI build failed to
finish a Metal command buffer on the third image of the first reverse
pass. We repeated the complete reverse pass and used the two complete
passes for these medians.

The Gemma HTTP run used the separate-projection path before enabling
the same tiled kernel for Qwen. The Qwen candidate also included the
multi-model router from `10c4e2ad3`. All launches supplied a model
explicitly and used the single-model server.

## Repeated images

gollama keeps projected image rows in a 64 MiB least-recently-used cache. The
key is a SHA-256 of the image's size and the RGB bytes the projector reads, so a
re-encoded copy with equal pixels also hits. Each projector has its own cache,
and the projector fixes the preprocessing.

Measured on 2026-12-23 on an M2 Pro (19-core GPU, 32 GiB) with
Qwen3.5-9B Q4_K_M and an F16 projector on Metal. Each of six pairs sends a new
PNG and then the same PNG again through `/v1/chat/completions` at temperature 0.
The GPU was idle before the run. Both replies were equal in every pair.

| Image | First text, new image (median, range) | First text, repeat (median, range) |
|---|---:|---:|
| 448×448 | 1,007 ms (994–1,031) | 764 ms (758–784) |
| 896×896 | 3,972 ms (3,946–4,086) | 2,848 ms (2,833–2,922) |

These measurements cover projection reuse alone. A follow-up also reuses
the preceding text and image in the media decoder.

## Reusing the decoder after an image

After an image miss, Gemma 3 leaves the prefix and all bidirectional image
rows in its contiguous KV cache. Qwen3.5 retains the recurrent matrices
and active convolution history at that boundary. The startup plan charged
19.27 MiB for Qwen3.5-2B and 50.25 MiB for Qwen3.5-9B. Both reuse the
existing attention KV. A changed prefix, grid or projected tensor takes
the full path. An empty suffix needs the logits at the end of the image
and also takes the full path.

The projection-only experiment used five 448×448 patterned images on
each of three trained F16 projectors. Every hit skipped the projector
and matched a second fresh Metal forward bit for bit, across 9,297,920
float32 values. The test checked the tensor shape, grid and finiteness.

During the initial HTTP comparison, one fresh 896×896 Qwen3.5-9B image
and both follow-ups produced punctuation. A diagnostic replay found
524,288 nonfinite values in the fresh projection and 248,320 nonfinite
values in the first logit row. This happened before decoder reuse.
The Qwen projector now checks its output and retries once on the same
prepared pixels. A second invalid projection returns an error.

The cause turned up when one server layout failed on every 640×427 image.
All values were finite up to the input of the merger's first projection
`mm.0`, an MPS product of float32 activations and 4096×4096 binary16 weights.
Its output had 131,072 nonfinite values, which is 32 whole rows of 260. The
row count matters: a product that ends in a partial 64-row tile can fail,
as the quantized prefill paths had already found. The mapped F16 path now
pads such batches with zero rows on M2 Pro. With one binary per side, the
unpadded server rejected all 640×427 images in every launch, and the padded
one answered all of them. Best of 12 runs with 4096×4096 weights, one process
per side:

| Rows | Unpadded | Padded |
|---:|---:|---:|
| 65 | 1.17 ms | 1.17 ms |
| 260 | 2.41 ms | 2.48 ms |
| 500 | 4.23 ms | 4.16 ms |
| 1,040 | 8.08 ms | 8.85 ms |

An isolated product with the same shape did not fail, even after a product
that filled the output with NaN, so the unit test covers only the results of
padded batches. The retry stays as a safeguard.

The in-memory projection cache follows the feature-reuse idea in
[oMLX's vision feature cache](https://github.com/jundot/omlx/blob/afdf706e904599741c600d87d135a55014186df9/omlx/cache/vision_feature_cache.py).
Decoder reuse additionally requires an identical text prefix and valid
model-specific state at the image boundary.

On the 19-core M2 Pro with 32 GiB and Go 1.27.5, one live server per
model processed eight pairs per image size. A measurement-only switch
discarded the decoder boundary for the control request. Both arms kept
the projection cache warm, used the same image and suffix, ran the same
switch check and alternated which arm went first. Each pair began with a
new image and a different question. Times below are medians to first
nonempty streamed text, including HTTP and PNG decoding. The context was
1,536 tokens, one slot, greedy sampling, eight output tokens maximum,
with calibration off. Both arms gave identical text in all 32 pairs.
The traced 896×896 hit skipped eight text tokens and 784 image rows,
then evaluated the 17-token suffix.

| Model | Image | GoAI forced prefix miss | GoAI prefix hit | Speedup | llama.cpp repeat |
|---|---:|---:|---:|---:|---:|
| Gemma 3 4B | 448×448 | 1,076 ms | 275 ms | 3.91× | 3,061 ms |
| Qwen3.5-2B | 448×448 | 323 ms | 40 ms | 8.15× | 366 ms |
| Qwen3.5-9B | 448×448 | 1,824 ms | 315 ms | 5.79× | 1,337 ms |
| Qwen3.5-9B | 896×896 | 5,141 ms | 340 ms | 15.11× | 4,591 ms |

llama-server b13435 used the same weights, projectors, images, request
contents, context and slot count. Its column is a separate four-repeat
run. It matched 47 of 48 complete GoAI responses, including all 16
repeated-image follow-ups. The one difference was wording on a new
448×448 Qwen3.5-9B image. Between-process timings varied, so the speedup
column uses only the alternating requests within each GoAI process.

The production server matched the projection-only baseline on 96 of 96
HTTP responses across two passes. Direct trained-checkpoint tests matched
105 finite full-vocabulary rows bit for bit through continuation, changes
to prefix, image and grid, an empty suffix and a failed sampler followed
by a retry. The tests included the original 896×896 input.

## Quantized text prompts

Products of expanded Q4_K weights had the same fault in dense text models.
Only DeepSeek models padded partial tiles, and only up to 2,048 rows. With the
contiguous decoder and Qwen3-8B Q4_K_M, the attention output projection
returned 1,024 rows with nonfinite values when a new process began with a
32,001-token prompt. All later layers and the logits were then NaN. The first
2–4 layers, five new processes per sequence:

| Prompt lengths in one process | Prompts with NaN, unpadded | Padded |
|---|---:|---:|
| 32,001, 20,007 | 5 of 10 | 0 of 10 |
| 32,000, 32,001, 32,167, 20,007, 28,007 | 10 of 25 | 0 of 25 |
| 9,001, 9,002, 9,003, 5,001 | 0 of 20 | 0 of 20 |

The padding costs no measurable time. Whole prefill in ms, best of six runs,
two interleaved processes per side:

| Tokens | Qwen3-8B unpadded | Padded | Phi-4-mini unpadded | Padded |
|---:|---:|---:|---:|---:|
| 33 | 124.5, 124.4 | 124.3, 125.0 | 66.5, 66.3 | 66.5, 66.5 |
| 100 | 313.9, 313.9 | 314.1, 313.6 | 198.3, 198.4 | 198.8, 198.4 |
| 500 | 1,445, 1,449 | 1,448, 1,443 | 796, 796 | 795, 794 |
| 1,000 | 3,350, 3,351 | 3,223, 3,224 | 1,597, 1,598 | 1,547, 1,547 |

The batched decoder of `gollama` uses tiles of at most 2,048 rows and the same
products. No failure was seen there with these models.
`TestMetalRaggedPrefillFinite` repeats the failing case when
`GOAI_TEST_RAGGED_PREFILL_GGUF` names a checkpoint.
