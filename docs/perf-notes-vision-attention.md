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

A repeat still decodes the PNG and evaluates the whole prompt, image rows
included. That is the remaining time.
