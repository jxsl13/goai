# Image and audio requests in the text batch

`gpu.BatchRequest.Media` inserts projected rows into a prompt, and gollama
uses it for Qwen3.5 images and Qwen3-ASR recordings when the text engine has
a shared KV pool. Before, a second decoder answered media requests one at a
time from its own contiguous F16 KV cache.

## How it works

The projector runs before admission, one request at a time, and holds no
decode slot. The scheduler gives each projected row an ID above the
vocabulary, derived from a SHA-256 of the tile grid, the row count and the
row contents. Prefix matching, KV pages and recurrent checkpoints therefore
treat media like text, and changed pixels or another grid do not match.
Prefill saves a recurrent checkpoint at the last whole 32-token block of
each media span, so a follow-up about a small image does not start over.
Samplers with a history see only the text tokens.

Media requests do not speculate or shift their context. Gemma 3 stays on the
separate decoder, because its image rows attend to each other in both
directions. So do servers with `--no-kv-unified` and CPU models.

## Measurements

MacBook Pro, M2 Pro, 19-core GPU, 32 GiB. Greedy replies, same prompts, one
server process per build and model. "Before" is the build without this change. All
replies were identical, except that Qwen3.5-9B's reply to the 4,068-token
diagram has no reference, because the old server returned an empty one there.

| Case | Before | After |
|---|---:|---:|
| Qwen3.5-2B, 3 images and 1 text at once, 150 tokens each | 8.76 s | 2.33 s |
| Qwen3.5-9B, same mix, 80 tokens each | 36.48 s | 19.09 s |
| Qwen3-ASR 0.6B, 3 × 60 s and 2 short clips at once | 7.65 s | 4.49 s |
| Qwen3-ASR 0.6B, one 60 s clip, first request | 2.34 s | 2.48 s |
| Qwen3.5-2B, one new 640×427 image | 2.01 s | 1.88 s |
| Memory reserved for `--mmproj`, 2B | 5.22 GiB | 0.68 GiB |
| Memory reserved for `--mmproj`, 9B | 12.40 GiB | 0.92 GiB |
| Memory reserved for `--mmproj`, Qwen3-ASR | 8.30 GiB | 0.35 GiB |

The parallel runs repeat media of earlier requests. That is part of the gain:
the new path finds their prompts in the KV cache, and the old one kept only
the last image. The single 60 s clip was measured once per server.

## Audio encoder

For 60 s of audio, the projector takes 0.55 s of a 2.48 s request:

| Stage | Time | Runs on |
|---|---:|---|
| Transformer blocks | 162 ms | GPU |
| Convolutions | 159 ms | GPU, the first one on the CPU |
| GELU after the convolutions | 154 ms | CPU |
| Building the convolution columns | 44 ms | CPU |
| Mel spectrogram, stem and output projections | 35 ms | both |

Stacking the independent 800-frame windows would only affect the
transformer blocks, at most 7% of the request, so they still run one by one.
Recording the convolutions and their GELU on the GPU is the larger lever.
