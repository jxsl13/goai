# Paged KV with four-bit values

December 23, 2026, [#2437](https://github.com/jxsl13/goai/issues/2437).
MacBook Pro, M2 Pro with a 19-core GPU, 32 GiB, macOS 27.0.

`gollama --kv-type q8q4` (or `-ctk q8_0 -ctv q4_0`) and
`gpu.WithMetalKVQ8Q4` keep the keys of the Q8 pool and store the values in
four bits. The mode exists for capacity. It is lossy, and gollama never
selects it on its own.

## Format

Each group of 32 value channels of a token is stored as 4-bit codes with a
binary16 step and minimum of its own. A page of 32 tokens takes 20 bytes per
value channel instead of 34. Keys do not change.

| Pool | Bytes per channel and page, K + V | KV of Qwen3-8B per token | Tokens in 2 GiB |
|---|---:|---:|---:|
| `f16` | 64 + 64 | 144 KiB | 14,560 |
| `q8` | 34 + 34 | 76.5 KiB | 27,392 |
| `q8q4` | 34 + 20 | 60.75 KiB | 34,496 |

The token counts are calculated from the page sizes. The append kernel
quantizes. Decode attention and the tiled prompt kernel read the codes
directly. The pool, prefix sharing, copies of partial pages and the disk cache
work as with Q8. Files of the two formats are kept apart.

## Quality

Teacher-forced next-token distributions over 256 tokens after a prompt of
this repository's Go sources (code) or performance notes (prose), compared
with binary16 KV. The limit is that of the existing Q8 test: at most 2%
perplexity change and 0.01 nats mean KL divergence.

| Model | Prompt tokens | Text | Q8 perplexity | Q8 KL | `q8q4` perplexity | `q8q4` KL | `q8q4` same best token |
|---|---:|---|---:|---:|---:|---:|---:|
| Qwen3-8B Q4_K_M | 6,000 | code | +0.11% | 0.00034 | -0.09% | 0.00159 | 256 of 256 |
| | 6,000 | prose | -0.16% | 0.00077 | -1.29% | 0.00322 | 248 of 256 |
| | 16,000 | code | +0.07% | 0.00037 | +0.78% | 0.00239 | 254 of 256 |
| | 16,000 | prose | +0.05% | 0.00023 | +0.24% | 0.00128 | 252 of 256 |
| Gemma 3 4B Q4_K_M | 6,000 | code | -0.32% | 0.00043 | +0.50% | 0.00529 | 250 of 256 |
| | 6,000 | prose | -0.44% | 0.00036 | -1.52% | 0.00411 | 250 of 256 |
| Qwen3.5-9B Q4_K_M | 6,000 | code | +0.05% | 0.00004 | +0.63% | 0.00178 | 253 of 256 |
| | 6,000 | prose | -0.06% | 0.00004 | -0.22% | 0.00209 | 252 of 256 |

`q8q4` stays within the limit, but its divergence is about 4 to 50 times that of
Q8. A lower perplexity in one row is noise, not a gain. The test does not
measure recall of single facts from long prompts.

To repeat a row:

```sh
GOAI_TEST_KV_QUALITY_GGUF=model.gguf GOAI_TEST_KV_QUALITY_CONTEXT=6000 \
  go test ./nlp/gpu -run TestMetalPagedKVQuality -v
```

### Formats that were not adopted

A simulation rounded keys and values in the append kernel and stored the
result in Q8 pages. Qwen3-8B, 6,000 prompt tokens, KL for code and prose:

| Keys | Values | KL code | KL prose |
|---|---|---:|---:|
| Q8 | 4 bits, symmetric | 0.0039 | 0.0050 |
| Q8 | 4 bits, symmetric, best of eight scales | 0.0038 | 0.0054 |
| Q8 | 4 bits, Hadamard transform and best scale | 0.0023 | 0.0032 |
| Q8 | 4 bits, minimum and step (adopted) | 0.0015 | 0.0035 |
| Q8 | 6 bits, symmetric | 0.0005 | 0.0009 |
| 4 bits, best scale | 4 bits, best scale | 0.058 | 0.126 |
| 4 bits, Hadamard | 4 bits, Hadamard | 0.020 | 0.046 |

Four-bit keys exceed the limit with both encodings, so there is no such mode.
The Hadamard transform needs an inverse on every read and was no better than a
minimum per block.

## Speed

Qwen3-8B Q4_K_M, no speculation, interleaved server launches. Decode in tokens
per second summed over the streams while all of them were decoding, two
launches per format:

| Streams × prompt words | `f16` | `q8` | `q8q4` |
|---|---:|---:|---:|
| 1 × 500 | 32.8, 33.7 | 34.3, 34.3 | 34.3, 34.3 |
| 2 × 500 | 46.1, 46.7 | 47.4, 47.4 | 47.3, 47.5 |
| 1 × 6,000 | 28.8, 28.8 | 28.6, 28.6 | 28.5, 28.6 |
| 4 × 2,500 | 77.7, 77.8 | 77.4, 77.6 | 77.3, 77.4 |

Prompt tokens per second, medians of three launches:

| Prompt words | `f16` | `q8` | `q8q4` |
|---:|---:|---:|---:|
| 500 | 337 | 340 | 340 |
| 6,000 | 291 | 290 | 289 |

Q8 and `q8q4` are equally fast within 0.3%. Reading fewer bytes does not make
either clearly faster than binary16, whose attention also has a kernel that
serves two query heads per read. An earlier session measured Q8 up to 4%
faster than binary16 for 500-word prompts. Choose the format by capacity, not
speed.
