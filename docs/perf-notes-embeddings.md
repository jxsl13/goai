# Metal embeddings

GoAI and llama.cpp b13171 ran on the M2 Pro with the same GGUF files.
GoAI used Go 1.27.5. Each model embedded 100 sentences. All vectors met
the 0.999 cosine floor.

| Checkpoint | Minimum cosine |
| --- | ---: |
| Qwen3-Embedding-0.6B-f16.gguf | 0.999999598 |
| bge-large-en-v1.5-f16.gguf | 0.999989628 |
| bge-small-en-v1.5-f16.gguf | 0.999999048 |
| mxbai-embed-large-v1-f16.gguf | 0.999990549 |

## Ingestion throughput

The M2 Pro embedded 10,000 passages per engine with
mxbai-embed-large-v1-f16.gguf. Each passage contained 256 tokens.
The client alternated engine order across ten blocks of 1,000 passages
and sent four passages per HTTP request. The total rates include client,
HTTP, and Base64 encoding time.

| Engine | Passages/s | Input tok/s |
| --- | ---: | ---: |
| GoAI | 26.47 | 6776.7 |
| llama.cpp b13171 | 24.83 | 6356.1 |

The first long GoAI test disconnected after eight completed blocks.
A monitored reproduction grew from about 355 MiB RSS to 9.9 GiB by
passage 800. Each Metal encoder forward now releases transient Objective-C
objects in its own autorelease pool. A 2,400-passage check stabilized near
438 MiB RSS after warmup. The paired run above completed all ten blocks.

The endpoint is POST /v1/embeddings with llama.go --embedding --model FILE.
Issue [#1905](https://github.com/jxsl13/goai/issues/1905) tracks the workload.

## EmbeddingGemma on M2 Pro, December 16, 2026

Go 1.27.5 and llama.cpp b13358 (08c00f2be) served the same
`embeddinggemma-300M-qat-Q4_0.gguf` with Metal, one slot and a
2,048-token context and batch. The loopback client posted token IDs to
`/v1/embeddings` and requested float output. Each process warmed all
four lengths once, then repeated the sequence three times. The second
pass reversed server order. All launches followed three GPU utilization
samples below 5%.

| Input tokens | GoAI median | llama.cpp median | Minimum cosine |
| ---: | ---: | ---: | ---: |
| 4 | 4.89 ms | 6.05 ms | 0.99999999 |
| 256 | 20.96 ms | 20.79 ms | 0.99999922 |
| 513 | 46.06 ms | 43.47 ms | 0.99999977 |
| 1,200 | 88.18 ms | 93.45 ms | 0.99999984 |

Each median covers six requests. All returned 768 values and matching
token counts. These timings exclude first-use shader compilation. The
intermediate lengths still favor llama.cpp. A separate CPU run with
`-ngl 0` took 1,567 ms median at 1,200 tokens.

The encoder uses full bidirectional attention on global layers and an
inclusive 256-token radius on local layers. On M2, the tiled kernel skips
key tiles outside the band and stages wide heads in half precision.
Products and softmax use float32. Repeating a 256-token input 321 times
produced identical vectors. Sampled resident memory was 251 MiB after
41 requests and 257 MiB after 321.

### Fused normalization and intermediate attention tiles

A follow-up on the same M2 Pro, Go 1.27.5 and EmbeddingGemma Q4_0
checkpoint compared llama.cpp b13358, GoAI at 364c9fc78 and the revised
encoder. Each process warmed up once per length and then ran four
rounds. The second pass reversed process order. The table shows median
loopback HTTP times over eight requests per length and engine.

| Tokens | GoAI 364c9fc78 | GoAI revised | llama.cpp b13358 |
| ---: | ---: | ---: | ---: |
| 4 | 4.63 ms | 4.18 ms | 5.84 ms |
| 256 | 20.84 ms | 19.94 ms | 20.84 ms |
| 513 | 46.05 ms | 41.23 ms | 43.64 ms |
| 1,200 | 87.73 ms | 84.72 ms | 93.88 ms |

The encoder normalizes and rotates Q and K in one dispatch. A second
kernel combines output normalization, residual addition and the following
input normalization. The last layer supplies the final output gain.
Unsupported devices and shapes use the separate operations.

A 28-length sweep compared 32- and 64-row attention tiles. The smaller
tiles helped at the measured lengths from 352 through 576 but cost 8%
at 256. The M2 Pro path uses 32-row tiles for six to nine 64-row blocks
with three 256-wide heads. Tests cover both sides of the thresholds.

Cosine similarity to llama.cpp exceeded 0.999999 for all four token-ID
inputs. Another 24 inputs covering English, German, French, Japanese and
Go source had matching token counts and a minimum cosine of 0.99999956.
These measurements cover warmed single-input requests on one device.
