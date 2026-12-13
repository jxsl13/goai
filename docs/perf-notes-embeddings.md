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
