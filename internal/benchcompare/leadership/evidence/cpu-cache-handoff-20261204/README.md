# Trained CPU decoding with routed and append-only attention

At 1,024 cached tokens and eight M2 Pro workers, the ordinary BLAS route decoded 99.63 tokens/s, the append-only decoder decoded 107.07, and llama.cpp v1.1.1 decoded 104.48. The append-only decoder finished ahead of llama.cpp in 7 of eight launch orders. Both GoAI BLAS paths returned byte-identical float32 vocabulary logits. [Medians by host and prefix](session-timings.csv) · [Raw timings](session-samples.csv)

## TinyLlama Q4_K_M decoding

Both implementations cycle through the same fixed 32 token IDs using the same model and stream positions. Each timing window advances 16 tokens and retains the complete host vocabulary logits. The M2 Pro comparison below uses eight workers. The last column counts launch orders in which the append-only decoder beat llama.cpp. Rates are tokens per second.

| Prefix | GoAI BLAS | GoAI append-only | llama.cpp | Faster orders |
| --- | ---: | ---: | ---: | ---: |
| 32 | 132.21 | 126.49 | 142.83 | 0/8 |
| 128 | 119.65 | 125.62 | 139.96 | 1/8 |
| 512 | 109.90 | 115.69 | 118.48 | 1/8 |
| 1024 | 99.63 | 107.07 | 104.48 | 7/8 |

In this initial eight-worker M2 Pro campaign, llama.cpp led at the 32-, 128- and 512-token prefixes. At the 32-token prefix the ordinary Go decoder also led the append-only decoder.

Rates below use the 1,024-token prefix. The final column counts the four tested prefixes on which append-only Go had the higher median throughput than llama.cpp. Each comparison uses the same host and worker budget for both engines.

| Host | Workers | BLAS tokens/s | Append-only tokens/s | llama.cpp tokens/s | Prefixes led |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 1 | 45.83 | 48.55 | 29.19 | 4/4 |
| Apple M2 Pro | 4 | 99.56 | 106.17 | 76.15 | 4/4 |
| Apple M2 Pro | 8 | 99.63 | 107.07 | 104.48 | 1/4 |
| Apple M2 Pro | 12 | 99.67 | 104.12 | 77.19 | 2/4 |
| EPYC 7763 | 1 | 11.08 | 13.03 | 11.40 | 2/4 |
| EPYC 7763 | 4 | 17.03 | 20.35 | 27.66 | 0/4 |
| Neoverse-N2 | 1 | 13.02 | 14.81 | 10.18 | 4/4 |
| Neoverse-N2 | 4 | 22.25 | 26.42 | 32.61 | 2/4 |

Two earlier Linux runs completed the same four-engine timing step before their workflows were superseded. These measurements provide an additional x86 CPU model or an independent scheduling sample, depending on the assigned runner. Each row below uses only results collected on the same host and revision. [Arm timing run](https://github.com/jxsl13/goai/actions/runs/47392853966) · [x86 timing run](https://github.com/jxsl13/goai/actions/runs/47395607262)

| Host | Workers | BLAS tokens/s | Append-only tokens/s | llama.cpp tokens/s | Prefixes led |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neoverse-N2 | 1 | 11.79 | 13.38 | 10.18 | 4/4 |
| Neoverse-N2 | 4 | 21.34 | 25.53 | 33.39 | 2/4 |
| INTEL(R) XEON(R) PLATINUM 8573C | 1 | 9.04 | 9.62 | 9.80 | 0/4 |
| INTEL(R) XEON(R) PLATINUM 8573C | 4 | 18.87 | 19.16 | 23.82 | 0/4 |

## Combined runtime on M2 Pro

A second eight-worker comparison ran the append-only decoder together with the decision-tree, Apple Silicon prompt-attention, caller-owned-output and numerical-test changes. Both Go BLAS paths again returned identical vocabulary bytes. These timings use a fresh set of eight launch orders. [Combined source tree, component revisions and binary hashes](session-combined-m2-host.txt)

| Prefix | GoAI BLAS tokens/s | GoAI append-only tokens/s | llama.cpp tokens/s | Faster orders |
| --- | ---: | ---: | ---: | ---: |
| 32 | 132.35 | 132.66 | 142.81 | 1/8 |
| 128 | 117.72 | 127.04 | 139.71 | 0/8 |
| 512 | 109.74 | 119.00 | 118.52 | 6/8 |
| 1024 | 99.89 | 107.53 | 105.15 | 6/8 |

The 512-token ranking changed between campaigns. The initial medians were 115.69 tokens/s for append-only Go and 118.48 for C++. The repeat measured 119.00 and 118.52. Both campaigns favored Go at 1,024 tokens and llama.cpp at 32 and 128.

## Yielding projection workers

A CPUQ8K context can yield idle projection workers before another host backend begins a large single-query attention operation. The condition accounts for the visible key count and the query width. A preceding comparison measured this change before introducing persistent packed data. The C++ release was refreshed to v1.1.1, build b12977, at commit 1579b025. [Matched revision timings](timings.csv) · [Samples and process CPU time](samples.csv) · [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1)

| Host | Workers | Earlier tokens/s | Yielding tokens/s | Earlier CPU time/wall | Yielding CPU time/wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 1 | 45.92 | 45.96 | 1.07 | 1.07 |
| Apple M2 Pro | 4 | 93.73 | 101.00 | 4.68 | 3.81 |
| Apple M2 Pro | 8 | 94.60 | 100.97 | 4.71 | 3.83 |
| Apple M2 Pro | 12 | 94.99 | 100.68 | 4.70 | 3.83 |
| EPYC 9V74 | 4 | 18.57 | 21.02 | 3.13 | 3.23 |
| Neoverse-N2 | 4 | 19.71 | 22.29 | 2.90 | 2.94 |

The CPU time/wall ratio measures process user plus system time divided by wall time over each window. Concurrent request behavior was measured independently, with requests sharing weights and maintaining independent KV histories. [Earlier concurrent stream comparison](concurrent.csv)

## Cache ownership and memory

QuantLlama.NewDecoder binds a context to a single sequence. The returned function owns the float32 prefix and advances its position after successful calls. When attention is routed to native BLAS, each layer can keep private head-major float64 K/V arrays. New values are widened on append and checked for finiteness. A sliding window permits discarded packed rows to be rebuilt from the ordinary saved prefix. A failed layer rolls back the ordinary cache and recreates the prepared kernels.

```go
// Register the requested backends and select CPUQ8K before the first projection.
backend.SetPreference(backend.CPUQ8K, backend.CPU)
ctx := backend.NewContext().WithOpBackend(backend.OpMHA, backend.BLAS)
next := model.NewDecoder(ctx)
logits, err := next(tokenID)
```

Ordinary DecodeStep continues to honor caller-owned mutable K/V tensors. The optional prepared kernel requires unchanged prior rows. Create a separate decoder for each sequence. These decoders can share the model. Recording contexts use the ordinary attention implementation. [Model entry point](../../../../../nlp/quant_llama_decode.go) · [Prepared BLAS cache](../../../../../backend/blas/attention_cache.go)

Live Go heap was sampled after garbage collection in a separate run. These figures include model weights and all live Go allocations. Memory runs are excluded from throughput.

| Host | Cached rows | Ordinary MiB | Append-only MiB | Change MiB |
| --- | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 48 | 1559.6 | 1565.2 | +5.5 |
| Apple M2 Pro | 144 | 1563.2 | 1585.2 | +22.0 |
| Apple M2 Pro | 528 | 1585.5 | 1650.2 | +64.6 |
| Apple M2 Pro | 1040 | 1613.1 | 1711.0 | +98.0 |
| EPYC 7763 | 48 | 1604.0 | 1609.5 | +5.5 |
| EPYC 7763 | 144 | 1607.5 | 1629.6 | +22.1 |
| EPYC 7763 | 528 | 1630.2 | 1694.5 | +64.4 |
| EPYC 7763 | 1040 | 1658.3 | 1755.4 | +97.1 |
| Neoverse-N2 | 48 | 1559.6 | 1559.6 | +0.0 |
| Neoverse-N2 | 144 | 1563.1 | 1585.2 | +22.1 |
| Neoverse-N2 | 528 | 1585.8 | 1650.1 | +64.3 |
| Neoverse-N2 | 1040 | 1613.6 | 1711.0 | +97.4 |

## Concurrent requests and output quality

The follow-up scheduling policy waits for an uncontended interval after projections overlap. The M2 overlap control compares the preceding routed implementation with the current ordinary decoder. The append-only comparison uses the current implementation for both modes. Each stream has its own cache and shares the model weights. Rates are aggregate tokens per second with 512 tokens already cached.

| Host | Comparison | Streams | Control tokens/s | Candidate tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Apple M2 Pro | Ordinary vs. append-only | 2 | 154.55 | 151.71 |
| Apple M2 Pro | Ordinary vs. append-only | 4 | 161.03 | 163.87 |
| Apple M2 Pro | Earlier vs. current scheduling | 2 | 137.64 | 138.95 |
| Apple M2 Pro | Earlier vs. current scheduling | 4 | 160.44 | 158.74 |
| EPYC 7763 | Ordinary vs. append-only | 2 | 22.61 | 26.03 |
| EPYC 7763 | Ordinary vs. append-only | 4 | 31.78 | 34.88 |
| Neoverse-N2 | Ordinary vs. append-only | 2 | 34.43 | 38.73 |
| Neoverse-N2 | Ordinary vs. append-only | 4 | 53.12 | 58.55 |

Across the four M2 prompts at eight workers, GoAI and llama.cpp selected the same top token at 384 of 384 scored positions. The lowest observed full-vocabulary cosine was 0.996637.

Each trained run compares all retained vocabulary values. The append-only logits must be byte-identical to the ordinary BLAS logits. The M2 Pro main prompt covers 192 positions and the arithmetic, code and German prompts each cover 64 positions. The concurrent runs independently compare hashes for all retained logits across streams and revisions. Go-to-Go equality is checked on the underlying float32 bits. The C++ worker copies every logit row to host memory before its context reuses the buffer. Its cosine, maximum absolute logit difference and top-token agreement are reported separately. In the raw CSV, each Go timing row carries the shared comparison between ordinary Go backends. [Quality and top-token counts](session-quality.csv) · [Concurrent timings and hashes](session-concurrent.csv) · [Heap measurements](session-memory.csv)

## Reproduction

The checkpoint is TinyLlama-1.1B Q4_K_M, SHA-256 9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0. Source activations and KV values are float32. The append-only decoder stores an additional lossless float64 conversion. llama.cpp uses float32 K/V with all model layers and attention on CPU.

Go 1.27.4 built the trained workers with CGO_ENABLED=1, GOEXPERIMENT=simd and tags q8k and blas. The routing experiment compared 12caccd5 and e2277ee4. The initial M2 append-only comparison used 93fc540f. Revision 27c4ec14 added a test covering the Linux Arm short-group fallback. The Linux qualifications used 0e9ad4d2, which also extended the workflow time allowance. Processor assignments can differ between these experiments. Each host manifest records its exact revisions, build environment and native libraries. [Routing workflow](https://github.com/jxsl13/goai/actions/runs/47379593717) · [Append-only workflow](https://github.com/jxsl13/goai/actions/runs/47412978181) · [Launch commands](../../../../../.github/workflows/bench-quant-cpu-decode.yml)

The primary three-engine runs use all six launch orders. The primary four-engine runs use two Williams squares covering every launch position and adjacent engine pair twice. Each fresh process reports three separate 16-token timing windows at each prefix. The main throughput results pool 18 or 24 observations per engine and prefix. The additional prompt checks use one launch order and one 16-token window per prefix. [Original 32-token input hashes](fixtures.csv) · [Session fixture hashes](session-fixtures.csv) · [Comparison harness](../../../../../testdata/quant_cpu_decode/attention.py)
