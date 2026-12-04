# Projection workers during ordinary long-cache CPU attention

CPUQ8K can park idle matrix projection helpers before delegating long single-query attention to the ordinary CPU backend. The hint affects polling helpers. A projection publishes work to its assigned helpers normally, including after a park. A short sliding window is assessed by its visible length. Active and saturated projection traffic keep the established polling policy.

## Long-cache trained decoding

Each row measures 16-token teacher-forced windows of TinyLlama Q4_K_M decoding. The ordinary arm explicitly routes attention to the CPU backend. The current arm uses the resident CPUQ8K provider, which runs the same CPU attention arithmetic. The control and current arms returned identical vocabulary bits in every comparison. CPU time is total process user and system time per token. M2 Pro used six campaigns and Linux used four. Each process used three contiguous windows per prefix.

| Processor | Workers | Prefix | Ordinary tokens/s | Current tokens/s | Change | Ordinary CPU ms/token | Current CPU ms/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 1 | 32 | 58.52 | 58.48 | -0.1% | 17.83 | 17.86 |
| Apple M2 Pro | 1 | 128 | 53.83 | 53.88 | +0.1% | 19.35 | 19.34 |
| Apple M2 Pro | 1 | 512 | 40.93 | 41.02 | +0.2% | 25.45 | 25.38 |
| Apple M2 Pro | 1 | 1024 | 30.86 | 31.24 | +1.2% | 33.66 | 33.34 |
| Apple M2 Pro | 4 | 32 | 130.97 | 129.53 | -1.1% | 31.30 | 31.66 |
| Apple M2 Pro | 4 | 128 | 120.64 | 120.44 | -0.2% | 35.17 | 35.25 |
| Apple M2 Pro | 4 | 512 | 100.87 | 100.96 | +0.1% | 46.22 | 37.86 |
| Apple M2 Pro | 4 | 1024 | 72.77 | 82.02 | +12.7% | 70.02 | 47.16 |
| Apple M2 Pro | 8 | 32 | 134.76 | 132.75 | -1.5% | 30.17 | 30.92 |
| Apple M2 Pro | 8 | 128 | 120.56 | 116.23 | -3.6% | 35.68 | 36.74 |
| Apple M2 Pro | 8 | 512 | 93.17 | 106.81 | +14.6% | 51.79 | 38.22 |
| Apple M2 Pro | 8 | 1024 | 74.84 | 89.77 | +20.0% | 71.39 | 53.47 |
| Apple M2 Pro | 12 | 32 | 130.86 | 132.64 | +1.4% | 31.43 | 30.91 |
| Apple M2 Pro | 12 | 128 | 120.12 | 120.76 | +0.5% | 35.79 | 35.63 |
| Apple M2 Pro | 12 | 512 | 93.45 | 105.04 | +12.4% | 52.36 | 38.71 |
| Apple M2 Pro | 12 | 1024 | 74.06 | 89.08 | +20.3% | 72.37 | 53.59 |
| AMD EPYC 9V74 80-Core Processor | 4 | 32 | 40.40 | 39.97 | -1.1% | 96.88 | 98.52 |
| AMD EPYC 9V74 80-Core Processor | 4 | 128 | 35.78 | 34.23 | -4.3% | 111.30 | 114.01 |
| AMD EPYC 9V74 80-Core Processor | 4 | 512 | 23.07 | 25.32 | +9.8% | 140.69 | 121.24 |
| AMD EPYC 9V74 80-Core Processor | 4 | 1024 | 19.32 | 22.38 | +15.8% | 159.35 | 145.20 |
| Neoverse-N2 | 4 | 32 | 56.27 | 57.95 | +3.0% | 70.27 | 68.20 |
| Neoverse-N2 | 4 | 128 | 46.58 | 47.04 | +1.0% | 84.70 | 83.98 |
| Neoverse-N2 | 4 | 512 | 21.65 | 26.22 | +21.1% | 136.64 | 108.23 |
| Neoverse-N2 | 4 | 1024 | 19.14 | 22.51 | +17.6% | 152.57 | 127.30 |

[All long-cache samples](long-samples.csv) · [Paired medians and wins](long-summary.csv)

## Independent concurrent requests

The two builds share weights across requests and maintain independent caches. Four campaigns alternate fresh processes. Long-cache runs prefill 512 tokens independently per stream and use one timed window per campaign. The comparison also checks every vocabulary element of a 32-token trace per stream at the requested prefix. [Throughput and CPU time per token](concurrent-summary.csv) · [Raw samples and trace hashes](concurrent-samples.csv)

In a separate before-and-after test through the default CPUQ8K dispatch, an eight-worker M2 Pro single request after 1,024 cached tokens went from 74.95 to 89.27 tokens/s and from 71.06 to 53.40 CPU ms/token. After a 512-token prefix, aggregate rates went from 121.53 to 138.18 tokens/s for two streams and from 150.92 to 154.71 for four streams. [All concurrency comparisons](concurrent-summary.csv) · [Post-request idle CPU measurements](idle-samples.csv)

### Four streams with a four-worker limit

On M2 Pro, the initial four-campaign sample at a 512-token prefix measured 134.69 tokens/s for the previous revision and 125.38 for the current one. A separate six-campaign repeat yielded 132.64 and 135.80 respectively. Its third arm used a cached CPU context and nonblocking hint locks and measured 134.80 tokens/s. The two comparisons differ in direction. The cached-context experiment removed one Go allocation per public attention call, while the shipped version preserves the caller’s context when delegating to the CPU backend. In a separate same-binary test, the released parking policy reached 137.41 tokens/s against 131.53 with hints disabled. Waiting for additional quiet calls after recent overlap reached 133.27, and waiting after a majority of CPU slots had been occupied reached 131.77. All shared-weight stream traces matched. [Repeat with per-process CPU time](four-stream-repeat.csv) · [Burst policy measurements](four-worker-contention.csv)

## Matched llama.cpp controls

At the two short prefixes, CPUQ8K keeps its warm projection policy. A single-worker run also provides a control because it executes each projection on the caller. Differences there include process-to-process variation. The short-cache control rotates previous GoAI, current GoAI and llama.cpp through six launch orders and measures three 16-token windows per prefix. The long-cache comparison uses the same GGUF, token IDs, cache positions, float32 K/V precision and complete host vocabulary outputs. [Short cache medians](short-summary.csv) · [Short samples](short-samples.csv) · [Long cache medians](incumbent-summary.csv) · [Long samples](incumbent-samples.csv) · [Per-prompt accuracy](quality.csv)

## Reproduction

Go 1.27.4, cgo, `GOEXPERIMENT=simd`, `-tags 'q8k blas'`, and llama.cpp v1.1.0 b12774. Previous commit `908d53f7bbcd3edd9eb5684eb8dd45e350fd2a23`, current `a987892ff29e76f0184ac2ccaf06633da6f620f3`. Model SHA-256 `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`. M2 Pro ran macOS 27.0.1 with 32 GiB. [Native qualifications](https://github.com/jxsl13/goai/actions/runs/47314212429) · [Linux x86 host](x86.txt) · [Linux Arm host](arm.txt) · [Workflow](../../../../../.github/workflows/bench-quant-cpu-decode.yml)
