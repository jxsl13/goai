# Multi-worker CPUQ8K decoding

CPUQ8K now passes a large projection to a bounded group of native workers in one cgo call. Each worker writes independent four-row tiles, preserving the arithmetic used for each output. At limit one the caller runs the serial kernel. The GoAI binaries and llama.cpp receive identical token IDs, Q4_K_M weights, float32 K/V and synchronization boundaries.

| Host | Worker limit | Prefix | Previous GoAI tokens/s | Current GoAI tokens/s | llama.cpp tokens/s | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 1 | 0 | 57.08 | 57.06 | 50.61 | -0.0% |
| Apple M2 Pro | 1 | 16 | 55.83 | 55.74 | 50.09 | -0.2% |
| Apple M2 Pro | 2 | 0 | 71.92 | 105.88 | 80.62 | +47.2% |
| Apple M2 Pro | 2 | 16 | 69.82 | 100.75 | 80.12 | +44.3% |
| Apple M2 Pro | 4 | 0 | 70.86 | 139.59 | 95.27 | +97.0% |
| Apple M2 Pro | 4 | 16 | 68.68 | 131.01 | 94.02 | +90.8% |
| Apple M2 Pro | 8 | 0 | 86.42 | 139.54 | 141.95 | +61.5% |
| Apple M2 Pro | 8 | 16 | 83.06 | 129.81 | 144.18 | +56.3% |
| Apple M2 Pro | 12 | 0 | 85.79 | 139.49 | 133.82 | +62.6% |
| Apple M2 Pro | 12 | 16 | 82.65 | 131.06 | 134.43 | +58.6% |
| Intel(R) Xeon(R) 6975P-C | 1 | 0 | 9.26 | 9.25 | 15.05 | -0.1% |
| Intel(R) Xeon(R) 6975P-C | 1 | 16 | 9.22 | 9.17 | 15.06 | -0.6% |
| Intel(R) Xeon(R) 6975P-C | 4 | 0 | 22.36 | 23.81 | 33.50 | +6.5% |
| Intel(R) Xeon(R) 6975P-C | 4 | 16 | 21.88 | 22.94 | 33.54 | +4.8% |
| Neoverse-N2 | 1 | 0 | 18.64 | 18.67 | 14.73 | +0.2% |
| Neoverse-N2 | 1 | 16 | 18.36 | 18.37 | 14.63 | +0.1% |
| Neoverse-N2 | 4 | 0 | 41.98 | 64.10 | 51.79 | +52.7% |
| Neoverse-N2 | 4 | 16 | 41.72 | 60.67 | 51.37 | +45.4% |

GoAI led all six four-worker campaigns against llama.cpp on M2 Pro and Neoverse-N2 at both prefix lengths. The Xeon four-worker medians improved by 4.9% to 6.5%, with llama.cpp still faster. The M2 Pro eight-worker medians remained below llama.cpp.

## Independent requests

Concurrent requests share model weights and use separate caches and shifted token streams. The table gives aggregate throughput from empty caches. CPU time adds user and system time across the entire process and divides by the total tokens. The separate concurrent harness includes a common start signal and waits for every request. Its timings have their own process warmup and are comparable within that experiment.

| Host | Worker limit | Requests | Previous tokens/s | Current tokens/s | Previous CPU ms/token | Current CPU ms/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 4 | 1 | 70.73 | 139.54 | 43.49 | 28.70 |
| Apple M2 Pro | 4 | 2 | 123.89 | 139.36 | 25.25 | 28.97 |
| Apple M2 Pro | 4 | 4 | 182.06 | 184.97 | 21.90 | 21.63 |
| Apple M2 Pro | 8 | 1 | 86.36 | 139.58 | 42.31 | 28.71 |
| Apple M2 Pro | 8 | 2 | 117.39 | 181.24 | 37.53 | 44.04 |
| Apple M2 Pro | 8 | 4 | 157.97 | 181.55 | 41.06 | 44.26 |
| Intel(R) Xeon(R) 6975P-C | 4 | 1 | 22.37 | 23.89 | 154.51 | 165.20 |
| Intel(R) Xeon(R) 6975P-C | 4 | 2 | 20.69 | 23.86 | 145.75 | 159.53 |
| Intel(R) Xeon(R) 6975P-C | 4 | 4 | 24.94 | 25.00 | 149.71 | 149.11 |
| Neoverse-N2 | 4 | 1 | 49.45 | 63.94 | 58.11 | 62.16 |
| Neoverse-N2 | 4 | 2 | 54.42 | 59.34 | 55.15 | 61.94 |
| Neoverse-N2 | 4 | 4 | 70.06 | 69.24 | 50.06 | 50.33 |

On M2 Pro, macOS reports eight performance cores, with four cores per performance L2 cache. One native projection group uses up to four workers there. At higher limits independent requests can borrow spare helpers. Native calls share the available CPU budget. When overlapping callers reach the limit, GoAI uses the ordinary Go row scheduler until an unshared projection drains the busy period. Linux uses the process worker limit as its upper bound.

At an eight-worker limit, aggregate M2 Pro throughput for two requests from empty caches rose from 117.39 to 181.24 tokens/s, with CPU cost increasing from 37.53 to 44.04 ms per token. On Neoverse-N2, four concurrent requests at a four-worker limit fell from 70.06 to 69.24 tokens/s from empty caches and from 69.11 to 68.56 after 16 tokens. The full samples retain both favorable and unfavorable cases.

The worker idle poll is bounded to 400 µs. Each fresh process also samples CPU use in two consecutive 100 ms idle windows after decoding. The first includes the transition to idle. The second measures the parked process. Explicitly closing the last weight joins and releases all native helper threads. [CPU and wall-time samples](concurrent.csv) · [Both prefix lengths](concurrent-summary.csv) · [Idle windows](idle.csv)

## Verification and reproduction

Both GoAI builds produced byte-identical full vocabulary logits in every timed campaign and on the additional arithmetic, German and programming prompts. The concurrent driver checks a digest of every request's complete 32-position trace. The native stress test exercises publication, parking, completion and destruction, including delayed workers and simultaneous native submissions. The Go tests cover shared handles, independent readers, thread-limit changes and idempotent close. [Prompt checks](quality.csv)

- Go 1.27.4, cgo, `GOEXPERIMENT=simd`, `-tags q8k`, baseline `3f7ad2ce6f7a78a265d71026c20641c3603819e5`, measured revision `8388209b5388c7f14ea4fc38d49cb847fe634ec9`. llama.cpp v1.1.0 b12774 uses the official CPU libraries. The shared TinyLlama model SHA-256 is `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`.
- Six fresh-process campaigns rotate and reverse the two GoAI binaries and llama.cpp. Each timed prefix has an untimed warmup and three samples of 16 teacher-forced single-token calls. Concurrent comparisons use four fresh-process campaigns alternating GoAI revisions, three samples per prefix, and 16 calls per request. Rates use the median of campaign-median durations. [All 972 single-request samples](samples.csv) · [Summary and campaign wins](summary.csv)
- M2 Pro ran macOS 27.0.1 with 32 GiB. GitHub-hosted Linux runners exposed four logical CPUs. [Native comparison run](https://github.com/jxsl13/goai/actions/runs/47219702644) · [Linux x86-64 environment](amd64.txt) · [Linux arm64 environment](arm64.txt)
- The workflow builds both revisions with the same Go worker and verifies release library and model checksums. On macOS, compile the C++ worker against the b12774 arm64 libraries. [Reproduction workflow](../../../../../.github/workflows/bench-quant-cpu-decode.yml) · [Independent request driver](../../../../../testdata/quant_cpu_decode/concurrent.py)
