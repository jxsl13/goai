# Lossless compact CPU projection weights

GoAI CPUQ8K keeps all six bits of each Q6_K weight in a four-row interleave on Arm dot-product and x86 AVX-512 VNNI/VL/BW CPUs. The Q4_K minimum correction also uses integer dot products. The AVX2 fallback uses the preceding expanded layout. Both GoAI revisions use the same signed Q8_K activations and float32 KV caches.

| Host | Worker limit | Prefix | Previous GoAI tokens/s | Current GoAI tokens/s | llama.cpp tokens/s | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 1 | 0 | 56.90 | 60.59 | 50.51 | +6.5% |
| Apple M2 Pro | 1 | 16 | 55.61 | 58.80 | 50.05 | +5.7% |
| Apple M2 Pro | 2 | 0 | 105.42 | 115.91 | 80.57 | +9.9% |
| Apple M2 Pro | 2 | 16 | 100.25 | 110.38 | 80.09 | +10.1% |
| Apple M2 Pro | 4 | 0 | 139.85 | 148.41 | 94.54 | +6.1% |
| Apple M2 Pro | 4 | 16 | 131.10 | 138.89 | 94.16 | +5.9% |
| Apple M2 Pro | 8 | 0 | 139.43 | 148.18 | 141.68 | +6.3% |
| Apple M2 Pro | 8 | 16 | 131.58 | 138.81 | 144.49 | +5.5% |
| Apple M2 Pro | 12 | 0 | 139.82 | 148.45 | 134.25 | +6.2% |
| Apple M2 Pro | 12 | 16 | 131.24 | 139.28 | 134.63 | +6.1% |
| AMD EPYC 9V74 80-Core Processor | 1 | 0 | 21.44 | 30.81 | 31.13 | +43.7% |
| AMD EPYC 9V74 80-Core Processor | 1 | 16 | 20.87 | 28.92 | 31.41 | +38.6% |
| AMD EPYC 9V74 80-Core Processor | 4 | 0 | 39.18 | 44.95 | 50.37 | +14.7% |
| AMD EPYC 9V74 80-Core Processor | 4 | 16 | 36.88 | 43.20 | 49.88 | +17.2% |
| Neoverse-N2 | 1 | 0 | 18.82 | 19.94 | 14.72 | +5.9% |
| Neoverse-N2 | 1 | 16 | 18.30 | 19.64 | 14.51 | +7.3% |
| Neoverse-N2 | 4 | 0 | 60.74 | 65.22 | 50.13 | +7.4% |
| Neoverse-N2 | 4 | 16 | 59.31 | 61.06 | 49.78 | +3.0% |

GoAI led nine of the ten M2 Pro workload medians against llama.cpp, with 54 wins in 60 paired campaigns. The eight-worker case following a 16-token prefix was the remaining loss. GoAI led both worker counts and prefix lengths on Neoverse-N2. AMD EPYC 9V74 improved in all four cases, but llama.cpp remained ahead.

## Representation and memory

The 181,760 Q6_K tiles in TinyLlama's resident projections require 840 bytes each with the compact layout, down from 1,096. The 828,416 Q4_K tiles require 592 bytes each. This reduces the prepared projections from 657.68 to 613.31 MiB, saving 44.375 MiB. The counts cover the quantized attention, feed-forward and output projections. [Tiles by projection shape](projection-tiles.csv)

On M2 Pro with eight workers, median whole-process peak footprint was 2.010 GiB for the preceding backend and 1.966 GiB for the new backend. These fresh-process measurements include model loading and preparation. [Peak memory samples](memory.csv)

## Numerical checks and reproduction

- Go 1.27.4 with cgo, `GOEXPERIMENT=simd` and `-tags q8k`. Baseline `0cf362dacfeb4d3775fd3febc661bddea8234a09`, current `88583fb1bc1f06cae4e42847b06c7c4a15dde23b`. Both runtimes and llama.cpp v1.1.0 b12774 used the same TinyLlama Q4_K_M weights, input positions and host logits. Model SHA-256 `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`.
- All GoAI logits matched byte for byte in the timed runs and the additional arithmetic, German and programming prompts. Independent request traces also retained identical SHA-256 digests. Native tests exercise extreme signed dot products, signed-byte subgroup sums, and exact reconstruction of every original GGUF byte. The x86 lane also tests the AVX2 fallback with VNNI disabled. [Per-prompt agreement](quality.csv)
- Six fresh-process campaigns rotate and reverse the three engines. Each timed prefix has an untimed warmup and three samples of 16 teacher-forced single-token calls. Each token rate is 16 divided by the median of campaign-median durations in seconds. [All 972 observations](samples.csv) · [Per-case summaries and campaign wins](summary.csv)
- Concurrent requests share weights and use separate caches. Four fresh-process campaigns alternate the two GoAI builds. The results include CPU time per token and two 100 ms idle windows. [Concurrent throughput summaries](concurrent-summary.csv) · [All concurrent observations](concurrent.csv) · [Idle windows](idle.csv)
- M2 Pro ran macOS 27.0.1 with 32 GiB. GitHub-hosted Linux runners exposed four logical CPUs. [Native comparison run](https://github.com/jxsl13/goai/actions/runs/47227393578) · [Linux x86-64 environment](amd64.txt) · [Linux Arm environment](arm64.txt) · [Reproduction workflow](../../../../../.github/workflows/bench-quant-cpu-decode.yml)
