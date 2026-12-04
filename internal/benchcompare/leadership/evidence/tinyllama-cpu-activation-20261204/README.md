# Activation preparation for CPUQ8K

A resident Q4_K or Q6_K projection now reuses a temporary activation buffer. Each concurrent call keeps its own buffer until the native workers finish. Four independent minimum and maximum reductions on Arm shorten the dependency chain for each group of 256 activation values. The first signed peak, rounding rule, quantized bytes and subgroup sums retain their previous definitions.

## Trained TinyLlama Q4_K_M decoding

Rates are tokens per second for 16 teacher-forced tokens. Each of six fresh-process campaigns rotates engine order, excludes a warmup and takes three samples per prefix. The table converts the median of campaign-median durations into throughput. [Every timing observation](samples.csv) · [Speedups and paired wins](summary.csv)

| Processor | Workers | Prefix tokens | Previous GoAI | Current GoAI | llama.cpp | Wins vs llama.cpp out of 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 1 | 0 | 60.82 | 61.15 | 50.47 | 6 |
| Apple M2 Pro | 1 | 16 | 60.02 | 60.44 | 50.05 | 6 |
| Apple M2 Pro | 2 | 0 | 118.13 | 118.89 | 80.62 | 6 |
| Apple M2 Pro | 2 | 16 | 114.20 | 115.20 | 80.13 | 6 |
| Apple M2 Pro | 4 | 0 | 151.32 | 153.56 | 93.77 | 6 |
| Apple M2 Pro | 4 | 16 | 145.22 | 147.21 | 95.66 | 6 |
| Apple M2 Pro | 8 | 0 | 151.22 | 152.97 | 144.34 | 6 |
| Apple M2 Pro | 8 | 16 | 144.82 | 146.78 | 144.24 | 6 |
| Apple M2 Pro | 12 | 0 | 151.60 | 153.09 | 134.05 | 6 |
| Apple M2 Pro | 12 | 16 | 144.85 | 146.89 | 134.20 | 6 |
| Intel(R) Xeon(R) 6975P-C | 1 | 0 | 15.86 | 15.71 | 15.49 | 3 |
| Intel(R) Xeon(R) 6975P-C | 1 | 16 | 15.63 | 15.59 | 15.19 | 4 |
| Intel(R) Xeon(R) 6975P-C | 4 | 0 | 38.37 | 38.43 | 34.63 | 6 |
| Intel(R) Xeon(R) 6975P-C | 4 | 16 | 36.95 | 37.21 | 34.09 | 6 |
| Neoverse-N2 | 1 | 0 | 20.00 | 20.15 | 14.79 | 6 |
| Neoverse-N2 | 1 | 16 | 19.78 | 19.85 | 14.64 | 6 |
| Neoverse-N2 | 4 | 0 | 67.25 | 65.46 | 50.69 | 6 |
| Neoverse-N2 | 4 | 16 | 64.64 | 65.03 | 49.94 | 6 |

A separate 24-campaign run on M2 Pro used eight workers and five samples per engine and prefix. This comparison retains slow processes.

| Prefix tokens | Engine | Median tokens/s | 10th percentile | 90th percentile | Paired wins vs llama.cpp |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Previous GoAI | 151.22 | 150.76 | 151.99 | 24 |
| 0 | Current GoAI | 152.87 | 152.23 | 153.68 | 24 |
| 0 | llama.cpp | 144.70 | 139.36 | 144.96 |  |
| 16 | Previous GoAI | 144.83 | 144.34 | 145.59 | 20 |
| 16 | Current GoAI | 146.60 | 146.06 | 147.07 | 24 |
| 16 | llama.cpp | 144.41 | 137.95 | 144.67 |  |

[Extended-run summaries](eight-worker-summary.csv) · [All 720 observations](eight-worker-samples.csv)

Across the ten M2 Pro cases GoAI led llama.cpp in every workload median and every paired campaign. On Neoverse-N2, four-worker throughput from an empty cache fell 2.67% against the previous GoAI build. It still exceeded llama.cpp at 65.46 versus 50.69 tokens/s. On Xeon 6975P-C, single-worker throughput was within 1% of the previous build.

## Allocations, concurrent requests and numerical checks

Twelve public resident-projection benchmarks cover Q4_K and Q6_K, output widths from 4 to 2,048 and input widths from 256 to 8,192. Each matched pair uses the same prepared weights and input. Output allocation and activation preparation are inside the timed interval. Six campaigns alternate the two GoAI revisions, with three calibrated samples per case. Across the three hosts and all tested shapes, the new build saved one allocation and between 288 and 9,472 allocated bytes per projection. [Per-shape time and allocated bytes](projection-summary.csv) · [Raw allocation and timing samples](projection-samples.csv)

Concurrent requests share model weights and use separate caches. Four campaigns alternate the two GoAI builds. [Throughput and CPU time per token](concurrent-summary.csv) · [Raw samples](concurrent.csv) · [Idle windows](idle.csv)

GoAI produced identical complete vocabulary logits to its preceding revision for every timed input and the arithmetic, programming and German prompts. The comparison with llama.cpp reports top-token matches and the minimum cosine over all 32 positions. A scratch-reuse test alternates long and short inputs, nonfinite final blocks and all-zero blocks. [Prompt-level accuracy](quality.csv)

## Reproduction

Go 1.27.4, cgo, `GOEXPERIMENT=simd` and `-tags q8k`. Baseline `ed3ec0fa9e215523be5bf3e90f9275729e225759`, candidate `17260ba2164fedb51c9a75c57e96edd4042943da`. M2 Pro ran macOS 27.0.1 with 32 GiB. GitHub-hosted Linux runners exposed four logical CPUs. llama.cpp v1.1.0 b12774. Model SHA-256 `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`. [Native comparison run](https://github.com/jxsl13/goai/actions/runs/47239006233) · [x86 host](amd64.txt) · [Arm host](arm64.txt) · [Workflow](../../../../../.github/workflows/bench-quant-cpu-decode.yml)
