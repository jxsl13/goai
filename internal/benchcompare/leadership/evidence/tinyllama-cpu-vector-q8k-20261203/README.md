# Vector quantization of CPU activations

The CPUQ8K backend uses NEON or AVX2 to find each block's signed peak, round 256 activations to eight bits, and form the subgroup sums needed for the weight dot products. The previous and current workers both select CPUQ8K. Each sample covers 16 teacher-forced TinyLlama Q4_K_M token steps with float32 KV caches. Higher token rates are faster.

| Host | Workers | Prefix | Previous GoAI tokens/s | Current GoAI tokens/s | llama.cpp tokens/s | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 1 | 0 | 52.59 | 56.72 | 50.47 | +7.8% |
| Apple M2 Pro | 1 | 16 | 51.88 | 55.69 | 50.08 | +7.3% |
| Apple M2 Pro | 8 | 0 | 76.44 | 86.25 | 144.75 | +12.8% |
| Apple M2 Pro | 8 | 16 | 74.01 | 83.42 | 144.62 | +12.7% |
| Apple M2 Pro | 12 | 0 | 76.17 | 85.77 | 134.59 | +12.6% |
| Apple M2 Pro | 12 | 16 | 73.79 | 82.60 | 133.92 | +11.9% |
| Intel(R) Xeon(R) 6975P-C | 1 | 0 | 8.99 | 9.17 | 15.19 | +1.9% |
| Intel(R) Xeon(R) 6975P-C | 1 | 16 | 8.91 | 9.08 | 15.51 | +2.0% |
| Intel(R) Xeon(R) 6975P-C | 4 | 0 | 21.77 | 22.39 | 33.13 | +2.9% |
| Intel(R) Xeon(R) 6975P-C | 4 | 16 | 21.31 | 21.85 | 32.91 | +2.5% |
| Neoverse-N2 | 1 | 0 | 18.09 | 18.38 | 14.57 | +1.6% |
| Neoverse-N2 | 1 | 16 | 17.85 | 18.16 | 14.46 | +1.8% |
| Neoverse-N2 | 4 | 0 | 41.92 | 43.23 | 49.81 | +3.1% |
| Neoverse-N2 | 4 | 16 | 43.12 | 42.73 | 49.85 | -0.9% |

The M2 Pro improvement held in all six campaigns for every worker count and prefix. Xeon 6975P-C medians improved by 1.9% to 2.9%. On Neoverse-N2 the four-worker, 16-token-prefix median fell by 0.9%, with each GoAI revision faster in three of the six paired campaigns. llama.cpp still led the multi-worker comparisons on every host.

## Numerical checks

The comparison checks the full float32 logit arrays from the two GoAI binaries byte for byte before accepting timings. Every timed comparison and each additional prompt passed. The English prose, arithmetic, programming and German prompts each cover 32 positions and 32,000 output logits per position. Agreement against llama.cpp varies by prompt. The scalar-oracle tests separately verify every quantized input byte, scale bit and subgroup sum, including signed-peak ties and exceptional values. [Per-prompt output agreement](quality.csv)

## Reproduction

- Go 1.27.4, cgo, `GOEXPERIMENT=simd`, `-tags q8k`, previous `5caf89f769371987b707e4171e6ffaa7ddfc7d40`, current `73cf602722997345e581f39c31b016ce601327c5`. The two builds and llama.cpp v1.1.0 b12774 use the identical TinyLlama weights and tokens. The model SHA-256 is `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`.
- Six fresh-process campaigns rotate and reverse engine order. For each timed prefix, each engine warms the model and then saves three durations. A table entry is 16 divided by the median of campaign-median durations in seconds. The summary includes campaign wins against the previous backend and llama.cpp. [All 756 observations](samples.csv) · [Per-case summaries](summary.csv)
- M2 Pro ran macOS 27.0.1 with 32 GiB. GitHub-hosted Linux runners exposed four logical CPUs. [Native comparison run](https://github.com/jxsl13/goai/actions/runs/47198716235) · [Linux x86-64 environment](amd64.txt) · [Linux Arm environment](arm64.txt)
- Build both GoAI revisions with the same options. Pass the older worker to `--go`, the newer one to `--q8k`, and select `--compare-q8k-builds`. [Build and verification workflow](../../../../../.github/workflows/bench-quant-cpu-decode.yml) · [Treatments, memory and ordinary CPU comparison](../tinyllama-cpu-q8k-20261203/README.md)
