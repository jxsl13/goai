# Grouped-query attention during CPU decoding

GoAI computes four 64-wide query heads together when they share the same key and value head. The NEON and AVX2 kernels widen each shared input once, accumulate in float64 and retain the established reduction order. This path is selected by the public CPU operator in SIMD builds and is also used by CPUQ8K. When the visible cache contains a single key with a finite score, both portable and SIMD builds copy its value to each corresponding output head. Other shapes retain the existing dispatch.

## Trained TinyLlama Q4_K_M decoding

Each rate is the median of six campaign-median durations, converted to tokens per second. The three engines used the same weights, token IDs, KV precision, worker limit and output contract. Each prefix had an untimed warmup and three timed samples of 16 teacher-forced tokens. Campaigns rotate and reverse engine launch order.

| Processor | Workers | Prefix tokens | Previous GoAI | Current GoAI | llama.cpp | Wins vs llama.cpp out of 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 1 | 0 | 60.44 | 61.32 | 50.49 | 6 |
| Apple M2 Pro | 1 | 16 | 58.74 | 60.13 | 50.01 | 6 |
| Apple M2 Pro | 2 | 0 | 115.74 | 116.89 | 80.56 | 6 |
| Apple M2 Pro | 2 | 16 | 109.76 | 112.53 | 80.07 | 6 |
| Apple M2 Pro | 4 | 0 | 148.63 | 150.03 | 94.04 | 5 |
| Apple M2 Pro | 4 | 16 | 139.09 | 144.96 | 93.20 | 6 |
| Apple M2 Pro | 8 | 0 | 148.47 | 150.81 | 144.72 | 6 |
| Apple M2 Pro | 8 | 16 | 139.92 | 145.14 | 144.42 | 6 |
| Apple M2 Pro | 12 | 0 | 147.98 | 150.35 | 133.29 | 4 |
| Apple M2 Pro | 12 | 16 | 138.88 | 141.88 | 133.65 | 4 |
| Intel(R) Xeon(R) 6975P-C | 1 | 0 | 16.08 | 16.31 | 15.07 | 6 |
| Intel(R) Xeon(R) 6975P-C | 1 | 16 | 16.06 | 15.98 | 14.93 | 6 |
| Intel(R) Xeon(R) 6975P-C | 4 | 0 | 36.80 | 36.90 | 32.78 | 6 |
| Intel(R) Xeon(R) 6975P-C | 4 | 16 | 35.86 | 35.70 | 32.62 | 6 |
| Neoverse-N2 | 1 | 0 | 19.62 | 19.70 | 14.65 | 6 |
| Neoverse-N2 | 1 | 16 | 19.29 | 19.48 | 14.52 | 6 |
| Neoverse-N2 | 4 | 0 | 64.81 | 66.14 | 50.68 | 6 |
| Neoverse-N2 | 4 | 16 | 61.01 | 63.03 | 49.96 | 6 |

Both GoAI revisions produced byte-identical complete vocabulary logits across the timing campaigns and additional programming, arithmetic and German prompts. The C++ release uses different quantized arithmetic. Its per-prompt comparison reports both top-token agreement and minimum per-position cosine. [Model timing samples](samples.csv) · [Paired campaign summaries](summary.csv) · [Quality by prompt](quality.csv)

Concurrent inference used shared weights and independent caches. Four fresh-process campaigns alternated the two GoAI revisions. The samples include aggregate throughput and process CPU time per token across one, two and four request streams. [Concurrent medians](concurrent-summary.csv) · [Raw concurrent samples](concurrent.csv) · [Idle CPU windows](idle.csv)

## Repeated eight-worker M2 Pro comparison

Before the single-key change, a six-campaign sample of the grouped-query revision (commit `dd8090742b4b1f6e81d86cf25e11634845838c8a`) included several slow eight-worker processes after the 16-token prefix. It yielded 111.67 tokens/s against 143.66 for llama.cpp. [All 108 observations from that control](eight-worker-control.csv). A separate 24-campaign run of the same precursor kept every observation, used five samples per engine and prefix, and rotated all three engines. With the prefix, the previous GoAI build reached 139.07 tokens/s, the grouped-query revision 145.00, and llama.cpp 144.27. That revision led llama.cpp in 22 of 24 paired campaigns. The 10th to 90th percentile interval of campaign throughput was 144.08–145.44 tokens/s for GoAI and 119.84–144.57 for llama.cpp. [Median, spread and paired wins](eight-worker-summary.csv) · [All 720 observations](eight-worker-samples.csv)

## Attention through the public CPU operator

The 26 shared-tensor fixtures range from one to 2,048 keys and include a sliding window, alternative head layouts and four fallback controls. Each GoAI call includes normal backend dispatch and allocation of its output. PyTorch uses CPU scaled dot product attention. NumPy uses broadcasted matrix products and stable softmax. Tensor construction and layout preparation take place outside the timed interval for all engines. Rank and strides reflect a common token-major backing layout.

Reported times are medians of eight campaign medians. Each campaign uses fresh processes with three calibrated samples per engine. All GoAI outputs matched their previous revision byte for byte. Every engine was compared elementwise to an independent float64 calculation. [All shape medians and paired wins](attention-summary.csv) · [All timing and Go allocation observations](attention-samples.csv) · [Output hashes and errors](attention-quality.csv)

## Earlier AMD EPYC run

On EPYC 9V45 the grouped-query revision `dd8090742b4b1f6e81d86cf25e11634845838c8a` preceded the single-key optimization. With one worker and 16 cached tokens it reached 30.35 tokens/s against llama.cpp at 42.37. With four workers the rates were 59.48 and 63.73 tokens/s. The final x86 run used Xeon 6975P-C. [EPYC observations](epyc-precursor-samples.csv) · [Host and commit IDs](epyc-precursor-host.txt) · [Native run](https://github.com/jxsl13/goai/actions/runs/47236555777)

## Single-key attention in ordinary Go builds

The portable comparison uses six cases, including a one-key sliding window over 2,048 cached keys, ordinary attention and grouped heads. Each call checks that the query and selected key have finite float32 values before copying. Exceptional inputs use the established arithmetic. The numerical tests cover negative zero, nonfinite values, subnormals and extreme scales. [Portable shape medians](single-key-portable-summary.csv) · [Raw samples](single-key-portable-samples.csv) · [Output agreement](single-key-portable-quality.csv)

## Reproduction

Go 1.27.4 with cgo and `GOEXPERIMENT=simd`. The trained GoAI workers also used `-tags q8k`. Baseline `1e06092890e305c8eec09f6b6896f5f903a9864b`. Measured revision `ed3ec0fa9e215523be5bf3e90f9275729e225759`. Model SHA-256 `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`. llama.cpp v1.1.0 b12774, PyTorch 2.15.0 and NumPy 2.5.5. The M2 Pro ran macOS 27.0.1 with 32 GiB. GitHub-hosted Linux runners exposed four logical CPUs. [Linux qualification run](https://github.com/jxsl13/goai/actions/runs/47239050133) · [x86 host](amd64.txt) · [Arm host](arm64.txt) · [Executable workflow](../../../../../.github/workflows/bench-quant-cpu-decode.yml)
