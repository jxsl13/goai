# Long-cache grouped-query attention with native CPU BLAS

An application can direct `backend.OpMHA` to `backend.BLAS` independently of its projection backend. The native kernel widens float32 inputs, forms a score tile with DGEMM, and accumulates the softmax denominator and weighted output in float64. Its scratch size is bounded by the chosen key tile and a group of at most 16 query heads. The final store converts each output element to float32.

Across the tested long-cache workloads, native GoAI led llama.cpp in 11 of 16 M2 Pro medians. GoAI led all tested prefixes with one and four M2 Pro workers. llama.cpp led all four eight-worker cases. Both GoAI attention implementations returned numerically identical vocabulary logits throughout the trained runs.

## Matched long-cache comparison with llama.cpp

A separate campaign rotates all three decoders through every launch order. llama.cpp v1.1.0 b12774 uses the same GGUF, 32 input IDs, logical positions, float32 K/V cache, CPU worker budget and 16-token timing windows. Each engine produces all host vocabulary logits. The C++ worker copies each returned row before llama.cpp reuses its output buffer. Disk writes take place outside the measured interval.

| Processor | Workers | Prefix | Ordinary GoAI tokens/s | BLAS GoAI tokens/s | llama.cpp tokens/s | BLAS wins vs llama.cpp out of 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 1 | 32 | 58.27 | 60.37 | 49.11 | 6 |
| Apple M2 Pro | 1 | 128 | 53.61 | 58.00 | 46.66 | 6 |
| Apple M2 Pro | 1 | 512 | 40.79 | 52.30 | 36.79 | 6 |
| Apple M2 Pro | 1 | 1024 | 30.73 | 45.88 | 29.19 | 6 |
| Apple M2 Pro | 4 | 32 | 130.41 | 131.15 | 93.42 | 6 |
| Apple M2 Pro | 4 | 128 | 121.08 | 120.22 | 91.31 | 6 |
| Apple M2 Pro | 4 | 512 | 95.09 | 112.75 | 81.45 | 6 |
| Apple M2 Pro | 4 | 1024 | 73.16 | 93.64 | 75.43 | 6 |
| Apple M2 Pro | 8 | 32 | 131.25 | 130.97 | 142.85 | 0 |
| Apple M2 Pro | 8 | 128 | 118.74 | 117.39 | 140.13 | 0 |
| Apple M2 Pro | 8 | 512 | 93.30 | 113.97 | 117.50 | 1 |
| Apple M2 Pro | 8 | 1024 | 74.14 | 95.11 | 103.80 | 1 |
| Apple M2 Pro | 12 | 32 | 131.21 | 131.40 | 130.83 | 3 |
| Apple M2 Pro | 12 | 128 | 117.25 | 117.79 | 129.13 | 1 |
| Apple M2 Pro | 12 | 512 | 93.16 | 113.33 | 104.14 | 4 |
| Apple M2 Pro | 12 | 1024 | 74.55 | 92.69 | 77.71 | 6 |
| AMD EPYC 7763 64-Core Processor | 1 | 32 | 16.31 | 16.90 | 19.66 | 0 |
| AMD EPYC 7763 64-Core Processor | 1 | 128 | 15.19 | 15.93 | 19.00 | 0 |
| AMD EPYC 7763 64-Core Processor | 1 | 512 | 12.36 | 13.75 | 14.23 | 1 |
| AMD EPYC 7763 64-Core Processor | 1 | 1024 | 9.51 | 11.24 | 11.15 | 4 |
| AMD EPYC 7763 64-Core Processor | 4 | 32 | 31.32 | 31.43 | 46.78 | 0 |
| AMD EPYC 7763 64-Core Processor | 4 | 128 | 25.21 | 25.06 | 45.74 | 0 |
| AMD EPYC 7763 64-Core Processor | 4 | 512 | 18.42 | 18.72 | 34.12 | 0 |
| AMD EPYC 7763 64-Core Processor | 4 | 1024 | 16.26 | 15.91 | 26.23 | 0 |
| Neoverse-N2 | 1 | 32 | 19.79 | 19.72 | 14.74 | 6 |
| Neoverse-N2 | 1 | 128 | 18.60 | 18.79 | 14.16 | 6 |
| Neoverse-N2 | 1 | 512 | 15.64 | 16.43 | 11.95 | 6 |
| Neoverse-N2 | 1 | 1024 | 12.18 | 13.38 | 9.86 | 6 |
| Neoverse-N2 | 4 | 32 | 58.85 | 57.81 | 49.91 | 6 |
| Neoverse-N2 | 4 | 128 | 48.70 | 48.25 | 48.25 | 4 |
| Neoverse-N2 | 4 | 512 | 21.97 | 21.52 | 37.72 | 0 |
| Neoverse-N2 | 4 | 1024 | 19.50 | 19.87 | 32.17 | 0 |

The GoAI native arm and llama.cpp are each checked against ordinary GoAI attention at every tested vocabulary position. The C++ and GoAI workers use their respective quantized projection kernels. [Every timing window](incumbent-samples.csv) · [Paired medians and wins](incumbent-summary.csv) · [Cosine, absolute error and top-token agreement](incumbent-quality.csv) · [Native comparison run](https://github.com/jxsl13/goai/actions/runs/47301259172) · [x86 host](incumbent-x86.txt) · [Arm host](incumbent-arm.txt)

The original short-cache invocation produced matching input and output bytes on M2 Pro before and after the C++ driver extension. The long-cache driver revision is `416dc638ff7d3aab7f1be9acd531c74a0481d2d4`. [Short-cache compatibility hashes](cpp-short-compatibility.json)

## Two-engine trained TinyLlama comparison

Both arms use CPUQ8K projections and float32 KV caches. One arm routes attention to the ordinary CPU backend and the other to BLAS. Each process advances one cache to 32, 128, 512 and 1,024 token prefixes, cycling a fixed 32-token input. After each prefix it times three consecutive windows of 16 teacher-forced tokens. Full vocabulary logits are exported outside the timed interval. Six fresh-process campaigns alternate engine order. Rates are 16 divided by the median of campaign-median durations in seconds.

| Processor | Workers | Prefix | Ordinary tokens/s | BLAS tokens/s | Change | Wins out of 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 1 | 32 | 58.32 | 60.13 | +3.1% | 6 |
| Apple M2 Pro | 1 | 128 | 53.64 | 57.85 | +7.8% | 6 |
| Apple M2 Pro | 1 | 512 | 40.75 | 51.98 | +27.6% | 6 |
| Apple M2 Pro | 1 | 1024 | 30.71 | 45.62 | +48.5% | 6 |
| Apple M2 Pro | 4 | 32 | 130.47 | 131.31 | +0.6% | 3 |
| Apple M2 Pro | 4 | 128 | 120.74 | 120.26 | -0.4% | 4 |
| Apple M2 Pro | 4 | 512 | 101.48 | 113.41 | +11.8% | 6 |
| Apple M2 Pro | 4 | 1024 | 72.08 | 87.90 | +21.9% | 6 |
| Apple M2 Pro | 8 | 32 | 133.00 | 132.50 | -0.4% | 3 |
| Apple M2 Pro | 8 | 128 | 119.78 | 118.05 | -1.4% | 1 |
| Apple M2 Pro | 8 | 512 | 93.20 | 112.64 | +20.9% | 6 |
| Apple M2 Pro | 8 | 1024 | 70.81 | 94.30 | +33.2% | 6 |
| Apple M2 Pro | 12 | 32 | 131.87 | 131.32 | -0.4% | 4 |
| Apple M2 Pro | 12 | 128 | 116.92 | 118.24 | +1.1% | 3 |
| Apple M2 Pro | 12 | 512 | 92.55 | 115.14 | +24.4% | 6 |
| Apple M2 Pro | 12 | 1024 | 75.18 | 95.30 | +26.8% | 6 |
| Intel(R) Xeon(R) 6975P-C | 1 | 32 | 14.30 | 14.84 | +3.8% | 6 |
| Intel(R) Xeon(R) 6975P-C | 1 | 128 | 13.55 | 14.29 | +5.5% | 6 |
| Intel(R) Xeon(R) 6975P-C | 1 | 512 | 10.82 | 12.67 | +17.0% | 6 |
| Intel(R) Xeon(R) 6975P-C | 1 | 1024 | 8.46 | 10.28 | +21.4% | 6 |
| Intel(R) Xeon(R) 6975P-C | 4 | 32 | 30.39 | 29.66 | -2.4% | 1 |
| Intel(R) Xeon(R) 6975P-C | 4 | 128 | 24.08 | 23.18 | -3.7% | 1 |
| Intel(R) Xeon(R) 6975P-C | 4 | 512 | 16.43 | 16.67 | +1.5% | 5 |
| Intel(R) Xeon(R) 6975P-C | 4 | 1024 | 14.14 | 15.55 | +10.0% | 6 |
| Neoverse-N2 | 1 | 32 | 19.42 | 19.35 | -0.3% | 1 |
| Neoverse-N2 | 1 | 128 | 18.16 | 18.32 | +0.8% | 6 |
| Neoverse-N2 | 1 | 512 | 15.23 | 16.08 | +5.6% | 6 |
| Neoverse-N2 | 1 | 1024 | 11.88 | 13.14 | +10.6% | 6 |
| Neoverse-N2 | 4 | 32 | 57.41 | 58.06 | +1.1% | 3 |
| Neoverse-N2 | 4 | 128 | 48.47 | 48.56 | +0.2% | 4 |
| Neoverse-N2 | 4 | 512 | 21.74 | 21.50 | -1.1% | 2 |
| Neoverse-N2 | 4 | 1024 | 19.81 | 19.94 | +0.6% | 4 |

The accuracy comparison covers the same 192 positions in every default-prompt campaign. On M2 Pro, three additional inputs each cover 64 positions. The quality file reports worst observed logit error and cosine, plus the lowest count of matching top tokens per campaign. [All timing windows](decode-samples.csv) · [Paired medians](decode-summary.csv) · [Trained-model numerical checks](decode-quality.csv)

## Public CPU attention operator

GoAI, NumPy and PyTorch receive the same token-major float32 query, key and value tensors. NumPy uses broadcasted matrix products and stable softmax. PyTorch uses CPU scaled dot product attention. Both GoAI results include dispatch and allocation of a fresh output. Eight campaigns rotate and reverse engine launch order. Each observation is one of three calibrated per-process samples. Every engine's output is checked against a separately computed float64 NumPy reference. The shape summary identifies which cases use DGEMM and which use ordinary CPU attention. [All 26 cases and paired wins](attention-summary.csv) · [Time and Go allocations](attention-samples.csv) · [Per-output hashes and maximum errors](attention-quality.csv)

## Threading configurations

An earlier four-worker Neoverse-N2 run exposed a regression with internally threaded OpenBLAS. At 2,048 cached keys the native call took 1.49 ms and ordinary attention took 0.79 ms. [Earlier timing samples](openblas-threading-control.csv) · [Measured revision and run](https://github.com/jxsl13/goai/actions/runs/47294981534)

On Linux, ordinary and native attention may share a process with other OpenBLAS clients. GoAI checks the library's current configuration. With multiple Go workers it can parallelize independent KV heads when a pthread OpenBLAS build uses one thread per call. Internally threaded configurations use ordinary parallel attention. The primitive table includes both configurations on the same host. [OpenBLAS threading guidance](https://github.com/OpenMathLib/OpenBLAS/blob/develop/USAGE.md)

At 2,048 cached keys and four workers, independent native calls on Neoverse-N2 took 0.616 ms against 0.798 ms for ordinary GoAI. On EPYC 9V74, ordinary GoAI took 1.011 ms and native calls took 1.064 ms. An application can choose `backend.CPU` or `backend.BLAS` for `backend.OpMHA` separately from its matrix multiplication backend. [Per-shape timings](attention-summary.csv)

## Reproduction

The M2 Pro ran macOS 27.0.1 with 32 GiB. Go 1.27.4, cgo, `GOEXPERIMENT=simd`, NumPy 2.5.5 and PyTorch 2.15.0. The native operator uses `-tags blas`. The trained worker uses `-tags 'q8k blas'` and identical TinyLlama Q4_K_M weights, SHA-256 `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`. All three hosts measured `4842f011d594cbdc037a93931dfc9b41a7bc4881`. Linux model runs used one OpenBLAS thread per call and GOMAXPROCS equal to the reported worker limit. The two Linux workflows have separate host manifests because their runner CPUs can differ. [Public operator workflow](https://github.com/jxsl13/goai/actions/runs/47298006631) · [Trained decoding workflow](https://github.com/jxsl13/goai/actions/runs/47298006633) · [Native x86 host](primitive-x86.txt) · [Native Arm host](primitive-arm.txt) · [Trained x86 host](trained-x86.txt) · [Trained Arm host](trained-arm.txt)
