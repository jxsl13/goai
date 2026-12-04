# CPU prompt attention against PyTorch and NumPy

On eight M2 Pro workers a 512-token, eight-head causal attention call took 368.9 µs with native BLAS, 696.0 µs with the ordinary Go kernel and 685.1 µs with the faster PyTorch input layout. Native Go beat both PyTorch layouts in all ten launch orders. [All host and worker medians](operators.csv) · [Raw operator timings and allocations](operator-samples.csv)

## Attention operators

The following medians use eight M2 Pro workers. Each timing covers a public call that returns a new result. All figures are microseconds. The two PyTorch controls receive token-major views or already contiguous head-major input. Both controls exclude input preparation. The 16-token shape exercises the ordinary fallback.

| Fixture | Ordinary Go | Native Go | PyTorch token-major | PyTorch head-major | NumPy |
| --- | ---: | ---: | ---: | ---: | ---: |
| short | 22.6 | 22.9 | 40.5 | 40.3 | 24.0 |
| causal-32 | 45.8 | 25.7 | 43.6 | 42.5 | 51.2 |
| causal-128 | 117.0 | 91.3 | 100.0 | 97.6 | 407.4 |
| causal-256 | 257.4 | 159.7 | 214.1 | 216.5 | 1479.8 |
| causal-512 | 696.0 | 368.9 | 701.4 | 685.1 | 5771.8 |
| causal-1024 | 2653.1 | 1303.9 | 1684.6 | 1653.3 | 24410.3 |
| full-512 | 1108.8 | 639.0 | 673.2 | 650.4 | 5246.2 |
| grouped | 1249.8 | 809.7 | 1311.1 | 1299.4 | 11820.9 |
| head-128 | 357.8 | 253.2 | 275.6 | 272.4 | 1591.2 |
| rectangular | 137.8 | 75.9 | 100.7 | 100.2 | 239.2 |
| append | 995.3 | 397.7 | 476.2 | 471.3 | 2791.5 |
| smollm2 | 122.2 | 116.3 | 111.1 | 109.2 | 453.7 |

Each count below covers twelve workloads. On Apple Silicon the BLAS route uses Accelerate for eligible prompts. Linux dispatches to the same ordinary Go kernel as the CPU control. A Linux timing difference between those two labels measures dispatch and run variability.

| Host | Workers | BLAS prompt route | Faster than both PyTorch layouts | Faster than NumPy |
| --- | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 1 | Accelerate and short fallback | 11 | 12 |
| Apple M2 Pro | 4 | Accelerate and short fallback | 11 | 12 |
| Apple M2 Pro | 8 | Accelerate and short fallback | 11 | 12 |
| Apple M2 Pro | 12 | Accelerate and short fallback | 12 | 12 |
| AMD EPYC 7763 64-Core Processor | 1 | Ordinary Go | 1 | 7 |
| AMD EPYC 7763 64-Core Processor | 4 | Ordinary Go | 3 | 10 |
| Neoverse-N2 | 1 | Ordinary Go | 9 | 11 |
| Neoverse-N2 | 4 | Ordinary Go | 6 | 12 |

## Linux OpenBLAS trials

The initial implementation used OpenBLAS for both matrix products on Linux. The trials below cover the 512-token causal case, in microseconds, before the Linux route was returned to ordinary Go. In the outer mode OpenBLAS had one thread per call and Go distributed bands. In the library mode OpenBLAS used the worker budget within each call. An additional experiment screened eight native implementations, varying row-band size, input packing and softmax exponent evaluation. The evaluation compared each candidate with a float64 oracle on all twelve cases. [Initial ten-order Linux comparisons](openblas-trial.csv) · [Native variants on EPYC and Neoverse](openblas-variants.csv) · [Initial workflow](https://github.com/jxsl13/goai/actions/runs/47417092294) · [Variant workflow](https://github.com/jxsl13/goai/actions/runs/47421219952) · [Trial source](https://github.com/jxsl13/goai/blob/dda8e68e1e4078b6fd9301b3c15eca4bd9fdf05b/testdata/prompt_native_experiment.py)

| Trial host | Go workers | OpenBLAS mode | Ordinary Go µs | OpenBLAS µs |
| --- | ---: | ---: | ---: | ---: |
| Intel(R) Xeon(R) 6975P-C | 1 | outer | 8074.2 | 7265.9 |
| Intel(R) Xeon(R) 6975P-C | 4 | outer | 3164.3 | 3719.0 |
| Intel(R) Xeon(R) 6975P-C | 4 | library | 3160.5 | 10147.4 |
| Neoverse-N2 | 1 | outer | 9330.7 | 12459.0 |
| Neoverse-N2 | 4 | outer | 2678.3 | 4022.8 |
| Neoverse-N2 | 4 | library | 2661.4 | 8407.7 |

## Trained SmolLM2 prompt forwards

The model comparison uses SmolLM2-135M-Instruct, float32 parameters, eight M2 Pro workers and full host vocabulary output at every prompt position. The two Go paths both route matrix multiplication to BLAS and vary only the attention provider within a campaign. Separate campaigns cap native Go threads at eight or four through VECLIB_MAXIMUM_THREADS. GOMAXPROCS and the PyTorch thread budget are eight in both campaigns. Hugging Face Transformers uses PyTorch CPU scaled dot-product attention and disables its KV cache. The timings include the complete model forward. Input preparation, model loading and result export take place outside the measured interval.

| Native thread cap | Prompt | Tokens | Ordinary Go ms | Native Go ms | PyTorch ms | Native Go top tokens matched | PyTorch top tokens matched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0 | 32 | 31.63 | 31.23 | 30.91 | 32/32 | 32/32 |
| 8 | 0 | 128 | 61.96 | 59.45 | 61.21 | 128/128 | 128/128 |
| 8 | 0 | 256 | 95.73 | 95.48 | 91.06 | 256/256 | 256/256 |
| 8 | 0 | 512 | 152.10 | 146.42 | 137.73 | 512/512 | 512/512 |
| 8 | 1 | 128 | 62.15 | 69.36 | 59.97 | 128/128 | 128/128 |
| 8 | 2 | 128 | 61.95 | 73.73 | 59.91 | 128/128 | 128/128 |
| 4 | 0 | 32 | 31.70 | 31.22 | 31.22 | 32/32 | 32/32 |
| 4 | 0 | 128 | 61.88 | 60.06 | 60.33 | 128/128 | 128/128 |
| 4 | 0 | 256 | 96.45 | 96.59 | 87.94 | 256/256 | 256/256 |
| 4 | 0 | 512 | 152.82 | 150.82 | 136.65 | 512/512 | 512/512 |
| 4 | 1 | 128 | 61.98 | 60.68 | 59.63 | 128/128 | 128/128 |
| 4 | 2 | 128 | 61.58 | 60.56 | 59.64 | 128/128 | 128/128 |

With eight Go workers, lowering the native thread cap to four reduced the two held-out prompt medians from 69.36 and 73.73 ms to 60.68 and 60.56 ms in the separate campaigns. The eight-thread cap was faster on the 512-token Go forward. PyTorch led that full-model comparison at both caps.

The top-token counts and per-position full-vocabulary cosines use ordinary Go as the reference. Trained logits can differ in low bits. The CSV includes all six paired launch orders and the full-vocabulary maximum absolute differences. [Model summaries and minimum cosine](model.csv) · [Full-model samples](model-samples.csv) · [Checkpoint revision](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac)

## Numerical behavior and replay

The optional BLAS path uses query bands of at most 128 rows and bounds per-worker score storage to one MiB plus one inverse sum per row. It masks the causal triangle with the last query aligned to the last key. The accelerated prompt path requires Apple Silicon, macOS 15 or newer, cgo, the blas tag and native float32 SIMD kernels. GOMAXPROCS and VECLIB_MAXIMUM_THREADS bound its worker count. Small shapes, window and ALiBi masks, unsupported views and exceptional operand ranges use the preceding implementation. Float64 NumPy supplies the independent operator oracle. [Kernel](../../../../../backend/blas/prefill_darwin_arm64.go) · [Operator errors](operator-quality.csv) · [Fixtures](../../../../../testdata/cpu_prompt_attention_shapes.csv)

The operator harness runs ordinary Go, native Go, NumPy and both PyTorch layouts in ten rotated and reversed launch orders. Each engine reports three samples per order. The model harness uses every permutation of three engines and three samples per launch. The trained checkpoint, configuration, tokens, binaries and runtime versions are identified in the host manifest. [M2 Pro environment](m2-host.txt) · [Linux x86 environment](x86-host.txt) · [Linux Arm environment](arm-host.txt) · [Final Linux comparison workflow](https://github.com/jxsl13/goai/actions/runs/47422730887)

Run the operator harness from the repository root with a local Go test binary. The model harness takes the local directory of the pinned Hugging Face snapshot. Pass `--blas-threads 4` to repeat the lower native thread cap.

```sh
CGO_ENABLED=1 GOEXPERIMENT=simd go test -tags blas -c -o /tmp/goai-prompt.test ./backend/cpu
OPENBLAS_NUM_THREADS=1 python testdata/bench_grouped_decode.py --current /tmp/goai-prompt.test --blas /tmp/goai-prompt.test --workers 8 --blas-threads 1 --rounds 10 --packed-reference --shapes testdata/cpu_prompt_attention_shapes.csv --output operators.csv
CGO_ENABLED=1 GOEXPERIMENT=simd go build -tags blas -o /tmp/goai-prompt-model ./testdata/cpu_prompt_model/goai.go
OPENBLAS_NUM_THREADS=1 python testdata/cpu_prompt_model/compare.py --go /tmp/goai-prompt-model --workers 8 --model-dir "$MODEL_DIR" --output model.csv
```
