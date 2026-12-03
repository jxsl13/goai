# GoAI and MLX causal grouped-query attention on M2 Pro

GoAI and MLX evaluated the same float32 query, key and value arrays on an Apple
M2 Pro with 32 GiB of unified memory and macOS 27.0.1. The Go worker used
GoAI at `0d3dd479`, Go 1.27.4, cgo and SIMD. The Python worker used Python
3.14.7, NumPy 2.5.5 and MLX/MLX Metal 0.32.5. Both runtimes reported
`Apple M2 Pro` as the active GPU.

## Synchronized latency

Each cell gives microseconds per forward, lower is better. The columns show
GoAI’s ordinary MHA dispatch and explicit FlashMM, then four MLX configurations.
The MLX view is a head-major transpose of token-major inputs. The contiguous
layout materializes that transpose before timing. Each layout runs with MLX’s
default dispatch and with the fused implementation requested explicitly.

| Queries | Cached tokens | GoAI MHA | GoAI FlashMM | MLX view | MLX contiguous | MLX view fused | MLX contiguous fused |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 170.0 | 318.0 | 169.3 | 171.7 | 170.5 | 169.8 |
| 32 | 0 | 164.1 | 162.7 | 164.0 | 165.5 | 164.1 | 165.0 |
| 32 | 128 | 243.8 | 194.4 | 176.0 | 177.7 | 176.7 | 176.7 |
| 32 | 512 | 358.4 | 287.8 | 215.5 | 216.3 | 215.1 | 215.4 |
| 32 | 1,536 | 667.6 | 569.7 | 318.4 | 318.3 | 318.5 | 318.5 |
| 64 | 512 | 561.1 | 331.1 | 273.8 | 274.6 | 274.8 | 274.4 |
| 128 | 0 | 252.7 | 251.7 | 196.2 | 197.8 | 196.8 | 198.1 |
| 128 | 1,024 | 1,526.8 | 749.7 | 554.1 | 553.6 | 552.6 | 553.6 |
| 256 | 1,536 | 3,355.8 | 1,882.8 | 1,220.3 | 1,219.1 | 1,220.4 | 1,219.1 |

At 32 queries and an empty cache, FlashMM had the lowest median across rounds.
Within rounds GoAI’s fastest configuration beat MLX’s fastest once in six
tries at that shape. MLX’s fastest configuration led in all six rounds at
each of the other eight shapes. For 256 queries over 1,536 cached tokens,
GoAI’s explicit FlashMM took 54% longer than the fastest MLX configuration.
[All 2,916 timed samples](samples.csv).

## Measurement and correctness

The batch size was one with 32 query heads, four KV heads, head dimension 64,
and scale 0.125. Query row `i` saw all keys up to and including `prefix+i`.
A seeded generator wrote each fixture once. Both engines read the same bytes,
uploaded their inputs and reused them. The Go recorder reused a preallocated
output buffer. MLX returned a new array from its public attention API.
[MLX scaled dot product attention](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.fast.scaled_dot_product_attention.html).

Each of six rounds rotated the six configurations through a different process
order. Each configuration ran in a fresh process. For each shape, the worker
warmed for at least 200 ms and at least three forwards. It then took nine
samples of eight individually synchronized forwards. Each table entry is
the median of the six round medians. Go timings covered recorder creation,
encoding, submission, completion and recorder release. MLX timings covered
the attention call and synchronous evaluation. Both excluded input preparation
and output readback. [MLX evaluation implementation](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/transforms.cpp#L405-L419).

For every shape, configuration and round the driver verified every output
element against a float64 NumPy implementation and against GoAI’s default
output with relative tolerance 5e-5 and absolute tolerance 1e-5. The largest
absolute difference from NumPy was 1.61e-7. The timings cover one attention
operator with resident float32 inputs. The model-level benchmark separately
measures quantized projections, f16 KV storage and the rest of the model.
[End-to-end cached prompt comparison](../m2-cached-values-20261203/README.md).

## Reproduce

Run from the repository root on a Mac with Metal and a Python environment
containing NumPy, MLX and MLX Metal. To reproduce the recorded comparison
use the versions above.

```sh
CGO_ENABLED=1 GOTOOLCHAIN=go1.27.4 GOEXPERIMENT=simd \
  go test -c -o /tmp/goai-compare.test ./internal/benchcompare
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python testdata/bench_mlx_attention.py /tmp/goai-compare.test --campaigns 6 --csv /tmp/attention.csv
```
