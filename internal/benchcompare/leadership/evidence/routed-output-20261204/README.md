# Routed caller-owned matrix outputs

For a 384 × 16 by 16 × 512 float32 product on eight M2 Pro workers, the explicitly routed BLAS call fell from 65.93 to 14.81 µs. Median Go allocation fell from 786,714 to 48 bytes per call. NumPy took 15.14 µs and PyTorch took 15.14 µs using preallocated outputs. [All timings and allocations](timings.csv)

## Reusing an output with explicit routing

ExecuteInto can call the selected provider’s output kernel directly with per-operation overrides. Previously these contexts computed an ordinary result before copying it into the supplied output. The compatibility path still handles providers without an output kernel and routed calls with overlapping storage. The copying path validates all destinations first, preserves aliased source values and writes only the logical elements of an output view. A recorder sees the caller’s destination once after success. [Dispatch implementation](../../../../../backend/execute_into.go) · [Routing and recorder tests](../../../../../backend/routing_test.go)

The following measurements use the M2 Pro, eight workers and float32. Timing columns are medians in microseconds. The last two columns report Go heap bytes per call. The allocating control uses ordinary Execute for both revisions.

| Fixture | Earlier CPU | Current CPU | Earlier BLAS | Current BLAS | NumPy | PyTorch | Earlier BLAS B/op | Current BLAS B/op |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| single | 0.20 | 0.12 | 0.23 | 0.16 | 0.57 | 0.55 | 312 | 48 |
| rank-one | 95.09 | 35.02 | 96.54 | 34.44 | 140.26 | 35.37 | 786,716 | 48 |
| rank-three | 51.67 | 21.23 | 52.04 | 20.62 | 21.07 | 20.93 | 401,692 | 48 |
| low-rank | 65.82 | 14.75 | 65.93 | 14.81 | 15.14 | 15.14 | 786,714 | 48 |
| rectangular | 125.55 | 102.74 | 42.94 | 27.44 | 27.83 | 27.42 | 196,888 | 48 |
| square | 117.56 | 84.14 | 108.65 | 84.11 | 84.10 | 84.13 | 590,105 | 48 |
| vector | 588.95 | 615.99 | 60.12 | 58.31 | 55.33 | 55.22 | 4,488 | 160 |
| allocating-control | 78.13 | 75.65 | 75.69 | 75.79 | 140.53 | 36.24 | 786,714 | 786,714 |

## Architecture and precision

The new dispatch reduced median allocated bytes in 252 of 252 host, build, dtype, worker, shape and provider comparisons. It reduced median latency in 243. Each count below covers seven caller-owned output shapes. The allocating control is excluded. Each comparison uses the timings from one run on the same host and at the same worker count. Go allocation counters measure bytes in the Go heap.

| Host | Go build | Dtype | Workers | Provider | Faster than previous | Faster than both Python APIs | Fewer allocated bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple M2 Pro | portable | f32 | 1 | cpu | 7 | 1 | 7 |
| Apple M2 Pro | portable | f64 | 1 | cpu | 6 | 1 | 7 |
| Apple M2 Pro | portable | f32 | 8 | cpu | 7 | 1 | 7 |
| Apple M2 Pro | portable | f64 | 8 | cpu | 7 | 2 | 7 |
| Apple M2 Pro | simd | f32 | 1 | cpu | 7 | 3 | 7 |
| Apple M2 Pro | simd | f32 | 1 | blas | 7 | 5 | 7 |
| Apple M2 Pro | simd | f64 | 1 | cpu | 7 | 1 | 7 |
| Apple M2 Pro | simd | f64 | 1 | blas | 7 | 4 | 7 |
| Apple M2 Pro | simd | f32 | 4 | cpu | 7 | 4 | 7 |
| Apple M2 Pro | simd | f32 | 4 | blas | 7 | 6 | 7 |
| Apple M2 Pro | simd | f64 | 4 | cpu | 7 | 1 | 7 |
| Apple M2 Pro | simd | f64 | 4 | blas | 7 | 5 | 7 |
| Apple M2 Pro | simd | f32 | 8 | cpu | 6 | 3 | 7 |
| Apple M2 Pro | simd | f32 | 8 | blas | 7 | 4 | 7 |
| Apple M2 Pro | simd | f64 | 8 | cpu | 7 | 2 | 7 |
| Apple M2 Pro | simd | f64 | 8 | blas | 6 | 5 | 7 |
| Apple M2 Pro | simd | f32 | 12 | cpu | 6 | 4 | 7 |
| Apple M2 Pro | simd | f32 | 12 | blas | 7 | 6 | 7 |
| Apple M2 Pro | simd | f64 | 12 | cpu | 7 | 2 | 7 |
| Apple M2 Pro | simd | f64 | 12 | blas | 7 | 5 | 7 |
| AMD EPYC 9V74 80-Core Processor | simd | f32 | 1 | cpu | 6 | 3 | 7 |
| AMD EPYC 9V74 80-Core Processor | simd | f32 | 1 | blas | 7 | 3 | 7 |
| AMD EPYC 9V74 80-Core Processor | simd | f64 | 1 | cpu | 6 | 1 | 7 |
| AMD EPYC 9V74 80-Core Processor | simd | f64 | 1 | blas | 6 | 3 | 7 |
| AMD EPYC 9V74 80-Core Processor | simd | f32 | 4 | cpu | 7 | 2 | 7 |
| AMD EPYC 9V74 80-Core Processor | simd | f32 | 4 | blas | 6 | 3 | 7 |
| AMD EPYC 9V74 80-Core Processor | simd | f64 | 4 | cpu | 7 | 1 | 7 |
| AMD EPYC 9V74 80-Core Processor | simd | f64 | 4 | blas | 7 | 3 | 7 |
| Neoverse-N2 | simd | f32 | 1 | cpu | 6 | 4 | 7 |
| Neoverse-N2 | simd | f32 | 1 | blas | 7 | 3 | 7 |
| Neoverse-N2 | simd | f64 | 1 | cpu | 7 | 4 | 7 |
| Neoverse-N2 | simd | f64 | 1 | blas | 7 | 3 | 7 |
| Neoverse-N2 | simd | f32 | 4 | cpu | 7 | 2 | 7 |
| Neoverse-N2 | simd | f32 | 4 | blas | 7 | 2 | 7 |
| Neoverse-N2 | simd | f64 | 4 | cpu | 7 | 2 | 7 |
| Neoverse-N2 | simd | f64 | 4 | blas | 7 | 5 | 7 |

## Reproduction

Go 1.27.4 built the previous and current workers with the same comparison fixture. The timed implementation was 631a1f11. A subsequent correction covers overlapping outputs and subviews on the allocating fallback path. The timed reuse cases use the native output kernels. The portable build disables cgo and SIMD. The native comparison enables cgo, GOEXPERIMENT=simd and the blas tag. Go routes matrix multiplication from the reference context to the requested CPU or BLAS provider. The NumPy and PyTorch workers use their public matrix products and caller-provided output in the reuse cases. All six native comparison engines return byte-identical results on the dyadic input fixture for each dtype. [Output hashes](outputs.csv) · [Raw observations](samples.csv) · [Workload shapes](../../../../../testdata/cpu_routed_output_shapes.csv)

The native comparisons use twelve rotated and reversed launch orders. Each engine reports five measured samples after its warmup. The portable comparisons use eight orders with four engines. Work includes a one-row product, low-rank and square products, a padded transposed view and a transposed matrix-vector case. [M2 Pro environment](m2-host.txt) · [Linux x86 environment](x86-host.txt) · [Linux Arm environment](arm-host.txt) · [Linux comparison workflow](https://github.com/jxsl13/goai/actions/runs/47424667144)

Use the workflow commands to build both test binaries with the same fixture and select `--routed` for the timed run. [Launch commands](../../../../../.github/workflows/bench-routed-output.yml) · [Comparison harness](../../../../../testdata/bench_cpu_f64.py)
