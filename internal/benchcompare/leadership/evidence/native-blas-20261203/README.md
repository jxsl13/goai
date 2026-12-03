# Native CPU BLAS for float32 and float64 matrix products

The optional GoAI BLAS backend calls Accelerate on macOS and OpenBLAS on Linux. On M2 Pro it also schedules independent GEMVs for selected short products with transposed right operands. In the table, CPU is GoAI's existing SIMD backend with cgo, and BLAS is the explicitly selected new backend. Each entry is elapsed microseconds per operation, including the framework call.

| Host | Type | Workers | Operation | CPU | BLAS | NumPy | PyTorch |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| Apple M2 Pro | f32 | 12 | 1×2048×2048 transposed | 3,550.5 | 73.4 | 142.0 | 147.1 |
| Apple M2 Pro | f64 | 12 | 2×576×1536 transposed | 70.2 | 57.0 | 174.8 | 174.5 |
| Apple M2 Pro | f64 | 12 | 2×1024×2048 transposed, reuse | 114.8 | 109.5 | 489.1 | 488.3 |
| Apple M2 Pro | f64 | 12 | 1024³, allocate | 7,351.4 | 3,350.1 | 3,093.4 | 3,100.5 |
| Apple M2 Pro | f64 | 12 | 1024³, reuse | 8,495.6 | 3,165.6 | 3,063.9 | 3,065.7 |
| Apple M2 Pro | f64 | 12 | 8×1536×576 forward and backward | 742.2 | 431.9 | 313.9 | 319.9 |
| AMD EPYC 9V74 80-Core Processor | f64 | 4 | 1024³, allocate | 56,829.7 | 21,216.4 | 19,990.5 | 22,222.0 |
| Neoverse-N2 | f64 | 4 | 1024³, allocate | 34,437.6 | 23,897.6 | 21,665.3 | 21,617.7 |

With 12 workers on M2 Pro, the 1024-square float64 BLAS call allocated about 8 MiB for its result. The reusable-output call allocated zero Go bytes per call in this campaign. NumPy and PyTorch still led on the allocating square product and on the eight-row forward-and-backward workload. The AMD float64 square result fell between NumPy and PyTorch. Both led the allocating square case on N2.

## Comparison across all 38 workloads

The first count is the number of cases where GoAI BLAS had the lowest median against both Python libraries. The second count requires a margin of at least 5% against the faster of the two. Close medians can change order across campaigns. The table includes unfavorable cases and uses the same BLAS backend for every workload.

| Host | Workers | Float32 lower median | Float32 ≥5% faster | Float64 lower median | Float64 ≥5% faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 1 | 7 | 2 | 13 | 8 |
| Apple M2 Pro | 12 | 16 | 9 | 16 | 12 |
| AMD EPYC 9V74 80-Core Processor | 1 | 6 | 4 | 7 | 2 |
| AMD EPYC 9V74 80-Core Processor | 4 | 7 | 4 | 10 | 4 |
| Neoverse-N2 | 1 | 7 | 2 | 9 | 2 |
| Neoverse-N2 | 4 | 13 | 1 | 9 | 6 |

## Method and reproduction

- Go 1.27.4 with cgo, `GOEXPERIMENT=simd` and `-tags blas`. Both Go backends use the same test binary and public dispatch API. Allocating, caller-owned output and autograd cases use the same views, inputs and output contracts as the Python libraries. PyTorch uses autograd for backward and NumPy evaluates both derivative products explicitly.
- Nonzero dyadic input values keep the timed reductions exactly representable. All result digests must match across engines, including forward and both input gradients. Separate tests check the precision-appropriate error on general inputs, output guards, padded strided vectors, empty products and concurrent worker boundaries.
- NumPy 2.5.5 and PyTorch 2.15.0 use their published CPU wheels. The Linux native backend links the distribution's OpenBLAS as reported by pkg-config. Python wheels may bundle other BLAS versions. GOMAXPROCS, VECLIB_MAXIMUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS use the listed limit and PyTorch also configures intra-op threads. Native library scheduling determines physical concurrency.
- M2 Pro ran macOS 27.0.1 with 32 GiB. Each host interleaves fresh processes, warms each case for at least 20 ms, calibrates batches and saves five samples per case per campaign. Aggregates are medians of within-campaign medians. M2 uses ten campaigns across five engines, including GoAI linked to Accelerate with the vendor's original scheduling (`native-baseline`, revision `9eb87fb3`). Linux uses eight campaigns across four engines.
- Measured code `d4bf50149fdd23e984f175ac60272d76375a4c54`. [Linux and macOS verification run](https://github.com/jxsl13/goai/actions/runs/47177539893) · [M2 Pro environment](macos.txt) · [Linux x86 environment](linux-amd64.txt) · [Linux Arm environment](linux-arm64.txt)
- [All 86,640 timing observations](samples.csv.gz) · [Per-case summaries](summary.csv) · [Shared matrix workloads](../../../../../testdata/cpu_f64_matmul_shapes.csv) · [Additional view and boundary workloads](../../../../../testdata/cpu_blas_boundary_shapes.csv) · [Build and reproduction workflow](../../../../../.github/workflows/bench-blas.yml)
