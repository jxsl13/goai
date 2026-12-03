# Float64 CPU products with transposed weights

GoAI reads transposed or padded rows of a weight matrix directly for short batches. The SIMD build can also pack one eight-column panel per worker. Avoiding a full temporary matrix matters most for matrix-vector products. Both linear backward cases include the forward product and gradients for both operands.

The table reports median microseconds per allocating 1×2048 by 2048×2048 product, with transposed weights. Lower is faster.

| Host | Workers | Previous Go | Current Go | NumPy | PyTorch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 1 | 16,668.9 | 889.3 | 503.7 | 502.9 |
| Apple M2 Pro | 12 | 5,958.8 | 287.3 | 502.3 | 502.0 |
| AMD EPYC 9V74 | 1 | 25,299.7 | 1,925.7 | 744.0 | 864.3 |
| AMD EPYC 9V74 | 4 | 12,702.6 | 1,140.7 | 279.2 | 847.9 |
| Arm Neoverse-N2 | 1 | 17,967.8 | 1,379.0 | 793.4 | 806.7 |
| Arm Neoverse-N2 | 4 | 5,392.4 | 450.5 | 237.9 | 249.9 |

On M2 Pro with 12 workers, Go allocations fell from 33,571,486 to 16,744 bytes per call in this case. With caller-owned output the new path also avoids allocating the result matrix. SIMD GoAI led both Python libraries on 6 of 24 M2 Pro cases with 12 workers, 0 of 24 on EPYC with four workers, and 2 of 24 on N2 with four workers. NumPy and PyTorch led large square products on every host and worker count. For the eight-row recorded linear step on M2 Pro with 12 workers, SIMD GoAI improved from 1,283 to 742 µs. NumPy's explicit gradient products took 312 µs and PyTorch autograd took 315 µs.

The contiguous and tall controls exercise the original multiplication kernel. Some control medians rose, including the SIMD four-worker contiguous GEMV on EPYC (147 to 245 µs) and one-worker 512-square product on N2 (11.27 to 13.01 ms). Read these before/after differences alongside the individual campaign samples. The fastest Go build also depends on the shape and host.

## Independent control repeat

A second Linux job ran the same 24 cases, then repeated the five contiguous and tall controls in fresh processes. The table shows SIMD contiguous GEMV in microseconds. The four-worker EPYC median rose in the complete run and returned to baseline in the isolated run. The four-worker N2 timings varied in both directions across runs.

| Host | Workers | Full run, previous | Full run, current | Isolated, previous | Isolated, current |
| --- | ---: | ---: | ---: | ---: | ---: |
| AMD EPYC 9V74 | 1 | 213.5 | 213.8 | 225.6 | 225.9 |
| AMD EPYC 9V74 | 4 | 153.5 | 242.7 | 156.1 | 154.3 |
| Arm Neoverse-N2 | 1 | 243.6 | 242.3 | 255.7 | 254.9 |
| Arm Neoverse-N2 | 4 | 154.4 | 154.9 | 165.1 | 190.1 |

The isolated one-worker 512-square medians differed by less than 1% on both hosts. The complete comparison used six campaigns across six engines. The isolated comparison used eight campaigns across SIMD Go, NumPy and PyTorch (four engines including the Go baseline). [All control observations](control-repeat.csv.gz) · [Independent run and environment](https://github.com/jxsl13/goai/actions/runs/47173952412)

## Measurements

- Baseline `e4ef316714cca5ba4e325ed430bcf685160d0e4b` and optimized code `0b5a3cf2247faa15d43eee93d8f1095ed8dee1cd`. Both Go builds used Go 1.27.4 and disabled cgo. The SIMD binaries added `GOEXPERIMENT=simd`. NumPy 2.5.5 and PyTorch 2.15.0 used host CPU math.
- M2 Pro ran macOS 27.0.1 with 32 GiB. GitHub-hosted Linux runners exposed four logical CPUs. [Linux benchmark run](https://github.com/jxsl13/goai/actions/runs/47171118566) · [AMD EPYC environment](linux-amd64.txt) · [Arm environment](linux-arm64.txt)
- Each worker configuration interleaves six fresh-process campaigns across six engines. Each case warms for at least 20 ms, calibrates a batch, and saves five observations. Tables use the median of campaign medians. Set GOMAXPROCS and native thread configuration to the same worker limit. Physical thread usage is library-specific.
- All engines share the matrices, logical strides, and output contract. Small nonzero dyadic inputs allow comparison of complete SHA-256 digests, including both gradients. The native Go tests additionally compare each result bit against a materialized product on exceptional values, cancellation, padded views and reused storage.
- [All 864 summary rows](summary.csv) · [All 25,920 observations, gzip CSV](samples.csv.gz) · [24 workload definitions](../../../../../testdata/cpu_f64_matmul_shapes.csv) · [Comparison driver](../../../../../testdata/bench_cpu_f64.py) · [Build and reproduction workflow](../../../../../.github/workflows/bench-cpu-f64-matmul.yml)
