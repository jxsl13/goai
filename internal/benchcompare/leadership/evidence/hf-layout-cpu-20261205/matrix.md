# CPU matrix views on Apple Silicon, Xeon and Neoverse

At eight workers on Apple M2 Pro, the 128 × 576 by 576 × 1,536 checkpoint projection fell from 370.79 to 135.42 µs. Its caller-owned output required zero measured Go heap bytes per call, down from about 3.54 MB. PyTorch took 121.70 µs and NumPy took 121.91 µs. The same build reduced a padded product of two transpose views from 44.72 to 7.72 µs, ahead of both controls. [All medians and allocations](matrix.csv)

| M2 Pro, 8 workers | Previous Go µs | Current Go µs | NumPy µs | PyTorch µs |
| --- | ---: | ---: | ---: | ---: |
| 1 × 576 by 576 × 8,192, allocate | 2,126.73 | 211.04 | 189.00 | 185.45 |
| 8 × 576 by 576 × 576, reuse | 166.32 | 27.51 | 27.64 | 27.56 |
| 128 × 576 by 576 × 1,536, reuse | 370.79 | 135.42 | 121.91 | 121.70 |
| 512 × 576 by 576 × 1,536, reuse | 723.39 | 437.82 | 369.12 | 369.22 |
| 33 × 255 by 255 × 129, both transposed, reuse | 44.72 | 7.72 | 7.95 | 7.81 |
| Contiguous 128 × 576 by 576 × 1,536, reuse | 103.04 | 104.88 | 107.32 | 107.15 |

The native M2 Pro build lowered all 11 float32 view medians by at least 5% at each of one, four, eight and twelve workers. At eight workers it led both controls in four of the 13 medians, including one contiguous control. The differences around 27.5 µs on the eight-row case are smaller than normal timing variation. The two contiguous controls stayed within 5% of the previous revision at all four worker counts. [All five-sample batches](matrix-samples.csv)

## Portable Go and Linux

When a contiguous copy is necessary, GoAI gathers transpose views in cache-sized tiles. On the Xeon with four workers, the single-row 576 × 8,192 head fell from 11.37 to 5.67 ms with portable Go and from 10.61 to 4.11 ms with Go SIMD. NumPy took 0.33 ms. On Neoverse-N2 the same SIMD operation fell from 3.67 to 2.16 ms, with NumPy at 0.11 ms.

| Host and build | Workers | Faster by at least 5% | Slower by more than 5% | Faster than both controls |
| --- | ---: | ---: | ---: | ---: |
| M2 Pro, portable | 1 | 4/13 | 0/13 | 0/13 |
| M2 Pro, SIMD | 1 | 7/13 | 0/13 | 1/13 |
| M2 Pro, portable | 8 | 5/13 | 0/13 | 0/13 |
| M2 Pro, SIMD | 8 | 4/13 | 0/13 | 0/13 |
| Xeon 6975P-C, portable | 1 | 6/13 | 0/13 | 0/13 |
| Xeon 6975P-C, SIMD | 1 | 11/13 | 0/13 | 0/13 |
| Xeon 6975P-C, portable | 4 | 5/13 | 0/13 | 0/13 |
| Xeon 6975P-C, SIMD | 4 | 9/13 | 0/13 | 0/13 |
| Neoverse-N2, portable | 1 | 4/13 | 0/13 | 0/13 |
| Neoverse-N2, SIMD | 1 | 6/13 | 0/13 | 0/13 |
| Neoverse-N2, portable | 4 | 3/13 | 0/13 | 0/13 |
| Neoverse-N2, SIMD | 4 | 9/13 | 0/13 | 0/13 |

## Reproduction and interpretation

The native Go CPU backend calls Accelerate directly on supported float32 layouts when built with cgo and Go SIMD on Apple Silicon. It passes the input offsets, leading dimensions and transpose flags to SGEMM. Nonfinite native outputs use the prior materialized calculation. Other builds use the tiled gather if a copy is required. The measurements exercise the public allocating and destination-reuse paths. The unrelated float64 fixtures and isolated contiguous controls on Linux are included in the CSVs. [CPU implementation](../../../../../backend/cpu/gemm.go) · [Float32 shape definitions](../../../../../testdata/cpu_f32_view_shapes.csv)

The previous build is `7c3ec461` and the current build is `1d7cf81c`. Both ran the same fixture generator. Each engine warms up and calibrates the number of calls per timing batch. Every launch contributes five samples. The native M2 comparison rotates and reverses the order of four engines over eight rounds. The pure-Go comparisons interleave the previous and current portable and SIMD builds, NumPy and PyTorch over twelve rounds. Every float32 output from all builds matched the per-case SHA-256 digest on inputs with exactly representable sums. General float32 products can differ in rounding. [Per-case output digests](matrix-digests.csv) · [M2 host](m2-views-host.txt) · [Xeon host](x86-matrix-host.txt) · [Neoverse host](arm-matrix-host.txt) · [Linux workflow and original artifacts](https://github.com/jxsl13/goai/actions/runs/47508159135)

From the two revisions, compile the same Go CPU test worker into separate files. For the portable comparison set `CGO_ENABLED=0` and clear `GOEXPERIMENT`. The float32 fixture and harness come from the current revision.

```sh
GOTOOLCHAIN=go1.27.4 CGO_ENABLED=1 GOEXPERIMENT=simd go test -tags blas -c -o /tmp/current.test ./backend/cpu
(cd "$PREVIOUS_CHECKOUT" && GOTOOLCHAIN=go1.27.4 CGO_ENABLED=1 GOEXPERIMENT=simd go test -tags blas -c -o /tmp/previous.test ./backend/cpu)
python testdata/bench_cpu_f64.py --go previous=/tmp/previous.test --go current=/tmp/current.test \
  --dtype f32 --workers 8 --rounds 8 --shapes testdata/cpu_f32_view_shapes.csv --output matrix.csv
```
