# Exact portable k-NN on Apple M2 Pro, Intel Xeon and Neoverse-N2

GoAI fitted 4,000 float64 points in 20 dimensions and predicted labels for
512 held-out points using five Euclidean neighbors. The portable single-worker
time fell from 9.800 to 3.648 ms on M2 Pro,
from 11.987 to 5.061 ms on Intel Xeon, and from
16.623 to 5.194 ms on Neoverse-N2. Both Go revisions,
three scikit-learn configurations and SciPy cKDTree with uniform votes agreed
on every predicted label and every class vote share.

## Timings

Each cell gives the median milliseconds to fit a fresh classifier and predict
the held-out labels. Each host compared both Go revisions and all four external
configurations on the same fixtures, with the indicated worker limit. The last
column counts rounds in which GoAI was faster than the fastest individual
external configuration in that round.

| Host | Go build | Workers | Previous GoAI | Updated GoAI | scikit-learn auto | SciPy cKDTree with votes | GoAI wins |
|---|---|---:|---:|---:|---:|---:|---:|
| M2 Pro | portable | 1 | 9.800 | 3.648 | 3.857 | 9.541 | 12/12 |
| M2 Pro | portable | 12 | 1.947 | 0.913 | 2.236 | 2.829 | 12/12 |
| M2 Pro | simd | 1 | 2.425 | 1.949 | 3.960 | 9.568 | 12/12 |
| M2 Pro | simd | 12 | 0.628 | 0.623 | 2.180 | 2.814 | 12/12 |
| Intel Xeon 6975P-C | portable | 1 | 11.987 | 5.061 | 6.162 | 10.040 | 6/6 |
| Intel Xeon 6975P-C | portable | 4 | 5.604 | 2.522 | 3.809 | 4.924 | 6/6 |
| Intel Xeon 6975P-C | simd | 1 | 12.130 | 5.110 | 6.205 | 10.064 | 6/6 |
| Intel Xeon 6975P-C | simd | 4 | 5.672 | 2.601 | 3.858 | 4.876 | 6/6 |
| Neoverse-N2 | portable | 1 | 16.623 | 5.194 | 8.483 | 12.242 | 6/6 |
| Neoverse-N2 | portable | 4 | 6.094 | 1.904 | 4.006 | 6.418 | 6/6 |
| Neoverse-N2 | simd | 1 | 16.268 | 5.232 | 8.447 | 13.492 | 6/6 |
| Neoverse-N2 | simd | 4 | 5.714 | 1.900 | 4.002 | 4.841 | 6/6 |

The previous revision was `38adb20e` and the measured update was
`e416124c`. Both used Go 1.27.4 with cgo disabled. The SIMD builds also
set `GOEXPERIMENT=simd`. All hosts used scikit-learn 1.9.1, SciPy 1.18.1
and NumPy 2.5.5. On this fixture scikit-learn auto selected brute force.
The raw data includes the explicit scikit-learn ball-tree and KD-tree
configurations, fitting alone and prediction with a fitted model.
[All 1,728 observations](samples.csv).

- Apple M2 Pro had 32 GiB of unified memory and ran macOS 27.0.1 with Python
  3.14.7. Twelve rotated rounds timed 32 operations after warmup.
- The Ubuntu 24.04 runners reported four available CPUs on Intel Xeon 6975P-C and
  Neoverse-N2. Each ran six rotated rounds of 16 operations per observation.
  Both Linux runners used Python 3.14.10. [Native Linux run, logs and CSV artifacts](https://github.com/jxsl13/goai/actions/runs/47059371943).

On M2 Pro, the additional projection work increased one-worker SIMD fit time
from 0.188 to 0.320 ms. Prediction on a fitted model fell from 2.228 to
1.626 ms. With twelve workers the combined operation was close at 0.628 and
0.623 ms.

An earlier Linux amd64 run used an AMD EPYC 7763 with four available CPUs.
It tested `c5c8a607`, before parallel index construction, against the same
baseline. Portable single-worker fit plus prediction took 7.780 ms for GoAI,
9.437 ms for scikit-learn auto and 15.597 ms for SciPy with votes. With
four workers the times were 4.012, 5.683 and 7.574 ms respectively.
[Initial AMD observations](amd-epyc-initial.csv) and [host record](https://github.com/jxsl13/goai/actions/runs/47058009986).

## Implementation and accuracy

On portable 64-bit Go, each word holds four seven-bit coordinates in 16-bit
lanes. Reversing the query lanes places the four-term dot product in the high
16 bits of the unsigned product. Each coefficient of the multiplication is at
most 4 × 127² = 64,516, so lower coefficients cannot carry into that result.
The Apple ARM64 SIMD build uses unsigned byte dot products when supported.

Fit centers each feature and establishes a common scale. It orders points by
their projection on a unit vector between two separated training points.
Prediction starts from a nearby tile, bounds its search interval with the
current Euclidean radius and uses the two encoding residual norms to screen
integer distances. The final heap ranks original float64 distances and breaks
ties by training index. Tests exercise full-width packed products, projection
boundaries, clipped queries, rounded ties, tail dimensions, varied magnitudes
and concurrent first use of the fallback index.

The packed route covers Euclidean models with at least 256 rows, 16–128
features, and up to 16 neighbors on supported builds. A sample tests whether
points that share a coordinate bin also stay close in the other dimensions.
Near-collinear data continues to use the ball tree. Nonfinite or extreme
queries can construct a full-sort fallback on first use.

## M2 Pro geometry controls

Six alternating process pairs timed 32 fits or predictions. Predictions covered
128 held-out rows. The table gives median milliseconds for portable prediction.
The raw controls also include the ARM64 SIMD build, fitting time, allocated
bytes and allocation counts. [All 864 geometry observations](geometry.csv).

| Training rows | Features | Geometry | Previous, 1 worker | Updated, 1 worker | Previous, 12 workers | Updated, 12 workers |
|---:|---:|---|---:|---:|---:|---:|
| 512 | 20 | uniform | 0.556 | 0.303 | 0.143 | 0.098 |
| 4000 | 20 | uniform | 4.922 | 1.259 | 0.788 | 0.266 |
| 4000 | 20 | line | 0.082 | 0.082 | 0.053 | 0.052 |
| 4000 | 20 | grid | 4.748 | 1.250 | 0.771 | 0.263 |
| 16384 | 20 | blobs | 6.902 | 2.644 | 1.115 | 0.480 |
| 4000 | 64 | blobs | 5.069 | 2.112 | 0.811 | 0.400 |
| 4000 | 64 | line | 0.205 | 0.208 | 0.081 | 0.081 |
| 4000 | 64 | uniform | 14.489 | 3.169 | 2.152 | 0.545 |
| 4000 | 8 | blobs | 0.896 | 0.895 | 0.205 | 0.207 |

## Reproduction

The manual Linux workflow accepts a baseline commit and records the CPU model,
toolchain, interpreter, package versions and raw samples on both runner types.
[Benchmark workflow](../../../../../.github/workflows/bench-knn.yml).

```sh
git worktree add --detach /tmp/goai-portable-knn-before 38adb20e
(cd /tmp/goai-portable-knn-before && CGO_ENABLED=0 GOTOOLCHAIN=go1.27.4 go test -c -o /tmp/knn-before.test ./classic)
CGO_ENABLED=0 GOTOOLCHAIN=go1.27.4 go test -c -o /tmp/knn.test ./classic
python testdata/bench_knn.py /tmp/knn.test --baseline /tmp/knn-before.test --scipy --workers 1 --rounds 12 --iterations 32 --csv /tmp/knn-one.csv
python testdata/bench_knn.py /tmp/knn.test --baseline /tmp/knn-before.test --scipy --workers 12 --rounds 12 --iterations 32 --csv /tmp/knn-twelve.csv
GOMAXPROCS=1 /tmp/knn.test -test.run='^$' -test.bench='^BenchmarkKNNIndexGeometry$' -test.benchtime=32x -test.benchmem
```

Set `GOEXPERIMENT=simd` for both builds to repeat the SIMD comparison.
