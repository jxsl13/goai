# Exact Euclidean k-NN with ARM dot products on M2 Pro

GoAI fitted 4,000 float64 points in 20 dimensions and predicted labels for
512 held-out points using five neighbors. With one worker a fresh fit and
prediction took 2.427 ms for GoAI, 3.854 ms for scikit-learn auto
and 9.545 ms for SciPy cKDTree with uniform votes. With
12 workers the same operation took 0.627, 2.209 and
2.821 ms respectively. All six configurations agreed on every
held-out label and every class vote share.

The machine was an Apple M2 Pro with 32 GiB of memory running macOS 27.0.1.
Both Go builds used Go 1.27.4 with SIMD enabled and cgo disabled. The previous
revision was `31c89c6f`. The external configurations used Python 3.14.7,
scikit-learn 1.9.1, SciPy 1.18.1 and NumPy 2.5.5.

## Complete-operation latency

The table gives median milliseconds per operation from twelve rounds. Each
round rotated the six configurations and timed 32 operations after a warmup.
Prediction reused a fitted estimator. Fit plus prediction created a fresh one.
The SciPy configuration included building the index, encoding the classes and
counting the votes in their corresponding timed operations. It requested five
neighbors, Euclidean distance and zero approximation tolerance.
[SciPy query parameters](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.query.html).

| Workers | Engine | Fit | Predict 512 | Fit + predict 512 |
|---:|---|---:|---:|---:|
| 1 | Previous GoAI | 2.077 | 7.676 | 9.794 |
| 1 | Updated GoAI | 0.188 | 2.234 | 2.427 |
| 1 | scikit-learn auto (brute) | 0.285 | 3.548 | 3.854 |
| 1 | scikit-learn ball tree | 1.287 | 9.272 | 10.608 |
| 1 | scikit-learn KD tree | 1.169 | 13.808 | 15.046 |
| 1 | SciPy cKDTree with uniform votes | 0.726 | 8.796 | 9.545 |
| 12 | Previous GoAI | 0.713 | 1.166 | 1.952 |
| 12 | Updated GoAI | 0.199 | 0.388 | 0.627 |
| 12 | scikit-learn auto (brute) | 0.287 | 1.847 | 2.209 |
| 12 | scikit-learn ball tree | 1.384 | 16.905 | 18.584 |
| 12 | scikit-learn KD tree | 1.402 | 16.912 | 18.374 |
| 12 | SciPy cKDTree with uniform votes | 0.893 | 2.077 | 2.821 |

GoAI completed fit and prediction faster than scikit-learn auto in
12/12 one-worker and 12/12 twelve-worker rounds.
Against the SciPy configuration the counts were 12/12
and 12/12. [All 432 observations](samples.csv).

## Screening and precision

Fit groups points into bins along the widest coordinate. It encodes each
coordinate as a byte using a common power-of-two scale and records the
largest norm of the training encoding errors. Prediction seeds a heap with
original float64 distances and uses the current neighbor radius to bound the
coordinate bins it searches. ARM UDOT computes integer dot products for
16 points at a time. The resulting integer squared distance and both
encoding-error norms bound which candidates can enter the heap. Each
surviving candidate is scored in original feature order in float64. Equal
rounded distances use the training index as their tie break.

The route requires a Darwin ARM64 SIMD build and a processor reporting the
dot-product feature. It handles Euclidean fits of at least 256 points, 16–128
features, and up to 16 neighbors. A sample tests whether points in the same
coordinate bin also stay close in the other dimensions. Nearly collinear
data, a narrow encoding range, nonfinite training values and extreme scales
take the ball-tree route. For a fitted packed index, the first query
outside the encoding range constructs a reusable full-sort ball tree.
Tests compare individual neighbors and distances against exhaustive search,
including duplicates, rounded ties, large and small magnitudes, tail tiles
and concurrent fallback queries.

## Geometry controls

Eight alternating process pairs timed 32 fits or predictions on each fixture.
Each prediction comprised 128 held-out rows. The table shows median prediction
times in milliseconds. The CSV also records fitting time, bytes and allocation
counts. [All 576 geometry observations](geometry.csv).

| Training rows | Features | Geometry | Previous, 1 worker | Updated, 1 worker | Previous, 12 workers | Updated, 12 workers |
|---:|---:|---|---:|---:|---:|---:|
| 512 | 20 | uniform | 0.556 | 0.240 | 0.142 | 0.084 |
| 4000 | 20 | uniform | 4.804 | 0.553 | 0.787 | 0.152 |
| 4000 | 20 | line | 0.082 | 0.082 | 0.052 | 0.053 |
| 4000 | 20 | grid | 4.660 | 0.555 | 0.767 | 0.151 |
| 16384 | 20 | blobs | 6.732 | 1.129 | 1.106 | 0.248 |
| 4000 | 64 | blobs | 5.067 | 1.628 | 0.808 | 0.309 |
| 4000 | 64 | line | 0.205 | 0.205 | 0.081 | 0.080 |
| 4000 | 64 | uniform | 14.465 | 1.285 | 2.149 | 0.263 |
| 4000 | 8 | blobs | 0.872 | 0.874 | 0.203 | 0.205 |

## Reproduction

Run from the repository root with the Python versions above. To run the
geometry benchmarks on the previous tree, copy the new benchmark fixture there.

```sh
git worktree add --detach /tmp/goai-knn-dot-before 31c89c6f
cp classic/knn_geometry_bench_test.go /tmp/goai-knn-dot-before/classic/
(cd /tmp/goai-knn-dot-before && CGO_ENABLED=0 GOTOOLCHAIN=go1.27.4 GOEXPERIMENT=simd go test -c -o /tmp/knn-dot-before.test ./classic)
CGO_ENABLED=0 GOTOOLCHAIN=go1.27.4 GOEXPERIMENT=simd go test -c -o /tmp/knn-dot.test ./classic
python testdata/bench_knn.py /tmp/knn-dot.test --baseline /tmp/knn-dot-before.test --scipy --workers 1 --rounds 12 --iterations 32 --csv /tmp/knn-one.csv
python testdata/bench_knn.py /tmp/knn-dot.test --baseline /tmp/knn-dot-before.test --scipy --workers 12 --rounds 12 --iterations 32 --csv /tmp/knn-twelve.csv
GOMAXPROCS=1 /tmp/knn-dot.test -test.run='^$' -test.bench='^BenchmarkKNNIndexGeometry$' -test.benchtime=32x -test.benchmem
```
