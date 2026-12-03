# Exact ball-tree construction on Apple M2 Pro

GoAI fitted a Euclidean five-neighbor classifier on 4,000 float64 rows with
20 features and predicted 512 held-out rows. The previous binary used
`e0940760`. Both Go revisions and all three scikit-learn configurations
agreed on every held-out label and class vote share. The host was a 32 GiB
Apple M2 Pro running macOS 27.0.1. Go was 1.27.4 with cgo disabled. Python
was 3.14.7 with scikit-learn 1.9.1 and NumPy 2.5.5.

## Portable Go and scikit-learn

Each cell gives the median of ten rotated rounds in milliseconds. One round
timed 24 operations after warmup. Fit uses a fresh estimator, predict uses an
already fitted estimator, and fit + predict measures both together. The
driver sets Go’s worker limit, scikit-learn’s job count and the native thread
pool limit to the indicated count.

| Workers | Engine | Fit | Predict 512 | Fit + predict 512 |
|---:|---|---:|---:|---:|
| 1 | Previous GoAI | 3.306 | 7.733 | 11.072 |
| 1 | Updated GoAI | 2.099 | 7.723 | 9.860 |
| 1 | scikit-learn auto (brute) | 0.287 | 3.548 | 3.855 |
| 1 | scikit-learn ball tree | 1.286 | 9.279 | 10.612 |
| 1 | scikit-learn KD tree | 1.173 | 13.812 | 15.060 |
| 12 | Previous GoAI | 3.317 | 1.170 | 4.647 |
| 12 | Updated GoAI | 0.802 | 1.180 | 1.948 |
| 12 | scikit-learn auto (brute) | 0.287 | 1.822 | 2.176 |
| 12 | scikit-learn ball tree | 1.387 | 16.846 | 18.650 |
| 12 | scikit-learn KD tree | 1.449 | 16.824 | 18.254 |

At 12 workers, GoAI completed fit and prediction faster than scikit-learn
auto in 8 of ten portable rounds. The
single-worker auto configuration led in all three operations. With Go’s ARM64
SIMD experiment enabled, the 12-worker fit plus prediction took
1.953 ms for GoAI and
2.207 ms for scikit-learn auto, with
GoAI ahead in 9 of ten rounds.
[All 600 timing observations](samples.csv).

## Construction and query controls

The builder partitions the point indices at the median of the widest feature.
It fully sorts small partitions and switches to sorting if a pivot discards
less than one eighth of the range. Independent subtrees can build concurrently.
Each worker owns its feature bounds and writes keys for its own point indices.
Leaves still contain up to 16 points, or more when all their coordinates coincide.

Full sorting determines the historical visit order for unordered distances.
The builder retains that order when the root centroid contains a nonfinite
coordinate. With finite training data the first query containing a NaN
constructs and caches the ordered index. Tests cover its concurrent first use,
serial and parallel construction, duplicate training points, median boundaries
and brute-force neighbors for off-training-set queries.

The existing 4,000-row benchmarks use a separate Gaussian fixture. Eight
alternating process pairs timed eight operations per observation. KNNPredict
queries the full training set. DBSCANFit includes index construction and all
radius queries. [All 96 control observations](controls.csv).

| Workers | Operation | Previous ms | Updated ms |
|---:|---|---:|---:|
| 1 | KNNFit | 3.171 | 2.165 |
| 1 | KNNPredict | 56.230 | 56.102 |
| 1 | DBSCANFit | 94.079 | 93.456 |
| 12 | KNNFit | 3.316 | 0.727 |
| 12 | KNNPredict | 7.850 | 7.879 |
| 12 | DBSCANFit | 14.574 | 12.016 |

## Reproduction

Build both binaries with the same Go compiler. Set `GOEXPERIMENT=simd` for
both builds when reproducing the SIMD comparison.

```sh
git worktree add --detach /tmp/goai-ball-before e0940760
(cd /tmp/goai-ball-before && CGO_ENABLED=0 GOTOOLCHAIN=go1.27.4 go test -c -o /tmp/ball-before.test ./classic)
CGO_ENABLED=0 GOTOOLCHAIN=go1.27.4 go test -c -o /tmp/ball.test ./classic
python testdata/bench_knn.py /tmp/ball.test --baseline /tmp/ball-before.test --workers 1 --rounds 10 --iterations 24 --csv /tmp/ball-one.csv
python testdata/bench_knn.py /tmp/ball.test --baseline /tmp/ball-before.test --workers 12 --rounds 10 --iterations 24 --csv /tmp/ball-twelve.csv
GOMAXPROCS=12 /tmp/ball.test -test.run='^$' -test.bench='^Benchmark(KNNPredict|KNNFit|DBSCANFit)$' -test.benchtime=8x -test.benchmem
```
