# Euclidean k-NN search and uniform voting

Apple M2 Pro, darwin/arm64, Go 1.27.5. Both workloads use 4,096
eight-feature uniform training rows and three cyclic labels. The
medium batch has 512 queries at k=5. The largeK batch has 64 at k=1,024.

## Go medians in milliseconds

Five samples per revision against 94d939443 on the same machine.
See the [one-worker](paired-1.txt) and [12-worker](paired-12.txt) logs.

| Workers | Case | Fit before | Fit after | Predict before | Predict after | Prediction speedup |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | medium | 1.387 | 0.144 | 4.573 | 1.396 | 3.27× |
| 12 | medium | 0.555 | 0.127 | 0.700 | 0.277 | 2.53× |
| 1 | largeK | 1.380 | 0.010 | 11.532 | 4.778 | 2.41× |
| 12 | largeK | 0.496 | 0.010 | 1.653 | 0.759 | 2.18× |

For large uniform votes, Fit can skip building the index because prediction
partitions all distances. The query buffer holds n candidates per worker
and can use up to eight times the space of the previous heap. Weighted
votes and regression still consume sorted neighbors.

## External comparisons

[One-worker](compare-1.csv) and [12-worker](compare-12.csv) medians
cover 13 fitted label prediction workloads. All labels matched both
libraries. The [fixture and timing protocol](../m2-knn-20261230/README.md)
is unchanged, including NumPy 2.5.1, SciPy 1.18.0 and scikit-learn 1.9.0.
With one worker, SciPy still led on low and sklearn led on wide.

| Workers | Case | GoAI ms | SciPy with voting ms | sklearn auto ms |
| ---: | --- | ---: | ---: | ---: |
| 1 | medium | 1.463 | 3.532 | 6.386 |
| 12 | medium | 0.265 | 1.215 | 17.172 |
| 1 | largeK | 4.831 | 9.306 | 10.896 |
| 12 | largeK | 0.747 | 1.895 | 17.755 |

## Search crossover

The [native](cross-normal.txt) and [pure Go](cross-purego.txt) sweeps
time both methods explicitly for 128 queries at k=5. Each point is a
single 100 ms benchmark sample. The threshold is conservative across
uniform, clustered and grid inputs on this host. For example, at 65,536
rows and eight features the native packed search won on uniform rows
but lost on the grid, so the final cutoff is ten features for that size.
The final cutoff change affects none of the 13 comparison workloads.
Other CPUs and distributions may have different crossovers.

## Reproduction

```sh
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 94d939443
(cd "$tmp/base" && go test -c ./classic -o "$tmp/before.test")
git worktree remove "$tmp/base"
go test -c ./classic -o "$tmp/after.test"
for workers in 1 12; do
  for phase in before after after before before after after before before after; do
    echo "$phase"
    GOMAXPROCS=$workers "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkKNNWorkload$/(^medium$|^largeK$)/' -test.benchtime=120ms -test.benchmem
  done
  python3 testdata/bench_knn_workloads.py "$tmp/after.test" --workers "$workers"
done
for tag in normal purego; do
  GOMAXPROCS=1 go test -tags "$tag" ./classic -run '^$' -bench KNNCrossover -benchtime=100ms
done
```
