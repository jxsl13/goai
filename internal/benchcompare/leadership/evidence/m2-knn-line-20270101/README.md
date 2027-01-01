# Single-feature nearest neighbors

Apple M2 Pro, darwin/arm64, Go 1.27.5, NumPy 2.5.1, SciPy 1.18.0
and scikit-learn 1.9.0. These [fixtures](../../../../../classic/knn_workload_test.go)
use held-out queries, uniform votes and three classes except for
wideVote, which uses five. Training and queries use seeded uniform
coordinates except for ties, which replaces training coordinates
with 48 repeated values. Each repeated value maps to a single class
so that differing library tie policies cannot change the comparison.
Separate Go tests use conflicting labels at the same coordinate.

| Case | Training | Queries | k | Distance |
|---|---:|---:|---:|---|
| small | 127 | 512 | 7 | Euclidean |
| one | 16384 | 1024 | 1 | Euclidean |
| line | 16384 | 1024 | 5 | Euclidean |
| lineL1 | 16384 | 1024 | 7 | Manhattan |
| ordered | 16384 sorted | 1024 | 17 | Euclidean |
| ties | 16384 | 1024 | 7 | Euclidean |
| sixty | 16384 | 1024 | 64 | Manhattan |
| hundred | 16384 | 512 | 101 | Euclidean |
| wideVote | 4096 | 128 | 513 | Manhattan |

## Search

Every query splits the sorted line into two streams with nondecreasing
distance. A merge yields the first k neighbors. When distances round to
a tie across the cutoff, a heap selects by original training index.
Retaining only the earliest k entries for any one coordinate preserves
the rank of every selected neighbor.

Uniform classifiers with k at least 12 can vote directly from a contiguous
window when both excluded neighbors are strictly farther than the most
distant endpoint. Otherwise the merge handles ties. Weighted votes,
regression and leave-one-out use the ranked path. The tests compare
ordered pairs and voting sets against a full distance sort for both
metrics, including underflow and overflow.

## Paired Go measurements

Fit and Predict times are in microseconds per call, with input generation
excluded. Each ratio divides the median at 1d1c56577 by the updated
median over three interleaved samples of 120 ms each. Allocation logs
cover [native one](k-1.txt), [native twelve](k-12.txt),
[portable one](kpurego-1.txt) and [portable twelve](kpurego-12.txt).

| Case | Build | Workers | Fit before | Fit after | Fit ratio | Predict before | Predict after | Predict ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| one | native | 1 | 385.45 | 256.75 | 1.50× | 56.70 | 50.84 | 1.12× |
| line | native | 1 | 389.50 | 245.19 | 1.59× | 131.57 | 77.83 | 1.69× |
| lineL1 | native | 1 | 389.46 | 236.66 | 1.65× | 165.41 | 90.98 | 1.82× |
| ordered | native | 1 | 354.87 | 187.85 | 1.89× | 373.34 | 72.99 | 5.11× |
| ties | native | 1 | 196.95 | 157.30 | 1.25× | 2165.56 | 77.65 | 27.89× |
| sixty | native | 1 | 388.44 | 240.44 | 1.62× | 2455.58 | 213.51 | 11.50× |
| hundred | native | 1 | 2959.26 | 233.87 | 12.65× | 3238.44 | 138.35 | 23.41× |
| wideVote | native | 1 | 10.07 | 39.38 | 0.26× | 4792.02 | 76.97 | 62.26× |
| small | native | 1 | 7.30 | 1.43 | 5.11× | 106.64 | 28.49 | 3.74× |
| one | native | 12 | 362.79 | 245.34 | 1.48× | 37.38 | 33.08 | 1.13× |
| line | native | 12 | 362.81 | 233.72 | 1.55× | 59.48 | 44.92 | 1.32× |
| lineL1 | native | 12 | 366.32 | 228.97 | 1.60× | 66.80 | 48.84 | 1.37× |
| ordered | native | 12 | 326.11 | 181.28 | 1.80× | 102.63 | 43.87 | 2.34× |
| ties | native | 12 | 181.17 | 152.75 | 1.19× | 385.34 | 45.55 | 8.46× |
| sixty | native | 12 | 363.05 | 226.03 | 1.61× | 391.52 | 77.68 | 5.04× |
| hundred | native | 12 | 1246.01 | 228.17 | 5.46× | 489.89 | 60.37 | 8.11× |
| wideVote | native | 12 | 10.00 | 39.24 | 0.25× | 663.72 | 44.72 | 14.84× |
| small | native | 12 | 6.89 | 1.42 | 4.87× | 52.94 | 22.53 | 2.35× |
| one | purego | 1 | 371.65 | 249.59 | 1.49× | 61.02 | 50.14 | 1.22× |
| line | purego | 1 | 371.80 | 237.90 | 1.56× | 127.37 | 82.18 | 1.55× |
| lineL1 | purego | 1 | 371.45 | 235.72 | 1.58× | 160.76 | 95.38 | 1.69× |
| ordered | purego | 1 | 334.75 | 189.74 | 1.76× | 357.42 | 75.83 | 4.71× |
| ties | purego | 1 | 182.60 | 160.32 | 1.14× | 2190.41 | 77.76 | 28.17× |
| sixty | purego | 1 | 371.83 | 237.54 | 1.57× | 2342.01 | 213.88 | 10.95× |
| hundred | purego | 1 | 2826.31 | 237.10 | 11.92× | 3103.55 | 138.60 | 22.39× |
| wideVote | purego | 1 | 9.68 | 39.15 | 0.25× | 4595.17 | 76.76 | 59.86× |
| small | purego | 1 | 7.01 | 1.43 | 4.92× | 103.48 | 28.98 | 3.57× |
| one | purego | 12 | 358.60 | 246.81 | 1.45× | 38.64 | 34.13 | 1.13× |
| line | purego | 12 | 362.41 | 232.54 | 1.56× | 59.46 | 46.05 | 1.29× |
| lineL1 | purego | 12 | 361.38 | 230.79 | 1.57× | 66.33 | 50.67 | 1.31× |
| ordered | purego | 12 | 323.29 | 173.37 | 1.86× | 103.85 | 44.68 | 2.32× |
| ties | purego | 12 | 175.87 | 153.21 | 1.15× | 412.30 | 45.36 | 9.09× |
| sixty | purego | 12 | 362.22 | 223.53 | 1.62× | 391.58 | 77.62 | 5.04× |
| hundred | purego | 12 | 1256.10 | 224.88 | 5.59× | 491.16 | 60.11 | 8.17× |
| wideVote | purego | 12 | 10.05 | 38.65 | 0.26× | 661.91 | 44.39 | 14.91× |
| small | purego | 12 | 6.92 | 1.41 | 4.91× | 52.67 | 23.17 | 2.27× |

The previous wideVote fit deferred selection until prediction.
Building a sorted index increases native one-worker fit time from
10 to 39 µs. A fit plus one 128-query batch fell from about 4802
to 116 µs by summing the separate medians. Shorter batches may not
recover the fit cost. The bucket table grows from one offset per
eight training rows to one per four. Duplicate compaction reduces
the search space while retaining the backing array.

## Independent measurements

Each row compares median prediction time in microseconds over three
samples. SciPy uses cKDTree with NumPy voting. Scikit-learn uses
KNeighborsClassifier with automatic backend selection. The ratio
divides the faster external time by GoAI time at the same worker
limit. Parallel overhead can dominate these small queries. The
[one-worker](k-1.csv) and [twelve-worker](k-12.csv) files also include
fit times. SciPy times index construction alone. Both classifiers
also encode the labels.

| Case | Workers | GoAI | SciPy | sklearn | Ratio |
|---|---:|---:|---:|---:|---:|
| hundred | 1 | 137.72 | 2437.67 | 3242.33 | 17.70× |
| line | 1 | 76.31 | 517.00 | 989.08 | 6.78× |
| lineL1 | 1 | 89.71 | 557.88 | 1101.75 | 6.22× |
| one | 1 | 49.97 | 402.83 | 742.88 | 8.06× |
| ordered | 1 | 71.64 | 794.96 | 1198.92 | 11.10× |
| sixty | 1 | 212.77 | 2985.21 | 3921.46 | 14.03× |
| small | 1 | 27.82 | 180.88 | 559.33 | 6.50× |
| ties | 1 | 77.14 | 1232.33 | 2064.04 | 15.98× |
| wideVote | 1 | 79.94 | 3722.12 | 5218.75 | 46.56× |
| hundred | 12 | 60.50 | 872.17 | 17279.50 | 14.42× |
| line | 12 | 44.47 | 642.38 | 16756.25 | 14.45× |
| lineL1 | 12 | 48.22 | 730.79 | 16905.50 | 15.16× |
| one | 12 | 32.98 | 656.25 | 16677.38 | 19.90× |
| ordered | 12 | 44.80 | 794.83 | 17280.83 | 17.74× |
| sixty | 12 | 77.89 | 1258.29 | 17937.88 | 16.15× |
| small | 12 | 21.91 | 605.25 | 16756.46 | 27.62× |
| ties | 12 | 45.34 | 868.00 | 16845.04 | 19.14× |
| wideVote | 12 | 44.56 | 1411.83 | 14345.79 | 31.69× |

## Reproduction

From this revision, copy the shared harness to the baseline before
building. The exports compare training rows, labels, queries and
predictions byte for byte. The Python driver checks every predicted
label on warmup and each timed call.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 1d1c56577
cp classic/knn_workload_test.go "$tmp/base/classic/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./classic -o "$tmp/old$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  for v in old new; do
    dir="$tmp/$v$tag"
    mkdir "$dir"
    GOAI_KNN_WORKLOAD_DIR="$dir" "$dir.test" -test.run '^TestExportKNNLines$'
    diff -qr "$tmp/old" "$dir"
  done
  for p in 1 12; do
    for v in old new new old old new; do
      echo "$v"
      GOMAXPROCS=$p "$tmp/$v$tag.test" -test.run '^$' -test.bench '^BenchmarkKNNLine$' -test.benchmem -test.benchtime 120ms
    done
  done
done
for p in 1 12; do
  VECLIB_MAXIMUM_THREADS=$p python3 testdata/bench_knn_workloads.py "$tmp/new.test" --line --include-fit --rounds 3 --workers "$p"
done
git -C "$tmp/base" restore classic/knn_workload_test.go
git worktree remove "$tmp/base"
```
