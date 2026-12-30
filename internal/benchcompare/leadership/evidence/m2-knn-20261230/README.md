# Exact k-nearest neighbors on Apple M2 Pro

Go 1.27.5 darwin/arm64, NumPy 2.5.1, SciPy 1.18.0, scikit-learn 1.9.0.
These synthetic fixtures use fixed-seed uniform float64 rows with cyclic
class labels and disjoint queries. They measure implementation cost.
The manyClasses case deliberately assigns a distinct class to each row.

## Fitted uniform label prediction

Each CSV gives median nanoseconds for a whole batch. Go uses five
100 ms benchmark samples. Python uses five timed calls after warm-up.
Both Python implementations must match every Go label before and after timing.
SciPy uses exact cKDTree queries and NumPy voting. scikit-learn uses
KNeighborsClassifier with automatic algorithm selection. The worker setting
controls GOMAXPROCS, cKDTree workers, sklearn n_jobs and native thread pool
limits. Thread startup, scheduling and voting costs differ between libraries.
Fit and input conversion are excluded.

| Manhattan features | Workers | GoAI ms | SciPy ms | sklearn ms |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 1 | 1.534 | 15.759 | 12.455 |
| 20 | 1 | 2.546 | 61.229 | 17.220 |
| 64 | 1 | 6.928 | 139.145 | 52.813 |
| 8 | 12 | 0.316 | 3.022 | 16.569 |
| 20 | 12 | 0.517 | 11.104 | 10.679 |
| 64 | 12 | 1.252 | 24.878 | 27.774 |

With one worker SciPy leads on low, medium and largeK, and sklearn
leads on wide. SciPy also leads on space at 12 workers. See
[one worker](compare-1.csv) and [12 workers](compare-12.csv) for all 13 cases.

## Reproduction

Run from the repository root with the Python dependencies above installed.

```sh
tmp=$(mktemp -d)
go test -c ./classic -o "$tmp/after.test"
for w in 1 12; do
  python3 testdata/bench_knn_workloads.py "$tmp/after.test" --workers "$w"
done
git worktree add --detach "$tmp/base" b33910a26
cp classic/knn_workload_test.go "$tmp/base/classic/"
(cd "$tmp/base" && go test -c ./classic -o "$tmp/before.test")
rm "$tmp/base/classic/knn_workload_test.go"
git worktree remove "$tmp/base"
for phase in before after after before after before before after before after; do
  echo "$phase"
  "$tmp/$phase.test" -test.run '^$' -test.bench '^Benchmark(KNNWorkload|KNNHeldOut|KNNOutputs)$' -test.benchtime=180ms -test.benchmem
done
```

The measured baseline binary was built before modifying production code
using the same benchmark functions. The fixture export test was added later.
The ARM64 Manhattan filter applies to sufficiently dispersed data with at
least 256 rows, 6 through 256 features and k up to 64. Portable builds use
the existing tree for this geometry. The query scratch, vote and ranking
changes apply across architectures.

## Go before and after

Medians from [five samples per revision](paired.txt) with 12 workers.
There was substantial run-to-run variation on the shared machine.
The eight-feature Euclidean case slowed down in this run.

| Predict workload | Before µs | After µs | Before / after |
| --- | ---: | ---: | ---: |
| mediumL1 | 1317 | 305 | 4.32× |
| denseL1 | 5812 | 443 | 13.11× |
| wideL1 | 17006 | 1212 | 14.03× |
| manyClasses | 1185 | 116 | 10.20× |
| largeK | 4325 | 1921 | 2.25× |
| tiny | 138 | 58 | 2.39× |
| medium | 798 | 890 | 0.90× |
| HeldOut | 343 | 346 | 0.99× |
