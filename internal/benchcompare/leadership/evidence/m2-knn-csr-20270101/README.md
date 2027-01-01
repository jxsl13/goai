# Sparse nearest-neighbor classification and regression

Apple M2 Pro, darwin/arm64, Go 1.27.5, NumPy 2.5.1, SciPy 1.18.0
and scikit-learn 1.9.0. The [examples](../../../../../classic/example_test.go)
show direct CSR fitting and prediction for both estimators.

## Search

A posting list identifies training rows containing each column.
As in [sparse DBSCAN](../m2-dbscan-csr-20270101/README.md), hashing
can add candidates but cannot remove a shared column. A worker marks
each visited row once per query. Search starts with a query coordinate
chosen by magnitude and posting length. After inspecting its list,
any unseen row must pay the cost of omitting that coordinate. A
strict bound can therefore end the search early. Search then visits
the remaining columns in order. If combined list lengths exceed the
training row count, it checks unvisited rows directly.

At the end of the posting search the remaining training rows have
disjoint support from the query. A min-heap of training norms permits
pruning entire subtrees. For at most 65536 combined terms, summing
nonnegative terms in two orders gives a relative rounding allowance
below 1e-10. An absolute allowance of 1e-280 covers subnormal terms.
A surviving candidate always uses the ordered distance calculation.
Euclidean ranking uses rounded square roots and ties prefer earlier
training rows.

CSR fitting copies the training data. The existing dense fit can
also build this index for sparse training sets of at least 256 rows
and 96 to 4096 columns. Its original training rows remain available
for fallback on nonfinite queries. One worker can retain a pooled
visit stamp per training row up to 65536 rows. Sparse queries against
other fitted indexes use a reusable dense row per worker.

## Measurements

The [classifier benchmarks](../../../../../classic/knn_sparse_workload_test.go)
use distinct held-out queries and uniform votes. They reuse the
[DBSCAN generator](../../../../../classic/dbscan_workload_test.go)
with training labels cycling through five classes, seven for many,
scattered and neighbors. Taxi, wideL1 and neighbors use Manhattan
distance. Other cases use Euclidean distance. The CSV files give
the feature, training, neighbor and query counts. Tests also cover
regression, inverse-distance weights, vote shares, conflicting ties,
empty rows, extreme distances and stamp rollover.

Times in microseconds per call are medians of three interleaved
120 ms samples per build. Ratios divide dense API prediction at
97b786b39 by the new dense API prediction. Dense fit includes any
automatic compression. CSR timings assume preconverted inputs.
Prediction includes validation and output allocation. Allocation
logs cover [native one](ks-1.txt), [native twelve](ks-12.txt),
[portable one](kspurego-1.txt) and [portable twelve](kspurego-12.txt).

All nine exports matched the previous implementation byte for
byte with both input formats at each build and worker limit. The
native one-worker wideL1 prediction fell from 527.67 ms to 0.46 ms.
Fitting many through the dense API took 668 µs versus 536 µs before
the change. Prediction on the same case fell from 3239 to 2188 µs.
Short requests may not recover the extra fit cost.

| Case | Build | Workers | Prior fit | New fit | CSR fit | Prior predict | New predict | Ratio | CSR predict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| local | native | 1 | 353.9 | 407.6 | 92.5 | 1226.0 | 343.0 | 3.57× | 274.2 |
| taxi | native | 1 | 672.9 | 394.1 | 92.6 | 45369.8 | 563.9 | 80.46× | 496.7 |
| wide | native | 1 | 1320.3 | 580.5 | 96.2 | 4422.9 | 370.7 | 11.93× | 271.1 |
| wideL1 | native | 1 | 31406.6 | 576.8 | 97.0 | 527668.7 | 460.1 | 1146.77× | 356.0 |
| many | native | 1 | 535.9 | 667.8 | 187.3 | 3238.5 | 2187.9 | 1.48× | 1998.1 |
| scattered | native | 1 | 712.5 | 401.2 | 82.1 | 5141.7 | 2367.0 | 2.17× | 2209.2 |
| popular | native | 1 | 667.1 | 487.7 | 107.2 | 2237.2 | 382.4 | 5.85× | 312.1 |
| smallNorm | native | 1 | 283.2 | 285.8 | 70.2 | 878.7 | 382.1 | 2.30× | 331.6 |
| neighbors | native | 1 | 3561.2 | 197.1 | 46.4 | 31207.8 | 2064.4 | 15.12× | 1964.0 |
| local | native | 12 | 260.4 | 195.0 | 91.8 | 277.8 | 99.8 | 2.78× | 84.8 |
| taxi | native | 12 | 663.2 | 194.4 | 92.2 | 6313.2 | 150.2 | 42.02× | 130.2 |
| wide | native | 12 | 872.9 | 246.2 | 95.6 | 837.0 | 124.7 | 6.71× | 85.2 |
| wideL1 | native | 12 | 10809.4 | 248.2 | 95.3 | 66776.5 | 139.1 | 479.95× | 96.8 |
| many | native | 12 | 450.4 | 334.8 | 192.4 | 578.3 | 363.2 | 1.59× | 343.3 |
| scattered | native | 12 | 491.4 | 182.2 | 81.3 | 1027.2 | 409.4 | 2.51× | 360.4 |
| popular | native | 12 | 446.6 | 222.7 | 105.7 | 447.1 | 128.6 | 3.48× | 99.0 |
| smallNorm | native | 12 | 226.5 | 159.4 | 69.0 | 220.3 | 110.5 | 1.99× | 94.6 |
| neighbors | native | 12 | 1479.4 | 130.8 | 45.9 | 4502.2 | 363.4 | 12.39× | 344.1 |
| local | purego | 1 | 947.9 | 537.3 | 95.5 | 13629.1 | 345.4 | 39.46× | 277.9 |
| taxi | purego | 1 | 8196.9 | 536.7 | 94.1 | 119762.2 | 571.4 | 209.60× | 504.0 |
| wide | purego | 1 | 3865.3 | 900.8 | 97.7 | 68565.0 | 404.5 | 169.49× | 272.4 |
| wideL1 | purego | 1 | 31191.0 | 901.3 | 95.8 | 533772.7 | 490.7 | 1087.73× | 352.4 |
| many | purego | 1 | 1346.5 | 895.4 | 179.3 | 25237.8 | 2156.5 | 11.70× | 2028.4 |
| scattered | purego | 1 | 1957.0 | 600.6 | 84.6 | 42278.2 | 2316.4 | 18.25× | 2186.1 |
| popular | purego | 1 | 1903.7 | 686.6 | 105.9 | 29470.7 | 406.8 | 72.44× | 314.1 |
| smallNorm | purego | 1 | 736.3 | 394.5 | 69.9 | 8946.2 | 387.6 | 23.08× | 327.0 |
| neighbors | purego | 1 | 3584.8 | 267.6 | 46.2 | 31211.8 | 2041.1 | 15.29× | 1956.1 |
| local | purego | 12 | 546.0 | 233.6 | 92.3 | 2067.7 | 101.0 | 20.47× | 85.5 |
| taxi | purego | 12 | 2819.7 | 230.8 | 90.6 | 16954.5 | 151.2 | 112.17× | 131.7 |
| wide | purego | 12 | 2051.3 | 304.0 | 95.9 | 11102.4 | 128.8 | 86.23× | 85.1 |
| wideL1 | purego | 12 | 11114.1 | 301.5 | 95.9 | 67785.3 | 149.7 | 452.86× | 96.6 |
| many | purego | 12 | 932.3 | 386.4 | 191.7 | 4119.4 | 362.7 | 11.36× | 344.8 |
| scattered | purego | 12 | 1079.9 | 232.8 | 81.8 | 6342.4 | 400.8 | 15.83× | 367.6 |
| popular | purego | 12 | 1032.1 | 267.7 | 104.0 | 4336.5 | 130.5 | 33.23× | 100.1 |
| smallNorm | purego | 12 | 489.8 | 178.4 | 69.4 | 1521.0 | 112.8 | 13.49× | 94.6 |
| neighbors | purego | 12 | 1472.5 | 136.8 | 46.8 | 4496.6 | 360.6 | 12.47× | 349.2 |

## External comparison

The [driver](../../../knn_sparse_compare.py) measures five warmed
samples on preconverted CSR for both libraries. Scikit-learn uses
its brute-force sparse classifier. Ratios divide scikit-learn
prediction time by GoAI prediction time. Worker limits apply to
GOMAXPROCS, n_jobs and native thread pools. See [one-worker](ks-1.csv)
and [twelve-worker](ks-12.csv) times in nanoseconds. The table uses
microseconds.

All nine sets of predicted labels matched scikit-learn at both
worker limits. At one worker the ratios ranged from 1.25× to 51.53×.
The twelve-worker runs include substantial dispatch overhead for
scikit-learn on several short batches. These are end-to-end public
calls, including input checks and output allocation.

| Case | Workers | GoAI fit | sklearn fit | GoAI predict | sklearn predict | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| local | 1 | 94.5 | 243.2 | 272.5 | 4015.3 | 14.74× |
| many | 1 | 180.7 | 301.1 | 2031.1 | 14913.5 | 7.34× |
| neighbors | 1 | 47.1 | 220.2 | 1962.6 | 5203.9 | 2.65× |
| popular | 1 | 105.1 | 242.9 | 310.2 | 4377.0 | 14.11× |
| scattered | 1 | 82.5 | 242.8 | 2193.5 | 2747.0 | 1.25× |
| smallNorm | 1 | 70.8 | 225.2 | 326.2 | 1686.1 | 5.17× |
| taxi | 1 | 92.5 | 231.4 | 495.8 | 18593.3 | 37.50× |
| wide | 1 | 96.3 | 232.3 | 270.4 | 3795.5 | 14.04× |
| wideL1 | 1 | 96.5 | 231.3 | 355.9 | 18338.9 | 51.53× |
| local | 12 | 93.7 | 248.5 | 87.0 | 16721.7 | 192.25× |
| many | 12 | 193.0 | 311.9 | 345.0 | 24731.9 | 71.68× |
| neighbors | 12 | 47.8 | 220.2 | 347.3 | 5135.3 | 14.79× |
| popular | 12 | 107.2 | 240.8 | 101.2 | 16048.5 | 158.56× |
| scattered | 12 | 81.9 | 262.0 | 362.3 | 18030.3 | 49.77× |
| smallNorm | 12 | 69.1 | 235.1 | 94.3 | 14293.4 | 151.64× |
| taxi | 12 | 94.2 | 245.5 | 134.2 | 18884.4 | 140.68× |
| wide | 12 | 95.2 | 247.3 | 86.5 | 19123.5 | 221.21× |
| wideL1 | 12 | 96.0 | 239.8 | 98.1 | 18200.5 | 185.46× |

## Reproduction

Run at this revision from the repository root with the Python
dependencies listed above and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 97b786b39
cp classic/knn_sparse_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/old" "$tmp/new"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./classic -o "$tmp/old$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  for p in 1 12; do
    GOAI_KNN_SPARSE="$tmp/old" GOMAXPROCS=$p "$tmp/old$tag.test" -test.run '^TestExportSparseNeighbors$'
    for kind in Sparse CSR; do
      GOAI_KNN_SPARSE="$tmp/new" GOMAXPROCS=$p "$tmp/new$tag.test" -test.run "^TestExport${kind}Neighbors$"
      diff -qr "$tmp/old" "$tmp/new"
    done
    for v in old new new old old new; do
      echo "$v"
      GOMAXPROCS=$p "$tmp/$v$tag.test" -test.run '^$' -test.bench '^Benchmark(Sparse|CSR)Neighbors$' -test.benchmem -test.benchtime 120ms
    done
  done
done
for p in 1 12; do
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/knn_sparse_compare.py "$tmp/new.test" --workers "$p" --rounds 5
done
rm "$tmp/base/classic/knn_sparse_workload_test.go"
git worktree remove "$tmp/base"
```
