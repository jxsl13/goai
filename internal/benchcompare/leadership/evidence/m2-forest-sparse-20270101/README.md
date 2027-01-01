# Sparse random forest classification

Apple M2 Pro, Go 1.27.5 darwin/arm64, NumPy 2.5.1, SciPy 1.18.0
and scikit-learn 1.9.0. See the [API example](../../../../../classic/example_test.go)
and [fixtures](../../../../../classic/forest_sparse_workload_test.go).

## Method

The classifier sorts stored entries once by feature and value.
Each worker counts occurrences of the original rows in its node,
including repeated bootstrap draws. For each sampled feature it
expands only the entries present at that node into a reusable buffer.
This recovers the dense multiset in sorted order. The sparse CART
sweep skips implicit zeros and applies the same gain bounds as the
standalone tree. Feature selection restores only the displaced
positions in the partial Fisher-Yates shuffle.

Fit tries this path after the binary check, with at least four trees,
128 to 2^26 rows and 64 to 4096 columns. Compression checks every row
for at most 32 nonzeros and at most one eighth overall occupancy.
FitCSR accepts sparse rows directly. Fully stored rows borrow dense
views. Each worker needs space proportional to the sample count.
For widths above 2^20 the feature index uses binary search and a
partial shuffle can store its displaced positions in a map.

PredictCSR gathers tiles of 32 queries for the existing voting
kernels when there are at least 16 trees, at least 32 queries and
at most 2048 features. Each worker can reuse up to 512 KiB for
the tile. Other sparse batches use a single scratch row per worker
or direct split lookups above 65536 features.

## Measurements

The [data generator](../../../../../classic/tree_sparse_workload_test.go)
uses PCG seeds 1234 and 733 for Gaussian background draws, with a
positive class coordinate in topics, wide, entropy and all. Signed
varies the sign and magnitude. Quantized rounds background values.
Noisy has no class signal and control is dense. All uses every
feature at each split. Other cases sample the integer square root of
the feature count. Each fit uses seed 17 and 8 to 32 bootstrap trees.

The Go columns report medians of three interleaved samples targeting
120 ms each. Fit times are milliseconds. Speedup divides dense time
at fa27e251f by new dense time including compression. Query time
is microseconds per 1024 held-out CSR rows. Logs include allocations
after warm-up, excluding retained pool capacity.

The [comparison driver](../../../cart_sparse_compare.py) times both Go
APIs again and measures scikit-learn fits after one warm-up. The last
two columns divide scikit-learn time by GoAI time with the same worker
limit, comparing dense to dense and CSC to CSR. Input conversion to
scikit-learn's float32 formats and GoAI CSR occurs before timing.
GoAI uses float64. Worker counts set GOMAXPROCS, n_jobs and library
thread limits. Parallel dispatch costs are included. Both libraries use
the same depth, tree count, candidate count and impurity criterion.

| Case | Build | Workers | Prior ms | Dense ms | Speedup | CSR ms | Query µs | sklearn dense / dense | sklearn CSC / CSR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| topics | native | 1 | 242.725 | 21.264 | 11.41× | 20.737 | 290.6 | 3.35× | 2.47× |
| wide | native | 1 | 388.265 | 4.767 | 81.44× | 4.229 | 315.4 | 8.27× | 4.14× |
| signed | native | 1 | 49.842 | 8.860 | 5.63× | 8.431 | 180.8 | 3.30× | 2.81× |
| entropy | native | 1 | 170.869 | 7.161 | 23.86× | 6.796 | 195.2 | 5.00× | 3.99× |
| quantized | native | 1 | 238.311 | 16.539 | 14.41× | 15.773 | 291.4 | 3.71× | 1.79× |
| noisy | native | 1 | 207.994 | 7.335 | 28.36× | 7.067 | 236.8 | 4.38× | 2.91× |
| all | native | 1 | 27.442 | 3.835 | 7.16× | 3.679 | 81.6 | 4.42× | 2.16× |
| control | native | 1 | 9.296 | 9.574 | 0.97× | 9.699 | 182.0 | 4.20× | 5.19× |
| topics | native | 12 | 32.415 | 3.456 | 9.38× | 3.386 | 117.1 | 11.05× | 11.46× |
| wide | native | 12 | 51.058 | 1.192 | 42.85× | 1.042 | 137.0 | 39.28× | 46.08× |
| signed | native | 12 | 6.818 | 1.710 | 3.99× | 1.706 | 86.3 | 22.14× | 22.96× |
| entropy | native | 12 | 22.022 | 1.355 | 16.26× | 1.360 | 93.9 | 28.49× | 29.34× |
| quantized | native | 12 | 32.479 | 2.953 | 11.00× | 2.961 | 111.4 | 12.85× | 12.88× |
| noisy | native | 12 | 26.631 | 1.450 | 18.37× | 1.496 | 95.7 | 27.75× | 27.57× |
| all | native | 12 | 5.159 | 0.951 | 5.42× | 0.885 | 57.6 | 23.86× | 22.14× |
| control | native | 12 | 1.810 | 1.909 | 0.95× | 1.924 | 131.6 | 10.94× | 11.44× |
| topics | purego | 1 | 256.116 | 21.601 | 11.86× | 20.597 | 721.4 | 3.72× | 2.59× |
| wide | purego | 1 | 415.614 | 5.059 | 82.15× | 4.204 | 566.2 | 8.97× | 4.49× |
| signed | purego | 1 | 51.122 | 8.858 | 5.77× | 8.339 | 500.7 | 3.32× | 3.14× |
| entropy | purego | 1 | 175.992 | 7.057 | 24.94× | 6.602 | 505.9 | 5.18× | 4.40× |
| quantized | purego | 1 | 245.860 | 16.527 | 14.88× | 15.625 | 708.9 | 3.80× | 2.53× |
| noisy | purego | 1 | 208.734 | 7.411 | 28.16× | 7.069 | 683.6 | 4.56× | 3.39× |
| all | purego | 1 | 27.195 | 3.891 | 6.99× | 3.658 | 84.0 | 4.60× | 3.84× |
| control | purego | 1 | 9.537 | 9.543 | 1.00× | 9.649 | 312.9 | 4.46× | 5.71× |
| topics | purego | 12 | 31.510 | 3.343 | 9.43× | 3.156 | 194.5 | 10.27× | 10.86× |
| wide | purego | 12 | 49.083 | 1.108 | 44.30× | 0.960 | 160.4 | 31.81× | 35.07× |
| signed | purego | 12 | 6.644 | 1.637 | 4.06× | 1.619 | 144.1 | 20.88× | 21.66× |
| entropy | purego | 12 | 22.058 | 1.293 | 17.05× | 1.202 | 145.0 | 26.05× | 28.15× |
| quantized | purego | 12 | 30.360 | 2.981 | 10.19× | 2.710 | 181.9 | 12.03× | 11.35× |
| noisy | purego | 12 | 25.632 | 1.411 | 18.17× | 1.304 | 176.1 | 18.77× | 24.24× |
| all | purego | 12 | 5.181 | 0.903 | 5.74× | 0.825 | 55.5 | 15.96× | 21.61× |
| control | purego | 12 | 1.635 | 1.673 | 0.98× | 1.779 | 162.6 | 11.10× | 10.69× |

The existing dense API on wide fell from 388.27 ms to 4.77 ms at one
native worker while allocating about 23 KB more per fit. The dense
control took 3% longer with one native worker and 5% longer with
twelve. At twelve workers the sparse signed case had the smallest
native gain over the previous GoAI build at 3.99×.

## Correctness and limitations

Both GoAI fits matched the previous implementation byte for byte
across the eight cases, two builds and two worker counts. Exports
include roots, offsets, split thresholds, feature indices, leaf
predictions and held-out labels. The query benchmark checks CSR
predictions against dense predictions before timing. Additional
[tests](../../../../../classic/forest_csr_test.go) compare 324 sampled
trees and final random states to the original dense builder, including
unlimited depth, entropy, near ties and repeated bootstrap indices.

The scikit-learn results compare fit time at matching settings.
The libraries draw different samples and use different voting
rules, so these ratios do not establish equal-accuracy speedups.
The wide case in particular reached 80.18% held-out accuracy in
both GoAI versions and 99.71% in scikit-learn. Signed reached 76.46%
and 95.02% respectively. The CSV files include node counts, accuracy
and the number of differing labels. For small fits, parallel dispatch
can increase scikit-learn wall time substantially.

| Build | Workers | Go samples | Comparison |
|---|---:|---|---|
| Native | 1 | [log](fs-1.txt) | [CSV](fs-1.csv) |
| Native | 12 | [log](fs-12.txt) | [CSV](fs-12.csv) |
| Pure Go | 1 | [log](fspurego-1.txt) | [CSV](fspurego-1.csv) |
| Pure Go | 12 | [log](fspurego-12.txt) | [CSV](fspurego-12.csv) |

## Reproduction

Run from the repository root with the Python dependencies above.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" fa27e251f
cp classic/forest_sparse_workload_test.go "$tmp/base/classic/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./classic -o "$tmp/old$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  (cd classic && "$tmp/new$tag.test" -test.run 'ForestSparse|ExampleRandomForestClassifier')
  for p in 1 12; do
    for phase in old new new old old new; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^Benchmark(SparseForest|CSRForest|ForestQueryCSR)$' \
        -test.benchmem -test.benchtime 120ms
    done > "$tmp/fs$tag-$p.txt"
    VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/cart_sparse_compare.py \
      "$tmp/old$tag.test" "$tmp/new$tag.test" --forest --workers "$p" --rounds 3 > "$tmp/fs$tag-$p.csv"
  done
done
rm "$tmp/base/classic/forest_sparse_workload_test.go"
git worktree remove "$tmp/base"
```
