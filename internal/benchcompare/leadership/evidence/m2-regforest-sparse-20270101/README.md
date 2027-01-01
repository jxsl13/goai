# Sparse random forest regression

Apple M2 Pro, Go 1.27.5 darwin/arm64, NumPy 2.5.1, SciPy 1.18.0
and scikit-learn 1.9.0. See the [API example](../../../../../classic/example_test.go)
and [fixtures](../../../../../classic/forest_reg_sparse_workload_test.go).

## Method

The default forest samples a third of the features at each node.
All trees share one sorted list per feature. Workers count repeated
bootstrap draws at each node. A weighted scan from both ends of a
feature list estimates the residual cost of each admissible cut.
Entries absent from this node do not participate in gap tests. Where
possible, small nodes mark their active columns to avoid scanning
lists that have no matching observations.

The [regression tree rounding bound](../../../../../classic/tree_bitreg.go)
screens only clear losers. Candidates within twice that allowance
are evaluated in original feature order. Replay visits individual
bootstrap draws and restores the original feature sort, including
signed zeros, equal values and the small-node comparison sort.
Stable partitions preserve the draw order used for each child's
mean and variance. When every feature is selected, the existing
standalone sparse builder handles the sampled rows instead. That
path computes leaf statistics in first-feature order.

The existing Fit API checks for compression after binary detection
with at least four trees, 128 to 2^24 samples and 64 to 4096 columns.
It requires a useful target range relative to the rounding allowance,
at most 32 nonzeros per row and at most one eighth occupancy overall.
FitCSR accepts compressed rows directly. Missing entries are positive
zero. Store negative zeros explicitly to reproduce signed-zero order.
Fully populated CSR uses dense views. PredictCSR gathers at most 32
rows per worker for up to 2048 features, then uses direct sparse
lookups on wider inputs.

## Measurements

The [generator](../../../../../classic/tree_reg_sparse_workload_test.go)
uses PCG seeds 1234 and 733 for Gaussian background draws with
replacement. Apart from noisy and control, each row has a further
draw among the first five coordinates. Quantized rounds background
values. Control uses dense inputs and offset adds one million to
the targets. The target depends on the first four features and
includes Gaussian noise. Each case holds out 1024 additional rows.
Forest seed 17 is fixed. All samples every feature at a split.

Go fit times are median milliseconds for three interleaved samples
targeting 120 ms each. The speedup divides dense time at 6b21262fb by
the new dense time including compression. Query time is microseconds
per 1024 CSR rows. Logs include allocation traffic after warm-up,
excluding retained pools.

The [driver](../../../cart_sparse_compare.py) measures GoAI again
and compares scikit-learn fits using the same data, depth, tree count
and number of candidate features. The last two ratios divide
scikit-learn time by GoAI time, matching dense to dense and CSC to
CSR. Both libraries start with prepared inputs. Python uses float32
features and float64 targets and measures three calls after warm-up.
Go uses float64 for both. Worker limits apply to GOMAXPROCS, n_jobs
and native thread pools. Parallel scheduling overhead is included.

| Case | Build | Workers | Prior ms | Dense ms | Speedup | CSR ms | Query µs | sklearn dense / dense | sklearn CSC / CSR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| narrow | native | 1 | 65.013 | 14.469 | 4.49× | 14.215 | 122.2 | 1.86× | 1.64× |
| topics | native | 1 | 231.262 | 15.759 | 14.67× | 15.261 | 118.1 | 2.93× | 1.72× |
| wide | native | 1 | 310.949 | 7.030 | 44.23× | 6.727 | 115.3 | 6.22× | 1.94× |
| quantized | native | 1 | 230.982 | 14.295 | 16.16× | 14.659 | 119.6 | 2.90× | 1.47× |
| noisy | native | 1 | 196.668 | 7.569 | 25.98× | 7.118 | 120.8 | 5.38× | 2.60× |
| offset | native | 1 | 26.636 | 27.250 | 0.98× | 18.836 | 62.7 | 0.33× | 0.36× |
| all | native | 1 | 39.735 | 8.522 | 4.66× | 8.458 | 65.5 | 2.52× | 2.03× |
| control | native | 1 | 15.023 | 15.031 | 1.00× | 15.410 | 184.1 | 2.24× | 3.59× |
| narrow | native | 12 | 8.829 | 2.331 | 3.79× | 2.463 | 73.4 | 7.66× | 7.56× |
| topics | native | 12 | 28.147 | 2.613 | 10.77× | 2.801 | 75.2 | 6.98× | 6.68× |
| wide | native | 12 | 41.229 | 1.188 | 34.70× | 1.280 | 76.3 | 15.12× | 14.06× |
| quantized | native | 12 | 26.421 | 2.487 | 10.62× | 2.968 | 75.4 | 7.52× | 6.10× |
| noisy | native | 12 | 24.191 | 1.384 | 17.48× | 1.585 | 74.2 | 13.29× | 10.05× |
| offset | native | 12 | 3.846 | 3.880 | 0.99× | 2.777 | 50.7 | 4.68× | 5.28× |
| all | native | 12 | 6.017 | 2.026 | 2.97× | 1.942 | 53.0 | 9.49× | 9.17× |
| control | native | 12 | 2.507 | 3.038 | 0.83× | 2.583 | 137.5 | 7.30× | 6.82× |
| narrow | purego | 1 | 65.108 | 14.570 | 4.47× | 14.074 | 308.6 | 1.86× | 1.67× |
| topics | purego | 1 | 230.689 | 16.685 | 13.83× | 15.206 | 276.8 | 2.91× | 1.71× |
| wide | purego | 1 | 310.878 | 7.361 | 42.23× | 6.705 | 202.8 | 6.14× | 1.98× |
| quantized | purego | 1 | 231.090 | 14.369 | 16.08× | 14.558 | 281.8 | 2.90× | 1.48× |
| noisy | purego | 1 | 204.686 | 7.718 | 26.52× | 7.068 | 306.9 | 5.32× | 2.60× |
| offset | purego | 1 | 28.436 | 27.320 | 1.04× | 18.848 | 141.5 | 0.32× | 0.36× |
| all | purego | 1 | 40.950 | 8.554 | 4.79× | 8.183 | 143.8 | 2.47× | 2.05× |
| control | purego | 1 | 15.620 | 15.169 | 1.03× | 15.156 | 260.2 | 2.23× | 3.59× |
| narrow | purego | 12 | 11.361 | 3.396 | 3.35× | 2.673 | 110.1 | 7.84× | 6.90× |
| topics | purego | 12 | 36.007 | 3.574 | 10.07× | 3.168 | 108.1 | 6.25× | 5.57× |
| wide | purego | 12 | 48.027 | 1.836 | 26.15× | 1.525 | 100.5 | 11.44× | 12.11× |
| quantized | purego | 12 | 36.753 | 3.080 | 11.93× | 3.504 | 113.2 | 6.81× | 5.67× |
| noisy | purego | 12 | 31.635 | 1.678 | 18.85× | 1.863 | 113.0 | 11.70× | 9.88× |
| offset | purego | 12 | 5.440 | 5.700 | 0.95× | 3.871 | 74.4 | 3.45× | 4.12× |
| all | purego | 12 | 7.634 | 2.548 | 3.00× | 2.237 | 76.7 | 9.53× | 8.59× |
| control | purego | 12 | 3.113 | 3.266 | 0.95× | 3.495 | 149.1 | 7.10× | 5.70× |

On wide with one native worker, fitting through the existing API
fell from 310.95 to 7.03 ms. Allocation traffic fell from 2.33 MB to
0.21 MB. On the offset case scikit-learn was faster with one worker
in both formats. At twelve native workers the dense control showed
a 21% slowdown in the short samples. A [longer repeat](rf-controls.txt)
with six interleaved 500 ms samples per build gave 3.14 ms before
and 3.09 ms after for control and 5.11 ms before and 5.14 ms after
for offset. Small differences on these controls are inconclusive.

Both APIs matched the prior exports byte for byte for all eight
cases in each build and worker configuration. The wide case had
held-out root mean squared error 0.420 for both GoAI revisions,
0.458 for dense scikit-learn and 0.456 for CSC. On narrow the
errors were 0.635 for GoAI and 0.594 for CSC.

## Verification

The export comparison checks the full serialized forest including
root offsets, thresholds, features, leaf values and held-out predictions
against the previous build. The CSR query benchmark checks predictions
against dense queries before timing. The [tests](../../../../../classic/forest_reg_csr_test.go)
also compare 384 bootstrap trees to the original builder, checking the
random state for subsampled splits. Cases cover large target offsets,
near ties, absent rows, signed zeros, empty queries and tile boundaries.

Scikit-learn and GoAI use different random streams and can grow
different trees at the same settings. The CSV files report node counts,
held-out root mean squared errors and maximum prediction differences.

| Build | Workers | Go samples | Comparison |
|---|---:|---|---|
| Native | 1 | [log](rf-1.txt) | [CSV](rf-1.csv) |
| Native | 12 | [log](rf-12.txt) | [CSV](rf-12.csv) |
| Pure Go | 1 | [log](rfpurego-1.txt) | [CSV](rfpurego-1.csv) |
| Pure Go | 12 | [log](rfpurego-12.txt) | [CSV](rfpurego-12.csv) |

## Reproduction

Run from the repository root with the Python dependencies above.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 6b21262fb
cp classic/forest_reg_sparse_workload_test.go "$tmp/base/classic/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./classic -o "$tmp/old$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  (cd classic && "$tmp/new$tag.test" -test.run 'RegForestSparse|ForestSparse|RegressionTreeSparse|ExampleRandomForestRegressor')
  for p in 1 12; do
    for phase in old new new old old new; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^Benchmark(SparseRegForest|CSRRegForest|RegForestQueryCSR|CSRRegTree)$' \
        -test.benchmem -test.benchtime 120ms
    done > "$tmp/rf$tag-$p.txt"
    VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/cart_sparse_compare.py \
      "$tmp/old$tag.test" "$tmp/new$tag.test" --regression --forest --workers "$p" --rounds 3 > "$tmp/rf$tag-$p.csv"
  done
done
rm "$tmp/base/classic/forest_reg_sparse_workload_test.go"
git worktree remove "$tmp/base"
```

For the longer native controls, using the same temporary directory

```sh
for phase in old new new old old new new old old new new old; do
  echo "$phase"
  GOMAXPROCS=12 "$tmp/$phase.test" -test.run '^$' \
    -test.bench '^BenchmarkSparseRegForest$/(offset|control)$' \
    -test.benchmem -test.benchtime 500ms
done > "$tmp/rf-controls.txt"
```
