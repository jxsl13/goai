# Sparse classification trees

Apple M2 Pro, Go 1.27.5 darwin/arm64, NumPy 2.5.1, SciPy 1.18.0
and scikit-learn 1.9.0. See the [API example](../../../../../classic/example_test.go)
and [fixtures](../../../../../classic/tree_sparse_workload_test.go).

## Method

After trying the existing binary path, Fit tries compressing real-valued
rows with 128 to 2^26 samples and 64 to 4096 features. Compression
verifies the entire input before acceptance, with up to 32 nonzeros
per row and at most one eighth occupancy overall. FitCSR accepts
compressed sparse rows directly, including explicit zeros.

The classifier sorts stored entries by feature and value. It sweeps
negative entries from the left and positive entries from the right,
skipping the implicit zero run. A column present in every row uses a
single forward sweep. The ordering of cuts, Gini arithmetic, minimum
leaf counts and gap threshold preserve the dense split rules. Stable
partitioning retains sorted entries for both children.

When a column has m entries, one child contains at most m rows.
The weighted Gini gain is bounded by twice that child's size.
The entropy gain is at most the split entropy, bounded above by
m times one plus the natural logarithm of the node size. This allows
skipping columns whose best possible gain cannot beat the incumbent,
with a margin for rounding.

## Measurements

The fixtures use PCG seeds 1234 and 733. Each sparse row has five
to eight background draws with replacement. Topics, wide and entropy
add a positive class coordinate. Signed varies its sign and magnitude.
Quantized rounds the background values and noisy has no class signal.
Control is fully populated. Each run holds out 1024 additional samples.

Go times are median milliseconds per fit from three interleaved
120 ms samples. The prior column uses 02c44ebd6. Dense speedup divides
the prior time by the new dense time including automatic compression.
CSR input is prepared before timing. The wide case at one native worker
fell from 70.21 ms to 0.98 ms and allocation traffic fell from 21.12 MB
to 0.46 MB. The logs include warm allocations, excluding pooled storage.

The last two ratios use a [separate comparison](../../../cart_sparse_compare.py).
They divide scikit-learn time by GoAI time, matching dense to dense and
sparse CSC to sparse CSR. scikit-learn receives preconverted float32
features and uses a fixed random state. GoAI uses float64. Both use
the same depth, labels and impurity criterion. Go timings use three
120 ms samples and Python uses three calls following a warm-up. Worker
counts set GOMAXPROCS and limit library thread pools. An individual
solver can use fewer workers.

| Case | Build | Workers | Prior ms | Dense ms | Dense speedup | CSR ms | sklearn dense / dense | sklearn CSC / CSR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| topics | native | 1 | 46.587 | 3.389 | 13.75× | 2.562 | 7.35× | 4.24× |
| wide | native | 1 | 70.205 | 0.982 | 71.52× | 0.527 | 14.11× | 4.07× |
| signed | native | 1 | 21.487 | 3.580 | 6.00× | 3.008 | 4.30× | 3.72× |
| entropy | native | 1 | 20.845 | 1.510 | 13.81× | 1.204 | 7.94× | 5.94× |
| quantized | native | 1 | 34.810 | 1.799 | 19.35× | 1.239 | 4.75× | 2.45× |
| noisy | native | 1 | 23.732 | 1.581 | 15.01× | 1.360 | 9.84× | 4.54× |
| control | native | 1 | 2.443 | 2.343 | 1.04× | 2.514 | 10.10× | 11.71× |
| topics | native | 12 | 11.783 | 1.976 | 5.96× | 1.759 | 12.15× | 6.24× |
| wide | native | 12 | 14.840 | 0.557 | 26.67× | 0.396 | 25.68× | 5.38× |
| signed | native | 12 | 7.743 | 2.027 | 3.82× | 1.846 | 7.58× | 5.97× |
| entropy | native | 12 | 5.816 | 1.081 | 5.38× | 0.961 | 11.37× | 7.39× |
| quantized | native | 12 | 8.251 | 1.090 | 7.57× | 0.925 | 7.90× | 3.26× |
| noisy | native | 12 | 8.239 | 1.215 | 6.78× | 1.112 | 12.70× | 5.48× |
| control | native | 12 | 1.760 | 1.752 | 1.00× | 1.846 | 13.80× | 15.80× |
| topics | purego | 1 | 46.808 | 3.506 | 13.35× | 2.558 | 7.11× | 4.53× |
| wide | purego | 1 | 70.297 | 1.267 | 55.46× | 0.516 | 12.37× | 4.46× |
| signed | purego | 1 | 21.619 | 3.817 | 5.66× | 2.999 | 4.19× | 3.89× |
| entropy | purego | 1 | 19.915 | 1.729 | 11.52× | 1.306 | 7.20× | 5.42× |
| quantized | purego | 1 | 33.360 | 2.014 | 16.56× | 1.225 | 4.42× | 2.56× |
| noisy | purego | 1 | 23.115 | 1.679 | 13.77× | 1.313 | 9.37× | 4.61× |
| control | purego | 1 | 2.402 | 2.408 | 1.00× | 2.466 | 10.17× | 11.91× |
| topics | purego | 12 | 13.457 | 2.006 | 6.71× | 1.755 | 12.34× | 6.72× |
| wide | purego | 12 | 15.339 | 0.610 | 25.15× | 0.391 | 24.17× | 5.68× |
| signed | purego | 12 | 7.432 | 2.061 | 3.61× | 1.850 | 7.67× | 6.33× |
| entropy | purego | 12 | 5.802 | 1.215 | 4.78× | 1.055 | 9.87× | 6.73× |
| quantized | purego | 12 | 8.186 | 1.129 | 7.25× | 0.913 | 7.93× | 3.35× |
| noisy | purego | 12 | 8.662 | 1.233 | 7.03× | 1.105 | 12.81× | 5.38× |
| control | purego | 12 | 1.772 | 1.764 | 1.00× | 1.817 | 13.88× | 15.04× |

## Correctness

The driver compares complete Go exports byte for byte, including
the split features, thresholds, node predictions, leaf flags and
held-out labels. All seven trees matched the prior implementation
for both input formats at both worker counts in both builds. The
[tests](../../../../../classic/tree_csr_test.go) also compare against
the dense builder on randomized inputs with ties and extreme values.

The external comparison measures the same task with independently
chosen trees. Both libraries predicted identical held-out labels on
wide and quantized. At one native worker the other sparse cases differed
on 2 to 16 labels and the dense control differed on 75. The CSV files
report node counts, accuracy and disagreement for each fit.

| Build | Workers | Go samples | Comparison |
|---|---:|---|---|
| Native | 1 | [log](ct-1.txt) | [CSV](ct-1.csv) |
| Native | 12 | [log](ct-12.txt) | [CSV](ct-12.csv) |
| Pure Go | 1 | [log](ctpurego-1.txt) | [CSV](ctpurego-1.csv) |
| Pure Go | 12 | [log](ctpurego-12.txt) | [CSV](ctpurego-12.csv) |

## Reproduction

Run from the repository root with the Python dependencies above.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 02c44ebd6
cp classic/tree_sparse_workload_test.go "$tmp/base/classic/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./classic -o "$tmp/old$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  (cd classic && "$tmp/new$tag.test" -test.run 'CARTSparse|ExampleDecisionTreeClassifier')
  for p in 1 12; do
    for phase in old new new old old new; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^Benchmark(Sparse|CSR)CART$' -test.benchmem -test.benchtime 120ms
    done > "$tmp/ct$tag-$p.txt"
    VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/cart_sparse_compare.py \
      "$tmp/old$tag.test" "$tmp/new$tag.test" --workers "$p" --rounds 3 > "$tmp/ct$tag-$p.csv"
  done
done
rm "$tmp/base/classic/tree_sparse_workload_test.go"
git worktree remove "$tmp/base"
```
