# Sparse regression trees with ordered split evaluation

Apple M2 Pro, Go 1.27.5 darwin/arm64, NumPy 2.5.1, SciPy 1.18.0
and scikit-learn 1.9.0. See the [API example](../../../../../classic/example_test.go)
and [fixtures](../../../../../classic/tree_reg_sparse_workload_test.go).

## Method

The standalone regression tree sorts nonzero entries by feature
and value, restoring input order within equal runs. Each child
inherits sorted feature lists and a separate list of rows in input
order. This lets the builder reconstruct dense feature order,
including implicit zeros, without retaining a full permutation per
column. Store negative zeros explicitly for signed-zero parity.

The original tree computes the node mean and stopping variance in
first-column order. The new builder preserves that order. To decide
which splits need exact evaluation it estimates the squared error
using the node totals and the side without implicit zeros. Either
the negative prefix or the positive suffix supplies this side.

The [binary regression rounding bound](../../../../../classic/tree_bitreg.go)
covers the difference between a sparse estimate and the ordered
cost. Two estimates may err in opposite directions, so features
within twice that allowance are replayed in original feature order.
Replay uses the dense target summation order for every candidate.
When the bound is too large, all eligible columns are replayed.
Below 32 samples the CSR path reconstructs the original comparison
sort and filters that ordering for descendants.

Fit checks for sparse input after the binary path when there are
128 to 2^24 samples and 64 to 4096 columns. Screening must be useful
relative to the target range. The compression scan accepts at most
32 nonzeros per row and one eighth occupancy overall. FitCSR accepts
compressed input directly. Fully stored rows borrow dense views.

## Measurements

PCG seeds 1234 and 733 generate Gaussian background draws with
replacement. Except for noisy and the dense control, rows have an
additional Gaussian value among the first five coordinates. Quantized
rounds the background values. The target uses the first four
features, an interaction and Gaussian noise. Offset adds one million.
Each case has 1024 additional held-out rows.

Go columns show median milliseconds per fit from three interleaved
120 ms samples. Speedup divides dense time at 64b4be18d by the new
time including automatic compression. Logs include allocation traffic
after warm-up and exclude retained pool capacity.

The [driver](../../../cart_sparse_compare.py) measures GoAI again
alongside scikit-learn using the same training data, depth and squared
error criterion. The last two columns divide scikit-learn fit time
by GoAI fit time. Dense inputs are compared directly and compressed
inputs use CSC for scikit-learn and CSR for GoAI. The Python fits use
preconverted float32 features and float64 targets, with three timed
calls after warm-up. Go uses float64 for both. Worker limits apply
to GOMAXPROCS and native thread pools. Individual solvers may use
fewer workers.

| Case | Build | Workers | Prior ms | Dense ms | Speedup | CSR ms | sklearn dense / dense | sklearn CSC / CSR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| narrow | native | 1 | 14.396 | 3.376 | 4.26× | 2.921 | 3.88× | 3.77× |
| topics | native | 1 | 62.588 | 5.189 | 12.06× | 4.404 | 6.42× | 4.15× |
| wide | native | 1 | 132.565 | 2.487 | 53.30× | 1.970 | 18.07× | 4.17× |
| quantized | native | 1 | 61.626 | 4.464 | 13.80× | 4.585 | 6.12× | 2.78× |
| noisy | native | 1 | 25.693 | 1.661 | 15.46× | 1.367 | 8.42× | 3.35× |
| offset | native | 1 | 6.518 | 6.233 | 1.05× | 4.280 | 0.57× | 0.55× |
| control | native | 1 | 3.032 | 2.890 | 1.05× | 3.080 | 6.15× | 9.97× |
| narrow | native | 12 | 5.698 | 2.431 | 2.34× | 2.164 | 5.16× | 4.93× |
| topics | native | 12 | 18.916 | 3.841 | 4.93× | 3.368 | 8.38× | 5.22× |
| wide | native | 12 | 34.092 | 2.156 | 15.81× | 1.742 | 20.85× | 4.55× |
| quantized | native | 12 | 18.384 | 3.845 | 4.78× | 3.866 | 7.08× | 3.04× |
| noisy | native | 12 | 6.208 | 1.320 | 4.70× | 1.120 | 10.55× | 3.85× |
| offset | native | 12 | 2.417 | 2.428 | 1.00× | 4.013 | 1.47× | 0.56× |
| control | native | 12 | 2.210 | 2.209 | 1.00× | 2.290 | 8.08× | 12.81× |
| narrow | purego | 1 | 14.419 | 3.388 | 4.26× | 2.795 | 3.69× | 3.77× |
| topics | purego | 1 | 62.720 | 5.238 | 11.97× | 4.214 | 6.14× | 4.18× |
| wide | purego | 1 | 131.841 | 2.780 | 47.42× | 1.886 | 16.40× | 4.18× |
| quantized | purego | 1 | 61.528 | 4.684 | 13.14× | 4.384 | 5.84× | 2.69× |
| noisy | purego | 1 | 25.646 | 1.764 | 14.54× | 1.312 | 7.88× | 3.36× |
| offset | purego | 1 | 6.231 | 6.226 | 1.00× | 4.102 | 0.57× | 0.54× |
| control | purego | 1 | 2.875 | 2.882 | 1.00× | 2.948 | 6.34× | 9.82× |
| narrow | purego | 12 | 5.640 | 2.430 | 2.32× | 2.206 | 5.16× | 5.13× |
| topics | purego | 12 | 18.875 | 3.864 | 4.89× | 3.368 | 8.50× | 5.45× |
| wide | purego | 12 | 34.344 | 2.225 | 15.44× | 1.741 | 20.67× | 4.72× |
| quantized | purego | 12 | 18.329 | 3.859 | 4.75× | 3.873 | 7.06× | 3.21× |
| noisy | purego | 12 | 6.264 | 1.352 | 4.63× | 1.119 | 10.46× | 3.95× |
| offset | purego | 12 | 2.408 | 2.437 | 0.99× | 4.001 | 1.49× | 0.57× |
| control | purego | 12 | 2.218 | 2.211 | 1.00× | 2.305 | 8.32× | 12.94× |

On wide with one native worker, automatic compression cut allocation
traffic from 21.15 MB to 0.54 MB per fit. Large target offsets make
the sparse screening bound ineffective. With twelve native workers on
offset, the existing dense API took 2.43 ms via the dense solver while
FitCSR took 4.01 ms. Scikit-learn CSC was faster than FitCSR on this
case with both worker settings.

## Correctness

All seven dense and CSR exports matched the previous GoAI build byte
for byte across both builds and both worker settings. Exports include
the entire tree in preorder, leaf flags, node values, thresholds,
feature indices and predictions. The [tests](../../../../../classic/tree_reg_csr_test.go)
also compare against the original builder for signed zeros, near
ties, tiny inputs, large offsets and extreme target magnitudes.

Scikit-learn can choose different trees. The CSV files report node
counts, root mean squared error and maximum prediction differences.
On wide the GoAI error was 0.30588 compared with 0.30544 for dense
scikit-learn and 0.30470 for CSC. These ratios measure wall time at
matching settings, with independently fitted models.

| Build | Workers | Go samples | Comparison |
|---|---:|---|---|
| Native | 1 | [log](rt-1.txt) | [CSV](rt-1.csv) |
| Native | 12 | [log](rt-12.txt) | [CSV](rt-12.csv) |
| Pure Go | 1 | [log](rtpurego-1.txt) | [CSV](rtpurego-1.csv) |
| Pure Go | 12 | [log](rtpurego-12.txt) | [CSV](rtpurego-12.csv) |

## Reproduction

Run from the repository root with the Python dependencies above.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 64b4be18d
cp classic/tree_reg_sparse_workload_test.go "$tmp/base/classic/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./classic -o "$tmp/old$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  (cd classic && "$tmp/new$tag.test" -test.run 'RegressionTreeSparse|CARTSparse|ExampleDecisionTreeRegressor')
  for p in 1 12; do
    for phase in old new new old old new; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^Benchmark(Sparse|CSR)RegTree$' -test.benchmem -test.benchtime 120ms
    done > "$tmp/rt$tag-$p.txt"
    VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/cart_sparse_compare.py \
      "$tmp/old$tag.test" "$tmp/new$tag.test" --regression --workers "$p" --rounds 3 > "$tmp/rt$tag-$p.csv"
  done
done
rm "$tmp/base/classic/tree_reg_sparse_workload_test.go"
git worktree remove "$tmp/base"
```
