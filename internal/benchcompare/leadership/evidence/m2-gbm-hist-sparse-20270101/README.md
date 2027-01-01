# Compact histograms for sparse gradient boosting

Apple M2 Pro, Go 1.27.5 darwin/arm64, NumPy 2.5.1, SciPy 1.18.0,
scikit-learn 1.9.0, XGBoost 3.5.0 and LightGBM 4.7.0.

## Method

The existing histogram fitting API can select a compact builder at
512 to 2^24 samples, 64 to 4096 features, 32 to 1024 requested bins
and depth up to eight. A probe leaves apparent binary inputs on the
existing path. Compression then checks all rows, with up to 32
nonzeros per row and at most one eighth occupancy overall.

The builder sorts stored values and takes the same quantile ranks as
the original implementation. It advances across the implicit zero
run in one step. Negative zeros precede positive zeros, and byte-valued
columns omit the redundant maximum threshold. The histogram stores
only the bins implied by the resulting edges.

The bin containing zero can include nonzero values too. Store only
assignments outside this bin, along with full bin assignments for
feature zero. This preserves the original node total and leaf means.
A prefix or suffix excluding the zero bin bounds every possible split
using the [gain identity](../m2-gbm-sparse-20270101/README.md).
The allowance covers both summation orders, including up to eight
levels of parent-minus-child subtraction. Extreme residuals disable
screening.

For competitive features, replay the zero bin's ordered additions.
Each directly built histogram records the residuals and row positions
before partitioning mutates the row order. Temporarily masking out
exceptions restores the zero bin sum. Larger children reproduce the
parent's sequence of subtractions. Cached sums are private to a fit.
Many tied features can require replay of most columns.

## Paired Go measurements

The [shared fixtures](../../../../../classic/gbm_sparse_workload_test.go)
use the same inputs as the [exact boosting comparison](../m2-gbm-sparse-20270101/README.md).
Both Go revisions use 255 requested bins, 12 rounds, learning rate
0.1 and seed 17. Depth is three except for quantized at four.
Sample draws 65% of rows per round. Classification uses Newton leaves.
Timings include compression. The table shows median milliseconds for
three interleaved samples targeting 120 ms each. Ratios divide the
time at e0faacbfc by the new time with the same worker limit.

| Case | Build | Workers | Prior reg | New reg | Ratio | Prior cls | New cls | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| narrow | native | 1 | 12.07 | 3.53 | 3.42× | 13.18 | 4.69 | 2.81× |
| topics | native | 1 | 48.47 | 5.04 | 9.62× | 48.72 | 6.36 | 7.66× |
| wide | native | 1 | 98.27 | 3.33 | 29.52× | 99.01 | 3.89 | 25.45× |
| quantized | native | 1 | 24.52 | 3.11 | 7.89× | 24.37 | 4.68 | 5.21× |
| sample | native | 1 | 17.38 | 2.66 | 6.53× | 17.79 | 3.32 | 5.35× |
| flags | native | 1 | 4.94 | 4.91 | 1.01× | 5.38 | 5.43 | 0.99× |
| control | native | 1 | 4.56 | 4.56 | 1.00× | 4.77 | 4.77 | 1.00× |
| narrow | native | 12 | 4.38 | 3.82 | 1.14× | 4.85 | 4.16 | 1.17× |
| topics | native | 12 | 11.93 | 4.07 | 2.93× | 12.35 | 4.50 | 2.74× |
| wide | native | 12 | 24.52 | 3.03 | 8.09× | 22.30 | 3.36 | 6.63× |
| quantized | native | 12 | 7.30 | 2.69 | 2.72× | 8.35 | 3.85 | 2.17× |
| sample | native | 12 | 5.79 | 2.31 | 2.51× | 12.62 | 2.44 | 5.17× |
| flags | native | 12 | 3.94 | 3.09 | 1.28× | 3.20 | 3.35 | 0.96× |
| control | native | 12 | 4.34 | 4.43 | 0.98× | 4.70 | 4.47 | 1.05× |
| narrow | purego | 1 | 11.41 | 3.83 | 2.98× | 12.56 | 4.98 | 2.52× |
| topics | purego | 1 | 44.70 | 5.38 | 8.31× | 45.90 | 6.74 | 6.81× |
| wide | purego | 1 | 96.48 | 3.66 | 26.32× | 97.07 | 4.27 | 22.76× |
| quantized | purego | 1 | 23.69 | 3.23 | 7.34× | 23.78 | 4.70 | 5.06× |
| sample | purego | 1 | 16.75 | 2.73 | 6.13× | 17.83 | 3.41 | 5.23× |
| flags | purego | 1 | 6.72 | 6.81 | 0.99× | 7.17 | 7.16 | 1.00× |
| control | purego | 1 | 4.49 | 4.48 | 1.00× | 4.70 | 4.71 | 1.00× |
| narrow | purego | 12 | 3.91 | 2.65 | 1.47× | 4.25 | 3.01 | 1.41× |
| topics | purego | 12 | 9.69 | 3.71 | 2.61× | 10.24 | 4.19 | 2.44× |
| wide | purego | 12 | 17.01 | 2.99 | 5.70× | 16.40 | 3.22 | 5.09× |
| quantized | purego | 12 | 6.31 | 2.79 | 2.26× | 6.23 | 3.87 | 1.61× |
| sample | purego | 12 | 4.78 | 2.17 | 2.21× | 5.12 | 2.50 | 2.05× |
| flags | purego | 12 | 4.07 | 4.09 | 0.99× | 4.14 | 4.15 | 1.00× |
| control | purego | 12 | 3.99 | 4.01 | 1.00× | 4.23 | 4.24 | 1.00× |

## External fit comparisons

The [driver](../../../gbm_sparse_compare.py) measures native GoAI
again alongside scikit-learn histogram boosting, scikit-learn exact
boosting on preconverted CSC data, XGBoost histogram boosting and
LightGBM. Ratios divide reference time by GoAI time. Values above
one favor GoAI. The dash indicates that scikit-learn histogram
boosting lacks the corresponding row subsampling setting.

Histogram references use 255 bins and all fits use the same depth
limit, learning rate and number of rounds. The Python fits start
from float32 features, with three timed calls after one warm-up.
GoAI starts from dense float64 features. XGBoost receives dense
features to preserve the distinction between zeros and missing
values. Regularization, split selection, binning and initialization
can differ across libraries. Worker settings limit GOMAXPROCS and
native thread pools. Parallel scheduling overhead is included.
Joblib reported using the logical core count because physical core
detection was unavailable. The measurements use the requested thread
limits and do not assume that each algorithm uses every worker.

| Case | Model | Workers | sklearn hist | sklearn exact CSC | XGBoost hist | LightGBM |
|---|---|---:|---:|---:|---:|---:|
| control | reg | 1 | 7.13× | 25.10× | 3.97× | 2.53× |
| control | cls | 1 | 6.83× | 25.67× | 3.76× | 2.44× |
| flags | reg | 1 | 11.25× | 1.86× | 2.99× | 1.71× |
| flags | cls | 1 | 10.42× | 1.62× | 2.70× | 1.61× |
| narrow | reg | 1 | 9.09× | 9.30× | 4.63× | 3.20× |
| narrow | cls | 1 | 6.89× | 7.30× | 3.51× | 2.51× |
| quantized | reg | 1 | 20.41× | 6.09× | 5.73× | 4.18× |
| quantized | cls | 1 | 13.02× | 3.93× | 3.58× | 2.63× |
| sample | reg | 1 | — | 5.72× | 7.23× | 4.44× |
| sample | cls | 1 | — | 5.06× | 5.77× | 3.60× |
| topics | reg | 1 | 19.68× | 7.77× | 8.81× | 5.35× |
| topics | cls | 1 | 15.50× | 6.37× | 6.98× | 4.29× |
| wide | reg | 1 | 62.88× | 5.29× | 18.90× | 10.73× |
| wide | cls | 1 | 55.36× | 5.04× | 16.51× | 9.44× |
| control | reg | 12 | 11.40× | 28.31× | 3.23× | 4.53× |
| control | cls | 12 | 10.96× | 27.31× | 3.12× | 4.33× |
| flags | reg | 12 | 22.44× | 3.05× | 5.23× | 14.27× |
| flags | cls | 12 | 21.09× | 2.85× | 4.39× | 13.07× |
| narrow | reg | 12 | 12.24× | 13.38× | 6.82× | 10.05× |
| narrow | cls | 12 | 13.63× | 12.52× | 4.57× | 8.82× |
| quantized | reg | 12 | 31.47× | 7.28× | 8.99× | 22.38× |
| quantized | cls | 12 | 18.73× | 4.83× | 5.11× | 12.74× |
| sample | reg | 12 | — | 6.98× | 7.58× | 18.50× |
| sample | cls | 12 | — | 6.89× | 6.82× | 16.16× |
| topics | reg | 12 | 20.27× | 11.74× | 5.58× | 12.99× |
| topics | cls | 12 | 20.99× | 10.83× | 5.12× | 11.30× |
| wide | reg | 12 | 80.22× | 6.55× | 11.46× | 41.70× |
| wide | cls | 12 | 69.71× | 6.51× | 10.78× | 37.74× |

## Correctness and limitations

Both GoAI builds matched their respective baseline byte for byte
at one and twelve workers on all seven fixtures. Exports include
trees, per-round training losses, held-out regression predictions
and class probabilities. The [tests](../../../../../classic/gbm_hist_sparse_test.go)
compare exact quantile edge bits, tree structure and contributions
with the dense histogram builder across 120 combinations of input
shape, depth and residuals. Coverage includes 32 through 1024 bins,
shuffled samples, near ties, signed zeros and extreme scales.

On wide at one native worker, allocated bytes per regression fit
fell from 19.04 MB to 1.09 MB. Held-out regression R² was 0.7925
for GoAI and scikit-learn histogram boosting, 0.7962 for exact
scikit-learn, 0.7784 for XGBoost and 0.7976 for LightGBM.
Classification accuracy was 70.02% for GoAI, scikit-learn histogram
boosting and LightGBM. Flags and control retain the existing builder.
The twelve-worker native flags classification run was about 5%
slower. Differences between short samples on these controls are
subject to scheduling noise.

| Build | Workers | Go samples | External timing and scores |
|---|---:|---|---|
| Native | 1 | [log](hs-1.txt) | [CSV](hs-1.csv) |
| Native | 12 | [log](hs-12.txt) | [CSV](hs-12.csv) |
| Pure Go | 1 | [log](hspurego-1.txt) | — |
| Pure Go | 12 | [log](hspurego-12.txt) | — |

## Reproduction

Run from the repository root with the Python dependencies above.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" e0faacbfc
cp classic/gbm_sparse_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/old-data" "$tmp/new-data"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./classic -o "$tmp/old$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  (cd classic && "$tmp/new$tag.test" -test.run 'GBMHistogramSparse|GBMSparse|GBMHist')
  for p in 1 12; do
    for phase in old new; do
      GOAI_BOOST_SPARSE="$tmp/$phase-data" GOMAXPROCS=$p \
        "$tmp/$phase$tag.test" -test.run '^TestExportSparseHistogram$'
    done
    diff -qr "$tmp/old-data" "$tmp/new-data"
    for phase in old new new old old new; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^BenchmarkSparseHistogram$' -test.benchmem -test.benchtime 120ms
    done > "$tmp/hs$tag-$p.txt"
  done
done
for p in 1 12; do
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/gbm_sparse_compare.py \
    "$tmp/old.test" "$tmp/new.test" --workers "$p" --samples 3 --histogram > "$tmp/hs-$p.csv"
done
git -C "$tmp/base" restore classic/gbm_sparse_workload_test.go
git worktree remove "$tmp/base"
```
