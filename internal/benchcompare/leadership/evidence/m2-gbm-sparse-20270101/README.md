# Exact gradient boosting on sparse features

Apple M2 Pro, Go 1.27.5 darwin/arm64, NumPy 2.5.1, SciPy 1.18.0,
scikit-learn 1.9.0, XGBoost 3.5.0 and LightGBM 4.7.0.

## Method

After checking for histogram, binary and ordinal inputs, the existing
fit entry points can select a sparse exact grower. It handles 512 to
2^24 samples and 64 to 4096 features. Compression checks every row
for at most 32 nonzeros, bounds feature magnitudes and limits total
occupancy to one eighth. Dense compression is included in all timings.

The grower sorts stored entries once and shares that ordering across
rounds. It keeps two lists of sample IDs per node. Input order restores
ties within each feature. First-feature order gives the same node total
and Newton updates as the dense presort. A subsampled round filters
both lists without mutating the caller's indices.

For a node of n samples with residual sum T, a cut with k samples on
one side and residual sum S there has n times its gain equal to

```text
(n*S - k*T)^2 / (k*(n-k))
```

At least one side excludes the implicit zeros. Scan negative prefixes
and positive suffixes to bound the gain using only stored entries.
The slack on the numerator before squaring is 256 binary64 epsilons
times n cubed times the largest absolute residual, floored at 1e-120
for the residual scale. This follows the allowance for ordered sums
in the [ordinal grower](../../../../../classic/gbm_ordinal.go).
The selected cut's lower bound can eliminate other features.
With P the residual scale, the numerator before squaring is at most
k times (nP + |T| + slack). Since k/(n-k) increases with k, the
number of stored entries can rule out a short column before the scan.

Competitive columns are replayed in feature order, restoring signed
zeros and the dense prefix summation order. Extreme residuals disable
screening. When every residual is identical, the sequence of sums is
identical across columns. Computing the gain once per cut size then
preserves even the small gains caused by floating-point rounding.

## Paired Go measurements

The [fixtures](../../../../../classic/gbm_sparse_workload_test.go)
use the [regression tree generator](../../../../../classic/tree_reg_sparse_workload_test.go)
with PCG seeds 1234 and 733. Each sparse row receives Gaussian draws
at random positions and one among the first five coordinates. The
target combines the first four features and Gaussian noise. Quantized
rounds the background draws. Flags converts nonzeros to one and uses
a binary-feature target. Control is fully dense. Classification uses
the sign of the target. Each case holds out 1024 additional samples.

Fits use 12 rounds, learning rate 0.1 and seed 17. Depth is three
except for quantized at four. Sample uses 65% of rows per round.
Classification uses Newton leaves. Times are median milliseconds for
three interleaved samples targeting 120 ms each. Ratios divide the
time at 584f099c0 by the new time with the same worker limit.

| Case | Build | Workers | Prior reg | New reg | Ratio | Prior cls | New cls | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| narrow | native | 1 | 26.50 | 6.53 | 4.06× | 27.21 | 7.29 | 3.73× |
| topics | native | 1 | 108.89 | 9.29 | 11.73× | 107.79 | 8.81 | 12.23× |
| wide | native | 1 | 215.44 | 4.22 | 51.03× | 211.91 | 4.92 | 43.04× |
| quantized | native | 1 | 67.55 | 5.38 | 12.55× | 66.39 | 10.21 | 6.50× |
| sample | native | 1 | 38.16 | 4.10 | 9.31× | 38.55 | 4.21 | 9.16× |
| flags | native | 1 | 5.77 | 5.75 | 1.00× | 6.19 | 6.23 | 0.99× |
| control | native | 1 | 5.51 | 5.53 | 1.00× | 5.72 | 5.73 | 1.00× |
| narrow | native | 12 | 9.27 | 5.71 | 1.62× | 9.64 | 5.78 | 1.67× |
| topics | native | 12 | 23.85 | 8.08 | 2.95× | 23.43 | 6.82 | 3.44× |
| wide | native | 12 | 44.52 | 3.94 | 11.31× | 47.12 | 4.38 | 10.76× |
| quantized | native | 12 | 20.06 | 5.02 | 4.00× | 19.59 | 9.60 | 2.04× |
| sample | native | 12 | 17.95 | 3.70 | 4.85× | 17.95 | 3.49 | 5.14× |
| flags | native | 12 | 4.46 | 4.43 | 1.00× | 4.49 | 4.48 | 1.00× |
| control | native | 12 | 4.16 | 4.11 | 1.01× | 4.40 | 4.36 | 1.01× |
| narrow | purego | 1 | 26.46 | 6.67 | 3.97× | 27.44 | 7.42 | 3.70× |
| topics | purego | 1 | 107.20 | 9.52 | 11.26× | 106.40 | 9.03 | 11.78× |
| wide | purego | 1 | 214.75 | 4.51 | 47.63× | 211.92 | 5.20 | 40.77× |
| quantized | purego | 1 | 66.77 | 5.41 | 12.33× | 66.32 | 10.26 | 6.46× |
| sample | purego | 1 | 38.11 | 4.18 | 9.12× | 38.71 | 4.30 | 9.01× |
| flags | purego | 1 | 10.59 | 10.37 | 1.02× | 10.98 | 10.74 | 1.02× |
| control | purego | 1 | 5.54 | 5.50 | 1.01× | 5.75 | 5.71 | 1.01× |
| narrow | purego | 12 | 9.23 | 5.71 | 1.62× | 9.64 | 5.76 | 1.67× |
| topics | purego | 12 | 23.86 | 8.09 | 2.95× | 23.52 | 6.83 | 3.44× |
| wide | purego | 12 | 44.04 | 3.98 | 11.08× | 46.88 | 4.43 | 10.59× |
| quantized | purego | 12 | 21.07 | 5.12 | 4.12× | 20.82 | 9.62 | 2.16× |
| sample | purego | 12 | 18.42 | 3.73 | 4.93× | 18.51 | 3.54 | 5.23× |
| flags | purego | 12 | 6.99 | 6.99 | 1.00× | 7.04 | 6.96 | 1.01× |
| control | purego | 12 | 4.42 | 4.15 | 1.06× | 4.66 | 4.35 | 1.07× |

## External fit comparisons

The [driver](../../../gbm_sparse_compare.py) measures native GoAI
again and compares four reference fits on the same fixtures, depth,
learning rate, sampling fraction and round count. The ratios divide
each reference time by GoAI time. Values above one favor GoAI.

scikit-learn uses exact boosting with dense and preconverted CSC
features. XGBoost uses its exact method with dense features to keep
zero distinct from missing. LightGBM uses histogram splits with up
to 2^depth leaves and a one-sample minimum. Library-specific defaults
such as regularization, initial predictions and split selection can
differ. The Python fits start from float32 features, with three timed
calls after one warm-up. GoAI starts from dense float64 features.
Worker settings limit GOMAXPROCS and native thread pools. Individual
libraries can use fewer workers.

| Case | Model | Workers | sklearn dense | sklearn CSC | XGBoost exact | LightGBM |
|---|---|---:|---:|---:|---:|---:|
| control | reg | 1 | 17.30× | 19.41× | 5.32× | 1.95× |
| control | cls | 1 | 17.12× | 20.03× | 5.11× | 1.90× |
| flags | reg | 1 | 6.89× | 1.48× | 17.30× | 1.37× |
| flags | cls | 1 | 5.18× | 1.32× | 15.67× | 1.35× |
| narrow | reg | 1 | 7.48× | 5.08× | 6.83× | 1.67× |
| narrow | cls | 1 | 6.81× | 4.74× | 6.15× | 1.63× |
| quantized | reg | 1 | 10.92× | 3.35× | 19.77× | 2.31× |
| quantized | cls | 1 | 5.50× | 1.70× | 9.77× | 1.17× |
| sample | reg | 1 | 6.90× | 3.52× | 12.16× | 2.74× |
| sample | cls | 1 | 7.13× | 3.81× | 11.73× | 2.77× |
| topics | reg | 1 | 11.05× | 4.39× | 17.69× | 3.19× |
| topics | cls | 1 | 11.90× | 4.90× | 19.35× | 3.47× |
| wide | reg | 1 | 43.88× | 4.42× | 77.60× | 8.97× |
| wide | cls | 1 | 31.88× | 3.98× | 64.35× | 7.77× |
| control | reg | 12 | 23.72× | 26.74× | 3.94× | 4.29× |
| control | cls | 12 | 22.83× | 25.84× | 3.75× | 4.11× |
| flags | reg | 12 | 9.03× | 1.95× | 5.41× | 9.46× |
| flags | cls | 12 | 7.20× | 1.84× | 5.32× | 9.01× |
| narrow | reg | 12 | 8.48× | 5.83× | 3.32× | 4.60× |
| narrow | cls | 12 | 8.85× | 6.22× | 3.26× | 4.60× |
| quantized | reg | 12 | 11.55× | 3.54× | 5.86× | 11.48× |
| quantized | cls | 12 | 5.83× | 1.82× | 3.01× | 4.98× |
| sample | reg | 12 | 7.60× | 3.91× | 5.36× | 10.49× |
| sample | cls | 12 | 8.58× | 4.63× | 5.48× | 10.92× |
| topics | reg | 12 | 12.66× | 5.07× | 3.92× | 5.86× |
| topics | cls | 12 | 15.18× | 6.25× | 4.60× | 6.92× |
| wide | reg | 12 | 39.31× | 4.53× | 12.22× | 30.09× |
| wide | cls | 12 | 36.23× | 4.55× | 11.83× | 26.84× |

## Correctness and limitations

Both GoAI builds matched their respective baseline byte for byte
at one and twelve workers on all seven fixtures. Exports include
trees, per-round training losses, held-out regression predictions
and class probabilities. The [tests](../../../../../classic/gbm_sparse_test.go)
also compare individual trees and row contributions against the dense
presort with shuffled subsets, near ties, signed zeros, constant
residuals and extreme magnitudes.

On wide at one native worker, allocated bytes per regression fit
fell from 50.56 MB to 0.79 MB. The held-out regression R² was 0.7962
for GoAI and both scikit-learn formats, 0.7898 for XGBoost and
0.7976 for LightGBM. Classification accuracy was 69.92% for GoAI,
scikit-learn and XGBoost and 70.02% for LightGBM. The fastest
external wide fit was scikit-learn CSC, with a 4.42× GoAI advantage
for regression and 3.98× for classification. Speedups are workload
specific. On quantized classification the one-worker ratio against
LightGBM was only 1.17×. Flags and control use existing GoAI paths.

| Build | Workers | Go samples | External timing and scores |
|---|---:|---|---|
| Native | 1 | [log](gs-1.txt) | [CSV](gs-1.csv) |
| Native | 12 | [log](gs-12.txt) | [CSV](gs-12.csv) |
| Pure Go | 1 | [log](gspurego-1.txt) | — |
| Pure Go | 12 | [log](gspurego-12.txt) | — |

## Reproduction

Run from the repository root with the Python dependencies above.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 584f099c0
cp classic/gbm_sparse_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/old-data" "$tmp/new-data"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./classic -o "$tmp/old$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  (cd classic && "$tmp/new$tag.test" -test.run 'GBMSparse|GBMPair|GBMOrdinal')
  for p in 1 12; do
    for phase in old new; do
      GOAI_BOOST_SPARSE="$tmp/$phase-data" GOMAXPROCS=$p \
        "$tmp/$phase$tag.test" -test.run '^TestExportSparseBoost$'
    done
    diff -qr "$tmp/old-data" "$tmp/new-data"
    for phase in old new new old old new; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^BenchmarkSparseBoost$' -test.benchmem -test.benchtime 120ms
    done > "$tmp/gs$tag-$p.txt"
  done
done
for p in 1 12; do
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/gbm_sparse_compare.py \
    "$tmp/old.test" "$tmp/new.test" --workers "$p" --samples 3 > "$tmp/gs-$p.csv"
done
rm "$tmp/base/classic/gbm_sparse_workload_test.go"
git worktree remove "$tmp/base"
```
