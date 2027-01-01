# Ordinary least squares on compressed sparse rows

Apple M2 Pro, darwin/arm64, Go 1.27.5, NumPy 2.5.1, SciPy 1.18.0
and scikit-learn 1.9.0. These measurements use the same
[ten regression fixtures](../m2-ols-band-20270101/README.md)
and [held-out data](../../../../../classic/ols_workload_test.go)
as the dense-input sparse solver.

## Choosing an input format

Use LinearRegression.FitCSR and PredictCSR when rows are already
compressed. Both validate row boundaries, sorted unique indices and
finite values on each call. Empty rows predict the intercept.
Fitting accepts more observations than columns and assumes a full-rank
design including the intercept. The [example](../../../../../classic/example_test.go)
shows the input layout. Either API can use the coefficients from the
other.

The solver shares the existing banded and full Cholesky paths.
Consecutive indices permit contiguous updates. Fully populated CSR
matrices reuse the dense solver through views of the values buffer.
As with dense fitting, forming normal equations squares the condition
number. Widely separated active columns can still require quadratic
factor storage. For truly dense input, use Fit and Predict directly.

## Go API comparisons

Conversion is outside the timer for both representations. Ratios divide
the dense API time by the CSR API time in the same build. These ratios
measure the benefit when callers already have sparse rows. They do
not include converting an existing dense array. Input validation, the
solve or prediction, and output allocation are timed.

The table reports median microseconds over three interleaved 100 ms
samples. Logs include allocations for [native one](csr-1.txt),
[native twelve](csr-12.txt), [portable one](csrpurego-1.txt)
and [portable twelve](csrpurego-12.txt).

All ten exports had byte-identical coefficients, intercepts and
held-out predictions between input formats within each build and
worker limit. For long at one worker, fit time fell from 1110 to
162 µs and prediction from 56.58 to 1.90 µs. On fully populated
input CSR cost more, especially for prediction where validation and
indirect reads increased time from 10.01 to 81.39 µs.

| Case | Build | Workers | Dense fit | CSR fit | Ratio | Dense prediction | CSR prediction | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| diagonal | native | 1 | 162.10 | 26.24 | 6.18× | 9.97 | 0.68 | 14.59× |
| local | native | 1 | 291.55 | 108.64 | 2.68× | 14.70 | 1.89 | 7.76× |
| window | native | 1 | 514.34 | 337.46 | 1.52× | 19.06 | 5.32 | 3.58× |
| blocks | native | 1 | 517.05 | 198.07 | 2.61× | 28.29 | 2.82 | 10.04× |
| long | native | 1 | 1110.44 | 162.02 | 6.85× | 56.58 | 1.90 | 29.75× |
| edges | native | 1 | 105.98 | 39.57 | 2.68× | 5.20 | 0.73 | 7.16× |
| scattered | native | 1 | 1496.58 | 1230.58 | 1.22× | 14.68 | 1.97 | 7.46× |
| random | native | 1 | 3026.32 | 2522.15 | 1.20× | 19.14 | 1.96 | 9.76× |
| rare | native | 1 | 1148.62 | 566.75 | 2.03× | 38.25 | 8.69 | 4.40× |
| dense | native | 1 | 2047.41 | 2244.66 | 0.91× | 10.01 | 81.39 | 0.12× |
| diagonal | native | 12 | 90.98 | 26.22 | 3.47× | 14.61 | 0.68 | 21.51× |
| local | native | 12 | 185.91 | 108.23 | 1.72× | 20.52 | 1.89 | 10.85× |
| window | native | 12 | 390.75 | 333.54 | 1.17× | 25.70 | 5.26 | 4.89× |
| blocks | native | 12 | 415.17 | 195.76 | 2.12× | 32.68 | 2.78 | 11.76× |
| long | native | 12 | 814.90 | 158.63 | 5.14× | 49.26 | 1.87 | 26.37× |
| edges | native | 12 | 87.66 | 38.94 | 2.25× | 5.33 | 0.72 | 7.45× |
| scattered | native | 12 | 1312.54 | 1199.18 | 1.09× | 20.62 | 1.92 | 10.75× |
| random | native | 12 | 2764.26 | 2469.75 | 1.12× | 27.18 | 1.90 | 14.34× |
| rare | native | 12 | 857.34 | 559.68 | 1.53× | 33.25 | 8.14 | 4.08× |
| dense | native | 12 | 1043.95 | 1183.05 | 0.88× | 17.43 | 81.32 | 0.21× |
| diagonal | purego | 1 | 301.38 | 28.19 | 10.69× | 20.04 | 0.73 | 27.43× |
| local | purego | 1 | 530.84 | 115.98 | 4.58× | 29.36 | 1.95 | 15.09× |
| window | purego | 1 | 814.48 | 342.53 | 2.38× | 39.35 | 5.41 | 7.27× |
| blocks | purego | 1 | 978.30 | 200.85 | 4.87× | 58.71 | 2.86 | 20.53× |
| long | purego | 1 | 1905.32 | 165.28 | 11.53× | 117.51 | 1.92 | 61.33× |
| edges | purego | 1 | 180.40 | 40.15 | 4.49× | 10.27 | 0.74 | 13.86× |
| scattered | purego | 1 | 3658.02 | 2994.78 | 1.22× | 31.48 | 2.11 | 14.90× |
| random | purego | 1 | 7864.61 | 6964.24 | 1.13× | 39.20 | 2.03 | 19.29× |
| rare | purego | 1 | 1643.06 | 1025.08 | 1.60× | 78.16 | 9.82 | 7.96× |
| dense | purego | 1 | 4114.27 | 4330.09 | 0.95× | 19.72 | 83.55 | 0.24× |
| diagonal | purego | 12 | 117.02 | 27.02 | 4.33× | 20.64 | 0.72 | 28.79× |
| local | purego | 12 | 246.51 | 111.79 | 2.21× | 27.12 | 1.92 | 14.09× |
| window | purego | 12 | 467.77 | 343.65 | 1.36× | 33.45 | 5.43 | 6.17× |
| blocks | purego | 12 | 477.45 | 202.56 | 2.36× | 41.54 | 2.88 | 14.41× |
| long | purego | 12 | 806.80 | 165.92 | 4.86× | 61.01 | 1.95 | 31.35× |
| edges | purego | 12 | 102.49 | 40.50 | 2.53× | 10.32 | 0.79 | 13.09× |
| scattered | purego | 12 | 3163.58 | 3230.36 | 0.98× | 27.03 | 2.20 | 12.28× |
| random | purego | 12 | 7208.49 | 7434.53 | 0.97× | 33.41 | 2.01 | 16.60× |
| rare | purego | 12 | 1302.93 | 1048.34 | 1.24× | 45.03 | 9.61 | 4.69× |
| dense | purego | 12 | 1993.93 | 2195.44 | 0.91× | 20.75 | 82.36 | 0.25× |

## External comparisons

The [driver](../../../ols_compare.py) uses preconverted CSR on all
three sparse paths. The table shows median fit times in microseconds.
Ratios divide the fastest external CSR fit by GoAI CSR time at the
same worker limit. Scikit-learn uses LSQR with tolerance 1e-12.
For local features, SciPy forms a sparse Gram matrix, derives its
bandwidth and uses solveh_banded with an intercept Schur complement.
Only the dense fallback can use multiple Go workers in FitCSR.

The [one-worker](csr-1.csv) and [twelve-worker](csr-12.csv) files
also show direct SciPy sparse matrix-vector products plus bias,
scikit-learn prediction and separate dense controls. The direct
product reuses GoAI coefficients. The driver checks every fitted
coefficient, intercept and prediction with relative and absolute
tolerances of 1e-8.

At one worker the long fit took 162 µs versus 593 µs for SciPy
and 6758 µs for scikit-learn. The direct SciPy product was faster on
window and dense prediction. Across all fit parameters and held-out
predictions, the largest absolute discrepancy was 6.54e-12.

| Case | Workers | GoAI CSR | sklearn CSR | SciPy band CSR | Ratio |
|---|---:|---:|---:|---:|---:|
| diagonal | 1 | 26.32 | 1984.42 | 165.92 | 6.31× |
| local | 1 | 108.96 | 2874.46 | 418.54 | 3.84× |
| window | 1 | 343.16 | 5122.75 | 1234.12 | 3.60× |
| blocks | 1 | 198.04 | 4046.96 | 675.50 | 3.41× |
| edges | 1 | 39.55 | 2144.00 | 211.75 | 5.35× |
| scattered | 1 | 1240.17 | 3695.54 | — | 2.98× |
| random | 1 | 2506.23 | 4165.92 | — | 1.66× |
| rare | 1 | 565.12 | 3229.75 | — | 5.72× |
| long | 1 | 162.08 | 6758.08 | 593.04 | 3.66× |
| dense | 1 | 2403.26 | 18925.50 | — | 7.87× |
| diagonal | 12 | 26.30 | 2074.79 | 173.54 | 6.60× |
| local | 12 | 109.35 | 2603.00 | 399.96 | 3.66× |
| window | 12 | 336.21 | 5271.00 | 1242.67 | 3.70× |
| blocks | 12 | 197.33 | 4003.58 | 679.08 | 3.44× |
| edges | 12 | 44.41 | 2130.75 | 227.58 | 5.13× |
| scattered | 12 | 1390.12 | 3509.96 | — | 2.52× |
| random | 12 | 2832.76 | 4031.00 | — | 1.42× |
| rare | 12 | 645.76 | 3268.38 | — | 5.06× |
| long | 12 | 162.40 | 7505.08 | 600.25 | 3.70× |
| dense | 12 | 1466.59 | 19684.08 | — | 13.42× |

## Reproduction

Run at this revision from the repository root with the Python
dependencies listed above and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
mkdir "$tmp/Sparse" "$tmp/CSR"
for tag in '' purego; do
  go test -tags="$tag" -c ./classic -o "$tmp/ols$tag.test"
  for p in 1 12; do
    for kind in Sparse CSR; do
      GOAI_OLS_DIR="$tmp/$kind" GOMAXPROCS=$p "$tmp/ols$tag.test" -test.run "^TestExportOLS$kind$"
    done
    diff -qr "$tmp/Sparse" "$tmp/CSR"
    for kind in Sparse CSR CSR Sparse Sparse CSR; do
      GOMAXPROCS=$p "$tmp/ols$tag.test" -test.run '^$' -test.bench "^BenchmarkOLS$kind$" -test.benchmem -test.benchtime 100ms
    done
  done
done
for p in 1 12; do
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/ols_compare.py "$tmp/ols.test" --csr --workers "$p" --rounds 3
done
```
