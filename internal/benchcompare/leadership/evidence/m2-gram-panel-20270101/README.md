# Dense PCA and ordinary least squares on ARM64

Apple M2 Pro, darwin/arm64, Go 1.27.5, scikit-learn 1.9.0,
NumPy 2.5.1. The [fixtures](../../../../../classic/gram_workload_test.go)
use seeded float64 Gaussian features and a linear target with additive
noise. The sparse case has about five active features per observation.
The same input matrix is used by both estimators.

| Case | Rows | Features | Principal components |
|---|---:|---:|---:|
| small | 1024 | 16 | 5 |
| medium | 4000 | 40 | 10 |
| tall | 20000 | 100 | 10 |
| edge | 4097 | 97 | 13 |
| odd | 2051 | 129 | 24 |
| square | 512 | 128 | 20 |
| wide | 1024 | 256 | 32 |
| full | 2048 | 384 | 32 |
| sparse | 4096 | 128 | 12 |

## Method

The Gaussian mixture covariance kernel now accepts a range of output
rows. PCA centers each batch. OLS appends a constant and the target.
Both pass the same panel for the kernel's two inputs. Workers take
four output rows at a time, starting with the longest rows of the lower
triangle. Each entry accumulates observations in input order. The
serial workspace holds 32 KiB. Parallel fits can borrow a 2 MiB buffer
per call. A pool miss can increase allocation beyond the measured
steady-state average. Allocated bytes per operation exclude stack
space and do not measure peak retained memory.

At 512 or more samples, native dense OLS uses this path for 32–512
features with one worker and 257–512 with multiple workers. Existing
binary and sparse dispatch takes precedence. PCA uses the path for
32–160 features with one worker and 97–512 with multiple workers.
The ARM64 mean loop handles widths from 8 through 4096 independently.
Pure Go and race builds keep the portable algorithms.

## Paired fit timings

The [serial](paired-1.txt) and [parallel](paired-12.txt) logs contain
five interleaved samples per native revision with a 140 ms target.
Ratios divide the median at 9a2b0e886 by the new median. Both timings
include estimator construction, validation, packing and the final
solve. Input generation and export are untimed.

| Case | Workers | Before ms | After ms | Speedup | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|
| small/ols | 1 | 0.023 | 0.023 | 1.00× | 3744 | 3744 |
| small/pca | 1 | 0.039 | 0.035 | 1.11× | 7984 | 7984 |
| medium/ols | 1 | 0.319 | 0.229 | 1.39× | 17872 | 19808 |
| medium/pca | 1 | 0.464 | 0.357 | 1.30× | 44976 | 44800 |
| tall/ols | 1 | 7.994 | 5.156 | 1.55× | 93808 | 93696 |
| tall/pca | 1 | 17.987 | 6.269 | 2.87× | 34370094 | 442688 |
| edge/ols | 1 | 1.591 | 1.029 | 1.55× | 85616 | 93696 |
| edge/pca | 1 | 3.045 | 1.560 | 1.95× | 6856735 | 428464 |
| odd/ols | 1 | 1.455 | 0.917 | 1.59× | 143728 | 151808 |
| odd/pca | 1 | 2.996 | 1.822 | 1.64× | 5015760 | 737984 |
| square/ols | 1 | 0.417 | 0.295 | 1.41× | 143728 | 151808 |
| square/pca | 1 | 1.348 | 1.067 | 1.26× | 1746315 | 704512 |
| wide/ols | 1 | 3.709 | 2.046 | 1.81× | 549616 | 565888 |
| wide/pca | 1 | 7.381 | 7.343 | 1.01× | 6954403 | 6954408 |
| full/ols | 1 | 15.346 | 8.621 | 1.78× | 14463533 | 1233280 |
| full/pca | 1 | 24.442 | 24.339 | 1.00× | 18728040 | 18728040 |
| sparse/ols | 1 | 0.531 | 0.543 | 0.98× | 143616 | 143616 |
| sparse/pca | 1 | 4.563 | 2.527 | 1.81× | 9085390 | 696064 |
| small/ols | 12 | 0.035 | 0.035 | 1.00× | 3923 | 3923 |
| small/pca | 12 | 0.067 | 0.062 | 1.07× | 8096 | 8096 |
| medium/ols | 12 | 0.136 | 0.135 | 1.00× | 18053 | 18057 |
| medium/pca | 12 | 0.333 | 0.300 | 1.11× | 45088 | 45088 |
| tall/ols | 12 | 1.572 | 1.571 | 1.00× | 93984 | 94040 |
| tall/pca | 12 | 6.757 | 2.941 | 2.30× | 45897764 | 1094986 |
| edge/ols | 12 | 0.434 | 0.411 | 1.06× | 85794 | 85792 |
| edge/pca | 12 | 1.741 | 0.928 | 1.88× | 9659238 | 869948 |
| odd/ols | 12 | 0.424 | 0.421 | 1.01× | 143907 | 143909 |
| odd/pca | 12 | 1.801 | 1.193 | 1.51× | 6779606 | 1294609 |
| square/ols | 12 | 0.212 | 0.207 | 1.02× | 143906 | 143906 |
| square/pca | 12 | 1.136 | 0.900 | 1.26× | 1849106 | 1439641 |
| wide/ols | 12 | 1.002 | 0.962 | 1.04× | 549800 | 549807 |
| wide/pca | 12 | 4.503 | 3.843 | 1.17× | 7293571 | 4650168 |
| full/ols | 12 | 5.091 | 2.668 | 1.91× | 19518251 | 1300463 |
| full/pca | 12 | 12.684 | 9.719 | 1.31× | 19471069 | 7872504 |
| sparse/ols | 12 | 0.401 | 0.399 | 1.00× | 279105 | 279105 |
| sparse/pca | 12 | 2.339 | 1.393 | 1.68× | 10053312 | 1710071 |

## External fit comparisons

The [driver](../../../gram_compare.py) measures five 100 ms Go samples
and five Python calls after warm-up. GOMAXPROCS, VECLIB_MAXIMUM_THREADS
and threadpoolctl limit concurrency. Scikit-learn uses LinearRegression
or full PCA. The auto PCA column times its automatic solver separately.
NumPy solves the normal equations for OLS and uses eigh on the centered
sample covariance for PCA. GoAI's normal equations square the condition
number. These inputs do not establish numerical equivalence to SVD on
ill-conditioned or singular problems.

The [one-worker](compare-1.csv) and [twelve-worker](compare-12.csv)
files record the maximum absolute error in OLS coefficients and
intercept or PCA means and eigenvalues against both full references.
PCA also checks orthonormality and absolute cosines against both
sets of components. Automatic PCA may choose a randomized solver,
so the driver records its relative variance error separately.

| Case | Workers | GoAI ms | sklearn ms | NumPy ms | Auto ms | sklearn / GoAI | NumPy / GoAI |
|---|---:|---:|---:|---:|---:|---:|---:|
| edge/ols | 1 | 1.009 | 8.629 | 0.344 |  | 8.55× | 0.34× |
| edge/pca | 1 | 1.549 | 13.985 | 0.951 | 1.063 | 9.03× | 0.61× |
| full/ols | 1 | 8.603 | 36.274 | 1.608 |  | 4.22× | 0.19× |
| full/pca | 1 | 23.671 | 48.355 | 10.913 | 13.838 | 2.04× | 0.46× |
| medium/ols | 1 | 0.229 | 2.098 | 0.134 |  | 9.18× | 0.59× |
| medium/pca | 1 | 0.355 | 2.914 | 0.273 | 0.367 | 8.22× | 0.77× |
| odd/ols | 1 | 0.905 | 6.701 | 0.287 |  | 7.40× | 0.32× |
| odd/pca | 1 | 1.812 | 10.305 | 1.285 | 1.448 | 5.69× | 0.71× |
| small/ols | 1 | 0.023 | 0.379 | 0.027 |  | 16.58× | 1.16× |
| small/pca | 1 | 0.035 | 0.367 | 0.050 | 0.155 | 10.45× | 1.42× |
| sparse/ols | 1 | 0.540 | 14.906 | 0.383 |  | 27.58× | 0.71× |
| sparse/pca | 1 | 2.508 | 23.136 | 1.417 | 1.512 | 9.23× | 0.56× |
| square/ols | 1 | 0.295 | 3.414 | 0.131 |  | 11.59× | 0.45× |
| square/pca | 1 | 1.058 | 4.668 | 1.017 | 1.302 | 4.41× | 0.96× |
| tall/ols | 1 | 5.087 | 32.448 | 1.618 |  | 6.38× | 0.32× |
| tall/pca | 1 | 6.034 | 53.899 | 2.776 | 2.551 | 8.93× | 0.46× |
| wide/ols | 1 | 2.035 | 12.693 | 0.606 |  | 6.24× | 0.30× |
| wide/pca | 1 | 7.264 | 17.349 | 4.820 | 4.757 | 2.39× | 0.66× |
| edge/ols | 12 | 0.419 | 9.220 | 0.339 |  | 22.02× | 0.81× |
| edge/pca | 12 | 0.904 | 14.675 | 0.962 | 1.070 | 16.23× | 1.06× |
| full/ols | 12 | 2.679 | 38.037 | 1.613 |  | 14.20× | 0.60× |
| full/pca | 12 | 9.779 | 52.250 | 10.873 | 16.562 | 5.34× | 1.11× |
| medium/ols | 12 | 0.136 | 2.099 | 0.133 |  | 15.49× | 0.98× |
| medium/pca | 12 | 0.298 | 2.997 | 0.271 | 0.372 | 10.06× | 0.91× |
| odd/ols | 12 | 0.420 | 7.408 | 0.288 |  | 17.63× | 0.68× |
| odd/pca | 12 | 1.181 | 11.952 | 1.281 | 1.435 | 10.12× | 1.09× |
| small/ols | 12 | 0.035 | 0.380 | 0.027 |  | 10.84× | 0.77× |
| small/pca | 12 | 0.062 | 0.374 | 0.050 | 0.158 | 6.00× | 0.80× |
| sparse/ols | 12 | 0.393 | 16.626 | 0.387 |  | 42.33× | 0.98× |
| sparse/pca | 12 | 1.358 | 25.462 | 1.410 | 1.518 | 18.75× | 1.04× |
| square/ols | 12 | 0.208 | 3.498 | 0.133 |  | 16.82× | 0.64× |
| square/pca | 12 | 0.907 | 4.804 | 1.008 | 1.311 | 5.30× | 1.11× |
| tall/ols | 12 | 1.551 | 35.320 | 1.648 |  | 22.77× | 1.06× |
| tall/pca | 12 | 2.834 | 57.934 | 2.815 | 2.719 | 20.44× | 0.99× |
| wide/ols | 12 | 0.970 | 13.048 | 0.609 |  | 13.46× | 0.63× |
| wide/pca | 12 | 3.885 | 18.136 | 4.800 | 4.788 | 4.67× | 1.24× |

## Results and limitations

All nine exports containing both fits matched the previous revision
byte for byte at both worker limits in native and pure Go builds.
Against the full external references the maximum absolute error was
below 3.6e-14 and all absolute component cosines exceeded 0.99999999999.
The maximum relative variance difference against automatic PCA was
7.57% across the fixtures.

Tall PCA allocated 1.09 MB per fit at twelve workers, down from
45.90 MB. Its external time was close to both automatic PCA and
NumPy, which were faster by 0.115 and 0.019 ms respectively.
On the 384-feature fixture at twelve workers, GoAI led both PCA
controls but trailed NumPy on OLS. The unchanged sparse OLS path
measured 2% slower at one worker. Small differences are sensitive
to machine load and pool occupancy.

## Reproduction

Run at repository root with scikit-learn, NumPy and threadpoolctl installed.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 9a2b0e886
cp classic/gram_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o "$tmp/after$tag.test"
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_GRAM_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportGramFit$'
  done
  diff -qr $tmp/before $tmp/after
  if [ "$tag" = purego ];then continue;fi
  for phase in before after after before before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase.test -test.run '^$' -test.bench '^BenchmarkGramFit$' -test.benchmem -test.benchtime=140ms
  done >$tmp/paired-$w.txt
 done
done
for w in 1 12;do
 PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/gram_compare.py $tmp/after.test --workers "$w" >$tmp/compare-$w.csv
done
rm "$tmp/base/classic/gram_workload_test.go"
git worktree remove "$tmp/base"
```
