# Sparse least squares with a dense intercept

Apple M2 Pro, Go 1.27.5 darwin/arm64, NumPy 2.5.1, SciPy 1.18.0
and scikit-learn 1.9.0. All fits include feature inspection, formation
of the normal equations and the solve. Timings exclude fixture
generation and file I/O.

## Method

The solver scans dense float64 input rows, recording up to 32 active
indices per row in feature order. ARM64 skips groups of sixteen zeros
with a bitwise reduction that ignores only the sign bit. The portable
loop skips eight. Sampling can select a fallback but cannot discard a
feature. Every accepted row is checked for nonfinite values, and any
overfull row sends the fit to the existing implementation.

The largest distance between active features in one row bounds the
lower bandwidth of XᵀX. Up to 64 stored diagonals, Cholesky operates on
that band and handles the dense intercept last. The feature block needs
O(d × width) storage and O(d × width²) factorization work. For widely
separated features the solver feeds the sparse outer products into
the existing full Gram solve. For up to 256 columns, sampled scattered
rows prefer the previous sparse path. The new path applies to 128
through 4096 columns and at least 256 observations.

The [fixtures](../../../../../classic/ols_workload_test.go) use seed
(73, 5), Gaussian feature values, an intercept of 0.4 and additive noise.
Diagonal uses one feature per row. Edges uses three consecutive features,
local and long use five, window uses sixteen and blocks uses groups of
eight. Scattered, random and rare activate one cyclic feature and about
four random features. Dense and rare are controls. The normal equations
still square the condition number. Measurements on these fixtures do
not establish numerical stability for ill-conditioned inputs.

## Paired Go results

The table gives median milliseconds per fit and allocated bytes per fit
from three interleaved samples per build. Each sample targets 120 ms.
The slower baseline fits sometimes run only once per sample. Ratios
divide the median at d6034f812 by the updated median. The index pool
can retain buffers up to 16384 rows, with 72 bytes per row on arm64.
Warm allocation traffic excludes retained storage. Logs cover
[native one](s-1.txt), [native twelve](s-12.txt),
[portable one](spurego-1.txt) and [portable twelve](spurego-12.txt).

The ten exports matched byte for byte between revisions at both
worker limits and in both builds. At one worker, fitting 4608 rows
of 1536 features fell from 511.94 to 1.16 ms, and allocation traffic
from 188.96 MB to 102 KB. The dense and rare native controls took up
to 2.7% longer at twelve workers.

| Case | Build | Workers | Before ms | After ms | Speedup | Before bytes | After bytes |
|---|---|---:|---:|---:|---:|---:|---:|
| diagonal | native | 1 | 0.930 | 0.159 | 5.84× | 549504 | 8656 |
| local | native | 1 | 15.651 | 0.294 | 53.18× | 1233280 | 24912 |
| window | native | 1 | 22.966 | 0.515 | 44.60× | 2172930 | 86097 |
| blocks | native | 1 | 112.651 | 0.515 | 218.58× | 67775316 | 71760 |
| long | native | 1 | 511.939 | 1.157 | 442.36× | 188955744 | 102481 |
| edges | native | 1 | 3.579 | 0.101 | 35.33× | 565888 | 13264 |
| scattered | native | 1 | 8.533 | 1.462 | 5.84× | 1233280 | 1216995 |
| random | native | 1 | 23.236 | 2.928 | 7.94× | 2172928 | 2148451 |
| rare | native | 1 | 1.129 | 1.145 | 0.99× | 549504 | 549504 |
| dense | native | 1 | 1.985 | 1.989 | 1.00× | 565888 | 565888 |
| diagonal | native | 12 | 0.696 | 0.089 | 7.84× | 685109 | 8862 |
| local | native | 12 | 4.005 | 0.185 | 21.63× | 1295577 | 25303 |
| window | native | 12 | 5.731 | 0.414 | 13.83× | 2261201 | 86768 |
| blocks | native | 12 | 32.562 | 0.380 | 85.58× | 80359482 | 72588 |
| long | native | 12 | 147.027 | 0.753 | 195.26× | 188957408 | 104282 |
| edges | native | 12 | 1.221 | 0.082 | 14.81× | 587190 | 13466 |
| scattered | native | 12 | 2.604 | 1.306 | 1.99× | 1272713 | 1218726 |
| random | native | 12 | 5.748 | 2.697 | 2.13× | 2268947 | 2152737 |
| rare | native | 12 | 0.807 | 0.821 | 0.98× | 684992 | 684999 |
| dense | native | 12 | 0.933 | 0.958 | 0.97× | 549800 | 549809 |
| diagonal | purego | 1 | 1.401 | 0.282 | 4.96× | 549504 | 8656 |
| local | purego | 1 | 31.052 | 0.512 | 60.62× | 29612204 | 24912 |
| window | purego | 1 | 42.755 | 0.814 | 52.55× | 31567656 | 86097 |
| blocks | purego | 1 | 128.237 | 0.930 | 137.83× | 80358240 | 71760 |
| long | purego | 1 | 640.681 | 1.810 | 353.96× | 188955744 | 102481 |
| edges | purego | 1 | 7.695 | 0.168 | 45.91× | 9040216 | 13264 |
| scattered | purego | 1 | 16.504 | 3.315 | 4.98× | 13834338 | 1216994 |
| random | purego | 1 | 43.059 | 7.419 | 5.80× | 27373338 | 2148453 |
| rare | purego | 1 | 1.586 | 1.567 | 1.01× | 549504 | 549504 |
| dense | purego | 1 | 4.076 | 4.008 | 1.02× | 4823673 | 4823675 |
| diagonal | purego | 12 | 1.150 | 0.112 | 10.29× | 685222 | 8913 |
| local | purego | 12 | 10.647 | 0.213 | 50.00× | 36146875 | 25370 |
| window | purego | 12 | 16.230 | 0.464 | 34.97× | 38385149 | 86843 |
| blocks | purego | 12 | 46.903 | 0.451 | 103.99× | 80359978 | 72758 |
| long | purego | 12 | 273.733 | 0.819 | 334.38× | 188957424 | 104426 |
| edges | purego | 12 | 2.933 | 0.103 | 28.55× | 12571249 | 13506 |
| scattered | purego | 12 | 6.680 | 3.031 | 2.20× | 19228284 | 1217299 |
| random | purego | 12 | 17.108 | 7.029 | 2.43× | 36811617 | 2159784 |
| rare | purego | 12 | 1.296 | 1.264 | 1.03× | 684996 | 684998 |
| dense | purego | 12 | 1.988 | 1.900 | 1.05× | 6525876 | 6527278 |

## External comparison

The [driver](../../../ols_compare.py) measures three warm samples.
GoAI, dense scikit-learn and NumPy receive the same dense matrix.
NumPy forms normal equations and solves the full system. Sparse
scikit-learn and SciPy receive CSR matrices converted before timing.
SciPy forms a sparse Gram matrix, derives its bandwidth, packs the
lower band and solves two systems with solveh_banded to eliminate the
intercept. This control runs only on the six local fixtures.

The ratio divides the fastest measured external fit by GoAI time at
the same worker limit. The [one-worker](s-1.csv) and
[twelve-worker](s-12.csv) results include predictions on disjoint
queries and maximum absolute errors. The driver checks coefficients,
intercept and predictions with absolute and relative tolerances of 1e-8.

At one worker GoAI led the fastest external fit in eight cases.
On long, SciPy with preconverted CSR took 0.585 ms versus 1.084 ms
for GoAI, which reads a dense 56.6 MB matrix. NumPy led the dense
control. The largest absolute discrepancy across all fit parameters
and held-out predictions was 6.54e-12.

| Case | Workers | GoAI ms | sklearn ms | NumPy ms | sklearn CSR ms | SciPy band CSR ms | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| diagonal | 1 | 0.155 | 31.949 | 1.368 | 1.871 | 0.165 | 1.06× |
| local | 1 | 0.283 | 54.799 | 2.743 | 2.567 | 0.386 | 1.36× |
| window | 1 | 0.537 | 66.849 | 4.750 | 5.046 | 1.242 | 2.31× |
| blocks | 1 | 0.512 | 166.200 | 12.643 | 4.037 | 0.661 | 1.29× |
| edges | 1 | 0.101 | 16.284 | 0.834 | 2.034 | 0.200 | 1.98× |
| scattered | 1 | 1.494 | 35.347 | 1.600 | 3.548 | — | 1.07× |
| random | 1 | 2.992 | 66.931 | 4.773 | 3.919 | — | 1.31× |
| rare | 1 | 1.141 | 32.040 | 1.417 | 3.199 | — | 1.24× |
| long | 1 | 1.084 | 809.871 | 63.866 | 6.539 | 0.585 | 0.54× |
| dense | 1 | 2.039 | 12.385 | 0.596 | — | — | 0.29× |
| diagonal | 12 | 0.092 | 35.098 | 1.431 | 1.929 | 0.168 | 1.83× |
| local | 12 | 0.186 | 60.433 | 2.101 | 2.614 | 0.396 | 2.13× |
| window | 12 | 0.411 | 72.637 | 3.947 | 5.035 | 1.228 | 2.99× |
| blocks | 12 | 0.396 | 169.206 | 10.212 | 4.013 | 0.670 | 1.69× |
| edges | 12 | 0.084 | 17.491 | 0.838 | 2.050 | 0.208 | 2.46× |
| scattered | 12 | 1.308 | 37.315 | 1.336 | 3.559 | — | 1.02× |
| random | 12 | 2.635 | 72.469 | 3.937 | 3.800 | — | 1.44× |
| rare | 12 | 0.815 | 35.177 | 1.371 | 3.205 | — | 1.68× |
| long | 12 | 0.752 | 711.493 | 50.376 | 6.678 | 0.593 | 0.79× |
| dense | 12 | 0.951 | 13.775 | 0.610 | — | — | 0.64× |

## Reproduction

Run at this revision from the repository root. The overlay selects the
previous Fit implementation with the same test and benchmark harness.

```sh
set -e
tmp=$(mktemp -d)
git show d6034f812:classic/models.go > "$tmp/base.go"
printf '{"Replace":{"%s/classic/models.go":"%s/base.go"}}' "$PWD" "$tmp" > "$tmp/overlay.json"
mkdir "$tmp/old" "$tmp/new"
for tag in '' purego; do
  go test -tags="$tag" -overlay="$tmp/overlay.json" -c ./classic -o "$tmp/old$tag.test"
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  for p in 1 12; do
    for v in old new; do
      GOAI_OLS_DIR="$tmp/$v" GOMAXPROCS=$p "$tmp/$v$tag.test" -test.run '^TestExportOLSSparse$'
    done
    diff -qr "$tmp/old" "$tmp/new"
    for v in old new new old old new; do
      echo "$v"
      GOMAXPROCS=$p "$tmp/$v$tag.test" -test.run '^$' -test.bench '^BenchmarkOLSSparse$/.*/fit$' -test.benchmem -test.benchtime 120ms
    done
  done
done
for p in 1 12; do
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/ols_compare.py "$tmp/new.test" --sparse --workers "$p" --rounds 3
done
```
