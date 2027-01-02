# Eigenvector recovery and projection

Apple M2 Pro, Go 1.27.5 darwin/arm64, SciPy 1.18.0 and NumPy 2.5.1.
The [workloads](../../../../../linalg/eigen_workload_test.go) cover
the public Eigh API (full) and the internal SymEigTop solver used by
PCA (top). The smaller top solves serve as controls.

## Method

The shifted tridiagonal solver interleaves elimination from the two
ends of the matrix. It stores left multipliers in the output vector
until substitution, saving one temporary vector per worker.
The overlap checks use four independent partial sums and retain
the prior residual and orthogonality limits. Rounding can differ.

In a dense Householder sequence each reflector touches one additional
row. The projection loop computes the next dot products as it writes
the current update, then includes the new row. The first dot product
and last update are separate. Portable Go processes four columns
at once and native ARM64 processes sixteen. Reflectors with leading
zeros or gaps retain the separate passes.

## Paired Go measurements

Ratios divide prior (e653a5efc) by new. Times are median milliseconds
over three interleaved 120 ms samples per build. Allocation bytes and
counts per call are medians after warm-up and exclude retained pools.
Worker limits set GOMAXPROCS.

| Case | Solve | Build | Workers | Prior ms | New ms | Ratio | Prior B | New B | Prior allocs | New allocs |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small | full | native | 1 | 0.057 | 0.054 | 1.05× | 19264 | 19264 | 13 | 13 |
| small | top | native | 1 | 0.051 | 0.052 | 0.98× | 18560 | 18560 | 8 | 8 |
| odd | full | native | 1 | 1.098 | 0.987 | 1.11× | 313585 | 312433 | 22 | 21 |
| odd | top | native | 1 | 0.672 | 0.684 | 0.98× | 29712 | 29736 | 12 | 12 |
| dense | full | native | 1 | 5.711 | 5.106 | 1.12× | 1111158 | 1109110 | 22 | 21 |
| dense | top | native | 1 | 3.215 | 3.421 | 0.94× | 111925 | 114195 | 12 | 12 |
| large | full | native | 1 | 34.106 | 28.311 | 1.20× | 4319232 | 4315136 | 22 | 21 |
| large | top | native | 1 | 18.852 | 19.789 | 0.95× | 6785073 | 6785073 | 14 | 14 |
| clustered | full | native | 1 | 6.646 | 6.562 | 1.01× | 1635440 | 1635440 | 21 | 21 |
| clustered | top | native | 1 | 2.776 | 2.849 | 0.97× | 97062 | 101533 | 12 | 12 |
| blocks | full | native | 1 | 1.372 | 1.463 | 0.94× | 4392000 | 4392000 | 46 | 46 |
| blocks | top | native | 1 | 0.860 | 0.920 | 0.94× | 274624 | 274624 | 40 | 40 |
| diagonal | full | native | 1 | 0.615 | 0.622 | 0.99× | 4247360 | 4247360 | 13 | 13 |
| diagonal | top | native | 1 | 0.090 | 0.090 | 0.99× | 96896 | 96896 | 7 | 7 |
| tridiagonal | full | native | 1 | 15.367 | 11.554 | 1.33× | 4319232 | 4315136 | 22 | 21 |
| tridiagonal | top | native | 1 | 8.932 | 9.881 | 0.90× | 6559094 | 6580606 | 14 | 14 |
| uneven | full | native | 1 | 2.765 | 2.981 | 0.93× | 3240800 | 3239648 | 55 | 54 |
| uneven | top | native | 1 | 1.648 | 1.858 | 0.89× | 216038 | 216716 | 42 | 42 |
| bridge | full | native | 1 | 11.368 | 12.766 | 0.89× | 3268464 | 3268464 | 21 | 21 |
| bridge | top | native | 1 | 6.878 | 6.891 | 1.00× | 191475 | 191475 | 12 | 12 |
| small | full | native | 12 | 0.050 | 0.051 | 0.98× | 19264 | 19266 | 13 | 13 |
| small | top | native | 12 | 0.049 | 0.049 | 0.99× | 18560 | 18560 | 8 | 8 |
| odd | full | native | 12 | 0.828 | 0.793 | 1.04× | 486569 | 472679 | 54 | 42 |
| odd | top | native | 12 | 0.592 | 0.588 | 1.01× | 39202 | 39183 | 15 | 15 |
| dense | full | native | 12 | 3.821 | 3.488 | 1.10× | 1517018 | 1492437 | 57 | 45 |
| dense | top | native | 12 | 2.717 | 2.767 | 0.98× | 130079 | 132652 | 16 | 16 |
| large | full | native | 12 | 21.174 | 18.204 | 1.16× | 5130274 | 5081184 | 57 | 45 |
| large | top | native | 12 | 15.020 | 14.967 | 1.00× | 6863355 | 6834327 | 22 | 22 |
| clustered | full | native | 12 | 3.661 | 3.671 | 1.00× | 1995969 | 1995973 | 35 | 35 |
| clustered | top | native | 12 | 2.494 | 2.498 | 1.00× | 110565 | 109882 | 15 | 15 |
| blocks | full | native | 12 | 0.985 | 0.987 | 1.00× | 4458374 | 4458384 | 54 | 54 |
| blocks | top | native | 12 | 0.344 | 0.320 | 1.08× | 340951 | 340953 | 48 | 48 |
| diagonal | full | native | 12 | 0.522 | 0.534 | 0.98× | 4247362 | 4247360 | 13 | 13 |
| diagonal | top | native | 12 | 0.082 | 0.085 | 0.96× | 96896 | 96896 | 7 | 7 |
| tridiagonal | full | native | 12 | 10.807 | 8.664 | 1.25× | 5130289 | 5081141 | 57 | 45 |
| tridiagonal | top | native | 12 | 6.709 | 6.567 | 1.02× | 6574223 | 6579789 | 18 | 18 |
| uneven | full | native | 12 | 1.303 | 1.282 | 1.02× | 3532518 | 3518698 | 100 | 88 |
| uneven | top | native | 12 | 0.759 | 0.764 | 0.99× | 452978 | 428888 | 56 | 55 |
| bridge | full | native | 12 | 6.893 | 6.939 | 0.99× | 3899307 | 3899320 | 35 | 35 |
| bridge | top | native | 12 | 5.503 | 5.603 | 0.98× | 212095 | 212095 | 16 | 16 |
| small | full | purego | 1 | 0.051 | 0.051 | 0.99× | 19264 | 19264 | 13 | 13 |
| small | top | purego | 1 | 0.049 | 0.050 | 0.98× | 18560 | 18560 | 8 | 8 |
| odd | full | purego | 1 | 1.526 | 1.227 | 1.24× | 300017 | 298865 | 22 | 21 |
| odd | top | purego | 1 | 0.745 | 0.741 | 1.01× | 29987 | 30001 | 12 | 12 |
| dense | full | purego | 1 | 9.417 | 6.855 | 1.37× | 1086584 | 1084535 | 22 | 21 |
| dense | top | purego | 1 | 3.877 | 3.822 | 1.01× | 125946 | 120944 | 12 | 12 |
| large | full | purego | 1 | 62.881 | 44.481 | 1.41× | 4270080 | 4265984 | 22 | 21 |
| large | top | purego | 1 | 24.123 | 24.167 | 1.00× | 6904924 | 6904924 | 15 | 15 |
| clustered | full | purego | 1 | 12.064 | 10.652 | 1.13× | 1610864 | 1610864 | 21 | 21 |
| clustered | top | purego | 1 | 3.415 | 3.334 | 1.02× | 105875 | 105875 | 12 | 12 |
| blocks | full | purego | 1 | 1.362 | 1.340 | 1.02× | 4392000 | 4392000 | 46 | 46 |
| blocks | top | purego | 1 | 0.864 | 0.879 | 0.98× | 274624 | 274624 | 40 | 40 |
| diagonal | full | purego | 1 | 0.551 | 0.553 | 1.00× | 4247360 | 4247360 | 13 | 13 |
| diagonal | top | purego | 1 | 0.082 | 0.082 | 1.00× | 96896 | 96896 | 7 | 7 |
| tridiagonal | full | purego | 1 | 14.636 | 10.758 | 1.36× | 4270080 | 4265984 | 22 | 21 |
| tridiagonal | top | purego | 1 | 9.274 | 8.893 | 1.04× | 6569077 | 6559094 | 14 | 14 |
| uneven | full | purego | 1 | 3.546 | 3.074 | 1.15× | 3217120 | 3215968 | 55 | 54 |
| uneven | top | purego | 1 | 1.768 | 1.764 | 1.00× | 216716 | 216575 | 42 | 42 |
| bridge | full | purego | 1 | 20.875 | 20.596 | 1.01× | 3224688 | 3224688 | 21 | 21 |
| bridge | top | purego | 1 | 7.974 | 7.849 | 1.02× | 216772 | 202718 | 12 | 12 |
| small | full | purego | 12 | 0.051 | 0.051 | 1.00× | 19266 | 19266 | 13 | 13 |
| small | top | purego | 12 | 0.050 | 0.049 | 1.01× | 18560 | 18560 | 8 | 8 |
| odd | full | purego | 12 | 0.945 | 0.889 | 1.06× | 379091 | 365230 | 57 | 45 |
| odd | top | purego | 12 | 0.657 | 0.688 | 0.95× | 39434 | 39554 | 15 | 15 |
| dense | full | purego | 12 | 4.658 | 4.273 | 1.09× | 1221810 | 1197395 | 57 | 45 |
| dense | top | purego | 12 | 3.307 | 3.423 | 0.97× | 137706 | 141370 | 16 | 16 |
| large | full | purego | 12 | 27.851 | 25.444 | 1.09× | 4540470 | 4491296 | 57 | 45 |
| large | top | purego | 12 | 19.370 | 20.172 | 0.96× | 6900981 | 6950813 | 22 | 22 |
| clustered | full | purego | 12 | 4.821 | 4.777 | 1.01× | 1701053 | 1701052 | 35 | 35 |
| clustered | top | purego | 12 | 3.042 | 3.151 | 0.97× | 119020 | 120086 | 15 | 15 |
| blocks | full | purego | 12 | 0.997 | 1.020 | 0.98× | 4458418 | 4458413 | 54 | 54 |
| blocks | top | purego | 12 | 0.302 | 0.358 | 0.84× | 340949 | 340954 | 48 | 48 |
| diagonal | full | purego | 12 | 0.513 | 0.597 | 0.86× | 4247360 | 4247364 | 13 | 13 |
| diagonal | top | purego | 12 | 0.082 | 0.084 | 0.98× | 96896 | 96896 | 7 | 7 |
| tridiagonal | full | purego | 12 | 10.585 | 8.528 | 1.24× | 4540465 | 4491310 | 57 | 45 |
| tridiagonal | top | purego | 12 | 6.653 | 6.888 | 0.97× | 6574218 | 6574234 | 18 | 18 |
| uneven | full | purego | 12 | 1.463 | 1.501 | 0.97× | 3371690 | 3357824 | 110 | 98 |
| uneven | top | purego | 12 | 0.839 | 0.847 | 0.99× | 388257 | 394289 | 56 | 56 |
| bridge | full | purego | 12 | 9.096 | 9.645 | 0.94× | 3374006 | 3373992 | 35 | 35 |
| bridge | top | purego | 12 | 6.726 | 6.791 | 0.99× | 232361 | 232361 | 16 | 16 |

## Dense library comparisons

The [driver](../../../../../testdata/bench_eigen.py) measures GoAI
again over three 100 ms samples. NumPy and SciPy times are medians
of three calls after warm-up.
Only full solves appear below. Ratio divides the faster
available external time by GoAI time. All times are milliseconds.
Worker limits set GOMAXPROCS and native thread pools. Additional
controls, including SciPy with tridiagonal storage, are in the CSVs.

| Case | Solve | Build | Workers | GoAI | SciPy | NumPy | Ratio |
|---|---|---|---:|---:|---:|---:|---:|
| small | full | native | 1 | 0.052 | 0.085 | 0.069 | 1.32× |
| odd | full | native | 1 | 0.960 | 1.380 | 0.997 | 1.04× |
| dense | full | native | 1 | 6.561 | 5.528 | 4.416 | 0.67× |
| large | full | native | 1 | 26.902 | 30.543 | 20.846 | 0.77× |
| clustered | full | native | 1 | 6.743 | 5.383 | 4.330 | 0.64× |
| blocks | full | native | 1 | 1.540 | 18.832 | 15.877 | 10.31× |
| diagonal | full | native | 1 | 0.581 | 17.733 | 15.034 | 25.89× |
| tridiagonal | full | native | 1 | 11.180 | 36.123 | 16.713 | 1.49× |
| uneven | full | native | 1 | 2.441 | 8.996 | 7.859 | 3.22× |
| bridge | full | native | 1 | 11.454 | 16.675 | 8.505 | 0.74× |
| small | full | native | 12 | 0.050 | 0.084 | 0.066 | 1.32× |
| odd | full | native | 12 | 0.788 | 1.383 | 0.986 | 1.25× |
| dense | full | native | 12 | 3.501 | 5.619 | 4.453 | 1.27× |
| large | full | native | 12 | 18.215 | 30.037 | 20.811 | 1.14× |
| clustered | full | native | 12 | 3.695 | 5.352 | 4.333 | 1.17× |
| blocks | full | native | 12 | 0.988 | 18.962 | 15.932 | 16.12× |
| diagonal | full | native | 12 | 0.537 | 17.804 | 15.047 | 28.05× |
| tridiagonal | full | native | 12 | 8.097 | 36.390 | 16.741 | 2.07× |
| uneven | full | native | 12 | 1.273 | 8.896 | 7.858 | 6.17× |
| bridge | full | native | 12 | 6.959 | 16.573 | 8.518 | 1.22× |
| small | full | purego | 1 | 0.050 | 0.092 | 0.076 | 1.51× |
| odd | full | purego | 1 | 1.205 | 1.452 | 1.096 | 0.91× |
| dense | full | purego | 1 | 6.836 | 5.768 | 4.851 | 0.71× |
| large | full | purego | 1 | 43.690 | 39.738 | 31.904 | 0.73× |
| clustered | full | purego | 1 | 10.495 | 6.018 | 4.830 | 0.46× |
| blocks | full | purego | 1 | 1.297 | 23.523 | 21.060 | 16.24× |
| diagonal | full | purego | 1 | 0.526 | 21.067 | 16.730 | 31.81× |
| tridiagonal | full | purego | 1 | 10.854 | 37.299 | 17.111 | 1.58× |
| uneven | full | purego | 1 | 6.136 | 9.425 | 7.873 | 1.28× |
| bridge | full | purego | 1 | 59.426 | 18.634 | 8.914 | 0.15× |
| small | full | purego | 12 | 0.053 | 0.173 | 0.132 | 2.48× |
| odd | full | purego | 12 | 0.920 | 1.479 | 1.219 | 1.32× |
| dense | full | purego | 12 | 4.232 | 9.698 | 4.890 | 1.16× |
| large | full | purego | 12 | 24.423 | 35.138 | 27.751 | 1.14× |
| clustered | full | purego | 12 | 4.852 | 5.971 | 4.792 | 0.99× |
| blocks | full | purego | 12 | 1.062 | 24.895 | 18.493 | 17.42× |
| diagonal | full | purego | 12 | 0.546 | 20.277 | 17.293 | 31.65× |
| tridiagonal | full | purego | 12 | 17.938 | 61.863 | 18.052 | 1.01× |
| uneven | full | purego | 12 | 3.931 | 11.931 | 8.906 | 2.27× |
| bridge | full | purego | 12 | 9.756 | 17.493 | 9.936 | 1.02× |

The larger dense solve still trails NumPy at one native worker.
With twelve workers it took 18.22 ms versus NumPy at 20.81 ms.
SciPy given only the diagonal and subdiagonal remains faster
than GoAI on tridiagonal matrices.

## Longer controls

Three native one-worker controls slowed in the initial short runs.
A [second run](exrepeat.txt) reversed the build order and measured
five 400 ms samples per build. The initial slowdowns did not repeat.
Times are median milliseconds.

| Case | Build | Workers | Prior | New | Ratio |
|---|---|---:|---:|---:|---:|
| large | native | 1 | 34.040 | 26.469 | 1.29× |
| blocks | native | 1 | 1.336 | 1.315 | 1.02× |
| uneven | native | 1 | 2.607 | 2.435 | 1.07× |
| bridge | native | 1 | 11.086 | 10.966 | 1.01× |

All eigenvalues matched the respective prior builds exactly.
Maximum absolute eigenvector entry change was below 2.45e-15.
Maximum relative residual was below 7.6e-15 and maximum
orthogonality error was below 9.7e-13.

## Verification

The [projection tests](../../../../../internal/linalg/eigen_project_test.go)
compare fused projection with scalar reflectors, check sentinel
values, exercise both endpoint pivots and cover overlap tails.
The external driver checks eigenvalues against SciPy for both
operations and NumPy for the complete spectrum. Logs include
relative residuals and orthogonality errors for all ten matrices.

| Build | Workers | Go samples | External |
|---|---:|---|---|
| Native | 1 | [log](ex-p1.txt) | [CSV](ex-ext1.csv) |
| Native | 12 | [log](ex-p12.txt) | [CSV](ex-ext12.csv) |
| Pure Go | 1 | [log](expurego-p1.txt) | [CSV](expurego-ext1.csv) |
| Pure Go | 12 | [log](expurego-p12.txt) | [CSV](expurego-ext12.csv) |

## Reproduction

Run at the repository root with the Python packages above and
threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" e653a5efc
for tag in '' purego;do
 (cd "$tmp/prior" && go test -tags="$tag" -c ./linalg -o "$tmp/exbase$tag.test")
done
git worktree remove "$tmp/prior"
for tag in '' purego;do
 go test -tags="$tag" -c ./linalg -o $tmp/exnew$tag.test
 for p in 1 12;do
  for phase in base new new base base new;do
   echo $phase
   GOMAXPROCS=$p $tmp/ex$phase$tag.test -test.run '^$' -test.bench '^BenchmarkEigenWorkload$' -test.benchmem -test.benchtime 120ms
  done >$tmp/ex$tag-p$p.txt
 done
done
for tag in '' purego;do
 for p in 1 12;do
  python3 testdata/bench_eigen.py $tmp/exnew$tag.test --workers $p --rounds 3 >$tmp/ex$tag-ext$p.csv
 done
done
mkdir -p $tmp/exprior $tmp/exout
for tag in '' purego;do
 GOAI_EIGEN_DIR=$tmp/exprior $tmp/exbase$tag.test -test.run '^TestExportEigen$'
 GOAI_EIGEN_DIR=$tmp/exout $tmp/exnew$tag.test -test.run '^TestExportEigen$'
 python3 - $tmp/exprior $tmp/exout <<'PY'
from pathlib import Path
import numpy as np,sys
old,new=map(Path,sys.argv[1:])
files=list(old.glob('*.bin'))
assert len(files)==50
worst=0
for f in files:
 a,b=[np.fromfile(p,'<f8') for p in (f,new/f.name)]
 if f.name.endswith(('-v.bin','-vectors.bin')):
  worst=max(worst,np.max(abs(a-b)))
  np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)
 else:
  np.testing.assert_array_equal(a,b)
print('max vector difference',worst)
PY
done
for phase in new base base new new base base new new base;do
 echo $phase
 GOMAXPROCS=1 $tmp/ex$phase.test -test.run '^$' -test.bench '^BenchmarkEigenWorkload$/(blocks|uneven|bridge|large)$/full$' -test.benchmem -test.benchtime 400ms
done >$tmp/exrepeat.txt
```
