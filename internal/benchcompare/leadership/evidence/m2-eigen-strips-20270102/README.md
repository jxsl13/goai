# Full symmetric eigenvectors

Apple M2 Pro, Go 1.27.5 darwin/arm64, SciPy 1.18.0 and NumPy 2.5.1.
The [workloads](../../../../../linalg/eigen_workload_test.go) cover
the public Eigh API (full) and the internal SymEigTop solver used by
PCA (top). The smaller top solves serve as controls.

## Method

A one-worker purego CPU profile of large, tridiagonal and bridge
full solves attributed 56% of samples to rotation replay and 30%
to constructing the Householder basis. Portable builds now apply
the reflectors to four columns together with one panel per worker.
This adds scratch proportional to the matrix dimension per worker.
Native ARM64 retains its sixteen-column kernel.

Eight rows share rotation loads. Each pair leaves its left output
available for the next pair. Both builds scan each strip for an
exact zero suffix at the beginning of each batch. Since rotations
visit adjacent columns from right to left, a sweep can extend the
right edge by at most one position. Pairs strictly beyond this edge
only rotate zeros. Skipping them can change the sign of a zero.

## Paired Go measurements

Ratios divide prior (bd9f45cdd) by new. Times are median milliseconds
over three interleaved 120 ms samples per build. Allocation bytes and
counts per call are medians after warm-up and exclude retained pools.
Worker limits set GOMAXPROCS.

| Case | Solve | Build | Workers | Prior ms | New ms | Ratio | Prior B | New B | Prior allocs | New allocs |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small | full | native | 1 | 0.055 | 0.053 | 1.05× | 19392 | 19392 | 14 | 14 |
| small | top | native | 1 | 0.054 | 0.053 | 1.01× | 18688 | 18688 | 9 | 9 |
| odd | full | native | 1 | 1.436 | 1.417 | 1.01× | 586336 | 586336 | 20 | 20 |
| odd | top | native | 1 | 0.677 | 0.674 | 1.00× | 29712 | 29723 | 12 | 12 |
| dense | full | native | 1 | 7.691 | 8.255 | 0.93× | 1633424 | 1633424 | 21 | 21 |
| dense | top | native | 1 | 3.311 | 3.371 | 0.98× | 113034 | 114195 | 12 | 12 |
| large | full | native | 1 | 51.424 | 54.488 | 0.94× | 5355632 | 5355632 | 23 | 23 |
| large | top | native | 1 | 19.515 | 20.575 | 0.95× | 6785073 | 6835000 | 14 | 14 |
| clustered | full | native | 1 | 7.065 | 7.222 | 0.98× | 1633376 | 1633376 | 20 | 20 |
| clustered | top | native | 1 | 2.852 | 2.993 | 0.95× | 98741 | 101533 | 12 | 12 |
| blocks | full | native | 1 | 1.416 | 1.500 | 0.94× | 4394048 | 4394048 | 62 | 62 |
| blocks | top | native | 1 | 0.938 | 0.893 | 1.05× | 276672 | 276672 | 56 | 56 |
| diagonal | full | native | 1 | 0.612 | 0.608 | 1.01× | 4247360 | 4247360 | 13 | 13 |
| diagonal | top | native | 1 | 0.098 | 0.090 | 1.09× | 96896 | 96896 | 7 | 7 |
| tridiagonal | full | native | 1 | 40.232 | 35.418 | 1.14× | 5355632 | 5355632 | 23 | 23 |
| tridiagonal | top | native | 1 | 9.286 | 9.413 | 0.99× | 6559094 | 6569077 | 14 | 14 |
| uneven | full | native | 1 | 3.197 | 3.125 | 1.02× | 3514032 | 3514032 | 57 | 57 |
| uneven | top | native | 1 | 1.658 | 1.731 | 0.96× | 216300 | 216811 | 46 | 46 |
| bridge | full | native | 1 | 12.534 | 11.585 | 1.08× | 3265248 | 3265248 | 20 | 20 |
| bridge | top | native | 1 | 6.821 | 6.933 | 0.98× | 191475 | 191475 | 12 | 12 |
| small | full | native | 12 | 0.050 | 0.051 | 0.98× | 19394 | 19394 | 14 | 14 |
| small | top | native | 12 | 0.049 | 0.050 | 0.99× | 18688 | 18688 | 9 | 9 |
| odd | full | native | 12 | 0.919 | 0.939 | 0.98× | 733990 | 733896 | 31 | 31 |
| odd | top | native | 12 | 0.624 | 0.622 | 1.00× | 39311 | 39310 | 15 | 15 |
| dense | full | native | 12 | 4.225 | 4.247 | 0.99× | 1994320 | 1994591 | 36 | 37 |
| dense | top | native | 12 | 2.969 | 2.805 | 1.06× | 131758 | 130902 | 16 | 16 |
| large | full | native | 12 | 22.726 | 22.529 | 1.01× | 6076661 | 6076642 | 40 | 40 |
| large | top | native | 12 | 15.843 | 15.887 | 1.00× | 6863359 | 6863359 | 22 | 22 |
| clustered | full | native | 12 | 3.785 | 3.810 | 0.99× | 1993904 | 1993922 | 34 | 34 |
| clustered | top | native | 12 | 2.563 | 2.567 | 1.00× | 111241 | 111275 | 15 | 15 |
| blocks | full | native | 12 | 1.019 | 1.008 | 1.01× | 4460414 | 4460424 | 70 | 70 |
| blocks | top | native | 12 | 0.334 | 0.363 | 0.92× | 342999 | 343001 | 64 | 64 |
| diagonal | full | native | 12 | 0.533 | 0.534 | 1.00× | 4247360 | 4247362 | 13 | 13 |
| diagonal | top | native | 12 | 0.084 | 0.084 | 0.99× | 96896 | 96896 | 7 | 7 |
| tridiagonal | full | native | 12 | 13.903 | 13.237 | 1.05× | 6076648 | 6076624 | 40 | 40 |
| tridiagonal | top | native | 12 | 6.875 | 6.832 | 1.01× | 6579789 | 6579789 | 18 | 18 |
| uneven | full | native | 12 | 1.440 | 1.446 | 1.00× | 3780404 | 3780399 | 80 | 80 |
| uneven | top | native | 12 | 0.769 | 0.790 | 0.97× | 467181 | 452745 | 60 | 60 |
| bridge | full | native | 12 | 7.163 | 7.101 | 1.01× | 3896098 | 3896109 | 34 | 34 |
| bridge | top | native | 12 | 5.862 | 5.514 | 1.06× | 215469 | 212162 | 16 | 16 |
| small | full | purego | 1 | 0.051 | 0.052 | 0.97× | 19392 | 19392 | 14 | 14 |
| small | top | purego | 1 | 0.049 | 0.050 | 0.98× | 18688 | 18688 | 9 | 9 |
| odd | full | purego | 1 | 3.240 | 2.089 | 1.55× | 567904 | 572768 | 19 | 20 |
| odd | top | purego | 1 | 0.735 | 0.746 | 0.98× | 29958 | 30002 | 12 | 12 |
| dense | full | purego | 1 | 23.271 | 13.424 | 1.73× | 1600656 | 1608848 | 20 | 21 |
| dense | top | purego | 1 | 3.813 | 3.877 | 0.98× | 120944 | 122519 | 12 | 12 |
| large | full | purego | 1 | 174.626 | 96.086 | 1.82× | 5290096 | 5306480 | 22 | 23 |
| large | top | purego | 1 | 23.836 | 24.210 | 0.98× | 6835000 | 6904924 | 14 | 15 |
| clustered | full | purego | 1 | 21.075 | 11.976 | 1.76× | 1600608 | 1608800 | 19 | 20 |
| clustered | top | purego | 1 | 3.342 | 3.394 | 0.98× | 105875 | 105875 | 12 | 12 |
| blocks | full | purego | 1 | 1.319 | 1.345 | 0.98× | 4394048 | 4394048 | 62 | 62 |
| blocks | top | purego | 1 | 0.852 | 0.865 | 0.98× | 276672 | 276672 | 56 | 56 |
| diagonal | full | purego | 1 | 0.534 | 0.554 | 0.96× | 4247360 | 4247360 | 13 | 13 |
| diagonal | top | purego | 1 | 0.082 | 0.083 | 0.98× | 96896 | 96896 | 7 | 7 |
| tridiagonal | full | purego | 1 | 105.015 | 57.773 | 1.82× | 5290096 | 5306480 | 22 | 23 |
| tridiagonal | top | purego | 1 | 9.003 | 9.130 | 0.99× | 6569077 | 6569077 | 14 | 14 |
| uneven | full | purego | 1 | 5.857 | 4.015 | 1.46× | 3482032 | 3490352 | 55 | 57 |
| uneven | top | purego | 1 | 1.764 | 1.771 | 1.00× | 217087 | 217087 | 46 | 46 |
| bridge | full | purego | 1 | 43.764 | 20.531 | 2.13× | 3207904 | 3221472 | 19 | 20 |
| bridge | top | purego | 1 | 7.947 | 7.831 | 1.01× | 202718 | 202718 | 12 | 12 |
| small | full | purego | 12 | 0.051 | 0.052 | 0.97× | 19394 | 19394 | 14 | 14 |
| small | top | purego | 12 | 0.049 | 0.050 | 0.98× | 18688 | 18688 | 9 | 9 |
| odd | full | purego | 12 | 1.302 | 1.147 | 1.14× | 568258 | 626461 | 22 | 34 |
| odd | top | purego | 12 | 0.672 | 0.685 | 0.98× | 39492 | 39555 | 15 | 15 |
| dense | full | purego | 12 | 6.911 | 5.513 | 1.25× | 1600776 | 1699494 | 24 | 37 |
| dense | top | purego | 12 | 3.337 | 3.397 | 0.98× | 138869 | 138869 | 16 | 16 |
| large | full | purego | 12 | 43.303 | 32.660 | 1.33× | 5290304 | 5486800 | 29 | 40 |
| large | top | purego | 12 | 19.758 | 20.119 | 0.98× | 6900965 | 6900968 | 22 | 22 |
| clustered | full | purego | 12 | 6.194 | 4.955 | 1.25× | 1600753 | 1698987 | 22 | 34 |
| clustered | top | purego | 12 | 3.052 | 3.154 | 0.97× | 119020 | 119020 | 15 | 15 |
| blocks | full | purego | 12 | 1.064 | 1.237 | 0.86× | 4460445 | 4460422 | 70 | 70 |
| blocks | top | purego | 12 | 0.319 | 0.362 | 0.88× | 342998 | 343002 | 64 | 64 |
| diagonal | full | purego | 12 | 0.527 | 0.571 | 0.92× | 4247362 | 4247364 | 13 | 13 |
| diagonal | top | purego | 12 | 0.083 | 0.085 | 0.98× | 96896 | 96896 | 7 | 7 |
| tridiagonal | full | purego | 12 | 23.192 | 16.659 | 1.39× | 5290210 | 5486828 | 28 | 40 |
| tridiagonal | top | purego | 12 | 6.841 | 6.923 | 0.99× | 6574223 | 6579794 | 18 | 18 |
| uneven | full | purego | 12 | 2.076 | 1.700 | 1.22× | 3519670 | 3619490 | 66 | 90 |
| uneven | top | purego | 12 | 0.854 | 0.873 | 0.98× | 376927 | 415860 | 60 | 60 |
| bridge | full | purego | 12 | 13.438 | 9.289 | 1.45× | 3207963 | 3370784 | 22 | 34 |
| bridge | top | purego | 12 | 6.689 | 6.750 | 0.99× | 232361 | 232361 | 16 | 16 |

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
| small | full | native | 1 | 0.050 | 0.087 | 0.070 | 1.40× |
| odd | full | native | 1 | 1.264 | 1.395 | 1.015 | 0.80× |
| dense | full | native | 1 | 7.288 | 5.612 | 4.487 | 0.62× |
| large | full | native | 1 | 48.517 | 31.447 | 21.291 | 0.44× |
| clustered | full | native | 1 | 6.458 | 5.415 | 4.396 | 0.68× |
| blocks | full | native | 1 | 1.297 | 19.811 | 16.299 | 12.57× |
| diagonal | full | native | 1 | 0.529 | 18.581 | 15.596 | 29.47× |
| tridiagonal | full | native | 1 | 32.043 | 37.598 | 17.205 | 0.54× |
| uneven | full | native | 1 | 2.778 | 9.207 | 7.993 | 2.88× |
| bridge | full | native | 1 | 10.887 | 17.216 | 8.691 | 0.80× |
| small | full | native | 12 | 0.051 | 0.085 | 0.068 | 1.33× |
| odd | full | native | 12 | 0.908 | 1.386 | 0.997 | 1.10× |
| dense | full | native | 12 | 4.307 | 5.526 | 4.420 | 1.03× |
| large | full | native | 12 | 23.300 | 30.142 | 20.842 | 0.89× |
| clustered | full | native | 12 | 3.797 | 5.489 | 4.333 | 1.14× |
| blocks | full | native | 12 | 0.970 | 19.044 | 15.898 | 16.39× |
| diagonal | full | native | 12 | 0.511 | 17.556 | 15.053 | 29.48× |
| tridiagonal | full | native | 12 | 13.259 | 36.245 | 16.641 | 1.26× |
| uneven | full | native | 12 | 1.362 | 8.950 | 7.863 | 5.77× |
| bridge | full | native | 12 | 6.879 | 16.795 | 8.515 | 1.24× |
| small | full | purego | 1 | 0.051 | 0.089 | 0.070 | 1.39× |
| odd | full | purego | 1 | 2.019 | 1.395 | 1.019 | 0.50× |
| dense | full | purego | 1 | 13.198 | 5.573 | 4.512 | 0.34× |
| large | full | purego | 1 | 94.516 | 32.690 | 22.053 | 0.23× |
| clustered | full | purego | 1 | 12.382 | 5.623 | 4.532 | 0.37× |
| blocks | full | purego | 1 | 1.418 | 19.815 | 17.076 | 12.04× |
| diagonal | full | purego | 1 | 0.696 | 18.795 | 15.350 | 22.06× |
| tridiagonal | full | purego | 1 | 62.362 | 38.075 | 17.091 | 0.27× |
| uneven | full | purego | 1 | 4.246 | 9.025 | 8.537 | 2.01× |
| bridge | full | purego | 1 | 22.106 | 19.715 | 9.750 | 0.44× |
| small | full | purego | 12 | 0.056 | 0.092 | 0.076 | 1.36× |
| odd | full | purego | 12 | 1.362 | 1.619 | 1.164 | 0.86× |
| dense | full | purego | 12 | 6.168 | 6.433 | 5.231 | 0.85× |
| large | full | purego | 12 | 34.437 | 36.836 | 25.621 | 0.74× |
| clustered | full | purego | 12 | 5.799 | 6.420 | 5.026 | 0.87× |
| blocks | full | purego | 12 | 1.215 | 22.931 | 19.038 | 15.67× |
| diagonal | full | purego | 12 | 0.798 | 21.595 | 16.481 | 20.66× |
| tridiagonal | full | purego | 12 | 17.874 | 42.816 | 18.432 | 1.03× |
| uneven | full | purego | 12 | 2.140 | 9.586 | 8.916 | 4.17× |
| bridge | full | purego | 12 | 10.342 | 18.472 | 9.179 | 0.89× |

## Longer control runs

Several short samples slowed, including the small blocks and
diagonal controls that bypass the new loops. These runs reverse
build order with five 400 ms samples per build. Times are median
milliseconds. Both [native](esrepeat.txt) and
[portable](esrepeatpurego.txt) logs are included.

| Case | Build | Workers | Prior | New | Ratio |
|---|---|---:|---:|---:|---:|
| dense | native | 1 | 7.349 | 7.319 | 1.00× |
| large | native | 1 | 48.709 | 49.150 | 0.99× |
| blocks | native | 1 | 1.291 | 1.301 | 0.99× |
| tridiagonal | native | 1 | 35.842 | 32.015 | 1.12× |
| bridge | native | 1 | 11.845 | 10.883 | 1.09× |
| small | purego | 12 | 0.051 | 0.051 | 1.00× |
| blocks | purego | 12 | 1.018 | 0.966 | 1.05× |
| diagonal | purego | 12 | 0.535 | 0.511 | 1.05× |
| tridiagonal | purego | 12 | 23.175 | 16.406 | 1.41× |

On the 512×512 dense full solve NumPy still leads both builds.
The native twelve-worker tridiagonal solve beat dense NumPy in
this run, but SciPy supplied with the diagonals directly remains
faster. Across both builds the ten exports matched the respective
prior results numerically, allowing signs of zeros to differ.
Maximum relative residual was below 5.7e-15 and maximum
orthogonality error below 1.3e-13.

## Verification

The [strip test](../../../../../internal/linalg/eigen_sweep_test.go)
compares several batches with direct scalar rotation, including an
empty strip, partial strip and growing nonzero region. The external
driver checks eigenvalues against SciPy for both operations and
NumPy for the complete spectrum. Logs include relative residuals
and orthogonality errors for all ten matrices.

| Build | Workers | Go samples | External |
|---|---:|---|---|
| Native | 1 | [log](es-p1.txt) | [CSV](es-ext1.csv) |
| Native | 12 | [log](es-p12.txt) | [CSV](es-ext12.csv) |
| Pure Go | 1 | [log](espurego-p1.txt) | [CSV](espurego-ext1.csv) |
| Pure Go | 12 | [log](espurego-p12.txt) | [CSV](espurego-ext12.csv) |

## Reproduction

Run at the repository root with the Python packages above and
threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" bd9f45cdd
for tag in '' purego;do
 (cd "$tmp/prior" && go test -tags="$tag" -c ./linalg -o "$tmp/esbase$tag.test")
done
git worktree remove "$tmp/prior"
for tag in '' purego;do
 go test -tags="$tag" -c ./linalg -o $tmp/esnew$tag.test
 for p in 1 12;do
  for phase in base new new base base new;do
   echo $phase
   GOMAXPROCS=$p $tmp/es$phase$tag.test -test.run '^$' -test.bench '^BenchmarkEigenWorkload$' -test.benchmem -test.benchtime 120ms
  done >$tmp/es$tag-p$p.txt
 done
done
for tag in '' purego;do
 for p in 1 12;do
  python3 testdata/bench_eigen.py $tmp/esnew$tag.test --workers $p --rounds 3 >$tmp/es$tag-ext$p.csv
 done
done
mkdir -p $tmp/esold $tmp/esout
for tag in '' purego;do
 GOAI_EIGEN_DIR=$tmp/esold $tmp/esbase$tag.test -test.run '^TestExportEigen$'
 GOAI_EIGEN_DIR=$tmp/esout $tmp/esnew$tag.test -test.run '^TestExportEigen$'
 python3 - $tmp/esold $tmp/esout <<'PY'
from pathlib import Path
import numpy as np,sys
old,new=map(Path,sys.argv[1:])
files=list(old.glob('*.bin'))
assert len(files)==50
for f in files:
 a,b=[np.fromfile(p,'<f8') for p in (f,new/f.name)]
 if not np.array_equal(a,b):
  print(f.name,np.max(abs(a-b)))
 np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12)
PY
done
for phase in new base base new new base base new new base;do
 echo $phase
 GOMAXPROCS=1 $tmp/es$phase.test -test.run '^$' -test.bench '^BenchmarkEigenWorkload$/(dense|large|blocks|tridiagonal|bridge)$/full$' -test.benchmem -test.benchtime 400ms
done >$tmp/esrepeat.txt
for phase in new base base new new base base new new base;do
 echo $phase
 GOMAXPROCS=12 $tmp/es${phase}purego.test -test.run '^$' -test.bench '^BenchmarkEigenWorkload$/(small|blocks|diagonal)$/full$' -test.benchmem -test.benchtime 400ms
done >$tmp/esrepeatpurego.txt
```
