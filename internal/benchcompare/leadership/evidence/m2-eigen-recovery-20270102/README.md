# Recovering full symmetric eigenvectors

Apple M2 Pro, Go 1.27.5 darwin/arm64, SciPy 1.18.0 and NumPy 2.5.1.
The [workloads](../../../../../linalg/eigen_workload_test.go) cover
the public Eigh API (full) and the internal SymEigTop solver used by
PCA (top). The smaller top solves serve as controls.

## Method

After Householder reduction, full solves of at least 128 rows can
run implicit QL on the diagonal and subdiagonal alone. The solver
recovers each tridiagonal eigenvector independently. It eliminates
from both ends of the shifted matrix, chooses the joining row with
the smallest absolute pivot and solves outward. When the residual
is too large, it tries one Rayleigh quotient correction. The reported
eigenvalue remains the original QL value.

For each normalized vector the tridiagonal residual must be below
2e-14 times the maximum absolute tridiagonal entry. For eigenvalue
gaps exceeding 0.04 times that scale, the sum of residual norms
divided by the gap bounds the absolute overlap at 1e-12 in exact
arithmetic. The solver checks nearer vectors explicitly and removes
small overlaps, then rechecks any corrected vectors. Finally it
applies the saved reflectors to the recovered basis.

Split tridiagonals, extreme scales, tight clusters, excessive near
pairs or failed numerical checks use the original QL rotation path.
A late fallback can cost an extra eigenvalue pass. Eigenvector signs
and last bits can differ. The solver still needs quadratic storage
and the dense reduction and projection remain cubic.

## Paired Go measurements

Ratios divide prior (e260aed80) by new. Times are median milliseconds
over three interleaved 120 ms samples per build. Allocation bytes and
counts per call are medians after warm-up and exclude retained pools.
Worker limits set GOMAXPROCS.

| Case | Solve | Build | Workers | Prior ms | New ms | Ratio | Prior B | New B | Prior allocs | New allocs |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small | full | native | 1 | 0.050 | 0.051 | 0.99× | 19392 | 19264 | 14 | 13 |
| small | top | native | 1 | 0.049 | 0.049 | 1.00× | 18688 | 18560 | 9 | 8 |
| odd | full | native | 1 | 1.269 | 1.072 | 1.18× | 586336 | 313585 | 20 | 22 |
| odd | top | native | 1 | 0.645 | 0.645 | 1.00× | 29620 | 29610 | 12 | 12 |
| dense | full | native | 1 | 7.337 | 5.586 | 1.31× | 1633424 | 1111158 | 21 | 22 |
| dense | top | native | 1 | 3.175 | 3.162 | 1.00× | 111925 | 111925 | 12 | 12 |
| large | full | native | 1 | 49.760 | 33.911 | 1.47× | 5355632 | 4319232 | 23 | 22 |
| large | top | native | 1 | 19.046 | 18.689 | 1.02× | 6785073 | 6785073 | 14 | 14 |
| clustered | full | native | 1 | 6.623 | 6.519 | 1.02× | 1633376 | 1635440 | 20 | 21 |
| clustered | top | native | 1 | 2.785 | 2.745 | 1.01× | 97062 | 97062 | 12 | 12 |
| blocks | full | native | 1 | 1.334 | 1.321 | 1.01× | 4394048 | 4392000 | 62 | 46 |
| blocks | top | native | 1 | 0.855 | 0.863 | 0.99× | 276672 | 274624 | 56 | 40 |
| diagonal | full | native | 1 | 0.534 | 0.547 | 0.98× | 4247360 | 4247360 | 13 | 13 |
| diagonal | top | native | 1 | 0.082 | 0.084 | 0.97× | 96896 | 96896 | 7 | 7 |
| tridiagonal | full | native | 1 | 32.221 | 13.960 | 2.31× | 5355632 | 4319232 | 23 | 22 |
| tridiagonal | top | native | 1 | 8.512 | 8.579 | 0.99× | 6559094 | 6559094 | 14 | 14 |
| uneven | full | native | 1 | 2.799 | 2.794 | 1.00× | 3514032 | 3240800 | 57 | 55 |
| uneven | top | native | 1 | 1.593 | 1.642 | 0.97× | 215836 | 215788 | 46 | 42 |
| bridge | full | native | 1 | 10.964 | 10.993 | 1.00× | 3265248 | 3268464 | 20 | 21 |
| bridge | top | native | 1 | 6.636 | 6.651 | 1.00× | 186656 | 191475 | 12 | 12 |
| small | full | native | 12 | 0.050 | 0.051 | 0.98× | 19392 | 19264 | 14 | 13 |
| small | top | native | 12 | 0.049 | 0.050 | 0.99× | 18688 | 18560 | 9 | 8 |
| odd | full | native | 12 | 0.926 | 0.870 | 1.06× | 733956 | 486514 | 31 | 54 |
| odd | top | native | 12 | 0.608 | 0.627 | 0.97× | 39270 | 39311 | 15 | 15 |
| dense | full | native | 12 | 4.257 | 3.944 | 1.08× | 1994306 | 1517104 | 36 | 57 |
| dense | top | native | 12 | 2.840 | 2.923 | 0.97× | 131760 | 132656 | 16 | 16 |
| large | full | native | 12 | 23.194 | 21.897 | 1.06× | 6076624 | 5130309 | 40 | 57 |
| large | top | native | 12 | 15.621 | 16.048 | 0.97× | 6863355 | 6863357 | 22 | 22 |
| clustered | full | native | 12 | 3.820 | 3.818 | 1.00× | 1993914 | 1995979 | 34 | 35 |
| clustered | top | native | 12 | 2.644 | 2.588 | 1.02× | 111275 | 111275 | 15 | 15 |
| blocks | full | native | 12 | 1.018 | 1.080 | 0.94× | 4460410 | 4458400 | 70 | 54 |
| blocks | top | native | 12 | 0.357 | 0.354 | 1.01× | 343001 | 340953 | 64 | 48 |
| diagonal | full | native | 12 | 0.556 | 0.529 | 1.05× | 4247362 | 4247362 | 13 | 13 |
| diagonal | top | native | 12 | 0.085 | 0.084 | 1.02× | 96896 | 96896 | 7 | 7 |
| tridiagonal | full | native | 12 | 12.456 | 11.345 | 1.10× | 6076646 | 5130290 | 40 | 57 |
| tridiagonal | top | native | 12 | 7.090 | 6.826 | 1.04× | 6579794 | 6574234 | 18 | 18 |
| uneven | full | native | 12 | 1.404 | 1.344 | 1.04× | 3780402 | 3532522 | 80 | 100 |
| uneven | top | native | 12 | 0.773 | 0.769 | 1.00× | 454528 | 472482 | 59 | 56 |
| bridge | full | native | 12 | 7.504 | 6.957 | 1.08× | 3896117 | 3899301 | 34 | 35 |
| bridge | top | native | 12 | 5.803 | 6.021 | 0.96× | 215469 | 212095 | 16 | 16 |
| small | full | purego | 1 | 0.055 | 0.055 | 1.02× | 19392 | 19264 | 14 | 13 |
| small | top | purego | 1 | 0.055 | 0.053 | 1.04× | 18688 | 18560 | 9 | 8 |
| odd | full | purego | 1 | 2.225 | 1.636 | 1.36× | 572768 | 300017 | 20 | 22 |
| odd | top | purego | 1 | 0.792 | 0.793 | 1.00× | 30189 | 30157 | 12 | 12 |
| dense | full | purego | 1 | 14.636 | 9.760 | 1.50× | 1608848 | 1086584 | 21 | 22 |
| dense | top | purego | 1 | 4.127 | 4.049 | 1.02× | 127815 | 125946 | 12 | 12 |
| large | full | purego | 1 | 103.047 | 65.887 | 1.56× | 5306480 | 4270080 | 23 | 22 |
| large | top | purego | 1 | 26.180 | 25.559 | 1.02× | 6904924 | 6904924 | 15 | 15 |
| clustered | full | purego | 1 | 12.749 | 12.780 | 1.00× | 1608800 | 1610864 | 20 | 21 |
| clustered | top | purego | 1 | 3.617 | 3.630 | 1.00× | 111132 | 109717 | 12 | 12 |
| blocks | full | purego | 1 | 1.511 | 1.450 | 1.04× | 4394048 | 4392000 | 62 | 46 |
| blocks | top | purego | 1 | 0.970 | 0.923 | 1.05× | 276672 | 274624 | 56 | 40 |
| diagonal | full | purego | 1 | 0.609 | 0.603 | 1.01× | 4247360 | 4247360 | 13 | 13 |
| diagonal | top | purego | 1 | 0.089 | 0.090 | 0.99× | 96896 | 96896 | 7 | 7 |
| tridiagonal | full | purego | 1 | 61.191 | 15.228 | 4.02× | 5306480 | 4270080 | 23 | 22 |
| tridiagonal | top | purego | 1 | 9.783 | 9.761 | 1.00× | 6569077 | 6569077 | 14 | 14 |
| uneven | full | purego | 1 | 4.271 | 3.826 | 1.12× | 3490352 | 3217120 | 57 | 55 |
| uneven | top | purego | 1 | 1.893 | 1.885 | 1.00× | 218000 | 217655 | 46 | 42 |
| bridge | full | purego | 1 | 21.917 | 22.884 | 0.96× | 3221472 | 3224688 | 20 | 21 |
| bridge | top | purego | 1 | 8.448 | 8.450 | 1.00× | 216772 | 225204 | 12 | 12 |
| small | full | purego | 12 | 0.056 | 0.055 | 1.02× | 19394 | 19268 | 14 | 13 |
| small | top | purego | 12 | 0.053 | 0.053 | 0.99× | 18688 | 18560 | 9 | 8 |
| odd | full | purego | 12 | 1.242 | 1.009 | 1.23× | 626488 | 379070 | 34 | 57 |
| odd | top | purego | 12 | 0.726 | 0.727 | 1.00× | 39729 | 39757 | 15 | 15 |
| dense | full | purego | 12 | 6.346 | 5.594 | 1.13× | 1699486 | 1221828 | 37 | 57 |
| dense | top | purego | 12 | 3.450 | 3.472 | 0.99× | 141373 | 147206 | 16 | 16 |
| large | full | purego | 12 | 34.919 | 30.474 | 1.15× | 5486884 | 4540448 | 40 | 57 |
| large | top | purego | 12 | 20.667 | 20.917 | 0.99× | 6950813 | 6950832 | 22 | 22 |
| clustered | full | purego | 12 | 5.331 | 5.160 | 1.03× | 1699002 | 1701073 | 34 | 35 |
| clustered | top | purego | 12 | 3.271 | 3.273 | 1.00× | 121191 | 120081 | 15 | 15 |
| blocks | full | purego | 12 | 1.190 | 1.071 | 1.11× | 4460432 | 4458393 | 70 | 54 |
| blocks | top | purego | 12 | 0.407 | 0.390 | 1.04× | 343001 | 340948 | 64 | 48 |
| diagonal | full | purego | 12 | 0.638 | 0.617 | 1.03× | 4247365 | 4247362 | 13 | 13 |
| diagonal | top | purego | 12 | 0.091 | 0.096 | 0.94× | 96896 | 96896 | 7 | 7 |
| tridiagonal | full | purego | 12 | 17.583 | 11.973 | 1.47× | 5486832 | 4540448 | 40 | 57 |
| tridiagonal | top | purego | 12 | 7.393 | 7.465 | 0.99× | 6579794 | 6585891 | 18 | 18 |
| uneven | full | purego | 12 | 1.919 | 1.654 | 1.16× | 3619507 | 3371717 | 90 | 111 |
| uneven | top | purego | 12 | 0.856 | 0.881 | 0.97× | 416097 | 367281 | 60 | 56 |
| bridge | full | purego | 12 | 10.523 | 11.169 | 0.94× | 3370792 | 3374001 | 34 | 35 |
| bridge | top | purego | 12 | 7.206 | 7.346 | 0.98× | 237696 | 237696 | 16 | 16 |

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
| small | full | native | 1 | 0.055 | 0.091 | 0.075 | 1.35× |
| odd | full | native | 1 | 1.235 | 1.444 | 1.119 | 0.91× |
| dense | full | native | 1 | 5.984 | 5.806 | 5.226 | 0.87× |
| large | full | native | 1 | 45.470 | 34.279 | 24.006 | 0.53× |
| clustered | full | native | 1 | 7.088 | 5.893 | 4.957 | 0.70× |
| blocks | full | native | 1 | 1.479 | 21.815 | 17.154 | 11.60× |
| diagonal | full | native | 1 | 0.682 | 20.828 | 17.762 | 26.06× |
| tridiagonal | full | native | 1 | 14.711 | 40.674 | 19.306 | 1.31× |
| uneven | full | native | 1 | 2.879 | 9.968 | 7.888 | 2.74× |
| bridge | full | native | 1 | 11.778 | 17.587 | 8.992 | 0.76× |
| small | full | native | 12 | 0.053 | 0.090 | 0.074 | 1.40× |
| odd | full | native | 12 | 0.883 | 1.464 | 1.082 | 1.23× |
| dense | full | native | 12 | 4.155 | 6.121 | 4.666 | 1.12× |
| large | full | native | 12 | 22.481 | 33.408 | 23.751 | 1.06× |
| clustered | full | native | 12 | 3.828 | 5.674 | 4.460 | 1.17× |
| blocks | full | native | 12 | 1.052 | 21.122 | 19.309 | 18.35× |
| diagonal | full | native | 12 | 0.598 | 19.766 | 16.199 | 27.08× |
| tridiagonal | full | native | 12 | 11.511 | 39.337 | 17.608 | 1.53× |
| uneven | full | native | 12 | 1.476 | 9.550 | 8.609 | 5.83× |
| bridge | full | native | 12 | 7.621 | 18.301 | 9.246 | 1.21× |
| small | full | purego | 1 | 0.056 | 0.089 | 0.079 | 1.43× |
| odd | full | purego | 1 | 1.671 | 1.412 | 1.053 | 0.63× |
| dense | full | purego | 1 | 9.764 | 5.735 | 4.680 | 0.48× |
| large | full | purego | 1 | 67.427 | 33.909 | 24.343 | 0.36× |
| clustered | full | purego | 1 | 12.357 | 5.630 | 4.677 | 0.38× |
| blocks | full | purego | 1 | 1.398 | 21.406 | 16.757 | 11.99× |
| diagonal | full | purego | 1 | 0.544 | 20.088 | 16.434 | 30.21× |
| tridiagonal | full | purego | 1 | 15.172 | 39.047 | 17.812 | 1.17× |
| uneven | full | purego | 1 | 3.777 | 9.353 | 8.185 | 2.17× |
| bridge | full | purego | 1 | 22.089 | 18.197 | 9.039 | 0.41× |
| small | full | purego | 12 | 0.053 | 0.097 | 0.076 | 1.43× |
| odd | full | purego | 12 | 1.010 | 1.483 | 1.168 | 1.16× |
| dense | full | purego | 12 | 5.051 | 6.374 | 4.986 | 0.99× |
| large | full | purego | 12 | 34.630 | 33.529 | 23.541 | 0.68× |
| clustered | full | purego | 12 | 5.739 | 5.790 | 4.508 | 0.79× |
| blocks | full | purego | 12 | 1.041 | 21.750 | 17.546 | 16.86× |
| diagonal | full | purego | 12 | 0.610 | 19.248 | 15.452 | 25.34× |
| tridiagonal | full | purego | 12 | 11.235 | 39.278 | 19.016 | 1.69× |
| uneven | full | purego | 12 | 1.589 | 9.976 | 8.247 | 5.19× |
| bridge | full | purego | 12 | 9.810 | 17.411 | 9.347 | 0.95× |

The native 512×512 dense full solve is still slower than NumPy
with one worker. With twelve workers the external run measured
22.48 ms for GoAI and 23.75 ms for NumPy. The specialized SciPy
tridiagonal solver remains faster than GoAI on that input. Some
controls slowed, including the twelve-worker portable bridge case
at 0.94×. The new path uses additional per-worker allocations but
removes the rotation log on successful full solves.

Maximum relative residual across these runs was below 7.6e-15
and maximum orthogonality error was below 9.7e-13.

## Verification

The [recovery tests](../../../../../internal/linalg/eigen_recover_test.go)
check residuals and orthogonality for odd-sized dense and tridiagonal
inputs. They check that the original reduction survives a rejected
solve and exercise nonfinite candidates and duplicate vectors.
The external driver checks eigenvalues against SciPy for both
operations and NumPy for the complete spectrum. Logs include
relative residuals and orthogonality errors for all ten matrices.

| Build | Workers | Go samples | External |
|---|---:|---|---|
| Native | 1 | [log](et-p1.txt) | [CSV](et-ext1.csv) |
| Native | 12 | [log](et-p12.txt) | [CSV](et-ext12.csv) |
| Pure Go | 1 | [log](etpurego-p1.txt) | [CSV](etpurego-ext1.csv) |
| Pure Go | 12 | [log](etpurego-p12.txt) | [CSV](etpurego-ext12.csv) |

## Reproduction

Run at the repository root with the Python packages above and
threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" e260aed80
for tag in '' purego;do
 (cd "$tmp/prior" && go test -tags="$tag" -c ./linalg -o "$tmp/etbase$tag.test")
done
git worktree remove "$tmp/prior"
for tag in '' purego;do
 go test -tags="$tag" -c ./linalg -o $tmp/etnew$tag.test
 for p in 1 12;do
  for phase in base new new base base new;do
   echo $phase
   GOMAXPROCS=$p $tmp/et$phase$tag.test -test.run '^$' -test.bench '^BenchmarkEigenWorkload$' -test.benchmem -test.benchtime 120ms
  done >$tmp/et$tag-p$p.txt
 done
done
for tag in '' purego;do
 for p in 1 12;do
  python3 testdata/bench_eigen.py $tmp/etnew$tag.test --workers $p --rounds 3 >$tmp/et$tag-ext$p.csv
 done
done
```
