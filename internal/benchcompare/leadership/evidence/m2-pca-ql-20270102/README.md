# Sparse PCA storage and QL rotation norms

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
NumPy 2.5.1 and SciPy 1.18.0. The [fixtures](../../../../../classic/pca_sparse_workload_test.go)
cover 64 to 4096 columns, including inactive features, a common
offset and a fully populated control.

## Method

The sparse feature and sample Gram builders store only the lower
triangle. Scaling no longer writes a transposed copy. Eigensolver
workspace remains quadratic. On the 384-column scattered case, a
one-worker purego CPU profile attributed 48% of sampled time to
the QL iteration including its calls to math.Hypot.

Each Givens rotation now computes a direct square root when the
sum of squares is finite and at least 2⁻⁹⁶⁰. The scaled norm still
handles large, tiny and exceptional inputs. This changes rounding
and can change signs or the basis inside a repeated eigenspace.
Checks therefore cover residuals and orthogonality as well as PCA
variance and component alignment.

## Paired Go measurements

Complete FitCSR calls include validation. Times are median milliseconds
over three interleaved 180 ms samples per build. The ratio divides
prior (6838607de) by new. Bytes per fit are medians from the same
samples and exclude retained scratch. Worker counts set GOMAXPROCS.

| Case | Build | Workers | Prior ms | New ms | Ratio | Prior B/op | New B/op |
|---|---|---:|---:|---:|---:|---:|---:|
| narrow | native | 1 | 0.507 | 0.480 | 1.05× | 48696 | 34343 |
| tall | native | 1 | 2.014 | 1.817 | 1.11× | 358565 | 219295 |
| scattered | native | 1 | 8.434 | 7.645 | 1.10× | 1482660 | 879173 |
| inactive | native | 1 | 0.776 | 0.683 | 1.14× | 228017 | 170447 |
| wide | native | 1 | 0.766 | 0.683 | 1.12× | 527019 | 469470 |
| offset | native | 1 | 0.855 | 0.765 | 1.12× | 171883 | 114314 |
| control | native | 1 | 1.811 | 1.703 | 1.06× | 221954 | 220871 |
| narrow | native | 12 | 0.506 | 0.482 | 1.05× | 51209 | 34392 |
| tall | native | 12 | 1.919 | 1.712 | 1.12× | 571777 | 360464 |
| scattered | native | 12 | 7.897 | 7.147 | 1.10× | 2581716 | 1740636 |
| inactive | native | 12 | 0.779 | 0.687 | 1.13× | 264606 | 197981 |
| wide | native | 12 | 0.783 | 0.694 | 1.13× | 641827 | 574123 |
| offset | native | 12 | 0.857 | 0.770 | 1.11× | 213599 | 137419 |
| control | native | 12 | 1.316 | 1.219 | 1.08× | 677777 | 676422 |
| narrow | purego | 1 | 0.520 | 0.498 | 1.04× | 48703 | 34351 |
| tall | purego | 1 | 2.288 | 2.090 | 1.09× | 359452 | 219295 |
| scattered | purego | 1 | 10.331 | 9.561 | 1.08× | 1521988 | 929107 |
| inactive | purego | 1 | 0.857 | 0.766 | 1.12× | 228222 | 170650 |
| wide | purego | 1 | 0.846 | 0.763 | 1.11× | 527211 | 469673 |
| offset | purego | 1 | 0.934 | 0.845 | 1.11× | 172082 | 114519 |
| control | purego | 1 | 1.642 | 1.544 | 1.06× | 2330919 | 2329345 |
| narrow | purego | 12 | 0.524 | 0.495 | 1.06× | 49703 | 34378 |
| tall | purego | 12 | 2.139 | 1.934 | 1.11× | 573978 | 326243 |
| scattered | purego | 12 | 9.616 | 8.824 | 1.09× | 3109059 | 1372836 |
| inactive | purego | 12 | 0.847 | 0.753 | 1.13× | 265505 | 202556 |
| wide | purego | 12 | 0.853 | 0.759 | 1.12× | 649996 | 548526 |
| offset | purego | 12 | 0.923 | 0.833 | 1.11× | 209913 | 139022 |
| control | purego | 12 | 1.627 | 1.532 | 1.06× | 2956441 | 3010743 |

## External controls

The [driver](../../../pca_sparse_compare.py) measures GoAI again over
three 120 ms samples. Times are median milliseconds. Each Python
solver runs three timed fits after warm-up with the same worker limit
on native thread pools. All start with CSR input. Scikit-learn uses
ARPACK. SciPy builds a centered Gram matrix and calls eigh for a
subset of eigenvectors. The ratio divides the faster external time
by GoAI time. A ratio below one means the external solver won.

| Case | Build | Workers | GoAI | sklearn | SciPy | Ratio |
|---|---|---:|---:|---:|---:|---:|
| control | native | 1 | 1.703 | 46.170 | 1.704 | 1.00× |
| inactive | native | 1 | 0.683 | 6.301 | 31.020 | 9.23× |
| narrow | native | 1 | 0.501 | 14.083 | 1.234 | 2.46× |
| offset | native | 1 | 0.764 | 7.588 | 1.647 | 2.16× |
| scattered | native | 1 | 7.750 | 13.635 | 9.566 | 1.23× |
| tall | native | 1 | 1.897 | 17.418 | 3.694 | 1.95× |
| wide | native | 1 | 0.686 | 3.384 | 1.101 | 1.61× |
| control | native | 12 | 1.195 | 45.986 | 1.721 | 1.44× |
| inactive | native | 12 | 0.685 | 6.305 | 31.032 | 9.21× |
| narrow | native | 12 | 0.480 | 14.759 | 1.316 | 2.74× |
| offset | native | 12 | 0.768 | 7.562 | 1.648 | 2.15× |
| scattered | native | 12 | 7.125 | 14.274 | 9.926 | 1.39× |
| tall | native | 12 | 1.708 | 18.065 | 3.820 | 2.24× |
| wide | native | 12 | 0.694 | 3.411 | 1.150 | 1.66× |
| control | purego | 1 | 1.543 | 46.069 | 1.719 | 1.11× |
| inactive | purego | 1 | 0.763 | 6.288 | 31.046 | 8.24× |
| narrow | purego | 1 | 0.494 | 14.098 | 1.239 | 2.51× |
| offset | purego | 1 | 0.848 | 7.616 | 1.638 | 1.93× |
| scattered | purego | 1 | 9.539 | 13.639 | 9.571 | 1.00× |
| tall | purego | 1 | 2.086 | 17.037 | 3.678 | 1.76× |
| wide | purego | 1 | 0.761 | 3.380 | 1.101 | 1.45× |
| control | purego | 12 | 1.530 | 46.051 | 1.711 | 1.12× |
| inactive | purego | 12 | 0.751 | 6.315 | 31.255 | 8.41× |
| narrow | purego | 12 | 0.494 | 14.137 | 1.244 | 2.52× |
| offset | purego | 12 | 0.833 | 7.582 | 1.655 | 1.99× |
| scattered | purego | 12 | 8.821 | 13.662 | 9.557 | 1.08× |
| tall | purego | 12 | 1.932 | 17.143 | 3.636 | 1.88× |
| wide | purego | 12 | 0.757 | 3.244 | 1.106 | 1.46× |

## Verification

The PCA driver checks means and orthogonality, relative variance
error below 1e-8 and absolute component cosines above 1 minus 1e-8.
It compares against both Python solvers and both dense GoAI versions.
The [scaled triangle test](../../../../../internal/linalg/eigen_top_test.go)
checks the analytic spectrum, normalized residuals and vector lengths
for full and partial solves with scales from 2⁻⁶⁰⁰ to 2⁶⁰⁰.

| Build | Workers | Go samples | External fits and errors |
|---|---:|---|---|
| Native | 1 | [log](pq-p1.txt) | [CSV](pq-ext1.csv) |
| Native | 12 | [log](pq-p12.txt) | [CSV](pq-ext12.csv) |
| Pure Go | 1 | [log](pqpurego-p1.txt) | [CSV](pqpurego-ext1.csv) |
| Pure Go | 12 | [log](pqpurego-p12.txt) | [CSV](pqpurego-ext12.csv) |

The [eigenvalue comparison](../../../../../testdata/bench_eigen.py)
also checks eight matrices including clustered, block and tridiagonal
inputs against SciPy and full solves against NumPy. Both
[native](pqeig.csv) and [purego](pqeigpurego.csv) results include
one-worker timings, relative residuals and orthogonality errors.
These are independent solver checks. The direct tridiagonal SciPy
control receives the diagonals separately.

## Reproduction

Run at the repository root with the packages above and threadpoolctl.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" 6838607de
for tag in '' purego;do
 (cd "$tmp/prior" && go test -tags="$tag" -c ./classic -o "$tmp/pqbase$tag.test")
done
git worktree remove "$tmp/prior"
for tag in '' purego;do
 go test -tags="$tag" -c ./classic -o $tmp/pqnew$tag.test
 for p in 1 12;do
  for phase in base new new base base new;do
   echo $phase
   GOMAXPROCS=$p $tmp/pq$phase$tag.test -test.run '^$' -test.bench '^BenchmarkCSRPCA$' -test.benchmem -test.benchtime 180ms
  done >$tmp/pq$tag-p$p.txt
 done
done
for tag in '' purego;do
 for p in 1 12;do
  python3 internal/benchcompare/pca_sparse_compare.py $tmp/pqbase$tag.test $tmp/pqnew$tag.test --workers $p --rounds 3 >$tmp/pq$tag-ext$p.csv
 done
done
for tag in '' purego;do
 go test -tags="$tag" -c ./linalg -o $tmp/pqeig$tag.test
 python3 testdata/bench_eigen.py $tmp/pqeig$tag.test --workers 1 --rounds 3 >$tmp/pqeig$tag.csv
done
```
