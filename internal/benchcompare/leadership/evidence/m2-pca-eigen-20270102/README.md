# Top eigenvectors for sparse PCA

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
NumPy 2.5.1 and SciPy 1.18.0. The [fixtures](../../../../../classic/pca_sparse_workload_test.go)
cover 64 to 4096 columns, including inactive features, a common
offset and a fully populated control.

## Method

The portable solver shares rotation loads across four eigenvectors
and applies dense Householder reflectors to the same four columns.
A rank-two update streams four rows of the lower triangle together.
Each dot product still visits its inputs in order. The ARM64 build
already has assembly for these operations.

Both builds copy only the lower triangle for partial solves and
reuse private matrix and rotation storage through sync.Pool. The
rotation budget is reset for each solve, including disconnected
blocks. Each pool entry can retain up to 2 MiB of matrix and 4 MiB
of rotations. Returned vectors own separate storage. Allocation
traffic describes repeated fits and excludes retained pool memory.
Cold fits still allocate scratch. Garbage collection can evict it.

## Paired Go measurements

Complete FitCSR calls include validation. Times are median milliseconds
over three interleaved 180 ms samples per build. The ratio divides
prior (c72cc3942) by new. Bytes per fit are medians from the same
samples. Worker counts set GOMAXPROCS.

| Case | Build | Workers | Prior ms | New ms | Ratio | Prior B/op | New B/op |
|---|---|---:|---:|---:|---:|---:|---:|
| narrow | native | 1 | 0.528 | 0.519 | 1.02× | 179456 | 48702 |
| tall | native | 1 | 2.082 | 2.022 | 1.03× | 1526400 | 358565 |
| scattered | native | 1 | 8.645 | 8.475 | 1.02× | 6004608 | 1482660 |
| inactive | native | 1 | 0.804 | 0.777 | 1.03× | 750400 | 228024 |
| wide | native | 1 | 0.796 | 0.769 | 1.04× | 1049408 | 527020 |
| offset | native | 1 | 0.885 | 0.858 | 1.03× | 694080 | 171883 |
| control | native | 1 | 1.863 | 1.802 | 1.03× | 740992 | 221954 |
| narrow | native | 12 | 0.518 | 0.514 | 1.01× | 179469 | 51250 |
| tall | native | 12 | 1.967 | 1.921 | 1.02× | 1538763 | 571833 |
| scattered | native | 12 | 8.003 | 7.918 | 1.01× | 6029205 | 3307799 |
| inactive | native | 12 | 0.804 | 0.779 | 1.03× | 754517 | 272510 |
| wide | native | 12 | 0.794 | 0.775 | 1.02× | 1053526 | 622099 |
| offset | native | 12 | 0.885 | 0.856 | 1.03× | 698194 | 211517 |
| control | native | 12 | 1.335 | 1.313 | 1.02× | 1761368 | 700446 |
| narrow | purego | 1 | 0.623 | 0.532 | 1.17× | 177408 | 48707 |
| tall | purego | 1 | 4.140 | 2.292 | 1.81× | 1520256 | 359454 |
| scattered | purego | 1 | 19.557 | 10.421 | 1.88× | 5992320 | 1521988 |
| inactive | purego | 1 | 1.392 | 0.856 | 1.63× | 746304 | 228221 |
| wide | purego | 1 | 1.369 | 0.846 | 1.62× | 1045312 | 527211 |
| offset | purego | 1 | 1.460 | 0.933 | 1.57× | 689984 | 172072 |
| control | purego | 1 | 2.175 | 1.638 | 1.33× | 2856075 | 2330919 |
| narrow | purego | 12 | 0.626 | 0.530 | 1.18× | 177439 | 50036 |
| tall | purego | 12 | 2.709 | 2.141 | 1.27× | 1520548 | 548162 |
| scattered | purego | 12 | 13.297 | 9.702 | 1.37× | 5992368 | 2210012 |
| inactive | purego | 12 | 1.066 | 0.845 | 1.26× | 746330 | 265368 |
| wide | purego | 12 | 1.075 | 0.845 | 1.27× | 1045339 | 607793 |
| offset | purego | 12 | 1.146 | 0.924 | 1.24× | 690009 | 212652 |
| control | purego | 12 | 1.829 | 1.630 | 1.12× | 3402103 | 2996632 |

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
| control | native | 1 | 1.798 | 48.575 | 1.793 | 1.00× |
| inactive | native | 1 | 0.774 | 6.596 | 32.380 | 8.52× |
| narrow | native | 1 | 0.516 | 14.621 | 1.249 | 2.42× |
| offset | native | 1 | 0.853 | 8.050 | 1.713 | 2.01× |
| scattered | native | 1 | 8.420 | 14.452 | 9.586 | 1.14× |
| tall | native | 1 | 2.010 | 17.205 | 3.650 | 1.82× |
| wide | native | 1 | 0.764 | 3.331 | 1.105 | 1.45× |
| control | native | 12 | 1.296 | 47.463 | 1.715 | 1.32× |
| inactive | native | 12 | 0.776 | 6.354 | 31.842 | 8.18× |
| narrow | native | 12 | 0.511 | 14.323 | 1.240 | 2.43× |
| offset | native | 12 | 0.860 | 7.644 | 1.653 | 1.92× |
| scattered | native | 12 | 7.896 | 13.754 | 9.559 | 1.21× |
| tall | native | 12 | 1.910 | 17.152 | 3.687 | 1.93× |
| wide | native | 12 | 0.800 | 3.243 | 1.100 | 1.38× |
| control | purego | 1 | 1.651 | 46.452 | 1.711 | 1.04× |
| inactive | purego | 1 | 0.854 | 6.319 | 31.032 | 7.40× |
| narrow | purego | 1 | 0.533 | 14.312 | 1.241 | 2.33× |
| offset | purego | 1 | 0.935 | 7.608 | 1.635 | 1.75× |
| scattered | purego | 1 | 10.504 | 13.643 | 9.580 | 0.91× |
| tall | purego | 1 | 2.325 | 17.495 | 3.635 | 1.56× |
| wide | purego | 1 | 0.886 | 3.307 | 1.100 | 1.24× |
| control | purego | 12 | 1.625 | 47.412 | 1.715 | 1.06× |
| inactive | purego | 12 | 0.844 | 6.317 | 31.078 | 7.48× |
| narrow | purego | 12 | 0.529 | 14.430 | 1.234 | 2.33× |
| offset | purego | 12 | 0.922 | 7.881 | 1.645 | 1.78× |
| scattered | purego | 12 | 9.610 | 13.711 | 9.548 | 0.99× |
| tall | purego | 12 | 2.140 | 17.147 | 3.698 | 1.73× |
| wide | purego | 12 | 0.848 | 3.372 | 1.098 | 1.29× |

## Verification

Native and purego CSR exports each matched their prior build byte for
byte across all seven cases. The driver checks means, orthogonality,
relative variance error below 1e-8 and absolute component cosines
above 1 minus 1e-8. It compares with both Python solvers and both
dense GoAI versions. The [reuse test](../../../../../internal/linalg/eigen_top_test.go)
checks residuals and holds returned vectors across later solves.
[Rotation tests](../../../../../internal/linalg/eigen_sweep_test.go)
exercise incomplete panels and compare against scalar replay.

| Build | Workers | Go samples | External fits and errors |
|---|---:|---|---|
| Native | 1 | [log](pe-p1.txt) | [CSV](pe-ext1.csv) |
| Native | 12 | [log](pe-p12.txt) | [CSV](pe-ext12.csv) |
| Pure Go | 1 | [log](pepurego-p1.txt) | [CSV](pepurego-ext1.csv) |
| Pure Go | 12 | [log](pepurego-p12.txt) | [CSV](pepurego-ext12.csv) |

## Reproduction

Run at the repository root with the packages above and threadpoolctl.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" c72cc3942
for tag in '' purego;do
 (cd "$tmp/prior" && go test -tags="$tag" -c ./classic -o "$tmp/pebase$tag.test")
done
git worktree remove "$tmp/prior"
mkdir -p $tmp/peout
for tag in '' purego;do
 go test -tags="$tag" -c ./classic -o $tmp/penew$tag.test
 for phase in base new;do
  GOAI_SPARSE_PCA=$tmp/peout $tmp/pe$phase$tag.test -test.run '^TestExportCSRPCA$'
  shasum -a 256 $tmp/peout/*.bin >$tmp/pe$phase$tag.sha
 done
 diff $tmp/pebase$tag.sha $tmp/penew$tag.sha
 for p in 1 12;do
  for phase in base new new base base new;do
   echo $phase
   GOMAXPROCS=$p $tmp/pe$phase$tag.test -test.run '^$' -test.bench '^BenchmarkCSRPCA$' -test.benchmem -test.benchtime 180ms
  done >$tmp/pe$tag-p$p.txt
 done
done
for tag in '' purego;do
 for p in 1 12;do
  python3 internal/benchcompare/pca_sparse_compare.py $tmp/pebase$tag.test $tmp/penew$tag.test --workers $p --rounds 3 >$tmp/pe$tag-ext$p.csv
 done
done
```
