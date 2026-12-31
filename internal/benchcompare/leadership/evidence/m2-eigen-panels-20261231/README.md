# Dense symmetric eigenvectors on Apple M2 Pro

Go 1.27.5 darwin/arm64, NumPy 2.5.1 and SciPy 1.18.0. All cases
use float64. The baseline is GoAI at 8fde7b92e.

## Method

The [Go fixtures](../../../../../linalg/eigen_workload_test.go) use
a fixed random seed and a symmetric lower triangle mirrored into the
upper triangle. Full requests use the public Eigh API and include
validation, sorting and output conversion. Top requests use the
internal SymEigTop kernel used by PCA. Timings exclude fixture
construction and export.

| Fixture | Order | Top k | Structure |
|---|---:|---:|---|
| small | 32 | 4 | Dense |
| odd | 129 | 9 | Dense |
| dense | 256 | 16 | Dense |
| large | 512 | 32 | Dense |
| clustered | 256 | 12 | 2I plus dense noise scaled by 1e-8 |
| blocks | 512 | 24 | Independent 32×32 blocks |
| diagonal | 512 | 16 | Diagonal |
| tridiagonal | 512 | 16 | Tridiagonal |

Paired solves use three interleaved samples per build with a 140 ms
target. The times and allocations are native 12-worker medians.
Speed ratios divide old by new median at matched worker limits and
build tags. Pure denotes the purego build. PCA uses five samples per
build with a 180 ms target. Short runs include system noise, especially
for the largest single-worker solves with few iterations.

The [external driver](../../../../../testdata/bench_eigen.py) takes the
median of five 100 ms Go benchmark samples and five Python calls after
warm-up. Each run sets GOMAXPROCS, VECLIB_MAXIMUM_THREADS and the
threadpoolctl limit to the indicated worker count. SciPy uses eigh
with subset_by_index for partial requests. NumPy eigh computes the
whole spectrum. The specialized SciPy eigh_tridiagonal comparison
starts with the two diagonals already extracted.

For each build and worker count, the old and new Go exports matched
byte for byte. The driver also checks eigenvalues against SciPy and,
for full solves, NumPy at 1e-11 absolute and relative tolerances.
Residual is ‖AV − VΛ‖F / ‖A‖F. Orthogonality error is ‖VᵀV − I‖F.

## Results and tradeoffs

On dense 512×512 inputs the native full solve sped up 2.14× at one
worker and 1.36× at 12. Top 32 sped up 2.11× and 1.23× respectively.
In the separate 12-worker comparison GoAI took 28.81 ms for all pairs,
ahead of SciPy at 31.60 ms. NumPy was fastest at 21.25 ms. SciPy
still led for top 32 at 18.56 ms against 20.83 ms. The specialized
tridiagonal solver in SciPy remained faster than any full-matrix API.

The reduction processes eight rows together and stores the scaled
Householder vectors contiguously in the unused upper triangle.
The native ARM64 full solver batches 16 basis columns per worker.
Replaying rotations for partial requests batches four columns.
These buffers increased bytes per operation by about 720 KiB for
the 512×512 full solve and 128 KiB for top 32 at 12 workers.
Pure Go gains were smaller. Partial solves on diagonal and block
inputs were about 1% slower in the paired native 12-worker runs.

## Paired Go solves

| Fixture | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op | Old allocs | New allocs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small/full | 0.0612 | 0.0608 | 1.01× | 1.01× | 1.02× | 1.01× | 19648 | 19392 | 15 | 14 |
| small/top | 0.0596 | 0.0595 | 1.01× | 1.00× | 1.02× | 1.01× | 18944 | 18688 | 10 | 9 |
| odd/full | 1.2724 | 1.0922 | 1.64× | 1.17× | 1.01× | 1.01× | 582028 | 733962 | 34 | 31 |
| odd/top | 0.9261 | 0.8277 | 1.50× | 1.12× | 1.00× | 1.01× | 562998 | 577602 | 14 | 17 |
| dense/full | 6.3547 | 5.2055 | 1.94× | 1.22× | 1.01× | 1.03× | 1625336 | 1994364 | 36 | 37 |
| dense/top | 4.4949 | 3.8715 | 1.77× | 1.16× | 1.01× | 1.04× | 2153219 | 2186007 | 14 | 18 |
| large/full | 38.9748 | 28.5944 | 2.14× | 1.36× | 1.01× | 1.05× | 5339372 | 6076661 | 40 | 40 |
| large/top | 26.3933 | 21.4374 | 2.11× | 1.23× | 1.05× | 1.07× | 8566162 | 8697234 | 14 | 22 |
| clustered/full | 5.8197 | 4.5942 | 2.07× | 1.27× | 1.02× | 1.03× | 1625268 | 1993926 | 34 | 34 |
| clustered/top | 3.8729 | 3.5262 | 1.57× | 1.10× | 1.03× | 1.03× | 2144896 | 2169490 | 14 | 17 |
| blocks/full | 4.2957 | 3.9503 | 1.25× | 1.09× | 1.00× | 1.01× | 4683868 | 5421149 | 36 | 36 |
| blocks/top | 2.7940 | 2.8251 | 1.16× | 0.99× | 1.00× | 1.00× | 2634824 | 2733142 | 14 | 20 |
| diagonal/full | 0.7214 | 0.7039 | 1.01× | 1.02× | 0.99× | 1.01× | 4282229 | 4232896 | 27 | 13 |
| diagonal/top | 0.2531 | 0.2547 | 0.97× | 0.99× | 1.03× | 0.98× | 2208513 | 2208530 | 13 | 13 |
| tridiagonal/full | 16.8116 | 16.7093 | 1.00× | 1.01× | 1.00× | 1.00× | 5339344 | 6076624 | 40 | 40 |
| tridiagonal/top | 10.8757 | 8.9173 | 2.47× | 1.22× | 1.00× | 1.01× | 8499968 | 8565526 | 14 | 18 |

## PCA at 12 workers

| Geometry | Old ms | New ms | Ratio |
|---|---:|---:|---:|
| n4000_d40_k10 | 0.3410 | 0.3371 | 1.01× |
| n512_d128_k20 | 1.2807 | 1.1274 | 1.14× |
| n128_d256_k32 | 1.3306 | 1.1281 | 1.18× |
| n64_d512_k16 | 0.4188 | 0.3719 | 1.13× |
| n32_d1024_k10 | 0.1816 | 0.1819 | 1.00× |

## External comparison at a worker limit of 1

| Fixture | GoAI ms | SciPy ms | NumPy ms | SciPy tridiagonal ms | Residual | Orthogonality error |
|---|---:|---:|---:|---:|---:|---:|
| small/full | 0.0601 | 0.0845 | 0.0697 |  | 1.57e-15 | 9.10e-15 |
| small/top | 0.0588 | 0.0756 |  |  | 7.62e-16 | 2.25e-15 |
| odd/full | 1.4179 | 1.4172 | 0.9982 |  | 3.21e-15 | 4.11e-14 |
| odd/top | 0.8954 | 0.9570 |  |  | 1.11e-15 | 8.66e-15 |
| dense/full | 8.2578 | 5.3224 | 4.4728 |  | 4.53e-15 | 8.16e-14 |
| dense/top | 4.6976 | 3.9864 |  |  | 1.56e-15 | 3.25e-14 |
| large/full | 54.2948 | 29.6504 | 21.0330 |  | 6.42e-15 | 1.90e-13 |
| large/top | 28.3998 | 18.5885 |  |  | 2.44e-15 | 7.52e-14 |
| clustered/full | 7.2477 | 5.2355 | 4.3573 |  | 1.82e-15 | 7.13e-14 |
| clustered/top | 4.0442 | 2.8777 |  |  | 5.16e-16 | 2.05e-14 |
| blocks/full | 5.7734 | 17.7534 | 16.1506 |  | 1.60e-15 | 4.17e-14 |
| blocks/top | 4.4493 | 11.1238 |  |  | 4.51e-16 | 1.00e-14 |
| diagonal/full | 0.6799 | 16.7176 | 15.1527 |  | 0.00e+00 | 0.00e+00 |
| diagonal/top | 0.2271 | 10.6553 |  |  | 0.00e+00 | 0.00e+00 |
| tridiagonal/full | 38.4106 | 35.7094 | 16.9634 | 1.9439 | 5.82e-15 | 2.61e-13 |
| tridiagonal/top | 10.5691 | 14.5614 |  | 3.8850 | 1.68e-15 | 5.79e-14 |

## External comparison at a worker limit of 12

| Fixture | GoAI ms | SciPy ms | NumPy ms | SciPy tridiagonal ms | Residual | Orthogonality error |
|---|---:|---:|---:|---:|---:|---:|
| small/full | 0.0602 | 0.0817 | 0.0659 |  | 1.57e-15 | 9.10e-15 |
| small/top | 0.0591 | 0.0750 |  |  | 7.62e-16 | 2.25e-15 |
| odd/full | 1.0831 | 1.3780 | 0.9967 |  | 3.21e-15 | 4.11e-14 |
| odd/top | 0.8224 | 0.9566 |  |  | 1.11e-15 | 8.66e-15 |
| dense/full | 5.3385 | 5.8442 | 4.4234 |  | 4.53e-15 | 8.16e-14 |
| dense/top | 3.8741 | 3.8942 |  |  | 1.56e-15 | 3.25e-14 |
| large/full | 28.8147 | 31.6019 | 21.2456 |  | 6.42e-15 | 1.90e-13 |
| large/top | 20.8273 | 18.5587 |  |  | 2.44e-15 | 7.52e-14 |
| clustered/full | 4.6598 | 5.4758 | 4.3910 |  | 1.82e-15 | 7.13e-14 |
| clustered/top | 3.5090 | 2.9010 |  |  | 5.16e-16 | 2.05e-14 |
| blocks/full | 3.9557 | 18.9820 | 16.1897 |  | 1.60e-15 | 4.17e-14 |
| blocks/top | 2.8551 | 11.2740 |  |  | 4.51e-16 | 1.00e-14 |
| diagonal/full | 0.6996 | 18.2468 | 15.3138 |  | 0.00e+00 | 0.00e+00 |
| diagonal/top | 0.2629 | 10.7210 |  |  | 0.00e+00 | 0.00e+00 |
| tridiagonal/full | 16.7875 | 37.2459 | 16.8608 | 1.9492 | 5.82e-15 | 2.61e-13 |
| tridiagonal/top | 8.8852 | 14.6559 |  | 3.8930 | 1.68e-15 | 5.79e-14 |

## Reproduction

Run at the repository root with NumPy, SciPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 8fde7b92e
mkdir "$tmp/before" "$tmp/after"
(cd "$tmp/base" && go test -c ./classic -o "$tmp/beforepca.test")
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./linalg -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./linalg -o $tmp/after$tag.test
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_EIGEN_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportEigen$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkEigenWorkload$' -test.benchmem -test.benchtime=140ms
  done >$tmp/paired$tag-$w.txt
 done
done
go test -c ./classic -o $tmp/afterpca.test
for phase in before after after before before after after before before after;do
 echo "$phase"
 GOMAXPROCS=12 $tmp/${phase}pca.test -test.run '^$' -test.bench '^BenchmarkPCAGeometry$' -test.benchmem -test.benchtime=180ms
done >$tmp/pca.txt
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_eigen.py $tmp/after.test --workers "$w" --rounds 5 >$tmp/comparison-$w.csv
done
git worktree remove "$tmp/base"
```
