# ARM64 symmetric eigenpair reduction and PCA

Apple M2 Pro, Go 1.27.5 darwin/arm64, NumPy 2.5.1 and SciPy 1.18.0.
The [workloads](../m2-eigen-panels-20261231/README.md) use seeded
float64 symmetric matrices. The native implementation shares eight
rows in the symmetric product and four rows in each rank-two update.
Dense partial solves apply the reflectors directly to four interleaved
eigenvectors. Sparse prefixes retain per-column handling of signed zeros.

At 12 workers, computing the largest 32 eigenpairs of a dense 512×512
matrix took 16.60 ms against SciPy's 18.32 ms. For the full spectrum,
NumPy led at 21.11 ms against GoAI's 24.58 ms. At one worker SciPy
still led on both of these cases. Full diagonal and tridiagonal solves
took about 4% and 5% longer in the paired 12-worker sample. The latter
input also favors SciPy's specialized solver with pre-extracted diagonals.

## Measurements

All times are median milliseconds. The [one-worker](paired-1.txt)
and [12-worker](paired-12.txt) logs contain five interleaved 160 ms
samples per revision, with speedup computed as before divided by after.
The last four columns use [separate runs at one](compare-1.csv) and
[12 workers](compare-12.csv) with five 100 ms Go samples and five
warmed calls per Python routine. The worker limits use GOMAXPROCS,
VECLIB_MAXIMUM_THREADS and threadpoolctl. Timings vary on a shared host.

The native and purego builds each produced byte-identical exported
eigenvalues and eigenvectors across revisions for all eight fixtures
at both worker limits. External comparisons check eigenvalues with
absolute and relative tolerances of 1e-11. The maximum relative residual
was 6.42e-15 and the maximum orthogonality error was below 2.62e-13.

| Case | Workers | Before | After | Speedup | GoAI | SciPy | NumPy | SciPy tridiagonal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small/full | 1 | 0.0654 | 0.0635 | 1.03× | 0.0624 | 0.0861 | 0.0732 |  |
| small/top | 1 | 0.0635 | 0.0618 | 1.03× | 0.0616 | 0.0806 |  |  |
| odd/full | 1 | 1.5270 | 1.4724 | 1.04× | 1.4808 | 1.4244 | 1.0544 |  |
| odd/top | 1 | 0.9664 | 0.8270 | 1.17× | 0.8304 | 0.9640 |  |  |
| dense/full | 1 | 8.6594 | 8.1427 | 1.06× | 8.2288 | 5.4928 | 4.6598 |  |
| dense/top | 1 | 4.9513 | 3.8423 | 1.29× | 3.8401 | 4.1359 |  |  |
| large/full | 1 | 55.8379 | 52.9180 | 1.06× | 53.0647 | 31.9044 | 22.7919 |  |
| large/top | 1 | 29.8124 | 21.4195 | 1.39× | 22.4582 | 19.6051 |  |  |
| clustered/full | 1 | 7.6035 | 7.1441 | 1.06× | 7.2601 | 5.5441 | 4.5553 |  |
| clustered/top | 1 | 4.3324 | 3.3306 | 1.30× | 3.3523 | 3.0479 |  |  |
| blocks/full | 1 | 6.2843 | 6.3065 | 1.00× | 6.2891 | 18.9263 | 17.4388 |  |
| blocks/top | 1 | 4.7664 | 4.5785 | 1.04× | 4.6690 | 11.8663 |  |  |
| diagonal/full | 1 | 0.7762 | 0.7872 | 0.99× | 0.8517 | 18.7989 | 16.5458 |  |
| diagonal/top | 1 | 0.2566 | 0.2474 | 1.04× | 0.2461 | 12.2742 |  |  |
| tridiagonal/full | 1 | 39.9917 | 39.7330 | 1.01× | 39.4696 | 39.0538 | 19.5629 | 2.1037 |
| tridiagonal/top | 1 | 11.0996 | 11.0427 | 1.01× | 10.8312 | 16.3135 |  | 4.0888 |
| small/full | 12 | 0.0607 | 0.0594 | 1.02× | 0.0586 | 0.0850 | 0.0656 |  |
| small/top | 12 | 0.0597 | 0.0578 | 1.03× | 0.0574 | 0.0753 |  |  |
| odd/full | 12 | 1.0668 | 1.0038 | 1.06× | 1.0152 | 1.3758 | 0.9975 |  |
| odd/top | 12 | 0.8241 | 0.7413 | 1.11× | 0.7286 | 0.9284 |  |  |
| dense/full | 12 | 4.9088 | 4.4666 | 1.10× | 4.6386 | 5.7684 | 4.4135 |  |
| dense/top | 12 | 3.8533 | 3.2583 | 1.18× | 3.2180 | 3.9495 |  |  |
| large/full | 12 | 27.2598 | 23.9548 | 1.14× | 24.5824 | 31.0727 | 21.1117 |  |
| large/top | 12 | 21.2209 | 16.8793 | 1.26× | 16.5956 | 18.3180 |  |  |
| clustered/full | 12 | 4.5032 | 4.0045 | 1.12× | 3.9929 | 5.6190 | 4.3421 |  |
| clustered/top | 12 | 3.5214 | 2.9378 | 1.20× | 2.9225 | 2.8718 |  |  |
| blocks/full | 12 | 3.8457 | 3.7402 | 1.03× | 3.6442 | 19.2713 | 15.9456 |  |
| blocks/top | 12 | 2.7846 | 2.6386 | 1.06× | 2.6293 | 11.0919 |  |  |
| diagonal/full | 12 | 0.6871 | 0.7134 | 0.96× | 0.6973 | 18.0905 | 15.1565 |  |
| diagonal/top | 12 | 0.2607 | 0.2632 | 0.99× | 0.2630 | 10.6377 |  |  |
| tridiagonal/full | 12 | 15.0703 | 15.8481 | 0.95× | 15.9585 | 37.6915 | 16.8366 | 1.9585 |
| tridiagonal/top | 12 | 8.8410 | 8.8003 | 1.00× | 8.7358 | 14.4611 |  | 3.8855 |

## PCA fit at 12 workers

[Paired PCA log](pca.txt) with sample count n, feature count d and
requested components k. Times are median milliseconds.

| Case | Before | After | Speedup |
|---|---:|---:|---:|
| n4000_d40_k10 | 0.3299 | 0.3270 | 1.01× |
| n512_d128_k20 | 1.1156 | 0.9952 | 1.12× |
| n128_d256_k32 | 1.1033 | 0.9821 | 1.12× |
| n64_d512_k16 | 0.3696 | 0.3468 | 1.07× |
| n32_d1024_k10 | 0.1769 | 0.1755 | 1.01× |

## Reproduction

Run at the repository root with NumPy, SciPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
mkdir "$tmp/before" "$tmp/after"
git worktree add --detach "$tmp/base" 85ab8affc
(cd "$tmp/base" && go test -c ./classic -o "$tmp/beforepca.test")
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./linalg -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./linalg -o "$tmp/after$tag.test"
done
git worktree remove "$tmp/base"
go test -c ./classic -o "$tmp/afterpca.test"
for w in 1 12;do
 for tag in '' purego;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_EIGEN_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportEigen$'
  done
  diff -qr $tmp/before $tmp/after
 done
 for phase in before after after before before after after before before after;do
  echo "$phase"
  GOMAXPROCS=$w $tmp/$phase.test -test.run '^$' -test.bench '^BenchmarkEigenWorkload$' -test.benchmem -test.benchtime=160ms
 done >$tmp/paired-$w.txt
 VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_eigen.py $tmp/after.test --workers "$w" --rounds 5 >$tmp/compare-$w.csv
 grep large $tmp/compare-$w.csv
done
for phase in before after after before before after after before before after;do
 echo "$phase"
 GOMAXPROCS=12 $tmp/${phase}pca.test -test.run '^$' -test.bench '^BenchmarkPCAGeometry$' -test.benchmem -test.benchtime=160ms
done >$tmp/pca.txt
```
