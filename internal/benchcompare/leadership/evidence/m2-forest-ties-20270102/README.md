# Stable ties in sparse regression forests

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
NumPy 2.5.1 and SciPy 1.18.0. The [fixtures](../../../../../classic/forest_reg_sparse_workload_test.go)
use bootstrap sampling with seed 17. The [input generator](../../../../../classic/tree_reg_sparse_workload_test.go)
uses PCG seeds 1234 and 733. Quantized rounds background values,
offset adds one million to the targets, all selects every feature
and control uses dense observations.

## Method

The prior one-worker quantized profile attributed 41% of sampled
time to split estimates and 30% to exact evaluation including
sorting. When exact replay encounters tied values, each worker
counts the active bootstrap draws in each sorted value group.
It then visits draws in original order and writes to the next
slot in that group. Negative zero precedes positive zero. The
positive zeros fit after the group cursors in existing scratch
because each cursor represents at least one nonzero draw.
Nodes below 32 draws retain the comparison sort.

Small descendants with at most 1/32 of the training rows mark
active features once per distinct source row. With at most 4096
columns and at least eight candidate features, the worker can store
one entry per column in reusable scratch. When only one source
row contributes, its bootstrap count and value suffice for the
usual split estimate. A second contributing row invalidates this
shortcut. The exact pass still uses the original column.

## Paired Go measurements

Fit times are median milliseconds over three interleaved 120 ms
samples per build. Ratios divide prior (af5b83da7) by new for
the same input format. The dense API includes compression. CSR
starts with prepared input. Bytes per CSR fit exclude retained
scratch after warm-up. Query times are microseconds per 1024 rows
and serve as controls. Worker limits set GOMAXPROCS.

| Case | Build | Workers | Prior dense | Dense | Ratio | Prior CSR | CSR | Ratio | Prior B | New B | Prior query | Query |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| narrow | native | 1 | 10.925 | 10.423 | 1.05× | 10.663 | 9.952 | 1.07× | 326667 | 326796 | 123.6 | 121.6 |
| topics | native | 1 | 13.275 | 12.249 | 1.08× | 12.949 | 11.604 | 1.12× | 412793 | 411280 | 119.5 | 122.5 |
| wide | native | 1 | 6.378 | 6.294 | 1.01× | 6.084 | 5.896 | 1.03× | 210917 | 211370 | 116.3 | 118.0 |
| quantized | native | 1 | 14.280 | 11.955 | 1.19× | 14.949 | 12.018 | 1.24× | 477998 | 475238 | 124.5 | 121.5 |
| noisy | native | 1 | 6.532 | 6.330 | 1.03× | 5.924 | 5.534 | 1.07× | 279385 | 279378 | 122.5 | 121.2 |
| offset | native | 1 | 6.380 | 6.496 | 0.98× | 6.298 | 6.249 | 1.01× | 155916 | 156058 | 63.4 | 63.7 |
| all | native | 1 | 8.726 | 8.550 | 1.02× | 8.373 | 8.187 | 1.02× | 3378942 | 3378933 | 65.7 | 65.4 |
| control | native | 1 | 15.330 | 15.061 | 1.02× | 15.518 | 15.099 | 1.03× | 309130 | 309134 | 178.0 | 178.6 |
| narrow | native | 12 | 1.996 | 2.034 | 0.98× | 2.160 | 2.054 | 1.05× | 1125908 | 1147984 | 68.0 | 73.3 |
| topics | native | 12 | 2.541 | 2.472 | 1.03× | 2.679 | 2.524 | 1.06× | 1216927 | 1220731 | 74.1 | 74.4 |
| wide | native | 12 | 1.409 | 1.386 | 1.02× | 1.408 | 1.477 | 0.95× | 565921 | 609724 | 76.7 | 76.4 |
| quantized | native | 12 | 2.727 | 2.333 | 1.17× | 3.142 | 2.792 | 1.13× | 1178793 | 1148725 | 76.2 | 78.0 |
| noisy | native | 12 | 1.365 | 1.293 | 1.06× | 1.427 | 1.401 | 1.02× | 1173806 | 1110446 | 73.4 | 74.1 |
| offset | native | 12 | 1.411 | 1.440 | 0.98× | 1.372 | 1.384 | 0.99× | 402034 | 414820 | 49.9 | 51.9 |
| all | native | 12 | 2.049 | 2.157 | 0.95× | 2.175 | 2.174 | 1.00× | 3401065 | 3401380 | 52.0 | 53.4 |
| control | native | 12 | 3.094 | 3.078 | 1.01× | 3.342 | 3.315 | 1.01× | 771235 | 806551 | 130.6 | 131.5 |
| narrow | purego | 1 | 11.330 | 10.525 | 1.08× | 10.610 | 9.827 | 1.08× | 326667 | 326173 | 336.1 | 322.8 |
| topics | purego | 1 | 13.672 | 12.409 | 1.10× | 12.672 | 11.553 | 1.10× | 412793 | 411280 | 292.3 | 293.1 |
| wide | purego | 1 | 6.614 | 6.418 | 1.03× | 5.991 | 5.986 | 1.00× | 210638 | 211370 | 217.0 | 216.5 |
| quantized | purego | 1 | 14.747 | 12.057 | 1.22× | 14.743 | 12.084 | 1.22× | 477998 | 477216 | 295.5 | 299.6 |
| noisy | purego | 1 | 6.833 | 6.369 | 1.07× | 5.850 | 5.533 | 1.06× | 279385 | 279378 | 320.0 | 323.9 |
| offset | purego | 1 | 6.542 | 6.495 | 1.01× | 6.192 | 6.366 | 0.97× | 155916 | 156058 | 149.0 | 148.8 |
| all | purego | 1 | 8.703 | 8.573 | 1.02× | 8.328 | 8.186 | 1.02× | 3378933 | 3378933 | 152.5 | 149.6 |
| control | purego | 1 | 15.268 | 15.058 | 1.01× | 15.593 | 15.111 | 1.03× | 309128 | 309132 | 274.5 | 272.7 |
| narrow | purego | 12 | 1.991 | 1.899 | 1.05× | 2.120 | 2.047 | 1.04× | 1194921 | 1128876 | 106.4 | 107.1 |
| topics | purego | 12 | 2.565 | 2.320 | 1.11× | 2.524 | 2.526 | 1.00× | 1278326 | 1244606 | 99.8 | 99.3 |
| wide | purego | 12 | 1.169 | 1.150 | 1.02× | 1.237 | 1.225 | 1.01× | 560641 | 603042 | 94.9 | 95.5 |
| quantized | purego | 12 | 2.857 | 2.270 | 1.26× | 3.018 | 2.636 | 1.14× | 1221703 | 1211529 | 101.7 | 101.6 |
| noisy | purego | 12 | 1.377 | 1.302 | 1.06× | 1.451 | 1.391 | 1.04× | 1196168 | 1187888 | 103.3 | 103.9 |
| offset | purego | 12 | 1.192 | 1.197 | 1.00× | 1.112 | 1.140 | 0.98× | 413006 | 411563 | 73.3 | 73.2 |
| all | purego | 12 | 1.859 | 1.882 | 0.99× | 1.918 | 1.941 | 0.99× | 3399743 | 3399239 | 75.1 | 74.7 |
| control | purego | 12 | 3.031 | 2.786 | 1.09× | 2.822 | 2.829 | 1.00× | 834627 | 829278 | 160.1 | 152.9 |

## Comparison with scikit-learn

The [driver](../../../cart_sparse_compare.py) measures GoAI again
and times three scikit-learn fits after warm-up. Both receive
the same samples, feature count per split, depth and tree count.
GoAI uses float64 features and targets. Scikit-learn uses float32
features and float64 targets. Ratios divide scikit-learn by GoAI
time for dense or compressed input respectively. Scikit-learn uses
CSC for fitting and GoAI uses CSR. Worker limits apply to native
thread pools, n_jobs and GOMAXPROCS.

Random streams and fitted trees differ between libraries. Node
counts and held-out root mean squared errors below compare the
compressed fits. The CSVs include dense errors and maximum prediction
differences as well.

| Case | Build | Workers | Dense ratio | CSC / CSR | Go nodes | sklearn nodes | Go RMSE | sklearn RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| all | native | 1 | 2.46× | 1.98× | 1706 | 1690 | 0.4205 | 0.3987 |
| control | native | 1 | 2.68× | 4.78× | 2790 | 3066 | 1.7782 | 1.6725 |
| narrow | native | 1 | 3.25× | 2.85× | 3010 | 2928 | 0.6346 | 0.5945 |
| noisy | native | 1 | 6.57× | 3.40× | 1546 | 1854 | 0.3348 | 0.3290 |
| offset | native | 1 | 1.41× | 1.09× | 688 | 734 | 0.6350 | 0.6077 |
| quantized | native | 1 | 3.51× | 1.83× | 3260 | 3238 | 0.3882 | 0.3842 |
| topics | native | 1 | 4.32× | 2.34× | 3270 | 2998 | 0.4495 | 0.4907 |
| wide | native | 1 | 7.93× | 2.25× | 1538 | 1286 | 0.4195 | 0.4557 |
| all | native | 12 | 9.57× | 8.64× | 1706 | 1690 | 0.4205 | 0.3987 |
| control | native | 12 | 6.64× | 6.73× | 2790 | 3066 | 1.7782 | 1.6725 |
| narrow | native | 12 | 10.07× | 9.08× | 3010 | 2928 | 0.6346 | 0.5945 |
| noisy | native | 12 | 11.58× | 13.12× | 1546 | 1854 | 0.3348 | 0.3290 |
| offset | native | 12 | 11.97× | 13.19× | 688 | 734 | 0.6350 | 0.6077 |
| quantized | native | 12 | 8.37× | 6.98× | 3260 | 3238 | 0.3882 | 0.3842 |
| topics | native | 12 | 8.25× | 7.53× | 3270 | 2998 | 0.4495 | 0.4907 |
| wide | native | 12 | 16.65× | 12.59× | 1538 | 1286 | 0.4195 | 0.4557 |
| all | purego | 1 | 2.47× | 2.02× | 1706 | 1690 | 0.4205 | 0.3987 |
| control | purego | 1 | 2.23× | 3.65× | 2790 | 3066 | 1.7782 | 1.6725 |
| narrow | purego | 1 | 2.57× | 2.38× | 3010 | 2928 | 0.6346 | 0.5945 |
| noisy | purego | 1 | 6.15× | 3.34× | 1546 | 1854 | 0.3348 | 0.3290 |
| offset | purego | 1 | 1.35× | 1.08× | 688 | 734 | 0.6350 | 0.6077 |
| quantized | purego | 1 | 3.40× | 1.80× | 3260 | 3238 | 0.3882 | 0.3842 |
| topics | purego | 1 | 3.70× | 2.28× | 3270 | 2998 | 0.4495 | 0.4907 |
| wide | purego | 1 | 6.76× | 2.23× | 1538 | 1286 | 0.4195 | 0.4557 |
| all | purego | 12 | 9.35× | 8.49× | 1706 | 1690 | 0.4205 | 0.3987 |
| control | purego | 12 | 5.21× | 5.25× | 2790 | 3066 | 1.7782 | 1.6725 |
| narrow | purego | 12 | 7.80× | 7.42× | 3010 | 2928 | 0.6346 | 0.5945 |
| noisy | purego | 12 | 13.85× | 12.01× | 1546 | 1854 | 0.3348 | 0.3290 |
| offset | purego | 12 | 14.52× | 12.29× | 688 | 734 | 0.6350 | 0.6077 |
| quantized | purego | 12 | 7.03× | 6.40× | 3260 | 3238 | 0.3882 | 0.3842 |
| topics | purego | 12 | 7.53× | 7.28× | 3270 | 2998 | 0.4495 | 0.4907 |
| wide | purego | 12 | 14.92× | 9.65× | 1538 | 1286 | 0.4195 | 0.4557 |

Quantized training improved 1.13–1.26× across both builds, input
formats and worker limits. On this fixture scikit-learn had slightly
lower held-out error (0.384 versus 0.388). The GoAI forest retained
the same 3260 nodes and predictions.

## Twelve-worker controls

Wide CSR and all-feature dense fits each showed a prior/new ratio
of 0.95× in the first native run. A [second run](ftrepeat.txt)
reversed the build order and used five 400 ms samples per build.
Times are median milliseconds.

| Case | Input | Prior | New | Ratio |
|---|---|---:|---:|---:|
| wide | CSR | 1.328 | 1.191 | 1.11× |
| quantized | CSR | 3.078 | 2.635 | 1.17× |
| all | CSR | 1.959 | 1.910 | 1.03× |
| wide | dense | 1.203 | 1.144 | 1.05× |
| quantized | dense | 2.906 | 2.275 | 1.28× |
| all | dense | 1.923 | 1.956 | 0.98× |

## Verification

The comparison checks the full serialized forest and held-out
predictions byte for byte against the prior dense build for both
input formats, all eight fixtures, both builds and both worker limits.
The [tie tests](../../../../../classic/forest_reg_ties_test.go)
compare the ordered draws against a stable reference, including
signed zeros, repeated draws, one-sided values and uneven sizes.
They also compare full trees and random generator state with
the singleton shortcut disabled. The [forest tests](../../../../../classic/forest_reg_csr_test.go)
also check the random generator state and full tree structure.

| Build | Workers | Go samples | External |
|---|---:|---|---|
| Native | 1 | [log](ft-p1.txt) | [CSV](ft-ext1.csv) |
| Native | 12 | [log](ft-p12.txt) | [CSV](ft-ext12.csv) |
| Pure Go | 1 | [log](ftpurego-p1.txt) | [CSV](ftpurego-ext1.csv) |
| Pure Go | 12 | [log](ftpurego-p12.txt) | [CSV](ftpurego-ext12.csv) |

## Reproduction

Run at the repository root with the Python packages above and
threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" af5b83da7
for tag in '' purego;do
 (cd "$tmp/prior" && go test -tags="$tag" -c ./classic -o "$tmp/ftbase$tag.test")
done
git worktree remove "$tmp/prior"
for tag in '' purego;do
 go test -tags="$tag" ./classic -run 'RegForestSparse|ForestSparse|RegressionTreeSparse|RandomForestRegressor'
 go test -tags="$tag" -c ./classic -o $tmp/ftnew$tag.test
 for p in 1 12;do
  for phase in base new new base base new;do
   echo $phase
   GOMAXPROCS=$p $tmp/ft$phase$tag.test -test.run '^$' -test.bench '^Benchmark(SparseRegForest|CSRRegForest|RegForestQueryCSR)$' -test.benchmem -test.benchtime 120ms
  done >$tmp/ft$tag-p$p.txt
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/cart_sparse_compare.py $tmp/ftbase$tag.test $tmp/ftnew$tag.test --regression --forest --workers $p --rounds 3 >$tmp/ft$tag-ext$p.csv
 done
done
for phase in new base base new new base base new new base;do
 echo $phase
 GOMAXPROCS=12 $tmp/ft$phase.test -test.run '^$' -test.bench '^Benchmark(CSRRegForest|SparseRegForest)$/(wide|all|quantized)$' -test.benchmem -test.benchtime 400ms
done >$tmp/ftrepeat.txt
```
