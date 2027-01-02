# Ordered split evaluation for sparse regression forests

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
NumPy 2.5.1 and SciPy 1.18.0. The [fixtures](../../../../../classic/forest_reg_sparse_workload_test.go)
use bootstrap sampling with seed 17. The [input generator](../../../../../classic/tree_reg_sparse_workload_test.go)
uses PCG seeds 1234 and 733. Offset adds one million to the targets.
All selects every feature, quantized rounds the background values,
and control uses dense observations.

## Method

The previous one-worker offset profile attributed 91% of sampled
time to sorting draws and evaluating exact splits. Large target
offsets can make the rounding allowance too wide to eliminate
candidates using estimates. The new path reuses the shared column
order when active nonzero values are distinct across source rows.
Repeated draws from a single row are added individually. A private
copy of the targets masks out nonzero-feature draws while summing
the zero run in original order. The prefix after that run is saved
because only its boundaries can be split.

Tied source values, negative zeros and nodes below the radix sort
threshold retain the original sorting path. Trees that sample
features can now use automatic compression even when large offsets
prevent effective screening. All-feature trees retain the previous
selection rule. A worker can allocate one extra target vector.
This change affects fitting. Query measurements serve as controls.

## Paired Go measurements

Fit times are median milliseconds over three interleaved 120 ms
samples per build. Ratios divide prior (2d25eaa65) by new for
the same input format. The dense API includes compression. CSR
starts with prepared input. Bytes per CSR fit exclude retained
scratch after warm-up. Query times are microseconds per 1024 rows.
Worker limits set GOMAXPROCS.

| Case | Build | Workers | Prior dense | Dense | Ratio | Prior CSR | CSR | Ratio | Prior B | New B | Prior query | Query |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| narrow | native | 1 | 15.280 | 11.807 | 1.29× | 14.802 | 10.654 | 1.39× | 314073 | 326667 | 126.9 | 129.3 |
| topics | native | 1 | 16.645 | 14.447 | 1.15× | 16.033 | 12.993 | 1.23× | 399252 | 412793 | 121.1 | 124.7 |
| wide | native | 1 | 7.434 | 6.963 | 1.07× | 7.039 | 6.260 | 1.12× | 203237 | 211076 | 119.5 | 124.5 |
| quantized | native | 1 | 15.086 | 15.698 | 0.96× | 15.431 | 15.303 | 1.01× | 479570 | 479586 | 125.2 | 133.8 |
| noisy | native | 1 | 7.954 | 7.074 | 1.12× | 7.385 | 5.980 | 1.24× | 264152 | 279385 | 125.1 | 127.5 |
| offset | native | 1 | 28.376 | 6.849 | 4.14× | 19.892 | 6.375 | 3.12× | 153283 | 156041 | 65.0 | 67.4 |
| all | native | 1 | 8.829 | 9.225 | 0.96× | 8.475 | 8.605 | 0.98× | 3378933 | 3378942 | 67.8 | 70.3 |
| control | native | 1 | 15.669 | 15.758 | 0.99× | 15.758 | 15.807 | 1.00× | 309128 | 309128 | 183.8 | 190.2 |
| narrow | native | 12 | 2.353 | 1.913 | 1.23× | 2.546 | 2.076 | 1.23× | 959769 | 1254290 | 72.9 | 73.3 |
| topics | native | 12 | 2.603 | 2.377 | 1.09× | 2.987 | 2.484 | 1.20× | 1126273 | 1298049 | 76.3 | 74.8 |
| wide | native | 12 | 1.193 | 1.101 | 1.08× | 1.400 | 1.219 | 1.15× | 499619 | 559771 | 76.4 | 75.9 |
| quantized | native | 12 | 2.472 | 2.535 | 0.98× | 3.132 | 3.169 | 0.99× | 1172721 | 1204340 | 75.6 | 76.1 |
| noisy | native | 12 | 1.381 | 1.296 | 1.07× | 1.623 | 1.426 | 1.14× | 955860 | 1164126 | 73.2 | 73.7 |
| offset | native | 12 | 3.833 | 1.417 | 2.70× | 2.995 | 1.099 | 2.73× | 334300 | 397701 | 50.1 | 49.9 |
| all | native | 12 | 1.859 | 1.845 | 1.01× | 2.061 | 1.966 | 1.05× | 3402875 | 3401457 | 52.6 | 52.4 |
| control | native | 12 | 2.514 | 2.508 | 1.00× | 2.662 | 2.570 | 1.04× | 740724 | 773193 | 132.0 | 131.5 |
| narrow | purego | 1 | 14.514 | 11.466 | 1.27× | 14.082 | 10.784 | 1.31× | 314073 | 326667 | 308.8 | 313.4 |
| topics | purego | 1 | 16.016 | 13.508 | 1.19× | 15.249 | 12.352 | 1.23× | 399252 | 412793 | 278.2 | 281.8 |
| wide | purego | 1 | 7.183 | 6.500 | 1.11× | 6.728 | 5.998 | 1.12× | 203044 | 210917 | 202.9 | 208.3 |
| quantized | purego | 1 | 14.404 | 14.325 | 1.01× | 14.588 | 14.560 | 1.00× | 477982 | 477998 | 282.6 | 281.2 |
| noisy | purego | 1 | 7.655 | 6.465 | 1.18× | 7.096 | 5.683 | 1.25× | 264152 | 279206 | 307.1 | 307.4 |
| offset | purego | 1 | 27.349 | 6.416 | 4.26× | 18.857 | 6.173 | 3.05× | 153283 | 155916 | 141.5 | 141.4 |
| all | purego | 1 | 8.600 | 8.569 | 1.00× | 8.201 | 8.163 | 1.00× | 3378933 | 3378933 | 143.2 | 143.2 |
| control | purego | 1 | 15.024 | 15.010 | 1.00× | 15.081 | 15.088 | 1.00× | 309130 | 309128 | 259.5 | 269.5 |
| narrow | purego | 12 | 2.380 | 1.930 | 1.23× | 2.504 | 2.048 | 1.22× | 1011151 | 1214202 | 104.7 | 104.3 |
| topics | purego | 12 | 2.954 | 2.312 | 1.28× | 2.795 | 2.470 | 1.13× | 1105715 | 1333614 | 100.7 | 100.6 |
| wide | purego | 12 | 1.556 | 1.122 | 1.39× | 1.315 | 1.294 | 1.02× | 493232 | 553161 | 95.7 | 95.4 |
| quantized | purego | 12 | 2.726 | 2.497 | 1.09× | 3.154 | 2.988 | 1.06× | 1189760 | 1193076 | 102.1 | 103.3 |
| noisy | purego | 12 | 1.551 | 1.273 | 1.22× | 1.638 | 1.445 | 1.13× | 940659 | 1194847 | 104.8 | 105.3 |
| offset | purego | 12 | 4.330 | 1.169 | 3.70× | 3.647 | 1.103 | 3.31× | 322872 | 402214 | 74.0 | 73.7 |
| all | purego | 12 | 1.879 | 1.843 | 1.02× | 2.080 | 1.949 | 1.07× | 3400848 | 3401300 | 75.9 | 75.4 |
| control | purego | 12 | 2.501 | 2.478 | 1.01× | 3.110 | 2.579 | 1.21× | 782136 | 774240 | 149.6 | 160.4 |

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
| all | native | 1 | 2.55× | 2.12× | 1706 | 1690 | 0.4205 | 0.3987 |
| control | native | 1 | 2.28× | 3.72× | 2790 | 3066 | 1.7782 | 1.6725 |
| narrow | native | 1 | 2.54× | 2.32× | 3010 | 2928 | 0.6346 | 0.5945 |
| noisy | native | 1 | 6.25× | 3.33× | 1546 | 1854 | 0.3348 | 0.3290 |
| offset | native | 1 | 1.41× | 1.12× | 688 | 734 | 0.6350 | 0.6077 |
| quantized | native | 1 | 2.84× | 1.54× | 3260 | 3238 | 0.3882 | 0.3842 |
| topics | native | 1 | 3.45× | 2.21× | 3270 | 2998 | 0.4495 | 0.4907 |
| wide | native | 1 | 7.14× | 2.26× | 1538 | 1286 | 0.4195 | 0.4557 |
| all | native | 12 | 9.43× | 9.18× | 1706 | 1690 | 0.4205 | 0.3987 |
| control | native | 12 | 7.13× | 5.69× | 2790 | 3066 | 1.7782 | 1.6725 |
| narrow | native | 12 | 9.58× | 9.10× | 3010 | 2928 | 0.6346 | 0.5945 |
| noisy | native | 12 | 13.82× | 12.90× | 1546 | 1854 | 0.3348 | 0.3290 |
| offset | native | 12 | 13.81× | 16.68× | 688 | 734 | 0.6350 | 0.6077 |
| quantized | native | 12 | 6.74× | 6.22× | 3260 | 3238 | 0.3882 | 0.3842 |
| topics | native | 12 | 6.31× | 6.14× | 3270 | 2998 | 0.4495 | 0.4907 |
| wide | native | 12 | 12.70× | 15.23× | 1538 | 1286 | 0.4195 | 0.4557 |
| all | purego | 1 | 2.50× | 2.01× | 1706 | 1690 | 0.4205 | 0.3987 |
| control | purego | 1 | 2.24× | 3.57× | 2790 | 3066 | 1.7782 | 1.6725 |
| narrow | purego | 1 | 2.48× | 2.29× | 3010 | 2928 | 0.6346 | 0.5945 |
| noisy | purego | 1 | 6.30× | 3.19× | 1546 | 1854 | 0.3348 | 0.3290 |
| offset | purego | 1 | 1.38× | 1.09× | 688 | 734 | 0.6350 | 0.6077 |
| quantized | purego | 1 | 2.90× | 1.47× | 3260 | 3238 | 0.3882 | 0.3842 |
| topics | purego | 1 | 3.49× | 2.09× | 3270 | 2998 | 0.4495 | 0.4907 |
| wide | purego | 1 | 6.74× | 2.20× | 1538 | 1286 | 0.4195 | 0.4557 |
| all | purego | 12 | 9.51× | 7.99× | 1706 | 1690 | 0.4205 | 0.3987 |
| control | purego | 12 | 7.16× | 5.63× | 2790 | 3066 | 1.7782 | 1.6725 |
| narrow | purego | 12 | 9.55× | 9.08× | 3010 | 2928 | 0.6346 | 0.5945 |
| noisy | purego | 12 | 22.57× | 12.69× | 1546 | 1854 | 0.3348 | 0.3290 |
| offset | purego | 12 | 14.61× | 13.23× | 688 | 734 | 0.6350 | 0.6077 |
| quantized | purego | 12 | 6.61× | 5.86× | 3260 | 3238 | 0.3882 | 0.3842 |
| topics | purego | 12 | 12.38× | 6.27× | 3270 | 2998 | 0.4495 | 0.4907 |
| wide | purego | 12 | 16.02× | 12.77× | 1538 | 1286 | 0.4195 | 0.4557 |

On offset at one native worker the dense API improved 4.14× and
CSR improved 3.12× versus prior GoAI. The external run measured
6.48 ms for GoAI CSR and 7.27 ms for scikit-learn CSC.
Scikit-learn CSC had lower held-out error on this case (0.608
versus 0.635). Gains varied by input. Dense quantized fitting
was 4% slower at one native worker. With twelve native workers
CSR offset allocation traffic increased from 334 to 398 kB.

## Verification

The comparison checks the full serialized forest and held-out
predictions byte for byte against the prior dense build for both
input formats, all eight fixtures, both builds and both worker limits.
The [replay tests](../../../../../classic/forest_reg_replay_test.go)
check exact cut positions, costs and thresholds against an ordered
reference with bootstrap duplicates, one-sided and mixed signs,
small gaps, tied values, negative zero and skipped rows.
The [forest tests](../../../../../classic/forest_reg_csr_test.go)
also check the random generator state and full tree structure.

| Build | Workers | Go samples | External |
|---|---:|---|---|
| Native | 1 | [log](fr-p1.txt) | [CSV](fr-ext1.csv) |
| Native | 12 | [log](fr-p12.txt) | [CSV](fr-ext12.csv) |
| Pure Go | 1 | [log](frpurego-p1.txt) | [CSV](frpurego-ext1.csv) |
| Pure Go | 12 | [log](frpurego-p12.txt) | [CSV](frpurego-ext12.csv) |

## Reproduction

Run at the repository root with the Python packages above and
threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" 2d25eaa65
for tag in '' purego;do
 (cd "$tmp/prior" && go test -tags="$tag" -c ./classic -o "$tmp/frbase$tag.test")
done
git worktree remove "$tmp/prior"
for tag in '' purego;do
 go test -tags="$tag" ./classic -run 'RegForestSparse|ForestSparse|RegressionTreeSparse|RandomForestRegressor'
 go test -tags="$tag" -c ./classic -o $tmp/frnew$tag.test
 for p in 1 12;do
  for phase in base new new base base new;do
   echo $phase
   GOMAXPROCS=$p $tmp/fr$phase$tag.test -test.run '^$' -test.bench '^Benchmark(SparseRegForest|CSRRegForest|RegForestQueryCSR)$' -test.benchmem -test.benchtime 120ms
  done >$tmp/fr$tag-p$p.txt
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/cart_sparse_compare.py $tmp/frbase$tag.test $tmp/frnew$tag.test --regression --forest --workers $p --rounds 3 >$tmp/fr$tag-ext$p.csv
 done
done
```
