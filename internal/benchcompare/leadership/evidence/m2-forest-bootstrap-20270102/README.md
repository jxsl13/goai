# Reusing feature order across regression trees

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
NumPy 2.5.1 and SciPy 1.18.0. The [fixtures](../../../../../classic/forest_reg_sparse_workload_test.go)
use bootstrap sampling with seed 17. The [input generator](../../../../../classic/tree_reg_sparse_workload_test.go)
uses PCG seeds 1234 and 733. Cases starting with all consider
every feature at each split. The added cases cover rounded values,
a one-million target offset, and 512 columns. Other forest cases
and all prediction measurements serve as controls.

## Method

For at least two trees and 32 training rows the all-feature CSR
builder ranks distinct feature and value pairs once per forest.
Each worker counts its own draws per rank, computes bucket offsets
and places observations into those buckets in draw order. Equal
values retain the order of the bootstrap sample. A separate set of
buckets records negative zeros. Small samples and single trees
retain the original builder.

Each worker reuses storage for sampled targets, row partitions,
negative zero positions, sorted entries and temporary entries.
Peak workspace depends on the largest sample and the number of
distinct pairs. A shared rank array needs one integer per stored
entry. Each worker needs one cursor per rank.

Both standalone and sampled sparse regression trees can reuse the
ordered zero-run calculation from feature-subsampled forests.
The first feature still determines leaf statistics. Signed zeros
and tiny inputs retain the original ordering rules.

## Paired Go measurements

Fit times are median milliseconds over three interleaved 120 ms
samples per build. Ratios divide prior (50f5d8ccb) by new for
the same input format. The dense API includes compression. CSR
starts with prepared input. Bytes per CSR fit exclude retained
scratch after warm-up. Query times are microseconds per 1024 rows.
Worker limits set GOMAXPROCS. Both builds use the expanded fixtures.

| Case | Build | Workers | Prior dense | Dense | Ratio | Prior CSR | CSR | Ratio | Prior B | New B | Prior query | Query |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| narrow | native | 1 | 10.714 | 10.851 | 0.99× | 9.990 | 10.011 | 1.00× | 326796 | 326828 | 123.2 | 126.3 |
| topics | native | 1 | 12.650 | 12.919 | 0.98× | 11.763 | 12.074 | 0.97× | 411302 | 411335 | 117.5 | 121.9 |
| wide | native | 1 | 6.489 | 6.490 | 1.00× | 5.986 | 6.004 | 1.00× | 211381 | 211743 | 112.6 | 119.9 |
| quantized | native | 1 | 12.265 | 11.942 | 1.03× | 12.127 | 12.329 | 0.98× | 477216 | 477248 | 123.6 | 126.8 |
| noisy | native | 1 | 6.353 | 6.264 | 1.01× | 5.549 | 5.650 | 0.98× | 279378 | 279410 | 122.6 | 126.8 |
| offset | native | 1 | 6.699 | 6.600 | 1.01× | 6.339 | 6.321 | 1.00× | 156188 | 156220 | 63.5 | 65.8 |
| all | native | 1 | 8.597 | 5.781 | 1.49× | 8.329 | 5.710 | 1.46× | 3378942 | 587781 | 66.5 | 68.3 |
| control | native | 1 | 15.694 | 15.268 | 1.03× | 15.376 | 15.507 | 0.99× | 309132 | 309164 | 180.9 | 184.3 |
| allQuantized | native | 1 | 5.858 | 4.096 | 1.43× | 6.468 | 4.163 | 1.55× | 3080056 | 635976 | 65.4 | 68.4 |
| allOffset | native | 1 | 40.511 | 16.374 | 2.47× | 36.676 | 16.340 | 2.24× | 3380158 | 591944 | 66.6 | 67.8 |
| allWide | native | 1 | 11.093 | 8.460 | 1.31× | 10.758 | 7.986 | 1.35× | 4518448 | 747794 | 93.5 | 93.2 |
| narrow | native | 12 | 1.956 | 1.897 | 1.03× | 2.062 | 1.957 | 1.05× | 1092721 | 1142389 | 70.1 | 74.2 |
| topics | native | 12 | 2.358 | 2.315 | 1.02× | 2.538 | 2.410 | 1.05× | 1176984 | 1279086 | 73.2 | 75.0 |
| wide | native | 12 | 1.395 | 1.365 | 1.02× | 1.455 | 1.310 | 1.11× | 597449 | 613654 | 74.8 | 76.6 |
| quantized | native | 12 | 2.481 | 2.282 | 1.09× | 2.777 | 2.676 | 1.04× | 1086435 | 1153396 | 78.0 | 78.5 |
| noisy | native | 12 | 1.396 | 1.297 | 1.08× | 1.392 | 1.388 | 1.00× | 1063075 | 1150195 | 70.7 | 73.2 |
| offset | native | 12 | 1.459 | 1.378 | 1.06× | 1.372 | 1.301 | 1.05× | 429166 | 403770 | 50.7 | 50.5 |
| all | native | 12 | 2.118 | 1.647 | 1.29× | 2.175 | 1.510 | 1.44× | 3403725 | 3030466 | 54.1 | 52.9 |
| control | native | 12 | 3.347 | 3.001 | 1.12× | 3.329 | 2.780 | 1.20× | 770743 | 790760 | 126.2 | 128.0 |
| allQuantized | native | 12 | 1.532 | 1.294 | 1.18× | 1.974 | 1.403 | 1.41× | 3102259 | 2238952 | 51.4 | 51.0 |
| allOffset | native | 12 | 6.825 | 3.480 | 1.96× | 7.283 | 3.362 | 2.17× | 3401809 | 3026075 | 53.1 | 52.1 |
| allWide | native | 12 | 2.118 | 2.002 | 1.06× | 2.558 | 1.966 | 1.30× | 4555756 | 3905361 | 68.1 | 66.3 |
| narrow | purego | 1 | 10.628 | 10.661 | 1.00× | 9.963 | 9.947 | 1.00× | 326796 | 326828 | 314.7 | 314.0 |
| topics | purego | 1 | 12.610 | 12.704 | 0.99× | 11.821 | 11.760 | 1.01× | 411302 | 411335 | 281.1 | 282.5 |
| wide | purego | 1 | 6.496 | 6.633 | 0.98× | 5.972 | 5.973 | 1.00× | 211370 | 211402 | 207.0 | 207.5 |
| quantized | purego | 1 | 12.175 | 12.386 | 0.98× | 12.145 | 12.249 | 0.99× | 477216 | 477248 | 289.0 | 287.9 |
| noisy | purego | 1 | 6.394 | 6.424 | 1.00× | 5.615 | 5.601 | 1.00× | 279378 | 279410 | 312.4 | 312.5 |
| offset | purego | 1 | 6.577 | 6.542 | 1.01× | 6.361 | 6.285 | 1.01× | 156188 | 156090 | 143.6 | 143.8 |
| all | purego | 1 | 8.728 | 5.847 | 1.49× | 8.438 | 5.595 | 1.51× | 3378942 | 587781 | 146.5 | 145.7 |
| control | purego | 1 | 15.076 | 15.227 | 0.99× | 15.442 | 15.307 | 1.01× | 309134 | 309164 | 273.6 | 280.0 |
| allQuantized | purego | 1 | 5.746 | 4.065 | 1.41× | 6.522 | 4.107 | 1.59× | 3080056 | 635975 | 146.0 | 145.2 |
| allOffset | purego | 1 | 40.246 | 16.257 | 2.48× | 36.788 | 16.068 | 2.29× | 3380158 | 591944 | 145.7 | 145.5 |
| allWide | purego | 1 | 11.190 | 8.220 | 1.36× | 10.717 | 7.825 | 1.37× | 4518448 | 747787 | 206.3 | 209.7 |
| narrow | purego | 12 | 1.887 | 1.875 | 1.01× | 2.021 | 2.019 | 1.00× | 1141978 | 1206147 | 105.0 | 104.0 |
| topics | purego | 12 | 2.271 | 2.255 | 1.01× | 2.384 | 2.529 | 0.94× | 1287917 | 1236231 | 99.0 | 99.4 |
| wide | purego | 12 | 1.208 | 1.121 | 1.08× | 1.400 | 1.497 | 0.94× | 611370 | 602982 | 94.5 | 94.0 |
| quantized | purego | 12 | 2.321 | 2.204 | 1.05× | 2.674 | 2.858 | 0.94× | 1144047 | 1189790 | 101.0 | 102.3 |
| noisy | purego | 12 | 1.330 | 1.302 | 1.02× | 1.380 | 1.398 | 0.99× | 1048372 | 1012701 | 102.1 | 104.9 |
| offset | purego | 12 | 1.349 | 1.169 | 1.15× | 1.333 | 1.286 | 1.04× | 403192 | 409108 | 74.2 | 73.7 |
| all | purego | 12 | 1.972 | 1.407 | 1.40× | 2.066 | 1.680 | 1.23× | 3402692 | 2999229 | 77.4 | 74.8 |
| control | purego | 12 | 2.811 | 2.511 | 1.12× | 2.950 | 2.859 | 1.03× | 805776 | 774825 | 147.4 | 157.8 |
| allQuantized | purego | 12 | 1.487 | 1.232 | 1.21× | 1.833 | 1.331 | 1.38× | 3101256 | 2240706 | 68.4 | 73.2 |
| allOffset | purego | 12 | 6.543 | 3.219 | 2.03× | 6.708 | 2.755 | 2.44× | 3405011 | 3025330 | 74.2 | 75.5 |
| allWide | purego | 12 | 2.135 | 1.851 | 1.15× | 2.497 | 1.943 | 1.29× | 4559053 | 3918194 | 92.5 | 92.6 |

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
| all | native | 1 | 3.78× | 3.00× | 1706 | 1690 | 0.4205 | 0.3987 |
| allOffset | native | 1 | 1.34× | 1.05× | 1706 | 1662 | 0.4170 | 0.3912 |
| allQuantized | native | 1 | 4.37× | 2.86× | 1652 | 1638 | 0.4179 | 0.3993 |
| allWide | native | 1 | 8.38× | 3.28× | 2504 | 2480 | 0.3101 | 0.3017 |
| control | native | 1 | 2.24× | 3.49× | 2790 | 3066 | 1.7782 | 1.6725 |
| narrow | native | 1 | 2.60× | 2.43× | 3010 | 2928 | 0.6346 | 0.5945 |
| noisy | native | 1 | 6.58× | 3.33× | 1546 | 1854 | 0.3348 | 0.3290 |
| offset | native | 1 | 1.38× | 1.06× | 688 | 734 | 0.6350 | 0.6077 |
| quantized | native | 1 | 3.59× | 1.78× | 3260 | 3238 | 0.3882 | 0.3842 |
| topics | native | 1 | 3.75× | 2.27× | 3270 | 2998 | 0.4495 | 0.4907 |
| wide | native | 1 | 7.83× | 2.38× | 1538 | 1286 | 0.4195 | 0.4557 |
| all | native | 12 | 10.69× | 11.10× | 1706 | 1690 | 0.4205 | 0.3987 |
| allOffset | native | 12 | 3.99× | 6.16× | 1706 | 1662 | 0.4170 | 0.3912 |
| allQuantized | native | 12 | 13.42× | 12.72× | 1652 | 1638 | 0.4179 | 0.3993 |
| allWide | native | 12 | 8.73× | 9.09× | 2504 | 2480 | 0.3101 | 0.3017 |
| control | native | 12 | 6.10× | 6.75× | 2790 | 3066 | 1.7782 | 1.6725 |
| narrow | native | 12 | 9.59× | 9.44× | 3010 | 2928 | 0.6346 | 0.5945 |
| noisy | native | 12 | 13.39× | 10.28× | 1546 | 1854 | 0.3348 | 0.3290 |
| offset | native | 12 | 11.23× | 16.09× | 688 | 734 | 0.6350 | 0.6077 |
| quantized | native | 12 | 6.67× | 6.87× | 3260 | 3238 | 0.3882 | 0.3842 |
| topics | native | 12 | 6.80× | 7.57× | 3270 | 2998 | 0.4495 | 0.4907 |
| wide | native | 12 | 13.55× | 14.04× | 1538 | 1286 | 0.4195 | 0.4557 |
| all | purego | 1 | 3.80× | 3.20× | 1706 | 1690 | 0.4205 | 0.3987 |
| allOffset | purego | 1 | 1.34× | 1.05× | 1706 | 1662 | 0.4170 | 0.3912 |
| allQuantized | purego | 1 | 4.36× | 2.96× | 1652 | 1638 | 0.4179 | 0.3993 |
| allWide | purego | 1 | 8.35× | 3.30× | 2504 | 2480 | 0.3101 | 0.3017 |
| control | purego | 1 | 2.25× | 3.62× | 2790 | 3066 | 1.7782 | 1.6725 |
| narrow | purego | 1 | 2.64× | 2.42× | 3010 | 2928 | 0.6346 | 0.5945 |
| noisy | purego | 1 | 6.26× | 3.41× | 1546 | 1854 | 0.3348 | 0.3290 |
| offset | purego | 1 | 1.40× | 1.11× | 688 | 734 | 0.6350 | 0.6077 |
| quantized | purego | 1 | 3.46× | 1.79× | 3260 | 3238 | 0.3882 | 0.3842 |
| topics | purego | 1 | 3.78× | 2.27× | 3270 | 2998 | 0.4495 | 0.4907 |
| wide | purego | 1 | 7.00× | 2.19× | 1538 | 1286 | 0.4195 | 0.4557 |
| all | purego | 12 | 11.14× | 11.80× | 1706 | 1690 | 0.4205 | 0.3987 |
| allOffset | purego | 12 | 6.40× | 6.42× | 1706 | 1662 | 0.4170 | 0.3912 |
| allQuantized | purego | 12 | 14.11× | 10.65× | 1652 | 1638 | 0.4179 | 0.3993 |
| allWide | purego | 12 | 8.75× | 8.93× | 2504 | 2480 | 0.3101 | 0.3017 |
| control | purego | 12 | 6.03× | 6.78× | 2790 | 3066 | 1.7782 | 1.6725 |
| narrow | purego | 12 | 7.94× | 6.89× | 3010 | 2928 | 0.6346 | 0.5945 |
| noisy | purego | 12 | 11.80× | 10.30× | 1546 | 1854 | 0.3348 | 0.3290 |
| offset | purego | 12 | 11.05× | 12.36× | 688 | 734 | 0.6350 | 0.6077 |
| quantized | purego | 12 | 7.48× | 6.51× | 3260 | 3238 | 0.3882 | 0.3842 |
| topics | purego | 12 | 7.44× | 6.47× | 3270 | 2998 | 0.4495 | 0.4907 |
| wide | purego | 12 | 15.73× | 13.01× | 1538 | 1286 | 0.4195 | 0.4557 |

On one native worker all-feature forest fitting improved 1.31–2.47×
over the prior implementation. For allWide the external run measured
8.31 ms dense and 7.90 ms CSR for GoAI, versus 69.66 ms dense and
25.94 ms CSC for scikit-learn. Scikit-learn had lower held-out
error for each of the four all-feature cases. GoAI predictions
were unchanged.

## Standalone regression tree

The shared exact evaluator also affects standalone CSR trees.
Times are median milliseconds for native builds from the paired
logs above. The external ratios use separate Go and scikit-learn
runs at [one worker](fatree1.csv) and [twelve workers](fatree12.csv).

| Case | Workers | Prior CSR | New CSR | Ratio | sklearn CSC / GoAI CSR |
|---|---:|---:|---:|---:|---:|
| narrow | 1 | 2.946 | 2.848 | 1.03× | 4.20× |
| topics | 1 | 4.405 | 4.254 | 1.04× | 4.41× |
| wide | 1 | 1.981 | 1.973 | 1.00× | 4.51× |
| quantized | 1 | 4.759 | 4.553 | 1.05× | 2.75× |
| noisy | 1 | 1.398 | 1.281 | 1.09× | 3.71× |
| offset | 1 | 4.375 | 2.048 | 2.14× | 1.18× |
| control | 1 | 3.148 | 3.067 | 1.03× | 9.95× |
| narrow | 12 | 2.232 | 2.129 | 1.05× | 5.35× |
| topics | 12 | 3.490 | 3.353 | 1.04× | 5.76× |
| wide | 12 | 1.807 | 1.733 | 1.04× | 5.01× |
| quantized | 12 | 4.129 | 4.123 | 1.00× | 3.14× |
| noisy | 12 | 1.130 | 1.069 | 1.06× | 4.40× |
| offset | 12 | 4.158 | 1.925 | 2.16× | 1.27× |
| control | 12 | 2.387 | 2.364 | 1.01× | 13.00× |

## Verification

The [worker tests](../../../../../classic/forest_reg_bootstrap_test.go)
alternate reverse order, empty rows, repeated subsets and random
draws on a single worker. They cover tied values, explicit positive
and negative zero, and signed zeros dropped by dense compression.
The comparison checks the full serialized forest and held-out
predictions against the prior dense build for both input formats,
eleven fixtures, both builds and both worker limits. Direct file
comparisons also cover seven standalone CSR tree fixtures.

| Build | Workers | Go samples | External |
|---|---:|---|---|
| Native | 1 | [log](fa-p1.txt) | [CSV](fa-ext1.csv) |
| Native | 12 | [log](fa-p12.txt) | [CSV](fa-ext12.csv) |
| Pure Go | 1 | [log](fapurego-p1.txt) | [CSV](fapurego-ext1.csv) |
| Pure Go | 12 | [log](fapurego-p12.txt) | [CSV](fapurego-ext12.csv) |

## Reproduction

Run at the repository root with the Python packages above and
threadpoolctl installed. Use the same fixture definitions on the
prior checkout for both timings and output comparisons.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" 50f5d8ccb
cp classic/forest_reg_sparse_workload_test.go "$tmp/prior/classic/"
for tag in '' purego;do
 (cd "$tmp/prior" && go test -tags="$tag" -c ./classic -o "$tmp/fabase$tag.test")
 go test -tags="$tag" -c ./classic -o "$tmp/fanew$tag.test"
done
git -C "$tmp/prior" restore classic/forest_reg_sparse_workload_test.go
git worktree remove "$tmp/prior"
mkdir -p $tmp/faold $tmp/faout
for suite in SparseRegForest CSRRegForest CSRRegTree;do
 for tag in '' purego;do
  GOAI_REG_TREE=$tmp/faold GOAI_REG_FOREST=$tmp/faold $tmp/fabase$tag.test -test.run "^TestExport$suite$"
  GOAI_REG_TREE=$tmp/faout GOAI_REG_FOREST=$tmp/faout $tmp/fanew$tag.test -test.run "^TestExport$suite$"
  diff -qr $tmp/faold $tmp/faout
 done
done
for tag in '' purego;do
 go test -tags="$tag" ./classic -run 'RegForestSparse|ForestSparse|RegressionTreeSparse|RandomForestRegressor'
 for p in 1 12;do
  for phase in base new new base base new;do
   echo $phase
   GOMAXPROCS=$p $tmp/fa$phase$tag.test -test.run '^$' -test.bench '^Benchmark(SparseRegForest|CSRRegForest|RegForestQueryCSR|CSRRegTree)$' -test.benchmem -test.benchtime 120ms
  done >$tmp/fa$tag-p$p.txt
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/cart_sparse_compare.py $tmp/fabase$tag.test $tmp/fanew$tag.test --regression --forest --workers $p --rounds 3 >$tmp/fa$tag-ext$p.csv
 done
done
for p in 1 12;do
 VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/cart_sparse_compare.py $tmp/fabase.test $tmp/fanew.test --regression --workers $p --rounds 3 >$tmp/fatree$p.csv
done
```
