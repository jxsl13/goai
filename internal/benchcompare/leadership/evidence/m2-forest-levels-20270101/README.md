# Shallow random forest prediction on distinct rows

Apple M2 Pro, Go 1.27.5 darwin/arm64, NumPy 2.5.1 and scikit-learn
1.9.0. Each [fixture](../../../../../classic/forest_batch_workload_test.go)
has 1024 training rows and 1024 distinct held-out rows of 16 features.
The data generator adds 1.5 to a class-dependent Gaussian coordinate.
Regression targets are 2x₀ + x₁x₂ plus Gaussian noise with standard
deviation 0.1. Both libraries use bootstrap sampling, seed 17 and
four features per split for classification or five for regression.

| Case | Trees | Depth limit | Classes |
|---|---:|---:|---:|
| stumps | 100 | 1 | 2 |
| two | 100 | 2 | 2 |
| three | 67 | 3 | 5 |
| shallow | 100 | 4 | 2 |
| tail | 137 | 5 | 7 |
| six | 97 | 6 | 2 |
| mixed | 48 | 8 | 2 |
| many | 100 | 8 | 17 |
| few | 10 | 8 | 4 |
| deep | 100 | unlimited | 2 |

## Layout and storage

Eligible forests store levels consecutively within each tree. A left
or right split appends a bit to the path, selecting a position in the
next level. Replicating early leaves through the last level gives a
fixed number of steps. Original relative offsets remain valid for
the existing traversal used for fewer than four rows. Regression
accumulates in tree order. Binary classification sums the number
of positive votes. In both binary and multiclass voting, ties select
the lowest label.

The native ARM64 routine handles four query rows together at depths
one through six. Pure Go uses direct indexing through depth three.
Forests above 4096 trees, classifiers outside two through 64 classes,
and forests requiring more than 50% extra nodes retain their previous
layout. During fitting, level packing replaces the final concatenation.
Prediction timings exclude fitting and packing.

The [original](before-1.txt) and [updated](after-1.txt) native node counts
measure retained storage, with 16 bytes per node. The depth-six classifier
kept its original layout. The depth-six regressor grew from 9145 to
12319 nodes, a 34.7% increase. The stumps used 300 nodes in both
builds. Allocation counts in the benchmark logs measure per-call
allocation separately.

## Paired prediction timings

Time per 1024-row batch is the median of three interleaved 140 ms
samples. Ratios divide the median at 8048e649d by the new median
at matching worker limits and build tags. Logs cover [native one](paired-1.txt),
[native twelve](paired-12.txt), [pure Go one](pairedpurego-1.txt)
and [pure Go twelve](pairedpurego-12.txt).

| Case | Workers | Before µs | After µs | Speedup | Portable before µs | Portable after µs | Portable speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| three/cls | 1 | 405.83 | 196.98 | 2.06× | 504.35 | 338.10 | 1.49× |
| three/reg | 1 | 340.82 | 131.57 | 2.59× | 417.04 | 229.44 | 1.82× |
| six/cls | 1 | 573.14 | 539.94 | 1.06× | 734.15 | 791.13 | 0.93× |
| six/reg | 1 | 736.31 | 572.12 | 1.29× | 910.29 | 911.04 | 1.00× |
| stumps/cls | 1 | 351.22 | 41.76 | 8.41× | 331.47 | 181.13 | 1.83× |
| stumps/reg | 1 | 321.53 | 38.45 | 8.36× | 384.90 | 162.61 | 2.37× |
| two/cls | 1 | 621.28 | 93.47 | 6.65× | 594.18 | 227.13 | 2.62× |
| two/reg | 1 | 453.95 | 91.48 | 4.96× | 492.42 | 220.03 | 2.24× |
| shallow/cls | 1 | 469.04 | 245.49 | 1.91× | 593.05 | 596.10 | 0.99× |
| shallow/reg | 1 | 557.76 | 241.30 | 2.31× | 708.83 | 708.15 | 1.00× |
| mixed/cls | 1 | 453.04 | 440.12 | 1.03× | 584.55 | 582.23 | 1.00× |
| mixed/reg | 1 | 459.05 | 455.54 | 1.01× | 599.87 | 593.13 | 1.01× |
| deep/cls | 1 | 974.53 | 1153.62 | 0.84× | 1165.58 | 1166.57 | 1.00× |
| deep/reg | 1 | 1506.60 | 1563.57 | 0.96× | 1897.52 | 1886.94 | 1.01× |
| many/cls | 1 | 911.25 | 947.69 | 0.96× | 1227.57 | 1230.22 | 1.00× |
| many/reg | 1 | 898.52 | 923.80 | 0.97× | 1176.26 | 1241.07 | 0.95× |
| few/cls | 1 | 98.55 | 97.94 | 1.01× | 138.75 | 139.41 | 1.00× |
| few/reg | 1 | 89.62 | 93.68 | 0.96× | 137.64 | 137.99 | 1.00× |
| tail/cls | 1 | 926.50 | 605.71 | 1.53× | 1208.43 | 1212.38 | 1.00× |
| tail/reg | 1 | 883.75 | 698.08 | 1.27× | 1142.54 | 1148.20 | 1.00× |
| three/cls | 12 | 139.16 | 48.67 | 2.86× | 109.22 | 87.45 | 1.25× |
| three/reg | 12 | 111.34 | 40.00 | 2.78× | 96.34 | 71.43 | 1.35× |
| six/cls | 12 | 170.08 | 111.59 | 1.52× | 160.45 | 161.32 | 0.99× |
| six/reg | 12 | 151.69 | 111.88 | 1.36× | 188.01 | 187.66 | 1.00× |
| stumps/cls | 12 | 88.58 | 26.43 | 3.35× | 83.05 | 51.58 | 1.61× |
| stumps/reg | 12 | 89.70 | 32.73 | 2.74× | 92.29 | 50.66 | 1.82× |
| two/cls | 12 | 148.01 | 37.92 | 3.90× | 121.12 | 67.94 | 1.78× |
| two/reg | 12 | 119.90 | 37.68 | 3.18× | 108.20 | 67.32 | 1.61× |
| shallow/cls | 12 | 132.21 | 63.64 | 2.08× | 126.13 | 131.05 | 0.96× |
| shallow/reg | 12 | 154.41 | 62.84 | 2.46× | 150.69 | 152.62 | 0.99× |
| mixed/cls | 12 | 98.19 | 94.91 | 1.03× | 124.75 | 124.31 | 1.00× |
| mixed/reg | 12 | 99.32 | 96.33 | 1.03× | 125.52 | 126.64 | 0.99× |
| deep/cls | 12 | 183.37 | 175.76 | 1.04× | 216.28 | 217.40 | 0.99× |
| deep/reg | 12 | 249.33 | 259.46 | 0.96× | 304.47 | 305.42 | 1.00× |
| many/cls | 12 | 178.94 | 184.06 | 0.97× | 224.82 | 225.65 | 1.00× |
| many/reg | 12 | 169.38 | 182.01 | 0.93× | 219.83 | 220.70 | 1.00× |
| few/cls | 12 | 40.84 | 41.26 | 0.99× | 51.09 | 52.48 | 0.97× |
| few/reg | 12 | 47.17 | 43.48 | 1.09× | 57.42 | 57.38 | 1.00× |
| tail/cls | 12 | 190.99 | 127.42 | 1.50× | 222.46 | 223.08 | 1.00× |
| tail/reg | 12 | 183.69 | 108.39 | 1.69× | 214.53 | 215.59 | 1.00× |

## Short requests

The suffix is the number of held-out rows. Times are native serial
medians over three interleaved 120 ms samples per build. The [raw
[raw measurements](latency.txt) also include allocation counts.

| Case | Before µs | After µs | Speedup |
|---|---:|---:|---:|
| three/cls1 | 0.395 | 0.388 | 1.02× |
| three/reg1 | 0.340 | 0.343 | 0.99× |
| three/cls3 | 1.185 | 1.161 | 1.02× |
| three/reg3 | 1.001 | 1.002 | 1.00× |
| three/cls16 | 6.175 | 2.494 | 2.48× |
| three/reg16 | 5.269 | 1.786 | 2.95× |
| six/cls1 | 0.507 | 0.505 | 1.00× |
| six/reg1 | 0.700 | 0.667 | 1.05× |
| six/cls3 | 1.726 | 1.663 | 1.04× |
| six/reg3 | 1.998 | 2.019 | 0.99× |
| six/cls16 | 8.542 | 8.632 | 0.99× |
| six/reg16 | 10.811 | 9.189 | 1.18× |
| stumps/cls1 | 0.149 | 0.149 | 1.00× |
| stumps/reg1 | 0.330 | 0.336 | 0.98× |
| stumps/cls3 | 0.492 | 0.500 | 0.98× |
| stumps/reg3 | 0.955 | 0.958 | 1.00× |
| stumps/cls16 | 2.518 | 0.693 | 3.63× |
| stumps/reg16 | 5.036 | 0.635 | 7.93× |
| two/cls1 | 0.202 | 0.203 | 1.00× |
| two/reg1 | 0.409 | 0.403 | 1.01× |
| two/cls3 | 0.671 | 0.663 | 1.01× |
| two/reg3 | 1.188 | 1.195 | 0.99× |
| two/cls16 | 3.376 | 1.545 | 2.19× |
| two/reg16 | 6.310 | 1.498 | 4.21× |
| shallow/cls1 | 0.424 | 0.426 | 1.00× |
| shallow/reg1 | 0.553 | 0.559 | 0.99× |
| shallow/cls3 | 1.224 | 1.234 | 0.99× |
| shallow/reg3 | 1.619 | 1.600 | 1.01× |
| shallow/cls16 | 7.023 | 3.881 | 1.81× |
| shallow/reg16 | 8.562 | 3.885 | 2.20× |
| tail/cls1 | 0.976 | 0.981 | 0.99× |
| tail/reg1 | 0.898 | 0.901 | 1.00× |
| tail/cls3 | 2.774 | 2.804 | 0.99× |
| tail/reg3 | 2.673 | 2.662 | 1.00× |
| tail/cls16 | 14.629 | 9.417 | 1.55× |
| tail/reg16 | 14.189 | 8.149 | 1.74× |

## External controls

The [driver](../../../forest_levels_compare.py) measures five 100 ms
Go samples and seven Python calls after warm-up. GOMAXPROCS sets
Go concurrency. VECLIB_MAXIMUM_THREADS, OMP_NUM_THREADS, threadpoolctl
and n_jobs set the Python limits. Each fit is outside prediction timing.
The ratio uses the faster scikit-learn median at one or matching workers.
See the [one-worker](compare-1.csv) and [twelve-worker](compare-12.csv)
data for prediction timings and quality scores.

The models are trained independently. GoAI votes for hard labels
and scikit-learn averages probabilities. Bootstrap draws and split
selection may also differ. Scores are accuracy for classification
and R² for regression. Higher is better.

| Case | Workers | GoAI µs | sklearn one µs | sklearn matched µs | Ratio | GoAI score | sklearn score |
|---|---:|---:|---:|---:|---:|---:|---:|
| deep/cls | 1 | 948.892 | 7230.833 | 7230.833 | 7.62× | 0.8525 | 0.8662 |
| deep/reg | 1 | 1477.153 | 11468.791 | 11468.791 | 7.76× | 0.8886 | 0.8886 |
| few/cls | 1 | 95.801 | 755.917 | 755.917 | 7.89× | 0.6748 | 0.6670 |
| few/reg | 1 | 88.145 | 705.459 | 705.459 | 8.00× | 0.6938 | 0.7163 |
| many/cls | 1 | 909.580 | 5474.542 | 5474.542 | 6.02× | 0.3379 | 0.3496 |
| many/reg | 1 | 884.798 | 6381.833 | 6381.833 | 7.21× | 0.7647 | 0.7753 |
| mixed/cls | 1 | 427.802 | 3145.916 | 3145.916 | 7.35× | 0.8584 | 0.8623 |
| mixed/reg | 1 | 449.495 | 3681.292 | 3681.292 | 8.19× | 0.8498 | 0.8558 |
| shallow/cls | 1 | 248.358 | 4594.125 | 4594.125 | 18.50× | 0.8662 | 0.8672 |
| shallow/reg | 1 | 248.938 | 4601.042 | 4601.042 | 18.48× | 0.7017 | 0.7107 |
| six/cls | 1 | 557.833 | 5359.083 | 5359.083 | 9.61× | 0.8691 | 0.8701 |
| six/reg | 1 | 573.201 | 5493.667 | 5493.667 | 9.58× | 0.8209 | 0.8161 |
| stumps/cls | 1 | 41.448 | 3222.584 | 3222.584 | 77.75× | 0.8330 | 0.8330 |
| stumps/reg | 1 | 38.690 | 3153.917 | 3153.917 | 81.52× | 0.3246 | 0.3197 |
| tail/cls | 1 | 573.423 | 6930.500 | 6930.500 | 12.09× | 0.5322 | 0.5391 |
| tail/reg | 1 | 486.272 | 6775.042 | 6775.042 | 13.93× | 0.6821 | 0.6565 |
| three/cls | 1 | 165.027 | 2934.000 | 2934.000 | 17.78× | 0.5752 | 0.5869 |
| three/reg | 1 | 113.605 | 2811.166 | 2811.166 | 24.75× | 0.5871 | 0.5943 |
| two/cls | 1 | 96.134 | 3671.208 | 3671.208 | 38.19× | 0.8418 | 0.8447 |
| two/reg | 1 | 92.497 | 3654.459 | 3654.459 | 39.51× | 0.5102 | 0.5177 |
| deep/cls | 12 | 176.471 | 7237.958 | 16200.959 | 41.01× | 0.8525 | 0.8662 |
| deep/reg | 12 | 238.795 | 10610.083 | 15824.291 | 44.43× | 0.8886 | 0.8886 |
| few/cls | 12 | 40.122 | 812.958 | 16227.208 | 20.26× | 0.6748 | 0.6670 |
| few/reg | 12 | 42.449 | 934.042 | 16352.667 | 22.00× | 0.6938 | 0.7163 |
| many/cls | 12 | 184.616 | 5321.958 | 15496.834 | 28.83× | 0.3379 | 0.3496 |
| many/reg | 12 | 181.636 | 6395.708 | 14833.875 | 35.21× | 0.7647 | 0.7753 |
| mixed/cls | 12 | 93.972 | 3155.750 | 16198.209 | 33.58× | 0.8584 | 0.8623 |
| mixed/reg | 12 | 96.545 | 3402.167 | 12051.792 | 35.24× | 0.8498 | 0.8558 |
| shallow/cls | 12 | 63.108 | 4611.583 | 15151.167 | 73.07× | 0.8662 | 0.8672 |
| shallow/reg | 12 | 62.296 | 4639.958 | 16143.458 | 74.48× | 0.7017 | 0.7107 |
| six/cls | 12 | 114.850 | 5365.916 | 15902.459 | 46.72× | 0.8691 | 0.8701 |
| six/reg | 12 | 110.733 | 5511.333 | 14722.000 | 49.77× | 0.8209 | 0.8161 |
| stumps/cls | 12 | 25.931 | 3232.792 | 15630.000 | 124.67× | 0.8330 | 0.8330 |
| stumps/reg | 12 | 25.149 | 3169.750 | 14584.250 | 126.04× | 0.3246 | 0.3197 |
| tail/cls | 12 | 116.701 | 6972.416 | 16225.291 | 59.75× | 0.5322 | 0.5391 |
| tail/reg | 12 | 102.867 | 6836.834 | 16097.584 | 66.46× | 0.6821 | 0.6565 |
| three/cls | 12 | 49.769 | 2837.083 | 13540.708 | 57.01× | 0.5752 | 0.5869 |
| three/reg | 12 | 40.728 | 2806.583 | 13998.667 | 68.91× | 0.5871 | 0.5943 |
| two/cls | 12 | 37.230 | 3684.375 | 16115.542 | 98.96× | 0.8418 | 0.8447 |
| two/reg | 12 | 36.940 | 3673.167 | 16121.834 | 99.44× | 0.5102 | 0.5177 |

## Correctness and repeat measurements

All 20 prediction arrays matched 8048e649d byte for byte with native
and pure Go builds at both worker limits. Independent tree-walk tests
include unbalanced trees, 64 classes, tied thresholds, nonfinite
coordinates and partial batches.

Stump classification improved 8.41× on one worker. The depth-four
classifier was 1.91× faster and scored 86.62% versus 86.72% for
scikit-learn. The unrestricted classifier took 1.154 ms versus
0.975 ms previously in the short serial comparison. It retained its
original layout and traversal. In a [longer repeat](repeat.txt)
using five interleaved 400 ms samples at one worker, the difference
was about 1%. Results vary on a shared machine.

| Case | Before µs | After µs | Speedup |
|---|---:|---:|---:|
| six/cls | 522.68 | 523.25 | 1.00× |
| six/reg | 662.59 | 541.93 | 1.22× |
| stumps/cls | 326.58 | 39.38 | 8.29× |
| stumps/reg | 305.59 | 36.99 | 8.26× |
| deep/cls | 912.16 | 922.18 | 0.99× |
| deep/reg | 1423.54 | 1424.70 | 1.00× |
| tail/cls | 910.02 | 577.02 | 1.58× |
| tail/reg | 869.14 | 485.12 | 1.79× |

## Reproduction

Run at repository root with scikit-learn, NumPy and threadpoolctl installed.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 8048e649d
cp classic/forest_batch_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o "$tmp/after$tag.test"
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_FOREST_BATCH=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportForestBatch$' -test.v >$tmp/$phase$tag-$w.txt
  done
  diff -qr "$tmp/before" "$tmp/after"
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkForestBatch$' -test.benchmem -test.benchtime=140ms
  done >$tmp/paired$tag-$w.txt
 done
done
for phase in before after after before before after;do
 echo "$phase"
 GOMAXPROCS=1 $tmp/$phase.test -test.run '^$' -test.bench '^BenchmarkForestLatency$' -test.benchtime 120ms -test.benchmem
done >$tmp/latency.txt
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w OMP_NUM_THREADS=$w python3 internal/benchcompare/forest_levels_compare.py "$tmp/after.test" --workers "$w" >$tmp/compare-$w.csv
done
for phase in before after after before before after after before before after;do
 echo "$phase"
 GOMAXPROCS=1 $tmp/$phase.test -test.run '^$' -test.bench '^BenchmarkForestBatch$/(deep|six|tail|stumps)$' -test.benchtime 400ms -test.benchmem
done >$tmp/repeat.txt
rm "$tmp/base/classic/forest_batch_workload_test.go"
git worktree remove "$tmp/base"
```
