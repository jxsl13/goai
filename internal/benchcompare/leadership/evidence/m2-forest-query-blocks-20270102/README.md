# Sparse forest query routing

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
NumPy 2.5.1 and SciPy 1.18.0. The [classification](../../../../../classic/forest_sparse_workload_test.go)
and [regression](../../../../../classic/forest_reg_sparse_workload_test.go)
fixtures hold out 1024 rows per case. Classifiers use majority
voting or the [soft voting option](../../../../../classic/forest_soft.go).

## Method

One bit per query row indicates which rows store a value in each
feature. At a split, missing entries take the branch for zero as
a group. Stored entries use a row-local offset into the original
CSR data. The active branch masks are disjoint, so a 64-row block
needs at most 64 stack entries even on deeper trees.

Trees still contribute in their original order. A pure class leaf
adds one vote to its assigned rows. A mixed leaf shares one load
of each class probability across those rows. Regression adds each
leaf value to the corresponding rows before dividing by tree count.

Dispatch considers batch size, feature count, density, tree count,
class count and average tree size. Small or dense batches retain
the prior paths. Scratch is pooled per worker and holds no input
references. At the 4096-feature and 64-class limits it can retain
512 KiB of offsets, 32 KiB of masks and 32 KiB of votes per entry.

## Paired Go measurements

Timings in microseconds cover a complete PredictCSR call including
validation and output. Ratios divide prior (96efeddba) by new.
Medians use three interleaved 120 ms samples per binary. Bytes per
call exclude retained buffers after warm-up. Worker limits set
GOMAXPROCS. Fit times in the logs are outside the prediction samples.

| Case | Model | Build | Workers | Prior µs | New µs | Ratio | Prior B | New B |
|---|---|---|---:|---:|---:|---:|---:|---:|
| topics | majority | native | 1 | 276.8 | 276.8 | 1.00× | 9232 | 9312 |
| wide | majority | native | 1 | 297.8 | 79.3 | 3.76× | 9232 | 8464 |
| signed | majority | native | 1 | 170.8 | 171.0 | 1.00× | 9232 | 9312 |
| entropy | majority | native | 1 | 183.2 | 158.1 | 1.16× | 9232 | 8464 |
| quantized | majority | native | 1 | 273.6 | 243.7 | 1.12× | 9232 | 8464 |
| noisy | majority | native | 1 | 226.6 | 148.3 | 1.53× | 9232 | 8464 |
| all | majority | native | 1 | 80.8 | 46.3 | 1.75× | 9392 | 8464 |
| control | majority | native | 1 | 172.4 | 166.8 | 1.03× | 35536 | 35536 |
| narrow | regression | native | 1 | 118.4 | 118.2 | 1.00× | 9216 | 9296 |
| topics | regression | native | 1 | 113.8 | 114.2 | 1.00× | 9216 | 9296 |
| wide | regression | native | 1 | 104.7 | 89.2 | 1.17× | 9216 | 8464 |
| quantized | regression | native | 1 | 119.2 | 119.2 | 1.00× | 9216 | 9296 |
| noisy | regression | native | 1 | 117.5 | 37.7 | 3.11× | 9216 | 8464 |
| offset | regression | native | 1 | 60.9 | 45.2 | 1.35× | 9216 | 8464 |
| all | regression | native | 1 | 63.5 | 63.5 | 1.00× | 9216 | 9296 |
| control | regression | native | 1 | 170.9 | 171.8 | 0.99× | 9216 | 9296 |
| allQuantized | regression | native | 1 | 63.9 | 63.4 | 1.01× | 9216 | 9296 |
| allOffset | regression | native | 1 | 63.4 | 63.2 | 1.00× | 9216 | 9296 |
| allWide | regression | native | 1 | 91.4 | 90.8 | 1.01× | 9216 | 9296 |
| topics | soft | native | 1 | 539.8 | 445.3 | 1.21× | 9479 | 8586 |
| wide | soft | native | 1 | 429.3 | 117.4 | 3.66× | 10017 | 8586 |
| signed | soft | native | 1 | 283.7 | 284.0 | 1.00× | 9297 | 9377 |
| entropy | soft | native | 1 | 356.3 | 227.8 | 1.56× | 9394 | 8527 |
| quantized | soft | native | 1 | 461.0 | 301.8 | 1.53× | 9444 | 8542 |
| noisy | soft | native | 1 | 314.6 | 208.5 | 1.51× | 9340 | 8506 |
| all | soft | native | 1 | 267.8 | 46.8 | 5.73× | 8368 | 8471 |
| control | soft | native | 1 | 264.9 | 251.3 | 1.05× | 38608 | 38608 |
| topics | majority | native | 12 | 101.2 | 101.7 | 1.00× | 22088 | 21439 |
| wide | majority | native | 12 | 113.5 | 46.5 | 2.44× | 31023 | 11071 |
| signed | majority | native | 12 | 85.3 | 83.5 | 1.02× | 19575 | 19612 |
| entropy | majority | native | 12 | 85.8 | 68.8 | 1.25× | 21685 | 9218 |
| quantized | majority | native | 12 | 100.1 | 91.2 | 1.10× | 22500 | 9062 |
| noisy | majority | native | 12 | 90.3 | 63.5 | 1.42× | 20967 | 9025 |
| all | majority | native | 12 | 56.1 | 38.1 | 1.47× | 21200 | 8673 |
| control | majority | native | 12 | 132.3 | 126.0 | 1.05× | 35672 | 35673 |
| narrow | regression | native | 12 | 72.8 | 73.0 | 1.00× | 19574 | 19751 |
| topics | regression | native | 12 | 74.3 | 74.5 | 1.00× | 22223 | 22089 |
| wide | regression | native | 12 | 77.0 | 46.7 | 1.65× | 30337 | 11210 |
| quantized | regression | native | 12 | 75.5 | 76.2 | 0.99× | 22486 | 22117 |
| noisy | regression | native | 12 | 74.0 | 34.3 | 2.16× | 20854 | 8719 |
| offset | regression | native | 12 | 49.8 | 36.7 | 1.36× | 19872 | 8698 |
| all | regression | native | 12 | 51.5 | 50.7 | 1.02× | 19929 | 20016 |
| control | regression | native | 12 | 137.2 | 131.0 | 1.05× | 19852 | 19819 |
| allQuantized | regression | native | 12 | 48.8 | 50.4 | 0.97× | 19928 | 19938 |
| allOffset | regression | native | 12 | 51.9 | 52.0 | 1.00× | 19928 | 20013 |
| allWide | regression | native | 12 | 66.1 | 65.9 | 1.00× | 26382 | 26986 |
| topics | soft | native | 12 | 152.1 | 125.7 | 1.21× | 23446 | 9460 |
| wide | soft | native | 12 | 129.6 | 64.3 | 2.02× | 32508 | 11843 |
| signed | soft | native | 12 | 101.6 | 101.3 | 1.00× | 19878 | 19837 |
| entropy | soft | native | 12 | 116.9 | 87.3 | 1.34× | 22649 | 9280 |
| quantized | soft | native | 12 | 153.8 | 104.3 | 1.47× | 22264 | 9301 |
| noisy | soft | native | 12 | 108.3 | 76.6 | 1.41× | 21368 | 9040 |
| all | soft | native | 12 | 97.1 | 38.4 | 2.53× | 8912 | 8638 |
| control | soft | native | 12 | 147.5 | 140.9 | 1.05× | 35673 | 35673 |
| topics | majority | purego | 1 | 693.5 | 316.3 | 2.19× | 9232 | 8464 |
| wide | majority | purego | 1 | 542.7 | 78.0 | 6.96× | 9232 | 8464 |
| signed | majority | purego | 1 | 487.3 | 257.0 | 1.90× | 9232 | 8464 |
| entropy | majority | purego | 1 | 488.0 | 154.1 | 3.17× | 9232 | 8464 |
| quantized | majority | purego | 1 | 669.4 | 246.5 | 2.72× | 9232 | 8464 |
| noisy | majority | purego | 1 | 650.3 | 150.4 | 4.32× | 9232 | 8464 |
| all | majority | purego | 1 | 83.5 | 49.2 | 1.70× | 9392 | 8464 |
| control | majority | purego | 1 | 294.0 | 293.3 | 1.00× | 38608 | 38608 |
| narrow | regression | purego | 1 | 308.3 | 307.7 | 1.00× | 9216 | 9296 |
| topics | regression | purego | 1 | 276.9 | 276.4 | 1.00× | 9216 | 9296 |
| wide | regression | purego | 1 | 202.4 | 95.2 | 2.13× | 9216 | 8464 |
| quantized | regression | purego | 1 | 282.6 | 284.6 | 0.99× | 9216 | 9296 |
| noisy | regression | purego | 1 | 306.7 | 41.4 | 7.41× | 9216 | 8464 |
| offset | regression | purego | 1 | 141.5 | 55.9 | 2.53× | 9216 | 8464 |
| all | regression | purego | 1 | 143.3 | 143.8 | 1.00× | 9216 | 9296 |
| control | regression | purego | 1 | 259.3 | 258.7 | 1.00× | 9216 | 9296 |
| allQuantized | regression | purego | 1 | 143.4 | 141.7 | 1.01× | 9216 | 9296 |
| allOffset | regression | purego | 1 | 143.3 | 142.8 | 1.00× | 9216 | 9296 |
| allWide | regression | purego | 1 | 203.8 | 206.3 | 0.99× | 9216 | 9296 |
| topics | soft | purego | 1 | 977.2 | 427.5 | 2.29× | 9681 | 8585 |
| wide | soft | purego | 1 | 651.1 | 118.8 | 5.48× | 10424 | 8591 |
| signed | soft | purego | 1 | 553.3 | 296.0 | 1.87× | 9359 | 8504 |
| entropy | soft | purego | 1 | 625.6 | 230.1 | 2.72× | 9518 | 8531 |
| quantized | soft | purego | 1 | 873.9 | 290.3 | 3.01× | 9632 | 8540 |
| noisy | soft | purego | 1 | 693.3 | 218.4 | 3.17× | 9470 | 8506 |
| all | soft | purego | 1 | 272.7 | 49.3 | 5.53× | 8368 | 8472 |
| control | soft | purego | 1 | 389.8 | 379.6 | 1.03× | 38608 | 38608 |
| topics | majority | purego | 12 | 184.2 | 104.2 | 1.77× | 22630 | 9186 |
| wide | majority | purego | 12 | 147.6 | 45.8 | 3.23× | 33611 | 11354 |
| signed | majority | purego | 12 | 137.2 | 88.2 | 1.55× | 20164 | 8818 |
| entropy | majority | purego | 12 | 133.4 | 68.0 | 1.96× | 22169 | 9033 |
| quantized | majority | purego | 12 | 176.3 | 86.5 | 2.04× | 22951 | 9117 |
| noisy | majority | purego | 12 | 169.5 | 61.8 | 2.74× | 21660 | 8869 |
| all | majority | purego | 12 | 56.9 | 38.3 | 1.49× | 21200 | 8675 |
| control | majority | purego | 12 | 155.6 | 155.7 | 1.00× | 35673 | 35673 |
| narrow | regression | purego | 12 | 103.8 | 104.0 | 1.00× | 19767 | 19882 |
| topics | regression | purego | 12 | 100.0 | 99.9 | 1.00× | 23067 | 23512 |
| wide | regression | purego | 12 | 94.2 | 49.7 | 1.89× | 34694 | 11030 |
| quantized | regression | purego | 12 | 102.1 | 101.2 | 1.01× | 23803 | 23284 |
| noisy | regression | purego | 12 | 104.8 | 35.2 | 2.97× | 21462 | 8772 |
| offset | regression | purego | 12 | 73.4 | 37.8 | 1.94× | 20275 | 8677 |
| all | regression | purego | 12 | 74.8 | 74.8 | 1.00× | 20197 | 20371 |
| control | regression | purego | 12 | 150.0 | 149.5 | 1.00× | 19979 | 19809 |
| allQuantized | regression | purego | 12 | 72.9 | 72.4 | 1.01× | 20162 | 20327 |
| allOffset | regression | purego | 12 | 75.0 | 74.8 | 1.00× | 20207 | 20562 |
| allWide | regression | purego | 12 | 93.8 | 93.3 | 1.00× | 28210 | 30535 |
| topics | soft | purego | 12 | 246.4 | 124.3 | 1.98× | 22229 | 9453 |
| wide | soft | purego | 12 | 183.5 | 63.3 | 2.90× | 35431 | 12011 |
| signed | soft | purego | 12 | 149.9 | 100.5 | 1.49× | 20253 | 8897 |
| entropy | soft | purego | 12 | 165.7 | 86.9 | 1.91× | 21707 | 9282 |
| quantized | soft | purego | 12 | 228.0 | 101.9 | 2.24× | 22346 | 9317 |
| noisy | soft | purego | 12 | 182.0 | 76.7 | 2.37× | 20930 | 8976 |
| all | soft | purego | 12 | 94.0 | 39.0 | 2.41× | 8912 | 8678 |
| control | soft | purego | 12 | 171.9 | 170.6 | 1.01× | 35673 | 35672 |

## External controls

The [driver](../../../forest_sparse_predict.py) uses the same held-out
observations with prepared CSR queries. Forests are fitted outside the
timer with matching depth, tree count, candidate count and criterion
at seed 17. Scikit-learn uses float32 features, GoAI uses float64.
The libraries use different bootstrap streams. Classification compares
probability averaging and reports accuracy. Regression reports root
mean squared error. The two fitted forests need not agree.

Each ratio divides scikit-learn time by native GoAI time. Python
measurements use seven calls after warm-up with n_jobs and native
thread limits equal to the worker count. Parallel dispatch can
dominate short calls. Compare both worker counts. See the
[external log](fzext.csv) and [soft vote accuracy](fznew.csv) for raw results.

| Case | Model | Workers | GoAI µs | sklearn µs | Ratio | Go quality | sklearn quality |
|---|---|---:|---:|---:|---:|---:|---:|
| all | soft | 1 | 46.8 | 500.6 | 10.71× | 0.9658 | 0.9697 |
| all | soft | 12 | 38.4 | 16249.0 | 422.74× | 0.9658 | 0.9697 |
| control | soft | 1 | 251.3 | 1499.8 | 5.97× | 0.8105 | 0.8242 |
| control | soft | 12 | 140.9 | 16505.2 | 117.15× | 0.8105 | 0.8242 |
| entropy | soft | 1 | 227.8 | 1455.2 | 6.39× | 0.9775 | 0.9863 |
| entropy | soft | 12 | 87.3 | 16525.8 | 189.22× | 0.9775 | 0.9863 |
| noisy | soft | 1 | 208.5 | 1576.7 | 7.56× | 0.3047 | 0.3125 |
| noisy | soft | 12 | 76.6 | 16948.6 | 221.20× | 0.3047 | 0.3125 |
| quantized | soft | 1 | 301.8 | 2127.3 | 7.05× | 0.9775 | 0.9795 |
| quantized | soft | 12 | 104.3 | 16838.6 | 161.43× | 0.9775 | 0.9795 |
| signed | soft | 1 | 284.0 | 1637.7 | 5.77× | 0.9424 | 0.9502 |
| signed | soft | 12 | 101.3 | 16573.6 | 163.59× | 0.9424 | 0.9502 |
| topics | soft | 1 | 445.3 | 1966.7 | 4.42× | 0.9756 | 0.9746 |
| topics | soft | 12 | 125.7 | 16702.8 | 132.91× | 0.9756 | 0.9746 |
| wide | soft | 1 | 117.4 | 1384.4 | 11.79× | 0.9971 | 0.9971 |
| wide | soft | 12 | 64.3 | 15051.6 | 234.01× | 0.9971 | 0.9971 |
| all | regression | 1 | 63.5 | 532.1 | 8.38× | 0.4205 | 0.3987 |
| all | regression | 12 | 50.7 | 16136.0 | 318.01× | 0.4205 | 0.3987 |
| allOffset | regression | 1 | 63.2 | 673.4 | 10.65× | 0.4170 | 0.3912 |
| allOffset | regression | 12 | 52.0 | 16256.0 | 312.78× | 0.4170 | 0.3912 |
| allQuantized | regression | 1 | 63.4 | 761.2 | 12.01× | 0.4179 | 0.3993 |
| allQuantized | regression | 12 | 50.4 | 16449.2 | 326.06× | 0.4179 | 0.3993 |
| allWide | regression | 1 | 90.8 | 890.7 | 9.81× | 0.3101 | 0.3017 |
| allWide | regression | 12 | 65.9 | 16827.0 | 255.36× | 0.3101 | 0.3017 |
| control | regression | 1 | 171.8 | 870.7 | 5.07× | 1.7782 | 1.6725 |
| control | regression | 12 | 131.0 | 16156.5 | 123.37× | 1.7782 | 1.6725 |
| narrow | regression | 1 | 118.2 | 1288.7 | 10.90× | 0.6346 | 0.5945 |
| narrow | regression | 12 | 73.0 | 16547.0 | 226.70× | 0.6346 | 0.5945 |
| noisy | regression | 1 | 37.7 | 831.8 | 22.04× | 0.3348 | 0.3290 |
| noisy | regression | 12 | 34.3 | 16457.7 | 480.22× | 0.3348 | 0.3290 |
| offset | regression | 1 | 45.2 | 697.5 | 15.44× | 0.6350 | 0.6077 |
| offset | regression | 12 | 36.7 | 16376.4 | 446.64× | 0.6350 | 0.6077 |
| quantized | regression | 1 | 119.2 | 1022.5 | 8.58× | 0.3882 | 0.3842 |
| quantized | regression | 12 | 76.2 | 16658.0 | 218.62× | 0.3882 | 0.3842 |
| topics | regression | 1 | 114.2 | 930.6 | 8.15× | 0.4495 | 0.4907 |
| topics | regression | 12 | 74.5 | 16583.1 | 222.57× | 0.4495 | 0.4907 |
| wide | regression | 1 | 89.2 | 642.1 | 7.20× | 0.4195 | 0.4557 |
| wide | regression | 12 | 46.7 | 16472.4 | 352.53× | 0.4195 | 0.4557 |

On wide with one native worker, soft voting improved 3.66× over
the prior build and was 11.79× faster than scikit-learn at the
same 99.71% held-out accuracy. Majority voting improved 3.76× over
its prior version. Accuracy can differ on other workloads.
Twelve-worker scikit-learn timings include substantial dispatch
cost for these small batches. One-worker comparisons give a more
conservative reference. The slowest paired ratio was 0.97× on
the native twelve-worker allQuantized regression control.

## Verification

The [routing tests](../../../../../classic/forest_zero_test.go)
exercise a tree that peels off one row at a time, partial blocks,
explicit negative zero, large local offsets, negative thresholds
and cancellation-sensitive regression sums. Majority and regression
benchmarks check sparse predictions against dense predictions.
The soft voting export checks every sparse label against its dense
counterpart and compares the five-seed reports with the prior build.

| Build | Workers | Paired samples |
|---|---:|---|
| Native | 1 | [log](fz-p1.txt) |
| Native | 12 | [log](fz-p12.txt) |
| Pure Go | 1 | [log](fzpurego-p1.txt) |
| Pure Go | 12 | [log](fzpurego-p12.txt) |

## Reproduction

Run at the repository root with the Python packages above and
threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" 96efeddba
for tag in '' purego;do
 (cd "$tmp/prior" && go test -tags="$tag" -c ./classic -o "$tmp/fzbase$tag.test")
done
git worktree remove "$tmp/prior"
for tag in '' purego;do
 go test -tags="$tag" ./classic -run 'Forest|CART'
 go test -tags="$tag" -c ./classic -o $tmp/fznew$tag.test
 for p in 1 12;do
  for phase in base new;do
   GOMAXPROCS=$p GOAI_SOFT_FOREST=$tmp/fz$phase.csv $tmp/fz$phase$tag.test -test.run '^TestExportForestSoft$'
  done
  diff $tmp/fzbase.csv $tmp/fznew.csv
  for phase in base new new base base new;do
   echo $phase
   GOMAXPROCS=$p $tmp/fz$phase$tag.test -test.run '^$' -test.bench '^Benchmark(Reg)?ForestQueryCSR$|^BenchmarkForestSoft$' -test.benchmem -test.benchtime 120ms
  done >$tmp/fz$tag-p$p.txt
 done
done
python3 internal/benchcompare/forest_sparse_predict.py "$tmp/fznew.test" >"$tmp/fzext.csv"
```
