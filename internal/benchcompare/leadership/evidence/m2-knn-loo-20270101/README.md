# Leave-one-out k-nearest neighbors

Apple M2 Pro, darwin/arm64, Go 1.27.5, NumPy 2.5.1 and scikit-learn
1.9.0. The [fixtures](../../../../../classic/knn_loo_workload_test.go)
use seeded uniform coordinates. The regression target is sin(7x₀)
plus x₁ − 0.5 when a second coordinate exists. Positive targets
form class one. The repeated case cycles through 64 distinct queries
with matching labels and targets.

| Case | Rows | Features | k | Distance | Weights |
|---|---:|---:|---:|---|---|
| tiny | 32 | 4 | 3 | Euclidean | uniform |
| line | 4096 | 1 | 5 | Euclidean | distance |
| plane | 2048 | 2 | 7 | Manhattan | uniform |
| space | 1024 | 4 | 5 | Euclidean | distance |
| medium | 1024 | 16 | 5 | Euclidean | uniform |
| wide | 1024 | 64 | 5 | Euclidean | distance |
| l1 | 1024 | 33 | 7 | Manhattan | distance |
| repeated | 2048 | 32 | 5 | Euclidean | distance |
| all | 512 | 8 | 511 | Euclidean | uniform |

## Method

The new methods validate every fold using at most one index. Deleting
a row preserves the relative ordering of the remaining training indices,
so each fold can remove its own index from the first k+1 neighbors.
If an earlier duplicate already pushed that row out, the first k remain
valid. Exact duplicate queries can share a ranking. If every query
has enough exact matches, validation can skip the search altogether.

When every other row votes uniformly, the classifier uses the first
two class counts in descending frequency and ascending label order.
The regressor uses a compensated sum with a correction for each
subtraction. That changes rounding relative to distance-ordered
summation. Both methods include feature validation and return one
prediction per input row.

## Go timings

Medians over five 140 ms samples for the new methods. The refit
control uses three 100 ms samples on cases up to 1024 rows, reusing
the input slices while moving the omitted row. It calls Fit and
Predict once per fold in sequence. Each fold may use the worker
budget internally. Ratios divide refit time by native LeaveOneOut
time. Allocation columns refer to native LeaveOneOut.

See [native one](loo-1.txt), [native twelve](loo-12.txt),
[portable one](loopurego-1.txt), [portable twelve](loopurego-12.txt),
[serial refits](refits-1.txt) and [parallel budget refits](refits-12.txt).

| Case | Workers | Native ms | Pure Go ms | Refit ms | Refit / native | Native B/op |
|---|---:|---:|---:|---:|---:|---:|
| tiny/cls | 1 | 0.0083 | 0.0092 | 0.085 | 10.1× | 2136 |
| tiny/reg | 1 | 0.0081 | 0.0089 | 0.087 | 10.7× | 1704 |
| line/cls | 1 | 0.6865 | 0.7789 |  |  | 136718 |
| line/reg | 1 | 0.5824 | 0.6698 |  |  | 103772 |
| plane/cls | 1 | 1.0200 | 1.1212 |  |  | 91516 |
| plane/reg | 1 | 0.9759 | 1.0572 |  |  | 74955 |
| space/cls | 1 | 0.7970 | 0.9181 | 82.863 | 104.0× | 62522 |
| space/reg | 1 | 0.7720 | 0.9111 | 82.821 | 107.3× | 54154 |
| medium/cls | 1 | 1.0591 | 3.4100 | 102.726 | 97.0× | 57938 |
| medium/reg | 1 | 1.0340 | 3.4187 | 58.305 | 56.4× | 49570 |
| wide/cls | 1 | 1.3612 | 9.0573 | 60.693 | 44.6× | 105909 |
| wide/reg | 1 | 1.3303 | 8.7617 | 53.176 | 40.0× | 97541 |
| l1/cls | 1 | 5.3837 | 36.1624 | 67.955 | 12.6× | 58668 |
| l1/reg | 1 | 5.8996 | 28.0021 | 64.231 | 10.9× | 50300 |
| repeated/cls | 1 | 0.1831 | 0.2483 |  |  | 63408 |
| repeated/reg | 1 | 0.1670 | 0.2150 |  |  | 46832 |
| all/cls | 1 | 0.0062 | 0.0101 | 3.018 | 486.5× | 8360 |
| all/reg | 1 | 0.0042 | 0.0065 | 83.987 | 19855.1× | 4200 |
| tiny/cls | 12 | 0.0090 | 0.0082 | 0.057 | 6.4× | 2137 |
| tiny/reg | 12 | 0.0087 | 0.0080 | 0.050 | 5.8× | 1704 |
| line/cls | 12 | 0.4744 | 0.2816 |  |  | 136992 |
| line/reg | 12 | 0.4126 | 0.2392 |  |  | 103970 |
| plane/cls | 12 | 0.4905 | 0.3000 |  |  | 91852 |
| plane/reg | 12 | 0.3518 | 0.2760 |  |  | 75258 |
| space/cls | 12 | 0.2540 | 0.2522 | 38.298 | 150.8× | 62632 |
| space/reg | 12 | 0.2379 | 0.2374 | 37.197 | 156.3× | 54252 |
| medium/cls | 12 | 0.3149 | 0.6075 | 64.428 | 204.6× | 60110 |
| medium/reg | 12 | 0.2967 | 0.5848 | 60.086 | 202.5× | 52108 |
| wide/cls | 12 | 0.3769 | 1.3868 | 69.081 | 183.3× | 111617 |
| wide/reg | 12 | 0.3645 | 1.3602 | 66.518 | 182.5× | 103546 |
| l1/cls | 12 | 0.9250 | 4.0598 | 63.786 | 69.0× | 58785 |
| l1/reg | 12 | 0.9224 | 4.7702 | 60.208 | 65.3× | 50412 |
| repeated/cls | 12 | 0.1739 | 0.1841 |  |  | 63408 |
| repeated/reg | 12 | 0.1511 | 0.1565 |  |  | 46832 |
| all/cls | 12 | 0.0050 | 0.0094 | 2.833 | 570.2× | 8360 |
| all/reg | 12 | 0.0036 | 0.0044 | 89.094 | 24632.1× | 4200 |

## External controls

The [driver](../../../knn_loo_compare.py) measures five 100 ms Go
samples and five Python calls after warm-up. Scikit-learn fits once
and calls predict(None), excluding the indexed observation from its
own neighbors. Both automatic and brute-force algorithms are included.
The all-neighbor cases also time NumPy directly on the targets using
class counts or the sum minus each observation. These formulas skip
feature validation and the NumPy mean uses ordinary summation.

Times include estimator construction and fitting. GOMAXPROCS sets Go
concurrency. VECLIB_MAXIMUM_THREADS, OMP_NUM_THREADS, threadpoolctl
and n_jobs set the Python worker limits. The ratio divides the fastest
reference time by GoAI time. See the [serial](compare-1.csv) and
[parallel](compare-12.csv) CSVs for errors by algorithm.

| Case | Workers | GoAI ms | sklearn auto ms | sklearn brute ms | NumPy direct ms | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| all/cls | 1 | 0.0049 | 20.2115 | 20.2047 | 0.0266 | 5.42× |
| all/reg | 1 | 0.0037 | 16.8830 | 16.8860 | 0.0019 | 0.51× |
| l1/cls | 1 | 5.1652 | 15.8177 | 15.5102 |  | 3.00× |
| l1/reg | 1 | 5.1240 | 15.1788 | 15.1685 |  | 2.96× |
| line/cls | 1 | 0.6898 | 3.2428 | 30.3172 |  | 4.70× |
| line/reg | 1 | 0.5939 | 2.8347 | 29.9425 |  | 4.77× |
| medium/cls | 1 | 1.0747 | 3.3519 | 3.3255 |  | 3.09× |
| medium/reg | 1 | 1.0530 | 2.9378 | 2.9257 |  | 2.78× |
| plane/cls | 1 | 1.0216 | 2.9553 | 17.9670 |  | 2.89× |
| plane/reg | 1 | 0.9852 | 2.4942 | 17.5468 |  | 2.53× |
| repeated/cls | 1 | 0.1736 | 8.6698 | 8.5909 |  | 49.49× |
| repeated/reg | 1 | 0.1503 | 8.3437 | 8.3355 |  | 55.45× |
| space/cls | 1 | 0.8080 | 2.2954 | 3.0738 |  | 2.84× |
| space/reg | 1 | 0.7850 | 2.0590 | 2.8581 |  | 2.62× |
| tiny/cls | 1 | 0.0084 | 0.5211 | 0.3853 |  | 46.02× |
| tiny/reg | 1 | 0.0082 | 0.2500 | 0.1360 |  | 16.60× |
| wide/cls | 1 | 1.3621 | 3.3782 | 3.3685 |  | 2.47× |
| wide/reg | 1 | 1.3301 | 3.1248 | 3.1231 |  | 2.35× |
| all/cls | 12 | 0.0051 | 11.9599 | 11.8783 | 0.0283 | 5.60× |
| all/reg | 12 | 0.0036 | 8.2690 | 8.2661 | 0.0020 | 0.55× |
| l1/cls | 12 | 0.8290 | 7.3966 | 6.7974 |  | 8.20× |
| l1/reg | 12 | 0.8144 | 5.9872 | 6.9878 |  | 7.35× |
| line/cls | 12 | 0.2762 | 17.5854 | 12.4590 |  | 45.10× |
| line/reg | 12 | 0.2324 | 17.0546 | 17.2776 |  | 73.39× |
| medium/cls | 12 | 0.3231 | 3.0556 | 2.7680 |  | 8.57× |
| medium/reg | 12 | 0.3064 | 2.3495 | 2.3838 |  | 7.67× |
| plane/cls | 12 | 0.3089 | 17.2476 | 9.1461 |  | 29.61× |
| plane/reg | 12 | 0.3034 | 16.7314 | 8.2849 |  | 27.31× |
| repeated/cls | 12 | 0.1752 | 7.6741 | 7.5257 |  | 42.95× |
| repeated/reg | 12 | 0.1502 | 6.9180 | 5.8600 |  | 39.02× |
| space/cls | 12 | 0.2601 | 16.7495 | 3.3963 |  | 13.06× |
| space/reg | 12 | 0.2482 | 16.5739 | 2.8263 |  | 11.39× |
| tiny/cls | 12 | 0.0082 | 16.5986 | 0.5491 |  | 67.23× |
| tiny/reg | 12 | 0.0079 | 16.3275 | 0.2634 |  | 33.21× |
| wide/cls | 12 | 0.3764 | 2.5912 | 3.7088 |  | 6.88× |
| wide/reg | 12 | 0.3644 | 3.0392 | 3.1561 |  | 8.34× |

## Checks and limitations

Every label matched direct GoAI refits in [native](check.txt) and
[pure Go](checkpurego.txt) checks across all nine cases. The maximum
regression difference was 2.78e-16 for the all-neighbor mean.
Separate tests cover conflicting duplicate labels, grouping collisions,
underflow, index ties, inverse-distance weighting and invalid inputs.

All labels matched both scikit-learn algorithms. Regression predictions
differed by at most 1.12e-15 from automatic search. For two very close
points on the line, brute force reported a separation of 3.4946e-8
versus 3.5282e-8 by direct subtraction. The resulting maximum prediction
difference was 6.40e-9. Directly recomputing the distances and weighted
means agreed with GoAI within 1e-12.

The uniform all-neighbor case avoids all distance computations and
should be considered separately. At one worker a direct NumPy mean
took 0.0019 ms versus 0.0037 ms for GoAI. The two search algorithms
in scikit-learn both took about 17 ms on that regression case.

## Reproduction

Run at repository root with scikit-learn, NumPy and threadpoolctl installed.

```bash
set -e
tmp=$(mktemp -d)
mkdir "$tmp/after"
for tag in '' purego;do
 go test -tags "$tag" -c ./classic -o "$tmp/after$tag.test"
 GOAI_KNN_LOO_REFITS=1 GOMAXPROCS=12 go test -tags "$tag" ./classic -count=1 -run '^TestKNNLeaveOneOutWorkloads$' -v
done
for w in 1 12;do
 for tag in '' purego;do
  GOMAXPROCS=$w GOAI_KNN_LOO_DIR=$tmp/after $tmp/after$tag.test -test.run '^TestExportKNNLeaveOneOut$'
  GOMAXPROCS=$w $tmp/after$tag.test -test.run '^$' -test.bench '^BenchmarkKNNLeaveOneOut$' -test.benchmem -test.benchtime=140ms -test.count=5 >$tmp/loo$tag-$w.txt
 done
 GOMAXPROCS=$w $tmp/after.test -test.run '^$' -test.bench '^BenchmarkKNNRefits$' -test.benchmem -test.benchtime=100ms -test.count=3 >$tmp/refits-$w.txt
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w OMP_NUM_THREADS=$w python3 internal/benchcompare/knn_loo_compare.py "$tmp/after.test" --workers "$w" >$tmp/compare-$w.csv
done
```
