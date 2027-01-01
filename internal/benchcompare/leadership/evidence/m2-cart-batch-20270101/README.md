# Standalone decision tree prediction

Measured on Apple M2 Pro, darwin/arm64, Go 1.27.5, NumPy 2.5.1 and
scikit-learn 1.9.0. The [fixtures](../../../../../classic/tree_batch_workload_test.go)
train on 4096 rows of 16 features and predict held-out batches of
1024 rows, except short (65), tail (257), large and largeDeep (8192).
Classification uses five classes. Regression uses a linear term and
an interaction with Gaussian noise. Fitting is outside the timings.

## Layout

Each child appends a bit to the path through a level. Early leaves
are repeated to the last level. A complete layout is allowed only up
to twice the original node count and eight levels of splits on native
ARM64, four on the portable path. For example, the depth-eight classifier
uses 511 prediction nodes instead of 293 at 16 bytes each. The original
pointer tree is unchanged. The fitted tree builds just one prediction
layout. Trees outside the limits keep compact traversal.

The ARM64 kernel processes eight rows together, loads the root split
once per group and sends unordered comparisons right. It copies class
labels as integers and regression predictions directly from leaves.
Go handles partial groups. Small batches run serially to avoid worker
dispatch cost.

## Paired prediction measurements

Three interleaved 100 ms samples per build. Times are medians in
microseconds per batch including input validation and output allocation.
Ratios divide timings at 843f19415 by updated timings. Allocation logs
cover [native one](t-1.txt), [native twelve](t-12.txt),
[portable one](tpurego-1.txt) and [portable twelve](tpurego-12.txt).

All exports matched byte for byte across revisions, builds and worker
limits. The 65-row regressor improved 14.45× on native ARM64 with a
twelve-worker limit. At one worker a depth-six classifier fell from
8.81 to 5.55 µs. In the separate external run it took 5.55 µs versus
58.25 µs for scikit-learn.

The native deep classifier was 4.3% slower at twelve workers.
The initial portable twelve-worker run showed up to 29% longer times
on compact trees. In a [longer repeat](trepeat.txt) of eight, deep and
largeDeep with five 240 ms samples per build, all six portable medians
were within 5% of baseline. Parallel timings vary with system load.

| Case | Build | Workers | Classifier before | After | Speedup | Regressor before | After | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| leaf | native | 1 | 3.653 | 1.297 | 2.82× | 3.178 | 1.397 | 2.27× |
| stump | native | 1 | 4.505 | 2.217 | 2.03× | 4.051 | 1.952 | 2.08× |
| two | native | 1 | 5.392 | 2.823 | 1.91× | 4.870 | 2.558 | 1.90× |
| three | native | 1 | 6.314 | 3.484 | 1.81× | 5.687 | 3.184 | 1.79× |
| four | native | 1 | 7.128 | 4.008 | 1.78× | 6.633 | 3.689 | 1.80× |
| six | native | 1 | 8.809 | 5.549 | 1.59× | 8.320 | 5.227 | 1.59× |
| eight | native | 1 | 10.655 | 7.148 | 1.49× | 9.933 | 6.864 | 1.45× |
| deep | native | 1 | 15.901 | 15.872 | 1.00× | 17.372 | 17.381 | 1.00× |
| short | native | 1 | 0.435 | 0.222 | 1.96× | 0.406 | 0.204 | 1.99× |
| tail | native | 1 | 2.245 | 1.388 | 1.62× | 2.203 | 1.334 | 1.65× |
| large | native | 1 | 65.174 | 37.411 | 1.74× | 59.355 | 34.993 | 1.70× |
| largeDeep | native | 1 | 122.620 | 122.386 | 1.00× | 126.727 | 126.971 | 1.00× |
| leaf | native | 12 | 6.998 | 1.475 | 4.74× | 6.501 | 1.494 | 4.35× |
| stump | native | 12 | 7.903 | 2.100 | 3.76× | 7.365 | 1.869 | 3.94× |
| two | native | 12 | 8.331 | 2.682 | 3.11× | 8.251 | 2.379 | 3.47× |
| three | native | 12 | 8.529 | 3.176 | 2.69× | 8.390 | 2.914 | 2.88× |
| four | native | 12 | 8.933 | 3.817 | 2.34× | 8.658 | 3.489 | 2.48× |
| six | native | 12 | 10.491 | 5.272 | 1.99× | 9.920 | 4.934 | 2.01× |
| eight | native | 12 | 11.845 | 6.787 | 1.75× | 11.777 | 6.496 | 1.81× |
| deep | native | 12 | 15.540 | 16.215 | 0.96× | 16.576 | 16.747 | 0.99× |
| short | native | 12 | 2.918 | 0.218 | 13.37× | 2.925 | 0.202 | 14.45× |
| tail | native | 12 | 5.581 | 1.371 | 4.07× | 5.662 | 1.304 | 4.34× |
| large | native | 12 | 42.940 | 30.637 | 1.40× | 41.592 | 29.203 | 1.42× |
| largeDeep | native | 12 | 60.166 | 59.915 | 1.00× | 62.528 | 61.912 | 1.01× |
| leaf | purego | 1 | 3.813 | 1.339 | 2.85× | 3.548 | 1.406 | 2.52× |
| stump | purego | 1 | 5.245 | 3.445 | 1.52× | 4.692 | 3.383 | 1.39× |
| two | purego | 1 | 6.654 | 4.072 | 1.63× | 6.256 | 3.664 | 1.71× |
| three | purego | 1 | 8.283 | 5.194 | 1.59× | 7.780 | 4.588 | 1.70× |
| four | purego | 1 | 9.409 | 6.783 | 1.39× | 8.995 | 6.346 | 1.42× |
| six | purego | 1 | 12.520 | 12.151 | 1.03× | 12.056 | 11.852 | 1.02× |
| eight | purego | 1 | 15.302 | 15.249 | 1.00× | 14.901 | 14.803 | 1.01× |
| deep | purego | 1 | 24.186 | 24.003 | 1.01× | 25.635 | 25.805 | 0.99× |
| short | purego | 1 | 0.602 | 0.335 | 1.80× | 0.570 | 0.296 | 1.93× |
| tail | purego | 1 | 3.187 | 3.174 | 1.00× | 3.089 | 3.108 | 0.99× |
| large | purego | 1 | 87.487 | 92.226 | 0.95× | 84.433 | 83.658 | 1.01× |
| largeDeep | purego | 1 | 185.281 | 182.911 | 1.01× | 189.819 | 189.770 | 1.00× |
| leaf | purego | 12 | 7.984 | 1.605 | 4.97× | 7.015 | 1.583 | 4.43× |
| stump | purego | 12 | 9.779 | 3.394 | 2.88× | 9.315 | 3.347 | 2.78× |
| two | purego | 12 | 10.410 | 3.996 | 2.61× | 10.357 | 3.657 | 2.83× |
| three | purego | 12 | 12.339 | 5.125 | 2.41× | 12.118 | 4.521 | 2.68× |
| four | purego | 12 | 13.183 | 6.846 | 1.93× | 15.038 | 6.365 | 2.36× |
| six | purego | 12 | 15.352 | 15.593 | 0.98× | 15.945 | 16.390 | 0.97× |
| eight | purego | 12 | 18.220 | 17.951 | 1.01× | 15.936 | 20.497 | 0.78× |
| deep | purego | 12 | 20.010 | 24.948 | 0.80× | 21.434 | 26.630 | 0.80× |
| short | purego | 12 | 3.196 | 0.354 | 9.04× | 3.116 | 0.309 | 10.07× |
| tail | purego | 12 | 7.463 | 3.260 | 2.29× | 6.582 | 3.157 | 2.08× |
| large | purego | 12 | 52.656 | 52.672 | 1.00× | 51.819 | 51.167 | 1.01× |
| largeDeep | purego | 12 | 73.175 | 74.245 | 0.99× | 74.154 | 78.773 | 0.94× |

## External comparison

The [driver](../../../tree_batch_compare.py) reconstructs the original
splits, thresholds and leaf outputs in scikit-learn through its private
tree state interface. Classification leaves store one-hot votes for the
winning class. Only label and regression prediction are compared.
The private representation may change in future releases.

Inputs are rounded to float32 before either prediction. Go receives
float64 rows representing those exact values. Scikit-learn receives
a contiguous float32 matrix. Conversion, model initialization and
data transfer are untimed. Both public calls include validation and
output allocation. The driver checks every output before and during
timing, using three 100 ms Go samples and 21 warmed Python calls.
Python dispatch contributes to short-batch timings. Scikit-learn
predicts with one tree serially at both Go worker limits.

See the [one-worker](t-1.csv) and [twelve-worker](t-12.csv) medians
in nanoseconds. Node counts describe the unpadded input trees.

## Reproduction

Run at this revision from the repository root.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 843f19415
cp classic/tree_batch_workload_test.go "$tmp/base/classic/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./classic -o "$tmp/old$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  for p in 1 12; do
    for v in old new; do
      dir="$tmp/$v$tag-$p"
      mkdir "$dir"
      GOAI_CART_BATCH="$dir" GOMAXPROCS=$p "$tmp/$v$tag.test" -test.run '^TestExportTreeBatch$'
      diff -qr "$tmp/old-1" "$dir"
    done
    for v in old new new old old new; do
      echo "$v"
      GOMAXPROCS=$p "$tmp/$v$tag.test" -test.run '^$' -test.bench '^BenchmarkTreeBatch$' -test.benchmem -test.benchtime 100ms
    done
  done
done
for v in new old old new new old old new new old; do
  echo "$v"
  GOMAXPROCS=12 "$tmp/${v}purego.test" -test.run '^$' -test.bench '^BenchmarkTreeBatch$/(eight|deep|largeDeep)$' -test.benchmem -test.benchtime 240ms
done
for p in 1 12; do
  python3 internal/benchcompare/tree_batch_compare.py "$tmp/new.test" --workers "$p"
done
rm "$tmp/base/classic/tree_batch_workload_test.go"
git worktree remove "$tmp/base"
```
