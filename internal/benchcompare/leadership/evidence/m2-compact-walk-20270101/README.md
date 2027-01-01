# ARM64 prediction for compact trees and forests

Apple M2 Pro, darwin/arm64, Go 1.27.5, NumPy 2.5.1 and scikit-learn
1.9.0. All measurements cover prediction on held-out data with
output allocation. Fitting and export are untimed.

## Traversal

The ARM64 kernel keeps sixteen node pointers in registers. A completed
path stays at its leaf while other rows continue. After 64 levels the
original traversal takes over for the block, dropping completed rows
after each step. This limits wasted work on uneven paths. Small tails
can overlap the final complete group. All outputs are private scratch
and the repeated values are consumed just once.

For eligible batches, a forest walks one tree across multiple rows.
Regression sums still follow tree order. Binary voting counts positive
leaves. The multiclass histogram holds 32 rows of at most 32 counters
each and is used only up to 65535 trees. The first class wins ties.
The portable implementation retains the previous traversal.

## Paired prediction measurements

The [tree fixtures](../../../../../classic/tree_batch_workload_test.go)
extend the [standalone suite](../m2-cart-batch-20270101/README.md)
with depth limits of 9, 12 and 15 and unlimited trees with batches of
31, 128, 513 and 8192 rows. The [forest fixtures](../../../../../classic/forest_batch_workload_test.go)
use 1024 queries with 16 features and the
[existing training procedure](../m2-forest-levels-20270101/README.md).

Times are medians in microseconds per batch over three interleaved
120 ms samples per build. Ratios divide the median at 6df149445 by
the updated median. See the [one-worker](walk-1.txt) and
[twelve-worker](walk-12.txt) logs for allocation counts. The depth-three
fixtures use the unchanged level layout as a control.

At one worker the unlimited-depth standalone classifier dropped
from 15.84 to 13.53 µs for 1024 rows. The 48-tree depth-eight
regressor dropped from 423.62 to 251.88 µs. At twelve workers
the unlimited-depth forest classifier rose from 165.81 to 171.99 µs,
and the depth-six forest regression control rose from 107.86 to
113.62 µs. These are short measurements on a shared machine.

| Model | Case | Workers | Classifier before | After | Speedup | Regressor before | After | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Forest | three | 1 | 151.53 | 151.72 | 1.00× | 103.59 | 103.69 | 1.00× |
| Forest | six | 1 | 509.17 | 397.94 | 1.28× | 532.70 | 528.17 | 1.01× |
| Forest | mixed | 1 | 404.32 | 251.38 | 1.61× | 423.62 | 251.88 | 1.68× |
| Forest | deep | 1 | 897.98 | 813.29 | 1.10× | 1389.30 | 1144.83 | 1.21× |
| Forest | many | 1 | 862.96 | 577.80 | 1.49× | 839.88 | 518.44 | 1.62× |
| Forest | few | 1 | 88.96 | 59.53 | 1.49× | 85.90 | 53.44 | 1.61× |
| Tree | three | 1 | 3.25 | 3.18 | 1.02× | 2.97 | 2.99 | 0.99× |
| Tree | six | 1 | 5.40 | 5.38 | 1.00× | 5.32 | 5.06 | 1.05× |
| Tree | deep | 1 | 15.84 | 13.53 | 1.17× | 17.27 | 14.64 | 1.18× |
| Tree | largeDeep | 1 | 121.99 | 89.39 | 1.36× | 126.65 | 91.60 | 1.38× |
| Tree | nine | 1 | 11.28 | 7.57 | 1.49× | 10.73 | 6.99 | 1.53× |
| Tree | twelve | 1 | 13.65 | 9.33 | 1.46× | 13.51 | 8.94 | 1.51× |
| Tree | fifteen | 1 | 15.07 | 11.04 | 1.37× | 15.26 | 11.23 | 1.36× |
| Tree | tinyDeep | 1 | 0.51 | 0.43 | 1.20× | 0.52 | 0.39 | 1.33× |
| Tree | blockDeep | 1 | 1.86 | 1.59 | 1.17× | 1.89 | 1.58 | 1.20× |
| Tree | tailDeep | 1 | 7.61 | 6.71 | 1.13× | 8.50 | 7.45 | 1.14× |
| Tree | manyDeep | 1 | 120.61 | 106.29 | 1.13× | 131.40 | 116.21 | 1.13× |
| Forest | three | 12 | 48.84 | 49.18 | 0.99× | 40.03 | 40.25 | 0.99× |
| Forest | six | 12 | 107.07 | 97.89 | 1.09× | 107.86 | 113.62 | 0.95× |
| Forest | mixed | 12 | 90.67 | 68.76 | 1.32× | 93.27 | 71.93 | 1.30× |
| Forest | deep | 12 | 165.81 | 171.99 | 0.96× | 243.99 | 241.04 | 1.01× |
| Forest | many | 12 | 164.22 | 127.38 | 1.29× | 159.47 | 125.19 | 1.27× |
| Forest | few | 12 | 40.71 | 31.87 | 1.28× | 43.21 | 30.79 | 1.40× |
| Tree | three | 12 | 3.27 | 3.27 | 1.00× | 3.00 | 3.00 | 1.00× |
| Tree | six | 12 | 5.30 | 5.31 | 1.00× | 5.00 | 4.97 | 1.01× |
| Tree | deep | 12 | 15.26 | 14.98 | 1.02× | 16.33 | 15.81 | 1.03× |
| Tree | largeDeep | 12 | 59.82 | 51.54 | 1.16× | 61.73 | 52.25 | 1.18× |
| Tree | nine | 12 | 12.18 | 9.86 | 1.23× | 11.89 | 9.48 | 1.25× |
| Tree | twelve | 12 | 14.97 | 11.76 | 1.27× | 14.70 | 11.48 | 1.28× |
| Tree | fifteen | 12 | 14.85 | 13.51 | 1.10× | 14.94 | 14.17 | 1.05× |
| Tree | tinyDeep | 12 | 0.52 | 0.43 | 1.21× | 0.52 | 0.39 | 1.33× |
| Tree | blockDeep | 12 | 1.85 | 1.58 | 1.17× | 1.88 | 1.57 | 1.20× |
| Tree | tailDeep | 12 | 9.25 | 9.32 | 0.99× | 10.00 | 9.33 | 1.07× |
| Tree | manyDeep | 12 | 61.25 | 57.17 | 1.07× | 64.71 | 60.94 | 1.06× |

## External results and correctness

All exports matched byte for byte between revisions at both worker
limits. Tests cover every block length through 128, a 96-split chain
mixed with early exits, NaNs, signed zero, nonzero root offsets and
multiclass counts at 65535 and 65536 trees.

For [one-worker](walk-1.csv) and [twelve-worker](walk-12.csv)
standalone comparisons the driver installs the original splits and
leaves into scikit-learn and checks every prediction. Both libraries
receive coordinates exactly representable in float32. Scikit-learn
predicts serially for one tree. Its public call includes Python overhead.

The [one-worker](walkforest-1.csv) and [twelve-worker](walkforest-12.csv)
forest comparisons use independently fitted models. The driver reports
accuracy or R² alongside timings. Different random sampling, splits
and voting rules can change predictions and tree depth. At one worker
the 48-tree regressor took 259 µs versus 3297 µs for scikit-learn,
with R² scores of 0.850 and 0.856 respectively. For the identical
depth-nine standalone classifier GoAI took 7.74 µs versus 61.38 µs.

## Reproduction

Run at this revision from the repository root with the Python
dependencies above and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 6df149445
cp classic/tree_batch_workload_test.go "$tmp/base/classic/"
(cd "$tmp/base" && go test -c ./classic -o "$tmp/old.test")
go test -c ./classic -o "$tmp/new.test"
for p in 1 12; do
  for v in old new; do
    dir="$tmp/$v-$p"
    mkdir -p "$dir/cart" "$dir/forest"
    GOAI_CART_BATCH="$dir/cart" GOAI_FOREST_BATCH="$dir/forest" GOMAXPROCS=$p "$tmp/$v.test" -test.run '^TestExport(Tree|Forest)Batch$'
    diff -qr "$tmp/old-1" "$dir"
  done
  for v in old new new old old new; do
    echo "$v"
    GOMAXPROCS=$p "$tmp/$v.test" -test.run '^$' -test.bench '^Benchmark(TreeBatch|ForestBatch)$/(nine|twelve|fifteen|tinyDeep|blockDeep|tailDeep|deep|manyDeep|largeDeep|mixed|few|six|many|three)$' -test.benchmem -test.benchtime 120ms
  done
  for driver in tree_batch forest_levels; do
    python3 "internal/benchcompare/${driver}_compare.py" "$tmp/new.test" --workers "$p"
  done
done
git -C "$tmp/base" restore classic/tree_batch_workload_test.go
git worktree remove "$tmp/base"
```
