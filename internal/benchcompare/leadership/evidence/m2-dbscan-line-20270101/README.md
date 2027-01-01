# Single-feature DBSCAN

On a line, once the first neighbor is known, checking the position
minSamples − 1 places farther along the line settles core membership.
The first neighbor moves monotonically even for descending input.
Between two consecutive cores only the nearer core on each side needs
checking. Component IDs follow input discovery order, so a shared
border goes to the earlier component.

Monotone data needs no permutation. Unordered data uses the output
buffer for bucket offsets and sorts row indices within each bucket.
The sampled range affects only the partition. All finite points outside
the range go to the edge buckets. A collapsed range can send all points
through a comparison sort, preserving the O(n log n) worst case.

## Paired fits

Apple M2 Pro, darwin/arm64, Go 1.27.5. The [nine fixtures](../../../../../classic/dbscan_workload_test.go)
use seven samples, including the point itself. Short has 127 points
and the rest have 8192. Uniform, ordered, descending, outlier, noise
and crowded share a seeded uniform draw. Descending and blobs use
Manhattan distance. Ties draws from 512 integer values. Blobs draws
from a three-component Gaussian mixture.

Each cell is the median of three interleaved 120 ms samples at one
worker. Ratios divide the time at 5d9ab11ce by the updated time.
[Native](line.txt) and [pure Go](linepurego.txt) logs include allocations.
For ordered input the native fit dropped from 142456 to 73848 bytes.

| Case | Build | Before µs | After µs | Speedup |
|---|---|---:|---:|---:|
| short | native | 5.07 | 2.24 | 2.27× |
| uniform | native | 1101.59 | 310.74 | 3.55× |
| ordered | native | 282.42 | 150.18 | 1.88× |
| descending | native | 290.55 | 150.25 | 1.93× |
| ties | native | 828.56 | 175.53 | 4.72× |
| blobs | native | 1087.55 | 295.58 | 3.68× |
| outlier | native | 1105.09 | 313.42 | 3.53× |
| noise | native | 923.50 | 186.38 | 4.95× |
| crowded | native | 1081.17 | 273.77 | 3.95× |
| short | purego | 5.16 | 2.35 | 2.20× |
| uniform | purego | 1109.39 | 321.99 | 3.45× |
| ordered | purego | 282.80 | 146.54 | 1.93× |
| descending | purego | 290.67 | 145.44 | 2.00× |
| ties | purego | 832.16 | 178.94 | 4.65× |
| blobs | purego | 1092.60 | 314.48 | 3.47× |
| outlier | purego | 1115.76 | 323.31 | 3.45× |
| noise | purego | 932.17 | 198.50 | 4.70× |
| crowded | purego | 1085.03 | 276.27 | 3.93× |

## External comparison

NumPy 2.5.1 and scikit-learn 1.9.0. The driver measures full estimator
construction and fit on identical float64 inputs. Data generation and
export are excluded. All four backends matched every label and core
index. The table divides the fastest scikit-learn median at each worker
limit by the GoAI median in that run. Each uses three samples. See the
[one-worker](line-1.csv) and [twelve-worker](line-12.csv) results for
all backends. GoAI runs this algorithm serially. Python dispatch and
worker startup costs affect these timings, especially for small inputs.
The one-worker results are the more competitive baseline.

| Case | Worker limit | GoAI µs | sklearn µs | Backend | Ratio |
|---|---:|---:|---:|---|---:|
| blobs | 1 | 307.53 | 7639.67 | ball_tree | 24.84× |
| crowded | 1 | 270.11 | 10719.29 | ball_tree | 39.69× |
| descending | 1 | 157.31 | 4796.21 | ball_tree | 30.49× |
| noise | 1 | 183.26 | 4370.04 | ball_tree | 23.85× |
| ordered | 1 | 157.58 | 4447.67 | ball_tree | 28.22× |
| outlier | 1 | 317.79 | 6976.79 | ball_tree | 21.95× |
| short | 1 | 2.34 | 282.46 | brute | 120.50× |
| ties | 1 | 185.27 | 6280.04 | ball_tree | 33.90× |
| uniform | 1 | 320.34 | 6018.42 | ball_tree | 18.79× |
| blobs | 12 | 289.29 | 19771.00 | auto | 68.34× |
| crowded | 12 | 263.37 | 22651.96 | ball_tree | 86.01× |
| descending | 12 | 146.09 | 18501.79 | auto | 126.65× |
| noise | 12 | 177.01 | 17704.21 | kd_tree | 100.02× |
| ordered | 12 | 147.51 | 18404.17 | kd_tree | 124.76× |
| outlier | 12 | 305.98 | 19137.92 | ball_tree | 62.55× |
| short | 12 | 2.21 | 467.92 | brute | 211.63× |
| ties | 12 | 168.83 | 19431.79 | auto | 115.09× |
| uniform | 12 | 305.85 | 19093.04 | ball_tree | 62.43× |

## Reproduction

Run at this revision from the repository root. Exports of inputs,
labels and core flags matched byte for byte in all four builds.
The graph tests also check shared borders, distance thresholds,
very small and large coordinates and samples with a collapsed range.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 5d9ab11ce
cp classic/dbscan_workload_test.go "$tmp/base/classic/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./classic -o "$tmp/old$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  for v in old new; do
    dir="$tmp/$v$tag"
    mkdir "$dir"
    GOAI_DBSCAN_DIR="$dir" "$dir.test" -test.run '^TestExportLineDBSCAN$'
    diff -qr "$tmp/old" "$dir"
  done
  for v in old new new old old new; do
    echo "$v"
    GOMAXPROCS=1 "$tmp/$v$tag.test" -test.run '^$' -test.bench '^BenchmarkLineDBSCAN$' -test.benchmem -test.benchtime 120ms
  done
done
for p in 1 12; do
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/dbscan_compare.py "$tmp/new.test" --line --workers "$p"
done
git -C "$tmp/base" restore classic/dbscan_workload_test.go
git worktree remove "$tmp/base"
```
