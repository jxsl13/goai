# DBSCAN on sparse real-valued observations

Apple M2 Pro, Go 1.27.5 darwin/arm64, NumPy 2.5.1, SciPy 1.18.0
and scikit-learn 1.9.0. All cases count the observation itself
toward seven samples. The [example](../../../../../classic/example_test.go)
includes empty rows.

## Radius search

The index maps active columns to lists of rows. For Manhattan
distance use absolute values, and for Euclidean distance use squares.
If a feature alone exceeds the radius budget, any neighbor must
contain that feature. The shortest such list suffices. Otherwise
accumulate features in column order until their total exceeds the
budget. A neighbor must overlap that prefix somewhere.

If the entire row is within range of zero, include all rows within
range of zero as well as all overlapping rows. Disjoint supports
cannot be neighbors unless both rows satisfy that bound. The index
folds very large column numbers into buckets. Collisions add candidates.
A per-worker stamp array prevents double counting. Search falls back
to a full scan if combining the lists would cost at least as many
visits as checking all rows.

For at most 32 entries per row, disjoint bit masks certify that
two rows share no columns outside a common mandatory coordinate, or
none at all. The distance can then use stored partial sums. Near
the threshold, at extreme radii or when masks collide, the ordered
column merge checks the full distance. The rounding margin is 1024
binary64 epsilons for at most 64 nonnegative terms. Core detection
can stop at the required count. Expansion visits seeds in input order
so the first cluster wins a shared border.

Storage scales with rows and stored entries, including scratch for
at most eight counting workers. Very broad neighborhoods can still
require quadratic time. The dense API first tries binary packing and
can then compress eligible sparse rows with 96 through 4096 columns,
at least 256 observations, at most 32 active entries per row and
occupancy at most one eighth. Dense timings include compression.

## Workloads

The [generator](../../../../../classic/dbscan_workload_test.go) uses
seed (917, 43). Local rows have a perturbed group coordinate and
five draws for noise coordinates in the second half of the feature
space. Overlap uses three moderate coordinates per group. Popular
adds a common coordinate, smallNorm removes the group coordinate
every fifth row, and scattered uses only noise coordinates.

| Case | Rows | Features | Metric | Radius |
|---|---:|---:|---|---:|
| localL2 | 2048 | 256 | Euclidean | 0.39 |
| localL1 | 2048 | 256 | Manhattan | 0.80 |
| wideL2 | 2048 | 1024 | Euclidean | 0.39 |
| wideL1 | 1024 | 1024 | Manhattan | 0.80 |
| overlap | 2049 | 384 | Euclidean | 0.67 |
| many | 4096 | 128 | Euclidean | 0.39 |
| smallNorm | 1536 | 256 | Euclidean | 0.40 |
| scattered | 2048 | 512 | Euclidean | 0.45 |
| popular | 2048 | 512 | Euclidean | 0.45 |

## Paired Go fits

Times are milliseconds per fit. Ratios divide the dense API median
at b269dafab by the updated dense API median. CSR times exclude input
conversion. All builds used three interleaved samples with 120 ms
targets. Slow baseline samples can contain a single iteration.
Allocation traffic excludes retained pool storage. See [native one](sd-1.txt),
[native twelve](sd-12.txt), [portable one](sdpurego-1.txt) and
[portable twelve](sdpurego-12.txt).

All nine fixtures matched the original dense API byte for byte
with both input formats at each build and worker limit. The largest
native one-worker speedup was on overlap, from 1079.83 to 0.536 ms.
Scattered fell from 1970.15 to 5.88 ms but still required the most
time of the updated cases. On many, allocation traffic dropped from
9.02 MB to 516 KB per fit at one worker.

| Case | Build | Workers | Prior ms | New ms | Ratio | CSR ms | Prior bytes | New bytes | CSR bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| localL2 | native | 1 | 366.710 | 0.875 | 419.23× | 0.594 | 811760 | 255542 | 253240 |
| localL1 | native | 1 | 39.470 | 0.859 | 45.95× | 0.554 | 1224528 | 280071 | 273712 |
| wideL2 | native | 1 | 948.591 | 1.059 | 895.41× | 0.568 | 2390768 | 269564 | 266808 |
| wideL1 | native | 1 | 174.791 | 0.320 | 546.49× | 0.075 | 1169456 | 167861 | 151408 |
| overlap | native | 1 | 1079.827 | 0.536 | 2016.48× | 0.406 | 1227152 | 261807 | 260648 |
| many | native | 1 | 41.155 | 3.208 | 12.83× | 2.691 | 9016738 | 515930 | 499256 |
| smallNorm | native | 1 | 272.625 | 1.538 | 177.26× | 1.299 | 1232624 | 248193 | 248112 |
| scattered | native | 1 | 1970.147 | 5.880 | 335.04× | 5.527 | 1247472 | 310050 | 296232 |
| popular | native | 1 | 529.616 | 1.760 | 300.85× | 1.248 | 1403632 | 279012 | 274232 |
| localL2 | native | 12 | 45.236 | 0.477 | 94.76× | 0.351 | 1088434 | 321151 | 253286 |
| localL1 | native | 12 | 6.497 | 0.438 | 14.84× | 0.305 | 1602059 | 423414 | 329007 |
| wideL2 | native | 12 | 103.855 | 0.526 | 197.32× | 0.355 | 2740856 | 298960 | 266826 |
| wideL1 | native | 12 | 25.511 | 0.196 | 129.90× | 0.088 | 1484715 | 186810 | 160122 |
| overlap | native | 12 | 118.751 | 0.381 | 311.48× | 0.324 | 1377368 | 374491 | 336422 |
| many | native | 12 | 7.423 | 1.466 | 5.06× | 1.314 | 9018528 | 768205 | 499277 |
| smallNorm | native | 12 | 32.417 | 1.146 | 28.28× | 1.016 | 1535192 | 372024 | 288838 |
| scattered | native | 12 | 212.778 | 2.620 | 81.21× | 2.480 | 1675560 | 439068 | 365364 |
| popular | native | 12 | 67.849 | 0.793 | 85.57× | 0.651 | 1632336 | 327230 | 274250 |
| localL2 | purego | 1 | 348.657 | 0.991 | 351.79× | 0.565 | 811760 | 255818 | 253240 |
| localL1 | purego | 1 | 149.931 | 0.990 | 151.38× | 0.566 | 1240936 | 280388 | 273712 |
| wideL2 | purego | 1 | 906.969 | 1.345 | 674.32× | 0.578 | 2390768 | 270503 | 266808 |
| wideL1 | purego | 1 | 174.313 | 0.475 | 366.72× | 0.077 | 1169456 | 168471 | 151408 |
| overlap | purego | 1 | 1077.294 | 0.666 | 1618.32× | 0.418 | 1227152 | 262059 | 260648 |
| many | purego | 1 | 162.769 | 3.405 | 47.80× | 2.761 | 9541032 | 517582 | 499256 |
| smallNorm | purego | 1 | 271.296 | 1.691 | 160.48× | 1.333 | 1232624 | 251440 | 248112 |
| scattered | purego | 1 | 1968.897 | 6.276 | 313.73× | 5.636 | 1247472 | 311301 | 296232 |
| popular | purego | 1 | 527.369 | 1.818 | 290.06× | 1.246 | 1403632 | 279723 | 274232 |
| localL2 | purego | 12 | 43.269 | 0.490 | 88.37× | 0.349 | 1087794 | 333848 | 253285 |
| localL1 | purego | 12 | 23.229 | 0.454 | 51.19× | 0.305 | 1619285 | 428687 | 329008 |
| wideL2 | purego | 12 | 106.899 | 0.576 | 185.69× | 0.356 | 2741896 | 295998 | 266826 |
| wideL1 | purego | 12 | 26.149 | 0.222 | 117.61× | 0.089 | 1485752 | 190464 | 160121 |
| overlap | purego | 12 | 124.415 | 0.400 | 311.20× | 0.323 | 1379280 | 383674 | 336435 |
| many | purego | 12 | 28.927 | 1.509 | 19.17× | 1.325 | 9544097 | 806574 | 499331 |
| smallNorm | purego | 12 | 42.795 | 1.160 | 36.89× | 1.021 | 1534472 | 383156 | 288839 |
| scattered | purego | 12 | 250.749 | 2.661 | 94.22× | 2.514 | 1676632 | 445357 | 365364 |
| popular | purego | 12 | 73.547 | 0.831 | 88.55× | 0.650 | 1632280 | 329475 | 274250 |

## External comparison

The [driver](../../../dbscan_compare.py) measures complete fits with
preconverted CSR matrices on both sides. The scikit-learn sparse
backend uses brute-force radius search. Times are medians of three
samples in milliseconds. The ratio divides scikit-learn time by GoAI
time. Worker limits apply to GOMAXPROCS, n_jobs and native thread pools.
See [one-worker](sd-1.csv) and [twelve-worker](sd-12.csv) results.

All labels and core indices agreed with scikit-learn at both limits.
Single-worker ratios ranged from 2.03× on scattered to 482.78× on
wideL1. The latter has only 21 core points among 1024 observations.
For dense clusters and rows without a required shared feature, the
index may discard fewer candidates.

| Case | Workers | GoAI CSR | sklearn CSR | Ratio | Core | Noise |
|---|---:|---:|---:|---:|---:|---:|
| localL1 | 1 | 0.563 | 145.724 | 258.80× | 393 | 870 |
| localL2 | 1 | 0.569 | 12.841 | 22.55× | 1478 | 203 |
| many | 1 | 2.823 | 50.066 | 17.73× | 3663 | 174 |
| overlap | 1 | 0.417 | 12.463 | 29.91× | 2049 | 0 |
| popular | 1 | 1.298 | 16.526 | 12.73× | 1848 | 102 |
| scattered | 1 | 5.784 | 11.725 | 2.03× | 148 | 1765 |
| smallNorm | 1 | 1.358 | 7.711 | 5.68× | 941 | 161 |
| wideL1 | 1 | 0.074 | 35.964 | 482.78× | 21 | 925 |
| wideL2 | 1 | 0.578 | 12.235 | 21.16× | 1455 | 227 |
| localL1 | 12 | 0.303 | 26.080 | 86.01× | 393 | 870 |
| localL2 | 12 | 0.348 | 20.185 | 58.02× | 1478 | 203 |
| many | 12 | 1.318 | 48.459 | 36.77× | 3663 | 174 |
| overlap | 12 | 0.322 | 19.521 | 60.57× | 2049 | 0 |
| popular | 12 | 0.651 | 21.737 | 33.40× | 1848 | 102 |
| scattered | 12 | 2.483 | 21.883 | 8.81× | 148 | 1765 |
| smallNorm | 12 | 1.022 | 18.724 | 18.33× | 941 | 161 |
| wideL1 | 12 | 0.088 | 10.389 | 118.29× | 21 | 925 |
| wideL2 | 12 | 0.356 | 21.845 | 61.44× | 1455 | 227 |

## Reproduction

Run at this revision from the repository root with the Python
dependencies listed above and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" b269dafab
cp classic/dbscan_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/old" "$tmp/new"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./classic -o "$tmp/old$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  for p in 1 12; do
    GOAI_DBSCAN_DIR="$tmp/old" GOMAXPROCS=$p "$tmp/old$tag.test" -test.run '^TestExportSparseDensity$'
    for kind in SparseDensity DBSCANCSR; do
      GOAI_DBSCAN_DIR="$tmp/new" GOMAXPROCS=$p "$tmp/new$tag.test" -test.run "^TestExport$kind$"
      diff -qr "$tmp/old" "$tmp/new"
    done
    for v in old new new old old new; do
      echo "$v"
      GOMAXPROCS=$p "$tmp/$v$tag.test" -test.run '^$' -test.bench '^Benchmark(SparseDensity|DBSCANCSR)$' -test.benchmem -test.benchtime 120ms
    done
  done
done
for p in 1 12; do
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/dbscan_compare.py "$tmp/new.test" --csr --workers "$p" --rounds 3
done
git -C "$tmp/base" restore classic/dbscan_workload_test.go
git worktree remove "$tmp/base"
```
