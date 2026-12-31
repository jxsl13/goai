# Packed Euclidean neighbor search on Apple M2 Pro

Go 1.27.5 darwin/arm64, SciPy 1.18.0, scikit-learn 1.9.0,
NumPy 2.5.1. The main fixtures use fixed-seed uniform float64 inputs
with disjoint queries and cyclic labels. The CSVs specify row counts,
feature counts, k, metric and worker limits. A separate set of runs
covers clustered, grid and nearly collinear inputs.

The new search scores a block of complete 16-point tiles near the query's
projection. The minimum score in each lane comes from a distinct training
point. The kth smallest of these minima therefore bounds the kth smallest
score in the block, even when several true neighbors fall in the same lane.
Expanding the corresponding radius by the encoding errors twice covers
the distances of the k witnesses and then every possible replacement.
The heap ranks original float64 distances with ties broken by row index.
The remaining projected tiles use the exact heap radius.

The block uses up to 16 KiB of reusable score storage per active query
worker on native Apple ARM64 with byte dot products, or 2 KiB in the
portable path. There is also a 2 KiB local mask array. The original seed
is used if the training set has fewer than 512 rows, the input has
fewer than four packed feature groups or the query residual is large.

Fit packs four coordinates per word. Native Apple ARM64 also uses
vector operations for feature ranges, projections and blocks of 16
coordinates. Projection sums can differ slightly due to accumulation
order. Projections only order the index and bound the scan, with
slack for rounding. The tests compare the encoded coordinates and norms
to the scalar calculation, and check original float64 distances and
indices against exhaustive search.

Each paired log contains three samples per build in alternating order
using 100 ms targets. The tables report native one-worker medians for
time and allocated bytes. Ratios divide the median from 903227472 by
the new median at matching worker limits and build tags. Allocations
reflect repeated calls with worker scratch reuse. Short measurements,
especially fit times, can vary on a shared machine.

## Fit

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 301.5 | 190.9 | 1.58× | 1.26× | 1.34× | 1.15× | 182552 | 182552 |
| larger | 1780.6 | 653.6 | 2.72× | 1.76× | 1.48× | 1.19× | 716792 | 716792 |
| long | 1777.5 | 866.6 | 2.05× | 1.41× | 1.37× | 1.16× | 936696 | 936696 |
| medium | 145.4 | 135.0 | 1.08× | 1.02× | 1.21× | 1.10× | 132920 | 132920 |
| one | 898.2 | 336.4 | 2.67× | 1.64× | 1.47× | 1.19× | 364536 | 364536 |
| pair | 233.2 | 117.4 | 1.99× | 1.44× | 1.37× | 1.15× | 135928 | 135928 |
| sixteen | 899.3 | 333.7 | 2.69× | 1.65× | 1.49× | 1.18× | 364576 | 364576 |
| tail | 877.3 | 382.4 | 2.29× | 1.49× | 1.45× | 1.17× | 364536 | 364536 |
| wide | 917.0 | 332.0 | 2.76× | 1.65× | 1.50× | 1.19× | 364536 | 364536 |
| widest | 1794.1 | 553.7 | 3.24× | 1.99× | 1.41× | 1.23× | 629240 | 629240 |

## Predict

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 2119.7 | 1385.8 | 1.53× | 1.33× | 1.06× | 1.23× | 4182 | 4375 |
| larger | 3518.8 | 2683.9 | 1.31× | 1.26× | 1.02× | 1.05× | 2140 | 2519 |
| long | 3456.6 | 2927.8 | 1.18× | 1.15× | 1.00× | 1.04× | 2139 | 2558 |
| medium | 1411.5 | 1406.1 | 1.00× | 1.00× | 1.00× | 1.05× | 4180 | 4180 |
| one | 3094.1 | 2583.6 | 1.20× | 1.15× | 1.00× | 1.15× | 4185 | 4548 |
| pair | 1315.6 | 935.3 | 1.41× | 1.25× | 1.03× | 1.09× | 4179 | 4243 |
| sixteen | 7919.2 | 5282.2 | 1.50× | 1.49× | 1.03× | 1.22× | 4221 | 4987 |
| tail | 5280.7 | 3273.1 | 1.61× | 1.52× | 1.09× | 1.21× | 4197 | 4644 |
| wide | 4605.2 | 3021.9 | 1.52× | 1.44× | 1.06× | 1.23× | 4192 | 4618 |
| widest | 8528.6 | 5488.1 | 1.55× | 1.48× | 1.03× | 1.22× | 4212 | 5020 |

## SciPy and scikit-learn

Independent five-sample medians in microseconds on the same float64
rows. GOMAXPROCS, cKDTree workers, sklearn n_jobs and native thread pool
limits match. Python measures one call per sample after warmup. Go uses
a 100 ms benchmark target. Query times include uniform voting. SciPy
uses exact cKDTree search followed by NumPy voting. Its build time
covers the spatial index alone. Both classifiers also encode labels.
The CSV files include all 28 cases, including the unchanged controls.
Every timed Python prediction must match the Go labels exactly.

| Case | Workers | Go fit | SciPy index | sklearn fit | Go predict | SciPy predict | sklearn predict |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense | 1 | 191.9 | 710.9 | 262.7 | 1390.3 | 22946.7 | 3932.5 |
| larger | 1 | 653.2 | 2502.0 | 423.5 | 2687.8 | 47842.4 | 4236.0 |
| long | 1 | 863.7 | 3951.2 | 621.9 | 2937.4 | 61717.9 | 7275.6 |
| medium | 1 | 138.5 | 725.5 | 989.5 | 1417.9 | 3541.2 | 6510.5 |
| one | 1 | 337.0 | 1129.5 | 296.8 | 2591.0 | 46701.8 | 4013.4 |
| pair | 1 | 115.6 | 350.8 | 211.8 | 924.0 | 14200.8 | 1934.4 |
| sixteen | 1 | 337.0 | 1142.8 | 318.8 | 5304.8 | 48345.2 | 5521.5 |
| tail | 1 | 385.4 | 1153.5 | 291.7 | 3263.4 | 49610.8 | 4495.0 |
| wide | 1 | 327.8 | 1111.1 | 288.1 | 2982.5 | 46821.0 | 4294.4 |
| widest | 1 | 544.6 | 1777.8 | 337.3 | 5424.0 | 81909.3 | 5139.9 |
| dense | 12 | 172.1 | 779.6 | 279.8 | 270.4 | 4930.2 | 2378.8 |
| larger | 12 | 486.9 | 2729.5 | 463.7 | 524.9 | 8131.5 | 1988.8 |
| long | 12 | 801.9 | 4299.8 | 665.7 | 699.1 | 10663.4 | 2437.6 |
| medium | 12 | 129.1 | 876.5 | 1208.9 | 280.7 | 943.8 | 16984.9 |
| one | 12 | 284.7 | 1162.6 | 339.9 | 776.3 | 8579.7 | 2701.8 |
| pair | 12 | 171.8 | 387.0 | 231.0 | 343.2 | 2665.6 | 998.0 |
| sixteen | 12 | 275.5 | 1170.7 | 325.4 | 1535.0 | 7715.8 | 4154.5 |
| tail | 12 | 327.3 | 1385.1 | 305.3 | 769.5 | 7955.8 | 2407.3 |
| wide | 12 | 270.9 | 1292.0 | 332.5 | 512.6 | 8013.8 | 3452.7 |
| widest | 12 | 372.4 | 2106.8 | 384.9 | 1262.4 | 15851.8 | 4200.6 |

GoAI led prediction on eight of the nine cases using the new seed at one
worker and all nine at 12 workers. At 128 features with one worker,
scikit-learn took 5.14 ms versus 5.42 ms for GoAI. Scikit-learn also
fit several shapes faster, including the 64-feature wide case at one
worker. The eight-feature medium case exercises the original query seed.
All 28 exported prediction sets matched the base and both references.
The manyClasses control deliberately uses one class per training row,
which triggers a scikit-learn high-cardinality warning.

The separate geometry logs show that a 128-query batch on 4000 clustered
64-feature rows went from 923 to 727 µs at one worker and from 200 to
166 µs at 12. The nearly collinear 64-feature case remained close to
212 µs at one worker. These figures are medians of three timed samples
per build, using the same alternating order as the main measurements.

## Reproduction

Run from the repository root with the Python packages above and threadpoolctl.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 903227472
cp classic/knn_workload_test.go "$tmp/base/classic/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before")
  go test -tags "$tag" -c ./classic -o "$tmp/after"
  for phase in before after; do
    mkdir "$tmp/$phase-$tag"
    GOAI_KNN_WORKLOAD_DIR="$tmp/$phase-$tag" "$tmp/$phase" -test.run TestExportKNNWorkloads
  done
  diff -qr "$tmp/before-$tag" "$tmp/after-$tag"
  for w in 1 12; do
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase" -test.run '^$' \
        -test.bench '^BenchmarkKNNWorkload$/(medium$|dense$|wide$|pair|tail|one|sixteen|larger|long|widest)' \
        -test.benchmem -test.benchtime=100ms
    done
    if [ -z "$tag" ]; then
      VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_knn_workloads.py \
        "$tmp/after" --workers "$w" --include-fit
    fi
  done
done
git -C "$tmp/base" restore classic/knn_workload_test.go
git worktree remove "$tmp/base"
```

For the geometry logs repeat the native timing loop with
`-test.bench '^BenchmarkKNNIndexGeometry$/.*/Predict'`. The geometry
names encode training rows, features and input distribution. Each
prediction batch contains 128 queries.
