# Exact low-dimensional k-NN on Apple M2 Pro

Go 1.27.5 darwin/arm64, SciPy 1.18.0, scikit-learn 1.9.0,
NumPy 2.5.1. The fixtures use fixed-seed uniform inputs and disjoint
queries with cyclic labels. The manyClasses case has a distinct class
per training row. These workloads measure implementation cost.
The data dimensions, metric, k and query count are in the comparison CSVs.

The sorted index covers one feature. The k-d tree covers two through
five. Both require at least 128 training samples and at most 64
neighbors. Nonfinite training data uses the previous search. A NaN query
can lazily construct a sorted ball tree to preserve traversal order.
Both indexes keep a local copy of coordinates and original row indices.
Extra storage can raise fit allocation traffic even as the number of
allocations drops. B/op measures allocation traffic, not retained memory.

Each paired log contains three samples per build in alternating order
using 100 ms benchmark targets. Timings and allocated bytes per batch
are native one-worker medians. Ratios divide the median from 866ae7469
by the new median at matching worker limits and build tags. Fit and
prediction are timed separately. The prediction tables assume a fitted
classifier. These short measurements can vary on a shared machine.

## Fit

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| five | 1125.6 | 247.0 | 4.56× | 2.83× | 4.64× | 2.84× | 164048 | 247472 |
| fiveL1 | 1129.4 | 247.4 | 4.56× | 2.83× | 4.78× | 2.70× | 164048 | 247472 |
| fourL1 | 1335.0 | 231.5 | 5.77× | 4.50× | 5.59× | 4.91× | 155840 | 214464 |
| line | 2976.8 | 387.0 | 7.69× | 3.40× | 7.60× | 3.43× | 573608 | 411952 |
| lineL1 | 2984.4 | 395.9 | 7.54× | 3.44× | 7.61× | 3.42× | 573608 | 411952 |
| local | 24.0 | 4.3 | 5.54× | 5.59× | 5.55× | 5.43× | 10632 | 13168 |
| low | 1338.7 | 232.7 | 5.75× | 4.67× | 5.65× | 4.79× | 155840 | 214464 |
| manyClasses | 3232.7 | 1429.5 | 2.26× | 1.63× | 2.27× | 3.32× | 1247632 | 1250448 |
| neighbors | 2490.3 | 484.8 | 5.14× | 4.65× | 5.15× | 10.03× | 303328 | 363144 |
| plane | 5297.7 | 1109.0 | 4.78× | 3.21× | 4.57× | 3.42× | 590000 | 595520 |
| planeL1 | 5228.7 | 1122.0 | 4.66× | 3.33× | 4.72× | 3.55× | 590000 | 595520 |
| space | 2474.2 | 494.4 | 5.00× | 4.51× | 5.11× | 4.38× | 303288 | 363104 |
| spaceL2 | 2500.8 | 492.7 | 5.08× | 4.53× | 5.12× | 4.62× | 303288 | 363104 |

## Predict

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| five | 1354.6 | 656.6 | 2.06× | 1.76× | 2.00× | 1.75× | 4180 | 4177 |
| fiveL1 | 2299.6 | 941.8 | 2.44× | 2.02× | 2.46× | 2.22× | 4182 | 4178 |
| fourL1 | 1207.0 | 542.9 | 2.22× | 1.92× | 2.12× | 1.90× | 4179 | 4177 |
| line | 366.4 | 131.2 | 2.79× | 1.85× | 2.59× | 1.83× | 8273 | 8272 |
| lineL1 | 427.5 | 166.7 | 2.57× | 1.72× | 2.43× | 1.98× | 8273 | 8272 |
| local | 44.1 | 20.9 | 2.11× | 1.62× | 1.92× | 2.14× | 1104 | 1104 |
| low | 807.5 | 420.2 | 1.92× | 1.69× | 1.80× | 1.73× | 4178 | 4177 |
| manyClasses | 406.4 | 252.9 | 1.61× | 1.52× | 1.59× | 1.90× | 4177 | 4176 |
| neighbors | 2522.9 | 1817.9 | 1.39× | 1.36× | 1.38× | 6.02× | 4193 | 4189 |
| plane | 737.0 | 438.6 | 1.68× | 1.53× | 1.55× | 1.50× | 8274 | 8273 |
| planeL1 | 1040.4 | 524.3 | 1.98× | 1.76× | 1.97× | 1.79× | 8275 | 8274 |
| space | 887.7 | 410.5 | 2.16× | 1.93× | 2.11× | 1.88× | 4178 | 4177 |
| spaceL2 | 666.0 | 380.7 | 1.75× | 1.64× | 1.66× | 1.68× | 4178 | 4177 |

## SciPy and scikit-learn

Independent five-sample medians in microseconds on the same float64
rows. GOMAXPROCS, cKDTree workers, sklearn n_jobs and native thread pool
limits match. Python measures one call per sample after warmup. Go uses
a 100 ms benchmark target. Query times include uniform voting. SciPy
uses exact cKDTree search followed by NumPy voting. Its build time
covers the spatial index alone. Both classifiers also encode labels.
The CSV files include all 21 cases, including eight unchanged controls.
Every timed Python prediction must match the Go labels exactly.

| Case | Workers | Go fit | SciPy index | sklearn fit | Go predict | SciPy predict | sklearn predict |
|---|---:|---:|---:|---:|---:|---:|---:|
| five | 1 | 246.1 | 641.3 | 863.1 | 645.3 | 1103.5 | 2184.6 |
| fiveL1 | 1 | 243.8 | 647.0 | 875.3 | 934.9 | 3074.7 | 3597.0 |
| fourL1 | 1 | 240.4 | 627.3 | 820.3 | 545.7 | 1515.8 | 2138.7 |
| line | 1 | 406.4 | 1824.5 | 2279.2 | 135.4 | 540.8 | 1024.8 |
| lineL1 | 1 | 414.9 | 1817.4 | 2250.2 | 171.8 | 587.2 | 1145.7 |
| local | 1 | 4.4 | 22.6 | 203.2 | 20.3 | 75.3 | 428.7 |
| low | 1 | 231.8 | 631.6 | 815.2 | 433.1 | 698.6 | 1476.6 |
| manyClasses | 1 | 1425.0 | 1312.2 | 2509.7 | 245.7 | 513.5 | 942.3 |
| neighbors | 1 | 486.8 | 1396.3 | 1603.3 | 1815.5 | 2437.9 | 3401.7 |
| plane | 1 | 1142.1 | 2910.8 | 3091.8 | 440.5 | 803.0 | 1400.6 |
| planeL1 | 1 | 1115.5 | 2983.2 | 3086.6 | 538.8 | 1083.2 | 1675.8 |
| space | 1 | 481.7 | 1373.9 | 1569.4 | 412.8 | 977.2 | 1608.1 |
| spaceL2 | 1 | 500.0 | 1370.0 | 1556.2 | 386.2 | 638.1 | 1293.3 |
| five | 12 | 191.9 | 643.5 | 861.9 | 153.9 | 805.5 | 16612.4 |
| fiveL1 | 12 | 189.5 | 623.9 | 879.8 | 208.8 | 954.7 | 16431.8 |
| fourL1 | 12 | 156.3 | 662.1 | 922.9 | 147.5 | 699.2 | 16791.9 |
| line | 12 | 380.6 | 2521.9 | 2796.6 | 60.4 | 686.3 | 16986.8 |
| lineL1 | 12 | 382.4 | 2501.9 | 2794.8 | 68.4 | 719.5 | 16981.5 |
| local | 12 | 4.9 | 37.0 | 360.0 | 17.7 | 592.8 | 16676.7 |
| low | 12 | 160.8 | 1051.0 | 1305.7 | 118.0 | 832.4 | 16985.5 |
| manyClasses | 12 | 1210.3 | 2015.2 | 3092.8 | 79.2 | 815.9 | 17058.8 |
| neighbors | 12 | 284.4 | 1642.1 | 1789.8 | 312.2 | 844.1 | 17088.7 |
| plane | 12 | 511.7 | 3789.2 | 3452.8 | 117.5 | 674.3 | 16965.5 |
| planeL1 | 12 | 526.1 | 3974.0 | 3592.2 | 141.4 | 686.7 | 16920.0 |
| space | 12 | 277.9 | 2085.8 | 2159.2 | 108.5 | 669.9 | 16777.3 |
| spaceL2 | 12 | 274.5 | 1950.3 | 2048.5 | 108.6 | 680.0 | 16881.0 |

GoAI led fitted prediction on the 13 changed workloads at both worker
limits. SciPy built the manyClasses index faster at one worker.
scikit-learn warns that this deliberately high-cardinality fixture
resembles regression. The class labels are intentional. The 12-worker
times include considerable dispatch overhead for the Python libraries,
especially on small queries. The one-worker results provide a comparison
without that overhead.

All 21 exported workloads matched the previous Go predictions in native
and pure-Go builds. The Go tests compare distances and row order with
exhaustive search on uniform, clustered, collinear, repeated, skewed and
extreme inputs. They also check inverse-distance regression and class
probabilities. The speed measurements above cover uniform inputs only.

## Reproduction

Run from the repository root with the Python packages above and threadpoolctl.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 866ae7469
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
        -test.bench '^BenchmarkKNNWorkload$/(line|plane|space|low|four|five|local|neighbors|manyClasses)' \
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
