# Exact k-NN on separated populations

Apple M2 Pro, Go 1.27.5 darwin/arm64, SciPy 1.18.0, scikit-learn
1.9.0, NumPy 2.5.1. The synthetic float64 inputs use fixed seeds,
disjoint queries and cyclic labels. The CSVs list dimensions, sample
counts, k and worker limits. The fixtures measure implementation cost.

The separated case places rows in three narrow boxes. Islands alternates
feature offsets across five groups with a partial final feature word.
Uneven assigns one row in seven to a smaller cluster. Borders places
every query between two training populations. The other cases include
uniform rows, Gaussian clusters, offset features and an outlier outside
the sampled range.

When a sampled coordinate shows clear gaps, GoAI checks every group's
actual bounds. Each accepted group uses its own center and scale.
Search visits the closest bounding box first. Any other box that could
contain a closer point or a distance tie is eligible. All candidates
use the original training row indices and float64 distances.

For queries beyond a group's byte range, shrinking the centered query
by a factor a requires subtracting (1−a) times the squared row norm
from the score. The result differs from the original squared distance
by a positive scale and a constant shared by the group, up to bounded
rounding and encoding errors. Tests compare the final ranks to an
exhaustive sort, including ties across groups.

Each region retains bounds and packed index metadata. A distant query
can also populate a shared cache of squared norms costing eight bytes
per training row in that region. Warm prediction timings exclude the
one-time cost of constructing that cache. The fit table reports
allocation traffic, which differs from retained memory.

Each paired log contains three samples per build in alternating order
using 100 ms targets. Times and allocated bytes are native one-worker
medians. Ratios divide the median from 283eaabae by the new median at
matching worker limits and build tags. Timing variation on a shared
machine is particularly visible in short measurements.

## Fit

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| big | 403.9 | 405.8 | 1.00× | 0.92× | 1.00× | 1.00× | 1103320 | 1103320 |
| borders | 117.7 | 128.5 | 0.92× | 0.98× | 10.19× | 3.71× | 197832 | 219136 |
| clusters | 271.2 | 273.2 | 0.99× | 0.96× | 1.00× | 0.99× | 322040 | 322040 |
| dense | 191.0 | 188.8 | 1.01× | 1.00× | 1.00× | 0.99× | 182552 | 182552 |
| edge | 66.6 | 67.7 | 0.98× | 0.99× | 1.00× | 1.00× | 176216 | 176216 |
| features | 208.6 | 209.4 | 1.00× | 1.01× | 1.00× | 1.00× | 581080 | 581080 |
| image | 593.1 | 596.3 | 0.99× | 0.90× | 1.01× | 0.99× | 1675920 | 1675920 |
| islands | 6231.5 | 329.3 | 18.92× | 7.15× | 12.52× | 5.04× | 431256 | 455056 |
| larger | 257.3 | 256.5 | 1.00× | 1.05× | 0.97× | 0.93× | 699352 | 699352 |
| long | 324.1 | 324.4 | 1.00× | 1.01× | 1.01× | 0.99× | 895192 | 895192 |
| medium | 135.4 | 132.8 | 1.02× | 0.98× | 1.00× | 1.00× | 132920 | 132920 |
| offsets | 190.6 | 196.3 | 0.97× | 1.02× | 1.00× | 1.00× | 317896 | 317896 |
| one | 136.2 | 133.3 | 1.02× | 0.97× | 0.97× | 0.94× | 355288 | 355288 |
| outlier | 292.4 | 299.9 | 0.97× | 0.97× | 1.00× | 1.00× | 326800 | 326800 |
| pair | 50.3 | 50.2 | 1.00× | 0.99× | 0.99× | 1.00× | 130520 | 130520 |
| separated | 278.3 | 219.7 | 1.27× | 1.21× | 10.42× | 4.23× | 322040 | 365224 |
| sixteen | 136.3 | 133.6 | 1.02× | 0.97× | 0.96× | 0.94× | 355328 | 355328 |
| tail | 192.5 | 189.6 | 1.02× | 1.00× | 1.00× | 1.00× | 355288 | 355288 |
| uneven | 395.2 | 307.9 | 1.28× | 0.94× | 1.20× | 0.73× | 490912 | 507816 |
| wide | 136.1 | 133.0 | 1.02× | 0.99× | 0.97× | 0.94× | 355288 | 355288 |
| widest | 223.0 | 223.0 | 1.00× | 1.01× | 1.00× | 0.99× | 618968 | 618968 |

## Predict

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| big | 1036.5 | 1040.5 | 1.00× | 0.97× | 1.00× | 1.00× | 1009 | 1009 |
| borders | 1812.0 | 680.4 | 2.66× | 1.82× | 3.49× | 2.88× | 1538 | 1286 |
| clusters | 502.3 | 520.4 | 0.97× | 0.87× | 1.01× | 0.99× | 1182 | 1183 |
| dense | 1110.6 | 1096.9 | 1.01× | 1.00× | 1.00× | 1.00× | 4707 | 4707 |
| edge | 254.9 | 256.9 | 0.99× | 0.88× | 1.00× | 1.00× | 1164 | 1164 |
| features | 1146.8 | 1149.8 | 1.00× | 0.97× | 1.01× | 1.00× | 2415 | 2415 |
| image | 1638.2 | 1638.9 | 1.00× | 0.94× | 1.00× | 1.00× | 1511 | 1511 |
| islands | 5954.9 | 571.4 | 10.42× | 6.45× | 3.67× | 2.95× | 2189 | 2179 |
| larger | 1308.0 | 1315.0 | 0.99× | 0.97× | 1.00× | 1.00× | 2734 | 2740 |
| long | 1743.1 | 1753.0 | 0.99× | 0.94× | 1.00× | 1.00× | 2916 | 2916 |
| medium | 1423.0 | 1401.4 | 1.02× | 0.99× | 1.00× | 0.99× | 4214 | 4214 |
| offsets | 336.0 | 343.3 | 0.98× | 0.91× | 1.00× | 1.00× | 1207 | 1209 |
| one | 1129.5 | 1118.5 | 1.01× | 1.01× | 1.01× | 1.00× | 4704 | 4704 |
| outlier | 424.2 | 435.6 | 0.97× | 0.84× | 1.00× | 1.00× | 1226 | 1229 |
| pair | 517.9 | 513.2 | 1.01× | 0.99× | 1.00× | 1.00× | 4317 | 4316 |
| separated | 3440.0 | 357.3 | 9.63× | 5.52× | 4.49× | 3.17× | 1214 | 1145 |
| sixteen | 2634.5 | 2617.4 | 1.01× | 0.93× | 1.04× | 1.00× | 5386 | 5360 |
| tail | 1505.2 | 1510.0 | 1.00× | 0.98× | 1.00× | 0.99× | 4875 | 4866 |
| uneven | 6494.2 | 1593.1 | 4.08× | 3.33× | 4.35× | 3.97× | 4485 | 2318 |
| wide | 1382.0 | 1367.3 | 1.01× | 0.95× | 1.00× | 1.03× | 4817 | 4802 |
| widest | 2271.8 | 2286.4 | 0.99× | 0.93× | 1.00× | 1.00× | 5188 | 5208 |

## SciPy and scikit-learn

Independent five-sample medians in microseconds on the same float64
rows. GOMAXPROCS, cKDTree workers, sklearn n_jobs and native thread pool
limits match. Python measures one call per sample after warmup. Go uses
a 100 ms benchmark target. Query times include uniform voting. SciPy
uses exact cKDTree search followed by NumPy voting. Its build time
covers the spatial index alone. Both classifiers also encode labels.
The CSV files include all 39 cases, including the unchanged controls.
Every timed Python prediction must match the Go labels exactly.

| Case | Workers | Go fit | SciPy index | sklearn fit | Go predict | SciPy predict | sklearn predict |
|---|---:|---:|---:|---:|---:|---:|---:|
| big | 1 | 403.4 | 2094.7 | 365.3 | 1034.6 | 26031.2 | 1164.3 |
| borders | 1 | 127.1 | 495.8 | 229.8 | 671.5 | 5652.5 | 709.9 |
| clusters | 1 | 271.8 | 795.8 | 244.3 | 508.8 | 9098.0 | 828.7 |
| dense | 1 | 188.9 | 697.6 | 257.2 | 1091.3 | 22308.3 | 3891.8 |
| edge | 1 | 67.6 | 362.9 | 201.6 | 250.5 | 5452.8 | 562.5 |
| features | 1 | 210.7 | 1381.5 | 298.2 | 1147.0 | 37160.5 | 1883.9 |
| image | 1 | 590.6 | 3766.4 | 511.2 | 1629.3 | 55668.1 | 2183.2 |
| islands | 1 | 319.1 | 1140.4 | 297.1 | 554.1 | 5240.3 | 2300.0 |
| larger | 1 | 255.3 | 2496.5 | 430.0 | 1301.0 | 47410.6 | 4152.8 |
| long | 1 | 324.0 | 3929.5 | 583.2 | 1739.1 | 60798.2 | 7236.5 |
| medium | 1 | 132.6 | 661.2 | 937.5 | 1400.6 | 3543.0 | 6387.3 |
| offsets | 1 | 190.6 | 793.2 | 243.1 | 335.7 | 10178.7 | 894.8 |
| one | 1 | 133.8 | 1122.8 | 288.8 | 1112.9 | 46688.9 | 4374.1 |
| outlier | 1 | 292.2 | 817.5 | 244.6 | 426.1 | 10751.6 | 846.4 |
| pair | 1 | 49.7 | 355.3 | 207.8 | 505.3 | 14078.3 | 1926.8 |
| separated | 1 | 217.5 | 797.5 | 244.6 | 353.5 | 3563.6 | 814.7 |
| sixteen | 1 | 133.7 | 1114.4 | 309.4 | 2589.0 | 47959.5 | 5362.5 |
| tail | 1 | 190.0 | 1143.6 | 285.5 | 1506.1 | 49549.8 | 4498.0 |
| uneven | 1 | 296.9 | 1350.2 | 301.9 | 1568.1 | 24446.1 | 2065.5 |
| wide | 1 | 132.8 | 1115.8 | 289.8 | 1366.1 | 46777.3 | 4276.8 |
| widest | 1 | 223.1 | 1775.5 | 332.6 | 2282.3 | 81636.3 | 5133.5 |
| big | 12 | 187.2 | 2219.9 | 386.5 | 263.4 | 4837.5 | 1449.3 |
| borders | 12 | 118.9 | 519.2 | 242.2 | 173.0 | 1754.1 | 713.6 |
| clusters | 12 | 230.2 | 823.6 | 259.2 | 131.8 | 2191.5 | 833.9 |
| dense | 12 | 173.2 | 727.9 | 269.2 | 234.6 | 6002.5 | 1929.2 |
| edge | 12 | 69.2 | 381.1 | 213.8 | 85.2 | 1431.1 | 735.3 |
| features | 12 | 129.0 | 1469.9 | 308.5 | 268.6 | 7904.8 | 2172.9 |
| image | 12 | 251.9 | 4176.7 | 552.0 | 430.3 | 10873.0 | 1958.5 |
| islands | 12 | 265.1 | 1197.1 | 314.2 | 148.4 | 1450.4 | 1373.1 |
| larger | 12 | 147.0 | 2637.7 | 436.2 | 287.2 | 8947.0 | 2406.6 |
| long | 12 | 181.3 | 4242.7 | 622.8 | 343.5 | 11646.7 | 2559.5 |
| medium | 12 | 126.6 | 664.4 | 971.3 | 266.1 | 980.8 | 16572.8 |
| offsets | 12 | 172.4 | 844.4 | 265.3 | 108.0 | 2055.5 | 994.4 |
| one | 12 | 102.1 | 1191.0 | 312.0 | 250.2 | 9079.8 | 2526.8 |
| outlier | 12 | 236.9 | 854.7 | 263.0 | 130.5 | 2201.5 | 1722.5 |
| pair | 12 | 63.5 | 383.3 | 225.2 | 148.2 | 3248.8 | 3477.5 |
| separated | 12 | 199.3 | 878.8 | 262.1 | 99.7 | 1001.3 | 5079.5 |
| sixteen | 12 | 101.8 | 1170.8 | 323.0 | 500.3 | 9739.2 | 5927.4 |
| tail | 12 | 134.9 | 1238.5 | 306.5 | 298.7 | 8447.2 | 3637.7 |
| uneven | 12 | 314.4 | 1437.6 | 324.9 | 297.5 | 5037.8 | 1955.1 |
| wide | 12 | 102.8 | 1200.7 | 316.4 | 283.8 | 9037.4 | 3533.3 |
| widest | 12 | 130.3 | 1888.8 | 348.5 | 433.3 | 16662.9 | 4255.0 |

All 39 exported label sets matched the base in native and pure-Go
builds. In these synthetic comparisons GoAI led fitted prediction on
all 39 workloads at both worker counts. SciPy or scikit-learn built
the index faster on seven cases at one worker and one case at 12.
The one-worker borders fit was slower than the previous GoAI build
(128.5 versus 117.7 µs), and the native uneven fit was slower at 12
workers. Training allocated 365 KB versus 322 KB on separated.

The reverse-order repeat measured 9.68× on separated, 10.68× on islands,
4.09× on uneven and 2.67× on borders for one-worker native prediction.
For the same four cases the portable prediction ratios ranged from
3.56× to 4.39×. The portable uneven fit at 12 workers remained slower
at 0.72× in the repeat. These are workload-specific measurements on
one host. Performance depends on which search the data selects.

## Reproduction

Run from the repository root with the Python packages above and threadpoolctl.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 283eaabae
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
        -test.bench '^BenchmarkKNNWorkload$/(medium$|dense$|wide$|pair|tail|one|sixteen|larger|long|widest|edge|features|image|big|clusters|islands|borders|uneven|separated|offsets|outlier)' \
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

To reproduce the repeat logs, time both fit and prediction with a
150 ms target and run with 12 workers followed by one worker. Reverse
the timing order to after, before, before, after, after, before.
