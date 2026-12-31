# Packed k-NN index construction on Apple M2 Pro

Go 1.27.5 darwin/arm64, SciPy 1.18.0, scikit-learn 1.9.0,
NumPy 2.5.1. The main fixtures use fixed-seed uniform float64 rows,
disjoint queries and cyclic labels. The image case uses 784 synthetic
features. The CSVs list dimensions, sample counts, k and worker limits.

Four additional cases stress index selection. Clusters uses three
Gaussian populations. Offsets adds a constant to each feature cycling
from zero through seven. Outlier moves the final feature of the last
training row outside the sampled range. Separated places rows in three
narrow boxes. The benchmarks measure implementation cost.

On eligible Apple ARM64 CPUs, the index tries a common center and scale
for wide inputs. The sample proposes the interval. Each training row is
checked against the bytes actually stored. When a coordinate falls
outside the encoding range, the error check rejects the attempt and a
full range pass reuses the allocated buffers. Both native and pure-Go
builds can omit sorting when sampled projections are concentrated.
A single bin still covers all training rows. Inputs unsuitable for the
packed index can use the existing tree path.

Each paired log contains three samples per build in alternating order
using 100 ms targets. Times and allocation traffic are native one-worker
medians. Ratios divide the median from b49187e50 by the new median at
matching worker limits and build tags. Timing variation on a shared
machine is particularly visible in short measurements.

## Fit

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| big | 1046.3 | 420.4 | 2.49× | 4.30× | 1.38× | 1.31× | 1121784 | 1103320 |
| clusters | 294.4 | 278.1 | 1.06× | 1.08× | 1.02× | 1.03× | 322040 | 322040 |
| dense | 189.2 | 198.1 | 0.95× | 1.03× | 0.99× | 0.99× | 182552 | 182552 |
| edge | 160.4 | 68.8 | 2.33× | 2.18× | 1.35× | 1.37× | 180856 | 176216 |
| features | 526.5 | 220.0 | 2.39× | 2.97× | 1.34× | 1.27× | 589304 | 581080 |
| image | 1629.8 | 631.1 | 2.58× | 4.06× | 1.35× | 1.26× | 1693104 | 1675920 |
| larger | 659.0 | 267.8 | 2.46× | 2.87× | 1.42× | 1.30× | 716792 | 699352 |
| long | 871.2 | 334.7 | 2.60× | 2.99× | 0.96× | 0.96× | 936696 | 895192 |
| medium | 135.2 | 137.4 | 0.98× | 1.03× | 0.97× | 0.97× | 132920 | 132920 |
| offsets | 295.8 | 196.0 | 1.51× | 1.44× | 1.39× | 1.35× | 322040 | 317896 |
| one | 352.0 | 136.2 | 2.58× | 2.67× | 1.43× | 1.33× | 364536 | 355288 |
| outlier | 305.1 | 298.0 | 1.02× | 1.05× | 1.39× | 1.33× | 330872 | 326800 |
| pair | 116.8 | 51.2 | 2.28× | 2.01× | 1.00× | 1.01× | 135928 | 130520 |
| separated | 304.7 | 290.2 | 1.05× | 1.13× | 1.00× | 1.03× | 322040 | 322040 |
| sixteen | 335.6 | 138.1 | 2.43× | 2.53× | 1.42× | 1.33× | 364576 | 355328 |
| tail | 389.1 | 192.8 | 2.02× | 2.42× | 0.98× | 1.00× | 364536 | 355288 |
| wide | 330.3 | 136.7 | 2.42× | 2.78× | 1.44× | 1.33× | 364536 | 355288 |
| widest | 553.5 | 230.6 | 2.40× | 2.98× | 1.32× | 1.23× | 629240 | 618968 |

## Predict

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| big | 1095.2 | 1061.3 | 1.03× | 1.00× | 1.00× | 1.01× | 1009 | 1009 |
| clusters | 518.9 | 518.8 | 1.00× | 0.97× | 0.99× | 0.96× | 1183 | 1183 |
| dense | 1105.7 | 1119.9 | 0.99× | 0.98× | 0.98× | 1.00× | 4707 | 4707 |
| edge | 259.1 | 257.1 | 1.01× | 1.00× | 0.96× | 0.97× | 1165 | 1164 |
| features | 1192.8 | 1171.5 | 1.02× | 1.02× | 0.95× | 1.02× | 2423 | 2426 |
| image | 1733.8 | 1676.7 | 1.03× | 0.99× | 0.99× | 1.02× | 1552 | 1528 |
| larger | 1338.5 | 1328.0 | 1.01× | 1.05× | 0.96× | 1.00× | 2754 | 2747 |
| long | 1950.2 | 1774.2 | 1.10× | 1.15× | 0.94× | 1.05× | 3020 | 2952 |
| medium | 1410.2 | 1463.7 | 0.96× | 0.95× | 0.99× | 0.93× | 4214 | 4214 |
| offsets | 352.2 | 338.1 | 1.04× | 0.96× | 0.99× | 0.97× | 1211 | 1207 |
| one | 1180.3 | 1135.1 | 1.04× | 1.02× | 0.97× | 1.01× | 4720 | 4704 |
| outlier | 439.2 | 437.4 | 1.00× | 0.90× | 0.99× | 1.01× | 1229 | 1228 |
| pair | 600.4 | 512.8 | 1.17× | 1.05× | 0.98× | 0.99× | 4333 | 4317 |
| separated | 3459.2 | 3521.4 | 0.98× | 0.97× | 1.01× | 0.99× | 1216 | 1216 |
| sixteen | 2665.5 | 2631.4 | 1.01× | 1.02× | 0.96× | 1.00× | 5386 | 5386 |
| tail | 1680.4 | 1524.7 | 1.10× | 0.98× | 0.97× | 1.01× | 4903 | 4875 |
| wide | 1407.5 | 1409.2 | 1.00× | 1.00× | 0.97× | 1.02× | 4824 | 4817 |
| widest | 2331.8 | 2337.5 | 1.00× | 1.04× | 0.92× | 1.04× | 5208 | 5228 |

## SciPy and scikit-learn

Independent five-sample medians in microseconds on the same float64
rows. GOMAXPROCS, cKDTree workers, sklearn n_jobs and native thread pool
limits match. Python measures one call per sample after warmup. Go uses
a 100 ms benchmark target. Query times include uniform voting. SciPy
uses exact cKDTree search followed by NumPy voting. Its build time
covers the spatial index alone. Both classifiers also encode labels.
The CSV files include all 36 cases, including the unchanged controls.
Every timed Python prediction must match the Go labels exactly.

| Case | Workers | Go fit | SciPy index | sklearn fit | Go predict | SciPy predict | sklearn predict |
|---|---:|---:|---:|---:|---:|---:|---:|
| big | 1 | 416.0 | 2105.9 | 372.7 | 1043.8 | 26815.1 | 1416.2 |
| clusters | 1 | 274.4 | 794.1 | 250.3 | 515.5 | 9093.9 | 827.2 |
| dense | 1 | 188.6 | 691.2 | 258.6 | 1089.3 | 22317.6 | 3879.9 |
| edge | 1 | 70.1 | 368.2 | 214.1 | 255.6 | 5460.2 | 574.8 |
| features | 1 | 225.1 | 1427.4 | 297.3 | 1158.6 | 38137.1 | 1904.0 |
| image | 1 | 628.8 | 3853.2 | 530.1 | 1668.4 | 58808.7 | 2454.8 |
| larger | 1 | 261.4 | 2501.8 | 432.0 | 1310.5 | 48084.3 | 4207.3 |
| long | 1 | 331.8 | 4009.3 | 592.2 | 1750.1 | 62170.2 | 7300.1 |
| medium | 1 | 134.9 | 665.1 | 942.1 | 1398.6 | 3536.5 | 6470.7 |
| offsets | 1 | 194.7 | 782.6 | 250.2 | 340.0 | 10213.4 | 930.7 |
| one | 1 | 135.9 | 1114.9 | 289.4 | 1128.5 | 46974.1 | 4034.7 |
| outlier | 1 | 301.2 | 814.4 | 246.5 | 438.9 | 10722.5 | 853.2 |
| pair | 1 | 50.7 | 353.1 | 214.1 | 503.4 | 14312.5 | 1968.2 |
| separated | 1 | 283.7 | 784.1 | 252.7 | 3487.9 | 3576.5 | 822.0 |
| sixteen | 1 | 140.9 | 1111.3 | 358.5 | 2597.8 | 48371.1 | 5401.9 |
| tail | 1 | 194.7 | 1148.6 | 294.4 | 1526.2 | 50298.9 | 4534.5 |
| wide | 1 | 134.5 | 1114.2 | 292.8 | 1362.2 | 47459.5 | 4308.2 |
| widest | 1 | 227.0 | 1795.0 | 337.4 | 2310.8 | 82570.5 | 5167.4 |
| big | 12 | 196.4 | 2241.6 | 408.0 | 288.7 | 4801.6 | 1490.1 |
| clusters | 12 | 238.3 | 821.1 | 275.7 | 131.0 | 1886.8 | 650.4 |
| dense | 12 | 176.8 | 727.5 | 306.1 | 244.6 | 4721.5 | 1655.5 |
| edge | 12 | 70.0 | 392.9 | 220.5 | 86.6 | 1283.6 | 950.2 |
| features | 12 | 130.2 | 1531.4 | 334.3 | 282.0 | 6708.4 | 1289.2 |
| image | 12 | 239.5 | 4401.9 | 580.9 | 441.4 | 11644.9 | 2121.9 |
| larger | 12 | 152.2 | 2644.7 | 446.1 | 332.6 | 8256.4 | 2144.2 |
| long | 12 | 192.5 | 4155.5 | 637.8 | 429.5 | 10910.3 | 2558.2 |
| medium | 12 | 128.4 | 881.5 | 1212.4 | 299.9 | 912.0 | 16881.8 |
| offsets | 12 | 167.0 | 823.4 | 266.1 | 114.8 | 1925.2 | 1068.2 |
| one | 12 | 105.9 | 1199.3 | 355.5 | 264.3 | 9025.0 | 2380.1 |
| outlier | 12 | 236.2 | 852.9 | 263.4 | 150.1 | 2445.8 | 1182.8 |
| pair | 12 | 67.8 | 365.6 | 227.1 | 129.6 | 3148.5 | 1633.1 |
| separated | 12 | 238.7 | 830.9 | 265.8 | 767.2 | 1035.0 | 1022.1 |
| sixteen | 12 | 106.6 | 1252.4 | 357.8 | 553.6 | 9155.2 | 4122.5 |
| tail | 12 | 132.1 | 1202.2 | 312.0 | 341.4 | 9372.3 | 3068.9 |
| wide | 12 | 103.6 | 1222.3 | 321.0 | 318.0 | 9148.4 | 2854.9 |
| widest | 12 | 131.2 | 2067.6 | 372.0 | 554.7 | 15377.3 | 4296.1 |

All 36 exported label sets matched the previous Go build in native
and pure-Go mode, and both reference implementations. At one worker
GoAI led fitted prediction on 35 cases. The new separated case took
3.49 ms compared with scikit-learn's 0.82 ms. At 12 workers GoAI
led fitted prediction on all 36 in this run.

For 784 and 1024 features the one-worker fit medians remained higher
than scikit-learn's. At 12 workers both were lower. Against the previous
GoAI revision, the reverse-order repeat measured fit speedups of 2.84×
and 2.50× at one worker, and 4.57× and 4.40× at 12 workers. These are
fit improvements. Prediction medians varied by workload. Outlier
prediction measured 0.90× in the first 12-worker run and 0.99× on repeat.
The late outlier can require a second pass over the training rows.
The same storage is reused in that case.

In the portable reverse-order run, fitting image and big at 12 workers
improved 1.30× and 1.38× respectively. Their prediction ratios were
0.93× and 0.92× in that repeat, versus 1.02× and 1.01× originally.
These measurements do not show a reliable portable prediction gain.

## Reproduction

Run from the repository root with the Python packages above and threadpoolctl.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" b49187e50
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
        -test.bench '^BenchmarkKNNWorkload$/(medium$|dense$|wide$|pair|tail|one|sixteen|larger|long|widest|edge|features|image|big|clusters|separated|offsets|outlier)' \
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
