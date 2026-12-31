# Refining Euclidean k-NN candidates on Apple M2 Pro

Go 1.27.5 darwin/arm64, SciPy 1.18.0, scikit-learn 1.9.0,
NumPy 2.5.1. The main fixtures use fixed-seed uniform float64 rows,
disjoint queries and cyclic labels. The image case uses 784 synthetic
features per sample. The CSVs include the dimensions and worker limits.

At 128 or more features, the first pass verifies the closest encoded
rows through the kth smallest lane minimum. This always includes at
least k training points because the lanes are disjoint. The float64
heap then supplies a tighter search radius. A second pass checks
remaining candidates within the conservative error bound. The tests
include a dataset where the true winner only appears in this second
pass. Short groups of candidate distances are accumulated independently
in feature order.

The native Apple ARM64 path encodes query coordinates in groups of 16
and shares four query words per vector load in the three-query scan.
Queries outside the training range are clamped before computing the
encoding residual. Exceptional inputs are rechecked with scalar guards.
Portable builds share the verification changes. The fitted index layout,
maximum scratch dimensions and training algorithm remain unchanged.

Each paired log contains three samples per build in alternating order
using 100 ms targets. Times and allocation counts are native one-worker
medians. Ratios divide the median from 356091686 by the new median at
matching worker limits and build tags. Timing variation on a shared
machine is particularly visible in short fit measurements.

## Fit

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| big | 1019.5 | 1014.9 | 1.00× | 1.01× | 1.00× | 1.01× | 1121784 | 1121784 |
| dense | 188.3 | 188.5 | 1.00× | 1.00× | 1.00× | 1.01× | 182552 | 182552 |
| edge | 157.4 | 157.4 | 1.00× | 1.00× | 1.00× | 1.00× | 180856 | 180856 |
| features | 509.8 | 509.1 | 1.00× | 1.01× | 1.00× | 1.00× | 589304 | 589304 |
| image | 1462.6 | 1459.3 | 1.00× | 1.01× | 1.00× | 1.00× | 1693104 | 1693104 |
| larger | 641.9 | 642.8 | 1.00× | 1.00× | 1.00× | 1.00× | 716792 | 716792 |
| long | 855.2 | 852.4 | 1.00× | 1.02× | 0.99× | 1.01× | 936696 | 936696 |
| medium | 133.3 | 132.8 | 1.00× | 1.01× | 1.00× | 1.00× | 132920 | 132920 |
| one | 329.0 | 329.7 | 1.00× | 0.99× | 1.00× | 1.00× | 364536 | 364536 |
| pair | 115.3 | 115.8 | 1.00× | 0.99× | 1.00× | 1.00× | 135928 | 135928 |
| sixteen | 327.7 | 328.5 | 1.00× | 1.01× | 1.00× | 0.99× | 364576 | 364576 |
| tail | 378.1 | 379.0 | 1.00× | 1.00× | 1.00× | 0.99× | 364536 | 364536 |
| wide | 328.0 | 329.3 | 1.00× | 1.01× | 1.00× | 1.00× | 364536 | 364536 |
| widest | 544.8 | 546.5 | 1.00× | 1.00× | 1.00× | 1.00× | 629240 | 629240 |

## Predict

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| big | 1664.3 | 1068.9 | 1.56× | 1.32× | 1.08× | 1.06× | 1067 | 1009 |
| dense | 1114.0 | 1090.8 | 1.02× | 1.01× | 1.00× | 1.00× | 4707 | 4707 |
| edge | 325.7 | 257.7 | 1.26× | 1.14× | 1.04× | 1.03× | 1172 | 1164 |
| features | 1531.0 | 1166.5 | 1.31× | 1.20× | 1.02× | 1.02× | 2500 | 2418 |
| image | 2396.9 | 1670.3 | 1.44× | 1.29× | 1.03× | 1.03× | 1683 | 1522 |
| larger | 1500.7 | 1321.5 | 1.14× | 1.10× | 1.00× | 1.00× | 2817 | 2740 |
| long | 2090.0 | 1921.1 | 1.09× | 1.05× | 1.00× | 1.00× | 3067 | 2992 |
| medium | 1395.6 | 1399.8 | 1.00× | 0.99× | 1.01× | 1.00× | 4214 | 4214 |
| one | 1341.6 | 1147.5 | 1.17× | 1.12× | 1.00× | 1.00× | 4772 | 4704 |
| pair | 659.7 | 597.2 | 1.10× | 1.10× | 1.01× | 1.01× | 4346 | 4333 |
| sixteen | 2836.3 | 2629.5 | 1.08× | 1.07× | 1.01× | 1.00× | 5475 | 5360 |
| tail | 1731.5 | 1536.8 | 1.13× | 1.07× | 1.00× | 1.01× | 4955 | 4875 |
| wide | 1596.1 | 1395.1 | 1.14× | 1.11× | 1.00× | 1.00× | 4892 | 4817 |
| widest | 2628.9 | 2297.3 | 1.14× | 1.14× | 1.01× | 1.01× | 5344 | 5208 |

## SciPy and scikit-learn

Independent five-sample medians in microseconds on the same float64
rows. GOMAXPROCS, cKDTree workers, sklearn n_jobs and native thread pool
limits match. Python measures one call per sample after warmup. Go uses
a 100 ms benchmark target. Query times include uniform voting. SciPy
uses exact cKDTree search followed by NumPy voting. Its build time
covers the spatial index alone. Both classifiers also encode labels.
The CSV files include all 32 cases, including the unchanged controls.
Every timed Python prediction must match the Go labels exactly.

| Case | Workers | Go fit | SciPy index | sklearn fit | Go predict | SciPy predict | sklearn predict |
|---|---:|---:|---:|---:|---:|---:|---:|
| big | 1 | 1008.3 | 2103.9 | 366.6 | 1066.9 | 25964.3 | 1161.6 |
| dense | 1 | 188.2 | 689.2 | 258.0 | 1087.4 | 22281.2 | 3874.3 |
| edge | 1 | 158.9 | 362.5 | 202.5 | 254.1 | 5443.1 | 562.2 |
| features | 1 | 507.8 | 1392.0 | 292.3 | 1161.4 | 37417.4 | 1884.9 |
| image | 1 | 1421.6 | 3741.8 | 509.0 | 1655.4 | 54747.8 | 2156.3 |
| larger | 1 | 641.3 | 2487.6 | 419.6 | 1314.0 | 47660.5 | 4144.8 |
| long | 1 | 849.2 | 3931.2 | 581.4 | 1911.1 | 60789.7 | 7215.1 |
| medium | 1 | 132.6 | 652.5 | 938.5 | 1394.4 | 3525.9 | 6379.4 |
| one | 1 | 329.2 | 1116.3 | 288.8 | 1148.3 | 46223.2 | 3964.9 |
| pair | 1 | 115.3 | 353.6 | 212.2 | 588.0 | 14121.3 | 1920.7 |
| sixteen | 1 | 329.1 | 1117.8 | 307.3 | 2624.9 | 47885.6 | 5354.3 |
| tail | 1 | 378.8 | 1156.8 | 285.5 | 1532.2 | 49467.3 | 4477.7 |
| wide | 1 | 326.8 | 1115.2 | 283.5 | 1389.8 | 46548.0 | 4271.9 |
| widest | 1 | 543.6 | 1782.5 | 330.0 | 2281.6 | 81334.5 | 5130.3 |
| big | 12 | 796.0 | 2221.5 | 392.2 | 257.0 | 5040.8 | 2290.0 |
| dense | 12 | 162.5 | 755.6 | 273.6 | 235.3 | 5447.3 | 2344.5 |
| edge | 12 | 151.6 | 393.2 | 220.3 | 82.8 | 1509.7 | 1892.5 |
| features | 12 | 369.5 | 1486.1 | 310.8 | 255.3 | 8127.4 | 2413.5 |
| image | 12 | 923.3 | 4228.0 | 525.3 | 371.6 | 11505.0 | 2241.1 |
| larger | 12 | 422.7 | 2622.2 | 441.8 | 282.0 | 9069.2 | 2710.6 |
| long | 12 | 550.5 | 4164.5 | 620.7 | 377.8 | 13301.9 | 4014.1 |
| medium | 12 | 127.0 | 676.4 | 1018.6 | 272.3 | 1173.3 | 16805.8 |
| one | 12 | 268.9 | 1169.0 | 304.5 | 246.8 | 8553.5 | 3080.8 |
| pair | 12 | 120.0 | 377.9 | 225.1 | 141.9 | 3347.8 | 1632.7 |
| sixteen | 12 | 266.7 | 1171.6 | 322.1 | 442.8 | 9033.6 | 3937.8 |
| tail | 12 | 291.9 | 1208.9 | 303.5 | 299.1 | 9122.9 | 2791.7 |
| wide | 12 | 262.4 | 1163.8 | 302.0 | 278.5 | 8759.5 | 2887.7 |
| widest | 12 | 373.4 | 1858.5 | 354.0 | 418.0 | 14768.1 | 4406.4 |

GoAI led fitted prediction on all 32 synthetic cases at both worker
limits in this comparison. The smallest lead over the faster reference
was 1.09× on big at one worker. This does not establish a general lead
for other machines or data distributions. Scikit-learn still fit image
and big faster at both worker counts. All 32 exported label sets matched
the previous Go build and both Python references.

The reverse-order repeat measured 1.44× on image and 1.54× on big
against the previous Go build at one worker. At 12 workers the same
ratios were 1.33× and 1.36×. In the separate geometry runs, some
12-worker controls were slower by up to 14% on the initial run.
The repeat ratios ranged from 0.99× to 1.08×. With one worker,
512 rows at 20 features went from 1.06× initially to 0.94× on repeat.
The tables retain the initial results and the logs include both runs.

## Reproduction

Run from the repository root with the Python packages above and threadpoolctl.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 356091686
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
        -test.bench '^BenchmarkKNNWorkload$/(medium$|dense$|wide$|pair|tail|one|sixteen|larger|long|widest|edge|features|image|big)' \
        -test.benchmem -test.benchtime=100ms
    done
    if [ -z "$tag" ]; then
      VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_knn_workloads.py \
        "$tmp/after" --workers "$w" --include-fit
    fi
  done
done
git worktree remove "$tmp/base"
```

For the geometry logs repeat the native timing loop with
`-test.bench '^BenchmarkKNNIndexGeometry$/.*/Predict'`. The geometry
names encode training rows, features and input distribution. Each
prediction batch contains 128 queries.

To reproduce the repeat logs, time prediction only by adding
`/Predict` to the benchmark pattern, use a 150 ms target and run with
12 workers followed by one worker. Reverse the timing order to after,
before, before, after, after, before. For a kernel-only comparison run
`go test ./classic -run '^$' -bench '^BenchmarkDotThree$'` on supported
Apple ARM64 CPUs.

For the recheck logs repeat the geometry benchmark with the same
reversed order and 150 ms target used for the other repeats.
