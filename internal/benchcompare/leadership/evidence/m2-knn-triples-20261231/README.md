# Batched packed Euclidean k-NN on Apple M2 Pro

Go 1.27.5 darwin/arm64, SciPy 1.18.0, scikit-learn 1.9.0,
NumPy 2.5.1. The main fixtures use fixed-seed uniform float64 rows,
disjoint queries and cyclic labels. The image case uses 784 synthetic
features per sample. The CSVs include the dimensions and worker limits.

On Apple ARM64 with byte dot products, three queries share a scan of
the training codes. Each query retains independent lane minima, distance
bounds and an exact heap. A narrow projected range, an unencodable query
or a large encoding error sends the group through individual searches.
Only complete tiles contribute to the initial upper bounds. The final
partial tile is scanned separately. Full precision verification interleaves
four independent sums without changing their feature order.

The packed k-NN index now supports up to 1024 features on eligible
64-bit builds. The DBSCAN limit remains 128. At 129 features and above
the baseline uses a ball tree, so these changes affect both fit and
prediction. Previously packed cases use the same fitting algorithm.
The portable implementation verifies four candidates together but
does not run the three-query ARM64 kernel.

The three-query path can reuse up to 48 KiB of score storage per worker,
up from 16 KiB, plus three heaps holding up to 16 neighbors each.
The tables report allocation traffic on repeated calls. These figures
do not represent peak memory use or the size of the fitted index.

Each paired log contains three samples per build in alternating order
using 100 ms targets. Times and allocation counts are native one-worker
medians. Ratios divide the median from 7db7c74c3 by the new median at
matching worker limits and build tags. Timing variation on a shared
machine is particularly visible in short fit measurements.

## Fit

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| big | 19908.4 | 1049.7 | 18.97× | 5.71× | 7.27× | 3.63× | 1091744 | 1121784 |
| dense | 364.5 | 192.3 | 1.90× | 1.07× | 0.98× | 0.70× | 182552 | 182552 |
| edge | 2496.5 | 162.5 | 15.37× | 6.84× | 6.96× | 4.55× | 194816 | 180856 |
| features | 11732.6 | 531.4 | 22.08× | 9.78× | 8.49× | 5.46× | 596128 | 589304 |
| image | 33223.0 | 1608.9 | 20.65× | 10.77× | 8.28× | 4.60× | 1747544 | 1693104 |
| larger | 790.6 | 669.1 | 1.18× | 1.09× | 1.00× | 1.53× | 716792 | 716792 |
| long | 944.8 | 908.4 | 1.04× | 0.92× | 1.00× | 1.39× | 936696 | 936696 |
| medium | 157.9 | 133.7 | 1.18× | 0.97× | 1.00× | 0.84× | 132920 | 132920 |
| one | 350.7 | 338.4 | 1.04× | 1.07× | 0.98× | 1.15× | 364536 | 364536 |
| pair | 160.9 | 118.4 | 1.36× | 1.05× | 0.97× | 0.90× | 135928 | 135928 |
| sixteen | 466.5 | 328.5 | 1.42× | 1.03× | 0.98× | 1.09× | 364576 | 364576 |
| tail | 598.3 | 399.8 | 1.50× | 1.02× | 1.00× | 1.00× | 364536 | 364536 |
| wide | 346.4 | 332.7 | 1.04× | 1.05× | 0.97× | 0.77× | 364536 | 364536 |
| widest | 741.5 | 561.4 | 1.32× | 1.00× | 0.98× | 1.44× | 629240 | 629240 |

## Predict

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| big | 45109.8 | 1698.6 | 26.56× | 19.13× | 4.23× | 4.71× | 976 | 1070 |
| dense | 1440.1 | 1130.7 | 1.27× | 1.74× | 1.00× | 0.80× | 4391 | 4707 |
| edge | 7966.3 | 332.9 | 23.93× | 12.47× | 4.19× | 3.19× | 1133 | 1172 |
| features | 60115.5 | 1568.2 | 38.34× | 23.54× | 4.90× | 3.96× | 2320 | 2515 |
| image | 92977.4 | 2497.0 | 37.24× | 18.23× | 4.66× | 4.08× | 1324 | 1706 |
| larger | 2980.5 | 1559.5 | 1.91× | 1.96× | 1.01× | 0.76× | 2570 | 2826 |
| long | 3119.4 | 2164.8 | 1.44× | 1.19× | 0.99× | 0.70× | 2582 | 3120 |
| medium | 1424.5 | 1402.3 | 1.02× | 1.09× | 0.98× | 1.21× | 4181 | 4214 |
| one | 2697.7 | 1369.2 | 1.97× | 1.78× | 0.99× | 0.84× | 4548 | 4779 |
| pair | 949.8 | 675.9 | 1.41× | 1.17× | 1.01× | 1.06× | 4245 | 4350 |
| sixteen | 5462.0 | 2857.1 | 1.91× | 1.59× | 1.08× | 0.87× | 5028 | 5475 |
| tail | 3557.8 | 1779.0 | 2.00× | 1.92× | 1.02× | 0.97× | 4687 | 4990 |
| wide | 3198.6 | 1622.8 | 1.97× | 1.84× | 1.00× | 1.11× | 4618 | 4901 |
| widest | 5819.9 | 2702.0 | 2.15× | 2.29× | 1.02× | 0.80× | 5020 | 5371 |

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
| big | 1 | 1116.3 | 2261.0 | 499.6 | 1766.3 | 31976.1 | 1336.5 |
| dense | 1 | 206.5 | 739.4 | 279.4 | 1190.3 | 23885.0 | 4278.7 |
| edge | 1 | 173.0 | 382.6 | 217.1 | 343.2 | 5834.9 | 633.4 |
| features | 1 | 557.4 | 1503.4 | 315.4 | 1632.4 | 42292.1 | 2148.5 |
| image | 1 | 1680.4 | 4198.7 | 530.0 | 2585.6 | 68012.0 | 2465.9 |
| larger | 1 | 715.3 | 2682.3 | 442.3 | 1604.6 | 50581.4 | 4565.6 |
| long | 1 | 971.4 | 4189.8 | 621.0 | 2220.2 | 66321.4 | 7670.7 |
| medium | 1 | 145.5 | 668.7 | 1006.9 | 1496.2 | 3640.4 | 7154.5 |
| one | 1 | 359.9 | 1134.1 | 297.0 | 1410.9 | 48809.7 | 4019.2 |
| pair | 1 | 128.4 | 368.2 | 223.0 | 704.1 | 14307.1 | 2094.2 |
| sixteen | 1 | 361.8 | 1128.4 | 312.0 | 3063.7 | 50634.5 | 5435.0 |
| tail | 1 | 412.5 | 1173.4 | 299.9 | 1847.8 | 50461.8 | 4543.4 |
| wide | 1 | 359.0 | 1146.9 | 295.4 | 1750.5 | 47403.1 | 4334.7 |
| widest | 1 | 595.1 | 1808.8 | 340.1 | 2791.0 | 83018.0 | 5191.7 |
| big | 12 | 813.9 | 2212.2 | 385.6 | 339.7 | 4296.8 | 1413.7 |
| dense | 12 | 208.7 | 723.9 | 277.7 | 332.1 | 4258.2 | 2082.3 |
| edge | 12 | 156.8 | 378.3 | 213.0 | 97.5 | 1328.3 | 919.6 |
| features | 12 | 400.8 | 1450.7 | 311.9 | 335.8 | 6096.6 | 1726.2 |
| image | 12 | 991.9 | 3935.8 | 534.0 | 589.4 | 9587.3 | 2241.3 |
| larger | 12 | 426.2 | 2606.9 | 445.9 | 315.6 | 8022.5 | 2385.6 |
| long | 12 | 551.1 | 4153.0 | 614.6 | 417.5 | 10527.0 | 3055.8 |
| medium | 12 | 241.7 | 919.2 | 1273.0 | 1043.3 | 944.5 | 16901.8 |
| one | 12 | 266.9 | 1164.5 | 311.2 | 274.5 | 7416.2 | 2899.4 |
| pair | 12 | 116.4 | 362.1 | 228.2 | 164.4 | 2849.3 | 1561.0 |
| sixteen | 12 | 265.8 | 1158.4 | 336.8 | 473.9 | 7697.8 | 4158.0 |
| tail | 12 | 306.5 | 1197.9 | 310.2 | 336.6 | 7811.5 | 3010.6 |
| wide | 12 | 315.7 | 1170.2 | 302.0 | 374.1 | 7590.6 | 2940.9 |
| widest | 12 | 364.5 | 1878.8 | 360.0 | 480.1 | 15129.7 | 4724.5 |

GoAI led prediction for 12 of these 14 shapes at one worker. Scikit-learn
led the image and big cases. At 12 workers GoAI led 13 cases and trailed
on the eight-feature medium control. Fit costs remain higher than
scikit-learn on several shapes, including image and big. The synthetic
manyClasses control uses a distinct class for every row and triggers a
scikit-learn warning about high cardinality.

The Go fixture exports matched byte for byte between both revisions in
native and pure-Go builds. Additional tests compare integer scores and
minima directly with three separate scans, and compare exact ranks,
weighted regression and probabilities against exhaustive search.

The reverse-order repeat measured 2.09× for 128 features and 38.91×
for 784 features at one worker on ARM64. The eight-feature control
was 0.93× on repeat. Portable 12-worker results varied, including
a 0.80× initial ratio and a 0.93× repeat for 128 features. The four
newly packed widths improved in both portable runs at both worker
limits. The timing tables above retain the initial measurements.

## Reproduction

Run from the repository root with the Python packages above and threadpoolctl.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 7db7c74c3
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
        -test.bench '^BenchmarkKNNWorkload$/(medium$|dense$|wide$|pair|tail|one|sixteen|larger|long|widest|edge|features|image|big)' \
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

To reproduce the repeat logs, time prediction only by adding
`/Predict` to the benchmark pattern, use a 150 ms target and run with
12 workers followed by one worker. Reverse the timing order to after,
before, before, after, after, before. For a kernel-only comparison run
`go test ./classic -run '^$' -bench '^BenchmarkDotThree$'` on supported
Apple ARM64 CPUs.
