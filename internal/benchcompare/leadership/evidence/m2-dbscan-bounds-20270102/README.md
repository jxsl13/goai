# Sparse DBSCAN radius filtering

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
SciPy 1.18.0 and NumPy 2.5.1. Nine cases use the existing
[sparse density fixtures](../m2-dbscan-csr-20270101/README.md).
The [generator](../../../../../classic/dbscan_workload_test.go)
adds Manhattan variants of scattered and popular with radius 0.83
and a 4096-row, 1024-column scattered Euclidean case named spread
with radius 0.55. All fits require seven samples including self.

## Search

Rows with support on several columns can share a feature and still
be too far apart. The optional value index computes the sum of the
two norms minus twice the shared contribution. For squared Euclidean
distance the contribution is the inner product. For Manhattan distance
it is the sum of common magnitudes where the signs agree. As in the
[k-NN bounds](../m2-knn-postings-20270102/README.md), the filter
allows rounding error relative to the uncorrected sum. A strict miss
is required for rejection. The original predicate checks survivors.

The index requires collision-free column lists, at most 32 entries
per row, a moderate radius and at least 256 observations. A sample
selects this path when multi-column searches often encounter distant
candidates. Long posting unions fall back to the original search.
Disjoint rows can be neighbors only if both are within radius of
zero. These rows can also establish a core point before constructing
the entire union. Cluster expansion still seeds in input order.

A separate shortcut checks for a common feature with repeated value.
Only rows verified to have that exact value can omit it from the
disjoint-support calculation. Missing or changed values force the
ordinary ordered merge. Neither sampling decision excludes a neighbor.

## Paired Go measurements

Timings in microseconds cover a complete fit, including construction
of the index. CSR uses preconverted inputs. Dense includes compression.
Medians use three interleaved 120 ms samples per build. Ratios divide
prior (348d54354) by new for the same operation. Pure compares CSR
using purego builds. All other columns use native ARM64. The final
columns report CSR heap allocation traffic per call.

| Case | Workers | Prior CSR | New CSR | Ratio | Prior dense | New dense | Ratio | Pure | Prior B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| localL2 | 1 | 601.4 | 601.5 | 1.00× | 925.1 | 939.1 | 0.99× | 1.00× | 253240 | 253304 |
| localL2 | 12 | 367.7 | 370.5 | 0.99× | 481.6 | 498.3 | 0.97× | 1.01× | 253272 | 253352 |
| localL1 | 1 | 606.9 | 606.1 | 1.00× | 915.3 | 930.1 | 0.98× | 1.00× | 273712 | 273776 |
| localL1 | 12 | 321.7 | 325.2 | 0.99× | 444.1 | 456.7 | 0.97× | 1.01× | 329018 | 329082 |
| wideL2 | 1 | 610.2 | 609.1 | 1.00× | 1110.4 | 1123.2 | 0.99× | 1.00× | 266808 | 266872 |
| wideL2 | 12 | 378.2 | 376.8 | 1.00× | 540.3 | 545.1 | 0.99× | 1.01× | 266826 | 266891 |
| wideL1 | 1 | 77.4 | 82.7 | 0.94× | 337.1 | 346.1 | 0.97× | 0.94× | 151408 | 151472 |
| wideL1 | 12 | 90.7 | 93.4 | 0.97× | 194.8 | 200.6 | 0.97× | 0.96× | 160121 | 160185 |
| overlap | 1 | 452.2 | 462.0 | 0.98× | 583.7 | 622.3 | 0.94× | 0.99× | 260648 | 260712 |
| overlap | 12 | 331.7 | 340.8 | 0.97× | 393.4 | 408.9 | 0.96× | 0.99× | 336438 | 336498 |
| many | 1 | 2948.2 | 2929.7 | 1.01× | 3451.3 | 3560.9 | 0.97× | 1.00× | 499256 | 499320 |
| many | 12 | 1446.2 | 1382.9 | 1.05× | 1527.4 | 1528.4 | 1.00× | 0.92× | 499329 | 499390 |
| smallNorm | 1 | 1541.8 | 1343.5 | 1.15× | 1787.2 | 1616.1 | 1.11× | 1.16× | 248112 | 248176 |
| smallNorm | 12 | 1232.8 | 1171.8 | 1.05× | 1355.2 | 1299.0 | 1.04× | 1.07× | 288836 | 288900 |
| scattered | 1 | 6589.3 | 1674.8 | 3.93× | 6873.3 | 2003.4 | 3.43× | 4.01× | 296232 | 421472 |
| scattered | 12 | 2825.5 | 741.4 | 3.81× | 2985.5 | 875.1 | 3.41× | 3.80× | 365364 | 532063 |
| popular | 1 | 1423.2 | 593.5 | 2.40× | 1798.0 | 1015.6 | 1.77× | 2.43× | 274232 | 274296 |
| popular | 12 | 696.9 | 378.7 | 1.84× | 849.9 | 511.5 | 1.66× | 1.82× | 274249 | 274314 |
| scatteredL1 | 1 | 11658.3 | 3084.7 | 3.78× | 11758.9 | 3456.3 | 3.40× | 3.78× | 292904 | 417888 |
| scatteredL1 | 12 | 3375.5 | 983.7 | 3.43× | 3477.2 | 1104.5 | 3.15× | 3.41× | 364591 | 528479 |
| popularL1 | 1 | 2477.4 | 1491.8 | 1.66× | 2841.8 | 1915.4 | 1.48× | 1.66× | 274232 | 274296 |
| popularL1 | 12 | 1017.5 | 691.7 | 1.47× | 1152.6 | 815.7 | 1.41× | 1.48× | 274248 | 274313 |
| spread | 1 | 23720.9 | 7955.1 | 2.98× | 24570.7 | 8939.7 | 2.75× | 3.00× | 632360 | 899936 |
| spread | 12 | 10772.8 | 4512.8 | 2.39× | 10471.1 | 4372.2 | 2.39× | 2.19× | 1021489 | 1484370 |

## Comparison with scikit-learn

The [driver](../../../dbscan_compare.py) measures native FitCSR
again on preconverted inputs. Go uses five 100 ms samples. Python
times five complete brute-force DBSCAN fits after warm-up. Medians
are microseconds per fit. Worker limits apply to GOMAXPROCS, native
thread pools and n_jobs. Actual scheduling can differ. The ratio
divides scikit-learn time by GoAI time. Core and noise are row counts.

| Case | Workers | Core | Noise | GoAI | scikit-learn | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| localL1 | 1 | 393 | 870 | 639.6 | 150013.2 | 234.55× |
| localL2 | 1 | 1478 | 203 | 623.0 | 13662.6 | 21.93× |
| many | 1 | 3663 | 174 | 3160.4 | 50966.7 | 16.13× |
| overlap | 1 | 2049 | 0 | 504.4 | 12244.1 | 24.27× |
| popular | 1 | 1848 | 102 | 663.4 | 18585.0 | 28.01× |
| popularL1 | 1 | 429 | 837 | 1619.3 | 168373.6 | 103.98× |
| scattered | 1 | 148 | 1765 | 2619.1 | 13090.4 | 5.00× |
| scatteredL1 | 1 | 23 | 1956 | 3151.3 | 137309.1 | 43.57× |
| smallNorm | 1 | 941 | 161 | 1567.1 | 8674.5 | 5.54× |
| spread | 1 | 837 | 2701 | 9916.5 | 48688.5 | 4.91× |
| wideL1 | 1 | 21 | 925 | 96.4 | 38638.1 | 400.94× |
| wideL2 | 1 | 1455 | 227 | 664.9 | 13603.2 | 20.46× |
| localL1 | 12 | 393 | 870 | 316.2 | 25794.8 | 81.57× |
| localL2 | 12 | 1478 | 203 | 445.8 | 21735.2 | 48.75× |
| many | 12 | 3663 | 174 | 1412.2 | 49447.0 | 35.01× |
| overlap | 12 | 2049 | 0 | 355.7 | 22259.2 | 62.57× |
| popular | 12 | 1848 | 102 | 374.8 | 22050.5 | 58.84× |
| popularL1 | 12 | 429 | 837 | 688.1 | 28464.8 | 41.37× |
| scattered | 12 | 148 | 1765 | 742.2 | 19878.9 | 26.78× |
| scatteredL1 | 12 | 23 | 1956 | 1000.4 | 24226.6 | 24.22× |
| smallNorm | 12 | 941 | 161 | 1166.0 | 20541.2 | 17.62× |
| spread | 12 | 837 | 2701 | 4432.9 | 42079.6 | 9.49× |
| wideL1 | 12 | 21 | 925 | 93.5 | 10729.3 | 114.70× |
| wideL2 | 12 | 1455 | 227 | 367.3 | 18084.5 | 49.23× |

## Tradeoffs

In the paired one-worker run, scattered CSR fit fell from 6.59 ms
to 1.67 ms and allocation traffic rose from 296,232 to 421,472 bytes.
The index adds a float64 per row and per stored entry, and each counting
worker can allocate a correction per row plus candidate storage.
Popular CSR fit fell from 1.42 ms to 0.59 ms. The wideL1 control
rose from 77.4 µs to 82.7 µs. Small timings can vary with scheduling.

The external driver ran separately. Scattered took 2.62 ms there
at one worker. The fastest relative result, wideL1, reflects a cheap
existing early exit with very short candidate lists. That shortcut
predates this change.

## Verification

The native and portable outputs from both APIs matched the prior
build byte for byte. The Python driver requires identical labels
and core indices. The [radius tests](../../../../../classic/dbscan_csr_bound_test.go)
check candidate coverage and pairwise predicates against exhaustive
distances, including changed or missing common values, duplicate rows,
extreme features and adjacent floating-point thresholds. The existing
border tests cover input-order ownership.

| Workers | Native | Pure Go | External controls |
|---|---|---|---|
| 1 | [log](dr-p1.txt) | [log](drpurego-p1.txt) | [CSV](drext1.csv) |
| 12 | [log](dr-p12.txt) | [log](drpurego-p12.txt) | [CSV](drext12.csv) |

## Reproduction

Run at the repository root with the packages above and threadpoolctl.
Copy the extended fixture generator into the disposable prior checkout.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" 348d54354
cp classic/dbscan_workload_test.go "$tmp/prior/classic/"
for tag in '' purego; do
  (cd "$tmp/prior" && go test -tags="$tag" -c ./classic -o "$tmp/base$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  for phase in base new; do
    for test in DBSCANCSR SparseDensity; do
      dir="$tmp/$phase$tag$test"
      mkdir "$dir"
      GOAI_DBSCAN_DIR="$dir" "$tmp/$phase$tag.test" -test.run "^TestExport$test$"
      diff -qr "$tmp/baseDBSCANCSR" "$dir"
    done
  done
  for p in 1 12; do
    for phase in base new new base base new; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^Benchmark(DBSCANCSR|SparseDensity)$' -test.benchmem -test.benchtime 120ms
    done > "$tmp/dr$tag-p$p.txt"
  done
done
git -C "$tmp/prior" restore classic/dbscan_workload_test.go
git worktree remove "$tmp/prior"
for p in 1 12; do
  LOKY_MAX_CPU_COUNT=12 python3 internal/benchcompare/dbscan_compare.py \
    "$tmp/new.test" --csr --workers "$p" --rounds 5 > "$tmp/drext$p.csv"
done
```
