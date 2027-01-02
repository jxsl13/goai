# Sparse DBSCAN near the origin

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
SciPy 1.18.0 and NumPy 2.5.1. The twelve original
[neighborhood fixtures](../m2-dbscan-neighborhoods-20270102/README.md)
are unchanged. Four additional cases use the same fixed seed and
[generator](../../../../../classic/dbscan_workload_test.go).
Each fit requires seven samples including the point itself.

Native smallNorm fell from 1.07 to 0.42 ms at one worker and from
0.91 to 0.34 ms at twelve. The halfNorm case improved by 3.55×
and 4.42× respectively. Twelve-worker allocation traffic on halfNorm
fell by about 53 KB per fit. The one-worker allSmall case used about
2 KB more. The independent single-worker comparison measured 18.88×
against sklearn on smallNorm. The tighter edgeNorm case kept the
existing sign index and measured 9.68×.

## Inputs

The generator starts each row with a group coordinate close to one
and makes five small random draws with replacement in the second
half of the feature space. The following cases remove that group
coordinate in a fraction of rows. A row is small only if its actual
distance from the origin is at most the radius.

| Case | Rows | Features | Metric | Radius | Group coordinate removed |
|---|---:|---:|---|---:|---|
| smallNorm | 1536 | 256 | Euclidean | 0.40 | Every fifth row |
| smallL1 | 1536 | 256 | Manhattan | 0.76 | Every fifth row |
| halfNorm | 2048 | 512 | Euclidean | 0.40 | Every other row |
| allSmall | 2048 | 256 | Euclidean | 0.60 | Every row |
| edgeNorm | 2048 | 512 | Euclidean | 0.32 | Every other row |

## Candidate selection

When an observation lies beyond the radius of zero, the existing
index selects a prefix of stored entries whose cost alone exceeds
the cutoff, or a single mandatory coordinate. Any neighbor must
share at least one of these columns. Missing all of them would
produce at least that cost in the ordered distance calculation.

For a small query, retain all other small rows and visit only postings
in those selected ranges of outside rows. Partitioning the existing
lists costs one extra integer per feature. Ordinary queries still have
the complete lists. The path requires collision-free lists, at least
32 small rows, at least one outside row and no existing sign index.
It falls back to a complete scan when the posting count makes that
cheaper. The original distance predicate checks candidates.

A heuristic orders small rows by their stored residual norms. Cluster
expansion visits newly reached core points in that order where possible,
then retires already assigned rows from the beginning of the small list.
The order of cluster seeds stays unchanged, preserving border ownership.

## Paired Go measurements

Timings in microseconds cover a complete fit, including construction
of the index. CSR uses preconverted inputs. Dense includes compression.
Medians use three interleaved 120 ms samples per build. Ratios divide
prior (a823b572e with the expanded fixtures) by new for the same operation. Pure compares CSR
using purego builds. All other columns use native ARM64. The final
columns report CSR heap allocation traffic per call.

| Case | Workers | Prior CSR | New CSR | Ratio | Prior dense | New dense | Ratio | Pure | Prior B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| localL2 | 1 | 530.9 | 543.8 | 0.98× | 865.2 | 860.9 | 1.01× | 0.99× | 253336 | 253336 |
| localL2 | 12 | 341.9 | 356.0 | 0.96× | 466.3 | 469.3 | 0.99× | 0.98× | 253368 | 253377 |
| localL1 | 1 | 494.0 | 508.5 | 0.97× | 830.1 | 822.8 | 1.01× | 0.99× | 273808 | 273808 |
| localL1 | 12 | 302.5 | 335.1 | 0.90× | 421.5 | 424.2 | 0.99× | 1.00× | 329104 | 329114 |
| wideL2 | 1 | 542.7 | 558.8 | 0.97× | 1048.8 | 1045.7 | 1.00× | 0.98× | 266904 | 266904 |
| wideL2 | 12 | 348.4 | 359.2 | 0.97× | 513.2 | 569.5 | 0.90× | 0.98× | 266921 | 266922 |
| wideL1 | 1 | 80.7 | 82.0 | 0.98× | 336.6 | 329.6 | 1.02× | 0.98× | 151504 | 151504 |
| wideL1 | 12 | 89.9 | 91.3 | 0.98× | 191.7 | 195.2 | 0.98× | 1.01× | 160218 | 160217 |
| overlap | 1 | 463.5 | 467.4 | 0.99× | 596.3 | 594.5 | 1.00× | 0.98× | 260744 | 260744 |
| overlap | 12 | 337.0 | 354.7 | 0.95× | 396.0 | 419.6 | 0.94× | 0.96× | 336538 | 336523 |
| many | 1 | 2518.9 | 2524.2 | 1.00× | 3106.0 | 3023.6 | 1.03× | 0.99× | 499352 | 499352 |
| many | 12 | 1349.7 | 1454.9 | 0.93× | 1530.8 | 1609.0 | 0.95× | 1.04× | 499371 | 499372 |
| smallNorm | 1 | 1072.0 | 417.7 | 2.57× | 1329.2 | 668.3 | 1.99× | 2.43× | 248208 | 239504 |
| smallNorm | 12 | 908.7 | 342.5 | 2.65× | 1039.0 | 440.9 | 2.36× | 2.85× | 288932 | 280468 |
| smallL1 | 1 | 1504.4 | 573.2 | 2.62× | 1759.2 | 843.4 | 2.09× | 2.54× | 244112 | 240904 |
| smallL1 | 12 | 1077.1 | 388.0 | 2.78× | 1209.3 | 488.0 | 2.48× | 2.95× | 284836 | 276370 |
| halfNorm | 1 | 3759.3 | 1060.1 | 3.55× | 4163.1 | 1448.8 | 2.87× | 3.45× | 373648 | 353168 |
| halfNorm | 12 | 3334.8 | 755.2 | 4.42× | 3554.2 | 873.6 | 4.07× | 4.51× | 492437 | 439182 |
| allSmall | 1 | 588.3 | 483.4 | 1.22× | 860.8 | 777.4 | 1.11× | 1.20× | 414088 | 416184 |
| allSmall | 12 | 502.7 | 416.3 | 1.21× | 622.9 | 518.0 | 1.20× | 1.23× | 414110 | 416206 |
| edgeNorm | 1 | 1305.1 | 1298.4 | 1.01× | 1688.7 | 1664.1 | 1.01× | 0.98× | 472576 | 472576 |
| edgeNorm | 12 | 1098.1 | 1098.3 | 1.00× | 1225.1 | 1240.1 | 0.99× | 1.00× | 577023 | 577025 |
| scattered | 1 | 1002.5 | 995.0 | 1.01× | 1357.8 | 1347.5 | 1.01× | 0.99× | 423552 | 423552 |
| scattered | 12 | 553.8 | 557.9 | 0.99× | 654.4 | 680.0 | 0.96× | 1.02× | 528004 | 528007 |
| popular | 1 | 454.7 | 456.0 | 1.00× | 875.0 | 875.1 | 1.00× | 0.99× | 274328 | 274328 |
| popular | 12 | 325.1 | 330.5 | 0.98× | 473.8 | 488.8 | 0.97× | 1.00× | 274346 | 274345 |
| scatteredL1 | 1 | 1074.2 | 1060.3 | 1.01× | 1428.2 | 1413.8 | 1.01× | 0.99× | 419968 | 419968 |
| scatteredL1 | 12 | 494.6 | 513.3 | 0.96× | 609.0 | 633.6 | 0.96× | 1.02× | 524420 | 524420 |
| popularL1 | 1 | 950.2 | 936.6 | 1.01× | 1387.3 | 1386.9 | 1.00× | 0.99× | 274328 | 274328 |
| popularL1 | 12 | 485.2 | 490.1 | 0.99× | 644.3 | 652.6 | 0.99× | 1.00× | 274345 | 274345 |
| spread | 1 | 2703.4 | 2664.1 | 1.01× | 3733.4 | 3709.1 | 1.01× | 0.98× | 863234 | 863234 |
| spread | 12 | 1528.1 | 1664.5 | 0.92× | 1864.6 | 1942.4 | 0.96× | 1.10× | 1336462 | 1336483 |

## Comparison with scikit-learn

The [driver](../../../dbscan_compare.py) measures native FitCSR
again on preconverted inputs. Go uses five 100 ms samples. Python
times five complete brute-force DBSCAN fits after warm-up. Medians
are microseconds per fit. Worker limits apply to GOMAXPROCS, native
thread pools and n_jobs. Actual scheduling can differ. The ratio
divides scikit-learn time by GoAI time. Core and noise are row counts.

| Case | Workers | Core | Noise | GoAI | scikit-learn | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| allSmall | 1 | 2048 | 0 | 512.1 | 24646.2 | 48.13× |
| edgeNorm | 1 | 1116 | 446 | 1387.2 | 13434.4 | 9.68× |
| halfNorm | 1 | 1777 | 105 | 1128.9 | 14806.5 | 13.12× |
| localL1 | 1 | 393 | 870 | 518.2 | 146134.3 | 282.03× |
| localL2 | 1 | 1478 | 203 | 541.4 | 13001.0 | 24.01× |
| many | 1 | 3663 | 174 | 2614.6 | 48757.6 | 18.65× |
| overlap | 1 | 2049 | 0 | 486.6 | 11662.7 | 23.97× |
| popular | 1 | 1848 | 102 | 472.6 | 16177.5 | 34.23× |
| popularL1 | 1 | 429 | 837 | 933.2 | 161961.3 | 173.56× |
| scattered | 1 | 148 | 1765 | 1070.2 | 12063.5 | 11.27× |
| scatteredL1 | 1 | 23 | 1956 | 1068.8 | 131145.3 | 122.70× |
| smallL1 | 1 | 300 | 1006 | 589.6 | 86600.5 | 146.89× |
| smallNorm | 1 | 941 | 161 | 440.5 | 8316.2 | 18.88× |
| spread | 1 | 837 | 2701 | 2658.8 | 44149.6 | 16.60× |
| wideL1 | 1 | 21 | 925 | 84.3 | 36641.7 | 434.80× |
| wideL2 | 1 | 1455 | 227 | 579.3 | 12595.4 | 21.74× |
| allSmall | 12 | 2048 | 0 | 384.5 | 34562.9 | 89.89× |
| edgeNorm | 12 | 1116 | 446 | 1056.7 | 23464.3 | 22.21× |
| halfNorm | 12 | 1777 | 105 | 727.4 | 24532.0 | 33.72× |
| localL1 | 12 | 393 | 870 | 286.8 | 24322.6 | 84.81× |
| localL2 | 12 | 1478 | 203 | 338.8 | 21709.5 | 64.07× |
| many | 12 | 3663 | 174 | 1315.9 | 46802.0 | 35.57× |
| overlap | 12 | 2049 | 0 | 360.6 | 22125.8 | 61.36× |
| popular | 12 | 1848 | 102 | 308.3 | 20596.8 | 66.80× |
| popularL1 | 12 | 429 | 837 | 481.9 | 26392.8 | 54.77× |
| scattered | 12 | 148 | 1765 | 507.6 | 21110.0 | 41.59× |
| scatteredL1 | 12 | 23 | 1956 | 472.4 | 21229.7 | 44.94× |
| smallL1 | 12 | 300 | 1006 | 360.3 | 16993.2 | 47.17× |
| smallNorm | 12 | 941 | 161 | 299.8 | 17673.1 | 58.96× |
| spread | 12 | 837 | 2701 | 1535.3 | 48382.2 | 31.51× |
| wideL1 | 12 | 21 | 925 | 92.2 | 10015.2 | 108.68× |
| wideL2 | 12 | 1455 | 227 | 352.5 | 21760.7 | 61.74× |

## Longer repeat

Several controls were slower in the short parallel run. This repeat
reverses the build order and measures three 300 ms samples per build
on a subset including smallNorm. Median microseconds per CSR fit are
shown below. See the [one-worker](repeat1.txt) and
[twelve-worker](repeat12.txt) logs.

| Case | Workers | Prior | New | Ratio |
|---|---:|---:|---:|---:|
| localL2 | 1 | 563.4 | 557.7 | 1.01× |
| localL1 | 1 | 504.1 | 534.6 | 0.94× |
| wideL2 | 1 | 551.6 | 568.0 | 0.97× |
| overlap | 1 | 466.6 | 589.6 | 0.79× |
| many | 1 | 2520.3 | 2781.7 | 0.91× |
| smallNorm | 1 | 1071.1 | 446.9 | 2.40× |
| edgeNorm | 1 | 1321.8 | 1373.4 | 0.96× |
| spread | 1 | 2835.6 | 2849.1 | 1.00× |
| localL2 | 12 | 331.1 | 338.8 | 0.98× |
| localL1 | 12 | 279.4 | 278.3 | 1.00× |
| wideL2 | 12 | 342.9 | 347.4 | 0.99× |
| overlap | 12 | 361.0 | 363.4 | 0.99× |
| many | 12 | 1274.7 | 1284.4 | 0.99× |
| smallNorm | 12 | 892.7 | 305.4 | 2.92× |
| edgeNorm | 12 | 1053.0 | 1062.4 | 0.99× |
| spread | 12 | 1514.0 | 1521.7 | 1.00× |

A second [one-worker control run](control.txt) checked the four
cases with the largest apparent regressions in the longer repeat.
Overlap varied between 467 and 723 µs on the new build in the
three-sample repeat. Five 500 ms samples per build gave the following
median microseconds. The four controls do not select the new index.

| Case | Prior | New |
|---|---:|---:|
| localL1 | 495.7 | 507.1 |
| wideL2 | 543.4 | 556.0 |
| overlap | 464.2 | 468.2 |
| many | 2529.7 | 2507.2 |

## Verification

The [candidate tests](../../../../../classic/dbscan_csr_small_test.go)
compare posting partitions and candidate coverage to exhaustive
ordered distances. They exercise overlapping prefixes, multiple
thresholds, empty rows, a full scan and a shared border under both
seed orders. Dense and CSR exports compare byte for byte with the
prior CSR build at each worker count and build mode. The external
driver checks every label and core flag against sklearn.

| Workers | Native | Pure Go | External controls |
|---|---|---|---|
| 1 | [log](db-p1.txt) | [log](dbpurego-p1.txt) | [CSV](dbext1.csv) |
| 12 | [log](db-p12.txt) | [log](dbpurego-p12.txt) | [CSV](dbext12.csv) |

## Reproduction

Run at the repository root with the packages above and threadpoolctl.

```sh
set -eu
d=$(mktemp -d)
mkdir "$d/prior" "$d/before" "$d/after"
git archive a823b572e | tar -xf - -C "$d/prior"
cp classic/dbscan_workload_test.go "$d/prior/classic/"
export LOKY_MAX_CPU_COUNT=12
for tag in '' purego; do
  (cd "$d/prior" && go test -tags="$tag" -c ./classic -o "$d/base$tag.test")
  go test -tags="$tag" -c ./classic -o "$d/new$tag.test"
  for p in 1 12; do
    export GOMAXPROCS=$p VECLIB_MAXIMUM_THREADS=$p
    GOAI_DBSCAN_DIR="$d/before" "$d/base$tag.test" -test.run '^TestExportDBSCANCSR$'
    for phase in base new; do
      for test in DBSCANCSR SparseDensity; do
        GOAI_DBSCAN_DIR="$d/after" "$d/$phase$tag.test" -test.run "^TestExport$test$"
        diff -qr "$d/before" "$d/after"
      done
    done
    for phase in base new new base base new; do
      echo "$phase"
      "$d/$phase$tag.test" -test.run '^$' -test.bench '^Benchmark(DBSCANCSR|SparseDensity)$' \
        -test.benchmem -test.benchtime 120ms
    done > "$d/db$tag-p$p.txt"
    if [ -z "$tag" ]; then
      python3 internal/benchcompare/dbscan_compare.py "$d/new.test" --csr --workers "$p" --rounds 5 > "$d/dbext$p.csv"
    fi
  done
done
for p in 1 12; do
  for phase in new base base new new base; do
    echo "$phase"
    GOMAXPROCS=$p "$d/$phase.test" -test.run '^$' -test.benchmem -test.benchtime 300ms \
      -test.bench '^BenchmarkDBSCANCSR$/^(localL1|localL2|wideL2|many|spread|overlap|smallNorm|edgeNorm)$'
  done > "$d/repeat$p.txt"
done
for phase in base new new base new base base new base new; do
  echo "$phase"
  GOMAXPROCS=1 "$d/$phase.test" -test.run '^$' -test.benchmem -test.benchtime 500ms \
    -test.bench '^BenchmarkDBSCANCSR$/^(overlap|many|localL1|wideL2)$'
done > "$d/control.txt"
```
