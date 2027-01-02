# Sparse DBSCAN with sign-partitioned neighborhoods

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
SciPy 1.18.0 and NumPy 2.5.1. All twelve cases use the
[existing radius workloads](../m2-dbscan-bounds-20270102/README.md)
and [deterministic generator](../../../../../classic/dbscan_workload_test.go).
Each fit requires seven samples including the point itself.

One-worker native FitCSR improved on all twelve cases. Spread
fell from 8.13 to 2.67 ms with one worker and from 4.58 to 1.57 ms
with twelve. Its twelve-worker allocation traffic fell by about 148 KB.
The new sign boundaries require one integer per feature on the bound
path. One-worker scattered fits used about 2 KB more. The twelve-worker
native overlap case was about 1% slower and one-worker purego overlap
about 5% slower.

The separate one-worker comparison measured 7.30–427.48× against
scikit-learn brute force. Only smallNorm was below 10×. All labels
and core flags matched. Dense and CSR exports were byte-identical
to the prior CSR exports within each build and worker setting.

## Search and numerical checks

On the existing collision-free bound path, partition the row IDs and
values of each posting list together by sign. A query with a mandatory
coordinate can search just the matching sign in that list. A missing
coordinate or an opposite sign alone exceeds the radius.

For other queries only same-sign coordinates can reduce distance below
the sum of the two norms. Opposite signs have zero correction for
Manhattan distance. For squared Euclidean distance their products are
negative, so omitting them can only lower the estimate in exact arithmetic.
The filter keeps its original rounding allowance and checks survivors
with the ordinary neighborhood predicate.

The index sorts rows within radius of zero by norm. Queries can often
establish core status from the first 32 rows. For candidates outside
the same-sign union, stop when the norm sum exceeds the conservative
upper bound. Cluster expansion discards already assigned rows from
the start of that list only after parallel core detection completes.
Seeds still follow input order.

A mandatory coordinate missing from the other row's mask can reject
the pair unless that coordinate was removed as a shared feature.
Collisions lead to exact checks. Short rows sharing the first coordinate
reuse the [ordered k-NN merge](../m2-knn-pivot-20270102/README.md).

## Paired Go measurements

Timings in microseconds cover a complete fit, including construction
of the index. CSR uses preconverted inputs. Dense includes compression.
Medians use three interleaved 120 ms samples per build. Ratios divide
prior (360f3f595) by new for the same operation. Pure compares CSR
using purego builds. All other columns use native ARM64. The final
columns report CSR heap allocation traffic per call.

| Case | Workers | Prior CSR | New CSR | Ratio | Prior dense | New dense | Ratio | Pure | Prior B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| localL2 | 1 | 633.4 | 523.1 | 1.21× | 963.8 | 853.4 | 1.13× | 1.08× | 253304 | 253336 |
| localL2 | 12 | 371.1 | 332.3 | 1.12× | 498.1 | 457.6 | 1.09× | 0.98× | 253352 | 253380 |
| localL1 | 1 | 633.6 | 498.9 | 1.27× | 965.7 | 821.8 | 1.18× | 1.12× | 273776 | 273808 |
| localL1 | 12 | 324.3 | 279.9 | 1.16× | 458.0 | 412.0 | 1.11× | 0.99× | 329073 | 329103 |
| wideL2 | 1 | 628.8 | 540.4 | 1.16× | 1154.7 | 1041.5 | 1.11× | 1.04× | 266872 | 266904 |
| wideL2 | 12 | 371.7 | 343.9 | 1.08× | 542.9 | 520.4 | 1.04× | 0.97× | 266891 | 266921 |
| wideL1 | 1 | 97.1 | 79.4 | 1.22× | 346.9 | 333.8 | 1.04× | 1.02× | 151472 | 151504 |
| wideL1 | 12 | 92.1 | 91.9 | 1.00× | 197.7 | 187.6 | 1.05× | 1.10× | 160185 | 160217 |
| overlap | 1 | 480.2 | 457.2 | 1.05× | 614.7 | 589.9 | 1.04× | 0.95× | 260712 | 260744 |
| overlap | 12 | 347.1 | 348.9 | 0.99× | 407.8 | 396.7 | 1.03× | 1.11× | 336499 | 336540 |
| many | 1 | 3020.2 | 2490.2 | 1.21× | 3626.2 | 3029.9 | 1.20× | 1.10× | 499320 | 499352 |
| many | 12 | 1527.7 | 1248.8 | 1.22× | 1572.8 | 1572.5 | 1.00× | 1.15× | 499342 | 499373 |
| smallNorm | 1 | 1381.5 | 1050.2 | 1.32× | 1648.6 | 1297.6 | 1.27× | 1.29× | 248176 | 248208 |
| smallNorm | 12 | 1191.5 | 890.2 | 1.34× | 1310.7 | 1002.6 | 1.31× | 1.33× | 288901 | 288934 |
| scattered | 1 | 1675.0 | 990.3 | 1.69× | 2024.8 | 1338.6 | 1.51× | 1.65× | 421472 | 423552 |
| scattered | 12 | 746.1 | 522.1 | 1.43× | 872.1 | 626.7 | 1.39× | 1.35× | 532066 | 528005 |
| popular | 1 | 611.2 | 451.8 | 1.35× | 1033.8 | 864.3 | 1.20× | 1.16× | 274296 | 274328 |
| popular | 12 | 371.5 | 311.8 | 1.19× | 506.7 | 451.0 | 1.12× | 1.17× | 274314 | 274345 |
| scatteredL1 | 1 | 3130.2 | 1065.8 | 2.94× | 3506.6 | 1401.3 | 2.50× | 2.87× | 417888 | 419968 |
| scatteredL1 | 12 | 987.9 | 479.3 | 2.06× | 1099.7 | 591.4 | 1.86× | 2.04× | 528483 | 524419 |
| popularL1 | 1 | 1517.6 | 949.4 | 1.60× | 1978.7 | 1369.7 | 1.44× | 1.46× | 274296 | 274328 |
| popularL1 | 12 | 693.2 | 475.5 | 1.46× | 814.0 | 631.5 | 1.29× | 1.37× | 274313 | 274346 |
| spread | 1 | 8127.1 | 2666.0 | 3.05× | 9238.8 | 3601.1 | 2.57× | 3.01× | 899938 | 863233 |
| spread | 12 | 4576.6 | 1565.5 | 2.92× | 4487.9 | 1793.2 | 2.50× | 3.17× | 1484368 | 1336412 |

## Comparison with scikit-learn

The [driver](../../../dbscan_compare.py) measures native FitCSR
again on preconverted inputs. Go uses five 100 ms samples. Python
times five complete brute-force DBSCAN fits after warm-up. Medians
are microseconds per fit. Worker limits apply to GOMAXPROCS, native
thread pools and n_jobs. Actual scheduling can differ. The ratio
divides scikit-learn time by GoAI time. Core and noise are row counts.

| Case | Workers | Core | Noise | GoAI | scikit-learn | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| localL1 | 1 | 393 | 870 | 500.5 | 141001.7 | 281.70× |
| localL2 | 1 | 1478 | 203 | 530.3 | 12799.8 | 24.14× |
| many | 1 | 3663 | 174 | 2511.3 | 48585.5 | 19.35× |
| overlap | 1 | 2049 | 0 | 464.2 | 11665.1 | 25.13× |
| popular | 1 | 1848 | 102 | 447.1 | 16291.8 | 36.44× |
| popularL1 | 1 | 429 | 837 | 938.3 | 152145.2 | 162.16× |
| scattered | 1 | 148 | 1765 | 1004.3 | 11632.4 | 11.58× |
| scatteredL1 | 1 | 23 | 1956 | 1082.4 | 124024.5 | 114.58× |
| smallNorm | 1 | 941 | 161 | 1058.3 | 7726.6 | 7.30× |
| spread | 1 | 837 | 2701 | 2655.7 | 43411.9 | 16.35× |
| wideL1 | 1 | 21 | 925 | 81.1 | 34679.2 | 427.48× |
| wideL2 | 1 | 1455 | 227 | 546.1 | 12056.2 | 22.08× |
| localL1 | 12 | 393 | 870 | 303.7 | 104693.7 | 344.68× |
| localL2 | 12 | 1478 | 203 | 446.6 | 18342.8 | 41.07× |
| many | 12 | 3663 | 174 | 2308.6 | 50644.2 | 21.94× |
| overlap | 12 | 2049 | 0 | 367.7 | 21760.6 | 59.18× |
| popular | 12 | 1848 | 102 | 334.9 | 21344.0 | 63.73× |
| popularL1 | 12 | 429 | 837 | 501.6 | 37420.1 | 74.61× |
| scattered | 12 | 148 | 1765 | 571.4 | 19780.6 | 34.62× |
| scatteredL1 | 12 | 23 | 1956 | 1186.6 | 28118.0 | 23.70× |
| smallNorm | 12 | 941 | 161 | 978.9 | 18172.2 | 18.56× |
| spread | 12 | 837 | 2701 | 1723.4 | 45315.6 | 26.29× |
| wideL1 | 12 | 21 | 925 | 98.9 | 10467.6 | 105.80× |
| wideL2 | 12 | 1455 | 227 | 363.3 | 20552.4 | 56.58× |

## Verification

The [graph tests](../../../../../classic/dbscan_csr_bound_test.go)
compare candidate coverage and the final radius predicate with exhaustive
ordered distances. They exercise mixed and opposite signs, exact and
adjacent thresholds, overflow, shared features, duplicates and input-order
border ownership. The external driver checks every label and core flag.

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
git archive 360f3f595 | tar -xf - -C "$d/prior"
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
```
