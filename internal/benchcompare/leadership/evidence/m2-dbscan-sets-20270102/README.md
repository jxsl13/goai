# DBSCAN on sparse binary features

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
SciPy 1.18.0, NumPy 2.5.1 and FAISS 1.16.1. The [fixtures](../../../../../classic/dbscan_sets_workload_test.go)
use float64 observations and a minimum of seven samples including self.
For both metrics the effective limit is the largest integer count of
different bits that still lies inside the radius.

| Case | Rows | Features | Metric | Radius | Structure |
|---|---:|---:|---|---:|---|
| single | 2048 | 1024 | L2 | 1.1 | One bit, two copies per feature |
| uneven | 2048 | 1024 | L1 | 1.1 | One bit, every third row uses 73 categories |
| copies | 2048 | 1024 | L1 | 0.75 | Repeated five-bit groups |
| pairs | 2048 | 512 | L2 | 1.6 | One group bit and one random bit |
| tags | 2048 | 512 | L1 | 4.1 | Three group bits and two or three random draws |
| variable | 2048 | 512 | L2 | 1.8 | One to nine random draws |
| empty | 1025 | 256 | L1 | 1.25 | Every fifth observation is empty |
| broad | 1024 | 512 | L2 | 3.55 | Three group bits and three or four random draws |
| common | 1024 | 512 | L1 | 2.1 | Universal bit, group bit and random bit |
| wideSets | 2048 | 2048 | L2 | 2.1 | Wider version of tags |

## Algorithm

For unit entries, both Manhattan and squared Euclidean distances are
the sum of the two cardinalities minus twice their intersection size.
Remove columns common to every row from both counts. If the sum of
the remaining cardinalities is within the limit, the pair is always
adjacent. Count these neighbors from a cumulative histogram. During
cluster expansion each prefix of the cardinality order is consumed at
most once across all clusters. A later seed cannot claim an already
assigned border point.

Other neighbors must meet a positive intersection threshold. Count
shared columns in posting lists and report each row exactly once as
it reaches that threshold. Very wide feature spaces use compact column
IDs to prevent collisions. No pairwise distance matrix is retained.
Dense posting lists can still take quadratic time.

Below one differing bit, or below two bits on equal-size sets, only
exact copies can be neighbors. One-hot features can use column counts
directly. The sparse algorithm accepts at least 128 observations with
at most 32 stored ones per row. Explicit zeros and non-unit values use
the existing real-valued sparse path. Eligible dense inputs try sparse
compression before the packed binary search.

## Paired Go measurements

Timings in microseconds cover complete fits including validation and
index construction. CSR uses preconverted inputs. Dense uses the ordinary
Fit API and includes any compression. Medians use three interleaved
120 ms samples per build. Ratios divide prior (6f9d9c164) by new for
the same input format and worker limit. Pure compares purego builds.
All other columns use native ARM64. Allocation traffic is bytes per fit.

| Case | Input | Workers | Prior | New | Ratio | Pure | Prior B/op | New B/op |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| single | dense | 1 | 9362.8 | 263.8 | 35.49× | 64.34× | 511364 | 28439 |
| single | dense | 12 | 2101.0 | 110.4 | 19.02× | 34.39× | 511824 | 28756 |
| single | csr | 1 | 11860.7 | 12.3 | 966.80× | 973.73× | 244784 | 28008 |
| single | csr | 12 | 3571.8 | 12.9 | 277.16× | 261.74× | 244810 | 28008 |
| uneven | dense | 1 | 9343.1 | 266.1 | 35.11× | 64.77× | 528000 | 44827 |
| uneven | dense | 12 | 2024.6 | 117.8 | 17.19× | 32.61× | 528118 | 45941 |
| uneven | csr | 1 | 15224.1 | 12.4 | 1226.07× | 1238.32× | 244976 | 28008 |
| uneven | csr | 12 | 8782.7 | 12.5 | 702.67× | 631.54× | 245018 | 28008 |
| copies | dense | 1 | 591.0 | 288.8 | 2.05× | 3.89× | 341492 | 70710 |
| copies | dense | 12 | 251.0 | 175.4 | 1.43× | 2.23× | 341511 | 75995 |
| copies | csr | 1 | 386.2 | 58.7 | 6.58× | 6.56× | 250744 | 53600 |
| copies | csr | 12 | 270.5 | 57.2 | 4.73× | 4.46× | 250760 | 53600 |
| pairs | dense | 1 | 4983.8 | 288.3 | 17.29× | 43.66× | 436224 | 108153 |
| pairs | dense | 12 | 1061.4 | 185.2 | 5.73× | 14.40× | 436263 | 124265 |
| pairs | csr | 1 | 5512.9 | 94.9 | 58.09× | 59.30× | 291696 | 107616 |
| pairs | csr | 12 | 2688.0 | 91.8 | 29.27× | 30.07× | 291714 | 114137 |
| tags | dense | 1 | 4875.5 | 989.4 | 4.93× | 16.34× | 438144 | 140025 |
| tags | dense | 12 | 1018.6 | 724.7 | 1.41× | 4.03× | 438179 | 177087 |
| tags | csr | 1 | 1684.8 | 734.9 | 2.29× | 2.36× | 426336 | 129376 |
| tags | csr | 12 | 1063.5 | 612.9 | 1.74× | 1.75× | 530784 | 141658 |
| variable | dense | 1 | 5030.6 | 1059.1 | 4.75× | 16.06× | 421248 | 149809 |
| variable | dense | 12 | 1910.5 | 477.8 | 4.00× | 14.14× | 421285 | 191324 |
| variable | csr | 1 | 2326.4 | 727.2 | 3.20× | 3.11× | 444640 | 147296 |
| variable | csr | 12 | 1351.1 | 342.4 | 3.95× | 3.92× | 567518 | 165721 |
| empty | dense | 1 | 853.2 | 376.3 | 2.27× | 8.09× | 107072 | 87408 |
| empty | dense | 12 | 445.5 | 221.8 | 2.01× | 5.90× | 107106 | 111981 |
| empty | csr | 1 | 467.1 | 254.4 | 1.84× | 1.81× | 242144 | 82784 |
| empty | csr | 12 | 308.6 | 146.6 | 2.11× | 2.07× | 288228 | 93281 |
| broad | dense | 1 | 744.4 | 180.8 | 4.12× | 10.75× | 223744 | 114482 |
| broad | dense | 12 | 304.9 | 130.4 | 2.34× | 5.58× | 223777 | 130026 |
| broad | csr | 1 | 299.2 | 44.2 | 6.77× | 6.74× | 192368 | 114152 |
| broad | csr | 12 | 259.1 | 52.6 | 4.92× | 4.93× | 192384 | 114168 |
| common | dense | 1 | 1409.3 | 159.3 | 8.84× | 22.47× | 224384 | 70711 |
| common | dense | 12 | 462.2 | 132.5 | 3.49× | 6.82× | 224418 | 76678 |
| common | csr | 1 | 2847.7 | 57.4 | 49.61× | 50.43× | 140536 | 62304 |
| common | csr | 12 | 1946.3 | 71.1 | 27.38× | 27.69× | 148744 | 63464 |
| wideSets | dense | 1 | 17656.9 | 1043.2 | 16.93× | 42.17× | 823168 | 160878 |
| wideSets | dense | 12 | 4272.7 | 650.5 | 6.57× | 14.83× | 823200 | 184122 |
| wideSets | csr | 1 | 1186.0 | 455.8 | 2.60× | 2.72× | 455040 | 158304 |
| wideSets | csr | 12 | 844.4 | 345.1 | 2.45× | 2.29× | 554878 | 165978 |

## External controls

The [driver](../../../dbscan_compare.py) measures native GoAI again
with five 100 ms samples. Reference medians use five calls after
warm-up. Each fit includes index construction and cluster expansion.
The worker setting limits GOMAXPROCS, native thread pools, FAISS
threads and estimator n_jobs. Individual operations may use fewer
threads. Timings are microseconds.

The scikit-learn comparison uses brute-force DBSCAN on preconverted
CSR. FAISS uses IndexBinaryFlat range search and scikit-learn's
dbscan_inner for expansion. FAISS includes bit packing from dense
input in the first comparison. Packed receives prepacked bits.
All ratios divide reference time by GoAI time. The denominators
are CSR for scikit-learn, dense for FAISS and CSR for packed FAISS.
The two preconverted representations differ in size and layout.

| Case | Workers | Core | Noise | Dense | CSR | sklearn | sklearn / CSR | FAISS | FAISS / dense | Packed | Packed / CSR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| broad | 1 | 1024 | 0 | 182.6 | 46.7 | 6345.0 | 135.73× | 5670.2 | 31.05× | 5416.6 | 115.87× |
| common | 1 | 1024 | 0 | 161.9 | 59.2 | 11346.3 | 191.71× | 2196.4 | 13.57× | 2007.6 | 33.92× |
| copies | 1 | 2048 | 0 | 298.6 | 60.9 | 44602.1 | 731.97× | 18231.5 | 61.06× | 17374.2 | 285.13× |
| empty | 1 | 292 | 693 | 377.1 | 260.9 | 29020.6 | 111.22× | 1584.9 | 4.20× | 1486.6 | 5.70× |
| pairs | 1 | 2048 | 0 | 295.5 | 96.7 | 12025.8 | 124.32× | 7757.6 | 26.25× | 7383.6 | 76.33× |
| single | 1 | 0 | 2048 | 273.4 | 12.7 | 10969.7 | 865.53× | 17331.7 | 63.38× | 16570.8 | 1307.46× |
| tags | 1 | 1941 | 51 | 989.7 | 750.7 | 76518.1 | 101.93× | 7463.2 | 7.54× | 7082.0 | 9.43× |
| uneven | 1 | 780 | 1268 | 276.6 | 12.6 | 18898.5 | 1501.55× | 17559.8 | 63.47× | 16795.4 | 1334.45× |
| variable | 1 | 523 | 1162 | 1086.7 | 747.0 | 12368.3 | 16.56× | 7648.0 | 7.04× | 7257.6 | 9.72× |
| wideSets | 1 | 1940 | 101 | 1067.9 | 468.2 | 11925.3 | 25.47× | 29036.3 | 27.19× | 27546.2 | 58.83× |
| broad | 12 | 1024 | 0 | 129.7 | 52.5 | 21755.7 | 414.28× | 3871.4 | 29.85× | 3511.6 | 66.87× |
| common | 12 | 1024 | 0 | 131.4 | 71.9 | 4327.0 | 60.19× | 1312.2 | 9.98× | 1084.3 | 15.08× |
| copies | 12 | 2048 | 0 | 161.3 | 58.9 | 11707.4 | 198.63× | 5020.3 | 31.13× | 4200.8 | 71.27× |
| empty | 12 | 292 | 693 | 217.3 | 147.0 | 9184.4 | 62.48× | 1232.9 | 5.67× | 1085.5 | 7.38× |
| pairs | 12 | 2048 | 0 | 175.0 | 91.8 | 22221.2 | 242.11× | 2915.8 | 16.66× | 2522.2 | 27.48× |
| single | 12 | 0 | 2048 | 106.2 | 12.4 | 21144.7 | 1699.19× | 4360.4 | 41.07× | 3628.2 | 291.56× |
| tags | 12 | 1941 | 51 | 723.4 | 603.4 | 18267.7 | 30.27× | 2665.2 | 3.68× | 2372.6 | 3.93× |
| uneven | 12 | 780 | 1268 | 115.2 | 12.6 | 7183.5 | 571.57× | 4665.4 | 40.51× | 3971.5 | 316.00× |
| variable | 12 | 523 | 1162 | 450.0 | 338.9 | 21821.2 | 64.39× | 2882.7 | 6.41× | 2367.5 | 6.99× |
| wideSets | 12 | 1940 | 101 | 641.8 | 343.8 | 21004.6 | 61.10× | 7632.7 | 11.89× | 6020.1 | 17.51× |

## Existing controls

These one-worker dense Fit runs use the existing packed binary and
sparse real-valued cases. Median microseconds over three interleaved
120 ms samples. The ratio divides prior by new.

| Suite | Case | Prior | New | Ratio |
|---|---|---:|---:|---:|
| BinaryDBSCAN | duplicates | 105.0 | 105.8 | 0.99× |
| BinaryDBSCAN | flags | 368.7 | 365.2 | 1.01× |
| BinaryDBSCAN | patches | 654.4 | 655.7 | 1.00× |
| BinaryDBSCAN | wide | 1135.1 | 1133.2 | 1.00× |
| BinaryDBSCAN | noise | 355.8 | 354.0 | 1.01× |
| BinaryDBSCAN | dense | 456.8 | 455.5 | 1.00× |
| BinaryDBSCAN | broad | 1984.4 | 1983.8 | 1.00× |
| BinaryDBSCAN | skew | 2989.4 | 2983.8 | 1.00× |
| SparseDensity | localL2 | 931.2 | 909.3 | 1.02× |
| SparseDensity | localL1 | 927.9 | 905.9 | 1.02× |
| SparseDensity | wideL2 | 1116.8 | 1111.8 | 1.00× |
| SparseDensity | wideL1 | 336.7 | 337.9 | 1.00× |
| SparseDensity | overlap | 591.6 | 600.0 | 0.99× |
| SparseDensity | many | 3492.5 | 3465.0 | 1.01× |
| SparseDensity | smallNorm | 1589.6 | 1627.7 | 0.98× |
| SparseDensity | scattered | 1987.3 | 1977.1 | 1.01× |
| SparseDensity | popular | 1004.7 | 1007.5 | 1.00× |
| SparseDensity | scatteredL1 | 3459.8 | 3380.3 | 1.02× |
| SparseDensity | popularL1 | 1921.0 | 1924.6 | 1.00× |
| SparseDensity | spread | 8899.5 | 8836.2 | 1.01× |

## Specialized one-hot control

The first run produced unusually large ratios for single and uneven.
A second run added a NumPy counter for the same CSR input under the
known one-hot condition. It counts occurrences, determines the first
row per category and assigns cluster IDs in discovery order. The Go
timing still includes input validation. The NumPy timing assumes the
one-hot structure was already checked.

The [one-worker repeat](dsrepeat1.csv) and [twelve-worker repeat](dsrepeat12.csv)
include all fixtures. The table shows median microseconds and reference
time divided by GoAI CSR time for the two one-hot cases.

| Case | Workers | GoAI CSR | sklearn | Packed FAISS | NumPy count | sklearn ratio | Packed ratio | Count ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| single | 1 | 12.24 | 11015.5 | 16587.3 | 21.54 | 900.18× | 1355.51× | 1.76× |
| uneven | 1 | 12.51 | 18988.9 | 16798.5 | 22.12 | 1518.50× | 1343.35× | 1.77× |
| single | 12 | 12.24 | 20017.6 | 3618.9 | 23.71 | 1635.29× | 295.64× | 1.94× |
| uneven | 12 | 12.44 | 6535.8 | 3939.8 | 24.42 | 525.26× | 316.63× | 1.96× |

## Interpretation

On uneven one-hot rows at one worker, the repeat measured 12.51 µs
for CSR, 18.99 ms for brute-force scikit-learn and 16.80 ms for
prepacked FAISS plus cluster expansion. The specialized NumPy
counter took 22.12 µs. Most of the large ratio comes from avoiding
a general neighborhood search. This condition applies only to
specific binary inputs and radii. On variable-size rows the first
run gave 16.56× versus scikit-learn and 9.72× versus prepacked FAISS.
The shortest fits can also be slower with a larger worker limit.

On the existing real-valued smallNorm control the median rose from
1.59 ms to 1.63 ms. All existing one-worker controls were within
about 3% of prior time. The first Python run reported a fallback to
logical core count for joblib on this host. The repeat ran with
native core discovery available.

## Verification

The native and purego versions of both public APIs matched the
prior dense and CSR outputs byte for byte. The Python driver requires
identical labels and core flags for all three references.
[Tests](../../../../../classic/dbscan_sets_test.go) check the exhaustive
radius graph, thresholds just below and above integer distances,
duplicate groups, a border shared between two clusters, explicit
zeros, sparse columns up to a declared width of 2²⁹ and the fallback
for more than 32 entries.

| Workers | Native | Pure Go | External controls |
|---|---|---|---|
| 1 | [log](ds-p1.txt) | [log](dspurego-p1.txt) | [CSV](dsext1.csv) |
| 12 | [log](ds-p12.txt) | [log](dspurego-p12.txt) | [CSV](dsext12.csv) |

The [control log](dscontrols.txt) covers the earlier dense fixtures.

## Reproduction

Run at the repository root with the Python packages above and
threadpoolctl installed. The fixture file uses only prior APIs.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" 6f9d9c164
cp classic/dbscan_sets_workload_test.go "$tmp/prior/classic/"
for tag in '' purego; do
  (cd "$tmp/prior" && go test -tags="$tag" -c ./classic -o "$tmp/base$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  for phase in base new; do
    for test in SetDBSCAN DenseSets; do
      dir="$tmp/$phase$tag$test"
      mkdir "$dir"
      GOAI_DBSCAN_DIR="$dir" "$tmp/$phase$tag.test" -test.run "^TestExport$test$"
      diff -qr "$tmp/baseSetDBSCAN" "$dir"
    done
  done
  for p in 1 12; do
    for phase in base new new base base new; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^BenchmarkSetDBSCAN$' -test.benchmem -test.benchtime 120ms
    done > "$tmp/ds$tag-p$p.txt"
  done
done
rm "$tmp/prior/classic/dbscan_sets_workload_test.go"
git worktree remove "$tmp/prior"
for phase in base new new base base new; do
  echo "$phase"
  GOMAXPROCS=1 "$tmp/$phase.test" -test.run '^$' \
    -test.bench '^Benchmark(BinaryDBSCAN|SparseDensity)$' -test.benchmem -test.benchtime 120ms
done > "$tmp/dscontrols.txt"
for run in dsext dsrepeat; do
  for p in 1 12; do
    LOKY_MAX_CPU_COUNT=12 python3 internal/benchcompare/dbscan_compare.py \
      "$tmp/new.test" --sets --workers "$p" --rounds 5 > "$tmp/$run$p.csv"
  done
done
```
