# ARM64 sparse k-means scoring and updates

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
NumPy 2.5.1 and SciPy 1.18.0. The [fixtures](../../../../../classic/lloyd_workload_test.go)
include eight sparse real cases, binary flags and a dense control.
A one-worker CPU profile on medium, wide and many attributed 29%
of samples to sparse dot products and 18% to updating sparse sums.

The score loop shares one feature across up to 32 adjacent centers
and retains fused multiply-add order. The update loop takes four
columns at a time within a row. CSR validation guarantees that these
columns are distinct. Rows still contribute in input order. Each
assembly call handles at most 32,768 observations and 262,144
stored values. An individual row larger than that uses Go.
Grouped rows, race builds and portable builds retain Go accumulation.

## Paired fits

Median microseconds over five interleaved 150 ms samples per build.
Ratio divides prior (511df2cbf) by new. Allocations are per fit.
All runs include validation, packing and output. The eight real
sparse cases improved 1.05–1.32×. Both controls were within 2%.

| Case | Workers | Prior | New | Ratio | Prior allocs | New allocs |
|---|---:|---:|---:|---:|---:|---:|
| narrow | 1 | 1579.6 | 1264.1 | 1.25× | 24 | 24 |
| medium | 1 | 1320.0 | 1142.7 | 1.16× | 33 | 33 |
| odd | 1 | 1512.7 | 1233.6 | 1.23× | 26 | 26 |
| wide | 1 | 1325.5 | 1092.0 | 1.21× | 33 | 33 |
| vocabulary | 1 | 1773.9 | 1617.0 | 1.10× | 49 | 49 |
| many | 1 | 9797.3 | 8963.7 | 1.09× | 119 | 119 |
| partial | 1 | 547.8 | 457.8 | 1.20× | 30 | 30 |
| separated | 1 | 240.5 | 210.3 | 1.14× | 33 | 33 |
| flags | 1 | 1020.1 | 1014.7 | 1.01× | 33 | 33 |
| control | 1 | 1189.4 | 1171.4 | 1.02× | 22 | 22 |
| narrow | 12 | 1445.5 | 1091.2 | 1.32× | 40 | 40 |
| medium | 12 | 1106.6 | 896.1 | 1.23× | 45 | 45 |
| odd | 12 | 1243.4 | 983.0 | 1.26× | 39 | 39 |
| wide | 12 | 1085.3 | 924.4 | 1.17× | 43 | 43 |
| vocabulary | 12 | 1789.2 | 1665.1 | 1.07× | 57 | 57 |
| many | 12 | 4159.1 | 3942.5 | 1.05× | 154 | 154 |
| partial | 12 | 434.4 | 366.1 | 1.19× | 33 | 33 |
| separated | 12 | 216.8 | 194.5 | 1.11× | 35 | 35 |
| flags | 12 | 726.3 | 723.8 | 1.00× | 45 | 45 |
| control | 12 | 944.9 | 950.4 | 0.99× | 38 | 38 |

## Comparison with scikit-learn

The [driver](../../../lloyd_compare.py) measures GoAI again over five
100 ms samples. Each scikit-learn result is the median of five fits
after warm-up, using the same first k rows, one initialization,
zero tolerance and the same iteration limit. Both libraries receive
preconverted CSR. Thread limits apply to native thread pools and
GOMAXPROCS. Joblib reported logical cores when physical core
detection failed. Worker limits do not imply full utilization.

Times are microseconds. The ratio uses the faster CSR competitor.
Dense gives the faster scikit-learn time with dense input as a
separate reference. Dense centering can change tie resolution.
Diff counts label disagreements with either CSR run (maximum).
GoAI returns the labels used for its last centroid update. At the
iteration cap scikit-learn reassigns labels to the final means.

| Case | Workers | GoAI | CSR Lloyd | CSR Elkan | Ratio | Dense | Diff |
|---|---:|---:|---:|---:|---:|---:|---:|
| control | 1 | 1201.5 | 12363.0 | 9420.6 | 7.84× | 1624.3 | 0 |
| flags | 1 | 1048.5 | 2698.2 | 8145.6 | 2.57× | 5019.0 | 0 |
| many | 1 | 9302.5 | 39308.7 | 36637.9 | 3.94× | 21126.4 | 0 |
| medium | 1 | 1146.5 | 3361.8 | 7073.5 | 2.93× | 5097.0 | 0 |
| narrow | 1 | 1267.2 | 2437.9 | 5526.9 | 1.92× | 3987.3 | 0 |
| odd | 1 | 1248.9 | 2377.4 | 5717.2 | 1.90× | 8449.1 | 0 |
| partial | 1 | 475.8 | 1260.3 | 4488.0 | 2.65× | 5222.1 | 138 |
| separated | 1 | 220.0 | 966.8 | 2107.4 | 4.40× | 2790.3 | 0 |
| vocabulary | 1 | 1607.6 | 3895.7 | 7428.9 | 2.42× | 30700.3 | 0 |
| wide | 1 | 1109.6 | 3150.6 | 6747.4 | 2.84× | 14046.0 | 0 |
| control | 12 | 943.3 | 5711.3 | 16010.2 | 6.05× | 2504.9 | 0 |
| flags | 12 | 722.1 | 4948.9 | 45941.9 | 6.85× | 5851.4 | 0 |
| many | 12 | 3923.7 | 21811.6 | 181462.1 | 5.56× | 20199.7 | 0 |
| medium | 12 | 896.0 | 5209.5 | 38990.4 | 5.81× | 5341.6 | 0 |
| narrow | 12 | 1086.3 | 6390.4 | 28573.3 | 5.88× | 6438.6 | 0 |
| odd | 12 | 978.1 | 5115.7 | 29777.3 | 5.23× | 8792.5 | 0 |
| partial | 12 | 368.5 | 2657.6 | 25877.7 | 7.21× | 5515.4 | 138 |
| separated | 12 | 193.6 | 2208.7 | 10556.7 | 11.41× | 3433.0 | 0 |
| vocabulary | 12 | 1668.0 | 7754.8 | 37102.1 | 4.65× | 26480.5 | 0 |
| wide | 12 | 922.3 | 4394.8 | 35928.8 | 4.77× | 12715.2 | 0 |

## Verification

All ten native exports matched the prior build byte for byte.
[Tests](../../../../../classic/lloyd_csr_test.go) cover exhaustive
fits, empty rows, odd widths, rounding, stable clusters, chunk
boundaries and an oversized row. All converged CSR labels agreed
with scikit-learn. The three-step partial case had 138 differing
labels under the final assignment conventions described above.
Its centroids passed the same tolerance check as the converged fits.

| Workers | Go samples | External timings and errors |
|---|---|---|
| 1 | [log](lc1.txt) | [CSV](lcext1.csv) |
| 12 | [log](lc12.txt) | [CSV](lcext12.csv) |

## Reproduction

Run from the repository root with the Python packages above and
threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" 511df2cbf
(cd "$tmp/prior" && go test -c ./classic -o "$tmp/lcbase.test")
git worktree remove "$tmp/prior"
go test -c ./classic -o "$tmp/lcnew.test"
mkdir -p $tmp/lcout
for phase in base new;do
 GOAI_LLOYD_DIR=$tmp/lcout $tmp/lc$phase.test -test.run '^TestExportLloydCSR$'
 shasum -a 256 $tmp/lcout/*.bin >$tmp/lc$phase.sha
done
diff $tmp/lcbase.sha $tmp/lcnew.sha
for p in 1 12;do
 for phase in base new new base base new new base base new;do
  echo $phase
  GOMAXPROCS=$p $tmp/lc$phase.test -test.run '^$' -test.bench '^BenchmarkLloydCSR$' -test.benchmem -test.benchtime 150ms
 done >$tmp/lc$p.txt
done
for p in 1 12;do
 LOKY_MAX_CPU_COUNT=12 python3 internal/benchcompare/lloyd_compare.py $tmp/lcnew.test --csr --workers $p --rounds 5 >$tmp/lcext$p.csv
done
```
