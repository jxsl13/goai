# Ordered batches in sparse k-means

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
SciPy 1.18.0 and NumPy 2.5.1. The [fixtures](../../../../../classic/lloyd_repeat_workload_test.go)
repeat rows of the existing [Lloyd generator](../../../../../classic/lloyd_workload_test.go).
Each fit starts from the first k observations. The skew case routes
three quarters of subsequent observations to the first k rows.
All other cases cycle through the source observations in order.

| Case | Rows | Features | Centers | Limit | Source rows | Input |
|---|---:|---:|---:|---:|---:|---|
| flags | 8192 | 128 | 16 | 30 | 128 | Binary |
| wideBits | 8192 | 512 | 32 | 30 | 256 | Binary |
| sparseBits | 4096 | 256 | 64 | 30 | 512 | Binary |
| real | 8192 | 256 | 16 | 100 | 128 | Continuous |
| many | 4096 | 256 | 101 | 100 | 384 | Continuous |
| wide | 4096 | 1024 | 32 | 100 | 256 | Continuous |
| partial | 4096 | 384 | 13 | 3 | 128 | Continuous |
| skew | 4096 | 256 | 16 | 30 | 512 | Continuous |

## Method

After sampling for duplicates, real-valued CSR fits try the first
recurrence of row zero as a possible period of at most n/4 rows.
The fit verifies every offset, column and value, including any
partial final copy. The period must contain at most n stored entries
to bound scratch space. A failed check leaves the previous grouping
algorithm in place.

Only the first copy needs scores and movement bounds. Each iteration
records the destination and value of each addition for changed
clusters in that copy, then replays them in the original order.
This preserves rounding and avoids a lookup per observation. Counts
use exact integer multiplicities. Binary inputs use the previous
algorithm. The skew fixture exercises the nonperiodic fallback.

## Paired Go measurements

Timings in microseconds cover a complete fit, including validation,
duplicate detection and label expansion. Dense uses KMeans and CSR
uses KMeansCSR with preconverted input. Medians use three interleaved
120 ms samples per build. Ratios divide prior (665c07f66) by new for
the same input format and worker limit. Pure compares purego builds.
All other columns use native ARM64. Allocation traffic is bytes per fit.

| Case | Input | Workers | Prior | New | Ratio | Pure | Prior B/op | New B/op |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| flags | dense | 1 | 442.6 | 450.3 | 0.98× | 1.03× | 370600 | 370632 |
| flags | dense | 12 | 253.5 | 249.0 | 1.02× | 1.01× | 370661 | 370680 |
| flags | csr | 1 | 185.2 | 178.7 | 1.04× | 1.01× | 235041 | 235073 |
| flags | csr | 12 | 170.2 | 169.9 | 1.00× | 1.03× | 235041 | 235073 |
| wideBits | dense | 1 | 1634.5 | 1434.9 | 1.14× | 1.00× | 1124408 | 1124440 |
| wideBits | dense | 12 | 660.0 | 684.9 | 0.96× | 0.99× | 1124488 | 1124569 |
| wideBits | csr | 1 | 488.5 | 519.0 | 0.94× | 1.03× | 584113 | 584145 |
| wideBits | csr | 12 | 507.9 | 511.0 | 0.99× | 0.97× | 584146 | 584178 |
| sparseBits | dense | 1 | 653.5 | 663.7 | 0.98× | 1.01× | 656728 | 656760 |
| sparseBits | dense | 12 | 447.3 | 446.6 | 1.00× | 0.94× | 656820 | 656851 |
| sparseBits | csr | 1 | 390.8 | 390.1 | 1.00× | 1.01× | 503889 | 503921 |
| sparseBits | csr | 12 | 342.7 | 334.1 | 1.03× | 0.91× | 503961 | 503993 |
| real | dense | 1 | 1392.5 | 1153.3 | 1.21× | 1.24× | 300523 | 197769 |
| real | dense | 12 | 883.8 | 550.8 | 1.60× | 1.54× | 429206 | 253624 |
| real | csr | 1 | 588.6 | 239.7 | 2.46× | 2.35× | 283169 | 184897 |
| real | csr | 12 | 536.1 | 227.0 | 2.36× | 2.31× | 283169 | 184897 |
| many | dense | 1 | 1241.6 | 992.0 | 1.25× | 1.09× | 749185 | 730603 |
| many | dense | 12 | 856.2 | 694.1 | 1.23× | 1.21× | 958519 | 923457 |
| many | csr | 1 | 743.8 | 536.4 | 1.39× | 1.22× | 741889 | 725537 |
| many | csr | 12 | 656.2 | 502.6 | 1.31× | 1.27× | 756953 | 740600 |
| wide | dense | 1 | 1559.1 | 1433.5 | 1.09× | 1.10× | 895055 | 869630 |
| wide | dense | 12 | 1100.4 | 943.2 | 1.17× | 1.19× | 941027 | 919717 |
| wide | csr | 1 | 663.0 | 486.7 | 1.36× | 1.35× | 885169 | 860625 |
| wide | csr | 12 | 627.2 | 456.5 | 1.37× | 1.44× | 885169 | 860625 |
| partial | dense | 1 | 698.6 | 583.1 | 1.20× | 1.15× | 228692 | 187156 |
| partial | dense | 12 | 397.5 | 267.5 | 1.49× | 1.56× | 273839 | 229286 |
| partial | csr | 1 | 245.5 | 115.4 | 2.13× | 2.09× | 224688 | 183760 |
| partial | csr | 12 | 231.8 | 110.4 | 2.10× | 1.99× | 224688 | 183760 |
| skew | dense | 1 | 532.4 | 512.8 | 1.04× | 1.00× | 204396 | 204336 |
| skew | dense | 12 | 353.7 | 353.8 | 1.00× | 0.99× | 236188 | 238137 |
| skew | csr | 1 | 236.4 | 233.8 | 1.01× | 1.00× | 202273 | 202305 |
| skew | csr | 12 | 224.4 | 223.0 | 1.01× | 1.03× | 202273 | 202305 |

## Comparison with scikit-learn

The [driver](../../../lloyd_compare.py) measures GoAI again over five
100 ms samples. Each scikit-learn time is the median of five fits
after warm-up with a single initialization, identical initial centers,
zero tolerance and the same iteration limit. Worker limits apply to
GOMAXPROCS and native thread pools. Actual scheduling may differ.
All times are microseconds.

The first ratio compares GoAI CSR with the faster of scikit-learn
Lloyd and Elkan on the same CSR matrix. For the weighted controls,
NumPy identifies distinct rows and their multiplicities outside the
timer. Scikit-learn receives those pregrouped rows in first-occurrence
order and expands predicted labels inside the timer. GoAI still
receives the original CSR observations. The second ratio compares
the faster weighted control with GoAI CSR. Diff is the maximum label
disagreement count across the four controls.

| Case | Workers | Distinct | GoAI | Lloyd | Elkan | Ratio | Weighted Lloyd | Weighted Elkan | Weighted ratio | Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| flags | 1 | 128 | 170.1 | 1720.3 | 7367.0 | 10.11× | 332.8 | 619.1 | 1.96× | 0 |
| many | 1 | 384 | 504.2 | 9230.5 | 26694.9 | 18.31× | 1310.8 | 3694.0 | 2.60× | 0 |
| partial | 1 | 128 | 114.9 | 1040.2 | 3806.9 | 9.05× | 343.6 | 665.8 | 2.99× | 0 |
| real | 1 | 128 | 226.2 | 3271.5 | 9713.8 | 14.46× | 409.1 | 870.5 | 1.81× | 0 |
| skew | 1 | 512 | 232.2 | 988.5 | 2650.3 | 4.26× | 469.4 | 1038.5 | 2.02× | 0 |
| sparseBits | 1 | 512 | 345.6 | 4327.8 | 12071.7 | 12.52× | 896.3 | 2257.6 | 2.59× | 0 |
| wide | 1 | 256 | 462.4 | 5215.5 | 10379.5 | 11.28× | 877.6 | 1807.0 | 1.90× | 0 |
| wideBits | 1 | 256 | 489.9 | 5167.5 | 9086.7 | 10.55× | 491.2 | 840.4 | 1.00× | 0 |
| flags | 12 | 128 | 203.7 | 3945.2 | 42623.2 | 19.37× | 1153.2 | 1729.9 | 5.66× | 0 |
| many | 12 | 384 | 529.8 | 5883.9 | 155201.0 | 11.11× | 2022.8 | 19670.0 | 3.82× | 0 |
| partial | 12 | 128 | 110.1 | 2546.0 | 21592.2 | 23.12× | 1346.6 | 2246.9 | 12.23× | 0 |
| real | 12 | 128 | 225.4 | 7047.7 | 60130.3 | 31.26× | 1072.4 | 2534.9 | 4.76× | 0 |
| skew | 12 | 512 | 223.4 | 4300.0 | 15436.8 | 19.25× | 1689.7 | 5196.8 | 7.56× | 0 |
| sparseBits | 12 | 512 | 329.7 | 7441.1 | 77289.0 | 22.57× | 3207.5 | 12675.4 | 9.73× | 0 |
| wide | 12 | 256 | 471.1 | 14125.2 | 76477.5 | 29.99× | 2060.7 | 6457.9 | 4.37× | 0 |
| wideBits | 12 | 256 | 617.6 | 9453.6 | 61422.6 | 15.31× | 2172.2 | 4853.9 | 3.52× | 0 |

## Existing controls

These one-worker runs cover the original sparse, dense and binary
fixtures, including mostly unique observations. Times are median
microseconds per fit over three interleaved 120 ms samples.
Ratios divide prior by new.

| Suite | Case | Prior | New | Ratio | Prior B/op | New B/op |
|---|---|---:|---:|---:|---:|---:|
| LloydCSR | narrow | 1643.7 | 1816.0 | 0.91× | 144008 | 144040 |
| LloydCSR | medium | 1354.8 | 1514.4 | 0.89× | 181793 | 181825 |
| LloydCSR | odd | 1517.2 | 1676.4 | 0.91× | 213104 | 213136 |
| LloydCSR | wide | 1296.3 | 1433.3 | 0.90× | 329249 | 329281 |
| LloydCSR | vocabulary | 1738.2 | 1976.6 | 0.88× | 1640881 | 1640913 |
| LloydCSR | many | 9711.0 | 10441.0 | 0.93× | 708098 | 708131 |
| LloydCSR | partial | 540.1 | 547.4 | 0.99× | 262576 | 262608 |
| LloydCSR | separated | 239.7 | 249.2 | 0.96× | 230945 | 230977 |
| LloydCSR | flags | 1035.9 | 1069.3 | 0.97× | 181793 | 181825 |
| LloydCSR | control | 1219.9 | 1225.1 | 1.00× | 123649 | 123649 |
| LloydWorkload | tiny | 4.6 | 4.7 | 0.98× | 3753 | 3753 |
| LloydWorkload | plane | 3685.4 | 3686.6 | 1.00× | 198449 | 198449 |
| LloydWorkload | low | 2760.0 | 2765.7 | 1.00× | 108081 | 108081 |
| LloydWorkload | overlap | 4401.3 | 4404.5 | 1.00× | 102833 | 102833 |
| LloydWorkload | separated | 135.0 | 135.8 | 0.99× | 102833 | 102833 |
| LloydWorkload | many | 42346.6 | 42336.4 | 1.00× | 419765 | 419765 |
| LloydWorkload | wide | 48271.8 | 47702.6 | 1.01× | 221877 | 221877 |
| LloydWorkload | odd | 7425.9 | 7432.1 | 1.00× | 136961 | 136961 |
| LloydWorkload | singleStep | 128.6 | 127.6 | 1.01× | 105521 | 105521 |
| LloydWorkload | partial | 762.5 | 759.4 | 1.00× | 105521 | 105521 |
| LloydWorkload | flags | 1217.6 | 1221.0 | 1.00× | 386600 | 386632 |
| LloydWorkload | sparseBits | 1947.2 | 1932.6 | 1.01× | 828968 | 829000 |
| LloydWorkload | partialBits | 476.1 | 484.9 | 0.98× | 335984 | 336016 |
| LloydWorkload | repeatBits | 776.9 | 806.3 | 0.96× | 582312 | 582344 |
| LloydWorkload | wideBits | 5739.6 | 5791.1 | 0.99× | 1305016 | 1305048 |
| LloydWorkload | denseBits | 6604.8 | 6567.2 | 1.01× | 4798870 | 4798870 |

## Longer control runs

Several CSR controls slowed in the first run. For example, the
vocabulary fixture had a prior/new ratio of 0.88×. To check for
timing drift, the following [second run](lurecheck.txt) reverses
the build order and doubles the sample duration to 240 ms.
Both sets of results are retained. The larger slowdowns did
not reproduce consistently. The extra state costs 32 bytes per
indexed fit before any savings from grouping.

| Case | Prior µs | New µs | Ratio |
|---|---:|---:|---:|
| narrow | 1654.9 | 1651.0 | 1.00× |
| medium | 1373.0 | 1404.6 | 0.98× |
| odd | 1536.9 | 1533.4 | 1.00× |
| wide | 1314.5 | 1307.0 | 1.01× |
| vocabulary | 1776.7 | 1764.2 | 1.01× |
| many | 9885.7 | 9834.3 | 1.01× |
| partial | 551.1 | 553.5 | 1.00× |
| separated | 244.1 | 252.5 | 0.97× |
| flags | 1046.8 | 1069.3 | 0.98× |
| control | 1224.1 | 1246.6 | 0.98× |

## Verification

The native and purego versions of both APIs matched prior GoAI labels
and centers byte for byte. The [tests](../../../../../classic/lloyd_repeat_test.go)
compare against exhaustive ordered updates on shuffled observations,
empty clusters, tied initial centers, iteration limits and sums
sensitive to rounding. They also check truncated batches and reject changed values,
columns or row boundaries at the end of a batch.
The Python driver checks every fitted center and reports label
differences even on the iteration-limited fixture.

| Workers | Native | Pure Go | External controls |
|---|---|---|---|
| 1 | [log](lu-p1.txt) | [log](lupurego-p1.txt) | [CSV](luext1.csv) |
| 12 | [log](lu-p12.txt) | [log](lupurego-p12.txt) | [CSV](luext12.csv) |

The [control log](lucontrol.txt) covers the earlier fixtures.

## Reproduction

Run at the repository root with the Python packages above and
threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" 665c07f66
mkdir "$tmp/ref" "$tmp/out"
for tag in '' purego; do
  (cd "$tmp/prior" && go test -tags="$tag" -c ./classic -o "$tmp/base$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  if [ -z "$tag" ]; then
    GOAI_LLOYD_DIR="$tmp/ref" "$tmp/base.test" -test.run '^TestExportLloydRepeated$'
  fi
  for phase in base new; do
    for test in LloydRepeated LloydRepeatedDense; do
      GOAI_LLOYD_DIR="$tmp/out" "$tmp/$phase$tag.test" -test.run "^TestExport$test$"
      diff -qr "$tmp/ref" "$tmp/out"
    done
  done
  for p in 1 12; do
    for phase in base new new base base new; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^BenchmarkLloydRepeated$' -test.benchmem -test.benchtime 120ms
    done > "$tmp/lu$tag-p$p.txt"
  done
done
git worktree remove "$tmp/prior"
for phase in base new new base base new; do
  echo "$phase"
  GOMAXPROCS=1 "$tmp/$phase.test" -test.run '^$' \
    -test.bench '^BenchmarkLloyd(CSR|Workload)$' -test.benchmem -test.benchtime 120ms
done > "$tmp/lucontrol.txt"
for phase in new base base new new base; do
  echo "$phase"
  GOMAXPROCS=1 "$tmp/$phase.test" -test.run '^$' \
    -test.bench '^BenchmarkLloydCSR$' -test.benchmem -test.benchtime 240ms
done > "$tmp/lurecheck.txt"
for p in 1 12; do
  LOKY_MAX_CPU_COUNT=12 python3 internal/benchcompare/lloyd_compare.py \
    "$tmp/new.test" --repeated --workers "$p" --rounds 5 > "$tmp/luext$p.csv"
done
```
