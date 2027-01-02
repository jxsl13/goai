# Repeated observations in k-means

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

The sparse paths sample for duplicates, then verify every shared
assignment against the complete stored row. A compact table stores
the first occurrence of each distinct observation. If more than a
quarter of rows are distinct, fingerprints collide on unequal rows
or probing becomes expensive, fitting falls back to the ordinary
algorithm. Sampling can miss an opportunity without affecting results.

Only representatives need nearest-center scores and movement bounds.
Real observations still contribute to each centroid in their original
order. Binary counts through 2⁵³ are exact in float64, so duplicate
multiplicities can be added or subtracted directly as assignments
change. The final pass expands compact labels backwards to avoid
overwriting a label still needed by an earlier observation.

## Paired Go measurements

Timings in microseconds cover a complete fit, including validation,
duplicate detection and label expansion. Dense uses KMeans and CSR
uses KMeansCSR with preconverted input. Medians use three interleaved
120 ms samples per build. Ratios divide prior (380b8e9d8) by new for
the same input format and worker limit. Pure compares purego builds.
All other columns use native ARM64. Allocation traffic is bytes per fit.

| Case | Input | Workers | Prior | New | Ratio | Pure | Prior B/op | New B/op |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| flags | dense | 1 | 892.9 | 422.6 | 2.11× | 1.58× | 722440 | 370600 |
| flags | dense | 12 | 485.2 | 252.0 | 1.92× | 1.64× | 722576 | 370658 |
| flags | csr | 1 | 657.5 | 166.3 | 3.95× | 5.77× | 312833 | 235041 |
| flags | csr | 12 | 427.3 | 165.5 | 2.58× | 2.71× | 312914 | 235041 |
| wideBits | dense | 1 | 2394.9 | 1341.3 | 1.79× | 1.37× | 1649048 | 1124408 |
| wideBits | dense | 12 | 983.5 | 655.1 | 1.50× | 1.38× | 1649184 | 1124511 |
| wideBits | csr | 1 | 1488.2 | 480.5 | 3.10× | 4.95× | 657809 | 584113 |
| wideBits | csr | 12 | 762.9 | 496.6 | 1.54× | 1.70× | 657857 | 584146 |
| sparseBits | dense | 1 | 1563.6 | 602.6 | 2.59× | 2.19× | 823352 | 656728 |
| sparseBits | dense | 12 | 675.4 | 443.8 | 1.52× | 1.56× | 823450 | 656818 |
| sparseBits | csr | 1 | 1332.9 | 344.0 | 3.87× | 5.32× | 528433 | 503889 |
| sparseBits | csr | 12 | 613.0 | 338.8 | 1.81× | 2.17× | 528519 | 503960 |
| real | dense | 1 | 2006.7 | 1304.4 | 1.54× | 1.95× | 387336 | 297814 |
| real | dense | 12 | 1075.8 | 868.0 | 1.24× | 1.36× | 527256 | 444645 |
| real | csr | 1 | 1224.4 | 523.9 | 2.34× | 3.41× | 361985 | 283169 |
| real | csr | 12 | 809.2 | 521.7 | 1.55× | 1.65× | 362096 | 283169 |
| many | dense | 1 | 2901.8 | 1123.3 | 2.58× | 4.09× | 789461 | 747633 |
| many | dense | 12 | 1135.0 | 847.7 | 1.34× | 1.80× | 1040619 | 965949 |
| many | csr | 1 | 2448.1 | 637.4 | 3.84× | 5.77× | 773601 | 741889 |
| many | csr | 12 | 999.8 | 652.4 | 1.53× | 2.04× | 811203 | 756953 |
| wide | dense | 1 | 2308.3 | 1548.4 | 1.49× | 1.83× | 934177 | 894819 |
| wide | dense | 12 | 1452.0 | 1108.4 | 1.31× | 1.35× | 1052361 | 992438 |
| wide | csr | 1 | 1420.5 | 616.0 | 2.31× | 3.31× | 919953 | 885169 |
| wide | csr | 12 | 1006.0 | 611.7 | 1.64× | 1.66× | 920064 | 885169 |
| partial | dense | 1 | 743.1 | 669.8 | 1.11× | 1.34× | 266802 | 228576 |
| partial | dense | 12 | 448.0 | 399.6 | 1.12× | 1.13× | 321252 | 285291 |
| partial | csr | 1 | 336.8 | 228.1 | 1.48× | 2.03× | 262544 | 224688 |
| partial | csr | 12 | 290.1 | 226.4 | 1.28× | 1.42× | 262608 | 224688 |
| skew | dense | 1 | 574.3 | 502.5 | 1.14× | 1.33× | 233192 | 204260 |
| skew | dense | 12 | 388.6 | 351.1 | 1.11× | 1.17× | 274109 | 236810 |
| skew | csr | 1 | 294.3 | 217.0 | 1.36× | 1.68× | 230913 | 202273 |
| skew | csr | 12 | 268.3 | 216.9 | 1.24× | 1.26× | 230984 | 202273 |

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
| flags | 1 | 128 | 170.2 | 1670.9 | 7169.3 | 9.81× | 324.2 | 603.0 | 1.90× | 0 |
| many | 1 | 384 | 636.0 | 9240.1 | 25920.0 | 14.53× | 1275.0 | 3589.2 | 2.00× | 0 |
| partial | 1 | 128 | 233.4 | 1036.3 | 3808.9 | 4.44× | 344.5 | 662.9 | 1.48× | 0 |
| real | 1 | 128 | 539.1 | 3274.5 | 9489.4 | 6.07× | 399.7 | 846.0 | 0.74× | 0 |
| skew | 1 | 512 | 222.1 | 980.6 | 2655.5 | 4.42× | 472.2 | 1035.5 | 2.13× | 0 |
| sparseBits | 1 | 512 | 344.0 | 4319.3 | 11738.2 | 12.56× | 864.0 | 2191.2 | 2.51× | 0 |
| wide | 1 | 256 | 611.1 | 5223.2 | 10106.1 | 8.55× | 859.1 | 1758.3 | 1.41× | 0 |
| wideBits | 1 | 256 | 480.0 | 5160.0 | 9077.5 | 10.75× | 493.7 | 843.5 | 1.03× | 0 |
| flags | 12 | 128 | 165.9 | 3861.2 | 42360.6 | 23.27× | 706.1 | 1974.9 | 4.26× | 0 |
| many | 12 | 384 | 651.7 | 5919.2 | 152085.1 | 9.08× | 1989.2 | 13769.7 | 3.05× | 0 |
| partial | 12 | 128 | 228.9 | 2188.1 | 22081.1 | 9.56× | 757.2 | 1522.2 | 3.31× | 0 |
| real | 12 | 128 | 529.2 | 4606.7 | 56791.4 | 8.71× | 783.3 | 2303.4 | 1.48× | 0 |
| skew | 12 | 512 | 218.9 | 2786.3 | 13555.5 | 12.73× | 1095.5 | 5108.5 | 5.00× | 0 |
| sparseBits | 12 | 512 | 337.6 | 4207.8 | 70745.1 | 12.46× | 1265.3 | 9728.5 | 3.75× | 0 |
| wide | 12 | 256 | 609.9 | 5744.3 | 59852.8 | 9.42× | 1296.4 | 3739.4 | 2.13× | 0 |
| wideBits | 12 | 256 | 494.4 | 4940.3 | 51879.6 | 9.99× | 1299.5 | 2993.7 | 2.63× | 0 |

## Existing controls

These one-worker runs cover the original sparse, dense and binary
fixtures, including mostly unique observations. Times are median
microseconds per fit over three interleaved 120 ms samples.
Ratios divide prior by new.

| Suite | Case | Prior | New | Ratio | Prior B/op | New B/op |
|---|---|---:|---:|---:|---:|---:|
| LloydCSR | narrow | 1593.9 | 1627.5 | 0.98× | 143976 | 144008 |
| LloydCSR | medium | 1329.4 | 1351.6 | 0.98× | 181761 | 181793 |
| LloydCSR | odd | 1489.4 | 1511.9 | 0.99× | 213072 | 213104 |
| LloydCSR | wide | 1263.7 | 1291.0 | 0.98× | 329217 | 329249 |
| LloydCSR | vocabulary | 1666.3 | 1679.2 | 0.99× | 1640849 | 1640881 |
| LloydCSR | many | 9601.6 | 9633.8 | 1.00× | 708067 | 708098 |
| LloydCSR | partial | 528.0 | 536.6 | 0.98× | 262544 | 262576 |
| LloydCSR | separated | 233.2 | 238.8 | 0.98× | 230913 | 230945 |
| LloydCSR | flags | 1411.4 | 1030.7 | 1.37× | 181761 | 181793 |
| LloydCSR | control | 1202.1 | 1203.7 | 1.00× | 123649 | 123649 |
| LloydWorkload | tiny | 4.6 | 4.6 | 1.00× | 3753 | 3753 |
| LloydWorkload | plane | 3614.4 | 3628.9 | 1.00× | 198449 | 198449 |
| LloydWorkload | low | 2719.9 | 2722.5 | 1.00× | 108081 | 108081 |
| LloydWorkload | overlap | 4328.0 | 4336.2 | 1.00× | 102833 | 102833 |
| LloydWorkload | separated | 132.2 | 132.1 | 1.00× | 102833 | 102833 |
| LloydWorkload | many | 41528.7 | 41529.4 | 1.00× | 419765 | 419765 |
| LloydWorkload | wide | 46388.9 | 46324.6 | 1.00× | 221877 | 221877 |
| LloydWorkload | odd | 7303.1 | 7314.4 | 1.00× | 136961 | 136961 |
| LloydWorkload | singleStep | 126.4 | 126.1 | 1.00× | 105521 | 105521 |
| LloydWorkload | partial | 750.2 | 751.7 | 1.00× | 105521 | 105521 |
| LloydWorkload | flags | 1156.3 | 1158.1 | 1.00× | 386568 | 386600 |
| LloydWorkload | sparseBits | 1829.2 | 1834.1 | 1.00× | 828936 | 828968 |
| LloydWorkload | partialBits | 452.5 | 459.3 | 0.99× | 335952 | 335984 |
| LloydWorkload | repeatBits | 744.5 | 752.8 | 0.99× | 543496 | 582312 |
| LloydWorkload | wideBits | 5529.0 | 5547.7 | 1.00× | 1304984 | 1305016 |
| LloydWorkload | denseBits | 6424.3 | 6428.7 | 1.00× | 4798836 | 4798836 |

## Findings and limitations

Across these repeated-row fixtures, single-worker CSR improved by
1.36–3.95× over prior GoAI. The 101-center fit fell from 2.45 ms to
0.64 ms. The fastest ungrouped scikit-learn implementation took
4.42–14.53× as long as GoAI CSR at one worker. On the real fixture,
weighted Lloyd with duplicate detection excluded took 400 µs versus
539 µs for GoAI including grouping. The two wideBits times in that
comparison were within 3%. The 12-worker results include thread
scheduling costs and need not be faster than a single worker.

Some original CSR controls took about 2% longer, including narrow
and wide. The original dense repeatBits control allocated about
39 KB more per call. Every external comparison gave identical labels
and maximum absolute center error below 6e-15.

## Verification

The native and purego versions of both APIs matched prior GoAI labels
and centers byte for byte. The [tests](../../../../../classic/lloyd_repeat_test.go)
compare against exhaustive ordered updates on shuffled observations,
empty clusters, tied initial centers, iteration limits and sums
sensitive to rounding. They also check collisions and fallback.
The Python driver checks every fitted center and reports label
differences even on the iteration-limited fixture.

| Workers | Native | Pure Go | External controls |
|---|---|---|---|
| 1 | [log](ls-p1.txt) | [log](lspurego-p1.txt) | [CSV](lsext1.csv) |
| 12 | [log](ls-p12.txt) | [log](lspurego-p12.txt) | [CSV](lsext12.csv) |

The [control log](lscontrol.txt) covers the earlier fixtures.

## Reproduction

Run at the repository root with the Python packages above and
threadpoolctl installed. Copy the benchmark and export helpers to
the disposable prior checkout.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" 380b8e9d8
cp classic/lloyd_workload_test.go classic/lloyd_repeat_workload_test.go "$tmp/prior/classic/"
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
    done > "$tmp/ls$tag-p$p.txt"
  done
done
rm "$tmp/prior/classic/lloyd_repeat_workload_test.go"
git -C "$tmp/prior" restore classic/lloyd_workload_test.go
git worktree remove "$tmp/prior"
for phase in base new new base base new; do
  echo "$phase"
  GOMAXPROCS=1 "$tmp/$phase.test" -test.run '^$' \
    -test.bench '^BenchmarkLloyd(CSR|Workload)$' -test.benchmem -test.benchtime 120ms
done > "$tmp/lscontrol.txt"
for p in 1 12; do
  LOKY_MAX_CPU_COUNT=12 python3 internal/benchcompare/lloyd_compare.py \
    "$tmp/new.test" --repeated --workers "$p" --rounds 5 > "$tmp/lsext$p.csv"
done
```
