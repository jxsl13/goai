# Exact binary nearest neighbors

Apple M2 Pro, Go 1.27.5 darwin/arm64, FAISS CPU 1.16.1 with ARM NEON,
NumPy 2.5.1 and SciPy 1.18.0. The [seeded workloads](../../../../../classic/knn_bits_workload_test.go)
use distinct training and query draws, float64 coordinates and uniform
votes over seven possible labels. The feature probability is the chance
of drawing a one in each coordinate.

| Case | Train | Features | Queries | k | Metric | Feature probability |
|---|---:|---:|---:|---:|---|---:|
| short | 2048 | 32 | 128 | 5 | L2 | 1/2 |
| word | 4096 | 64 | 256 | 5 | L1 | 1/2 |
| tail | 2049 | 127 | 129 | 7 | L2 | 1/2 |
| dense | 4096 | 256 | 256 | 5 | L2 | 1/2 |
| sparse | 4096 | 512 | 128 | 9 | L1 | 1/32 |
| image | 2048 | 784 | 128 | 5 | L2 | 1/4 |
| wide | 2048 | 1024 | 128 | 5 | L2 | 1/2 |
| largeK | 2048 | 128 | 64 | 512 | L1 | 1/4 |

## Method

The number of differing bits equals L1 distance and squared L2
distance. GoAI checks every training coordinate before accepting the
index. Each query is validated while packing. The first nonbinary
query can build a second, general-purpose index that is then reused.
This cold cost is outside the binary measurements. The original training
rows remain available. The packed copy uses eight bytes per row through
64 features and a multiple of 16 bytes per row thereafter.

Eligible inputs have at least 128 training rows and 32–4096 features.
On Apple ARM64 with byte dot products, small-k Euclidean queries through
32 features keep the original search. The short case exercises this
control. Small neighborhoods use an ordered heap. Large neighborhoods
can use a stable counting sort with a score buffer of four bytes per
training row per worker. Ties always favor earlier training rows.
The tests compare ranks to exhaustive float64 sorting and cover
mixed queries, duplicates, both voting modes and regression.

## Paired Go measurements

Median microseconds over three interleaved samples per build with
100 ms targets. Time and allocation columns report native results.
Speedups divide the previous median by the new median at matching
worker limits and build tags. Logs cover [native one](paired-1.txt),
[native 12](paired-12.txt), [purego one](pairedpurego-1.txt)
and [purego 12](pairedpurego-12.txt). Continuous controls cover
[one worker](control-1.txt) and [12 workers](control-12.txt).

| Case | Workers | Before µs | After µs | Speedup | Pure Go speedup | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| short/fit | 1 | 76.63 | 75.40 | 1.02× | 2.37× | 152960 | 152960 |
| short/predict | 1 | 146.52 | 143.69 | 1.02× | 3.45× | 1167 | 1166 |
| word/fit | 1 | 365.73 | 91.54 | 4.00× | 14.18× | 296248 | 65916 |
| word/predict | 1 | 3622.98 | 734.46 | 4.93× | 51.47× | 2176 | 2163 |
| tail/fit | 1 | 204.11 | 195.40 | 1.04× | 2.25× | 369024 | 59772 |
| tail/predict | 1 | 347.98 | 320.69 | 1.09× | 5.38× | 1339 | 1265 |
| dense/fit | 1 | 594.01 | 286.89 | 2.07× | 2.25× | 1202304 | 164220 |
| dense/predict | 1 | 1852.77 | 1130.60 | 1.64× | 6.66× | 2982 | 2165 |
| sparse/fit | 1 | 36896.83 | 549.01 | 67.21× | 14.08× | 2240712 | 295292 |
| sparse/predict | 1 | 272338.75 | 874.35 | 311.48× | 102.47× | 1736 | 1140 |
| image/fit | 1 | 952.83 | 440.79 | 2.16× | 2.38× | 1724416 | 246140 |
| image/predict | 1 | 1436.26 | 697.76 | 2.06× | 8.09× | 1468 | 1139 |
| wide/fit | 1 | 1137.40 | 543.07 | 2.09× | 2.27× | 2224256 | 278908 |
| wide/predict | 1 | 1862.95 | 740.02 | 2.52× | 9.35× | 1561 | 1139 |
| largeK/fit | 1 | 5.33 | 78.93 | 0.07× | 0.02× | 16648 | 49532 |
| largeK/predict | 1 | 12560.63 | 393.62 | 31.91× | 23.09× | 4777 | 683 |
| short/fit | 12 | 78.56 | 78.29 | 1.00× | 3.57× | 152972 | 152972 |
| short/predict | 12 | 63.33 | 62.39 | 1.02× | 2.47× | 1321 | 1260 |
| word/fit | 12 | 356.60 | 62.45 | 5.71× | 13.16× | 296248 | 65937 |
| word/predict | 12 | 537.23 | 169.22 | 3.17× | 34.05× | 2277 | 2201 |
| tail/fit | 12 | 161.43 | 82.62 | 1.95× | 4.93× | 369100 | 59790 |
| tail/predict | 12 | 103.70 | 88.88 | 1.17× | 3.84× | 1504 | 1284 |
| dense/fit | 12 | 350.81 | 99.79 | 3.52× | 5.78× | 1202443 | 164237 |
| dense/predict | 12 | 358.75 | 230.67 | 1.56× | 6.21× | 4018 | 2189 |
| sparse/fit | 12 | 10863.45 | 154.92 | 70.12× | 24.19× | 2334451 | 295310 |
| sparse/predict | 12 | 28667.41 | 190.64 | 150.37× | 66.56× | 3082 | 1164 |
| image/fit | 12 | 586.17 | 124.09 | 4.72× | 7.92× | 1724556 | 246157 |
| image/predict | 12 | 329.88 | 166.30 | 1.98× | 6.86× | 2027 | 1161 |
| wide/fit | 12 | 631.92 | 148.31 | 4.26× | 7.36× | 2224394 | 278925 |
| wide/predict | 12 | 407.29 | 181.70 | 2.24× | 8.18× | 2240 | 1162 |
| largeK/fit | 12 | 5.54 | 49.08 | 0.11× | 0.06× | 16648 | 49549 |
| largeK/predict | 12 | 1805.52 | 103.26 | 17.48× | 14.25× | 6872 | 783 |

The biggest change was the sparse 512-feature Manhattan workload,
where the prior search took 272.34 ms on one worker. The binary
index took 0.87 ms for the same 128 queries. In the 512-neighbor
case, the previous classifier deferred all distance work until
prediction. Building an index raised one-worker fit time from
5.33 to 78.93 µs but reduced the 64-query batch from 12.56 to
0.39 ms. Continuous fit and prediction controls stayed within 2%
of the previous revision on this machine.

## External prediction measurements

The [driver](../../../../../testdata/bench_binary_knn.py) measures
five 100 ms Go samples and five warmed Python calls, taking medians.
FAISS IndexBinaryFlat searches packed bits. FAISS times include
NumPy voting, with a second column for already packed queries.
The first FAISS column includes conversion from float64 input.
SciPy cdist uses Hamming distance, stable sorting and the same votes.
The worker setting controls Go and FAISS OpenMP. SciPy cdist runs
with its default settings. These are batch classification times
with a fitted index. Separate fit and FAISS index construction times
appear in the [one-worker](compare-1.csv) and [12-worker](compare-12.csv)
CSVs.

| Case | Workers | GoAI µs | FAISS µs | FAISS packed µs | SciPy µs | FAISS / GoAI |
|---|---:|---:|---:|---:|---:|---:|
| dense | 1 | 1127.04 | 1097.38 | 1060.25 | 116243.83 | 0.97× |
| image | 1 | 677.00 | 1179.83 | 1113.71 | 70412.25 | 1.74× |
| largeK | 1 | 387.95 | 3950.00 | 3951.33 | 8817.29 | 10.18× |
| short | 1 | 143.19 | 305.67 | 292.08 | 8903.50 | 2.13× |
| sparse | 1 | 880.11 | 904.25 | 868.54 | 102926.00 | 1.03× |
| tail | 1 | 316.03 | 347.42 | 323.33 | 17565.29 | 1.10× |
| wide | 1 | 734.47 | 1134.67 | 1078.38 | 93807.08 | 1.54× |
| word | 1 | 739.43 | 1159.92 | 1113.42 | 48392.04 | 1.57× |
| dense | 12 | 230.43 | 1255.33 | 1252.92 | 116248.12 | 5.45× |
| image | 12 | 164.98 | 802.46 | 731.79 | 70198.42 | 4.86× |
| largeK | 12 | 103.33 | 973.96 | 938.00 | 8828.46 | 9.43× |
| short | 12 | 62.51 | 585.96 | 609.08 | 8912.08 | 9.37× |
| sparse | 12 | 189.96 | 778.08 | 714.79 | 121974.25 | 4.10× |
| tail | 12 | 88.40 | 827.67 | 806.04 | 17838.25 | 9.36× |
| wide | 12 | 178.64 | 853.46 | 783.08 | 96193.79 | 4.78× |
| word | 12 | 171.10 | 1471.46 | 1469.79 | 48355.92 | 8.60× |

GoAI led the FAISS comparison including query packing in seven of
eight cases with one worker and all eight at 12 workers. FAISS led
on single-worker dense queries. Starting with prepacked queries
also put FAISS slightly ahead on single-worker sparse queries.
The short cases include Python dispatch and voting overhead.
All eight label arrays matched both references and the previous
GoAI build at both worker limits. The stable SciPy sort provides
a correctness check and incurs a full sort per query.

## Reproduction

Run at the repository root with faiss-cpu, NumPy and SciPy installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 5bf9dc08c
cp classic/knn_bits_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o $tmp/after$tag.test
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_BINARY_KNN_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportBinaryKNN$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkBinaryKNN$' -test.benchmem -test.benchtime=100ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 for phase in before after after before before after;do
  echo "$phase"
  GOMAXPROCS=$w $tmp/$phase.test -test.run '^$' -test.bench '^BenchmarkKNNWorkload$/(dense|wide|image|wideL1)$/' -test.benchmem -test.benchtime=100ms
 done >$tmp/control-$w.txt
done
for w in 1 12;do
 python3 testdata/bench_binary_knn.py "$tmp/after.test" --workers "$w" >"$tmp/compare-$w.csv"
done
rm "$tmp/base/classic/knn_bits_workload_test.go"
git worktree remove "$tmp/base"
```
