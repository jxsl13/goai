# DBSCAN with binary features

Apple M2 Pro, Go 1.27.5 darwin/arm64, FAISS CPU 1.16.1,
scikit-learn 1.9.0, SciPy 1.18.0 and NumPy 2.5.1.
[Seeded workloads](../../../../../classic/dbscan_bits_workload_test.go)
use binary float64 rows drawn from random centers. Each flip selects
one coordinate with replacement. On cases with flips every 29th row
is replaced by a random observation. The skew centers start with
64 zeros. All cases require seven samples including the point itself.

| Case | Rows | Features | Centers | Flips | Metric | Epsilon |
|---|---:|---:|---:|---:|---|---:|
| duplicates | 2048 | 128 | 128 | 0 | L2 | 0.5 |
| flags | 2048 | 64 | 128 | 1 | L1 | 2.25 |
| patches | 2049 | 127 | 128 | 2 | L2 | 2.1 |
| wide | 2048 | 512 | 128 | 3 | L1 | 6.25 |
| noise | 2048 | 256 | 2048 | 0 | L2 | 2.1 |
| dense | 1024 | 64 | 2 | 3 | L1 | 7.25 |
| broad | 2048 | 128 | 64 | 10 | L2 | 4.2 |
| skew | 2048 | 129 | 64 | 2 | L1 | 4.25 |

## Search

For binary coordinates the count of differing bits equals L1 and
squared L2 distance. GoAI checks every coordinate when packing the
input. At an integer bit radius of zero, identical codes form groups.
At radius r, a neighbor must agree on at least one of r+1 disjoint
blocks. The index scans matching hash buckets, verifies each candidate
by counting differing bits and keeps the original seed order. The
sum of the squared bucket sizes bounds total candidate visits.
If that bound grows too large or the blocks would be too short,
a packed scan takes over. It can cache up to 32 neighbors per point
and streams larger neighborhoods during expansion.

## Paired fit measurements

Medians from three interleaved samples per build with 140 ms targets.
Times and allocation traffic per fit use native builds. Ratios divide
old by new median at matching worker limits and build tags.
Logs cover [native one](paired-1.txt), [native 12](paired-12.txt),
[purego one](pairedpurego-1.txt) and [purego 12](pairedpurego-12.txt).
Controls include continuous DBSCAN and binary k-NN at
[one worker](control-1.txt) and [12 workers](control-12.txt).

| Case | Workers | Before µs | After µs | Speedup | Pure Go speedup | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| duplicates | 1 | 13569.13 | 105.72 | 128.35× | 62.55× | 630696 | 83188 |
| flags | 1 | 4758.97 | 367.28 | 12.96× | 33.26× | 661352 | 224880 |
| patches | 1 | 13170.61 | 674.70 | 19.52× | 53.28× | 652896 | 366704 |
| wide | 1 | 216185.25 | 1202.38 | 179.80× | 98.98× | 1444592 | 412272 |
| noise | 1 | 264077.04 | 359.64 | 734.27× | 315.77× | 647488 | 305524 |
| dense | 1 | 8247.35 | 456.30 | 18.07× | 6.43× | 111448 | 27520 |
| broad | 1 | 12582.08 | 1999.16 | 6.29× | 6.15× | 598497 | 233344 |
| skew | 1 | 14860.49 | 3134.07 | 4.74× | 3.82× | 1172328 | 366720 |
| duplicates | 12 | 2523.17 | 87.66 | 28.78× | 26.88× | 778572 | 83215 |
| flags | 12 | 1388.27 | 212.07 | 6.55× | 12.29× | 807120 | 282278 |
| patches | 12 | 2467.42 | 317.18 | 7.78× | 20.73× | 799541 | 434368 |
| wide | 12 | 35692.12 | 431.82 | 82.65× | 50.41× | 1637804 | 469648 |
| noise | 12 | 40630.04 | 189.83 | 214.04× | 115.08× | 678284 | 362906 |
| dense | 12 | 5470.61 | 388.05 | 14.10× | 5.72× | 115797 | 27552 |
| broad | 12 | 2423.09 | 523.05 | 4.63× | 5.61× | 779486 | 233377 |
| skew | 12 | 3433.78 | 696.10 | 4.93× | 3.90× | 1484225 | 366758 |

On one worker, the all-noise case fell from 264.08 ms to 0.360 ms.
The 512-feature Manhattan case fell from 216.19 ms to 1.202 ms.
All eight cases used fewer allocated bytes per fit in these samples.
Median times on the continuous DBSCAN and binary k-NN controls stayed
within 3% of baseline. Small differences can reflect host load.

## External fit comparisons

The [driver](../../../dbscan_compare.py) measures three 100 ms Go
samples and three warmed Python calls, including index construction.
FAISS IndexBinaryFlat range search includes conversion from float64,
building the neighbor lists and calling scikit-learn's private
`dbscan_inner` function to assign clusters. This private interface
may change. The four standard scikit-learn DBSCAN configurations
are auto, brute, kd_tree and ball_tree. The table shows the fastest
standard configuration and the ratio of the faster external time to
GoAI. Raw [one-worker](compare-1.csv) and [12-worker](compare-12.csv)
CSVs include all configurations. The sklearn_ns column on FAISS
rows includes the entire FAISS and scikit-learn pipeline.

GOMAXPROCS, OpenMP, VECLIB_MAXIMUM_THREADS, threadpoolctl and n_jobs
set worker limits. Timings depend on the input distribution and host load.

| Case | Workers | Core | Noise | GoAI µs | FAISS pipeline µs | Best sklearn µs | Algorithm | Best external / GoAI |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| broad | 1 | 1825 | 71 | 1980.84 | 4928.38 | 9217.88 | brute | 2.49× |
| dense | 1 | 988 | 36 | 456.07 | 3001.67 | 29056.04 | ball_tree | 6.58× |
| duplicates | 1 | 2048 | 0 | 106.27 | 5020.00 | 9181.12 | brute | 47.24× |
| flags | 1 | 1977 | 71 | 368.51 | 3976.75 | 90101.58 | ball_tree | 10.79× |
| noise | 1 | 0 | 2048 | 355.41 | 4243.50 | 11155.17 | auto | 11.94× |
| patches | 1 | 1978 | 71 | 667.53 | 5016.50 | 9016.79 | brute | 7.51× |
| skew | 1 | 1977 | 71 | 2986.47 | 14068.50 | 279870.08 | brute | 4.71× |
| wide | 1 | 1977 | 71 | 1161.46 | 7511.08 | 906988.08 | ball_tree | 6.47× |
| broad | 12 | 1825 | 71 | 513.12 | 1815.17 | 5770.88 | brute | 3.54× |
| dense | 12 | 988 | 36 | 384.52 | 2452.58 | 11157.67 | brute | 6.38× |
| duplicates | 12 | 2048 | 0 | 85.14 | 2011.33 | 6508.42 | brute | 23.62× |
| flags | 12 | 1977 | 71 | 217.43 | 1833.21 | 25548.75 | auto | 8.43× |
| noise | 12 | 0 | 2048 | 188.93 | 1696.83 | 7474.88 | auto | 8.98× |
| patches | 12 | 1978 | 71 | 306.15 | 3277.25 | 5753.92 | brute | 10.70× |
| skew | 12 | 1977 | 71 | 698.91 | 3261.33 | 51973.96 | brute | 4.67× |
| wide | 12 | 1977 | 71 | 359.40 | 2607.58 | 139839.71 | ball_tree | 7.26× |

The external speedups ranged from 2.49× to 47.24× for these eight
fixtures. All labels and core flags matched each of the five reference
configurations. Native and purego exports also matched their respective
GoAI baselines byte for byte with both worker limits. Additional tests
check shared borders, partial words, the cache boundary, nonbinary
inputs and floating-point thresholds against exhaustive adjacency.

## Reproduction

Run at the repository root with faiss-cpu, scikit-learn, SciPy,
NumPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 9e52a4ccd
cp classic/dbscan_bits_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o $tmp/after$tag.test
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_DBSCAN_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportBinaryDBSCAN$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkBinaryDBSCAN$' -test.benchmem -test.benchtime=140ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 for phase in before after after before before after;do
  echo "$phase"
  GOMAXPROCS=$w $tmp/$phase.test -test.run '^$' -test.bench '^Benchmark(DBSCANWorkload|BinaryKNN)$/(packed|wide|noise|mixed|dense|sparse)$' -test.benchmem -test.benchtime=100ms
 done >$tmp/control-$w.txt
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/dbscan_compare.py "$tmp/after.test" --binary-features --workers "$w" --rounds 3 >"$tmp/compare-$w.csv"
done
rm "$tmp/base/classic/dbscan_bits_workload_test.go"
git worktree remove "$tmp/base"
```
