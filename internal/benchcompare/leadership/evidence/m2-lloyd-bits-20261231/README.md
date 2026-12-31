# K-means on sparse and repeated binary data

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
NumPy 2.5.1 and SciPy 1.18.0. The [workload generator](../../../../../classic/lloyd_workload_test.go)
retains the ten [continuous fixtures](../m2-lloyd-tiles-20261231/README.md)
and adds six float64 binary workloads. K-means starts with the first k
observations. The first k coordinates contain cyclic cluster indicators.
After initialization, one row in three also sets a random indicator.
Other coordinates are Bernoulli draws with probability p. The repeated
case cycles through 128 distinct rows.

| Case | Samples | Features | Centers | Limit | p |
|---|---:|---:|---:|---:|---:|
| flags | 4096 | 128 | 16 | 30 | 1/32 |
| sparseBits | 4096 | 512 | 16 | 30 | 1/32 |
| partialBits | 2048 | 257 | 9 | 3 | 1/32 |
| repeatBits | 8192 | 256 | 16 | 30 | 1/2 |
| wideBits | 2048 | 1024 | 32 | 30 | 1/32 |
| denseBits | 2048 | 256 | 8 | 30 | 1/2 |

## Method

The binary path checks all coordinates before using the positions of
ones in each row. It scores those positions in feature order against
floating-point centroids. Counts and coordinate sums remain integers,
so the algorithm can move contributions between clusters exactly.
Identical dense rows share assignments when there are sufficiently few
distinct rows. Full packed equality is checked before merging any rows.
A hash collision between distinct codes selects the regular solver.

The new path applies to 256 or more samples, 64–4096 features, at most
96 centers and initial coordinates in [0,1]. An early sample can reject
compression. The full check requires at most one eighth of coordinates
to be active or at most one quarter of rows to be distinct. DenseBits
exercises the ordinary solver.

## Paired fits

Median microseconds over three interleaved 120 ms Go samples per build.
Before and after times and allocated bytes per fit refer to native
builds. Ratios divide old by new median at matching worker limits and
build tags. Logs cover [native one](paired-1.txt), [native 12](paired-12.txt),
[purego one](pairedpurego-1.txt) and [purego 12](pairedpurego-12.txt).

| Case | Workers | Before µs | After µs | Speedup | Pure Go speedup | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| tiny | 1 | 4.59 | 4.59 | 1.00× | 1.01× | 3753 | 3753 |
| plane | 1 | 3623.47 | 3629.87 | 1.00× | 1.00× | 198449 | 198449 |
| low | 1 | 2742.11 | 2734.11 | 1.00× | 1.00× | 108081 | 108081 |
| overlap | 1 | 4433.27 | 4399.03 | 1.01× | 1.00× | 102833 | 102833 |
| separated | 1 | 137.45 | 132.45 | 1.04× | 0.99× | 102833 | 102833 |
| many | 1 | 43473.65 | 41608.15 | 1.04× | 1.00× | 419765 | 419765 |
| wide | 1 | 49252.81 | 46338.25 | 1.06× | 1.00× | 221877 | 221877 |
| odd | 1 | 7563.74 | 7337.79 | 1.03× | 1.00× | 136961 | 136961 |
| singleStep | 1 | 131.75 | 128.86 | 1.02× | 1.00× | 105521 | 105521 |
| partial | 1 | 779.55 | 766.34 | 1.02× | 1.00× | 105521 | 105521 |
| flags | 1 | 3855.29 | 1188.77 | 3.24× | 3.98× | 148529 | 386584 |
| sparseBits | 1 | 11600.43 | 1900.07 | 6.11× | 3.11× | 17934300 | 828952 |
| partialBits | 1 | 1609.88 | 478.99 | 3.36× | 1.78× | 4493730 | 335976 |
| repeatBits | 1 | 4046.68 | 777.10 | 5.21× | 1.79× | 18058753 | 543512 |
| wideBits | 1 | 60389.23 | 5749.83 | 10.50× | 7.18× | 23228504 | 1304984 |
| denseBits | 1 | 6563.43 | 6589.03 | 1.00× | 1.00× | 4798828 | 4798836 |
| tiny | 12 | 4.48 | 4.54 | 0.99× | 1.03× | 3753 | 3753 |
| plane | 12 | 3514.11 | 3544.92 | 0.99× | 1.00× | 199919 | 199920 |
| low | 12 | 1599.43 | 1606.88 | 1.00× | 1.00× | 108702 | 108711 |
| overlap | 12 | 3933.09 | 3954.18 | 0.99× | 1.00× | 104249 | 104243 |
| separated | 12 | 119.19 | 117.45 | 1.01× | 1.00× | 102881 | 102881 |
| many | 12 | 13096.58 | 13176.86 | 0.99× | 1.00× | 554780 | 554792 |
| wide | 12 | 18093.46 | 18127.40 | 1.00× | 1.00× | 290834 | 290834 |
| odd | 12 | 5336.78 | 5354.57 | 1.00× | 1.00× | 138032 | 138036 |
| singleStep | 12 | 104.66 | 104.83 | 1.00× | 1.00× | 105554 | 105553 |
| partial | 12 | 524.94 | 525.23 | 1.00× | 1.00× | 105666 | 105664 |
| flags | 12 | 1826.37 | 807.96 | 2.26× | 2.62× | 181952 | 386802 |
| sparseBits | 12 | 4695.32 | 1014.13 | 4.63× | 4.88× | 18013834 | 829077 |
| partialBits | 12 | 911.87 | 377.25 | 2.42× | 2.51× | 4499423 | 336044 |
| repeatBits | 12 | 1948.38 | 391.40 | 4.98× | 3.56× | 18088201 | 543563 |
| wideBits | 12 | 20517.37 | 2411.23 | 8.51× | 9.40× | 23625886 | 1305316 |
| denseBits | 12 | 4403.98 | 4371.35 | 1.01× | 1.01× | 4807721 | 4808843 |

The wideBits one-worker median fell from 60.39 to 5.75 ms and
allocated bytes fell from 23.23 MB to 1.30 MB. On flags, the prior
solver already avoided a dense score matrix. The new indices raised
allocation traffic from 149 KB to 387 KB on one worker.
A [longer control](control.txt) with five 250 ms samples per build
showed a 1.8% increase for plane, from 3.563 to 3.629 ms. Low,
overlap and denseBits stayed within 1% in that repeat.

## External fit comparisons

The [driver](../../../lloyd_compare.py) uses the same initial centers
and iteration caps, with scikit-learn tolerance zero and one initialization.
Go medians use five 100 ms samples. Python medians use five calls after
warm-up. GOMAXPROCS, VECLIB_MAXIMUM_THREADS and threadpoolctl set worker
limits. Timings are microseconds. The final column divides the fastest
reference time by GoAI time.

The CSR columns start with a prebuilt SciPy sparse matrix. Weighted
fits use precomputed unique rows and counts, and include expanding the
labels to all rows. GoAI starts with the full dense input and includes
detection, packing and grouping. The [one-worker](compare-1.csv) and
[12-worker](compare-12.csv) files also include the continuous cases.

| Case | Workers | GoAI | Lloyd | Elkan | CSR Lloyd | CSR Elkan | Weighted Lloyd | Weighted Elkan | Best external / GoAI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| denseBits | 1 | 6419.54 | 6780.71 | 15048.12 | 40477.88 | 25613.04 |  |  | 1.06× |
| flags | 1 | 1168.83 | 5009.29 | 9514.08 | 2685.29 | 8054.08 |  |  | 2.30× |
| partialBits | 1 | 459.26 | 2024.79 | 4278.71 | 767.25 | 2134.12 |  |  | 1.67× |
| repeatBits | 1 | 760.13 | 5676.21 | 18141.88 | 26335.08 | 30044.33 | 394.33 | 705.88 | 0.52× |
| sparseBits | 1 | 1861.93 | 9390.92 | 18489.75 | 3486.62 | 4618.21 |  |  | 1.87× |
| wideBits | 1 | 5620.49 | 26430.58 | 52409.92 | 32081.96 | 11174.50 |  |  | 1.99× |
| denseBits | 12 | 4352.09 | 8006.67 | 11256.79 | 15874.79 | 41310.46 |  |  | 1.84× |
| flags | 12 | 808.02 | 6108.08 | 7611.50 | 4636.92 | 46516.67 |  |  | 5.74× |
| partialBits | 12 | 375.10 | 2631.21 | 3059.25 | 1648.17 | 11878.58 |  |  | 4.39× |
| repeatBits | 12 | 389.08 | 5233.79 | 7841.04 | 8359.71 | 51328.46 | 457.17 | 730.88 | 1.18× |
| sparseBits | 12 | 1010.30 | 10759.62 | 11368.88 | 5068.33 | 25366.83 |  |  | 5.02× |
| wideBits | 12 | 2419.81 | 26822.46 | 23657.58 | 14871.79 | 42215.17 |  |  | 6.15× |

GoAI led the six binary cases at 12 workers. At one worker, scikit-learn
Lloyd with precomputed unique rows and counts led repeatBits. GoAI
took 760 µs including compression, compared with 394 µs for weighted
Lloyd and 5676 µs for dense Lloyd.

All 16 fixtures produced byte-identical exported centers and labels
across GoAI revisions at matching worker limits and build tags.
Maximum absolute center error versus scikit-learn was below 8.89e-15.
All converged label sets matched. GoAI returns the assignments that
produced the final means. Scikit-learn also assigns points to those
means when the iteration cap is reached. The capped partialBits,
partial and singleStep cases differed by 13, 150 and 1143 labels
respectively. The relative inertia difference for partialBits was
below 0.000064.

## Reproduction

Run at repository root with scikit-learn, SciPy, NumPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" c67b11e3b
cp classic/lloyd_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o $tmp/after$tag.test
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_LLOYD_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportLloyd$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkLloydWorkload$' -test.benchmem -test.benchtime=120ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/lloyd_compare.py $tmp/after.test --workers "$w" --rounds 5 >$tmp/compare-$w.csv
done
for phase in after before before after after before before after after before;do
 echo "$phase"
 GOMAXPROCS=1 $tmp/$phase.test -test.run '^$' -test.bench '^BenchmarkLloydWorkload$/(plane|low|overlap|denseBits)$' -test.benchmem -test.benchtime=250ms
done >$tmp/control.txt
git -C "$tmp/base" restore classic/lloyd_workload_test.go
git worktree remove "$tmp/base"
```
