# PCA with repeated and sign-reversed features

Measured on Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0
and NumPy 2.5.1. Each timing covers a complete PCA fit on float64 input.
Data generation and correctness checks are outside the timed interval.

## Reduction and verification

For a group of m equal centered features, the normalized vector with
entries ±1/√m in that group represents their common direction. Entries
outside the group are zero. The signs account for negated copies.
Projection onto this unit vector gives √m times the representative
column, up to sign. Different groups have disjoint support, so expanding
the reduced eigenvectors preserves lengths and angles. When more
directions are requested, signed Helmert contrasts within each group
supply orthogonal null directions.

At least 16 samples and 32 features are needed to try the reduction.
A bit set rejects many distinct features before allocation. Three
centered samples propose groups. Every centered value must agree
exactly with its signed representative. On a mismatch the first disagreeing row replaces the middle sample for one retry. A second mismatch or more than
min(96, samples, features/2) groups sends the input to the usual solver.
The reduced covariance uses four observations per block and a scalar
tail. Scaling changes rounding and may change signs and bases in
degenerate eigenspaces.

The [fixtures](../../../../../classic/pca_wide_bench_test.go) extend the
[wide PCA cases](../m2-wide-pca-20261231/README.md). Weak and null
repeat five original columns. Opposite and fullBasis repeat 23 columns
with alternating signs on the copies. Sensors repeats 32 columns six
times. Padded retains every eighth column and fills the others with
constants. Distinct is unmodified. Late repeats 16 columns but changes
one copy at two unsampled rows. The remaining cases are dense controls.

## Paired Go results

Times are medians of three interleaved 140 ms samples in microseconds.
Ratios divide the median at 3912bed39 by the updated median.
Bytes measure allocation traffic per fit. See logs for
[native one](p-1.txt), [native twelve](p-12.txt),
[portable one](ppurego-1.txt) and [portable twelve](ppurego-12.txt).

For the seven reduced cases at one worker, native speedups ranged
from 5.65× to 42.80×. The sign-reversed case dropped from 2.97 MB
to 58 KB allocated per fit. Native dense controls ranged from
approximately unchanged to 5.3% slower for pixels at twelve workers.
Medians from short runs on a shared machine can vary.

Across the 15 one-worker exports, the maximum relative L2 distance
between updated and baseline variance vectors was below 4e-15 in
both builds. Every mean matched the baseline byte for byte. Go tests
also check constant data, single groups, all four row remainders,
and fallback after two independent mismatches.

| Case | Build | Workers | Before µs | After µs | Speedup | Before bytes | After bytes |
|---|---|---:|---:|---:|---:|---:|---:|
| tiny | native | 1 | 5.09 | 5.15 | 0.99× | 6080 | 6080 |
| short | native | 1 | 35.71 | 35.73 | 1.00× | 36719 | 36719 |
| wide | native | 1 | 184.63 | 184.69 | 1.00× | 118630 | 118630 |
| pixels | native | 1 | 1455.23 | 1460.92 | 1.00× | 2849325 | 2849356 |
| odd | native | 1 | 323.44 | 322.82 | 1.00× | 149216 | 149216 |
| squareGram | native | 1 | 1128.73 | 1140.34 | 0.99× | 1241333 | 1241356 |
| weak | native | 1 | 493.37 | 65.93 | 7.48× | 173841 | 124624 |
| all | native | 1 | 1024.89 | 1028.64 | 1.00× | 407438 | 411056 |
| null | native | 1 | 412.26 | 44.81 | 9.20× | 262059 | 230384 |
| opposite | native | 1 | 3218.23 | 75.20 | 42.80× | 2966419 | 58056 |
| sensors | native | 1 | 1944.86 | 344.17 | 5.65× | 3120570 | 55336 |
| padded | native | 1 | 2202.42 | 243.33 | 9.05× | 3531139 | 92296 |
| fullBasis | native | 1 | 990.69 | 59.97 | 16.52× | 792087 | 157000 |
| distinct | native | 1 | 1009.52 | 1041.35 | 0.97× | 704512 | 704512 |
| late | native | 1 | 689.97 | 102.12 | 6.76× | 949115 | 31456 |
| tiny | native | 12 | 5.06 | 5.16 | 0.98× | 6084 | 6085 |
| short | native | 12 | 35.38 | 35.78 | 0.99× | 36861 | 36852 |
| wide | native | 12 | 164.51 | 165.06 | 1.00× | 119236 | 119225 |
| pixels | native | 12 | 744.60 | 784.41 | 0.95× | 773954 | 767569 |
| odd | native | 12 | 283.94 | 282.87 | 1.00× | 150318 | 149284 |
| squareGram | native | 12 | 1016.62 | 1027.79 | 0.99× | 1473011 | 1468646 |
| weak | native | 12 | 498.64 | 66.61 | 7.49× | 177944 | 124624 |
| all | native | 12 | 839.20 | 844.63 | 0.99× | 568022 | 584317 |
| null | native | 12 | 344.53 | 49.90 | 6.90× | 343826 | 230384 |
| opposite | native | 12 | 3010.56 | 74.72 | 40.29× | 3109645 | 58056 |
| sensors | native | 12 | 1704.63 | 342.75 | 4.97× | 3166157 | 55336 |
| padded | native | 12 | 1942.33 | 239.74 | 8.10× | 4355967 | 92296 |
| fullBasis | native | 12 | 834.12 | 60.62 | 13.76× | 945776 | 157000 |
| distinct | native | 12 | 883.78 | 900.48 | 0.98× | 1491331 | 1439289 |
| late | native | 12 | 724.95 | 101.77 | 7.12× | 1040273 | 31456 |
| tiny | purego | 1 | 6.14 | 6.18 | 0.99× | 11024 | 11024 |
| short | purego | 1 | 42.84 | 42.98 | 1.00× | 104031 | 104031 |
| wide | purego | 1 | 200.66 | 200.37 | 1.00× | 384830 | 384828 |
| pixels | purego | 1 | 1706.16 | 1702.24 | 1.00× | 2847528 | 2847632 |
| odd | purego | 1 | 372.00 | 363.67 | 1.02× | 450830 | 450817 |
| squareGram | purego | 1 | 3027.18 | 3020.70 | 1.00× | 1243016 | 1241082 |
| weak | purego | 1 | 953.28 | 73.56 | 12.96× | 435850 | 124624 |
| all | purego | 1 | 1620.59 | 1621.62 | 1.00× | 669753 | 670495 |
| null | purego | 1 | 635.09 | 49.89 | 12.73× | 401824 | 230384 |
| opposite | purego | 1 | 7409.98 | 88.33 | 83.88× | 2959375 | 58056 |
| sensors | purego | 1 | 3621.35 | 465.60 | 7.78× | 3134049 | 55336 |
| padded | purego | 1 | 4417.66 | 313.30 | 14.10× | 3522940 | 92296 |
| fullBasis | purego | 1 | 2592.97 | 66.64 | 38.91× | 775548 | 157000 |
| distinct | purego | 1 | 2225.70 | 2245.66 | 0.99× | 1219282 | 1226406 |
| late | purego | 1 | 1231.09 | 121.19 | 10.16× | 944715 | 31456 |
| tiny | purego | 12 | 6.05 | 6.07 | 1.00× | 11040 | 11040 |
| short | purego | 12 | 47.29 | 47.90 | 0.99× | 106105 | 106326 |
| wide | purego | 12 | 223.00 | 222.24 | 1.00× | 499784 | 497516 |
| pixels | purego | 12 | 1201.08 | 1196.62 | 1.00× | 3396465 | 3418995 |
| odd | purego | 12 | 367.17 | 364.77 | 1.01× | 585497 | 587049 |
| squareGram | purego | 12 | 1459.81 | 1449.93 | 1.01× | 1502910 | 1506562 |
| weak | purego | 12 | 969.29 | 73.88 | 13.12× | 525028 | 124624 |
| all | purego | 12 | 1183.75 | 1181.29 | 1.00× | 737045 | 740070 |
| null | purego | 12 | 418.15 | 53.56 | 7.81× | 441739 | 230384 |
| opposite | purego | 12 | 4643.28 | 86.35 | 53.77× | 3138763 | 58056 |
| sensors | purego | 12 | 2591.75 | 460.75 | 5.63× | 3711582 | 55336 |
| padded | purego | 12 | 3296.37 | 307.64 | 10.71× | 4049176 | 92296 |
| fullBasis | purego | 12 | 1254.47 | 67.28 | 18.64× | 815727 | 157000 |
| distinct | purego | 12 | 1292.47 | 1313.62 | 0.98× | 1460939 | 1493265 |
| late | purego | 12 | 955.52 | 119.13 | 8.02× | 1061595 | 31456 |

## External comparison

The [one-worker](p-1.csv) and [twelve-worker](p-12.csv) runs use
identical exported inputs. The driver checks means and variances
against full SVD, absolute component cosines for significant directions,
orthogonality and covariance residuals. It records errors separately
for automatic solver selection, which can use approximate randomized
SVD. FullBasis and null request more components than scikit-learn
supports, so the CSV omits external timings for those rows.

The table divides the faster scikit-learn median by GoAI time at the
same worker limit. The reduced covariance runs serially. Worker limits
do not imply equal utilization.

| Case | Workers | GoAI µs | Full µs | Auto µs | Auto solver | Ratio |
|---|---:|---:|---:|---:|---|---:|
| distinct | 1 | 1028.54 | 4544.38 | 1259.33 | randomized | 1.22× |
| late | 1 | 102.29 | 2444.12 | 2443.29 | full | 23.89× |
| opposite | 1 | 75.68 | 2497.96 | 2478.58 | full | 32.75× |
| padded | 1 | 242.71 | 7267.79 | 2653.25 | randomized | 10.93× |
| sensors | 1 | 344.40 | 10067.29 | 2702.21 | randomized | 7.85× |
| weak | 1 | 66.76 | 1333.42 | 1253.79 | randomized | 18.78× |
| distinct | 12 | 889.94 | 4738.75 | 1261.54 | randomized | 1.42× |
| late | 12 | 101.30 | 2442.00 | 2448.75 | full | 24.11× |
| opposite | 12 | 74.29 | 2502.71 | 2486.17 | full | 33.47× |
| padded | 12 | 239.71 | 7347.00 | 2659.08 | randomized | 11.09× |
| sensors | 12 | 342.63 | 10647.00 | 2703.67 | randomized | 7.89× |
| weak | 12 | 66.85 | 1333.58 | 1258.83 | randomized | 18.83× |

## Reproduction

Run at this revision from the repository root with the Python
dependencies above and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 3912bed39
cp classic/pca_wide_bench_test.go "$tmp/base/classic/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./classic -o "$tmp/old$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  (cd classic && "$tmp/new$tag.test" -test.run PCA)
  for p in 1 12; do
    for v in old new new old old new; do
      echo "$v"
      GOMAXPROCS=$p "$tmp/$v$tag.test" -test.run '^$' -test.bench '^BenchmarkPCAWide$' -test.benchmem -test.benchtime 140ms
    done
  done
done
for p in 1 12; do
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/pca_wide_compare.py "$tmp/new.test" --rounds 3 --workers "$p"
done
git -C "$tmp/base" restore classic/pca_wide_bench_test.go
git worktree remove "$tmp/base"
```
