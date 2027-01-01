# Gaussian naive Bayes batch scoring on Apple M2 Pro

Go 1.27.5 darwin/arm64, NumPy 2.5.1 and scikit-learn 1.9.0.
The [eleven fixtures](../m2-gnb-buffers-20261231/README.md) cover one
to 4096 queries, two to 64 classes and four to 784 features. Each
uses seeded Gaussian inputs with a class-dependent scale and mean
shift and a disjoint query set.

ARM64 workers reuse a packing buffer for every chunk they claim.
The narrow pool holds 16 KiB per buffer and the wide pool holds
128 KiB. Every tile overwrites all active lanes, including odd tails.
Pool misses can allocate, especially after garbage collection.
Portable builds share each feature's parameters across eight query
rows and retain the original four-row and scalar tails. Each row
accumulates in feature order, visiting classes in ascending label order.

## Paired reusable output timings

Each [benchmark](../../../../../classic/nb_into_test.go) allocates its
output before timing. Times are medians of three interleaved samples
with a 120 ms target. Ratios divide the median at 529990e0b by the new
median for that build. Allocation columns are native bytes per call.
Raw runs cover [native one](paired-1.txt), [native twelve](paired-12.txt),
[portable one](pairedpurego-1.txt) and [portable twelve](pairedpurego-12.txt).

| Case | Workers | Before µs | After µs | Ratio | Portable before µs | Portable after µs | Portable ratio | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| single/labels | 1 | 0.011 | 0.011 | 1.00× | 0.011 | 0.011 | 1.00× | 0 | 0 |
| single/joint | 1 | 0.014 | 0.014 | 1.00× | 0.014 | 0.014 | 1.00× | 0 | 0 |
| single/proba | 1 | 0.034 | 0.034 | 1.00× | 0.034 | 0.034 | 1.00× | 0 | 0 |
| short/labels | 1 | 1.356 | 1.045 | 1.30× | 2.130 | 2.073 | 1.03× | 0 | 0 |
| short/joint | 1 | 1.232 | 0.928 | 1.33× | 1.894 | 1.523 | 1.24× | 0 | 0 |
| short/proba | 1 | 3.825 | 3.520 | 1.09× | 4.466 | 4.088 | 1.09× | 0 | 0 |
| binary/labels | 1 | 32.686 | 29.365 | 1.11× | 57.744 | 52.335 | 1.10× | 0 | 0 |
| binary/joint | 1 | 30.615 | 27.713 | 1.10× | 45.743 | 41.958 | 1.09× | 0 | 0 |
| binary/proba | 1 | 61.142 | 57.934 | 1.06× | 75.586 | 72.305 | 1.05× | 0 | 0 |
| three/labels | 1 | 70.288 | 65.649 | 1.07× | 165.927 | 147.649 | 1.12× | 0 | 0 |
| three/joint | 1 | 66.275 | 62.213 | 1.07× | 114.020 | 102.307 | 1.11× | 0 | 0 |
| three/proba | 1 | 153.257 | 148.850 | 1.03× | 200.620 | 189.253 | 1.06× | 0 | 0 |
| odd/labels | 1 | 22.064 | 21.436 | 1.03× | 47.410 | 43.494 | 1.09× | 0 | 0 |
| odd/joint | 1 | 21.558 | 20.571 | 1.05× | 38.003 | 34.955 | 1.09× | 0 | 0 |
| odd/proba | 1 | 37.074 | 36.713 | 1.01× | 53.436 | 50.986 | 1.05× | 0 | 0 |
| tail/labels | 1 | 62.245 | 61.637 | 1.01× | 164.502 | 147.457 | 1.12× | 0 | 0 |
| tail/joint | 1 | 60.251 | 59.790 | 1.01× | 128.588 | 111.645 | 1.15× | 0 | 0 |
| tail/proba | 1 | 121.914 | 121.090 | 1.01× | 190.164 | 173.138 | 1.10× | 0 | 0 |
| medium/labels | 1 | 183.431 | 178.757 | 1.03× | 397.816 | 371.048 | 1.07× | 0 | 0 |
| medium/joint | 1 | 180.436 | 176.272 | 1.02× | 334.558 | 319.337 | 1.05× | 0 | 0 |
| medium/proba | 1 | 254.929 | 250.667 | 1.02× | 410.174 | 393.288 | 1.04× | 0 | 0 |
| large/labels | 1 | 770.765 | 767.851 | 1.00× | 1823.332 | 1763.511 | 1.03× | 0 | 88 |
| large/joint | 1 | 765.798 | 762.598 | 1.00× | 1731.219 | 1694.120 | 1.02× | 0 | 0 |
| large/proba | 1 | 1003.152 | 1001.332 | 1.00× | 1970.148 | 1933.484 | 1.02× | 0 | 0 |
| many/labels | 1 | 213.978 | 213.067 | 1.00× | 627.887 | 547.056 | 1.15× | 0 | 0 |
| many/joint | 1 | 206.316 | 205.660 | 1.00× | 515.659 | 444.901 | 1.16× | 0 | 0 |
| many/proba | 1 | 456.182 | 456.250 | 1.00× | 766.047 | 697.939 | 1.10× | 0 | 0 |
| wide/labels | 1 | 536.898 | 509.497 | 1.05× | 957.198 | 912.304 | 1.05× | 0 | 58 |
| wide/joint | 1 | 511.276 | 511.632 | 1.00× | 874.200 | 851.553 | 1.03× | 0 | 0 |
| wide/proba | 1 | 605.345 | 606.371 | 1.00× | 967.901 | 947.027 | 1.02× | 0 | 0 |
| pixels/labels | 1 | 1762.756 | 1763.253 | 1.00× | 3202.158 | 3192.724 | 1.00× | 1660 | 1682 |
| pixels/joint | 1 | 1762.770 | 1762.158 | 1.00× | 3165.009 | 3163.089 | 1.00× | 1 | 1 |
| pixels/proba | 1 | 1804.307 | 1803.738 | 1.00× | 3207.626 | 3201.100 | 1.00× | 1 | 1 |
| single/labels | 12 | 0.011 | 0.011 | 1.00× | 0.011 | 0.011 | 1.00× | 0 | 0 |
| single/joint | 12 | 0.014 | 0.014 | 1.00× | 0.014 | 0.014 | 1.00× | 0 | 0 |
| single/proba | 12 | 0.034 | 0.034 | 1.00× | 0.034 | 0.034 | 1.01× | 0 | 0 |
| short/labels | 12 | 1.354 | 1.044 | 1.30× | 2.206 | 2.101 | 1.05× | 0 | 0 |
| short/joint | 12 | 1.234 | 0.929 | 1.33× | 1.893 | 1.525 | 1.24× | 0 | 0 |
| short/proba | 12 | 3.798 | 3.504 | 1.08× | 4.475 | 4.236 | 1.06× | 0 | 0 |
| binary/labels | 12 | 24.179 | 19.383 | 1.25× | 31.093 | 28.829 | 1.08× | 184 | 180 |
| binary/joint | 12 | 23.924 | 23.884 | 1.00× | 26.129 | 23.796 | 1.10× | 128 | 128 |
| binary/proba | 12 | 37.348 | 37.251 | 1.00× | 39.293 | 37.413 | 1.05× | 128 | 129 |
| three/labels | 12 | 35.550 | 31.517 | 1.13× | 49.443 | 45.676 | 1.08× | 185 | 197 |
| three/joint | 12 | 34.763 | 30.268 | 1.15× | 39.994 | 37.403 | 1.07× | 184 | 168 |
| three/proba | 12 | 54.669 | 50.228 | 1.09× | 60.001 | 57.934 | 1.04× | 184 | 182 |
| odd/labels | 12 | 20.784 | 15.800 | 1.32× | 26.136 | 24.498 | 1.07× | 184 | 168 |
| odd/joint | 12 | 20.999 | 15.140 | 1.39× | 22.015 | 20.924 | 1.05× | 184 | 168 |
| odd/proba | 12 | 27.765 | 21.518 | 1.29× | 29.225 | 27.802 | 1.05× | 184 | 168 |
| tail/labels | 12 | 38.022 | 31.909 | 1.19× | 49.301 | 46.342 | 1.06× | 185 | 175 |
| tail/joint | 12 | 37.411 | 31.454 | 1.19× | 44.376 | 42.107 | 1.05× | 184 | 168 |
| tail/proba | 12 | 48.372 | 43.724 | 1.11× | 55.914 | 52.657 | 1.06× | 184 | 179 |
| medium/labels | 12 | 62.752 | 55.935 | 1.12× | 89.983 | 88.053 | 1.02× | 187 | 242 |
| medium/joint | 12 | 63.235 | 55.594 | 1.14× | 84.160 | 82.671 | 1.02× | 184 | 175 |
| medium/proba | 12 | 78.001 | 69.350 | 1.12× | 94.449 | 93.133 | 1.01× | 184 | 168 |
| large/labels | 12 | 147.975 | 142.989 | 1.03× | 277.763 | 269.140 | 1.03× | 184 | 381 |
| large/joint | 12 | 151.450 | 142.457 | 1.06× | 269.576 | 267.826 | 1.01× | 184 | 170 |
| large/proba | 12 | 189.553 | 185.564 | 1.02× | 296.629 | 288.548 | 1.03× | 184 | 170 |
| many/labels | 12 | 70.794 | 62.745 | 1.13× | 125.883 | 117.411 | 1.07× | 184 | 168 |
| many/joint | 12 | 71.463 | 59.671 | 1.20× | 104.998 | 96.047 | 1.09× | 184 | 168 |
| many/proba | 12 | 107.803 | 100.352 | 1.07× | 148.518 | 134.881 | 1.10× | 184 | 169 |
| wide/labels | 12 | 122.082 | 107.400 | 1.14× | 179.708 | 174.894 | 1.03× | 184 | 316 |
| wide/joint | 12 | 106.447 | 105.813 | 1.01× | 169.696 | 163.059 | 1.04× | 184 | 168 |
| wide/proba | 12 | 121.107 | 119.516 | 1.01× | 185.363 | 181.920 | 1.02× | 184 | 168 |
| pixels/labels | 12 | 284.729 | 261.678 | 1.09× | 435.065 | 429.211 | 1.01× | 3302 | 3042 |
| pixels/joint | 12 | 289.451 | 261.736 | 1.11× | 429.608 | 419.121 | 1.03× | 187 | 171 |
| pixels/proba | 12 | 291.319 | 266.675 | 1.09× | 436.015 | 425.206 | 1.03× | 187 | 171 |

## External controls

The [comparison](../../../gaussian_nb_compare.py) uses the same queries
with reusable GoAI and NumPy destinations. NumPy precomputes the
quadratic coefficients. Scikit-learn uses its allocating APIs. Times
are medians over five 100 ms Go samples and five Python calls after
warm-up. GOMAXPROCS, VECLIB_MAXIMUM_THREADS and threadpoolctl limit
concurrency. See the [serial](reuse-1.csv) and [parallel](reuse-12.csv)
measurements for absolute errors.

| Case | Workers | GoAI µs | sklearn µs | NumPy µs | sklearn / GoAI | NumPy / GoAI |
|---|---:|---:|---:|---:|---:|---:|
| single/labels | 1 | 0.011 | 45.750 | 3.917 | 4099.46× | 350.99× |
| single/joint | 1 | 0.014 | 40.917 | 2.250 | 2958.57× | 162.69× |
| single/proba | 1 | 0.034 | 69.375 | 6.542 | 2033.26× | 191.74× |
| short/labels | 1 | 1.044 | 60.292 | 8.375 | 57.75× | 8.02× |
| short/joint | 1 | 0.927 | 54.625 | 5.292 | 58.92× | 5.71× |
| short/proba | 1 | 3.495 | 86.917 | 13.375 | 24.87× | 3.83× |
| binary/labels | 1 | 29.505 | 204.375 | 75.875 | 6.93× | 2.57× |
| binary/joint | 1 | 27.706 | 180.416 | 57.083 | 6.51× | 2.06× |
| binary/proba | 1 | 57.937 | 278.833 | 114.875 | 4.81× | 1.98× |
| three/labels | 1 | 65.556 | 448.167 | 167.708 | 6.84× | 2.56× |
| three/joint | 1 | 62.058 | 386.833 | 116.125 | 6.23× | 1.87× |
| three/proba | 1 | 149.061 | 590.333 | 248.334 | 3.96× | 1.67× |
| odd/labels | 1 | 21.375 | 189.167 | 36.416 | 8.85× | 1.70× |
| odd/joint | 1 | 20.440 | 177.250 | 23.916 | 8.67× | 1.17× |
| odd/proba | 1 | 36.061 | 234.167 | 53.291 | 6.49× | 1.48× |
| many/labels | 1 | 213.164 | 1883.958 | 113.625 | 8.84× | 0.53× |
| many/joint | 1 | 205.671 | 1807.000 | 73.500 | 8.79× | 0.36× |
| many/proba | 1 | 456.458 | 2348.208 | 339.042 | 5.14× | 0.74× |
| tail/labels | 1 | 61.542 | 560.584 | 62.500 | 9.11× | 1.02× |
| tail/joint | 1 | 59.710 | 535.583 | 44.541 | 8.97× | 0.75× |
| tail/proba | 1 | 121.177 | 698.958 | 125.333 | 5.77× | 1.03× |
| medium/labels | 1 | 178.703 | 1158.583 | 119.250 | 6.48× | 0.67× |
| medium/joint | 1 | 176.131 | 1135.042 | 100.959 | 6.44× | 0.57× |
| medium/proba | 1 | 250.519 | 1319.833 | 207.667 | 5.27× | 0.83× |
| large/labels | 1 | 766.314 | 5406.416 | 163.041 | 7.06× | 0.21× |
| large/joint | 1 | 763.138 | 5306.000 | 125.041 | 6.95× | 0.16× |
| large/proba | 1 | 1000.896 | 5819.917 | 367.958 | 5.81× | 0.37× |
| wide/labels | 1 | 509.737 | 2333.042 | 429.500 | 4.58× | 0.84× |
| wide/joint | 1 | 511.226 | 2265.333 | 363.166 | 4.43× | 0.71× |
| wide/proba | 1 | 605.876 | 2508.458 | 508.416 | 4.14× | 0.84× |
| pixels/labels | 1 | 1764.340 | 7956.291 | 555.666 | 4.51× | 0.31× |
| pixels/joint | 1 | 1761.629 | 7921.917 | 524.417 | 4.50× | 0.30× |
| pixels/proba | 1 | 1804.229 | 8045.667 | 591.250 | 4.46× | 0.33× |
| single/labels | 12 | 0.011 | 45.708 | 3.959 | 4088.37× | 354.11× |
| single/joint | 12 | 0.014 | 41.167 | 2.167 | 2978.80× | 156.80× |
| single/proba | 12 | 0.034 | 68.125 | 6.667 | 1999.56× | 195.69× |
| short/labels | 12 | 1.044 | 63.083 | 8.583 | 60.42× | 8.22× |
| short/joint | 12 | 0.928 | 55.666 | 5.541 | 59.97× | 5.97× |
| short/proba | 12 | 3.503 | 88.166 | 13.583 | 25.17× | 3.88× |
| binary/labels | 12 | 19.321 | 205.625 | 76.542 | 10.64× | 3.96× |
| binary/joint | 12 | 23.865 | 182.167 | 57.625 | 7.63× | 2.41× |
| binary/proba | 12 | 36.968 | 279.916 | 114.875 | 7.57× | 3.11× |
| three/labels | 12 | 30.937 | 449.833 | 168.667 | 14.54× | 5.45× |
| three/joint | 12 | 30.247 | 389.958 | 117.125 | 12.89× | 3.87× |
| three/proba | 12 | 50.240 | 590.625 | 251.833 | 11.76× | 5.01× |
| odd/labels | 12 | 15.405 | 190.875 | 35.875 | 12.39× | 2.33× |
| odd/joint | 12 | 14.858 | 177.167 | 24.125 | 11.92× | 1.62× |
| odd/proba | 12 | 21.455 | 234.750 | 53.208 | 10.94× | 2.48× |
| many/labels | 12 | 62.843 | 1882.583 | 113.584 | 29.96× | 1.81× |
| many/joint | 12 | 59.559 | 1797.167 | 73.291 | 30.17× | 1.23× |
| many/proba | 12 | 100.573 | 2351.833 | 338.792 | 23.38× | 3.37× |
| tail/labels | 12 | 32.152 | 559.292 | 62.750 | 17.40× | 1.95× |
| tail/joint | 12 | 31.226 | 534.458 | 44.625 | 17.12× | 1.43× |
| tail/proba | 12 | 43.459 | 694.250 | 125.292 | 15.97× | 2.88× |
| medium/labels | 12 | 53.950 | 1158.625 | 118.125 | 21.48× | 2.19× |
| medium/joint | 12 | 53.993 | 1131.167 | 99.834 | 20.95× | 1.85× |
| medium/proba | 12 | 68.767 | 1324.917 | 208.167 | 19.27× | 3.03× |
| large/labels | 12 | 141.891 | 5407.584 | 162.834 | 38.11× | 1.15× |
| large/joint | 12 | 141.938 | 5311.375 | 124.541 | 37.42× | 0.88× |
| large/proba | 12 | 186.119 | 5811.625 | 367.833 | 31.23× | 1.98× |
| wide/labels | 12 | 109.535 | 2328.916 | 421.083 | 21.26× | 3.84× |
| wide/joint | 12 | 105.343 | 2261.208 | 350.917 | 21.47× | 3.33× |
| wide/proba | 12 | 120.531 | 2506.583 | 506.750 | 20.80× | 4.20× |
| pixels/labels | 12 | 262.462 | 7976.250 | 543.042 | 30.39× | 2.07× |
| pixels/joint | 12 | 262.488 | 7943.167 | 520.333 | 30.26× | 1.98× |
| pixels/proba | 12 | 268.762 | 8074.916 | 586.667 | 30.04× | 2.18× |

## Results and limitations

Across the 33 operations, the median paired speedup was 1.11× for
native scoring at twelve workers, 1.01× for native serial scoring and
1.05× for portable scoring at both worker limits. On the 32-class
case the native parallel joint scorer used 168 bytes per call, down
from 184. At one worker, both native builds reported zero bytes for
that operation. Timing and allocation averages can vary with system
load, worker availability and pool occupancy.

GoAI led scikit-learn in all 33 comparisons at each worker limit.
Against cached NumPy the counts were 17 of 33 at one worker and
32 of 33 at twelve. The 64-class joint scorer at twelve workers
took 141.94 µs versus 124.54 µs in cached NumPy.

All eleven standard exports matched the baseline byte for byte with
one and twelve workers under both builds. Reusable results were checked
against scalar scoring, including concurrent calls sharing a fitted
model. Maximum absolute error in the external comparisons was below
3.64e-12. The race build uses the portable path, so the ARM64 pooling
path was exercised by native concurrent tests separately.

## Reproduction

Run at repository root with scikit-learn, NumPy and threadpoolctl installed.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 529990e0b
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o "$tmp/after$tag.test"
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_NB_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportNBWorkload$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkNBInto$' -test.benchmem -test.benchtime=120ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/gaussian_nb_compare.py $tmp/after.test --workers "$w" --rounds 5 --reuse >$tmp/reuse-$w.csv
done
git worktree remove "$tmp/base"
```
