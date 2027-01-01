# Gaussian naive Bayes leave-one-out validation

Apple M2 Pro, darwin/arm64, Go 1.27.5, NumPy 2.5.1 and scikit-learn
1.9.0. Each [fixture](../../../../../classic/nb_loo_workload_test.go)
uses seeded Gaussian features with class-dependent scales and a mean
shift. Binary thresholds the features at zero. Labels are spaced seven
apart and start at −13. Each call predicts every row using all the
other rows, including the cost of computing the shared statistics.

| Case | Rows | Features | Classes |
|---|---:|---:|---:|
| tiny | 32 | 3 | 2 |
| small | 256 | 8 | 2 |
| medium | 1024 | 20 | 2 |
| tall | 4096 | 20 | 2 |
| wide | 1024 | 100 | 2 |
| odd | 2051 | 33 | 5 |
| many | 2048 | 16 | 32 |
| large | 1024 | 64 | 64 |
| pixels | 1024 | 784 | 10 |
| binary | 2048 | 128 | 4 |

## Method

The held-out row changes the mean and variance of its own class.
For other classes, only the global smoothing term changes. GoAI
caches inverse variances and log normalizers for eligible classes.
The maximum relative smoothing change bounds both the change to
the log determinant and the change to the distance. The scorer adds
a rounding allowance and accepts a winner only when the score intervals
are disjoint from that winner. Ambiguous cases use the full fold
formula with the original tie order.

The largest global variance is checked first when the data scale
allows a bound on the other features. If the bound cannot settle
the result, validation scans all features. Rows whose removal causes
cancellation still trigger a fresh sum over the remaining samples.

## Paired timings

The native timings and allocated bytes per call are medians over five
interleaved samples with a 140 ms target. Ratios divide the median at
e9a684db4 by the new median at matching build tags and worker limits.
See [native one](paired-1.txt), [native twelve](paired-12.txt),
[pure Go one](pairedpurego-1.txt) and [pure Go twelve](pairedpurego-12.txt).
The reciprocal table can reuse the existing 16 or 128 KiB buffers.
Allocations vary with pool occupancy and garbage collection. The
reciprocal data alone is limited to 8 MiB per call.

| Case | Workers | Before ms | After ms | Speedup | Pure Go speedup | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| tiny | 1 | 0.0034 | 0.0030 | 1.11× | 1.12× | 1328 | 1512 |
| small | 1 | 0.0432 | 0.0249 | 1.74× | 1.62× | 5424 | 5608 |
| medium | 1 | 0.3392 | 0.1344 | 2.52× | 2.16× | 19152 | 18760 |
| tall | 1 | 1.3072 | 0.5183 | 2.52× | 2.15× | 71376 | 67912 |
| wide | 1 | 1.4007 | 0.4364 | 3.21× | 2.45× | 24304 | 23636 |
| odd | 1 | 1.4358 | 0.5801 | 2.48× | 2.11× | 43896 | 42187 |
| many | 1 | 3.5238 | 1.3344 | 2.64× | 2.38× | 47688 | 48370 |
| large | 1 | 9.6022 | 1.9408 | 4.95× | 2.91× | 112248 | 117678 |
| pixels | 1 | 22.9824 | 4.9270 | 4.66× | 2.88× | 172649 | 176517 |
| binary | 1 | 4.6094 | 1.6430 | 2.81× | 2.11× | 47352 | 45928 |
| tiny | 12 | 0.0033 | 0.0030 | 1.13× | 1.12× | 1328 | 1512 |
| small | 12 | 0.0431 | 0.0246 | 1.75× | 1.62× | 5424 | 5608 |
| medium | 12 | 0.1110 | 0.0625 | 1.77× | 1.26× | 20936 | 20542 |
| tall | 12 | 0.3701 | 0.1893 | 1.96× | 1.33× | 73180 | 69697 |
| wide | 12 | 0.3919 | 0.1690 | 2.32× | 1.38× | 34177 | 33614 |
| odd | 12 | 0.3854 | 0.2003 | 1.92× | 1.50× | 47610 | 46064 |
| many | 12 | 0.6342 | 0.2956 | 2.15× | 1.80× | 51930 | 52771 |
| large | 12 | 1.5508 | 0.4723 | 3.28× | 2.03× | 123532 | 132699 |
| pixels | 12 | 4.2763 | 0.9571 | 4.47× | 2.67× | 245354 | 272492 |
| binary | 12 | 1.0367 | 0.4595 | 2.26× | 1.32× | 58634 | 57325 |

## External controls

The [driver](../../../nb_loo_compare.py) measures five 100 ms Go
samples and five Python calls after warm-up for a vectorized NumPy
implementation that removes each observation from shared statistics.
It also runs three timed calls after warm-up on six shapes for
scikit-learn cross_val_predict with GaussianNB and LeaveOneOut.
The latter fits a separate model per observation. This accounts for
much of the difference from the two implementations that share work.
The NumPy routine assumes at least two rows per class and is a control
for these fixtures.

GOMAXPROCS sets Go concurrency. The scikit-learn refits use n_jobs
equal to the worker limit. VECLIB_MAXIMUM_THREADS, OMP_NUM_THREADS
and threadpoolctl limit native thread pools. These limits do not
guarantee parallel execution of individual NumPy operations. Times
are medians. The [serial](compare-1.csv) and [parallel](compare-12.csv)
files include agreement and accuracy.

| Case | Workers | GoAI ms | NumPy ms | sklearn refits ms | NumPy / GoAI | Refits / GoAI |
|---|---:|---:|---:|---:|---:|---:|
| binary | 1 | 1.6435 | 6.5133 |  | 3.96× |  |
| large | 1 | 1.9462 | 22.6487 |  | 11.64× |  |
| many | 1 | 1.3352 | 7.6142 |  | 5.70× |  |
| medium | 1 | 0.1350 | 0.5148 | 544.57 | 3.81× | 4035× |
| odd | 1 | 0.5835 | 2.5558 | 1766.35 | 4.38× | 3027× |
| pixels | 1 | 4.9082 | 43.5867 |  | 8.88× |  |
| small | 1 | 0.0249 | 0.1265 | 109.32 | 5.09× | 4398× |
| tall | 1 | 0.5205 | 1.7805 | 3556.54 | 3.42× | 6833× |
| tiny | 1 | 0.0030 | 0.0645 | 13.01 | 21.39× | 4313× |
| wide | 1 | 0.4370 | 1.6022 | 740.20 | 3.67× | 1694× |
| binary | 12 | 0.4575 | 6.5296 |  | 14.27× |  |
| large | 12 | 0.4616 | 22.5155 |  | 48.77× |  |
| many | 12 | 0.2922 | 7.5436 |  | 25.82× |  |
| medium | 12 | 0.0615 | 0.5092 | 147.72 | 8.28× | 2403× |
| odd | 12 | 0.1870 | 2.5848 | 326.27 | 13.82× | 1745× |
| pixels | 12 | 0.9206 | 45.0950 |  | 48.98× |  |
| small | 12 | 0.0246 | 0.1301 | 49.36 | 5.29× | 2007× |
| tall | 12 | 0.1741 | 1.8332 | 623.41 | 10.53× | 3581× |
| tiny | 12 | 0.0029 | 0.0656 | 12.03 | 22.34× | 4095× |
| wide | 12 | 0.1524 | 1.6227 | 215.41 | 10.65× | 1414× |

## Results and limitations

All ten exports were identical to the previous build at both worker
limits in native and pure Go. Predictions matched the vectorized NumPy
control for every case and the full scikit-learn refits on the six cases
measured. Separate tests check the score intervals, tied classes,
singletons, outliers, smoothing extremes, and concurrent calls on
the same fitted model.

At twelve workers, GoAI took 0.152 ms on the wide case versus 1.623 ms
in NumPy and 215.41 ms for scikit-learn refits. Across all ten cases,
the NumPy comparison ranged from 3.42× to 48.98×. The refit comparison
ranged from 1414× to 6833×. These are synthetic data and repeated
measurements on a single host. Close scores can trigger more full
evaluations. Caching also has a cost. On pixels at twelve workers
allocated bytes per call rose from 245354 to 272492.

## Reproduction

Run at repository root with scikit-learn, NumPy and threadpoolctl installed.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" e9a684db4
cp classic/nb_loo_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o "$tmp/after$tag.test"
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_NB_LOO_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportNBLeaveOneOut$'
  done
  diff -qr "$tmp/before" "$tmp/after"
  for phase in before after after before before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkNBLeaveOneOut$' -test.benchmem -test.benchtime=140ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w OMP_NUM_THREADS=$w python3 internal/benchcompare/nb_loo_compare.py "$tmp/after.test" --workers "$w" >$tmp/compare-$w.csv
done
rm "$tmp/base/classic/nb_loo_workload_test.go"
git worktree remove "$tmp/base"
```
