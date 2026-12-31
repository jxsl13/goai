# Multinomial probability prediction

Apple M2 Pro, darwin/arm64, Go 1.27.5, scikit-learn 1.9.0, SciPy
1.18.0 and NumPy 2.5.1. The [eleven fitted cases](../m2-softmax-sparse-20261231/README.md)
use separate training and query sets. Prediction takes dense float64
rows for all GoAI cases, including those with many zeros. Timings
exclude model fitting and input generation.

The CPU implementation shares coefficient loads across four queries.
For odd class counts it can omit a zero reference column after
inspecting the model. Nonfinite dots trigger a scalar replay when
that column was skipped. Native ARM64 handles two, four or eight
classes per pass. The portable implementation computes two at once.

## Paired prediction and buffer reuse

Times are median microseconds over five 120 ms Go samples. Before and
after refer to PredictProba on native builds. Speedup divides old by
new at matching worker limits and build tags. The purego column uses
portable builds. Into measures PredictProbaInto with a preallocated
flat result. Memory columns show native bytes per call and allocations
per call. Parallel scheduling can still allocate.

Logs include [native one](paired-1.txt), [native 12](paired-12.txt),
[purego one](pairedpurego-1.txt), [purego 12](pairedpurego-12.txt),
[reuse one](into-1.txt) and [reuse 12](into-12.txt).

| Case | Workers | Before | After | Speedup | Pure Go speedup | Into | After B/op | Into B/op | Into allocs/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tiny | 1 | 0.152 | 0.112 | 1.35× | 1.28× | 0.084 | 40 | 0 | 0 |
| binary | 1 | 112.385 | 60.079 | 1.87× | 1.82× | 43.796 | 81920 | 0 | 0 |
| three | 1 | 62.061 | 41.066 | 1.51× | 1.47× | 31.019 | 51840 | 0 | 0 |
| odd | 1 | 29.397 | 20.176 | 1.46× | 1.26× | 15.460 | 32000 | 0 | 0 |
| many | 1 | 85.818 | 55.945 | 1.53× | 1.22× | 46.174 | 92800 | 0 | 0 |
| wide | 1 | 239.175 | 108.621 | 2.20× | 2.18× | 89.334 | 98304 | 0 | 0 |
| large | 1 | 461.034 | 211.304 | 2.18× | 1.78× | 177.793 | 262144 | 0 | 0 |
| sparse2 | 1 | 187.468 | 61.745 | 3.04× | 2.94× | 54.252 | 43648 | 0 | 0 |
| sparse3 | 1 | 160.826 | 64.048 | 2.51× | 2.50× | 55.085 | 51840 | 0 | 0 |
| sparse5 | 1 | 185.255 | 63.261 | 2.93× | 2.20× | 54.788 | 68224 | 0 | 0 |
| mixed | 1 | 122.899 | 54.466 | 2.26× | 2.26× | 45.267 | 51840 | 0 | 0 |
| tiny | 12 | 0.138 | 0.111 | 1.24× | 1.19× | 0.084 | 40 | 0 | 0 |
| binary | 12 | 53.592 | 40.111 | 1.34× | 1.35× | 30.226 | 82084 | 160 | 2 |
| three | 12 | 38.683 | 30.035 | 1.29× | 1.30× | 23.662 | 52000 | 160 | 2 |
| odd | 12 | 23.363 | 18.966 | 1.23× | 1.17× | 13.860 | 32160 | 160 | 2 |
| many | 12 | 46.983 | 39.803 | 1.18× | 1.09× | 29.747 | 92960 | 160 | 2 |
| wide | 12 | 84.319 | 53.909 | 1.56× | 1.54× | 45.713 | 98465 | 160 | 2 |
| large | 12 | 133.018 | 82.208 | 1.62× | 1.40× | 65.490 | 262305 | 160 | 2 |
| sparse2 | 12 | 65.866 | 37.342 | 1.76× | 1.83× | 33.724 | 43808 | 160 | 2 |
| sparse3 | 12 | 62.211 | 36.966 | 1.68× | 1.67× | 33.627 | 52000 | 160 | 2 |
| sparse5 | 12 | 69.053 | 39.111 | 1.77× | 1.47× | 33.780 | 68384 | 160 | 2 |
| mixed | 12 | 55.647 | 36.477 | 1.53× | 1.55× | 29.347 | 52000 | 160 | 2 |

## External comparisons

The [driver](../../../softmax_compare.py) measures five 100 ms Go
samples and five warmed Python calls, with allocation included. NumPy
uses the exported GoAI coefficients. The scikit-learn columns time
predict_proba after fitting each solver, including prebuilt CSR queries
for the four sparse and mixed cases. GOMAXPROCS, VECLIB_MAXIMUM_THREADS
and threadpoolctl limit concurrency. See the [one-worker](comparison-1.csv)
and [12-worker](comparison-12.csv) medians and errors.

On these inputs GoAI led the tested references at both worker limits.
The gap was narrowest for sparse three-class prediction at one worker.
Dispatch overhead matters for the one-query tiny case. The results are
specific to the measured host and workloads.

All exported probabilities, weights and biases matched the baseline
byte for byte at both worker limits within each Go build mode.
The maximum absolute probability difference was below 2.23e-16
against NumPy and 1.27e-6 against scikit-learn.

| Case | Workers | GoAI µs | NumPy µs | L-BFGS µs | Newton µs | CSR L-BFGS µs | CSR Newton µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| tiny | 1 | 0.109 | 4.041 | 40.541 | 38.458 |  |  |
| binary | 1 | 55.637 | 93.167 | 65.334 | 64.167 |  |  |
| three | 1 | 38.439 | 58.417 | 100.041 | 98.292 |  |  |
| odd | 1 | 18.733 | 38.000 | 78.666 | 78.625 |  |  |
| many | 1 | 53.239 | 73.375 | 112.208 | 111.833 |  |  |
| wide | 1 | 100.792 | 115.084 | 174.875 | 175.542 |  |  |
| large | 1 | 196.653 | 245.291 | 299.791 | 296.750 |  |  |
| sparse2 | 1 | 57.103 | 65.500 | 83.084 | 83.666 | 64.625 | 66.750 |
| sparse3 | 1 | 59.557 | 66.208 | 121.541 | 121.083 | 97.208 | 94.709 |
| sparse5 | 1 | 59.498 | 75.792 | 123.666 | 125.875 | 109.250 | 107.500 |
| mixed | 1 | 51.792 | 66.959 | 116.209 | 114.375 | 107.292 | 108.084 |
| tiny | 12 | 0.103 | 4.083 | 39.625 | 37.667 |  |  |
| binary | 12 | 38.147 | 92.750 | 98.000 | 78.875 |  |  |
| three | 12 | 29.333 | 58.500 | 100.958 | 99.666 |  |  |
| odd | 12 | 17.731 | 37.041 | 77.833 | 78.625 |  |  |
| many | 12 | 37.440 | 74.125 | 111.875 | 114.375 |  |  |
| wide | 12 | 54.604 | 114.584 | 173.500 | 173.958 |  |  |
| large | 12 | 86.660 | 239.208 | 299.000 | 297.541 |  |  |
| sparse2 | 12 | 36.707 | 65.250 | 81.959 | 83.500 | 61.375 | 62.167 |
| sparse3 | 12 | 38.255 | 66.709 | 119.833 | 120.875 | 96.750 | 96.333 |
| sparse5 | 12 | 38.927 | 75.042 | 123.916 | 125.000 | 107.542 | 106.292 |
| mixed | 12 | 35.304 | 66.709 | 115.250 | 115.166 | 106.375 | 106.167 |

## Class count controls

These [one-worker](width-1.txt) and [12-worker](width-12.txt) runs
use 513 queries of 37 features with random weights for every class.
The last two widths use the backend fallback, which copies contiguous
float64 output directly. Times are median microseconds.

| Case | Workers | Before | After | Speedup |
|---|---:|---:|---:|---:|
| classes3 | 1 | 39.747 | 26.613 | 1.49× |
| classes6 | 1 | 58.920 | 31.181 | 1.89× |
| classes13 | 1 | 97.823 | 52.948 | 1.85× |
| classes17 | 1 | 124.185 | 63.431 | 1.96× |
| classes32 | 1 | 204.801 | 101.285 | 2.02× |
| classes63 | 1 | 397.903 | 205.793 | 1.93× |
| classes64 | 1 | 394.320 | 195.623 | 2.02× |
| classes65 | 1 | 382.596 | 283.118 | 1.35× |
| classes128 | 1 | 625.099 | 439.934 | 1.42× |
| classes3 | 12 | 27.685 | 22.032 | 1.26× |
| classes6 | 12 | 37.204 | 24.642 | 1.51× |
| classes13 | 12 | 51.521 | 34.891 | 1.48× |
| classes17 | 12 | 55.808 | 37.498 | 1.49× |
| classes32 | 12 | 79.934 | 50.111 | 1.60× |
| classes63 | 12 | 121.048 | 86.316 | 1.40× |
| classes64 | 12 | 132.053 | 88.459 | 1.49× |
| classes65 | 12 | 359.355 | 250.890 | 1.43× |
| classes128 | 12 | 589.449 | 355.978 | 1.66× |

## Reproduction

Run at the repository root with scikit-learn, SciPy, NumPy and
threadpoolctl installed. The width benchmark also runs on the baseline.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" db2916721
mkdir "$tmp/before" "$tmp/after"
cp classic/softmax_width_test.go "$tmp/base/classic/"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o $tmp/after$tag.test
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_SOFTMAX_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportSoftmaxWorkload$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkSoftmaxWorkload$/.*/proba' -test.benchmem -test.benchtime=120ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 GOMAXPROCS=$w $tmp/after.test -test.run '^$' -test.bench '^BenchmarkSoftmaxInto$' -test.benchmem -test.benchtime=120ms -test.count=5 >$tmp/into-$w.txt
 VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/softmax_compare.py $tmp/after.test --workers "$w" --rounds 5 >$tmp/comparison-$w.csv
 grep 'large,proba' $tmp/comparison-$w.csv
done
for w in 1 12;do
 for phase in before after after before before after after before before after;do
  echo "$phase"
  GOMAXPROCS=$w $tmp/$phase.test -test.run '^$' -test.bench '^BenchmarkSoftmaxWidth$' -test.benchmem -test.benchtime=120ms
 done >$tmp/width-$w.txt
done
rm "$tmp/base/classic/softmax_width_test.go"
git worktree remove "$tmp/base"
```
