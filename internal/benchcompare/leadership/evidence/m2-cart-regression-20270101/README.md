# Regression trees and forests with binary features

Apple M2 Pro, darwin/arm64, Go 1.27.5, Python 3.14.7, NumPy 2.5.1,
SciPy 1.18.0 and scikit-learn 1.9.0. The [fixtures](../../../../../classic/tree_bitreg_workload_test.go)
use independent Bernoulli features with probability p, or independent
standard normal features for the continuous control. The target is
3x₀ − 2x₁ + x₂x₃ plus independent Gaussian noise with standard
deviation 0.25. Each case reserves 512 additional rows for evaluation.

| Case | Train rows | Features | p |
|---|---:|---:|---:|
| flags | 4096 | 64 | 1/2 |
| odd | 2051 | 127 | 1/4 |
| sparse | 2048 | 512 | 1/32 |
| dense | 2048 | 256 | 1/2 |
| continuous | 2048 | 64 | |

## Method

The binary builder stores one row permutation and shares packed features
across a forest. It counts ones and accumulates their targets for each
candidate feature. A conservative rounding allowance screens out splits
that cannot improve on the incumbent. Competitive splits use the original
target summation order, including the comparison sort on small sampled
nodes. The all-feature builder restores first-column order for each
node's mean and variance. Negative zero and nonbinary features retain
the original sorting path.

## Paired Go fits

Times are median milliseconds from three interleaved 140 ms samples
per build. Before and after times and allocated bytes per fit refer to
native builds. Ratios divide old by new median at matching build tags
and worker limits. Logs cover [native one](paired-1.txt),
[native 12](paired-12.txt), [purego one](pairedpurego-1.txt)
and [purego 12](pairedpurego-12.txt).

| Case | Workers | Before ms | After ms | Speedup | Pure Go speedup | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| flags/tree | 1 | 17.620 | 5.899 | 2.99× | 2.66× | 3220402 | 657960 |
| flags/forest | 1 | 103.235 | 37.384 | 2.76× | 2.62× | 2148944 | 1643122 |
| odd/tree | 1 | 15.144 | 3.149 | 4.81× | 4.58× | 2960816 | 307244 |
| odd/forest | 1 | 91.910 | 21.118 | 4.35× | 4.33× | 1159328 | 669442 |
| sparse/tree | 1 | 52.305 | 2.843 | 18.40× | 13.92× | 10606768 | 247644 |
| sparse/forest | 1 | 317.916 | 19.206 | 16.55× | 15.45× | 2431416 | 422675 |
| dense/tree | 1 | 34.574 | 9.385 | 3.68× | 3.45× | 5621424 | 449596 |
| dense/forest | 1 | 187.607 | 58.434 | 3.21× | 3.30× | 2125176 | 1006637 |
| continuous/tree | 1 | 7.450 | 7.531 | 0.99× | 1.02× | 1268656 | 1268656 |
| continuous/forest | 1 | 40.845 | 41.786 | 0.98× | 1.00× | 675188 | 675220 |
| flags/tree | 12 | 14.979 | 6.258 | 2.39× | 2.18× | 4318328 | 658205 |
| flags/forest | 12 | 32.032 | 7.317 | 4.38× | 2.54× | 5217182 | 2646831 |
| odd/tree | 12 | 20.733 | 3.212 | 6.45× | 3.36× | 3586354 | 307269 |
| odd/forest | 12 | 15.898 | 5.246 | 3.03× | 5.36× | 2721390 | 915362 |
| sparse/tree | 12 | 16.605 | 2.848 | 5.83× | 4.99× | 11192318 | 247662 |
| sparse/forest | 12 | 53.324 | 4.456 | 11.97× | 14.64× | 3821888 | 469971 |
| dense/tree | 12 | 28.054 | 9.472 | 2.96× | 2.77× | 6190506 | 449616 |
| dense/forest | 12 | 29.748 | 11.326 | 2.63× | 3.01× | 3369076 | 1270244 |
| continuous/tree | 12 | 5.788 | 5.789 | 1.00× | 1.00× | 1685908 | 1685913 |
| continuous/forest | 12 | 8.958 | 8.968 | 1.00× | 0.99× | 1927066 | 1773480 |

## External fit comparisons

The [driver](../../../../../testdata/bench_tree_bitreg.py) compares
depth-12 regressors and eight-tree forests using ⌊d/3⌋ feature
sampling. All configurations include estimator construction and fitting.
GoAI reads dense float64 rows and includes packing time. Scikit-learn
receives either dense float64 data or a prebuilt float32 CSC matrix.
Both forest implementations use seed 38 with different random number
generators. Holdout root mean squared error (RMSE) is measured separately for each
model. Timing alone does not establish equal model quality.

Go medians use five 100 ms samples. Python medians use five fits after
warm-up. GOMAXPROCS, VECLIB_MAXIMUM_THREADS, threadpoolctl and n_jobs
set worker limits. The ratio compares the faster scikit-learn input
format to GoAI. The [one-worker](compare-1.csv) and
[12-worker](compare-12.csv) files include fitted tree digests.

| Case | Workers | GoAI ms | sklearn ms | CSC ms | Best sklearn / GoAI | GoAI RMSE | sklearn RMSE | CSC RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| continuous/tree | 1 | 7.658 | 49.288 | 99.786 | 6.44× | 1.7779 | 1.7916 | 1.7870 |
| continuous/forest | 1 | 40.625 | 89.194 | 170.695 | 2.20× | 1.5562 | 1.4419 | 1.4377 |
| dense/tree | 1 | 9.639 | 55.603 | 211.540 | 5.77× | 0.3805 | 0.3794 | 0.3818 |
| dense/forest | 1 | 59.748 | 98.103 | 392.803 | 1.64× | 0.3231 | 0.3935 | 0.4012 |
| flags/tree | 1 | 6.134 | 27.942 | 122.479 | 4.56× | 0.3783 | 0.3686 | 0.3752 |
| flags/forest | 1 | 38.463 | 54.521 | 266.427 | 1.42× | 0.3499 | 0.3043 | 0.3333 |
| odd/tree | 1 | 3.243 | 17.704 | 40.529 | 5.46× | 0.3325 | 0.3327 | 0.3379 |
| odd/forest | 1 | 21.701 | 35.599 | 88.101 | 1.64× | 0.3481 | 0.3518 | 0.3427 |
| sparse/tree | 1 | 3.241 | 26.918 | 8.260 | 2.55× | 0.3023 | 0.3131 | 0.3131 |
| sparse/forest | 1 | 20.042 | 49.456 | 23.070 | 1.15× | 0.2945 | 0.2943 | 0.2943 |
| continuous/tree | 12 | 5.636 | 49.169 | 99.540 | 8.72× | 1.7779 | 1.7916 | 1.7870 |
| continuous/forest | 12 | 8.459 | 32.572 | 43.881 | 3.85× | 1.5562 | 1.4419 | 1.4377 |
| dense/tree | 12 | 9.251 | 55.662 | 210.851 | 6.02× | 0.3805 | 0.3794 | 0.3818 |
| dense/forest | 12 | 10.699 | 32.639 | 72.844 | 3.05× | 0.3231 | 0.3935 | 0.4012 |
| flags/tree | 12 | 5.885 | 27.757 | 121.433 | 4.72× | 0.3783 | 0.3686 | 0.3752 |
| flags/forest | 12 | 7.075 | 16.240 | 56.842 | 2.30× | 0.3499 | 0.3043 | 0.3333 |
| odd/tree | 12 | 2.993 | 17.768 | 40.489 | 5.94× | 0.3325 | 0.3327 | 0.3379 |
| odd/forest | 12 | 4.044 | 17.433 | 28.873 | 4.31× | 0.3481 | 0.3518 | 0.3427 |
| sparse/tree | 12 | 2.641 | 27.057 | 8.295 | 3.14× | 0.3023 | 0.3131 | 0.3131 |
| sparse/forest | 12 | 4.191 | 14.229 | 17.270 | 3.40× | 0.2945 | 0.2943 | 0.2943 |

## Checks and limitations

All ten GoAI fits produced byte-identical exported data, model digests
and held-out predictions against 843be2ab8 for both builds and worker
limits. The [15 additional controls](control.csv) also preserved GoAI
tree digests and predictions. The continuous path still sorts features.
Its one-worker native medians increased by 1–2% in the paired run.

The sparse tree allocated about 43× fewer bytes per fit. The largest
external advantage among binary cases was 6.02× for a dense tree at
12 workers. The sparse forest at one worker was only 1.15× faster than
scikit-learn with prebuilt CSC. Quality varied by dataset. The flags
forest had higher RMSE than dense scikit-learn (0.3499 versus 0.3043)
while the dense forest had lower RMSE (0.3231 versus 0.3935).

## Reproduction

Run at repository root with scikit-learn, SciPy, NumPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 843be2ab8
cp classic/tree_bitreg_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o "$tmp/after$tag.test"
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_BIT_REG_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportBitRegression$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkBitRegression$' -test.benchmem -test.benchtime=140ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_tree_bitreg.py "$tmp/after.test" --workers "$w" >"$tmp/compare-$w.csv"
done
python3 testdata/bench_cart_fit.py --previous "$tmp/before.test" --current "$tmp/after.test" --output "$tmp/control.csv" --workers 1 12 --rounds 1 --repeats 1
rm "$tmp/base/classic/tree_bitreg_workload_test.go"
git worktree remove "$tmp/base"
```
