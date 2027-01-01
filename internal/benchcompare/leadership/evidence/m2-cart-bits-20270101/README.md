# Classification trees and forests with binary features

Apple M2 Pro, darwin/arm64, Go 1.27.5, Python 3.14.7, NumPy 2.5.1,
SciPy 1.18.0 and scikit-learn 1.9.0. All [fixtures](../../../../../classic/tree_bits_workload_test.go)
use a separate holdout of 512 rows. The synthetic training and test
labels are uniform class draws. Each binary feature is an independent
Bernoulli draw with probability p before the feature corresponding to
the label is set to one on about 80% of rows. The continuous control
uses Gaussian features and adds two to the corresponding coordinate.

| Case | Train rows | Features | Classes | Criterion | p |
|---|---:|---:|---:|---|---:|
| flags | 4096 | 64 | 2 | Gini | 1/2 |
| odd | 2051 | 127 | 7 | Entropy | 1/4 |
| sparse | 4096 | 512 | 4 | Gini | 1/32 |
| wide | 2048 | 1024 | 8 | Entropy | 1/64 |
| dense | 4096 | 256 | 3 | Gini | 1/2 |
| continuous | 2048 | 64 | 3 | Gini | |

## Method

The binary classifier counts ones by feature and class. Every
admissible split has threshold 0.5. For all-feature splits the smaller
child gets a new histogram and its counts are subtracted from the
parent to obtain the larger child's histogram. Each additional live
histogram requires descending into a child of at most half the size.

Subsampled trees retain the original feature draws and ascending
tie order. Each forest shares packed rows across bootstrap samples.
For sparse features, the forest can index the positions of ones once
and use the number of copies of each original observation in the
current node. The index is limited to 8,388,608 entries.

## Paired Go fits

Times are median milliseconds from three interleaved 140 ms samples
per build. Before and after times and allocated bytes per fit refer to
native builds. Ratios divide old by new median at matching build tags
and worker limits. Logs cover [native one](paired-1.txt),
[native 12](paired-12.txt), [purego one](pairedpurego-1.txt)
and [purego 12](pairedpurego-12.txt).

| Case | Workers | Before ms | After ms | Speedup | Pure Go speedup | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| flags/tree | 1 | 12.305 | 1.684 | 7.31× | 6.22× | 2884545 | 265588 |
| flags/forest | 1 | 80.755 | 21.053 | 3.84× | 3.70× | 1857672 | 1063571 |
| odd/tree | 1 | 15.797 | 2.497 | 6.33× | 5.79× | 2947920 | 320180 |
| odd/forest | 1 | 69.783 | 14.062 | 4.96× | 4.91× | 796122 | 754004 |
| sparse/tree | 1 | 125.739 | 2.527 | 49.75× | 24.93× | 21177840 | 482708 |
| sparse/forest | 1 | 272.118 | 15.273 | 17.82× | 14.96× | 570648 | 780407 |
| wide/tree | 1 | 138.520 | 3.754 | 36.89× | 20.27× | 21175376 | 712884 |
| wide/forest | 1 | 184.816 | 8.421 | 21.95× | 15.76× | 362056 | 573432 |
| dense/tree | 1 | 54.471 | 6.039 | 9.02× | 7.57× | 10780376 | 435588 |
| dense/forest | 1 | 189.949 | 40.955 | 4.64× | 4.94× | 1713616 | 1458266 |
| continuous/tree | 1 | 6.800 | 6.759 | 1.01× | 1.00× | 1162200 | 1162264 |
| continuous/forest | 1 | 25.219 | 25.941 | 0.97× | 0.99× | 620744 | 621784 |
| flags/tree | 12 | 8.652 | 2.077 | 4.17× | 5.04× | 3980318 | 265763 |
| flags/forest | 12 | 13.456 | 3.950 | 3.41× | 3.30× | 4490683 | 1660902 |
| odd/tree | 12 | 12.498 | 2.328 | 5.37× | 4.81× | 3572302 | 320205 |
| odd/forest | 12 | 10.725 | 2.766 | 3.88× | 3.95× | 1430532 | 973509 |
| sparse/tree | 12 | 42.695 | 2.022 | 21.12× | 16.43× | 22314872 | 482726 |
| sparse/forest | 12 | 49.899 | 4.174 | 11.96× | 10.77× | 2087005 | 905393 |
| wide/tree | 12 | 48.959 | 3.226 | 15.17× | 10.95× | 21754432 | 712904 |
| wide/forest | 12 | 30.325 | 2.200 | 13.78× | 13.52× | 690582 | 604941 |
| dense/tree | 12 | 54.247 | 5.232 | 10.37× | 6.57× | 11917014 | 435608 |
| dense/forest | 12 | 29.726 | 6.800 | 4.37× | 4.11× | 2763172 | 1768618 |
| continuous/tree | 12 | 4.486 | 4.479 | 1.00× | 0.87× | 1586176 | 1586252 |
| continuous/forest | 12 | 5.076 | 6.843 | 0.74× | 1.06× | 1482624 | 1444394 |

The one-worker sparse tree fit fell from 125.74 to 2.53 ms and
allocated 0.48 MB versus 21.18 MB. On the same data the forest fit
fell from 272.12 to 15.27 ms, with allocation traffic increasing from
0.57 MB to 0.78 MB for the extra index.

The continuous forest took 35% longer in the short native 12-worker
run. The [longer repeat](repeat.txt) with seven 300 ms samples per build
measured 4.25 ms before and 4.32 ms after, a 1.6% increase. The continuous
tree went from 4.60 to 4.56 ms. These timings varied on the shared host.

## External fit comparisons

The [driver](../../../../../testdata/bench_tree_bits.py) compares
depth-12 classifiers and 16-tree forests using square-root feature
sampling. All configurations include estimator construction and fitting.
GoAI reads dense float64 rows and includes packing time. Scikit-learn
receives either dense float64 data or a prebuilt float32 CSC matrix.
Both forest implementations use seed 38 with different random number
generators and voting rules. Accuracy is measured separately for each
model. Timing alone does not establish equal model quality.

Go medians use five 100 ms samples. Python medians use five fits after
warm-up. GOMAXPROCS, VECLIB_MAXIMUM_THREADS, threadpoolctl and n_jobs
set worker limits. The ratio compares the faster scikit-learn input
format to GoAI. The [one-worker](compare-1.csv) and
[12-worker](compare-12.csv) files include fitted tree digests.

| Case | Workers | GoAI ms | sklearn ms | CSC ms | Best sklearn / GoAI | GoAI accuracy | sklearn accuracy | CSC accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| continuous/tree | 1 | 6.165 | 66.740 | 85.805 | 10.83× | 69.14% | 68.36% | 68.36% |
| continuous/forest | 1 | 25.119 | 102.128 | 141.599 | 4.07× | 71.48% | 72.27% | 72.27% |
| dense/tree | 1 | 5.320 | 89.766 | 247.338 | 16.87× | 46.68% | 48.24% | 48.24% |
| dense/forest | 1 | 33.825 | 88.141 | 294.458 | 2.61× | 43.75% | 44.73% | 44.73% |
| flags/tree | 1 | 1.676 | 21.116 | 50.851 | 12.60× | 67.77% | 66.21% | 66.21% |
| flags/forest | 1 | 19.033 | 57.590 | 135.360 | 3.03× | 69.53% | 70.70% | 70.70% |
| odd/tree | 1 | 2.280 | 20.444 | 38.317 | 8.97× | 34.96% | 33.20% | 33.20% |
| odd/forest | 1 | 12.779 | 40.951 | 68.927 | 3.20× | 39.65% | 38.87% | 38.87% |
| sparse/tree | 1 | 2.365 | 57.253 | 20.284 | 8.58× | 80.47% | 80.27% | 80.27% |
| sparse/forest | 1 | 13.672 | 46.894 | 26.466 | 1.94× | 79.69% | 78.32% | 78.32% |
| wide/tree | 1 | 3.493 | 64.677 | 16.037 | 4.59× | 77.15% | 76.37% | 76.37% |
| wide/forest | 1 | 7.654 | 37.332 | 18.411 | 2.41× | 60.94% | 79.49% | 79.49% |
| continuous/tree | 12 | 5.866 | 68.579 | 103.251 | 11.69× | 69.14% | 68.36% | 68.36% |
| continuous/forest | 12 | 5.941 | 32.806 | 40.437 | 5.52× | 71.48% | 72.27% | 72.27% |
| dense/tree | 12 | 5.443 | 91.185 | 251.689 | 16.75× | 46.68% | 48.24% | 48.24% |
| dense/forest | 12 | 7.791 | 30.715 | 57.404 | 3.94× | 43.75% | 44.73% | 44.73% |
| flags/tree | 12 | 1.648 | 21.068 | 51.204 | 12.78× | 67.77% | 66.21% | 66.21% |
| flags/forest | 12 | 4.124 | 26.466 | 39.437 | 6.42× | 69.53% | 70.70% | 70.70% |
| odd/tree | 12 | 2.215 | 20.517 | 37.894 | 9.26× | 34.96% | 33.20% | 33.20% |
| odd/forest | 12 | 2.732 | 26.251 | 27.556 | 9.61× | 39.65% | 38.87% | 38.87% |
| sparse/tree | 12 | 2.118 | 54.312 | 20.583 | 9.72× | 80.47% | 80.27% | 80.27% |
| sparse/forest | 12 | 4.122 | 29.579 | 26.675 | 6.47× | 79.69% | 78.32% | 78.32% |
| wide/tree | 12 | 3.402 | 62.575 | 16.069 | 4.72× | 77.15% | 76.37% | 76.37% |
| wide/forest | 12 | 2.334 | 27.573 | 25.081 | 10.75× | 60.94% | 79.49% | 79.49% |

The wide forest has a substantial accuracy gap. It scored 60.94% in
GoAI and 79.49% in scikit-learn. The new implementation reproduced the
previous GoAI model exactly. These synthetic cases exercise execution
cost and do not establish which estimator generalizes better.

## Correctness

For each fixture the Go exports include inputs, held-out predictions
and digests of the full tree and forest. All exports matched the previous
build byte for byte with both worker limits and both build tags. The
[existing 15 CART controls](control.csv) also matched the original tree
digests and predictions. This last run used a single timing sample to
check correctness. Unit tests compare against the sorted split finder,
including repeated bootstrap draws, feature ties, signed zeros, leaf
limits, sparse and dense columns, and the final feature-sampling state.

## Reproduction

Run at repository root with scikit-learn, SciPy, NumPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" eb7cccff4
cp classic/tree_bits_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o "$tmp/after$tag.test"
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_BIT_TREE_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportBitTree$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkBitTree$' -test.benchmem -test.benchtime=140ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_tree_bits.py "$tmp/after.test" --workers "$w" >"$tmp/compare-$w.csv"
done
for phase in after before before after after before before after after before before after after before;do
 echo "$phase"
 GOMAXPROCS=12 "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkBitTree$/continuous/' -test.benchmem -test.benchtime=300ms
done >"$tmp/repeat.txt"
python3 testdata/bench_cart_fit.py --previous "$tmp/before.test" --current "$tmp/after.test" --output "$tmp/control.csv" --workers 1 12 --rounds 1 --repeats 1
rm "$tmp/base/classic/tree_bits_workload_test.go"
git worktree remove "$tmp/base"
```
