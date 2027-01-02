# Voting and candidate counts in classification forests

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
NumPy 2.5.1 and SciPy 1.18.0. The [fixtures](../../../../../classic/forest_sparse_workload_test.go)
use 1024 held-out rows. The [previous measurements](../m2-forest-postings-20270102/README.md)
showed that wide accuracy depended strongly on the candidate count.

## Usage

Majority voting remains the default. To average leaf probabilities,
use the [option](../../../../../classic/forest_soft.go) when constructing
a classifier. Both dense and CSR inputs are supported.

```go
m := classic.NewRandomForestClassifier(
    classic.WithSeed(17),
    classic.WithForestSoftVoting(),
)
```

A mixed leaf stores the fraction of bootstrap draws for each
represented class. Pure leaves keep a class index. Predict sums
probabilities in tree order and breaks ties by lowest label. The
positive common divisor is unnecessary for choosing the winner.
Soft voting visits every tree, uses additional model storage and
can make prediction slower. It does not change split selection.

Both voting modes can skip short feature lists during sparse fitting.
A posting contributes at most the largest bootstrap multiplicity
in that tree. The existing per-row impurity gain bound therefore
sets a minimum list length after a good split is found. Rounding
that length down leaves borderline features in the exact sweep.

## Fit and prediction costs

Each time is a median in milliseconds over three 120 ms Go samples
with seed 17. Inputs are already in CSR form. Prediction covers
the whole held-out batch. Bytes allocated per fit exclude retained
scratch after warm-up. Worker limits set GOMAXPROCS.

| Case | Build | Workers | Majority fit | Soft fit | Majority predict | Soft predict | Majority B | Soft B |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| topics | native | 1 | 9.576 | 9.600 | 0.276 | 0.539 | 633328 | 708789 |
| wide | native | 1 | 2.028 | 2.043 | 0.292 | 0.427 | 262160 | 272752 |
| signed | native | 1 | 4.103 | 4.221 | 0.178 | 0.284 | 360417 | 390362 |
| entropy | native | 1 | 3.620 | 3.633 | 0.183 | 0.354 | 283779 | 315899 |
| quantized | native | 1 | 7.345 | 7.287 | 0.279 | 0.477 | 541513 | 587578 |
| noisy | native | 1 | 2.890 | 2.903 | 0.227 | 0.314 | 270292 | 299594 |
| all | native | 1 | 1.903 | 1.898 | 0.081 | 0.266 | 138527 | 139567 |
| control | native | 1 | 8.999 | 8.967 | 0.172 | 0.264 | 307768 | 338024 |
| topics | native | 12 | 1.889 | 1.887 | 0.102 | 0.150 | 1013484 | 1108170 |
| wide | native | 12 | 0.666 | 0.684 | 0.114 | 0.130 | 340453 | 367947 |
| signed | native | 12 | 1.008 | 1.040 | 0.085 | 0.102 | 449705 | 500144 |
| entropy | native | 12 | 0.855 | 0.912 | 0.086 | 0.113 | 368054 | 398720 |
| quantized | native | 12 | 1.724 | 1.820 | 0.101 | 0.148 | 906806 | 897794 |
| noisy | native | 12 | 0.784 | 0.856 | 0.090 | 0.106 | 389343 | 424283 |
| all | native | 12 | 0.470 | 0.596 | 0.057 | 0.095 | 177206 | 178784 |
| control | native | 12 | 1.609 | 1.561 | 0.134 | 0.151 | 610585 | 618581 |
| topics | purego | 1 | 9.916 | 9.928 | 0.703 | 0.977 | 633334 | 708788 |
| wide | purego | 1 | 2.098 | 2.108 | 0.545 | 0.653 | 262156 | 272753 |
| signed | purego | 1 | 4.218 | 4.232 | 0.488 | 0.553 | 360418 | 390354 |
| entropy | purego | 1 | 3.757 | 3.741 | 0.488 | 0.626 | 283780 | 315893 |
| quantized | purego | 1 | 7.645 | 7.562 | 0.670 | 0.871 | 541517 | 587593 |
| noisy | purego | 1 | 3.030 | 3.031 | 0.649 | 0.694 | 270294 | 299596 |
| all | purego | 1 | 1.974 | 1.947 | 0.083 | 0.268 | 138527 | 139567 |
| control | purego | 1 | 9.369 | 9.225 | 0.293 | 0.389 | 307773 | 338024 |
| topics | purego | 12 | 1.887 | 1.926 | 0.187 | 0.247 | 954506 | 1127923 |
| wide | purego | 12 | 0.676 | 0.699 | 0.147 | 0.184 | 343284 | 376044 |
| signed | purego | 12 | 1.010 | 1.051 | 0.137 | 0.149 | 442205 | 507880 |
| entropy | purego | 12 | 0.878 | 0.894 | 0.133 | 0.167 | 376988 | 435836 |
| quantized | purego | 12 | 1.733 | 1.742 | 0.175 | 0.228 | 855364 | 926608 |
| noisy | purego | 12 | 0.790 | 0.827 | 0.170 | 0.182 | 363019 | 434797 |
| all | purego | 12 | 0.479 | 0.478 | 0.056 | 0.093 | 176774 | 182251 |
| control | purego | 12 | 1.575 | 1.507 | 0.156 | 0.172 | 595183 | 605233 |

## One fit plus a prediction batch

The native [cycle benchmark](../../../../../classic/forest_soft_workload_test.go)
times both operations together. Majority and soft use the default
candidate count. Double and quadruple use majority voting with
two and four times that many features per split. Times are median
milliseconds at seed 17. Ratios divide each larger majority run by
the default-width soft run. The settings can produce different labels
and should be compared alongside validation accuracy.

| Case | Workers | Majority | Soft | Double | Quadruple | Double / soft | Quadruple / soft |
|---|---:|---:|---:|---:|---:|---:|---:|
| topics | 1 | 9.822 | 10.190 | 14.977 | 23.013 | 1.47× | 2.26× |
| wide | 1 | 2.347 | 2.497 | 2.952 | 3.574 | 1.18× | 1.43× |
| signed | 1 | 4.270 | 4.416 | 6.604 | 10.942 | 1.50× | 2.48× |
| entropy | 1 | 3.991 | 4.210 | 5.725 | 7.459 | 1.36× | 1.77× |
| quantized | 1 | 7.917 | 8.155 | 9.715 | 11.242 | 1.19× | 1.38× |
| noisy | 1 | 3.127 | 3.235 | 4.480 | 7.015 | 1.38× | 2.17× |
| topics | 12 | 1.973 | 2.078 | 2.637 | 3.595 | 1.27× | 1.73× |
| wide | 12 | 0.740 | 0.776 | 0.831 | 0.900 | 1.07× | 1.16× |
| signed | 12 | 1.088 | 1.165 | 1.407 | 2.028 | 1.21× | 1.74× |
| entropy | 12 | 0.942 | 1.006 | 1.165 | 1.590 | 1.16× | 1.58× |
| quantized | 12 | 2.000 | 2.067 | 2.278 | 2.521 | 1.10× | 1.22× |
| noisy | 12 | 0.938 | 0.972 | 1.068 | 1.483 | 1.10× | 1.53× |

## Accuracy and external fit controls

Accuracy is the mean across seeds 17, 23, 41, 73 and 137 on one
fixed split. The same data motivated the voting experiment. These
are exploratory results and should be validated on the intended
workload. Each library uses its own random stream. The [driver](../../../forest_candidates.py)
uses float32 CSC features for scikit-learn and float64 CSR for GoAI.
Tree counts, depth, criterion and candidate counts match.
Worker limits set n_jobs, native thread limits and GOMAXPROCS.

Prior ratio compares native majority fit at 6e7b8c35f with the
current majority fit over three interleaved samples per binary.
The external ratio divides scikit-learn fit time by native soft
fit time. Timings use seed 17 and milliseconds. Python times use
three calls after warm-up. Times exclude prediction.

| Case | Features | Workers | Prior ratio | Soft fit | sklearn fit | External ratio | Majority | Soft | sklearn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| topics | 16 | 1 | 0.99× | 9.600 | 52.058 | 5.42× | 96.76% | 97.13% | 96.93% |
| wide | 32 | 1 | 1.00× | 2.043 | 18.362 | 8.99× | 62.44% | 99.51% | 99.55% |
| signed | 11 | 1 | 0.99× | 4.221 | 24.595 | 5.83× | 89.55% | 94.86% | 94.65% |
| entropy | 16 | 1 | 0.99× | 3.633 | 26.998 | 7.43× | 93.50% | 98.14% | 98.14% |
| quantized | 16 | 1 | 0.99× | 7.287 | 37.487 | 5.14× | 97.46% | 97.81% | 97.79% |
| noisy | 13 | 1 | 0.99× | 2.903 | 22.319 | 7.69× | 33.05% | 31.13% | 31.46% |
| all | 128 | 1 | 0.99× | 1.898 | 12.762 | 6.72× | 96.50% | 96.80% | 96.82% |
| control | 8 | 1 | 1.00× | 8.967 | 49.949 | 5.57× | 81.13% | 81.45% | 82.97% |
| topics | 16 | 12 | 1.00× | 1.887 | 34.255 | 18.16× | 96.76% | 97.13% | 96.93% |
| wide | 32 | 12 | 0.99× | 0.684 | 33.946 | 49.63× | 62.44% | 99.51% | 99.55% |
| signed | 11 | 12 | 1.00× | 1.040 | 34.287 | 32.97× | 89.55% | 94.86% | 94.65% |
| entropy | 16 | 12 | 0.98× | 0.912 | 34.846 | 38.20× | 93.50% | 98.14% | 98.14% |
| quantized | 16 | 12 | 0.98× | 1.820 | 35.129 | 19.30× | 97.46% | 97.81% | 97.79% |
| noisy | 13 | 12 | 1.01× | 0.856 | 32.913 | 38.45× | 33.05% | 31.13% | 31.46% |
| all | 128 | 12 | 0.98× | 0.596 | 17.405 | 29.22× | 96.50% | 96.80% | 96.82% |
| control | 8 | 12 | 0.98× | 1.561 | 32.504 | 20.82× | 81.13% | 81.45% | 82.97% |

On wide, soft voting with 32 candidates averaged 99.51% accuracy.
Majority voting with 64 candidates averaged 99.63% and with 128
averaged 99.47%. At one worker a fit plus one prediction batch
took 2.50 ms for soft voting at 32 versus 2.95 ms and 3.57 ms for
majority voting at 64 and 128 respectively. At the same 32 candidates
majority voting took 2.35 ms but averaged 62.44% accuracy.

Soft voting reduced mean accuracy on noisy from 33.05% to 31.13%.
It also adds prediction and storage costs. The conservative bound
reduced the wide 128-candidate majority fit from 3.59 to 3.41 ms
at one worker. At default widths most majority timings were within
2% of the prior version. Small differences are inconclusive.

## Verification

The [independent reference](../../../../../classic/forest_soft_test.go)
replays bootstrap draws, routes each observation through the fitted
splits and rebuilds per-leaf class counts. It checks both prediction
APIs for sparse, dense and binary models, ties, missing bootstrap
classes and refits. The export compares dense and CSR predictions,
split structure and accuracy across builds. The native majority
comparison checks 100 serialized forests and predictions against
the prior build. See the [five-seed results](fg-soft1.csv) for
mixed leaf counts and nonzero probability entries.

| Workers | Native | Portable | Paired majority | Accuracy and external timings |
|---|---|---|---|---|
| 1 | [log](fg-vote1.txt) | [log](fgpurego-vote1.txt) | [log](fgcand1.txt) | [CSV](fgcand1.csv) |
| 12 | [log](fg-vote12.txt) | [log](fgpurego-vote12.txt) | [log](fgcand12.txt) | [CSV](fgcand12.csv) |

## Reproduction

Run at the repository root with the Python packages above and
threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" 6e7b8c35f
(cd "$tmp/prior" && go test -c ./classic -o "$tmp/fgbase.test")
git worktree remove "$tmp/prior"
for tag in '' purego;do
 go test -tags="$tag" ./classic -run 'Forest|CART|ExampleWithForestSoftVoting'
 go test -tags="$tag" -c ./classic -o $tmp/fgnew$tag.test
 for p in 1 12;do
  GOAI_SOFT_FOREST=$tmp/fg$tag-soft$p.csv GOMAXPROCS=$p $tmp/fgnew$tag.test -test.run '^TestExportForestSoft$'
  diff $tmp/fg-soft1.csv $tmp/fg$tag-soft$p.csv
  GOMAXPROCS=$p $tmp/fgnew$tag.test -test.run '^$' -test.bench '^Benchmark(CSRForest|ForestQueryCSR|ForestSoft|ForestVotingCycle)$' -test.benchmem -test.benchtime 120ms -test.count 3 >$tmp/fg$tag-vote$p.txt
 done
done
for p in 1 12;do
 for phase in before after after before before after;do
  echo $phase
  binary=$tmp/fgbase.test
  if [ "$phase" = after ];then binary=$tmp/fgnew.test;fi
  GOMAXPROCS=$p "$binary" -test.run '^$' -test.bench '^BenchmarkForestCandidates$' -test.benchmem -test.benchtime 120ms
 done >$tmp/fgcand$p.txt
 VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/forest_candidates.py $tmp/fgbase.test $tmp/fgnew.test $tmp/fgcand$p.txt --workers $p >$tmp/fgcand$p.csv
done
```
