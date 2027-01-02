# Filtering feature lists in sparse classification forests

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
NumPy 2.5.1 and SciPy 1.18.0. The [forest fixtures](../../../../../classic/forest_sparse_workload_test.go)
use bootstrap sampling with seed 17. The [generator](../../../../../classic/tree_sparse_workload_test.go)
uses PCG seeds 1234 and 733 for background values and labels.
Quantized rounds the background, noisy omits the class coordinate,
all selects every feature, and control uses dense observations.

## Method

Each node owns a contiguous interval of the bootstrap permutation.
When at least one eighth of the training rows remain, the worker
copies each sorted feature entry to the next output slot and advances
only when the row belongs to the interval. The same membership mask
selects its bootstrap multiplicity. A rejected entry is overwritten.
The training row limit keeps both position differences within range.

Smaller nodes retain conditional copies. The unused end of the
worker buffer holds the best filtered list, avoiding a second scan
of the full column during partitioning. For at most 1024 features,
nodes with at most twice as many distinct observations as candidate
features also mark stored columns in a worker-local bitset. Only
absent columns are skipped. Explicit zeros can cause extra checks.
Candidate sampling, sorted order and split tie rules are unchanged.

## Paired Go measurements

Fit times are median milliseconds over three interleaved 120 ms
samples per build. Ratios divide prior (6e7b8c35f) by new for
the same input format. The dense API includes compression. CSR
starts with prepared input. Bytes per CSR fit exclude retained
scratch after warm-up. Query times are microseconds per 1024 rows
and serve as controls. Worker limits set GOMAXPROCS.

| Case | Build | Workers | Prior dense | Dense | Ratio | Prior CSR | CSR | Ratio | Prior B | New B | Prior query | Query |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| topics | native | 1 | 14.195 | 10.478 | 1.35× | 13.481 | 9.770 | 1.38× | 652120 | 645459 | 285.0 | 288.8 |
| wide | native | 1 | 3.010 | 2.586 | 1.16× | 2.518 | 2.095 | 1.20× | 263420 | 263352 | 320.4 | 319.4 |
| signed | native | 1 | 5.934 | 4.529 | 1.31× | 5.596 | 4.178 | 1.34× | 363592 | 362928 | 175.7 | 177.3 |
| entropy | native | 1 | 4.944 | 4.047 | 1.22× | 4.602 | 3.689 | 1.25× | 287317 | 286798 | 188.8 | 190.8 |
| quantized | native | 1 | 11.092 | 8.077 | 1.37× | 10.515 | 7.561 | 1.39× | 554392 | 550393 | 283.6 | 284.9 |
| noisy | native | 1 | 4.389 | 3.267 | 1.34× | 4.134 | 2.936 | 1.41× | 272534 | 271970 | 233.9 | 234.4 |
| all | native | 1 | 2.820 | 2.087 | 1.35× | 2.688 | 1.969 | 1.37× | 138939 | 138909 | 82.9 | 82.5 |
| control | native | 1 | 9.202 | 9.198 | 1.00× | 9.316 | 9.339 | 1.00× | 314689 | 314689 | 171.2 | 170.7 |
| topics | native | 12 | 2.468 | 2.055 | 1.20× | 2.286 | 1.881 | 1.22× | 1050881 | 991837 | 101.5 | 101.2 |
| wide | native | 12 | 0.814 | 0.748 | 1.09× | 0.720 | 0.670 | 1.07× | 332291 | 334692 | 112.1 | 112.9 |
| signed | native | 12 | 1.202 | 1.041 | 1.15× | 1.163 | 1.005 | 1.16× | 444774 | 448572 | 84.8 | 84.9 |
| entropy | native | 12 | 1.010 | 0.923 | 1.09× | 0.947 | 0.847 | 1.12× | 380778 | 368457 | 87.7 | 88.0 |
| quantized | native | 12 | 2.199 | 1.829 | 1.20× | 2.031 | 1.715 | 1.18× | 915762 | 874977 | 100.0 | 99.9 |
| noisy | native | 12 | 0.947 | 0.775 | 1.22× | 0.905 | 0.771 | 1.17× | 362344 | 363521 | 89.8 | 89.6 |
| all | native | 12 | 0.631 | 0.527 | 1.20× | 0.551 | 0.464 | 1.19× | 170812 | 170552 | 56.9 | 56.7 |
| control | native | 12 | 1.477 | 1.483 | 1.00× | 1.567 | 1.593 | 0.98× | 595314 | 599509 | 126.4 | 125.4 |
| topics | purego | 1 | 14.463 | 10.729 | 1.35× | 13.481 | 9.753 | 1.38× | 652120 | 645459 | 691.5 | 691.7 |
| wide | purego | 1 | 3.297 | 2.872 | 1.15× | 2.512 | 2.093 | 1.20× | 263420 | 263352 | 537.0 | 536.4 |
| signed | purego | 1 | 6.057 | 4.635 | 1.31× | 5.581 | 4.168 | 1.34× | 363592 | 362928 | 485.4 | 485.7 |
| entropy | purego | 1 | 5.067 | 4.144 | 1.22× | 4.614 | 3.688 | 1.25× | 287317 | 286798 | 481.0 | 481.4 |
| quantized | purego | 1 | 11.290 | 8.299 | 1.36× | 10.515 | 7.483 | 1.41× | 554392 | 550393 | 672.5 | 675.0 |
| noisy | purego | 1 | 4.478 | 3.363 | 1.33× | 4.067 | 2.937 | 1.38× | 272534 | 271964 | 653.8 | 653.9 |
| all | purego | 1 | 2.855 | 2.133 | 1.34× | 2.650 | 1.929 | 1.37× | 138908 | 138908 | 82.0 | 82.0 |
| control | purego | 1 | 9.157 | 9.166 | 1.00× | 9.229 | 9.250 | 1.00× | 314219 | 314219 | 299.2 | 293.3 |
| topics | purego | 12 | 2.509 | 2.098 | 1.20× | 2.285 | 1.865 | 1.22× | 1067406 | 1030030 | 181.2 | 180.9 |
| wide | purego | 12 | 0.862 | 0.796 | 1.08× | 0.726 | 0.654 | 1.11× | 337654 | 336406 | 148.4 | 148.6 |
| signed | purego | 12 | 1.201 | 1.054 | 1.14× | 1.142 | 1.011 | 1.13× | 432210 | 445926 | 136.4 | 135.9 |
| entropy | purego | 12 | 1.006 | 0.934 | 1.08× | 0.934 | 0.856 | 1.09× | 359307 | 374093 | 134.0 | 134.5 |
| quantized | purego | 12 | 2.184 | 1.879 | 1.16× | 2.015 | 1.714 | 1.18× | 914172 | 858252 | 173.5 | 175.4 |
| noisy | purego | 12 | 0.907 | 0.799 | 1.14× | 0.899 | 0.765 | 1.17× | 353601 | 378297 | 167.9 | 168.0 |
| all | purego | 12 | 0.622 | 0.534 | 1.16× | 0.544 | 0.456 | 1.19× | 170563 | 171646 | 56.4 | 56.4 |
| control | purego | 12 | 1.481 | 1.441 | 1.03× | 1.555 | 1.514 | 1.03× | 592435 | 581265 | 160.9 | 152.7 |

## Comparison with scikit-learn

The [driver](../../../cart_sparse_compare.py) measures GoAI again
and times three scikit-learn fits after warm-up. Both receive
the same samples, feature count per split, depth, criterion and
tree count. GoAI uses float64 features and scikit-learn uses
float32. Ratios divide scikit-learn by GoAI time for dense or
compressed input respectively. Scikit-learn uses CSC for fitting
and GoAI uses CSR. Worker limits apply to native thread pools,
n_jobs and GOMAXPROCS.

Random streams and fitted trees differ between libraries. Node
counts and held-out accuracy fractions below compare compressed
fits. The CSVs include dense accuracy and label differences.

| Case | Build | Workers | Dense ratio | CSC / CSR | Go nodes | sklearn nodes | Go accuracy | sklearn accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| all | native | 1 | 7.85× | 6.61× | 302 | 292 | 0.9648 | 0.9697 |
| control | native | 1 | 4.19× | 5.38× | 2618 | 2762 | 0.8066 | 0.8242 |
| entropy | native | 1 | 8.41× | 7.32× | 1812 | 2166 | 0.8701 | 0.9863 |
| noisy | native | 1 | 9.54× | 7.58× | 2496 | 3108 | 0.3311 | 0.3125 |
| quantized | native | 1 | 7.18× | 5.02× | 3458 | 3764 | 0.9736 | 0.9795 |
| signed | native | 1 | 6.24× | 5.89× | 2108 | 2196 | 0.7646 | 0.9502 |
| topics | native | 1 | 7.04× | 5.30× | 4002 | 4808 | 0.9688 | 0.9746 |
| wide | native | 1 | 15.20× | 8.87× | 812 | 978 | 0.8018 | 0.9971 |
| all | native | 12 | 33.59× | 39.54× | 302 | 292 | 0.9648 | 0.9697 |
| control | native | 12 | 12.50× | 20.94× | 2618 | 2762 | 0.8066 | 0.8242 |
| entropy | native | 12 | 38.40× | 42.03× | 1812 | 2166 | 0.8701 | 0.9863 |
| noisy | native | 12 | 43.73× | 44.95× | 2496 | 3108 | 0.3311 | 0.3125 |
| quantized | native | 12 | 18.36× | 19.85× | 3458 | 3764 | 0.9736 | 0.9795 |
| signed | native | 12 | 33.01× | 34.75× | 2108 | 2196 | 0.7646 | 0.9502 |
| topics | native | 12 | 16.86× | 19.14× | 4002 | 4808 | 0.9688 | 0.9746 |
| wide | native | 12 | 47.41× | 53.58× | 812 | 978 | 0.8018 | 0.9971 |
| all | purego | 1 | 7.61× | 6.59× | 302 | 292 | 0.9648 | 0.9697 |
| control | purego | 1 | 4.18× | 5.39× | 2618 | 2762 | 0.8066 | 0.8242 |
| entropy | purego | 1 | 8.15× | 7.31× | 1812 | 2166 | 0.8701 | 0.9863 |
| noisy | purego | 1 | 9.27× | 7.56× | 2496 | 3108 | 0.3311 | 0.3125 |
| quantized | purego | 1 | 7.01× | 5.03× | 3458 | 3764 | 0.9736 | 0.9795 |
| signed | purego | 1 | 6.05× | 6.19× | 2108 | 2196 | 0.7646 | 0.9502 |
| topics | purego | 1 | 6.84× | 5.27× | 4002 | 4808 | 0.9688 | 0.9746 |
| wide | purego | 1 | 13.42× | 8.86× | 812 | 978 | 0.8018 | 0.9971 |
| all | purego | 12 | 32.87× | 38.95× | 302 | 292 | 0.9648 | 0.9697 |
| control | purego | 12 | 12.78× | 22.09× | 2618 | 2762 | 0.8066 | 0.8242 |
| entropy | purego | 12 | 37.32× | 41.04× | 1812 | 2166 | 0.8701 | 0.9863 |
| noisy | purego | 12 | 42.69× | 45.83× | 2496 | 3108 | 0.3311 | 0.3125 |
| quantized | purego | 12 | 18.34× | 20.71× | 3458 | 3764 | 0.9736 | 0.9795 |
| signed | purego | 12 | 32.60× | 34.31× | 2108 | 2196 | 0.7646 | 0.9502 |
| topics | purego | 12 | 16.95× | 19.09× | 4002 | 4808 | 0.9688 | 0.9746 |
| wide | purego | 12 | 44.67× | 52.66× | 812 | 978 | 0.8018 | 0.9971 |

## Feature counts and accuracy

With the default 32 candidate features on wide, seed 17 gave
80.18% accuracy for GoAI and 99.71% for scikit-learn. The speed
ratios above therefore compare fits with different prediction
quality. The [additional comparison](../../../forest_candidates.py)
checks the complete GoAI forest and held-out labels against main
for five seeds and 20 case and feature count combinations.

The table reports mean accuracy across seeds 17, 23, 41, 73 and 137.
Timings in milliseconds use seed 17 and one native worker. Ratios
divide prior GoAI and scikit-learn times by new GoAI CSR time.
These exploratory measurements reuse the original held-out set.
They do not change defaults. See the [paired samples](fpcandidates.txt)
and [individual scores](fpcandidates.csv).

| Case | Features | New ms | Prior ratio | sklearn ratio | Go accuracy | sklearn accuracy |
|---|---:|---:|---:|---:|---:|---:|
| all | 128 | 1.925 | 1.38× | 6.58× | 96.50% | 96.82% |
| control | 8 | 9.239 | 1.00× | 5.37× | 81.13% | 82.97% |
| entropy | 16 | 3.686 | 1.25× | 7.30× | 93.50% | 98.14% |
| entropy | 32 | 5.408 | 1.28× | 6.50× | 98.07% | 98.16% |
| entropy | 64 | 7.135 | 1.31× | 6.57× | 98.16% | 98.26% |
| noisy | 13 | 2.946 | 1.39× | 7.56× | 33.05% | 31.46% |
| noisy | 26 | 4.346 | 1.48× | 6.63× | 33.28% | 31.80% |
| noisy | 52 | 6.940 | 1.53× | 5.99× | 33.22% | 31.60% |
| quantized | 16 | 7.482 | 1.40× | 5.01× | 97.46% | 97.79% |
| quantized | 32 | 9.742 | 1.49× | 4.59× | 97.66% | 98.18% |
| quantized | 64 | 11.416 | 1.51× | 4.71× | 98.07% | 98.52% |
| signed | 11 | 4.179 | 1.34× | 5.87× | 89.55% | 94.65% |
| signed | 22 | 6.561 | 1.39× | 5.20× | 94.55% | 95.20% |
| signed | 44 | 11.001 | 1.35× | 4.48× | 95.04% | 95.06% |
| topics | 16 | 9.774 | 1.38× | 5.25× | 96.76% | 96.93% |
| topics | 32 | 15.026 | 1.40× | 4.78× | 96.97% | 97.29% |
| topics | 64 | 22.691 | 1.37× | 4.50× | 97.56% | 98.24% |
| wide | 32 | 2.091 | 1.20× | 8.77× | 62.44% | 99.55% |
| wide | 64 | 2.797 | 1.26× | 7.54× | 99.63% | 99.43% |
| wide | 128 | 3.595 | 1.30× | 6.69× | 99.47% | 99.47% |

At 128 candidates on wide, both libraries averaged 99.47% accuracy.
GoAI took 3.60 ms at seed 17, 1.30× faster than the prior build
and 6.69× faster than scikit-learn at the same candidate count.
At the default count the five-seed results varied sharply between
libraries. The optimization preserves the prior GoAI results.

## Verification

The comparison checks the full serialized forest and held-out
predictions byte for byte against the prior dense build for both
input formats, all eight fixtures, both builds and both worker limits.
The [forest tests](../../../../../classic/forest_csr_test.go) check
the random state and tree structure against the dense builder,
including repeated samples, full postings, minimum leaf counts,
signed zeros, both criteria and both sides of the feature-mask and
node-size thresholds.

| Build | Workers | Go samples | External |
|---|---:|---|---|
| Native | 1 | [log](fp-p1.txt) | [CSV](fp-ext1.csv) |
| Native | 12 | [log](fp-p12.txt) | [CSV](fp-ext12.csv) |
| Pure Go | 1 | [log](fppurego-p1.txt) | [CSV](fppurego-ext1.csv) |
| Pure Go | 12 | [log](fppurego-p12.txt) | [CSV](fppurego-ext12.csv) |

## Reproduction

Run at the repository root with the Python packages above and
threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" 6e7b8c35f
for tag in '' purego;do
 (cd "$tmp/prior" && go test -tags="$tag" -c ./classic -o "$tmp/fpbase$tag.test")
done
git worktree remove "$tmp/prior"
for tag in '' purego;do
 go test -tags="$tag" ./classic -run 'ForestSparse|RandomForestClassifier'
 go test -tags="$tag" -c ./classic -o $tmp/fpnew$tag.test
 for p in 1 12;do
  for phase in base new new base base new;do
   echo $phase
   GOMAXPROCS=$p $tmp/fp$phase$tag.test -test.run '^$' -test.bench '^Benchmark(SparseForest|CSRForest|ForestQueryCSR)$' -test.benchmem -test.benchtime 120ms
  done >$tmp/fp$tag-p$p.txt
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/cart_sparse_compare.py $tmp/fpbase$tag.test $tmp/fpnew$tag.test --forest --workers $p --rounds 3 >$tmp/fp$tag-ext$p.csv
 done
done
for phase in before after after before before after;do
 echo $phase
 binary=$tmp/fpbase.test
 if [ "$phase" = after ];then binary=$tmp/fpnew.test;fi
 GOMAXPROCS=1 "$binary" -test.run '^$' -test.bench '^BenchmarkForestCandidates$' -test.benchmem -test.benchtime 120ms
done >$tmp/fpcandidates.txt
VECLIB_MAXIMUM_THREADS=1 python3 internal/benchcompare/forest_candidates.py $tmp/fpbase.test $tmp/fpnew.test $tmp/fpcandidates.txt --workers 1 >$tmp/fpcandidates.csv
```
