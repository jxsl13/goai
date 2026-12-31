# Histogram boosting and logistic leaf updates on Apple M2 Pro

Go 1.27.5 darwin/arm64, scikit-learn 1.9.0, NumPy 2.5.1, LightGBM 4.7.0
and XGBoost 3.5.0. Baseline b2f5ddfe1.

## Changes

The histogram partition uses a mask to keep the same sequence of left
swaps. Right-side observations swap with themselves. The final level
needs one array of feature-zero sums in place of a full histogram per
feature. The larger child's totals still use parent-minus-child
subtraction in the original bin order.

[WithGBMNewtonLeaves](../../../../../classic/gbm_newton_test.go) is
an opt-in classifier setting for both exact and histogram trees.
It leaves the split criterion unchanged. For each leaf, the update
is the sum of residuals divided by the sum of p(1-p) on the rows
used to grow the tree. For a binary label and residual r = y − p,
the curvature equals |r|(1 − |r|). This avoids another sigmoid pass.
The update is zero for a zero numerator. It is clipped to ±4 before
the learning rate is applied, limiting the effect of saturated scores.
Different updates change subsequent trees and predicted probabilities.
Regressors ignore the option.

## Measurements

[Paired Go benchmarks](../../../../../classic/ensemble_bench_test.go)
use three interleaved samples per build at a 140 ms target. The time
and allocation columns are native 12-worker medians. Ratios divide old
by new median at matching worker limits and build tags. Pure denotes
purego. All paired controls retain the original mean residual leaves.


The following histogram fits use 50 rounds with seed 17. Both the
classifier and regressor use the same features. The response is a linear
combination of three columns plus an interaction and noise. The binary
target is its sign.

| Case | Rows | Features | Bins | Depth | Sample fraction |
|---|---:|---:|---:|---:|---:|
| small | 512 | 8 | 32 | 3 | 1 |
| heldout | 4000 | 20 | 255 | 3 | 1 |
| large | 20000 | 20 | 256 | 3 | 1 |
| wide | 4096 | 96 | 256 | 3 | 1 |
| deep | 4096 | 20 | 64 | 6 | 0.7 |
| manybins | 2048 | 65 | 1024 | 3 | 1 |

The GBMHist benchmarks use the existing synthetic classification
fixture at 20,000 and 80,000 rows. GBMPredictBatch predicts 8192
held-out rows with 100 depth-three regression trees over 16 features.

## Classification quality at fixed round counts

The [comparison driver](../../../boost_quality.py) measures five fits
and five probability batches after warm-up. It includes estimator
construction and excludes data generation, export and quality checks.
All models receive identical rows with features rounded to float32 and
stored as float64. GoAI uses GOMAXPROCS. The references use matching
thread limits through threadpoolctl, environment variables and the
worker option where available. Actual parallelism depends on the
library and workload.

The synthetic fixture uses the same first 4000 training rows and 8192
held-out observations as the original ensemble comparison. The other
cases use scikit-learn's bundled breast cancer and digit datasets, with
odd digits labeled positive. Their stratified 75/25 splits use seed 17.
These are single splits. Differences on a small query set can reflect
just one prediction. They are benchmark fixtures and do not establish
generalization to other datasets.

All classifiers use depth three and learning rate 0.1. Exact boosting
uses the sorted split search. Histogram fits request 255 bins.
The libraries use their own split, binning, regularization and leaf
rules. Each table reports held-out accuracy at probability ≥0.5
and binary log loss, where lower is better. Comparing 30 to 100 rounds
changes the work done. Equal-round timings isolate that difference.

## Results and limitations

With default leaves at 12 workers, the 20,000-row 50-round histogram
classifier fell from 38.23 to 33.52 ms and regression from 31.79 to
26.39 ms. The 1024-bin classification fixture allocated 4.52 MB
per fit versus 5.58 MB before. The 512-row classifier was nearly
unchanged. Both default snapshot suites matched the baseline byte
for byte across one and 12 workers within each build mode.

On the synthetic histogram fixture at 12 workers, 30 Newton rounds
took 6.66 ms and achieved 89.55% accuracy with log loss 0.278.
The 100-round mean-residual classifier took 18.87 ms and achieved
88.43% accuracy with loss 0.332. This 2.83× timing ratio includes
the smaller tree count. At 100 rounds the Newton fit took 18.49 ms,
with 91.72% accuracy and loss 0.206. The same-round references reached
91.36% to 91.54% accuracy and loss 0.209 to 0.210.

At 100 histogram rounds the Newton update improved digit parity
accuracy from 93.78% to 97.11% and kept accuracy at 97.90% on the
other bundled dataset. Both had lower log loss than the default.
Scikit-learn had slightly lower histogram log loss than GoAI on
both bundled datasets. LightGBM classified one more held-out row
correctly on the breast cancer fixture. The faster convergence on
these inputs does not guarantee that fewer rounds suffice elsewhere.

## Paired Go benchmarks

| Fixture | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op | Old allocs | New allocs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small/classify | 1.1727 | 1.1703 | 0.99× | 1.00× | 1.00× | 1.01× | 125961 | 122136 | 851 | 851 |
| small/regress | 0.7382 | 0.6524 | 1.12× | 1.13× | 1.12× | 1.11× | 121600 | 117796 | 844 | 844 |
| heldout/classify | 11.6120 | 10.1855 | 1.10× | 1.14× | 1.09× | 1.14× | 1112197 | 1032340 | 919 | 919 |
| heldout/regress | 9.7955 | 8.7452 | 1.11× | 1.12× | 1.11× | 1.12× | 1078445 | 998579 | 864 | 864 |
| large/classify | 38.2259 | 33.5211 | 1.14× | 1.14× | 1.14× | 1.14× | 12053944 | 11973064 | 1178 | 1177 |
| large/regress | 31.7868 | 26.3901 | 1.13× | 1.20× | 1.14× | 1.19× | 11881316 | 11801464 | 1055 | 1055 |
| wide/classify | 37.5460 | 35.7945 | 1.03× | 1.05× | 1.03× | 1.05× | 4812184 | 4421056 | 1977 | 1978 |
| wide/regress | 33.4090 | 32.2924 | 1.02× | 1.03× | 1.03× | 1.04× | 4776088 | 4385048 | 1829 | 1830 |
| deep/classify | 23.6086 | 21.8864 | 1.06× | 1.08× | 1.08× | 1.08× | 1150685 | 1130732 | 6399 | 6399 |
| deep/regress | 21.9470 | 20.2436 | 1.05× | 1.08× | 1.09× | 1.08× | 1102165 | 1082200 | 6036 | 6036 |
| manybins/classify | 40.2074 | 38.3991 | 1.02× | 1.05× | 1.01× | 1.04× | 5578436 | 4521712 | 1825 | 1825 |
| manybins/regress | 37.5721 | 35.8694 | 1.01× | 1.05× | 1.02× | 1.02× | 5560276 | 4503524 | 1720 | 1720 |
| GBMHist_exact_20k | 71.1282 | 71.0528 | 0.98× | 1.00× | 1.00× | 0.99× | 13175920 | 13175872 | 1849 | 1849 |
| GBMHist_hist_20k | 28.8844 | 25.5082 | 1.05× | 1.13× | 1.07× | 1.11× | 12046030 | 11966133 | 1110 | 1109 |
| GBMHist_hist_80k | 100.9183 | 92.8249 | 1.07× | 1.09× | 1.09× | 1.12× | 39880896 | 39801040 | 1267 | 1267 |
| GBMPredictBatch | 0.2494 | 0.2502 | 1.02× | 1.00× | 1.01× | 1.11× | 65681 | 65680 | 3 | 3 |

## Classification at a worker limit of 1

| Fixture | Search | Rounds | Library | Fit ms | Probability ms | Accuracy | Log loss |
|---|---|---:|---|---:|---:|---:|---:|
| cancer | boost | 30 | GoAI-mean | 4.57867 | 0.00792 | 97.902% | 0.31234 |
| cancer | boost | 30 | GoAI-newton | 4.60062 | 0.00796 | 97.203% | 0.08633 |
| cancer | boost | 30 | sklearn | 49.96183 | 0.16333 | 97.203% | 0.08383 |
| cancer | boost | 100 | GoAI-mean | 13.56983 | 0.02271 | 97.902% | 0.15314 |
| cancer | boost | 100 | GoAI-newton | 14.04896 | 0.02317 | 97.902% | 0.03672 |
| cancer | boost | 100 | sklearn | 164.87446 | 0.26046 | 97.203% | 0.04144 |
| cancer | hist | 30 | GoAI-mean | 4.28646 | 0.00796 | 97.902% | 0.31276 |
| cancer | hist | 30 | GoAI-newton | 4.18221 | 0.00783 | 97.902% | 0.07388 |
| cancer | hist | 30 | sklearn | 17.35367 | 0.19887 | 97.902% | 0.07328 |
| cancer | hist | 30 | LightGBM | 5.75117 | 0.29354 | 97.902% | 0.08385 |
| cancer | hist | 30 | XGBoost | 12.92617 | 0.10088 | 97.902% | 0.07994 |
| cancer | hist | 100 | GoAI-mean | 11.64837 | 0.02262 | 97.902% | 0.15333 |
| cancer | hist | 100 | GoAI-newton | 11.65375 | 0.02279 | 97.902% | 0.03365 |
| cancer | hist | 100 | sklearn | 44.45638 | 0.53654 | 97.902% | 0.03153 |
| cancer | hist | 100 | LightGBM | 14.99508 | 0.37442 | 98.601% | 0.03963 |
| cancer | hist | 100 | XGBoost | 37.31800 | 0.15692 | 97.902% | 0.03805 |
| digits | boost | 30 | GoAI-mean | 20.31954 | 0.03371 | 90.444% | 0.42139 |
| digits | boost | 30 | GoAI-newton | 20.33863 | 0.02712 | 94.444% | 0.19063 |
| digits | boost | 30 | sklearn | 110.35321 | 0.33167 | 94.444% | 0.19085 |
| digits | boost | 100 | GoAI-mean | 60.71579 | 0.07104 | 93.556% | 0.26062 |
| digits | boost | 100 | GoAI-newton | 60.50750 | 0.07071 | 97.111% | 0.07758 |
| digits | boost | 100 | sklearn | 367.28475 | 0.79117 | 97.111% | 0.07750 |
| digits | hist | 30 | GoAI-mean | 6.73313 | 0.02500 | 90.444% | 0.42098 |
| digits | hist | 30 | GoAI-newton | 6.72554 | 0.02467 | 94.444% | 0.19016 |
| digits | hist | 30 | sklearn | 22.92338 | 0.34596 | 94.000% | 0.18934 |
| digits | hist | 30 | LightGBM | 8.37067 | 0.45679 | 94.000% | 0.19000 |
| digits | hist | 30 | XGBoost | 9.49479 | 0.21671 | 94.000% | 0.20035 |
| digits | hist | 100 | GoAI-mean | 15.42583 | 0.06871 | 93.778% | 0.26016 |
| digits | hist | 100 | GoAI-newton | 14.23221 | 0.06896 | 97.111% | 0.07789 |
| digits | hist | 100 | sklearn | 60.22192 | 0.98717 | 97.111% | 0.07519 |
| digits | hist | 100 | LightGBM | 16.66525 | 0.71146 | 97.111% | 0.07547 |
| digits | hist | 100 | XGBoost | 21.19283 | 0.29829 | 96.889% | 0.08027 |
| synthetic | boost | 30 | GoAI-mean | 22.94233 | 0.43733 | 86.035% | 0.47168 |
| synthetic | boost | 30 | GoAI-newton | 23.72825 | 0.44717 | 89.758% | 0.27655 |
| synthetic | boost | 30 | sklearn | 383.88900 | 3.55779 | 89.771% | 0.27660 |
| synthetic | boost | 100 | GoAI-mean | 73.45613 | 1.22917 | 88.513% | 0.33113 |
| synthetic | boost | 100 | GoAI-newton | 72.19454 | 1.20104 | 91.650% | 0.21008 |
| synthetic | boost | 100 | sklearn | 1282.75296 | 9.21292 | 91.565% | 0.20887 |
| synthetic | hist | 30 | GoAI-mean | 9.10221 | 0.43554 | 86.145% | 0.47203 |
| synthetic | hist | 30 | GoAI-newton | 9.47654 | 0.42383 | 89.551% | 0.27790 |
| synthetic | hist | 30 | sklearn | 23.71875 | 3.24063 | 90.039% | 0.27586 |
| synthetic | hist | 30 | LightGBM | 15.68229 | 2.97525 | 90.076% | 0.27688 |
| synthetic | hist | 30 | XGBoost | 18.11675 | 1.11683 | 89.905% | 0.27782 |
| synthetic | hist | 100 | GoAI-mean | 26.93667 | 1.21379 | 88.428% | 0.33159 |
| synthetic | hist | 100 | GoAI-newton | 24.98829 | 1.22429 | 91.724% | 0.20570 |
| synthetic | hist | 100 | sklearn | 52.92417 | 10.14067 | 91.479% | 0.20859 |
| synthetic | hist | 100 | LightGBM | 34.06850 | 7.90833 | 91.357% | 0.20943 |
| synthetic | hist | 100 | XGBoost | 46.28700 | 3.09008 | 91.541% | 0.20960 |

## Classification at a worker limit of 12

| Fixture | Search | Rounds | Library | Fit ms | Probability ms | Accuracy | Log loss |
|---|---|---:|---|---:|---:|---:|---:|
| cancer | boost | 30 | GoAI-mean | 4.88771 | 0.00867 | 97.902% | 0.31234 |
| cancer | boost | 30 | GoAI-newton | 4.87321 | 0.00833 | 97.203% | 0.08633 |
| cancer | boost | 30 | sklearn | 49.93396 | 0.14758 | 97.203% | 0.08383 |
| cancer | boost | 100 | GoAI-mean | 14.25142 | 0.02063 | 97.902% | 0.15314 |
| cancer | boost | 100 | GoAI-newton | 14.53992 | 0.02125 | 97.902% | 0.03672 |
| cancer | boost | 100 | sklearn | 164.80225 | 0.26021 | 97.203% | 0.04144 |
| cancer | hist | 30 | GoAI-mean | 4.27125 | 0.00896 | 97.902% | 0.31276 |
| cancer | hist | 30 | GoAI-newton | 4.19800 | 0.00792 | 97.902% | 0.07388 |
| cancer | hist | 30 | sklearn | 44.19971 | 0.88850 | 97.902% | 0.07328 |
| cancer | hist | 30 | LightGBM | 35.12808 | 0.36454 | 97.902% | 0.08385 |
| cancer | hist | 30 | XGBoost | 20.57633 | 0.17979 | 97.902% | 0.07994 |
| cancer | hist | 100 | GoAI-mean | 12.00292 | 0.02283 | 97.902% | 0.15333 |
| cancer | hist | 100 | GoAI-newton | 11.92329 | 0.02242 | 97.902% | 0.03365 |
| cancer | hist | 100 | sklearn | 121.87438 | 2.68746 | 97.902% | 0.03153 |
| cancer | hist | 100 | LightGBM | 110.02312 | 0.39875 | 98.601% | 0.03963 |
| cancer | hist | 100 | XGBoost | 60.43304 | 0.24333 | 97.902% | 0.03805 |
| digits | boost | 30 | GoAI-mean | 15.52838 | 0.03533 | 90.444% | 0.42139 |
| digits | boost | 30 | GoAI-newton | 15.85654 | 0.03279 | 94.444% | 0.19063 |
| digits | boost | 30 | sklearn | 110.85596 | 0.35275 | 94.444% | 0.19085 |
| digits | boost | 100 | GoAI-mean | 44.98833 | 0.04596 | 93.556% | 0.26062 |
| digits | boost | 100 | GoAI-newton | 43.63842 | 0.05121 | 97.111% | 0.07758 |
| digits | boost | 100 | sklearn | 371.84650 | 0.80296 | 97.111% | 0.07750 |
| digits | hist | 30 | GoAI-mean | 5.38525 | 0.02654 | 90.444% | 0.42098 |
| digits | hist | 30 | GoAI-newton | 5.36583 | 0.02642 | 94.444% | 0.19016 |
| digits | hist | 30 | sklearn | 47.50796 | 0.84029 | 94.000% | 0.18934 |
| digits | hist | 30 | LightGBM | 45.91292 | 0.41171 | 94.000% | 0.19000 |
| digits | hist | 30 | XGBoost | 16.42092 | 0.25617 | 94.000% | 0.20035 |
| digits | hist | 100 | GoAI-mean | 13.96492 | 0.04550 | 93.778% | 0.26016 |
| digits | hist | 100 | GoAI-newton | 13.02325 | 0.04550 | 97.111% | 0.07789 |
| digits | hist | 100 | sklearn | 120.68246 | 2.92588 | 97.111% | 0.07519 |
| digits | hist | 100 | LightGBM | 144.82658 | 0.58933 | 97.111% | 0.07547 |
| digits | hist | 100 | XGBoost | 48.04879 | 0.27771 | 96.889% | 0.08027 |
| synthetic | boost | 30 | GoAI-mean | 15.96892 | 0.19792 | 86.035% | 0.47168 |
| synthetic | boost | 30 | GoAI-newton | 15.76900 | 0.18479 | 89.758% | 0.27655 |
| synthetic | boost | 30 | sklearn | 391.15875 | 3.58842 | 89.771% | 0.27660 |
| synthetic | boost | 100 | GoAI-mean | 46.51087 | 0.34837 | 88.513% | 0.33113 |
| synthetic | boost | 100 | GoAI-newton | 46.39858 | 0.32283 | 91.650% | 0.21008 |
| synthetic | boost | 100 | sklearn | 1294.96754 | 9.28754 | 91.565% | 0.20887 |
| synthetic | hist | 30 | GoAI-mean | 6.72588 | 0.18871 | 86.145% | 0.47203 |
| synthetic | hist | 30 | GoAI-newton | 6.65796 | 0.18892 | 89.551% | 0.27790 |
| synthetic | hist | 30 | sklearn | 49.19463 | 2.15475 | 90.039% | 0.27586 |
| synthetic | hist | 30 | LightGBM | 42.30475 | 1.04867 | 90.076% | 0.27688 |
| synthetic | hist | 30 | XGBoost | 23.95817 | 0.46617 | 89.905% | 0.27782 |
| synthetic | hist | 100 | GoAI-mean | 18.86842 | 0.39975 | 88.428% | 0.33159 |
| synthetic | hist | 100 | GoAI-newton | 18.49096 | 0.39450 | 91.724% | 0.20570 |
| synthetic | hist | 100 | sklearn | 123.89375 | 5.90296 | 91.479% | 0.20859 |
| synthetic | hist | 100 | LightGBM | 129.32600 | 2.01967 | 91.357% | 0.20943 |
| synthetic | hist | 100 | XGBoost | 71.29854 | 0.77638 | 91.541% | 0.20960 |

## Reproduction

Run at the repository root with scikit-learn, NumPy, threadpoolctl,
LightGBM and XGBoost installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" b2f5ddfe1
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
done
for tag in '' purego;do
 go test -tags "$tag" -c ./classic -o $tmp/after$tag.test
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w ENSEMBLE_SNAPSHOT=$tmp/$phase$tag-$w.ens GBM_SNAPSHOT=$tmp/$phase$tag-$w.gbm $tmp/$phase$tag.test -test.run '^Test(Ensemble|Histogram)Snapshot$'
   cmp $tmp/before$tag-1.ens $tmp/$phase$tag-$w.ens
   cmp $tmp/before$tag-1.gbm $tmp/$phase$tag-$w.gbm
  done
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^Benchmark(HistogramFit|GBMHist_exact_20k|GBMHist_hist_20k|GBMHist_hist_80k|GBMPredictBatch)$' -test.benchmem -test.benchtime=140ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 OMP_NUM_THREADS=$w VECLIB_MAXIMUM_THREADS=$w python3 -B internal/benchcompare/boost_quality.py $tmp/after.test --extra --workers "$w" >$tmp/quality-$w.csv
done
git worktree remove "$tmp/base"
```
