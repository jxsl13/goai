# Gradient boosting on Apple M2 Pro

Go 1.27.5 darwin/arm64, scikit-learn 1.9.0, NumPy 2.5.1, LightGBM 4.7.0
and XGBoost 3.5.0. All runs used the same shared 12-core machine.

## What changed

Histogram training can encode the feature offset in the existing
16-bit bin index when the complete histogram has at most 65,536
entries. The full-sample root restores its original counts before
summing residuals in sample order. Shuffled and subsampled rounds
count their samples separately. Feature workers use disjoint bins.
Wide split scans reduce worker results in feature order to preserve
ties.

The split scan uses a conservative comparison of squared quantities to
avoid divisions on weaker candidates. Close candidates and extreme
gains retain the original divisions. A test compares serial and parallel
scans with exhaustive search over 1024 trials. Classification fits can
measure log loss while the next tree grows, then wait for both before
updating the scores. ARM64 prediction evaluates four rows together
for packed depth-three trees.

## Workloads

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
The paired runs use three interleaved samples per build with 180 ms
targets. Timings and allocations are native 12-worker medians. Ratios
divide the median at 08b18b627 by the new median at matching worker
limits and build tags. Large cases may run once per sample.

## Findings

At 12 workers the 20,000-row histogram classification fit fell from
48.494 to 29.845 ms. Allocations fell from 1686 to 1110 per fit.
The 80,000-row case improved from 176.064 to 108.980 ms. The packed
regressor prediction benchmark improved from 0.610 to 0.272 ms. The
20,000-row exact classifier fit improved from 91.556 to 71.612 ms,
with 152 additional allocations per fit.

The two binary snapshots matched the previous build byte for byte
within native and pure-Go builds at one and 12 workers. The original
snapshot covers 90 models. The additional snapshot covers 12 histogram
models, with training losses, probabilities and regression predictions
on the six cases above. All eight held-out output files also matched
across revisions, covering 65,536 labels and regression predictions.

GoAI's histogram fit and prediction medians were lower than all of the
tested reference medians on the held-out workload. The classification
accuracy gap remains. GoAI achieved 88.43% versus 91.36% to 91.54% for
the reference histogram classifiers. GoAI's regression R² was 0.9294,
compared with 0.9338 for scikit-learn and 0.9263 to 0.9268 for the other
libraries. The models differ in split selection and leaf updates.

## Paired Go benchmarks

| Case | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op | Old allocs | New allocs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GBMHist_exact_20k | 91.556 | 71.612 | 0.94× | 1.28× | 1.01× | 1.20× | 13173312 | 13175872 | 1696 | 1848 |
| GBMHist_hist_20k | 48.494 | 29.845 | 1.13× | 1.62× | 1.13× | 1.59× | 12074152 | 12046040 | 1686 | 1110 |
| GBMHist_hist_80k | 176.064 | 108.980 | 1.16× | 1.62× | 1.03× | 1.68× | 39944120 | 39880952 | 2601 | 1268 |
| GBMPredictBatch | 0.610 | 0.272 | 2.65× | 2.24× | 0.92× | 1.01× | 65685 | 65681 | 3 | 3 |
| deep/classify | 31.316 | 23.799 | 1.18× | 1.32× | 0.93× | 1.26× | 1149672 | 1150668 | 6345 | 6399 |
| deep/regress | 25.835 | 22.245 | 1.17× | 1.16× | 0.78× | 1.11× | 1102134 | 1102164 | 6036 | 6036 |
| heldout/classify | 18.545 | 11.725 | 1.20× | 1.58× | 0.97× | 1.53× | 1111192 | 1112203 | 865 | 919 |
| heldout/regress | 13.200 | 10.187 | 1.29× | 1.30× | 1.32× | 1.25× | 1078411 | 1078439 | 864 | 864 |
| large/classify | 61.489 | 37.956 | 1.13× | 1.62× | 1.12× | 1.58× | 12142808 | 12051840 | 2118 | 1176 |
| large/regress | 33.899 | 30.675 | 1.18× | 1.11× | 1.18× | 1.06× | 11917018 | 11881357 | 1690 | 1054 |
| manybins/classify | 74.395 | 41.018 | 1.50× | 1.81× | 1.42× | 1.79× | 5598664 | 5578427 | 2072 | 1825 |
| manybins/regress | 69.424 | 38.682 | 1.44× | 1.79× | 1.46× | 1.79× | 5581709 | 5560306 | 2070 | 1720 |
| small/classify | 1.372 | 1.193 | 1.14× | 1.15× | 1.18× | 1.12× | 125828 | 125990 | 847 | 851 |
| small/regress | 0.939 | 0.759 | 1.28× | 1.24× | 1.03× | 1.19× | 121569 | 121620 | 844 | 844 |
| wide/classify | 47.702 | 35.957 | 1.23× | 1.33× | 1.22× | 1.29× | 4881400 | 4812114 | 3153 | 1977 |
| wide/regress | 40.571 | 33.416 | 1.27× | 1.21× | 0.86× | 1.22× | 4827937 | 4776074 | 2725 | 1829 |

## Single-worker rechecks

Some single-worker samples slowed down in the first run. These are medians of five additional 320 ms samples per build in milliseconds.

| Case | Native old | Native new | Speedup | Pure old | Pure new | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| GBMHist_exact_20k | 188.975 | 188.358 | 1.00× | 188.113 | 188.134 | 1.00× |
| GBMPredictBatch | 3.354 | 1.241 | 2.70× | 3.329 | 3.319 | 1.00× |
| deep/classify | 34.137 | 29.665 | 1.15× | 33.635 | 29.738 | 1.13× |
| deep/regress | 28.602 | 24.401 | 1.17× | 28.055 | 24.543 | 1.14× |
| heldout/classify | 20.297 | 17.227 | 1.18× | 20.324 | 17.198 | 1.18× |
| heldout/regress | 14.600 | 11.496 | 1.27× | 14.485 | 11.451 | 1.26× |
| wide/classify | 73.646 | 61.311 | 1.20× | 73.571 | 60.829 | 1.21× |
| wide/regress | 63.536 | 52.186 | 1.22× | 64.163 | 51.664 | 1.24× |

## Held-out predictions and fits

The comparison uses 4000 training rows and 8192 independent queries with
20 features. Each model trains independently for 100 rounds at depth
three with learning rate 0.1. Histogram runs use 255 bins. The predictor
returns labels or regression values. Quality is classification accuracy
or regression R². A jobs setting of -1 requests all CPUs. The dash
denotes the estimator default. GoAI uses a 12-worker limit. Each entry
is the median of three invocations, each with a warm-up and five samples.
The complete logs also include the unchanged CART and forest controls.

| Model | Library | Jobs | Go fit ms | Ref fit ms | Go predict ms | Ref predict ms | Go quality | Ref quality |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| boost-cls | sklearn | - | 47.486 | 1304.122 | 0.297 | 9.193 | 0.885132 | 0.915649 |
| boost-reg | sklearn | - | 44.699 | 1310.789 | 0.262 | 7.012 | 0.923833 | 0.923858 |
| hist-cls | sklearn | - | 22.100 | 253.510 | 0.343 | 10.115 | 0.884277 | 0.914795 |
| hist-cls | LightGBM | 1 | 22.100 | 36.105 | 0.343 | 8.861 | 0.884277 | 0.913574 |
| hist-cls | LightGBM | -1 | 22.100 | 148.840 | 0.343 | 2.655 | 0.884277 | 0.913574 |
| hist-cls | XGBoost | 1 | 22.100 | 47.092 | 0.343 | 3.235 | 0.884277 | 0.915405 |
| hist-cls | XGBoost | -1 | 22.100 | 76.525 | 0.343 | 0.987 | 0.884277 | 0.915405 |
| hist-reg | sklearn | - | 17.986 | 292.840 | 0.266 | 11.066 | 0.929360 | 0.933812 |
| hist-reg | LightGBM | 1 | 17.986 | 29.644 | 0.266 | 8.510 | 0.929360 | 0.926298 |
| hist-reg | LightGBM | -1 | 17.986 | 132.932 | 0.266 | 2.149 | 0.929360 | 0.926298 |
| hist-reg | XGBoost | 1 | 17.986 | 41.816 | 0.266 | 3.078 | 0.929360 | 0.926771 |
| hist-reg | XGBoost | -1 | 17.986 | 72.447 | 0.266 | 0.758 | 0.929360 | 0.926771 |

## Reproduction

Run at the repository root with scikit-learn, NumPy, LightGBM and
XGBoost installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 08b18b627
cp classic/ensemble_bench_test.go "$tmp/base/classic/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag")
  go test -tags "$tag" -c ./classic -o "$tmp/after$tag"
  for w in 1 12; do
    for phase in before after; do
      prefix="$tmp/$phase$tag-$w"
      ENSEMBLE_SNAPSHOT="$prefix.ens" GBM_SNAPSHOT="$prefix.gbm" GOMAXPROCS=$w \
        "$tmp/$phase$tag" -test.run '^Test(Ensemble|Histogram)Snapshot$'
      cmp "$tmp/before$tag-1.ens" "$prefix.ens"
      cmp "$tmp/before$tag-1.gbm" "$prefix.gbm"
    done
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase$tag" -test.run '^$' -test.benchmem -test.benchtime=180ms \
        -test.bench '^Benchmark(HistogramFit|GBMPredictBatch|GBMHist_exact_20k|GBMHist_hist_20k|GBMHist_hist_80k)$'
    done
  done
  for phase in before after after before before after after before before after; do
    echo "$phase"
    GOMAXPROCS=1 "$tmp/$phase$tag" -test.run '^$' -test.benchmem -test.benchtime=320ms \
      -test.bench '^BenchmarkHistogramFit$/^(deep|wide|heldout)$|^Benchmark(GBMHist_exact_20k|GBMPredictBatch)$'
  done
done
for phase in before after; do
  mkdir "$tmp/$phase-data"
  ENSEMBLE_COMPARE_DIR="$tmp/$phase-data" GOMAXPROCS=12 "$tmp/$phase" -test.run '^TestEnsembleCompare$'
done
diff -qr "$tmp/before-data" "$tmp/after-data"
for rep in 1 2 3; do
  GOMAXPROCS=12 python3 internal/benchcompare/ensemble_compare.py --extra
done
git -C "$tmp/base" restore classic/ensemble_bench_test.go
git worktree remove "$tmp/base"
```
