# Histogram gradient boosting with discrete features

Apple M2 Pro, darwin/arm64, Go 1.27.5, NumPy 2.5.1, scikit-learn
1.9.0, LightGBM 4.7.0 and XGBoost 3.5.0. The [fixtures](../../../../../classic/gbm_discrete_workload_test.go)
reserve 512 additional rows each for evaluation. All features are
independent. The response is the sum of six differences of adjacent
features divided by the feature range (one for the Gaussian control),
plus independent Gaussian noise with standard deviation 0.15. Positive
responses form class one.

| Case | Training rows | Features | Distribution |
|---|---:|---:|---|
| flags | 4096 | 64 | Bernoulli 1/2 |
| odd | 2051 | 127 | Bernoulli 1/4 |
| sparse | 2048 | 512 | Bernoulli 1/32 |
| dense | 2048 | 256 | Bernoulli 1/2 |
| ordinal | 4096 | 64 | Uniform integers 0–7 |
| bytes | 4096 | 64 | Uniform integers 0–255 |
| continuous | 4096 | 64 | Standard normal |

## Paired fits

For each eligible feature, cumulative counts recover the original
quantile ranks. A threshold at the maximum cannot produce two children.
If all columns qualify, each level allocates only the largest required
bin count per column. On ARM64, two-bin histograms can accumulate 16
columns together, preserving the original addition order in both bins.
Integer counters restart after 65535 observations while the floating
point sums continue. Portable builds retain the scalar histogram loop.

Times and bytes per fit are native medians across three interleaved
140 ms samples per revision. Speedups compare ced3a2dcc to the updated
build at the same worker limit and build tags. Logs cover [native one](paired-1.txt),
[native twelve](paired-12.txt), [pure Go one](pairedpurego-1.txt)
and [pure Go twelve](pairedpurego-12.txt).

| Case | Workers | Before ms | After ms | Speedup | Pure Go speedup | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| flags/cls | 1 | 19.141 | 6.676 | 2.87× | 1.72× | 1835752 | 760290 |
| flags/reg | 1 | 17.108 | 4.737 | 3.61× | 1.87× | 1802754 | 727288 |
| odd/cls | 1 | 15.994 | 5.116 | 3.13× | 2.09× | 2594792 | 682264 |
| odd/reg | 1 | 14.946 | 4.107 | 3.64× | 2.28× | 2576131 | 663601 |
| sparse/cls | 1 | 55.373 | 12.059 | 4.59× | 3.07× | 9637544 | 2293088 |
| sparse/reg | 1 | 54.059 | 11.077 | 4.88× | 3.20× | 9621314 | 2276857 |
| dense/cls | 1 | 32.769 | 9.541 | 3.43× | 2.10× | 4937064 | 1212705 |
| dense/reg | 1 | 31.691 | 8.512 | 3.72× | 2.15× | 4920449 | 1196232 |
| ordinal/cls | 1 | 17.766 | 9.934 | 1.79× | 1.71× | 1835752 | 781201 |
| ordinal/reg | 1 | 15.436 | 8.032 | 1.92× | 1.88× | 1802752 | 748200 |
| bytes/cls | 1 | 22.441 | 15.637 | 1.44× | 1.44× | 1835752 | 1622864 |
| bytes/reg | 1 | 20.400 | 13.724 | 1.49× | 1.50× | 1802753 | 1589865 |
| continuous/cls | 1 | 19.374 | 19.344 | 1.00× | 1.00× | 1835752 | 1835856 |
| continuous/reg | 1 | 17.166 | 17.127 | 1.00× | 0.99× | 1802752 | 1802856 |
| flags/cls | 12 | 8.564 | 4.213 | 2.03× | 1.16× | 2987394 | 761854 |
| flags/reg | 12 | 8.243 | 3.999 | 2.06× | 1.15× | 2951629 | 727706 |
| odd/cls | 12 | 6.356 | 3.468 | 1.83× | 1.26× | 3150492 | 683071 |
| odd/reg | 12 | 6.184 | 3.138 | 1.97× | 1.28× | 3131057 | 664016 |
| sparse/cls | 12 | 11.685 | 5.454 | 2.14× | 1.60× | 10541428 | 2294096 |
| sparse/reg | 12 | 11.196 | 5.114 | 2.19× | 1.61× | 10524426 | 2277284 |
| dense/cls | 12 | 11.171 | 5.925 | 1.89× | 1.21× | 5843520 | 1214028 |
| dense/reg | 12 | 11.030 | 5.830 | 1.89× | 1.19× | 5826360 | 1197226 |
| ordinal/cls | 12 | 7.941 | 6.820 | 1.16× | 1.16× | 2985360 | 783911 |
| ordinal/reg | 12 | 7.623 | 6.496 | 1.17× | 1.17× | 2951597 | 750150 |
| bytes/cls | 12 | 13.114 | 12.016 | 1.09× | 1.09× | 2985369 | 1625574 |
| bytes/reg | 12 | 12.989 | 11.786 | 1.10× | 1.10× | 2951585 | 1591824 |
| continuous/cls | 12 | 13.126 | 13.066 | 1.00× | 1.00× | 2985350 | 2985478 |
| continuous/reg | 12 | 12.537 | 12.483 | 1.00× | 1.01× | 2951613 | 2951680 |

## External fit comparisons

The [driver](../../../discrete_gbm_compare.py) times estimator construction
and fitting on the same dense float64 rows. Each estimator uses 24 rounds,
depth three, learning rate 0.1 and a 255-bin limit. GoAI classification
uses Newton leaves. Libraries differ in their thresholds, regularization,
split criteria and minimum child weights. Timing comparisons therefore
include held-out accuracy for cls and R² for reg. Higher scores are better.

GoAI times are medians over five 100 ms samples. Python times use five
calls after warm-up. GOMAXPROCS, OMP_NUM_THREADS, VECLIB_MAXIMUM_THREADS,
threadpoolctl and estimator job counts set worker limits. The ratio
divides the fastest reference time by GoAI time. See [serial](compare-1.csv)
and [parallel](compare-12.csv) for the model and loss digests.

| Case | Workers | GoAI ms | sklearn ms | LightGBM ms | XGBoost ms | Ratio | GoAI score | sklearn score | LightGBM score | XGBoost score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bytes/cls | 1 | 15.661 | 57.062 | 37.852 | 45.526 | 2.42× | 0.8242 | 0.8262 | 0.8242 | 0.8145 |
| bytes/reg | 1 | 13.739 | 55.644 | 38.052 | 44.529 | 2.77× | 0.5645 | 0.5645 | 0.5619 | 0.5687 |
| continuous/cls | 1 | 19.349 | 56.593 | 41.454 | 48.875 | 2.14× | 0.8105 | 0.8281 | 0.8262 | 0.8184 |
| continuous/reg | 1 | 17.128 | 55.129 | 41.510 | 47.837 | 2.42× | 0.4986 | 0.4986 | 0.4937 | 0.5063 |
| dense/cls | 1 | 9.742 | 102.603 | 27.388 | 25.943 | 2.66× | 0.8398 | 0.8438 | 0.8438 | 0.8223 |
| dense/reg | 1 | 8.692 | 103.080 | 26.640 | 25.882 | 2.98× | 0.6894 | 0.6894 | 0.6894 | 0.6880 |
| flags/cls | 1 | 7.060 | 50.743 | 15.919 | 14.350 | 2.03× | 0.8730 | 0.8574 | 0.8574 | 0.8672 |
| flags/reg | 1 | 5.015 | 50.114 | 14.834 | 13.803 | 2.75× | 0.7100 | 0.7100 | 0.7100 | 0.7153 |
| odd/cls | 1 | 5.258 | 47.678 | 12.354 | 12.153 | 2.31× | 0.8652 | 0.8574 | 0.8574 | 0.8594 |
| odd/reg | 1 | 4.221 | 47.416 | 11.668 | 11.760 | 2.76× | 0.7159 | 0.7159 | 0.7159 | 0.7139 |
| ordinal/cls | 1 | 9.950 | 29.850 | 21.148 | 17.498 | 1.76× | 0.8555 | 0.8496 | 0.8496 | 0.8555 |
| ordinal/reg | 1 | 8.029 | 28.436 | 20.190 | 16.617 | 2.07× | 0.5618 | 0.5618 | 0.5618 | 0.5551 |
| sparse/cls | 1 | 12.292 | 145.806 | 20.279 | 33.616 | 1.65× | 0.6348 | 0.6348 | 0.6348 | 0.6504 |
| sparse/reg | 1 | 11.355 | 145.686 | 19.791 | 33.019 | 1.74× | 0.6508 | 0.6504 | 0.6504 | 0.6508 |
| bytes/cls | 12 | 12.100 | 60.113 | 40.048 | 28.368 | 2.34× | 0.8242 | 0.8262 | 0.8242 | 0.8145 |
| bytes/reg | 12 | 11.834 | 59.777 | 42.357 | 27.778 | 2.35× | 0.5645 | 0.5645 | 0.5619 | 0.5687 |
| continuous/cls | 12 | 13.064 | 60.664 | 41.288 | 28.611 | 2.19× | 0.8105 | 0.8281 | 0.8262 | 0.8184 |
| continuous/reg | 12 | 12.502 | 59.926 | 41.599 | 28.469 | 2.28× | 0.4986 | 0.4986 | 0.4937 | 0.5063 |
| dense/cls | 12 | 5.943 | 83.473 | 45.533 | 20.534 | 3.45× | 0.8398 | 0.8438 | 0.8438 | 0.8223 |
| dense/reg | 12 | 5.794 | 83.198 | 44.815 | 20.050 | 3.46× | 0.6894 | 0.6894 | 0.6894 | 0.6880 |
| flags/cls | 12 | 4.214 | 43.180 | 39.708 | 16.436 | 3.90× | 0.8730 | 0.8574 | 0.8574 | 0.8672 |
| flags/reg | 12 | 4.005 | 43.742 | 42.089 | 16.260 | 4.06× | 0.7100 | 0.7100 | 0.7100 | 0.7153 |
| odd/cls | 12 | 3.463 | 61.336 | 50.711 | 15.558 | 4.49× | 0.8652 | 0.8574 | 0.8574 | 0.8594 |
| odd/reg | 12 | 3.137 | 62.166 | 49.759 | 15.291 | 4.87× | 0.7159 | 0.7159 | 0.7159 | 0.7139 |
| ordinal/cls | 12 | 6.851 | 42.879 | 42.726 | 16.297 | 2.38× | 0.8555 | 0.8496 | 0.8496 | 0.8555 |
| ordinal/reg | 12 | 6.522 | 40.646 | 43.027 | 17.136 | 2.63× | 0.5618 | 0.5618 | 0.5618 | 0.5551 |
| sparse/cls | 12 | 5.279 | 144.065 | 90.612 | 18.646 | 3.53× | 0.6348 | 0.6348 | 0.6348 | 0.6504 |
| sparse/reg | 12 | 5.116 | 144.523 | 90.364 | 18.090 | 3.54× | 0.6508 | 0.6504 | 0.6504 | 0.6508 |

## Checks and limitations

All fourteen GoAI fits matched the baseline byte for byte on exported
predictions, tree and training-loss digests for both worker limits and
both builds. The continuous control's paired time was nearly unchanged.
On sparse regression, one-worker allocations dropped from 9.62 MB to
2.28 MB. The sparse classifier was faster than all three references
but scored 63.48% versus XGBoost's 65.04%. GoAI led on flags classification
at 87.30% versus the next highest score of 86.72%. These results cover
small synthetic datasets with dense storage.

## Reproduction

Run at repository root with the Python libraries above and threadpoolctl installed.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" ced3a2dcc
cp classic/gbm_discrete_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o "$tmp/after$tag.test"
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_DISCRETE_GBM=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportDiscreteGBM$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkDiscreteGBM$' -test.benchmem -test.benchtime=140ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 OMP_NUM_THREADS=$w VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/discrete_gbm_compare.py $tmp/after.test --workers "$w" >$tmp/compare-$w.csv
done
rm "$tmp/base/classic/gbm_discrete_workload_test.go"
git worktree remove "$tmp/base"
```
