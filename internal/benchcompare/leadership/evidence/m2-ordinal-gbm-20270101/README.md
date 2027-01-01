# Exact boosting with ordinal features

Apple M2 Pro, darwin/arm64, Go 1.27.5, NumPy 2.5.1, scikit-learn
1.9.0, LightGBM 4.7.0 and XGBoost 3.5.0. The [fixtures](../../../../../classic/gbm_discrete_workload_test.go)
use the [previous target and feature distributions](../m2-discrete-gbm-20270101/README.md)
plus four uniform integer cases. Each fit uses 24 trees of depth three,
learning rate 0.1 and 512 separate evaluation rows. GoAI uses exact
midpoints and Newton leaves for classification.

| Ordinal case | Training rows | Features | Levels |
|---|---:|---:|---:|
| ternary | 8192 | 32 | 3 |
| ratings | 8193 | 127 | 5 |
| ordinal | 4096 | 64 | 8 |
| levels | 4096 | 96 | 32 |
| palette | 2048 | 128 | 64 |
| bytes | 4096 | 64 | 256 |

## Method

The exact grower compresses byte-valued inputs to consecutive ranks.
For each split it builds the smaller child's histogram and subtracts
it from the parent for the larger child. The histogram estimates bound
each feature's possible gain. The grower evaluates the most promising
feature in the original stable sample order, then repeats the ordered
calculation for every feature that could still win or tie. Thresholds
use adjacent original values present in the node, including gaps.
Node totals and leaf updates keep the first feature's order.

The path runs after the two-value check. It requires 512 through
2²⁴ samples, at least 16 features, at most eight levels of tree depth
and no more than 65536 feature and rank combinations. Negative zero,
nonintegral values and features outside 0–255 use the existing sorted
path. Extreme residuals disable screening.

## Paired fit timings

Times and allocated bytes are native medians of three interleaved
100 ms samples. Ratios divide the median at 72fa537f5 by the new
median for the same worker limit and build tags. Logs cover
[native one](paired-1.txt), [native twelve](paired-12.txt),
[pure Go one](pairedpurego-1.txt) and [pure Go twelve](pairedpurego-12.txt).

| Case | Workers | Before ms | After ms | Speedup | Pure Go speedup | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| flags/cls | 1 | 9.641 | 9.341 | 1.03× | 0.99× | 831920 | 831920 |
| flags/reg | 1 | 7.505 | 7.312 | 1.03× | 0.99× | 798938 | 798938 |
| odd/cls | 1 | 8.408 | 8.058 | 1.04× | 1.00× | 719664 | 719664 |
| odd/reg | 1 | 7.255 | 6.982 | 1.04× | 1.00× | 701017 | 701018 |
| sparse/cls | 1 | 20.867 | 19.979 | 1.04× | 1.00× | 2307056 | 2307056 |
| sparse/reg | 1 | 18.953 | 19.597 | 0.97× | 1.00× | 2290842 | 2290842 |
| dense/cls | 1 | 13.693 | 13.735 | 1.00× | 1.00× | 1239936 | 1239936 |
| dense/reg | 1 | 13.036 | 12.697 | 1.03× | 1.00× | 1223482 | 1223482 |
| ordinal/cls | 1 | 45.844 | 10.908 | 4.20× | 4.25× | 6660728 | 886721 |
| ordinal/reg | 1 | 43.497 | 9.132 | 4.76× | 4.97× | 6627752 | 853736 |
| ternary/cls | 1 | 48.628 | 15.376 | 3.16× | 3.30× | 6994776 | 1168641 |
| ternary/reg | 1 | 44.435 | 11.238 | 3.95× | 4.13× | 6929032 | 1102888 |
| ratings/cls | 1 | 179.760 | 33.647 | 5.34× | 5.39× | 25786040 | 2838722 |
| ratings/reg | 1 | 174.137 | 29.769 | 5.85× | 5.89× | 25712104 | 2764776 |
| levels/cls | 1 | 71.014 | 15.183 | 4.68× | 4.77× | 9808280 | 1273281 |
| levels/reg | 1 | 68.701 | 13.138 | 5.23× | 5.34× | 9775304 | 1240296 |
| palette/cls | 1 | 56.553 | 13.122 | 4.31× | 4.34× | 6495672 | 1106626 |
| palette/reg | 1 | 55.430 | 12.264 | 4.52× | 4.59× | 6479080 | 1090024 |
| bytes/cls | 1 | 69.862 | 20.103 | 3.48× | 3.45× | 6660728 | 1652545 |
| bytes/reg | 1 | 67.796 | 18.317 | 3.70× | 3.68× | 6627752 | 1619560 |
| continuous/cls | 1 | 41.685 | 41.637 | 1.00× | 0.99× | 6660728 | 6660728 |
| continuous/reg | 1 | 39.971 | 39.743 | 1.01× | 1.00× | 6627752 | 6627746 |
| flags/cls | 12 | 7.539 | 7.643 | 0.99× | 0.99× | 833446 | 833482 |
| flags/reg | 12 | 7.136 | 7.334 | 0.97× | 0.99× | 799728 | 799725 |
| odd/cls | 12 | 6.160 | 6.201 | 0.99× | 0.99× | 721215 | 721233 |
| odd/reg | 12 | 5.951 | 6.002 | 0.99× | 0.99× | 702194 | 702186 |
| sparse/cls | 12 | 9.436 | 9.582 | 0.98× | 0.99× | 2309052 | 2309046 |
| sparse/reg | 12 | 9.312 | 9.449 | 0.99× | 1.00× | 2291998 | 2291998 |
| dense/cls | 12 | 10.608 | 10.720 | 0.99× | 1.02× | 1242244 | 1242233 |
| dense/reg | 12 | 10.350 | 10.651 | 0.97× | 1.01× | 1225460 | 1225436 |
| ordinal/cls | 12 | 17.919 | 8.796 | 2.04× | 1.98× | 7728449 | 889433 |
| ordinal/reg | 12 | 17.427 | 8.495 | 2.05× | 2.01× | 7694460 | 855672 |
| ternary/cls | 12 | 19.470 | 11.744 | 1.66× | 1.69× | 9110370 | 1170953 |
| ternary/reg | 12 | 18.968 | 10.861 | 1.75× | 1.72× | 9043314 | 1104820 |
| ratings/cls | 12 | 45.418 | 21.280 | 2.13× | 2.17× | 29049706 | 2850166 |
| ratings/reg | 12 | 43.730 | 20.413 | 2.14× | 2.22× | 28973229 | 2772481 |
| levels/cls | 12 | 23.373 | 11.873 | 1.97× | 1.92× | 11267963 | 1277956 |
| levels/reg | 12 | 22.722 | 11.691 | 1.94× | 1.89× | 11234177 | 1243668 |
| palette/cls | 12 | 20.011 | 11.514 | 1.74× | 1.78× | 7037931 | 1122975 |
| palette/reg | 12 | 19.446 | 11.481 | 1.69× | 1.82× | 7020477 | 1105421 |
| bytes/cls | 12 | 23.092 | 16.446 | 1.40× | 1.42× | 7727310 | 1668714 |
| bytes/reg | 12 | 22.146 | 16.323 | 1.36× | 1.35× | 7693540 | 1634936 |
| continuous/cls | 12 | 17.419 | 17.698 | 0.98× | 1.00× | 7727522 | 7727376 |
| continuous/reg | 12 | 16.974 | 17.330 | 0.98× | 0.99× | 7693533 | 7693482 |

## External fit timings

The [driver](../../../discrete_gbm_compare.py) measures five 100 ms
Go samples and five Python calls after warm-up, including estimator
construction and fitting on identical dense float64 arrays. Worker
limits use GOMAXPROCS, OMP_NUM_THREADS, VECLIB_MAXIMUM_THREADS,
threadpoolctl and estimator job counts where available. Scikit-learn
GradientBoosting is serial. The first two controls use exact splitting.
The last three controls use histogram algorithms with 255 bins.
The ratio divides the fastest of all five reference times by GoAI time.
See [serial](compare-1.csv) and [parallel](compare-12.csv) for the model
and training-loss digests.

| Case | Workers | GoAI ms | sklearn exact ms | XGBoost exact ms | sklearn hist ms | LightGBM ms | XGBoost hist ms | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bytes/cls | 1 | 20.612 | 742.600 | 129.684 | 56.837 | 37.851 | 45.349 | 1.84× |
| bytes/reg | 1 | 18.843 | 761.380 | 125.654 | 59.113 | 39.971 | 47.456 | 2.12× |
| continuous/cls | 1 | 41.651 | 972.185 | 232.746 | 61.323 | 44.174 | 52.098 | 1.06× |
| continuous/reg | 1 | 39.713 | 950.602 | 237.330 | 55.174 | 41.258 | 48.416 | 1.04× |
| dense/cls | 1 | 14.086 | 308.671 | 161.464 | 110.351 | 28.063 | 27.014 | 1.92× |
| dense/reg | 1 | 13.011 | 294.500 | 158.345 | 110.388 | 27.215 | 26.405 | 2.03× |
| flags/cls | 1 | 9.552 | 156.429 | 81.090 | 52.696 | 15.870 | 14.465 | 1.51× |
| flags/reg | 1 | 7.493 | 153.330 | 81.617 | 50.727 | 15.659 | 14.193 | 1.89× |
| levels/cls | 1 | 15.423 | 701.012 | 128.824 | 47.629 | 34.495 | 31.195 | 2.02× |
| levels/reg | 1 | 13.126 | 716.270 | 128.608 | 46.651 | 34.183 | 31.518 | 2.40× |
| odd/cls | 1 | 8.284 | 96.576 | 82.190 | 47.956 | 12.393 | 12.445 | 1.50× |
| odd/reg | 1 | 7.191 | 92.179 | 81.743 | 47.321 | 11.650 | 11.748 | 1.62× |
| ordinal/cls | 1 | 10.930 | 314.112 | 83.163 | 29.863 | 21.156 | 17.622 | 1.61× |
| ordinal/reg | 1 | 8.948 | 316.700 | 83.590 | 28.490 | 20.122 | 17.007 | 1.90× |
| palette/cls | 1 | 13.320 | 556.831 | 98.897 | 44.443 | 30.051 | 31.538 | 2.26× |
| palette/reg | 1 | 12.303 | 562.655 | 98.347 | 42.113 | 28.746 | 30.921 | 2.34× |
| ratings/cls | 1 | 34.243 | 1004.566 | 306.871 | 105.530 | 87.089 | 57.378 | 1.68× |
| ratings/reg | 1 | 30.338 | 1067.887 | 330.897 | 103.815 | 88.048 | 57.557 | 1.90× |
| sparse/cls | 1 | 20.467 | 168.741 | 353.747 | 156.410 | 20.343 | 33.307 | 0.99× |
| sparse/reg | 1 | 19.493 | 160.304 | 346.712 | 150.007 | 19.657 | 33.121 | 1.01× |
| ternary/cls | 1 | 14.935 | 211.170 | 85.558 | 35.182 | 21.530 | 14.990 | 1.00× |
| ternary/reg | 1 | 11.180 | 202.027 | 84.160 | 33.437 | 19.596 | 13.316 | 1.19× |
| bytes/cls | 12 | 20.749 | 746.005 | 45.776 | 77.784 | 40.427 | 28.818 | 1.39× |
| bytes/reg | 12 | 17.114 | 730.283 | 43.086 | 81.200 | 42.117 | 28.585 | 1.67× |
| continuous/cls | 12 | 19.629 | 957.477 | 56.288 | 81.306 | 44.007 | 31.046 | 1.58× |
| continuous/reg | 12 | 20.350 | 957.798 | 75.378 | 59.659 | 41.704 | 28.834 | 1.42× |
| dense/cls | 12 | 10.740 | 294.187 | 45.525 | 142.761 | 53.272 | 20.749 | 1.93× |
| dense/reg | 12 | 10.507 | 290.286 | 47.601 | 83.670 | 45.663 | 20.349 | 1.94× |
| flags/cls | 12 | 7.612 | 159.291 | 39.987 | 78.135 | 41.410 | 17.715 | 2.33× |
| flags/reg | 12 | 7.232 | 150.857 | 36.784 | 41.853 | 42.569 | 16.284 | 2.25× |
| levels/cls | 12 | 12.440 | 700.216 | 43.540 | 60.924 | 40.361 | 23.107 | 1.86× |
| levels/reg | 12 | 12.090 | 694.258 | 43.357 | 59.180 | 42.159 | 22.540 | 1.86× |
| odd/cls | 12 | 6.209 | 96.452 | 37.919 | 60.276 | 50.248 | 15.826 | 2.55× |
| odd/reg | 12 | 5.986 | 92.342 | 37.686 | 64.665 | 49.595 | 15.467 | 2.58× |
| ordinal/cls | 12 | 9.028 | 313.370 | 38.130 | 43.167 | 42.225 | 16.683 | 1.85× |
| ordinal/reg | 12 | 8.685 | 308.462 | 37.079 | 42.336 | 42.981 | 16.344 | 1.88× |
| palette/cls | 12 | 11.559 | 555.611 | 39.892 | 60.025 | 42.948 | 23.422 | 2.03× |
| palette/reg | 12 | 12.404 | 595.260 | 42.307 | 60.001 | 42.938 | 23.063 | 1.86× |
| ratings/cls | 12 | 21.066 | 1018.694 | 63.165 | 88.415 | 58.769 | 26.435 | 1.25× |
| ratings/reg | 12 | 20.449 | 996.778 | 62.457 | 69.904 | 55.251 | 25.872 | 1.27× |
| sparse/cls | 12 | 9.571 | 163.739 | 65.173 | 140.435 | 90.775 | 18.707 | 1.95× |
| sparse/reg | 12 | 9.553 | 160.062 | 66.601 | 141.152 | 90.447 | 18.306 | 1.92× |
| ternary/cls | 12 | 11.572 | 212.203 | 40.993 | 42.288 | 40.368 | 17.659 | 1.53× |
| ternary/reg | 12 | 10.990 | 212.727 | 62.574 | 102.608 | 51.828 | 23.815 | 2.17× |

## Held-out quality

Scores are classification accuracy (cls) and regression R² (reg).
Higher is better. The implementations differ in split criteria, leaf
constraints, regularization and tie handling.

| Case | Workers | GoAI | sklearn exact | XGBoost exact | sklearn hist | LightGBM | XGBoost hist |
|---|---:|---:|---:|---:|---:|---:|---:|
| bytes/cls | 1 | 0.8223 | 0.8223 | 0.8086 | 0.8262 | 0.8242 | 0.8145 |
| bytes/reg | 1 | 0.5694 | 0.5694 | 0.5687 | 0.5645 | 0.5619 | 0.5687 |
| continuous/cls | 1 | 0.8262 | 0.8262 | 0.8223 | 0.8281 | 0.8262 | 0.8184 |
| continuous/reg | 1 | 0.5098 | 0.5098 | 0.5100 | 0.4986 | 0.4937 | 0.5063 |
| dense/cls | 1 | 0.8398 | 0.8398 | 0.8223 | 0.8438 | 0.8438 | 0.8223 |
| dense/reg | 1 | 0.6894 | 0.6894 | 0.6880 | 0.6894 | 0.6894 | 0.6880 |
| flags/cls | 1 | 0.8730 | 0.8730 | 0.8672 | 0.8574 | 0.8574 | 0.8672 |
| flags/reg | 1 | 0.7100 | 0.7100 | 0.7153 | 0.7100 | 0.7100 | 0.7153 |
| levels/cls | 1 | 0.8398 | 0.8398 | 0.8418 | 0.8320 | 0.8320 | 0.8418 |
| levels/reg | 1 | 0.5399 | 0.5399 | 0.5375 | 0.5399 | 0.5399 | 0.5375 |
| odd/cls | 1 | 0.8652 | 0.8652 | 0.8594 | 0.8574 | 0.8574 | 0.8594 |
| odd/reg | 1 | 0.7159 | 0.7159 | 0.7139 | 0.7159 | 0.7159 | 0.7139 |
| ordinal/cls | 1 | 0.8555 | 0.8555 | 0.8555 | 0.8496 | 0.8496 | 0.8555 |
| ordinal/reg | 1 | 0.5618 | 0.5618 | 0.5551 | 0.5618 | 0.5618 | 0.5551 |
| palette/cls | 1 | 0.8184 | 0.8184 | 0.8184 | 0.8359 | 0.8379 | 0.8184 |
| palette/reg | 1 | 0.5531 | 0.5531 | 0.5465 | 0.5531 | 0.5531 | 0.5465 |
| ratings/cls | 1 | 0.8594 | 0.8594 | 0.8594 | 0.8574 | 0.8574 | 0.8594 |
| ratings/reg | 1 | 0.5767 | 0.5767 | 0.5760 | 0.5767 | 0.5767 | 0.5760 |
| sparse/cls | 1 | 0.6348 | 0.6426 | 0.6504 | 0.6348 | 0.6348 | 0.6504 |
| sparse/reg | 1 | 0.6508 | 0.6504 | 0.6508 | 0.6504 | 0.6504 | 0.6508 |
| ternary/cls | 1 | 0.8750 | 0.8750 | 0.8711 | 0.8652 | 0.8652 | 0.8711 |
| ternary/reg | 1 | 0.6056 | 0.6056 | 0.6038 | 0.6056 | 0.6056 | 0.6038 |
| bytes/cls | 12 | 0.8223 | 0.8223 | 0.8086 | 0.8262 | 0.8242 | 0.8145 |
| bytes/reg | 12 | 0.5694 | 0.5694 | 0.5687 | 0.5645 | 0.5619 | 0.5687 |
| continuous/cls | 12 | 0.8262 | 0.8262 | 0.8223 | 0.8281 | 0.8262 | 0.8184 |
| continuous/reg | 12 | 0.5098 | 0.5098 | 0.5100 | 0.4986 | 0.4937 | 0.5063 |
| dense/cls | 12 | 0.8398 | 0.8398 | 0.8223 | 0.8438 | 0.8438 | 0.8223 |
| dense/reg | 12 | 0.6894 | 0.6894 | 0.6880 | 0.6894 | 0.6894 | 0.6880 |
| flags/cls | 12 | 0.8730 | 0.8730 | 0.8672 | 0.8574 | 0.8574 | 0.8672 |
| flags/reg | 12 | 0.7100 | 0.7100 | 0.7153 | 0.7100 | 0.7100 | 0.7153 |
| levels/cls | 12 | 0.8398 | 0.8398 | 0.8418 | 0.8320 | 0.8320 | 0.8418 |
| levels/reg | 12 | 0.5399 | 0.5399 | 0.5375 | 0.5399 | 0.5399 | 0.5375 |
| odd/cls | 12 | 0.8652 | 0.8652 | 0.8594 | 0.8574 | 0.8574 | 0.8594 |
| odd/reg | 12 | 0.7159 | 0.7159 | 0.7139 | 0.7159 | 0.7159 | 0.7139 |
| ordinal/cls | 12 | 0.8555 | 0.8555 | 0.8555 | 0.8496 | 0.8496 | 0.8555 |
| ordinal/reg | 12 | 0.5618 | 0.5618 | 0.5551 | 0.5618 | 0.5618 | 0.5551 |
| palette/cls | 12 | 0.8184 | 0.8184 | 0.8184 | 0.8359 | 0.8379 | 0.8184 |
| palette/reg | 12 | 0.5531 | 0.5531 | 0.5465 | 0.5531 | 0.5531 | 0.5465 |
| ratings/cls | 12 | 0.8594 | 0.8594 | 0.8594 | 0.8574 | 0.8574 | 0.8594 |
| ratings/reg | 12 | 0.5767 | 0.5767 | 0.5760 | 0.5767 | 0.5767 | 0.5760 |
| sparse/cls | 12 | 0.6348 | 0.6426 | 0.6504 | 0.6348 | 0.6348 | 0.6504 |
| sparse/reg | 12 | 0.6508 | 0.6504 | 0.6508 | 0.6504 | 0.6504 | 0.6508 |
| ternary/cls | 12 | 0.8750 | 0.8750 | 0.8711 | 0.8652 | 0.8652 | 0.8711 |
| ternary/reg | 12 | 0.6056 | 0.6056 | 0.6038 | 0.6056 | 0.6056 | 0.6038 |

## Results and limitations

All 22 fits matched 72fa537f5 byte for byte on exported predictions,
tree digests and training-loss digests for native and pure Go at one
and twelve workers. Separate tests check depths through eight, gaps
between levels, duplicate features, partial samples, changing order,
Newton leaves, cancellation and extreme residual scales.

On the six ordinal datasets the native speedups ranged from 3.16×
to 5.85× at one worker and 1.36× to 2.14× at twelve. The ratings
regressor allocated 2.76 MB per fit at one worker, down from 25.71 MB.
Several binary and continuous control timings were up to 3% slower.
The two-value path shares sample selection and workspace setup with
the ordinal grower.

The fastest external control was within 0.4% on the serial ternary
classifier. On serial eight-level regression, GoAI fit in 8.95 ms
versus 17.01 ms for histogram XGBoost. Quality varied by estimator.
The 64-level classifier scored 81.84% in GoAI versus 83.79% in
LightGBM. These synthetic fixtures do not establish performance on
arbitrary feature distributions.

## Reproduction

Run at repository root with the named Python libraries and threadpoolctl installed.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 72fa537f5
cp classic/gbm_discrete_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o "$tmp/after$tag.test"
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_GBM_EXACT=1 GOAI_DISCRETE_GBM=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportDiscreteGBM$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkExactGBM$' -test.benchmem -test.benchtime=100ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 OMP_NUM_THREADS=$w VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/discrete_gbm_compare.py $tmp/after.test --exact --workers "$w" >$tmp/compare-$w.csv
done
git -C "$tmp/base" restore classic/gbm_discrete_workload_test.go
git worktree remove "$tmp/base"
```
