# Decision trees, random forests and gradient boosting

Measured December 30, 2026 on an Apple M2 Pro with 12 logical CPUs,
Go 1.27.5 darwin/arm64, scikit-learn 1.9.0, NumPy 2.5.1, LightGBM 4.7.0
and XGBoost 3.5.0. These measurements cover the default Go build on
one shared machine.

## Comparison with previous GoAI

[Alternating benchmark runs](go-paired.txt) used the same tests and
fixtures with the tree implementations from 35fa06b2a and this change.
Each ran three times in old, new, new, old, old, new order. The table
uses the median of each column and divides median old time by median
new time. Times are microseconds per operation.

| Benchmark | Old µs | New µs | Speedup | Old bytes | New bytes | Old allocs | New allocs |
|---|---:|---:|---:|---:|---:|---:|---:|
| ForestHeldOut/classify | 5910.977 | 4523.399 | 1.31× | 68,467 | 65,643 | 35 | 4 |
| ForestHeldOut/regress | 17037.994 | 7779.727 | 2.19× | 68,169 | 65,619 | 34 | 3 |
| HistogramSetup/4000 | 5454.573 | 1113.216 | 4.90× | 697,185 | 926,590 | 34 | 43 |
| HistogramSetup/20000 | 5591.503 | 2383.401 | 2.35× | 7,399,660 | 11,330,583 | 97 | 94 |
| ForestNoisyMulticlass | 968.344 | 686.751 | 1.41× | 24,605 | 23,529 | 43 | 16 |
| GBMHist_exact_20k | 141823.604 | 89875.458 | 1.58× | 23,792,976 | 13,173,312 | 17312 | 1696 |
| GBMHist_hist_20k | 54311.167 | 49239.417 | 1.10× | 16,163,752 | 12,078,652 | 1792 | 1695 |
| GBMPredictBatch | 2546.068 | 601.888 | 4.23× | 66,297 | 65,681 | 30 | 3 |
| TreeFit | 7150.022 | 6987.559 | 1.02× | 1,933,636 | 1,922,218 | 1671 | 1184 |
| ForestFit | 126628.083 | 53172.583 | 2.38× | 17,513,112 | 8,377,068 | 1597 | 450 |
| GBMFit | 68702.111 | 46339.583 | 1.48× | 7,076,796 | 2,777,990 | 24319 | 2834 |
| ForestRegressorPredict | 1533.405 | 616.466 | 2.49× | 7,288 | 6,608 | 31 | 3 |
| ForestPredictBatch/1 | 0.343 | 0.188 | 1.83× | 8 | 8 | 1 | 1 |
| ForestPredictBatch/32 | 10.607 | 6.026 | 1.76× | 256 | 256 | 1 | 1 |
| ForestPredictBatch/800 | 114.156 | 51.125 | 2.23× | 7,264 | 6,632 | 31 | 4 |

Histogram setup uses more temporary space to retain row indices during
sorting. On 20,000 rows, setup is 2.35× as fast but allocates
11.33 MB instead of 7.40 MB. Total allocated bytes for the corresponding
50-round histogram fit fell from 16.16 MB to 12.08 MB. The largest
improvement in batch prediction was 4.23× for 100 depth-three regression
trees over 8,192 rows. The standalone tree fit was nearly unchanged.

## Held-out evaluation

[External runs](external.txt) use one generated dataset written to
round-trip CSV. The first 4,000 rows train each estimator. The last 8,192
rows are held out. All 20 features are exactly representable in float32.
The continuous response combines a linear signal, an interaction and noise.
Its sign defines the binary label. Quality is accuracy for classification
and R² for regression. The libraries train independently. Differences in
random generators, split rules, leaf updates and regularization can affect
quality even with matched hyperparameters.

Single trees and forests use depth 12. Forests use 100 trees and sample
four features for classification or six for regression. Boosting uses
100 rounds at depth three with learning rate 0.1. Histogram runs use
255 bins, with early stopping disabled. The benchmark uses the Python
estimator APIs and GoAI's public Fit and Predict. Fit includes construction
and internal setup. Prediction excludes fit. Neither includes data export,
loading or metric evaluation. GoAI uses default parallelism in every row.
Jobs refers to the reference library's n_jobs argument, where -1 requests
all available CPUs and a dash indicates the default setting.

Each invocation warms up once, then measures five complete fits and
predictions. The table reports medians across three invocations, including
the median of the paired speedups. Times are milliseconds. A ratio below
one favors the reference. Repeated GoAI times refer to the same run.

| Case | Library | Jobs | Go fit | Ref fit | Ratio | Go predict | Ref predict | Ratio | Go quality | Ref quality |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tree-cls | sklearn | - | 4.118 | 41.431 | 10.22× | 0.092 | 0.623 | 6.78× | 0.8732 | 0.8727 |
| tree-reg | sklearn | - | 6.489 | 34.268 | 5.28× | 0.171 | 0.908 | 5.21× | 0.8054 | 0.8040 |
| forest-cls | sklearn | 1 | 32.828 | 601.851 | 18.33× | 5.659 | 43.558 | 7.70× | 0.9130 | 0.9113 |
| forest-cls | sklearn | -1 | 32.828 | 114.337 | 3.48× | 5.659 | 16.563 | 2.88× | 0.9130 | 0.9113 |
| forest-reg | sklearn | 1 | 60.997 | 766.728 | 12.66× | 8.299 | 61.993 | 7.18× | 0.8811 | 0.8803 |
| forest-reg | sklearn | -1 | 60.997 | 130.522 | 2.26× | 8.299 | 29.498 | 3.55× | 0.8811 | 0.8803 |
| boost-cls | sklearn | - | 56.375 | 1371.953 | 24.34× | 0.650 | 9.632 | 14.82× | 0.8851 | 0.9156 |
| boost-reg | sklearn | - | 44.222 | 1363.192 | 30.50× | 0.591 | 7.117 | 12.05× | 0.9238 | 0.9239 |
| hist-cls | sklearn | - | 36.045 | 238.722 | 6.56× | 0.672 | 8.109 | 12.37× | 0.8843 | 0.9148 |
| hist-cls | LightGBM | 1 | 36.045 | 35.786 | 1.01× | 0.672 | 9.261 | 13.03× | 0.8843 | 0.9136 |
| hist-cls | LightGBM | -1 | 36.045 | 160.363 | 4.45× | 0.672 | 2.855 | 4.37× | 0.8843 | 0.9136 |
| hist-cls | XGBoost | 1 | 36.045 | 48.479 | 1.34× | 0.672 | 3.347 | 4.82× | 0.8843 | 0.9154 |
| hist-cls | XGBoost | -1 | 36.045 | 80.794 | 2.24× | 0.672 | 0.982 | 1.46× | 0.8843 | 0.9154 |
| hist-reg | sklearn | - | 23.630 | 214.822 | 8.84× | 0.695 | 8.170 | 11.75× | 0.9294 | 0.9338 |
| hist-reg | LightGBM | 1 | 23.630 | 29.907 | 1.29× | 0.695 | 9.122 | 13.12× | 0.9294 | 0.9263 |
| hist-reg | LightGBM | -1 | 23.630 | 136.504 | 5.62× | 0.695 | 2.380 | 3.42× | 0.9294 | 0.9263 |
| hist-reg | XGBoost | 1 | 23.630 | 42.872 | 1.81× | 0.695 | 3.232 | 4.68× | 0.9294 | 0.9268 |
| hist-reg | XGBoost | -1 | 23.630 | 79.408 | 3.43× | 0.695 | 0.902 | 1.37× | 0.9294 | 0.9268 |

The boosted classifiers scored about three percentage points below
scikit-learn, LightGBM and XGBoost on these held-out rows. GoAI already
had this gap before the speed changes. The regression results were much
closer. GoAI's histogram classification fit was effectively tied with
single-threaded LightGBM, and its prediction speedup over all-core XGBoost
was 1.46×. These results are specific to this workload. Run-to-run
variation was strongest on the forest fixtures. The 8,192-row GoAI forest
classification prediction took 4.45 to 14.36 ms across the three runs.

## Correctness and reproduction

The two Go binaries produced identical prediction files for all eight
cases above, covering 65,536 held-out predictions. A separate binary
snapshot covers 90 models at three training sizes. It includes CART
forests with the Gini and entropy criteria, all-feature and subsampled
splits, regression, exact and histogram boosting, three depth limits,
and full and partial row sampling. It records hard labels, regression
outputs, boosted probabilities and training losses. The four snapshots
from the old and new implementations with one and twelve workers had
the same SHA-256 on this machine.

```text
948ea3646dd18795b608b1aefaf315d7798c211d859cc160e36f6c36a3e6b0ea
```

From the repository root, use a Python environment with the versions
listed above. Omit --extra to run only the scikit-learn comparisons.

```sh
go test ./classic
go test -tags purego ./classic
GOEXPERIMENT=simd go test ./classic
go test -race -short ./classic
for rep in 1 2 3; do
    python3 internal/benchcompare/ensemble_compare.py --extra || exit 1
done
```

To run the same fixtures on the preceding revision, copy the two
benchmark drivers into an isolated checkout. The snapshot should match
across revisions on the same machine and build configuration.

```sh
set -e
tmp=$(mktemp -d)
mkdir "$tmp/base"
git archive 35fa06b2a | tar -xf - -C "$tmp/base"
cp classic/ensemble_compare_test.go classic/ensemble_bench_test.go "$tmp/base/classic/"
(cd "$tmp/base" && go test -c ./classic -o "$tmp/old.test")
go test -c ./classic -o "$tmp/new.test"
for mode in old new; do
    for cpu in 1 12; do
        ENSEMBLE_SNAPSHOT="$tmp/$mode-$cpu.bin" "$tmp/$mode.test" \
            -test.cpu="$cpu" -test.run '^TestEnsembleSnapshot$'
        cmp "$tmp/old-1.bin" "$tmp/$mode-$cpu.bin"
    done
    mkdir "$tmp/$mode"
    ENSEMBLE_COMPARE_DIR="$tmp/$mode" "$tmp/$mode.test" -test.run '^TestEnsembleCompare$'
done
diff -qr "$tmp/old" "$tmp/new"
for mode in old new new old old new; do
    "$tmp/$mode.test" -test.run '^$' -test.benchmem -test.benchtime=200ms \
        -test.bench '^Benchmark(TreeFit|ForestFit|ForestHeldOut|ForestNoisyMulticlass|ForestPredictBatch|ForestRegressorPredict|GBMFit|GBMPredictBatch|GBMHist_hist_20k|GBMHist_exact_20k|HistogramSetup)$'
done
```
