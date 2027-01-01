# Exact gradient boosting on Apple M2 Pro

Go 1.27.5 darwin/arm64, NumPy 2.5.1, scikit-learn 1.9.0,
LightGBM 4.7.0 and XGBoost 3.5.0. This run uses the
[same seven datasets](../m2-discrete-gbm-20270101/README.md)
as the histogram comparison, with 512 held-out rows per case.
GoAI uses exact thresholds, 24 trees, depth three, a learning rate
of 0.1 and Newton leaves for classification.

## Algorithm

When all features have at most two values and the original presort
would be stable, each nonconstant feature has one possible cut.
Its lower group is already in sample order. The grower computes each
left sum directly, maintains a single stable row partition, and restores
the first column's order for node totals and Newton updates. It keeps
the exact midpoint for predictions on values between the training
levels. It falls back for negative zero, nonfinite midpoints and
midpoints that fail to separate the two levels.

General inputs split feature sorting across workers. Full rounds read
the immutable presort at the root and write the first partition directly
into working storage. The existing histogram gain bound screens clear
losers before division. Strict improvement still decides all ties.
Parallel sorting can increase scratch memory, bounded to 32 MiB for
radix scratch or one worker's requirement if larger.

## Paired fit timings

Native medians use three interleaved samples per build at a 100 ms
target. Ratios divide the median at b2612e2b2 by the new median at
matching build tags and worker limits. Bytes per fit are native.
See [native one](paired-1.txt), [native twelve](paired-12.txt),
[pure Go one](pairedpurego-1.txt) and [pure Go twelve](pairedpurego-12.txt).

| Case | Workers | Before ms | After ms | Speedup | Pure Go speedup | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| flags/cls | 1 | 48.380 | 9.254 | 5.23× | 3.18× | 6660600 | 831920 |
| flags/reg | 1 | 46.164 | 7.190 | 6.42× | 3.51× | 6627624 | 798938 |
| odd/cls | 1 | 46.472 | 8.070 | 5.76× | 3.72× | 6491704 | 719664 |
| odd/reg | 1 | 45.567 | 6.978 | 6.53× | 3.80× | 6473064 | 701017 |
| sparse/cls | 1 | 185.306 | 20.843 | 8.89× | 4.42× | 25390456 | 2307056 |
| sparse/reg | 1 | 185.040 | 19.780 | 9.35× | 4.48× | 25374248 | 2290842 |
| dense/cls | 1 | 92.875 | 14.324 | 6.48× | 3.75× | 12793784 | 1239936 |
| dense/reg | 1 | 90.591 | 13.219 | 6.85× | 3.87× | 12777192 | 1223482 |
| ordinal/cls | 1 | 46.676 | 47.614 | 0.98× | 0.99× | 6660600 | 6660728 |
| ordinal/reg | 1 | 44.540 | 45.394 | 0.98× | 0.98× | 6627618 | 6627752 |
| bytes/cls | 1 | 71.838 | 71.283 | 1.01× | 0.97× | 6660600 | 6660728 |
| bytes/reg | 1 | 69.754 | 67.931 | 1.03× | 0.97× | 6627624 | 6627752 |
| continuous/cls | 1 | 49.080 | 41.027 | 1.20× | 1.19× | 6660600 | 6660728 |
| continuous/reg | 1 | 47.128 | 39.623 | 1.19× | 1.23× | 6627624 | 6627752 |
| flags/cls | 12 | 27.054 | 7.622 | 3.55× | 2.09× | 7040468 | 833492 |
| flags/reg | 12 | 26.999 | 7.152 | 3.78× | 2.09× | 7004024 | 799723 |
| odd/cls | 12 | 26.834 | 6.152 | 4.36× | 2.63× | 6710940 | 721504 |
| odd/reg | 12 | 25.436 | 6.014 | 4.23× | 2.66× | 6691788 | 702186 |
| sparse/cls | 12 | 79.534 | 9.497 | 8.37× | 4.56× | 25590800 | 2309043 |
| sparse/reg | 12 | 77.963 | 9.415 | 8.28× | 4.48× | 25568880 | 2291998 |
| dense/cls | 12 | 45.654 | 10.748 | 4.25× | 2.55× | 12990306 | 1242233 |
| dense/reg | 12 | 44.989 | 10.538 | 4.27× | 2.59× | 12973368 | 1225448 |
| ordinal/cls | 12 | 27.154 | 18.519 | 1.47× | 1.43× | 7037740 | 7728393 |
| ordinal/reg | 12 | 26.435 | 18.130 | 1.46× | 1.43× | 7004052 | 7693697 |
| bytes/cls | 12 | 32.779 | 24.159 | 1.36× | 1.28× | 7037800 | 7727316 |
| bytes/reg | 12 | 32.913 | 23.629 | 1.39× | 1.34× | 7004016 | 7693521 |
| continuous/cls | 12 | 24.406 | 18.041 | 1.35× | 1.30× | 7037761 | 7727552 |
| continuous/reg | 12 | 24.163 | 17.610 | 1.37× | 1.34× | 7004044 | 7693458 |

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
| bytes/cls | 1 | 72.068 | 771.816 | 125.666 | 60.389 | 40.788 | 48.148 | 0.57× |
| bytes/reg | 1 | 74.098 | 730.689 | 123.436 | 58.921 | 38.690 | 46.065 | 0.52× |
| continuous/cls | 1 | 43.700 | 1012.877 | 260.020 | 56.732 | 41.363 | 48.900 | 0.95× |
| continuous/reg | 1 | 41.777 | 1057.684 | 263.221 | 63.303 | 46.259 | 54.323 | 1.11× |
| dense/cls | 1 | 14.269 | 314.401 | 163.389 | 110.947 | 29.831 | 29.541 | 2.07× |
| dense/reg | 1 | 13.196 | 290.549 | 157.187 | 111.687 | 29.499 | 27.269 | 2.07× |
| flags/cls | 1 | 9.645 | 159.315 | 81.111 | 52.682 | 16.319 | 15.004 | 1.56× |
| flags/reg | 1 | 7.525 | 151.029 | 80.426 | 51.524 | 14.809 | 13.759 | 1.83× |
| odd/cls | 1 | 8.400 | 96.696 | 82.159 | 48.923 | 12.300 | 12.280 | 1.46× |
| odd/reg | 1 | 7.143 | 92.284 | 81.888 | 48.619 | 11.667 | 11.962 | 1.63× |
| ordinal/cls | 1 | 47.968 | 314.242 | 82.962 | 30.037 | 21.158 | 17.621 | 0.37× |
| ordinal/reg | 1 | 45.654 | 308.322 | 82.334 | 28.607 | 20.121 | 17.108 | 0.37× |
| sparse/cls | 1 | 20.478 | 163.316 | 345.137 | 147.198 | 19.802 | 32.708 | 0.97× |
| sparse/reg | 1 | 19.775 | 159.842 | 345.244 | 144.667 | 19.071 | 32.236 | 0.96× |
| bytes/cls | 12 | 23.339 | 736.135 | 45.149 | 59.292 | 39.954 | 28.466 | 1.22× |
| bytes/reg | 12 | 22.487 | 761.631 | 74.479 | 100.671 | 83.282 | 30.855 | 1.37× |
| continuous/cls | 12 | 17.406 | 1001.506 | 97.773 | 170.316 | 80.789 | 67.101 | 3.86× |
| continuous/reg | 12 | 16.977 | 966.183 | 55.986 | 138.096 | 66.275 | 46.079 | 2.71× |
| dense/cls | 12 | 10.652 | 294.153 | 45.326 | 83.591 | 46.561 | 20.745 | 1.95× |
| dense/reg | 12 | 10.416 | 289.847 | 45.245 | 83.721 | 45.150 | 20.524 | 1.97× |
| flags/cls | 12 | 7.499 | 156.683 | 37.679 | 44.299 | 39.088 | 16.448 | 2.19× |
| flags/reg | 12 | 7.139 | 150.944 | 36.781 | 44.319 | 41.060 | 16.102 | 2.26× |
| odd/cls | 12 | 6.177 | 96.429 | 38.270 | 61.713 | 50.446 | 15.924 | 2.58× |
| odd/reg | 12 | 5.922 | 92.254 | 37.248 | 58.889 | 50.061 | 15.623 | 2.64× |
| ordinal/cls | 12 | 17.893 | 314.160 | 37.565 | 43.048 | 41.885 | 16.845 | 0.94× |
| ordinal/reg | 12 | 17.410 | 327.778 | 40.218 | 42.709 | 41.116 | 16.493 | 0.95× |
| sparse/cls | 12 | 9.451 | 176.153 | 89.558 | 198.541 | 93.821 | 28.945 | 3.06× |
| sparse/reg | 12 | 9.391 | 172.585 | 97.059 | 297.142 | 155.745 | 33.770 | 3.60× |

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
| odd/cls | 1 | 0.8652 | 0.8652 | 0.8594 | 0.8574 | 0.8574 | 0.8594 |
| odd/reg | 1 | 0.7159 | 0.7159 | 0.7139 | 0.7159 | 0.7159 | 0.7139 |
| ordinal/cls | 1 | 0.8555 | 0.8555 | 0.8555 | 0.8496 | 0.8496 | 0.8555 |
| ordinal/reg | 1 | 0.5618 | 0.5618 | 0.5551 | 0.5618 | 0.5618 | 0.5551 |
| sparse/cls | 1 | 0.6348 | 0.6426 | 0.6504 | 0.6348 | 0.6348 | 0.6504 |
| sparse/reg | 1 | 0.6508 | 0.6504 | 0.6508 | 0.6504 | 0.6504 | 0.6508 |
| bytes/cls | 12 | 0.8223 | 0.8223 | 0.8086 | 0.8262 | 0.8242 | 0.8145 |
| bytes/reg | 12 | 0.5694 | 0.5694 | 0.5687 | 0.5645 | 0.5619 | 0.5687 |
| continuous/cls | 12 | 0.8262 | 0.8262 | 0.8223 | 0.8281 | 0.8262 | 0.8184 |
| continuous/reg | 12 | 0.5098 | 0.5098 | 0.5100 | 0.4986 | 0.4937 | 0.5063 |
| dense/cls | 12 | 0.8398 | 0.8398 | 0.8223 | 0.8438 | 0.8438 | 0.8223 |
| dense/reg | 12 | 0.6894 | 0.6894 | 0.6880 | 0.6894 | 0.6894 | 0.6880 |
| flags/cls | 12 | 0.8730 | 0.8730 | 0.8672 | 0.8574 | 0.8574 | 0.8672 |
| flags/reg | 12 | 0.7100 | 0.7100 | 0.7153 | 0.7100 | 0.7100 | 0.7153 |
| odd/cls | 12 | 0.8652 | 0.8652 | 0.8594 | 0.8574 | 0.8574 | 0.8594 |
| odd/reg | 12 | 0.7159 | 0.7159 | 0.7139 | 0.7159 | 0.7159 | 0.7139 |
| ordinal/cls | 12 | 0.8555 | 0.8555 | 0.8555 | 0.8496 | 0.8496 | 0.8555 |
| ordinal/reg | 12 | 0.5618 | 0.5618 | 0.5551 | 0.5618 | 0.5618 | 0.5551 |
| sparse/cls | 12 | 0.6348 | 0.6426 | 0.6504 | 0.6348 | 0.6348 | 0.6504 |
| sparse/reg | 12 | 0.6508 | 0.6504 | 0.6508 | 0.6504 | 0.6504 | 0.6508 |

## Results and limitations

All fourteen fits matched b2612e2b2 on exported predictions, tree
digests and training-loss digests for native and pure Go builds at both
worker limits. At one worker sparse regression allocations fell from
25.37 MB to 2.29 MB per fit. Both ordinal fits took about 2% longer.
At twelve workers, continuous regression improved from 24.16 to
17.61 ms while allocations increased from 7.00 to 7.69 MB per fit.

GoAI fit all cases faster than both exact reference estimators.
Including histogram controls, GoAI led on seven cases at one worker
and twelve at twelve workers. XGBoost histogram led on both ordinal
fits at both limits. Sparse classifier accuracy was 63.48% in GoAI,
64.26% in exact scikit-learn and 65.04% in exact XGBoost.

## Reproduction

Run at repository root with the named Python libraries and threadpoolctl installed.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" b2612e2b2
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
