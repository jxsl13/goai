# Repeated queries in classical prediction batches

Apple M2 Pro, darwin/arm64, Go 1.27.5, NumPy 2.5.1 and scikit-learn
1.9.0. All [fixtures](../../../../../classic/query_workload_test.go)
use 512 training rows with independent uniform coordinates. Each
batch cycles through a prefix of separately allocated query rows.
Training and query generation are outside timing.

| Case | Features | Queries | Distinct rows |
|---|---:|---:|---:|
| one | 16 | 1024 | 1 |
| few | 16 | 1024 | 16 |
| mixed | 16 | 1024 | 128 |
| wide | 64 | 1025 | 33 |
| distinct | 16 | 1024 | 1024 |
| short | 16 | 32 | 32 |

The measured calls return five-neighbor labels and distance-weighted
regression predictions, RBF SVC decision scores, 48-tree forest labels
and regression predictions, log likelihoods from a four-component
diagonal Gaussian mixture, 48-round gradient boosting regression
predictions and eight-class Gaussian naive Bayes labels.

## Method

The scorer samples 128 rows of eligible batches for repeats. A hash
of three coordinates locates possible matches. Only a full bitwise
match or identical backing storage permits reuse. Collisions can leave
duplicates in the batch. If at least a quarter of the queries can be
removed, the model scores representatives and expands the result in
reverse order. The first occurrence of each row comes at or after its
representative's output slot, so expansion cannot destroy a result
that is still needed.

The pool holds temporary row headers and integer arrays. Row references
are cleared on release and predictions are never cached across calls.
The reported allocation averages reflect warm use and can miss the cost
of obtaining a larger workspace. Queries outside 128 through 1048576
rows bypass compaction. Some model paths also use work thresholds.
The Gaussian mixture training loop continues to evaluate all samples.

## Paired prediction timings

Native times and allocated bytes per batch are medians over three
interleaved 100 ms samples. Ratios divide the median at 93455c7a3 by
the new median with matching build tags and worker limits. See
[native one](paired-1.txt), [native twelve](paired-12.txt),
[pure Go one](pairedpurego-1.txt) and [pure Go twelve](pairedpurego-12.txt).

| Case | Workers | Before µs | After µs | Speedup | Pure Go speedup | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| one/knn | 1 | 395.237 | 12.497 | 31.63× | 117.07× | 8326 | 8306 |
| one/knnReg | 1 | 395.950 | 12.406 | 31.92× | 116.43× | 8305 | 8304 |
| one/svc | 1 | 1009.833 | 13.428 | 75.20× | 129.98× | 8192 | 8192 |
| one/forest | 1 | 347.398 | 12.293 | 28.26× | 36.22× | 8192 | 8192 |
| one/forestReg | 1 | 428.826 | 12.226 | 35.07× | 43.54× | 8192 | 8192 |
| one/gmm | 1 | 58.746 | 12.599 | 4.66× | 4.53× | 8194 | 8192 |
| one/boost | 1 | 79.332 | 12.058 | 6.58× | 15.36× | 8320 | 8320 |
| one/nb | 1 | 34.262 | 11.862 | 2.89× | 5.22× | 8197 | 8192 |
| few/knn | 1 | 494.056 | 21.080 | 23.44× | 41.54× | 8333 | 8308 |
| few/knnReg | 1 | 495.779 | 21.035 | 23.57× | 40.64× | 8305 | 8304 |
| few/svc | 1 | 1050.292 | 29.527 | 35.57× | 41.27× | 8192 | 8192 |
| few/forest | 1 | 377.901 | 19.476 | 19.40× | 23.35× | 8192 | 8192 |
| few/forestReg | 1 | 434.978 | 20.321 | 21.41× | 25.80× | 8192 | 8192 |
| few/gmm | 1 | 55.294 | 15.104 | 3.66× | 4.14× | 8193 | 8193 |
| few/boost | 1 | 72.923 | 14.507 | 5.03× | 10.81× | 8320 | 8320 |
| few/nb | 1 | 34.465 | 13.884 | 2.48× | 4.28× | 8196 | 8194 |
| mixed/knn | 1 | 549.063 | 81.385 | 6.75× | 7.33× | 8336 | 8327 |
| mixed/knnReg | 1 | 568.752 | 79.217 | 7.18× | 7.33× | 8305 | 8304 |
| mixed/svc | 1 | 1019.025 | 138.533 | 7.36× | 7.36× | 8192 | 8192 |
| mixed/forest | 1 | 404.610 | 61.948 | 6.53× | 6.40× | 8192 | 8192 |
| mixed/forestReg | 1 | 456.169 | 68.264 | 6.68× | 6.55× | 8192 | 8192 |
| mixed/gmm | 1 | 59.629 | 21.752 | 2.74× | 2.88× | 8193 | 8193 |
| mixed/boost | 1 | 73.099 | 22.381 | 3.27× | 4.93× | 8320 | 8320 |
| mixed/nb | 1 | 34.620 | 17.514 | 1.98× | 3.05× | 8196 | 8195 |
| wide/knn | 1 | 718.656 | 61.528 | 11.68× | 23.41× | 9626 | 9602 |
| wide/knnReg | 1 | 715.748 | 61.098 | 11.71× | 23.30× | 9585 | 9584 |
| wide/svc | 1 | 3276.425 | 145.967 | 22.45× | 26.80× | 9472 | 9472 |
| wide/forest | 1 | 394.767 | 50.858 | 7.76× | 9.91× | 9472 | 9472 |
| wide/forestReg | 1 | 444.108 | 52.910 | 8.39× | 10.27× | 9472 | 9472 |
| wide/gmm | 1 | 92.535 | 41.548 | 2.23× | 2.93× | 9481 | 9476 |
| wide/boost | 1 | 72.952 | 40.705 | 1.79× | 4.32× | 9600 | 9600 |
| wide/nb | 1 | 124.008 | 42.621 | 2.91× | 5.44× | 9489 | 9478 |
| distinct/knn | 1 | 744.950 | 736.995 | 1.01× | 1.03× | 8347 | 8346 |
| distinct/knnReg | 1 | 729.861 | 721.490 | 1.01× | 1.03× | 8305 | 8305 |
| distinct/svc | 1 | 998.636 | 986.073 | 1.01× | 1.05× | 8192 | 8192 |
| distinct/forest | 1 | 402.984 | 393.385 | 1.02× | 1.02× | 8192 | 8192 |
| distinct/forestReg | 1 | 442.569 | 439.167 | 1.01× | 1.01× | 8192 | 8192 |
| distinct/gmm | 1 | 61.892 | 61.042 | 1.01× | 1.03× | 8193 | 8193 |
| distinct/boost | 1 | 71.334 | 69.889 | 1.02× | 1.02× | 8320 | 8320 |
| distinct/nb | 1 | 33.568 | 33.232 | 1.01× | 1.01× | 8196 | 8196 |
| short/knn | 1 | 14.962 | 14.490 | 1.03× | 1.00× | 368 | 368 |
| short/knnReg | 1 | 14.913 | 14.447 | 1.03× | 1.00× | 368 | 368 |
| short/svc | 1 | 32.659 | 31.286 | 1.04× | 1.01× | 256 | 256 |
| short/forest | 1 | 12.048 | 11.798 | 1.02× | 1.00× | 256 | 256 |
| short/forestReg | 1 | 13.712 | 13.483 | 1.02× | 0.99× | 256 | 256 |
| short/gmm | 1 | 1.854 | 1.767 | 1.05× | 1.00× | 256 | 256 |
| short/boost | 1 | 2.317 | 2.219 | 1.04× | 1.01× | 384 | 384 |
| short/nb | 1 | 1.088 | 1.060 | 1.03× | 1.02× | 256 | 256 |
| one/knn | 12 | 117.540 | 12.875 | 9.13× | 25.48× | 8580 | 8320 |
| one/knnReg | 12 | 115.816 | 12.860 | 9.01× | 22.67× | 8507 | 8322 |
| one/svc | 12 | 228.332 | 13.345 | 17.11× | 25.07× | 8314 | 8204 |
| one/forest | 12 | 83.789 | 12.469 | 6.72× | 8.99× | 8328 | 8202 |
| one/forestReg | 12 | 89.127 | 12.448 | 7.16× | 12.45× | 8328 | 8203 |
| one/gmm | 12 | 36.669 | 12.668 | 2.89× | 3.07× | 8448 | 8207 |
| one/boost | 12 | 41.113 | 12.207 | 3.37× | 5.68× | 8336 | 8330 |
| one/nb | 12 | 22.788 | 11.946 | 1.91× | 3.00× | 8593 | 8202 |
| few/knn | 12 | 138.808 | 21.580 | 6.43× | 9.47× | 8637 | 8326 |
| few/knnReg | 12 | 135.081 | 21.089 | 6.41× | 9.49× | 8532 | 8321 |
| few/svc | 12 | 227.922 | 40.025 | 5.69× | 7.68× | 8304 | 8315 |
| few/forest | 12 | 87.829 | 19.581 | 4.49× | 6.54× | 8328 | 8203 |
| few/forestReg | 12 | 97.647 | 20.301 | 4.81× | 7.08× | 8328 | 8208 |
| few/gmm | 12 | 37.232 | 15.140 | 2.46× | 2.71× | 8449 | 8212 |
| few/boost | 12 | 41.215 | 14.669 | 2.81× | 4.29× | 8336 | 8331 |
| few/nb | 12 | 22.746 | 14.034 | 1.62× | 2.40× | 8618 | 8232 |
| mixed/knn | 12 | 148.592 | 58.908 | 2.52× | 3.31× | 8718 | 8461 |
| mixed/knnReg | 12 | 144.199 | 57.382 | 2.51× | 3.51× | 8495 | 8418 |
| mixed/svc | 12 | 227.425 | 85.403 | 2.66× | 3.10× | 8304 | 8327 |
| mixed/forest | 12 | 89.792 | 62.771 | 1.43× | 1.59× | 8328 | 8210 |
| mixed/forestReg | 12 | 97.941 | 67.839 | 1.44× | 1.52× | 8328 | 8211 |
| mixed/gmm | 12 | 38.320 | 20.894 | 1.83× | 1.71× | 8455 | 8215 |
| mixed/boost | 12 | 41.457 | 22.200 | 1.87× | 1.94× | 8336 | 8338 |
| mixed/nb | 12 | 22.994 | 17.076 | 1.35× | 1.61× | 8594 | 8230 |
| wide/knn | 12 | 180.173 | 61.324 | 2.94× | 3.91× | 9789 | 9620 |
| wide/knnReg | 12 | 178.723 | 62.039 | 2.88× | 3.91× | 9708 | 9617 |
| wide/svc | 12 | 567.772 | 105.822 | 5.37× | 8.16× | 9584 | 9612 |
| wide/forest | 12 | 91.911 | 51.631 | 1.78× | 2.38× | 9608 | 9489 |
| wide/forestReg | 12 | 97.793 | 52.594 | 1.86× | 2.45× | 9608 | 9488 |
| wide/gmm | 12 | 48.435 | 41.795 | 1.16× | 1.33× | 9856 | 9509 |
| wide/boost | 12 | 42.324 | 39.313 | 1.08× | 1.67× | 9616 | 9613 |
| wide/nb | 12 | 44.718 | 42.119 | 1.06× | 1.62× | 9954 | 9531 |
| distinct/knn | 12 | 179.286 | 178.399 | 1.00× | 0.98× | 8649 | 8547 |
| distinct/knnReg | 12 | 176.251 | 176.165 | 1.00× | 1.03× | 8523 | 8520 |
| distinct/svc | 12 | 227.448 | 226.385 | 1.00× | 0.97× | 8304 | 8304 |
| distinct/forest | 12 | 92.023 | 93.213 | 0.99× | 0.87× | 8328 | 8328 |
| distinct/forestReg | 12 | 98.879 | 100.413 | 0.98× | 0.84× | 8328 | 8328 |
| distinct/gmm | 12 | 39.040 | 40.473 | 0.96× | 1.05× | 8440 | 8451 |
| distinct/boost | 12 | 40.982 | 42.820 | 0.96× | 0.94× | 8336 | 8336 |
| distinct/nb | 12 | 22.801 | 24.536 | 0.93× | 1.00× | 8556 | 8570 |
| short/knn | 12 | 14.654 | 14.624 | 1.00× | 0.98× | 369 | 369 |
| short/knnReg | 12 | 14.943 | 14.724 | 1.01× | 0.98× | 369 | 369 |
| short/svc | 12 | 30.886 | 32.693 | 0.94× | 1.02× | 368 | 368 |
| short/forest | 12 | 11.878 | 11.884 | 1.00× | 1.00× | 256 | 256 |
| short/forestReg | 12 | 13.728 | 13.636 | 1.01× | 0.97× | 256 | 256 |
| short/gmm | 12 | 1.809 | 1.854 | 0.98× | 1.00× | 256 | 256 |
| short/boost | 12 | 2.252 | 2.312 | 0.97× | 0.99× | 384 | 384 |
| short/nb | 12 | 1.073 | 1.072 | 1.00× | 1.00× | 256 | 256 |

## External controls

The [driver](../../../query_reuse_compare.py) measures five 100 ms
Go samples and five Python calls after warm-up. Scikit-learn receives
the original batch in one run. The grouped control includes NumPy
unique along axis zero, prediction and gathering results in query order.
The ratio divides the faster control by GoAI time. GOMAXPROCS,
VECLIB_MAXIMUM_THREADS, OMP_NUM_THREADS, threadpoolctl and estimator
job counts where supported limit concurrency.

The [serial](compare-1.csv) and [parallel](compare-12.csv) files include
mean absolute differences between independently fitted models. The
driver checks direct and grouped scikit-learn outputs, and also checks
GoAI k-NN and naive Bayes outputs against scikit-learn. The other models
can learn different parameters or trees. Scikit-learn reported
nonconvergence under the five-iteration mixture limit. The comparison
measures scoring cost only and does not establish model quality.

| Case | Workers | GoAI µs | sklearn µs | NumPy grouping + sklearn µs | Ratio |
|---|---:|---:|---:|---:|---:|
| distinct/knn | 1 | 734.797 | 1605.833 | 1929.459 | 2.19× |
| distinct/knnReg | 1 | 727.675 | 1573.208 | 1864.916 | 2.16× |
| distinct/svc | 1 | 1014.320 | 11037.708 | 11553.125 | 10.88× |
| distinct/forest | 1 | 425.529 | 3295.000 | 3354.292 | 7.74× |
| distinct/forestReg | 1 | 450.121 | 3981.875 | 4043.375 | 8.85× |
| distinct/gmm | 1 | 67.304 | 204.625 | 534.292 | 3.04× |
| distinct/boost | 1 | 80.313 | 760.250 | 960.958 | 9.47× |
| distinct/nb | 1 | 41.413 | 317.208 | 686.083 | 7.66× |
| few/knn | 1 | 21.104 | 1334.125 | 1150.916 | 54.54× |
| few/knnReg | 1 | 21.071 | 1330.750 | 1210.250 | 57.44× |
| few/svc | 1 | 29.967 | 11060.584 | 1379.166 | 46.02× |
| few/forest | 1 | 19.531 | 1758.708 | 2402.167 | 90.05× |
| few/forestReg | 1 | 20.474 | 1860.250 | 2474.292 | 90.86× |
| few/gmm | 1 | 15.112 | 416.250 | 1959.667 | 27.54× |
| few/boost | 1 | 14.233 | 255.708 | 1169.667 | 17.97× |
| few/nb | 1 | 13.843 | 332.875 | 1191.458 | 24.05× |
| mixed/knn | 1 | 88.647 | 1432.208 | 911.417 | 10.28× |
| mixed/knnReg | 1 | 84.940 | 1402.459 | 920.666 | 10.84× |
| mixed/svc | 1 | 158.711 | 10921.333 | 2047.791 | 12.90× |
| mixed/forest | 1 | 69.161 | 2136.500 | 2186.916 | 30.89× |
| mixed/forestReg | 1 | 79.962 | 2368.833 | 2358.750 | 29.50× |
| mixed/gmm | 1 | 23.659 | 205.000 | 724.417 | 8.66× |
| mixed/boost | 1 | 23.772 | 388.125 | 754.958 | 16.33× |
| mixed/nb | 1 | 18.202 | 323.750 | 752.458 | 17.79× |
| one/knn | 1 | 12.660 | 1209.959 | 1822.750 | 95.57× |
| one/knnReg | 1 | 12.712 | 1201.542 | 1833.583 | 94.52× |
| one/svc | 1 | 13.487 | 11976.041 | 1814.417 | 134.53× |
| one/forest | 1 | 12.289 | 1880.458 | 3163.125 | 153.02× |
| one/forestReg | 1 | 12.084 | 1847.250 | 3091.916 | 152.87× |
| one/gmm | 1 | 12.562 | 196.500 | 1776.250 | 15.64× |
| one/boost | 1 | 11.968 | 238.375 | 1785.208 | 19.92× |
| one/nb | 1 | 11.718 | 327.334 | 1787.000 | 27.93× |
| short/knn | 1 | 15.274 | 153.709 | 205.500 | 10.06× |
| short/knnReg | 1 | 16.840 | 136.042 | 171.875 | 8.08× |
| short/svc | 1 | 31.846 | 385.041 | 453.417 | 12.09× |
| short/forest | 1 | 13.498 | 1409.166 | 1656.167 | 104.40× |
| short/forestReg | 1 | 14.226 | 1473.250 | 1535.542 | 103.56× |
| short/gmm | 1 | 1.884 | 86.875 | 129.959 | 46.11× |
| short/boost | 1 | 2.397 | 87.458 | 139.000 | 36.49× |
| short/nb | 1 | 1.173 | 94.750 | 146.958 | 80.78× |
| wide/knn | 1 | 63.311 | 1458.542 | 3640.625 | 23.04× |
| wide/knnReg | 1 | 64.620 | 1464.125 | 3687.417 | 22.66× |
| wide/svc | 1 | 150.925 | 23472.834 | 4194.750 | 27.79× |
| wide/forest | 1 | 75.094 | 2140.000 | 4760.250 | 28.50× |
| wide/forestReg | 1 | 54.364 | 2058.209 | 4977.458 | 37.86× |
| wide/gmm | 1 | 41.694 | 248.166 | 3844.167 | 5.95× |
| wide/boost | 1 | 48.447 | 293.416 | 3501.125 | 6.06× |
| wide/nb | 1 | 43.106 | 792.334 | 3465.875 | 18.38× |
| distinct/knn | 12 | 169.978 | 1085.625 | 1298.167 | 6.39× |
| distinct/knnReg | 12 | 168.088 | 1144.000 | 2108.709 | 6.81× |
| distinct/svc | 12 | 217.160 | 10892.125 | 11120.583 | 50.16× |
| distinct/forest | 12 | 87.012 | 16459.916 | 16582.708 | 189.17× |
| distinct/forestReg | 12 | 93.955 | 16260.083 | 12233.625 | 130.21× |
| distinct/gmm | 12 | 38.718 | 198.625 | 507.375 | 5.13× |
| distinct/boost | 12 | 42.426 | 738.250 | 903.791 | 17.40× |
| distinct/nb | 12 | 22.417 | 310.875 | 622.875 | 13.87× |
| few/knn | 12 | 33.758 | 948.041 | 1631.417 | 28.08× |
| few/knnReg | 12 | 29.552 | 1129.708 | 1800.125 | 38.23× |
| few/svc | 12 | 39.913 | 10786.167 | 1289.375 | 32.30× |
| few/forest | 12 | 23.094 | 16478.333 | 17277.209 | 713.53× |
| few/forestReg | 12 | 30.484 | 14298.000 | 15151.750 | 469.03× |
| few/gmm | 12 | 17.391 | 196.458 | 1131.625 | 11.30× |
| few/boost | 12 | 16.407 | 254.959 | 1143.166 | 15.54× |
| few/nb | 12 | 17.917 | 345.500 | 1179.583 | 19.28× |
| mixed/knn | 12 | 73.744 | 1360.541 | 2992.875 | 18.45× |
| mixed/knnReg | 12 | 72.349 | 1193.042 | 1598.833 | 16.49× |
| mixed/svc | 12 | 361.498 | 10868.334 | 2041.417 | 5.65× |
| mixed/forest | 12 | 90.370 | 15764.125 | 14989.125 | 165.86× |
| mixed/forestReg | 12 | 74.245 | 13436.375 | 16962.417 | 180.97× |
| mixed/gmm | 12 | 21.869 | 186.666 | 702.583 | 8.54× |
| mixed/boost | 12 | 22.383 | 382.959 | 751.542 | 17.11× |
| mixed/nb | 12 | 17.495 | 323.208 | 737.417 | 18.47× |
| one/knn | 12 | 13.848 | 1020.750 | 2139.083 | 73.71× |
| one/knnReg | 12 | 13.139 | 1244.125 | 2441.834 | 94.69× |
| one/svc | 12 | 13.646 | 10863.042 | 1782.500 | 130.62× |
| one/forest | 12 | 13.228 | 14951.333 | 18322.125 | 1130.28× |
| one/forestReg | 12 | 13.322 | 16329.541 | 22612.291 | 1225.76× |
| one/gmm | 12 | 16.708 | 413.666 | 1787.833 | 24.76× |
| one/boost | 12 | 20.746 | 240.875 | 1794.417 | 11.61× |
| one/nb | 12 | 13.113 | 842.208 | 1818.583 | 64.23× |
| short/knn | 12 | 14.364 | 934.042 | 1719.042 | 65.03× |
| short/knnReg | 12 | 14.402 | 1383.000 | 1574.041 | 96.03× |
| short/svc | 12 | 28.275 | 399.583 | 461.000 | 14.13× |
| short/forest | 12 | 11.709 | 15162.583 | 17622.625 | 1294.95× |
| short/forestReg | 12 | 13.418 | 16573.542 | 16754.833 | 1235.17× |
| short/gmm | 12 | 1.754 | 220.125 | 141.625 | 80.74× |
| short/boost | 12 | 2.212 | 92.125 | 143.792 | 41.65× |
| short/nb | 12 | 1.135 | 97.667 | 148.875 | 86.05× |
| wide/knn | 12 | 62.017 | 13418.459 | 4313.709 | 69.56× |
| wide/knnReg | 12 | 61.430 | 1945.291 | 4729.541 | 31.67× |
| wide/svc | 12 | 100.559 | 25387.917 | 4133.708 | 41.11× |
| wide/forest | 12 | 50.362 | 16443.250 | 20109.791 | 326.50× |
| wide/forestReg | 12 | 52.016 | 12548.917 | 20284.500 | 241.25× |
| wide/gmm | 12 | 41.084 | 245.625 | 3329.625 | 5.98× |
| wide/boost | 12 | 40.089 | 295.875 | 3248.583 | 7.38× |
| wide/nb | 12 | 41.646 | 767.500 | 3303.083 | 18.43× |

## Results and limitations

All 48 prediction exports matched 93455c7a3 byte for byte for both
builds and both worker limits. Separate tests check hash collisions,
signed zero, odd batch sizes, independent probability rows, simultaneous
calls and full and diagonal covariance outputs.

For 16 distinct rows, native serial speedups ranged from 2.48× to
35.57×. For 128 distinct rows the same range was 1.98× to 7.36×.
Sampling adds work to distinct batches. At twelve workers the native
distinct naive Bayes case measured about 7% slower, and pure Go forest
regression about 19% slower. Worker scheduling and dispatch overhead
can also dominate small batches in both libraries.

## Reproduction

Run at repository root with scikit-learn, NumPy and threadpoolctl installed.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 93455c7a3
cp classic/query_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o "$tmp/after$tag.test"
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_QUERY_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportQueryReuse$'
  done
  diff -qr "$tmp/before" "$tmp/after"
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkQueryReuse$' -test.benchmem -test.benchtime=100ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w OMP_NUM_THREADS=$w python3 internal/benchcompare/query_reuse_compare.py "$tmp/after.test" --workers "$w" >$tmp/compare-$w.csv
done
rm "$tmp/base/classic/query_workload_test.go"
git worktree remove "$tmp/base"
```
