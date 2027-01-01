# Adaptive detection of repeated prediction rows

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0, NumPy 2.5.1.
This uses the [same estimators and six query distributions](../m2-query-reuse-20270101/README.md)
with five additional [query distributions](../../../../../classic/query_workload_test.go).
Each model fits 512 training rows before timing. The new cases have 1024
queries, each with independently allocated feature storage.

| Case | Width | Distinct rows | Query distribution |
|---|---:|---:|---|
| constant | 16 | 32 | Uniform with first, middle and last coordinates fixed at 0.5 |
| sparse | 64 | 32 | A single one in columns 1 through 32 using zero-based indices |
| shuffled | 16 | 32 | Uniform repeated rows in seeded random order |
| shuffledSparse | 64 | 32 | Single-one rows in seeded random order |
| varying | 16 | 1024 | Distinct rows with first, middle and last coordinates fixed at 0.5 |

## Detection

The new check samples 64 rows. It looks for a coordinate where the
first two rows differ, using the first coordinate if they match. Repeated
collisions between different rows trigger a second pass that hashes all
coordinates. Three confirmed repeats qualify a batch for grouping. Every
match still requires bitwise equality across the full width. ARM64
compares eight coordinates at a time with a scalar tail. Sampling and
collisions can leave some duplicates ungrouped. After two hits at
the same spacing the code tries a full comparison at that offset
before hashing the next row. It still checks every coordinate.

Median nanoseconds for the detector alone over five interleaved 150 ms
samples at one worker. A faster check can reflect earlier detection of
repeats. The original detector missed the constant and sparse cases.
See [raw timings](probe.txt).

| Case | Previous ns | New ns | Ratio |
|---|---:|---:|---:|
| one | 75.9 | 42.4 | 1.79× |
| few | 77.7 | 35.9 | 2.17× |
| mixed | 108.5 | 45.6 | 2.38× |
| wide | 251.0 | 121.8 | 2.06× |
| constant | 473.5 | 37.9 | 12.48× |
| sparse | 1076.0 | 77.8 | 13.84× |
| shuffled | 109.9 | 61.3 | 1.79× |
| shuffledSparse | 579.9 | 839.0 | 0.69× |
| varying | 476.5 | 116.7 | 4.08× |
| distinct | 344.5 | 105.3 | 3.27× |

## Longer distinct-input controls

The [native](distinct.txt) and [pure Go](distinctpurego.txt) results are
medians over five interleaved 350 ms samples per build at twelve workers.
Pre is 93455c7a3 before duplicate detection. Previous is 658066e68 with
the fixed-coordinate detector. New uses the adaptive detector.
The ratio divides previous time by new time.

| Operation | Build | Pre µs | Previous µs | New µs | Ratio |
|---|---|---:|---:|---:|---:|
| forest | native | 90.51 | 89.50 | 89.24 | 1.00× |
| forestReg | native | 98.62 | 94.08 | 94.38 | 1.00× |
| gmm | native | 37.11 | 38.79 | 38.46 | 1.01× |
| boost | native | 42.01 | 42.33 | 42.08 | 1.01× |
| nb | native | 20.94 | 23.32 | 21.70 | 1.07× |
| forest | purego | 112.84 | 136.12 | 113.86 | 1.20× |
| forestReg | purego | 125.58 | 147.52 | 125.23 | 1.18× |
| gmm | purego | 40.48 | 40.71 | 40.83 | 1.00× |
| boost | purego | 72.39 | 72.36 | 72.06 | 1.00× |
| nb | purego | 39.78 | 40.07 | 40.51 | 0.99× |

## Additional portable repeat

The short twelve-worker portable run showed substantial variability.
For example, the new shuffled SVC run ranged from 64 to 218 µs.
A [repeat](repeat.txt) with five interleaved 350 ms samples per build
measured 62.17 µs versus 64.08 µs previously. The earlier 19% slowdown
on the distinct forest regression fixture did not persist across runs.
In the three-way comparison above the new portable forest regressor
finished within 1% of the pre-detection build. These measurements on
a shared host cannot rule out small regressions.

| Operation | Previous µs | New µs | Ratio |
|---|---:|---:|---:|
| shuffled/knnReg | 68.22 | 64.77 | 1.05× |
| shuffled/svc | 64.08 | 62.17 | 1.03× |
| shuffled/forest | 34.93 | 30.98 | 1.13× |
| shuffled/forestReg | 37.85 | 33.96 | 1.11× |
| shuffled/gmm | 19.39 | 17.54 | 1.11× |
| shuffledSparse/knnReg | 1002.21 | 186.90 | 5.36× |
| shuffledSparse/svc | 2140.62 | 177.84 | 12.04× |
| shuffledSparse/forest | 176.95 | 83.49 | 2.12× |
| shuffledSparse/forestReg | 185.12 | 88.09 | 2.10× |
| shuffledSparse/gmm | 90.39 | 72.98 | 1.24× |
| varying/knnReg | 411.15 | 361.35 | 1.14× |
| varying/svc | 376.32 | 346.55 | 1.09× |
| varying/forest | 125.91 | 115.82 | 1.09× |
| varying/forestReg | 157.37 | 125.01 | 1.26× |
| varying/gmm | 41.22 | 41.28 | 1.00× |
| distinct/knnReg | 358.79 | 343.57 | 1.04× |
| distinct/svc | 343.77 | 345.31 | 1.00× |
| distinct/forest | 117.47 | 114.22 | 1.03× |
| distinct/forestReg | 135.46 | 123.93 | 1.09× |
| distinct/gmm | 43.94 | 40.55 | 1.08× |

## End-to-end prediction timings

Native times and allocated bytes per batch are medians over three
interleaved 100 ms samples. Ratios divide the median at 658066e68 by
the new median with matching build tags and worker limits. See
[native one](paired-1.txt), [native twelve](paired-12.txt),
[pure Go one](pairedpurego-1.txt) and [pure Go twelve](pairedpurego-12.txt).

| Case | Workers | Before µs | After µs | Speedup | Pure Go speedup | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| one/knn | 1 | 12.257 | 11.745 | 1.04× | 1.00× | 8306 | 8306 |
| one/knnReg | 1 | 12.207 | 11.788 | 1.04× | 1.02× | 8304 | 8304 |
| one/svc | 1 | 13.167 | 12.404 | 1.06× | 1.00× | 8192 | 8192 |
| one/forest | 1 | 12.098 | 11.474 | 1.05× | 1.01× | 8192 | 8192 |
| one/forestReg | 1 | 12.092 | 11.462 | 1.05× | 1.02× | 8192 | 8192 |
| one/gmm | 1 | 12.399 | 11.892 | 1.04× | 1.01× | 8192 | 8192 |
| one/boost | 1 | 11.881 | 11.240 | 1.06× | 1.01× | 8320 | 8320 |
| one/nb | 1 | 11.686 | 11.084 | 1.05× | 1.04× | 8192 | 8192 |
| few/knn | 1 | 20.796 | 17.199 | 1.21× | 1.10× | 8308 | 8308 |
| few/knnReg | 1 | 20.730 | 17.054 | 1.22× | 1.13× | 8304 | 8304 |
| few/svc | 1 | 29.472 | 25.877 | 1.14× | 1.11× | 8192 | 8192 |
| few/forest | 1 | 19.181 | 15.539 | 1.23× | 1.19× | 8192 | 8192 |
| few/forestReg | 1 | 20.000 | 16.327 | 1.22× | 1.15× | 8192 | 8192 |
| few/gmm | 1 | 14.827 | 11.098 | 1.34× | 1.25× | 8193 | 8192 |
| few/boost | 1 | 14.281 | 10.487 | 1.36× | 1.22× | 8320 | 8322 |
| few/nb | 1 | 13.658 | 9.905 | 1.38× | 1.25× | 8194 | 8194 |
| mixed/knn | 1 | 79.593 | 76.429 | 1.04× | 1.02× | 8314 | 8325 |
| mixed/knnReg | 1 | 78.315 | 74.565 | 1.05× | 1.04× | 8304 | 8304 |
| mixed/svc | 1 | 138.260 | 132.932 | 1.04× | 1.04× | 8192 | 8192 |
| mixed/forest | 1 | 61.160 | 56.893 | 1.08× | 1.05× | 8192 | 8192 |
| mixed/forestReg | 1 | 68.218 | 63.875 | 1.07× | 1.04× | 8192 | 8192 |
| mixed/gmm | 1 | 21.406 | 17.428 | 1.23× | 1.19× | 8193 | 8193 |
| mixed/boost | 1 | 22.216 | 18.102 | 1.23× | 1.11× | 8320 | 8320 |
| mixed/nb | 1 | 17.536 | 13.557 | 1.29× | 1.19× | 8194 | 8194 |
| wide/knn | 1 | 60.191 | 42.020 | 1.43× | 1.05× | 9601 | 9596 |
| wide/knnReg | 1 | 59.760 | 41.470 | 1.44× | 1.06× | 9584 | 9584 |
| wide/svc | 1 | 143.928 | 125.492 | 1.15× | 1.04× | 9472 | 9472 |
| wide/forest | 1 | 49.722 | 31.527 | 1.58× | 1.12× | 9472 | 9472 |
| wide/forestReg | 1 | 51.157 | 33.002 | 1.55× | 1.11× | 9472 | 9472 |
| wide/gmm | 1 | 40.524 | 22.400 | 1.81× | 1.16× | 9476 | 9474 |
| wide/boost | 1 | 39.385 | 21.099 | 1.87× | 1.14× | 9600 | 9600 |
| wide/nb | 1 | 41.035 | 22.750 | 1.80× | 1.14× | 9478 | 9475 |
| constant/knn | 1 | 446.621 | 24.459 | 18.26× | 25.42× | 8329 | 8309 |
| constant/knnReg | 1 | 443.424 | 24.305 | 18.24× | 25.48× | 8305 | 8304 |
| constant/svc | 1 | 982.716 | 40.688 | 24.15× | 26.48× | 8192 | 8192 |
| constant/forest | 1 | 377.295 | 21.444 | 17.59× | 19.42× | 8192 | 8192 |
| constant/forestReg | 1 | 419.997 | 22.828 | 18.40× | 20.18× | 8192 | 8192 |
| constant/gmm | 1 | 56.653 | 12.070 | 4.69× | 4.84× | 8193 | 8192 |
| constant/boost | 1 | 69.977 | 11.566 | 6.05× | 11.51× | 8320 | 8320 |
| constant/nb | 1 | 33.316 | 10.449 | 3.19× | 4.86× | 8196 | 8194 |
| sparse/knn | 1 | 677.390 | 40.980 | 16.53× | 24.51× | 8343 | 8313 |
| sparse/knnReg | 1 | 673.368 | 40.890 | 16.47× | 24.46× | 8305 | 8304 |
| sparse/svc | 1 | 3213.274 | 120.521 | 26.66× | 27.86× | 8192 | 8192 |
| sparse/forest | 1 | 333.143 | 29.609 | 11.25× | 9.12× | 8192 | 8192 |
| sparse/forestReg | 1 | 382.235 | 30.917 | 12.36× | 10.56× | 8192 | 8192 |
| sparse/gmm | 1 | 81.557 | 22.415 | 3.64× | 3.03× | 8200 | 8194 |
| sparse/boost | 1 | 73.396 | 21.252 | 3.45× | 4.85× | 8320 | 8320 |
| sparse/nb | 1 | 122.497 | 22.845 | 5.36× | 5.42× | 8209 | 8195 |
| shuffled/knn | 1 | 30.366 | 28.983 | 1.05× | 0.98× | 8310 | 8310 |
| shuffled/knnReg | 1 | 30.561 | 28.823 | 1.06× | 0.99× | 8304 | 8304 |
| shuffled/svc | 1 | 45.989 | 44.678 | 1.03× | 1.01× | 8192 | 8192 |
| shuffled/forest | 1 | 26.915 | 25.378 | 1.06× | 1.03× | 8192 | 8192 |
| shuffled/forestReg | 1 | 28.595 | 27.079 | 1.06× | 1.01× | 8192 | 8192 |
| shuffled/gmm | 1 | 17.142 | 15.771 | 1.09× | 1.03× | 8193 | 8193 |
| shuffled/boost | 1 | 17.024 | 15.531 | 1.10× | 1.02× | 8320 | 8320 |
| shuffled/nb | 1 | 15.781 | 14.256 | 1.11× | 1.03× | 8194 | 8194 |
| shuffledSparse/knn | 1 | 713.696 | 75.953 | 9.40× | 19.42× | 8797 | 8320 |
| shuffledSparse/knnReg | 1 | 712.333 | 75.857 | 9.39× | 19.58× | 8305 | 8304 |
| shuffledSparse/svc | 1 | 3245.846 | 155.201 | 20.91× | 24.57× | 8195 | 8192 |
| shuffledSparse/forest | 1 | 364.189 | 64.604 | 5.64× | 5.52× | 8192 | 8192 |
| shuffledSparse/forestReg | 1 | 410.694 | 66.028 | 6.22× | 6.46× | 8192 | 8192 |
| shuffledSparse/gmm | 1 | 112.317 | 57.355 | 1.96× | 1.97× | 8203 | 8198 |
| shuffledSparse/boost | 1 | 104.009 | 56.315 | 1.85× | 2.96× | 8320 | 8320 |
| shuffledSparse/nb | 1 | 151.604 | 57.769 | 2.62× | 3.28× | 8213 | 8200 |
| varying/knn | 1 | 710.713 | 707.325 | 1.00× | 0.99× | 8345 | 8344 |
| varying/knnReg | 1 | 696.402 | 696.313 | 1.00× | 1.03× | 8305 | 8305 |
| varying/svc | 1 | 981.921 | 981.361 | 1.00× | 1.02× | 8192 | 8192 |
| varying/forest | 1 | 397.931 | 396.514 | 1.00× | 1.00× | 8192 | 8192 |
| varying/forestReg | 1 | 423.891 | 423.220 | 1.00× | 0.98× | 8192 | 8192 |
| varying/gmm | 1 | 62.756 | 62.288 | 1.01× | 0.99× | 8194 | 8194 |
| varying/boost | 1 | 69.933 | 69.466 | 1.01× | 1.01× | 8320 | 8320 |
| varying/nb | 1 | 33.325 | 32.890 | 1.01× | 0.98× | 8196 | 8196 |
| distinct/knn | 1 | 736.725 | 724.872 | 1.02× | 0.99× | 8346 | 8346 |
| distinct/knnReg | 1 | 719.587 | 711.005 | 1.01× | 0.99× | 8305 | 8305 |
| distinct/svc | 1 | 981.769 | 981.882 | 1.00× | 0.98× | 8192 | 8192 |
| distinct/forest | 1 | 391.842 | 390.042 | 1.00× | 1.01× | 8192 | 8192 |
| distinct/forestReg | 1 | 437.450 | 435.496 | 1.00× | 1.00× | 8192 | 8192 |
| distinct/gmm | 1 | 60.900 | 60.565 | 1.01× | 1.00× | 8193 | 8193 |
| distinct/boost | 1 | 69.852 | 69.629 | 1.00× | 0.99× | 8320 | 8320 |
| distinct/nb | 1 | 33.082 | 32.879 | 1.01× | 0.97× | 8196 | 8196 |
| short/knn | 1 | 14.447 | 14.564 | 0.99× | 0.99× | 368 | 368 |
| short/knnReg | 1 | 14.444 | 14.441 | 1.00× | 1.00× | 368 | 368 |
| short/svc | 1 | 31.283 | 31.279 | 1.00× | 1.00× | 256 | 256 |
| short/forest | 1 | 11.703 | 11.712 | 1.00× | 0.97× | 256 | 256 |
| short/forestReg | 1 | 13.467 | 13.662 | 0.99× | 0.97× | 256 | 256 |
| short/gmm | 1 | 1.749 | 1.763 | 0.99× | 0.98× | 256 | 256 |
| short/boost | 1 | 2.213 | 2.213 | 1.00× | 0.97× | 384 | 384 |
| short/nb | 1 | 1.059 | 1.059 | 1.00× | 0.95× | 256 | 256 |
| one/knn | 12 | 12.326 | 12.120 | 1.02× | 1.00× | 8324 | 8325 |
| one/knnReg | 12 | 12.138 | 11.846 | 1.02× | 0.99× | 8323 | 8320 |
| one/svc | 12 | 13.062 | 12.681 | 1.03× | 1.00× | 8200 | 8200 |
| one/forest | 12 | 12.021 | 11.742 | 1.02× | 0.99× | 8202 | 8202 |
| one/forestReg | 12 | 12.070 | 11.719 | 1.03× | 0.99× | 8198 | 8202 |
| one/gmm | 12 | 12.281 | 11.994 | 1.02× | 0.98× | 8207 | 8208 |
| one/boost | 12 | 11.765 | 11.333 | 1.04× | 1.01× | 8328 | 8330 |
| one/nb | 12 | 11.656 | 11.145 | 1.05× | 1.00× | 8200 | 8203 |
| few/knn | 12 | 20.821 | 17.361 | 1.20× | 1.08× | 8324 | 8326 |
| few/knnReg | 12 | 20.593 | 16.964 | 1.21× | 1.08× | 8322 | 8322 |
| few/svc | 12 | 38.754 | 35.233 | 1.10× | 1.05× | 8315 | 8314 |
| few/forest | 12 | 19.016 | 15.391 | 1.24× | 1.17× | 8210 | 8199 |
| few/forestReg | 12 | 19.867 | 16.195 | 1.23× | 1.16× | 8217 | 8201 |
| few/gmm | 12 | 14.694 | 11.022 | 1.33× | 1.25× | 8213 | 8212 |
| few/boost | 12 | 14.113 | 10.475 | 1.35× | 1.18× | 8331 | 8328 |
| few/nb | 12 | 13.552 | 9.914 | 1.37× | 1.19× | 8223 | 8227 |
| mixed/knn | 12 | 56.043 | 51.280 | 1.09× | 0.99× | 8481 | 8488 |
| mixed/knnReg | 12 | 54.622 | 50.860 | 1.07× | 0.99× | 8466 | 8436 |
| mixed/svc | 12 | 85.066 | 76.039 | 1.12× | 1.10× | 8327 | 8324 |
| mixed/forest | 12 | 61.053 | 56.987 | 1.07× | 1.06× | 8209 | 8209 |
| mixed/forestReg | 12 | 67.793 | 63.573 | 1.07× | 1.05× | 8211 | 8210 |
| mixed/gmm | 12 | 20.893 | 16.978 | 1.23× | 1.20× | 8212 | 8210 |
| mixed/boost | 12 | 21.684 | 17.710 | 1.22× | 1.10× | 8329 | 8329 |
| mixed/nb | 12 | 17.009 | 13.127 | 1.30× | 1.19× | 8241 | 8234 |
| wide/knn | 12 | 60.930 | 42.224 | 1.44× | 1.03× | 9620 | 9606 |
| wide/knnReg | 12 | 59.998 | 41.332 | 1.45× | 1.03× | 9616 | 9606 |
| wide/svc | 12 | 99.560 | 79.923 | 1.25× | 1.04× | 9611 | 9607 |
| wide/forest | 12 | 49.934 | 31.234 | 1.60× | 1.11× | 9487 | 9483 |
| wide/forestReg | 12 | 51.171 | 32.477 | 1.58× | 1.11× | 9488 | 9483 |
| wide/gmm | 12 | 40.389 | 22.056 | 1.83× | 1.14× | 9506 | 9513 |
| wide/boost | 12 | 39.262 | 20.770 | 1.89× | 1.15× | 9613 | 9609 |
| wide/nb | 12 | 40.827 | 22.410 | 1.82× | 1.17× | 9532 | 9504 |
| constant/knn | 12 | 114.427 | 24.333 | 4.70× | 5.09× | 8524 | 8323 |
| constant/knnReg | 12 | 113.087 | 24.162 | 4.68× | 5.18× | 8456 | 8329 |
| constant/svc | 12 | 217.181 | 40.313 | 5.39× | 5.81× | 8304 | 8314 |
| constant/forest | 12 | 85.173 | 21.398 | 3.98× | 4.28× | 8328 | 8203 |
| constant/forestReg | 12 | 91.250 | 22.749 | 4.01× | 4.28× | 8328 | 8200 |
| constant/gmm | 12 | 37.884 | 11.931 | 3.18× | 3.07× | 8451 | 8208 |
| constant/boost | 12 | 43.363 | 11.618 | 3.73× | 4.24× | 8336 | 8326 |
| constant/nb | 12 | 22.657 | 10.330 | 2.19× | 2.56× | 8550 | 8214 |
| sparse/knn | 12 | 161.465 | 41.277 | 3.91× | 4.10× | 8490 | 8325 |
| sparse/knnReg | 12 | 161.846 | 40.496 | 4.00× | 4.13× | 8416 | 8322 |
| sparse/svc | 12 | 559.238 | 87.583 | 6.39× | 9.14× | 8304 | 8321 |
| sparse/forest | 12 | 79.417 | 29.125 | 2.73× | 2.07× | 8328 | 8200 |
| sparse/forestReg | 12 | 85.953 | 30.672 | 2.80× | 2.21× | 8328 | 8204 |
| sparse/gmm | 12 | 47.397 | 22.045 | 2.15× | 1.43× | 8536 | 8219 |
| sparse/boost | 12 | 45.011 | 20.979 | 2.15× | 1.82× | 8336 | 8329 |
| sparse/nb | 12 | 44.150 | 22.516 | 1.96× | 1.52× | 8621 | 8221 |
| shuffled/knn | 12 | 30.973 | 29.203 | 1.06× | 1.00× | 8323 | 8326 |
| shuffled/knnReg | 12 | 30.185 | 28.717 | 1.05× | 0.78× | 8327 | 8322 |
| shuffled/svc | 12 | 47.380 | 44.947 | 1.05× | 0.31× | 8316 | 8315 |
| shuffled/forest | 12 | 26.822 | 25.341 | 1.06× | 0.98× | 8200 | 8200 |
| shuffled/forestReg | 12 | 28.483 | 27.015 | 1.05× | 1.02× | 8201 | 8204 |
| shuffled/gmm | 12 | 16.908 | 15.482 | 1.09× | 1.11× | 8210 | 8212 |
| shuffled/boost | 12 | 16.647 | 15.298 | 1.09× | 1.11× | 8327 | 8326 |
| shuffled/nb | 12 | 15.468 | 14.062 | 1.10× | 1.13× | 8222 | 8220 |
| shuffledSparse/knn | 12 | 203.378 | 77.135 | 2.64× | 4.37× | 11212 | 8342 |
| shuffledSparse/knnReg | 12 | 201.369 | 75.437 | 2.67× | 3.63× | 10987 | 8341 |
| shuffledSparse/svc | 12 | 601.179 | 122.857 | 4.89× | 6.66× | 10611 | 8328 |
| shuffledSparse/forest | 12 | 123.113 | 64.266 | 1.92× | 1.61× | 10225 | 8205 |
| shuffledSparse/forestReg | 12 | 130.975 | 65.893 | 1.99× | 1.72× | 9324 | 8205 |
| shuffledSparse/gmm | 12 | 85.201 | 57.058 | 1.49× | 1.20× | 9148 | 8232 |
| shuffledSparse/boost | 12 | 81.627 | 55.899 | 1.46× | 1.53× | 9116 | 8332 |
| shuffledSparse/nb | 12 | 91.863 | 57.317 | 1.60× | 1.35× | 10131 | 8224 |
| varying/knn | 12 | 165.080 | 164.289 | 1.00× | 0.89× | 8553 | 8534 |
| varying/knnReg | 12 | 164.018 | 162.107 | 1.01× | 0.62× | 8525 | 8536 |
| varying/svc | 12 | 217.430 | 215.156 | 1.01× | 0.94× | 8304 | 8304 |
| varying/forest | 12 | 87.644 | 87.235 | 1.00× | 0.81× | 8328 | 8328 |
| varying/forestReg | 12 | 92.293 | 91.649 | 1.01× | 0.95× | 8328 | 8328 |
| varying/gmm | 12 | 38.529 | 38.267 | 1.01× | 1.08× | 8448 | 8442 |
| varying/boost | 12 | 43.413 | 42.445 | 1.02× | 1.03× | 8336 | 8336 |
| varying/nb | 12 | 22.634 | 21.738 | 1.04× | 1.06× | 8541 | 8536 |
| distinct/knn | 12 | 168.190 | 168.009 | 1.00× | 1.11× | 8537 | 8522 |
| distinct/knnReg | 12 | 167.046 | 167.441 | 1.00× | 1.19× | 8415 | 8404 |
| distinct/svc | 12 | 217.502 | 217.208 | 1.00× | 0.99× | 8304 | 8304 |
| distinct/forest | 12 | 86.691 | 86.837 | 1.00× | 0.80× | 8328 | 8328 |
| distinct/forestReg | 12 | 93.726 | 93.441 | 1.00× | 0.79× | 8328 | 8328 |
| distinct/gmm | 12 | 38.435 | 38.448 | 1.00× | 0.81× | 8445 | 8435 |
| distinct/boost | 12 | 43.058 | 42.631 | 1.01× | 0.94× | 8336 | 8336 |
| distinct/nb | 12 | 22.214 | 21.587 | 1.03× | 1.02× | 8566 | 8552 |
| short/knn | 12 | 14.632 | 14.582 | 1.00× | 1.02× | 369 | 369 |
| short/knnReg | 12 | 14.446 | 14.439 | 1.00× | 1.02× | 369 | 369 |
| short/svc | 12 | 27.688 | 27.888 | 0.99× | 1.00× | 368 | 368 |
| short/forest | 12 | 11.705 | 11.717 | 1.00× | 0.99× | 256 | 256 |
| short/forestReg | 12 | 13.492 | 13.475 | 1.00× | 0.97× | 256 | 256 |
| short/gmm | 12 | 1.759 | 1.751 | 1.00× | 0.96× | 256 | 256 |
| short/boost | 12 | 2.197 | 2.203 | 1.00× | 0.97× | 384 | 384 |
| short/nb | 12 | 1.052 | 1.053 | 1.00× | 1.02× | 256 | 256 |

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
| constant/knn | 1 | 25.528 | 1233.250 | 1045.542 | 40.96× |
| constant/knnReg | 1 | 25.399 | 1230.125 | 1023.333 | 40.29× |
| constant/svc | 1 | 42.219 | 10943.292 | 1309.417 | 31.01× |
| constant/forest | 1 | 24.573 | 1757.750 | 2207.042 | 71.53× |
| constant/forestReg | 1 | 23.287 | 1819.750 | 2248.875 | 78.14× |
| constant/gmm | 1 | 12.223 | 181.916 | 979.833 | 14.88× |
| constant/boost | 1 | 11.657 | 272.584 | 992.042 | 23.38× |
| constant/nb | 1 | 10.371 | 308.959 | 1001.125 | 29.79× |
| distinct/knn | 1 | 758.918 | 1455.500 | 1757.791 | 1.92× |
| distinct/knnReg | 1 | 747.362 | 1434.375 | 1754.208 | 1.92× |
| distinct/svc | 1 | 1038.661 | 10894.209 | 11195.667 | 10.49× |
| distinct/forest | 1 | 414.147 | 3052.292 | 3143.125 | 7.37× |
| distinct/forestReg | 1 | 481.311 | 3702.292 | 3763.667 | 7.69× |
| distinct/gmm | 1 | 67.172 | 193.000 | 496.917 | 2.87× |
| distinct/boost | 1 | 72.108 | 724.875 | 896.083 | 10.05× |
| distinct/nb | 1 | 34.177 | 310.792 | 615.459 | 9.09× |
| few/knn | 1 | 17.333 | 1243.750 | 1142.333 | 65.91× |
| few/knnReg | 1 | 17.340 | 1234.583 | 1119.791 | 64.58× |
| few/svc | 1 | 26.303 | 10905.292 | 1251.584 | 47.58× |
| few/forest | 1 | 15.488 | 1705.125 | 2273.375 | 110.09× |
| few/forestReg | 1 | 16.242 | 1753.375 | 2328.250 | 107.95× |
| few/gmm | 1 | 11.024 | 182.958 | 1087.125 | 16.60× |
| few/boost | 1 | 10.407 | 238.333 | 1100.667 | 22.90× |
| few/nb | 1 | 9.865 | 307.083 | 1109.750 | 31.13× |
| mixed/knn | 1 | 74.557 | 1330.375 | 864.125 | 11.59× |
| mixed/knnReg | 1 | 74.083 | 1310.459 | 841.417 | 11.36× |
| mixed/svc | 1 | 133.156 | 10901.333 | 2010.583 | 15.10× |
| mixed/forest | 1 | 56.889 | 2006.417 | 2055.833 | 35.27× |
| mixed/forestReg | 1 | 63.919 | 2164.917 | 2174.708 | 33.87× |
| mixed/gmm | 1 | 17.504 | 182.625 | 692.333 | 10.43× |
| mixed/boost | 1 | 18.914 | 372.916 | 725.375 | 19.72× |
| mixed/nb | 1 | 14.408 | 304.458 | 706.166 | 21.13× |
| one/knn | 1 | 11.597 | 1131.750 | 1747.459 | 97.59× |
| one/knnReg | 1 | 11.537 | 1122.291 | 1727.875 | 97.28× |
| one/svc | 1 | 12.247 | 10876.167 | 1724.875 | 140.84× |
| one/forest | 1 | 11.466 | 1657.208 | 2877.042 | 144.53× |
| one/forestReg | 1 | 11.482 | 1726.042 | 2968.209 | 150.33× |
| one/gmm | 1 | 11.830 | 179.750 | 1713.250 | 15.19× |
| one/boost | 1 | 11.377 | 228.125 | 1730.375 | 20.05× |
| one/nb | 1 | 11.265 | 302.750 | 1737.542 | 26.88× |
| short/knn | 1 | 15.724 | 142.292 | 184.500 | 9.05× |
| short/knnReg | 1 | 16.208 | 113.667 | 163.083 | 7.01× |
| short/svc | 1 | 32.198 | 395.750 | 445.958 | 12.29× |
| short/forest | 1 | 11.944 | 1293.125 | 1343.625 | 108.27× |
| short/forestReg | 1 | 13.675 | 1342.250 | 1401.125 | 98.15× |
| short/gmm | 1 | 1.800 | 67.416 | 116.000 | 37.45× |
| short/boost | 1 | 2.249 | 81.250 | 135.209 | 36.13× |
| short/nb | 1 | 1.074 | 91.875 | 137.083 | 85.54× |
| shuffled/knn | 1 | 29.590 | 1246.041 | 994.000 | 33.59× |
| shuffled/knnReg | 1 | 31.413 | 1241.041 | 972.958 | 30.97× |
| shuffled/svc | 1 | 47.172 | 10887.667 | 1261.375 | 26.74× |
| shuffled/forest | 1 | 31.343 | 2864.375 | 2156.167 | 68.79× |
| shuffled/forestReg | 1 | 28.710 | 3384.500 | 2202.208 | 76.71× |
| shuffled/gmm | 1 | 17.704 | 190.292 | 930.917 | 10.75× |
| shuffled/boost | 1 | 21.699 | 692.458 | 954.708 | 31.91× |
| shuffled/nb | 1 | 15.070 | 307.042 | 950.709 | 20.37× |
| shuffledSparse/knn | 1 | 81.237 | 1352.875 | 4009.625 | 16.65× |
| shuffledSparse/knnReg | 1 | 81.595 | 1349.625 | 3990.208 | 16.54× |
| shuffledSparse/svc | 1 | 158.930 | 20784.167 | 4572.375 | 28.77× |
| shuffledSparse/forest | 1 | 68.824 | 1681.833 | 5112.750 | 24.44× |
| shuffledSparse/forestReg | 1 | 80.443 | 1774.625 | 5159.041 | 22.06× |
| shuffledSparse/gmm | 1 | 61.237 | 218.667 | 3945.333 | 3.57× |
| shuffledSparse/boost | 1 | 60.817 | 238.708 | 3937.875 | 3.93× |
| shuffledSparse/nb | 1 | 67.447 | 711.875 | 3968.875 | 10.55× |
| sparse/knn | 1 | 40.752 | 1367.833 | 4160.417 | 33.56× |
| sparse/knnReg | 1 | 40.798 | 1355.167 | 4134.042 | 33.22× |
| sparse/svc | 1 | 122.925 | 20789.541 | 4712.667 | 38.34× |
| sparse/forest | 1 | 30.115 | 1694.334 | 5273.375 | 56.26× |
| sparse/forestReg | 1 | 31.694 | 1746.000 | 5304.834 | 55.09× |
| sparse/gmm | 1 | 22.398 | 219.041 | 4084.875 | 9.78× |
| sparse/boost | 1 | 21.141 | 235.000 | 4085.292 | 11.12× |
| sparse/nb | 1 | 22.714 | 712.375 | 4105.875 | 31.36× |
| varying/knn | 1 | 757.281 | 1457.042 | 1887.000 | 1.92× |
| varying/knnReg | 1 | 755.920 | 1447.333 | 1880.250 | 1.91× |
| varying/svc | 1 | 1022.825 | 10889.000 | 11405.958 | 10.65× |
| varying/forest | 1 | 426.967 | 2652.792 | 2934.917 | 6.21× |
| varying/forestReg | 1 | 448.058 | 3190.208 | 3395.250 | 7.12× |
| varying/gmm | 1 | 74.370 | 193.416 | 635.750 | 2.60× |
| varying/boost | 1 | 85.291 | 585.916 | 857.833 | 6.87× |
| varying/nb | 1 | 42.658 | 308.125 | 744.291 | 7.22× |
| wide/knn | 1 | 44.250 | 1385.417 | 3047.375 | 31.31× |
| wide/knnReg | 1 | 44.373 | 1386.000 | 3029.042 | 31.24× |
| wide/svc | 1 | 140.586 | 21157.792 | 3559.542 | 25.32× |
| wide/forest | 1 | 33.107 | 1856.667 | 4182.541 | 56.08× |
| wide/forestReg | 1 | 34.275 | 1904.459 | 4227.667 | 55.56× |
| wide/gmm | 1 | 23.170 | 230.125 | 2937.667 | 9.93× |
| wide/boost | 1 | 22.588 | 282.792 | 2920.041 | 12.52× |
| wide/nb | 1 | 30.137 | 723.458 | 2963.375 | 24.01× |
| constant/knn | 12 | 26.351 | 1266.416 | 1990.541 | 48.06× |
| constant/knnReg | 12 | 26.504 | 1597.666 | 2266.958 | 60.28× |
| constant/svc | 12 | 43.353 | 10918.500 | 1373.500 | 31.68× |
| constant/forest | 12 | 22.552 | 15854.500 | 17387.667 | 703.02× |
| constant/forestReg | 12 | 24.063 | 13103.125 | 17303.750 | 544.53× |
| constant/gmm | 12 | 12.757 | 202.792 | 1064.041 | 15.90× |
| constant/boost | 12 | 12.519 | 296.791 | 1073.083 | 23.71× |
| constant/nb | 12 | 11.137 | 334.250 | 1076.250 | 30.01× |
| distinct/knn | 12 | 176.336 | 1297.667 | 1513.167 | 7.36× |
| distinct/knnReg | 12 | 175.694 | 1677.542 | 2386.667 | 9.55× |
| distinct/svc | 12 | 244.210 | 10800.500 | 11189.125 | 44.23× |
| distinct/forest | 12 | 103.219 | 15075.958 | 13349.750 | 129.33× |
| distinct/forestReg | 12 | 99.935 | 12728.958 | 14989.417 | 127.37× |
| distinct/gmm | 12 | 39.621 | 206.292 | 534.917 | 5.21× |
| distinct/boost | 12 | 40.507 | 762.417 | 947.500 | 18.82× |
| distinct/nb | 12 | 23.432 | 329.334 | 656.375 | 14.05× |
| few/knn | 12 | 18.033 | 1132.417 | 1633.583 | 62.80× |
| few/knnReg | 12 | 17.988 | 1531.167 | 2687.125 | 85.12× |
| few/svc | 12 | 34.235 | 10828.292 | 1342.208 | 39.21× |
| few/forest | 12 | 16.465 | 16652.625 | 17472.000 | 1011.40× |
| few/forestReg | 12 | 17.311 | 16503.500 | 17720.875 | 953.35× |
| few/gmm | 12 | 11.839 | 203.584 | 1186.375 | 17.20× |
| few/boost | 12 | 10.925 | 264.000 | 1196.000 | 24.16× |
| few/nb | 12 | 10.162 | 333.250 | 1194.667 | 32.79× |
| mixed/knn | 12 | 55.278 | 1282.000 | 1601.083 | 23.19× |
| mixed/knnReg | 12 | 51.567 | 1638.000 | 2550.542 | 31.76× |
| mixed/svc | 12 | 75.478 | 10883.250 | 2056.208 | 27.24× |
| mixed/forest | 12 | 59.986 | 16731.959 | 17086.083 | 278.93× |
| mixed/forestReg | 12 | 66.987 | 12610.208 | 16921.417 | 188.25× |
| mixed/gmm | 12 | 17.369 | 197.042 | 715.917 | 11.34× |
| mixed/boost | 12 | 18.628 | 374.041 | 798.750 | 20.08× |
| mixed/nb | 12 | 14.554 | 321.958 | 744.084 | 22.12× |
| one/knn | 12 | 13.479 | 639.125 | 2100.875 | 47.42× |
| one/knnReg | 12 | 13.798 | 1232.500 | 2452.875 | 89.32× |
| one/svc | 12 | 12.828 | 10739.000 | 1830.125 | 142.67× |
| one/forest | 12 | 11.883 | 16501.541 | 18013.708 | 1388.67× |
| one/forestReg | 12 | 11.592 | 16237.833 | 17964.709 | 1400.78× |
| one/gmm | 12 | 11.920 | 184.833 | 1778.875 | 15.51× |
| one/boost | 12 | 11.319 | 232.125 | 1784.291 | 20.51× |
| one/nb | 12 | 11.118 | 311.792 | 1792.041 | 28.04× |
| short/knn | 12 | 14.701 | 605.542 | 602.917 | 41.01× |
| short/knnReg | 12 | 15.093 | 781.291 | 703.583 | 46.62× |
| short/svc | 12 | 25.824 | 402.334 | 455.416 | 15.58× |
| short/forest | 12 | 11.872 | 16494.625 | 16428.750 | 1383.82× |
| short/forestReg | 12 | 13.704 | 16228.541 | 16277.958 | 1184.22× |
| short/gmm | 12 | 1.786 | 72.416 | 126.583 | 40.55× |
| short/boost | 12 | 2.245 | 86.542 | 136.542 | 38.55× |
| short/nb | 12 | 1.070 | 93.125 | 142.334 | 87.03× |
| shuffled/knn | 12 | 31.296 | 1159.500 | 1311.833 | 37.05× |
| shuffled/knnReg | 12 | 30.971 | 1390.250 | 1627.000 | 44.89× |
| shuffled/svc | 12 | 92.193 | 10829.000 | 1311.292 | 14.22× |
| shuffled/forest | 12 | 27.259 | 16475.292 | 17226.125 | 604.40× |
| shuffled/forestReg | 12 | 29.749 | 16342.042 | 17165.083 | 549.33× |
| shuffled/gmm | 12 | 18.244 | 196.791 | 955.709 | 10.79× |
| shuffled/boost | 12 | 16.721 | 702.291 | 969.583 | 42.00× |
| shuffled/nb | 12 | 16.346 | 312.584 | 976.542 | 19.12× |
| shuffledSparse/knn | 12 | 85.049 | 678.750 | 4512.000 | 7.98× |
| shuffledSparse/knnReg | 12 | 82.581 | 1528.333 | 5820.541 | 18.51× |
| shuffledSparse/svc | 12 | 140.993 | 21671.083 | 4814.084 | 34.14× |
| shuffledSparse/forest | 12 | 69.345 | 16248.792 | 20180.875 | 234.32× |
| shuffledSparse/forestReg | 12 | 71.746 | 16170.917 | 20384.208 | 225.39× |
| shuffledSparse/gmm | 12 | 61.052 | 223.875 | 4058.666 | 3.67× |
| shuffledSparse/boost | 12 | 65.252 | 243.333 | 4041.250 | 3.73× |
| shuffledSparse/nb | 12 | 66.272 | 719.875 | 4130.125 | 10.86× |
| sparse/knn | 12 | 43.497 | 899.750 | 4648.708 | 20.69× |
| sparse/knnReg | 12 | 43.646 | 1468.875 | 4912.042 | 33.65× |
| sparse/svc | 12 | 96.282 | 21685.750 | 4957.542 | 51.49× |
| sparse/forest | 12 | 31.717 | 16403.666 | 20429.666 | 517.19× |
| sparse/forestReg | 12 | 35.502 | 16160.542 | 20325.875 | 455.20× |
| sparse/gmm | 12 | 23.588 | 225.125 | 4181.459 | 9.54× |
| sparse/boost | 12 | 22.926 | 234.375 | 4180.834 | 10.22× |
| sparse/nb | 12 | 33.349 | 722.042 | 4211.459 | 21.65× |
| varying/knn | 12 | 524.664 | 1024.667 | 1428.292 | 1.95× |
| varying/knnReg | 12 | 513.052 | 1128.875 | 1684.625 | 2.20× |
| varying/svc | 12 | 824.568 | 10763.666 | 11204.083 | 13.05× |
| varying/forest | 12 | 113.811 | 16372.542 | 16676.375 | 143.86× |
| varying/forestReg | 12 | 126.708 | 16244.166 | 12612.708 | 99.54× |
| varying/gmm | 12 | 40.381 | 188.791 | 661.417 | 4.68× |
| varying/boost | 12 | 40.431 | 574.125 | 865.208 | 14.20× |
| varying/nb | 12 | 23.467 | 310.875 | 748.750 | 13.25× |
| wide/knn | 12 | 44.833 | 937.875 | 3382.583 | 20.92× |
| wide/knnReg | 12 | 44.548 | 1392.667 | 3715.208 | 31.26× |
| wide/svc | 12 | 86.625 | 21732.291 | 3703.750 | 42.76× |
| wide/forest | 12 | 35.459 | 16277.500 | 19186.333 | 459.05× |
| wide/forestReg | 12 | 36.891 | 16247.792 | 19434.500 | 440.43× |
| wide/gmm | 12 | 25.187 | 228.667 | 2934.917 | 9.08× |
| wide/boost | 12 | 24.047 | 281.875 | 2950.042 | 11.72× |
| wide/nb | 12 | 24.791 | 721.833 | 2967.917 | 29.12× |

## Results and limitations

All 88 output arrays matched 658066e68 byte for byte with both builds
at both worker limits. Native serial detection on fully distinct rows
fell from 344.5 to 105.3 ns. The shuffled sparse detector by itself
took longer (839 versus 580 ns), but the added detection work allowed
all eight native prediction calls to reuse results on that batch.
On the serial sparse case, RBF scores fell from 3213.27 to 120.52 µs.
On shuffled sparse rows the same operation improved 20.91×. On fully
distinct inputs, the detector represents only a small fraction of
total prediction time.

## Reproduction

Run at repository root with scikit-learn, NumPy and threadpoolctl installed.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/pre-src" 93455c7a3
git worktree add --detach "$tmp/base" 658066e68
cp "$tmp/base/classic/query_workload_test.go" "$tmp/pre-src/classic/"
cp classic/query_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/pre-src" && go test -tags "$tag" -c ./classic -o "$tmp/pre$tag.test")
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
for phase in before after after before before after after before before after;do
 echo "$phase"
 GOMAXPROCS=1 $tmp/$phase.test -test.run '^$' -test.bench '^BenchmarkQueryDetection$' -test.benchtime 150ms -test.benchmem
done >$tmp/probe.txt
for tag in '' purego;do
 for phase in pre before after after before pre before pre after after pre before pre after before;do
  echo "$phase"
  GOMAXPROCS=12 $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkQueryReuse$/distinct/(forest|forestReg|nb|gmm|boost)$' -test.benchtime 350ms -test.benchmem
 done >$tmp/distinct$tag.txt
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w OMP_NUM_THREADS=$w python3 internal/benchcompare/query_reuse_compare.py "$tmp/after.test" --workers "$w" >$tmp/compare-$w.csv
done
for phase in before after after before before after after before before after;do
 echo "$phase"
 GOMAXPROCS=12 $tmp/${phase}purego.test -test.run '^$' -test.bench '^BenchmarkQueryReuse$/(shuffled|varying|distinct)/(knnReg|svc|forestReg|forest|gmm)$' -test.benchtime 350ms
done >$tmp/repeat.txt
rm "$tmp/pre-src/classic/query_workload_test.go"
git -C "$tmp/base" restore classic/query_workload_test.go
git worktree remove "$tmp/pre-src"
git worktree remove "$tmp/base"
```
