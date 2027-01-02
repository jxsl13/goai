# Reusing split intervals in sparse boosting

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
LightGBM 4.7.0, NumPy 2.5.1 and SciPy 1.18.0. The [fixtures](../../../../../classic/gbm_sparse_workload_test.go)
use 1024 held-out observations. The [query benchmarks](../../../../../classic/gbm_query_workload_test.go)
vary declared feature count, tree depth, rounds and query density.

## Method

The ensemble can only distinguish feature values separated by a
split threshold. For each tested feature the scorer sorts the
distinct thresholds. The interval containing zero includes its
upper endpoint and excludes its lower endpoint. Values in this
interval always follow the same branches as a missing feature.

For up to 64 distinct cuts across all features, one bit per cut
records which decisions differ from the zero projection. The scorer
uses the hash to locate a slot and checks the full decision mask
before returning a saved score. Above 64 cuts, the all-zero projection
and single effective feature intervals have independent keys.
Rows with multiple effective features then use an independent walk.

Every miss visits the trees in the original order. Workers share
only the read-only projection. Each worker uses a 1024-entry table
of row positions and decision masks. No query data survives the
call. The zero intervals and feature thresholds are recomputed
for each eligible batch.

Reuse is considered for at least 512 queries, 64 or more features,
fewer than 17 stored entries per row on average and 8 to 256 trees.
There must be at least 16 queries per tree. Longer packed ensembles
can require 64 queries per tree on parallel ARM64 builds. Short
packed ensembles can run on one worker to share cached scores.
A sample of 32 rows screens out batches with many active columns.
The table allows 1024 keys including zero. Failed projections,
oversized tables and unsuitable batches retain the previous paths.

## Paired Go measurements

Timings in microseconds cover one prediction batch including
validation, projection and output. Reg measures PredictCSR and
cls measures PredictProbaCSR. Exact and hist identify twelve-round
models. For a depth case the numeric suite gives the declared
column count. For sparse and mixed it gives the number of boosting
rounds. Mixed fills the first five coordinates on every query.
The longer ensembles are Go-only controls.

Ratios divide prior (a8c9288e3) by new. Each median uses three
interleaved 120 ms samples per binary on identical fixtures.
Worker limits set GOMAXPROCS. Bytes per call exclude retained
scratch after warm-up.

| Suite | Case | Output | Build | Workers | Prior µs | New µs | Ratio | Prior B | New B |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| exact | narrow | reg | native | 1 | 34.0 | 29.4 | 1.16× | 9300 | 8421 |
| exact | narrow | cls | native | 1 | 40.9 | 34.8 | 1.18× | 9296 | 8416 |
| exact | topics | reg | native | 1 | 38.0 | 34.3 | 1.11× | 9313 | 8422 |
| exact | topics | cls | native | 1 | 45.1 | 40.6 | 1.11× | 9296 | 8416 |
| exact | wide | reg | native | 1 | 38.4 | 31.3 | 1.23× | 9365 | 8421 |
| exact | wide | cls | native | 1 | 44.9 | 37.0 | 1.21× | 9296 | 8416 |
| exact | quantized | reg | native | 1 | 85.0 | 46.3 | 1.84× | 9335 | 8427 |
| exact | quantized | cls | native | 1 | 89.5 | 50.8 | 1.76× | 9296 | 8416 |
| exact | sample | reg | native | 1 | 35.6 | 34.0 | 1.05× | 9308 | 8422 |
| exact | sample | cls | native | 1 | 42.3 | 43.6 | 0.97× | 9296 | 9327 |
| exact | flags | reg | native | 1 | 37.5 | 28.3 | 1.33× | 9313 | 8421 |
| exact | flags | cls | native | 1 | 44.8 | 41.4 | 1.08× | 9296 | 8416 |
| exact | control | reg | native | 1 | 88.1 | 88.2 | 1.00× | 8400 | 8416 |
| exact | control | cls | native | 1 | 94.5 | 95.6 | 0.99× | 8400 | 8416 |
| hist | narrow | reg | native | 1 | 33.9 | 31.6 | 1.08× | 9300 | 8422 |
| hist | narrow | cls | native | 1 | 41.0 | 34.8 | 1.18× | 9296 | 8416 |
| hist | topics | reg | native | 1 | 37.9 | 37.1 | 1.02× | 9313 | 8422 |
| hist | topics | cls | native | 1 | 45.4 | 39.7 | 1.14× | 9296 | 8416 |
| hist | wide | reg | native | 1 | 38.2 | 32.1 | 1.19× | 9365 | 8421 |
| hist | wide | cls | native | 1 | 44.4 | 37.8 | 1.17× | 9296 | 8416 |
| hist | quantized | reg | native | 1 | 84.7 | 44.6 | 1.90× | 9335 | 8427 |
| hist | quantized | cls | native | 1 | 87.6 | 92.2 | 0.95× | 9296 | 9355 |
| hist | sample | reg | native | 1 | 35.5 | 36.7 | 0.97× | 9308 | 8422 |
| hist | sample | cls | native | 1 | 42.3 | 43.6 | 0.97× | 9296 | 9327 |
| hist | flags | reg | native | 1 | 37.5 | 27.3 | 1.38× | 9313 | 8420 |
| hist | flags | cls | native | 1 | 44.2 | 43.7 | 1.01× | 9296 | 8416 |
| hist | control | reg | native | 1 | 88.0 | 87.4 | 1.01× | 8400 | 8416 |
| hist | control | cls | native | 1 | 95.4 | 96.5 | 0.99× | 8400 | 8416 |
| 2049 | depth3 | reg | native | 1 | 51.4 | 31.6 | 1.63× | 8404 | 8421 |
| 2049 | depth3 | cls | native | 1 | 61.7 | 37.1 | 1.66× | 8400 | 8416 |
| 2049 | depth5 | reg | native | 1 | 87.0 | 54.3 | 1.60× | 8425 | 8434 |
| 2049 | depth5 | cls | native | 1 | 90.2 | 51.9 | 1.74× | 8400 | 8416 |
| 16384 | depth3 | reg | native | 1 | 51.0 | 44.8 | 1.14× | 8400 | 8416 |
| 16384 | depth3 | cls | native | 1 | 60.9 | 49.8 | 1.22× | 8400 | 8416 |
| 16384 | depth5 | reg | native | 1 | 86.3 | 75.7 | 1.14× | 8400 | 8416 |
| 16384 | depth5 | cls | native | 1 | 90.8 | 67.8 | 1.34× | 8400 | 8416 |
| 10000000 | depth3 | reg | native | 1 | 51.8 | 46.5 | 1.11× | 8400 | 8416 |
| 10000000 | depth3 | cls | native | 1 | 60.6 | 50.0 | 1.21× | 8400 | 8416 |
| 10000000 | depth5 | reg | native | 1 | 85.9 | 70.1 | 1.23× | 8400 | 8416 |
| 10000000 | depth5 | cls | native | 1 | 90.6 | 67.5 | 1.34× | 8400 | 8416 |
| 32 | sparse | reg | native | 1 | 66.4 | 49.4 | 1.35× | 9296 | 8416 |
| 32 | sparse | cls | native | 1 | 74.9 | 55.1 | 1.36× | 9296 | 8416 |
| 32 | mixed | reg | native | 1 | 73.9 | 74.9 | 0.99× | 9296 | 9312 |
| 32 | mixed | cls | native | 1 | 83.9 | 85.0 | 0.99× | 9296 | 9312 |
| 96 | sparse | reg | native | 1 | 170.8 | 171.1 | 1.00× | 9296 | 9312 |
| 96 | sparse | cls | native | 1 | 185.8 | 185.0 | 1.00× | 9296 | 9312 |
| 96 | mixed | reg | native | 1 | 178.5 | 177.9 | 1.00× | 9296 | 9312 |
| 96 | mixed | cls | native | 1 | 194.1 | 192.8 | 1.01× | 9296 | 9312 |
| 192 | sparse | reg | native | 1 | 329.9 | 325.3 | 1.01× | 9296 | 9312 |
| 192 | sparse | cls | native | 1 | 339.3 | 337.6 | 1.01× | 9296 | 9312 |
| 192 | mixed | reg | native | 1 | 337.4 | 333.2 | 1.01× | 9296 | 9312 |
| 192 | mixed | cls | native | 1 | 347.4 | 344.2 | 1.01× | 9296 | 9312 |
| exact | narrow | reg | native | 12 | 33.3 | 30.0 | 1.11× | 19459 | 8426 |
| exact | narrow | cls | native | 12 | 40.6 | 35.6 | 1.14× | 19512 | 8432 |
| exact | topics | reg | native | 12 | 36.8 | 34.9 | 1.06× | 20963 | 8432 |
| exact | topics | cls | native | 12 | 44.3 | 41.1 | 1.08× | 20669 | 8434 |
| exact | wide | reg | native | 12 | 37.0 | 32.1 | 1.15× | 28592 | 8426 |
| exact | wide | cls | native | 12 | 44.0 | 37.6 | 1.17× | 29146 | 8433 |
| exact | quantized | reg | native | 12 | 57.4 | 51.0 | 1.12× | 21880 | 8452 |
| exact | quantized | cls | native | 12 | 67.7 | 58.7 | 1.15× | 20946 | 8450 |
| exact | sample | reg | native | 12 | 35.0 | 34.6 | 1.01× | 20525 | 8426 |
| exact | sample | cls | native | 12 | 42.1 | 43.5 | 0.97× | 20301 | 20412 |
| exact | flags | reg | native | 12 | 36.7 | 28.1 | 1.30× | 20943 | 8434 |
| exact | flags | cls | native | 12 | 43.6 | 40.8 | 1.07× | 20836 | 8427 |
| exact | control | reg | native | 12 | 93.3 | 93.4 | 1.00× | 8416 | 8432 |
| exact | control | cls | native | 12 | 100.1 | 100.8 | 0.99× | 8416 | 8432 |
| hist | narrow | reg | native | 12 | 33.8 | 32.0 | 1.06× | 19510 | 8426 |
| hist | narrow | cls | native | 12 | 40.9 | 35.1 | 1.16× | 19535 | 8426 |
| hist | topics | reg | native | 12 | 36.7 | 37.7 | 0.97× | 21081 | 8433 |
| hist | topics | cls | native | 12 | 44.5 | 40.1 | 1.11× | 20709 | 8441 |
| hist | wide | reg | native | 12 | 36.9 | 32.4 | 1.14× | 27844 | 8431 |
| hist | wide | cls | native | 12 | 44.4 | 38.4 | 1.15× | 29275 | 8427 |
| hist | quantized | reg | native | 12 | 57.2 | 51.1 | 1.12× | 21521 | 8450 |
| hist | quantized | cls | native | 12 | 67.0 | 69.2 | 0.97× | 21328 | 21842 |
| hist | sample | reg | native | 12 | 35.0 | 36.7 | 0.95× | 20526 | 8433 |
| hist | sample | cls | native | 12 | 42.4 | 43.7 | 0.97× | 20354 | 20631 |
| hist | flags | reg | native | 12 | 36.7 | 27.0 | 1.36× | 20868 | 8434 |
| hist | flags | cls | native | 12 | 43.5 | 43.3 | 1.01× | 21000 | 8435 |
| hist | control | reg | native | 12 | 93.3 | 93.2 | 1.00× | 8416 | 8432 |
| hist | control | cls | native | 12 | 100.4 | 101.3 | 0.99× | 8416 | 8432 |
| 2049 | depth3 | reg | native | 12 | 48.9 | 32.3 | 1.52× | 8420 | 8422 |
| 2049 | depth3 | cls | native | 12 | 60.8 | 37.6 | 1.62× | 8421 | 8423 |
| 2049 | depth5 | reg | native | 12 | 64.0 | 58.0 | 1.10× | 8438 | 8460 |
| 2049 | depth5 | cls | native | 12 | 71.0 | 59.5 | 1.19× | 8425 | 8446 |
| 16384 | depth3 | reg | native | 12 | 48.2 | 44.7 | 1.08× | 8420 | 8424 |
| 16384 | depth3 | cls | native | 12 | 60.4 | 49.1 | 1.23× | 8421 | 8417 |
| 16384 | depth5 | reg | native | 12 | 64.2 | 66.2 | 0.97× | 8438 | 8464 |
| 16384 | depth5 | cls | native | 12 | 70.9 | 63.9 | 1.11× | 8425 | 8447 |
| 10000000 | depth3 | reg | native | 12 | 48.1 | 46.8 | 1.03× | 8420 | 8425 |
| 10000000 | depth3 | cls | native | 12 | 58.7 | 50.0 | 1.17× | 8416 | 8425 |
| 10000000 | depth5 | reg | native | 12 | 63.7 | 66.9 | 0.95× | 8438 | 8463 |
| 10000000 | depth5 | cls | native | 12 | 71.1 | 65.8 | 1.08× | 8425 | 8448 |
| 32 | sparse | reg | native | 12 | 46.4 | 46.6 | 1.00× | 19938 | 20024 |
| 32 | sparse | cls | native | 12 | 59.4 | 60.0 | 0.99× | 19789 | 19498 |
| 32 | mixed | reg | native | 12 | 53.3 | 53.7 | 0.99× | 19743 | 19770 |
| 32 | mixed | cls | native | 12 | 67.6 | 67.4 | 1.00× | 19915 | 19918 |
| 96 | sparse | reg | native | 12 | 85.7 | 85.5 | 1.00× | 19325 | 19340 |
| 96 | sparse | cls | native | 12 | 96.8 | 97.2 | 1.00× | 19169 | 19185 |
| 96 | mixed | reg | native | 12 | 91.2 | 91.1 | 1.00× | 19169 | 19185 |
| 96 | mixed | cls | native | 12 | 99.1 | 99.6 | 1.00× | 19169 | 19185 |
| 192 | sparse | reg | native | 12 | 110.2 | 110.3 | 1.00× | 19169 | 19388 |
| 192 | sparse | cls | native | 12 | 120.4 | 120.4 | 1.00× | 19389 | 19185 |
| 192 | mixed | reg | native | 12 | 114.8 | 115.1 | 1.00× | 19169 | 19185 |
| 192 | mixed | cls | native | 12 | 123.4 | 123.4 | 1.00× | 19169 | 19185 |
| exact | narrow | reg | purego | 1 | 64.7 | 30.4 | 2.13× | 9303 | 8421 |
| exact | narrow | cls | purego | 1 | 71.9 | 36.2 | 1.98× | 9296 | 8416 |
| exact | topics | reg | purego | 1 | 68.8 | 35.0 | 1.97× | 9327 | 8422 |
| exact | topics | cls | purego | 1 | 75.7 | 41.8 | 1.81× | 9296 | 8416 |
| exact | wide | reg | purego | 1 | 68.8 | 32.2 | 2.13× | 9421 | 8422 |
| exact | wide | cls | purego | 1 | 77.6 | 37.8 | 2.05× | 9296 | 8416 |
| exact | quantized | reg | purego | 1 | 88.0 | 48.3 | 1.82× | 9336 | 8427 |
| exact | quantized | cls | purego | 1 | 92.6 | 54.0 | 1.71× | 9296 | 8416 |
| exact | sample | reg | purego | 1 | 66.1 | 35.1 | 1.88× | 9318 | 8422 |
| exact | sample | cls | purego | 1 | 73.3 | 74.6 | 0.98× | 9296 | 9338 |
| exact | flags | reg | purego | 1 | 68.3 | 28.4 | 2.40× | 9327 | 8421 |
| exact | flags | cls | purego | 1 | 74.9 | 41.2 | 1.82× | 9296 | 8416 |
| exact | control | reg | purego | 1 | 111.7 | 117.5 | 0.95× | 8400 | 8416 |
| exact | control | cls | purego | 1 | 120.1 | 127.0 | 0.95× | 8400 | 8416 |
| hist | narrow | reg | purego | 1 | 64.4 | 32.1 | 2.01× | 9303 | 8422 |
| hist | narrow | cls | purego | 1 | 71.5 | 35.7 | 2.00× | 9296 | 8416 |
| hist | topics | reg | purego | 1 | 68.7 | 38.1 | 1.80× | 9327 | 8422 |
| hist | topics | cls | purego | 1 | 75.7 | 40.9 | 1.85× | 9296 | 8416 |
| hist | wide | reg | purego | 1 | 68.9 | 32.7 | 2.11× | 9420 | 8422 |
| hist | wide | cls | purego | 1 | 76.7 | 38.7 | 1.98× | 9296 | 8416 |
| hist | quantized | reg | purego | 1 | 87.7 | 47.9 | 1.83× | 9336 | 8427 |
| hist | quantized | cls | purego | 1 | 90.6 | 92.6 | 0.98× | 9296 | 9355 |
| hist | sample | reg | purego | 1 | 66.4 | 37.1 | 1.79× | 9318 | 8422 |
| hist | sample | cls | purego | 1 | 73.3 | 74.5 | 0.98× | 9296 | 9338 |
| hist | flags | reg | purego | 1 | 68.1 | 27.5 | 2.48× | 9327 | 8421 |
| hist | flags | cls | purego | 1 | 75.0 | 43.3 | 1.73× | 9296 | 8416 |
| hist | control | reg | purego | 1 | 111.4 | 117.7 | 0.95× | 8400 | 8416 |
| hist | control | cls | purego | 1 | 119.5 | 126.7 | 0.94× | 8400 | 8416 |
| 2049 | depth3 | reg | purego | 1 | 83.4 | 32.6 | 2.56× | 8406 | 8421 |
| 2049 | depth3 | cls | purego | 1 | 93.2 | 37.8 | 2.46× | 8400 | 8416 |
| 2049 | depth5 | reg | purego | 1 | 171.8 | 55.1 | 3.12× | 8450 | 8434 |
| 2049 | depth5 | cls | purego | 1 | 174.1 | 52.7 | 3.31× | 8400 | 8416 |
| 16384 | depth3 | reg | purego | 1 | 83.5 | 45.0 | 1.86× | 8400 | 8416 |
| 16384 | depth3 | cls | purego | 1 | 92.8 | 48.4 | 1.92× | 8400 | 8416 |
| 16384 | depth5 | reg | purego | 1 | 171.5 | 74.0 | 2.32× | 8400 | 8416 |
| 16384 | depth5 | cls | purego | 1 | 175.4 | 69.0 | 2.54× | 8400 | 8416 |
| 10000000 | depth3 | reg | purego | 1 | 83.2 | 45.8 | 1.82× | 8400 | 8416 |
| 10000000 | depth3 | cls | purego | 1 | 92.2 | 48.8 | 1.89× | 8400 | 8416 |
| 10000000 | depth5 | reg | purego | 1 | 170.7 | 71.2 | 2.40× | 8400 | 8416 |
| 10000000 | depth5 | cls | purego | 1 | 174.8 | 69.0 | 2.53× | 8400 | 8416 |
| 32 | sparse | reg | purego | 1 | 146.8 | 51.6 | 2.84× | 9296 | 8416 |
| 32 | sparse | cls | purego | 1 | 160.1 | 57.5 | 2.78× | 9296 | 8416 |
| 32 | mixed | reg | purego | 1 | 154.9 | 156.2 | 0.99× | 9296 | 9312 |
| 32 | mixed | cls | purego | 1 | 166.9 | 168.5 | 0.99× | 9296 | 9312 |
| 96 | sparse | reg | purego | 1 | 419.0 | 415.6 | 1.01× | 9296 | 9312 |
| 96 | sparse | cls | purego | 1 | 440.8 | 435.0 | 1.01× | 9296 | 9312 |
| 96 | mixed | reg | purego | 1 | 428.1 | 425.0 | 1.01× | 9296 | 9312 |
| 96 | mixed | cls | purego | 1 | 450.5 | 444.1 | 1.01× | 9296 | 9312 |
| 192 | sparse | reg | purego | 1 | 845.0 | 832.4 | 1.02× | 9296 | 9312 |
| 192 | sparse | cls | purego | 1 | 857.8 | 849.5 | 1.01× | 9296 | 9312 |
| 192 | mixed | reg | purego | 1 | 855.0 | 842.6 | 1.01× | 9296 | 9312 |
| 192 | mixed | cls | purego | 1 | 869.3 | 858.1 | 1.01× | 9296 | 9312 |
| exact | narrow | reg | purego | 12 | 45.6 | 30.1 | 1.51× | 19508 | 8431 |
| exact | narrow | cls | purego | 12 | 59.0 | 35.4 | 1.67× | 19519 | 8426 |
| exact | topics | reg | purego | 12 | 48.8 | 35.0 | 1.39× | 21057 | 8432 |
| exact | topics | cls | purego | 12 | 61.1 | 41.3 | 1.48× | 21023 | 8428 |
| exact | wide | reg | purego | 12 | 47.6 | 32.1 | 1.49× | 29517 | 8426 |
| exact | wide | cls | purego | 12 | 62.1 | 37.6 | 1.65× | 28684 | 8433 |
| exact | quantized | reg | purego | 12 | 57.1 | 52.2 | 1.10× | 21605 | 8451 |
| exact | quantized | cls | purego | 12 | 67.7 | 60.3 | 1.12× | 21092 | 8436 |
| exact | sample | reg | purego | 12 | 46.1 | 34.7 | 1.33× | 20651 | 8432 |
| exact | sample | cls | purego | 12 | 59.1 | 58.3 | 1.01× | 20490 | 20314 |
| exact | flags | reg | purego | 12 | 47.7 | 28.3 | 1.69× | 21143 | 8430 |
| exact | flags | cls | purego | 12 | 60.2 | 41.0 | 1.47× | 20977 | 8434 |
| exact | control | reg | purego | 12 | 103.9 | 109.9 | 0.95× | 8416 | 8432 |
| exact | control | cls | purego | 12 | 111.2 | 118.3 | 0.94× | 8416 | 8432 |
| hist | narrow | reg | purego | 12 | 44.7 | 32.2 | 1.39× | 19574 | 8426 |
| hist | narrow | cls | purego | 12 | 57.7 | 35.0 | 1.65× | 19477 | 8432 |
| hist | topics | reg | purego | 12 | 48.1 | 37.5 | 1.28× | 21090 | 8427 |
| hist | topics | cls | purego | 12 | 60.6 | 40.4 | 1.50× | 20822 | 8434 |
| hist | wide | reg | purego | 12 | 46.9 | 32.6 | 1.44× | 28853 | 8431 |
| hist | wide | cls | purego | 12 | 61.8 | 38.6 | 1.60× | 28460 | 8440 |
| hist | quantized | reg | purego | 12 | 57.2 | 52.6 | 1.09× | 21430 | 8450 |
| hist | quantized | cls | purego | 12 | 67.5 | 68.8 | 0.98× | 21486 | 21218 |
| hist | sample | reg | purego | 12 | 45.9 | 36.8 | 1.25× | 20547 | 8427 |
| hist | sample | cls | purego | 12 | 61.3 | 58.3 | 1.05× | 20394 | 20384 |
| hist | flags | reg | purego | 12 | 47.9 | 27.1 | 1.76× | 21159 | 8429 |
| hist | flags | cls | purego | 12 | 60.2 | 43.0 | 1.40× | 21058 | 8427 |
| hist | control | reg | purego | 12 | 103.5 | 109.7 | 0.94× | 8416 | 8432 |
| hist | control | cls | purego | 12 | 111.4 | 118.0 | 0.94× | 8416 | 8432 |
| 2049 | depth3 | reg | purego | 12 | 59.6 | 32.6 | 1.83× | 8421 | 8422 |
| 2049 | depth3 | cls | purego | 12 | 68.0 | 37.6 | 1.81× | 8422 | 8423 |
| 2049 | depth5 | reg | purego | 12 | 83.7 | 57.8 | 1.45× | 8445 | 8460 |
| 2049 | depth5 | cls | purego | 12 | 91.2 | 59.5 | 1.53× | 8417 | 8446 |
| 16384 | depth3 | reg | purego | 12 | 59.0 | 44.5 | 1.33× | 8419 | 8424 |
| 16384 | depth3 | cls | purego | 12 | 68.0 | 48.3 | 1.41× | 8422 | 8417 |
| 16384 | depth5 | reg | purego | 12 | 83.5 | 65.4 | 1.28× | 8444 | 8463 |
| 16384 | depth5 | cls | purego | 12 | 91.0 | 63.6 | 1.43× | 8417 | 8447 |
| 10000000 | depth3 | reg | purego | 12 | 58.9 | 45.7 | 1.29× | 8421 | 8425 |
| 10000000 | depth3 | cls | purego | 12 | 69.5 | 48.6 | 1.43× | 8422 | 8425 |
| 10000000 | depth5 | reg | purego | 12 | 83.5 | 66.8 | 1.25× | 8444 | 8464 |
| 10000000 | depth5 | cls | purego | 12 | 91.1 | 65.0 | 1.40× | 8428 | 8447 |
| 32 | sparse | reg | purego | 12 | 74.1 | 59.9 | 1.24× | 20105 | 8446 |
| 32 | sparse | cls | purego | 12 | 91.7 | 65.7 | 1.40× | 19332 | 8447 |
| 32 | mixed | reg | purego | 12 | 78.6 | 81.6 | 0.96× | 20171 | 19203 |
| 32 | mixed | cls | purego | 12 | 91.0 | 91.2 | 1.00× | 19169 | 19205 |
| 96 | sparse | reg | purego | 12 | 117.9 | 117.9 | 1.00× | 19386 | 19401 |
| 96 | sparse | cls | purego | 12 | 130.5 | 130.3 | 1.00× | 19169 | 19422 |
| 96 | mixed | reg | purego | 12 | 123.1 | 122.9 | 1.00× | 19169 | 19185 |
| 96 | mixed | cls | purego | 12 | 135.0 | 134.9 | 1.00× | 19413 | 19185 |
| 192 | sparse | reg | purego | 12 | 205.3 | 210.2 | 0.98× | 19938 | 19572 |
| 192 | sparse | cls | purego | 12 | 230.8 | 232.2 | 0.99× | 19170 | 19186 |
| 192 | mixed | reg | purego | 12 | 217.1 | 218.0 | 1.00× | 19170 | 19186 |
| 192 | mixed | cls | purego | 12 | 235.0 | 240.4 | 0.98× | 19170 | 19195 |

## External controls

The [driver](../../../gbm_sparse_predict.py) uses the same queries
with one worker. Times are median microseconds for preconverted
CSR queries. The Python APIs use float32 inputs, GoAI uses float64.
Library fitting is outside the timer. Python medians use eleven
calls after warm-up. GoAI uses the paired native samples above.
Ratios divide the faster external time by GoAI time.

The models share learning rate, round count, depth, seed and
subsample settings. Scikit-learn uses standard gradient boosting,
LightGBM uses histogram splits and GoAI uses the specified builder.
Tree structures can differ. Regression quality is R² and binary
quality is accuracy after thresholding probability at 0.5. Both
metrics use the held-out split. The ten-million-column case is
a Go-only scaling check. See the [external CSV](bpext.csv).

| Suite | Case | Output | GoAI | sklearn | LightGBM | Ratio | Go quality | sklearn quality | LightGBM quality |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| exact | control | reg | 88.2 | 203.9 | 385.6 | 2.31× | 0.7353 | 0.7353 | 0.7348 |
| exact | control | cls | 95.6 | 230.9 | 413.0 | 2.42× | 0.9180 | 0.9229 | 0.9238 |
| exact | flags | reg | 28.3 | 143.5 | 316.4 | 5.08× | 0.9201 | 0.9201 | 0.9201 |
| exact | flags | cls | 41.4 | 157.8 | 319.1 | 3.81× | 1.0000 | 1.0000 | 1.0000 |
| exact | narrow | reg | 29.4 | 155.9 | 311.2 | 5.31× | 0.7898 | 0.7898 | 0.7927 |
| exact | narrow | cls | 34.8 | 178.2 | 338.1 | 5.12× | 0.7256 | 0.7256 | 0.7256 |
| exact | quantized | reg | 46.3 | 173.0 | 360.5 | 3.74× | 0.8771 | 0.8759 | 0.8740 |
| exact | quantized | cls | 50.8 | 194.9 | 383.2 | 3.84× | 0.7051 | 0.7051 | 0.7021 |
| exact | sample | reg | 34.0 | 151.5 | 317.4 | 4.45× | 0.7810 | 0.7879 | 0.7823 |
| exact | sample | cls | 43.6 | 178.5 | 341.0 | 4.10× | 0.7061 | 0.7041 | 0.7061 |
| exact | topics | reg | 34.3 | 154.6 | 315.2 | 4.51× | 0.7917 | 0.7917 | 0.7919 |
| exact | topics | cls | 40.6 | 182.1 | 341.5 | 4.48× | 0.7119 | 0.7119 | 0.7119 |
| exact | wide | reg | 31.3 | 149.9 | 311.1 | 4.79× | 0.7962 | 0.7962 | 0.7976 |
| exact | wide | cls | 37.0 | 171.6 | 338.9 | 4.64× | 0.6992 | 0.6992 | 0.7002 |
| 2049 | depth3 | reg | 31.6 | 149.7 | 317.6 | 4.74× | 0.7962 | 0.7962 | 0.7976 |
| 2049 | depth3 | cls | 37.1 | 173.2 | 342.0 | 4.67× | 0.6992 | 0.6992 | 0.7002 |
| 16384 | depth3 | reg | 44.8 | 152.0 | 316.7 | 3.40× | 0.7962 | 0.7962 | 0.7976 |
| 16384 | depth3 | cls | 49.8 | 174.8 | 345.4 | 3.51× | 0.6992 | 0.6992 | 0.7002 |
| hist | control | reg | 87.4 | 201.9 | 384.0 | 2.31× | 0.7370 | 0.7353 | 0.7348 |
| hist | control | cls | 96.5 | 229.5 | 413.6 | 2.38× | 0.9277 | 0.9229 | 0.9238 |
| hist | flags | reg | 27.3 | 143.7 | 313.7 | 5.27× | 0.9201 | 0.9201 | 0.9201 |
| hist | flags | cls | 43.7 | 161.3 | 326.4 | 3.69× | 1.0000 | 1.0000 | 1.0000 |
| hist | narrow | reg | 31.6 | 155.4 | 310.9 | 4.92× | 0.7846 | 0.7898 | 0.7927 |
| hist | narrow | cls | 34.8 | 175.6 | 333.0 | 5.04× | 0.7246 | 0.7256 | 0.7256 |
| hist | quantized | reg | 44.6 | 176.6 | 359.2 | 3.96× | 0.8709 | 0.8759 | 0.8740 |
| hist | quantized | cls | 92.2 | 194.8 | 382.4 | 2.11× | 0.7041 | 0.7051 | 0.7021 |
| hist | sample | reg | 36.7 | 153.2 | 314.2 | 4.18× | 0.7856 | 0.7879 | 0.7823 |
| hist | sample | cls | 43.6 | 179.4 | 336.2 | 4.12× | 0.7041 | 0.7041 | 0.7061 |
| hist | topics | reg | 37.1 | 154.0 | 314.6 | 4.15× | 0.7928 | 0.7917 | 0.7919 |
| hist | topics | cls | 39.7 | 176.6 | 340.3 | 4.45× | 0.7100 | 0.7119 | 0.7119 |
| hist | wide | reg | 32.1 | 150.0 | 310.5 | 4.67× | 0.7925 | 0.7962 | 0.7976 |
| hist | wide | cls | 37.8 | 173.9 | 339.9 | 4.60× | 0.7002 | 0.6992 | 0.7002 |
| 2049 | depth5 | reg | 54.3 | 209.4 | 408.2 | 3.85× | 0.8823 | 0.8823 | 0.8804 |
| 2049 | depth5 | cls | 51.9 | 221.7 | 435.2 | 4.28× | 0.6953 | 0.6953 | 0.6982 |
| 16384 | depth5 | reg | 75.7 | 214.9 | 409.3 | 2.84× | 0.8823 | 0.8823 | 0.8804 |
| 16384 | depth5 | cls | 67.8 | 223.9 | 438.2 | 3.30× | 0.6953 | 0.6953 | 0.6982 |

In the native one-worker run, exact quantized regression improved
1.84× over prior GoAI. The 2049-column depth-five regressor took
54.3 µs against 209.4 µs for scikit-learn and 408.2 µs for LightGBM.
GoAI and scikit-learn both scored 0.8823 R². Results varied across
worker limits and model types. The ten-million-column depth-five
regressor was 5% slower at twelve native workers. Several portable
dense controls measured 0.94× even though they bypass interval reuse.

## Verification

The [interval tests](../../../../../classic/gbm_intervals_test.go)
cover values immediately below, at and above thresholds, duplicate
cuts, the direct lookup boundary, signed zero, multiple active
features and table limits. Additional tests force mask collisions,
exercise the 64th bit and run concurrent scoring on a shared model. The [projection tests](../../../../../classic/gbm_query_test.go)
also compare expanded widths with compact models. Each longer
ensemble checks regression, probabilities and labels against dense
queries before timing. Original exact and histogram exports matched
the prior build byte for byte in both builds at both worker limits.

| Workers | Native | Pure Go |
|---|---|---|
| 1 | [log](bp-p1.txt) | [log](bppurego-p1.txt) |
| 12 | [log](bp-p12.txt) | [log](bppurego-p12.txt) |

## Reproduction

Run at the repository root with the packages above, xgboost for
the shared model helper and threadpoolctl installed. Use the same
workload definitions and parity helper on both revisions.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" a8c9288e3
cp classic/gbm_query_workload_test.go classic/gbm_csr_test.go "$tmp/prior/classic/"
for tag in '' purego;do
 (cd "$tmp/prior" && go test -tags="$tag" -c ./classic -o "$tmp/bpbase$tag.test")
done
git -C "$tmp/prior" restore classic/gbm_query_workload_test.go classic/gbm_csr_test.go
git worktree remove "$tmp/prior"
mkdir -p $tmp/bpprev $tmp/bpout
for tag in '' purego;do
 go test -tags="$tag" ./classic -run 'GBM|Boost'
 go test -tags="$tag" -c ./classic -o $tmp/bpnew$tag.test
 for p in 1 12;do
  for suite in CSRBoost CSRHistogram;do
   GOMAXPROCS=$p GOAI_BOOST_SPARSE=$tmp/bpprev $tmp/bpbase$tag.test -test.run "^TestExport$suite$"
   GOMAXPROCS=$p GOAI_BOOST_SPARSE=$tmp/bpout $tmp/bpnew$tag.test -test.run "^TestExport$suite$"
   diff -qr $tmp/bpprev $tmp/bpout
  done
  for phase in base new new base base new;do
   echo $phase
   GOMAXPROCS=$p $tmp/bp$phase$tag.test -test.run '^$' -test.bench '^BenchmarkBoostQuery(CSR|Width|Rounds)$' -test.benchmem -test.benchtime 120ms
  done >$tmp/bp$tag-p$p.txt
 done
done
python3 internal/benchcompare/gbm_sparse_predict.py "$tmp/bpnew.test" >"$tmp/bpext.csv"
```
