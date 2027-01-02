# Compressed queries for gradient boosting

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
LightGBM 4.7.0, NumPy 2.5.1 and SciPy 1.18.0. The [fixtures](../../../../../classic/gbm_sparse_workload_test.go)
use twelve boosting rounds and 1024 held-out observations. The
[width cases](../../../../../classic/gbm_query_workload_test.go)
spread the original 1024 features across larger column spaces,
preserving feature order and the number of stored values.
They use exact splits at depths three and five.

## Method

After validation, fully populated CSR can pass row views to the
dense scorer. For at least 64 queries with more than 2048 features
and at most 128 stored entries per row on average, the scorer can
project onto only the features tested by the model. This path
handles ensembles of four to 256 trees. One projection per call
maps feature IDs into a compact range and copies the split metadata.
It checks each key, limits probe length to twelve and falls back
to the existing sparse walk if the model exceeds 256 distinct
features or 1024 pointer-tree nodes or the table cannot fit a key.

Workers gather up to 32 projected rows in 64 KiB of local storage.
Packed trees retain the shallow kernel. Other trees use the
forest batch traversal, adding contributions in boosting order.
The projection pool retains only internal metadata. No query or
model references enter the pool.

## Paired Go measurements

Timings in microseconds cover one prediction batch including
validation, projection and output. Reg measures PredictCSR and
cls measures PredictProbaCSR. Exact and hist identify the split
builder. A numeric suite gives the declared column count.
Ratios divide prior (c4c093895) by new. Each median uses three
interleaved 120 ms samples per binary on identical fixtures.
Worker limits set GOMAXPROCS. Bytes per call exclude retained
scratch after warm-up.

| Suite | Case | Output | Build | Workers | Prior µs | New µs | Ratio | Prior B | New B |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| exact | narrow | reg | native | 1 | 34.4 | 34.0 | 1.01× | 9284 | 9300 |
| exact | narrow | cls | native | 1 | 41.1 | 40.9 | 1.01× | 9280 | 9296 |
| exact | topics | reg | native | 1 | 38.5 | 37.9 | 1.01× | 9297 | 9313 |
| exact | topics | cls | native | 1 | 45.2 | 45.1 | 1.00× | 9280 | 9296 |
| exact | wide | reg | native | 1 | 38.7 | 38.5 | 1.01× | 9349 | 9365 |
| exact | wide | cls | native | 1 | 44.9 | 44.6 | 1.01× | 9280 | 9296 |
| exact | quantized | reg | native | 1 | 85.9 | 87.9 | 0.98× | 9320 | 9337 |
| exact | quantized | cls | native | 1 | 90.4 | 92.7 | 0.98× | 9280 | 9296 |
| exact | sample | reg | native | 1 | 35.7 | 35.5 | 1.00× | 9292 | 9308 |
| exact | sample | cls | native | 1 | 42.7 | 42.3 | 1.01× | 9280 | 9296 |
| exact | flags | reg | native | 1 | 37.6 | 37.4 | 1.01× | 9297 | 9313 |
| exact | flags | cls | native | 1 | 44.2 | 44.0 | 1.00× | 9280 | 9296 |
| exact | control | reg | native | 1 | 142.7 | 86.0 | 1.66× | 9296 | 8400 |
| exact | control | cls | native | 1 | 147.7 | 92.1 | 1.60× | 9280 | 8400 |
| hist | narrow | reg | native | 1 | 34.2 | 34.5 | 0.99× | 9284 | 9300 |
| hist | narrow | cls | native | 1 | 41.2 | 41.0 | 1.00× | 9280 | 9296 |
| hist | topics | reg | native | 1 | 38.3 | 38.0 | 1.01× | 9297 | 9313 |
| hist | topics | cls | native | 1 | 45.2 | 44.9 | 1.01× | 9280 | 9296 |
| hist | wide | reg | native | 1 | 38.6 | 38.4 | 1.01× | 9349 | 9365 |
| hist | wide | cls | native | 1 | 44.7 | 44.7 | 1.00× | 9280 | 9296 |
| hist | quantized | reg | native | 1 | 86.0 | 88.3 | 0.97× | 9320 | 9338 |
| hist | quantized | cls | native | 1 | 89.0 | 90.6 | 0.98× | 9280 | 9296 |
| hist | sample | reg | native | 1 | 35.7 | 35.4 | 1.01× | 9292 | 9308 |
| hist | sample | cls | native | 1 | 42.7 | 43.0 | 0.99× | 9280 | 9296 |
| hist | flags | reg | native | 1 | 37.8 | 37.4 | 1.01× | 9297 | 9313 |
| hist | flags | cls | native | 1 | 44.4 | 44.1 | 1.01× | 9280 | 9296 |
| hist | control | reg | native | 1 | 142.1 | 86.0 | 1.65× | 9297 | 8400 |
| hist | control | cls | native | 1 | 148.8 | 93.0 | 1.60× | 9280 | 8400 |
| 2049 | depth3 | reg | native | 1 | 292.7 | 51.4 | 5.69× | 8384 | 8403 |
| 2049 | depth3 | cls | native | 1 | 280.7 | 61.2 | 4.58× | 8384 | 8400 |
| 2049 | depth5 | reg | native | 1 | 373.5 | 84.8 | 4.41× | 8384 | 8424 |
| 2049 | depth5 | cls | native | 1 | 442.1 | 87.7 | 5.04× | 8384 | 8400 |
| 16384 | depth3 | reg | native | 1 | 294.7 | 50.8 | 5.80× | 8384 | 8400 |
| 16384 | depth3 | cls | native | 1 | 280.2 | 60.5 | 4.63× | 8384 | 8400 |
| 16384 | depth5 | reg | native | 1 | 372.1 | 84.2 | 4.42× | 8384 | 8400 |
| 16384 | depth5 | cls | native | 1 | 441.7 | 88.7 | 4.98× | 8384 | 8400 |
| 10000000 | depth3 | reg | native | 1 | 292.4 | 51.2 | 5.72× | 8384 | 8400 |
| 10000000 | depth3 | cls | native | 1 | 279.3 | 60.3 | 4.63× | 8384 | 8400 |
| 10000000 | depth5 | reg | native | 1 | 370.6 | 83.5 | 4.44× | 8384 | 8400 |
| 10000000 | depth5 | cls | native | 1 | 441.6 | 88.3 | 5.00× | 8384 | 8400 |
| exact | narrow | reg | native | 12 | 34.3 | 33.9 | 1.01× | 19471 | 19523 |
| exact | narrow | cls | native | 12 | 41.4 | 41.6 | 1.00× | 19476 | 19465 |
| exact | topics | reg | native | 12 | 37.2 | 37.2 | 1.00× | 20912 | 21017 |
| exact | topics | cls | native | 12 | 45.1 | 44.6 | 1.01× | 20530 | 20838 |
| exact | wide | reg | native | 12 | 37.4 | 37.2 | 1.00× | 27766 | 29288 |
| exact | wide | cls | native | 12 | 44.8 | 44.4 | 1.01× | 28245 | 29135 |
| exact | quantized | reg | native | 12 | 59.7 | 60.4 | 0.99× | 21313 | 21109 |
| exact | quantized | cls | native | 12 | 70.8 | 70.2 | 1.01× | 20791 | 20917 |
| exact | sample | reg | native | 12 | 35.8 | 35.5 | 1.01× | 20546 | 20396 |
| exact | sample | cls | native | 12 | 44.7 | 42.4 | 1.06× | 20299 | 20403 |
| exact | flags | reg | native | 12 | 37.2 | 37.0 | 1.00× | 20848 | 20791 |
| exact | flags | cls | native | 12 | 43.7 | 43.9 | 1.00× | 20810 | 20923 |
| exact | control | reg | native | 12 | 118.6 | 94.6 | 1.25× | 19851 | 8416 |
| exact | control | cls | native | 12 | 125.6 | 101.3 | 1.24× | 19571 | 8416 |
| hist | narrow | reg | native | 12 | 33.9 | 34.2 | 0.99× | 19507 | 19498 |
| hist | narrow | cls | native | 12 | 41.5 | 41.6 | 1.00× | 19496 | 19493 |
| hist | topics | reg | native | 12 | 37.3 | 37.5 | 0.99× | 20948 | 20852 |
| hist | topics | cls | native | 12 | 45.4 | 44.5 | 1.02× | 20745 | 20956 |
| hist | wide | reg | native | 12 | 37.5 | 37.2 | 1.01× | 27076 | 27708 |
| hist | wide | cls | native | 12 | 46.9 | 44.3 | 1.06× | 27701 | 28755 |
| hist | quantized | reg | native | 12 | 60.4 | 60.8 | 0.99× | 21246 | 21277 |
| hist | quantized | cls | native | 12 | 69.4 | 69.7 | 1.00× | 21081 | 21408 |
| hist | sample | reg | native | 12 | 35.6 | 35.6 | 1.00× | 20266 | 20248 |
| hist | sample | cls | native | 12 | 43.1 | 42.8 | 1.01× | 20036 | 20304 |
| hist | flags | reg | native | 12 | 37.2 | 37.0 | 1.00× | 20875 | 20791 |
| hist | flags | cls | native | 12 | 44.3 | 43.8 | 1.01× | 20576 | 20861 |
| hist | control | reg | native | 12 | 119.8 | 94.6 | 1.27× | 19781 | 8416 |
| hist | control | cls | native | 12 | 127.6 | 101.1 | 1.26× | 19589 | 8416 |
| 2049 | depth3 | reg | native | 12 | 98.0 | 50.7 | 1.93× | 8400 | 8420 |
| 2049 | depth3 | cls | native | 12 | 104.5 | 62.9 | 1.66× | 8400 | 8421 |
| 2049 | depth5 | reg | native | 12 | 121.6 | 67.3 | 1.81× | 8400 | 8439 |
| 2049 | depth5 | cls | native | 12 | 146.7 | 74.4 | 1.97× | 8400 | 8426 |
| 16384 | depth3 | reg | native | 12 | 99.7 | 50.0 | 2.00× | 8400 | 8420 |
| 16384 | depth3 | cls | native | 12 | 104.1 | 61.6 | 1.69× | 8400 | 8421 |
| 16384 | depth5 | reg | native | 12 | 120.9 | 66.2 | 1.83× | 8400 | 8439 |
| 16384 | depth5 | cls | native | 12 | 133.5 | 74.2 | 1.80× | 8400 | 8426 |
| 10000000 | depth3 | reg | native | 12 | 97.9 | 50.0 | 1.96× | 8400 | 8420 |
| 10000000 | depth3 | cls | native | 12 | 105.4 | 61.3 | 1.72× | 8400 | 8421 |
| 10000000 | depth5 | reg | native | 12 | 111.2 | 66.6 | 1.67× | 8400 | 8438 |
| 10000000 | depth5 | cls | native | 12 | 135.4 | 73.6 | 1.84× | 8400 | 8416 |
| exact | narrow | reg | purego | 1 | 65.2 | 65.5 | 0.99× | 9287 | 9303 |
| exact | narrow | cls | purego | 1 | 73.4 | 71.9 | 1.02× | 9280 | 9296 |
| exact | topics | reg | purego | 1 | 69.9 | 69.2 | 1.01× | 9311 | 9327 |
| exact | topics | cls | purego | 1 | 77.0 | 76.7 | 1.00× | 9280 | 9296 |
| exact | wide | reg | purego | 1 | 69.7 | 69.7 | 1.00× | 9405 | 9421 |
| exact | wide | cls | purego | 1 | 78.5 | 78.8 | 1.00× | 9280 | 9296 |
| exact | quantized | reg | purego | 1 | 88.0 | 88.0 | 1.00× | 9321 | 9336 |
| exact | quantized | cls | purego | 1 | 93.0 | 93.9 | 0.99× | 9280 | 9296 |
| exact | sample | reg | purego | 1 | 67.1 | 67.4 | 1.00× | 9302 | 9319 |
| exact | sample | cls | purego | 1 | 74.6 | 74.4 | 1.00× | 9280 | 9296 |
| exact | flags | reg | purego | 1 | 69.2 | 69.0 | 1.00× | 9311 | 9327 |
| exact | flags | cls | purego | 1 | 76.1 | 76.2 | 1.00× | 9280 | 9296 |
| exact | control | reg | purego | 1 | 178.2 | 113.0 | 1.58× | 9300 | 8400 |
| exact | control | cls | purego | 1 | 184.1 | 121.8 | 1.51× | 9280 | 8400 |
| hist | narrow | reg | purego | 1 | 65.3 | 65.4 | 1.00× | 9287 | 9303 |
| hist | narrow | cls | purego | 1 | 73.0 | 72.8 | 1.00× | 9280 | 9296 |
| hist | topics | reg | purego | 1 | 69.7 | 69.5 | 1.00× | 9311 | 9327 |
| hist | topics | cls | purego | 1 | 76.9 | 76.8 | 1.00× | 9280 | 9296 |
| hist | wide | reg | purego | 1 | 69.7 | 69.6 | 1.00× | 9405 | 9420 |
| hist | wide | cls | purego | 1 | 77.5 | 77.6 | 1.00× | 9280 | 9296 |
| hist | quantized | reg | purego | 1 | 85.2 | 85.2 | 1.00× | 9320 | 9335 |
| hist | quantized | cls | purego | 1 | 91.8 | 88.2 | 1.04× | 9280 | 9296 |
| hist | sample | reg | purego | 1 | 67.8 | 67.1 | 1.01× | 9302 | 9319 |
| hist | sample | cls | purego | 1 | 73.9 | 74.5 | 0.99× | 9280 | 9296 |
| hist | flags | reg | purego | 1 | 68.5 | 69.4 | 0.99× | 9311 | 9327 |
| hist | flags | cls | purego | 1 | 75.9 | 76.3 | 0.99× | 9280 | 9296 |
| hist | control | reg | purego | 1 | 174.8 | 112.8 | 1.55× | 9300 | 8400 |
| hist | control | cls | purego | 1 | 184.9 | 121.4 | 1.52× | 9280 | 8400 |
| 2049 | depth3 | reg | purego | 1 | 301.7 | 84.3 | 3.58× | 8384 | 8406 |
| 2049 | depth3 | cls | purego | 1 | 285.2 | 94.3 | 3.03× | 8384 | 8400 |
| 2049 | depth5 | reg | purego | 1 | 376.0 | 173.0 | 2.17× | 8384 | 8450 |
| 2049 | depth5 | cls | purego | 1 | 440.5 | 175.9 | 2.50× | 8384 | 8400 |
| 16384 | depth3 | reg | purego | 1 | 301.5 | 84.3 | 3.58× | 8384 | 8400 |
| 16384 | depth3 | cls | purego | 1 | 286.0 | 93.9 | 3.05× | 8384 | 8400 |
| 16384 | depth5 | reg | purego | 1 | 378.9 | 173.1 | 2.19× | 8384 | 8400 |
| 16384 | depth5 | cls | purego | 1 | 440.7 | 176.9 | 2.49× | 8384 | 8400 |
| 10000000 | depth3 | reg | purego | 1 | 301.9 | 84.0 | 3.59× | 8384 | 8400 |
| 10000000 | depth3 | cls | purego | 1 | 289.4 | 92.8 | 3.12× | 8384 | 8400 |
| 10000000 | depth5 | reg | purego | 1 | 389.1 | 172.3 | 2.26× | 8384 | 8400 |
| 10000000 | depth5 | cls | purego | 1 | 441.7 | 176.4 | 2.50× | 8384 | 8400 |
| exact | narrow | reg | purego | 12 | 46.1 | 46.5 | 0.99× | 19533 | 19551 |
| exact | narrow | cls | purego | 12 | 59.0 | 59.5 | 0.99× | 19465 | 19502 |
| exact | topics | reg | purego | 12 | 48.9 | 49.2 | 0.99× | 20985 | 20863 |
| exact | topics | cls | purego | 12 | 62.2 | 61.7 | 1.01× | 20800 | 20853 |
| exact | wide | reg | purego | 12 | 48.2 | 48.2 | 1.00× | 29108 | 28038 |
| exact | wide | cls | purego | 12 | 62.6 | 62.3 | 1.00× | 28825 | 27930 |
| exact | quantized | reg | purego | 12 | 58.7 | 58.6 | 1.00× | 21336 | 21338 |
| exact | quantized | cls | purego | 12 | 69.6 | 69.0 | 1.01× | 20924 | 20841 |
| exact | sample | reg | purego | 12 | 46.9 | 47.5 | 0.99× | 20524 | 20512 |
| exact | sample | cls | purego | 12 | 60.6 | 61.4 | 0.99× | 20277 | 20153 |
| exact | flags | reg | purego | 12 | 48.9 | 48.6 | 1.01× | 20834 | 21123 |
| exact | flags | cls | purego | 12 | 60.7 | 60.4 | 1.01× | 20736 | 20700 |
| exact | control | reg | purego | 12 | 127.7 | 102.9 | 1.24× | 19836 | 8416 |
| exact | control | cls | purego | 12 | 136.7 | 110.9 | 1.23× | 19639 | 8416 |
| hist | narrow | reg | purego | 12 | 46.0 | 45.5 | 1.01× | 19579 | 19603 |
| hist | narrow | cls | purego | 12 | 58.7 | 58.6 | 1.00× | 19454 | 19468 |
| hist | topics | reg | purego | 12 | 49.2 | 49.3 | 1.00× | 21017 | 21220 |
| hist | topics | cls | purego | 12 | 62.0 | 61.5 | 1.01× | 20754 | 20716 |
| hist | wide | reg | purego | 12 | 48.7 | 48.2 | 1.01× | 29418 | 29513 |
| hist | wide | cls | purego | 12 | 62.7 | 63.0 | 0.99× | 28543 | 28850 |
| hist | quantized | reg | purego | 12 | 58.7 | 58.6 | 1.00× | 21379 | 21706 |
| hist | quantized | cls | purego | 12 | 68.8 | 67.8 | 1.02× | 21093 | 21090 |
| hist | sample | reg | purego | 12 | 46.9 | 47.3 | 0.99× | 20438 | 20494 |
| hist | sample | cls | purego | 12 | 61.0 | 59.8 | 1.02× | 20298 | 20314 |
| hist | flags | reg | purego | 12 | 48.8 | 48.8 | 1.00× | 21153 | 21005 |
| hist | flags | cls | purego | 12 | 60.8 | 59.9 | 1.02× | 20919 | 20752 |
| hist | control | reg | purego | 12 | 128.3 | 103.6 | 1.24× | 19985 | 8416 |
| hist | control | cls | purego | 12 | 136.1 | 111.2 | 1.22× | 19751 | 8416 |
| 2049 | depth3 | reg | purego | 12 | 98.8 | 62.6 | 1.58× | 8400 | 8421 |
| 2049 | depth3 | cls | purego | 12 | 105.1 | 72.3 | 1.45× | 8400 | 8422 |
| 2049 | depth5 | reg | purego | 12 | 110.8 | 85.2 | 1.30× | 8400 | 8442 |
| 2049 | depth5 | cls | purego | 12 | 132.9 | 92.1 | 1.44× | 8400 | 8428 |
| 16384 | depth3 | reg | purego | 12 | 98.2 | 60.0 | 1.64× | 8400 | 8421 |
| 16384 | depth3 | cls | purego | 12 | 105.7 | 71.3 | 1.48× | 8400 | 8422 |
| 16384 | depth5 | reg | purego | 12 | 110.7 | 84.8 | 1.31× | 8400 | 8445 |
| 16384 | depth5 | cls | purego | 12 | 132.6 | 92.5 | 1.43× | 8400 | 8428 |
| 10000000 | depth3 | reg | purego | 12 | 98.4 | 59.9 | 1.64× | 8400 | 8421 |
| 10000000 | depth3 | cls | purego | 12 | 105.4 | 70.4 | 1.50× | 8400 | 8422 |
| 10000000 | depth5 | reg | purego | 12 | 110.8 | 84.8 | 1.31× | 8400 | 8445 |
| 10000000 | depth5 | cls | purego | 12 | 132.4 | 92.5 | 1.43× | 8400 | 8428 |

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
a Go-only scaling check. See the [external CSV](bqext.csv).

| Suite | Case | Output | GoAI | sklearn | LightGBM | Ratio | Go quality | sklearn quality | LightGBM quality |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| exact | control | reg | 86.0 | 197.0 | 388.7 | 2.29× | 0.7353 | 0.7353 | 0.7348 |
| exact | control | cls | 92.1 | 235.0 | 422.8 | 2.55× | 0.9180 | 0.9229 | 0.9238 |
| exact | flags | reg | 37.4 | 143.8 | 319.7 | 3.84× | 0.9201 | 0.9201 | 0.9201 |
| exact | flags | cls | 44.0 | 161.4 | 337.0 | 3.67× | 1.0000 | 1.0000 | 1.0000 |
| exact | narrow | reg | 34.0 | 154.9 | 320.1 | 4.56× | 0.7898 | 0.7898 | 0.7927 |
| exact | narrow | cls | 40.9 | 178.8 | 347.2 | 4.37× | 0.7256 | 0.7256 | 0.7256 |
| exact | quantized | reg | 87.9 | 179.7 | 362.9 | 2.04× | 0.8771 | 0.8759 | 0.8740 |
| exact | quantized | cls | 92.7 | 195.2 | 393.0 | 2.11× | 0.7051 | 0.7051 | 0.7021 |
| exact | sample | reg | 35.5 | 150.8 | 318.4 | 4.25× | 0.7810 | 0.7879 | 0.7823 |
| exact | sample | cls | 42.3 | 177.8 | 347.2 | 4.20× | 0.7061 | 0.7041 | 0.7061 |
| exact | topics | reg | 37.9 | 155.3 | 316.1 | 4.09× | 0.7917 | 0.7917 | 0.7919 |
| exact | topics | cls | 45.1 | 177.4 | 347.2 | 3.93× | 0.7119 | 0.7119 | 0.7119 |
| exact | wide | reg | 38.5 | 150.0 | 319.6 | 3.90× | 0.7962 | 0.7962 | 0.7976 |
| exact | wide | cls | 44.6 | 173.8 | 351.2 | 3.90× | 0.6992 | 0.6992 | 0.7002 |
| 2049 | depth3 | reg | 51.4 | 151.1 | 321.7 | 2.94× | 0.7962 | 0.7962 | 0.7976 |
| 2049 | depth3 | cls | 61.2 | 175.6 | 350.5 | 2.87× | 0.6992 | 0.6992 | 0.7002 |
| 16384 | depth3 | reg | 50.8 | 154.5 | 329.9 | 3.04× | 0.7962 | 0.7962 | 0.7976 |
| 16384 | depth3 | cls | 60.5 | 178.4 | 358.2 | 2.95× | 0.6992 | 0.6992 | 0.7002 |
| hist | control | reg | 86.0 | 202.0 | 392.0 | 2.35× | 0.7370 | 0.7353 | 0.7348 |
| hist | control | cls | 93.0 | 227.8 | 412.2 | 2.45× | 0.9277 | 0.9229 | 0.9238 |
| hist | flags | reg | 37.4 | 142.6 | 314.7 | 3.81× | 0.9201 | 0.9201 | 0.9201 |
| hist | flags | cls | 44.1 | 158.8 | 328.6 | 3.60× | 1.0000 | 1.0000 | 1.0000 |
| hist | narrow | reg | 34.5 | 153.8 | 312.5 | 4.46× | 0.7846 | 0.7898 | 0.7927 |
| hist | narrow | cls | 41.0 | 174.2 | 340.6 | 4.25× | 0.7246 | 0.7256 | 0.7256 |
| hist | quantized | reg | 88.3 | 176.6 | 360.7 | 2.00× | 0.8709 | 0.8759 | 0.8740 |
| hist | quantized | cls | 90.6 | 191.5 | 386.0 | 2.11× | 0.7041 | 0.7051 | 0.7021 |
| hist | sample | reg | 35.4 | 148.3 | 315.7 | 4.19× | 0.7856 | 0.7879 | 0.7823 |
| hist | sample | cls | 43.0 | 176.4 | 341.6 | 4.11× | 0.7041 | 0.7041 | 0.7061 |
| hist | topics | reg | 38.0 | 152.4 | 313.0 | 4.02× | 0.7928 | 0.7917 | 0.7919 |
| hist | topics | cls | 44.9 | 174.8 | 340.9 | 3.89× | 0.7100 | 0.7119 | 0.7119 |
| hist | wide | reg | 38.4 | 150.0 | 315.6 | 3.91× | 0.7925 | 0.7962 | 0.7976 |
| hist | wide | cls | 44.7 | 170.7 | 342.4 | 3.82× | 0.7002 | 0.6992 | 0.7002 |
| 2049 | depth5 | reg | 84.8 | 209.6 | 411.4 | 2.47× | 0.8823 | 0.8823 | 0.8804 |
| 2049 | depth5 | cls | 87.7 | 222.2 | 433.8 | 2.53× | 0.6953 | 0.6953 | 0.6982 |
| 16384 | depth5 | reg | 84.2 | 215.1 | 413.3 | 2.55× | 0.8823 | 0.8823 | 0.8804 |
| 16384 | depth5 | cls | 88.7 | 233.3 | 438.5 | 2.63× | 0.6953 | 0.6953 | 0.6982 |

Across the three expanded widths native one-worker predictions
improved 4.41–5.80× over the prior version. At 16384 features and
depth three, regression took 50.8 µs versus 154.5 µs for scikit-learn
and 329.9 µs for LightGBM. GoAI and scikit-learn had R² of 0.7962
and LightGBM scored 0.7976. The smallest paired ratio was 0.97×
on the native one-worker quantized histogram regression control.

## Verification

The [projection tests](../../../../../classic/gbm_query_test.go)
check collision chains, excessive feature counts, oversized trees,
leaf-only ensembles, signed zeros and unaligned batch lengths. They
compare all three expanded widths with the compact models for
both depths. The [CSR tests](../../../../../classic/gbm_csr_test.go)
compare dense and compressed predictions, probabilities and labels.
All original exact and histogram exports matched the previous build
byte for byte at both worker counts in both builds.

| Workers | Native | Pure Go |
|---|---|---|
| 1 | [log](bq-p1.txt) | [log](bqpurego-p1.txt) |
| 12 | [log](bq-p12.txt) | [log](bqpurego-p12.txt) |

## Reproduction

Run at the repository root with the packages above, xgboost for
the shared model helper and threadpoolctl installed. Copy only
the workload definitions into the disposable earlier checkout.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" c4c093895
cp classic/gbm_query_workload_test.go "$tmp/prior/classic/"
for tag in '' purego;do
 (cd "$tmp/prior" && go test -tags="$tag" -c ./classic -o "$tmp/bqbase$tag.test")
done
rm "$tmp/prior/classic/gbm_query_workload_test.go"
git worktree remove "$tmp/prior"
mkdir -p $tmp/bqprev $tmp/bqout
for tag in '' purego;do
 go test -tags="$tag" ./classic -run 'GBM|Boost'
 go test -tags="$tag" -c ./classic -o $tmp/bqnew$tag.test
 for p in 1 12;do
  for suite in CSRBoost CSRHistogram;do
   GOMAXPROCS=$p GOAI_BOOST_SPARSE=$tmp/bqprev $tmp/bqbase$tag.test -test.run "^TestExport$suite$"
   GOMAXPROCS=$p GOAI_BOOST_SPARSE=$tmp/bqout $tmp/bqnew$tag.test -test.run "^TestExport$suite$"
   diff -qr $tmp/bqprev $tmp/bqout
  done
  for phase in base new new base base new;do
   echo $phase
   GOMAXPROCS=$p $tmp/bq$phase$tag.test -test.run '^$' -test.bench '^BenchmarkBoostQuery(CSR|Width)$' -test.benchmem -test.benchtime 120ms
  done >$tmp/bq$tag-p$p.txt
 done
done
python3 internal/benchcompare/gbm_sparse_predict.py "$tmp/bqnew.test" >"$tmp/bqext.csv"
```
