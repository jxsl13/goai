# Gaussian naive Bayes score buffers on Apple M2 Pro

Go 1.27.5 darwin/arm64, scikit-learn 1.9.0, NumPy 2.5.1. The input
fixtures use seeded Gaussian samples with class-dependent scales and
a mean shift. Training and query rows are disjoint.

| Case | Fit rows | Features | Classes | Query rows |
|---|---:|---:|---:|---:|
| single | 128 | 4 | 2 | 1 |
| short | 512 | 8 | 3 | 128 |
| binary | 4096 | 24 | 2 | 2048 |
| three | 4000 | 20 | 3 | 4000 |
| odd | 1027 | 33 | 5 | 513 |
| tail | 1009 | 17 | 15 | 1031 |
| medium | 4096 | 48 | 8 | 2048 |
| large | 4096 | 64 | 64 | 1024 |
| many | 4096 | 16 | 32 | 2048 |
| wide | 8192 | 128 | 4 | 4096 |
| pixels | 2048 | 784 | 10 | 1024 |

## Method

The [paired benchmarks](../../../../../classic/nb_workload_test.go)
use three interleaved samples per build at a 100 ms target. Ratios
divide medians at 26a5fe222 by the new medians at the same worker
limit and build tags. Timing and allocation columns are native
12-worker medians. Pure denotes purego. Short parallel runs can
vary with machine load.

The [reusable-output benchmarks](../../../../../classic/nb_into_test.go)
allocate the destination once outside timing. Labels need one integer
per observation. Joint scores and probabilities need one float64 per
observation and class in row-major order. Destinations must be disjoint
from the query rows. For example, after fitting a GaussianNB model m,
the same storage can hold either array for a batch of the same size.

```go
scores := make([]float64, len(query)*len(m.Classes()))
if err := m.JointLogLikelihoodInto(scores, query); err != nil {
    return err
}
// Consume the joint scores before overwriting them.
if err := m.PredictProbaInto(scores, query); err != nil {
    return err
}
```

The [comparison driver](../../../gaussian_nb_compare.py) measures five
100 ms Go samples and five Python calls after warm-up, reporting
medians. Standard runs include output allocation. In reuse runs GoAI
uses the Into methods and NumPy preallocates its result, squared
queries, matrix product scratch, reduction column and label arrays.
scikit-learn uses its ordinary allocating APIs in both runs. The NumPy
control caches the expanded quadratic coefficients before timing.
GOMAXPROCS sets Go concurrency. VECLIB_MAXIMUM_THREADS and threadpoolctl
set native thread limits.

The driver checks fitted statistics, labels, scores and probabilities
from the standard Go exports. TestGaussianNBInto checks the reused
destinations against scalar predictions on the same fixtures, including
the order of class scores and normalization.

## Results and limitations

At a 12-worker limit, the standard joint-score API on the large
fixture improved from 233.43 to 202.96 µs. On many, with 32 classes,
it improved from 140.01 to 138.70 µs. The separate reusable-buffer
benchmark on many took 70.00 µs and allocated 184 bytes per call,
compared with 573630 bytes per standard call. At one worker the
same reusable benchmark reported no allocations.

Absolute parallel timings varied substantially. In the five-sample
external comparison the 32-class reusable joint scores took 135.17 µs
against 86.29 µs in cached NumPy. In the seven-sample repeat the same
case measured 135.23 µs against 73.33 µs. The five-sample 12-worker
runs led cached NumPy on 26 of 33 standard predictions and 29 of 33
reusable predictions. The repeat led on 21 and 23 respectively.
GoAI led scikit-learn on all operations at both worker limits.
See the [standard repeat](repeat-standard-12.csv) and
[reusable repeat](repeat-reuse-12.csv). All eleven standard exports
matched their previous builds byte for byte with both worker limits
in native and purego.

The ARM64 path can pool a 128 KiB tile per active worker for inputs
above 128 features and up to 1024 features. Pool misses and garbage
collection can increase allocation traffic. Pixel label prediction
was 7% faster in the short native comparison and 1% slower in the
longer repeat. For many classes, magnitude checks allow halving the
shared inverse variance once per feature. Extreme inputs retain the
original multiplication order to avoid overflow and underflow.

## Paired Go benchmarks

| Fixture | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op | Old allocs | New allocs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| single/fit | 1.6460 | 1.6690 | 1.00× | 0.99× | 0.96× | 0.95× | 1584 | 1584 | 7 | 7 |
| single/labels | 0.0162 | 0.0131 | 1.22× | 1.24× | 1.25× | 1.22× | 8 | 8 | 1 | 1 |
| single/joint | 0.0297 | 0.0263 | 1.12× | 1.13× | 1.13× | 1.15× | 40 | 40 | 2 | 2 |
| single/proba | 0.0600 | 0.0534 | 1.12× | 1.12× | 1.11× | 1.14× | 40 | 40 | 2 | 2 |
| short/fit | 6.5330 | 6.6080 | 0.99× | 0.99× | 0.92× | 0.91× | 5352 | 5352 | 7 | 7 |
| short/labels | 1.4790 | 1.4490 | 1.03× | 1.02× | 1.10× | 1.09× | 1136 | 1024 | 2 | 1 |
| short/joint | 1.8410 | 1.8630 | 1.00× | 0.99× | 1.01× | 1.04× | 6384 | 6272 | 3 | 2 |
| short/proba | 4.3830 | 4.4650 | 0.99× | 0.98× | 0.99× | 1.03× | 6384 | 6272 | 3 | 2 |
| binary/fit | 74.5010 | 75.6080 | 0.99× | 0.99× | 0.96× | 0.98× | 34928 | 34928 | 7 | 7 |
| binary/labels | 26.2730 | 26.1910 | 1.00× | 1.00× | 1.01× | 1.02× | 16568 | 16568 | 5 | 5 |
| binary/joint | 36.7850 | 35.9030 | 1.02× | 1.02× | 1.02× | 1.04× | 82050 | 82050 | 4 | 4 |
| binary/proba | 49.3890 | 48.4950 | 1.00× | 1.02× | 0.99× | 1.06× | 82049 | 82048 | 4 | 4 |
| three/fit | 66.1180 | 65.8150 | 1.01× | 1.00× | 0.94× | 0.97× | 35496 | 35496 | 7 | 7 |
| three/labels | 40.4210 | 40.5730 | 0.99× | 1.00× | 1.02× | 1.03× | 32953 | 32953 | 5 | 5 |
| three/joint | 69.9750 | 68.5920 | 1.04× | 1.02× | 1.07× | 1.03× | 196795 | 196795 | 6 | 6 |
| three/proba | 92.9590 | 90.9880 | 1.01× | 1.02× | 1.01× | 1.02× | 196795 | 196796 | 6 | 6 |
| odd/fit | 34.1470 | 34.1450 | 1.00× | 1.00× | 0.97× | 0.97× | 16048 | 16048 | 7 | 7 |
| odd/labels | 21.0230 | 21.3960 | 0.99× | 0.98× | 1.02× | 1.00× | 5048 | 5048 | 5 | 5 |
| odd/joint | 24.5080 | 24.6800 | 1.00× | 0.99× | 1.03× | 1.01× | 35512 | 35512 | 6 | 6 |
| odd/proba | 31.4370 | 32.0770 | 0.97× | 0.98× | 1.01× | 1.00× | 35512 | 35512 | 6 | 6 |
| tail/fit | 25.0250 | 25.1560 | 0.98× | 0.99× | 0.98× | 0.96× | 18592 | 18592 | 7 | 7 |
| tail/labels | 36.2730 | 37.6200 | 1.00× | 0.96× | 1.03× | 1.01× | 9656 | 9656 | 5 | 5 |
| tail/joint | 53.2300 | 52.0490 | 1.00× | 1.02× | 1.05× | 1.02× | 158523 | 158524 | 6 | 6 |
| tail/proba | 65.6610 | 64.6450 | 1.00× | 1.02× | 1.04× | 1.02× | 158523 | 158523 | 6 | 6 |
| medium/fit | 128.3940 | 128.0730 | 0.99× | 1.00× | 0.99× | 0.98× | 46912 | 46912 | 7 | 7 |
| medium/labels | 65.7150 | 66.0830 | 1.00× | 0.99× | 1.02× | 1.01× | 16571 | 16571 | 5 | 5 |
| medium/joint | 85.8500 | 83.9660 | 1.00× | 1.02× | 1.04× | 1.03× | 180410 | 180411 | 6 | 6 |
| medium/proba | 115.8440 | 98.3150 | 0.98× | 1.18× | 1.01× | 1.06× | 180411 | 180410 | 6 | 6 |
| large/fit | 261.8520 | 262.6300 | 0.98× | 1.00× | 1.00× | 1.01× | 179728 | 179728 | 19 | 19 |
| large/labels | 187.4520 | 162.0100 | 1.14× | 1.16× | 1.02× | 1.02× | 8376 | 8376 | 5 | 5 |
| large/joint | 233.4310 | 202.9620 | 1.14× | 1.15× | 1.03× | 1.02× | 551740 | 551745 | 6 | 6 |
| large/proba | 270.8600 | 242.0020 | 1.10× | 1.12× | 1.04× | 1.02× | 551746 | 551747 | 6 | 6 |
| many/fit | 64.4170 | 64.6880 | 1.00× | 1.00× | 0.96× | 0.98× | 53376 | 53376 | 7 | 7 |
| many/labels | 77.7040 | 70.5820 | 1.10× | 1.10× | 1.01× | 1.00× | 16568 | 16568 | 5 | 5 |
| many/joint | 140.0080 | 138.6970 | 1.08× | 1.01× | 1.05× | 0.97× | 573631 | 573630 | 6 | 6 |
| many/proba | 192.8390 | 192.2960 | 1.04× | 1.00× | 1.03× | 1.00× | 573633 | 573640 | 6 | 6 |
| wide/fit | 636.8560 | 618.1770 | 1.00× | 1.03× | 0.98× | 0.98× | 84448 | 84448 | 7 | 7 |
| wide/labels | 137.8730 | 126.1540 | 1.01× | 1.09× | 1.02× | 1.01× | 32952 | 32952 | 5 | 5 |
| wide/joint | 139.7310 | 129.3220 | 1.00× | 1.08× | 1.01× | 1.01× | 229560 | 229561 | 6 | 6 |
| wide/proba | 160.0950 | 147.8480 | 0.99× | 1.08× | 1.02× | 1.00× | 229561 | 229560 | 6 | 6 |
| pixels/fit | 439.5470 | 404.5220 | 1.00× | 1.09× | 1.00× | 1.00× | 285376 | 285376 | 9 | 9 |
| pixels/labels | 328.5530 | 307.4060 | 1.05× | 1.07× | 1.02× | 1.01× | 8376 | 12455 | 5 | 5 |
| pixels/joint | 333.8740 | 316.3040 | 1.04× | 1.06× | 1.03× | 1.02× | 109368 | 111103 | 6 | 6 |
| pixels/proba | 336.3420 | 316.4780 | 1.03× | 1.06× | 1.03× | 1.02× | 109368 | 111112 | 6 | 6 |

## Reusable Go buffers

Medians of three 100 ms samples. Memory columns use native builds.

| Fixture | Native 1 µs | Native 12 µs | Pure 1 µs | Pure 12 µs | B/op 1 | B/op 12 | Allocs 1 | Allocs 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| single/labels | 0.0111 | 0.0109 | 0.0110 | 0.0110 | 0 | 0 | 0 | 0 |
| single/joint | 0.0140 | 0.0139 | 0.0140 | 0.0140 | 0 | 0 | 0 | 0 |
| single/proba | 0.0347 | 0.0343 | 0.0347 | 0.0345 | 0 | 0 | 0 | 0 |
| short/labels | 1.4040 | 1.3600 | 2.1560 | 2.1450 | 0 | 0 | 0 | 0 |
| short/joint | 1.2610 | 1.2450 | 1.9180 | 1.9220 | 0 | 0 | 0 | 0 |
| short/proba | 3.9150 | 3.9180 | 4.5700 | 4.5680 | 0 | 0 | 0 | 0 |
| binary/labels | 33.0840 | 24.4450 | 58.5170 | 30.5740 | 0 | 184 | 0 | 4 |
| binary/joint | 31.2180 | 24.0160 | 45.7850 | 25.5290 | 0 | 128 | 0 | 2 |
| binary/proba | 61.2990 | 37.7460 | 76.1370 | 39.8270 | 0 | 128 | 0 | 2 |
| three/labels | 70.5040 | 36.0710 | 166.9640 | 49.7490 | 0 | 184 | 0 | 4 |
| three/joint | 66.5230 | 35.2460 | 115.1800 | 40.7210 | 0 | 184 | 0 | 4 |
| three/proba | 156.7180 | 55.5630 | 202.5640 | 61.2280 | 0 | 184 | 0 | 4 |
| odd/labels | 23.1710 | 20.7460 | 47.9330 | 26.5230 | 0 | 184 | 0 | 4 |
| odd/joint | 22.1840 | 20.4260 | 38.9210 | 22.4050 | 0 | 184 | 0 | 4 |
| odd/proba | 38.6970 | 27.8150 | 54.7460 | 29.5570 | 0 | 184 | 0 | 4 |
| tail/labels | 63.0450 | 38.2590 | 169.7360 | 50.7310 | 0 | 184 | 0 | 4 |
| tail/joint | 61.0640 | 37.7210 | 131.7160 | 44.9030 | 0 | 184 | 0 | 4 |
| tail/proba | 123.1320 | 48.4150 | 194.6170 | 56.2560 | 0 | 184 | 0 | 4 |
| medium/labels | 186.0500 | 64.2660 | 406.2660 | 89.2280 | 0 | 184 | 0 | 4 |
| medium/joint | 183.1160 | 64.1000 | 342.7350 | 79.5590 | 0 | 184 | 0 | 4 |
| medium/proba | 257.5190 | 78.4010 | 419.0140 | 94.6950 | 0 | 184 | 0 | 4 |
| large/labels | 776.6350 | 153.8520 | 1841.0280 | 281.2250 | 0 | 184 | 0 | 4 |
| large/joint | 771.8540 | 155.8420 | 1753.1990 | 279.9930 | 0 | 184 | 0 | 4 |
| large/proba | 1013.5510 | 191.4190 | 2002.9420 | 299.6930 | 0 | 184 | 0 | 4 |
| many/labels | 215.9080 | 70.5740 | 641.2480 | 127.5760 | 0 | 184 | 0 | 4 |
| many/joint | 207.8740 | 69.9960 | 525.4600 | 103.4500 | 0 | 184 | 0 | 4 |
| many/proba | 460.6030 | 110.5930 | 776.8100 | 155.1440 | 0 | 184 | 0 | 4 |
| wide/labels | 541.6510 | 130.8950 | 968.5760 | 177.1910 | 0 | 184 | 0 | 4 |
| wide/joint | 515.7230 | 124.4480 | 883.0000 | 167.5760 | 0 | 184 | 0 | 4 |
| wide/proba | 610.8890 | 143.3750 | 976.6060 | 186.5180 | 0 | 184 | 0 | 4 |
| pixels/labels | 1787.7580 | 309.5400 | 3249.2750 | 440.3160 | 2 | 189 | 0 | 4 |
| pixels/joint | 1784.3770 | 308.3920 | 3213.4630 | 434.1560 | 2 | 189 | 0 | 4 |
| pixels/proba | 1825.1560 | 317.7050 | 3299.1500 | 440.4290 | 2 | 189 | 0 | 4 |

## Standard APIs at a worker limit of 1

| Fixture | GoAI µs | scikit-learn µs | Cached NumPy µs |
|---|---:|---:|---:|
| single/fit | 1.6580 | 274.3750 |  |
| single/labels | 0.0140 | 46.9170 | 2.9580 |
| single/joint | 0.0317 | 41.7080 | 2.3340 |
| single/proba | 0.0587 | 71.5420 | 5.1670 |
| short/fit | 6.5670 | 300.0830 |  |
| short/labels | 1.4210 | 61.3330 | 7.3750 |
| short/joint | 2.0160 | 56.4170 | 5.5830 |
| short/proba | 4.7080 | 87.9580 | 12.3750 |
| binary/fit | 75.9020 | 708.6660 |  |
| binary/labels | 34.7590 | 212.7080 | 74.1670 |
| binary/joint | 43.6480 | 185.2500 | 58.5000 |
| binary/proba | 73.3990 | 283.7080 | 116.0420 |
| three/fit | 65.8160 | 654.3750 |  |
| three/labels | 74.2030 | 457.4580 | 165.0000 |
| three/joint | 94.6420 | 398.2920 | 120.0000 |
| three/proba | 181.1380 | 605.0840 | 252.9170 |
| odd/fit | 33.6020 | 454.8340 |  |
| odd/labels | 22.8630 | 195.5000 | 35.3750 |
| odd/joint | 25.7090 | 180.5420 | 25.7500 |
| odd/proba | 41.6360 | 237.5830 | 53.1250 |
| many/fit | 63.8850 | 1287.7920 |  |
| many/labels | 216.5450 | 1923.9580 | 111.4170 |
| many/joint | 249.4170 | 1852.7080 | 74.3750 |
| many/proba | 502.2500 | 2394.0000 | 343.5410 |
| tail/fit | 25.0220 | 552.0830 |  |
| tail/labels | 62.6180 | 576.7080 | 61.2920 |
| tail/joint | 71.8020 | 546.5420 | 46.5420 |
| tail/proba | 134.0010 | 713.0000 | 125.5840 |
| medium/fit | 126.2360 | 1080.5420 |  |
| medium/labels | 186.5880 | 1188.7920 | 116.5420 |
| medium/joint | 200.2210 | 1160.2090 | 101.0000 |
| medium/proba | 276.9490 | 1358.5000 | 208.1670 |
| large/fit | 260.9440 | 2501.2920 |  |
| large/labels | 774.2050 | 5552.0410 | 160.8750 |
| large/joint | 795.5340 | 5472.4590 | 125.3750 |
| large/proba | 1038.9590 | 5965.2920 | 370.3750 |
| wide/fit | 611.0030 | 3143.7920 |  |
| wide/labels | 538.3490 | 2380.8340 | 418.2080 |
| wide/joint | 534.3930 | 2303.1250 | 370.5840 |
| wide/proba | 635.4260 | 2555.7090 | 510.6660 |
| pixels/fit | 1186.5210 | 4185.2920 |  |
| pixels/labels | 1798.8550 | 8068.6250 | 558.3750 |
| pixels/joint | 1890.8910 | 8035.7090 | 540.2090 |
| pixels/proba | 1834.5110 | 8173.9160 | 621.4580 |

## Standard APIs at a worker limit of 12

| Fixture | GoAI µs | scikit-learn µs | Cached NumPy µs |
|---|---:|---:|---:|
| single/fit | 2.0860 | 279.6670 |  |
| single/labels | 0.0149 | 48.1670 | 2.9580 |
| single/joint | 0.0423 | 43.0000 | 2.4160 |
| single/proba | 0.0626 | 72.9590 | 5.2920 |
| short/fit | 8.5140 | 307.8750 |  |
| short/labels | 1.6370 | 65.0000 | 7.8330 |
| short/joint | 1.9450 | 57.6670 | 5.8750 |
| short/proba | 4.6830 | 89.7090 | 13.0420 |
| binary/fit | 75.8260 | 730.7920 |  |
| binary/labels | 25.6790 | 216.5000 | 78.4580 |
| binary/joint | 37.3310 | 190.6670 | 63.9170 |
| binary/proba | 47.7740 | 296.6250 | 123.6660 |
| three/fit | 65.8030 | 676.5830 |  |
| three/labels | 40.0240 | 472.5000 | 177.8750 |
| three/joint | 68.6170 | 411.5000 | 130.3750 |
| three/proba | 88.4930 | 622.4170 | 251.5420 |
| odd/fit | 33.8150 | 458.5840 |  |
| odd/labels | 21.3890 | 193.8750 | 35.5830 |
| odd/joint | 23.8420 | 180.5420 | 25.3340 |
| odd/proba | 32.3530 | 235.7500 | 53.3330 |
| many/fit | 67.4550 | 1286.6250 |  |
| many/labels | 82.9370 | 1923.7080 | 111.0830 |
| many/joint | 167.1440 | 1839.2920 | 74.0000 |
| many/proba | 273.1160 | 2391.0830 | 343.0420 |
| tail/fit | 26.7200 | 555.0410 |  |
| tail/labels | 36.5710 | 572.5830 | 61.5000 |
| tail/joint | 59.5630 | 546.6250 | 45.6250 |
| tail/proba | 80.6550 | 714.4170 | 126.9160 |
| medium/fit | 130.6820 | 1083.7500 |  |
| medium/labels | 215.7450 | 1202.2500 | 116.0830 |
| medium/joint | 1143.2120 | 1173.6250 | 101.7920 |
| medium/proba | 296.1960 | 1388.9170 | 209.7920 |
| large/fit | 282.9120 | 2491.1660 |  |
| large/labels | 852.2260 | 5546.0410 | 174.0000 |
| large/joint | 280.4370 | 5391.7080 | 123.4590 |
| large/proba | 314.1070 | 5876.1670 | 368.0000 |
| wide/fit | 671.1020 | 3276.8330 |  |
| wide/labels | 239.5100 | 2389.7920 | 436.6660 |
| wide/joint | 190.5720 | 2321.7500 | 373.5830 |
| wide/proba | 205.8190 | 2557.0420 | 535.5000 |
| pixels/fit | 708.9240 | 4188.0000 |  |
| pixels/labels | 396.1150 | 8234.3330 | 554.6250 |
| pixels/joint | 380.3380 | 7957.7920 | 523.1670 |
| pixels/proba | 394.0890 | 8201.0830 | 627.9590 |

## Reusable buffers at a worker limit of 1

| Fixture | GoAI µs | scikit-learn µs | Cached NumPy µs |
|---|---:|---:|---:|
| single/labels | 0.0114 | 47.7920 | 4.0000 |
| single/joint | 0.0144 | 43.7090 | 2.3330 |
| single/proba | 0.0354 | 72.6250 | 6.7500 |
| short/labels | 1.3590 | 64.4580 | 8.7080 |
| short/joint | 1.2340 | 57.7920 | 5.6670 |
| short/proba | 3.8530 | 91.5000 | 14.0420 |
| binary/labels | 32.2520 | 217.7500 | 83.2080 |
| binary/joint | 31.0720 | 191.9170 | 63.7500 |
| binary/proba | 61.5820 | 296.3750 | 123.7080 |
| three/labels | 72.8500 | 476.8750 | 184.9160 |
| three/joint | 66.0390 | 410.2920 | 131.4170 |
| three/proba | 156.4860 | 624.3750 | 270.2920 |
| odd/labels | 23.1800 | 200.4160 | 41.5000 |
| odd/joint | 21.8300 | 183.9590 | 27.0840 |
| odd/proba | 37.8760 | 248.2920 | 58.7910 |
| many/labels | 213.6570 | 2001.7080 | 122.8330 |
| many/joint | 206.3450 | 1916.9580 | 79.9580 |
| many/proba | 457.1210 | 2477.1250 | 359.0420 |
| tail/labels | 63.0190 | 602.5420 | 68.6250 |
| tail/joint | 60.5580 | 570.6250 | 52.7080 |
| tail/proba | 121.9150 | 744.7500 | 135.1670 |
| medium/labels | 183.3360 | 1225.7080 | 139.1670 |
| medium/joint | 181.1430 | 1186.0420 | 116.2080 |
| medium/proba | 254.9310 | 1382.3330 | 231.4580 |
| large/labels | 770.4100 | 5740.0410 | 177.0000 |
| large/joint | 767.1670 | 5637.2920 | 137.7090 |
| large/proba | 1023.0980 | 6221.8750 | 393.4160 |
| wide/labels | 538.7200 | 2494.1250 | 536.0000 |
| wide/joint | 522.0350 | 2526.4580 | 491.5420 |
| wide/proba | 632.3200 | 2676.4170 | 642.1250 |
| pixels/labels | 1994.5570 | 8512.1250 | 614.0830 |
| pixels/joint | 1927.2800 | 8544.0000 | 634.5410 |
| pixels/proba | 1991.6380 | 8807.7500 | 709.0000 |

## Reusable buffers at a worker limit of 12

| Fixture | GoAI µs | scikit-learn µs | Cached NumPy µs |
|---|---:|---:|---:|
| single/labels | 0.0113 | 51.5000 | 4.1670 |
| single/joint | 0.0143 | 44.8750 | 2.3340 |
| single/proba | 0.0346 | 73.3330 | 6.7500 |
| short/labels | 1.3610 | 64.7090 | 8.9160 |
| short/joint | 1.2440 | 57.7080 | 5.7080 |
| short/proba | 3.9160 | 89.4580 | 13.8330 |
| binary/labels | 23.9560 | 224.8750 | 92.7080 |
| binary/joint | 23.8550 | 195.6250 | 64.1250 |
| binary/proba | 35.7010 | 301.2080 | 124.6660 |
| three/labels | 38.0830 | 496.6250 | 194.5830 |
| three/joint | 38.1220 | 431.2500 | 131.0830 |
| three/proba | 70.6950 | 659.6660 | 276.8750 |
| odd/labels | 24.3430 | 212.5420 | 39.5000 |
| odd/joint | 23.1060 | 191.5000 | 26.7080 |
| odd/proba | 28.7130 | 255.3750 | 60.0000 |
| many/labels | 141.7790 | 2098.3340 | 129.6660 |
| many/joint | 135.1650 | 2034.7080 | 86.2910 |
| many/proba | 197.5430 | 2659.4170 | 375.3340 |
| tail/labels | 38.9620 | 614.2080 | 69.7090 |
| tail/joint | 37.5930 | 592.0000 | 53.2090 |
| tail/proba | 47.5430 | 781.5840 | 138.0420 |
| medium/labels | 63.5060 | 1258.2500 | 133.3750 |
| medium/joint | 63.2260 | 1232.9160 | 111.5420 |
| medium/proba | 79.2300 | 1469.5410 | 230.6660 |
| large/labels | 269.9900 | 5917.5000 | 176.3750 |
| large/joint | 268.8860 | 5785.6250 | 136.7500 |
| large/proba | 326.4830 | 6437.2090 | 395.7080 |
| wide/labels | 229.2000 | 2594.6250 | 567.3330 |
| wide/joint | 186.8080 | 2605.4580 | 432.3750 |
| wide/proba | 212.5850 | 2845.0420 | 637.1670 |
| pixels/labels | 433.6120 | 9118.7910 | 787.6250 |
| pixels/joint | 439.4020 | 9222.2910 | 862.7920 |
| pixels/proba | 496.0240 | 9523.9160 | 910.5000 |

## Longer native checks

Five interleaved 300 ms samples per build at a 12-worker limit.

| Fixture | Old µs | New µs | Ratio |
|---|---:|---:|---:|
| single/labels | 0.0179 | 0.0151 | 1.19× |
| single/joint | 0.0365 | 0.0342 | 1.07× |
| large/labels | 277.2290 | 267.5120 | 1.04× |
| large/joint | 359.4550 | 349.5980 | 1.03× |
| many/labels | 134.8640 | 123.3640 | 1.09× |
| many/joint | 229.0210 | 225.8930 | 1.01× |
| pixels/labels | 465.0060 | 470.2200 | 0.99× |
| pixels/joint | 509.1700 | 492.6910 | 1.03× |

## Reproduction

Run in Bash at the repository root with scikit-learn, NumPy and threadpoolctl installed.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 26a5fe222
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" ./classic -run 'TestGaussianNBInto|TestNBHalfSafeLimits'
 go test -tags "$tag" -c ./classic -o $tmp/after$tag.test
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_NB_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportNBWorkload$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkNBWorkload$' -test.benchmem -test.benchtime=100ms
  done >$tmp/paired$tag-$w.txt
  GOMAXPROCS=$w $tmp/after$tag.test -test.run '^$' -test.bench '^BenchmarkNBInto$' -test.benchmem -test.benchtime=100ms -test.count=3 >$tmp/into$tag-$w.txt
 done
done
for w in 1 12;do
 for mode in standard reuse;do
  args=()
  if [ "$mode" = reuse ];then args=(--reuse);fi
  VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/gaussian_nb_compare.py $tmp/after.test --workers "$w" --rounds 5 "${args[@]}" >$tmp/$mode-$w.csv
 done
done
for phase in after before before after after before before after after before;do
 echo "$phase"
 GOMAXPROCS=12 $tmp/$phase.test -test.run '^$' -test.bench '^BenchmarkNBWorkload$/(single|large|many|pixels)/(joint|labels)$' -test.benchmem -test.benchtime=300ms
done >$tmp/recheck.txt
for mode in reuse standard;do
 args=()
 if [ "$mode" = reuse ];then args=(--reuse);fi
 VECLIB_MAXIMUM_THREADS=12 python3 internal/benchcompare/gaussian_nb_compare.py $tmp/after.test --workers 12 --rounds 7 "${args[@]}" >$tmp/repeat-$mode-12.csv
done
git worktree remove "$tmp/base"
```
