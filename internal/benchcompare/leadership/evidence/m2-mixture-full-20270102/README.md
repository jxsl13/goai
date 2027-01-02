# Gaussian mixtures on fully populated CSR input

Apple M2 Pro, darwin/arm64, Go 1.27.5, NumPy 2.5.1, SciPy 1.18.0
and scikit-learn 1.9.0. The six [unchanged cases](../m2-mixture-mass-20270102/README.md)
include denseCSR with 1,024 samples, 128 features, three diagonal
components and 512 held-out queries. All measurements exclude input
conversion. Each Go CSR call includes validation.

## Native results

For denseCSR with one worker, fit took 958 µs and evaluation took 73 µs.
Evaluation allocated zero bytes per call after warmup. With 12 workers,
the same operations took 725 and 56 µs. Full rows borrow the CSR values
for dense kernels. The ARM64 validator handles complete rows whose
width is divisible by eight. Other layouts use scalar validation.
Sparse fits also avoid a second validation at k-means initialization.
Sparse evaluation varied in both directions, including a 4% slowdown
on wide with 12 workers. A [reverse-order repeat](wide-repeat.txt)
with three one-second samples per build measured 41.32 µs before
and 41.57 µs after, a 0.6% slowdown.

## Paired runs

The baseline is 3a71a18f4. Each median uses three 150 ms samples per
revision in base, new, new, base, base, new order. Ratio is baseline
divided by current time. P is GOMAXPROCS. Bytes and allocations are per
operation. Evaluation returns scores, probabilities and labels together.
The gmf*-p*.txt files contain individual samples.

| Case | Op | Build | P | Prior µs | Now µs | Ratio | Prior B | Now B | Prior allocs | Now allocs |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| overlap | fit | native | 1 | 2465.49 | 2448.07 | 1.01× | 234450 | 234449 | 77 | 77 |
| overlap | eval | native | 1 | 80.80 | 80.60 | 1.00× | 320 | 320 | 4 | 4 |
| tokens | fit | native | 1 | 1784.04 | 1781.45 | 1.00× | 1026015 | 1026016 | 51 | 51 |
| tokens | eval | native | 1 | 147.50 | 143.67 | 1.03× | 400 | 400 | 4 | 4 |
| wide | fit | native | 1 | 554.50 | 554.48 | 1.00× | 1165795 | 1165795 | 47 | 47 |
| wide | eval | native | 1 | 40.91 | 40.91 | 1.00× | 336 | 336 | 4 | 4 |
| shared | fit | native | 1 | 1555.68 | 1480.00 | 1.05× | 286760 | 286725 | 47 | 47 |
| shared | eval | native | 1 | 61.44 | 61.26 | 1.00× | 336 | 336 | 4 | 4 |
| scattered | fit | native | 1 | 1709.69 | 1631.84 | 1.05× | 286757 | 286757 | 47 | 47 |
| scattered | eval | native | 1 | 61.10 | 60.86 | 1.00× | 336 | 336 | 4 | 4 |
| denseCSR | fit | native | 1 | 2106.12 | 958.13 | 2.20× | 154734 | 126907 | 48 | 44 |
| denseCSR | eval | native | 1 | 178.77 | 73.33 | 2.44× | 320 | 0 | 4 | 0 |
| overlap | fit | native | 12 | 1677.62 | 1652.64 | 1.02× | 237547 | 238029 | 96 | 96 |
| overlap | eval | native | 12 | 53.06 | 52.60 | 1.01× | 336 | 336 | 5 | 5 |
| tokens | fit | native | 12 | 1488.91 | 1458.06 | 1.02× | 1050375 | 1045332 | 56 | 55 |
| tokens | eval | native | 12 | 89.31 | 82.97 | 1.08× | 489 | 556 | 5 | 5 |
| wide | fit | native | 12 | 466.04 | 460.88 | 1.01× | 1165883 | 1165892 | 49 | 49 |
| wide | eval | native | 12 | 40.98 | 42.53 | 0.96× | 336 | 336 | 4 | 4 |
| shared | fit | native | 12 | 1288.41 | 1219.62 | 1.06× | 289588 | 289982 | 53 | 53 |
| shared | eval | native | 12 | 61.40 | 61.11 | 1.00× | 336 | 342 | 4 | 4 |
| scattered | fit | native | 12 | 1439.94 | 1379.32 | 1.04× | 290559 | 290114 | 53 | 53 |
| scattered | eval | native | 12 | 61.16 | 61.20 | 1.00× | 336 | 336 | 4 | 4 |
| denseCSR | fit | native | 12 | 1397.58 | 725.49 | 1.93× | 156866 | 131617 | 57 | 55 |
| denseCSR | eval | native | 12 | 178.76 | 55.80 | 3.20× | 321 | 205 | 4 | 3 |
| overlap | fit | purego | 1 | 2784.24 | 2759.25 | 1.01× | 234440 | 234440 | 77 | 77 |
| overlap | eval | purego | 1 | 91.95 | 94.57 | 0.97× | 320 | 320 | 4 | 4 |
| tokens | fit | purego | 1 | 1966.32 | 1955.85 | 1.01× | 1024619 | 1024619 | 51 | 51 |
| tokens | eval | purego | 1 | 228.15 | 228.78 | 1.00× | 400 | 400 | 4 | 4 |
| wide | fit | purego | 1 | 566.17 | 558.35 | 1.01× | 1165795 | 1165795 | 47 | 47 |
| wide | eval | purego | 1 | 40.96 | 40.77 | 1.00× | 336 | 336 | 4 | 4 |
| shared | fit | purego | 1 | 1983.71 | 1993.28 | 1.00× | 286566 | 286566 | 47 | 47 |
| shared | eval | purego | 1 | 110.05 | 113.73 | 0.97× | 336 | 336 | 4 | 4 |
| scattered | fit | purego | 1 | 2103.59 | 2049.61 | 1.03× | 286566 | 286566 | 47 | 47 |
| scattered | eval | purego | 1 | 109.72 | 109.81 | 1.00× | 336 | 336 | 4 | 4 |
| denseCSR | fit | purego | 1 | 2798.67 | 1480.46 | 1.89× | 146534 | 118717 | 47 | 43 |
| denseCSR | eval | purego | 1 | 304.36 | 144.55 | 2.11× | 320 | 0 | 4 | 0 |
| overlap | fit | purego | 12 | 1862.35 | 1860.17 | 1.00× | 234990 | 235021 | 95 | 94 |
| overlap | eval | purego | 12 | 57.90 | 58.04 | 1.00× | 336 | 336 | 5 | 5 |
| tokens | fit | purego | 12 | 1521.58 | 1519.63 | 1.00× | 1024768 | 1024839 | 55 | 55 |
| tokens | eval | purego | 12 | 102.55 | 101.53 | 1.01× | 417 | 417 | 5 | 5 |
| wide | fit | purego | 12 | 470.96 | 462.80 | 1.02× | 1165889 | 1165888 | 49 | 49 |
| wide | eval | purego | 12 | 41.04 | 41.89 | 0.98× | 336 | 336 | 4 | 4 |
| shared | fit | purego | 12 | 1486.24 | 1428.02 | 1.04× | 286795 | 286820 | 52 | 52 |
| shared | eval | purego | 12 | 110.27 | 113.99 | 0.97× | 337 | 337 | 4 | 4 |
| scattered | fit | purego | 12 | 1620.37 | 1549.39 | 1.05× | 286817 | 286801 | 52 | 52 |
| scattered | eval | purego | 12 | 109.72 | 111.32 | 0.99× | 337 | 337 | 4 | 4 |
| denseCSR | fit | purego | 12 | 1560.24 | 1030.25 | 1.51× | 146816 | 122416 | 55 | 54 |
| denseCSR | eval | purego | 12 | 305.22 | 120.38 | 2.54× | 323 | 211 | 4 | 3 |

## External comparison

These separate three-round medians compare native Go CSR fit with
dense sklearn fit. Ratio divides sklearn time by Go time. LL is mean
held-out log likelihood. The single starts differ. Overlap reaches the
eight-iteration cap with worse Go LL. Its timing compares unequal quality.
With identical initialization, parameters and held-out LL agreed at
1e-9 absolute and relative tolerances in every case.

| Case | P | Go ms | sklearn ms | Ratio | Go LL | sklearn LL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| denseCSR | 1 | 0.95 | 1.85 | 1.94× | -183.37 | -183.37 |
| overlap | 1 | 2.45 | 7.15 | 2.92× | 15.17 | 32.93 |
| scattered | 1 | 1.63 | 4.77 | 2.93× | 36.21 | 36.21 |
| shared | 1 | 1.46 | 4.77 | 3.26× | 33.20 | 33.20 |
| tokens | 1 | 1.78 | 60.10 | 33.84× | -93658.09 | -93658.09 |
| wide | 1 | 0.55 | 62.54 | 112.75× | -2266650.72 | -2266650.72 |
| denseCSR | 12 | 0.75 | 2.41 | 3.20× | -183.37 | -183.37 |
| overlap | 12 | 1.66 | 8.51 | 5.12× | 15.17 | 32.93 |
| scattered | 12 | 1.38 | 5.30 | 3.84× | 36.21 | 36.21 |
| shared | 12 | 1.22 | 5.36 | 4.41× | 33.20 | 33.20 |
| tokens | 12 | 1.47 | 48.82 | 33.21× | -93658.09 | -93658.09 |
| wide | 12 | 0.46 | 63.51 | 137.21× | -2266650.72 | -2266650.72 |

For one-worker denseCSR evaluation, native Go took 73.35 µs, dense
sklearn took 126.42 µs and a SciPy CSR implementation with squared
inputs and parameter panels precomputed took 463.13 µs. The
[comparison script](../../../mixture_compare.py) uses the same fitted
parameters for all three and checks labels exactly, probabilities and
log densities at 1e-9 tolerances. The gmf*-ext*.csv files contain both
builds, worker counts, iterations, likelihoods and errors.

## Reproduction

Run at both revisions with separate binaries and export directories.
Repeat with -tags=purego and with P=12. Compare little-endian float64
exports at matching settings. The five sparse cases and all initial
parameters matched byte for byte. Dense arithmetic changes rounding.
The largest observed absolute difference was 5.69e-14 or less.
All labels matched exactly.

```sh
P=1
export GOMAXPROCS=$P VECLIB_MAXIMUM_THREADS=$P
go test -c ./classic -o /tmp/gmm.test
mkdir -p /tmp/gmm-export
GOAI_MIXTURE_DIR=/tmp/gmm-export /tmp/gmm.test -test.run '^TestExportMixtureCSR$'
/tmp/gmm.test -test.run '^$' -test.bench '^BenchmarkMixtureCSR$/.*/(fit|eval)$' -test.benchmem -test.benchtime 150ms
python3 internal/benchcompare/mixture_compare.py /tmp/gmm.test --csr --workers "$P" --rounds 3
```
