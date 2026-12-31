# Batched bidiagonal SVD on Apple M2 Pro

Go 1.27.5 darwin/arm64, SciPy 1.18.0, NumPy 2.5.1. Baseline
d487f1e87. All comparisons use the same seeded float64 inputs.

## Method

The [workload suite](../../../../../linalg/pinv_workload_test.go)
measures reduced SVD, pseudoinverse and spectral norm. Square dense
inputs enter the bidiagonal reduction directly. For tall and wide
inputs the solver first uses a QR reduction. Small, sparse and
near-dependent inputs exercise the existing alternative paths.

| Case | Shape | Input |
|---|---|---|
| thin | 8192 × 8 | Dense |
| panel | 1025 × 25 | Dense with a partial panel |
| tall | 2048 × 48 | Dense |
| wide | 48 × 2048 | Dense |
| rect | 512 × 96 | Dense |
| reverse | 96 × 512 | Dense |
| edge | 256 × 64 | Dense at the 4 to 1 aspect ratio |
| square | 192 × 192 | Dense |
| small | 32 × 16 | Dense control |
| onehot | 4096 × 128 | Disjoint columns |
| sparse | 512 × 128 | Every eighth column retained |
| blocks | 512 × 128 | Eight independent groups |
| dependent | 256 × 64 | Paired copies with perturbations of order 1e-8 |
| odd | 129 × 129 | Dense |
| large | 320 × 320 | Dense |

The paired timings use three interleaved samples per build at a
120 ms target. The time and allocation columns are native 12-worker
medians. Ratios divide old by new median at matching worker limits
and build tags. Pure denotes purego. The longer square runs use five
280 ms samples per build with reversed phase order.

The [external driver](../../../../../testdata/bench_inverse_workload.py)
reports medians of five 120 ms Go samples and five Python calls
after warm-up. GOMAXPROCS controls Go workers. VECLIB_MAXIMUM_THREADS
and threadpoolctl set native thread limits. Input construction,
export and correctness checks are outside timing.

SVD residuals measure relative reconstruction error. The pseudoinverse
residual measures relative error in A A⁺ A against A. The spectral
norm check compares the result with the leading singular value.
Relative errors against both libraries compare singular values,
pseudoinverses and spectral norms directly. The tolerance is 2e-11
except for the near-dependent pseudoinverse, which uses 1e-6.

## Implementation

ARM64 processes four right-reflector rows together and pairs adjacent
16-column left-reflector blocks. Go handles the remaining columns
four rows at a time. When singular vectors are requested for a
reduced order of at least 128, the solver reuses the reduction matrix
to store successive left and right Givens rotations. Workers replay
those rotations in the same order on disjoint 32-column strips.
The ARM64 kernel retains 16 intermediate results across successive
rotations. The portable loop carries four rotations through each
column. Singular-value-only requests skip this replay.

## Results and limitations

At 12 workers the paired native 320×320 SVD improved from 25.77
to 13.53 ms and its pseudoinverse from 26.61 to 14.41 ms. The
longer repeat measured 1.84× and 1.83× respectively. The 192×192
SVD improved from 6.14 to 3.80 ms. For 320×320 SVD the number
of allocations rose from 32 to 42 and allocation traffic rose by
about 5.8 kB. The unchanged one-hot SVD control was about 2% slower
in the native 12-worker sample.

In the separate 12-worker comparison, GoAI led NumPy and SciPy
on all 21 dense rectangular operations and on the 129×129 spectral
norm. Both libraries still led on the other eight square cases.
The 320×320 SVD took 13.84 ms in GoAI, 10.35 ms in NumPy and
10.27 ms in SciPy. With one worker GoAI led both references on
19 of 21 dense rectangular cases and one of nine square cases.

All 15 Go exports, including singular vectors, matched the baseline
byte for byte at both worker counts in native and purego. Across
the ten dense cases the largest relative residual was below 1.68e-14
and the largest relative difference from either reference was below
6.91e-14. The CSV files also report the five control cases.

## Paired Go benchmarks

| Fixture | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op | Old allocs | New allocs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| odd/norm2 | 0.999299 | 0.836741 | 1.18× | 1.19× | 1.21× | 1.21× | 147553 | 147632 | 10 | 11 |
| odd/pinv | 2.287190 | 1.919517 | 1.16× | 1.19× | 1.11× | 1.32× | 573908 | 576842 | 23 | 33 |
| odd/svd | 2.147658 | 1.767400 | 1.20× | 1.22× | 1.14× | 1.33× | 713062 | 715847 | 25 | 35 |
| large/norm2 | 10.952538 | 9.472420 | 1.16× | 1.16× | 1.19× | 1.19× | 838241 | 838320 | 10 | 11 |
| large/pinv | 26.612700 | 14.413250 | 1.12× | 1.85× | 1.10× | 1.83× | 3336217 | 3340520 | 32 | 40 |
| large/svd | 25.771725 | 13.529657 | 1.14× | 1.90× | 1.13× | 1.86× | 4153488 | 4159304 | 32 | 42 |
| thin/norm2 | 0.228909 | 0.227829 | 1.00× | 1.00× | 0.98× | 1.00× | 1067370 | 1067446 | 53 | 54 |
| thin/pinv | 0.371474 | 0.374851 | 1.01× | 0.99× | 0.99× | 0.99× | 1593841 | 1593926 | 67 | 68 |
| thin/svd | 0.365385 | 0.366821 | 1.01× | 1.00× | 0.99× | 0.99× | 1594588 | 1594669 | 71 | 72 |
| panel/norm2 | 0.166095 | 0.162717 | 1.02× | 1.02× | 1.01× | 1.01× | 401944 | 402025 | 37 | 38 |
| panel/pinv | 0.291487 | 0.280308 | 1.02× | 1.04× | 1.00× | 1.01× | 627320 | 627400 | 51 | 52 |
| panel/svd | 0.279115 | 0.272958 | 1.02× | 1.02× | 1.01× | 1.00× | 632937 | 633017 | 55 | 56 |
| rect/norm2 | 1.129142 | 1.038059 | 1.08× | 1.09× | 1.06× | 1.06× | 509552 | 509632 | 14 | 15 |
| rect/pinv | 1.977485 | 1.880358 | 1.06× | 1.05× | 1.02× | 1.07× | 1383936 | 1384011 | 37 | 38 |
| rect/svd | 1.885361 | 1.795003 | 1.07× | 1.05× | 1.02× | 1.04× | 1457902 | 1457965 | 41 | 42 |
| reverse/norm2 | 1.128598 | 1.046771 | 1.08× | 1.08× | 1.06× | 1.06× | 509664 | 509744 | 15 | 16 |
| reverse/pinv | 1.989949 | 1.908458 | 1.06× | 1.04× | 1.02× | 1.04× | 1384035 | 1384116 | 38 | 39 |
| reverse/svd | 1.901478 | 1.824987 | 1.07× | 1.04× | 1.03× | 1.03× | 1457999 | 1458079 | 42 | 43 |
| edge/norm2 | 0.376777 | 0.344258 | 1.09× | 1.09× | 1.06× | 1.06× | 195056 | 195136 | 14 | 15 |
| edge/pinv | 0.709372 | 0.641124 | 1.08× | 1.11× | 1.02× | 1.03× | 492758 | 492837 | 31 | 32 |
| edge/svd | 0.669003 | 0.602571 | 1.09× | 1.11× | 1.03× | 1.03× | 525763 | 525842 | 35 | 36 |
| sparse/norm2 | 0.844000 | 0.840021 | 0.99× | 1.00× | 1.00× | 1.00× | 540880 | 540880 | 19 | 19 |
| sparse/pinv | 0.957240 | 0.952073 | 1.00× | 1.01× | 1.00× | 1.00× | 1196904 | 1196904 | 25 | 25 |
| sparse/svd | 0.923801 | 0.926877 | 1.00× | 1.00× | 0.99× | 0.98× | 1328144 | 1328146 | 27 | 27 |
| blocks/norm2 | 1.076711 | 1.102348 | 1.00× | 0.98× | 1.00× | 0.99× | 545326 | 545327 | 62 | 62 |
| blocks/pinv | 1.551566 | 1.552186 | 1.00× | 1.00× | 1.00× | 1.00× | 1204034 | 1204039 | 75 | 75 |
| blocks/svd | 1.432295 | 1.438329 | 1.00× | 1.00× | 1.00× | 0.99× | 1335285 | 1335283 | 77 | 77 |
| dependent/norm2 | 6.696952 | 6.666210 | 1.00× | 1.00× | 1.00× | 1.00× | 328192 | 328197 | 115 | 115 |
| dependent/pinv | 6.981419 | 6.994873 | 1.00× | 1.00× | 1.00× | 1.00× | 494107 | 494107 | 121 | 121 |
| dependent/svd | 6.864259 | 6.882908 | 1.00× | 1.00× | 1.00× | 1.00× | 527040 | 527045 | 123 | 123 |
| small/norm2 | 0.058420 | 0.058220 | 1.00× | 1.00× | 1.00× | 1.00× | 5184 | 5184 | 8 | 8 |
| small/pinv | 0.064810 | 0.065104 | 1.00× | 1.00× | 1.00× | 1.00× | 11968 | 11968 | 13 | 13 |
| small/svd | 0.062311 | 0.062008 | 0.99× | 1.00× | 1.00× | 1.00× | 14208 | 14208 | 16 | 16 |
| square/norm2 | 2.769587 | 2.371346 | 1.17× | 1.17× | 1.18× | 1.18× | 305888 | 305968 | 10 | 11 |
| square/pinv | 6.448907 | 4.087917 | 1.14× | 1.58× | 1.11× | 1.53× | 1206709 | 1210249 | 26 | 36 |
| square/svd | 6.137399 | 3.800078 | 1.17× | 1.62× | 1.13× | 1.60× | 1501807 | 1505330 | 28 | 38 |
| tall/norm2 | 0.602689 | 0.575772 | 1.02× | 1.05× | 1.01× | 1.03× | 1321411 | 1321492 | 41 | 42 |
| tall/pinv | 1.080245 | 1.126189 | 1.02× | 0.96× | 1.00× | 1.00× | 2212572 | 2212652 | 59 | 60 |
| tall/svd | 1.120859 | 1.088649 | 1.02× | 1.03× | 1.00× | 0.99× | 2231239 | 2231339 | 63 | 64 |
| wide/norm2 | 0.615602 | 0.595133 | 1.02× | 1.03× | 1.00× | 1.02× | 1321534 | 1321621 | 42 | 43 |
| wide/pinv | 1.172280 | 1.109823 | 1.02× | 1.06× | 1.00× | 1.02× | 2212689 | 2212776 | 60 | 61 |
| wide/svd | 1.144027 | 1.102673 | 1.02× | 1.04× | 1.00× | 1.01× | 2231345 | 2231432 | 64 | 65 |
| onehot/norm2 | 0.129497 | 0.128341 | 0.99× | 1.01× | 1.00× | 1.00× | 3296 | 3296 | 5 | 5 |
| onehot/pinv | 0.220692 | 0.215790 | 1.02× | 1.02× | 0.99× | 1.00× | 4262272 | 4262273 | 7 | 7 |
| onehot/svd | 0.231092 | 0.235421 | 1.01× | 0.98× | 1.01× | 0.95× | 4395680 | 4395682 | 13 | 13 |

## Longer square checks at 12 workers

| Fixture | Old ms | New ms | Ratio |
|---|---:|---:|---:|
| odd/norm2 | 1.0040 | 0.8416 | 1.19× |
| odd/pinv | 2.3483 | 2.0021 | 1.17× |
| odd/svd | 2.1910 | 1.8494 | 1.18× |
| large/norm2 | 10.9704 | 9.5661 | 1.15× |
| large/pinv | 26.8171 | 14.6412 | 1.83× |
| large/svd | 25.6792 | 13.9862 | 1.84× |
| square/norm2 | 2.7765 | 2.3713 | 1.17× |
| square/pinv | 6.5770 | 4.1782 | 1.57× |
| square/svd | 6.2465 | 3.8914 | 1.61× |

## External comparison at a worker limit of 1

| Fixture | GoAI ms | NumPy ms | SciPy ms | Residual | NumPy error | SciPy error |
|---|---:|---:|---:|---:|---:|---:|
| odd/svd | 2.04889 | 1.56508 | 1.56408 | 3.77e-15 | 1.66e-15 | 1.60e-15 |
| odd/pinv | 2.54127 | 1.60533 | 1.61354 | 3.72e-15 | 1.92e-14 | 1.19e-14 |
| odd/norm2 | 0.83881 | 0.86421 | 0.85375 | 0.00e+00 | 2.76e-16 | 1.38e-16 |
| large/svd | 27.60888 | 9.49971 | 9.54454 | 5.78e-15 | 2.17e-15 | 2.17e-15 |
| large/pinv | 33.26452 | 9.72267 | 9.71892 | 1.67e-14 | 6.90e-14 | 6.90e-14 |
| large/norm2 | 9.47420 | 5.79771 | 5.85112 | 0.00e+00 | 4.32e-15 | 4.32e-15 |
| thin/svd | 0.52973 | 0.58779 | 0.54596 | 2.89e-15 | 4.98e-16 | 4.98e-16 |
| thin/pinv | 0.53802 | 0.69646 | 0.66292 | 2.15e-15 | 3.85e-15 | 3.85e-15 |
| thin/norm2 | 0.35459 | 0.33850 | 0.32362 | 0.00e+00 | 2.63e-16 | 2.63e-16 |
| panel/svd | 0.41682 | 0.46287 | 0.46279 | 2.59e-15 | 9.81e-16 | 9.81e-16 |
| panel/pinv | 0.42633 | 0.50287 | 0.50600 | 1.61e-15 | 3.64e-15 | 3.64e-15 |
| panel/norm2 | 0.23527 | 0.23867 | 0.23675 | 0.00e+00 | 3.42e-16 | 3.42e-16 |
| rect/svd | 2.36634 | 2.46746 | 2.65146 | 3.86e-15 | 1.24e-15 | 1.24e-15 |
| rect/pinv | 2.81818 | 2.52862 | 2.71696 | 2.97e-15 | 3.98e-15 | 3.98e-15 |
| rect/norm2 | 1.05132 | 1.29971 | 1.44875 | 0.00e+00 | 1.54e-15 | 1.54e-15 |
| reverse/svd | 2.34060 | 3.43196 | 3.28163 | 3.72e-15 | 1.03e-15 | 1.03e-15 |
| reverse/pinv | 2.78522 | 3.47671 | 3.32125 | 3.12e-15 | 4.26e-15 | 4.26e-15 |
| reverse/norm2 | 1.06017 | 1.69692 | 1.67733 | 0.00e+00 | 7.47e-16 | 7.47e-16 |
| edge/svd | 0.67085 | 0.78908 | 0.79954 | 3.36e-15 | 1.32e-15 | 1.32e-15 |
| edge/pinv | 0.80666 | 0.81800 | 0.82017 | 2.35e-15 | 3.22e-15 | 3.22e-15 |
| edge/norm2 | 0.34274 | 0.40300 | 0.40221 | 0.00e+00 | 3.95e-16 | 3.95e-16 |
| small/svd | 0.06560 | 0.04608 | 0.04621 | 2.99e-15 | 1.45e-15 | 1.45e-15 |
| small/pinv | 0.06869 | 0.05396 | 0.05600 | 4.12e-15 | 4.59e-15 | 4.59e-15 |
| small/norm2 | 0.06108 | 0.02329 | 0.01946 | 0.00e+00 | 1.14e-15 | 1.14e-15 |
| square/svd | 6.49024 | 3.25033 | 3.26213 | 4.47e-15 | 1.63e-15 | 1.63e-15 |
| square/pinv | 8.04797 | 3.31979 | 3.34346 | 4.70e-15 | 2.91e-14 | 2.91e-14 |
| square/norm2 | 2.47129 | 1.93842 | 1.92304 | 0.00e+00 | 9.08e-16 | 9.08e-16 |
| tall/svd | 2.04364 | 2.27687 | 2.74058 | 3.20e-15 | 9.64e-16 | 1.12e-15 |
| tall/pinv | 2.10582 | 2.36904 | 2.83242 | 2.07e-15 | 3.47e-15 | 3.61e-15 |
| tall/norm2 | 1.01383 | 1.20300 | 1.64400 | 0.00e+00 | 3.57e-16 | 4.76e-16 |
| wide/svd | 2.05517 | 4.21667 | 3.94588 | 3.09e-15 | 9.53e-16 | 9.53e-16 |
| wide/pinv | 2.08692 | 4.25812 | 3.97388 | 2.04e-15 | 3.16e-15 | 3.16e-15 |
| wide/norm2 | 1.02883 | 2.03358 | 2.03213 | 0.00e+00 | 1.17e-15 | 1.17e-15 |
| onehot/svd | 0.22051 | 18.33100 | 20.80717 | 0.00e+00 | 1.57e-16 | 1.57e-16 |
| onehot/pinv | 0.21788 | 19.04300 | 22.15875 | 1.11e-16 | 4.64e-16 | 4.64e-16 |
| onehot/norm2 | 0.12967 | 9.28504 | 11.75054 | 0.00e+00 | 1.57e-16 | 1.57e-16 |
| sparse/svd | 0.92924 | 1.78304 | 1.96896 | 2.13e-15 | 1.07e-15 | 1.07e-15 |
| sparse/pinv | 0.94318 | 1.87083 | 2.05404 | 4.26e-15 | 5.52e-15 | 5.52e-15 |
| sparse/norm2 | 0.84890 | 1.29817 | 1.47237 | 0.00e+00 | 6.98e-16 | 6.98e-16 |
| blocks/svd | 5.82802 | 4.23725 | 4.43046 | 2.35e-15 | 1.20e-15 | 1.20e-15 |
| blocks/pinv | 6.02449 | 4.32417 | 4.52825 | 4.71e-15 | 5.58e-15 | 5.58e-15 |
| blocks/norm2 | 5.51276 | 2.40683 | 2.58950 | 0.00e+00 | 3.17e-15 | 3.17e-15 |
| dependent/svd | 9.43913 | 0.79717 | 0.80021 | 1.25e-14 | 6.36e-15 | 6.36e-15 |
| dependent/pinv | 9.59960 | 0.82137 | 0.82033 | 2.04e-08 | 7.84e-08 | 7.84e-08 |
| dependent/norm2 | 8.83338 | 0.38146 | 0.38033 | 0.00e+00 | 8.82e-15 | 8.82e-15 |

## External comparison at a worker limit of 12

| Fixture | GoAI ms | NumPy ms | SciPy ms | Residual | NumPy error | SciPy error |
|---|---:|---:|---:|---:|---:|---:|
| odd/svd | 1.83213 | 1.68304 | 1.67554 | 3.77e-15 | 1.66e-15 | 1.60e-15 |
| odd/pinv | 1.96035 | 1.74383 | 1.74242 | 3.72e-15 | 1.92e-14 | 1.19e-14 |
| odd/norm2 | 0.85211 | 0.86892 | 0.93746 | 0.00e+00 | 2.76e-16 | 1.38e-16 |
| large/svd | 13.83909 | 10.35317 | 10.27329 | 5.78e-15 | 2.17e-15 | 2.17e-15 |
| large/pinv | 14.36344 | 10.17708 | 10.65642 | 1.67e-14 | 6.90e-14 | 6.90e-14 |
| large/norm2 | 9.49963 | 6.25600 | 6.22946 | 0.00e+00 | 4.32e-15 | 4.32e-15 |
| thin/svd | 0.37389 | 0.66321 | 0.64158 | 2.89e-15 | 4.98e-16 | 4.98e-16 |
| thin/pinv | 0.38164 | 0.79600 | 0.78954 | 2.15e-15 | 3.85e-15 | 3.85e-15 |
| thin/norm2 | 0.23313 | 0.39104 | 0.37283 | 0.00e+00 | 2.63e-16 | 2.63e-16 |
| panel/svd | 0.27283 | 0.50642 | 0.51383 | 2.59e-15 | 9.81e-16 | 9.81e-16 |
| panel/pinv | 0.28236 | 0.56021 | 0.56342 | 1.61e-15 | 3.64e-15 | 3.64e-15 |
| panel/norm2 | 0.16315 | 0.26312 | 0.26554 | 0.00e+00 | 3.42e-16 | 3.42e-16 |
| rect/svd | 1.81749 | 2.84208 | 3.04842 | 3.86e-15 | 1.24e-15 | 1.24e-15 |
| rect/pinv | 1.89205 | 2.88154 | 3.11925 | 2.97e-15 | 3.98e-15 | 3.98e-15 |
| rect/norm2 | 1.04606 | 1.45767 | 1.60529 | 0.00e+00 | 1.54e-15 | 1.54e-15 |
| reverse/svd | 1.84099 | 3.90013 | 3.70075 | 3.72e-15 | 1.03e-15 | 1.03e-15 |
| reverse/pinv | 1.89298 | 3.86708 | 3.77817 | 3.12e-15 | 4.26e-15 | 4.26e-15 |
| reverse/norm2 | 1.05706 | 1.88850 | 1.88700 | 0.00e+00 | 7.47e-16 | 7.47e-16 |
| edge/svd | 0.59550 | 0.86187 | 0.86042 | 3.36e-15 | 1.32e-15 | 1.32e-15 |
| edge/pinv | 0.64918 | 0.87642 | 0.86196 | 2.35e-15 | 3.22e-15 | 3.22e-15 |
| edge/norm2 | 0.34332 | 0.44179 | 0.43875 | 0.00e+00 | 3.95e-16 | 3.95e-16 |
| small/svd | 0.06204 | 0.05133 | 0.04708 | 2.99e-15 | 1.45e-15 | 1.45e-15 |
| small/pinv | 0.06528 | 0.05467 | 0.05654 | 4.12e-15 | 4.59e-15 | 4.59e-15 |
| small/norm2 | 0.05831 | 0.02363 | 0.01933 | 0.00e+00 | 1.14e-15 | 1.14e-15 |
| square/svd | 3.81044 | 3.52492 | 3.47971 | 4.47e-15 | 1.63e-15 | 1.63e-15 |
| square/pinv | 4.15424 | 3.55950 | 3.57917 | 4.70e-15 | 2.91e-14 | 2.91e-14 |
| square/norm2 | 2.38116 | 2.08983 | 2.08533 | 0.00e+00 | 9.08e-16 | 9.08e-16 |
| tall/svd | 1.10510 | 3.28871 | 3.40067 | 3.20e-15 | 9.64e-16 | 1.12e-15 |
| tall/pinv | 1.13724 | 3.52712 | 3.65813 | 2.07e-15 | 3.47e-15 | 3.61e-15 |
| tall/norm2 | 0.59337 | 1.56871 | 2.07121 | 0.00e+00 | 3.57e-16 | 4.76e-16 |
| wide/svd | 1.10346 | 5.09671 | 4.83429 | 3.09e-15 | 9.53e-16 | 9.53e-16 |
| wide/pinv | 1.12619 | 5.00758 | 4.83488 | 2.04e-15 | 3.16e-15 | 3.16e-15 |
| wide/norm2 | 0.60218 | 2.25975 | 2.59267 | 0.00e+00 | 1.17e-15 | 1.17e-15 |
| onehot/svd | 0.28753 | 24.24413 | 26.18500 | 0.00e+00 | 1.57e-16 | 1.57e-16 |
| onehot/pinv | 0.23074 | 25.00558 | 27.05454 | 1.11e-16 | 4.64e-16 | 4.64e-16 |
| onehot/norm2 | 0.13020 | 10.62487 | 13.40504 | 0.00e+00 | 1.57e-16 | 1.57e-16 |
| sparse/svd | 0.96108 | 1.83354 | 2.00362 | 2.13e-15 | 1.07e-15 | 1.07e-15 |
| sparse/pinv | 0.97967 | 1.89746 | 2.08658 | 4.26e-15 | 5.52e-15 | 5.52e-15 |
| sparse/norm2 | 0.86398 | 1.32000 | 1.49463 | 0.00e+00 | 6.98e-16 | 6.98e-16 |
| blocks/svd | 1.74315 | 4.43379 | 4.66046 | 2.35e-15 | 1.20e-15 | 1.20e-15 |
| blocks/pinv | 1.84183 | 4.54012 | 4.86483 | 4.71e-15 | 5.58e-15 | 5.58e-15 |
| blocks/norm2 | 1.35992 | 2.59404 | 2.72646 | 0.00e+00 | 3.17e-15 | 3.17e-15 |
| dependent/svd | 6.87418 | 0.79383 | 0.79663 | 1.25e-14 | 6.36e-15 | 6.36e-15 |
| dependent/pinv | 6.89556 | 0.82688 | 0.82129 | 2.04e-08 | 7.84e-08 | 7.84e-08 |
| dependent/norm2 | 6.65925 | 0.37967 | 0.37608 | 0.00e+00 | 8.82e-15 | 8.82e-15 |

## Reproduction

Run at the repository root with SciPy, NumPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" d487f1e87
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./linalg -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./linalg -o $tmp/after$tag.test
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_INVERSE_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportInverseWorkload$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkInverseWorkload$' -test.benchmem -test.benchtime=120ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_inverse_workload.py $tmp/after.test --workers "$w" --rounds 5 >$tmp/comparison-$w.csv
done
for phase in after before before after after before before after after before;do
 echo "$phase"
 GOMAXPROCS=12 $tmp/$phase.test -test.run '^$' -test.bench '^BenchmarkInverseWorkload$/(odd|square|large)' -test.benchmem -test.benchtime=280ms
done >$tmp/recheck.txt
git worktree remove "$tmp/base"
```
