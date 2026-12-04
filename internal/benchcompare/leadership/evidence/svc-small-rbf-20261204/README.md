# Small RBF kernel caches and native SVC training

On Apple M2 Pro with one SIMD worker, the 99-row high-C RBF fit fell from 0.143 to 0.111 ms. In the separate direct C++ campaign GoAI took 0.111 ms, serial LIBSVM 0.114 ms and OpenMP LIBSVM 0.124 ms. Both experiments used Go 1.27.4 and identical inputs within each campaign. [Previous and current fits](fit-times.csv) · [Direct native comparisons](native-fit-times.csv)

## Comparison coverage

The original 17 fixtures cover linear, cubic and RBF fits. Fourteen additional RBF fixtures cover overlapping and separated data at training sizes from 32 to 256 rows. In the direct comparison, a GoAI win requires a lower median than serial C++ LIBSVM 3.37, LIBSVM with the same OpenMP worker count as GoAI, and scikit-learn 1.9.1 on that fixture. Each cell gives the original-suite count followed by the extended-suite count.

| Host | Portable 1 | Portable all | SIMD 1 | SIMD all |
| --- | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 17/17 · 24/31 | 17/17 · 26/31 | 17/17 · 24/31 | 17/17 · 27/31 |
| Xeon 6975P-C | 16/17 · 29/31 | 16/17 · 29/31 | 17/17 · 31/31 | 16/17 · 30/31 |
| Neoverse-N2 | 16/17 · 23/31 | 11/17 · 16/31 | 17/17 · 24/31 | 13/17 · 18/31 |

The M2 Pro had twelve logical CPUs and the Linux runners had four. Actual processors can differ between the previous-revision and C++ jobs. Each native executable was built with -O3 and -march=native. Scikit-learn used one native fit thread throughout. [All 35,712 native timings](native-samples.csv) · [Counts per reference engine](native-comparisons.csv) · [Native model checks](native-quality.csv)

## One-worker RBF fit times on M2 Pro

Times are milliseconds with Go SIMD enabled. The first pair of columns comes from the previous/current experiment. The last three columns come from the separate four-engine experiment, where GoAI, serial C++, OpenMP C++ and scikit-learn rotated between all launch positions.

| Fixture | Earlier GoAI | Current GoAI | GoAI vs C++ | Serial LIBSVM | OpenMP LIBSVM |
| --- | ---: | ---: | ---: | ---: | ---: |
| high-C-rbf | 0.143 | 0.111 | 0.111 | 0.114 | 0.124 |
| small-overlap-32x4-rbf | 0.011 | 0.011 | 0.011 | 0.011 | 0.014 |
| small-separated-32x4-rbf | 0.005 | 0.006 | 0.006 | 0.005 | 0.006 |
| small-overlap-64x4-rbf | 0.034 | 0.037 | 0.037 | 0.035 | 0.040 |
| small-separated-64x4-rbf | 0.014 | 0.018 | 0.018 | 0.014 | 0.016 |
| small-overlap-128x8-rbf | 0.127 | 0.139 | 0.139 | 0.172 | 0.186 |
| small-separated-128x8-rbf | 0.041 | 0.049 | 0.049 | 0.048 | 0.051 |
| small-overlap-256x12-rbf | 0.499 | 0.543 | 0.542 | 0.802 | 0.839 |
| small-separated-256x12-rbf | 0.073 | 0.095 | 0.095 | 0.107 | 0.111 |
| small-overlap-192x48-rbf | 0.687 | 0.524 | 0.532 | 1.926 | 1.957 |
| small-separated-192x48-rbf | 0.194 | 0.210 | 0.209 | 0.498 | 0.504 |
| small-overlap-96x4-rbf | 0.064 | 0.072 | 0.072 | 0.067 | 0.077 |
| small-separated-96x4-rbf | 0.020 | 0.026 | 0.026 | 0.019 | 0.021 |
| small-overlap-160x16-rbf | 0.269 | 0.265 | 0.265 | 0.452 | 0.473 |
| small-separated-160x16-rbf | 0.049 | 0.065 | 0.064 | 0.080 | 0.083 |

The current M2 Pro one-worker SIMD fit was faster than the preceding revision on 11 of 31 fixtures. The largest relative slowdown in that configuration was small-separated-160x16-rbf, from 0.049 to 0.065 ms. [Per-fixture timing and order counts](fit-times.csv)

Taking the fastest measured median per engine over both builds and worker settings, GoAI led all references on 27 of 31 M2 Pro fixtures. The per-configuration counts above compare engines within the same campaign.

The following counts compare the current GoAI revision with the preceding GoAI revision in the three-engine experiment. Each count covers all 31 fixtures. The raw timing rows retain the size of each improvement and regression.

| Host | Portable 1 | Portable all | SIMD 1 | SIMD all |
| --- | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 16/31 | 18/31 | 11/31 | 8/31 |
| EPYC 9V45 96-Core Processor | 16/31 | 16/31 | 19/31 | 17/31 |
| Neoverse-N2 | 24/31 | 23/31 | 19/31 | 17/31 |

The largest relative slowdown on each one-worker SIMD host occurred on the following fits. Times are milliseconds.

| Host | Fixture | Earlier GoAI | Current GoAI |
| --- | ---: | ---: | ---: |
| Apple M2 Pro | small-separated-160x16-rbf | 0.049 | 0.065 |
| EPYC 9V45 96-Core Processor | small-separated-96x4-rbf | 0.017 | 0.019 |
| Neoverse-N2 | small-separated-96x4-rbf | 0.031 | 0.040 |

## Fit quality and memory

The cache fills a column when the solver first selects it and reuses symmetric entries for rows already computed. It allocates space for at most eight new columns at a time. At 256 rows the complete set of float64 column values is 512 KiB. The small cache retains the prediction kernel’s feature accumulation order and math.Exp results. An x86 SIMD build evaluates four normal-range exponents together using the range reduction, polynomial, rounding and final scaling from Go’s AVX/FMA math.Exp. Exceptional arguments use the scalar implementation. Native tests compare result bits across scaling, rounding boundaries, subnormals, infinities and NaNs, with FMA and AVX2 individually disabled as controls. Accepted free-coefficient trials must satisfy all box constraints, the signed dual equality, every margin and the full working-set gap.

An earlier small-cache build used scalar math.Exp on x86. On EPYC 7763, its 256-row separated fit took 0.196 ms versus 0.113 ms for the previous production revision. The final vector build on EPYC 9V45 96-Core Processor took 0.070 ms versus 0.072 ms for that same production revision on its own runner. The native regression test checks every output bit against math.Exp. [x86 revision and host comparison](x86-exponential-control.csv) · [Earlier workflow](https://github.com/jxsl13/goai/actions/runs/47360867540) · [Go exponential implementation](https://go.dev/src/math/exp_amd64.s)

| Stress sweep | Fits | Earlier within tolerance | Current within tolerance | Previously passing fits lost |
| --- | ---: | ---: | ---: | ---: |
| original | 1536 | 1455 | 1455 | 0 |
| held-out | 3744 | 3534 | 3534 | 0 |

The high-C RBF fit used 104,112 and 104,800 bytes per fit in the earlier and current builds. Allocations moved from 289 to 136 per fit on one M2 Pro SIMD worker.

The public decision check covers all training rows. Each benchmark process also exports the complete support-coefficient vector, intercept and training and held-out decisions to the shared quality harness. The CSV records model hashes, signed feasibility, margin violation, KKT gap, primal-dual gap, held-out accuracy and agreements with scikit-learn. [1,116 fitted-model records](quality.csv) · [Stress results](m2-stress.csv)

Cholesky factorization also serves ordinary least squares and softmax regression. Their public fit times in milliseconds were measured in six alternating process pairs on the M2 Pro. The numerical tests compare all factor entries against the scalar factorization across block boundaries. [Raw Cholesky caller controls](cholesky-callers.csv)

| Public fit | Earlier 1 | Current 1 | Earlier 12 | Current 12 |
| --- | ---: | ---: | ---: | ---: |
| OLSFit_512x64 | 0.264 | 0.236 | 0.257 | 0.231 |
| OLSFit_256x16 | 0.024 | 0.024 | 0.025 | 0.025 |
| SoftmaxFit_512x16x4_s50 | 1.438 | 1.390 | 1.099 | 1.078 |

All 31 current fits passed the KKT and margin thresholds. With one M2 Pro SIMD worker GoAI agreed with scikit-learn on 3,308 of 3,309 held-out signs. The earlier GoAI fit agreed on 3,308. Per-fixture accuracy and the largest absolute decision differences are recorded in the quality table. [Per-model quality](quality.csv)

## Reproduction

The previous commit is b3e94f0b and the current implementation is de421777. Each previous/current/scikit-learn comparison uses all six launch orders with three calibrated samples per process. The C++ comparison uses eight balanced launch orders and three samples per process. Data preparation, process startup, prediction and serialization are outside fit timing. The positions of all four engines and every ordered pair of neighbors are balanced. [20,088 previous/current timings](samples.csv) · [Primary fixture hashes](fixtures.csv) · [Native fixture hashes](native-fixtures.csv)

Run the SVC benchmark workflow at the chosen current revision and supply the earlier revision as baseline. Its script enables the extended linear cases and small RBF cases, compiles both Go configurations and both C++ binaries, and records the worker counts and compiler versions. [Native workflow run](https://github.com/jxsl13/goai/actions/runs/47364332261) · [Build commands](../../../../../.github/workflows/bench-svc.yml) · [Fixture generator](../../../../../testdata/bench_svc_working_sets.py) · [Upstream C++ source](https://github.com/cjlin1/libsvm/tree/6b907139084abf2da4d6d3cb10dc3b7eaffa2fbb)
