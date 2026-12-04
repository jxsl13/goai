# Binary SVC training with free-coefficient solves

GoAI fitted all 17 classification fixtures faster than scikit-learn 1.9.1 on Apple M2 Pro in both portable and SIMD builds, with one and twelve Go workers. Every current GoAI model met the requested training tolerance. Both GoAI revisions matched scikit-learn on 2,748 of the 2,749 held-out decisions, with one differing label on linear digits parity. [Fit times](fit-times.csv) · [Model quality](quality.csv)

## Comparison with scikit-learn

The counts give the number of lower GoAI median fit times across 17 shared fixtures. The digits fixtures classify even versus odd digits. Linux runners had four assigned logical CPUs. Scikit-learn used its single-threaded fit throughout.

| Host | Portable 1 | Portable all | SIMD 1 | SIMD all |
| --- | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 17/17 | 17/17 | 17/17 | 17/17 |
| Xeon 6975P-C | 16/17 | 16/17 | 17/17 | 16/17 |
| Neoverse-N2 | 17/17 | 17/17 | 17/17 | 17/17 |

The following linear fits used one worker on M2 Pro with SIMD enabled. Each median pools 18 observations across six fresh-process launch orders. The last column counts orders in which the current GoAI median beat the scikit-learn median.

| Fixture | Earlier GoAI ms | Current GoAI ms | scikit-learn ms | Faster orders |
| --- | ---: | ---: | ---: | ---: |
| breast-cancer-linear | 1.432 | 0.392 | 1.134 | 6/6 |
| overlap-linear | 3.948 | 1.989 | 2.943 | 6/6 |
| high-C-linear | 0.522 | 0.336 | 0.539 | 6/6 |
| duplicate-linear | 0.909 | 0.649 | 1.321 | 6/6 |
| digits-parity-linear | 241.311 | 37.015 | 51.511 | 6/6 |
| tall-linear | 35.960 | 15.757 | 22.954 | 6/6 |
| wide-linear | 21.618 | 4.907 | 15.124 | 6/6 |
| rank-deficient-linear | 5.628 | 2.227 | 4.001 | 6/6 |

The historical 4,000 × 20 RBF control moved from 2.060 to 2.107 ms on this configuration. The complete comparison includes all RBF and polynomial changes, with bytes and allocations for GoAI. [All 204 comparisons](fit-times.csv) · [11,016 fit measurements](samples.csv)

## Direct comparison with upstream C++ LIBSVM

A second experiment timed the upstream C++ svm_train API directly. It includes a serial binary and an OpenMP binary assigned the same number of workers as GoAI. Each cell below counts the shapes where GoAI had a lower median than all three reference engines, including scikit-learn. The reference keeps its fastest eligible implementation for each fixture. [Per-engine counts](native-comparisons.csv) · [Native fit times](native-fit-times.csv)

| Host | Portable 1 | Portable all | SIMD 1 | SIMD all |
| --- | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 16/17 | 16/17 | 16/17 | 16/17 |
| Xeon 6975P-C | 15/17 | 15/17 | 16/17 | 15/17 |
| Neoverse-N2 | 15/17 | 10/17 | 16/17 | 12/17 |

For one SIMD worker on M2 Pro, the medians in milliseconds were as follows. The C++ worker converts dense input to standard LIBSVM sparse nodes before timing. Each fresh public fit uses a 200 MiB cache, shrinking and the same C, gamma, degree and tolerance as the other engines. The native API exposes the support coefficients, intercept and decisions. Its public model does not expose a step count. [Pinned LIBSVM 3.37 implementation](https://github.com/cjlin1/libsvm/tree/6b907139084abf2da4d6d3cb10dc3b7eaffa2fbb)

| Fixture | GoAI | LIBSVM serial | LIBSVM OpenMP | scikit-learn |
| --- | ---: | ---: | ---: | ---: |
| scorecard-rbf | 2.122 | 4.256 | 4.313 | 3.415 |
| breast-cancer-rbf | 0.759 | 1.675 | 1.689 | 1.253 |
| breast-cancer-linear | 0.395 | 1.020 | 1.039 | 1.129 |
| digits-parity-rbf | 12.740 | 33.493 | 33.841 | 15.384 |
| overlap-rbf | 1.116 | 1.865 | 1.949 | 2.090 |
| overlap-linear | 1.990 | 2.495 | 2.635 | 2.937 |
| overlap-poly | 1.369 | 1.753 | 1.835 | 1.997 |
| high-C-rbf | 0.143 | 0.114 | 0.124 | 0.411 |
| high-C-linear | 0.345 | 0.360 | 0.362 | 0.539 |
| duplicate-rbf | 0.693 | 1.032 | 1.096 | 1.496 |
| duplicate-poly | 0.705 | 0.836 | 0.899 | 1.265 |
| imbalance-rbf | 1.778 | 3.047 | 3.156 | 2.562 |
| duplicate-linear | 0.652 | 0.852 | 0.924 | 1.320 |
| digits-parity-linear | 37.324 | 92.409 | 94.384 | 51.441 |
| tall-linear | 15.827 | 23.860 | 25.663 | 22.939 |
| wide-linear | 4.938 | 14.789 | 14.853 | 15.118 |
| rank-deficient-linear | 2.230 | 3.992 | 4.141 | 3.996 |

The four-engine experiment uses two four-order Williams squares. Each engine occupies every launch position twice and follows each other engine twice. A process reports three calibrated timings per fixture, for 24 samples per engine per fixture. Native output values are normalized to the positive class before the shared quality checks. [19,584 observations](native-samples.csv) · [Native comparisons and decisions](native-quality.csv) · [Workflow run](https://github.com/jxsl13/goai/actions/runs/47354262784)

On held-out digit row 344, the true label was −1. GoAI returned a score of −0.003489, both C++ builds returned −0.001762, and scikit-learn returned +0.001135. All five regenerated model exports, including the earlier GoAI fit, matched the hashes recorded in the one-worker M2 Pro SIMD campaigns. [Individual decision values](held-out-differences.csv)

## Convergence

The 96-feature wide fit reached its 24900-pass limit in the earlier M2 Pro SIMD build with a KKT gap of 0.0014493. The current fit finished after 2067 passes with a gap of 2.795e-09. For an accepted linear solution, GoAI reconstructs the full kernel expansion in public prediction order and checks the coefficient bounds, signed dual balance, every training margin and the global KKT gap.

| Numerical sweep | Fits | Earlier within tolerance | Current within tolerance | Lost | Gained |
| --- | ---: | ---: | ---: | ---: | ---: |
| original | 1536 | 1450 | 1455 | 0 | 5 |
| held-out | 3744 | 3466 | 3534 | 0 | 68 |

The two single-worker stress sweeps contain 5,280 fits. All 291 remaining gaps above 0.001001 occurred on polynomial fits. The sweep reconstructs the global gap from public training decisions. [All stress results](m2-stress.csv)

## Reproduction

The earlier GoAI commit is fc746154 and the implementation commit is c1929ec8. The direct C++ comparison uses the same GoAI solver. Both experiments used Go 1.27.4 with CGO disabled. SIMD builds used GOEXPERIMENT=simd. NumPy 2.5.5, SciPy 1.18.1 and scikit-learn 1.9.1 were pinned. Each host used identical serialized float64 rows for all engines in that campaign. Full processor names, versions and revisions are recorded in the host files. [Primary fixture hashes](fixtures.csv) · [Native fixture hashes](native-fixtures.csv)

The primary experiment rotates the three engines through all six process orders. Each engine fits fresh models on materialized input data. The timed interval excludes preprocessing, process startup, prediction and output serialization. The Go and scikit-learn comparison checks that each engine repeats its own output hash on every campaign. The native comparison applies the same checks to both C++ binaries. [Previous/current workflow](https://github.com/jxsl13/goai/actions/runs/47351820056) · [Build and launch commands](../../../../../.github/workflows/bench-svc.yml) · [Fixture generator](../../../../../testdata/bench_svc_working_sets.py)

The SVC solver shares a Cholesky implementation with least-squares and softmax regression. Six alternating process pairs measured both existing public estimators with one and twelve M2 Pro workers. Tests verify that successful and failed factorizations preserve both inputs required by a damping retry. [Caller timing controls](cholesky-callers.csv)

The original numerical sweep uses the existing fixture source. The held-out sweep uses the same generator and C values, seeds 8 through 19, and (rows, features) of (63, 3), (127, 6), (255, 7), (256, 7), (257, 7) and (513, 15). Run TestGlobalSVCGaps at each revision with CGO_ENABLED=0, GOEXPERIMENT=simd and -cpu=1. [Fixture source](../svc-training-20261204/sweep_test.go.txt)
