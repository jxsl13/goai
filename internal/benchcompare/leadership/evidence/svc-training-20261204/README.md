# Binary SVC training on Apple and Linux CPUs

GoAI and scikit-learn 1.9.1 fitted the same 12 binary classification problems per host. The coefficient-bound fix brought every benchmark model within the requested tolerance. The earlier solver met tolerance on three or four fixtures, depending on build and processor. Every revised GoAI model agreed with scikit-learn on all 1,619 held-out classifications across the twelve fixtures.

With one M2 Pro worker and Go SIMD, working-set shrinking and direct cubic powers reduced overlapping polynomial fit time from 5.394 to 1.887 ms and duplicate polynomial fit time from 3.150 to 1.006 ms. The overlapping linear fit increased from 3.687 to 3.985 ms. [Per-fixture measurements](fit-times.csv)

## Comparison coverage

Each count is the number of fixtures, out of twelve, with a lower median fit time than scikit-learn. The four settings on each row are portable Go with one and all assigned workers, then Go SIMD with one and all assigned workers. The Linux runner assigned four logical CPUs. The M2 Pro had twelve. Scikit-learn used its single-threaded LIBSVM fit throughout.

| Change | Processor | Portable 1 | Portable all | SIMD 1 | SIMD all |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coefficient bounds | Apple M2 Pro | 7 | 7 | 7 | 7 |
| Coefficient bounds | EPYC 7763 | 6 | 6 | 6 | 6 |
| Coefficient bounds | Neoverse-N2 | 9 | 9 | 9 | 9 |
| Working-set shrinking | Apple M2 Pro | 10 | 10 | 10 | 10 |
| Working-set shrinking | Xeon 6975P-C | 10 | 10 | 10 | 8 |
| Working-set shrinking | Neoverse-N2 | 12 | 12 | 12 | 12 |
| Vector exponential | Apple M2 Pro | 10 | 10 | 10 | 10 |
| Vector exponential | EPYC 7763 | 9 | 9 | 10 | 10 |
| Vector exponential | Neoverse-V3 | 9 | 10 | 9 | 10 |

These are within-run comparisons. GitHub assigned different x86 processors across runs. Within a machine, all three engines read the same serialized float64 inputs. Across machines, fixture hashes can differ. The measurements retain the full processor names and per-configuration fixture hashes. [Counts and qualification results](comparisons.csv) · [Fixture hashes](fixtures.csv)

## One-worker fit times

Times are milliseconds for the median of 18 calibrated samples on M2 Pro with Go SIMD. The last column counts launch orders in which the median of the three GoAI samples beat the median of the three scikit-learn samples.

| Fixture | GoAI | scikit-learn | Faster launch orders |
| --- | ---: | ---: | ---: |
| scorecard-rbf | 2.090 | 3.418 | 6/6 |
| breast-cancer-rbf | 0.768 | 1.255 | 6/6 |
| breast-cancer-linear | 1.469 | 1.128 | 0/6 |
| digits-parity-rbf | 12.861 | 15.391 | 6/6 |
| overlap-rbf | 1.146 | 2.097 | 6/6 |
| overlap-linear | 3.973 | 2.939 | 0/6 |
| overlap-poly | 1.878 | 1.996 | 6/6 |
| high-C-rbf | 0.155 | 0.410 | 6/6 |
| high-C-linear | 0.531 | 0.538 | 6/6 |
| duplicate-rbf | 0.708 | 1.498 | 6/6 |
| duplicate-poly | 1.004 | 1.267 | 6/6 |
| imbalance-rbf | 1.885 | 2.572 | 6/6 |

## Model quality

The following M2 Pro results separate changes to convergence from fit timing. The 4,000 × 20 RBF control retained 42 support vectors and took 79 GoAI solver passes after the coefficient-bound fix. On some fixtures, solving to the requested tolerance took longer or reduced held-out accuracy relative to the prematurely stopped fit. The outputs include the absolute differences in decision values from scikit-learn. [Quality, objectives and model hashes](quality.csv)

| Fixture | Earlier passes | Corrected passes | Earlier KKT gap | Corrected KKT gap | Earlier accuracy | Corrected accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| scorecard-rbf | 79 | 79 | 0.00095706 | 0.00095706 | 100.0% | 100.0% |
| breast-cancer-rbf | 217 | 217 | 0.00093272 | 0.00093272 | 98.4% | 98.4% |
| breast-cancer-linear | 2002 | 1722 | 5.806 | 0.00096328 | 93.7% | 96.8% |
| digits-parity-rbf | 2357 | 1092 | 0.099699 | 0.00097925 | 98.2% | 98.2% |
| overlap-rbf | 2184 | 335 | 0.21471 | 0.00097996 | 69.9% | 69.9% |
| overlap-linear | 2002 | 2487 | 5.895 | 0.00097915 | 53.1% | 69.9% |
| overlap-poly | 2223 | 671 | 1.3241 | 0.00097081 | 70.8% | 69.0% |
| high-C-rbf | 2092 | 299 | 0.9439 | 0.00099866 | 75.9% | 72.4% |
| high-C-linear | 2002 | 1502 | 5.7021 | 0.00083915 | 72.4% | 65.5% |
| duplicate-rbf | 194 | 194 | 0.00073215 | 0.00073215 | 56.3% | 56.3% |
| duplicate-poly | 2188 | 318 | 0.7816 | 0.00087365 | 66.2% | 71.8% |
| imbalance-rbf | 2125 | 499 | 0.27521 | 0.00097372 | 89.8% | 89.8% |

## x86 vector exponential

The following RBF fits used one worker on EPYC 7763. The earlier GoAI binary used scalar exponentiation on x86. The new binary can process four normal-range exponents at once using AVX2 and FMA. Both used the same float64 distance calculation and working-set solver. [Native benchmark run](https://github.com/jxsl13/goai/actions/runs/47344128192)

| Fixture | Earlier GoAI ms | New GoAI ms | scikit-learn ms | Faster vs earlier |
| --- | ---: | ---: | ---: | ---: |
| scorecard-rbf | 6.042 | 3.747 | 7.183 | 6/6 |
| breast-cancer-rbf | 1.869 | 1.182 | 2.997 | 6/6 |
| digits-parity-rbf | 27.650 | 20.569 | 24.049 | 6/6 |
| overlap-rbf | 3.511 | 1.781 | 4.583 | 6/6 |
| high-C-rbf | 0.362 | 0.265 | 1.122 | 6/6 |
| duplicate-rbf | 2.385 | 1.029 | 3.430 | 6/6 |
| imbalance-rbf | 4.803 | 2.937 | 5.333 | 6/6 |

An initial x86 SIMD build slowed the high-C RBF fit on Xeon 6975P-C from 0.205 to 0.457 ms with one worker. The fix clears the upper vector registers before returning to scalar SSE code. A second Xeon run directly compared the two vector builds at the same launch orders and measured 0.456 ms before the fix and 0.173 ms after it. All seven RBF medians improved at both worker counts in that comparison. The model output hashes matched across the two vector binaries. [Direct comparison](x86-controls.csv) · [Timings](x86-control-samples.csv) · [Model outputs](x86-control-quality.csv) · [Matched workflow](https://github.com/jxsl13/goai/actions/runs/47344126387)

## Numerical stress cases

A separate single-worker M2 Pro SIMD sweep varied row counts, feature counts, seeds, kernel and regularization across 1,536 problems. The revised solvers met the requested KKT tolerance on the same 1,450 fits. Eighty near-constant polynomial fits, five linear fits and one polynomial fit with duplicate rows exceeded it. The sweep recomputes the global gap from public training decisions after each fit. These stress fits were outside the timed scikit-learn comparison. [Sweep results](m2-sweep.csv) · [Fixture and test source](sweep_test.go.txt)

## Measurement and reproduction

Go 1.27.4 built all Go test binaries with CGO disabled. The SIMD configuration used GOEXPERIMENT=simd. Apple measurements ran on a 32 GiB M2 Pro with eight performance cores and four efficiency cores, macOS 27.0.1 and Python 3.14.7. Linux used Python 3.14.10. NumPy 2.5.5, SciPy 1.18.1 and scikit-learn 1.9.1 were pinned on all hosts.

Each experiment uses all six launch orders of earlier GoAI, revised GoAI and scikit-learn. Each fresh process reports three calibrated timings per fixture. The timed interval includes construction and public fit. Data generation, conversion from JSON, prediction, quality checks and process startup run outside that interval. Go also reports allocations and bytes per fit. [Raw timing samples](samples.csv)

The harness uses the bundled breast-cancer and digits datasets, the original GoAI RBF scorecard, and seeded overlapping, high-C, imbalanced and contradictory duplicate examples. Degrees, C, gamma, split and scaling are shared between the three engines. Every campaign verifies that a given engine repeats its model output byte for byte. GoAI qualification checks both the KKT gap and the signed margin violation at 0.001001, coefficient bounds, signed dual balance and a lower bound on the primal-dual gap. [Comparison harness](../../../../../testdata/bench_svc_working_sets.py)

The coefficient-bound experiment compared fb3d3a05 with 47d6f7d8. The M2 Pro binaries used af6b5feb, whose solver is identical to 47d6f7d8. The shrinking experiment compared 530920e9 with 40f8e467. The x86 exponential experiment compared 48c5e8f2 with 37e24b2e. Linux artifacts include both exact revisions, build settings and CPU details. [Coefficient bounds](https://github.com/jxsl13/goai/actions/runs/47337946127) · [Working-set shrinking](https://github.com/jxsl13/goai/actions/runs/47341746993)

To reproduce a native comparison, run the benchmark workflow at the chosen current revision and supply the earlier revision as its baseline. For a local comparison, build both classic test binaries and pass them to the same harness. The earliest baseline needs the current svm_compare_test.go file copied into its classic package to expose the benchmark. [Workflow and local commands](../../../../../.github/workflows/bench-svc.yml)

To rerun the numerical sweep in a disposable checkout, copy sweep_test.go.txt to classic/svc_diagnostic_test.go and run the following command at the repository root.

```sh
CGO_ENABLED=0 GOTOOLCHAIN=go1.27.4 GOEXPERIMENT=simd go test -cpu=1 -count=1 -v -run '^TestGlobalSVCGaps$' ./classic
```
