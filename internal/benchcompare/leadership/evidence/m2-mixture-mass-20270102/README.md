# Diagonal Gaussian mixture fitting with shared CSR columns

Apple M2 Pro, darwin/arm64, Go 1.27.5, NumPy 2.5.1, SciPy 1.18.0
and scikit-learn 1.9.0. All cases use float64. The
[fixtures](../../../../../classic/gmm_csr_test.go) extend the
[existing sparse cases](../m2-mixture-panels-20270102/README.md).
Shared and scattered each have 2,048 training rows, 256 features,
four components and 512 queries. Every row has 32 common coordinates,
either adjacent or seven columns apart, plus a marker and seven
background draws with replacement. denseCSR stores all 128 coordinates
of 1,024 training rows and 512 queries for three components.

## Fit time against 67de31014

Each median uses three 200 ms samples in base, new, new, base, base,
new order. The ratio divides prior time by current time. B and allocs
are per fit. P limits Go concurrency. The raw gma*-p*.txt files include
all six samples per case. Conversion to CSR is outside timing.

| Case | Op | Build | P | Prior ms | Now ms | Ratio | Prior B | Now B | Prior allocs | Now allocs |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| overlap | fit | native | 1 | 2.438 | 2.469 | 0.99× | 234448 | 234448 | 77 | 77 |
| tokens | fit | native | 1 | 1.784 | 1.787 | 1.00× | 1025670 | 1025670 | 51 | 51 |
| wide | fit | native | 1 | 0.559 | 0.558 | 1.00× | 1165795 | 1165795 | 47 | 47 |
| shared | fit | native | 1 | 2.320 | 1.558 | 1.49× | 286760 | 286692 | 47 | 47 |
| scattered | fit | native | 1 | 2.683 | 1.704 | 1.57× | 286784 | 286703 | 47 | 47 |
| denseCSR | fit | native | 1 | 8.452 | 2.098 | 4.03× | 154743 | 154732 | 48 | 48 |
| overlap | fit | native | 12 | 1.626 | 1.678 | 0.97× | 237495 | 237357 | 96 | 96 |
| tokens | fit | native | 12 | 1.450 | 1.479 | 0.98× | 1040065 | 1042276 | 55 | 55 |
| wide | fit | native | 12 | 0.463 | 0.462 | 1.00× | 1165885 | 1165885 | 49 | 49 |
| shared | fit | native | 12 | 1.497 | 1.280 | 1.17× | 290782 | 289496 | 53 | 53 |
| scattered | fit | native | 12 | 1.701 | 1.434 | 1.19× | 290111 | 290062 | 53 | 53 |
| denseCSR | fit | native | 12 | 3.812 | 1.396 | 2.73× | 157521 | 156619 | 57 | 57 |
| overlap | fit | purego | 1 | 2.749 | 2.782 | 0.99× | 234440 | 234440 | 77 | 77 |
| tokens | fit | purego | 1 | 1.965 | 1.957 | 1.00× | 1024619 | 1024619 | 51 | 51 |
| wide | fit | purego | 1 | 0.567 | 0.567 | 1.00× | 1165795 | 1165795 | 47 | 47 |
| shared | fit | purego | 1 | 2.715 | 1.976 | 1.37× | 286566 | 286565 | 47 | 47 |
| scattered | fit | purego | 1 | 3.073 | 2.102 | 1.46× | 286567 | 286565 | 47 | 47 |
| denseCSR | fit | purego | 1 | 9.127 | 2.796 | 3.26× | 146533 | 146532 | 47 | 47 |
| overlap | fit | purego | 12 | 1.825 | 1.810 | 1.01× | 234974 | 234933 | 94 | 94 |
| tokens | fit | purego | 12 | 1.499 | 1.516 | 0.99× | 1024774 | 1024785 | 55 | 55 |
| wide | fit | purego | 12 | 0.468 | 0.468 | 1.00× | 1165879 | 1165888 | 49 | 49 |
| shared | fit | purego | 12 | 1.686 | 1.480 | 1.14× | 286803 | 286771 | 52 | 52 |
| scattered | fit | purego | 12 | 1.875 | 1.669 | 1.12× | 286802 | 286788 | 52 | 52 |
| denseCSR | fit | purego | 12 | 4.015 | 1.560 | 2.57× | 146766 | 146773 | 55 | 55 |

## Independent fits against scikit-learn

The [comparison harness](../../../mixture_compare.py) times native Go
CSR and dense sklearn fits separately with three rounds and a common
worker limit. The ratio divides sklearn time by Go time. LL is mean
held-out log likelihood. Higher is better. Both use a single start,
seed 1, diagonal covariance, regularization 1e-6 and at most eight
iterations. The initializers differ. Overlap reaches the iteration
limit with worse Go LL, so its speed ratio does not imply equal quality.
The gma*-ext*.csv files include portable results, dense Go timings and
evaluation checks against sklearn and a SciPy CSR implementation with
precomputed squared inputs.

| Case | P | Go ms | sklearn ms | Ratio | Go LL | sklearn LL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| denseCSR | 1 | 2.094 | 1.841 | 0.88× | -183.371 | -183.371 |
| overlap | 1 | 2.459 | 7.142 | 2.90× | 15.171 | 32.928 |
| scattered | 1 | 1.725 | 4.815 | 2.79× | 36.207 | 36.207 |
| shared | 1 | 1.614 | 4.857 | 3.01× | 33.197 | 33.197 |
| tokens | 1 | 1.780 | 60.276 | 33.86× | -93658.087 | -93658.087 |
| wide | 1 | 0.559 | 62.669 | 112.11× | -2266650.717 | -2266650.717 |
| denseCSR | 12 | 1.408 | 2.333 | 1.66× | -183.371 | -183.371 |
| overlap | 12 | 1.674 | 8.780 | 5.25× | 15.171 | 32.928 |
| scattered | 12 | 1.442 | 5.560 | 3.85× | 36.207 | 36.207 |
| shared | 12 | 1.288 | 5.301 | 4.12× | 33.197 | 33.197 |
| tokens | 12 | 1.474 | 48.403 | 32.83× | -93658.087 | -93658.087 |
| wide | 12 | 0.468 | 64.443 | 137.57× | -2266650.717 | -2266650.717 |

## Reproduction

Copy only the updated classic/gmm_csr_test.go into a separate checkout
of 67de31014. Build both revisions with the commands below, using
distinct binary and export paths. Repeat with -tags=purego and P=12.
The exported initial parameters, final parameters, histories, queries
and results compared byte for byte within each build and worker count.
With Go's initial parameters, sklearn matched fitted means, weights,
variances and held-out LL at absolute and relative tolerances of 1e-9.
The harness checks labels exactly and scores and probabilities at the
same tolerances.

```sh
P=1
export GOMAXPROCS=$P VECLIB_MAXIMUM_THREADS=$P
go test -c ./classic -o /tmp/gmm.test
mkdir -p /tmp/gmm-export
GOAI_MIXTURE_DIR=/tmp/gmm-export /tmp/gmm.test -test.run '^TestExportMixtureCSR$'
/tmp/gmm.test -test.run '^$' -test.bench '^BenchmarkMixtureCSR$/.*/fit$' -test.benchmem -test.benchtime 200ms
python3 internal/benchcompare/mixture_compare.py /tmp/gmm.test --csr --workers "$P" --rounds 3
```
