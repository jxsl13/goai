# Sparse diagonal Gaussian mixtures

Apple M2 Pro, Go 1.27.5 darwin/arm64, NumPy 2.5.1, SciPy 1.18.0
and scikit-learn 1.9.0. The [fixtures](../../../../../classic/gmm_csr_test.go)
use float64 and store up to eight values per row. Each row has a
noisy cluster feature and seven random feature writes. Collisions
overwrite earlier writes.

| Case | Fit rows | Features | Components | Query rows | Cluster offset |
|---|---:|---:|---:|---:|---:|
| overlap | 2048 | 128 | 3 | 1024 | 0.35 |
| tokens | 4096 | 1024 | 8 | 2048 | 12 |
| wide | 1024 | 4096 | 4 | 512 | 12 |

## Measurements

Each ratio divides the comparison time by GoAI CSR time. A ratio
above one favors GoAI CSR. The [one-worker](p1.csv) and
[twelve-worker](p12.csv) files contain median nanoseconds, iteration
counts, held-out mean log likelihoods and errors. The worker setting
limits GOMAXPROCS and native Python thread pools. Individual operations
can use fewer threads. Go takes five samples targeting 100 ms each.
Python takes five calls after warm-up. Input construction and format
conversion are outside the timers.

| Case | Operation | Workers | GoAI CSR µs | Dense GoAI | scikit-learn | SciPy CSR |
|---|---|---:|---:|---:|---:|---:|
| overlap | fit | 1 | 2667.7 | 1.75× | 2.67× | — |
| overlap | eval | 1 | 90.2 | 1.37× | 2.26× | 0.91× |
| tokens | fit | 1 | 1987.6 | 9.80× | 23.84× | — |
| tokens | eval | 1 | 258.8 | 10.14× | 6.65× | 0.73× |
| wide | fit | 1 | 578.3 | 18.25× | 108.94× | — |
| wide | eval | 1 | 48.9 | 29.17× | 35.58× | 1.07× |
| overlap | fit | 12 | 1775.4 | 1.39× | 5.81× | — |
| overlap | eval | 12 | 58.4 | 1.00× | 3.87× | 1.53× |
| tokens | fit | 12 | 1488.5 | 9.70× | 32.95× | — |
| tokens | eval | 12 | 102.9 | 4.70× | 17.90× | 1.96× |
| wide | fit | 12 | 468.6 | 16.24× | 138.50× | — |
| wide | eval | 12 | 50.0 | 6.39× | 35.55× | 1.11× |

## What the comparison covers

Fit includes initialization and EM. Both libraries use a single seeded
start, diagonal covariance, regularization of 1e-6 and tolerance of 1e-3.
They can choose different initial centers. On tokens and wide both
finished in two iterations and their held-out mean log likelihoods
agreed to within 1e-8. Both overlap fits reached the eight-iteration
cap. Scikit-learn warned about convergence and obtained a higher
held-out mean log likelihood (32.93 versus 15.17). Treat that row as
time for a bounded run with different fit quality. The Go tests compare
CSR and dense weights, means, variances and likelihood histories.

Evaluation uses identical GoAI parameters in all implementations.
GoAI reuses all three output buffers and includes CSR validation and
the per-component zero-input quadratic. Scikit-learn uses its internal
one-pass log density and responsibility routine on dense observations.
The SciPy reference uses two sparse matrix products, precomputing the
squared query, linear and quadratic coefficients and constant offset
outside timing. It reuses label and score arrays and allocates product
results. This favors repeated scoring of a fixed sparse query.
The [driver](../../../mixture_compare.py) checks CSR scores and
probabilities against both references with relative and absolute
tolerance 1e-9, and requires identical labels.

## Reproduction

From the repository root with the packages above installed, run

```sh
set -e
tmp=$(mktemp -d)
go test ./classic -run 'GMMCSR|ExampleGaussianMixture'
go test -c ./classic -o "$tmp/classic.test"
for p in 1 12; do
  python3 internal/benchcompare/mixture_compare.py "$tmp/classic.test" \
    --csr --workers "$p" --rounds 5 > "$tmp/p$p.csv"
done
```
