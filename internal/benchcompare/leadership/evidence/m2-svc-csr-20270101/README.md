# Sparse binary support vector classification

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
NumPy 2.5.1 and SciPy 1.18.0. The [example](../../../../../classic/example_test.go)
uses FitCSR, DecisionFunctionCSR and PredictCSR.

## Implementation and limits

For linear and polynomial kernels, fit builds lists of row indices
and values per feature. A kernel column starts at zero and consumes
only lists corresponding to the selected row's stored features.
This preserves feature order. Prediction repeats the same calculation
against the support set and reduces in support order. Linear labels
can also use a single coefficient vector with a rounding bound.
Uncertain signs use the full support expansion. RBF uses an ordered
merge of both rows for squared distance and retains the existing
exponential implementations.

CSR fitting keeps only the support rows after training. Calling
SupportVectors explicitly materializes a dense copy, which can be
large. Automatic gamma groups the contribution of implicit zeros
when computing variance. That can change rounding relative to dense
fitting. Small RBF fits may use different cache and solver schedules.
Use fixed gamma for the paired tests below.

The dense API still checks for binary kernels before trying sparse
compression. The automatic index applies to eligible inputs with
96 to 4096 features and up to 32 entries per row. RBF requires at
least 1536 features because merging moderately sparse rows can cost
more than vectorized dense arithmetic. Direct CSR keeps the sparse
representation even below that threshold. A completely populated
CSR input borrows dense views of its values.

## Workloads

The [generator](../../../../../classic/svm_sparse_workload_test.go)
draws Gaussian noise with seed (311, 71). The first coordinate
includes a class-dependent shift of 0.3. Remaining coordinates are
sampled with replacement except in dense. Each fit uses C=1, gamma
0.25, tolerance 0.001 and, for the polynomial kernel, degree 2
and offset 0.5. Prediction uses 129 held-out queries.

| Case | Training rows | Features | Maximum active | Kernel |
|---|---:|---:|---:|---|
| linear | 768 | 256 | 7 | Linear |
| linearWide | 1024 | 1024 | 12 | Linear |
| poly | 768 | 256 | 7 | Polynomial |
| polyWide | 1024 | 1024 | 12 | Polynomial |
| rbf | 768 | 256 | 7 | RBF |
| rbfWide | 1024 | 1024 | 12 | RBF |
| rbfLong | 512 | 2048 | 5 | RBF |
| odd | 513 | 131 | 5 | Polynomial |
| dense | 512 | 128 | 128 | Linear |

## Paired Go measurements

Fit times are milliseconds. Ratios divide the median at 609cac327
by the updated median for the existing dense input API. Score and
label ratios refer to DecisionFunction and Predict respectively.
CSR timings exclude conversion. Each median uses three interleaved
100 ms samples. Slow fits may have only one iteration per sample.
See [native one](sv-1.txt), [native twelve](sv-12.txt),
[portable one](svpurego-1.txt) and [portable twelve](svpurego-12.txt)
for all timings and allocation counts.

The nine exports matched the baseline byte for byte within each
build and worker limit for both Go APIs. Exports include solver step
count, support vectors, dual coefficients, intercept, gamma, scores
and labels. At one worker the native polyWide fit fell from 76.37
to 4.77 ms. LinearWide decision scores improved 17.55×. The
existing linear label shortcut was already faster than evaluating
all support contributions and changed little. Linear label time rose by about 3% at twelve workers.
The sparse RBF exponential pass follows the same worker boundaries
as dense scoring so vector and scalar tails round identically.

| Case | Build | Workers | Prior fit | New fit | Fit ratio | CSR fit | Score ratio | Label ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| linear | native | 1 | 18.51 | 10.13 | 1.83× | 9.80 | 4.93× | 0.99× |
| linearWide | native | 1 | 70.44 | 5.45 | 12.91× | 4.25 | 17.55× | 1.00× |
| poly | native | 1 | 11.26 | 2.21 | 5.10× | 1.95 | 3.23× | 3.24× |
| polyWide | native | 1 | 76.37 | 4.77 | 16.00× | 3.93 | 10.73× | 10.80× |
| rbf | native | 1 | 10.93 | 10.90 | 1.00× | 20.45 | 1.00× | 1.00× |
| rbfWide | native | 1 | 78.27 | 77.98 | 1.00× | 70.72 | 1.00× | 1.00× |
| rbfLong | native | 1 | 36.18 | 6.59 | 5.49× | 5.97 | 4.74× | 4.77× |
| odd | native | 1 | 2.74 | 0.91 | 3.02× | 0.80 | 1.94× | 1.95× |
| dense | native | 1 | 5.99 | 6.00 | 1.00× | 6.06 | 1.00× | 0.98× |
| linear | native | 12 | 18.18 | 10.02 | 1.82× | 9.80 | 2.95× | 0.97× |
| linearWide | native | 12 | 41.20 | 5.25 | 7.85× | 4.22 | 9.49× | 0.98× |
| poly | native | 12 | 10.58 | 2.14 | 4.94× | 1.94 | 2.56× | 2.56× |
| polyWide | native | 12 | 42.17 | 4.53 | 9.31× | 3.91 | 7.69× | 7.74× |
| rbf | native | 12 | 10.30 | 10.29 | 1.00× | 20.76 | 1.00× | 1.00× |
| rbfWide | native | 12 | 43.09 | 43.27 | 1.00× | 36.05 | 1.00× | 1.00× |
| rbfLong | native | 12 | 24.54 | 6.61 | 3.72× | 6.18 | 4.46× | 4.43× |
| odd | native | 12 | 2.74 | 0.91 | 3.00× | 0.81 | 1.64× | 1.62× |
| dense | native | 12 | 6.04 | 6.04 | 1.00× | 6.08 | 1.00× | 0.98× |
| linear | purego | 1 | 34.76 | 11.92 | 2.91× | 11.56 | 26.37× | 1.00× |
| linearWide | purego | 1 | 186.54 | 6.64 | 28.08× | 5.16 | 95.89× | 1.02× |
| poly | purego | 1 | 27.70 | 2.50 | 11.09× | 2.16 | 15.46× | 15.50× |
| polyWide | purego | 1 | 202.85 | 5.53 | 36.71× | 4.36 | 58.80× | 59.99× |
| rbf | purego | 1 | 28.20 | 28.22 | 1.00× | 21.00 | 1.00× | 1.00× |
| rbfWide | purego | 1 | 210.38 | 210.57 | 1.00× | 73.05 | 1.00× | 1.00× |
| rbfLong | purego | 1 | 97.92 | 6.95 | 14.10× | 6.22 | 15.68× | 15.65× |
| odd | purego | 1 | 5.90 | 1.01 | 5.82× | 0.88 | 7.37× | 7.36× |
| dense | purego | 1 | 9.67 | 9.64 | 1.00× | 9.71 | 1.00× | 1.00× |
| linear | purego | 12 | 26.37 | 11.89 | 2.22× | 11.54 | 10.96× | 1.00× |
| linearWide | purego | 12 | 61.29 | 6.17 | 9.93× | 5.14 | 44.15× | 1.01× |
| poly | purego | 12 | 17.73 | 2.41 | 7.37× | 2.15 | 8.82× | 8.99× |
| polyWide | purego | 12 | 64.12 | 5.01 | 12.80× | 4.36 | 35.54× | 35.71× |
| rbf | purego | 12 | 17.77 | 17.64 | 1.01× | 20.98 | 1.00× | 1.00× |
| rbfWide | purego | 12 | 65.86 | 66.03 | 1.00× | 36.95 | 1.00× | 1.00× |
| rbfLong | purego | 12 | 31.71 | 6.76 | 4.69× | 6.30 | 13.13× | 12.98× |
| odd | purego | 12 | 5.19 | 1.01 | 5.15× | 0.88 | 4.33× | 4.32× |
| dense | purego | 12 | 9.83 | 9.81 | 1.00× | 9.81 | 1.00× | 1.00× |

## External comparison

The [driver](../../../svc_sparse_compare.py) measures three warm
samples for each operation on identical data. The table compares
preconverted CSR fits in milliseconds. Each ratio divides scikit-learn
time by GoAI time. The [one-worker](sv-1.csv) and
[twelve-worker](sv-12.csv) files also include dense fits, score and
label timings, solver steps, support counts and held-out accuracies.
Limits on workers do not imply equal utilization.

The driver independently evaluates the exported GoAI support expansion
with scikit-learn pairwise kernels and NumPy, checking scores at
absolute and relative tolerances of 1e-10. It checks all GoAI labels
against the sign of those decision scores. Separately fitted models
can differ because the solvers choose different optimization steps.

All 129 labels per fixture matched independently fitted scikit-learn
classifiers. The maximum absolute score gap between fits was 0.00936
when rounded up. Evaluating the same exported expansion independently
gave error below 2.27e-14. Scikit-learn led the three single-worker
CSR RBF fits. GoAI led all six remaining CSR fit comparisons at one
worker, including the fully populated control.

| Case | Workers | GoAI CSR | sklearn CSR | Ratio | Different labels |
|---|---:|---:|---:|---:|---:|
| dense | 1 | 6.06 | 28.70 | 4.74× | 0 |
| linear | 1 | 9.80 | 10.63 | 1.09× | 0 |
| linearWide | 1 | 4.25 | 32.93 | 7.75× | 0 |
| odd | 1 | 0.80 | 3.47 | 4.33× | 0 |
| poly | 1 | 1.94 | 11.11 | 5.72× | 0 |
| polyWide | 1 | 3.89 | 34.50 | 8.87× | 0 |
| rbf | 1 | 20.77 | 11.96 | 0.58× | 0 |
| rbfLong | 1 | 6.13 | 3.95 | 0.64× | 0 |
| rbfWide | 1 | 72.28 | 36.55 | 0.51× | 0 |
| dense | 12 | 6.08 | 28.69 | 4.72× | 0 |
| linear | 12 | 9.79 | 10.61 | 1.08× | 0 |
| linearWide | 12 | 4.23 | 32.99 | 7.80× | 0 |
| odd | 12 | 0.80 | 3.49 | 4.38× | 0 |
| poly | 12 | 1.94 | 11.13 | 5.74× | 0 |
| polyWide | 12 | 3.89 | 34.60 | 8.91× | 0 |
| rbf | 12 | 20.80 | 11.91 | 0.57× | 0 |
| rbfLong | 12 | 6.18 | 3.97 | 0.64× | 0 |
| rbfWide | 12 | 36.07 | 36.61 | 1.01× | 0 |

## Reproduction

Run at this revision from the repository root with the Python
dependencies listed above and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 609cac327
cp classic/svm_sparse_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/old" "$tmp/new"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./classic -o "$tmp/old$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  for p in 1 12; do
    GOAI_SPARSE_SVC="$tmp/old" GOMAXPROCS=$p "$tmp/old$tag.test" -test.run '^TestExportSparseSVC$'
    for kind in Sparse CSR; do
      GOAI_SPARSE_SVC="$tmp/new" GOMAXPROCS=$p "$tmp/new$tag.test" -test.run "^TestExport${kind}SVC$"
      diff -qr "$tmp/old" "$tmp/new"
    done
    for v in old new new old old new; do
      echo "$v"
      GOMAXPROCS=$p "$tmp/$v$tag.test" -test.run '^$' -test.bench '^Benchmark(Sparse|CSR)SVC$' -test.benchmem -test.benchtime 100ms
    done
  done
done
for p in 1 12; do
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/svc_sparse_compare.py "$tmp/new.test" --workers "$p" --rounds 3
done
rm "$tmp/base/classic/svm_sparse_workload_test.go"
git worktree remove "$tmp/base"
```
