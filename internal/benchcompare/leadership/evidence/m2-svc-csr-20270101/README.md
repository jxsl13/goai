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
and labels. At one worker the native polyWide fit fell from 74.04
to 4.71 ms. LinearWide decision scores improved 17.22×. The
existing linear label shortcut was already faster than evaluating
all support contributions and changed little. The 256-feature RBF
dense control fit took about 2% longer at one worker.

| Case | Build | Workers | Prior fit | New fit | Fit ratio | CSR fit | Score ratio | Label ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| linear | native | 1 | 18.32 | 9.89 | 1.85× | 9.55 | 4.86× | 0.99× |
| linearWide | native | 1 | 68.96 | 5.34 | 12.92× | 4.13 | 17.22× | 0.99× |
| poly | native | 1 | 10.92 | 2.16 | 5.06× | 1.90 | 3.19× | 3.22× |
| polyWide | native | 1 | 74.04 | 4.71 | 15.73× | 3.80 | 10.65× | 10.69× |
| rbf | native | 1 | 10.61 | 10.83 | 0.98× | 20.34 | 1.00× | 1.00× |
| rbfWide | native | 1 | 76.09 | 76.99 | 0.99× | 71.24 | 1.00× | 1.00× |
| rbfLong | native | 1 | 35.16 | 6.34 | 5.55× | 5.98 | 4.60× | 4.65× |
| odd | native | 1 | 2.66 | 0.88 | 3.01× | 0.78 | 1.91× | 1.93× |
| dense | native | 1 | 5.82 | 5.84 | 1.00× | 6.09 | 1.00× | 0.98× |
| linear | native | 12 | 18.08 | 9.87 | 1.83× | 9.53 | 2.93× | 0.98× |
| linearWide | native | 12 | 40.52 | 5.19 | 7.81× | 4.14 | 9.35× | 0.98× |
| poly | native | 12 | 10.62 | 2.11 | 5.03× | 1.92 | 2.53× | 2.54× |
| polyWide | native | 12 | 41.69 | 4.42 | 9.43× | 3.88 | 7.91× | 7.93× |
| rbf | native | 12 | 10.15 | 10.13 | 1.00× | 20.32 | 1.00× | 1.00× |
| rbfWide | native | 12 | 42.87 | 42.62 | 1.01× | 36.23 | 1.00× | 1.00× |
| rbfLong | native | 12 | 24.52 | 6.31 | 3.88× | 5.99 | 4.50× | 4.47× |
| odd | native | 12 | 2.70 | 0.89 | 3.04× | 0.80 | 1.63× | 1.61× |
| dense | native | 12 | 5.89 | 5.88 | 1.00× | 5.96 | 1.00× | 0.99× |
| linear | purego | 1 | 34.79 | 11.93 | 2.92× | 11.54 | 26.43× | 1.00× |
| linearWide | purego | 1 | 181.40 | 6.68 | 27.15× | 5.15 | 96.02× | 1.00× |
| poly | purego | 1 | 27.21 | 2.50 | 10.90× | 2.16 | 15.46× | 15.45× |
| polyWide | purego | 1 | 197.51 | 5.57 | 35.49× | 4.36 | 59.00× | 59.46× |
| rbf | purego | 1 | 28.18 | 28.15 | 1.00× | 20.60 | 1.00× | 1.00× |
| rbfWide | purego | 1 | 209.86 | 210.77 | 1.00× | 72.06 | 1.00× | 1.00× |
| rbfLong | purego | 1 | 97.81 | 6.66 | 14.69× | 6.07 | 16.05× | 16.08× |
| odd | purego | 1 | 5.92 | 1.01 | 5.84× | 0.88 | 7.36× | 7.35× |
| dense | purego | 1 | 9.66 | 9.67 | 1.00× | 9.69 | 1.01× | 1.00× |
| linear | purego | 12 | 26.09 | 11.88 | 2.20× | 11.55 | 11.00× | 0.99× |
| linearWide | purego | 12 | 59.77 | 6.14 | 9.73× | 5.11 | 44.42× | 1.01× |
| poly | purego | 12 | 17.51 | 2.39 | 7.34× | 2.15 | 8.86× | 9.06× |
| polyWide | purego | 12 | 62.69 | 5.05 | 12.41× | 4.34 | 36.64× | 36.49× |
| rbf | purego | 12 | 17.69 | 17.66 | 1.00× | 21.14 | 1.00× | 1.00× |
| rbfWide | purego | 12 | 64.43 | 64.20 | 1.00× | 37.38 | 1.00× | 1.00× |
| rbfLong | purego | 12 | 30.62 | 6.53 | 4.69× | 6.26 | 13.35× | 13.18× |
| odd | purego | 12 | 5.17 | 0.99 | 5.22× | 0.88 | 4.31× | 4.26× |
| dense | purego | 12 | 9.85 | 9.79 | 1.01× | 9.80 | 1.00× | 1.00× |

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
| dense | 1 | 6.05 | 28.68 | 4.74× | 0 |
| linear | 1 | 9.79 | 10.57 | 1.08× | 0 |
| linearWide | 1 | 4.24 | 32.02 | 7.56× | 0 |
| odd | 1 | 0.79 | 3.50 | 4.41× | 0 |
| poly | 1 | 1.94 | 11.04 | 5.68× | 0 |
| polyWide | 1 | 3.88 | 33.67 | 8.67× | 0 |
| rbf | 1 | 20.89 | 11.91 | 0.57× | 0 |
| rbfLong | 1 | 6.14 | 3.95 | 0.64× | 0 |
| rbfWide | 1 | 73.22 | 35.48 | 0.48× | 0 |
| dense | 12 | 6.08 | 28.61 | 4.71× | 0 |
| linear | 12 | 9.78 | 10.54 | 1.08× | 0 |
| linearWide | 12 | 4.22 | 32.75 | 7.76× | 0 |
| odd | 12 | 0.80 | 3.49 | 4.36× | 0 |
| poly | 12 | 1.93 | 10.98 | 5.70× | 0 |
| polyWide | 12 | 3.88 | 34.65 | 8.94× | 0 |
| rbf | 12 | 20.80 | 11.86 | 0.57× | 0 |
| rbfLong | 12 | 6.13 | 3.95 | 0.64× | 0 |
| rbfWide | 12 | 35.99 | 36.41 | 1.01× | 0 |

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
