# Sparse multinomial logistic regression

Apple M2 Pro, darwin/arm64, Go 1.27.5, NumPy 2.5.1, SciPy 1.18.0
and scikit-learn 1.9.0. All cases fit an unregularized model for up
to 100 Newton iterations and predict held-out probabilities.

## Feature locality and the Newton step

Let w be the widest interval of nonzero features within any row,
excluding the intercept. Features at least w columns apart can never
contribute to the same weighted outer product. For at least 32
features and w at most a third of the feature count, the sparse
solver stores that band and one intercept entry per feature in each
Gram block. It expands the lower Hessian in feature-major order,
including all free classes within each feature. The final intercept
rows are dense. Cholesky introduces no fill to the left of the first
stored column of any row. Damping retries rebuild every stored
entry from the unchanged Gram blocks.

Dense input can reuse the nonzero positions found during the first
scan for rows with up to 32 entries. FitCSR accepts canonical compressed
rows directly and PredictProbaCSR uses contiguous CPU float64 models.
Neither API requires a dense input copy. Fully populated CSR uses views
of its values with the dense implementation. Scattered interactions
still require a full Hessian. The [example](../../../../../classic/example_test.go)
shows the sparse API.

## Fixtures

The [generator](../../../../../classic/softmax_workload_test.go) uses
seed (308, 73) with cyclic class labels. Local cases activate up to
eight consecutive Gaussian features starting at a shared position for
each group of classes. Blocks aligns that position to an eight-column
boundary. A feature selected by class receives a shift of 0.25.
The remaining fixtures cover scattered nonzeros, occasional dense
rows and fully populated input.

| Case | Training rows | Features | Classes | Queries |
|---|---:|---:|---:|---:|
| binaryLocal | 8192 | 256 | 2 | 1024 |
| wideLocal | 12288 | 512 | 2 | 1024 |
| threeLocal | 6144 | 128 | 3 | 1024 |
| fiveLocal | 5120 | 96 | 5 | 1024 |
| blocks | 4096 | 128 | 4 | 512 |
| sparse2 | 8192 | 128 | 2 | 1024 |
| sparse3 | 4096 | 96 | 3 | 1024 |
| mixed | 2048 | 65 | 3 | 1024 |
| wide | 2048 | 64 | 3 | 2048 |

## Paired Go results

Fit times are milliseconds, probability times microseconds per
batch. Ratios divide the dense-input fit median at 0cd3fdf7f by
the updated dense-input median. CSR times exclude conversion.
Each median uses three interleaved samples with 100 ms targets.
Raw timings and allocations cover [native one](sm-1.txt),
[native twelve](sm-12.txt), [portable one](smpurego-1.txt)
and [portable twelve](smpurego-12.txt).

The nine exports matched the baseline byte for byte for both APIs
within each build and worker limit, including weights, intercepts and
held-out probabilities. At one worker the native wideLocal fit fell
from 24.40 to 6.52 ms and warm allocations fell from 5.70 to 2.49 MB.
The index pool can retain up to 72 bytes per row for 16384 rows per
buffer on arm64. Sparse scoring helped wideLocal but validation cost
more on fully populated input. On wide at one worker, CSR probability
time was 233 µs versus 103 µs with dense input.

| Case | Build | Workers | Prior fit | New fit | Ratio | CSR fit | New proba | CSR proba |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| binaryLocal | native | 1 | 9.21 | 4.43 | 2.08× | 4.20 | 94.4 | 42.4 |
| wideLocal | native | 1 | 24.40 | 6.52 | 3.75× | 5.63 | 172.5 | 42.7 |
| threeLocal | native | 1 | 10.08 | 6.86 | 1.47× | 6.72 | 68.9 | 52.2 |
| fiveLocal | native | 1 | 16.29 | 12.76 | 1.28× | 12.75 | 69.2 | 82.8 |
| blocks | native | 1 | 10.28 | 5.18 | 1.98× | 5.19 | 35.5 | 34.8 |
| sparse2 | native | 1 | 5.73 | 4.31 | 1.33× | 3.56 | 57.6 | 36.1 |
| sparse3 | native | 1 | 4.22 | 3.73 | 1.13× | 3.42 | 59.7 | 43.2 |
| mixed | native | 1 | 4.42 | 4.18 | 1.06× | 3.99 | 51.6 | 50.4 |
| wide | native | 1 | 5.12 | 5.00 | 1.02× | 5.08 | 102.5 | 233.2 |
| binaryLocal | native | 12 | 4.18 | 2.03 | 2.06× | 2.01 | 48.2 | 41.1 |
| wideLocal | native | 12 | 13.99 | 3.28 | 4.26× | 2.88 | 67.2 | 41.0 |
| threeLocal | native | 12 | 4.41 | 2.37 | 1.86× | 2.41 | 39.8 | 50.8 |
| fiveLocal | native | 12 | 7.98 | 3.86 | 2.06× | 3.87 | 40.8 | 81.6 |
| blocks | native | 12 | 6.98 | 2.01 | 3.48× | 2.06 | 27.2 | 33.8 |
| sparse2 | native | 12 | 2.82 | 2.67 | 1.05× | 2.59 | 36.6 | 34.3 |
| sparse3 | native | 12 | 2.52 | 2.43 | 1.04× | 2.48 | 38.4 | 41.2 |
| mixed | native | 12 | 2.09 | 2.08 | 1.01× | 2.02 | 35.3 | 49.0 |
| wide | native | 12 | 2.16 | 2.12 | 1.02× | 2.25 | 54.9 | 192.6 |
| binaryLocal | purego | 1 | 11.00 | 4.69 | 2.34× | 4.15 | 96.4 | 42.5 |
| wideLocal | purego | 1 | 41.12 | 7.24 | 5.68× | 5.56 | 173.4 | 42.4 |
| threeLocal | purego | 1 | 11.81 | 6.91 | 1.71× | 6.65 | 70.6 | 52.2 |
| fiveLocal | purego | 1 | 23.47 | 12.70 | 1.85× | 12.56 | 99.6 | 82.6 |
| blocks | purego | 1 | 16.96 | 5.20 | 3.26× | 5.10 | 56.4 | 34.6 |
| sparse2 | purego | 1 | 5.86 | 4.67 | 1.26× | 3.65 | 59.3 | 36.0 |
| sparse3 | purego | 1 | 4.83 | 4.38 | 1.10× | 3.97 | 60.3 | 42.5 |
| mixed | purego | 1 | 4.58 | 4.42 | 1.04× | 4.17 | 52.4 | 50.1 |
| wide | purego | 1 | 9.25 | 9.22 | 1.00× | 9.32 | 102.2 | 231.9 |
| binaryLocal | purego | 12 | 6.01 | 1.94 | 3.10× | 1.91 | 47.4 | 41.0 |
| wideLocal | purego | 12 | 31.19 | 3.14 | 9.94× | 2.70 | 67.3 | 40.9 |
| threeLocal | purego | 12 | 6.14 | 2.32 | 2.64× | 2.37 | 40.6 | 50.8 |
| fiveLocal | purego | 12 | 15.31 | 3.85 | 3.97× | 3.84 | 50.3 | 81.4 |
| blocks | purego | 12 | 13.42 | 2.00 | 6.72× | 2.02 | 36.4 | 33.9 |
| sparse2 | purego | 12 | 3.04 | 2.79 | 1.09× | 2.66 | 37.3 | 34.1 |
| sparse3 | purego | 12 | 3.17 | 3.05 | 1.04× | 3.06 | 38.6 | 40.5 |
| mixed | purego | 12 | 2.32 | 2.27 | 1.02× | 2.19 | 35.8 | 48.2 |
| wide | purego | 12 | 3.04 | 3.04 | 1.00× | 3.14 | 54.6 | 193.9 |

## External comparisons

The [driver](../../../softmax_compare.py) times validated CSR training
and prediction against scikit-learn with preconverted sparse inputs
on both sides. The table shows median milliseconds for fitting.
Ratios divide the faster external CSR solver by GoAI CSR time.
The [one-worker](sm-1.csv) and [twelve-worker](sm-12.csv) files
also include dense scikit-learn fits, scores, gradient checks and
NumPy prediction with exported weights. Worker limits may exceed
actual parallelism.

At one worker GoAI led both external CSR solvers on every fit.
Dense L-BFGS was faster on the fully populated wide control.
The largest absolute probability difference was 2.17e-06 against
independently fitted scikit-learn models and 2.22e-16 against
NumPy scoring the GoAI weights. The largest absolute mean loss
gradient entry was 2.08e-09.

| Case | Workers | GoAI | L-BFGS | Newton-Cholesky | Ratio |
|---|---:|---:|---:|---:|---:|
| binaryLocal | 1 | 4.16 | 6.61 | 9.39 | 1.59× |
| wideLocal | 1 | 5.58 | 20.29 | 24.01 | 3.64× |
| threeLocal | 1 | 6.68 | 15.06 | 24.09 | 2.25× |
| fiveLocal | 1 | 12.68 | 33.93 | 47.64 | 2.68× |
| blocks | 1 | 5.20 | 13.20 | 33.64 | 2.54× |
| sparse2 | 1 | 3.55 | 10.22 | 7.31 | 2.06× |
| sparse3 | 1 | 3.41 | 13.68 | 15.91 | 4.01× |
| mixed | 1 | 3.90 | 9.03 | 21.48 | 2.31× |
| wide | 1 | 5.08 | 10.27 | 168.95 | 2.02× |
| binaryLocal | 12 | 1.98 | 6.63 | 9.43 | 3.34× |
| wideLocal | 12 | 2.83 | 20.38 | 24.16 | 7.20× |
| threeLocal | 12 | 2.38 | 15.18 | 24.27 | 6.37× |
| fiveLocal | 12 | 3.87 | 34.11 | 47.61 | 8.81× |
| blocks | 12 | 2.04 | 13.30 | 33.71 | 6.53× |
| sparse2 | 12 | 2.58 | 10.29 | 7.34 | 2.85× |
| sparse3 | 12 | 2.46 | 13.80 | 16.03 | 5.60× |
| mixed | 12 | 1.99 | 9.08 | 21.14 | 4.57× |
| wide | 12 | 2.22 | 10.31 | 169.40 | 4.64× |

## Reproduction

Run at this revision from the repository root. The overlay restores
the baseline dense-input implementation while retaining the shared
fixtures. Only the new implementation runs the CSR methods.

```sh
set -e
tmp=$(mktemp -d)
mkdir "$tmp/old" "$tmp/new"
git show 0cd3fdf7f:classic/models.go > "$tmp/models.go"
git show 0cd3fdf7f:classic/softmax_sparse.go > "$tmp/sparse.go"
printf '{"Replace":{"%s/classic/models.go":"%s/models.go","%s/classic/softmax_sparse.go":"%s/sparse.go"}}' "$PWD" "$tmp" "$PWD" "$tmp" > "$tmp/overlay.json"
for tag in '' purego; do
  go test -tags="$tag" -overlay="$tmp/overlay.json" -c ./classic -o "$tmp/old$tag.test"
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  for p in 1 12; do
    GOAI_SOFTMAX_DIR="$tmp/old" GOMAXPROCS=$p "$tmp/old$tag.test" -test.run '^TestExportSoftmaxLocal$'
    for kind in Local CSR; do
      GOAI_SOFTMAX_DIR="$tmp/new" GOMAXPROCS=$p "$tmp/new$tag.test" -test.run "^TestExportSoftmax$kind$"
      diff -qr "$tmp/old" "$tmp/new"
    done
    for v in old new new old old new; do
      echo "$v"
      suite=Local
      if [ "$v" = new ]; then suite='(Local|CSR)'; fi
      GOMAXPROCS=$p "$tmp/$v$tag.test" -test.run '^$' -test.bench "^BenchmarkSoftmax$suite$" -test.benchmem -test.benchtime 100ms
    done
  done
done
for p in 1 12; do
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/softmax_compare.py "$tmp/new.test" --csr --workers "$p" --rounds 3
done
```
