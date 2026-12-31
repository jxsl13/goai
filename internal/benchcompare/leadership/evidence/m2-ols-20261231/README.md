# Ordinary least squares on Apple M2 Pro

Go 1.27.5 darwin/arm64, scikit-learn 1.9.0, NumPy 2.5.1 and SciPy 1.18.0.
The deterministic float64 fixtures use Gaussian features and a linear
target with additive noise. Two cases have about five active features
per row. Predictions use disjoint queries. File I/O and data generation
are excluded from timing.

GoAI retains the normal-equations Cholesky solve. As before, this
squares the condition number of the design matrix. These measurements
on well-conditioned inputs do not establish numerical equivalence to
SVD on ill-conditioned or rank-deficient problems.

## External protocol

Each CSV gives median nanoseconds over five 100 ms Go benchmark samples
and five Python calls after warm-up. GOMAXPROCS controls Go workers.
VECLIB_MAXIMUM_THREADS and threadpoolctl limit native thread counts.
The Python driver checks every fitted coefficient, intercept and held-out
prediction with absolute and relative tolerances of 1e-8.

- scikit-learn uses LinearRegression on dense inputs.
- The NumPy control forms the normal equations from the original features
  and their sums, solves with numpy.linalg.solve and predicts with a matrix
  product plus intercept.
- The two sparse fixtures also measure scikit-learn with preconverted CSR
  inputs at tolerance 1e-12. GoAI receives dense rows in every case and
  includes sparsity detection in fit timing.

## Reproduction

```sh
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" ddd343197
cp classic/ols_workload_test.go "$tmp/base/classic/"
for tag in normal purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before.test")
  go test -tags "$tag" -c ./classic -o "$tmp/after.test"
  for phase in before after; do
    mkdir -p "$tmp/$phase"
    GOAI_OLS_DIR="$tmp/$phase" "$tmp/$phase.test" -test.run '^TestExportOLS$'
  done
  diff -qr "$tmp/before" "$tmp/after"
  for w in 1 12; do
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkOLSWorkload$' -test.benchmem -test.benchtime=100ms
    done
    if [ "$tag" = normal ]; then
      VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/ols_compare.py "$tmp/after.test" --workers "$w"
    fi
  done
done
rm "$tmp/base/classic/ols_workload_test.go"
git worktree remove "$tmp/base"
```

## Results

Median milliseconds at a 12-worker limit. The paired revision timings
and external comparisons were collected separately.

| Fit input | Before | After | GoAI external run | sklearn dense | NumPy | sklearn CSR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096×64 | 0.768 | 0.271 | 0.269 | 5.488 | 0.163 | |
| 20000×100 | 7.540 | 1.768 | 1.784 | 34.435 | 1.704 | |
| 1024×256 | 2.012 | 1.452 | 1.486 | 13.166 | 0.619 | |
| 8192×128 sparse | 3.119 | 0.663 | 0.662 | 31.845 | 0.804 | 3.623 |
| 4096×256 sparse | 5.011 | 1.296 | 1.307 | 37.279 | 1.496 | 3.381 |

GoAI led dense scikit-learn on all eight fits and held-out predictions
at both worker counts. NumPy still led on several larger dense fits and
predictions. For one prediction with three features, the Go API took
10.78 ns versus 29,583 ns for sklearn and 1,125 ns for NumPy. API
overhead dominates that case. The maximum absolute output difference
across the external comparisons was below 7.19e-13.

At 12 workers, the native build improved 15 of 16 medians relative to
the baseline. The single-row prediction rose about 3%. The 20000×100
fit allocated about 94 KB per call versus more than 44 MB before.
The single-worker native 1024×256 fit rose about 2%. The portable
12-worker 1024×256 fit retained the matrix backend and rose about 5%.
All exported coefficients, intercepts and predictions matched their
respective baseline builds byte for byte.

- [Native paired runs at one worker](paired-1.txt) and [12 workers](paired-12.txt)
- [Pure Go paired runs at one worker](paired-pure-1.txt) and [12 workers](paired-pure-12.txt)
- [External comparisons at one worker](comparison-1.csv) and [12 workers](comparison-12.csv)

The native baseline used ddd343197 and the pure Go baseline used
7a6a0077c. The intervening merge changed no classic or CPU backend code.
Each paired run used three alternating 100 ms samples per build.
