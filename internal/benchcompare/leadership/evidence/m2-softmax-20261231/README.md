# Multinomial logistic regression

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0, NumPy 2.5.1.
The fixtures use seeded Gaussian observations with a 0.75 shift in the
feature corresponding to the class. Targets cycle through the classes.
The prediction batches use disjoint observations. All inputs are float64.

## External comparisons

Median milliseconds at a 12-worker limit. GoAI uses the existing damped
Newton solver. Both scikit-learn solvers use C=np.inf, tol=1e-10 and
max_iter=100. GoAI retains its own convergence tests and uses at most
100 steps. The driver also evaluates the exported Go weights directly
with NumPy. Construction of the estimator is included in Python fits.
File loading and correctness checks are outside timing.

| Samples × features | Classes | Operation | GoAI | L-BFGS | Newton-Cholesky | NumPy |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 4000×20 | 3 | Fit | 1.771 | 4.034 | 5.630 | |
| 2048×12 | 8 | Fit | 2.280 | 4.258 | 13.524 | |
| 2048×64 | 3 | Fit | 3.282 | 3.042 | 6.663 | |
| 10000×32 | 5 | Fit | 8.631 | 11.431 | 19.365 | |
| 4096×32 | 5 | Probabilities | 0.136 | 0.311 | 0.328 | 0.245 |

GoAI led both scikit-learn solvers on six of seven fits and all seven
probability batches with 12 workers. With one worker L-BFGS led on four
fits. See [one worker](comparison-1.csv) and [12 workers](comparison-12.csv)
for all timings and errors. The largest absolute difference from
scikit-learn probabilities was below 1.81e-7. Direct NumPy evaluation
differed by at most 2.23e-16. The largest absolute mean loss gradient
at the fitted Go weights was below 5.31e-12.

Go uses three 100 ms benchmark samples. Python uses three calls after
warm-up. GOMAXPROCS controls Go workers. VECLIB_MAXIMUM_THREADS and
threadpoolctl limit native thread counts. Actual concurrency depends on
the solver and the matrix dimensions.

## Paired Go results

All 14 medians improved with both builds and both worker settings.
At 12 workers the 10000×32 fit fell from 42.67 to 9.42 ms. Predicting
4096 rows fell from 0.912 to 0.142 ms and from 4119 allocations to 4.
The small fit increased its allocation count from 19 to 27. Some
timings varied on the shared machine, especially for the smallest cases.

- [Native paired runs at one worker](paired-1.txt) and [12 workers](paired-12.txt)
- [Pure Go paired runs at one worker](paired-pure-1.txt) and [12 workers](paired-pure-12.txt)

Exported weights, intercepts and probabilities matched each corresponding
baseline build byte for byte. The native baseline used b4b674186 and the
portable baseline used 88e43bd96. No classic source changed between them.

## Reproduction

```sh
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" b4b674186
cp classic/softmax_workload_test.go "$tmp/base/classic/"
for tag in normal purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before.test")
  go test -tags "$tag" -c ./classic -o "$tmp/after.test"
  for phase in before after; do
    mkdir -p "$tmp/$phase"
    GOAI_SOFTMAX_DIR="$tmp/$phase" "$tmp/$phase.test" -test.run '^TestExportSoftmaxWorkload$'
  done
  diff -qr "$tmp/before" "$tmp/after"
  for w in 1 12; do
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkSoftmaxWorkload$' -test.benchmem -test.benchtime=100ms
    done
    if [ "$tag" = normal ]; then
      VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/softmax_compare.py "$tmp/after.test" --workers "$w"
    fi
  done
done
rm "$tmp/base/classic/softmax_workload_test.go"
git worktree remove "$tmp/base"
```
