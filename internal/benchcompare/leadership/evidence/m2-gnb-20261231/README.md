# Gaussian naive Bayes on Apple M2 Pro

Go 1.27.5 darwin/arm64, scikit-learn 1.9.0, NumPy 2.5.1. All inputs are
seeded Gaussian samples with class-dependent scales and a mean shift.
Training and query rows are disjoint. Both classifiers use the default
variance smoothing and sorted integer labels. Predictions include
allocation of the returned labels, log scores or probabilities.

The comparison uses GaussianNB.fit, predict, predict_joint_log_proba
and predict_proba. The NumPy control expands the Gaussian log scores
into a quadratic polynomial and caches its coefficients before timing.
This control uses matrix products for scoring. GoAI retains the original
centered differences and feature order, including for large offsets.
Input creation and accuracy checks are outside timing.

Each timing is the median of three samples. Go uses 100 ms benchmarks
and Python uses three calls after warm-up. GOMAXPROCS controls Go workers.
VECLIB_MAXIMUM_THREADS and threadpoolctl limit native thread counts.
The driver checks fitted statistics to absolute and relative tolerances
of 1e-12, log scores and probabilities to 1e-10, and labels exactly.

## Reproduction

```sh
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 08c7a4f8f
cp classic/nb_workload_test.go "$tmp/base/classic/"
for tag in normal purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before.test")
  go test -tags "$tag" -c ./classic -o "$tmp/after.test"
  for phase in before after; do
    mkdir -p "$tmp/$phase"
    GOAI_NB_DIR="$tmp/$phase" "$tmp/$phase.test" -test.run '^TestExportNBWorkload$'
  done
  diff -qr "$tmp/before" "$tmp/after"
  for w in 1 12; do
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkNBWorkload$' -test.benchmem -test.benchtime=100ms
    done
    if [ "$tag" = normal ]; then
      VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/gaussian_nb_compare.py "$tmp/after.test" --workers "$w"
    fi
  done
done
rm "$tmp/base/classic/nb_workload_test.go"
git worktree remove "$tmp/base"
```

## Results

Median milliseconds at a 12-worker limit. GoAI led scikit-learn on all
32 cases in both the [one-worker](comparison-1.csv) and [12-worker](comparison-12.csv)
runs. The cached NumPy control led on 32-class label prediction and joint
scores at 12 workers, and on several large single-worker batches. The
maximum absolute probability difference from scikit-learn was below
9.01e-13. All predicted labels matched.

| Rows × features | Classes | Operation | GoAI | scikit-learn | Cached NumPy |
| --- | ---: | --- | ---: | ---: | ---: |
| 2048×784 | 10 | Fit | 0.411 | 4.551 | |
| 1024×784 | 10 | Labels | 0.414 | 8.561 | 0.537 |
| 1024×784 | 10 | Probabilities | 0.420 | 8.055 | 0.591 |
| 4000×20 | 3 | Probabilities | 0.096 | 0.665 | 0.261 |
| 2048×16 | 32 | Joint scores | 0.176 | 1.886 | 0.074 |

A single four-feature label took 18.62 ns in GoAI, 54,292 ns in sklearn
and 3,208 ns with NumPy. API overhead dominates this comparison. It
does not represent batch throughput.

## Paired Go measurements

Compared with 08c7a4f8f, the [native 12-worker](paired-12.txt) median
for 2048×784 fitting fell from 2.222 ms to 0.443 ms, a 5.02× improvement.
Probability prediction on 4000×20 input used four allocations versus
8,032. The smallest fit was nearly unchanged. See also the
[native one-worker measurements](paired-1.txt).

The [portable one-worker](paired-pure-1.txt) and
[portable 12-worker](paired-pure-12.txt) runs use the purego tag on
the same host. Some narrow portable fits slowed by up to 3%. The 784-feature
fit improved 2× at 12 workers. All eight exports matched each respective
baseline build byte for byte. The final change to serial portable fitting
was measured separately and leaves the native and 12-worker paths unchanged.
