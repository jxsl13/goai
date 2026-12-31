# Gaussian mixture fitting and evaluation

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0, SciPy 1.18.0
and NumPy 2.5.1. The synthetic fixtures draw float64 samples from
isotropic Gaussian clusters with varying separation. Evaluation uses
disjoint query rows. The covariance model is diagonal for diag, multi
and wide, and full for the other six fixtures.

## Protocol

Each Go timing is a median over three 100 ms benchmark samples.
Python timings use three measured calls after warm-up. GOMAXPROCS sets
Go concurrency. VECLIB_MAXIMUM_THREADS and threadpoolctl limit native
library concurrency. File loading and correctness checks are untimed.

Both fits use one seeded k-means initialization, up to eight EM steps,
tolerance 1e-3 and regularization 1e-6. Initialization, iteration counts
and final likelihoods can differ. The CSV files report each library's
own iteration count and held-out mean log likelihood. A fit at the cap
can emit a convergence warning. The fit numbers measure the whole call
and do not imply convergence to the same optimum.

For evaluation the driver loads the Go model parameters into scikit-learn
and derives its precision factors before timing. This fixes component
order, means, weights and covariance for score_samples, predict_proba
and predict. The driver checks normalization, monotone likelihood history,
score and probability agreement to absolute and relative tolerances of
1e-9, and exact predicted labels.

## Reproduction

```sh
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 5a98dc486
cp classic/mixture_workload_test.go "$tmp/base/classic/"
for tag in normal purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before.test")
  go test -tags "$tag" -c ./classic -o "$tmp/after.test"
  for phase in before after; do
    mkdir -p "$tmp/$phase"
    GOAI_MIXTURE_DIR="$tmp/$phase" "$tmp/$phase.test" -test.run '^TestExportMixture$'
  done
  diff -qr "$tmp/before" "$tmp/after"
  for w in 1 12; do
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkMixtureWorkload$' -test.benchmem -test.benchtime=100ms
    done
    if [ "$tag" = normal ]; then
      VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/mixture_compare.py "$tmp/after.test" --workers "$w"
    fi
  done
done
rm "$tmp/base/classic/mixture_workload_test.go"
git worktree remove "$tmp/base"
```

## Results

Median milliseconds at a 12-worker limit. The paired revision timings
and external comparisons were collected separately.

| Input and covariance | Operation | Before | After | GoAI external run | scikit-learn |
| --- | --- | ---: | ---: | ---: | ---: |
| 4096×64 full, 4 components | Fit | 26.889 | 17.268 | 19.300 | 38.138 |
| 2048×128 diagonal, 4 components | Fit | 2.731 | 1.551 | 1.541 | 5.984 |
| 2048×32 full, 8 separated components | Fit | 2.150 | 0.808 | 0.814 | 8.124 |
| 2048×32 full, 1 component | Fit | 0.934 | 0.229 | 0.239 | 2.447 |
| 1024×64 full, 4 components | Probabilities | 0.231 | 0.205 | 0.217 | 0.597 |
| 1024×32 full, 1 component | Labels | 0.071 | 0.0012 | 0.0014 | 0.116 |

The one-component label operation only validates widths and returns
zeros because there is exactly one possible label. Its speedup is
specific to that case. The separated fixture keeps the initial hard
assignments exactly, permitting the solver to reuse its first likelihood
and parameters. The other cases run the normal EM loop.

GoAI led scikit-learn on all 36 [12-worker comparisons](comparison-12.csv).
At [one worker](comparison-1.csv), scikit-learn led on all four operations
for the 4096×64 dense fixture. With matched parameters all labels agreed
and the largest absolute score or probability difference was below 1.14e-13.
The dense, full, multi and odd fits reached the eight-iteration limit.
On the multi fixture, for example, mean held-out log likelihood was
−92.3324 for GoAI and −92.3124 for scikit-learn.

The [one-worker](paired-1.txt) and [12-worker](paired-12.txt) native
medians improved across all 36 operations. The native baseline used
6a7e267f7 and the portable baseline used 5a98dc486. No classic source
changed between the two baselines.

The separate purego build improved all [one-worker](paired-pure-1.txt)
medians and 35 of 36 [12-worker](paired-pure-12.txt) medians. Fitting
the 2048×24 full-covariance case rose from 4.732 to 4.739 ms. All nine
exports matched the corresponding native and portable baseline builds
byte for byte, including parameters, likelihood histories, scores,
responsibilities and labels.
