# Full-covariance Gaussian mixture panels

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
NumPy 2.5.1 and SciPy 1.18.0. All cases use float64.

## Method

The [fixtures](../../../../../classic/mixture_workload_test.go) use
seeded isotropic Gaussian clusters. The queries are disjoint from the
fit rows. The three diagonal mixtures serve as controls.

| Case | Fit rows | Features | Components | Query rows | Covariance |
|---|---:|---:|---:|---:|---|
| single | 2048 | 32 | 1 | 1024 | Full |
| diag | 4096 | 20 | 4 | 2048 | Diagonal |
| multi | 2048 | 64 | 8 | 1024 | Diagonal |
| wide | 2048 | 128 | 4 | 1024 | Diagonal |
| small | 1027 | 5 | 3 | 259 | Full |
| full | 2048 | 24 | 4 | 1024 | Full |
| odd | 1027 | 33 | 5 | 257 | Full |
| dense | 4096 | 64 | 4 | 1024 | Full |
| separated | 2048 | 32 | 8 | 1024 | Full |

The paired timings use three interleaved samples per build. Time and
allocation columns are native 12-worker medians. Ratios divide the
median for 7c9c5e785 by the new median at matching worker limits and
build tags. Pure denotes purego. Go samples target 100 ms. Small
differences can reflect system load.

The [comparison driver](../../../mixture_compare.py) measures five
Go samples and five Python calls after warm-up, reporting medians.
GOMAXPROCS sets Go concurrency. VECLIB_MAXIMUM_THREADS and threadpoolctl
set native thread limits. Timings exclude fixture generation, export,
model conversion and correctness checks.

Fit includes initialization. Both libraries use one seeded run, a cap
of eight EM steps, tolerance 1e-3 and regularization 1e-6. Initialization
and convergence can differ. The CSVs include iteration counts and
held-out mean log likelihoods from each independent fit.
For evaluation the driver imports GoAI parameters into scikit-learn
and computes its precision factors before timing. It checks normalized
weights and probabilities, likelihood history, exact labels and score
and probability agreement at 1e-9 absolute and relative tolerances.

## Results and limitations

Across nine fixtures and four operations, GoAI led all 36 comparisons
at 12 workers and 35 at one worker. On the dense fixture at one
worker, scoring took 0.507 ms against 0.580 ms in scikit-learn.
Fitting still took 43.93 ms against 34.99 ms. At 12 workers the same
fit took 11.77 ms against 38.08 ms. The two fits reached the cap with
mean query log likelihoods of −92.6362 and −92.6507 respectively.
The full, multi and odd fixtures also reached eight steps. The driver
reported convergence warnings, so these timings do not establish
time to convergence or equivalence of the two fitted models.

All nine exports matched the previous GoAI build byte for byte at
each worker count in both native and purego runs. They include
parameters, histories, scores, probabilities and labels. With the
same parameters, all labels matched scikit-learn and the largest
absolute score or probability error was below 1.14e-13.

The ARM64 covariance kernel reuses pooled space for 32 centered
observations and their weighted copies. At 64 features this buffer
takes 32 KiB per active worker. The allocation counts below reflect
pool reuse. Sparse initial assignments can take the previous packed
path. The one-component label case still returns the only possible
label after validation. The new dense kernels do not apply to
diagonal mixtures. The longer five-feature portable check found
a 4% increase in probability prediction time.

## Paired Go benchmarks

| Fixture | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op | Old allocs | New allocs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| single/fit | 0.24197 | 0.17928 | 1.44× | 1.35× | 1.15× | 1.07× | 103065 | 105817 | 27 | 27 |
| single/score | 0.03997 | 0.03115 | 1.47× | 1.28× | 1.78× | 1.50× | 8527 | 8527 | 5 | 5 |
| single/proba | 0.04564 | 0.03714 | 1.42× | 1.23× | 1.95× | 1.45× | 36212 | 36123 | 6 | 6 |
| single/labels | 0.00148 | 0.00136 | 0.99× | 1.09× | 1.06× | 1.02× | 8192 | 8192 | 1 | 1 |
| diag/fit | 2.26977 | 2.31452 | 1.06× | 0.98× | 0.98× | 1.00× | 412853 | 411404 | 88 | 85 |
| diag/score | 0.05848 | 0.05881 | 1.01× | 0.99× | 1.03× | 0.99× | 16850 | 16860 | 5 | 5 |
| diag/proba | 0.07174 | 0.07059 | 1.06× | 1.02× | 1.03× | 1.01× | 116195 | 116113 | 8 | 8 |
| diag/labels | 0.04231 | 0.04199 | 1.08× | 1.01× | 1.04× | 0.99× | 16790 | 16786 | 5 | 5 |
| multi/fit | 4.96063 | 5.01199 | 1.03× | 0.99× | 1.05× | 0.99× | 311870 | 312678 | 132 | 133 |
| multi/score | 0.06288 | 0.06549 | 1.01× | 0.96× | 1.03× | 1.00× | 8876 | 8898 | 5 | 5 |
| multi/proba | 0.07614 | 0.07543 | 1.03× | 1.01× | 1.05× | 1.00× | 96435 | 96523 | 8 | 8 |
| multi/labels | 0.05567 | 0.05534 | 1.00× | 1.01× | 1.04× | 1.00× | 8864 | 8816 | 5 | 5 |
| wide/fit | 1.64464 | 1.59691 | 1.05× | 1.03× | 1.04× | 1.00× | 246555 | 248212 | 59 | 59 |
| wide/score | 0.06185 | 0.06145 | 1.02× | 1.01× | 1.00× | 1.00× | 8819 | 8837 | 5 | 5 |
| wide/proba | 0.08496 | 0.06646 | 1.03× | 1.28× | 0.99× | 1.00× | 62684 | 62391 | 6 | 6 |
| wide/labels | 0.05837 | 0.05681 | 1.01× | 1.03× | 1.02× | 0.99× | 8817 | 8833 | 5 | 5 |
| small/fit | 0.62177 | 0.60803 | 1.05× | 1.02× | 1.00× | 1.01× | 178188 | 178246 | 136 | 136 |
| small/score | 0.01502 | 0.01417 | 1.06× | 1.06× | 0.77× | 1.03× | 2489 | 2489 | 3 | 3 |
| small/proba | 0.01303 | 0.01226 | 1.08× | 1.06× | 0.86× | 1.03× | 13248 | 13248 | 4 | 4 |
| small/labels | 0.00593 | 0.00524 | 1.17× | 1.13× | 1.16× | 1.11× | 2489 | 2489 | 3 | 3 |
| full/fit | 3.03307 | 2.48476 | 1.28× | 1.22× | 1.26× | 1.13× | 260538 | 267734 | 120 | 119 |
| full/score | 0.06553 | 0.05754 | 1.27× | 1.14× | 1.77× | 1.24× | 8547 | 8559 | 5 | 5 |
| full/proba | 0.07562 | 0.06285 | 1.28× | 1.20× | 1.76× | 1.28× | 61023 | 60948 | 7 | 7 |
| full/labels | 0.06375 | 0.05058 | 1.37× | 1.26× | 1.85× | 1.32× | 8544 | 8543 | 5 | 5 |
| odd/fit | 3.47420 | 3.00901 | 1.10× | 1.15× | 1.02× | 1.13× | 255775 | 255663 | 131 | 131 |
| odd/score | 0.04805 | 0.03766 | 1.35× | 1.28× | 1.53× | 1.38× | 2603 | 2600 | 5 | 5 |
| odd/proba | 0.04768 | 0.03924 | 1.38× | 1.22× | 1.72× | 1.37× | 17874 | 17909 | 6 | 6 |
| odd/labels | 0.04312 | 0.03427 | 1.46× | 1.26× | 1.92× | 1.45× | 2599 | 2608 | 5 | 5 |
| dense/fit | 19.46369 | 12.22955 | 1.54× | 1.59× | 1.46× | 1.16× | 696248 | 699888 | 122 | 122 |
| dense/score | 0.21824 | 0.14120 | 1.85× | 1.55× | 2.49× | 1.82× | 8660 | 8688 | 5 | 5 |
| dense/proba | 0.22792 | 0.14216 | 1.90× | 1.60× | 2.63× | 1.88× | 61970 | 62099 | 7 | 7 |
| dense/labels | 0.21055 | 0.13059 | 1.93× | 1.61× | 2.57× | 1.95× | 8499 | 8679 | 5 | 5 |
| separated/fit | 0.73661 | 0.70479 | 1.21× | 1.05× | 1.59× | 1.25× | 435637 | 436682 | 82 | 83 |
| separated/score | 0.12121 | 0.09306 | 1.46× | 1.30× | 2.07× | 1.74× | 8702 | 8704 | 5 | 5 |
| separated/proba | 0.14353 | 0.10745 | 1.49× | 1.34× | 2.06× | 1.74× | 95187 | 95134 | 8 | 8 |
| separated/labels | 0.13825 | 0.08800 | 1.56× | 1.57× | 2.12× | 1.85× | 8645 | 8686 | 5 | 5 |

## External comparison at a worker limit of 1

| Fixture | GoAI ms | scikit-learn ms | Ratio | Max absolute error |
|---|---:|---:|---:|---:|
| dense/fit | 43.92775 | 34.99279 | 0.80× |  |
| dense/score | 0.50713 | 0.57992 | 1.14× | 2.84e-14 |
| dense/proba | 0.50279 | 0.59075 | 1.17× | 2.03e-14 |
| dense/labels | 0.48056 | 0.50496 | 1.05× | 0.00e+00 |
| diag/fit | 3.06233 | 4.92737 | 1.61× |  |
| diag/score | 0.12154 | 0.33417 | 2.75× | 1.42e-14 |
| diag/proba | 0.11124 | 0.36021 | 3.24× | 6.22e-15 |
| diag/labels | 0.06653 | 0.20988 | 3.15× | 0.00e+00 |
| full/fit | 5.63431 | 11.47604 | 2.04× |  |
| full/score | 0.12831 | 0.33379 | 2.60× | 1.42e-14 |
| full/proba | 0.11878 | 0.34725 | 2.92× | 6.33e-15 |
| full/labels | 0.09642 | 0.26058 | 2.70× | 0.00e+00 |
| multi/fit | 8.85850 | 12.28754 | 1.39× |  |
| multi/score | 0.14922 | 0.24446 | 1.64× | 5.68e-14 |
| multi/proba | 0.14325 | 0.30050 | 2.10× | 1.39e-14 |
| multi/labels | 0.11309 | 0.15833 | 1.40× | 0.00e+00 |
| odd/fit | 7.07663 | 10.95896 | 1.55× |  |
| odd/score | 0.06001 | 0.21563 | 3.59× | 1.42e-14 |
| odd/proba | 0.05872 | 0.21896 | 3.73× | 5.88e-15 |
| odd/labels | 0.05033 | 0.17921 | 3.56× | 0.00e+00 |
| separated/fit | 1.56995 | 7.28442 | 4.64× |  |
| separated/score | 0.30404 | 0.56771 | 1.87× | 4.97e-14 |
| separated/proba | 0.30765 | 0.58829 | 1.91× | 0.00e+00 |
| separated/labels | 0.27268 | 0.49017 | 1.80× | 0.00e+00 |
| single/fit | 0.20215 | 1.61587 | 7.99× |  |
| single/score | 0.04207 | 0.13225 | 3.14× | 1.42e-14 |
| single/proba | 0.04727 | 0.13800 | 2.92× | 0.00e+00 |
| single/labels | 0.00113 | 0.10571 | 93.13× | 0.00e+00 |
| small/fit | 0.71740 | 3.63608 | 5.07× |  |
| small/score | 0.01597 | 0.11846 | 7.42× | 1.78e-15 |
| small/proba | 0.01286 | 0.12192 | 9.48× | 1.22e-15 |
| small/labels | 0.00533 | 0.08942 | 16.77× | 0.00e+00 |
| wide/fit | 2.94374 | 3.83288 | 1.30× |  |
| wide/score | 0.14743 | 0.26787 | 1.82× | 1.14e-13 |
| wide/proba | 0.14311 | 0.28037 | 1.96× | 2.84e-14 |
| wide/labels | 0.12301 | 0.19571 | 1.59× | 0.00e+00 |

## External comparison at a worker limit of 12

| Fixture | GoAI ms | scikit-learn ms | Ratio | Max absolute error |
|---|---:|---:|---:|---:|
| dense/fit | 11.76552 | 38.07863 | 3.24× |  |
| dense/score | 0.13384 | 0.57962 | 4.33× | 2.84e-14 |
| dense/proba | 0.13448 | 0.59900 | 4.45× | 2.03e-14 |
| dense/labels | 0.12622 | 0.49862 | 3.95× | 0.00e+00 |
| diag/fit | 2.15514 | 7.31567 | 3.39× |  |
| diag/score | 0.05721 | 0.34554 | 6.04× | 1.42e-14 |
| diag/proba | 0.08977 | 0.36483 | 4.06× | 6.22e-15 |
| diag/labels | 0.04092 | 0.21038 | 5.14× | 0.00e+00 |
| full/fit | 2.41554 | 14.34700 | 5.94× |  |
| full/score | 0.05686 | 0.35846 | 6.30× | 1.42e-14 |
| full/proba | 0.06094 | 0.37679 | 6.18× | 6.33e-15 |
| full/labels | 0.05022 | 0.28579 | 5.69× | 0.00e+00 |
| multi/fit | 4.81567 | 19.74367 | 4.10× |  |
| multi/score | 0.06403 | 0.26400 | 4.12× | 5.68e-14 |
| multi/proba | 0.07315 | 0.28579 | 3.91× | 1.39e-14 |
| multi/labels | 0.05414 | 0.16483 | 3.04× | 0.00e+00 |
| odd/fit | 2.89470 | 12.08075 | 4.17× |  |
| odd/score | 0.03726 | 0.22412 | 6.01× | 1.42e-14 |
| odd/proba | 0.03837 | 0.23246 | 6.06× | 5.88e-15 |
| odd/labels | 0.03313 | 0.18875 | 5.70× | 0.00e+00 |
| separated/fit | 0.67924 | 7.93075 | 11.68× |  |
| separated/score | 0.08704 | 0.61458 | 7.06× | 4.97e-14 |
| separated/proba | 0.09897 | 0.65038 | 6.57× | 0.00e+00 |
| separated/labels | 0.08292 | 0.53858 | 6.50× | 0.00e+00 |
| single/fit | 0.17440 | 2.38563 | 13.68× |  |
| single/score | 0.03127 | 0.14104 | 4.51× | 1.42e-14 |
| single/proba | 0.03617 | 0.14408 | 3.98× | 0.00e+00 |
| single/labels | 0.00131 | 0.11408 | 87.22× | 0.00e+00 |
| small/fit | 0.60106 | 6.11763 | 10.18× |  |
| small/score | 0.01375 | 0.12733 | 9.26× | 1.78e-15 |
| small/proba | 0.01167 | 0.13171 | 11.29× | 1.22e-15 |
| small/labels | 0.00507 | 0.09654 | 19.04× | 0.00e+00 |
| wide/fit | 1.51970 | 4.84792 | 3.19× |  |
| wide/score | 0.06102 | 0.28000 | 4.59× | 1.14e-13 |
| wide/proba | 0.06450 | 0.29421 | 4.56× | 2.84e-14 |
| wide/labels | 0.05500 | 0.21046 | 3.83× | 0.00e+00 |

## Longer five-feature checks

The short purego run included a 51 µs score sample. These medians
use five additional 300 ms samples per build at one worker.

| Fixture | Old µs | New µs | Ratio |
|---|---:|---:|---:|
| small/score | 21.265 | 18.462 | 1.15× |
| small/proba | 18.274 | 19.019 | 0.96× |
| small/labels | 10.146 | 9.281 | 1.09× |

## Reproduction

Run from the repository root with scikit-learn, SciPy, NumPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 7c9c5e785
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o $tmp/after$tag.test
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_MIXTURE_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportMixture$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkMixtureWorkload$' -test.benchmem -test.benchtime=100ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/mixture_compare.py $tmp/after.test --workers "$w" --rounds 5 >$tmp/comparison-$w.csv
done
for phase in before after after before before after after before before after;do
 echo "$phase"
 GOMAXPROCS=1 $tmp/${phase}purego.test -test.run '^$' -test.bench '^BenchmarkMixtureWorkload$/small/(score|proba|labels)$' -test.benchtime=300ms -test.benchmem
done >$tmp/recheck.txt
git worktree remove "$tmp/base"
```
