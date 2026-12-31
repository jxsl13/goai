# Gaussian mixture coefficient loads and covariance batching

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
NumPy 2.5.1 and SciPy 1.18.0. All cases use float64.

## Method

The [fixtures](../../../../../classic/mixture_workload_test.go) use
seeded isotropic Gaussian clusters. The queries are disjoint from the
fit rows. The diagonal mixtures also exercise the observation packing and mean updates.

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

The paired timings use five interleaved samples per build. Time and
allocation columns are native 12-worker medians. Ratios divide the
median for cdf83f0f0 by the new median at matching worker limits and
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

At 12 workers the 4096×64 full-covariance fit improved from 11.29
to 10.01 ms in paired native runs. The separate comparison measured
9.98 ms in GoAI and 36.60 ms in scikit-learn. The same fit at one
worker remained slower in GoAI. The eleven-sample repeat measured
33.36 ms against 32.25 ms. GoAI led the other 35 single-worker
comparisons and all 36 at 12 workers.

Both dense fits reached the eight-step limit, with held-out mean
log likelihoods of −92.6362 and −92.6507 respectively. The full,
multi and odd fixtures also reached the limit. The comparison
reported convergence warnings. Timings do not establish equal time
to convergence. With matched parameters all labels agreed and the
largest score or probability error was below 1.14e-13.

The previous and new Go exports matched byte for byte on all nine
fixtures at both worker counts in native and purego. The portable
dense fit improved 1.37× at one worker. On the 12-worker native
24-feature scoring case the initial median rose from 56 to 67 µs.
A longer repeat measured 55 to 53 µs. The five-feature fit was
about 1% slower in that repeat.

The packed covariance path reuses up to 64 rows of pooled scratch
per active worker, with feature width rounded up to four and capped
at 512 for this path. This can add allocation traffic. On the
33-feature native fit at 12 workers it rose from 256 to 276 kB.
Each output coefficient still accumulates observations in order.

## Paired Go benchmarks

| Fixture | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op | Old allocs | New allocs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| single/fit | 0.17734 | 0.15160 | 1.18× | 1.17× | 1.40× | 1.47× | 105449 | 105321 | 27 | 27 |
| single/score | 0.03072 | 0.02821 | 1.18× | 1.09× | 1.04× | 1.01× | 8522 | 8518 | 5 | 5 |
| single/proba | 0.03594 | 0.03228 | 1.19× | 1.11× | 1.03× | 1.00× | 36171 | 36107 | 6 | 6 |
| single/labels | 0.00125 | 0.00124 | 1.13× | 1.00× | 1.04× | 0.96× | 8192 | 8192 | 1 | 1 |
| diag/fit | 1.83764 | 1.75890 | 1.02× | 1.04× | 1.04× | 1.00× | 411941 | 412035 | 88 | 88 |
| diag/score | 0.05741 | 0.05565 | 1.03× | 1.03× | 1.01× | 1.00× | 16839 | 16870 | 5 | 5 |
| diag/proba | 0.06827 | 0.06590 | 1.07× | 1.04× | 1.03× | 1.02× | 116046 | 116139 | 8 | 8 |
| diag/labels | 0.04040 | 0.04012 | 1.05× | 1.01× | 1.02× | 1.02× | 16770 | 16803 | 5 | 5 |
| multi/fit | 4.34444 | 4.18470 | 1.03× | 1.04× | 1.03× | 1.06× | 312028 | 313118 | 132 | 133 |
| multi/score | 0.06217 | 0.06116 | 1.04× | 1.02× | 1.00× | 1.01× | 8828 | 8796 | 5 | 5 |
| multi/proba | 0.07208 | 0.07182 | 1.41× | 1.00× | 1.01× | 1.01× | 96378 | 96345 | 8 | 8 |
| multi/labels | 0.05401 | 0.05397 | 1.35× | 1.00× | 1.00× | 1.00× | 8802 | 8818 | 5 | 5 |
| wide/fit | 1.43744 | 1.42536 | 1.04× | 1.01× | 1.00× | 1.00× | 259801 | 261746 | 66 | 66 |
| wide/score | 0.06073 | 0.06014 | 1.03× | 1.01× | 1.00× | 1.00× | 8839 | 8855 | 5 | 5 |
| wide/proba | 0.06527 | 0.06393 | 1.04× | 1.02× | 1.02× | 1.01× | 62355 | 62499 | 6 | 6 |
| wide/labels | 0.05530 | 0.05437 | 1.03× | 1.02× | 1.01× | 1.01× | 8811 | 8783 | 5 | 5 |
| small/fit | 0.56795 | 0.58571 | 0.97× | 0.97× | 0.97× | 1.00× | 114896 | 114888 | 82 | 82 |
| small/score | 0.01394 | 0.01386 | 0.98× | 1.01× | 1.00× | 1.00× | 2489 | 2489 | 3 | 3 |
| small/proba | 0.01177 | 0.01203 | 0.97× | 0.98× | 0.96× | 1.00× | 13249 | 13249 | 4 | 4 |
| small/labels | 0.00507 | 0.00528 | 1.01× | 0.96× | 0.98× | 1.00× | 2489 | 2489 | 3 | 3 |
| full/fit | 2.25614 | 2.16507 | 1.16× | 1.04× | 1.29× | 1.18× | 268994 | 268620 | 121 | 121 |
| full/score | 0.05635 | 0.06695 | 1.20× | 0.84× | 1.00× | 1.00× | 8538 | 8549 | 5 | 5 |
| full/proba | 0.06103 | 0.05866 | 1.13× | 1.04× | 1.00× | 1.01× | 60965 | 60959 | 7 | 7 |
| full/labels | 0.04954 | 0.04722 | 1.13× | 1.05× | 1.00× | 1.00× | 8530 | 8543 | 5 | 5 |
| odd/fit | 2.81313 | 2.60616 | 1.17× | 1.08× | 1.33× | 1.18× | 256054 | 276127 | 131 | 136 |
| odd/score | 0.03655 | 0.03545 | 1.10× | 1.03× | 0.99× | 1.00× | 2610 | 2600 | 5 | 5 |
| odd/proba | 0.03795 | 0.03639 | 1.11× | 1.04× | 1.00× | 1.00× | 17886 | 17896 | 6 | 6 |
| odd/labels | 0.03317 | 0.02958 | 1.12× | 1.12× | 1.00× | 1.01× | 2605 | 2608 | 5 | 5 |
| dense/fit | 11.28515 | 10.01461 | 1.09× | 1.13× | 1.37× | 1.32× | 740576 | 734967 | 154 | 153 |
| dense/score | 0.13897 | 0.11902 | 1.17× | 1.17× | 0.98× | 1.00× | 8645 | 8630 | 5 | 5 |
| dense/proba | 0.14041 | 0.11827 | 1.19× | 1.19× | 1.00× | 1.01× | 61891 | 61853 | 7 | 7 |
| dense/labels | 0.12896 | 0.10946 | 1.18× | 1.18× | 0.99× | 0.98× | 8688 | 8631 | 5 | 5 |
| separated/fit | 0.67644 | 0.65485 | 1.09× | 1.03× | 1.05× | 1.02× | 435645 | 454202 | 82 | 85 |
| separated/score | 0.08975 | 0.08562 | 1.13× | 1.05× | 0.98× | 0.99× | 8684 | 8681 | 5 | 5 |
| separated/proba | 0.10144 | 0.09738 | 1.14× | 1.04× | 0.99× | 1.01× | 95090 | 95039 | 8 | 8 |
| separated/labels | 0.08610 | 0.08125 | 1.16× | 1.06× | 0.99× | 1.00× | 8634 | 8644 | 5 | 5 |

## External comparison at a worker limit of 1

| Fixture | GoAI ms | scikit-learn ms | Ratio | Max absolute error |
|---|---:|---:|---:|---:|
| dense/fit | 33.36729 | 32.44971 | 0.97× |  |
| dense/score | 0.41021 | 0.53683 | 1.31× | 2.84e-14 |
| dense/proba | 0.40470 | 0.55196 | 1.36× | 2.03e-14 |
| dense/labels | 0.38108 | 0.46821 | 1.23× | 0.00e+00 |
| diag/fit | 2.70923 | 4.62142 | 1.71× |  |
| diag/score | 0.11956 | 0.31142 | 2.60× | 1.42e-14 |
| diag/proba | 0.10911 | 0.33717 | 3.09× | 6.22e-15 |
| diag/labels | 0.06344 | 0.19437 | 3.06× | 0.00e+00 |
| full/fit | 4.14218 | 10.45342 | 2.52× |  |
| full/score | 0.11002 | 0.32688 | 2.97× | 1.42e-14 |
| full/proba | 0.10255 | 0.34525 | 3.37× | 6.33e-15 |
| full/labels | 0.07985 | 0.26033 | 3.26× | 0.00e+00 |
| multi/fit | 8.11759 | 11.48113 | 1.41× |  |
| multi/score | 0.14586 | 0.24133 | 1.65× | 5.68e-14 |
| multi/proba | 0.14039 | 0.26771 | 1.91× | 1.39e-14 |
| multi/labels | 0.11094 | 0.14713 | 1.33× | 0.00e+00 |
| odd/fit | 5.09709 | 9.58829 | 1.88× |  |
| odd/score | 0.05160 | 0.20408 | 3.95× | 1.42e-14 |
| odd/proba | 0.05022 | 0.20800 | 4.14× | 5.88e-15 |
| odd/labels | 0.04207 | 0.17146 | 4.08× | 0.00e+00 |
| separated/fit | 1.28894 | 6.64787 | 5.16× |  |
| separated/score | 0.25227 | 0.56183 | 2.23× | 4.97e-14 |
| separated/proba | 0.25407 | 0.58192 | 2.29× | 0.00e+00 |
| separated/labels | 0.22157 | 0.48575 | 2.19× | 0.00e+00 |
| single/fit | 0.16996 | 1.58533 | 9.33× |  |
| single/score | 0.03528 | 0.13158 | 3.73× | 1.42e-14 |
| single/proba | 0.04061 | 0.13492 | 3.32× | 0.00e+00 |
| single/labels | 0.00103 | 0.10596 | 102.87× | 0.00e+00 |
| small/fit | 0.66247 | 3.62283 | 5.47× |  |
| small/score | 0.01357 | 0.11713 | 8.63× | 1.78e-15 |
| small/proba | 0.01201 | 0.12187 | 10.15× | 1.22e-15 |
| small/labels | 0.00500 | 0.08854 | 17.69× | 0.00e+00 |
| wide/fit | 2.55326 | 3.72900 | 1.46× |  |
| wide/score | 0.13363 | 0.26075 | 1.95× | 1.14e-13 |
| wide/proba | 0.13148 | 0.27517 | 2.09× | 2.84e-14 |
| wide/labels | 0.11260 | 0.19517 | 1.73× | 0.00e+00 |

## External comparison at a worker limit of 12

| Fixture | GoAI ms | scikit-learn ms | Ratio | Max absolute error |
|---|---:|---:|---:|---:|
| dense/fit | 9.97537 | 36.60462 | 3.67× |  |
| dense/score | 0.10711 | 0.57654 | 5.38× | 2.84e-14 |
| dense/proba | 0.11006 | 0.58767 | 5.34× | 2.03e-14 |
| dense/labels | 0.10171 | 0.50183 | 4.93× | 0.00e+00 |
| diag/fit | 1.83617 | 6.62671 | 3.61× |  |
| diag/score | 0.05538 | 0.33342 | 6.02× | 1.42e-14 |
| diag/proba | 0.06792 | 0.35813 | 5.27× | 6.22e-15 |
| diag/labels | 0.03977 | 0.20817 | 5.23× | 0.00e+00 |
| full/fit | 2.11848 | 13.99317 | 6.61× |  |
| full/score | 0.05308 | 0.36033 | 6.79× | 1.42e-14 |
| full/proba | 0.05781 | 0.36733 | 6.35× | 6.33e-15 |
| full/labels | 0.04564 | 0.28263 | 6.19× | 0.00e+00 |
| multi/fit | 4.16584 | 18.77779 | 4.51× |  |
| multi/score | 0.06231 | 0.26358 | 4.23× | 5.68e-14 |
| multi/proba | 0.07150 | 0.28325 | 3.96× | 1.39e-14 |
| multi/labels | 0.05189 | 0.16054 | 3.09× | 0.00e+00 |
| odd/fit | 2.54023 | 12.20658 | 4.81× |  |
| odd/score | 0.03283 | 0.22721 | 6.92× | 1.42e-14 |
| odd/proba | 0.03420 | 0.23229 | 6.79× | 5.88e-15 |
| odd/labels | 0.02926 | 0.18887 | 6.45× | 0.00e+00 |
| separated/fit | 0.63851 | 7.94396 | 12.44× |  |
| separated/score | 0.08207 | 0.61738 | 7.52× | 4.97e-14 |
| separated/proba | 0.09458 | 0.63504 | 6.71× | 0.00e+00 |
| separated/labels | 0.07852 | 0.53417 | 6.80× | 0.00e+00 |
| single/fit | 0.15154 | 2.23483 | 14.75× |  |
| single/score | 0.02736 | 0.14171 | 5.18× | 1.42e-14 |
| single/proba | 0.03172 | 0.14675 | 4.63× | 0.00e+00 |
| single/labels | 0.00120 | 0.11529 | 96.00× | 0.00e+00 |
| small/fit | 0.55232 | 6.49375 | 11.76× |  |
| small/score | 0.01359 | 0.12550 | 9.23× | 1.78e-15 |
| small/proba | 0.01167 | 0.12879 | 11.04× | 1.22e-15 |
| small/labels | 0.00498 | 0.09421 | 18.94× | 0.00e+00 |
| wide/fit | 1.41777 | 4.99154 | 3.52× |  |
| wide/score | 0.05977 | 0.27496 | 4.60× | 1.14e-13 |
| wide/proba | 0.06422 | 0.28871 | 4.50× | 2.84e-14 |
| wide/labels | 0.05420 | 0.20408 | 3.77× | 0.00e+00 |

## Repeat measurements

The native 12-worker repeat uses five 300 ms samples per build in
reverse phase order. The [single-worker external repeat](repeat-1.csv)
uses eleven samples for each library.

| Fixture | Old ms | New ms | Ratio |
|---|---:|---:|---:|
| small/fit | 0.55147 | 0.55577 | 0.99× |
| small/score | 0.01360 | 0.01357 | 1.00× |
| full/fit | 2.24702 | 2.11742 | 1.06× |
| full/score | 0.05549 | 0.05279 | 1.05× |
| dense/fit | 11.21331 | 9.95554 | 1.13× |
| dense/score | 0.12133 | 0.10795 | 1.12× |

## Reproduction

Run at the repository root with scikit-learn, SciPy, NumPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" cdf83f0f0
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o $tmp/after$tag.test
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_MIXTURE_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportMixture$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkMixtureWorkload$' -test.benchmem -test.benchtime=100ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/mixture_compare.py $tmp/after.test --workers "$w" --rounds 5 >$tmp/comparison-$w.csv
done
VECLIB_MAXIMUM_THREADS=1 python3 internal/benchcompare/mixture_compare.py "$tmp/after.test" --workers 1 --rounds 11 >"$tmp/repeat-1.csv"
for phase in after before before after after before before after after before;do
 echo "$phase"
 GOMAXPROCS=12 $tmp/$phase.test -test.run '^$' -test.bench '^BenchmarkMixtureWorkload$/(small|full|dense)/(fit|score)$' -test.benchmem -test.benchtime=300ms
done >$tmp/recheck.txt
git worktree remove "$tmp/base"
```
