# Multinomial logistic regression with batched Newton updates

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0 and NumPy
2.5.1. All cases use float64. The baseline is GoAI at 04990ebb0.

## Method

The [Go fixtures](../../../../../classic/softmax_workload_test.go)
use a fixed seed, cycling labels and Gaussian features. Each row has
a 0.75 shift in the feature corresponding to its class. The query set
is disjoint from the fit set.

| Case | Fit rows | Features | Classes | Query rows |
|---|---:|---:|---:|---:|
| tiny | 64 | 3 | 2 | 1 |
| binary | 4096 | 24 | 2 | 2048 |
| three | 4000 | 20 | 3 | 1024 |
| odd | 1027 | 17 | 4 | 513 |
| many | 2048 | 12 | 8 | 1024 |
| wide | 2048 | 64 | 3 | 2048 |
| large | 10000 | 32 | 5 | 4096 |

The paired timings use five interleaved samples per build with a
120 ms target. The time and allocation columns are native 12-worker
medians. Ratios divide old by new median at matching worker limits
and build tags. Pure denotes purego. Probability prediction serves
as a control. Small differences can reflect system load.

The [external driver](../../../softmax_compare.py) measures five
100 ms Go samples and five Python calls after warm-up, reporting
medians. GOMAXPROCS sets Go concurrency. VECLIB_MAXIMUM_THREADS
and threadpoolctl set native thread limits. Timings exclude fixture
generation, export and correctness checks. Python fit timings include
estimator construction.

GoAI retains its damped Newton solver with a reference class.
Both scikit-learn solvers use C=np.inf and tol=1e-10. All solvers
have a 100-step cap and use their respective stopping rules.
The driver checks the maximum absolute mean loss gradient of the
fitted GoAI model, probability normalization and agreement with
the two scikit-learn fits. It also recomputes probabilities from the
exported GoAI coefficients in NumPy. Maximum errors and gradients
are in the [one-worker](comparison-1.csv) and
[12-worker](comparison-12.csv) files.

## Results and limitations

All seven fit medians improved at both worker limits with both builds.
The native 10000×32 fit improved 1.83× at one worker and 1.84× at 12.
The portable improvement was 2.29× and 2.02× respectively. The
prediction code was unchanged. For example, the native 12-worker
three-class prediction control rose from 36.31 to 37.85 µs.

At 12 workers, GoAI led both scikit-learn solvers on every fit.
On 10000×32 the external run measured 4.61 ms for GoAI, 11.00 ms
for L-BFGS and 18.30 ms for Newton-Cholesky. With one worker L-BFGS
led on 2048×64 and 10000×32. GoAI led Newton-Cholesky on all seven
single-worker fits.

The old and new builds produced byte-identical exported weights,
intercepts and probabilities across all seven cases for each build
mode and worker count. Maximum absolute probability differences were
below 1.81e-7 against scikit-learn and 2.23e-16 against direct NumPy
evaluation. The largest absolute mean loss gradient was below 5.31e-12.

## Paired Go benchmarks

| Fixture | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op | Old allocs | New allocs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tiny/fit | 0.019816 | 0.018247 | 1.11× | 1.09× | 1.14× | 1.17× | 5984 | 5824 | 27 | 26 |
| tiny/proba | 0.000128 | 0.000130 | 0.98× | 0.98× | 0.98× | 0.99× | 184 | 184 | 3 | 3 |
| binary/fit | 1.371491 | 0.945994 | 1.63× | 1.45× | 1.77× | 1.55× | 1029527 | 1029263 | 38 | 36 |
| binary/proba | 0.056024 | 0.056853 | 1.00× | 0.99× | 0.99× | 0.98× | 82082 | 82084 | 4 | 4 |
| three/fit | 1.688451 | 1.223021 | 1.57× | 1.38× | 1.85× | 1.60× | 928952 | 928956 | 43 | 43 |
| three/proba | 0.036311 | 0.037851 | 1.01× | 0.96× | 0.98× | 1.01× | 52000 | 52000 | 4 | 4 |
| odd/fit | 0.855380 | 0.680428 | 1.37× | 1.26× | 1.67× | 1.37× | 265372 | 265433 | 38 | 38 |
| odd/proba | 0.022901 | 0.022628 | 1.00× | 1.01× | 0.99× | 0.99× | 32160 | 32160 | 4 | 4 |
| many/fit | 2.242253 | 1.518548 | 1.72× | 1.48× | 2.10× | 1.64× | 533121 | 533238 | 43 | 43 |
| many/proba | 0.047243 | 0.046764 | 1.02× | 1.01× | 1.02× | 1.00× | 92960 | 92960 | 4 | 4 |
| wide/fit | 3.258495 | 2.298140 | 1.63× | 1.42× | 1.99× | 1.58× | 1396522 | 1396690 | 43 | 43 |
| wide/proba | 0.085093 | 0.084212 | 1.01× | 1.01× | 1.00× | 0.98× | 98465 | 98464 | 4 | 4 |
| large/fit | 8.536995 | 4.631133 | 1.83× | 1.84× | 2.29× | 2.02× | 3583159 | 3583232 | 40 | 40 |
| large/proba | 0.124925 | 0.122780 | 1.01× | 1.02× | 1.01× | 1.03× | 262305 | 262305 | 4 | 4 |

## External comparison at a worker limit of 1

| Fixture | GoAI ms | L-BFGS ms | Newton-Cholesky ms | NumPy ms |
|---|---:|---:|---:|---:|
| tiny/fit | 0.017937 | 0.738917 | 0.585584 |  |
| tiny/proba | 0.000142 | 0.041667 | 0.037500 | 0.004042 |
| binary/fit | 1.723296 | 1.974792 | 2.023417 |  |
| binary/proba | 0.105574 | 0.065042 | 0.065958 | 0.092625 |
| three/fit | 2.537374 | 3.978500 | 5.415666 |  |
| three/proba | 0.058014 | 0.101542 | 0.098750 | 0.058375 |
| odd/fit | 0.993973 | 2.637792 | 3.281042 |  |
| odd/proba | 0.027740 | 0.078333 | 0.078542 | 0.038125 |
| many/fit | 3.762093 | 4.160875 | 13.365875 |  |
| many/proba | 0.080050 | 0.112250 | 0.114667 | 0.073208 |
| wide/fit | 5.193460 | 2.940542 | 6.512125 |  |
| wide/proba | 0.229132 | 0.175458 | 0.172875 | 0.116375 |
| large/fit | 17.018507 | 11.003000 | 18.549833 |  |
| large/proba | 0.433013 | 0.300125 | 0.303291 | 0.239416 |

## External comparison at a worker limit of 12

| Fixture | GoAI ms | L-BFGS ms | Newton-Cholesky ms | NumPy ms |
|---|---:|---:|---:|---:|
| tiny/fit | 0.017881 | 0.730000 | 0.589708 |  |
| tiny/proba | 0.000127 | 0.039125 | 0.038166 | 0.004083 |
| binary/fit | 0.954926 | 1.976500 | 2.066458 |  |
| binary/proba | 0.056671 | 0.107875 | 0.085209 | 0.092583 |
| three/fit | 1.233652 | 3.982750 | 5.419250 |  |
| three/proba | 0.038698 | 0.101084 | 0.100708 | 0.058375 |
| odd/fit | 0.674885 | 2.642250 | 3.268708 |  |
| odd/proba | 0.022790 | 0.080000 | 0.077459 | 0.037791 |
| many/fit | 1.551450 | 4.146167 | 13.360666 |  |
| many/proba | 0.047532 | 0.112542 | 0.114041 | 0.073291 |
| wide/fit | 2.270380 | 2.945750 | 6.546584 |  |
| wide/proba | 0.083645 | 0.175833 | 0.174458 | 0.115209 |
| large/fit | 4.612915 | 10.996708 | 18.301125 |  |
| large/proba | 0.123971 | 0.308375 | 0.301375 | 0.239500 |

## Reproduction

Run at the repository root with scikit-learn, NumPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 04990ebb0
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o $tmp/after$tag.test
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_SOFTMAX_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportSoftmaxWorkload$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkSoftmaxWorkload$' -test.benchmem -test.benchtime=120ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/softmax_compare.py $tmp/after.test --workers "$w" --rounds 5 >$tmp/comparison-$w.csv
done
git worktree remove "$tmp/base"
```
