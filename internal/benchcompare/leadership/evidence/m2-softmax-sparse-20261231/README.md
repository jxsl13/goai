# Sparse multinomial logistic regression

Apple M2 Pro, darwin/arm64, Go 1.27.5, scikit-learn 1.9.0, SciPy
1.18.0 and NumPy 2.5.1. The seven [original dense cases](../m2-softmax-panels-20261231/README.md)
are unchanged. Four new [fixtures](../../../../../classic/softmax_workload_test.go)
use cycling labels and Gaussian features. Each feature is present with
probability 1/32 before setting the class feature to a Gaussian value
with mean 0.3. Every sixteenth row in the mixed case is dense. Each
case includes 1024 separate queries.

| Case | Fit rows | Features | Classes |
|---|---:|---:|---:|
| sparse2 | 8192 | 128 | 2 |
| sparse3 | 4096 | 96 | 3 |
| sparse5 | 4096 | 64 | 5 |
| mixed | 2048 | 65 | 3 |

GoAI compresses finite sparse rows during Fit and uses them for
logits, gradients and the weighted Gram matrices. It still stores
and solves the full Newton system. Native ARM64 uses the upper
triangle of that system to store transposed Cholesky panels.

## Paired fit measurements

Medians from five interleaved 120 ms samples per build. Times in
milliseconds and allocation traffic per call are from native builds.
Speedups divide the old median by the new median at the corresponding
worker limit and build tag. Logs cover [native one](paired-1.txt),
[native 12](paired-12.txt), [purego one](pairedpurego-1.txt) and
[purego 12](pairedpurego-12.txt).

| Case | Workers | Before | After | Speedup | Pure Go speedup | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| tiny | 1 | 0.0179 | 0.0186 | 0.96× | 0.98× | 5824 | 6032 |
| binary | 1 | 1.7217 | 1.7444 | 0.99× | 0.98× | 1029008 | 1029216 |
| three | 1 | 2.5531 | 2.5773 | 0.99× | 0.98× | 928648 | 928872 |
| odd | 1 | 1.0011 | 1.0070 | 0.99× | 0.98× | 265232 | 265456 |
| many | 1 | 3.8147 | 3.7712 | 1.01× | 0.98× | 532896 | 533120 |
| wide | 1 | 5.3111 | 5.0228 | 1.06× | 0.97× | 1396280 | 1396504 |
| large | 1 | 17.1634 | 16.7740 | 1.02× | 0.97× | 3582976 | 3583168 |
| sparse2 | 1 | 19.6385 | 5.5968 | 3.51× | 6.18× | 9072864 | 1479232 |
| sparse3 | 1 | 15.6391 | 4.2584 | 3.67× | 6.00× | 3859032 | 1049544 |
| sparse5 | 1 | 22.6289 | 6.5018 | 3.48× | 4.87× | 3191200 | 1364752 |
| mixed | 1 | 5.4082 | 4.4194 | 1.22× | 2.07× | 1404728 | 620744 |
| tiny | 12 | 0.0180 | 0.0184 | 0.98× | 0.97× | 5824 | 6032 |
| binary | 12 | 0.9552 | 0.9593 | 1.00× | 0.99× | 1029266 | 1029473 |
| three | 12 | 1.2253 | 1.2269 | 1.00× | 0.99× | 928973 | 929195 |
| odd | 12 | 0.6719 | 0.6770 | 0.99× | 1.01× | 265435 | 265658 |
| many | 12 | 1.5478 | 1.5230 | 1.02× | 0.99× | 533252 | 533477 |
| wide | 12 | 2.2910 | 2.1489 | 1.07× | 0.98× | 1396609 | 1396835 |
| large | 12 | 4.5963 | 4.4187 | 1.04× | 0.98× | 3583418 | 3583600 |
| sparse2 | 12 | 5.7745 | 2.8387 | 2.03× | 2.79× | 9073092 | 1479494 |
| sparse3 | 12 | 5.0789 | 2.5134 | 2.02× | 2.25× | 3859316 | 1049852 |
| sparse5 | 12 | 8.0127 | 3.4940 | 2.29× | 2.04× | 3191470 | 1365050 |
| mixed | 12 | 2.3354 | 2.1013 | 1.11× | 1.35× | 1405060 | 621107 |

The three sparse fits improved by 3.48–3.67× at one worker and
2.02–2.29× at 12 workers. The mixed case gained less because a few
dense rows dominate the feature products. The smallest native case
took about 4% longer on one worker. Dense fits allocated roughly
200 extra bytes per call. Some purego dense medians slowed by 2–3%.

## External fits

The [comparison driver](../../../softmax_compare.py) measures five
100 ms Go runs and five warmed Python calls, including construction
of each estimator. All times are median milliseconds. The two CSR
columns use prebuilt SciPy sparse matrices. GoAI starts with dense
rows and includes compression time. GOMAXPROCS, VECLIB_MAXIMUM_THREADS
and threadpoolctl set concurrency limits. Both scikit-learn solvers
use C=np.inf, tol=1e-10 and at most 100 iterations. GoAI uses the same
iteration cap and its existing damped Newton convergence criteria.

| Case | Workers | GoAI | L-BFGS | Newton-Cholesky | CSR L-BFGS | CSR Newton-Cholesky |
|---|---:|---:|---:|---:|---:|---:|
| tiny | 1 | 0.0185 | 0.7419 | 0.5868 |  |  |
| binary | 1 | 1.7214 | 1.9817 | 2.0232 |  |  |
| three | 1 | 2.5239 | 3.9421 | 5.4156 |  |  |
| odd | 1 | 0.9924 | 2.6345 | 3.2676 |  |  |
| many | 1 | 3.7113 | 4.1528 | 13.3552 |  |  |
| wide | 1 | 4.9943 | 2.9533 | 6.5421 |  |  |
| large | 1 | 16.6856 | 11.0038 | 18.2933 |  |  |
| sparse2 | 1 | 5.6873 | 8.4187 | 8.3012 | 10.2593 | 7.3257 |
| sparse3 | 1 | 4.1946 | 15.5250 | 13.3461 | 13.7336 | 15.9868 |
| sparse5 | 1 | 6.3937 | 19.7443 | 18.9449 | 18.9020 | 28.9377 |
| mixed | 1 | 4.3561 | 8.6187 | 7.4266 | 9.0617 | 21.1008 |
| tiny | 12 | 0.0182 | 0.7293 | 0.5902 |  |  |
| binary | 12 | 0.9381 | 1.9903 | 2.0451 |  |  |
| three | 12 | 1.2220 | 3.9862 | 5.3721 |  |  |
| odd | 12 | 0.6691 | 2.6513 | 3.2782 |  |  |
| many | 12 | 1.5178 | 4.4132 | 13.3745 |  |  |
| wide | 12 | 2.1331 | 2.9650 | 6.5339 |  |  |
| large | 12 | 4.4169 | 10.9994 | 18.2851 |  |  |
| sparse2 | 12 | 2.7969 | 8.2152 | 7.4039 | 10.2716 | 7.3497 |
| sparse3 | 12 | 2.5154 | 15.4770 | 14.0980 | 13.6408 | 15.9428 |
| sparse5 | 12 | 3.5385 | 19.6796 | 18.8583 | 19.0879 | 28.8820 |
| mixed | 12 | 2.1187 | 8.6067 | 7.4242 | 9.0072 | 21.0942 |

GoAI led all tested fits at 12 workers. L-BFGS led the single-worker
wide and large cases. These comparisons concern fitting. The [one-worker](comparison-1.csv)
and [12-worker](comparison-12.csv) files also include prediction
timings where several reference implementations were faster.

All exported coefficients, biases and held-out probabilities matched
the prior build byte for byte within each build mode and worker limit.
The largest absolute probability difference was below 1.27e-6 against
scikit-learn and 2.23e-16 against NumPy with GoAI coefficients. The
largest absolute mean loss gradient component was below 6.34e-12.

## Reproduction

Run at the repository root with scikit-learn, NumPy, SciPy and
threadpoolctl installed. Copy the expanded fixture into the baseline.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" acb84ee69
cp classic/softmax_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o "$tmp/after$tag.test"
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_SOFTMAX_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportSoftmaxWorkload$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkSoftmaxWorkload$/.*/fit' -test.benchmem -test.benchtime=120ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/softmax_compare.py $tmp/after.test --workers "$w" --rounds 5 >$tmp/comparison-$w.csv
 grep 'sparse.*fit' $tmp/comparison-$w.csv
done
git -C "$tmp/base" restore classic/softmax_workload_test.go
git worktree remove "$tmp/base"
```
