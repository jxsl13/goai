# One-row predictions

An online service usually scores one row per request. This comparison times
that call. It ran on an Apple M2 Pro with Go 1.27.5 darwin/arm64,
scikit-learn 1.9.0 and NumPy 2.5.1.

## Against scikit-learn

scikit-learn fits the linear models, trees, forests and boosted trees. GoAI
receives the same coefficients and nodes, so both evaluate identical models.
Naive Bayes, nearest neighbors and the SVC are fitted by each library on the
same 4,096 rows with 20 features. Each of 512 held-out rows is passed in its own
call. The time is the median over whole passes, divided by 512.

The table gives medians of [five runs](runs.txt). Ranges cover the five paired
ratios. The last column sets `assume_finite` and `skip_parameter_validation`.

| Model | GoAI ns | scikit-learn µs | Ratio | Ratio without validation |
|---|---:|---:|---:|---:|
| Ordinary least squares | 17.7 | 24.1 | 1,362× (1,348–1,396) | 1,128× |
| Random forest classifier, 100 trees | 1,876.3 | 2,534.0 | 1,355× (1,330–1,474) | 1,352× |
| Gaussian naive Bayes | 31.9 | 39.2 | 1,233× (1,152–1,242) | 1,103× |
| Random forest regressor, 100 trees | 2,392.1 | 2,717.3 | 1,138× (1,116–1,336) | 1,130× |
| Decision tree classifier | 48.1 | 29.9 | 622× (537–631) | 540× |
| Decision tree regressor | 86.1 | 28.9 | 339× (328–387) | 291× |
| Logistic probabilities | 166.5 | 32.6 | 195× (195–199) | 170× |
| Boosting probabilities, 100 trees | 500.9 | 81.8 | 164× (158–168) | 144× |
| Boosting regressor, 100 trees | 467.2 | 73.8 | 158× (156–163) | 141× |
| 5 nearest neighbors | 4,418.2 | 258.5 | 59× (56–60) | 57× |
| RBF SVC decision function | 10,517.0 | 102.4 | 10× (9–10) | 9× |

Labels match exactly. Shared models agree to 1e-10 and the separately trained
SVCs to 1e-4.

The forest regressor depends on a quiet machine. In [five later runs](loaded-runs.txt)
with other jobs active it took 2.42–3.05 µs and reached 900–1,136×, with a median
of 1,007×. The classifier stayed at 1,301–1,518×.

### What the ratios mean

Most of the gap is fixed cost per call: validation, array conversion, Python
dispatch and, for forests, joblib. It shrinks as rows are batched. For 512 rows
the same models run 2–42× faster in GoAI, and that comparison is not matched for
threads: GoAI uses up to 12 workers while scikit-learn forests default to one.

A Python service can avoid much of the cost. Calling the private Cython walk of
each tree takes 189–210 µs per row for these forests, about 80–110× the GoAI time.
A NumPy dot product for least squares took about 1 µs. Compiled model runtimes
such as ONNX Runtime or Treelite were not installed and were not measured.

## Against the previous GoAI revision

Forests now advance all trees one level at a time for a row, so their memory
loads overlap. Nodes shrank from 24 to 16 bytes and the walk allocates nothing.
Forests with fewer than 24 trees walk several rows through each tree instead.
Classifiers whose votes settle after about two splits per tree keep the previous
walk, which stops at the deciding tree. `Fit` chooses by sampling 32 training
rows. All walks return the same labels and bit-identical means.

The [paired runs](paired.txt) alternate both revisions, base b8b4269b0, five
times. Selected medians for held-out rows with 100 unlimited-depth trees:

| Forest | Rows per call | Before µs | After µs | Speedup |
|---|---:|---:|---:|---:|
| Classifier, 4,096 training rows | 1 | 5.89 | 2.31 | 2.55× |
| Regressor, 4,096 training rows | 1 | 14.19 | 2.41 | 5.89× |
| Regressor, 40,000 training rows | 1 | 39.20 | 6.08 | 6.44× |
| Classifier, 40 classes | 64 | 866.7 | 199.3 | 4.35× |
| Classifier, 4,096 training rows | 4,096 | 2,524 | 962 | 2.62× |
| Regressor, 4,096 training rows | 4,096 | 4,333 | 1,249 | 3.47× |

Over all 60 forest cases the median speedup is 2.52×. Five cases are slower, at
0.86–0.93×: classifiers made of depth-1 stumps in three batch sizes, a stump
regressor with 64 rows, and single rows on a ten-tree classifier. The largest of
these losses for one row is 40 ns. Single trees gained 1.08–2.78×. They keep an
extra 16 bytes per node. Fit times did not change beyond noise.

## Other candidates

These exploratory single runs rank further work. They are not benchmark claims.

| Workload | GoAI | Incumbent | Ratio |
|---|---:|---:|---:|
| Advantage estimation, 2,048 steps, one environment | 5.5 µs | 28.0 ms, PyTorch loop | 5,122× |
| Same | 5.5 µs | 6.46 ms, NumPy loop | 1,182× |
| Same | 5.5 µs | 0.39 ms, Python lists | 72× |
| Fit least squares, 64 × 5 | 0.96 µs | 180.5 µs | 188× |
| Fit Gaussian naive Bayes, 64 × 5 | 1.38 µs | 239.0 µs | 174× |
| Fit forest of 100 trees, 64 × 5 | 251 µs | 43.5 ms | 173× |
| Fit k-means, 64 × 5 | 6.3 µs | 329.6 µs | 52× |
| Fit decision tree, 64 × 5 | 17.7 µs | 209.4 µs | 12× |

The advantage loops follow the common per-step array style. They were written
for this check and do not come from a named library. Rewriting one with plain
lists removes most of the gap. Fitting a single tree to 64 rows takes far longer
than its size suggests, so tiny tree fits are the next GoAI target.

One-row nearest neighbors, SVC and boosting are bounded by arithmetic. Reaching
1,000× would need 0.26 µs, 0.10 µs and 0.08 µs per row, so these need a different
algorithm and not lower overhead.

## Reproduction

```sh
for i in 1 2 3 4 5; do python3 internal/benchcompare/online_compare.py; done

tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" b8b4269b0
cp classic/forest_requests_test.go "$tmp/base/classic/"
(cd "$tmp/base" && go test -c ./classic -o "$tmp/old.test")
go test -c ./classic -o "$tmp/new.test"
for i in 1 2 3 4 5; do
  for v in old new; do
    "$tmp/$v.test" -test.run '^$' -test.bench 'ForestRequests|TreeRequests|ForestPredict|ForestRegressorPredict|ForestNoisy|ForestFit|TreeFit' -test.benchtime 50ms
  done
done
rm "$tmp/base/classic/forest_requests_test.go"
git worktree remove "$tmp/base"
```
