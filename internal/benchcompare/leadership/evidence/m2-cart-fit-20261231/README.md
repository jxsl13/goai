# Decision tree fitting on Apple M2 Pro

Go 1.27.5 darwin/arm64, scikit-learn 1.9.0, NumPy 2.5.1. Runs use
the same shared host. All timings exclude fixture construction and
held-out prediction.

## Split search

Each worker passes the cost of its best split to the next feature scan.
For continuous features, the scan fetches the two adjacent values only
when a candidate can beat that cost. Presorted columns with many equal
values can use 16-bit codes. This requires all distinct values to be
farther apart than the split tolerance. Otherwise a pair of near ties
could become separable when a partition removes an intervening sample.

Entropy scoring tracks the change in four cached count terms after
each transfer. The estimate can discard a cut only outside a rounding
margin. The original class-ordered calculation decides competitive cuts
and ties. A valid zero Gini cost stops a feature scan when squared counts
are exactly representable. Stable partitioning skips the chosen column
if its left samples already form a prefix. When both children are leaves
only column zero is needed for their ordered statistics.

## Workloads

These synthetic Go fits use depth 12. The quantized case rounds each
feature to one of eight values. The response for regression depends on
features and noise. The binary and many-class cases share their regression
inputs. The existing TreeFit and ForestFit benchmarks use 4000 rows and
20 features with three classes and unlimited depth. ForestFit builds
100 trees. Timings and allocation traffic below are native 12-worker
medians. Ratios divide the median from 47f245999 by the current median
at matching GOMAXPROCS and build tags. Each build has three interleaved
samples with 140 ms targets.

| Case | Rows | Features | Classes |
|---|---:|---:|---:|
| binary | 4000 | 20 | 2 |
| many | 4000 | 20 | 32 |
| quantized | 4000 | 20 | 10 |
| wide | 8192 | 64 | 3 |
| narrow | 4096 | 4 | 3 |
| tiny | 95 | 8 | 2 |

## Findings

At 12 workers, TreeFit fell from 6.730 to 4.234 ms. Allocations dropped
from 1185 to 102 per fit. ForestFit fell from 47.606 to 37.219 ms.
On the many-class synthetic Go fixture, entropy fitting improved 5.39×.
Tie codes can add two bytes per sample per encoded feature. The 12-worker
native benchmarks used fewer allocated bytes overall on all 20 cases.

In the external comparison, GoAI fit faster than scikit-learn on all
15 fixtures at both worker settings. Compared with 47f245999, it improved
on 15 fixtures at 12 workers and 14 at one worker. The one-worker wine
fit took 83.4 µs versus 76.1 µs previously. The [longer wine check](wine.csv)
used five invocations per build with 200 timed fits each. The median of
those medians fell from 65.5 to 59.6 µs at one worker and from 64.1 to
59.8 µs at 12 workers. This small fixture runs serially at either setting.

The new trees matched the prior GoAI digests and predictions on all
15 cases at both settings. The 90-model ensemble snapshot also matched
within each build mode across both worker limits. All eight held-out
ensemble output files matched. Accuracy differed from scikit-learn
on some independently fitted trees. In particular, digits entropy
accuracy was 82.44% versus 84.00%. The synthetic 32-class entropy
problem is difficult for both models, with accuracies of 14.2% and
13.6% respectively.

## Paired Go benchmarks

| Case | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op | Old allocs | New allocs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ForestFit | 47.6060 | 37.2192 | 1.42× | 1.28× | 1.47× | 1.35× | 10848429 | 10346904 | 514 | 476 |
| TreeFit | 6.7299 | 4.2344 | 1.60× | 1.59× | 2.29× | 1.63× | 1963232 | 1536067 | 1185 | 102 |
| binary/entropy | 7.7073 | 2.7795 | 3.02× | 2.77× | 3.02× | 2.85× | 1819256 | 1453604 | 287 | 117 |
| binary/gini | 4.2443 | 2.9156 | 1.49× | 1.46× | 1.51× | 1.49× | 1790313 | 1390006 | 347 | 105 |
| binary/regress | 6.6910 | 3.9992 | 1.62× | 1.67× | 1.65× | 1.67× | 2123514 | 1665123 | 2141 | 80 |
| many/entropy | 25.2578 | 4.6881 | 6.20× | 5.39× | 6.21× | 5.40× | 2095165 | 1685522 | 1660 | 103 |
| many/gini | 5.7471 | 3.5666 | 1.60× | 1.61× | 1.59× | 1.62× | 1910932 | 1490997 | 946 | 90 |
| many/regress | 6.6655 | 3.9657 | 1.64× | 1.68× | 1.64× | 1.67× | 2123512 | 1665009 | 2141 | 80 |
| narrow/entropy | 2.9148 | 0.9228 | 3.25× | 3.16× | 3.31× | 3.18× | 630167 | 519138 | 437 | 36 |
| narrow/gini | 1.3739 | 0.9612 | 1.42× | 1.43× | 1.45× | 1.45× | 594647 | 448224 | 518 | 34 |
| narrow/regress | 1.9800 | 1.3956 | 1.42× | 1.42× | 1.44× | 1.41× | 934985 | 726578 | 2463 | 42 |
| quantized/entropy | 5.4424 | 3.9798 | 1.31× | 1.37× | 1.38× | 1.37× | 1997600 | 1765061 | 1238 | 114 |
| quantized/gini | 4.7164 | 3.9486 | 1.17× | 1.19× | 1.17× | 1.19× | 1961687 | 1699514 | 1138 | 112 |
| quantized/regress | 5.7090 | 4.7312 | 1.20× | 1.21× | 1.21× | 1.21× | 2097128 | 1804852 | 2071 | 104 |
| tiny/entropy | 0.0797 | 0.0358 | 2.14× | 2.23× | 2.27× | 2.19× | 29848 | 29344 | 43 | 22 |
| tiny/gini | 0.0398 | 0.0316 | 1.24× | 1.26× | 1.33× | 1.25× | 29368 | 28000 | 45 | 20 |
| tiny/regress | 0.0550 | 0.0412 | 1.30× | 1.33× | 1.47× | 1.30× | 32936 | 29328 | 111 | 16 |
| wide/entropy | 44.1970 | 11.3236 | 4.14× | 3.90× | 4.14× | 4.09× | 7548796 | 6824665 | 353 | 182 |
| wide/gini | 15.6438 | 11.8952 | 1.56× | 1.32× | 1.57× | 1.33× | 7484376 | 6692625 | 464 | 211 |
| wide/regress | 32.4925 | 19.4763 | 1.61× | 1.67× | 1.66× | 1.69× | 7872156 | 7007188 | 2864 | 324 |

## External comparison method

The [raw results](external.csv) include fixture, prediction and tree
digests. Each worker setting runs all six permutations of the three
engines. Each invocation warms up once and records three construction
and fit times per engine. Ratios use the medians of all 18 samples for
each engine. Threadpoolctl and GOMAXPROCS set worker limits. A single
scikit-learn decision tree may use fewer threads.

Both libraries train their own depth-12 trees. Quality is held-out
accuracy for Gini and entropy, and root mean squared error for regression
(lower is better). Data includes scikit-learn's bundled digits, wine,
breast cancer and diabetes datasets alongside seeded synthetic problems.
The new many-class cases have 32 labels sharing 20 informative positions.
The quantized versions round and clip features to integers in [-3,4].
Exact agreement is checked between the two GoAI revisions, including
the tree topology, thresholds, node outputs and predictions at both
worker limits.

## CART fits at a 1-worker limit

| Case | Criterion | Train | Held out | Features | Previous ms | Current ms | sklearn ms | vs previous | vs sklearn | Go quality | sklearn quality |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| historical | gini | 4000 | 512 | 20 | 2.2687 | 1.7815 | 15.8856 | 1.27× | 8.92× | 0.99805 | 1.00000 |
| digits | gini | 1347 | 450 | 64 | 3.7583 | 3.1358 | 9.4985 | 1.20× | 3.03× | 0.82889 | 0.82000 |
| wine | gini | 133 | 45 | 13 | 0.0761 | 0.0834 | 0.5054 | 0.91× | 6.06× | 0.97778 | 0.95556 |
| breast-cancer | gini | 426 | 143 | 30 | 0.5110 | 0.4154 | 2.9275 | 1.23× | 7.05× | 0.93007 | 0.92308 |
| digits-entropy | entropy | 1347 | 450 | 64 | 3.6601 | 2.7315 | 10.4835 | 1.34× | 3.84× | 0.82444 | 0.84000 |
| diabetes | mse | 331 | 111 | 10 | 0.3518 | 0.2869 | 1.0694 | 1.23× | 3.73× | 75.57307 | 75.93783 |
| many-entropy | entropy | 4000 | 1000 | 20 | 38.4344 | 5.4970 | 231.8681 | 6.99× | 42.18× | 0.14200 | 0.13600 |
| quantized | gini | 4000 | 1000 | 20 | 5.5678 | 4.8943 | 12.4887 | 1.14× | 2.55× | 0.18600 | 0.18200 |
| quantized-entropy | entropy | 4000 | 1000 | 20 | 6.9713 | 5.7007 | 18.0404 | 1.22× | 3.16× | 0.16500 | 0.16500 |
| continuous-mse | mse | 4000 | 1000 | 20 | 7.2095 | 4.9545 | 35.5351 | 1.46× | 7.17× | 1.39063 | 1.35242 |
| quantized-mse | mse | 4000 | 1000 | 20 | 6.5446 | 5.4766 | 11.9333 | 1.20× | 2.18× | 1.33357 | 1.37767 |
| separated | gini | 4000 | 1000 | 20 | 4.8484 | 3.5218 | 42.9457 | 1.38× | 12.19× | 0.97800 | 0.97300 |
| overlap | gini | 4000 | 1000 | 20 | 5.8957 | 3.7732 | 41.6263 | 1.56× | 11.03× | 0.63700 | 0.64000 |
| wide | gini | 8192 | 2048 | 64 | 38.7931 | 24.7913 | 297.8579 | 1.56× | 12.01× | 0.62598 | 0.62451 |
| narrow | gini | 3276 | 820 | 4 | 1.0786 | 0.8024 | 7.2006 | 1.34× | 8.97× | 0.70244 | 0.70366 |

## CART fits at a 12-worker limit

| Case | Criterion | Train | Held out | Features | Previous ms | Current ms | sklearn ms | vs previous | vs sklearn | Go quality | sklearn quality |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| historical | gini | 4000 | 512 | 20 | 1.2966 | 1.0313 | 15.9719 | 1.26× | 15.49× | 0.99805 | 1.00000 |
| digits | gini | 1347 | 450 | 64 | 2.7281 | 2.1369 | 9.4772 | 1.28× | 4.43× | 0.82889 | 0.82000 |
| wine | gini | 133 | 45 | 13 | 0.0928 | 0.0836 | 0.5011 | 1.11× | 5.99× | 0.97778 | 0.95556 |
| breast-cancer | gini | 426 | 143 | 30 | 0.5138 | 0.4323 | 2.9619 | 1.19× | 6.85× | 0.93007 | 0.92308 |
| digits-entropy | entropy | 1347 | 450 | 64 | 2.8326 | 1.9647 | 10.5000 | 1.44× | 5.34× | 0.82444 | 0.84000 |
| diabetes | mse | 331 | 111 | 10 | 0.3695 | 0.2970 | 1.0617 | 1.24× | 3.57× | 75.57307 | 75.93783 |
| many-entropy | entropy | 4000 | 1000 | 20 | 23.3737 | 4.7983 | 231.4454 | 4.87× | 48.23× | 0.14200 | 0.13600 |
| quantized | gini | 4000 | 1000 | 20 | 3.6144 | 3.1565 | 12.4765 | 1.15× | 3.95× | 0.18600 | 0.18200 |
| quantized-entropy | entropy | 4000 | 1000 | 20 | 5.2826 | 4.2634 | 18.1941 | 1.24× | 4.27× | 0.16500 | 0.16500 |
| continuous-mse | mse | 4000 | 1000 | 20 | 5.7190 | 3.8651 | 35.4989 | 1.48× | 9.18× | 1.39063 | 1.35242 |
| quantized-mse | mse | 4000 | 1000 | 20 | 4.9010 | 3.9724 | 11.9283 | 1.23× | 3.00× | 1.33357 | 1.37767 |
| separated | gini | 4000 | 1000 | 20 | 3.2610 | 2.3938 | 43.1127 | 1.36× | 18.01× | 0.97800 | 0.97300 |
| overlap | gini | 4000 | 1000 | 20 | 4.8008 | 3.1533 | 41.5551 | 1.52× | 13.18× | 0.63700 | 0.64000 |
| wide | gini | 8192 | 2048 | 64 | 24.7725 | 15.8261 | 297.7203 | 1.57× | 18.81× | 0.62598 | 0.62451 |
| narrow | gini | 3276 | 820 | 4 | 1.0810 | 0.8005 | 7.1880 | 1.35× | 8.98× | 0.70244 | 0.70366 |

## Reproduction

Run at the repository root with scikit-learn, NumPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 47f245999
cp classic/tree_fit_workload_test.go "$tmp/base/classic/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag")
  go test -tags "$tag" -c ./classic -o "$tmp/after$tag"
  for w in 1 12; do
    for phase in before after; do
      ENSEMBLE_SNAPSHOT="$tmp/$phase$tag-$w.bin" GOMAXPROCS=$w "$tmp/$phase$tag" -test.run '^TestEnsembleSnapshot$'
      cmp "$tmp/before$tag-1.bin" "$tmp/$phase$tag-$w.bin"
    done
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase$tag" -test.run '^$' -test.benchmem -test.benchtime=140ms \
        -test.bench '^Benchmark(TreeFit|ForestFit|CARTWorkload)$'
    done
  done
done
for phase in before after; do
  mkdir "$tmp/$phase-data"
  ENSEMBLE_COMPARE_DIR="$tmp/$phase-data" GOMAXPROCS=12 "$tmp/$phase" -test.run '^TestEnsembleCompare$'
done
diff -qr "$tmp/before-data" "$tmp/after-data"
python3 testdata/bench_cart_fit.py --previous "$tmp/before" --current "$tmp/after" \
  --workers 1 12 --rounds 6 --repeats 3 --output "$tmp/external.csv"
PYTHONPATH=testdata python3 - "$tmp" <<'WINE'
import pathlib, statistics, struct, sys
import numpy as np
from bench_cart_fit import fixtures, go_fit

p = pathlib.Path(sys.argv[1])
for name, mode, x, q, y, held in fixtures(p, p / "before"):
    if name != "wine":
        continue
    path = p / "wine.bin"
    with path.open("wb") as stream:
        stream.write(struct.pack("<III", len(x), len(q), x.shape[1]))
        np.vstack((x, q)).astype("<f8").tofile(stream)
        np.concatenate((y, held)).astype("<f8").tofile(stream)
    for w in (1, 12):
        for phase in "before after after before before after after before before after".split():
            times, tree, pred = go_fit(p / phase, path, mode, w, 200)
            print(w, phase, statistics.median(times))
    break
WINE
rm "$tmp/base/classic/tree_fit_workload_test.go"
git worktree remove "$tmp/base"
```
