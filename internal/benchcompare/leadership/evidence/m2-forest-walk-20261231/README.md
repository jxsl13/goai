# CART and forest traversal on Apple M2 Pro

Go 1.27.5 darwin/arm64, scikit-learn 1.9.0, NumPy 2.5.1. The native
ARM64 loop advances four paths together. Each path stores a node index
and its original output position. After each level, only paths that
still need another comparison remain in the list. The code handles
both many trees for one row and one tree for many rows. Features equal
to the threshold go left and unordered comparisons go right.

All builds emit leaf values in their original positions. Regression sums
in tree order. For binary classification, the lower class needs half
the votes in an even forest. The upper class needs a strict majority.
A block can stop when the result is certain. This uses the same
class-index votes as before. Short requests bypass parallel dispatch.

The paired tables use three interleaved samples per build. Times and
allocation traffic are native 12-worker medians. Ratios divide the
median at 12209a17d by the new median at matching build and worker
settings. The first table uses 140 ms targets. The held-out benchmarks
use 4000 training rows, 20 features and 8192 queries with 100 trees
of maximum depth 12. The multiclass case uses 11 classes and 800
queries. TreeRequests uses 4096 training rows and a separate set of
4096 queries. Construction and fitting are outside the timed loops.
Short timings may vary on the shared machine.

## Findings

At 12 workers, the held-out forest classifier improved from 1.777
to 1.143 ms and the regressor from 1.975 to 1.513 ms. A one-row
ForestPredictBatch call allocated 8 bytes instead of 72. At one worker
the 8192-row classifier improved 1.81× in the native build and 1.27×
in pure Go. The pure-Go single-worker regressor was about 4% slower.
The depth-two binary classifier was slower on 4096 rows in both
the short sweep and the longer recheck, by about 7% and 1% respectively.

The identical-model comparison exceeded 1000× for single-row calls
to both 100-tree forests, where per-call overhead dominates. For
512-row batches, the median paired ratios fell to 41.6× and 46.7×.
Neither result establishes that speedup on larger workloads.

The 90-model ensemble snapshot matched the previous GoAI build byte
for byte within each build mode at one and 12 workers. All eight
held-out output files matched, covering 65,536 labels and regression
values. Additional tests compare every block length with a single
descent and verify binary tie outcomes through 512 trees.

## Paired Go benchmarks

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op | Old allocs | New allocs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ForestHeldOut/classify | 1777.4290 | 1142.5450 | 1.81× | 1.56× | 1.27× | 1.32× | 65675 | 65674 | 5 | 5 |
| ForestHeldOut/regress | 1974.5960 | 1512.8820 | 1.34× | 1.31× | 0.96× | 1.01× | 65675 | 65675 | 5 | 5 |
| ForestNoisyMulticlass | 237.0610 | 194.6840 | 1.35× | 1.22× | 1.02× | 1.02× | 6671 | 6664 | 5 | 5 |
| ForestPredictBatch/1 | 0.1666 | 0.1501 | 1.13× | 1.11× | 1.14× | 1.08× | 72 | 8 | 2 | 1 |
| ForestPredictBatch/32 | 4.7920 | 4.8010 | 0.99× | 1.00× | 1.01× | 1.00× | 320 | 256 | 2 | 1 |
| ForestPredictBatch/800 | 42.5050 | 43.2070 | 0.99× | 0.98× | 1.00× | 0.98× | 6664 | 6664 | 5 | 5 |
| ForestRegressorPredict | 215.0950 | 178.5730 | 1.31× | 1.20× | 0.99× | 1.00× | 6664 | 6664 | 5 | 5 |
| TreeRequests/cls/batch1 | 0.0451 | 0.0468 | 1.02× | 0.97× | 1.01× | 1.01× | 8 | 8 | 1 | 1 |
| TreeRequests/cls/batch16 | 0.4073 | 0.3092 | 1.35× | 1.32× | 1.03× | 1.03× | 128 | 128 | 1 | 1 |
| TreeRequests/cls/batch4096 | 45.7630 | 36.9770 | 1.48× | 1.24× | 1.04× | 1.01× | 32848 | 32848 | 3 | 3 |
| TreeRequests/cls/batch512 | 11.5470 | 8.8660 | 1.49× | 1.30× | 1.02× | 1.00× | 4176 | 4176 | 3 | 3 |
| TreeRequests/reg/batch1 | 0.0798 | 0.0798 | 1.01× | 1.00× | 1.08× | 1.08× | 8 | 8 | 1 | 1 |
| TreeRequests/reg/batch16 | 0.5835 | 0.4564 | 1.27× | 1.28× | 1.02× | 1.04× | 128 | 128 | 1 | 1 |
| TreeRequests/reg/batch4096 | 52.6180 | 42.7440 | 1.50× | 1.23× | 1.05× | 1.01× | 32848 | 32848 | 3 | 3 |
| TreeRequests/reg/batch512 | 14.0860 | 11.7430 | 1.46× | 1.20× | 1.03× | 1.03× | 4176 | 4176 | 3 | 3 |

## Identical models against scikit-learn

Scikit-learn fits each model on 4096 training rows and exports its tree
structure. Both libraries evaluate the same 512 held-out rows. The
features are exactly representable in float32. Classification labels
must match exactly. Regression must match within 1e-10 absolute and
relative tolerance. GoAI checks single calls against a full batch too.

Times are nanoseconds per row. The first three time columns use one
call per query. The batch columns use 512 rows per call. Each value is
the median of three runs of internal/benchcompare/online_compare.py,
including the paired ratios printed by that script. The tuned Python
control skips finite and parameter validation. GoAI uses a 12-worker
limit and scikit-learn uses its default forest settings. The batch
comparison includes different levels of parallelism.

| Model | GoAI | sklearn | Tuned | Ratio | Tuned ratio | Batch GoAI | Batch sklearn | Batch ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tree | 53.5 | 31,598 | 27,149 | 575× | 497× | 22.9 | 95.2 | 4× |
| Tree-reg | 79.7 | 29,918 | 25,804 | 376× | 324× | 26.1 | 102.8 | 3.8× |
| Forest-100 | 1,176.8 | 2,767,875 | 2,684,240 | 2,356× | 2,285× | 297.9 | 12,397.7 | 41.6× |
| Forest-reg-100 | 1,987.1 | 2,827,125 | 2,803,665 | 1,418× | 1,455× | 417 | 18,394.8 | 46.7× |

Calling each Cython tree from Python and summing its output directly took
219,130 ns per classification row and 246,177 ns per regression row.
This control still crosses the Python boundary 100 times. The ratios
against the public estimator include substantial Python and dispatch
overhead and do not measure a native kernel speedup in isolation.

## Forest requests

The case names give training row count, tree count, depth limit, number
of classes and separation between class distributions. A depth of −1
means unrestricted growth. Regression uses a separate continuous target
on those features. Each call consumes consecutive rows from a held-out
set of 4096. Ratios use three paired 120 ms samples per build with
GOMAXPROCS=12. Times are per call in microseconds.

| Case | Task | Old 1 | New 1 | Ratio | Old 512 | New 512 | Ratio | Old 4096 | New 4096 | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n4096-t100-depth-1-c2-gap1.5 | cls | 2.425 | 1.322 | 1.83× | 197.024 | 125.475 | 1.57× | 1085.130 | 670.283 | 1.62× |
| n4096-t100-depth-1-c2-gap1.5 | reg | 2.719 | 2.039 | 1.33× | 226.114 | 184.578 | 1.23× | 1407.296 | 1019.546 | 1.38× |
| n4096-t100-depth4-c2-gap1.5 | cls | 0.943 | 0.489 | 1.93× | 100.030 | 62.932 | 1.59× | 501.011 | 293.142 | 1.71× |
| n4096-t100-depth4-c2-gap1.5 | reg | 0.782 | 0.570 | 1.37× | 88.722 | 71.360 | 1.24× | 416.272 | 336.715 | 1.24× |
| n4096-t100-depth-1-c40-gap1.5 | cls | 3.701 | 2.747 | 1.35× | 288.193 | 229.250 | 1.26× | 1769.711 | 1299.765 | 1.36× |
| n4096-t100-depth-1-c40-gap1.5 | reg | 3.217 | 2.338 | 1.38× | 257.349 | 207.310 | 1.24× | 1627.625 | 1183.620 | 1.38× |
| n4096-t10-depth-1-c2-gap1.5 | cls | 0.470 | 0.424 | 1.11× | 110.801 | 74.240 | 1.49× | 182.137 | 132.595 | 1.37× |
| n4096-t10-depth-1-c2-gap1.5 | reg | 0.458 | 0.406 | 1.13× | 134.883 | 90.567 | 1.49× | 207.627 | 149.709 | 1.39× |
| n40000-t100-depth-1-c2-gap1.5 | cls | 3.448 | 2.149 | 1.60× | 274.711 | 193.419 | 1.42× | 1722.727 | 1063.445 | 1.62× |
| n40000-t100-depth-1-c2-gap1.5 | reg | 7.319 | 5.948 | 1.23× | 586.675 | 478.504 | 1.23× | 4112.503 | 3214.760 | 1.28× |
| n4096-t100-depth1-c2-gap1.5 | cls | 0.315 | 0.284 | 1.11× | 45.809 | 45.589 | 1.00× | 199.653 | 204.508 | 0.98× |
| n4096-t100-depth1-c2-gap1.5 | reg | 0.454 | 0.338 | 1.34× | 56.199 | 50.190 | 1.12× | 267.873 | 221.033 | 1.21× |
| n4096-t100-depth2-c2-gap1.5 | cls | 0.625 | 0.593 | 1.05× | 71.003 | 76.452 | 0.93× | 334.447 | 357.892 | 0.93× |
| n4096-t100-depth2-c2-gap1.5 | reg | 0.569 | 0.417 | 1.36× | 66.570 | 59.166 | 1.13× | 320.522 | 280.564 | 1.14× |
| n4096-t100-depth-1-c2-gap4 | cls | 0.986 | 0.637 | 1.55× | 95.227 | 84.132 | 1.13× | 487.176 | 371.739 | 1.31× |
| n4096-t100-depth-1-c2-gap4 | reg | 2.827 | 2.117 | 1.34× | 226.339 | 216.907 | 1.04× | 1355.657 | 1171.739 | 1.16× |
| n4096-t100-depth-1-c2-gap6 | cls | 0.443 | 0.412 | 1.07× | 55.775 | 58.226 | 0.96× | 274.498 | 257.321 | 1.07× |
| n4096-t100-depth-1-c2-gap6 | reg | 2.952 | 2.111 | 1.40× | 235.634 | 192.757 | 1.22× | 1514.960 | 1052.153 | 1.44× |
| n4096-t100-depth-1-c2-gap12 | cls | 0.312 | 0.308 | 1.01× | 47.295 | 48.167 | 0.98× | 211.891 | 205.133 | 1.03× |
| n4096-t100-depth-1-c2-gap12 | reg | 2.603 | 2.145 | 1.21× | 236.497 | 192.947 | 1.23× | 1457.554 | 1057.525 | 1.38× |

## Shallow binary classifier recheck

Five additional 350 ms samples per build at a 12-worker limit.
These shallow classifiers use the early majority path.

| Case | Batch | Old µs | New µs | Ratio |
|---|---|---:|---:|---:|
| n4096-t100-depth1-c2-gap1.5 | batch512 | 47.715 | 44.020 | 1.08× |
| n4096-t100-depth1-c2-gap1.5 | batch4096 | 234.537 | 207.777 | 1.13× |
| n4096-t100-depth2-c2-gap1.5 | batch512 | 80.829 | 78.765 | 1.03× |
| n4096-t100-depth2-c2-gap1.5 | batch4096 | 391.941 | 397.047 | 0.99× |

## Reproduction

Run at the repository root with scikit-learn and NumPy installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 12209a17d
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
        -test.bench '^Benchmark(ForestHeldOut|ForestNoisyMulticlass|ForestRegressorPredict|ForestPredictBatch)$|^BenchmarkTreeRequests$/.*/^batch(1|16|512|4096)$'
    done
  done
done
for phase in before after; do
  mkdir "$tmp/$phase-data"
  ENSEMBLE_COMPARE_DIR="$tmp/$phase-data" GOMAXPROCS=12 "$tmp/$phase" -test.run '^TestEnsembleCompare$'
done
diff -qr "$tmp/before-data" "$tmp/after-data"
for rep in 1 2 3; do
  ONLINE_COMPARE_BINARY="$tmp/after" GOMAXPROCS=12 python3 internal/benchcompare/online_compare.py
done
for phase in before after after before before after; do
  echo "$phase"
  GOMAXPROCS=12 "$tmp/$phase" -test.run '^$' -test.benchmem -test.benchtime=120ms \
    -test.bench '^BenchmarkForestRequests$/.*/.*/^batch(1|512|4096)$'
done
for phase in before after after before before after after before before after; do
  echo "$phase"
  GOMAXPROCS=12 "$tmp/$phase" -test.run '^$' -test.benchmem -test.benchtime=350ms \
    -test.bench '^BenchmarkForestRequests$/^cls$/depth[12]-c2/^batch(512|4096)$'
done
git worktree remove "$tmp/base"
```
