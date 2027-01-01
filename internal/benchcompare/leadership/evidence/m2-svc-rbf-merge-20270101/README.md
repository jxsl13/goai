# Sparse RBF support vector classification

Apple M2 Pro, Go 1.27.5 darwin/arm64, NumPy 2.5.1, SciPy 1.18.0
and scikit-learn 1.9.0. The [fixtures](../../../../../classic/svm_sparse_workload_test.go)
extend the [SVC comparison](../m2-svc-csr-20270101/README.md).
They share the original fixed gamma of 0.25, C of 1, tolerance of
0.001 and 129 held-out queries. The first feature carries a noisy
class signal. Other coordinates are drawn with replacement.
Uneven draws a separate entry count from 1 to 17 for each row.

| Case | Training rows | Features | Maximum active |
|---|---:|---:|---:|
| rbfShort | 517 | 128 | 3 |
| rbf | 768 | 256 | 7 |
| rbfMedium | 641 | 512 | 8 |
| rbfWide | 1024 | 1024 | 12 |
| rbfUneven | 521 | 1537 | 17 |
| rbfLong | 512 | 2048 | 5 |
| rbfBroad | 513 | 2048 | 30 |

## Method and storage

Eight training rows share one query. Each lane merges sorted keys
and consumes both entries when the keys match. A training sentinel
sorts after the zero-valued query padding, so only query padding
advances after exhaustion. Each lane makes at most 64 ordered
updates. This preserves the scalar sum of squared differences and
the existing SIMD exponential group boundaries.

The ARM64 kernel handles up to 32 entries on either side. Each
packed row occupies 16 bytes times the maximum stored row length
plus one sentinel slot. A packed array has a 16 MiB limit and is
skipped if the maximum length exceeds three times the average.
The training and retained support arrays are built separately.
The portable implementation and partial groups use a scalar
merge. Both implementations compare the actual column indices.

## Paired Go results

Fit times are milliseconds. Ratios divide medians at e780b521e
by updated medians at matching input formats and worker limits.
Score ratios cover DecisionFunction on the held-out batch. Each
median uses three interleaved samples with 120 ms targets. Slow
fits can have one iteration per sample. See [native one](rb-1.txt),
[native twelve](rb-12.txt), [portable one](rbpurego-1.txt) and
[portable twelve](rbpurego-12.txt) for label timings and allocations.

All 13 dense and CSR exports, including controls, matched the
prior revision byte for byte within each build and worker limit.
At one worker the seven native CSR fits improved by 3.47× to 7.98×.
The portable CSR fits improved by 1.04× to 1.48×. On rbfWide the
native one-worker allocation traffic rose from 252608 to 604928
bytes per CSR fit. Only the support array persists after fitting.

| Case | Build | Workers | Prior CSR fit | New CSR fit | CSR fit ratio | CSR score ratio | Dense fit ratio | Dense score ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| rbf | native | 1 | 21.63 | 3.88 | 5.57× | 5.81× | 2.70× | 2.39× |
| rbfWide | native | 1 | 75.30 | 11.30 | 6.66× | 6.17× | 6.85× | 5.29× |
| rbfLong | native | 1 | 6.32 | 1.40 | 4.50× | 4.58× | 3.61× | 4.25× |
| rbfShort | native | 1 | 3.62 | 1.04 | 3.47× | 3.63× | 2.57× | 2.06× |
| rbfMedium | native | 1 | 19.42 | 3.34 | 5.81× | 5.97× | 4.54× | 3.98× |
| rbfUneven | native | 1 | 14.68 | 3.24 | 4.53× | 5.07× | 4.04× | 4.79× |
| rbfBroad | native | 1 | 68.63 | 8.60 | 7.98× | 7.38× | 7.03× | 6.91× |
| rbf | native | 12 | 21.16 | 4.02 | 5.26× | 3.37× | 2.61× | 2.12× |
| rbfWide | native | 12 | 36.95 | 11.59 | 3.19× | 5.11× | 3.58× | 4.90× |
| rbfLong | native | 12 | 6.43 | 1.50 | 4.29× | 2.71× | 3.63× | 2.72× |
| rbfShort | native | 12 | 3.69 | 1.03 | 3.57× | 2.43× | 3.90× | 1.76× |
| rbfMedium | native | 12 | 19.56 | 3.40 | 5.76× | 3.92× | 4.36× | 3.02× |
| rbfUneven | native | 12 | 15.06 | 3.38 | 4.46× | 3.45× | 4.33× | 3.42× |
| rbfBroad | native | 12 | 29.03 | 8.78 | 3.31× | 5.84× | 3.33× | 6.32× |
| rbf | purego | 1 | 20.98 | 17.80 | 1.18× | 1.20× | 1.01× | 1.00× |
| rbfWide | purego | 1 | 73.19 | 54.79 | 1.34× | 1.27× | 1.00× | 1.00× |
| rbfLong | purego | 1 | 6.24 | 5.55 | 1.12× | 1.17× | 1.11× | 1.16× |
| rbfShort | purego | 1 | 3.61 | 3.46 | 1.04× | 1.11× | 1.00× | 1.00× |
| rbfMedium | purego | 1 | 19.04 | 15.06 | 1.26× | 1.27× | 1.00× | 1.00× |
| rbfUneven | purego | 1 | 14.59 | 12.06 | 1.21× | 1.19× | 1.22× | 1.20× |
| rbfBroad | purego | 1 | 66.77 | 45.04 | 1.48× | 1.40× | 1.48× | 1.38× |
| rbf | purego | 12 | 21.03 | 17.80 | 1.18× | 1.18× | 0.99× | 1.00× |
| rbfWide | purego | 12 | 36.94 | 32.48 | 1.14× | 1.30× | 1.02× | 1.01× |
| rbfLong | purego | 12 | 6.29 | 5.61 | 1.12× | 1.13× | 1.12× | 1.12× |
| rbfShort | purego | 12 | 3.59 | 3.44 | 1.05× | 1.11× | 1.01× | 1.00× |
| rbfMedium | purego | 12 | 19.24 | 15.08 | 1.28× | 1.25× | 1.00× | 1.00× |
| rbfUneven | purego | 12 | 14.62 | 12.13 | 1.21× | 1.18× | 1.21× | 1.22× |
| rbfBroad | purego | 12 | 29.37 | 23.53 | 1.25× | 1.45× | 1.23× | 1.46× |

## External results and parity

The [driver](../../../svc_sparse_compare.py) measures three warm
samples for each operation. CSR conversion is excluded for both
libraries. The table compares CSR fit times in milliseconds at
matched worker limits, dividing scikit-learn time by GoAI time.
Actual parallelism differs. The [one-worker](rb-1.csv) and
[twelve-worker](rb-12.csv) files also include dense timings, solver
steps, support counts, accuracy, held-out scores and label timings.

GoAI led scikit-learn on the seven native CSR fits at both worker
limits. Single-worker ratios ranged from 2.54× to 4.25×. All RBF
held-out labels agreed. The maximum absolute decision score difference
between independently trained RBF models was below 0.000464.
Scikit-learn pairwise kernels and NumPy applied to the GoAI support
vectors and coefficients reproduced scores within 1.25e-14.

## CSR fitting

| Case | Workers | GoAI | sklearn | Ratio | Different labels |
|---|---:|---:|---:|---:|---:|
| rbf | 1 | 3.80 | 11.90 | 3.14× | 0 |
| rbfBroad | 1 | 8.43 | 35.85 | 4.25× | 0 |
| rbfLong | 1 | 1.38 | 3.93 | 2.86× | 0 |
| rbfMedium | 1 | 3.25 | 9.97 | 3.07× | 0 |
| rbfShort | 1 | 1.02 | 2.58 | 2.54× | 0 |
| rbfUneven | 1 | 3.16 | 8.52 | 2.70× | 0 |
| rbfWide | 1 | 10.99 | 36.42 | 3.31× | 0 |
| rbf | 12 | 3.79 | 13.05 | 3.44× | 0 |
| rbfBroad | 12 | 8.32 | 35.81 | 4.30× | 0 |
| rbfLong | 12 | 1.38 | 3.96 | 2.87× | 0 |
| rbfMedium | 12 | 3.25 | 9.94 | 3.06× | 0 |
| rbfShort | 12 | 0.99 | 2.62 | 2.66× | 0 |
| rbfUneven | 12 | 3.16 | 8.58 | 2.71× | 0 |
| rbfWide | 12 | 10.78 | 36.31 | 3.37× | 0 |

## Reproduction

Run at this revision from the repository root with the Python
dependencies listed above and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" e780b521e
cp classic/svm_sparse_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/old" "$tmp/new"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./classic -o "$tmp/old$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  for p in 1 12; do
    for kind in Sparse CSR; do
      for v in old new; do
        GOAI_SPARSE_SVC="$tmp/$v" GOMAXPROCS=$p "$tmp/$v$tag.test" -test.run "^TestExport${kind}SVC$"
      done
      diff -qr "$tmp/old" "$tmp/new"
    done
    for v in old new new old old new; do
      echo "$v"
      GOMAXPROCS=$p "$tmp/$v$tag.test" -test.run '^$' -test.bench '^Benchmark(Sparse|CSR)SVC$/^rbf' -test.benchmem -test.benchtime 120ms
    done
  done
done
for p in 1 12; do
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/svc_sparse_compare.py "$tmp/new.test" --workers "$p" --rounds 3
done
git -C "$tmp/base" restore classic/svm_sparse_workload_test.go
git worktree remove "$tmp/base"
```
