# Sparse k-NN validation and binary search

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
SciPy 1.18.0 and NumPy 2.5.1. The [fixtures](../../../../../classic/knn_csr_folds_workload_test.go)
use five classes and real regression targets. Every query is a
training row. Leave-one-out removes just that row, so duplicate
observations still contribute.

| Case | Rows | Features | k | Metric | Weights | Features per row |
|---|---:|---:|---:|---|---|---|
| local | 1536 | 256 | 5 | L2 | uniform | Local continuous, up to 6 |
| taxi | 1536 | 512 | 7 | L1 | distance | Local continuous, up to 6 |
| scattered | 1024 | 512 | 5 | L2 | distance | Scattered continuous, up to 5 |
| onehot | 2048 | 2048 | 5 | L2 | uniform | One unique active bit |
| sets | 2048 | 1024 | 7 | L1 | distance | 6 active bits |
| mixed | 2048 | 512 | 9 | L2 | distance | 0 to 11 active bits |
| copies | 2048 | 256 | 5 | L2 | distance | One bit, 16 copies per group |

## Algorithm

Both LeaveOneOutCSR methods borrow validated rows for one search
index per call. A ranking of k+1 candidates contains the k needed
after deleting the held-out row, even when tied duplicates push it
outside the ranking. The existing all-other uniform vote and mean
shortcuts still apply. Dense validation also tries compression on
wide, sparse inputs and reuses the validated rows directly.

For unit entries, both L1 and squared L2 count the symmetric difference
of the supports. Posting lists give intersection counts. When the
column index folds multiple columns into one bucket, the implementation
checks each candidate with a full ordered merge. Unseen rows have
disjoint support. They rank by training cardinality and then row index,
so search stops at the first disjoint bound that cannot improve the
heap. The sorted training norms also form a valid heap for continuous
queries. This adds sorting at fit time for binary inputs. Workers reuse
score and row index buffers proportional to the training set. Common
features can still require visiting every training row.

## Paired Go measurements

Timings in microseconds cover a complete batch. Each median uses
three interleaved samples targeting 120 ms per build. Ratios divide
prior (b0ad5b711) by new for the same operation. Pure compares purego
builds. All other columns use native ARM64.

- denseCls and denseReg include dense validation, index construction
  and all held-out predictions. CSR gives the new LeaveOneOutCSR
  time with preconverted input, including validation and indexing.
- predict times the existing PredictCSR classifier on a fitted index.
  It includes the query row itself and excludes index construction.

| Case | Operation | Workers | Prior | New | Ratio | Pure | CSR |
|---|---|---:|---:|---:|---:|---:|---:|
| local | denseCls | 1 | 2044.4 | 1645.6 | 1.24× | 1.26× | 1356.2 |
| local | denseCls | 12 | 680.4 | 459.4 | 1.48× | 1.47× | 356.8 |
| local | denseReg | 1 | 1973.6 | 1615.1 | 1.22× | 1.29× | 1346.2 |
| local | denseReg | 12 | 663.3 | 442.8 | 1.50× | 1.51× | 347.9 |
| local | predict | 1 | 1258.0 | 1286.6 | 0.98× | 0.98× | — |
| local | predict | 12 | 278.2 | 281.6 | 0.99× | 0.98× | — |
| taxi | denseCls | 1 | 3142.1 | 2543.8 | 1.24× | 1.27× | 2209.2 |
| taxi | denseCls | 12 | 949.3 | 585.6 | 1.62× | 1.67× | 464.3 |
| taxi | denseReg | 1 | 3052.7 | 2498.8 | 1.22× | 1.28× | 2193.1 |
| taxi | denseReg | 12 | 918.1 | 575.6 | 1.60× | 1.66× | 450.8 |
| taxi | predict | 1 | 1979.3 | 2021.0 | 0.98× | 0.99× | — |
| taxi | predict | 12 | 370.9 | 374.5 | 0.99× | 0.99× | — |
| scattered | denseCls | 1 | 5763.0 | 5337.4 | 1.08× | 1.08× | 5080.8 |
| scattered | denseCls | 12 | 1146.8 | 932.7 | 1.23× | 1.24× | 820.2 |
| scattered | denseReg | 1 | 5646.8 | 5388.9 | 1.05× | 1.09× | 5103.7 |
| scattered | denseReg | 12 | 1132.7 | 908.9 | 1.25× | 1.27× | 816.1 |
| scattered | predict | 1 | 4711.6 | 4779.8 | 0.99× | 0.99× | — |
| scattered | predict | 12 | 696.7 | 698.9 | 1.00× | 0.98× | — |
| onehot | denseCls | 1 | 20464.3 | 717.4 | 28.53× | 60.27× | 197.5 |
| onehot | denseCls | 12 | 5234.3 | 395.3 | 13.24× | 26.01× | 128.1 |
| onehot | denseReg | 1 | 20364.8 | 684.0 | 29.77× | 61.79× | 179.9 |
| onehot | denseReg | 12 | 5212.1 | 383.2 | 13.60× | 27.04× | 117.2 |
| onehot | predict | 1 | 56570.6 | 149.3 | 378.86× | 381.10× | — |
| onehot | predict | 12 | 8460.6 | 70.2 | 120.48× | 115.00× | — |
| sets | denseCls | 1 | 11964.8 | 2041.9 | 5.86× | 15.56× | 1556.9 |
| sets | denseCls | 12 | 2946.0 | 531.1 | 5.55× | 10.48× | 406.4 |
| sets | denseReg | 1 | 11867.3 | 1963.9 | 6.04× | 16.02× | 1483.7 |
| sets | denseReg | 12 | 2930.1 | 512.4 | 5.72× | 10.74× | 383.1 |
| sets | predict | 1 | 10997.7 | 1369.6 | 8.03× | 7.75× | — |
| sets | predict | 12 | 1516.9 | 297.9 | 5.09× | 4.92× | — |
| mixed | denseCls | 1 | 6885.3 | 4072.9 | 1.69× | 4.71× | 3684.4 |
| mixed | denseCls | 12 | 1676.1 | 889.4 | 1.88× | 3.85× | 771.0 |
| mixed | denseReg | 1 | 6822.0 | 3980.4 | 1.71× | 4.84× | 3626.5 |
| mixed | denseReg | 12 | 1618.6 | 863.3 | 1.87× | 3.97× | 791.3 |
| mixed | predict | 1 | 27912.6 | 3191.4 | 8.75× | 8.57× | — |
| mixed | predict | 12 | 3681.7 | 556.6 | 6.62× | 6.87× | — |
| copies | denseCls | 1 | 2821.9 | 189.7 | 14.88× | 28.44× | 124.2 |
| copies | denseCls | 12 | 871.4 | 139.8 | 6.24× | 9.72× | 96.9 |
| copies | denseReg | 1 | 2787.8 | 159.8 | 17.44× | 32.30× | 93.3 |
| copies | denseReg | 12 | 868.5 | 119.3 | 7.28× | 10.81× | 77.1 |
| copies | predict | 1 | 406.5 | 77.8 | 5.23× | 5.21× | — |
| copies | predict | 12 | 123.6 | 51.3 | 2.41× | 2.46× | — |

## External controls

The [driver](../../../knn_csr_folds.py) times the direct CSR API
independently over five 120 ms Go samples. Each Python time is the
median of five calls after warm-up. Input generation and CSR conversion
are untimed. The worker setting limits Go and native thread pools
and selects n_jobs for the scikit-learn estimators. Actual parallelism
can differ, particularly in the stable NumPy sort.

The estimator column measures scikit-learn brute-force fit and
predict(None), which omits each query's own training row. Diff counts
rows where the estimator result differs from GoAI. The driver requires
every difference to have an exact tie between the last included and
first excluded distances. It omits the estimator speed ratio wherever
outputs differ. Equal-distance selections can vary by implementation
and thread count.

The stable reference constructs the complete sparse-input distance
matrix using scikit-learn, excludes each diagonal entry and performs
a stable NumPy argsort and vote or weighted mean. This checks GoAI's
original-index tie rule independently. It uses quadratic storage and
is a correctness reference. Ratios divide reference time by GoAI time.
All times are in microseconds.

| Case | Task | Workers | GoAI | Estimator | Diff | Estimator ratio | Stable | Stable ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| copies | cls | 1 | 126.3 | 17400.0 | 1389 | — | 23117.1 | 183.10× |
| copies | reg | 1 | 95.3 | 16759.6 | 2048 | — | 22930.0 | 240.55× |
| local | cls | 1 | 1412.7 | 15283.8 | 0 | 10.82× | 90224.8 | 63.87× |
| local | reg | 1 | 1402.8 | 14645.4 | 0 | 10.44× | 90394.8 | 64.44× |
| mixed | cls | 1 | 3771.6 | 18041.5 | 798 | — | 78281.5 | 20.76× |
| mixed | reg | 1 | 3704.3 | 17106.3 | 2000 | — | 77292.1 | 20.87× |
| onehot | cls | 1 | 201.9 | 16253.0 | 1150 | — | 13446.1 | 66.60× |
| onehot | reg | 1 | 184.5 | 15697.0 | 2048 | — | 13346.8 | 72.36× |
| scattered | cls | 1 | 5071.3 | 7070.6 | 0 | 1.39× | 35873.4 | 7.07× |
| scattered | reg | 1 | 5118.0 | 6674.3 | 0 | 1.30× | 35777.3 | 6.99× |
| sets | cls | 1 | 1594.6 | 158724.1 | 303 | — | 168793.7 | 105.85× |
| sets | reg | 1 | 1519.1 | 160239.5 | 1062 | — | 169004.1 | 111.25× |
| taxi | cls | 1 | 2293.3 | 81326.6 | 0 | 35.46× | 153361.5 | 66.87× |
| taxi | reg | 1 | 2239.0 | 80899.9 | 0 | 36.13× | 153535.3 | 68.57× |
| copies | cls | 12 | 96.2 | 25283.1 | 1389 | — | 23221.2 | 241.36× |
| copies | reg | 12 | 75.5 | 25895.8 | 2048 | — | 23125.4 | 306.22× |
| local | cls | 12 | 356.5 | 28717.9 | 0 | 80.56× | 92034.4 | 258.19× |
| local | reg | 12 | 344.0 | 26303.8 | 0 | 76.46× | 91979.2 | 267.36× |
| mixed | cls | 12 | 815.6 | 28342.1 | 798 | — | 79623.2 | 97.62× |
| mixed | reg | 12 | 794.7 | 27114.0 | 2000 | — | 79534.8 | 100.08× |
| onehot | cls | 12 | 128.7 | 26865.1 | 1150 | — | 13782.8 | 107.10× |
| onehot | reg | 12 | 119.8 | 26090.5 | 2048 | — | 13763.5 | 114.92× |
| scattered | cls | 12 | 816.8 | 22678.9 | 0 | 27.77× | 36854.5 | 45.12× |
| scattered | reg | 12 | 808.7 | 18493.2 | 0 | 22.87× | 36779.3 | 45.48× |
| sets | cls | 12 | 396.3 | 30990.4 | 583 | — | 42217.6 | 106.53× |
| sets | reg | 12 | 379.3 | 29615.4 | 1777 | — | 42254.9 | 111.41× |
| taxi | cls | 12 | 475.3 | 18658.4 | 0 | 39.26× | 98558.1 | 207.37× |
| taxi | reg | 12 | 460.3 | 18719.4 | 0 | 40.67× | 99717.8 | 216.64× |

## Verification and limitations

All seven native and portable exports matched the prior native
build byte for byte, including dense fold predictions and ordinary
CSR predictions. [Go tests](../../../../../classic/knn_loo_csr_test.go)
check the direct API against those dense folds and small independent
refits. They cover empty rows, explicit zeros, duplicate labels,
missing classes, overflow, folded posting collisions and visit stamp
rollover. The stable Python implementation agreed on every label and
had maximum regression error below 4e-16.

Single-worker onehot PredictCSR improved 378.86× over prior GoAI.
That workload has an unusually large tie at the distance cutoff.
For local and taxi, ordinary single-worker CSR prediction was about
2% slower. On continuous sparse features, single-worker CSR validation
ran 1.30–36.13× faster than the public scikit-learn estimators in this
run. The multi-worker results include framework scheduling overhead.

| Workers | Native | Pure Go | External comparisons |
|---|---|---|---|
| 1 | [log](kl-p1.txt) | [log](klpurego-p1.txt) | [CSV](klext1.csv) |
| 12 | [log](kl-p12.txt) | [log](klpurego-p12.txt) | [CSV](klext12.csv) |

## Reproduction

Run at the repository root with the packages listed above and
threadpoolctl. The shared benchmark file uses only the prior APIs.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" b0ad5b711
cp classic/knn_csr_folds_workload_test.go "$tmp/prior/classic/"
for tag in '' purego; do
  (cd "$tmp/prior" && go test -tags="$tag" -c ./classic -o "$tmp/base$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  "$tmp/new$tag.test" -test.run '^TestKNNCSRMatchesDenseFolds$'
  for phase in base new; do
    mkdir "$tmp/$phase$tag"
    GOAI_SPARSE_FOLDS="$tmp/$phase$tag" "$tmp/$phase$tag.test" -test.run '^TestExportSparseFolds$'
    diff -qr "$tmp/base" "$tmp/$phase$tag"
  done
  for p in 1 12; do
    for phase in base new new base base new; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^Benchmark(SparseFolds|CSRFolds)$' -test.benchmem -test.benchtime 120ms
    done > "$tmp/kl$tag-p$p.txt"
  done
done
rm "$tmp/prior/classic/knn_csr_folds_workload_test.go"
git worktree remove "$tmp/prior"
for p in 1 12; do
  LOKY_MAX_CPU_COUNT=12 python3 internal/benchcompare/knn_csr_folds.py \
    "$tmp/new.test" --workers "$p" --rounds 5 > "$tmp/klext$p.csv"
done
```
