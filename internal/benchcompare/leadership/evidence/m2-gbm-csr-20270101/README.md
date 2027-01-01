# Compressed inputs for gradient boosting

Apple M2 Pro, Go 1.27.5 darwin/arm64, NumPy 2.5.1, SciPy 1.18.0,
scikit-learn 1.9.0 and LightGBM 4.7.0. See the [API examples](../../../../../classic/example_test.go).

## Method

Both gradient boosting estimators accept CSR training and query
rows. Store negative zeros explicitly to preserve signed ordering.
The exact builder routes implicit zeros as one group and checks the
stored entries for the chosen feature. The histogram builder compares
the default bin to the cut and overrides rows assigned to other bins.
At widths above 4096 it removes empty columns from histogram storage
while preserving column zero for ordered totals and keeping original
feature indices in the model.

A bounded binary classifier path builds two-bin codes directly from
the stored entries, with up to 8 MiB of codes. Fully stored rows
borrow dense views. Other paths use the sparse builders. Out-of-bag
rows in subsampled rounds use direct sparse tree traversal. Queries
can use the existing packed kernels on 32-row tiles up to 2048 features
or look up split columns in sorted sparse rows. The estimators retain
neither the input nor these temporary buffers.

## Paired Go measurements

The [fixtures](../../../../../classic/gbm_sparse_workload_test.go)
and settings match the [exact](../m2-gbm-sparse-20270101/README.md)
and [histogram](../m2-gbm-hist-sparse-20270101/README.md) runs.
Each case uses 12 rounds, learning rate 0.1 and seed 17. Depth is
three except for quantized at four. Histogram uses 255 requested
bins. Sample draws 65% of rows. Classification uses Newton leaves.

Times are median milliseconds for three interleaved samples targeting
100 ms each. Prior uses dense input at 61c2b0005. Dense and CSR use
the current implementation. Both formats are prepared before timing.
Dense includes the existing automatic compression when applicable.
CSR includes validation. The table shows native builds. Logs include
allocation traffic, excluding retained pool capacity.

| Mode | Case | Workers | Prior cls | Dense cls | CSR cls | Prior reg | Dense reg | CSR reg |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| exact | control | 1 | 5.72 | 5.77 | 6.04 | 5.51 | 5.62 | 5.82 |
| exact | flags | 1 | 6.18 | 6.33 | 5.65 | 5.77 | 5.80 | 1.91 |
| exact | narrow | 1 | 7.32 | 7.35 | 6.62 | 6.53 | 6.53 | 5.75 |
| exact | quantized | 1 | 10.26 | 10.20 | 9.81 | 5.33 | 5.27 | 5.14 |
| exact | sample | 1 | 4.33 | 4.12 | 4.20 | 4.11 | 4.03 | 4.10 |
| exact | topics | 1 | 8.78 | 8.95 | 7.76 | 9.30 | 9.42 | 8.21 |
| exact | wide | 1 | 4.89 | 4.95 | 3.59 | 4.26 | 4.18 | 3.33 |
| hist | control | 1 | 4.57 | 4.59 | 4.85 | 4.37 | 4.37 | 4.60 |
| hist | flags | 1 | 5.12 | 5.15 | 3.51 | 4.67 | 4.67 | 1.34 |
| hist | narrow | 1 | 4.51 | 4.57 | 4.29 | 3.40 | 3.46 | 3.09 |
| hist | quantized | 1 | 4.43 | 4.42 | 4.33 | 2.95 | 3.02 | 2.85 |
| hist | sample | 1 | 3.15 | 3.17 | 3.31 | 2.52 | 2.52 | 2.62 |
| hist | topics | 1 | 6.10 | 6.17 | 5.15 | 4.83 | 4.88 | 3.88 |
| hist | wide | 1 | 3.74 | 3.81 | 2.72 | 3.19 | 3.27 | 2.02 |
| exact | control | 12 | 4.29 | 4.33 | 4.41 | 4.09 | 4.11 | 4.16 |
| exact | flags | 12 | 4.43 | 4.44 | 3.93 | 4.39 | 4.39 | 1.95 |
| exact | narrow | 12 | 5.73 | 5.58 | 5.02 | 5.73 | 5.70 | 5.08 |
| exact | quantized | 12 | 9.56 | 9.69 | 9.18 | 5.03 | 5.07 | 4.88 |
| exact | sample | 12 | 3.47 | 3.40 | 3.62 | 3.67 | 3.81 | 3.82 |
| exact | topics | 12 | 6.84 | 6.65 | 6.05 | 8.05 | 8.00 | 7.30 |
| exact | wide | 12 | 4.31 | 4.19 | 3.13 | 3.91 | 3.88 | 3.17 |
| hist | control | 12 | 4.11 | 4.14 | 4.37 | 3.92 | 3.91 | 4.14 |
| hist | flags | 12 | 3.00 | 3.00 | 2.50 | 2.92 | 2.94 | 1.38 |
| hist | narrow | 12 | 2.96 | 3.00 | 2.72 | 2.60 | 2.64 | 2.33 |
| hist | quantized | 12 | 3.84 | 3.83 | 3.62 | 2.66 | 2.74 | 2.52 |
| hist | sample | 12 | 2.44 | 2.42 | 2.59 | 2.12 | 2.13 | 2.31 |
| hist | topics | 12 | 4.09 | 4.15 | 3.54 | 3.61 | 3.66 | 3.15 |
| hist | wide | 12 | 3.09 | 3.17 | 2.13 | 2.86 | 2.94 | 1.88 |

## External fit comparisons

The [driver](../../../gbm_sparse_compare.py) measures native GoAI CSR
again and compares preconverted scikit-learn CSC and LightGBM CSR.
Ratios divide the reference duration by GoAI duration. Above one
favors GoAI. The reference fits use float32 features, the same
training labels, round count, depth limit, learning rate, sampling
fraction and seed. GoAI uses float64 features. The two references
use different algorithms. scikit-learn uses exact gradient boosting
for both comparisons. LightGBM uses histogram splits for both. The
CSV files report held-out classification accuracy and regression R².
Library defaults, regularization and split selection can differ.

Go uses three samples targeting 120 ms and Python uses three timed
calls after warm-up. Worker limits apply to GOMAXPROCS and native
thread pools. Individual solvers can use fewer workers.

| Mode | Case | Workers | sklearn reg | LightGBM reg | sklearn cls | LightGBM cls |
|---|---|---:|---:|---:|---:|---:|

| exact | control | 1 | 19.31× | 1.97× | 19.21× | 1.93× |
| exact | flags | 1 | 4.44× | 2.93× | 1.41× | 1.03× |
| exact | narrow | 1 | 5.72× | 1.32× | 5.70× | 1.29× |
| exact | quantized | 1 | 3.62× | 1.74× | 1.82× | 0.76× |
| exact | sample | 1 | 3.86× | 1.86× | 4.04× | 1.93× |
| exact | topics | 1 | 6.30× | 1.70× | 5.58× | 1.90× |
| exact | wide | 1 | 5.35× | 6.45× | 6.32× | 5.91× |
| exact | control | 12 | 24.93× | 4.36× | 23.85× | 4.10× |
| exact | flags | 12 | 4.53× | 23.76× | 2.16× | 11.25× |
| exact | narrow | 12 | 6.65× | 5.45× | 6.47× | 5.01× |
| exact | quantized | 12 | 3.72× | 12.45× | 1.90× | 5.41× |
| exact | sample | 12 | 3.82× | 9.88× | 4.55× | 10.14× |
| exact | topics | 12 | 5.53× | 5.80× | 6.40× | 6.34× |
| exact | wide | 12 | 5.63× | 34.74× | 6.32× | 35.36× |
| hist | control | 1 | 24.86× | 2.52× | 24.08× | 2.41× |
| hist | flags | 1 | 6.68× | 4.40× | 2.44× | 1.76× |
| hist | narrow | 1 | 11.27× | 2.48× | 8.66× | 1.98× |
| hist | quantized | 1 | 6.40× | 3.00× | 4.13× | 1.85× |
| hist | sample | 1 | 5.62× | 2.77× | 5.02× | 2.36× |
| hist | topics | 1 | 10.65× | 3.64× | 8.18× | 2.77× |
| hist | wide | 1 | 8.90× | 9.32× | 7.33× | 7.36× |
| hist | control | 12 | 27.88× | 4.37× | 26.87× | 4.16× |
| hist | flags | 12 | 6.72× | 31.21× | 3.33× | 15.21× |
| hist | narrow | 12 | 14.73× | 10.78× | 13.49× | 9.36× |
| hist | quantized | 12 | 7.35× | 22.67× | 5.01× | 13.00× |
| hist | sample | 12 | 6.60× | 16.87× | 6.41× | 14.34× |
| hist | topics | 12 | 14.13× | 14.82× | 12.50× | 12.47× |
| hist | wide | 12 | 9.76× | 60.53× | 9.31× | 52.99× |

On wide, histogram regression at one worker reached R² 0.7925 in
GoAI, 0.7962 in scikit-learn and 0.7976 in LightGBM. At twelve
workers LightGBM took 113.53 ms compared with its 19.45 ms at one
worker. The larger twelve-worker ratio reflects that slowdown as
well as GoAI's timing. On quantized classification at one worker,
LightGBM was faster than exact GoAI.

## Scaling with empty columns

The [width benchmark](gcwidth.txt) spaces out the columns of the
2048-row wide regression fixture while keeping the stored values and
their ordering fixed. Times are one-worker native medians of three
150 ms samples. Memory is allocated bytes per fit, excluding the
prepared input and retained pools. It does not measure peak RSS.

| Columns | Exact ms | Exact bytes | Histogram ms | Histogram bytes |
|---:|---:|---:|---:|---:|
| 4096 | 3.44 | 815168 | 3.91 | 1747584 |
| 1000000 | 4.03 | 774144 | 2.69 | 1135408 |
| 10000000 | 4.10 | 774144 | 2.74 | 1135408 |

Changing the declared width from one million to ten million left
allocation traffic unchanged in both modes. Very wide inputs sort
stored entries directly and the histogram builder keeps populated
columns plus the first feature for ordered totals.

Both APIs matched the baseline exports byte for byte across seven
fixtures, two modes, two builds and two worker counts. Exports include
trees, per-round losses, regression predictions and class probabilities.
The compressed exporter also checks binary labels against dense queries.
The dense control and subsampled case can be faster with dense input.
With twelve native workers on sample, histogram regression took 2.13 ms
on dense rows and 2.31 ms on CSR. On wide the same times were 2.94 ms
and 1.88 ms respectively.

## Verification

The [tests](../../../../../classic/gbm_csr_test.go) cover empty queries,
zero estimators, fully populated binary columns, quantile boundaries,
invalid refits, signed zeros, small and large inputs, and query batches
that cross a 32-row tile. A separate ten-million-column test checks
predictions and loss histories against a three-column equivalent with
unchanged feature order.

| Build | Workers | Go samples | Exact scores | Histogram scores |
|---|---:|---|---|---|
| Native | 1 | [log](gc-1.txt) | [CSV](gc-exact-1.csv) | [CSV](gc-hist-1.csv) |
| Native | 12 | [log](gc-12.txt) | [CSV](gc-exact-12.csv) | [CSV](gc-hist-12.csv) |
| Pure Go | 1 | [log](gcpurego-1.txt) | — | — |
| Pure Go | 12 | [log](gcpurego-12.txt) | — | — |

## Reproduction

Run from the repository root with the Python dependencies above.
The comparison driver also imports XGBoost for the dense modes.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 61c2b0005
mkdir "$tmp/old-data" "$tmp/new-data"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./classic -o "$tmp/old$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  (cd classic && "$tmp/new$tag.test" -test.run 'GBMCSR|GBMHist|GBMSparse|ExampleGradientBoosting')
  for p in 1 12; do
    for kind in Boost Histogram; do
      GOAI_BOOST_SPARSE="$tmp/old-data" GOMAXPROCS=$p \
        "$tmp/old$tag.test" -test.run "^TestExportSparse$kind$"
      for api in Sparse CSR; do
        GOAI_BOOST_SPARSE="$tmp/new-data" GOMAXPROCS=$p \
          "$tmp/new$tag.test" -test.run "^TestExport$api$kind$"
        diff -qr "$tmp/old-data" "$tmp/new-data"
      done
    done
    for phase in old new new old old new; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^Benchmark(Sparse|CSR)(Boost|Histogram)$' -test.benchmem -test.benchtime 100ms
    done > "$tmp/gc$tag-$p.txt"
  done
done
GOMAXPROCS=1 "$tmp/new.test" -test.run '^$' -test.bench '^BenchmarkGBMCSRWidth$' \
  -test.benchmem -test.benchtime 150ms -test.count 3 > "$tmp/gcwidth.txt"
for kind in exact hist; do
  opt=''
  if [ "$kind" = hist ]; then opt=--histogram; fi
  for p in 1 12; do
    VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/gbm_sparse_compare.py \
      "$tmp/old.test" "$tmp/new.test" --workers "$p" --samples 3 --csr $opt > "$tmp/gc-$kind-$p.csv"
  done
done
git worktree remove "$tmp/base"
```
