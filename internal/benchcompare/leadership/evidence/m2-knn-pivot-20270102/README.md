# Short sparse k-NN distances and Manhattan pruning

Apple M2 Pro, darwin/arm64, Go 1.27.5, scikit-learn 1.9.0,
NumPy 2.5.1 and SciPy 1.18.0. Inputs are unchanged from the
[posting-list study](../m2-knn-postings-20270102/README.md)
and [batch study](../m2-knn-batch-20270102/README.md).

One-worker native prediction on local, taxi and csrClasses beat
both earlier revisions. In the batch suite these three cases were
1.31×, 2.32× and 1.24× faster than base. In the separate external
comparison the nine unique-query cases were 4.42–92.12× faster
than sklearn with one worker. These results exclude index construction.

## Search

For two nonempty rows with at most eight entries each and the same
leading column, the first distance term needs no index comparison.
The remaining streams advance with conditional selection on ARM64
or integer masks in portable Go. Equal columns advance both cursors.
The kernel sums terms in ascending feature order. It finishes these
short rows even if the partial sum exceeds the current cutoff.
Other rows retain early termination in the ordinary merge.

For Manhattan distance, fit records the maximum first column and
minimum absolute first value over training rows. Empty rows set
the minimum to zero. A search can use this extra bound after visiting
the complete posting list for the first query column. Every unvisited
row lacks that column, including when postings are folded. If the
second query column is beyond the maximum first training column,
or if there is no second query column, every nonempty unvisited row
also has a leading coordinate missing from the query.

These two unmatched magnitudes lower-bound the distance. Intervening
terms are nonnegative and floating-point addition is monotone. The
search stops only if the bound strictly exceeds the cutoff, preserving
equal distances that could win by training index. The index adds two
scalar fields. Native fit allocation increased by 32 bytes in the
one-worker runs.

## Paired Go measurements

Prior is 9773797b7 before CSR grouping, with the batch benchmark file
added. Base is d76857b7f with grouping. New keeps grouping and updates
distance search. Times are median microseconds per batch at the indicated
GOMAXPROCS. Each build has three interleaved 120 ms samples. The first
two ratios divide the indicated native time by new native time. Pure is
base divided by new on purego. The last columns measure native bytes
allocated per call and exclude retained worker scratch.

### Unique query fixtures

Fit builds the classifier index. Predict measures the original
allocating PredictCSR API, excluding fit.


| Case | Operation | Workers | Prior | Base | New | Prior / new | Base / new | Pure | Base B | New B |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|

| local | fit | 1 | 101.5 | 104.8 | 99.3 | 1.02× | 1.05× | 0.98× | 367680 | 367712 |
| local | predict | 1 | 286.5 | 293.0 | 215.0 | 1.33× | 1.36× | 1.12× | 2306 | 2301 |
| taxi | fit | 1 | 99.6 | 104.3 | 102.5 | 0.97× | 1.02× | 0.99× | 367680 | 367712 |
| taxi | predict | 1 | 508.8 | 515.5 | 219.3 | 2.32× | 2.35× | 1.97× | 2319 | 2301 |
| wide | fit | 1 | 108.2 | 108.5 | 104.2 | 1.04× | 1.04× | 0.99× | 381248 | 381280 |
| wide | predict | 1 | 283.1 | 289.3 | 203.2 | 1.39× | 1.42× | 1.13× | 2306 | 2301 |
| wideL1 | fit | 1 | 106.3 | 108.1 | 102.7 | 1.04× | 1.05× | 0.98× | 381248 | 381280 |
| wideL1 | predict | 1 | 363.6 | 367.4 | 205.0 | 1.77× | 1.79× | 1.45× | 2310 | 2300 |
| many | fit | 1 | 197.6 | 189.6 | 191.3 | 1.03× | 0.99× | 0.97× | 731728 | 731760 |
| many | predict | 1 | 2086.4 | 2112.2 | 1641.9 | 1.27× | 1.29× | 1.03× | 4591 | 4555 |
| scattered | fit | 1 | 106.0 | 107.4 | 101.9 | 1.04× | 1.05× | 0.98× | 421456 | 421488 |
| scattered | predict | 1 | 636.2 | 635.6 | 637.7 | 1.00× | 1.00× | 0.95× | 2418 | 2418 |
| popular | fit | 1 | 114.6 | 114.7 | 114.1 | 1.00× | 1.01× | 0.99× | 421440 | 421472 |
| popular | predict | 1 | 321.1 | 328.8 | 231.9 | 1.38× | 1.42× | 1.12× | 2308 | 2302 |
| smallNorm | fit | 1 | 95.5 | 88.8 | 90.3 | 1.06× | 0.98× | 0.96× | 366912 | 366944 |
| smallNorm | predict | 1 | 222.5 | 222.4 | 198.4 | 1.12× | 1.12× | 1.05× | 1819 | 1816 |
| neighbors | fit | 1 | 62.8 | 60.7 | 61.2 | 1.03× | 0.99× | 0.96× | 244048 | 244080 |
| neighbors | predict | 1 | 1261.3 | 1286.6 | 1260.1 | 1.00× | 1.02× | 0.99× | 1438 | 1438 |
| local | fit | 12 | 102.3 | 104.2 | 99.6 | 1.03× | 1.05× | 1.00× | 367680 | 367712 |
| local | predict | 12 | 87.1 | 86.9 | 71.2 | 1.22× | 1.22× | 1.05× | 2390 | 2377 |
| taxi | fit | 12 | 102.4 | 100.0 | 103.5 | 0.99× | 0.97× | 0.98× | 367680 | 367712 |
| taxi | predict | 12 | 134.6 | 132.6 | 70.5 | 1.91× | 1.88× | 1.74× | 2389 | 2376 |
| wide | fit | 12 | 104.3 | 102.6 | 101.2 | 1.03× | 1.01× | 1.01× | 381248 | 381280 |
| wide | predict | 12 | 87.4 | 86.3 | 70.4 | 1.24× | 1.22× | 1.09× | 2404 | 2384 |
| wideL1 | fit | 12 | 99.2 | 97.9 | 101.4 | 0.98× | 0.97× | 0.99× | 381248 | 381280 |
| wideL1 | predict | 12 | 101.1 | 101.1 | 70.0 | 1.44× | 1.44× | 1.37× | 2418 | 2379 |
| many | fit | 12 | 200.8 | 201.7 | 202.5 | 0.99× | 1.00× | 1.03× | 731728 | 731760 |
| many | predict | 12 | 374.2 | 353.4 | 285.4 | 1.31× | 1.24× | 1.05× | 4860 | 4929 |
| scattered | fit | 12 | 105.8 | 105.9 | 109.5 | 0.97× | 0.97× | 1.01× | 421456 | 421488 |
| scattered | predict | 12 | 160.6 | 157.9 | 148.0 | 1.09× | 1.07× | 1.06× | 2982 | 2882 |
| popular | fit | 12 | 112.3 | 112.3 | 115.2 | 0.97× | 0.97× | 0.98× | 421440 | 421472 |
| popular | predict | 12 | 102.5 | 103.2 | 88.4 | 1.16× | 1.17× | 1.07× | 2408 | 2387 |
| smallNorm | fit | 12 | 91.2 | 88.8 | 89.2 | 1.02× | 1.00× | 1.00× | 366912 | 366944 |
| smallNorm | predict | 12 | 75.8 | 76.1 | 67.2 | 1.13× | 1.13× | 1.06× | 2038 | 2002 |
| neighbors | fit | 12 | 63.4 | 59.1 | 62.0 | 1.02× | 0.95× | 0.97× | 244048 | 244080 |
| neighbors | predict | 12 | 256.8 | 257.6 | 248.0 | 1.04× | 1.04× | 1.02× | 1658 | 1638 |

### Batch fixtures

Labels, proba and reg are separate calls to PredictCSR,
PredictProbaCSR and the regressor's PredictCSR. Local and taxi
repeat two of the unique workloads as independent measurements.
The 4,096-class case uses a separate label per training row.
Scatter, repeatedL1 and partial have 64, 32 and 512 distinct queries
respectively in a shuffled batch of 1,024.


| Case | Operation | Workers | Prior | Base | New | Prior / new | Base / new | Pure | Base B | New B |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|

| local | labels | 1 | 305.3 | 297.3 | 227.3 | 1.34× | 1.31× | 1.12× | 2306 | 2302 |
| local | proba | 1 | 291.3 | 282.1 | 215.4 | 1.35× | 1.31× | 1.09× | 17008 | 17008 |
| local | reg | 1 | 285.9 | 282.7 | 211.4 | 1.35× | 1.34× | 1.09× | 2256 | 2256 |
| taxi | labels | 1 | 523.5 | 528.9 | 228.4 | 2.29× | 2.32× | 1.94× | 2320 | 2302 |
| taxi | proba | 1 | 524.6 | 510.3 | 218.4 | 2.40× | 2.34× | 2.01× | 17008 | 17008 |
| taxi | reg | 1 | 509.2 | 508.2 | 207.6 | 2.45× | 2.45× | 2.05× | 2256 | 2256 |
| scatter | labels | 1 | 2151.2 | 168.0 | 170.4 | 12.62× | 0.99× | 1.00× | 8505 | 8506 |
| scatter | proba | 1 | 2195.8 | 173.1 | 171.1 | 12.83× | 1.01× | 1.00× | 84849 | 84849 |
| scatter | reg | 1 | 2104.3 | 163.3 | 167.7 | 12.55× | 0.97× | 0.98× | 8400 | 8400 |
| repeatedL1 | labels | 1 | 1249.3 | 69.4 | 42.6 | 29.34× | 1.63× | 1.45× | 8452 | 8444 |
| repeatedL1 | proba | 1 | 1164.4 | 75.3 | 50.1 | 23.24× | 1.50× | 1.33× | 68466 | 68465 |
| repeatedL1 | reg | 1 | 1161.1 | 67.2 | 40.8 | 28.47× | 1.65× | 1.38× | 8400 | 8400 |
| partial | labels | 1 | 1301.9 | 692.1 | 527.4 | 2.47× | 1.31× | 1.11× | 8636 | 8585 |
| partial | proba | 1 | 1352.0 | 704.6 | 534.2 | 2.53× | 1.32× | 1.07× | 68466 | 68467 |
| partial | reg | 1 | 1289.1 | 657.4 | 514.7 | 2.50× | 1.28× | 1.08× | 8401 | 8401 |
| csrClasses | labels | 1 | 557.0 | 555.5 | 446.7 | 1.25× | 1.24× | 1.06× | 2354 | 2341 |
| csrClasses | proba | 1 | 2018.7 | 742.8 | 593.7 | 3.40× | 1.25× | 1.04× | 8395512 | 8395494 |
| csrClasses | reg | 1 | 570.8 | 545.4 | 431.2 | 1.32× | 1.26× | 1.05× | 2256 | 2256 |
| local | labels | 12 | 85.4 | 86.2 | 71.0 | 1.20× | 1.21× | 1.06× | 2357 | 2347 |
| local | proba | 12 | 88.9 | 88.5 | 72.5 | 1.23× | 1.22× | 1.06× | 17220 | 17175 |
| local | reg | 12 | 85.8 | 86.2 | 70.1 | 1.22× | 1.23× | 1.05× | 2288 | 2281 |
| taxi | labels | 12 | 136.1 | 132.2 | 70.9 | 1.92× | 1.86× | 1.68× | 2387 | 2340 |
| taxi | proba | 12 | 138.5 | 134.4 | 72.4 | 1.91× | 1.86× | 1.72× | 17241 | 17191 |
| taxi | reg | 12 | 136.0 | 132.1 | 69.0 | 1.97× | 1.92× | 1.70× | 2274 | 2277 |
| scatter | labels | 12 | 400.5 | 90.2 | 89.4 | 4.48× | 1.01× | 1.02× | 8791 | 8698 |
| scatter | proba | 12 | 421.3 | 97.3 | 95.5 | 4.41× | 1.02× | 1.02× | 85856 | 85828 |
| scatter | reg | 12 | 418.0 | 80.5 | 88.0 | 4.75× | 0.92× | 1.02× | 8585 | 8601 |
| repeatedL1 | labels | 12 | 260.3 | 68.9 | 40.8 | 6.37× | 1.69× | 1.52× | 8458 | 8449 |
| repeatedL1 | proba | 12 | 266.4 | 72.8 | 45.3 | 5.88× | 1.61× | 1.48× | 68573 | 68571 |
| repeatedL1 | reg | 12 | 255.5 | 66.9 | 38.9 | 6.57× | 1.72× | 1.44× | 8429 | 8427 |
| partial | labels | 12 | 277.6 | 194.7 | 158.6 | 1.75× | 1.23× | 1.08× | 8618 | 8663 |
| partial | proba | 12 | 285.4 | 204.1 | 165.5 | 1.73× | 1.23× | 1.09× | 68925 | 69076 |
| partial | reg | 12 | 276.5 | 198.2 | 156.3 | 1.77× | 1.27× | 1.08× | 8488 | 8566 |
| csrClasses | labels | 12 | 140.4 | 135.5 | 106.5 | 1.32× | 1.27× | 1.09× | 2466 | 2432 |
| csrClasses | proba | 12 | 531.6 | 300.2 | 285.0 | 1.87× | 1.05× | 1.04× | 8430156 | 8430752 |
| csrClasses | reg | 12 | 143.8 | 139.2 | 107.3 | 1.34× | 1.30× | 1.03× | 2338 | 2324 |

## External comparison

The [external driver](../../../knn_sparse_compare.py) measures
independent medians from three 100 ms Go runs and three warmed
scikit-learn calls. Both use preconverted CSR inputs. Scikit-learn
uses its brute-force sparse classifier. Ratios divide sklearn time
by GoAI time. Timings are microseconds. The worker setting limits
GOMAXPROCS, n_jobs and native thread pools. Parallel dispatch overhead
can dominate sklearn timing on these short batches.

| Case | Workers | Go fit | sklearn fit | Ratio | Go predict | sklearn predict | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|

| local | 1 | 96.4 | 290.7 | 3.02× | 207.3 | 4293.0 | 20.71× |
| many | 1 | 189.4 | 310.5 | 1.64× | 1658.1 | 15540.5 | 9.37× |
| neighbors | 1 | 60.2 | 223.3 | 3.71× | 1238.4 | 5474.6 | 4.42× |
| popular | 1 | 111.5 | 259.2 | 2.32× | 227.1 | 4473.6 | 19.70× |
| scattered | 1 | 104.5 | 242.3 | 2.32× | 636.1 | 2959.2 | 4.65× |
| smallNorm | 1 | 88.9 | 242.1 | 2.72× | 187.7 | 1708.3 | 9.10× |
| taxi | 1 | 98.3 | 247.0 | 2.51× | 207.1 | 19080.8 | 92.12× |
| wide | 1 | 103.5 | 250.8 | 2.42× | 204.2 | 3824.8 | 18.73× |
| wideL1 | 1 | 102.8 | 235.7 | 2.29× | 208.5 | 18632.0 | 89.38× |
| local | 12 | 105.2 | 295.0 | 2.80× | 72.9 | 16222.5 | 222.45× |
| many | 12 | 219.4 | 357.0 | 1.63× | 326.2 | 26585.8 | 81.50× |
| neighbors | 12 | 63.4 | 248.4 | 3.92× | 265.4 | 5940.1 | 22.38× |
| popular | 12 | 115.6 | 272.3 | 2.36× | 88.8 | 19821.2 | 223.20× |
| scattered | 12 | 112.4 | 300.6 | 2.67× | 167.8 | 14991.8 | 89.32× |
| smallNorm | 12 | 94.2 | 261.4 | 2.77× | 69.4 | 13322.2 | 191.92× |
| taxi | 12 | 106.8 | 278.5 | 2.61× | 72.8 | 21162.4 | 290.80× |
| wide | 12 | 108.8 | 285.8 | 2.63× | 72.2 | 15250.0 | 211.08× |
| wideL1 | 12 | 111.5 | 284.7 | 2.55× | 72.7 | 20670.7 | 284.35× |

## Additional checks

A short twelve-worker scatter regression sample was slower at 88.0 µs
versus 80.5 µs. A [reversed-order repeat](repeat.txt) with three 500 ms
samples per build measured 86.9 µs versus 87.8 µs. The portable
one-worker scattered prediction control measured 0.95×. Small differences
vary with scheduling and load.

For the synthetic repeatedL1 case the [batch driver](../../../knn_batch_compare.py)
measures combined labels and probabilities with fresh output buffers.
Only 32 of 1,024 shuffled rows are distinct. Known groups gives sklearn
the distinct rows and expansion map before timing. These results are
specific to repeated queries. Both languages use nine samples, with
a 300 ms target in Go. Times are median microseconds.

| Workers | GoAI | sklearn | Ratio | Known groups | Known groups / GoAI |
|---|---:|---:|---:|---:|---:|
| 1 | [45.44](fresh1.txt) | [69849.92](check1.csv) | 1537.09× | 2472.67 | 54.41× |
| 12 | [45.32](fresh12.txt) | [18190.33](check12.csv) | 401.34× | 2439.29 | 53.82× |

## Verification

The [short merge tests](../../../../../classic/knn_short_test.go)
compare exact float64 bits against the ordered CSR merge for lengths
one through eight, including large indices, signed zeros, subnormal
values and overflow. Separate ranking tests exercise an equal cutoff,
an empty training row, an overlapping second column, a non-leading
pivot and intervening terms.

Exports cover nine sparse classifiers, ten batch fixtures and seven
fold fixtures. They include classification, probabilities, regression
and leave-one-out results. Both worker counts use byte comparisons
across the three native revisions and between base and new portable
Go. The external driver checks all nine unique-query label arrays
exactly.

## Reproduction

The measurements used a Go overlay for the prior revision. The
following equivalent commands use separate source trees. Run from
the repository root with the Python dependencies above.

```sh
set -eu
d=$(mktemp -d)
mkdir "$d/prior" "$d/base"
git archive 9773797b7 | tar -xf - -C "$d/prior"
git archive d76857b7f | tar -xf - -C "$d/base"
cp classic/knn_batch_workload_test.go "$d/prior/classic/"
(cd "$d/prior" && go test -c ./classic -o "$d/prior.test")
for tag in '' purego; do
  (cd "$d/base" && go test -tags="$tag" -c ./classic -o "$d/base$tag.test")
  go test -tags="$tag" -c ./classic -o "$d/new$tag.test"
  for p in 1 12; do
    export GOMAXPROCS=$p VECLIB_MAXIMUM_THREADS=$p
    for phase in base new prior; do
      if [ "$phase" = prior ] && [ -n "$tag" ]; then continue; fi
      dest="$d/$phase-out"
      mkdir -p "$dest/batch" "$dest/sparse" "$dest/fold"
      GOAI_KNN_BATCH="$dest/batch" GOAI_SPARSE_FOLDS="$dest/fold" GOAI_KNN_SPARSE="$dest/sparse" \
        "$d/$phase$tag.test" -test.run '^TestExport(KNNBatch|CSRNeighbors|SparseFolds)$'
    done
    diff -qr "$d/base-out" "$d/new-out"
    phases='base new new base base new'
    if [ -z "$tag" ]; then
      diff -qr "$d/base-out" "$d/prior-out"
      python3 internal/benchcompare/knn_sparse_compare.py "$d/new.test" --workers "$p" > "$d/ext$p.csv"
      phases='prior base new new prior base base new prior'
    fi
    for phase in $phases; do
      echo "$phase"
      "$d/$phase$tag.test" -test.run '^$' -test.benchmem -test.benchtime 120ms \
        -test.bench '^Benchmark(CSRNeighbors|KNNBatch)$/^(local|taxi|wide|wideL1|many|popular|smallNorm|neighbors|scattered|csrClasses|partial|scatter|repeatedL1)$/^(fit|predict|labels|reg|proba)$'
    done > "$d/kp$tag-p$p.txt"
  done
done
for phase in new base base new new base; do
  echo "$phase"
  GOMAXPROCS=12 "$d/$phase.test" -test.run '^$' -test.bench '^BenchmarkKNNBatch$/scatter/reg$' \
    -test.benchmem -test.benchtime 500ms
done
mkdir "$d/recheck"
cp "$d/new-out/batch/repeatedL1.bin" "$d/recheck/"
for p in 1 12; do
  GOMAXPROCS=$p "$d/new.test" -test.run '^$' -test.bench '^BenchmarkKNNCombinedFresh$/repeatedL1$' \
    -test.count 9 -test.benchtime 300ms -test.benchmem
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/knn_batch_compare.py "$d/recheck" --workers "$p" --rounds 9
done
```
