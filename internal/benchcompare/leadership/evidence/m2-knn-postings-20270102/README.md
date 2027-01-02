# Filtering sparse k-NN candidates by distance bounds

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
NumPy 2.5.1 and SciPy 1.18.0. The workloads are the same
[held-out queries](../m2-knn-csr-20270101/README.md) and
[leave-one-out folds](../m2-knn-csr-folds-20270102/README.md)
as the prior sparse benchmarks.

## Search

The existing posting lists store the training rows containing each
column. An optional parallel array stores the corresponding values.
The filter uses the sum of the two squared norms minus twice the
inner product for squared Euclidean distance. For Manhattan distance
it uses the sum of the L1 norms minus twice the shared magnitude on
coordinates with matching signs.

The filter is limited to 32 entries in each input row and to posting
lists without column collisions. In either metric, the sum of the
absolute corrections is at most the sum of the two norms in exact
arithmetic. Each reduction has at most 64 contributions, so the
rounding allowance of 1e-10 times the uncorrected sum covers the
errors of both the estimate and the ordered merge, including
cancellation. An absolute allowance of 1e-280 covers subnormal terms.
A nonfinite bound sends the candidate to exact verification.

The k smallest upper bounds give a conservative cutoff. Euclidean
search also expands it to the square of the next representable
distance to preserve ties after taking square roots. The original
ordered merge checks every candidate whose lower bound can meet
the cutoff. Disjoint rows still use the existing norm heap.

The fit samples 32 rows to decide whether to build the optional index.
At least four sampled rows must have posting traffic no larger than
the training set and either k above 16 or no single feature holding
75% of their squared norm. The ordinary path handles very common
query features and dominant coordinates with a long enough posting
list. Sampling only selects the algorithm. It never removes candidates.

## Paired Go measurements

Timings in microseconds cover a complete batch. Each median uses
three interleaved samples targeting 120 ms per build. Ratios divide
prior (a014743aa) by new for the same operation. Pure compares purego
builds. All other columns use native ARM64. The last two columns
report median allocation traffic per call. Workers can retain pooled
scratch, so these numbers exclude some persistent memory.

- fit and predict use the classifier CSR API on separate training
  and query sets. Prediction excludes fit.
- cls and reg use LeaveOneOutCSR and include index construction.
- Inputs are already compressed in all measurements.

| Case | Operation | Workers | Prior | New | Ratio | Pure | Prior B/op | New B/op |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| local | fit | 1 | 89.1 | 89.0 | 1.00× | 0.99× | 367632 | 367680 |
| local | fit | 12 | 92.3 | 92.1 | 1.00× | 1.00× | 367643 | 367687 |
| local | predict | 1 | 271.6 | 265.5 | 1.02× | 1.04× | 2240 | 2240 |
| local | predict | 12 | 85.0 | 84.5 | 1.01× | 1.01× | 2339 | 2327 |
| taxi | fit | 1 | 89.9 | 95.1 | 0.94× | 0.99× | 367632 | 367680 |
| taxi | fit | 12 | 93.5 | 92.4 | 1.01× | 1.01× | 367632 | 367680 |
| taxi | predict | 1 | 488.5 | 497.2 | 0.98× | 1.02× | 2254 | 2254 |
| taxi | predict | 12 | 128.2 | 130.0 | 0.99× | 1.01× | 2329 | 2334 |
| wide | fit | 1 | 93.5 | 95.9 | 0.98× | 1.02× | 381200 | 381248 |
| wide | fit | 12 | 97.3 | 96.3 | 1.01× | 1.01× | 381201 | 381248 |
| wide | predict | 1 | 265.6 | 261.6 | 1.02× | 1.03× | 2240 | 2240 |
| wide | predict | 12 | 83.9 | 83.7 | 1.00× | 1.00× | 2329 | 2332 |
| wideL1 | fit | 1 | 94.1 | 94.9 | 0.99× | 1.02× | 381200 | 381248 |
| wideL1 | fit | 12 | 96.8 | 97.4 | 0.99× | 1.01× | 381200 | 381248 |
| wideL1 | predict | 1 | 344.4 | 339.2 | 1.02× | 1.02× | 2245 | 2245 |
| wideL1 | predict | 12 | 97.5 | 96.8 | 1.01× | 1.01× | 2338 | 2349 |
| many | fit | 1 | 176.8 | 177.6 | 1.00× | 1.00× | 731680 | 731728 |
| many | fit | 12 | 197.4 | 198.0 | 1.00× | 1.00× | 731680 | 731728 |
| many | predict | 1 | 1975.3 | 1954.1 | 1.01× | 1.01× | 4509 | 4509 |
| many | predict | 12 | 344.0 | 344.9 | 1.00× | 1.01× | 4795 | 4803 |
| scattered | fit | 1 | 81.7 | 100.1 | 0.82× | 0.83× | 323104 | 421456 |
| scattered | fit | 12 | 83.3 | 103.7 | 0.80× | 0.81× | 323104 | 421456 |
| scattered | predict | 1 | 2122.8 | 597.2 | 3.55× | 3.55× | 2356 | 2346 |
| scattered | predict | 12 | 365.1 | 146.8 | 2.49× | 2.43× | 2510 | 2807 |
| popular | fit | 1 | 103.3 | 103.9 | 0.99× | 1.02× | 421392 | 421440 |
| popular | fit | 12 | 107.8 | 107.5 | 1.00× | 1.00× | 421392 | 421441 |
| popular | predict | 1 | 303.1 | 297.5 | 1.02× | 1.04× | 2242 | 2242 |
| popular | predict | 12 | 99.7 | 99.2 | 1.01× | 1.01× | 2340 | 2340 |
| smallNorm | fit | 1 | 67.7 | 83.2 | 0.81× | 0.84× | 276752 | 366912 |
| smallNorm | fit | 12 | 70.9 | 87.2 | 0.81× | 0.81× | 276752 | 366913 |
| smallNorm | predict | 1 | 319.2 | 206.7 | 1.54× | 1.55× | 1727 | 1751 |
| smallNorm | predict | 12 | 94.9 | 74.5 | 1.27× | 1.28× | 1804 | 1932 |
| neighbors | fit | 1 | 44.7 | 54.8 | 0.82× | 0.81× | 186656 | 244048 |
| neighbors | fit | 12 | 47.5 | 58.2 | 0.82× | 0.83× | 186656 | 244048 |
| neighbors | predict | 1 | 1911.4 | 1162.3 | 1.64× | 1.63× | 1270 | 1342 |
| neighbors | predict | 12 | 331.9 | 244.6 | 1.36× | 1.38× | 1360 | 1574 |
| local | cls | 1 | 1359.4 | 1397.1 | 0.97× | 0.97× | 128529 | 128577 |
| local | cls | 12 | 357.3 | 356.9 | 1.00× | 1.02× | 130209 | 130615 |
| local | reg | 1 | 1344.9 | 1320.3 | 1.02× | 1.02× | 115983 | 116031 |
| local | reg | 12 | 345.5 | 342.9 | 1.01× | 1.02× | 117559 | 117857 |
| taxi | cls | 1 | 2203.3 | 2255.0 | 0.98× | 0.99× | 133178 | 133228 |
| taxi | cls | 12 | 466.4 | 467.0 | 1.00× | 1.02× | 134874 | 134728 |
| taxi | reg | 1 | 2178.1 | 2189.2 | 0.99× | 1.02× | 120590 | 120638 |
| taxi | reg | 12 | 453.7 | 449.7 | 1.01× | 1.01× | 121783 | 121893 |
| scattered | cls | 1 | 5102.1 | 2079.6 | 2.45× | 2.43× | 84090 | 133373 |
| scattered | cls | 12 | 831.9 | 458.0 | 1.82× | 1.78× | 85368 | 137263 |
| scattered | reg | 1 | 5111.9 | 2019.1 | 2.53× | 2.52× | 75533 | 124735 |
| scattered | reg | 12 | 859.7 | 447.2 | 1.92× | 1.81× | 76400 | 129774 |
| onehot | cls | 1 | 196.6 | 207.1 | 0.95× | 1.00× | 123621 | 123670 |
| onehot | cls | 12 | 129.0 | 128.9 | 1.00× | 0.99× | 127668 | 128114 |
| onehot | reg | 1 | 179.9 | 187.3 | 0.96× | 1.00× | 107021 | 107069 |
| onehot | reg | 12 | 116.4 | 117.0 | 0.99× | 1.00× | 110488 | 110452 |
| sets | cls | 1 | 1557.1 | 1623.6 | 0.96× | 1.01× | 183203 | 183260 |
| sets | cls | 12 | 404.5 | 399.9 | 1.01× | 1.02× | 186404 | 187187 |
| sets | reg | 1 | 1505.5 | 1538.4 | 0.98× | 1.00× | 166416 | 166464 |
| sets | reg | 12 | 384.5 | 384.1 | 1.00× | 1.01× | 169182 | 169392 |
| mixed | cls | 1 | 3683.2 | 3787.0 | 0.97× | 1.00× | 166507 | 166555 |
| mixed | cls | 12 | 810.0 | 797.3 | 1.02× | 1.01× | 169143 | 168890 |
| mixed | reg | 1 | 3623.7 | 3724.0 | 0.97× | 1.00× | 149266 | 149314 |
| mixed | reg | 12 | 788.4 | 782.0 | 1.01× | 1.01× | 150747 | 149438 |
| copies | cls | 1 | 124.0 | 128.8 | 0.96× | 0.99× | 87507 | 87555 |
| copies | cls | 12 | 97.1 | 97.3 | 1.00× | 0.99× | 88899 | 88915 |
| copies | reg | 1 | 95.1 | 95.4 | 1.00× | 1.00× | 70923 | 70971 |
| copies | reg | 12 | 75.5 | 77.0 | 0.98× | 0.98× | 71861 | 71986 |

## External controls

The [prediction driver](../../../knn_sparse_compare.py) measures
GoAI independently over five 100 ms samples. The [validation driver](../../../knn_csr_folds.py)
uses five 120 ms samples. Python times are medians of five calls
after warm-up. Worker settings control GOMAXPROCS, native thread
pools and estimator n_jobs. Actual parallelism may vary.

Predict uses fitted classifiers. The validation columns compare
index construction and all held-out predictions with scikit-learn
brute-force fit and predict(None). The validation table covers the
three continuous workloads. The CSVs also include binary controls
with [different tied-neighbor behavior](../m2-knn-csr-folds-20270102/README.md).
Times are microseconds. Ratios divide scikit-learn time by GoAI time.

| Case | Operation | Workers | GoAI | scikit-learn | Ratio |
|---|---|---:|---:|---:|---:|
| local | predict | 1 | 273.7 | 4031.2 | 14.73× |
| many | predict | 1 | 2009.2 | 14675.6 | 7.30× |
| neighbors | predict | 1 | 1190.0 | 5136.3 | 4.32× |
| popular | predict | 1 | 306.1 | 4327.0 | 14.13× |
| scattered | predict | 1 | 610.8 | 2684.7 | 4.40× |
| smallNorm | predict | 1 | 210.8 | 1664.4 | 7.90× |
| taxi | predict | 1 | 490.6 | 18598.0 | 37.91× |
| wide | predict | 1 | 267.0 | 3740.6 | 14.01× |
| wideL1 | predict | 1 | 351.7 | 18167.3 | 51.66× |
| local | cls | 1 | 1437.8 | 15572.9 | 10.83× |
| local | reg | 1 | 1356.5 | 15028.6 | 11.08× |
| scattered | cls | 1 | 2123.9 | 7232.5 | 3.41× |
| scattered | reg | 1 | 2061.3 | 6880.2 | 3.34× |
| taxi | cls | 1 | 2307.2 | 81644.0 | 35.39× |
| taxi | reg | 1 | 2213.0 | 81136.1 | 36.66× |
| local | predict | 12 | 84.7 | 16168.3 | 190.83× |
| many | predict | 12 | 333.2 | 26475.3 | 79.46× |
| neighbors | predict | 12 | 247.0 | 5165.3 | 20.91× |
| popular | predict | 12 | 99.4 | 19825.8 | 199.38× |
| scattered | predict | 12 | 147.1 | 15507.8 | 105.44× |
| smallNorm | predict | 12 | 73.9 | 13602.3 | 184.09× |
| taxi | predict | 12 | 126.7 | 18145.8 | 143.20× |
| wide | predict | 12 | 83.8 | 16284.2 | 194.24× |
| wideL1 | predict | 12 | 100.1 | 17775.5 | 177.63× |
| local | cls | 12 | 355.0 | 27121.9 | 76.40× |
| local | reg | 12 | 344.9 | 26508.1 | 76.87× |
| scattered | cls | 12 | 467.0 | 19450.3 | 41.65× |
| scattered | reg | 12 | 453.5 | 19053.7 | 42.01× |
| taxi | cls | 12 | 465.3 | 19739.4 | 42.42× |
| taxi | reg | 12 | 457.7 | 19214.0 | 41.98× |

## Tradeoffs

For scattered prediction at one worker, the median fell from 2.12 ms
to 0.60 ms. Building the index took 100.1 µs compared with 81.7 µs
previously and allocated 98,352 additional bytes. Each selected index
stores one extra float64 per training row and per stored entry, and
each active worker can use a float64 per row plus the touched IDs.
Small query batches may not recover the extra setup cost. The smallNorm
and neighbors cases also spent about 23% more time in single-worker
fit. They gained 1.54× and 1.64× respectively in prediction.

The external ratios reflect end-to-end library calls on these fixtures.
For example, increasing the worker setting from one to twelve raised
scikit-learn's scattered prediction time from 2.68 ms to 15.51 ms.
Use the single-worker numbers when comparing without parallel
scheduling overhead.

## Verification

The previous and new builds produced identical byte exports in
native and purego modes for nine prediction and seven validation
fixtures. The [tests](../../../../../classic/knn_csr_bound_test.go)
compare exact neighbor indices and distances against exhaustive
search, exercise cancellation, ties, extreme magnitudes, stamp
rollover and changes of query width, and check posting order and
the number of candidates sent to verification.

| Workers | Native | Pure Go | Prediction | Validation |
|---|---|---|---|---|
| 1 | [log](kp-p1.txt) | [log](kppurego-p1.txt) | [CSV](kpext1.csv) | [CSV](kpfolds1.csv) |
| 12 | [log](kp-p12.txt) | [log](kppurego-p12.txt) | [CSV](kpext12.csv) | [CSV](kpfolds12.csv) |

## Reproduction

Run at the repository root with the Python packages above and
threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" a014743aa
for tag in '' purego; do
  (cd "$tmp/prior" && go test -tags="$tag" -c ./classic -o "$tmp/base$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  "$tmp/new$tag.test" -test.run '^TestKNNCSRBound'
  for phase in base new; do
    dir="$tmp/$phase$tag"
    mkdir -p "$dir/folds"
    GOAI_KNN_SPARSE="$dir" GOAI_SPARSE_FOLDS="$dir/folds" "$dir.test" \
      -test.run '^Test(ExportCSRNeighbors|KNNCSRMatchesDenseFolds|ExportSparseFolds)$'
    diff -qr "$tmp/base" "$dir"
  done
  for p in 1 12; do
    for phase in base new new base base new; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^Benchmark(CSRNeighbors|CSRFolds)$' -test.benchmem -test.benchtime 120ms
    done > "$tmp/kp$tag-p$p.txt"
  done
done
git worktree remove "$tmp/prior"
export LOKY_MAX_CPU_COUNT=12
for p in 1 12; do
  python3 internal/benchcompare/knn_sparse_compare.py "$tmp/new.test" \
    --workers "$p" --rounds 5 > "$tmp/kpext$p.csv"
  python3 internal/benchcompare/knn_csr_folds.py "$tmp/new.test" \
    --workers "$p" --rounds 5 > "$tmp/kpfolds$p.csv"
done
```
