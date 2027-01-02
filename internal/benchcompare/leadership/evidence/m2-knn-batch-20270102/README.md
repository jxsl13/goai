# k-nearest neighbors with shared searches and sparse votes

Apple M2 Pro, darwin/arm64, Go 1.27.5, scikit-learn 1.9.0,
NumPy 2.5.1 and SciPy 1.18.0. All cases use float64 features and
uniform weights. Fitting and conversion to CSR are outside timing.

With one worker, the existing sparse label method improved by
12.27× on scatter and 16.70× on repeatedL1. The longer repeat
measured 12.55× and 16.90× respectively. Some unique-query calls
were slower, including about 6% for csrClasses labels in the longer
repeat. Dense probability output with 4,096 classes improved 5.75×
in that repeat.

For repeatedL1 the one-worker combined call with fresh outputs took
67.0 µs versus 69.8 ms for sklearn. The ratio of 1,042× reflects
a synthetic batch of 1,024 queries with just 32 distinct rows.
Giving sklearn the groups in advance reduced its time to 2.33 ms,
about 35× the GoAI time. Neither ratio generalizes to unique batches.

## Workloads

The [fixture generator](../../../../../classic/knn_batch_workload_test.go)
uses existing dense and sparse data generators. Repeated batches
copy and shuffle a fixed number of distinct rows. The two 4,096-class
stress tests deliberately give each training row its own class.
Scikit-learn warns that such labels could represent a regression task.
These cases measure output cost and carry no accuracy claim.

| Case | Format | Train | Features | k | Metric | Classes | Queries | Distinct |
|---|---|---:|---:|---:|---|---:|---:|---:|
| dense | dense | 4096 | 20 | 5 | L2 | 3 | 512 | 512 |
| plane | dense | 8192 | 2 | 7 | L1 | 7 | 512 | 512 |
| classes | dense | 4096 | 2 | 7 | L2 | 4096 | 256 | 256 |
| repeat | dense | 4096 | 20 | 5 | L2 | 3 | 512 | 32 |
| local | CSR | 2048 | 256 | 5 | L2 | 5 | 256 | 256 |
| taxi | CSR | 2048 | 256 | 7 | L1 | 5 | 256 | 256 |
| scatter | CSR | 2048 | 512 | 5 | L2 | 7 | 1024 | 64 |
| repeatedL1 | CSR | 2048 | 256 | 7 | L1 | 5 | 1024 | 32 |
| partial | CSR | 2048 | 256 | 7 | L2 | 5 | 1024 | 512 |
| csrClasses | CSR | 4096 | 256 | 7 | L2 | 4096 | 256 | 256 |

## Implementation

EvaluateInto and EvaluateCSRInto return optional flat vote shares
and labels from one search per query. Labels use the original vote
sums before normalization. At 128 or more classes with at most 16
neighbors, normalization visits occupied classes in sorted order.
A caller-owned row is cleared before use.

For CSR batches of 128 through 1,048,576 queries, a sample of up to
48 adjacent pairs tests whether grouping is worthwhile. Three confirmed
matches trigger grouping. Two endpoint values, their column indices
and row length select candidate slots. A match requires every stored
column and value bit to agree. Four probes bound collision work.
If more than three quarters of rows require their own searches, the
batch goes through the ordinary path. The probe adds overhead for
unique inputs. Leave-one-out search keeps every row independent.

## Paired Go timings

Prior and current separate calls request labels and then probabilities.
Both uses the new API with preallocated outputs. Times are median
microseconds per batch from three interleaved 100 ms samples. Ratios
divide separate time by Both. Pure compares previous portable Go
with portable Both. Other columns use native ARM64. Bytes per call
exclude caller buffers and any retained worker or grouping storage.

| Case | Workers | Prior | Current | Both | Prior / both | Current / both | Pure | Prior B | Both B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|

| classes | 1 | 1592.4 | 380.7 | 156.2 | 10.19× | 2.44× | 10.69× | 8397510 | 144 |
| classes | 12 | 724.3 | 276.5 | 73.1 | 9.90× | 3.78× | 7.35× | 8399872 | 165 |
| csrClasses | 1 | 2462.3 | 1237.1 | 593.0 | 4.15× | 2.09× | 4.05× | 8397615 | 325 |
| csrClasses | 12 | 696.6 | 496.2 | 161.0 | 4.33× | 3.08× | 5.42× | 8429887 | 513 |
| dense | 1 | 2216.0 | 2215.8 | 1101.2 | 2.01× | 2.01× | 2.01× | 30210 | 644 |
| dense | 12 | 531.9 | 504.6 | 237.6 | 2.24× | 2.12× | 1.91× | 37820 | 1676 |
| local | 1 | 553.4 | 564.2 | 278.5 | 1.99× | 2.03× | 1.98× | 19200 | 260 |
| local | 12 | 245.0 | 174.5 | 85.3 | 2.87× | 2.05× | 2.01× | 19515 | 313 |
| partial | 1 | 2565.3 | 1346.1 | 656.7 | 3.91× | 2.05× | 3.89× | 76803 | 469 |
| partial | 12 | 574.2 | 425.0 | 196.8 | 2.92× | 2.16× | 2.75× | 77525 | 479 |
| plane | 1 | 458.8 | 463.7 | 241.1 | 1.90× | 1.92× | 1.93× | 46595 | 144 |
| plane | 12 | 159.9 | 160.3 | 76.4 | 2.09× | 2.10× | 2.08× | 46763 | 161 |
| repeat | 1 | 148.8 | 149.0 | 71.7 | 2.08× | 2.08× | 2.03× | 30211 | 179 |
| repeat | 12 | 152.3 | 149.6 | 72.7 | 2.10× | 2.06× | 1.95× | 30508 | 182 |
| repeatedL1 | 1 | 2237.5 | 131.5 | 67.9 | 32.94× | 1.94× | 33.43× | 76802 | 264 |
| repeatedL1 | 12 | 523.9 | 138.6 | 69.1 | 7.59× | 2.01× | 7.54× | 77629 | 266 |
| scatter | 1 | 4136.7 | 329.3 | 163.4 | 25.31× | 2.01× | 25.76× | 93189 | 326 |
| scatter | 12 | 884.6 | 191.7 | 91.4 | 9.67× | 2.10× | 9.61× | 93234 | 444 |
| taxi | 1 | 989.9 | 1004.6 | 496.4 | 1.99× | 2.02× | 2.00× | 19201 | 276 |
| taxi | 12 | 269.6 | 275.3 | 129.2 | 2.09× | 2.13× | 2.21× | 19413 | 352 |

## Existing methods

The following native medians use the same runs, with the original
allocating methods on both sides. Regression uses the class IDs as
numeric targets. Ratios divide prior by current time.

| Case | Workers | Prior labels | Labels | Ratio | Prior shares | Shares | Ratio | Prior reg | Reg | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

| classes | 1 | 102.1 | 100.2 | 1.02× | 1531.2 | 273.7 | 5.59× | 95.3 | 92.1 | 1.03× |
| classes | 12 | 154.9 | 47.1 | 3.29× | 688.5 | 261.4 | 2.63× | 78.6 | 44.4 | 1.77× |
| csrClasses | 1 | 534.8 | 550.2 | 0.97× | 1942.3 | 691.3 | 2.81× | 530.5 | 546.8 | 0.97× |
| csrClasses | 12 | 137.3 | 147.8 | 0.93× | 556.8 | 327.1 | 1.70× | 152.5 | 151.2 | 1.01× |
| dense | 1 | 1111.3 | 1103.4 | 1.01× | 1111.6 | 1110.6 | 1.00× | 1094.6 | 1093.0 | 1.00× |
| dense | 12 | 255.2 | 243.6 | 1.05× | 243.0 | 241.2 | 1.01× | 235.6 | 234.1 | 1.01× |
| local | 1 | 280.2 | 290.9 | 0.96× | 277.7 | 282.2 | 0.98× | 267.8 | 275.4 | 0.97× |
| local | 12 | 91.4 | 85.4 | 1.07× | 101.8 | 87.2 | 1.17× | 94.9 | 87.5 | 1.08× |
| partial | 1 | 1270.8 | 673.2 | 1.89× | 1291.6 | 673.7 | 1.92× | 1251.6 | 650.5 | 1.92× |
| partial | 12 | 272.9 | 204.4 | 1.34× | 282.6 | 218.2 | 1.30× | 285.3 | 204.9 | 1.39× |
| plane | 1 | 238.1 | 249.0 | 0.96× | 232.9 | 231.0 | 1.01× | 212.2 | 218.2 | 0.97× |
| plane | 12 | 77.5 | 76.6 | 1.01× | 91.1 | 80.8 | 1.13× | 211.6 | 73.4 | 2.88× |
| repeat | 1 | 71.2 | 73.8 | 0.96× | 75.9 | 78.2 | 0.97× | 70.9 | 71.6 | 0.99× |
| repeat | 12 | 74.3 | 72.6 | 1.02× | 77.7 | 75.7 | 1.03× | 72.8 | 71.9 | 1.01× |
| repeatedL1 | 1 | 1125.5 | 67.4 | 16.70× | 1130.4 | 70.5 | 16.04× | 1110.7 | 61.8 | 17.96× |
| repeatedL1 | 12 | 283.4 | 68.7 | 4.12× | 274.7 | 72.5 | 3.79× | 265.0 | 64.5 | 4.11× |
| scatter | 1 | 2049.2 | 167.0 | 12.27× | 2132.8 | 167.3 | 12.75× | 2035.6 | 157.5 | 12.92× |
| scatter | 12 | 396.4 | 87.3 | 4.54× | 407.4 | 94.7 | 4.30× | 415.0 | 91.8 | 4.52× |
| taxi | 1 | 494.4 | 510.2 | 0.97× | 497.0 | 500.7 | 0.99× | 482.9 | 490.3 | 0.98× |
| taxi | 12 | 142.7 | 134.1 | 1.06× | 139.6 | 135.1 | 1.03× | 141.8 | 132.3 | 1.07× |

## Longer repeat

Short parallel samples varied, including changes in the dense label
control that did not use grouping. This repeat reverses phase order
and uses three 250 ms samples per build. Times are median microseconds
for the original label and probability methods.

| Case | Workers | Prior labels | Labels | Ratio | Prior shares | Shares | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| classes | 1 | 109.5 | 99.7 | 1.10× | 1589.2 | 276.1 | 5.75× |
| local | 1 | 286.0 | 295.5 | 0.97× | 288.0 | 280.2 | 1.03× |
| taxi | 1 | 509.2 | 509.9 | 1.00× | 512.0 | 538.0 | 0.95× |
| scatter | 1 | 2131.1 | 169.8 | 12.55× | 2121.0 | 174.5 | 12.16× |
| repeatedL1 | 1 | 1170.3 | 69.3 | 16.90× | 1150.9 | 73.8 | 15.60× |
| partial | 1 | 1295.5 | 696.7 | 1.86× | 1328.0 | 692.8 | 1.92× |
| csrClasses | 1 | 548.1 | 581.7 | 0.94× | 1962.0 | 734.1 | 2.67× |
| classes | 12 | 47.3 | 46.7 | 1.01× | 497.9 | 264.1 | 1.89× |
| local | 12 | 90.6 | 85.6 | 1.06× | 88.4 | 87.4 | 1.01× |
| taxi | 12 | 134.1 | 131.8 | 1.02× | 134.4 | 138.9 | 0.97× |
| scatter | 12 | 395.5 | 87.3 | 4.53× | 411.7 | 95.7 | 4.30× |
| repeatedL1 | 12 | 266.0 | 67.1 | 3.96× | 264.4 | 72.0 | 3.67× |
| partial | 12 | 272.3 | 199.0 | 1.37× | 283.2 | 212.3 | 1.33× |
| csrClasses | 12 | 140.8 | 138.5 | 1.02× | 530.2 | 315.8 | 1.68× |

## Comparison with scikit-learn

GoAI allocates fresh probabilities and labels inside each timed call
in this table. The [driver](../../../knn_batch_compare.py) measures
sklearn predict_proba followed by argmax and label lookup. This gives
both outputs from one neighbor search. Known groups gives sklearn
the distinct query matrix and inverse mapping in advance, then times
the search and expansion to the original batch size. GoAI receives
all queries and checks for duplicates inside the measured operation.

Times are median microseconds per batch from three 150 ms Go samples
and three warmed Python calls. Ratio divides sklearn time by GoAI time.
The same worker limit sets GOMAXPROCS, n_jobs and native thread pool
limits. Short calls can be sensitive to thread dispatch, especially
in sklearn. The CSV files include independent label and regression
timings. Use the one-worker and known-group controls when interpreting
large ratios on repeated or small inputs.

| Case | Workers | Queries | Distinct | GoAI | sklearn | Ratio | Known groups |
|---|---:|---:|---:|---:|---:|---:|---:|

| classes | 1 | 256 | 256 | 309.5 | 1970.4 | 6.37× | — |
| classes | 12 | 256 | 256 | 293.7 | 18208.3 | 61.99× | — |
| csrClasses | 1 | 256 | 256 | 743.4 | 8284.1 | 11.14× | — |
| csrClasses | 12 | 256 | 256 | 322.5 | 24207.5 | 75.07× | — |
| dense | 1 | 512 | 512 | 1125.4 | 3902.6 | 3.47× | — |
| dense | 12 | 512 | 512 | 240.3 | 2068.3 | 8.61× | — |
| local | 1 | 256 | 256 | 280.7 | 3772.8 | 13.44× | — |
| local | 12 | 256 | 256 | 93.5 | 19567.3 | 209.28× | — |
| partial | 1 | 1024 | 512 | 679.0 | 14638.4 | 21.56× | 7417.3 |
| partial | 12 | 1024 | 512 | 214.0 | 27885.2 | 130.32× | 22278.5 |
| plane | 1 | 512 | 512 | 238.8 | 769.6 | 3.22× | — |
| plane | 12 | 512 | 512 | 81.9 | 16729.8 | 204.29× | — |
| repeat | 1 | 512 | 32 | 73.6 | 3820.2 | 51.87× | 397.0 |
| repeat | 12 | 512 | 32 | 74.8 | 1911.0 | 25.55× | 611.2 |
| repeatedL1 | 1 | 1024 | 32 | 67.0 | 69804.8 | 1041.96× | 2327.8 |
| repeatedL1 | 12 | 1024 | 32 | 71.5 | 18214.6 | 254.66× | 2421.8 |
| scatter | 1 | 1024 | 64 | 166.2 | 9155.9 | 55.08× | 843.9 |
| scatter | 12 | 1024 | 64 | 91.9 | 19993.4 | 217.61× | 17111.4 |
| taxi | 1 | 256 | 256 | 513.0 | 18892.1 | 36.83× | — |
| taxi | 12 | 256 | 256 | 144.5 | 18869.9 | 130.56× | — |

## Nine-sample repeatedL1 check

The Go samples here target 300 ms each. The Python controls use nine
warmed calls. The initial rerun used logical CPU detection after a
sandbox warning. The verification rerun used normal CPU detection.
Both are included. Times are median microseconds with fresh outputs.

| Workers | GoAI | sklearn initial | sklearn verified | Known groups verified |
|---|---:|---:|---:|---:|
| 1 | [66.37](check1.txt) | [68,489.92](check1.csv) | [71,666.42](verified1.csv) | 2,381.17 |
| 12 | [66.04](check12.txt) | [18,179.63](check12.csv) | [19,086.96](verified12.csv) | 2,523.71 |

## Verification and reproduction

Labels, probabilities and regression exports were compared byte for
byte with 9773797b7 at each worker count for native and purego.
The [tests](../../../../../classic/knn_batch_test.go) check combined
outputs against those methods and compare weighted and uniform votes
against exhaustive neighbors. They include exact matches, ties, signed
zeros, collisions and prefilled output buffers. The external driver
requires identical labels and a relative tolerance of 1e-14 with no
absolute allowance for probabilities and regression.

```sh
set -eu
d=$(mktemp -d)
mkdir "$d/base" "$d/before" "$d/after"
git archive 9773797b7 | tar -xf - -C "$d/base"
cp classic/knn_batch_workload_test.go "$d/base/classic/"
for tag in '' purego; do
  (cd "$d/base" && go test -tags="$tag" -c ./classic -o "$d/base$tag.test")
  go test -tags="$tag" -c ./classic -o "$d/new$tag.test"
  for p in 1 12; do
    export GOMAXPROCS=$p VECLIB_MAXIMUM_THREADS=$p
    GOAI_KNN_BATCH="$d/before" "$d/base$tag.test" -test.run '^TestExportKNNBatch$'
    GOAI_KNN_BATCH="$d/after" "$d/new$tag.test" -test.run '^TestExportKNNBatch$'
    diff -qr "$d/before" "$d/after"
    if [ -z "$tag" ]; then
      python3 internal/benchcompare/knn_batch_compare.py "$d/after" --workers "$p" > "$d/ext$p.csv"
    fi
    for phase in base new new base base new; do
      echo "$phase"
      "$d/$phase$tag.test" -test.run '^$' -test.bench '^BenchmarkKNN(Batch|Combined)$' \
        -test.benchmem -test.benchtime 100ms
    done > "$d/${tag:-native}-p$p.txt"
  done
done
for p in 1 12; do
  GOMAXPROCS=$p "$d/new.test" -test.run '^$' -test.bench '^BenchmarkKNNCombinedFresh$' \
    -test.benchmem -test.benchtime 150ms -test.count 3 > "$d/fresh$p.txt"
done
mkdir "$d/recheck"
cp "$d/after/repeatedL1.bin" "$d/recheck/"
for p in 1 12; do
  GOMAXPROCS=$p "$d/new.test" -test.run '^$' -test.bench '^BenchmarkKNNCombinedFresh$/repeatedL1$' \
    -test.count 9 -test.benchtime 300ms -test.benchmem
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/knn_batch_compare.py "$d/recheck" --workers "$p" --rounds 9
done
```
