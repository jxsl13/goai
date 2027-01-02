# Wide sparse Gaussian naive Bayes

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
NumPy 2.5.1 and SciPy 1.18.0. The [workloads](../../../../../classic/nb_sparse_workload_test.go)
use fixed seeds. Most have a perturbed class coordinate and up to
six background coordinates. Overlap omits the class coordinate.
Soft uses dense training and sparse queries. Control is dense.

## Method

The CSR mean pass can track the classes that contributed a nonzero
value to each column. Each mask fits in a machine word. The same
storage becomes the exclusive feature index when the mask has a
single bit. The shortcut requires four or more classes, 96 to 2²⁰
features and fewer than two stored entries per model parameter.
Larger class counts and denser inputs retain the model scan.

When the top two class scores are close on a wide CSR query, other
classes may still have a guaranteed zero posterior. The normalized
output row doubles as temporary storage for sparse scores. A class
can be skipped only when its gap exceeds 750 plus the existing
rounding allowance. If more than half the classes qualify, the
solver sets their scores to negative infinity and recomputes every
other class in the original feature order before normalization.
This applies to sparse decisions above 1024 features. Batches that
need mostly exact scores can still use the dense tile path.

## Paired Go measurements

Timings in microseconds cover one fit or prediction batch.
Each ratio divides prior (dfac10cc3) by new for the same operation.
Medians use three interleaved 100 ms samples. Both CSR variants
start with compressed input. Allocation logs exclude retained pool
memory after warm-up.

| Case | Input | Build | Workers | Prior fit | Fit | Ratio | Prior labels | Labels | Ratio | Prior proba | Proba | Ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| binarySparse | CSR | native | 1 | 89.3 | 97.9 | 0.91× | 32.2 | 35.1 | 0.92× | 39.2 | 42.0 | 0.93× |
| topics | CSR | native | 1 | 247.6 | 251.1 | 0.99× | 25.4 | 26.2 | 0.97× | 39.4 | 40.6 | 0.97× |
| wideSparse | CSR | native | 1 | 394.9 | 382.3 | 1.03× | 136.0 | 151.0 | 0.90× | 234.3 | 206.2 | 1.14× |
| manySparse | CSR | native | 1 | 361.9 | 360.4 | 1.00× | 72.0 | 73.8 | 0.98× | 416.3 | 240.5 | 1.73× |
| oddSparse | CSR | native | 1 | 133.1 | 112.2 | 1.19× | 12.6 | 12.9 | 0.97× | 17.9 | 17.4 | 1.03× |
| overlap | CSR | native | 1 | 177.9 | 175.6 | 1.01× | 68.6 | 75.8 | 0.91× | 309.0 | 321.2 | 0.96× |
| soft | CSR | native | 1 | 1833.1 | 1821.1 | 1.01× | 106.0 | 105.6 | 1.00× | 1029.4 | 1134.4 | 0.91× |
| control | CSR | native | 1 | 889.0 | 961.7 | 0.92× | 744.6 | 828.4 | 0.90× | 777.1 | 824.6 | 0.94× |
| binarySparse | dense | native | 1 | 337.8 | 351.2 | 0.96× | 149.4 | 163.8 | 0.91× | 153.3 | 168.3 | 0.91× |
| topics | dense | native | 1 | 1359.7 | 1653.1 | 0.82× | 214.9 | 250.2 | 0.86× | 228.4 | 244.2 | 0.94× |
| wideSparse | dense | native | 1 | 3444.4 | 3756.2 | 0.92× | 575.6 | 652.0 | 0.88× | 665.8 | 728.6 | 0.91× |
| manySparse | dense | native | 1 | 904.8 | 936.7 | 0.97× | 238.2 | 245.9 | 0.97× | 392.4 | 396.5 | 0.99× |
| oddSparse | dense | native | 1 | 577.3 | 626.3 | 0.92× | 93.9 | 101.7 | 0.92× | 98.8 | 101.6 | 0.97× |
| overlap | dense | native | 1 | 644.3 | 734.7 | 0.88× | 214.5 | 242.1 | 0.89× | 287.6 | 330.5 | 0.87× |
| soft | dense | native | 1 | 678.7 | 725.2 | 0.94× | 289.2 | 306.2 | 0.94× | 968.2 | 1013.3 | 0.96× |
| control | dense | native | 1 | 338.7 | 365.6 | 0.93× | 468.8 | 503.6 | 0.93× | 508.1 | 540.3 | 0.94× |
| binarySparse | CSR | native | 12 | 88.3 | 88.2 | 1.00× | 31.9 | 30.7 | 1.04× | 37.6 | 35.8 | 1.05× |
| topics | CSR | native | 12 | 232.5 | 227.9 | 1.02× | 30.0 | 28.1 | 1.07× | 46.5 | 45.2 | 1.03× |
| wideSparse | CSR | native | 12 | 417.8 | 359.1 | 1.16× | 68.7 | 68.7 | 1.00× | 112.5 | 98.7 | 1.14× |
| manySparse | CSR | native | 12 | 335.5 | 331.2 | 1.01× | 46.4 | 47.2 | 0.98× | 133.8 | 134.3 | 1.00× |
| oddSparse | CSR | native | 12 | 109.5 | 106.7 | 1.03× | 15.9 | 16.1 | 0.98× | 20.2 | 20.0 | 1.01× |
| overlap | CSR | native | 12 | 158.5 | 162.6 | 0.98× | 47.9 | 47.8 | 1.00× | 126.2 | 108.5 | 1.16× |
| soft | CSR | native | 12 | 1404.4 | 1421.7 | 0.99× | 61.1 | 61.8 | 0.99× | 283.7 | 271.7 | 1.04× |
| control | CSR | native | 12 | 727.9 | 749.5 | 0.97× | 407.1 | 406.2 | 1.00× | 417.9 | 420.7 | 0.99× |
| binarySparse | dense | native | 12 | 146.0 | 144.5 | 1.01× | 52.3 | 51.7 | 1.01× | 55.7 | 51.8 | 1.08× |
| topics | dense | native | 12 | 693.4 | 681.2 | 1.02× | 76.7 | 75.1 | 1.02× | 83.9 | 81.5 | 1.03× |
| wideSparse | dense | native | 12 | 2246.9 | 2157.4 | 1.04× | 157.2 | 144.9 | 1.08× | 185.1 | 183.2 | 1.01× |
| manySparse | dense | native | 12 | 440.5 | 433.8 | 1.02× | 81.9 | 78.0 | 1.05× | 146.8 | 146.7 | 1.00× |
| oddSparse | dense | native | 12 | 416.1 | 420.5 | 0.99× | 48.1 | 49.3 | 0.98× | 54.7 | 51.6 | 1.06× |
| overlap | dense | native | 12 | 258.3 | 267.2 | 0.97× | 76.4 | 73.7 | 1.04× | 100.1 | 93.4 | 1.07× |
| soft | dense | native | 12 | 297.8 | 284.0 | 1.05× | 93.3 | 97.6 | 0.96× | 224.1 | 209.1 | 1.07× |
| control | dense | native | 12 | 170.6 | 180.1 | 0.95× | 121.3 | 125.9 | 0.96× | 136.4 | 120.8 | 1.13× |
| binarySparse | CSR | purego | 1 | 90.3 | 92.0 | 0.98× | 31.0 | 31.6 | 0.98× | 37.1 | 40.0 | 0.93× |
| topics | CSR | purego | 1 | 239.5 | 233.9 | 1.02× | 24.6 | 24.8 | 0.99× | 40.5 | 41.1 | 0.99× |
| wideSparse | CSR | purego | 1 | 414.9 | 386.1 | 1.07× | 141.4 | 143.8 | 0.98× | 235.3 | 187.1 | 1.26× |
| manySparse | CSR | purego | 1 | 352.6 | 334.0 | 1.06× | 68.8 | 68.1 | 1.01× | 341.3 | 332.1 | 1.03× |
| oddSparse | CSR | purego | 1 | 115.1 | 109.2 | 1.05× | 12.0 | 12.0 | 1.00× | 16.7 | 16.8 | 0.99× |
| overlap | CSR | purego | 1 | 158.3 | 160.2 | 0.99× | 68.4 | 71.4 | 0.96× | 497.9 | 493.9 | 1.01× |
| soft | CSR | purego | 1 | 2217.6 | 2266.2 | 0.98× | 103.3 | 101.7 | 1.02× | 1864.4 | 1834.9 | 1.02× |
| control | CSR | purego | 1 | 1145.6 | 1162.8 | 0.99× | 1138.3 | 1147.2 | 0.99× | 1191.6 | 1201.2 | 0.99× |
| binarySparse | dense | purego | 1 | 594.2 | 598.7 | 0.99× | 223.5 | 219.8 | 1.02× | 241.2 | 236.3 | 1.02× |
| topics | dense | purego | 1 | 2400.2 | 2408.0 | 1.00× | 327.7 | 307.4 | 1.07× | 355.2 | 323.8 | 1.10× |
| wideSparse | dense | purego | 1 | 5824.0 | 5621.2 | 1.04× | 913.1 | 815.1 | 1.12× | 966.3 | 896.5 | 1.08× |
| manySparse | dense | purego | 1 | 1511.4 | 1462.8 | 1.03× | 316.7 | 309.2 | 1.02× | 583.9 | 568.3 | 1.03× |
| oddSparse | dense | purego | 1 | 899.6 | 880.7 | 1.02× | 140.8 | 121.5 | 1.16× | 147.3 | 128.3 | 1.15× |
| overlap | dense | purego | 1 | 1188.5 | 1193.4 | 1.00× | 286.5 | 280.7 | 1.02× | 466.7 | 473.8 | 0.99× |
| soft | dense | purego | 1 | 1234.1 | 1206.6 | 1.02× | 408.7 | 394.5 | 1.04× | 1747.8 | 1776.6 | 0.98× |
| control | dense | purego | 1 | 639.8 | 620.0 | 1.03× | 934.4 | 900.4 | 1.04× | 945.2 | 918.3 | 1.03× |
| binarySparse | CSR | purego | 12 | 95.4 | 99.1 | 0.96× | 32.1 | 35.3 | 0.91× | 35.4 | 64.1 | 0.55× |
| topics | CSR | purego | 12 | 236.9 | 346.8 | 0.68× | 30.1 | 29.5 | 1.02× | 45.3 | 40.8 | 1.11× |
| wideSparse | CSR | purego | 12 | 450.4 | 374.9 | 1.20× | 70.0 | 58.7 | 1.19× | 115.6 | 104.3 | 1.11× |
| manySparse | CSR | purego | 12 | 343.9 | 349.2 | 0.98× | 44.6 | 48.5 | 0.92× | 154.8 | 171.0 | 0.90× |
| oddSparse | CSR | purego | 12 | 116.7 | 114.3 | 1.02× | 15.8 | 17.0 | 0.92× | 20.7 | 20.0 | 1.03× |
| overlap | CSR | purego | 12 | 163.4 | 172.4 | 0.95× | 46.4 | 59.8 | 0.78× | 166.0 | 418.3 | 0.40× |
| soft | CSR | purego | 12 | 1739.9 | 2057.1 | 0.85× | 49.7 | 71.6 | 0.69× | 458.6 | 501.5 | 0.91× |
| control | CSR | purego | 12 | 963.4 | 898.7 | 1.07× | 537.0 | 454.9 | 1.18× | 525.3 | 454.5 | 1.16× |
| binarySparse | dense | purego | 12 | 364.8 | 284.6 | 1.28× | 71.7 | 66.5 | 1.08× | 90.1 | 77.2 | 1.17× |
| topics | dense | purego | 12 | 3678.2 | 1157.2 | 3.18× | 221.8 | 100.3 | 2.21× | 285.3 | 104.3 | 2.74× |
| wideSparse | dense | purego | 12 | 7820.8 | 3735.0 | 2.09× | 730.6 | 212.8 | 3.43× | 370.9 | 231.6 | 1.60× |
| manySparse | dense | purego | 12 | 825.8 | 724.4 | 1.14× | 87.3 | 90.6 | 0.96× | 178.2 | 178.4 | 1.00× |
| oddSparse | dense | purego | 12 | 795.0 | 632.1 | 1.26× | 57.0 | 56.4 | 1.01× | 64.7 | 56.9 | 1.14× |
| overlap | dense | purego | 12 | 763.7 | 595.7 | 1.28× | 93.6 | 92.5 | 1.01× | 135.9 | 157.7 | 0.86× |
| soft | dense | purego | 12 | 621.7 | 666.1 | 0.93× | 110.3 | 126.0 | 0.88× | 332.7 | 403.4 | 0.82× |
| control | dense | purego | 12 | 368.0 | 346.0 | 1.06× | 228.9 | 232.3 | 0.99× | 230.5 | 254.1 | 0.91× |

## External comparisons

The [driver](../../../nb_sparse_compare.py) measures scikit-learn
GaussianNB on dense rows and a SciPy CSR implementation using first
and second moments, a cached quadratic and two sparse-dense products.
The latter assumes well-scaled data. Subtracting squared means can
lose precision. Python medians use three timed calls after warm-up.
Go timings use separate native runs with three 100 ms samples.
Workers set GOMAXPROCS and limit library thread pools. Individual
operations may use fewer threads. See [one worker](nw-1.csv) and
[twelve workers](nw-12.csv) for dimensions, nanoseconds and errors.

Each ratio divides the reference time by GoAI CSR time with the same
worker limit. Ratios above one favor GoAI. The scikit-learn column
includes a difference in representation.

| Case | Workers | sklearn fit | SciPy fit | sklearn labels | SciPy labels | sklearn proba | SciPy proba |
|---|---:|---:|---:|---:|---:|---:|---:|
| binarySparse | 1 | 12.71× | 2.10× | 18.89× | 2.18× | 16.21× | 2.51× |
| control | 1 | 1.73× | 2.56× | 2.60× | 2.81× | 2.86× | 2.99× |
| manySparse | 1 | 10.40× | 1.86× | 122.15× | 2.52× | 32.65× | 0.98× |
| oddSparse | 1 | 17.42× | 2.32× | 81.39× | 4.84× | 67.30× | 4.69× |
| overlap | 1 | 17.36× | 2.05× | 15.95× | 1.26× | 3.49× | 0.33× |
| soft | 1 | 1.29× | 2.01× | 35.49× | 0.73× | 3.97× | 0.12× |
| topics | 1 | 22.24× | 1.90× | 162.64× | 3.34× | 91.37× | 2.62× |
| wideSparse | 1 | 8.78× | 0.44× | 78.51× | 0.37× | 99.06× | 0.68× |
| binarySparse | 12 | 19.42× | 2.95× | 21.42× | 2.48× | 19.01× | 2.67× |
| control | 12 | 2.18× | 3.85× | 4.18× | 4.37× | 5.76× | 6.06× |
| manySparse | 12 | 11.42× | 1.75× | 189.06× | 3.77× | 61.41× | 1.77× |
| oddSparse | 12 | 22.34× | 2.65× | 65.31× | 3.94× | 56.18× | 3.88× |
| overlap | 12 | 20.89× | 2.29× | 25.54× | 1.97× | 11.80× | 1.11× |
| soft | 12 | 2.48× | 4.07× | 79.11× | 1.62× | 16.78× | 0.52× |
| topics | 12 | 29.06× | 2.28× | 159.92× | 3.56× | 67.71× | 1.99× |
| wideSparse | 12 | 31.17× | 1.42× | 271.54× | 1.24× | 178.65× | 1.29× |

## Follow-up measurements

The initial one-worker wideSparse label sample slowed and the
separate external run had substantially higher Go fit latency.
The [longer run](nwrepeat.txt) reverses the order of the native
builds and takes five 400 ms samples each on one worker.
Times are median microseconds.

| Case | Operation | Prior | New | Ratio |
|---|---|---:|---:|---:|
| wideSparse | fit | 401.5 | 360.5 | 1.11× |
| wideSparse | labels | 138.8 | 140.0 | 0.99× |
| wideSparse | proba | 231.1 | 179.6 | 1.29× |
| manySparse | fit | 338.2 | 330.9 | 1.02× |
| manySparse | labels | 68.0 | 68.2 | 1.00× |
| manySparse | proba | 226.0 | 227.4 | 0.99× |

In a [second external run](nwverify.csv) with five samples,
wideSparse CSR fitting took 373 µs versus SciPy at 593 µs.
SciPy led one-worker labels (105 versus 142 µs) and probabilities
(137 versus 199 µs). The repeat was closer to the paired Go results.
Both external runs are included.

## Verification

The [tests](../../../../../classic/nb_wide_test.go) cover tied and
saturated predictions, explicit negative zeros and both sides of
the mask capacity limit. Both APIs exported identical parameter,
label and probability files to their respective prior builds on
all eight cases at both worker limits.

The external driver checks labels exactly, fitted parameters to
absolute tolerance 1e-9 and probabilities to 1e-9 except on the
32-class case. The existing 5e-6 allowance there covers the effect
of very small smoothed variances. See the [native one](nw-1.txt),
[native twelve](nw-12.txt), [portable one](nwpurego-1.txt) and
[portable twelve](nwpurego-12.txt) logs for individual samples.

## Reproduction

Run at the repository root with the packages above and threadpoolctl.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" dfac10cc3
for tag in '' purego;do
 (cd "$tmp/prior" && go test -tags="$tag" -c ./classic -o "$tmp/nwbase$tag.test")
done
git worktree remove "$tmp/prior"
mkdir -p $tmp/nwbase $tmp/nwnew
for tag in '' purego;do
go test -tags="$tag" -c ./classic -o $tmp/nwnew$tag.test
for p in 1 12;do
 for suite in SparseNB CSRNB;do
  for phase in base new;do
   GOAI_SPARSE_NB=$tmp/nw$phase GOMAXPROCS=$p $tmp/nw$phase$tag.test -test.run "^TestExport$suite$"
  done
  diff -qr $tmp/nwbase $tmp/nwnew
 done
 for phase in base new new base base new;do
 echo $phase
 GOMAXPROCS=$p $tmp/nw$phase$tag.test -test.run '^$' -test.bench '^Benchmark(Sparse|CSR)NB$' -test.benchmem -test.benchtime 100ms
 done > $tmp/nw$tag-$p.txt
done
done
for p in 1 12;do
 VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/nb_sparse_compare.py $tmp/nwnew.test --workers $p --rounds 3 > $tmp/nw-$p.csv
done
for phase in new base base new new base base new new base;do
 echo $phase
 GOMAXPROCS=1 $tmp/nw$phase.test -test.run '^$' -test.bench '^BenchmarkCSRNB$/(wideSparse|manySparse)$' -test.benchmem -test.benchtime 400ms
done >$tmp/nwrepeat.txt
VECLIB_MAXIMUM_THREADS=1 python3 internal/benchcompare/nb_sparse_compare.py "$tmp/nwnew.test" --workers 1 --rounds 5 >"$tmp/nwverify.csv"
```
