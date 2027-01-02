# Sparse Gaussian naive Bayes with class-exclusive features

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
NumPy 2.5.1 and SciPy 1.18.0. The [workloads](../../../../../classic/nb_sparse_workload_test.go)
use fixed seeds. Most have a perturbed class coordinate and up to
six background coordinates. Overlap omits the class coordinate.
Soft uses dense training and sparse queries. Control is dense.

## Method

After fitting, the existing sparse scoring path can index a feature
when all but one class have zero mean and variance equal to smoothing.
The index costs one integer per feature when present. At prediction
time every competing class pays the same quadratic loss on that
coordinate. The maximum absolute sum at zero bounds the positive
contributions of any competitor. For the indexed class, its absolute
sum at zero plus losses on the stored coordinates bounds the negative
contributions. Only a loss exceeding twice the sum of those bounds
plus a saturation allowance can bypass the usual comparisons.
The factor of two leaves rounding slack over at most 2²⁰ features.
A gap above 750 makes every losing exponential round to zero.

Uncertain probabilities still use ordered scoring. Each worker can
gather up to sixteen such rows across intervening confident queries,
then scatter the normalized results into the original positions.
The optional scratch buffers come from the existing NB pools.

## Paired Go measurements

Timings in microseconds cover one fit or prediction batch.
Each ratio divides prior (4f502f44f) by new for the same operation.
Medians use three interleaved 100 ms samples. Both CSR variants
start with compressed input. Allocation logs exclude retained pool
memory after warm-up.

| Case | Input | Build | Workers | Prior fit | Fit | Ratio | Prior labels | Labels | Ratio | Prior proba | Proba | Ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| binarySparse | CSR | native | 1 | 84.5 | 84.2 | 1.00× | 30.2 | 29.8 | 1.01× | 36.2 | 35.6 | 1.02× |
| topics | CSR | native | 1 | 224.0 | 223.0 | 1.00× | 120.5 | 23.0 | 5.23× | 135.7 | 37.5 | 3.62× |
| wideSparse | CSR | native | 1 | 357.6 | 386.7 | 0.92× | 148.7 | 134.7 | 1.10× | 239.3 | 225.4 | 1.06× |
| manySparse | CSR | native | 1 | 330.8 | 329.0 | 1.01× | 396.6 | 65.2 | 6.08× | 804.3 | 220.0 | 3.66× |
| oddSparse | CSR | native | 1 | 104.2 | 104.8 | 0.99× | 37.1 | 11.1 | 3.35× | 40.8 | 14.9 | 2.73× |
| overlap | CSR | native | 1 | 149.7 | 150.2 | 1.00× | 64.3 | 65.0 | 0.99× | 298.5 | 294.1 | 1.02× |
| soft | CSR | native | 1 | 1640.7 | 1635.5 | 1.00× | 94.7 | 94.7 | 1.00× | 998.7 | 995.6 | 1.00× |
| control | CSR | native | 1 | 821.6 | 823.5 | 1.00× | 724.6 | 721.3 | 1.00× | 762.6 | 761.9 | 1.00× |
| binarySparse | dense | native | 1 | 300.4 | 304.7 | 0.99× | 145.0 | 145.0 | 1.00× | 144.5 | 144.9 | 1.00× |
| topics | dense | native | 1 | 1258.5 | 1262.2 | 1.00× | 311.4 | 212.0 | 1.47× | 322.3 | 224.3 | 1.44× |
| wideSparse | dense | native | 1 | 3267.0 | 3309.5 | 0.99× | 524.5 | 519.4 | 1.01× | 609.5 | 604.5 | 1.01× |
| manySparse | dense | native | 1 | 864.4 | 873.1 | 0.99× | 572.6 | 236.1 | 2.42× | 961.4 | 383.3 | 2.51× |
| oddSparse | dense | native | 1 | 562.3 | 563.5 | 1.00× | 120.8 | 95.6 | 1.26× | 121.9 | 99.4 | 1.23× |
| overlap | dense | native | 1 | 599.8 | 612.9 | 0.98× | 209.9 | 217.2 | 0.97× | 286.6 | 290.9 | 0.99× |
| soft | dense | native | 1 | 635.9 | 658.8 | 0.97× | 287.4 | 293.5 | 0.98× | 968.7 | 986.2 | 0.98× |
| control | dense | native | 1 | 316.9 | 327.2 | 0.97× | 467.8 | 468.2 | 1.00× | 510.5 | 509.0 | 1.00× |
| binarySparse | CSR | native | 12 | 84.2 | 84.3 | 1.00× | 29.1 | 29.9 | 0.98× | 33.4 | 34.0 | 0.98× |
| topics | CSR | native | 12 | 220.3 | 221.5 | 0.99× | 64.3 | 27.6 | 2.33× | 75.0 | 42.3 | 1.77× |
| wideSparse | CSR | native | 12 | 360.5 | 389.9 | 0.92× | 70.0 | 66.8 | 1.05× | 113.3 | 114.2 | 0.99× |
| manySparse | CSR | native | 12 | 327.3 | 328.5 | 1.00× | 113.4 | 45.0 | 2.52× | 234.0 | 128.5 | 1.82× |
| oddSparse | CSR | native | 12 | 103.9 | 106.0 | 0.98× | 31.1 | 15.7 | 1.97× | 33.2 | 19.3 | 1.72× |
| overlap | CSR | native | 12 | 148.7 | 149.5 | 0.99× | 43.6 | 43.9 | 0.99× | 163.9 | 108.3 | 1.51× |
| soft | CSR | native | 12 | 1316.0 | 1312.4 | 1.00× | 56.4 | 56.5 | 1.00× | 360.0 | 256.4 | 1.40× |
| control | CSR | native | 12 | 695.5 | 688.0 | 1.01× | 380.1 | 377.3 | 1.01× | 392.0 | 391.9 | 1.00× |
| binarySparse | dense | native | 12 | 143.3 | 142.6 | 1.01× | 47.4 | 47.6 | 1.00× | 50.7 | 50.9 | 1.00× |
| topics | dense | native | 12 | 450.5 | 447.9 | 1.01× | 90.1 | 73.4 | 1.23× | 96.0 | 79.7 | 1.21× |
| wideSparse | dense | native | 12 | 1948.5 | 1936.2 | 1.01× | 137.0 | 132.2 | 1.04× | 165.4 | 160.5 | 1.03× |
| manySparse | dense | native | 12 | 418.6 | 422.0 | 0.99× | 137.6 | 77.8 | 1.77× | 229.9 | 130.7 | 1.76× |
| oddSparse | dense | native | 12 | 394.0 | 401.9 | 0.98× | 51.2 | 46.3 | 1.11× | 54.6 | 48.8 | 1.12× |
| overlap | dense | native | 12 | 251.9 | 255.9 | 0.98× | 72.9 | 74.4 | 0.98× | 87.2 | 86.8 | 1.01× |
| soft | dense | native | 12 | 241.4 | 243.2 | 0.99× | 86.2 | 86.7 | 0.99× | 182.5 | 182.2 | 1.00× |
| control | dense | native | 12 | 169.7 | 168.1 | 1.01× | 97.9 | 98.3 | 1.00× | 110.9 | 109.8 | 1.01× |
| binarySparse | CSR | purego | 1 | 84.3 | 84.1 | 1.00× | 29.6 | 29.8 | 0.99× | 35.2 | 35.4 | 0.99× |
| topics | CSR | purego | 1 | 220.5 | 222.4 | 0.99× | 118.4 | 23.0 | 5.15× | 132.7 | 37.1 | 3.58× |
| wideSparse | CSR | purego | 1 | 350.9 | 371.8 | 0.94× | 146.1 | 132.9 | 1.10× | 234.8 | 222.6 | 1.05× |
| manySparse | CSR | purego | 1 | 314.9 | 315.5 | 1.00× | 388.8 | 64.8 | 6.00× | 792.3 | 312.6 | 2.53× |
| oddSparse | CSR | purego | 1 | 103.0 | 103.7 | 0.99× | 36.6 | 11.1 | 3.30× | 40.4 | 14.7 | 2.74× |
| overlap | CSR | purego | 1 | 149.2 | 149.7 | 1.00× | 64.4 | 64.8 | 0.99× | 471.1 | 470.4 | 1.00× |
| soft | CSR | purego | 1 | 2156.4 | 2157.9 | 1.00× | 94.6 | 94.6 | 1.00× | 1737.7 | 1735.6 | 1.00× |
| control | CSR | purego | 1 | 1091.6 | 1087.5 | 1.00× | 1121.2 | 1122.0 | 1.00× | 1137.4 | 1136.9 | 1.00× |
| binarySparse | dense | purego | 1 | 564.9 | 565.1 | 1.00× | 215.1 | 215.2 | 1.00× | 227.8 | 228.3 | 1.00× |
| topics | dense | purego | 1 | 2298.9 | 2288.5 | 1.00× | 408.8 | 312.7 | 1.31× | 422.1 | 323.6 | 1.30× |
| wideSparse | dense | purego | 1 | 5257.6 | 5300.7 | 0.99× | 786.0 | 771.9 | 1.02× | 869.5 | 855.7 | 1.02× |
| manySparse | dense | purego | 1 | 1399.4 | 1403.9 | 1.00× | 642.7 | 305.1 | 2.11× | 1030.3 | 546.2 | 1.89× |
| oddSparse | dense | purego | 1 | 834.1 | 835.9 | 1.00× | 167.5 | 137.2 | 1.22× | 164.3 | 136.6 | 1.20× |
| overlap | dense | purego | 1 | 1140.3 | 1140.0 | 1.00× | 286.9 | 286.5 | 1.00× | 457.6 | 457.8 | 1.00× |
| soft | dense | purego | 1 | 1154.4 | 1155.9 | 1.00× | 389.1 | 398.4 | 0.98× | 1711.1 | 1735.0 | 0.99× |
| control | dense | purego | 1 | 585.9 | 585.6 | 1.00× | 867.7 | 867.9 | 1.00× | 881.9 | 882.5 | 1.00× |
| binarySparse | CSR | purego | 12 | 84.2 | 84.4 | 1.00× | 29.2 | 29.5 | 0.99× | 33.6 | 34.0 | 0.99× |
| topics | CSR | purego | 12 | 221.3 | 222.2 | 1.00× | 64.2 | 27.6 | 2.33× | 75.8 | 42.5 | 1.78× |
| wideSparse | CSR | purego | 12 | 359.5 | 378.3 | 0.95× | 69.8 | 66.7 | 1.05× | 115.1 | 113.9 | 1.01× |
| manySparse | CSR | purego | 12 | 316.9 | 317.7 | 1.00× | 114.0 | 45.2 | 2.52× | 233.1 | 147.1 | 1.58× |
| oddSparse | CSR | purego | 12 | 103.5 | 105.9 | 0.98× | 31.0 | 15.8 | 1.97× | 33.2 | 19.3 | 1.72× |
| overlap | CSR | purego | 12 | 148.5 | 149.8 | 0.99× | 43.7 | 44.3 | 0.99× | 173.5 | 142.6 | 1.22× |
| soft | CSR | purego | 12 | 1552.9 | 1518.6 | 1.02× | 58.9 | 59.4 | 0.99× | 482.9 | 389.0 | 1.24× |
| control | CSR | purego | 12 | 830.2 | 819.9 | 1.01× | 429.9 | 427.3 | 1.01× | 434.1 | 433.2 | 1.00× |
| binarySparse | dense | purego | 12 | 287.9 | 293.3 | 0.98× | 59.9 | 59.7 | 1.00× | 65.0 | 64.7 | 1.01× |
| topics | dense | purego | 12 | 922.9 | 918.8 | 1.00× | 105.2 | 90.2 | 1.17× | 112.0 | 95.8 | 1.17× |
| wideSparse | dense | purego | 12 | 2502.0 | 2490.2 | 1.00× | 184.8 | 182.2 | 1.01× | 214.8 | 213.7 | 1.00× |
| manySparse | dense | purego | 12 | 707.9 | 704.7 | 1.00× | 151.4 | 89.1 | 1.70× | 235.9 | 154.8 | 1.52× |
| oddSparse | dense | purego | 12 | 602.9 | 600.5 | 1.00× | 60.8 | 54.0 | 1.13× | 62.8 | 57.1 | 1.10× |
| overlap | dense | purego | 12 | 558.3 | 543.6 | 1.03× | 82.6 | 83.0 | 1.00× | 110.5 | 112.6 | 0.98× |
| soft | dense | purego | 12 | 463.3 | 472.6 | 0.98× | 102.0 | 104.4 | 0.98× | 278.8 | 284.5 | 0.98× |
| control | dense | purego | 12 | 322.4 | 319.8 | 1.01× | 153.1 | 153.5 | 1.00× | 162.0 | 163.5 | 0.99× |

## External comparisons

The [driver](../../../nb_sparse_compare.py) measures scikit-learn
GaussianNB on dense rows and a SciPy CSR implementation using first
and second moments, a cached quadratic and two sparse-dense products.
The latter assumes well-scaled data. Subtracting squared means can
lose precision. Python medians use three timed calls after warm-up.
Go timings use separate native runs with three 100 ms samples.
Workers set GOMAXPROCS and limit library thread pools. Individual
operations may use fewer threads. See [one worker](ne-1.csv) and
[twelve workers](ne-12.csv) for dimensions, nanoseconds and errors.

Each ratio divides the reference time by GoAI CSR time with the same
worker limit. Ratios above one favor GoAI. The scikit-learn column
includes a difference in representation.

| Case | Workers | sklearn fit | SciPy fit | sklearn labels | SciPy labels | sklearn proba | SciPy proba |
|---|---:|---:|---:|---:|---:|---:|---:|
| binarySparse | 1 | 17.41× | 2.92× | 20.62× | 2.43× | 18.25× | 2.61× |
| control | 1 | 1.88× | 2.81× | 2.98× | 3.22× | 3.00× | 3.17× |
| manySparse | 1 | 10.83× | 1.84× | 130.92× | 2.61× | 39.60× | 1.19× |
| oddSparse | 1 | 19.72× | 2.63× | 92.57× | 5.49× | 71.52× | 5.02× |
| overlap | 1 | 18.82× | 2.23× | 17.80× | 1.37× | 4.10× | 0.39× |
| soft | 1 | 1.76× | 2.74× | 45.36× | 0.93× | 4.37× | 0.13× |
| topics | 1 | 25.65× | 2.23× | 186.38× | 3.79× | 117.60× | 3.32× |
| wideSparse | 1 | 27.18× | 1.30× | 137.83× | 0.66× | 83.37× | 0.58× |
| binarySparse | 12 | 17.46× | 2.98× | 20.68× | 2.39× | 19.37× | 2.81× |
| control | 12 | 2.27× | 3.30× | 5.74× | 6.23× | 5.90× | 6.21× |
| manySparse | 12 | 10.96× | 1.88× | 185.85× | 3.61× | 65.97× | 1.98× |
| oddSparse | 12 | 19.47× | 2.69× | 66.07× | 3.90× | 57.03× | 3.92× |
| overlap | 12 | 18.84× | 2.28× | 26.10× | 2.04× | 11.17× | 1.07× |
| soft | 12 | 2.21× | 3.50× | 69.30× | 1.40× | 16.61× | 0.49× |
| topics | 12 | 25.41× | 2.17× | 156.28× | 3.17× | 103.72× | 2.94× |
| wideSparse | 12 | 26.75× | 1.33× | 274.38× | 1.40× | 163.27× | 1.14× |

On manySparse at one native worker, label prediction improved
6.08× over prior GoAI and 2.61× over the SciPy CSR comparison.
Probabilities improved 3.66× and 1.19× respectively. The index
adds fitting work. Native wideSparse fitting took about 8% longer
at both worker limits. SciPy still led one-worker wideSparse
prediction and soft probability scoring at both worker limits.

## Verification

The [tests](../../../../../classic/nb_exclusive_test.go) mix confident
predictions, competing indicators and missing evidence across full
and partial tiles. They check dense and CSR fits, refitting on dense
features, and nonfinite and extreme queries. Both APIs exported
identical parameter, label and probability files to their respective
prior builds on all eight cases at both worker limits.

The external driver checks labels exactly, fitted parameters to
absolute tolerance 1e-9 and probabilities to 1e-9 except on the
32-class case. The existing 5e-6 allowance there covers the effect
of very small smoothed variances. See the [native one](ne-1.txt),
[native twelve](ne-12.txt), [portable one](nepurego-1.txt) and
[portable twelve](nepurego-12.txt) logs for individual samples.

## Reproduction

Run at the repository root with the packages above and threadpoolctl.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" 4f502f44f
for tag in '' purego;do
 (cd "$tmp/prior" && go test -tags="$tag" -c ./classic -o "$tmp/nebase$tag.test")
done
git worktree remove "$tmp/prior"
mkdir -p $tmp/nebase $tmp/nenew
for tag in '' purego;do
go test -tags="$tag" -c ./classic -o $tmp/nenew$tag.test
for p in 1 12;do
 for suite in SparseNB CSRNB;do
  for phase in base new;do
   GOAI_SPARSE_NB=$tmp/ne$phase GOMAXPROCS=$p $tmp/ne$phase$tag.test -test.run "^TestExport$suite$"
  done
  diff -qr $tmp/nebase $tmp/nenew
 done
 for phase in base new new base base new;do
 echo $phase
 GOMAXPROCS=$p $tmp/ne$phase$tag.test -test.run '^$' -test.bench '^Benchmark(Sparse|CSR)NB$' -test.benchmem -test.benchtime 100ms
 done > $tmp/ne$tag-$p.txt
done
done
for p in 1 12;do
 VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/nb_sparse_compare.py $tmp/nenew.test --workers $p --rounds 3 > $tmp/ne-$p.csv
done
```
