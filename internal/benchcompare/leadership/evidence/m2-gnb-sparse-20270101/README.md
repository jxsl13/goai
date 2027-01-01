# Sparse Gaussian naive Bayes

Apple M2 Pro, darwin/arm64, Go 1.27.5, NumPy 2.5.1, SciPy 1.18.0
and scikit-learn 1.9.0. See the [API example](../../../../../classic/example_test.go).

## How it works

FitCSR accumulates means in row order and groups implicit zero
contributions to the centered variance. Each class keeps dense model
parameters. Input conversion is outside the timings for both languages.
Use dense input for fully populated data to avoid validating every CSR
index. The soft case can use dense fitting with CSR queries.

For eligible models, fitting stores two additional floats per class,
the score at zero and a bound on the magnitude of the terms. Prediction
updates the quadratic terms at nonzero coordinates. A label requires
a top-two gap exceeding the rounding allowance. A one-hot posterior
additionally requires a gap large enough for every other exponential
to round to zero. Uncertain queries and joint scores use the ordered
feature reduction. The dense batch path probes four rows before trying
the shortcut. The CSR path can gather 16 rows at a time for replay.

## Paired Go measurements

The [fixtures](../../../../../classic/nb_sparse_workload_test.go) use
PCG seeds 313 and 711. Sparse rows have a perturbed class coordinate
and six background draws with replacement. Overlap omits the class
coordinate and draws from all features. Soft uses dense training and
sparse queries. Control uses dense training and queries.

On wideSparse at one native worker, dense labels improved 7.81× and
probabilities improved 6.77×. At twelve workers the dense topics fit
was 14% slower. Overlap and soft often require full posterior replay.
At twelve native workers both were slower with compressed queries.

Each operation shows median microseconds per batch for the old dense
API at 9eafc461d, the new dense API and the new compressed API. Three
interleaved samples per cell target 100 ms each. Allocation data is in
the [native one](nb-1.txt), [native twelve](nb-12.txt),
[portable one](nbpurego-1.txt) and [portable twelve](nbpurego-12.txt) logs.

| Case | Build | Workers | Fit old | Fit new | Fit CSR | Labels old | Labels new | Labels CSR | Proba old | Proba new | Proba CSR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| binarySparse | native | 1 | 308.7 | 308.5 | 89.5 | 148.9 | 146.6 | 31.2 | 146.9 | 147.8 | 37.4 |
| topics | native | 1 | 1324.5 | 1265.4 | 237.6 | 986.6 | 317.5 | 124.8 | 1026.0 | 331.8 | 140.2 |
| wideSparse | native | 1 | 3416.0 | 3306.9 | 379.6 | 4168.9 | 533.7 | 156.2 | 4188.8 | 618.8 | 250.0 |
| manySparse | native | 1 | 912.2 | 885.9 | 342.1 | 1737.3 | 573.0 | 408.4 | 1940.8 | 965.1 | 812.8 |
| oddSparse | native | 1 | 592.3 | 568.2 | 106.9 | 257.4 | 118.9 | 37.2 | 276.2 | 122.2 | 41.0 |
| overlap | native | 1 | 645.4 | 619.8 | 152.3 | 274.6 | 217.4 | 64.9 | 308.3 | 302.8 | 297.6 |
| soft | native | 1 | 671.3 | 668.1 | 1658.4 | 999.4 | 299.5 | 96.0 | 1028.8 | 987.6 | 1008.7 |
| control | native | 1 | 343.4 | 330.9 | 836.6 | 492.2 | 478.7 | 727.8 | 536.2 | 525.1 | 765.6 |
| binarySparse | native | 12 | 149.0 | 152.8 | 88.0 | 47.9 | 48.7 | 25.2 | 51.0 | 51.0 | 28.7 |
| topics | native | 12 | 445.9 | 508.2 | 230.2 | 177.6 | 90.3 | 50.5 | 185.9 | 98.1 | 62.1 |
| wideSparse | native | 12 | 1904.8 | 1964.6 | 371.4 | 649.9 | 139.2 | 55.1 | 637.4 | 165.5 | 96.5 |
| manySparse | native | 12 | 419.5 | 415.3 | 339.9 | 287.3 | 136.6 | 101.4 | 321.5 | 230.7 | 214.9 |
| oddSparse | native | 12 | 390.0 | 390.4 | 107.7 | 82.6 | 51.8 | 23.6 | 83.1 | 54.8 | 27.2 |
| overlap | native | 12 | 250.4 | 249.1 | 157.2 | 78.8 | 72.4 | 41.6 | 89.0 | 90.9 | 165.4 |
| soft | native | 12 | 240.5 | 256.5 | 1348.6 | 174.6 | 86.8 | 56.5 | 184.1 | 187.4 | 344.6 |
| control | native | 12 | 165.8 | 168.4 | 705.9 | 98.9 | 98.0 | 374.3 | 113.9 | 110.9 | 385.5 |
| binarySparse | purego | 1 | 573.4 | 567.2 | 85.6 | 215.7 | 216.5 | 30.2 | 230.7 | 229.6 | 35.9 |
| topics | purego | 1 | 2302.0 | 2286.5 | 225.6 | 1710.3 | 412.0 | 119.5 | 1732.3 | 426.4 | 133.3 |
| wideSparse | purego | 1 | 5327.5 | 5307.2 | 356.5 | 7251.0 | 791.5 | 148.0 | 7245.5 | 875.3 | 236.5 |
| manySparse | purego | 1 | 1400.8 | 1407.6 | 322.3 | 3425.7 | 640.5 | 399.9 | 3545.0 | 1028.5 | 806.1 |
| oddSparse | purego | 1 | 841.7 | 834.6 | 104.4 | 407.3 | 160.9 | 36.8 | 415.5 | 165.2 | 40.4 |
| overlap | purego | 1 | 1148.5 | 1144.7 | 149.6 | 444.6 | 281.4 | 64.2 | 456.9 | 457.2 | 473.6 |
| soft | purego | 1 | 1161.0 | 1165.0 | 2162.5 | 1691.9 | 390.2 | 94.6 | 1712.9 | 1709.0 | 1742.9 |
| control | purego | 1 | 587.8 | 586.5 | 1089.3 | 868.3 | 868.0 | 1125.7 | 882.5 | 883.9 | 1135.3 |
| binarySparse | purego | 12 | 278.2 | 278.5 | 84.7 | 59.4 | 59.6 | 30.3 | 64.5 | 64.6 | 33.7 |
| topics | purego | 12 | 746.3 | 832.1 | 221.7 | 271.5 | 105.3 | 64.6 | 289.4 | 112.3 | 76.7 |
| wideSparse | purego | 12 | 2545.4 | 2504.9 | 358.6 | 899.4 | 185.8 | 70.5 | 904.3 | 219.1 | 115.6 |
| manySparse | purego | 12 | 655.7 | 663.6 | 317.9 | 478.2 | 156.7 | 116.7 | 498.8 | 241.0 | 234.6 |
| oddSparse | purego | 12 | 581.4 | 595.1 | 104.0 | 113.6 | 61.6 | 31.3 | 111.8 | 63.3 | 33.2 |
| overlap | purego | 12 | 515.6 | 514.7 | 149.0 | 103.2 | 84.1 | 43.5 | 109.6 | 119.6 | 173.8 |
| soft | purego | 12 | 367.1 | 525.0 | 1448.2 | 269.9 | 105.1 | 59.0 | 279.0 | 298.5 | 480.9 |
| control | purego | 12 | 294.2 | 295.1 | 813.1 | 155.8 | 168.3 | 429.3 | 177.6 | 162.4 | 436.6 |

## External comparisons

The [driver](../../../nb_sparse_compare.py) measures scikit-learn
GaussianNB on dense rows and a SciPy CSR implementation using first
and second moments, a cached quadratic and two sparse-dense products.
The latter assumes well-scaled data. Subtracting squared means can
lose precision. Python medians use three timed calls after warm-up.
Go timings use separate native runs with three 100 ms samples.
Workers set GOMAXPROCS and limit library thread pools. Individual
operations may use fewer threads. See [one worker](nb-1.csv) and
[twelve workers](nb-12.csv) for dimensions, nanoseconds and errors.

Each ratio divides the reference time by GoAI CSR time with the same
worker limit. Ratios above one favor GoAI. The scikit-learn column
includes a difference in representation.

| Case | Workers | sklearn fit | SciPy fit | sklearn labels | SciPy labels | sklearn proba | SciPy proba |
|---|---:|---:|---:|---:|---:|---:|---:|
| binarySparse | 1 | 17.31× | 2.89× | 20.43× | 2.43× | 17.61× | 2.52× |
| control | 1 | 1.55× | 2.30× | 2.40× | 2.58× | 2.18× | 2.31× |
| manySparse | 1 | 4.17× | 0.71× | 17.21× | 0.34× | 4.62× | 0.14× |
| oddSparse | 1 | 7.68× | 1.03× | 19.00× | 1.13× | 10.68× | 0.75× |
| overlap | 1 | 7.58× | 0.93× | 12.07× | 0.94× | 1.95× | 0.19× |
| soft | 1 | 1.50× | 2.34× | 32.22× | 0.65× | 2.62× | 0.08× |
| topics | 1 | 25.70× | 2.18× | 35.47× | 0.71× | 13.54× | 0.38× |
| wideSparse | 1 | 10.97× | 0.55× | 92.88× | 0.45× | 34.81× | 0.24× |
| binarySparse | 12 | 17.28× | 2.88× | 21.29× | 2.47× | 19.28× | 2.74× |
| control | 12 | 2.20× | 3.26× | 5.67× | 6.14× | 5.76× | 6.08× |
| manySparse | 12 | 11.01× | 1.88× | 74.65× | 1.48× | 36.94× | 1.10× |
| oddSparse | 12 | 19.88× | 2.63× | 32.97× | 1.97× | 31.63× | 2.19× |
| overlap | 12 | 18.96× | 2.27× | 26.38× | 2.05× | 7.26× | 0.68× |
| soft | 12 | 2.07× | 3.23× | 74.58× | 1.52× | 12.29× | 0.37× |
| topics | 12 | 26.18× | 2.29× | 66.06× | 1.35× | 57.77× | 1.65× |
| wideSparse | 12 | 28.57× | 1.44× | 265.69× | 1.27× | 162.47× | 1.12× |

The wideSparse label batch at twelve workers took 70 µs with GoAI CSR,
89 µs with SciPy CSR and 18.65 ms with scikit-learn. At one worker
SciPy was faster on this batch. The separate one-worker run also
showed substantial timing variation relative to the paired Go logs.
SciPy led on soft and overlap probabilities at both worker limits.

## Correctness and reproduction

Dense exports of means, smoothed variances, probabilities and labels
matched the baseline byte for byte in all four configurations. CSR
means and labels matched exactly. Grouped variance contributions changed
variances by at most 1.66e-15 and probabilities by at most 1.43e-12.
The package tests also check scores and probabilities against ordered
scalar evaluation for each model.

The comparison driver checks CSR outputs against both external models.
Labels must match exactly. The absolute tolerance is 1e-9 except for
manySparse posteriors, where the observed difference from scikit-learn
was 4.14e-6 even with the original Go probabilities. For that case
the driver uses 5e-6. The CSV files report actual differences.

Run from the repository root with the Python dependencies above.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 9eafc461d
cp classic/nb_sparse_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/old-data" "$tmp/new-data" "$tmp/csr-data"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./classic -o "$tmp/old$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  for p in 1 12; do
    export GOMAXPROCS=$p
    for v in old new; do
      GOAI_SPARSE_NB="$tmp/$v-data" "$tmp/$v$tag.test" -test.run '^TestExportSparseNB$'
    done
    diff -qr "$tmp/old-data" "$tmp/new-data"
    GOAI_SPARSE_NB="$tmp/csr-data" "$tmp/new$tag.test" -test.run '^TestExportCSRNB$'
    python3 - "$tmp" <<'PYTHON'
from pathlib import Path
import sys
import numpy as np

root = Path(sys.argv[1])
for path in (root / "old-data").glob("*.bin"):
    n, d, k, q = map(int, np.fromfile(path, "<i8", 4))
    def read(file):
        values = np.fromfile(file, "<f8", offset=32 + 8*(n+q)*d)
        return np.split(values, [k*d, 2*k*d, 2*k*d+q*k])
    old, csr = read(path), read(root / "csr-data" / path.name)
    np.testing.assert_array_equal(old[0], csr[0])
    np.testing.assert_array_equal(old[3].view("<i8"), csr[3].view("<i8"))
    for a, b in zip(old[1:3], csr[1:3]):
        np.testing.assert_allclose(a, b, atol=1e-9, rtol=0, equal_nan=False)
    print(path.name, *(np.max(abs(a-b)) for a,b in zip(old[1:3],csr[1:3])))
PYTHON
    for phase in old new new old old new; do
      echo "$phase"
      "$tmp/$phase$tag.test" -test.run '^$' -test.bench '^Benchmark(Sparse|CSR)NB$' \
        -test.benchmem -test.benchtime 100ms
    done > "$tmp/nb$tag-$p.txt"
  done
done
for p in 1 12; do
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/nb_sparse_compare.py \
    "$tmp/new.test" --workers "$p" --rounds 3 > "$tmp/nb-$p.csv"
done
rm "$tmp/base/classic/nb_sparse_workload_test.go"
git worktree remove "$tmp/base"
```
