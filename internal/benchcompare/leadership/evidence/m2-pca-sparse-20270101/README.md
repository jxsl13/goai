# Centered PCA on sparse samples

Apple M2 Pro, Go 1.27.5 darwin/arm64, NumPy 2.5.1, SciPy 1.18.0
and scikit-learn 1.9.0. See the [API example](../../../../../classic/example_test.go)
and [fixtures](../../../../../classic/pca_sparse_workload_test.go).

## Method

FitCSR treats missing entries as zero. The existing Fit method tries
compression for at least 64 rows with 64 to 4096 columns. The scan
checks every row before accepting. A row can have up to 32 nonzeros
and total occupancy can be at most one eighth.

Empty columns contribute only null directions. The solver drops them,
solves in the smaller of active feature space and sample space, and
restores the original coordinates. It explicitly centers columns with
more than half of the rows populated. For other columns, Cauchy-Schwarz
bounds the squared mean by half the raw second moment. Sparse outer
products can therefore be corrected for the mean without catastrophic
cancellation of the diagonal. Rounding can differ from dense centering.

The wide solver builds feature postings to accumulate sample products
and recover components. For weak or null directions, Householder QR
can still require a dense matrix of samples by active columns. The
eigensolve uses quadratic workspace in the smaller dimension. The
model stores a dense mean and dense components.

## Measurements

Each case uses PCG seeds 792 and 171. Rows draw four to twelve feature
positions with replacement and Gaussian values scaled by column.
Inactive uses 128 positions spread across 768 columns. Offset includes
a common feature near one million. Control is fully populated.

Go columns show median milliseconds for three interleaved 120 ms
samples per implementation. The dense ratio divides the time at
4bf6b1524 by the new dense time including compression. CSR columns
assume compressed data on entry. Times include validation. Log files
include allocation traffic after warm-up, excluding retained pools.

The [comparison driver](../../../pca_sparse_compare.py) measures GoAI
CSR again alongside scikit-learn PCA with ARPACK and a SciPy Gram
solver using eigh for the requested subset. Both start from CSR and
return centered means, variances and components. The SciPy control
explicitly translates dense columns and uses the smaller matrix
orientation. It retains empty features. Python medians use three timed
fits after warm-up. The last two columns divide each external time by
the GoAI CSR time in this separate run. Ratios above one favor GoAI.
Worker counts limit GOMAXPROCS and native thread pools. They do not
guarantee that every solver uses every worker.

| Case | Build | Workers | Prior ms | Dense ms | Dense ratio | CSR ms | sklearn / CSR | SciPy / CSR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| narrow | native | 1 | 2.228 | 1.745 | 1.28× | 0.538 | 28.02× | 2.44× |
| tall | native | 1 | 7.586 | 3.436 | 2.21× | 2.130 | 8.47× | 1.75× |
| scattered | native | 1 | 15.679 | 9.481 | 1.65× | 8.638 | 1.59× | 1.12× |
| inactive | native | 1 | 44.597 | 1.195 | 37.33× | 0.827 | 7.85× | 38.49× |
| wide | native | 1 | 2.104 | 0.869 | 2.42× | 0.796 | 4.23× | 1.38× |
| offset | native | 1 | 2.386 | 1.355 | 1.76× | 0.885 | 8.63× | 1.86× |
| control | native | 1 | 1.546 | 1.587 | 0.97× | 1.814 | 26.76× | 1.02× |
| narrow | native | 12 | 1.234 | 0.878 | 1.41× | 0.519 | 27.74× | 2.43× |
| tall | native | 12 | 3.982 | 2.355 | 1.69× | 1.969 | 8.96× | 1.88× |
| scattered | native | 12 | 11.375 | 8.399 | 1.35× | 8.046 | 1.75× | 1.19× |
| inactive | native | 12 | 39.525 | 0.944 | 41.85× | 0.806 | 8.16× | 38.76× |
| wide | native | 12 | 2.042 | 0.867 | 2.35× | 0.799 | 4.22× | 1.38× |
| offset | native | 12 | 1.431 | 1.060 | 1.35× | 0.883 | 8.30× | 1.78× |
| control | native | 12 | 1.094 | 1.087 | 1.01× | 1.355 | 34.53× | 1.25× |
| narrow | purego | 1 | 8.196 | 2.520 | 3.25× | 0.639 | 22.74× | 2.01× |
| tall | purego | 1 | 9.942 | 6.052 | 1.64× | 4.148 | 4.28× | 0.88× |
| scattered | purego | 1 | 27.168 | 21.059 | 1.29× | 19.725 | 0.71× | 0.49× |
| inactive | purego | 1 | 92.447 | 2.015 | 45.88× | 1.392 | 4.72× | 22.38× |
| wide | purego | 1 | 2.755 | 1.486 | 1.85× | 1.362 | 2.48× | 0.81× |
| offset | purego | 1 | 2.478 | 2.103 | 1.18× | 1.459 | 5.20× | 1.08× |
| control | purego | 1 | 1.898 | 1.921 | 0.99× | 2.184 | 20.77× | 0.76× |
| narrow | purego | 12 | 2.160 | 1.080 | 2.00× | 0.648 | 23.01× | 1.97× |
| tall | purego | 12 | 6.436 | 3.172 | 2.03× | 2.837 | 6.47× | 1.36× |
| scattered | purego | 12 | 17.649 | 14.011 | 1.26× | 13.968 | 1.02× | 0.71× |
| inactive | purego | 12 | 83.407 | 1.226 | 68.01× | 1.081 | 6.14× | 29.03× |
| wide | purego | 12 | 2.330 | 1.131 | 2.06× | 1.079 | 3.14× | 1.02× |
| offset | purego | 12 | 2.028 | 1.326 | 1.53× | 1.171 | 6.92× | 1.47× |
| control | purego | 12 | 1.569 | 1.582 | 0.99× | 1.884 | 25.84× | 0.95× |

Inactive benefited most from reducing the feature count. Scattered
still requires an eigensolve on all 384 columns. The fully dense
control was 3% slower through Fit at one native worker. Prefer Fit
for fully populated data to avoid validating CSR column indices.
SciPy was faster than portable Go on scattered data at both worker
counts. On the native build the smallest advantage over SciPy on
a sparse workload was 1.12× on scattered data at one worker.

| Build | Workers | Go samples | Comparison and errors |
|---|---:|---|---|
| Native | 1 | [log](ps-1.txt) | [CSV](ps-1.csv) |
| Native | 12 | [log](ps-12.txt) | [CSV](ps-12.csv) |
| Pure Go | 1 | [log](pspurego-1.txt) | [CSV](pspurego-1.csv) |
| Pure Go | 12 | [log](pspurego-12.txt) | [CSV](pspurego-12.csv) |

## Correctness and reproduction

The driver compares CSR means, variances and component alignment
against both Go dense fits and each external fit on identical data.
The maximum relative variance difference was 4.57e-13 and the minimum
absolute component cosine exceeded 0.99999999999999 across these fits.
The [package tests](../../../../../classic/pca_csr_test.go) also
check orthonormality, total variance for complete bases and eigenpair
residuals directly against centered samples. This covers repeated
eigenvalues, for which component signs and individual vectors can vary.

From the repository root with the Python dependencies above, run

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 4bf6b1524
cp classic/pca_sparse_workload_test.go "$tmp/base/classic/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./classic -o "$tmp/old$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  (cd classic && "$tmp/new$tag.test" -test.run PCA)
  for p in 1 12; do
    for phase in old new new old old new; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^Benchmark(Sparse|CSR)PCA$' -test.benchmem -test.benchtime 120ms
    done > "$tmp/ps$tag-$p.txt"
    VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/pca_sparse_compare.py \
      "$tmp/old$tag.test" "$tmp/new$tag.test" --workers "$p" --rounds 3 > "$tmp/ps$tag-$p.csv"
  done
done
rm "$tmp/base/classic/pca_sparse_workload_test.go"
git worktree remove "$tmp/base"
```
