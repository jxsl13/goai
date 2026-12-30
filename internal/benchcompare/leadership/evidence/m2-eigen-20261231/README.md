# Symmetric eigendecomposition on Apple M2 Pro

Go 1.27.5 darwin/arm64, NumPy 2.5.1 and SciPy 1.18.0.
Fixtures use the same seeded float64 symmetric inputs. Full measures
the public Eigh API including validation and conversion to ascending
column eigenvectors. Top measures the internal SymEigTop kernel used by
PCA, returning the largest k eigenpairs in descending order. Timing
excludes input construction and correctness checks.

## External comparisons

Median milliseconds at a 12-worker limit. Go uses three 100 ms benchmark
samples. Python uses three calls after warm-up. GOMAXPROCS controls Go.
VECLIB_MAXIMUM_THREADS and threadpoolctl limit native thread counts.

| 512×512 input | Request | GoAI | SciPy | NumPy |
| --- | --- | ---: | ---: | ---: |
| Dense | Full | 44.724 | 31.060 | 21.242 |
| Dense | Top 32 | 31.855 | 18.797 | |
| 32×32 diagonal blocks | Full | 4.386 | 20.316 | 16.241 |
| 32×32 diagonal blocks | Top 24 | 2.948 | 11.391 | |
| Diagonal | Full | 0.769 | 18.912 | 15.459 |
| Diagonal | Top 16 | 0.257 | 10.801 | |
| Tridiagonal | Full | 16.954 | 37.577 | 16.917 |
| Tridiagonal | Top 16 | 10.661 | 14.490 | |

SciPy uses eigh with subset_by_index for partial requests. NumPy is
included for full decomposition. SciPy's specialized eigh_tridiagonal,
given only the two pre-extracted diagonals, took 1.921 ms for all pairs
and 3.901 ms for the top 16. NumPy and SciPy led on most unstructured
dense inputs. See [one worker](comparison-1.csv) and [12 workers](comparison-12.csv).

The driver checks eigenvalues within absolute and relative tolerances
of 1e-11, the relative residual of AV − VΛ and the Frobenius norm of
VᵀV − I. The largest measured residual was below 6.42e-15 and the
largest orthogonality error was below 2.62e-13.

## Paired Go results

All 16 medians improved at [one worker](paired-1.txt) and
[12 workers](paired-12.txt). At 12 workers, dense 512×512 Eigh fell
from 423.81 to 42.49 ms and allocated 5.34 MB versus 12.64 MB. The
block-diagonal case fell from 328.12 to 4.40 ms. The top-32 dense
case fell from 53.69 to 29.26 ms. In a separate [pure Go run](paired-pure.txt)
all 16 medians also improved. All eight exported fixtures matched their
respective baseline builds byte for byte. The native baseline used
8e7eed299 and the portable baseline used 096efc4fa. The intervening
merge changed no linear algebra or classical ML source.

[End-to-end PCA fitting](pca.txt) uses seven 160 ms samples per build
because the first three were noisy. At 12 workers, fitting 20 components
to 512×128 inputs improved from 1.559 to 1.358 ms. The 64×512 case was
nearly unchanged. The 32×1024 case rose from 0.243 to 0.248 ms.

## Reproduction

```sh
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 096efc4fa
cp linalg/eigen_workload_test.go "$tmp/base/linalg/"
for tag in normal purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./linalg -o "$tmp/before.test")
  go test -tags "$tag" -c ./linalg -o "$tmp/after.test"
  for phase in before after; do
    mkdir -p "$tmp/$phase"
    GOAI_EIGEN_DIR="$tmp/$phase" "$tmp/$phase.test" -test.run '^TestExportEigen$'
  done
  diff -qr "$tmp/before" "$tmp/after"
  for w in 1 12; do
    if [ "$tag" = purego ] && [ "$w" = 1 ]; then continue; fi
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkEigenWorkload$' -test.benchmem -test.benchtime=100ms
    done
    if [ "$tag" = normal ]; then
      VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_eigen.py "$tmp/after.test" --workers "$w"
    fi
  done
done
(cd "$tmp/base" && go test -c ./classic -o "$tmp/before-pca.test")
go test -c ./classic -o "$tmp/after-pca.test"
for phase in before after after before before after after before before after after before before after; do
  echo "$phase"
  GOMAXPROCS=12 "$tmp/$phase-pca.test" -test.run '^$' -test.bench '^BenchmarkPCAGeometry$' -test.benchmem -test.benchtime=160ms
done
rm "$tmp/base/linalg/eigen_workload_test.go"
git worktree remove "$tmp/base"
```
