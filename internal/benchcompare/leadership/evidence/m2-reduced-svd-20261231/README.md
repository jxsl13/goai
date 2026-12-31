# Dense SVD and related operations on Apple M2 Pro

Go 1.27.5 darwin/arm64, SciPy 1.18.0, NumPy 2.5.1. The input matrices
use fixed seeds and float64 entries. The dense shapes below exercise the
new path. The smaller and structured cases check existing behavior.

| Case | Shape | Input |
|---|---|---|
| thin | 8192 × 8 | Dense |
| panel | 1025 × 25 | Dense with a partial panel |
| tall | 2048 × 48 | Dense |
| wide | 48 × 2048 | Dense |
| rect | 512 × 96 | Dense |
| reverse | 96 × 512 | Dense |
| edge | 256 × 64 | Dense at the 4 to 1 aspect ratio |
| square | 192 × 192 | Dense |
| small | 32 × 16 | Dense control |
| onehot | 4096 × 128 | Disjoint columns |
| sparse | 512 × 128 | Every eighth column retained |
| blocks | 512 × 128 | Eight independent groups |
| dependent | 256 × 64 | Paired copies with perturbations of order 1e-8 |

The numerical path first orients wide inputs as tall matrices. For
rectangular inputs, Householder QR compresses the problem to a square R.
Very tall matrices use fixed row blocks followed by QR on the stack of
triangular factors. The solver reduces the square factor to bidiagonal
form and applies implicit shifted QR. The projection back to the original
rows uses the stored reflectors. Only the singular values are needed for
spectral norm, rank and condition number.

The implementation retains direct Jacobi for extreme scales, failed
iterations and singular value ratios below 1e-4. The preliminary QR
can still cost time and memory when the solver falls back. Singular
vectors may have different signs or bases in repeated subspaces.

Each paired log contains three samples per build in alternating order
using 120 ms targets. Times and allocation traffic are native 12-worker
medians. Ratios divide the median from c2b3c1f0b by the new median at
matching worker limits and build tags. Timing variation on a shared
machine is particularly visible in short measurements.

## Reduced SVD

| Case | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| blocks | 1.513 | 1.697 | 1.01× | 0.89× | 1.01× | 1.01× | 1335285 | 1335285 |
| dependent | 6.742 | 7.135 | 0.99× | 0.95× | 0.97× | 0.94× | 335792 | 527040 |
| edge | 4.911 | 0.817 | 7.84× | 6.01× | 6.51× | 5.06× | 335232 | 525635 |
| onehot | 1.419 | 1.487 | 0.89× | 0.95× | 1.01× | 0.96× | 8657702 | 8657697 |
| panel | 2.841 | 0.289 | 7.05× | 9.83× | 4.34× | 7.28× | 440406 | 632935 |
| rect | 15.577 | 2.369 | 10.37× | 6.57× | 7.95× | 4.93× | 946340 | 1455425 |
| reverse | 15.029 | 2.484 | 10.27× | 6.05× | 7.66× | 4.74× | 946450 | 1455548 |
| small | 0.063 | 0.064 | 1.01× | 0.99× | 1.00× | 0.94× | 14208 | 14208 |
| sparse | 0.996 | 0.976 | 1.08× | 1.02× | 1.01× | 0.96× | 1328145 | 1328144 |
| square | 27.127 | 9.098 | 6.57× | 2.98× | 5.40× | 2.04× | 1201712 | 1490848 |
| tall | 14.210 | 1.243 | 11.72× | 11.43× | 8.32× | 9.63× | 1617240 | 2231246 |
| thin | 2.129 | 0.370 | 3.75× | 5.75× | 3.79× | 6.80× | 1050947 | 1594587 |
| wide | 13.890 | 1.245 | 11.08× | 11.16× | 8.22× | 9.47× | 1617632 | 2231347 |

## Pseudoinverse

| Case | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| blocks | 1.681 | 1.878 | 1.02× | 0.90× | 1.00× | 1.01× | 1203995 | 1204007 |
| dependent | 6.910 | 7.234 | 0.99× | 0.96× | 0.97× | 0.94× | 302800 | 494069 |
| edge | 5.101 | 0.868 | 7.16× | 5.88× | 6.12× | 5.00× | 302244 | 492473 |
| onehot | 1.594 | 1.521 | 0.92× | 1.05× | 1.02× | 1.19× | 8526418 | 8526420 |
| panel | 2.940 | 0.302 | 7.27× | 9.73× | 4.51× | 7.30× | 434805 | 627160 |
| rect | 15.694 | 2.489 | 9.31× | 6.31× | 7.63× | 4.91× | 873063 | 1381300 |
| reverse | 15.048 | 2.493 | 8.94× | 6.03× | 7.34× | 4.72× | 872497 | 1381413 |
| small | 0.069 | 0.067 | 0.99× | 1.03× | 0.99× | 0.93× | 11920 | 11936 |
| sparse | 1.014 | 1.004 | 1.06× | 1.01× | 0.99× | 0.95× | 1196862 | 1196877 |
| square | 27.248 | 10.248 | 5.36× | 2.66× | 4.72× | 2.08× | 906576 | 1195736 |
| tall | 14.663 | 1.283 | 12.22× | 11.43× | 8.57× | 9.69× | 1598560 | 2212413 |
| thin | 2.391 | 0.375 | 4.41× | 6.37× | 4.20× | 6.96× | 1050312 | 1593678 |
| wide | 14.389 | 1.288 | 11.31× | 11.17× | 8.62× | 9.83× | 1598976 | 2212529 |

## Spectral norm

| Case | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| blocks | 1.182 | 1.364 | 0.99× | 0.87× | 0.99× | 1.03× | 545329 | 545328 |
| dependent | 6.544 | 6.871 | 0.99× | 0.95× | 0.98× | 0.93× | 136944 | 328192 |
| edge | 4.726 | 0.458 | 14.16× | 10.32× | 12.86× | 8.65× | 136387 | 195056 |
| onehot | 0.291 | 0.295 | 0.97× | 0.99× | 1.10× | 1.00× | 3296 | 3296 |
| panel | 2.771 | 0.182 | 12.13× | 15.24× | 8.27× | 12.77× | 215570 | 401944 |
| rect | 14.844 | 1.326 | 22.01× | 11.19× | 18.38× | 8.12× | 402528 | 509552 |
| reverse | 14.368 | 1.332 | 21.17× | 10.79× | 17.70× | 7.85× | 402640 | 509664 |
| small | 0.061 | 0.060 | 1.03× | 1.02× | 0.99× | 0.93× | 5184 | 5184 |
| sparse | 0.901 | 0.876 | 1.05× | 1.03× | 0.99× | 0.92× | 540880 | 540882 |
| square | 23.857 | 3.692 | 14.51× | 6.46× | 12.03× | 4.84× | 311682 | 305888 |
| tall | 14.118 | 0.648 | 23.28× | 21.78× | 17.91× | 18.26× | 792192 | 1321423 |
| thin | 2.214 | 0.233 | 5.14× | 9.50× | 5.83× | 10.75× | 525080 | 1067422 |
| wide | 14.727 | 0.679 | 21.11× | 21.70× | 17.80× | 17.88× | 792619 | 1321532 |

## NumPy and SciPy

Independent three-sample medians in milliseconds on the same float64
inputs. GOMAXPROCS, VECLIB_MAXIMUM_THREADS and native thread pool limits
match. Python measures one call per sample after warmup. Go uses a
120 ms benchmark target. Both references compute reduced SVD and use
a relative pseudoinverse cutoff of 1e-15. Spectral norms use NumPy
norm with ord=2 and the largest value from SciPy svdvals.

| Case | Operation | GoAI 1 | NumPy 1 | SciPy 1 | GoAI 12 | NumPy 12 | SciPy 12 |
|---|---|---:|---:|---:|---:|---:|---:|
| blocks | svd | 5.910 | 4.263 | 4.429 | 1.438 | 4.405 | 4.600 |
| blocks | pinv | 6.289 | 4.331 | 4.518 | 1.616 | 4.514 | 4.695 |
| blocks | norm2 | 5.605 | 2.402 | 2.585 | 1.097 | 2.519 | 2.672 |
| dependent | svd | 9.259 | 0.779 | 0.786 | 6.969 | 0.790 | 0.811 |
| dependent | pinv | 9.600 | 0.878 | 0.827 | 7.148 | 0.819 | 0.837 |
| dependent | norm2 | 8.776 | 0.382 | 0.384 | 6.778 | 0.382 | 0.380 |
| edge | svd | 0.896 | 0.790 | 0.796 | 0.796 | 0.806 | 0.816 |
| edge | pinv | 0.999 | 0.824 | 0.824 | 0.842 | 0.829 | 0.838 |
| edge | norm2 | 0.448 | 0.410 | 0.403 | 0.451 | 0.409 | 0.404 |
| onehot | svd | 1.336 | 19.044 | 21.441 | 1.365 | 20.314 | 22.618 |
| onehot | pinv | 1.326 | 19.677 | 22.251 | 1.436 | 21.921 | 23.930 |
| onehot | norm2 | 0.287 | 9.274 | 11.678 | 0.285 | 10.334 | 12.792 |
| panel | svd | 0.437 | 0.467 | 0.476 | 0.295 | 0.472 | 0.476 |
| panel | pinv | 0.450 | 0.521 | 0.511 | 0.295 | 0.513 | 0.566 |
| panel | norm2 | 0.251 | 0.248 | 0.244 | 0.179 | 0.246 | 0.243 |
| rect | svd | 2.813 | 2.542 | 2.689 | 2.381 | 2.600 | 2.757 |
| rect | pinv | 3.278 | 2.567 | 2.715 | 2.491 | 2.668 | 2.810 |
| rect | norm2 | 1.302 | 1.316 | 1.468 | 1.322 | 1.345 | 1.492 |
| reverse | svd | 2.830 | 3.515 | 3.327 | 2.419 | 3.612 | 3.401 |
| reverse | pinv | 3.281 | 3.494 | 3.332 | 2.507 | 3.601 | 3.448 |
| reverse | norm2 | 1.316 | 1.706 | 1.687 | 1.327 | 1.786 | 1.770 |
| small | svd | 0.064 | 0.047 | 0.047 | 0.063 | 0.049 | 0.051 |
| small | pinv | 0.067 | 0.055 | 0.057 | 0.067 | 0.057 | 0.059 |
| small | norm2 | 0.060 | 0.026 | 0.020 | 0.060 | 0.026 | 0.020 |
| sparse | svd | 0.941 | 1.809 | 1.992 | 0.965 | 1.854 | 1.981 |
| sparse | pinv | 0.980 | 1.892 | 2.065 | 0.990 | 1.906 | 2.053 |
| sparse | norm2 | 0.884 | 1.317 | 1.473 | 0.872 | 1.309 | 1.496 |
| square | svd | 9.036 | 3.273 | 3.270 | 9.038 | 3.328 | 3.366 |
| square | pinv | 11.849 | 3.321 | 3.350 | 9.647 | 3.359 | 3.410 |
| square | norm2 | 3.632 | 1.930 | 1.926 | 3.612 | 1.926 | 1.938 |
| tall | svd | 2.118 | 2.274 | 2.760 | 1.166 | 2.576 | 3.044 |
| tall | pinv | 2.186 | 2.514 | 2.865 | 1.212 | 2.712 | 3.108 |
| tall | norm2 | 1.070 | 1.204 | 1.665 | 0.666 | 1.355 | 1.819 |
| thin | svd | 0.526 | 0.616 | 0.589 | 0.384 | 0.599 | 0.598 |
| thin | pinv | 0.536 | 0.789 | 0.675 | 0.384 | 0.742 | 0.684 |
| thin | norm2 | 0.351 | 0.349 | 0.332 | 0.246 | 0.372 | 0.352 |
| wide | svd | 2.268 | 4.242 | 3.960 | 1.216 | 4.444 | 4.160 |
| wide | pinv | 2.346 | 4.355 | 4.024 | 1.230 | 4.494 | 4.296 |
| wide | norm2 | 1.158 | 2.058 | 2.049 | 0.672 | 2.172 | 2.155 |

## Accuracy and tradeoffs

On the eight dense cases, relative reconstruction residuals stayed below
1.3e-14 and relative errors against either reference stayed below 1.6e-14.
The comparison script checks all 13 fixtures, including the near-dependent
pseudoinverse with its separate 1e-6 tolerance. Native exports matched
byte for byte at 1 and 12 workers. The five control inputs retained
identical factors and pseudoinverses compared with the previous build.

GoAI led both references on 19 of 24 dense operations at 12 workers and
14 of 24 at one worker. Both references led on the square case. The tall
SVD allocated 38% more bytes per call at 12 workers. The near-dependent
SVD paid for QR before falling back, taking 7.135 ms versus 6.742 ms.

## Reproduction

Run from the repository root with NumPy, SciPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" c2b3c1f0b
cp linalg/pinv_workload_test.go "$tmp/base/linalg/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./linalg -o "$tmp/before")
  go test -tags "$tag" -c ./linalg -o "$tmp/after"
  for w in 1 12; do
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase" -test.run '^$' -test.bench '^BenchmarkInverseWorkload$' -test.benchmem -test.benchtime=120ms
    done
    if [ -z "$tag" ]; then
      VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_inverse_workload.py "$tmp/after" --workers "$w"
    fi
  done
done
git -C "$tmp/base" restore linalg/pinv_workload_test.go
git worktree remove "$tmp/base"
```
