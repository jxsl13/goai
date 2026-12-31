# Dense and disjoint-column SVD performance on Apple M2 Pro

Go 1.27.5 darwin/arm64, SciPy 1.18.0, NumPy 2.5.1. All comparisons
use the same seeded float64 inputs. The [previous run](../m2-reduced-svd-20261231/README.md)
describes the 13 original inputs. This run adds dense square matrices
of size 129 (odd) and 320 (large) to the original 192 (square).

The ARM64 implementation applies left reflectors to 16 columns at a
time. Right reflectors reuse the same vector over a strip of rows.
The pseudoinverse uses a vectorized scaled addition on the direct path.
All builds pair independent blocks of rows from the two orthogonal
factors to spread work across threads. Each row visits the reflectors
in the same order at every worker count. The QR step uses a direct
square root for normal finite sums of squares and a scaled hypotenuse
otherwise. The singular values can change slightly with rounding and
the signs or bases of singular vectors can change.

For disjoint columns, a row contains at most one nonzero entry.
The solver records its position and value instead of transposing
the dense matrix and storing an identity factor. It emits only the
nonzero entries in the result. For singular values alone it needs
no row buffer. Contiguous inputs skip runs of eight zeros by testing
their combined bits. This shortcut still scans the entire input
before accepting disjoint columns.

Paired logs contain three interleaved samples per build. Timings and
bytes per operation below are 12-worker native medians. Ratios divide
the median at 587712993 by the current median with matching build and
worker limits. Small differences may reflect shared machine noise.

## Reduced SVD

| Case | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| blocks | 1.406 | 1.388 | 1.00× | 1.01× | 1.00× | 0.98× | 1335287 | 1335284 |
| dependent | 6.840 | 6.842 | 1.00× | 1.00× | 1.00× | 1.00× | 527051 | 527040 |
| edge | 0.768 | 0.658 | 1.16× | 1.17× | 1.05× | 1.06× | 525637 | 525764 |
| large | 35.594 | 25.613 | 1.12× | 1.39× | 1.03× | 1.32× | 4123680 | 4153462 |
| odd | 3.026 | 2.139 | 1.23× | 1.41× | 1.05× | 1.26× | 708257 | 713064 |
| onehot | 1.314 | 0.229 | 6.26× | 5.74× | 6.29× | 5.80× | 8657698 | 4395680 |
| panel | 0.289 | 0.276 | 1.03× | 1.05× | 1.00× | 1.01× | 632935 | 632933 |
| rect | 2.333 | 1.882 | 1.13× | 1.24× | 1.03× | 1.15× | 1455440 | 1457889 |
| reverse | 2.336 | 1.893 | 1.13× | 1.23× | 1.03× | 1.13× | 1455539 | 1457998 |
| small | 0.061 | 0.060 | 1.00× | 1.01× | 1.00× | 1.00× | 14208 | 14208 |
| sparse | 0.946 | 0.932 | 0.99× | 1.02× | 0.98× | 0.98× | 1328144 | 1328145 |
| square | 8.954 | 6.102 | 1.20× | 1.47× | 1.04× | 1.29× | 1490848 | 1501792 |
| tall | 1.178 | 1.126 | 1.03× | 1.05× | 1.01× | 1.01× | 2231248 | 2231240 |
| thin | 0.368 | 0.365 | 0.98× | 1.01× | 1.00× | 0.98× | 1594596 | 1594581 |
| wide | 1.208 | 1.144 | 1.03× | 1.06× | 1.00× | 1.02× | 2231353 | 2231355 |

## Pseudoinverse

| Case | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| blocks | 1.563 | 1.513 | 1.03× | 1.03× | 1.00× | 0.98× | 1204004 | 1204033 |
| dependent | 7.007 | 6.990 | 1.02× | 1.00× | 1.00× | 0.99× | 494069 | 494101 |
| edge | 0.811 | 0.709 | 1.09× | 1.14× | 1.03× | 1.05× | 492472 | 492761 |
| large | 37.544 | 26.687 | 1.27× | 1.41× | 1.03× | 1.31× | 3304304 | 3335198 |
| odd | 3.220 | 2.288 | 1.32× | 1.41× | 1.05× | 1.26× | 569434 | 574155 |
| onehot | 1.418 | 0.218 | 6.09× | 6.52× | 6.18× | 6.64× | 8526424 | 4262272 |
| panel | 0.298 | 0.289 | 1.02× | 1.03× | 1.00× | 1.01× | 627158 | 627319 |
| rect | 2.414 | 1.989 | 1.07× | 1.21× | 1.03× | 1.15× | 1381305 | 1383921 |
| reverse | 2.432 | 1.999 | 1.07× | 1.22× | 1.03× | 1.14× | 1381413 | 1384044 |
| small | 0.064 | 0.064 | 1.00× | 1.00× | 1.00× | 1.00× | 11936 | 11968 |
| sparse | 0.961 | 0.954 | 1.02× | 1.01× | 0.98× | 0.98× | 1196878 | 1196907 |
| square | 9.506 | 6.399 | 1.33× | 1.49× | 1.03× | 1.29× | 1195744 | 1206709 |
| tall | 1.195 | 1.157 | 1.02× | 1.03× | 1.01× | 1.02× | 2212410 | 2212565 |
| thin | 0.366 | 0.371 | 0.99× | 0.99× | 1.00× | 0.98× | 1593683 | 1593854 |
| wide | 1.225 | 1.160 | 1.02× | 1.06× | 1.01× | 1.01× | 2212511 | 2212688 |

## Spectral norm

| Case | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| blocks | 1.072 | 1.078 | 1.00× | 1.00× | 1.00× | 0.96× | 545327 | 545328 |
| dependent | 6.648 | 6.660 | 1.00× | 1.00× | 1.00× | 1.00× | 328192 | 328197 |
| edge | 0.444 | 0.372 | 1.19× | 1.19× | 1.10× | 1.09× | 195056 | 195056 |
| large | 12.973 | 10.935 | 1.18× | 1.19× | 1.08× | 1.08× | 838241 | 838241 |
| odd | 1.294 | 0.987 | 1.31× | 1.31× | 1.12× | 1.12× | 147552 | 147552 |
| onehot | 0.283 | 0.129 | 2.15× | 2.20× | 2.21× | 2.20× | 3296 | 3296 |
| panel | 0.175 | 0.166 | 1.03× | 1.05× | 1.01× | 1.01× | 401943 | 401942 |
| rect | 1.294 | 1.113 | 1.16× | 1.16× | 1.07× | 1.07× | 509552 | 509552 |
| reverse | 1.300 | 1.124 | 1.16× | 1.16× | 1.06× | 1.06× | 509664 | 509664 |
| small | 0.057 | 0.058 | 1.02× | 1.00× | 1.00× | 1.00× | 5184 | 5184 |
| sparse | 0.838 | 0.839 | 0.99× | 1.00× | 0.98× | 0.97× | 540880 | 540880 |
| square | 3.569 | 2.755 | 1.29× | 1.30× | 1.09× | 1.10× | 305888 | 305888 |
| tall | 0.645 | 0.607 | 1.04× | 1.06× | 1.02× | 1.07× | 1321424 | 1321407 |
| thin | 0.227 | 0.227 | 1.00× | 1.00× | 0.99× | 0.99× | 1067380 | 1067372 |
| wide | 0.655 | 0.609 | 1.03× | 1.08× | 1.00× | 1.03× | 1321522 | 1321536 |

## NumPy and SciPy

Independent three-sample medians in milliseconds on the same float64
inputs. GOMAXPROCS, VECLIB_MAXIMUM_THREADS and native thread pool limits
match. Python measures one call per sample after warmup. Go uses a
120 ms benchmark target. Both references compute reduced SVD and use
a relative pseudoinverse cutoff of 1e-15. Spectral norms use NumPy
norm with ord=2 and the largest value from SciPy svdvals.

| Case | Operation | GoAI 1 | NumPy 1 | SciPy 1 | GoAI 12 | NumPy 12 | SciPy 12 |
|---|---|---:|---:|---:|---:|---:|---:|
| blocks | svd | 5.824 | 4.216 | 4.398 | 1.433 | 4.337 | 4.504 |
| blocks | pinv | 6.038 | 4.301 | 4.489 | 1.551 | 4.417 | 4.600 |
| blocks | norm2 | 5.532 | 2.391 | 2.571 | 1.096 | 2.465 | 2.623 |
| dependent | svd | 9.034 | 0.777 | 0.779 | 6.878 | 0.777 | 0.779 |
| dependent | pinv | 9.217 | 0.808 | 0.811 | 6.968 | 0.809 | 0.815 |
| dependent | norm2 | 8.693 | 0.380 | 0.379 | 6.684 | 0.381 | 0.378 |
| edge | svd | 0.734 | 0.787 | 0.791 | 0.669 | 0.789 | 0.794 |
| edge | pinv | 0.897 | 0.825 | 0.821 | 0.717 | 0.821 | 0.825 |
| edge | norm2 | 0.373 | 0.405 | 0.404 | 0.375 | 0.407 | 0.405 |
| large | svd | 31.817 | 9.491 | 9.478 | 25.733 | 9.481 | 9.480 |
| large | pinv | 37.270 | 9.696 | 9.701 | 26.774 | 9.744 | 9.969 |
| large | norm2 | 10.925 | 5.785 | 5.840 | 10.943 | 5.779 | 5.844 |
| odd | svd | 2.454 | 1.532 | 1.556 | 2.138 | 1.573 | 1.570 |
| odd | pinv | 2.963 | 1.607 | 1.603 | 2.283 | 1.614 | 1.614 |
| odd | norm2 | 0.992 | 0.859 | 0.853 | 0.990 | 0.860 | 0.858 |
| onehot | svd | 0.212 | 18.288 | 20.831 | 0.229 | 19.305 | 21.674 |
| onehot | pinv | 0.214 | 19.102 | 21.617 | 0.217 | 20.323 | 22.933 |
| onehot | norm2 | 0.128 | 9.067 | 11.561 | 0.127 | 9.909 | 12.305 |
| panel | svd | 0.421 | 0.461 | 0.467 | 0.281 | 0.470 | 0.477 |
| panel | pinv | 0.435 | 0.502 | 0.508 | 0.289 | 0.512 | 0.515 |
| panel | norm2 | 0.239 | 0.239 | 0.239 | 0.166 | 0.241 | 0.241 |
| rect | svd | 2.484 | 2.476 | 2.652 | 1.899 | 2.542 | 2.706 |
| rect | pinv | 3.039 | 2.535 | 2.717 | 2.010 | 2.601 | 2.785 |
| rect | norm2 | 1.113 | 1.309 | 1.471 | 1.121 | 1.344 | 1.494 |
| reverse | svd | 2.493 | 3.427 | 3.271 | 1.908 | 3.528 | 3.363 |
| reverse | pinv | 3.038 | 3.476 | 3.320 | 2.026 | 3.552 | 3.422 |
| reverse | norm2 | 1.123 | 1.696 | 1.680 | 1.127 | 1.734 | 1.720 |
| small | svd | 0.062 | 0.048 | 0.047 | 0.062 | 0.047 | 0.047 |
| small | pinv | 0.065 | 0.054 | 0.057 | 0.065 | 0.056 | 0.058 |
| small | norm2 | 0.058 | 0.024 | 0.020 | 0.058 | 0.025 | 0.020 |
| sparse | svd | 0.932 | 1.780 | 1.953 | 0.935 | 1.792 | 1.968 |
| sparse | pinv | 0.946 | 1.863 | 2.040 | 0.952 | 1.880 | 2.053 |
| sparse | norm2 | 0.829 | 1.291 | 1.471 | 0.838 | 1.311 | 1.469 |
| square | svd | 7.438 | 3.265 | 3.267 | 6.165 | 3.260 | 3.262 |
| square | pinv | 8.817 | 3.324 | 3.327 | 6.480 | 3.313 | 3.332 |
| square | norm2 | 2.766 | 1.917 | 1.921 | 2.765 | 1.917 | 1.923 |
| tall | svd | 2.032 | 2.282 | 2.745 | 1.125 | 2.512 | 3.009 |
| tall | pinv | 2.127 | 2.369 | 2.826 | 1.168 | 2.630 | 3.037 |
| tall | norm2 | 1.016 | 1.205 | 1.660 | 0.615 | 1.329 | 1.759 |
| thin | svd | 0.520 | 0.587 | 0.548 | 0.368 | 0.602 | 0.564 |
| thin | pinv | 0.535 | 0.702 | 0.661 | 0.372 | 0.717 | 0.677 |
| thin | norm2 | 0.348 | 0.337 | 0.324 | 0.229 | 0.356 | 0.340 |
| wide | svd | 2.060 | 4.218 | 3.943 | 1.134 | 4.335 | 4.143 |
| wide | pinv | 2.130 | 4.255 | 3.987 | 1.173 | 4.414 | 4.085 |
| wide | norm2 | 1.044 | 2.037 | 2.035 | 0.627 | 2.116 | 2.112 |

## Accuracy and tradeoffs

GoAI led both references on all 21 dense rectangular comparisons at
12 workers and 16 of 21 at one worker. Both references led on all nine
dense square comparisons at both worker counts. For 192×192 SVD at
12 workers the paired median fell from 8.954 to 6.102 ms while allocated
bytes increased by 0.73% for worker scratch.

Across the ten dense inputs, relative reconstruction error was below
5.8e-15, relative pseudoinverse residual below 1.7e-14 and relative
errors against the two references below 7e-14. The comparison script
checks all 15 cases including the original near-dependent pseudoinverse
tolerance of 1e-6. All exports matched byte for byte between one and
12 workers within each of the native and pure-Go builds. The five
control cases retained identical native factors and pseudoinverses
compared with the previous build.

## Reproduction

Run from the repository root with NumPy, SciPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 587712993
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
