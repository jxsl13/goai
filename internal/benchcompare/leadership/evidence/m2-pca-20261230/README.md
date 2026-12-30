# PCA on tall and wide matrices

Measured December 30, 2026 on an Apple M2 Pro, Go 1.27.5 darwin/arm64,
NumPy 2.5.1 and scikit-learn 1.9.0. All rows use deterministic Gaussian
blobs from spatialData, exported once to round-trip CSV. Each fit starts
from a fresh estimator. Data creation, file I/O and checks are untimed.
Libraries use default thread settings on the same shared computer.

## Comparison with scikit-learn

[Three runs](scikit-learn.txt) each measured the median of nine fits
after one warm-up. Times and ratios are medians across the three runs.
Ratios divide scikit-learn time by GoAI time before rounding.

| Samples × features | Components | GoAI ms | Full SVD ms | vs full | Auto ms | vs auto | Solver selected by auto |
|---|---:|---:|---:|---:|---:|---:|---|
| 4000 × 40 | 10 | 0.452 | 3.078 | 6.58× | 0.360 | 0.80× | covariance_eigh |
| 512 × 128 | 20 | 1.644 | 4.902 | 2.99× | 1.298 | 0.80× | randomized |
| 128 × 256 | 32 | 1.576 | 3.467 | 2.22× | 3.456 | 2.20× | full |
| 64 × 512 | 16 | 0.414 | 2.029 | 4.91× | 0.949 | 2.29× | randomized |
| 32 × 1024 | 10 | 0.192 | 1.430 | 7.50× | 1.198 | 6.24× | randomized |

The automatic solver led on the two tall fixtures. The full SVD comparison
checks every eigenvalue and direction. Maximum relative variance error
was 2.2e-14. Absolute component cosines were within 1e-9 of one.
The automatic solver sometimes used randomized SVD, which gave different
directions and up to 6.23% relative variance discrepancy versus GoAI.
The harness reports both timings and errors for this approximate solver.

## Comparison with earlier GoAI

[Go benchmarks](go-paired.txt) alternated the preceding and updated binaries
three times each using a 200 ms benchmark target. Both use the same test
fixtures. The preceding implementation at 1101b00bf formed a feature-size
covariance matrix and computed all eigenvectors. Ratios divide the two
median times. Each of the slowest baseline measurements took one iteration.

| Samples × features | Before ms | After ms | Speedup | Before bytes/fit | After bytes/fit |
|---|---:|---:|---:|---:|---:|
| 4000 × 40 | 0.610 | 0.346 | 1.77× | 3,642,050 | 57,480 |
| 512 × 128 | 3.690 | 1.420 | 2.60× | 1,376,748 | 1,539,442 |
| 128 × 256 | 34.444 | 1.470 | 23.43× | 3,039,353 | 1,254,846 |
| 64 × 512 | 377.641 | 0.469 | 805.54× | 10,890,472 | 580,414 |
| 32 × 1024 | 3567.639 | 0.219 | 16276.47× | 42,827,944 | 493,945 |

Wide data benefits most because the eigensolver now works on a matrix
whose side length is the number of samples. When projecting back would
amplify roundoff or lose null-space components, a Householder QR reduction
provides an orthonormal basis. For a small number of requested components,
saving rotations can trade memory for speed, as on the 512 × 128 fixture.
Go tests cover degenerate data, residuals, orthogonality, clustered spectra,
scalar accumulation order and incomplete groups of four observations.

## Reproduction

From the repository root with scikit-learn and NumPy installed, run

```sh
go test ./classic ./internal/linalg
go test -race -short ./classic ./internal/linalg
go test -tags purego ./classic ./internal/linalg
GOEXPERIMENT=simd go test ./classic ./internal/linalg
go test ./classic -run '^$' -bench '^BenchmarkPCAGeometry$' -benchmem -count=3 -benchtime=200ms
for i in 1 2 3; do python3 internal/benchcompare/pca_compare.py || exit 1; done
```
