# Classical estimators on Apple M2 Pro

On December 30, 2026, the fully connected DBSCAN case exceeded 1,000× in
three of five runs. Its geometry lets GoAI prove every point is a neighbor
in one scan. This result applies to that special case. On the four other
DBSCAN datasets, median speedups ranged from 10.43× to 25.99×.

| Workload | Rows × features | GoAI ms | scikit-learn ms | Median speedup | Range |
|---|---:|---:|---:|---:|---:|
| DBSCAN, radius 0.1 | 2048 × 1 | 0.307 | 3.144 | 10.43× | 8.90–13.66× |
| DBSCAN, radius 0.5 | 2048 × 2 | 0.209 | 5.479 | 25.99× | 24.57–33.92× |
| DBSCAN, radius 100 | 2048 × 8 | 0.014 | 14.195 | 1045.70× | 872.18–1384.85× |
| DBSCAN, radius 6 | 2048 × 20 | 0.876 | 12.116 | 13.84× | 11.49–17.67× |
| DBSCAN, radius 2 | 4000 × 20 | 0.679 | 9.033 | 12.99× | 12.59–13.95× |
| 5-NN fit and 512 held-out queries | 4000 × 20 | 0.453 | 2.870 | 6.16× | 5.99–6.61× |
| Gaussian naive Bayes | 4000 × 20 | 0.103 | 0.697 | 6.85× | 6.62–7.12× |
| Ordinary least squares | 4000 × 20 | 0.365 | 1.355 | 3.56× | 3.33–5.40× |
| Lloyd K-means | 4000 × 20 | 4.604 | 10.644 | 2.32× | 2.18–2.52× |

[Five runs](runs.txt) used Go 1.27.5 on darwin/arm64, the default build,
NumPy 2.5.1 and scikit-learn 1.9.0. Both libraries used their default thread
settings on a shared machine. These are elapsed times, with no attempt to
equalize worker counts. Each invocation ran Go first, then Python. Each side
warmed up once and timed nine fresh fits including estimator construction.
The table reports the median of the five per-run medians for each time column.
Speedups are the median of the five paired ratios computed before rounding.

The Go fixture generates deterministic Gaussian blobs and exports round-trip
float64 data. Input generation, CSV transfer and verification are untimed.
The comparison includes each library's standard fit outputs. For example,
scikit-learn materializes DBSCAN core samples while GoAI retains core flags.
DBSCAN uses Euclidean distance and five samples. K-means starts from the
first eight rows with one initialization, zero tolerance and a 300-step cap.
OLS uses class IDs as numeric targets. GoAI uses normal equations, which
can be less stable than scikit-learn's least-squares solver on poorly
conditioned data.

Every invocation checks the last fit. DBSCAN labels and core indices,
5-NN predictions and K-means labels must agree exactly. Means, variances,
coefficients, intercept and cluster centers use relative tolerance 1e-8
and absolute tolerance 1e-10.

## Follow-up on K-means and Gaussian mixtures

After parallelizing nearest-center selection and vectorizing the ARM64
centroid updates, the same Lloyd benchmark reached 4.84× versus
scikit-learn over [five further runs](clustering-runs.txt). This replaces
the initial 2.32× result for K-means above. The other four estimators in
the original comparison were unchanged in this pass.

| Operation | GoAI ms | scikit-learn ms | Median speedup | Range |
|---|---:|---:|---:|---:|
| Lloyd K-means fit | 2.050 | 11.033 | 4.84× | 3.91–7.64× |
| Diagonal GMM log likelihood | 0.030 | 0.145 | 4.79× | 4.31–5.21× |
| Diagonal GMM probabilities | 0.031 | 0.156 | 5.10× | 4.42–5.49× |
| Diagonal GMM labels | 0.023 | 0.084 | 3.59× | 3.04–3.95× |
| Full GMM log likelihood | 0.055 | 0.364 | 6.78× | 5.17–7.78× |
| Full GMM probabilities | 0.056 | 0.378 | 6.82× | 5.36–8.04× |
| Full GMM labels | 0.050 | 0.307 | 6.14× | 5.12–7.11× |

Both Gaussian mixture implementations evaluated the same 512 held-out
observations with 20 features and eight components. GoAI fit each model
on the preceding 4,000 rows. The comparison transfers the resulting means,
weights and covariances to scikit-learn and constructs the precision
factors before timing. Each library uses its own density calculation.
These GMM comparisons exclude fit and parameter setup. Labels match
exactly. Log likelihoods and probabilities use the numerical tolerances
above. Each likelihood time covers the vector of per-sample values.

The earlier DBSCAN, 5-NN, Gaussian naive Bayes and OLS numbers remain in
the first table for context. Shared machine load can shift the ratios.
For example, the second follow-up run for DBSCAN at radius 6 measured
101.26×, well outside the other four runs at 14.02–20.04×.

### Changes relative to the preceding GoAI code

[Alternating Go runs](clustering-go.txt) use the same test binary sources
with the preceding and updated implementations of Lloyd and GMM. The
preceding code already reused the K-means score matrix. Each binary ran
three times with a 200 ms benchmark target, in old, new, new, old, old,
new order. The table reports median times and the ratio of medians.

| Operation | Earlier GoAI ms | Updated GoAI ms | Speedup |
|---|---:|---:|---:|
| Lloyd, 4,000 × 20, 8 centers, up to 100 iterations | 4.788 | 2.292 | 2.09× |
| Lloyd, 16,384 × 32, 32 centers | 136.432 | 50.926 | 2.68× |
| Lloyd, 4,096 × 4, 64 centers | 21.375 | 5.584 | 3.83× |
| Diagonal GMM fit | 6.571 | 3.798 | 1.73× |
| Full GMM fit | 14.192 | 6.668 | 2.13× |
| Diagonal GMM labels, 4,096 × 20 | 0.313 | 0.088 | 3.55× |
| Full GMM labels, 4,096 × 20 | 0.711 | 0.190 | 3.74× |

Parallel assignment adds small worker allocations. On the 4,000 × 20
Lloyd test the median rose from 207 to 273 allocations and from 1,002,752
to 1,007,850 bytes per fit. Full GMM label selection dropped from 396,053
to 33,561 bytes per call because it can skip the probability matrix.
The portable implementation shares the parallel partition and input-order
reductions. ARM64 also uses vector arithmetic across independent samples
or columns. Only the M2 Pro was timed.

## Reproduce from the repository root

Use a Python environment with NumPy and scikit-learn installed.

```sh
for i in 1 2 3 4 5; do python3 internal/benchcompare/classic_compare.py || exit 1; done
go test ./classic ./rl
go test -tags purego ./classic
GOEXPERIMENT=simd go test ./classic
go test -race -short ./classic ./rl
go test -p 1 ./classic ./rl -run '^$' -bench 'ClusterDensity|Lloyd|GMMFit|GMMLabels|GMMScore|TabularChain|GaussianNBFit|OLSFit|SoftmaxFit|KNNPredict$' -benchmem -count=3
```

On darwin/arm64 the packed distance filter checks for CPU dot-product support
before dispatch. The purego tag selects portable packed arithmetic. Candidates
still undergo float64 distance checks. The tabular benchmark uses 512 states
and a 128-step limit. It only compares Go implementations.
