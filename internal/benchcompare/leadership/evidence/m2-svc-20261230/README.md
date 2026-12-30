# Binary support vector classification on Apple M2 Pro

Measured on December 30, 2026 using Go 1.27.5 darwin/arm64, the default
build with GOMAXPROCS=12, scikit-learn 1.9.0 and NumPy 2.5.1. All runs
used the same shared Mac. The two Go versions use the same test drivers.
The previous implementation is from ac6db8a1f.

## Held-out predictions

The three largest speedups over scikit-learn's SVC.predict occurred on
linear models. In the 8,192-row noisy case, GoAI evaluated one cached
weight vector per query and checked the result against a rounding bound.
The median batch of 2,048 queries took 6.758 µs, versus 85.899 ms for
SVC.predict. The median of the three paired ratios was 12,710.65×.
NumPy evaluating scikit-learn's cached linear weights directly was
slightly faster than GoAI on that fixture. The ratio was 0.97×.
The direct comparison matters because it removes the support-vector
loop from both libraries.

The label shortcut does not apply to DecisionFunction. That operation
still accumulates every support in order. Likewise, RBF prediction needs
a kernel evaluation for each support. See [measurements for each run](predictions.csv)
for score times, accuracy, number of supports and differences.

The fixture generator uses standardized breast cancer and digit data,
synthetic mixtures, overlapping classes, repeated observations, imbalanced
classes and rank-deficient inputs. The two larger synthetic linear problems
use eight normally distributed features with a noisy linear boundary.
Each library trains its own model with the same input and kernel parameters.
Training, parsing and export are outside prediction time. GoAI uses the
public Predict and DecisionFunction calls. The reference uses SVC.predict
and SVC.decision_function. The NumPy control precomputes the fitted
coefficient vector, then times matrix-vector multiplication, bias and
label mapping. Its labels must agree with scikit-learn on every row.

Each invocation warms up once, then measures five batches per operation.
The warm-up selects between one and 4,096 calls per batch, targeting two
milliseconds. Three invocations rotate the previous Go, current Go and
scikit-learn timing order. The table gives median times in microseconds
per call over the full query set. Ratios are medians of paired reference
times divided by GoAI times. A value below one favors the reference.
The last column counts label disagreements with scikit-learn.

GoAI's previous and updated builds agreed exactly on all 7,405 labels,
scores, dual coefficients, alphas, intercepts and step counts. The two
disagreements with scikit-learn occurred on digits-parity-linear and
noisy-4096-linear, one row each.

| Case | Queries | Go supports | Go predict µs | SK predict µs | vs SK | vs NumPy | vs prior Go | Scores vs SK | Differences |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| scorecard-rbf | 256 | 42 | 39.500 | 435.097 | 11.02× | — | 2.65× | 11.58× | 0 |
| breast-cancer-rbf | 126 | 111 | 62.074 | 640.000 | 10.84× | — | 3.97× | 10.55× | 0 |
| breast-cancer-linear | 126 | 36 | 0.905 | 104.666 | 123.05× | 3.26× | 54.84× | 4.83× | 0 |
| digits-parity-rbf | 396 | 354 | 368.541 | 7485.542 | 21.36× | — | 4.58× | 22.05× | 0 |
| overlap-rbf | 113 | 310 | 76.496 | 1287.875 | 18.17× | — | 5.26× | 15.93× | 0 |
| overlap-linear | 113 | 265 | 0.427 | 322.533 | 804.32× | 5.54× | 271.26× | 6.37× | 0 |
| overlap-poly | 113 | 327 | 24.636 | 436.666 | 18.11× | — | 6.78× | 6.06× | 0 |
| high-C-rbf | 29 | 72 | 8.335 | 102.430 | 12.57× | — | 3.20× | 15.11× | 0 |
| high-C-linear | 29 | 72 | 0.155 | 55.568 | 379.57× | 15.14× | 59.87× | 20.63× | 0 |
| duplicate-rbf | 71 | 309 | 53.594 | 703.666 | 13.13× | — | 5.50× | 11.99× | 0 |
| duplicate-poly | 71 | 300 | 15.669 | 262.895 | 16.70× | — | 8.66× | 5.02× | 0 |
| imbalance-rbf | 176 | 211 | 73.392 | 1290.041 | 17.58× | — | 4.06× | 16.68× | 0 |
| duplicate-linear | 71 | 271 | 0.249 | 210.232 | 902.96× | 9.58× | 411.16× | 7.90× | 0 |
| digits-parity-linear | 396 | 241 | 5.207 | 1925.875 | 352.82× | 0.98× | 153.33× | 8.45× | 1 |
| tall-linear | 451 | 986 | 1.531 | 3817.375 | 2609.28× | 2.08× | 246.57× | 18.86× | 0 |
| wide-linear | 71 | 119 | 1.400 | 230.091 | 173.86× | 2.09× | 456.30× | 3.51× | 0 |
| rank-deficient-linear | 141 | 276 | 0.635 | 433.972 | 661.83× | 3.99× | 238.85× | 7.27× | 0 |
| small-overlap-32x4-rbf | 40 | 28 | 4.313 | 74.964 | 16.90× | — | 3.26× | 20.51× | 0 |
| small-separated-32x4-rbf | 40 | 8 | 1.992 | 50.856 | 27.07× | — | 2.01× | 33.92× | 0 |
| small-overlap-64x4-rbf | 40 | 50 | 7.993 | 103.401 | 12.98× | — | 3.51× | 14.90× | 0 |
| small-separated-64x4-rbf | 40 | 13 | 2.629 | 56.610 | 21.53× | — | 2.68× | 25.19× | 0 |
| small-overlap-128x8-rbf | 40 | 114 | 20.454 | 174.166 | 8.52× | — | 3.51× | 10.00× | 0 |
| small-separated-128x8-rbf | 40 | 21 | 4.189 | 65.278 | 16.23× | — | 2.88× | 19.94× | 0 |
| small-overlap-256x12-rbf | 40 | 205 | 32.132 | 333.558 | 10.38× | — | 4.93× | 8.80× | 0 |
| small-separated-256x12-rbf | 40 | 22 | 5.310 | 73.770 | 14.26× | — | 3.12× | 18.96× | 0 |
| small-overlap-192x48-rbf | 40 | 189 | 52.345 | 371.450 | 7.36× | — | 8.53× | 7.70× | 0 |
| small-separated-192x48-rbf | 40 | 44 | 23.301 | 124.176 | 5.41× | — | 3.87× | 5.92× | 0 |
| small-overlap-96x4-rbf | 40 | 71 | 10.071 | 131.909 | 13.24× | — | 3.46× | 13.53× | 0 |
| small-separated-96x4-rbf | 40 | 13 | 2.680 | 56.573 | 22.27× | — | 2.79× | 29.61× | 0 |
| small-overlap-160x16-rbf | 40 | 145 | 26.087 | 230.613 | 9.08× | — | 5.71× | 8.70× | 0 |
| small-separated-160x16-rbf | 40 | 23 | 5.715 | 70.785 | 12.76× | — | 3.81× | 15.16× | 0 |
| noisy-4096-linear | 2048 | 2250 | 6.448 | 45320.542 | 7028.62× | 1.13× | 470.84× | 27.26× | 1 |
| noisy-8192-linear | 2048 | 4597 | 6.758 | 85898.583 | 12710.65× | 0.97× | 932.05× | 29.25× | 0 |

## Fit time and memory

The [fit suite](fit/samples.csv) uses the 31 standard, extended linear and
small RBF fixtures. Each solver ran nine samples over three campaigns,
rotating timing order. The [quality file](fit/quality.csv) includes
working-set gaps, dual balance, accuracy and hashes of each fit report.
All 31 Go hashes matched the previous revision. The comparison checks the
KKT gap, margin violations and balance of the signed coefficients.

| Fixture | Previous Go ms | Current Go ms | scikit-learn ms | Current vs SK |
|---|---:|---:|---:|---:|
| scorecard-rbf | 2.097 | 1.816 | 3.450 | 1.90× |
| digits-parity-rbf | 13.084 | 10.744 | 15.770 | 1.47× |
| digits-parity-linear | 38.358 | 33.527 | 51.791 | 1.54× |
| overlap-poly | 1.375 | 1.389 | 2.028 | 1.46× |
| tall-linear | 17.067 | 15.656 | 23.228 | 1.48× |
| small-overlap-192x48-rbf | 0.440 | 0.348 | 1.093 | 3.14× |

Fit includes preparation of the fast label predictors. The overlapping
polynomial fit took about 1% longer than before. ARM64 feature packing
also increased median allocation on the RBF scorecard from 1.62 MB to
2.02 MB. The optional packed copy is capped at 16 MiB per fit. Buffers up
to 1 MiB can be reused after clearing.

[Alternating Go runs](paired.txt) measured two additional fits that exceed
the kernel cache capacity. On the 8,192-row fixture, recycling evicted
columns reduced total bytes allocated per fit from 650.82 MB to 69.01 MB,
and median fit time from 297.02 ms to 181.31 ms. These are cumulative
allocations, not peak resident memory. On 4,096 rows the corresponding
times were 68.80 and 43.02 ms. Single-row DecisionFunction calls in this
suite improved by 1.49–3.61× over the preceding Go version.

The measurements compare medians of three runs of each Go binary with a
120 ms benchmark target. Each fit of the largest fixture took one iteration.
Hardware, thread count, system activity and the fraction of support vectors
all affect results.

## Reproduction

Run from the repository root with scikit-learn and NumPy installed.
The fit harness sets BLAS and OpenMP thread counts to one for its worker
processes. The prediction harness uses the host's default NumPy settings.
The Go worker count controls the maximum parallelism. Small jobs and
linear label screening can run on one worker.

```sh
set -e
tmp=$(mktemp -d)
mkdir "$tmp/previous"
git archive ac6db8a1f | tar -xf - -C "$tmp/previous"
cp classic/svc_prediction_compare_test.go "$tmp/previous/classic/"
(cd "$tmp/previous" && go test -c ./classic -o "$tmp/old.test")
go test -c ./classic -o "$tmp/new.test"
export GOMAXPROCS=12
python3 testdata/bench_svc_predict.py --previous "$tmp/old.test" \
    --current "$tmp/new.test" --output "$tmp/results" --rounds 3 \
    --save-cases "$tmp/fixtures.json"
python3 testdata/bench_svc_working_sets.py --previous "$tmp/old.test" \
    --current "$tmp/new.test" --output "$tmp/results/fit" --workers 12 \
    --rounds 3 --extended-linear --small-rbf
export GOAI_SVC_CASES="$tmp/fixtures.json"
for mode in old new new old old new; do
    echo "$mode"
    "$tmp/$mode.test" -test.run '^$' -test.benchmem -test.benchtime=120ms \
        -test.bench '^BenchmarkSVCWorkingSets$/noisy-|^BenchmarkSVCSingleScore$/(scorecard-rbf|digits-parity-rbf|overlap-linear|overlap-poly|noisy-8192-linear)$'
done
unset GOAI_SVC_CASES
go test ./classic
go test -tags purego ./classic
GOEXPERIMENT=simd go test ./classic
go test -race -short ./classic
```
