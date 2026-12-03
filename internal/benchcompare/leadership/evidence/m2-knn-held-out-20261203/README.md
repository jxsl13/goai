# Exact k-nearest-neighbor classification on M2 Pro

GoAI and scikit-learn 1.9.1 fitted 4,000 float64 training rows with 20
features and predicted 512 held-out rows. Both used five Euclidean neighbors
and uniform voting. In a separate check, both Go builds and all three
scikit-learn configurations agreed on every predicted label and every class
vote share. The fixture uses three Gaussian clusters and changes every seventh
label to give neighbors within the same cluster different votes.

## Timings

The table gives median milliseconds per operation on a 32 GiB Apple M2 Pro
with macOS 27.0.1. Each row summarizes ten rotated rounds. Each observation
times 16 operations per configuration after a warmup. Fit uses a fresh model.
Predict uses an already fitted model. Fit + predict times both together.
All configurations take their inputs from host memory before timing.

| Workers | Engine | Fit | Predict 512 | Fit + predict 512 |
|---:|---|---:|---:|---:|
| 1 | GoAI previous, portable | 3.890 | 13.019 | 16.920 |
| 1 | GoAI updated, portable | 3.311 | 7.763 | 11.102 |
| 1 | scikit-learn auto (brute) | 0.288 | 3.557 | 3.856 |
| 1 | scikit-learn ball tree | 1.290 | 9.318 | 10.659 |
| 1 | scikit-learn KD tree | 1.175 | 13.867 | 15.094 |
| 12 | GoAI previous, portable | 3.899 | 1.921 | 5.968 |
| 12 | GoAI updated, portable | 3.588 | 1.175 | 4.652 |
| 12 | scikit-learn auto (brute) | 0.292 | 1.889 | 2.163 |
| 12 | scikit-learn ball tree | 1.386 | 16.727 | 18.602 |
| 12 | scikit-learn KD tree | 1.469 | 16.813 | 18.286 |

GoAI’s updated build beat the previous build in all ten rounds for each
operation at each worker count. With 12 workers, GoAI predicted 512 rows
faster than scikit-learn auto in all ten rounds. The auto configuration
finished fit and prediction together faster in all ten rounds at either
worker count. GoAI builds its ball-tree index during fit. For this fixture
scikit-learn auto selected brute force, which builds no tree.

Repeating the full comparisons with Go’s ARM64 SIMD experiment enabled gave
1.180 ms for GoAI prediction and 1.829 ms for scikit-learn auto at 12 workers.
Fit plus prediction took 4.661 and 2.279 ms respectively. With one worker
the corresponding GoAI times were 7.833 and 11.183 ms, against 3.600 and
3.898 ms for scikit-learn auto. The updated Go code is architecture independent.
[All 600 timing observations](samples.csv).

## Implementation and reproduction

GoAI scans the features of each training row consecutively when finding the
split dimension and releases its sorting scratch after construction. At each
Euclidean leaf it scores four independent candidates together, retaining
feature order within each sum. It skips heap updates when all four distances
exceed the distance of the worst retained neighbor. Equal distances still
go through the training-index tie break.

The Go toolchain was 1.27.4 with cgo disabled. Python was 3.14.7 with NumPy
2.5.5. The driver sets Go’s worker limit, scikit-learn’s job count and the
native thread pool limit to the requested worker count. The previous binary
used commit `6a49909e` with the same held-out benchmark fixture.

```sh
git worktree add --detach /tmp/goai-knn-before 6a49909e
cp classic/knn_compare_test.go /tmp/goai-knn-before/classic/
(cd /tmp/goai-knn-before && CGO_ENABLED=0 GOTOOLCHAIN=go1.27.4 go test -c -o /tmp/knn-before.test ./classic)
CGO_ENABLED=0 GOTOOLCHAIN=go1.27.4 go test -c -o /tmp/knn.test ./classic
python testdata/bench_knn.py /tmp/knn.test --baseline /tmp/knn-before.test --workers 1 --rounds 10 --iterations 16 --csv /tmp/knn-one.csv
python testdata/bench_knn.py /tmp/knn.test --baseline /tmp/knn-before.test --workers 12 --rounds 10 --iterations 16 --csv /tmp/knn-twelve.csv
```

Set `GOEXPERIMENT=simd` for both builds to repeat the ARM64 SIMD comparison.
