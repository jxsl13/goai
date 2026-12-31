# Support vector classification on Apple M2 Pro

Go 1.27.5 darwin/arm64, scikit-learn 1.9.0, NumPy 2.5.1. The
[previous comparison](../m2-svc-20261230/README.md) describes the
original binary classification problems. This run adds four seeded
Gaussian RBF cases with 128, 257, 784 and 1025 features. These stress
width and partial query groups. The labels depend on only two features
plus noise. Held-out accuracy on these synthetic problems can be near
chance. See the [one-worker](predictions-1.csv) and [12-worker](predictions-12.csv)
logs for accuracy, support counts and decision differences.

## Implementation and costs

The ARM64 kernel processes four supports and eight queries together.
Each query retains its own feature accumulation order. Kernel transforms
run over the combined buffer and each score incorporates the four
supports in order. A partial query group repeats its final row and
discards unused lanes. Label screening for linear and polynomial models
is unchanged.

For one to three queries the kernel reads eight supports directly and
transposes pairs of features in registers. There is no second copy of
the fitted model. Query batches of width up to 128 use a 32 KiB stack buffer.
Widths through 1024 use up to 64 KiB. Wider panels borrow up to 1 MiB
per worker from the existing buffer pool. Widths above 16384 keep the
ordinary loop. Allocation measurements include the returned slice.
Stack space and retained pooled buffers are separate costs.

## Measurement

For 13 representative fixtures, the first four tables use three
interleaved Go samples per build with 100 ms targets. Time and allocation
traffic are 12-worker medians. Ratios divide the median at 31f901959
by the new median with matching GOMAXPROCS. Prediction benchmarks
exclude fitting. Single-query results use the first held-out row.

For all 37 fixtures, the external driver rotates the test order across
three rounds and takes the median time per call. Each round measures
five batches after a warm-up used to target 2 ms per batch. These short
measurements can vary with host load. GoAI and scikit-learn independently
fit the same data and kernel parameters. Cached NumPy uses scikit-learn's
linear coefficients directly and checks that every label agrees with
scikit-learn. The driver requires exact agreement of the previous and
new GoAI exports and step counts. The worker setting limits Go and
Accelerate thread counts. Actual parallelism depends on each operation.

## Findings

In the longer paired runs the 784-feature batch of 97 queries improved
from 917.28 to 319.13 µs for scores at 12 workers. A single query fell
from 52.43 to 26.93 µs. On digits parity the 396 RBF labels fell from
358.43 to 215.69 µs. The 1025-feature case allocated 1910 bytes per
label batch versus 688 previously, including buffer pool overhead.

In the external runs, the median GoAI decision time improved over
31f901959 on all 37 cases at each worker count. Label time improved on
34 cases at one worker and 32 at 12 workers. GoAI led scikit-learn on
all 37 score and label comparisons at each limit. The cached NumPy
linear label control led on noisy-4096-linear at both limits. On
noisy-8192-linear at 12 workers, GoAI took 5.896 µs compared with
6.497 µs using cached NumPy weights and 77.738 ms for scikit-learn.
That large ratio to scikit-learn reflects different prediction
algorithms and was already present before this change.

The exported labels, scores, alphas, signed dual coefficients and
intercepts matched the preceding GoAI build byte for byte within
each build mode at one and 12 workers. Step counts and support counts
also matched. Across 7953 held-out predictions, scikit-learn disagreed
with GoAI on one digits-parity-linear row and one noisy-4096-linear row,
as in the previous run. All RBF and polynomial labels agreed.

## Decision scores

| Case | Old µs | New µs | Speedup 1 | Speedup 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|
| breast-cancer-rbf | 57.150 | 40.612 | 1.51× | 1.41× | 1136 | 1136 |
| digits-parity-rbf | 357.348 | 215.154 | 1.63× | 1.66× | 3312 | 3312 |
| duplicate-rbf | 55.528 | 39.167 | 1.65× | 1.42× | 688 | 688 |
| high-C-rbf | 7.674 | 5.268 | 1.47× | 1.46× | 240 | 240 |
| imbalance-rbf | 75.629 | 54.577 | 1.53× | 1.39× | 1520 | 1520 |
| overlap-linear | 48.093 | 25.367 | 2.70× | 1.90× | 1136 | 1136 |
| overlap-poly | 74.082 | 58.069 | 1.39× | 1.28× | 1136 | 1136 |
| overlap-rbf | 79.855 | 54.418 | 1.34× | 1.47× | 1136 | 1136 |
| scorecard-rbf | 38.131 | 30.477 | 1.41× | 1.25× | 2160 | 2160 |
| wide-1025-rbf | 395.695 | 175.307 | 3.33× | 2.26× | 688 | 882 |
| wide-128-rbf | 475.156 | 328.699 | 1.68× | 1.45× | 2416 | 2416 |
| wide-257-rbf | 573.231 | 237.596 | 3.02× | 2.41× | 1264 | 1264 |
| wide-784-rbf | 917.284 | 319.131 | 3.32× | 2.87× | 1008 | 1008 |

## Labels

| Case | Old µs | New µs | Speedup 1 | Speedup 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|
| breast-cancer-rbf | 57.645 | 40.524 | 1.52× | 1.42× | 1136 | 1136 |
| digits-parity-rbf | 358.429 | 215.692 | 1.63× | 1.66× | 3360 | 3341 |
| duplicate-rbf | 55.662 | 39.316 | 1.58× | 1.42× | 688 | 688 |
| high-C-rbf | 7.757 | 5.342 | 1.47× | 1.45× | 240 | 240 |
| imbalance-rbf | 77.393 | 54.537 | 1.54× | 1.42× | 1520 | 1520 |
| overlap-linear | 0.400 | 0.401 | 1.00× | 1.00× | 1024 | 1024 |
| overlap-poly | 27.137 | 27.293 | 1.00× | 0.99× | 1136 | 1136 |
| overlap-rbf | 82.888 | 54.507 | 1.40× | 1.52× | 1136 | 1136 |
| scorecard-rbf | 38.230 | 30.854 | 1.40× | 1.24× | 2160 | 2160 |
| wide-1025-rbf | 395.682 | 169.756 | 3.28× | 2.33× | 688 | 1910 |
| wide-128-rbf | 479.369 | 329.184 | 1.69× | 1.46× | 2416 | 2416 |
| wide-257-rbf | 574.281 | 236.426 | 3.02× | 2.43× | 1264 | 1264 |
| wide-784-rbf | 912.496 | 318.626 | 3.33× | 2.86× | 1008 | 1008 |

## Single-query decision score

| Case | Old µs | New µs | Speedup 1 | Speedup 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|
| breast-cancer-rbf | 1.016 | 0.837 | 1.22× | 1.21× | 8 | 8 |
| digits-parity-rbf | 6.520 | 4.586 | 1.43× | 1.42× | 8 | 8 |
| duplicate-rbf | 1.326 | 1.164 | 1.14× | 1.14× | 8 | 8 |
| high-C-rbf | 0.291 | 0.265 | 1.11× | 1.10× | 8 | 8 |
| imbalance-rbf | 1.219 | 1.080 | 1.12× | 1.13× | 8 | 8 |
| overlap-linear | 0.830 | 0.752 | 1.11× | 1.10× | 8 | 8 |
| overlap-poly | 1.679 | 1.626 | 1.04× | 1.03× | 8 | 8 |
| overlap-rbf | 1.514 | 1.359 | 1.13× | 1.11× | 8 | 8 |
| scorecard-rbf | 0.291 | 0.260 | 1.13× | 1.12× | 8 | 8 |
| wide-1025-rbf | 39.332 | 20.257 | 1.89× | 1.94× | 8 | 8 |
| wide-128-rbf | 19.373 | 11.707 | 1.61× | 1.65× | 8 | 8 |
| wide-257-rbf | 24.813 | 13.457 | 1.82× | 1.84× | 8 | 8 |
| wide-784-rbf | 52.430 | 26.934 | 1.94× | 1.95× | 8 | 8 |

## Fitting

| Case | Old µs | New µs | Speedup 1 | Speedup 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|
| breast-cancer-rbf | 571.123 | 569.842 | 1.00× | 1.00× | 544361 | 544370 |
| digits-parity-rbf | 10535.633 | 10407.742 | 1.04× | 1.01× | 5065721 | 4969157 |
| duplicate-rbf | 485.836 | 481.753 | 1.02× | 1.01× | 906230 | 906311 |
| high-C-rbf | 78.248 | 77.222 | 1.02× | 1.01× | 99840 | 99840 |
| imbalance-rbf | 1495.403 | 1478.746 | 1.02× | 1.01× | 1313992 | 1313977 |
| overlap-linear | 1885.309 | 1877.608 | 0.99× | 1.00× | 1085522 | 1085520 |
| overlap-poly | 1386.766 | 1378.478 | 1.00× | 1.01× | 1173323 | 1172879 |
| overlap-rbf | 864.497 | 861.933 | 1.00× | 1.00× | 1108860 | 1108857 |
| scorecard-rbf | 1790.856 | 1790.353 | 1.01× | 1.00× | 1894233 | 1870345 |
| wide-1025-rbf | 2974.943 | 2961.599 | 1.00× | 1.00× | 1251090 | 1251446 |
| wide-128-rbf | 6975.365 | 6910.404 | 1.01× | 1.01× | 2853034 | 3004172 |
| wide-257-rbf | 4903.073 | 4965.038 | 1.00× | 0.99× | 1746472 | 1758546 |
| wide-784-rbf | 6531.516 | 6525.646 | 1.00× | 1.00× | 1855926 | 1855739 |

## External comparisons with 1 worker

| Case | Queries | Go supports | Go predict µs | sklearn predict µs | Cached NumPy µs | Go scores µs | sklearn scores µs | Label differences |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| scorecard-rbf | 256 | 42 | 39.585 | 405.902 |  | 39.755 | 412.239 | 0 |
| breast-cancer-rbf | 126 | 111 | 62.258 | 543.291 |  | 61.628 | 559.638 | 0 |
| breast-cancer-linear | 126 | 36 | 0.791 | 96.113 | 2.555 | 9.746 | 107.261 | 0 |
| digits-parity-rbf | 396 | 354 | 1014.459 | 6489.166 |  | 1020.875 | 6462.709 | 0 |
| overlap-rbf | 113 | 310 | 100.127 | 1152.500 |  | 100.154 | 1159.916 | 0 |
| overlap-linear | 113 | 265 | 0.433 | 316.508 | 2.421 | 25.123 | 331.391 | 0 |
| overlap-poly | 113 | 327 | 38.903 | 415.271 |  | 110.631 | 427.760 | 0 |
| high-C-rbf | 29 | 72 | 5.367 | 102.002 |  | 5.323 | 115.296 | 0 |
| high-C-linear | 29 | 72 | 0.152 | 54.873 | 2.136 | 1.641 | 68.147 | 0 |
| duplicate-rbf | 71 | 309 | 53.267 | 675.541 |  | 52.757 | 676.104 | 0 |
| duplicate-poly | 71 | 300 | 11.620 | 244.559 |  | 58.479 | 259.517 | 0 |
| imbalance-rbf | 176 | 211 | 113.115 | 1204.625 |  | 113.575 | 1218.500 | 0 |
| duplicate-linear | 71 | 271 | 0.262 | 205.851 | 2.238 | 12.222 | 217.281 | 0 |
| digits-parity-linear | 396 | 241 | 4.796 | 1950.667 | 5.136 | 325.625 | 1930.875 | 1 |
| tall-linear | 451 | 986 | 1.469 | 3760.209 | 3.038 | 249.726 | 3754.834 | 0 |
| wide-linear | 71 | 119 | 1.174 | 225.910 | 2.857 | 47.201 | 241.952 | 0 |
| rank-deficient-linear | 141 | 276 | 0.645 | 415.760 | 2.573 | 38.768 | 429.687 | 0 |
| small-overlap-32x4-rbf | 40 | 28 | 3.177 | 72.861 |  | 3.121 | 87.054 | 0 |
| small-separated-32x4-rbf | 40 | 8 | 1.511 | 49.345 |  | 1.500 | 63.268 | 0 |
| small-overlap-64x4-rbf | 40 | 50 | 4.969 | 98.129 |  | 4.938 | 113.477 | 0 |
| small-separated-64x4-rbf | 40 | 13 | 1.961 | 55.779 |  | 1.968 | 69.956 | 0 |
| small-overlap-128x8-rbf | 40 | 114 | 11.768 | 178.820 |  | 11.686 | 193.204 | 0 |
| small-separated-128x8-rbf | 40 | 21 | 2.938 | 65.464 |  | 2.927 | 78.581 | 0 |
| small-overlap-256x12-rbf | 40 | 205 | 23.098 | 302.305 |  | 23.012 | 317.590 | 0 |
| small-separated-256x12-rbf | 40 | 22 | 3.453 | 68.595 |  | 3.428 | 82.297 | 0 |
| small-overlap-192x48-rbf | 40 | 189 | 44.745 | 333.808 |  | 45.079 | 348.983 | 0 |
| small-separated-192x48-rbf | 40 | 44 | 11.596 | 110.008 |  | 11.630 | 124.440 | 0 |
| small-overlap-96x4-rbf | 40 | 71 | 6.638 | 128.300 |  | 6.597 | 143.099 | 0 |
| small-separated-96x4-rbf | 40 | 13 | 1.973 | 56.818 |  | 1.960 | 69.577 | 0 |
| small-overlap-160x16-rbf | 40 | 145 | 18.646 | 223.031 |  | 18.664 | 236.447 | 0 |
| small-separated-160x16-rbf | 40 | 23 | 3.994 | 68.220 |  | 4.032 | 82.456 | 0 |
| noisy-4096-linear | 2048 | 2250 | 6.953 | 38534.125 | 6.379 | 2570.791 | 38456.333 | 1 |
| noisy-8192-linear | 2048 | 4597 | 5.675 | 78396.166 | 6.540 | 5187.792 | 77919.667 | 0 |
| wide-128-rbf | 257 | 494 | 1658.417 | 9206.792 |  | 1663.584 | 9242.042 | 0 |
| wide-257-rbf | 129 | 320 | 1050.500 | 4214.500 |  | 1051.792 | 4123.333 | 0 |
| wide-784-rbf | 97 | 224 | 1532.875 | 5563.709 |  | 1533.875 | 5585.125 | 0 |
| wide-1025-rbf | 65 | 128 | 772.583 | 5805.833 |  | 777.583 | 5931.708 | 0 |

## External comparisons with 12 workers

| Case | Queries | Go supports | Go predict µs | sklearn predict µs | Cached NumPy µs | Go scores µs | sklearn scores µs | Label differences |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| scorecard-rbf | 256 | 42 | 30.619 | 397.187 |  | 30.515 | 404.270 | 0 |
| breast-cancer-rbf | 126 | 111 | 41.062 | 576.389 |  | 40.414 | 588.180 | 0 |
| breast-cancer-linear | 126 | 36 | 0.777 | 95.085 | 2.641 | 9.658 | 108.211 | 0 |
| digits-parity-rbf | 396 | 354 | 211.069 | 7028.084 |  | 216.439 | 6954.708 | 0 |
| overlap-rbf | 113 | 310 | 41.084 | 1156.208 |  | 54.303 | 1153.417 | 0 |
| overlap-linear | 113 | 265 | 0.430 | 317.450 | 2.354 | 20.566 | 324.208 | 0 |
| overlap-poly | 113 | 327 | 20.156 | 414.156 |  | 56.798 | 424.604 | 0 |
| high-C-rbf | 29 | 72 | 5.295 | 100.572 |  | 5.286 | 115.615 | 0 |
| high-C-linear | 29 | 72 | 0.146 | 54.638 | 2.174 | 1.643 | 67.741 | 0 |
| duplicate-rbf | 71 | 309 | 24.833 | 659.541 |  | 33.807 | 664.354 | 0 |
| duplicate-poly | 71 | 300 | 13.758 | 244.482 |  | 37.515 | 259.250 | 0 |
| imbalance-rbf | 176 | 211 | 40.713 | 1209.292 |  | 54.021 | 1223.791 | 0 |
| duplicate-linear | 71 | 271 | 0.222 | 205.843 | 2.280 | 11.079 | 217.732 | 0 |
| digits-parity-linear | 396 | 241 | 4.831 | 1901.708 | 5.130 | 96.152 | 1934.291 | 1 |
| tall-linear | 451 | 986 | 1.376 | 3765.208 | 3.137 | 84.289 | 3756.125 | 0 |
| wide-linear | 71 | 119 | 1.196 | 226.023 | 2.879 | 24.857 | 240.338 | 0 |
| rank-deficient-linear | 141 | 276 | 0.640 | 417.979 | 2.575 | 24.873 | 430.208 | 0 |
| small-overlap-32x4-rbf | 40 | 28 | 3.111 | 72.464 |  | 3.109 | 86.933 | 0 |
| small-separated-32x4-rbf | 40 | 8 | 1.526 | 49.372 |  | 1.512 | 62.915 | 0 |
| small-overlap-64x4-rbf | 40 | 50 | 4.906 | 97.428 |  | 4.878 | 110.490 | 0 |
| small-separated-64x4-rbf | 40 | 13 | 1.929 | 55.245 |  | 1.929 | 68.668 | 0 |
| small-overlap-128x8-rbf | 40 | 114 | 11.755 | 167.386 |  | 11.613 | 182.420 | 0 |
| small-separated-128x8-rbf | 40 | 21 | 2.892 | 63.893 |  | 2.877 | 77.060 | 0 |
| small-overlap-256x12-rbf | 40 | 205 | 18.183 | 298.979 |  | 20.117 | 313.944 | 0 |
| small-separated-256x12-rbf | 40 | 22 | 3.417 | 67.984 |  | 3.386 | 81.475 | 0 |
| small-overlap-192x48-rbf | 40 | 189 | 27.455 | 357.858 |  | 27.050 | 368.491 | 0 |
| small-separated-192x48-rbf | 40 | 44 | 13.782 | 115.250 |  | 15.810 | 128.136 | 0 |
| small-overlap-96x4-rbf | 40 | 71 | 6.613 | 123.309 |  | 6.567 | 136.782 | 0 |
| small-separated-96x4-rbf | 40 | 13 | 1.926 | 55.357 |  | 1.968 | 68.464 | 0 |
| small-overlap-160x16-rbf | 40 | 145 | 21.744 | 222.437 |  | 22.908 | 233.104 | 0 |
| small-separated-160x16-rbf | 40 | 23 | 4.025 | 69.496 |  | 4.025 | 82.583 | 0 |
| noisy-4096-linear | 2048 | 2250 | 6.954 | 38170.209 | 6.447 | 458.152 | 38126.958 | 1 |
| noisy-8192-linear | 2048 | 4597 | 5.896 | 77738.000 | 6.497 | 836.562 | 77735.084 | 0 |
| wide-128-rbf | 257 | 494 | 335.066 | 9283.167 |  | 330.354 | 9303.750 | 0 |
| wide-257-rbf | 129 | 320 | 211.156 | 4095.625 |  | 238.220 | 4092.709 | 0 |
| wide-784-rbf | 97 | 224 | 297.229 | 5494.375 |  | 319.777 | 5527.500 | 0 |
| wide-1025-rbf | 65 | 128 | 135.265 | 5252.542 |  | 241.493 | 5128.334 | 0 |

## Reproduction

Run at the repository root with scikit-learn and NumPy installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 31f901959
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag")
  go test -tags "$tag" -c ./classic -o "$tmp/after$tag"
done
for w in 1 12; do
  GOMAXPROCS=$w VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_svc_predict.py \
    --previous "$tmp/before" --current "$tmp/after" --output "$tmp/external-$w" \
    --rounds 3 --save-cases "$tmp/cases.json"
done
python3 - "$tmp" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
cases = json.loads((root / "cases.json").read_text())
names = {"scorecard-rbf", "breast-cancer-rbf", "digits-parity-rbf",
         "overlap-rbf", "duplicate-rbf", "imbalance-rbf", "high-C-rbf",
         "overlap-linear", "overlap-poly"}
subset = [c for c in cases if c["Name"] in names or
          (c["Name"].startswith("wide-") and c["Kernel"] == "rbf")]
(root / "bench.json").write_text(json.dumps(subset))
PY
for tag in '' purego; do
  for w in 1 12; do
    for phase in before after; do
      dir="$tmp/out-$phase$tag-$w"
      mkdir "$dir"
      GOAI_SVC_CASES="$tmp/cases.json" GOAI_SVC_PREDICTIONS="$dir" GOMAXPROCS=$w \
        "$tmp/$phase$tag" -test.run '^TestSVCPredictionReport$' -test.v
      diff -qr "$tmp/out-before$tag-1" "$dir"
    done
    if [ -z "$tag" ]; then
      for phase in before after after before before after; do
        echo "$phase"
        GOAI_SVC_CASES="$tmp/bench.json" GOMAXPROCS=$w "$tmp/$phase" \
          -test.run '^$' -test.bench '^Benchmark(SVCPrediction|SVCSingleScore|SVCWorkingSets)$' \
          -test.benchmem -test.benchtime=100ms
      done
    fi
  done
done
git worktree remove "$tmp/base"
```
