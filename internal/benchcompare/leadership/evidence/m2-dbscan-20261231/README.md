# DBSCAN fit on Apple M2 Pro

Go 1.27.5 darwin/arm64, NumPy 2.5.1, SciPy 1.18.0, scikit-learn 1.9.0.
The fixtures draw from three Gaussian populations with a fixed seed.
The two planar cases use 8192 points and the rest use 4096.
See densityWorkloads for the radius, metric and dimensionality. All
use seven samples including the point itself.

## Paired Go runs

Each paired log contains three samples per build in alternating order
with 100 ms benchmark targets. Native medians in milliseconds follow.
The pure-Go logs cover the same inputs. Inputs, labels and core masks
matched byte for byte across all four binaries.

| Case | Old 1 | New 1 | Old 12 | New 12 |
|---|---:|---:|---:|---:|
| plane | 1.16 | 1.24 | 0.59 | 0.60 |
| taxi | 13.08 | 1.40 | 3.60 | 0.67 |
| volume | 38.17 | 5.30 | 9.76 | 1.91 |
| noise | 29.80 | 30.80 | 5.96 | 5.46 |
| mixed | 82.13 | 83.81 | 15.61 | 14.32 |
| dense | 63.63 | 2.66 | 15.18 | 1.15 |
| city | 67.33 | 3.33 | 15.44 | 1.19 |
| packed | 6.15 | 6.84 | 2.50 | 2.39 |
| wide | 131.10 | 7.77 | 24.86 | 4.06 |
| sparse | 3.56 | 3.61 | 0.86 | 0.83 |

At 12 workers the dense case dropped from 45,109,953 to 266,761
allocated bytes per fit. These figures measure allocation traffic.
The sparse path can restart if a worker exceeds its index budget.
The packed and planar Euclidean controls had slower one-worker medians.
Short runs on a shared machine can vary, especially at high concurrency.

## Independent comparison

The CSV files record separate three-sample medians in nanoseconds.
The table reports full fit time in milliseconds and the fastest tested
scikit-learn median divided by Go time. Input construction and export
are outside timing. Both libraries receive identical float64 data.
The harness checks every label and core index for each backend after
warmup. Worker limits apply to GOMAXPROCS, n_jobs and native thread pools.
Actual scheduling and parallelism can differ across backends.

| Case | Workers | GoAI | sklearn | Backend | Ratio |
|---|---:|---:|---:|---|---:|
| city | 1 | 2.898 | 88.173 | ball_tree | 30.42× |
| dense | 1 | 3.014 | 53.401 | ball_tree | 17.72× |
| mixed | 1 | 92.350 | 23.816 | brute | 0.26× |
| noise | 1 | 31.283 | 18.303 | brute | 0.59× |
| packed | 1 | 7.964 | 59.646 | brute | 7.49× |
| plane | 1 | 1.326 | 18.085 | ball_tree | 13.64× |
| sparse | 1 | 3.658 | 20.250 | auto | 5.54× |
| taxi | 1 | 1.483 | 19.323 | ball_tree | 13.03× |
| volume | 1 | 5.511 | 37.076 | ball_tree | 6.73× |
| wide | 1 | 7.848 | 114.750 | ball_tree | 14.62× |
| city | 12 | 1.116 | 29.573 | ball_tree | 26.50× |
| dense | 12 | 1.051 | 31.574 | ball_tree | 30.05× |
| mixed | 12 | 11.187 | 12.287 | brute | 1.10× |
| noise | 12 | 4.174 | 7.786 | brute | 1.87× |
| packed | 12 | 2.280 | 35.823 | brute | 15.71× |
| plane | 12 | 0.615 | 19.245 | ball_tree | 31.30× |
| sparse | 12 | 0.828 | 8.887 | brute | 10.73× |
| taxi | 12 | 0.695 | 20.085 | kd_tree | 28.91× |
| volume | 12 | 1.808 | 21.907 | auto | 12.12× |
| wide | 12 | 3.963 | 44.204 | ball_tree | 11.15× |

## Reproduction

Run from the repository root with the Python dependencies above.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" b8b4269b0
cp classic/dbscan_workload_test.go "$tmp/base/classic/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before")
  go test -tags "$tag" -c ./classic -o "$tmp/after"
  for phase in before after; do
    mkdir "$tmp/$phase-$tag"
    GOAI_DBSCAN_DIR="$tmp/$phase-$tag" "$tmp/$phase" -test.run TestExportDBSCANWorkload
    diff -qr "$tmp/before-" "$tmp/$phase-$tag"
  done
  for w in 1 12; do
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase" -test.run '^$' -test.bench '^BenchmarkDBSCANWorkload$' -test.benchmem -test.benchtime=100ms
    done
    if [ -z "$tag" ]; then
      VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/dbscan_compare.py "$tmp/after" --workers "$w"
    fi
  done
done
rm "$tmp/base/classic/dbscan_workload_test.go"
git worktree remove "$tmp/base"
```
