# DBSCAN radius filtering on Apple M2 Pro

Go 1.27.5 darwin/arm64, NumPy 2.5.1, SciPy 1.18.0, scikit-learn 1.9.0.
The fixtures use three Gaussian populations, seven samples per core
threshold and a fixed seed. See densityWorkloads in
classic/dbscan_workload_test.go for the shapes, radii and metrics.

## Paired fits

Each log alternates the base at 644706111 and the new implementation
for three samples per binary with 100 ms benchmark targets. The times
and allocated bytes per fit below are native one-worker medians. Ratios
divide old time by new time at matching worker limits and build tags.
All fixture data, labels and core masks matched byte for byte between
the base and new binaries, including pure-Go builds.

The new Euclidean workloads cover four through fifteen features.
Street, blocks and avenue exercise Manhattan filtering. The planar,
volume, dense, city, packed, wide and sparse cases serve as controls.
These timings come from a shared machine and small differences can
reflect system load. Allocation traffic excludes input generation.

| Case | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| avenue | 183.555 | 10.174 | 18.04× | 10.77× | 3.38× | 3.37× | 373840 | 531912 |
| blocks | 133.054 | 4.995 | 26.64× | 13.02× | 5.02× | 8.71× | 340976 | 433384 |
| city | 2.885 | 2.827 | 1.02× | 1.00× | 1.38× | 1.05× | 263960 | 263960 |
| dense | 2.731 | 2.675 | 1.02× | 1.00× | 1.19× | 0.53× | 263832 | 263832 |
| fifteen | 136.285 | 7.044 | 19.35× | 12.13× | 10.39× | 2.25× | 745840 | 708680 |
| five | 35.772 | 2.242 | 15.95× | 7.38× | 4.91× | 14.69× | 472352 | 443120 |
| four | 23.977 | 2.128 | 11.26× | 6.27× | 7.95× | 13.12× | 496912 | 459424 |
| mixed | 94.892 | 6.367 | 14.90× | 7.29× | 7.56× | 1.88× | 1188784 | 1141128 |
| nine | 111.472 | 6.371 | 17.50× | 9.20× | 6.51× | 5.69× | 857024 | 827864 |
| noise | 31.427 | 1.370 | 22.94× | 10.46× | 8.00× | 2.66× | 274832 | 237472 |
| packed | 6.626 | 6.450 | 1.03× | 1.00× | 1.69× | 1.47× | 8616817 | 8616817 |
| plane | 1.239 | 1.246 | 0.99× | 0.99× | 1.07× | 0.93× | 445256 | 445256 |
| seven | 42.933 | 1.673 | 25.66× | 11.73× | 11.36× | 5.64× | 274928 | 237568 |
| six | 53.623 | 3.490 | 15.37× | 7.24× | 7.38× | 10.62× | 709536 | 680248 |
| sparse | 3.588 | 3.561 | 1.01× | 0.99× | 1.28× | 1.64× | 287088 | 287088 |
| street | 77.217 | 8.129 | 9.50× | 5.05× | 1.79× | 5.84× | 1287216 | 1338544 |
| taxi | 1.421 | 1.420 | 1.00× | 0.98× | 0.91× | 1.94× | 445288 | 445288 |
| ten | 350.459 | 12.769 | 27.45× | 17.32× | 11.69× | 1.85× | 910272 | 842200 |
| twelve | 118.927 | 5.863 | 20.28× | 9.72× | 6.95× | 3.79× | 834512 | 796240 |
| volume | 5.565 | 5.712 | 0.97× | 1.01× | 0.95× | 1.05× | 243313 | 243312 |
| wide | 7.977 | 7.878 | 1.01× | 0.99× | 1.14× | 0.73× | 265656 | 265656 |

The three new Manhattan fixtures allocate more memory for the sorted
index. At 12 workers pure-Go control results were unusually variable,
including a 0.53× dense ratio. The repeat logs use the reverse phase
order at both worker counts. In that run the 12-worker pure-Go control
ratios were 0.98–1.01× and the changed cases were 2.24–8.28×. The
table above retains the original run.


## Comparison with scikit-learn

Each CSV reports medians of three timed samples following warmup on
the same exported float64 inputs. Go uses a 100 ms benchmark target
per sample. Python times one full fit per sample. The harness verifies
labels and core indices against every backend. It sets GOMAXPROCS,
n_jobs and thread pool limits to the indicated worker count. Actual
parallelism may vary. Each ratio divides the fastest scikit-learn
median across auto, brute, kd_tree and ball_tree by the Go median.
These are independent runs from the paired Go benchmarks above.

| Case | Workers | GoAI ms | sklearn ms | Backend | Ratio |
|---|---:|---:|---:|---|---:|
| avenue | 1 | 10.232 | 81.548 | ball_tree | 7.97× |
| blocks | 1 | 4.246 | 40.186 | ball_tree | 9.46× |
| city | 1 | 2.893 | 64.041 | ball_tree | 22.14× |
| dense | 1 | 2.778 | 53.773 | ball_tree | 19.36× |
| fifteen | 1 | 6.747 | 21.740 | brute | 3.22× |
| five | 1 | 2.269 | 19.828 | brute | 8.74× |
| four | 1 | 1.767 | 16.261 | ball_tree | 9.20× |
| mixed | 1 | 6.669 | 24.575 | brute | 3.69× |
| nine | 1 | 5.165 | 22.749 | brute | 4.40× |
| noise | 1 | 1.389 | 18.644 | brute | 13.43× |
| packed | 1 | 6.534 | 60.046 | brute | 9.19× |
| plane | 1 | 1.286 | 18.252 | ball_tree | 14.19× |
| seven | 1 | 1.661 | 19.765 | brute | 11.90× |
| six | 1 | 3.600 | 20.492 | brute | 5.69× |
| sparse | 1 | 3.565 | 19.965 | auto | 5.60× |
| street | 1 | 7.780 | 42.492 | ball_tree | 5.46× |
| taxi | 1 | 1.446 | 18.098 | ball_tree | 12.52× |
| ten | 1 | 12.807 | 88.040 | brute | 6.87× |
| twelve | 1 | 5.929 | 24.337 | brute | 4.10× |
| volume | 1 | 5.489 | 41.622 | ball_tree | 7.58× |
| wide | 1 | 7.639 | 114.458 | ball_tree | 14.98× |
| avenue | 12 | 2.401 | 43.693 | auto | 18.20× |
| blocks | 12 | 2.353 | 35.412 | kd_tree | 15.05× |
| city | 12 | 1.519 | 30.326 | ball_tree | 19.96× |
| dense | 12 | 1.346 | 31.376 | ball_tree | 23.32× |
| fifteen | 12 | 9.368 | 19.521 | brute | 2.08× |
| five | 12 | 0.853 | 8.893 | brute | 10.42× |
| four | 12 | 0.703 | 9.704 | brute | 13.79× |
| mixed | 12 | 1.753 | 18.760 | ball_tree | 10.70× |
| nine | 12 | 1.485 | 13.147 | brute | 8.86× |
| noise | 12 | 0.473 | 7.283 | brute | 15.41× |
| packed | 12 | 2.623 | 36.180 | auto | 13.79× |
| plane | 12 | 2.994 | 17.633 | auto | 5.89× |
| seven | 12 | 0.506 | 9.147 | brute | 18.06× |
| six | 12 | 1.089 | 13.433 | brute | 12.34× |
| sparse | 12 | 0.944 | 12.768 | brute | 13.53× |
| street | 12 | 2.228 | 32.815 | ball_tree | 14.73× |
| taxi | 12 | 0.767 | 18.085 | auto | 23.56× |
| ten | 12 | 2.868 | 47.649 | ball_tree | 16.62× |
| twelve | 12 | 10.666 | 12.913 | brute | 1.21× |
| volume | 12 | 2.141 | 21.775 | kd_tree | 10.17× |
| wide | 12 | 5.693 | 56.583 | ball_tree | 9.94× |

## Reproduction

Run from the repository root with the Python dependencies above.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 644706111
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
git -C "$tmp/base" restore classic/dbscan_workload_test.go
git worktree remove "$tmp/base"
```

To reproduce the pure-Go repeat logs, use only the purego tag in the
outer loop and reverse the timing order to after, before, before,
after, after, before.
