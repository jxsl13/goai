# Pivoted LU factorization, solves and inverses

Apple M2 Pro, Go 1.27.5 darwin/arm64, NumPy 2.5.1 and SciPy 1.18.0.
The fixtures use fixed-seed float64 data. Each matrix starts with uniform
random entries in [-0.5, 0.5) inside its band and a diagonal shift of 2.
Exchanging adjacent rows in every non-diagonal fixture exercises pivoting.
The banded case starts with seven diagonals on each side and fits within
eight on each side after the swaps.

Factor measures a fresh partial-pivoting LU decomposition. Reuse solves
with an existing factorization. Solve and inverse include factorization.
GoAI always starts with dense inputs. SciPy uses lu_factor, lu_solve,
solve with assume_a="gen", and inv. NumPy uses solve and inv. The banded
control uses scipy.linalg.solve_banded with prepacked input and known
bandwidth. It excludes packing and bandwidth detection.

Each reported time is the median of three samples. Go uses 100 ms
benchmark samples, and Python uses three calls after warm-up.
GOMAXPROCS controls Go workers. VECLIB_MAXIMUM_THREADS and threadpoolctl
set upper limits for native libraries. The comparison checks solve and
inverse residuals and numerical agreement with the Python references
to relative tolerance 2e-10. An independent scalar test checks pivot
ordering and the packed factors, including singular matrices.

## Results

Median milliseconds at a 12-worker limit. The two Go columns are from
alternating builds against a96b422c5. The final three columns are from
a separate run on the same fixtures.

| Input | Operation | Before | After | GoAI | SciPy | NumPy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 512×512 dense | Factor | 17.355 | 3.150 | 2.915 | 1.625 | |
| 512×512 dense, 8 RHS | Solve | 17.970 | 3.484 | 3.287 | 2.238 | 1.686 |
| 768×768 dense | Inverse | 66.831 | 17.316 | 17.222 | 7.983 | 7.712 |
| 256×256 dense, 128 RHS | Reuse | 0.831 | 0.299 | 0.302 | 0.156 | |
| 512×512 banded, 16 RHS | Solve | 18.287 | 0.377 | 0.362 | 1.764 | 1.475 |
| 512×512 diagonal, 1 RHS | Reuse | 0.300 | 0.0031 | 0.0031 | 0.132 | |

GoAI led the dense-input APIs on the small, banded and diagonal cases.
SciPy and NumPy led on most larger dense cases. SciPy took 0.156 ms
for the solve with a prepacked band. The largest relative error in the
12-worker comparison was below 4.52e-13.

In both native and pure Go 12-worker runs, 27 of 28 medians improved.
Reusing a 768×768 factor for one right-hand side rose from 684 to 693 µs
in the native run and from 675 to 691 µs in pure Go. The single-worker
native result rose from 716 to 736 µs. The exported solutions and inverses
matched the corresponding baseline binaries byte for byte.

- [Native comparisons with one worker](comparison-1.csv) and [12 workers](comparison-12.csv)
- [Paired one-worker](paired-1.txt), [paired 12-worker](paired-12.txt) and [pure Go 12-worker](paired-pure.txt) logs
- [Initial paired run](busy-12.txt) and [initial external comparison](busy-12.csv) during concurrent test suites. The 12-worker results above use the repeat run. The only intervening scheduling change affects portable builds.

## Reproduction

```sh
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" a96b422c5
cp linalg/lu_workload_test.go "$tmp/base/linalg/"
for tag in normal purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./linalg -o "$tmp/before.test")
  go test -tags "$tag" -c ./linalg -o "$tmp/after.test"
  for phase in before after; do
    mkdir -p "$tmp/$phase"
    GOAI_LU_DIR="$tmp/$phase" "$tmp/$phase.test" -test.run '^TestExportLU$'
  done
  diff -qr "$tmp/before" "$tmp/after"
  for w in 1 12; do
    if [ "$tag" = purego ] && [ "$w" = 1 ]; then continue; fi
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkLUWorkload$' -test.benchmem -test.benchtime=100ms
    done
    if [ "$tag" = normal ]; then
      VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_lu.py "$tmp/after.test" --workers "$w"
    fi
  done
done
rm "$tmp/base/linalg/lu_workload_test.go"
git worktree remove "$tmp/base"
```
