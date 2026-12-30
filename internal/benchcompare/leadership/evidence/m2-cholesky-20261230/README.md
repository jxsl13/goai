# Cholesky factorization and positive-definite solves

Apple M2 Pro, Go 1.27.5 darwin/arm64, NumPy 2.5.1 and SciPy 1.18.0.
The fixtures use fixed-seed, diagonally dominant symmetric float64 matrices
and independent right-hand sides. The banded case has 13 subdiagonals.
The Go calls take dense tensors and validate symmetry on every call.
Factorization returns a dense lower triangle. Each solve starts from A and B.

## External comparisons

Median milliseconds at a 12-worker limit. Go uses three 140 ms benchmark
samples. Python uses three calls after warm-up. GOMAXPROCS controls Go.
VECLIB_MAXIMUM_THREADS and threadpoolctl limit native thread counts.
The Python libraries choose their own algorithms and actual thread counts.

| Matrix and RHS count | Operation | GoAI | NumPy | SciPy | SciPy prepacked |
| --- | --- | ---: | ---: | ---: | ---: |
| 32×32 | Factor | 0.0039 | 0.0077 | 0.0112 | |
| 512×512, 8 | Solve | 2.304 | 1.029 | 1.212 | |
| 1024×1024 dense | Factor | 8.683 | 8.179 | 2.282 | |
| 1024×1024 dense, 1 | Solve | 10.046 | 5.156 | 6.310 | |
| 1024×1024 banded, 8 | Solve | 0.352 | 4.651 | 6.127 | 0.182 |
| 1024×1024 diagonal, 1 | Solve | 0.215 | 4.780 | 6.210 | 0.013 |

NumPy uses cholesky and its general solve. SciPy uses cholesky and
solve with assume_a="pos". The last column times solveh_banded with
known bandwidth and data packed before timing. The CSV files also time
cholesky_banded with compact output. GoAI led on the 32×32 matrix
and both structured inputs among the dense-input APIs. The packed
routines and most larger dense problems favor the external libraries.
See [one worker](comparison-1.csv) and [12 workers](comparison-12.csv).

The Python comparison verifies reconstruction, triangular structure,
positive diagonal, solve residual and agreement with each reference.
The maximum relative error was 2.15e-15 or less.

## Before and after

Against 9a42cf329, all 14 cases improved at both worker counts. In the
[12-worker samples](paired-12.txt), the 1024×1024 dense factorization
fell from 50.55 to 8.55 ms. The banded solve fell from 52.91 to 0.358 ms
and the diagonal solve from 50.70 to 0.213 ms. Their allocations fell from
8.59 MB to 314 KB and from 8.41 MB to 42 KB respectively. Parallel work
adds small scheduling allocations. The [one-worker samples](paired-1.txt)
include the same cases. Exported factors and solutions matched the
original build byte for byte.

The separate [pure Go run](paired-pure.txt) on this machine also
matched the baseline exports byte for byte. Its 12-worker medians improved
by 1.18–4.16× on dense cases and 102–199× on structured cases.

## Reproduction

```sh
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 9a42cf329
cp linalg/spd_workload_test.go "$tmp/base/linalg/"
for tag in normal purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./linalg -o "$tmp/before.test")
  go test -tags "$tag" -c ./linalg -o "$tmp/after.test"
  for phase in before after; do
    mkdir -p "$tmp/$phase"
    GOAI_SPD_DIR="$tmp/$phase" "$tmp/$phase.test" -test.run '^TestExportSPD$'
  done
  diff -qr "$tmp/before" "$tmp/after"
  for w in 1 12; do
    duration=140ms
    if [ "$tag" = purego ]; then
      [ "$w" = 12 ] || continue
      duration=120ms
    fi
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkSPDWorkload$' -test.benchmem -test.benchtime="$duration"
    done
    if [ "$tag" = normal ]; then
      VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_spd.py "$tmp/after.test" --workers "$w"
    fi
  done
done
rm "$tmp/base/linalg/spd_workload_test.go"
git worktree remove "$tmp/base"
```
