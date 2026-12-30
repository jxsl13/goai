# Householder QR and least squares on Apple M2 Pro

Go 1.27.5 darwin/arm64, NumPy 2.5.1 and SciPy 1.18.0. All cases use the
same exported float64 inputs from deterministic uniform samples in [-1, 1).
Each QR call returns reduced Q and R. Each solve starts from A and B and
includes factorization. NumPy uses lstsq, SciPy uses pivoted gelsy, and
the last column uses SciPy's LAPACK dgels wrapper for unpivoted QR.
Library defaults for copying and finite checks are retained.

## External comparisons

Median milliseconds at a 12-worker limit. Go uses three 180 ms benchmark
samples. Python uses three calls after warm-up. GOMAXPROCS sets Go
concurrency. VECLIB_MAXIMUM_THREADS and threadpoolctl limit native thread
counts, with actual concurrency depending on the operation.

| Matrix and RHS count | Operation | GoAI | NumPy | SciPy | dgels |
| --- | --- | ---: | ---: | ---: | ---: |
| 192×192 | QR | 0.708 | 0.714 | 0.636 | |
| 192×192, 1 | Solve | 0.618 | 2.992 | 1.000 | 0.940 |
| 2048×48 | QR | 1.617 | 2.833 | 2.934 | |
| 2048×48, 8 | Solve | 1.324 | 1.882 | 2.148 | 1.568 |
| 256×64, 128 | Solve | 0.329 | 1.160 | 1.067 | 0.926 |
| 8192×8, 1 | Solve | 0.514 | 0.492 | 0.510 | 0.453 |

GoAI led on nine of the twelve 12-worker comparisons. SciPy led on
square QR and 8192×8 QR. LAPACK dgels led on the 8192×8 solve.
The [one-worker](comparison-1.csv) and [12-worker](comparison-12.csv)
tables include all timings and maximum relative errors. The comparison
checks Q orthogonality, triangular R, reconstruction and agreement of the
solutions to relative tolerance 2e-11. The maximum measured error was
1.69e-14.

## Paired Go results

The [one-worker](paired-1.txt) and [12-worker](paired-12.txt) logs compare
against 2d6669705 in alternating order. At 12 workers, QR improved
2.60–8.53× and solves improved 1.70–3.93×. The 192×192 QR allocation
fell from 1.78 MB to 1.05 MB. Holding a panel per worker can increase
memory use on some shapes. The 32×16 solve went from 10,256 to 10,944
bytes per call. Exported Q, R and solutions were byte-identical.

The separate [pure Go run](paired-pure.txt) used the same machine and
12 workers with the purego tag. Its medians improved 1.38–4.92× across
the 12 cases. It also produced byte-identical exports.

## Reproduction

```sh
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 2d6669705
cp linalg/qr_workload_test.go "$tmp/base/linalg/"
for tag in normal purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./linalg -o "$tmp/before.test")
  go test -tags "$tag" -c ./linalg -o "$tmp/after.test"
  for phase in before after; do
    mkdir -p "$tmp/$phase"
    GOAI_QR_DIR="$tmp/$phase" "$tmp/$phase.test" -test.run '^TestExportQRWorkload$'
  done
  diff -qr "$tmp/before" "$tmp/after"
  for w in 1 12; do
    duration=180ms
    if [ "$tag" = purego ]; then
      [ "$w" = 12 ] || continue
      duration=120ms
    fi
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkQRWorkload$' -test.benchmem -test.benchtime="$duration"
    done
    if [ "$tag" = normal ]; then
      VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_qr.py "$tmp/after.test" --workers "$w"
    fi
  done
done
rm "$tmp/base/linalg/qr_workload_test.go"
git worktree remove "$tmp/base"
```
