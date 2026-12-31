# Grouped pivot updates for ARM64 LU

Apple M2 Pro, Go 1.27.5 darwin/arm64, SciPy 1.18.0, NumPy 2.5.1.
The [input shapes and numerical protocol](../m2-lu-tiles-20261231/README.md)
are unchanged. Native ARM64 groups eight pivots within each packed
32-column panel, then applies their updates to four columns at a time.
Row exchanges move eight doubles per iteration. The scratch size is
unchanged. The race and purego builds keep the portable algorithm.

## Factorization times in milliseconds

The [one-worker](paired-1.txt) and [12-worker](paired-12.txt) logs
contain five interleaved 120 ms samples per build. Speedup divides
the old median by the new median. The final two columns report
independent medians from three 100 ms Go runs and three warmed SciPy
calls. [One-worker](compare-1.csv) and [12-worker](compare-12.csv)
CSVs include fresh and reused solves, inverses and NumPy comparisons.

| Case | Workers | Before | After | Speedup | GoAI independent | SciPy |
|---|---:|---:|---:|---:|---:|---:|
| pair | 1 | 0.04433 | 0.04323 | 1.03× | 0.04497 | 0.04088 |
| triple | 1 | 1.41020 | 1.33502 | 1.06× | 1.32179 | 0.55596 |
| tail | 1 | 3.42610 | 3.26269 | 1.05× | 3.14989 | 1.49887 |
| block | 1 | 3.33221 | 3.19980 | 1.04× | 3.41066 | 1.53421 |
| small | 1 | 0.00417 | 0.00400 | 1.04× | 0.00401 | 0.00833 |
| odd | 1 | 0.11229 | 0.10417 | 1.08× | 0.10278 | 0.07567 |
| dense | 1 | 3.37139 | 3.20725 | 1.05× | 3.21120 | 1.65413 |
| large | 1 | 9.59116 | 9.28054 | 1.03× | 8.97183 | 2.77433 |
| many | 1 | 0.50011 | 0.46299 | 1.08× | 0.44413 | 0.24563 |
| band | 1 | 0.22831 | 0.21025 | 1.09× | 0.22770 | 1.34967 |
| diagonal | 1 | 0.11240 | 0.11586 | 0.97× | 0.11876 | 1.20617 |
| pair | 12 | 0.04447 | 0.04330 | 1.03× | 0.04291 | 0.04596 |
| triple | 12 | 1.14495 | 1.02865 | 1.11× | 1.02556 | 0.66279 |
| tail | 12 | 2.20789 | 2.00975 | 1.10× | 2.18700 | 1.36608 |
| block | 12 | 2.26306 | 2.00008 | 1.13× | 2.00191 | 1.81679 |
| small | 12 | 0.00412 | 0.00405 | 1.02× | 0.00400 | 0.00883 |
| odd | 12 | 0.10889 | 0.10261 | 1.06× | 0.10216 | 0.07863 |
| dense | 12 | 2.27027 | 2.01656 | 1.13× | 2.00843 | 1.69821 |
| large | 12 | 5.19923 | 4.54222 | 1.14× | 4.83731 | 2.51933 |
| many | 12 | 0.49299 | 0.43216 | 1.14× | 0.44770 | 0.25212 |
| band | 12 | 0.25152 | 0.21865 | 1.15× | 0.22537 | 1.44071 |
| diagonal | 12 | 0.11319 | 0.11188 | 1.01× | 0.13055 | 1.10208 |

The 768×768 factorization improved by 1.14× at 12 workers. SciPy still
led on the large dense cases. The single-worker diagonal control took
3% longer in the paired run. It uses neither grouped updates nor swaps.
Short timings vary on a shared host.

All 11 fixtures produced byte-identical exported solutions and inverses
against the one-worker baseline at both worker limits. The largest
relative error across external residual and reference checks was below
2.20e-12. TestLUPackedRemainders checks factor bits, permutations and
signs against scalar pivoting for each row remainder and singular columns.

## Reproduction

Run from the repository root with NumPy, SciPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 48662079c
(cd "$tmp/base" && go test -c ./linalg -o "$tmp/before.test")
git worktree remove "$tmp/base"
go test -c ./linalg -o "$tmp/after.test"
"$tmp/after.test" -test.run '^TestLU'
mkdir -p "$tmp/base-out" "$tmp/new-out"
GOAI_LU_DIR="$tmp/base-out" GOMAXPROCS=1 "$tmp/before.test" -test.run '^TestExportLU$'
for w in 1 12; do
  GOAI_LU_DIR="$tmp/new-out" GOMAXPROCS=$w "$tmp/after.test" -test.run '^TestExportLU$'
  diff -qr "$tmp/base-out" "$tmp/new-out"
  for phase in before after after before before after after before before after; do
    echo "$phase"
    GOMAXPROCS=$w "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkLUWorkload$/.*/factor' -test.benchmem -test.benchtime=120ms
  done
  VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_lu.py "$tmp/after.test" --workers "$w"
done
```
