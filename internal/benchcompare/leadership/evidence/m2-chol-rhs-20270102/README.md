# Dense Cholesky solves with multiple right-hand sides

Apple M2 Pro, Go 1.27.5 darwin/arm64, SciPy 1.18.0 and NumPy 2.5.1.
The [workloads](../../../../../linalg/spd_workload_test.go) use the
same seeded symmetric positive-definite matrices as the
[panel scheduling study](../m2-chol-pipeline-20270102/README.md).
The [batch suite](../../../../../linalg/chol_batch_test.go) adds
the first solve and an explicitly warmed solve.

At twelve workers, native warmed solves improved by 2.06× with
32 columns and 2.59× with 64. Including construction and the first call,
the gains were 1.30× and 1.54×. The 32-column first call allocated
about 190 KB more. In the independent twelve-worker run GoAI beat
SciPy on all six fresh solves and four of six reuse cases. SciPy
still led on reuse for tail and many, and on one-worker multi reuse.

The large single-vector case was about 4% slower in the short
twelve-worker reuse and solve samples. A [reverse-order repeat](vector-repeat.txt)
with three 500 ms samples per build measured 0.790 to 0.794 ms for
reuse and 3.303 to 3.408 ms for a fresh solve. The repeat labels the
baseline with the added benchmark as matched.

## Method

The forward pass shares previously solved rows across four updates
on native ARM64 and two on portable Go. Each subtraction chain still
runs in ascending order. A reusable full-band factor of order at
least 768 prepares a transpose in its strict upper triangle on its
first solve with 24 or more columns. The factor and its copies share
a synchronization guard. Vector solves read only the lower triangle.
A fresh CholSolve skips the transpose.

For dense matrices of order at least 384 with 32 or more columns
divisible by eight, native parallel calls copy each group of eight
columns into contiguous storage for both substitutions. A worker
needs 64 bytes per matrix row. The pool retains buffers up to 256 KiB
each. Allocation measurements include new allocations during the run
and exclude retained buffers. The method always returns a fresh tensor.

| Case | Matrix order | RHS columns |
|---|---:|---:|
| dense | 512 | 8 |
| large | 1024 | 1 |
| many | 256 | 128 |
| mid | 384 | 3 |
| multi | 1024 | 32 |
| tail | 769 | 16 |
| uneven | 785 | 25 |
| wide | 768 | 64 |

## Measurements against 079ac7288

First includes FactorCholesky and the first Solve. Warm includes
only Solve after an untimed first call. Solve denotes CholSolve.
Reuse is the existing BenchmarkSPDReuse operation, which starts with
a prepared factor and includes any first-use cost once per benchmark.
The added benchmark file was also compiled against the prior revision
using a Go overlay. The commands below use a separate checkout.

Native timings are median milliseconds at twelve workers. Bytes and
allocations are per operation at that setting. Ratios divide prior
time by new time for the same build and worker limit. Each median
uses three 150 ms samples per build. Input construction is outside timing.

| Case | Operation | Prior ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Prior B | New B | Prior allocs | New allocs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | first | 0.833 | 0.707 | 1.07× | 1.18× | 1.02× | 1.16× | 2134863 | 2134832 | 16 | 16 |
| dense | reuse | 0.311 | 0.213 | 1.47× | 1.46× | 1.31× | 1.29× | 33088 | 33056 | 4 | 4 |
| dense | solve | 0.817 | 0.723 | 1.06× | 1.13× | 1.02× | 1.13× | 2134832 | 2134807 | 15 | 15 |
| dense | warm | 0.312 | 0.214 | 1.47× | 1.46× | 1.30× | 1.37× | 33088 | 33056 | 4 | 4 |
| large | first | 3.461 | 3.257 | 1.00× | 1.06× | 1.00× | 1.00× | 8405890 | 8405878 | 16 | 17 |
| large | reuse | 0.791 | 0.820 | 1.00× | 0.96× | 0.99× | 0.98× | 8512 | 8480 | 4 | 4 |
| large | solve | 3.299 | 3.446 | 1.01× | 0.96× | 1.00× | 1.00× | 8405852 | 8405786 | 15 | 15 |
| large | warm | 0.815 | 0.796 | 0.99× | 1.02× | 1.00× | 1.00× | 8512 | 8480 | 4 | 4 |
| many | reuse | 0.284 | 0.231 | 1.29× | 1.23× | 1.26× | 1.20× | 262507 | 262514 | 6 | 6 |
| many | solve | 0.439 | 0.435 | 1.23× | 1.01× | 1.20× | 1.08× | 789323 | 789320 | 16 | 16 |
| mid | reuse | 0.175 | 0.174 | 1.00× | 1.00× | 0.99× | 1.00× | 9792 | 9760 | 4 | 4 |
| mid | solve | 0.473 | 0.478 | 1.00× | 0.99× | 1.00× | 0.98× | 1193006 | 1192979 | 15 | 15 |
| multi | first | 4.704 | 3.606 | 1.04× | 1.30× | 1.03× | 1.20× | 8659904 | 8850018 | 18 | 28 |
| multi | reuse | 1.905 | 0.943 | 1.42× | 2.02× | 1.39× | 2.53× | 262504 | 266356 | 6 | 6 |
| multi | solve | 4.475 | 3.684 | 1.07× | 1.21× | 1.05× | 1.34× | 8659812 | 8857451 | 17 | 24 |
| multi | warm | 1.940 | 0.942 | 1.43× | 2.06× | 1.40× | 2.55× | 262504 | 265662 | 6 | 6 |
| tail | first | 2.022 | 1.672 | 1.03× | 1.21× | 1.03× | 1.32× | 4849337 | 4849334 | 18 | 20 |
| tail | reuse | 0.766 | 0.506 | 1.22× | 1.51× | 1.30× | 2.51× | 106840 | 106864 | 5 | 6 |
| tail | solve | 1.958 | 1.660 | 1.03× | 1.18× | 1.03× | 1.46× | 4848898 | 4848922 | 16 | 17 |
| tail | warm | 0.786 | 0.508 | 1.23× | 1.55× | 1.32× | 2.53× | 106840 | 106864 | 5 | 6 |
| uneven | first | 3.072 | 2.878 | 1.03× | 1.07× | 0.99× | 1.09× | 5102871 | 5102944 | 18 | 21 |
| uneven | warm | 1.728 | 1.544 | 1.12× | 1.12× | 1.07× | 1.38× | 164200 | 164208 | 6 | 6 |
| wide | first | 2.678 | 1.740 | 1.22× | 1.54× | 1.09× | 1.10× | 5118878 | 5254057 | 18 | 28 |
| wide | warm | 1.608 | 0.620 | 1.54× | 2.59× | 1.32× | 1.20× | 393577 | 404265 | 6 | 6 |

## External comparisons

The [driver](../../../../../testdata/bench_spd.py) uses independent
three-round medians. Go benchmark samples target 140 ms. Python
times are calls after warm-up. GOMAXPROCS controls Go workers and
VECLIB_MAXIMUM_THREADS and threadpoolctl limit native thread counts.
The Python libraries can choose their own algorithms and concurrency.

Times are milliseconds. NumPy uses general solve. SciPy uses its
positive-definite solver and cho_solve for reuse. Ratio divides SciPy
time by GoAI time. The CSV files also contain the structured cases
and SciPy controls with prepacked lower bands.

| Case | Operation | Workers | GoAI | NumPy | SciPy | Ratio |
|---|---|---:|---:|---:|---:|---:|
| mid | solve | 1 | 0.789 | 0.525 | 0.686 | 0.87× |
| mid | reuse | 1 | 0.171 | — | 0.212 | 1.24× |
| tail | solve | 1 | 5.342 | 3.476 | 2.980 | 0.56× |
| tail | reuse | 1 | 0.630 | — | 0.441 | 0.70× |
| multi | solve | 1 | 13.790 | 5.327 | 6.460 | 0.47× |
| multi | reuse | 1 | 2.579 | — | 1.665 | 0.65× |
| dense | solve | 1 | 1.651 | 1.111 | 1.229 | 0.74× |
| dense | reuse | 1 | 0.212 | — | 0.367 | 1.73× |
| large | solve | 1 | 12.546 | 5.378 | 6.359 | 0.51× |
| large | reuse | 1 | 0.768 | — | 1.518 | 1.97× |
| many | solve | 1 | 1.020 | 0.390 | 0.506 | 0.50× |
| many | reuse | 1 | 0.798 | — | 0.200 | 0.25× |
| mid | solve | 12 | 0.482 | 0.533 | 0.692 | 1.44× |
| mid | reuse | 12 | 0.175 | — | 0.220 | 1.26× |
| tail | solve | 12 | 1.786 | 4.026 | 3.046 | 1.71× |
| tail | reuse | 12 | 0.527 | — | 0.466 | 0.88× |
| multi | solve | 12 | 3.915 | 5.059 | 6.337 | 1.62× |
| multi | reuse | 12 | 0.931 | — | 1.564 | 1.68× |
| dense | solve | 12 | 0.721 | 1.034 | 1.198 | 1.66× |
| dense | reuse | 12 | 0.212 | — | 0.338 | 1.60× |
| large | solve | 12 | 3.303 | 4.902 | 6.155 | 1.86× |
| large | reuse | 12 | 0.827 | — | 1.440 | 1.74× |
| many | solve | 12 | 0.408 | 0.349 | 0.493 | 1.21× |
| many | reuse | 12 | 0.271 | — | 0.196 | 0.72× |
## Verification and reproduction

Factor and solution exports for all fourteen cases were compared byte
for byte within each build and worker count. TestCholReuse checks both
reusable APIs. The external driver checks positive diagonals, triangular
structure, reconstruction, solve residuals and numerical agreement with
the references at a relative tolerance of 2e-11. The maximum measured
relative error was below 2.15e-15.

The [solve tests](../../../../../linalg/chol_rhs_test.go) compare
each column with an independent vector solve. They cover concurrent
first use on copies of a factor, a transposed right-hand side, partial
blocks, upper-triangle preparation and unchanged inputs.
The following commands reproduce the benchmark protocol
from the repository root with the Python dependencies above.

```sh
set -eu
tmp=$(mktemp -d)
mkdir "$tmp/old" "$tmp/before" "$tmp/after"
git archive 079ac7288 | tar -xf - -C "$tmp/old"
cp linalg/chol_batch_test.go "$tmp/old/linalg/"
for tag in '' purego; do
  (cd "$tmp/old" && go test -tags="$tag" -c ./linalg -o "$tmp/base.test")
  go test -tags="$tag" -c ./linalg -o "$tmp/new.test"
  for p in 1 12; do
    export GOMAXPROCS=$p
    GOAI_SPD_DIR="$tmp/before" "$tmp/base.test" -test.run '^(TestExportSPD|TestCholReuse)$'
    GOAI_SPD_DIR="$tmp/after" "$tmp/new.test" -test.run '^(TestExportSPD|TestCholReuse)$'
    diff -qr "$tmp/before" "$tmp/after"
    for phase in base new new base base new; do
      echo "$phase"
      "$tmp/$phase.test" -test.run '^$' -test.benchmem -test.benchtime 150ms \
        -test.bench '^Benchmark(CholBatch|SPDWorkload|SPDReuse)$/^(many|mid|tail|large|multi|dense|uneven|wide)$/^(solve|reuse|first|warm)$'
    done > "$tmp/chr$tag-p$p.txt"
    if [ -z "$tag" ]; then
      VECLIB_MAXIMUM_THREADS=$p python3 testdata/bench_spd.py "$tmp/new.test" \
        --workers "$p" --rounds 3 > "$tmp/chr-ext$p.csv"
    fi
  done
done
```
