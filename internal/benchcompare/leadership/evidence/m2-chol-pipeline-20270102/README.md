# Dense Cholesky panel scheduling

Apple M2 Pro, Go 1.27.5 darwin/arm64, SciPy 1.18.0 and NumPy 2.5.1.
The [workloads](../../../../../linalg/spd_workload_test.go) use the
same seeded symmetric positive-definite matrices as the
[prior scheduling study](../m2-chol-lookahead-20261231/README.md).

Across the six dense cases of order 256–1024, native factorization
improved 1.33–1.73× at twelve workers. Pure Go improved 1.30–1.69×.
For the 1024×1024 large factorization the progress records cost about
8 KB per call and total allocation count fell from 32 to 11. The
single-worker factorization still uses the original serial path.
Small timing differences and variation in unchanged multi-column
reuse cases can reflect scheduling and machine load.

At twelve workers, GoAI led SciPy on all six fresh solves and trailed
on standalone factorization. The large single-vector solve took
3.30 ms against 6.16 ms in SciPy. At one worker SciPy led on both
fresh operations. Reusing the large factor favored GoAI at both
worker counts.

## Dependencies and scheduling

A single worker-pool call covers the dense factorization for matrices
of order 224 and above with more than one worker. Each claim updates
a block of up to 16 rows against a panel of 16 completed columns.
A block needs the preceding columns of its own rows and the diagonal
block of the current panel. The first claim in each panel also factors
the next diagonal block. Both dependencies refer to earlier claims.
The calling goroutine can therefore complete the job when the pool
is busy. A failed diagonal stops workers waiting for its pivots.

The dot products retain their original four accumulators and reduction
order. A dense single-vector solve updates four forward rows together
and still subtracts terms in increasing column order. The diagonal,
banded and multiple-right-hand-side substitution routines are unchanged.

## Measurements against ccc28a1bd

Native timings are median milliseconds at twelve workers. Bytes and
allocations are per operation at that setting. Ratios divide prior
time by new time for the same build and worker limit. Each median
uses three 120 ms samples per build. Reuse starts from an existing
factor. Input construction is outside timing.

| Case | Operation | Prior ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Prior B | New B | Prior allocs | New allocs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | factor | 0.814 | 0.493 | 0.99× | 1.65× | 1.00× | 1.56× | 2097786 | 2101741 | 19 | 11 |
| dense | reuse | 0.316 | 0.312 | 1.00× | 1.01× | 0.99× | 1.03× | 33088 | 33088 | 4 | 4 |
| dense | solve | 1.136 | 0.830 | 0.99× | 1.37× | 1.00× | 1.41× | 2130864 | 2134847 | 23 | 15 |
| large | factor | 3.626 | 2.471 | 0.98× | 1.47× | 0.99× | 1.69× | 8389440 | 8397315 | 32 | 11 |
| large | reuse | 1.253 | 0.771 | 1.52× | 1.63× | 1.53× | 1.57× | 8512 | 8512 | 4 | 4 |
| large | solve | 5.000 | 3.422 | 1.02× | 1.46× | 1.01× | 1.68× | 8397996 | 8405860 | 36 | 15 |
| many | factor | 0.196 | 0.147 | 1.00× | 1.33× | 1.01× | 1.30× | 524765 | 526806 | 10 | 10 |
| many | reuse | 0.360 | 0.285 | 0.97× | 1.26× | 1.00× | 1.40× | 262539 | 262513 | 6 | 6 |
| many | solve | 0.550 | 0.524 | 0.98× | 1.05× | 1.01× | 1.32× | 787273 | 789315 | 16 | 16 |
| mid | factor | 0.450 | 0.296 | 0.98× | 1.52× | 1.00× | 1.48× | 1180229 | 1183229 | 16 | 11 |
| mid | reuse | 0.179 | 0.175 | 1.01× | 1.02× | 0.99× | 0.94× | 9792 | 9792 | 4 | 4 |
| mid | solve | 0.623 | 0.469 | 0.98× | 1.33× | 1.00× | 1.39× | 1190019 | 1193018 | 20 | 15 |
| multi | factor | 3.652 | 2.455 | 1.00× | 1.49× | 1.00× | 1.69× | 8389440 | 8397309 | 32 | 11 |
| multi | reuse | 1.978 | 1.912 | 1.00× | 1.03× | 0.97× | 1.11× | 262504 | 262504 | 6 | 6 |
| multi | solve | 5.738 | 4.677 | 1.00× | 1.23× | 1.00× | 1.38× | 8651990 | 8659801 | 38 | 17 |
| odd | factor | 0.044 | 0.045 | 1.00× | 0.99× | 1.00× | 1.01× | 139588 | 139588 | 5 | 5 |
| odd | reuse | 0.036 | 0.035 | 1.00× | 1.03× | 0.98× | 1.02× | 5696 | 5696 | 4 | 4 |
| odd | solve | 0.078 | 0.078 | 1.00× | 1.00× | 1.00× | 1.00× | 145284 | 145284 | 9 | 9 |
| tail | factor | 2.035 | 1.174 | 0.97× | 1.73× | 1.00× | 1.66× | 4735711 | 4742064 | 26 | 11 |
| tail | reuse | 0.786 | 0.768 | 1.00× | 1.02× | 0.98× | 1.02× | 106840 | 106840 | 5 | 5 |
| tail | solve | 2.909 | 1.989 | 0.98× | 1.46× | 1.00× | 1.39× | 4842553 | 4848908 | 31 | 16 |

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
| mid | factor | 1 | 0.611 | 0.376 | 0.163 | 0.27× |
| mid | solve | 1 | 0.784 | 0.535 | 0.682 | 0.87× |
| tail | factor | 1 | 4.713 | 1.311 | 0.922 | 0.20× |
| tail | solve | 1 | 5.489 | 3.463 | 3.065 | 0.56× |
| multi | factor | 1 | 11.066 | 7.842 | 2.204 | 0.20× |
| multi | solve | 1 | 14.738 | 5.220 | 6.305 | 0.43× |
| dense | factor | 1 | 1.448 | 1.346 | 0.343 | 0.24× |
| dense | solve | 1 | 1.745 | 1.011 | 1.164 | 0.67× |
| large | factor | 1 | 11.028 | 8.156 | 2.317 | 0.21× |
| large | solve | 1 | 11.876 | 5.377 | 6.322 | 0.53× |
| large | reuse | 1 | 0.790 | — | 1.488 | 1.88× |
| many | factor | 1 | 0.203 | 0.282 | 0.075 | 0.37× |
| many | solve | 1 | 1.241 | 0.381 | 0.506 | 0.41× |
| mid | factor | 12 | 0.302 | 0.362 | 0.161 | 0.53× |
| mid | solve | 12 | 0.485 | 0.536 | 0.693 | 1.43× |
| tail | factor | 12 | 1.108 | 1.318 | 0.935 | 0.84× |
| tail | solve | 12 | 1.909 | 3.877 | 3.036 | 1.59× |
| multi | factor | 12 | 2.370 | 8.103 | 2.218 | 0.94× |
| multi | solve | 12 | 4.487 | 5.338 | 6.387 | 1.42× |
| dense | factor | 12 | 0.499 | 1.348 | 0.356 | 0.71× |
| dense | solve | 12 | 0.823 | 1.030 | 1.202 | 1.46× |
| large | factor | 12 | 2.298 | 7.925 | 2.188 | 0.95× |
| large | solve | 12 | 3.303 | 4.928 | 6.158 | 1.86× |
| large | reuse | 12 | 0.789 | — | 1.442 | 1.83× |
| many | factor | 12 | 0.150 | 0.275 | 0.073 | 0.49× |
| many | solve | 12 | 0.441 | 0.350 | 0.500 | 1.13× |
## Verification and reproduction

Factor and solution exports for all fourteen cases were compared byte
for byte within each build and worker count. TestCholReuse checks both
reusable APIs. The external driver checks positive diagonals, triangular
structure, reconstruction, solve residuals and numerical agreement with
the references at a relative tolerance of 2e-11. The maximum measured
relative error was below 2.15e-15.

The [pipeline tests](../../../../../linalg/chol_pipeline_test.go)
exercise row tails, serial equivalence, nested pool calls and the first
failing pivot. The following commands reproduce the benchmark protocol
from the repository root with the Python dependencies above.

```sh
set -eu
tmp=$(mktemp -d)
mkdir "$tmp/old" "$tmp/before" "$tmp/after"
git archive ccc28a1bd | tar -xf - -C "$tmp/old"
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
      "$tmp/$phase.test" -test.run '^$' -test.benchmem -test.benchtime 120ms \
        -test.bench '^BenchmarkSPD(Workload|Reuse)$/^(many|mid|tail|large|multi|dense|odd)$/^(factor|solve|reuse)$'
    done > "$tmp/chb$tag-p$p.txt"
    if [ -z "$tag" ]; then
      VECLIB_MAXIMUM_THREADS=$p python3 testdata/bench_spd.py "$tmp/new.test" \
        --workers "$p" --rounds 3 > "$tmp/chb-ext$p.csv"
    fi
  done
done
```
