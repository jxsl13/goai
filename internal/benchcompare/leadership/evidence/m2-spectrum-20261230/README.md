# Matrix norms and singular values on Apple M2 Pro

Go 1.27.5 darwin/arm64, NumPy 2.5.1 and SciPy 1.18.0. All inputs are
float64. Dense matrices use seeded uniform samples in [-1, 1). The
4096×128 one-hot matrix cycles through the columns, so each column has
32 entries equal to one. The disjoint-column shortcut applies when each
row has at most one nonzero after orienting the matrix tall. It verifies
that condition and bounds the squared norms before skipping Jacobi sweeps.
Generic dense and sparse inputs with overlapping columns still use Jacobi.

## Results

Median milliseconds at 12 workers from three samples per implementation.
The external comparison and the before/after runs are separate.
Go uses 120 ms benchmark samples. Python uses three warmed calls to
each library with its default algorithms and reduced SVD outputs.
GOMAXPROCS sets Go concurrency. The Python process sets
VECLIB_MAXIMUM_THREADS and threadpoolctl limits. These are upper limits
and actual thread use depends on the library and input.

| Operation | Shape | GoAI | NumPy | SciPy |
| --- | --- | ---: | ---: | ---: |
| SVD | 192×192 dense | 30.710 | 3.301 | 3.324 |
| SVD | 2048×48 dense | 14.319 | 3.100 | 3.476 |
| SVD | 48×2048 dense | 15.820 | 4.768 | 4.286 |
| SVD | 4096×128 one-hot | 1.507 | 21.047 | 24.003 |
| Spectral norm | 4096×128 one-hot | 0.296 | 10.269 | 10.649 |
| Maximum absolute column sum | 4096×256 | 0.116 | 0.387 | 0.546 |
| Maximum absolute row sum | 4096×256 | 0.184 | 0.413 | 0.850 |
| Frobenius norm | 4096×256 | 1.265 | 0.163 | 0.293 |

See [one-worker](comparison-1.csv) and [12-worker](comparison-12.csv)
comparisons for all 19 cases. NumPy and SciPy led on general dense SVD
and spectral norm. GoAI retains a single row-major accumulator for the
Frobenius norm to preserve the original floating-point order.

Against c57aeb708, the 12-worker square SVD median fell from 91.40 to
30.81 ms. The one-hot spectral norm fell from 45.37 to 0.307 ms and
allocated about 3.3 KB versus 13.0 MB. Parallel scheduling adds small
allocations per wave. At one worker, small SVD rose from 71.7 to 78.3 µs.
[One-worker](paired-1.txt) and [12-worker](paired-12.txt) logs include
all paired samples and allocation counts.

## Reproduction

The Go exports check the same matrices, U, singular values, V, rank,
condition number and norms byte for byte between revisions. The Python
driver checks reconstruction, orthogonality and agreement of the values
and metrics within relative tolerance 2e-11 and absolute tolerance 1e-12.
It times only the operations in the CSV files.

```sh
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" c57aeb708
cp linalg/spectrum_bench_test.go "$tmp/base/linalg/"
(cd "$tmp/base" && go test -c ./linalg -o "$tmp/before.test")
rm "$tmp/base/linalg/spectrum_bench_test.go"
git worktree remove "$tmp/base"
go test -c ./linalg -o "$tmp/after.test"
for phase in before after; do
  mkdir "$tmp/$phase"
  GOAI_SPECTRUM_DIR="$tmp/$phase" "$tmp/$phase.test" -test.run '^TestExportSpectrum$'
done
diff -qr "$tmp/before" "$tmp/after"
for w in 1 12; do
  for phase in before after after before before after; do
    echo "$phase"
    GOMAXPROCS=$w "$tmp/$phase.test" -test.run '^$' -test.bench '^Benchmark(Spectrum|MatrixNorms)$' -test.benchmem -test.benchtime=120ms
  done
  VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_spectrum.py "$tmp/after.test" --workers "$w"
done
```
