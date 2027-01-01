# Maximum absolute row and column sums

Apple M2 Pro, darwin/arm64, Go 1.27.5. The
[benchmark](../../../../../linalg/abs_test.go) uses contiguous matrices of
uniform random values in [-1, 1) from seed 1. Float32 cases use the same
values rounded to float32. Input creation and casting are outside the timer.

NormInf interleaves eight independent row sums on contiguous rows of at
least 32 values. Norm1 streams groups of eight adjacent columns on ARM64,
widening float32 before addition. Transposition swaps these paths. Every
sum visits its terms in original order. Both paths use the existing scalar
code for tails. Worker ranges start on multiples of eight. For at least
32 contiguous columns, the ARM64 vector path stays serial below 131072
elements because dispatch cost dominated on the 513×137 fixture.

## Measurements

Native medians improved by 1.33× to 5.14× across the 32 combinations.
At one worker the float64 256×4096 row norm took 175 µs, down from
901 µs. Its portable equivalent fell from 929 to 178 µs. Portable
column sums still use scalar arithmetic. Some were slower, with the
largest increase from 104 to 108 µs for float32 4096×256 at twelve
workers.

On a separate run the 4096×256 float64 row norm took 68 µs at twelve
workers versus 372 µs for NumPy and 813 µs for SciPy. At one worker
it took 179 µs versus 369 and 815 µs. The unchanged Frobenius norm
still trailed both libraries on this shape.

[All paired medians](paired.csv) divide the baseline time at 4a1a5a01d
by the updated time at the same worker limit. Three 120 ms samples per
revision ran in alternating order. Raw logs include allocation counts
for [native one](norm-1.txt), [native twelve](norm-12.txt),
[portable one](normpurego-1.txt) and [portable twelve](normpurego-12.txt).

The [one-worker](external-1.csv) and [twelve-worker](external-12.csv)
runs compare float64 results against NumPy 2.5.1 and SciPy 1.18.0 on
the same exported matrices. The driver takes five samples of each public
operation, including Python call overhead and SciPy's default finite
checks. Worker limits do not imply that every library uses every worker.
Only the one and inf rows measure changed operations. Frobenius and
spectral norms and SVD are controls.

## Verification and reproduction

Exports for the three float64 shapes were byte-identical across revisions,
builds and worker limits. The driver checks numerical agreement within
relative tolerance 2e-11 and absolute tolerance 1e-12. Go tests check
exact equality against ordered accessor sums for both input precisions,
including offset slices, transposes, nonfinite values and uneven sizes.

Run from the repository root at this change. The overlay restores the
baseline implementation while retaining the same benchmark harness.

```sh
tmp=$(mktemp -d)
git show 4a1a5a01d:linalg/derived.go > "$tmp/base.go"
printf '{"Replace":{"%s/linalg/derived.go":"%s/base.go"}}' "$PWD" "$tmp" > "$tmp/overlay.json"
for tag in '' purego; do
  go test -tags="$tag" -overlay="$tmp/overlay.json" -c ./linalg -o "$tmp/old$tag.test"
  go test -tags="$tag" -c ./linalg -o "$tmp/new$tag.test"
  for p in 1 12; do
    for v in old new; do
      dir="$tmp/$v$tag-$p"
      mkdir "$dir"
      GOAI_SPECTRUM_DIR="$dir" GOMAXPROCS=$p "$tmp/$v$tag.test" -test.run '^TestExportMatrixNorms$'
      diff -qr "$tmp/old-1" "$dir"
    done
    for v in old new new old old new; do
      echo "$v"
      GOMAXPROCS=$p "$tmp/$v$tag.test" -test.run '^$' -test.bench '^BenchmarkAbsNorms$' -test.benchtime 120ms
    done
  done
done
for p in 1 12; do
  VECLIB_MAXIMUM_THREADS=$p python3 testdata/bench_spectrum.py "$tmp/new.test" --workers "$p" --rounds 5
done
```
