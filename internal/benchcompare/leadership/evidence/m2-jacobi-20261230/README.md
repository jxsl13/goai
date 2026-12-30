# Pseudoinverses and Jacobi column groups on Apple M2 Pro

Go 1.27.5 darwin/arm64, NumPy 2.5.1 and SciPy 1.18.0. All inputs are
float64. The [spectrum fixtures](../m2-spectrum-20261230/README.md)
supply small, square, tall, wide and one-hot matrices. The sparse case
retains every eighth column of a 512×128 dense matrix and zeros the rest.
The blocks case retains entries where row and column indices agree modulo
eight, producing eight independent groups. The dependent case pairs 32
columns with copies perturbed by uniform noise of amplitude 1e-8.

## Pseudoinverse medians in milliseconds

The first two columns compare fba35bc1d and this change in alternating
runs. The final three compare the new build and both Python libraries
in a separate run. All use a 12-worker limit. The machine was shared and
the two runs show substantial timing variation.

| Input | Go before | Go after | Go external run | NumPy | SciPy |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4096×128 one-hot | 80.204 | 1.498 | 1.792 | 25.122 | 27.665 |
| 512×128 sparse | 20.936 | 1.056 | 1.532 | 2.599 | 2.379 |
| 512×128 blocks | 29.453 | 1.863 | 2.834 | 5.006 | 5.379 |
| 192×192 dense | 38.324 | 28.902 | 48.065 | 3.735 | 3.469 |
| 2048×48 dense | 18.841 | 15.458 | 25.332 | 3.269 | 3.813 |
| 48×2048 dense | 19.293 | 15.409 | 47.500 | 5.407 | 4.706 |

Every 12-worker pseudoinverse median improved over the previous build.
GoAI led both libraries on the three structured inputs. Dense and nearly
dependent inputs remain slower than the leading external result.
The one-hot allocation fell from 17.05 MB to 8.53 MB. Small reduced SVD
slowed from 66.1 to 67.9 µs at 12 workers. At one worker small and wide
SVD rose from 69.7 to 76.4 µs and 30.7 to 34.2 ms respectively.

[Paired one-worker](paired-1.txt) and [12-worker](paired-12.txt) logs
include allocation counts. [One-worker](comparison-1.csv) and
[12-worker](comparison-12.csv) comparisons include all timings and errors.
Go uses three 120 ms benchmark samples. Each Python library uses three
timed calls after warm-up, with reduced SVD and relative pseudoinverse
cutoff 1e-15. GOMAXPROCS, VECLIB_MAXIMUM_THREADS and threadpoolctl
set upper limits on concurrency.

## Accuracy and reproduction

The two Go builds exported byte-identical inputs, factors and inverses
for all eight cases. The Python comparison checks relative Frobenius
residuals for SVD reconstruction and A A⁺ A, together with relative
errors against both libraries for singular values and inverses.
The threshold is 2e-11 except for the nearly dependent pseudoinverse,
where it is 1e-6. Its measured relative error was 7.84e-8.

```sh
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" fba35bc1d
cp linalg/pinv_workload_test.go "$tmp/base/linalg/"
(cd "$tmp/base" && go test -c ./linalg -o "$tmp/before.test")
rm "$tmp/base/linalg/pinv_workload_test.go"
git worktree remove "$tmp/base"
go test -c ./linalg -o "$tmp/after.test"
for phase in before after; do
  mkdir "$tmp/$phase"
  GOAI_INVERSE_DIR="$tmp/$phase" "$tmp/$phase.test" -test.run '^TestExportInverseWorkload$'
done
diff -qr "$tmp/before" "$tmp/after"
for w in 1 12; do
  for phase in before after after before before after; do
    echo "$phase"
    GOMAXPROCS=$w "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkInverseWorkload$' -test.benchmem -test.benchtime=120ms
  done
  VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_inverse_workload.py "$tmp/after.test" --workers "$w"
done
```
