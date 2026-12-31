# Dense pivoted LU on Apple M2 Pro

Go 1.27.5 darwin/arm64, SciPy 1.18.0, NumPy 2.5.1. All inputs are
seeded float64 matrices with a diagonal shift. Adjacent row swaps
exercise pivoting in every case except the diagonal control. The band
case has seven off-diagonals on either side before swapping rows.

| Case | Dimension | Right-hand sides |
|---|---:|---:|
| small | 32 | 1 |
| pair | 96 | 2 |
| odd | 131 | 5 |
| many | 256 | 128 |
| triple | 384 | 3 |
| dense | 512 | 8 |
| block | 512 | 64 |
| tail | 513 | 17 |
| large | 768 | 1 |
| band | 512 | 16 |
| diagonal | 512 | 1 |

Native ARM64 factorization transposes a 32-column panel when 128 or
more rows remain. Pivot selection and elimination then walk contiguous
columns. The scratch space costs 32 × n doubles per dense factorization
at those sizes. Smaller panels use row-major storage. The upper rows
and the rest of the matrix share four-row updates. In forward substitution
the same update can use different strides for the factor and right-hand
sides. A portable loop handles narrow groups of one to three columns.
Backward substitution retains the existing ascending subtraction order.

Paired logs contain three interleaved samples per build. Milliseconds
and bytes per call are native 12-worker medians. Ratios divide the median
from 0a3cf9b3a by the current median at matching build tags and worker
limits. Short timings can vary on a shared host.

External comparisons report separate three-sample medians. Go uses
100 ms benchmarks. Python times individual calls after warm-up.
GOMAXPROCS, VECLIB_MAXIMUM_THREADS and threadpoolctl limit the worker
counts. SciPy uses lu_factor, lu_solve, solve and inv. NumPy uses
solve and inv. The banded SciPy control starts with prepacked input.
Reuse excludes the factorization for both GoAI and SciPy. Fresh solves
and inverses include factorization. Each relative error is the largest
among all residual and reference checks for that input.

## Findings

At 12 workers, reusing a 512×512 factor with eight right-hand sides fell
from 308.63 to 215.36 µs. A 768×768 single-column solve with a cached
factor fell from 680.23 to 436.38 µs. Fresh factorization on that size
took 4.950 ms compared with 6.350 ms, with allocation traffic increasing
from 4.73 to 4.93 MB. The largest relative allocation increase for a
native factorization was 29.4% on the 131×131 case. The diagonal control
factor was about 7% slower in the native 12-worker sample. It uses the
existing banded path.

The exported solutions and inverses for all 11 fixtures matched the
baseline byte for byte within each build mode at one and 12 workers.
The maximum relative error across external checks was below 2.20e-12.
GoAI led the available references on 13 of 44 comparisons at each worker
limit. SciPy still led on large dense factorizations and reused solves.
On the 512×512 system with eight columns the independent run measured
215.27 µs for reuse in GoAI and 84.08 µs for SciPy.

## Factorization

| Case | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| band | 0.22494 | 0.22724 | 0.98× | 0.99× | 0.99× | 1.03× | 2105440 | 2105440 |
| block | 2.72269 | 2.14539 | 1.02× | 1.27× | 1.00× | 0.99× | 2106224 | 2236362 |
| dense | 2.65503 | 2.14693 | 1.03× | 1.24× | 1.00× | 1.00× | 2106226 | 2236358 |
| diagonal | 0.11406 | 0.12213 | 0.98× | 0.93× | 1.00× | 1.12× | 2105440 | 2105440 |
| large | 6.34959 | 4.94966 | 1.07× | 1.28× | 1.00× | 0.99× | 4732272 | 4926912 |
| many | 0.56182 | 0.47091 | 1.10× | 1.19× | 1.00× | 0.99× | 528753 | 594368 |
| odd | 0.12364 | 0.10433 | 1.05× | 1.19× | 1.00× | 1.01× | 141698 | 183344 |
| pair | 0.04679 | 0.04166 | 1.11× | 1.12× | 1.00× | 1.00× | 75315 | 76178 |
| small | 0.00425 | 0.00379 | 1.11× | 1.12× | 1.00× | 0.98× | 8688 | 8976 |
| tail | 2.68637 | 2.09312 | 1.03× | 1.28× | 1.00× | 0.98× | 2123520 | 2261842 |
| triple | 1.34718 | 1.08622 | 1.11× | 1.24× | 1.00× | 0.99× | 1186420 | 1284344 |

## Fresh solve

| Case | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| band | 0.26508 | 0.26692 | 0.97× | 0.99× | 1.00× | 1.02× | 2171264 | 2171264 |
| block | 3.40595 | 2.65079 | 1.12× | 1.28× | 1.00× | 0.99× | 2368702 | 2498826 |
| dense | 2.93724 | 2.38868 | 1.05× | 1.23× | 1.00× | 0.99× | 2139280 | 2269417 |
| diagonal | 0.14865 | 0.12749 | 0.99× | 1.17× | 1.02× | 1.00× | 2109760 | 2109760 |
| large | 6.96694 | 5.35740 | 1.10× | 1.30× | 1.01× | 1.02× | 4738647 | 4933280 |
| many | 0.85081 | 0.68852 | 1.21× | 1.24× | 1.00× | 1.00× | 791224 | 856840 |
| odd | 0.15841 | 0.13955 | 1.03× | 1.14× | 1.00× | 1.03× | 147361 | 189008 |
| pair | 0.05806 | 0.05023 | 1.16× | 1.16× | 1.03× | 1.02× | 77136 | 78000 |
| small | 0.00537 | 0.00479 | 1.13× | 1.12× | 1.02× | 1.02× | 9168 | 9456 |
| tail | 3.01767 | 2.45283 | 1.04× | 1.23× | 1.00× | 0.99× | 2197579 | 2335900 |
| triple | 1.55266 | 1.25631 | 1.11× | 1.24× | 1.00× | 1.01× | 1196184 | 1294063 |

## Reused factor

| Case | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| band | 0.03984 | 0.03991 | 0.99× | 1.00× | 1.00× | 1.01× | 65824 | 65824 |
| block | 0.62930 | 0.46147 | 1.34× | 1.36× | 1.00× | 0.97× | 262472 | 262472 |
| dense | 0.30863 | 0.21536 | 1.44× | 1.43× | 1.00× | 1.00× | 33056 | 33056 |
| diagonal | 0.00303 | 0.00304 | 1.00× | 1.00× | 1.00× | 1.01× | 4320 | 4320 |
| large | 0.68023 | 0.43638 | 1.56× | 1.56× | 1.56× | 1.56× | 6368 | 6368 |
| many | 0.25322 | 0.20919 | 1.31× | 1.21× | 1.00× | 1.01× | 262477 | 262473 |
| odd | 0.03507 | 0.03494 | 1.00× | 1.00× | 1.00× | 1.12× | 5664 | 5664 |
| pair | 0.01119 | 0.00855 | 1.31× | 1.31× | 1.29× | 1.29× | 1824 | 1824 |
| small | 0.00122 | 0.00103 | 1.18× | 1.18× | 1.18× | 1.18× | 480 | 480 |
| tail | 0.35254 | 0.29365 | 1.10× | 1.20× | 1.00× | 1.04× | 74056 | 74056 |
| triple | 0.17434 | 0.15031 | 1.16× | 1.16× | 1.15× | 1.15× | 9760 | 9760 |

## Inverse with factorization

| Case | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| band | 0.66794 | 0.66519 | 1.00× | 1.00× | 1.00× | 1.01× | 4203005 | 4202968 |
| block | 6.16580 | 4.75089 | 1.35× | 1.30× | 1.00× | 0.99× | 4203751 | 4333855 |
| dense | 6.10737 | 4.66797 | 1.36× | 1.31× | 1.00× | 0.98× | 4203709 | 4333857 |
| diagonal | 0.34526 | 0.34477 | 0.96× | 1.00× | 1.00× | 1.03× | 4202926 | 4202925 |
| large | 15.71821 | 12.15355 | 1.38× | 1.29× | 1.00× | 1.01× | 9451192 | 9645844 |
| many | 1.11828 | 0.86523 | 1.29× | 1.29× | 1.00× | 0.99× | 1053393 | 1118994 |
| odd | 0.24927 | 0.22071 | 1.04× | 1.13× | 1.00× | 0.99× | 281290 | 322940 |
| pair | 0.10225 | 0.09239 | 1.15× | 1.11× | 1.01× | 1.00× | 149380 | 150240 |
| small | 0.00861 | 0.00790 | 1.09× | 1.09× | 1.00× | 1.00× | 17168 | 17456 |
| tail | 7.25088 | 5.55248 | 1.43× | 1.31× | 1.00× | 1.00× | 4237416 | 4375744 |
| triple | 2.83154 | 2.19804 | 1.36× | 1.29× | 1.00× | 1.02× | 2366811 | 2464505 |

## External comparisons with 1 worker

| Case | Operation | GoAI ms | NumPy ms | SciPy ms | Prepacked SciPy ms | Max case relative error |
|---|---|---:|---:|---:|---:|---:|
| pair | factor | 0.04122 |  | 0.04150 |  | 1.25e-12 |
| pair | reuse | 0.00858 |  | 0.01312 |  | 1.25e-12 |
| pair | solve | 0.04985 | 0.04725 | 0.07200 |  | 1.25e-12 |
| pair | inverse | 0.11041 | 0.06592 | 0.09817 |  | 1.25e-12 |
| triple | factor | 1.34090 |  | 0.56450 |  | 3.47e-13 |
| triple | reuse | 0.15019 |  | 0.11254 |  | 3.47e-13 |
| triple | solve | 1.49935 | 0.64354 | 1.00463 |  | 3.47e-13 |
| triple | inverse | 6.57071 | 1.29683 | 1.44367 |  | 3.47e-13 |
| tail | factor | 3.23605 |  | 1.49313 |  | 2.19e-12 |
| tail | reuse | 0.56780 |  | 0.13937 |  | 2.19e-12 |
| tail | solve | 3.82669 | 1.67413 | 2.41029 |  | 2.19e-12 |
| tail | inverse | 24.26241 | 3.70121 | 3.99129 |  | 2.19e-12 |
| block | factor | 3.19750 |  | 1.53292 |  | 4.32e-13 |
| block | reuse | 1.29227 |  | 0.27663 |  | 4.32e-13 |
| block | solve | 4.51419 | 1.80396 | 2.38475 |  | 4.32e-13 |
| block | inverse | 15.46655 | 4.09800 | 3.19829 |  | 4.32e-13 |
| small | factor | 0.00366 |  | 0.00850 |  | 6.47e-16 |
| small | reuse | 0.00105 |  | 0.00750 |  | 6.47e-16 |
| small | solve | 0.00474 | 0.01133 | 0.02304 |  | 6.47e-16 |
| small | inverse | 0.00774 | 0.01287 | 0.01696 |  | 6.47e-16 |
| odd | factor | 0.10282 |  | 0.06929 |  | 1.08e-13 |
| odd | reuse | 0.03507 |  | 0.02550 |  | 1.08e-13 |
| odd | solve | 0.13903 | 0.09175 | 0.13029 |  | 1.08e-13 |
| odd | inverse | 0.30295 | 0.15483 | 0.19304 |  | 1.08e-13 |
| dense | factor | 3.19103 |  | 1.54546 |  | 4.36e-13 |
| dense | reuse | 0.21505 |  | 0.08396 |  | 4.36e-13 |
| dense | solve | 3.41813 | 1.59008 | 2.11408 |  | 4.36e-13 |
| dense | inverse | 15.49809 | 4.10004 | 3.19408 |  | 4.36e-13 |
| large | factor | 9.04024 |  | 2.74087 |  | 4.52e-13 |
| large | reuse | 0.43609 |  | 0.24192 |  | 4.52e-13 |
| large | solve | 9.47004 | 2.89254 | 4.46054 |  | 4.52e-13 |
| large | inverse | 50.64481 | 8.57546 | 7.24267 |  | 4.52e-13 |
| many | factor | 0.47319 |  | 0.24338 |  | 1.55e-13 |
| many | reuse | 0.68861 |  | 0.15000 |  | 1.55e-13 |
| many | solve | 1.15910 | 0.41775 | 0.64779 |  | 1.55e-13 |
| many | inverse | 1.91746 | 0.64767 | 0.64717 |  | 1.55e-13 |
| band | factor | 0.22518 |  | 1.28812 |  | 3.01e-16 |
| band | reuse | 0.03925 |  | 0.09588 |  | 3.01e-16 |
| band | solve | 0.27630 | 1.36129 | 1.62112 | 0.14104 | 3.01e-16 |
| band | inverse | 1.17382 | 3.73533 | 2.79883 |  | 3.01e-16 |
| diagonal | factor | 0.11596 |  | 1.00721 |  | 7.59e-17 |
| diagonal | reuse | 0.00299 |  | 0.10346 |  | 7.59e-17 |
| diagonal | solve | 0.11895 | 1.07479 | 1.31787 |  | 7.59e-17 |
| diagonal | inverse | 0.39004 | 3.16108 | 0.46896 |  | 7.59e-17 |

## External comparisons with 12 workers

| Case | Operation | GoAI ms | NumPy ms | SciPy ms | Prepacked SciPy ms | Max case relative error |
|---|---|---:|---:|---:|---:|---:|
| pair | factor | 0.04175 |  | 0.04254 |  | 1.25e-12 |
| pair | reuse | 0.00855 |  | 0.01550 |  | 1.25e-12 |
| pair | solve | 0.05004 | 0.04592 | 0.07271 |  | 1.25e-12 |
| pair | inverse | 0.09351 | 0.06400 | 0.09262 |  | 1.25e-12 |
| triple | factor | 1.10440 |  | 0.54612 |  | 3.47e-13 |
| triple | reuse | 0.15032 |  | 0.11688 |  | 3.47e-13 |
| triple | solve | 1.27703 | 0.64108 | 0.99679 |  | 3.47e-13 |
| triple | inverse | 2.27176 | 1.35163 | 1.43179 |  | 3.47e-13 |
| tail | factor | 2.14689 |  | 1.29713 |  | 2.19e-12 |
| tail | reuse | 0.29408 |  | 0.13683 |  | 2.19e-12 |
| tail | solve | 2.47040 | 1.66617 | 2.20925 |  | 2.19e-12 |
| tail | inverse | 5.56624 | 3.06854 | 3.80504 |  | 2.19e-12 |
| block | factor | 2.27117 |  | 1.52754 |  | 4.32e-13 |
| block | reuse | 0.46218 |  | 0.27496 |  | 4.32e-13 |
| block | solve | 2.74208 | 1.81046 | 2.38338 |  | 4.32e-13 |
| block | inverse | 4.77066 | 3.64654 | 3.22038 |  | 4.32e-13 |
| small | factor | 0.00384 |  | 0.00854 |  | 6.47e-16 |
| small | reuse | 0.00104 |  | 0.00750 |  | 6.47e-16 |
| small | solve | 0.00483 | 0.01087 | 0.02221 |  | 6.47e-16 |
| small | inverse | 0.00801 | 0.01287 | 0.01721 |  | 6.47e-16 |
| odd | factor | 0.10486 |  | 0.07179 |  | 1.08e-13 |
| odd | reuse | 0.03510 |  | 0.02383 |  | 1.08e-13 |
| odd | solve | 0.14002 | 0.09250 | 0.13146 |  | 1.08e-13 |
| odd | inverse | 0.22253 | 0.15492 | 0.19771 |  | 1.08e-13 |
| dense | factor | 2.21187 |  | 1.53742 |  | 4.36e-13 |
| dense | reuse | 0.21527 |  | 0.08408 |  | 4.36e-13 |
| dense | solve | 2.46610 | 1.57383 | 2.12213 |  | 4.36e-13 |
| dense | inverse | 4.70359 | 3.62396 | 3.21542 |  | 4.36e-13 |
| large | factor | 5.08324 |  | 2.16867 |  | 4.52e-13 |
| large | reuse | 0.43528 |  | 0.25658 |  | 4.52e-13 |
| large | solve | 5.41171 | 3.00725 | 4.03329 |  | 4.52e-13 |
| large | inverse | 12.29000 | 7.13000 | 7.18912 |  | 4.52e-13 |
| many | factor | 0.47037 |  | 0.24375 |  | 1.55e-13 |
| many | reuse | 0.21269 |  | 0.14988 |  | 1.55e-13 |
| many | solve | 0.69488 | 0.41687 | 0.63821 |  | 1.55e-13 |
| many | inverse | 0.87199 | 0.64733 | 0.64679 |  | 1.55e-13 |
| band | factor | 0.21966 |  | 1.27425 |  | 3.01e-16 |
| band | reuse | 0.04020 |  | 0.09554 |  | 3.01e-16 |
| band | solve | 0.27097 | 1.35242 | 1.60942 | 0.13971 | 3.01e-16 |
| band | inverse | 0.68166 | 3.27062 | 2.78325 |  | 3.01e-16 |
| diagonal | factor | 0.12176 |  | 1.00412 |  | 7.59e-17 |
| diagonal | reuse | 0.00300 |  | 0.10437 |  | 7.59e-17 |
| diagonal | solve | 0.14096 | 1.06783 | 1.32275 |  | 7.59e-17 |
| diagonal | inverse | 0.34646 | 2.69058 | 0.47533 |  | 7.59e-17 |

## Reproduction

Run at the repository root with NumPy, SciPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 0a3cf9b3a
cp linalg/lu_workload_test.go "$tmp/base/linalg/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./linalg -o "$tmp/before")
  go test -tags "$tag" -c ./linalg -o "$tmp/after"
  mkdir -p "$tmp/lu-before" "$tmp/lu-after"
  GOAI_LU_DIR="$tmp/lu-before" GOMAXPROCS=1 "$tmp/before" -test.run '^TestExportLU$'
  for w in 1 12; do
    GOAI_LU_DIR="$tmp/lu-after" GOMAXPROCS=$w "$tmp/after" -test.run '^TestExportLU$'
    diff -qr "$tmp/lu-before" "$tmp/lu-after"
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase" -test.run '^$' -test.bench '^BenchmarkLUWorkload$' -test.benchmem -test.benchtime=100ms
    done
    if [ -z "$tag" ]; then
      VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_lu.py "$tmp/after" --workers "$w"
    fi
  done
done
git -C "$tmp/base" restore linalg/lu_workload_test.go
git worktree remove "$tmp/base"
```
