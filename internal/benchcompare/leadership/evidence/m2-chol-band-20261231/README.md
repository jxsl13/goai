# Banded and repeated solves on Apple M2 Pro

Go 1.27.5 darwin/arm64, SciPy 1.18.0, NumPy 2.5.1. The Cholesky
benchmark uses seeded, diagonally dominant symmetric float64 matrices
and independent right-hand sides. The [preceding run](../m2-chol-panels-20261231/README.md)
describes the original ten cases. Four more cover a 16×16 dense matrix
with two right-hand sides (tiny), a 1024×1024 tridiagonal matrix with
one (tri), 513×513 with five subdiagonals and three right-hand sides
(narrow), and 1024×1024 with 47 subdiagonals and 16 right-hand sides
(broad). The original band case is 1024×1024 with 13 subdiagonals
and eight right-hand sides. The LU fixtures include row swaps.

## Methods

The Cholesky input scan tests the outer spans of candidate banded
rows for exact zero bits, and compares the interior pairs. The
original symmetry and bandwidth check handles any mismatch. LU also
skips exact zero spans when looking for wider bands. ARM64 reuses
the paired-column kernel for small dense inputs and bands of width
8 to 64. Diagonal and tridiagonal solves use one and two factor
entries per row respectively.

The paired tables use three interleaved samples per build. Milliseconds
and bytes per call are native 12-worker medians. Ratios divide the median
from ded550fdb by the new median at matching worker limits and build tags.
All paired cases use dense inputs. The external results are independent
three-sample medians. Go uses 140 ms samples for Cholesky and 100 ms
for LU. Python times individual calls after warm-up. GOMAXPROCS,
VECLIB_MAXIMUM_THREADS and threadpoolctl limit worker counts.

- **Factor** returns a dense lower triangle for Cholesky. The prepacked
  SciPy control accepts and returns compact storage.
- **Solve** starts with dense inputs and includes factorization. NumPy
  uses its general solver and SciPy uses its positive-definite solver.
- **Reuse** times only solving with an existing factor. GoAI uses
  FactorCholesky followed by Solve, with only Solve timed. SciPy uses
  cho_solve and, for packed cases, cho_solve_banded.
- **Packed** includes factorization and solving for both libraries,
  with the lower band already supplied. GoAI uses FactorCholeskyBanded
  and Solve. SciPy uses solveh_banded. Each library chooses its own
  algorithm and actual thread count.

The driver verifies the dense factor and solution against external
references. TestCholReuse checks that solutions from both new factor
constructors match the exported one-shot solution, including after
the original inputs are cleared. The [one-worker LU comparison](lu-1.csv)
and [12-worker LU comparison](lu-12.csv) also check inverses and repeated
solves against the SciPy and NumPy references.

## Findings

The one-worker diagonal solve improved 5.93× and the 12-worker version
improved 2.93× while cutting allocation traffic from 41,880 to 17,032
bytes per call. At 12 workers the 32×32 factor improved 1.17×. For the
13-subdiagonal case with eight right-hand sides, the paired fresh solve
fell from 0.351 to 0.224 ms. The longer check measured 0.344 to 0.194 ms.
The 512×512 dense Cholesky solve slowed in the short run and was within
1% of baseline in the longer check. Dense LU took about 3% longer in
the longer solve check.

GoAI led the available SciPy controls on ten of fourteen reused solves
and four of five fresh packed solves at 12 workers. At one worker these
counts were six and two. SciPy led on the tridiagonal packed solve at
both limits. The raw factor comparisons include different output sizes
for dense and packed storage.

All 14 SPD and seven LU exports matched the previous GoAI build byte for
byte at one and 12 workers within both native and pure-Go builds. Maximum
relative error was below 2.15e-15 for SPD and 4.52e-13 for LU across the
external checks.

## Factorization

| Case | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LU band | 0.33532 | 0.24473 | 1.35× | 1.37× | 1.49× | 1.18× | 2105442 | 2105443 |
| LU dense | 2.92637 | 3.23049 | 0.98× | 0.91× | 0.99× | 1.00× | 2106327 | 2106239 |
| LU diagonal | 0.21728 | 0.12067 | 1.70× | 1.80× | 1.48× | 1.24× | 2105444 | 2105444 |
| LU small | 0.00451 | 0.00437 | 0.92× | 1.03× | 0.96× | 0.97× | 8688 | 8688 |
| SPD band | 0.43470 | 0.33097 | 3.23× | 1.31× | 1.92× | 1.27× | 8391211 | 8388969 |
| SPD broad | 1.25427 | 0.40103 | 3.09× | 3.13× | 1.53× | 1.12× | 8391204 | 8388974 |
| SPD dense | 0.95877 | 1.00197 | 1.02× | 0.96× | 1.03× | 1.02× | 2098196 | 2098180 |
| SPD diagonal | 0.33998 | 0.26375 | 3.62× | 1.29× | 2.22× | 1.39× | 8389251 | 8388977 |
| SPD mid | 0.61031 | 0.54140 | 1.02× | 1.13× | 1.00× | 0.98× | 1180498 | 1180490 |
| SPD narrow | 0.22512 | 0.13319 | 2.25× | 1.69× | 2.02× | 1.36× | 2115064 | 2114897 |
| SPD small | 0.00371 | 0.00318 | 1.25× | 1.17× | 0.99× | 1.05× | 8424 | 8416 |
| SPD tiny | 0.00100 | 0.00097 | 1.11× | 1.03× | 1.23× | 1.02× | 2280 | 2272 |
| SPD tri | 0.37014 | 0.21407 | 3.36× | 1.73× | 2.64× | 1.54× | 8391234 | 8388968 |

## Fresh solve

| Case | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LU band | 0.37681 | 0.30380 | 1.35× | 1.24× | 1.18× | 1.12× | 2171267 | 2171269 |
| LU dense | 3.17067 | 3.03426 | 0.95× | 1.04× | 0.97× | 0.97× | 2139301 | 2139291 |
| LU diagonal | 0.22623 | 0.14512 | 1.68× | 1.56× | 1.45× | 1.20× | 2109763 | 2109762 |
| LU small | 0.00586 | 0.00580 | 0.97× | 1.01× | 0.97× | 0.93× | 9168 | 9168 |
| SPD band | 0.35061 | 0.22389 | 3.49× | 1.57× | 2.09× | 1.34× | 314202 | 311946 |
| SPD broad | 0.91672 | 0.44322 | 2.55× | 2.07× | 1.34× | 1.07× | 936822 | 934565 |
| SPD dense | 1.31007 | 1.44394 | 1.06× | 0.91× | 1.00× | 0.74× | 2131285 | 2131270 |
| SPD diagonal | 0.21116 | 0.07206 | 5.93× | 2.93× | 2.74× | 0.74× | 41880 | 17032 |
| SPD mid | 0.82134 | 0.71707 | 1.12× | 1.15× | 1.00× | 0.99× | 1190293 | 1190276 |
| SPD narrow | 0.11950 | 0.07194 | 2.81× | 1.66× | 1.96× | 1.53× | 80937 | 80777 |
| SPD small | 0.00504 | 0.00460 | 1.02× | 1.10× | 0.99× | 0.89× | 9000 | 8992 |
| SPD tiny | 0.00164 | 0.00161 | 1.00× | 1.02× | 1.23× | 0.98× | 2856 | 2848 |
| SPD tri | 0.26856 | 0.09281 | 5.55× | 2.89× | 2.54× | 2.06× | 60248 | 25224 |

## External comparisons with 1 worker

| Case | Operation | GoAI ms | NumPy ms | SciPy ms | Prepacked SciPy ms | Max relative error |
|---|---|---:|---:|---:|---:|---:|
| tiny | factor | 0.00110 | 0.00613 | 0.01071 |  | 1.43e-16 |
| tiny | solve | 0.00181 | 0.00662 | 0.02567 |  | 4.21e-16 |
| tiny | reuse | 0.00111 |  | 0.01304 |  | 2.45e-16 |
| tri | factor | 0.29695 | 8.35046 | 2.29721 | 0.03388 | 8.45e-17 |
| tri | solve | 0.14740 | 5.39304 | 6.21175 | 0.02179 | 1.57e-16 |
| tri | reuse | 0.02264 |  | 1.51450 | 0.01862 | 1.58e-16 |
| tri | packed | 0.04067 |  |  | 0.01708 | 1.49e-16 |
| narrow | factor | 0.11246 | 0.59950 | 0.37179 | 0.01675 | 1.04e-16 |
| narrow | solve | 0.06939 | 1.53992 | 1.57979 | 0.04225 | 2.44e-16 |
| narrow | reuse | 0.01911 |  | 0.29146 | 0.02817 | 2.44e-16 |
| narrow | packed | 0.04994 |  |  | 0.04183 | 2.32e-16 |
| broad | factor | 0.43097 | 7.97246 | 2.17654 | 0.21679 | 1.48e-16 |
| broad | solve | 0.50522 | 5.07833 | 6.10233 | 0.66338 | 5.98e-16 |
| broad | reuse | 0.19235 |  | 1.34858 | 0.45646 | 5.98e-16 |
| broad | packed | 0.59356 |  |  | 0.66283 | 5.98e-16 |
| mid | factor | 0.72391 | 0.36275 | 0.16425 |  | 1.18e-16 |
| mid | solve | 0.92313 | 0.53238 | 0.69208 |  | 1.16e-15 |
| mid | reuse | 0.21859 |  | 0.20908 |  | 1.16e-15 |
| tail | factor | 5.37345 | 1.32867 | 0.93063 |  | 1.29e-16 |
| tail | solve | 6.19074 | 3.50762 | 3.02838 |  | 1.63e-15 |
| tail | reuse | 0.98504 |  | 0.44746 |  | 1.63e-15 |
| multi | factor | 12.26680 | 7.89092 | 2.21267 |  | 1.98e-16 |
| multi | solve | 16.15499 | 5.30825 | 6.34150 |  | 2.1e-15 |
| multi | reuse | 4.79380 |  | 1.53325 |  | 1.86e-15 |
| small | factor | 0.00328 | 0.00554 | 0.00704 |  | 1.51e-16 |
| small | solve | 0.00461 | 0.01004 | 0.02425 |  | 4.05e-16 |
| small | reuse | 0.00150 |  | 0.00887 |  | 2.66e-16 |
| odd | factor | 0.05507 | 0.03992 | 0.02779 |  | 1.63e-16 |
| odd | solve | 0.09087 | 0.07567 | 0.11371 |  | 7.74e-16 |
| odd | reuse | 0.04378 |  | 0.03217 |  | 6.59e-16 |
| dense | factor | 1.73146 | 1.35129 | 0.34067 |  | 1.46e-16 |
| dense | solve | 2.13162 | 1.03242 | 1.18837 |  | 1.49e-15 |
| dense | reuse | 0.41590 |  | 0.33458 |  | 1.3e-15 |
| large | factor | 13.12730 | 7.95563 | 2.21196 |  | 1.98e-16 |
| large | solve | 13.88225 | 5.14863 | 6.11479 |  | 2.14e-15 |
| large | reuse | 1.61890 |  | 1.41983 |  | 1.49e-15 |
| many | factor | 0.39838 | 0.27787 | 0.07400 |  | 1.58e-16 |
| many | solve | 1.45469 | 0.34987 | 0.49154 |  | 1.03e-15 |
| many | reuse | 1.52226 |  | 0.19350 |  | 9.46e-16 |
| band | factor | 0.35717 | 7.92196 | 2.15900 | 0.03808 | 8.11e-17 |
| band | solve | 0.26653 | 5.02642 | 6.06687 | 0.18071 | 3.24e-16 |
| band | reuse | 0.06748 |  | 1.33633 | 0.14625 | 3.24e-16 |
| band | packed | 0.25592 |  |  | 0.18004 | 3.24e-16 |
| diagonal | factor | 0.26483 | 7.94700 | 2.19967 | 0.00637 | 1.06e-16 |
| diagonal | solve | 0.12359 | 5.13767 | 5.96342 | 0.01271 | 1.32e-16 |
| diagonal | reuse | 0.00392 |  | 1.45312 | 0.00821 | 1.32e-16 |
| diagonal | packed | 0.00784 |  |  | 0.01225 | 1.13e-16 |

## External comparisons with 12 workers

| Case | Operation | GoAI ms | NumPy ms | SciPy ms | Prepacked SciPy ms | Max relative error |
|---|---|---:|---:|---:|---:|---:|
| tiny | factor | 0.00091 | 0.00604 | 0.00838 |  | 1.43e-16 |
| tiny | solve | 0.00153 | 0.00575 | 0.02217 |  | 4.21e-16 |
| tiny | reuse | 0.00063 |  | 0.00912 |  | 2.45e-16 |
| tri | factor | 0.20637 | 8.84579 | 2.24483 | 0.02804 | 8.45e-17 |
| tri | solve | 0.09705 | 5.14204 | 6.51050 | 0.01796 | 1.57e-16 |
| tri | reuse | 0.01568 |  | 1.44896 | 0.01846 | 1.58e-16 |
| tri | packed | 0.03238 |  |  | 0.01654 | 1.49e-16 |
| narrow | factor | 0.12049 | 0.57783 | 0.37717 | 0.01925 | 1.04e-16 |
| narrow | solve | 0.07159 | 1.57496 | 1.58883 | 0.04171 | 2.44e-16 |
| narrow | reuse | 0.01653 |  | 0.28837 | 0.02775 | 2.44e-16 |
| narrow | packed | 0.04029 |  |  | 0.04100 | 2.32e-16 |
| broad | factor | 0.43626 | 8.35042 | 2.27413 | 0.22450 | 1.48e-16 |
| broad | solve | 0.43784 | 5.23908 | 6.42042 | 0.66887 | 5.98e-16 |
| broad | reuse | 0.16887 |  | 1.44021 | 0.45633 | 5.98e-16 |
| broad | packed | 0.41353 |  |  | 0.68650 | 5.98e-16 |
| mid | factor | 0.54959 | 0.40025 | 0.16812 |  | 1.18e-16 |
| mid | solve | 0.72632 | 0.53008 | 0.69496 |  | 1.16e-15 |
| mid | reuse | 0.17912 |  | 0.21904 |  | 1.16e-15 |
| tail | factor | 2.42742 | 1.76000 | 0.98979 |  | 1.29e-16 |
| tail | solve | 3.38590 | 4.35379 | 3.12417 |  | 1.63e-15 |
| tail | reuse | 0.78521 |  | 0.46542 |  | 1.63e-15 |
| multi | factor | 4.43408 | 8.43650 | 2.32063 |  | 1.98e-16 |
| multi | solve | 6.74908 | 5.72579 | 6.62312 |  | 2.1e-15 |
| multi | reuse | 2.06831 |  | 1.56625 |  | 1.86e-15 |
| small | factor | 0.00305 | 0.00596 | 0.00758 |  | 1.51e-16 |
| small | solve | 0.00440 | 0.00929 | 0.02433 |  | 4.05e-16 |
| small | reuse | 0.00125 |  | 0.00742 |  | 2.66e-16 |
| odd | factor | 0.05312 | 0.04046 | 0.02958 |  | 1.63e-16 |
| odd | solve | 0.08986 | 0.07671 | 0.11467 |  | 7.74e-16 |
| odd | reuse | 0.03582 |  | 0.03429 |  | 6.59e-16 |
| dense | factor | 0.98977 | 1.34038 | 0.34433 |  | 1.46e-16 |
| dense | solve | 1.30389 | 1.03350 | 1.22646 |  | 1.49e-15 |
| dense | reuse | 0.32448 |  | 0.35158 |  | 1.3e-15 |
| large | factor | 4.45106 | 8.31050 | 2.42050 |  | 1.98e-16 |
| large | solve | 5.89091 | 5.15117 | 6.66529 |  | 2.14e-15 |
| large | reuse | 1.24522 |  | 1.49375 |  | 1.49e-15 |
| many | factor | 0.25777 | 0.27358 | 0.07233 |  | 1.58e-16 |
| many | solve | 0.60812 | 0.35713 | 0.49150 |  | 1.03e-15 |
| many | reuse | 0.36341 |  | 0.19612 |  | 9.46e-16 |
| band | factor | 0.26597 | 8.29983 | 2.44338 | 0.03862 | 8.11e-17 |
| band | solve | 0.19311 | 5.18629 | 6.30458 | 0.18188 | 3.24e-16 |
| band | reuse | 0.05559 |  | 1.34775 | 0.14613 | 3.24e-16 |
| band | packed | 0.14208 |  |  | 0.17925 | 3.24e-16 |
| diagonal | factor | 0.20018 | 8.63275 | 2.29417 | 0.00758 | 1.06e-16 |
| diagonal | solve | 0.06773 | 5.19238 | 6.22858 | 0.01204 | 1.32e-16 |
| diagonal | reuse | 0.00308 |  | 1.44687 | 0.00800 | 1.32e-16 |
| diagonal | packed | 0.00670 |  |  | 0.01242 | 1.13e-16 |

## Longer checks

Five additional samples of 300 ms per build at 12 workers check the
dense controls and selected workloads. Times are medians.

| Build | Case | Operation | Before ms | After ms | Speedup |
|---|---|---|---:|---:|---:|
| Native | LU small | factor | 0.00428 | 0.00425 | 1.01× |
| Native | LU small | solve | 0.00553 | 0.00550 | 1.00× |
| Native | LU dense | factor | 2.75805 | 2.80284 | 0.98× |
| Native | LU dense | solve | 3.06820 | 3.15027 | 0.97× |
| Native | LU band | factor | 0.31901 | 0.22281 | 1.43× |
| Native | LU band | solve | 0.36254 | 0.28406 | 1.28× |
| Native | SPD small | factor | 0.00364 | 0.00307 | 1.19× |
| Native | SPD small | solve | 0.00505 | 0.00431 | 1.17× |
| Native | SPD dense | factor | 0.98414 | 0.97905 | 1.01× |
| Native | SPD dense | solve | 1.32086 | 1.30926 | 1.01× |
| Native | SPD band | factor | 0.43590 | 0.27931 | 1.56× |
| Native | SPD band | solve | 0.34357 | 0.19445 | 1.77× |
| Pure Go | SPD small | factor | 0.00379 | 0.00373 | 1.02× |
| Pure Go | SPD small | solve | 0.00502 | 0.00495 | 1.01× |
| Pure Go | SPD dense | factor | 2.33682 | 2.33115 | 1.00× |
| Pure Go | SPD dense | solve | 2.95290 | 2.93837 | 1.00× |
| Pure Go | SPD diagonal | factor | 0.33887 | 0.22703 | 1.49× |
| Pure Go | SPD diagonal | solve | 0.20959 | 0.09725 | 2.16× |

## Reproduction

Run at the repository root with NumPy, SciPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" ded550fdb
cp linalg/spd_workload_test.go "$tmp/base/linalg/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./linalg -o "$tmp/before")
  go test -tags "$tag" -c ./linalg -o "$tmp/after"
  for phase in before after; do
    mkdir -p "$tmp/spd-$phase" "$tmp/lu-$phase"
  done
  GOAI_SPD_DIR="$tmp/spd-before" GOAI_LU_DIR="$tmp/lu-before" GOMAXPROCS=1 "$tmp/before" -test.run '^TestExport(SPD|LU)$'
  for w in 1 12; do
    GOAI_SPD_DIR="$tmp/spd-after" GOAI_LU_DIR="$tmp/lu-after" GOMAXPROCS=$w "$tmp/after" -test.run '^(TestExportSPD|TestExportLU|TestCholReuse)$'
    diff -qr "$tmp/spd-before" "$tmp/spd-after"
    diff -qr "$tmp/lu-before" "$tmp/lu-after"
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase" -test.run '^$' -test.bench '^Benchmark(SPD|LU)Workload$/^(small|tiny|dense|tri|narrow|band|diagonal|broad|mid)$/^(factor|solve)$' -test.benchmem -test.benchtime=140ms
    done
    if [ -z "$tag" ]; then
      VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_spd.py "$tmp/after" --workers "$w"
      VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_lu.py "$tmp/after" --workers "$w"
    fi
  done
  pattern='^Benchmark(SPD|LU)Workload$/^(small|dense|band)$/^(factor|solve)$'
  if [ -n "$tag" ]; then
    pattern='^BenchmarkSPDWorkload$/^(small|dense|diagonal)$/^(factor|solve)$'
  fi
  for phase in before after after before before after after before before after; do
    echo "$phase"
    GOMAXPROCS=12 "$tmp/$phase" -test.run '^$' -test.bench "$pattern" -test.benchmem -test.benchtime=300ms
  done
done
git -C "$tmp/base" restore linalg/spd_workload_test.go
git worktree remove "$tmp/base"
```
