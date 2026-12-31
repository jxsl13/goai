# Dense Cholesky scheduling and input validation on Apple M2 Pro

Go 1.27.5 darwin/arm64, SciPy 1.18.0, NumPy 2.5.1. Baseline
a509921f0. All cases use seeded, symmetric, diagonally dominant
float64 matrices with independent right-hand sides.

## Implementation

When the lower-left entry proves full bandwidth, a row-major float64
input can be validated while copying the lower triangle. Native ARM64
compares full off-diagonal tiles with their transposes. Mismatches
go through the numerical tolerance check. Invalid matrices retain the
original row-order error reporting.

For larger dense matrices the first worker updates the next diagonal
panel and factors it while other workers solve disjoint rows below.
Workers read the completed pivots of the current panel. The next
dispatch waits for both tasks. Each dot product retains the four-lane
accumulation order. Serial runs use wider panels.

## Workloads

| Fixture | Order | Subdiagonals | Right-hand sides |
|---|---:|---:|---:|
| tiny | 16 | 15 | 2 |
| small | 32 | 31 | 1 |
| odd | 129 | 128 | 5 |
| many | 256 | 255 | 128 |
| mid | 384 | 383 | 3 |
| dense | 512 | 511 | 8 |
| tail | 769 | 768 | 16 |
| large | 1024 | 1023 | 1 |
| multi | 1024 | 1023 | 32 |
| diagonal | 1024 | 0 | 1 |
| tri | 1024 | 1 | 1 |
| narrow | 513 | 5 | 3 |
| band | 1024 | 13 | 8 |
| broad | 1024 | 47 | 16 |

The [paired benchmarks](../../../../../linalg/spd_workload_test.go)
use three interleaved samples per build at a 140 ms target. The
time and allocation columns are native 12-worker medians. Ratios divide
old by new median at matching worker limits and build tags. Pure denotes
purego. The longer runs use five 280 ms samples per build with reversed
phase order. Absolute timings can vary with system load.

The [external driver](../../../../../testdata/bench_spd.py) reports
medians of five 140 ms Go samples and five Python calls after warm-up.
GOMAXPROCS controls Go workers. VECLIB_MAXIMUM_THREADS and threadpoolctl
set native thread limits. Input construction, export and correctness
checks are outside timing.

Factor and solve take dense inputs. NumPy uses general solve and
SciPy uses its positive-definite solver. Reuse starts from an
existing factor. Packed measures a fresh solve with both libraries
starting from the lower bands. The SciPy banded control excludes
packing. The driver checks positive diagonals, triangular structure,
reconstruction and solve residuals and numerical agreement with the
references at a relative tolerance of 2e-11.

## Results and limitations

For the 1024×1024 large fixture the 12-worker native factorization
fell from 4.33 to 3.52 ms. The longer repeat measured 4.33 to 3.59 ms
and the fresh solve improved from 5.72 to 5.03 ms. At 512×512 the
longer factorization median fell from 0.96 to 0.81 ms.

At 12 workers the separate large comparison measured 3.56 ms in GoAI,
7.91 ms in NumPy and 2.20 ms in SciPy for factorization. The solve
took 5.10 ms, 5.02 ms and 6.11 ms respectively. GoAI led SciPy on
six of nine full-bandwidth fresh solves and two of nine factorizations.
These measurements include validation and output allocation.

The single-worker purego timings varied across runs. In the longer
repeat, factorization of the large fixture improved 2%, while the
512×512 solve took 6% longer and the 47-subdiagonal solve took 7%
longer. The 12-worker native 256×256 factor used three additional
allocations. Full-bandwidth float64 candidates with a nonzero
bottom-left entry allocate the output before symmetry validation
finishes, including when a later validation check fails.

All 14 exported factors and solutions matched the baseline byte for
byte in native and purego at one and 12 workers. The largest relative
error across all external comparisons was below 2.15e-15.

## Paired Go benchmarks

| Fixture | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op | Old allocs | New allocs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tiny/factor | 0.000920 | 0.000926 | 1.00× | 0.99× | 0.96× | 0.94× | 2272 | 2272 | 3 | 3 |
| tiny/solve | 0.001525 | 0.001531 | 0.98× | 1.00× | 0.95× | 1.02× | 2848 | 2848 | 7 | 7 |
| tri/factor | 0.210812 | 0.211554 | 0.94× | 1.00× | 0.95× | 1.03× | 8388978 | 8388984 | 6 | 6 |
| tri/solve | 0.092614 | 0.092857 | 0.99× | 1.00× | 0.93× | 1.04× | 25224 | 25224 | 10 | 10 |
| narrow/factor | 0.117970 | 0.116793 | 0.95× | 1.01× | 0.88× | 1.13× | 2114904 | 2114899 | 22 | 22 |
| narrow/solve | 0.068649 | 0.071663 | 0.98× | 0.96× | 0.94× | 1.06× | 80777 | 80777 | 26 | 26 |
| broad/factor | 0.389157 | 0.381933 | 1.00× | 1.02× | 0.85× | 1.01× | 8388970 | 8388967 | 6 | 6 |
| broad/solve | 0.431893 | 0.425466 | 1.00× | 1.02× | 0.94× | 1.02× | 934565 | 934566 | 11 | 11 |
| mid/factor | 0.541096 | 0.448621 | 1.13× | 1.21× | 0.91× | 1.23× | 1180490 | 1180227 | 16 | 16 |
| mid/solve | 0.723356 | 0.624237 | 1.09× | 1.16× | 0.94× | 1.16× | 1190279 | 1190015 | 20 | 20 |
| tail/factor | 2.427090 | 2.033529 | 1.06× | 1.19× | 0.94× | 1.16× | 4736481 | 4735717 | 29 | 26 |
| tail/solve | 3.289596 | 2.855904 | 1.07× | 1.15× | 0.94× | 1.19× | 4843330 | 4842565 | 34 | 31 |
| multi/factor | 4.360698 | 3.517867 | 1.04× | 1.24× | 0.94× | 1.06× | 8390711 | 8389598 | 36 | 32 |
| multi/solve | 6.660737 | 5.607844 | 1.04× | 1.19× | 0.96× | 1.19× | 8652927 | 8651976 | 42 | 38 |
| small/factor | 0.003061 | 0.003052 | 0.96× | 1.00× | 0.89× | 1.06× | 8416 | 8416 | 3 | 3 |
| small/solve | 0.004277 | 0.004231 | 0.98× | 1.01× | 0.76× | 1.11× | 8992 | 8992 | 7 | 7 |
| odd/factor | 0.052305 | 0.044662 | 1.21× | 1.17× | 0.90× | 1.15× | 139616 | 139588 | 5 | 5 |
| odd/solve | 0.087075 | 0.079774 | 1.10× | 1.09× | 0.95× | 1.08× | 145312 | 145284 | 9 | 9 |
| dense/factor | 1.011935 | 0.833687 | 1.11× | 1.21× | 0.95× | 1.26× | 2098180 | 2097781 | 20 | 19 |
| dense/solve | 1.340108 | 1.160315 | 1.09× | 1.15× | 0.93× | 1.21× | 2131273 | 2130869 | 24 | 23 |
| large/factor | 4.332016 | 3.522764 | 1.04× | 1.23× | 0.93× | 1.41× | 8390403 | 8389438 | 36 | 32 |
| large/solve | 5.736010 | 4.988890 | 1.03× | 1.15× | 0.95× | 1.01× | 8398915 | 8397954 | 40 | 36 |
| many/factor | 0.250571 | 0.195916 | 1.16× | 1.28× | 1.00× | 1.13× | 524723 | 524765 | 7 | 10 |
| many/solve | 0.562881 | 0.497022 | 1.02× | 1.13× | 1.00× | 1.05× | 787235 | 787277 | 13 | 16 |
| band/factor | 0.267530 | 0.269434 | 0.96× | 0.99× | 0.98× | 1.33× | 8388961 | 8388971 | 6 | 6 |
| band/solve | 0.196299 | 0.195336 | 0.98× | 1.00× | 0.97× | 1.03× | 311945 | 311945 | 10 | 10 |
| diagonal/factor | 0.197464 | 0.197706 | 0.98× | 1.00× | 0.97× | 1.08× | 8388968 | 8388976 | 6 | 6 |
| diagonal/solve | 0.068711 | 0.068522 | 0.99× | 1.00× | 1.01× | 0.99× | 17032 | 17032 | 10 | 10 |

## Longer dense checks at 12 workers

| Fixture | Old ms | New ms | Ratio |
|---|---:|---:|---:|
| mid/factor | 0.5426 | 0.4369 | 1.24× |
| mid/solve | 0.7204 | 0.6191 | 1.16× |
| tail/factor | 2.4138 | 2.0248 | 1.19× |
| tail/solve | 3.2391 | 2.8647 | 1.13× |
| multi/factor | 4.3095 | 3.6017 | 1.20× |
| multi/solve | 6.5499 | 5.7988 | 1.13× |
| dense/factor | 0.9634 | 0.8062 | 1.19× |
| dense/solve | 1.2936 | 1.1348 | 1.14× |
| large/factor | 4.3265 | 3.5909 | 1.20× |
| large/solve | 5.7169 | 5.0251 | 1.14× |

## External comparison at a worker limit of 1

| Fixture | GoAI ms | NumPy ms | SciPy ms | SciPy banded ms | Max relative error |
|---|---:|---:|---:|---:|---:|
| tiny/factor | 0.00092 | 0.00521 | 0.00717 |  | 1.43e-16 |
| tiny/solve | 0.00157 | 0.00529 | 0.02396 |  | 4.21e-16 |
| tiny/reuse | 0.00068 |  | 0.00771 |  | 2.45e-16 |
| tri/factor | 0.25517 | 9.71000 | 3.16250 | 0.02783 | 8.45e-17 |
| tri/solve | 0.14826 | 6.93292 | 7.56404 | 0.02167 | 1.57e-16 |
| tri/reuse | 0.01555 |  | 2.26775 | 0.02225 | 1.58e-16 |
| tri/packed | 0.03199 |  |  | 0.01746 | 1.49e-16 |
| narrow/factor | 0.10880 | 0.72021 | 0.42671 | 0.01825 | 1.04e-16 |
| narrow/solve | 0.06539 | 1.74646 | 1.71842 | 0.06125 | 2.44e-16 |
| narrow/reuse | 0.01566 |  | 0.32596 | 0.02979 | 2.44e-16 |
| narrow/packed | 0.03647 |  |  | 0.05450 | 2.32e-16 |
| broad/factor | 0.42595 | 9.62558 | 3.18246 | 0.23521 | 1.48e-16 |
| broad/solve | 0.48268 | 7.24838 | 7.25429 | 0.76008 | 5.98e-16 |
| broad/reuse | 0.16148 |  | 2.00217 | 0.48379 | 5.98e-16 |
| broad/packed | 0.40751 |  |  | 0.76775 | 5.98e-16 |
| mid/factor | 0.60031 | 0.40533 | 0.18575 |  | 1.18e-16 |
| mid/solve | 0.78884 | 0.60646 | 0.78012 |  | 1.16e-15 |
| mid/reuse | 0.17775 |  | 0.24250 |  | 1.16e-15 |
| tail/factor | 5.12613 | 1.95717 | 1.21392 |  | 1.29e-16 |
| tail/solve | 6.41057 | 4.16492 | 3.49675 |  | 1.63e-15 |
| tail/reuse | 0.78434 |  | 0.70108 |  | 1.63e-15 |
| multi/factor | 13.26661 | 10.18929 | 3.09992 |  | 1.98e-16 |
| multi/solve | 16.32062 | 6.55858 | 7.31358 |  | 2.10e-15 |
| multi/reuse | 3.69454 |  | 1.86042 |  | 1.86e-15 |
| small/factor | 0.00321 | 0.00617 | 0.00779 |  | 1.51e-16 |
| small/solve | 0.00532 | 0.01087 | 0.02704 |  | 4.05e-16 |
| small/reuse | 0.00121 |  | 0.00796 |  | 2.66e-16 |
| odd/factor | 0.04464 | 0.04013 | 0.03142 |  | 1.63e-16 |
| odd/solve | 0.08210 | 0.07879 | 0.12271 |  | 7.74e-16 |
| odd/reuse | 0.03499 |  | 0.03246 |  | 6.59e-16 |
| dense/factor | 1.56611 | 1.55479 | 0.47471 |  | 1.46e-16 |
| dense/solve | 2.84268 | 1.24108 | 1.38696 |  | 1.49e-15 |
| dense/reuse | 0.31848 |  | 0.45658 |  | 1.30e-15 |
| large/factor | 14.22291 | 9.51179 | 2.52975 |  | 1.98e-16 |
| large/solve | 13.51602 | 5.93813 | 7.56225 |  | 2.14e-15 |
| large/reuse | 1.25219 |  | 1.85542 |  | 1.49e-15 |
| many/factor | 0.51797 | 0.30008 | 0.08837 |  | 1.58e-16 |
| many/solve | 1.40029 | 0.39367 | 0.53625 |  | 1.03e-15 |
| many/reuse | 1.07312 |  | 0.21108 |  | 9.46e-16 |
| band/factor | 0.36888 | 9.94958 | 3.07754 | 0.03950 | 8.11e-17 |
| band/solve | 0.26238 | 6.67704 | 7.49362 | 0.22033 | 3.24e-16 |
| band/reuse | 0.05419 |  | 1.97792 | 0.15529 | 3.24e-16 |
| band/packed | 0.13743 |  |  | 0.21583 | 3.24e-16 |
| diagonal/factor | 0.27430 | 9.72375 | 3.01458 | 0.00637 | 1.06e-16 |
| diagonal/solve | 0.13443 | 6.24325 | 6.96867 | 0.01146 | 1.32e-16 |
| diagonal/reuse | 0.00300 |  | 2.31267 | 0.00800 | 1.32e-16 |
| diagonal/packed | 0.00660 |  |  | 0.01142 | 1.13e-16 |

## External comparison at a worker limit of 12

| Fixture | GoAI ms | NumPy ms | SciPy ms | SciPy banded ms | Max relative error |
|---|---:|---:|---:|---:|---:|
| tiny/factor | 0.00101 | 0.00567 | 0.00642 |  | 1.43e-16 |
| tiny/solve | 0.00167 | 0.00508 | 0.02187 |  | 4.21e-16 |
| tiny/reuse | 0.00066 |  | 0.00746 |  | 2.45e-16 |
| tri/factor | 0.22572 | 7.98046 | 2.18962 | 0.02596 | 8.45e-17 |
| tri/solve | 0.09556 | 5.41192 | 6.14271 | 0.02417 | 1.57e-16 |
| tri/reuse | 0.01523 |  | 1.40733 | 0.01792 | 1.58e-16 |
| tri/packed | 0.03260 |  |  | 0.01583 | 1.49e-16 |
| narrow/factor | 0.13756 | 0.56475 | 0.36171 | 0.01783 | 1.04e-16 |
| narrow/solve | 0.07374 | 1.52567 | 1.55462 | 0.05187 | 2.44e-16 |
| narrow/reuse | 0.01679 |  | 0.28704 | 0.02800 | 2.44e-16 |
| narrow/packed | 0.04244 |  |  | 0.05208 | 2.32e-16 |
| broad/factor | 0.40302 | 7.93546 | 2.15967 | 0.21829 | 1.48e-16 |
| broad/solve | 0.43811 | 5.36575 | 6.15125 | 0.70429 | 5.98e-16 |
| broad/reuse | 0.18037 |  | 1.42333 | 0.46629 | 5.98e-16 |
| broad/packed | 0.44781 |  |  | 0.70396 | 5.98e-16 |
| mid/factor | 0.49490 | 0.35925 | 0.15733 |  | 1.18e-16 |
| mid/solve | 0.71903 | 0.53017 | 0.69400 |  | 1.16e-15 |
| mid/reuse | 0.19178 |  | 0.21921 |  | 1.16e-15 |
| tail/factor | 4.08497 | 1.32513 | 0.96113 |  | 1.29e-16 |
| tail/solve | 4.59387 | 4.29154 | 3.07796 |  | 1.63e-15 |
| tail/reuse | 0.83672 |  | 0.46679 |  | 1.63e-15 |
| multi/factor | 5.16968 | 7.93200 | 2.22158 |  | 1.98e-16 |
| multi/solve | 6.35778 | 5.24471 | 6.37204 |  | 2.10e-15 |
| multi/reuse | 2.05836 |  | 1.52829 |  | 1.86e-15 |
| small/factor | 0.00331 | 0.00604 | 0.00662 |  | 1.51e-16 |
| small/solve | 0.00515 | 0.00958 | 0.02392 |  | 4.05e-16 |
| small/reuse | 0.00125 |  | 0.00775 |  | 2.66e-16 |
| odd/factor | 0.04515 | 0.03971 | 0.02763 |  | 1.63e-16 |
| odd/solve | 0.08006 | 0.07600 | 0.11367 |  | 7.74e-16 |
| odd/reuse | 0.03639 |  | 0.03238 |  | 6.59e-16 |
| dense/factor | 0.83016 | 1.34550 | 0.33850 |  | 1.46e-16 |
| dense/solve | 1.16677 | 1.03442 | 1.19575 |  | 1.49e-15 |
| dense/reuse | 0.33208 |  | 0.33517 |  | 1.30e-15 |
| large/factor | 3.55948 | 7.91188 | 2.20371 |  | 1.98e-16 |
| large/solve | 5.09610 | 5.02146 | 6.10529 |  | 2.14e-15 |
| large/reuse | 1.33077 |  | 1.40733 |  | 1.49e-15 |
| many/factor | 0.19926 | 0.27667 | 0.07075 |  | 1.58e-16 |
| many/solve | 0.56634 | 0.34708 | 0.49662 |  | 1.03e-15 |
| many/reuse | 0.40641 |  | 0.19292 |  | 9.46e-16 |
| band/factor | 0.26994 | 7.93833 | 2.16996 | 0.03792 | 8.11e-17 |
| band/solve | 0.19678 | 4.98333 | 6.05983 | 0.20775 | 3.24e-16 |
| band/reuse | 0.05783 |  | 1.33075 | 0.14796 | 3.24e-16 |
| band/packed | 0.14827 |  |  | 0.20496 | 3.24e-16 |
| diagonal/factor | 0.19726 | 7.90221 | 2.17608 | 0.00588 | 1.06e-16 |
| diagonal/solve | 0.06853 | 5.08617 | 5.96650 | 0.01137 | 1.32e-16 |
| diagonal/reuse | 0.00328 |  | 1.40338 | 0.00746 | 1.32e-16 |
| diagonal/packed | 0.00750 |  |  | 0.01137 | 1.13e-16 |

## Single-worker portable repeats

Five interleaved 260 ms samples per build in reverse phase order.

| Fixture | Old ms | New ms | Ratio |
|---|---:|---:|---:|
| broad/factor | 1.16816 | 1.19421 | 0.98× |
| broad/solve | 1.41989 | 1.52447 | 0.93× |
| mid/factor | 2.62044 | 2.44025 | 1.07× |
| mid/solve | 2.72355 | 2.61773 | 1.04× |
| tail/factor | 19.00970 | 18.83322 | 1.01× |
| tail/solve | 23.15765 | 22.33855 | 1.04× |
| small/factor | 0.00417 | 0.00381 | 1.09× |
| small/solve | 0.00579 | 0.00540 | 1.07× |
| dense/factor | 5.68668 | 5.68226 | 1.00× |
| dense/solve | 6.40251 | 6.81275 | 0.94× |
| large/factor | 44.13458 | 43.20876 | 1.02× |
| large/solve | 46.83846 | 44.00926 | 1.06× |

## Reproduction

Run at the repository root with SciPy, NumPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" a509921f0
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./linalg -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./linalg -o $tmp/after$tag.test
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_SPD_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^(TestExportSPD|TestCholReuse)$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkSPDWorkload$' -test.benchmem -test.benchtime=140ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_spd.py $tmp/after.test --workers "$w" --rounds 5 >$tmp/comparison-$w.csv
done
for phase in after before before after after before before after after before;do
 echo "$phase"
 GOMAXPROCS=12 $tmp/$phase.test -test.run '^$' -test.bench '^BenchmarkSPDWorkload$/(mid|tail|large|dense|multi)' -test.benchmem -test.benchtime=280ms
done >$tmp/recheck.txt
for phase in after before before after after before before after after before;do
 echo "$phase"
 GOMAXPROCS=1 $tmp/${phase}purego.test -test.run '^$' -test.bench '^BenchmarkSPDWorkload$/(small|broad|mid|tail|large|dense)/(factor|solve)$' -test.benchmem -test.benchtime=260ms
done >$tmp/recheckpure.txt
git worktree remove "$tmp/base"
```
