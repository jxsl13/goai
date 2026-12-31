# Repeated least squares with explicit Q on Apple M2 Pro

Go 1.27.5 darwin/arm64, SciPy 1.18.0, NumPy 2.5.1. Baseline
2b23f9ea8. The [input fixtures](../../../../../linalg/qr_workload_test.go)
use fixed seeds and float64 samples from a uniform distribution on
[-1, 1). Timing excludes input generation, export and verification.

| Fixture | Shape | Right-hand sides |
|---|---|---:|
| small | 32×16 | 3 |
| square | 192×192 | 1 |
| tall | 2048×48 | 8 |
| many | 256×64 | 128 |
| odd | 513×71 | 29 |
| skinny | 8192×8 | 1 |

## Choosing a representation

Use [FactorQRExplicit](../../../../../linalg/qr_explicit.go) when the
same full-column-rank matrix is used for many right-hand sides. The
returned QRFactor retains the reduced Q and upper triangular R, or
m×n + n×n float64 values. Each solve projects onto Q, then solves
with R. The original FactorQR keeps the compact Householder vectors
and R. It avoids building Q and preserves the rounding of Lstsq.
Both constructors reject a zero diagonal entry of R and neither
estimates numerical rank.

The [tests and examples](../../../../../linalg/qr_explicit_test.go)
exercise independent concurrent solves, noncontiguous inputs, multiple
precisions and a near-dependent system. Each solve returns a fresh
result. An explicit factor can be used after the source matrix changes.

## Measurements

The build and explicit solve columns use medians of five 150 ms
Go samples. The compact solve column uses the current build from
the paired controls, with three 120 ms samples. Ratios divide compact
by explicit solve time. The estimated break-even count is the first
positive integer number of solve calls for which explicit construction
plus those calls costs no more than compact construction plus the
same calls. It uses separate median timings, so actual results can
vary with load and right-hand side count.

The [external driver](../../../../../testdata/bench_qr.py) measures
seven 180 ms Go samples and seven Python calls after warm-up.
All reuse comparisons exclude factor construction. NumPy uses a
cached reduced Q transpose and general solve on R. SciPy uses a
cached reduced Q transpose and solve_triangular. The LAPACK control
uses dormqr on compact reflectors and SciPy solve_triangular. The
triangular calls disable finite checks. GOMAXPROCS controls Go
concurrency. VECLIB_MAXIMUM_THREADS and threadpoolctl limit native
library concurrency. The driver checks the exported explicit solution
against each reference at 2e-11 relative tolerance.

## Results and limitations

At a 12-worker limit, native explicit solves were 2.42× to 10.93×
faster than reusing the compact Go factor across six shapes.
For 8192×8 with one right-hand side, solve time fell from 107.63
to 9.85 µs and allocation traffic from 66112 to 288 bytes per call.
Construction rose from 318 to 475 µs, giving an estimated crossover
at two solves. The 192×192 case took about five solves to break even.

In both external runs, GoAI led all references on small, square and
skinny. SciPy's explicit Q led on tall, many and odd. With 12 workers
the skinny comparison measured 10.25 µs for GoAI, 18.71 µs for
NumPy, 22.25 µs for SciPy and 110.21 µs for the implicit LAPACK path.
All explicit results agreed with the references to relative error
below 8.68e-15. Explicit and compact results can differ in rounding.

Existing QR and least-squares exports matched the previous build
byte for byte at both worker limits in native and purego. Explicit
solutions matched across worker limits within each build. Shared
machine load affected the short 12-worker purego controls. In particular
the odd solve initially measured 0.59× and then 0.99× in a longer
repeat. The portable square construction timings were also noisy.
Treat the crossover estimates as workload-specific approximations.

## Native 1 worker limit

| Fixture | Compact build µs | Explicit build µs | Compact solve µs | Explicit solve µs | Ratio | Break-even calls | Compact solve B/op | Explicit solve B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small | 2.732 | 4.162 | 2.901 | 1.014 | 2.86× | 1 | 1664 | 704 |
| square | 495.911 | 989.664 | 50.839 | 13.049 | 3.90× | 14 | 3584 | 1760 |
| tall | 967.677 | 1904.973 | 232.277 | 35.981 | 6.46× | 5 | 134656 | 3392 |
| many | 133.427 | 245.077 | 354.671 | 118.029 | 3.00× | 1 | 98848 | 65840 |
| odd | 350.040 | 665.018 | 203.518 | 76.653 | 2.66× | 3 | 92704 | 18752 |
| skinny | 273.382 | 439.436 | 106.255 | 9.860 | 10.78× | 2 | 66112 | 288 |

## Native 12 worker limit

| Fixture | Compact build µs | Explicit build µs | Compact solve µs | Explicit solve µs | Ratio | Break-even calls | Compact solve B/op | Explicit solve B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small | 2.829 | 4.213 | 2.907 | 1.021 | 2.85× | 1 | 1664 | 704 |
| square | 359.334 | 546.338 | 51.287 | 13.166 | 3.90× | 5 | 3584 | 1760 |
| tall | 853.150 | 1394.371 | 234.692 | 30.051 | 7.81× | 3 | 134664 | 3408 |
| many | 133.624 | 217.387 | 144.844 | 59.863 | 2.42× | 1 | 197184 | 65856 |
| odd | 319.991 | 505.906 | 135.188 | 53.079 | 2.55× | 3 | 166449 | 18768 |
| skinny | 317.818 | 474.934 | 107.634 | 9.852 | 10.93× | 2 | 66112 | 288 |

## Pure Go 1 worker limit

| Fixture | Compact build µs | Explicit build µs | Compact solve µs | Explicit solve µs | Ratio | Break-even calls | Compact solve B/op | Explicit solve B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small | 4.043 | 6.631 | 2.961 | 0.984 | 3.01× | 2 | 1664 | 704 |
| square | 1003.315 | 1992.116 | 50.948 | 19.155 | 2.66× | 32 | 3584 | 1760 |
| tall | 1545.193 | 2993.248 | 332.607 | 98.225 | 3.39× | 7 | 134656 | 3392 |
| many | 258.874 | 486.168 | 771.229 | 320.632 | 2.41× | 1 | 98848 | 65840 |
| odd | 824.955 | 1587.883 | 598.636 | 177.957 | 3.36× | 2 | 92704 | 18752 |
| skinny | 373.864 | 578.475 | 106.426 | 19.780 | 5.38× | 3 | 66112 | 288 |

## Pure Go 12 worker limit

| Fixture | Compact build µs | Explicit build µs | Compact solve µs | Explicit solve µs | Ratio | Break-even calls | Compact solve B/op | Explicit solve B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small | 4.256 | 8.147 | 3.274 | 0.978 | 3.35× | 2 | 1664 | 704 |
| square | 1879.652 | 1739.462 | 55.987 | 19.005 | 2.95× | 1 | 3584 | 1760 |
| tall | 1473.762 | 2264.021 | 381.643 | 47.077 | 8.11× | 3 | 134656 | 3408 |
| many | 259.058 | 416.141 | 265.566 | 100.925 | 2.63× | 1 | 197174 | 65857 |
| odd | 709.155 | 1089.547 | 476.498 | 94.234 | 5.06× | 1 | 166449 | 18768 |
| skinny | 443.707 | 635.788 | 111.843 | 20.557 | 5.44× | 3 | 66112 | 288 |

## External comparison at a worker limit of 1

| Fixture | GoAI µs | NumPy µs | SciPy µs | LAPACK µs | Max relative error |
|---|---:|---:|---:|---:|---:|
| small | 1.028 | 6.709 | 8.625 | 9.500 | 7.42e-16 |
| square | 13.164 | 129.208 | 18.042 | 96.542 | 6.64e-15 |
| tall | 35.513 | 25.750 | 17.083 | 217.125 | 3.68e-15 |
| many | 122.330 | 51.709 | 32.792 | 161.625 | 1.85e-15 |
| odd | 79.585 | 53.875 | 28.208 | 175.875 | 2.27e-15 |
| skinny | 10.276 | 19.333 | 22.917 | 112.042 | 8.67e-15 |

## External comparison at a worker limit of 12

| Fixture | GoAI µs | NumPy µs | SciPy µs | LAPACK µs | Max relative error |
|---|---:|---:|---:|---:|---:|
| small | 1.055 | 7.417 | 8.750 | 9.708 | 7.42e-16 |
| square | 13.947 | 125.083 | 18.333 | 99.084 | 6.64e-15 |
| tall | 29.668 | 26.542 | 18.959 | 222.875 | 3.68e-15 |
| many | 60.867 | 58.083 | 33.166 | 168.333 | 1.85e-15 |
| odd | 53.689 | 52.709 | 26.000 | 182.791 | 2.27e-15 |
| skinny | 10.253 | 18.709 | 22.250 | 110.209 | 8.67e-15 |

## Existing Go API controls

Three interleaved samples per build. Times use native 12-worker medians.
Ratios divide old by new median at matching build tags and worker limits.

| Fixture | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 |
|---|---:|---:|---:|---:|---:|---:|
| small/reuse | 2.9240 | 2.9070 | 1.02× | 1.01× | 0.99× | 0.96× |
| square/reuse | 51.6290 | 51.2870 | 1.02× | 1.01× | 1.01× | 0.96× |
| tall/reuse | 234.8450 | 234.6920 | 1.01× | 1.00× | 1.03× | 0.94× |
| many/reuse | 149.2420 | 144.8440 | 1.01× | 1.03× | 1.00× | 0.99× |
| odd/reuse | 136.5100 | 135.1880 | 1.01× | 1.01× | 1.03× | 1.00× |
| skinny/reuse | 108.2580 | 107.6340 | 0.99× | 1.01× | 1.00× | 0.96× |
| small/qr | 4.1110 | 4.1620 | 1.00× | 0.99× | 0.99× | 1.06× |
| small/solve | 5.7630 | 5.5940 | 1.00× | 1.03× | 1.01× | 1.09× |
| square/qr | 550.7040 | 557.7800 | 1.00× | 0.99× | 1.01× | 1.02× |
| square/solve | 431.9150 | 428.8450 | 1.00× | 1.01× | 1.01× | 1.11× |
| tall/qr | 1390.7220 | 1407.7470 | 0.99× | 0.99× | 1.02× | 1.14× |
| tall/solve | 1089.7560 | 1088.4530 | 1.00× | 1.00× | 1.00× | 1.05× |
| many/qr | 219.0760 | 217.7120 | 1.00× | 1.01× | 1.01× | 0.99× |
| many/solve | 286.2880 | 290.3500 | 1.01× | 0.99× | 1.00× | 0.96× |
| odd/qr | 469.9590 | 476.4370 | 1.01× | 0.99× | 0.98× | 0.81× |
| odd/solve | 457.1580 | 459.3580 | 1.01× | 1.00× | 0.99× | 0.59× |
| skinny/qr | 466.1520 | 464.4960 | 1.00× | 1.00× | 1.00× | 0.72× |
| skinny/solve | 406.5110 | 417.8450 | 1.00× | 0.97× | 0.99× | 1.04× |

## Longer purego checks at 12 workers

Five interleaved 300 ms samples per build in reverse phase order.

| Fixture | Old µs | New µs | Ratio |
|---|---:|---:|---:|
| tall/reuse | 337.670 | 342.610 | 0.99× |
| odd/reuse | 425.412 | 431.252 | 0.99× |
| skinny/reuse | 110.572 | 111.926 | 0.99× |
| tall/qr | 2094.573 | 2101.325 | 1.00× |
| tall/solve | 1675.086 | 1669.035 | 1.00× |
| odd/qr | 1066.140 | 1067.552 | 1.00× |
| odd/solve | 1127.345 | 1138.741 | 0.99× |
| skinny/qr | 619.361 | 622.940 | 0.99× |
| skinny/solve | 512.934 | 509.201 | 1.01× |

## Reproduction

Run at the repository root with SciPy, NumPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 2b23f9ea8
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./linalg -o "$tmp/before$tag.test")
done
mkdir -p $tmp/before $tmp/after $tmp/explicit1 $tmp/explicit12
for tag in '' purego;do
 go test -tags "$tag" -c ./linalg -o $tmp/after$tag.test
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_QR_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^(TestExportQRWorkload|TestQRReuse)$'
  done
  diff -qr $tmp/before $tmp/after
  GOMAXPROCS=$w GOAI_QR_DIR=$tmp/explicit$w $tmp/after$tag.test -test.run '^TestQRExplicit$'
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkQR(Reuse|Workload)$' -test.benchmem -test.benchtime=120ms
  done >$tmp/paired$tag-$w.txt
  GOMAXPROCS=$w $tmp/after$tag.test -test.run '^$' -test.bench '^BenchmarkQR(Explicit|Prepare)$' -test.benchmem -test.benchtime=150ms -test.count=5 >$tmp/explicit$tag-$w.txt
 done
 diff -qr $tmp/explicit1 $tmp/explicit12
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_qr.py $tmp/after.test --workers "$w" --rounds 7 --explicit >$tmp/comparison-$w.csv
done
for phase in after before before after after before before after after before;do
 echo "$phase"
 GOMAXPROCS=12 $tmp/${phase}purego.test -test.run '^$' -test.bench '^BenchmarkQR(Reuse|Workload)$/(odd|skinny|tall)$' -test.benchmem -test.benchtime=300ms
done >$tmp/recheck.txt
git worktree remove "$tmp/base"
```
