# Householder QR updates and reusable least squares on Apple M2 Pro

Go 1.27.5 darwin/arm64, SciPy 1.18.0, NumPy 2.5.1. Baseline
548001eb7. The [input fixtures](../../../../../linalg/qr_workload_test.go)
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

## Method

The paired QR and solve timings use five interleaved samples per
build at a 160 ms target. The time and allocation columns are native
12-worker medians. Ratios divide old by new median at matching worker
limits and build tags. Pure denotes purego. The separate repeated
solve benchmark uses five 160 ms samples. The rectangular SVD
controls use three interleaved 120 ms samples per build because the
SVD reduction shares the QR kernel.

The [comparison driver](../../../../../testdata/bench_qr.py) reports
medians of seven 180 ms Go samples and seven Python calls after
warm-up. GOMAXPROCS controls Go workers. VECLIB_MAXIMUM_THREADS
and threadpoolctl set native thread limits.

QR produces both reduced Q and triangular R. Fresh solves include
factorization. NumPy uses lstsq, SciPy uses pivoted gelsy, and
LAPACK uses unpivoted dgels. The driver checks reconstruction,
orthogonality, triangular structure and solution differences at
2e-11 relative tolerance.

## Reusing a factor

[FactorQR and QRFactor.Solve](../../../../../linalg/qr_reuse_test.go)
keep the Householder vectors and R without retaining the original
design matrix. Solve calls on one factor can run concurrently and
use independent scratch. Like Lstsq, FactorQR rejects a zero R pivot.
It does not estimate numerical rank.

The reuse timings exclude factor construction for every library.
GoAI applies the stored reflectors. NumPy multiplies by a cached
reduced Q transpose and calls its general solve on R. SciPy uses
the same explicit projection and solve_triangular. The LAPACK
control uses dormqr with cached reflectors followed by SciPy
solve_triangular. Both SciPy triangular solves disable finite
checks. The tests compare the Go reuse results with fresh solutions
after clearing the input matrix. The driver checks the same solutions
against each of the three reference paths.

## Results and limitations

At 12 workers GoAI led all available references on 11 of 12 fresh
comparisons. The 8192×8 solve took 393 µs versus 429 µs for dgels.
SciPy led on QR for this shape at 444 µs versus 455 µs. At one
worker the references led on square and skinny QR. The other ten
fresh operations favored GoAI.

At 12 workers a cached GoAI factor solved the square case in 50 µs
versus 427 µs for a fresh solve. GoAI led the implicit LAPACK reuse
control on four of six shapes. An explicit cached reduced Q was
faster on five shapes. Those comparisons exclude the cost of
forming Q. The fastest choice depends on the number of solves,
matrix shape and right-hand side count.

For 8192×8 QR the result doubles as panel scratch, reducing allocation
traffic from 1.57 to 1.05 MB. Parallel updates can require additional
workspace. For the 2048×48 solve the 12-worker median allocation rose
from 1.06 to 1.33 MB. The 512×96 spectral norm control used about
197 kB more scratch.

All six QR, R and solution exports and all 15 SVD workload exports
matched their baselines byte for byte with both builds and worker
limits. The maximum measured relative error against the references
was below 1.69e-14 for fresh operations and 8.35e-15 for reuse.

## Paired Go benchmarks

| Fixture | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op | Old allocs | New allocs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small/qr | 0.004733 | 0.004054 | 1.15× | 1.17× | 1.06× | 1.07× | 14864 | 10800 | 11 | 10 |
| small/solve | 0.006021 | 0.005417 | 1.10× | 1.11× | 1.06× | 1.06× | 10944 | 10944 | 9 | 9 |
| square/qr | 0.696625 | 0.561491 | 1.01× | 1.24× | 0.99× | 1.40× | 1049390 | 1049936 | 24 | 28 |
| square/solve | 0.602839 | 0.425392 | 1.11× | 1.42× | 1.04× | 1.62× | 485376 | 559586 | 9 | 16 |
| tall/qr | 1.569820 | 1.368493 | 1.05× | 1.15× | 1.00× | 1.09× | 2372405 | 2372821 | 15 | 19 |
| tall/solve | 1.295132 | 1.067157 | 1.09× | 1.21× | 1.01× | 1.11× | 1064448 | 1326937 | 9 | 14 |
| many/qr | 0.230812 | 0.213957 | 1.06× | 1.08× | 1.00× | 1.01× | 421251 | 421282 | 16 | 16 |
| many/solve | 0.317925 | 0.283727 | 1.21× | 1.12× | 1.05× | 1.02× | 355509 | 355508 | 14 | 14 |
| odd/qr | 0.543558 | 0.455433 | 1.05× | 1.19× | 1.00× | 1.13× | 954124 | 962795 | 17 | 19 |
| odd/solve | 0.533499 | 0.453377 | 1.10× | 1.18× | 1.01× | 1.12× | 489008 | 612344 | 12 | 16 |
| skinny/qr | 0.586362 | 0.499927 | 1.25× | 1.17× | 1.09× | 1.10× | 1574418 | 1050160 | 11 | 10 |
| skinny/solve | 0.483428 | 0.392483 | 1.22× | 1.23× | 1.06× | 1.07× | 1049984 | 1049984 | 9 | 9 |

## Reused Go factors

| Fixture | Native 1 ms | Native 12 ms | Pure 1 ms | Pure 12 ms | Native 12 B/op | Native 12 allocs |
|---|---:|---:|---:|---:|---:|---:|
| small/reuse | 0.002843 | 0.002813 | 0.002881 | 0.002874 | 1664 | 6 |
| square/reuse | 0.049555 | 0.049499 | 0.049699 | 0.049462 | 3584 | 6 |
| tall/reuse | 0.230552 | 0.229671 | 0.324701 | 0.325737 | 134656 | 6 |
| many/reuse | 0.353774 | 0.141658 | 0.715801 | 0.235890 | 197174 | 11 |
| odd/reuse | 0.203170 | 0.133069 | 0.582095 | 0.415592 | 166448 | 9 |
| skinny/reuse | 0.103014 | 0.103535 | 0.103008 | 0.103686 | 66112 | 6 |

## Rectangular SVD controls at 12 workers

| Fixture | Old ms | New ms | Ratio | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|
| panel/norm2 | 0.16357 | 0.15155 | 1.08× | 402060 | 402058 |
| panel/pinv | 0.27890 | 0.27227 | 1.02× | 627402 | 627404 |
| panel/svd | 0.27114 | 0.26312 | 1.03× | 633016 | 633015 |
| rect/norm2 | 1.04136 | 0.90097 | 1.16× | 509632 | 706698 |
| rect/pinv | 1.91327 | 1.78427 | 1.07× | 1384089 | 1384525 |
| rect/svd | 1.81551 | 1.69956 | 1.07× | 1457976 | 1458479 |
| reverse/norm2 | 1.04616 | 0.90439 | 1.16× | 509744 | 706811 |
| reverse/pinv | 1.90194 | 1.80254 | 1.06× | 1384121 | 1384592 |
| reverse/svd | 1.81039 | 1.71118 | 1.06× | 1458088 | 1458533 |
| tall/norm2 | 0.58437 | 0.55249 | 1.06× | 1321514 | 1321513 |
| tall/pinv | 1.11384 | 1.05693 | 1.05× | 2212698 | 2212680 |
| tall/svd | 1.06428 | 1.04561 | 1.02× | 2231365 | 2231352 |
| wide/norm2 | 0.58359 | 0.54867 | 1.06× | 1321627 | 1321623 |
| wide/pinv | 1.09613 | 1.06631 | 1.03× | 2212791 | 2212789 |
| wide/svd | 1.09100 | 1.04563 | 1.04× | 2231475 | 2231445 |

## Fresh comparison at a worker limit of 1

| Fixture | GoAI ms | NumPy ms | SciPy ms | LAPACK ms | Max relative error |
|---|---:|---:|---:|---:|---:|
| small/qr | 0.004058 | 0.018000 | 0.009083 |  | 5.76e-16 |
| small/solve | 0.005508 | 0.033375 | 0.026666 | 0.006417 | 1.60e-15 |
| square/qr | 0.959672 | 0.682750 | 0.610792 |  | 1.91e-15 |
| square/solve | 0.545685 | 2.914833 | 0.925958 | 0.874917 | 1.69e-14 |
| tall/qr | 1.815463 | 1.995250 | 2.221333 |  | 3.84e-15 |
| tall/solve | 1.173553 | 1.612917 | 1.925875 | 1.378958 | 5.14e-15 |
| many/qr | 0.244291 | 0.358708 | 0.325208 |  | 1.55e-15 |
| many/solve | 0.484626 | 1.127375 | 1.040459 | 0.915667 | 2.68e-15 |
| odd/qr | 0.652871 | 0.799583 | 0.753542 |  | 2.10e-15 |
| odd/solve | 0.547846 | 1.185667 | 0.875083 | 0.815584 | 2.93e-15 |
| skinny/qr | 0.436765 | 0.625042 | 0.426375 |  | 1.14e-14 |
| skinny/solve | 0.378739 | 0.458375 | 0.478500 | 0.426083 | 6.78e-15 |

## Fresh comparison at a worker limit of 12

| Fixture | GoAI ms | NumPy ms | SciPy ms | LAPACK ms | Max relative error |
|---|---:|---:|---:|---:|---:|
| small/qr | 0.004007 | 0.017208 | 0.008875 |  | 5.76e-16 |
| small/solve | 0.005420 | 0.032833 | 0.022625 | 0.006375 | 1.60e-15 |
| square/qr | 0.571894 | 0.677167 | 0.610334 |  | 1.91e-15 |
| square/solve | 0.427362 | 2.915917 | 0.926416 | 0.886333 | 1.69e-14 |
| tall/qr | 1.353216 | 2.466000 | 2.629208 |  | 3.84e-15 |
| tall/solve | 1.070562 | 1.735667 | 2.020959 | 1.692250 | 5.14e-15 |
| many/qr | 0.214864 | 0.382292 | 0.347583 |  | 1.55e-15 |
| many/solve | 0.283890 | 1.262375 | 1.061208 | 0.980792 | 2.68e-15 |
| odd/qr | 0.458548 | 0.856500 | 0.792167 |  | 2.10e-15 |
| odd/solve | 0.455897 | 1.212000 | 0.885167 | 0.832541 | 2.93e-15 |
| skinny/qr | 0.455432 | 0.653917 | 0.444000 |  | 1.14e-14 |
| skinny/solve | 0.393165 | 0.466500 | 0.493500 | 0.429084 | 6.78e-15 |

## Cached comparison at a worker limit of 1

| Fixture | GoAI ms | NumPy ms | SciPy ms | LAPACK ms | Max relative error |
|---|---:|---:|---:|---:|---:|
| small/reuse | 0.002901 | 0.006917 | 0.007875 | 0.008875 | 8.82e-16 |
| square/reuse | 0.049534 | 0.113750 | 0.016500 | 0.090250 | 8.34e-15 |
| tall/reuse | 0.230627 | 0.024875 | 0.017125 | 0.209166 | 4.47e-15 |
| many/reuse | 0.354110 | 0.050750 | 0.031875 | 0.154708 | 1.99e-15 |
| odd/reuse | 0.203475 | 0.045041 | 0.023750 | 0.162500 | 2.49e-15 |
| skinny/reuse | 0.103712 | 0.016750 | 0.019875 | 0.101792 | 6.38e-15 |

## Cached comparison at a worker limit of 12

| Fixture | GoAI ms | NumPy ms | SciPy ms | LAPACK ms | Max relative error |
|---|---:|---:|---:|---:|---:|
| small/reuse | 0.002836 | 0.006292 | 0.007958 | 0.008875 | 8.82e-16 |
| square/reuse | 0.049536 | 0.114708 | 0.016500 | 0.089667 | 8.34e-15 |
| tall/reuse | 0.230412 | 0.025583 | 0.017125 | 0.211667 | 4.47e-15 |
| many/reuse | 0.141946 | 0.050834 | 0.031667 | 0.155542 | 1.99e-15 |
| odd/reuse | 0.133915 | 0.045667 | 0.023791 | 0.162209 | 2.49e-15 |
| skinny/reuse | 0.104085 | 0.016792 | 0.019792 | 0.102167 | 6.38e-15 |

## Reproduction

Run at the repository root with SciPy, NumPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 548001eb7
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./linalg -o "$tmp/before$tag.test")
done
mkdir -p $tmp/svd-before $tmp/svd-after
for tag in '' purego;do
 go test -tags "$tag" -c ./linalg -o $tmp/after$tag.test
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_QR_DIR=$tmp/$phase GOAI_INVERSE_DIR=$tmp/svd-$phase $tmp/$phase$tag.test -test.run '^TestExport(QRWorkload|InverseWorkload)$'
  done
  diff -qr $tmp/before $tmp/after
  diff -qr $tmp/svd-before $tmp/svd-after
  for phase in before after after before before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkQRWorkload$' -test.benchmem -test.benchtime=160ms
  done >$tmp/paired$tag-$w.txt
  GOMAXPROCS=$w $tmp/after$tag.test -test.run '^$' -test.bench '^BenchmarkQRReuse$' -test.benchmem -test.benchtime=160ms -test.count=5 >$tmp/reuse$tag-$w.txt
 done
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_qr.py $tmp/after.test --workers "$w" --rounds 7 >$tmp/comparison-$w.csv
 VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_qr.py $tmp/after.test --workers "$w" --rounds 7 --reuse >$tmp/cached-$w.csv
done
for phase in after before before after after before;do
 echo "$phase"
 GOMAXPROCS=12 $tmp/$phase.test -test.run '^$' -test.bench '^BenchmarkInverseWorkload$/(rect|reverse|tall|wide|panel)' -test.benchmem -test.benchtime=120ms
done >$tmp/control.txt
git worktree remove "$tmp/base"
```
