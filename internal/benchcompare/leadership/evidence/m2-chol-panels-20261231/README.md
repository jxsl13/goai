# Dense Cholesky panels on Apple M2 Pro

Go 1.27.5 darwin/arm64, NumPy 2.5.1 and SciPy 1.18.0. All inputs are
fixed-seed, diagonally dominant symmetric float64 matrices with independent
right-hand sides. Both Go calls start with dense inputs, validate symmetry
and produce fresh results. Each solve includes factorization.

| Case | Dimension | Right-hand sides | Lower bandwidth |
|---|---:|---:|---:|
| small | 32 | 1 | 31 |
| odd | 129 | 5 | 128 |
| many | 256 | 128 | 255 |
| mid | 384 | 3 | 383 |
| dense | 512 | 8 | 511 |
| tail | 769 | 16 | 768 |
| large | 1024 | 1 | 1023 |
| multi | 1024 | 32 | 1023 |
| band | 1024 | 8 | 13 |
| diagonal | 1024 | 1 | 0 |

For full lower bandwidth at dimensions of at least 96, native ARM64
processes 64 columns per panel. Four rows share two pivots at a time.
Each dot product uses the same four accumulation lanes and final scalar
terms as before. After solving the first column of a pair, the new value
supplies the last term of the next dot product. The final partial group
uses the existing row updates. Pure-Go and race builds keep the original
factorization path. Triangular substitution now shares each weight
across up to 16 right-hand sides on ARM64. All builds group the last
two or three columns together.

The paired tables use three interleaved samples per build. Milliseconds
and bytes per call are native 12-worker medians. Ratios divide the median
from 36a26a799 by the new median at the corresponding worker limit and
build tag. Small variations on the shared machine also affect controls.

External comparisons report separate three-sample medians. Go uses
140 ms benchmarks, Python times single calls after warm-up. GOMAXPROCS,
VECLIB_MAXIMUM_THREADS and threadpoolctl limit the worker counts.
NumPy uses cholesky and its general solve. SciPy uses cholesky and
the positive-definite solver. Prepacked SciPy calls use a known band
and compact storage prepared outside timing.

## Findings

At 12 workers the paired median for the 1024×1024 large factor fell
from 9.240 to 4.792 ms. The 384×384 solve with three right-hand sides
fell from 1.569 to 0.782 ms. GoAI led both dense-input references in
seven of twenty comparisons at each worker count. SciPy still led on
large dense factorizations and on both prepacked structured cases.

The comparison driver checks triangular structure, positive diagonal,
reconstruction, solve residuals and numerical agreement with NumPy and
SciPy. The largest relative error across both worker limits was below
2.15e-15. All ten SPD and seven LU exports matched the previous GoAI
build byte for byte at both worker counts within each build mode.
The LU check covers shared substitution code.

The longer native samples show a 2.09× improvement for large factorization
but a 12% increase in small factor time and about a 10% increase in band
solve time. Neither input uses the dense panel kernel. The pure-Go build
also shows variation on the unmodified factorization path. These controls
do not establish a consistent improvement.

## Cholesky factor

| Case | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| band | 0.488 | 0.493 | 0.90× | 0.99× | 1.00× | 0.94× | 8391223 | 8391219 |
| dense | 1.834 | 1.022 | 1.98× | 1.79× | 1.00× | 0.94× | 2098838 | 2098201 |
| diagonal | 0.397 | 0.420 | 1.08× | 0.95× | 1.00× | 0.64× | 8389239 | 8389236 |
| large | 9.240 | 4.792 | 1.88× | 1.93× | 1.00× | 0.92× | 8391996 | 8390422 |
| many | 0.468 | 0.281 | 1.90× | 1.67× | 1.00× | 1.02× | 525054 | 524736 |
| mid | 1.034 | 0.575 | 2.08× | 1.80× | 1.02× | 0.98× | 1181059 | 1180533 |
| multi | 10.503 | 5.158 | 1.95× | 2.04× | 0.98× | 0.92× | 8391713 | 8390621 |
| odd | 0.086 | 0.059 | 1.54× | 1.45× | 1.00× | 0.95× | 139752 | 139624 |
| small | 0.004 | 0.004 | 0.97× | 0.98× | 0.99× | 0.96× | 8424 | 8424 |
| tail | 4.714 | 2.649 | 2.17× | 1.78× | 1.02× | 0.93× | 4737885 | 4736679 |

## Positive-definite solve

| Case | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| band | 0.424 | 0.379 | 0.95× | 1.12× | 1.00× | 0.77× | 314201 | 314202 |
| dense | 2.163 | 1.374 | 1.80× | 1.57× | 1.01× | 0.99× | 2131928 | 2131283 |
| diagonal | 0.267 | 0.236 | 1.00× | 1.14× | 1.04× | 0.72× | 41880 | 41880 |
| large | 10.512 | 6.645 | 1.77× | 1.58× | 1.01× | 1.03× | 8400216 | 8398927 |
| many | 0.888 | 0.663 | 1.28× | 1.34× | 1.00× | 0.97× | 787565 | 787246 |
| mid | 1.569 | 0.782 | 2.22× | 2.01× | 1.12× | 1.11× | 1190775 | 1190298 |
| multi | 14.123 | 7.467 | 1.83× | 1.89× | 0.96× | 0.94× | 8654233 | 8652926 |
| odd | 0.124 | 0.099 | 1.35× | 1.25× | 0.99× | 0.92× | 145448 | 145320 |
| small | 0.005 | 0.006 | 0.95× | 0.93× | 1.00× | 0.95× | 9000 | 9000 |
| tail | 6.344 | 3.566 | 2.08× | 1.78× | 0.98× | 1.00× | 4844296 | 4843328 |

## External comparisons with 1 worker

| Case | Operation | GoAI ms | NumPy ms | SciPy ms | Prepacked SciPy ms | Max relative error |
|---|---|---:|---:|---:|---:|---:|
| mid | factor | 0.7797 | 0.4064 | 0.1983 |  | 1.18e-16 |
| mid | solve | 0.9709 | 0.5654 | 0.7702 |  | 1.16e-15 |
| tail | factor | 5.9939 | 1.5891 | 1.0970 |  | 1.29e-16 |
| tail | solve | 7.0445 | 4.0229 | 3.4485 |  | 1.63e-15 |
| multi | factor | 13.5427 | 9.1209 | 2.8719 |  | 1.98e-16 |
| multi | solve | 17.8752 | 6.5519 | 6.8471 |  | 2.1e-15 |
| small | factor | 0.0040 | 0.0075 | 0.0094 |  | 1.51e-16 |
| small | solve | 0.0054 | 0.0102 | 0.0252 |  | 4.05e-16 |
| odd | factor | 0.0559 | 0.0407 | 0.0307 |  | 1.63e-16 |
| odd | solve | 0.0937 | 0.0942 | 0.1160 |  | 7.74e-16 |
| dense | factor | 1.7633 | 1.4700 | 0.3619 |  | 1.46e-16 |
| dense | solve | 2.0834 | 1.1124 | 1.2691 |  | 1.49e-15 |
| large | factor | 13.2124 | 8.3791 | 2.3838 |  | 1.98e-16 |
| large | solve | 14.5993 | 5.8010 | 6.5814 |  | 2.14e-15 |
| many | factor | 0.2676 | 0.3096 | 0.0815 |  | 1.58e-16 |
| many | solve | 1.4233 | 0.4080 | 0.5557 |  | 1.03e-15 |
| band | factor | 1.0283 | 8.8619 | 2.9167 | 0.0457 | 8.11e-17 |
| band | solve | 0.9085 | 5.6721 | 6.6225 | 0.2001 | 3.24e-16 |
| diagonal | factor | 0.9292 | 9.6903 | 2.4257 | 0.0121 | 1.06e-16 |
| diagonal | solve | 0.7913 | 6.5791 | 7.1537 | 0.0177 | 1.32e-16 |

## External comparisons with 12 workers

| Case | Operation | GoAI ms | NumPy ms | SciPy ms | Prepacked SciPy ms | Max relative error |
|---|---|---:|---:|---:|---:|---:|
| mid | factor | 0.5594 | 0.4052 | 0.1944 |  | 1.18e-16 |
| mid | solve | 0.7466 | 0.5420 | 0.7262 |  | 1.16e-15 |
| tail | factor | 2.5593 | 1.7697 | 1.0126 |  | 1.29e-16 |
| tail | solve | 3.3094 | 4.3298 | 3.5112 |  | 1.63e-15 |
| multi | factor | 4.4225 | 9.4025 | 2.8856 |  | 1.98e-16 |
| multi | solve | 6.4976 | 6.0758 | 6.8295 |  | 2.1e-15 |
| small | factor | 0.0040 | 0.0071 | 0.0109 |  | 1.51e-16 |
| small | solve | 0.0054 | 0.0100 | 0.0253 |  | 4.05e-16 |
| odd | factor | 0.0555 | 0.0407 | 0.0357 |  | 1.63e-16 |
| odd | solve | 0.0915 | 0.0835 | 0.1306 |  | 7.74e-16 |
| dense | factor | 0.9871 | 1.6057 | 0.4062 |  | 1.46e-16 |
| dense | solve | 1.3226 | 1.1991 | 1.3363 |  | 1.49e-15 |
| large | factor | 4.4021 | 8.5512 | 2.1830 |  | 1.98e-16 |
| large | solve | 5.8300 | 4.7795 | 6.1226 |  | 2.14e-15 |
| many | factor | 0.2674 | 0.2750 | 0.0708 |  | 1.58e-16 |
| many | solve | 0.6653 | 0.3536 | 0.4917 |  | 1.03e-15 |
| band | factor | 0.5237 | 7.9892 | 2.2772 | 0.0421 | 8.11e-17 |
| band | solve | 0.4151 | 5.3926 | 6.5452 | 0.1817 | 3.24e-16 |
| diagonal | factor | 0.4476 | 8.1051 | 2.2123 | 0.0070 | 1.06e-16 |
| diagonal | solve | 0.2429 | 5.7976 | 6.8662 | 0.0135 | 1.32e-16 |

## Longer checks

Some 140 ms timings varied on the unchanged structured factorization
paths. Five additional samples of 300 ms per build at 12 workers cover
the controls, a large factor and a narrow solve. Times are medians.

| Build | Case | Operation | Before ms | After ms | Speedup |
|---|---|---|---:|---:|---:|
| Native | mid | factor | 0.98579 | 0.54959 | 1.79× |
| Native | mid | solve | 1.55565 | 0.81406 | 1.91× |
| Native | small | factor | 0.00374 | 0.00419 | 0.89× |
| Native | small | solve | 0.00543 | 0.00522 | 1.04× |
| Native | large | factor | 9.49340 | 4.53214 | 2.09× |
| Native | large | solve | 10.44499 | 5.99644 | 1.74× |
| Native | band | factor | 0.53505 | 0.56919 | 0.94× |
| Native | band | solve | 0.39197 | 0.43297 | 0.91× |
| Native | diagonal | factor | 0.40451 | 0.44099 | 0.92× |
| Native | diagonal | solve | 0.27401 | 0.24635 | 1.11× |
| Pure Go | mid | factor | 1.34586 | 1.31610 | 1.02× |
| Pure Go | mid | solve | 1.80387 | 1.68030 | 1.07× |
| Pure Go | small | factor | 0.00436 | 0.00397 | 1.10× |
| Pure Go | small | solve | 0.00582 | 0.00531 | 1.10× |
| Pure Go | large | factor | 13.41903 | 12.21436 | 1.10× |
| Pure Go | large | solve | 14.32894 | 13.64060 | 1.05× |
| Pure Go | band | factor | 0.53535 | 0.45681 | 1.17× |
| Pure Go | band | solve | 0.43301 | 0.39217 | 1.10× |
| Pure Go | diagonal | factor | 0.35190 | 0.35471 | 0.99× |
| Pure Go | diagonal | solve | 0.24230 | 0.22596 | 1.07× |

## Reproduction

Run at the repository root with NumPy, SciPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 36a26a799
cp linalg/spd_workload_test.go "$tmp/base/linalg/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./linalg -o "$tmp/before")
  go test -tags "$tag" -c ./linalg -o "$tmp/after"
  for phase in before after; do
    mkdir -p "$tmp/spd-$phase" "$tmp/lu-$phase"
  done
  GOAI_SPD_DIR="$tmp/spd-before" GOAI_LU_DIR="$tmp/lu-before" GOMAXPROCS=1 "$tmp/before" -test.run '^TestExport(SPD|LU)$'
  for w in 1 12; do
    GOAI_SPD_DIR="$tmp/spd-after" GOAI_LU_DIR="$tmp/lu-after" GOMAXPROCS=$w "$tmp/after" -test.run '^TestExport(SPD|LU)$'
    diff -qr "$tmp/spd-before" "$tmp/spd-after"
    diff -qr "$tmp/lu-before" "$tmp/lu-after"
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase" -test.run '^$' -test.bench '^BenchmarkSPDWorkload$' -test.benchmem -test.benchtime=140ms
    done
    if [ -z "$tag" ]; then
      VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_spd.py "$tmp/after" --workers "$w"
    fi
  done
  for phase in before after after before before after after before before after; do
    echo "$phase"
    GOMAXPROCS=12 "$tmp/$phase" -test.run '^$' -test.bench '^BenchmarkSPDWorkload$/^(small|diagonal|band|large|mid)$' -test.benchmem -test.benchtime=300ms
  done
done
git -C "$tmp/base" restore linalg/spd_workload_test.go
git worktree remove "$tmp/base"
```
