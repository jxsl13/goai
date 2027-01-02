# Independent blocks in symmetric eigensolves

Apple M2 Pro, Go 1.27.5 darwin/arm64, NumPy 2.5.1 and SciPy 1.18.0.
The [workloads](../../../../../linalg/eigen_workload_test.go) measure
the public Eigh API (full) and the internal SymEigTop solver used by
PCA (top). The blocks fixture has sixteen 32×32 blocks and requests
24 vectors in the partial solve. Uneven has widths 1, 48, 7, 105, 1,
129, 47 and 47, with 13 vectors requested. Bridge adds a symmetric
pair connecting the first and last coordinates of the uneven case.
It prevents every contiguous split.

## Method

The solver scans the lower triangle from the bottom. Only exact
zeros allow a split. The first nonzero in the last row can terminate
the search immediately for dense input. Blocks through 48 rows use
full QL with a common global sort. Larger blocks contribute at most
the requested number of eigenpairs. Each selected vector is copied
into the corresponding coordinates of a zero-filled result.
Equal eigenvalues can have different bases after splitting.

## Paired Go measurements

Ratios divide prior (25a7fb1b7) by new. Times are median milliseconds
over three interleaved 120 ms samples per build. Allocation bytes and
counts per call are medians after warm-up and exclude retained pools.
Separate bases for independent blocks cost additional allocations
and can increase total traffic, particularly for partial solves.
All controls are included. Worker limits set GOMAXPROCS.

| Case | Solve | Build | Workers | Prior ms | New ms | Ratio | Prior B | New B | Prior allocs | New allocs |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small | full | native | 1 | 0.049 | 0.049 | 0.99× | 19392 | 19392 | 14 | 14 |
| small | top | native | 1 | 0.047 | 0.047 | 1.00× | 18688 | 18688 | 9 | 9 |
| odd | full | native | 1 | 1.230 | 1.231 | 1.00× | 586336 | 586336 | 20 | 20 |
| odd | top | native | 1 | 0.625 | 0.626 | 1.00× | 29536 | 29536 | 12 | 12 |
| dense | full | native | 1 | 7.108 | 7.127 | 1.00× | 1633424 | 1633424 | 21 | 21 |
| dense | top | native | 1 | 3.052 | 3.055 | 1.00× | 109853 | 109853 | 12 | 12 |
| large | full | native | 1 | 48.915 | 47.424 | 1.03× | 5355632 | 5355632 | 23 | 23 |
| large | top | native | 1 | 18.091 | 17.993 | 1.01× | 6785073 | 6785073 | 14 | 14 |
| clustered | full | native | 1 | 6.302 | 6.330 | 1.00× | 1633376 | 1633376 | 20 | 20 |
| clustered | top | native | 1 | 2.648 | 2.651 | 1.00× | 94778 | 94778 | 12 | 12 |
| blocks | full | native | 1 | 5.327 | 1.260 | 4.23× | 4700176 | 4394048 | 21 | 62 |
| blocks | top | native | 1 | 3.992 | 0.830 | 4.81× | 234091 | 276672 | 12 | 56 |
| diagonal | full | native | 1 | 0.654 | 0.533 | 1.23× | 4232896 | 4247360 | 13 | 13 |
| diagonal | top | native | 1 | 0.144 | 0.080 | 1.80× | 113502 | 96896 | 11 | 7 |
| tridiagonal | full | native | 1 | 34.864 | 34.920 | 1.00× | 5355632 | 5355632 | 23 | 23 |
| tridiagonal | top | native | 1 | 8.181 | 8.245 | 0.99× | 6550351 | 6550351 | 14 | 14 |
| uneven | full | native | 1 | 7.130 | 2.695 | 2.65× | 3265248 | 3514032 | 20 | 57 |
| uneven | top | native | 1 | 3.795 | 1.536 | 2.47× | 144762 | 215618 | 12 | 46 |
| bridge | full | native | 1 | 11.536 | 11.531 | 1.00× | 3265248 | 3265248 | 20 | 20 |
| bridge | top | native | 1 | 6.465 | 6.424 | 1.01× | 186656 | 186656 | 12 | 12 |
| small | full | native | 12 | 0.049 | 0.049 | 1.00× | 19393 | 19392 | 14 | 14 |
| small | top | native | 12 | 0.047 | 0.047 | 1.00× | 18688 | 18688 | 9 | 9 |
| odd | full | native | 12 | 0.896 | 0.903 | 0.99× | 733999 | 733992 | 31 | 31 |
| odd | top | native | 12 | 0.588 | 0.588 | 1.00× | 39174 | 39182 | 15 | 15 |
| dense | full | native | 12 | 4.131 | 4.144 | 1.00× | 1994278 | 1994267 | 36 | 36 |
| dense | top | native | 12 | 2.707 | 2.717 | 1.00× | 130077 | 130077 | 16 | 16 |
| large | full | native | 12 | 22.130 | 22.282 | 0.99× | 6076661 | 6076642 | 40 | 40 |
| large | top | native | 12 | 15.521 | 15.522 | 1.00× | 6863355 | 6863357 | 22 | 22 |
| clustered | full | native | 12 | 3.715 | 3.726 | 1.00× | 1993909 | 1993917 | 34 | 34 |
| clustered | top | native | 12 | 2.445 | 2.451 | 1.00× | 109225 | 109882 | 15 | 15 |
| blocks | full | native | 12 | 3.520 | 0.951 | 3.70× | 5421145 | 4460405 | 36 | 70 |
| blocks | top | native | 12 | 2.515 | 0.308 | 8.18× | 286585 | 343000 | 18 | 64 |
| diagonal | full | native | 12 | 0.661 | 0.506 | 1.30× | 4232897 | 4247362 | 13 | 13 |
| diagonal | top | native | 12 | 0.156 | 0.080 | 1.96× | 113801 | 96896 | 12 | 7 |
| tridiagonal | full | native | 12 | 13.671 | 13.797 | 0.99× | 6076668 | 6076646 | 40 | 40 |
| tridiagonal | top | native | 12 | 6.701 | 6.780 | 0.99× | 6579789 | 6579789 | 18 | 18 |
| uneven | full | native | 12 | 4.416 | 1.362 | 3.24× | 3896087 | 3780410 | 34 | 80 |
| uneven | top | native | 12 | 3.181 | 0.752 | 4.23× | 181525 | 439262 | 16 | 59 |
| bridge | full | native | 12 | 6.865 | 6.943 | 0.99× | 3896096 | 3896085 | 34 | 34 |
| bridge | top | native | 12 | 5.377 | 5.392 | 1.00× | 212090 | 209045 | 16 | 16 |
| small | full | purego | 1 | 0.049 | 0.049 | 1.00× | 19392 | 19392 | 14 | 14 |
| small | top | purego | 1 | 0.048 | 0.048 | 1.00× | 18688 | 18688 | 9 | 9 |
| odd | full | purego | 1 | 3.155 | 3.155 | 1.00× | 567904 | 567904 | 19 | 19 |
| odd | top | purego | 1 | 0.716 | 0.715 | 1.00× | 29888 | 29888 | 12 | 12 |
| dense | full | purego | 1 | 22.579 | 22.845 | 0.99× | 1600656 | 1600656 | 20 | 20 |
| dense | top | purego | 1 | 3.716 | 3.712 | 1.00× | 119452 | 120944 | 12 | 12 |
| large | full | purego | 1 | 170.637 | 171.830 | 0.99× | 5290096 | 5290096 | 22 | 22 |
| large | top | purego | 1 | 23.332 | 23.513 | 0.99× | 6835000 | 6835000 | 14 | 14 |
| clustered | full | purego | 1 | 20.391 | 20.700 | 0.99× | 1600608 | 1600608 | 19 | 19 |
| clustered | top | purego | 1 | 3.246 | 3.256 | 1.00× | 104714 | 105875 | 12 | 12 |
| blocks | full | purego | 1 | 11.298 | 1.291 | 8.75× | 4634640 | 4394048 | 20 | 62 |
| blocks | top | purego | 1 | 4.290 | 0.829 | 5.17× | 238670 | 276672 | 12 | 56 |
| diagonal | full | purego | 1 | 0.662 | 0.514 | 1.29× | 4233024 | 4247360 | 14 | 13 |
| diagonal | top | purego | 1 | 0.145 | 0.082 | 1.77× | 113511 | 96896 | 11 | 7 |
| tridiagonal | full | purego | 1 | 103.800 | 104.706 | 0.99× | 5290096 | 5290096 | 22 | 22 |
| tridiagonal | top | purego | 1 | 8.694 | 8.749 | 0.99× | 6559094 | 6559094 | 14 | 14 |
| uneven | full | purego | 1 | 17.850 | 5.698 | 3.13× | 3207904 | 3482032 | 19 | 55 |
| uneven | top | purego | 1 | 4.176 | 1.715 | 2.43× | 151365 | 216812 | 12 | 46 |
| bridge | full | purego | 1 | 42.337 | 42.555 | 0.99× | 3207904 | 3207904 | 19 | 19 |
| bridge | top | purego | 1 | 7.625 | 7.626 | 1.00× | 202718 | 202718 | 12 | 12 |
| small | full | purego | 12 | 0.050 | 0.049 | 1.01× | 19394 | 19392 | 14 | 14 |
| small | top | purego | 12 | 0.048 | 0.048 | 1.01× | 18688 | 18688 | 9 | 9 |
| odd | full | purego | 12 | 1.269 | 1.281 | 0.99× | 568244 | 568281 | 22 | 22 |
| odd | top | purego | 12 | 0.661 | 0.658 | 1.01× | 39446 | 39444 | 15 | 15 |
| dense | full | purego | 12 | 6.868 | 6.684 | 1.03× | 1600800 | 1600788 | 24 | 24 |
| dense | top | purego | 12 | 3.257 | 3.236 | 1.01× | 137706 | 137704 | 16 | 16 |
| large | full | purego | 12 | 42.621 | 42.248 | 1.01× | 5290304 | 5290229 | 29 | 28 |
| large | top | purego | 12 | 19.086 | 19.142 | 1.00× | 6900968 | 6900968 | 22 | 22 |
| clustered | full | purego | 12 | 6.035 | 5.998 | 1.01× | 1600722 | 1600703 | 22 | 22 |
| clustered | top | purego | 12 | 2.986 | 2.972 | 1.00× | 118008 | 118008 | 15 | 15 |
| blocks | full | purego | 12 | 4.744 | 1.028 | 4.61× | 4634720 | 4460444 | 24 | 70 |
| blocks | top | purego | 12 | 2.797 | 0.316 | 8.86× | 291745 | 343001 | 18 | 64 |
| diagonal | full | purego | 12 | 0.691 | 0.526 | 1.31× | 4233047 | 4247363 | 15 | 13 |
| diagonal | top | purego | 12 | 0.157 | 0.080 | 1.96× | 113746 | 96896 | 12 | 7 |
| tridiagonal | full | purego | 12 | 22.504 | 22.444 | 1.00× | 5290194 | 5290210 | 28 | 28 |
| tridiagonal | top | purego | 12 | 6.624 | 6.632 | 1.00× | 6574218 | 6574218 | 18 | 18 |
| uneven | full | purego | 12 | 6.241 | 1.943 | 3.21× | 3207987 | 3519657 | 22 | 66 |
| uneven | top | purego | 12 | 3.514 | 0.844 | 4.17× | 182823 | 392998 | 16 | 60 |
| bridge | full | purego | 12 | 12.068 | 13.542 | 0.89× | 3207996 | 3207989 | 22 | 22 |
| bridge | top | purego | 12 | 6.559 | 6.942 | 0.94× | 227535 | 232361 | 16 | 16 |

## Dense library comparisons

The [driver](../../../../../testdata/bench_eigen.py) measures GoAI
again over three 100 ms samples. NumPy and SciPy times are medians
of three calls after warm-up. SciPy computes a subset for partial
solves. NumPy is included for full solves. Ratio divides the faster
available external time by GoAI time. All times are milliseconds.
Worker limits set GOMAXPROCS and native thread pools. Additional
controls, including SciPy with tridiagonal storage, are in the CSVs.

| Case | Solve | Build | Workers | GoAI | SciPy | NumPy | Ratio |
|---|---|---|---:|---:|---:|---:|---:|
| blocks | full | native | 1 | 1.285 | 18.702 | 15.589 | 12.13× |
| blocks | top | native | 1 | 0.844 | 10.919 | — | 12.94× |
| diagonal | full | native | 1 | 0.515 | 17.886 | 14.818 | 28.75× |
| diagonal | top | native | 1 | 0.079 | 10.447 | — | 132.84× |
| uneven | full | native | 1 | 2.745 | 8.753 | 7.741 | 2.82× |
| uneven | top | native | 1 | 1.538 | 5.948 | — | 3.87× |
| bridge | full | native | 1 | 11.869 | 16.405 | 8.363 | 0.70× |
| bridge | top | native | 1 | 6.424 | 7.434 | — | 1.16× |
| blocks | full | native | 12 | 1.004 | 18.667 | 15.558 | 15.50× |
| blocks | top | native | 12 | 0.308 | 10.887 | — | 35.33× |
| diagonal | full | native | 12 | 0.526 | 17.774 | 14.748 | 28.06× |
| diagonal | top | native | 12 | 0.079 | 10.446 | — | 131.39× |
| uneven | full | native | 12 | 1.331 | 8.665 | 7.717 | 5.80× |
| uneven | top | native | 12 | 0.747 | 5.948 | — | 7.96× |
| bridge | full | native | 12 | 7.010 | 16.504 | 8.339 | 1.19× |
| bridge | top | native | 12 | 5.415 | 7.435 | — | 1.37× |
| blocks | full | purego | 1 | 1.284 | 19.262 | 15.560 | 12.11× |
| blocks | top | purego | 1 | 0.864 | 10.973 | — | 12.70× |
| diagonal | full | purego | 1 | 0.549 | 18.154 | 14.818 | 26.99× |
| diagonal | top | purego | 1 | 0.079 | 10.429 | — | 131.48× |
| uneven | full | purego | 1 | 5.953 | 8.666 | 7.715 | 1.30× |
| uneven | top | purego | 1 | 1.714 | 5.938 | — | 3.46× |
| bridge | full | purego | 1 | 42.704 | 16.667 | 8.325 | 0.19× |
| bridge | top | purego | 1 | 7.695 | 7.474 | — | 0.97× |
| blocks | full | purego | 12 | 1.016 | 18.659 | 15.610 | 15.36× |
| blocks | top | purego | 12 | 0.314 | 11.000 | — | 35.03× |
| diagonal | full | purego | 12 | 0.544 | 17.441 | 14.874 | 27.37× |
| diagonal | top | purego | 12 | 0.079 | 10.428 | — | 131.36× |
| uneven | full | purego | 12 | 1.930 | 9.056 | 7.707 | 3.99× |
| uneven | top | purego | 12 | 0.839 | 5.943 | — | 7.09× |
| bridge | full | purego | 12 | 12.085 | 16.764 | 8.349 | 0.69× |
| bridge | top | purego | 12 | 6.603 | 7.432 | — | 1.13× |

## Known block boundaries

The [additional driver](../../../../../testdata/bench_eigen_blocks.py)
gives NumPy the exact partition for free, solves each block with
eigh, sorts the eigenpairs and expands the selected vectors. For
diagonal input it sorts the diagonal directly. Times are median
milliseconds over seven calls after warm-up. GoAI still discovers
the structure from the original matrix. The native times below
come from the external run above. Ratios divide NumPy by GoAI.

| Case | Solve | Workers | GoAI | NumPy split | Ratio |
|---|---|---:|---:|---:|---:|
| blocks | full | 1 | 1.285 | 1.131 | 0.88× |
| blocks | top | 1 | 0.844 | 1.072 | 1.27× |
| diagonal | full | 1 | 0.515 | 0.020 | 0.04× |
| diagonal | top | 1 | 0.079 | 0.007 | 0.09× |
| uneven | full | 1 | 2.745 | 2.232 | 0.81× |
| uneven | top | 1 | 1.538 | 2.180 | 1.42× |
| blocks | full | 12 | 1.004 | 1.187 | 1.18× |
| blocks | top | 12 | 0.308 | 1.137 | 3.69× |
| diagonal | full | 12 | 0.526 | 0.021 | 0.04× |
| diagonal | top | 12 | 0.079 | 0.008 | 0.09× |
| uneven | full | 12 | 1.331 | 2.325 | 1.75× |
| uneven | top | 12 | 0.747 | 2.273 | 3.04× |

NumPy with known boundaries won both full single-worker block
solves and every diagonal case. GoAI won the partial block solves
and the twelve-worker full block solves. The fully connected bridge
still trails NumPy at one worker. On the twelve-worker purego
bridge control the initial prior/new ratios were 0.89× full and
0.94× partial. A [recheck](ebbridge.txt) reversing build order
with five 400 ms samples each gave 0.98× and 0.99×.

## Verification

The [tests](../../../../../internal/linalg/eigen_blocks_test.go)
cover unequal sizes, singleton ties, partial selections, full
spectra and an off-diagonal entry as small as the smallest positive
float64. Across the external runs, relative residuals stayed below
5.7e-15 and orthogonality errors below 1.3e-13.

| Build | Workers | Go samples | External | Known partition |
|---|---:|---|---|---|
| Native | 1 | [log](eb-p1.txt) | [CSV](eb-ext1.csv) | [CSV](ebsplit1.csv) |
| Native | 12 | [log](eb-p12.txt) | [CSV](eb-ext12.csv) | [CSV](ebsplit12.csv) |
| Pure Go | 1 | [log](ebpurego-p1.txt) | [CSV](ebpurego-ext1.csv) | — |
| Pure Go | 12 | [log](ebpurego-p12.txt) | [CSV](ebpurego-ext12.csv) | — |

## Reproduction

Run at the repository root with the Python packages above and
threadpoolctl installed. The prior build uses the same fixtures.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" 25a7fb1b7
cp linalg/eigen_workload_test.go "$tmp/prior/linalg/"
for tag in '' purego;do
 (cd "$tmp/prior" && go test -tags="$tag" -c ./linalg -o "$tmp/ebbase$tag.test")
done
git -C "$tmp/prior" restore linalg/eigen_workload_test.go
git worktree remove "$tmp/prior"
for tag in '' purego;do
 go test -tags="$tag" -c ./linalg -o $tmp/ebnew$tag.test
 for p in 1 12;do
  for phase in base new new base base new;do
   echo $phase
   GOMAXPROCS=$p $tmp/eb$phase$tag.test -test.run '^$' -test.bench '^BenchmarkEigenWorkload$' -test.benchmem -test.benchtime 120ms
  done >$tmp/eb$tag-p$p.txt
 done
done
for tag in '' purego;do
 for p in 1 12;do
  python3 testdata/bench_eigen.py $tmp/ebnew$tag.test --workers $p --rounds 3 >$tmp/eb$tag-ext$p.csv
 done
done
for p in 1 12;do
 python3 testdata/bench_eigen_blocks.py $tmp/ebnew.test --workers $p --rounds 7 >$tmp/ebsplit$p.csv
done
for phase in new base base new new base base new new base;do
 echo $phase
 GOMAXPROCS=12 $tmp/eb${phase}purego.test -test.run '^$' -test.bench '^BenchmarkEigenWorkload$/bridge$' -test.benchmem -test.benchtime 400ms
done >$tmp/ebbridge.txt
```
