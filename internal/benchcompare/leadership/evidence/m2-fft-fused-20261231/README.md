# Fused real image FFT stages on Apple M2 Pro

Go 1.27.5 darwin/arm64, SciPy 1.18.0 and NumPy 2.5.1.
Baseline ac3246aa2. Both builds retain complex128 intermediates
for both input precisions.

## Workloads and method

[Go fixtures](../../../../realfft/workload_test.go) use seeded
Gaussian input, backward normalization and the CPU parallel flag.
Inverse transforms receive independent random complex values,
including the boundary frequencies. Timings include output allocation.
Shape validation, input generation, export and checks are untimed.

| Case | Planes × height × width | Real dtype |
|---|---|---|
| patch | 64 × 28 × 28 | float32 |
| small | 8 × 64 × 64 | float32 |
| crop | 3 × 224 × 224 | float32 |
| photo | 1 × 480 × 640 | float32 |
| square | 1 × 512 × 512 | float32 |
| video | 1 × 720 × 1280 | float32 |
| mixed | 1 × 300 × 450 | float64 |
| odd | 2 × 135 × 225 | float64 |
| prime | 1 × 127 × 257 | float64 |
| power | 1 × 256 × 256 | float64 |
| rows | 128 × 1 × 400 | float64 |

Each paired run uses five interleaved samples per build with a
120 ms target. The timing and allocation columns are native
one-worker medians. Ratios divide old by new median at matched
worker limits and build tags. Pure denotes purego. The plans and
scratch pools are warm. Go can discard idle worker buffers during
garbage collection. Short parallel runs can vary with system load.

The [external driver](../../../fft_compare.py) measures five 100 ms
Go samples and five SciPy calls after warm-up, reporting medians.
GOMAXPROCS controls Go workers. The SciPy call, threadpoolctl
and VECLIB_MAXIMUM_THREADS use the same worker limit. The driver
checks shape, dtype, finite values, relative L2 error and maximum
absolute error against the largest absolute reference value.
Both error thresholds are 1e-5 for float32 and 1e-12 for float64.

## Results and limitations

For three 224×224 planes, the native single-worker forward median
fell from 713 to 453 µs and the inverse from 747 to 493 µs.
At 12 workers the separate comparison measured 214 µs for GoAI and
269 µs for SciPy in the forward direction. The inverse measured
229 µs and 249 µs respectively.

GoAI led SciPy on nine of 22 operations at 12 workers and two at
one worker. SciPy led both video directions at both worker counts.
The 12-worker purego timings varied between runs. In the longer
repeat the 300×450 forward median increased from 296 to 301 µs.

Both directions of all eleven Go fixtures matched the preceding
build byte for byte at both worker limits in native and purego.
Against SciPy, the largest relative L2 errors were below 1.73e-7
for float32 and 1.30e-15 for float64.

The first radix-four stage reads paired samples directly on smooth
rows with widths divisible by eight. ARM64 also folds the first
radix-four stage into full four-column gathers, vectorizes float32
output stores and pairs adjacent radix-seven butterflies.
The blocked path now covers smooth heights from 64 through 4096
with at least 32 packed columns. Each worker needs 80 bytes per row
before allocator rounding, up from 16 for a smooth forward column
or 32 for an inverse column on newly covered shapes. A 224-row
column group therefore uses 17.5 KiB before rounding.

## Paired Go benchmarks

| Fixture | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op | Old allocs | New allocs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| patch/forward | 0.233464 | 0.221131 | 1.06× | 1.17× | 1.01× | 1.02× | 222561 | 222512 | 6 | 6 |
| patch/inverse | 0.249837 | 0.240529 | 1.04× | 1.13× | 1.00× | 1.04× | 205286 | 205285 | 6 | 6 |
| small/forward | 0.117768 | 0.089615 | 1.31× | 1.18× | 1.10× | 1.05× | 139786 | 139861 | 6 | 6 |
| small/inverse | 0.127208 | 0.101513 | 1.25× | 1.18× | 1.07× | 1.02× | 131552 | 131630 | 6 | 6 |
| crop/forward | 0.712880 | 0.453173 | 1.57× | 1.36× | 1.11× | 1.07× | 625442 | 621841 | 6 | 6 |
| crop/inverse | 0.747282 | 0.492707 | 1.52× | 1.32× | 1.06× | 1.02× | 606745 | 606780 | 6 | 6 |
| photo/forward | 1.297016 | 1.049302 | 1.24× | 1.28× | 1.10× | 1.03× | 1283960 | 1269300 | 6 | 6 |
| photo/inverse | 1.301784 | 1.123646 | 1.16× | 1.20× | 1.04× | 1.01× | 1229374 | 1229373 | 6 | 6 |
| square/forward | 1.102824 | 0.926767 | 1.19× | 1.24× | 1.08× | 1.04× | 1058147 | 1058011 | 6 | 6 |
| square/inverse | 1.103099 | 0.958727 | 1.15× | 1.22× | 1.03× | 1.00× | 1049148 | 1049146 | 6 | 6 |
| video/forward | 4.262104 | 3.562139 | 1.20× | 1.38× | 1.09× | 1.03× | 3954232 | 3920145 | 7 | 7 |
| video/inverse | 4.552618 | 3.784691 | 1.20× | 1.28× | 1.03× | 0.92× | 3686989 | 3686990 | 6 | 6 |
| mixed/forward | 0.652783 | 0.630670 | 1.04× | 1.15× | 1.02× | 0.90× | 1090442 | 1090431 | 6 | 6 |
| mixed/inverse | 0.643938 | 0.612442 | 1.05× | 1.19× | 1.01× | 0.95× | 1081905 | 1081904 | 6 | 6 |
| odd/forward | 0.434622 | 0.433152 | 1.00× | 1.09× | 0.98× | 0.92× | 492098 | 492199 | 6 | 6 |
| odd/inverse | 0.459120 | 0.435919 | 1.05× | 1.07× | 1.05× | 0.99× | 491987 | 492072 | 6 | 6 |
| prime/forward | 0.961540 | 0.955800 | 1.01× | 1.10× | 1.00× | 1.11× | 265060 | 265044 | 6 | 6 |
| prime/inverse | 0.968101 | 0.967518 | 1.00× | 1.11× | 1.00× | 1.09× | 262613 | 262613 | 6 | 6 |
| power/forward | 0.266175 | 0.216444 | 1.23× | 1.18× | 1.13× | 1.06× | 535124 | 534756 | 6 | 6 |
| power/inverse | 0.261562 | 0.245245 | 1.07× | 1.11× | 1.00× | 1.06× | 524839 | 524838 | 6 | 6 |
| rows/forward | 0.156399 | 0.127068 | 1.23× | 1.17× | 1.18× | 1.16× | 418326 | 418322 | 6 | 6 |
| rows/inverse | 0.147172 | 0.147684 | 1.00× | 1.07× | 0.98× | 1.01× | 410066 | 410066 | 6 | 6 |

## External comparison at a worker limit of 1

| Fixture | GoAI ms | SciPy ms | Ratio | Max error | Relative L2 |
|---|---:|---:|---:|---:|---:|
| crop/forward | 0.46630 | 0.25692 | 0.55× | 1.26e-04 | 1.47e-07 |
| crop/inverse | 0.51179 | 0.34050 | 0.67× | 5.59e-09 | 1.57e-07 |
| mixed/forward | 0.63821 | 0.35058 | 0.55× | 1.12e-12 | 6.20e-16 |
| mixed/inverse | 0.63063 | 0.44967 | 0.71× | 1.56e-17 | 6.07e-16 |
| odd/forward | 0.44545 | 0.15196 | 0.34× | 3.74e-13 | 5.21e-16 |
| odd/inverse | 0.45154 | 0.19642 | 0.43× | 1.91e-17 | 4.25e-16 |
| patch/forward | 0.22931 | 0.09733 | 0.42× | 1.24e-05 | 1.10e-07 |
| patch/inverse | 0.48099 | 0.12737 | 0.26× | 2.98e-08 | 1.19e-07 |
| photo/forward | 1.08000 | 0.44317 | 0.41× | 3.45e-04 | 1.58e-07 |
| photo/inverse | 1.13648 | 0.69921 | 0.62× | 2.33e-09 | 1.64e-07 |
| power/forward | 0.22756 | 0.13608 | 0.60× | 4.16e-13 | 4.30e-16 |
| power/inverse | 0.26144 | 0.18471 | 0.71× | 1.21e-17 | 4.24e-16 |
| prime/forward | 0.98104 | 0.48792 | 0.50× | 1.02e-12 | 1.29e-15 |
| prime/inverse | 1.01821 | 0.50996 | 0.50× | 4.40e-17 | 9.66e-16 |
| rows/forward | 0.13198 | 0.21442 | 1.62× | 3.10e-14 | 3.79e-16 |
| rows/inverse | 0.15601 | 0.25129 | 1.61× | 1.67e-16 | 3.95e-16 |
| small/forward | 0.09315 | 0.04717 | 0.51× | 3.26e-05 | 1.22e-07 |
| small/inverse | 0.10568 | 0.06783 | 0.64× | 1.49e-08 | 1.21e-07 |
| square/forward | 0.93206 | 0.36079 | 0.39× | 3.19e-04 | 1.54e-07 |
| square/inverse | 1.01196 | 0.58679 | 0.58× | 2.79e-09 | 1.54e-07 |
| video/forward | 3.86441 | 1.69046 | 0.44× | 9.81e-04 | 1.68e-07 |
| video/inverse | 4.15996 | 2.50113 | 0.60× | 1.40e-09 | 1.73e-07 |

## External comparison at a worker limit of 12

| Fixture | GoAI ms | SciPy ms | Ratio | Max error | Relative L2 |
|---|---:|---:|---:|---:|---:|
| crop/forward | 0.21350 | 0.26937 | 1.26× | 1.26e-04 | 1.47e-07 |
| crop/inverse | 0.22851 | 0.24913 | 1.09× | 5.59e-09 | 1.56e-07 |
| mixed/forward | 0.28593 | 0.17538 | 0.61× | 1.12e-12 | 6.20e-16 |
| mixed/inverse | 0.25767 | 0.18779 | 0.73× | 1.30e-17 | 6.06e-16 |
| odd/forward | 0.18624 | 0.15804 | 0.85× | 3.74e-13 | 5.21e-16 |
| odd/inverse | 0.20236 | 0.18625 | 0.92× | 1.91e-17 | 4.25e-16 |
| patch/forward | 0.11822 | 0.09454 | 0.80× | 1.21e-05 | 1.10e-07 |
| patch/inverse | 0.12322 | 0.11688 | 0.95× | 2.98e-08 | 1.19e-07 |
| photo/forward | 0.34933 | 0.19125 | 0.55× | 3.71e-04 | 1.58e-07 |
| photo/inverse | 0.38126 | 0.21383 | 0.56× | 2.33e-09 | 1.64e-07 |
| power/forward | 0.12394 | 0.14700 | 1.19× | 4.16e-13 | 4.29e-16 |
| power/inverse | 0.14174 | 0.15196 | 1.07× | 1.30e-17 | 4.24e-16 |
| prime/forward | 0.33682 | 0.48662 | 1.44× | 1.02e-12 | 1.29e-15 |
| prime/inverse | 0.34408 | 0.49383 | 1.44× | 4.40e-17 | 9.66e-16 |
| rows/forward | 0.06911 | 0.20083 | 2.91× | 3.10e-14 | 3.78e-16 |
| rows/inverse | 0.07591 | 0.23792 | 3.13× | 1.67e-16 | 3.95e-16 |
| small/forward | 0.06414 | 0.08925 | 1.39× | 3.26e-05 | 1.22e-07 |
| small/inverse | 0.06885 | 0.06517 | 0.95× | 1.49e-08 | 1.21e-07 |
| square/forward | 0.31482 | 0.18508 | 0.59× | 3.19e-04 | 1.54e-07 |
| square/inverse | 0.36888 | 0.22642 | 0.61× | 1.86e-09 | 1.54e-07 |
| video/forward | 0.99592 | 0.48263 | 0.48× | 9.81e-04 | 1.67e-07 |
| video/inverse | 1.11721 | 0.51442 | 0.46× | 1.40e-09 | 1.73e-07 |

## Repeat measurements at 12 workers

The first run showed slower purego medians on these shapes. This
repeat uses five 300 ms samples per build in reverse phase order.

| Fixture | Old ms | New ms | Ratio |
|---|---:|---:|---:|
| video/forward | 1.5903 | 1.2075 | 1.32× |
| video/inverse | 1.6906 | 1.4129 | 1.20× |
| mixed/forward | 0.2955 | 0.3012 | 0.98× |
| mixed/inverse | 0.3376 | 0.2964 | 1.14× |
| odd/forward | 0.2011 | 0.1822 | 1.10× |
| odd/inverse | 0.2036 | 0.1961 | 1.04× |

## Reproduction

Run at the repository root with SciPy, NumPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" ac3246aa2
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./internal/realfft -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./internal/realfft -o $tmp/after$tag.test
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_FFT_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportImageFFT$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkImageFFT$' -test.benchmem -test.benchtime=120ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/fft_compare.py $tmp/after.test --workers "$w" --rounds 5 >$tmp/comparison-$w.csv
done
for phase in after before before after after before before after after before;do
 echo "$phase"
 GOMAXPROCS=12 $tmp/${phase}purego.test -test.run '^$' -test.bench '^BenchmarkImageFFT$/(video|mixed|odd)' -test.benchmem -test.benchtime=300ms
done >$tmp/repeat.txt
git worktree remove "$tmp/base"
```
