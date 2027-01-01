# ARM64 resampling for variable filter phases

Apple M2 Pro, Go 1.27.5 darwin/arm64, SciPy 1.18.0, NumPy 2.5.1 and
soxr 1.2.0. The [fixtures](../../../../../audio/resample_span_workload_test.go)
extend the [previous twelve inputs](../m2-resample-spans-20270101/README.md)
with dense one-second clips at 8001, 15999, 48001, 95999, 191999 and
37373 Hz (near8, near16, near48, near96, near192 and irregular).
The fractional clip has 4177 samples at 44101 Hz. All output is mono
float32 at 16 kHz.

## Method

The previous unpacked path computes four independent sums. On ARM64,
the new kernel uses four groups of four adjacent outputs. Each group
shares a source stream. A zero gap between coefficient rows lets the
first tap of each lane start at the correct offset. Each accumulator
still sees its original taps in ascending order, with two successive
input samples per loop. Clipped windows and partial groups use the
previous code. Exact rates that already use prepacked filters retain
their existing kernel.

The gap covers three input strides and a possible phase carry. The
filter cache counts these extra bytes toward its existing limits.
At 44101 Hz the bank uses ten extra float64 entries per gap across
1025 gaps, or 82000 additional bytes before allocator rounding.

## Paired timings

Native medians use three interleaved 140 ms samples per build.
Ratios divide the median at e23de67ab by the new median with matching
worker limits and build tags. Cases named by rate alone are cold
one-second conversions including filter construction. Other cases
measure warm calls. Reuse timings use preallocated output.

See [native one](paired-1.txt), [native twelve](paired-12.txt),
[pure Go one](pairedpurego-1.txt), [pure Go twelve](pairedpurego-12.txt),
[reuse one](reuse-1.txt), [reuse twelve](reuse-12.txt),
[portable reuse one](reusepurego-1.txt) and [portable reuse twelve](reusepurego-12.txt).

| Case | Workers | Before µs | After µs | Speedup | Portable speedup | Reuse µs | Old B/op | New B/op | Reuse B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| voice | 1 | 59.406 | 59.547 | 1.00× | 0.99× | 55.491 | 65538 | 65538 | 0 |
| studio | 1 | 199.602 | 169.210 | 1.18× | 1.00× | 163.495 | 65554 | 65554 | 0 |
| music | 1 | 193.133 | 161.992 | 1.19× | 1.01× | 155.426 | 66036 | 66050 | 0 |
| rounded | 1 | 1003.650 | 417.116 | 2.41× | 0.98× | 406.684 | 75224 | 69815 | 0 |
| near8 | 1 | 392.212 | 159.980 | 2.45× | 0.96× | 155.727 | 66822 | 66143 | 0 |
| near16 | 1 | 368.107 | 157.715 | 2.33× | 0.97× | 154.465 | 66816 | 66133 | 0 |
| near48 | 1 | 1048.772 | 394.667 | 2.66× | 0.98× | 384.995 | 76286 | 69923 | 0 |
| near96 | 1 | 2321.400 | 753.938 | 3.08× | 1.00× | 709.395 | 118854 | 83191 | 0 |
| near192 | 1 | 4228.082 | 1463.500 | 2.89× | 1.01× | 1384.372 | 251685 | 128222 | 0 |
| irregular | 1 | 913.430 | 372.086 | 2.45× | 0.99× | 360.085 | 72259 | 68735 | 0 |
| fractional | 1 | 100.742 | 46.840 | 2.15× | 0.99× | 44.450 | 7193 | 6600 | 0 |
| short | 1 | 7.870 | 7.416 | 1.06× | 1.00× | 7.073 | 1302 | 1302 | 0 |
| tail | 1 | 258.580 | 200.859 | 1.29× | 1.00× | 186.834 | 647194 | 647190 | 0 |
| lead | 1 | 226.720 | 233.444 | 0.97× | 1.00× | 214.920 | 647168 | 647168 | 0 |
| gaps | 1 | 581.394 | 497.402 | 1.17× | 1.00× | 480.880 | 647168 | 647168 | 0 |
| middle | 1 | 114.610 | 114.212 | 1.00× | 1.04× | 106.014 | 647172 | 647172 | 0 |
| silent | 1 | 31.017 | 32.090 | 0.97× | 1.01× | 24.620 | 647168 | 647168 | 0 |
| impulses | 1 | 266.589 | 180.209 | 1.48× | 1.00× | 171.586 | 647168 | 647168 | 0 |
| long | 1 | 1696.207 | 1640.194 | 1.03× | 0.99× | 1610.092 | 647168 | 647168 | 0 |
| 8000Hz | 1 | 65.370 | 61.917 | 1.06× | 0.98× | | 71880 | 71896 | |
| 22050Hz | 1 | 378.073 | 386.267 | 0.98× | 1.01× | | 581960 | 581976 | |
| 44100Hz | 1 | 459.916 | 468.473 | 0.98× | 0.96× | | 581960 | 581976 | |
| 48000Hz | 1 | 177.407 | 172.066 | 1.03× | 1.01× | | 84040 | 84056 | |
| 96000Hz | 1 | 341.770 | 331.550 | 1.03× | 1.01× | | 102088 | 102104 | |
| 192000Hz | 1 | 666.286 | 652.234 | 1.02× | 1.03× | | 138184 | 138200 | |
| 44101Hz | 1 | 2621.928 | 2135.241 | 1.23× | 0.98× | | 1605960 | 1696088 | |
| voice | 12 | 40.543 | 41.501 | 0.98× | 0.99× | 38.038 | 65637 | 65638 | 96 |
| studio | 12 | 71.805 | 71.433 | 1.01× | 0.91× | 69.323 | 65643 | 65643 | 96 |
| music | 12 | 71.113 | 72.735 | 0.98× | 0.92× | 76.730 | 65855 | 65873 | 96 |
| rounded | 12 | 219.244 | 126.832 | 1.73× | 0.94× | 131.534 | 67674 | 66953 | 100 |
| near8 | 12 | 112.307 | 66.450 | 1.69× | 1.01× | 77.117 | 66024 | 65887 | 96 |
| near16 | 12 | 110.576 | 68.720 | 1.61× | 0.98× | 63.617 | 66012 | 65886 | 96 |
| near48 | 12 | 226.973 | 116.773 | 1.94× | 0.99× | 119.417 | 67967 | 66938 | 96 |
| near96 | 12 | 383.246 | 181.315 | 2.11× | 0.99× | 168.019 | 73408 | 69596 | 96 |
| near192 | 12 | 743.842 | 304.128 | 2.45× | 1.02× | 303.651 | 95821 | 78980 | 96 |
| irregular | 12 | 192.581 | 113.282 | 1.70× | 0.99× | 113.973 | 67144 | 66616 | 96 |
| fractional | 12 | 95.942 | 46.346 | 2.07× | 0.99× | 46.608 | 7037 | 6642 | 0 |
| short | 12 | 7.210 | 7.185 | 1.00× | 1.03× | 6.982 | 1302 | 1302 | 0 |
| tail | 12 | 108.201 | 108.482 | 1.00× | 0.99× | 95.110 | 647277 | 647276 | 96 |
| lead | 12 | 196.054 | 196.918 | 1.00× | 0.99× | 182.166 | 647264 | 647264 | 96 |
| gaps | 12 | 176.664 | 190.836 | 0.93× | 0.98× | 161.124 | 647264 | 647264 | 96 |
| middle | 12 | 82.394 | 82.994 | 0.99× | 0.99× | 69.635 | 647267 | 647267 | 96 |
| silent | 12 | 34.637 | 33.009 | 1.05× | 0.99× | 24.744 | 647168 | 647168 | 0 |
| impulses | 12 | 136.930 | 113.443 | 1.21× | 1.04× | 104.157 | 647265 | 647264 | 96 |
| long | 12 | 364.403 | 361.120 | 1.01× | 1.01× | 371.749 | 647266 | 647264 | 96 |
| 8000Hz | 12 | 46.448 | 47.131 | 0.99× | 0.96× | | 71976 | 71992 | |
| 22050Hz | 12 | 204.694 | 204.790 | 1.00× | 1.00× | | 582078 | 582094 | |
| 44100Hz | 12 | 224.586 | 229.630 | 0.98× | 0.99× | | 582077 | 582091 | |
| 48000Hz | 12 | 82.260 | 81.278 | 1.01× | 1.00× | | 84136 | 84152 | |
| 96000Hz | 12 | 124.473 | 119.910 | 1.04× | 1.01× | | 102184 | 102200 | |
| 192000Hz | 12 | 194.941 | 200.021 | 0.97× | 1.02× | | 138281 | 138296 | |
| 44101Hz | 12 | 731.604 | 641.732 | 1.14× | 0.98× | | 1606099 | 1696234 | |

## External controls

The [driver](../../../resample_spans_compare.py) measures five 100 ms
Go samples and fifteen Python calls after warm-up. For rates requiring
more than 1024 exact phases, NumPy independently constructs the 1024
normalized Blackman-windowed sinc filters and selects the nearest phase
for each sample, including carries. SciPy upfirdn covers the other
rates. Both controls exclude coefficient construction. The soxr HQ
timing includes its one-shot setup and uses a different filter and
boundary treatment. See [serial](compare-1.csv) and [parallel](compare-12.csv)
for the per-sample error maxima. Ratios divide the faster external
control time by GoAI's allocating time.

GOMAXPROCS sets Go concurrency. VECLIB_MAXIMUM_THREADS, OMP_NUM_THREADS
and threadpoolctl limit native thread pools without forcing parallelism.

| Case | Workers | GoAI µs | Reuse µs | NumPy or SciPy µs | soxr HQ µs | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| fractional | 1 | 44.114 | 44.472 | 299.209 | 204.167 | 4.63× |
| gaps | 1 | 483.149 | 488.430 | 31781.459 | 908.833 | 1.88× |
| impulses | 1 | 174.510 | 172.486 | 29731.042 | 1403.625 | 8.04× |
| irregular | 1 | 356.818 | 354.837 | 2617.208 | 162.875 | 0.46× |
| lead | 1 | 220.259 | 211.717 | 28652.042 | 1025.875 | 4.66× |
| long | 1 | 1598.747 | 1610.999 | 31787.792 | 911.334 | 0.57× |
| middle | 1 | 111.718 | 105.766 | 7639.875 | 262.167 | 2.35× |
| music | 1 | 154.940 | 155.316 | 2919.125 | 148.083 | 0.96× |
| near16 | 1 | 154.114 | 151.606 | 1411.417 | 304.916 | 1.98× |
| near192 | 1 | 1357.383 | 1355.293 | 11904.166 | 587.375 | 0.43× |
| near48 | 1 | 380.519 | 377.335 | 3082.042 | 300.667 | 0.79× |
| near8 | 1 | 155.194 | 153.254 | 1401.458 | 287.084 | 1.85× |
| near96 | 1 | 703.356 | 706.225 | 5514.375 | 394.833 | 0.56× |
| rounded | 1 | 403.123 | 407.128 | 2984.500 | 315.666 | 0.78× |
| short | 1 | 7.093 | 6.988 | 116.042 | 50.166 | 7.07× |
| silent | 1 | 29.884 | 24.658 | 28634.125 | 1031.084 | 34.50× |
| studio | 1 | 162.909 | 163.439 | 3218.334 | 108.083 | 0.66× |
| tail | 1 | 189.605 | 184.319 | 31779.084 | 907.333 | 4.79× |
| voice | 1 | 56.562 | 55.099 | 788.209 | 41.666 | 0.74× |
| fractional | 12 | 44.069 | 43.835 | 299.625 | 202.875 | 4.60× |
| gaps | 12 | 174.421 | 158.749 | 31794.750 | 911.875 | 5.23× |
| impulses | 12 | 123.220 | 108.241 | 29576.959 | 1396.000 | 11.33× |
| irregular | 12 | 101.189 | 98.346 | 2604.250 | 163.084 | 1.61× |
| lead | 12 | 191.176 | 182.829 | 28706.791 | 1034.917 | 5.41× |
| long | 12 | 362.957 | 344.278 | 31795.666 | 906.792 | 2.50× |
| middle | 12 | 77.608 | 67.918 | 7640.875 | 265.083 | 3.42× |
| music | 12 | 69.852 | 65.676 | 2917.792 | 148.667 | 2.13× |
| near16 | 12 | 66.926 | 64.037 | 1387.417 | 304.584 | 4.55× |
| near192 | 12 | 307.773 | 304.225 | 11913.917 | 582.875 | 1.89× |
| near48 | 12 | 106.869 | 102.139 | 3062.208 | 300.916 | 2.82× |
| near8 | 12 | 66.489 | 63.049 | 1393.625 | 286.583 | 4.31× |
| near96 | 12 | 167.226 | 160.956 | 5499.625 | 391.958 | 2.34× |
| rounded | 12 | 109.248 | 106.560 | 2959.292 | 313.375 | 2.87× |
| short | 12 | 7.102 | 6.974 | 115.708 | 50.000 | 7.04× |
| silent | 12 | 31.828 | 24.255 | 28632.666 | 1025.750 | 32.23× |
| studio | 12 | 70.245 | 66.381 | 3218.333 | 109.125 | 1.55× |
| tail | 12 | 110.714 | 101.247 | 31795.417 | 916.541 | 8.28× |
| voice | 12 | 38.740 | 35.267 | 808.500 | 43.458 | 1.12× |

## Checks and limitations

All nineteen exports matched e23de67ab byte for byte with both builds
at both worker limits. The NumPy and SciPy references had zero maximum
absolute error. The soxr HQ difference reached 0.226. Tests additionally
cover complete phase cycles, short banks, exact periods too large to
pack, output sentinels, signed zero, subnormal samples and worker tails.

At one worker the dense 44101 Hz clip fell from 1004 to 417 µs.
In the external comparison soxr HQ still led 316 to 403 µs at one
worker. At twelve workers GoAI took 109 µs versus 313 µs for soxr.
The portable implementation retains the prior arithmetic. Its
44101 Hz parallel time was about 6% slower on this run. Small timing
differences on unchanged controls vary with host load.

## Reproduction

Run in Bash at repository root with SciPy, NumPy, soxr and threadpoolctl installed.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" e23de67ab
cp audio/resample_span_workload_test.go "$tmp/base/audio/"
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./audio -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./audio -o "$tmp/after$tag.test"
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_RESAMPLE_SPANS=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportResampleSpans$'
  done
  diff -qr "$tmp/before" "$tmp/after"
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkResample(Spans|Cold)$' -test.benchmem -test.benchtime=140ms
  done >$tmp/paired$tag-$w.txt
  GOMAXPROCS=$w $tmp/after$tag.test -test.run '^$' -test.bench '^BenchmarkResampleInto$' -test.benchmem -test.benchtime=140ms -test.count=3 >$tmp/reuse$tag-$w.txt
 done
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w OMP_NUM_THREADS=$w python3 internal/benchcompare/resample_spans_compare.py "$tmp/after.test" --workers "$w" >$tmp/compare-$w.csv
done
git -C "$tmp/base" restore audio/resample_span_workload_test.go
git worktree remove "$tmp/base"
```
