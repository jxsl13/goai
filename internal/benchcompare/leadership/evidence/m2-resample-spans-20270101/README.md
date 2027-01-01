# Resampling silent spans and constructing symmetric filters

Apple M2 Pro, Go 1.27.5 darwin/arm64, SciPy 1.18.0, NumPy 2.5.1 and
soxr 1.2.0. All [fixtures](../../../../../audio/resample_span_workload_test.go)
use mono float32 input and 16 kHz output. Dense samples follow a
deterministic quadratic sequence. Silent regions contain exact zeros.

| Case | Rate Hz | Seconds | Content |
|---|---:|---:|---|
| voice | 8000 | 1 | Dense |
| studio | 48000 | 1 | Dense |
| music | 44100 | 1 | Dense |
| rounded | 44101 | 1 | Dense, rounded phases |
| short | 44100 | 0.02 | Dense |
| tail | 48000 | 10 | First second active |
| lead | 44100 | 10 | Last second active |
| gaps | 48000 | 10 | Last quarter of each second active |
| middle | 8000 | 10 | Active from one third to one half of the clip |
| silent | 44100 | 10 | All zero |
| impulses | 44101 | 10 | One impulse every 22050 input samples |
| long | 48000 | 10 | Dense |

## Method

The resampler checks the full source window of each output region,
including the possible phase wrap. It skips work only for exact signed
zeros and keeps the original sample positions for all active windows.
Trailing silence limits the output range processed by the workers.
An entirely silent clip needs no filter bank. The coefficient builder
uses symmetry only for exact reflections and normalizes both rows in
the original tap order. Both changes apply to WAV conversion as well.

The original Resample returns the input unchanged at 16 kHz. ResampleInto
copies a 16 kHz input into separate storage. For other rates both methods
return the same converted length. ResampleInto can overwrite a previous
result, clearing skipped windows and retaining any unused capacity.

## Paired timings

Native times and allocated bytes per call are medians over three
interleaved 140 ms samples. Speedups compare e297815e7 with the new
build at the same worker limit and build tags. The cases named by rate
alone are one-second cold calls that clear the coefficient cache before
every conversion. Reuse timings use preallocated output and warm filters.
See [native one](paired-1.txt), [native twelve](paired-12.txt),
[pure Go one](pairedpurego-1.txt), [pure Go twelve](pairedpurego-12.txt)
and [reuse one](reuse-1.txt), [reuse twelve](reuse-12.txt),
[portable reuse one](reusepurego-1.txt) and [portable reuse twelve](reusepurego-12.txt).

| Case | Workers | Before µs | After µs | Speedup | Portable speedup | Reuse µs | Old B/op | New B/op | Reuse B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| voice | 1 | 58.779 | 58.085 | 1.01× | 1.00× | 54.654 | 65602 | 65538 | 0 |
| studio | 1 | 166.156 | 164.384 | 1.01× | 0.96× | 161.178 | 65618 | 65554 | 0 |
| music | 1 | 159.686 | 157.109 | 1.02× | 0.95× | 153.016 | 66102 | 66025 | 0 |
| rounded | 1 | 977.770 | 967.474 | 1.01× | 0.98× | 953.744 | 75108 | 74597 | 0 |
| short | 1 | 7.123 | 7.110 | 1.00× | 0.99× | 6.973 | 1344 | 1280 | 0 |
| tail | 1 | 1608.688 | 204.944 | 7.85× | 5.55× | 184.185 | 647232 | 647168 | 0 |
| lead | 1 | 1516.925 | 233.578 | 6.49× | 4.23× | 211.536 | 647232 | 647168 | 0 |
| gaps | 1 | 1637.900 | 496.207 | 3.30× | 2.68× | 474.116 | 647232 | 647168 | 0 |
| middle | 1 | 567.072 | 129.591 | 4.38× | 3.28× | 104.835 | 647232 | 647168 | 0 |
| silent | 1 | 1515.046 | 41.342 | 36.65× | 13.37× | 22.574 | 647232 | 647168 | 0 |
| impulses | 1 | 9655.888 | 270.035 | 35.76× | 13.04× | 254.689 | 647232 | 647168 | 0 |
| long | 1 | 1634.453 | 1609.853 | 1.02× | 0.94× | 1588.785 | 647232 | 647168 | 0 |
| 8000Hz | 1 | 62.151 | 60.152 | 1.03× | 0.93× | | 71944 | 71880 | |
| 22050Hz | 1 | 571.559 | 372.080 | 1.54× | 1.28× | | 582024 | 581960 | |
| 44100Hz | 1 | 662.062 | 452.948 | 1.46× | 1.17× | | 582024 | 581960 | |
| 48000Hz | 1 | 170.354 | 168.950 | 1.01× | 0.97× | | 84104 | 84040 | |
| 96000Hz | 1 | 332.931 | 326.409 | 1.02× | 0.99× | | 102152 | 102088 | |
| 192000Hz | 1 | 645.788 | 640.991 | 1.01× | 0.93× | | 138248 | 138184 | |
| 44101Hz | 1 | 3787.509 | 2588.747 | 1.46× | 1.37× | | 1606024 | 1605960 | |
| voice | 12 | 39.158 | 41.463 | 0.94× | 1.00× | 56.949 | 65622 | 65640 | 96 |
| studio | 12 | 75.475 | 71.883 | 1.05× | 0.99× | 120.382 | 65627 | 65643 | 96 |
| music | 12 | 72.145 | 72.348 | 1.00× | 1.00× | 119.826 | 65852 | 65863 | 96 |
| rounded | 12 | 219.923 | 218.882 | 1.00× | 1.02× | 220.823 | 67721 | 67683 | 96 |
| short | 12 | 7.214 | 7.280 | 0.99× | 1.02× | 7.210 | 1344 | 1280 | 0 |
| tail | 12 | 375.043 | 120.925 | 3.10× | 2.50× | 99.120 | 647253 | 647267 | 96 |
| lead | 12 | 456.805 | 203.462 | 2.25× | 1.85× | 184.528 | 647251 | 647265 | 96 |
| gaps | 12 | 458.628 | 185.897 | 2.47× | 2.14× | 161.768 | 647250 | 647267 | 96 |
| middle | 12 | 219.063 | 90.367 | 2.42× | 2.14× | 63.029 | 647252 | 647266 | 96 |
| silent | 12 | 411.032 | 45.313 | 9.07× | 4.28× | 25.394 | 647249 | 647169 | 0 |
| impulses | 12 | 1798.447 | 148.215 | 12.13× | 8.84× | 253.411 | 647252 | 647268 | 96 |
| long | 12 | 460.014 | 372.578 | 1.23× | 1.03× | 776.965 | 647250 | 647266 | 96 |
| 8000Hz | 12 | 52.402 | 46.289 | 1.13× | 1.02× | | 71960 | 71976 | |
| 22050Hz | 12 | 258.550 | 200.875 | 1.29× | 1.17× | | 582060 | 582075 | |
| 44100Hz | 12 | 267.841 | 224.562 | 1.19× | 1.13× | | 582060 | 582075 | |
| 48000Hz | 12 | 82.680 | 98.948 | 0.84× | 1.01× | | 84120 | 84136 | |
| 96000Hz | 12 | 121.715 | 124.847 | 0.97× | 1.07× | | 102168 | 102184 | |
| 192000Hz | 12 | 203.413 | 216.417 | 0.94× | 1.05× | | 138264 | 138281 | |
| 44101Hz | 12 | 928.109 | 804.050 | 1.15× | 1.40× | | 1606080 | 1606099 | |

## Longer dense controls

The [serial](repeat-1.txt) and [parallel](repeat-12.txt) repeats
use five interleaved 300 ms samples per build. The initial twelve-worker
cold 48 kHz case took 98.95 µs versus 82.68 µs previously. The repeat
measured 82.49 versus 83.49 µs. Warm dense serial conversions were
1–3% slower on repeat. The main gains are concentrated in inputs with
exact zeros and construction of filters with many phases.

| Case | Workers | Before µs | After µs | Speedup |
|---|---:|---:|---:|---:|
| voice | 1 | 58.09 | 59.66 | 0.97× |
| studio | 1 | 164.47 | 167.17 | 0.98× |
| music | 1 | 156.82 | 159.11 | 0.99× |
| 44100Hz | 1 | 650.42 | 458.88 | 1.42× |
| 48000Hz | 1 | 170.39 | 172.08 | 0.99× |
| 44101Hz | 1 | 3795.30 | 2625.32 | 1.45× |
| voice | 12 | 40.22 | 40.56 | 0.99× |
| studio | 12 | 71.67 | 71.94 | 1.00× |
| music | 12 | 71.62 | 72.06 | 0.99× |
| 44100Hz | 12 | 263.73 | 226.54 | 1.16× |
| 48000Hz | 12 | 83.49 | 82.49 | 1.01× |
| 44101Hz | 12 | 900.99 | 668.40 | 1.35× |

## External controls

The [driver](../../../resample_spans_compare.py) measures five 100 ms
Go samples and fifteen Python calls after warm-up. SciPy upfirdn uses
precomputed normalized Blackman-windowed sinc coefficients. The 44101 Hz
cases use rounded phases and omit the SciPy timing. soxr HQ uses a
different filter and boundary treatment. The [serial](compare-1.csv)
and [parallel](compare-12.csv) files record maximum absolute errors.
Ratios divide the faster reference time by the allocating GoAI time.
GOMAXPROCS sets Go concurrency. VECLIB_MAXIMUM_THREADS, OMP_NUM_THREADS
and threadpoolctl limit native thread pools without forcing parallelism.

| Case | Workers | GoAI µs | Reuse µs | SciPy µs | soxr HQ µs | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| gaps | 1 | 495.941 | 474.054 | 31797.292 | 909.792 | 1.83× |
| impulses | 1 | 271.387 | 258.270 | | 1393.166 | 5.13× |
| lead | 1 | 230.274 | 211.537 | 28645.458 | 1034.250 | 4.49× |
| long | 1 | 1612.235 | 1612.921 | 31795.584 | 912.584 | 0.57× |
| middle | 1 | 132.780 | 104.963 | 7636.750 | 263.291 | 1.98× |
| music | 1 | 156.243 | 161.244 | 2918.416 | 148.250 | 0.95× |
| rounded | 1 | 957.917 | 1044.819 | | 315.709 | 0.33× |
| short | 1 | 7.145 | 7.621 | 115.375 | 50.000 | 7.00× |
| silent | 1 | 41.450 | 27.489 | 28651.916 | 1027.333 | 24.78× |
| studio | 1 | 167.023 | 167.082 | 3218.583 | 107.917 | 0.65× |
| tail | 1 | 203.108 | 203.891 | 31783.042 | 908.916 | 4.48× |
| voice | 1 | 58.805 | 56.176 | 789.208 | 41.958 | 0.71× |
| gaps | 12 | 186.388 | 158.468 | 31814.167 | 909.791 | 4.88× |
| impulses | 12 | 151.164 | 125.588 | | 1395.875 | 9.23× |
| lead | 12 | 206.063 | 182.486 | 28649.000 | 1040.208 | 5.05× |
| long | 12 | 384.096 | 354.062 | 31795.292 | 923.792 | 2.41× |
| middle | 12 | 96.429 | 68.041 | 7643.875 | 263.208 | 2.73× |
| music | 12 | 72.529 | 65.663 | 2920.250 | 149.084 | 2.06× |
| rounded | 12 | 212.843 | 203.301 | | 315.416 | 1.48× |
| short | 12 | 7.246 | 6.976 | 115.583 | 50.333 | 6.95× |
| silent | 12 | 43.458 | 31.735 | 28649.583 | 1027.666 | 23.65× |
| studio | 12 | 73.766 | 66.244 | 3220.375 | 108.042 | 1.46× |
| tail | 12 | 116.193 | 101.331 | 31800.125 | 912.625 | 7.85× |
| voice | 12 | 40.997 | 35.928 | 790.042 | 42.167 | 1.03× |

## Checks and limitations

All twelve exports matched e297815e7 byte for byte with both builds
at both worker limits. The ten equivalent SciPy cases had zero
maximum absolute error. Differences from soxr HQ reached 0.225.
Tests compare against an independent scalar implementation, including
phase wraps, subnormal impulses, gaps, negative zero and destinations
prefilled with nonzero data.

GoAI led the available controls on all twelve cases at twelve workers.
At one worker soxr HQ was faster on the five dense one-second and
ten-second cases. The native serial reuse benchmarks reported zero
allocated bytes per warm call. Parallel scheduling can still allocate.

## Reproduction

Run in Bash at repository root with SciPy, NumPy, soxr and threadpoolctl installed.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" e297815e7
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
 for phase in before after after before before after after before before after;do
  echo "$phase"
  GOMAXPROCS=$w $tmp/$phase.test -test.run '^$' -test.bench '^BenchmarkResample(Spans|Cold)$/(voice|studio|music|48000Hz|44100Hz|44101Hz)$' -test.benchtime 300ms -test.benchmem
 done >$tmp/repeat-$w.txt
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w OMP_NUM_THREADS=$w python3 internal/benchcompare/resample_spans_compare.py "$tmp/after.test" --workers "$w" >$tmp/compare-$w.csv
done
rm "$tmp/base/audio/resample_span_workload_test.go"
git worktree remove "$tmp/base"
```
