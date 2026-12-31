# Polyphase speech resampling on Apple M2 Pro

Go 1.27.5 darwin/arm64, SciPy 1.18.0, NumPy 2.5.1 and soxr 1.2.0.
Baseline 6c1f109b6. All cases convert finite float32 mono samples
to 16 kHz. A 16 kHz input returns its original slice after validation.

## Implementation

When the phase pattern repeats exactly, the resampler advances by
an integral number of input samples between matching windows. Four
windows on ARM64 or two in portable Go share each filter load.
Each output still accumulates its taps in ascending order in float64.
Clipped windows skip out-of-range taps. For rounded phases and
banks too large to pack, four independent reductions share a loop.
The filter construction and cache size limits are unchanged.

## Measurements

The [Go benchmarks](../../../../../audio/signal_bench_test.go) use
deterministic waveforms. The warm cases include validation and
output allocation. Cold cases clear the filter cache before each
one-second call. Paired timings are medians of five interleaved
120 ms samples per build. Ratios divide old by new median at matching
worker limits and build tags. Timing and allocation columns are
native 12-worker results. Pure denotes purego.

The [external driver](../../../signal_compare.py) measures 440 Hz
and 1900 Hz tones on the same float32 input. It measures 15 calls
after warm-up and repeats the campaign three times. Tables give
medians of the three run medians. GOMAXPROCS controls Go workers
and VECLIB_MAXIMUM_THREADS limits native library threads. The Go
resampler uses one worker on the short clips.

SciPy upfirdn uses independently constructed normalized Blackman
windowed sinc coefficients. Filter construction is outside the SciPy
timing. The call includes delay compensation and output conversion.
The driver checks every sample at absolute tolerance 1e-7.
soxr HQ uses a different filter and boundary treatment. Its one-shot
timing includes setup. The comparison reports differences from soxr
and checks shape and finiteness. It does not assert equivalent filter
responses. The 44101 Hz rounded-phase case uses the independent Go
scalar reference and appears only in the paired Go tables.

## Results and limitations

For a one-second 44.1 kHz clip the native 12-worker median fell from
141.16 to 75.00 µs. A longer repeat measured 147.28 to 71.42 µs.
At one worker the initial paired speedup was 3.09×. For 44101 Hz
the new fallback improved 2.79× at one worker and 2.20× at 12.
The cold median improved at all seven measured rates for each
worker limit and build.

GoAI led SciPy on all 24 cases at both worker limits. It led soxr
HQ on 16 cases at one worker and 23 at 12. On the 12-worker 44.1 kHz
one-second comparison GoAI took 73.12 µs, SciPy 2992.42 µs and soxr
151.21 µs. On 8 kHz the one-second comparison favored soxr at 44.88
versus 46.58 µs. That Go case varied with load. Its paired 12-worker
median rose from 51.71 to 59.08 µs in the short run and fell from
54.26 to 42.05 µs in the longer repeat.

All 12 standard resampling exports and six log-mel controls matched
the previous GoAI build byte for byte with both builds and worker
limits. The extended comparisons recorded maximum absolute errors
below 1.1e-17 against SciPy on the two-tone signal and about 0.00624
against soxr HQ. The [window tests](../../../../../audio/resample_period_test.go)
also check scalar parity at worker boundaries, filter wraps, odd tails
and clipped windows.

## Paired Go benchmarks

| Fixture | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op | Old allocs | New allocs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8000Hz/20ms | 3.5950 | 2.4940 | 1.52× | 1.44× | 1.74× | 1.74× | 1344 | 1344 | 2 | 2 |
| 8000Hz/1000ms | 51.7110 | 59.0820 | 1.66× | 0.88× | 1.44× | 1.32× | 65621 | 65619 | 3 | 3 |
| 16000Hz/20ms | 0.0162 | 0.0184 | 1.00× | 0.88× | 0.99× | 1.00× | 0 | 0 | 0 | 0 |
| 16000Hz/1000ms | 0.5985 | 0.6883 | 1.01× | 0.87× | 0.97× | 1.00× | 0 | 0 | 0 | 0 |
| 22050Hz/20ms | 5.7380 | 5.1310 | 1.05× | 1.12× | 1.13× | 1.17× | 1364 | 1362 | 2 | 2 |
| 22050Hz/1000ms | 85.3180 | 49.9470 | 3.10× | 1.71× | 1.47× | 1.53× | 65620 | 65617 | 3 | 3 |
| 44100Hz/20ms | 10.7190 | 7.5450 | 1.61× | 1.42× | 1.36× | 1.42× | 1382 | 1371 | 2 | 2 |
| 44100Hz/1000ms | 141.1560 | 74.9980 | 3.09× | 1.88× | 1.60× | 1.34× | 65622 | 65622 | 3 | 3 |
| 48000Hz/20ms | 7.6500 | 5.8530 | 1.22× | 1.31× | 1.56× | 1.55× | 1344 | 1344 | 2 | 2 |
| 48000Hz/1000ms | 95.1930 | 74.7030 | 1.53× | 1.27× | 1.55× | 1.34× | 65616 | 65617 | 3 | 3 |
| 96000Hz/20ms | 14.4960 | 11.6730 | 1.39× | 1.24× | 1.46× | 1.52× | 1347 | 1346 | 2 | 2 |
| 96000Hz/1000ms | 155.1940 | 111.1530 | 1.62× | 1.40× | 1.67× | 1.37× | 65617 | 65620 | 3 | 3 |
| 192000Hz/20ms | 28.2430 | 23.0700 | 1.21× | 1.22× | 1.58× | 1.52× | 1358 | 1355 | 2 | 2 |
| 192000Hz/1000ms | 252.9020 | 191.5820 | 1.78× | 1.32× | 1.65× | 1.59× | 65617 | 65616 | 3 | 3 |
| 44101Hz/20ms | 10.7760 | 10.0300 | 1.17× | 1.07× | 1.07× | 1.11× | 1420 | 1415 | 2 | 2 |
| 44101Hz/1000ms | 462.9820 | 210.4700 | 2.79× | 2.20× | 2.53× | 2.09× | 70585 | 67916 | 3 | 3 |
| Cold/8000Hz | 62.1060 | 44.4720 | 1.80× | 1.40× | 1.43× | 1.33× | 71960 | 71960 | 10 | 10 |
| Cold/22050Hz | 276.8780 | 246.9530 | 1.41× | 1.12× | 1.09× | 1.13× | 582064 | 582061 | 11 | 11 |
| Cold/44100Hz | 319.3930 | 275.0420 | 1.62× | 1.16× | 1.19× | 1.12× | 582062 | 582060 | 11 | 11 |
| Cold/48000Hz | 140.6330 | 86.3250 | 1.87× | 1.63× | 1.57× | 1.16× | 84120 | 84120 | 10 | 10 |
| Cold/96000Hz | 186.7190 | 121.3410 | 1.84× | 1.54× | 1.55× | 1.30× | 102169 | 102168 | 10 | 10 |
| Cold/192000Hz | 286.4440 | 217.4940 | 1.88× | 1.32× | 1.47× | 1.28× | 138265 | 138264 | 10 | 10 |
| Cold/44101Hz | 1233.4160 | 948.3370 | 1.55× | 1.30× | 1.33× | 1.14× | 1606114 | 1606094 | 10 | 10 |

## External comparison at a Go worker limit of 1

| Rate Hz | Duration ms | GoAI µs | SciPy µs | soxr HQ µs | vs SciPy | vs soxr |
|---:|---:|---:|---:|---:|---:|---:|
| 8000 | 20 | 2.38 | 49.54 | 18.62 | 20.82× | 7.82× |
| 8000 | 1000 | 60.75 | 853.54 | 44.38 | 14.05× | 0.73× |
| 11025 | 20 | 3.75 | 65.92 | 70.38 | 17.58× | 18.77× |
| 11025 | 1000 | 67.04 | 895.29 | 119.88 | 13.35× | 1.79× |
| 12000 | 20 | 2.00 | 36.38 | 27.92 | 18.19× | 13.96× |
| 12000 | 1000 | 59.50 | 843.33 | 90.96 | 14.17× | 1.53× |
| 22050 | 20 | 5.08 | 66.50 | 50.38 | 13.09× | 9.92× |
| 22050 | 1000 | 83.71 | 1267.67 | 143.62 | 15.14× | 1.72× |
| 24000 | 20 | 3.08 | 49.83 | 18.17 | 16.18× | 5.90× |
| 24000 | 1000 | 88.12 | 1337.33 | 117.17 | 15.18× | 1.33× |
| 32000 | 20 | 4.04 | 76.21 | 19.71 | 18.86× | 4.88× |
| 32000 | 1000 | 113.92 | 2057.17 | 70.42 | 18.06× | 0.62× |
| 44100 | 20 | 7.38 | 124.00 | 52.58 | 16.80× | 7.12× |
| 44100 | 1000 | 160.54 | 3092.96 | 155.71 | 19.27× | 0.97× |
| 48000 | 20 | 5.92 | 112.79 | 20.38 | 19.05× | 3.44× |
| 48000 | 1000 | 171.67 | 3445.88 | 114.96 | 20.07× | 0.67× |
| 64000 | 20 | 7.58 | 153.12 | 24.50 | 20.20× | 3.23× |
| 64000 | 1000 | 223.25 | 4812.04 | 121.58 | 21.55× | 0.54× |
| 88200 | 20 | 19.50 | 237.25 | 78.67 | 12.17× | 4.03× |
| 88200 | 1000 | 314.12 | 7006.71 | 244.75 | 22.31× | 0.78× |
| 96000 | 20 | 11.58 | 237.42 | 39.92 | 20.50× | 3.45× |
| 96000 | 1000 | 332.38 | 7552.58 | 189.21 | 22.72× | 0.57× |
| 192000 | 20 | 22.92 | 486.96 | 57.62 | 21.25× | 2.51× |
| 192000 | 1000 | 663.21 | 15878.38 | 359.62 | 23.94× | 0.54× |

## External comparison at a Go worker limit of 12

| Rate Hz | Duration ms | GoAI µs | SciPy µs | soxr HQ µs | vs SciPy | vs soxr |
|---:|---:|---:|---:|---:|---:|---:|
| 8000 | 20 | 2.75 | 43.25 | 17.54 | 15.73× | 6.38× |
| 8000 | 1000 | 46.58 | 837.17 | 44.88 | 17.97× | 0.96× |
| 11025 | 20 | 3.79 | 65.46 | 70.17 | 17.27× | 18.51× |
| 11025 | 1000 | 55.58 | 899.08 | 123.75 | 16.18× | 2.23× |
| 12000 | 20 | 2.00 | 35.29 | 28.12 | 17.64× | 14.06× |
| 12000 | 1000 | 41.67 | 830.29 | 91.96 | 19.93× | 2.21× |
| 22050 | 20 | 5.08 | 65.25 | 49.79 | 12.84× | 9.80× |
| 22050 | 1000 | 52.08 | 1257.08 | 142.33 | 24.14× | 2.73× |
| 24000 | 20 | 3.12 | 48.42 | 17.79 | 15.52× | 5.70× |
| 24000 | 1000 | 53.42 | 1322.79 | 105.96 | 24.76× | 1.98× |
| 32000 | 20 | 4.00 | 72.29 | 16.79 | 18.07× | 4.20× |
| 32000 | 1000 | 57.54 | 2033.88 | 64.83 | 35.35× | 1.13× |
| 44100 | 20 | 7.38 | 119.62 | 51.25 | 16.21× | 6.94× |
| 44100 | 1000 | 73.12 | 2992.42 | 151.21 | 40.92× | 2.07× |
| 48000 | 20 | 5.92 | 113.79 | 20.21 | 19.22× | 3.41× |
| 48000 | 1000 | 72.21 | 3288.92 | 110.50 | 45.55× | 1.53× |
| 64000 | 20 | 7.71 | 148.54 | 24.62 | 19.27× | 3.19× |
| 64000 | 1000 | 95.83 | 4820.33 | 115.92 | 50.30× | 1.21× |
| 88200 | 20 | 19.12 | 236.54 | 73.67 | 12.37× | 3.85× |
| 88200 | 1000 | 121.38 | 7002.88 | 240.67 | 57.69× | 1.98× |
| 96000 | 20 | 11.58 | 226.21 | 39.33 | 19.53× | 3.40× |
| 96000 | 1000 | 122.04 | 7553.92 | 193.96 | 61.90× | 1.59× |
| 192000 | 20 | 23.04 | 508.42 | 57.92 | 22.07× | 2.51× |
| 192000 | 1000 | 192.75 | 15960.71 | 354.29 | 82.81× | 1.84× |

## Longer native checks

Five interleaved 500 ms samples per build at a 12-worker limit.

| Fixture | Old µs | New µs | Ratio |
|---|---:|---:|---:|
| 8000Hz/1000ms | 54.2570 | 42.0480 | 1.29× |
| 16000Hz/1000ms | 0.6358 | 0.6301 | 1.01× |
| 44100Hz/1000ms | 147.2760 | 71.4230 | 2.06× |
| 48000Hz/1000ms | 98.4010 | 72.6490 | 1.35× |
| 44101Hz/1000ms | 460.4970 | 230.8910 | 1.99× |

## Reproduction

Run at the repository root with SciPy, NumPy and soxr installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 6c1f109b6
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./audio -o "$tmp/before$tag.test")
 go test -tags "$tag" ./audio -run Resample
done
for tag in '' purego;do
 go test -tags "$tag" -c ./audio -o $tmp/after$tag.test
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w SIGNAL_COMPARE_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestSignalCompare$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkResample(Cold)?$' -test.benchmem -test.benchtime=120ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 for rep in 1 2 3;do
  GOMAXPROCS=$w VECLIB_MAXIMUM_THREADS=$w python3 -B internal/benchcompare/signal_compare.py --resample-only
 done >$tmp/external-$w.txt
done
for phase in after before before after after before before after after before;do
 echo "$phase"
 GOMAXPROCS=12 $tmp/$phase.test -test.run '^$' -test.bench '^BenchmarkResample$/(8000Hz|16000Hz|44100Hz|44101Hz)/1000ms' -test.benchmem -test.benchtime=500ms
done >$tmp/recheck.txt
git worktree remove "$tmp/base"
```
