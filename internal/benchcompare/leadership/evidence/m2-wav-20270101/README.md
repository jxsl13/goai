# WAV decoding and downmixing on Apple M2 Pro

Go 1.27.5 darwin/arm64, NumPy 2.5.1, SciPy 1.18.0 and soxr 1.2.0.
The [fixtures](../../../../../audio/wav_workload_test.go) use seeded
synthetic sample bytes or uniform float32 data. All measurements include
reading a RIFF header from memory, downmixing to mono and converting
to 16 kHz. Generation and file I/O are excluded.

The mono and stereo cases contain one second at 16 kHz. The format
prefixes specify unsigned 8-bit, signed 16-, 24- or 32-bit, or IEEE
float32 samples. Other cases follow the table.

| Case | Encoding | Channels | Source rate | Input frames |
|---|---|---:|---:|---:|
| surround | signed 24-bit | 6 | 16000 | 16000 |
| short | signed 24-bit | 2 | 16000 | 321 |
| long | signed 24-bit | 2 | 16000 | 480000 |
| capture | signed 16-bit | 2 | 48000 | 48000 |
| studio | signed 24-bit | 2 | 48000 | 48000 |
| music | float32 | 2 | 44100 | 44100 |

## Paired timings

The decoder selects a conversion loop once per clip for mono and
stereo data. ARM64 vector paths handle whole blocks, then portable
code handles remaining frames. Integer inputs are finite by construction.
Floating inputs and resampled outputs retain finite checks. For 4096 to
65536 input frames requiring resampling, a call can borrow a 256 KiB
mono workspace. Its active portion is cleared on release.

Native times and allocated bytes per call are medians over three
interleaved 120 ms samples per build. Ratios divide the median at
23b010f6f by the new median using the original DecodeWAV API.
The reuse columns time DecodeWAVInto with sufficient capacity
allocated before timing. The 12-worker controls only cover resampling.
Pool misses can increase allocations and timing.

- Native [one](paired-1.txt) and [twelve](paired-12.txt) workers,
  [reuse one](reuse-1.txt) and [reuse twelve](reuse-12.txt)
- Portable [one](pairedpurego-1.txt) and [twelve](pairedpurego-12.txt)
  workers, [reuse one](reusepurego-1.txt) and [reuse twelve](reusepurego-12.txt)

| Case | Workers | Before µs | After µs | Speedup | Portable speedup | Reuse µs | Old B/op | New B/op | Reuse B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| u8mono | 1 | 28.767 | 4.611 | 6.24× | 2.39× | 1.135 | 65536 | 65536 | 0 |
| u8stereo | 1 | 53.448 | 4.767 | 11.21× | 2.54× | 1.346 | 65536 | 65536 | 0 |
| s16mono | 1 | 4.950 | 4.633 | 1.07× | 0.98× | 0.947 | 65536 | 65536 | 0 |
| s16stereo | 1 | 5.974 | 4.565 | 1.31× | 0.99× | 1.020 | 65536 | 65536 | 0 |
| s24mono | 1 | 46.395 | 4.581 | 10.13× | 2.11× | 1.126 | 65536 | 65536 | 0 |
| s24stereo | 1 | 84.576 | 7.025 | 12.04× | 1.99× | 2.500 | 65536 | 65536 | 0 |
| s32mono | 1 | 40.158 | 4.762 | 8.43× | 1.76× | 1.346 | 65536 | 65536 | 0 |
| s32stereo | 1 | 76.314 | 7.373 | 10.35× | 2.43× | 3.791 | 65536 | 65536 | 0 |
| floatmono | 1 | 29.766 | 5.400 | 5.51× | 1.08× | 1.840 | 65536 | 65536 | 0 |
| floatstereo | 1 | 50.238 | 8.073 | 6.22× | 1.64× | 8.912 | 65536 | 65536 | 0 |
| surround | 1 | 208.629 | 14.796 | 14.10× | 3.30× | 11.945 | 65536 | 65536 | 0 |
| short | 1 | 1.749 | 0.182 | 9.62× | 1.91× | 0.088 | 1408 | 1408 | 0 |
| long | 1 | 2471.825 | 150.253 | 16.45× | 1.98× | 95.181 | 1925120 | 1925120 | 0 |
| capture | 1 | 187.226 | 170.618 | 1.10× | 1.10× | 206.044 | 262232 | 65939 | 64 |
| studio | 1 | 449.870 | 173.824 | 2.59× | 1.27× | 175.922 | 262208 | 65603 | 64 |
| music | 1 | 299.583 | 178.841 | 1.68× | 1.12× | 170.181 | 246911 | 66549 | 64 |
| capture | 12 | 547.402 | 501.032 | 1.09× | 1.05× | 506.033 | 262333 | 66411 | 734 |
| studio | 12 | 1161.873 | 745.344 | 1.56× | 1.58× | 418.553 | 262228 | 66884 | 86 |
| music | 12 | 1782.091 | 682.485 | 2.61× | 1.37× | 335.887 | 251466 | 69597 | 727 |

## External controls

The [driver](../../../wav_compare.py) measures five 100 ms Go samples
and fifteen Python calls after warm-up. SciPy wavfile.read receives
a BytesIO stream. NumPy averages channels in float64 and produces
float32 output. Resampling cases use SciPy upfirdn with a precomputed
equivalent filter and also measure soxr HQ after the same decode.
The latter uses different filters. The ratio divides the fastest
external time by the allocating GoAI time. See the [one-worker](compare-1.csv)
and [twelve-worker](compare-12.csv) files for errors.

GOMAXPROCS controls Go workers. OMP_NUM_THREADS, VECLIB_MAXIMUM_THREADS
and threadpoolctl limit native thread pools. These limits do not force
parallelism in SciPy or soxr.

| Case | Workers | GoAI µs | Reuse µs | SciPy µs | SciPy read + soxr µs | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| capture | 1 | 194.516 | 173.124 | 3796.584 | 457.292 | 2.35× |
| floatmono | 1 | 14.308 | 1.865 | 11.542 |  | 0.81× |
| floatstereo | 1 | 19.360 | 4.847 | 112.667 |  | 5.82× |
| long | 1 | 237.107 | 77.912 | 7598.958 |  | 32.05× |
| music | 1 | 213.344 | 174.262 | 3495.625 | 489.625 | 2.30× |
| s16mono | 1 | 63.813 | 0.874 | 12.208 |  | 0.19× |
| s16stereo | 1 | 29.369 | 0.910 | 116.417 |  | 3.96× |
| s24mono | 1 | 44.961 | 1.077 | 84.750 |  | 1.88× |
| s24stereo | 1 | 41.320 | 2.567 | 276.375 |  | 6.69× |
| s32mono | 1 | 15.884 | 1.274 | 13.416 |  | 0.84× |
| s32stereo | 1 | 19.917 | 3.768 | 116.709 |  | 5.86× |
| short | 1 | 0.289 | 0.069 | 13.791 |  | 47.79× |
| studio | 1 | 217.796 | 177.438 | 4278.667 | 888.416 | 4.08× |
| surround | 1 | 25.750 | 11.429 | 571.084 |  | 22.18× |
| u8mono | 1 | 18.398 | 0.980 | 13.542 |  | 0.74× |
| u8stereo | 1 | 65.338 | 1.283 | 119.500 |  | 1.83× |
| capture | 12 | 172.922 | 167.330 | 3779.000 | 453.375 | 2.62× |
| music | 12 | 116.111 | 166.969 | 3467.334 | 476.917 | 4.11× |
| studio | 12 | 176.372 | 187.153 | 4240.917 | 914.084 | 5.18× |

## Repeat measurements

The initial external run showed unusually high times for several
allocating calls, including 63.81 µs for 16-bit mono versus 4.63 µs
in the paired run. The [serial repeat](repeat-external-1.csv) measured
5.54 µs. With [twelve workers](repeat-external-12.csv), stereo 48 kHz
24-bit conversion took 89.49 µs on repeat. Both runs are included.
Timings can vary with machine load and garbage collection.

Longer paired medians use five interleaved 350 ms samples per build.
See [16 kHz](repeat.txt) and [resampling](repeat-12.txt) logs.

| Case | Workers | Before µs | After µs | Speedup |
|---|---:|---:|---:|---:|
| s16mono | 1 | 5.001 | 5.076 | 0.99× |
| s16stereo | 1 | 5.606 | 5.060 | 1.11× |
| surround | 1 | 204.460 | 16.013 | 12.77× |
| long | 1 | 2520.975 | 164.618 | 15.31× |
| capture | 12 | 96.920 | 85.520 | 1.13× |
| studio | 12 | 335.972 | 89.592 | 3.75× |
| music | 12 | 216.205 | 92.400 | 2.34× |

## Checks and tradeoffs

All sixteen WAV outputs matched 23b010f6f byte for byte at both worker
limits in native and pure Go builds. Maximum absolute error against
the equivalent SciPy pipeline was zero. The soxr HQ output differed
by up to 0.066 on these synthetic samples. Separate tests cover
unaligned data, extrema, negative zero, partial vector groups, invalid
floats, undersized buffers and concurrent resampling.

In the longer serial comparison 16-bit mono took 1.5% longer and
16-bit stereo improved 11%. The 30-second stereo clip took 165 µs
versus 7514 µs for the SciPy pipeline in the external repeat. The
reuse measurements reported zero allocated bytes on all 16 kHz
fixtures. Inputs requiring rate conversion still use intermediate
storage and can allocate.

## Reproduction

Run in Bash at repository root with SciPy, NumPy, soxr and threadpoolctl installed.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 23b010f6f
cp audio/wav_workload_test.go "$tmp/base/audio/"
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./audio -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./audio -o "$tmp/after$tag.test"
 for w in 1 12;do
  pattern='^BenchmarkDecodeWAV$'
  if [ "$w" = 12 ];then pattern='^BenchmarkDecodeWAV$/(capture|studio|music)$';fi
  for phase in before after;do
   GOMAXPROCS=$w GOAI_WAV_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportDecodeWAV$'
  done
  diff -qr "$tmp/before" "$tmp/after"
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench "$pattern" -test.benchmem -test.benchtime=120ms
  done >$tmp/paired$tag-$w.txt
  GOMAXPROCS=$w $tmp/after$tag.test -test.run '^$' -test.bench "${pattern/WAV/WAVInto}" -test.benchmem -test.benchtime=120ms -test.count=3 >$tmp/reuse$tag-$w.txt
 done
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w OMP_NUM_THREADS=$w python3 internal/benchcompare/wav_compare.py "$tmp/after.test" --workers "$w" >$tmp/compare-$w.csv
done
for phase in before after after before before after after before before after;do
 echo "$phase"
 GOMAXPROCS=1 $tmp/$phase.test -test.run '^$' -test.bench '^BenchmarkDecodeWAV$/(s16mono|s16stereo|surround|long)$' -test.benchtime 350ms -test.benchmem
done >$tmp/repeat.txt
for phase in before after after before before after after before before after;do
 echo "$phase"
 GOMAXPROCS=12 $tmp/$phase.test -test.run '^$' -test.bench '^BenchmarkDecodeWAV$/(capture|studio|music)$' -test.benchtime 350ms -test.benchmem
done >$tmp/repeat-12.txt
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w OMP_NUM_THREADS=$w python3 internal/benchcompare/wav_compare.py "$tmp/after.test" --workers "$w" >$tmp/repeat-external-$w.csv
done
rm "$tmp/base/audio/wav_workload_test.go"
git worktree remove "$tmp/base"
```
