# Four-frame log-mel extraction on Apple M2 Pro

Go 1.27.5 darwin/arm64, Transformers 5.14.1, PyTorch 2.12.1 and NumPy
2.5.1. Timings cover extraction from 16 kHz mono samples through the
normalized float32 tensor. All inputs are synthetic.

The native ARM64 path processes two frequencies per radix-five
butterfly, uses one vector per complex pair for the eight-point
transforms and packs power from both ends of the spectrum. All builds
reuse filter weights across four consecutive interior windows. With
a known local peak, energy sufficiently far below the corresponding
clipping floor can skip the logarithm. A higher global peak can only
raise that floor.

Short and full are one and thirty seconds of a sweep mixed with tones.
Padded extends three seconds with zeros to thirty. Gaps alternates
signal and silence for eight seconds plus 91 samples. Silent contains
thirty seconds of zeros. The broadband cases use a deterministic
waveform with an optional padded tail. Bursts switches between this
waveform, quiet background and silence every 3011 samples for twelve
seconds plus 113 samples. The suffix gives the number of bands.
The broadband padded benchmark uses 128 bands.

## Paired Go measurements

The times are native 12-worker medians. Ratios divide the median from
c23ec1233 by the new median at matching worker limits and build tags.
Each log has three samples per build in alternating order with 150 ms
targets. Small timing differences on a shared machine can reflect
system load. The pure-Go build uses the scalar FFT. Both paths use
the same filter batching and clipping logic.

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 |
|---|---:|---:|---:|---:|---:|---:|
| broadband 1s/128 | 80.3 | 65.1 | 1.41× | 1.23× | 1.05× | 1.07× |
| broadband 1s/80 | 72.4 | 58.1 | 1.48× | 1.25× | 1.02× | 1.06× |
| broadband 30s/128 | 1126.7 | 894.3 | 1.39× | 1.26× | 1.09× | 1.09× |
| broadband 30s/80 | 976.5 | 748.7 | 1.48× | 1.30× | 1.08× | 1.04× |
| broadband padded | 317.0 | 251.3 | 1.54× | 1.26× | 1.22× | 1.15× |
| bursts128 | 447.7 | 347.3 | 1.51× | 1.29× | 1.19× | 1.07× |
| bursts80 | 385.3 | 285.8 | 1.53× | 1.35× | 1.14× | 1.08× |
| full128 | 1066.2 | 736.8 | 1.67× | 1.45× | 1.19× | 1.15× |
| full80 | 935.3 | 646.3 | 1.64× | 1.45× | 1.14× | 1.10× |
| gaps128 | 256.8 | 197.8 | 1.55× | 1.30× | 1.15× | 1.10× |
| gaps80 | 219.4 | 166.1 | 1.53× | 1.32× | 1.12× | 1.13× |
| padded128 | 301.9 | 237.1 | 1.70× | 1.27× | 1.28× | 1.18× |
| padded80 | 254.2 | 207.4 | 1.67× | 1.23× | 1.22× | 1.13× |
| short128 | 77.0 | 61.6 | 1.64× | 1.25× | 1.17× | 1.07× |
| short80 | 70.5 | 55.2 | 1.63× | 1.28× | 1.16× | 1.07× |
| silent128 | 150.0 | 110.7 | 1.96× | 1.35× | 1.43× | 1.16× |
| silent80 | 113.2 | 93.4 | 1.69× | 1.21× | 1.27× | 1.11× |

## Hugging Face comparison

The comparison calls the CPU filter-bank routines in WhisperFeatureExtractor
on an identical batch of one float32 mono clip. It excludes file I/O,
input generation and extractor construction. Go uses a 150 ms benchmark
target per sample. Python times one full extraction per sample after warmup.
The CSV files record five-sample medians in nanoseconds and errors against
GoAI. The table gives microseconds and the faster reference divided by Go time.
GOMAXPROCS, PyTorch and native thread pool limits match the worker column.
Actual scheduling can vary. These runs are independent of the paired logs.

| Case | Workers | GoAI | Torch | NumPy | Ratio |
|---|---:|---:|---:|---:|---:|
| bursts128 | 1 | 1123.0 | 1620.2 | 7242.0 | 1.44× |
| bursts80 | 1 | 967.6 | 1504.6 | 6932.3 | 1.56× |
| full128 | 1 | 3113.0 | 4219.7 | 18707.0 | 1.36× |
| full80 | 1 | 2818.8 | 3683.1 | 17624.2 | 1.31× |
| gaps128 | 1 | 561.2 | 1117.0 | 4860.2 | 1.99× |
| gaps80 | 1 | 498.3 | 1011.5 | 4817.2 | 2.03× |
| padded128 | 1 | 411.4 | 4062.7 | 18890.8 | 9.88× |
| padded80 | 1 | 358.5 | 3690.2 | 18325.8 | 10.29× |
| short128 | 1 | 104.9 | 204.2 | 651.5 | 1.95× |
| short80 | 1 | 95.4 | 185.8 | 624.8 | 1.95× |
| silent128 | 1 | 97.8 | 4044.2 | 18577.7 | 41.36× |
| silent80 | 1 | 84.3 | 3673.1 | 17815.8 | 43.56× |
| bursts128 | 12 | 347.1 | 1311.8 | 7266.7 | 3.78× |
| bursts80 | 12 | 296.8 | 1251.0 | 6858.1 | 4.22× |
| full128 | 12 | 731.3 | 2314.9 | 17942.8 | 3.17× |
| full80 | 12 | 651.2 | 2173.0 | 17301.4 | 3.34× |
| gaps128 | 12 | 210.3 | 1117.4 | 4784.0 | 5.31× |
| gaps80 | 12 | 175.4 | 1112.8 | 4570.0 | 6.34× |
| padded128 | 12 | 231.2 | 2291.8 | 17924.2 | 9.91× |
| padded80 | 12 | 204.4 | 2129.0 | 17290.8 | 10.42× |
| short128 | 12 | 61.7 | 415.5 | 642.3 | 6.74× |
| short80 | 12 | 55.8 | 371.8 | 616.6 | 6.67× |
| silent128 | 12 | 109.2 | 2323.6 | 17853.2 | 21.27× |
| silent80 | 12 | 90.2 | 2201.9 | 17295.6 | 24.40× |

All 18 exported feature cases matched byte for byte between both Go
revisions in native and pure-Go builds. These include six outputs
from TestSignalCompare and twelve from TestExportMelWorkload.
Full128 stayed at seven heap allocations and 1,540,496 bytes per call
with one worker. Batching uses four power spectra on each worker's
stack, an extra 4,824 bytes of temporary array data per worker.

Maximum absolute differences were at most 1.20e-7 against NumPy and
8.35e-5 against PyTorch. The comparison enforces 1e-5 and 1e-4 absolute
tolerances respectively. The largest ratios involve entirely silent
clips, where GoAI skips all spectral work. The continuous signals and
bursts exercise the transform throughout the recording.

## Reproduction

Run from the repository root with the dependencies listed above.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" c23ec1233
cp audio/mel_workload_test.go "$tmp/base/audio/"
for suffix in '' '-pure'; do
  tag=''
  if [ -n "$suffix" ]; then tag=purego; fi
  (cd "$tmp/base" && go test -tags "$tag" -c ./audio -o "$tmp/before$suffix.test")
  go test -tags "$tag" -c ./audio -o "$tmp/after$suffix.test"
  for phase in before after; do
    dir="$tmp/$phase$suffix"
    mkdir "$dir"
    SIGNAL_COMPARE_DIR="$dir" GOAI_MEL_DIR="$dir" "$dir.test" \
      -test.run 'Test(SignalCompare|ExportMelWorkload)'
    diff -qr "$tmp/before" "$dir"
  done
  for w in 1 12; do
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase$suffix.test" -test.run '^$' \
        -test.bench '^Benchmark(MelWorkload|WhisperLogMel|PaddedMel)$' \
        -test.benchmem -test.benchtime=150ms
    done
  done
done
for w in 1 12; do
  VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/mel_compare.py \
    "$tmp/after.test" --workers "$w"
done
git -C "$tmp/base" restore audio/mel_workload_test.go
git worktree remove "$tmp/base"
```
