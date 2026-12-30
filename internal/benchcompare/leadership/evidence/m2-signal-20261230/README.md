# Speech preprocessing on Apple M2 Pro

Measured on December 30, 2026 with Go 1.27.5, darwin/arm64 and 12 logical
CPUs. The [external comparisons](external.txt) used NumPy 2.5.1, SciPy
1.18.0, soxr 1.2.0 and Transformers 5.14.1 with PyTorch 2.12.1. Each of
three runs used one warm-up followed by 15 timed calls per case. The tables
show medians of the three run medians and medians of the paired speedups.
Each ratio divides the reference time by GoAI time. Values below one favor
the reference. Thread settings were left at defaults. PyTorch reported
eight threads. These short timings can vary with other activity on the Mac.

## Resampling to 16 kHz

GoAI and SciPy use a normalized Blackman-windowed sinc. The SciPy harness
independently constructs the taps and uses upfirdn with a float32 output
conversion and delay compensation. Filter design is outside the SciPy timing.
GoAI reuses its filter bank after warm-up. soxr uses its own HQ filter and
one-shot API, including any per-call setup. The comparison uses the same
float32 samples of a two-tone signal at 440 Hz and 1,900 Hz. The differences
from soxr HQ include boundary and filter response differences.

| Input rate | GoAI 20 ms clip, µs | vs SciPy | vs soxr | GoAI 1 s clip, µs | vs SciPy | vs soxr |
|---|---:|---:|---:|---:|---:|---:|
| 8 kHz | 6.96 | 5.90× | 2.44× | 76.71 | 10.44× | 0.58× |
| 22.05 kHz | 9.83 | 6.77× | 4.91× | 111.33 | 11.09× | 1.34× |
| 44.1 kHz | 18.29 | 6.58× | 2.79× | 168.75 | 17.69× | 0.91× |
| 48 kHz | 11.50 | 9.23× | 1.67× | 95.25 | 34.50× | 1.19× |
| 96 kHz | 21.92 | 10.74× | 1.91× | 164.33 | 43.57× | 1.11× |
| 192 kHz | 39.42 | 12.11× | 1.42× | 264.50 | 56.92× | 1.25× |

The maximum absolute difference from SciPy was below 1e-7 across all
samples. The maximum difference from soxr was 0.00618. A separate Go
test compares float32 bits with the scalar resampler for short clips,
rounded phases, partial blocks, edge padding and output lengths.

## Log-mel features

The waveform uses the deterministic Go fixture. The padded clip contains
three seconds of signal and 27 seconds of zeros. The Transformers default
uses the public extractor on CPU. The NumPy comparison calls its NumPy
feature function directly. The Python program times the feature computation
after constructing the extractor. It checks every output against the NumPy
path with an absolute tolerance of 1e-5. The maximum discrepancy was 1.19e-7.
The default PyTorch path differed by up to 1.18e-5 on the 128-bin 30-second
input, slightly above that tolerance. The RMS difference there was 7.35e-8.

| Clip | Bins | GoAI µs | vs Transformers default | vs Transformers NumPy |
|---|---:|---:|---:|---:|
| 1 s | 80 | 97.25 | 3.53× | 6.42× |
| 1 s | 128 | 114.17 | 2.98× | 5.73× |
| 30 s, padded | 80 | 546.71 | 4.08× | 32.89× |
| 30 s, padded | 128 | 653.67 | 3.49× | 28.24× |
| 30 s | 80 | 1709.21 | 1.34× | 10.85× |
| 30 s | 128 | 2122.54 | 1.12× | 8.91× |

## Go comparisons and cache cost

[Alternating binaries](go-paired.txt) compare the earlier implementation
from f77eec03e with the updated implementation using the same synthetic
benchmark code. Each ran three times with a 100 ms benchmark target.
Median mono and stereo PCM16 decoding times for 16,000 frames fell from
41.33 to 3.99 µs and 69.28 to 4.62 µs respectively. The 44.1 kHz 20 ms
case fell from 514.11 to 10.87 µs with a warm cache.

[Cold runs](go-cold.txt) clear the coefficient cache before each call and
include designing and packing the filter. One second at 44.1 kHz took
315.56 µs cold and 139.20 µs warm in the Go benchmarks. The cache retains
up to eight filter shapes within a 12 MiB coefficient budget. It never
stores input samples. Temporary construction and concurrent calls can
use additional memory.

## Reproduction

Run from the repository root with the Python packages above available.

```sh
go test ./audio ./internal/realfft
go test -race -short ./audio ./internal/realfft
go test -tags purego ./audio ./internal/realfft
GOEXPERIMENT=simd go test ./audio ./internal/realfft
go test ./audio -run '^$' -bench 'Resample|PCM16|WhisperLogMel|PaddedMel' -benchmem -count=3
for i in 1 2 3; do python3 internal/benchcompare/signal_compare.py || exit 1; done
```
