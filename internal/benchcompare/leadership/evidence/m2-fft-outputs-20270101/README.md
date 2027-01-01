# Reusable outputs for real image FFTs

Apple M2 Pro, Go 1.27.5 darwin/arm64, SciPy 1.18.0 and NumPy 2.5.1.
[Workload definitions](../../../../../ops/realfft_workload_test.go)
and [API examples](../../../../../ops/realfft_into_test.go).

## Implementation

RFFT2Into and IRFFT2Into dispatch through backend.ExecuteInto. The
CPU kernels validate a contiguous, offset-zero destination with
the expected shape, dtype and device kind. An overlapping input is
copied before the transform, including when separate tensor wrappers
share backing memory. Other backends can still use the existing
allocate-and-copy fallback.

For eligible ARM64 float32 images both directions now use the output
as intermediate storage. An inverse row needs just the real part of
the DC and Nyquist bins after the column pass. The worker responsible
for DC also writes the Nyquist real part into the redundant imaginary
slot. The row kernel consumes both values before overwriting that row.
This removes a separate frame-sized scratch buffer, previously cached
up to 16 MiB.

The generic complex128 implementation can reuse one additional scratch
size class for 1080p. Its idle plane cache retains less than 32 MiB in
total, up from 16 MiB. The generic worker cache keeps up to 16
idle buffers per size class, under 2 MiB
in total, across garbage collections. Concurrent requests use
independent buffers and can allocate additional scratch under contention.
Worker scratch and dispatch can still allocate.

## Paired Go measurements

The benchmark uses a fixed CPU context and prebuilt argument lists
to measure backend execution. Allocate is the new ordinary Execute
time. Prior and new Into measure ExecuteInto with a reusable destination
at 56fc48d98 and this revision respectively. The ratio divides the
prior Into time by the new Into time. All times are medians in
microseconds from three interleaved samples targeting 120 ms.
The last two columns report allocation traffic per call for Into,
excluding the caller-owned buffers and retained scratch. The table
shows native results. The raw logs also include portable builds.

| Case | Direction | Workers | Allocate µs | Prior Into µs | New Into µs | Ratio | Prior B/op | New B/op |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| patch | forward | 1 | 207.2 | 211.4 | 196.2 | 1.08× | 221778 | 320 |
| patch | forward | 12 | 95.3 | 106.6 | 73.2 | 1.46× | 225283 | 3296 |
| patch | inverse | 1 | 225.2 | 231.5 | 215.2 | 1.08× | 205361 | 288 |
| patch | inverse | 12 | 101.3 | 111.1 | 78.4 | 1.42× | 209209 | 2944 |
| photo | forward | 1 | 548.7 | 568.5 | 510.1 | 1.11× | 1237714 | 392 |
| photo | forward | 12 | 245.7 | 270.2 | 179.4 | 1.51× | 1269502 | 508 |
| photo | inverse | 1 | 577.5 | 603.8 | 542.3 | 1.11× | 1229501 | 392 |
| photo | inverse | 12 | 242.9 | 270.1 | 171.1 | 1.58× | 1252669 | 456 |
| video | forward | 1 | 1727.2 | 1770.1 | 1649.0 | 1.07× | 3695315 | 393 |
| video | forward | 12 | 528.2 | 577.1 | 423.0 | 1.36× | 3755904 | 905 |
| video | inverse | 1 | 1828.3 | 1954.8 | 1747.9 | 1.12× | 3687101 | 393 |
| video | inverse | 12 | 531.2 | 630.1 | 414.8 | 1.52× | 3727116 | 740 |
| fullhd | forward | 1 | 4324.2 | 4483.1 | 4192.9 | 1.07× | 8307414 | 396 |
| fullhd | forward | 12 | 1002.6 | 1183.6 | 863.6 | 1.37× | 8323516 | 435 |
| fullhd | inverse | 1 | 4511.4 | 4955.7 | 4324.1 | 1.15× | 8299207 | 396 |
| fullhd | inverse | 12 | 1008.7 | 1313.2 | 832.6 | 1.58× | 8323537 | 435 |
| square | forward | 1 | 452.2 | 453.7 | 416.9 | 1.09× | 1057467 | 392 |
| square | forward | 12 | 227.4 | 220.0 | 163.1 | 1.35× | 1068105 | 496 |
| square | inverse | 1 | 480.2 | 498.9 | 447.3 | 1.12× | 1049259 | 392 |
| square | inverse | 12 | 223.6 | 231.0 | 159.3 | 1.45× | 1059263 | 502 |
| odd | forward | 1 | 301.1 | 292.7 | 273.8 | 1.07× | 492179 | 384 |
| odd | forward | 12 | 167.5 | 159.3 | 125.2 | 1.27× | 497636 | 416 |
| odd | inverse | 1 | 304.7 | 297.8 | 280.2 | 1.06× | 492147 | 368 |
| odd | inverse | 12 | 166.9 | 161.1 | 124.7 | 1.29× | 497946 | 400 |
| prime | forward | 1 | 320.4 | 315.1 | 305.0 | 1.03× | 262734 | 320 |
| prime | forward | 12 | 153.3 | 149.7 | 124.7 | 1.20× | 265981 | 352 |
| prime | inverse | 1 | 332.9 | 328.1 | 318.2 | 1.03× | 262686 | 288 |
| prime | inverse | 12 | 155.3 | 149.6 | 127.3 | 1.18× | 265717 | 320 |
| power | forward | 1 | 207.6 | 213.3 | 189.7 | 1.12× | 533137 | 384 |
| power | forward | 12 | 133.9 | 134.8 | 99.4 | 1.36× | 541114 | 416 |
| power | inverse | 1 | 243.4 | 243.5 | 225.5 | 1.08× | 524913 | 368 |
| power | inverse | 12 | 148.3 | 150.2 | 113.3 | 1.33× | 532513 | 400 |

## External comparisons

The [driver](../../../fft_compare.py) measures native GoAI again over
three 100 ms samples. The reuse columns divide NumPy FFT time using
a preallocated output by GoAI Into time. The allocating columns
divide SciPy time by ordinary GoAI Execute time. Ratios above one
favor GoAI. Python times are medians of three calls after warm-up.
Worker settings limit GOMAXPROCS, SciPy FFT workers and native thread
pools. NumPy's FFT API has no explicit worker argument, so the
twelve-worker reuse results can reflect different parallelism.

| Case | Direction | Reuse 1 | Allocate 1 | Reuse 12 | Allocate 12 |
|---|---|---:|---:|---:|---:|

| fullhd | forward | 2.15× | 0.82× | 10.39× | 0.80× |
| fullhd | inverse | 1.16× | 1.11× | 5.93× | 1.00× |
| odd | forward | 0.53× | 0.49× | 1.14× | 1.06× |
| odd | inverse | 0.67× | 0.62× | 1.48× | 1.15× |
| patch | forward | 1.22× | 0.43× | 3.36× | 1.07× |
| patch | inverse | 0.79× | 0.51× | 2.19× | 1.15× |
| photo | forward | 1.85× | 0.76× | 5.30× | 0.91× |
| photo | inverse | 1.12× | 1.07× | 3.58× | 0.93× |
| power | forward | 0.75× | 0.63× | 1.46× | 1.11× |
| power | inverse | 0.83× | 0.73× | 1.64× | 0.89× |
| prime | forward | 1.53× | 1.44× | 3.73× | 3.00× |
| prime | inverse | 1.51× | 1.47× | 3.80× | 3.17× |
| square | forward | 1.89× | 0.73× | 4.81× | 0.93× |
| square | inverse | 1.23× | 1.10× | 3.47× | 0.98× |
| video | forward | 2.01× | 0.80× | 7.91× | 0.78× |
| video | inverse | 1.16× | 1.12× | 4.83× | 0.97× |

## Results and limitations

On native ARM64 with twelve workers, reusable 1080p forward transforms
fell from 1184 to 864 µs and inverse from 1313 to 833 µs. Median
allocation traffic dropped from 8.32 MB to 435 bytes per call in
both directions. The output buffer itself still needs about 8.3 MB.

Allocation-based transforms did not improve uniformly. The short
twelve-worker runs showed up to a 16% slowdown on square, odd, prime
and power controls. An [isolated repeat](io-check.txt) measuring
only ordinary Execute at 240 ms per sample with six samples per build
showed smaller slowdowns of 1.4% to 3.3% on those cases.

With one worker native GoAI Into led NumPy out on 11 of 16 operations.
NumPy was faster on both odd and power transforms and patch inverse.
SciPy led allocating GoAI on both 720p directions at twelve workers.
All 64 GoAI output comparisons matched baseline bytes, and all passed
the NumPy and SciPy checks. Maximum relative L2 errors against the
Python implementations were below 2.45e-7 for float32 and 1e-15 for
float64.

## Correctness

The [tests](../../../../../ops/realfft_into_test.go) cover float32
and float64 inputs, empty batches, odd and even widths, all three
normalizations, repeated destinations, partially overlapping slices
wrapped independently, shared views, noncontiguous inputs, invalid
destinations, concurrent calls, fallback and recording. They also
exercise the ARM64 range fallback with overlapping input and output.

The driver compares output bytes to the old copying route and checks
results independently against both NumPy and SciPy. It limits relative
L2 error and maximum absolute error relative to the largest reference
magnitude to 1e-5 for float32 and 1e-12 for float64.

| Build | Workers | Go samples | External timing and errors |
|---|---:|---|---|
| Native | 1 | [log](io-1.txt) | [CSV](io-1.csv) |
| Native | 12 | [log](io-12.txt) | [CSV](io-12.csv) |
| Pure Go | 1 | [log](iopurego-1.txt) | [CSV](iopurego-1.csv) |
| Pure Go | 12 | [log](iopurego-12.txt) | [CSV](iopurego-12.csv) |

## Reproduction

Run from the repository root with the Python dependencies above.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 56fc48d98
cp ops/realfft_workload_test.go "$tmp/base/ops/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./ops -o "$tmp/old$tag.test")
  go test -tags="$tag" -c ./ops -o "$tmp/new$tag.test"
  (cd ops && "$tmp/new$tag.test" -test.run FFT)
  for p in 1 12; do
    for phase in old new new old old new; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^BenchmarkFFTOutputs$' -test.benchmem -test.benchtime 120ms
    done > "$tmp/io$tag-$p.txt"
    VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/fft_compare.py \
      "$tmp/new$tag.test" --base "$tmp/old$tag.test" --outputs \
      --workers "$p" --rounds 3 > "$tmp/io$tag-$p.csv"
  done
done
for phase in old new new old old new new old old new new old; do
  echo "$phase"
  GOMAXPROCS=12 "$tmp/$phase.test" -test.run '^$' \
    -test.bench '^BenchmarkFFTOutputs$/(odd|square|power|prime)/.*/execute$' \
    -test.benchmem -test.benchtime 240ms
done > "$tmp/io-check.txt"
rm "$tmp/base/ops/realfft_workload_test.go"
git worktree remove "$tmp/base"
```
