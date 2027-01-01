# Four-lane FFT scratch on ARM64

Apple M2 Pro, Go 1.27.5 darwin/arm64, SciPy 1.18.0 and NumPy 2.5.1.
[Workload definitions](../../../../../ops/realfft_workload_test.go)
and [axis tests](../../../../../internal/realfft/image32_arm64_test.go).

Across the four affected shapes, reusable output sped up by 1.21–1.32×
with one worker and 1.08–1.28× at the twelve-worker setting. All 32
outputs matched the prior build byte for byte. The largest float32
relative L2 error against either external reference was below 2.45e-7.
With allocation included, SciPy still led on the twelve-worker photo,
square and video forward transforms. Small differences near parity
can vary with scheduling and garbage collection.

## Layout

The first radix-four pass groups four real values followed by four
imaginary values. The plan stores rotation coefficients in that same
order. Later stages can load these vectors directly and leave them
in this layout until the last stage restores alternating real and
imaginary values. The arithmetic order, output format and storage
sizes stay the same. This applies to square, photo, video
and fullhd on native ARM64. The small patch batch and
float64 cases serve as controls.

## Paired Go measurements

As in the [output reuse comparison](../m2-fft-outputs-20270101/README.md),
the CPU context and argument lists are prepared before timing. Execute
allocates the result. Into supplies an existing destination. Prior is
855b3f48b. Times are native microseconds, medians of three interleaved
samples targeting 120 ms each. Ratios divide prior by new. The final
two columns report Into allocation traffic excluding retained scratch
and the caller's buffers.

| Case | Direction | Workers | Prior Execute | New Execute | Ratio | Prior Into | New Into | Ratio | Prior B/op | New B/op |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| patch | forward | 1 | 202.1 | 200.7 | 1.01× | 190.9 | 191.1 | 1.00× | 320 | 320 |
| patch | forward | 12 | 95.0 | 96.1 | 0.99× | 73.0 | 73.2 | 1.00× | 3296 | 3296 |
| patch | inverse | 1 | 218.9 | 227.8 | 0.96× | 209.3 | 218.2 | 0.96× | 288 | 288 |
| patch | inverse | 12 | 99.4 | 100.1 | 0.99× | 77.4 | 78.3 | 0.99× | 2944 | 2944 |
| photo | forward | 1 | 535.1 | 443.5 | 1.21× | 497.6 | 404.5 | 1.23× | 388 | 388 |
| photo | forward | 12 | 236.6 | 215.2 | 1.10× | 149.2 | 129.6 | 1.15× | 674 | 577 |
| photo | inverse | 1 | 565.1 | 479.8 | 1.18× | 528.4 | 436.7 | 1.21× | 388 | 388 |
| photo | inverse | 12 | 228.6 | 203.6 | 1.12× | 146.6 | 116.7 | 1.26× | 657 | 636 |
| video | forward | 1 | 1668.3 | 1362.8 | 1.22× | 1605.5 | 1288.6 | 1.25× | 389 | 389 |
| video | forward | 12 | 481.1 | 444.0 | 1.08× | 377.4 | 326.3 | 1.16× | 892 | 580 |
| video | inverse | 1 | 1804.5 | 1443.8 | 1.25× | 1703.2 | 1326.2 | 1.28× | 389 | 389 |
| video | inverse | 12 | 508.6 | 429.7 | 1.18× | 415.1 | 325.4 | 1.28× | 867 | 897 |
| fullhd | forward | 1 | 4216.6 | 3288.6 | 1.28× | 4074.0 | 3162.2 | 1.29× | 392 | 391 |
| fullhd | forward | 12 | 841.6 | 770.0 | 1.09× | 706.6 | 639.1 | 1.11× | 584 | 584 |
| fullhd | inverse | 1 | 4385.5 | 3502.4 | 1.25× | 4209.1 | 3309.3 | 1.27× | 392 | 391 |
| fullhd | inverse | 12 | 848.3 | 776.4 | 1.09× | 710.5 | 613.5 | 1.16× | 584 | 583 |
| square | forward | 1 | 442.5 | 345.5 | 1.28× | 405.2 | 307.9 | 1.32× | 388 | 388 |
| square | forward | 12 | 215.0 | 201.4 | 1.07× | 133.8 | 124.4 | 1.08× | 642 | 634 |
| square | inverse | 1 | 471.1 | 373.7 | 1.26× | 434.6 | 337.2 | 1.29× | 388 | 388 |
| square | inverse | 12 | 203.2 | 182.9 | 1.11× | 120.5 | 96.6 | 1.25× | 616 | 651 |
| odd | forward | 1 | 292.8 | 293.5 | 1.00× | 266.2 | 266.2 | 1.00× | 384 | 384 |
| odd | forward | 12 | 138.6 | 137.3 | 1.01× | 79.1 | 79.4 | 1.00× | 568 | 568 |
| odd | inverse | 1 | 298.6 | 295.7 | 1.01× | 271.8 | 272.0 | 1.00× | 368 | 368 |
| odd | inverse | 12 | 136.8 | 142.2 | 0.96× | 84.4 | 84.8 | 1.00× | 552 | 552 |
| prime | forward | 1 | 314.3 | 311.0 | 1.01× | 298.9 | 296.4 | 1.01× | 320 | 320 |
| prime | forward | 12 | 121.4 | 121.6 | 1.00× | 88.8 | 88.6 | 1.00× | 504 | 504 |
| prime | inverse | 1 | 323.8 | 323.1 | 1.00× | 308.1 | 308.9 | 1.00× | 288 | 288 |
| prime | inverse | 12 | 124.2 | 124.9 | 0.99× | 84.1 | 84.4 | 1.00× | 472 | 472 |
| power | forward | 1 | 206.6 | 201.0 | 1.03× | 184.9 | 184.6 | 1.00× | 384 | 384 |
| power | forward | 12 | 110.6 | 109.9 | 1.01× | 67.8 | 67.8 | 1.00× | 568 | 568 |
| power | inverse | 1 | 235.5 | 236.4 | 1.00× | 219.0 | 219.2 | 1.00× | 368 | 368 |
| power | inverse | 12 | 122.3 | 119.3 | 1.03× | 76.6 | 78.5 | 0.98× | 552 | 552 |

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
| fullhd | forward | 2.76× | 1.04× | 14.09× | 1.03× |
| fullhd | inverse | 1.49× | 1.41× | 8.10× | 1.21× |
| odd | forward | 0.53× | 0.50× | 1.88× | 1.22× |
| odd | inverse | 0.67× | 0.62× | 2.19× | 1.35× |
| patch | forward | 1.22× | 0.44× | 3.36× | 1.06× |
| patch | inverse | 0.78× | 0.51× | 2.19× | 1.16× |
| photo | forward | 2.35× | 0.95× | 7.19× | 0.95× |
| photo | inverse | 1.41× | 1.31× | 5.24× | 1.15× |
| power | forward | 0.74× | 0.63× | 2.18× | 1.12× |
| power | inverse | 0.82× | 0.73× | 2.43× | 1.09× |
| prime | forward | 1.53× | 1.44× | 5.28× | 3.56× |
| prime | inverse | 1.51× | 1.46× | 5.70× | 3.74× |
| square | forward | 2.48× | 0.94× | 6.49× | 0.99× |
| square | inverse | 1.61× | 1.42× | 5.58× | 1.18× |
| video | forward | 2.63× | 1.04× | 10.17× | 0.93× |
| video | inverse | 1.49× | 1.43× | 6.42× | 1.07× |

## Verification

TestImage32Axes compares every supported length through 2048 against
the complex128 transform with unaligned scratch and guard values.
This covers all four possible final radices.

The external driver compares against the previous build and against
NumPy and SciPy independently. Both relative L2 error and maximum
absolute error relative to the largest reference magnitude must
stay below 1e-5 for float32 and 1e-12 for float64.

| Build | Workers | Go samples | External timing and errors |
|---|---:|---|---|
| Native | 1 | [log](vf-p1.txt) | [CSV](vf-p1.csv) |
| Native | 12 | [log](vf-p12.txt) | [CSV](vf-p12.csv) |

## Reproduction

Run from the repository root with the Python dependencies above.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 855b3f48b
(cd "$tmp/base" && go test -c ./ops -o "$tmp/base.test")
go test -c ./ops -o "$tmp/new.test"
(cd ops && "$tmp/new.test" -test.run FFT)
for p in 1 12; do
  for phase in base new new base base new; do
    echo "$phase"
    GOMAXPROCS=$p "$tmp/$phase.test" -test.run '^$' \
      -test.bench '^BenchmarkFFTOutputs$' -test.benchmem -test.benchtime 120ms
  done > "$tmp/vf-p$p.txt"
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/fft_compare.py \
    "$tmp/new.test" --base "$tmp/base.test" --outputs \
    --workers "$p" --rounds 3 > "$tmp/vf-p$p.csv"
done
git worktree remove "$tmp/base"
```
