# ARM64 real FFTs for patches and image crops

Apple M2 Pro, Go 1.27.5 darwin/arm64, SciPy 1.18.0, NumPy 2.5.1.
[Workload definitions](../../../../../ops/realfft_workload_test.go)
and [axis tests](../../../../../internal/realfft/image32_arm64_test.go).

For the five targeted shapes, one-worker transforms with reusable
output improved 1.89–2.75× over the prior revision. With twelve
workers they improved 1.18–2.26×. On the 28×28 patch batch, ordinary
one-worker allocation was near parity with SciPy for the forward
transform and 1.31× faster for the inverse. The largest relative L2
error across all float32 comparisons was below 2.45e-7. The 14 control
outputs per worker setting were byte-identical to the prior build.

## Layout

The new radix-seven kernel rotates four lanes together and combines
three mirror pairs. Only the last stage interleaves real and imaginary
values. The 224 and 448 pixel square images use this kernel in the
existing large-image path. These cases exercise both intermediate
and final radix-seven passes.

The small-image path pairs two real rows into a complex transform.
Four adjacent columns share strided input loads. Each worker finishes
both axes on a plane before moving to the next. The patch, tiles and
crop batches contain 64, 16 and 4 images of side 28, 56 and 112.
All five affected cases use float32. Values outside the supported
range trigger the complex128 fallback. The other seven shapes
measure unchanged paths.

## Paired Go measurements

As in the [output reuse comparison](../m2-fft-outputs-20270101/README.md),
the CPU context and argument lists are prepared before timing. Execute
allocates the result. Into supplies an existing destination. Prior is
03f681f38 with the expanded benchmark fixtures. Times are native microseconds, medians of three interleaved
samples targeting 120 ms each. Ratios divide prior by new. The final
two columns report Into allocation traffic excluding retained scratch
and the caller's buffers.

| Case | Direction | Workers | Prior Execute | New Execute | Ratio | Prior Into | New Into | Ratio | Prior B/op | New B/op |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| patch | forward | 1 | 211.6 | 91.4 | 2.31× | 201.7 | 82.4 | 2.45× | 320 | 224 |
| patch | forward | 12 | 96.0 | 73.1 | 1.31× | 73.1 | 50.5 | 1.45× | 3296 | 244 |
| patch | inverse | 1 | 237.3 | 97.0 | 2.45× | 224.7 | 81.6 | 2.75× | 288 | 224 |
| patch | inverse | 12 | 101.3 | 69.4 | 1.46× | 78.6 | 49.4 | 1.59× | 2944 | 240 |
| tiles | forward | 1 | 157.9 | 92.1 | 1.71× | 145.2 | 76.5 | 1.90× | 320 | 224 |
| tiles | forward | 12 | 84.8 | 66.0 | 1.29× | 61.9 | 45.2 | 1.37× | 2480 | 250 |
| tiles | inverse | 1 | 184.4 | 87.2 | 2.12× | 172.0 | 76.4 | 2.25× | 288 | 224 |
| tiles | inverse | 12 | 94.7 | 65.5 | 1.45× | 74.6 | 41.6 | 1.79× | 2224 | 257 |
| crop | forward | 1 | 141.9 | 82.0 | 1.73× | 127.5 | 67.4 | 1.89× | 384 | 224 |
| crop | forward | 12 | 87.3 | 64.0 | 1.36× | 67.6 | 45.2 | 1.50× | 1648 | 292 |
| crop | inverse | 1 | 159.0 | 75.8 | 2.10× | 147.4 | 68.7 | 2.15× | 368 | 224 |
| crop | inverse | 12 | 91.4 | 63.5 | 1.44× | 69.7 | 45.5 | 1.53× | 1584 | 276 |
| image | forward | 1 | 147.0 | 76.2 | 1.93× | 137.9 | 67.2 | 2.05× | 384 | 388 |
| image | forward | 12 | 88.3 | 77.0 | 1.15× | 57.4 | 48.5 | 1.18× | 568 | 588 |
| image | inverse | 1 | 163.1 | 81.0 | 2.01× | 152.6 | 69.2 | 2.20× | 368 | 388 |
| image | inverse | 12 | 92.6 | 65.0 | 1.42× | 60.6 | 37.0 | 1.64× | 552 | 606 |
| large | forward | 1 | 640.7 | 296.1 | 2.16× | 607.1 | 262.6 | 2.31× | 384 | 388 |
| large | forward | 12 | 220.3 | 182.6 | 1.21× | 169.3 | 101.6 | 1.67× | 568 | 607 |
| large | inverse | 1 | 702.2 | 328.4 | 2.14× | 674.4 | 281.8 | 2.39× | 368 | 388 |
| large | inverse | 12 | 231.5 | 165.0 | 1.40× | 182.5 | 80.6 | 2.26× | 552 | 638 |
| photo | forward | 1 | 437.0 | 448.2 | 0.98× | 404.8 | 404.7 | 1.00× | 388 | 388 |
| photo | forward | 12 | 194.0 | 221.7 | 0.87× | 130.0 | 134.2 | 0.97× | 626 | 614 |
| photo | inverse | 1 | 470.0 | 502.3 | 0.94× | 449.2 | 463.9 | 0.97× | 388 | 388 |
| photo | inverse | 12 | 177.4 | 207.2 | 0.86× | 117.1 | 126.1 | 0.93× | 684 | 636 |
| video | forward | 1 | 1465.0 | 1409.7 | 1.04× | 1300.5 | 1317.6 | 0.99× | 389 | 389 |
| video | forward | 12 | 423.5 | 467.8 | 0.91× | 324.9 | 367.6 | 0.88× | 776 | 691 |
| video | inverse | 1 | 1499.8 | 1538.5 | 0.97× | 1365.5 | 1423.7 | 0.96× | 389 | 389 |
| video | inverse | 12 | 432.6 | 477.2 | 0.91× | 327.0 | 355.9 | 0.92× | 804 | 950 |
| fullhd | forward | 1 | 3603.7 | 3686.8 | 0.98× | 3280.5 | 3406.7 | 0.96× | 391 | 391 |
| fullhd | forward | 12 | 789.2 | 849.4 | 0.93× | 673.7 | 675.4 | 1.00× | 584 | 1048 |
| fullhd | inverse | 1 | 3693.5 | 3969.7 | 0.93× | 3463.3 | 3773.3 | 0.92× | 391 | 392 |
| fullhd | inverse | 12 | 845.5 | 878.0 | 0.96× | 660.5 | 655.6 | 1.01× | 584 | 828 |
| square | forward | 1 | 347.9 | 370.0 | 0.94× | 319.4 | 322.1 | 0.99× | 388 | 388 |
| square | forward | 12 | 184.9 | 214.6 | 0.86× | 134.6 | 131.5 | 1.02× | 637 | 599 |
| square | inverse | 1 | 397.6 | 393.1 | 1.01× | 349.7 | 351.7 | 0.99× | 388 | 388 |
| square | inverse | 12 | 160.5 | 189.4 | 0.85× | 103.8 | 102.8 | 1.01× | 629 | 609 |
| odd | forward | 1 | 293.0 | 304.8 | 0.96× | 278.7 | 284.3 | 0.98× | 384 | 384 |
| odd | forward | 12 | 117.7 | 140.4 | 0.84× | 81.1 | 82.9 | 0.98× | 568 | 568 |
| odd | inverse | 1 | 300.2 | 369.9 | 0.81× | 282.4 | 293.3 | 0.96× | 368 | 368 |
| odd | inverse | 12 | 122.4 | 142.4 | 0.86× | 86.7 | 87.7 | 0.99× | 552 | 552 |
| prime | forward | 1 | 316.0 | 337.4 | 0.94× | 305.4 | 319.8 | 0.96× | 320 | 320 |
| prime | forward | 12 | 109.8 | 122.6 | 0.89× | 90.0 | 89.7 | 1.00× | 504 | 504 |
| prime | inverse | 1 | 337.2 | 345.2 | 0.98× | 323.5 | 324.4 | 1.00× | 288 | 288 |
| prime | inverse | 12 | 111.2 | 126.2 | 0.88× | 87.6 | 86.4 | 1.01× | 472 | 472 |
| power | forward | 1 | 210.4 | 219.8 | 0.96× | 192.6 | 191.4 | 1.01× | 384 | 384 |
| power | forward | 12 | 100.2 | 109.9 | 0.91× | 69.0 | 68.4 | 1.01× | 568 | 568 |
| power | inverse | 1 | 245.8 | 248.5 | 0.99× | 228.7 | 226.7 | 1.01× | 368 | 368 |
| power | inverse | 12 | 118.6 | 122.9 | 0.97× | 83.0 | 78.6 | 1.06× | 552 | 552 |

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
| crop | forward | 2.77× | 1.10× | 4.49× | 2.18× |
| crop | inverse | 1.83× | 1.48× | 2.79× | 1.92× |
| fullhd | forward | 2.67× | 0.97× | 8.32× | 0.29× |
| fullhd | inverse | 1.34× | 1.30× | 5.47× | 0.85× |
| image | forward | 2.84× | 1.12× | 3.48× | 1.50× |
| image | inverse | 1.69× | 1.41× | 1.80× | 0.29× |
| large | forward | 2.67× | 1.03× | 6.52× | 0.89× |
| large | inverse | 1.58× | 1.43× | 4.13× | 1.10× |
| odd | forward | 0.52× | 0.49× | 1.39× | 0.24× |
| odd | inverse | 0.65× | 0.61× | 1.11× | 1.26× |
| patch | forward | 3.02× | 1.01× | 5.27× | 2.05× |
| patch | inverse | 2.19× | 1.31× | 3.73× | 1.78× |
| photo | forward | 2.36× | 0.95× | 6.41× | 0.85× |
| photo | inverse | 1.42× | 1.31× | 5.34× | 1.11× |
| power | forward | 0.74× | 0.60× | 1.98× | 1.09× |
| power | inverse | 0.82× | 0.76× | 2.28× | 0.96× |
| prime | forward | 1.50× | 1.41× | 4.56× | 2.90× |
| prime | inverse | 1.48× | 1.43× | 4.80× | 3.54× |
| square | forward | 2.43× | 0.90× | 4.13× | 0.64× |
| square | inverse | 1.59× | 1.40× | 0.86× | 0.70× |
| tiles | forward | 2.53× | 0.99× | 4.55× | 1.62× |
| tiles | inverse | 1.74× | 1.32× | 2.95× | 1.75× |
| video | forward | 2.62× | 0.99× | 9.27× | 0.89× |
| video | inverse | 1.42× | 1.38× | 4.70× | 0.96× |

## Allocation controls

The first interleaved runs showed slower allocating calls even on
float64 shapes with unchanged code. A second run isolated five control
shapes, timed only Execute and reversed the order of the builds.
The table reports median microseconds from three 350 ms samples per build.
See the [one-worker](fprepeat2-p1.txt) and [twelve-worker](fprepeat2-p12.txt) logs.

| Case | Direction | Workers | Prior | New | Ratio |
|---|---|---:|---:|---:|---:|
| photo | forward | 1 | 437.0 | 435.9 | 1.00× |
| photo | inverse | 1 | 480.6 | 495.6 | 0.97× |
| video | forward | 1 | 1379.5 | 1381.4 | 1.00× |
| video | inverse | 1 | 1505.8 | 1448.3 | 1.04× |
| fullhd | forward | 1 | 3405.8 | 3372.5 | 1.01× |
| fullhd | inverse | 1 | 3539.0 | 3589.3 | 0.99× |
| square | forward | 1 | 352.0 | 352.9 | 1.00× |
| square | inverse | 1 | 398.4 | 384.5 | 1.04× |
| odd | forward | 1 | 309.1 | 298.9 | 1.03× |
| odd | inverse | 1 | 309.7 | 305.3 | 1.01× |
| photo | forward | 12 | 232.6 | 256.9 | 0.91× |
| photo | inverse | 12 | 226.1 | 229.0 | 0.99× |
| video | forward | 12 | 574.7 | 513.6 | 1.12× |
| video | inverse | 12 | 485.3 | 492.0 | 0.99× |
| fullhd | forward | 12 | 852.4 | 1213.3 | 0.70× |
| fullhd | inverse | 12 | 918.4 | 991.0 | 0.93× |
| square | forward | 12 | 321.4 | 234.3 | 1.37× |
| square | inverse | 12 | 217.7 | 222.5 | 0.98× |
| odd | forward | 12 | 146.2 | 227.7 | 0.64× |
| odd | inverse | 12 | 148.4 | 343.1 | 0.43× |

The twelve-worker runs have high variance. For example, the new fullhd
forward control ranged from 843 to 3,409 µs. A [further repeat](fpcontrols3.txt)
isolated fullhd and odd with five 750 ms samples per build. A separate
[five-round external repeat](fpextra2.csv) measured 72 µs for allocating
image inverse versus 421 µs in the original external run. Treat the
parallel speed ratios as local observations.

| Case | Direction | Prior µs | New µs | Ratio |
|---|---|---:|---:|---:|
| fullhd | forward | 811.4 | 806.9 | 1.01× |
| fullhd | inverse | 859.8 | 816.5 | 1.05× |
| odd | forward | 145.2 | 135.6 | 1.07× |
| odd | inverse | 149.4 | 143.6 | 1.04× |

## Verification

TestImage32Axes compares every supported length through 2048 against
the complex128 transform with unaligned scratch and guard values.
This covers all five possible final radices.

The external driver compares against the previous build and against
NumPy and SciPy independently. Both relative L2 error and maximum
absolute error relative to the largest reference magnitude must
stay below 1e-5 for float32 and 1e-12 for float64.

| Build | Workers | Go samples | External timing and errors |
|---|---:|---|---|
| Native | 1 | [log](fp-p1.txt) | [CSV](fp-p1.csv) |
| Native | 12 | [log](fp-p12.txt) | [CSV](fp-p12.csv) |

## Reproduction

Run from the repository root with the Python dependencies above.

```sh
set -e
tmp=$(mktemp -d)
mkdir "$tmp/base"
git archive 03f681f38 | tar -xf - -C "$tmp/base"
cp ops/realfft_workload_test.go "$tmp/base/ops/"
(cd "$tmp/base" && go test -c ./ops -o "$tmp/base.test")
go test -c ./ops -o "$tmp/new.test"
(cd ops && "$tmp/new.test" -test.run FFT)
for p in 1 12; do
  for phase in base new new base base new; do
    echo "$phase"
    GOMAXPROCS=$p "$tmp/$phase.test" -test.run '^$' \
      -test.bench '^BenchmarkFFTOutputs$' -test.benchmem -test.benchtime 120ms
  done > "$tmp/fp-p$p.txt"
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/fft_compare.py \
    "$tmp/new.test" --base "$tmp/base.test" --outputs \
    --workers "$p" --rounds 3 > "$tmp/fp-p$p.csv"
done
```
