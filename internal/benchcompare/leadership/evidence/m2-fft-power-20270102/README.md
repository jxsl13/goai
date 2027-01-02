# Packed float64 FFT stages on ARM64

Apple M2 Pro, Go 1.27.5 darwin/arm64, SciPy 1.18.0, NumPy 2.5.1.
[Workload definitions](../../../../../ops/realfft_workload_test.go)
and [layout tests](../../../../../internal/realfft/split_arm64_test.go).

For the four square powers of two, reusing an output buffer reduced
time by a factor of 1.25–1.44 at one worker and 1.05–1.29 at twelve.
Allocation traffic for Into stayed unchanged in these runs. With
allocation included, GoAI led SciPy on inverse transforms for all four
sizes at both worker counts. SciPy led on all four forward transforms
at one worker and on the two largest at twelve. Small differences
near parity can vary with platform load and scheduling.

All 76 exports across nineteen shapes, both directions and two worker
counts matched the prior implementation byte for byte. The largest
float64 relative L2 error against either external reference was below
1e-15.

## Workloads

These float64 cases cover powers of two, a rectangular image with
mixed factors, and two controls. The additional fixtures are pow128,
pow512, pow1024 and rect64. Each build uses the same deterministic
input generation outside timing.

| Case | Planes | Height | Width |
|---|---:|---:|---:|
| pow128 | 4 | 128 | 128 |
| power | 1 | 256 | 256 |
| pow512 | 1 | 512 | 512 |
| pow1024 | 1 | 1024 | 1024 |
| rect64 | 1 | 320 | 768 |
| odd | 2 | 135 | 225 |
| prime | 1 | 127 | 257 |

After the first radix-four pass, pairs can stay in separate real and
imaginary lanes between successive radix-four passes or until a final
radix-two pass. A plan builds the three rotations for each pair in
load order. Output returns to interleaved complex values before any
other stage. Inverse float64 rows use a vectorized scaling store.

For contiguous half rows with a complex length divisible by four and
at least 128, the recombination loop reads from both ends. It uses
both sets of rotation coefficients to preserve independent rounding.
The [kernel samples](pwfft-split.txt) compare the two assembly loops
alone. Both use a contiguous destination and omit the scalar epilogue.
An early trial at length 64 favored the old loop, while the longer
repeat favored the new one. The dispatch keeps the old loop below 128.

## Paired Go measurements

Prior is 00238897a with the same benchmark fixtures. Times are median
microseconds from three interleaved samples targeting 150 ms each.
Execute allocates the result. Into supplies an existing destination.
Ratios divide prior by new. The last columns measure Into allocation
traffic excluding retained scratch and the caller's buffers.

| Case | Direction | Workers | Prior Execute | New Execute | Ratio | Prior Into | New Into | Ratio | Prior B/op | New B/op |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| odd | forward | 1 | 213.2 | 212.1 | 1.01× | 180.1 | 179.7 | 1.00× | 384 | 384 |
| odd | forward | 12 | 118.6 | 116.0 | 1.02× | 64.6 | 64.9 | 0.99× | 568 | 568 |
| odd | inverse | 1 | 210.6 | 211.4 | 1.00× | 178.9 | 178.0 | 1.01× | 368 | 368 |
| odd | inverse | 12 | 109.2 | 106.8 | 1.02× | 60.0 | 60.0 | 1.00× | 552 | 552 |
| prime | forward | 1 | 277.3 | 256.4 | 1.08× | 264.1 | 242.3 | 1.09× | 320 | 320 |
| prime | forward | 12 | 113.8 | 106.2 | 1.07× | 78.4 | 73.9 | 1.06× | 504 | 504 |
| prime | inverse | 1 | 293.8 | 271.1 | 1.08× | 276.6 | 255.4 | 1.08× | 288 | 288 |
| prime | inverse | 12 | 115.6 | 111.2 | 1.04× | 76.1 | 72.1 | 1.06× | 472 | 472 |
| power | forward | 1 | 203.9 | 162.3 | 1.26× | 187.0 | 145.0 | 1.29× | 384 | 384 |
| power | forward | 12 | 105.8 | 99.6 | 1.06× | 66.4 | 57.5 | 1.15× | 568 | 568 |
| power | inverse | 1 | 230.0 | 169.2 | 1.36× | 213.1 | 152.6 | 1.40× | 368 | 368 |
| power | inverse | 12 | 108.0 | 96.3 | 1.12× | 70.3 | 57.1 | 1.23× | 552 | 552 |
| pow128 | forward | 1 | 188.2 | 151.1 | 1.25× | 168.0 | 134.8 | 1.25× | 384 | 384 |
| pow128 | forward | 12 | 103.1 | 97.0 | 1.06× | 78.2 | 74.5 | 1.05× | 1648 | 1648 |
| pow128 | inverse | 1 | 209.2 | 161.9 | 1.29× | 188.2 | 143.5 | 1.31× | 368 | 368 |
| pow128 | inverse | 12 | 104.3 | 98.2 | 1.06× | 82.1 | 75.6 | 1.09× | 1584 | 1584 |
| pow512 | forward | 1 | 916.4 | 711.2 | 1.29× | 855.9 | 648.3 | 1.32× | 384 | 384 |
| pow512 | forward | 12 | 275.9 | 245.5 | 1.12× | 218.0 | 184.9 | 1.18× | 568 | 568 |
| pow512 | inverse | 1 | 992.3 | 713.1 | 1.39× | 957.9 | 673.4 | 1.42× | 368 | 368 |
| pow512 | inverse | 12 | 288.0 | 241.5 | 1.19× | 228.5 | 177.0 | 1.29× | 552 | 552 |
| pow1024 | forward | 1 | 4165.9 | 3197.2 | 1.30× | 3951.5 | 2931.3 | 1.35× | 384 | 384 |
| pow1024 | forward | 12 | 947.8 | 790.0 | 1.20× | 711.5 | 589.1 | 1.21× | 568 | 568 |
| pow1024 | inverse | 1 | 4426.2 | 3139.8 | 1.41× | 4332.7 | 2999.4 | 1.44× | 368 | 368 |
| pow1024 | inverse | 12 | 866.5 | 720.3 | 1.20× | 728.6 | 580.5 | 1.26× | 552 | 552 |
| rect64 | forward | 1 | 810.0 | 713.8 | 1.13× | 748.7 | 653.6 | 1.15× | 384 | 384 |
| rect64 | forward | 12 | 243.9 | 226.1 | 1.08× | 198.8 | 181.1 | 1.10× | 568 | 568 |
| rect64 | inverse | 1 | 867.5 | 700.7 | 1.24× | 843.7 | 675.6 | 1.25× | 368 | 368 |
| rect64 | inverse | 12 | 251.0 | 232.1 | 1.08× | 211.5 | 182.2 | 1.16× | 552 | 552 |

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
| odd | forward | 0.81× | 0.71× | 2.22× | 1.47× |
| odd | inverse | 1.09× | 0.95× | 3.13× | 1.70× |
| pow1024 | forward | 1.04× | 0.97× | 5.37× | 0.89× |
| pow1024 | inverse | 1.31× | 1.28× | 7.02× | 1.06× |
| pow128 | forward | 1.07× | 0.83× | 2.02× | 1.36× |
| pow128 | inverse | 1.28× | 1.02× | 2.50× | 1.36× |
| pow512 | forward | 0.91× | 0.75× | 3.29× | 0.94× |
| pow512 | inverse | 1.20× | 1.08× | 4.85× | 1.06× |
| power | forward | 0.98× | 0.78× | 2.43× | 1.21× |
| power | inverse | 1.19× | 1.03× | 3.17× | 1.40× |
| prime | forward | 1.90× | 1.79× | 6.06× | 4.56× |
| prime | inverse | 1.88× | 1.84× | 6.52× | 4.75× |
| rect64 | forward | 0.86× | 0.73× | 3.25× | 0.96× |
| rect64 | inverse | 1.04× | 0.99× | 4.25× | 1.05× |

## Verification

TestPackedRadixFour compares chained transforms with independently
executed stages, including starts after fused input conversion.
TestSplitContiguous compares both recombination loops on the interior
bins. TestStoreRow64 checks scaling, alternating signs and output guards.

The external driver compares against the previous build and against
NumPy and SciPy independently. Both relative L2 error and maximum
absolute error relative to the largest reference magnitude must
stay below 1e-5 for float32 and 1e-12 for float64.

| Build | Workers | Go samples | External timing and errors |
|---|---:|---|---|
| Native | 1 | [log](pwfft-p1.txt) | [CSV](pwfft-p1.csv) |
| Native | 12 | [log](pwfft-p12.txt) | [CSV](pwfft-p12.csv) |

## Reproduction

Run from the repository root with the Python dependencies above.

```sh
set -e
tmp=$(mktemp -d)
mkdir "$tmp/base"
git archive 00238897a | tar -xf - -C "$tmp/base"
cp ops/realfft_workload_test.go "$tmp/base/ops/"
(cd "$tmp/base" && go test -c ./ops -o "$tmp/base.test")
go test -c ./ops -o "$tmp/new.test"
(cd ops && "$tmp/new.test" -test.run FFT)
go test ./internal/realfft -run '^$' -bench BenchmarkSplitContiguous -benchtime=250ms -count=3
for p in 1 12; do
  for phase in base new new base base new; do
    echo "$phase"
    GOMAXPROCS=$p "$tmp/$phase.test" -test.run '^$' \
      -test.bench '^BenchmarkFFTOutputs$/^(power|pow128|pow512|pow1024|rect64|odd|prime)$' -test.benchmem -test.benchtime 150ms
  done > "$tmp/pwfft-p$p.txt"
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/fft_compare.py \
    "$tmp/new.test" --base "$tmp/base.test" --outputs \
    --workers "$p" --rounds 3 > "$tmp/pwfft-p$p.csv"
done
```
