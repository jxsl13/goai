# Odd-width FFT stages on ARM64

Apple M2 Pro, Go 1.27.5 darwin/arm64, SciPy 1.18.0, NumPy 2.5.1.
[Workload definitions](../../../../../ops/realfft_workload_test.go)
and [column and stage tests](../../../../../internal/realfft/blocks_test.go).

On odd, thirds, fifths and mixed, reusable output sped up by
1.39–1.65× at one worker and 1.22–1.52× at twelve workers.
All 60 exports across fifteen shapes, both directions and two worker
counts matched the prior implementation byte for byte. The largest
float64 relative L2 error against either external reference was below
1e-15. With allocation included, SciPy led on these four shapes
at one worker and GoAI led at twelve.

The short single-worker power forward run was slower with allocation.
A [reverse-order repeat](power-repeat.txt) with three 750 ms samples
per build measured 211.8 µs before and 208.9 µs after. The repeat
labels the prior build with expanded fixtures as expand.

## Workloads

These float64 cases isolate odd stage widths and exercise the grouped
column stores. The three extra cases are thirds, fifths and mixed.
Input generation is deterministic and excluded from timing.

| Case | Planes | Height | Width |
|---|---:|---:|---:|
| odd | 2 | 135 | 225 |
| thirds | 1 | 243 | 243 |
| fifths | 4 | 125 | 125 |
| mixed | 2 | 150 | 250 |
| prime | 1 | 127 | 257 |
| power | 1 | 256 | 256 |

Radix two, three and five process an unpaired first bin with unit roots
and the rest in pairs. Radix five reuses its rotations across groups
within one call. Four neighboring columns can enter the first radix-three
pass directly from row-major storage. Inverse input is conjugated while
loading. A four-column store writes the inverse scratch or scales and
writes float64 output.

## Paired Go measurements

Prior is 45a053559 with identical workload definitions. The baseline
was compiled with a Go overlay of the prior internal/realfft files.
The commands below use the equivalent separate checkout. Times are
median microseconds from three interleaved samples targeting 200 ms
each. Execute allocates the result. Into supplies an existing destination.
Ratios divide prior by new. The last columns measure Into allocation
traffic excluding retained scratch and the caller's buffers.

| Case | Direction | Workers | Prior Execute | New Execute | Ratio | Prior Into | New Into | Ratio | Prior B/op | New B/op |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| odd | forward | 1 | 303.2 | 214.0 | 1.42× | 273.7 | 182.0 | 1.50× | 384 | 384 |
| odd | forward | 12 | 141.9 | 121.4 | 1.17× | 82.8 | 64.8 | 1.28× | 568 | 568 |
| odd | inverse | 1 | 309.0 | 216.2 | 1.43× | 279.4 | 185.5 | 1.51× | 368 | 368 |
| odd | inverse | 12 | 141.2 | 112.6 | 1.25× | 86.7 | 61.1 | 1.42× | 552 | 552 |
| thirds | forward | 1 | 331.5 | 223.8 | 1.48× | 306.8 | 188.4 | 1.63× | 384 | 384 |
| thirds | forward | 12 | 143.7 | 121.5 | 1.18× | 95.1 | 70.1 | 1.36× | 568 | 568 |
| thirds | inverse | 1 | 334.5 | 209.8 | 1.59× | 312.2 | 189.5 | 1.65× | 368 | 368 |
| thirds | inverse | 12 | 147.3 | 110.3 | 1.34× | 96.1 | 63.3 | 1.52× | 552 | 552 |
| fifths | forward | 1 | 285.5 | 219.6 | 1.30× | 258.2 | 185.3 | 1.39× | 384 | 384 |
| fifths | forward | 12 | 142.1 | 118.9 | 1.19× | 103.4 | 83.4 | 1.24× | 1648 | 1648 |
| fifths | inverse | 1 | 289.6 | 215.2 | 1.35× | 262.0 | 184.5 | 1.42× | 368 | 368 |
| fifths | inverse | 12 | 140.9 | 116.7 | 1.21× | 103.8 | 82.2 | 1.26× | 1584 | 1584 |
| mixed | forward | 1 | 375.0 | 282.8 | 1.33× | 353.0 | 253.0 | 1.40× | 384 | 384 |
| mixed | forward | 12 | 147.5 | 129.7 | 1.14× | 94.9 | 77.9 | 1.22× | 568 | 568 |
| mixed | inverse | 1 | 371.9 | 259.0 | 1.44× | 352.2 | 235.1 | 1.50× | 368 | 368 |
| mixed | inverse | 12 | 154.9 | 126.1 | 1.23× | 102.4 | 79.3 | 1.29× | 552 | 552 |
| prime | forward | 1 | 315.2 | 274.2 | 1.15× | 305.3 | 264.8 | 1.15× | 320 | 320 |
| prime | forward | 12 | 113.1 | 107.8 | 1.05× | 88.8 | 81.4 | 1.09× | 504 | 504 |
| prime | inverse | 1 | 333.3 | 286.3 | 1.16× | 320.1 | 284.9 | 1.12× | 288 | 288 |
| prime | inverse | 12 | 121.4 | 108.4 | 1.12× | 89.0 | 78.2 | 1.14× | 472 | 472 |
| power | forward | 1 | 205.0 | 216.3 | 0.95× | 189.9 | 191.8 | 0.99× | 384 | 384 |
| power | forward | 12 | 110.0 | 113.0 | 0.97× | 70.5 | 71.1 | 0.99× | 568 | 568 |
| power | inverse | 1 | 242.8 | 242.0 | 1.00× | 225.7 | 219.5 | 1.03× | 368 | 368 |
| power | inverse | 12 | 127.7 | 118.7 | 1.08× | 84.3 | 74.7 | 1.13× | 552 | 552 |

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
| fifths | forward | 0.84× | 0.72× | 1.77× | 1.48× |
| fifths | inverse | 1.04× | 0.93× | 2.21× | 1.62× |
| mixed | forward | 0.73× | 0.70× | 2.32× | 1.27× |
| mixed | inverse | 0.99× | 0.95× | 3.01× | 1.14× |
| odd | forward | 0.77× | 0.68× | 2.20× | 1.44× |
| odd | inverse | 1.04× | 0.91× | 3.12× | 1.73× |
| power | forward | 0.77× | 0.66× | 2.07× | 1.19× |
| power | inverse | 0.87× | 0.76× | 2.51× | 1.24× |
| prime | forward | 1.79× | 1.70× | 5.75× | 4.33× |
| prime | inverse | 1.73× | 1.71× | 6.19× | 4.52× |
| thirds | forward | 0.85× | 0.69× | 2.35× | 1.42× |
| thirds | inverse | 1.03× | 0.86× | 3.05× | 1.74× |

## Verification

TestImageStages compares prepared native stages with scalar butterflies.
TestFloat64ColumnGroups compares the blocked and separate column paths
for five heights and all four packed-width residues, including guard
values and an input mutation check. TestImageFFTRoundTrip exercises
all normalization modes and serial versus parallel execution.

The external driver compares against the previous build and against
NumPy and SciPy independently. Both relative L2 error and maximum
absolute error relative to the largest reference magnitude must
stay below 1e-5 for float32 and 1e-12 for float64.

| Build | Workers | Go samples | External timing and errors |
|---|---:|---|---|
| Native | 1 | [log](fo2-p1.txt) | [CSV](fo2-p1.csv) |
| Native | 12 | [log](fo2-p12.txt) | [CSV](fo2-p12.csv) |

## Reproduction

Run from the repository root with the Python dependencies above.

```sh
set -e
tmp=$(mktemp -d)
mkdir "$tmp/base"
git archive 45a053559 | tar -xf - -C "$tmp/base"
cp ops/realfft_workload_test.go "$tmp/base/ops/"
(cd "$tmp/base" && go test -c ./ops -o "$tmp/base.test")
go test -c ./ops -o "$tmp/new.test"
(cd ops && "$tmp/new.test" -test.run FFT)
for p in 1 12; do
  for phase in base new new base base new; do
    echo "$phase"
    GOMAXPROCS=$p "$tmp/$phase.test" -test.run '^$' \
      -test.bench '^BenchmarkFFTOutputs$/^(odd|thirds|fifths|mixed|prime|power)$' -test.benchmem -test.benchtime 200ms
  done > "$tmp/fo2-p$p.txt"
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/fft_compare.py \
    "$tmp/new.test" --base "$tmp/base.test" --outputs \
    --workers "$p" --rounds 3 > "$tmp/fo2-p$p.csv"
done
```
