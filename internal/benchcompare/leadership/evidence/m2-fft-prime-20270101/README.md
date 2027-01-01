# Prime-length and odd-width image FFTs

Apple M2 Pro, Go 1.27.5 darwin/arm64, SciPy 1.18.0, NumPy 2.5.1.
[Existing image cases](../../../../../internal/realfft/workload_test.go)
and [additional fixtures](../../../../../internal/realfft/prime_workload_test.go)
use independent random real and packed complex inputs. The inverse
tests include arbitrary boundary values. Both directions use backward
normalization and complex128 intermediate values.

## Method

The CPU planner uses Rader's algorithm for prime lengths from 11
through 4096 when n−1 factors into twos, threes, fives and sevens.
A cached permutation maps nonzero samples and frequencies onto one
cycle. Reversing the input cycle gives a cyclic convolution of length
n−1. The input at zero contributes to every bin, and the zero-frequency
output uses the sum from the first convolution pass. Other nonsmooth
axes retain Bluestein convolution. GPU plans are unchanged.

For 257 samples, the cyclic transform has length 256 instead of the
previous padded 525. The CPU workspace is 514 complex values instead
of 1050. ARM64 multiplies and conjugates four complex products per
iteration before the second pass. Other builds use the scalar loop.

For odd widths of at least 11, two real rows share a complex transform.
Conjugate symmetry separates their spectra. Inverse transforms combine
the two half spectra before the row transform. Pairs never cross image
planes and the last row of an odd-height plane runs separately.

| Additional case | Planes × height × width | Type |
|---|---|---|
| tinyprime | 32 × 17 × 31 | float32 |
| primecrop | 3 × 113 × 193 | float32 |
| fermat | 1 × 257 × 257 | float64 |
| primeheight | 1 × 337 × 512 | float32 |
| primewidth | 1 × 256 × 449 | float64 |
| paired | 1 × 241 × 386 | float32 |
| largeprime | 1 × 769 × 1201 | float32 |
| fallback | 1 × 107 × 167 | float64 |
| composite | 1 × 143 × 221 | float64 |

## Paired Go measurements

Medians from three interleaved samples targeting 120 ms per build.
Times include output allocation and use warm plans and worker pools.
Milliseconds are for one native worker. Ratios divide the prior time
at cc2ff1042 by the new time for matching build and worker settings.
The [kernel log](pfproduct.txt) measures the multiplication step alone.

| Case | Direction | Prior ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 |
|---|---|---:|---:|---:|---:|---:|---:|
| tinyprime | forward | 0.451 | 0.126 | 3.58× | 2.02× | 3.36× | 1.83× |
| tinyprime | inverse | 0.452 | 0.130 | 3.47× | 1.99× | 3.08× | 1.79× |
| primecrop | forward | 1.476 | 0.455 | 3.25× | 2.02× | 3.50× | 2.42× |
| primecrop | inverse | 1.501 | 0.478 | 3.14× | 2.03× | 3.36× | 2.34× |
| fermat | forward | 2.091 | 0.477 | 4.38× | 2.56× | 4.03× | 2.61× |
| fermat | inverse | 2.121 | 0.502 | 4.22× | 2.55× | 3.86× | 2.50× |
| primeheight | forward | 2.016 | 0.913 | 2.21× | 1.76× | 1.82× | 1.56× |
| primeheight | inverse | 2.077 | 0.992 | 2.09× | 1.72× | 1.73× | 1.50× |
| primewidth | forward | 1.867 | 0.597 | 3.13× | 2.08× | 3.23× | 2.26× |
| primewidth | inverse | 1.895 | 0.610 | 3.11× | 2.08× | 3.21× | 2.18× |
| paired | forward | 1.760 | 0.704 | 2.50× | 1.95× | 2.36× | 2.01× |
| paired | inverse | 1.780 | 0.733 | 2.43× | 1.94× | 2.32× | 1.98× |
| largeprime | forward | 35.988 | 7.884 | 4.56× | 4.03× | 3.98× | 3.26× |
| largeprime | inverse | 37.157 | 8.282 | 4.49× | 4.26× | 3.86× | 3.35× |
| fallback | forward | 0.352 | 0.236 | 1.49× | 1.25× | 1.48× | 1.22× |
| fallback | inverse | 0.358 | 0.240 | 1.49× | 1.23× | 1.47× | 1.22× |
| composite | forward | 0.970 | 0.595 | 1.63× | 1.43× | 1.55× | 1.35× |
| composite | inverse | 0.984 | 0.627 | 1.57× | 1.42× | 1.54× | 1.34× |
| patch | forward | 0.194 | 0.201 | 0.96× | 1.00× | 0.96× | 1.00× |
| patch | inverse | 0.211 | 0.219 | 0.96× | 0.99× | 1.00× | 1.00× |
| small | forward | 0.078 | 0.079 | 0.99× | 1.00× | 1.00× | 1.00× |
| small | inverse | 0.091 | 0.091 | 1.00× | 0.99× | 1.00× | 0.99× |
| crop | forward | 0.412 | 0.412 | 1.00× | 1.01× | 1.00× | 1.00× |
| crop | inverse | 0.450 | 0.450 | 1.00× | 1.00× | 1.00× | 1.00× |
| photo | forward | 0.967 | 0.969 | 1.00× | 1.14× | 1.00× | 1.00× |
| photo | inverse | 1.038 | 1.040 | 1.00× | 1.10× | 1.00× | 1.00× |
| square | forward | 0.852 | 0.853 | 1.00× | 1.09× | 1.00× | 1.02× |
| square | inverse | 0.884 | 0.888 | 1.00× | 1.01× | 1.00× | 0.99× |
| video | forward | 3.223 | 3.220 | 1.00× | 1.03× | 1.00× | 1.03× |
| video | inverse | 3.395 | 3.396 | 1.00× | 1.00× | 1.00× | 1.00× |
| mixed | forward | 0.582 | 0.582 | 1.00× | 1.01× | 1.00× | 1.00× |
| mixed | inverse | 0.564 | 0.566 | 1.00× | 1.01× | 1.00× | 0.99× |
| odd | forward | 0.399 | 0.277 | 1.44× | 1.17× | 1.46× | 1.18× |
| odd | inverse | 0.404 | 0.279 | 1.45× | 1.17× | 1.47× | 1.20× |
| prime | forward | 0.884 | 0.302 | 2.92× | 1.90× | 3.09× | 1.89× |
| prime | inverse | 0.899 | 0.314 | 2.86× | 1.83× | 3.01× | 1.86× |
| power | forward | 0.199 | 0.199 | 1.00× | 1.00× | 1.00× | 1.00× |
| power | inverse | 0.227 | 0.227 | 1.00× | 1.00× | 1.00× | 1.00× |
| rows | forward | 0.117 | 0.116 | 1.01× | 0.99× | 1.00× | 1.00× |
| rows | inverse | 0.136 | 0.136 | 1.00× | 0.99× | 1.00× | 1.01× |

## External comparisons

The [driver](../../../fft_compare.py) measures GoAI again using three
100 ms samples. SciPy times are medians of three calls after warm-up.
Both libraries receive the same input bytes, shape, dtype and direction.
Worker limits apply to GOMAXPROCS, SciPy FFT workers and native thread
pools. Each ratio divides SciPy time by GoAI time, with values above
one favoring GoAI.

| Case | Direction | Native 1 | Native 12 | Pure 1 | Pure 12 |
|---|---|---:|---:|---:|---:|
| composite | forward | 0.23× | 0.77× | 0.21× | 0.71× |
| composite | inverse | 0.27× | 0.86× | 0.23× | 0.82× |
| crop | forward | 0.56× | 0.96× | 0.32× | 0.73× |
| crop | inverse | 0.69× | 0.86× | 0.41× | 0.79× |
| fallback | forward | 1.51× | 3.19× | 1.00× | 2.58× |
| fallback | inverse | 1.52× | 3.30× | 1.03× | 2.74× |
| fermat | forward | 2.07× | 1.46× | 1.72× | 1.40× |
| fermat | inverse | 2.11× | 1.48× | 1.74× | 1.48× |
| largeprime | forward | 1.17× | 1.07× | 0.89× | 0.88× |
| largeprime | inverse | 1.18× | 1.17× | 0.90× | 0.93× |
| mixed | forward | 0.55× | 0.82× | 0.42× | 0.76× |
| mixed | inverse | 0.73× | 0.86× | 0.56× | 0.77× |
| odd | forward | 0.50× | 1.10× | 0.46× | 1.06× |
| odd | inverse | 0.66× | 1.42× | 0.58× | 1.41× |
| paired | forward | 1.08× | 1.07× | 0.84× | 0.96× |
| paired | inverse | 1.14× | 1.10× | 0.88× | 0.97× |
| patch | forward | 0.45× | 1.25× | 0.39× | 1.32× |
| patch | inverse | 0.53× | 1.51× | 0.48× | 1.48× |
| photo | forward | 0.42× | 0.74× | 0.27× | 0.50× |
| photo | inverse | 0.57× | 0.74× | 0.37× | 0.51× |
| power | forward | 0.64× | 1.10× | 0.45× | 0.95× |
| power | inverse | 0.76× | 1.13× | 0.59× | 0.88× |
| prime | forward | 1.48× | 3.66× | 1.36× | 3.38× |
| prime | inverse | 1.50× | 3.72× | 1.38× | 3.53× |
| primecrop | forward | 1.11× | 1.00× | 0.83× | 0.88× |
| primecrop | inverse | 1.14× | 1.04× | 0.86× | 0.89× |
| primeheight | forward | 0.63× | 0.87× | 0.44× | 0.64× |
| primeheight | inverse | 0.70× | 0.80× | 0.50× | 0.65× |
| primewidth | forward | 2.10× | 1.44× | 1.51× | 1.24× |
| primewidth | inverse | 2.19× | 1.60× | 1.57× | 1.27× |
| rows | forward | 1.67× | 3.44× | 1.17× | 2.92× |
| rows | inverse | 1.66× | 3.50× | 1.29× | 3.16× |
| small | forward | 0.52× | 1.65× | 0.33× | 1.29× |
| small | inverse | 0.66× | 1.26× | 0.46× | 1.08× |
| square | forward | 0.37× | 0.73× | 0.27× | 0.54× |
| square | inverse | 0.58× | 0.74× | 0.41× | 0.57× |
| tinyprime | forward | 0.53× | 1.23× | 0.48× | 1.05× |
| tinyprime | inverse | 0.59× | 1.32× | 0.53× | 1.18× |
| video | forward | 0.40× | 0.53× | 0.27× | 0.38× |
| video | inverse | 0.56× | 0.57× | 0.39× | 0.42× |

## Results and limitations

Native GoAI led SciPy on 16 of 40 operations with one worker and 25
of 40 with twelve. On 127×257 at twelve workers the forward median
was 131 µs vs 480 µs for SciPy. On 769×1201 the one-worker forward
median fell from 35.99 ms to 7.88 ms versus the prior GoAI build.
SciPy retained a clear lead on video, photo and the 143×221 composite
case. The single-worker 28×28 patch control was about 4% slower
in the short run. A [longer repeat](pfcontrol.txt) with six 500 ms
samples per build measured 204.8 vs 207.0 µs forward and 221.2 vs
223.9 µs inverse, both about 1% slower.

All 160 comparisons passed. Across both Go builds and worker limits,
the maximum relative L2 errors against SciPy were below 3.36e-7 for
float32 and 1.14e-15 for float64. Against the previous GoAI build
the largest relative error was below 1.33e-15. In each configuration
23 of 40 outputs remained byte-identical.

## Verification

The [tests](../../../../../internal/realfft/rader_test.go) compare
every eligible length through 4096 against the independent radix-two
or Bluestein plan, using poisoned scratch space. Additional checks
cover cycle permutations, conjugate products with guard elements,
a large finite impulse, exact serial/parallel equality, isolation
between planes and round trips under all three normalization modes.
Existing tests compare small transforms against direct Fourier sums.

The external driver checks shapes, dtypes and finite values. For
each fixture it limits both the relative L2 error and the maximum
absolute error scaled by the largest reference magnitude to 1e-5 for
float32 and 1e-12 for float64. It applies the same checks against
the preceding GoAI output. New transform orders change rounding.
The CSV files record bitwise equality with the baseline separately.

| Build | Workers | Go samples | SciPy and baseline errors |
|---|---:|---|---|
| Native | 1 | [log](pf-1.txt) | [CSV](pf-1.csv) |
| Native | 12 | [log](pf-12.txt) | [CSV](pf-12.csv) |
| Pure Go | 1 | [log](pfpurego-1.txt) | [CSV](pfpurego-1.csv) |
| Pure Go | 12 | [log](pfpurego-12.txt) | [CSV](pfpurego-12.csv) |

## Reproduction

Run from the repository root with the Python dependencies above.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" cc2ff1042
cp internal/realfft/workload_test.go internal/realfft/prime_workload_test.go "$tmp/base/internal/realfft/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./internal/realfft -o "$tmp/old$tag.test")
  go test -tags="$tag" -c ./internal/realfft -o "$tmp/new$tag.test"
  (cd internal/realfft && "$tmp/new$tag.test")
  for p in 1 12; do
    for phase in old new new old old new; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^Benchmark(Prime|Image)FFT$' -test.benchmem -test.benchtime 120ms
    done > "$tmp/pf$tag-$p.txt"
    VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/fft_compare.py \
      "$tmp/new$tag.test" --base "$tmp/old$tag.test" --include-prime \
      --workers "$p" --rounds 3 > "$tmp/pf$tag-$p.csv"
  done
done
GOMAXPROCS=1 "$tmp/new.test" -test.run '^$' -test.bench '^BenchmarkConjugateProduct$' \
  -test.benchtime 100ms -test.count 3 > "$tmp/pfproduct.txt"
for phase in old new new old old new new old old new new old; do
  echo "$phase"
  GOMAXPROCS=1 "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkImageFFT$/patch' \
    -test.benchmem -test.benchtime 500ms
done > "$tmp/pfcontrol.txt"
git -C "$tmp/base" restore internal/realfft/workload_test.go
rm "$tmp/base/internal/realfft/prime_workload_test.go"
git worktree remove "$tmp/base"
```
