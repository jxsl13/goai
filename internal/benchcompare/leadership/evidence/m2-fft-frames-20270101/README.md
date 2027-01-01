# ARM64 float32 image transforms

Apple M2 Pro, Go 1.27.5 darwin/arm64, SciPy 1.18.0 and NumPy 2.5.1.
The [original image fixtures](../../../../../internal/realfft/workload_test.go)
and [additional frames](../../../../../internal/realfft/frame_workload_test.go)
use independent Gaussian inputs for forward and inverse transforms.
The inverse inputs include arbitrary boundary frequencies.

## Implementation and precision

On native ARM64, qualifying float32 images use four-lane single
precision Stockham stages. The path requires at least 32768 pixels
per plane. Both height and half width must be multiples of eight
between 64 and 2048 with only factors 2, 3 and 5. All other shapes,
float64 inputs, portable builds and other architectures retain the
complex128 path. These are CPU changes.

The first pass checks the input range in disjoint spans before the
second pass begins. If any nonzero magnitude falls outside [2⁻⁸⁰, 2⁸⁰)
or any input is nonfinite, the entire transform uses complex128.
The guard keeps distance from the float32 exponent limits even for
an unnormalized transform with up to 2²³ pixels. It does not prevent
cancellation. Lower precision changes rounding, especially for small
coefficients in spectra with strong peaks.

The first radix-four pass consumes interleaved real pairs or gathers
neighboring columns directly. A single set of rotations separates
the two mirrored halves. The forward transform reuses the packed
output as column workspace. The inverse uses a private scratch plane
and can retain one idle buffer of at most 16 MiB. Workers own separate
scratch buffers. Cached axis metadata is immutable.

| Additional case | Planes × height × width | Type |
|---|---|---|
| tile | 3 × 256 × 128 | float32 |
| panorama | 1 × 96 × 384 | float32 |
| mixed32 | 2 × 144 × 480 | float32 |
| five | 1 × 200 × 400 | float32 |
| portrait | 1 × 640 × 480 | float32 |
| fullhd | 1 × 1080 × 1920 | float32 |

## Paired Go measurements

Medians from three interleaved samples targeting 120 ms each with
backward normalization. Milliseconds are for one native worker.
Ratios divide prior time at 9d2b88b38 by new time with the same build
and worker settings. Timings include output allocation and use warm
plans and pools. The raw logs include allocation traffic per call,
which excludes retained pool capacity.

| Case | Direction | Prior ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 |
|---|---|---:|---:|---:|---:|---:|---:|
| tile | forward | 0.268 | 0.152 | 1.76× | 1.26× | 1.01× | 1.01× |
| tile | inverse | 0.296 | 0.170 | 1.74× | 1.32× | 1.00× | 1.01× |
| panorama | forward | 0.109 | 0.059 | 1.87× | 1.34× | 1.00× | 1.01× |
| panorama | inverse | 0.117 | 0.062 | 1.90× | 1.39× | 1.00× | 1.00× |
| mixed32 | forward | 0.394 | 0.226 | 1.74× | 1.13× | 1.00× | 1.02× |
| mixed32 | inverse | 0.429 | 0.251 | 1.71× | 1.19× | 1.00× | 1.01× |
| five | forward | 0.244 | 0.148 | 1.65× | 1.12× | 1.00× | 1.01× |
| five | inverse | 0.268 | 0.157 | 1.70× | 1.23× | 1.00× | 1.01× |
| portrait | forward | 0.987 | 0.570 | 1.73× | 1.22× | 1.00× | 1.02× |
| portrait | inverse | 1.061 | 0.602 | 1.76× | 1.35× | 1.00× | 0.99× |
| fullhd | forward | 8.659 | 4.210 | 2.06× | 1.93× | 1.01× | 1.01× |
| fullhd | inverse | 9.422 | 4.571 | 2.06× | 2.02× | 1.00× | 1.00× |
| patch | forward | 0.196 | 0.195 | 1.00× | 1.00× | 1.00× | 0.99× |
| patch | inverse | 0.213 | 0.213 | 1.00× | 1.01× | 1.00× | 1.00× |
| small | forward | 0.078 | 0.078 | 1.00× | 1.02× | 1.00× | 1.00× |
| small | inverse | 0.090 | 0.090 | 1.00× | 1.01× | 1.00× | 1.00× |
| crop | forward | 0.409 | 0.411 | 0.99× | 1.03× | 1.00× | 1.01× |
| crop | inverse | 0.450 | 0.450 | 1.00× | 1.03× | 1.00× | 1.00× |
| photo | forward | 0.963 | 0.514 | 1.87× | 1.59× | 1.00× | 1.00× |
| photo | inverse | 1.038 | 0.554 | 1.87× | 1.68× | 1.00× | 1.00× |
| square | forward | 0.848 | 0.420 | 2.02× | 1.52× | 1.00× | 0.99× |
| square | inverse | 0.887 | 0.466 | 1.90× | 1.62× | 1.00× | 0.99× |
| video | forward | 3.211 | 1.662 | 1.93× | 1.58× | 1.00× | 0.99× |
| video | inverse | 3.377 | 1.845 | 1.83× | 1.62× | 1.00× | 1.00× |
| mixed | forward | 0.580 | 0.580 | 1.00× | 1.02× | 1.00× | 1.00× |
| mixed | inverse | 0.562 | 0.563 | 1.00× | 1.01× | 1.00× | 1.00× |
| odd | forward | 0.276 | 0.276 | 1.00× | 0.98× | 1.00× | 1.00× |
| odd | inverse | 0.279 | 0.280 | 1.00× | 0.99× | 1.00× | 0.99× |
| prime | forward | 0.301 | 0.302 | 1.00× | 0.99× | 1.00× | 1.01× |
| prime | inverse | 0.313 | 0.313 | 1.00× | 1.00× | 1.00× | 0.99× |
| power | forward | 0.198 | 0.198 | 1.00× | 1.01× | 1.00× | 0.99× |
| power | inverse | 0.226 | 0.227 | 1.00× | 1.00× | 1.00× | 1.00× |
| rows | forward | 0.116 | 0.116 | 1.00× | 0.99× | 1.00× | 0.98× |
| rows | inverse | 0.136 | 0.136 | 1.00× | 1.00× | 1.00× | 1.00× |

## External comparisons

The [driver](../../../fft_compare.py) measures GoAI again with three
100 ms samples. SciPy times are medians of three calls after warm-up.
Both libraries receive the same input bytes, shape, dtype and direction.
Worker limits apply to GOMAXPROCS, SciPy FFT workers and native thread
pools. Each ratio divides SciPy time by GoAI time, with values above
one favoring GoAI.

| Case | Direction | Native 1 | Native 12 | Pure 1 | Pure 12 |
|---|---|---:|---:|---:|---:|
| crop | forward | 0.57× | 1.10× | 0.33× | 0.79× |
| crop | inverse | 0.70× | 0.94× | 0.41× | 0.72× |
| five | forward | 0.71× | 0.92× | 0.27× | 0.71× |
| five | inverse | 0.98× | 1.12× | 0.36× | 0.77× |
| fullhd | forward | 0.81× | 0.81× | 0.27× | 0.32× |
| fullhd | inverse | 1.07× | 0.91× | 0.35× | 0.35× |
| mixed | forward | 0.56× | 0.83× | 0.42× | 0.75× |
| mixed | inverse | 0.74× | 0.83× | 0.56× | 0.82× |
| mixed32 | forward | 0.82× | 0.96× | 0.30× | 0.69× |
| mixed32 | inverse | 1.05× | 1.03× | 0.41× | 0.71× |
| odd | forward | 0.51× | 1.09× | 0.46× | 1.08× |
| odd | inverse | 0.65× | 1.33× | 0.59× | 1.30× |
| panorama | forward | 0.82× | 1.64× | 0.31× | 0.83× |
| panorama | inverse | 1.12× | 1.19× | 0.44× | 0.70× |
| patch | forward | 0.47× | 1.19× | 0.40× | 1.21× |
| patch | inverse | 0.53× | 1.42× | 0.49× | 1.35× |
| photo | forward | 0.78× | 1.02× | 0.27× | 0.49× |
| photo | inverse | 1.11× | 1.09× | 0.37× | 0.52× |
| portrait | forward | 0.79× | 0.86× | 0.30× | 0.51× |
| portrait | inverse | 1.03× | 0.88× | 0.38× | 0.51× |
| power | forward | 0.65× | 1.03× | 0.45× | 0.84× |
| power | inverse | 0.74× | 0.97× | 0.57× | 0.92× |
| prime | forward | 1.48× | 3.41× | 1.36× | 3.23× |
| prime | inverse | 1.50× | 3.47× | 1.38× | 3.35× |
| rows | forward | 1.72× | 3.18× | 1.18× | 2.68× |
| rows | inverse | 1.67× | 3.27× | 1.30× | 2.85× |
| small | forward | 0.52× | 1.73× | 0.34× | 1.31× |
| small | inverse | 0.66× | 1.14× | 0.46× | 1.02× |
| square | forward | 0.76× | 1.00× | 0.27× | 0.58× |
| square | inverse | 1.13× | 1.09× | 0.41× | 0.63× |
| tile | forward | 0.81× | 0.99× | 0.31× | 0.63× |
| tile | inverse | 1.08× | 1.03× | 0.43× | 0.70× |
| video | forward | 0.81× | 0.79× | 0.27× | 0.39× |
| video | inverse | 1.08× | 0.89× | 0.39× | 0.43× |

## Results and limitations

At one native worker the 720p forward median fell from 3.211 to
1.662 ms, and the inverse fell from 3.377 to 1.845 ms. Both 1080p
directions improved 2.06×. The 1080p forward allocation traffic fell
from about 25 MB to 8.31 MB per operation. The range checks can add
small allocations on other shapes.

GoAI led SciPy on 12 of 34 native operations with one worker and
20 with twelve. At twelve workers the 480×640 forward times were
212 µs for GoAI and 216 µs for SciPy, close enough to be sensitive
to noise. The inverse took 214 vs 233 µs. SciPy remained faster on
720p and 1080p at twelve workers and on one-worker forward transforms
for those shapes.

All 136 comparisons passed. Maximum relative L2 differences from
SciPy were below 2.45e-7 for float32 and 1e-15 for float64. Against
the previous GoAI build the largest relative L2 difference was
below 1.80e-7. The 18 accelerated operations changed rounding. The
other 16 native operations and all portable results were byte-identical.

## Verification

The [native tests](../../../../../internal/realfft/image32_arm64_test.go)
compare supported axis lengths to the complex128 kernels, check
guard elements and unaligned buffers, test all three normalizations
and run independent image shapes concurrently. They also cover DC
and Nyquist signals, serial and parallel agreement, input preservation
and fallback for extreme values. Portable builds test the original
implementation.

The external driver checks shapes, dtypes and finite values. For
each fixture it limits both the relative L2 error and the maximum
absolute error scaled by the largest reference magnitude to 1e-5 for
float32 and 1e-12 for float64. It applies the same checks against
the preceding GoAI output. The CSV files report bitwise equality
with the prior build separately.

| Build | Workers | Go samples | SciPy and baseline errors |
|---|---:|---|---|
| Native | 1 | [log](im-1.txt) | [CSV](im-1.csv) |
| Native | 12 | [log](im-12.txt) | [CSV](im-12.csv) |
| Pure Go | 1 | [log](impurego-1.txt) | [CSV](impurego-1.csv) |
| Pure Go | 12 | [log](impurego-12.txt) | [CSV](impurego-12.csv) |

## Reproduction

Run from the repository root with the Python dependencies above.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 9d2b88b38
cp internal/realfft/frame_workload_test.go "$tmp/base/internal/realfft/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./internal/realfft -o "$tmp/old$tag.test")
  go test -tags="$tag" -c ./internal/realfft -o "$tmp/new$tag.test"
  (cd internal/realfft && "$tmp/new$tag.test")
  for p in 1 12; do
    for phase in old new new old old new; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^Benchmark(Frame|Image)FFT$' -test.benchmem -test.benchtime 120ms
    done > "$tmp/im$tag-$p.txt"
    VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/fft_compare.py \
      "$tmp/new$tag.test" --base "$tmp/old$tag.test" --include-frame \
      --workers "$p" --rounds 3 > "$tmp/im$tag-$p.csv"
  done
done
rm "$tmp/base/internal/realfft/frame_workload_test.go"
git worktree remove "$tmp/base"
```
