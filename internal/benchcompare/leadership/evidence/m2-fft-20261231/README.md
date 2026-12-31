# CPU image FFTs on Apple M2 Pro

Go 1.27.5 darwin/arm64, SciPy 1.18.0, NumPy 2.5.1. The benchmark calls
the CPU transform after shape validation with contiguous input, backward
normalization and the parallel flag enabled. Input generation and export
are outside timing. The inverse receives independent random complex
values, including the boundary frequencies. It does not rely on a
forward transform having produced a valid Hermitian spectrum.

| Case | Planes × height × width | Real dtype |
|---|---|---|
| patch | 64 × 28 × 28 | float32 |
| small | 8 × 64 × 64 | float32 |
| crop | 3 × 224 × 224 | float32 |
| photo | 1 × 480 × 640 | float32 |
| square | 1 × 512 × 512 | float32 |
| video | 1 × 720 × 1280 | float32 |
| mixed | 1 × 300 × 450 | float64 |
| odd | 2 × 135 × 225 | float64 |
| prime | 1 × 127 × 257 | float64 |
| power | 1 × 256 × 256 | float64 |
| rows | 128 × 1 × 400 | float64 |

## Paired Go measurements

Timings and allocation traffic are native one-worker medians. Each
ratio divides the median from 3264f44b6 by the new median at matching
worker counts and build tags. Logs contain three alternating samples
per build with 100 ms targets. Allocation traffic reflects repeated
calls. The new implementation caches up to 16 CPU axis plans of
length at most 4096 and retains less than 16 MiB of idle intermediate
image buffers across size classes. Each concurrent transform owns its
own buffer. Large transforms may need more cold scratch space because
each worker alternates between two arrays.

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| crop/forward | 5826.6 | 801.0 | 7.27× | 4.72× | 6.77× | 4.26× | 1851107 | 637339 |
| crop/inverse | 5853.1 | 810.7 | 7.22× | 4.58× | 6.77× | 4.03× | 1841360 | 618960 |
| mixed/forward | 7032.7 | 900.8 | 7.81× | 4.89× | 7.83× | 4.31× | 2211876 | 1103228 |
| mixed/inverse | 7056.8 | 906.5 | 7.78× | 4.82× | 7.77× | 4.38× | 2200016 | 1099728 |
| odd/forward | 4329.7 | 536.0 | 8.08× | 4.64× | 8.15× | 4.47× | 1000602 | 502534 |
| odd/inverse | 4380.6 | 561.4 | 7.80× | 4.50× | 7.78× | 4.47× | 999888 | 505040 |
| patch/forward | 1451.3 | 237.8 | 6.10× | 3.11× | 6.16× | 3.14× | 657650 | 223626 |
| patch/inverse | 1461.3 | 246.4 | 5.93× | 3.04× | 5.96× | 3.09× | 641200 | 206608 |
| photo/forward | 15494.0 | 1743.6 | 8.89× | 5.65× | 8.18× | 4.97× | 3752754 | 1319890 |
| photo/inverse | 15489.9 | 1764.4 | 8.78× | 5.66× | 8.09× | 5.05× | 3733200 | 1255888 |
| power/forward | 588.1 | 303.9 | 1.94× | 1.83× | 1.66× | 1.80× | 1071616 | 543861 |
| power/inverse | 597.1 | 305.6 | 1.95× | 1.89× | 1.69× | 1.85× | 1063376 | 537040 |
| prime/forward | 2889.7 | 1096.7 | 2.63× | 2.36× | 2.50× | 2.28× | 546452 | 292438 |
| prime/inverse | 2911.3 | 1102.0 | 2.64× | 2.41× | 2.52× | 2.25× | 545232 | 289232 |
| rows/forward | 1335.3 | 206.0 | 6.48× | 3.93× | 6.52× | 4.04× | 847677 | 424828 |
| rows/inverse | 1307.6 | 189.5 | 6.90× | 3.81× | 6.86× | 4.01× | 839248 | 416592 |
| small/forward | 231.2 | 135.5 | 1.71× | 1.51× | 1.54× | 1.40× | 411619 | 141812 |
| small/inverse | 239.3 | 136.6 | 1.75× | 1.54× | 1.56× | 1.40× | 403408 | 134608 |
| square/forward | 2751.1 | 1237.5 | 2.22× | 2.14× | 1.85× | 1.74× | 3175173 | 1073915 |
| square/inverse | 2493.9 | 1282.1 | 1.95× | 2.00× | 1.64× | 1.68× | 3166672 | 1073616 |
| video/forward | 56901.7 | 5736.5 | 9.92× | 7.08× | 9.21× | 5.45× | 11236992 | 4149598 |
| video/inverse | 57251.4 | 5884.0 | 9.73× | 7.31× | 9.07× | 5.49× | 11151824 | 3731920 |

## SciPy comparison

These are independent five-sample medians in microseconds on the same
random inputs. Both implementations allocate the output. GoAI uses a
100 ms target per benchmark sample. Python measures one call per sample
after warmup. GOMAXPROCS, SciPy workers and native thread pool limits
match. The CPUs available to each library can vary on a shared machine.
The CSV files include maximum absolute error and relative L2 error.

| Case | GoAI 1 | SciPy 1 | GoAI 12 | SciPy 12 |
|---|---:|---:|---:|---:|
| crop/forward | 797.5 | 238.3 | 253.3 | 162.2 |
| crop/inverse | 807.8 | 318.2 | 260.4 | 170.9 |
| mixed/forward | 907.0 | 331.7 | 257.5 | 174.3 |
| mixed/inverse | 904.0 | 426.5 | 255.1 | 168.2 |
| odd/forward | 534.3 | 143.1 | 186.6 | 168.5 |
| odd/inverse | 561.6 | 186.6 | 195.0 | 189.4 |
| patch/forward | 238.5 | 90.2 | 127.9 | 98.6 |
| patch/inverse | 246.4 | 115.4 | 131.2 | 115.0 |
| photo/forward | 1731.6 | 411.8 | 431.3 | 203.5 |
| photo/inverse | 1755.0 | 610.9 | 437.2 | 213.5 |
| power/forward | 306.5 | 129.7 | 144.2 | 132.5 |
| power/inverse | 306.0 | 175.1 | 147.9 | 129.8 |
| prime/forward | 1105.0 | 456.5 | 286.9 | 457.5 |
| prime/inverse | 1117.7 | 482.2 | 283.3 | 484.8 |
| rows/forward | 207.1 | 198.9 | 103.9 | 202.1 |
| rows/inverse | 189.3 | 235.1 | 101.8 | 235.6 |
| small/forward | 135.1 | 41.3 | 90.6 | 82.2 |
| small/inverse | 136.0 | 61.0 | 89.6 | 61.1 |
| square/forward | 1235.4 | 327.0 | 340.5 | 176.6 |
| square/inverse | 1279.0 | 533.4 | 341.8 | 189.2 |
| video/forward | 5709.5 | 1345.0 | 1115.2 | 419.1 |
| video/inverse | 5820.9 | 2066.5 | 1110.0 | 465.3 |

Across the two worker counts, relative L2 errors against SciPy were
at most 1.73e-7 for float32 and 1.29e-15 for float64. The harness
checks both relative L2 error and maximum error relative to peak
magnitude at tolerances of 1e-5 and 1e-12 respectively. GoAI uses
complex128 internally for both input types.

SciPy led 21 of 22 one-worker cases and 18 of 22 cases at 12 workers.
GoAI led the inverse rows case at both worker counts, plus the forward
rows case and both prime directions at 12 workers.

## Reproduction

Run from the repository root with the Python packages above and threadpoolctl.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 3264f44b6
cp internal/realfft/workload_test.go "$tmp/base/internal/realfft/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./internal/realfft -o "$tmp/before")
  go test -tags "$tag" -c ./internal/realfft -o "$tmp/after"
  for phase in before after; do
    mkdir "$tmp/$phase-$tag"
    GOAI_FFT_DIR="$tmp/$phase-$tag" "$tmp/$phase" -test.run TestExportImageFFT
  done
  for w in 1 12; do
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase" -test.run '^$' -test.bench '^BenchmarkImageFFT$' \
        -test.benchmem -test.benchtime=100ms
    done
    if [ -z "$tag" ]; then
      VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/fft_compare.py \
        "$tmp/after" --workers "$w"
    fi
  done
done
rm "$tmp/base/internal/realfft/workload_test.go"
git worktree remove "$tmp/base"
```
