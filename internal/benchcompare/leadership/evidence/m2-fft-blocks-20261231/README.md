# Vectorized image FFTs on Apple M2 Pro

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
ratio divides the median from 621794fb3 by the new median at matching
worker counts and build tags. Logs contain three alternating samples
per build with 100 ms targets. Allocation traffic reflects repeated
calls with a warm plan. Pure-Go builds share the column grouping,
plane scheduling and scratch reuse. Native ARM64 also pairs FFT stages
and the real-spectrum conversion. Both builds retain complex128
intermediates even for float32 data.

For smooth axes 256 to 4096 rows high and at least 128 packed columns,
each worker transforms four columns at a time using five complex128
vectors of length H. This requires 80H bytes before allocator rounding,
compared with 16H for the previous smooth forward column pass or 32H
for the inverse. The new worker pools reuse buffers up to 64 KiB each.
Go may discard these buffers during garbage collection. They are separate
from the existing bounded plane cache. Cold calls and concurrent callers
can allocate more memory than the warm figures below.

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| crop/forward | 842.6 | 715.6 | 1.18× | 1.09× | 1.00× | 1.07× | 638046 | 627736 |
| crop/inverse | 852.1 | 754.1 | 1.13× | 1.11× | 1.01× | 1.06× | 618960 | 606754 |
| mixed/forward | 941.7 | 649.0 | 1.45× | 1.17× | 1.12× | 0.94× | 1103234 | 1090502 |
| mixed/inverse | 974.9 | 646.0 | 1.51× | 1.18× | 1.17× | 1.03× | 1099728 | 1081904 |
| odd/forward | 563.7 | 436.2 | 1.29× | 1.12× | 1.16× | 0.83× | 502535 | 492111 |
| odd/inverse | 592.6 | 457.5 | 1.30× | 1.22× | 1.14× | 1.02× | 505040 | 491988 |
| patch/forward | 255.9 | 229.1 | 1.12× | 1.28× | 1.02× | 1.27× | 223676 | 222723 |
| patch/inverse | 259.0 | 253.8 | 1.02× | 1.30× | 1.00× | 1.21× | 206608 | 205286 |
| photo/forward | 1838.2 | 1304.3 | 1.41× | 1.27× | 1.11× | 1.03× | 1324017 | 1290180 |
| photo/inverse | 1858.2 | 1328.3 | 1.40× | 1.21× | 1.17× | 1.18× | 1255888 | 1229375 |
| power/forward | 320.2 | 261.6 | 1.22× | 1.10× | 1.08× | 0.84× | 543976 | 535486 |
| power/inverse | 319.8 | 259.9 | 1.23× | 1.08× | 1.17× | 0.92× | 537040 | 524839 |
| prime/forward | 1141.2 | 947.1 | 1.20× | 1.13× | 1.11× | 0.89× | 292438 | 265518 |
| prime/inverse | 1146.1 | 969.3 | 1.18× | 1.12× | 1.12× | 0.94× | 289232 | 262612 |
| rows/forward | 216.6 | 157.1 | 1.38× | 1.47× | 1.01× | 1.19× | 424829 | 418329 |
| rows/inverse | 197.4 | 146.4 | 1.35× | 1.47× | 1.06× | 0.78× | 416592 | 410066 |
| small/forward | 144.5 | 120.5 | 1.20× | 1.50× | 1.05× | 1.22× | 141812 | 139787 |
| small/inverse | 144.2 | 126.0 | 1.14× | 1.31× | 1.05× | 1.27× | 134608 | 131553 |
| square/forward | 1299.8 | 1128.1 | 1.15× | 1.07× | 1.09× | 0.98× | 1073930 | 1058371 |
| square/inverse | 1346.5 | 1113.7 | 1.21× | 0.99× | 1.17× | 1.13× | 1073616 | 1049148 |
| video/forward | 6279.0 | 4274.1 | 1.47× | 1.32× | 1.12× | 1.23× | 4171794 | 4011792 |
| video/inverse | 6439.2 | 4315.8 | 1.49× | 1.22× | 1.16× | 1.07× | 3731920 | 3686988 |

## SciPy comparison

These are independent five-sample medians in microseconds on the same
random inputs. Both implementations allocate the output. GoAI uses a
100 ms target per benchmark sample. Python measures one call per sample
after warmup. GOMAXPROCS, SciPy workers and native thread pool limits
match. The CPUs available to each library can vary on a shared machine.
The CSV files include maximum absolute error and relative L2 error.

| Case | GoAI 1 | SciPy 1 | GoAI 12 | SciPy 12 |
|---|---:|---:|---:|---:|
| crop/forward | 733.7 | 268.9 | 1429.0 | 174.4 |
| crop/inverse | 772.3 | 334.3 | 869.6 | 190.1 |
| mixed/forward | 688.7 | 368.3 | 358.8 | 181.8 |
| mixed/inverse | 686.2 | 447.3 | 313.4 | 205.4 |
| odd/forward | 453.2 | 150.8 | 168.2 | 150.2 |
| odd/inverse | 475.7 | 196.4 | 165.2 | 204.8 |
| patch/forward | 240.6 | 93.8 | 676.3 | 97.2 |
| patch/inverse | 257.9 | 127.3 | 1024.9 | 126.2 |
| photo/forward | 1351.4 | 418.6 | 792.2 | 210.2 |
| photo/inverse | 1365.1 | 609.1 | 576.1 | 240.2 |
| power/forward | 632.5 | 156.1 | 128.8 | 145.2 |
| power/inverse | 278.2 | 174.5 | 133.1 | 158.4 |
| prime/forward | 998.7 | 460.5 | 259.9 | 485.7 |
| prime/inverse | 992.9 | 514.7 | 257.8 | 539.0 |
| rows/forward | 158.5 | 199.7 | 71.7 | 221.2 |
| rows/inverse | 148.9 | 237.2 | 69.8 | 248.4 |
| small/forward | 122.6 | 41.5 | 525.9 | 85.6 |
| small/inverse | 131.8 | 60.8 | 446.4 | 66.5 |
| square/forward | 1134.5 | 326.6 | 432.8 | 217.7 |
| square/inverse | 1156.2 | 533.9 | 416.7 | 213.7 |
| video/forward | 4430.3 | 1615.7 | 901.8 | 492.7 |
| video/inverse | 4534.4 | 2111.2 | 1013.7 | 549.6 |

Relative L2 errors against SciPy stayed below 1.73e-7 for float32
and 1.30e-15 for float64. The native output matched the old build in
all 22 exported cases. Pure-Go outputs differed in five cases with
a maximum absolute difference below 2.92e-11. The native comparison
uses the same precision as the portable path, including complex128
intermediates. SciPy led 20 cases with one worker and 15 with 12 workers.

## Repeat measurements

The first native run improved all 22 one-worker medians and 21 of 22
at 12 workers. The square inverse was 0.8% slower at 12 workers. In a
reverse-order repeat with longer samples, all 22 native cases improved
at both worker limits. The table preserves the original measurements.

Pure-Go medians improved in all 22 cases at one worker and 14 at 12
workers in the initial run. The repeat improved 21 and 17 respectively.
Small forward at 12 workers varied from 1.30× to 0.67×. The shared
machine showed timing variation, so these results do not establish a
consistent advantage for every workload.

## Reproduction

Run from the repository root with the Python packages above and threadpoolctl.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 621794fb3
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
git worktree remove "$tmp/base"
```

For the repeat logs, run the native and pure-Go benchmarks with a 150 ms target,
12 workers followed by one worker and the phase order after, before,
before, after, after, before. Use the export directories to compare
the binary inputs and outputs for each build.
