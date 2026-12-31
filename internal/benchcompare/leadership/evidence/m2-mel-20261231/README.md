# Log-mel feature extraction on Apple M2 Pro

Go 1.27.5 darwin/arm64, Transformers 5.14.1, PyTorch 2.12.1 and NumPy
2.5.1. All inputs are synthetic 16 kHz mono samples. The broadband
cases use the existing deterministic waveform. The new cases mix a
frequency sweep with two tones. Short and full last one and thirty
seconds respectively. Padded has three seconds of signal in a thirty
second clip. Gaps alternates signal and silence for eight seconds plus
91 samples. Silent contains thirty seconds of zeros. The suffix is the
number of mel bands. The broadband padded case uses 128 bands.

## Paired Go measurements

The times are native 12-worker medians. Ratios divide the median from
c8c68f16d by the new median at matching worker limits and build tags.
Each log has three samples per build in alternating order using 150 ms
benchmark targets. The exported feature tensors from all four binaries
matched byte for byte on the ten new cases and six existing signal cases.
The kernel tests also exercise log rounding midpoints, signed zero,
subnormal samples, reflected edges and vector tails.

For full128, the one-worker median allocation went from 1,540,416
bytes in five allocations to 1,540,496 in seven. The new path reduces
peaks from each worker and normalizes large outputs in parallel.
The 12-worker median went from six to nine allocations for that case.

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 |
|---|---:|---:|---:|---:|---:|---:|
| broadband 1s/128 | 130.8 | 80.1 | 1.67× | 1.63× | 1.70× | 1.50× |
| broadband 1s/80 | 106.7 | 72.0 | 1.60× | 1.48× | 1.43× | 1.48× |
| broadband 30s/128 | 2453.2 | 1189.8 | 1.81× | 2.06× | 1.51× | 1.83× |
| broadband 30s/80 | 1958.0 | 1002.6 | 1.69× | 1.95× | 1.57× | 1.72× |
| broadband padded | 741.2 | 333.6 | 1.80× | 2.22× | 1.45× | 1.28× |
| full128 | 2409.9 | 1085.4 | 1.68× | 2.22× | 1.51× | 1.53× |
| full80 | 1831.0 | 975.5 | 1.57× | 1.88× | 1.59× | 1.39× |
| gaps128 | 488.6 | 274.1 | 1.70× | 1.78× | 1.51× | 1.36× |
| gaps80 | 453.6 | 235.4 | 1.56× | 1.93× | 1.46× | 1.23× |
| padded128 | 746.9 | 320.4 | 1.67× | 2.33× | 1.72× | 1.41× |
| padded80 | 577.7 | 270.9 | 1.72× | 2.13× | 1.32× | 1.29× |
| short128 | 126.9 | 76.8 | 1.58× | 1.65× | 1.39× | 1.24× |
| short80 | 101.8 | 70.1 | 1.51× | 1.45× | 1.35× | 1.21× |
| silent128 | 345.8 | 149.6 | 1.72× | 2.31× | 1.06× | 1.23× |
| silent80 | 284.9 | 114.2 | 1.93× | 2.50× | 1.05× | 1.16× |

## Hugging Face comparison

The comparison calls the CPU filter-bank routines in WhisperFeatureExtractor
on an identical batch of one float32 mono clip. It excludes file I/O,
input generation and extractor construction. Go uses a 150 ms benchmark
target per sample. Python times one full extraction per sample after warmup.
The CSV files record five-sample medians in nanoseconds and errors against
GoAI. The table gives microseconds and the faster reference divided by Go time.
GOMAXPROCS, PyTorch and native thread pool limits match the worker column.
Actual scheduling can vary. These runs are independent of the paired logs.

| Case | Workers | GoAI | Torch | NumPy | Ratio |
|---|---:|---:|---:|---:|---:|
| full128 | 1 | 5360.9 | 3731.1 | 18943.6 | 0.70× |
| full80 | 1 | 4777.4 | 3344.1 | 17983.1 | 0.70× |
| gaps128 | 1 | 887.7 | 999.8 | 4956.8 | 1.13× |
| gaps80 | 1 | 784.1 | 896.3 | 4906.1 | 1.14× |
| padded128 | 1 | 733.7 | 3697.2 | 18809.6 | 5.04× |
| padded80 | 1 | 609.4 | 3299.2 | 18087.5 | 5.41× |
| short128 | 1 | 181.3 | 186.0 | 659.0 | 1.03× |
| short80 | 1 | 160.1 | 166.5 | 651.6 | 1.04× |
| silent128 | 1 | 190.8 | 3649.1 | 18763.2 | 19.12× |
| silent80 | 1 | 145.7 | 3302.7 | 17967.2 | 22.66× |
| full128 | 12 | 4375.8 | 4149.4 | 20722.5 | 0.95× |
| full80 | 12 | 5057.2 | 3480.6 | 19581.7 | 0.69× |
| gaps128 | 12 | 586.0 | 1762.5 | 5578.3 | 3.01× |
| gaps80 | 12 | 463.1 | 2627.7 | 5076.3 | 5.67× |
| padded128 | 12 | 688.8 | 3687.0 | 20118.9 | 5.35× |
| padded80 | 12 | 683.4 | 5214.4 | 21377.8 | 7.63× |
| short128 | 12 | 551.6 | 1224.6 | 719.0 | 1.30× |
| short80 | 12 | 535.2 | 1072.5 | 689.3 | 1.29× |
| silent128 | 12 | 249.7 | 4870.1 | 20415.0 | 19.50× |
| silent80 | 12 | 203.8 | 7967.0 | 20676.5 | 39.10× |

Both runs stayed within 1.20e-7 of the NumPy reference and 8.35e-5
of PyTorch in maximum absolute error. The harness checks absolute
tolerances of 1e-5 for NumPy and 1e-4 for PyTorch.

The table preserves the first run. The repeat CSVs reverse the worker
order by running 12 first. The shared machine showed substantial timing
variation. For full128 with 12 workers, GoAI took 4.38 ms and PyTorch
4.15 ms initially. On repeat, GoAI took 1.06 ms and PyTorch 2.72 ms.
The ranking also reversed for full80. PyTorch led on both continuous
30-second mixtures at one worker in both runs.

## Reproduction

Run from the repository root with the dependencies listed above.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" c8c68f16d
cp audio/mel_workload_test.go "$tmp/base/audio/"
for suffix in '' '-pure'; do
  tag=''
  if [ -n "$suffix" ]; then tag=purego; fi
  (cd "$tmp/base" && go test -tags "$tag" -c ./audio -o "$tmp/before$suffix.test")
  go test -tags "$tag" -c ./audio -o "$tmp/after$suffix.test"
  for phase in before after; do
    dir="$tmp/$phase$suffix"
    mkdir "$dir"
    SIGNAL_COMPARE_DIR="$dir" GOAI_MEL_DIR="$dir" "$dir.test" \
      -test.run 'Test(SignalCompare|ExportMelWorkload)'
    diff -qr "$tmp/before" "$dir"
  done
  for w in 1 12; do
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase$suffix.test" -test.run '^$' \
        -test.bench '^Benchmark(MelWorkload|WhisperLogMel|PaddedMel)$' \
        -test.benchmem -test.benchtime=150ms
    done
  done
done
for w in 1 12; do
  VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/mel_compare.py \
    "$tmp/after.test" --workers "$w"
done
rm "$tmp/base/audio/mel_workload_test.go"
git worktree remove "$tmp/base"
```
