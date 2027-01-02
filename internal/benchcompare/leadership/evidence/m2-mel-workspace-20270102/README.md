# Reusing speech FFT scratch and log-mel output

Apple M2 Pro, Go 1.27.5 darwin/arm64, Transformers 5.14.1,
PyTorch 2.12.1 and NumPy 2.5.1. All samples are synthetic 16 kHz
mono float32. The [fixtures](../../../../../audio/mel_workload_test.go)
cover 1 s and 30 s signals, a 30 s clip with 3 s of signal, silence,
intermittent tones and broadband bursts of varying amplitude. Numeric
suffixes give the number of mel bands. Broadband padded uses 128 bands.

Each worker reuses two 200-element complex128 arrays across frames.
The ARM64 transform groups two real values and two imaginary values
between the first eight-point transforms and the last radix-five
pass. The five short groups share one call. The final stage restores
the ordinary complex layout before power extraction. The portable
path retains its interleaved layout. WhisperLogMelInto also reuses
a caller-provided output slice if its capacity is sufficient.

## Paired Go measurements

Timings in microseconds are medians of three interleaved 120 ms
samples per build at each worker limit. Prior and new measure the
allocating API on native ARM64. Ratios divide prior (a7494e87f) by
new time at matching build tags. Pure uses the purego tag. Into
measures the reusable API on the new native build. The last two
columns give median allocation traffic in bytes per call excluding
the preallocated destination. Dashes mark unmeasured combinations.

| Case | Workers | Prior | New | Native | Pure | Into | New B/op | Into B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| broadband 1s/80 | 1 | 117.8 | 97.8 | 1.20× | 1.07× | — | 33168 | — |
| broadband 1s/80 | 12 | 59.2 | 56.5 | 1.05× | 1.02× | — | 33190 | — |
| broadband 1s/128 | 1 | 135.6 | 117.5 | 1.15× | 1.05× | — | 57744 | — |
| broadband 1s/128 | 12 | 65.9 | 63.7 | 1.03× | 1.01× | — | 57763 | — |
| broadband 30s/80 | 1 | 3431.5 | 2894.3 | 1.19× | 1.06× | — | 967056 | — |
| broadband 30s/80 | 12 | 790.1 | 659.7 | 1.20× | 1.15× | — | 967184 | — |
| broadband 30s/128 | 1 | 4129.9 | 3589.4 | 1.15× | 1.06× | — | 1540496 | — |
| broadband 30s/128 | 12 | 938.9 | 819.4 | 1.15× | 1.47× | — | 1540563 | — |
| bursts80 | 1 | 990.2 | 829.7 | 1.19× | 1.06× | 809.0 | 385424 | 400 |
| bursts80 | 12 | 349.4 | 271.9 | 1.29× | 1.20× | 233.3 | 385463 | 432 |
| bursts128 | 1 | 1152.4 | 987.9 | 1.17× | 1.06× | 951.7 | 614800 | 400 |
| bursts128 | 12 | 365.9 | 345.9 | 1.06× | 1.87× | 263.2 | 614847 | 432 |
| short80 | 1 | 95.8 | 80.1 | 1.20× | 1.06× | 76.7 | 33168 | 400 |
| short80 | 12 | 57.1 | 53.1 | 1.07× | 1.89× | 50.3 | 33184 | 416 |
| short128 | 1 | 105.4 | 88.3 | 1.19× | 1.07× | 86.4 | 57744 | 400 |
| short128 | 12 | 62.7 | 60.0 | 1.05× | 1.94× | 54.7 | 57760 | 416 |
| full80 | 1 | 2818.6 | 2298.8 | 1.23× | 1.07× | 2264.5 | 967056 | 400 |
| full80 | 12 | 658.8 | 568.3 | 1.16× | 1.41× | 460.8 | 967102 | 432 |
| full128 | 1 | 3113.1 | 2595.5 | 1.20× | 1.06× | 2545.4 | 1540496 | 400 |
| full128 | 12 | 779.1 | 667.1 | 1.17× | 1.23× | 521.4 | 1540552 | 432 |
| padded80 | 1 | 364.2 | 305.2 | 1.19× | 1.11× | 264.9 | 967056 | 400 |
| padded80 | 12 | 201.4 | 193.8 | 1.04× | 2.08× | 136.6 | 967095 | 432 |
| padded128 | 1 | 420.0 | 368.7 | 1.14× | 1.13× | 296.8 | 1540496 | 400 |
| padded128 | 12 | 244.0 | 235.5 | 1.04× | 2.06× | 165.1 | 1540535 | 432 |
| gaps80 | 1 | 501.6 | 422.7 | 1.19× | 1.06× | 409.9 | 262544 | 400 |
| gaps80 | 12 | 178.7 | 160.7 | 1.11× | 1.81× | 153.1 | 262562 | 416 |
| gaps128 | 1 | 570.9 | 491.5 | 1.16× | 1.06× | 468.1 | 410000 | 400 |
| gaps128 | 12 | 205.1 | 199.1 | 1.03× | 1.07× | 167.0 | 410036 | 432 |
| silent80 | 1 | 85.6 | 87.8 | 0.97× | 1.21× | 36.8 | 966880 | 224 |
| silent80 | 12 | 90.4 | 84.8 | 1.07× | 1.33× | 37.4 | 966881 | 224 |
| silent128 | 1 | 101.1 | 101.9 | 0.99× | 1.20× | 46.3 | 1540320 | 224 |
| silent128 | 12 | 119.6 | 102.6 | 1.17× | 1.43× | 46.3 | 1540320 | 224 |
| broadband padded | 1 | 502.7 | 447.9 | 1.12× | 1.09× | — | 1540496 | — |
| broadband padded | 12 | 293.7 | 275.8 | 1.06× | 1.20× | — | 1540533 | — |

## External comparisons

The [driver](../../../mel_compare.py) measures the allocating GoAI API
again, with five 150 ms samples. The Hugging Face Whisper feature
extractor runs on CPU using the same single mono clip in both the
PyTorch and NumPy paths. Each reference time is the median of five
calls after warm-up, excluding extractor construction. GOMAXPROCS,
PyTorch and native pool limits match the worker column. Actual
parallelism may vary. These timings are independent of the paired
measurements above. The ratio divides the faster reference time by
GoAI time. All times are in microseconds.

| Case | Workers | GoAI | PyTorch | NumPy | Ratio |
|---|---:|---:|---:|---:|---:|
| bursts128 | 1 | 1028.2 | 1816.7 | 7966.3 | 1.77× |
| bursts80 | 1 | 883.2 | 1572.7 | 7278.8 | 1.78× |
| full128 | 1 | 2699.2 | 4355.8 | 19141.1 | 1.61× |
| full80 | 1 | 2380.8 | 3741.6 | 18615.2 | 1.57× |
| gaps128 | 1 | 529.0 | 1169.1 | 5295.2 | 2.21× |
| gaps80 | 1 | 448.5 | 1034.7 | 4822.2 | 2.31× |
| padded128 | 1 | 431.8 | 4194.2 | 19311.9 | 9.71× |
| padded80 | 1 | 374.0 | 3704.0 | 18776.9 | 9.90× |
| short128 | 1 | 92.5 | 203.2 | 711.7 | 2.20× |
| short80 | 1 | 82.5 | 202.7 | 675.8 | 2.46× |
| silent128 | 1 | 118.5 | 4092.3 | 19293.3 | 34.54× |
| silent80 | 1 | 107.3 | 3957.3 | 18560.5 | 36.89× |
| bursts128 | 12 | 331.7 | 1244.4 | 7300.7 | 3.75× |
| bursts80 | 12 | 272.3 | 1201.2 | 6857.8 | 4.41× |
| full128 | 12 | 660.4 | 2159.7 | 18667.4 | 3.27× |
| full80 | 12 | 566.0 | 2090.5 | 18293.5 | 3.69× |
| gaps128 | 12 | 181.3 | 1036.3 | 4759.7 | 5.72× |
| gaps80 | 12 | 155.3 | 1011.5 | 4556.0 | 6.51× |
| padded128 | 12 | 239.5 | 2155.6 | 18596.7 | 9.00× |
| padded80 | 12 | 202.9 | 2049.2 | 18652.2 | 10.10× |
| short128 | 12 | 58.5 | 362.7 | 644.0 | 6.20× |
| short80 | 12 | 51.7 | 338.6 | 615.2 | 6.56× |
| silent128 | 12 | 102.0 | 2137.8 | 18698.6 | 20.96× |
| silent80 | 12 | 91.2 | 2060.7 | 18249.6 | 22.59× |

## Longer allocating samples

To check the effect of scheduling and allocation variability, the
following native runs use four 260 ms samples per build and reverse
the initial order. Times are median microseconds. Both tables include
the fully silent shortcut, which writes the constant normalized value
of -1.5 without starting the FFT workers.

| Case | Prior 1 | New 1 | Ratio 1 | Prior 12 | New 12 | Ratio 12 |
|---|---:|---:|---:|---:|---:|---:|
| broadband 1s/80 | 115.2 | 96.7 | 1.19× | 57.7 | 54.6 | 1.06× |
| broadband 1s/128 | 140.6 | 117.5 | 1.20× | 64.1 | 61.5 | 1.04× |
| broadband 30s/80 | 3567.2 | 2898.2 | 1.23× | 740.0 | 669.3 | 1.11× |
| broadband 30s/128 | 4274.7 | 3594.9 | 1.19× | 880.2 | 808.7 | 1.09× |
| bursts80 | 1017.4 | 830.0 | 1.23× | 286.5 | 258.6 | 1.11× |
| bursts128 | 1195.8 | 984.9 | 1.21× | 345.5 | 323.4 | 1.07× |
| short80 | 99.2 | 77.7 | 1.28× | 55.4 | 51.4 | 1.08× |
| short128 | 110.7 | 87.7 | 1.26× | 61.5 | 59.1 | 1.04× |
| full80 | 2903.6 | 2257.0 | 1.29× | 644.6 | 567.0 | 1.14× |
| full128 | 3231.9 | 2570.6 | 1.26× | 731.0 | 651.4 | 1.12× |
| padded80 | 376.6 | 303.8 | 1.24× | 202.1 | 193.1 | 1.05× |
| padded128 | 439.2 | 360.9 | 1.22× | 234.1 | 219.2 | 1.07× |
| gaps80 | 508.2 | 418.6 | 1.21× | 162.3 | 155.0 | 1.05× |
| gaps128 | 577.2 | 494.0 | 1.17× | 196.0 | 193.2 | 1.01× |
| silent80 | 96.9 | 79.6 | 1.22× | 89.6 | 86.6 | 1.03× |
| silent128 | 119.0 | 96.0 | 1.24× | 107.9 | 106.4 | 1.01× |
| broadband padded | 502.6 | 451.5 | 1.11× | 249.4 | 255.5 | 0.98× |

For full128, the one-worker allocating API improved by 1.20× in
the short runs and 1.26× in the longer check. Reuse reduced allocation
traffic from 1,540,496 to 400 bytes per call. The native silent cases
were slightly slower at one worker in the short samples and faster
in the longer run. The twelve-worker broadband padded check took
255.5 µs compared with 249.4 µs previously. Small differences near
parity can vary with scheduling and garbage collection.

## Verification

All 18 exported mel tensors matched the prior native build byte for
byte across the native and purego builds. The twelve mel workload cases
also check every reused output bit against the allocating API. Maximum
absolute error was below 1.20e-7 against NumPy and 8.35e-5 against
PyTorch at both worker limits. The driver enforces 1e-5 and 1e-4
respectively. [FFT stage tests](../../../../../internal/realfft/forward400_test.go)
compare against scalar operations, and [output tests](../../../../../audio/mel_into_test.go)
exercise capacity, reuse across silence and padding, nonfinite input,
overlap and guard values.

| Workers | Native | Pure Go | Longer native | External |
|---|---|---|---|---|
| 1 | [log](mf-p1.txt) | [log](mfpurego-p1.txt) | [log](mfrepeat1.txt) | [CSV](mf-p1.csv) |
| 12 | [log](mf-p12.txt) | [log](mfpurego-p12.txt) | [log](mfrepeat12.txt) | [CSV](mf-p12.csv) |

## Reproduction

Run at the repository root with the Python packages above and threadpoolctl.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" a7494e87f
for tag in '' purego; do
  (cd "$tmp/prior" && go test -tags="$tag" -c ./audio -o "$tmp/base$tag.test")
  go test -tags="$tag" -c ./audio -o "$tmp/new$tag.test"
  for phase in base new; do
    f="$tmp/$phase$tag"
    mkdir "$f"
    GOAI_MEL_DIR="$f" SIGNAL_COMPARE_DIR="$f" "$f.test" \
      -test.run '^Test(ExportMelWorkload|SignalCompare)$'
    diff -qr "$tmp/base" "$f"
  done
  for p in 1 12; do
    for phase in base new new base base new; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^Benchmark(MelWorkload|MelInto|WhisperLogMel|PaddedMel)$' \
        -test.benchmem -test.benchtime 120ms
    done > "$tmp/mf$tag-p$p.txt"
  done
done
for p in 1 12; do
  python3 internal/benchcompare/mel_compare.py "$tmp/new.test" --workers "$p" \
    --rounds 5 > "$tmp/mf-p$p.csv"
done
for p in 1 12; do
  for phase in new base base new new base base new; do
    echo "$phase"
    GOMAXPROCS=$p "$tmp/$phase.test" -test.run '^$' \
      -test.bench '^Benchmark(MelWorkload|WhisperLogMel|PaddedMel)$' \
      -test.benchmem -test.benchtime 260ms
  done > "$tmp/mfrepeat$p.txt"
done
git worktree remove "$tmp/prior"
```
