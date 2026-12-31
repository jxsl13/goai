# Gaussian naive Bayes batch scoring on Apple M2 Pro

Go 1.27.5 darwin/arm64, scikit-learn 1.9.0, NumPy 2.5.1. The input
fixtures use seeded Gaussian samples with class-dependent scales and
a mean shift. Training and query rows are disjoint.

| Case | Fit rows | Features | Classes | Query rows |
|---|---:|---:|---:|---:|
| single | 128 | 4 | 2 | 1 |
| short | 512 | 8 | 3 | 128 |
| binary | 4096 | 24 | 2 | 2048 |
| three | 4000 | 20 | 3 | 4000 |
| odd | 1027 | 33 | 5 | 513 |
| tail | 1009 | 17 | 15 | 1031 |
| medium | 4096 | 48 | 8 | 2048 |
| large | 4096 | 64 | 64 | 1024 |
| many | 4096 | 16 | 32 | 2048 |
| wide | 8192 | 128 | 4 | 4096 |
| pixels | 2048 | 784 | 10 | 1024 |

The ARM64 kernel packs 16 query rows in feature order on the stack
and shares them across classes. Each lane accumulates the original
centered score in ascending feature order. Label requests update the
winning label directly, using strict comparisons so the first class
wins ties. Wide inputs such as pixels keep the existing four-row loop.
All builds let workers claim whole chunks of rows on large workloads.

Each paired log contains three samples per build in interleaved order.
Timings and allocation traffic below are native 12-worker medians.
Ratios divide the median from a8b73feb2 by the new median at matching
worker counts and build tags. Fitting and single queries are unchanged
controls. Small differences can reflect scheduling and shared host load.

The external driver uses three calls after warm-up for Python and three
100 ms benchmarks for Go. GOMAXPROCS controls Go workers. The Python
driver uses threadpoolctl and VECLIB_MAXIMUM_THREADS. All prediction
timings include result allocation. The driver checks fitted statistics
with absolute and relative tolerances of 1e-12, log scores and probabilities
to 1e-10 and labels exactly.

## Findings

GoAI led scikit-learn on all 44 comparisons at both worker limits.
Against cached NumPy, GoAI led on 28 of 33 predictions at 12 workers
and 14 of 33 at one worker. At 12 workers the cached control led on
labels for the 64-class case and joint scores on four cases. For the
32-class input, the one-worker joint time in the external run was
648 µs versus 317 µs in the paired run. Treat exact ratios as host
dependent.

Every exported file for all 11 fixtures matched the corresponding
one-worker baseline byte for byte at both worker settings, separately
for native and pure-Go builds. All labels matched scikit-learn.
Maximum absolute differences were below 9.01e-13 for probabilities
and 3.64e-12 for joint scores. Dynamic scheduling added about
56 bytes and two allocations per batch in the 32-class label case.
The ARM64 path also uses 16 KiB of stack scratch per active tile worker.

The longer native binary check measured labels 1.19× faster and joint
scores and probabilities within 1% of the previous build. Single-worker
pixel labels were about 3% slower. The pure-Go wide joint score was
particularly variable at 12 workers, ranging from 186 to 1523 µs
after the change in the 240 ms runs.
A [one-second check](paired-wide.txt) with the same five samples per
build measured 235.46 µs before and 230.02 µs after. This case does
not show a consistent speedup.

## Labels

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| binary | 33.20 | 27.75 | 1.40× | 1.20× | 1.01× | 1.12× | 16512 | 16568 |
| large | 254.90 | 183.89 | 1.21× | 1.39× | 0.95× | 1.12× | 8331 | 8376 |
| many | 127.76 | 78.07 | 1.99× | 1.64× | 1.00× | 1.20× | 16512 | 16568 |
| medium | 88.96 | 76.45 | 1.47× | 1.16× | 1.00× | 1.12× | 16515 | 16571 |
| odd | 27.54 | 22.30 | 1.65× | 1.23× | 1.00× | 1.13× | 4992 | 5048 |
| pixels | 379.12 | 317.87 | 0.92× | 1.19× | 1.03× | 1.09× | 8320 | 8376 |
| short | 2.07 | 1.64 | 1.32× | 1.26× | 1.01× | 0.96× | 1136 | 1136 |
| single | 0.0178 | 0.0176 | 1.03× | 1.01× | 1.07× | 0.97× | 8 | 8 |
| tail | 62.06 | 37.73 | 2.35× | 1.64× | 1.00× | 1.26× | 9600 | 9656 |
| three | 61.06 | 42.28 | 1.85× | 1.44× | 1.00× | 1.20× | 32896 | 32953 |
| wide | 149.02 | 129.35 | 1.06× | 1.15× | 1.01× | 1.14× | 32896 | 32952 |

## Joint log scores

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| binary | 38.29 | 38.63 | 1.05× | 0.99× | 1.01× | 1.05× | 82048 | 82049 |
| large | 291.99 | 229.24 | 1.12× | 1.27× | 0.94× | 1.17× | 551680 | 551744 |
| many | 171.23 | 141.70 | 1.36× | 1.21× | 0.97× | 1.14× | 573573 | 573632 |
| medium | 96.28 | 96.05 | 1.08× | 1.00× | 0.94× | 1.16× | 180352 | 180411 |
| odd | 27.52 | 26.16 | 1.36× | 1.05× | 0.98× | 1.11× | 35456 | 35512 |
| pixels | 387.58 | 322.28 | 0.95× | 1.20× | 1.01× | 1.17× | 109312 | 109368 |
| short | 2.44 | 2.09 | 1.23× | 1.17× | 1.00× | 0.93× | 6384 | 6384 |
| single | 0.0328 | 0.0331 | 1.05× | 0.99× | 1.06× | 0.96× | 40 | 40 |
| tail | 67.76 | 55.70 | 1.64× | 1.22× | 0.95× | 1.12× | 158464 | 158522 |
| three | 75.62 | 73.94 | 1.20× | 1.02× | 1.03× | 1.13× | 196737 | 196795 |
| wide | 154.11 | 138.04 | 0.99× | 1.12× | 1.00× | 1.15× | 229504 | 229561 |

## Probabilities

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| binary | 50.69 | 50.98 | 1.03× | 0.99× | 1.01× | 1.02× | 82048 | 82050 |
| large | 339.32 | 264.28 | 1.08× | 1.28× | 0.94× | 1.21× | 551687 | 551745 |
| many | 225.40 | 191.51 | 1.22× | 1.18× | 0.96× | 1.11× | 573580 | 573636 |
| medium | 108.15 | 112.37 | 1.03× | 0.96× | 0.99× | 1.16× | 180353 | 180411 |
| odd | 34.82 | 32.96 | 1.27× | 1.06× | 0.96× | 1.06× | 35456 | 35512 |
| pixels | 390.29 | 332.67 | 0.94× | 1.17× | 1.02× | 1.12× | 109312 | 109368 |
| short | 5.34 | 4.93 | 1.11× | 1.08× | 1.00× | 0.93× | 6384 | 6384 |
| single | 0.0657 | 0.0655 | 1.08× | 1.00× | 1.01× | 0.96× | 40 | 40 |
| tail | 83.58 | 69.10 | 1.38× | 1.21× | 0.94× | 1.08× | 158464 | 158522 |
| three | 97.50 | 95.24 | 1.12× | 1.02× | 0.95× | 0.98× | 196737 | 196796 |
| wide | 170.51 | 156.62 | 0.93× | 1.09× | 0.97× | 1.13× | 229504 | 229561 |

## Fit control

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| binary | 82.16 | 82.23 | 1.03× | 1.00× | 1.00× | 0.99× | 34928 | 34928 |
| large | 280.49 | 281.69 | 0.94× | 1.00× | 0.94× | 0.96× | 179728 | 179728 |
| many | 69.19 | 70.23 | 0.93× | 0.99× | 0.91× | 0.98× | 53376 | 53376 |
| medium | 138.31 | 140.26 | 0.97× | 0.99× | 0.97× | 0.96× | 46912 | 46912 |
| odd | 37.09 | 37.84 | 1.01× | 0.98× | 0.96× | 0.94× | 16048 | 16048 |
| pixels | 437.14 | 434.69 | 0.93× | 1.01× | 1.01× | 1.04× | 285376 | 285376 |
| short | 7.13 | 7.16 | 1.02× | 1.00× | 0.99× | 0.95× | 5352 | 5352 |
| single | 1.81 | 1.82 | 1.02× | 0.99× | 1.01× | 0.96× | 1584 | 1584 |
| tail | 27.29 | 27.50 | 1.06× | 0.99× | 0.92× | 0.99× | 18592 | 18592 |
| three | 71.75 | 71.56 | 1.03× | 1.00× | 1.00× | 0.99× | 35496 | 35496 |
| wide | 678.79 | 690.16 | 0.99× | 0.98× | 1.01× | 1.01× | 84448 | 84448 |

## scikit-learn and cached NumPy

Independent three-sample medians in microseconds on the same float64
inputs. NumPy coefficients are cached before timing, so this control
has no separate fit measurement. Single-row comparisons include Python
call overhead.

| Case | Operation | GoAI 1 | sklearn 1 | NumPy 1 | GoAI 12 | sklearn 12 | NumPy 12 |
|---|---|---:|---:|---:|---:|---:|---:|
| binary | fit | 81.43 | 738.79 |  | 80.20 | 825.21 |  |
| binary | labels | 37.27 | 229.29 | 78.75 | 27.76 | 242.50 | 84.00 |
| binary | joint | 48.03 | 186.29 | 57.79 | 37.81 | 214.00 | 72.08 |
| binary | proba | 79.55 | 302.17 | 122.88 | 50.84 | 331.62 | 138.79 |
| large | fit | 280.48 | 2715.46 |  | 275.11 | 2990.71 |  |
| large | labels | 968.50 | 6040.58 | 177.75 | 178.86 | 6412.96 | 175.71 |
| large | joint | 1009.60 | 5978.00 | 122.92 | 224.35 | 5966.62 | 126.04 |
| large | proba | 1365.43 | 6531.79 | 402.54 | 260.77 | 6517.83 | 404.50 |
| many | fit | 73.53 | 1356.29 |  | 69.95 | 1443.58 |  |
| many | labels | 251.83 | 2089.50 | 113.29 | 77.25 | 2145.62 | 124.96 |
| many | joint | 648.04 | 2055.79 | 86.21 | 142.70 | 2146.21 | 86.71 |
| many | proba | 572.70 | 2600.67 | 382.50 | 206.35 | 2815.42 | 382.33 |
| medium | fit | 139.62 | 1226.08 |  | 139.55 | 1220.00 |  |
| medium | labels | 204.14 | 1270.58 | 124.62 | 69.48 | 1283.17 | 120.08 |
| medium | joint | 220.63 | 1239.50 | 103.62 | 88.92 | 1237.50 | 98.75 |
| medium | proba | 299.61 | 1532.54 | 227.21 | 104.23 | 1374.62 | 211.50 |
| odd | fit | 37.88 | 522.08 |  | 36.90 | 507.67 |  |
| odd | labels | 25.52 | 206.38 | 36.50 | 22.35 | 215.96 | 35.96 |
| odd | joint | 29.60 | 186.96 | 27.50 | 26.47 | 204.50 | 26.21 |
| odd | proba | 45.95 | 244.46 | 53.25 | 32.93 | 271.12 | 52.62 |
| pixels | fit | 1258.31 | 5138.75 |  | 528.68 | 4637.79 |  |
| pixels | labels | 2057.19 | 9254.33 | 604.25 | 339.92 | 8990.12 | 638.79 |
| pixels | joint | 2051.75 | 9093.58 | 638.04 | 333.53 | 8971.92 | 609.50 |
| pixels | proba | 2082.26 | 9240.67 | 699.46 | 329.20 | 9204.12 | 685.25 |
| short | fit | 7.12 | 309.42 |  | 6.70 | 353.67 |  |
| short | labels | 1.60 | 64.71 | 7.83 | 1.58 | 76.21 | 8.21 |
| short | joint | 2.24 | 60.96 | 5.88 | 2.05 | 71.17 | 6.46 |
| short | proba | 5.04 | 92.21 | 13.46 | 4.70 | 104.17 | 13.58 |
| single | fit | 1.81 | 323.12 |  | 1.80 | 334.42 |  |
| single | labels | 0.0181 | 52.79 | 2.96 | 0.0178 | 66.12 | 3.12 |
| single | joint | 0.0384 | 47.12 | 2.42 | 0.0315 | 53.42 | 2.67 |
| single | proba | 0.0706 | 82.42 | 6.75 | 0.0625 | 89.79 | 6.79 |
| tail | fit | 28.66 | 615.62 |  | 27.64 | 650.46 |  |
| tail | labels | 68.68 | 597.92 | 65.75 | 37.97 | 641.83 | 64.25 |
| tail | joint | 87.06 | 648.54 | 51.00 | 56.51 | 604.25 | 48.92 |
| tail | proba | 154.83 | 804.54 | 141.71 | 69.47 | 782.67 | 144.92 |
| three | fit | 72.74 | 681.25 |  | 71.59 | 750.12 |  |
| three | labels | 80.32 | 476.54 | 178.21 | 42.20 | 513.46 | 170.33 |
| three | joint | 106.06 | 453.67 | 124.00 | 73.94 | 446.17 | 121.21 |
| three | proba | 201.64 | 700.58 | 285.50 | 95.77 | 683.71 | 280.17 |
| wide | fit | 648.21 | 3890.12 |  | 674.36 | 3748.04 |  |
| wide | labels | 604.75 | 2620.46 | 434.71 | 139.92 | 2647.58 | 470.96 |
| wide | joint | 747.91 | 2528.71 | 534.79 | 149.09 | 2621.08 | 414.75 |
| wide | proba | 675.72 | 2784.92 | 566.83 | 163.68 | 2852.75 | 570.71 |
## Longer checks

The 100 ms samples varied even on the unchanged fit control. The table
below retains a separate set of five interleaved measurements per build.
The one-worker native pixel check uses 500 ms per sample. All other
checks use 240 ms. The times are medians in microseconds.

| Build | Workers | Case | Operation | Before | After | Speedup |
|---|---:|---|---|---:|---:|---:|
| native | 1 | pixels | fit | 1184.2060 | 1189.4080 | 1.00× |
| native | 1 | pixels | labels | 1873.8430 | 1921.9470 | 0.97× |
| native | 1 | pixels | joint | 1839.8650 | 1851.2610 | 0.99× |
| native | 1 | pixels | proba | 1878.8690 | 1882.0740 | 1.00× |
| native | 12 | single | fit | 1.7360 | 1.7820 | 0.97× |
| native | 12 | single | labels | 0.0173 | 0.0177 | 0.98× |
| native | 12 | single | joint | 0.0322 | 0.0326 | 0.99× |
| native | 12 | single | proba | 0.0651 | 0.0632 | 1.03× |
| native | 12 | binary | fit | 80.2040 | 79.0310 | 1.01× |
| native | 12 | binary | labels | 33.2380 | 27.9460 | 1.19× |
| native | 12 | binary | joint | 38.4830 | 38.3280 | 1.00× |
| native | 12 | binary | proba | 50.7530 | 51.2290 | 0.99× |
| native | 12 | many | fit | 68.1520 | 67.5590 | 1.01× |
| native | 12 | many | labels | 125.6040 | 79.1230 | 1.59× |
| native | 12 | many | joint | 170.0270 | 145.9650 | 1.16× |
| native | 12 | many | proba | 221.5750 | 196.9070 | 1.13× |
| native | 12 | pixels | fit | 423.7070 | 421.1980 | 1.01× |
| native | 12 | pixels | labels | 378.5010 | 321.8380 | 1.18× |
| native | 12 | pixels | joint | 386.3340 | 324.4080 | 1.19× |
| native | 12 | pixels | proba | 396.5960 | 327.3700 | 1.21× |
| purego | 1 | odd | fit | 42.6580 | 42.2630 | 1.01× |
| purego | 1 | odd | labels | 48.8080 | 49.2350 | 0.99× |
| purego | 1 | odd | joint | 44.0270 | 43.6180 | 1.01× |
| purego | 1 | odd | proba | 58.6160 | 59.0540 | 0.99× |
| purego | 1 | many | fit | 96.7720 | 97.5500 | 0.99× |
| purego | 1 | many | labels | 653.7230 | 649.5340 | 1.01× |
| purego | 1 | many | joint | 590.8770 | 590.8370 | 1.00× |
| purego | 1 | many | proba | 839.5700 | 843.2710 | 1.00× |
| purego | 1 | wide | fit | 1203.4530 | 1221.0250 | 0.99× |
| purego | 1 | wide | labels | 978.4190 | 981.9620 | 1.00× |
| purego | 1 | wide | joint | 921.1210 | 923.4070 | 1.00× |
| purego | 1 | wide | proba | 1012.7920 | 1008.8270 | 1.00× |
| purego | 12 | wide | fit | 1316.8620 | 1338.1010 | 0.98× |
| purego | 12 | wide | labels | 216.1700 | 219.4350 | 0.99× |
| purego | 12 | wide | joint | 222.8820 | 279.6370 | 0.80× |
| purego | 12 | wide | proba | 241.0450 | 257.5490 | 0.94× |

## Reproduction

Run at the repository root with scikit-learn, NumPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" a8b73feb2
cp classic/nb_workload_test.go "$tmp/base/classic/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before.test")
  go test -tags "$tag" -c ./classic -o "$tmp/after.test"
  mkdir -p "$tmp/before" "$tmp/after"
  GOAI_NB_DIR="$tmp/before" GOMAXPROCS=1 "$tmp/before.test" -test.run '^TestExportNBWorkload$'
  for w in 1 12; do
    GOAI_NB_DIR="$tmp/after" GOMAXPROCS=$w "$tmp/after.test" -test.run '^TestExportNBWorkload$'
    diff -qr "$tmp/before" "$tmp/after"
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkNBWorkload$' -test.benchmem -test.benchtime=100ms
    done
    if [ -z "$tag" ]; then
      VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/gaussian_nb_compare.py "$tmp/after.test" --workers "$w"
    fi
  done
  if [ -z "$tag" ]; then
    for phase in before after after before before after after before before after; do
      echo "$phase"
      GOMAXPROCS=1 "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkNBWorkload$/^pixels$' -test.benchmem -test.benchtime=500ms
    done
  fi
  if [ -z "$tag" ]; then
    configs=native
  else
    configs="pure1 pure12"
    for phase in before after after before before after after before before after; do
      echo "$phase"
      GOMAXPROCS=12 "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkNBWorkload$/^wide$/^joint$' -test.benchmem -test.benchtime=1s
    done
  fi
  for config in $configs; do
    w=12
    case "$config" in
      native) cases='single|binary|many|pixels' ;;
      pure1) w=1; cases='odd|many|wide' ;;
      pure12) cases='wide' ;;
    esac
    for phase in before after after before before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase.test" -test.run '^$' -test.bench "^BenchmarkNBWorkload$/^($cases)$" -test.benchmem -test.benchtime=240ms
    done
  done
done
git -C "$tmp/base" restore classic/nb_workload_test.go
git worktree remove "$tmp/base"
```
