# Short continuous SVC queries

Apple M2 Pro, darwin/arm64, Go 1.27.5, Python 3.14.7, NumPy 2.5.1,
SciPy 1.18.0 and scikit-learn 1.9.0. The [driver](../../../../../testdata/bench_svc_short.py)
uses seeded Gaussian features and the sign of a noisy linear combination
of the first two features as labels. Queries are separate draws.
Gamma is the reciprocal of the feature count. C is 0.01 for the linear
case and 1 elsewhere. The polynomial kernel uses degree three and
zero offset.

| Case | Train rows | Features | Kernel |
|---|---:|---:|---|
| small | 128 | 16 | RBF |
| continuous | 512 | 64 | RBF |
| linear | 1024 | 128 | Linear |
| poly | 513 | 127 | Polynomial |
| medium | 1024 | 256 | RBF |
| image | 513 | 784 | RBF |
| wide | 1024 | 1024 | RBF |

## Scoring and storage

For up to 16 queries on large models, workers can compute separate
ranges of support-vector kernels. The final reduction applies the
coefficients in model order. Scratch space is capped at 1 MiB per
call on this path and can be reused. Native ARM64 handles 8–16
queries by splitting four-support tiles between workers.

On ARM64, WithSVMPackedSupports(true) can also store a transposed
copy of complete groups of eight supports during Fit. This option is
off by default. It targets repeated short queries, particularly
single-row scoring. It adds up to 8 MiB of retained storage and
avoids a first-query packing cost. The table reports the actual
extra payload and median fit time in milliseconds. Each method uses
three samples with a 120 ms target. Fit times include the solver
and can vary more than the cost of the additional copy.

| Case | Workers | Supports | Default ms | Packed ms | Extra bytes |
|---|---:|---:|---:|---:|---:|
| small | 1 | 112 | 0.108 | 0.115 | 14336 |
| continuous | 1 | 462 | 2.868 | 3.044 | 233472 |
| linear | 1 | 705 | 25.625 | 25.902 | 720896 |
| poly | 1 | 513 | 5.050 | 5.129 | 520192 |
| medium | 1 | 991 | 33.192 | 34.366 | 2015232 |
| image | 1 | 513 | 24.268 | 25.553 | 3211264 |
| wide | 1 | 1023 | 126.394 | 132.553 | 8323072 |
| small | 12 | 112 | 0.103 | 0.104 | 14336 |
| continuous | 12 | 462 | 4.540 | 4.597 | 233472 |
| linear | 12 | 705 | 29.804 | 29.897 | 720896 |
| poly | 12 | 513 | 5.072 | 5.101 | 520192 |
| medium | 12 | 991 | 39.613 | 38.780 | 2015232 |
| image | 12 | 513 | 30.558 | 31.270 | 3211264 |
| wide | 12 | 1023 | 94.664 | 95.534 | 8323072 |

## Decision function timings

Each q suffix gives the number of query rows. Times are median
microseconds per batch. Before and after use default native builds,
with three interleaved 100 ms samples. Speedup divides old by new
at matching worker limits and build tags. Packed uses the opt-in
model with three 120 ms samples. B/op is total allocated bytes per
default call including the result. See the [one-worker](paired-1.txt)
and [12-worker](paired-12.txt) logs, [purego one](pairedpurego-1.txt),
[purego 12](pairedpurego-12.txt), [packed one](packed-1.txt) and
[packed 12](packed-12.txt).

The [one-worker](compare-1.csv) and [12-worker](compare-12.csv)
external timings use seven warmed calls. scikit-learn fits its own
SVC. NumPy uses the exported GoAI support vectors and coefficients.
It scores the linear kernel with a precomputed primal vector and
forms the nonlinear kernels from matrix products. For RBF, a second
comparison uses SciPy cdist with squared Euclidean distance followed
by NumPy exponentiation and reduction. Timings include result
allocation and exclude fitting. GOMAXPROCS, VECLIB_MAXIMUM_THREADS
and threadpoolctl limit concurrency.

| Case | Workers | Before µs | After µs | Speedup | Pure Go speedup | Packed µs | B/op | sklearn µs | NumPy µs | SciPy + NumPy µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small/q1 | 1 | 0.59 | 0.60 | 0.99× | 0.96× | 0.49 | 8 | 67.29 | 5.92 | 4.21 |
| small/q4 | 1 | 3.71 | 3.73 | 0.99× | 0.94× | 4.07 | 32 | 73.33 | 9.58 | 6.25 |
| small/q16 | 1 | 6.39 | 6.33 | 1.01× | 0.98× | 6.87 | 128 | 115.38 | 16.04 | 14.38 |
| small/q128 | 1 | 45.25 | 44.89 | 1.01× | 0.98× |  | 1024 | 521.92 | 72.29 | 93.38 |
| continuous/q1 | 1 | 6.00 | 5.97 | 1.00× | 0.94× | 4.99 | 8 | 84.17 | 11.08 | 11.54 |
| continuous/q4 | 1 | 28.56 | 28.47 | 1.00× | 0.98× | 30.81 | 32 | 149.92 | 22.04 | 35.96 |
| continuous/q16 | 1 | 55.17 | 55.27 | 1.00× | 0.98× | 58.19 | 128 | 423.58 | 49.75 | 135.29 |
| continuous/q128 | 1 | 437.35 | 431.97 | 1.01× | 0.98× |  | 1024 | 3029.83 | 239.62 | 1056.54 |
| linear/q1 | 1 | 15.18 | 15.08 | 1.01× | 0.94× | 9.84 | 8 | 78.21 | 1.08 |  |
| linear/q4 | 1 | 40.16 | 40.13 | 1.00× | 0.90× | 38.39 | 32 | 139.67 | 1.25 |  |
| linear/q16 | 1 | 77.94 | 78.24 | 1.00× | 0.89× | 75.44 | 128 | 393.08 | 1.29 |  |
| linear/q128 | 1 | 615.42 | 614.26 | 1.00× | 0.90× |  | 1024 | 2664.67 | 2.58 |  |
| poly/q1 | 1 | 12.30 | 12.28 | 1.00× | 0.93× | 8.29 | 8 | 76.04 | 16.29 |  |
| poly/q4 | 1 | 38.22 | 37.70 | 1.01× | 0.95× | 37.09 | 32 | 119.62 | 40.12 |  |
| poly/q16 | 1 | 73.31 | 72.27 | 1.01× | 0.96× | 79.64 | 128 | 311.96 | 107.21 |  |
| poly/q128 | 1 | 577.40 | 566.01 | 1.02× | 0.98× |  | 1024 | 2118.79 | 769.25 |  |
| medium/q1 | 1 | 44.40 | 44.68 | 0.99× | 1.00× | 30.43 | 8 | 153.21 | 22.50 | 81.08 |
| medium/q4 | 1 | 198.09 | 194.38 | 1.02× | 1.00× | 194.73 | 32 | 426.88 | 71.04 | 250.96 |
| medium/q16 | 1 | 388.06 | 384.26 | 1.01× | 1.00× | 388.56 | 128 | 1580.17 | 118.25 | 1000.00 |
| medium/q128 | 1 | 3110.15 | 3041.87 | 1.02× | 0.99× |  | 1024 | 12203.75 | 683.83 | 9165.58 |
| image/q1 | 1 | 65.84 | 64.50 | 1.02× | 0.99× | 53.09 | 8 | 191.83 | 25.92 | 99.46 |
| image/q4 | 1 | 293.86 | 288.98 | 1.02× | 0.99× | 298.57 | 32 | 579.12 | 89.08 | 383.21 |
| image/q16 | 1 | 584.90 | 580.77 | 1.01× | 0.99× | 588.21 | 128 | 2230.92 | 111.29 | 1552.79 |
| image/q128 | 1 | 4660.39 | 4624.19 | 1.01× | 0.99× |  | 1024 | 17078.54 | 650.17 | 12341.88 |
| wide/q1 | 1 | 172.31 | 175.55 | 0.98× | 1.00× | 131.08 | 8 | 800.58 | 43.12 | 253.38 |
| wide/q4 | 1 | 759.48 | 765.04 | 0.99× | 0.99× | 776.65 | 32 | 2706.29 | 226.29 | 1008.38 |
| wide/q16 | 1 | 1522.33 | 1500.72 | 1.01× | 0.99× | 1567.27 | 128 | 10600.96 | 271.38 | 4073.42 |
| wide/q128 | 1 | 12174.23 | 12001.53 | 1.01× | 0.97× |  | 1024 | 84738.92 | 1587.88 | 33877.96 |
| small/q1 | 12 | 0.59 | 0.60 | 0.98× | 0.92× | 0.48 | 8 | 66.54 | 5.92 | 4.25 |
| small/q4 | 12 | 3.69 | 3.66 | 1.01× | 0.89× | 3.68 | 32 | 74.29 | 9.83 | 6.25 |
| small/q16 | 12 | 6.38 | 6.31 | 1.01× | 0.94× | 6.32 | 128 | 115.42 | 16.00 | 14.25 |
| small/q128 | 12 | 44.62 | 44.30 | 1.01× | 1.10× |  | 1136 | 563.67 | 78.29 | 92.67 |
| continuous/q1 | 12 | 5.99 | 5.98 | 1.00× | 0.89× | 4.38 | 8 | 82.12 | 11.54 | 11.75 |
| continuous/q4 | 12 | 28.48 | 28.25 | 1.01× | 0.91× | 28.25 | 32 | 152.00 | 22.38 | 36.62 |
| continuous/q16 | 12 | 59.50 | 57.38 | 1.04× | 1.02× | 57.42 | 240 | 411.33 | 53.25 | 131.79 |
| continuous/q128 | 12 | 180.35 | 181.35 | 0.99× | 1.01× |  | 1152 | 3076.83 | 253.08 | 1065.96 |
| linear/q1 | 12 | 15.19 | 15.10 | 1.01× | 1.05× | 10.01 | 8 | 80.17 | 1.08 |  |
| linear/q4 | 12 | 39.05 | 38.72 | 1.01× | 1.05× | 38.92 | 32 | 140.04 | 1.17 |  |
| linear/q16 | 12 | 73.93 | 72.86 | 1.01× | 0.94× | 72.28 | 240 | 374.29 | 1.29 |  |
| linear/q128 | 12 | 222.70 | 222.73 | 1.00× | 0.95× |  | 1145 | 2667.17 | 2.58 |  |
| poly/q1 | 12 | 12.30 | 12.33 | 1.00× | 1.02× | 8.22 | 8 | 75.83 | 38.08 |  |
| poly/q4 | 12 | 37.67 | 37.60 | 1.00× | 1.03× | 37.22 | 32 | 124.67 | 42.00 |  |
| poly/q16 | 12 | 70.41 | 70.28 | 1.00× | 0.94× | 70.33 | 240 | 299.88 | 106.50 |  |
| poly/q128 | 12 | 214.94 | 211.74 | 1.02× | 0.94× |  | 1136 | 2105.50 | 790.62 |  |
| medium/q1 | 12 | 44.65 | 44.98 | 0.99× | 1.01× | 30.06 | 8 | 154.79 | 22.62 | 74.46 |
| medium/q4 | 12 | 194.52 | 112.09 | 1.74× | 2.41× | 94.61 | 216 | 464.88 | 70.83 | 247.04 |
| medium/q16 | 12 | 264.22 | 224.60 | 1.18× | 1.85× | 222.41 | 596 | 1629.42 | 110.62 | 995.29 |
| medium/q128 | 12 | 827.07 | 827.36 | 1.00× | 0.97× |  | 1173 | 12290.50 | 792.21 | 7989.54 |
| image/q1 | 12 | 64.79 | 52.80 | 1.23× | 1.65× | 41.51 | 162 | 191.21 | 24.88 | 99.58 |
| image/q4 | 12 | 293.29 | 130.50 | 2.25× | 2.49× | 104.50 | 205 | 610.92 | 88.79 | 388.17 |
| image/q16 | 12 | 381.91 | 302.75 | 1.26× | 1.90× | 297.43 | 711 | 2187.25 | 121.00 | 1523.38 |
| image/q128 | 12 | 1177.19 | 1166.37 | 1.01× | 0.90× |  | 1137 | 17493.92 | 554.29 | 12288.50 |
| wide/q1 | 12 | 176.01 | 98.58 | 1.79× | 2.28× | 82.16 | 169 | 719.75 | 43.21 | 335.58 |
| wide/q4 | 12 | 760.05 | 269.11 | 2.82× | 2.96× | 217.62 | 262 | 2766.00 | 209.75 | 1019.08 |
| wide/q16 | 12 | 939.20 | 522.63 | 1.80× | 2.25× | 523.48 | 1438 | 10583.75 | 313.33 | 4152.33 |
| wide/q128 | 12 | 2561.94 | 2674.73 | 0.96× | 0.93× |  | 1136 | 86114.58 | 1246.92 | 33537.71 |

## Results and limitations

Four 1024-feature queries on 12 workers improved from 760 to 269 µs
with default settings. Packing reduced the time to 218 µs at an extra
8,323,072 bytes of model storage. Direct NumPy took 210 µs. NumPy
also led on the linear primal calculation and several large batches.
The default wide 128-query control took about 4% longer. Some purego
controls slowed by about 10%. The one-worker wide single query took
176 µs by default and 131 µs with packing.

The [continuous control from the previous comparison](control.txt)
used a different seed and model. This repeat interleaved five 250 ms
samples each at 12 workers. Scoring 128 rows took 170.33 µs on
95cca713a, 170.60 µs on c05b04f11 and 170.14 µs with this change.
The earlier 10% regression did not reproduce here. Individual times
on the shared host varied substantially.

All seven working-set reports matched the baseline byte for byte
within each worker limit and build mode on native and purego.
Default and opt-in models reproduced the full-batch scores exactly
on eleven query lengths at both worker limits in native, purego and
experimental SIMD builds. Tests also cover concurrent callers,
partial support groups, nonfinite features and refitting.

Maximum absolute error against the same-parameter references was
below 2.21e-14. The separately fitted scikit-learn models agreed
on the sign of every measured decision. Maximum absolute score
difference was below 0.00345 and GoAI KKT gaps were below 0.001.

## Reproduction

Run at repository root with scikit-learn, NumPy, SciPy and threadpoolctl
installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" c05b04f11
git worktree add --detach "$tmp/old" 95cca713a
(cd "$tmp/old" && go test -c ./classic -o "$tmp/old.test")
git worktree remove "$tmp/old"
cp classic/svm_short_bench_test.go "$tmp/base/classic/"
python3 testdata/bench_svc_short.py "$tmp/short.json"
python3 testdata/bench_svc_binary.py "$tmp/cases.json"
mkdir "$tmp/before" "$tmp/after"
export GOAI_SVC_CASES=$tmp/short.json
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o $tmp/after$tag.test
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_SVC_OUTPUT=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestSVCWorkingSetReport$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkSVCShort$/.*/^q(1|4|16|128)$' -test.benchmem -test.benchtime=100ms
  done >$tmp/paired$tag-$w.txt
  if [ -z "$tag" ];then
   GOMAXPROCS=$w $tmp/after.test -test.run '^$' -test.bench '^Benchmark(SVCPackedShort|SVCWorkingSets)$' -test.benchmem -test.benchtime=120ms -test.count=3 >$tmp/packed-$w.txt
  fi
 done
done
for phase in old before after after before old old before after after before old old before after;do
 echo "$phase"
 GOMAXPROCS=12 GOAI_SVC_CASES=$tmp/cases.json $tmp/$phase.test -test.run '^$' -test.bench '^BenchmarkSVCPrediction$/continuous/' -test.benchtime=250ms
done >$tmp/control.txt
for w in 1 12;do
 GOMAXPROCS=$w GOAI_SVC_OUTPUT=$tmp/after $tmp/after.test -test.run '^TestSVCWorkingSetReport$'
 VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_svc_short.py $tmp/short.json --reports $tmp/after --workers $w >$tmp/compare-$w.csv
done
for tag in '' purego simd;do
 if [ "$tag" = simd ];then
  GOEXPERIMENT=simd go test -c ./classic -o "$tmp/valid.test"
 else
  go test -tags "$tag" -c ./classic -o "$tmp/valid.test"
 fi
 for w in 1 12;do
  GOMAXPROCS=$w "$tmp/valid.test" -test.run '^TestSVCShortFixtures$'
 done
done
rm "$tmp/base/classic/svm_short_bench_test.go"
git worktree remove "$tmp/base"
```
