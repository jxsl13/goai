# Single-pass Gaussian mixture evaluation

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
NumPy 2.5.1 and SciPy 1.18.0. All [eleven fitted models](../m2-mixture-groups-20261231/README.md)
use separate training and query sets. Timings exclude fitting.

GaussianMixture.EvaluateInto accepts any combination of log likelihoods,
flat row-major posterior probabilities and component labels. The
calculation visits each sample and component once. It rereads public
weights on each call and breaks ties by first maximum. ARM64 also
shares loads between diagonal components and skips exponentials that
round to zero on rows with widely separated log probabilities.

## Three requested outputs

Medians in microseconds over five interleaved 100 ms samples. Separate
calls ScoreSamples, PredictProba and Predict on the prior revision.
Combined calls EvaluateInto once with three newly allocated slices.
Reuse supplies the same destination buffers on every iteration.
Speedups divide separate by combined times at matching build tags and
worker limits. Memory columns report native bytes per call and reuse
allocations per call. The single-component label function already
avoids evaluating densities.

Logs cover [native one](paired-1.txt), [native 12](paired-12.txt),
[purego one](pairedpurego-1.txt) and [purego 12](pairedpurego-12.txt).

| Case | Workers | Separate | Combined | Speedup | Pure Go speedup | Reuse | Separate B/op | Combined B/op | Reuse B/op | Reuse allocs/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| single | 1 | 77.67 | 40.46 | 1.92× | 2.00× | 37.69 | 52179 | 24577 | 0 | 0 |
| diag | 1 | 297.87 | 152.33 | 1.96× | 2.07× | 143.64 | 148041 | 98310 | 0 | 0 |
| multi | 1 | 407.08 | 174.47 | 2.33× | 2.45× | 169.24 | 109862 | 81923 | 0 | 0 |
| wide | 1 | 383.42 | 137.58 | 2.79× | 2.68× | 136.93 | 76995 | 49153 | 0 | 0 |
| small | 1 | 31.08 | 16.46 | 1.89× | 2.02× | 15.76 | 18216 | 11136 | 0 | 0 |
| full | 1 | 297.21 | 130.24 | 2.28× | 2.61× | 125.67 | 76996 | 49154 | 0 | 0 |
| odd | 1 | 145.36 | 59.52 | 2.44× | 2.73× | 57.80 | 22641 | 15488 | 0 | 0 |
| dense | 1 | 1232.81 | 442.92 | 2.78× | 2.89× | 439.02 | 76996 | 49154 | 0 | 0 |
| separated | 1 | 731.68 | 255.93 | 2.86× | 2.95× | 249.08 | 109863 | 81925 | 0 | 0 |
| paired | 1 | 797.06 | 278.52 | 2.86× | 2.90× | 272.06 | 109863 | 81924 | 0 | 0 |
| islands | 1 | 733.96 | 256.96 | 2.86× | 2.85× | 249.15 | 175591 | 147460 | 0 | 0 |
| single | 12 | 61.29 | 30.90 | 1.98× | 1.99× | 27.94 | 52972 | 25004 | 184 | 3 |
| diag | 12 | 163.17 | 72.30 | 2.26× | 2.31× | 58.50 | 149712 | 99804 | 210 | 3 |
| multi | 12 | 187.31 | 74.49 | 2.51× | 2.64× | 64.78 | 113868 | 85275 | 247 | 3 |
| wide | 12 | 173.46 | 62.82 | 2.76× | 2.75× | 57.23 | 79947 | 51333 | 231 | 3 |
| small | 12 | 30.28 | 16.48 | 1.84× | 2.03× | 15.83 | 18226 | 11142 | 0 | 0 |
| full | 12 | 154.58 | 60.26 | 2.57× | 2.75× | 55.28 | 77927 | 49949 | 213 | 3 |
| odd | 12 | 96.84 | 37.36 | 2.59× | 2.82× | 35.46 | 23076 | 15862 | 224 | 3 |
| dense | 12 | 315.32 | 113.12 | 2.79× | 2.92× | 107.86 | 79219 | 50667 | 209 | 3 |
| separated | 12 | 253.32 | 89.70 | 2.82× | 2.92× | 79.64 | 112486 | 83947 | 245 | 3 |
| paired | 12 | 261.55 | 91.87 | 2.85× | 2.88× | 81.69 | 112085 | 83873 | 241 | 3 |
| islands | 12 | 255.50 | 90.07 | 2.84× | 2.77× | 79.95 | 179933 | 151260 | 305 | 3 |

Across these cases the combined call was 1.84–2.86× faster than
requesting all three outputs separately. With reusable destinations,
one worker recorded zero allocations per call after warm-up.
Parallel dispatch and shared log weights still incurred allocations.

## External single-pass comparison

The [driver](../../../mixture_compare.py) installs GoAI's fitted
parameters in scikit-learn. It uses scikit-learn's private
`_estimate_log_prob_resp` method to obtain log likelihoods and log
responsibilities together. NumPy exponentiates the latter in place
and computes the first maximum per row. The private API may change
in other releases. Both sides include output allocation.

The [one-worker](combined-1.csv) and [12-worker](combined-12.csv)
files give five-sample medians for 100 ms Go runs and warmed Python
calls. GOMAXPROCS, VECLIB_MAXIMUM_THREADS and threadpoolctl limit
concurrency. Fit iteration counts and likelihoods describe the eight-step
fixture setup. Some fits reached the cap with convergence warnings.

| Case | Workers | GoAI µs | scikit-learn µs | scikit-learn / GoAI |
|---|---:|---:|---:|---:|
| dense | 1 | 435.58 | 526.58 | 1.21× |
| diag | 1 | 149.64 | 321.38 | 2.15× |
| full | 1 | 128.58 | 318.46 | 2.48× |
| islands | 1 | 252.73 | 275.67 | 1.09× |
| multi | 1 | 171.49 | 233.46 | 1.36× |
| odd | 1 | 57.83 | 180.46 | 3.12× |
| paired | 1 | 274.60 | 564.38 | 2.06× |
| separated | 1 | 251.54 | 553.50 | 2.20× |
| single | 1 | 39.07 | 102.62 | 2.63× |
| small | 1 | 16.55 | 95.75 | 5.78× |
| wide | 1 | 137.52 | 230.75 | 1.68× |
| dense | 12 | 113.21 | 557.50 | 4.92× |
| diag | 12 | 72.95 | 340.08 | 4.66× |
| full | 12 | 60.85 | 341.62 | 5.61× |
| islands | 12 | 90.39 | 294.04 | 3.25× |
| multi | 12 | 75.04 | 251.04 | 3.35× |
| odd | 12 | 37.18 | 202.79 | 5.45× |
| paired | 12 | 91.67 | 612.25 | 6.68× |
| separated | 12 | 89.15 | 603.00 | 6.76× |
| single | 12 | 30.35 | 110.67 | 3.65× |
| small | 12 | 16.45 | 101.58 | 6.17× |
| wide | 12 | 62.91 | 243.17 | 3.87× |

All eleven workloads matched baseline exports byte for byte within
each build mode and worker limit. The export test verifies all three
combined outputs against their separate calls. Labels matched
scikit-learn exactly and maximum absolute score or probability error
was below 1.48e-11. The narrowest measured lead was 1.09× on islands
at one worker. These results depend on hardware and workload.

## Existing API controls

The [one-worker](controls-1.txt) and [12-worker](controls-12.txt)
logs include three interleaved 100 ms samples for individual calls.
Single-worker islands posterior evaluation fell from 268.83 to
224.76 µs. Full-covariance dense medians differed by less than 1%.

| Case | Workers | Before µs | After µs | Speedup |
|---|---:|---:|---:|---:|
| multi/fit | 1 | 7554.54 | 7478.34 | 1.01× |
| multi/score | 1 | 145.66 | 143.58 | 1.01× |
| multi/proba | 1 | 140.62 | 136.10 | 1.03× |
| multi/labels | 1 | 114.39 | 102.48 | 1.12× |
| wide/fit | 1 | 2349.31 | 2318.26 | 1.01× |
| wide/score | 1 | 133.50 | 126.02 | 1.06× |
| wide/proba | 1 | 131.47 | 123.93 | 1.06× |
| wide/labels | 1 | 112.53 | 104.57 | 1.08× |
| dense/fit | 1 | 32445.31 | 32509.92 | 1.00× |
| dense/score | 1 | 411.47 | 412.61 | 1.00× |
| dense/proba | 1 | 403.72 | 405.39 | 1.00× |
| dense/labels | 1 | 383.43 | 382.80 | 1.00× |
| islands/fit | 1 | 17370.69 | 15993.16 | 1.09× |
| islands/score | 1 | 268.13 | 226.29 | 1.18× |
| islands/proba | 1 | 268.83 | 224.76 | 1.20× |
| islands/labels | 1 | 194.44 | 182.83 | 1.06× |
| multi/fit | 12 | 4092.13 | 4064.72 | 1.01× |
| multi/score | 12 | 62.69 | 60.81 | 1.03× |
| multi/proba | 12 | 71.23 | 68.84 | 1.03× |
| multi/labels | 12 | 52.03 | 49.87 | 1.04× |
| wide/fit | 12 | 1402.94 | 1400.80 | 1.00× |
| wide/score | 12 | 58.08 | 55.87 | 1.04× |
| wide/proba | 12 | 62.51 | 59.46 | 1.05× |
| wide/labels | 12 | 53.09 | 50.36 | 1.05× |
| dense/fit | 12 | 9767.22 | 9786.46 | 1.00× |
| dense/score | 12 | 104.52 | 104.99 | 1.00× |
| dense/proba | 12 | 108.50 | 108.27 | 1.00× |
| dense/labels | 12 | 101.75 | 101.08 | 1.01× |
| islands/fit | 12 | 7784.15 | 7590.31 | 1.03× |
| islands/score | 12 | 83.64 | 78.92 | 1.06× |
| islands/proba | 12 | 97.73 | 91.36 | 1.07× |
| islands/labels | 12 | 75.78 | 70.89 | 1.07× |

## Reproduction

Run at the repository root with scikit-learn, SciPy, NumPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 9209f0928
cp classic/mixture_outputs_test.go "$tmp/base/classic/"
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o $tmp/after$tag.test
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_MIXTURE_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportMixture$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after after before before after;do
   echo "$phase"
   bench=Separate
   if [ "$phase" = after ];then bench=Combined;fi
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench "^BenchmarkMixture${bench}$" -test.benchmem -test.benchtime=100ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 for phase in before after after before before after;do
  echo "$phase"
  GOMAXPROCS=$w $tmp/$phase.test -test.run '^$' -test.bench '^BenchmarkMixtureWorkload$/(dense|multi|islands|wide)/' -test.benchmem -test.benchtime=100ms
 done >$tmp/controls-$w.txt
 VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/mixture_compare.py $tmp/after.test --workers "$w" --rounds 5 --combined >$tmp/combined-$w.csv
done
rm "$tmp/base/classic/mixture_outputs_test.go"
git worktree remove "$tmp/base"
```
