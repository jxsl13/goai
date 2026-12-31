# K-means nearest centers and ordered centroid updates

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0
and NumPy 2.5.1. Baseline 3fd26d844.

## Method

The [workload fixtures](../../../../../classic/lloyd_workload_test.go)
use float64 Gaussian observations around seeded centers. The first
k samples initialize all three implementations. Each fit uses one
initialization and the same iteration cap. The separate
[geometry controls](../../../../../classic/lloyd_test.go) use spatialData
with a 100-step cap. All timings exclude fixture generation and export.

Paired runs use five interleaved samples per build with a 120 ms
target. The times and allocations are native 12-worker medians.
Ratios divide old by new median at matching worker limits and build
tags. Pure denotes purego. Absolute timings on a shared machine
vary with load, particularly for very short or parallel fits.

The [external driver](../../../lloyd_compare.py) measures five 100 ms
Go samples and five scikit-learn fits after warm-up, reporting medians.
The Python call includes estimator construction and uses tol=0.
GOMAXPROCS sets Go concurrency. VECLIB_MAXIMUM_THREADS and threadpoolctl
set native thread limits. Actual worker utilization varies by workload.

The driver verifies the returned Go centers against the means of their
assigned observations, checks both scikit-learn center arrays and
requires identical labels for runs that stop before the cap. The CSV
files give the scikit-learn Lloyd iteration count, maximum center
difference, differing label count and relative inertia difference.
GoAI returns the labels used to form its final means. When the solver
hits the cap, scikit-learn performs a final reassignment to those means.
This distinction can change labels and inertia even when centers agree.

## Results and limitations

GoAI led Lloyd and Elkan on all ten fixtures at both worker limits.
On 16384×32 with 32 centers the external comparison measured 42.12 ms
against 52.51 ms for Lloyd at one worker, and 13.90 ms against 38.77 ms
at 12 workers. At 12 workers the paired Go median fell from 22.47 to
13.17 ms. All 17 native medians improved at both worker counts. Some
single-worker portable controls were up to 2% slower.

All ten Go exports matched the baseline byte for byte with both build
tags at both worker limits. The largest absolute center difference
against scikit-learn was below 1.07e-14. On the one-step and eight-step
fixtures the extra scikit-learn assignment changed 1143 and 150 labels
respectively. Relative inertia differences were 2.81% and 0.067%.
The two implementations therefore timed slightly different work on
these capped fixtures. All other labels agreed.

For eligible inputs GoAI scores four observations at a time and
retains the best two scores to certify unchanged assignments. The
first center still wins ties. For large parallel centroid updates,
a stable counting sort groups observation indices by label so workers
can sum whole clusters in the original sample order. This adds an
index per observation and an offset per cluster. On the 32-center
fixture at 12 workers, allocation traffic rose from 421 to 553 kB
per fit and allocations from 105 to 168. The one-step fixture
avoided the full score matrix and input copy, reducing allocation
traffic from 1.09 MB to 106 kB.

## Paired Go benchmarks

| Fixture | Old ms | New ms | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op | Old allocs | New allocs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n256_d2_k3 | 0.004147 | 0.003651 | 1.11× | 1.14× | 1.03× | 1.00× | 6801 | 6825 | 14 | 15 |
| n2000_d20_k3 | 0.118970 | 0.084770 | 1.35× | 1.40× | 0.99× | 1.00× | 51886 | 51849 | 17 | 15 |
| n4000_d20_k8 | 1.783173 | 1.355234 | 1.35× | 1.32× | 2.04× | 1.31× | 103332 | 103333 | 50 | 50 |
| n4096_d16_k16 | 2.770488 | 1.951483 | 1.53× | 1.42× | 1.99× | 1.36× | 106134 | 106132 | 65 | 65 |
| n16384_d32_k32 | 27.722742 | 17.409845 | 2.08× | 1.59× | 1.93× | 2.68× | 424440 | 556456 | 139 | 232 |
| n8192_d128_k8 | 11.518997 | 8.198539 | 1.52× | 1.41× | 0.99× | 1.81× | 222560 | 288960 | 62 | 106 |
| n4096_d4_k64 | 3.719093 | 2.337275 | 2.49× | 1.59× | 1.91× | 1.39× | 108835 | 108835 | 122 | 122 |
| tiny | 0.005078 | 0.004460 | 1.11× | 1.14× | 0.98× | 1.00× | 3729 | 3753 | 14 | 15 |
| plane | 4.587238 | 3.529184 | 1.95× | 1.30× | 1.80× | 1.26× | 199920 | 199916 | 119 | 119 |
| low | 2.695057 | 1.590240 | 2.29× | 1.69× | 2.02× | 1.46× | 108576 | 108577 | 106 | 106 |
| overlap | 5.590717 | 3.946556 | 1.29× | 1.42× | 2.08× | 1.35× | 104240 | 104240 | 107 | 107 |
| separated | 0.153922 | 0.119672 | 1.46× | 1.29× | 1.37× | 1.28× | 102881 | 102881 | 22 | 22 |
| many | 22.465396 | 13.166192 | 1.63× | 1.71× | 1.58× | 2.38× | 420752 | 553185 | 105 | 168 |
| wide | 32.221542 | 18.226161 | 1.16× | 1.77× | 1.00× | 2.11× | 223488 | 290832 | 120 | 223 |
| odd | 6.889725 | 5.340897 | 2.26× | 1.29× | 2.16× | 1.39× | 138032 | 138032 | 91 | 91 |
| singleStep | 0.197932 | 0.105983 | 1.61× | 1.87× | 1.65× | 1.95× | 1093994 | 105553 | 45 | 29 |
| partial | 0.890173 | 0.528671 | 1.23× | 1.68× | 1.56× | 1.81× | 1113809 | 105665 | 104 | 36 |

## External comparison at a worker limit of 1

| Fixture | Rows × features | Centers | Cap | GoAI ms | Lloyd ms | Elkan ms | Label differences | Relative inertia error |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| low | 4096×4 | 64 | 100 | 2.79698 | 10.59083 | 25.15700 | 0 | 8.88e-16 |
| many | 16384×32 | 32 | 100 | 42.12235 | 52.51158 | 97.24754 | 0 | 3.55e-15 |
| odd | 4099×37 | 13 | 100 | 7.38916 | 12.25212 | 20.21717 | 0 | 4e-15 |
| overlap | 4000×20 | 8 | 100 | 4.45494 | 9.60867 | 15.55329 | 0 | 1.11e-15 |
| partial | 4096×16 | 16 | 8 | 0.75718 | 1.38408 | 4.53142 | 150 | 0.000667 |
| plane | 8192×2 | 16 | 100 | 3.89069 | 15.20417 | 27.32733 | 0 | 8.88e-16 |
| separated | 4000×20 | 8 | 100 | 0.13478 | 0.71588 | 0.91117 | 0 | 8.88e-16 |
| singleStep | 4096×16 | 16 | 1 | 0.12705 | 0.66042 | 1.81033 | 1143 | 0.0281 |
| tiny | 128×2 | 3 | 100 | 0.00531 | 0.30021 | 0.58737 | 0 | 2.22e-16 |
| wide | 8192×128 | 8 | 100 | 46.89621 | 57.24700 | 105.73862 | 0 | 3.11e-15 |

## External comparison at a worker limit of 12

| Fixture | Rows × features | Centers | Cap | GoAI ms | Lloyd ms | Elkan ms | Label differences | Relative inertia error |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| low | 4096×4 | 64 | 100 | 1.61313 | 11.64821 | 30.30988 | 0 | 0 |
| many | 16384×32 | 32 | 100 | 13.89763 | 38.76596 | 53.57050 | 0 | 0 |
| odd | 4099×37 | 13 | 100 | 5.22227 | 22.15204 | 30.53438 | 0 | 4.44e-16 |
| overlap | 4000×20 | 8 | 100 | 4.07685 | 27.19738 | 38.01654 | 0 | 2.22e-16 |
| partial | 4096×16 | 16 | 8 | 0.53955 | 3.40163 | 5.03454 | 150 | 0.000667 |
| plane | 8192×2 | 16 | 100 | 3.57327 | 31.67904 | 77.77646 | 0 | 3.33e-16 |
| separated | 4000×20 | 8 | 100 | 0.11843 | 1.42600 | 2.05613 | 0 | 2.22e-16 |
| singleStep | 4096×16 | 16 | 1 | 0.10635 | 2.32496 | 19.42162 | 1143 | 0.0281 |
| tiny | 128×2 | 3 | 100 | 0.00456 | 0.66575 | 0.85696 | 0 | 0 |
| wide | 8192×128 | 8 | 100 | 18.50665 | 81.24575 | 83.09329 | 0 | 2.22e-16 |

## Reproduction

Run at the repository root with scikit-learn, NumPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 3fd26d844
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o $tmp/after$tag.test
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_LLOYD_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportLloyd$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkLloyd(Workload|Geometry)$' -test.benchmem -test.benchtime=120ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/lloyd_compare.py $tmp/after.test --workers "$w" --rounds 5 >$tmp/comparison-$w.csv
done
git worktree remove "$tmp/base"
```
