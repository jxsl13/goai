# Gaussian mixture fitting with grouped observations

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0,
NumPy 2.5.1 and SciPy 1.18.0. The [nine original workloads](../m2-mixture-coefficients-20261231/README.md)
are joined by two [paired-cluster fixtures](../../../../../classic/mixture_workload_test.go).
Each pair consists of a Gaussian center with coordinate standard
deviation 16 and a second center displaced by a Gaussian vector with
coordinate standard deviation 0.22. Both use unit observation noise.
The pairs test soft assignments within a group and zero responsibilities
for distant groups. All inputs are float64.

| Case | Fit rows | Features | Components | Queries | Covariance |
|---|---:|---:|---:|---:|---|
| paired | 4096 | 32 | 8 | 1024 | Full |
| islands | 4096 | 64 | 16 | 1024 | Diagonal |

The warm start groups observations by their k-means labels. On later
steps, a sample of the responsibilities determines whether to count
active entries. The grouped path keeps every nonzero weight and visits
observations in input order within each component. It falls back to
the full matrix when too many entries are active. Each workspace holds
at most four pairs of row headers per observation for new allocations.
The pool can reuse larger buffers from earlier fits and clears input
references on release. ARM64 also pairs diagonal variance updates and
uses larger covariance batches up to 64 features.

## Paired fit measurements

The times and bytes per fit are native medians of five interleaved
140 ms samples. Speedup divides old by new median at matching build
tags and worker limits. Bytes per call measure allocation traffic
including pool misses. They exclude memory retained for reuse. Raw
logs cover [native one](paired-1.txt), [native 12](paired-12.txt),
[purego one](pairedpurego-1.txt) and [purego 12](pairedpurego-12.txt).

| Case | Workers | Before ms | After ms | Speedup | Pure Go speedup | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| single | 1 | 0.1825 | 0.1785 | 1.02× | 1.01× | 101549 | 101550 |
| diag | 1 | 2.8849 | 2.8105 | 1.03× | 1.04× | 406170 | 406278 |
| multi | 1 | 8.5656 | 7.9743 | 1.07× | 1.07× | 300886 | 300986 |
| wide | 1 | 2.7133 | 2.4868 | 1.09× | 1.11× | 236873 | 236964 |
| small | 1 | 0.7088 | 0.7067 | 1.00× | 1.05× | 114053 | 114053 |
| full | 1 | 4.3737 | 4.2440 | 1.03× | 1.04× | 255023 | 255124 |
| odd | 1 | 5.3703 | 5.2847 | 1.02× | 1.06× | 250173 | 250270 |
| dense | 1 | 35.5381 | 34.3584 | 1.03× | 1.06× | 694628 | 694755 |
| separated | 1 | 1.3921 | 1.0505 | 1.33× | 1.26× | 429083 | 429192 |
| paired | 1 | 20.9119 | 15.5790 | 1.34× | 1.23× | 693498 | 693615 |
| islands | 1 | 29.1718 | 18.3036 | 1.59× | 1.60× | 855350 | 855483 |
| single | 12 | 0.1435 | 0.1415 | 1.01× | 1.47× | 105798 | 109310 |
| diag | 12 | 1.6474 | 1.5863 | 1.04× | 1.31× | 411193 | 472687 |
| multi | 12 | 3.8789 | 3.6102 | 1.07× | 1.70× | 312530 | 339976 |
| wide | 12 | 1.3115 | 1.2994 | 1.01× | 1.55× | 261042 | 277517 |
| small | 12 | 0.5055 | 0.4768 | 1.06× | 1.33× | 114962 | 114920 |
| full | 12 | 1.7992 | 1.7694 | 1.02× | 0.99× | 270464 | 316526 |
| odd | 12 | 2.2118 | 2.1739 | 1.02× | 1.03× | 275577 | 287378 |
| dense | 12 | 9.6145 | 9.4409 | 1.02× | 0.95× | 732319 | 808339 |
| separated | 12 | 0.6071 | 0.5431 | 1.12× | 0.89× | 455672 | 505886 |
| paired | 12 | 6.0185 | 4.8869 | 1.23× | 1.40× | 714018 | 1110150 |
| islands | 12 | 8.9142 | 6.9534 | 1.28× | 0.96× | 896384 | 1280384 |

At one worker the paired full-covariance fit improved by 1.34× and
the islands diagonal fit by 1.59×. Native dense fits changed little.
At 12 workers, allocation traffic for paired and islands rose by
about 396 KB and 384 KB per fit. The purego results at this worker
limit varied widely, including a 0.89× result for separated clusters.
Even the single-component control, which skips grouping, varied by
1.47× in purego. Treat small differences cautiously.

## Independent comparison

The [driver](../../../mixture_compare.py) measures five 100 ms Go
samples and five warmed scikit-learn calls. GOMAXPROCS,
VECLIB_MAXIMUM_THREADS and threadpoolctl set concurrency limits.
Both fitters use an eight-step cap, tolerance 0.001 and covariance
regularization 1e-6. Their initializations differ. Some runs reached
the cap and scikit-learn emitted convergence warnings. Times describe
these capped runs. LL is mean log likelihood on separate query data.

For evaluation the driver supplies the same GoAI parameters to
scikit-learn, checks scores, labels and posterior probabilities, and
verifies the likelihood history. The [one-worker](comparison-1.csv)
and [12-worker](comparison-12.csv) files include all measurements.

| Case | Workers | GoAI ms | sklearn ms | Go steps | sklearn steps | Go LL | sklearn LL |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense | 1 | 35.4701 | 35.6354 | 8 | 8 | -92.63617 | -92.65068 |
| diag | 1 | 3.0523 | 4.9229 | 3 | 3 | -29.32669 | -29.32685 |
| full | 1 | 5.3034 | 11.0577 | 8 | 8 | -35.18227 | -35.18259 |
| islands | 1 | 20.2851 | 18.0948 | 8 | 8 | -93.52990 | -93.54624 |
| multi | 1 | 8.1437 | 12.2235 | 8 | 8 | -92.33240 | -92.31240 |
| odd | 1 | 5.9214 | 10.3996 | 8 | 8 | -49.98367 | -50.10699 |
| paired | 1 | 15.3611 | 33.8668 | 8 | 8 | -47.57702 | -47.59804 |
| separated | 1 | 1.3540 | 7.2141 | 2 | 2 | -48.75690 | -48.75690 |
| single | 1 | 0.1700 | 1.6129 | 2 | 2 | -45.49956 | -45.49956 |
| small | 1 | 0.7746 | 3.8942 | 6 | 6 | -7.82820 | -7.84559 |
| wide | 1 | 2.5661 | 4.0438 | 2 | 2 | -182.94492 | -182.94498 |
| dense | 12 | 26.4343 | 60.8635 | 8 | 8 | -92.63617 | -92.65068 |
| diag | 12 | 2.9541 | 9.9420 | 3 | 3 | -29.32669 | -29.32685 |
| full | 12 | 6.4548 | 28.7769 | 8 | 8 | -35.18227 | -35.18259 |
| islands | 12 | 21.0340 | 33.0335 | 8 | 8 | -93.52990 | -93.54624 |
| multi | 12 | 6.0419 | 46.4001 | 8 | 8 | -92.33240 | -92.31240 |
| odd | 12 | 8.5658 | 22.0864 | 8 | 8 | -49.98367 | -50.10699 |
| paired | 12 | 11.6057 | 79.9092 | 8 | 8 | -47.57702 | -47.59804 |
| separated | 12 | 1.7189 | 9.3372 | 2 | 2 | -48.75690 | -48.75690 |
| single | 12 | 0.2428 | 4.1510 | 2 | 2 | -45.49956 | -45.49956 |
| small | 12 | 0.9223 | 11.0544 | 6 | 6 | -7.82820 | -7.84559 |
| wide | 12 | 2.0036 | 7.9433 | 2 | 2 | -182.94492 | -182.94498 |

The 12-worker timings were much higher than in the paired run.
A [seven-sample repeat](repeat-12.csv) measured 9.07 ms for GoAI and
38.16 ms for scikit-learn on paired, versus 11.61 ms and 79.91 ms
above. GoAI led all 11 fits in both 12-worker comparisons, but the
size of the lead is sensitive to host load. Scikit-learn led the
one-worker islands fit. The two one-worker dense times were close.

All 11 fixtures exported byte-identical parameters, histories, scores,
probabilities and labels across revisions at matching worker limits
and build tags. With identical parameters, predicted labels matched
scikit-learn exactly. The largest absolute differences were below
1.48e-11 for scores and 4.55e-12 for probabilities.

## Reproduction

Run at the repository root with scikit-learn, NumPy, SciPy and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" f7b29026f
cp classic/mixture_workload_test.go "$tmp/base/classic/"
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
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkMixtureWorkload$/.*/fit' -test.benchmem -test.benchtime=140ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/mixture_compare.py $tmp/after.test --workers "$w" --rounds 5 >$tmp/comparison-$w.csv
 grep ',fit,' $tmp/comparison-$w.csv |grep -E 'dense|islands|paired'
done
VECLIB_MAXIMUM_THREADS=12 python3 internal/benchcompare/mixture_compare.py "$tmp/after.test" --workers 12 --rounds 7 >"$tmp/repeat-12.csv"
git -C "$tmp/base" restore classic/mixture_workload_test.go
git worktree remove "$tmp/base"
```
