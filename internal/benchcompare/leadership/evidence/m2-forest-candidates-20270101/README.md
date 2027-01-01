# Weighted bootstrap rows for sparse forests

Apple M2 Pro, Go 1.27.5 darwin/arm64, NumPy 2.5.1, SciPy 1.18.0
and scikit-learn 1.9.0. The [previous comparison](../m2-forest-sparse-20270101/README.md)
showed a large accuracy gap on the wide case at seed 17. This experiment
measures the cost of trying more features at each split and checks how
sensitive the results are to the forest seed.

## Algorithm

Each in-bag row occupies one position, irrespective of how often
it was drawn. A node owns a contiguous range in that permutation.
A reverse index tests membership while filtering a sorted feature
list. The winning split swaps only stored rows on the side opposite
the implicit zeros. Absent rows have position zero, outside every
node's one-based range.

The number of draws still determines impurity, stopping conditions
and leaf size. Moving w copies of one row changes the squared count
for its class by w times (2c + w) on the receiving side and w times
(w − 2c) on the other side, using the respective previous counts c.
All copies have the same value so a split cannot separate them.
The existing 2^26 limit on the number of draws keeps squared counts
exact in binary64. Each worker uses one more pooled integer per row.

Candidate selection makes the same random draws as before. A bitmap
orders sufficiently large subsets of up to 4096 features, preserving
the priority of lower feature indices on tied costs. Public defaults
and the voting rule are unchanged.

## Measurements

The [cases](../../../../../classic/forest_quality_test.go) use the
[existing data](../../../../../classic/forest_sparse_workload_test.go)
and 1024 held-out rows per case. The number after the slash is the
candidate count per split. We test the integer square root of the
feature count, twice that count and four times that count. The dense
control and all-feature fit retain their original settings.

Fit times are median milliseconds for seed 17. Prior and new GoAI CSR
times use three interleaved samples targeting 120 ms each. The Go
ratio divides prior by new. The external ratio divides scikit-learn
time by new GoAI time at the same candidate count. The Python fit
starts from float32 CSC and uses three timed calls after warm-up.
GoAI starts from float64 CSR. Worker counts set GOMAXPROCS, n_jobs
and thread pool limits. Parallel dispatch can dominate small fits.

Accuracies are means over seeds 17, 23, 41, 73 and 137 on the same
split. The two libraries use different random streams and voting
rules. The seeds measure variation across forests on one dataset.
The same held-out data informed this investigation, so the results
are exploratory and cannot establish a universal feature setting.

| Case / features | Workers | Prior ms | New ms | Go ratio | sklearn ms | External ratio | Go accuracy | sklearn accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all/128 | 1 | 3.45 | 2.69 | 1.28× | 12.84 | 4.78× | 96.50% | 96.82% |
| control/8 | 1 | 9.00 | 8.96 | 1.00× | 51.28 | 5.72× | 81.13% | 82.97% |
| entropy/16 | 1 | 6.22 | 4.51 | 1.38× | 27.43 | 6.08× | 93.50% | 98.14% |
| entropy/32 | 1 | 9.23 | 6.74 | 1.37× | 35.83 | 5.31× | 98.07% | 98.16% |
| entropy/64 | 1 | 12.50 | 9.09 | 1.38× | 47.85 | 5.26× | 98.16% | 98.26% |
| noisy/13 | 1 | 6.56 | 3.99 | 1.64× | 22.59 | 5.66× | 33.05% | 31.46% |
| noisy/26 | 1 | 10.38 | 6.27 | 1.65× | 29.44 | 4.69× | 33.28% | 31.80% |
| noisy/52 | 1 | 17.54 | 10.59 | 1.66× | 42.29 | 3.99× | 33.22% | 31.60% |
| quantized/16 | 1 | 14.70 | 10.18 | 1.44× | 38.21 | 3.75× | 97.46% | 97.79% |
| quantized/32 | 1 | 19.74 | 14.16 | 1.39× | 44.94 | 3.17× | 97.66% | 98.18% |
| quantized/64 | 1 | 23.14 | 17.16 | 1.35× | 53.64 | 3.13× | 98.07% | 98.52% |
| signed/11 | 1 | 7.84 | 5.45 | 1.44× | 24.47 | 4.49× | 89.55% | 94.65% |
| signed/22 | 1 | 12.91 | 8.87 | 1.46× | 34.18 | 3.85× | 94.55% | 95.20% |
| signed/44 | 1 | 20.71 | 15.03 | 1.38× | 49.34 | 3.28× | 95.04% | 95.06% |
| topics/16 | 1 | 20.26 | 13.23 | 1.53× | 51.56 | 3.90× | 96.76% | 96.93% |
| topics/32 | 1 | 29.79 | 20.44 | 1.46× | 72.44 | 3.54× | 96.97% | 97.29% |
| topics/64 | 1 | 43.84 | 30.28 | 1.45× | 102.61 | 3.39× | 97.56% | 98.24% |
| wide/32 | 1 | 3.93 | 2.47 | 1.59× | 18.41 | 7.46× | 62.44% | 99.55% |
| wide/64 | 1 | 5.43 | 3.43 | 1.59× | 21.09 | 6.16× | 99.63% | 99.43% |
| wide/128 | 1 | 7.20 | 4.58 | 1.57× | 24.17 | 5.28× | 99.47% | 99.47% |
| all/128 | 12 | 0.67 | 0.55 | 1.22× | 16.02 | 29.21× | 96.50% | 96.82% |
| control/8 | 12 | 1.58 | 1.57 | 1.01× | 32.16 | 20.53× | 81.13% | 82.97% |
| entropy/16 | 12 | 1.15 | 0.94 | 1.22× | 34.77 | 36.93× | 93.50% | 98.14% |
| entropy/32 | 12 | 1.60 | 1.25 | 1.28× | 30.82 | 24.58× | 98.07% | 98.16% |
| entropy/64 | 12 | 2.08 | 1.61 | 1.29× | 34.90 | 21.72× | 98.16% | 98.26% |
| noisy/13 | 12 | 1.24 | 0.91 | 1.37× | 34.99 | 38.37× | 33.05% | 31.46% |
| noisy/26 | 12 | 1.79 | 1.25 | 1.43× | 33.70 | 26.93× | 33.28% | 31.80% |
| noisy/52 | 12 | 2.84 | 1.84 | 1.54× | 34.90 | 18.94× | 33.22% | 31.60% |
| quantized/16 | 12 | 2.61 | 2.03 | 1.28× | 34.26 | 16.86× | 97.46% | 97.79% |
| quantized/32 | 12 | 3.17 | 2.52 | 1.26× | 32.86 | 13.04× | 97.66% | 98.18% |
| quantized/64 | 12 | 3.74 | 2.90 | 1.29× | 35.27 | 12.17× | 98.07% | 98.52% |
| signed/11 | 12 | 1.52 | 1.14 | 1.33× | 34.55 | 30.24× | 89.55% | 94.65% |
| signed/22 | 12 | 2.15 | 1.61 | 1.34× | 34.77 | 21.64× | 94.55% | 95.20% |
| signed/44 | 12 | 3.33 | 2.42 | 1.38× | 33.33 | 13.80× | 95.04% | 95.06% |
| topics/16 | 12 | 3.05 | 2.29 | 1.33× | 34.19 | 14.91× | 96.76% | 96.93% |
| topics/32 | 12 | 4.28 | 3.20 | 1.34× | 33.83 | 10.57× | 96.97% | 97.29% |
| topics/64 | 12 | 5.90 | 4.38 | 1.35× | 33.62 | 7.67× | 97.56% | 98.24% |
| wide/32 | 12 | 0.92 | 0.73 | 1.26× | 34.47 | 47.17× | 62.44% | 99.55% |
| wide/64 | 12 | 1.10 | 0.86 | 1.28× | 34.79 | 40.46× | 99.63% | 99.43% |
| wide/128 | 12 | 1.30 | 1.01 | 1.28× | 34.89 | 34.38× | 99.47% | 99.47% |

## Findings

On wide, the default 32 features gave 62.44% mean accuracy with
individual GoAI seeds ranging from 42.68% to 83.11%. Using the
existing WithMaxFeatures(64) option raised the mean to 99.63%,
versus 99.43% for scikit-learn at 64. This is a configuration effect.
Both GoAI revisions give identical results at each setting. The new
64-feature fit took 3.43 ms with one worker, below the prior
32-feature time of 3.93 ms. The two libraries were much closer in
wall time with one worker than with twelve. For these small forests
the time spent dispatching parallel work is significant.

Increasing the candidate count helped signed and entropy too. The
noisy case remained near chance. On the shared standalone CART
benchmarks, native after/before time varied by about 3% or less in
either direction. The twelve-worker noisy CART median went from
1.10 to 1.13 ms. See the raw logs for those controls and allocations.

## Verification

The [driver](../../../forest_candidates.py) checked all 100 combinations
of case, candidate count and seed in each of four configurations. The
old and new exports matched byte for byte, including the tree layout,
thresholds, features and predictions. The exporter checks dense and
sparse query parity. Portable runs omit Python timings. The
[regression tests](../../../../../classic/forest_csr_test.go) compare
with the original dense tree builder and exercise weighted minimum
leaf counts, feature selection and random state.

| Build | Workers | Go samples | Seed results |
|---|---:|---|---|
| Native | 1 | [log](fq-1.txt) | [CSV](fq-1.csv) |
| Native | 12 | [log](fq-12.txt) | [CSV](fq-12.csv) |
| Pure Go | 1 | [log](fqpurego-1.txt) | [CSV](fqpurego-1.csv) |
| Pure Go | 12 | [log](fqpurego-12.txt) | [CSV](fqpurego-12.csv) |

## Reproduction

Run from the repository root with the Python dependencies above.
The measurements used a Go overlay for the two baseline production
files. The equivalent worktree recipe below builds the same baseline
with the shared benchmark and exporter.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 0acc1519e
cp classic/forest_quality_test.go "$tmp/base/classic/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./classic -o "$tmp/before$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/after$tag.test"
  (cd classic && "$tmp/after$tag.test" -test.run 'ForestSparse|CARTSparse')
  for p in 1 12; do
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^Benchmark(ForestCandidates|CSRCART)$' \
        -test.benchmem -test.benchtime 120ms
    done > "$tmp/fq$tag-$p.txt"
    VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/forest_candidates.py \
      "$tmp/before$tag.test" "$tmp/after$tag.test" "$tmp/fq$tag-$p.txt" \
      --workers "$p" ${tag:+--verify-only} > "$tmp/fq$tag-$p.csv"
  done
done
rm "$tmp/base/classic/forest_quality_test.go"
git worktree remove "$tmp/base"
```
