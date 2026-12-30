# Wide PCA fitting on Apple M2 Pro

Go 1.27.5 darwin/arm64, scikit-learn 1.9.0, NumPy 2.5.1. All inputs are
seeded float64 data drawn around three centers. The weak and null cases
repeat five features to exercise rank deficiency. Fit includes centering,
decomposition and recovery of feature-space components.

## Paired Go medians

The [one-worker](paired-1.txt) and [12-worker](paired-12.txt) logs
alternate three 140 ms samples per build against 873cb8b6c. The later
main update changed no relevant package. Times below are milliseconds
at 12 workers.

| Samples × features | Components | Before | After | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 32×1024 | 10 | 0.223 | 0.175 | 1.27× |
| 64×4096 | 16 | 1.212 | 0.858 | 1.41× |
| 47×777 | 13 | 0.367 | 0.302 | 1.22× |
| 32×1024 rank deficient | 12 | 1.588 | 0.515 | 3.08× |
| 64×512 | 64 | 4.987 | 0.871 | 5.73× |
| 33×513 rank deficient | 50 | 1.756 | 0.352 | 4.99× |

The 128×384 control retains the original matrix backend and rose from
1.387 to 1.400 ms. The direct sample Gram path is enabled on ARM64
for up to 96 samples with at least twice as many features as samples.
Large serial products use the backend. The QR fallback shares the
Householder kernels across architectures. The [pure Go one-worker](paired-pure-1.txt)
and [12-worker](paired-pure-12.txt) runs show gains of 1.76–4.13× on
the three QR cases. Ordinary portable fits varied by about 4% or less.
The scratch pool retains buffers up to 2 MiB each and excludes model
outputs. Exported fixtures matched their corresponding native and
portable baselines byte for byte.

## External comparisons

[One-worker](comparison-1.csv) and [12-worker](comparison-12.csv) results
give nanoseconds per complete fit. Go uses five 140 ms samples. Each
scikit-learn solver uses five timed calls after warm-up. GOMAXPROCS sets
Go workers, and VECLIB_MAXIMUM_THREADS and threadpoolctl limit native
library concurrency. Inputs are loaded outside timing.

At 12 workers, the 32×1024 fit took 0.180 ms in GoAI, 1.425 ms with
scikit-learn full and 1.209 ms with auto. Auto chose randomized SVD on
this shape. The driver reports the relative variance difference from
auto separately. It checks means, explained variances and positive
component directions against full SVD. Null-space directions are
nonunique, so the driver also checks orthogonality and covariance
eigenpair residuals. The 33×513 case requests 50 components, beyond
scikit-learn's sample limit. The comparison extends the full spectrum
with zeros and omits the unequal timing. GoAI led both solvers in the
eight equal-size comparisons at each worker count.

## Reproduction

```sh
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 873cb8b6c
cp classic/pca_wide_bench_test.go "$tmp/base/classic/"
for tag in normal purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before.test")
  go test -tags "$tag" -c ./classic -o "$tmp/after.test"
  for phase in before after; do
    mkdir -p "$tmp/$phase"
    GOAI_PCA_WIDE_DIR="$tmp/$phase" "$tmp/$phase.test" -test.run '^TestExportPCAWide$'
  done
  diff -qr "$tmp/before" "$tmp/after"
  for w in 1 12; do
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkPCAWide$' -test.benchmem -test.benchtime=140ms
    done
    if [ "$tag" = normal ]; then
      VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/pca_wide_compare.py "$tmp/after.test" --workers "$w"
    fi
  done
done
rm "$tmp/base/classic/pca_wide_bench_test.go"
git worktree remove "$tmp/base"
```
