# Sparse Gaussian mixture scoring on ARM64

Apple M2 Pro, Go 1.27.5 darwin/arm64, NumPy 2.5.1, SciPy 1.18.0
and scikit-learn 1.9.0. These are the same
[sparse diagonal mixture workloads](../m2-mixture-csr-20270102/README.md) with up to eight
stored values per row and 128, 1024 and 4096 features respectively.

The native ARM64 kernel transposes means and precisions for batches
with at least eight stored entries per feature on average, three to
eight components and up to 4096 features. This includes overlap and
tokens. The wide case uses the scalar path. Both paths skip normalization
when every runner-up exponential rounds to zero. A quadratic at risk
of cancellation sends the whole row back to the scalar implementation.

## Results

The first two timings are median microseconds from three interleaved
150 ms samples per build. Prior is 0ca907c02. The external ratios
come from a separate run of the [comparison driver](../../../mixture_compare.py)
with five 100 ms Go samples and five Python calls after warm-up.
Ratios divide comparison time by new GoAI CSR time. Worker counts limit
GOMAXPROCS and native Python thread pools. Individual operations can
use fewer threads. Input generation and conversion are outside timing.

| Case | Operation | Workers | Prior µs | New µs | Prior / new | scikit-learn | SciPy CSR |
|---|---|---:|---:|---:|---:|---:|---:|
| overlap | fit | 1 | 2756.9 | 2596.6 | 1.06× | 2.80× | — |
| overlap | eval | 1 | 93.7 | 83.8 | 1.12× | 2.51× | 1.02× |
| tokens | fit | 1 | 2091.7 | 1837.9 | 1.14× | 26.58× | — |
| tokens | eval | 1 | 272.4 | 147.5 | 1.85× | 11.68× | 1.31× |
| wide | fit | 1 | 598.9 | 563.7 | 1.06× | 108.19× | — |
| wide | eval | 1 | 51.8 | 42.2 | 1.23× | 40.29× | 1.26× |
| overlap | fit | 12 | 1749.8 | 1702.8 | 1.03× | 6.04× | — |
| overlap | eval | 12 | 60.0 | 53.0 | 1.13× | 4.19× | 1.64× |
| tokens | fit | 12 | 1580.8 | 1481.2 | 1.07× | 34.05× | — |
| tokens | eval | 12 | 111.7 | 87.7 | 1.27× | 21.88× | 2.39× |
| wide | fit | 12 | 471.1 | 469.2 | 1.00× | 142.25× | — |
| wide | eval | 12 | 51.4 | 41.7 | 1.23× | 50.04× | 1.36× |

GoAI includes validation and model packing and reuses the destination
buffers. Scikit-learn evaluates dense observations in one pass. SciPy
uses two sparse products with precomputed coefficients and squared
queries. Both evaluation references use GoAI parameters. The 1.02×
overlap comparison is close enough to vary with measurement noise.

## Numerical checks

The old and new exports matched byte for byte, including parameters,
training history, scores, probabilities and labels. External scoring
checks require identical labels and compare probabilities and scores
with absolute and relative tolerances of 1e-9.

Fit timings use independent seeded starts. On overlap both fits reached
the eight-iteration limit and scikit-learn warned about convergence.
The held-out mean log likelihood was 15.17 for GoAI and 32.93 for
scikit-learn. The extra untimed fit initializes scikit-learn from the
GoAI weights, means and precisions before the first expectation step.
It reproduced 15.17 on overlap. On all three fixtures it reproduced
the GoAI fitted means, covariances, weights and held-out mean log
likelihood within the same tolerances. This isolates the effect of
initialization on these fixtures.

| Workers | Go samples | External medians, errors and likelihoods |
|---|---|---|
| 1 | [log](p1.txt) | [CSV](p1.csv) |
| 12 | [log](p12.txt) | [CSV](p12.csv) |

## Reproduction

Run from the repository root with the packages listed above.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" 0ca907c02
(cd "$tmp/prior" && go test -c ./classic -o "$tmp/base.test")
go test -c ./classic -o "$tmp/new.test"
for phase in base new; do
  mkdir "$tmp/$phase"
  GOAI_MIXTURE_DIR="$tmp/$phase" "$tmp/$phase.test" -test.run '^TestExportMixtureCSR$'
done
for f in overlap tokens wide; do
  cmp "$tmp/base/$f.bin" "$tmp/new/$f.bin"
done
for p in 1 12; do
  for phase in base new new base base new; do
    echo "$phase"
    GOMAXPROCS=$p "$tmp/$phase.test" -test.run '^$' \
      -test.bench '^BenchmarkMixtureCSR$/.*/(fit|eval)$' -test.benchmem -test.benchtime 150ms
  done > "$tmp/p$p.txt"
  python3 internal/benchcompare/mixture_compare.py "$tmp/new.test" \
    --csr --workers "$p" --rounds 5 > "$tmp/p$p.csv"
done
git worktree remove "$tmp/prior"
```
