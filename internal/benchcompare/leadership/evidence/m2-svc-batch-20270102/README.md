# Support vector classification with reusable outputs

Apple M2 Pro, darwin/arm64, Go 1.27.5, scikit-learn 1.9.0, NumPy 2.5.1.
[Dense workloads](../m2-svc-tiles-20261231/README.md) and
[CSR fixtures](../../../../../classic/svm_sparse_workload_test.go)
use fixed training rows and held-out queries. All measurements exclude
model fitting and data generation.

Across the four eight-feature cases, Predict improved 1.13–1.18×
versus 19941c15d in the interleaved runs. On noisy-4096-linear the
one-worker external median was 6.375 µs versus 6.396 µs with cached
NumPy, effectively tied. The much larger gap to scikit-learn reflects
its support-vector expansion. GoAI and sklearn disagreed on two
of 7,953 held-out labels, one each on digits-parity-linear and
noisy-4096-linear. The changes preserved prior GoAI results.

Combined scores and labels were 1.92–2.03× faster than separate
calls on the four RBF fixtures. Linear labels alone are already cheap
relative to computing exact scores. All eleven one-worker fixtures
reported zero allocations with reusable destinations. Parallel calls
can still allocate worker dispatch state.

## Implementation

EvaluateInto and EvaluateCSRInto accept independent destinations for
scores and labels. Pass nil for an unwanted output. When both are
requested, the signed decision function runs once and its sign supplies
the label. The comparison with separate calls measures applications
calling both public methods. Code that already derives labels directly
from the scores avoids that second pass too.

Labels alone retain the linear and polynomial shortcuts. On ARM64 the
eight-feature linear loop now processes two rows per weight load.
Both must pass the original magnitude and rounding checks. If either
fails, the single-row loop identifies the first ambiguous row and Go
evaluates it in support order. Widths other than eight retain their
existing kernels.

Full CSR rows borrow pooled slice headers over the values. The pool
clears references before reuse. Sparse models use a worker-local
array of 1024 float64 kernel products for short support lists. Larger
lists borrow a buffer per range. The allocation columns exclude stack
space, retained pool storage and caller-owned output buffers.

## Linear prediction

Times are median nanoseconds per batch. Prior and new are three
interleaved 120 ms Go samples per build. The ratio divides prior by
new. The last three columns use the independent
[external driver](../../../../../testdata/bench_svc_predict.py),
which rotates the order of the implementations over three rounds.
NumPy uses cached linear weights from the fitted sklearn model and
checks its labels against sklearn. GoAI checks its candidate signs
against a rounding bound. The two libraries train independently.
The CSV files also report scores, support counts and accuracy.

| Case | Workers | Features | Queries | Prior | New | Ratio | GoAI external | Cached NumPy | sklearn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| breast-cancer-linear | 1 | 30 | 126 | 842 | 845 | 1.00× | 798 | 2554 | 93884 |
| overlap-linear | 1 | 12 | 113 | 462 | 464 | 1.00× | 456 | 2317 | 307916 |
| high-C-linear | 1 | 4 | 29 | 188 | 188 | 1.00× | 162 | 2115 | 53433 |
| duplicate-linear | 1 | 8 | 71 | 275 | 245 | 1.13× | 271 | 2217 | 201151 |
| digits-parity-linear | 1 | 64 | 396 | 4948 | 4915 | 1.01× | 4831 | 5069 | 1822083 |
| tall-linear | 1 | 8 | 451 | 1491 | 1284 | 1.16× | 1257 | 2961 | 3700042 |
| wide-linear | 1 | 96 | 71 | 1191 | 1191 | 1.00× | 1182 | 2788 | 225785 |
| rank-deficient-linear | 1 | 16 | 141 | 655 | 659 | 0.99× | 635 | 2504 | 407906 |
| noisy-4096-linear | 1 | 8 | 2048 | 6382 | 5482 | 1.16× | 6375 | 6396 | 37617542 |
| noisy-8192-linear | 1 | 8 | 2048 | 6461 | 5493 | 1.18× | 5341 | 6361 | 76986958 |
| breast-cancer-linear | 12 | 30 | 126 | 813 | 810 | 1.00× | 821 | 2587 | 93432 |
| overlap-linear | 12 | 12 | 113 | 437 | 438 | 1.00× | 485 | 2379 | 309716 |
| high-C-linear | 12 | 4 | 29 | 170 | 171 | 1.00× | 171 | 2175 | 53436 |
| duplicate-linear | 12 | 8 | 71 | 262 | 228 | 1.15× | 210 | 2260 | 200729 |
| digits-parity-linear | 12 | 64 | 396 | 4864 | 4874 | 1.00× | 4916 | 5109 | 1829291 |
| tall-linear | 12 | 8 | 451 | 1413 | 1215 | 1.16× | 1275 | 3064 | 3687875 |
| wide-linear | 12 | 96 | 71 | 1179 | 1176 | 1.00× | 1215 | 2840 | 219974 |
| rank-deficient-linear | 12 | 16 | 141 | 629 | 628 | 1.00× | 631 | 2543 | 406958 |
| noisy-4096-linear | 12 | 8 | 2048 | 6203 | 5353 | 1.16× | 6259 | 6378 | 37563042 |
| noisy-8192-linear | 12 | 8 | 2048 | 6211 | 5316 | 1.17× | 5619 | 6439 | 76602000 |

## Caller-owned destinations

Times are median microseconds per batch from three 100 ms samples
of the current build. Separate runs the allocating score and label
calls. Both computes those two results in one call. Ratio divides
separate by both. Labels and Into measure only classification with
fresh and reused destinations respectively. The final three columns
give bytes allocated per batch. Small timing differences can vary
with host load, garbage collection and worker scheduling.

| Format | Case | Workers | Separate | Both | Ratio | Labels | Into | Separate B | Both B | Into B |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | digits-parity-rbf | 1 | 1927.441 | 965.112 | 2.00× | 962.302 | 962.576 | 6400 | 0 | 0 |
| dense | overlap-poly | 1 | 147.118 | 108.815 | 1.35× | 37.513 | 37.348 | 2048 | 0 | 0 |
| dense | digits-parity-linear | 1 | 319.153 | 314.292 | 1.02× | 4.881 | 4.626 | 6400 | 0 | 0 |
| dense | noisy-4096-linear | 1 | 2520.506 | 2512.994 | 1.00× | 5.549 | 4.644 | 32768 | 0 | 0 |
| dense | noisy-8192-linear | 1 | 5116.534 | 5101.886 | 1.00× | 5.378 | 4.698 | 32768 | 0 | 0 |
| dense | wide-257-rbf | 1 | 2057.947 | 1013.725 | 2.03× | 1013.210 | 1013.274 | 2304 | 0 | 0 |
| CSR | linear | 1 | 126.941 | 124.614 | 1.02× | 2.048 | 1.978 | 2304 | 0 | 0 |
| CSR | poly | 1 | 509.028 | 254.143 | 2.00× | 254.285 | 254.242 | 2304 | 0 | 0 |
| CSR | rbf | 1 | 1140.615 | 569.630 | 2.00× | 570.336 | 569.608 | 2304 | 0 | 0 |
| CSR | rbfWide | 1 | 2607.104 | 1356.063 | 1.92× | 1301.636 | 1355.275 | 2304 | 0 | 0 |
| CSR | dense | 1 | 201.782 | 194.965 | 1.03× | 6.958 | 6.626 | 2304 | 0 | 0 |
| dense | digits-parity-rbf | 12 | 423.135 | 212.575 | 1.99× | 212.639 | 212.580 | 6624 | 112 | 112 |
| dense | overlap-poly | 12 | 85.075 | 57.614 | 1.48× | 26.882 | 26.401 | 2272 | 112 | 112 |
| dense | digits-parity-linear | 12 | 107.727 | 96.005 | 1.12× | 4.829 | 4.609 | 6512 | 112 | 0 |
| dense | noisy-4096-linear | 12 | 464.670 | 449.368 | 1.03× | 5.236 | 4.730 | 32880 | 112 | 0 |
| dense | noisy-8192-linear | 12 | 844.174 | 830.569 | 1.02× | 5.301 | 4.651 | 32880 | 112 | 0 |
| dense | wide-257-rbf | 12 | 469.994 | 234.756 | 2.00× | 234.898 | 234.783 | 2528 | 112 | 112 |
| CSR | linear | 12 | 58.327 | 55.446 | 1.05× | 2.036 | 1.975 | 2448 | 144 | 0 |
| CSR | poly | 12 | 162.114 | 80.956 | 2.00× | 80.734 | 80.935 | 2592 | 144 | 144 |
| CSR | rbf | 12 | 274.744 | 136.983 | 2.01× | 136.867 | 136.617 | 2592 | 144 | 144 |
| CSR | rbfWide | 12 | 535.253 | 266.140 | 2.01× | 267.253 | 266.569 | 2592 | 144 | 144 |
| CSR | dense | 12 | 94.513 | 80.690 | 1.17× | 6.737 | 6.621 | 2420 | 115 | 0 |

## Correctness and reproduction

The driver compares each native GoAI export with its prior build.
Labels, scores, alphas, signed dual coefficients and intercepts must
match byte for byte. Support counts and optimization steps must
match too. Portable exports were also compared at each worker count.
[TestSVCCombinedFixtures](../../../../../classic/svm_into_test.go)
checks combined output against separate score and label calls.
Additional tests cover partial and repeated batches, uncertain
decisions, all destination combinations and invalid inputs.

```sh
set -eu
d=$(mktemp -d)
mkdir "$d/base"
git archive 19941c15d | tar -xf - -C "$d/base"
for tag in '' purego; do
  (cd "$d/base" && go test -tags="$tag" -c ./classic -o "$d/base$tag.test")
  go test -tags="$tag" -c ./classic -o "$d/new$tag.test"
done
for p in 1 12; do
  export GOMAXPROCS=$p VECLIB_MAXIMUM_THREADS=$p
  python3 testdata/bench_svc_predict.py --previous "$d/base.test" --current "$d/new.test" \
    --output "$d/ext$p" --rounds 3 --save-cases "$d/cases.json"
  python3 - "$d" <<'PY'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
cases = json.loads((d / "cases.json").read_text())
(d / "linear.json").write_text(json.dumps([c for c in cases if c["Kernel"] == "linear"]))
PY
  for phase in base new new base base new; do
    echo "$phase"
    GOAI_SVC_CASES="$d/linear.json" "$d/$phase.test" -test.run '^$' \
      -test.bench '^BenchmarkSVCPrediction$/.*/predict$' -test.benchmem -test.benchtime 120ms
  done > "$d/paired$p.txt"
  export GOAI_SVC_CASES="$d/cases.json"
  "$d/new.test" -test.run '^$' -test.benchmem -test.benchtime 100ms -test.count 3 \
    -test.bench '^BenchmarkSVCEvaluate(CSR)?Into$/^(linear|rbf|poly|dense|rbfWide|digits-parity-rbf|digits-parity-linear|overlap-poly|noisy-4096-linear|noisy-8192-linear|wide-257-rbf)$' > "$d/combined$p.txt"
  for tag in '' purego; do
    "$d/new$tag.test" -test.run '^TestSVCCombinedFixtures$'
  done
  for phase in base new; do
    mkdir "$d/$phase-pure$p"
    GOAI_SVC_PREDICTIONS="$d/$phase-pure$p" "$d/${phase}purego.test" -test.run '^TestSVCPredictionReport$'
  done
  diff -qr "$d/base-pure$p" "$d/new-pure$p"
done
```
