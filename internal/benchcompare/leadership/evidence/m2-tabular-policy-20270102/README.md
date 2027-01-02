# Tabular policy extraction and action selection

Apple M2 Pro, Go 1.27.5 darwin/arm64, Apple Clang 21.0.0, NumPy
2.5.1 and PyTorch 2.12.1. The [eight workloads](../m2-tabular-20261231/README.md)
range from 8 states with 2 actions to 32768 states with 8 actions
and 256 states with 1024 actions.

Q-learning keeps the action selected during the bootstrap when the
updated cell lies outside the next state's row, even when the new
value exceeds that row's maximum. The actual storage range matters
because clients can supply partially overlapping table rows.
The two- and four-action paths keep their short value reductions.
For wide ARM64 tables with a multiple of 64 actions, the reducer
tracks the first winning block and searches within it for the first
winning action. A NaN falls back to the ordered implementation.

## Paired timings

The first five ratios divide time at 9a7006ed5 by new time for the
same operation. Reuse divides new Policy time by new PolicyInto time.
The last two columns give bytes allocated per policy call. The native
medians use three interleaved samples targeting 80 ms. Each episode
runs 256 steps. The Q-table continues evolving during each sample.
Only policy extraction uses multiple workers.

| Fixture | Workers | Policy | Q index | SARSA index | Q one-hot | SARSA one-hot | Reuse | Policy B/op | Into B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tiny | 1 | 0.97× | 0.99× | 1.00× | 0.98× | 1.00× | 2.31× | 64 | 0 |
| grid | 1 | 0.97× | 1.00× | 0.99× | 0.97× | 0.96× | 1.48× | 512 | 0 |
| medium | 1 | 1.00× | 1.09× | 1.00× | 1.04× | 1.00× | 1.46× | 4096 | 0 |
| large | 1 | 1.00× | 0.99× | 1.03× | 1.00× | 1.00× | 1.40× | 32768 | 0 |
| long | 1 | 0.99× | 1.11× | 1.03× | 1.00× | 1.00× | 1.53× | 262144 | 0 |
| actions | 1 | 1.01× | 1.30× | 1.02× | 1.12× | 1.06× | 1.08× | 4096 | 0 |
| wide | 1 | 1.59× | 1.76× | 1.30× | 1.30× | 1.14× | 1.04× | 8192 | 0 |
| bandit | 1 | 1.08× | 2.17× | 1.35× | 1.91× | 1.38× | 0.99× | 2048 | 0 |
| tiny | 12 | 1.04× | 0.99× | 0.99× | 1.01× | 1.00× | 2.10× | 64 | 0 |
| grid | 12 | 1.00× | 1.00× | 0.99× | 1.00× | 1.02× | 1.47× | 512 | 0 |
| medium | 12 | 0.98× | 1.14× | 1.00× | 1.03× | 1.02× | 1.48× | 4096 | 0 |
| large | 12 | 1.03× | 1.00× | 1.03× | 1.00× | 1.00× | 1.35× | 32768 | 0 |
| long | 12 | 0.82× | 1.10× | 1.00× | 1.00× | 0.98× | 1.83× | 262215 | 64 |
| actions | 12 | 1.00× | 1.19× | 0.97× | 1.07× | 1.04× | 1.07× | 4096 | 0 |
| wide | 12 | 1.32× | 1.75× | 1.24× | 1.25× | 1.12× | 1.07× | 8256 | 64 |
| bandit | 12 | 1.03× | 1.96× | 1.25× | 1.76× | 1.19× | 1.03× | 2112 | 64 |

The biggest indexed gain was Q-learning on bandit. At one worker
it ran 2.17× faster. The purego build
also improved by 1.47× on that fixture. Small cases varied by several
percent in either direction. The short long-fixture sample showed
a 0.82× ratio for allocating Policy at twelve workers. A
[longer check](long.txt) with four interleaved 500 ms samples per build gave
42.92 µs prior, 43.47 µs new and 30.71 µs with destination reuse.

## External comparisons

Ratios divide external time by GoAI time. Policy extraction uses
preallocated destinations in all three libraries. The [driver](../../../../../testdata/bench_tabular.py)
takes medians of five samples after warm-up, each with 32 calls.
It checks NumPy and PyTorch policies, plus NumPy rewards and every
final action value. The CSVs include Python-loop episode times.

The [C++ comparison](../../../../../testdata/bench_tabular_native.cpp)
uses std::max_element and an inline indexed environment. It reuses
the bootstrap action for disjoint states. It skips exploration draws
at zero epsilon, whereas GoAI preserves the random stream and uses
environment callbacks. Both implementations reset the table before
each sample. The driver checks every C++ sample's rewards and final
table against GoAI. The compiled loop provides a control for Python
overhead. Its timings exclude process startup and data transfer.

| Fixture | Workers | NumPy policy | PyTorch policy | C++ Q index | C++ SARSA index |
|---|---:|---:|---:|---:|---:|
| tiny | 1 | 13.44× | 79.43× | 2.06× | 0.92× |
| grid | 1 | 5.79× | 11.50× | 1.02× | 1.04× |
| medium | 1 | 4.05× | 5.68× | 1.14× | 1.25× |
| large | 1 | 5.64× | 3.20× | 0.51× | 0.51× |
| long | 1 | 3.95× | 4.59× | 0.37× | 0.76× |
| actions | 1 | 3.43× | 5.84× | 1.95× | 2.08× |
| wide | 1 | 5.76× | 8.33× | 3.93× | 4.32× |
| bandit | 1 | 5.94× | 7.17× | 7.64× | 8.33× |
| tiny | 12 | 10.75× | 62.27× | 2.28× | 1.09× |
| grid | 12 | 4.63× | 9.27× | 0.89× | 0.88× |
| medium | 12 | 3.75× | 5.26× | 0.82× | 0.96× |
| large | 12 | 5.67× | 3.09× | 0.49× | 0.53× |
| long | 12 | 5.89× | 2.41× | 0.40× | 0.44× |
| actions | 12 | 3.43× | 5.92× | 1.96× | 2.06× |
| wide | 12 | 6.76× | 3.93× | 4.05× | 3.53× |
| bandit | 12 | 5.11× | 2.64× | 3.85× | 7.04× |

At one worker the compiled control was faster for both agents on
large and long, while GoAI led on the three widest action spaces.
The external timings use short runs starting from freshly seeded
tables. They can differ from the longer evolving-table Go measurements.

All 32 exported trajectories per build mode matched the prior bytes,
including exploration rates of 0 and 0.27. Go also checks the two
observation encodings against each other. The [kernel tests](../../../../../rl/tabular_kernel_test.go)
cover shared rows, self-transitions, NaNs, signed zeros, equal maxima
across block boundaries and output length checks.

| Workers | Native | Pure Go | External comparisons |
|---|---|---|---|
| 1 | [log](tp-p1.txt) | [log](tppurego-p1.txt) | [CSV](refs-p1.csv) |
| 12 | [log](tp-p12.txt) | [log](tppurego-p12.txt) | [CSV](refs-p12.csv) |

## Reproduction

Run from the repository root with the packages above and threadpoolctl.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" 9a7006ed5
for tag in '' purego; do
  (cd "$tmp/prior" && go test -tags="$tag" -c ./rl -o "$tmp/base$tag.test")
  go test -tags="$tag" -c ./rl -o "$tmp/new$tag.test"
  for phase in base new; do
    mkdir "$tmp/$phase$tag"
    GOAI_TD_DIR="$tmp/$phase$tag" "$tmp/$phase$tag.test" -test.run '^TestExportTabular$'
  done
  diff -qr "$tmp/base$tag" "$tmp/new$tag"
  for p in 1 12; do
    for phase in base new new base base new; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^BenchmarkTabularWorkload$/.*/^(policy|reuse|q-.*|sarsa-.*)$' \
        -test.benchmem -test.benchtime 80ms
    done > "$tmp/tp$tag-p$p.txt"
  done
done
clang++ -O3 -mcpu=native -std=c++17 testdata/bench_tabular_native.cpp -o "$tmp/native"
for p in 1 12; do
  python3 testdata/bench_tabular.py "$tmp/new.test" --workers "$p" \
    --rounds 5 --native "$tmp/native" > "$tmp/refs-p$p.csv"
done
for phase in base new new base base new new base; do
  echo "$phase"
  GOMAXPROCS=12 "$tmp/$phase.test" -test.run '^$' \
    -test.bench '^BenchmarkTabularWorkload$/long/(policy|reuse)$' \
    -test.benchmem -test.benchtime 500ms
done > "$tmp/long.txt"
git worktree remove "$tmp/prior"
```
