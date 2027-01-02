# Integer-state episodes on Apple M2 Pro

Go 1.27.5 darwin/arm64, one worker. The [fixtures](../../../../../rl/tabular_workload_test.go)
use the same 256-step cyclic environment and seeded float64 action
tables as the [prior policy benchmark](../m2-tabular-policy-20270102/README.md).
The next state and reward depend on the chosen action. Training uses
a learning rate and discount of 0.5. Timed runs disable exploration
and still advance the random stream.

## Observation cost

One-hot reuses a full observation vector, which the default indexer
validates each step. Index reuses a one-element float64 observation
and a custom WithStateIndexFunc callback. Direct uses NewIndexedEnv.
The callback returns an integer, reward and terminal flag. Tabular
agents check the state range without constructing a vector. When a
wrapper or a custom state mapping needs the Env interface, the adapter
constructs a fresh one-hot observation instead.

The first two timings are from b579df1cc. Direct uses the new build.
Times are median microseconds per episode over three interleaved
120 ms samples per build. Each sample starts from a seeded table,
then evolves that table throughout timing. The first two ratios
divide prior time by Direct. Control divides prior Index time by
new Index time. Pure divides Index by Direct on the new purego build.
The direct episodes measured zero heap allocations across all shapes.

| Fixture | Agent | One-hot | Index | Direct | One-hot / direct | Index / direct | Control | Pure |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tiny | q | 4.16 | 2.52 | 2.60 | 1.60× | 0.97× | 0.99× | 0.87× |
| tiny | sarsa | 4.28 | 2.78 | 2.25 | 1.90× | 1.24× | 1.03× | 1.24× |
| grid | q | 7.92 | 3.24 | 2.51 | 3.15× | 1.29× | 1.03× | 1.25× |
| grid | sarsa | 7.61 | 3.11 | 2.52 | 3.02× | 1.24× | 1.03× | 1.19× |
| medium | q | 19.16 | 4.26 | 3.15 | 6.08× | 1.35× | 1.04× | 1.31× |
| medium | sarsa | 18.83 | 3.78 | 3.08 | 6.12× | 1.23× | 1.02× | 0.92× |
| large | q | 94.34 | 3.48 | 2.65 | 35.64× | 1.32× | 1.04× | 1.30× |
| large | sarsa | 94.03 | 3.12 | 2.49 | 37.75× | 1.25× | 1.01× | 1.27× |
| long | q | 813.97 | 5.58 | 3.29 | 247.48× | 1.70× | 1.03× | 1.68× |
| long | sarsa | 797.31 | 4.24 | 3.09 | 257.78× | 1.37× | 1.06× | 1.07× |
| actions | q | 20.95 | 9.34 | 6.98 | 3.00× | 1.34× | 1.01× | 1.32× |
| actions | sarsa | 20.92 | 9.74 | 7.31 | 2.86× | 1.33× | 1.01× | 1.01× |
| wide | q | 39.74 | 13.73 | 11.39 | 3.49× | 1.21× | 1.02× | 1.11× |
| wide | sarsa | 37.84 | 12.42 | 10.84 | 3.49× | 1.15× | 1.00× | 1.10× |
| bandit | q | 38.27 | 30.49 | 27.91 | 1.37× | 1.09× | 1.00× | 1.09× |
| bandit | sarsa | 33.10 | 26.55 | 24.29 | 1.36× | 1.09× | 1.03× | 1.07× |

## Short runs against a compiled loop

The [driver](../../../../../testdata/bench_tabular.py) measures 32
episodes from a freshly seeded table per sample. Times are median
microseconds per episode over nine samples after warm-up. These
shorter runs include more early policy changes than the sustained
measurements. Both Go columns use the new build. The [C++ loop](../../../../../testdata/bench_tabular_native.cpp)
uses std::max_element and an inline transition, with no callbacks or
exploration draws. Clang 21.0.0 compiled it with native optimization.
The ratio divides C++ time by Go Direct time. The external CSV also
includes NumPy 2.5.1 and PyTorch 2.12.1 policy extraction, plus NumPy
episode timings that include Python loop overhead.

| Fixture | Agent | Index | Direct | C++ | C++ / direct |
|---|---|---:|---:|---:|---:|
| tiny | q | 2.71 | 2.62 | 5.16 | 1.97× |
| tiny | sarsa | 2.81 | 2.34 | 2.59 | 1.11× |
| grid | q | 3.26 | 2.62 | 3.39 | 1.29× |
| grid | sarsa | 3.16 | 2.53 | 3.32 | 1.31× |
| medium | q | 5.25 | 3.71 | 4.56 | 1.23× |
| medium | sarsa | 4.41 | 3.84 | 4.57 | 1.19× |
| large | q | 6.71 | 5.07 | 3.45 | 0.68× |
| large | sarsa | 6.56 | 5.01 | 3.43 | 0.68× |
| long | q | 12.90 | 10.33 | 6.87 | 0.67× |
| long | sarsa | 11.78 | 9.98 | 5.79 | 0.58× |
| actions | q | 11.05 | 8.56 | 22.54 | 2.63× |
| actions | sarsa | 10.48 | 8.49 | 22.49 | 2.65× |
| wide | q | 19.62 | 16.83 | 83.86 | 4.98× |
| wide | sarsa | 19.51 | 17.07 | 84.28 | 4.94× |
| bandit | q | 40.31 | 37.95 | 318.35 | 8.39× |
| bandit | sarsa | 36.62 | 35.37 | 325.42 | 9.20× |

## Findings and checks

For 32768 states and 8 actions, sustained direct Q-learning took
3.29 µs against 5.58 µs with the scalar callback. Avoiding validation
of a 32768-element observation also saved over 800 µs per episode.
That larger gain requires an environment able to supply a state ID.
The prior scalar callback still edged out Direct for tiny Q-learning.
The compiled reference still led on large and long in short runs.
The comparison covers a specific C++ implementation and hardware.

The export test checks rewards, final Q-values and policies across all
three observation paths at exploration rates 0 and 0.27. Both new build
modes also matched all 32 prior exports byte for byte. The driver
compares NumPy and C++ rewards and final tables against the Go export.
[Equivalence tests](../../../../../rl/indexed_test.go) cover shared
rows, self-transitions, exploration changes, terminal -1 and invalid
state IDs. The [example](../../../../../rl/example_test.go) uses the
standard Q-learning constructor.

Raw data include [native timings](ti.txt), [pure Go timings](tipurego.txt)
and [external comparisons](external.csv).

## Reproduction

Run at the repository root with the Python packages above and threadpoolctl.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" b579df1cc
(cd "$tmp/prior" && go test -c ./rl -o "$tmp/base.test")
mkdir "$tmp/base"
GOAI_TD_DIR="$tmp/base" "$tmp/base.test" -test.run '^TestExportTabular$'
for tag in '' purego; do
  go test -tags="$tag" -c ./rl -o "$tmp/new$tag.test"
  mkdir "$tmp/new$tag"
  GOAI_TD_DIR="$tmp/new$tag" "$tmp/new$tag.test" -test.run '^TestExportTabular$'
  diff -qr "$tmp/base" "$tmp/new$tag"
  for phase in base new new base base new; do
    if [ -n "$tag" ] && [ "$phase" = base ]; then continue; fi
    echo "$phase"
    GOMAXPROCS=1 "$tmp/$phase$tag.test" -test.run '^$' \
      -test.bench '^BenchmarkTabularWorkload$/.*/^(q|sarsa)-(index|direct|onehot)$' \
      -test.benchmem -test.benchtime 120ms
  done > "$tmp/ti$tag.txt"
done
clang++ -O3 -mcpu=native -std=c++17 testdata/bench_tabular_native.cpp -o "$tmp/native"
python3 testdata/bench_tabular.py "$tmp/new.test" --workers 1 \
  --rounds 9 --native "$tmp/native" > "$tmp/external.csv"
git worktree remove "$tmp/prior"
```
