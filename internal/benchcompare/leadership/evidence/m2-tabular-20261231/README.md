# Tabular temporal-difference learning on Apple M2 Pro

Go 1.27.5 darwin/arm64, NumPy 2.5.1 and PyTorch 2.12.1 on CPU.
The agents use float64 tables and update one action value at a time.
Only policy extraction parallelizes across states.

## Workloads

| Fixture | States | Actions |
|---|---:|---:|
| tiny | 8 | 2 |
| grid | 64 | 4 |
| medium | 512 | 8 |
| large | 4096 | 4 |
| long | 32768 | 8 |
| actions | 512 | 64 |
| wide | 1024 | 256 |
| bandit | 256 | 1024 |

The fixture names denote table shapes. Each rollout uses the same cyclic
environment with 256 transitions. The next state and reward depend on
the selected action. Both encodings reuse an observation buffer.
One-hot uses a vector with one active state. Index uses a scalar state
through WithNumStates and WithStateIndexFunc in Go and a direct integer
in Python. Both agents use learning rate and discount 0.5. Timed runs
use zero exploration. The separate Chain control uses the existing
512-state, 128-step benchmark with exploration 0.2.

The paired tables use three interleaved samples per build. Times and
allocation traffic are native 12-worker medians. Ratios divide the
median at 4706d8a65 by the new median at matching worker limits and
build tags. The 100 ms benchmarks continue updating their own tables
throughout each sample. Init includes construction of the Q-learning
agent. Policy allocates the action vector. Episode time excludes setup.

## External reference method

The [comparison driver](../../../../../testdata/bench_tabular.py) times
32 calls per sample after a warm-up and takes the median of five samples per
operation. Each episode sample starts from the same deterministic table.
The NumPy implementation runs the transition loop and online updates
in Python, using NumPy reductions for greedy actions and Q-learning
targets. It decodes valid one-hot observations with argmax. GoAI also
validates their shape and contents and still advances its random stream
when exploration is zero. Policy extraction compares a full table scan
with NumPy argmax and PyTorch argmax along the action dimension.
PyTorch is timed only for policy extraction. The episode ratios include
Python overhead and cannot establish speed over compiled RL agents.

The driver checks the deterministic rewards, every final Q-value and
both policies against NumPy, and the initial policy against PyTorch.
The Go export also compares one-hot and index encodings with and without
exploration. Go results from each build mode are checked against the
previous build at the same precision.

## Results and limitations

Across these eight shapes, GoAI extracted policies faster than both
array libraries at each worker limit. At 12 workers the 256×1024
policy took 23.06 µs in the external comparison, 7.18× faster than
NumPy and 3.71× faster than PyTorch. The separate paired Go run
measured a 13.45× improvement over the previous implementation.
The longer checks measured 11.01× for indexed Q-learning and 10.44×
for indexed SARSA on the same shape. These results are specific to
the fixtures and hardware.

Some narrow indexed episodes slowed down. At a 12-worker limit
32768×8 indexed Q-learning rose from 5.63 to 6.08 µs and the longer
4096×4 indexed SARSA check rose from 2.95 to 3.04 µs. Small differences
can vary with system load. The parallel 256×1024 policy used three
allocations instead of one. Contiguous 4096×4 table construction cut
allocations from 4101 to six, though retaining a single original row
can now keep the whole value buffer alive. Appending to a row cannot
overwrite another row.

## Paired Go benchmarks

| Case | Old µs | New µs | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op | Old allocs | New allocs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chain/Q | 1.6490 | 1.6000 | 1.04× | 1.03× | 1.08× | 0.98× | 0 | 0 | 0 | 0 |
| Chain/SARSA | 1.5700 | 1.5930 | 1.02× | 0.99× | 1.05× | 1.00× | 0 | 0 | 0 | 0 |
| actions/init | 56.2770 | 17.6350 | 4.02× | 3.19× | 3.46× | 2.96× | 275872 | 275873 | 517 | 6 |
| actions/policy | 38.4640 | 5.0390 | 7.60× | 7.63× | 1.96× | 1.95× | 4096 | 4096 | 1 | 1 |
| actions/q-index | 35.0070 | 11.4580 | 3.19× | 3.06× | 2.31× | 2.27× | 0 | 0 | 0 | 0 |
| actions/q-onehot | 135.5880 | 21.9560 | 6.09× | 6.18× | 2.58× | 2.56× | 0 | 0 | 0 | 0 |
| actions/sarsa-index | 18.3780 | 9.3590 | 1.95× | 1.96× | 1.57× | 1.57× | 0 | 0 | 0 | 0 |
| actions/sarsa-onehot | 119.1100 | 20.0660 | 6.00× | 5.94× | 2.44× | 2.42× | 0 | 0 | 0 | 0 |
| bandit/init | 233.6050 | 97.0820 | 1.37× | 2.41× | 1.33× | 2.71× | 2103852 | 2103841 | 261 | 6 |
| bandit/policy | 308.1680 | 22.9060 | 10.77× | 13.45× | 9.74× | 12.50× | 2048 | 2112 | 1 | 3 |
| bandit/q-index | 627.3500 | 62.6620 | 9.84× | 10.01× | 10.03× | 9.95× | 0 | 0 | 0 | 0 |
| bandit/q-onehot | 670.7730 | 71.1570 | 9.32× | 9.43× | 7.89× | 7.95× | 0 | 0 | 0 | 0 |
| bandit/sarsa-index | 313.8580 | 32.8980 | 9.43× | 9.54× | 9.57× | 10.00× | 0 | 0 | 0 | 0 |
| bandit/sarsa-onehot | 370.1600 | 41.7760 | 8.70× | 8.86× | 6.70× | 6.72× | 0 | 0 | 0 | 0 |
| grid/init | 0.7818 | 0.5885 | 1.73× | 1.33× | 1.90× | 1.71× | 4000 | 4000 | 69 | 6 |
| grid/policy | 0.2905 | 0.1639 | 2.05× | 1.77× | 2.14× | 1.99× | 512 | 512 | 1 | 1 |
| grid/q-index | 3.3070 | 3.2090 | 1.09× | 1.03× | 1.10× | 1.05× | 0 | 0 | 0 | 0 |
| grid/q-onehot | 16.1230 | 7.8820 | 2.14× | 2.05× | 1.63× | 1.58× | 0 | 0 | 0 | 0 |
| grid/sarsa-index | 2.9040 | 3.0950 | 0.99× | 0.94× | 0.97× | 0.99× | 0 | 0 | 0 | 0 |
| grid/sarsa-onehot | 16.1130 | 7.5680 | 2.18× | 2.13× | 1.62× | 1.62× | 0 | 0 | 0 | 0 |
| large/init | 41.5630 | 24.7090 | 2.50× | 1.68× | 2.43× | 1.72× | 229536 | 229537 | 4101 | 6 |
| large/policy | 17.5840 | 9.0390 | 2.14× | 1.95× | 2.05× | 2.12× | 32768 | 32768 | 1 | 1 |
| large/q-index | 3.5800 | 3.4410 | 1.10× | 1.04× | 1.08× | 1.04× | 0 | 0 | 0 | 0 |
| large/q-onehot | 780.7920 | 92.5340 | 8.95× | 8.44× | 3.07× | 3.10× | 0 | 0 | 0 | 0 |
| large/sarsa-index | 3.0710 | 3.1200 | 1.01× | 0.98× | 0.94× | 0.96× | 0 | 0 | 0 | 0 |
| large/sarsa-onehot | 783.9440 | 93.2930 | 8.69× | 8.40× | 3.11× | 3.11× | 0 | 0 | 0 | 0 |
| long/init | 495.7940 | 286.9790 | 1.59× | 1.73× | 1.92× | 1.64× | 2883763 | 2883752 | 32773 | 6 |
| long/policy | 219.7150 | 45.1980 | 3.17× | 4.86× | 0.95× | 2.65× | 262144 | 262209 | 1 | 3 |
| long/q-index | 5.6310 | 6.0800 | 0.96× | 0.93× | 0.96× | 0.89× | 0 | 0 | 0 | 0 |
| long/q-onehot | 6189.2790 | 776.3600 | 8.13× | 7.97× | 3.22× | 3.21× | 0 | 0 | 0 | 0 |
| long/sarsa-index | 4.0570 | 4.0670 | 1.03× | 1.00× | 0.93× | 0.91× | 0 | 0 | 0 | 0 |
| long/sarsa-onehot | 6516.0320 | 771.2760 | 8.34× | 8.45× | 3.19× | 3.11× | 0 | 0 | 0 | 0 |
| medium/init | 6.8080 | 3.9010 | 2.25× | 1.75× | 1.97× | 1.89× | 46496 | 46496 | 517 | 6 |
| medium/policy | 3.4880 | 1.1720 | 3.40× | 2.98× | 0.94× | 0.98× | 4096 | 4096 | 1 | 1 |
| medium/q-index | 4.7230 | 4.7680 | 1.05× | 0.99× | 1.02× | 1.06× | 0 | 0 | 0 | 0 |
| medium/q-onehot | 106.7650 | 19.2110 | 5.87× | 5.56× | 2.42× | 2.50× | 0 | 0 | 0 | 0 |
| medium/sarsa-index | 3.4740 | 3.6710 | 1.01× | 0.95× | 0.95× | 1.02× | 0 | 0 | 0 | 0 |
| medium/sarsa-onehot | 106.2670 | 18.2160 | 6.11× | 5.83× | 2.47× | 2.56× | 0 | 0 | 0 | 0 |
| tiny/init | 0.1684 | 0.1369 | 1.15× | 1.23× | 1.24× | 1.34× | 480 | 480 | 13 | 6 |
| tiny/policy | 0.0259 | 0.0192 | 1.32× | 1.35× | 1.37× | 1.41× | 64 | 64 | 1 | 1 |
| tiny/q-index | 2.6030 | 2.5530 | 1.05× | 1.02× | 1.08× | 1.05× | 0 | 0 | 0 | 0 |
| tiny/q-onehot | 4.1120 | 4.2890 | 1.00× | 0.96× | 1.03× | 1.00× | 0 | 0 | 0 | 0 |
| tiny/sarsa-index | 2.7270 | 2.8000 | 1.04× | 0.97× | 1.06× | 1.00× | 0 | 0 | 0 | 0 |
| tiny/sarsa-onehot | 4.1300 | 4.2730 | 1.02× | 0.97× | 1.23× | 1.01× | 0 | 0 | 0 | 0 |
| wide/init | 330.9360 | 108.8180 | 1.92× | 3.04× | 1.86× | 3.17× | 2124586 | 2124580 | 1029 | 6 |
| wide/policy | 307.4580 | 29.7830 | 7.33× | 10.32× | 5.09× | 8.29× | 8192 | 8256 | 1 | 3 |
| wide/q-index | 156.6770 | 22.9120 | 6.94× | 6.84× | 4.99× | 4.92× | 0 | 0 | 0 | 0 |
| wide/q-onehot | 358.2150 | 48.4660 | 7.40× | 7.39× | 3.60× | 3.57× | 0 | 0 | 0 | 0 |
| wide/sarsa-index | 81.4760 | 15.4900 | 5.13× | 5.26× | 4.18× | 4.20× | 0 | 0 | 0 | 0 |
| wide/sarsa-onehot | 280.1340 | 39.7800 | 7.00× | 7.04× | 3.22× | 3.22× | 0 | 0 | 0 | 0 |

## External comparisons with 1 worker

| Case | Operation | GoAI µs | NumPy µs | PyTorch µs | vs NumPy | vs PyTorch |
|---|---|---:|---:|---:|---:|---:|
| tiny | policy | 0.0247 | 0.2122 | 1.1836 | 8.58× | 47.88× |
| tiny | q-index | 2.5550 | 246.3737 |  | 96.43× |  |
| tiny | q-onehot | 4.3280 | 306.5729 |  | 70.83× |  |
| tiny | sarsa-index | 2.7860 | 157.1367 |  | 56.40× |  |
| tiny | sarsa-onehot | 4.2660 | 219.5300 |  | 51.46× |  |
| grid | policy | 0.1523 | 0.6523 | 1.4154 | 4.28× | 9.29× |
| grid | q-index | 3.3490 | 243.7031 |  | 72.77× |  |
| grid | q-onehot | 7.9410 | 310.0208 |  | 39.04× |  |
| grid | sarsa-index | 3.1430 | 160.6367 |  | 51.11× |  |
| grid | sarsa-onehot | 7.6470 | 228.9583 |  | 29.94× |  |
| medium | policy | 1.0420 | 3.2435 | 4.6693 | 3.11× | 4.48× |
| medium | q-index | 5.6630 | 249.5833 |  | 44.07× |  |
| medium | q-onehot | 20.6030 | 389.3242 |  | 18.90× |  |
| medium | sarsa-index | 4.6510 | 161.6250 |  | 34.75× |  |
| medium | sarsa-onehot | 19.7380 | 305.6901 |  | 15.49× |  |
| large | policy | 7.2680 | 36.9844 | 20.6498 | 5.09× | 2.84× |
| large | q-index | 12.8930 | 246.0886 |  | 19.09× |  |
| large | q-onehot | 95.3740 | 976.6628 |  | 10.24× |  |
| large | sarsa-index | 6.7070 | 161.8008 |  | 24.12× |  |
| large | sarsa-onehot | 93.1950 | 899.0339 |  | 9.65× |  |
| long | policy | 58.3490 | 198.7839 | 232.5781 | 3.41× | 3.99× |
| long | q-index | 12.4600 | 250.3854 |  | 20.10× |  |
| long | q-onehot | 769.6840 | 5737.4115 |  | 7.45× |  |
| long | sarsa-index | 11.9940 | 158.2136 |  | 13.19× |  |
| long | sarsa-onehot | 771.6200 | 5633.1172 |  | 7.30× |  |
| actions | policy | 5.0730 | 17.4531 | 29.6653 | 3.44× | 5.85× |
| actions | q-index | 13.2500 | 255.6627 |  | 19.30× |  |
| actions | q-onehot | 25.6080 | 397.5807 |  | 15.53× |  |
| actions | sarsa-index | 10.4040 | 169.0221 |  | 16.25× |  |
| actions | sarsa-onehot | 22.2250 | 315.2708 |  | 14.19× |  |
| wide | policy | 39.3390 | 150.8073 | 229.7252 | 3.83× | 5.84× |
| wide | q-index | 25.1370 | 290.3867 |  | 11.55× |  |
| wide | q-onehot | 51.0260 | 518.7383 |  | 10.17× |  |
| wide | sarsa-index | 19.8270 | 214.2044 |  | 10.80× |  |
| wide | sarsa-onehot | 45.4060 | 441.0690 |  | 9.71× |  |
| bandit | policy | 28.4220 | 166.4466 | 209.9701 | 5.86× | 7.39× |
| bandit | q-index | 70.2790 | 456.6823 |  | 6.50× |  |
| bandit | q-onehot | 78.2510 | 558.2097 |  | 7.13× |  |
| bandit | sarsa-index | 44.6990 | 328.5573 |  | 7.35× |  |
| bandit | sarsa-onehot | 53.3840 | 426.6029 |  | 7.99× |  |

## External comparisons with 12 workers

| Case | Operation | GoAI µs | NumPy µs | PyTorch µs | vs NumPy | vs PyTorch |
|---|---|---:|---:|---:|---:|---:|
| tiny | policy | 0.0222 | 0.2135 | 1.1302 | 9.64× | 51.00× |
| tiny | q-index | 2.7840 | 254.6406 |  | 91.47× |  |
| tiny | q-onehot | 4.2810 | 320.5638 |  | 74.88× |  |
| tiny | sarsa-index | 3.0160 | 164.2617 |  | 54.46× |  |
| tiny | sarsa-onehot | 4.4210 | 230.8112 |  | 52.21× |  |
| grid | policy | 0.2044 | 0.6627 | 1.4127 | 3.24× | 6.91× |
| grid | q-index | 3.5090 | 257.1628 |  | 73.29× |  |
| grid | q-onehot | 8.4180 | 330.2305 |  | 39.23× |  |
| grid | sarsa-index | 3.3790 | 167.6094 |  | 49.60× |  |
| grid | sarsa-onehot | 7.7790 | 242.7604 |  | 31.21× |  |
| medium | policy | 1.0510 | 3.3034 | 4.9284 | 3.14× | 4.69× |
| medium | q-index | 5.4970 | 262.9336 |  | 47.83× |  |
| medium | q-onehot | 20.4580 | 414.3555 |  | 20.25× |  |
| medium | sarsa-index | 4.9430 | 175.6810 |  | 35.54× |  |
| medium | sarsa-onehot | 19.4300 | 339.0378 |  | 17.45× |  |
| large | policy | 7.3670 | 37.4479 | 21.5247 | 5.08× | 2.92× |
| large | q-index | 6.6150 | 263.4128 |  | 39.82× |  |
| large | q-onehot | 91.8050 | 983.3711 |  | 10.71× |  |
| large | sarsa-index | 6.8100 | 169.1537 |  | 24.84× |  |
| large | sarsa-onehot | 91.8290 | 911.8073 |  | 9.93× |  |
| long | policy | 57.1170 | 197.9206 | 92.2174 | 3.47× | 1.61× |
| long | q-index | 12.3620 | 261.9115 |  | 21.19× |  |
| long | q-onehot | 760.0220 | 5764.0378 |  | 7.58× |  |
| long | sarsa-index | 12.2670 | 166.6002 |  | 13.58× |  |
| long | sarsa-onehot | 758.1890 | 5661.0924 |  | 7.47× |  |
| actions | policy | 5.5830 | 17.3229 | 30.0300 | 3.10× | 5.38× |
| actions | q-index | 13.4610 | 268.8646 |  | 19.97× |  |
| actions | q-onehot | 26.1730 | 432.1510 |  | 16.51× |  |
| actions | sarsa-index | 10.4440 | 178.9792 |  | 17.14× |  |
| actions | sarsa-onehot | 22.7530 | 336.3542 |  | 14.78× |  |
| wide | policy | 30.1160 | 153.8607 | 88.9948 | 5.11× | 2.96× |
| wide | q-index | 25.6520 | 309.5247 |  | 12.07× |  |
| wide | q-onehot | 51.3800 | 545.5104 |  | 10.62× |  |
| wide | sarsa-index | 19.9710 | 211.7148 |  | 10.60× |  |
| wide | sarsa-onehot | 45.7060 | 453.9987 |  | 9.93× |  |
| bandit | policy | 23.0610 | 165.5104 | 85.5794 | 7.18× | 3.71× |
| bandit | q-index | 70.1460 | 468.0130 |  | 6.67× |  |
| bandit | q-onehot | 77.8480 | 581.2864 |  | 7.47× |  |
| bandit | sarsa-index | 44.3980 | 342.3685 |  | 7.71× |  |
| bandit | sarsa-onehot | 52.7540 | 448.8229 |  | 8.51× |  |

## Longer checks

Five additional 300 ms samples per build at a 12-worker limit.
Each column is a median in microseconds per operation.

| Case | Old µs | New µs | Ratio |
|---|---:|---:|---:|
| Chain/Q | 1.6680 | 1.5640 | 1.07× |
| Chain/SARSA | 1.5980 | 1.5810 | 1.01× |
| tiny/policy | 0.0264 | 0.0194 | 1.36× |
| tiny/q-index | 2.6520 | 2.5010 | 1.06× |
| tiny/sarsa-index | 2.7450 | 2.7080 | 1.01× |
| large/policy | 17.6840 | 8.5870 | 2.06× |
| large/q-index | 3.5860 | 3.3370 | 1.07× |
| large/sarsa-index | 2.9470 | 3.0410 | 0.97× |
| bandit/policy | 308.5450 | 23.2840 | 13.25× |
| bandit/q-index | 619.5230 | 56.2850 | 11.01× |
| bandit/sarsa-index | 313.7720 | 30.0450 | 10.44× |

## Reproduction

Run at the repository root with NumPy, PyTorch and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 4706d8a65
cp rl/tabular_workload_test.go "$tmp/base/rl/"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./rl -o "$tmp/before")
  go test -tags "$tag" -c ./rl -o "$tmp/after"
  mkdir -p "$tmp/ref" "$tmp/new"
  GOAI_TD_DIR="$tmp/ref" GOMAXPROCS=1 "$tmp/before" -test.run '^TestExportTabular$'
  for w in 1 12; do
    GOAI_TD_DIR="$tmp/new" GOMAXPROCS=$w "$tmp/after" -test.run '^TestExportTabular$'
    diff -qr "$tmp/ref" "$tmp/new"
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase" -test.run '^$' -test.benchmem -test.benchtime=100ms \
        -test.bench '^BenchmarkTabular(Chain|Workload)$'
    done
    if [ -z "$tag" ]; then
      VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_tabular.py "$tmp/after" --workers "$w" --rounds 5
    fi
  done
  if [ -z "$tag" ]; then
    for phase in before after after before before after after before before after; do
      echo "$phase"
      GOMAXPROCS=12 "$tmp/$phase" -test.run '^$' -test.benchmem -test.benchtime=300ms \
        -test.bench '^BenchmarkTabularChain$|^BenchmarkTabularWorkload$/^(tiny|large|bandit)$/^(policy|q-index|sarsa-index)$'
    done
  fi
done
rm "$tmp/base/rl/tabular_workload_test.go"
git worktree remove "$tmp/base"
```
