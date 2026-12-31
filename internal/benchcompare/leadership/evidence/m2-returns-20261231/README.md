# Discounted returns and generalized advantage estimation

Apple M2 Pro, darwin/arm64, Go 1.27.5, Python 3.14.7, NumPy 2.5.1,
SciPy 1.18.0, Numba 0.68.1 and llvmlite 0.50.0. All runs use one
worker. Inputs are deterministic float64 time-major trajectories with
gamma 0.99 and lambda 0.95. The final step uses the bootstrap flags.
The [fixture generator](../../../../../rl/returns_workload_test.go)
specifies the episode boundaries.

## Time-major inputs and outputs

[Paired measurements](columns.txt) compare gathering each environment
into reusable scratch, calling the original single-trajectory functions
and scattering their outputs against the new batch functions writing
directly into the same output layout. The single-trajectory API allocates
its results. All batch measurements reported zero allocations. Each Go
table uses median nanoseconds from five interleaved 150 ms samples.
Speedup divides the first timing by the second.

| Case | Per environment loop | Batch | Speedup |
|---|---:|---:|---:|
| odd/discount | 2592 | 578.8 | 4.48× |
| odd/gae | 4845 | 1099 | 4.41× |
| vector/discount | 11693 | 695.2 | 16.82× |
| vector/gae | 25724 | 2110 | 12.19× |
| wide/discount | 228611 | 14740 | 15.51× |
| wide/gae | 462223 | 34854 | 13.26× |
| parallel/discount | 3.54648e+06 | 126548 | 28.02× |
| parallel/gae | 6.55589e+06 | 271853 | 24.12× |

## External comparisons

[Raw results](compare.csv) use the same exported inputs. GoAI and
Numba write into preallocated arrays. Numba enables multiply-add
contraction and specializes the one-environment loop. Timings include
Python dispatch and exclude JIT compilation. SciPy lfilter allocates
the result and runs along reversed time for discounted returns. The
Go samples use 100 ms each. Python repeats warmed calls in groups
lasting at least 20 ms during calibration. Times are medians of five
samples in nanoseconds. The last column compares Numba with GoAI.

| Case | Steps | Environments | GoAI | Numba | SciPy | Numba / GoAI |
|---|---:|---:|---:|---:|---:|---:|
| short/discount | 64 | 1 | 41.54 | 262.98 | 3171.57 | 6.33× |
| short/gae | 64 | 1 | 75.55 | 599.62 |  | 7.94× |
| single/discount | 4096 | 1 | 5157.0 | 5290.51 | 18831.22 | 1.03× |
| single/gae | 4096 | 1 | 5648.0 | 6131.14 |  | 1.09× |
| long/discount | 65536 | 1 | 83420.0 | 82180.83 | 255780.27 | 0.99× |
| long/gae | 65536 | 1 | 88042.0 | 87938.8 |  | 1.00× |
| odd/discount | 129 | 7 | 604.3 | 833.64 | 6810.34 | 1.38× |
| odd/gae | 129 | 7 | 1128.0 | 1317.53 |  | 1.17× |
| vector/discount | 128 | 32 | 710.6 | 1654.57 | 20104.98 | 2.33× |
| vector/gae | 128 | 32 | 2095.0 | 4189.12 |  | 2.00× |
| wide/discount | 512 | 128 | 15096.0 | 30299.11 | 266537.44 | 2.01× |
| wide/gae | 512 | 128 | 34725.0 | 67177.16 |  | 1.93× |
| parallel/discount | 1024 | 512 | 121605.0 | 257678.71 | 3756625.05 | 2.12× |
| parallel/gae | 1024 | 512 | 296291.0 | 633885.4 |  | 2.14× |

The compiled Numba loop narrowly led on the longest single trajectory.
All GAE advantages and targets matched Numba exactly. Discounted
returns differed by at most 2.23e-15 across the two references.
TestBatchMatchesSingle compares every trajectory with the original
API by float64 bits. TestBatchReturns checks the recurrence independently,
including odd widths, terminal boundaries and partial vector groups.

## Portable and native batch paths

[Batch logs](batch.txt) compare the same source with and without the
purego build tag. ARM64 vectorizes groups of eight samples when at
least eight environments are present. Shorter widths use scalar loops.

| Case | Pure Go | Native | Speedup |
|---|---:|---:|---:|
| short/discount | 40.8 | 41.35 | 0.99× |
| short/gae | 75.75 | 76.18 | 0.99× |
| single/discount | 5182 | 5045 | 1.03× |
| single/gae | 5525 | 5538 | 1.00× |
| long/discount | 80963 | 82030 | 0.99× |
| long/gae | 87128 | 86973 | 1.00× |
| odd/discount | 654.5 | 603.9 | 1.08× |
| odd/gae | 1109 | 1129 | 0.98× |
| vector/discount | 1432 | 711.7 | 2.01× |
| vector/gae | 5084 | 2118 | 2.40× |
| wide/discount | 23646 | 15151 | 1.56× |
| wide/gae | 82132 | 34608 | 2.37× |
| parallel/discount | 190152 | 130205 | 1.46× |
| parallel/gae | 659760 | 319868 | 2.06× |

## Single-trajectory controls

[Single-trajectory logs](single.txt) include allocation. The longest
GAE case took about 6% longer and the 4096-step case improved by 15%
in speed. The unmodified discount function also varied across builds.

| Case | Before | After | Speedup |
|---|---:|---:|---:|
| short/discount | 102.8 | 110.7 | 0.93× |
| short/gae | 203.5 | 200 | 1.02× |
| single/discount | 7636 | 7173 | 1.06× |
| single/gae | 10691 | 9298 | 1.15× |
| long/discount | 113071 | 115732 | 0.98× |
| long/gae | 151528 | 160101 | 0.95× |

## Reproduction

Run at the repository root with the Python libraries above installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 1dd922aa4
cp rl/returns_workload_test.go "$tmp/base/rl/"
(cd "$tmp/base" && go test -c ./rl -o "$tmp/before.test")
rm "$tmp/base/rl/returns_workload_test.go"
git worktree remove "$tmp/base"
go test -c ./rl -o "$tmp/after.test"
go test -tags purego -c ./rl -o "$tmp/pure.test"
export GOMAXPROCS=1
for phase in before after after before before after after before before after;do
 echo "$phase"
 "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkRolloutSingle$' -test.benchmem -test.benchtime=150ms
 name=Columns
 if [ "$phase" = after ];then name=Batch;fi
 "$tmp/$phase.test" -test.run '^$' -test.bench "^BenchmarkRollout${name}$/(odd|vector|wide|parallel)/" -test.benchmem -test.benchtime=150ms
done
for phase in pure after after pure pure after after pure pure after;do
 echo "$phase"
 "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkRolloutBatch$' -test.benchmem -test.benchtime=150ms
done
python3 testdata/bench_returns.py "$tmp/after.test"
```
