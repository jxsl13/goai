# Sharing workers across image FFT passes

Apple M2 Pro, Go 1.27.5 darwin/arm64, SciPy 1.18.0 and NumPy 2.5.1.
[Workload definitions](../../../../../ops/realfft_workload_test.go)
and [barrier tests](../../../../../internal/realfft/passes_test.go).

## Scheduling

Both axes share a single dispatch to the bounded worker pool. A worker
claims consecutive bands of rows or column groups and reports its
completed range count after all first-pass bands have been claimed.
Only after those counts sum to the entire first pass may a worker
start the second. Progress depends on completed work, so even one
caller can finish a nested transform with every mailbox busy.

The nominal band width is half a worker's share, rounded down with
a minimum of one. The worker limit is eight for small images and
increases by one per 131072 work units above that minimum, subject
to pool size and GOMAXPROCS. Work units are the larger pass's group
count times its group length. Tasks poll at most 32768 times before
a blocking wait. This spends CPU time to reduce wake-up latency.
Transforms with a short axis or little work retain separate dispatch.
Large complex128 workspaces above 8192 values
also retain separate dispatch, avoiding an extra allocation per band.
The generic worker cache now covers up to 8192 values per buffer
for portable 1080p columns. The idle worker limit rises from under
2 MiB to under 4 MiB. The existing small-plane batch optimization
still runs both axes inside each plane worker.

## Paired Go measurements

As in the [output reuse comparison](../m2-fft-outputs-20270101/README.md),
the CPU context and argument lists are prepared before timing. Execute
allocates the result. Into supplies an existing destination. Prior is
b233d055f. Times are native microseconds, medians of three interleaved
samples targeting 120 ms each. Ratios divide prior by new. The final
two columns report Into allocation traffic excluding retained scratch
and the caller's buffers.

| Case | Direction | Workers | Prior Execute | New Execute | Ratio | Prior Into | New Into | Ratio | Prior B/op | New B/op |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| patch | forward | 1 | 207.2 | 207.5 | 1.00× | 196.3 | 196.8 | 1.00× | 320 | 320 |
| patch | forward | 12 | 96.0 | 95.9 | 1.00× | 73.2 | 73.3 | 1.00× | 3296 | 3296 |
| patch | inverse | 1 | 225.0 | 224.5 | 1.00× | 215.3 | 215.1 | 1.00× | 288 | 288 |
| patch | inverse | 12 | 100.8 | 100.8 | 1.00× | 78.7 | 78.5 | 1.00× | 2944 | 2944 |
| photo | forward | 1 | 548.3 | 547.3 | 1.00× | 510.1 | 511.8 | 1.00× | 392 | 388 |
| photo | forward | 12 | 245.2 | 235.9 | 1.04× | 180.3 | 149.0 | 1.21× | 459 | 641 |
| photo | inverse | 1 | 579.1 | 577.0 | 1.00× | 545.7 | 544.0 | 1.00× | 392 | 388 |
| photo | inverse | 12 | 243.6 | 229.8 | 1.06× | 170.9 | 145.6 | 1.17× | 456 | 645 |
| video | forward | 1 | 1768.0 | 1716.9 | 1.03× | 1681.6 | 1650.9 | 1.02× | 393 | 389 |
| video | forward | 12 | 520.2 | 477.4 | 1.09× | 422.2 | 378.6 | 1.12× | 525 | 808 |
| video | inverse | 1 | 1882.7 | 1830.1 | 1.03× | 1780.0 | 1756.3 | 1.01× | 393 | 389 |
| video | inverse | 12 | 530.5 | 509.0 | 1.04× | 415.5 | 415.4 | 1.00× | 983 | 896 |
| fullhd | forward | 1 | 4423.4 | 4324.9 | 1.02× | 4206.6 | 4194.4 | 1.00× | 396 | 392 |
| fullhd | forward | 12 | 996.6 | 839.6 | 1.19× | 861.4 | 703.4 | 1.22× | 435 | 584 |
| fullhd | inverse | 1 | 4500.7 | 4511.8 | 1.00× | 4318.7 | 4332.2 | 1.00× | 396 | 392 |
| fullhd | inverse | 12 | 997.2 | 849.3 | 1.17× | 837.7 | 704.7 | 1.19× | 434 | 585 |
| square | forward | 1 | 453.3 | 454.4 | 1.00× | 416.7 | 416.7 | 1.00× | 392 | 388 |
| square | forward | 12 | 226.7 | 218.1 | 1.04× | 163.9 | 133.3 | 1.23× | 533 | 577 |
| square | inverse | 1 | 480.6 | 484.0 | 0.99× | 446.7 | 447.2 | 1.00× | 392 | 388 |
| square | inverse | 12 | 223.1 | 202.4 | 1.10× | 159.4 | 120.3 | 1.33× | 480 | 612 |
| odd | forward | 1 | 298.3 | 300.8 | 0.99× | 274.8 | 274.4 | 1.00× | 384 | 384 |
| odd | forward | 12 | 165.9 | 134.9 | 1.23× | 125.3 | 79.4 | 1.58× | 416 | 568 |
| odd | inverse | 1 | 307.2 | 304.2 | 1.01× | 279.4 | 279.2 | 1.00× | 368 | 368 |
| odd | inverse | 12 | 168.4 | 139.3 | 1.21× | 125.2 | 84.5 | 1.48× | 400 | 552 |
| prime | forward | 1 | 320.5 | 318.9 | 1.00× | 305.3 | 304.9 | 1.00× | 320 | 320 |
| prime | forward | 12 | 153.4 | 121.7 | 1.26× | 124.9 | 88.7 | 1.41× | 352 | 504 |
| prime | inverse | 1 | 332.4 | 333.2 | 1.00× | 317.9 | 316.6 | 1.00× | 288 | 288 |
| prime | inverse | 12 | 155.0 | 124.0 | 1.25× | 126.9 | 84.2 | 1.51× | 320 | 472 |
| power | forward | 1 | 207.6 | 207.4 | 1.00× | 189.7 | 189.0 | 1.00× | 384 | 384 |
| power | forward | 12 | 132.7 | 110.6 | 1.20× | 97.9 | 68.2 | 1.43× | 416 | 568 |
| power | inverse | 1 | 242.6 | 242.5 | 1.00× | 224.7 | 225.3 | 1.00× | 368 | 368 |
| power | inverse | 12 | 148.0 | 120.5 | 1.23× | 111.6 | 76.4 | 1.46× | 400 | 552 |

## Longer allocating controls

The [repeat](bwcheck.txt) compares ordinary Execute with a twelve-worker
limit at 56fc48d98, before output reuse, at b233d055f, immediately
before this change, and at this revision. Times are median microseconds
from four interleaved samples targeting 240 ms each. Both ratios divide
the corresponding earlier time by the new time.

| Case | Direction | Before reuse | Prior | New | Before reuse / new | Prior / new |
|---|---|---:|---:|---:|---:|---:|
| square | forward | 229.1 | 231.7 | 217.7 | 1.05× | 1.06× |
| square | inverse | 226.3 | 232.3 | 205.2 | 1.10× | 1.13× |
| odd | forward | 164.2 | 171.7 | 138.8 | 1.18× | 1.24× |
| odd | inverse | 164.6 | 174.7 | 142.9 | 1.15× | 1.22× |
| prime | forward | 150.1 | 154.9 | 123.5 | 1.22× | 1.25× |
| prime | inverse | 152.3 | 155.9 | 125.7 | 1.21× | 1.24× |
| power | forward | 132.6 | 134.8 | 113.2 | 1.17× | 1.19× |
| power | inverse | 145.2 | 148.2 | 124.8 | 1.16× | 1.19× |

## External comparisons

The [driver](../../../fft_compare.py) measures native GoAI again over
three 100 ms samples. The reuse columns divide NumPy FFT time using
a preallocated output by GoAI Into time. The allocating columns
divide SciPy time by ordinary GoAI Execute time. Ratios above one
favor GoAI. Python times are medians of three calls after warm-up.
Worker settings limit GOMAXPROCS, SciPy FFT workers and native thread
pools. NumPy's FFT API has no explicit worker argument, so the
twelve-worker reuse results can reflect different parallelism.

| Case | Direction | Reuse 1 | Allocate 1 | Reuse 12 | Allocate 12 |
|---|---|---:|---:|---:|---:|
| fullhd | forward | 2.12× | 0.81× | 12.80× | 0.93× |
| fullhd | inverse | 1.15× | 1.11× | 7.07× | 1.15× |
| odd | forward | 0.54× | 0.49× | 1.80× | 1.28× |
| odd | inverse | 0.66× | 0.63× | 2.23× | 1.37× |
| patch | forward | 1.23× | 0.44× | 3.38× | 1.15× |
| patch | inverse | 0.78× | 0.51× | 2.19× | 1.18× |
| photo | forward | 1.85× | 0.76× | 6.40× | 0.93× |
| photo | inverse | 1.12× | 1.06× | 4.19× | 1.02× |
| power | forward | 0.76× | 0.63× | 2.14× | 1.24× |
| power | inverse | 0.83× | 0.72× | 2.42× | 1.12× |
| prime | forward | 1.52× | 1.44× | 5.25× | 3.82× |
| prime | inverse | 1.51× | 1.47× | 5.68× | 3.89× |
| square | forward | 1.87× | 0.74× | 6.16× | 0.89× |
| square | inverse | 1.24× | 1.10× | 4.64× | 1.05× |
| video | forward | 2.03× | 0.80× | 8.75× | 0.85× |
| video | inverse | 1.17× | 1.13× | 4.98× | 0.98× |

## Results and limitations

All eight longer allocating controls were faster than both prior
revisions. Against the pre-reuse build the ratios ranged from 1.05×
to 1.22×. With a twelve-worker limit, native odd-width forward Into
fell from 125.3 to 79.4 µs, while dispatch allocation traffic rose
from 416 to 568 bytes. The portable 1080p forward Into median fell
from 2118 to 1725 µs and allocation traffic from 1082049 to 568 bytes.
Native 720p inverse Into was essentially unchanged.

All 64 GoAI output comparisons matched the prior bytes and passed
the NumPy and SciPy checks. Maximum relative L2 errors against the
Python implementations were below 2.45e-7 for float32 and 1e-15 for
float64. NumPy still led five of sixteen native reuse comparisons at
one worker. SciPy led both allocating 720p operations at twelve workers.

## Verification

The tests use a delayed first pass, irregular band counts, nested
dispatches and concurrent transforms. The second pass reads every
first-pass element to catch publication before the entire range is
ready. The [existing FFT tests](../../../../../internal/realfft/image32_arm64_test.go)
also check the numerical fallback when a worker encounters extreme
inputs, and compare serial and parallel output bytes.

The external driver compares against the previous build and against
NumPy and SciPy independently. Both relative L2 error and maximum
absolute error relative to the largest reference magnitude must
stay below 1e-5 for float32 and 1e-12 for float64.

| Build | Workers | Go samples | External timing and errors |
|---|---:|---|---|
| Native | 1 | [log](bw-p1.txt) | [CSV](bw-p1.csv) |
| Native | 12 | [log](bw-p12.txt) | [CSV](bw-p12.csv) |
| Pure Go | 1 | [log](bwpurego-p1.txt) | [CSV](bwpurego-p1.csv) |
| Pure Go | 12 | [log](bwpurego-p12.txt) | [CSV](bwpurego-p12.csv) |

## Reproduction

Run from the repository root with the Python dependencies above.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" b233d055f
git worktree add --detach "$tmp/prior" 56fc48d98
cp ops/realfft_workload_test.go "$tmp/prior/ops/"
(cd "$tmp/prior" && go test -c ./ops -o "$tmp/prior.test")
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./ops -o "$tmp/base$tag.test")
  go test -tags="$tag" -c ./ops -o "$tmp/new$tag.test"
  (cd ops && "$tmp/new$tag.test" -test.run FFT)
  for p in 1 12; do
    for phase in base new new base base new; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^BenchmarkFFTOutputs$' -test.benchmem -test.benchtime 120ms
    done > "$tmp/bw$tag-p$p.txt"
    VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/fft_compare.py \
      "$tmp/new$tag.test" --base "$tmp/base$tag.test" --outputs \
      --workers "$p" --rounds 3 > "$tmp/bw$tag-p$p.csv"
  done
done
for phase in prior base new new base prior prior base new new base prior; do
  echo "$phase"
  GOMAXPROCS=12 "$tmp/$phase.test" -test.run '^$' \
    -test.bench '^BenchmarkFFTOutputs$/(odd|square|power|prime)/.*/execute$' \
    -test.benchmem -test.benchtime 240ms
done > "$tmp/bwcheck.txt"
rm "$tmp/prior/ops/realfft_workload_test.go"
git worktree remove "$tmp/prior"
git worktree remove "$tmp/base"
```
