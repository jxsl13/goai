# Qwen routed experts on the M2 Pro CPU

The `qwen35moe` path supports `--cpu-moe` for all target blocks and
`--n-cpu-moe N` for the first N. Attention, recurrent state and shared
experts stay on Metal. Each selected block finishes its Metal command
buffer after normalization. The CPU reads the normalized rows and
computes the router and selected experts. Metal adds the result to the
residual stream and continues. The decoder disables speculative recording
of the next command buffer because the host work needs actual input.

## Working set and generation

The test used Go 1.27.5 on an Apple M2 Pro with 32 GiB of unified memory,
`Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, one slot and a 256-token paged pool.
The checkpoint has 20.60 GiB of weights in every configuration. The
Metal column measures the change in device allocation at construction.
The host planner still charges the full checkpoint against available RAM.

Each process ran the same five-token prompt twice, releasing the slot
between runs. The table shows the second prefill and the next 12 greedy
decode steps. All eight sequences of 13 token IDs matched. System
pageouts were unchanged across this sweep.

| CPU expert layers | Metal allocation | Prefill | Decode tokens/s |
| --- | ---: | ---: | ---: |
| 0 | 20.18 GiB | 81.6 ms | 34.0 |
| 1 | 19.72 GiB | 87.2 ms | 31.1 |
| 4 | 18.36 GiB | 98.4 ms | 28.8 |
| All | 1.87 GiB | 274.5 ms | 17.8 |

A separate comparison used all routed experts on the CPU. Previously,
expert prefill ran serially when Metal was the default backend even
with the CPU explicitly selected. In two opposite-order process pairs,
warm prefill took 497.4 and 500.9 ms with serial execution, versus
271.7 and 273.7 ms using the registered CPU expert kernel. These
short probes do not establish sustained generation speed.

## Server comparison

We sent three localhost requests per configuration with one slot,
512 context tokens, greedy sampling, no prompt reuse and the prompt
“The capital of France is”. All requests reported five prompt tokens
and 32 output tokens. GoAI used `--calibrate off --speculative off
--fit-target 1024`. The comparison used the macOS ARM64 build of
[llama.cpp b13361](https://github.com/ggml-org/llama.cpp/releases/tag/b13361)
(`96ffc6887`). The table gives median elapsed seconds.

| CPU expert layers | GoAI | llama-server |
| --- | ---: | ---: |
| 0 | 1.007 | 0.793 |
| 4 | 1.194 | 0.834 |
| All | 2.180 | 2.138 |

GoAI produced the same completion across placements. llama-server
matched it with zero and four CPU layers. With all experts on the CPU,
llama-server repeated the question after “Paris.” That row compares
equal output lengths with different text. These are separate process
runs. Two later attempts at repeating the full-Metal GoAI run stopped
at the RAM check when less host memory was available.

## Nonconsecutive target blocks (#1877)

On the same M2 Pro and Qwen3.6-35B-A3B-UD-Q4_K_M checkpoint, we
selected blocks 1, 7, 19 and 31 with the same argument on both servers.

```sh
-ot '^blk[.](1|7|19|31)[.]ffn_(gate|up|down)_exps[.]weight$=CPU'
```

GoAI also runs each selected router on the CPU. The planner charged
1.82 GiB to host experts and retained the entire 20.60 GiB checkpoint
in the host budget. The Go options `WithMetalCPUExperts` and
`WithQwen35CPUExperts` now take a slice of zero-based block indices.
The CLI converts the first-N and all-block flags to the same selection
as tensor overrides before computing the calibration key.

With Go 1.27.5 and [llama.cpp b13364](https://github.com/ggml-org/llama.cpp/releases/tag/b13364)
(`d525f61eb`, macOS arm64), each server ran three requests in each of
two processes. The second pass reversed process order. One slot, 512
context tokens, the same five-token prompt as above, no prompt reuse
and 32 greedy outputs produced identical text across all 18 requests.
GoAI used `--calibrate off --fit-target 1024 --speculative off`.

| Placement | Median HTTP time, six requests | Median excluding each process's first request |
| --- | ---: | ---: |
| GoAI, blocks 1, 7, 19, 31 | 876 ms | 867 ms |
| GoAI, first four blocks | 833 ms | 826 ms |
| llama-server b13364, blocks 1, 7, 19, 31 | 978 ms | 957 ms |

GoAI's first sparse request took 2.475 s on the first pass and
0.911 s on the second. System pageouts rose by 133 across the first
pass. On the reverse pass the counter rose by 272 during llama-server
and stayed flat during both GoAI runs. These are system-wide counters.
This short, explicitly sized configuration does not establish that the
model fits at default settings or that sparse placement is faster than
the first four blocks.

## Host expert scheduling

On an M2 Pro (8 performance and 4 efficiency cores), replay the first
1, 8, 16, 32 and 64 tokens of the recorded Qwen3.6-35B-A3B block 1 and
DeepSeek-V2-Lite blocks 1 and 3 expert assignments. Use the actual quantized
gate, up and down weights from those layers. The activations are deterministic
FP32 values and the mixture weights decrease with recorded rank. This measures
the routed CPU work. GPU synchronization, routing, shared experts, and the
rest of the request are outside the timer.

For prefill, compare the ordinary equal-expert-count ranges with contiguous
ranges cut at equal cumulative row targets. Pad the second plan with empty
entries so the production host kernel takes those cuts. Both plans use the
same pool, gather, projection, and final reduction in expert order. Plans are
built outside the timer. Measure decode separately with the actual single-row
kernel, which distributes just the selected experts. Warm each plan, alternate
their order for six pairs, and verify all returned FP32 values bit for bit.

For each scheduled range, time from the first nonempty projection's entry
through its last return. Include empty ranges as zero. The max/mean ratio
measures the spread of these spans. It excludes the first gather and counts
work nested inside each projection. A range is a scheduling unit and can
run inline on the caller. The elapsed time for the complete routed layer
includes gathering, allocation, projection, and ordered reduction.

Go 1.27.5, 12 Go workers. Times are medians in milliseconds. The last column is the median of the six within-pair speed ratios.

| Model and block | Tokens | Count split, ms | Count max/mean | Row split, ms | Row max/mean | Speed ratio |
|---|---:|---:|---:|---:|---:|---:|
| Qwen 1 | 1 | 0.52 | 1.23 | — | — | — |
| Qwen 1 | 8 | 7.85 | 1.51 | 7.72 | 1.24 | 1.01× |
| Qwen 1 | 16 | 16.21 | 1.34 | 16.24 | 1.19 | 0.99× |
| Qwen 1 | 32 | 32.47 | 1.17 | 32.48 | 1.18 | 1.00× |
| Qwen 1 | 64 | 57.69 | 1.17 | 58.60 | 1.17 | 1.00× |
| DeepSeek 1 | 1 | 0.70 | 1.23 | — | — | — |
| DeepSeek 1 | 8 | 12.41 | 1.82 | 12.33 | 1.44 | 1.01× |
| DeepSeek 1 | 16 | 28.90 | 1.41 | 29.88 | 1.40 | 0.97× |
| DeepSeek 1 | 32 | 57.46 | 1.33 | 56.00 | 1.26 | 1.02× |
| DeepSeek 1 | 64 | 94.81 | 1.16 | 92.99 | 1.22 | 1.03× |
| DeepSeek 3 | 1 | 2.39 | 1.17 | — | — | — |
| DeepSeek 3 | 8 | 20.34 | 1.27 | 21.41 | 1.26 | 0.98× |
| DeepSeek 3 | 16 | 36.39 | 1.23 | 36.98 | 1.29 | 0.98× |
| DeepSeek 3 | 32 | 69.37 | 1.16 | 69.34 | 1.16 | 0.99× |
| DeepSeek 3 | 64 | 115.67 | 1.10 | 117.42 | 1.14 | 0.98× |

At 8 tokens in DeepSeek block 1 the slowest-to-mean ratio fell from 1.82 to
1.44 and the paired speed ratio was 1.01×. Across all prefill shapes it
ranged from 0.97× to 1.03× at 12 workers and from 0.99× to 1.02× at eight
workers. Equal row counts alone offered little wall-time benefit on these
three layers. In a separate CPU profile of the 64-token Qwen replay, the
three-column quantized dot loop accounted for 54.7% of samples directly,
Q5_K unpacking for 9.6% and Q4_K unpacking for 9.3%.

To repeat with local checkpoints:

```sh
export GOAI_BENCH_QWEN35_GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
export GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
GOMAXPROCS=12 go test ./internal/hostmoe -run '^TestHostExpertAssignmentReplay$' -v -count=1
```

### Exact short-row projection on M2

Count the rows assigned to each individual expert before sizing a matrix
kernel. At 64 prompt tokens, Qwen3.6 routes 512 token/expert pairs across
256 experts. A hot expert may process several rows while many experts
never run. The ordinary one-row dot and the exact batch tile for 16 or
more rows cover the two ends of this distribution.

For 2–15 rows, pack four activation rows by feature as FP64 and leave
each dequantized weight row contiguous in FP32. Use a NEON 4×4 tile,
widen two consecutive weight values at a time, and accumulate each output
in ascending feature order. An FP32 product is exactly representable in
FP64, so each finite dot retains the original reduction. Round to FP32
once at the end. NaN results take the previous path. The M2-family dispatch accepts Q4_K, Q5_K, Q5_0 and Q8_0 projections
with widths from 512 to 2,048, even input width, and output width divisible
by four. The measurements below used M2 Pro. Existing specialized kernels
still run first.

The layer replay above compares the complete routed CPU output against the
previous build. Repeating the six-pair experiment in each build also
checks that the partition has no effect on the result. Compare the logged
FP32 fingerprints across binaries as well as within each run. Each
candidate uses the same quantized weights and the same recorded routes.

In the M2 Pro layer comparison, lower the threshold of the existing
packed-weight NEON or AMX tile separately, then compare both against the
previous dispatch and the new tile. Rotate all four builds through every
launch position. The values below are milliseconds for the whole routed
layer, with the original equal-count worker assignment. Each build's
time is the median of four run medians, each based on six timed calls.
The speedup column is the median of the previous/new ratios within each
rotation. All four builds produced the same FP32 fingerprint in all nine
cases. The final production dispatch reproduced each previous fingerprint.

| Block | Prompt tokens | Previous | Packed NEON | Packed AMX | Short tile | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Qwen 1 | 8 | 9.44 | 7.09 | 9.99 | 4.78 | 2.02× |
| Qwen 1 | 32 | 35.33 | 24.95 | 33.81 | 16.52 | 2.07× |
| Qwen 1 | 64 | 64.37 | 42.88 | 58.34 | 29.70 | 2.12× |
| DeepSeek 1 | 8 | 13.64 | 12.68 | 16.06 | 7.48 | 1.83× |
| DeepSeek 1 | 32 | 61.84 | 35.63 | 52.55 | 29.24 | 2.17× |
| DeepSeek 1 | 64 | 101.33 | 51.04 | 74.40 | 42.06 | 2.34× |
| DeepSeek 3 | 8 | 22.57 | 18.59 | 25.47 | 13.91 | 1.64× |
| DeepSeek 3 | 32 | 74.34 | 46.91 | 62.55 | 32.15 | 2.28× |
| DeepSeek 3 | 64 | 107.58 | 59.72 | 78.81 | 50.67 | 2.12× |

Seven additional synthetic shapes tested the dispatch range. Use valid
quantized weights, fixed pseudorandom input and six alternating in-process
pairs. Compare every output bit. Each row gives the paired median speedup
for one full matrix product.

| Token rows | Output × input | Format | Speedup |
|---:|---|---|---:|
| 2 | 512 × 512 | Q4_K | 1.64× |
| 3 | 768 × 1,024 | Q5_K | 1.56× |
| 5 | 1,024 × 768 | Q8_0 | 1.91× |
| 9 | 1,536 × 1,536 | Q5_0 | 1.20× |
| 15 | 2,048 × 2,048 | Q4_K | 2.42× |
| 2 | 2,048 × 512 | Q5_K | 1.31× |
| 14 | 512 × 2,048 | Q4_K | 2.15× |

#### Full-server prefill

Qwen3.6-35B-A3B UD-Q4_K_M ran through gollama's HTTP completion handler
on the 19-core M2 Pro with all 40 routed expert blocks on CPU, one slot,
128 context rows, 12 Go workers, and calibration and speculation off.
The experimental binary toggled the short projection at request boundaries
on a single loaded model. The two arms therefore shared the same weights,
server, and compiled Metal pipelines. The switch is only in the measurement
build. Each arm first ran an untimed request at the measured prompt length.
Send the first 8, 32 or 64 IDs of the [recorded report](../internal/benchcompare/ggufparity/testdata/m2-20261218/qwen35moe-report-512.json)
and verify the server's prompt-token count. Disable prompt reuse.
Time from HTTP handler entry through completion of one greedy output token,
including prefill, selection and response serialization. This excludes the
network round trip. All emitted IDs matched between arms.

| Prompt tokens | Previous, ms | Short projection, ms | Paired speedup | Range, three pairs |
|---:|---:|---:|---:|---:|
| 8 | 390.7 | 266.2 | 1.470× | 1.456–1.490× |
| 32 | 1,486.0 | 828.9 | 1.855× | 1.680–1.897× |
| 64 | 2,004.7 | 1,161.5 | 1.725× | 1.705–1.727× |

A first five-output request on the eight-token prompt took 696 ms on the
previous path and 1,182 ms on the new path. Both arms had been warmed with
one output token. Repeat in a fresh process, warming five output tokens
in both arms before the comparison. Four alternating pairs then took
696 versus 550 ms (paired median 1.23×, range 1.15–1.40×). A one-token
prompt with five outputs exercises the ordinary single-row path. The same
control took 270 versus 276 ms (paired median 0.98×, range 0.94–1.06×).
All five generated IDs matched within every pair.

An independent CPU check compared the complete vocabulary presented to the
sampler on the first two draws. Use fixed token histories of lengths 1, 3,
7, 15 and 16 and check the greedy IDs as well as a fingerprint of every
finite logit in order. Separate baseline and revised binaries agreed on all
40 rows (6,080,000 values) across Qwen3.5-0.8B, Gemma 3 1B, LFM2.5-1.2B,
and TinyLlama 1.1B Chat, all Q4_K_M. This checks inference through those
architectures. The trained expert replay separately verifies that the new
kernel ran on the workload being timed.

For an external reproduction, build the previous server at
`05993bf45` and the revised server with Go 1.27.5. Start each in turn:

```sh
GOMAXPROCS=12 ./gollama -m "$GOAI_BENCH_QWEN35_GGUF" --alias expert \
  --n-cpu-moe 40 -np 1 -c 128 --no-mmproj --no-warmup --calibrate off --spec-type none
```

POST to `/v1/completions` with `model="expert"`, the integer prompt array,
`temperature=0`, `max_tokens=1` and `cache_prompt=false`. Warm each length
first. Compare alternating runs at the same length and report network
latency separately if using a remote client.
