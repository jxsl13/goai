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
once at the end. NaN results take the previous path. The dispatch covers
the measured M2 family, Q4_K, Q5_K, Q5_0 and Q8_0, and projection widths
from 512 to 2,048. Previously selected specialized kernels still run first.

The layer replay above compares the complete routed CPU output against the
previous build. Repeating the six-pair experiment in each build also
checks that the partition has no effect on the result. Compare the logged
FP32 fingerprints across binaries as well as within each run. Each
candidate uses the same quantized weights and the same recorded routes.
