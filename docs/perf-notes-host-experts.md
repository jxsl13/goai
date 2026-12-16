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
