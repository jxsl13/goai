# Short mixed-quantization prefill on M2 Pro

Five fresh-process campaigns compared GoAI with llama.cpp v1.1.0 b12774
(`171527522`) on a 32 GiB M2 Pro with macOS 27.0.1. The Go builds used
Go 1.27.4 with SIMD and cgo. Both engines used the same TinyLlama-1.1B Q4_K_M
GGUF (SHA-256 `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`),
Metal and f16 KV. Each synchronized forward began at position zero and
computed the final prompt logits. Sampling, tokenization and downloading
logits were outside the timed interval.

| Prompt tokens | GoAI tokens/s | llama.cpp tokens/s | GoAI/llama.cpp per campaign |
|---:|---:|---:|---|
| 16 | 1,095.7 | 997.9 | 1.100, 1.096, 1.101, 1.100, 1.094 |
| 32 | 1,458.5 | 1,430.6 | 1.017, 1.019, 1.020, 1.020, 1.020 |
| 64 | 1,795.0 | 1,803.1 | 0.984, 0.997, 0.997, 0.993, 0.997 |
| 128 | 1,991.0 | 1,997.1 | 0.976, 0.996, 1.002, 0.997, 0.994 |
| 256 | 2,210.5 | 2,136.6 | 1.031, 1.035, 1.036, 1.033, 1.035 |
| 512 | 2,236.8 | 2,218.2 | 1.008, 1.009, 1.008, 1.008, 1.010 |
| 1,024 | 2,208.3 | 2,148.7 | 1.028, 1.028, 1.027, 1.028, 1.028 |
| 2,048 | 2,067.5 | 2,012.9 | 1.026, 1.027, 1.028, 1.027, 1.026 |

Each rate is the median of five campaign medians. Each campaign measured six
GoAI forwards bracketed by two runs of three llama-bench samples. The engines
used their own synthetic token IDs. GoAI led all five campaigns at six of the
eight lengths. Reproduce with the selected llama-bench on PATH.

```sh
GOEXPERIMENT=simd GOAI_TINYLLAMA_GGUF=/path/to/model.gguf \
  go test -count=1 -v -run '^TestTinyLlamaVsLlamaCpp$/^pp(16|32|64|128|256|512|1024|2048)$' ./llamagpu
```

## Within-GoAI comparison

Each campaign also alternated fresh processes from `37f43c5a` and the
candidate, reversing their order every other campaign. Each prompt shape was
warmed and timed five times. The table shows medians of the five process
medians. The [1,230 samples](samples.csv) cover both comparisons.

| Prompt tokens | Previous ms | New ms |
|---:|---:|---:|
| 8 | 9.530 | 9.527 |
| 16 | 14.615 | 14.658 |
| 23 | 20.301 | 19.880 |
| 24 | 20.412 | 19.258 |
| 25 | 23.888 | 22.865 |
| 26 | 23.909 | 22.881 |
| 27 | 24.020 | 22.990 |
| 28 | 24.047 | 23.009 |
| 29 | 24.094 | 23.101 |
| 30 | 24.122 | 23.090 |
| 31 | 24.147 | 23.215 |
| 32 | 22.960 | 21.992 |
| 33 | 35.696 | 35.623 |
| 64 | 35.601 | 35.571 |
| 256 | 115.672 | 115.831 |

The 25–32 token homogeneous projections share their output rows across two
token tiles per SIMD group. Repeated short mixed Q/K/V projections consume
all three original quantized segments in one dispatch. The first short batch
for each group runs through MPS. An earlier variant skipped that setup and
increased subsequent 33-token prefill from 35.6 to 38.7 ms. Preserving it
restored the control with both increasing and decreasing prompt lengths.
A discarded command buffer leaves the group eligible for initialization on
the next submission.

Two English prompts and ascending IDs were tested with f32 and f16 KV at
lengths 8, 16, 23 through 33, 64 and 256. All 5,760,000 final prompt and
following decode logits, and all 2,880 greedy continuation tokens, matched
bit for bit. Dedicated coverage compares the grouped raw projection with the
longer MPS reference before and after the group has been initialized.
