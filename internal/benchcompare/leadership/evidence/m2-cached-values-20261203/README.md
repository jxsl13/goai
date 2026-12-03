# Paired-query cached attention on M2 Pro

Five fresh-process campaigns alternated GoAI at `60936b70` with the updated
value kernel. Each build also ran a live comparison with llama.cpp v1.1.0,
b12774 (`171527522`). Both engines used the same TinyLlama-1.1B Q4_K_M
weights and f16 KV on a 32 GiB M2 Pro running macOS 27.0.1. GoAI used
Go 1.27.4 with SIMD and cgo. The GGUF SHA-256 was
`9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`.

Each engine populated the prefix before timing. Each throughput is the median
of five campaign medians. A campaign timed six synchronized GoAI forwards,
bracketed by two runs of three llama-bench samples. The engines used their
own synthetic token IDs. Tokenization, sampling and downloading logits were
outside the timed interval.

| Cached tokens | Appended tokens | Previous GoAI tok/s | Updated GoAI tok/s | llama.cpp tok/s |
|---:|---:|---:|---:|---:|
| 128 | 32 | 1,356.2 | 1,374.9 | 1,408.5 |
| 512 | 32 | 1,253.2 | 1,308.8 | 1,341.8 |
| 1,536 | 32 | 1,001.2 | 1,143.4 | 1,177.1 |
| 512 | 64 | 1,480.0 | 1,561.9 | 1,672.1 |
| 1,024 | 128 | 1,402.5 | 1,585.9 | 1,749.5 |
| 1,536 | 256 | 1,298.1 | 1,584.4 | 1,753.3 |

GoAI improved in all 30 shape/campaign pairs. llama.cpp led every append.
Empty-context controls changed from 1,091.2 to 1,091.3 tokens/s at 16 tokens,
1,768.1 to 1,766.5 at 64 and 2,206.6 to 2,212.0 at 256. The single-token
decode control at depth 512 changed from 189.7 to 185.6 tokens/s. Seven more
paired campaigns that ran only that control reversed the ordering, at 185.5
and 190.1. Single-token decode uses a separate kernel.
[Campaign samples](samples.csv) and [isolated decode samples](decode-control.csv).

## GPU attribution and numerical checks

Each campaign also profiled the GoAI forward in a separate process. The
table gives medians of the per-forward sums of value-encoder GPU durations.
Profiling uses GPU timestamps and has different overhead from the throughput
run. The [stage samples](profile.csv) also record score-encoder times and
the number of MPS operations outside the encoder counters.

| Cached tokens | Appended tokens | Previous value stage ms | Updated value stage ms |
|---:|---:|---:|---:|
| 128 | 32 | 1.419 | 1.085 |
| 1,536 | 32 | 8.308 | 3.985 |
| 1,536 | 256 | 68.080 | 31.444 |

Adjacent threads compute two queries for one head and access the same value
features. The first two levels of the decode reduction tree use threadgroup
memory. The remaining three use SIMD shuffles. The GPU regression checks
both KV precisions, an odd final query, destination guard values and
score-tile reuse within ordinary and concurrent command buffers.

A separate model check used two English prompts and ascending IDs at seven
cached-append shapes with f32 and f16 KV. All 2,688,000 final prompt and
following decode logits, and all 1,344 greedy continuation tokens, matched
the previous build bit for bit.

Put the selected llama-bench on PATH to reproduce the unprofiled comparison.

```sh
GOEXPERIMENT=simd GOAI_TINYLLAMA_GGUF=/path/to/model.gguf \
  go test -count=1 -v -run '^TestTinyLlamaVsLlamaCpp$/^(pp[0-9]+_ctx[0-9]+|pp16|pp64|pp256|tg64_ctx512)$' ./llamagpu
```
