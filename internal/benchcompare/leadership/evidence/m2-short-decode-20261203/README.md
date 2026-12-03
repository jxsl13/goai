# Short-context token generation on Apple M2 Pro

Generating 64 tokens from an empty binary16 KV cache reached 195.9
tokens/s, up from 184.4. llama.cpp measured 185.2 on the same
M2 Pro. The short decode kernel computes each key score once per head.
Eight SIMD groups share those scores and accumulate different value
features. Each lane retains the existing ascending key sequence, fused
multiply-add rounding and reduction tree.

For a matching f16-KV TinyLlama-1.1B Q4_K_M model, GoAI recorded a higher
median than llama.cpp in **19 of the 19 measured workloads**. GoAI
enabled `decoder.SetFastCachedAttention(true)` in both revisions. That
option selects the tiled cached-append kernel. The single-token improvement
also runs with default decoder settings, for both binary16 and float32
K/V. Results cover the listed M2 Pro and model.

| Workload | GoAI tokens/s | llama.cpp tokens/s | GoAI campaign wins |
|---|---:|---:|---:|
| pp16 | 1,139.8 | 996.5 | 8/8 |
| pp32 | 1,508.3 | 1,431.6 | 8/8 |
| pp64 | 1,835.8 | 1,804.4 | 8/8 |
| pp128 | 2,265.4 | 1,997.5 | 8/8 |
| pp256 | 2,330.1 | 2,136.3 | 8/8 |
| pp512 | 2,386.7 | 2,218.6 | 8/8 |
| pp1024 | 2,399.9 | 2,148.5 | 8/8 |
| pp2048 | 2,300.5 | 2,013.3 | 8/8 |
| pp32_ctx128 | 1,451.8 | 1,408.1 | 8/8 |
| pp32_ctx512 | 1,356.0 | 1,342.3 | 8/8 |
| pp32_ctx1536 | 1,299.1 | 1,176.6 | 8/8 |
| pp64_ctx512 | 1,706.3 | 1,662.5 | 8/8 |
| pp128_ctx1024 | 1,983.1 | 1,750.9 | 8/8 |
| pp256_ctx1536 | 1,961.6 | 1,751.6 | 8/8 |
| tg64 | 195.9 | 185.2 | 8/8 |
| tg64_ctx128 | 190.4 | 184.0 | 8/8 |
| tg64_ctx512 | 187.1 | 179.4 | 8/8 |
| tg64_ctx1024 | 182.7 | 177.7 | 8/8 |
| tg64_ctx1536 | 177.6 | 173.6 | 8/8 |

The machine had 32 GiB of unified memory and ran macOS 27.0.1. GoAI
used Go 1.27.4 with cgo and SIMD. llama.cpp v1.1.0 b12774 used its Metal
backend and automatic Flash Attention selection. Both engines used the
same GGUF (SHA-256
`9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`).

Eight independent pairs alternated which GoAI revision ran first. The
updated build ran all 19 workloads in each process. The previous build
at `4857f4a3` ran the affected empty-context generation and a 512-token
prefix generation control. Each GoAI process timed six synchronized
forwards per workload. Live llama-bench samples bracketed the forward
timings, three before and three after. The table gives medians of the
eight process medians. Generation ran one token per step with the
engines' own synthetic IDs. Prefill times exclude prefix construction,
tokenization, sampling and host logit downloads.
[All timed engine samples](samples.csv).

With float32 K/V, GoAI improved from 175.7 to 187.2 tokens/s
on the same 64-step workload. Each process timed six warmed generations
using the Go benchmark harness. The llama-bench build rejected
`-ctk f32`, so the float32 results compare the two GoAI revisions.
[Float32 generation samples](f32-decode.csv).

## Numerical checks

The single-query kernel covers 1 through 127 keys at head dimension 64.
The GPU regression checks three head layouts, both cache precisions, a
nonzero query offset, destination guards and lengths around the 32-key
lane boundaries against the established multi-query reduction.

Three trained-model streams per precision replayed 130 steps. Each
stream supplied its initial prompt tokens, then selected the token with
the highest logit. All 24,960,000 logits and 780 top-token IDs matched
the previous revision, including the first transition to split-K
attention at 128 keys. [Replay fingerprints](trained-fingerprints.csv).

## GPU operator sweep

A separate sweep tested six head layouts at 1, 8, 32, 63, 96 and 127 keys
in both cache precisions. Each shape ran at least 25 ms of warmup, then
nine command buffers containing 32 serial dispatches apiece. Four process
pairs alternated order. The updated path had a lower median GPU duration
in 72 of 72 shapes. The smallest speed ratio was 2.004×
at 32 query heads, 32 KV heads and one cached key using float32 K/V
(10.945 µs before and 5.461 µs after). [All GPU timings](operator.csv).

## Reproduction

Place llama-bench on PATH and point both revisions at the model.

```sh
export CGO_ENABLED=1 GOEXPERIMENT=simd GOTOOLCHAIN=go1.27.4
export GOAI_TINYLLAMA_GGUF=/path/to/tinyllama-1.1b-q4km.gguf
GOAI_BENCH_FAST_CACHED_ATTENTION=1 go test -count=1 -v -run '^TestTinyLlamaVsLlamaCpp$' ./llamagpu
go test -run '^$' -bench '^BenchmarkTinyLlamaShortDecode$/^f32$' -benchtime=6x ./llamagpu
GOAI_SHORT_DECODE_KERNEL_CSV=/tmp/operator.csv go test -count=1 -run '^TestShortDecodeKernelTimings$' ./backend/metal
GOAI_SHORT_DECODE_REPLAY_CSV=/tmp/decode.csv go test -count=1 -run '^TestTinyLlamaShortDecodeReplay$' ./llamagpu
```

Copy `llamagpu/short_decode_replay_test.go` to the earlier checkout to run
the same generation benchmark and replay there. The operator sweep uses
`backend/metal/short_decode_timing_test.go` on both revisions.
