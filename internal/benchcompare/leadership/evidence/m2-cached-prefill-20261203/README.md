# Extending a cached prompt on M2 Pro

Both engines first populated a prefix, then computed final logits for the
appended tokens. The prefix was prepared outside the timed interval. GoAI
used Go 1.27.4 with SIMD and cgo. llama.cpp v1.1.0 b12774 (`171527522`) used
full Metal offload and automatic Flash Attention. Both read TinyLlama-1.1B
Q4_K_M with f16 KV on a 32 GiB M2 Pro running macOS 27.0.1. The GGUF SHA-256
was `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`.

Each of three fresh processes took six synchronized GoAI measurements,
bracketed by two runs of three llama-bench measurements. Rates below are
medians of the three campaign medians. Sampling, tokenization and host-logit
copies were outside the timed interval.

| Cached tokens | Appended tokens | GoAI tokens/s | llama.cpp tokens/s |
|---:|---:|---:|---:|
| 128 | 32 | 1,145.4 | 1,414.4 |
| 512 | 32 | 833.8 | 1,337.1 |
| 1,536 | 32 | 496.6 | 1,181.1 |
| 512 | 64 | 934.7 | 1,679.0 |
| 1,024 | 128 | 655.2 | 1,750.6 |
| 1,536 | 256 | 486.5 | 1,753.0 |

The [216 samples](samples.csv) cover the default model path.
Run the comparison with the selected llama-bench on PATH.

```sh
GOEXPERIMENT=simd GOAI_TINYLLAMA_GGUF=/path/to/model.gguf \
  go test -count=1 -v -run '^TestTinyLlamaVsLlamaCpp$/^pp[0-9]+_ctx' ./llamagpu
```

## Attention accuracy

The explicit f32 Metal `Recorder.FlashMM` operation now aligns query row
`i` with key `sk-sq+i` in a cached causal prompt. A scalar softmax reference
checks every output feature, including the final partial eight-row tile.

An experimental automatic matrix-unit route for cached f32 and f16 KV kept
all 1,344 tested greedy continuation tokens. Four of 42 model cases exceeded
the existing 0.002 normalized logit RMSE threshold. The largest observed
error was 0.00443 for 32 tokens after a 128-token prefix. The default cached
prompt path retains its previous arithmetic. Across the same 42 cases, the
shipping builds matched on all 2,688,000 prompt and following decode logits.
