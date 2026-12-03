# Short TinyLlama prefill on Apple M2 Pro

Five fresh-process campaigns compared GoAI with llama.cpp v1.1.0, b12774
(`171527522`), on a 32 GiB M2 Pro with macOS 27.0.1. The Go builds used
Go 1.27.4 with SIMD and cgo. Both engines used Metal and f16 K/V with the same
TinyLlama-1.1B Q4_K_M GGUF, SHA-256
`9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`.
Both computed the final prompt logits and synchronized GPU execution.
Each engine generated its own synthetic input IDs. Tokenization, sampling,
and host copies of logits were outside the timed interval.

| Prompt tokens | GoAI tokens/s | llama.cpp tokens/s | GoAI/llama.cpp per campaign |
|---:|---:|---:|---|
| 16 | 1,089.7 | 1,002.0 | 1.092, 1.083, 1.092, 1.090, 1.088 |
| 32 | 1,361.5 | 1,439.6 | 0.945, 0.946, 0.947, 0.946, 0.945 |

Each rate is the median of five campaign medians. Each campaign measured six
GoAI forwards bracketed by two runs of three llama-bench samples. Reproduce
with the selected llama-bench on PATH.

```sh
GOEXPERIMENT=simd GOAI_TINYLLAMA_GGUF=/path/to/model.gguf \
  go test -count=1 -v -run '^TestTinyLlamaVsLlamaCpp$/^pp(16|32)$' ./llamagpu
```

## Previous and direct Metal projection

Each campaign also ran separate binaries from `6c15c244` and the direct
projection build. The order alternated between campaigns. Each binary used
ascending token IDs beginning at 1 and warmed each prompt length before five
synchronized forwards from position zero. The table shows medians of the five
per-process medians. The two longer prompts serve as controls.

| Prompt tokens | Previous ms | Direct ms |
|---:|---:|---:|
| 8 | 30.919 | 9.392 |
| 9 | 30.953 | 14.157 |
| 15 | 31.361 | 14.620 |
| 16 | 31.477 | 14.692 |
| 17 | 31.550 | 20.097 |
| 23 | 32.046 | 20.540 |
| 24 | 31.326 | 20.731 |
| 25 | 31.307 | 24.279 |
| 31 | 31.669 | 24.600 |
| 32 | 30.258 | 23.442 |
| 33 | 36.543 | 36.505 |
| 64 | 36.514 | 36.515 |

Two English prompts and an ascending-ID prompt were also run at lengths
7, 8, 9, 13, 15, 16, 17, 23, 24, 25, 31 and 32. All 2,304,000 final prompt
and following decode logits matched bit for bit between binaries, as did
all 1,152 greedy continuation tokens. A separate GPU regression test covers
both quantizations, partial prompt tiles, an output width of 520, and guard
values after the last output row.

The [720 individual measurements](samples.csv) include latency in ns for the
GoAI A/B and throughput in tokens/s for the live comparison.
