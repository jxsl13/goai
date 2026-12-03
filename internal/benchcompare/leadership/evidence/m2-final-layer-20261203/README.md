# Last-token prefill on M2 Pro

When a caller requests only the final token's logits, the last dense block
can discard earlier residuals after populating its K/V cache and computing
attention. The M2 decoder keeps eight rows so the four remaining K-quant
projections use the same half-precision arithmetic as the original batch.

Five fresh-process campaigns compared GoAI and llama.cpp v1.1.0 b12774
(`171527522`) on a 32 GiB M2 Pro running macOS 27.0.1. Both used the same
TinyLlama-1.1B Q4_K_M weights (SHA-256
`9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`),
Metal and f16 KV. GoAI used Go 1.27.4 with SIMD and cgo. Prefill started
from an empty cache and ended at GPU completion with final logits computed.
The engines used their own synthetic token IDs. Tokenization, sampling and
downloading logits were outside the interval.

| Prompt tokens | GoAI tokens/s | llama.cpp tokens/s | GoAI/llama.cpp per campaign |
|---:|---:|---:|---|
| 16 | 1,096.7 | 997.2 | 1.099, 1.102, 1.100, 1.098, 1.101 |
| 32 | 1,391.7 | 1,430.9 | 0.971, 0.973, 0.973, 0.973, 0.974 |
| 64 | 1,793.9 | 1,805.2 | 0.995, 0.993, 0.993, 0.993, 0.997 |
| 128 | 1,993.6 | 1,997.8 | 0.998, 0.995, 0.997, 0.997, 1.000 |
| 256 | 2,205.1 | 2,136.0 | 1.034, 1.032, 1.031, 1.034, 1.032 |
| 512 | 2,240.5 | 2,217.9 | 1.010, 1.010, 1.010, 1.012, 1.009 |
| 1,024 | 2,208.7 | 2,148.0 | 1.027, 1.028, 1.029, 1.029, 1.028 |
| 2,048 | 2,068.5 | 2,013.1 | 1.028, 1.026, 1.027, 1.027, 1.028 |

Rates are medians of five campaign medians. Each campaign took three
llama-bench samples before six synchronized GoAI forwards and three after.
Put the selected llama-bench on PATH to reproduce.

```sh
GOEXPERIMENT=simd GOAI_TINYLLAMA_GGUF=/path/to/model.gguf \
  go test -count=1 -v -run '^TestTinyLlamaVsLlamaCpp$/^pp' ./llamagpu
```

## Within-GoAI comparison

Each campaign also alternated two GoAI binaries in fresh processes, reversing
their order every other campaign. Each prompt length was warmed and measured
five times. The control was `de72c7d1`. The table shows medians of the five
per-process medians. The [930 samples](samples.csv) cover both comparisons.

| Prompt tokens | Previous ms | Final tile ms |
|---:|---:|---:|
| 8 | 9.519 | 9.540 |
| 16 | 14.728 | 14.586 |
| 32 | 23.456 | 23.116 |
| 64 | 36.645 | 35.657 |
| 128 | 66.284 | 64.652 |
| 256 | 119.819 | 115.544 |
| 512 | 236.748 | 228.400 |
| 1,024 | 480.321 | 463.536 |
| 1,536 | 742.666 | 717.573 |

## Output comparison

The two builds matched bit for bit on 9,408,000 prompt and following decode
logits across 150 cases. Each case used f16 or f32 KV, 0 or 7 prefix tokens
and a prompt of 15, 16, 17, 31, 32, 33, 64, 128, 256, 512, 1,024, 1,536 or
2,048 tokens. Prefix plus prompt fit the model's 2,048-token context window.
The nonempty prefix used token IDs 1 through 7.

The sky prompt cycled through the model tokenizer's encoding of
`Explain the color of clouds on a clear day. How does light scatter in the sky?`.
The arithmetic prompt cycled through `A loop has four rows, three columns, and two layers. Calculate their product.`.
The ascending prompt used token `1 + i % 2000` at zero-based index `i`.
Each [SHA-256 digest](parity.csv) covers the 32,000 final prompt logits,
followed by the 32,000 logits for token 17 if the context had room.
All values were finite little-endian float32.
