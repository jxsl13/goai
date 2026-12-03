# M2 cached-prompt attention

Five paired campaigns compared the M2 score kernel with GoAI at `33b38dc8`
and with llama.cpp v1.1.0 b12774 (`171527522`). Each build ran in a fresh
process and measured both engines. The order of the GoAI builds alternated
between campaigns. The machine was a 32 GiB M2 Pro running macOS 27.0.1.
Both engines used the same TinyLlama-1.1B Q4_K_M weights, Metal and f16 KV.
GoAI used Go 1.27.4 with SIMD and cgo. The GGUF SHA-256 was
`9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`.

Each engine populated the prefix before timing. Each throughput is the median
of five campaign medians. Each campaign measured six synchronized GoAI
forwards, bracketed by two runs of three llama-bench samples. The engines
used their own synthetic token IDs. Tokenization, sampling and host copies
of logits were outside the interval.

| Cached tokens | Appended tokens | Previous GoAI tok/s | New GoAI tok/s | llama.cpp tok/s | GoAI speedup |
|---:|---:|---:|---:|---:|---:|
| 128 | 32 | 1,146.2 | 1,296.7 | 1,409.2 | 1.13× |
| 512 | 32 | 831.6 | 1,206.3 | 1,341.7 | 1.45× |
| 1,536 | 32 | 494.4 | 965.6 | 1,176.0 | 1.95× |
| 512 | 64 | 932.7 | 1,477.1 | 1,680.8 | 1.58× |
| 1,024 | 128 | 655.4 | 1,406.0 | 1,749.0 | 2.15× |
| 1,536 | 256 | 486.4 | 1,297.7 | 1,755.4 | 2.67× |

GoAI improved over the previous build in all 30 shape/campaign pairs.
llama.cpp led each cached append. Three empty-context controls (16, 64 and
256 tokens) changed by at most 0.5% between the build medians. The decode
control at depth 512 measured 185.7 and 185.6 tokens/s for the two GoAI
builds. Its live llama.cpp median was 179.5 tokens/s, with GoAI ahead in
four of five candidate campaigns. The [1,200 measurements](samples.csv)
include the controls and both sets of llama-bench samples.

```sh
GOEXPERIMENT=simd GOAI_TINYLLAMA_GGUF=/path/to/model.gguf \
  go test -count=1 -v -run '^TestTinyLlamaVsLlamaCpp$/^(pp[0-9]+_ctx[0-9]+|pp16|pp64|pp256|tg64_ctx512)$' ./llamagpu
```

## Precision and storage

The score kernel computes f32 QK products on the matrix units. The value
kernel walks keys in the decode kernel's order, using the same online softmax
and fused multiply-add order for the weighted sums. The two kernels reuse up
to 16 MiB of f32 scores per command buffer by tiling the query rows. The route
applies to unwindowed causal attention with 64 features per head, at least
32 queries, and at least 128 tokens already cached.

A trained-model check covered seven append shapes, three fixed prompt
patterns, and both f32 and f16 KV. All final prompt logits and all 1,344
greedy continuation tokens matched the previous build exactly. In one f32 KV
case (32 tokens after a 128-token prefix), the following decode logits had
normalized RMSE 0.00000106 and maximum absolute error 0.0000155. Every
logit matched in the other 41 cases. The gate was 0.002 normalized RMSE.
The GPU regression also covers the route boundaries, a partial tile, and
score-buffer reuse within both serial and concurrent command encoders.
