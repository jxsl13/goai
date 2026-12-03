# Packed SwiGLU on Apple M2 Pro

Eight fresh-process pairs compared GoAI before and after packing the two
SwiGLU projections in the quantized Metal decoder. Both builds used Go
1.27.4, cgo and SIMD on a 32 GiB Apple M2 Pro running macOS 27.0.1.
Each used the same TinyLlama-1.1B Q4_K_M weights and f16 KV. The baseline
was the weight-cache fix from PR #1288. llama.cpp v1.1.0 (b12774) used its
Metal backend, the same GGUF, f16 KV and automatic Flash Attention selection. The first six
candidate campaigns used the development build. The last two used the
release source rebased on the merged #1288, which also locks the mixed-QKV
cache hit counter. The release includes the final shape and Go owner
lifetime checks. A repository preflight ran during the fifth pair.
The CSV retains that pair and identifies every campaign.

Each workload reports tokens/s as the median of eight process medians.
Within one process six synchronized GoAI forwards were bracketed by
two sets of three llama.cpp samples. Both engines populated any prefix
before timing. The engines used their own synthetic token IDs. Timing
excluded tokenization, sampling and host logit downloads. The two
GoAI builds alternated first position between pairs. Wins count pairs in
which the packed build exceeded its own bracketed llama.cpp median.

| Workload | Previous GoAI | Packed GoAI | llama.cpp | GoAI wins |
|---|---:|---:|---:|---:|
| pp16 | 1,098.3 | 1,142.4 | 999.7 | 8/8 |
| pp32 | 1,479.7 | 1,509.3 | 1,433.1 | 8/8 |
| pp64 | 1,807.0 | 1,835.3 | 1,806.8 | 8/8 |
| pp128 | 2,017.6 | 2,261.7 | 2,008.1 | 8/8 |
| pp256 | 2,260.7 | 2,321.8 | 2,137.4 | 8/8 |
| pp512 | 2,284.7 | 2,385.3 | 2,218.4 | 8/8 |
| pp1024 | 2,286.8 | 2,384.9 | 2,148.4 | 8/8 |
| pp2048 | 2,195.5 | 2,277.1 | 2,012.5 | 8/8 |
| pp32_ctx128 | 1,388.9 | 1,416.2 | 1,409.7 | 6/8 |
| pp32_ctx512 | 1,323.6 | 1,345.7 | 1,341.4 | 6/8 |
| pp32_ctx1536 | 1,168.3 | 1,189.2 | 1,176.5 | 8/8 |
| pp64_ctx512 | 1,572.4 | 1,597.7 | 1,669.1 | 0/8 |
| pp128_ctx1024 | 1,594.4 | 1,746.0 | 1,751.2 | 1/8 |
| pp256_ctx1536 | 1,588.0 | 1,633.2 | 1,755.3 | 0/8 |
| tg64 | 184.7 | 184.5 | 185.6 | 1/8 |
| tg64_ctx128 | 189.2 | 190.3 | 183.8 | 8/8 |
| tg64_ctx512 | 186.2 | 187.2 | 179.5 | 7/8 |
| tg64_ctx1024 | 181.0 | 182.6 | 177.8 | 8/8 |
| tg64_ctx1536 | 176.2 | 177.7 | 173.8 | 8/8 |

`pp64` processes a 64-token prompt. `pp64_ctx512` appends 64 tokens after a
512-token prefix. `tg64_ctx512` generates 64 tokens starting at depth 512.
[All timed observations](samples.csv).

Gate and up share a quantized weight upload. In a warm prefill, the MPS
products and the activation between them use half buffers. The kernel
computes SiLU and the product in float before the existing half rounding
point. The final addition converts the down projection to float and adds
it directly to the residual. Each command buffer owns its writable
intermediates. Cold expansions follow the ordinary recording path.

The test suite compares the residual against separate GPU projections
at 33, 64 and 127 rows for both Q4_K and Q6_K gate/up weights. A trained
replay used f32 and f16 KV, three token sequences and seven cache-append
shapes. All 2,688,000 compared logits and 1,344 greedy tokens matched the
[existing fingerprints](../m2-register-attention-20261203/trained-fingerprints.csv).

## Reproduction

Use the TinyLlama GGUF with SHA-256
`9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`.
Put the selected llama-bench on PATH and run from each checkout.

```sh
export CGO_ENABLED=1 GOEXPERIMENT=simd GOTOOLCHAIN=go1.27.4
export GOAI_TINYLLAMA_GGUF=/path/to/tinyllama-1.1b-q4km.gguf
go test -count=1 -v -run '^TestTinyLlamaVsLlamaCpp$' ./llamagpu
GOAI_ATTENTION_REPLAY_CSV=/tmp/replay.csv go test -count=1 -run '^TestTinyLlamaAttentionReplay$' ./llamagpu
```
