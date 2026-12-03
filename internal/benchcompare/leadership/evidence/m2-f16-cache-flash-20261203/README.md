# Opt-in cached attention on Apple M2 Pro

A quantized decoder built with `llamagpu.NewQuantF16KV` can enable tiled
cached attention by calling `decoder.SetFastCachedAttention(true)`.
The Metal kernel converts binary16 K/V to float in registers and computes
matrix products and online softmax in float. It can split a long prefix
across threadgroups. This changes the order of the softmax reduction.
The default mode preserves the established reduction order.

The fast path handles causal appends on Apple M2 with 64 features per head,
at least 128 prefix tokens, and query and key counts divisible by 32.
Other inputs follow ordinary attention. The benchmark used a 32 GiB M2 Pro
with macOS 27.0.1, Go 1.27.4, SIMD and cgo, TinyLlama-1.1B Q4_K_M
(SHA-256 `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`)
and llama.cpp v1.1.0 b12774 with automatic Flash Attention selection.

Eight fresh-process pairs alternated which GoAI mode ran first. Each process
timed six synchronized GoAI forwards for each workload. Three llama-bench
samples before and three after each GoAI measurement used the same GGUF,
GPU, prefix length and f16 KV. The engines used their own synthetic token
IDs. Timings exclude prefix construction, sampling and downloading logits.
The table reports the median of the eight process medians in tokens/s.
Wins compare fast mode with llama.cpp in the same process campaign.
`pp64` and `tg64_ctx512` exercise an empty prompt context and single-token
decode, respectively, and serve as controls.

| Workload | Default GoAI | Fast GoAI | llama.cpp | GoAI wins |
|---|---:|---:|---:|---:|
| pp32_ctx128 | 1,416.6 | 1,452.6 | 1,408.6 | 8/8 |
| pp32_ctx512 | 1,345.9 | 1,354.8 | 1,342.4 | 8/8 |
| pp32_ctx1536 | 1,183.8 | 1,296.8 | 1,176.7 | 8/8 |
| pp64_ctx512 | 1,593.6 | 1,705.6 | 1,681.6 | 8/8 |
| pp128_ctx1024 | 1,747.1 | 1,984.2 | 1,752.1 | 8/8 |
| pp256_ctx1536 | 1,633.1 | 1,963.0 | 1,753.7 | 8/8 |
| pp64 | 1,823.3 | 1,823.3 | 1,805.3 | 7/8 |
| tg64_ctx512 | 187.1 | 187.1 | 179.5 | 8/8 |

[All 1,536 timed observations](samples.csv).

## Numerical comparison

Three token sequences, seven append shapes and two KV precisions produced
42 replay cases. The sequences included two tokenized English prompts
and an increasing sequence of IDs. Each case compared the logits at the
end of the append, the logits after a fixed following token and a 32-token
greedy continuation. All 84 logit vectors had the same top token. All
1,344 tested greedy tokens matched, including all 576 on the 18 cases
that used the new kernel. Other inputs matched every logit bit for bit.

Across all 2,688,000 compared logits, the largest absolute difference
was 0.022479. The largest relative L2 distance over a full vector was
0.259%. The largest KL divergence from the default next-token
distribution to fast mode was 1.32799e-05 nats. The altered logits can
produce different text on other prompts or with stochastic sampling.
[Per-vector hashes, logit differences and distribution checks](quality.csv).

## Reproduction

Put the selected llama-bench on PATH. Use a fresh process for each mode.

```sh
export CGO_ENABLED=1 GOEXPERIMENT=simd GOTOOLCHAIN=go1.27.4
export GOAI_TINYLLAMA_GGUF=/path/to/tinyllama-1.1b-q4km.gguf
for mode in 0 1; do
  export GOAI_BENCH_FAST_CACHED_ATTENTION=$mode
  go test -count=1 -v -run '^TestTinyLlamaVsLlamaCpp$/^(pp[0-9]+_ctx[0-9]+|pp64|tg64_ctx512)$' ./llamagpu
  GOAI_ATTENTION_REPLAY_CSV=/tmp/replay-$mode.csv GOAI_ATTENTION_REPLAY_LOGITS=/tmp/replay-$mode.f32 \
    go test -count=1 -run '^TestTinyLlamaAttentionReplay$' ./llamagpu
done
```

The optional raw file contains two consecutive little-endian float32 logit
vectors per CSV row in post-append and following-decode order. For each
pair of vectors `x` (default) and `y` (fast), relative L2 is
`norm(y-x)/norm(x)`. KL uses float64 log-softmax and natural logarithms.
