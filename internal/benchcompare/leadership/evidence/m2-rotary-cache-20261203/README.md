# Rotary prefill and half-cache writes on M2 Pro

A 64-token TinyLlama prompt reached 1,806.5 tokens/s, up from
1,800.1 in the preceding GoAI build. GoAI improved in 8 of eight
paired campaigns. llama.cpp reached 1,806.8 tokens/s. GoAI led llama.cpp
in 4 of eight rounds at this prompt length.

The grouped-QKV prefill kernel rotates Q and K and splits the projection into
contiguous float32 Q, K and V. For half caches and a head dimension of 64, two
heads reuse each rotary factor and the kernel also writes the rounded K/V
values at the requested cache offset. Initial prefill consumes the float32 K/V
outputs, and subsequent decoding can read the retained half cache.

## End-to-end throughput

Eight fresh-process pairs alternated GoAI at `790495c6` with the fused build.
Each process bracketed six synchronized GoAI forwards with two live runs of
three llama.cpp measurements. The table gives the median of eight campaign
medians in tokens/s. Both engines used TinyLlama-1.1B Q4_K_M with f16 KV on
an Apple M2 Pro with 32 GiB of unified memory and macOS 27.0.1. The Go builds
used Go 1.27.4, SIMD and cgo. llama.cpp v1.1.0 b12774 used commit `171527522`.
The GGUF SHA-256 was
`9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`.

Each engine used its own synthetic input IDs. Prefix setup, tokenization,
sampling and host logit downloads were outside the timed interval. The
llama.cpp column uses the measurements bracketing the updated GoAI binary.
The CSV also includes the measurements around the previous binary.

| Workload | Previous GoAI | Updated GoAI | llama.cpp | GoAI wins vs previous | GoAI wins vs llama.cpp |
|---|---:|---:|---:|---:|---:|
| Prompt 16 | 1,093.2 | 1,097.0 | 998.8 | 7/8 | 8/8 |
| Prompt 32 | 1,469.2 | 1,476.1 | 1,431.0 | 7/8 | 8/8 |
| Prompt 64 | 1,800.1 | 1,806.5 | 1,806.8 | 8/8 | 4/8 |
| Prompt 128 | 2,013.8 | 2,017.9 | 1,997.6 | 6/8 | 8/8 |
| Prompt 256 | 2,249.0 | 2,249.3 | 2,136.4 | 4/8 | 8/8 |
| Prompt 512 | 2,286.9 | 2,285.5 | 2,218.5 | 2/8 | 8/8 |
| Prompt 1024 | 2,289.2 | 2,288.5 | 2,148.6 | 2/8 | 8/8 |
| Prompt 2048 | 2,195.2 | 2,195.9 | 2,012.9 | 7/8 | 8/8 |
| Append 32 after 128 cached tokens | 1,383.4 | 1,383.3 | 1,408.4 | 3/8 | 0/8 |
| Append 32 after 512 cached tokens | 1,317.9 | 1,318.3 | 1,341.8 | 4/8 | 0/8 |
| Append 32 after 1536 cached tokens | 1,164.1 | 1,166.3 | 1,176.9 | 6/8 | 0/8 |
| Append 64 after 512 cached tokens | 1,569.7 | 1,571.6 | 1,663.4 | 6/8 | 0/8 |
| Append 128 after 1024 cached tokens | 1,591.4 | 1,591.7 | 1,751.7 | 3/8 | 0/8 |
| Append 256 after 1536 cached tokens | 1,586.9 | 1,587.6 | 1,753.0 | 5/8 | 0/8 |
| Decode 64 after 512 cached tokens | 185.6 | 185.5 | 179.5 | 4/8 | 8/8 |

The clearest within-Go improvement was at 64 prompt tokens. Results for several
larger prompts and cached appends varied around the preceding build. llama.cpp
led every cached append. The decode control uses a separate single-token path.
[All 2,880 retained samples](tinyllama.csv).

A profiling process overlapped the last baseline run of the initial eighth
campaign. Both arms of that campaign were repeated after profiling stopped.
The excluded pair is retained separately. [Excluded observations](excluded-overlap.csv).

## GPU stages and numerical checks

Three separate process pairs took five timestamp profiles at each shape.
The table sums the rotary-split and paired cache-conversion encoder durations
per forward, then takes the median across 15 profiles. The profiler also
records MPS operations omitted from encoder timestamps.

| Queries | Cached tokens | Previous stage ms | Updated stage ms | Previous encoders | Updated encoders |
|---:|---:|---:|---:|---:|---:|
| 32 | 0 | 0.292 | 0.175 | 44 | 22 |
| 64 | 0 | 0.328 | 0.130 | 44 | 22 |
| 32 | 128 | 0.189 | 0.140 | 32 | 22 |
| 32 | 1536 | 0.188 | 0.141 | 32 | 22 |

On the 64-token prompt the 22 layers used 22 encoders for this
work, down from 44. Smaller grouped projections and longer MPS
projections can therefore share the same cache-write operation.
[All encoder profiles](encoder-times.csv).

Both model revisions matched every fingerprint in the trained replay across
three prompt patterns, seven append shapes and both KV formats. That includes
2,688,000 prompt and following decode logits and 1,344 greedy tokens. Direct
Metal tests compare the float32 outputs and raw binary16 cache bits against
rotation followed by conversion. They cover a padded input stride, a nonzero
cache offset, round-to-even ties, destination guards, a concurrent recorder and
the smaller-head fallback.
[Trained replay fingerprints](../m2-register-attention-20261203/trained-fingerprints.csv).

## Reproduction

Use the selected `llama-bench` on PATH. The prior checkout also needs the
profiling fixture to produce comparable encoder data.

```sh
export CGO_ENABLED=1 GOEXPERIMENT=simd GOTOOLCHAIN=go1.27.4
export GOAI_TINYLLAMA_GGUF=/path/to/tinyllama-1.1b-q4km.gguf
git worktree add --detach /tmp/goai-rope-before 790495c6
cp llamagpu/prefill_profile_test.go /tmp/goai-rope-before/llamagpu/
go test -count=1 -v -run '^TestTinyLlamaVsLlamaCpp$/^(pp[0-9]+(_ctx[0-9]+)?|tg64_ctx512)$' ./llamagpu
GOAI_PREFILL_PROFILE_CSV=/tmp/profile.csv go test -count=1 -run '^TestTinyLlamaPrefillEncoderProfile$' ./llamagpu
GOAI_ATTENTION_REPLAY_CSV=/tmp/current.csv go test -count=1 -run '^TestTinyLlamaAttentionReplay$' ./llamagpu
(cd /tmp/goai-rope-before && GOAI_ATTENTION_REPLAY_CSV=/tmp/before.csv go test -count=1 -run '^TestTinyLlamaAttentionReplay$' ./llamagpu)
cmp /tmp/before.csv /tmp/current.csv
```
