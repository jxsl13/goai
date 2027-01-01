# Inference on trained models: measured findings (§T472–§T477, §T504–§T513, §T869–§T878)

> **In plain terms:** "inference" is using a trained model to generate text.
> This page lists what GoAI's generation features (faster decoding tricks,
> compression, watermarking, long-context modes) actually achieve — measured
> on small models the test suite trains from scratch on every run, so every
> number here reproduces on your machine.


**Abbreviations in this document:** **KV cache** = the attention key/value cache — past-token state reused each step; **CE** = cross-entropy (the standard next-token loss); **LLM** = large language model; **teacher-forced** = scoring each position given the TRUE previous tokens, not the model’s own.

Companion to [`benchmarking.md`](benchmarking.md) (speed) and
[`alignment.md`](alignment.md) (training-time alignment): what the inference
features actually deliver on REAL trained models. Models are trained in-repo per
test run (§T434 pattern — char-grammar corpus, GPT on Metal in ~9s, Llama on the
CPU backend in ~3s), so every number re-derives with the full suite; all tests are
`-short`-skipped.

GPU inference applications import `github.com/jxsl13/goai/nlp/gpu`.
A blank import of `github.com/jxsl13/goai` registers the drivers enabled
for the build. `gpu.New`, `gpu.NewGPT` and `gpu.NewQuant` follow
the backend preference order. Use `gpu.NewMetal`, `gpu.NewVulkan` or
`gpu.NewCUDA` to select a device explicitly.

On CUDA, the constructor follows the Go model type. Qwen2/2.5, Qwen3, Phi-3
and dense Granite loaders return `*nlp.Llama`. Use `gpu.NewCUDA` for F32
or `gpu.NewLlamaQ8CUDA` for resident Q8_0. The direct Q4_K constructor
is `gpu.NewLlamaQ4KCUDA` for compatible projection sizes. Qwen3-MoE loads
as `*nlp.Mixtral` and uses `gpu.NewMixtralCUDA` or `gpu.NewMixtralQ8CUDA`.
Qwen2-MoE and GraniteMoE have their own model types and constructors.

| Claim | Result | Test |
|-------|--------|------|
| Distilled drafts beat independent drafts at speculative decoding | 73% → 88% acceptance, same arch/steps/init | `nlp/gpu/distill_spec_test.go` |
| Mirostat controls surprise to τ | One-sided: tracks τ BELOW the model's entropy (0.5→0.87 bits from 1.80); saturates at plain sampling above it | `nlp/gpu/mirostat_trained_test.go` |
| Soft watermark (γ=0.25, δ=2) is detectable | z=4.08 at 50 tokens, 9.07 at 300, on ~1.8-bit/token text; plain text never flagged | `nlp/gpu/watermark_trained_test.go` |
| Hashed green lists keep the false-positive rate | z on unmarked text has mean 0 and variance 1 for γ = 0.1, 0.25 and 0.5, on random and sequential ids | `nlp/watermark_hashed_test.go` |
| Bounded KV cache decodes at full quality | 68 rows vs 300+: +0.05 bits/token | `nlp/gpu/streaming_trained_test.go` |
| Streaming generates far past the training context | 4× context on a RoPE model: far-tail 0.95 bits vs 0.35 in-context — no cliff | `nlp/gpu/streamgen_trained_test.go` |
| Quantization costs quality | Q8_0 +0.001 bits / 99% agreement; Q4_0 −0.013 / 97% — near-lossless here | `nlp/gpu/quant_quality_test.go` |
| K-quants: the ladder shows in AGREEMENT | Q6_K 97%, Q4_K 97%, Q2_K 86% — Q2_K flips 14% of decisions even where its small-window CE looks harmless; agreement is the sensitive metric under aggressive quantization | `nlp/gpu/kquant_quality_test.go` |
| Contrastive decoding contrasts | β=0 ≡ expert exactly; β=0.5 raises the amateur's surprise (1.19→1.33 bits) while expert-surprise even drops (0.85→0.81) | `nlp/gpu/contrastive_trained_test.go` |
| Beam search beats greedy likelihood | beam-4 +0.31 nats over greedy (greedy ≠ sequence argmax); scores match independent scoring; diverse beam: 4/4 distinct groups at bounded cost | `nlp/gpu/beam_trained_test.go` |
| DoLa contrasts layers within its guarantee | α=1 ≡ greedy; α=0.1 raises early-exit surprise 1.0→3.1 bits, mature stays within the log₂(1/α) plausibility bound; α=0.5 tightens to below greedy | `nlp/gpu/dola_trained_test.go` |
| Tree-Medusa never decodes below chain-Medusa | trained heads, same base: tree (topK=2) 4.00 tok/round vs chain 3.92; the all-top-1 chain path is a member of every round's tree | `nlp/gpu/medusa_tree_trained_test.go` |
| Self-Extend extrapolates length with NO fine-tuning | trained only on 32-token windows, evaluated at 4×: plain CE 0.316→1.488 beyond training length; Self-Extend (w=8, G=8) holds 0.515 | `nlp/gpu/self_extend_trained_test.go` |
| Self-Extend stays nearly FLAT out to 8× | extension curve, far-half CE at 2×/4×/8× training length: plain 0.91→1.95→2.40 (marching toward uniform ≈2.9); Self-Extend (w=8, G per length) 0.57→0.68→0.70 | `nlp/gpu/self_extend_curve_test.go` |
| Self-Extend GENERATION stays coherent at 4× | far-half windowed surprise of generated text: Self-Extend 0.50 (≈ trained level) vs plain greedy 2.30 (degenerated) | `nlp/gpu/self_extend_trained_test.go` |
| LayerSkip self-speculation is lossless — one model drafts against itself | drafting from an early exit of the SAME model, verified by the full model: greedy output token-for-token equal to plain `Generate`, at every draft depth | `nlp/llama_self_speculative_test.go` |
| LayerSkip early exits need the paper's training curriculum | layer-dropout + early-exit loss (`D(l)=2^(l/(L-1))-1`, Eq. 5/6 rotation) trains a Llama's early exit from CE 1.985 to 0.076; untrained early exits draft poorly by design | `nlp/layerskip_train_test.go` |
| Sharing one KV cache between draft and verify pays | asymmetric per-layer draft/verify cache + saved exit residuals: median **1.83×** per-window latency vs the reference self-speculative driver, with logits, every K/V cell and the sampled tokens bit-exact | `nlp/llama_layerskip_decode_internal_test.go` |

**Serving-side latency seams** (speed numbers live in
[`benchmarking.md`](benchmarking.md)): `Llama.PrefillAppend` reuses an
already-computed prompt KV prefix and batches only the new suffix (median
**7.13×** prefill latency on a 96-shared/8-new split), `NewLlamaPrefixCache`
does that matching automatically for one slot, and `NewLlamaPrefixPool` is
the bounded multi-request version — token-exact longest-prefix matching via a
compressed radix index, LRU eviction, and a cache *salt* that isolates
tenants (requests only ever reuse a prefix carrying their own salt, the
vLLM/SGLang isolation policy). All three are bit-exact against a full
prefill: they change *when* work happens, never *what* is computed.

## Sharpened understandings

- **Masks and merged scores are different primitives.** Tree attention (Medusa's
  candidate tree) needs only an additive mask per pair (`mha_masked`, §T507);
  Self-Extend needs per-pair CHOICE between two score sources inside ONE softmax
  (`mha_select`, §T512) — an additive mask cannot express it. Getting this wrong
  cost one corrected over-claim (§T508).
- **Branching helps only where top-1 fails.** At toy scale Medusa acceptance sits
  near ceiling (143/147), so the tree's extra candidates rarely fire — the
  tree/chain gap is a headroom effect, not a constant factor (§T510).
- **Mirostat is a surprise CEILING, not a thermostat.** It only truncates
  high-surprise tokens; with τ above the model's entropy the filter vanishes and
  sampling is plain. Raising surprise needs temperature (which reshapes the
  distribution: 1.8 → 3.42 bits where the model's natural rate is 1.80).
- **The attention-sink phenomenon needs deep models.** At 2–3 layers the
  sink-free ablations matched sinks in BOTH the bounded-cache and the
  beyond-context experiments. The mechanism (pre-RoPE cache, cache-relative
  re-rotation) is implemented per the paper and the bounded-cache/long-generation
  results stand on their own; the specific sink dependence did not manifest at
  toy scale.
- **Watermarking's low-entropy caveat has a threshold.** ~1.8 bits/token was
  comfortably enough entropy for δ=2 detection from 50 tokens.

## Measurement discipline (the gotchas these experiments caught)

- **Interleave A/B timing runs** (A,B,A,B medians) — sequential blocks hand the
  first scheme any cold-start/thermal outlier (a spurious 4.57× once, §T452).
- **Compare agreement TEACHER-FORCED** — free-running comparisons diverge at the
  first mismatch and then score different contexts (a 63% "agreement" artifact
  that was really 99%, §T477).
- **Assert what the theory guarantees, log the rest.** The Mirostat τ=4 and
  reward-hacking cases both "failed" naive assertions exactly where theory says
  they must — the failures were the findings (§T473, §T469).

## Further reading

- Pope et al. 2022, *Efficiently Scaling Transformer Inference* — the systems view (batching, memory, latency ceilings) behind these measurements.
- Leviathan, Kalman & Matias 2023, *Fast Inference from Transformers via Speculative Decoding* — the lossless acceptance math all speculative paths here implement.
- Elhoushi et al. 2024, *LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding* (arXiv:2404.16710) — the training curriculum, self-drafting and shared-cache design behind the LayerSkip rows (§R262–§R265).
- Zheng et al. 2024, *SGLang: Efficient Execution of Structured Language Model Programs* — RadixAttention, the industry mirror of the prefix-reuse seam (§R266–§R268).
- Kwon et al. 2023, *Efficient Memory Management for LLM Serving with PagedAttention* — the [paged KV design for batched Metal serving](decisions/ADR-0020-pagedattention-out-of-scope.md).
- Jurafsky & Martin, *Speech and Language Processing* (3rd ed. draft) — the textbook grounding for decoding and language modeling generally.
