# GGUF loading in GoAI

GoAI loads [llama.cpp](https://github.com/ggml-org/llama.cpp) GGUF checkpoints
into runnable, trainable GoAI models. Twenty architectures load in
full precision; twenty families additionally decode
**directly from the quantized ggml blocks**, never materializing full-precision
weights.

This document is the reference for *which* architectures load, *how* each one's
on-disk layout maps to GoAI's, and — most importantly — the methodology that
keeps those mappings honest. Every convention below was verified against
llama.cpp master source (the `conversion/*.py` converters, `src/models/*.cpp`
runtime, `src/llama-arch.cpp` tables, and `gguf-py/gguf/constants.py`), not
inferred from a round-trip.

## Using it

```go
f, err := gguf.ReadFile("model.gguf") // float tensors dequantized to f32
model, err := nlp.LlamaFromGGUF(f.Metadata, f.Tensors)
tok, err := nlp.BPEFromGGUF(f.Metadata) // the embedded tokenizer
// model.Generate(...), or fine-tune it — a loaded model is a normal GoAI model.
```

For quantized decode the tensors stay in their ggml block form:

```go
raw, err := gguf.OpenRawModel("model-00001-of-00003.gguf")
if err != nil {
	return err
}
defer raw.Close() // keep open while the quantized model uses raw.Tensors
qmodel, err := nlp.QuantLlamaFromGGUF(raw.Metadata, raw.Tensors)
```

`OpenRawModel` accepts a single file or the first shard of a numbered model.
It reads the model metadata from the first shard and combines tensor views
from all shards. On supported Unix systems it maps the files read-only.
Closing the handle releases every mapping and invalidates the tensor views.
Use `OpenRaw` to inspect one individual file or `ReadRaw(r)` for a stream.

For large embedding tables, `QuantTensor.GatherRowsF32` decodes selected
rows into a caller-owned buffer. Qwen4's `per_layer_token_embd.weight` has
128 features per row. A lookup of 16 model-resolved row IDs decodes 1,152
encoded bytes in IQ4_NL and writes 2,048 float32 values.
`nlp.Qwen4NGramEmbeddingFromGGUF` constructs this per-layer embedding
lookup from the metadata and tensor map. Its `Lookup` method takes the
current token and preceding token IDs in sequence order. `LookupTokens`
reads the rows of consecutive tokens at once: it decodes each distinct row
one time and can read from the file instead of the mapping.
`nlp.QuantQwen4FromGGUF` loads the complete text model for the CPU.

`nlp.QuantDeepSeekV4FromGGUF` loads DeepSeek-V4 (`deepseek4`) for the CPU.
Its first layers select experts by token ID from an I32 table. The reader
returns I32 tensors as F32 and fails on a value that F32 cannot hold. See
the [DeepSeek-V4 notes](perf-notes-deepseek4.md).

For Qwen4 text, `nlp.BPEFromGGUF` selects the Unicode pre-tokenizer and
whole-piece vocabulary lookup from `tokenizer.ggml.pre`. Use `Encode` for
ordinary input and `EncodeSpecial` for a rendered chat template.
`BPEFromJSON` also accepts Qwen's `tokenizer-compat/tokenizer.json`, and
`ToJSON` preserves its split rule and registered markers.

## Float loaders (20 architectures)

Each loader has a matching `*ToGGUF` inverse (used for round-trip tests and for
writing GoAI models out in llama.cpp's convention). "Permute" refers to the
rotary row layout: llama.cpp rotates *consecutive* value pairs (`ROPE_TYPE_NORM`)
for some archs and *split-half* pairs (`ROPE_TYPE_NEOX`) for others; GoAI's
`OpRoPE` is split-half, so NORM-rope archs are un-permuted at load.

| Arch string | GoAI loader | Load-critical conventions |
|---|---|---|
| `llama` | `LlamaFromGGUF` | q/k **and their biases** permuted on disk (NORM rope) → un-permuted at load (§B67/§B68) |
| `qwen2` | `Qwen2FromGGUF` | llama block structure + q/k/v biases; NEOX, no permute |
| `qwen3` | `Qwen3FromGGUF` | + per-head QK-norm; NEOX, no permute |
| `gemma` | `GemmaFromGGUF` | (1+γ) norms pre-folded on disk; √dim embed scale at runtime; tied head |
| `gemma2` | `Gemma2FromGGUF` | +1 pre-folded sandwich norms; soft-caps default 50/30 when absent; sliding window via Ctx clamp; 27B query-scale from block_count |
| `phi3` | `Phi3FromGGUF` | packed `attn_qkv` [q;k;v] and `ffn_up` [gate;up], unpacked by row-slice; NEOX |
| `llama` (+`expert_count`) | `MixtralFromGGUF` | rides the llama arch; q/k permuted → un-permuted; fused 3-D expert banks |
| `starcoder2` | `StarCoder2FromGGUF` | LayerNorm γ+β pairs; biased projections; NEOX; tied-head fallback; fused-qkv accepted |
| `gptneox` | `GPTNeoXFromGGUF` | converter **de-interleaves** packed qkv → `[all-q; all-k; all-v]`, sliced in thirds; partial rotary; parallel-residual required |
| `mpt` | `MPTFromGGUF` | pure rename (qkv keeps HF chunk order — the anti-`gptneox`); ALiBi via `max_alibi_bias`; no rope |
| `falcon` | `FalconFromGGUF` | "jploski" fused-qkv transform is the identity for MQA `n_head_kv=1`; 40B dual-norm rejected; NEOX |
| `stablelm` | `StableLMFromGGUF` | NEOX partial rotary (`rope.dimension_count` = rotated *channel* count); sequential form gated by `ffn_norm` presence |
| `olmo2` | `OLMo2FromGGUF` | pure rename (first-gen `olmo` IS permuted, `olmo2` is NOT); post-norms `post_attention_norm`/`post_ffw_norm`; full-width QK-norm |
| `deepseek2` | `DeepSeekV2FromGGUF` | MLA: `kv_b` split on disk (`attn_k_b` pre-transposed for absorption); `head_count_kv`=1 while split tensors carry all heads; `key/value_length` are MQA cache widths, true head dims under `*_mla`; NORM rope de-interleaved |
| `command-r` | `CohereFromGGUF` | interleaved q/k rows + NORM rope → `permuteInterleaveToSplit`; `logit_scale`; tied head |
| `nemotron` | `NemotronFromGGUF` | (1+γ) LayerNorm1P pre-folded on disk; NEOX partial rotary; untied head |
| `granite` | `GraniteFromGGUF` | inherits the llama converter's q/k permute → un-permuted; four scalar multiplier keys; `logit_scale` required |
| `mamba` | `MambaFromGGUF` | SSM: `A_log`→−exp(A_log); conv1d squeezed `[d_inner,1,k]→[d_inner,k]`; `ssm_a`/`ssm_d` carry no `.weight` suffix; packed `ssm_in`/`ssm_x` |
| `mamba2` | `Mamba2FromGGUF` | in_proj stays PACKED (the runtime view-splits the product); `ssm.time_step_rank` = n_head; per-head `ssm_a` −exp'd + unsqueezed; `ssm_norm` stored per-group (GoAI keeps transformers full-width semantics — identical at n_groups=1, documented); dt is bias-only |
| `jamba` | `JambaFromGGUF` | hybrid: mixer interleave in the per-layer `head_count_kv` vector (0=Mamba); NoPE attention; dedicated `ssm_{dt,b,c}_norm`; fused-expert MoE |

## Quantized decode (20 families — the full float matrix)

For [NVIDIA language models](nvidia-models.md), dispatch the original
`nemotron` transformer, dense `nemotron_h` and routed `nemotron_h_moe` with `nlp.QuantModelFromGGUF`
or `gpu.NewMetalFromGGUF`. For the transformer, both paths gather
packed embedding rows on demand. See the [Mini 4B measurements](nvidia-models.md#mini-4b-transformer-prefill).

`QuantLlamaFromGGUF` (llama), `QuantQwen2FromGGUF`, `QuantQwen3FromGGUF`,
`QuantPhi3FromGGUF`, `QuantGemmaFromGGUF`, `QuantMixtralFromGGUF`, `QuantGraniteFromGGUF` (the
scalar-multiplier Granite type — its four scalars survive the metadata and are
applied on the quantized forward) `QuantStarCoder2FromGGUF`, `QuantGPTNeoXFromGGUF`, `QuantFalconFromGGUF`,
`QuantMPTFromGGUF`, `QuantNemotronFromGGUF`, `QuantStableLMFromGGUF` and
`QuantOLMo2FromGGUF` (the LayerNorm/dedicated-type quant twins: biased
projections as Q-block matmuls plus f32 bias adds, parallel residuals, ALiBi,
pre-folded LayerNorm1P, partial rotary, OLMo 2 post-norm with full-width
QK-norms, every fused qkv unpacked losslessly on the quantized bytes),
`QuantCohereFromGGUF` (the first NORM-rope quant loader outside the llama
lineage — the interleave-to-split row permute applied losslessly on the
Q-blocks) `QuantMambaFromGGUF`, `QuantMamba2FromGGUF` and `QuantJambaFromGGUF` (the
recurrent and hybrid quant twins: the big SSM projections quantize — mamba2
wraps its packed in_proj whole — while conv/scan/state stay f32; Jamba
combines quantized NoPE attention, SSM mixers and MoE experts across its
four layer flavors with the hybrid KV+SSM decode bit-exact),
`QuantGemma2FromGGUF` (sandwich norms, the tanh soft-caps replicated via the
same OpSoftCap primitive on the f32 stream — a dropped cap fails the gates by
construction) and
`QuantDeepSeekV2FromGGUF` (the MLA capstone: the split `attn_k_b` Q-blocks ARE
the absorbed operator, so the latent decode runs fully quantized with the MLA
cache-memory win and a bit-exact anchor; the pe-row de-interleave is a lossless
row permutation on the quantized bytes) decode
straight from ggml Q-blocks (Q8_0, Q4_0, affine Q4_1, and the K-quants) with no dequantize
step: each projection is a `nn.QuantLinear` over the raw block bytes, and only
the small precision-sensitive pieces (norm gains, the embedding lookup table,
MoE routers) are dequantized to f32.

The enabling insight is that **ggml block quantization is row-granular** — every
block covers consecutive elements of a single row, and a row width that is not a
block multiple is rejected everywhere in the pipeline, so blocks never span
rows. Therefore any *row operation* on a quantized tensor is an exact byte-range
manipulation, provably identical to quantizing the transformed float weights:

- **row-slice** (`quantSliceRows`) unpacks Phi-3's packed `attn_qkv`/`ffn_up`;
- **row-permute** (`quantPermuteRows`) undoes the llama-arch q/k interleave for
  quantized Llama and Mixtral;
- **expert-slice** un-fuses Mixtral's 3-D expert banks.

None of these ever dequantize-and-requantize (which would compound quantization
error); each is proven byte-equal to the direct quantization in the test suite.

## Exporting to llama.cpp (verified interop)

The `*ToGGUF` writers don't just serve GoAI round-trips: a GoAI-written GGUF
**loads and generates in real llama.cpp**, and for a float file llama.cpp's
greedy completion is **byte-identical to GoAI's own `Generate`** on the same
file. Verified against llama.cpp commit `86a9c79` (2026-07-17, CPU build) with
`scripts/interop_llamacpp.sh`:

- **Level A** — `llama-cli` loads a `LlamaToGGUF` + `gguf.Write` F32 file and
  generates from it.
- **Level B** — a `gguf.WriteQuantized` Q8_0 file (2-D tensors quantized, 1-D
  norm gains F32) also loads and generates.
- **Level C** — on the F32 file, llama.cpp's greedy completion (`llama-simple`,
  no BOS, no chat template) matches GoAI's `Generate` **token-for-token over 9
  tokens**, and `llama-tokenize` agrees with `BPEFromGGUF` on the prompt ids.

Q8_0 greedy parity is *not* claimed: llama.cpp computes directly in quantized
arithmetic (Q8_0 dot products over int8 blocks) while GoAI's float loader
dequantizes to f64, so near-tie argmaxes can diverge (observed at generated
token 6 on the tiny fixture). That is an arithmetic-path difference on
identical bytes, not a format defect — GoAI's `QuantLlamaFromGGUF` exists
precisely to run the quantized arithmetic natively.

### What the file must contain

`LlamaToGGUF` (and the other `*ToGGUF` writers) emit every **model-side** key
llama.cpp requires — verified against its loader source, where a missing
required key is a `throw`:

| Key | llama.cpp source (commit `86a9c79`) | GoAI writer |
|---|---|---|
| `general.architecture` | `llama_model_loader` / `load_hparams` — required | ✓ written |
| `llama.context_length` | `llama_model_base::load_hparams` (`src/llama-model.cpp`) — required | ✓ |
| `llama.embedding_length` | same — required | ✓ |
| `llama.block_count` | same — required | ✓ |
| `llama.attention.layer_norm_rms_epsilon` | `llama_model_llama::load_arch_hparams` (`src/models/llama.cpp`) — required | ✓ |
| `llama.feed_forward_length`, `llama.attention.head_count` | optional in `load_hparams` but default 0 breaks tensor creation | ✓ |
| `llama.attention.head_count_kv` | optional, defaults to `head_count` — GQA-critical | ✓ |
| `llama.rope.freq_base` | optional, defaults 10000 — semantics-critical | ✓ |

What `LlamaToGGUF` deliberately does **not** write is the tokenizer block —
that is the *caller's* data (a model struct carries no vocab). llama.cpp
refuses to load **any** model file without it (`src/llama-vocab.cpp`
`llama_vocab::impl::load`), so an exporter must add:

| Key | Requirement |
|---|---|
| `tokenizer.ggml.model` | **required** (`get_key` throws); `"gpt2"` selects byte-level BPE |
| `tokenizer.ggml.tokens` | **required** ("cannot find tokenizer vocab"); `len(tokens)` becomes `n_vocab` and **must equal the model's `Vocab`** — token_embd is created as `{n_embd, n_vocab}` |
| `tokenizer.ggml.merges` | **required for BPE** ("cannot find tokenizer merges") |
| `tokenizer.ggml.pre` | optional — absent warns and falls back to `"default"`; write `"gpt-2"` for a GPT-2-regex vocab |
| `tokenizer.ggml.bos_token_id` / `eos_token_id` | optional (BPE defaults both to 11) — set them explicitly |
| `tokenizer.ggml.add_bos_token` | optional — set `false` to keep llama.cpp's prompt identical to a plain `BPEFromGGUF` `Encode` |

A byte-level BPE vocab should contain all 256 GPT-2 byte tokens
(`bytes_to_unicode` form) so any input tokenizes in both engines. The exact
recipe — `LlamaToGGUF` output + the table above — is executable in
`scripts/interop_llamacpp_spike.go.txt`, and
`TestLlamaCppInteropRequiredMetadata` (`nlp/llamacpp_interop_test.go`) pins the
full key set through a `gguf.Write` → `gguf.Read` cycle on every CI run.

### Running the live verification

```sh
scripts/interop_llamacpp.sh            # clones + builds llama.cpp (CPU) into /tmp, then round-trips
LLAMACPP_SRC=~/src/llama.cpp scripts/interop_llamacpp.sh   # reuse a checkout
```

Not part of CI (network + C++ toolchain); run it after touching the GGUF
writers or the `*ToGGUF` serializers. Note that modern `llama-cli` is a chat
UI — the script uses `-no-cnv -st` for level A and `llama-simple` (raw
completion, no chat template) for the byte-parity check.

## The verification methodology: why round-trips are not enough

Two hard-won lessons (SPEC §B67, §B68) govern every loader's tests, after a real
bug slipped through symmetric testing:

1. **A round-trip test proves nothing about a foreign convention.** `LlamaFromGGUF`
   silently mis-loaded *every* real llama/mistral file for a time, because its
   only fixtures were GoAI's own `ToGGUF → FromGGUF` round-trips — a symmetric
   test cannot detect that both sides share the *same wrong* assumption about
   the on-disk layout. The fix: **every loader carries at least one fixture whose
   convention-critical transform is implemented independently, test-side**, from
   raw Hugging Face tensors — e.g. an independent re-implementation of
   llama.cpp's rotary permute (`llamaCppPermute` in the tests), the literal
   Falcon "jploski" transform, or the GPT-NeoX de-interleave — and the loaded
   model must reproduce the *transformers* golden logits.

2. **Fixtures need nonzero values in every convention-critical tensor.** The
   same bug hid in the q/k *biases* even after the weight fix, because the
   available golden's attention biases were all zero — and a zero vector is
   invariant under permutation, so it can never gate a layout convention. Every
   fixture now carries nonzero values (or synthesizes them) in each
   permute/fold/pack/split target.

These are enforced by a class audit: after any convention bug, the whole class
of loaders is re-checked, because the class is usually larger than the single
find.

## Further reading

- The per-loader godoc in package `nlp` carries the full source-verified
  convention bullets for each architecture.
- [`SPEC.md`](../SPEC.md) §R (the ggml quant formats) and §B67/§B68 (the
  verification lessons) hold the caveman-encoded record.
- Quantized serving performance is in [`docs/benchmarking.md`](benchmarking.md).

## GGUF byte-level BPE parity

`BPEFromGGUF` uses the declared `tokenizer.ggml.pre` profile. A missing
profile, `default`, and the explicit GPT-2 aliases use the GPT-2 splitter.
An unrecognized nonempty profile returns an error naming the value.

The parity suite compares token IDs for English numbers and contractions,
Japanese, Korean, Chinese, Latin accents, and code. To run it on local
checkpoints, point it at a model directory or a platform-separated list of
checkpoint paths. Checkpoints with the same architecture and tokenizer
metadata share one reference comparison.

```sh
GOAI_LLAMA_TOKENIZE=/path/to/llama-tokenize \
  GOAI_BPE_PARITY_MODELS=/path/to/models \
  go test ./nlp -run '^TestGGUFBPEMatchesLlamaTokenize$' -count=1 -v
```

All six inputs matched on Qwen3 4B, GPT-OSS 20B, Phi-4 Mini, Nemotron 3.5,
Hy-MT3 7B, Granite 4.2, Diplodocus Preview, and Sharp Spark X2.5 using
[llama.cpp b13265](https://github.com/ggml-org/llama.cpp/releases/tag/b13265).
Diplodocus Preview and Sharp Spark also matched the token IDs for all six inputs against
[the pinned Diplodocus tokenizer](https://huggingface.co/OsaurusAI/Diplodocus-preview-JANG_6M/blob/6ba22f1677a9edd7edeb93ef0ed12a18b57e4e61/tokenizer.json)
and [the pinned Spark tokenizer](https://huggingface.co/qikuanz/Spark-X2.5-4B/blob/73a7b24760668bdbdecdf225add8673b7cf9fbb3/tokenizer.json)
using Hugging Face tokenizers 0.23.3.
