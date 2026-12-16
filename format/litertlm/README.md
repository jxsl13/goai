# LiteRT-LM bundles

Use `litertlm.Open(path)` and defer `file.Close()`, or pass an
`io.ReaderAt` and byte count to `litertlm.Read`. The latter leaves the
reader open. Opening reads the v1 prefix and FlatBuffer index only.
Iterate `file.Sections` in order. A bundle can have several model and
weight sections. Match their `Items["model_type"]` before using offsets.

* `section.Reader()` gives an independent bounded reader for any payload.
* `section.Tokenizer()` returns SentencePiece bytes or the decompressed
  Hugging Face JSON. The latter starts with a little-endian uint64 decoded
  length followed by zlib data.
* `section.Metadata()` decodes common generation settings in an LLM
  metadata protobuf. Other fields and other protobuf types remain
  accessible through the section reader.
* `section.Tensors(visit)` enumerates TFLite v3 tensors. An internal
  offset is relative to the model section. For an external ID, check the
  named group, packing and range against its backing section. Block scale
  indices refer to tensors in the same subgraph.

The reader checks ranges, ordering and 16 KiB alignment. It does not
verify optional section digests or validate operator semantics. Limits
include 128 MiB of decoded tokenizer data, 4 MiB of LLM metadata and a
64 MiB FlatBuffer traversal budget for tensor descriptors. Read-ahead
is capped at 256 MiB per tensor walk. Errors stop the walk, so a caller
should discard partial results on failure.

## Qwen3-0.6B mapping decision

**Do not bind these tensors directly to the existing decoder.** A
dedicated importer for this exporter could translate its graph ahead
of time without a general TFLite interpreter. A name-and-shape loader
cannot establish that translation reliably. Keep execution disabled
until the composite operations and layout conversions are verified.

The tested [dynamic INT4 bundle](https://huggingface.co/litert-community/Qwen3-0.6B/blob/8d42ab5f1db14cad987fac57aeb17d070f9e180d/Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm)
has SHA-256 `bf1aba9ce8d963124407353c6aa4cbf72eba78db21ae133de983eac672ce83e0`.
Set `GOAI_TEST_LITERTLM_QWEN3` to the file and run
`go test ./format/litertlm -run TestQwen3Bundle -v` to repeat the checks.

Version 1.7.0 contains LLM metadata, executor metadata, a compressed
tokenizer, a 43,292,720-byte graph, and 297,992,192 bytes of external
weights. The tokenizer expands to 11,422,654 bytes. The graph has 510
subgraphs and 13,946 tensor descriptors. The three main graphs
(`prefill_128`, `prefill_1024`, `decode`) reference the same 113 distinct
INT4 ranges. Count each range once when sizing the model.

The candidate mapping below uses the [GoAI Qwen3 block layout](../../nlp/llama_gguf.go).
Shapes are output rows by input columns before GoAI's dense transpose.

| Exported weight | Shape | Candidate GoAI role |
| --- | --- | --- |
| Tied embedding and output | 151936 × 1024 | `token_embd.weight` and output projection |
| `Linear_qkv_proj` | 4096 × 1024 | Split Q, K, V into 2048, 1024 and 1024 rows |
| `Linear_o_proj` | 1024 × 2048 | `attn_output.weight` |
| `Linear_gate_up_proj` | 6144 × 1024 | Split gate and up into 3072 rows each |
| `Linear_down_proj` | 1024 × 3072 | `ffn_down.weight` |

There are 28 of each layer projection. In `prefill_128`, tensor 296
feeds both the embedding lookup and the final fully connected operator.
Its counterpart is 292 in `decode`. The 57 FP32 vectors of length 1024
and 56 of length 128 fit the counts for two RMS norms per layer plus
the final norm and two per-head norms per layer. Their names are
anonymous arithmetic constants. For example, layer zero consumes 293
before QKV projection and 292 before gate/up, while 295 and 294 enter
the fused QKV normalization and rotary operation. A converter must
resolve these roles from operator edges, verify rotary conventions,
head order, gate order and norm parameters, and handle exporter changes.
The tensor directory alone does not encode these decisions.

All 339 INT4 references have one FP16 scale per 32 values and no
zero-point tensor. For instance, projection 60 has shape [1024, 3072]
and scale tensor 821 has shape [1024, 96]. The weights and scales live
in different sections. The [GGUF Q4_0 layout](../gguf/quant.go) interleaves
a scale with each block and pairs lanes 16 apart. A converter could
repack signed nibbles and scales for existing kernels after validating
the source packing. Direct execution from the bundle needs a kernel for
separate scale storage. INT8 with varying zero points would also require
an affine conversion or kernel. No INT8 matrix occurred in this bundle.
Greedy parity with GGUF has not been established.

## Verification

On Apple M2 Pro with Go 1.27.5, the index needed two reads totaling 696
bytes. A single sliding window reread 2,075,337,736 bytes to walk the
tensor tables in 123 ms. A rotating cache of sixteen 16 KiB windows
reduced this to 24,161,389 bytes in 7.15 ms, increasing Go allocations
from 4.94 MB to 6.12 MB per walk. Tokenizer extraction used 11.7 MB
instead of 33.8 MB. Measurements used Go benchmarks over the same file
with a warm filesystem cache. Upstream fixtures also exercised
SentencePiece, zlib and inline INT8 and INT4 descriptors.

The implementation follows the [container framing](https://github.com/google-ai-edge/LiteRT-LM/blob/e03e442471f13e8f2ccedd0e170bc7eb92ac5576/schema/core/litertlm_header.h),
[header schema](https://github.com/google-ai-edge/LiteRT-LM/blob/e03e442471f13e8f2ccedd0e170bc7eb92ac5576/schema/core/litertlm_header_schema.fbs),
[LLM metadata](https://github.com/google-ai-edge/LiteRT-LM/blob/e03e442471f13e8f2ccedd0e170bc7eb92ac5576/runtime/proto/llm_metadata.proto)
and [TFLite schema](https://github.com/tensorflow/tensorflow/blob/5442ef5943436b6cd8d3e43673aaaa9f3f08edc0/tensorflow/compiler/mlir/lite/schema/schema.fbs).
