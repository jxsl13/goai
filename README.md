# GoAI

[![ci](https://github.com/jxsl13/goai/actions/workflows/ci.yml/badge.svg)](https://github.com/jxsl13/goai/actions/workflows/ci.yml)

A Go-native, full-spectrum AI library: tensors, autograd, training, transformer
inference, quantized GGUF (llama.cpp’s single-file model format) models, vision, classic ML and RL — **pure Go first,
zero dependencies, no C toolchain required**.

In plain terms: everything you need to load a language model, generate text,
or train a network — in ordinary Go, with `go get`, on any platform. GPU
acceleration (Metal, Vulkan, CUDA) is optional and switches on by itself when
compiled in; without it, everything still runs.

> **Performance compared honestly:** the canonical
> [`BENCHMARKS.md`](BENCHMARKS.md) matrix names every required industry
> baseline, separates current same-machine evidence from planned coverage, and
> defines the measurement contract behind every ranking.

Every operation ships as a validated pure-Go reference first — cross-checked
against PyTorch, tiktoken and ggml goldens at fixed tolerances — and is only
then optimized against that reference. `CGO_ENABLED=0 go test ./...` is green
on Linux, macOS and Windows.

**How fast is it, really?** [`BENCHMARKS.md`](BENCHMARKS.md) puts GoAI next
to the incumbents — llama.cpp, vLLM, PyTorch, NumPy, scikit-learn — on the
same machine and the same model weights, by category, wins and losses alike:
GPU decode ahead of llama.cpp-Q8 at every measured scale (up to **1.19×** at
Mistral-7B), CPU GEMM at **torch-cpu parity** (ahead on large shapes, in pure
Go), scikit-learn **beaten or matched on every classical method**, and the
open gaps (vLLM prefill, serving throughput) stated with root causes.

## Quickstart

To serve a local GGUF model through an OpenAI-compatible API, run
[`gollama`](cmd/gollama/README.md) from the repository root.

```sh
go run ./cmd/gollama -m model.gguf
```

Load a quantized llama.cpp model and generate text — in plain terms: open a
ready-made model file, ask it a question, print its answer:

```go
f, err := gguf.ReadFile("model.gguf") // llama.cpp GGUF: legacy Q4_1, K-quants, i-quants, MXFP4
if err != nil {
	log.Fatal(err)
}

model, err := nlp.LlamaFromGGUF(f.Metadata, f.Tensors)
tok, err := nlp.BPEFromGGUF(f.Metadata)
tpl, err := nlp.ChatTemplateFromGGUF(f.Metadata) // chatml/llama3/gemma/mistral/phi3

prompt, _ := tpl.Render([]nlp.ChatMessage{
	{Role: "user", Content: "Why is the sky blue?"},
}, nlp.WithGenerationPrompt())

sampler := nlp.NewSampler(42, nlp.WithTemperature(0.8), nlp.WithTopP(0.95),
	nlp.WithMinP(0.05), nlp.WithDRY(0.8)) // DRY sequence-repetition penalty
out, err := model.Generate(tok.Encode(prompt), 256, sampler)
fmt.Println(tok.Decode(out))
```

Force the model to emit JSON that conforms to a schema (structured outputs) —
in plain terms: instead of hoping the model answers in the right format, make
any other output literally impossible:

```go
grammar, err := nlp.JSONSchemaToGrammar([]byte(`{
	"type": "object",
	"properties": {"city": {"type": "string"}, "temp_c": {"type": "number"}},
	"required": ["city", "temp_c"]
}`))
// vocab[i] is token i's text, eosID the end token — both from the GGUF metadata.
guide, err := nlp.NewGrammarGuide(grammar, vocab)          // pushdown automaton over the vocab
guided := guide.Sampler(sampler, eosID)                    // masks every off-grammar token
out, err = model.Generate(tok.Encode(prompt), 256, guided) // guaranteed parseable JSON
```

Train a model — here the Vision Transformer on a toy task — with the standard
tape/optimizer loop. In plain terms: show the model labeled examples, measure
how wrong it is, nudge every parameter downhill, repeat:

```go
model, err := vision.NewViT(1, 8, 3 /*classes*/, seed, vision.WithViTDtype(tensor.F64))
opt := nn.NewAdamW(model.Params(), 0.01, 0)
for step := 0; step < 150; step++ {
	tape := autograd.NewTape()
	logits, err := model.Forward(tape.Context(), images) // [batch, classes]
	loss, err := nn.CrossEntropy(tape.Context(), logits, targets)
	if err := tape.Backward(loss); err != nil {
		log.Fatal(err)
	}
	clipped, _ := nn.ClipGradNorm(model.Params(), tape.Grad, 1.0)
	if err := opt.Step(clipped); err != nil {
		log.Fatal(err)
	}
}
```

## What works today

- **Thirty-one loadable LLM architectures, transformers-anchored**: load real
  Hugging Face checkpoints of Llama/Mistral, Qwen2/2.5, Qwen3, Phi-1/2/3,
  Gemma/Gemma 2, Cohere Command-R, OLMo 2, GPT-NeoX/Pythia, StableLM,
  StarCoder2, Granite, Nemotron, MPT (ALiBi), Falcon (MQA), the MoE family
  (Mixtral, Qwen2/Qwen3-MoE, GraniteMoE, OLMoE), DeepSeek-V2 (Multi-head
  Latent Attention + MoE), the state-space models Mamba/Mamba-2, RWKV, the
  Jamba hybrid, plus BERT/RoBERTa/DistilBERT/T5 — every one anchored bit- or
  tolerance-exact (~1e-8) against the transformers reference, fine-tunable
  (LoRA included), and generating with architecture-native serving: batched
  prompt Prefill (bit-identical to stepwise), amortized KV caches, sparse
  top-k MoE decode, O(1) recurrent state, and DeepSeek's absorbed-latent cache
  (6.7× less KV memory).
- **Train end-to-end**: full backward validated against real torch gradients at
  f64 rtol ~1e-9, checkpoint (safetensors / .pt via a safe no-code-execution
  loader / GGUF round-trips — GGUF also loads llama.cpp community files for
  **twenty architectures** (the Llama/Qwen/Gemma/Phi families through Mixtral,
  DeepSeek-V2, Command-R, Granite, and the Mamba/Mamba-2/Jamba state-space
  tier), each converter's layout conventions verified against llama.cpp source,
  and **decodes quantized checkpoints of ALL TWENTY directly from the
  ggml Q-blocks** — packed projections, rotary row interleaves, and fused MoE
  expert tensors all unpacked losslessly on the quantized bytes, never
  dequantized and requantized; the full matrix and its verification
  methodology live in [`docs/gguf.md`](docs/gguf.md)), tokenize (BPE
  bit-exact vs tiktoken, SentencePiece-Unigram, WordPiece), and generate.
- **Structured generation**: GBNF (llama.cpp’s grammar notation) grammar-constrained decoding compiled to a
  pushdown automaton (nested JSON a regex guide structurally cannot enforce),
  a JSON-Schema→grammar compiler, regex/FSM (finite-state machine) guiding, and chat templates for
  the chatml/llama3/gemma/mistral/phi3 families byte-exact against the HF (HuggingFace)
  reference renders.
- **Sampling, complete**: temperature, top-k/p, min-p, epsilon/eta, typical,
  Mirostat, repetition/frequency/presence penalties, **DRY** sequence-repetition
  and **XTC** top-choice exclusion, classifier-free guidance, DoLa,
  contrastive search & decoding, beam/diverse beam, watermarking.
- **GPU inference (Metal, CUDA, and Vulkan/MoltenVK)**: the `nlp/gpu` batched decoders
  keep the weights and key/value cache resident. Recording a full step on Metal and Vulkan measured **24× (Metal) / 21× (Vulkan)** over per-op
  decode, **41×** prompt prefill, cooperative long-context attention on every
  surface, and quantized (ggml Q-block) decode at 4–8× less weight memory.
- **Accelerated decoding, measured on real trained models**: Medusa
  (**1.81×**, 97% acceptance), lossless prompt-lookup (**1.80×**), draft-model
  speculative decoding, tree-Medusa (candidate trees verified in ONE masked
  forward), Jacobi decoding, Self-Extend (4× the training length, no
  fine-tuning), and LayerSkip self-speculative decoding — one model drafts
  from its own early exit and verifies with its full depth, losslessly, with
  the paper's training curriculum and a shared draft/verify KV cache
  (**1.83×** per window). Prompt-prefix caching serves repeated or shared
  prompts by recomputing only the new suffix (**7.13×** prefill latency),
  with a salted multi-request pool for tenant isolation. Numbers and method:
  [`docs/benchmarking.md`](docs/benchmarking.md),
  [`docs/inference.md`](docs/inference.md).
- **Interpretability — see what a model is "thinking"**: a pure-Go port of
  Anthropic's **Jacobian lens / J-space** (2026): fit per-layer expected
  Jacobians on any GoAI decoder (validated against Anthropic's reference
  implementation to ~1e-7), import reference-fitted `.pt` lenses, decompose
  activations into the sparse verbalizable J-space, and render a
  self-contained interactive HTML view of which concepts every layer holds at
  every position during generation — including concepts the model never writes
  down (the paper's global-workspace effect, reproduced end-to-end on a GoAI
  model in the test suite). Method, API and validation:
  [`docs/interpretability.md`](docs/interpretability.md).
- **Training toolbox** (`nn`): optimizers from SGD to Muon/SOAP/Sophia/
  Schedule-Free with composable wrappers (SAM, Lookahead, GaLore, …), the PEFT (parameter-efficient fine-tuning)
  family (LoRA (low-rank adapters: train tiny add-on matrices instead of the full model)/DoRA/PiSSA/VeRA/IA³/prefix/prompt, QLoRA end-to-end),
  quantization & pruning (AWQ/GPTQ/HQQ/NF4/SparseGPT/Wanda), post-transformer
  blocks (MoE, Mamba/Mamba-2 SSD, RWKV with O(1) recurrent inference, RetNet,
  MLA (multi-head latent attention (DeepSeek’s compressed-cache attention)), Gated DeltaNet/GLA/KDA — every family proven end-to-end as a trained
  char-LM), diffusion (DDPM/DDIM/EDM/flow matching), SSL, RLHF (reinforcement learning from human feedback)/alignment
  (GRPO/GSPO and the DPO (direct preference optimization) family on a real model, including a
  reproduced-and-mitigated reward-hacking case study —
  [`docs/alignment.md`](docs/alignment.md)), continual learning, model merging.
- **Multimodal**: Vision Transformer (torch-parity forward), SigLIP sigmoid
  contrastive loss, and a LLaVA-style projector that feeds ViT (Vision Transformer) patch tokens
  into the GPT decoder — trained image→caption end-to-end.
- **Vision, classic ML & RL**: CNN (convolutional neural network) classifier over the NCHW (the batch×channel×height×width tensor layout) conv/pool stack,
  linear/softmax regression, K-Means, PCA, RL environments and canonical
  agents.
- **Formats**: safetensors (reads every official dtype including FP8
  E4M3/E5M2 — DeepSeek-V3-class checkpoints — and all integer widths), GGUF
  (every ggml quant reads: K-quants, all 8 i-quants, MXFP4), npy/npz.

Every algorithm carries its paper citation and is validated on the two-tier
ladder of contract `NUM-008`: tier-1 parity against an official reference
where one exists, tier-2 the defining paper. Each package doc ends with
further-reading pointers (papers, surveys, textbooks) for going deeper.

## Layout

| Layer | Package | Role |
|------|---------|------|
| L0 | `tensor` | Tensor, Dtype, strides/views |
| L1 | `backend`, `backend/gpudecode`, `backend/ref` | Operator dispatch, device execution contracts, and pure-Go reference kernels |
| L1b | `backend/cpu`, `backend/blas`, `backend/cpuq8k`, `backend/metal`, `backend/vulkan`, `backend/cuda` | Concrete CPU and GPU drivers |
| L2 | `autograd` | reverse-mode tape + VJPs |
| L3 | `nn`, `ops`, `linalg` | layers, optimizers, losses; eager op API |
| L4 | `nlp`, `nlp/gpu`, `vision`, `audio`, `classic`, `rl` | Domain models and algorithms, including device-resident NLP inference |
| L5 | `format` | safetensors, GGUF, npy/npz |

### GPU inference

Import `github.com/jxsl13/goai/nlp/gpu` for resident language-model inference. Importing the root `goai` package registers the drivers enabled for the build. `gpu.New`, `gpu.NewGPT`, and `gpu.NewQuant` use the first capable GPU in the configured backend preference order and return `gpu.ErrNoBackend` when none is available. The portable inference methods remain available in `nlp`. Model weights and sampling belong to L4. Native recorders, memory ownership, and CUDA graph and paged-KV execution belong to the L1b drivers.

```go
import (
	_ "github.com/jxsl13/goai"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

func generate(model *nlp.Llama, prompt []int) ([]int, error) {
	decoder, err := gpu.New(model)
	if err != nil {
		return nil, err
	}
	defer decoder.Release()
	return decoder.Generate(prompt, 32, nlp.Greedy())
}
```

To update an application that imported `github.com/jxsl13/goai/llamagpu`, change its import to `github.com/jxsl13/goai/nlp/gpu`. To select Metal explicitly, use `gpu.NewMetal`, `gpu.NewGPTMetal`, or `gpu.NewQuantMetal`. For batched CUDA decoding, `gpu.NewBatchedDecoderF16` returns a `gpudecode.BatchedLlama`. The caller owns the device buffer returned by its `Logits` method and releases it with `Free`.

### Qwen3.5 Metal throughput

On macOS, point the opt-in benchmark at a Qwen3.5 GGUF. Run it on a quiet
machine and keep the read probe and generation in the same process.

```sh
export GOAI_BENCH_QWEN35_GGUF=/path/to/Qwen3.5-9B-Q4_K_M.gguf
go test ./nlp/gpu -run '^$' -bench '^BenchmarkQuantQwen35Metal$' -benchtime=1x
llama-bench -m "$GOAI_BENCH_QWEN35_GGUF" -fa 1 -p 512 -n 64
```

The benchmark times a 512-token coding prompt and 64 generated tokens with
0, 2,048, and 8,192 cached tokens before the prompt. It reports logical
decode traffic in bytes per token, achieved GB/s, and a percentage of the
1 GB streaming-read probe. Alternate GoAI and llama.cpp runs in the same
session for comparisons. The llama.cpp command reports its own prompt
processing and token generation tests.

### Native CPU matrix multiplication

Build with `CGO_ENABLED=1` and `-tags blas` to enable float32 and float64 matrix products through Apple Accelerate on macOS or OpenBLAS on Linux. On Linux, install the OpenBLAS development package and make its `openblas.pc` available to `pkg-config`. Importing the root GoAI package registers the provider. Select it when constructing a context.

```go
b, ok := backend.Get(backend.BLAS)
if !ok {
	return fmt.Errorf("native CPU BLAS unavailable")
}
ctx := backend.NewContext().WithBackend(b)
```

This context uses native BLAS for matrix multiplication and the CPU fallback for other operators. Applications can also select BLAS for an individual operator with `WithOpBackend(backend.OpMatMul, backend.BLAS)`. The vendor library controls accumulation order. Set `OPENBLAS_NUM_THREADS` on Linux or `VECLIB_MAXIMUM_THREADS` on macOS before starting the process when you need a native thread limit. On M2 Pro, large transposed products with up to four input rows can split the output columns across Go workers. The number of simultaneous BLAS calls also observes `GOMAXPROCS` and the configured Accelerate limit.

### Exact ARM64 BF16 inference

Build your ARM64 application with `-tags bf16resident` to prepare BF16 GGUF weights through the CPU resident backend and accumulate in float64. This applies to models loaded with `gguf.OpenRaw` and `nlp.QuantLlamaFromGGUF`. The resident snapshot owns a packed copy of the BF16 projection weights. On an M2 Pro running TinyLlama, peak process memory footprint grew from 0.54 GB to 2.61 GB in a cold one- and eight-token comparison.

On ARM64, Go 1.27.4 with `GOEXPERIMENT=simd` enables the packed resident BF16 path with float32 accumulation. This mode improves short-prompt throughput and changes logit rounding. The default raw-weight path and `-tags bf16resident` use float64 accumulation. [M2 Pro throughput, accuracy, and memory measurements](BENCHMARKS.md#direct-bf16-cpu-decoding).

### CPU decoding with Q8_K activations

Import the root GoAI package to register the tuned host backend on macOS and Linux cgo builds. `QuantLlama.Generate` and `QuantLlama.NewDecoder(nil)` select it for supported K-quantized models when available on a CPU or Apple Metal host. It uses AVX2, FMA and F16C on amd64 or NEON dot products and FP16 on arm64. To select a backend explicitly, pass `WithBackend` to `Generate` or a context to `NewDecoder`.

```go
b, ok := backend.Get(backend.CPUQ8K)
if !ok {
	return fmt.Errorf("Q8_K CPU backend unavailable")
}
tokens, err := model.Generate(prompt, maxNew, nlp.Greedy(), nlp.WithBackend(b))
```

Packing requires an output row count divisible by four and complete input blocks of 256 weights. Each resident handle owns its packed snapshot and reconstructs the original GGUF layout lazily for fallback calls. The packed layout costs 592 bytes per four Q4_K blocks. Four Q6_K blocks occupy 840 bytes on NEON and AVX-512 VNNI/VL/BW CPUs, or 1,096 bytes on the AVX2 fallback. Each block contains 256 weights. Close the model to release the prepared storage. Activations are rounded to eight bits per block, which can change logits and token choices. Other formats use the existing CPU computation.

On Linux amd64, build with cgo and `-tags q8kamx` to extend the Q8_K
activation path to prefill on CPUs with AMX INT8 and AVX-512 VNNI. The path
covers batches of 16 to 512 tokens and requires the output
width to be divisible by 16. The kernel requests permission for AMX tile data
from Linux. Other batches, unavailable AMX support, and activations that cannot
be quantized use the existing CPU computation.

On Linux arm64 or Apple Silicon with I8MM, cgo builds use Q8_K activations for
Q4_K and Q6_K prefill. The path starts at 16 tokens on Linux and two tokens on
Apple Silicon. Longer prompts use activation tiles of at most 512 rows.

On physical Apple M2 systems, macOS cgo builds use half-operand AMX with
float32 accumulation for eligible projections above 32 prompt tokens.
Single-token decoding uses Q8_K activations, and short prompt batches use
I8MM when available.

Large CPUQ8K projections reuse native workers across weight handles. The caller computes a range of output rows, and workers poll for up to 400 µs between projections before parking. The pool observes `GOMAXPROCS`, the logical CPU count and, on Apple silicon, the performance-core count reported by macOS. On M2 Pro a single group uses at most the core count per performance L2 cache. Overlapping projections share available helpers. When independent callers fill the CPU limit, the Go row scheduler handles the busy period. An unshared projection restores native dispatch. Closing the last handle retires the workers.

## Build & verify

```sh
make build        # CGO_ENABLED=0 pure-Go build
make vet test     # pure-Go gate: compiles tests too
make metal-test   # Metal/MPS backend suite (darwin, cgo)
make vulkan-test  # Vulkan backend suite (MoltenVK on macOS)
make bench-compare  # cross-backend benchmark harness
```

Requires Go 1.27.1+. No C toolchain needed for the default build. The
architecture intent and the verifiable contracts live in the `.spectackle/`
spec bundles, read with `make spec-state` and never hand-edited; design
rationale in [`docs/`](docs/) and [`docs/decisions/`](docs/decisions/); the
categorical comparison against the industry incumbents in
[`BENCHMARKS.md`](BENCHMARKS.md), with the full measurement log and policy in
[`docs/benchmarking.md`](docs/benchmarking.md); the GGUF architecture matrix
and its convention-verification methodology in [`docs/gguf.md`](docs/gguf.md).

## License

GoAI is licensed under the **Mozilla Public License 2.0** (see
[LICENSE.md](LICENSE.md)): file-level copyleft. In practice:

- **Using GoAI in your product** — statically or dynamically linked, open or
  closed source — imposes **no obligations on your own code**.
- **Modifying GoAI's files** — those modified files (and only those) must remain
  available under the MPL, with source offered to recipients of your binaries.
