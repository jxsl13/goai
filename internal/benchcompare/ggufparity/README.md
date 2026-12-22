# Real GGUF logit parity

This command checks the public CPU and Metal inference APIs against an independent llama.cpp run on the **same GGUF and explicit token IDs**. Each case starts at position zero on the loaded model. Repeating a case after a different prefix also checks that a sequence reset removed previous KV and recurrent state.

## Generate reference rows

Use the repository's [llama.cpp worker](../../../testdata/bench_smollm2_llamacpp.cpp) with matching public headers and shared libraries. The commands below use the llama.cpp b13435 API. Set `upstream` to that source checkout, `libdir` to its built library directory and `model` to the GGUF.

```sh
c++ -O3 -std=c++17 -I"$upstream/include" -I"$upstream/ggml/include" -I"$upstream/vendor" \
    testdata/bench_smollm2_llamacpp.cpp -L"$libdir" -Wl,-rpath,"$libdir" \
    -lllama -lggml -lggml-base -o /tmp/goai-llama-reference

mkdir -p /tmp/goai-parity
cd /tmp/goai-parity
printf '%s\n' '[[12,43,72],[51,30,18,19],[12,43,72]]' > prompts.json
/tmp/goai-llama-reference "$libdir" "$model" prompts.json reference off 4 1
# Optional independent all-row run with GPU offload and Flash Attention disabled.
/tmp/goai-llama-reference "$libdir" "$model" prompts.json reference-gpu off gpu 1
```

Record the exact model hash, token arrays, llama.cpp build, backend, attention and KV settings with each investigation. The CPU invocation above disables GPU offload and requests F32 K/V. Each `case-N.f32` contains unnormalized float32 logits in position-major order for every vocabulary ID. The worker writes the exact IDs, model path, output vocabulary size, requested GPU layers, effective per-sequence context, KV precision and Flash Attention mode to `reference.json`. The verifier checks the IDs and vocabulary. Retain the worker log as evidence of actual device placement. Older raw files are accepted without this manifest. Pass `-context N` using the reference log’s **allocated** per-sequence context (llama.cpp can round the requested value up). The generic Metal loader accepts that limit, and the CPU QuantLlama family uses it to select context-dependent RoPE profiles. Other CPU families expose their model-defined context through Generate. Use an empty directory for each reference run to avoid mixing outputs. The comparison expects little-endian files.

The optional final positive integer limits the reference microbatch. For example, append `1` to `off gpu 1` to compare single-token device work with incremental decoding while still saving every row. The manifest records the effective microbatch. The [trained-checkpoint matrix](../../../docs/inference-correctness.md) includes a Gemma window control that uses it.

## Check a long prefill and its continuations

Append the number of held input tokens after the reference microbatch
argument to save a compact reference. Each input array contains the
prompt followed by exactly that many teacher-forced IDs. The worker runs
prefill, saves its last vocabulary row, then decodes and saves one row
for each held token. Zero held tokens saves just the prompt-end row.
An optional final `f16` or `f32` selects K/V precision (default `f32`).
Use a fresh output directory and keep the generated `reference.json`.
It records the input IDs, continuation count, vocabulary, context, KV
precision, Flash Attention setting and microbatch.

The following example uses the fixed Qwen3.6-35B-A3B histories from the
M2 Pro [route comparison](../../../docs/perf-notes-grouped-experts.md#where-qwen-prefill-width-changes-the-answer).
Run from the repository root with the worker, library and model paths
set as above.

```sh
ids=internal/benchcompare/ggufparity/testdata/m2-20261222/qwen35moe-minutes.json
mkdir -p /tmp/goai-qwen-continuation
/tmp/goai-llama-reference "$libdir" "$model" "$ids" /tmp/goai-qwen-continuation on gpu 1 512 3 f16
go run ./internal/benchcompare/ggufparity -backend metal -mode continuation \
  -model "$model" -inputs "$ids" -reference /tmp/goai-qwen-continuation \
  -qwen35-prefill-rows 1024 -report /tmp/goai-qwen-width1024.json
```

The measured 1,024-row build fails the numerical thresholds on this
fixture. The verifier still writes the report and exits unsuccessfully.
Repeat at width 512 to inspect the difference. The 4,523-token case
uses four rows of 248,320 F32 elements (3,973,120 bytes). Keeping a row
for every prompt and continuation position would require 4,495,585,280
bytes. Row positions in reports remain absolute and zero-based.

Compact metadata selects the continuation trace in the default `all`
mode as well. Full-row modes require a full-row reference. On Metal the
trace calls `StepNLastInto` followed by `StepInto`; the optional width
flag selects the public Qwen3.5-family Metal constructor. CPU traces
use `Generate` with a teacher sampler. A dense CPU model at full capacity
uses `DecodeStep` and records that boundary in the report.

## Compare goai

From the repository root:

```sh
go build -o /tmp/goai-gguf-parity ./internal/benchcompare/ggufparity
cd /tmp/goai-parity
/tmp/goai-gguf-parity -model "$model" -backend cpu \
    -inputs prompts.json -reference reference -reference-label "llama.cpp b13435 CPU" -report cpu.json
/tmp/goai-gguf-parity -model "$model" -backend cpu-q8k -require-top \
    -inputs prompts.json -reference reference -reference-label "llama.cpp b13435 CPU" -report cpu-q8k.json
/tmp/goai-gguf-parity -model "$model" -backend metal \
    -inputs prompts.json -reference reference-gpu -reference-label "llama.cpp b13435 Metal" -report metal.json
```

CPU `step` starts with exactly the first input ID. Its sampler inspects the full output distribution and supplies the next recorded input ID, even when the candidate and reference disagree on the greedy token. The verifier selects the requested CPU backend in the registry and passes it through `WithBackend`. Individual quantized generation implementations may choose a specialized host projection backend. The report lists registered backends, the process default and the selected Qwen3.5 projection backend. Build a separate CPU control with `CGO_ENABLED=0` to omit the native CPUQ8K registration.

Use `-backend cpu-q8k` to check the native projection path that
`gollama` can select for dense K-quantized GGUFs. It requires a build
and processor that register CPUQ8K. An unavailable backend produces
an error. Individual unsupported operations can still use CPU kernels.
The reference manifest's effective microbatch appears in the report.

CPU `prefill` uses `Generate(prompt, 1, sampler, WithBackend(cpu))` and checks the final row available through that interface. At the exact context boundary QuantLlama’s Generate cannot emit a token beyond the prompt. Here the verifier scores the final input through DecodeStep or Forward at the same context and records the substituted API. Where the CPU model also exposes `Forward(context, tokenIDs)`, the additional `forward` trace compares its entire output matrix. Metal `step` feeds the same tokens through `Step`, `prefill` checks every row from `StepN`, and `last` checks the optimized `StepNLast` path. Use `-mode step`, `-mode prefill` or `-mode last` to isolate a discrepancy. Full-matrix Metal prefill needs about `4 × vocabulary × rows` bytes for its returned logits.

For each row the report includes both top token IDs, the margin between the reference's first and second logits, maximum absolute difference, relative L2 error, cosine similarity and softmax total variation distance. Relative L2 error is the error's L2 norm divided by the reference norm, with absolute L2 used for a zero reference. Total variation is half the sum of absolute differences between normalized token probabilities.

The default screening policy requires cosine ≥0.995 and total variation ≤0.10 **for each compared row**. Configure `-min-cos` and `-max-tv` before a campaign when the application requires another policy. The report distinguishes the first top-token disagreement from the first row outside tolerance. A changed winner among nearly tied tokens and a large distribution shift warrant different follow-up. A failing trace, invalid row count, missing reference, nonfinite value or exceeded threshold returns a nonzero exit status. Check the errors for each trace.

Add `-require-top` to fail on any top-token mismatch, even inside
the numerical tolerances. It keeps both distribution thresholds
in effect and continues checking the supplied tokens after a mismatch.
See the [Qwen3 backend comparison](../../../docs/inference-correctness.md#qwen3-cpu-and-metal-reference-selection)
for an example where these criteria give different results.

These thresholds screen numerical drift. Passing them on a handful of prompts establishes coverage of the tested checkpoint, backend, inputs and API modes. A failure can reflect different activation precision, weight packing, cache dtypes or reduction order across runtimes. Rerun the same input IDs on another reference backend before assigning the discrepancy to a particular implementation. Add tokenizer and template checks separately when comparing text-facing APIs.

## Stream a Qwen3.5 FP32 reference

The optional CPU runner loads each decoder block into Hugging Face Transformers. For MoE it decodes each selected expert as the eager Transformers implementation requests it. It reads the embedding rows by token ID and evaluates the vocabulary head in slices. It saves one NumPy float32 array with shape `(1 + held_tokens, vocab)`. Row zero scores the last prompt position. Each subsequent row includes one more held token.

The verified GGUF checkpoints are Qwen3.5-2B-Q4_K_M and Qwen3.6-35B-A3B-UD-Q4_K_M. The runner uses text inputs and eager FP32 CPU execution. The runner streams weights. Eager attention still grows quadratically with sequence length. Tested prompts ranged from 64 to 2,048 tokens. The measured versions were Python 3.14.7, PyTorch 2.12.1, Transformers 5.14.1, NumPy 2.5.1 and gguf 0.19.0.

```sh
python -m pip install torch==2.12.1 transformers==5.14.1 numpy==2.5.1 gguf==0.19.0
ids=internal/benchcompare/ggufparity/testdata/m2-20261218/qwen35moe-report-512.json
python internal/benchcompare/ggufparity/qwen35_hf_reference.py \
    --model "$model" --ids "$ids" --prompt-length 512 --output reference.npy
```

Supply a JSON token array containing the prompt followed by the held tokens, or an object keyed by prompt length containing that same array. The optional `--ggml-library "$libdir/libggml-base.dylib"` uses b13435's CPU dequantizers to speed up weight loading. Without it, the runner uses the Python GGUF decoder. The JSON printed on completion includes the greedy token IDs and the negative log-probability, in nats, of each held token.

On the 35B five-row, 512-token report-prefix fixture, a single M2 Pro CPU thread using the native decoder took 27.7 s for the forward pass and vocabulary head. The observed process peak was 1.43 GiB. Against a separately implemented float64 forward pass, all five top IDs matched, minimum cosine exceeded 0.9999999998 and maximum total variation was below 0.000000069.
