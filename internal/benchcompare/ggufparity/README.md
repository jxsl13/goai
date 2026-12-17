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
