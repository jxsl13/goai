# Skipping unconsumed logits in quantized generation

NanoAttention records the start of the vocabulary head in its
[program representation](https://github.com/justrach/nanoattention/blob/706ba98b403cf1e868070589745e43a72a4060e0/src/mega/ir.zig#L298-L300).
Its [executor](https://github.com/justrach/nanoattention/blob/706ba98b403cf1e868070589745e43a72a4060e0/src/mega/exec.zig#L937-L942)
can move that boundary earlier. The transferable idea is to
distinguish operations that update persistent state from those
whose only consumer is the next sampling decision.

GoAI's shared `generateQuantSteps` loop passes that decision to
13 single-token decoders. In an ordinary request for one output
after P input tokens, the previous loop projected P + 1 vocabulary
rows and advanced the model on the sampled token. The new loop
projects one vocabulary row and stops after sampling. It still
validates that token. An early stop still includes the stop token.
The stepwise Mixtral path also skips intermediate logits and
retains its own batched prefill policy.

For ordinary attention, the last block can stop when it has
appended its keys and values. Gemma 2 and DeepSeek V2 finish
their attention helpers first. Jamba finishes the last mixer,
whether attention or recurrent. Mamba and Mamba 2 advance all
recurrences before skipping the final normalization and output
projection. The public DecodeStep and Forward APIs still produce
the requested scores. No model width or vocabulary size selects
the optimization.

## Correctness and cost checks

Run the following on the revision. For baseline timings copy
`nlp/quant_generate_steps_test.go` into a clean checkout of
`b579df1cc`. The external benchmark uses the same public APIs
on both revisions.

```sh
GOEXPERIMENT=simd go test ./nlp -run '^TestQuantGenerateStep' -count=1
GOEXPERIMENT=simd go test ./nlp -run '^$' -bench '^BenchmarkQuantGenerateStepPrefill$' -benchtime=100x -count=3
```

All 14 small Q8_0 fixtures matched every score bit against
public single-token decoding over a five-token prefix and three
sampling decisions. The schedule test counts calls, including
the zero-budget, callback and EOS cases. The benchmark requests
one greedy token after five inputs. Run parent, revision, revision
and parent. Median speedups across six samples per version on
M2 Pro, Go 1.27.5, 12 logical CPUs and SIMD were as follows.

| Model | Speedup | Model | Speedup |
| --- | --- | --- | --- |
| Cohere | 1.61× | DeepSeek V2 | 1.61× |
| Falcon | 1.57× | Gemma | 1.61× |
| Gemma 2 | 1.34× | GPT-NeoX | 1.45× |
| Jamba | 1.32× | Mamba | 1.21× |
| Mamba 2 | 1.22× | Mixtral | 1.38× |
| MPT | 1.77× | OLMo 2 | 1.58× |
| StableLM | 1.43× | StarCoder 2 | 1.51× |

## Trained checkpoints

Load `pythia-70m.Q8_0.gguf` and `mamba-370m-hf.Q8_0.gguf`
with `gguf.OpenRawModel` and `nlp.QuantModelFromGGUF`. Use the
ordinary CPU backend. Set token i to `1 + (73*i) % 2048`.
Warm up with three tokens. Time Generate with fresh state and
one greedy output for the lengths below. Repeat the same four
process order twice and discard runs overlapping active tests
or builds. The table shows medians in milliseconds. Use four
separate processes for the eight-thread, CPU-only llama.cpp
control with [BLAS unloaded](perf-notes-omlx.md#iq4_xs-channel-tiles).

| Model | Inputs | Parent | Revision | Speedup | llama.cpp |
| --- | --- | --- | --- | --- | --- |
| Pythia 70M | 1 | 3.61 | 1.78 | 2.03× | 0.83 |
| Pythia 70M | 8 | 15.83 | 9.63 | 1.64× | 1.17 |
| Pythia 70M | 32 | 56.73 | 37.63 | 1.51× | 2.54 |
| Pythia 70M | 64 | 111.69 | 75.21 | 1.48× | 5.91 |
| Mamba 370M | 1 | 75.12 | 41.51 | 1.81× | 9.08 |
| Mamba 370M | 8 | 321.45 | 286.46 | 1.12× | 24.07 |
| Mamba 370M | 32 | 1139.30 | 1124.27 | 1.01× | 81.66 |
| Mamba 370M | 64 | 2247.15 | 2165.91 | 1.04× | 147.58 |

The one-input improvement includes removing a whole decode step.
Longer Mamba runs show little benefit. The recurrent body still
runs once per token. llama.cpp led all eight comparisons. Its
greedy token differed from both GoAI revisions at 32 inputs on
Pythia and at 32 and 64 inputs on Mamba.

Separately hash all float64 sampler inputs for four greedy
outputs after 1, 5 and 17 prompt tokens on each model. All 24
score vectors matched the parent byte for byte. Two other files
failed on the parent and were excluded. Mamba 130M Q8_0 hit
a 48-element row incompatible with 32-element blocks. Its F16
counterpart failed the quantized loader's projection type check.
