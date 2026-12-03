# SmolLM2 with matched float32 weights and caches on M2 Pro

GoAI led 10 of ten workload medians against llama.cpp v1.1.0, PyTorch
2.15.0 MPS and MLX 0.32.5. It won 75 of 80 paired campaign comparisons
against the fastest measured incumbent mode. The narrowest median margin
was the eight-token prompt. GoAI took 5.218 ms and llama.cpp with Flash
Attention disabled took 5.270 ms. GoAI led 4 of those eight campaigns.

| Workload | GoAI | llama.cpp auto | llama.cpp off | PyTorch dynamic | PyTorch static | MLX | GoAI wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| pp1 | 4.797 | 6.046 | 5.526 | 11.405 | 11.822 | 6.269 | 7/8 |
| pp8 | 5.218 | 6.196 | 5.270 | 15.286 | 15.426 | 8.936 | 4/8 |
| pp17 | 5.765 | 10.494 | 8.744 | 18.569 | 18.775 | 9.201 | 8/8 |
| pp32 | 5.675 | 9.665 | 8.449 | 19.048 | 18.752 | 9.373 | 8/8 |
| pp64 | 6.649 | 9.528 | 9.783 | 19.434 | 19.871 | 10.833 | 8/8 |
| pp128 | 9.371 | 13.035 | 13.114 | 22.412 | 23.425 | 14.194 | 8/8 |
| tg32 | 158.953 | 199.792 | 176.216 | 374.431 | 382.983 | 206.443 | 8/8 |
| pp17_ctx32 | 6.629 | 10.908 | 9.673 | 19.270 | 19.681 | 9.464 | 8/8 |
| pp32_ctx64 | 7.541 | 10.258 | 10.051 | 19.874 | 19.974 | 9.740 | 8/8 |
| pp64_ctx128 | 8.447 | 10.863 | 11.220 | 20.979 | 21.654 | 11.475 | 8/8 |

Times are ms per forward, including all 32 synchronized steps for `tg32`.
Each process ran at least two warmups and for at least 75 ms, then timed
seven observations. The table gives medians of eight fresh-process
campaign medians. Ordering rotated between campaigns and reversed for
the last two. The machine was a 32 GiB Apple M2 Pro running macOS 27.0.1.
GoAI used `d1b472f1`, Go 1.27.4, cgo and SIMD.
[All 3,360 timed observations](samples.csv).

## Model, precision and timing

Every engine used the same SmolLM2-135M-Instruct parameters and token IDs,
with float32 weights and K/V caches. The public llama.cpp library accepted
float32 K/V with automatic Flash Attention and with it disabled. The
automatic configuration enabled Flash Attention. Startup logs confirmed
31/31 model layers on the GPU and float32 K and V in every C++ run.
GoAI verified all 272 converted tensors, their shapes, and all 134,515,008
individual float32 values against the original checkpoint in GGUF layout.

The C++ worker uses the released library's public batch API. It prepares
token IDs, absolute positions and output selections once. Only the last
row requests logits. Each timed forward calls `llama_process` followed
by `llama_synchronize` for each step. Cached prefixes are constructed
outside timing. The driver reads logits outside the clock and verifies
that replaying a prepared batch reproduces the original logits.
GoAI, Transformers 5.25.1 SDPA and MLX LM 0.32.2 use their corresponding
last-row paths. Model loading, tokenization and sampling are excluded.

All engines produced the same 432 greedy tokens on three English streams
at nine prefill or append shapes. The 1,327,104 compared logits per engine
also show numerical differences. Across both llama.cpp modes the largest
per-vector relative L2 distance from GoAI was 0.1627% and the
largest absolute logit difference was 0.027704. Each engine reproduced
its own logits and IDs across all eight campaigns.
[Logit hashes, differences and tokens](quality.csv).

## Reproduction

Use the original checkpoint with its tokenizer files, upstream llama.cpp
sources at tag `v1.1.0` (commit `171527522610996f5f0acf12334e185156ca8f44`),
and the corresponding b12774 macOS arm64 release libraries. Convert the
original safetensors directly to F32. An F16 GGUF converted back to F32
differed at 3,597 weights in the file tested here. The upstream direct
F32 conversion produced SHA-256
`27c3dfb4fbcc5f2d59defad4291cfdce6f627585bcc48e78b4ebda1c19380f9b`.
[Checkpoint revision](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac).
[llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.0).

```sh
export GOAI_DENSE_MODEL=/path/to/SmolLM2-135M-Instruct
export GOAI_DENSE_GGUF=/tmp/smollm2-f32.gguf
upstream=/path/to/llama.cpp
libdir=/path/to/llama-b12774
python "$upstream/convert_hf_to_gguf.py" "$GOAI_DENSE_MODEL" --outtype f32 --outfile "$GOAI_DENSE_GGUF"
GOTOOLCHAIN=go1.27.4 go test -count=1 -v -run '^TestDenseGGUFMatchesHF$' ./internal/benchcompare
clang++ -O3 -std=c++17 -I"$upstream/include" -I"$upstream/ggml/include" -I"$upstream/vendor" \
  testdata/bench_smollm2_llamacpp.cpp -L"$libdir" -Wl,-rpath,"$libdir" -lllama -lggml -lggml-base -o /tmp/smol-bench
for mode in auto off; do
  /tmp/smol-bench "$libdir" "$GOAI_DENSE_GGUF" testdata/smollm2_dense_prompts.json "/tmp/llamacpp-$mode" "$mode"
done
```

The [float32 cache comparison](../m2-f32-prefill-kv-20261203/README.md)
contains the commands for the GoAI, PyTorch and MLX workers.
