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

## Bounded Mamba prefill on ARM64

After removing unused vocabulary projections, Mamba 370M still
took over two seconds to read 64 tokens. A CPU profile placed
roughly three quarters of samples in condition variable waits,
signals and sleeps. Those samples include idle workers. Test
whether dispatch matters by batching with the original weight
dot product before changing its arithmetic or assembly.

The CPU path groups up to 32 tokens per layer. Prepend the last
K−1 pre-convolution rows to each new tile and save the combined
window's last K−1 rows for the next tile. Parallelize the scan
over independent channels. Each channel updates its double state
in token order. Keep the final prompt row for normalization and
the vocabulary projection. Decode continues with the same state.

For Q8_0, the ordinary two-input matrix product uses a different
reduction order on ARM64. Use the decode-order GGUF interface.
The four-input NEON kernel unpacks each group of 16 weights once,
updates four independent sets of accumulators and reduces each
set like a single input. One to three remaining inputs reuse
the existing single-row kernel. Weights with unsupported shapes
or formats fall back to individual calls.

### Separate dispatch from weight reuse

Repeat the [trained checkpoint protocol](#trained-checkpoints)
on the same M2 Pro with Go 1.27.5, SIMD and Mamba 370M Q8_0.
Compare `b333f33ad`, a prototype with tiled prefill and the
original NEON row dots, and the final four-row kernel. Run all
three in that order and then in reverse. Repeat twice, discarding
runs that overlap builds or tests. Median milliseconds from four
processes per version follow.

| Inputs | Parent | Tiled, original dots | Four-row dots | Overall speedup |
| --- | --- | --- | --- | --- |
| 1 | 42.35 | 40.10 | 39.24 | 1.08× |
| 8 | 285.37 | 89.75 | 73.09 | 3.90× |
| 32 | 1096.05 | 277.50 | 211.10 | 5.19× |
| 64 | 2166.81 | 513.25 | 409.70 | 5.29× |

The four-row kernel added 1.25× over the tiled prototype at
64 inputs. The one-input case never enters it. The earlier
llama.cpp CPU measurement was 147.58 ms at 64 inputs and
selected a different token. A separate three-iteration Go
benchmark allocated about 374 MB cumulatively per 64-token
request. The tile bounds the number of live prompt rows, but
temporary buffers still accumulate allocation costs across layers.

On a 2048 × 2048 Q8_0 projection, median time for 32 inputs
fell from 2.55 ms for serial calls to 0.714 ms for a batch.
Allocations fell from 256 to 7. A separate direct last-row
convolution experiment gave inconsistent results during
generation and was discarded.

The parent, prototype and revision agreed on every timed token
and all 12 sampled score vectors. Compare every convolution
window, recurrent state and logit bit to serial decoding after
successive batches of 2, 3, 4, 7, 31, 32 and 1 input rows. The
trained file passed with SIMD and with cgo disabled. Qwen3.5 2B
Q4_K_M also passed its CPU checkpoint state comparison after
the shared GGUF kernel changed.

```sh
export GOAI_BENCH_MAMBA_GGUF=/path/to/mamba-370m-hf.Q8_0.gguf
GOEXPERIMENT=simd go test ./nlp -run '^TestQuantMamba(PrefillState|PromptTiles)$' -bench '^BenchmarkQuantMambaGenerate$' -benchtime=3x
GOEXPERIMENT=simd go test ./format/gguf -run '^TestQMatMulDecodeRows' -bench 'BenchmarkQMatMulDecodeRows/8/' -benchtime=250ms
```

## Reusing Mamba layer storage

A 64-token Mamba 370M Q8_0 request allocated 374.39 MB on
`fa4ab679e`. In the allocation profile, the layer mixer accounted
for 1,800 of the 2,109 MiB attributed to Generate. Profile
allocations separately from CPU time. Buffer reuse alone
barely moved the 64-token latency.

Bind the built-in CPU kernels to a private F32 allocator for each
multi-row tile. Let the GGUF projection follow the input device's
allocator. Keep the residual outside the workspace and consume
the last layer temporary before resetting the allocator. The
convolution window, hidden state and output logits retain their
own storage. The allocator also serves GPT training, which
retains its previous block size and lifetime.

For the scan, widen contiguous F32 decay weights directly at state
creation. Use the existing exact SIMD exponential for independent
state elements and keep the original scalar summation order.
Channels remain statically partitioned. A dynamic queue measured
263.36 versus 265.26 ms at 64 inputs in a separate screen, too
close to justify the extra scheduling code.

Follow the [Mamba timing protocol](#separate-dispatch-from-weight-reuse)
on the same M2 Pro, Go 1.27.5, SIMD and 12 logical CPUs. Compare
the parent, a prototype with only buffer reuse, and the final
revision. Run in that order and in reverse twice. Median
milliseconds to one greedy token across four processes follow.

| Inputs | Parent | Reuse only | Revision | Overall speedup |
| --- | --- | --- | --- | --- |
| 1 | 38.27 | 38.39 | 22.96 | 1.67× |
| 8 | 72.30 | 70.57 | 50.40 | 1.43× |
| 32 | 207.37 | 201.19 | 133.08 | 1.56× |
| 64 | 398.39 | 399.44 | 264.17 | 1.51× |

The one-input path bypasses the workspace. The 64-token benchmark
allocated 38.13 MB per request after the change, down 89.8%.
These are cumulative bytes allocated, not peak memory. The
[earlier llama.cpp control](#trained-checkpoints) still leads at
64 inputs.

All 12 sampled score vectors and timed greedy tokens agreed
across the three versions. The trained state test passed with
SIMD and with cgo disabled. Qwen3.5 2B CPU checkpoint parity
also passed. To reproduce the allocation breakdown, set
`GOAI_BENCH_MAMBA_GGUF` to the 370M file and run the following
from a clean checkout.

```sh
GOEXPERIMENT=simd go test ./nlp -run '^$' -bench '^BenchmarkQuantMambaGenerate/64$' -benchtime=6x -memprofile=mem.prof
go tool pprof -alloc_space -top -cum mem.prof
GOEXPERIMENT=simd go test ./nlp -run '^Test(QuantMambaScanScalarOrder|QuantMambaPrefillState|F32WorkspaceLayers)$'
```

## Batched projections with per-query attention

After [removing unused head projections](#trained-checkpoints),
Pythia still dispatched every layer's projections once per input.
Reuse the ARM64 CPU projection tiles for GPT-NeoX, StarCoder2 and
Falcon. These decoders have different attention head counts, rotary
dimensions, bias rules and residual order. Share embedding lookup,
the decode-order projection fallback, GELU projections and the
attention prefix calculation. Keep each decoder's own ordering.

Append all keys and values in a tile. If the cache now contains
S keys and the tile has R queries, query i can see the first
S − R + i + 1 keys, counting i from zero. Give each worker a
disjoint set of queries and read-only views of these prefixes.
On the final layer only the last query is needed for sampling.
The earlier keys and values must still reach the next decode step.

A single causal matrix attention call changed full score bits
after a 17-token Pythia prompt. Retaining individual attention
calls preserved the existing arithmetic. In a separate comparison
at 64 inputs the median times were 72.29 ms on the parent,
16.27 ms with tiled projections and sequential queries, and
13.99 ms with concurrent queries.

### Pythia 70M Q8_0 results

Use the [trained checkpoint protocol](#trained-checkpoints) on
M2 Pro, Go 1.27.5, SIMD and 12 logical CPUs. Compare `7b3161c44`,
the eight-thread llama.cpp CPU build with BLAS unloaded and the
revision. Run in that order, then reverse, and repeat twice.
Use the same prompt IDs, warm with three inputs and measure
one greedy output after each length below. Median milliseconds
across four monitored processes per version follow.

| Inputs | Parent | Revision | Speedup | llama.cpp |
| --- | --- | --- | --- | --- |
| 1 | 1.739 | 1.687 | 1.03× | 0.789 |
| 2 | 2.913 | 2.256 | 1.29× | 0.797 |
| 4 | 5.072 | 2.535 | 2.00× | 0.865 |
| 8 | 9.369 | 3.364 | 2.78× | 0.980 |
| 16 | 19.833 | 4.750 | 4.18× | 1.298 |
| 31 | 37.350 | 7.454 | 5.01× | 1.961 |
| 32 | 40.146 | 7.274 | 5.52× | 1.880 |
| 33 | 39.468 | 8.625 | 4.58× | 1.883 |
| 64 | 75.171 | 14.160 | 5.31× | 4.441 |
| 128 | 145.672 | 27.030 | 5.39× | 7.396 |
| 256 | 302.239 | 57.639 | 5.24× | 12.865 |
| 512 | 644.605 | 133.033 | 4.85× | 33.207 |

The one-input control bypasses batching. Both GoAI revisions
agreed on all timed tokens. llama.cpp led every timing and
selected a different token at 4, 32 and 33 inputs. Compare
four greedy score vectors after 1, 5, 17, 31, 32, 33, 65,
129 and 257 inputs. All 36 matched the parent byte for byte.

In the five-input fixture benchmark, Falcon improved 1.29×,
GPT-NeoX 1.62× and StarCoder2 1.48×. Mamba, which already
used batched projections, measured 1.00×. Run parent, revision,
revision and parent with three 500-iteration samples per process.

### Regression checks

The synthetic fixtures compare the complete scores of three
sampling decisions with serial decoding at six lengths for
each of Q8_0 and Q4_0. The latter exercises the projection
fallback. The trained test also compares every key and value
after uneven tiles and a continuation step. Both pure Go and
SIMD runs passed on ARM64.

```sh
export GOAI_BENCH_PYTHIA_GGUF=/path/to/pythia-70m.Q8_0.gguf
GOEXPERIMENT=simd go test ./nlp -run 'TestQuantGPTNeoXPrefillState|TestQuantAttentionPromptTiles|TestDecodeAttentionRowPrefixes' -count=1
GOEXPERIMENT=simd go test ./nlp -run '^$' -bench 'BenchmarkQuantGenerateStepPrefill/.*(StarCoder2|GPTNeoX|Falcon|Mamba)$' -benchtime=500x -count=3
```

## Prompt workspace and rotary angle reuse

At 512 inputs the [Pythia decoder](#pythia-70m-q8_0-results)
allocated about 287 MB per request, including intermediate
projections, partial rotary transformations and repeated
cache growth. A request can reuse the same storage across both
layers and tiles once all workers for the current layer return.

The ARM64 CPU path shares one private allocator across the prompt
tiles of GPT-NeoX, StarCoder2, Falcon and Mamba. Keep the residual
in ordinary storage. Allocate keys and values separately before
the first append so the cache cannot inherit a temporary device.
Reserve the prompt length and at most one more tile of continuation.
A single-token step uses the ordinary context. The tests overwrite
the scratch blocks after append and check the cache again.

For full and partial split-half rotary embeddings, compute one
angle table per tile. Rotate the private query and key buffers
in place and leave any pass-through channels alone. This removes
the reshape, slice and concatenate sequence on the private path.
The ordinary operator graph still handles recorded calls.

### Allocation and latency measurements

Repeat the Pythia 70M Q8_0 protocol on M2 Pro with Go 1.27.5,
SIMD and twelve logical CPUs. Compare `348d54354`, a workspace
prototype that retained the old rotations and the revision.
Run in that order and then in reverse, twice. Read
`runtime.MemStats.TotalAlloc` immediately outside the timing
interval for each Generate call. The table shows medians across
four monitored processes per version. MB measures cumulative
allocation traffic. It does not measure peak memory.

| Inputs | Parent ms | Prototype ms | Revision ms | Parent MB | Revision MB |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.702 | 1.816 | 1.788 | 0.967 | 0.959 |
| 8 | 3.251 | 3.470 | 2.860 | 4.162 | 1.020 |
| 32 | 7.721 | 6.969 | 6.417 | 15.683 | 3.307 |
| 64 | 14.975 | 13.739 | 12.608 | 29.587 | 4.595 |
| 128 | 28.788 | 29.183 | 25.600 | 62.257 | 7.318 |
| 256 | 57.511 | 64.546 | 54.683 | 132.341 | 15.940 |
| 512 | 131.560 | 141.005 | 128.419 | 287.489 | 46.589 |

The workspace alone reduced allocation traffic to 104.07 MB at
512 inputs but was slower than the parent. Shared rotations cut
another 57.48 MB. Overall latency barely moved at 512 inputs and
the single-input control ran 5% slower. The earlier llama.cpp CPU
control still leads. A six-output Q8_0 tile and smaller causal
attention calls showed no consistent latency advantage and were
discarded.

In the five-input fixture benchmark, median throughput improved
1.45× on GPT-NeoX, 1.14× on Falcon and StarCoder2, and 1.01× on
Mamba. All 36 trained Pythia score vectors matched the parent.
Repeat the [regression checks](#regression-checks) with both
checkpoint paths set and run the following.

```sh
export GOAI_BENCH_PYTHIA_GGUF=/path/to/pythia-70m.Q8_0.gguf
export GOAI_BENCH_MAMBA_GGUF=/path/to/mamba-370m-hf.Q8_0.gguf
GOEXPERIMENT=simd go test ./nlp -run 'TestQuantGPTNeoXPrefillState|TestQuantMambaPrefillState|TestPromptCacheSurvivesWorkspaceReuse|TestPromptRotaryMatchesCPU' -count=1
```

## Q8_0 prefill with FP32 AMX panels

On supported Apple Silicon, the SIMD CPU backend can use the
existing float32 AMX panel kernel for Q8_0 projections with at
least 16 input rows. The kernel checks the hardware, matrix
size and 32-column alignment. The GGUF decoder widens Q8_0
weights into temporary float32 panels. Activations stay in
float32. The order of accumulation can change scores and tokens.
This applies to eligible CPU dispatch with `GOEXPERIMENT=simd`
and to `gguf.QMatMulF32`. The ordinary `gguf.QMatMul` and
the single-row and decode-order interfaces are unchanged.

Two experiments motivated that choice. The
[ggml CPU type table](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/ggml-cpu.c)
pairs Q8_0 weights with Q8_0 activations. An integer prototype
changed 6 of 48 teacher-forced top choices on Pythia 70M and
1 of 48 on Mamba 370M. A second prototype reproduced all 16
floating-point partial sums of the NEON kernel with separate
AMX products. It preserved the sampled scores but was slower.
Neither prototype shipped.

### Qwen3 0.6B CPU timing

Use Go 1.27.5, M2 Pro, SIMD, 12 logical CPUs and
`Qwen3-0.6B-Q8_0.gguf`. Follow the
[Pythia timing protocol](#pythia-70m-q8_0-results), substituting
`665c07f66` as parent. The two GoAI runs use QuantLlama.Generate
on the CPU backend. Run parent, llama.cpp without BLAS, revision
and then reverse, twice. Run a second control with BLAS loaded
in four separate processes. Both llama.cpp controls use eight
CPU threads and no GPU offload. Report median milliseconds to
one greedy output after warming each process with three tokens.

| Inputs | Parent | Revision | llama.cpp with BLAS | llama.cpp without BLAS |
| --- | --- | --- | --- | --- |
| 1 | 16.37 | 17.88 | 7.43 | 7.18 |
| 2 | 51.43 | 55.39 | 8.48 | 8.14 |
| 8 | 73.39 | 68.77 | 10.75 | 11.11 |
| 16 | 70.34 | 56.22 | 16.84 | 18.74 |
| 31 | 105.47 | 74.18 | 33.69 | 31.81 |
| 32 | 98.20 | 64.98 | 29.16 | 29.01 |
| 33 | 118.96 | 78.28 | 26.70 | 32.59 |
| 64 | 178.80 | 110.24 | 56.51 | 68.09 |
| 128 | 266.21 | 141.44 | 101.46 | 124.70 |
| 256 | 456.19 | 258.09 | 248.46 | 307.81 |
| 512 | 876.27 | 499.25 | 673.38 | 810.37 |

At 512 inputs the revision led the faster control by 1.35×.
Two additional BLAS runs per thread count averaged 923, 828
and 790 ms at six, ten and twelve threads. llama.cpp led at
256 inputs and below. One and two inputs were slower in the
revision despite bypassing this change. Treat differences below
16 inputs as run variation. At 32 inputs the two GoAI builds
selected token 220 and llama.cpp selected 271.

### Numerical checks

Compare all-position Forward scores on Pythia 70M and Mamba
370M Q8_0 for 8, 16, 31, 32, 64 and 128 inputs. The top choice
agreed at all 558 positions across the two models. The maximum
relative L2 error over the full matrices was below 0.000004.
On Qwen3, all 36 greedy choices in the prior score protocol
agreed with the parent. Use the same twelve prompts as the
[IQ4_XS quality check](perf-notes-omlx.md#separate-arithmetic-and-quality-checks)
and repeat with one to four copies of an instruction
prepended so that even short examples trigger the new path.
All 96 top choices agreed. The mean KL divergence from parent
to revision was about 4.8e-12 nats. These screens do not
establish quality parity on longer generations.

Compare 512 × 512, 3072 × 1024 and 1024 × 3072 projections
at 16, 32, 64 and 128 rows. Median speedups ranged from 1.18×
to 2.22×. The tests also exercise nonzero storage offsets, an
incomplete column tile, truncated weights and nonfinite fallback.

```sh
GOEXPERIMENT=simd go test ./format/gguf ./backend/cpu -run '^Test(KQuantAMXF32Prefill|Q8AMXPromptDispatch)$' -count=1
GOEXPERIMENT=simd go test ./backend/cpu -run '^$' -bench '^BenchmarkQ8AMXPrompt$' -benchtime=100ms -count=3
```

## Short Q8_0 prompts on ARM64

The [AMX dispatch](#q8_0-prefill-with-fp32-amx-panels) starts
at 16 inputs. Below that crossover the SIMD CPU backend on
macOS can use the ARM64 decode-order kernel for two through
fifteen rows. This changes accumulation order relative to the
older general multi-row fallback. Single-token projections and
the AMX route are unchanged.

First route short prompts to the existing four-row kernel.
Measure every length in the interval. Seven inputs took longer
than eight because the three remaining rows unpacked each weight
three times. In the revised kernel, two rows share one unpack.
For three rows the last lane reads the third row again. Store
only the three valid results. A single leftover row still uses
the existing single-row kernel. This tail handling also applies
to other users of `QMatMulDecodeRows` on ARM64.

Use the [Qwen3 timing protocol](#qwen3-06b-cpu-timing) on M2 Pro,
Go 1.27.5, SIMD and Qwen3 0.6B Q8_0. Run parent `366fc4bd1`,
dispatch-only prototype, eight-thread llama.cpp with BLAS and
revision, then reverse. Repeat twice, discarding runs overlapping
active tests or builds. Sweep 1 through 17 and 32 inputs.
Selected medians in milliseconds to one greedy token follow.

| Inputs | Parent | Dispatch only | Revision | llama.cpp | Speedup over parent |
| --- | --- | --- | --- | --- | --- |
| 1 | 15.43 | 15.28 | 15.14 | 7.24 | 1.02× |
| 2 | 51.69 | 23.12 | 18.76 | 8.14 | 2.76× |
| 3 | 66.39 | 28.57 | 21.83 | 9.30 | 3.04× |
| 4 | 51.36 | 24.42 | 24.10 | 8.25 | 2.13× |
| 5 | 59.44 | 29.65 | 29.47 | 9.21 | 2.02× |
| 6 | 65.87 | 37.81 | 33.19 | 10.34 | 1.98× |
| 7 | 64.84 | 46.52 | 39.72 | 12.12 | 1.63× |
| 8 | 65.68 | 38.17 | 38.72 | 11.68 | 1.70× |
| 11 | 75.74 | 58.10 | 52.07 | 13.90 | 1.45× |
| 15 | 81.44 | 66.28 | 60.34 | 16.09 | 1.35× |
| 16 | 53.88 | 53.03 | 52.84 | 15.27 | 1.02× |
| 32 | 61.01 | 60.45 | 61.04 | 25.52 | 1.00× |

The three-row tail improved 1.31× at three inputs and 1.17×
at seven over routing alone. Seven inputs still took slightly
longer than eight. llama.cpp led every measured length and
selected a different token at 10 and 32 inputs.

Hash the full sampler vectors for four greedy outputs after
1, 2, 3, 4, 5, 7, 8, 12, 15, 16 and 17 prompt tokens. All 44
vectors matched between the dispatch-only and final builds.
The parent matched all 44 token selections, with some score
changes. A second check used four known continuation tokens
after each prompt length from 2 through 15 on multilingual,
code and prose inputs. All 56 top choices matched the parent.
Mean KL divergence was 1.52e-12 nats. These checks cover a
small sample of possible continuations.

Run the Q8_0 projection tests on nonzero-offset views, uneven
output widths, truncated buffers, nonfinite tails and sentinels
outside the input view. Repeat the trained CPU state comparisons
on Pythia 70M, Mamba 370M and Qwen3.5 2B.

```sh
GOEXPERIMENT=simd go test -race -cpu=1,4 ./format/gguf ./backend/cpu -run 'TestQMatMulDecodeRows|TestQ8DecodeRowsTailBounds|TestQ8AMXPromptDispatch'
CGO_ENABLED=0 go test ./format/gguf -run 'TestQMatMulDecodeRows|TestQ8DecodeRowsTailBounds'
```

## Sharing Q8_0 projection dispatches

Qwen3 computes three attention projections from one normalized
input. The SwiGLU gate and up projections also share their input.
A CPU profile of 32-token replies showed substantial worker wait
and wakeup activity. Test the cost of barriers by scheduling the
combined width once, leaving each individual dot product intact.

On macOS ARM64 SIMD builds, partition the sum of the output
widths into disjoint ranges. Intersect each range with the
interval for each matrix. This works even for unequal widths
and chunks spanning two matrices. Each worker reads the original
weight bytes. There is no concatenated weight copy. The native
path covers Q8_0 groups of 1–15 input rows. Recording, routing
overrides and unsupported groups keep ordinary dispatch.
Caller-owned outputs must be independent of each other and the
inputs. Nonfinite outputs cause a fallback.

### Worker cost and end-to-end checks

For one 1024-wide input with 2048, 1024 and 1024 output channels,
the median of three 150 ms samples fell from 121.54 to 78.00 µs.
For two 3072-channel projections it fell from 126.85 to 105.13 µs.
The same tests with three and eight input rows also improved.
Replacing the scheduler itself slowed Qwen3 and Pythia in a
separate screen. Direct hardware scale conversion and pairing
wide weight rows showed no consistent advantage.

Repeat the [short Q8_0 protocol](#short-q8_0-prompts-on-arm64)
on M2 Pro, Go 1.27.5, SIMD with 12 logical CPUs and Qwen3
0.6B Q8_0. Run parent `bd9f45cdd`, eight-thread llama.cpp CPU
with BLAS and revision, then reverse, three times. Discard
samples overlapping active tests or builds. Selected medians
in milliseconds from six processes per implementation follow.

| Inputs | Outputs | Parent | Revision | llama.cpp |
| --- | --- | --- | --- | --- |
| 1 | 1 | 15.08 | 13.37 | 7.24 |
| 2 | 1 | 19.08 | 16.18 | 8.28 |
| 4 | 1 | 24.54 | 21.70 | 8.20 |
| 7 | 1 | 42.70 | 35.61 | 11.46 |
| 8 | 1 | 40.53 | 36.73 | 10.48 |
| 15 | 1 | 60.34 | 53.70 | 16.07 |
| 16 | 1 | 53.66 | 53.23 | 15.23 |
| 17 | 1 | 52.86 | 53.85 | 16.36 |
| 32 | 1 | 61.55 | 60.68 | 25.49 |
| 1 | 4 | 58.69 | 51.66 | 27.48 |
| 1 | 16 | 237.87 | 210.86 | 113.27 |
| 1 | 32 | 482.23 | 432.72 | 223.62 |

For the last three rows run a separate sequence with one input
and 1, 4, 16 and 32 greedy outputs. The GoAI harness warms with
three inputs and one output. The reference warms with one input
and three outputs. Both GoAI versions agreed on every generated
token and all 44 full score vectors from the short prompt check.
The 17-input control was 1.9% slower. llama.cpp led throughout,
but differed on the 10- and 32-input greedy choices and on the
last token of the 16- and 32-output trials.

```sh
GOEXPERIMENT=simd go test ./format/gguf -run '^TestQ8Group' -bench '^BenchmarkQ8Group' -benchtime=150ms -count=3
GOEXPERIMENT=simd go test -race -cpu=1,4 ./format/gguf ./nn -run '^TestQ8Group'
```
