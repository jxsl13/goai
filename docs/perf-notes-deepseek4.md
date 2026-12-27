# DeepSeek-V4: CPU reference and bytes per token

`nlp.QuantDeepSeekV4` decodes DeepSeek-V4 (`deepseek4`) on the CPU. It is the
reference for a later GPU decoder (#2322). gollama serves it with `-ngl 0`.
Metal, Vulkan and CUDA do not run the model yet.

## What differs from DeepSeek-V2

- Four residual streams replace the single one. Hyper-connections join them
  before each block part and mix them after it.
- All heads share one key per position, which is also the value.
- Every layer reads a window of 128 positions. Most layers also read
  compressed blocks: one key per 4 positions, of which a small indexer picks
  the best 512, or one key per 128 positions, all of which are read.
- The first three layers select experts by token ID from a table. The router
  still computes their weights.

## Comparison with llama.cpp

`internal/testutil.EncodeDeepSeekV4GGUF` writes a small checkpoint with five
layers that covers all three attention forms, the token table and the clamped
experts. Heads are 512 channels wide as in the real model. llama-server
b13171 and GoAI read the same file and token IDs. We compared 12 greedy tokens
and the log probabilities of all 64 tokens after the prompt.

| Weights | llama.cpp run | Prompts of 3 to 300 tokens | Largest difference |
|---|---|---:|---:|
| F32 | CPU, F32 KV, no flash attention | 13 of 13 equal | below 0.0001 |
| Q8_0, BF16, MXFP4 | CPU, repacked weights | 10 of 13 equal | 0.57 |
| Q8_0, BF16, MXFP4 | CPU, `--no-repack` | 6 of 13 equal | 0.88 |

llama.cpp also quantizes the activations for quantized weights, so its own two
runs differ from each other as well. The test therefore uses the F32 file.

Two details matter when repeating this:

- `-ngl 0` alone still sends large prompts to Metal. `--device none` does not.
- With few indexer heads, several blocks score exactly zero, because negative
  matches count as zero. llama.cpp's choice between equal scores is arbitrary.
  With 4 indexer heads this changed the output, with 16 it never occurred.
  The real model has 64.

The loader also accepts the headers of a real DeepSeek-V4-Flash file, with all
1,328 tensors. The smaller full checkpoint below has 83 GB and the test machine has 32 GiB.
The CPU measurements below use a four-layer extract of trained weights.

## Bytes per token

Counted from the headers of two DeepSeek-V4-Flash files (43 layers, 256
experts per layer, of which a token uses 6). Sizes are in GB.

| Weights | UD-IQ1_S | UD-Q8_K_XL |
|---|---:|---:|
| Routed experts, all | 75.55 | 147.17 |
| Routed experts, read per token | 1.77 | 3.45 |
| Attention projections | 4.82 | 9.20 |
| Shared experts | 0.80 | 2.16 |
| Compressors and indexer | 0.54 | 0.98 |
| Hyper-connections | 0.14 | 0.14 |
| Output | 0.30 | 1.06 |
| Routers, tables and norms | 0.10 | 0.10 |
| **Read per token** | **8.46** | **17.08** |

The attention projections, not the experts, are the largest part. The query
and output projections of each layer are low rank, but most of them stay in Q8_0 even in
the smaller file.

At 200 GB/s, the nominal bandwidth of an M2 Pro, the smaller file is limited
to 24 tokens per second, if all weights are in memory. They are not on this
machine, so experts would have to come from the SSD. A GPU decoder should be
measured against this limit on a machine with at least 96 GiB.

## Wide Q8_0 prefill on M2 Pro

The CPUQ8K backend used its exact ARM64 kernel only up to 128 outputs.
Wider Q8_0 attention projections fell back to a separate GGUF call per
prompt token. On M2 Pro, strict batches of 4–32 rows can decode each
weight once per four inputs while retaining each input's single-row
accumulation order. Before the native worker team exists, Go workers
divide the output columns. Each worker advances by the full output
width between rows. After the first resident projection, both performance
clusters can work on a wide projection.

A prototype using ordinary batched GGUF matrix products for Q8_0 and
the IQ expert formats changed final logits. Another prototype kept
single-row IQ dot products and shared only the scheduling. The latter
matched but made little difference. Both were discarded.

On Go 1.27.5, compare against d311ba4bc on the Apple M2 Pro. Run

```sh
go test ./backend/cpuq8k -run '^TestQ8ExactProjection$' -bench '^BenchmarkQ8WideProjection$' -cpu 8 -count 4 -benchtime 250ms
```

For 4096 outputs and 1024 inputs, median projection time at 32 rows
fell from 3245 to 896 µs. At four rows it fell from 418 to 238 µs.

For the model comparison, open the first four trained layers of
DeepSeek-V4-Flash UD-IQ1_S in each process. Use six launch pairs,
alternating which build runs first. Start a new decode state per prompt.
Use token (97 + 311 × i) modulo 32000 starting at i = 0, in chunks of
32 as in Generate. Time through the final prompt logits. After each
prompt feed four fixed tokens 97 through 100. Hash all five full
vocabulary rows as little-endian FP32 after checking finiteness.

| Prompt in launch order | Parent median ms | Revised median ms |
|---|---:|---:|
| 32, first use | 1008.96 | 867.21 |
| 4 | 121.45 | 99.24 |
| 7 | 209.38 | 175.09 |
| 32, warm | 895.46 | 735.05 |
| 129 | 3604.29 | 3039.94 |

All 30 paired prompt comparisons matched exactly. The last case crosses
the 128-token compression boundary with a single-token tail. Single-token
decode still takes the existing path. These timings apply to the CPU
extract only. The full model and GPU decoder remain unverified.

For a held-out HTTP check use `gollama -ngl 0 -np 1 -c 1024 --no-mmproj
--spec-type none` on the same extract. Run four alternating launch pairs.
In each process send 16, 64 and 33 prompt tokens to `/completion` in
that order, using (131 × i + 212) modulo 30000 and eight greedy outputs
with EOS ignored. All 24 responses matched their corresponding token IDs.
Median request times fell from 754 to 687 ms, 2096 to 1806 ms and
1189 to 1024 ms respectively. These include the eight output tokens.
