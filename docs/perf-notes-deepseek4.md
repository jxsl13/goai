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
1,328 tensors. We did not run the real weights: the smaller of the two files below has 83 GB,
and the test machine has 32 GiB.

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
