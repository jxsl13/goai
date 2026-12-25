# Quantized prompt batches on Metal

On M2 Pro, a quantized projection with 2 to 255 input rows can take one
of three routes:

- a direct kernel that reads the quantized blocks once per row group;
- the short prefill kernel `quant_prefill`, which decodes the blocks in
  place into 8×8 simdgroup matrices;
- an expansion of the whole weight to binary16 or float32, followed by a
  dense product.

The expansion writes and rereads two or four bytes per weight. A mapped
weight has no expansion cache, so it pays for the expansion on every call.
In December 2026, the in-place route was extended to every common GGUF
format that still expanded in this range (#2363).

## Routes after the change

Batches of `N ≥ 512` outputs and `K % 256 == 0` inputs, below the
256-row split (512 with projection scratch):

| Format | In place from | Below that |
|---|---:|---|
| Q4_K, Q6_K (mapped) | 2 rows | — |
| Q4_K, Q6_K (uploaded, weight cache off) | 32 rows | exact single-precision kernels |
| Q4_K, Q6_K (uploaded, weight cache on) | — | cached binary16 expansion |
| MLX 4-bit | 2 rows | — |
| IQ4_XS, IQ4_NL, Q2_K, Q3_K, Q4_1 | 32 rows | exact single-precision kernels |
| IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S | 32 rows | exact single-precision kernels |
| Q5_K | 65 rows | binary16 matrix kernel (3–64), exact (2) |
| Q5_0, Q5_1 | 8 rows | exact kernels |
| Q4_0 | 121 rows | binary16 matrix kernel |
| Q8_0 | — | binary16 matrix kernel, then the float32 prefill kernel above 64 rows |

Formats whose small batches ran on an exact single-precision kernel keep
it below 32 rows. Moving those rows onto the binary16 tiles changed results
that `TestMappedDecodeProjection` compares with the CPU. Q5_0, Q5_1 and
Q4_0 already rounded through binary16 where they now decode in place.
Q8_0 keeps float32 above 64 rows because DeepSeek-V2-Lite needs it for
finite logits.

## Leaf times

Best of 7 recordings of 10 projections each, K4096 N12288, idle M2 Pro,
weight cache off. Base and new binaries were run interleaved, twice. The
two rounds agreed within 1%.

| Format | Rows | Before | After | PR |
|---|---:|---:|---:|---|
| IQ4_NL | 128 | 4.78 ms | 2.32 ms | #2511 |
| Q2_K | 128 | 4.76 ms | 2.34 ms | #2512 |
| Q3_K | 128 | 4.77 ms | 2.53 ms | #2512 |
| Q4_1 | 128 | 4.76 ms | 2.31 ms | #2513 |
| IQ2_XXS | 128 | 3.41 ms | 2.56 ms | #2514 |
| IQ3_S | 128 | 3.44 ms | 2.64 ms | #2514 |
| IQ1_S | 128 | 3.41 ms | 2.46 ms | #2515 |
| IQ1_M | 128 | 3.41 ms | 2.49 ms | #2515 |
| Q5_K | 128 | 4.72 ms | 2.39 ms | #2518 |
| Q4_K (uploaded) | 100 | 4.11 ms | 1.98 ms | #2520 |
| Q6_K (uploaded) | 48 | 5.93 ms | 0.97 ms | #2520 |
| Q6_K (uploaded) | 24 | 5.64 ms | 2.66 ms | #2521 |
| Q5_0 | 8 | 2.17 ms | 0.30 ms | #2524 |
| Q5_1 | 100 | 4.08 ms | 2.04 ms | #2524 |
| Q4_0 | 200 | 6.25 ms | 3.77 ms | #2525 |

The 24-row Q6_K case still expands to float32. #2521 made that expansion
bit-identical but about twice as fast, by hoisting the chunk, group and
scale out of the per-weight loop.

## Measured and not shipped

Uploaded Q4_K and Q6_K with the weight cache on would also be faster in
place than through the cached binary16 GEMM, and the cache would not need
its second copy of the weights:

| Q4_K, K4096 N12288 | 33 rows | 100 rows | 255 rows |
|---|---:|---:|---:|
| cached binary16 GEMM | 1.50 ms | 2.70 ms | 5.19 ms |
| in place | 0.79 ms | 1.98 ms | 4.71 ms |

Five tests deliberately pin the cached route, and model loads map their
GGUF weights, which already decode in place. The cached route stays.

## Checks

Each format has a case in `TestLowKShortPrefill`, `TestIQGridShortPrefill`,
`TestIQ4XSShortPrefill`, `TestIQ4NLShortPrefill` or
`TestUncachedQ6KShortPrefill`. The case checks the recorded kernel label
for every row count and compares the output with a float64 reference. That
reference uses the rounded weights and activations where the kernel
rounds, and the exact values below the in-place threshold. Every case was
mutation-tested: a dropped bit plane, a fixed bias, a swapped scale or a
wrong offset fails it.

## Reproduce

The leaf timings came from throwaway probes that call
`Recorder.QMatMulResident` with `SetWeightCacheGB(0)`. To repeat one, build
the test binary of each revision with `go test -c ./backend/metal` and run
the probe from both binaries in alternation. Read the GPU's
`Device Utilization %` from `ioreg -r -d 1 -c IOAccelerator` first, and
wait while another process uses the GPU.

## Trimming the last block

A prompt that only needs its final logits runs the last block's projections on
a trailing tile of rows. The tile must take the same route as the full batch,
or the logits round differently. Batches from 256 rows expand the weight, so
formats that decode in place keep 256 rows from 512-row prompts on, and all
rows below that. Q8_0 still keeps 128.
`TestFinalProjectionRowsPreservePrefillAndCache` compares the logits bit for
bit. It needs an M2, so CI does not run the comparison.
