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
| IQ4_XS | 32 rows | FP32 matrix tiles on eligible shapes, otherwise cooperative or scalar FP32 |
| IQ4_NL, Q2_K, Q3_K, Q4_1 | 32 rows | exact single-precision kernels |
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

## IQ4_XS FP32 batches on M2 Pro

Compare `e2f780cc9` with Qwen3.5-9B-IQ4_XS.gguf, 19 GPU cores,
32 GiB and Go 1.27.5. At 32 input tokens the scheduler reserves
one for sampling. The remaining 31 rows used a separate SIMD
reduction for every token and output, repeatedly decoding the same
weights. At 33 inputs the remaining 32 rows already used half
matrix tiles. Measure either side of this abrupt latency change,
then repeat at offsets of 512 and 1024 tokens.

A first trial sharing each nonlinear weight between two scalar
accumulators reduced median GPU time for 16 × 4096 × 12288 from
4818 to 3210 µs. It still changed low bits. Instead, use FP32
SIMD-group matrices for both the operands and accumulation. Each
lane decodes a pair of adjacent IQ4_XS codes. Reuse the two weights
across up to four eight-token tiles and the activations across two
eight-output fragments. Keep the 136-byte file blocks. No new
activation pack or expanded weight buffer is needed.

Sweep one to four token tiles and one or two output fragments.
Rotate the dispatch order over five rounds after a warmup. At 16
rows with 4096 inputs and 12288 outputs, two tiles and two fragments
took 467 µs versus 4817 µs on the original path. With 512 outputs
and 2048 inputs, two rows took 53 µs even on a single fragment
versus 26 µs originally. Use one fragment and one tile for narrow
outputs starting at eight rows. Use two fragments from 4096 outputs
and two rows. Require cooperative dispatch, at least 2048 inputs
divisible by 256, at least 512 outputs divisible by 32 and a
four-byte aligned weight offset. Keep the old dispatch at one row,
from 32 rows, and when pipeline creation fails.

### Serving measurements

Use the [dense prompt inputs](perf-notes-omlx.md#find-the-crossover)
from the Qwen3.5-9B-4bit tokenizer. Repeat each ID array eight times
before truncating. Use the first two histories in ascending and
descending length order respectively. Warm with the third at 7, 17,
25, 32 and 33 tokens. Serve eight greedy outputs, no projector,
one slot, 4096 context, calibration, speculation and prompt reuse
off. Require zero cached tokens and exact counts. Launch parent,
revision, revision, parent. All launches began with three 0% GPU
samples. Measure from send until first nonempty text. Each median
in ms covers four requests per build.

| Inputs | Parent | Revision |
| ---: | ---: | ---: |
| 3 | 113 | 72 |
| 5 | 187 | 73 |
| 9 | 336 | 74 |
| 10 | 374 | 96 |
| 16 | 600 | 97 |
| 17 | 638 | 98 |
| 21 | 788 | 120 |
| 24 | 900 | 121 |
| 25 | 938 | 121 |
| 26 | 977 | 144 |
| 32 | 1210 | 146 |
| 33 | 128 | 127 |
| 64 | 206 | 205 |
| 265 | 790 | 791 |
| 513 | 1709 | 1698 |
| 521 | 2006 | 1748 |
| 529 | 2311 | 1771 |
| 537 | 2613 | 1793 |
| 544 | 2874 | 1819 |
| 545 | 1806 | 1805 |
| 1049 | 4269 | 3445 |

All 84 paired response digests matched. Every one of the 64 pairs
with an eligible final chunk improved first output. At 544 inputs
the cache tail has 31 rows. Adding one token switches the tail to
the existing 32-row kernel. These gains depend on the remainder.

### Distribution and chat checks

Use the [natural-language prompts](perf-notes-omlx.md#natural-language-chat-control)
in the same order with 16 greedy outputs. Both servers chose one
slot. The parent disabled speculation and the revision selected
automatic speculation. Across 24 paired chats with 16–20 inputs,
median first text fell from 676 to 120 ms and last text from
1096 to 540 ms. Every first response improved. All digests matched
and each prompt had zero cached tokens. Use the fixed comparison
above to isolate the kernel.

FP32 matrix instructions change the reduction order. Compare
independently compiled builds with a one-slot paged F16 decoder
and 4096 context. Use the three token arrays at offsets 0 and 37
for lengths 2 through 33, plus 513, 515, 521, 529, 537, 544, 545
and 1049 inputs at offset zero on the repeated report. Process
cache rows in chunks of 512, then score the final input token.
Force 271, 16 and 13 as the next three tokens. Compare the four
complete vocabulary vectors for each of the 200 prompts with
[mlx_report.compare](../internal/benchcompare/mlx_report.py).
All 800 greedy winners matched the parent. Minimum cosine was
0.99999903 and maximum total variation was 0.0002912. Only 56
rows were byte-identical. Check CPU accuracy independently with
`go test ./backend/metal -run '^TestIQ4XS(Batch|ShortPrefill)$' -count=1`.
The batch test exercises a nonzero offset, dispatch boundaries,
ragged output fallback, a guard row and unrounded inputs against
a float64 dot product.

### Concurrent IQ4_XS requests

Use the fixed server settings with eight slots, 2048 context and
16 outputs. Prepend token 1000 plus the client index to the first
16 report IDs. Warm with one request, then release 2, 4 and 8 clients
from a barrier and repeat in reverse. Launch parent, revision,
revision, parent. Measure from earliest send to the last text event
in the batch. Across four batches per width, median completion
went from 1574 to 980 ms at two clients, 3430 to 1134 ms at four
and 6183 to 1453 ms at eight. All 56 paired response hashes matched.
These are whole-request timings, including both prefill and decode.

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
