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
| IQ4_XS, IQ4_NL, Q4_1 | 32 rows | FP32 matrix tiles on eligible shapes, otherwise cooperative or scalar FP32 |
| Q2_K, Q3_K | 32 rows | FP32 matrix tiles on eligible shapes, otherwise cooperative or scalar FP32 |
| IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S | 32 rows | FP32 matrix tiles on eligible shapes, otherwise cooperative or scalar FP32 |
| Q5_K | 65 rows | binary16 matrix kernel (3–64), exact (2) |
| Q5_0, Q5_1 | 8 rows | exact kernels |
| Q4_0 | 121 rows | binary16 matrix kernel |
| Q8_0 | — | binary16 matrix kernel, then the float32 prefill kernel above 64 rows |

Formats using single precision for small batches keep that precision
below 32 rows. Moving those rows onto the binary16 tiles changed results
that `TestMappedDecodeProjection` compares with the CPU. Q5_0, Q5_1 and
Q4_0 already rounded through binary16 where they now decode in place.
Q8_0 keeps float32 above 64 rows because DeepSeek-V2-Lite needs it for
finite logits.

## Narrow four-bit projections

At `8bab5f2cb`, seven TinyLlama Q4_1 inputs took longer than
eight. The scheduler reserved the last token at seven inputs.
Six rows on narrow projections used independent weight reads.
Eight inputs went through prefill together and shared the weights.

### Separating dispatch and scheduling

Use the [paired GPU protocol](#choosing-the-minimum-batch) with
the packed blocks from `TestFourBitBatch`, zero activations and
two through seven rows. Compare cooperative reduction with FP32
matrix tiles. Sweep each of IQ4_XS, IQ4_NL and Q4_1 twice.

| Input widths | Output widths |
| --- | --- |
| 2048, 4096, 5632 | 512, 768, 1024, 1536, 2048, 2560, 3072, 3584, 4064 |
| 2304, 3072, 8192 | 512, 544, 736, 992, 1024, 1056, 1280, 2016, 2048, 2080, 2304, 3072, 4064 |

At 2048 inputs and 512 outputs, two IQ4_XS rows took 55 µs
with cooperative reduction and 87 µs with tiles. At 2048 outputs
seven rows took 268 and 60 µs respectively. Across both sweeps
all 846 cases selected by the final thresholds out of 1188 tested
cleared 1.10×. Existing device, shape and alignment guards apply.

Then compare three server builds on the same weights. In a discovery
run with seven Q4_1 inputs, median first text fell from 32.53 ms
to 14.21 ms with the kernel change alone and 9.65 ms when scoring
the last token during prefill. The unrestricted trial changed a
later top token on both a three-input IQ4_XS prompt and a five-input
Q4_1 prompt. Keeping separate final-token decode removed only
the first difference. Keep the Q4_1 reduction through four rows
on narrow projections and use conservative scheduling minima.

| Format | 512–1023 outputs | 1024–2047 | 2048–4095 | ≥4096 | Fresh Llama inputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| IQ4_XS, IQ4_NL | 5 | 3 | 2 | 2 | 5 |
| Q4_1 | 5 | 5 | 5 | 2 | 6 |

The output columns give minimum physical rows. The last column
gives the minimum prompt length for [combined scoring](#scoring-short-llama-prompts).
The upper bound and tile exclusions stay the same.

### Whole-model validation

Use the [TinyLlama protocol](#four-bit-layout-comparison) on M2 Pro,
Go 1.27.5. Warm each build at 2 through 9, 16, 24, 31 and 32
inputs. Time 2 through 9, 16, 31, 32, 515, 517, 519, 520 and 521.
Compare median ms to first text across four requests per build.
At 519 inputs the scheduler reserves the last token after one
full chunk, so the remaining six prefill rows test the kernel
independently of fresh prompt scoring.

| File | 3 inputs | 5 | 6 | 7 | 8 | 519 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IQ4_NL | 17.27 → 14.84 | 22.81 → 10.38 | 26.15 → 10.68 | 28.87 → 10.87 | 11.0 → 11.02 | 275.91 → 262.98 |
| IQ4_XS | 15.64 → 14.3 | 20.6 → 10.4 | 23.18 → 10.79 | 25.43 → 10.86 | 10.74 → 10.76 | 273.27 → 262.0 |
| Q4_1 | 17.36 → 17.72 | 25.28 → 25.26 | 28.77 → 9.95 | 32.72 → 10.05 | 9.93 → 9.83 | 278.63 → 259.39 |

All 192 GoAI response pairs matched. Repeat the cache checks below
with lengths 3 through 8. All 72 pairs matched text and reused
token counts. GoAI led llama.cpp `bb4caa754` on all three files
at six, seven and eight inputs. llama.cpp still led at 32 inputs.
Only 122 of 192 cross-server text pairs matched, so compare scores
against the parent for numerical checks.

Use independent binaries and the same three TinyLlama token arrays
at offsets 0, 7, 19, 37, 59, 77, 91 and 117 for lengths 2 through
9. Add lengths 514 through 521 on the repeated first array at
offset zero. Compare the first output and three forced steps as
in the [distribution checks](#distribution-and-chat-checks).
Repeat lengths 2 through 9 with the same IDs at offsets 0 and 59
on Qwen3.5-9B IQ4_XS. All 2592 top tokens matched. Minimum cosine
exceeded 0.9999994 and maximum total variation stayed below
0.001633. The reduction order changes low bits.

For a Qwen3.5 serving control, use lengths 2 through 9 and warm
with 3, 5, 7 and 9 inputs. All 32 response pairs matched.
Median first-text latencies stayed within 2% of the parent.

## Scoring short Llama prompts

At `e03bd5fb2`, the scheduler reserved one token for decode on
these mapped Llama projections. An eight-token Q4_1 request left
seven rows for prefill. The narrow projections needed eight to
use the FP32 matrix path. Scoring the final token in the same pass
both reaches that threshold and avoids a second weight read.

Test the opposite transition too. In a discovery build, include
the final token unconditionally on fresh prompts of 2–64 tokens.
Compare complete vocabulary vectors against separate final-token
decode. On Q4_1, 32 inputs crossed into binary16 and changed the
top token at the third scoring step. IQ1_M also changed a top
token with five inputs. At two inputs a separate decode was
faster. Adding a token to a full eight-row tile can consume the
entire saving.

On M2 Pro require mapped 2048-input, 5632-output gates throughout
the decoder. Start at three inputs for Q2_K, Q3_K, IQ2_XS and
IQ3_S gates. This comparison used eight for IQ1_M, Q4_1, IQ4_NL
and IQ4_XS. The [four-bit follow-up](#narrow-four-bit-projections)
lowers the latter three minima.
Use the strictest layer minimum. Stop at 31 inputs and exclude
9, 17 and 25. Restrict this to fresh text prompts with paged F16
KV, no draft, no expanded weight cache and no CPU placement or
adapters. Keep prefix extensions on their existing schedule.

### Measurement

Repeat the [TinyLlama protocol](#four-bit-layout-comparison)
using Go 1.27.5. Warm each process with 3, 5, 7, 9, 12, 17, 25,
32, 33, 40, 48, 56 and 64 tokens. Measure 2 through 10, 12, 16,
17, 18, 21, 24, 25, 26, 31, 32 and 33. Use the same two input
histories in opposite length orders. Request eight greedy outputs
with EOS suppressed, which exercises the scores path. Each cell
shows median milliseconds to first text over four requests.

| Format | 8 inputs | 16 inputs | 24 inputs | 31 inputs |
| --- | ---: | ---: | ---: | ---: |
| IQ1_M | 16.89 → 13.28 | 20.26 → 16.86 | 24.13 → 21.26 | 30.12 → 26.68 |
| IQ2_XS | 17.52 → 14.62 | 21.47 → 18.81 | 25.59 → 23.26 | 31.69 → 29.38 |
| IQ3_S | 19.0 → 15.83 | 22.91 → 19.52 | 27.76 → 24.5 | 33.2 → 30.18 |
| IQ4_NL | 31.59 → 10.82 | 19.65 → 15.41 | 25.16 → 21.79 | 29.94 → 26.31 |
| IQ4_XS | 28.23 → 10.71 | 19.17 → 15.3 | 25.32 → 21.29 | 29.29 → 26.49 |
| Q2_K | 18.16 → 14.67 | 23.34 → 19.75 | 28.65 → 25.78 | 36.07 → 33.01 |
| Q3_K_M | 19.85 → 16.31 | 25.59 → 22.33 | 31.58 → 28.63 | 36.29 → 33.14 |
| Q4_1 | 36.19 → 10.04 | 20.25 → 16.09 | 25.88 → 22.2 | 32.35 → 28.46 |

All 92 measured combinations of format and length that used the
new path improved. All 640 paired responses matched, including
the controls. In the distribution comparison, use lengths 2–33,
40, 48, 56 and 64 at offsets 0 and 37 in the three input histories.
Score the first output and force IDs 271, 16 and 13 as in the
[distribution checks](#distribution-and-chat-checks). Compare the
two schedules on the same weights, starting a fresh sequence each
time. All 6912 top tokens matched. The 2400 fallback vectors were
bit-identical. Across all vectors, maximum total variation was below
0.003105 and minimum cosine exceeded 0.999999.

For cache checks, request one greedy output with normal EOS handling
and caching enabled. At lengths 3, 8, 16, 24 and 31, prepend ID
100 + length to the first history truncated to length minus one.
Repeat the prompt, append the first five IDs from the second history,
then branch from the original prompt with IDs 765, 573 and 994.
All 160 paired responses matched text and cached-token counts.

With the same files and IDs, GoAI had lower median first-text latency
than llama.cpp `bb4caa754` in 100 of 160 cells, including all files
at eight and 16 inputs. At 31 and 32 inputs llama.cpp led on every
file. Only 432 of 640 cross-server responses matched text. Use
this comparison for latency and the parent checks for correctness.

## Short IQ grid batches

On M2 Pro, the IQ1, IQ2 and IQ3 projections below 32 rows
repeated a codebook lookup for each row. Decode each adjacent
pair once per SIMD group and share it across FP32 token tiles.
The existing binary16 path uses the same reader and rounds at
the call site. IQ1 uses a ternary codebook. IQ2 and IQ3 use
signed groups. Bind the compact prefill table for each format
and key the pipeline by both the format and the tile variant.

### Choosing the minimum batch

Compare against `a888b251d` on a 19-core M2 Pro with Go 1.27.5.
For discovery, temporarily force either path before the final
threshold check. Record a pair of projections on the same buffers
in a profiling recorder, alternating which path runs first.
Check both event labels. Discard two pairs and compare median
GPU durations for the next nine pairs. Separate runs at different
GPU clock rates had produced inconsistent ratios.

Use the synthetic grid blocks from `TestIQGridShortPrefill` with
seed 53 and zero activations. Sweep all seven layouts at 2048 and
5632 inputs, 512, 1024, 2048, 4096 and 5632 outputs, and 2, 3, 4,
5, 6, 7, 8, 9, 10, 12, 16, 17, 24, 25 and 31 rows. Choose the
smallest tested row count from which every tested size and format
at that width cleared 1.10×. Require eight rows below 1024 outputs,
five below 2048 and three otherwise. Keep the existing FP32 shape
and device restrictions. IQ1_M needs eight-byte alignment for its
packed scales.

At 2048 inputs, 5632 outputs and 31 rows, median GPU times in
microseconds were as follows.

| Format | Parent | FP32 tiles |
| --- | ---: | ---: |
| IQ1_S | 1856 | 216 |
| IQ1_M | 1842 | 261 |
| IQ2_XXS | 3189 | 261 |
| IQ2_XS | 3602 | 269 |
| IQ2_S | 2317 | 270 |
| IQ3_XXS | 2985 | 274 |
| IQ3_S | 3407 | 278 |

### Full-model checks

Use the [TinyLlama protocol](#four-bit-layout-comparison) with a
nine-token warmup added to cover the one-tile variant. Check the
SHA-256 of each [TinyLlama 1.1B Chat i1 file](https://huggingface.co/mradermacher/TinyLlama-1.1B-Chat-v1.0-i1-GGUF/tree/7e5548ff3cd9e52ff8f3963aa4cb3a882e5ff1c3)
against its LFS metadata. Count the two-dimensional tensor types
with `gguf.OpenRawModel`. The IQ1_M file contains 108 IQ1_M and
22 IQ2_XXS matrices, the IQ2_XS file has 130 IQ2_XS matrices
and the IQ3_S file has 133 IQ3_S matrices. IQ1_S, IQ2_S and
IQ3_XXS have synthetic coverage only in this comparison.

Each latency is the median in milliseconds over four requests per
build. The first two pairs of columns measure time to first text.
The last pair measures time until all eight clients receive their
last text, with 17 input and 16 output tokens per client.

| File | 32 before | 32 after | 544 before | 544 after | Eight before | Eight after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IQ1_M | 162.08 | 30.26 | 386.77 | 254.59 | 897 | 316 |
| IQ2_XS | 260.86 | 32.20 | 485.13 | 256.78 | 1406 | 343 |
| IQ3_S | 273.94 | 33.70 | 498.22 | 258.67 | 1204 | 361 |

Run `go test ./backend/metal -run '^TestIQGridShortPrefill$' -count=1`
for the float64 oracle, dispatch checks and guard rows. In separate
builds all 252 single-client and 168 concurrent response pairs
matched. All 2400 top tokens matched across 200 prompts per file
and four scoring steps per prompt. Matrix reduction changes rounding.
Only 252 full vectors matched bitwise. Minimum cosine exceeded
0.9999996 and maximum total variation was below 0.001087.

GoAI had lower median first-text latency than llama.cpp
`bb4caa754` at 17 inputs on all three files. At 32 inputs llama.cpp
still led at 23.76, 23.85 and 24.88 ms respectively. The two
servers returned identical text for 150 of 252 pairs. Use the
independent reference and parent checks for correctness.

## Single-fragment tiles

At `bd121c0ed` the Q2_K and Q3_K paths made two changes together
at 4096 outputs. They doubled the outputs per SIMD group and began
sharing decoded weights across up to four eight-token tiles.
Separate these choices. From 2048 through 4095 outputs, keep
one eight-output fragment and reuse each decoded pair across
the entire batch of up to 31 rows. Smaller outputs keep separate
groups for each token tile. At 4096 outputs and above, retain
the two-fragment path.

For the discovery sweep, time one recorded projection with 8,
16, 24 and 31 rows. Take the median of seven GPU durations after
one warmup. Compare one and two output fragments sharing all
tiles with one fragment per eight tokens. Also try groups
covering two tiles at a time. At 31 rows and 2048 outputs, the
single-fragment schedule sharing four tiles changed timings in
microseconds as follows.

| Format | Inputs | Separate tiles | Shared tiles |
| --- | ---: | ---: | ---: |
| Q2_K | 2048 | 139 | 102 |
| Q2_K | 5632 | 383 | 275 |
| Q3_K | 2048 | 216 | 126 |
| Q3_K | 5632 | 596 | 340 |

Test unrolling the eight 32-input bands by factors of two, four
and eight. Full unrolling slowed the wide projections. Keep a
factor of two only for the new two- and three-tile cases. A
separate FP32 activation pack also added a dispatch and scratch
storage for little gain. Four-bit trials gave mixed results, so
those layouts keep their original schedules.

Use the [TinyLlama protocol](#four-bit-layout-comparison) on M2 Pro
with Go 1.27.5. Add a nine-input warmup to cover the one-tile
case. These are median milliseconds to first text across four
requests per build. Nine and 33 inputs bracket the affected range.

| Inputs | Q2_K parent | Q2_K revision | Q3_K_M parent | Q3_K_M revision |
| ---: | ---: | ---: | ---: | ---: |
| 9 | 18.83 | 18.36 | 20.16 | 20.30 |
| 10 | 24.19 | 20.89 | 22.98 | 21.84 |
| 17 | 27.59 | 23.36 | 27.03 | 25.70 |
| 25 | 36.25 | 28.82 | 33.80 | 32.32 |
| 32 | 44.54 | 36.28 | 38.74 | 36.81 |
| 33 | 29.28 | 29.30 | 29.23 | 29.02 |
| 544 | 293.91 | 285.13 | 280.40 | 278.87 |

The new schedule passed the float64 and guard checks at 2016,
2048, 4064 and 4096 outputs and on the 5632-input down projection.
For Q2_K, Q3_K_M, IQ4_NL, IQ4_XS and Q4_1 compare the 200
prompt histories and four scoring steps described below using
independently built binaries. All 4000 logit vectors matched
byte for byte. All 280 paired responses in the single-client
and concurrent sweeps matched.

The llama.cpp comparison used build `bb4caa754` and the same
weights. At 17 inputs GoAI led by 1.30 ms on Q2_K and 0.62 ms
on Q3_K_M. At 32 inputs llama.cpp still led with 23.22 and
24.81 ms respectively. Text matched in 104 of 168 cross-server
pairs. These timings do not establish numerical equivalence.

The initial four eight-client bursts on Q3_K_M showed a small
slowdown from 356 to 361 ms until last text. Repeat with ten
bursts per launch in parent, revision, revision, parent order.
The medians over 20 bursts per build were 366 and 363 ms with
all 160 paired responses matching. Treat this as inconclusive
for concurrent performance.

## Q2_K and Q3_K row thresholds

Start at `5331ce1af` with Go 1.27.5 on a 19-core M2 Pro. A 32-token
TinyLlama Q2_K prompt took 674 ms to produce text in a discovery
run. Adding one token cut that to 30 ms. Reserving the sampling
token left 31 independent row reductions in the first case and one
32-row matrix operation in the second.

Share the packed weight reader between the two matrix paths.
Read a pair from a 32-input band, selecting a new scale every
16 inputs. Q2_K subtracts a scaled minimum. Q3_K combines the
low two bits with a separate sign plane and a signed six-bit
scale. Return a float pair and defer rounding to the existing
binary16 caller. This keeps the short path in FP32 without a
second copy of either unpacker.

Profile `QMatMulResident` with one operation per recording and
2048 inputs. Sweep 2, 3, 4, 5, 7, 8, 9, 16, 24 and 31 rows at
512, 1024, 2048, 4096 and 5632 outputs. Use random packed codes,
finite scales and zero activations for timing. Discard one warmup
and take the median of seven GPU durations. The trial forced FP32
tiles even at two rows. Times below are in microseconds.

| Format | Rows | Outputs | Parent | Trial | Selected |
| --- | ---: | ---: | ---: | ---: | --- |
| Q2_K | 2 | 512 | 80 | 100 | Parent |
| Q3_K | 2 | 512 | 32 | 51 | Parent |
| Q2_K | 2 | 5632 | 311 | 169 | Trial |
| Q3_K | 2 | 5632 | 359 | 164 | Trial |
| Q2_K | 31 | 5632 | 7753 | 336 | Trial |
| Q3_K | 31 | 5632 | 8340 | 288 | Trial |

Across those widths, the trial won every measurement from three
rows up. At two rows Q2_K lost at 2048 and 4096 outputs even
though it narrowly won at 1024. Use the contiguous winning range
starting at 5632 for Q2_K and 1024 for Q3_K. Keep the alignment,
device and cooperative dispatch conditions of the four-bit kernel.

Repeat the [TinyLlama protocol](#four-bit-layout-comparison) on
Q2_K and Q3_K_M with the same token IDs. These are whole-model
times to first text in ms, with four requests per build and length.
Q3_K_M mixes projection formats.

| Inputs | Q2_K parent | Q2_K revision | Q3_K_M parent | Q3_K_M revision |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 35.80 | 17.87 | 28.04 | 17.81 |
| 9 | 177.93 | 18.43 | 118.21 | 20.30 |
| 17 | 352.52 | 27.94 | 231.13 | 26.98 |
| 32 | 671.52 | 44.68 | 441.01 | 38.80 |
| 33 | 29.95 | 29.58 | 29.90 | 29.28 |
| 544 | 920.22 | 294.06 | 683.19 | 281.46 |
| 545 | 276.95 | 276.71 | 269.75 | 269.40 |
| 1049 | 1030.48 | 544.25 | 836.59 | 527.53 |

At eight clients the median time to last text dropped from 3433
to 347 ms on Q2_K and 1931 to 359 ms on Q3_K_M. All 168 single
and 112 concurrent response pairs matched across builds.
Run `go test ./backend/metal -run '^TestLowKBatch$' -count=1`
for the float64 oracle, nonzero offsets and guard rows. Across
1600 full vocabulary comparisons the top tokens matched, minimum
cosine exceeded 0.9999989 and maximum total variation was below
0.003873. Only 112 vectors matched bitwise.

Against llama.cpp `bb4caa754` under the same protocol, GoAI
had lower median first-text latency at 9 and 33 inputs on both
files. At 32 inputs llama.cpp still led with 23.17 ms for Q2_K
and 24.65 ms for Q3_K_M. At 1049 inputs on Q3_K_M the medians
were within 0.4 ms. Only 104 of 168 text pairs matched between
servers, so the timing comparison cannot establish correctness.

## Four-bit layout comparison

On the same M2 Pro, compare `bd0a041f3` with the shared FP32 kernel.
IQ4_NL and Q4_1 put the first 16 codes in the low nibbles and the
next 16 in the high nibbles, just like each IQ4_XS group. For every
256 inputs, read eight 18-byte IQ4_NL blocks or eight 20-byte Q4_1
blocks. The former use a nonlinear table, the latter a scale and
minimum. Select the layout when compiling the pipeline and include
it in the cache key. Keep the shape limits below.

Use TinyLlama 1.1B Chat v1.0, Go 1.27.5 and 512-row chunks. Run the
single-slot protocol below with a 2048-token model limit. Tokenize
four copies of `serve_workload.CONTEXT_TEXT` and the first 2500
characters of README.md with llama-tokenize. Warm up on the first
2500 characters of nlp/gpu/batch_prefix.go. Compare median ms to
first text over four requests per build and length. At 544 inputs
the last chunk has 31 rows after reserving one token for sampling.
The 33 and 545 controls use the existing 32-row kernel.

| Inputs | IQ4_NL parent | IQ4_NL revision | Q4_1 parent | Q4_1 revision |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 21.59 | 17.02 | 23.35 | 17.43 |
| 9 | 59.61 | 15.20 | 70.41 | 14.22 |
| 17 | 111.18 | 19.85 | 133.10 | 20.35 |
| 32 | 207.20 | 30.11 | 250.81 | 32.43 |
| 33 | 27.65 | 27.25 | 29.72 | 29.64 |
| 544 | 456.58 | 281.08 | 499.35 | 281.11 |
| 545 | 276.28 | 275.26 | 276.80 | 277.07 |
| 1049 | 672.53 | 535.13 | 702.51 | 533.10 |

Repeat with eight slots, 17 input tokens (a distinct initial ID
per client and 16 common IDs) and 16 greedy outputs. Sweep 2, 4,
8 then 8, 4, 2 simultaneous clients per launch. With eight clients
the median time from first send to last text across four bursts
fell from 1087 to 314 ms for IQ4_NL and 1346 to 319 ms for Q4_1.
All 168 single-client and 112 concurrent text pairs matched.

Run `go test ./backend/metal -run '^TestFourBitBatch$' -count=1`
on M2 Pro. Compare every output with a float64 dot product using
the original weights, verify the dispatch and check a guard row.
Repeat the distribution check below with the three TinyLlama
input arrays and a 2048-token context. Across both formats all
1600 top tokens matched. Minimum cosine exceeded 0.9999998 and
maximum total variation stayed below 0.000893. Only 112 vectors
were bit-identical. FP32 matrix accumulation changes rounding.

As a regression check, feed the same integer arrays to Qwen3.5-9B
IQ4_XS at lengths 3, 8, 9, 10, 16, 17, 18, 24, 25, 26, 32 and 33.
All 144 vectors were bit-identical across builds.

Run llama-server `bb4caa754` twice per file with the same token IDs,
one slot, 2048 context, no prompt cache, flash attention on, 999
requested GPU layers and batch and microbatch limits of 512.
Of the 21 lengths measured per format, GoAI had lower median
first-text latency at 9, 10, 16, 17 and 33 inputs. At 32 inputs
llama.cpp still took only 22.45 and 20.39 ms respectively. The
servers produced identical text in 112 of 168 pairs. Treat this
as a timing comparison. Use the independent float64 and parent
checks above for correctness.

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
outputs starting at eight rows in this trial. See the
[revised thresholds](#narrow-four-bit-projections).
Use two fragments from 4096 outputs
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

## Paired IQ4_XS decode and automatic admission

Compare `89aaa37eb` on the 19-core M2 Pro, Go 1.27.5, with
Qwen3.5-9B-IQ4_XS.gguf. Run automatic calibration with a fresh
cache per launch. In the first control, 512 KV tokens per stream
gave 25.685, 52.879 and 56.381 ms per step at widths one, two and
four. Aggregate throughput was 38.9, 37.8 and 70.9 tokens/s.
The two-stream measurement failed the 1% gain requirement, leaving
the four-stream result unreachable. Both control launches chose
one slot. This also limited how many prompts could be restored.

For two input rows, reuse the packed nonlinear code pairs and scale
across two FP32 accumulators with the single-row shuffle reduction.
The previous FP32 matrix path filled only two of eight input rows.
Use the paired path on M2 Pro for K and N at least 2048, N divisible
by 32, aligned offsets and separate input and output buffers. Retain
the previous fallback. Reductions can differ in low bits. Two
fresh launches measured 36.723 and 36.926 ms at width two and
25.764 and 25.732 ms at width one. Both selected 16 slots under
the original speed policy. A cached one-slot plan can require
recalibration.

Run the [dense occupancy sweep](perf-notes-omlx.md#dense-replay-capacity-at-full-occupancy)
on this GGUF with the same two launch orders and identical prompt
IDs. Also run the paired kernel without the planner change. In the
combined build, the existing dense replay policy can reserve 256 MiB
and borrow another 548 MiB from uncommitted KV at 16 slots. Both
automatic plans kept 262144 tokens per request. An explicit pool
or context disables borrowing.

For an independent comparison, run llama-server `bb4caa754` once
with the same file and requests, 16 slots and 16384 total context
tokens (`-np 16 -c 16384 -ngl 999 -fa on`). All tested prompts fit.
The peer uses a smaller pool. Treat its timings as directional.

Median milliseconds until all 16 clients received text, then until
all finished. Each automatic comparison covers six bursts per stage.
The kernel-only and llama.cpp runs each cover three. Hits count
nonzero cached tokens and may cover only part of the prompt.

| Build | New | Repeat | Extend | Repeat hits | Extension hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 14177 / 14329 | 14173 / 14326 | 15136 / 15289 | 1/96 | 0/96 |
| Kernel only | 13240 / 13665 | 9404 / 9879 | 9710 / 10208 | 15/48 | 15/48 |
| Kernel and replays | 13253 / 13676 | 113 / 754 | 355 / 998 | 96/96 | 96/96 |
| llama.cpp | 14178 / 15818 | 535 / 2214 | 916 / 2595 | 48/48 | 48/48 |

All 408 paired eight-token outputs matched the control. The
kernel-only and llama.cpp runs matched all 204 corresponding
responses each. These short greedy outputs do not establish parity
over longer generations or other quantizations. The warm timing
depends on selecting more slots and restoring the prompts. The
kernel alone cannot retain 16 states in the ordinary 256 MiB budget.

To isolate decode, fix `-np 2 -c 8192 --calibrate off --spec-type none`.
In each launch use one solo request and three pairs, 16 input tokens
and 32 greedy outputs. Reverse launch order for the second pair of
processes. Median time until both requests finished fell from 1803 to
1308 ms across six bursts. The interval from everyone's first text
to completion divided by 31 fell from 54.65 to 38.62 ms. Solo time
to completion was 964 versus 958 ms. All 14 paired texts matched.

Check dispatch, a guard row and float64 reference sums with
`TestFourBitBatch`. Compare both streams with independent scans
across a KV page boundary, then exercise short prompt scoring
and replay on the real file.

```sh
GOAI_TEST_IQ4_XS_QWEN35_9B="$MODEL" go test ./nlp/gpu -run '^TestDenseIQ4XS(PairedDecode|ShortPrompt)$' -count=1 -v
```

## Gemma 3 FP32 projections

The Q4_K_M filename hides the relevant weights. In Gemma 3
1B IT, all 26 query projections and all 52 feed-forward gate
and up projections use Q5_0. The input width is 1152, divisible
by 32 but not 256. Gemma requests FP32 for its attention
projections and for short feed-forward batches through 32 rows.
The old path decoded Q5 blocks separately for each input row.
In a first screen, 32 tokens took 84.7 ms and 48 took 43.2 ms.

### Choose the arithmetic and grid

On M2 Pro, reuse the FP32 matrix path for Q5_0 and Q5_1 when
the caller disallows half operands. Keep the existing paths
for 1–3 rows, more than 1024 rows, fewer than 512 inputs,
fewer than 256 outputs, incompatible strides and in-place
buffers. Eligible inputs and outputs are multiples of 32.
A 32-input block supplies one band. Read the two halves of
the fifth-bit mask separately so a 22-byte Q5_0 block only
needs two-byte alignment within the weight.

Use one eight-row tile per group below 4096 outputs. At and
above 4096 outputs, share each unpack across up to four tiles
and launch additional groups for longer prompts. A four-row
vector implementation preserved the original reduction order
and took 52 ms at 32 tokens. Eight rows took 62 ms and sixteen
took 234 ms in the width sweep. The FP32 matrix version took
26 ms in a separate screen. Allowing that kernel to replace
the regular half path was slower than limiting it to FP32
requests at 512 tokens, 237 versus 223 ms.

### Reproduce the matched comparison

Use Go 1.27.5 cgo SIMD on M2 Pro and the same Gemma 3 1B IT
Q4_K_M file in both engines. Copy the benchmark to parent
`8ea3b923d` for the control. Set `GOAI_BENCH_PREFILL_GGUF`
and `GOAI_TEST_GEMMA3_GGUF` to that file.

```sh
GOEXPERIMENT=simd go test ./backend/metal -run '^TestLegacyQ5FloatBatch$'
GOEXPERIMENT=simd go test ./nlp/gpu -run '^TestGemma3Metal(RealGGUF|BatchWindow)$'
GOEXPERIMENT=simd go test ./nlp/gpu -run '^$' \
  -bench '^BenchmarkMetalMatchedPrefillPrecision$' -benchtime=2x
```

Follow the [matched Metal protocol](perf-notes-omlx.md#matched-metal-prompts)
with [llama.cpp b13908](https://github.com/ggml-org/llama.cpp/releases/tag/b13908).
Use 1280 context positions in both engines. Check the actual
capacity in the log because llama.cpp rounded 1040 up to 1280
in a preliminary run. Verify all 27 layers offloaded. Warm once
per length and average four synchronized timed calls over two
processes per build, reversing engine order for the second pass.

| Prompt tokens | Parent ms | Revised ms | Speedup | llama.cpp ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 7.95 | 9.00 | 0.883× | 8.01 |
| 4 | 15.31 | 10.49 | 1.460× | 10.15 |
| 8 | 23.81 | 10.96 | 2.172× | 10.46 |
| 16 | 49.63 | 21.72 | 2.285× | 15.82 |
| 24 | 67.00 | 23.44 | 2.858× | 21.41 |
| 32 | 83.69 | 27.12 | 3.085× | 21.56 |
| 33 | 43.69 | 39.39 | 1.109× | 31.01 |
| 48 | 43.78 | 36.83 | 1.189× | 30.68 |
| 128 | 82.15 | 63.15 | 1.301× | 51.53 |
| 255 | 150.31 | 111.20 | 1.352× | 96.39 |
| 512 | 303.26 | 223.83 | 1.355× | 183.52 |
| 1024 | 589.53 | 429.70 | 1.372× | 368.63 |

Across the 13 tested lengths from 4 through 32 the median
speedup was 2.19×. Across 12 lengths from 33 through 1024
it was 1.35×. llama.cpp was faster on all 28 cases in this run.
Repeat the short controls in parent, revised, revised, parent
order with 50 timed calls per process. One token took 7.79 ms
before and 7.69 ms after. Two and three tokens were 0.9% and
1.4% slower respectively. All three keep the original dispatch.
At 32 tokens the longer run went from 83.71 to 26.81 ms.

### Check the reduction change

For both formats, compare all outputs against float64 dot
products of decoded weights. Exercise nonzero offsets, an odd
number of blocks per row, guards, partial tiles and fallback
sizes. Check the dispatch labels too. An experimental shader
with a duplicate function constant index silently fell back
to the vector path and was discarded.

Changing the order of FP32 additions can change close decisions.
Use the same fixed input IDs at every length and feed GoAI the
next two IDs after the prompt. Across 84 parent and revised rows,
82 top IDs matched, including all 56 continuation rows. Minimum
cosine was 0.9999626 and maximum softmax total variation was
0.012819. Within each build every replay was byte-identical.
Both changed prompt decisions agreed with llama.cpp. Check the
CPU eager decoder separately for these cases.

| Length | Parent ID | Revised ID | CPU ID | llama.cpp ID |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 208391 | 208391 | 208391 | 123782 |
| 48 | 236743 | 432 | 432 | 432 |
| 255 | 236743 | 108 | 236743 | 108 |

At 48 tokens the parent margin was 0.002981 and the revised
margin was 0.029095. At 255 they were 0.001507 and 0.001378.
The four-token mismatch predates the change. Its total variation
against llama.cpp rose from 0.15354 to 0.154139, above the 0.10
comparison threshold. Against the CPU it was 0.007858. The
revised model matched 27 of 28 llama.cpp top IDs and 9 of 10
CPU checks. Investigate the four-token discrepancy separately.

## Gemma projection grids

On M2 Pro, the 1152 inputs of Gemma 3 1B IT divide into 36
independent Q5_0 blocks. A projection kernel that traverses
eight blocks at a time cannot cover this width. Process pairs of
32-input blocks instead. For wide Q5_0 and Q5_1 projections
with widths divisible by 64 but not 256, pack the activations once
and retain the half result rounding of the previous MPS path.
Between 65 and 128 rows, pad an odd number of eight-row tiles
to an even count for the two groups. Above 512 rows, limit the
input width to 8192 to keep packed storage within 16 MiB.

For FP32 Q5 batches from 128 rows, let groups share weights
across four token tiles even on narrow outputs. For narrow
FP32 Q8_0 products, schedule 16 tokens over eight adjacent
channels per threadgroup. Each thread still computes its
scalar dot product in the original order.

### Separate dispatch from arithmetic

Capture the recorder configured by the model, including its
precision policy. At 512 tokens, the first direct Q5 trial
spent 25.3 ms in Q8_0 across layers. The recorder omitted
26 MPS products, so use synchronized full-model measurements
to compare alternatives. A Q8 matrix implementation retained
the top token but failed the mixed-length window check at
position 32 with cosine 0.9999864 against a 0.99999 minimum.
The new Q8 layout alone preserved all 75 score vectors from
the Q5-only trial byte for byte. The combined build passed
the CPU, contiguous and paged window checks.

Check Q8 outputs against the flat grid using one extra output
channel to force the fallback. For Q5, activate one input
position per row, vary the position, compare every channel
with independently decoded and rounded weights and guard
the suffix. Include odd block-pair counts, incomplete output
groups and 1024 rows.

### Matched runs

Follow the [Gemma FP32 protocol](#reproduce-the-matched-comparison)
using parent `2593ad962`, Go 1.27.5 cgo SIMD and
[llama.cpp b13909](https://github.com/ggml-org/llama.cpp/releases/tag/b13909).
Use the same Gemma 3 1B IT Q4_K_M file, 1280 positions,
identical token IDs, final scores only, and the same host copy
boundary. Run parent, candidate, llama.cpp and the reverse
order. Average four timed calls per engine and length after
one warm-up per process. Copy the benchmark to the parent
for the control.

```sh
GOEXPERIMENT=simd go test ./backend/metal -run '^Test(LegacyQ5BandPairs|NarrowQ8FloatGrid)$'
GOEXPERIMENT=simd go test ./nlp/gpu -run '^TestGemma3Metal(RealGGUF|BatchWindow)$'
GOEXPERIMENT=simd go test ./nlp/gpu -run '^$' \
  -bench '^BenchmarkMetalMatchedPrefillBands$' -benchtime=2x
```

| Tokens | Parent ms | Revised ms | Speedup | llama.cpp ms |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 27.50 | 27.60 | 0.996× | 21.19 |
| 33 | 39.12 | 31.90 | 1.226× | 30.71 |
| 48 | 36.40 | 31.03 | 1.173× | 30.65 |
| 65 | 55.96 | 44.22 | 1.265× | 40.98 |
| 80 | 59.13 | 44.79 | 1.320× | 40.86 |
| 128 | 62.48 | 56.01 | 1.115× | 51.40 |
| 129 | 79.37 | 62.90 | 1.262× | 60.89 |
| 255 | 110.56 | 95.87 | 1.153× | 96.56 |
| 256 | 108.88 | 94.83 | 1.148× | 94.69 |
| 512 | 223.61 | 195.08 | 1.146× | 183.03 |
| 1024 | 430.34 | 377.73 | 1.139× | 367.89 |

All 24 tested lengths from 33 to 1024 improved over the parent.
Median speedup was 1.151×. The 32-token control was 0.4% slower.
Across the 24 lengths, median latency was about 5% above llama.cpp
by paired ratio. The small lead at 255 tokens was under 1%.

The 25 final rows and 50 fixed continuation rows kept the
parent top ID, with minimum cosine 0.9999739 and maximum
softmax total variation 0.020053. All 25 prompt top IDs
agreed with llama.cpp. Check unseen text separately. Use the
first 8192 bytes of the parent README, `docs/benchmarking.md`
and `nlp/gpu/decoder.go`, tokenized by llama.cpp with
`--no-bos --no-parse-special`. Test prefixes of 48, 65, 129,
255 and 512 tokens plus two fixed continuations in GoAI.
All 45 GoAI top IDs matched the parent. All 15 prompt top IDs
matched llama.cpp. These results do not cover the previously
reported four-token discrepancy.

## Short FP32 K-quant grids

On M2 Pro, the ninth token moved strict Q4_K and Q6_K
projections off the eight-row matrix kernel. Test three
alternatives on Gemma 3 1B IT. Stage weights in threadgroup
memory, compute several token tiles in one SIMD group, or
pack the prompt once and schedule independent groups of
eight rows. At 16 tokens, the first two screens took 19.0
and 15.3 ms. Independent groups took 14.7 ms. Including
the shorter attention projection reduced this to 13.4 ms.

For 9–32 rows and at least 1024 inputs and outputs, use
the second grid dimension for eight-row tiles when the caller
requires FP32. Keep single-tile and multi-tile pipelines separate.
Compare all output elements with float64 dot products of decoded
weights, alternating the two routes in the same process. Include
a ragged final output group and guard the storage after the last row.

### Matched latency

Repeat the [Gemma FP32 protocol](#reproduce-the-matched-comparison)
on Go 1.27.5 cgo SIMD with parent `5ab9db8d9` and
[llama.cpp b13915](https://github.com/ggml-org/llama.cpp/releases/tag/b13915).
Use the same checkpoint and 1280 context positions in each engine.
Run parent, revised and llama.cpp and then reverse order.
Warm each shape once per process and time ten calls. Compare
the means of 20 synchronized calls through the final vocabulary
copy. Copy the benchmark to the parent for the control.

```sh
GOEXPERIMENT=simd go test ./backend/metal -run '^TestKQuantFloatGrid$'
GOEXPERIMENT=simd go test ./nlp/gpu -run '^TestGemma3MetalPromptSplits$'
GOEXPERIMENT=simd go test ./nlp/gpu -run '^$' \
  -bench '^BenchmarkMetalMatchedPrefillGrid$' -benchtime=10x
```

| Tokens | Parent ms | Revised ms | Speedup | llama.cpp ms |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 10.90 | 11.04 | 0.988× | 10.25 |
| 8 | 11.55 | 11.37 | 1.016× | 10.59 |
| 9 | 16.50 | 13.66 | 1.208× | 14.40 |
| 16 | 21.84 | 13.96 | 1.565× | 15.69 |
| 17 | 23.98 | 17.09 | 1.403× | 21.31 |
| 23 | 28.52 | 17.41 | 1.638× | 22.09 |
| 24 | 23.49 | 17.06 | 1.378× | 21.47 |
| 25 | 25.78 | 21.46 | 1.201× | 22.48 |
| 31 | 25.71 | 21.87 | 1.175× | 22.70 |
| 32 | 26.78 | 22.60 | 1.185× | 21.74 |
| 33 | 31.08 | 31.40 | 0.990× | 31.19 |

Every length from 9 to 32 improved over the parent. The median
of the 24 speedup ratios was 1.389×. GoAI led llama.cpp at
9–31 tokens with a median ratio across 9–32 of 1.090×.
llama.cpp led at 32 and all three control lengths. These timings
cover one deterministic token sequence and one device.

### Gemma prompt splits

All 81 GoAI rows (27 prompts and two fixed continuations per
prompt) retained the parent top token. Minimum cosine was
0.9999993 and maximum softmax total variation was 0.003778.
Within each build all replayed vectors matched byte for byte.

Both GoAI builds disagreed with the one-call llama.cpp Metal
top token at the same four lengths. Compare each against a
scalar forward pass. It shares the loaded geometry, frequencies
and GGUF weight decoding. It independently evaluates projections,
normalization, split-half rotation, causal attention, GeGLU,
residuals and final scores in float64 without a KV cache.
The opt-in test checks every partition of the four-token case
and the entire longer prefixes, requiring the scalar top ID
and softmax total variation at most 0.02.

| Rows | Scalar and GoAI ID | llama.cpp one-call ID | GoAI TV vs scalar | llama.cpp one-call TV vs scalar |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 208391 | 123782 | 0.004138 | 0.154240 |
| 10 | 108 | 107 | 0.001288 | 0.049948 |
| 18 | 236751 | 519 | 0.003959 | 0.028583 |
| 22 | 108 | 602 | 0.002952 | 0.021972 |

Repeat llama.cpp Metal with one or two tokens per call, explicit
absolute positions and only the final output requested. Both
schedules agreed with the scalar top token in all four cases.
For IDs 32, 133, 234 and 335 the scalar logit difference between
208391 and 123782 was +0.544. GoAI Metal gave +0.556. The
one-call llama.cpp Metal result was −0.342, and remained negative
with flash attention disabled and FP32 cache storage. A separate
llama.cpp CPU control selected ID 125. This isolates sensitivity
to the execution path. It does not identify a particular faulty
kernel or establish agreement on other checkpoints.

## Two-slice projections

On M2 Pro, the 65th token introduced a second activation pack
for some mapped Q4_K and Q6_K products. The next group of
eight tokens could switch back to one pack while still decoding
weights in separate 16-row groups. Measure both the number of
packs and the number of groups that read each weight.

### Use the output width to select the grid

For 65–128 rows with at least 2048 inputs and 2048–4095 outputs,
share a compact pack between two groups per output tile. With
512–2047 outputs use this grid only for odd counts of eight-row
tiles. Two independent 16-row groups can supply more parallel
work on narrow outputs when the tile count divides evenly.
Keep the existing grid for wider products.

At 65 rows there are nine live tiles. The packer rounds the
stride to ten. The first group processes four tiles, and the
second starts at tile four and processes five. The stride
between input bands stays ten for both groups. Verify every
result bit against independent eight-row projections, check
the output guard and require exactly one pack. Include outputs
that end inside a group.

### Measure projections separately

Compare Go 1.27.5 cgo SIMD with parent `e146361fb` on M2 Pro.
Copy the benchmark helper to the parent. Disable the expanded
weight cache and rotate distinct resident matrices in each
command buffer. Warm each shape before measuring. Run parent,
revised, revised, parent with 14 iterations per process.

```sh
GOEXPERIMENT=simd go test ./backend/metal -run '^TestMappedPrefillSharedPack$'
GOEXPERIMENT=simd go test ./backend/metal -run '^$' \
  -bench '^BenchmarkMappedProjectionSlices$' -benchtime=14x
```

| Format | Inputs × outputs | 65 rows | 80 rows | 96 rows | 128 rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 2048 × 512 | 1.177× | 0.995× | 0.997× | 0.998× |
| Q4_K | 6144 × 2048 | 1.109× | 1.177× | 1.194× | 1.132× |
| Q6_K | 2048 × 512 | 1.267× | 0.997× | 0.989× | 0.997× |
| Q6_K | 6144 × 2048 | 1.198× | 1.191× | 1.227× | 1.297× |
| Q6_K | 8192 × 3072 | 1.177× | 1.283× | 1.348× | 1.356× |

Always using the compact layout at 512 outputs cost Q4_K
about 8% in latency at 128 rows in the first screen. The
selected policy retains the old path there. A noisy control
at 6144 outputs warranted four 30-iteration runs per version.
Across both formats and eight lengths the revised times
stayed within 1.6% of the parent in that repeat.

### Six-model cold prefill

Follow the [matched Metal protocol](perf-notes-omlx.md#matched-metal-prompts)
with 1280 context positions and
[llama.cpp b13917](https://github.com/ggml-org/llama.cpp/releases/tag/b13917).
Use the same Q4_K_M GGUF files and final-logit copy boundary.
Measure 64, 65, 72, 80, 81, 88, 96, 97, 104, 112, 113, 120
and 128 tokens. Run each engine in a fresh process in parent,
revised, llama.cpp order and then reverse it. After one warm-up
per length and process, average six calls per GoAI build and
four for llama.cpp. Set `GOAI_BENCH_PREFILL_GGUF` to each file.

```sh
GOEXPERIMENT=simd go test ./nlp/gpu -run '^$' \
  -bench '^BenchmarkMetalMatchedPrefillSlices$' -benchtime=3x
```

The ratios are medians over the 12 lengths above the 64-token
control. Times are milliseconds at 96 tokens.

| Checkpoint | vs parent | vs llama.cpp | Parent | Revised | llama.cpp |
| --- | ---: | ---: | ---: | ---: | ---: |
| LFM2.5 1.2B Instruct | 1.074× | 1.268× | 45.83 | 42.71 | 49.73 |
| Qwen3.5 2B | 1.059× | 1.329× | 67.01 | 62.88 | 79.63 |
| Phi-4 Mini Instruct | 1.058× | 1.183× | 155.43 | 144.20 | 152.44 |
| Qwen3 4B Instruct 2507 | 1.053× | 1.173× | 172.94 | 161.95 | 171.13 |
| Granite 4.2 3B | 1.064× | 1.229× | 144.93 | 133.80 | 152.10 |
| LFM3 1.7B | 1.077× | 1.216× | 70.07 | 65.26 | 77.14 |

All 72 affected cases improved over the parent and finished
ahead of llama.cpp. At 64 tokens the largest latency increase
was under 0.7%. All 234 prompt and two-step continuation rows
matched the parent byte for byte. Of 78 prompt rows including
controls, 72 shared the llama.cpp top ID. The six differences
were LFM2.5 at 97 and 113 tokens, Granite at 104, 112 and 113,
and LFM3 at 65. All six agreed with GoAI when llama.cpp ran
one token per call. This establishes chunk sensitivity on
these inputs. It does not establish which reduction is more
accurate.
