# DeepSeek latent attention on the M2 Pro

## Decode work (#2319)

DeepSeek-V2-Lite has 27 layers and 16 query heads per layer. One
cached F16 row contains 512 latent features and 64 RoPE features.
The same first 512 features supply the values for every head.
For one token and K visible keys, the unique cache data across all
layers is 27 × K × 576 × 2 bytes.

At `a6d0cb9d3`, the value pass loaded each latent row separately for
each head. [#2326](https://github.com/jxsl13/goai/pull/2326) shares
that load across 16 heads. The score pass still loaded each key twice,
once per eight heads. The revised M2 Pro score kernel assigns 16 keys
and all 16 heads of one query to a SIMD group. It reuses each query
fragment for two sets of eight keys and each key fragment for two sets
of eight heads. Both passes retain their original float accumulation
order relative to `2dd4d25d9`.

| Visible keys | Unique MB | Original load MB | After #2326 MB | Revised load MB |
| ---: | ---: | ---: | ---: | ---: |
| 600 | 18.66 | 302.75 | 53.91 | 35.50 |
| 2000 | 62.21 | 1009.15 | 179.71 | 117.50 |
| 6700 | 208.40 | 3380.91 | 602.28 | 393.76 |
| 16000 | 497.66 | 8073.22 | 1437.70 | 940.03 |

These are decimal MB of cache loads implied by the shader loops
(INFERENCE-WORK-AMPLIFICATION-001). They exclude query, score and
partial-sum traffic. Hardware caches can serve multiple loads from
one DRAM read. Count 1024 bytes per value row and 1152 per key row,
rounding K up to eight keys for the old score tiles and sixteen for
the revised tiles. Incomplete tiles clamp their extra reads to the
last key. At 6700 keys the new score pass accounts for 208.52 MB
and the value pass for 185.24 MB.

## Isolated attention

Use Go 1.27.5 on the 19-core M2 Pro with 32 GiB. Measure complete
attention at one query and scale 1/24 with random queries and F16
cache rows from seeds 13 and 17. Record sixteen calls per command
buffer, discard two warmup buffers and divide the median GPU time of
nine buffers by sixteen. Run revised, parent, parent, revised and
average each pair of process medians. The parent is `2dd4d25d9`.
For a synchronized wall-clock check run
`go test ./backend/metal -run '^$' -bench '^BenchmarkMetalMLAAttention$'`.

| Keys | Parent µs | Revised µs |
| ---: | ---: | ---: |
| 257 | 35.32 | 36.30 |
| 600 | 74.74 | 61.82 |
| 2000 | 106.57 | 91.81 |
| 6700 | 206.43 | 157.27 |
| 16000 | 478.54 | 340.01 |

All eight decode and five 64-query prefill output hashes matched.
The 257-key case slowed slightly. Prefill uses the MPS score and
value products from [#2327](https://github.com/jxsl13/goai/pull/2327).
A separate 32-by-32 score tile was also tested. At 6700 keys the
64-query attention call took 5.35 ms with tiled scores versus 4.35 ms
with MPS, so only decode uses the new kernel.

## Trained-model checks

Use DeepSeek-V2-Lite-Chat.Q4_K_M.gguf with SHA-256
`5d33e5f045c7a03351c319aafc8afdad94b69d07bb68f36dc9bb5af340b343a4`.
Tokenize the report corpus below with llama-server b13435. Feed the
16000-token input followed by the first 32 IDs of the short prompt to
`NewMetalFromGGUF` with context 16384. Advance in blocks of at most
512 tokens with `StepNLast` until positions 600, 2000, 6700 and 16000.
At each position step through 20 fixed IDs, save all logits and use
the next ID for `ProfileMetalStep`. Continue from the resulting position.

The revised kernel and `2dd4d25d9` matched bit for bit on all 80 rows
of 102400 float32 logits. The MPS prefill change also matched
`4fc6499fb` on those rows. Separately, changing the value reduction
in #2326 preserved all 80 winners relative to `a6d0cb9d3`, with maximum
row-relative L2 differences of 0.000165, 0.02882, 0.04552 and 0.04272
at the four lengths. Some of those earlier runs shared the GPU with
another process, so only their numerical results are used here.

## Streaming replay

Generate 650 lines with i from 0 to 649, substituting the decimal
index for `{i}` and ending each line with a newline.

```text
Report {i}. A public library shares books between local branches and runs free training sessions. The board is comparing ways to improve access without increasing fixed costs.
```

Use llama-server's `/tokenize` with special tokens added for the
report. Tokenize the following suffix separately without adding
special tokens, including one leading and one trailing newline.

```text
Write an original essay of at least 900 words comparing the options discussed in this report. Provide concrete examples.
```

Truncate the report IDs so that appending the suffix produces each
input length. Send identical ID arrays to `/v1/completions`, requesting
128 greedy streamed tokens, `ignore_eos` enabled and prompt reuse
disabled. Use one slot, context 16384 and speculation off. Disable
calibration for GoAI and enable full Metal offload and flash attention
for llama-server. Warm up on the first 64 IDs with eight outputs.
Divide prompt length by time to first nonempty text and 127 by the
time from the first to last nonempty text. The first figure includes
HTTP overhead. Check the prompt and completion counts on every request.

Launch revised, parent, llama-server and reverse the order. The
parent is `2dd4d25d9`. Check for GPU utilization below 5% before
each request. One 2000-token revised request overlapped other tests
and returned 55.95 tokens/s. Replace that sample with the same request
in a fresh process (58.76 tokens/s, same text). The table gives median
rates in tokens/s over two runs. Decode ranges follow in parentheses.

| Prompt | Parent decode | Revised decode | llama-server decode | Parent prefill | Revised prefill | llama-server prefill |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 600 | 61.82 (61.78–61.85) | 62.22 (61.81–62.63) | 69.41 (69.37–69.45) | 462.04 | 467.06 | 735.90 |
| 2000 | 57.98 (57.63–58.34) | 58.56 (58.35–58.76) | 60.44 (60.17–60.72) | 492.02 | 496.04 | 790.96 |
| 6700 | 48.77 (48.12–49.42) | 51.56 (51.40–51.71) | 42.65 (42.53–42.77) | 400.44 | 400.01 | 668.30 |
| 16000 | 35.39 (35.31–35.47) | 39.51 (38.26–40.77) | 27.04 (27.04–27.05) | 263.84 | 264.79 | 516.59 |

For each interval, subtract the two median-rate token times in ms
and divide by the number of additional thousands of prompt tokens.

| Interval | Parent ms/1K | Revised ms/1K | llama-server ms/1K |
| --- | ---: | ---: | ---: |
| 600–2000 | 0.764 | 0.718 | 1.527 |
| 2000–6700 | 0.693 | 0.493 | 1.468 |
| 6700–16000 | 0.834 | 0.636 | 1.455 |

The 600-token control changed by less than 1%. At 16000 tokens
decode improved by 11.6%. Both GoAI builds returned the same text
in every pair. The llama-server completions differed from both GoAI
builds at every length, including on the earlier `a6d0cb9d3` baseline.
The results establish GoAI parity across the score change. They leave
cross-engine greedy agreement, short-context decode and prefill open.

## Routed expert work and bandwidth (#2323, #2324)

The revised `ProfileMetalStep` traces contain 565 encoder events each
with no MPS, unsupported or overflow omissions. The fixed-history
procedure above profiles one extra step after twenty decode calls, so
the first trace reads 621 keys. At all three positions below the 26
MoE blocks each issue one route, one paired gate/up, one down and one
combine dispatch. The indexed projection grid uses exactly six slots
per token. This requests and executes 26 × 6 × 3 = 468 routed expert
projections. Two shared experts per layer are outside those counts.
The bridge requests three internal memory barriers per MoE block
before gate/up, down and combine, plus any input synchronization.
The timestamps do not measure barrier cost separately.

The GGUF holds 2699034624 bytes each of routed gate and up weights
and 4129292288 bytes of routed down weights. Count six of 64 experts
per layer, including quantization metadata. For attention use the
latent loads above. Divide those bytes by the sum of the label's
durations to estimate effective bandwidth. The final column ranks
potential savings as elapsed ms minus MB divided by 170 GB/s, the
dense baseline in [#2323](https://github.com/jxsl13/goai/issues/2323).

| Keys | Label | MB | Profile ms | GB/s | Gap to dense rate, ms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 621 | `mha.rect.split` | 17.17 | 0.630 | 27.3 | 0.529 |
| 621 | `mha.rect.scores.16x16` | 19.41 | 0.573 | 33.9 | 0.459 |
| 621 | `moe.down` | 387.12 | 2.619 | 147.8 | 0.342 |
| 621 | `moe.gate_up` | 506.07 | 3.076 | 164.5 | 0.099 |
| 6721 | `mha.rect.split` | 185.82 | 2.427 | 76.6 | 1.334 |
| 6721 | `mha.rect.scores.16x16` | 209.52 | 1.570 | 133.4 | 0.338 |
| 6721 | `moe.down` | 387.12 | 2.581 | 150.0 | 0.304 |
| 6721 | `moe.gate_up` | 506.07 | 3.032 | 166.9 | 0.055 |
| 16021 | `mha.rect.split` | 442.95 | 5.700 | 77.7 | 3.094 |
| 16021 | `mha.rect.scores.16x16` | 498.66 | 3.323 | 150.1 | 0.389 |
| 16021 | `moe.down` | 387.12 | 2.596 | 149.1 | 0.319 |
| 16021 | `moe.gate_up` | 506.07 | 3.024 | 167.3 | 0.048 |

Each trace is a single profiled command buffer. Timestamp overhead,
arithmetic, additional buffers and cache hits all affect the result.
The gap is a screening estimate. In particular, reducing routed
gate/up traffic alone offers limited headroom at short context.
The split value pass has the largest long-context gap among these
labels. A routing knockout is still needed to separate routing from
the rest of the short-context cost.
