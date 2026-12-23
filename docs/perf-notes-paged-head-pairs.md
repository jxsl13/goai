# Paged decode attention with query head pairs

December 23, 2026, [#2427](https://github.com/jxsl13/goai/issues/2427).
MacBook Pro, M2 Pro with a 19-core GPU, 32 GiB, macOS 27.0, Go 1.27.5.

With grouped-query attention, several query heads read the same keys and
values. The contiguous cache already had a kernel that serves two query
heads per read. Paged decode still read every key and value once per query
head. `mha_paged_half_pair` brings the pair to paged binary16 pages.

## Selection

On M2 Pro with binary16 pages and heads of 128 or 256 channels:

| Case | Kernel | SIMD groups per threadgroup |
|---|---|---|
| At least 12 pairs (rows × heads / 2), 1,024 visible keys and an even number of query heads per KV head | pair | 15 up to 16 pairs, 8 up to 40, 6 at multiples of 48, otherwise 4 |
| At most 16 heads of 256 channels over all rows, 1,280 visible keys | one head | 24 |
| Everything else | one head | as before |

This replaces the partition table for 16 heads and four KV heads from
[#1928](perf-notes-calibration.md#long-paged-decode-on-m2-pro-1928).
Two 256-wide heads allow at most 15 partitions, since 16 would need 33,024
bytes and the device offers 32,768 bytes of threadgroup memory.

## Kernel time

Attention alone, with independent page tables for every row and random
queries. Median of seven interleaved runs against the previous selection.
Values are speedups at 4,096 and, in parentheses, 1,024 keys per row.

| Heads × width / KV heads | 1 row | 2 rows | 4 rows | 8 rows | 16 rows |
|---|---:|---:|---:|---:|---:|
| 32 × 128 / 8 | 1.64 (1.06) | 1.74 (1.70) | 1.80 (1.51) | 1.97 (1.32) | 2.63 (1.31) |
| 16 × 128 / 8 | 1.00 (1.00) | 1.40 (1.03) | 1.36 (1.38) | 1.42 (1.20) | 1.70 (1.11) |
| 12 × 128 / 2 | 1.00 (1.01) | 1.60 (1.08) | 1.54 (1.23) | 2.02 (1.42) | 2.77 (1.53) |
| 16 × 256 / 4 | 1.00 (1.01) | 1.30 (1.04) | 1.40 (1.74) | 1.40 (1.50) | 1.46 (1.50) |
| 16 × 256 / 2 | 1.76 (1.00) | 1.64 (1.06) | 1.78 (1.66) | 1.63 (1.53) | 1.72 (1.59) |
| 8 × 256 / 2 | 1.75 (1.01) | 1.70 (1.00) | 1.55 (1.06) | 1.81 (1.64) | 1.59 (1.54) |

The single-row gains for 256-wide heads with two KV heads come from 24
partitions of the old kernel, not from the pair.

## What did not work

- Four heads per read were slower than two in every measured case, down to
  0.1 times the previous speed. Each lane then keeps four softmax states and
  64 value sums.
- Pairs on Q8 pages were mostly slower, at 0.2 to 1.0 times the previous
  speed with 1,024 keys. Only 128-wide heads with long prompts and many rows
  gained. Q8 pages keep the old kernel.
- Fewer than 12 pairs leave GPU cores idle: a single row of 16 heads ran at
  0.87 to 0.95 times the previous speed.
- At 512 keys the pair ranged from 0.89 to 1.75 times the previous speed, so
  the pair starts at 1,024 keys.

## Decode through gollama

`gollama` from `5bd9ac962` against this change. Random words as prompts,
200 greedy tokens per stream, no speculation. Tokens per second summed over
the streams, medians of three interleaved server launches.

| Model | Attention heads | Streams × prompt tokens | Before | After | Gain |
|---|---|---:|---:|---:|---:|
| Qwen3-8B Q4_K_M | 32 × 128 / 8, every layer | 1 × 2,000 | 30.85 | 32.17 | 1.04 |
| | | 1 × 8,000 | 23.01 | 26.89 | 1.17 |
| | | 4 × 2,000 | 73.65 | 82.09 | 1.11 |
| | | 8 × 2,000 | 117.00 | 139.11 | 1.19 |
| Qwen3.6-35B-A3B UD-Q4_K_M | 16 × 256 / 2, every fourth layer | 1 × 4,000 | 44.56 | 47.36 | 1.06 |
| | | 4 × 2,000 | 97.66 | 101.66 | 1.04 |
| Qwen3.5-9B Q4_K_M | 16 × 256 / 4, every fourth layer | 1 × 4,000 | 30.78 | 30.81 | 1.00 |
| | | 2 × 4,000 | 40.62 | 41.23 | 1.02 |
| | | 4 × 2,000 | 82.35 | 83.54 | 1.01 |

The Qwen3-8B rows time complete requests whose prompts were cached. The
other rows count streamed tokens while every stream was decoding. Another
partition count changes the order of additions, so results can differ in the
last bits. The texts matched in 25 of 26 streams. One of the four
Qwen3.6-35B-A3B streams differed.

The reference test compares the selection with a scalar softmax for seven
head layouts and 1 to 16 rows, two of them also with a sliding window of
1,500 keys. The largest
allowed error is 0.000002.
