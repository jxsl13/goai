# Paged decode attention over shared prefixes

December 23, 2026, [#2433](https://github.com/jxsl13/goai/issues/2433).
MacBook Pro, M2 Pro with a 19-core GPU, 32 GiB, macOS 27.0, Go 1.27.5.

Requests with the same system prompt already share its KV pages in memory.
Each decode step still read those pages once per request and pair of query
heads. A batch now reads them once for all rows that share them, as
[FlashInfer's cascade attention](https://github.com/flashinfer-ai/flashinfer/blob/8e76309c8e7262e003f0653408d30b54e586e8f1/flashinfer/cascade.py#L226-L293)
does with separate prefix levels.

## Method

1. The encoder compares the page tables of the rows and picks the group that
   saves the most page reads. The rows need not be adjacent, and rows outside
   the group take part in step 3 only.
2. `m2_flash_shared_prefix` multiplies tiles of 32 or 64 queries with the
   shared keys and values. A tile holds two or four query heads of 8 to 32
   rows. The result keeps its softmax maximum and sum.
3. `mha_paged_half_pair_tail` reads each row's own keys and adds the partial
   results of step 2.

## Selection

Binary16 pages on M2 Pro, heads of 128 or 256 channels, at least 1,024 shared
keys, and an even number of query heads per KV head:

| Head width | Query heads per KV head | Rows | Shared rows × heads × keys |
|---:|---|---:|---:|
| 128 | multiple of 4 | 4 | 524,288 |
| 128 | multiple of 4 | 5 or more | 131,072 |
| 128 | other even numbers | 12 or more | 393,216 |
| 256 | multiple of 4 | 8 or more | 131,072 |
| 256 | other even numbers | 16 or more | 131,072 |

A tile takes the same time with idle rows, so fewer rows gain less. Rows with
a sliding window that hides shared keys, Q8 pages and other head widths keep
the kernels they had.

## Kernel time

Attention alone, 256 private keys per row, median of six interleaved runs.
Speedup against pairs of query heads, which read the same physical pages:

| Heads × width / KV heads | Shared keys | 4 rows | 8 rows | 16 rows | 32 rows |
|---|---:|---:|---:|---:|---:|
| 32 × 128 / 8 | 2,048 | 1.00 | 1.50 | 1.62 | 1.84 |
| | 8,192 | 1.24 | 2.19 | 2.32 | 2.35 |
| | 24,576 | – | 2.55 | 2.72 | 2.59 |
| 16 × 128 / 8 | 8,192 | 0.71 | 1.19 | 1.93 | 2.17 |
| 16 × 256 / 4 | 2,048 | 0.69 | 1.17 | 1.67 | 1.75 |
| | 8,192 | 0.70 | 1.32 | 2.14 | 2.21 |
| 16 × 256 / 2 | 8,192 | 0.71 | 1.41 | 2.06 | 2.12 |
| 8 × 256 / 2 | 8,192 | 0.74 | 1.27 | 2.07 | 2.13 |

Cells that the selection excludes were measured with the selection off. With
2,048 private keys the gain at 8,192 shared keys falls to 1.8 to 1.9 for 16
rows. `BenchmarkPagedSharedPrefix` repeats the comparison.

The issue expected no useful gain for heads of 256 channels. That estimate
extrapolated prompt kernels at one query head per tile. With four heads of
each row in a tile, 16 rows fill 64 queries.

## Decode through gollama

`05993bf45` against this change. One random system prompt, a different question
per stream, 120 greedy tokens each, no speculation. Tokens per second summed
over the streams between the first and last fifth of all tokens, two server
launches per build in alternating order:

| Model | System prompt words | Streams | Before | After | Gain |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B Q4_K_M | 8,000 | 5 | 56.5, 57.0 | 78.2, 78.7 | 1.38 |
| | | 8 | 86.3, 86.3 | 124.4, 124.5 | 1.44 |
| | | 16 | 78.7, 80.6 | 110.6, 111.9 | 1.39 |
| | 2,000 | 5 | 94.2, 95.1 | 101.5, 101.5 | 1.07 |
| | | 8 | 146.6, 147.1 | 158.8, 158.9 | 1.08 |
| | | 16 | 187.5, 188.1 | 211.4, 211.5 | 1.12 |
| Qwen3.5-9B Q4_K_M | 8,000 | 5 | 85.3, 86.3 | 86.4, 86.7 | 1.00 |
| | | 8 | 132.4, 132.7 | 138.8, 138.8 | 1.05 |
| | | 16 | 141.4, 169.8 | 159.4, 194.2 | unclear |
| Qwen3.6-35B-A3B UD-Q4_K_M | 8,000 | 8 | 114.1, 115.3 | 121.1, 121.2 | 1.05 |
| | | 16 | 76.8, 76.8 | 80.0, 88.6 | unclear |

Attention runs in every layer of Qwen3-8B but only in every fourth layer of
the Qwen3.5 models, and only that part gains. The last two unclear rows vary
as much between runs of one build: the old build alone gave 76.7 and 88.0
tokens per second on Qwen3.6-35B-A3B with 16 streams.

## Accuracy

The order of additions changes, so results can differ in the last bits. Texts
matched in 7 of 8 and 15 of 16 streams on Qwen3-8B with 8,000 words. The old
build matches itself in 8 of 8 and 15 of 16, because the batch composition also
varies between runs. On Qwen3.6-35B-A3B with 16 streams both comparisons gave
6 of 16.

`TestPagedAttentionSharedPrefix` compares every row with a scalar softmax. It
covers full and mixed groups, scattered rows, ragged tails and sliding
windows. The largest allowed error is 0.00001.

## Rechecking the page-table crossover

On GoAI `5fa6f4ba2`, Go 1.27.5 and a 19-core M2 Pro, run
`BenchmarkPagedSharedPrefix` in six alternating process pairs. Each
measurement synchronizes six layers per iteration. Use 32 query heads,
eight KV heads, width 128, an 8,192-token prefix and 256 private history
tokens per row. The control gives each row a distinct first page but
shares the rest of the prefix. This breaks the common leading run while
keeping the later physical pages identical. Both arms use paged attention.

| Rows | Distinct first page (µs/layer) | Shared prefix (µs/layer) | Median paired speedup | Range |
|---:|---:|---:|---:|---:|
| 4 | 878.1 | 719.0 | 1.22× | 1.19–1.24× |
| 8 | 1,552.0 | 717.5 | 2.17× | 2.16–2.18× |
| 16 | 3,018.5 | 1,263.0 | 2.38× | 2.38–2.41× |

These are synchronized attention timings on synthetic buffers. The server
comparison above also includes the rest of the model. Run each arm in a
separate process and reverse the order on alternate rounds.

```sh
go test ./backend/metal -run '^TestPagedAttentionSharedPrefix$' -count=1
(
  for round in 1 2 3 4 5 6; do
    set -- false true
    if [ $((round % 2)) -eq 0 ]; then set -- true false; fi
    for shared in "$@"; do
      go test ./backend/metal -run '^$' -benchtime 250ms -count=1 \
        -bench "^BenchmarkPagedSharedPrefix$/^32x128_kv8$/^prefix8192$/^rows(4|8|16)$/^shared=$shared$"
    done
  done
)
```
