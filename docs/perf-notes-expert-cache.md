# Experts on demand from the SSD

A mixture-of-experts model uses few of its weights per token:
Qwen3.6-35B-A3B selects 8 of 256 experts per layer. gollama can keep the
experts that are selected often in Metal memory and read the others from
the GGUF. Models that exceed the memory then run without swapping, and
every selected expert is computed.

## How a layer runs

1. Metal computes the router and writes the selection to a shared buffer.
   The host waits for this command buffer.
2. The host looks up the experts of the batch and reads the missing ones
   with up to eight parallel reads directly into the shared Metal bank.
   When one grouped pass contains both hits and misses, start computing
   the hits while reading the misses into separate slots.
3. Metal computes the experts. If a prompt chunk selects more experts than
   the bank holds, several passes run, and the reads for the next pass run
   during the current one.
4. The outputs of all passes are added in one step, in the order that the
   path with resident experts uses.

The cache decays expert scores with a half-life of 512 tokens. When a
batch averages at least two selections per expert, the first selection
adds one and each repeat adds the reciprocal of the batch's token count.
Otherwise each selection adds one. See [the eviction experiment](#ranking-experts-by-reuse).
If an expert batch does not fit, its rare experts take turns in an eighth
of the slots, so a long prompt does not empty the cache.

With all experts in memory, the results equal the resident path bit for
bit. With fewer slots, a small batch can use the grouped kernels where the
resident path uses the indexed ones, and an output differs by rounding,
at most 1e-4 relative in the tests.

## Results

Apple M2 Pro (19 GPU cores, 32 GiB), Qwen3.6-35B-A3B UD-Q4_K_M (20.6 GiB),
one stream, greedy, `--calibrate off`, up to 200 tokens per answer. The
four prompts ran in this order on a new server, so the first one starts
with an empty cache. All answers were identical in every configuration.

| Experts in memory | | code (29 tokens) | prose (24) | summary (2,396) | short question (18) |
| --- | --- | ---: | ---: | ---: | ---: |
| 256 of 256 (default) | decode tok/s | 50.7 | 50.6 | 48.8 | 52.1 |
| | prefill tok/s | 102 | 171 | 634 | 150 |
| 233 (17,000 MiB) | decode tok/s | 17.0 | 28.3 | 31.0 | 31.8 |
| | prefill tok/s | 25 | 59 | 486 | 95 |
| | hit rate | 0.857 | 0.972 | 0.973 | 0.991 |
| 178 (13,000 MiB) | decode tok/s | 16.9 | 25.6 | 26.3 | 25.3 |
| | prefill tok/s | 26 | 52 | 432 | 59 |
| | hit rate | 0.855 | 0.955 | 0.905 | 0.941 |
| 123 (9,000 MiB) | decode tok/s | 16.3 | 16.8 | 18.6 | 15.8 |
| | prefill tok/s | 29 | 53 | 325 | 43 |
| | hit rate | 0.835 | 0.892 | 0.766 | 0.855 |

The 233-slot row shows the fixed cost: with almost no reads, waiting for
the router in each of 40 layers takes a token from 19 to 31 ms. gollama
therefore uses the cache only for models that do not fit.

### A model larger than the memory

Qwen3.6-35B-A3B Q8_0 has 34.36 GiB of weights, the Mac 32 GiB. With
`--moe-cache-mib 0` gollama refuses it: 12.05 GiB are missing. By default
it keeps 153 of 256 experts per layer (19.05 GiB) and offers 38,400 tokens
of context. llama-server b13171 ran afterwards with `-c 38400 -np 1` and
its automatic placement, which leaves expert weights on the CPU. One run
each, same prompts and order as above.

| | | code | prose | summary | short question |
| --- | --- | ---: | ---: | ---: | ---: |
| gollama | decode tok/s | 9.8 | 14.5 | 16.4 | 11.5 |
| | prefill tok/s | 13.6 | 34.8 | 274 | 27.3 |
| | hit rate | 0.849 | 0.936 | 0.854 | 0.904 |
| llama.cpp | decode tok/s | 2.5 | 3.4 | 3.1 | 2.7 |
| | prefill tok/s | 4.8 | 3.3 | 25.1 | 2.2 |

gollama started in 1.8 s and swapped nothing out. llama.cpp needed 86 s to
start, and 9.9 million pages were swapped out while it ran. Its log
recommends `--load-mode none` for this placement, which was not tried.

## What decided the speed

| Change | Effect |
| --- | --- |
| Expert banks in a `MTLResidencySet` | 0.3 to 17 tok/s when the file cache fills the memory |
| 512, 1,024 or 2,048 prompt rows per chunk | no clear difference (432, 397 and 409 tok/s) |
| Poll the command buffer status instead of `waitUntilCompleted` | slower, 23 to 28 instead of 28 to 31 tok/s |
| Poll an `MTLSharedEvent` | slower, 11 to 14 tok/s |

Without a residency set, the driver unwired part of the banks whenever the
GPU was idle and free memory was short. The GPU was idle after every
layer. Reads took 3 s of a run that lasted minutes, which pointed away
from the SSD: the device had only 9 of its 22 GiB in use.

The shared event was faster in a test with small buffers (12.8 instead of
15.8 ms for 40 round trips). In the decoder, the GPU started each command
buffer about 0.9 ms after the commit. The blocking wait stayed.

## Computing cache hits during reads

The automatic plan depends on available memory. On the same 32 GiB
M2 Pro, a launch with 20.23 GiB available selected 223 expert slots per
layer. At 22.75 GiB another launch could keep the full model resident.
Check the startup report before comparing rates. In particular,
a full-residency run cannot measure changes to streamed experts.

For a grouped batch that fits the cache, hits occupy slots disjoint
from the incoming weights. Submit those hits while the next pass reads
the misses. Keep the order of experts, the original route mapping and
the single final sum. Indexed decode, all-hit and all-miss batches,
and existing multi-pass eviction schedules keep their previous paths.
An earlier prototype also split cold loads into groups of 24. One cold
600-token request rose from 2.66 to 4.70 s of prefill, so we dropped
that split.

Compare 42717ba36 with this change on the full Qwen3.6-35B-A3B
UD-Q4_K_M GGUF, Go 1.27.5, M2 Pro. Launch each build with the same
settings, alternating process order in each successive pair.

```sh
go run ./cmd/gollama -m "$MODEL" --no-mmproj --spec-type none --calibrate off \
  --metrics -np 1 -c 8192 --moe-cache-mib 13000
```

For each process send four sequential /completion requests with
512, 512, 1024 and 2048 inputs, temperature zero, eight outputs,
ignore_eos and return_tokens enabled, cache_prompt disabled. Use ID
(212 + 131 × j + 19 × i) mod 30000 at position j of request i,
both zero-based. Confirm zero cached prompt tokens. Take differences
of the cumulative expert counters after each response. Wait includes
generation. The table gives medians in ms over six pairs with 178
of 256 experts per layer cached. Each revised prefill won all six pairs.

| Input | Parent prefill | New prefill | Parent read wait | New read wait | Misses |
|---|---:|---:|---:|---:|---:|
| 512 cold | 2322 | 2297 | 1482 | 1456 | 6144 |
| 512 warm | 1107 | 902 | 307 | 103 | 1257 |
| 1024 | 1981 | 1764 | 363 | 139 | 1734 |
| 2048 | 3762 | 3514 | 472 | 224 | 2578 |

With 17000 MiB (233 slots), 32 outputs and lengths 512, 128, 256
and 512 in two pairs, median warm 256-token prefill fell from 694
to 571 ms. At 128 tokens total latency rose from 2.183 to 2.215 s.

Repeat the 13000 MiB run for three pairs with 32 outputs using the
model tokenizer without special tokens. Concatenate reports numbered
0–99, replacing SUBJECT per request with branch library, railway
station, health centre and community college. Each report ends with
a newline. Truncate the token array to leave room for the separately
tokenized suffix, including a leading and trailing newline.

```text
Report {j}. The {SUBJECT} board is comparing ways to improve access without increasing fixed costs. Volunteers spent {j%23+1} hours interviewing local residents in district {j%17}. The goal is to improve evening service.

Summarize the proposals in three paragraphs and give a concrete example for each.
```

| Input | Parent prefill ms | New prefill ms | Parent total s | New total s |
|---|---:|---:|---:|---:|
| 512 cold | 2961 | 2955 | 4.288 | 4.283 |
| 512 warm | 955 | 934 | 2.690 | 2.724 |
| 1024 | 2014 | 1955 | 3.652 | 3.549 |
| 2048 | 3970 | 3820 | 5.801 | 5.616 |

All 88 responses matched by generated token IDs, expert hits, misses
and bytes read for the corresponding request. Decode rates varied.
The gain comes from hiding read time, and total latency can rise on
shorter requests. Run the independent resident comparison with
`go test ./backend/metal -run TestStreamedExpertsMixedGroupedPass`.

## Sharing reads across prompt chunks

At each layer a lone request can route several complete prompt chunks
together, so it only has to load a selected expert once per pass. The
attention and recurrent computations keep their original chunk size.
This differs from simply increasing the prefill width, which can change
routing decisions. Keep separate passes across checkpoint boundaries,
for short tails and when another request needs service. A request
arriving during a pass still has to wait for it to finish.

The planner reserves merge space for streamed Q4_K gate banks and
[partially cached Q8_0 banks](#stable-q8-prefill-across-cache-sizes).
The decoder checks each layer's actual Metal grouping decision at the
original width. A larger batch could otherwise switch
from indexed to grouped arithmetic. The existing memory fit can fall
back to ordinary chunks when the workspace does not fit.

Compare 1f5e42896 with the change on Go 1.27.5, M2 Pro and the full
Qwen3.6-35B-A3B UD-Q4_K_M. Use the preceding launch and prompt recipes
with 13000 MiB (178 experts per layer), 8192 context and prompt reuse
disabled. Each process receives 2049, 2049 and 4097 tokens. The final
token generates the prediction. The preceding 512-row chunks can share
expert reads over 2048 rows using a 210 MiB reservation.

Alternate the builds in four process pairs for fixed IDs with eight
outputs and three pairs for natural text with 32 outputs. The table
gives median prefill in seconds and the change in the expert byte
counter per request in decimal GB, including generation.

| Input | Tokens | Parent s | New s | Parent GB | New GB |
|---|---:|---:|---:|---:|---:|
| Fixed, cold | 2049 | 5.254 | 4.870 | 16.51 | 14.69 |
| Fixed, warm | 2049 | 3.564 | 3.056 | 5.34 | 2.79 |
| Fixed | 4097 | 7.431 | 6.365 | 10.04 | 5.14 |
| Text, cold | 2049 | 5.785 | 4.897 | 20.46 | 17.87 |
| Text, warm | 2049 | 3.846 | 3.200 | 7.89 | 4.69 |
| Text | 4097 | 7.821 | 6.572 | 14.20 | 7.64 |

With default prompt caching, repeat two pairs with 180 reports per
source, lengths 2049, 4097 and 6145 and eight outputs. Each request
reported zero reused tokens. Both builds read 19.56 GB at 2049 and
each won one trial. At 4097 median prefill fell from 7.81 to 7.09 s.
At 6145 it fell from 12.13 to 10.53 s and reads from 20.61 to 11.96 GB.

For two more fixed-ID pairs, omit the cache size, context, parallel,
calibration and cache_prompt overrides and use --fit-target 6144 to
reserve 6 GiB. At 21.79 GiB available, the parent chose 175 slots per
layer and 32832 context, the revised build 172 and 32960. Across both
pairs warm 2049-token prefill rose from 3.62 to 3.68 s. At 4097 it fell
from 7.53 to 6.92 s. Cache size and checkpoint placement affect the
result, especially when only a few full chunks are available.

All 66 HTTP responses matched the corresponding parent token IDs.
Separately compare MergedPrefill 0 and 2048 in the batch scheduler
with 178 slots per layer, 512-row chunks and the fixed-ID recipe at
1025, 2049, 2291 and 4097 inputs. Force the next IDs starting at 213
and hash eight finite vocabulary rows per prompt. All four hashes
matched. The 2291 case includes a partial final chunk.

```sh
go test ./nlp/gpu ./cmd/gollama -run 'MergedExpertPrefill|StreamExpertsMemory|ExpertCacheMergeBudget'
```

## Ranking experts by reuse

One placement serves all rows that select an expert in a prompt batch.
Counting every selection at full weight can keep that expert resident
long after generation starts evicting experts it uses on successive
steps. At two or more assignments per expert on average, score n
selections of an expert in a batch of T tokens as 1 + (n − 1) / T
for n > 0. Unselected experts only decay. Keep the 512-token half-life,
the original sparse-batch scoring and the existing eviction order for
ties. This changes which weights remain cached. Every selected expert
still runs.

### Replay before timing

On an M2 Pro with Go 1.27.5, record the routes entering Cache.Plan
on 36b39fc0d. Use a separate cache per layer and replay in recorded
order. At 178 slots per layer the baseline replay exactly reproduced
the 22360 and 12175 misses reported by the two Q4 server traces below.
Count a single-row call as decode for this breakdown, including any
one-row prompt tails. Each layer call with a load counts once in the
last column.

| Q4 trace | Policy | Multi-row misses | Single-row misses | Single-row calls with misses |
|---|---|---:|---:|---:|
| Reports | Parent | 13037 | 9323 | 6448 |
| Reports | Revised | 13712 | 5701 | 4218 |
| Fixed IDs | Parent | 8059 | 4116 | 2724 |
| Fixed IDs | Revised | 8129 | 3556 | 2394 |

A prototype using the fraction of rows selecting each expert and
decaying once per batch failed TestPlanKeepsFrequentExperts after a
topic change. Applying the repeat discount to sparse batches also
increased total misses on four short coding and prose prompts from
22272 to 22481. With the density check, both builds recorded 22272
misses and identical token IDs for the 30, 26, 60 and 35 input tokens
with 128 outputs each and 9000 MiB cached. Elapsed time in this single
pair was 46.79 vs 47.14 seconds. The new boundary test fails on the
parent at six and 512 rows with three experts and two cache slots.

### Full-model serving

Use the same server and report prompts as [the overlap experiment](#computing-cache-hits-during-reads).
Disable tracing and prompt reuse. Alternate process order in each
pair. Use one fresh process per build per pair. The table gives
median sums of elapsed HTTP request times per process, excluding
startup, and cumulative expert reads in decimal GB.

| Full Qwen3.6-35B-A3B | Cache MiB | Pairs | Parent s | Revised s | Parent GB | Revised GB |
|---|---:|---:|---:|---:|---:|---:|
| UD-Q4_K_M reports | 13000 | 3 | 41.187 | 33.384 | 42.633 | 37.024 |
| UD-Q4_K_M fixed IDs | 13000 | 2 | 19.613 | 18.595 | 23.224 | 22.292 |
| Q8_0 reports | 18000 | 2 | 35.339 | 31.110 | 89.545 | 84.003 |

For Q4 reports use 2049, 512, 1024 and 2049 inputs with 128 greedy
outputs each. For fixed IDs use 64, 600, 2049 and 128 inputs with
64 outputs. For Q8 use the first three report subjects at 512, 1024
and 2049 inputs with 64 outputs. Verify 512-row prefill chunks and
178 Q4 or 141 Q8 slots per layer. All 52 responses matched by token
ID. In a separate Q4 scheduler test at the report lengths, all 128
finite full-vocabulary rows matched with the fixed-ID prompt recipe
and 32 forced tokens starting at 213 per request.

On the final Q4 report, median decode rose from 15.58 to 23.57
tokens/s. The tradeoff is visible at 1024 inputs, where Q4 prefill
rose from 1.951 to 2.014 s. Q8 prefill at 2049 rose from 6.214 to
6.432 s while decode improved from 8.36 to 9.73 tokens/s. These
workloads favor longer replies. A prompt-only benchmark can regress.

In an exploratory Q8 run with automatic placement, the host chose
142, 162 or 169 slots at 256-row chunks. Some greedy continuations
differed across capacities, even between launches of the parent.
All nine matched when repeated with the opposite build at equal
capacity and width. A batch that no longer fits can switch between
indexed and grouped arithmetic. Exclude these runs from timing claims.

## Stable Q8 prefill across cache sizes

On 23455b74c a Q8_0 layer used indexed arithmetic if all requested
experts fit in the cache and grouped arithmetic if they needed multiple
passes. Changing the cache size could therefore change the logits even
with the same tokens, weights and batch width.

For a partial Q8_0 bank with at least 32 physical rows and at least four
assignments per expert on average, use the grouped product in both
cases. This starts at 128 rows for Qwen3.6 with eight of 256 experts.
It lets a lone prompt share streamed weights across complete chunks
when all layers qualify. The planner reserves merge space for partial
caches with Q8_0 gate, up and down banks throughout the target model.
Smaller batches can still depend on capacity. Fully cached banks keep
the resident arithmetic. Rounding can change near-tied predictions
relative to the parent.

### Isolating capacity from chunk width

Use the full 34.36 GiB Qwen3.6-35B-A3B Q8_0 checkpoint on M2 Pro,
Go 1.27.5. Run the report prompts above at 512, 1024, 2049 and 2291
tokens with an 8192-token paged pool, 256-row prefill chunks and
142 or 169 slots per layer. Compare the first full vocabulary row
and three continuations forced with IDs 213, 214 and 215. On the
parent all four digests differed across capacities. The maximum
absolute probability differences at the prompt boundaries were
0.01157, 0.00437, 0.01529 and 0.03966. First choices still agreed.

All 16 revised vocabulary rows matched exactly across the two
capacities and with merging enabled at 142 slots. This establishes
repeatability at these widths. It does not establish exact equality
with the parent or with a fully resident model. With 256-row chunks
and merging off, all three 64-token HTTP continuations at 512, 1024
and 2049 inputs matched across 18110 and 21550 MiB caches.

### Serving measurements

Use the report prompt and server protocol above with 18000 MiB cached
(141 slots), one stream and 8192 context. Alternate the build order
in each successive process pair. Use four pairs with 16 greedy outputs
and prompt reuse disabled, then two pairs with eight outputs and default
prefix caching. For the latter, extend the report source to 180 entries.
All requests reported zero reused prompt tokens. Checkpoint boundaries
can still limit merging. These are median prefill seconds and decimal
GB read per request including decode.

| Prefix caching | Inputs | Parent s | Revised s | Parent GB | Revised GB |
|---|---:|---:|---:|---:|---:|
| Off | 2049 cold | 9.118 | 6.430 | 46.73 | 31.24 |
| Off | 2049 warm | 6.328 | 3.955 | 27.96 | 10.58 |
| Off | 4097 | 12.789 | 8.086 | 54.98 | 22.54 |
| Default | 2049 cold | 9.247 | 9.119 | 45.60 | 45.60 |
| Default | 4097 | 12.910 | 9.944 | 53.18 | 33.75 |
| Default | 6145 | 23.161 | 13.497 | 81.79 | 37.81 |

For two more pairs at 128, 129, 257 and 513 inputs with eight outputs
and reuse off, 129-token prefill fell from 761 to 638 ms. At 257 and
513 it rose by 8 and 10 ms. With automatic placement, context, slots
and calibration, two pairs at 2049 and 4097 inputs and eight outputs
gave 10.00 to 9.36 s and 12.32 to 9.24 s. The revised plan reserved
210 MiB and kept 163 experts per layer versus 164 on the parent.
At 2049 inputs the short decode sample dropped from 11.88 to 10.36
tokens/s. All 60 HTTP responses in these comparisons matched the
corresponding parent token IDs.

```sh
go test ./backend/metal ./nlp/gpu -run 'StreamedExpertsQ8Capacity|StreamExpertsQ8MergeBudget|MergedExpertPrefill'
```

## Selecting only the required evictions

On f542946cb even an all-hit decode step sorted the idle slots of each
layer. Update the scores as usual but return immediately when there
are no misses. For up to eight loads, repeatedly move the least valuable
slot to the front, preserving the order of the intervening slots.
A swap can reverse a tie and change later placements. Larger loads
keep the full stable sort.

On an M2 Pro with Go 1.27.5, run the same benchmark with both versions
of cache.go. The benchmark warms a 178-slot bank with 1024 batches of
eight distinct IDs before timing. Four alternating pairs gave the
following medians per single-layer placement.

```sh
go test ./internal/expertcache -run TestLoadStableVictims -bench BenchmarkPlanDecode -benchmem -benchtime=300ms
```

| Working set | Parent ns | Revised ns | Parent B | Revised B |
|---|---:|---:|---:|---:|
| 128 | 10962 | 419 | 4272 | 240 |
| 192 | 15586 | 738 | 4272 | 834 |
| 256 | 15562 | 1471 | 4265 | 1524 |

Replay the report and fixed-ID traces from the eviction experiment
at 96, 178 and 233 slots per layer. For each trace, visit each layer
in first-seen order and preserve its batch order. Hash every pass's
ordered hits and loads, including the slot IDs. All six digests matched.
Time only single-row Plan calls, excluding hashing. At 178 slots the
median of four replay averages fell from 14076 to 590 ns for reports
(20520 calls) and 12274 to 640 ns for fixed IDs (10280 calls).

For an end-to-end check, run the full UD-Q4_K_M model with 17000 MiB
cached (233 slots per layer), 8192 context, one stream, prompt reuse
off and 128 greedy outputs. Use the report subjects above with 512,
1024, 2049 and 512 inputs in order. Alternate process order over six
pairs. Total elapsed HTTP time for the four requests fell in all six
pairs, with a median of 24.848 versus 24.323 s. Median decode rate
on the third request rose from 32.43 to 33.69 tokens/s. This modest
workload gain is consistent with saving less than a millisecond of
host work per token. All runs recorded 9571 misses and 18.273 GB of
expert reads. All 48 responses matched by generated IDs. The separate
178-slot forced-history check above matched all 128 vocabulary rows.

Two alternatives did not justify changing the defaults. Reassigning
capacity to keep the first three layers fully cached reduced decode
misses at 178 slots but increased them at 96 in the report replay.
Splitting each of a missing expert's three reads in two increased
median load time from 578 to 679 µs for Q4 and 806 to 888 µs for Q8
over five rounds of 100 single-expert reads with up to eight workers.
