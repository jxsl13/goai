# HorizonKV feasibility on M2 Pro

[Issue #2707](https://github.com/jxsl13/goai/issues/2707) asks
whether HorizonKV could improve GoAI inference. This study
isolates the opportunity in GoAI and measures a synthetic
storage workload. It does not time the upstream runtime.

## What transfers

The [GQA wrapper](https://github.com/ashhart/HKV/blob/9e08461fee4a88f48292170f832b155ad542dc96/horizonkv/gqa_cache.py#L185-L248)
combines initial attention sinks, recent positions, selected
older tokens and a cold archive. Its constructor defaults
include four sinks, 512 recent tokens, 256 episodic slots
and 256 retrieved tokens. The [decode path](https://github.com/ashhart/HKV/blob/9e08461fee4a88f48292170f832b155ad542dc96/palimpsest/mlx_x0/engine.py#L1012-L1038)
can reuse retrieval results across steps. This wrapper passes
a 16-token refresh interval. The [Metal kernel interface](https://github.com/ashhart/HKV/blob/9e08461fee4a88f48292170f832b155ad542dc96/palimpsest/mlx_x0/flash_decode.py#L328-L358)
accepts different storage formats and position metadata.

The [disk selector](https://github.com/ashhart/HKV/blob/9e08461fee4a88f48292170f832b155ad542dc96/palimpsest/mlx_x0/l4_archive.py#L1740-L1778)
ranks 16-token blocks using coordinate extrema and midpoint
scores. A bound on a block's largest score does not guarantee
that omitting many blocks preserves the attention output.
The optional [moment residual](https://github.com/ashhart/HKV/blob/9e08461fee4a88f48292170f832b155ad542dc96/horizonkv/eps_attention.py#L187-L245)
estimates contributions from unselected blocks. A bounded
active set still leaves a growing archive and metadata scan.

GoAI already has 32-token pages in
`nlp/gpu/metal_paged_kv.go`, [compressed resident KV](perf-notes-kv-q4-values.md)
and disk restoration of reusable prefixes in
`nlp/gpu/metal_kv_disk_state.go`. Restoring a previous
conversation is different from selecting old pages for
each live attention layer. Qwen4's `SelectBlocks` and
`PagedBlockAttention` in `nlp/gpu/qwen4.go` are useful
integration points, but the trained index belongs to that
architecture. A dense Qwen3 checkpoint lacks those weights.

## Resident KV experiment

Use Go 1.27.5 on a 19-core M2 Pro with Qwen3-4B-Instruct-2507
and Qwen3-8B Q4_K_M. Both have 36 layers and eight KV heads
of width 128. At four bytes per key and value pair, that
is 144 KiB per token. Full F16 KV occupies 576, 2304 and
4608 MiB at the three context lengths. The 1024-token
working set represents 144 MiB. All pages stay allocated
in this experiment, so these runs save no capacity.

```sh
export GOAI_TEST_KV_BUDGET_QWEN3="$MODEL"
go test ./nlp/gpu -run '^TestMetalKVReadBudget$' -count=1 -timeout 30m -v
go test ./nlp/gpu -run '^$' -bench '^BenchmarkKVArchiveRead$' -benchtime=5x -count=3
```

The test puts a fact a quarter of the way through a
synthetic record list and asks for it at the end. Use
full prefill through the penultimate token. Rotate four
policies over twelve timed decodes each after warmup.
Include the page table upload and full logit readback.
Restore the original table and require identical full
logits on each repetition. All keys keep their original
rotary positions. The final writable page stays in place.

* **Full** reads the entire history.
* **Recent** reads only the most recent 1024 positions.
* **Sink** replaces the oldest visible page with the first.
* **Oracle** also substitutes eight pages starting at the
  fact. This gives the selector the correct location for
  free. It leaves 736 recent positions for the timed token.

The oracle measures a favorable read budget. Its choice is
shared across all heads and layers. It omits indexing, I/O,
quantization, retrieval errors and moment corrections.

Median milliseconds per token and total variation (TV)
of the oracle distribution relative to full attention
on GoAI revision `bff20fc91` follow.

| Model | Tokens | Full | Recent | Sink | Oracle | Oracle TV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4B | 4096 | 22.81 | 20.05 | 20.11 | 20.07 | 0.00055 |
| 4B | 16384 | 34.94 | 19.57 | 19.94 | 19.64 | 0.00622 |
| 4B | 32768 | 51.76 | 19.57 | 19.54 | 19.56 | 0.06965 |
| 8B | 4096 | 32.69 | 30.43 | 30.06 | 29.99 | 0.00235 |
| 8B | 16384 | 46.28 | 30.73 | 30.81 | 30.79 | 0.00565 |
| 8B | 32768 | 69.54 | 36.11 | 34.65 | 37.10 | 0.00526 |

All policies preserved the top token in the timing probe.
That result alone would be misleading. Full prefill had
already processed almost the entire question. At 32768
tokens the recent-only TV reached 0.40307 on 4B and
0.14639 on 8B. Restoring the full table reproduced every
reference logit bit for bit.

For a separate recall probe, rewind to the start of the
last 32-token page, replay the whole question one token
at a time under each policy and generate six greedy tokens.
Full and oracle answers contained the requested color
purple in all six model-length cases. Neither recent nor
sink produced it in any case. Even the oracle changed
some continuations. This single synthetic fact tests a
failure mode. It cannot establish general quality or
the accuracy of HorizonKV's actual selector.

## Cold refresh cost

The [archive layout](https://github.com/ashhart/HKV/blob/9e08461fee4a88f48292170f832b155ad542dc96/palimpsest/mlx_x0/l4_archive.py#L633-L671)
uses 4224 bytes for 16 int8 key/value pairs of width 128
with scales and positions, plus 260 bytes for a bounding
box. Simulate 288 layer and KV-head combinations. For
each, read every box outside the active 1024 tokens,
then 48 contiguous candidate blocks. Actual traffic can
differ because heads may select overlapping or scattered
candidates, and some layers may skip retrieval.

Use a temporary synthetic file with the Darwin F_NOCACHE
hint. Exclude file creation, ranking, math and GPU transfer.
One worker reads serially. Eight workers each process one
KV head across layers. Report the median of three five-iteration
benchmark runs, where one iteration refreshes all groups.

| Tokens | MiB read | Serial ms | Eight workers ms | Eight workers ms per token at interval 16 |
| --- | ---: | ---: | ---: | ---: |
| 4096 | 69.4 | 101.36 | 24.07 | 1.50 |
| 16384 | 124.2 | 120.72 | 31.84 | 1.99 |
| 32768 | 197.4 | 142.16 | 39.15 | 2.45 |

The last column is arithmetic amortization. A synchronous
refresh still adds the full delay to one token. At 16K
one eight-worker run averaged 257 ms per refresh. With
only three runs these data cannot estimate tail latency.
The benchmark uses a single file and favorable locality.
A real engine also has to obtain each layer's query before
it can select pages for that layer.

## Decision

Keep full attention as the default. Prioritize a resident,
opt-in retrieval experiment at 16K and above. At 32K,
reading fewer pages saved about 32 ms per token on both
models before retrieval. Even the parallel disk screen
took 39 ms per refresh. At 4K the available margin was
under 3 ms, too little to justify this change by default.

Start with immutable page summaries and per-layer selection
on Metal. Keep the active write page private and preserve
absolute positions. Compare real selection against both
full attention and the oracle. Measure recall, distribution
drift, perplexity and greedy agreement across varied fact
positions, code and multi-turn prompts. Include shared and
edited prefixes. Reject a policy that cannot meet quality
targets or that loses the saving to page selection.

Only then test asynchronous disk staging for capacity.
Measure time to first text, per-token p99 including refresh
stalls, bytes read and written, peak unified memory and
throughput under concurrent load. Full prefill alone took
171 s on 4B and 211 s on 8B at 32K in the replay run.
This decode experiment establishes no prefill speedup.
