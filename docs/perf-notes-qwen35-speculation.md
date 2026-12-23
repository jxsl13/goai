# Qwen3.5-9B speculation on M2 Pro

The comparison used macOS 27.0.1, a 32 GiB M2 Pro, Go 1.27.5,
GoAI revision `3c1ff087c`, and llama.cpp b13171 (`88405c1af`).
Each engine served the same five tokenized prompts greedily at concurrency
one, in two opposite engine orders. All 50 requests returned 128 tokens.
All engines used the same target checkpoint at a context limit of 4,096.
The GoAI arms used contiguous KV. The llama.cpp arms used F16 K and V
with flash attention enabled.

| Engine and mode | Code tok/s | Debug tok/s | Prose tok/s | Structured tok/s | Translation tok/s | Paired median versus GoAI MTP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GoAI without speculation | 31.61 | 31.54 | 31.38 | 31.46 | 31.39 | 1.16× |
| GoAI MTP | 27.64 | 25.19 | 27.06 | 29.64 | 26.28 | 1.00× |
| llama.cpp without speculation | 29.92 | 29.86 | 29.91 | 29.91 | 29.81 | 1.11× |
| llama.cpp DFlash2 Q4_K_M | 28.41 | 19.85 | 17.53 | 38.80 | 13.13 | 0.79× |
| llama.cpp DFlash2 Q8_0 | 26.15 | 18.82 | 17.07 | 38.73 | 12.99 | 0.75× |

Decode time starts at the first streamed content event and ends at the
last. Each throughput cell is the median of two runs. The final column is
the median of the five ratios computed prompt by prompt. GoAI MTP
reported 552 accepted and 170 rejected predictions. The llama.cpp DFlash2
Q4_K_M and Q8_0 arms accepted 772 of 5,712 and 754 of 5,922 proposed tokens.

Both DFlash2 variants fall below the 1.5× implementation threshold for
this workload. The fastest DFlash2 case was structured output at 1.31×
GoAI MTP. GoAI's own non-speculative control was 1.16× its MTP path at
the paired median. [#1906](https://github.com/jxsl13/goai/issues/1906)

## Reproduce

Use the [engine manifest](../internal/benchcompare/qwen35_speculative_engines.example.json)
for the measured revisions, flags, and checkpoint hashes. Set paths for
the GoAI and llama.cpp binaries, the shared GGUF, the two drafters, and
the local Qwen3.5 tokenizer. Match the tokenizer SHA-256
`87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4`
when reproducing this run.

```sh
python internal/benchcompare/qwen35_speculative_compare.py \
  --engines /path/to/engines.json \
  --tokenizer /path/to/tokenizer.json \
  --reference goai-mtp --context 4096 --max-tokens 128 --repeats 2 \
  --output /tmp/qwen35-speculation.json
```

[Target checkpoint](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF/tree/9716a636ee4bddc3fed678220b7a33dd2a4160ae) ·
[DFlash2 drafters](https://huggingface.co/oneiron-dev/Qwen3.5-9B-DFlash2-GGUF/tree/29f18dd6cff53a55cc98bc153954d008e0e9a16a)

## Paired MTP prompt reuse on M2 Pro

On `47868d47b`, a direct Qwen decoder with `WithQwen35PrefixCache(2)`
reused ordinary prompts. Calling `Generate` with `nlp.WithMTP()` ran
both the target prefill and the embedded draft prefill from position zero
on every request. On an exact repeat, both processed the same 4,227 tokens
again.

For the MTP draft, the embedding at position *p* is paired with the target
residual at *p − 1*. The draft KV prefix stays live on the device as long
as the corresponding target prefix does. Save one residual row in the
same device buffer and command as the target recurrent checkpoint. A
terminal checkpoint also contains the target logits. On restore, copy
the row into the current draft workspace before processing a suffix or
proposing the first token. The checkpoint must match the token history,
the cold chunk boundaries and the prefill mode. The draft already uses
the position before the next row across successive batches.
[llama.cpp MTP cross-batch state](https://github.com/ggml-org/llama.cpp/blob/b13435/common/speculative.cpp#L1994-L2010)

Use the Unsloth Qwen3.5-9B MTP Q4_K_M GGUF on the 19-core M2 Pro, Go
1.27.5, context 8,192, two slots and 1,024 rows per physical chunk.
After a five-token warmup, send five related documents A through E, an
exact repeat of D immediately after D, and an unrelated document last.
The related prompts share 3,130 token IDs and a compatible boundary at
3,072. Each public call generates eight greedy tokens. Time from entry
to return, counting rows in each prefill independently. The table gives
medians from four fresh processes in candidate, parent, parent, candidate
order. [Unsloth checkpoint revision](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF/tree/9716a636ee4bddc3fed678220b7a33dd2a4160ae)

| Request | Input tokens | New rows in each model, parent | New rows in each model, candidate | Parent | Candidate |
|---|---:|---:|---:|---:|---:|
| A, first document | 4,419 | 4,419 | 4,419 | 12.90 s | 12.83 s |
| B, first fork | 4,355 | 4,355 | 4,355 | 12.63 s | 12.59 s |
| C | 4,355 | 4,355 | 1,283 | 12.61 s | 4.09 s |
| D | 4,227 | 4,227 | 1,155 | 12.15 s | 3.63 s |
| Repeat D | 4,227 | 4,227 | 0 | 12.13 s | 0.22 s |
| E | 4,291 | 4,291 | 1,219 | 12.39 s | 3.83 s |
| Unrelated | 782 | 782 | 782 | 3.15 s | 3.09 s |

All seven calls together fell from 77.96 s to 40.28 s. The largest
end-of-call Metal allocation reading over these requests rose from
7,282,507,776 to 7,384,498,176 bytes (97.3 MiB more). This includes
the recurrent checkpoints now actually retained in the two configured
slots. The additional MTP payload in each checkpoint is one hidden-width
F32 row. Switching between ordinary and MTP prefill starts a fresh set
of checkpoints. A failed draft append releases entries from the
interrupted prefill so a retry can rebuild both states.

On Qwen3.5-4B-MTP with one slot and 512-row chunks, nine growing and
repeated meeting transcripts required 30,791 input rows per model on
the parent and 8,263 on the candidate. A single process per build took
53.16 s and 15.64 s respectively. On the 0.8B checkpoint the complete
seven-request document trace took 9.18 s and 4.96 s in a separate pair.

### Check the proposal as well as the verified tokens

Capture every draft vocabulary, both rows of each target verification
window and the prompt-end target vocabulary. Compare against cold MTP
on the same checkpoint and IDs. Across trained 0.8B, 4B, 9B and mixed
Q8-KV traces, all 544 checked vocabulary rows were byte-identical.
The Q8 trace included ordinary/MTP transitions and output limits of
one, two, three, six, eight and sixteen tokens.

Check that the requested drafter actually ran. Unsloth Studio verifies
the resolved MTP drafter kind and records fallback reasons. Here the
direct trace counts the two prefill passes and the draft and verifier
vocabularies. This distinguishes an exact hit with a live drafter from
a target-only fallback, even when both prefill counts are zero.
[Unsloth Studio MTP engagement test](https://github.com/unslothai/unsloth/blob/79887c1deea63033864d47c6579a589162e785e7/tests/kaggle/test_studio_mtp_engages.py#L26-L47)

In a diagnostic on the 0.8B model, omit just the boundary residual
restore while restoring the same target state and reusing the same
draft KV prefix. All eight prompt-end target rows, all 78 target
verifier rows, and all emitted IDs still matched cold MTP. Twenty of
39 draft vocabularies changed. Output text alone would have passed
this faulty implementation.

The dense and routed fixture tests also replace the draft working buffer
between requests, switch prefill modes, stop through the callback and
interrupt a draft append after a target chunk succeeds. They check
checkpoint lifetime, retry and exact device values. A separate
differential trace checked 648 prompt transitions across dense and
routed fixtures, widths 2, 4 and 7, and one to three slots. Stopping,
restarts, edits, truncations and repeated histories matched cold execution.

The checked-in uninstrumented benchmark alternates two source-code
suffixes after exposing their shared 3,072-token prefix. It took
1.381 s/request on the 0.8B parent and 0.478 s/request on the
candidate with two slots. Disabling the cache took 1.383 s/request on
the candidate. Each figure covers three timed requests generating four
tokens after setup.

```sh
GOAI_BENCH_QWEN35_GGUF=/path/to/Qwen3.5-0.8B-MTP-Q4_K_M.gguf \
  go test ./nlp/gpu -run '^$' -bench '^BenchmarkQwen35MTPSharedPrefix$' -benchtime=3x -count=1
```

Across four trained histories per checkpoint, compare the eight target
vocabularies used for the emitted tokens with llama.cpp b13435 on the
same GGUF, prompt IDs and first seven continuation IDs. Use one sequence,
context 8,192, F16 K/V, Flash Attention and a 512-row reference microbatch.
All 96 greedy IDs matched, and 95/96 distributions passed cosine ≥0.995
and softmax total variation ≤0.10. The 4B model's sixth row on the first
meeting transcript had cosine 0.994832 and TV 0.000201. Cold MTP and
cached MTP produced identical bytes on that row. Ordinary Go generation
also matched all 96 greedy IDs on those fixed histories. The eleven-model
architecture corpus reproduced its previous results at 785 positions.

### Verify HTTP MTP engagement

A server plan naming MTP can still fall back on an individual request.
In the initial serial run, `ignore_eos=true` added EOS IDs to GoAI's
logit-bias map. Its batch scheduler requires an empty bias map for MTP,
and the response reported no proposed tokens. llama.cpp reported real
proposals under that setting. For the MTP comparison, allow EOS and
check eight output tokens and positive proposal telemetry on every
request. The GGUF servers use their separate serving schedulers; the
direct library change above is measured through `Decoder.Generate`.

Run GoAI, llama.cpp b13435, llama.cpp, GoAI, with one client, the same
Unsloth 9B MTP GGUF and explicit IDs. Use contiguous KV on GoAI,
calibration off, context 8,192, and one proposed token per verification
step. Both servers generated eight tokens per request. Over the seven
measured requests, both proposed 28 tokens in each process; GoAI
accepted 24 and llama.cpp accepted 17. All seven output texts agreed
between engines in both pairs. Median elapsed time through completion
over the trace was 70.14 s for GoAI and 81.39 s for llama.cpp.

On C both active MTP servers reported zero cached tokens and delivered
first content in 13.31 and 15.36 s respectively. On the exact repeat,
GoAI reported 4,226 cached tokens and first content in 0.058 s;
llama.cpp reported 4,223 and 0.070 s. At revision `9dabc36c6` the batched
MTP scheduler recovered the prompt endpoint and excluded intermediate recurrent checkpoints when matching
a branch. [Batched prefix matching](../nlp/gpu/metal_batch_prefix.go)

### Batched MTP prefix reuse

With contiguous Metal KV, the draft and target retain all earlier attention
rows in their slot. At an existing eligible prefill boundary, save the
target's recurrent state, convolution history and the two target residuals
used by the draft. Copy them in one Metal command buffer. Record whether
the draft had committed through the boundary. An MTP fork can then restore
a paired checkpoint and overwrite divergent KV after that position.
Target-only requests can read the recurrent part of either layout.
Keep the scheduler's existing MTP chunk sizes and reserve the terminal
checkpoint for exact repeats. Each slot owns its KV storage.

The two residuals cost eight bytes per hidden dimension per snapshot.
All retained snapshots share the decoder's existing 256 MiB budget.
A 9B slot can now retain several recurrent snapshots where an MTP-only
trace previously kept just its endpoint. This trades retained device
memory for fewer target and draft prefill rows on subsequent requests.

On the 19-core M2 Pro, replay the seven HTTP requests above on the same
Unsloth 9B MTP Q4_K_M weights. Start a fresh server for each run. Run
parent, candidate, candidate, parent, then two llama.cpp b13435 controls.
Use Go 1.27.5, a single slot with 8,192 context tokens, greedy sampling,
cache enabled, EOS allowed and eight output tokens per request. Exclude
the warm-up from the trace total. The following times are medians across
the two processes per build.

| HTTP measurement | Parent (`9dabc36c6`) | Paired checkpoints | llama.cpp b13435 | Native oMLX v0.8.7 |
|---|---:|---:|---:|---:|
| Seven requests through completion | 70.51 s | 33.36 s | 81.40 s | 48.66 s |
| First text on B | 13.31 s | 4.14 s | 15.36 s | 9.72 s |
| First text on C | 13.34 s | 4.12 s | 15.36 s | 5.41 s |
| First text on D | 12.93 s | 3.73 s | 14.91 s | 4.89 s |
| First text on E | 13.13 s | 3.93 s | 15.13 s | 5.10 s |
| First text on repeat D | 0.061 s | 0.058 s | 0.072 s | 0.146 s |
| First text on the unrelated document | 2.40 s | 2.40 s | 2.85 s | 3.17 s |

GoAI reported 3,072 cached tokens on each of B, C, D and E. The parent
and llama.cpp reported zero on all four. All three GGUF configurations
produced identical output text per request and proposed 28 draft tokens
per trace. Both GoAI revisions accepted 24, and llama.cpp accepted 17.

For the native comparison, run two additional fresh oMLX processes with
the MLX-community Qwen3.5-9B-4bit checkpoint. Give each a fresh cache
directory and 4 GB each of hot and SSD cache. Check the native tokenizer
against the input IDs for every request. Use the same single client, EOS
policy and eight greedy output tokens. The native weights use a different
4-bit quantization and contain no MTP tensors. MTP was off in the native
model settings. These are end-to-end serving times.

oMLX completed the traces in 48.68 and 48.64 s. It restored 2,048 tokens
on B and the full 3,130-token common prefix on C, D and E. GoAI delivered
first text sooner on each of those four requests. The two native processes
repeated all seven texts. Five matched GoAI, with different continuations
on A and E. [oMLX release](https://github.com/jundot/omlx/releases/tag/v0.8.7)
· [Earlier four-output-token comparison](perf-notes-omlx.md#serial-http-comparison).

For the correctness check, resume C from its 3,072-token checkpoint and
recompute C from scratch with identical chunk sizes. Compare the next
draft score vector immediately after restore, then compare target and
draft vectors through the suffix. All 114 full-vocabulary comparisons
matched exactly across trained 0.8B, 4B and 9B checkpoints (19 target
and 19 draft rows per model). Dense and routed fixtures also checked both
saved carry rows in a nonzero slot and rejected a target-only checkpoint.
Separately, all eleven models passed the existing reference-distribution
checks across 785 positions. Greedy IDs matched llama.cpp on 774 of them.

To exercise the serving scheduler with locally generated code-review
prompts, alternate two 4,352-token documents after a warm-up. The
benchmark took 13.54 s/request with reuse disabled and 4.37 s/request
with reuse enabled over three timed calls. Both averaged 4.67 proposals.
With reuse enabled, a separate one-call run after warm-up retained
201.1 MiB in checkpoint buffers on the candidate and 50.25 MiB on the
parent. These counts exclude KV, weights, scratch and other process memory.

```sh
GOAI_BENCH_QWEN35_GGUF=/path/to/Qwen3.5-9B-MTP-Q4_K_M.gguf \
  go test ./nlp/gpu -run '^$' -bench '^BenchmarkBatchedQwen35MTPFork$' -benchtime=3x -count=1
```

### Concurrent MTP prefill

On `2434e66f1`, four simultaneous Qwen MTP requests with 3,130
common input tokens processed that prefix independently. Each slot
already held enough memory for its own KV. Once the leader commits a
group, a follower can copy its target KV, recurrent matrices, convolution
windows, draft KV and two carry rows into its own slot. If the draft trails
by one row, copy its committed position and pending token too. Commit
the follower's position after the Metal command completes.

At each scheduler iteration, a follower waits if the leader can process
another complete prefill group within their shared tokens. When the next
group could cross the junction, copy the committed prefix. This preserves
the leader's normal projection widths. Requests with differing draft
modes or adapter settings cannot contribute a paired prefix to each other.
The cost of a fork is a device copy to each follower. This design reserves
no extra KV slots or checkpoint buffers for the copy.

Use the Unsloth 9B MTP Q4_K_M model on the 19-core M2 Pro. Launch each
GGUF server with four contiguous slots of 8,192 tokens, MTP enabled and
calibration off for GoAI. Warm up on an unrelated five-token prompt.
Release four HTTP clients together, one per document A through D from
the serial trace above. Each requests eight streamed greedy tokens with
EOS allowed. Time from barrier release until the last response completes.
For latency, collect both the earliest first content and the median first
content across clients. Repeat with fresh processes. Native oMLX v0.8.7
uses four concurrent requests, fresh 4 GB hot and SSD caches, and the same
verified input token IDs. Its 4-bit MLX checkpoint has no MTP tensors.

Run the final GoAI builds in parent, candidate, candidate, parent order.
For each peer use two fresh processes. The table gives medians across the
two runs per configuration.

| Four clients on M2 Pro | All four complete | First client to show text | Median client time to first text |
|---|---:|---:|---:|
| GoAI parent | 53.67 s | 51.49 s | 52.94 s |
| GoAI with live forks | 26.07 s | 23.85 s | 25.79 s |
| llama.cpp b13435 | 62.43 s | 28.82 s | 53.49 s |
| Native oMLX v0.8.7 | 48.42 s | 18.69 s | 47.68 s |

The live fork cut the four-client completion time by 51%. oMLX delivered
the earliest client's text about five seconds sooner. As a control, remove
the first 3,130 IDs from each prompt. All four suffixes then start with
different IDs. The parent completed those requests in 15.09 s and the
candidate in 14.99 s, with zero cache hits and identical output texts.

The four documents total 17,356 input tokens. On GoAI the three followers
each reused 3,072, saving 9,216 rows in both target and draft prefill.
The parent and llama.cpp b13435 reported zero reused rows. Native oMLX
reported 2,048 cached tokens on each of three requests. In each GGUF run
all four output texts agreed across builds and engines. GoAI accepted
13 of 16 proposals on each build and llama.cpp accepted 9 of 16.
Three of four native texts matched GoAI in each native process.

For the numeric check, compute the 3,072-token prefix independently in
the receiving slot and run its divergent suffix. Fill the same physical
slot with an unrelated 3,072-token prompt before repeating the suffix
from copied state. Probe the draft immediately after the fork and score
the target through the suffix on the same IDs. All 66 full-vocabulary
vectors matched exactly across trained 0.8B, 4B and 9B MTP models.
Dense and routed fixtures checked an aligned draft and a draft one
token behind, then advanced each slot separately. They also compared
the raw K and V bytes and the first untouched row after the copy.
On the 0.8B model, deliberately omitting draft KV changed five of 22
greedy IDs. Omitting only the carry changed one. Both interventions
changed 11 of the 22 score vectors. All eleven small-model
reference checks passed across 785 positions, with 774 matching greedy
IDs against the independent reference.

The Go scheduler benchmark changes the first token between four-request
waves to exclude idle-slot hits. It reports cached tokens and speculative
proposals per wave. On the 0.8B MTP model, three timed waves averaged
5.14 s with reuse disabled and 2.30 s with it enabled. Both averaged
24.67 proposals per wave.

```sh
GOAI_BENCH_QWEN35_GGUF=/path/to/Qwen3.5-0.8B-MTP-Q4_K_M.gguf \
  go test ./nlp/gpu -run '^$' -bench '^BenchmarkConcurrentQwen35MTPPrefill$' -benchtime=3x -count=1
```

### Time to first content under concurrent prefill

On `56ed70c1d`, the scheduler could copy a committed prefix to three
other slots and still take roughly 24 s to return the first text. The
four requests took turns processing their distinct suffixes. The Metal
MTP path runs those prompt groups serially, so rotating after every
group left all four streams waiting for a sampling row.

After a prompt-only turn fills the budget, remember the MTP request
when its remaining suffix fits within twice the number of rows just
processed. Recheck it at the next iteration. A ready decode takes its
usual turn. A shorter runnable prompt can use the extra turn if its
remaining rows fit the budget. Keep the original rotation cursor for
the waiting peers. When the chosen prompt reaches its sampling row,
return to the scheduler before spending the unused rows on another
prompt. After the first MTP stream emits a token, requests submitted
before that event resume rotation so their decode steps can batch.

Use the same four documents and pinned model versions as in the
concurrent comparison above. Start each process with an empty cache,
warm it with an unrelated prompt, then release the four clients from
one barrier. Each client timestamps its own nonempty content events.
Use one process per repetition and run parent, candidate, candidate,
parent. Measure eight generated tokens, then repeat with 32.

| Four clients, eight output tokens each | Earliest first text | Median client time to first text | All four complete |
|---|---:|---:|---:|
| GoAI parent | 23.84 s | 25.51 s | 26.14 s |
| GoAI with bounded MTP turns | 13.08 s | 25.13 s | 26.14 s |
| llama.cpp b13435 | 28.76 s | 53.42 s | 62.37 s |
| Native oMLX v0.8.7 | 18.30 s | 48.03 s | 48.72 s |

Each cell gives the median of two fresh processes. Across the four
requests the parent reported 9,216 reused input tokens and the
candidate reported 9,280 in each run. Both proposed 16 tokens and
accepted 13. llama.cpp proposed 16
and accepted nine. All four response texts matched between the GGUF
engines in both repetitions. The native oMLX tokenizer produced the
same input IDs, and three of the four native outputs matched GoAI.
The MLX checkpoint uses different 4-bit weights and has no MTP tensors.

At 32 output tokens per client, the earliest content moved from
23.84 s to 13.56 s. Median client first text moved from 25.52 s
to 25.92 s and completion of the full batch took 28.83 s
versus 27.95 s on the parent. Both builds proposed 70 tokens and
accepted 56 in each run. Across all four streams the p95 gap between
nonempty content events was 0.208 s on the parent and 0.203 s on the
candidate. An event can contain more than one verified token.

The bound and the return to rotation address different costs. In a
one-process screen, allowing one extra group gave first content at
19.02 s, versus 14.27 s with two and 14.25 s with three. With two extra
groups throughout the entire generation, 32 tokens per client took
31.13 s versus 28.16 s on the parent. Accelerating the first stream and
then batching the other decodes reduced that cost. All screening runs
used the same eight- or 32-token outputs as their matching controls.

Removing the first 3,130 input IDs from each document gives four
unrelated suffixes of 1,097 to 1,289 tokens. Both builds reported zero
reused tokens. Earliest first text fell from 13.89 s to 4.99 s, median
client first text from 14.07 s to 12.78 s, and batch completion moved
from 15.08 s to 15.41 s. The output texts agreed on all four requests.

For the arrival control, start three long clients. Send a fourth client
with 97 unrelated tokens after the server reports at least 6,144 reused
rows and 3,584 newly processed rows since warm-up. Measure its first
content from the fourth request's own start. Using a fixed sleep here
can put the arrival in different phases on the two builds.

The short request received first text in 3.37 s on the parent. An
initial policy that simply abandoned the extra turn and resumed rotation
took 4.95 s. Giving the short caller that turn, then resuming from the
saved cursor, delivered its first text in 2.08 s. The four requests
finished in 23.05 s on the parent and 22.97 s with the handoff.

Use a separate diagnostic binary to download the draft proposal,
the target verification window including rejected proposals, and any
ordinary target sampling row. Match by prompt ID, absolute position and
input token. Check target distributions against llama.cpp b13435 on the
same teacher history. Scheduling can change group widths and how many
verification rows run together, so compare both greedy IDs and full
distributions. Keep these transfers outside the timing runs.

Across twelve trained histories on 0.8B, 4B and 9B MTP models, both
builds generated identical eight-token continuations. All 105 target
and 50 draft score rows had matching input histories and greedy IDs.
Group-width changes altered the scores. The maximum parent-to-candidate
softmax total variation was 0.00323 on target rows and 0.00798 on draft
rows. Both builds matched all 96 independent target greedy
IDs and passed 95/96 distribution checks at cosine ≥0.995 and TV ≤0.10.
At the one miss on the 4B meeting transcript, cosine was 0.994698 on
the parent and 0.994480 on the candidate, with TV below 0.00021 on both.

The separate eleven-model CPU/Metal corpus passed its established
distribution checks at all 785 positions. Greedy IDs matched the
independent reference at 774 positions.

To reproduce the scheduling comparison with source text, use the
four-stream benchmark below. It assigns a different 1,280-token suffix
to each client. On 0.8B MTP the mean first delivery over three waves
fell from 2.708 s to 1.493 s, and mean completion moved from 3.345 s
to 3.297 s. Taking the median client within each wave gave averages of 2.976 s
and 3.156 s respectively. The existing benchmark with 512-token
suffixes covers prompts that already fit in one group after the fork.

```sh
GOAI_BENCH_QWEN35_GGUF=/path/to/Qwen3.5-0.8B-MTP-Q4_K_M.gguf \
  go test ./nlp/gpu -run '^$' -bench '^BenchmarkConcurrentQwen35MTPFirstToken$/reuse=true$' -benchtime=3x -count=1
```

## Stopping MTP where it loses, December 23, 2026

MTP pays only if a drafted cycle costs less than the ordinary steps it
replaces. The scheduler now measures both and stops drafting for a request
that has lost six ordinary steps (#2424). We compared four chat prompts
(code, prose, JSON, reasoning) of 160 output tokens at temperature zero, each
run once with and once without MTP in alternating order, eight pairs per
cell. The baseline is main at `c15501660`. M2 Pro 19-core GPU, 32 GiB,
otherwise idle. Cells are the speed with MTP relative to the speed without it.

| Model (Q4_K_M) | Streams | main, median | main, range | Gate, median | Gate, range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B | 1 | 0.73 | 0.64 to 0.93 | 0.94 | 0.85 to 1.00 |
| Qwen3.5-0.8B | 4 | 0.70 | 0.68 to 0.71 | 0.98 | 0.83 to 1.00 |
| Qwen3.5-4B | 1 | 1.12 | 0.87 to 1.16 | 1.08 | 0.96 to 1.12 |
| Qwen3.5-4B | 4 | 1.07 | 0.95 to 1.11 | 1.07 | 1.06 to 1.11 |

Every pair produced the same tokens. On 4B the prose prompt loses, and the
gate moves it from 0.87 to 0.96. The other three stay ahead. Their ratios are
up to four points lower with the gate. Part of that is the plain baseline,
which ran 3% faster in the second process; the rest is the ordinary step in
every 64 cycles. On 0.8B the lowest ratios come from the first
requests, before new ones skip MTP.

## Rejected drafts without a second pass, December 23, 2026

A profile of the batched MTP cycle (#2426) on Qwen3.5-4B Q4_K_M shows where
its time went. Each cell is a median in ms. The GPU was busy for all but about
2 ms of an accepted cycle, so merging submissions alone could not help much.

| Step of a cycle | 1 stream | 4 streams |
| --- | ---: | ---: |
| Draft | 3.8 | 4.2 |
| Copy the recurrent states | 0.7 | 2.4 |
| Verify | 27.1 | 28.6 |
| Copy the residuals for the next draft | 0.2 | 0.2 |
| After a rejection: restore and run the accepted rows again | 17.3 | 17.3 |
| Ordinary step, for comparison | 19.7 | 28.5 |

We first recorded the copies into the verification submission. That took
accepted cycles from four submissions to two, but changed their time by only
-1% with one stream and +1% with four.

The larger costs were the copy and the second pass (#2444). Verification now
reads the recurrent states without writing them and keeps the scan inputs of
its rows per layer. The next pass starts with the ordinary scan over the
accepted rows. It uses the same kernels and inputs in the same order, so no
closed-form update with different rounding is needed. Every cycle takes two
submissions.

| Cycle, ms | Before | After |
| --- | ---: | ---: |
| 1 stream, accepted | 32.7 | 32.3 |
| 1 stream, rejected | 50.7 | 32.3 |
| 4 streams, accepted | 36.5 | 34.9 |
| 4 streams, rejected | 54.4 | 34.8 |

The scan inputs take 67 MB on Qwen3.5-4B and 9B and 84 MB on
Qwen3.6-35B-A3B. The copies took 53 or 66 MB per drafting slot, within a
256 MiB budget that also limited how many slots could draft. That limit is
gone.

### Server throughput

gollama `main` at `a7d0b138b` against this change, four chat prompts of up to
200 output tokens at temperature zero, `--spec-type draft-mtp`. Cells are
decode tokens per second over all streams, medians of three interleaved
launches (two for 0.8B with four streams, one for eight streams). M2 Pro
19-core GPU, 32 GiB. Another process used the GPU in short bursts.

| Model (Q4_K_M) | Streams | Code | Prose | JSON | Reasoning |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 1 | 53.7 to 57.9 | 49.6 to 54.6 | 59.1 to 61.3 | 58.8 to 60.6 |
| Qwen3.5-4B | 4 | 128 to 207 | 117 to 188 | 134 to 210 | 127 to 212 |
| Qwen3.5-4B | 8 | 212 to 253 | 235 to 243 | 203 to 273 | 211 to 241 |
| Qwen3.5-0.8B | 1 | 174 to 175 | 176 to 182 | 180 to 184 | 188 to 187 |
| Qwen3.5-0.8B | 4 | 408 to 545 | 462 to 506 | 458 to 563 | 455 to 538 |

Without drafts, 4B decodes 52 tok/s with one stream and 137 to 144 with four.
MTP now reaches 1.05 to 1.18 times that speed with one stream and 1.4 to 1.6
times with four. On `main`, the gate stopped most drafts with four streams.

On 0.8B, one stream still decodes about 190 tok/s without drafts, so MTP
loses up to 10% there, about as much as on `main`. A first version of this
change was up to 7% slower than `main`. The gate compared drafts with an ordinary step of 5.6 ms, but without drafts a
lone stream records each step during the previous one and needs 5.3. The gate
now leaves the recording time out.

Prompt lookup (`--spec-type ngram-simple`) on Qwen3.5-9B went from 165.9 to
169.9 tok/s for a file edit with one stream. With three streams, two launches
gave 165.6 and 163.6 before and 226.4 and 172.6 after. Qwen3.6-35B-A3B stayed
level (142.2 to 143.1).

Most texts matched. One of four 4B streams differed in one of two runs of the
reasoning prompt, and two of four 0.8B streams differed on JSON. With drafts
turned off, one stream of four sometimes differed between launches as well:
the rows that share a pass depend on timing, and passes of different widths
round differently. The 35B-A3B edit differed with a single stream. There the
state after a rejection now comes from the verification pass and no longer
from a narrower second pass, which rounds differently.

## Up to three drafts per cycle, December 23, 2026

MTP drafted one token per cycle. It now runs the MTP head up to three times,
each time on its previous output, and verifies all drafts in one target pass
(#2435).

### What a deeper cycle costs

Medians on Qwen3.5-4B Q4_K_M, M2 Pro 19-core GPU. An ordinary step takes about
19 ms with one stream. A target pass costs about the same for two to eight
rows and then rises, because the matrix kernels take eight rows per weight
read. Each further draft adds one run of the MTP head, 3.8 ms for one stream.

| Rows in the target pass | 2 | 3 | 4 | 6 | 8 | 9 | 12 | 16 | 18 | 24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Target pass, ms | 28.5 | 27.4 | 28.3 | 29.2 | 30.2 | 33.8 | 43.7 | 44.5 | 55.3 | 56.3 |

A fixed depth is therefore wrong. Decode tokens per second by fixed depth,
Qwen3.5-4B, medians of two interleaved launches:

| Streams, prompt | Off | 1 | 2 | 3 |
| --- | ---: | ---: | ---: | ---: |
| 1, JSON | 52.0 | 61.2 | 76.5 | 83.4 |
| 1, prose | 52.0 | 54.0 | 60.6 | 58.0 |
| 4, code | 141.6 | 204.7 | 187.4 | 189.9 |
| 4, prose | 142.3 | 189.8 | 158.5 | 155.9 |

### How the depth is chosen

- Every stream may draft once, as before. Deeper drafts only fill the target
  pass to the next multiple of eight rows. When there is not room for all
  streams, they take turns. A first version preferred the streams with the
  best acceptance. The others fell behind, and three streams together ran 3%
  slower than with one draft each.
- The scheduler keeps the acceptance per request and draft position, and the
  cycle time per depth. It goes one deeper while that raises the expected
  tokens per second.
- After each ordinary comparison step, every 64 cycles, the next three cycles
  use depth one, two and three. This refreshes the costs and gives a refused
  depth another chance.
- The cache rows of the second and third draft come from the head's own
  output. When the target accepts them, the next draft pass writes them again
  from the target's residuals.

### Server throughput

One draft per cycle (`c815436e8`) against this change. Four chat prompts of up
to 300 output tokens at temperature zero, decode tokens per second over all
streams, medians of two interleaved launches.

| Model (Q4_K_M) | Streams | Code | Prose | JSON | Reasoning |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 1 | 33.9 to 41.2 | 32.9 to 35.7 | 36.6 to 52.3 | 35.3 to 49.6 |
| Qwen3.5-9B | 2 | 65.7 to 73.5 | 64.3 to 69.6 | 72.1 to 97.0 | 68.9 to 91.7 |
| Qwen3.5-4B | 1 | 56.9 to 70.1 | 54.0 to 60.3 | 61.6 to 81.6 | 59.3 to 77.9 |
| Qwen3.5-4B | 2 | 109.9 to 126.3 | 102.0 to 109.9 | 119.1 to 160.9 | 112.4 to 140.2 |
| Qwen3.5-4B | 3 | 157.5 to 166.2 | 146.5 to 149.6 | 173.7 to 195.3 | 162.4 to 171.7 |
| Qwen3.5-4B | 6 | 218.2 to 235.2 | 203.3 to 204.9 | 235.0 to 259.8 | 211.4 to 239.3 |
| Qwen3.5-0.8B | 1 | 179.2 to 181.9 | 180.5 to 180.4 | 181.4 to 183.8 | 185.5 to 182.6 |
| Qwen3.5-0.8B | 4 | 529 to 529 | 561 to 557 | 558 to 550 | 574 to 574 |

Four streams leave no room for deeper drafts. Without MTP, one stream decodes
31 tok/s on 9B, 52 on 4B and 191 on 0.8B. On 0.8B, MTP still loses about 5%
with one stream.

Most texts match decoding without drafts, as with one draft per cycle. One
4B stream on prose picked another token. Of six, two did so before and after
this change. Passes of different widths round differently.

### DFlash2 with a confidence cutoff

The rejection of DFlash2 above allowed twelve drafts without a cutoff. This
retest uses llama.cpp b13132, the same Q4_K_M target and drafter, one stream,
the four prompts above and one run per cell. The flags are
`--spec-type draft-dflash2 --spec-draft-n-max N --spec-draft-p-min P`, or
`--spec-type draft-mtp --spec-draft-n-max N`.

| llama.cpp, tok/s | Code | Prose | JSON | Reasoning |
| --- | ---: | ---: | ---: | ---: |
| No speculation | 30.0 | 29.8 | 29.9 | 29.8 |
| MTP, N 1 | 27.4 | 26.3 | 30.2 | 29.4 |
| MTP, N 2 | 31.7 | 29.5 | 37.9 | 37.8 |
| MTP, N 3 | 32.3 | 29.7 | 42.7 | 41.7 |
| DFlash2, N 3, P 0 | 34.0 | 27.8 | 42.4 | 42.5 |
| DFlash2, N 4, P 0.6 | 31.8 | 26.0 | 48.8 | 46.6 |
| DFlash2, N 8, P 0.6 | 30.4 | 23.7 | 52.1 | 45.8 |
| DFlash2, N 8, P 0.8 | 26.6 | 22.1 | 54.1 | 41.9 |
| DFlash2, N 12, P 0.8 | 25.0 | 20.8 | 52.7 | 41.8 |
| DFlash2, N 12, P 0 | 25.5 | 18.4 | 47.4 | 46.4 |

The cutoff helps DFlash2, but its best setting is only 2% ahead of MTP with
three drafts in the geometric mean, and 12% behind on prose. It needs another
1.2 GB of weights, so goai does not implement it.

A cutoff for the MTP head was not worth it either. On Qwen3.5-4B, llama.cpp
decoded code, prose and the reasoning prompt at 59, 48 and 69 tok/s with three
drafts and no cutoff. Cutoffs of 0.4 and 0.6 gave 57 to 58, 47 to 49 and 67 to
68. Up to six drafts with a cutoff of 0.6 gave 59, 47 and 75.
