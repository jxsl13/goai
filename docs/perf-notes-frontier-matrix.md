# Paired Metal serving measurements on the M2 Pro

On 18 December 2026 the [paired probe](inference-performance-method.md#repeat-the-paired-metal-comparison)
ran on a 19-core GPU with 32 GiB unified memory. Each process served
one or four slots of 6656 tokens. The 120 measured requests all reported
zero cached tokens and returned 128 text chunks each. The two samples
per engine show the direction of a gap. Small differences need more runs.

## Where to optimize

1. **DeepSeek long-prompt prefill** has the largest end-to-end gap.
   At four streams GoAI generated 9.08 tokens/s overall versus 10.54.
   The high decode ratio includes differences in when each server
   starts decoding while other requests are still in prefill. Use the
   aggregate column for capacity planning.
2. **Qwen3.6 prefill** also trails. At one stream and 6400 input tokens
   GoAI processed 559 prompt tokens/s versus 587. Faster decode narrowed
   the end-to-end gap to 2.3%.
3. **Dense Qwen3.8** led on aggregate throughput in all four cases.
   At four streams and 6400 input tokens its median time to first text
   still trailed. Check scheduling before tuning a matrix kernel.

The short four-stream Qwen prompts produced different text across GoAI
repeats for three of four MoE requests and one of four dense requests.
All long-prompt outputs matched across both engines and repeats. Use
fixed histories and compare full logits for kernel correctness.

## Paired ratios

GoAI / llama.cpp on Apple M2 Pro with 128 output tokens.

- GoAI `gollama 205d0b49e5605199438508c0a9610b59a3125ff9 (go1.27.5)`
- llama.cpp `version: 1.2.0-dev (build 13435, commit 0c93da0d7)`

| Model | Input | Streams | Prefill | Decode | Aggregate | GoAI repeat | Peer repeat | Cross-engine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek-V2-Lite-Chat.Q4_K_M.gguf | 600 | 1 | 0.887× | 1.018× | 0.974× | 1/1 | 1/1 | 2/2 |
| DeepSeek-V2-Lite-Chat.Q4_K_M.gguf | 6400 | 1 | 0.790× | 1.383× | 0.879× | 1/1 | 1/1 | 2/2 |
| DeepSeek-V2-Lite-Chat.Q4_K_M.gguf | 600 | 4 | 0.766× | 1.328× | 1.081× | 4/4 | 4/4 | 8/8 |
| DeepSeek-V2-Lite-Chat.Q4_K_M.gguf | 6400 | 4 | 0.512× | 3.286× | 0.862× | 4/4 | 4/4 | 8/8 |
| Qwen3.6-35B-A3B-UD-Q4_K_M.gguf | 600 | 1 | 0.823× | 1.181× | 1.056× | 1/1 | 1/1 | 0/2 |
| Qwen3.6-35B-A3B-UD-Q4_K_M.gguf | 6400 | 1 | 0.953× | 1.065× | 0.977× | 1/1 | 1/1 | 2/2 |
| Qwen3.6-35B-A3B-UD-Q4_K_M.gguf | 600 | 4 | 0.899× | 1.187× | 1.000× | 1/4 | 4/4 | 1/8 |
| Qwen3.6-35B-A3B-UD-Q4_K_M.gguf | 6400 | 4 | 0.746× | 1.904× | 0.980× | 4/4 | 4/4 | 8/8 |
| Qwen3.8-27B-Q4_K_M.gguf | 600 | 1 | 1.025× | 1.050× | 1.042× | 1/1 | 1/1 | 2/2 |
| Qwen3.8-27B-Q4_K_M.gguf | 6400 | 1 | 1.057× | 1.021× | 1.050× | 1/1 | 1/1 | 2/2 |
| Qwen3.8-27B-Q4_K_M.gguf | 600 | 4 | 1.117× | 1.116× | 1.097× | 3/4 | 4/4 | 3/8 |
| Qwen3.8-27B-Q4_K_M.gguf | 6400 | 4 | 0.814× | 2.538× | 1.069× | 4/4 | 4/4 | 8/8 |

Aggregate includes queueing and prefill. Each rate averages the two paired ratios.
The last three columns count exact output text matches for identical prompt IDs.

## Checkpoint SHA-256

| Model | SHA-256 |
|---|---|
| DeepSeek-V2-Lite-Chat | `5d33e5f045c7a03351c319aafc8afdad94b69d07bb68f36dc9bb5af340b343a4` |
| Qwen3.6-35B-A3B | `ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61` |
| Qwen3.8-27B | `53c76c79094c8f908c185c12a7b341454be014f18bf43f140c4589890657c8cb` |

## Direct expert stores

A separate experiment replaced the shared output tile and two barriers
in the grouped expert kernel with two direct float stores per lane.
The full-tile fast path stayed unchanged. Run
`BenchmarkMetalExpertPrefill` for 32 iterations twice per process in
baseline, candidate, candidate, baseline order with fixed synthetic routing.
At 512 rows median layer time went from 11.648 to 11.666 ms on Qwen3.6
and from 15.404 to 15.406 ms on DeepSeek. At 128 rows both slowed by
more than 2%. The candidate was discarded.

## Prefill while another stream is paused

On `3910d6225` a slow consumer could fill its output buffer and prevent
its next decode row from running. The scheduler still applied the mixed
prompt/decode limit to other requests. With a 512-row prompt budget and
a 32-row mixed limit, a fresh 2,048-token request took 64 prefill passes
in place of four. The revised scheduler chooses the limit from the decode
rows selected for the current pass. Reading from the paused stream makes
it eligible again.

On the 19-core M2 Pro, start a two-slot DeepSeek-V2-Lite-Chat Q4_K_M
scheduler with paged F16 KV, speculation off and prompt reuse disabled.
Leave one token unread on the first stream. Submit a report or code
prompt to the other slot and measure wall time from submission through
the first output token. Drain the first stream afterward. Run the
parent, candidate, candidate and parent in fresh processes. Each cell
contains the median of four observations across the two input texts.

| Fresh tokens | Parent, paused reader (s) | Revised, paused reader (s) | Revised, request alone (s) |
| ---: | ---: | ---: | ---: |
| 128 | 0.540 | 0.240 | 0.242 |
| 512 | 2.042 | 0.639 | 0.639 |
| 2,048 | 8.434 | 2.802 | 2.811 |

Compare the final prompt logits and four fixed continuation rows. All 30
revised full-vocabulary rows matched the parent's standalone request
byte for byte. All 48 rows checked on the resumed reader also matched
the parent. Against llama.cpp b13435 with F16 KV, both paused-reader
builds passed cosine ≥0.995 and total variation ≤0.10 on 25/30 rows.
The parent matched 29 peer top tokens and the revision matched 28.
The five discrepancies against the distribution gates on the revised
path also occur when running its prompt alone.

For the loopback HTTP check, hold one streaming response writer after
its first text flush. Verify that its scheduler buffer is full before
sending each 2,048-token prompt. Across two suffix texts and two fresh
processes per build, the median time to first text fell from 8.410 to
2.800 s. The complete response with four output tokens fell from 8.456
to 2.846 s. Every foreground request reported zero cached tokens.
The foreground texts and the resumed 16-token response matched in all
four processes. With the writer running normally and no competing
request, median first-text latency was 2.806 s on both builds.

Set `GOAI_BENCH_DEEPSEEK_GGUF` to the checkpoint to repeat the scheduler
benchmark. To measure a historical revision, use the same benchmark driver
on that revision.

```sh
go test ./nlp/gpu -run '^$' -bench '^BenchmarkDeepSeekMetalPausedStream$' -benchtime=2x -count=2
```

### How much of the four-stream gap is scheduling?

On the same machine and parent, release four clients together, each with
6,400 fresh report tokens and 128 greedy outputs. All 16 responses in
this sweep had zero cached tokens and the requested output count.
Each row is one server process. First-text times are sorted within the
batch; the final column includes decoding through the last response.

| Engine and slots | First-text times across clients (s) | Batch elapsed (s) |
| --- | --- | ---: |
| GoAI, 1 | 11.6, 25.3, 38.9, 52.6 | 54.8 |
| GoAI, 2 | 23.1, 23.1, 49.6, 49.6 | 53.0 |
| GoAI, 4 | 45.1, 45.1, 48.4, 48.4 | 53.7 |
| llama.cpp b13435, 4 | 11.9, 21.3, 30.8, 39.3 | 48.6 |

A separate experiment shared only the final prefill chunks among live
DeepSeek prompts of similar length. For four 2,048-token requests and
32 output tokens each, it removed 32 mixed iterations. Elapsed time in
one pair fell from 16.06 to 12.36 s, while the earliest first text moved
from 9.10 to 11.24 s. In a separate fixed-history replay with four
1,024-token requests, two of 40 complete logit rows exceeded 0.10 total
variation against stock and one changed top token. That replay included
readers drained in sequence. Keep the existing chunk order for this
workload. The paused-reader change above preserves the ordinary standalone
schedule when the other slot cannot decode.

## Resolve the prefill limit before comparing MoE kernels

On `55c76bc91`, the same Qwen3.6-35B-A3B UD-Q4_K_M binary reported
20.96 GiB of available host memory in one process and 24.15 GiB in
another. The recommended Metal working set was 24.96 GiB in both.
An earlier launch with the default 1 GiB margin could not fit the full
8,192-token slot. The two measured launches used an explicit zero-MiB
margin and the same context. GoAI fitted 32 and 512 prefill rows,
respectively. Startup logs now explain a reduction from the requested
standalone width. The benchmark records the effective limits separately
from the arguments. [Apple's GPU working-set estimate](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize)

With a 2,048-token prompt, these two GoAI runs delivered first text in
9.484 and 3.237 s. The adjacent llama.cpp controls took 3.335 and
3.318 s. Averaging the paired prefill ratios would report 0.688×.
The actual comparisons were 0.352× at 32 GoAI rows and 1.025× at
512. For this checkpoint and one F16 slot, `MinimumMetalBudget`
returned 20.95568 GiB at 32 rows and 21.05159 GiB at 512, about
98 MiB apart.

### Repeat the owner's fixed histories at 512 rows

On the 19-core M2 Pro, replay the 64-, 512-, 2,048- and 6,144-token
library-report inputs with the essay suffix from issue #2320. Keep one
slot, context 8,192, F16 KV, cold prompt caches, speculation off and 16
greedy output tokens. GoAI calibration is off. Set both batch limits
to 512 and check both servers' startup records. GoAI Qwen retains the
zero-MiB fit margin used above. For each model run GoAI, llama.cpp
b13435, llama.cpp, GoAI in fresh processes, warming each on 96 tokens
first. Rates are input tokens divided by time to first nonempty text.
The ranges span the two runs, and the ratio averages the adjacent pairs.

| Model | Input | GoAI tokens/s, median (range) | llama.cpp tokens/s, median (range) | Ratio | Matching texts across pairs |
|---|---:|---:|---:|---:|---:|
| Qwen3.6-35B-A3B | 64 | 122.0 (120.1–123.9) | 241.3 (240.5–242.0) | 0.506× | 0/2 |
| Qwen3.6-35B-A3B | 512 | 621.5 (614.1–629.0) | 587.6 (587.4–587.9) | 1.058× | 2/2 |
| Qwen3.6-35B-A3B | 2,048 | 638.0 (637.8–638.2) | 615.9 (615.6–616.3) | 1.036× | 2/2 |
| Qwen3.6-35B-A3B | 6,144 | 595.3 (594.7–595.9) | 586.0 (585.8–586.1) | 1.016× | 2/2 |
| DeepSeek-V2-Lite | 64 | 331.5 (329.9–333.1) | 369.5 (369.2–369.9) | 0.897× | 2/2 |
| DeepSeek-V2-Lite | 512 | 788.7 (788.4–788.9) | 838.5 (838.1–838.8) | 0.941× | 0/2 |
| DeepSeek-V2-Lite | 2,048 | 731.2 (731.0–731.4) | 796.7 (795.7–797.8) | 0.918× | 2/2 |
| DeepSeek-V2-Lite | 6,144 | 565.7 (565.7–565.8) | 690.7 (690.6–690.7) | 0.819× | 2/2 |

On a separate 64-token repeat screen, Qwen's first text after the
96-token warm-up took 0.272–0.274 s and the next identical uncached
request took 0.263–0.264 s. The slower first 64-token measurement in the
table did not repeat in that screen. At 6,144 tokens DeepSeek still
trailed the peer at a matched width. Earlier causal replay localized
most of that gap to attention. [Fresh DeepSeek attribution](perf-notes-mla.md#attributing-the-fresh-prefill-gap)

On the same four DeepSeek prompt histories, teacher-force four more
input IDs and compare all 20 full-vocabulary rows against b13435 with
512-row F16 batches. All 20 passed the distribution gate, with minimum
cosine 0.99572 and maximum TV 0.07971. Nineteen greedy IDs agreed.
The mapped-embedding lifetime change reproduced all 20 Go rows exactly.

### Cross the width and kernel changes

At an explicit width of 64, GoAI took 8.028 s to reach first text on the
2,048-token Qwen request. Its existing 96- and 112-row paths took
5.865 and 5.516 s in single-process screens. Teacher-force four more IDs
on nine distinct report and transcript histories, and compare all five
vocabulary rows per case. Against the 64-row schedule, width 112 matched
44/45 greedy IDs and passed 37/45 distributions at cosine ≥0.995 and
softmax TV ≤0.10. Maximum TV was 0.623. Against independent llama.cpp
F16, both widths matched 43/45 greedy IDs. Distribution passes moved
from 36/45 to 35/45.

Then hold 64 rows fixed and enable the existing grouped expert and FP32
Q8 products independently below their current threshold. First-text times
were 7.336 s for grouped experts, 7.706 s for Q8 and 7.020 s for both.
The combination changed two of 45 parent greedy IDs, with maximum TV
0.680. At 32 rows, grouping experts alone slowed the same request from
9.451 to 11.280 s. These results rule out enabling those trials across
the small-row range. They also show why matching final text alone is
insufficient when selecting a different prefill width.

A separate control ran `debug.FreeOSMemory` between two startup host
samples. The runtime's `HeapReleased` counter increased by over
100 MiB in each process. Both host-availability samples
changed by less than 1 MiB and the fitted width stayed at 64. Use the
actual host and device budget to check whether a collection changes fit.


### Repeat with reconstructed DeepSeek serving KV

Repeat the owner's four fixed token histories on the M2 Pro with the
serving implementation from [PR #2411](https://github.com/jxsl13/goai/pull/2411).
Use one slot, context 8,192, batch and microbatch 512, zero cache hits,
speculation off and 16 greedy outputs. Run each engine twice in GoAI,
llama.cpp b13435, llama.cpp, GoAI order, with a 96-token warmup per
process. On GoAI disable calibration, select
`--mla-cache reconstructed` for DeepSeek-V2-Lite Q4_K_M and retain
the prior zero-MiB fit margin and ordinary F16 pool for Qwen3.6-35B-A3B
UD-Q4_K_M. Both GoAI startup plans reported the requested 512 rows.
The metric is input tokens divided by seconds to first nonempty text.

| Model | Input tokens | GoAI tokens/s, median (range) | llama.cpp tokens/s, median (range) | GoAI / peer | Matching 16-token texts |
|---|---:|---:|---:|---:|---:|
| Qwen3.6-35B-A3B | 64 | 211.6 (207.5–215.7) | 240.3 (239.7–240.8) | 0.881× | 0/2 |
| Qwen3.6-35B-A3B | 512 | 621.4 (615.1–627.6) | 587.5 (587.2–587.9) | 1.058× | 2/2 |
| Qwen3.6-35B-A3B | 2,048 | 638.5 (638.0–638.9) | 615.8 (614.9–616.8) | 1.037× | 2/2 |
| Qwen3.6-35B-A3B | 6,144 | 595.9 (595.7–596.2) | 585.9 (585.8–586.0) | 1.017× | 2/2 |
| DeepSeek-V2-Lite | 64 | 335.4 (334.7–336.1) | 369.5 (369.4–369.6) | 0.908× | 2/2 |
| DeepSeek-V2-Lite | 512 | 821.0 (820.2–821.8) | 836.9 (835.6–838.2) | 0.981× | 0/2 |
| DeepSeek-V2-Lite | 2,048 | 800.8 (799.6–802.1) | 797.9 (797.6–798.2) | 1.004× | 2/2 |
| DeepSeek-V2-Lite | 6,144 | 691.5 (691.4–691.6) | 690.9 (690.8–691.0) | 1.001× | 2/2 |

On the 6,144-token DeepSeek report, the earlier compact comparison
measured 565.7 tokens/s against 690.7. Reconstructed KV brought the
two engines within 1% at both 2,048 and 6,144 tokens. At 64 tokens both
GoAI families still reached first text later. The full response text
also differed on DeepSeek at 512 tokens and Qwen at 64 tokens in both
process pairs. The layout costs and the time through concurrent
requests are measured separately in the [serving layout comparison](perf-notes-mla.md#reconstructed-kv-in-the-http-server).

#### Locate the first differing output

Request the reference server's generated token IDs with `return_tokens`
on its completion endpoint. Decode GoAI's free-running IDs and check
that both engines reproduce their own timed HTTP text digests. Replay
the reference tokens through the GoAI scheduler and the b13435 model
graph at the same context and batch limits. Save all 16 vocabulary
rows per case. Compare raw scores, then mask each server's actual
end-of-generation IDs before selecting the greedy token. Confirm that
both selections reproduce the live IDs up to and including the fork.
[llama.cpp completion options](https://github.com/ggml-org/llama.cpp/blob/b13435/tools/server/README.md)

On Qwen's 64-token prompt both raw graphs ranked EOS first at the prompt
boundary. Both HTTP servers masked the same five IDs. Their first
different output was token **11**, where GoAI selected 2250 and
llama.cpp selected 1330. Their respective winning margins over the other ID were
0.0030 and 0.0310 logits. Total variation after masking was 0.01327.
All 16 raw rows passed the established distribution checks, and 15
masked greedy choices agreed on the reference history.

On DeepSeek's 512-token prompt the first difference was token **10**, where
GoAI selected 11623 and llama.cpp selected 12898. The respective
margins were 0.16959 and 0.00645 logits, with masked total variation
0.03359. Compact GoAI also selected 11623 on that history. A separate
difference occurred at the **prompt end**. Reconstructed KV gave cosine
0.99445 and total variation 0.00102 against the reference, missing the
0.995 cosine threshold. Compact KV passed there at 0.99572. Across
the 16 reference-history rows, reconstructed passed 15 distributions
and compact passed all 16. Both matched 15 reference greedy choices.
