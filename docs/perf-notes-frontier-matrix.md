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
