# M2 Pro multi-turn agent serving sweep

Each case sends 64 three-turn conversations with a 4,096-token shared
prefix and a 200-token output budget per turn. Engines ran one at a time.
The sweep used Python 3.12.14 and Transformers 5.27.1. Use the recorded
engine revisions to reproduce these results.

[Agent benchmark command and engine manifest](../internal/benchcompare/serving.md#reproduce-the-serving-comparison)

Machine: `macOS-27.0.1-arm64-arm-64bit`.
Poisson arrivals at 32.0 jobs/s, seed 1867, 64 jobs per run, context limit 9216.
CPU: Apple M2 Pro; memory: 34359738368 bytes.

TTFT and E2E include client queueing; ITL measures inter-event gaps.
Peak sampled RSS of server and descendants; shared pages may be counted twice.

- goai llama.go bafca3602a93a56d289fc911f23880374e5c6586 (go1.27.5) / 6 GiB KV pool with `Qwen3.5-9B-Q4_K_M.gguf sha256:03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`.
- llama.cpp b13171 (88405c1af) with `Qwen3.5-9B-Q4_K_M.gguf sha256:03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`. Shared context pool ceiling 196,608 tokens.
- vllm-metal 0.35.0.dev20261213145211 / vLLM 0.35.0 with `mlx-community/Qwen3.5-9B-4bit@8b2b98c00a6b4d291155e4890773ca8f769aee53`.

| Workload | Concurrency cap | Peak workers | Engine | Success / planned | Requests/s | Output tok/s | Input tok | TTFT p50/p99 ms | ITL p50/p99 ms | TPOT p50/p99 ms | E2E p99 ms | Peak RSS MiB |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| agent | 1 | 1 | goai | 192/192 | 0.2 | 23.4 | 4313.0 | 1538.3 / 1071496.4 | 35.3 / 38.6 | 35.0 / 36.9 | 1076640.2 | 3726.3 |
| agent | 1 | 1 | llama.cpp | 192/192 | 0.2 | 25.3 | 4313.0 | 787.8 / 1046367.1 | 35.3 / 39.8 | 35.1 / 38.7 | 1051507.3 | 6410.4 |
| agent | 1 | 1 | vllm-metal | 192/192 | 0.1 | 17.5 | 4328.0 | 3157.2 / 1865218.6 | 39.4 / 132.1 | 39.1 / 121.0 | 1871607.6 | 13453.8 |
| agent | 2 | 2 | llama.cpp | 192/192 | 0.2 | 28.2 | 4313.0 | 963.3 / 923566.4 | 60.3 / 165.8 | 63.7 / 69.1 | 933624.2 | 7295.8 |
| agent | 2 | 2 | vllm-metal | 192/192 | 0.1 | 25.3 | 4328.0 | 3211.9 / 1302142.7 | 52.9 / 58.4 | 64.2 / 77.7 | 1312880.8 | 11787.8 |
| agent | 2 | 2 | goai | 192/192 | 0.2 | 26.6 | 4313.0 | 2436.4 / 943162.2 | 56.1 / 221.8 | 61.1 / 77.8 | 952446.9 | 3017.0 |
| agent | 4 | 4 | vllm-metal | 192/192 | 0.2 | 31.5 | 4328.0 | 3273.9 / 1018710.3 | 75.2 / 2190.0 | 108.8 / 132.9 | 1039056.9 | 13802.0 |
| agent | 4 | 4 | goai | 192/192 | 0.3 | 39.5 | 4313.0 | 2975.9 / 624697.8 | 61.3 / 245.0 | 83.9 / 114.3 | 636986.3 | 3035.7 |
| agent | 4 | 4 | llama.cpp | 192/192 | 0.3 | 42.1 | 4313.0 | 1038.5 / 605559.0 | 68.7 / 535.1 | 79.9 / 130.7 | 617224.0 | 8697.4 |
| agent | 8 | 8 | goai | 192/192 | 0.3 | 34.7 | 4313.0 | 24017.2 / 676150.1 | 67.1 / 230.0 | 69.0 / 138.7 | 686417.2 | 3298.8 |
| agent | 8 | 8 | llama.cpp | 192/192 | 0.4 | 52.7 | 4313.0 | 1560.2 / 466326.7 | 81.0 / 651.5 | 111.8 / 511.3 | 484509.4 | 11486.5 |
| agent | 8 | 8 | vllm-metal | 192/192 | 0.2 | 38.9 | 4328.0 | 3350.7 / 777480.6 | 101.5 / 2495.5 | 183.0 / 223.8 | 810712.4 | 13818.9 |
| agent | 16 | 16 | llama.cpp | 192/192 | 0.3 | 43.6 | 4313.0 | 2249.6 / 533368.7 | 146.0 / 1563.9 | 230.0 / 1298.0 | 571172.8 | 13200.0 |
| agent | 16 | 16 | vllm-metal | 192/192 | 0.2 | 35.8 | 4328.0 | 5095.9 / 755587.9 | 246.9 / 2607.7 | 401.7 / 514.1 | 833933.6 | 13821.9 |
| agent | 16 | 16 | goai | 192/192 | 0.3 | 46.7 | 4313.0 | 37823.7 / 445098.0 | 114.6 / 275.2 | 123.6 / 192.6 | 462142.1 | 3799.3 |
| agent | 64 | 64 | vllm-metal | 192/192 | 0.2 | 28.3 | 4328.0 | 56406.5 / 151299.0 | 934.3 / 9171.9 | 1952.7 / 2921.3 | 628059.3 | 13808.5 |
| agent | 64 | 64 | goai | 192/192 | 0.5 | 66.2 | 4313.0 | 78698.5 / 127713.4 | 386.5 / 596.6 | 391.1 / 419.8 | 194769.0 | 6599.8 |
| agent | 64 | 64 | llama.cpp | 0/192 | 0.0 | 0.0 | — | — / — | — / — | — / — | — | 16296.2 |

Rate and latency cells are medians across runs. Peak RSS is the largest sample across runs.

At cap 64, GoAI and vLLM-Metal completed all 192 planned turns. GoAI
delivered 66.2 output tokens/s at 6,600 MiB peak sampled RSS, compared
with 28.3 output tokens/s and 13,809 MiB for vLLM-Metal. vLLM-Metal
had the lower median TTFT at this cap, 56.4 s versus GoAI's 78.7 s.
At cap 8, llama.cpp had the highest measured output throughput at
52.7 tokens/s.

The cap-64 llama.cpp requests exhausted the configured 196,608-token
F16 cache. All 64 first turns returned context-size errors, so the 128
follow-up turns were skipped. The row measures capacity under that cache
setting. A separately configured Q8_0 cache run is tracked in
[#1867](https://github.com/jxsl13/goai/issues/1867).

## Multi-turn diagnostics

Request TTFT starts at HTTP submission and includes queueing inside the server. Cache misses count requests whose reported cached-token count is zero. Cache reuse is the fraction of reported prompt tokens reused. Missing cache telemetry is excluded.

| Workload | Concurrency cap | Engine | Turn | Success / planned | Client queue p50/p99 ms | Request TTFT p50/p99 ms | TPOT p50/p99 ms | Cache misses / reported | Cached prompt tokens |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| agent | 1 | goai | 1 | 64/64 | 552588.0 / 1087658.9 | 369.6 / 13560.5 | 35.0 / 35.8 | 1/64 | 97.2% |
| agent | 1 | goai | 2 | 64/64 | 0.0 / 0.0 | 1043.5 / 1174.4 | 34.9 / 37.0 | 0/64 | 95.0% |
| agent | 1 | goai | 3 | 64/64 | 0.0 / 0.0 | 1538.3 / 1758.5 | 35.3 / 36.1 | 0/64 | 92.5% |
| agent | 1 | llama.cpp | 1 | 64/64 | 548663.4 / 1061427.6 | 216.1 / 13891.9 | 35.0 / 39.1 | 1/64 | 97.8% |
| agent | 1 | llama.cpp | 2 | 64/64 | 0.0 / 0.0 | 787.8 / 887.3 | 35.0 / 36.9 | 0/64 | 96.1% |
| agent | 1 | llama.cpp | 3 | 64/64 | 0.0 / 0.0 | 677.9 / 880.0 | 35.3 / 38.7 | 0/64 | 97.1% |
| agent | 1 | vllm-metal | 1 | 64/64 | 1001220.8 / 1891485.3 | 2229.7 / 17776.4 | 38.8 / 111.0 | — | — |
| agent | 1 | vllm-metal | 2 | 64/64 | 0.0 / 0.0 | 3156.7 / 6395.5 | 39.1 / 121.0 | — | — |
| agent | 1 | vllm-metal | 3 | 64/64 | 0.0 / 0.0 | 1555.8 / 3931.9 | 39.6 / 135.2 | — | — |
| agent | 2 | llama.cpp | 1 | 64/64 | 490628.1 / 944810.0 | 376.1 / 27866.1 | 63.8 / 69.5 | 2/64 | 96.2% |
| agent | 2 | llama.cpp | 2 | 64/64 | 0.0 / 0.0 | 962.0 / 1101.3 | 61.6 / 67.0 | 0/64 | 96.1% |
| agent | 2 | llama.cpp | 3 | 64/64 | 0.0 / 0.0 | 884.4 / 1661.8 | 64.2 / 68.4 | 0/64 | 97.0% |
| agent | 2 | vllm-metal | 1 | 64/64 | 637439.7 / 1302755.2 | 2275.3 / 19776.5 | 65.3 / 81.5 | — | — |
| agent | 2 | vllm-metal | 2 | 64/64 | 0.0 / 0.0 | 3211.9 / 6207.3 | 62.0 / 77.7 | — | — |
| agent | 2 | vllm-metal | 3 | 64/64 | 0.0 / 0.0 | 1601.1 / 3216.3 | 61.6 / 71.7 | — | — |
| agent | 2 | goai | 1 | 64/64 | 482639.7 / 970659.3 | 490.5 / 13960.8 | 66.9 / 75.9 | 1/64 | 97.2% |
| agent | 2 | goai | 2 | 64/64 | 0.0 / 0.0 | 1599.5 / 1735.6 | 57.0 / 80.2 | 0/64 | 95.0% |
| agent | 2 | goai | 3 | 64/64 | 0.0 / 0.0 | 2436.4 / 3147.8 | 62.5 / 77.8 | 0/64 | 92.4% |
| agent | 4 | vllm-metal | 1 | 64/64 | 492513.7 / 1027503.1 | 2334.9 / 23786.1 | 115.9 / 132.9 | — | — |
| agent | 4 | vllm-metal | 2 | 64/64 | 0.0 / 0.0 | 3273.7 / 6081.3 | 112.4 / 139.7 | — | — |
| agent | 4 | vllm-metal | 3 | 64/64 | 0.0 / 0.1 | 1657.2 / 3632.4 | 104.5 / 129.5 | — | — |
| agent | 4 | goai | 1 | 64/64 | 310168.4 / 633769.3 | 561.5 / 14336.2 | 83.9 / 101.0 | 1/64 | 97.2% |
| agent | 4 | goai | 2 | 64/64 | 0.0 / 0.0 | 1781.4 / 4238.6 | 87.4 / 114.3 | 0/64 | 95.0% |
| agent | 4 | goai | 3 | 64/64 | 0.0 / 0.0 | 2717.3 / 5288.6 | 82.8 / 119.0 | 0/64 | 92.4% |
| agent | 4 | llama.cpp | 1 | 64/64 | 328188.4 / 611276.1 | 439.9 / 56475.2 | 79.4 / 170.0 | 4/64 | 93.1% |
| agent | 4 | llama.cpp | 2 | 64/64 | 0.0 / 0.0 | 1036.9 / 2230.3 | 81.9 / 91.2 | 0/64 | 96.1% |
| agent | 4 | llama.cpp | 3 | 64/64 | 0.0 / 0.0 | 953.2 / 1717.7 | 79.0 / 91.7 | 0/64 | 97.1% |
| agent | 8 | goai | 1 | 64/64 | 301753.9 / 666677.5 | 15150.0 / 26529.0 | 68.9 / 85.4 | 8/64 | 86.4% |
| agent | 8 | goai | 2 | 64/64 | 0.0 / 0.0 | 19178.3 / 22046.6 | 74.6 / 126.8 | 8/64 | 83.1% |
| agent | 8 | goai | 3 | 64/64 | 0.0 / 0.0 | 25828.9 / 29313.0 | 97.6 / 138.7 | 8/64 | 80.9% |
| agent | 8 | llama.cpp | 1 | 64/64 | 270007.9 / 466944.4 | 515.4 / 113514.8 | 110.1 / 568.7 | 8/64 | 86.9% |
| agent | 8 | llama.cpp | 2 | 64/64 | 0.0 / 0.0 | 1125.5 / 2537.9 | 119.7 / 143.4 | 0/64 | 96.1% |
| agent | 8 | llama.cpp | 3 | 64/64 | 0.0 / 0.0 | 1060.3 / 2103.1 | 102.9 / 132.1 | 0/64 | 97.1% |
| agent | 8 | vllm-metal | 1 | 64/64 | 355106.2 / 780345.7 | 2403.1 / 31902.1 | 199.8 / 222.2 | — | — |
| agent | 8 | vllm-metal | 2 | 64/64 | 0.0 / 0.1 | 3348.4 / 11561.5 | 186.9 / 231.0 | — | — |
| agent | 8 | vllm-metal | 3 | 64/64 | 0.0 / 0.0 | 1727.3 / 4528.4 | 169.4 / 196.0 | — | — |
| agent | 16 | llama.cpp | 1 | 64/64 | 335628.2 / 536951.0 | 1198.8 / 228538.1 | 230.1 / 1400.3 | 16/64 | 74.5% |
| agent | 16 | llama.cpp | 2 | 64/64 | 0.0 / 0.0 | 1956.1 / 4049.8 | 250.9 / 295.5 | 0/64 | 96.1% |
| agent | 16 | llama.cpp | 3 | 64/64 | 0.0 / 0.0 | 1406.1 / 3571.4 | 200.1 / 277.5 | 0/64 | 97.1% |
| agent | 16 | vllm-metal | 1 | 64/64 | 283705.5 / 764041.0 | 4732.7 / 48306.3 | 453.9 / 504.9 | — | — |
| agent | 16 | vllm-metal | 2 | 64/64 | 0.0 / 0.1 | 4323.5 / 14818.8 | 424.0 / 527.8 | — | — |
| agent | 16 | vllm-metal | 3 | 64/64 | 0.0 / 0.1 | 2254.8 / 5096.2 | 374.8 / 412.9 | — | — |
| agent | 16 | goai | 1 | 64/64 | 160410.8 / 434147.2 | 16804.8 / 34064.9 | 115.0 / 128.6 | 4/64 | 92.6% |
| agent | 16 | goai | 2 | 64/64 | 0.0 / 0.0 | 28570.2 / 31987.3 | 128.6 / 168.1 | 4/64 | 89.1% |
| agent | 16 | goai | 3 | 64/64 | 0.0 / 0.0 | 41240.9 / 46144.2 | 151.4 / 192.6 | 4/64 | 86.6% |
| agent | 64 | vllm-metal | 1 | 64/64 | 9.5 / 17.6 | 90140.5 / 151330.3 | 1795.4 / 2943.3 | — | — |
| agent | 64 | vllm-metal | 2 | 64/64 | 0.0 / 0.1 | 78369.8 / 121441.1 | 2177.6 / 2481.8 | — | — |
| agent | 64 | vllm-metal | 3 | 64/64 | 0.0 / 0.0 | 15128.1 / 23887.5 | 1497.7 / 2384.0 | — | — |
| agent | 64 | goai | 1 | 64/64 | 9.0 / 10.4 | 29090.0 / 29962.8 | 391.1 / 391.1 | 1/64 | 97.2% |
| agent | 64 | goai | 2 | 64/64 | 0.0 / 0.1 | 78698.5 / 83088.7 | 398.7 / 409.7 | 1/64 | 93.5% |
| agent | 64 | goai | 3 | 64/64 | 0.0 / 0.0 | 122257.2 / 128070.9 | 415.0 / 420.5 | 1/64 | 91.0% |
| agent | 64 | llama.cpp | 1 | 0/64 | — / — | — / — | — / — | — | — |
| agent | 64 | llama.cpp | 2 | 0/64 | — / — | — / — | — / — | — | — |
| agent | 64 | llama.cpp | 3 | 0/64 | — / — | — / — | — / — | — | — |

## Failures

- llama.cpp / agent / 64: HTTP 500: 500: Context size has been exceeded.
- llama.cpp / agent / 64: ValueError: {'code': 500, 'message': 'Context size has been exceeded.', 'type': 'server_error'}.

## Rewriting a file shown with line numbers, December 23, 2026

Prompt lookup copies from the token history, so a line number in the prompt
ended every copy. The server now also offers the numbered lines without their
numbers (#2440). The prompt showed the 88 lines of
`nlp/gpu/promptlookup_gate.go`, once as `cat -n` prints them and once plain,
and asked for the file with one method renamed. MacBook Pro, M2 Pro 19-core
GPU, 32 GiB, `--speculative auto`, one slot, temperature zero, medians of two
interleaved launches per binary. The baseline is main at `c15501660`.

| Model (Q4_K_M) | Prompt | main tok/s | Updated tok/s | Accepted drafts, main | Accepted drafts, updated |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5-Coder-7B | numbered file | 40.5 | 170.1 | 185 of 875 | 524 of 602 |
| Qwen2.5-Coder-7B | plain file | 164.5 | 164.0 | 524 of 616 | 524 of 612 |
| Qwen2.5-Coder-7B | prose question | 34.9 | 35.4 | 0 | 0 |
| Qwen3.5-9B | numbered file | 33.2 | 164.0 | 164 of 728 | 607 of 656 |
| Qwen3.5-9B | plain file | 163.7 | 165.9 | 608 of 656 | 608 of 662 |
| Qwen3.5-9B | prose question | 31.6 | 31.7 | 0 | 0 |

Both binaries wrote the same text for every prompt. The time to the first token
did not change measurably. For a prompt of 95,041 tokens that shows 4,500 numbered
lines, finding and tokenizing the plain lines takes 13 ms.

## Known prefill before a tool returns

On Qwen3.5, rendering a tool call again can change its tokens even when
the client sends the same visible answer and arguments. We replayed the
first 24 adjacent assistant-turn pairs in each of 11 public mini-SWE-agent
2.4.6 sessions. Each pair contained a completed tool call and its tool
result. Select one trajectory per repository by taking the smallest
SHA-256 of the UTF-8 string `2448/` followed by its dataset-relative path.
The sample covers these sessions' early tool turns. [Pinned Qwen3.5-9B traces](https://huggingface.co/datasets/SWE-Radar/Qwen3.5-9b-Pro-V2-Eval/tree/8dec35b26d67deb842d163fd12c920fe3817d4bb)

Render the previous prompt with older assistant reasoning omitted. For the
next prompt, vary only the most recent assistant's reasoning. Use the same
bash schema, arguments, tool results and thinking-enabled generation prompt
in both renders. Tokenize with GoAI's `EncodeSpecial`. Compare the previous
and next totals with the provider's recorded `usage.prompt_tokens`. The
saved assistant message and provider response agreed on the reasoning
field in all 264 pairs. The runs identify a custom `JournalModel` wrapper,
so this comparison measures the effective prompt and leaves the source of
any omission unresolved. The traces recorded usage totals. Raw generated token IDs
and cache-hit counts were unavailable. [Agent request preparation](https://github.com/SWE-agent/mini-swe-agent/blob/v2.4.6/src/minisweagent/models/litellm_model.py)
· [Tool schema and timestamps](https://github.com/SWE-agent/mini-swe-agent/blob/v2.4.6/src/minisweagent/models/utils/actions_toolcall.py)

* On 235 pairs, only the omitted-reasoning render matched the recorded
  growth. Both variants matched on 24 pairs with empty reasoning. Neither
  matched on five.
* On **216 pairs across all 11 sessions**, the prior and omitted-next
  *absolute* counts also matched, and retaining the nonempty returned
  reasoning changed the next count. Results below use this cohort.
  Agreement in length supports the replay but cannot establish byte-for-byte
  identity with an unlogged provider request.
* In every one of those replays the next token array forked **one token
  before the previous prompt ended**. The empty thinking block changes the
  newline at the generation boundary. A state at the previous prompt end
  is already past the fork, regardless of which tokens the model sampled.
  Count the stable rendered prefix through the assistant turn end, stopping
  before the tool response. Beyond the fork there were 42,413 already-known
  tokens, median 49 and 95th percentile 1,506. An older or evicted recurrent
  checkpoint can increase the actual work.

The visible answer and serialized function call accounted for 41,549 of
those tokens (median 45, 95th percentile 1,502). Tool intervals measured
from the saved assistant timestamp to the last tool-result timestamp had
a median of 187 ms. At an illustrative 350 prompt tokens/s with immediate
admission, `min(answer-body tokens, tool seconds × 350)` gives about
9,917 tokens that could finish inside those intervals, or 24% of the body.
The 18 turns with at least 512 body tokens contained 31,492 of them, but
only about 1,470 fit inside their tool intervals under the same calculation.
This estimate excludes queueing, checkpoint costs and the time to submit
the next request. Measure first-token latency separately at the scheduler boundary.

Reproduce one session with the checkpoint's vocabulary only. The
[trace manifest](../internal/benchcompare/qwentooltrace/testdata/public-traces.sha256)
lists the full cohort. The command emits one JSON record per eligible turn.

```sh
base=https://huggingface.co/datasets/SWE-Radar/Qwen3.5-9b-Pro-V2-Eval/resolve/8dec35b26d67deb842d163fd12c920fe3817d4bb
trace=$(awk 'NR == 1 {print $2}' internal/benchcompare/qwentooltrace/testdata/public-traces.sha256)
curl -fsSL "$base/$trace" | go run ./internal/benchcompare/qwentooltrace -model "$GGUF" -
```

### Warming the wrong history

Replay a 1,393-token Flipt prompt on Qwen3.5-0.8B and a 1,637-token
WebClients prompt on Qwen3.5-2B. Add the longer 8,252-token Ansible
prompt on 0.8B. Supply the recorded prompt IDs and
generate the recorded number of completion tokens. Both next prompts
fork before the last prior prompt token. The checkpoints' token
tables and BPE merges match those of the trace model.

On the 19-core M2 Pro, start a fresh one-slot paged Metal scheduler
with prompt reuse, 512-row prefill batches and 512-row checkpoint
spacing. After the first request finishes, let an ordinary one-output
request prefill the known part of the predicted prompt. Submit the real
request at the recorded tool deadline, even if the warmer is still
running. The short warm arm allows 64 new tokens beyond the fork.
Measure from foreground submission to its first greedy token and read
the scheduler's cached-token count. Alternate the order of the three
arms in four rounds. [Dynamo's one-output request](https://github.com/ai-dynamo/dynamo/blob/4fb1179b5ed1890d83bab562d1227e13ffeb1c4d/lib/frontend/preprocessor/src/speculative_prefill.rs#L4-L9)

| Trace and model | Tool interval | Baseline | Full warm | 64-row warm | Cached tokens in the same order |
|---|---:|---:|---:|---:|---|
| Flipt, 0.8B | 170 ms | 141.4 ms | 111.2 ms | 107.4 ms | 1,392 / 1,461 / 1,456 |
| WebClients, 2B | 1,486 ms | 733.8 ms | 687.2 ms | 684.2 ms | 1,636 / 1,705 / 1,700 |
| Ansible, 0.8B | 296 ms | 1,412.0 ms | 855.4 ms | 1,192.8 ms | 8,251 / 9,554 / 8,315 |
| Flipt, retained-history control, 0.8B | 170 ms | 126.1 ms | 181.0 ms | 180.3 ms | 1,501 / 1,376 / 1,376 |

The long Ansible warmer evaluated 1,303 rows. It took a median 638 ms,
extending about 342 ms past the tool deadline on the only slot. Its
foreground times were 852–857 ms. Baseline times ranged from 1,106
to 1,995 ms, so the latency difference in this case cannot be
attributed solely to the work that fit inside the tool interval.
The 64-row warmer finished in a median 80 ms.

The control teacher-forces the canonical tokenized tool reply and keeps
its reasoning in the next prompt. Predicting omission consumes the
original slot and makes the client evaluate 125 more rows. All 16
greedy IDs matched across the three arms on each of these traces.
On the three omitted-reasoning turns the five full-vocabulary comparisons
per candidate matched the baseline's top token. The largest softmax
total variation was 0.001962. Separate tokenization and HTTP costs
are outside these scheduler timings.

### Forking a partial prompt checkpoint

A paged Qwen decoder can reuse a saved prompt checkpoint in a different
empty slot when the new tokens diverge from the owner's longer live
history. Restore the recurrent matrix and convolution windows into the
empty slot. Share the complete KV pages and copy its one partial page.
The owner then retains the state needed to continue the original reply.
The fork uses an already allocated slot and a free physical page. Exact
repeats and constrained pools retain their existing selection behavior.

A regression fixture seeds a 45-token prompt, generates five tokens and
then forks at row 44. Returning to the original reply raised the restored
length from 32 to 49 rows with an empty slot. The continuation logits
were byte-identical to the control that never forked. The same test checks
the continuation with one slot and with a pool that has no free tail page.

Repeat with two slots and alternate the original and revised placement
in the same binary. Use four paired rounds for the retained-history controls and 12 for
the predicted continuation, with the same tool deadline. Speedups are
medians of within-round ratios.

| Model and return path | Restored rows, before → after | Before | After | Paired speedup |
|---|---:|---:|---:|---:|
| 0.8B Flipt, original continuation | 1,376 → 1,501 | 173.0 ms | 118.7 ms | 1.43× |
| 2B WebClients, original continuation | 1,632 → 1,732 | 784.3 ms | 701.3 ms | 1.12× |
| 0.8B Flipt, predicted continuation | 1,461 → 1,461 | 117.9 ms | 116.7 ms | 0.98× |

The copy has a cost on the first fork. On the Flipt prompt with warming
disabled, both builds restored 1,392 rows. Over eight additional pairs,
median latency was 142.7 ms before and 144.7 ms after. The median
paired increase was 3.2 ms. With a correct prediction, the median
paired increase was 1.9 ms. The benefit in the first two table rows
comes when a later request returns to the preserved continuation.

All 16 greedy output IDs matched across revisions in every pair. On
both retained-history controls the revised placement reproduced all
five unbranched FP32 vocabulary vectors byte for byte. On the predicted
Flipt continuation it reproduced all five vectors from the previous
warm path. This change protects ordinary prompt forks when an empty slot
and tail page are available. Scheduling background work and bounding
foreground admission delay remain separate checks for #2448.

### The next prompt while a tool runs

gollama does this work since December 23, 2026. After a reply with a tool
call it renders the conversation twice with different dummy results. The
tokens that both prompts share are known before the tool returns, whatever
the template. If they differ from the tokens just generated, for example
because the client leaves out the reasoning, `gpu.BatchScheduler.Prefill`
evaluates them while no request runs or waits.

On an M2 Pro, ask for a file of ten unit tests and return the tool result
after five seconds without the reasoning. Each run starts a new server, and
the two settings run in alternating order. The time covers a whole HTTP
request with one output token.

| Model | Next prompt | Cached, off → on | First token, off | First token, on |
|---|---:|---:|---:|---:|
| Qwen3.5-9B Q4_K_M | 1,775 | 785 → 1,761 | 3,472, 3,085 ms | 83, 80 ms |
| Qwen3.8-27B Q4_K_M | 2,102 | 827 → 1,280 | 12,820, 12,649 ms | 8,387, 8,390 ms |

Five seconds are not enough for the 27B model, whose request continued from
what was done. Qwen3-4B does not reason, its next prompt repeats the
generated tokens, and nothing is evaluated ahead.

A request with another prompt has to wait for the step in progress. Steps
have at least 32 rows and grow while they take less than 50 ms. On the 27B
model 32 rows take about 0.35 s. We sent it an unrelated prompt of 318 tokens
1.5 s after the tool call, and compared smaller steps:

| Rows per step | Unrelated request | Tokens ready after five seconds |
|---|---:|---:|
| Off | 3,356 ms | |
| 8 | 3,426, 3,421 ms | 277 |
| 16 | 3,518, 3,523 ms | 325 |
| **32** | 3,631, 3,627 ms | 453 |

We kept 32 rows, because the expected next request comes from the same
conversation. At 0.3 s after the call the times with 32 rows were 3,382 and
3,378 ms, and 3,548 and 3,337 ms without background work.

The prediction follows the client. If earlier assistant messages came back
with their reasoning, so does the predicted one. With no such message yet,
the server cannot know and evaluates nothing, so the first tool call of a
conversation gains nothing. The same holds for conversations with images or
audio. gollama also skips the work on battery power, in low power mode, under
memory pressure and on a hot machine.
