# Serving performance on the M2 Pro

This pilot covers the short-chat workload from [#1867](https://github.com/jxsl13/goai/issues/1867). The machine has 32 GiB of unified memory and runs macOS 27.0.1. All three engines ran with a 9,216-token context limit. Each round sent four jobs at a Poisson arrival rate of two jobs per second with seed 1867, using 128-token prompts and a 256-token output budget. The harness ran one server at a time and reversed the engine order for the second round.

- GoAI 29e497cd6 used Go 1.27.5. At concurrency one it used the single-sequence decoder. At concurrency four it used the batched Metal scheduler.
- [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) used commit 88405c1af with Flash Attention and its unified KV cache.
- Both GGUF engines loaded the same Qwen3.5-9B-Q4_K_M file. Its SHA-256 is `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`.
- [vllm-metal 0.35.0](https://github.com/vllm-project/vllm-metal/releases/tag/v0.35.0) used vLLM 0.35.0 and MLX 0.32.5 with the pinned [Qwen3.5-9B 4-bit MLX snapshot](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit/tree/8b2b98c00a6b4d291155e4890773ca8f769aee53). It used the automatic cache budget.

The table separates failure counts from timing summaries. Rates and latency percentiles are medians of the successful runs. Peak RSS is the largest sample across all runs. TTFT and end-to-end latency include client queueing. ITL measures gaps between SSE content events. This four-request pilot gives a limited view of tail latency.

| Engine | Concurrency cap | Success | Output tok/s | TTFT p50 / p99 ms | ITL p99 ms | TPOT p99 ms | E2E p99 ms | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| goai | 1 | 8/8 | 27.5 | 10437.1 / 27771.8 | 57.3 | 34.1 | 36173.3 | 676.4 |
| llama.cpp | 1 | 4/8 | 27.8 | 9246.5 / 26828.1 | 36.8 | 34.3 | 35526.9 | 6431.1 |
| vllm-metal | 1 | 4/8 | 27.8 | 9364.4 / 26930.0 | 38.9 | 33.9 | 35539.6 | 19442.2 |
| goai | 4 | 8/8 | 33.9 | 14172.2 / 14547.2 | 905.1 | 97.5 | 29775.9 | 1562.1 |
| llama.cpp | 4 | 8/8 | 50.7 | 1030.2 / 1451.3 | 97.9 | 76.1 | 19952.3 | 7198.5 |
| vllm-metal | 4 | 8/8 | 59.9 | 1350.0 / 1855.7 | 70.6 | 62.0 | 17093.2 | 22776.2 |

Both llama.cpp and vllm-metal reported Metal command-buffer out-of-memory errors in the second concurrency-one round. Each completed all requests in the first round and in both concurrency-four rounds.

See the [harness instructions](../internal/benchcompare/serving.md) and [engine manifest](../internal/benchcompare/serve_engines.example.json). To reproduce this pilot, use `--workloads short --concurrency 1 4 --requests 4 --repeats 2 --context 9216`. See the [higher-concurrency sweep](perf-notes-serving-sweep.md) for the four completed workloads and the capped retry.

## Capped-cache follow-up

In a follow-up session, vllm-metal used `--language-model-only --kv-cache-memory-bytes 2147483648`. GoAI used commit 18be7c036. The other binary versions and both model files stayed the same. Each round used three jobs per engine and concurrency cap, so the cap-four rounds reached three active workers. Use `--workloads short --concurrency 1 4 --requests 3 --repeats 2 --context 9216` with the adjusted vllm-metal command. Throughput reflects this session and its three-request load.

| Engine | Concurrency cap | Success | Output tok/s | TTFT p50 / p99 ms | ITL p99 ms | TPOT p99 ms | E2E p99 ms | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| goai | 1 | 6/6 | 15.0 | 17937.6 / 34283.8 | 82.3 | 65.0 | 50801.4 | 660.1 |
| llama.cpp | 1 | 6/6 | 13.4 | 19558.0 / 38284.6 | 100.6 | 72.8 | 56242.8 | 6317.1 |
| vllm-metal | 1 | 6/6 | 13.7 | 20436.6 / 41034.5 | 175.8 | 81.3 | 55314.2 | 9740.3 |
| llama.cpp | 4 | 6/6 | 29.9 | 783.2 / 1038.7 | 215.1 | 98.6 | 25679.9 | 7225.2 |
| vllm-metal | 4 | 6/6 | 41.1 | 1402.0 / 1737.7 | 89.8 | 72.9 | 20003.9 | 9719.3 |
| goai | 4 | 6/6 | 21.9 | 15430.2 / 15940.9 | 177.8 | 117.2 | 36538.6 | 1547.5 |

## Slot-aware Qwen3.5 prefill

The Metal batch decoder now runs each prompt slot in chunks of up to 1,024 rows. Attention and the gated delta scan address that slot's resident cache directly. The server still defaults to four slots for Qwen3.5.

These results use the same M2 Pro, Go 1.27.5, Qwen3.5-9B-Q4_K_M GGUF and [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171). The timed decoder runs use 512 prompt tokens per sequence, independent prompts and 16 output steps. GoAI uses the median of three measured runs after warmup. llama.cpp uses its batched benchmark with Metal and Flash Attention enabled.

| Active sequences | GoAI prefill tok/s | llama.cpp prefill tok/s | GoAI decode tok/s | llama.cpp decode tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 325.5 | 310.6 | 30.3 | 29.2 |
| 4 | 323.7 | 310.6 | 73.0 | 63.8 |

The GoAI standalone decoder measured 324.2 tok/s on its 512-token prefill benchmark. The batched path reached 100% of that rate with one active sequence. The initial four-slot prefill-to-decode ratio was 4.43.

Set `GOAI_TEST_QWEN35_PREFILL_SPEED` to the GGUF path and run `go test -tags metal -run '^TestBatchedQwen35MetalPrefillSpeed$' -v ./nlp/gpu`. For llama.cpp, use `llama-batched-bench -m MODEL -c 2304 -b 2048 -ub 512 -npp 512 -ntg 16 -npl 1,4 -ngl all -fa on`.

With the default sequence and context settings, three 1,856-token chat requests with a one-token output took 8.63, 8.47 and 8.44 seconds. All three returned the same greedy token as the standalone decoder. These timings include the transposed projection used for the ragged prompt tile. The one-active-slot test on Qwen3.6-35B-A3B-UD-Q4_K_M measured 474.2 prefill tok/s and 32.3 decode tok/s after warmup.

### Packed prompt batches

The Qwen Metal decoder now shares projection and feed-forward dispatches across up to 2,048 prompt rows. Each sequence keeps its own tiled attention, KV cache, convolution window and recurrent matrix. The last layer computes the feed-forward output and logits only for the final row of each completed prompt. The scheduler shares its prompt budget across waiting prompts during prompt-only steps.

The same M2 Pro, Go 1.27.5, Qwen3.5-9B-Q4_K_M and latest llama.cpp build b13171 produced the following results for independent 512-token prompts and 16 output steps.

| Active sequences | GoAI prefill tok/s | llama.cpp prefill tok/s | GoAI decode tok/s | llama.cpp decode tok/s | GoAI prefill / decode |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 325.3 | 310.3 | 30.4 | 28.9 | 10.71× |
| 4 | 369.2 | 310.5 | 69.7 | 63.5 | 5.30× |

The opt-in regression test requires at least 5× decode throughput at both sequence counts. Dense and MoE fixture tests check greedy tokens, recurrent matrices, convolution windows and continuation logits against token-by-token execution on mixed prompts of 1, 7, 512, 513 and 1,500 tokens. A separate 9B run compared full continuation logits for four packed and separately prefetched slots and passed a normalized tolerance of 0.01.

The default four-slot server returned the first token of a fresh 1,856-token request in 6.10 and 6.13 seconds. With one 128-token prompt and three 1,856-token prompts arriving together, each generating 32 tokens, wall time fell from about 25.2 to 22.5 seconds and p99 inter-token latency fell from about 201 to 178 ms compared with commit `33d09f454`.

The Qwen3.6-35B-A3B-UD-Q4_K_M spot check used four independent 512-token prompts and 16 output steps on the same M2 Pro. After warmup, packed prefill reached 585–588 tok/s across two runs, compared with 476–478 tok/s for four individual prefills on the same decoder. The subsequent decode measured 45–47 tok/s after packed prefill and 51–52 tok/s after individual prefill.

## Repeated Qwen3.5 requests

On the same M2 Pro, each server received the same 1,856-token Qwen3.5-9B request three times, at temperature zero with a one-token output. The servers ran one at a time with an 8,192-token context. llama.cpp b13171 used one slot, Metal, Flash Attention, and prompt caching. Every request returned the same greedy token.

| Server | Cold s | Repeat 1 ms | Repeat 2 ms | Cached tokens per repeat |
| --- | ---: | ---: | ---: | ---: |
| GoAI, default four slots | 6.16 | 35.7 | 35.4 | 1,855 |
| GoAI, one slot | 6.11 | 36.0 | 35.8 | 1,855 |
| llama.cpp b13171, one slot | 6.07 | 68.2 | 69.3 | 1,852 |

GoAI selects the idle slot with the longest reusable prefix. Qwen3.5 saves the recurrent matrices and convolution windows at the prompt boundary and can continue directly from the live state when the next prompt extends it. When a request diverges before that checkpoint, it rebuilds its recurrent state from the start. The Llama and Qwen3.5 parity tests also verify a 100-token extension and a diverging prompt.

## Exact prompt replay on a single eager Metal slot

The Liquid, Spark and Nemotron-H eager Metal decoders keep the final vocabulary row beside the live recurrent state. After a successful cache-enabled request, the scheduler can reuse that row when the next prompt exactly matches every consumed token. A one-token completion leaves the consumed history at the end of the prompt. Subsequent output tokens advance the decoder, so repeating the original prompt after a longer answer needs fresh evaluation. A branch, error or cache opt-out also starts fresh. This path requires a resident Metal logits buffer and uses the new request's sampler, bias and logprob settings.

On a 32 GB M2 Pro, the reference was main at `a96fd24a9` plus the append-only prefix reuse change from [#2292](https://github.com/jxsl13/goai/pull/2292). Both builds served LFM2.5-1.2B-Instruct-Q4_K_M at temperature zero with one slot, a 3,072-token context, 128-row prompt microbatches, speculation off and calibration off. Each fresh process processed a short warm-up, then a 1,165-token English document and question. Processes alternated in candidate, reference, reference, candidate order. Times below are median wall time from submitting the loopback HTTP request through receiving the complete JSON response.

| Request | Samples per build | Reference | Resident replay |
| --- | ---: | ---: | ---: |
| Initial one-token reply | 2 | 758.3 ms | 766.0 ms |
| Identical prompt, one-token reply | 6 | 731.5 ms | 1.08 ms |
| Identical prompt, changed bias and three top logprobs | 2 | 731.1 ms | 2.15 ms |
| Identical prompt, four-token reply | 2 | 749.7 ms | 19.9 ms |
| Same four-token request with `cache_prompt:false` | 2 | 763.0 ms | 752.2 ms |

All corresponding answers and requested logprobs matched. The replay reported 1,165 cached tokens in every hit. A separate cache-on versus forced-cold test used the native scheduler, 1,164 prompt tokens without an automatic BOS, and four generated tokens. All 262,144 logits matched exactly. Reproduce the comparison by sending the same `/v1/completions` prompt first with `max_tokens:1` and `cache_prompt:true`, repeating it three times, then changing the request bias or output count. Repeat the longer request with caching disabled for the cold control. The real Metal fixture regression checks whole-vocabulary scores, recurrence through the next decode step and branch invalidation with `go test ./nlp/gpu -run '^TestSingleMetalEagerPromptContinuation$' -count=1`.

## Prompt lookup for code edits

This comparison used one active greedy request. The selected policy uses up to 24 draft tokens and matches suffixes of up to eight tokens. On a rejected Qwen3.5 window it restored recurrent state and replayed the accepted prefix as a cache-only chunk. Since #2444, the next pass advances the state over the accepted rows instead; see [the speculation notes](perf-notes-qwen35-speculation.md#rejected-drafts-without-a-second-pass-december-23-2026).

The M2 Pro ran Qwen3.5-9B-Q4_K_M under Go 1.27.5. The code-edit request supplied identical 1,440 input token IDs to both servers, framing the first 4,500 characters of `nlp/gpu/promptlookup.go` as a rename of `draft` to `proposal`. The prose control requested an original explanation of how urban parks affect neighborhood temperatures. Decode rates use the time from the first to the last SSE content event and exclude prompt ingestion. The engines alternated, with the run order reversed in the second round. The peer was [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) with `--spec-type ngram-simple`, Metal and Flash Attention.

| Server configuration | Workload | Round 1 tok/s | Round 2 tok/s |
| --- | --- | ---: | ---: |
| GoAI with speculation off | Code edit | 31.50 | 31.58 |
| GoAI with adaptive lookup | Code edit | 110.03 | 111.25 |
| llama.cpp with n-gram lookup | Code edit | 91.54 | 91.60 |
| GoAI with speculation off | Prose | 31.84 | 31.93 |
| GoAI with adaptive lookup | Prose | 31.52 | 31.48 |

The code-edit output was byte-identical across all runs. The prose output was also byte-identical, and adaptive lookup reduced decode throughput by 1.0–1.4%. With the default four-slot server and one active request, decode rose from 29.90 to 110.40 tok/s. That adaptive request accepted 548 drafts and rejected 73.

## Prompt lookup across active Metal slots

On the same M2 Pro, the Qwen3.5-9B checkpoint served the original 41-token coding request and 42-token projectile-motion request from [#1826](https://github.com/jxsl13/goai/issues/1826). The requests used the original text tokenization of the rendered chat prompts and were submitted as fixed token arrays. Each request generated 96 greedy tokens. For each concurrency, the runs alternated ordinary and adaptive decoding and reversed the order for the second pair. Decode throughput counts tokens from the first to the last output event across the requests.

| Active requests | Workload | Ordinary tok/s, rounds 1 / 2 | Adaptive tok/s, rounds 1 / 2 |
| ---: | --- | ---: | ---: |
| 1 | Code | 30.37 / 30.27 | 60.74 / 61.50 |
| 1 | Maths | 30.29 / 30.25 | 80.01 / 79.36 |
| 4 | Code | 74.34 / 74.37 | 87.31 / 88.58 |
| 4 | Maths | 74.40 / 74.58 | 92.96 / 95.92 |
| 16 | Code | 128.64 / 128.50 | 128.56 / 128.41 |
| 16 | Maths | 125.30 / 125.26 | 125.22 / 125.28 |

The maths request sped up 2.62–2.64× at concurrency one and 25–29% at four. At sixteen active requests, adaptive mode paused drafting, and both workloads stayed within 0.1% of ordinary decoding. In the initial runs without the load cutoff, expanding verification at sixteen active requests reduced aggregate throughput by 16–23%.

A grouped Metal pass shares projections and attention across the rows of ordinary and speculative requests. In this run, Qwen3.5 checkpointed the slots with drafts and replayed only the accepted prefixes in slots that rejected a draft. #2444 removed both steps.

Direct scheduler runs also matched all 96 generated token IDs for every request at concurrency one, four, and sixteen.

## Multi-token prediction across Metal slots

The M2 Pro served the Qwen3.5-4B-MTP-Q4_K_M checkpoint under Go 1.27.5. Both engines received the same 32-token coding and maths prompts from [#1793](https://github.com/jxsl13/goai/issues/1793), with 64 generated tokens per request. The GoAI pairs alternated ordinary and MTP decoding after warming the prefix cache. The peer ran [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) with `draft-mtp` and one draft token per verification. Rates are the mean of two first-to-last-token measurements in tokens per second.

| Active requests | Workload | GoAI ordinary | GoAI MTP mode | llama.cpp MTP |
| ---: | --- | ---: | ---: | ---: |
| 1 | Code | 49.53 | 53.71 | 49.48 |
| 1 | Maths | 49.66 | 52.24 | 52.05 |
| 4 | Code | 122.28 | 171.13 | 149.06 |
| 4 | Maths | 121.83 | 162.60 | 154.41 |
| 16 | Code | 199.63 | 211.57 | — |
| 16 | Maths | 199.42 | 205.22 | — |

GoAI accepted 124 of 132 coding drafts in each four-request run. At sixteen active requests, the scheduler paused MTP and used the ordinary target prefix and decoder. Without that cutoff, expanding verification at sixteen active requests reduced throughput by 21–31%. Direct scheduler runs matched all 64 generated token IDs for every request at concurrency one, four, and sixteen.

## Structured JSON grammar masks

The grammar guide reuses rune transitions when building full-vocabulary masks for a new automaton state. Tokens that share a prefix reuse the parse-stack expansion, including dead transitions. A probe used the Qwen3.5-9B tokenizer and 34 known-valid JSON tokens per stream. At four streams, mask preparation fell from 26.93 to 0.74 seconds and cumulative heap allocations fell from 38.15 GB to 0.47 GB. At sixteen streams it fell from 107.64 to 2.98 seconds.

The M2 Pro HTTP comparison used Go 1.27.5, Qwen3.5-9B at 4-bit, GoAI baseline `8c4044d57`, llama.cpp b13171 and vLLM-Metal 0.35.0.dev20261213132822. GoAI and llama.cpp used the same Q4_K_M GGUF. vLLM-Metal used the MLX 4-bit conversion of the same model. Each run sent four structured requests with the same Poisson schedule and validated that every response parsed as a JSON object with both requested keys. The table gives the median of two runs.

| Concurrency cap | GoAI before tok/s | GoAI with rune cache tok/s | llama.cpp tok/s | vLLM-Metal tok/s | GoAI before p99 ITL ms | GoAI with rune cache p99 ITL ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8.5 | 22.4 | 23.5 | 21.1 | 930.7 | 55.4 |
| 4 | 9.5 | 31.9 | 34.0 | 32.5 | 1750.6 | 220.8 |

### Shared grammar masks under concurrent load

Grammar samplers retain their own parser state and share immutable vocabulary masks for equivalent parse stacks. The server compiles the JSON object grammar once per model. The cache retains up to 4 MiB of mask and key data per grammar. Regex guides also use compact vocabulary masks with memoized rune transitions.

A 64-sampler mask probe replayed the same 34 JSON tokens with the Qwen3.5-9B vocabulary. The full masks matched the baseline. Total mask preparation fell from 11.96 seconds and 7.53 GB of cumulative allocations to 0.18 seconds and 0.10 GB. In a separate four-sampler regex probe, preparing the same token masks fell from 1.48 to 0.15 seconds.

### Schema grammars across requests

The server keeps the grammars of recent `json_schema` requests, up to 64 MiB counting each grammar's full 4 MiB mask budget. The key is the schema's exact bytes, so a client that reformats its schema compiles it again. Concurrent requests with a new schema compile it once.

A probe on the M2 Pro sent chat requests through the HTTP handler with the Qwen3.5-9B vocabulary and sampled a fixed 30-token reply. It timed only the sampler. Five requests with new schema bytes took 78.4–80.1 ms each, and five interleaved repeats took 11.0–11.9 ms. The remainder is the scan over the logits. No model ran, so this is the mask cost and not a change in served tokens per second.

The M2 Pro HTTP comparison used Go 1.27.5, GoAI baseline `dfb0f2341`, llama.cpp b13171 and vLLM-Metal 0.35.0.dev20261213132822. GoAI and llama.cpp used the same Qwen3.5-9B Q4_K_M GGUF. vLLM-Metal used the MLX 4-bit checkpoint of that model. Every engine and cap received the same 64-request Poisson burst at 32 arrivals per second, seed 1867, with a 1,024-token context per sequence. All 512 responses parsed as JSON objects with both requested keys. Each cell reports one run.

| Cap | GoAI before tok/s | GoAI with shared masks tok/s | llama.cpp tok/s | vLLM-Metal tok/s | GoAI before p99 ITL ms | GoAI with shared masks p99 ITL ms | llama.cpp p99 ITL ms | vLLM-Metal p99 ITL ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 43.3 | 49.5 | 53.2 | 53.2 | 317.7 | 240.7 | 686.0 | 2166.5 |
| 64 | 50.4 | 59.2 | 59.5 | 52.6 | 1583.4 | 509.5 | 6941.6 | 2719.6 |

Reproduce with the Qwen3.5-9B serving manifest and `serve_compare.py --workloads structured --concurrency 16 64 --requests 64 --rate 32 --context 1024 --repeats 1 --seed 1867`.

### Grammar masks built during the forward pass

The last sampled token already fixes the grammar state for the next one, so the
batch scheduler starts a missing mask before it submits the forward pass and
waits for it only when it samples. Samplers that need the same missing mask at
once build it once. A lone greedy request still tests its 32 best candidates
first and builds no mask ahead of time. Regex guides share their state graph
between samplers and keep building masks when they sample.

Measured on 2026-12-23 on an M2 Pro (19-core GPU, 32 GiB) with
Qwen3.5-2B Q4_K_M, a four-field `json_schema`, temperature 0.7, top-k 20 and 60
tokens per request. Each run starts with a new guide, so its masks are cold.
Both arms ran in one process in alternating order, eight pairs per row. Token
IDs were equal in every pair. Mask wait is the time sampling spent waiting for
masks, summed over the run; total times are medians.

| Streams | Mask wait, built when sampling | Mask wait, built during the pass | Total before | Total after |
|--------:|-------------------------------:|---------------------------------:|-------------:|------------:|
| 1 | 80.5–85.6 ms | 1.8–17.4 ms | 903 ms | 922 ms |
| 4 | 80.0–86.8 ms | 15.5–17.5 ms | 3.037 s | 2.968 s |

At four streams the new path was faster in all eight pairs. At one stream total
times ranged from 758 to 1,025 ms, because another process used the GPU for part
of the run, and show no difference either way. The gain is limited to cold masks:
a warm mask costs tens of microseconds.

### Mixed sampling on Metal

The batch scheduler and `GenerateBatch` can mix greedy, regex-guided and pure top-p rows in one device logits batch. The top-p kernel finds the weighted cutoff, keeps boundary ties and draws in token order. Ambiguous draws use the same seeded variate on a single downloaded row. Requests with sampling controls outside this device path can fall back one row at a time when the batch also has device draws.

The 64-slot native fixture compares generated token IDs and logprobs with the float64 host sampler. It completed the greedy, top-p and regex-guided mix without full-batch or per-row downloads. A separate mixed top-k case checks that host work downloads only the rows using that policy.

On the M2 Pro, replaying 64 captured Qwen3.5-9B Q4_K_M rows with 248,320 logits per row at temperature 0.8 and top-p 0.9 took about 245 ms with the full download and host sampler. The Metal path took about 17.5 ms, including one ambiguous row sampled on the host. All 64 seeded token IDs matched. These are medians of two alternating runs per path after warmup for the sampling step.

With the same Qwen checkpoint and 64 active slots, guided decoding measured 5.04 ms/token against 4.98 ms/token unguided, a 1.2% difference. Both paths produced identical token IDs across 24 timed decode steps per slot. The accepting regex holds vocabulary eligibility constant so the comparison isolates the guide and mask-processing cost. Reproduce with `GOAI_TEST_QWEN35_GUIDED_SPEED=/path/to/model.gguf go test -tags metal ./nlp/gpu -run '^TestMetalGuidedDecodeSpeed$' -count=1 -v`.

### Combined sampling filters on Metal

The Metal sampler applies top-k, top-p and min-p in the same order as the float64 sampler. Top-k counts logits and retains ties. Top-p uses the probability mass of the logits that remain after top-k. Min-p checks the remaining weights relative to the peak. The HTTP server accepts these controls as `top_k`, `top_p`, and `min_p`.

An alternating replay on the same M2 Pro used the captured 64-row Qwen3.5-9B tensor with 248,320 logits per row. The rows rotated between pure top-p, pure top-k, pure min-p, and combined top-k, top-p and min-p. Median sampling time fell from 100.7 ms with the full download and host sampler to 17.9 ms with Metal. All 64 seeded token IDs matched. One ambiguous row used the float64 reference. The mixed native scheduler fixture also matched token IDs and logprobs with zero full-batch or row downloads. A frequency-penalty fixture downloaded only the rows using that policy.

### Mixed sampling served over HTTP

On the M2 Pro, the benchmark sent 64 requests using the `mixed-samplers` workload. Each request carried a 128-token prompt and a 96-token output budget. Requests alternated JSON guidance, greedy sampling, and seeded top-p at temperature 0.8. Each server used a 1,024-token context per sequence and the same Poisson trace with 32 arrivals per second. GoAI used Go 1.27.5 with baseline `9c5674eea` and device top-p commit `f28580d67`. Both ran the same Qwen3.5-9B-Q4_K_M GGUF as llama.cpp b13171. vLLM-Metal 0.35.0.dev20261213145211 used the corresponding MLX 4-bit checkpoint.

| Engine | Output tok/s | p99 ITL ms | p99 E2E s | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: |
| GoAI before device top-p | 57.3 | 616 | 59.7 | 9166 |
| GoAI with device top-p | 63.3 | 533 | 53.9 | 9655 |
| llama.cpp | 59.5 | 6752 | 58.1 | 14603 |
| vLLM-Metal with 2 GiB KV | 43.3 | 2384 | 76.1 | 10122 |
| vLLM-Metal with 6 GiB KV | 45.2 | 7264 | 73.6 | 13673 |

Each row reports one run with 64 successful requests. The first vLLM-Metal run reached its 2 GiB KV cache limit. A separate rerun with 6 GiB reached 64 active requests with KV capacity to spare. Reproduce using the matching serving manifest, with speculation disabled for GoAI, and `serve_compare.py --workloads mixed-samplers --concurrency 64 --requests 64 --rate 32 --context 1024 --repeats 1 --seed 1867`.

### Combined filters served over HTTP

The same 64-request trace also ran with top-k 40 and min-p 0.06 on the seeded top-p requests. GoAI used commit `8aa5f069d`. The host-filter baseline used the device-sampling switch `GOAI_DEVICE_TOPK_SAMPLE=0`. The peers used llama.cpp b13171 and vLLM-Metal 0.35.0.dev20261213145211 with 6 GiB of KV cache. All four runs completed all 64 requests.

| Engine | Output tok/s | p99 ITL ms | p99 E2E s |
| --- | ---: | ---: | ---: |
| GoAI with host filters | 60.9 | 547 | 55.6 |
| GoAI with Metal filters | 62.8 | 533 | 54.0 |
| llama.cpp | 59.4 | 6752 | 57.6 |
| vLLM-Metal | 45.7 | 7921 | 72.5 |

### Sparse penalties and logit bias

Metal gathers only the logits affected by logit bias or by repetition, frequency, and presence penalties. Go applies bias and history penalties in float64. Metal samples from the patched rows and retains the original logits for logprob reporting. If rounding could change the cutoff or selected token, the scheduler resolves that row using the original seeded draw.

The 64-slot greedy, top-p and regex-guided fixture completed with no full-batch or row logits downloads and matched float64 tokens and logprobs. The penalty-and-bias fixture verified the same reference results, sparse gathers and bounded row fallback. `BatchRequest.LogitBias` and the serving API's `logit_bias` map select the adjustments. The existing sampler still supplies the seed and regex guide.

At 64 rows and 248,320 logits per row, the captured Qwen3.5-9B replay applied repetition, frequency and presence penalties over 128 history tokens, plus two logit biases per row. On the M2 Pro, the median fell from 186.3 ms to 17.8 ms across two alternating runs per path. The device path gathered 7,552 scores, matched all 64 seeded token IDs, and needed no full-batch or row fallback.

With the sparse adjustment code present, the paired 64-slot guided decode check measured 5.06 ms/token guided and 5.00 ms/token unguided. All generated token IDs matched.

## Concurrent prompt prefixes on Metal

The scheduler groups active prompts by shared 32-token blocks. One request evaluates each shared prefix, and waiting requests resume from its committed state. Metal copies attention KV and, for Qwen, the recurrent matrix and current convolution window to the other slots. With idle slots, Qwen also saves recurrent checkpoints at 512-token boundaries so a new conversation can reuse a shared system prompt even when its user message differs.

Native Llama and Qwen fixtures evaluate nested 32- and 64-token prefixes once, then evaluate only the new suffix for an extension. Copying committed state yields bit-identical logits when the cold prefill uses the same chunk geometry. Substituting a wrong KV block or a stale convolution window changes the result. Scheduler metrics expose evaluated prefill tokens, reused prefill tokens, and successful prefix-cache hits.

On the 32 GiB M2 Pro, the Qwen3.5-9B-Q4_K_M GGUF with Go 1.27.5 reached the first token of all four concurrent requests in 3.51 s with prefix reuse, down from 12.85 s. An idle-slot request with a different user suffix reached its first token in 86.5 ms, down from 3.24 s. These are medians of two runs per mode in cold/reuse/reuse/cold order. Both tests compare the first output tokens. Reproduce with `GOAI_TEST_QWEN35_CONCURRENT_PREFIX=/path/to/model.gguf go test -tags metal ./nlp/gpu -run 'TestMetal(ConcurrentPromptPrefix|QwenSharedSystemCheckpoint)Speed' -count=1 -v`.

## Paged Metal KV capacity

Enable the paged layout with `gollama --kv-pool-bytes 2147483648` or `gpu.WithMetalKVPoolBytes(2 << 30)`. The pool grows in slabs of 32-token pages. A per-slot device table directs attention reads and writes to those pages. Qwen's recurrent state remains in fixed slots. Active requests can share complete pages, and the scheduler requeues a request if live pages fill the pool.

Llama and Qwen prefill send runs of at least 32 adjacent query rows through tiled FlashAttention. It reads each tile directly from the page table and KV slabs. Short runs in a mixed batch use compact attention. The M2 Pro kernel test covers a 513-row extension with a 257-token retained prefix, permuted pages across two slabs, compact rows before and after the tile, and a wrong-page mutation. Llama's paged and contiguous fixtures produce identical logits at lengths 1, 31, 32, 33, 4,095, 4,096, and 4,097. Qwen's fixtures also cover a ragged prefill that exceeds the 512-row inline Metal state limit.

On the 32 GiB M2 Pro, Llama 3.2 3B Instruct Q4_K_M prefilled and decoded all 64 slots with a declared context of 8,192 tokens each. Prompts ranged from 31 to 33 tokens. After one decode step, 106 pages were live and 128 were allocated, for 448 MiB of KV buffer capacity. The process reported 719 MiB peak RSS. Reproduce with `GOAI_TEST_PAGED_LLAMA_GGUF=/path/to/model.gguf go test -tags metal ./nlp/gpu -run '^TestMetalPaged' -count=1 -v`.

The standalone mapped decoder uses contiguous KV in both builds. With the same GGUF, four alternating trials per build recorded median throughput of 76.03 tok/s before paging landed and 75.85 tok/s with the paged backend present. Both builds recorded 254 dispatches per token. Reproduce with `GOAI_TINYLLAMA_GGUF=/path/to/model.gguf go test -tags metal ./nlp/gpu -run '^$' -bench '^BenchmarkMappedTinyLlamaMetalDecode$' -benchtime 2x` on either revision.

The paged decoder indexes each complete 32-token block by its parent hash and token IDs, using a seed unique to the decoder's model instance. Cache hits attach the original physical pages. The pool reclaims unreferenced cached pages in least-recently-used order under pressure. Qwen restores the recurrent matrix and convolution window from the same boundary hash at a 512-token checkpoint or aligned prompt boundary. A private retained slot can reuse the end of a conversation between boundaries.

The native scheduler tests cover concurrent 32- and 64-token matches plus a continued turn. They verify 164 fewer evaluated prefill tokens and three cache hits in the four-request fixture for each model. Separate native fixtures verify exact logits at matching chunk geometry, including after both source slots have been released, and show that a wrong page or stale convolution window changes those logits. The serving metrics expose saved prefill tokens and `goai_prefix_cache_token_hit_ratio`, computed over evaluated and reused prefill tokens.

## Repeated JSON Schema requests

Compare the server at 5df816923 with the schema cache merged in
7552c0f1e. Each server scopes its LRU to one vocabulary and keys it by
a SHA-256 digest of the schema bytes. Admission reserves the 4 MiB mask
allowance plus an estimate of 128 bytes of rule tables per generated
grammar byte, up to 64 MiB total. Active sessions can finish after
eviction. SGLang also maintains recency and accounts for key and
grammar size. [SGLang grammar backend](https://github.com/sgl-project/sglang/blob/4d0ad407b968f3793dee60956e82f4d4d848781f/python/sglang/srt/constrained/base_grammar_backend.py#L335-L379).

On a 19-core M2 Pro with Go 1.27.5, use each GGUF's real tokenizer and
prepare all 14 masks for a JSON object with string, integer and boolean
fields, including EOS. Warm the vocabulary trie, use three samples of
eight requests, and compare a one-byte budget that admits no guides with
the server default. Times are medians per complete mask sequence.

| Checkpoint | Fresh guide and masks | Reused guide and masks |
|---|---:|---:|
| Qwen3.5-0.8B Q4_K_M | 19.22 ms | 29.3 µs |
| Gemma 3 1B Q4_K_M | 36.64 ms | 40.5 µs |
| LFM2.5-1.2B Q4_K_M | 6.36 ms | 44.8 µs |

For a serving comparison, send four concurrent Qwen chat requests for
different counts using the same schema and no prompt KV reuse. Change
only a fixed-length, semantically inert schema title. One title is
shared across waves. Fresh titles differ by client and wave. Alternate
eight shared and eight fresh waves in blocks of four, reversing their
order in a second process. All waves produced the same four texts and
92 tokens. Each cell gives median wall time for all four responses.

| Server | Process | Fresh schema keys | Shared schema key |
|---|---:|---:|---:|
| Parent | 1 | 309 ms | 314 ms |
| Parent | 2 | 302 ms | 305 ms |
| Merged cache | 1 | 367 ms | 257 ms |
| Merged cache | 2 | 292 ms | 242 ms |

Separate-process timings were sensitive to run order. With shared keys
only, parent/candidate/candidate/parent gave process medians of 327,
852, 636 and 313 ms. The reversed campaign gave 240, 311, 307 and
251 ms in candidate/parent/parent/candidate order. The within-process
control above measures the effect of changing the key in one live
server. In a separate b13435 comparison, llama.cpp returned the same
four parsed objects in 473 and 474 ms per wave. Its whitespace and
field order produced 104 tokens per wave.

Use a separate diagnostic binary to count compilations, actual trie
mask builds and accepted token IDs. At temperature 0.7 with a fixed
seed, the first Qwen request built 23 masks and a repeat built zero.
Four concurrent warm requests built 92 masks on the parent and zero
on the merged server. The first four requests for a new key compiled it
once. A single greedy Qwen stream built no masks in either version.
Across Qwen, Gemma and Liquid, all 1,220 observed token IDs agreed
between builds. Liquid served its four concurrent HTTP clients through
its supported one-slot decoder.

```sh
export GOAI_BENCH_SCHEMA_GGUF=/path/to/Qwen3.5-0.8B-MTP-Q4_K_M.gguf
go test ./nlp/serve -run '^$' -bench '^BenchmarkRepeatedSchemaMasks$' -benchtime=8x -count=3
go test -race ./nlp ./nlp/serve -run 'TestGrammarSamplersShareMasks|TestSchemaGuideCache|TestConcurrentSchemaRequestsReuseMasks'
```

## Concurrent decode encoder for Qwen2 and Qwen3, December 23, 2026

Dense Llama models already decode with one concurrent Metal encoder and
explicit barriers. Qwen2 (projection bias) and Qwen3 (query and key head
norms) now do as well. Qwen3.5 MoE models used it only when the server had
one slot. A lone stream now uses it with more reserved slots too (#2429).

Each row compares gollama `main` at `a7d0b138b` with the change for one greedy
stream: four chat prompts of up to 200 output tokens, three interleaved
launches each, speculation off. The range covers the median ratios of the four
prompts. M2 Pro, 19-core GPU, 32 GiB.

| Model (Q4_K_M) | Before, tok/s | After, tok/s | Ratio |
| --- | ---: | ---: | ---: |
| Qwen3-4B | 53.2 to 53.8 | 54.7 to 55.7 | 1.03 to 1.04 |
| Qwen3-8B | 33.5 to 33.7 | 34.2 to 34.4 | 1.02 |
| Qwen2.5-Coder-7B | 35.0 to 35.3 | 35.6 to 35.8 | 1.01 to 1.02 |
| Qwen3.6-35B-A3B, four slots | 49.1 to 49.4 | 50.1 to 51.9 | 1.02 to 1.05 |

All texts matched. With four streams, Qwen3-4B stayed level (0.99 to 1.05 in
two launches). The time to first text stayed within 0.3% for prompts of 2,000
to 24,000 characters on Qwen3-4B and Qwen2.5-Coder-7B.

Two further changes did not pay off and are not included:

- DeepSeek-V2-Lite with barriers between its latent attention passes, and with
  the shared expert's projections beside the router, went from 70.4 to
  70.9 tok/s (1.01).
- The same shared-expert order on Qwen3.6-35B-A3B with one slot, where the
  concurrent encoder was already in use, gave 50.3 to 50.4 tok/s.

gpt-oss, Gemma and Mixtral keep the serial recorder and were not measured.

## Early submission of greedy steps, December 23, 2026

A decode step used to be recorded while the step before it ran, but committed
only after the host had read the result, picked the token and uploaded its
embedding. The GPU was idle for that time. A lone greedy stream now selects the
token on the GPU and decodes its embedding row there, so the next step is
committed before the current one ends (#2428).

GPU time and idle time per step, from the timestamps of consecutive command
buffers, for one stream on an M2 Pro with a 19-core GPU:

| Model (Q4_K_M) | GPU time per step | Idle before | Idle after |
| --- | ---: | ---: | ---: |
| Qwen3.5-0.8B | 4.8 ms | 0.51 ms | 1 µs |
| Qwen3.5-4B | 19.0 ms | 0.40 ms | 2 µs |

The next table compares gollama with and without early steps in its default
configuration with four slots: four interleaved launches each, greedy, 400
output tokens (700 for the edit). "Edit" asks for a file back with one function
renamed, which prompt lookup copies. All texts matched.

| Model (Q4_K_M) | Request | Without, tok/s | With, tok/s | Ratio |
| --- | --- | ---: | ---: | ---: |
| Qwen3.5-0.8B | essay | 189.7 | 208.1 | 1.10 |
| Qwen3.5-0.8B | code | 235.3 | 248.2 | 1.06 |
| Qwen3.5-0.8B | edit | 1010 | 1002 | 0.99 |
| Qwen3-4B | essay | 54.8 | 55.8 | 1.02 |
| Qwen3-4B | code | 54.7 | 55.8 | 1.02 |
| Qwen3-4B | edit | 229.1 | 228.7 | 1.00 |

Qwen3.5-4B went from 51.8 to 52.8 tok/s (1.02) with speculation off.

The cost falls on requests that arrive while one stream runs. The submitted step
has to finish before the new prompt is admitted. The median time to first text of
a short second request rose from 23 to 29 ms on Qwen3.5-0.8B and from 57 to
73 ms on Qwen3-4B, about one step.

Limits:

- The early step needs one stream, no waiting request, greedy selection without
  grammar, bias or log probabilities, and room for its token. A stream with prompt
  lookup runs ahead only after four steps without a draft in sight. An earlier
  version did not check this and reduced the edit on Qwen3.5-0.8B to 191 tok/s.
- MTP and draft-model requests keep their own passes.
- The output projection must double as the embedding table, stored as Q8_0, Q4_K
  or Q6_K. A separate table, as in Qwen3.6-35B-A3B, would have to be added to the
  Metal working set for a gain of at most 1.6%.
- A step is never submitted past a length or context limit. After a stop token,
  the surplus step is kept: the slot then holds the stop token too, which the next
  chat turn repeats. A recurrent state cannot go back, so a raw completion that
  continues without the stop token resumes from an earlier checkpoint.

## Greedy steps screen the output head, December 23, 2026

A greedy step needs one of the 248,320 logits of Qwen3.5, but the output
head was read in full for every token: 834 MB of Q6_K weights on the 9B
model, about 4.6 of 32 ms. gollama now keeps the two high bits of each weight
and the block scales in a second buffer. A step reads only that buffer, gets
each logit with a known error, and computes the exact Q6_K logits of the
rows that can still win. The other rows get negative infinity, so the
selection on the host and on the GPU is unchanged.

Each weight is replaced by the center of the range that its high bits leave
open. The remaining error has a standard deviation of 4.84 quantization
steps. The variance of a logit follows from the scales of its row and the
energy of the input behind each scale. A row is dropped if its logit plus
eight deviations is below that of any other row minus eight.

The bound is statistical, so the misses were counted. 20,480 teacher-forced
hidden states of Qwen3.5-9B, 248,320 rows each:

| Deviations | Rows computed, mean | Winners missed |
|---:|---:|---:|
| 3 | 11 | 2 |
| 4 | 26 | 1 |
| 5 | 63 | 0 |
| 6 | 152 | 0 |
| 7 | 350 | 0 |
| 8 | 771 | 0 |

The production kernel gave the same count of zero over all 20,480 states. On
Qwen3.5-4B and 0.8B, a screened and a full decoder chose the same token in
12,000 teacher-forced steps each. The first count used one deviation for all
bits, so its row numbers differ slightly from those of the kernel.

GPU time of the 9B head, 128 recorded states or more, median:

| Input rows | Full | Screened |
|---:|---:|---:|
| 1 | 4.6 ms | 1.9 ms |
| 2 | 5.5 ms | 2.7 ms |
| 3 | 5.5 ms | 4.5 ms |
| 4 | 5.7 ms | 5.4 ms |

The full head reads its weights once for up to eight rows. The screen can
share a read between two rows only: with three it no longer keeps its sums in
registers and takes 6 ms. Passes of three rows as two and one showed no gain
through the server, so wider passes use the full head.

Decode rate through gollama with `--head-screen=false` and `true`, 300
greedy tokens per prompt, M2 Pro 19-core GPU, 32 GiB, interleaved servers,
medians of four rounds (three with two streams). The cells give the range
over a code, an essay, a JSON and a reasoning prompt.

| Model | Streams | Mode | Full, tok/s | Screened, tok/s | Gain |
|---|---:|---|---:|---:|---:|
| Qwen3.5-9B | 1 | plain | 31.6–31.7 | 34.1–34.6 | 1.08–1.09x |
| Qwen3.5-9B | 1 | MTP | 34.9–52.7 | 39.7–59.1 | 1.12–1.14x |
| Qwen3.5-9B | 2 | plain | 40.3–40.5 | 42.3–42.6 | 1.05x |
| Qwen3.5-4B | 1 | plain | 52.6–53.0 | 58.6–59.4 | 1.12x |
| Qwen3.5-4B | 1 | MTP | 57.5–77.9 | 65.8–94.0 | 1.14–1.21x |
| Qwen3.5-4B | 2 | plain | 73.7–74.9 | 77.1–77.7 | 1.04–1.05x |
| Qwen3.5-0.8B | 1 | plain | 187–193 | 198–211 | 1.06–1.09x |
| Qwen3.5-0.8B | 1 | MTP | 176–185 | 191–202 | 1.08–1.09x |
| Qwen3-4B | 1 | plain | 51.7–52.5 | 54.1–55.0 | 1.03–1.06x |

MTP gains more because every draft pass ends in the same head. All
single-stream answers were identical. With two streams one of 16 answers
differed. The full head also gave two different answers for that prompt in
repeated runs, because one-row and two-row passes round differently.

The copy takes 326 MB for the 9B model, 204 MB for 4B and 81 MB for 0.8B, and
0.12 s to build once the file is in memory. The plan reserves it only if
context, slots and prefill width stay the same and the prompt cache loses at
most an eighth. Only Q6_K heads are supported. Requests that sample, use
penalties or return log-probabilities read the full head.

What did not help: unpacking the codes with integer conversions took 2.5
instead of 1.6 ms for the first pass. The kernel places each pair of codes in
the mantissas of two halves, which are then subnormal numbers, and converts
them without integer arithmetic. Half-precision inputs, 16 rows per SIMD
group and other threadgroup sizes made no difference.

## Prompt lookup for sampled requests, December 23, 2026

Prompt lookup used to serve greedy requests only. gollama samples at
temperature 0.8 unless a request says otherwise, so most clients never got a
draft. A window is now checked by the request's own sampler, row by row: each
row sees the history plus the tokens accepted so far, and the first token that
differs from the draft ends the window. That token is already a correct
sample. Sampler, penalties and grammar advance once per emitted token.

M2 Pro, 19 GPU cores, 32 GiB, macOS 27, Go 1.27.5. Decode tokens per second of
one stream, Qwen3.5-9B Q4_K_M, three seeds each, `--speculative off` and `auto`:

| Request | Off | Auto |
|---|---:|---:|
| Rename a method in a Go file, temperature 0.8 | 30.4–30.8 | 166.2–171.1 |
| The same without a temperature | 30.4–30.6 | 153.8–173.8 |
| Story, temperature 0.8 | 30.8–31.2 | 30.9–31.3 |
| List to JSON with a schema, temperature 0.8 | 27.3–27.6 | 35.9–42.5 |
| List to JSON with a schema, greedy | 30.9–31.4 | 41.3–41.7 |

Parallel requests at temperature 0.8 with 300 tokens each, total tokens per
second including the prompts. Two rounds; the second finds the prompts of the
edits in the cache:

| Requests | 9B off | 9B auto | 35B-A3B off | 35B-A3B auto |
|---|---:|---:|---:|---:|
| 1 story | 30.8, 31.0 | 30.8, 30.9 | 48.3, 49.2 | 48.8, 49.1 |
| 1 edit | 30.5, 30.6 | 179.3, 180.0 | 48.2, 48.3 | 151.1, 159.1 |
| 4 stories | 83.6, 85.4 | 83.8, 85.9 | 100.0, 103.9 | 101.0, 103.4 |
| 4 edits | 62.5, 84.0 | 124.4, 254.8 | 80.1, 102.5 | 120.5, 178.0 |
| 2 edits and 2 stories | 83.6, 83.3 | 75.3, 75.2 | 98.6, 99.4 | 104.0, 104.2 |

The last row is a loss on the 9B model. The edits end after 2.6 to 2.9 instead
of 14.4 s, but their windows delay the stories, which end after 16.0 instead
of 14.4 s, and two streams then share a batch that four used to share. Greedy
requests behaved the same way before this change: 2.6 and 15.3 s.

The tokens of a fixed seed match ordinary decoding as long as the logits do.
A window of several rows uses other kernels than a single row, and their last
bits differ. In tests with equal logits all samplers, a grammar and biases
give the same tokens with and without drafts.

## Exact forced tokens in tool arguments

A fixed JSON property can have several legal first token IDs. Count those
IDs in the production grammar state before estimating the savings from short
prefill. llguidance also measures forced byte strings after tokenization and
trimming. Its published 12.7% uses a different definition and corpus.
[llguidance fast-forward semantics](https://github.com/guidance-ai/llguidance/blob/6eff6ccb329b41fa0482b3983e6dd22d8f964a38/docs/fast_forward.md).

The workload uses five published tool argument schemas through
`response_format.json_schema`, with two prompts each, greedy and temperature
0.7 with seed 42. The tools are mini-SWE-agent's shell command, the MCP Git
server's status and show operations, and the OpenAI Cookbook's current and
multi-day weather functions. The server accepted these schemas verbatim.
This tests structured arguments. Native tool-call rendering is a separate
path. [Shell schema](https://github.com/SWE-agent/mini-swe-agent/blob/v2.4.6/src/minisweagent/models/utils/actions_toolcall.py),
[Git schemas](https://github.com/modelcontextprotocol/servers/blob/27190e142ff46b7795382ebdb54bff916d751726/src/git/tests/snapshots/list_tools.json),
[weather schemas](https://github.com/openai/openai-cookbook/blob/4daef606756d479637819cfabd4fe913684fcadd/examples/How_to_call_functions_with_chat_models.ipynb).

For each HTTP request, capture the real sampler's emitted IDs, then replay
them on an identical request with a fresh guide. Check mask membership, count
the bits, and advance by the recorded ID. This leaves the greedy shortlist
active during generation. The positive controls include a forced two-token
literal and a literal that can be tokenized in two ways. Check completed
replies with an independent JSON Schema validator. Keep length-limited
prefixes in the opportunity count and report their finish reason.

To reproduce on Metal, choose a local GGUF. For TinyLlama Chat v1.0, also
set `GOAI_CENSUS_TEMPLATE=zephyr`. The timing benchmark expects completed
traces from a single checkpoint. For the Liquid comparison below all 20
traces completed.

```sh
export GOAI_CENSUS_GGUF=/path/to/model.gguf
go test ./cmd/gollama -run '^TestToolSchemaForcedTokenCensus$' -v -count=1 > census.log
sed -n 's/^.*CENSUS //p' census.log > rows.jsonl
export GOAI_CENSUS_ROWS="$PWD/rows.jsonl"
go test ./cmd/gollama -run '^$' -bench '^BenchmarkForcedTokenReplay$' -benchtime=1x -count=1
```

For an independent check, run this from the repository root with Python's
`jsonschema==4.23.0` installed. A length-limited response can contain a
partial JSON document.

```python
import json
from pathlib import Path
from jsonschema import Draft7Validator

fixtures = json.loads(Path("cmd/gollama/testdata/forced_token_schemas.json").read_text())
validators = {case["name"]: Draft7Validator(case["schema"]) for case in fixtures}
for line in Path("rows.jsonl").read_text().splitlines():
    row = json.loads(line)
    if row["finish"] == "stop":
        validators[row["schema"]].validate(json.loads(row["content"]))
```

### M2 Pro results

Go 1.27.5, 19 GPU cores and 32 GiB of unified memory. Each Q4_K_M
checkpoint served 20 requests with a 96-token limit. The table counts every
emitted payload ID, including the prefix of the length-limited reply.

| Model | Payload IDs | Exact singletons | Longest forced payload run | Forced EOS | Length-limited |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B | 310 | 10 (3.2%) | 1 | 20 | 0 |
| Gemma 3 1B | 327 | 0 | 0 | 20 | 0 |
| LFM2.5-1.2B | 351 | 46 (13.1%) | 1 | 20 | 0 |
| TinyLlama 1.1B Chat | 520 | 0 | 0 | 19 | 1 |

The five schemas contributed 10/243 (shell), 12/218 (Git status), 12/340
(Git show), 8/296 (current weather) and 14/411 (forecast). In total 56 of
1,508 payload IDs (3.71%) were forced. Greedy contributed 37/793 and
temperature 0.7 contributed 19/715. Liquid's 46 were all punctuation,
29 quote marks and 17 closing braces. No schema produced adjacent forced
payload IDs. EOS was the sole legal ID in all 79 completed replies. Early
termination would need its own check of retained decoder state and token
accounting.

On Liquid, replaying the recorded 20 prompts and payloads reduced the median
paired continuation time by 6.5% (1.07×). Six alternating pairs ranged
from 1.03× to 1.14×. The table gives synchronized Metal forward time for
all 20 continuations in each pair, in milliseconds.

| Pair | One row per call | Group isolated singletons |
|---:|---:|---:|
| 1 | 1880.2 | 1724.4 |
| 2 | 1816.0 | 1762.7 |
| 3 | 1842.7 | 1725.7 |
| 4 | 1932.7 | 1700.8 |
| 5 | 1878.4 | 1755.2 |
| 6 | 1878.8 | 1757.9 |

The grouped arm gets the forced positions for free and processes the
preceding input and its forced successor together. Both arms advance all
payload tokens through the row that predicts EOS. Timing excludes prompt
evaluation, grammar-mask discovery, RNG, and HTTP. On this corpus, even the
most favorable model produced a modest gain in that isolated comparison.
Keep the existing serving scheduler for these schemas.

Independent validation initially rejected seven of TinyLlama's 19 completed
objects. Decoding each SentencePiece ID in isolation removed the space from
the beginning of pieces **inside** a property name. The guide accepted
`format` while the response writer emitted `f or m at`. Using the text each
piece contributes in its actual position fixed all seven. After the change
79/79 complete objects passed validation. One TinyLlama shell reply reached
the length limit. Qwen, Gemma and Liquid retained identical emitted IDs in
all 60 requests, including both sampling modes.

## Sharing long prompt batches with the CPU, December 24, 2026

`gollama --cpu-prefill` lets the CPU's matrix units compute the last quarter
of the feed-forward gate and up channels while Metal computes the other three
quarters (#2434). The work stays in one command buffer. A `MTLSharedEvent`
tells the CPU when the layer's input is ready, and the GPU waits for the same
event before it joins both parts in the SwiGLU activation. Both processors read
the same mapped GGUF pages, so there is no second copy of the weights.

### One gate and up pair

The first test isolates layer 0 of Qwen3.5-9B Q4_K_M: two 4,096 × 12,288
matrices times 512 rows. The GPU projects into float32 here. Medians of 60
interleaved runs per arm on an M2 Pro with a 19-core GPU:

| Channels on the CPU | Metal alone | Shared | Ratio |
| ---: | ---: | ---: | ---: |
| 3,072 (25%) | 20.62 ms | 15.90 ms | 1.30 |
| 4,096 (33%) | 20.62 ms | 14.60 ms | 1.41 |
| 4,608 (37.5%) | 21.00 ms | 15.98 ms | 1.31 |
| 5,120 (42%) | 21.00 ms | 16.60 ms | 1.27 |

Then each variant ran for ten minutes without a pause, two minutes apart. Metal
alone stayed between 20.59 and 20.61 ms in the first seven minutes, and the
shared pair between 15.91 and 15.95 ms in all ten. In interleaved runs right
after the load the pair took 20.64 ms on Metal and 15.91 ms shared. Neither
processor slowed down.

### Time to first token

The decoder's own kernel is faster than that pair. It multiplies in binary16 and
fuses gate, up, activation and down. Attention and the down projection also stay
on the GPU, so a whole prompt gains less. A quarter was the best share there. On
Qwen3.5-9B, 2,048, 3,072 and 4,096 channels gave 1.05, 1.07 and 1.03 times the
speed at 1,900 words.

Three interleaved launches per arm, a new random word list for every request,
one slot, 16,384 tokens of context, speculation and calibration off. Median and
range in ms:

| Model (Q4_K_M) | Words | Metal alone | Shared | Ratio |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 600 | 1,923 (1,905–1,937) | 1,779 (1,773–1,808) | 1.08 |
| Qwen3.5-9B | 1,900 | 5,700 (5,697–5,717) | 5,322 (5,317–5,349) | 1.07 |
| Qwen3.5-9B | 7,800 | 24,131 (24,124–24,145) | 22,238 (22,228–22,279) | 1.09 |
| Qwen3-8B | 600 | 1,868 (1,866–2,005) | 1,717 (1,715–1,719) | 1.09 |
| Qwen3-8B | 1,900 | 5,803 (5,792–5,812) | 5,360 (5,343–5,365) | 1.08 |
| Qwen3-8B | 7,800 | 28,433 (28,430–28,442) | 26,431 (26,427–26,448) | 1.08 |
| Qwen3.8-27B | 600 | 6,435 (6,435–6,451) | 5,962 (5,960–6,017) | 1.08 |
| Qwen3.8-27B | 1,900 | 19,037 (19,033–19,040) | 17,702 (17,602–17,880) | 1.08 |
| Qwen3.8-27B | 7,800 | 79,312 (79,258–79,319) | 72,549 (72,511–73,625) | 1.09 |

The eight greedy tokens of each request matched in all 27 pairs.

Qwen3.5-9B again, right after ten minutes of 7,800-word prompts without a pause
in the same server (27 requests shared, 25 on Metal alone, two minutes between
the servers), four new prompts per length:

| Words | Metal alone | Shared | Ratio |
| ---: | ---: | ---: | ---: |
| 1,900 | 5,678 (5,676–5,679) | 5,330 (5,297–5,345) | 1.07 |
| 7,800 | 24,123 (24,117–24,126) | 22,348 (22,280–22,350) | 1.08 |

### Limits

- The option is off by default. The CPU rounds its operands to binary16 but sums
  in float32, while the GPU keeps binary16 products, so logits differ slightly.
- It keeps the performance cores busy during a prompt. Power and battery use were
  not measured.
- It needs an M2 Pro, Q4_K gate and up weights and batches of at least 512 rows.
  A shorter prompt, the rest of a long one and every decode step run on Metal.
- Several slots with the cache of expanded weights that calibration can select
  (`gpu.WithMetalBatchWeightCache`) keep computing on Metal alone.
- Mixture-of-experts models are refused. Their experts see too few rows each.
