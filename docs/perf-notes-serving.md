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

See the [harness instructions](../internal/benchcompare/serving.md) and [engine manifest](../internal/benchcompare/serve_engines.example.json). To reproduce this pilot, use `--workloads short --concurrency 1 4 --requests 4 --repeats 2 --context 9216`. The higher-concurrency and multi-workload sweep remains tracked in [#1867](https://github.com/jxsl13/goai/issues/1867).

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
